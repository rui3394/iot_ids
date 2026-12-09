"""2023-2025 top-venue deep time-series anomaly detection baselines (strictly causal, zero PA).

Implements faithful, GPU-ready PyTorch versions of:
1. `DCdetector` (Yang et al., ACM KDD 2023): Channel-independent patch-wise vs in-patch
   dual-attention contrastive representation discrepancy (pure contrastive, zero reconstruction loss).
2. `ModernTCN` (Luo & Wang, ICLR 2024 Spotlight): Decoupled large-kernel depthwise temporal
   convolution (`DWConv`) + cross-feature (`ConvFFN1`) + cross-variable (`ConvFFN2`) forecasting.
3. `CATCH` (Wu et al., ICLR 2025): Frequency-domain patching (`rfft`) + patch-wise channel-fusion
   mask generator + masked channel attention + dual-domain (time + frequency) reconstruction.

Every baseline obeys the exact same zero-leakage protocol as StagePhy-Net V3:
- Fitted strictly on benign `Train` (zero attack labels, zero Val/Test leakage)
- Strictly causal windows that never cross `segment_id` or timestamp gaps
- Per-channel residual normalization & `1% FPR` threshold frozen strictly on `Val-Benign`
- Evaluated strictly with non-PA `PR-AUC`, `R@0.1%/1%`, `eTaPR`, and `MTTD`
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from zt_engine.ot.etl_hai import compute_segment_starts
from zt_engine.ot.models import causal_ewma
from zt_engine.ot.schema import OTTelemetrySpec, default_max_gap_sec


def _prep_cont_auto_gap(df: pd.DataFrame, spec: OTTelemetrySpec) -> tuple[np.ndarray, np.ndarray]:
    raw = df[spec.feature_columns].to_numpy(dtype=np.float32)
    starts = compute_segment_starts(df, max_gap_sec=default_max_gap_sec(spec.sampling_hz))
    x = spec.transform_continuous(raw)
    return x, starts


def _valid_window_ends(starts: np.ndarray, window_size: int) -> np.ndarray:
    """Indices `t` where `[t - window_size + 1 .. t]` lies inside a single contiguous segment."""
    n = len(starts)
    w = int(window_size)
    if n < w:
        return np.zeros(0, dtype=np.int64)
    c = np.cumsum(starts.astype(np.int32))
    ok = (c[w - 1 :] - c[: n - w + 1]) == 0
    return (np.flatnonzero(ok) + (w - 1)).astype(np.int64)


def _valid_forecast_targets(starts: np.ndarray, window_size: int) -> np.ndarray:
    """Indices `t` where `[t - window_size .. t]` lies inside a single contiguous segment."""
    n = len(starts)
    w = int(window_size)
    if n <= w:
        return np.zeros(0, dtype=np.int64)
    c = np.cumsum(starts.astype(np.int32))
    ok = (c[w:] - c[:-w]) == 0
    return (np.flatnonzero(ok) + w).astype(np.int64)


def _val_normalize_topk(
    val_res: np.ndarray,
    test_res: np.ndarray,
    val_starts: np.ndarray,
    test_starts: np.ndarray,
    *,
    topk: int = 3,
    ewma_alpha: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    if val_res.shape[1] == 0:
        return np.zeros(len(val_res), dtype=np.float64), np.zeros(len(test_res), dtype=np.float64)
    q25, q50, q75, q90 = np.quantile(val_res, [0.25, 0.50, 0.75, 0.90], axis=0)
    scale = np.maximum(np.maximum(q90 - q50, q75 - q25), 1e-3)

    def reduce(res: np.ndarray, starts: np.ndarray) -> np.ndarray:
        z = np.minimum(np.maximum(0.0, (res.astype(np.float64) - q50[None, :]) / scale[None, :]), 50.0)
        kk = min(topk, z.shape[1])
        part = np.partition(z, z.shape[1] - kk, axis=1)[:, -kk:]
        score = part.mean(axis=1)
        return causal_ewma(score, starts, ewma_alpha) if ewma_alpha < 1.0 else score

    return reduce(val_res, val_starts), reduce(test_res, test_starts)


# ------------------------------------------------------------------ 1. DCdetector (ACM KDD 2023)
def _sym_kl_last_row(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Symmetric KL divergence `KL(p||q) + KL(q||p)` over the last dim `(..., W)`."""
    pc = p.clamp_min(eps)
    qc = q.clamp_min(eps)
    return torch.sum(pc * (torch.log(pc) - torch.log(qc)), dim=-1) + torch.sum(
        qc * (torch.log(qc) - torch.log(pc)), dim=-1
    )


class _DCdetectorNet(nn.Module):
    """Faithful Channel-Independent Dual-Attention Contrastive Network (Yang et al., KDD 2023)."""

    def __init__(
        self,
        window_size: int = 32,
        patch_sizes: tuple[int, ...] = (4, 8),
        d_model: int = 32,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.patch_sizes = tuple(int(p) for p in patch_sizes if self.window_size % int(p) == 0)
        if not self.patch_sizes:
            self.patch_sizes = (4,)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = max(4, d_model // n_heads)
        self.inner_dim = self.n_heads * self.head_dim

        self.in_embed = nn.Sequential(nn.Linear(1, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.pos_emb = nn.Parameter(torch.randn(1, self.window_size, d_model) * 0.02)

        # Dual asymmetric attention projections per patch scale
        self.in_patch_q = nn.ModuleList([nn.Linear(d_model, self.inner_dim, bias=False) for _ in self.patch_sizes])
        self.in_patch_k = nn.ModuleList([nn.Linear(d_model, self.inner_dim, bias=False) for _ in self.patch_sizes])
        self.patch_wise_q = nn.ModuleList([nn.Linear(d_model, self.inner_dim, bias=False) for _ in self.patch_sizes])
        self.patch_wise_k = nn.ModuleList([nn.Linear(d_model, self.inner_dim, bias=False) for _ in self.patch_sizes])
        self._scale = 1.0 / math.sqrt(self.head_dim)

    def forward(self, x_win: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Return `(series_attns, prior_attns)` each `(B*C, H, W, W)` across patch scales."""
        bsz, w, c = x_win.shape
        # Channel independence: treat every sensor trace independently `(B*C, W, 1)`
        xc = x_win.transpose(1, 2).reshape(bsz * c, w, 1)
        h = self.in_embed(xc) + self.pos_emb  # (BC, W, D)

        series_list: list[torch.Tensor] = []
        prior_list: list[torch.Tensor] = []
        bc = bsz * c

        for idx, p in enumerate(self.patch_sizes):
            n_p = w // p
            # 1) In-patch attention `(BC, N_p, H, P, P)` -> block-diagonal `(BC, H, W, W)`
            hp = h.view(bc, n_p, p, self.d_model)
            q_in = self.in_patch_q[idx](hp).view(bc, n_p, p, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
            k_in = self.in_patch_k[idx](hp).view(bc, n_p, p, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)
            logits_in = torch.matmul(q_in, k_in.transpose(-2, -1)) * self._scale  # (BC, N_p, H, P, P)
            attn_in = torch.softmax(logits_in, dim=-1)  # local distribution inside patch

            # Place patch-local distributions into full `(W, W)` context via single vectorized diagonal copy
            series_6d = attn_in.new_full((bc, self.n_heads, n_p, p, n_p, p), 1e-6)
            series_6d.diagonal(dim1=2, dim2=4).copy_(attn_in.permute(0, 2, 3, 4, 1))
            series = series_6d.reshape(bc, self.n_heads, w, w)
            series = series / series.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            # 2) Patch-wise attention `(BC, H, N_p, N_p)` -> upsampled to `(BC, H, W, W)`
            h_pool = hp.mean(dim=2)  # (BC, N_p, D)
            q_pw = self.patch_wise_q[idx](h_pool).view(bc, n_p, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
            k_pw = self.patch_wise_k[idx](h_pool).view(bc, n_p, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
            logits_pw = torch.matmul(q_pw, k_pw.transpose(-2, -1)) * self._scale  # (BC, H, N_p, N_p)
            attn_pw = torch.softmax(logits_pw, dim=-1)
            prior = attn_pw.repeat_interleave(p, dim=-2).repeat_interleave(p, dim=-1)
            prior = prior / prior.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            series_list.append(series)
            prior_list.append(prior)

        return series_list, prior_list


class DCdetectorBaseline:
    """DCdetector (Yang et al., ACM KDD 2023) strictly causal dual-attention contrastive TSAD, zero PA."""

    name = "DCdetector"

    def __init__(
        self,
        *,
        window_size: int = 32,
        patch_sizes: tuple[int, ...] = (4, 8),
        d_model: int = 32,
        n_heads: int = 4,
        epochs: int = 8,
        batch_size: int = 128,
        steps_per_epoch: int = 120,
        lr: float = 1e-3,
        topk: int = 3,
        ewma_alpha: float = 0.25,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.window_size = int(window_size)
        self.patch_sizes = tuple(patch_sizes)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.lr = float(lr)
        self.topk = int(topk)
        self.ewma_alpha = float(ewma_alpha)
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.seed = int(seed)

    def fit_and_score(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, spec: OTTelemetrySpec
    ) -> tuple[np.ndarray, np.ndarray]:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        x_tr, tr_starts = _prep_cont_auto_gap(train_df, spec)
        x_va, va_starts = _prep_cont_auto_gap(val_df, spec)
        x_te, te_starts = _prep_cont_auto_gap(test_df, spec)

        d = x_tr.shape[1]
        tr_ends = _valid_window_ends(tr_starts, self.window_size)
        if d == 0 or tr_ends.size == 0:
            return np.zeros(len(val_df), dtype=np.float64), np.zeros(len(test_df), dtype=np.float64)

        net = _DCdetectorNet(
            window_size=self.window_size,
            patch_sizes=self.patch_sizes,
            d_model=self.d_model,
            n_heads=self.n_heads,
        ).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        offs = np.arange(-self.window_size + 1, 1, dtype=np.int64)[None, :]

        # Keep per-step batch*channels bounded cleanly in memory on both CPU & T4 GPU
        eff_bs = min(self.batch_size, len(tr_ends), max(16, 4096 // max(d, 1)))
        for _ in range(self.epochs):
            net.train()
            for _ in range(self.steps_per_epoch):
                pick = rng.choice(tr_ends, size=eff_bs, replace=False)
                xw = torch.from_numpy(x_tr[pick[:, None] + offs]).to(self.device)
                series_list, prior_list = net(xw)
                loss = xw.new_zeros(())
                for ser, pri in zip(series_list, prior_list):
                    # Asymmetric stop-grad contrastive alignment (exact DCdetector KDD'23)
                    loss = loss + 0.5 * (
                        _sym_kl_last_row(ser, pri.detach()).mean() + _sym_kl_last_row(pri, ser.detach()).mean()
                    )
                loss = loss / len(series_list)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

        net.eval()

        def score_per_channel(x: np.ndarray, starts: np.ndarray) -> np.ndarray:
            res = np.zeros((len(x), d), dtype=np.float32)
            ends = _valid_window_ends(starts, self.window_size)
            if ends.size == 0:
                return res
            eval_bs = max(32, min(256, 8192 // max(d, 1)))
            with torch.inference_mode():
                for s in range(0, len(ends), eval_bs):
                    e = ends[s : s + eval_bs]
                    xw = torch.from_numpy(x[e[:, None] + offs]).to(self.device)
                    series_list, prior_list = net(xw)
                    # Strictly causal anomaly criterion evaluated at endpoint `t` (last row `-1`)
                    disc = xw.new_zeros((len(e) * d,))
                    for ser, pri in zip(series_list, prior_list):
                        disc = disc + _sym_kl_last_row(ser[:, :, -1, :], pri[:, :, -1, :]).mean(dim=1)
                    disc = (disc / len(series_list)).view(len(e), d)
                    res[e] = disc.cpu().numpy()
            return res

        va_res = score_per_channel(x_va, va_starts)
        te_res = score_per_channel(x_te, te_starts)
        return _val_normalize_topk(va_res, te_res, va_starts, te_starts, topk=self.topk, ewma_alpha=self.ewma_alpha)


# ------------------------------------------------------------------ 2. ModernTCN (ICLR 2024 Spotlight)
class _ModernTCNBlock(nn.Module):
    """Decoupled Large-Kernel DWConv + Cross-Feature ConvFFN1 + Cross-Variable ConvFFN2."""

    def __init__(self, n_vars: int, d_model: int, *, kernel_size: int = 9, ffn_ratio: int = 2) -> None:
        super().__init__()
        self.n_vars = int(n_vars)
        self.d_model = int(d_model)
        md = self.n_vars * self.d_model

        # 1) Large-kernel Depthwise Temporal Mixing per (variable, feature)
        self.dw_conv = nn.Conv1d(md, md, kernel_size=kernel_size, padding=kernel_size // 2, groups=md)
        self.dw_norm = nn.BatchNorm1d(md)

        # 2) ConvFFN1: cross-feature mixing independently within each variable (`groups = n_vars`)
        self.ffn1 = nn.Sequential(
            nn.Conv1d(md, md * ffn_ratio, kernel_size=1, groups=self.n_vars),
            nn.GELU(),
            nn.Conv1d(md * ffn_ratio, md, kernel_size=1, groups=self.n_vars),
        )

        # 3) ConvFFN2: cross-variable mixing independently within each feature (`groups = d_model`)
        self.ffn2 = nn.Sequential(
            nn.Conv1d(md, md * ffn_ratio, kernel_size=1, groups=self.d_model),
            nn.GELU(),
            nn.Conv1d(md * ffn_ratio, md, kernel_size=1, groups=self.d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input/output shape: `(B, M, D, L)`."""
        bsz, m, d, length = x.shape
        h = x.reshape(bsz, m * d, length)
        h = self.dw_norm(self.dw_conv(h))
        h = self.ffn1(h).reshape(bsz, m, d, length)
        # Transpose to `(B, D, M, L)` for cross-variable pointwise mixing
        h_v = h.transpose(1, 2).reshape(bsz, d * m, length)
        h_v = self.ffn2(h_v).reshape(bsz, d, m, length).transpose(1, 2)
        return x + h_v


class _ModernTCNNet(nn.Module):
    """ModernTCN (Luo & Wang, ICLR 2024 Spotlight) causal multi-sensor dynamics forecaster."""

    def __init__(
        self,
        n_vars: int,
        window_size: int = 32,
        *,
        d_model: int = 16,
        patch_size: int = 4,
        patch_stride: int = 2,
        kernel_size: int = 9,
        n_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.n_vars = int(n_vars)
        self.d_model = int(d_model)
        self.stem = nn.Conv1d(
            n_vars,
            n_vars * d_model,
            kernel_size=patch_size,
            stride=patch_stride,
            padding=patch_size // 2,
            groups=n_vars,
        )
        # Compute patched temporal length dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, n_vars, window_size)
            self.n_patches = int(self.stem(dummy).shape[-1])
        self.blocks = nn.ModuleList(
            [_ModernTCNBlock(n_vars, d_model, kernel_size=kernel_size) for _ in range(n_blocks)]
        )
        self.head = nn.Conv1d(n_vars * d_model * self.n_patches, n_vars, kernel_size=1, groups=n_vars)

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        """Predict next tick `(B, M)` from strictly causal history `x_win: (B, W, M)`."""
        bsz = x_win.shape[0]
        h = self.stem(x_win.transpose(1, 2))  # (B, M*D, L_p)
        h = h.view(bsz, self.n_vars, self.d_model, self.n_patches)
        for blk in self.blocks:
            h = blk(h)
        flat = h.reshape(bsz, self.n_vars * self.d_model * self.n_patches, 1)
        return self.head(flat).squeeze(-1)


class ModernTCNBaseline:
    """ModernTCN (Luo & Wang, ICLR 2024 Spotlight) strictly causal forecasting TSAD, zero PA."""

    name = "ModernTCN"

    def __init__(
        self,
        *,
        window_size: int = 32,
        d_model: int = 16,
        kernel_size: int = 9,
        n_blocks: int = 2,
        epochs: int = 10,
        batch_size: int = 256,
        steps_per_epoch: int = 150,
        lr: float = 2e-3,
        topk: int = 3,
        ewma_alpha: float = 0.25,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.window_size = int(window_size)
        self.d_model = int(d_model)
        self.kernel_size = int(kernel_size)
        self.n_blocks = int(n_blocks)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.lr = float(lr)
        self.topk = int(topk)
        self.ewma_alpha = float(ewma_alpha)
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.seed = int(seed)

    def fit_and_score(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, spec: OTTelemetrySpec
    ) -> tuple[np.ndarray, np.ndarray]:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        x_tr, tr_starts = _prep_cont_auto_gap(train_df, spec)
        x_va, va_starts = _prep_cont_auto_gap(val_df, spec)
        x_te, te_starts = _prep_cont_auto_gap(test_df, spec)

        d = x_tr.shape[1]
        tr_targs = _valid_forecast_targets(tr_starts, self.window_size)
        if d == 0 or tr_targs.size == 0:
            return np.zeros(len(val_df), dtype=np.float64), np.zeros(len(test_df), dtype=np.float64)

        net = _ModernTCNNet(
            d,
            window_size=self.window_size,
            d_model=self.d_model,
            kernel_size=self.kernel_size,
            n_blocks=self.n_blocks,
        ).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.epochs, 1), eta_min=self.lr * 0.1)
        offs = np.arange(-self.window_size, 0, dtype=np.int64)[None, :]
        eff_bs = min(self.batch_size, len(tr_targs))

        for _ in range(self.epochs):
            net.train()
            for _ in range(self.steps_per_epoch):
                pick = rng.choice(tr_targs, size=eff_bs, replace=False)
                xw = torch.from_numpy(x_tr[pick[:, None] + offs]).to(self.device)
                yt = torch.from_numpy(x_tr[pick]).to(self.device)
                pred = net(xw)
                loss = F.huber_loss(pred, yt, delta=1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

        net.eval()

        def residuals(x: np.ndarray, starts: np.ndarray) -> np.ndarray:
            res = np.zeros_like(x, dtype=np.float32)
            targs = _valid_forecast_targets(starts, self.window_size)
            bs = 512
            with torch.inference_mode():
                for s in range(0, len(targs), bs):
                    t_idx = targs[s : s + bs]
                    xw = torch.from_numpy(x[t_idx[:, None] + offs]).to(self.device)
                    pred = net(xw).cpu().numpy()
                    res[t_idx] = np.abs(x[t_idx] - pred)
            return res

        va_res = residuals(x_va, va_starts)
        te_res = residuals(x_te, te_starts)
        return _val_normalize_topk(va_res, te_res, va_starts, te_starts, topk=self.topk, ewma_alpha=self.ewma_alpha)


# ------------------------------------------------------------------ 3. CATCH (ICLR 2025)
class _CATCHNet(nn.Module):
    """Faithful CATCH (Wu et al., ICLR 2025): Frequency Patching + Patch-wise Channel Fusion Mask."""

    def __init__(
        self,
        n_vars: int,
        window_size: int = 32,
        *,
        n_freq_patches: int = 4,
        d_model: int = 32,
        n_heads: int = 4,
    ) -> None:
        super().__init__()
        self.n_vars = int(n_vars)
        self.window_size = int(window_size)
        self.n_freq_bins = window_size // 2 + 1  # rfft bins (e.g. 17 for W=32)
        self.n_freq_patches = int(n_freq_patches)
        self.patch_bins = math.ceil(self.n_freq_bins / self.n_freq_patches)
        self.padded_bins = self.n_freq_patches * self.patch_bins
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = max(4, d_model // n_heads)
        self.inner_dim = self.n_heads * self.head_dim
        self._scale = 1.0 / math.sqrt(self.head_dim)

        # Frequency patch embedding (real + imag concatenated -> 2 * patch_bins)
        self.patch_proj = nn.Sequential(
            nn.Linear(2 * self.patch_bins, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        # Patch-wise Channel Mask Generator (predicts soft adjacency among C channels per frequency band)
        self.mask_q = nn.Linear(d_model, d_model, bias=False)
        self.mask_k = nn.Linear(d_model, d_model, bias=False)
        self.mask_temp = nn.Parameter(torch.tensor(1.0))

        # Channel-Masked Transformer layer across channels inside each frequency patch
        self.q_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.norm2 = nn.LayerNorm(d_model)

        # Dual-domain decoder: reconstruct frequency spectrum AND predict causal endpoint `x_t`
        self.freq_head = nn.Linear(d_model, 2 * self.patch_bins)
        self.time_head = nn.Sequential(
            nn.Linear(self.n_freq_patches * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x_hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode causal history `(B, W, C)` -> `(pred_x_next, recon_freq_ri, mask_sparsity_loss)`."""
        bsz, w, c = x_hist.shape
        # 1) Frequency transformation via real FFT along time dimension
        spec = torch.fft.rfft(x_hist, dim=1, norm="ortho")  # (B, F, C) complex
        ri = torch.stack((spec.real, spec.imag), dim=-1).permute(0, 2, 1, 3)  # (B, C, F, 2)
        if self.padded_bins > self.n_freq_bins:
            ri = F.pad(ri, (0, 0, 0, self.padded_bins - self.n_freq_bins))
        # Frequency patching: (B, C, N_f, 2*patch_bins) -> (B, N_f, C, D)
        patches = ri.reshape(bsz, c, self.n_freq_patches, 2 * self.patch_bins).transpose(1, 2)
        h = self.patch_proj(patches)  # (B, N_f, C, D)

        # 2) Patch-wise Channel Fusion Mask Generator (CATCH CFM)
        mq = F.normalize(self.mask_q(h), dim=-1)
        mk = F.normalize(self.mask_k(h), dim=-1)
        sim = torch.matmul(mq, mk.transpose(-2, -1)) * self.mask_temp.clamp(0.5, 5.0)  # (B, N_f, C, C)
        chan_mask = torch.sigmoid(sim)  # soft channel-affinity mask in (0, 1)
        # Encourage selective sparse channel clustering (prevents noisy all-to-all mixing)
        mask_reg = torch.mean(chan_mask)

        # 3) Channel-Masked Multi-Head Self-Attention per frequency patch
        nf = self.n_freq_patches
        h_flat = h.reshape(bsz * nf, c, self.d_model)
        q = self.q_proj(h_flat).view(bsz * nf, c, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h_flat).view(bsz * nf, c, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h_flat).view(bsz * nf, c, self.n_heads, self.head_dim).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) * self._scale  # (B*N_f, H, C, C)
        log_mask = torch.log(chan_mask.reshape(bsz * nf, 1, c, c).clamp_min(1e-4))
        attn = torch.softmax(logits + log_mask, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz * nf, c, self.inner_dim)
        h_att = self.norm1(h_flat + self.o_proj(out))
        h_out = self.norm2(h_att + self.ffn(h_att)).view(bsz, nf, c, self.d_model)

        # 4) Dual-domain heads: frequency spectrum reconstruction + causal time-domain next-tick prediction
        recon_patches = self.freq_head(h_out)  # (B, N_f, C, 2*patch_bins)
        recon_ri = recon_patches.transpose(1, 2).reshape(bsz, c, self.padded_bins, 2)[:, :, : self.n_freq_bins, :]
        time_feat = h_out.transpose(1, 2).reshape(bsz, c, nf * self.d_model)
        pred_next = self.time_head(time_feat).squeeze(-1)  # (B, C)
        return pred_next, recon_ri, mask_reg


class CATCHBaseline:
    """CATCH (Wu et al., ICLR 2025) frequency-patched channel-aware TSAD, strictly causal & zero PA."""

    name = "CATCH"

    def __init__(
        self,
        *,
        window_size: int = 32,
        n_freq_patches: int = 4,
        d_model: int = 32,
        n_heads: int = 4,
        freq_loss_weight: float = 0.25,
        epochs: int = 10,
        batch_size: int = 256,
        steps_per_epoch: int = 150,
        lr: float = 2e-3,
        topk: int = 3,
        ewma_alpha: float = 0.25,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.window_size = int(window_size)
        self.n_freq_patches = int(n_freq_patches)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.freq_loss_weight = float(freq_loss_weight)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.lr = float(lr)
        self.topk = int(topk)
        self.ewma_alpha = float(ewma_alpha)
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.seed = int(seed)

    def fit_and_score(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, spec: OTTelemetrySpec
    ) -> tuple[np.ndarray, np.ndarray]:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        x_tr, tr_starts = _prep_cont_auto_gap(train_df, spec)
        x_va, va_starts = _prep_cont_auto_gap(val_df, spec)
        x_te, te_starts = _prep_cont_auto_gap(test_df, spec)

        d = x_tr.shape[1]
        tr_targs = _valid_forecast_targets(tr_starts, self.window_size)
        if d == 0 or tr_targs.size == 0:
            return np.zeros(len(val_df), dtype=np.float64), np.zeros(len(test_df), dtype=np.float64)

        net = _CATCHNet(
            d,
            window_size=self.window_size,
            n_freq_patches=self.n_freq_patches,
            d_model=self.d_model,
            n_heads=self.n_heads,
        ).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.epochs, 1), eta_min=self.lr * 0.1)
        offs = np.arange(-self.window_size, 0, dtype=np.int64)[None, :]
        eff_bs = min(self.batch_size, len(tr_targs))

        for _ in range(self.epochs):
            net.train()
            for _ in range(self.steps_per_epoch):
                pick = rng.choice(tr_targs, size=eff_bs, replace=False)
                xw = torch.from_numpy(x_tr[pick[:, None] + offs]).to(self.device)
                yt = torch.from_numpy(x_tr[pick]).to(self.device)
                # Target frequency spectrum of the window shifted by +1 (ending at t)
                x_cur_win = torch.cat((xw[:, 1:, :], yt.unsqueeze(1)), dim=1)
                spec_t = torch.fft.rfft(x_cur_win, dim=1, norm="ortho")
                ri_t = torch.stack((spec_t.real, spec_t.imag), dim=-1).permute(0, 2, 1, 3)

                pred_next, recon_ri, mask_reg = net(xw)
                loss_time = F.huber_loss(pred_next, yt, delta=1.0)
                loss_freq = F.huber_loss(recon_ri, ri_t, delta=1.0)
                loss = loss_time + self.freq_loss_weight * loss_freq + 0.02 * mask_reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

        net.eval()

        def residuals(x: np.ndarray, starts: np.ndarray) -> np.ndarray:
            res = np.zeros_like(x, dtype=np.float32)
            targs = _valid_forecast_targets(starts, self.window_size)
            bs = 512
            with torch.inference_mode():
                for s in range(0, len(targs), bs):
                    t_idx = targs[s : s + bs]
                    xw = torch.from_numpy(x[t_idx[:, None] + offs]).to(self.device)
                    yt = torch.from_numpy(x[t_idx]).to(self.device)
                    x_cur_win = torch.cat((xw[:, 1:, :], yt.unsqueeze(1)), dim=1)
                    spec_t = torch.fft.rfft(x_cur_win, dim=1, norm="ortho")
                    ri_t = torch.stack((spec_t.real, spec_t.imag), dim=-1).permute(0, 2, 1, 3)
                    pred_next, recon_ri, _ = net(xw)
                    # Dual-domain per-channel anomaly discrepancy (time + frequency)
                    e_time = torch.abs(yt - pred_next)
                    e_freq = torch.mean(torch.abs(ri_t - recon_ri), dim=(2, 3))
                    res[t_idx] = (e_time + self.freq_loss_weight * e_freq).cpu().numpy()
            return res

        va_res = residuals(x_va, va_starts)
        te_res = residuals(x_te, te_starts)
        return _val_normalize_topk(va_res, te_res, va_starts, te_starts, topk=self.topk, ewma_alpha=self.ewma_alpha)
