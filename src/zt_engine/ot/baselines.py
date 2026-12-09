"""Eight same-protocol, strictly unsupervised, zero-PA OT baselines on HAI 23.05.

Includes classical SPC/ML, deep learning, and top-venue ICS security baselines:
- `PCA-SPE`, `IsolationForest`, `Ridge-AR`
- `PASAD` (Aoudi et al., ACM CCS 2018)
- `USAD` (Audibert et al., ACM KDD 2020)
- `GDN-Lite` (Deng & Hooi, AAAI 2021)
- `SIMPLE` (Wolsing et al., ESORICS 2022)
- `GeCo` (Wolsing et al., USENIX Security 2025)

Every baseline obeys the exact same rules as StagePhy-Net V3:
- Fitted strictly on `Train` (zero attack labels, zero Val/Test leak)
- Operating thresholds frozen strictly on `Val-Benign` (`target_fpr=1%`)
- Evaluated strictly with non-PA `PR-AUC`, `R@0.1%/1%`, `eTaPR`, and `MTTD`
"""

from __future__ import annotations

import gc
import itertools
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from zt_engine.eval.metrics import calibrate_threshold
from zt_engine.ot.deep_tsad_baselines import CATCHBaseline, DCdetectorBaseline, ModernTCNBaseline
from zt_engine.ot.etl_hai import compute_segment_starts
from zt_engine.ot.metrics import compute_ot_full_metrics
from zt_engine.ot.models import causal_bounded_rcusum, causal_ewma, compute_causal_diff
from zt_engine.ot.schema import OTTelemetrySpec, default_max_gap_sec


def _prepare_cont(df: pd.DataFrame, spec: OTTelemetrySpec, max_gap_sec: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = df[spec.feature_columns].to_numpy(dtype=np.float32)
    gap = default_max_gap_sec(spec.sampling_hz) if max_gap_sec is None else float(max_gap_sec)
    starts = compute_segment_starts(df, max_gap_sec=gap)
    x = spec.transform_continuous(raw)
    dx = compute_causal_diff(x, starts)
    return x, dx, starts


def _normalize_topk_residuals(
    val_res: np.ndarray,
    test_res: np.ndarray,
    val_starts: np.ndarray,
    test_starts: np.ndarray,
    *,
    topk: int = 3,
    ewma_alpha: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Channel-wise Val-Benign upper-tail normalization + Top-k + causal EWMA (shared fair post-proc)."""
    q25, q50, q75, q90 = np.quantile(val_res, [0.25, 0.50, 0.75, 0.90], axis=0)
    scale = np.maximum(np.maximum(q90 - q50, q75 - q25), 1e-3)

    def reduce(res: np.ndarray, starts: np.ndarray) -> np.ndarray:
        z = np.minimum(np.maximum(0.0, (res.astype(np.float64) - q50[None, :]) / scale[None, :]), 50.0)
        kk = min(topk, z.shape[1])
        part = np.partition(z, z.shape[1] - kk, axis=1)[:, -kk:]
        score = part.mean(axis=1)
        return causal_ewma(score, starts, ewma_alpha) if ewma_alpha < 1.0 else score

    return reduce(val_res, val_starts), reduce(test_res, test_starts)


# ------------------------------------------------------------------ 1. PCA-SPE (Q + T^2)
class PCASPEBaseline:
    """Classical industrial multivariate statistical process control: PCA SPE (Q) + Hotelling T^2."""

    name = "PCA-SPE"

    def __init__(self, *, variance_ratio: float = 0.95, ewma_alpha: float = 0.25, seed: int = 42) -> None:
        self.variance_ratio = float(variance_ratio)
        self.ewma_alpha = float(ewma_alpha)
        self.seed = int(seed)
        self.pca: PCA | None = None
        self.eig_inv: np.ndarray | None = None
        self.q_med: float = 0.0
        self.q_scale: float = 1.0
        self.t2_med: float = 0.0
        self.t2_scale: float = 1.0

    def fit_and_score(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, spec: OTTelemetrySpec
    ) -> tuple[np.ndarray, np.ndarray]:
        x_tr, _, _ = _prepare_cont(train_df, spec)
        x_va, _, va_starts = _prepare_cont(val_df, spec)
        x_te, _, te_starts = _prepare_cont(test_df, spec)

        # Deterministic subsample if > 200K rows for fast SVD
        step = max(1, len(x_tr) // 200_000)
        self.pca = PCA(n_components=self.variance_ratio, svd_solver="full", random_state=self.seed)
        self.pca.fit(x_tr[::step].astype(np.float64))
        self.eig_inv = 1.0 / np.maximum(self.pca.explained_variance_, 1e-4)

        def qt2(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            z = self.pca.transform(x.astype(np.float64))
            recon = self.pca.inverse_transform(z)
            q = np.sum((x - recon) ** 2, axis=1)
            t2 = np.sum((z ** 2) * self.eig_inv[None, :], axis=1)
            return q, t2

        q_va, t2_va = qt2(x_va)
        q_te, t2_te = qt2(x_te)

        def robust_norm(va: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            q50, q90 = np.quantile(va, [0.50, 0.90])
            sc = max(float(q90 - q50), 1e-4)
            return np.maximum(0.0, (va - q50) / sc), np.maximum(0.0, (te - q50) / sc)

        qn_va, qn_te = robust_norm(q_va, q_te)
        tn_va, tn_te = robust_norm(t2_va, t2_te)
        va_score = causal_ewma(qn_va + 0.5 * tn_va, va_starts, self.ewma_alpha)
        te_score = causal_ewma(qn_te + 0.5 * tn_te, te_starts, self.ewma_alpha)
        return va_score, te_score


# ------------------------------------------------------------------ 2. IsolationForest
class OTIsolationForestBaseline:
    """Classical unsupervised Isolation Forest on standardized `[X, dX]` features."""

    name = "IsolationForest"

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        max_samples: int = 512,
        max_train_rows: int = 120_000,
        ewma_alpha: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_samples = int(max_samples)
        self.max_train_rows = int(max_train_rows)
        self.ewma_alpha = float(ewma_alpha)
        self.seed = int(seed)

    def fit_and_score(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, spec: OTTelemetrySpec
    ) -> tuple[np.ndarray, np.ndarray]:
        x_tr, dx_tr, _ = _prepare_cont(train_df, spec)
        x_va, dx_va, va_starts = _prepare_cont(val_df, spec)
        x_te, dx_te, te_starts = _prepare_cont(test_df, spec)

        f_tr = np.hstack([x_tr, dx_tr])
        step = max(1, len(f_tr) // self.max_train_rows)
        clf = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=min(self.max_samples, len(f_tr[::step])),
            random_state=self.seed,
            n_jobs=-1,
        )
        clf.fit(f_tr[::step])
        va_raw = -clf.score_samples(np.hstack([x_va, dx_va]))
        te_raw = -clf.score_samples(np.hstack([x_te, dx_te]))
        return causal_ewma(va_raw, va_starts, self.ewma_alpha), causal_ewma(te_raw, te_starts, self.ewma_alpha)


# ------------------------------------------------------------------ 3. Ridge-AR (Causal Linear Dynamics)
class RidgeARBaseline:
    """Strict causal linear autoregressive dynamics predictor `X_t ~ [X_{t-1}, X_{t-2}, X_{t-5}, X_{t-10}]`."""

    name = "Ridge-AR"

    def __init__(
        self,
        *,
        lags: Sequence[int] = (1, 2, 5, 10),
        ridge_lambda: float = 1e-1,
        topk: int = 3,
        ewma_alpha: float = 0.25,
    ) -> None:
        self.lags = tuple(sorted(int(l) for l in lags))
        self.ridge_lambda = float(ridge_lambda)
        self.topk = int(topk)
        self.ewma_alpha = float(ewma_alpha)

    def _lag_design(self, x: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, d = x.shape
        max_lag = self.lags[-1]
        # Mask valid rows that have all lags inside the same recording segment
        c = np.cumsum(starts.astype(np.int32))
        valid = np.zeros(n, dtype=bool)
        if n > max_lag:
            valid[max_lag:] = (c[max_lag:] - c[:-max_lag]) == 0
        cols = []
        for lag in self.lags:
            shifted = np.zeros_like(x)
            if n > lag:
                shifted[lag:] = x[:-lag]
            cols.append(shifted)
        return np.hstack(cols), valid

    def fit_and_score(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, spec: OTTelemetrySpec
    ) -> tuple[np.ndarray, np.ndarray]:
        x_tr, _, tr_starts = _prepare_cont(train_df, spec)
        x_va, _, va_starts = _prepare_cont(val_df, spec)
        x_te, _, te_starts = _prepare_cont(test_df, spec)

        d = x_tr.shape[1]
        p = d * len(self.lags)
        # Streaming normal equations on valid contiguous training rows
        xtx = np.zeros((p, p), dtype=np.float64)
        xty = np.zeros((p, d), dtype=np.float64)
        n_valid = 0
        chunk = 40_000
        max_lag = self.lags[-1]
        c_tr = np.cumsum(tr_starts.astype(np.int32))
        for s in range(max_lag, len(x_tr), chunk):
            e = min(s + chunk, len(x_tr))
            v = (c_tr[s:e] - c_tr[s - max_lag : e - max_lag]) == 0
            if not v.any():
                continue
            idx = np.flatnonzero(v) + s
            feats = np.hstack([x_tr[idx - lag] for lag in self.lags]).astype(np.float64)
            targ = x_tr[idx].astype(np.float64)
            xtx += feats.T @ feats
            xty += feats.T @ targ
            n_valid += len(idx)
        xtx /= max(n_valid, 1)
        xty /= max(n_valid, 1)
        w = np.linalg.solve(xtx + self.ridge_lambda * np.eye(p, dtype=np.float64), xty).astype(np.float32)

        def residuals(x: np.ndarray, starts: np.ndarray) -> np.ndarray:
            feats, valid = self._lag_design(x, starts)
            pred = feats @ w
            res = np.abs(x - pred)
            res[~valid] = 0.0
            return res

        va_res = residuals(x_va, va_starts)
        te_res = residuals(x_te, te_starts)
        return _normalize_topk_residuals(va_res, te_res, va_starts, te_starts, topk=self.topk, ewma_alpha=self.ewma_alpha)


# ------------------------------------------------------------------ 4. USAD (KDD'20 Adversarial Dual-AE)
class _USADNet(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int = 32) -> None:
        super().__init__()
        h = max(latent_dim * 2, min(128, in_dim // 2))
        self.encoder = nn.Sequential(nn.Linear(in_dim, h), nn.ReLU(), nn.Linear(h, latent_dim), nn.ReLU())
        self.dec1 = nn.Sequential(nn.Linear(latent_dim, h), nn.ReLU(), nn.Linear(h, in_dim))
        self.dec2 = nn.Sequential(nn.Linear(latent_dim, h), nn.ReLU(), nn.Linear(h, in_dim))

    def forward(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(w)
        w1 = self.dec1(z)
        w2 = self.dec2(z)
        w2_hat = self.dec2(self.encoder(w1))
        return w1, w2, w2_hat


class USADBaseline:
    """USAD (Audibert et al., KDD 2020) strictly causal sliding-window dual-decoder AE, zero PA."""

    name = "USAD"

    def __init__(
        self,
        *,
        window_size: int = 12,
        latent_dim: int = 32,
        epochs: int = 8,
        batch_size: int = 256,
        steps_per_epoch: int = 120,
        lr: float = 1e-3,
        alpha: float = 0.5,
        ewma_alpha: float = 0.25,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.window_size = int(window_size)
        self.latent_dim = int(latent_dim)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.lr = float(lr)
        self.alpha = float(alpha)
        self.ewma_alpha = float(ewma_alpha)
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.seed = int(seed)

    def _valid_ends(self, starts: np.ndarray) -> np.ndarray:
        w = self.window_size
        n = len(starts)
        if n < w:
            return np.zeros(0, dtype=np.int64)
        c = np.cumsum(starts.astype(np.int32))
        ok = (c[w - 1 :] - c[: n - w + 1]) == 0
        return (np.flatnonzero(ok) + (w - 1)).astype(np.int64)

    def _gather_windows(self, x: np.ndarray, ends: np.ndarray) -> np.ndarray:
        offs = np.arange(-self.window_size + 1, 1, dtype=np.int64)[None, :]
        idx = ends[:, None] + offs
        return x[idx].reshape(len(ends), -1)

    def fit_and_score(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, spec: OTTelemetrySpec
    ) -> tuple[np.ndarray, np.ndarray]:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        x_tr, _, tr_starts = _prepare_cont(train_df, spec)
        x_va, _, va_starts = _prepare_cont(val_df, spec)
        x_te, _, te_starts = _prepare_cont(test_df, spec)

        d = x_tr.shape[1]
        in_dim = d * self.window_size
        net = _USADNet(in_dim, self.latent_dim).to(self.device)
        opt1 = torch.optim.Adam(list(net.encoder.parameters()) + list(net.dec1.parameters()), lr=self.lr)
        opt2 = torch.optim.Adam(list(net.encoder.parameters()) + list(net.dec2.parameters()), lr=self.lr)

        tr_ends = self._valid_ends(tr_starts)
        for ep in range(1, self.epochs + 1):
            net.train()
            inv_ep = 1.0 / float(ep)
            for _ in range(self.steps_per_epoch):
                pick = rng.choice(tr_ends, size=min(self.batch_size, len(tr_ends)), replace=False)
                wb = torch.from_numpy(self._gather_windows(x_tr, pick)).to(self.device)
                # Phase 1: AE1
                w1, _, w2_hat = net(wb)
                loss1 = inv_ep * F.mse_loss(w1, wb) + (1.0 - inv_ep) * F.mse_loss(w2_hat, wb)
                opt1.zero_grad(set_to_none=True)
                loss1.backward()
                opt1.step()
                # Phase 2: AE2
                _, w2, w2_hat = net(wb)
                loss2 = inv_ep * F.mse_loss(w2, wb) - (1.0 - inv_ep) * F.mse_loss(w2_hat, wb)
                opt2.zero_grad(set_to_none=True)
                loss2.backward()
                opt2.step()

        net.eval()

        def score_arr(x: np.ndarray, starts: np.ndarray) -> np.ndarray:
            out = np.zeros(len(x), dtype=np.float64)
            ends = self._valid_ends(starts)
            bs = 1024
            with torch.inference_mode():
                for s in range(0, len(ends), bs):
                    e = ends[s : s + bs]
                    wb = torch.from_numpy(self._gather_windows(x, e)).to(self.device)
                    w1, _, w2_hat = net(wb)
                    s1 = torch.mean((wb - w1) ** 2, dim=1)
                    s2 = torch.mean((wb - w2_hat) ** 2, dim=1)
                    out[e] = (self.alpha * s1 + (1.0 - self.alpha) * s2).cpu().numpy()
            return causal_ewma(out, starts, self.ewma_alpha)

        va_s = score_arr(x_va, va_starts)
        te_s = score_arr(x_te, te_starts)
        return va_s, te_s


# ------------------------------------------------------------------ 5. GDN-Lite (AAAI'21 Graph Deviation Net)
class _GDNLiteNet(nn.Module):
    """Lightweight faithful Graph Deviation Network (Deng & Hooi, AAAI 2021)."""

    def __init__(self, n_nodes: int, window_size: int, *, embed_dim: int = 24, topk: int = 10) -> None:
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.window_size = int(window_size)
        self.embed_dim = int(embed_dim)
        self.topk = min(int(topk), max(1, n_nodes - 1))

        self.node_emb = nn.Parameter(torch.randn(n_nodes, embed_dim) * 0.1)
        self.val_proj = nn.Linear(window_size, embed_dim, bias=False)
        self.att_a = nn.Linear(2 * embed_dim, 1, bias=False)
        self.out_proj = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 1))

    def _topk_mask(self) -> torch.Tensor:
        norm_e = F.normalize(self.node_emb, dim=-1)
        sim = norm_e @ norm_e.t()
        sim.fill_diagonal_(-1e9)
        vals, idx = torch.topk(sim, k=self.topk, dim=-1)
        mask = torch.zeros_like(sim, dtype=torch.bool)
        mask.scatter_(1, idx, True)
        return mask

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        """Predict next tick `(B, N)` strictly from causal history `x_win: (B, W, N)`."""
        bsz = x_win.shape[0]
        h = self.val_proj(x_win.transpose(1, 2))  # (B, N, E)
        e = self.node_emb.unsqueeze(0).expand(bsz, -1, -1)  # (B, N, E)
        g = h + e  # fused node representation

        # Sparse top-k neighbor graph aggregation (memory-friendly O(B * N * K * E))
        norm_e = F.normalize(self.node_emb, dim=-1)
        sim = norm_e @ norm_e.t()
        sim.fill_diagonal_(-1e9)
        _, nbr_idx = torch.topk(sim, k=self.topk, dim=-1)  # (N, K)

        g_i = g.unsqueeze(2).expand(-1, -1, self.topk, -1)  # (B, N, K, E)
        g_j = g[:, nbr_idx, :]  # (B, N, K, E)
        h_j = h[:, nbr_idx, :]  # (B, N, K, E)
        logits = F.leaky_relu(self.att_a(torch.cat((g_i, g_j), dim=-1)).squeeze(-1), 0.2)  # (B, N, K)
        alpha = torch.softmax(logits, dim=-1).unsqueeze(-1)
        agg = F.relu(torch.sum(alpha * h_j, dim=2))  # (B, N, E)
        pred = self.out_proj(agg * e).squeeze(-1)  # (B, N)
        return pred


class GDNLiteBaseline:
    """GDN-Lite (AAAI'21) strictly causal graph forecasting + Val-Benign IQR residual scoring, zero PA."""

    name = "GDN-Lite"

    def __init__(
        self,
        *,
        window_size: int = 16,
        embed_dim: int = 24,
        graph_topk: int = 10,
        epochs: int = 8,
        batch_size: int = 256,
        steps_per_epoch: int = 120,
        lr: float = 2e-3,
        score_topk: int = 3,
        ewma_alpha: float = 0.25,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.window_size = int(window_size)
        self.embed_dim = int(embed_dim)
        self.graph_topk = int(graph_topk)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.lr = float(lr)
        self.score_topk = int(score_topk)
        self.ewma_alpha = float(ewma_alpha)
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.seed = int(seed)

    def _valid_targets(self, starts: np.ndarray) -> np.ndarray:
        w = self.window_size
        n = len(starts)
        if n <= w:
            return np.zeros(0, dtype=np.int64)
        c = np.cumsum(starts.astype(np.int32))
        ok = (c[w:] - c[:-w]) == 0
        return (np.flatnonzero(ok) + w).astype(np.int64)

    def fit_and_score(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, spec: OTTelemetrySpec
    ) -> tuple[np.ndarray, np.ndarray]:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        x_tr, _, tr_starts = _prepare_cont(train_df, spec)
        x_va, _, va_starts = _prepare_cont(val_df, spec)
        x_te, _, te_starts = _prepare_cont(test_df, spec)

        d = x_tr.shape[1]
        net = _GDNLiteNet(d, self.window_size, embed_dim=self.embed_dim, topk=self.graph_topk).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        tr_targs = self._valid_targets(tr_starts)
        offs = np.arange(-self.window_size, 0, dtype=np.int64)[None, :]

        for _ in range(self.epochs):
            net.train()
            for _ in range(self.steps_per_epoch):
                pick = rng.choice(tr_targs, size=min(self.batch_size, len(tr_targs)), replace=False)
                xw = torch.from_numpy(x_tr[pick[:, None] + offs]).to(self.device)
                yt = torch.from_numpy(x_tr[pick]).to(self.device)
                pred = net(xw)
                loss = F.huber_loss(pred, yt, delta=1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

        net.eval()

        def residuals(x: np.ndarray, starts: np.ndarray) -> np.ndarray:
            res = np.zeros_like(x, dtype=np.float32)
            targs = self._valid_targets(starts)
            bs = 1024
            with torch.inference_mode():
                for s in range(0, len(targs), bs):
                    t_idx = targs[s : s + bs]
                    xw = torch.from_numpy(x[t_idx[:, None] + offs]).to(self.device)
                    pred = net(xw).cpu().numpy()
                    res[t_idx] = np.abs(x[t_idx] - pred)
            return res

        va_res = residuals(x_va, va_starts)
        te_res = residuals(x_te, te_starts)
        return _normalize_topk_residuals(
            va_res, te_res, va_starts, te_starts, topk=self.score_topk, ewma_alpha=self.ewma_alpha
        )


# ------------------------------------------------------------------ 6. PASAD (ACM CCS'18 SSA Departure)
class PASADBaseline:
    """PASAD (Aoudi et al., ACM CCS 2018) multi-sensor SSA signal-subspace departure score, zero PA."""

    name = "PASAD"

    def __init__(
        self,
        *,
        window_len: int = 16,
        subspace_dim: int = 4,
        max_train_windows: int = 25_000,
        topk: int = 3,
        ewma_alpha: float = 0.25,
    ) -> None:
        self.window_len = max(4, int(window_len))
        self.subspace_dim = max(1, min(int(subspace_dim), self.window_len - 1))
        self.max_train_windows = int(max_train_windows)
        self.topk = int(topk)
        self.ewma_alpha = float(ewma_alpha)

    def _valid_end_mask(self, starts: np.ndarray) -> np.ndarray:
        n = len(starts)
        L = self.window_len
        valid = np.zeros(n, dtype=bool)
        if n < L:
            return valid
        c = np.cumsum(starts.astype(np.int32))
        valid[L - 1 :] = (c[L - 1 :] - c[: n - L + 1]) == 0
        return valid

    def fit_and_score(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, spec: OTTelemetrySpec
    ) -> tuple[np.ndarray, np.ndarray]:
        x_tr, _, tr_starts = _prepare_cont(train_df, spec)
        x_va, _, va_starts = _prepare_cont(val_df, spec)
        x_te, _, te_starts = _prepare_cont(test_df, spec)

        L = self.window_len
        r = self.subspace_dim
        d = x_tr.shape[1]

        tr_valid_idx = np.flatnonzero(self._valid_end_mask(tr_starts))
        va_valid = self._valid_end_mask(va_starts)
        te_valid = self._valid_end_mask(te_starts)

        va_dep = np.zeros((len(x_va), d), dtype=np.float32)
        te_dep = np.zeros((len(x_te), d), dtype=np.float32)
        if d == 0 or tr_valid_idx.size < L:
            return _normalize_topk_residuals(va_dep, te_dep, va_starts, te_starts, topk=self.topk, ewma_alpha=self.ewma_alpha)

        step = max(1, tr_valid_idx.size // self.max_train_windows)
        tr_pick = tr_valid_idx[::step] - (L - 1)  # start positions in sliding_window_view

        for j in range(d):
            w_tr_all = sliding_window_view(x_tr[:, j], L)
            w_tr = w_tr_all[tr_pick].astype(np.float64)
            mean_v = w_tr.mean(axis=0)
            w_centered = w_tr - mean_v[None, :]
            cov = (w_centered.T @ w_centered) / max(len(w_tr), 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            u_sig = eigvecs[:, -r:]  # top-r eigenvectors (L, r)
            # PASAD CCS'18: project trajectory vector into signal subspace and measure squared departure from centroid
            centroid_proj = mean_v @ u_sig  # (r,)

            for x_arr, valid_m, out_dep in ((x_va, va_valid, va_dep), (x_te, te_valid, te_dep)):
                if len(x_arr) < L:
                    continue
                w_all = sliding_window_view(x_arr[:, j], L)
                # Chunked projection to keep peak memory tiny
                n_w = len(w_all)
                dep_j = np.zeros(len(x_arr), dtype=np.float32)
                chunk = 60_000
                for s in range(0, n_w, chunk):
                    e = min(s + chunk, n_w)
                    proj = w_all[s:e].astype(np.float64) @ u_sig
                    diff = proj - centroid_proj[None, :]
                    dep_j[s + L - 1 : e + L - 1] = np.sum(diff * diff, axis=1).astype(np.float32)
                dep_j[~valid_m] = 0.0
                out_dep[:, j] = dep_j

        return _normalize_topk_residuals(va_dep, te_dep, va_starts, te_starts, topk=self.topk, ewma_alpha=self.ewma_alpha)


# ------------------------------------------------------------------ 7. SIMPLE (ESORICS'22 4-Heuristic ICS IDS)
class SIMPLEBaseline:
    """SIMPLE (Wolsing et al., ESORICS 2022) domain-agnostic 4-heuristic ICS detector, zero PA.

    Implements the 4 core SIMPLE process-physics heuristics strictly fitted on `Train`:
    1. Min-max excursion across continuous & discrete channels
    2. Max 1-step gradient (rate-of-change) excursion across continuous channels
    3. Steady-time (sensor freeze) duration excursion on active continuous channels
    4. Pairwise linear correlation invariant residuals (`|rho| >= 0.75`)
    """

    name = "SIMPLE"

    def __init__(self, *, corr_threshold: float = 0.75, ewma_alpha: float = 0.25) -> None:
        self.corr_threshold = float(corr_threshold)
        self.ewma_alpha = float(ewma_alpha)

    @staticmethod
    def _steady_run_lengths(dx_abs: np.ndarray, starts: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """Strictly causal consecutive steady/frozen tick counter resetting at segment boundaries."""
        n, d = dx_abs.shape
        runs = np.zeros((n, d), dtype=np.int32)
        if n == 0 or d == 0:
            return runs
        frozen = dx_abs <= eps
        cur = np.zeros(d, dtype=np.int32)
        for t in range(n):
            if starts[t]:
                cur.fill(0)
            else:
                cur = np.where(frozen[t], cur + 1, 0)
            runs[t] = cur
        return runs

    def fit_and_score(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, spec: OTTelemetrySpec
    ) -> tuple[np.ndarray, np.ndarray]:
        cols = spec.feature_columns
        dyn_idx = np.asarray(sorted(spec.continuous_indices + spec.discrete_indices), dtype=int)
        cont_idx = np.asarray(spec.continuous_indices, dtype=int)

        raw_tr = train_df[cols].to_numpy(dtype=np.float32)
        raw_va = val_df[cols].to_numpy(dtype=np.float32)
        raw_te = test_df[cols].to_numpy(dtype=np.float32)

        gap = default_max_gap_sec(spec.sampling_hz)
        tr_starts = compute_segment_starts(train_df, max_gap_sec=gap)
        va_starts = compute_segment_starts(val_df, max_gap_sec=gap)
        te_starts = compute_segment_starts(test_df, max_gap_sec=gap)

        # Heuristic 1: Min-Max bounds on all dynamic channels
        tr_dyn = raw_tr[:, dyn_idx].astype(np.float64)
        lo_dyn = np.min(tr_dyn, axis=0)
        hi_dyn = np.max(tr_dyn, axis=0)
        span_dyn = np.maximum(hi_dyn - lo_dyn, np.maximum(np.std(tr_dyn, axis=0), 1e-3))

        def h_minmax(raw: np.ndarray) -> np.ndarray:
            v = raw[:, dyn_idx].astype(np.float64)
            exc = np.maximum(0.0, np.maximum(lo_dyn[None, :] - v, v - hi_dyn[None, :])) / span_dyn[None, :]
            return np.max(exc, axis=1) if exc.shape[1] > 0 else np.zeros(len(raw), dtype=np.float64)

        # Heuristic 2: Max gradient on continuous channels
        x_tr = spec.transform_continuous(raw_tr)
        x_va = spec.transform_continuous(raw_va)
        x_te = spec.transform_continuous(raw_te)
        dx_tr = np.abs(compute_causal_diff(x_tr, tr_starts))
        dx_va = np.abs(compute_causal_diff(x_va, va_starts))
        dx_te = np.abs(compute_causal_diff(x_te, te_starts))
        valid_tr = ~tr_starts
        g_max = np.max(dx_tr[valid_tr], axis=0) if valid_tr.any() and dx_tr.shape[1] > 0 else np.ones(dx_tr.shape[1])
        g_scale = np.maximum(g_max, 1e-2)

        def h_grad(dx_abs: np.ndarray) -> np.ndarray:
            if dx_abs.shape[1] == 0:
                return np.zeros(len(dx_abs), dtype=np.float64)
            exc = np.maximum(0.0, dx_abs.astype(np.float64) - g_max[None, :]) / g_scale[None, :]
            return np.max(exc, axis=1)

        # Heuristic 3: Steady-time (freeze) on active continuous channels (> 5% ticks moving in Train)
        active_mask = (dx_tr[valid_tr] > 1e-6).mean(axis=0) > 0.05 if valid_tr.any() and dx_tr.shape[1] > 0 else np.zeros(0, dtype=bool)
        active_pos = np.flatnonzero(active_mask)
        if active_pos.size > 0:
            tr_runs = self._steady_run_lengths(dx_tr[:, active_pos], tr_starts)
            max_steady = np.maximum(np.max(tr_runs, axis=0).astype(np.float64), 5.0)
            va_runs = self._steady_run_lengths(dx_va[:, active_pos], va_starts)
            te_runs = self._steady_run_lengths(dx_te[:, active_pos], te_starts)
            va_h3 = np.max(np.maximum(0.0, va_runs - max_steady[None, :]) / max_steady[None, :], axis=1)
            te_h3 = np.max(np.maximum(0.0, te_runs - max_steady[None, :]) / max_steady[None, :], axis=1)
        else:
            va_h3 = np.zeros(len(raw_va), dtype=np.float64)
            te_h3 = np.zeros(len(raw_te), dtype=np.float64)

        # Heuristic 4: Pairwise linear correlation residuals (|rho| >= corr_threshold)
        dc = len(cont_idx)
        pairs: list[tuple[int, int, float, float, float]] = []
        if dc >= 2:
            step = max(1, len(x_tr) // 60_000)
            xs = x_tr[::step].astype(np.float64)
            xc = xs - xs.mean(axis=0, keepdims=True)
            std = np.maximum(xc.std(axis=0, keepdims=True), 1e-6)
            corr = (xc / std).T @ (xc / std) / max(len(xs), 1)
            np.fill_diagonal(corr, 0.0)
            for j in range(dc):
                partner = int(np.argmax(np.abs(corr[j])))
                if abs(float(corr[j, partner])) < self.corr_threshold:
                    continue
                xp = xs[:, partner]
                yj = xs[:, j]
                vx = float(np.var(xp))
                if vx < 1e-8:
                    continue
                slope = float(np.cov(xp, yj, bias=True)[0, 1] / vx)
                intercept = float(np.mean(yj) - slope * np.mean(xp))
                r_tr = np.abs(yj - (slope * xp + intercept))
                r_scale = max(float(np.std(r_tr)), float(np.quantile(r_tr, 0.90)), 1e-2)
                pairs.append((j, partner, slope, intercept, r_scale))

        def h_corr(x_arr: np.ndarray) -> np.ndarray:
            if not pairs:
                return np.zeros(len(x_arr), dtype=np.float64)
            acc = np.zeros((len(x_arr), len(pairs)), dtype=np.float64)
            for idx_p, (j, p, slope, intercept, r_scale) in enumerate(pairs):
                acc[:, idx_p] = np.abs(x_arr[:, j].astype(np.float64) - (slope * x_arr[:, p].astype(np.float64) + intercept)) / r_scale
            # Top-3 pairwise residual mean (reduces single-sensor drift spikes)
            kk = min(3, acc.shape[1])
            return np.partition(acc, acc.shape[1] - kk, axis=1)[:, -kk:].mean(axis=1)

        va_parts = [h_minmax(raw_va), h_grad(dx_va), va_h3, h_corr(x_va)]
        te_parts = [h_minmax(raw_te), h_grad(dx_te), te_h3, h_corr(x_te)]

        va_total = np.zeros(len(raw_va), dtype=np.float64)
        te_total = np.zeros(len(raw_te), dtype=np.float64)
        for vp, tp in zip(va_parts, te_parts):
            q50, q95 = np.quantile(vp, [0.50, 0.95])
            sc = max(float(q95 - q50), 0.25)
            va_total += np.minimum(np.maximum(0.0, (vp - q50) / sc), 30.0)
            te_total += np.minimum(np.maximum(0.0, (tp - q50) / sc), 30.0)

        return causal_ewma(va_total, va_starts, self.ewma_alpha), causal_ewma(te_total, te_starts, self.ewma_alpha)


# ------------------------------------------------------------------ 8. GeCo (USENIX Security 2025)
class GeCoBaseline:
    """Faithful GeCo (Wolsing et al., USENIX Security 2025) baseline under zero-PA / Val-Benign protocol.

    Faithfully implements GeCo Sec. 4.2-4.3 & Appendix A.1:
    - Fits `x_t^i = a_i * x_{t-1}^i + B(u_{t-1})` testing additive `B+` and multiplicative `B*`
      templates up to `k <= 3` on the first 80% of `Train` and selecting lowest MSE on 100% of `Train`.
      Pre-screens top-M correlated candidates (incl. discrete actuators) to avoid 1.3-day brute force
      while preserving exact closed-form least-squares optimality over both `B+` and `B*`.
    - Computes GeCo's exact per-variable drift `delta_i = mean(|e_i|) + std(|e_i|)` and raw threshold
      `T_raw_i = max(CUSUM_i)` on `Train` (or `Val` when `calibrate_cusum_on_val=True` for controlled
      ablation), bounded with HAI growth factor `G = 1.44` (GeCo Table 6).
    - Outputs continuous plant score `max_i(CUSUM_i(t) / T_raw_i)`, so thresholding at `S` calibrated
      on `Val-Benign` (`1% FPR`) is mathematically equivalent to GeCo Eq. 5 with zero test leakage.
    """

    name = "GeCo"

    def __init__(
        self,
        *,
        max_k: int = 3,
        top_m_candidates: int = 8,
        growth_factor_g: float = 1.44,
        max_fit_rows: int = 45_000,
        calibrate_cusum_on_val: bool = False,
        target_val_fpr: float = 0.01,
        name: str | None = None,
    ) -> None:
        self.max_k = max(1, min(3, int(max_k)))
        self.top_m_candidates = max(2, int(top_m_candidates))
        self.growth_factor_g = float(growth_factor_g)
        self.max_fit_rows = int(max_fit_rows)
        self.calibrate_cusum_on_val = bool(calibrate_cusum_on_val)
        self.target_val_fpr = float(target_val_fpr)
        if name is not None:
            self.name = str(name)
        elif self.calibrate_cusum_on_val:
            self.name = "GeCo-ValCal"
        # Saved diagnostics (equations, calibrated S, average k)
        self.models_: list[tuple[str, tuple[int, ...], np.ndarray]] = []
        self.calibrated_S_: float = 1.0

    @staticmethod
    def _build_design(
        mode: str,
        self_col: np.ndarray,
        u_prev: np.ndarray,
        combo: tuple[int, ...],
    ) -> np.ndarray:
        n = len(self_col)
        ones = np.ones((n, 1), dtype=np.float64)
        if mode == "self" or not combo:
            return np.column_stack((self_col, ones))
        if mode == "add":
            return np.column_stack((self_col, ones, u_prev[:, list(combo)]))
        # Multiplicative template B*(u) = b0 + b1 * prod(u_j)
        prod = np.prod(u_prev[:, list(combo)], axis=1)
        return np.column_stack((self_col, ones, prod))

    def _fit_equations(
        self,
        x_tr: np.ndarray,
        u_tr: np.ndarray,
        tr_starts: np.ndarray,
    ) -> None:
        valid = np.flatnonzero(~tr_starts)
        valid = valid[valid >= 1]
        dc = x_tr.shape[1]
        du = u_tr.shape[1]
        self.models_ = []
        if dc == 0 or valid.size < 20:
            self.models_ = [("self", (), np.array([1.0, 0.0], dtype=np.float64)) for _ in range(dc)]
            return

        step = max(1, valid.size // self.max_fit_rows)
        idx = valid[::step]
        n_fit = max(10, int(0.80 * len(idx)))  # Exact GeCo Appx. A.1: 80% fit, 100% MSE selection

        x_cur = x_tr[idx].astype(np.float64)
        x_prev = x_tr[idx - 1].astype(np.float64)
        u_prev = u_tr[idx - 1].astype(np.float64)

        # Correlation screening strictly on first 80% of Train
        xp80 = x_prev[:n_fit]
        xc80 = x_cur[:n_fit]
        up80 = u_prev[:n_fit]
        yd80 = xc80 - xp80

        yd_u = (yd80 - yd80.mean(axis=0, keepdims=True)) / np.maximum(yd80.std(axis=0, keepdims=True), 1e-6)
        xc_u = (xc80 - xc80.mean(axis=0, keepdims=True)) / np.maximum(xc80.std(axis=0, keepdims=True), 1e-6)
        up_u = (up80 - up80.mean(axis=0, keepdims=True)) / np.maximum(up80.std(axis=0, keepdims=True), 1e-6)
        corr = np.abs((yd_u.T @ up_u) / n_fit) + 0.5 * np.abs((xc_u.T @ up_u) / n_fit)

        # Precompute ridge eyes for small dimensions (p <= 6)
        eyes = {p: 1e-4 * np.eye(p, dtype=np.float64) for p in range(1, 8)}

        for i in range(dc):
            row_corr = corr[i].copy()
            row_corr[i] = -1.0  # exclude self from external drivers u_{t-1}
            m_pick = min(self.top_m_candidates, max(0, du - 1))
            cands = np.argsort(-row_corr)[:m_pick].tolist() if m_pick > 0 else []

            y_all = x_cur[:, i]
            y_80 = y_all[:n_fit]
            self_all = x_prev[:, i]
            self_80 = self_all[:n_fit]

            best_mse = float("inf")
            best_spec: tuple[str, tuple[int, ...], np.ndarray] = ("self", (), np.array([1.0, 0.0], dtype=np.float64))

            # Candidate 0: self-only persistence
            d_all = self._build_design("self", self_all, u_prev, ())
            d_80 = d_all[:n_fit]
            w = np.linalg.solve(d_80.T @ d_80 + eyes[d_80.shape[1]], d_80.T @ y_80)
            mse = float(np.mean((y_all - d_all @ w) ** 2))
            best_mse = mse
            best_spec = ("self", (), w)

            # Evaluate exact GeCo templates B+ (additive) and B* (multiplicative) up to k <= max_k
            for k in range(1, min(self.max_k, len(cands)) + 1):
                for combo in itertools.combinations(cands, k):
                    for mode in (("add",) if k == 1 else ("add", "mul")):
                        d_all = self._build_design(mode, self_all, u_prev, combo)
                        d_80 = d_all[:n_fit]
                        p = d_80.shape[1]
                        w = np.linalg.solve(d_80.T @ d_80 + eyes[p], d_80.T @ y_80)
                        err = y_all - d_all @ w
                        mse = float(np.mean(err * err))
                        if mse < best_mse * 0.9995:
                            best_mse = mse
                            best_spec = (mode, combo, w)

            self.models_.append(best_spec)

    def _predict_abs_residuals(
        self,
        x: np.ndarray,
        u: np.ndarray,
        starts: np.ndarray,
    ) -> np.ndarray:
        n, dc = x.shape
        res = np.zeros((n, dc), dtype=np.float64)
        if n <= 1 or dc == 0:
            return res
        x_prev = x[:-1].astype(np.float64)
        u_prev = u[:-1].astype(np.float64)
        for i, (mode, combo, w) in enumerate(self.models_):
            d_mat = self._build_design(mode, x_prev[:, i], u_prev, combo)
            pred = d_mat @ w
            res[1:, i] = np.abs(x[1:, i].astype(np.float64) - pred)
        res[starts] = 0.0
        return res

    def fit_equations_on_train(self, train_df: pd.DataFrame, spec: OTTelemetrySpec) -> tuple[np.ndarray, np.ndarray]:
        """Fit GeCo equations strictly on `Train` and return `(res_tr, tr_starts)` for reuse."""
        cols = spec.feature_columns
        raw = train_df[cols].to_numpy(dtype=np.float32)
        tr_starts = compute_segment_starts(train_df, max_gap_sec=default_max_gap_sec(spec.sampling_hz))
        xc = spec.transform_continuous(raw)
        md = spec.transform_discrete(raw)
        u = np.hstack([xc, md]) if md.shape[1] > 0 else xc
        self._fit_equations(xc, u, tr_starts)
        res_tr = self._predict_abs_residuals(xc, u, tr_starts)
        return res_tr, tr_starts

    def score_with_fitted_equations(
        self,
        res_tr: np.ndarray,
        tr_starts: np.ndarray,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        spec: OTTelemetrySpec,
        *,
        calibrate_cusum_on_val: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run exact GeCo bounded CUSUM calibration + blind scoring using already-fitted Train equations."""
        cols = spec.feature_columns
        use_val = self.calibrate_cusum_on_val if calibrate_cusum_on_val is None else bool(calibrate_cusum_on_val)
        gap = default_max_gap_sec(spec.sampling_hz)

        def prep_res(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            raw = df[cols].to_numpy(dtype=np.float32)
            starts = compute_segment_starts(df, max_gap_sec=gap)
            xc = spec.transform_continuous(raw)
            md = spec.transform_discrete(raw)
            u = np.hstack([xc, md]) if md.shape[1] > 0 else xc
            return self._predict_abs_residuals(xc, u, starts), starts

        res_va, va_starts = prep_res(val_df)
        res_te, te_starts = prep_res(test_df)

        # GeCo Appx. A.1 & Eq. 4-5: delta = mean(|e|) + std(|e|), T_raw = max(CUSUM)
        cal_res = res_va if use_val else res_tr
        cal_starts = va_starts if use_val else tr_starts
        valid_cal = ~cal_starts
        if valid_cal.any() and cal_res.shape[1] > 0:
            delta = np.mean(cal_res[valid_cal], axis=0) + np.std(cal_res[valid_cal], axis=0)
        else:
            delta = np.ones(cal_res.shape[1], dtype=np.float64)
        delta = np.maximum(delta, 1e-4)

        huge_cap = np.full_like(delta, 1e12)
        c_cal = causal_bounded_rcusum(cal_res, cal_starts, delta, huge_cap)
        t_raw = np.maximum(np.max(c_cal, axis=0), 2.0 * delta) if c_cal.size > 0 else np.ones(0, dtype=np.float64)

        if t_raw.size == 0:
            return np.zeros(len(val_df), dtype=np.float64), np.zeros(len(test_df), dtype=np.float64)

        # Two-pass Val-Benign calibration of GeCo's scaling factor S (with exact bounded CUSUM cap = S*T_raw + G*delta)
        c_va_unb = causal_bounded_rcusum(res_va, va_starts, delta, huge_cap)
        score_va_unb = np.max(c_va_unb / t_raw[None, :], axis=1)
        s_init = max(float(calibrate_threshold(score_va_unb, self.target_val_fpr)), 0.1)

        cap = s_init * t_raw + self.growth_factor_g * delta
        c_va = causal_bounded_rcusum(res_va, va_starts, delta, cap)
        score_va = np.max(c_va / t_raw[None, :], axis=1)
        s_final = max(float(calibrate_threshold(score_va, self.target_val_fpr)), 0.1)
        self.calibrated_S_ = s_final

        # Final bounded CUSUM with frozen Val-calibrated S and GeCo Table 6 HAI growth factor G
        cap_final = s_final * t_raw + self.growth_factor_g * delta
        c_va_f = causal_bounded_rcusum(res_va, va_starts, delta, cap_final)
        c_te_f = causal_bounded_rcusum(res_te, te_starts, delta, cap_final)
        return np.max(c_va_f / t_raw[None, :], axis=1), np.max(c_te_f / t_raw[None, :], axis=1)

    def fit_and_score(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, spec: OTTelemetrySpec
    ) -> tuple[np.ndarray, np.ndarray]:
        res_tr, tr_starts = self.fit_equations_on_train(train_df, spec)
        return self.score_with_fitted_equations(res_tr, tr_starts, val_df, test_df, spec)


def run_all_ot_baselines(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    spec: OTTelemetrySpec,
    *,
    target_val_fpr: float = 0.01,
    device: str = "cpu",
    seed: int = 42,
    quick: bool = False,
    include_deep_tsad: bool = False,
    only_deep_tsad: bool = False,
) -> dict[str, Any]:
    """Run all 9 (or 12 with DCdetector/ModernTCN/CATCH) OT baselines under exact non-PA protocol."""
    y_test = test_df["eval_is_attack"].to_numpy(dtype=bool)
    segs = test_df["segment_id"].astype(str).to_numpy()
    ep_dl = 3 if quick else 8
    steps_dl = 40 if quick else 120
    ep_deep = 2 if quick else 10
    steps_deep = 25 if quick else 150

    core_models = [
        PCASPEBaseline(seed=seed),
        OTIsolationForestBaseline(n_estimators=100 if quick else 200, max_train_rows=40_000 if quick else 120_000, seed=seed),
        PASADBaseline(max_train_windows=5_000 if quick else 25_000),
        RidgeARBaseline(),
        USADBaseline(epochs=ep_dl, steps_per_epoch=steps_dl, device=device, seed=seed),
        GDNLiteBaseline(epochs=ep_dl, steps_per_epoch=steps_dl, device=device, seed=seed),
        SIMPLEBaseline(),
        GeCoBaseline(
            top_m_candidates=5 if quick else 8,
            max_fit_rows=5_000 if quick else 45_000,
            calibrate_cusum_on_val=False,
            target_val_fpr=target_val_fpr,
            name="GeCo",
        ),
        GeCoBaseline(
            top_m_candidates=5 if quick else 8,
            max_fit_rows=5_000 if quick else 45_000,
            calibrate_cusum_on_val=True,
            target_val_fpr=target_val_fpr,
            name="GeCo-ValCal",
        ),
    ]
    deep_models = [
        DCdetectorBaseline(epochs=ep_deep, steps_per_epoch=steps_deep, device=device, seed=seed),
        ModernTCNBaseline(epochs=ep_deep, steps_per_epoch=steps_deep, device=device, seed=seed),
        CATCHBaseline(epochs=ep_deep, steps_per_epoch=steps_deep, device=device, seed=seed),
    ]
    if only_deep_tsad:
        models = deep_models
    elif include_deep_tsad:
        models = core_models + deep_models
    else:
        models = core_models

    results: dict[str, Any] = {}
    for m in models:
        t0 = time.perf_counter()
        val_score, test_score = m.fit_and_score(train_df, val_df, test_df, spec)
        dt = time.perf_counter() - t0
        thr = calibrate_threshold(val_score, target_val_fpr)
        metrics = compute_ot_full_metrics(
            y_test,
            test_score,
            thr,
            segment_ids=segs,
            sampling_hz=spec.sampling_hz,
        )
        metrics["runtime_sec"] = float(dt)
        metrics["ms_per_test_tick"] = float(1000.0 * dt / max(len(test_df), 1))
        metrics["val_calibrated_fpr_target"] = float(target_val_fpr)
        if isinstance(m, GeCoBaseline):
            metrics["geco_calibrated_S"] = float(m.calibrated_S_)
            metrics["geco_growth_factor_G"] = float(m.growth_factor_g)
        results[m.name] = metrics
        del val_score, test_score
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results
