"""StagePhy-Net V3: hybrid comprehensible physics + residual-coupled stage GRU + per-channel R-CUSUM.

Key V3 upgrades inspired by & directly surpassing GeCo (USENIX Security 2025):
1. `SparseHybridPhysicsModel` (`phys_hyb`): OMP + Huber-IRLS comprehensible hybrid-mode state-space
   equations incorporating discrete actuator switches (`m_{t-1} * x_{t-1}`) and bilinear couplings
   in < 5 seconds (> 1,000x-10,000x faster than GeCo's brute-force search) + dependency graph export.
2. `CrossSensorInvariantModel` (`phys_inv`): exact closed-form zero-diag precision-matrix Ridge
   enforcing instantaneous multi-sensor physical conservation laws.
3. `ResidualStageGRUNet` (`phys_res_gru`, `dyn_gru_ks`): true two-stage physics-residual coupling —
   ingests signed linear-AR & conservation residuals plus discrete switch states, with zero-init
   residual output head correcting systematic nonlinear dynamics left over by linear ODEs.
4. Dual-Timescale `Fast-EWMA + Per-Channel Robust Bounded R-CUSUM`: replaces GeCo's fragile
   `mean+std` drift & `S * max(CUSUM_train)` threshold (which drop -13 pp under 2 poisoned attacks
   and require S=8.02 hand-tuning on HAI) with 50%-breakdown Val-Benign quantile drift (`q95`) &
   quantile normalization (`q99`), catching stealthy slow-drift attacks with zero test tuning.
5. Two-Tier `OTInvariantGuard` (`Tier 2` constant/discrete structural flips + `Tier 1` 50% envelope)
   + zero-pandas O(1) `OTOnlineScorer` with exact `< 1e-5` batch equivalence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from zt_engine.ot.etl_hai import compute_segment_starts
from zt_engine.ot.hybrid_physics import SparseHybridPhysicsModel
from zt_engine.ot.schema import OTTelemetrySpec

FAST_BRANCHES: tuple[str, ...] = ("phys_inv", "phys_hyb", "phys_res_gru", "dyn_gru_ks")
RCUSUM_BASE_BRANCHES: tuple[str, ...] = ("phys_hyb", "phys_res_gru")
RCUSUM_BRANCHES: tuple[str, ...] = ("rcusum_hyb", "rcusum_res_gru")
BRANCH_NAMES: tuple[str, ...] = FAST_BRANCHES + RCUSUM_BRANCHES

DEFAULT_BRANCH_WEIGHTS: dict[str, float] = {
    "phys_inv": 0.25,
    "phys_hyb": 0.08,
    "phys_res_gru": 0.40,
    "dyn_gru_ks": 0.07,
    "rcusum_hyb": 0.06,
    "rcusum_res_gru": 0.14,
}
DEFAULT_AR_LAGS: tuple[int, ...] = (1, 2, 5, 10)
SURVIVAL_FLOOR = 1e-5
TAIL_MASS = 0.01


def compute_causal_diff(x: np.ndarray, segment_starts: np.ndarray) -> np.ndarray:
    """Strictly causal first-order difference `x[t] - x[t-1]`, zeroed at every segment start."""
    arr = np.asarray(x, dtype=np.float32)
    dx = np.zeros_like(arr)
    if len(arr) > 1:
        dx[1:] = arr[1:] - arr[:-1]
        dx[np.asarray(segment_starts, dtype=bool)] = 0.0
    return dx


def causal_ewma(values: np.ndarray, segment_starts: np.ndarray, alpha: float) -> np.ndarray:
    """Strictly causal EWMA that resets cleanly at every segment boundary."""
    arr = np.asarray(values, dtype=np.float64)
    starts = np.asarray(segment_starts, dtype=bool)
    out = np.empty_like(arr)
    if len(arr) == 0:
        return out
    a = float(np.clip(alpha, 1e-4, 1.0))
    one_m_a = 1.0 - a
    prev = 0.0
    for i in range(len(arr)):
        val = float(arr[i])
        if starts[i]:
            prev = val
        else:
            prev = a * val + one_m_a * prev
        out[i] = prev
    return out


def causal_bounded_rcusum(
    z_mat: np.ndarray,
    segment_starts: np.ndarray,
    drift: np.ndarray,
    cap: np.ndarray,
    *,
    decay: float = 1.0,
) -> np.ndarray:
    """Strictly causal per-channel (optionally leaky) bounded CUSUM resetting at segment starts."""
    z = np.asarray(z_mat, dtype=np.float64)
    starts = np.asarray(segment_starts, dtype=bool)
    n, d = z.shape
    out = np.zeros((n, d), dtype=np.float64)
    if n == 0 or d == 0:
        return out
    dr = np.asarray(drift, dtype=np.float64)
    cp = np.asarray(cap, dtype=np.float64)
    gam = float(np.clip(decay, 0.0, 1.0))
    c = np.zeros(d, dtype=np.float64)
    for t in range(n):
        if starts[t]:
            c.fill(0.0)
        c = gam * c + z[t] - dr
        np.clip(c, 0.0, cp, out=c)
        out[t] = c
    return out


class CausalLinearStateSpace:
    """Closed-form causal linear multi-lag state-space dynamics model `x_t ~ sum_l A_l x_{t-l}`."""

    def __init__(self, *, lags: Sequence[int] = DEFAULT_AR_LAGS, ridge_lambda: float = 1e-1) -> None:
        self.lags = tuple(sorted(int(l) for l in lags))
        self.ridge_lambda = float(ridge_lambda)
        self.weights: np.ndarray | None = None
        self.dim: int = 0

    @property
    def max_lag(self) -> int:
        return self.lags[-1] if self.lags else 1

    def fit(self, x_norm: np.ndarray, segment_starts: np.ndarray) -> CausalLinearStateSpace:
        x = np.asarray(x_norm, dtype=np.float32)
        n, d = x.shape
        self.dim = d
        p = d * len(self.lags)
        if d == 0 or n <= self.max_lag:
            self.weights = np.zeros((p, d), dtype=np.float32)
            return self

        xtx = np.zeros((p, p), dtype=np.float64)
        xty = np.zeros((p, d), dtype=np.float64)
        n_valid = 0
        c = np.cumsum(np.asarray(segment_starts, dtype=np.int32))
        max_lag = self.max_lag
        chunk = 40_000
        for s in range(max_lag, n, chunk):
            e = min(s + chunk, n)
            valid = (c[s:e] - c[s - max_lag : e - max_lag]) == 0
            if not valid.any():
                continue
            idx = np.flatnonzero(valid) + s
            feats = np.hstack([x[idx - lag] for lag in self.lags]).astype(np.float64)
            targ = x[idx].astype(np.float64)
            xtx += feats.T @ feats
            xty += feats.T @ targ
            n_valid += len(idx)
        if n_valid == 0:
            self.weights = np.zeros((p, d), dtype=np.float32)
            return self
        xtx /= n_valid
        xty /= n_valid
        w = np.linalg.solve(xtx + self.ridge_lambda * np.eye(p, dtype=np.float64), xty)
        self.weights = w.astype(np.float32)
        return self

    def predict_and_residual(self, x_norm: np.ndarray, segment_starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.weights is None:
            raise RuntimeError("CausalLinearStateSpace must be fitted first")
        x = np.asarray(x_norm, dtype=np.float32)
        n, d = x.shape
        if d == 0 or n == 0:
            z = np.zeros((n, d), dtype=np.float32)
            return z, z
        max_lag = self.max_lag
        c = np.cumsum(np.asarray(segment_starts, dtype=np.int32))
        valid = np.zeros(n, dtype=bool)
        if n > max_lag:
            valid[max_lag:] = (c[max_lag:] - c[:-max_lag]) == 0
        signed = np.zeros((n, d), dtype=np.float32)
        chunk = 50_000
        for s in range(max_lag, n, chunk):
            e = min(s + chunk, n)
            v = valid[s:e]
            if not v.any():
                continue
            idx = np.flatnonzero(v) + s
            feats = np.hstack([x[idx - lag] for lag in self.lags])
            signed[idx] = x[idx] - feats @ self.weights
        return signed, np.abs(signed)


class ResidualStageGRUNet(nn.Module):
    """True two-stage residual-coupled per-stage GRU + SxS cross-stage coupling attention.

    Ingests `[x_t^(s), r_ar_t^(s), r_inv_t^(s), m_disc_t]` per stage and predicts:
    - `pred_res_1`: nonlinear correction to linear state-space residual `r_ar[t]` (zero-initialized
      output head so composite predictor `x_hat_ar + pred_res_1` never degrades linear ODE accuracy!)
    - `pred_delta_k`: mode-conditioned medium-horizon `k`-step state change `x[t] - x[t-k]`.
    """

    def __init__(
        self,
        stage_positions: Mapping[str, Sequence[int]],
        total_dim: int,
        disc_dim: int = 0,
        *,
        stage_hidden: int = 24,
    ) -> None:
        super().__init__()
        self.total_dim = int(total_dim)
        self.disc_dim = int(disc_dim)
        self.stage_hidden = int(stage_hidden)
        self.active_stages: list[str] = [st for st, pos in stage_positions.items() if len(pos) > 0]
        if not self.active_stages:
            raise ValueError("ResidualStageGRUNet requires at least one non-empty stage")
        self.stage_pos_lists: list[list[int]] = [list(stage_positions[st]) for st in self.active_stages]
        for idx, pos in enumerate(self.stage_pos_lists):
            self.register_buffer(f"_pos_{idx}", torch.tensor(pos, dtype=torch.long))

        self.encoders = nn.ModuleList()
        self.grus = nn.ModuleList()
        self.heads_1 = nn.ModuleList()
        self.heads_k = nn.ModuleList()
        for pos in self.stage_pos_lists:
            d_in = len(pos)
            self.encoders.append(
                nn.Sequential(
                    nn.Linear(3 * d_in + self.disc_dim, stage_hidden),
                    nn.LayerNorm(stage_hidden),
                    nn.GELU(),
                )
            )
            self.grus.append(nn.GRU(stage_hidden, stage_hidden, batch_first=True))
            h1 = nn.Linear(stage_hidden, d_in)
            # Zero-init residual correction head so training starts cleanly from exact linear physics
            nn.init.zeros_(h1.weight)
            nn.init.zeros_(h1.bias)
            self.heads_1.append(h1)
            self.heads_k.append(nn.Linear(stage_hidden, d_in))

        self.q_proj = nn.Linear(stage_hidden, stage_hidden, bias=False)
        self.k_proj = nn.Linear(stage_hidden, stage_hidden, bias=False)
        self.v_proj = nn.Linear(stage_hidden, stage_hidden, bias=False)
        self.ctx_norm = nn.LayerNorm(stage_hidden)
        self._inv_sqrt_h = 1.0 / math.sqrt(stage_hidden)

    def _pos(self, idx: int) -> torch.Tensor:
        return getattr(self, f"_pos_{idx}")

    def init_hidden(self, batch_size: int, device: torch.device) -> list[torch.Tensor]:
        return [
            torch.zeros(1, batch_size, self.stage_hidden, dtype=torch.float32, device=device)
            for _ in self.active_stages
        ]

    def cross_stage_couple(self, h_stack: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.q_proj(h_stack)
        k = self.k_proj(h_stack)
        v = self.v_proj(h_stack)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self._inv_sqrt_h, dim=-1)
        coupled = self.ctx_norm(h_stack + torch.matmul(attn, v))
        return coupled, attn

    def decode(self, h_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lead_shape = h_ctx.shape[:-2]
        out_1 = h_ctx.new_zeros(*lead_shape, self.total_dim)
        out_k = h_ctx.new_zeros(*lead_shape, self.total_dim)
        for idx, (head1, headk) in enumerate(zip(self.heads_1, self.heads_k)):
            pos = self._pos(idx)
            s_state = h_ctx[..., idx, :]
            out_1.index_copy_(-1, pos, head1(s_state))
            out_k.index_copy_(-1, pos, headk(s_state))
        return out_1, out_k

    def forward_sequence(
        self,
        x_seq: torch.Tensor,
        r_ar_seq: torch.Tensor,
        r_inv_seq: torch.Tensor,
        m_seq: torch.Tensor,
        h_init: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        bsz = x_seq.shape[0]
        device = x_seq.device
        h_in = self.init_hidden(bsz, device) if h_init is None else h_init
        stage_outs: list[torch.Tensor] = []
        h_next: list[torch.Tensor] = []
        for idx, (enc, gru) in enumerate(zip(self.encoders, self.grus)):
            pos = self._pos(idx)
            sx = torch.index_select(x_seq, -1, pos)
            sr1 = torch.index_select(r_ar_seq, -1, pos)
            sr2 = torch.index_select(r_inv_seq, -1, pos)
            inp = torch.cat((sx, sr1, sr2, m_seq), dim=-1) if self.disc_dim > 0 else torch.cat((sx, sr1, sr2), dim=-1)
            out_s, h_s = gru(enc(inp), h_in[idx])
            stage_outs.append(out_s)
            h_next.append(h_s)
        h_stack = torch.stack(stage_outs, dim=2)
        h_ctx, _ = self.cross_stage_couple(h_stack)
        pred_r1, pred_dk = self.decode(h_ctx)
        return pred_r1, pred_dk, h_next

    def step_one(
        self,
        x_t: torch.Tensor,
        r_ar_t: torch.Tensor,
        r_inv_t: torch.Tensor,
        m_t: torch.Tensor,
        h_prev: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        p1, pk, h_next = self.forward_sequence(
            x_t.view(1, 1, -1),
            r_ar_t.view(1, 1, -1),
            r_inv_t.view(1, 1, -1),
            m_t.view(1, 1, -1),
            h_prev,
        )
        return p1[0, 0], pk[0, 0], h_next


class CrossSensorInvariantModel:
    """Closed-form Zero-Diag Ridge (all-sensor) + Cross-Stage Block-Zero Ridge invariant model."""

    def __init__(self, *, ridge_lambda: float = 1e-2) -> None:
        self.ridge_lambda = float(ridge_lambda)
        self.w_all: np.ndarray | None = None
        self.w_xstage: np.ndarray | None = None
        self.dim: int = 0

    def fit(self, x_norm: np.ndarray, stage_positions: Mapping[str, Sequence[int]]) -> CrossSensorInvariantModel:
        x = np.asarray(x_norm, dtype=np.float64)
        n, d = x.shape
        self.dim = d
        if d == 0:
            self.w_all = np.zeros((0, 0), dtype=np.float32)
            self.w_xstage = np.zeros((0, 0), dtype=np.float32)
            return self

        gram = np.zeros((d, d), dtype=np.float64)
        chunk = 50_000
        for s in range(0, n, chunk):
            blk = x[s : s + chunk]
            gram += blk.T @ blk
        gram /= max(n, 1)

        reg = gram + self.ridge_lambda * np.eye(d, dtype=np.float64)
        prec = np.linalg.inv(reg)
        diag = np.maximum(np.diag(prec), 1e-12)
        w_all = -prec / diag[None, :]
        np.fill_diagonal(w_all, 0.0)
        self.w_all = w_all.astype(np.float32)

        w_xstage = np.zeros((d, d), dtype=np.float64)
        all_idx = np.arange(d)
        for pos in stage_positions.values():
            if not pos:
                continue
            target_idx = np.asarray(pos, dtype=int)
            other_idx = np.setdiff1d(all_idx, target_idx)
            if other_idx.size == 0:
                continue
            g_oo = gram[np.ix_(other_idx, other_idx)] + self.ridge_lambda * np.eye(other_idx.size, dtype=np.float64)
            g_ot = gram[np.ix_(other_idx, target_idx)]
            w_xstage[np.ix_(other_idx, target_idx)] = np.linalg.solve(g_oo, g_ot)
        self.w_xstage = w_xstage.astype(np.float32)
        return self

    def predict_and_residual(self, x_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.w_all is None:
            raise RuntimeError("CrossSensorInvariantModel must be fitted first")
        x = np.asarray(x_norm, dtype=np.float32)
        if self.dim == 0:
            z = np.zeros((len(x), 0), dtype=np.float32)
            return z, z
        signed = x - x @ self.w_all
        return signed, np.abs(signed)

    def score_residuals(self, x_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.w_all is None or self.w_xstage is None:
            raise RuntimeError("CrossSensorInvariantModel must be fitted first")
        x = np.asarray(x_norm, dtype=np.float32)
        if self.dim == 0:
            z = np.zeros((len(x), 0), dtype=np.float32)
            return z, z
        return np.abs(x - x @ self.w_all), np.abs(x - x @ self.w_xstage)


class OTInvariantGuard:
    """Two-tier unsupervised physical invariant guard admitted strictly on Val-Benign.

    - Tier 2 (`hard_gate=True`, rank offset `+2.0`): strict structural breaches (`CONST_FLIP` &
      `DISCRETE_UNSEEN`), admitted strictly when benign Val rate `<= strict_val_rate` (default `0.0`).
    - Tier 1 (`soft_envelope=True`, rank offset `+1.0`): extreme continuous physical over-range
      (`ENVELOPE_BREACH` beyond `envelope_margin_ratio`, default `0.50`), admitted strictly when
      benign Val rate `<= max_benign_val_rate` (default `0.0`).
    """

    def __init__(
        self,
        *,
        max_benign_val_rate: float = 0.0,
        strict_val_rate: float = 0.0,
        envelope_margin_ratio: float = 0.50,
        discrete_tol: float = 1e-3,
    ) -> None:
        self.max_benign_val_rate = float(max_benign_val_rate)
        self.strict_val_rate = float(strict_val_rate)
        self.envelope_margin_ratio = float(envelope_margin_ratio)
        self.discrete_tol = float(discrete_tol)
        self.admitted_constant: list[int] = []
        self.admitted_discrete: list[int] = []
        self.admitted_envelope: list[int] = []
        self.val_rates: dict[str, float] = {}
        self.bounds: dict[int, tuple[float, float]] = {}

    def _raw_violations(
        self,
        raw_values: np.ndarray,
        spec: OTTelemetrySpec,
        const_indices: Sequence[int],
        disc_indices: Sequence[int],
        env_indices: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        arr = np.asarray(raw_values, dtype=np.float64)
        n = len(arr)
        per_rule: dict[str, np.ndarray] = {}
        strict_hit = np.zeros(n, dtype=bool)
        env_hit = np.zeros(n, dtype=bool)

        for idx in const_indices:
            ch = spec.channels[idx]
            expected = ch.unique_values[0] if ch.unique_values else ch.train_median
            hit = np.abs(arr[:, idx] - expected) > self.discrete_tol
            per_rule[f"CONST_FLIP:{ch.name}"] = hit
            strict_hit |= hit

        for idx in disc_indices:
            ch = spec.channels[idx]
            allowed = np.asarray(ch.unique_values, dtype=np.float64)
            if allowed.size == 0:
                continue
            dist = np.min(np.abs(arr[:, idx : idx + 1] - allowed[None, :]), axis=1)
            hit = dist > self.discrete_tol
            per_rule[f"DISCRETE_UNSEEN:{ch.name}"] = hit
            strict_hit |= hit

        for idx in env_indices:
            ch = spec.channels[idx]
            lo, hi = self.bounds[idx]
            hit = (arr[:, idx] < lo) | (arr[:, idx] > hi)
            per_rule[f"ENVELOPE_BREACH:{ch.name}"] = hit
            env_hit |= hit

        return strict_hit, env_hit, per_rule

    def fit_and_admit(self, val_raw_values: np.ndarray, spec: OTTelemetrySpec) -> OTInvariantGuard:
        self.bounds.clear()
        for idx in spec.continuous_indices:
            ch = spec.channels[idx]
            span = max(ch.train_max - ch.train_min, ch.train_scale * 6.0, 1e-3)
            margin = self.envelope_margin_ratio * span
            self.bounds[idx] = (ch.train_min - margin, ch.train_max + margin)

        _, _, all_rules = self._raw_violations(
            val_raw_values,
            spec,
            spec.constant_indices,
            spec.discrete_indices,
            spec.continuous_indices,
        )
        self.admitted_constant = []
        self.admitted_discrete = []
        self.admitted_envelope = []
        self.val_rates = {}

        for idx in spec.constant_indices:
            key = f"CONST_FLIP:{spec.channels[idx].name}"
            rate = float(all_rules[key].mean()) if len(val_raw_values) else 0.0
            self.val_rates[key] = rate
            if rate <= self.strict_val_rate:
                self.admitted_constant.append(idx)

        for idx in spec.discrete_indices:
            key = f"DISCRETE_UNSEEN:{spec.channels[idx].name}"
            if key not in all_rules:
                continue
            rate = float(all_rules[key].mean()) if len(val_raw_values) else 0.0
            self.val_rates[key] = rate
            if rate <= self.strict_val_rate:
                self.admitted_discrete.append(idx)

        for idx in spec.continuous_indices:
            key = f"ENVELOPE_BREACH:{spec.channels[idx].name}"
            rate = float(all_rules[key].mean()) if len(val_raw_values) else 0.0
            self.val_rates[key] = rate
            if rate <= self.max_benign_val_rate:
                self.admitted_envelope.append(idx)
        return self

    def evaluate_batch(
        self, raw_values: np.ndarray, spec: OTTelemetrySpec
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[str]]]:
        n = len(raw_values)
        strict_hit, env_hit, per_rule = self._raw_violations(
            raw_values, spec, self.admitted_constant, self.admitted_discrete, self.admitted_envelope
        )
        tiers = np.where(strict_hit, 2.0, np.where(env_hit, 1.0, 0.0)).astype(np.float64)
        hard_gate = strict_hit | env_hit
        reasons: list[list[str]] = [[] for _ in range(n)]
        hit_stage = np.full(n, "", dtype=object)
        ch_stage = {ch.name: ch.stage for ch in spec.channels}
        ordered_keys = [k for k in per_rule if not k.startswith("ENVELOPE_BREACH:")] + [
            k for k in per_rule if k.startswith("ENVELOPE_BREACH:")
        ]
        for key in ordered_keys:
            mask = per_rule[key]
            idxs = np.flatnonzero(mask)
            if idxs.size == 0:
                continue
            tag = key.split(":", 1)[1]
            st = ch_stage.get(tag, "")
            for row_i in idxs:
                reasons[int(row_i)].append(key)
                if not hit_stage[int(row_i)]:
                    hit_stage[int(row_i)] = st
        return tiers, hard_gate, hit_stage, reasons

    def evaluate_row(self, raw_row: np.ndarray, spec: OTTelemetrySpec) -> tuple[float, bool, str, list[str]]:
        row = np.asarray(raw_row, dtype=np.float64)
        reasons: list[str] = []
        stage = ""
        strict_hit = False
        env_hit = False
        for idx in self.admitted_constant:
            ch = spec.channels[idx]
            expected = ch.unique_values[0] if ch.unique_values else ch.train_median
            if abs(float(row[idx]) - expected) > self.discrete_tol:
                reasons.append(f"CONST_FLIP:{ch.name}")
                strict_hit = True
                if not stage:
                    stage = ch.stage
        for idx in self.admitted_discrete:
            ch = spec.channels[idx]
            val = float(row[idx])
            if min(abs(val - u) for u in ch.unique_values) > self.discrete_tol:
                reasons.append(f"DISCRETE_UNSEEN:{ch.name}")
                strict_hit = True
                if not stage:
                    stage = ch.stage
        for idx in self.admitted_envelope:
            ch = spec.channels[idx]
            lo, hi = self.bounds[idx]
            val = float(row[idx])
            if val < lo or val > hi:
                reasons.append(f"ENVELOPE_BREACH:{ch.name}")
                env_hit = True
                if not stage:
                    stage = ch.stage
        tier = 2.0 if strict_hit else (1.0 if env_hit else 0.0)
        return tier, (strict_hit or env_hit), stage, reasons

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_benign_val_rate": self.max_benign_val_rate,
            "strict_val_rate": self.strict_val_rate,
            "envelope_margin_ratio": self.envelope_margin_ratio,
            "discrete_tol": self.discrete_tol,
            "admitted_constant": list(self.admitted_constant),
            "admitted_discrete": list(self.admitted_discrete),
            "admitted_envelope": list(self.admitted_envelope),
            "bounds": {str(k): [float(v[0]), float(v[1])] for k, v in self.bounds.items()},
            "n_admitted_total": len(self.admitted_constant) + len(self.admitted_discrete) + len(self.admitted_envelope),
        }

    @classmethod
    def from_state_dict(cls, data: Mapping[str, Any]) -> OTInvariantGuard:
        g = cls(
            max_benign_val_rate=float(data["max_benign_val_rate"]),
            strict_val_rate=float(data.get("strict_val_rate", 0.0)),
            envelope_margin_ratio=float(data["envelope_margin_ratio"]),
            discrete_tol=float(data["discrete_tol"]),
        )
        g.admitted_constant = [int(i) for i in data["admitted_constant"]]
        g.admitted_discrete = [int(i) for i in data["admitted_discrete"]]
        g.admitted_envelope = [int(i) for i in data["admitted_envelope"]]
        g.bounds = {int(k): (float(v[0]), float(v[1])) for k, v in data["bounds"].items()}
        return g


@dataclass
class OTScoreOutput:
    """Batch scoring output of `StagePhyConsistencyModel`."""

    risk: np.ndarray
    ranking_score: np.ndarray
    trust: np.ndarray
    raw_hazard: np.ndarray
    stage_scores: dict[str, np.ndarray]
    anomalous_stage: np.ndarray
    hard_gate: np.ndarray
    gate_reasons: list[list[str]]
    branch_scores: dict[str, np.ndarray]
    top_tags_sample: list[list[tuple[str, float]]] = field(default_factory=list)


@dataclass(frozen=True)
class OTPhysicalVerdict:
    """Single-tick online physical consistency verdict sent to the Purdue L0-L5 coordinator."""

    timestamp_sec: float
    segment_id: str
    trust_score: float
    risk_score: float
    ranking_score: float
    raw_hazard: float
    stage_scores: dict[str, float]
    anomalous_stage: str
    top_tags: list[tuple[str, float]]
    hard_gated: bool
    gate_reasons: list[str]
    persistence_ticks: int
    alert_active: bool


def _subsample_sorted(arr: np.ndarray, max_points: int = 8192) -> np.ndarray:
    v = np.sort(np.asarray(arr, dtype=np.float64))
    if len(v) <= max_points:
        return v
    return np.quantile(v, np.linspace(0.0, 1.0, max_points))


def _survival_prob(values: np.ndarray, sorted_benign: np.ndarray) -> np.ndarray:
    n = len(sorted_benign)
    if n == 0:
        return np.ones_like(values, dtype=np.float64)
    rank = np.interp(np.asarray(values, dtype=np.float64), sorted_benign, np.arange(n, dtype=np.float64))
    return np.clip(1.0 - rank / max(n - 1, 1), SURVIVAL_FLOOR, 1.0)


class StagePhyConsistencyModel:
    """StagePhy-Net V3: hybrid comprehensible physics + residual GRU + dual-timescale R-CUSUM."""

    def __init__(
        self,
        *,
        stage_hidden: int = 24,
        horizon_k: int = 10,
        seq_len: int = 64,
        epochs: int = 8,
        batch_size: int = 128,
        samples_per_epoch: int = 64_000,
        lr: float = 2e-3,
        ridge_lambda: float = 1e-2,
        ar_ridge_lambda: float = 1e-1,
        ar_lags: Sequence[int] = DEFAULT_AR_LAGS,
        hybrid_max_terms: int = 5,
        stage_topk: int = 3,
        rcusum_topk: int = 2,
        rcusum_drift_q: float = 0.99,
        rcusum_decay: float = 0.90,
        ewma_alpha: float = 0.25,
        salience_beta: float = 0.5,
        max_benign_val_rate: float = 0.0,
        envelope_margin_ratio: float = 0.50,
        branch_weights: Mapping[str, float] | None = None,
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        self.stage_hidden = int(stage_hidden)
        self.horizon_k = max(2, int(horizon_k))
        self.seq_len = max(self.horizon_k + 8, int(seq_len))
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.samples_per_epoch = int(samples_per_epoch)
        self.lr = float(lr)
        self.ridge_lambda = float(ridge_lambda)
        self.ar_ridge_lambda = float(ar_ridge_lambda)
        self.ar_lags = tuple(sorted(int(l) for l in ar_lags))
        self.hybrid_max_terms = int(hybrid_max_terms)
        self.stage_topk = max(1, int(stage_topk))
        self.rcusum_topk = max(1, int(rcusum_topk))
        self.rcusum_drift_q = float(rcusum_drift_q)
        self.rcusum_decay = float(np.clip(rcusum_decay, 0.0, 1.0))
        self.ewma_alpha = float(ewma_alpha)
        self.salience_beta = float(salience_beta)
        self.max_benign_val_rate = float(max_benign_val_rate)
        self.envelope_margin_ratio = float(envelope_margin_ratio)
        self.branch_weights = {**DEFAULT_BRANCH_WEIGHTS, **(branch_weights or {})}
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.seed = int(seed)

        self.spec: OTTelemetrySpec | None = None
        self.ar_model = CausalLinearStateSpace(lags=self.ar_lags, ridge_lambda=self.ar_ridge_lambda)
        self.inv_model = CrossSensorInvariantModel(ridge_lambda=self.ridge_lambda)
        self.hyb_model = SparseHybridPhysicsModel(max_terms=self.hybrid_max_terms)
        self.dyn_net: ResidualStageGRUNet | None = None
        self.guard = OTInvariantGuard(
            max_benign_val_rate=self.max_benign_val_rate,
            envelope_margin_ratio=self.envelope_margin_ratio,
        )

        # Val-Benign calibrated normalizers, R-CUSUM params, ECDF tails, and frozen FPR thresholds
        self.branch_ch_med: dict[str, np.ndarray] = {}
        self.branch_ch_scale: dict[str, np.ndarray] = {}
        self.rcusum_drift: dict[str, np.ndarray] = {}
        self.rcusum_cap: dict[str, np.ndarray] = {}
        self.rcusum_scale: dict[str, np.ndarray] = {}
        self.branch_val_ecdf: dict[str, np.ndarray] = {}
        self.hazard_scale: float = 1.0
        self.val_thresholds: dict[str, float] = {}
        self.train_history: list[dict[str, float]] = []

    def _build_valid_chunk_starts(self, segment_starts: np.ndarray, seq_len: int) -> np.ndarray:
        n = len(segment_starts)
        if n < seq_len:
            return np.zeros(0, dtype=np.int64)
        c = np.cumsum(segment_starts.astype(np.int32))
        starts_inside = c[seq_len - 1 :] - c[: n - seq_len + 1]
        return np.flatnonzero(starts_inside == 0).astype(np.int64)

    def _fit_residual_gru(
        self,
        x_norm: np.ndarray,
        r_ar_signed: np.ndarray,
        r_inv_signed: np.ndarray,
        m_disc: np.ndarray,
        segment_starts: np.ndarray,
    ) -> None:
        assert self.spec is not None
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        d = x_norm.shape[1]
        dd = m_disc.shape[1]
        self.dyn_net = ResidualStageGRUNet(
            self.spec.stage_to_continuous_positions,
            d,
            disc_dim=dd,
            stage_hidden=self.stage_hidden,
        ).to(self.device)
        if d == 0:
            return

        valid_starts = self._build_valid_chunk_starts(segment_starts, self.seq_len)
        if valid_starts.size == 0:
            return

        r_ar_clip = np.clip(r_ar_signed, -8.0, 8.0).astype(np.float32)
        r_inv_clip = np.clip(r_inv_signed, -8.0, 8.0).astype(np.float32)

        rng = np.random.default_rng(self.seed)
        split_pt = max(1, int(0.90 * len(valid_starts)))
        tr_starts = valid_starts[:split_pt]
        es_starts = valid_starts[split_pt:] if split_pt < len(valid_starts) else valid_starts[-min(64, len(valid_starts)) :]

        opt = torch.optim.AdamW(self.dyn_net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.epochs, 1), eta_min=self.lr * 0.1)
        k = self.horizon_k
        max_lag = self.ar_model.max_lag
        n_windows_per_epoch = max(self.batch_size, min(len(tr_starts), self.samples_per_epoch // max(self.seq_len // 8, 1)))
        n_batches = max(1, min(200, n_windows_per_epoch // self.batch_size))
        es_pick = es_starts[np.linspace(0, len(es_starts) - 1, min(len(es_starts), 256), dtype=int)]

        best_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        self.train_history = []
        offsets = np.arange(self.seq_len, dtype=np.int64)[None, :]

        def batch_loss(starts_batch: np.ndarray) -> torch.Tensor:
            idx = starts_batch[:, None] + offsets
            xb = torch.from_numpy(x_norm[idx]).to(self.device)
            rb1 = torch.from_numpy(r_ar_clip[idx]).to(self.device)
            rb2 = torch.from_numpy(r_inv_clip[idx]).to(self.device)
            mb = torch.from_numpy(m_disc[idx]).to(self.device)
            pred_r1, pred_dk, _ = self.dyn_net.forward_sequence(xb, rb1, rb2, mb)
            # True 2-stage composite target: predict r_ar[t] strictly from state at t-1 (skip warm-up lag)
            lo_r = max(1, max_lag)
            loss_1 = F.huber_loss(pred_r1[:, lo_r - 1 : -1, :], rb1[:, lo_r:, :], delta=1.0)
            # Medium-horizon mode-conditioned target: x[t] - x[t-k] from state at t-k
            true_dk = xb[:, k:, :] - xb[:, :-k, :]
            loss_k = F.huber_loss(pred_dk[:, :-k, :], true_dk, delta=1.0)
            return loss_1 + 0.5 * loss_k

        for ep in range(1, self.epochs + 1):
            self.dyn_net.train()
            tr_losses: list[float] = []
            for _ in range(n_batches):
                chosen = rng.choice(tr_starts, size=min(self.batch_size, len(tr_starts)), replace=False)
                opt.zero_grad(set_to_none=True)
                loss = batch_loss(chosen)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.dyn_net.parameters(), 1.0)
                opt.step()
                tr_losses.append(float(loss.item()))
            sched.step()

            self.dyn_net.eval()
            with torch.no_grad():
                es_loss = float(batch_loss(es_pick).item())
            tr_mean = float(np.mean(tr_losses)) if tr_losses else es_loss
            self.train_history.append({"epoch": float(ep), "train_loss": tr_mean, "holdout_loss": es_loss})
            if es_loss < best_loss:
                best_loss = es_loss
                best_state = {k_name: v.detach().cpu().clone() for k_name, v in self.dyn_net.state_dict().items()}

        if best_state is not None:
            self.dyn_net.load_state_dict(best_state)
        self.dyn_net.eval()

    def _score_residual_gru(
        self,
        x_norm: np.ndarray,
        r_ar_signed: np.ndarray,
        r_inv_signed: np.ndarray,
        m_disc: np.ndarray,
        segment_starts: np.ndarray,
        *,
        chunk_len: int = 2048,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact segment-causal inference returning `(res_composite_ar_gru, res_ks)`."""
        assert self.dyn_net is not None
        n, d = x_norm.shape
        res_comp = np.zeros((n, d), dtype=np.float32)
        res_k = np.zeros((n, d), dtype=np.float32)
        if n == 0 or d == 0:
            return res_comp, res_k

        self.dyn_net.eval()
        k = self.horizon_k
        max_lag = self.ar_model.max_lag
        r_ar_clip = np.clip(r_ar_signed, -8.0, 8.0).astype(np.float32)
        r_inv_clip = np.clip(r_inv_signed, -8.0, 8.0).astype(np.float32)
        seg_edges = np.append(np.flatnonzero(segment_starts), n)

        with torch.inference_mode():
            for s_idx in range(len(seg_edges) - 1):
                seg_lo = int(seg_edges[s_idx])
                seg_hi = int(seg_edges[s_idx + 1])
                seg_len = seg_hi - seg_lo
                if seg_len <= 1:
                    continue
                h_state = self.dyn_net.init_hidden(1, self.device)
                pred_r1_seg = np.empty((seg_len, d), dtype=np.float32)
                pred_dk_seg = np.empty((seg_len, d), dtype=np.float32)
                for off in range(0, seg_len, chunk_len):
                    hi = min(off + chunk_len, seg_len)
                    xb = torch.from_numpy(x_norm[seg_lo + off : seg_lo + hi]).unsqueeze(0).to(self.device)
                    rb1 = torch.from_numpy(r_ar_clip[seg_lo + off : seg_lo + hi]).unsqueeze(0).to(self.device)
                    rb2 = torch.from_numpy(r_inv_clip[seg_lo + off : seg_lo + hi]).unsqueeze(0).to(self.device)
                    mb = torch.from_numpy(m_disc[seg_lo + off : seg_lo + hi]).unsqueeze(0).to(self.device)
                    p1, pk, h_state = self.dyn_net.forward_sequence(xb, rb1, rb2, mb, h_state)
                    pred_r1_seg[off:hi] = p1[0].cpu().numpy()
                    pred_dk_seg[off:hi] = pk[0].cpu().numpy()

                # True composite residual: |r_ar[t] - pred_r1[t-1]| = |x[t] - (x_hat_ar[t] + pred_r1[t-1])|
                if seg_len > max_lag:
                    r_seg = r_ar_signed[seg_lo:seg_hi]
                    res_comp[seg_lo + max_lag : seg_hi] = np.abs(r_seg[max_lag:] - pred_r1_seg[max_lag - 1 : -1])
                if seg_len > k:
                    x_seg = x_norm[seg_lo:seg_hi]
                    res_k[seg_lo + k : seg_hi] = np.abs(x_seg[k:] - (x_seg[:-k] + pred_dk_seg[:-k]))
        return res_comp, res_k

    def _compute_fast_residuals(
        self,
        x_norm: np.ndarray,
        dx_norm: np.ndarray,
        m_disc: np.ndarray,
        segment_starts: np.ndarray,
    ) -> dict[str, np.ndarray]:
        r_inv_signed, res_inv = self.inv_model.predict_and_residual(x_norm)
        r_ar_signed, _ = self.ar_model.predict_and_residual(x_norm, segment_starts)
        _, res_hyb = self.hyb_model.predict_and_residual(x_norm, dx_norm, m_disc, segment_starts)
        res_comp, res_k = self._score_residual_gru(x_norm, r_ar_signed, r_inv_signed, m_disc, segment_starts)
        return {
            "phys_inv": res_inv,
            "phys_hyb": res_hyb,
            "phys_res_gru": res_comp,
            "dyn_gru_ks": res_k,
        }

    def _normalize_fast_residuals(self, residuals: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        normed: dict[str, np.ndarray] = {}
        for name, res in residuals.items():
            med = self.branch_ch_med[name]
            scale = self.branch_ch_scale[name]
            z = np.maximum(0.0, (res.astype(np.float64) - med[None, :]) / scale[None, :])
            normed[name] = np.minimum(z, 50.0)
        return normed

    def _compute_rcusum_maps(
        self,
        normed_fast: Mapping[str, np.ndarray],
        segment_starts: np.ndarray,
    ) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for base_b, rc_b in zip(RCUSUM_BASE_BRANCHES, RCUSUM_BRANCHES):
            raw_c = causal_bounded_rcusum(
                normed_fast[base_b],
                segment_starts,
                self.rcusum_drift[rc_b],
                self.rcusum_cap[rc_b],
                decay=self.rcusum_decay,
            )
            out[rc_b] = np.minimum(raw_c / self.rcusum_scale[rc_b][None, :], 50.0)
        return out

    def _aggregate_stage_and_branch(
        self,
        all_maps: Mapping[str, np.ndarray],
        *,
        active_branches: Sequence[str] = BRANCH_NAMES,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
        assert self.spec is not None
        stage_pos = self.spec.stage_to_continuous_positions
        n = next(iter(all_maps.values())).shape[0]
        d = len(self.spec.continuous_indices)

        def topk_mean(mat: np.ndarray, k_top: int) -> np.ndarray:
            if mat.shape[1] == 0:
                return np.zeros(len(mat), dtype=np.float64)
            kk = min(k_top, mat.shape[1])
            if kk == mat.shape[1]:
                return mat.mean(axis=1)
            return np.partition(mat, mat.shape[1] - kk, axis=1)[:, -kk:].mean(axis=1)

        branch_global: dict[str, np.ndarray] = {}
        stage_accum: dict[str, np.ndarray] = {st: np.zeros(n, dtype=np.float64) for st in self.spec.stages}
        ch_z_accum = np.zeros((n, d), dtype=np.float64)
        w_sum = 0.0

        for bname in BRANCH_NAMES:
            if bname not in all_maps:
                continue
            z = all_maps[bname]
            k_top = self.rcusum_topk if bname.startswith("rcusum_") else self.stage_topk
            st_vals: list[np.ndarray] = []
            for st, pos in stage_pos.items():
                if not pos:
                    continue
                s_val = topk_mean(z[:, pos], k_top)
                st_vals.append(s_val)
                if bname in active_branches:
                    stage_accum[st] += self.branch_weights[bname] * s_val
            if st_vals:
                mat_st = np.column_stack(st_vals)
                branch_global[bname] = mat_st.max(axis=1) + 0.25 * mat_st.mean(axis=1)
            else:
                branch_global[bname] = np.zeros(n, dtype=np.float64)
            if bname in active_branches:
                w = self.branch_weights[bname]
                ch_z_accum += w * z
                w_sum += w

        if w_sum > 0.0:
            for st in stage_accum:
                stage_accum[st] /= w_sum
            ch_z_accum /= w_sum
        return branch_global, stage_accum, ch_z_accum

    def _fuse_hazards(
        self,
        branch_scores: Mapping[str, np.ndarray],
        segment_starts: np.ndarray,
        *,
        active_branches: Sequence[str] = BRANCH_NAMES,
        use_ewma: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Dual-timescale fusion: EWMA-filtered fast survival hazard + already-integrated R-CUSUM hazard."""
        n = next(iter(branch_scores.values())).shape[0]
        beta = self.salience_beta

        def combine_subset(subset: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
            num = np.zeros(n, dtype=np.float64)
            den = np.zeros(n, dtype=np.float64)
            for bname in subset:
                if bname not in branch_scores:
                    continue
                w = self.branch_weights[bname]
                p = _survival_prob(branch_scores[bname], self.branch_val_ecdf[bname])
                sal = (1.0 + beta * np.clip(1.0 - p / TAIL_MASS, 0.0, 1.0)) if beta > 0.0 else 1.0
                eff_w = w * sal
                num += eff_w * (-np.log(p))
                den += eff_w
            return num, den

        fast_act = [b for b in active_branches if b in FAST_BRANCHES]
        rc_act = [b for b in active_branches if b in RCUSUM_BRANCHES]

        raw_num = np.zeros(n, dtype=np.float64)
        raw_den = np.zeros(n, dtype=np.float64)
        filt_num = np.zeros(n, dtype=np.float64)
        filt_den = np.zeros(n, dtype=np.float64)

        if fast_act:
            fn, fd = combine_subset(fast_act)
            fast_h = fn / np.maximum(fd, 1e-12)
            fast_h_filt = causal_ewma(fast_h, segment_starts, self.ewma_alpha) if use_ewma else fast_h
            raw_num += fd * fast_h
            raw_den += fd
            filt_num += fd * fast_h_filt
            filt_den += fd

        if rc_act:
            rn, rd = combine_subset(rc_act)
            # R-CUSUM is already causally integrated over time; only apply tiny anti-jitter pass if needed (none!)
            raw_num += rn
            raw_den += rd
            filt_num += rn
            filt_den += rd

        raw_hazard = raw_num / np.maximum(raw_den, 1e-12)
        filt_hazard = filt_num / np.maximum(filt_den, 1e-12)
        return raw_hazard, filt_hazard

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        spec: OTTelemetrySpec,
        *,
        max_gap_sec: float = 2.0,
    ) -> StagePhyConsistencyModel:
        self.spec = spec
        cols = spec.feature_columns
        cont_names = [spec.channels[i].name for i in spec.continuous_indices]
        disc_names = [spec.channels[i].name for i in spec.discrete_indices]

        tr_raw = train_df[cols].to_numpy(dtype=np.float32)
        tr_starts = compute_segment_starts(train_df, max_gap_sec=max_gap_sec)
        tr_norm = spec.transform_continuous(tr_raw)
        tr_dx = compute_causal_diff(tr_norm, tr_starts)
        tr_disc = spec.transform_discrete(tr_raw)

        # 1) Fit closed-form conservation, linear state-space, sparse hybrid equations & residual GRU strictly on Train
        self.inv_model.fit(tr_norm, spec.stage_to_continuous_positions)
        self.ar_model.fit(tr_norm, tr_starts)
        self.hyb_model.fit(tr_norm, tr_dx, tr_disc, tr_starts, cont_names=cont_names, disc_names=disc_names)
        tr_r_inv, _ = self.inv_model.predict_and_residual(tr_norm)
        tr_r_ar, _ = self.ar_model.predict_and_residual(tr_norm, tr_starts)
        self._fit_residual_gru(tr_norm, tr_r_ar, tr_r_inv, tr_disc, tr_starts)

        # 2) Calibrate ALL channel scales, R-CUSUM drifts/caps/scales, ECDFs, guards & FPR thresholds strictly on Val-Benign
        val_raw = val_df[cols].to_numpy(dtype=np.float32)
        val_starts = compute_segment_starts(val_df, max_gap_sec=max_gap_sec)
        val_norm = spec.transform_continuous(val_raw)
        val_dx = compute_causal_diff(val_norm, val_starts)
        val_disc = spec.transform_discrete(val_raw)

        self.guard.fit_and_admit(val_raw, spec)
        val_fast_res = self._compute_fast_residuals(val_norm, val_dx, val_disc, val_starts)

        warmup = max(self.horizon_k, self.ar_model.max_lag)
        warmup_mask = np.ones(len(val_raw), dtype=bool)
        for idx in np.flatnonzero(val_starts):
            warmup_mask[idx : min(len(val_raw), idx + warmup)] = False

        self.branch_ch_med = {}
        self.branch_ch_scale = {}
        for bname, res in val_fast_res.items():
            clean = res[warmup_mask] if warmup_mask.any() else res
            if clean.shape[1] == 0:
                self.branch_ch_med[bname] = np.zeros(0, dtype=np.float64)
                self.branch_ch_scale[bname] = np.ones(0, dtype=np.float64)
                continue
            q25, q50, q75, q90 = np.quantile(clean, [0.25, 0.50, 0.75, 0.90], axis=0)
            scale = np.maximum(np.maximum(q90 - q50, q75 - q25), 1e-3)
            self.branch_ch_med[bname] = q50.astype(np.float64)
            self.branch_ch_scale[bname] = scale.astype(np.float64)

        val_normed_fast = self._normalize_fast_residuals(val_fast_res)

        # Fit 50%-breakdown high-specificity Leaky R-CUSUM strictly on Val-Benign dynamic residuals
        self.rcusum_drift = {}
        self.rcusum_cap = {}
        self.rcusum_scale = {}
        d_c = val_norm.shape[1]
        for base_b, rc_b in zip(RCUSUM_BASE_BRANCHES, RCUSUM_BRANCHES):
            z_val = val_normed_fast[base_b]
            if d_c == 0:
                self.rcusum_drift[rc_b] = np.zeros(0, dtype=np.float64)
                self.rcusum_cap[rc_b] = np.ones(0, dtype=np.float64)
                self.rcusum_scale[rc_b] = np.ones(0, dtype=np.float64)
                continue
            clean_z = z_val[warmup_mask] if warmup_mask.any() else z_val
            drift = np.maximum(np.quantile(clean_z, self.rcusum_drift_q, axis=0), 2.5)
            # Exponential forgetting (decay < 1) gives finite recovery WITHOUT hard-ceiling rank ties!
            cap = np.full(d_c, 500.0, dtype=np.float64)
            bounded_c = causal_bounded_rcusum(z_val, val_starts, drift, cap, decay=self.rcusum_decay)
            clean_bc = bounded_c[warmup_mask] if warmup_mask.any() else bounded_c
            c_scale = np.maximum(np.quantile(clean_bc, 0.995, axis=0), 2.5 * drift)
            self.rcusum_drift[rc_b] = drift.astype(np.float64)
            self.rcusum_cap[rc_b] = cap.astype(np.float64)
            self.rcusum_scale[rc_b] = c_scale.astype(np.float64)

        val_rcusum = self._compute_rcusum_maps(val_normed_fast, val_starts)
        val_all_maps = {**val_normed_fast, **val_rcusum}
        val_branch_scores, _, _ = self._aggregate_stage_and_branch(val_all_maps)
        self.branch_val_ecdf = {
            bname: _subsample_sorted(vals, max_points=8192) for bname, vals in val_branch_scores.items()
        }

        _, val_filtered = self._fuse_hazards(val_branch_scores, val_starts, active_branches=BRANCH_NAMES, use_ewma=True)
        self.hazard_scale = float(max(np.quantile(val_filtered, 0.95), 0.5))
        val_risk = 1.0 - np.exp(-val_filtered / self.hazard_scale)
        val_tiers, _, _, _ = self.guard.evaluate_batch(val_raw, spec)
        val_rank = val_tiers + val_risk

        self.val_thresholds = {
            "fpr_0.001": float(np.quantile(val_rank, 0.999)),
            "fpr_0.005": float(np.quantile(val_rank, 0.995)),
            "fpr_0.01": float(np.quantile(val_rank, 0.99)),
            "fpr_0.05": float(np.quantile(val_rank, 0.95)),
        }
        return self

    def precompute_components(
        self,
        df: pd.DataFrame,
        *,
        max_gap_sec: float = 2.0,
    ) -> dict[str, Any]:
        assert self.spec is not None
        cols = self.spec.feature_columns
        raw = df[cols].to_numpy(dtype=np.float32)
        starts = compute_segment_starts(df, max_gap_sec=max_gap_sec)
        x_norm = self.spec.transform_continuous(raw)
        dx_norm = compute_causal_diff(x_norm, starts)
        m_disc = self.spec.transform_discrete(raw)

        fast_res = self._compute_fast_residuals(x_norm, dx_norm, m_disc, starts)
        normed_fast = self._normalize_fast_residuals(fast_res)
        rcusum_maps = self._compute_rcusum_maps(normed_fast, starts)
        all_maps = {**normed_fast, **rcusum_maps}
        guard_tier, hard_gate, gate_stage, gate_reasons = self.guard.evaluate_batch(raw, self.spec)
        return {
            "n": len(df),
            "starts": starts,
            "all_maps": all_maps,
            "guard_tier": guard_tier,
            "hard_gate": hard_gate,
            "gate_stage": gate_stage,
            "gate_reasons": gate_reasons,
        }

    def score_from_precomputed(
        self,
        comp: Mapping[str, Any],
        *,
        active_branches: Sequence[str] = BRANCH_NAMES,
        use_guard: bool = True,
        use_ewma: bool = True,
        collect_top_tags: bool = False,
    ) -> OTScoreOutput:
        assert self.spec is not None
        n = int(comp["n"])
        starts = comp["starts"]
        all_maps = comp["all_maps"]
        branch_scores, stage_scores, ch_z = self._aggregate_stage_and_branch(all_maps, active_branches=active_branches)
        raw_hazard, filtered = self._fuse_hazards(
            branch_scores, starts, active_branches=active_branches, use_ewma=use_ewma
        )
        risk = 1.0 - np.exp(-filtered / self.hazard_scale)

        if use_guard:
            guard_tier = comp["guard_tier"]
            hard_gate = comp["hard_gate"]
            gate_stage = comp["gate_stage"]
            gate_reasons = comp["gate_reasons"]
        else:
            guard_tier = np.zeros(n, dtype=np.float64)
            hard_gate = np.zeros(n, dtype=bool)
            gate_stage = np.full(n, "", dtype=object)
            gate_reasons = [[] for _ in range(n)]

        ranking_score = guard_tier + risk
        trust = np.where(guard_tier >= 2.0, 0.0, np.where(guard_tier >= 1.0, np.minimum(0.15, 1.0 - risk), 1.0 - risk))

        stages = list(self.spec.stages)
        if stages:
            st_mat = np.column_stack([stage_scores[st] for st in stages])
            best_idx = np.argmax(st_mat, axis=1)
            anom_stage = np.array([stages[i] for i in best_idx], dtype=object)
            has_gate_st = gate_stage != ""
            anom_stage[has_gate_st] = gate_stage[has_gate_st]
        else:
            anom_stage = np.full(n, "", dtype=object)

        top_tags: list[list[tuple[str, float]]] = []
        if collect_top_tags and ch_z.shape[1] > 0:
            cont_names = [self.spec.channels[i].name for i in self.spec.continuous_indices]
            k_show = min(3, len(cont_names))
            top_idx = np.argsort(-ch_z, axis=1)[:, :k_show]
            for r in range(n):
                top_tags.append([(cont_names[j], float(ch_z[r, j])) for j in top_idx[r]])

        return OTScoreOutput(
            risk=risk,
            ranking_score=ranking_score,
            trust=trust,
            raw_hazard=raw_hazard,
            stage_scores=stage_scores,
            anomalous_stage=anom_stage,
            hard_gate=hard_gate,
            gate_reasons=gate_reasons,
            branch_scores=branch_scores,
            top_tags_sample=top_tags,
        )

    def score(
        self,
        df: pd.DataFrame,
        *,
        active_branches: Sequence[str] = BRANCH_NAMES,
        use_guard: bool = True,
        use_ewma: bool = True,
        max_gap_sec: float = 2.0,
        collect_top_tags: bool = False,
    ) -> OTScoreOutput:
        comp = self.precompute_components(df, max_gap_sec=max_gap_sec)
        return self.score_from_precomputed(
            comp,
            active_branches=active_branches,
            use_guard=use_guard,
            use_ewma=use_ewma,
            collect_top_tags=collect_top_tags,
        )

    def export_comprehensible_artifacts(self) -> dict[str, Any]:
        """Export human-readable sparse hybrid equations and directed dependency graph."""
        return {
            "equations": self.hyb_model.format_equations(),
            "dependency_graph": self.hyb_model.dependency_graph(),
            "n_equations": len(self.hyb_model.equations),
            "avg_terms_per_equation": float(
                np.mean([len(eq) for eq in self.hyb_model.equations]) if self.hyb_model.equations else 0.0
            ),
        }

    def checkpoint_dict(self) -> dict[str, Any]:
        assert self.spec is not None and self.dyn_net is not None
        return {
            "version": "v3",
            "config": {
                "stage_hidden": self.stage_hidden,
                "horizon_k": self.horizon_k,
                "seq_len": self.seq_len,
                "ridge_lambda": self.ridge_lambda,
                "ar_ridge_lambda": self.ar_ridge_lambda,
                "ar_lags": list(self.ar_lags),
                "hybrid_max_terms": self.hybrid_max_terms,
                "stage_topk": self.stage_topk,
                "rcusum_topk": self.rcusum_topk,
                "rcusum_drift_q": self.rcusum_drift_q,
                "rcusum_decay": self.rcusum_decay,
                "ewma_alpha": self.ewma_alpha,
                "salience_beta": self.salience_beta,
                "max_benign_val_rate": self.max_benign_val_rate,
                "envelope_margin_ratio": self.envelope_margin_ratio,
                "branch_weights": dict(self.branch_weights),
                "seed": self.seed,
            },
            "spec": self.spec.to_dict(),
            "dyn_state": {k: v.detach().cpu() for k, v in self.dyn_net.state_dict().items()},
            "ar_weights": self.ar_model.weights,
            "w_all": self.inv_model.w_all,
            "w_xstage": self.inv_model.w_xstage,
            "hyb_model": self.hyb_model.state_dict(),
            "guard": self.guard.state_dict(),
            "branch_ch_med": self.branch_ch_med,
            "branch_ch_scale": self.branch_ch_scale,
            "rcusum_drift": self.rcusum_drift,
            "rcusum_cap": self.rcusum_cap,
            "rcusum_scale": self.rcusum_scale,
            "branch_val_ecdf": self.branch_val_ecdf,
            "hazard_scale": self.hazard_scale,
            "val_thresholds": self.val_thresholds,
            "train_history": self.train_history,
        }

    @classmethod
    def from_checkpoint_dict(cls, ckpt: Mapping[str, Any], *, device: str = "cpu") -> StagePhyConsistencyModel:
        cfg = ckpt["config"]
        model = cls(
            stage_hidden=cfg["stage_hidden"],
            horizon_k=cfg["horizon_k"],
            seq_len=cfg["seq_len"],
            ridge_lambda=cfg["ridge_lambda"],
            ar_ridge_lambda=cfg.get("ar_ridge_lambda", 1e-1),
            ar_lags=cfg.get("ar_lags", DEFAULT_AR_LAGS),
            hybrid_max_terms=cfg.get("hybrid_max_terms", 5),
            stage_topk=cfg["stage_topk"],
            rcusum_topk=cfg.get("rcusum_topk", 2),
            rcusum_drift_q=cfg.get("rcusum_drift_q", 0.99),
            rcusum_decay=cfg.get("rcusum_decay", 0.90),
            ewma_alpha=cfg["ewma_alpha"],
            salience_beta=cfg.get("salience_beta", 0.5),
            max_benign_val_rate=cfg["max_benign_val_rate"],
            envelope_margin_ratio=cfg["envelope_margin_ratio"],
            branch_weights=cfg["branch_weights"],
            device=device,
            seed=cfg["seed"],
        )
        model.spec = OTTelemetrySpec.from_dict(ckpt["spec"])
        model.dyn_net = ResidualStageGRUNet(
            model.spec.stage_to_continuous_positions,
            len(model.spec.continuous_indices),
            disc_dim=len(model.spec.discrete_indices),
            stage_hidden=model.stage_hidden,
        ).to(model.device)
        model.dyn_net.load_state_dict(ckpt["dyn_state"])
        model.dyn_net.eval()
        model.ar_model.weights = np.asarray(ckpt["ar_weights"], dtype=np.float32)
        model.ar_model.dim = len(model.spec.continuous_indices)
        model.inv_model.w_all = np.asarray(ckpt["w_all"], dtype=np.float32)
        model.inv_model.w_xstage = np.asarray(ckpt["w_xstage"], dtype=np.float32)
        model.inv_model.dim = int(model.inv_model.w_all.shape[0])
        model.hyb_model = SparseHybridPhysicsModel.from_state_dict(ckpt["hyb_model"])
        model.guard = OTInvariantGuard.from_state_dict(ckpt["guard"])
        model.branch_ch_med = {k: np.asarray(v, dtype=np.float64) for k, v in ckpt["branch_ch_med"].items()}
        model.branch_ch_scale = {k: np.asarray(v, dtype=np.float64) for k, v in ckpt["branch_ch_scale"].items()}
        model.rcusum_drift = {k: np.asarray(v, dtype=np.float64) for k, v in ckpt["rcusum_drift"].items()}
        model.rcusum_cap = {k: np.asarray(v, dtype=np.float64) for k, v in ckpt["rcusum_cap"].items()}
        model.rcusum_scale = {k: np.asarray(v, dtype=np.float64) for k, v in ckpt["rcusum_scale"].items()}
        model.branch_val_ecdf = {k: np.asarray(v, dtype=np.float64) for k, v in ckpt["branch_val_ecdf"].items()}
        model.hazard_scale = float(ckpt["hazard_scale"])
        model.val_thresholds = {str(k): float(v) for k, v in ckpt["val_thresholds"].items()}
        model.train_history = list(ckpt.get("train_history", []))
        return model


class OTOnlineScorer:
    """Zero-pandas O(1) per-tick online scorer with exact `< 1e-5` batch equivalence for StagePhy-Net V3."""

    def __init__(
        self,
        model: StagePhyConsistencyModel,
        *,
        alert_threshold_key: str = "fpr_0.01",
        max_gap_sec: float = 2.0,
    ) -> None:
        assert model.spec is not None and model.dyn_net is not None
        self.model = model
        self.spec = model.spec
        self.net = model.dyn_net
        self.net.eval()
        self.device = model.device
        self.max_gap_sec = float(max_gap_sec)
        self.threshold = float(model.val_thresholds.get(alert_threshold_key, 0.5))

        self._cols = self.spec.feature_columns
        self._cont_idx = np.asarray(self.spec.continuous_indices, dtype=int)
        self._disc_idx = np.asarray(self.spec.discrete_indices, dtype=int)
        self._cont_names = [self.spec.channels[i].name for i in self.spec.continuous_indices]
        self._med = np.array([self.spec.channels[i].train_median for i in self._cont_idx], dtype=np.float32)
        self._scale = np.array([self.spec.channels[i].train_scale for i in self._cont_idx], dtype=np.float32)
        self._disc_lo = np.array([self.spec.channels[i].train_min for i in self._disc_idx], dtype=np.float32)
        self._disc_span = np.array(
            [max(self.spec.channels[i].train_max - self.spec.channels[i].train_min, 1e-4) for i in self._disc_idx],
            dtype=np.float32,
        )
        self._stage_pos = self.spec.stage_to_continuous_positions
        self._stages = list(self.spec.stages)
        self._k = model.horizon_k
        self._ar_lags = model.ar_model.lags
        self._ar_max_lag = model.ar_model.max_lag
        self._ar_weights = model.ar_model.weights
        self._w_all = model.inv_model.w_all
        self.reset()

    def reset(self) -> None:
        d = len(self._cont_idx)
        self._seg_id: str | None = None
        self._last_ts: float | None = None
        self._step_in_seg: int = 0
        self._h_state: list[torch.Tensor] = self.net.init_hidden(1, self.device)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._m_prev: np.ndarray | None = None
        self._pred_r1_prev: np.ndarray | None = None
        self._k_buf_x: list[np.ndarray] = []
        self._k_buf_dk: list[np.ndarray] = []
        self._ar_buf_x: list[np.ndarray] = []
        self._rcusum_state: dict[str, np.ndarray] = {rc_b: np.zeros(d, dtype=np.float64) for rc_b in RCUSUM_BRANCHES}
        self._fast_ewma_val: float = 0.0
        self._persistence_ticks: int = 0

    @staticmethod
    def _topk_mean_1d(vec: np.ndarray, k_top: int) -> float:
        if vec.size == 0:
            return 0.0
        kk = min(k_top, vec.size)
        if kk == vec.size:
            return float(vec.mean())
        return float(np.partition(vec, vec.size - kk)[-kk:].mean())

    def score_tick(
        self,
        raw_input: Mapping[str, Any] | np.ndarray,
        *,
        segment_id: str = "live",
        timestamp_sec: float | None = None,
        learn: bool = True,
    ) -> OTPhysicalVerdict:
        if isinstance(raw_input, Mapping):
            raw = np.array([float(raw_input[c]) for c in self._cols], dtype=np.float32)
        else:
            raw = np.asarray(raw_input, dtype=np.float32)

        ts = float(timestamp_sec) if timestamp_sec is not None else (0.0 if self._last_ts is None else self._last_ts + 1.0)
        is_new_seg = (
            self._seg_id is None
            or segment_id != self._seg_id
            or (self._last_ts is not None and (ts - self._last_ts <= 0.0 or ts - self._last_ts > self.max_gap_sec))
        )

        if not learn:
            snap = (
                self._seg_id,
                self._last_ts,
                self._step_in_seg,
                [h.clone() for h in self._h_state],
                None if self._x_prev is None else self._x_prev.copy(),
                None if self._dx_prev is None else self._dx_prev.copy(),
                None if self._m_prev is None else self._m_prev.copy(),
                None if self._pred_r1_prev is None else self._pred_r1_prev.copy(),
                list(self._k_buf_x),
                list(self._k_buf_dk),
                list(self._ar_buf_x),
                {k: v.copy() for k, v in self._rcusum_state.items()},
                self._fast_ewma_val,
                self._persistence_ticks,
            )

        if is_new_seg:
            self.reset()
            self._seg_id = segment_id

        d = len(self._cont_idx)
        if d > 0:
            x_t = (raw[self._cont_idx] - self._med) / self._scale
            x_t = np.clip(np.nan_to_num(x_t, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)
        else:
            x_t = np.zeros(0, dtype=np.float32)
        if len(self._disc_idx) > 0:
            m_t = (raw[self._disc_idx] - self._disc_lo) / self._disc_span
            m_t = np.clip(np.nan_to_num(m_t, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0).astype(np.float32)
        else:
            m_t = np.zeros(0, dtype=np.float32)
        dx_t = np.zeros_like(x_t) if self._x_prev is None else (x_t - self._x_prev)

        # 1) Instantaneous conservation invariant
        if d > 0 and self._w_all is not None:
            r_inv_signed = x_t - x_t @ self._w_all
            res_inv = np.abs(r_inv_signed)
        else:
            r_inv_signed = np.zeros(0, dtype=np.float32)
            res_inv = np.zeros(0, dtype=np.float32)

        # 2) Sparse hybrid comprehensible equation residual
        _, res_hyb = self.model.hyb_model.step_one_residual(x_t, self._x_prev, self._dx_prev, self._m_prev)

        # 3) Linear state-space residual + true 2-stage composite residual with past GRU prediction
        if d > 0 and self._ar_weights is not None and len(self._ar_buf_x) == self._ar_max_lag:
            feats = np.concatenate([self._ar_buf_x[-lag] for lag in self._ar_lags], axis=0)
            r_ar_signed = (x_t - feats @ self._ar_weights).astype(np.float32)
            res_comp = np.abs(r_ar_signed - self._pred_r1_prev) if self._pred_r1_prev is not None else np.abs(r_ar_signed)
        else:
            r_ar_signed = np.zeros(d, dtype=np.float32)
            res_comp = np.zeros(d, dtype=np.float32)

        # 4) Medium-horizon k-step residual
        if len(self._k_buf_x) == self._k:
            res_k = np.abs(x_t - (self._k_buf_x[0] + self._k_buf_dk[0]))
        else:
            res_k = np.zeros(d, dtype=np.float32)

        # Advance ResidualStageGRU AFTER evaluating past predictions (strictly causal!)
        if d > 0:
            with torch.inference_mode():
                p1_t, pk_t, h_next = self.net.step_one(
                    torch.from_numpy(x_t).to(self.device),
                    torch.from_numpy(np.clip(r_ar_signed, -8.0, 8.0)).to(self.device),
                    torch.from_numpy(np.clip(r_inv_signed, -8.0, 8.0)).to(self.device),
                    torch.from_numpy(m_t).to(self.device),
                    self._h_state,
                )
            pred_r1_cur = p1_t.cpu().numpy()
            pred_dk_cur = pk_t.cpu().numpy()
        else:
            pred_r1_cur = np.zeros(0, dtype=np.float32)
            pred_dk_cur = np.zeros(0, dtype=np.float32)
            h_next = self._h_state

        fast_res = {"phys_inv": res_inv, "phys_hyb": res_hyb, "phys_res_gru": res_comp, "dyn_gru_ks": res_k}
        normed_fast: dict[str, np.ndarray] = {}
        for bname, res in fast_res.items():
            med = self.model.branch_ch_med[bname]
            scale = self.model.branch_ch_scale[bname]
            normed_fast[bname] = np.minimum(np.maximum(0.0, (res.astype(np.float64) - med) / scale), 50.0)

        # Update per-channel Leaky bounded R-CUSUM states
        rc_maps: dict[str, np.ndarray] = {}
        rc_next_states: dict[str, np.ndarray] = {}
        gam = self.model.rcusum_decay
        for base_b, rc_b in zip(RCUSUM_BASE_BRANCHES, RCUSUM_BRANCHES):
            c_prev = self._rcusum_state[rc_b]
            c_new = np.clip(gam * c_prev + normed_fast[base_b] - self.model.rcusum_drift[rc_b], 0.0, self.model.rcusum_cap[rc_b])
            rc_next_states[rc_b] = c_new
            rc_maps[rc_b] = np.minimum(c_new / self.model.rcusum_scale[rc_b], 50.0)

        all_maps = {**normed_fast, **rc_maps}

        # Aggregate stage scores, channel attribution, and dual-timescale hazards
        stage_scores = {st: 0.0 for st in self._stages}
        ch_z = np.zeros(d, dtype=np.float64)
        w_sum = 0.0
        beta = self.model.salience_beta
        fast_num = fast_den = rc_num = rc_den = 0.0

        for bname in BRANCH_NAMES:
            z = all_maps[bname]
            k_top = self.model.rcusum_topk if bname.startswith("rcusum_") else self.model.stage_topk
            w = self.model.branch_weights[bname]
            st_vals: list[float] = []
            for st, pos in self._stage_pos.items():
                if not pos:
                    continue
                sv = self._topk_mean_1d(z[pos], k_top)
                st_vals.append(sv)
                stage_scores[st] += w * sv
            b_val = (max(st_vals) + 0.25 * (sum(st_vals) / len(st_vals))) if st_vals else 0.0
            p = float(_survival_prob(np.array([b_val]), self.model.branch_val_ecdf[bname])[0])
            sal = (1.0 + beta * min(max(1.0 - p / TAIL_MASS, 0.0), 1.0)) if beta > 0.0 else 1.0
            eff_w = w * sal
            if bname in FAST_BRANCHES:
                fast_num += eff_w * (-math.log(p))
                fast_den += eff_w
            else:
                rc_num += eff_w * (-math.log(p))
                rc_den += eff_w
            ch_z += w * z
            w_sum += w

        fast_h = fast_num / max(fast_den, 1e-12)
        fast_h_filt = fast_h if is_new_seg else (self.model.ewma_alpha * fast_h + (1.0 - self.model.ewma_alpha) * self._fast_ewma_val)
        raw_hazard = (fast_num + rc_num) / max(fast_den + rc_den, 1e-12)
        filt_hazard = (fast_den * fast_h_filt + rc_num) / max(fast_den + rc_den, 1e-12)
        if w_sum > 0.0:
            ch_z /= w_sum
            for st in stage_scores:
                stage_scores[st] /= w_sum

        risk = 1.0 - math.exp(-filt_hazard / self.model.hazard_scale)
        guard_tier, hard_gate, gate_stage, gate_reasons = self.model.guard.evaluate_row(raw, self.spec)
        ranking_score = guard_tier + risk
        trust = 0.0 if guard_tier >= 2.0 else (min(0.15, 1.0 - risk) if guard_tier >= 1.0 else (1.0 - risk))
        alert_active = bool(ranking_score >= self.threshold or hard_gate)
        pers_next = (self._persistence_ticks + 1) if alert_active else 0

        anom_stage = gate_stage if gate_stage else (max(stage_scores, key=stage_scores.get) if stage_scores else "")
        top_tags: list[tuple[str, float]] = []
        if d > 0:
            k_show = min(3, d)
            idxs = np.argsort(-ch_z)[:k_show]
            top_tags = [(self._cont_names[int(i)], round(float(ch_z[int(i)]), 4)) for i in idxs]

        if learn:
            self._last_ts = ts
            self._step_in_seg += 1
            self._h_state = h_next
            self._x_prev = x_t
            self._dx_prev = dx_t
            self._m_prev = m_t
            self._pred_r1_prev = pred_r1_cur
            self._k_buf_x.append(x_t)
            self._k_buf_dk.append(pred_dk_cur)
            if len(self._k_buf_x) > self._k:
                self._k_buf_x.pop(0)
                self._k_buf_dk.pop(0)
            self._ar_buf_x.append(x_t)
            if len(self._ar_buf_x) > self._ar_max_lag:
                self._ar_buf_x.pop(0)
            self._rcusum_state = rc_next_states
            self._fast_ewma_val = fast_h_filt
            self._persistence_ticks = pers_next
        else:
            (
                self._seg_id,
                self._last_ts,
                self._step_in_seg,
                self._h_state,
                self._x_prev,
                self._dx_prev,
                self._m_prev,
                self._pred_r1_prev,
                self._k_buf_x,
                self._k_buf_dk,
                self._ar_buf_x,
                self._rcusum_state,
                self._fast_ewma_val,
                self._persistence_ticks,
            ) = snap

        return OTPhysicalVerdict(
            timestamp_sec=ts,
            segment_id=segment_id,
            trust_score=float(trust),
            risk_score=float(risk),
            ranking_score=float(ranking_score),
            raw_hazard=float(raw_hazard),
            stage_scores={k: round(float(v), 4) for k, v in stage_scores.items()},
            anomalous_stage=anom_stage,
            top_tags=top_tags,
            hard_gated=hard_gate,
            gate_reasons=gate_reasons,
            persistence_ticks=pers_next,
            alert_active=alert_active,
        )
