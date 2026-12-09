"""End-to-end Purdue L0-L2 physical consistency pipeline (fit, non-PA eval, ablations, online check)."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch

from zt_engine.eval.metrics import calibrate_threshold, peak_memory_mb
from zt_engine.ot.etl_hai import compute_segment_starts
from zt_engine.ot.metrics import compute_ot_full_metrics
from zt_engine.ot.models import (
    BRANCH_NAMES,
    OTOnlineScorer,
    StagePhyConsistencyModel,
)
from zt_engine.ot.schema import (
    OT_EVAL_COLUMNS,
    OT_META_COLUMNS,
    OTTelemetrySpec,
    default_max_gap_sec,
    fit_ot_telemetry_spec,
)


class OTPhysicalPipeline:
    """Train -> Val-Benign calibrate -> Blind Test non-PA evaluation & ablations for StagePhy-Net."""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.cfg: dict[str, Any] = dict(config or {})
        mcfg = self.cfg.get("model", {})
        self.target_val_fpr: float = float(self.cfg.get("calibration", {}).get("target_val_fpr", 0.01))
        self.dataset_name: str = str(self.cfg.get("data", {}).get("dataset_name", "hai_23.05"))
        self.sampling_hz: float = float(self.cfg.get("data", {}).get("sampling_hz", 1.0))
        self.max_gap_sec: float = float(
            self.cfg.get("data", {}).get("max_gap_sec", default_max_gap_sec(self.sampling_hz))
        )

        self.spec: OTTelemetrySpec | None = None
        self.model = StagePhyConsistencyModel(
            stage_hidden=int(mcfg.get("stage_hidden", 24)),
            horizon_k=int(mcfg.get("horizon_k", 10)),
            seq_len=int(mcfg.get("seq_len", 64)),
            epochs=int(mcfg.get("epochs", 8)),
            batch_size=int(mcfg.get("batch_size", 128)),
            samples_per_epoch=int(mcfg.get("samples_per_epoch", 64_000)),
            lr=float(mcfg.get("lr", 2e-3)),
            ridge_lambda=float(mcfg.get("ridge_lambda", 1e-2)),
            ar_ridge_lambda=float(mcfg.get("ar_ridge_lambda", 1e-1)),
            hybrid_max_terms=int(mcfg.get("hybrid_max_terms", 5)),
            stage_topk=int(mcfg.get("stage_topk", 3)),
            rcusum_topk=int(mcfg.get("rcusum_topk", 2)),
            rcusum_drift_q=float(mcfg.get("rcusum_drift_q", 0.99)),
            rcusum_decay=float(mcfg.get("rcusum_decay", 0.90)),
            ewma_alpha=float(mcfg.get("ewma_alpha", 0.25)),
            salience_beta=float(mcfg.get("salience_beta", 0.5)),
            max_benign_val_rate=float(mcfg.get("max_benign_val_rate", 0.0)),
            envelope_margin_ratio=float(mcfg.get("envelope_margin_ratio", 0.50)),
            branch_weights=mcfg.get("branch_weights"),
            device=str(self.cfg.get("project", {}).get("device", "cpu")),
            seed=int(self.cfg.get("project", {}).get("seed", 42)),
        )
        self.fit_time_sec: float = 0.0

    @staticmethod
    def feature_columns(df: pd.DataFrame) -> list[str]:
        return [c for c in df.columns if c not in OT_META_COLUMNS and c not in OT_EVAL_COLUMNS]

    def fit(self, df_train: pd.DataFrame, df_val: pd.DataFrame) -> OTPhysicalPipeline:
        t0 = time.perf_counter()
        cols = self.feature_columns(df_train)
        self.spec = fit_ot_telemetry_spec(
            df_train,
            cols,
            dataset_name=self.dataset_name,
            sampling_hz=self.sampling_hz,
            max_gap_sec=self.max_gap_sec,
        )
        self.model.fit(df_train, df_val, self.spec, max_gap_sec=self.max_gap_sec)
        self.fit_time_sec = float(time.perf_counter() - t0)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def operating_threshold(self, target_fpr: float | None = None) -> float:
        fpr = self.target_val_fpr if target_fpr is None else float(target_fpr)
        key = f"fpr_{fpr:g}"
        if key in self.model.val_thresholds:
            return float(self.model.val_thresholds[key])
        return float(self.model.val_thresholds.get("fpr_0.01", 0.5))

    def verify_online_equivalence(
        self,
        df_sample: pd.DataFrame,
        *,
        n_ticks: int = 256,
    ) -> dict[str, Any]:
        """Verify online O(1) scorer matches batch scoring to `< 1e-5` and benchmark single-tick CPU ms."""
        sub = df_sample.iloc[: min(n_ticks, len(df_sample))].reset_index(drop=True)
        batch = self.model.score(sub, max_gap_sec=self.max_gap_sec)
        scorer = OTOnlineScorer(
            self.model,
            alert_threshold_key=f"fpr_{self.target_val_fpr:g}",
            max_gap_sec=self.max_gap_sec,
        )
        cols = self.model.spec.feature_columns
        raw_mat = sub[cols].to_numpy(dtype=np.float32)
        segs = sub["segment_id"].astype(str).to_numpy()
        ts_sec = pd.to_datetime(sub["timestamp"]).to_numpy(dtype="datetime64[ns]").astype(np.int64) * 1e-9

        latencies_ms: list[float] = []
        max_risk_diff = 0.0
        max_rank_diff = 0.0
        decision_mismatches = 0
        thr = self.operating_threshold()

        for i in range(len(sub)):
            t0 = time.perf_counter()
            v = scorer.score_tick(raw_mat[i], segment_id=segs[i], timestamp_sec=float(ts_sec[i]), learn=True)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            max_risk_diff = max(max_risk_diff, abs(v.risk_score - float(batch.risk[i])))
            max_rank_diff = max(max_rank_diff, abs(v.ranking_score - float(batch.ranking_score[i])))
            batch_alert = bool(batch.ranking_score[i] >= thr or batch.hard_gate[i])
            if v.alert_active != batch_alert:
                decision_mismatches += 1

        lat = np.asarray(latencies_ms, dtype=np.float64)
        return {
            "ticks_tested": int(len(sub)),
            "max_risk_abs_diff": float(max_risk_diff),
            "max_ranking_abs_diff": float(max_rank_diff),
            "decision_mismatches": int(decision_mismatches),
            "latency_mean_ms": float(lat.mean()) if lat.size else 0.0,
            "latency_p50_ms": float(np.median(lat)) if lat.size else 0.0,
            "latency_p95_ms": float(np.quantile(lat, 0.95)) if lat.size else 0.0,
            "latency_max_ms": float(lat.max()) if lat.size else 0.0,
        }

    def evaluate(
        self,
        df_val: pd.DataFrame,
        df_test: pd.DataFrame,
        *,
        run_ablations: bool = True,
        verify_online: bool = True,
    ) -> dict[str, Any]:
        """Run blind Test non-PA evaluation + branch ablations + online-vs-batch equivalence check."""
        assert self.spec is not None
        y_test = df_test["eval_is_attack"].to_numpy(dtype=bool)
        segs = df_test["segment_id"].astype(str).to_numpy()
        true_stages = (
            df_test["eval_attack_stage"].astype(str).to_numpy() if "eval_attack_stage" in df_test.columns else None
        )

        t0 = time.perf_counter()
        test_comp = self.model.precompute_components(df_test, max_gap_sec=self.max_gap_sec)
        scored = self.model.score_from_precomputed(test_comp)
        score_dt = time.perf_counter() - t0
        thr = self.operating_threshold()

        full_metrics = compute_ot_full_metrics(
            y_test,
            scored.ranking_score,
            thr,
            segment_ids=segs,
            sampling_hz=self.spec.sampling_hz,
            predicted_stages=scored.anomalous_stage,
            true_attack_stages=true_stages,
        )
        full_metrics["val_calibrated_fpr_target"] = float(self.target_val_fpr)
        full_metrics["batch_score_sec"] = float(score_dt)
        full_metrics["batch_ms_per_tick"] = float(1000.0 * score_dt / max(len(df_test), 1))
        full_metrics["guard_admitted_rules"] = {
            "constant": len(self.model.guard.admitted_constant),
            "discrete": len(self.model.guard.admitted_discrete),
            "envelope": len(self.model.guard.admitted_envelope),
            "test_guard_trigger_rate": float(scored.hard_gate.mean()),
            "test_benign_guard_trigger_rate": float(scored.hard_gate[~y_test].mean()) if (~y_test).any() else 0.0,
        }
        full_metrics["channel_summary"] = {
            "total": len(self.spec.channels),
            "continuous": len(self.spec.continuous_indices),
            "discrete": len(self.spec.discrete_indices),
            "constant": len(self.spec.constant_indices),
            "stages": {st: len(idx) for st, idx in self.spec.stage_to_all_indices.items()},
        }
        full_metrics["fit_time_sec"] = float(self.fit_time_sec)
        full_metrics["peak_memory_mb"] = float(peak_memory_mb())

        out: dict[str, Any] = {"full_system": full_metrics}

        if run_ablations:
            val_comp = self.model.precompute_components(df_val, max_gap_sec=self.max_gap_sec)
            ablation_specs: list[tuple[str, tuple[str, ...], bool, bool]] = [
                ("phys_inv_only", ("phys_inv",), False, True),
                ("phys_hyb_only", ("phys_hyb",), False, True),
                ("phys_res_gru_only", ("phys_res_gru",), False, True),
                ("fast_only_no_rcusum", ("phys_inv", "phys_hyb", "phys_res_gru", "dyn_gru_ks"), False, True),
                ("rcusum_hyb_only", ("rcusum_hyb",), False, True),
                ("rcusum_res_gru_only", ("rcusum_res_gru",), False, True),
                ("rcusum_all_only", ("rcusum_hyb", "rcusum_res_gru"), False, True),
                ("full_no_guard", BRANCH_NAMES, False, True),
                ("full_no_ewma", BRANCH_NAMES, True, False),
            ]
            ablations: dict[str, Any] = {}
            for name, branches, use_g, use_e in ablation_specs:
                va_s = self.model.score_from_precomputed(val_comp, active_branches=branches, use_guard=use_g, use_ewma=use_e)
                te_s = self.model.score_from_precomputed(test_comp, active_branches=branches, use_guard=use_g, use_ewma=use_e)
                ab_thr = calibrate_threshold(va_s.ranking_score, self.target_val_fpr)
                ablations[name] = compute_ot_full_metrics(
                    y_test,
                    te_s.ranking_score,
                    ab_thr,
                    segment_ids=segs,
                    sampling_hz=self.spec.sampling_hz,
                    include_per_segment=False,
                )
                del va_s, te_s
            del val_comp
            out["ablation_a"] = ablations
        del test_comp

        if verify_online:
            out["online_equivalence"] = self.verify_online_equivalence(df_test, n_ticks=256)

        return out

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.cfg,
            "fit_time_sec": self.fit_time_sec,
            "model": self.model.checkpoint_dict(),
        }
        torch.save(payload, p)
        return p

    @classmethod
    def load(cls, path: str | Path, *, device: str = "cpu") -> OTPhysicalPipeline:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        pipe = cls(payload.get("config", {}))
        pipe.fit_time_sec = float(payload.get("fit_time_sec", 0.0))
        pipe.model = StagePhyConsistencyModel.from_checkpoint_dict(payload["model"], device=device)
        pipe.spec = pipe.model.spec
        return pipe
