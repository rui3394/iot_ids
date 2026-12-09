"""Phase 2A statistical significance (multi-seed mean +- std) and training-poisoning Ablation B.

All experiments strictly preserve the zero-PA, Train-only fit, Val-Benign frozen threshold,
and read-only blind Test protocol. Synthetic physical poisoning for Ablation B is injected
exclusively into a copy of `df_train` (NEVER touching `df_val` or `df_test`).
"""

from __future__ import annotations

import copy
import gc
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from zt_engine.eval.metrics import calibrate_threshold
from zt_engine.ot.baselines import GeCoBaseline
from zt_engine.ot.metrics import compute_ot_full_metrics
from zt_engine.ot.pipeline import OTPhysicalPipeline
from zt_engine.ot.schema import OT_EVAL_COLUMNS, OT_META_COLUMNS, fit_ot_telemetry_spec


def inject_train_physical_poisoning(
    df_train: pd.DataFrame,
    poison_ratio: float,
    *,
    seed: int = 42,
    episode_len: int = 180,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inject realistic multi-mode physical attacks into a copy of `df_train` ONLY (zero test leak).

    Each injected episode randomly picks one of three ICS attack patterns on active continuous channels:
    1. Step setpoint/sensor bias (`+3.5 * std` on 2-4 correlated channels)
    2. Slow ramp drift (`0 -> 4.0 * std` over the episode)
    3. Sensor freeze/replay (pinning sensor reading to start value while plant continues moving)
    """
    ratio = float(poison_ratio)
    if ratio <= 0.0:
        return df_train.copy(), {"poison_ratio_target": 0.0, "poisoned_rows": 0, "poison_ratio_actual": 0.0, "episodes": 0}

    rng = np.random.default_rng(seed)
    poisoned = df_train.copy()
    feat_cols = [c for c in poisoned.columns if c not in OT_META_COLUMNS and c not in OT_EVAL_COLUMNS]

    # Identify active continuous channels strictly from df_train itself
    active_cols: list[tuple[str, float]] = []
    for col in feat_cols:
        vals = poisoned[col].to_numpy(dtype=np.float64)
        std = float(np.std(vals))
        if std > 1e-4 and np.unique(np.round(vals[:: max(1, len(vals) // 5000)], 5)).size > 8:
            active_cols.append((col, std))

    n = len(poisoned)
    target_rows = int(round(ratio * n))
    ep_len = min(max(30, int(episode_len)), max(30, n // 10))
    n_episodes = max(1, target_rows // ep_len)
    poison_mask = np.zeros(n, dtype=bool)

    modes_used = {"step_bias": 0, "slow_ramp": 0, "sensor_freeze": 0}
    for _ in range(n_episodes):
        if not active_cols:
            break
        start = int(rng.integers(0, max(1, n - ep_len)))
        end = min(n, start + ep_len)
        k_ch = int(rng.integers(2, min(5, len(active_cols) + 1)))
        chosen_idx = rng.choice(len(active_cols), size=k_ch, replace=False)
        mode = str(rng.choice(["step_bias", "slow_ramp", "sensor_freeze"]))
        modes_used[mode] += 1
        sign = 1.0 if rng.random() >= 0.5 else -1.0

        for ci in chosen_idx:
            col, std = active_cols[int(ci)]
            arr = poisoned[col].to_numpy(dtype=np.float32, copy=True)
            if mode == "step_bias":
                arr[start:end] += np.float32(sign * 3.5 * std)
            elif mode == "slow_ramp":
                arr[start:end] += np.linspace(0.0, sign * 4.0 * std, end - start, dtype=np.float32)
            else:
                arr[start:end] = arr[start]
            poisoned[col] = arr
        poison_mask[start:end] = True

    meta = {
        "poison_ratio_target": ratio,
        "poisoned_rows": int(poison_mask.sum()),
        "poison_ratio_actual": float(poison_mask.mean()),
        "episodes": int(n_episodes),
        "modes_used": modes_used,
    }
    return poisoned, meta


def _extract_headline(fs: Mapping[str, Any]) -> dict[str, float]:
    lf = fs["low_fpr"]
    op = fs["operating_point"]
    et = fs["etapr"]
    ops = fs["operational"]
    return {
        "pr_auc": float(lf["pr_auc"]),
        "roc_auc": float(lf["roc_auc"]),
        "r_at_0_1": float(lf["recall_at_fpr_0.001"]),
        "r_at_1_0": float(lf["recall_at_fpr_0.01"]),
        "actual_fpr": float(op["fpr"]),
        "point_f1": float(op["point_f1"]),
        "etaf1": float(et["eTaF1"]),
        "etap": float(et["eTaP"]),
        "etar": float(et["eTaR"]),
        "etar_d": float(et["eTaR_d"]),
        "mttd_sec": float(ops["median_mttd_sec"]) if ops["median_mttd_sec"] is not None else float("nan"),
        "fa_per_8h": float(ops["false_alarms_per_8h_shift"]),
    }


def run_multiseed_ot_evaluation(
    base_cfg: Mapping[str, Any],
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    *,
    seeds: Sequence[int] = (42, 1024, 2026),
) -> dict[str, Any]:
    """Train & blind-test StagePhy-Net across multiple seeds and compute `mean +- std`."""
    per_seed: dict[str, Any] = {}
    rows: list[dict[str, float]] = []

    for seed in seeds:
        cfg = copy.deepcopy(dict(base_cfg))
        cfg.setdefault("project", {})["seed"] = int(seed)
        print(f"[Multi-Seed] Training StagePhy-Net seed={seed} ...", flush=True)
        pipe = OTPhysicalPipeline(cfg).fit(df_train, df_val)
        ev = pipe.evaluate(df_val, df_test, run_ablations=False, verify_online=(seed == seeds[0]))
        hl = _extract_headline(ev["full_system"])
        per_seed[str(seed)] = {
            "headline": hl,
            "fit_time_sec": float(ev["full_system"]["fit_time_sec"]),
            "guard_admitted_rules": ev["full_system"]["guard_admitted_rules"],
        }
        rows.append(hl)
        del pipe, ev
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary: dict[str, dict[str, float]] = {}
    for key in rows[0]:
        vals = np.array([r[key] for r in rows], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        summary[key] = {
            "mean": float(np.mean(vals)) if vals.size else float("nan"),
            "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
            "min": float(np.min(vals)) if vals.size else float("nan"),
            "max": float(np.max(vals)) if vals.size else float("nan"),
        }
    return {
        "seeds": [int(s) for s in seeds],
        "point_adjustment_used": False,
        "summary_mean_std": summary,
        "per_seed": per_seed,
    }


def _score_fitted_geco(
    geco: GeCoBaseline,
    res_tr: np.ndarray,
    tr_starts: np.ndarray,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    spec: Any,
    *,
    sampling_hz: float,
    target_val_fpr: float,
    calibrate_cusum_on_val: bool,
) -> tuple[dict[str, float], float]:
    y_test = df_test["eval_is_attack"].to_numpy(dtype=bool)
    segs = df_test["segment_id"].astype(str).to_numpy()
    val_score, test_score = geco.score_with_fitted_equations(
        res_tr, tr_starts, df_val, df_test, spec, calibrate_cusum_on_val=calibrate_cusum_on_val
    )
    thr = calibrate_threshold(val_score, target_val_fpr)
    m = compute_ot_full_metrics(y_test, test_score, thr, segment_ids=segs, sampling_hz=sampling_hz)
    return _extract_headline(m), float(geco.calibrated_S_)


def run_poisoning_ablation_b(
    base_cfg: Mapping[str, Any],
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    *,
    ratios: Sequence[float] = (0.0, 0.005, 0.01, 0.02),
    seed: int = 42,
    clean_baseline_entry: Mapping[str, Any] | None = None,
    compare_geco: bool = True,
    include_tainted_val: bool = True,
) -> dict[str, Any]:
    """Ablation B: side-by-side `StagePhy-Net V3` vs `GeCo (USENIX Sec'25)` resilience under poisoning.

    - Scenario B1 (`tainted_train`): poisons ONLY `Train` at `0%..2%` (`Val` & `Test` clean),
      directly replicating GeCo Table 7 (`Sec. A.4`).
    - Scenario B2 (`tainted_train_and_val`): poisons BOTH `Train` and `Val` at the same `0%..2%`
      rate (`Test` strictly clean) so neither StagePhy-Net V3's 50%-breakdown `R-CUSUM` nor GeCo
      enjoys an uncontaminated calibration split.
    """
    import time

    dataset_name = str(base_cfg.get("data", {}).get("dataset_name", "hai_23.05"))
    sampling_hz = float(base_cfg.get("data", {}).get("sampling_hz", 1.0))
    max_gap_sec = base_cfg.get("data", {}).get("max_gap_sec")
    target_val_fpr = float(base_cfg.get("calibration", {}).get("target_val_fpr", 0.01))

    results: dict[str, Any] = {}
    geco_results: dict[str, Any] = {}
    geco_valcal_b1: dict[str, Any] = {}
    tainted_val_results: dict[str, Any] = {}

    for r in ratios:
        label = f"poison_{r * 100:.1f}pct"
        poison_seed = seed + int(round(r * 10_000))
        tr_p, meta = inject_train_physical_poisoning(df_train, r, seed=poison_seed)

        # ---- B1: Tainted Train, Clean Val & Test
        if float(r) == 0.0 and clean_baseline_entry is not None:
            results[label] = {
                "injection": meta,
                "headline": dict(clean_baseline_entry["headline"]),
                "fit_time_sec": float(clean_baseline_entry.get("fit_time_sec", 0.0)),
            }
        else:
            print(f"[Ablation B1] Training StagePhy-Net V3 with {label} in Train (Val/Test clean) ...", flush=True)
            cfg = copy.deepcopy(dict(base_cfg))
            cfg.setdefault("project", {})["seed"] = int(seed)
            pipe = OTPhysicalPipeline(cfg).fit(tr_p, df_val)
            ev = pipe.evaluate(df_val, df_test, run_ablations=False, verify_online=False)
            results[label] = {
                "injection": meta,
                "headline": _extract_headline(ev["full_system"]),
                "fit_time_sec": float(ev["full_system"]["fit_time_sec"]),
            }
            del pipe, ev

        geco_obj: GeCoBaseline | None = None
        geco_spec: Any = None
        res_tr: np.ndarray | None = None
        tr_starts: np.ndarray | None = None
        if compare_geco:
            print(f"[Ablation B1] Fitting & scoring GeCo / GeCo-ValCal with {label} in Train ...", flush=True)
            t0 = time.perf_counter()
            cols = OTPhysicalPipeline.feature_columns(tr_p)
            geco_spec = fit_ot_telemetry_spec(
                tr_p,
                cols,
                dataset_name=dataset_name,
                sampling_hz=sampling_hz,
                max_gap_sec=float(max_gap_sec) if max_gap_sec is not None else None,
            )
            geco_obj = GeCoBaseline(target_val_fpr=target_val_fpr)
            res_tr, tr_starts = geco_obj.fit_equations_on_train(tr_p, geco_spec)
            g_hl, g_s = _score_fitted_geco(
                geco_obj, res_tr, tr_starts, df_val, df_test, geco_spec,
                sampling_hz=sampling_hz, target_val_fpr=target_val_fpr, calibrate_cusum_on_val=False,
            )
            g_dt = time.perf_counter() - t0
            geco_results[label] = {
                "injection": meta,
                "headline": g_hl,
                "fit_time_sec": float(g_dt),
                "geco_calibrated_S": g_s,
            }
            gv_hl, gv_s = _score_fitted_geco(
                geco_obj, res_tr, tr_starts, df_val, df_test, geco_spec,
                sampling_hz=sampling_hz, target_val_fpr=target_val_fpr, calibrate_cusum_on_val=True,
            )
            geco_valcal_b1[label] = {"headline": gv_hl, "geco_calibrated_S": gv_s}

        # ---- B2: Tainted Pre-Deployment (BOTH Train and Val poisoned at ratio `r`, Test strictly clean)
        if include_tainted_val:
            if float(r) == 0.0:
                tainted_val_results[label] = {
                    "val_injection": {"poison_ratio_target": 0.0, "poisoned_rows": 0, "poison_ratio_actual": 0.0, "episodes": 0},
                    "stagephy_v3": dict(results[label]["headline"]),
                    "geco": dict(geco_results[label]["headline"]) if compare_geco else {},
                    "geco_valcal": dict(geco_valcal_b1[label]["headline"]) if compare_geco else {},
                }
            else:
                va_p, val_meta = inject_train_physical_poisoning(df_val, r, seed=poison_seed + 777)
                print(
                    f"[Ablation B2] Tainted Pre-Deployment ({label} in BOTH Train & Val, Test clean): "
                    "StagePhy-Net V3 vs GeCo / GeCo-ValCal ...",
                    flush=True,
                )
                cfg2 = copy.deepcopy(dict(base_cfg))
                cfg2.setdefault("project", {})["seed"] = int(seed)
                pipe2 = OTPhysicalPipeline(cfg2).fit(tr_p, va_p)
                ev2 = pipe2.evaluate(va_p, df_test, run_ablations=False, verify_online=False)
                sp2_hl = _extract_headline(ev2["full_system"])
                del pipe2, ev2

                g2_hl: dict[str, float] = {}
                g2_valcal_hl: dict[str, float] = {}
                if compare_geco and geco_obj is not None and res_tr is not None and tr_starts is not None:
                    g2_hl, _ = _score_fitted_geco(
                        geco_obj, res_tr, tr_starts, va_p, df_test, geco_spec,
                        sampling_hz=sampling_hz, target_val_fpr=target_val_fpr, calibrate_cusum_on_val=False,
                    )
                    g2_valcal_hl, _ = _score_fitted_geco(
                        geco_obj, res_tr, tr_starts, va_p, df_test, geco_spec,
                        sampling_hz=sampling_hz, target_val_fpr=target_val_fpr, calibrate_cusum_on_val=True,
                    )
                tainted_val_results[label] = {
                    "val_injection": val_meta,
                    "stagephy_v3": sp2_hl,
                    "geco": g2_hl,
                    "geco_valcal": g2_valcal_hl,
                }
                del va_p

        del tr_p, geco_obj, res_tr, tr_starts
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "point_adjustment_used": False,
        "ratios": [float(r) for r in ratios],
        "results": results,
        "geco_results": geco_results,
        "geco_valcal_b1": geco_valcal_b1,
        "tainted_train_and_val": tainted_val_results,
    }
