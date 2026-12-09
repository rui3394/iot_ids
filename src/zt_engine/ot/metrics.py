"""Strict non-PA time-series anomaly evaluation suite for Purdue L0-L2 (PR-AUC, <1% FPR, eTaPR, MTTD).

Point-Adjustment (PA) is strictly prohibited throughout this module (Constraint #8).
The `eTaPR` implementation faithfully follows Hwang et al. (ACM SAC 2022, `saurf4ng/eTaPR`)
with mutual iterative pruning, sqrt-length prediction weighting, and `delta = 0.0` by default.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from zt_engine.eval.metrics import (
    DEFAULT_FPR_TARGETS,
    compute_low_fpr_metrics,
    operating_point_metrics,
)


def extract_contiguous_ranges(
    mask: np.ndarray,
    *,
    segment_ids: np.ndarray | None = None,
) -> list[tuple[int, int, str]]:
    """Extract inclusive `(start, end, segment)` ranges of True entries without crossing segments."""
    arr = np.asarray(mask, dtype=bool)
    n = len(arr)
    if n == 0:
        return []
    segs = np.asarray(segment_ids, dtype=object) if segment_ids is not None else np.full(n, "", dtype=object)
    ranges: list[tuple[int, int, str]] = []
    i = 0
    while i < n:
        if not arr[i]:
            i += 1
            continue
        seg = str(segs[i])
        start = i
        while i + 1 < n and arr[i + 1] and str(segs[i + 1]) == seg:
            i += 1
        ranges.append((start, i, seg))
        i += 1
    return ranges


def _overlap_with_optional_ambiguous(
    a_start: int,
    a_end: int,
    amb_start: int,
    amb_end: int,
    p_start: int,
    p_end: int,
) -> float:
    """Overlap score matching Hwang et al. (ACM SAC 2022) with decaying ambiguous tail when delta > 0."""
    # Exact overlap inside the ground-truth anomaly range
    ov_lo = max(a_start, p_start)
    ov_hi = min(a_end, p_end)
    score = float(max(0, ov_hi - ov_lo + 1))

    # Ambiguous post-anomaly decay (only active if delta > 0 and amb_start <= amb_end)
    if amb_start <= amb_end:
        a_lo = max(amb_start, p_start)
        a_hi = min(amb_end, p_end)
        if a_lo <= a_hi:
            span = max(amb_end - amb_start + 1, 1)
            # Cosine/sigmoid decay as in TaPR/eTaPR: decays smoothly from 1 to 0 over ambiguous tail
            # Match official `TaPR._decaying_func`: 1 / (1 + exp(6 * (2*x - 1))) over normalized position
            idx = np.arange(a_lo, a_hi + 1, dtype=np.float64)
            u = (idx - amb_start + 1.0) / float(span + 1.0)
            z = -6.0 + 12.0 * u
            score += float(np.sum(1.0 / (1.0 + np.exp(z))))
    return score


def compute_etapr(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    segment_ids: np.ndarray | None = None,
    theta_p: float = 0.5,
    theta_r: float = 0.1,
    delta: float = 0.0,
) -> dict[str, Any]:
    """Compute Enhanced Time-series-aware Precision and Recall (eTaPR, Hwang et al. SAC'22).

    Strictly NO point adjustment. When `delta=0.0` (recommended strict default), only exact
    in-range overlap counts toward `eTaP` and `eTaR`.
    """
    if not (0.0 <= theta_p <= 1.0 and 0.0 <= theta_r <= 1.0 and 0.0 <= delta <= 1.0):
        raise ValueError("theta_p, theta_r, delta must lie in [0, 1]")

    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    if len(yt) != len(yp):
        raise ValueError("y_true and y_pred must have equal length")

    anomalies = extract_contiguous_ranges(yt, segment_ids=segment_ids)
    predictions = extract_contiguous_ranges(yp, segment_ids=segment_ids)
    n_a = len(anomalies)
    n_p = len(predictions)

    tp_pts = int(np.sum(yt & yp))
    fp_pts = int(np.sum(~yt & yp))
    fn_pts = int(np.sum(yt & ~yp))
    pt_prec = float(tp_pts / max(tp_pts + fp_pts, 1)) if (tp_pts + fp_pts) > 0 else 0.0
    pt_rec = float(tp_pts / max(tp_pts + fn_pts, 1)) if (tp_pts + fn_pts) > 0 else 0.0
    pt_f1 = float(2.0 * pt_prec * pt_rec / (pt_prec + pt_rec)) if (pt_prec + pt_rec) > 0 else 0.0

    if n_a == 0 or n_p == 0:
        return {
            "theta_p": float(theta_p),
            "theta_r": float(theta_r),
            "delta": float(delta),
            "eTaF1": 0.0,
            "eTaP": 0.0,
            "eTaP_d": 0.0,
            "eTaP_p": 0.0,
            "eTaR": 0.0,
            "eTaR_d": 0.0,
            "eTaR_p": 0.0,
            "n_true_attacks": n_a,
            "n_detected_attacks": 0,
            "n_pred_alarms": n_p,
            "n_correct_alarms": 0,
            "n_false_alarm_events": n_p,
            "false_alarm_points": int(fp_pts),
            "point_precision": pt_prec,
            "point_recall": pt_rec,
            "point_f1": pt_f1,
            "point_adjustment_used": False,
        }

    # Build ambiguous tails per anomaly (strictly confined inside the same segment and before next anomaly).
    ambiguous: list[tuple[int, int]] = []
    for i, (a_start, a_end, a_seg) in enumerate(anomalies):
        if delta <= 0.0:
            ambiguous.append((-2, -1))
            continue
        amb_s = a_end + 1
        amb_e = amb_s + int(delta * (a_end - a_start))
        if i + 1 < n_a and anomalies[i + 1][2] == a_seg and amb_e >= anomalies[i + 1][0]:
            amb_e = anomalies[i + 1][0] - 1
        if amb_s > amb_e:
            ambiguous.append((-2, -1))
        else:
            ambiguous.append((amb_s, amb_e))

    max_a = np.array([a_end - a_start + 1 for a_start, a_end, _ in anomalies], dtype=np.float64)
    max_p = np.array([p_end - p_start + 1 for p_start, p_end, _ in predictions], dtype=np.float64)
    pred_weights = np.sqrt(max_p)
    total_pred_weight = float(pred_weights.sum())

    # Exact overlap matrix (zero across different segments).
    mat = np.zeros((n_a, n_p), dtype=np.float64)
    for i, (a_start, a_end, a_seg) in enumerate(anomalies):
        amb_s, amb_e = ambiguous[i]
        a_limit = max(a_end, amb_e)
        for j, (p_start, p_end, p_seg) in enumerate(predictions):
            if a_seg != p_seg or p_end < a_start or p_start > a_limit:
                continue
            mat[i, j] = _overlap_with_optional_ambiguous(a_start, a_end, amb_s, amb_e, p_start, p_end)

    # Mutual iterative pruning (official eTaPR Algorithm 1).
    pruned = mat.copy()
    while True:
        tar = pruned.sum(axis=1) / max_a
        drop_a = (tar > 0.0) & (tar < theta_r)
        if drop_a.any():
            pruned[drop_a, :] = 0.0
        tap = pruned.sum(axis=0) / max_p
        drop_p = (tap > 0.0) & (tap < theta_p)
        if drop_p.any():
            pruned[:, drop_p] = 0.0
        if not drop_a.any() and not drop_p.any():
            break

    # Recall components: eTaR_d, eTaR_p, eTaR
    row_ratio = np.clip(pruned.sum(axis=1) / max_a, 0.0, 1.0)
    r_det = (row_ratio >= theta_r).astype(np.float64)
    etar_d = float(r_det.mean())
    etar_p = float(row_ratio.mean())
    etar = float(((r_det + r_det * row_ratio) * 0.5).mean())

    # Precision components: sqrt(len)-weighted eTaP_d, eTaP_p, eTaP
    col_ratio = np.clip(pruned.sum(axis=0) / max_p, 0.0, 1.0)
    p_det = (col_ratio >= theta_p).astype(np.float64)
    etap_d = float(np.dot(pred_weights, p_det) / max(total_pred_weight, 1e-12))
    etap_p = float(np.dot(pred_weights, col_ratio) / max(total_pred_weight, 1e-12))
    etap = float(np.dot(pred_weights, (p_det + p_det * col_ratio) * 0.5) / max(total_pred_weight, 1e-12))
    etaf1 = float(2.0 * etar * etap / (etar + etap)) if (etar + etap) > 0.0 else 0.0

    correct_mask = p_det > 0.5
    false_alarm_pts = int(sum(int(max_p[j]) for j in range(n_p) if not correct_mask[j]))
    return {
        "theta_p": float(theta_p),
        "theta_r": float(theta_r),
        "delta": float(delta),
        "eTaF1": etaf1,
        "eTaP": etap,
        "eTaP_d": etap_d,
        "eTaP_p": etap_p,
        "eTaR": etar,
        "eTaR_d": etar_d,
        "eTaR_p": etar_p,
        "n_true_attacks": n_a,
        "n_detected_attacks": int(r_det.sum()),
        "n_pred_alarms": n_p,
        "n_correct_alarms": int(correct_mask.sum()),
        "n_false_alarm_events": int((~correct_mask).sum()),
        "false_alarm_points": false_alarm_pts,
        "point_precision": pt_prec,
        "point_recall": pt_rec,
        "point_f1": pt_f1,
        "point_adjustment_used": False,
    }


def compute_operational_ot_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    segment_ids: np.ndarray | None = None,
    sampling_hz: float = 1.0,
    predicted_stages: np.ndarray | None = None,
    true_attack_stages: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute factory-operator metrics: episode detection, MTTD (s), early rate, FA per 8h shift."""
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    anomalies = extract_contiguous_ranges(yt, segment_ids=segment_ids)
    predictions = extract_contiguous_ranges(yp, segment_ids=segment_ids)

    dt = 1.0 / max(float(sampling_hz), 1e-6)
    mttd_sec: list[float] = []
    early_20pct = 0
    early_30s = 0
    detected = 0
    stage_loc_total = 0
    stage_loc_hits = 0

    for a_start, a_end, _ in anomalies:
        sub = yp[a_start : a_end + 1]
        hits = np.flatnonzero(sub)
        if hits.size == 0:
            continue
        detected += 1
        first_offset = int(hits[0])
        lag_sec = first_offset * dt
        mttd_sec.append(lag_sec)
        dur = max(a_end - a_start + 1, 1)
        if first_offset <= 0.20 * dur:
            early_20pct += 1
        if lag_sec <= 30.0:
            early_30s += 1

        if predicted_stages is not None and true_attack_stages is not None:
            gt_st = str(true_attack_stages[a_start]).strip()
            if gt_st:
                stage_loc_total += 1
                # Majority predicted anomalous stage during detected ticks of this attack
                hit_stages = [str(predicted_stages[a_start + h]) for h in hits]
                top_stage = max(set(hit_stages), key=hit_stages.count)
                if top_stage == gt_st:
                    stage_loc_hits += 1

    # Count distinct predicted alarm episodes that have ZERO overlap with any true attack
    pure_fa_episodes = 0
    for p_start, p_end, _ in predictions:
        if not np.any(yt[p_start : p_end + 1]):
            pure_fa_episodes += 1

    benign_hours = float(np.sum(~yt)) * dt / 3600.0
    shifts_8h = benign_hours / 8.0
    n_a = len(anomalies)
    return {
        "n_attack_episodes": n_a,
        "detected_episodes_any_hit": detected,
        "episode_any_hit_rate": float(detected / n_a) if n_a else 0.0,
        "median_mttd_sec": float(np.median(mttd_sec)) if mttd_sec else None,
        "mean_mttd_sec": float(np.mean(mttd_sec)) if mttd_sec else None,
        "early_20pct_rate": float(early_20pct / n_a) if n_a else 0.0,
        "early_30s_rate": float(early_30s / n_a) if n_a else 0.0,
        "benign_hours": benign_hours,
        "pure_false_alarm_episodes": pure_fa_episodes,
        "false_alarms_per_8h_shift": float(pure_fa_episodes / shifts_8h) if shifts_8h > 1e-6 else 0.0,
        "stage_localization_evaluated": stage_loc_total,
        "stage_localization_top1_acc": float(stage_loc_hits / stage_loc_total) if stage_loc_total else None,
    }


def compute_ot_full_metrics(
    y_true: np.ndarray,
    y_risk_score: np.ndarray,
    threshold: float,
    *,
    segment_ids: np.ndarray | None = None,
    sampling_hz: float = 1.0,
    fpr_targets: tuple[float, ...] = DEFAULT_FPR_TARGETS,
    predicted_stages: np.ndarray | None = None,
    true_attack_stages: np.ndarray | None = None,
    include_per_segment: bool = True,
) -> dict[str, Any]:
    """Full three-tier non-PA OT benchmark metrics (Point Low-FPR + eTaPR + Operational MTTD)."""
    yt = np.asarray(y_true, dtype=bool)
    risk = np.asarray(y_risk_score, dtype=np.float64)
    yp = risk >= float(threshold)

    low_fpr = compute_low_fpr_metrics(yt, risk, fpr_targets=fpr_targets)
    low_fpr["base_rate"] = float(yt.mean()) if len(yt) else 0.0

    op = operating_point_metrics(yt, risk, float(threshold))
    op["point_f1"] = (
        float(2.0 * op["precision"] * op["recall"] / (op["precision"] + op["recall"]))
        if (op["precision"] + op["recall"]) > 0.0
        else 0.0
    )

    etapr_01 = compute_etapr(yt, yp, segment_ids=segment_ids, theta_p=0.5, theta_r=0.1, delta=0.0)
    etapr_03 = compute_etapr(yt, yp, segment_ids=segment_ids, theta_p=0.5, theta_r=0.3, delta=0.0)
    etapr_05 = compute_etapr(yt, yp, segment_ids=segment_ids, theta_p=0.5, theta_r=0.5, delta=0.0)
    operational = compute_operational_ot_metrics(
        yt,
        yp,
        segment_ids=segment_ids,
        sampling_hz=sampling_hz,
        predicted_stages=predicted_stages,
        true_attack_stages=true_attack_stages,
    )

    out: dict[str, Any] = {
        "point_adjustment_used": False,
        "low_fpr": low_fpr,
        "operating_point": op,
        "etapr": etapr_01,
        "etapr_theta_r_03": {k: etapr_03[k] for k in ("eTaF1", "eTaP", "eTaR", "eTaR_d", "n_detected_attacks")},
        "etapr_theta_r_05": {k: etapr_05[k] for k in ("eTaF1", "eTaP", "eTaR", "eTaR_d", "n_detected_attacks")},
        "operational": operational,
    }

    if include_per_segment and segment_ids is not None:
        segs = np.asarray(segment_ids, dtype=object)
        unique_segs = list(dict.fromkeys(str(s) for s in segs))
        if len(unique_segs) > 1:
            per_seg: dict[str, Any] = {}
            for seg in unique_segs:
                m = segs == seg
                if yt[m].any() and (~yt[m]).any():
                    per_seg[seg] = compute_ot_full_metrics(
                        yt[m],
                        risk[m],
                        threshold,
                        segment_ids=segs[m],
                        sampling_hz=sampling_hz,
                        fpr_targets=fpr_targets,
                        predicted_stages=predicted_stages[m] if predicted_stages is not None else None,
                        true_attack_stages=true_attack_stages[m] if true_attack_stages is not None else None,
                        include_per_segment=False,
                    )
            out["per_segment"] = per_seg
    return out
