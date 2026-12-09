"""Standalone L0-L2 OT anti-leakage, zero-PA eTaPR, causality, online-equivalence & multi-testbed tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zt_engine.ot.baselines import run_all_ot_baselines  # noqa: E402
from zt_engine.ot.deep_tsad_baselines import CATCHBaseline, DCdetectorBaseline, ModernTCNBaseline  # noqa: E402
from zt_engine.ot.etl_hai import (  # noqa: E402
    assign_contiguous_attack_ids,
    build_synthetic_ot_frame,
    compute_segment_starts,
)
from zt_engine.ot.hybrid_physics import SparseHybridPhysicsModel  # noqa: E402
from zt_engine.ot.metrics import compute_etapr, compute_ot_full_metrics, extract_contiguous_ranges  # noqa: E402
from zt_engine.ot.models import (  # noqa: E402
    CrossSensorInvariantModel,
    OTInvariantGuard,
    OTOnlineScorer,
    StagePhyConsistencyModel,
    causal_bounded_rcusum,
    causal_ewma,
    compute_causal_diff,
)
from zt_engine.ot.pipeline import OTPhysicalPipeline  # noqa: E402
from zt_engine.ot.schema import (  # noqa: E402
    assert_no_ot_leakage,
    default_max_gap_sec,
    find_ot_leaking_columns,
    fit_ot_telemetry_spec,
    infer_batadal_stage,
    infer_hai_stage,
    infer_tep_stage,
)


def test_ot_anti_leakage_whitelist() -> None:
    safe = ["P1_FCV01D", "P2_SIT01", "P3_LIT01", "P4_ST_PO", "x1002_08_SETPOINT_OUT", "bus_modbus_write_rate"]
    assert find_ot_leaking_columns(safe) == []
    assert_no_ot_leakage(safe)

    unsafe = ["eval_is_attack", "eval_attack_id", "attack", "Attack_P1", "label", "timestamp", "segment_id", "split", "target_flag"]
    assert len(find_ot_leaking_columns(unsafe)) == len(unsafe)
    with pytest.raises(ValueError):
        assert_no_ot_leakage(["P1_FT01", "eval_is_attack"])


def test_hai_stage_inference_covers_ovation_tags_and_bus() -> None:
    assert infer_hai_stage("P1_FCV01D") == "P1"
    assert infer_hai_stage("x1001_05_SETPOINT_OUT") == "P1"
    assert infer_hai_stage("x1003_24_SUM_OUT") == "P1"
    assert infer_hai_stage("P2_SIT01") == "P2"
    assert infer_hai_stage("P3_LIT01") == "P3"
    assert infer_hai_stage("P4_ST_TT01") == "P4"
    assert infer_hai_stage("bus_modbus_fc16_rate") == "BUS"
    assert infer_hai_stage("UNKNOWN_SENSOR") == "OTHER"


def test_segment_boundary_resets_diff_and_ewma() -> None:
    ts = list(pd.date_range("2022-08-01 00:00:00", periods=4, freq="1s")) + list(
        pd.date_range("2022-08-02 00:00:00", periods=4, freq="1s")
    )
    df = pd.DataFrame({"timestamp": ts, "segment_id": ["s1"] * 4 + ["s2"] * 4})
    starts = compute_segment_starts(df, max_gap_sec=2.0)
    assert starts.tolist() == [True, False, False, False, True, False, False, False]

    x = np.array([[10.0], [12.0], [15.0], [20.0], [100.0], [101.0], [103.0], [106.0]], dtype=np.float32)
    dx = compute_causal_diff(x, starts)
    assert dx[0, 0] == 0.0 and dx[4, 0] == 0.0
    assert dx[1, 0] == pytest.approx(2.0) and dx[5, 0] == pytest.approx(1.0)

    sm = causal_ewma(np.array([10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0]), starts, alpha=0.25)
    assert sm[4] == pytest.approx(0.0)


def test_contiguous_attack_ids_never_merge_across_segments() -> None:
    starts = np.array([True, False, False, True, False, False])
    mask = np.array([False, True, True, True, True, False])
    ids = assign_contiguous_attack_ids(mask, starts)
    assert ids.tolist() == [0, 1, 1, 2, 2, 0]
    ranges = extract_contiguous_ranges(mask, segment_ids=np.array(["a", "a", "a", "b", "b", "b"]))
    assert ranges == [(1, 2, "a"), (3, 4, "b")]


def test_etapr_strictly_forbids_point_adjustment_inflation() -> None:
    y_true = np.zeros(200, dtype=bool)
    y_true[50:150] = True
    y_pred = np.zeros(200, dtype=bool)
    y_pred[100] = True

    res = compute_etapr(y_true, y_pred, theta_p=0.5, theta_r=0.1, delta=0.0)
    assert res["point_adjustment_used"] is False
    assert res["eTaR"] == 0.0
    assert res["eTaR_d"] == 0.0
    assert res["eTaF1"] == 0.0
    assert res["point_recall"] == pytest.approx(0.01)


def test_etapr_perfect_and_partial_and_false_alarm_penalties() -> None:
    y_true = np.zeros(100, dtype=bool)
    y_true[20:40] = True
    y_true[60:80] = True

    perf = compute_etapr(y_true, y_true.copy(), theta_p=0.5, theta_r=0.1, delta=0.0)
    assert perf["eTaF1"] == pytest.approx(1.0)
    assert perf["eTaP"] == pytest.approx(1.0)
    assert perf["eTaR"] == pytest.approx(1.0)
    assert perf["n_false_alarm_events"] == 0

    y_pred = np.zeros(100, dtype=bool)
    y_pred[20:30] = True
    y_pred[0:16] = True
    part = compute_etapr(y_true, y_pred, theta_p=0.5, theta_r=0.1, delta=0.0)
    assert part["eTaR_d"] == pytest.approx(0.5)
    assert part["eTaR"] == pytest.approx(0.375)
    expected_etap = np.sqrt(10.0) / (np.sqrt(10.0) + 4.0)
    assert part["eTaP"] == pytest.approx(expected_etap, rel=1e-6)
    assert part["n_false_alarm_events"] == 1


def test_ot_full_metrics_marks_no_pa() -> None:
    y_true = np.array([False] * 40 + [True] * 20 + [False] * 40)
    risk = np.where(y_true, 0.9, 0.1)
    m = compute_ot_full_metrics(y_true, risk, threshold=0.5, segment_ids=np.array(["test_1"] * 100))
    assert m["point_adjustment_used"] is False
    assert m["low_fpr"]["pr_auc"] == pytest.approx(1.0)
    assert m["etapr"]["eTaF1"] == pytest.approx(1.0)
    assert m["operational"]["median_mttd_sec"] == pytest.approx(0.0)
    assert m["operational"]["false_alarms_per_8h_shift"] == pytest.approx(0.0)


def test_sparse_hybrid_physics_batch_online_parity_and_switch_discovery() -> None:
    rng = np.random.default_rng(123)
    n = 600
    starts = np.zeros(n, dtype=bool)
    starts[0] = True
    starts[300] = True

    m = (rng.random((n, 1)) > 0.5).astype(np.float32)
    x = np.zeros((n, 3), dtype=np.float32)
    for t in range(1, n):
        if starts[t]:
            x[t] = rng.normal(0.0, 0.2, size=3).astype(np.float32)
            continue
        x[t, 0] = 0.85 * x[t - 1, 0] + rng.normal(0.0, 0.05)
        x[t, 1] = 0.60 * x[t - 1, 1] + 0.90 * m[t - 1, 0] * x[t - 1, 0] + rng.normal(0.0, 0.02)
        x[t, 2] = 0.70 * x[t - 1, 2] + 0.30 * x[t - 1, 1] + rng.normal(0.0, 0.03)
    dx = compute_causal_diff(x, starts)

    hyb = SparseHybridPhysicsModel(max_terms=5).fit(
        x, dx, m, starts, cont_names=["P1_FT", "P1_LT", "P2_PT"], disc_names=["P1_PUMP"]
    )
    signed_b, abs_b = hyb.predict_and_residual(x, dx, m, starts)
    assert np.allclose(abs_b[starts], 0.0, atol=1e-7)

    for t in range(n):
        if starts[t]:
            s_o, a_o = hyb.step_one_residual(x[t], None, None, None)
        else:
            s_o, a_o = hyb.step_one_residual(x[t], x[t - 1], dx[t - 1], m[t - 1])
        assert np.allclose(s_o, signed_b[t], atol=1e-5)
        assert np.allclose(a_o, abs_b[t], atol=1e-5)

    eqs = hyb.format_equations()
    graph = hyb.dependency_graph()
    assert "P1_LT" in eqs and "P1_PUMP" in eqs["P1_LT"]
    assert any(edge["kind"] in ("hybrid_switch", "discrete_mode") for edge in graph["P1_LT"])

    hyb2 = SparseHybridPhysicsModel.from_state_dict(hyb.state_dict())
    _, abs_b2 = hyb2.predict_and_residual(x, dx, m, starts)
    assert np.allclose(abs_b, abs_b2, atol=1e-7)


def test_causal_bounded_rcusum_segment_reset_and_cap() -> None:
    z = np.array([[5.0], [5.0], [5.0], [5.0], [2.0], [0.0]], dtype=np.float64)
    starts = np.array([True, False, False, False, True, False])
    drift = np.array([1.0], dtype=np.float64)
    cap = np.array([10.0], dtype=np.float64)
    c = causal_bounded_rcusum(z, starts, drift, cap, decay=1.0)
    assert np.allclose(c[:, 0], [4.0, 8.0, 10.0, 10.0, 1.0, 0.0], atol=1e-7)

    c_leaky = causal_bounded_rcusum(z, starts, drift, cap, decay=0.5)
    assert np.allclose(c_leaky[:, 0], [4.0, 6.0, 7.0, 7.5, 1.0, 0.0], atol=1e-7)


def test_cross_sensor_invariant_zero_diag_and_zero_intrastage() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(500, 6)).astype(np.float32)
    x[:, 3] = 0.8 * x[:, 0] + 0.5 * x[:, 1] + 0.01 * rng.normal(size=500)
    stage_pos = {"P1": [0, 1, 2], "P2": [3, 4, 5]}
    inv = CrossSensorInvariantModel(ridge_lambda=1e-2).fit(x, stage_pos)
    assert inv.w_all is not None and inv.w_xstage is not None
    assert np.allclose(np.diag(inv.w_all), 0.0, atol=1e-7)
    assert np.allclose(inv.w_xstage[:3, :3], 0.0, atol=1e-7)
    assert np.allclose(inv.w_xstage[3:, 3:], 0.0, atol=1e-7)


def test_ot_guard_admits_clean_rules_and_rejects_drifting_channels() -> None:
    df = build_synthetic_ot_frame(n_train=600, n_val=300, n_test=600, seed=11)
    cols = OTPhysicalPipeline.feature_columns(df)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)
    spec = fit_ot_telemetry_spec(tr, cols)

    va_drift = va.copy()
    va_drift["P1_SP01"] = va_drift["P1_SP01"] + 500.0
    guard = OTInvariantGuard(max_benign_val_rate=0.0, envelope_margin_ratio=0.50).fit_and_admit(
        va_drift[cols].to_numpy(dtype=np.float32), spec
    )
    sp_idx = cols.index("P1_SP01")
    ilk_idx = cols.index("P3_ILK01")
    pv_idx = cols.index("P1_PV01")
    assert sp_idx not in guard.admitted_envelope
    assert ilk_idx in guard.admitted_constant

    probe = va[cols].iloc[:3].to_numpy(dtype=np.float32, copy=True)
    probe[1, pv_idx] += 500.0
    probe[2, ilk_idx] = 0.0
    tiers, hard, stages, reasons = guard.evaluate_batch(probe, spec)
    assert tiers.tolist() == [0.0, 1.0, 2.0]
    assert hard.tolist() == [False, True, True]
    assert stages[1] == "P1" and stages[2] == "P3"
    for i in range(3):
        rt, rh, rs, rr = guard.evaluate_row(probe[i], spec)
        assert rt == tiers[i] and rh == bool(hard[i]) and rs == stages[i] and rr == reasons[i]


def test_train_poisoning_isolation_never_mutates_input_or_eval() -> None:
    from zt_engine.ot.robustness import inject_train_physical_poisoning

    df = build_synthetic_ot_frame(n_train=600, n_val=200, n_test=400, seed=19)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    tr_orig = tr.copy(deep=True)

    p0, m0 = inject_train_physical_poisoning(tr, 0.0, seed=42)
    assert m0["poisoned_rows"] == 0
    pd.testing.assert_frame_equal(p0, tr_orig)

    p2, m2 = inject_train_physical_poisoning(tr, 0.02, seed=42, episode_len=30)
    pd.testing.assert_frame_equal(tr, tr_orig)
    assert m2["poisoned_rows"] > 0
    assert (p2["timestamp"] == tr_orig["timestamp"]).all()
    assert (p2["eval_is_attack"] == tr_orig["eval_is_attack"]).all()


def test_stagephy_strict_causality_and_online_batch_equivalence_and_rollback() -> None:
    df = build_synthetic_ot_frame(n_train=800, n_val=400, n_test=1000, seed=42)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)

    cfg = {
        "project": {"device": "cpu", "seed": 42},
        "data": {"dataset_name": "synthetic_hai", "sampling_hz": 1.0, "max_gap_sec": 2.0},
        "model": {"stage_hidden": 12, "horizon_k": 5, "seq_len": 32, "epochs": 2, "batch_size": 32, "samples_per_epoch": 512},
        "calibration": {"target_val_fpr": 0.01},
    }
    pipe = OTPhysicalPipeline(cfg).fit(tr, va)

    te_clean = te.iloc[:300].copy().reset_index(drop=True)
    te_future_mut = te_clean.copy()
    te_future_mut.loc[221:, "P1_PV01"] = te_future_mut.loc[221:, "P1_PV01"] + 99.0
    s_clean = pipe.model.score(te_clean)
    s_mut = pipe.model.score(te_future_mut)
    assert np.allclose(s_clean.ranking_score[:221], s_mut.ranking_score[:221], atol=1e-6)
    assert np.allclose(s_clean.risk[:221], s_mut.risk[:221], atol=1e-6)

    multi = pd.concat([va.iloc[:40], te.iloc[:80]], ignore_index=True)
    eq = pipe.verify_online_equivalence(multi, n_ticks=120)
    assert eq["max_risk_abs_diff"] < 1e-5
    assert eq["max_ranking_abs_diff"] < 1e-5
    assert eq["decision_mismatches"] == 0

    scorer = OTOnlineScorer(pipe.model)
    cols = pipe.spec.feature_columns
    raw = te[cols].to_numpy(dtype=np.float32)
    for i in range(15):
        scorer.score_tick(raw[i], segment_id="test_1", timestamp_sec=float(i), learn=True)
    bogus = raw[15].copy()
    bogus[:] = bogus + 50.0
    _ = scorer.score_tick(bogus, segment_id="test_1", timestamp_sec=15.0, learn=False)
    v_after_probe = scorer.score_tick(raw[15], segment_id="test_1", timestamp_sec=15.0, learn=True)

    scorer_ref = OTOnlineScorer(pipe.model)
    for i in range(16):
        v_ref = scorer_ref.score_tick(raw[i], segment_id="test_1", timestamp_sec=float(i), learn=True)
    assert abs(v_after_probe.ranking_score - v_ref.ranking_score) < 1e-7

    ev = pipe.evaluate(va, te, run_ablations=True, verify_online=True)
    assert ev["full_system"]["point_adjustment_used"] is False
    assert ev["full_system"]["low_fpr"]["pr_auc"] > 0.70
    assert ev["full_system"]["etapr"]["eTaR_d"] > 0.50

    comp_art = pipe.model.export_comprehensible_artifacts()
    assert comp_art["n_equations"] == len(pipe.spec.continuous_indices)
    assert comp_art["avg_terms_per_equation"] >= 1.0

    reloaded = StagePhyConsistencyModel.from_checkpoint_dict(pipe.model.checkpoint_dict(), device="cpu")
    s_orig = pipe.model.score(te.iloc[:120].reset_index(drop=True))
    s_relo = reloaded.score(te.iloc[:120].reset_index(drop=True))
    assert np.allclose(s_orig.ranking_score, s_relo.ranking_score, atol=1e-6)

    base = run_all_ot_baselines(tr, va, te, pipe.spec, target_val_fpr=0.01, device="cpu", seed=42, quick=True)
    assert set(base.keys()) == {
        "PCA-SPE",
        "IsolationForest",
        "PASAD",
        "Ridge-AR",
        "USAD",
        "GDN-Lite",
        "SIMPLE",
        "GeCo",
        "GeCo-ValCal",
    }
    assert "geco_calibrated_S" in base["GeCo"] and "geco_calibrated_S" in base["GeCo-ValCal"]
    for bm in base.values():
        assert bm["point_adjustment_used"] is False


def test_deep_tsad_2023_2025_baselines_strict_causality_and_zero_pa() -> None:
    df = build_synthetic_ot_frame(n_train=400, n_val=200, n_test=300, seed=7)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "val"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    spec = fit_ot_telemetry_spec(tr, OTPhysicalPipeline.feature_columns(tr))

    te_mut = te.copy()
    te_mut.loc[151:, "P1_PV01"] = te_mut.loc[151:, "P1_PV01"] + 50.0
    for cls in (DCdetectorBaseline, ModernTCNBaseline, CATCHBaseline):
        m1 = cls(epochs=2, steps_per_epoch=10, batch_size=32, device="cpu", seed=13)
        _, s_clean = m1.fit_and_score(tr, va, te, spec)
        m2 = cls(epochs=2, steps_per_epoch=10, batch_size=32, device="cpu", seed=13)
        _, s_mut = m2.fit_and_score(tr, va, te_mut, spec)
        assert np.allclose(s_clean[:151], s_mut[:151], atol=1e-5), f"{cls.name} leaked future ticks!"

    res = run_all_ot_baselines(tr, va, te, spec, quick=True, include_deep_tsad=True, only_deep_tsad=True)
    assert set(res.keys()) == {"DCdetector", "ModernTCN", "CATCH"}
    for m in res.values():
        assert m["point_adjustment_used"] is False


def test_real_hai_2305_parquet_contract_if_built() -> None:
    pq = ROOT / "data" / "processed" / "hai_2305_canonical.parquet"
    if not pq.exists():
        pytest.skip("hai_2305_canonical.parquet not built yet")
    df = pd.read_parquet(pq, columns=["timestamp", "segment_id", "split", "eval_is_attack", "eval_attack_id"])
    assert set(df["split"].unique()) == {"train", "val", "test"}
    assert int(df.loc[df["split"] == "train", "eval_is_attack"].sum()) == 0
    assert int(df.loc[df["split"] == "val", "eval_is_attack"].sum()) == 0
    assert int(df.loc[df["split"] == "test", "eval_is_attack"].sum()) > 10_000
    assert int(df.loc[df["split"] == "test", "eval_attack_id"].max()) >= 50
    all_cols = list(__import__("pyarrow.parquet").parquet.read_schema(pq).names)
    feat_cols = [c for c in all_cols if c not in ("timestamp", "segment_id", "split", "eval_is_attack", "eval_attack_id", "eval_attack_stage")]
    assert len(feat_cols) == 86
    assert find_ot_leaking_columns(feat_cols) == []
    assert all(infer_hai_stage(c) in ("P1", "P2", "P3", "P4") for c in feat_cols)


def test_real_batadal_and_tep_parquet_contracts_if_built() -> None:
    bat_pq = ROOT / "data" / "processed" / "batadal_canonical.parquet"
    if bat_pq.exists():
        bdf = pd.read_parquet(bat_pq)
        assert set(bdf["split"].unique()) == {"train", "val", "test"}
        assert int(bdf.loc[bdf["split"] == "train", "eval_is_attack"].sum()) == 0
        assert int(bdf.loc[bdf["split"] == "val", "eval_is_attack"].sum()) == 0
        assert int(bdf.loc[bdf["split"] == "test", "eval_is_attack"].sum()) == 899
        assert int(bdf.loc[bdf["split"] == "test", "eval_attack_id"].max()) == 14
        fcols = OTPhysicalPipeline.feature_columns(bdf)
        assert len(fcols) == 43
        assert find_ot_leaking_columns(fcols) == []
        assert all(infer_batadal_stage(c).startswith("PLC") for c in fcols)
        te_starts = compute_segment_starts(
            bdf[bdf["split"] == "test"].reset_index(drop=True), max_gap_sec=default_max_gap_sec(1.0 / 3600.0)
        )
        assert int(te_starts.sum()) == 2

    tep_pq = ROOT / "data" / "processed" / "tep_canonical.parquet"
    if tep_pq.exists():
        tdf = pd.read_parquet(tep_pq)
        assert set(tdf["split"].unique()) == {"train", "val", "test"}
        assert int(tdf.loc[tdf["split"] == "train", "eval_is_attack"].sum()) == 0
        assert int(tdf.loc[tdf["split"] == "val", "eval_is_attack"].sum()) == 0
        assert int(tdf.loc[tdf["split"] == "test", "eval_is_attack"].sum()) == 21 * 800
        assert int(tdf.loc[tdf["split"] == "test", "eval_attack_id"].max()) == 21
        fcols = OTPhysicalPipeline.feature_columns(tdf)
        assert len(fcols) == 52
        assert find_ot_leaking_columns(fcols) == []
        assert all(infer_tep_stage(c).startswith("U") for c in fcols)
        te_starts = compute_segment_starts(
            tdf[tdf["split"] == "test"].reset_index(drop=True), max_gap_sec=default_max_gap_sec(1.0 / 180.0)
        )
        assert int(te_starts.sum()) == 21
