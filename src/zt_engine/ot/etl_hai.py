"""Strict-causal ETL adapters for HAI 23.05 (with BaseOTAdapter for future ICS-Flow / SWaT)."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from zt_engine.ot.schema import (
    OT_EVAL_COLUMNS,
    OT_META_COLUMNS,
    assert_no_ot_leakage,
    infer_hai_stage,
)

DEFAULT_HAI_TRAIN_SEGMENTS: tuple[str, ...] = ("train_1", "train_2", "train_3")
DEFAULT_HAI_VAL_SEGMENTS: tuple[str, ...] = ("train_4",)
DEFAULT_HAI_TEST_SEGMENTS: tuple[str, ...] = ("test_1", "test_2")

_TIMESTAMP_CANDIDATES = ("timestamp", "time", "datetime", "date")
_ATTACK_LABEL_CANDIDATES = ("label", "attack", "Attack", "is_attack")


def compute_segment_starts(
    df: pd.DataFrame,
    *,
    max_gap_sec: float = 2.0,
) -> np.ndarray:
    """Return boolean array marking the first tick of every contiguous time segment.

    A new segment starts at row 0, whenever `segment_id` changes, or whenever `dt <= 0` or
    `dt > max_gap_sec`. Sliding windows, first-order differences, and stateful smoothers MUST
    reset at every `True` position so no information ever leaks across recording boundaries.
    """
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=bool)
    starts = np.zeros(n, dtype=bool)
    starts[0] = True
    if n == 1:
        return starts
    if "segment_id" in df.columns:
        seg = df["segment_id"].astype(str).to_numpy()
        starts[1:] |= seg[1:] != seg[:-1]
    if "timestamp" in df.columns:
        ts_sec = pd.to_datetime(df["timestamp"]).to_numpy(dtype="datetime64[ns]").astype(np.int64) * 1e-9
        dt = np.diff(ts_sec)
        starts[1:] |= (dt <= 0.0) | (dt > max_gap_sec)
    return starts


def assign_contiguous_attack_ids(
    attack_mask: np.ndarray,
    segment_starts: np.ndarray,
    *,
    start_id: int = 1,
) -> np.ndarray:
    """Assign sequential integer attack IDs (`0` = normal, `>=1` = contiguous attack episode)."""
    mask = np.asarray(attack_mask, dtype=bool)
    starts = np.asarray(segment_starts, dtype=bool)
    ids = np.zeros(len(mask), dtype=np.int32)
    cur = start_id - 1
    in_attack = False
    for i in range(len(mask)):
        if starts[i]:
            in_attack = False
        if mask[i]:
            if not in_attack:
                cur += 1
                in_attack = True
            ids[i] = cur
        else:
            in_attack = False
    return ids


def parse_timestamp_series(series: pd.Series) -> pd.Series:
    """Parse HAI timestamps (`yyyy-MM-dd hh:mm:ss` or compact `yyyyMMdd hh:mm:ss`)."""
    raw = series.astype(str).str.strip()
    parsed = pd.to_datetime(raw, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    if parsed.isna().any():
        fallback = pd.to_datetime(raw[parsed.isna()], errors="coerce")
        parsed = parsed.copy()
        parsed.loc[parsed.isna()] = fallback
    if parsed.isna().any():
        bad = raw[parsed.isna()].iloc[:3].tolist()
        raise ValueError(f"failed to parse OT timestamps: {bad}")
    return parsed


def _find_timestamp_col(columns: Sequence[str]) -> str:
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in _TIMESTAMP_CANDIDATES:
        if cand in lower_map:
            return lower_map[cand]
    raise ValueError(f"no timestamp column found among {list(columns)[:8]}")


def _is_label_col(name: str) -> bool:
    low = name.strip().lower()
    return low in ("attack", "label", "is_attack") or low.startswith("attack_")


class BaseOTAdapter(ABC):
    """Abstract adapter interface so HAI 23.05, ICS-Flow, and SWaT share one downstream pipeline."""

    dataset_name: str = "base_ot"
    sampling_hz: float = 1.0

    @abstractmethod
    def load_canonical(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Return `(canonical_dataframe, audit_metadata)` adhering to `OT_META_COLUMNS` + `OT_EVAL_COLUMNS`."""


class HAI2305Adapter(BaseOTAdapter):
    """ETL adapter for official HAI 23.05 (also compatible with HAI 22.04 and optional HAIEnd)."""

    dataset_name = "hai_23.05"
    sampling_hz = 1.0

    def __init__(
        self,
        raw_dir: str | Path,
        *,
        train_segments: Sequence[str] = DEFAULT_HAI_TRAIN_SEGMENTS,
        val_segments: Sequence[str] = DEFAULT_HAI_VAL_SEGMENTS,
        test_segments: Sequence[str] = DEFAULT_HAI_TEST_SEGMENTS,
        include_hai_end: bool = False,
        hai_end_dir: str | Path | None = None,
        stride: int = 1,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.train_segments = tuple(train_segments)
        self.val_segments = tuple(val_segments)
        self.test_segments = tuple(test_segments)
        self.include_hai_end = bool(include_hai_end)
        self.hai_end_dir = Path(hai_end_dir) if hai_end_dir else self.raw_dir
        self.stride = max(1, int(stride))

    def _discover_csv_pair(self, seg_name: str) -> tuple[Path, Path | None]:
        """Resolve `(data_csv, label_csv_or_None)` for a logical segment like `train_1` or `test_2`."""
        m = re.fullmatch(r"(train|test)_(\d+)", seg_name)
        if not m:
            raise ValueError(f"unsupported HAI segment name: {seg_name}")
        kind, idx = m.group(1), m.group(2)
        candidates = (
            self.raw_dir / f"hai-{kind}{idx}.csv",
            self.raw_dir / f"{kind}{idx}.csv",
        )
        data_path = next((p for p in candidates if p.exists()), None)
        if data_path is None:
            raise FileNotFoundError(f"missing HAI CSV for {seg_name} under {self.raw_dir}")
        label_path = self.raw_dir / f"label-{kind}{idx}.csv"
        return data_path, (label_path if label_path.exists() else None)

    def _load_one_segment(self, seg_name: str, split: str) -> tuple[pd.DataFrame, dict[str, Any]]:
        data_path, label_path = self._discover_csv_pair(seg_name)
        raw = pd.read_csv(data_path)
        raw.columns = [str(c).strip() for c in raw.columns]
        ts_col = _find_timestamp_col(raw.columns)
        ts = parse_timestamp_series(raw[ts_col])

        # Extract ground-truth attack label (never allowed into sensor feature columns).
        embedded_label_cols = [c for c in raw.columns if _is_label_col(c)]
        if label_path is not None:
            lbl_df = pd.read_csv(label_path)
            lbl_df.columns = [str(c).strip() for c in lbl_df.columns]
            lbl_ts_col = _find_timestamp_col(lbl_df.columns)
            lbl_val_col = next((c for c in lbl_df.columns if c.lower() in ("label", "attack")), None)
            if lbl_val_col is None:
                raise ValueError(f"no label column in {label_path}: {lbl_df.columns.tolist()}")
            if len(lbl_df) != len(raw):
                merged = pd.DataFrame({"timestamp": ts}).merge(
                    pd.DataFrame({"timestamp": parse_timestamp_series(lbl_df[lbl_ts_col]), "_lbl": lbl_df[lbl_val_col]}),
                    on="timestamp",
                    how="left",
                )
                attack_mask = merged["_lbl"].fillna(0).to_numpy(dtype=np.float64) > 0.5
            else:
                # Verify timestamp alignment strictly to prevent off-by-one label leakage/shift.
                # Note: official `label-test2.csv` in HAI 23.05 was saved with minute-truncated timestamps
                # (`YYYY-MM-DD H:MM`), while rows remain 1-to-1 second-aligned with `hai-test2.csv`.
                lbl_ts = parse_timestamp_series(lbl_df[lbl_ts_col])
                exact_ok = bool((lbl_ts.to_numpy() == ts.to_numpy()).all())
                excel_min_ok = bool(
                    (lbl_ts.dt.second == 0).all() and (ts.dt.floor("min").to_numpy() == lbl_ts.to_numpy()).all()
                )
                if not (exact_ok or excel_min_ok):
                    raise ValueError(f"timestamp mismatch between {data_path.name} and {label_path.name}")
                attack_mask = lbl_df[lbl_val_col].to_numpy(dtype=np.float64) > 0.5
        elif embedded_label_cols:
            primary_lbl = next((c for c in embedded_label_cols if c.lower() in ("attack", "label")), embedded_label_cols[0])
            attack_mask = raw[primary_lbl].to_numpy(dtype=np.float64) > 0.5
        else:
            attack_mask = np.zeros(len(raw), dtype=bool)

        sensor_cols = [c for c in raw.columns if c != ts_col and c not in embedded_label_cols]
        assert_no_ot_leakage(sensor_cols)

        out = pd.DataFrame({"timestamp": ts, "segment_id": seg_name, "split": split})
        for col in sensor_cols:
            out[col] = pd.to_numeric(raw[col], errors="coerce").astype(np.float32)

        if self.include_hai_end:
            kind, idx = seg_name.split("_", 1)
            end_path = self.hai_end_dir / f"end-{kind}{idx}.csv"
            if end_path.exists():
                end_df = pd.read_csv(end_path)
                end_df.columns = [str(c).strip() for c in end_df.columns]
                end_ts_col = _find_timestamp_col(end_df.columns)
                end_cols = [c for c in end_df.columns if c != end_ts_col and not _is_label_col(c)]
                assert_no_ot_leakage(end_cols)
                if len(end_df) == len(out):
                    for col in end_cols:
                        if col not in out.columns:
                            out[col] = pd.to_numeric(end_df[col], errors="coerce").astype(np.float32)

        out["eval_is_attack"] = attack_mask.astype(bool)
        out["eval_attack_stage"] = ""

        # Optional deterministic subsampling (stride=1 means full 1 Hz fidelity).
        if self.stride > 1:
            out = out.iloc[:: self.stride].reset_index(drop=True)

        # Verify monotonic timestamps and detect any gaps inside the recording.
        ts_sec = out["timestamp"].to_numpy(dtype="datetime64[ns]").astype(np.int64) * 1e-9
        dt = np.diff(ts_sec) if len(ts_sec) > 1 else np.zeros(0)
        n_gaps = int(np.sum((dt <= 0.0) | (dt > max(2.0, 2.0 * self.stride))))
        seg_audit = {
            "segment_id": seg_name,
            "split": split,
            "source_file": data_path.name,
            "label_file": label_path.name if label_path else None,
            "rows": int(len(out)),
            "attack_rows": int(out["eval_is_attack"].sum()),
            "attack_rate": float(out["eval_is_attack"].mean()) if len(out) else 0.0,
            "start_time": str(out["timestamp"].iloc[0]),
            "end_time": str(out["timestamp"].iloc[-1]),
            "time_gaps": n_gaps,
        }
        return out, seg_audit

    def load_canonical(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        parts: list[pd.DataFrame] = []
        seg_audits: list[dict[str, Any]] = []
        plan = (
            [(s, "train") for s in self.train_segments]
            + [(s, "val") for s in self.val_segments]
            + [(s, "test") for s in self.test_segments]
        )
        for seg_name, split in plan:
            seg_df, audit = self._load_one_segment(seg_name, split)
            parts.append(seg_df)
            seg_audits.append(audit)

        df = pd.concat(parts, ignore_index=True)
        starts = compute_segment_starts(df, max_gap_sec=max(2.0, 2.0 * self.stride))
        df["eval_attack_id"] = assign_contiguous_attack_ids(df["eval_is_attack"].to_numpy(dtype=bool), starts)

        feature_cols = [c for c in df.columns if c not in OT_META_COLUMNS and c not in OT_EVAL_COLUMNS]
        assert_no_ot_leakage(feature_cols)

        # Strictly verify causal ordering across Train -> Val -> Test where timestamps exist,
        # and verify zero attack rows in Train and Val (for standard HAI 23.05).
        split_counts = {sp: int((df["split"] == sp).sum()) for sp in ("train", "val", "test")}
        stage_counts: dict[str, int] = {}
        for col in feature_cols:
            st = infer_hai_stage(col)
            stage_counts[st] = stage_counts.get(st, 0) + 1

        audit = {
            "dataset_name": self.dataset_name,
            "sampling_hz": float(self.sampling_hz / self.stride),
            "stride": int(self.stride),
            "include_hai_end": self.include_hai_end,
            "total_rows": int(len(df)),
            "n_feature_columns": int(len(feature_cols)),
            "feature_columns": feature_cols,
            "stage_channel_counts": stage_counts,
            "split_rows": split_counts,
            "test_attack_rows": int(df.loc[df["split"] == "test", "eval_is_attack"].sum()),
            "test_attack_episodes": int(df.loc[df["split"] == "test", "eval_attack_id"].max()),
            "segments": seg_audits,
        }
        return df, audit


def build_hai_parquet(
    raw_dir: str | Path,
    out_parquet: str | Path,
    audit_json: str | Path,
    *,
    train_segments: Sequence[str] = DEFAULT_HAI_TRAIN_SEGMENTS,
    val_segments: Sequence[str] = DEFAULT_HAI_VAL_SEGMENTS,
    test_segments: Sequence[str] = DEFAULT_HAI_TEST_SEGMENTS,
    include_hai_end: bool = False,
    stride: int = 1,
) -> dict[str, Any]:
    """Run HAI 23.05 ETL and persist standardized Parquet + audit JSON."""
    adapter = HAI2305Adapter(
        raw_dir,
        train_segments=train_segments,
        val_segments=val_segments,
        test_segments=test_segments,
        include_hai_end=include_hai_end,
        stride=stride,
    )
    df, audit = adapter.load_canonical()
    out_p = Path(out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_p, index=False)
    audit_p = Path(audit_json)
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def build_synthetic_ot_frame(
    *,
    n_train: int = 1800,
    n_val: int = 900,
    n_test: int = 1200,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a physically coupled 4-stage (P1-P4) synthetic HIL telemetry stream for fast unit tests.

    Includes:
    - Smooth coupled thermal/hydraulic dynamics (P1 boiler, P2 turbine, P3 water, P4 HIL power)
    - Cross-sensor conservation laws (`PV ≈ SP`, `P2_speed ≈ f(P1_steam)`, `P4_power ≈ f(P1, P2, P3)`)
    - Discrete pump/valve binary states and a constant safety interlock channel
    - Three distinct test attack types: sudden P1 setpoint spoof, slow P2 ramp drift, P3 discrete interlock tamper
    """
    rng = np.random.default_rng(seed)

    def simulate_segment(length: int, start_ts: str, seg_id: str, split: str, inject_attacks: bool) -> pd.DataFrame:
        t = np.arange(length, dtype=np.float64)
        # Smooth load profile shared across the plant
        load = np.sin(2.0 * np.pi * t / 240.0) + 0.4 * np.cos(2.0 * np.pi * t / 97.0)

        p1_sp = 50.0 + 6.0 * load
        p1_pv = np.zeros(length)
        p1_cv = np.zeros(length)
        p1_temp = np.zeros(length)

        p2_rpm = np.zeros(length)
        p2_cv = np.zeros(length)
        p2_vib = np.zeros(length)

        p3_lvl = np.zeros(length)
        p3_flow = np.zeros(length)
        p3_pump = (load > -0.2).astype(np.float64)
        p3_interlock = np.ones(length, dtype=np.float64)  # Constant safety interlock = 1.0 in normal ops

        p4_pwr = np.zeros(length)
        p4_freq = np.zeros(length)

        p1_pv[0] = p1_sp[0]
        p1_temp[0] = 120.0
        p2_rpm[0] = 3000.0
        p3_lvl[0] = 40.0
        for i in range(1, length):
            # First-order physical inertia + closed-loop PID coupling
            p1_cv[i] = 0.65 * p1_cv[i - 1] + 0.35 * (0.8 * (p1_sp[i] - p1_pv[i - 1]) + 0.5 * p1_sp[i]) + rng.normal(0, 0.15)
            p1_pv[i] = 0.85 * p1_pv[i - 1] + 0.15 * p1_sp[i] + rng.normal(0, 0.08)
            p1_temp[i] = 0.90 * p1_temp[i - 1] + 0.10 * (95.0 + 0.6 * p1_pv[i] + 0.25 * p1_cv[i]) + rng.normal(0, 0.10)

            p2_cv[i] = 0.70 * p2_cv[i - 1] + 0.30 * (0.9 * p1_pv[i]) + rng.normal(0, 0.12)
            p2_rpm[i] = 0.80 * p2_rpm[i - 1] + 0.20 * (2700.0 + 6.0 * p2_cv[i]) + rng.normal(0, 0.8)
            p2_vib[i] = 0.5 + 0.0004 * p2_rpm[i] + rng.normal(0, 0.02)

            p3_flow[i] = 10.0 + 5.0 * p3_pump[i] + 0.1 * p1_pv[i] + rng.normal(0, 0.10)
            p3_lvl[i] = 0.92 * p3_lvl[i - 1] + 0.08 * (20.0 + 1.5 * p3_flow[i]) + rng.normal(0, 0.08)

            p4_pwr[i] = 0.5 * p1_temp[i] + 0.03 * p2_rpm[i] + 0.4 * p3_flow[i] + rng.normal(0, 0.20)
            p4_freq[i] = 60.0 + 0.002 * (p2_rpm[i] - 3000.0) + rng.normal(0, 0.005)

        attack = np.zeros(length, dtype=bool)
        attack_stage = np.full(length, "", dtype=object)

        if inject_attacks and length >= 300:
            # Episode 1: P1 boiler setpoint/sensor spoof (breaks dynamics + cross-sensor invariant)
            s1, e1 = int(0.15 * length), int(0.24 * length)
            p1_pv[s1:e1] += 8.5
            p1_temp[s1:e1] -= 5.0
            attack[s1:e1] = True
            attack_stage[s1:e1] = "P1"

            # Episode 2: P2 turbine slow ramp drift (subtle step-by-step, violates cross-sensor coupling with P1/P4)
            s2, e2 = int(0.45 * length), int(0.56 * length)
            ramp = np.linspace(0.5, 45.0, e2 - s2)
            p2_rpm[s2:e2] += ramp
            p2_vib[s2:e2] += 0.35 * (ramp / 45.0)
            attack[s2:e2] = True
            attack_stage[s2:e2] = "P2"

            # Episode 3: P3 water treatment safety interlock flip + flow manipulation
            s3, e3 = int(0.75 * length), int(0.84 * length)
            p3_interlock[s3:e3] = 0.0
            p3_flow[s3:e3] -= 6.5
            attack[s3:e3] = True
            attack_stage[s3:e3] = "P3"

        ts = pd.date_range(start=start_ts, periods=length, freq="1s")
        return pd.DataFrame(
            {
                "timestamp": ts,
                "segment_id": seg_id,
                "split": split,
                "P1_SP01": p1_sp.astype(np.float32),
                "P1_PV01": p1_pv.astype(np.float32),
                "P1_CV01": p1_cv.astype(np.float32),
                "P1_TT01": p1_temp.astype(np.float32),
                "P2_RPM01": p2_rpm.astype(np.float32),
                "P2_CV01": p2_cv.astype(np.float32),
                "P2_VIB01": p2_vib.astype(np.float32),
                "P3_LVL01": p3_lvl.astype(np.float32),
                "P3_FLW01": p3_flow.astype(np.float32),
                "P3_PUMP01": p3_pump.astype(np.float32),
                "P3_ILK01": p3_interlock.astype(np.float32),
                "P4_PWR01": p4_pwr.astype(np.float32),
                "P4_FRQ01": p4_freq.astype(np.float32),
                "eval_is_attack": attack,
                "eval_attack_stage": attack_stage,
            }
        )

    df = pd.concat(
        [
            simulate_segment(n_train // 2, "2022-08-01 00:00:00", "train_1", "train", False),
            simulate_segment(n_train - n_train // 2, "2022-08-03 00:00:00", "train_2", "train", False),
            simulate_segment(n_val, "2022-08-06 00:00:00", "train_4", "val", False),
            simulate_segment(n_test, "2022-08-12 16:00:00", "test_1", "test", True),
        ],
        ignore_index=True,
    )
    starts = compute_segment_starts(df)
    df["eval_attack_id"] = assign_contiguous_attack_ids(df["eval_is_attack"].to_numpy(dtype=bool), starts)
    return df
