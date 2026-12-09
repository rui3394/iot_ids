"""Multi-testbed strict-causal ETL adapters (`BATADAL` water distribution + `TEP` chemical process).

Both adapters inherit `BaseOTAdapter` and emit the exact canonical schema shared with `HAI 23.05`,
enabling zero-modification generalization testing of `StagePhy-Net V3` and all baselines across
three distinct industrial physics domains (Thermal-Hydraulic Power + Water SCADA + Chemical Plant).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from zt_engine.ot.etl_hai import BaseOTAdapter, assign_contiguous_attack_ids, compute_segment_starts
from zt_engine.ot.schema import (
    OT_EVAL_COLUMNS,
    OT_META_COLUMNS,
    assert_no_ot_leakage,
    default_max_gap_sec,
    infer_batadal_stage,
    infer_tep_stage,
)

# Official BATADAL ground-truth attacks from Taormina et al. (ASCE JWRPM 2018) & www.batadal.net:
# Tuple: (attack_num, start_iso, end_iso, expected_hours, target_plc_stage)
BATADAL_DATASET04_ATTACKS: tuple[tuple[int, str, str, int, str], ...] = (
    (1, "2016-09-13 23:00:00", "2016-09-16 00:00:00", 50, "PLC5"),
    (2, "2016-09-26 11:00:00", "2016-09-27 10:00:00", 24, "PLC5"),
    (3, "2016-10-09 09:00:00", "2016-10-11 20:00:00", 60, "PLC1"),
    (4, "2016-10-29 19:00:00", "2016-11-02 16:00:00", 94, "PLC1"),
    (5, "2016-11-26 17:00:00", "2016-11-29 04:00:00", 60, "PLC4"),
    (6, "2016-12-06 07:00:00", "2016-12-10 04:00:00", 94, "PLC4"),
    (7, "2016-12-14 15:00:00", "2016-12-19 04:00:00", 110, "PLC4"),
)

BATADAL_TEST_ATTACKS: tuple[tuple[int, str, str, int, str], ...] = (
    (8, "2017-01-16 09:00:00", "2017-01-19 06:00:00", 70, "PLC3"),
    (9, "2017-01-30 08:00:00", "2017-02-02 00:00:00", 65, "PLC2"),
    (10, "2017-02-09 03:00:00", "2017-02-10 09:00:00", 31, "PLC1"),
    (11, "2017-02-12 01:00:00", "2017-02-13 07:00:00", 31, "PLC1"),
    (12, "2017-02-24 05:00:00", "2017-02-28 08:00:00", 100, "PLC2"),
    (13, "2017-03-10 14:00:00", "2017-03-13 21:00:00", 80, "PLC5"),
    (14, "2017-03-25 20:00:00", "2017-03-27 01:00:00", 30, "PLC5"),
)


def _parse_batadal_datetime(series: pd.Series) -> pd.Series:
    raw = series.astype(str).str.strip()
    parsed = pd.to_datetime(raw, format="%d/%m/%y %H", errors="coerce")
    if parsed.isna().any():
        fallback = pd.to_datetime(raw[parsed.isna()], dayfirst=True, errors="coerce")
        parsed = parsed.copy()
        parsed.loc[parsed.isna()] = fallback
    if parsed.isna().any():
        raise ValueError(f"failed to parse BATADAL DATETIME values: {raw[parsed.isna()].iloc[:3].tolist()}")
    return parsed


class BATADALAdapter(BaseOTAdapter):
    """Strict-causal ETL adapter for official BATADAL (43 C-Town SCADA sensors, hourly, 14 attacks).

    Split contract (zero label leakage, zero PA):
    - `Train`: chronological first 80% of `BATADAL_dataset03.csv` (`7,008` benign hours)
    - `Val-Benign`: chronological final 20% of `BATADAL_dataset03.csv` (`1,753` benign hours)
    - `Test`: `BATADAL_dataset04.csv` (7 verified attacks, `4,177` hrs) + `BATADAL_test_dataset.csv`
      (7 verified attacks, `2,089` hrs) = `6,266` blind test hours with exact Taormina et al. (2018)
      ground-truth intervals (never trusting partially-labeled `-999` `ATT_FLAG` entries!).
    """

    dataset_name = "batadal"
    sampling_hz = 1.0 / 3600.0

    def __init__(self, raw_dir: str | Path, *, train_fraction: float = 0.80) -> None:
        self.raw_dir = Path(raw_dir)
        self.train_fraction = float(np.clip(train_fraction, 0.5, 0.95))

    def _read_clean_csv(self, filename: str) -> tuple[pd.Series, pd.DataFrame]:
        path = self.raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"missing BATADAL CSV: {path}")
        raw = pd.read_csv(path)
        raw.columns = [str(c).strip() for c in raw.columns]
        ts = _parse_batadal_datetime(raw["DATETIME"])
        sensor_cols = [c for c in raw.columns if c not in ("DATETIME", "ATT_FLAG")]
        assert_no_ot_leakage(sensor_cols)
        # Official BATADAL_dataset03 was exported at 6 decimals while dataset04 & test_dataset
        # were exported at 2-decimal SCADA resolution (`%.2f`). Harmonize all splits to common
        # 2-decimal telemetry precision so no detector triggers on artificial CSV rounding drift.
        feats = pd.DataFrame(
            {c: pd.to_numeric(raw[c], errors="coerce").round(2).astype(np.float32) for c in sensor_cols}
        )
        return ts, feats

    @staticmethod
    def _apply_attack_table(
        ts: pd.Series,
        table: tuple[tuple[int, str, str, int, str], ...],
        source_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        mask = np.zeros(len(ts), dtype=bool)
        stages = np.full(len(ts), "", dtype=object)
        for atk_id, start_s, end_s, exp_hrs, stage in table:
            t0 = pd.Timestamp(start_s)
            t1 = pd.Timestamp(end_s)
            hit = (ts >= t0) & (ts <= t1)
            n_hit = int(hit.sum())
            if n_hit != exp_hrs:
                raise ValueError(
                    f"BATADAL {source_name} attack #{atk_id} expected {exp_hrs}h ({start_s}..{end_s}), got {n_hit}h"
                )
            mask |= hit.to_numpy(dtype=bool)
            stages[hit.to_numpy(dtype=bool)] = stage
        return mask, stages

    def load_canonical(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        ts03, f03 = self._read_clean_csv("BATADAL_dataset03.csv")
        ts04, f04 = self._read_clean_csv("BATADAL_dataset04.csv")
        ts_te, f_te = self._read_clean_csv("BATADAL_test_dataset.csv")

        cols = list(f03.columns)
        if list(f04.columns) != cols or list(f_te.columns) != cols:
            raise ValueError("BATADAL CSV feature columns do not match across dataset03/dataset04/test")

        # Strict chronological split of pure-benign dataset03 into Train (80%) and Val-Benign (20%)
        n_tr = int(round(self.train_fraction * len(ts03)))
        df_tr = pd.concat(
            [
                pd.DataFrame({"timestamp": ts03.iloc[:n_tr].reset_index(drop=True), "segment_id": "train_03", "split": "train"}),
                f03.iloc[:n_tr].reset_index(drop=True),
            ],
            axis=1,
        )
        df_tr["eval_is_attack"] = False
        df_tr["eval_attack_stage"] = ""

        df_va = pd.concat(
            [
                pd.DataFrame({"timestamp": ts03.iloc[n_tr:].reset_index(drop=True), "segment_id": "val_03", "split": "val"}),
                f03.iloc[n_tr:].reset_index(drop=True),
            ],
            axis=1,
        )
        df_va["eval_is_attack"] = False
        df_va["eval_attack_stage"] = ""

        mask04, stage04 = self._apply_attack_table(ts04, BATADAL_DATASET04_ATTACKS, "dataset04")
        df_t1 = pd.concat(
            [pd.DataFrame({"timestamp": ts04, "segment_id": "test_dataset04", "split": "test"}), f04],
            axis=1,
        )
        df_t1["eval_is_attack"] = mask04
        df_t1["eval_attack_stage"] = stage04

        mask_te, stage_te = self._apply_attack_table(ts_te, BATADAL_TEST_ATTACKS, "test_dataset")
        df_t2 = pd.concat(
            [pd.DataFrame({"timestamp": ts_te, "segment_id": "test_official", "split": "test"}), f_te],
            axis=1,
        )
        df_t2["eval_is_attack"] = mask_te
        df_t2["eval_attack_stage"] = stage_te

        df = pd.concat([df_tr, df_va, df_t1, df_t2], ignore_index=True)
        max_gap = default_max_gap_sec(self.sampling_hz)
        starts = compute_segment_starts(df, max_gap_sec=max_gap)
        df["eval_attack_id"] = assign_contiguous_attack_ids(df["eval_is_attack"].to_numpy(dtype=bool), starts)

        feature_cols = [c for c in df.columns if c not in OT_META_COLUMNS and c not in OT_EVAL_COLUMNS]
        assert_no_ot_leakage(feature_cols)
        stage_counts: dict[str, int] = {}
        for col in feature_cols:
            st = infer_batadal_stage(col)
            stage_counts[st] = stage_counts.get(st, 0) + 1

        audit = {
            "dataset_name": self.dataset_name,
            "sampling_hz": float(self.sampling_hz),
            "max_gap_sec": float(max_gap),
            "total_rows": int(len(df)),
            "n_feature_columns": int(len(feature_cols)),
            "feature_columns": feature_cols,
            "stage_channel_counts": stage_counts,
            "split_rows": {sp: int((df["split"] == sp).sum()) for sp in ("train", "val", "test")},
            "test_attack_rows": int(df.loc[df["split"] == "test", "eval_is_attack"].sum()),
            "test_attack_episodes": int(df.loc[df["split"] == "test", "eval_attack_id"].max()),
            "test_segments": {
                "test_dataset04": {"rows": int(len(df_t1)), "attack_rows": int(mask04.sum()), "attacks": 7},
                "test_official": {"rows": int(len(df_t2)), "attack_rows": int(mask_te.sum()), "attacks": 7},
            },
        }
        return df, audit


class TEPAdapter(BaseOTAdapter):
    """Strict-causal ETL adapter for Braatz's Tennessee Eastman Process (TEP, 52 chemical variables).

    Split contract (zero label leakage, 23 independent simulation runs, zero PA):
    - `Train`: `d00_te.dat` (`960` benign 3-min ticks, 48h normal operation)
    - `Val-Benign`: `d00.dat` (transposed `(52, 500) -> (500, 52)` independent 25h normal run)
    - `Test`: `d01_te.dat .. d21_te.dat` (21 official disturbance/attack runs × `960` ticks =
      `20,160` ticks; samples `0..159` benign pre-fault, samples `160..959` faulty per Downs & Vogel 1993).
    """

    dataset_name = "tep"
    sampling_hz = 1.0 / 180.0
    fault_onset_idx = 160

    def __init__(self, raw_dir: str | Path, *, fault_ids: tuple[int, ...] = tuple(range(1, 22))) -> None:
        self.raw_dir = Path(raw_dir)
        self.fault_ids = tuple(int(i) for i in fault_ids)

    @staticmethod
    def _feature_names() -> list[str]:
        return [f"XMEAS_{i:02d}" for i in range(1, 42)] + [f"XMV_{i:02d}" for i in range(1, 12)]

    @staticmethod
    def _load_tep_matrix(path: Path) -> np.ndarray:
        if not path.exists():
            raise FileNotFoundError(f"missing TEP data file: {path}")
        mat = np.loadtxt(path, dtype=np.float32)
        if mat.ndim != 2:
            raise ValueError(f"unexpected TEP matrix rank in {path.name}: {mat.shape}")
        # Official Braatz `d00.dat` is stored transposed as `(52, 500)`.
        if mat.shape[0] == 52 and mat.shape[1] != 52:
            mat = mat.T
        if mat.shape[1] != 52:
            raise ValueError(f"expected 52 TEP columns in {path.name}, got {mat.shape}")
        return mat

    def load_canonical(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        cols = self._feature_names()
        assert_no_ot_leakage(cols)

        base_day = pd.Timestamp("2020-01-01 00:00:00")
        parts: list[pd.DataFrame] = []

        def make_seg(mat: np.ndarray, seg_id: str, split: str, day_offset: int, fault_from: int | None) -> pd.DataFrame:
            n = len(mat)
            ts = pd.date_range(start=base_day + pd.Timedelta(days=day_offset), periods=n, freq="3min")
            df_s = pd.DataFrame({"timestamp": ts, "segment_id": seg_id, "split": split})
            for j, col in enumerate(cols):
                df_s[col] = mat[:, j]
            atk = np.zeros(n, dtype=bool)
            if fault_from is not None and fault_from < n:
                atk[fault_from:] = True
            df_s["eval_is_attack"] = atk
            df_s["eval_attack_stage"] = ""
            return df_s

        # Independent benign Train (`d00_te.dat`, 960 rows) and Val-Benign (`d00.dat`, 500 rows)
        tr_mat = self._load_tep_matrix(self.raw_dir / "d00_te.dat")
        va_mat = self._load_tep_matrix(self.raw_dir / "d00.dat")
        parts.append(make_seg(tr_mat, "train_d00_te", "train", day_offset=0, fault_from=None))
        parts.append(make_seg(va_mat, "val_d00", "val", day_offset=5, fault_from=None))

        for k, fid in enumerate(self.fault_ids):
            te_mat = self._load_tep_matrix(self.raw_dir / f"d{fid:02d}_te.dat")
            parts.append(make_seg(te_mat, f"test_f{fid:02d}", "test", day_offset=10 + 3 * k, fault_from=self.fault_onset_idx))

        df = pd.concat(parts, ignore_index=True)
        max_gap = default_max_gap_sec(self.sampling_hz)
        starts = compute_segment_starts(df, max_gap_sec=max_gap)
        df["eval_attack_id"] = assign_contiguous_attack_ids(df["eval_is_attack"].to_numpy(dtype=bool), starts)

        stage_counts: dict[str, int] = {}
        for col in cols:
            st = infer_tep_stage(col)
            stage_counts[st] = stage_counts.get(st, 0) + 1

        audit = {
            "dataset_name": self.dataset_name,
            "sampling_hz": float(self.sampling_hz),
            "max_gap_sec": float(max_gap),
            "total_rows": int(len(df)),
            "n_feature_columns": int(len(cols)),
            "feature_columns": cols,
            "stage_channel_counts": stage_counts,
            "split_rows": {sp: int((df["split"] == sp).sum()) for sp in ("train", "val", "test")},
            "test_attack_rows": int(df.loc[df["split"] == "test", "eval_is_attack"].sum()),
            "test_attack_episodes": int(df.loc[df["split"] == "test", "eval_attack_id"].max()),
            "n_fault_runs": len(self.fault_ids),
            "fault_onset_idx": self.fault_onset_idx,
        }
        return df, audit


def build_batadal_parquet(raw_dir: str | Path, out_parquet: str | Path, audit_json: str | Path) -> dict[str, Any]:
    df, audit = BATADALAdapter(raw_dir).load_canonical()
    out_p = Path(out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_p, index=False)
    audit_p = Path(audit_json)
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


def build_tep_parquet(raw_dir: str | Path, out_parquet: str | Path, audit_json: str | Path) -> dict[str, Any]:
    df, audit = TEPAdapter(raw_dir).load_canonical()
    out_p = Path(out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_p, index=False)
    audit_p = Path(audit_json)
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit
