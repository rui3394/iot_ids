"""Strict-causal ETL adapter for GSBP-CP (Zenodo 23198408: real-hardware PV Modbus/TCP + MQTT).

Inherits `BaseOTAdapter` and activates the `BUS` (`bus_*`) industrial bus protocol domain
alongside physical PV (`PV_DC`, `INV_AC`) and independent power meter (`METER`) telemetry.
"""

from __future__ import annotations

import bisect
import csv
import json
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from zt_engine.ot.etl_hai import BaseOTAdapter, assign_contiguous_attack_ids, compute_segment_starts
from zt_engine.ot.schema import (
    OT_EVAL_COLUMNS,
    OT_META_COLUMNS,
    assert_no_ot_leakage,
    infer_gsbp_cp_stage,
)

# Attack-labelled coordinated multi-stage campaign windows from GSBP-CP `code/audit_unlogged_activity.py`
_GSBP_COORDINATED_CAMPAIGNS: tuple[tuple[str, str, str], ...] = (
    ("C1", "2026-06-18T09:32:21Z", "2026-06-18T10:09:50Z"),
    ("C2", "2026-06-18T10:24:19Z", "2026-06-18T10:49:45Z"),
    ("C3", "2026-06-18T11:01:34Z", "2026-06-18T11:27:01Z"),
)
_ATTACK_HOST_MAC = bytes.fromhex("dca632f278c0")
_ATTACK_HOST_IP = bytes([10, 10, 10, 101])
_ZERO_IP = bytes([0, 0, 0, 0])

# Physical & independent-meter columns (24) + Modbus/SCADA-LAN bus telemetry columns (42 -> `bus_*`)
GSBP_PHYSICAL_COLUMNS: tuple[str, ...] = (
    "pv1_voltage",
    "pv1_current",
    "pv1_power_calc",
    "pv2_voltage",
    "pv2_current",
    "pv2_power_calc",
    "input_power",
    "resid_dc",
    "phase_a_voltage",
    "phase_b_voltage",
    "phase_a_current",
    "active_power",
    "reactive_power",
    "power_factor",
    "grid_frequency",
    "efficiency",
    "internal_temp",
    "device_status",
    "resid_ac_eff",
    "ap_roll_std_30s",
    "ap_roll_mean_10s",
    "shelly_total_power_w",
    "shelly_staleness_s",
    "resid_meter",
)

GSBP_BUS_SOURCE_COLUMNS: tuple[str, ...] = (
    "pv1_voltage_response_ms",
    "pv1_current_response_ms",
    "pv2_voltage_response_ms",
    "pv2_current_response_ms",
    "input_power_response_ms",
    "phase_a_voltage_response_ms",
    "phase_b_voltage_response_ms",
    "phase_c_voltage_response_ms",
    "phase_a_current_response_ms",
    "phase_b_current_response_ms",
    "phase_c_current_response_ms",
    "active_power_response_ms",
    "reactive_power_response_ms",
    "power_factor_response_ms",
    "grid_frequency_response_ms",
    "efficiency_response_ms",
    "internal_temp_response_ms",
    "insulation_res_response_ms",
    "device_status_response_ms",
    "fault_code_response_ms",
    "total_yield_response_ms",
    "daily_yield_response_ms",
    "model_id_response_ms",
    "poll_cycle_time_ms",
    "avg_response_time_ms",
    "cycle_roll_mean_10s",
    "resp_roll_mean_10s",
    "error_count",
    "error_rate",
    "pkt_count",
    "byte_count",
    "n_src",
    "n_dst",
    "modbus_count",
    "modbus_write_count",
    "modbus_read_count",
    "arp_count",
    "arp_reply_count",
    "modbus_dup30",
    "arp_reply_roll60",
    "dup_roll30",
    "pkt_roll10",
)

GSBP_ATTACK_STAGE_MAP: dict[str, str] = {
    "recon": "BUS",
    "DoS": "BUS",
    "replay": "BUS",
    "arp_spoof": "BUS",
    "mqtt_injection": "METER",
    "FDI_physics": "INV_AC",
    "FDI_ramp": "INV_AC",
    "FDI_response_tamper": "",
}


def _parse_iso_utc(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def audit_gsbp_unlogged_intervals(
    pcap_path: Path,
    attack_log_path: Path,
    *,
    gap_sec: float = 120.0,
) -> list[tuple[str, datetime, datetime]]:
    """Derive unlogged attack-host intervals from `S0_normal/capture.pcapng` + `C1..C3` campaigns.

    Pure-Python pcapng block reader reproducing GSBP-CP `code/audit_unlogged_activity.py`
    without requiring external `tshark`.
    """
    if not pcap_path.exists():
        raise FileNotFoundError(f"missing GSBP-CP normal capture: {pcap_path}")
    if not attack_log_path.exists():
        raise FileNotFoundError(f"missing GSBP-CP attack_log.csv: {attack_log_path}")

    starts_map: dict[tuple[str, str], float] = {}
    logged_wins: list[tuple[float, float]] = []
    with open(attack_log_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["scenario"], row["note"])
            ts = _parse_iso_utc(row["ts_utc"]).timestamp()
            if row["event"] == "start":
                starts_map[key] = ts
            else:
                logged_wins.append((starts_map.pop(key), ts))
    logged_wins.sort()

    if_tsresol: list[float] = []
    events: list[tuple[float, float]] = []
    with open(pcap_path, "rb") as f:
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            btype, blen = struct.unpack("<II", hdr)
            body = f.read(blen - 8)
            if len(body) < blen - 8:
                break
            if btype == 0x00000001:  # Interface Description Block
                resol = 1e-6
                pos = 8
                end_opts = len(body) - 4
                while pos + 4 <= end_opts:
                    ocode, olen = struct.unpack("<HH", body[pos : pos + 4])
                    pos += 4
                    if ocode == 0:
                        break
                    val = body[pos : pos + olen]
                    if ocode == 9 and olen >= 1:
                        v = val[0]
                        resol = (2.0 ** (-(v & 0x7F))) if (v & 0x80) else (10.0 ** (-v))
                    pos += (olen + 3) & ~3
                if_tsresol.append(resol)
            elif btype == 0x00000006:  # Enhanced Packet Block
                iface_id, ts_hi, ts_lo, cap_len, _ = struct.unpack("<IIIII", body[:20])
                resol = if_tsresol[iface_id] if iface_id < len(if_tsresol) else 1e-6
                t = ((ts_hi << 32) | ts_lo) * resol
                pkt = body[20 : 20 + cap_len]
                if len(pkt) < 14:
                    continue
                eth_src = pkt[6:12]
                eth_type = struct.unpack("!H", pkt[12:14])[0]
                ip_src = None
                is_arp = False
                arp_spa = None
                if eth_type == 0x0800 and len(pkt) >= 34:
                    ip_src = pkt[26:30]
                elif eth_type == 0x0806 and len(pkt) >= 42:
                    is_arp = True
                    arp_spa = pkt[28:32]
                if eth_src == _ATTACK_HOST_MAC or ip_src == _ATTACK_HOST_IP:
                    if any(a <= t <= b + 1.0 for a, b in logged_wins):
                        continue
                    if is_arp and arp_spa in (_ATTACK_HOST_IP, _ZERO_IP):
                        continue
                    events.append((t, t))

    for _, a_s, b_s in _GSBP_COORDINATED_CAMPAIGNS:
        events.append((_parse_iso_utc(a_s).timestamp(), _parse_iso_utc(b_s).timestamp()))
    events.sort()

    merged: list[list[float]] = []
    for a, b in events:
        if merged and a - merged[-1][1] <= gap_sec:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])

    return [
        (
            f"U{idx:02d}",
            datetime.fromtimestamp(a, tz=timezone.utc),
            datetime.fromtimestamp(b, tz=timezone.utc),
        )
        for idx, (a, b) in enumerate(merged, 1)
    ]


class GSBPCPAdapter(BaseOTAdapter):
    """Strict-causal unsupervised ETL adapter for GSBP-CP (66 physical + Modbus/LAN `bus_*` features).

    Split & anti-leakage contract (zero PA, zero attack labels in Train/Val):
    - Applies the official GSBP-CP `--clean` audit rules (excluding `unlogged_activity`, `post_attack`
      120 s rolling tails, and `buffer` 120 s train/test guard bands) via pure-Python pcapng audit.
    - `Train`: pure-benign clean normal records before `2026-06-17T17:45:00Z` (`99,502` ticks across
      two diurnal day-night cycles; zero attack repetitions `run1`/`run2` ever enter training!).
    - `Val-Benign`: independent held-out pure-benign diurnal cycle `2026-06-17T17:45:00Z` ->
      `2026-06-18T16:38:14Z` excluding the `C1..C3` campaign window (`66,100` clean ticks).
    - `Test`: official `--clean` time-matched test set (`26,958` normal flanking control-band ticks +
      `3,841` attack ticks across all 8 `run3` attack episodes covering all 6 MITRE ATT&CK families
      and 3 FDI variants) PLUS an immediate clean pre-attack baseline prefix (`<= 240 s`, `~205` ticks)
      before each `run3` onset so every causal sliding-window/AR/RNN model warms up cleanly in real time.
    """

    dataset_name = "gsbp_cp"
    sampling_hz = 1.0 / 1.13
    max_gap_sec = 6.0

    def __init__(
        self,
        raw_dir: str | Path,
        *,
        val_cutoff_utc: str = "2026-06-17T17:45:00Z",
        pre_attack_context_sec: float = 240.0,
        buffer_sec: float = 120.0,
        match_window_min: int = 60,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.val_cutoff_utc = str(val_cutoff_utc)
        self.pre_attack_context_sec = float(pre_attack_context_sec)
        self.buffer_sec = float(buffer_sec)
        self.match_window_min = int(match_window_min)

    def _resolve_root(self) -> Path:
        if (self.raw_dir / "model_ready" / "gsbp_model_ready.csv").exists():
            return self.raw_dir
        if (self.raw_dir / "GSBP-CP" / "model_ready" / "gsbp_model_ready.csv").exists():
            return self.raw_dir / "GSBP-CP"
        raise FileNotFoundError(f"missing GSBP-CP model_ready/gsbp_model_ready.csv under {self.raw_dir}")

    @staticmethod
    def _assign_segment_ids(df_split: pd.DataFrame, prefix: str, max_gap_sec: float) -> pd.Series:
        starts = compute_segment_starts(df_split.assign(segment_id="__tmp__"), max_gap_sec=max_gap_sec)
        seg_edges = np.append(np.flatnonzero(starts), len(df_split))
        labels = np.empty(len(df_split), dtype=object)
        benign_idx = 0
        for s_i in range(len(seg_edges) - 1):
            lo = int(seg_edges[s_i])
            hi = int(seg_edges[s_i + 1])
            if prefix == "test" and "attack_scenario" in df_split.columns:
                scens = [str(s) for s in df_split["attack_scenario"].iloc[lo:hi].unique() if str(s) != "normal"]
                if scens:
                    seg_name = f"test_{'_'.join(scens)}"
                else:
                    benign_idx += 1
                    seg_name = f"test_benign_{benign_idx:02d}"
            else:
                benign_idx += 1
                seg_name = f"{prefix}_seg_{benign_idx:02d}"
            labels[lo:hi] = seg_name
        return pd.Series(labels, index=df_split.index, dtype=object)

    def load_canonical(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        root = self._resolve_root()
        csv_path = root / "model_ready" / "gsbp_model_ready.csv"
        pcap_path = root / "dataset_folders" / "S0_normal" / "capture.pcapng"
        log_path = root / "attack_log.csv"

        raw = pd.read_csv(csv_path, low_memory=False)
        ts_list = [_parse_iso_utc(s) for s in raw["timestamp_utc"].astype(str)]
        order = sorted(range(len(raw)), key=lambda i: (ts_list[i], i))
        raw = raw.iloc[order].reset_index(drop=True)
        ts_sorted = [ts_list[i] for i in order]

        unlogged_intervals = audit_gsbp_unlogged_intervals(pcap_path, log_path, gap_sec=self.buffer_sec)

        buf = timedelta(seconds=self.buffer_sec)
        pad = timedelta(minutes=self.match_window_min)

        targets = raw["target"].astype(str).tolist()
        scens = raw["attack_scenario"].astype(str).tolist()
        runs = raw["run_id"].fillna("").astype(str).tolist()

        blocks: dict[str, tuple[datetime, datetime]] = {}
        run_end: dict[tuple[str, str], datetime] = {}
        for ts, tgt, sc, rn in zip(ts_sorted, targets, scens, runs):
            if tgt == "normal":
                continue
            if tgt not in blocks:
                blocks[tgt] = (ts, ts)
            else:
                lo, hi = blocks[tgt]
                blocks[tgt] = (min(lo, ts), max(hi, ts))
            key = (sc, rn)
            run_end[key] = ts if key not in run_end else max(run_end[key], ts)

        bands = sorted([(lo - pad, lo) for lo, hi in blocks.values()] + [(hi, hi + pad) for lo, hi in blocks.values()])
        merged_bands: list[tuple[datetime, datetime]] = []
        for lo, hi in bands:
            if merged_bands and lo <= merged_bands[-1][1]:
                merged_bands[-1] = (merged_bands[-1][0], max(merged_bands[-1][1], hi))
            else:
                merged_bands.append((lo, hi))
        inner_spans = sorted(blocks.values())
        inner_starts = [s[0] for s in inner_spans]
        band_starts = [s[0] for s in merged_bands]

        def in_spans(t: datetime, spans: list[tuple[datetime, datetime]], starts: list[datetime]) -> bool:
            k = bisect.bisect_right(starts, t) - 1
            return k >= 0 and t <= spans[k][1]

        excl = sorted(
            [(a - timedelta(seconds=1), b + buf, "unlogged_activity") for _, a, b in unlogged_intervals]
            + [(e, e + buf, "post_attack") for e in run_end.values()]
        )

        def exclusion_reason(t: datetime) -> str:
            for a, b, why in excl:
                if a <= t <= b and not (why == "post_attack" and t == a):
                    return why
            return ""

        clean_split: list[str] = []
        drop_reason: list[str] = []
        for ts, tgt, rn in zip(ts_sorted, targets, runs):
            if tgt == "normal":
                why = exclusion_reason(ts)
                if why:
                    clean_split.append("dropped")
                    drop_reason.append(why)
                elif in_spans(ts, inner_spans, inner_starts):
                    clean_split.append("dropped")
                    drop_reason.append("interrun_gap")
                elif in_spans(ts, merged_bands, band_starts):
                    clean_split.append("test")
                    drop_reason.append("")
                else:
                    clean_split.append("train")
                    drop_reason.append("")
            else:
                clean_split.append("test" if rn.endswith("run3") else "train")
                drop_reason.append("")

        tr_ts = sorted(t for t, sp in zip(ts_sorted, clean_split) if sp == "train")
        te_ts = sorted(t for t, sp in zip(ts_sorted, clean_split) if sp == "test")

        def near(t: datetime, other: list[datetime]) -> bool:
            k = bisect.bisect_left(other, t)
            return any(0 <= j < len(other) and abs(other[j] - t) <= buf for j in (k - 1, k))

        for i in range(len(clean_split)):
            t = ts_sorted[i]
            if (clean_split[i] == "train" and near(t, te_ts)) or (clean_split[i] == "test" and near(t, tr_ts)):
                clean_split[i] = "dropped"
                drop_reason[i] = "buffer"

        # Add clean contiguous pre-run3 normal warmup context (<= 240 s immediately before each run3 onset)
        pre_ctx_indices: set[int] = set()
        r3_mask = [sp == "test" and tgt != "normal" for sp, tgt in zip(clean_split, targets)]
        i = 0
        n_rows = len(raw)
        while i < n_rows:
            if not r3_mask[i]:
                i += 1
                continue
            sc_cur = scens[i]
            t_onset = ts_sorted[i]
            t_min = t_onset - timedelta(seconds=self.pre_attack_context_sec)
            j = i - 1
            while j >= 0 and ts_sorted[j] >= t_min:
                if targets[j] != "normal" or drop_reason[j] in ("unlogged_activity", "post_attack"):
                    break
                if clean_split[j] == "train":
                    break
                pre_ctx_indices.add(j)
                j -= 1
            while i < n_rows and r3_mask[i] and scens[i] == sc_cur:
                i += 1

        val_cut = _parse_iso_utc(self.val_cutoff_utc)
        c13_lo = _parse_iso_utc("2026-06-18T09:28:55Z")
        c13_hi = _parse_iso_utc("2026-06-18T11:29:01Z")

        # Build strictly pure-benign Train & Val-Benign + time-matched Test
        final_split = np.full(n_rows, "dropped", dtype=object)
        for idx in range(n_rows):
            t = ts_sorted[idx]
            sp = clean_split[idx]
            if sp == "test" or idx in pre_ctx_indices:
                final_split[idx] = "test"
            elif sp == "train" and targets[idx] == "normal":
                if t < val_cut:
                    final_split[idx] = "train"
                elif not (c13_lo <= t < c13_hi):
                    final_split[idx] = "val"

        # Rename 42 protocol/packet features to `bus_<col>` to activate BUS domain (`kind="bus"`, `stage="BUS"`)
        bus_rename = {c: f"bus_{c}" for c in GSBP_BUS_SOURCE_COLUMNS}
        feature_cols = list(GSBP_PHYSICAL_COLUMNS) + [bus_rename[c] for c in GSBP_BUS_SOURCE_COLUMNS]
        assert_no_ot_leakage(feature_cols)

        ts_naive = pd.Series([t.astimezone(timezone.utc).replace(tzinfo=None) for t in ts_sorted])
        kept_mask = final_split != "dropped"
        df_kept = raw.loc[kept_mask].copy().reset_index(drop=True)
        ts_kept = ts_naive.loc[kept_mask].reset_index(drop=True)
        sp_kept = pd.Series(final_split[kept_mask], dtype=object)

        out = pd.DataFrame({"timestamp": ts_kept, "segment_id": "", "split": sp_kept})
        for col in GSBP_PHYSICAL_COLUMNS:
            out[col] = pd.to_numeric(df_kept[col], errors="coerce").astype(np.float32)
        for src_col, dst_col in bus_rename.items():
            out[dst_col] = pd.to_numeric(df_kept[src_col], errors="coerce").astype(np.float32)

        out["eval_is_attack"] = (df_kept["target"].astype(str) != "normal").to_numpy(dtype=bool)
        atk_scen_kept = df_kept["attack_scenario"].astype(str).to_numpy()
        out["eval_attack_stage"] = [
            GSBP_ATTACK_STAGE_MAP.get(sc, "") if is_atk else ""
            for is_atk, sc in zip(out["eval_is_attack"].to_numpy(dtype=bool), atk_scen_kept)
        ]

        # Reorder cleanly as Train -> Val -> Test chronologically within each split
        parts: list[pd.DataFrame] = []
        for sp_name in ("train", "val", "test"):
            m = out["split"] == sp_name
            sub = out.loc[m].copy().reset_index(drop=True)
            sub_ext = sub.assign(attack_scenario=atk_scen_kept[m.to_numpy()])
            sub["segment_id"] = self._assign_segment_ids(sub_ext, sp_name, self.max_gap_sec)
            parts.append(sub)
        df = pd.concat(parts, ignore_index=True)

        starts = compute_segment_starts(df, max_gap_sec=self.max_gap_sec)
        df["eval_attack_id"] = assign_contiguous_attack_ids(df["eval_is_attack"].to_numpy(dtype=bool), starts)

        out_feature_cols = [c for c in df.columns if c not in OT_META_COLUMNS and c not in OT_EVAL_COLUMNS]
        assert_no_ot_leakage(out_feature_cols)

        stage_counts: dict[str, int] = {}
        for col in out_feature_cols:
            st = infer_gsbp_cp_stage(col)
            stage_counts[st] = stage_counts.get(st, 0) + 1

        test_df = df[df["split"] == "test"].reset_index(drop=True)
        test_starts = compute_segment_starts(test_df, max_gap_sec=self.max_gap_sec)

        audit = {
            "dataset_name": self.dataset_name,
            "sampling_hz": float(self.sampling_hz),
            "max_gap_sec": float(self.max_gap_sec),
            "total_rows": int(len(df)),
            "n_feature_columns": int(len(out_feature_cols)),
            "feature_columns": out_feature_cols,
            "stage_channel_counts": stage_counts,
            "n_bus_columns": len(GSBP_BUS_SOURCE_COLUMNS),
            "unlogged_intervals_excluded": len(unlogged_intervals),
            "pre_attack_context_rows_added": len(pre_ctx_indices),
            "split_rows": {sp: int((df["split"] == sp).sum()) for sp in ("train", "val", "test")},
            "train_attack_rows": int(df.loc[df["split"] == "train", "eval_is_attack"].sum()),
            "val_attack_rows": int(df.loc[df["split"] == "val", "eval_is_attack"].sum()),
            "test_attack_rows": int(test_df["eval_is_attack"].sum()),
            "test_attack_episodes": int(test_df["eval_attack_id"].max()),
            "test_segments_total": int(test_starts.sum()),
            "attack_scenarios_in_test": sorted(
                {str(seg).removeprefix("test_") for seg in test_df["segment_id"].unique() if not str(seg).startswith("test_benign")}
            ),
        }
        return df, audit


def build_gsbp_cp_parquet(raw_dir: str | Path, out_parquet: str | Path, audit_json: str | Path) -> dict[str, Any]:
    df, audit = GSBPCPAdapter(raw_dir).load_canonical()
    out_p = Path(out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_p, index=False)
    audit_p = Path(audit_json)
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    audit_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit
