"""Canonical Purdue L0-L2 telemetry schema, stage mapping, and anti-leakage guardrails."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

# Four physical processes of the HAI 23.05 HIL testbed + reserved BUS/OTHER buckets for ICS-Flow/SWaT.
OT_STAGE_NAMES: tuple[str, ...] = ("P1", "P2", "P3", "P4")
OT_STAGE_DESCRIPTIONS: dict[str, str] = {
    "P1": "Boiler Process (Emerson Ovation DCS)",
    "P2": "Turbine Process (GE Mark VIe DCS)",
    "P3": "Water Treatment Process (Siemens S7-300 PLC)",
    "P4": "HIL Simulation & Power Coupling (dSPACE / S7-1500)",
    "PV_DC": "Solar PV Array DC Strings & Input Stage",
    "INV_AC": "Grid-Tied Photovoltaic Inverter AC Output & Thermal Stage",
    "METER": "Independent AC Three-Phase Power Meter (Shelly 3EM via MQTT)",
    "BUS": "Industrial Bus Protocol Telemetry (Modbus/TCP / S7comm / SCADA-LAN)",
    "OTHER": "Auxiliary / Unmapped OT Process",
}

OT_META_COLUMNS: tuple[str, ...] = ("timestamp", "segment_id", "split")
OT_EVAL_COLUMNS: tuple[str, ...] = ("eval_is_attack", "eval_attack_id", "eval_attack_stage")

# Columns or substrings that must NEVER enter any L0-L2 physical model feature tensor.
OT_FORBIDDEN_FEATURE_TOKENS: tuple[str, ...] = (
    "eval_",
    "attack",
    "label",
    "anomaly",
    "ground_truth",
    "is_malicious",
    "target",
)
OT_FORBIDDEN_EXACT_COLUMNS: frozenset[str] = frozenset(
    {"timestamp", "time", "datetime", "segment_id", "split", "index", "unnamed: 0"}
)


def default_max_gap_sec(sampling_hz: float) -> float:
    """Return contiguous-segment gap tolerance (`2x` nominal sampling period, floor `2.0 s`)."""
    hz = max(float(sampling_hz), 1e-9)
    return float(max(2.0, 2.0 / hz))


# Official C-Town PLC hydraulic zones for BATADAL (Taormina et al., ASCE JWRPM 2018)
_BATADAL_STAGE_MAP: dict[str, str] = {
    # PLC1: Main Pumping Station S1 & Tank T1
    "L_T1": "PLC1", "F_PU1": "PLC1", "S_PU1": "PLC1", "F_PU2": "PLC1", "S_PU2": "PLC1",
    "F_PU3": "PLC1", "S_PU3": "PLC1", "P_J280": "PLC1", "P_J269": "PLC1",
    # PLC2: Tank T2 & Valve V2
    "L_T2": "PLC2", "F_V2": "PLC2", "S_V2": "PLC2", "P_J14": "PLC2", "P_J422": "PLC2",
    # PLC3: Pumping Station S2 & Tank T3
    "L_T3": "PLC3", "F_PU4": "PLC3", "S_PU4": "PLC3", "F_PU5": "PLC3", "S_PU5": "PLC3",
    "P_J300": "PLC3", "P_J256": "PLC3",
    # PLC4: Pumping Station S3 & Tank T4
    "L_T4": "PLC4", "F_PU6": "PLC4", "S_PU6": "PLC4", "F_PU7": "PLC4", "S_PU7": "PLC4",
    "P_J289": "PLC4", "P_J415": "PLC4",
    # PLC5: Pumping Stations S4/S5 & Tanks T5/T6/T7
    "L_T5": "PLC5", "L_T6": "PLC5", "L_T7": "PLC5",
    "F_PU8": "PLC5", "S_PU8": "PLC5", "F_PU9": "PLC5", "S_PU9": "PLC5",
    "F_PU10": "PLC5", "S_PU10": "PLC5", "F_PU11": "PLC5", "S_PU11": "PLC5",
    "P_J302": "PLC5", "P_J306": "PLC5", "P_J307": "PLC5", "P_J317": "PLC5",
}


def infer_batadal_stage(column: str) -> str:
    """Map a BATADAL C-Town SCADA tag to its hydraulic PLC district (`PLC1..PLC5`)."""
    upper = column.strip().upper()
    if upper.startswith("BUS_"):
        return "BUS"
    return _BATADAL_STAGE_MAP.get(upper, "OTHER")


def infer_tep_stage(column: str) -> str:
    """Map a Downs & Vogel (1993) TEP process variable (`XMEAS_01..41`, `XMV_01..11`) to its chemical unit."""
    upper = column.strip().upper()
    if upper.startswith("BUS_"):
        return "BUS"
    if upper.startswith("XMEAS_"):
        try:
            idx = int(upper.split("_", 1)[1])
        except ValueError:
            return "OTHER"
        if 1 <= idx <= 9 or 23 <= idx <= 28:
            return "U1_REACTOR"
        if 10 <= idx <= 14 or 29 <= idx <= 36:
            return "U2_SEPARATOR"
        if 15 <= idx <= 19 or 37 <= idx <= 41:
            return "U3_STRIPPER"
        if 20 <= idx <= 22:
            return "U4_COMPRESSOR"
    if upper.startswith("XMV_"):
        try:
            idx = int(upper.split("_", 1)[1])
        except ValueError:
            return "OTHER"
        if idx in (1, 2, 3, 4, 10):
            return "U1_REACTOR"
        if idx in (5, 6, 7, 11):
            return "U2_SEPARATOR"
        if idx in (8, 9):
            return "U3_STRIPPER"
    return "OTHER"


def infer_hai_stage(column: str) -> str:
    """Map an HAI SCADA tag or reserved bus feature to its physical process stage."""
    upper = column.strip().upper()
    if upper.startswith("BUS_"):
        return "BUS"
    for stage in OT_STAGE_NAMES:
        if upper.startswith(f"{stage}_"):
            return stage
    # HAI 23.05 includes 7 Emerson Ovation boiler DCS logic tags (`x1001_*`, `x1002_*`, `x1003_*`).
    if upper.startswith("X100"):
        return "P1"
    return "OTHER"


_GSBP_STAGE_MAP: dict[str, str] = {
    # Solar DC array & input stage
    "PV1_VOLTAGE": "PV_DC",
    "PV1_CURRENT": "PV_DC",
    "PV1_POWER_CALC": "PV_DC",
    "PV2_VOLTAGE": "PV_DC",
    "PV2_CURRENT": "PV_DC",
    "PV2_POWER_CALC": "PV_DC",
    "INPUT_POWER": "PV_DC",
    "RESID_DC": "PV_DC",
    # Grid-tied Huawei SUN2000L-5KTL inverter AC output & thermal stage
    "PHASE_A_VOLTAGE": "INV_AC",
    "PHASE_B_VOLTAGE": "INV_AC",
    "PHASE_A_CURRENT": "INV_AC",
    "ACTIVE_POWER": "INV_AC",
    "REACTIVE_POWER": "INV_AC",
    "POWER_FACTOR": "INV_AC",
    "GRID_FREQUENCY": "INV_AC",
    "EFFICIENCY": "INV_AC",
    "INTERNAL_TEMP": "INV_AC",
    "DEVICE_STATUS": "INV_AC",
    "RESID_AC_EFF": "INV_AC",
    "AP_ROLL_STD_30S": "INV_AC",
    "AP_ROLL_MEAN_10S": "INV_AC",
    # Independent Shelly 3EM AC power meter cross-check stage
    "SHELLY_TOTAL_POWER_W": "METER",
    "SHELLY_STALENESS_S": "METER",
    "RESID_METER": "METER",
}


def infer_gsbp_cp_stage(column: str) -> str:
    """Map a GSBP-CP PV microgrid / Modbus+MQTT tag to `PV_DC`, `INV_AC`, `METER`, or `BUS`."""
    upper = column.strip().upper()
    if upper.startswith("BUS_"):
        return "BUS"
    if upper.startswith("SHELLY_"):
        return "METER"
    return _GSBP_STAGE_MAP.get(upper, "OTHER")


def infer_ot_stage(column: str, dataset_name: str = "hai_23.05") -> str:
    """Dataset-aware physical stage resolver supporting HAI, BATADAL, TEP, GSBP-CP, and Modbus BUS tags."""
    ds = str(dataset_name).strip().lower()
    if "batadal" in ds:
        return infer_batadal_stage(column)
    if "tep" in ds:
        return infer_tep_stage(column)
    if "gsbp" in ds:
        return infer_gsbp_cp_stage(column)
    return infer_hai_stage(column)


def find_ot_leaking_columns(columns: Iterable[str]) -> list[str]:
    """Return any column names that violate the L0-L2 anti-leakage whitelist."""
    violations: list[str] = []
    for col in columns:
        low = str(col).strip().lower()
        if low in OT_FORBIDDEN_EXACT_COLUMNS:
            violations.append(str(col))
        elif any(tok in low for tok in OT_FORBIDDEN_FEATURE_TOKENS):
            violations.append(str(col))
    return violations


def assert_no_ot_leakage(columns: Iterable[str]) -> None:
    """Raise `ValueError` if any metadata or ground-truth column enters L0-L2 model inputs."""
    violations = find_ot_leaking_columns(columns)
    if violations:
        raise ValueError(f"leaking / metadata columns are forbidden in OT model features: {violations}")


@dataclass(frozen=True)
class OTChannelMeta:
    """Train-only fitted statistics and physical channel classification."""

    name: str
    stage: str
    kind: str  # "continuous" | "discrete" | "constant" | "bus"
    train_median: float
    train_scale: float
    train_mean: float
    train_std: float
    train_min: float
    train_max: float
    train_q001: float
    train_q999: float
    unique_values: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["unique_values"] = list(self.unique_values)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OTChannelMeta:
        return cls(
            name=str(data["name"]),
            stage=str(data["stage"]),
            kind=str(data["kind"]),
            train_median=float(data["train_median"]),
            train_scale=float(data["train_scale"]),
            train_mean=float(data["train_mean"]),
            train_std=float(data["train_std"]),
            train_min=float(data["train_min"]),
            train_max=float(data["train_max"]),
            train_q001=float(data["train_q001"]),
            train_q999=float(data["train_q999"]),
            unique_values=tuple(float(v) for v in data.get("unique_values", ())),
        )


@dataclass
class OTTelemetrySpec:
    """Immutable train-fitted L0-L2 channel catalog shared by models, baselines, and online scorer."""

    dataset_name: str
    sampling_hz: float
    channels: list[OTChannelMeta]
    stages: tuple[str, ...] = field(default_factory=tuple)
    max_gap_sec: float | None = None

    def __post_init__(self) -> None:
        assert_no_ot_leakage([c.name for c in self.channels])
        if not self.stages:
            seen: list[str] = []
            for st in OT_STAGE_NAMES:
                if any(c.stage == st for c in self.channels):
                    seen.append(st)
            for c in self.channels:
                if c.stage not in seen:
                    seen.append(c.stage)
            self.stages = tuple(seen)

    @property
    def resolved_max_gap_sec(self) -> float:
        if self.max_gap_sec is not None:
            return float(self.max_gap_sec)
        return default_max_gap_sec(self.sampling_hz)

    @property
    def feature_columns(self) -> list[str]:
        return [c.name for c in self.channels]

    @property
    def continuous_indices(self) -> list[int]:
        return [i for i, c in enumerate(self.channels) if c.kind in ("continuous", "bus")]

    @property
    def discrete_indices(self) -> list[int]:
        return [i for i, c in enumerate(self.channels) if c.kind == "discrete"]

    @property
    def constant_indices(self) -> list[int]:
        return [i for i, c in enumerate(self.channels) if c.kind == "constant"]

    @property
    def stage_to_all_indices(self) -> dict[str, list[int]]:
        return {st: [i for i, c in enumerate(self.channels) if c.stage == st] for st in self.stages}

    @property
    def stage_to_continuous_positions(self) -> dict[str, list[int]]:
        """Map each stage to positions inside the `continuous_indices` sub-vector."""
        cont = self.continuous_indices
        return {
            st: [pos for pos, idx in enumerate(cont) if self.channels[idx].stage == st]
            for st in self.stages
        }

    def transform_continuous(self, values: np.ndarray, *, clip: float = 10.0) -> np.ndarray:
        """Robustly standardize continuous/bus channels using train-only `(median, scale)`."""
        arr = np.asarray(values, dtype=np.float32)
        cont_idx = self.continuous_indices
        if not cont_idx:
            return np.zeros((arr.shape[0], 0), dtype=np.float32)
        sub = arr[:, cont_idx]
        med = np.array([self.channels[i].train_median for i in cont_idx], dtype=np.float32)
        scale = np.array([self.channels[i].train_scale for i in cont_idx], dtype=np.float32)
        norm = (sub - med[None, :]) / scale[None, :]
        norm = np.nan_to_num(norm, nan=0.0, posinf=clip, neginf=-clip)
        if clip > 0:
            np.clip(norm, -clip, clip, out=norm)
        return norm

    def transform_discrete(self, values: np.ndarray, *, clip: float = 5.0) -> np.ndarray:
        """Normalize dynamic discrete switch/actuator channels into `[0, 1]` using train-only min/max."""
        arr = np.asarray(values, dtype=np.float32)
        disc_idx = self.discrete_indices
        if not disc_idx:
            return np.zeros((arr.shape[0], 0), dtype=np.float32)
        sub = arr[:, disc_idx]
        lo = np.array([self.channels[i].train_min for i in disc_idx], dtype=np.float32)
        span = np.array([max(self.channels[i].train_max - self.channels[i].train_min, 1e-4) for i in disc_idx], dtype=np.float32)
        norm = (sub - lo[None, :]) / span[None, :]
        norm = np.nan_to_num(norm, nan=0.0, posinf=clip, neginf=-clip)
        if clip > 0:
            np.clip(norm, -clip, clip, out=norm)
        return norm

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "sampling_hz": float(self.sampling_hz),
            "max_gap_sec": None if self.max_gap_sec is None else float(self.max_gap_sec),
            "stages": list(self.stages),
            "channels": [c.to_dict() for c in self.channels],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OTTelemetrySpec:
        mg = data.get("max_gap_sec")
        return cls(
            dataset_name=str(data["dataset_name"]),
            sampling_hz=float(data["sampling_hz"]),
            max_gap_sec=None if mg is None else float(mg),
            stages=tuple(str(s) for s in data.get("stages", ())),
            channels=[OTChannelMeta.from_dict(c) for c in data["channels"]],
        )


def fit_ot_telemetry_spec(
    train_df: pd.DataFrame,
    feature_columns: Iterable[str],
    *,
    dataset_name: str = "hai_23.05",
    sampling_hz: float = 1.0,
    max_gap_sec: float | None = None,
    stage_map: Mapping[str, str] | None = None,
    discrete_max_unique: int = 8,
    constant_std_eps: float = 1e-6,
) -> OTTelemetrySpec:
    """Fit channel taxonomy and robust train-only statistics strictly on the training split."""
    cols = list(feature_columns)
    assert_no_ot_leakage(cols)
    if len(train_df) == 0:
        raise ValueError("train_df must be non-empty when fitting OTTelemetrySpec")

    channels: list[OTChannelMeta] = []
    for col in cols:
        vals = train_df[col].to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            finite = np.zeros(1, dtype=np.float64)
        mean = float(np.mean(finite))
        std = float(np.std(finite))
        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
        q001, q25, med, q75, q999 = [float(x) for x in np.quantile(finite, [0.001, 0.25, 0.5, 0.75, 0.999])]
        iqr = q75 - q25
        # Use IQR when informative (robust to heavy tails), fall back to std for narrow-IQR active tags.
        scale = iqr / 1.3489795 if iqr > 1e-4 else std
        scale = max(scale, 1e-4)

        stage = stage_map[col] if (stage_map and col in stage_map) else infer_ot_stage(col, dataset_name)
        uniq = np.unique(np.round(finite, 6))
        is_bus = str(col).strip().lower().startswith("bus_")
        if is_bus:
            kind = "bus"
            stored_uniq: tuple[float, ...] = ()
        elif std < constant_std_eps or uniq.size <= 1:
            kind = "constant"
            stored_uniq = (float(uniq[0]),)
        elif uniq.size <= discrete_max_unique:
            kind = "discrete"
            stored_uniq = tuple(float(u) for u in uniq)
        else:
            kind = "continuous"
            stored_uniq = ()

        channels.append(
            OTChannelMeta(
                name=col,
                stage=stage,
                kind=kind,
                train_median=med,
                train_scale=scale,
                train_mean=mean,
                train_std=max(std, 1e-6),
                train_min=vmin,
                train_max=vmax,
                train_q001=q001,
                train_q999=q999,
                unique_values=stored_uniq,
            )
        )
    return OTTelemetrySpec(
        dataset_name=dataset_name,
        sampling_hz=sampling_hz,
        max_gap_sec=max_gap_sec,
        channels=channels,
    )
