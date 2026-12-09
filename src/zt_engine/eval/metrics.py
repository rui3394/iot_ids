"""Generic low-FPR metrics, Val-Benign threshold calibration, peak RSS, and JSON serialization."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

DEFAULT_FPR_TARGETS: tuple[float, ...] = (0.001, 0.005, 0.01, 0.05)


def compute_low_fpr_metrics(
    y_true: np.ndarray,
    y_risk_score: np.ndarray,
    *,
    fpr_targets: tuple[float, ...] = DEFAULT_FPR_TARGETS,
) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, and Recall at strict industrial FPR operating points."""
    y_true = np.asarray(y_true, dtype=bool)
    risk = np.asarray(y_risk_score, dtype=np.float64)
    if y_true.sum() == 0 or (~y_true).sum() == 0:
        return {"roc_auc": float("nan"), "pr_auc": float("nan"), "positives": int(y_true.sum())}
    fpr, tpr, thresholds = roc_curve(y_true, risk)
    out = {
        "roc_auc": float(roc_auc_score(y_true, risk)),
        "pr_auc": float(average_precision_score(y_true, risk)),
        "positives": int(y_true.sum()),
        "negatives": int((~y_true).sum()),
    }
    for target in fpr_targets:
        ok = np.flatnonzero((fpr <= target) & np.isfinite(thresholds))
        if len(ok):
            best = ok[np.argmax(tpr[ok])]
            out[f"recall_at_fpr_{target:g}"] = float(tpr[best])
            out[f"threshold_at_fpr_{target:g}"] = float(thresholds[best])
        else:
            out[f"recall_at_fpr_{target:g}"] = 0.0
            out[f"threshold_at_fpr_{target:g}"] = float(risk.max())
    return out


def operating_point_metrics(y_true: np.ndarray, y_risk_score: np.ndarray, threshold: float) -> dict[str, float]:
    """Detection quality at a fixed (validation-calibrated) operating threshold."""
    y_true = np.asarray(y_true, dtype=bool)
    flagged = np.asarray(y_risk_score, dtype=np.float64) >= threshold
    tp = int((flagged & y_true).sum())
    fp = int((flagged & ~y_true).sum())
    return {
        "threshold": float(threshold),
        "recall": float(tp / max(y_true.sum(), 1)),
        "fpr": float(fp / max((~y_true).sum(), 1)),
        "precision": float(tp / max(tp + fp, 1)),
        "flagged": int(flagged.sum()),
    }


def calibrate_threshold(risk_benign: np.ndarray, target_fpr: float) -> float:
    """Risk threshold whose benign (negative) exceedance rate equals `target_fpr`."""
    risk_benign = np.asarray(risk_benign, dtype=np.float64)
    if len(risk_benign) == 0:
        return 1.0
    return float(np.quantile(risk_benign, 1.0 - target_fpr))


def peak_memory_mb() -> float:
    """Peak working-set size of this process in MB (Windows via PSAPI, POSIX via ru_maxrss)."""
    if sys.platform == "win32":  # pragma: no cover - platform specific
        import ctypes
        import ctypes.wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "PeakWorkingSetSize",
                    "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage",
                    "PagefileUsage",
                    "PeakPagefileUsage",
                )
            ]

        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(_Counters), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        if not ok or not counters.PeakWorkingSetSize:
            raise RuntimeError("GetProcessMemoryInfo failed; peak memory is unknown")
        return counters.PeakWorkingSetSize / (1024 * 1024)
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def to_jsonable(value: Any) -> Any:
    """Recursively convert numpy / pandas scalars and `nan` into JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    if value is None or isinstance(value, str):
        return value
    return str(value)
