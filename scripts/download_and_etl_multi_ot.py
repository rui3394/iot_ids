"""Download (if missing) and build strict-causal canonical Parquet files for BATADAL and TEP."""

from __future__ import annotations

import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zt_engine.ot.etl_multi import build_batadal_parquet, build_tep_parquet  # noqa: E402

BATADAL_BASE = "https://raw.githubusercontent.com/scy-phy/www.batadal.net/master/"
TEP_BASE = "https://raw.githubusercontent.com/camaramm/tennessee-eastman-profBraatz/master/"


def ensure_batadal(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = [
        ("data/BATADAL_dataset03.csv", "BATADAL_dataset03.csv"),
        ("data/BATADAL_dataset04.csv", "BATADAL_dataset04.csv"),
        ("data/BATADAL_test_dataset.zip", "BATADAL_test_dataset.zip"),
    ]
    for rel, name in files:
        dst = raw_dir / name
        if not dst.exists():
            print(f"Downloading BATADAL {name} ...", flush=True)
            urllib.request.urlretrieve(BATADAL_BASE + rel, dst)
    if not (raw_dir / "BATADAL_test_dataset.csv").exists():
        with zipfile.ZipFile(raw_dir / "BATADAL_test_dataset.zip") as zf:
            zf.extractall(raw_dir)


def ensure_tep(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    names = ["d00.dat", "d00_te.dat"] + [f"d{i:02d}_te.dat" for i in range(1, 22)]
    for name in names:
        dst = raw_dir / name
        if not dst.exists():
            print(f"Downloading TEP {name} ...", flush=True)
            urllib.request.urlretrieve(TEP_BASE + name, dst)


def main() -> int:
    bat_raw = ROOT / "datasets" / "batadal"
    tep_raw = ROOT / "datasets" / "tep"
    ensure_batadal(bat_raw)
    ensure_tep(tep_raw)

    bat_audit = build_batadal_parquet(
        bat_raw,
        ROOT / "data" / "processed" / "batadal_canonical.parquet",
        ROOT / "data" / "processed" / "batadal_audit.json",
    )
    tep_audit = build_tep_parquet(
        tep_raw,
        ROOT / "data" / "processed" / "tep_canonical.parquet",
        ROOT / "data" / "processed" / "tep_audit.json",
    )
    print("=== BATADAL Audit ===")
    print(json.dumps({k: v for k, v in bat_audit.items() if k != "feature_columns"}, indent=2, ensure_ascii=False))
    print("=== TEP Audit ===")
    print(json.dumps({k: v for k, v in tep_audit.items() if k != "feature_columns"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
