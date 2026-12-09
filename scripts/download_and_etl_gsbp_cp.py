"""Download (if missing) and build strict-causal canonical Parquet for GSBP-CP (Zenodo 23198408)."""

from __future__ import annotations

import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zt_engine.ot.etl_gsbp import build_gsbp_cp_parquet  # noqa: E402

GSBP_ZIP_URL = "https://zenodo.org/api/records/23198408/files/GSBP-CP_v1.0.zip/content"


def ensure_gsbp_cp(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "GSBP-CP_v1.0.zip"
    if not zip_path.exists():
        print(f"Downloading GSBP-CP_v1.0.zip from Zenodo 23198408 -> {zip_path} ...", flush=True)
        urllib.request.urlretrieve(GSBP_ZIP_URL, zip_path)
    csv_ready = raw_dir / "GSBP-CP" / "model_ready" / "gsbp_model_ready.csv"
    if not csv_ready.exists():
        print(f"Extracting {zip_path} -> {raw_dir} ...", flush=True)
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                if not member.startswith("__MACOSX") and not member.endswith(".DS_Store"):
                    zf.extract(member, raw_dir)


def main() -> int:
    raw_dir = ROOT / "datasets" / "gsbp_cp"
    ensure_gsbp_cp(raw_dir)
    audit = build_gsbp_cp_parquet(
        raw_dir,
        ROOT / "data" / "processed" / "gsbp_cp_canonical.parquet",
        ROOT / "data" / "processed" / "gsbp_cp_audit.json",
    )
    print("=== GSBP-CP Audit ===")
    print(json.dumps({k: v for k, v in audit.items() if k != "feature_columns"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
