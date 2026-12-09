"""Run HAI 23.05 strict-causal ETL to produce canonical Parquet and audit JSON."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zt_engine.ot.etl_hai import build_hai_parquet  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Build canonical HAI 23.05 Parquet for L0-L2 engine.")
    parser.add_argument("--config", type=Path, default=Path("configs/ot_hai_local_cpu.yaml"))
    parser.add_argument("--stride", type=int, default=None, help="Optional subsampling stride override.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dcfg = cfg["data"]
    stride = int(args.stride) if args.stride is not None else int(dcfg.get("stride", 1))
    audit = build_hai_parquet(
        dcfg["raw_dir"],
        dcfg["canonical_parquet"],
        dcfg["audit_json"],
        train_segments=dcfg["train_segments"],
        val_segments=dcfg["val_segments"],
        test_segments=dcfg["test_segments"],
        include_hai_end=bool(dcfg.get("include_hai_end", False)),
        stride=stride,
    )
    print(
        f"HAI 23.05 ETL OK: total={audit['total_rows']:,} rows, "
        f"features={audit['n_feature_columns']} {audit['stage_channel_counts']}, "
        f"splits={audit['split_rows']}, "
        f"test_attacks={audit['test_attack_rows']:,} rows across {audit['test_attack_episodes']} episodes.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
