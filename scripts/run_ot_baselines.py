"""Run all 8 same-protocol non-PA OT baselines on HAI 23.05 and compare against StagePhy-Net V3."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from zt_engine.eval.metrics import to_jsonable  # noqa: E402
from zt_engine.ot.baselines import run_all_ot_baselines  # noqa: E402
from zt_engine.ot.pipeline import OTPhysicalPipeline  # noqa: E402
from zt_engine.ot.schema import fit_ot_telemetry_spec  # noqa: E402


def render_baseline_table(results: dict, *, dataset_name: str = "hai_23.05") -> str:
    n_base = sum(1 for k in results if not k.startswith("★"))
    lines = [
        f"# T01 阶段二 L0–L2 同口径 {n_base} 大基线无 PA 对比主表（`{dataset_name}`）",
        "",
        "> **严格同口径声明**：所有方法均仅在纯良性 `Train` 拟合、仅在纯良性 `Val-Benign` 上冻结 `1.0% FPR` 阈值、"
        "在只读 `Test` 上盲测；**100% 禁用 Point-Adjustment (PA)**。",
        "",
        "| 方法 | **PR-AUC** *(主金标)* | ROC-AUC | **R@0.1%** | **R@1%** | 实际 FPR | Point-F1 | **eTaF1** (`θr=0.1`) | eTaP | eTaR (`eTaR_d`) | MTTD (s) | **FA/8h** | 耗时 (s) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in results.items():
        lf = m["low_fpr"]
        op = m["operating_point"]
        et = m["etapr"]
        ops = m["operational"]
        mttd = f"{ops['median_mttd_sec']:.1f}" if ops["median_mttd_sec"] is not None else "—"
        rt = m.get("runtime_sec", m.get("fit_time_sec", 0.0))
        lines.append(
            f"| `{name}` | `{lf['pr_auc']:.4f}` | `{lf['roc_auc']:.4f}` | "
            f"`{lf['recall_at_fpr_0.001']:.2%}` | `{lf['recall_at_fpr_0.01']:.2%}` | "
            f"`{op['fpr']:.2%}` | `{op['point_f1']:.4f}` | "
            f"`{et['eTaF1']:.4f}` | `{et['eTaP']:.4f}` | `{et['eTaR']:.4f}` (`{et['eTaR_d']:.1%}`) | "
            f"`{mttd}` | `{ops['false_alarms_per_8h_shift']:.2f}` | `{rt:.1f}` |"
        )
    lines.append("")
    for gname in ("GeCo", "GeCo-ValCal"):
        if gname in results and "geco_calibrated_S" in results[gname]:
            lines.append(
                f"> **`{gname}` (USENIX Security 2025) 零泄露自动标定**：`Val-Benign (1% FPR)` 自动标定得 "
                f"`S = {results[gname]['geco_calibrated_S']:.3f}`（`G = {results[gname]['geco_growth_factor_G']:.2f}`，零测试集网格调参）。"
            )
    if "GeCo" in results or "GeCo-ValCal" in results:
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run same-protocol non-PA OT baselines.")
    parser.add_argument("--config", type=Path, default=Path("configs/ot_hai_local_cpu.yaml"))
    parser.add_argument("--stagephy-metrics", type=Path, default=None, help="Optional ot_metrics.json to append StagePhy-Net row.")
    parser.add_argument("--quick", action="store_true", help="Reduced DL baseline epochs for fast local smoke.")
    parser.add_argument("--include-deep-tsad", action="store_true", help="Include DCdetector (KDD'23), ModernTCN (ICLR'24), CATCH (ICLR'25).")
    parser.add_argument("--only-deep-tsad", action="store_true", help="Run ONLY DCdetector/ModernTCN/CATCH (ideal for Colab GPU).")
    parser.add_argument("--merge-existing", action="store_true", help="Merge new baseline rows into existing ot_baseline_comparison.json.")
    parser.add_argument("--device", type=str, default=None, help="Override device (cpu/cuda).")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dev = args.device or str(cfg["project"]["device"])
    ds_name = str(cfg["data"]["dataset_name"])
    df = pd.read_parquet(cfg["data"]["canonical_parquet"])
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    cols = OTPhysicalPipeline.feature_columns(df_train)
    spec = fit_ot_telemetry_spec(
        df_train,
        cols,
        dataset_name=ds_name,
        sampling_hz=float(cfg["data"]["sampling_hz"]),
        max_gap_sec=float(cfg["data"]["max_gap_sec"]) if cfg["data"].get("max_gap_sec") is not None else None,
    )

    print(
        f"Running same-protocol non-PA OT baselines on {ds_name} "
        f"(device={dev}, quick={args.quick}, include_deep={args.include_deep_tsad}, only_deep={args.only_deep_tsad}) ...",
        flush=True,
    )
    new_results = run_all_ot_baselines(
        df_train,
        df_val,
        df_test,
        spec,
        target_val_fpr=float(cfg["calibration"]["target_val_fpr"]),
        device=dev,
        seed=int(cfg["project"]["seed"]),
        quick=bool(args.quick),
        include_deep_tsad=bool(args.include_deep_tsad),
        only_deep_tsad=bool(args.only_deep_tsad),
    )

    out_dir = Path(cfg["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_json = out_dir / "ot_baseline_comparison.json"
    results: dict = {}
    if args.merge_existing and comp_json.exists():
        old = json.loads(comp_json.read_text(encoding="utf-8"))
        for k, v in old.items():
            if not k.startswith("★"):
                results[k] = v
    results.update(new_results)

    sp_path = args.stagephy_metrics or (out_dir / "ot_metrics.json")
    if sp_path.exists():
        sp_data = json.loads(sp_path.read_text(encoding="utf-8"))
        if "full_system" in sp_data:
            results["★ StagePhy-Net V3 (T01 L0-L2)"] = sp_data["full_system"]

    clean = to_jsonable(results)
    comp_json.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_baseline_table(clean, dataset_name=ds_name)
    (out_dir / "ot_baseline_comparison.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
