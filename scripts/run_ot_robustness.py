"""Run Phase 2A multi-seed (mean +- std) and training-poisoning Ablation B on full HAI 23.05."""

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
from zt_engine.ot.robustness import run_multiseed_ot_evaluation, run_poisoning_ablation_b  # noqa: E402


def render_robustness_markdown(ms: dict, ab_b: dict) -> str:
    s = ms["summary_mean_std"]
    lines = [
        "# T01 阶段二 L0–L2 统计显著性（3 种子）与训练投毒抗污染消融 B 报告（HAI 23.05 · 严格零 PA）",
        "",
        f"> **评测合规**：`point_adjustment_used = False`；随机种子 `{ms['seeds']}`；消融 B1 仅对 `Train (hai-train1..3)` 注入合成物理攻击（复现 GeCo Table 7），消融 B2 对 `Train + Val` 同步注入合成物理攻击；盲测 `Test (hai-test1..2)` 100% 零污染、零泄露。",
        "",
        "## 1. 多随机种子统计显著性（`mean ± std`）",
        "",
        "| 指标 | `mean ± std` | 最小 ~ 最大 |",
        "| --- | :---: | :---: |",
    ]
    fmt_map = [
        ("PR-AUC *(主金标)*", "pr_auc", "{:.4f}"),
        ("ROC-AUC", "roc_auc", "{:.4f}"),
        ("Recall @ 0.1% FPR", "r_at_0_1", "{:.2%}"),
        ("Recall @ 1.0% FPR", "r_at_1_0", "{:.2%}"),
        ("实际 Test FPR", "actual_fpr", "{:.2%}"),
        ("Point-F1 *(Val 冻结)*", "point_f1", "{:.4f}"),
        ("标准 `eTaF1` (`θp=0.5, θr=0.1, δ=0`)", "etaf1", "{:.4f}"),
        ("`eTaP`", "etap", "{:.4f}"),
        ("`eTaR`", "etar", "{:.4f}"),
        ("`eTaR_d` *(攻击段捕获率)*", "etar_d", "{:.2%}"),
        ("中位 MTTD (s)", "mttd_sec", "{:.1f}"),
        ("每 8h 班次误报段 (`FA/8h`)", "fa_per_8h", "{:.2f}"),
    ]
    for title, key, fmt in fmt_map:
        m = s[key]
        lines.append(
            f"| {title} | **`{fmt.format(m['mean'])} ± {fmt.format(m['std'])}`** | "
            f"`{fmt.format(m['min'])} ~ {fmt.format(m['max'])}` |"
        )
    lines.append("")
    lines.append("## 2. 消融表 B1：训练集物理投毒抗污染正面压测（`0.0% → 2.0%` in Train · 复现 GeCo Table 7）")
    lines.append("")
    lines.append("| 投毒比例 | 模型 | 注入段数 / 占比 | **PR-AUC** | R@0.1% | **R@1%** | 实际 FPR | **eTaF1** | eTaP | eTaR | **FA/8h** |")
    lines.append("| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    geco_map = ab_b.get("geco_results", {})
    geco_vc_map = ab_b.get("geco_valcal_b1", {})
    for label, entry in ab_b["results"].items():
        inj = entry["injection"]
        h = entry["headline"]
        lines.append(
            f"| `{label}` | **`StagePhy-Net V3`** | `{inj['episodes']} / {inj['poison_ratio_actual']:.2%}` | "
            f"**`{h['pr_auc']:.4f}`** | `{h['r_at_0_1']:.2%}` | **`{h['r_at_1_0']:.2%}`** | "
            f"`{h['actual_fpr']:.2%}` | **`{h['etaf1']:.4f}`** | `{h['etap']:.4f}` | `{h['etar']:.4f}` | "
            f"**`{h['fa_per_8h']:.2f}`** |"
        )
        if label in geco_map:
            gh = geco_map[label]["headline"]
            lines.append(
                f"| `{label}` | `GeCo (USENIX Sec'25)` | `{inj['episodes']} / {inj['poison_ratio_actual']:.2%}` | "
                f"`{gh['pr_auc']:.4f}` | `{gh['r_at_0_1']:.2%}` | `{gh['r_at_1_0']:.2%}` | "
                f"`{gh['actual_fpr']:.2%}` | `{gh['etaf1']:.4f}` | `{gh['etap']:.4f}` | `{gh['etar']:.4f}` | "
                f"`{gh['fa_per_8h']:.2f}` |"
            )
        if label in geco_vc_map:
            gvh = geco_vc_map[label]["headline"]
            lines.append(
                f"| `{label}` | `GeCo-ValCal (Enhanced)` | `{inj['episodes']} / {inj['poison_ratio_actual']:.2%}` | "
                f"`{gvh['pr_auc']:.4f}` | `{gvh['r_at_0_1']:.2%}` | `{gvh['r_at_1_0']:.2%}` | "
                f"`{gvh['actual_fpr']:.2%}` | `{gvh['etaf1']:.4f}` | `{gvh['etap']:.4f}` | `{gvh['etar']:.4f}` | "
                f"`{gvh['fa_per_8h']:.2f}` |"
            )
    lines.append("")

    tv = ab_b.get("tainted_train_and_val", {})
    if tv:
        lines.append("## 3. 消融表 B2：全历史数据联合投毒压测（`Train + Val` 同步投毒 `0.0% → 2.0%`，Test 绝对干净）")
        lines.append("")
        lines.append("> **公平性兜底**：双方均无干净验证集可用，正面检验 50%-breakdown `Huber-IRLS + Quantile R-CUSUM` 对比 0%-breakdown `OLS + (mean+std) + max(CUSUM)` 的崩溃临界点。")
        lines.append("")
        lines.append("| 联合投毒比例 | 模型 | **PR-AUC** | R@0.1% | **R@1%** | 实际 FPR | **eTaF1** | eTaP | eTaR | **FA/8h** |")
        lines.append("| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for label, entry in tv.items():
            for mkey, mtitle in (
                ("stagephy_v3", "**`StagePhy-Net V3`**"),
                ("geco", "`GeCo (Train CUSUM)`"),
                ("geco_valcal", "`GeCo-ValCal (Val CUSUM)`"),
            ):
                h = entry.get(mkey)
                if not h:
                    continue
                lines.append(
                    f"| `{label}` | {mtitle} | `{h['pr_auc']:.4f}` | `{h['r_at_0_1']:.2%}` | `{h['r_at_1_0']:.2%}` | "
                    f"`{h['actual_fpr']:.2%}` | `{h['etaf1']:.4f}` | `{h['etap']:.4f}` | `{h['etar']:.4f}` | "
                    f"`{h['fa_per_8h']:.2f}` |"
                )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 3-seed mean+-std and poisoning Ablation B on HAI 23.05.")
    parser.add_argument("--config", type=Path, default=Path("configs/ot_hai_local_cpu.yaml"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1024, 2026])
    parser.add_argument("--poison-ratios", type=float, nargs="+", default=[0.0, 0.005, 0.01, 0.02])
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    df = pd.read_parquet(cfg["data"]["canonical_parquet"])
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)

    ms = run_multiseed_ot_evaluation(cfg, df_train, df_val, df_test, seeds=args.seeds)
    clean_ref = ms["per_seed"].get(str(int(args.seeds[0])))
    ab_b = run_poisoning_ablation_b(
        cfg,
        df_train,
        df_val,
        df_test,
        ratios=args.poison_ratios,
        seed=int(args.seeds[0]),
        clean_baseline_entry=clean_ref,
    )

    payload = to_jsonable({"multiseed": ms, "ablation_b_poisoning": ab_b})
    out_dir = Path(cfg["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ot_robustness.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_robustness_markdown(payload["multiseed"], payload["ablation_b_poisoning"])
    (out_dir / "ot_robustness.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
