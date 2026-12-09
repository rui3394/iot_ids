"""Train and evaluate StagePhy-Net on HAI 23.05 under strict non-PA / Val-Benign protocol."""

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
from zt_engine.ot.pipeline import OTPhysicalPipeline  # noqa: E402


def render_ot_summary(metrics: dict, comprehensible: dict | None = None, *, dataset_name: str = "hai_23.05") -> str:
    fs = metrics["full_system"]
    lf = fs["low_fpr"]
    op = fs["operating_point"]
    et = fs["etapr"]
    et3 = fs["etapr_theta_r_03"]
    et5 = fs["etapr_theta_r_05"]
    ops = fs["operational"]
    onl = metrics.get("online_equivalence")

    lines = [
        f"# T01 阶段二 L0–L2 物理一致性引擎评测报告（`{dataset_name}` · 严格零 PA）",
        "",
        f"> **防刷分声明**：`point_adjustment_used = {fs['point_adjustment_used']}`；阈值严格由纯良性 `Val-Benign` (`target_val_fpr={fs['val_calibrated_fpr_target']:.2%}`) 冻结，测试集完全只读盲测。",
        f"> **通道构成**：共 `{fs['channel_summary']['total']}` 维（连续 `{fs['channel_summary']['continuous']}` / 离散 `{fs['channel_summary']['discrete']}` / 常值 `{fs['channel_summary']['constant']}`），工段分布 `{fs['channel_summary']['stages']}`；"
        f"拟合耗时 `{fs['fit_time_sec']:.1f} s`，批量均摊 `{fs['batch_ms_per_tick']:.4f} ms/tick`，峰值内存 `{fs['peak_memory_mb']:.0f} MB`。",
        "",
        "## 1. 全量盲测核心成绩（只读 `Test`，零 PA）",
        "",
        "| 指标维度 | 数值 |",
        "| --- | --- |",
        f"| **Test PR-AUC** *(基础率 `{lf['base_rate']:.4f}`)* | **`{lf['pr_auc']:.4f}`** (`{lf['pr_auc'] / max(lf['base_rate'], 1e-6):.1f}×` 随机) |",
        f"| Test ROC-AUC | `{lf['roc_auc']:.4f}` |",
        f"| **Recall @ `0.1% / 0.5% / 1.0% / 5.0%` FPR** | **`{lf['recall_at_fpr_0.001']:.2%} / {lf['recall_at_fpr_0.005']:.2%} / {lf['recall_at_fpr_0.01']:.2%} / {lf['recall_at_fpr_0.05']:.2%}`** |",
        f"| **Val 冻结工作点实测（Recall / Precision / Point-F1 / 实际 FPR）** | **`{op['recall']:.2%} / {op['precision']:.2%} / {op['point_f1']:.4f} / {op['fpr']:.2%}`** |",
        f"| **标准 `eTaPR` (`θp=0.5, θr=0.1, δ=0`)**：`eTaF1 / eTaP / eTaR` | **`{et['eTaF1']:.4f} / {et['eTaP']:.4f} / {et['eTaR']:.4f}`** (`eTaR_d={et['eTaR_d']:.2%}`, `{et['n_detected_attacks']}/{et['n_true_attacks']}` 攻击) |",
        f"| 严格 `eTaPR` 敏感性 (`θr=0.3` / `θr=0.5`)：`eTaF1` (`eTaR_d`) | `{et3['eTaF1']:.4f}` (`{et3['eTaR_d']:.2%}`) / `{et5['eTaF1']:.4f}` (`{et5['eTaR_d']:.2%}`) |",
        f"| **运营指标**：攻击捕获率 / 中位 MTTD / 前 30s 检出 / **每 8h 班次误报段** | `{ops['detected_episodes_any_hit']}/{ops['n_attack_episodes']}` (`{ops['episode_any_hit_rate']:.2%}`) / `{ops['median_mttd_sec']} s` / `{ops['early_30s_rate']:.2%}` / **`{ops['false_alarms_per_8h_shift']:.2f}`** |",
        "",
    ]

    if "per_segment" in fs:
        lines.append("## 2. 分测试段明细（`test_1` vs `test_2`）")
        lines.append("")
        lines.append("| 测试段 | PR-AUC | ROC-AUC | R@1% | 实际 FPR | eTaF1 (`θr=0.1`) | eTaR_d | MTTD (s) | FA/8h |")
        lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for seg, sm in fs["per_segment"].items():
            lines.append(
                f"| `{seg}` | `{sm['low_fpr']['pr_auc']:.4f}` | `{sm['low_fpr']['roc_auc']:.4f}` | "
                f"`{sm['low_fpr']['recall_at_fpr_0.01']:.2%}` | `{sm['operating_point']['fpr']:.2%}` | "
                f"`{sm['etapr']['eTaF1']:.4f}` | `{sm['etapr']['eTaR_d']:.2%}` | "
                f"`{sm['operational']['median_mttd_sec']}` | `{sm['operational']['false_alarms_per_8h_shift']:.2f}` |"
            )
        lines.append("")

    if "ablation_a" in metrics:
        lines.append("## 3. 消融表 A：各物理分支净贡献（同口径 `Val-Benign 1%` 阈值，零 PA）")
        lines.append("")
        lines.append("| 消融变体 | PR-AUC | ROC-AUC | R@0.1% | R@1% | 实际 FPR | eTaF1 | eTaP | eTaR | FA/8h |")
        lines.append("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for name, am in metrics["ablation_a"].items():
            lines.append(
                f"| `{name}` | `{am['low_fpr']['pr_auc']:.4f}` | `{am['low_fpr']['roc_auc']:.4f}` | "
                f"`{am['low_fpr']['recall_at_fpr_0.001']:.2%}` | `{am['low_fpr']['recall_at_fpr_0.01']:.2%}` | "
                f"`{am['operating_point']['fpr']:.2%}` | `{am['etapr']['eTaF1']:.4f}` | "
                f"`{am['etapr']['eTaP']:.4f}` | `{am['etapr']['eTaR']:.4f}` | `{am['operational']['false_alarms_per_8h_shift']:.2f}` |"
            )
        lines.append(
            f"| **`StagePhy-Net (Full)`** | **`{lf['pr_auc']:.4f}`** | **`{lf['roc_auc']:.4f}`** | "
            f"**`{lf['recall_at_fpr_0.001']:.2%}`** | **`{lf['recall_at_fpr_0.01']:.2%}`** | "
            f"**`{op['fpr']:.2%}`** | **`{et['eTaF1']:.4f}`** | **`{et['eTaP']:.4f}`** | "
            f"**`{et['eTaR']:.4f}`** | **`{ops['false_alarms_per_8h_shift']:.2f}`** |"
        )
        lines.append("")

    if onl:
        lines.append("## 4. 在线单步热路径 vs 批量一致性与 CPU 时延")
        lines.append("")
        lines.append(
            f"- 测试步数：`{onl['ticks_tested']}` | 决策偏差：**`{onl['decision_mismatches']}/{onl['ticks_tested']}`** | "
            f"最大数值误差：`risk={onl['max_risk_abs_diff']:.2e}`, `ranking={onl['max_ranking_abs_diff']:.2e}`"
        )
        lines.append(
            f"- 单步纯 CPU 延迟：均值 **`{onl['latency_mean_ms']:.3f} ms`** / p50 `{onl['latency_p50_ms']:.3f} ms` / "
            f"p95 **`{onl['latency_p95_ms']:.3f} ms`** / 最大 `{onl['latency_max_ms']:.3f} ms`"
        )
        lines.append("")

    if comprehensible and comprehensible.get("equations"):
        eqs = comprehensible["equations"]
        graph = comprehensible.get("dependency_graph", {})
        kind_counts = {"continuous": 0, "discrete_mode": 0, "hybrid_switch": 0, "bilinear": 0}
        for edge_list in graph.values():
            for e in edge_list:
                k = e.get("kind", "")
                if k in kind_counts:
                    kind_counts[k] += 1
        lines.append("## 5. 可解释混合模态物理方程与有向依赖图（对标 GeCo Sec. 4.4）")
        lines.append("")
        lines.append(
            f"- 方程总数：`{comprehensible['n_equations']}` | 平均每方程项数：**`{comprehensible['avg_terms_per_equation']:.2f}`** | "
            f"依赖图有向边分布：`continuous={kind_counts['continuous']}`, `discrete_mode={kind_counts['discrete_mode']}`, "
            f"`hybrid_switch={kind_counts['hybrid_switch']}`, `bilinear={kind_counts['bilinear']}`"
        )
        lines.append("- 代表性自动推导物理方程样例（完整列表见 `ot_equations_and_graph.json`）：")
        # Show up to 6 diverse equations preferring hybrid/switch/bilinear ones first
        ranked = sorted(
            eqs.items(),
            key=lambda kv: (
                -sum(1 for e in graph.get(kv[0], []) if e.get("kind") in ("hybrid_switch", "discrete_mode", "bilinear")),
                -len(graph.get(kv[0], [])),
                kv[0],
            ),
        )
        for tag, eq_str in ranked[:6]:
            lines.append(f"  - `{eq_str}`")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate StagePhy-Net on HAI 23.05.")
    parser.add_argument("--config", type=Path, default=Path("configs/ot_hai_local_cpu.yaml"))
    parser.add_argument("--eval-checkpoint", type=Path, default=None, help="Hot-evaluate an existing checkpoint.")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--max-rows-per-split", type=int, default=None, help="Optional cap for fast smoke runs.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    parquet_path = Path(cfg["data"]["canonical_parquet"])
    df = pd.read_parquet(parquet_path)
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_val = df[df["split"] == "val"].reset_index(drop=True)
    df_test = df[df["split"] == "test"].reset_index(drop=True)
    if args.max_rows_per_split:
        cap = int(args.max_rows_per_split)
        df_train = df_train.iloc[:cap].reset_index(drop=True)
        df_val = df_val.iloc[:cap].reset_index(drop=True)
        df_test = df_test.iloc[:cap].reset_index(drop=True)

    out_dir = Path(cfg["outputs"]["dir"])
    ckpt_dir = Path(cfg["outputs"]["checkpoints_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "stagephy_pipeline.pt"

    if args.eval_checkpoint is not None:
        pipe = OTPhysicalPipeline.load(args.eval_checkpoint, device=cfg["project"]["device"])
    else:
        print(
            f"Fitting StagePhy-Net: train={len(df_train):,}, val={len(df_val):,}, test={len(df_test):,}, "
            f"device={cfg['project']['device']} ...",
            flush=True,
        )
        pipe = OTPhysicalPipeline(cfg).fit(df_train, df_val)
        pipe.save(ckpt_path)
        print(f"Saved checkpoint -> {ckpt_path}", flush=True)

    metrics = to_jsonable(pipe.evaluate(df_val, df_test, run_ablations=not args.skip_ablations, verify_online=True))
    comprehensible = to_jsonable(pipe.model.export_comprehensible_artifacts())
    (out_dir / "ot_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "ot_equations_and_graph.json").write_text(
        json.dumps(comprehensible, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary_md = render_ot_summary(metrics, comprehensible, dataset_name=str(cfg["data"]["dataset_name"]))
    (out_dir / "ot_summary.md").write_text(summary_md, encoding="utf-8")
    print(summary_md, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
