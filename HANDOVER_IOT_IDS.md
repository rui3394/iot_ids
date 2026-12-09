# `iot_ids`（论文 2 · L0–L2 独立研究仓）交接手册

> **更新日期**：2026-12-09 | **独立仓库路径**：`d:\project\iot_ids` | **远端**：`git@github.com:rui3394/iot_ids.git`（已与主仓 `d:\project\zero_trust` 彻底解耦）  
> **目标定位**：面向 **CCF-A 安全顶会（USENIX Security / ACM CCS / NDSS / IEEE TIFS）** 的轻量、可解释、高抗投毒工业物理一致性入侵检测引擎 **`StagePhy-Net V3`**。

---

## 1. 当前已完成基线与核心资产（100% 实测封板）

### 1.1 代码结构（30 个纯净文件，0 行 L3–L5 遗留代码）
- **核心算法 (`src/zt_engine/ot/`)**：
  - `schema.py`：通道三分法（连续/离散/常值）、`BUS`（`bus_*`）工业总线协议域、`infer_ot_stage`、`default_max_gap_sec(sampling_hz)`、`assert_no_ot_leakage()`。
  - `hybrid_physics.py`：`SparseHybridPhysicsModel`（相关性预筛 OMP + 3 步 Huber IRLS，`<5s` 自动导出混合模态方程与有向依赖图）。
  - `models.py`：`StagePhy-Net V3`（闭式 `CrossSensorInvariantModel` + `CausalLinearStateSpace` + `SparseHybridPhysicsModel` + 零初始化残差耦合 `ResidualStageGRUNet` + 50% 崩溃点遗忘型 `Leaky R-CUSUM` + 两档 `OTInvariantGuard` + $O(1)$ 零 pandas `OTOnlineScorer`）。
  - `etl_hai.py` & `etl_multi.py`：抽象基类 `BaseOTAdapter` + `HAI2305Adapter` + `BATADALAdapter`（精确对齐 Taormina et al. 2018 14 次攻击 + 2 位小数 SCADA 公共分辨率对齐）+ `TEPAdapter`（自动处理 Braatz `d00.dat` 转置）。
  - `metrics.py`：严格零 PA `eTaPR (theta_p=0.5, theta_r=0.1, delta=0.0)` + `MTTD` + `FA/8h` + `stage_localization_top1_acc`。
  - `baselines.py` & `deep_tsad_baselines.py`：**12 大同口径零 PA 基线**（`PCA-SPE`, `IsolationForest`, `PASAD [CCS'18]`, `Ridge-AR`, `USAD [KDD'20]`, `GDN-Lite [AAAI'21]`, `SIMPLE [ESORICS'22]`, `DCdetector [KDD'23]`, `ModernTCN [ICLR'24]`, `CATCH [ICLR'25]`, `GeCo & GeCo-ValCal [USENIX Sec'25]`）。
  - `robustness.py`：3 种子显著性（`mean ± std`）+ `StagePhy-Net V3 vs GeCo / GeCo-ValCal` 双场景投毒压测（B1 仅投毒 Train + B2 同步投毒 Train & Val）。
- **自动化测试**：`tests/test_ot_anti_leakage.py`（**16 / 16 passed**，可用 `d:\project\zero_trust\.venv\Scripts\python.exe -m pytest tests -v` 或本地 `.venv` 直接运行）。
- **本地已缓存实验数据与真源（均在 `.gitignore` 外，开箱即用）**：
  - `data/processed/`：`hai_2305_canonical.parquet`（118 万行 / 86 维）、`batadal_canonical.parquet`（1.5 万行 / 43 维）、`tep_canonical.parquet`（2.16 万行 / 52 维）。
  - `outputs/{ot_hai_local,ot_batadal,ot_tep}/`：全部 13 方法对比表、消融 A、3 种子显著性、B1/B2 投毒对比、物理方程与依赖图 JSON。

### 1.2 三测试床 × 13 方法当前封板成绩（严格零 PA）
- **`HAI 23.05`**（电力热工，52 攻击）：`StagePhy-Net V3` 全面第 1 — **`PR-AUC 0.5407`**（3 种子 `0.5430 ± 0.0027`）、**`ROC-AUC 0.8223`**、**`R@0.1% 17.30%`**、**`R@1% 52.22%`**、**实际 `FPR 1.00%`**、**`eTaF1 0.4952`**（3 种子 `0.4974 ± 0.0021`）、**`MTTD 12.5 s`**、**`FA/8h 10.76`**；2% 训练投毒下几乎零波动（`PR-AUC 0.5372 / eTaF1 0.4966`），而 `GeCo` 在 0.5% 投毒即 `eTaF1` 暴跌 `-77%`。
- **`BATADAL`**（水务 SCADA，14 攻击）：`StagePhy-Net V3` 全面第 1 — **`PR-AUC 0.9291`**（超第 2 名 `GeCo-ValCal 0.8638` `+6.53 pp`）、**`ROC-AUC 0.9808`**、**`R@0.1% 39.27%`**、**`eTaF1 0.8590`**（14/14 全捕获）、**`MTTD 0.0 s`**、**无监督 PLC 定位 `92.86% (13/14)`**。
- **`TEP`**（化工过程，21 故障）：`StagePhy-Net V3` 获 **`R@0.1% 80.04%`（13 方法第 1）**、`PR-AUC 0.9868`、实际 `FPR 1.88%`、18/18 可观故障 100% 捕获。
- **三集宏平均（13 方法）**：`StagePhy-Net V3` 在全部 5 项核心检出指标上均居 **#1**（`Avg PR-AUC 0.8189 / Avg ROC-AUC 0.9113 / Avg R@0.1% 45.54% / Avg R@1% 68.86% / Avg eTaF1 0.7295`）。

---

## 2. 不可违背的工程与学术红线（接手必读）
1. **100% 禁止 Point-Adjustment (PA) 刷分**：所有指标必须 `point_adjustment_used = False`，严格时间因果切分、仅在纯良性 `Train` 拟合、仅在纯良性 `Val-Benign` 冻结 `1% FPR` 阈值、`Test` 只读盲测。
2. **零特征泄露**：所有标签/时间/元数据列不得进入模型输入，新增数据集适配器必须通过 `assert_no_ot_leakage()` 并补充 Parquet 契约单测。
3. **拒绝稻草人基线**：所有对照基线严格同口径评测，坦诚记录对手领先项与我方代价；对 `GeCo` 同时保留原论文精确版与 `GeCo-ValCal` 强化版。
4. **跨平台与内存卫生**：Windows PowerShell 5.1 命令用 `;`（不用 `&&`），避免顶层 `ctypes.wintypes`；调用 Colab GPU MCP 后**务必第一时间 `delete_runtime` 并复查 `list_runtimes` 为空**，绝不浪费 GPU 配额。
5. **先本地单测通过再跑全量/云端**；大数据集（`datasets/`、`data/`、`checkpoints/`、`outputs/`）永不入 Git。

---

## 3. 下一步待办路线（按优先级）
1. **接入 `SWaT` + `WADI`（iTrust 审批通过后最高优先 — 凑齐 CCF-A Big-5 黄金矩阵 `HAI + BATADAL + TEP + SWaT + WADI`）**：
   - 继承 `BaseOTAdapter` 编写 `SWaTAdapter`（51 维 / `P1..P6`）与 `WADIAdapter`（127 维 / `P1..P3`）；
   - 重点在 **`WADI`** 上展示 `StagePhy-Net V3` 拟合 `< 2 分钟` vs `GeCo` 128 核 `46.9 天` 的数量级碾压优势！
2. **可选双源扩展（按用户确认选做）**：
   - 若用户获取到 **`ICS-Flow`**（`datasets/ics_flow/`）或确认纳入 **`GSBP-CP`**（Zenodo `10.5281/zenodo.23198408`，真机光伏逆变器 Modbus/TCP + MQTT，仅 120.4 MB，免注册直连）或 **`DHALSIM Anytown`**（Zenodo `10.5281/zenodo.6528732`，SUTD/TU Delft），继承 `BaseOTAdapter` 激活 `BUS`（`bus_*`）双源协议特征并跑齐 13 方法对比（3 大深度时序基线可用 Colab T4 GPU MCP 加速并即刻销毁）。
3. **论文 2 出版级图表与初稿大纲**：基于 `outputs/*/ot_*.json` 自动生成矢量 PDF/SVG 曲线与依赖图。
