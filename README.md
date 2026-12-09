# StagePhy-Net V3 (`iot_ids`): Generalizable, Comprehensible, and Poison-Resilient Industrial Intrusion Detection

Standalone Purdue **L0–L2** industrial cyber-physical intrusion detection benchmark and engine (**zero Point-Adjustment (PA)**, strictly causal temporal splits, pure-benign `Val-Benign` 1% FPR threshold freezing).

## Key Highlights
- **`StagePhy-Net V3` Architecture**:
  1. **Sparse Hybrid-Mode Physical Equations (`SparseHybridPhysicsModel`)**: Correlation-screened OMP + 3-step Huber IRLS learns human-comprehensible hybrid-switch equations ($m_{t-1}\cdot x_{t-1}$) & directed dependency graphs in **`< 5 s`** on CPU (>1,000× faster than GeCo's brute-force search).
  2. **Two-Stage Residual-Coupled Multi-Stage GRU (`ResidualStageGRUNet`)**: Zero-initialized residual correction head refines multi-lag closed-form linear state-space ODEs (`CausalLinearStateSpace`) and instantaneous zero-diag precision-matrix conservation (`CrossSensorInvariantModel`).
  3. **High-Specificity Leaky `R-CUSUM`**: 50%-breakdown `Val-Benign` quantile drift ($Q_{0.99}$) + geometric forgetting ($\gamma=0.90$) eliminates hard-cap rank ties and zero-breakdown poisoning collapse.
  4. **Two-Tier Unsupervised `OTInvariantGuard` + $O(1)$ `OTOnlineScorer`**: Exact `< 1e-5` batch-vs-online equivalence (`0/256` mismatches) at `2.6–4.6 ms/tick` pure CPU.
- **13-Method Zero-PA Benchmark Suite** across **4 Heterogeneous Industrial Testbeds** (`HAI 23.05` Thermal-Hydraulic Power + `BATADAL` Water SCADA + `TEP` Chemical Process + `GSBP-CP` Real-Hardware PV Microgrid with `BUS` Modbus/TCP & SCADA-LAN telemetry, with `BaseOTAdapter` ready for `SWaT` / `WADI` / `ICS-Flow`):
  - Classical & Security: `PCA-SPE`, `IsolationForest`, `PASAD` *(ACM CCS'18)*, `Ridge-AR`, `SIMPLE` *(ESORICS'22)*, `GeCo` & `GeCo-ValCal` *(USENIX Security'25)*
  - Deep TSAD: `USAD` *(KDD'20)*, `GDN-Lite` *(AAAI'21)*, `DCdetector` *(KDD'23)*, `ModernTCN` *(ICLR'24 Spotlight)*, `CATCH` *(ICLR'25)*

## Four-Testbed Macro-Average Summary (Strict Zero PA, 13 Methods)

| Rank | Method | `HAI 23.05` *(PR / eTaF1)* | `BATADAL` *(PR / eTaF1)* | `TEP` *(PR / eTaF1)* | `GSBP-CP` *(PR / eTaF1)* | **Avg PR-AUC** | **Avg ROC-AUC** | **Avg R@0.1%** | **Avg R@1%** | **Avg eTaF1** |
| :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`★ StagePhy-Net V3`** | **`0.5407 / 0.4952`** | **`0.9291 / 0.8590`** | `0.9868 / 0.8344` | **`0.9983`** `/ 0.7110` | **`0.8637`** | **`0.9332`** | **`59.06%`** | **`76.59%`** | `0.7249` |
| #2 | `GeCo-ValCal` *(USENIX Sec'25)* | `0.4245 / 0.3857` | `0.8638 / 0.8012` | `0.9849 / 0.8435` | `0.9917 / 0.1643` | `0.8162` | `0.9086` | `44.50%` | `75.09%` | `0.5487` |
| #3 | `SIMPLE` *(ESORICS'22)* | `0.4088 / 0.3866` | `0.8130 / 0.7899` | **`0.9897 / 0.9242`** | `0.9977 / 0.9103` | `0.8023` | `0.9043` | `54.31%` | `67.21%` | **`0.7527`** |
| #4 | `Ridge-AR` | `0.5133 / 0.4168` | `0.7417 / 0.7115` | `0.9862 / 0.8646` | `0.9294 / 0.7003` | `0.7927` | `0.9139` | `44.60%` | `61.79%` | `0.6733` |
| #5 | `GeCo` *(USENIX Sec'25)* | `0.2719 / 0.1343` | `0.8513 / 0.7997` | `0.9852 / 0.8860` | `0.9971` / **`0.9841`** | `0.7764` | `0.8989` | `54.43%` | `67.55%` | `0.7010` |
| #7 | `ModernTCN` *(ICLR'24)* | `0.4361 / 0.3977` | `0.6583 / 0.6591` | `0.9871 / 0.8303` | `0.9390 / 0.7875` | `0.7551` | `0.9041` | `43.96%` | `57.89%` | `0.6686` |
| #10 | `CATCH` *(ICLR'25)* | `0.3009 / 0.1349` | `0.4415 / 0.2536` | `0.9862 / 0.8859` | `0.9158 / 0.6591` | `0.6611` | `0.8464` | `42.96%` | `49.59%` | `0.4834` |
| #13 | `DCdetector` *(KDD'23)* | `0.1782 / 0.1384` | `0.1449 / 0.0000` | `0.9742 / 0.7516` | `0.1126 / 0.0000` | `0.3525` | `0.6202` | `9.25%` | `14.46%` | `0.2225` |

Full experiment details, ablations, 3-seed significance (`mean ± std`), and `StagePhy-Net V3 vs GeCo` training/calibration poisoning tables (`Ablation B1 & B2`) are documented in `BENCHMARK_REPORT.md`.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Download & build strict-causal canonical Parquet datasets
python scripts/download_hai_2305.py
python scripts/run_ot_etl.py --config configs/ot_hai_local_cpu.yaml
python scripts/download_and_etl_multi_ot.py
python scripts/download_and_etl_gsbp_cp.py

# 2. Verify anti-leakage, zero-PA eTaPR, strict causality & online equivalence
pytest tests -v

# 3. Train & blind-evaluate StagePhy-Net V3 + 12 baselines
python scripts/train_and_eval_ot.py --config configs/ot_hai_local_cpu.yaml
python scripts/run_ot_baselines.py --config configs/ot_hai_local_cpu.yaml --include-deep-tsad
python scripts/run_ot_robustness.py --config configs/ot_hai_local_cpu.yaml

# Multi-testbed generalization (BATADAL, TEP & GSBP-CP dual-source BUS)
python scripts/train_and_eval_ot.py --config configs/ot_batadal.yaml
python scripts/train_and_eval_ot.py --config configs/ot_tep.yaml
python scripts/train_and_eval_ot.py --config configs/ot_gsbp_cp.yaml
python scripts/run_ot_baselines.py --config configs/ot_gsbp_cp.yaml --include-deep-tsad
```
