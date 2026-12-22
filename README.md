# 🦷 EquiVol-UQ

**Single-Pass Conformal-Volume Uncertainty Quantification for Frozen Dental Lesion Detectors**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.3.199-00BFFF.svg)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A single-pass, plug-and-play post-hoc uncertainty quantification, pre-backbone shift-protection, and human-in-the-loop clinical triage wrapper for frozen Distribution Focal Loss (DFL) dental lesion detectors (YOLO11s / YOLOv8s), evaluated across intraoral photography, panoramic radiography, and strictly deduplicated cross-domain external cohorts.

---

## 📝 Abstract

**Background and Objectives:** Deep object detectors achieve strong dental screening accuracy, yet deterministic bounding boxes and uncalibrated confidence scores omit directional boundary ambiguity, risk-controlled sensitivity, and acquisition shifts. Existing uncertainty quantification (UQ) methods require costly multi-pass inference, retrain regulatory-frozen backbones, apply conservative coordinate-wise bounds, or lose exposure sensitivity after batch normalization (BatchNorm).

**Methods:** EquiVol (EquiVol-UQ) is a single-pass post-hoc wrapper attaching to frozen DFL detectors with only **2,211–2,213 extra parameters** (2,207 + C). It integrates:

- **Zero-duplicate-convolution GPU feature hooking** and vectorized **Cluster Uncertainty-Weighted Variance Voting (CU-VV)**;
- A **2,180-parameter four-edge equivariant modality-gated head (EquiGatedUQHead)** trained via hybrid Laplace negative log-likelihood (NLL) and **Implicitly Differentiated Conformal-Volume (IFT-CVaR)** optimization with a learnable physical boundary floor;
- A **label-free 20-parameter pre-backbone Pixel Acquisition-Quality OOD gate (PAQ-OOD, <0.3 ms, zero OOD training data)**;
- **Strictly decoupled antithetic expected-IoU calibration** supporting Conformal Risk Control (CRC), monotone-prefix Risk-Controlling Prediction Sets (RCPS), shift-free Mondrian enclosures, multi-level α sweeps, and orthogonal two-axis specialist deferral.

Six UQ baselines and 14 controlled ablations are compared via cluster-paired permutation tests (5,000 flips), cluster-bootstrap confidence intervals, and Benjamini–Hochberg FDR adjustment.

---

## 🔑 Key Findings

### Internal Benchmarks & Conformal Efficiency

| Metric | Intraoral RGB (Oral RGB, 640²) | Panoramic X-Ray (DENTEX 2023, 1024²) |
|---|---|---|
| **mAP@50 (Base → EquiVol-UQ)** | 0.6452 → 0.6466 (95% CI [-0.0014, +0.0028]) | 0.4676 → 0.4666 (95% CI [-0.0043, +0.0059]) |
| **Precision / Sensitivity** (p̃ₖ ≥ 0.45; λ = 0 Recall) | 0.728 / 0.603 (Screening recall 86.3%) | 0.645 / 0.465 (Screening recall 61.2%; Impacted 88.5%) |
| **uD-ECE (Base → EquiVol-UQ)** | 0.0958 → 0.0378 (**−60.5%**) | 0.0924 → 0.0657 (**−28.9%**) |
| **MD-ECE (Base / Box-TS → EquiVol-UQ)** | 0.1011 / 0.0562 → 0.0596 (−41.0% vs. Base) | 0.1433 / 0.1370 → 0.1045 (−23.7% vs. Box-TS) |
| **100× Iso-Area (px², Target 90%)** | 26,234.4 (−13.40% Size-Prop; −25.27% Ens.) | 11,099.9 (−6.47% Size-Prop; −22.24% Ens.) |
| **100× Outer-Box IoU (vs. Unscaled Bonf.)** | 48.17% (1-split paired +8.32 pp, p < 0.0002) | 57.92% (1-split paired +7.24 pp, p < 0.0002) |
| **Directional Anisotropy (s̄ᵧ/s̄ₓ vs. True r̄ᵧ/r̄ₓ)** | 1.150 vs. 1.137 (−5.68% vs. Iso., p < 0.0002) | 1.501 vs. 1.493 (−10.00% vs. Iso., p < 0.0002) |
| **Size-Tertile Coverage Spread (100×)** | 3.58 pp (2.48× tighter than Flat-MLP (11.2K NLL) 8.89 pp) | 1.60 pp (Smallest across Table 7) |
| **RCPS-EB / RCPS-Hoeff Violation Rate (100×)** | 0.0000 (Shared-Cal & Split-Cal, α_FNR = 0.20) | 0.0000 (Shared-Cal & Split-Cal, α_FNR = 0.60) |
| **20% Deferral Drop (Loc. Deficit / Alert FDR)** | +7.8% (Raw +6.0%) / +28.5% | +7.8% (Raw fails −1.8%) / +17.2% |
| **Single-Pass GPU Latency (Tesla T4) / Extra Params** | 25.45 ms (2.95×–4.16× faster) / 2,213 | 40.83 ms (2.79×–4.69× faster) / 2,211 |

### Directional Physics & Size-Tertile Fairness

- Reproduces true vertical-to-horizontal residual anisotropy within **0.5%–1.1%** (5.7%–10.0% tighter than identical-capacity isotropic heads, p < 0.0002).
- Cuts large-lesion coverage disparity **2.48×** versus the 11.2K-parameter Flat-MLP (11.2K NLL) baseline on Oral RGB (3.58 pp vs. 8.89 pp), reaching a **1.60 pp spread** on DENTEX 2023.

### Certified Risk Control & Two-Axis Clinical Triage

- Monotone-prefix RCPS-EB and RCPS-Hoeff achieve exact **0.0000 empirical violation rates** across 100× Shared-Cal and Split-Cal Zero-Reuse re-splits.
- Deferring the top 20% most uncertain detections reduces localization deficit by **7.8%** on both modalities (where raw YOLO scores fail on radiographs: −1.8%, worse than random) and lowers alert false-discovery rate (FDR) by **17.2%–28.5%**.

### Real Cross-Domain External Validation & 100-Image Hospital Adaptation

| Shift / External Audit | PAQ-OOD AUROC [95% CI] | Zero-Shot Cov (No-PAQ → PAQ) | Key Takeaway |
|---|---|---|---|
| **Oral RGB: Optical / Light Shifts** | 0.750–0.966 | 0.881–0.887 → 0.892–0.902 | Rescues coverage even when Glare halves mAP@50 |
| **Oral RGB: Secondary JPEG Noise** | 0.440 [0.417, 0.462] | 0.880 → 0.877 | Transparent operational boundary on pre-compressed web RGB |
| **DENTEX: 4 Radiographic Shifts** | 0.945–0.996 | +1.66 to +6.75 pp rescue | All 4 PNG radiographic corruptions cleanly flagged (0 OOD data) |
| **Ext. Oral RGB (Singh, N = 1,021)** | 0.621 [0.610, 0.631] | 0.8053 → 0.8016 (Outer IoU 42.12%) | 100-img scalar recalibration → 0.9162 cov (−4.57% vs. Size-Prop) |
| **Ext. Panoramic (Loki, N = 407)** | 0.991 [0.985, 0.995] | 0.3623 → 0.5782 (+21.59 pp) | −25.8% Interval Score; 100-img recal → 0.9080 cov (−6.84% vs. Size-Prop) |

---

## 🚀 Key Features

- ✅ **Frozen Single-Pass Plug-and-Play Wrapper** — Attaches to regulatory-locked YOLO11s or YOLOv8s backbones via non-invasive forward hooks ({P3, P4, P5}, cv2/cv3) with zero duplicate head convolutions and only 2,207 + C extra parameters.
- ✅ **Edge-Equivariant EquiGatedUQHead + IFT-CVaR Training** — Four-edge weight sharing (2,180 parameters, 5.1× smaller than non-equivariant Flat-MLP (11.2K NLL)) with modality gating across DFL, P₃/P₄ RoI, and edge-aligned geometry streams, trained via exact 42-step Rockafellar–Uryasev bisection and O(N_tr) implicit-function gradients (under detached τ_q).
- ✅ **Label-Free Pre-Backbone PAQ-OOD Gate (<0.3 ms)** — Extracts five spatial no-reference image quality cues ahead of BatchNorm and fits a 20-parameter Ledoit–Wolf ellipse strictly on clean unc_train patches (zero OOD training data).
- ✅ **Three-Stage Anti-Leakage Auditing** — Exact MD5, 64-bit DCT perceptual hashing (≤ 4), and mean-centered P₅ cosine clustering (≥ 0.95) enforced across all five internal splits (train, val_select, unc_train, cal, test) and both external cohorts.
- ✅ **Decoupled Calibration, Safety & Zero-Retrain Multi-α Triage** — Antithetic Laplace Monte Carlo Ê[IoU] (M = 64) + convex BFGS L₂-logistic calibration decoupled from PAQ-OOD, paired with CRC, monotone-prefix RCPS, shift-free Mondrian boxes, α ∈ {0.05, 0.10, 0.15, 0.20} sweeps, two-axis deferral, and deterministic Two-Step RAPS.
- ✅ **Zero-Weight-Update External Adaptation** — Supports 100-image scalar quantile recalibration for rapid cross-scanner hospital deployment without retraining Stage-1 or Stage-2 weights (recommended alongside lightweight logistic intercept adjustment for site prevalence).
- ✅ **Cluster-Aware Statistical Rigor** — Exact 5,000-flip cluster-paired permutation tests on shared matched TPs, 95% cluster-bootstrap CIs, paired Cohen's d, Benjamini–Hochberg FDR, and dual-backbone 3-seed stability.

---

## 📂 Repository Contents

### Executable Notebooks (Colab, Kaggle & Jupyter Ready)

> 💡 **Tip:** Click the **Open in Colab** or **Open in Kaggle** badge below to launch the notebook directly in the cloud — no local setup required.

| Pipeline Stage | Notebook | Quick Launch |
|---|---|---|
| **Internal — Intraoral RGB** | `Oral_RGB_EquiVol_v4_Q1_Outputs.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/EquiVol-UQ/blob/main/Oral_RGB_EquiVol_v4_Q1_Outputs.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/kernels/welcome?src=https://github.com/Aliyar4061/EquiVol-UQ/blob/main/Oral_RGB_EquiVol_v4_Q1_Outputs.ipynb) |
| **Internal — Panoramic X-Ray** | `DENTEX_2023_EquiVol_v4_Q1_Outputs.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/EquiVol-UQ/blob/main/DENTEX_2023_EquiVol_v4_Q1_Outputs.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/kernels/welcome?src=https://github.com/Aliyar4061/EquiVol-UQ/blob/main/DENTEX_2023_EquiVol_v4_Q1_Outputs.ipynb) |
| **CP-OD & Clinical Triage** | `EquiVol_OptionB_CPOD_Triage_Outputs.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/EquiVol-UQ/blob/main/EquiVol_OptionB_CPOD_Triage_Outputs.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/kernels/welcome?src=https://github.com/Aliyar4061/EquiVol-UQ/blob/main/EquiVol_OptionB_CPOD_Triage_Outputs.ipynb) |
| **External Validation** | `EquiVol_OptionC_External_Validation_Outputs.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/EquiVol-UQ/blob/main/EquiVol_OptionC_External_Validation_Outputs.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/kernels/welcome?src=https://github.com/Aliyar4061/EquiVol-UQ/blob/main/EquiVol_OptionC_External_Validation_Outputs.ipynb) |
| **Publication Figures & Tables** | `Final Code for high quality images and tables.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aliyar4061/EquiVol-UQ/blob/main/Final%20Code%20for%20high%20quality%20images%20and%20tables.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/kernels/welcome?src=https://github.com/Aliyar4061/EquiVol-UQ/blob/main/Final%20Code%20for%20high%20quality%20images%20and%20tables.ipynb) |

<details>
<summary><b>📋 Detailed Scope & Experiments Covered (click to expand)</b></summary>

| Pipeline Stage | Scope & Experiments Covered |
|---|---|
| **Internal — Intraoral RGB** | 3-stage dedup (9,065 imgs), Stage-1 YOLO11s/YOLOv8s (3 seeds), 6 baselines, 14 ablations, anisotropy, size tertiles, CRC/RCPS/Mondrian, 4 synthetic RGB corruptions, t-SNE, cluster tests |
| **Internal — Panoramic X-Ray** | 3-stage dedup (705 scans), Stage-1 YOLO11s/YOLOv8s (3 seeds), 6 baselines, 14 ablations, anisotropy, size tertiles, CRC/RCPS/Mondrian, 4 radiographic corruptions, t-SNE, cluster tests |
| **CP-OD & Clinical Triage** | Zero-retrain post-hoc audit on both modalities: Bonferroni (α/4) vs. Joint L∞, Outer-Box IoU, Interval Score, Recov.@τ, multi-α ∈ {0.05, 0.10, 0.15, 0.20} sweep, two-axis deferral, Two-Step RAPS |
| **External Validation** | 3-stage cross-dataset deduplication, zero-shot external evaluation on Singh (N = 1,021) and Loki (N = 407), real-domain PAQ-OOD shift audit, external deferral, and 100-image scalar recalibration |
| **Publication Figures & Tables** | Reproduces camera-ready 300-DPI figures (Figure_1–Figure_2, Figure_4–Figure_11, and Figs. S1–S10; Fig. 3 is embedded vector TikZ) and formatted LaTeX tables directly from archived JSON outputs |

</details>

### Archived JSON Results, Split Manifests & Configuration Files

| File | Contents |
|---|---|
| `oral_rgb_split_manifest.json` | Exact five-way cluster-disjoint split assignments (5,005 / 1,015 × 4) and MD5 digests for Oral RGB (9,065 unique images) |
| `dentex_split_manifest.json` | Exact five-way cluster-disjoint split assignments (381 / 63 / 77 / 92 / 92) and MD5 digests for DENTEX 2023 (705 scans) |
| `oral_equivol_v4_master_results.json` | Complete internal Oral RGB metrics (baselines, 14 ablations, 15 permutation tests, 3-seed stability, anisotropy, tertiles, safety, corruptions, taxonomy) |
| `dentex_equivol_v4_master_results.json` | Complete internal DENTEX 2023 metrics (baselines, 14 ablations, 15 permutation tests, 3-seed stability, anisotropy, tertiles, safety, corruptions, taxonomy) |
| `oral_equivol_v4_hardware_and_config.json` | Locked Oral RGB software versions, GPU environment, and training/calibration hyperparameters |
| `dentex_equivol_v4_hardware_and_config.json` | Locked DENTEX 2023 software versions, GPU environment, and training/calibration hyperparameters |
| `option_b_results_oral.json` | Oral RGB post-hoc CP-OD (Bonferroni vs. Joint), multi-α sweep, selective deferral AURC, and Two-Step RAPS metrics |
| `option_b_results_dentex.json` | DENTEX 2023 post-hoc CP-OD (Bonferroni vs. Joint), multi-α sweep, selective deferral AURC, and Two-Step RAPS metrics |
| `option_c_external_results_oral.json` | Zero-shot external validation (Oral RGB → Singh, N = 1,021), 3-stage provenance counts, PAQ-OOD AUROC, and 100-image recalibration outputs |
| `option_c_external_results_dentex.json` | Zero-shot external validation (DENTEX 2023 → Loki, N = 407), 3-stage provenance counts, PAQ-OOD AUROC, and 100-image recalibration outputs |
| `paq_ood_gate_params.json` | Fitted label-free 20-parameter Ledoit–Wolf pre-backbone PAQ-OOD gate statistics (μ̂_PAQ, Ω̂_PAQ, τ_PAQ, Δ_PAQ) |

> **Reproducibility Note:** Large binary model checkpoints (.pt) are excluded from the main git tree to respect GitHub file-size limits and can be regenerated deterministically from the exact split manifests, locked configuration files, and fixed seeds {42, 102, 202} in the notebooks above. All numerical metrics reported across the 11 main tables, 11 main figures, 21 supplementary tables, and 10 supplementary figures are directly verifiable from the archived JSON files in this repository.

---

## 📊 Dataset Summary

All four underlying repositories are public, retrospective, fully de-identified dental imaging archives:

| Role | Modality | Retained Images (Clusters) | Instances & Taxonomy | Public Source |
|---|---|---|---|---|
| **Internal** | Intraoral RGB (Oral RGB) | 9,065 (8,597) (14,855 dups purged) | 50,375 boxes / 6 classes: Calculus, Caries, Gingivitis, Hypodontia, Tooth Discoloration, Ulcer | Kaggle (`faizan729`) |
| **Internal** | Panoramic X-Ray (DENTEX 2023) | 705 (705) | 3,529 boxes / 4 classes (13.9:1): Impacted, Caries, Periapical Lesion, Deep Caries | MICCAI 2023 DENTEX |
| **External** | Intraoral RGB (Singh) | 1,021 (244 self + 794 cross purged) | 4,084 shared GT / 4 shared classes (Calculus, Caries, Gingivitis, Ulcer) | Kaggle (`singh868`) |
| **External** | Panoramic X-Ray (Loki) | 407 (3,077 self + 350 cross purged) | 1,491 shared GT / 3 harmonized classes (Impacted, Caries, Periapical Lesion) | Kaggle (`lokisilvres`) |

> **Note:** Internal splits are strictly cluster-disjoint five-way partitions (train / val_select / unc_train / cal / test): Oral RGB 5,005 / 1,015 / 1,015 / 1,015 / 1,015 and DENTEX 2023 381 / 63 / 77 / 92 / 92. None of the four public archives releases patient IDs, DICOM PixelSpacing, histopathology, or sex/gender metadata.

---

## 🔍 Exact Parameter Budget (2,207 + C) & Dual-Backbone 3-Seed Stability

### Layer-by-Layer Parameter Overhead (d_s = 12, Frozen Stage-1 Unmodified)

| Module | Sub-Layer / Specification | Parameters |
|---|---|---|
| **EquiGatedUQHead (4-edge shared)** | DFL (6→12: 96) + RoI (4→12: 68) + Geo (8→12: 124) + Modality Gate (114) + Context Fusion (72→24: 1,752) + Readout (24→1: 25) + Learnable Floor ψ_fl (1) | **2,180** |
| **PAQ-OOD Gate** (label-free, <0.3 ms) | 5-D Ledoit–Wolf mean μ̂_PAQ (5) + symmetric precision Ω̂_PAQ (15) | **20** |
| **BFGS Calibrator** (decoupled on cal) | Intercept (1) + 6 continuous covariates (6) + C class offsets (C) | **7 + C** |
| **Total Overhead** | Oral RGB (C = 6): 2,213 / DENTEX 2023 (C = 4): 2,211 (5.1× smaller head than 11,186-param Flat-MLP) | **2,207 + C** |

### Dual-Backbone 3-Seed Stability (Seeds {42, 102, 202}, 100× Iso-Area in px²)

| Modality & Backbone | Base uD-ECE | EquiVol uD-ECE ↓ | Size-Prop 100× Area | EquiVol-UQ 100× Area ↓ |
|---|---|---|---|---|
| Oral RGB — YOLO11s | 0.0957 ± 0.0006 | 0.0354 ± 0.0023 | 30,519.9 ± 213.4 | 26,387.8 ± 133.7 |
| Oral RGB — YOLOv8s | 0.0730 ± 0.0103 | 0.0409 ± 0.0045 | 32,705.6 ± 1,676.5 | 29,062.2 ± 1,698.4 |
| DENTEX — YOLO11s | 0.0927 ± 0.0007 | 0.0574 ± 0.0081 | 11,946.8 ± 359.7 | 11,279.6 ± 305.2 |
| DENTEX — YOLOv8s | 0.1265 ± 0.0135 | 0.0637 ± 0.0147 | 11,864.4 ± 265.8 | 11,169.3 ± 405.6 |

---

## 🛠 Implementation Details

Both modalities execute the exact same locked EquiVol-UQ architecture and a priori symmetric loss weighting (μ_vol = w_NLL = 1.00), with modality-specific input resolution and boundary-floor ceilings documented below.

### Unified Training, Calibration & Auditing Configuration

| Category | Oral RGB (C = 6) | DENTEX 2023 (C = 4) |
|---|---|---|
| **Input Resolution & Batch** | 640 × 640 letterbox (pad 114), Stage-1 batch size 16 | 1024 × 1024 letterbox (pad 114), Stage-1 batch size 8 |
| **Frozen Stage-1 Detectors** | YOLO11s & YOLOv8s (seeds {42, 102, 202}), 100 epochs, patience 25, box=7.5, cls=0.5, dfl=1.5, DFL reg_max=16 (shared) | YOLO11s & YOLOv8s (seeds {42, 102, 202}), 100 epochs, patience 25, box=7.5, cls=0.5, dfl=1.5, DFL reg_max=16 (shared) |
| **Single-Pass Decoding & CU-VV** | τ_conf = 0.05, class-wise NMS τ_NMS = 0.55, K_max = 100; GPU CU-VV (IoU ≥ 0.50, η = 0.35, γ = 0.35) (shared) | τ_conf = 0.05, class-wise NMS τ_NMS = 0.55, K_max = 100; GPU CU-VV (IoU ≥ 0.50, η = 0.35, γ = 0.35) (shared) |
| **Stage-2 EquiGatedUQHead** | Full-batch AdamW (lr=2.5e-3, cosine to 0.03 lr, wd=2e-3, 0 WD on gates/floor/bias/LN, 180 epochs, 80/20 cluster split of unc_train) (shared) | Full-batch AdamW (lr=2.5e-3, cosine to 0.03 lr, wd=2e-3, 0 WD on gates/floor/bias/LN, 180 epochs, 80/20 cluster split of unc_train) (shared) |
| **Hybrid IFT-CVaR Objective** | 1:1 prior (μ_vol = 1.00, w_NLL = 1.00), τ_sm = 8.0, 42-step bisection + O(N_tr) IFT (detached τ_q), softplus₆ (shared) | 1:1 prior (μ_vol = 1.00, w_NLL = 1.00), τ_sm = 8.0, 42-step bisection + O(N_tr) IFT (detached τ_q), softplus₆ (shared) |
| **Learnable Boundary Floor σ₀** | σ_max = 5.0 px (ψ_fl,0 = −0.5) → learned σ₀ = 1.92 px | σ_max = 3.0 px (ψ_fl,0 = −0.8) → learned σ₀ = 0.90 px |
| **Pre-Backbone PAQ-OOD** | 5-D GPU NR-IQA (<0.3 ms, 4 × 4 RoIAlign), 20-param Ledoit–Wolf on clean unc_train (pₖ ≥ 0.25), τ_PAQ = Q₀.₉₅, κ = 0.35 (shared) | 5-D GPU NR-IQA (<0.3 ms, 4 × 4 RoIAlign), 20-param Ledoit–Wolf on clean unc_train (pₖ ≥ 0.25), τ_PAQ = Q₀.₉₅, κ = 0.35 (shared) |
| **Decoupled BFGS Calibration** | Antithetic Laplace MC Ê[IoU] (M = 64, seed 42) from clean s^ID_k; BFGS L₂-logistic (λ_cont = 10⁻³, λ_cls = 10⁻²) (shared) | Antithetic Laplace MC Ê[IoU] (M = 64, seed 42) from clean s^ID_k; BFGS L₂-logistic (λ_cont = 10⁻³, λ_cls = 10⁻²) (shared) |
| **Safety, CP-OD & Triage** | α_box = 0.10 (+ {0.05, 0.10, 0.15, 0.20}), α_FNR = 0.20 (n_cal = 1,015), δ = 0.05, Mondrian N_min = 25, 10-pt AURC, Two-Step RAPS | α_box = 0.10 (+ {0.05, 0.10, 0.15, 0.20}), α_FNR = 0.60 (n_cal = 92), δ = 0.05, Mondrian N_min = 25, 10-pt AURC, Two-Step RAPS |
| **Leakage & Statistics** | MD5 + 64-bit DCT pHash (≤ 4) + mean-centered P₅ cosine (≥ 0.95); 5,000-flip cluster permutation, cluster-bootstrap CIs, BH-FDR (shared) | MD5 + 64-bit DCT pHash (≤ 4) + mean-centered P₅ cosine (≥ 0.95); 5,000-flip cluster permutation, cluster-bootstrap CIs, BH-FDR (shared) |

---

## 💻 Environment & Hardware

- **GPU:** NVIDIA Tesla T4 (14.56 GB VRAM, CUDA)
- **OS & Python:** Linux (Kaggle / Google Colab / Ubuntu 20.04+), Python 3.10+
- **Core Stack:** `torch`, `torchvision`, `ultralytics==8.3.199`, `opencv-python-headless`, `scipy`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `pyyaml`, `pillow`

---

## 🔧 Installation & Usage

### Option 1: Run Directly in Kaggle or Google Colab (Recommended)

1. Click any **Open in Colab** or **Open in Kaggle** badge in the Repository Contents table above — or import the `.ipynb` into Kaggle with a **T4 GPU** accelerator enabled.
2. Install dependencies and clone the repository:

```bash
!pip install -q ultralytics==8.3.199 opencv-python-headless scipy scikit-learn pyyaml
!git clone https://github.com/Aliyar4061/EquiVol-UQ.git
%cd EquiVol-UQ
```

3. Attach the corresponding public Kaggle dataset(s) from the Dataset Summary table and run the notebook cells sequentially:
   - **Step 1 (Internal Benchmarks):** `Oral_RGB_EquiVol_v4_Q1_Outputs.ipynb` and `DENTEX_2023_EquiVol_v4_Q1_Outputs.ipynb`
   - **Step 2 (Zero-Retrain CP-OD & Triage):** `EquiVol_OptionB_CPOD_Triage_Outputs.ipynb`
   - **Step 3 (Zero-Shot External Validation & 100-Image Recalibration):** `EquiVol_OptionC_External_Validation_Outputs.ipynb`
   - **Step 4 (Publication Figures & Tables):** `Final Code for high quality images and tables.ipynb`

### Option 2: Run Locally with Jupyter

```bash
git clone https://github.com/Aliyar4061/EquiVol-UQ.git
cd EquiVol-UQ
pip install torch torchvision ultralytics==8.3.199 opencv-python-headless scipy scikit-learn numpy pandas matplotlib pyyaml pillow jupyter
jupyter notebook
```

To inspect or verify all published tables without re-running GPU training, load any archived `*_results*.json` or `*_split_manifest.json` directly or execute `Final Code for high quality images and tables.ipynb`.

---

## 📚 Citation

If you find EquiVol-UQ useful in your research, please cite:

```bibtex
@article{abdian2026equivol,
  title   = {EquiVol: Single-Pass Conformal-Volume Uncertainty Quantification for Frozen Dental Lesion Detectors},
  author  = {Abdian, Ali Zeydi and Golpasandhagh, Leila},
  journal = {Computer Methods and Programs in Biomedicine (Submitted)},
  year    = {2026},
  url     = {https://github.com/Aliyar4061/EquiVol-UQ}
}
```

---

## 📄 License

This repository is released under the **MIT License**. All four underlying public dental imaging datasets remain subject to their respective original licenses.

---

## 🙏 Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for the YOLO11s / YOLOv8s detection framework
- [MICCAI 2023 DENTEX](https://dentex.grand-challenge.org/) challenge organizers
- Kaggle dataset contributors: `faizan729`, `singh868`, `lokisilvres`

---

<p align="center">
  <b>⭐ If you find this work useful, please consider starring the repository! ⭐</b>
</p>
