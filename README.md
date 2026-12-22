🦷 EquiVol-UQ

Single-Pass Conformal-Volume Uncertainty Quantification for Frozen Dental Lesion Detectors

   

A single-pass, plug-and-play post-hoc uncertainty quantification, pre-backbone shift-protection, and human-in-the-loop clinical triage wrapper for frozen Distribution Focal Loss (DFL) dental lesion detectors (YOLO11s / YOLOv8s), evaluated across intraoral photography, panoramic radiography, and strictly deduplicated cross-domain external cohorts.

📝 Abstract

Background and Objectives: Deep object detectors achieve strong dental screening accuracy, yet deterministic bounding boxes and uncalibrated confidence scores omit directional boundary ambiguity, risk-controlled sensitivity, and acquisition shifts. Existing uncertainty quantification (UQ) methods require costly multi-pass inference, retrain regulatory-frozen backbones, apply conservative coordinate-wise bounds, or lose exposure sensitivity after batch normalization (BatchNorm).

Methods: EquiVol (EquiVol-UQ) is a single-pass post-hoc wrapper attaching to frozen DFL detectors with only 2,211--2,213 extra parameters ($2{,}207 + C$). It integrates:

Zero-duplicate-convolution GPU feature hooking and vectorized Cluster Uncertainty-Weighted Variance Voting (CU-VV);

A 2,180-parameter four-edge equivariant modality-gated head (EquiGatedUQHead) trained via hybrid Laplace negative log-likelihood (NLL) and Implicitly Differentiated Conformal-Volume (IFT-CVaR) optimization with a learnable physical boundary floor;

A label-free 20-parameter pre-backbone Pixel Acquisition-Quality OOD gate (PAQ-OOD, $<0.3\text{ ms}$, zero OOD training data);

Strictly decoupled antithetic expected-IoU calibration supporting Conformal Risk Control (CRC), monotone-prefix Risk-Controlling Prediction Sets (RCPS), shift-free Mondrian enclosures, multi-level $\alpha$ sweeps, and orthogonal two-axis specialist deferral.

Six UQ baselines and 14 controlled ablations are compared via cluster-paired permutation tests (5,000 flips), cluster-bootstrap confidence intervals, and Benjamini--Hochberg FDR adjustment.

🔑 Key Findings

Internal Benchmarks & Conformal Efficiency

Metric

Intraoral RGB (Oral RGB, $640^2$)

Panoramic X-Ray (DENTEX 2023, $1024^2$)

mAP@50 (Base $\to$ EquiVol-UQ)

0.6452 $\to$ 0.6466 (95% CI $[-0.0014, +0.0028]$)

0.4676 $\to$ 0.4666 (95% CI $[-0.0043, +0.0059]$)

Precision / Sensitivity ($\tilde{p}_k \ge 0.45$; $\lambda = 0$ Recall)

0.728 / 0.603 (Screening recall 86.3%)

0.645 / 0.465 (Screening recall 61.2%; Impacted 88.5%)

uD-ECE (Base $\to$ EquiVol-UQ)

0.0958 $\to$ 0.0378 ($-60.5\%$)

0.0924 $\to$ 0.0657 ($-28.9\%$)

MD-ECE (Base / Box-TS $\to$ EquiVol-UQ)

0.1011 / 0.0562 $\to$ 0.0596 ($-41.0\%$ vs. Base)

0.1433 / 0.1370 $\to$ 0.1045 ($-23.7\%$ vs. Box-TS)

$100\times$ Iso-Area ($\text{px}^2$, Target 90%)

26,234.4 ($-13.40\%$ Size-Prop; $-25.27\%$ Ens.)

11,099.9 ($-6.47\%$ Size-Prop; $-22.24\%$ Ens.)

$100\times$ Outer-Box IoU (vs. Unscaled Bonf.)

48.17% (1-split paired $+8.32\text{ pp}$, $p < 0.0002$)

57.92% (1-split paired $+7.24\text{ pp}$, $p < 0.0002$)

Directional Anisotropy ($\bar{s}_y/\bar{s}_x$ vs. True $\bar{r}_y/\bar{r}_x$)

1.150 vs. 1.137 ($-5.68\%$ vs. Iso., $p < 0.0002$)

1.501 vs. 1.493 ($-10.00\%$ vs. Iso., $p < 0.0002$)

Size-Tertile Coverage Spread ($100\times$)

3.58 pp ($2.48\times$ tighter than Flat-MLP (11.2K NLL) 8.89 pp)

1.60 pp (Smallest across Table 7)

RCPS-EB / RCPS-Hoeff Violation Rate ($100\times$)

0.0000 (Shared-Cal & Split-Cal, $\alpha_{\mathrm{FNR}} = 0.20$)

0.0000 (Shared-Cal & Split-Cal, $\alpha_{\mathrm{FNR}} = 0.60$)

20% Deferral Drop (Loc. Deficit / Alert FDR)

$+7.8\%$ (Raw $+6.0\%$) / $+28.5\%$

$+7.8\%$ (Raw fails $-1.8\%$) / $+17.2\%$

Single-Pass GPU Latency (Tesla T4) / Extra Params

25.45 ms ($2.95\times$--$4.16\times$ faster) / 2,213

40.83 ms ($2.79\times$--$4.69\times$ faster) / 2,211

Directional Physics & Size-Tertile Fairness

Reproduces true vertical-to-horizontal residual anisotropy within 0.5%--1.1% (5.7%--10.0% tighter than identical-capacity isotropic heads, $p < 0.0002$).

Cuts large-lesion coverage disparity $2.48\times$ versus the 11.2K-parameter Flat-MLP (11.2K NLL) baseline on Oral RGB (3.58 pp vs. 8.89 pp), reaching a 1.60 pp spread on DENTEX 2023.

Certified Risk Control & Two-Axis Clinical Triage

Monotone-prefix RCPS-EB and RCPS-Hoeff achieve exact 0.0000 empirical violation rates across $100\times$ Shared-Cal and Split-Cal Zero-Reuse re-splits.

Deferring the top 20% most uncertain detections reduces localization deficit by 7.8% on both modalities (where raw YOLO scores fail on radiographs: $-1.8\%$, worse than random) and lowers alert false-discovery rate (FDR) by 17.2%--28.5%.

Real Cross-Domain External Validation & 100-Image Hospital Adaptation

Shift / External Audit

PAQ-OOD AUROC [95% CI]

Zero-Shot Cov (No-PAQ $\to$ PAQ)

Key Takeaway

Oral RGB: Optical / Light Shifts

0.750--0.966

0.881--0.887 $\to$ 0.892--0.902

Rescues coverage even when Glare halves mAP@50

Oral RGB: Secondary JPEG Noise

0.440 [0.417, 0.462]

0.880 $\to$ 0.877

Transparent operational boundary on pre-compressed web RGB

DENTEX: 4 Radiographic Shifts

0.945--0.996

$+1.66$ to $+6.75\text{ pp}$ rescue

All 4 PNG radiographic corruptions cleanly flagged (0 OOD data)

Ext. Oral RGB (Singh, $N = 1{,}021$)

0.621 [0.610, 0.631]

0.8053 $\to$ 0.8016 (Outer IoU 42.12%)

100-img scalar recalibration $\to$ 0.9162 cov ($-4.57\%$ vs. Size-Prop)

Ext. Panoramic (Loki, $N = 407$)

0.991 [0.985, 0.995]

0.3623 $\to$ 0.5782 ($+21.59\text{ pp}$)

$-25.8\%$ Interval Score; 100-img recal $\to$ 0.9080 cov ($-6.84\%$ vs. Size-Prop)

🚀 Key Features

✅ Frozen Single-Pass Plug-and-Play Wrapper -- Attaches to regulatory-locked YOLO11s or YOLOv8s backbones via non-invasive forward hooks ({P3, P4, P5}, cv2/cv3) with zero duplicate head convolutions and only $2{,}207 + C$ extra parameters.

✅ Edge-Equivariant EquiGatedUQHead + IFT-CVaR Training -- Four-edge weight sharing (2,180 parameters, $5.1\times$ smaller than non-equivariant Flat-MLP (11.2K NLL)) with modality gating across DFL, $P_3/P_4$ RoI, and edge-aligned geometry streams, trained via exact 42-step Rockafellar--Uryasev bisection and $O(N_{\mathrm{tr}})$ implicit-function gradients (under detached $\tau_q$).

✅ Label-Free Pre-Backbone PAQ-OOD Gate ($<0.3\text{ ms}$) -- Extracts five spatial no-reference image quality cues ahead of BatchNorm and fits a 20-parameter Ledoit--Wolf ellipse strictly on clean unc_train patches (zero OOD training data).

✅ Three-Stage Anti-Leakage Auditing -- Exact MD5, 64-bit DCT perceptual hashing ($\le 4$), and mean-centered $P_5$ cosine clustering ($\ge 0.95$) enforced across all five internal splits (train, val_select, unc_train, cal, test) and both external cohorts.

✅ Decoupled Calibration, Safety & Zero-Retrain Multi-$\alpha$ Triage -- Antithetic Laplace Monte Carlo $\widehat{\mathbb{E}}[\mathrm{IoU}]$ ($M = 64$) + convex BFGS $L_2$-logistic calibration decoupled from PAQ-OOD, paired with CRC, monotone-prefix RCPS, shift-free Mondrian boxes, $\alpha \in \{0.05, 0.10, 0.15, 0.20\}$ sweeps, two-axis deferral, and deterministic Two-Step RAPS.

✅ Zero-Weight-Update External Adaptation -- Supports 100-image scalar quantile recalibration for rapid cross-scanner hospital deployment without retraining Stage-1 or Stage-2 weights (recommended alongside lightweight logistic intercept adjustment for site prevalence).

✅ Cluster-Aware Statistical Rigor -- Exact 5,000-flip cluster-paired permutation tests on shared matched TPs, 95% cluster-bootstrap CIs, paired Cohen's $d$, Benjamini--Hochberg FDR, and dual-backbone 3-seed stability.

📂 Repository Contents

Executable Notebooks (Colab, Kaggle & Jupyter Ready)

💡 Tip: Click the Open in Colab or Open in Kaggle badge below to launch the notebook directly in the cloud -- no local setup required.

Pipeline Stage

Notebook

Quick Launch

Internal -- Intraoral RGB

Oral_RGB_EquiVol_v4_Q1_Outputs.ipynb

 

Internal -- Panoramic X-Ray

DENTEX_2023_EquiVol_v4_Q1_Outputs.ipynb

 

CP-OD & Clinical Triage

EquiVol_OptionB_CPOD_Triage_Outputs.ipynb

 

External Validation

EquiVol_OptionC_External_Validation_Outputs.ipynb

 

Publication Figures & Tables

Final Code for high quality images and tables.ipynb

 

<details> <summary><b>📋 Detailed Scope & Experiments Covered (click to expand)</b></summary> <br>

Pipeline Stage

Scope & Experiments Covered

Internal -- Intraoral RGB

3-stage dedup (9,065 imgs), Stage-1 YOLO11s/YOLOv8s (3 seeds), 6 baselines, 14 ablations, anisotropy, size tertiles, CRC/RCPS/Mondrian, 4 synthetic RGB corruptions, t-SNE, cluster tests

Internal -- Panoramic X-Ray

3-stage dedup (705 scans), Stage-1 YOLO11s/YOLOv8s (3 seeds), 6 baselines, 14 ablations, anisotropy, size tertiles, CRC/RCPS/Mondrian, 4 radiographic corruptions, t-SNE, cluster tests

CP-OD & Clinical Triage

Zero-retrain post-hoc audit on both modalities: Bonferroni ($\alpha/4$) vs. Joint $L_\infty$, Outer-Box IoU, Interval Score, $\mathrm{Recov.@}\tau$, multi-$\alpha \in \{0.05, 0.10, 0.15, 0.20\}$ sweep, two-axis deferral, Two-Step RAPS

External Validation

3-stage cross-dataset deduplication, zero-shot external evaluation on Singh ($N = 1{,}021$) and Loki ($N = 407$), real-domain PAQ-OOD shift audit, external deferral, and 100-image scalar recalibration

Publication Figures & Tables

Reproduces camera-ready 300-DPI figures (Figure_1--Figure_2, Figure_4--Figure_11, and Figs. S1--S10; Fig. 3 is embedded vector TikZ) and formatted LaTeX tables directly from archived JSON outputs

</details>

Archived JSON Results, Split Manifests & Configuration Files

File

Contents

oral_rgb_split_manifest.json

Exact five-way cluster-disjoint split assignments (5,005 / 1,015 x 4) and MD5 digests for Oral RGB (9,065 unique images)

dentex_split_manifest.json

Exact five-way cluster-disjoint split assignments (381 / 63 / 77 / 92 / 92) and MD5 digests for DENTEX 2023 (705 scans)

oral_equivol_v4_master_results.json

Complete internal Oral RGB metrics (baselines, 14 ablations, 15 permutation tests, 3-seed stability, anisotropy, tertiles, safety, corruptions, taxonomy)

dentex_equivol_v4_master_results.json

Complete internal DENTEX 2023 metrics (baselines, 14 ablations, 15 permutation tests, 3-seed stability, anisotropy, tertiles, safety, corruptions, taxonomy)

oral_equivol_v4_hardware_and_config.json

Locked Oral RGB software versions, GPU environment, and training/calibration hyperparameters

dentex_equivol_v4_hardware_and_config.json

Locked DENTEX 2023 software versions, GPU environment, and training/calibration hyperparameters

option_b_results_oral.json

Oral RGB post-hoc CP-OD (Bonferroni vs. Joint), multi-$\alpha$ sweep, selective deferral AURC, and Two-Step RAPS metrics

option_b_results_dentex.json

DENTEX 2023 post-hoc CP-OD (Bonferroni vs. Joint), multi-$\alpha$ sweep, selective deferral AURC, and Two-Step RAPS metrics

option_c_external_results_oral.json

Zero-shot external validation (Oral RGB $\to$ Singh, $N = 1{,}021$), 3-stage provenance counts, PAQ-OOD AUROC, and 100-image recalibration outputs

option_c_external_results_dentex.json

Zero-shot external validation (DENTEX 2023 $\to$ Loki, $N = 407$), 3-stage provenance counts, PAQ-OOD AUROC, and 100-image recalibration outputs

paq_ood_gate_params.json

Fitted label-free 20-parameter Ledoit--Wolf pre-backbone PAQ-OOD gate statistics ($\hat{\boldsymbol{\mu}}_{\mathrm{PAQ}}$, $\hat{\boldsymbol{\Omega}}_{\mathrm{PAQ}}$, $\tau_{\mathrm{PAQ}}$, $\Delta_{\mathrm{PAQ}}$)

Reproducibility Note: Large binary model checkpoints (.pt) are excluded from the main git tree to respect GitHub file-size limits and can be regenerated deterministically from the exact split manifests, locked configuration files, and fixed seeds {42, 102, 202} in the notebooks above. All numerical metrics reported across the 11 main tables, 11 main figures, 21 supplementary tables, and 10 supplementary figures are directly verifiable from the archived JSON files in this repository.

📊 Dataset Summary

All four underlying repositories are public, retrospective, fully de-identified dental imaging archives:

Role

Modality

Retained Images (Clusters)

Instances & Taxonomy

Public Source

Internal

Intraoral RGB (Oral RGB)

9,065 (8,597) (14,855 dups purged)

50,375 boxes / 6 classes: Calculus, Caries, Gingivitis, Hypodontia, Tooth Discoloration, Ulcer

Kaggle (faizan729)

Internal

Panoramic X-Ray (DENTEX 2023)

705 (705)

3,529 boxes / 4 classes ($13.9:1$): Impacted, Caries, Periapical Lesion, Deep Caries

MICCAI 2023 DENTEX

External

Intraoral RGB (Singh)

1,021 (244 self + 794 cross purged)

4,084 shared GT / 4 shared classes (Calculus, Caries, Gingivitis, Ulcer)

Kaggle (singh868)

External

Panoramic X-Ray (Loki)

407 (3,077 self + 350 cross purged)

1,491 shared GT / 3 harmonized classes (Impacted, Caries, Periapical Lesion)

Kaggle (lokisilvres)

Note: Internal splits are strictly cluster-disjoint five-way partitions (train / val_select / unc_train / cal / test): Oral RGB 5,005 / 1,015 / 1,015 / 1,015 / 1,015 and DENTEX 2023 381 / 63 / 77 / 92 / 92. None of the four public archives releases patient IDs, DICOM PixelSpacing, histopathology, or sex/gender metadata.

Module

Sub-Layer / Specification

Parameters

EquiGatedUQHead (4-edge shared)

DFL ($6 \to 12$: 96) + RoI ($4 \to 12$: 68) + Geo ($8 \to 12$: 124) + Modality Gate (114) + Context Fusion ($72 \to 24$: 1,752) + Readout ($24 \to 1$: 25) + Learnable Floor $\psi_{\mathrm{fl}}$ (1)

2,180

PAQ-OOD Gate (label-free, $<0.3\text{ ms}$)

5-D Ledoit--Wolf mean $\hat{\boldsymbol{\mu}}_{\mathrm{PAQ}}$ (5) + symmetric precision $\hat{\boldsymbol{\Omega}}_{\mathrm{PAQ}}$ (15)

20

BFGS Calibrator (decoupled on cal)

Intercept (1) + 6 continuous covariates (6) + $C$ class offsets ($C$)

$7 + C$

Total Overhead

Oral RGB ($C = 6$): 2,213 / DENTEX 2023 ($C = 4$): 2,211 ($5.1\times$ smaller head than 11,186-param Flat-MLP)

$2{,}207 + C$

Modality & Backbone

Base uD-ECE

EquiVol uD-ECE $\downarrow$

Size-Prop $100\times$ Area

EquiVol-UQ $100\times$ Area $\downarrow$

Oral RGB -- YOLO11s

$0.0957 \pm 0.0006$

$0.0354 \pm 0.0023$

$30{,}519.9 \pm 213.4$

$26{,}387.8 \pm 133.7$

Oral RGB -- YOLOv8s

$0.0730 \pm 0.0103$

$0.0409 \pm 0.0045$

$32{,}705.6 \pm 1{,}676.5$

$29{,}062.2 \pm 1{,}698.4$

DENTEX -- YOLO11s

$0.0927 \pm 0.0007$

$0.0574 \pm 0.0081$

$11{,}946.8 \pm 359.7$

$11{,}279.6 \pm 305.2$

DENTEX -- YOLOv8s

$0.1265 \pm 0.0135$

$0.0637 \pm 0.0147$

$11{,}864.4 \pm 265.8$

$11{,}169.3 \pm 405.6$

🛠 Implementation Details

Both modalities execute the exact same locked EquiVol-UQ architecture and a priori symmetric loss weighting ($\mu_{\mathrm{vol}} = w_{\mathrm{NLL}} = 1.00$), with modality-specific input resolution and boundary-floor ceilings documented below.

Unified Training, Calibration & Auditing Configuration

Category

Oral RGB ($C = 6$)

DENTEX 2023 ($C = 4$)

Input Resolution & Batch

$640 \times 640$ letterbox (pad 114), Stage-1 batch size 16

$1024 \times 1024$ letterbox (pad 114), Stage-1 batch size 8

Frozen Stage-1 Detectors

YOLO11s & YOLOv8s (seeds {42, 102, 202}), 100 epochs, patience 25, box=7.5, cls=0.5, dfl=1.5, DFL reg_max=16 (shared)

YOLO11s & YOLOv8s (seeds {42, 102, 202}), 100 epochs, patience 25, box=7.5, cls=0.5, dfl=1.5, DFL reg_max=16 (shared)

Single-Pass Decoding & CU-VV

$\tau_{\mathrm{conf}} = 0.05$, class-wise NMS $\tau_{\mathrm{NMS}} = 0.55$, $K_{\max} = 100$; GPU CU-VV ($\mathrm{IoU} \ge 0.50$, $\eta = 0.35$, $\gamma = 0.35$) (shared)

$\tau_{\mathrm{conf}} = 0.05$, class-wise NMS $\tau_{\mathrm{NMS}} = 0.55$, $K_{\max} = 100$; GPU CU-VV ($\mathrm{IoU} \ge 0.50$, $\eta = 0.35$, $\gamma = 0.35$) (shared)

Stage-2 EquiGatedUQHead

Full-batch AdamW (lr=2.5e-3, cosine to 0.03 lr, wd=2e-3, 0 WD on gates/floor/bias/LN, 180 epochs, 80/20 cluster split of unc_train) (shared)

Full-batch AdamW (lr=2.5e-3, cosine to 0.03 lr, wd=2e-3, 0 WD on gates/floor/bias/LN, 180 epochs, 80/20 cluster split of unc_train) (shared)

Hybrid IFT-CVaR Objective

1:1 prior ($\mu_{\mathrm{vol}} = 1.00$, $w_{\mathrm{NLL}} = 1.00$), $\tau_{\mathrm{sm}} = 8.0$, 42-step bisection + $O(N_{\mathrm{tr}})$ IFT (detached $\tau_q$), $\mathrm{softplus}_6$ (shared)

1:1 prior ($\mu_{\mathrm{vol}} = 1.00$, $w_{\mathrm{NLL}} = 1.00$), $\tau_{\mathrm{sm}} = 8.0$, 42-step bisection + $O(N_{\mathrm{tr}})$ IFT (detached $\tau_q$), $\mathrm{softplus}_6$ (shared)

Learnable Boundary Floor $\sigma_0$

$\sigma_{\max} = 5.0\text{ px}$ ($\psi_{\mathrm{fl},0} = -0.5$) $\to$ learned $\sigma_0 = 1.92\text{ px}$

$\sigma_{\max} = 3.0\text{ px}$ ($\psi_{\mathrm{fl},0} = -0.8$) $\to$ learned $\sigma_0 = 0.90\text{ px}$

Pre-Backbone PAQ-OOD

5-D GPU NR-IQA ($<0.3\text{ ms}$, $4 \times 4$ RoIAlign), 20-param Ledoit--Wolf on clean unc_train ($p_k \ge 0.25$), $\tau_{\mathrm{PAQ}} = Q_{0.95}$, $\kappa = 0.35$ (shared)

5-D GPU NR-IQA ($<0.3\text{ ms}$, $4 \times 4$ RoIAlign), 20-param Ledoit--Wolf on clean unc_train ($p_k \ge 0.25$), $\tau_{\mathrm{PAQ}} = Q_{0.95}$, $\kappa = 0.35$ (shared)

Decoupled BFGS Calibration

Antithetic Laplace MC $\widehat{\mathbb{E}}[\mathrm{IoU}]$ ($M = 64$, seed 42) from clean $\mathbf{s}^{\mathrm{ID}}_k$; BFGS $L_2$-logistic ($\lambda_{\mathrm{cont}} = 10^{-3}$, $\lambda_{\mathrm{cls}} = 10^{-2}$) (shared)

Antithetic Laplace MC $\widehat{\mathbb{E}}[\mathrm{IoU}]$ ($M = 64$, seed 42) from clean $\mathbf{s}^{\mathrm{ID}}_k$; BFGS $L_2$-logistic ($\lambda_{\mathrm{cont}} = 10^{-3}$, $\lambda_{\mathrm{cls}} = 10^{-2}$) (shared)

Safety, CP-OD & Triage

$\alpha_{\mathrm{box}} = 0.10$ (+ $\{0.05, 0.10, 0.15, 0.20\}$), $\alpha_{\mathrm{FNR}} = 0.20$ ($n_{\mathrm{cal}} = 1{,}015$), $\delta = 0.05$, Mondrian $N_{\min} = 25$, 10-pt AURC, Two-Step RAPS

$\alpha_{\mathrm{box}} = 0.10$ (+ $\{0.05, 0.10, 0.15, 0.20\}$), $\alpha_{\mathrm{FNR}} = 0.60$ ($n_{\mathrm{cal}} = 92$), $\delta = 0.05$, Mondrian $N_{\min} = 25$, 10-pt AURC, Two-Step RAPS

Leakage & Statistics

MD5 + 64-bit DCT pHash ($\le 4$) + mean-centered $P_5$ cosine ($\ge 0.95$); 5,000-flip cluster permutation, cluster-bootstrap CIs, BH-FDR (shared)

MD5 + 64-bit DCT pHash ($\le 4$) + mean-centered $P_5$ cosine ($\ge 0.95$); 5,000-flip cluster permutation, cluster-bootstrap CIs, BH-FDR (shared)

💻 Environment & Hardware

GPU: NVIDIA Tesla T4 (14.56 GB VRAM, CUDA)

OS & Python: Linux (Kaggle / Google Colab / Ubuntu 20.04+), Python 3.10+

Core Stack: torch, torchvision, ultralytics==8.3.199, opencv-python-headless, scipy, scikit-learn, numpy, pandas, matplotlib, pyyaml, pillow

🔧 Installation & Usage

Option 1: Run Directly in Kaggle or Google Colab (Recommended)

Click any Open in Colab or Open in Kaggle badge in the Repository Contents table above -- or import the .ipynb into Kaggle with a T4 GPU accelerator enabled.

Install dependencies and clone the repository:

!pip install -q ultralytics==8.3.199 opencv-python-headless scipy scikit-learn pyyaml
!git clone https://github.com/Aliyar4061/EquiVol-UQ.git
%cd EquiVol-UQ

Attach the corresponding public Kaggle dataset(s) from the Dataset Summary table and run the notebook cells sequentially:

Step 1 (Internal Benchmarks): Oral_RGB_EquiVol_v4_Q1_Outputs.ipynb and DENTEX_2023_EquiVol_v4_Q1_Outputs.ipynb

Step 2 (Zero-Retrain CP-OD & Triage): EquiVol_OptionB_CPOD_Triage_Outputs.ipynb

Step 3 (Zero-Shot External Validation & 100-Image Recalibration): EquiVol_OptionC_External_Validation_Outputs.ipynb

Step 4 (Publication Figures & Tables): Final Code for high quality images and tables.ipynb

Option 2: Run Locally with Jupyter

git clone https://github.com/Aliyar4061/EquiVol-UQ.git
cd EquiVol-UQ
pip install torch torchvision ultralytics==8.3.199 opencv-python-headless scipy scikit-learn numpy pandas matplotlib pyyaml pillow jupyter
jupyter notebook

To inspect or verify all published tables without re-running GPU training, load any archived *_results*.json or *_split_manifest.json directly or execute Final Code for high quality images and tables.ipynb.

📚 Citation

If you find EquiVol-UQ useful in your research, please cite:

@article{abdian2026equivol,
  title   = {EquiVol: Single-Pass Conformal-Volume Uncertainty Quantification for Frozen Dental Lesion Detectors},
  author  = {Abdian, Ali Zeydi and Golpasandhagh, Leila},
  journal = {Computer Methods and Programs in Biomedicine (Submitted)},
  year    = {2026},
  url     = {https://github.com/Aliyar4061/EquiVol-UQ}
}

📄 License

This repository is released under the MIT License. All four underlying public dental imaging datasets remain subject to their respective original licenses.

🙏 Acknowledgments

Ultralytics for the YOLO11s / YOLOv8s detection framework

MICCAI 2023 DENTEX challenge organizers

Kaggle dataset contributors: faizan729, singh868, lokisilvres

<p align="center"> <b>⭐ If you find this work useful, please consider starring the repository! ⭐</b> </p>
