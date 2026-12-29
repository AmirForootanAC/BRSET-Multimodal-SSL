# Explainable Multimodal Self-Supervised Learning Using Hybrid MoCo-v2 and VICReg for Three-Class Diabetic Retinopathy Classification

[![Python 3.12](https://img.shields.io/badge/Python-3.12.3-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu128-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-1F4E79.svg)](LICENSE)
[![Dataset: BRSET (PhysioNet)](https://img.shields.io/badge/Dataset-BRSET%20(PhysioNet)-2E7D6B.svg)](https://physionet.org/content/brazilian-ophthalmological/1.0.0/)

Official implementation and reproducible evaluation suite for the manuscript:

> **Explainable Multimodal Self-Supervised Learning Using Hybrid MoCo-v2 and VICReg for Three-Class Diabetic Retinopathy Classification**  
> Sayed Amir Hossein Sayed Forootan¹\*, Shokufeh Yaraghi¹\*, Zahra Sarmadi Saeidi²  
> ¹ *Department of Computer Engineering, Faculty of Engineering and Technology, Shahid Ashrafi Esfahani University, Isfahan, Iran*  
> ² *Department of Operation Management and Information Technology, Kharazmi University, Tehran, Iran*  
> \* Equal contribution. Correspondence: `yaraghi.shekofeh@gmail.com`

---

## Overview

Automated diabetic retinopathy (DR) triage from color fundus photographs (CFPs) often relies on heavy supervised vision backbones or million-scale unimodal foundation models while overlooking incomplete pre-examination clinical records. This repository provides a lightweight, leakage-free, two-stage multimodal self-supervised learning (SSL) and explainable artificial intelligence (XAI) benchmark for three-class DR triage (**Normal**, **NPDR**, and **PDR**) on the complete **BRSET** cohort (*N* = 16,266 images from 8,524 unique patients).

All experiments—including Stage 1 label-free multimodal pre-training and all 120 Stage 2 fine-tuning runs—were executed on a **single 4.0 GB VRAM consumer GPU** (NVIDIA GeForce RTX 3050 Laptop GPU) without external pre-training corpora. Because all evaluations are conducted retrospectively within a single public cohort, this repository is presented as a controlled methodological benchmark aligned with **TRIPOD+AI** reporting principles rather than a claim of immediate clinical deployment.

<p align="center">
  <img src="assets/Fig2_Architecture.png" alt="Two-Stage Multimodal SSL and Mask-Aware Gated Residual Architecture" width="100%">
</p>

### Key Methodological Features

* **Leakage-Free Pre-Examination Protocol & Silent-Missingness Audit:** Strictly excludes all post-examination ocular labels (macula, optic disc, vessels, quality) from tabular inputs, enforces zero-overlap patient-disjoint 80%/10%/10% splits stratified jointly by *(maximum patient DR severity × camera device)*, fits feature scalers strictly on observed training values, and recodes device-confounded unrecorded comorbidities (50.6% overall; 97.4% on NIKON NF5050) to explicit missing masks ($m_j = 0$).
* **Stage 1 Label-Free Hybrid MoCo-v2 + Hyperspherical VICReg:** Jointly aligns a compact **ResNet-50** visual encoder and a **mask-aware FT-Transformer** over seven pre-examination variables on unlabeled BRSET training scans (*n* = 13,010) using decoupled general visual ($Q_{\text{img}}$, size 2,048) and observed-history ($Q_{\text{obs}}$, size 1,024) momentum queues, key-to-key tabular false-negative filtering ($\tau_{\text{FN}} = 0.95$), and hyperspherical variance-covariance regularization ($\gamma = 1/\sqrt{256} = 0.0625$) monitored via validation effective rank (`eRank`).
* **Stage 2 Bidirectional Meta-Fusion & Mask-Aware Gated Residual Classification:** Refines aligned embeddings with bounded cross-modal residual modulation and four-head cross-modal attention over 8 visual context tokens, anchored to a direct visual residual branch via a warm-initialized ($\alpha_0 = 0.20$) class-specific gate that cleanly reverts to visual-only inference ($z = z_{\text{vis}}$) whenever all clinical fields are absent (33.52M total trainable parameters; 11.73 ms/image GPU latency).
* **Faithfulness-Verified Multimodal XAI:** Pairs **Multi-Scale LayerCAM** (`layer3` + `layer4`) and **Grad-CAM++**—quantitatively validated via spatial-frequency-matched $16 \times 16$ patch-blur deletion across all 110 DR test eyes—with **Mask-Aware Logit-Space Permutation SHAP** (exact 0.000 attribution for unobserved variables) and relative multimodal residual contribution auditing.

---

## Summary of Benchmark Results on BRSET

All primary metrics are reported on the locked held-out BRSET test partition (*n* = 1,628 eyes; 853 unique patients: 1,518 Normal, 70 NPDR, 40 PDR) under unmodified `Standard_Argmax` inference without test-time augmentation (mean ± SD across five matched seeds: `{7, 42, 99, 123, 2024}`).

### 1. Full-Data (100% Labels) Benchmark & Ablations

| Model | Params (Latency) | Macro-F1 | Macro-AUROC | Macro-AUPRC | 15-bin ECE | PDR F1 | Ref-DR Sens / Spec | PDR → Normal (/40) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multimodal SSL (Proposed)** | 33.52M (11.7 ms) | **0.8036 ± 0.0174** | **0.9824 ± 0.0035** | 0.8641 ± 0.0129 | **0.0112** | **0.7454** | **0.865** / 0.980 | **1.8 ± 0.4** (4.5%) |
| SSL + Simple Concat | 29.25M (8.7 ms) | 0.7971 ± 0.0170 | 0.9812 ± 0.0020 | 0.8539 ± 0.0146 | 0.0135 | 0.7336 | 0.827 / 0.983 | 2.4 ± 1.7 (6.0%) |
| Vanilla ResNet-50 (Unweighted) | 23.51M (5.5 ms) | 0.7968 ± 0.0141 | 0.9780 ± 0.0046 | **0.8684 ± 0.0128** | 0.0145 | 0.7310 | 0.738 / **0.992** | 4.8 ± 1.8 (12.0%) |
| Supervised Multimodal (No SSL) | 33.52M (11.7 ms) | 0.7950 ± 0.0097 | 0.9800 ± 0.0036 | 0.8546 ± 0.0100 | 0.0183 | 0.7239 | 0.840 / 0.982 | 2.8 ± 1.1 (7.0%) |
| Weighted ResNet-50 (Image-Only) | 23.51M (5.5 ms) | 0.7808 ± 0.0267 | 0.9735 ± 0.0043 | 0.8437 ± 0.0115 | 0.0165 | 0.7018 | 0.800 / 0.983 | 3.4 ± 1.8 (8.5%) |
| Tabular-Only FT-Transformer | 0.22M (2.6 ms) | 0.4838 ± 0.0186 | 0.8802 ± 0.0066 | 0.4740 ± 0.0111 | 0.0875 | 0.2183 | 0.569 / 0.933 | 16.4 ± 0.9 (41.0%) |

*Five-seed ensemble Multimodal SSL (100% labels; patient-cluster bootstrap B = 2,000):* Macro-AUROC **0.9859** (95% CI [0.9758, 0.9939]), Macro-AUPRC **0.8871** (95% CI [0.8330, 0.9318]), Macro-F1 **0.7998** (95% CI [0.7354, 0.8550]), 15-bin ECE **0.0101**, Brier **0.0480**.

### 2. Label Efficiency Across 1%–100% Labeled Training Data

<p align="center">
  <img src="assets/Fig3_Label_Efficiency.png" alt="Label Efficiency Curves Across 1% to 100% Training Labels" width="95%">
</p>

| Labeled Data (*n* train) | Multimodal SSL (Macro-F1 / AUROC) | Supervised Multimodal (Macro-F1 / AUROC) | Weighted ResNet-50 (Macro-F1 / AUROC) |
| :---: | :---: | :---: | :---: |
| **1% (130)** | **0.5318 ± 0.0305** / **0.8637** | 0.4954 ± 0.0347 / 0.8153 | 0.4652 ± 0.0220 / 0.7666 |
| **5% (650)** | **0.6068 ± 0.0273** / **0.8958** | 0.5498 ± 0.0401 / 0.8369 | 0.5350 ± 0.0404 / 0.8182 |
| **10% (1,301)** | **0.6528 ± 0.0186** / **0.9176** | 0.6029 ± 0.0277 / 0.9016 | 0.5893 ± 0.0290 / 0.8683 |
| **25% (3,252)** | **0.7387 ± 0.0236** / **0.9567** | 0.6986 ± 0.0150 / 0.9382 | 0.6933 ± 0.0329 / 0.9285 |
| **50% (6,505)** | **0.7793 ± 0.0217** / **0.9702** | 0.7685 ± 0.0118 / 0.9652 | 0.7330 ± 0.0310 / 0.9510 |
| **75% (9,757)** | **0.8105 ± 0.0124** / **0.9770** | 0.7827 ± 0.0189 / 0.9761 | 0.7743 ± 0.0151 / 0.9656 |
| **100% (13,010)** | **0.8036 ± 0.0174** / **0.9824** | 0.7950 ± 0.0097 / 0.9800 | 0.7808 ± 0.0267 / 0.9735 |

### 3. Quantitative Visual Faithfulness & Pre-Training Stability

* **Stage 1 SSL Convergence:** Best validation checkpoint at epoch 17 (early stopping at epoch 37, patience 20), total validation loss **2.3415**, visual `eRank` **141.73**, tabular `eRank` **28.74** (confirming absence of dimensional collapse).
* **16 × 16 Patch-Blur Deletion (all 110 DR test eyes, 0–50% area blurred):** Multi-Scale LayerCAM Deletion AUC **0.4779 ± 0.3022** vs. Grad-CAM++ **0.5000 ± 0.3127** vs. Random Patch Blur **0.6767 ± 0.3002** (Multi-Scale LayerCAM vs. Random Wilcoxon *p* = 1.63 × 10⁻¹¹; Grad-CAM++ vs. Random *p* = 2.75 × 10⁻¹⁰; Multi-Scale LayerCAM vs. Grad-CAM++ *p* = 6.11 × 10⁻⁶).

---

## Repository Structure

```text
BRSET-Multimodal-SSL/
├── src/v5/
│   ├── config_v5.yaml                # Master hyperparameters, paths, and model settings
│   ├── create_split_v5.py            # Patient-disjoint 80/10/10 stratified split builder (DR3 × Camera)
│   ├── dataset_v5.py                 # Silent-missingness correction, leakage checks, train-only scaler
│   ├── models_v5.py                  # Stage 1 SSL base, FT-Transformer, Meta-Fusion, Cross-Attn & Gated Head
│   ├── train_ssl_v5.py               # Stage 1 hybrid MoCo-v2 + hyperspherical VICReg pre-training & eRank audit
│   ├── train_experiment_v5.py        # Stage 2 fine-tuning & baselines across 7 label regimes and 5 seeds
│   ├── evaluate_v5.py                # Multi-seed stats, patient cluster bootstrap, McNemar, stress test & figures
│   ├── xai_v5.py                     # Grad-CAM++, Multi-Scale LayerCAM, patch-blur faithfulness & mask-aware SHAP
│   └── pick_xai_candidates_v5.py     # Utility for auditing representative test cases
├── results/
│   ├── splits/
│   │   └── brset_v5_split_indices.csv # Patient-disjoint split mapping (image_id, split only — PhysioNet compliant)
│   ├── evaluation/                   # Aggregate metric, pairwise, bootstrap, subgroup, gate & stress-test CSVs
│   ├── ssl_pretrain/                 # Stage 1 epoch-wise convergence & eRank history (ssl_v5_history.csv)
│   └── xai/                          # Faithfulness AUC, mask-aware SHAP importance & selected-case CSVs
├── assets/                           # Preview figures for README documentation
├── requirements.txt                  # Python dependencies
├── LICENSE                           # MIT License (code only)
└── README.md
```

---

## Environment & Installation

The published experiments were verified on **Linux WSL2 (`x86_64`)** with an **NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM)** using Python `3.12.3`, PyTorch `2.11.0+cu128`, `torchvision 0.26.0+cu128`, CUDA `12.8`, NumPy `2.5.4`, pandas `3.1.0`, scikit-learn `1.9.1`, SciPy `1.18.1`, Matplotlib `3.11.2`, and SHAP `0.54.1`.

```bash
git clone https://github.com/AmirForootanAC/BRSET-Multimodal-SSL.git
cd BRSET-Multimodal-SSL

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(Adjust the PyTorch CUDA index URL in `requirements.txt` if your local CUDA toolkit differs from `cu128`.)*

---

## Dataset Access & PhysioNet Compliance

In accordance with the **PhysioNet Credentialed Health Data Use Agreement (DUA)**, raw BRSET retinal photographs and raw clinical metadata tables are **not redistributed** in this repository.

1. Request credentialed access and download **BRSET v1.0.0** from PhysioNet:  
   https://physionet.org/content/brazilian-ophthalmological/1.0.0/
2. Place the downloaded files into `data/raw/` so that the directory layout matches `src/v5/config_v5.yaml`:
   ```text
   data/raw/
   ├── labels_brset.csv
   └── images/
       ├── img00001.jpg
       └── ... (16,266 fundus images)
   ```
3. To verify exact split reproducibility without sharing raw clinical fields, `results/splits/brset_v5_split_indices.csv` provides the exact `(image_id, split)` assignment produced by `src/v5/create_split_v5.py` (seed 42).

---

## Reproducing All Experiments

Run all commands from the repository root (`BRSET-Multimodal-SSL/`):

### Step 1 — Patient-Disjoint Stratified Splitting (80 / 10 / 10)
```bash
python src/v5/create_split_v5.py
```
Generates `data/raw/labels_brset_patient_split_v5.csv` with programmatic verification of zero patient overlap across Train (6,819 patients / 13,010 images), Validation (852 / 1,628), and Test (853 / 1,628).

### Step 2 — Stage 1 Label-Free Multimodal SSL Pre-Training
```bash
python src/v5/train_ssl_v5.py
```
Builds the deterministic `uint8` `224 × 224` memory-mapped image cache (`data/processed/brset_224_uint8.npy`) on first run and trains the hybrid MoCo-v2 + hyperspherical VICReg base encoder strictly on the unlabeled training split.

### Step 3 — Stage 2 Label-Efficiency & Ablation Benchmark (120 Runs)
Train a single configuration:
```bash
python src/v5/train_experiment_v5.py --model_type ssl_v5 --label_percent 100 --seed 42
```
Valid `--model_type` options: `ssl_v5`, `sup_mm`, `weighted_rn50`, `ssl_concat`, `vanilla_rn50`, `tab_only`.

Reproduce the full 120-run benchmark matrix (7 regimes × 3 primary models × 5 seeds + 3 full-data ablations × 5 seeds):
```bash
# Primary 3 models across 7 label regimes (105 runs)
for model in ssl_v5 sup_mm weighted_rn50; do
  for pct in 1 5 10 25 50 75 100; do
    for seed in 7 42 99 123 2024; do
      python src/v5/train_experiment_v5.py --model_type "$model" --label_percent "$pct" --seed "$seed"
    done
  done
done

# 100%-label ablations (15 runs)
for model in ssl_concat vanilla_rn50 tab_only; do
  for seed in 7 42 99 123 2024; do
    python src/v5/train_experiment_v5.py --model_type "$model" --label_percent 100 --seed "$seed"
  done
done
```

### Step 4 — Statistical Evaluation, Missing-Modality Stress Test & Figures
```bash
# Full evaluation (multi-seed stats, B=2,000 patient cluster bootstrap, McNemar, stress test & figures)
python src/v5/evaluate_v5.py --n_boot 2000

# Fast re-plotting from saved CSVs and prediction .npz files
python src/v5/evaluate_v5.py --plots_only
```

### Step 5 — Multimodal Explainability (XAI) & Quantitative Patch-Blur Faithfulness
```bash
# Full visual XAI (Grad-CAM++ & Multi-Scale LayerCAM), 16x16 patch-blur deletion, and mask-aware SHAP
python src/v5/xai_v5.py --seed 42 --label_percent 100

# Fast figure regeneration from cached SHAP & faithfulness arrays
python src/v5/xai_v5.py --seed 42 --label_percent 100 --replot_only
```

---

## Citation

If you use this codebase or benchmark protocol in your research, please cite our manuscript and the original BRSET dataset publication:

```bibtex
@article{sayedforootan2026brset_mmssl,
  title   = {Explainable Multimodal Self-Supervised Learning Using Hybrid MoCo-v2 and VICReg for Three-Class Diabetic Retinopathy Classification},
  author  = {Sayed Forootan, Sayed Amir Hossein and Yaraghi, Shokufeh and Sarmadi Saeidi, Zahra},
  journal = {Manuscript under review},
  year    = {2026},
  url     = {https://github.com/AmirForootanAC/BRSET-Multimodal-SSL}
}

@article{nakayama2024brset,
  title   = {BRSET: A Brazilian Multilabel Ophthalmological Dataset of Retina Fundus Photos},
  author  = {Nakayama, Luis Filipe and Restrepo, David and Matos, Jo{\~a}o and Ribeiro, Lucas Zago and Malerbi, Fernando Korn and Celi, Leo Anthony and Regatieri, Caio Saito},
  journal = {PLOS Digital Health},
  volume  = {3},
  number  = {7},
  pages   = {e0000454},
  year    = {2024},
  doi     = {10.1371/journal.pdig.0000454}
}
```

---

## License & Data Governance

* **Source Code:** Released under the [MIT License](LICENSE).
* **BRSET Dataset:** Governed exclusively by the [PhysioNet Credentialed Health Data License / DUA](https://physionet.org/content/brazilian-ophthalmological/1.0.0/). Users must obtain independent credentialed access from PhysioNet before running any data preprocessing or training scripts.