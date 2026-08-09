# The Segmentation Gap in Industrial Anomaly Detection: A Halo-Plateau Diagnosis

This repository contains the code to reproduce all experiments from:

> **Hu Xiaojun.** "The Segmentation Gap in Industrial Anomaly Detection: A Halo-Plateau Diagnosis." *Pattern Recognition Letters* (under review).

## Overview

Industrial anomaly detection (IAD) models routinely achieve pixel-level AUROC above 0.95, yet their actual segmentation quality (pixel-level F1) is far lower. We call this discrepancy the **segmentation gap**:

```
gap = P-AUROC − P-F1_max
```

We measure the gap across **5 benchmarks (225 categories)** and **3 method families** (feature-embedding, reconstruction, distillation), finding it is universally large (macro +0.43 to +0.66). We then diagnose two structural causes:

1. **Halo**: a high-energy band surrounding each defect (energy ratio 0.89 ± 0.09 of the defect's own), a consequence of the flat *plateau*-like defect response (p99/p50 ≈ 1.60).
2. **Heavy-tailed background**: the background distribution's upper tail (p99.9) reaches 83% of the defect median.

## Quick Start

```bash
# 1. Clone
git clone https://github.com/<user>/segmentation-gap-iad.git
cd segmentation-gap-iad

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download datasets (see DATA.md)
#    Place them under data/ as specified in DATA.md

# 4. Run PatchCore inference on MVTec AD
python src/patchcore_infer.py --dataset mvtec --root data/mvtec --out_base outputs

# 5. Evaluate
python src/eval_seg.py --in_dir outputs/mvtec

# 6. Compute halo metrics for all 225 categories
python src/halo_225.py

# 7. Verify all numbers match the paper
python src/consistency_check.py
```

## Repository Structure

```
segmentation-gap-iad/
├── README.md                   # This file
├── DATA.md                     # Dataset download and placement guide
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
├── numbers.json                # Single source of truth for all paper numbers
│
├── src/                        # All reproducible scripts
│   ├── patchcore_infer.py      # PatchCore inference (5 datasets, WRN-50/R18)
│   ├── eval_seg.py             # Core evaluator: P-AUROC / P-F1max / gap
│   ├── dump_dinomaly_mvtec.py  # Dinomaly training + inference (MVTec AD)
│   ├── dump_dinomaly_visa.py   # Dinomaly transfer evaluation (VisA)
│   ├── efficientad_run.py      # EfficientAD inference (anomalib)
│   ├── efficientad_direct.py   # EfficientAD direct training loop (100 epochs)
│   │
│   ├── halo_225.py             # 225-category halo distribution + histogram figure
│   ├── recompute_plateau.py    # Full-pixel plateau ratio recomputation
│   ├── fp_decomposition.py     # FP decomposition (halo vs background, 15 cats)
│   ├── boundary_ignore.py      # Annotation-boundary control experiment
│   ├── fixed_threshold.py      # Deployment-realistic fixed-threshold F1/IoU/PRO
│   ├── bg_quantiles.py         # Background energy quantile analysis
│   ├── r3_stats.py             # Bootstrap CI + Wilcoxon + Holm-Bonferroni
│   │
│   ├── verify_lvg.py           # LVG-AD batch validation across categories
│   ├── lvg_gridsearch.py       # LVG-AD hyperparameter grid search
│   ├── be_cas_calibrate.py     # BE-CAS background suppression experiment
│   ├── diagnose_gap.py         # Three-source gap root-cause diagnosis
│   │
│   ├── viz_paper_final.py      # Paper figure generation (Fig 1-7, vector EPS/SVG/PDF)
│   ├── consistency_check.py    # Automated verification: paper numbers vs JSON
│   └── compile.py              # LaTeX compilation helper
│
├── results/                    # Pre-computed result JSONs (for verification)
│   ├── _analysis_5datasets.json    # 225-category gap analysis
│   ├── _halo_225cat.json           # 225-category halo distribution
│   ├── _halo_multicat.json         # 15-category detailed halo
│   ├── _halo_dinomaly.json         # Dinomaly halo (15 MVTec cats)
│   ├── _r3_stats.json              # Bootstrap CI + Wilcoxon + Holm-Bonferroni
│   ├── _r3_fixed_threshold.json    # Fixed-threshold metrics
│   ├── _r3_boundary_ignore.json    # Boundary control
│   ├── _r3_bg_quantiles.json       # Background quantiles
│   ├── _sigma_ablation.json        # Sigma ablation
│   ├── _dinomaly_visa_results.json # Dinomaly on VisA
│   ├── _fp_decomposition.json      # Audiojack FP decomposition
│   └── _halo_radius_sensitivity.json
│
└── figures/                    # Publication-quality vector figures
    ├── Figure1_gap_distribution.{pdf,eps,svg}
    ├── Figure2_gap_vs_posratio.{pdf,eps,svg}
    ├── Figure3_halo_225_distribution.{pdf,eps,svg}
    ├── Figure4_plateau_cdf.{pdf,eps,svg}
    ├── Figure5_halo_visualization.{pdf,eps,svg}
    └── Figure6_lvg_regime.{pdf,eps,svg}
```

## Reproduction Guide

### Step 1: Environment

```bash
pip install -r requirements.txt
```

Tested on Python 3.10+, PyTorch 2.0+, CUDA 11.8+, single NVIDIA RTX 3090.

**Path configuration.** No absolute paths are hard-coded. All scripts resolve
paths via `src/paths.py`, in this order: CLI flag → env var → repo-relative
default. Defaults assume `outputs/`, `data/`, and the sibling paper dir exist
next to the repo. Override only if your layout differs:

```bash
export SGAP_OUTPUTS=/data/my_outputs        # energy maps root
export SGAP_DATA_DIR=/data/datasets         # raw datasets root
export SGAP_PAPER_DIR=/path/to/paper        # LaTeX paper (for consistency_check/figures)
```

### Step 2: Datasets

See [DATA.md](DATA.md) for download links and directory structure. Five datasets are needed (225 categories total):
- MVTec AD (15 cats), MVTec AD 2 (8), VisA (12), Real-IAD (30), Real-IAD Variety (160)

### Step 2.5: Pre-computed Energy Maps (recommended)

Running PatchCore/Dinomaly/EfficientAD on all 225 categories takes ~1 day of GPU
time. Pre-computed energy maps (61.8 GB, 306k `.npy` files) are published on
HuggingFace and let you skip Steps 3–5 and go straight to evaluation/analysis:

```bash
# Install hf CLI: pip install huggingface_hub
# Download into ./outputs/ (this is the default path the scripts expect)
hf download <hf-user>/seg-gap-iad-data --repo-type dataset --local-dir outputs
# The dataset ships as part-NNNNN.zip + manifest.json. Unzip every part into the
# same target dir; they reconstruct the full outputs/ tree. Verify with manifest.json.
```

After this, `outputs/` contains `<dataset>/<category>/_raw/*.npy` + `_meta.json`
for all 225 categories × 3 methods, and Steps 3–5 below become optional.

### Step 3: PatchCore Inference

```bash
# For each dataset:
python src/patchcore_infer.py --dataset mvtec --root data/mvtec --out_base outputs
python src/patchcore_infer.py --dataset visa --root data/visa --out_base outputs
python src/patchcore_infer.py --dataset realiad --root data/realiad --out_base outputs
python src/patchcore_infer.py --dataset variety --root data/variety --out_base outputs
python src/patchcore_infer.py --dataset mvtec_ad2 --root data/mvtec_ad2 --out_base outputs
```

This produces `outputs/<dataset>/<category>/_raw/*.npy` (energy maps) + `_meta.json`.

### Step 4: Evaluate

```bash
python src/eval_seg.py --in_dir outputs/mvtec
python src/eval_seg.py --in_dir outputs/visa
# ... for each dataset
```

Produces `_eval_summary_<dataset>.json` with P-AUROC, P-F1max, gap, per-image F1max.

### Step 5: Other Methods (Optional)

```bash
# Dinomaly (reconstruction family) — requires DINOv2 weights
python src/dump_dinomaly_mvtec.py    # Train on MVTec AD, dump maps
python src/dump_dinomaly_visa.py     # Transfer eval on VisA

# EfficientAD (distillation family) — requires anomalib
python src/efficientad_run.py        # 20-epoch anomalib version
python src/efficientad_direct.py     # 100-epoch direct training
```

### Step 6: Halo Analysis

```bash
# 225-category halo distribution (the paper's key evidence)
python src/halo_225.py

# Detailed 15-category analysis
python src/recompute_plateau.py
python src/fp_decomposition.py

# Control experiments
python src/boundary_ignore.py         # Annotation-boundary control
python src/fixed_threshold.py         # Deployment-realistic thresholds
python src/bg_quantiles.py            # Background energy quantiles
```

### Step 7: Post-Processing Experiments

```bash
# LVG-AD
python src/verify_lvg.py --in_dir outputs/mvtec
python src/lvg_gridsearch.py          # Grid search + Holm-Bonferroni

# BE-CAS
python src/be_cas_calibrate.py

# Statistics
python src/r3_stats.py                # Bootstrap CI + Wilcoxon
```

### Step 8: Generate Figures

```bash
python src/viz_paper_final.py         # Figures 1-7 (vector EPS/SVG/PDF)
python src/halo_225.py                # Figure 3 (225-cat distribution)
```

### Step 9: Verify

```bash
python src/consistency_check.py       # Check all numbers match numbers.json
```

## Key Results

| Finding | Value |
|---|---|
| Gap range (macro) | +0.43 to +0.66 |
| Gap > 0.15 | All 225 categories |
| Halo/defect energy ratio | 0.89 ± 0.09 (225 cats) |
| Plateau ratio p99/p50 | 1.60 ± 0.28 (100% below sharp-peak ≥3) |
| Halo FP share | 30% ± 20% (19% of cats halo-dominated) |
| Background FP share | 70% (heavy upper tail) |
| LVG-AD after Holm-Bonferroni | No positive effect significant |

## Citation

```bibtex
@article{hu2026segmentation,
  title={The Segmentation Gap in Industrial Anomaly Detection: A Halo-Plateau Diagnosis},
  author={Hu, Xiaojun},
  journal={Pattern Recognition Letters},
  year={2026},
  note={Under review}
}
```

## License

MIT License — see [LICENSE](LICENSE).

## Acknowledgments

PatchCore (Roth et al., 2022), Dinomaly (Guo et al., 2024), EfficientAD (Batzner et al., 2023), anomalib (Akcay et al., 2022).
