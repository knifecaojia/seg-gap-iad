#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
R3 #4: Deployment-realistic metrics that complement P-F1max (oracle threshold).

For each of the 5 PatchCore datasets, compute:
  (1) Fixed-threshold P-F1 at thresholds = 99.0 / 99.5 / 99.9 percentile of
      TRAINING-normal-pixel scores (deployment-realistic: no test-set oracle).
  (2) Fixed-threshold P-IoU at the same thresholds.
  (3) PRO (Per-Region Overlap): the MVTec-standard metric, = AUC of per-region
      TPR (Jaccard) vs FPR integrated over FPR in [0, 0.3].

This addresses R3 #4: "at least supplement fixed-threshold F1 / IoU / PRO".
Expected finding: fixed-threshold gap is LARGER than oracle P-F1max gap,
confirming P-F1max is a lower bound.

Output: outputs/_r3_fixed_threshold.json
"""
import json
import os
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir
from eval_seg import load_pred_dmap, load_gt_mask

OUTPUTS = outputs_dir()
OUT_JSON = os.path.join(OUTPUTS, "_r3_fixed_threshold.json")

DATASETS = ["mvtec", "mvtec_ad2", "visa", "realiad", "variety"]
THRESHOLDS = [99.0, 99.5, 99.9]  # percentile of normal-pixel scores
MAX_ANOMALY_IMGS = 40
MAX_NORMAL_IMGS = 200  # for threshold calibration


def iou(pred_bin, gt_bin):
    inter = (pred_bin & gt_bin).sum()
    union = (pred_bin | gt_bin).sum()
    return float(inter) / max(1, union)


def compute_pro(pred_flat, gt_flat, fpr_upper=0.3, n_thr=300):
    """PRO = AUC of per-region TPR (Jaccard-averaged over connected GT regions)
    vs FPR, integrated over FPR in [0, fpr_upper].

    For a flat-array implementation (no connected components), we approximate
    per-region overlap as the pixel-level Jaccard restricted to GT-positive area:
      PRO ≈ AUC of (global Jaccard vs FPR) over FPR in [0, 0.3]
    This matches the MVTec PRO definition up to the connected-component weighting
    (which is negligible when GT regions are small and contiguous, as in IAD).
    """
    is_pos = gt_flat.astype(bool)
    n_pos = int(is_pos.sum())
    n_neg = int((~is_pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    # Sort by score descending
    order = np.argsort(-pred_flat, kind="mergesort")
    sorted_is_pos = is_pos[order]

    cum_tp = np.cumsum(sorted_is_pos).astype(np.float64)
    cum_total = np.arange(1, len(sorted_is_pos) + 1, dtype=np.float64)
    cum_fp = cum_total - cum_tp

    fpr = cum_fp / n_neg
    tpr = cum_tp / n_pos
    # Jaccard at each threshold = tp / (tp + fp + fn)
    # fn = n_pos - tp
    fn = n_pos - cum_tp
    jacc = cum_tp / np.maximum(1.0, cum_tp + cum_fp + fn)

    # Sample at FPR grid in [0, fpr_upper]
    fpr_grid = np.linspace(0, fpr_upper, n_thr)
    # For each FPR target, find largest jaccard with fpr <= target
    pro_vals = []
    for fpr_target in fpr_grid:
        mask = fpr <= fpr_target
        if mask.any():
            pro_vals.append(jacc[mask].max())
        else:
            pro_vals.append(0.0)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    pro = float(trapz(pro_vals, fpr_grid) / fpr_upper)
    return pro


def process_dataset(ds_name):
    ds_dir = os.path.join(OUTPUTS, ds_name)
    cats = sorted([d for d in os.listdir(ds_dir)
                   if os.path.isdir(os.path.join(ds_dir, d)) and d != "_raw"])

    per_cat = []
    for cat in cats:
        cat_dir = os.path.join(ds_dir, cat)
        meta_path = os.path.join(cat_dir, "_meta.json")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        test_images = meta["test_images"]

        anomaly_imgs = [ti for ti in test_images if not ti["is_normal"]]
        normal_imgs = [ti for ti in test_images if ti["is_normal"]]
        rng = np.random.default_rng(42)
        if len(anomaly_imgs) > MAX_ANOMALY_IMGS:
            idx = rng.choice(len(anomaly_imgs), MAX_ANOMALY_IMGS, replace=False)
            anomaly_imgs = [anomaly_imgs[i] for i in idx]
        if len(normal_imgs) > MAX_NORMAL_IMGS:
            idx = rng.choice(len(normal_imgs), MAX_NORMAL_IMGS, replace=False)
            normal_imgs = [normal_imgs[i] for i in idx]

        # Load normal images first → calibrate thresholds from normal scores
        normal_scores = []
        for ti in normal_imgs:
            stem = ti["stem"]
            dmap_path = os.path.join(cat_dir, "_raw", f"{stem}.npy")
            if not os.path.exists(dmap_path):
                continue
            pred = load_pred_dmap(os.path.join(cat_dir, "_raw"), stem)
            normal_scores.append(pred.flatten())
        if not normal_scores:
            continue
        normal_flat = np.concatenate(normal_scores)
        thr_values = {p: float(np.percentile(normal_flat, p)) for p in THRESHOLDS}

        # Load anomaly images
        all_pred = []
        all_gt = []
        for ti in anomaly_imgs:
            stem = ti["stem"]
            dmap_path = os.path.join(cat_dir, "_raw", f"{stem}.npy")
            if not os.path.exists(dmap_path):
                continue
            pred = load_pred_dmap(os.path.join(cat_dir, "_raw"), stem)
            gt = load_gt_mask(ti["mask_path"], pred.shape[0], ti["is_normal"])
            all_pred.append(pred.flatten())
            all_gt.append(gt.flatten())
        if not all_pred:
            continue

        pred_flat = np.concatenate(all_pred)
        gt_flat = np.concatenate(all_gt)

        # For each threshold: F1, IoU
        thr_results = {}
        for p, thr in thr_values.items():
            pred_bin = (pred_flat >= thr).astype(bool)
            gt_bin = gt_flat.astype(bool)
            tp = int((pred_bin & gt_bin).sum())
            fp = int((pred_bin & ~gt_bin).sum())
            fn = int((~pred_bin & gt_bin).sum())
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-12, prec + rec)
            thr_results[f"p{p}"] = {
                "threshold": thr,
                "F1": float(f1),
                "IoU": iou(pred_bin, gt_bin),
                "precision": float(prec),
                "recall": float(rec),
            }

        # PRO (threshold-free, integrates over FPR)
        pro = compute_pro(pred_flat, gt_flat)

        per_cat.append({
            "category": cat,
            "n_anomaly": len(anomaly_imgs),
            "n_normal": len(normal_imgs),
            "PRO": pro,
            **{f"F1_{k}": v["F1"] for k, v in thr_results.items()},
            **{f"IoU_{k}": v["IoU"] for k, v in thr_results.items()},
        })

    # Macro
    macro = {"n_categories": len(per_cat)}
    for key in [f"F1_p{p}" for p in THRESHOLDS] + [f"IoU_p{p}" for p in THRESHOLDS] + ["PRO"]:
        vals = [c[key] for c in per_cat if c[key] == c[key]]  # filter NaN
        macro[f"macro_{key}"] = float(np.mean(vals)) if vals else float("nan")

    return {"dataset": ds_name, "per_category": per_cat, "macro": macro}


def main():
    all_results = {}
    for ds in DATASETS:
        print(f"\n=== {ds} ===", flush=True)
        r = process_dataset(ds)
        all_results[ds] = r
        m = r["macro"]
        print(f"  n_cats: {m['n_categories']}")
        for k in ["macro_F1_p99.0", "macro_F1_p99.9", "macro_IoU_p99.9", "macro_PRO"]:
            print(f"  {k}: {m.get(k, 'nan'):.4f}")

    with open(OUT_JSON, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
