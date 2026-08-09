#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
R3 #5: Extend halo FP decomposition from audiojack-only to all 15 categories
in _halo_multicat.json. For each category, at the operating threshold
p*=99.9 (pixel-level percentile), compute:
  - baseline F1
  - oracle-remove-halo-FP F1 (relabel halo FPs to TN)
  - oracle-remove-bg-FP F1 (relabel far-field FPs to TN)
  - fp_halo_pct, fp_bg_pct
  - gap_recovery = (oracle_halo_f1 - baseline_f1) / (perfect_precision_f1 - baseline_f1)

Reuses patterns from eval_seg.py (load_pred_dmap, load_gt_mask, fast_exact_f1max)
and viz_paper_final.py (halo = dilate_5(M) \ M).

Output: outputs/_r3_fp_multicat_full.json
"""
import json
import os
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

# Reuse eval_seg helpers
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir
from eval_seg import load_pred_dmap, load_gt_mask, fast_exact_f1max

OUTPUTS = outputs_dir()
HALO_JSON = os.path.join(OUTPUTS, "_halo_multicat.json")
OUT_JSON = os.path.join(OUTPUTS, "_r3_fp_multicat_full.json")

# Dataset -> output subdir
DATASET_DIR = {
    "mvtec": "mvtec",
    "mvtec_ad2": "mvtec_ad2",
    "visa": "visa",
    "realiad": "realiad",
    "variety": "variety",
}

HALO_RADIUS = 5  # matches halo definition dilate_5
MAX_ANOMALY_IMGS = 40  # match the halo_multicat sample size


def compute_fp_decomposition(pred_flat, gt_flat, halo_flat):
    """At each category's OPTIMAL F1max threshold (same methodology as the
    audiojack case study _fp_decomposition.json), decompose FPs into halo
    vs far-field background, and compute oracle F1s.

    pred_flat: 1D float scores (higher = more anomalous)
    gt_flat: 1D uint8 ground truth (0/1)
    halo_flat: 1D uint8 halo mask (1 if pixel is in dilate_5(M)\M for some defect)
    """
    # Find the optimal threshold: maximize F1 (sort-and-cumsum, like fast_exact_f1max)
    is_pos = gt_flat.astype(bool)
    n_pos = int(is_pos.sum())
    if n_pos == 0:
        return None
    order = np.argsort(-pred_flat, kind="quicksort")
    sorted_is_pos = is_pos[order]
    n = len(pred_flat)
    scan_n = n
    if n > 5_000_000:
        scan_n = min(n, int(n * 0.02) + n_pos + 1000)
    sl = sorted_is_pos[:scan_n]
    cum_tp = np.cumsum(sl).astype(np.float64)
    cum_total = np.arange(1, scan_n + 1, dtype=np.float64)
    precision = cum_tp / cum_total
    recall = cum_tp / n_pos
    denom = precision + recall
    valid = denom > 1e-15
    f1 = np.zeros(scan_n, dtype=np.float64)
    f1[valid] = 2.0 * precision[valid] * recall[valid] / denom[valid]
    best_idx = int(np.argmax(f1))
    threshold = float(pred_flat[order[best_idx]])
    baseline_f1 = float(f1[best_idx])

    # Apply optimal threshold
    pred_bin = (pred_flat >= threshold).astype(np.uint8)
    is_pred_pos = pred_bin.astype(bool)
    is_halo = halo_flat.astype(bool)

    tp = int((is_pred_pos & is_pos).sum())
    fp = int((is_pred_pos & ~is_pos).sum())
    fn = int((~is_pred_pos & is_pos).sum())
    tn = int((~is_pred_pos & ~is_pos).sum())

    if tp + fp == 0 or tp + fn == 0:
        return None

    # FP decomposition at the optimal threshold
    fp_halo = int((is_pred_pos & ~is_pos & is_halo).sum())
    fp_bg = int((is_pred_pos & ~is_pos & ~is_halo).sum())
    fp_halo_pct = fp_halo / max(1, fp) * 100.0
    fp_bg_pct = fp_bg / max(1, fp) * 100.0

    # Oracle 1: remove halo FPs (relabel them as TN), keep same TP/FN
    # New precision = tp / (tp + fp_bg), recall unchanged
    if tp + fp_bg > 0:
        p1 = tp / (tp + fp_bg)
        r1 = tp / (tp + fn)
        oracle_halo_f1 = 2 * p1 * r1 / (p1 + r1) if (p1 + r1) > 0 else 0.0
    else:
        oracle_halo_f1 = 2.0 * 1.0 * (tp/(tp+fn)) / (1.0 + tp/(tp+fn)) if tp > 0 else 0.0

    # Oracle 2: remove bg FPs only
    if tp + fp_halo > 0:
        p2 = tp / (tp + fp_halo)
        r2 = tp / (tp + fn)
        oracle_bg_f1 = 2 * p2 * r2 / (p2 + r2) if (p2 + r2) > 0 else 0.0
    else:
        oracle_bg_f1 = 2.0 * 1.0 * (tp/(tp+fn)) / (1.0 + tp/(tp+fn)) if tp > 0 else 0.0

    # Perfect precision oracle (remove ALL FPs) — upper bound on F1
    rec = tp / (tp + fn)
    perfect_prec_f1 = 2.0 * 1.0 * rec / (1.0 + rec) if tp > 0 else 0.0

    # Gap recovery fraction (how much of gap-to-perfect is recovered by removing halo FPs)
    gap_total = perfect_prec_f1 - baseline_f1
    gap_recovery = (oracle_halo_f1 - baseline_f1) / gap_total if gap_total > 1e-9 else 0.0

    return {
        "threshold": threshold,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "fp_halo": fp_halo, "fp_bg": fp_bg,
        "fp_halo_pct": float(fp_halo_pct),
        "fp_bg_pct": float(fp_bg_pct),
        "baseline_f1": baseline_f1,
        "oracle_remove_halo_f1": float(oracle_halo_f1),
        "oracle_remove_bg_f1": float(oracle_bg_f1),
        "perfect_precision_f1": float(perfect_prec_f1),
        "gap_recovery_halo": float(gap_recovery),
        "oracle_remove_halo_delta": float(oracle_halo_f1 - baseline_f1),
    }


def process_category(rec):
    """Process one category from halo_multicat.json."""
    dataset = rec["dataset"]
    category = rec["category"]
    cat_dir = os.path.join(OUTPUTS, DATASET_DIR[dataset], category)
    raw_dir = os.path.join(cat_dir, "_raw")
    meta_path = os.path.join(cat_dir, "_meta.json")

    if not os.path.exists(meta_path):
        return {"dataset": dataset, "category": category, "error": "no meta"}

    with open(meta_path) as f:
        meta = json.load(f)
    test_images = meta["test_images"]

    # Keep only anomaly images, cap at MAX_ANOMALY_IMGS for speed (matches halo_multicat)
    anomaly_imgs = [ti for ti in test_images if not ti["is_normal"]]
    rng = np.random.default_rng(42)
    if len(anomaly_imgs) > MAX_ANOMALY_IMGS:
        idx = rng.choice(len(anomaly_imgs), size=MAX_ANOMALY_IMGS, replace=False)
        anomaly_imgs = [anomaly_imgs[i] for i in idx]

    all_pred = []
    all_gt = []
    all_halo = []

    for ti in anomaly_imgs:
        stem = ti["stem"]
        dmap_path = os.path.join(raw_dir, f"{stem}.npy")
        if not os.path.exists(dmap_path):
            continue
        pred = load_pred_dmap(raw_dir, stem)
        gt = load_gt_mask(ti["mask_path"], pred.shape[0], ti["is_normal"])
        # halo = dilate_5(gt) \ gt
        halo = (binary_dilation(gt, iterations=HALO_RADIUS) & ~gt.astype(bool)).astype(np.uint8)
        all_pred.append(pred.flatten())
        all_gt.append(gt.flatten())
        all_halo.append(halo.flatten())

    if not all_pred:
        return {"dataset": dataset, "category": category, "error": "no dmaps"}

    pred_flat = np.concatenate(all_pred)
    gt_flat = np.concatenate(all_gt)
    halo_flat = np.concatenate(all_halo)

    result = compute_fp_decomposition(pred_flat, gt_flat, halo_flat)
    if result is None:
        return {"dataset": dataset, "category": category, "error": "decomposition failed"}

    result["dataset"] = dataset
    result["category"] = category
    result["n_imgs"] = len(all_pred)
    return result


def main():
    with open(HALO_JSON) as f:
        halo_recs = json.load(f)
    print(f"Processing {len(halo_recs)} categories...")

    results = []
    for i, rec in enumerate(halo_recs):
        print(f"  [{i+1}/{len(halo_recs)}] {rec['dataset']}/{rec['category']}...", flush=True)
        r = process_category(rec)
        results.append(r)

    # Compute macro stats over successful categories
    ok = [r for r in results if "error" not in r]
    print(f"\nSuccessful: {len(ok)}/{len(results)}")

    if ok:
        macro = {
            "n_categories": len(ok),
            "fp_halo_pct_mean": float(np.mean([r["fp_halo_pct"] for r in ok])),
            "fp_halo_pct_std": float(np.std([r["fp_halo_pct"] for r in ok])),
            "fp_halo_pct_min": float(np.min([r["fp_halo_pct"] for r in ok])),
            "fp_halo_pct_max": float(np.max([r["fp_halo_pct"] for r in ok])),
            "fp_bg_pct_mean": float(np.mean([r["fp_bg_pct"] for r in ok])),
            "gap_recovery_halo_mean": float(np.mean([r["gap_recovery_halo"] for r in ok])),
            "gap_recovery_halo_std": float(np.std([r["gap_recovery_halo"] for r in ok])),
            "oracle_remove_halo_delta_mean": float(np.mean([r["oracle_remove_halo_delta"] for r in ok])),
            "oracle_remove_halo_delta_std": float(np.std([r["oracle_remove_halo_delta"] for r in ok])),
            "oracle_remove_halo_delta_min": float(np.min([r["oracle_remove_halo_delta"] for r in ok])),
            "oracle_remove_halo_delta_max": float(np.max([r["oracle_remove_halo_delta"] for r in ok])),
        }
        print("\n=== MACRO (15 cats) ===")
        for k, v in macro.items():
            if k != "n_categories":
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")
    else:
        macro = {}

    out = {"per_category": results, "macro": macro}
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
