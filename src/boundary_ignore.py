#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
R3 #6: Annotation-boundary control experiment.

The halo is defined as dilate_5(M) \\ M. A reviewer worries the halo might be
an artefact of GT-mask boundary thickness / annotation style, not a genuine
model response. We run three controls on all 15 halo_multicat categories:

  (a) IGNORE band: relabel pixels in M's boundary band [±k px] as IGNORE,
      recompute P-F1max on the remaining pixels. If halo were an annotation
      artefact, ignoring the band would shrink the gap substantially.
  (b) Defect CENTER vs BOUNDARY energy: compare mean predicted energy in
      erode_k(M) (center) vs (dilate_k(M)\\M) (boundary). If annotation style
      drove the halo, the center vs boundary gap would be small.
  (c) Halo energy ratio STABILITY across annotation tolerance k ∈ {2,3,5,8}:
      if halo were an artefact of a specific M, the ratio would shift
      drastically with k. Genuine model halos are stable.

Output: outputs/_r3_boundary_ignore.json
"""
import json
import os
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir
from eval_seg import load_pred_dmap, load_gt_mask, fast_exact_f1max

OUTPUTS = outputs_dir()
HALO_JSON = os.path.join(OUTPUTS, "_halo_multicat.json")
OUT_JSON = os.path.join(OUTPUTS, "_r3_boundary_ignore.json")

DATASET_DIR = {
    "mvtec": "mvtec", "mvtec_ad2": "mvtec_ad2", "visa": "visa",
    "realiad": "realiad", "variety": "variety",
}
MAX_ANOMALY_IMGS = 40
IGNORE_RADII = [2, 3, 5]  # for the ignore-band control
ENERGY_RADII = [2, 3, 5, 8]  # for halo-ratio stability


def f1max_ignore_band(pred_flat, gt_flat, ignore_mask_flat):
    """Recompute exact F1max after excluding pixels in ignore_mask_flat."""
    keep = ~ignore_mask_flat.astype(bool)
    if keep.sum() < 1000:
        return float("nan")
    return fast_exact_f1max(pred_flat[keep], gt_flat[keep])


def process_category(rec):
    dataset = rec["dataset"]
    category = rec["category"]
    cat_dir = os.path.join(OUTPUTS, DATASET_DIR[dataset], category)
    meta_path = os.path.join(cat_dir, "_meta.json")
    if not os.path.exists(meta_path):
        return {"dataset": dataset, "category": category, "error": "no meta"}

    with open(meta_path) as f:
        meta = json.load(f)
    test_images = meta["test_images"]
    anomaly_imgs = [ti for ti in test_images if not ti["is_normal"]]
    rng = np.random.default_rng(42)
    if len(anomaly_imgs) > MAX_ANOMALY_IMGS:
        idx = rng.choice(len(anomaly_imgs), MAX_ANOMALY_IMGS, replace=False)
        anomaly_imgs = [anomaly_imgs[i] for i in idx]

    # Load all anomaly images
    all_pred = []
    all_gt = []
    ignore_bands = {k: [] for k in IGNORE_RADII}  # boundary band masks
    halo_rings = {k: [] for k in ENERGY_RADII}     # halo at various radii
    centers = {k: [] for k in ENERGY_RADII}        # eroded centers

    for ti in anomaly_imgs:
        stem = ti["stem"]
        dmap_path = os.path.join(cat_dir, "_raw", f"{stem}.npy")
        if not os.path.exists(dmap_path):
            continue
        pred = load_pred_dmap(os.path.join(cat_dir, "_raw"), stem)
        gt = load_gt_mask(ti["mask_path"], pred.shape[0], ti["is_normal"])
        if gt.sum() < 10:
            continue
        gt_bool = gt.astype(bool)

        all_pred.append(pred.flatten())
        all_gt.append(gt.flatten())

        # IGNORE band: pixels within k px of the GT boundary
        for k in IGNORE_RADII:
            dil = binary_dilation(gt_bool, iterations=k)
            ero = binary_erosion(gt_bool, iterations=k)
            band = dil & ~ero  # boundary band of width 2k
            ignore_bands[k].append(band.flatten())

        # For halo-ratio stability: halo ring at radius k, center = erode_k
        for k in ENERGY_RADII:
            dil = binary_dilation(gt_bool, iterations=k)
            ring = dil & ~gt_bool
            halo_rings[k].append(ring.flatten())
            ero = binary_erosion(gt_bool, iterations=k)
            centers[k].append(ero.flatten())

    if not all_pred:
        return {"dataset": dataset, "category": category, "error": "no dmaps"}

    pred_flat = np.concatenate(all_pred)
    gt_flat = np.concatenate(all_gt)

    # Baseline F1max (no ignore)
    baseline_f1 = fast_exact_f1max(pred_flat, gt_flat)

    # Control (a): F1max with each ignore band
    ignore_f1 = {}
    for k in IGNORE_RADII:
        ignore_flat = np.concatenate(ignore_bands[k])
        ignore_f1[f"f1max_ignore_pm{k}"] = f1max_ignore_band(pred_flat, gt_flat, ignore_flat)

    # Control (b)+(c): halo energy ratio at various radii + center vs boundary energy
    energy_stats = {}
    for k in ENERGY_RADII:
        halo_mask = np.concatenate(halo_rings[k]).astype(bool)
        center_mask = np.concatenate(centers[k]).astype(bool)
        e_halo = float(pred_flat[halo_mask].mean()) if halo_mask.any() else float("nan")
        e_center = float(pred_flat[center_mask].mean()) if center_mask.any() else float("nan")
        ratio = e_halo / e_center if e_center > 0 and e_center == e_center else float("nan")
        energy_stats[f"halo_defect_ratio_r{k}"] = ratio
        energy_stats[f"E_halo_r{k}"] = e_halo
        energy_stats[f"E_center_r{k}"] = e_center

    return {
        "dataset": dataset,
        "category": category,
        "n_imgs": len(all_pred),
        "baseline_f1max": float(baseline_f1),
        **ignore_f1,
        **energy_stats,
    }


def main():
    with open(HALO_JSON) as f:
        halo_recs = json.load(f)
    print(f"Processing {len(halo_recs)} categories...")

    results = []
    for i, rec in enumerate(halo_recs):
        print(f"  [{i+1}/{len(halo_recs)}] {rec['dataset']}/{rec['category']}...", flush=True)
        r = process_category(rec)
        results.append(r)

    ok = [r for r in results if "error" not in r]
    print(f"\nSuccessful: {len(ok)}/{len(results)}")

    macro = {"n_categories": len(ok)}
    if ok:
        # F1 shift when ignoring boundary band
        for k in IGNORE_RADII:
            key = f"f1max_ignore_pm{k}"
            shifts = [r[key] - r["baseline_f1max"] for r in ok if r[key] == r[key]]
            macro[f"f1_shift_ignore_pm{k}_mean"] = float(np.mean(shifts))
            macro[f"f1_shift_ignore_pm{k}_std"] = float(np.std(shifts))

        # Halo ratio stability across radii
        for k in ENERGY_RADII:
            key = f"halo_defect_ratio_r{k}"
            vals = [r[key] for r in ok if r[key] == r[key]]
            macro[f"halo_ratio_r{k}_mean"] = float(np.mean(vals))
            macro[f"halo_ratio_r{k}_std"] = float(np.std(vals))

        print("\n=== MACRO ===")
        for k, v in macro.items():
            if k != "n_categories":
                print(f"  {k}: {v:.4f}")

    out = {"per_category": results, "macro": macro}
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
