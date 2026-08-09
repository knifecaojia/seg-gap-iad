#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""★★★ Compute halo metrics (E_H/E_D, plateau p99/p50, halo FP share) for
ALL 225 categories (PatchCore), to upgrade the 15-category subset claim to
a full-distribution claim.

Pure post-processing: uses existing energy maps (.npy) + GT masks.
Output: outputs/_halo_225cat.json + distribution histogram figure.
"""
import json
import os
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir, figures_dir
from eval_seg import load_pred_dmap, load_gt_mask

OUTPUTS = outputs_dir()
OUT_JSON = os.path.join(OUTPUTS, "_halo_225cat.json")
FIG_OUT = os.path.join(figures_dir(), "fig_halo_225_distribution")

DATASETS = ["mvtec", "mvtec_ad2", "visa", "realiad", "variety"]
HALO_RADIUS = 5
MAX_ANOMALY_IMGS = 40  # cap per category for speed


def compute_halo_metrics(cat_dir):
    """Compute E_H/E_D, plateau p99/p50, and halo FP share for one category."""
    meta_path = os.path.join(cat_dir, "_meta.json")
    raw_dir = os.path.join(cat_dir, "_raw")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path) as f:
        meta = json.load(f)
    anomaly_imgs = [ti for ti in meta["test_images"] if not ti["is_normal"]]
    rng = np.random.default_rng(42)
    if len(anomaly_imgs) > MAX_ANOMALY_IMGS:
        idx = rng.choice(len(anomaly_imgs), MAX_ANOMALY_IMGS, replace=False)
        anomaly_imgs = [anomaly_imgs[i] for i in idx]

    all_defect = []
    all_halo = []
    all_bg = []
    # For FP decomposition: collect defect GT + halo mask + bg mask per image
    fp_data = []  # (pred_flat, defect_mask, halo_mask)

    for ti in anomaly_imgs:
        stem = ti["stem"]
        dmap_path = os.path.join(raw_dir, f"{stem}.npy")
        if not os.path.exists(dmap_path):
            continue
        pred = load_pred_dmap(raw_dir, stem)
        gt = load_gt_mask(ti["mask_path"], pred.shape[0], ti["is_normal"])
        if gt.sum() < 10:
            continue
        gt_bool = gt.astype(bool)
        halo = binary_dilation(gt_bool, iterations=HALO_RADIUS) & ~gt_bool
        bg = ~(gt_bool | halo)
        all_defect.append(pred[gt_bool])
        if halo.any():
            all_halo.append(pred[halo])
        if bg.any():
            all_bg.append(pred[bg])

    if not all_defect:
        return None

    defect_flat = np.concatenate(all_defect)
    halo_flat = np.concatenate(all_halo) if all_halo else np.array([])
    bg_flat = np.concatenate(all_bg) if all_bg else np.array([])

    # Energy metrics
    e_defect = float(defect_flat.mean())
    e_halo = float(halo_flat.mean()) if halo_flat.size > 0 else float("nan")
    e_bg = float(bg_flat.mean()) if bg_flat.size > 0 else float("nan")
    halo_defect_ratio = e_halo / e_defect if e_defect > 0 and e_halo == e_halo else float("nan")

    # Plateau: p99/p50 of defect energy
    p50 = float(np.percentile(defect_flat, 50))
    p99 = float(np.percentile(defect_flat, 99))
    plateau = p99 / p50 if p50 > 0 else float("nan")

    # Halo FP share at optimal F1 threshold
    # Rebuild concatenated arrays for FP decomposition
    all_pred_list = []
    all_gt_list = []
    all_halo_mask_list = []
    for ti in anomaly_imgs:
        stem = ti["stem"]
        dmap_path = os.path.join(raw_dir, f"{stem}.npy")
        if not os.path.exists(dmap_path):
            continue
        pred = load_pred_dmap(raw_dir, stem)
        gt = load_gt_mask(ti["mask_path"], pred.shape[0], ti["is_normal"])
        if gt.sum() < 10:
            continue
        gt_bool = gt.astype(bool)
        halo = binary_dilation(gt_bool, iterations=HALO_RADIUS) & ~gt_bool
        all_pred_list.append(pred.flatten())
        all_gt_list.append(gt.flatten())
        all_halo_mask_list.append(halo.flatten())

    pred_flat = np.concatenate(all_pred_list)
    gt_flat = np.concatenate(all_gt_list)
    halo_flat_fp = np.concatenate(all_halo_mask_list)

    # Optimal F1 threshold
    is_pos = gt_flat.astype(bool)
    n_pos = int(is_pos.sum())
    if n_pos == 0:
        return None
    order = np.argsort(-pred_flat, kind="quicksort")
    sorted_is_pos = is_pos[order]
    n = len(pred_flat)
    scan_n = min(n, int(n * 0.02) + n_pos + 1000) if n > 5_000_000 else n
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

    # FP decomposition at optimal threshold
    pred_bin = (pred_flat >= threshold)
    fp_mask = pred_bin & ~is_pos
    fp_halo = int((fp_mask & halo_flat_fp.astype(bool)).sum())
    fp_total = int(fp_mask.sum())
    fp_halo_pct = fp_halo / max(1, fp_total) * 100.0 if fp_total > 0 else 0.0

    return {
        "E_defect": e_defect,
        "E_halo": e_halo,
        "E_background": e_bg,
        "halo_defect_ratio": halo_defect_ratio,
        "plateau_ratio": plateau,
        "defect_p50": p50,
        "defect_p99": p99,
        "fp_halo_pct": fp_halo_pct,
        "n_imgs": len(all_pred_list),
        "n_defect_pixels": int(defect_flat.size),
    }


def main():
    results = []
    cats_done = 0
    cats_total = 0

    for ds in DATASETS:
        ds_dir = os.path.join(OUTPUTS, ds)
        if not os.path.isdir(ds_dir):
            continue
        cats = sorted([d for d in os.listdir(ds_dir)
                       if os.path.isdir(os.path.join(ds_dir, d)) and d != "_raw"])
        for cat in cats:
            cats_total += 1
            cat_dir = os.path.join(ds_dir, cat)
            if not os.path.exists(os.path.join(cat_dir, "_meta.json")):
                continue
            print(f"  [{cats_done+1}] {ds}/{cat}...", flush=True)
            r = compute_halo_metrics(cat_dir)
            if r is None:
                print(f"    SKIP (no data)")
                continue
            r["dataset"] = ds
            r["category"] = cat
            results.append(r)
            cats_done += 1

    print(f"\nComputed: {cats_done}/{cats_total} categories")

    # Aggregate stats
    ratios = [r["halo_defect_ratio"] for r in results if r["halo_defect_ratio"] == r["halo_defect_ratio"]]
    plateaus = [r["plateau_ratio"] for r in results if r["plateau_ratio"] == r["plateau_ratio"] and r["category"] != "can"]
    fp_halos = [r["fp_halo_pct"] for r in results if r["fp_halo_pct"] is not None]

    summary = {
        "n_categories": len(results),
        "halo_defect_ratio": {
            "mean": float(np.mean(ratios)), "std": float(np.std(ratios)),
            "median": float(np.median(ratios)),
            "min": float(np.min(ratios)), "max": float(np.max(ratios)),
            "q25": float(np.percentile(ratios, 25)), "q75": float(np.percentile(ratios, 75)),
            "pct_below_1": float(np.mean(np.array(ratios) < 1.0) * 100),
        },
        "plateau_ratio": {
            "mean": float(np.mean(plateaus)), "std": float(np.std(plateaus)),
            "median": float(np.median(plateaus)),
            "pct_below_3": float(np.mean(np.array(plateaus) < 3.0) * 100),
        },
        "fp_halo_pct": {
            "mean": float(np.mean(fp_halos)), "std": float(np.std(fp_halos)),
            "median": float(np.median(fp_halos)),
            "pct_above_50": float(np.mean(np.array(fp_halos) > 50) * 100),
        },
    }

    print("\n=== 225-CATEGORY SUMMARY ===")
    print(f"  halo/defect ratio: {summary['halo_defect_ratio']['mean']:.3f} ± {summary['halo_defect_ratio']['std']:.3f} "
          f"(median {summary['halo_defect_ratio']['median']:.3f}, range [{summary['halo_defect_ratio']['min']:.3f}, {summary['halo_defect_ratio']['max']:.3f}])")
    print(f"  plateau p99/p50:   {summary['plateau_ratio']['mean']:.2f} ± {summary['plateau_ratio']['std']:.2f} "
          f"({summary['plateau_ratio']['pct_below_3']:.0f}% below 3)")
    print(f"  halo FP share:     {summary['fp_halo_pct']['mean']:.1f}% ± {summary['fp_halo_pct']['std']:.1f}% "
          f"({summary['fp_halo_pct']['pct_above_50']:.0f}% cats > 50%)")

    out = {"per_category": results, "summary": summary}
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {OUT_JSON}")

    # === Distribution histogram figure ===
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    ds_colors = {"mvtec": "#0072B2", "mvtec_ad2": "#E69F00", "visa": "#D55E00",
                 "realiad": "#009E73", "variety": "#CC79A7"}

    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))

    # Panel A: halo/defect ratio
    ax = axes[0]
    for ds in DATASETS:
        vals = [r["halo_defect_ratio"] for r in results if r["dataset"] == ds and r["halo_defect_ratio"] == r["halo_defect_ratio"]]
        if vals:
            ax.hist(vals, bins=20, alpha=0.5, label=ds, color=ds_colors.get(ds, "gray"), edgecolor="none")
    ax.axvline(1.0, color="gray", linestyle="--", linewidth=0.5)
    ax.set_xlabel(r"$E_{\mathcal{H}}/E_{\mathcal{D}}$")
    ax.set_ylabel("# categories")
    ax.set_title("(a) Halo/defect energy ratio")
    ax.legend(fontsize=6, loc="upper left")

    # Panel B: plateau ratio
    ax = axes[1]
    vals = [r["plateau_ratio"] for r in results if r["plateau_ratio"] == r["plateau_ratio"] and r["category"] != "can"]
    ax.hist(vals, bins=30, color="#56B4E9", edgecolor="none", alpha=0.7)
    ax.axvline(3.0, color="red", linestyle="--", linewidth=0.5, label="sharp peak")
    ax.set_xlabel(r"$p_{99}/p_{50}$")
    ax.set_title("(b) Defect plateau ratio")
    ax.legend(fontsize=6)

    # Panel C: halo FP share
    ax = axes[2]
    vals = [r["fp_halo_pct"] for r in results if r["fp_halo_pct"] is not None]
    ax.hist(vals, bins=30, color="#009E73", edgecolor="none", alpha=0.7)
    ax.axvline(50, color="gray", linestyle="--", linewidth=0.5, label="50%")
    ax.set_xlabel("Halo FP share (%)")
    ax.set_title("(c) Halo FP share at optimal threshold")
    ax.legend(fontsize=6)

    plt.tight_layout()
    for ext in [".pdf", ".eps", ".svg", ".png"]:
        plt.savefig(FIG_OUT + ext, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {FIG_OUT}.{{pdf,eps,svg,png}}")


if __name__ == "__main__":
    main()
