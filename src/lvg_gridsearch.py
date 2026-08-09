#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""★ LVG-AD hyperparameter grid search + Holm-Bonferroni correction.

Grid: K in {3,5,7,9}, sigma in {2,5,8,12} = 16 configs.
For each config, compute per-category delta on all 225 categories.
Then for the BEST config per dataset, run paired Wilcoxon + Holm-Bonferroni
correction across the 5 datasets.

Output: outputs/_lvg_gridsearch.json
"""
import json
import os
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir
from verify_lvg import exact_f1max, compute_local_variance

OUTPUTS = outputs_dir()
OUT_JSON = os.path.join(OUTPUTS, "_lvg_gridsearch.json")
DATASETS = ["mvtec", "mvtec_ad2", "visa", "realiad", "variety"]

K_GRID = [3, 5, 7, 9]
SIGMA_GRID = [2, 5, 8, 12]


def eval_cat_grid(cat_dir, dmaps_cache, gts_cache):
    """Evaluate all 16 configs for one category, using cached dmaps/gts.
    Returns dict of (K, sigma) -> delta."""
    # Baseline F1max (computed once)
    all_pred = np.concatenate([d.flatten() for d in dmaps_cache])
    all_gt = np.concatenate([g.flatten() for g in gts_cache])
    base_f1 = exact_f1max(all_pred, all_gt)

    results = {}
    for K in K_GRID:
        for sigma in SIGMA_GRID:
            all_lvg = []
            for d in dmaps_cache:
                lv = compute_local_variance(d, K)
                plateau = np.exp(-lv / sigma)
                score = d * plateau
                all_lvg.append(score.flatten())
            all_lvg = np.concatenate(all_lvg)
            lvg_f1 = exact_f1max(all_lvg, all_gt)
            results[(K, sigma)] = lvg_f1 - base_f1
    results["base_f1"] = base_f1
    return results


def load_cat(cat_dir):
    """Load dmaps and gts for a category."""
    raw_dir = os.path.join(cat_dir, "_raw")
    meta_path = os.path.join(cat_dir, "_meta.json")
    if not os.path.exists(meta_path):
        return None, None
    with open(meta_path) as f:
        meta = json.load(f)
    dmaps, gts = [], []
    for ti in meta["test_images"]:
        dp = os.path.join(raw_dir, f"{ti['stem']}.npy")
        if not os.path.exists(dp):
            continue
        d = np.load(dp).astype(np.float32)
        if ti["is_normal"] or not ti.get("mask_path"):
            g = np.zeros(d.shape, dtype=bool)
        else:
            gi = Image.open(ti["mask_path"]).convert("L").resize(
                (d.shape[1], d.shape[0]), Image.NEAREST)
            g = np.asarray(gi) > 0
        dmaps.append(d)
        gts.append(g)
    return dmaps, gts


def main():
    # per_cat[(ds, cat)] = {(K,sigma): delta, "base_f1": base}
    per_cat = {}
    cat_meta = {}  # (ds, cat) -> dataset

    for ds in DATASETS:
        ds_dir = os.path.join(OUTPUTS, ds)
        if not os.path.isdir(ds_dir):
            continue
        cats = sorted([d for d in os.listdir(ds_dir)
                       if os.path.isdir(os.path.join(ds_dir, d))
                       and os.path.exists(os.path.join(ds_dir, d, "_meta.json"))])
        print(f"\n=== {ds} ({len(cats)} cats) ===", flush=True)
        for ci, cat in enumerate(cats):
            cat_dir = os.path.join(ds_dir, cat)
            dmaps, gts = load_cat(cat_dir)
            if not dmaps:
                continue
            r = eval_cat_grid(cat_dir, dmaps, gts)
            per_cat[(ds, cat)] = r
            cat_meta[(ds, cat)] = ds
            if (ci + 1) % 10 == 0 or ci == len(cats) - 1:
                print(f"  [{ci+1}/{len(cats)}] {cat}", flush=True)

    # Aggregate: for each (K, sigma), per-dataset macro delta
    print("\n=== Grid search results (macro delta per dataset) ===", flush=True)
    grid_results = {}
    best_configs = {}
    for ds in DATASETS:
        ds_cats = {k: v for k, v in per_cat.items() if k[0] == ds}
        if not ds_cats:
            continue
        best_delta = -999
        best_cfg = None
        for K in K_GRID:
            for sigma in SIGMA_GRID:
                deltas = [v[(K, sigma)] for v in ds_cats.values()]
                macro_delta = float(np.mean(deltas))
                key = f"{ds}_K{K}_s{sigma}"
                grid_results[key] = {
                    "dataset": ds, "K": K, "sigma": sigma,
                    "macro_delta": macro_delta,
                    "n_cats": len(deltas),
                    "per_cat_deltas": deltas,
                }
                if macro_delta > best_delta:
                    best_delta = macro_delta
                    best_cfg = (K, sigma)
        best_configs[ds] = {"K": best_cfg[0], "sigma": best_cfg[1], "macro_delta": best_delta}
        print(f"  {ds:12s}: best K={best_cfg[0]} sigma={best_cfg[1]} delta={best_delta:+.4f}", flush=True)

    # === Holm-Bonferroni correction on best configs ===
    print("\n=== Paired Wilcoxon + Holm-Bonferroni (best config per dataset) ===", flush=True)
    wilcoxon_results = []
    for ds in DATASETS:
        if ds not in best_configs:
            continue
        K = best_configs[ds]["K"]
        sigma = best_configs[ds]["sigma"]
        ds_cats = {k: v for k, v in per_cat.items() if k[0] == ds}
        deltas = [v[(K, sigma)] for v in ds_cats.values()]
        if len(deltas) < 5:
            continue
        try:
            stat, pval = stats.wilcoxon(deltas)
            # rank-biserial effect size r = Z / sqrt(N)
            n = len(deltas)
            r_effect = stat / (n * (n + 1) / 2) if n > 0 else 0
            wilcoxon_results.append({
                "dataset": ds, "K": K, "sigma": sigma,
                "n": n, "mean_delta": float(np.mean(deltas)),
                "wilcoxon_stat": float(stat), "p_value": float(pval),
                "effect_size_r": float(r_effect),
            })
        except Exception as e:
            print(f"  {ds}: Wilcoxon failed ({e})")

    # Holm-Bonferroni
    wilcoxon_results.sort(key=lambda x: x["p_value"])
    m = len(wilcoxon_results)
    for i, r in enumerate(wilcoxon_results):
        r["holm_adjusted_p"] = min(r["p_value"] * (m - i), 1.0)
        r["significant_holm_0.05"] = r["holm_adjusted_p"] < 0.05

    print(f"\n  {'Dataset':12s} {'K':>3s} {'sigma':>5s} {'mean_delta':>11s} {'p':>8s} {'holm_p':>8s} {'sig':>4s}")
    for r in wilcoxon_results:
        sig = "***" if r["holm_adjusted_p"] < 0.001 else ("**" if r["holm_adjusted_p"] < 0.01 else ("*" if r["holm_adjusted_p"] < 0.05 else "ns"))
        print(f"  {r['dataset']:12s} {r['K']:3d} {r['sigma']:5.1f} {r['mean_delta']:+11.4f} {r['p_value']:8.4f} {r['holm_adjusted_p']:8.4f} {sig:>4s}")

    # Also report the FIXED config (K=5, sigma=5) for comparison with paper
    print("\n=== Fixed config K=5 sigma=5 (paper default) comparison ===", flush=True)
    fixed_results = []
    for ds in DATASETS:
        ds_cats = {k: v for k, v in per_cat.items() if k[0] == ds}
        if not ds_cats:
            continue
        deltas = [v[(5, 5)] for v in ds_cats.values()]
        macro = float(np.mean(deltas))
        try:
            stat, pval = stats.wilcoxon(deltas) if len(deltas) >= 5 else (0, 1)
        except:
            stat, pval = 0, 1
        fixed_results.append({"dataset": ds, "macro_delta": macro, "n": len(deltas),
                              "wilcoxon_p": float(pval)})
        print(f"  {ds:12s}: delta={macro:+.4f} (n={len(deltas)}, p={pval:.4f})")

    out = {
        "grid_results": grid_results,
        "best_configs": best_configs,
        "wilcoxon_holm_corrected": wilcoxon_results,
        "fixed_K5_sigma5": fixed_results,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
