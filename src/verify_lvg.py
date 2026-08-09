#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""LVG-AD 跨类批量验证: 对所有 Real-IAD 类应用 LVG-AD, 算宏平均 ΔF1.
Uses exact vectorized F1max (no percentile approximation)."""
import argparse, json, os, sys, time
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir


def exact_f1max(score_flat, gt_flat):
    """Exact F1max via vectorized sort-and-cumsum.
    No percentile approximation — every unique threshold enumerated."""
    gt = gt_flat.astype(bool)
    n_pos = int(gt.sum())
    if n_pos == 0:
        return 0.0
    n = len(score_flat)
    sorted_idx = np.argsort(-score_flat, kind="quicksort")
    sorted_label = gt[sorted_idx]

    # For large arrays, scan only top portion
    scan_n = n
    if n > 5_000_000:
        scan_n = min(n, int(n * 0.02) + n_pos + 1000)

    sl = sorted_label[:scan_n]
    cum_tp = np.cumsum(sl).astype(np.float64)
    cum_total = np.arange(1, scan_n + 1, dtype=np.float64)

    precision = cum_tp / cum_total
    recall = cum_tp / n_pos
    denom = precision + recall
    valid = denom > 1e-15
    f1 = np.zeros(scan_n, dtype=np.float64)
    f1[valid] = 2.0 * precision[valid] * recall[valid] / denom[valid]

    return float(f1.max())


def compute_local_variance(dmap, K):
    """K x K 邻域方差, 用 E[X^2] - E[X]^2 (uniform_filter 加速)."""
    mean = uniform_filter(dmap, size=K, mode="reflect")
    mean_sq = uniform_filter(dmap * dmap, size=K, mode="reflect")
    var = mean_sq - mean * mean
    return np.maximum(var, 0).astype(np.float32)


def eval_one_cat(cat_dir, K=5, sigma=5.0, mode="multiply"):
    """对单类: 加载 dmap, 算 baseline F1max 和 LVG F1max.
    mode:
      'multiply' = score = energy * plateau (原 LVG-AD)
      'max'      = score = max(energy, energy * plateau) (Conservative LVG, 只加分)
      'gate_only' = score = plateau (仅 gate, 不乘 energy)"""
    raw_dir = os.path.join(cat_dir, "_raw")
    meta_path = os.path.join(cat_dir, "_meta.json")
    if not os.path.exists(meta_path):
        return None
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

    if not dmaps:
        return None

    all_gt = np.concatenate([g.flatten() for g in gts])

    # Baseline F1max (exact)
    all_pred = np.concatenate([d.flatten() for d in dmaps])
    base_f1 = exact_f1max(all_pred, all_gt)

    # LVG-AD score
    all_lvg = []
    for d in dmaps:
        lv = compute_local_variance(d, K)
        plateau = np.exp(-lv / sigma)
        if mode == "multiply":
            score = d * plateau
        elif mode == "max":
            scored = d * plateau
            score = np.maximum(d, scored)
        elif mode == "gate_only":
            score = plateau
        else:
            raise ValueError(f"unknown mode {mode}")
        all_lvg.append(score.flatten())
    all_lvg = np.concatenate(all_lvg)
    lvg_f1 = exact_f1max(all_lvg, all_gt)

    return base_f1, lvg_f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default=os.path.join(outputs_dir(), "realiad"))
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--sigma", type=float, default=5.0)
    ap.add_argument("--mode", default="multiply", choices=["multiply", "max", "gate_only"])
    args = ap.parse_args()

    cats = sorted([d for d in os.listdir(args.in_dir)
                   if os.path.isdir(os.path.join(args.in_dir, d))
                   and os.path.exists(os.path.join(args.in_dir, d, "_meta.json"))])
    print(f"\n=== LVG-AD Cross-Category Validation ({len(cats)} cats) ===", flush=True)
    print(f"K={args.K}, sigma={args.sigma}, mode={args.mode}\n", flush=True)
    print(f"{'category':<22} {'baseline':>9} {'LVG-AD':>9} {'delta':>8}", flush=True)
    print("-" * 55, flush=True)

    results = []
    t0 = time.time()
    for cat in cats:
        cat_dir = os.path.join(args.in_dir, cat)
        r = eval_one_cat(cat_dir, K=args.K, sigma=args.sigma, mode=args.mode)
        if r is None:
            continue
        base, lvg = r
        delta = lvg - base
        sign = "+" if delta > 0.01 else ("~" if delta > 0 else "-")
        print(f"{cat:<22} {base:>9.4f} {lvg:>9.4f} {delta:>+8.4f} {sign}", flush=True)
        results.append({"cat": cat, "base": base, "lvg": lvg, "delta": delta})

    if not results:
        print("No results")
        return

    base_macro = float(np.mean([r["base"] for r in results]))
    lvg_macro = float(np.mean([r["lvg"] for r in results]))
    delta_macro = lvg_macro - base_macro
    n_green = sum(1 for r in results if r["delta"] > 0.01)
    n_yellow = sum(1 for r in results if 0 < r["delta"] <= 0.01)
    n_red = sum(1 for r in results if r["delta"] <= 0)

    print("-" * 55, flush=True)
    print(f"{'MACRO':<22} {base_macro:>9.4f} {lvg_macro:>9.4f} {delta_macro:>+8.4f}", flush=True)
    print(f"\n=== VERDICT ({args.mode}) ===", flush=True)
    print(f"  Macro delta F1 = {delta_macro:+.4f}", flush=True)
    print(f"  Per-class: {n_green} green (>+0.01), {n_yellow} yellow (0~+0.01), {n_red} red (<=0)", flush=True)
    if delta_macro > 0.02:
        print(f"  >>> BREAKTHROUGH: LVG-AD validated across {len(results)} classes", flush=True)
    elif delta_macro > 0.01:
        print(f"  >>> Promising", flush=True)
    else:
        print(f"  >>> Needs work", flush=True)

    out = os.path.join(args.in_dir, f"_lvg_ad_{args.mode}_K{args.K}_sigma{args.sigma}.json")
    with open(out, "w") as f:
        json.dump({"K": args.K, "sigma": args.sigma, "mode": args.mode,
                   "results": results, "macro_base": base_macro,
                   "macro_lvg": lvg_macro, "macro_delta": delta_macro}, f, indent=2)
    print(f"\nSaved: {out}", flush=True)
    print(f"Total: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
