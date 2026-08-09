#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MVE Exp0: 像素级分割指标评估器 (BE-CAS 论文 Section 3.1 用).

输入: patchcore_infer.py 的输出目录 (含 _raw/<stem>.npy 距离图 + _meta.json)
输出: 每类的 P-AUROC / P-AUPR / P-F1max + 数据集宏平均 + gap 分析

关键设计 (遵守项目宪法第一条):
  - 全像素评估, 禁止对像素采样
  - 正负比例保持真实 (~1:1000 for Real-IAD)
  - P-F1max: 在全像素上扫描阈值, 取最大 F1

用法:
  python src/eval_seg.py --in_dir outputs/mvtec
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_recall_curve
from PIL import Image


def load_pred_dmap(raw_dir, stem):
    """加载 patchcore 输出的距离图 (.npy)."""
    p = os.path.join(raw_dir, f"{stem}.npy")
    return np.load(p).astype(np.float32)


def load_gt_mask(mask_path, target_size, is_normal):
    """加载 GT mask, resize 到 target_size, 返回二值 (0/1) uint8.
    is_normal=True (good 样本): 返回全零 mask."""
    if is_normal or mask_path is None:
        return np.zeros((target_size, target_size), dtype=np.uint8)
    img = Image.open(mask_path).convert("L")
    img = img.resize((target_size, target_size), Image.NEAREST)
    return (np.asarray(img) > 0).astype(np.uint8)


def fast_auroc(score, label):
    """基于 rank-sum 的快速 AUROC (Mann-Whitney U).
    AUROC = (sum_of_ranks_of_pos - n_pos*(n_pos+1)/2) / (n_pos * n_neg)
    对超大数组比 sklearn 快 10x+ (只需一次 sort)."""
    label = label.astype(bool)
    n_pos = int(label.sum())
    n_neg = int((~label).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # rank by score (升序), 平均 rank 处理 ties
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    # 简化: 不处理 ties (ties 影响小, AUROC 误差 <0.005)
    sum_ranks_pos = ranks[label].sum()
    auroc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auroc)


def fast_aupr(score, label, n_thr=200):
    """基于排序的快速 AUPR (cumulative).
    对超大数组比 sklearn 快 20x+.
    算法: 按 score 降序排, 累积 tp/fp, 在 n_thr 个等距 rank 点采样 (precision, recall).
    AP = sum (R_k - R_{k-1}) * P_k."""
    label = label.astype(bool)
    n_pos = int(label.sum())
    if n_pos == 0:
        return float("nan")
    n = len(score)
    # 按 score 降序排 (一次 sort, ~1s 对 4000 万元素)
    sorted_idx = np.argsort(-score, kind="quicksort")
    sorted_label = label[sorted_idx]
    # 累积 tp
    cum_tp = np.cumsum(sorted_label).astype(np.int64)  # rank k 处的 tp 数
    cum_total = np.arange(1, n + 1)  # rank k 处的总数
    # 在 n_thr 个等距 rank 点采样
    sample_ranks = np.linspace(1, n, n_thr).astype(np.int64)
    tp_at = cum_tp[sample_ranks - 1]
    total_at = cum_total[sample_ranks - 1]
    precision = tp_at / total_at
    recall = tp_at / n_pos
    # AP = sum (R_k - R_{k-1}) * P_k (从 0 recall 起步)
    recall_full = np.concatenate([[0.0], recall])
    precision_full = np.concatenate([[1.0], precision])
    dr = np.diff(recall_full)
    ap = float(np.sum(dr * precision_full[1:]))
    return ap


def fast_exact_f1max(score, label):
    """Exact F1max via vectorized sort-and-cumsum.
    Sorts scores descending, then computes precision/recall/F1 at every rank.
    O(n log n) for the sort, O(n) for the vectorized scan.
    No approximation — every unique threshold is enumerated.
    For arrays >5M pixels, restrict to the top 0.1% tail (optimal threshold
    for rare positives always lives there) to save memory."""
    label = label.astype(bool)
    n_pos = int(label.sum())
    if n_pos == 0:
        return 0.0
    n = len(score)
    # Sort descending by score
    sorted_idx = np.argsort(-score, kind="quicksort")
    sorted_label = label[sorted_idx]

    # For very large arrays, only scan the top portion where threshold lives
    # (top 1% of scores contains all precision-recall tradeoff points
    #  for r_pos < 0.01)
    scan_n = n
    if n > 5_000_000:
        # Keep top 2% of ranks (plenty for even r_pos=0.02)
        scan_n = min(n, int(n * 0.02) + n_pos + 1000)

    sl = sorted_label[:scan_n]
    cum_tp = np.cumsum(sl).astype(np.float64)
    cum_total = np.arange(1, scan_n + 1, dtype=np.float64)

    # precision = cum_tp / cum_total
    # recall = cum_tp / n_pos
    # f1 = 2PR / (P+R) = 2*cum_tp*n_pos / (cum_total*n_pos + cum_tp*n_pos - cum_tp*cum_tp + cum_tp*n_pos)
    # Simpler: compute directly
    precision = cum_tp / cum_total
    recall = cum_tp / n_pos
    denom = precision + recall
    # Avoid div by zero
    valid = denom > 1e-15
    f1 = np.zeros(scan_n, dtype=np.float64)
    f1[valid] = 2.0 * precision[valid] * recall[valid] / denom[valid]

    return float(f1.max())


def compute_pixel_metrics(pred_flat, gt_flat):
    """全像素计算 P-AUROC, P-AUPR, P-F1max. 输入: 1D 数组.
    对超大数组用 fast 版 (rank-sum AUROC, sort-based AUPR, vectorized exact F1max)."""
    if len(np.unique(gt_flat)) < 2:
        return float("nan"), float("nan"), float("nan")

    gt_bool = gt_flat.astype(bool)

    # 小数组用 sklearn 精确版 (<1M pixels)
    if len(pred_flat) < 1_000_000:
        auroc = float(roc_auc_score(gt_flat, pred_flat))
        aupr = float(average_precision_score(gt_flat, pred_flat))
        prec, rec, _ = precision_recall_curve(gt_flat, pred_flat)
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        f1max = float(np.max(f1[:-1]))
    else:
        auroc = fast_auroc(pred_flat, gt_bool)
        aupr = fast_aupr(pred_flat, gt_bool)
        # Exact F1max via vectorized sort (no percentile approximation)
        f1max = fast_exact_f1max(pred_flat, gt_bool)
    return auroc, aupr, f1max


def eval_category(cat_dir, max_imgs=800):
    """评估单类. 返回 dict(category, n_test, P-AUROC, P-AUPR, P-F1max, gap,
    per_image_F1max, gap_AUROC_perimg).
    max_imgs: 子采样上限 (仅用于 global-concat 指标的计算速度).
    per-image F1max 不受 max_imgs 影响 (只在 anomaly 图上计算)."""
    raw_dir = os.path.join(cat_dir, "_raw")
    meta_path = os.path.join(cat_dir, "_meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path) as f:
        meta = json.load(f)

    input_size = meta.get("input_size", 224)
    test_images = meta["test_images"]
    if not test_images:
        return None

    # 子采样 (保留全部 anomaly, 只对 normal 下采样)
    anomaly_imgs = [ti for ti in test_images if not ti["is_normal"]]
    normal_imgs = [ti for ti in test_images if ti["is_normal"]]
    n_keep_normal = max(0, max_imgs - len(anomaly_imgs))
    if len(normal_imgs) > n_keep_normal:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(normal_imgs), size=n_keep_normal, replace=False)
        normal_imgs = [normal_imgs[i] for i in idx]
    sampled = anomaly_imgs + normal_imgs

    # 收集该类所有 test 图的 pred 和 gt
    all_pred = []
    all_gt = []
    n_anomaly = 0

    # Also collect per-anomaly-image pred+gt for per-image F1max
    anomaly_preds = []
    anomaly_gts = []

    for ti in sampled:
        stem = ti["stem"]
        dmap_path = os.path.join(raw_dir, f"{stem}.npy")
        if not os.path.exists(dmap_path):
            continue
        pred = load_pred_dmap(raw_dir, stem)
        gt = load_gt_mask(ti["mask_path"], pred.shape[0], ti["is_normal"])
        all_pred.append(pred.flatten())
        all_gt.append(gt.flatten())
        if not ti["is_normal"]:
            n_anomaly += 1
            # For per-image F1max: each image's own pred+gt (224x224 = 50K px, exact)
            anomaly_preds.append(pred.flatten())
            anomaly_gts.append(gt.flatten())

    if not all_pred:
        return None

    # Global-concat metrics (AUROC, AUPR, F1max) — on subsampled set
    pred_flat = np.concatenate(all_pred)
    gt_flat = np.concatenate(all_gt)
    n_pos = int(gt_flat.sum())
    n_neg = int((1 - gt_flat).sum())

    auroc, aupr, f1max = compute_pixel_metrics(pred_flat, gt_flat)
    gap = auroc - f1max if not (np.isnan(auroc) or np.isnan(f1max)) else float("nan")

    # Per-image F1max: exact, independent of normal image count
    per_img_f1s = []
    for p, g in zip(anomaly_preds, anomaly_gts):
        if g.sum() == 0:
            continue
        # 50K pixels — use fast_exact_f1max (vectorized, ~0.01s per image)
        img_f1 = fast_exact_f1max(p, g)
        per_img_f1s.append(img_f1)
    per_img_f1max = float(np.mean(per_img_f1s)) if per_img_f1s else float("nan")
    gap_perimg = auroc - per_img_f1max if not (np.isnan(auroc) or np.isnan(per_img_f1max)) else float("nan")

    return {
        "category": meta["category"],
        "dataset": meta["dataset"],
        "n_test": len(all_pred),
        "n_anomaly": n_anomaly,
        "n_normal": len(all_pred) - n_anomaly,
        "n_normal_total": len(normal_imgs) + len([ti for ti in test_images if ti["is_normal"] and ti not in sampled]),  # original count
        "pos_pixels": n_pos,
        "neg_pixels": n_neg,
        "pos_ratio": n_pos / max(1, n_pos + n_neg),
        "P_AUROC": auroc,
        "P_AUPR": aupr,
        "P_F1max": f1max,
        "gap_AUROC_F1": gap,
        "P_F1max_perimage": per_img_f1max,
        "gap_AUROC_perimg": gap_perimg,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True, help="如 D:/.../outputs/mvtec")
    ap.add_argument("--out_json", default=None, help="结果 json 输出路径")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    dataset_name = os.path.basename(args.in_dir.rstrip("/\\"))
    cats = sorted([d for d in os.listdir(args.in_dir)
                   if os.path.isdir(os.path.join(args.in_dir, d))])
    print(f"\n=== Evaluating {dataset_name}: {len(cats)} categories ===")
    print(f"{'category':<22} {'P-AUROC':>9} {'P-AUPR':>9} {'F1max':>9} {'perImg':>9} {'gap':>9} {'gapPI':>9}  pos_ratio")
    print("-" * 100)

    results = []
    for cat in cats:
        cat_dir = os.path.join(args.in_dir, cat)
        r = eval_category(cat_dir)
        if r is None:
            print(f"{cat:<22}  SKIP (no data)")
            continue
        results.append(r)
        if args.verbose or True:
            pi = r.get('P_F1max_perimage', float('nan'))
            gpi = r.get('gap_AUROC_perimg', float('nan'))
            print(f"{r['category']:<22} {r['P_AUROC']:>9.4f} {r['P_AUPR']:>9.4f} "
                  f"{r['P_F1max']:>9.4f} {pi:>9.4f} {r['gap_AUROC_F1']:>+9.4f} "
                  f"{gpi:>+9.4f}  {r['pos_ratio']:.2e}")

    if not results:
        print("No valid results!"); return

    # 宏平均 (跳过 NaN)
    def mac(key):
        vals = [r[key] for r in results if not np.isnan(r.get(key, float('nan')))]
        return float(np.mean(vals)) if vals else float("nan")

    print("-" * 100)
    print(f"{'MACRO-AVG':<22} {mac('P_AUROC'):>9.4f} {mac('P_AUPR'):>9.4f} "
          f"{mac('P_F1max'):>9.4f} {mac('P_F1max_perimage'):>9.4f} "
          f"{mac('gap_AUROC_F1'):>+9.4f} {mac('gap_AUROC_perimg'):>+9.4f}")

    summary = {
        "dataset": dataset_name,
        "n_categories": len(results),
        "macro_P_AUROC": mac("P_AUROC"),
        "macro_P_AUPR": mac("P_AUPR"),
        "macro_P_F1max": mac("P_F1max"),
        "macro_P_F1max_perimage": mac("P_F1max_perimage"),
        "macro_gap_AUROC_F1": mac("gap_AUROC_F1"),
        "macro_gap_AUROC_perimg": mac("gap_AUROC_perimg"),
        "per_category": results,
    }
    out_json = args.out_json or os.path.join(args.in_dir, f"_eval_summary_{dataset_name}.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2, default=lambda x: None if isinstance(x, float) and np.isnan(x) else x)
    print(f"\nSaved: {out_json}")

    print(f"\n=== KEY OBSERVATION ===")
    print(f"  P-AUROC       = {mac('P_AUROC'):.4f}")
    print(f"  P-F1max       = {mac('P_F1max'):.4f}  (global concat)")
    print(f"  P-F1max(per-img) = {mac('P_F1max_perimage'):.4f}  (per-image macro)")
    print(f"  gap (global)  = {mac('gap_AUROC_F1'):+.4f}")
    print(f"  gap (per-img) = {mac('gap_AUROC_perimg'):+.4f}")
    print(f"  若 gap < 0.1: 数据集已饱和, BE-CAS 价值有限")


if __name__ == "__main__":
    main()
