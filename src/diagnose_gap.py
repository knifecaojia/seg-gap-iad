#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MVE gap 根因诊断 (BE-CAS 失败后的反思工具).

问题: PatchCore 在 MVTec 上 P-AUROC=0.97 但 P-F1max=0.65, gap=+0.32.
      BE-CAS (减背景能量) 只提升 +0.002, 几乎无效.
      gap 的真正来源是什么?

本脚本把 gap 分解为 3 个候选来源:

  源 A: per-image 自适应阈值 vs 全局最优阈值
        - 若 per-image Otsu 后 F1 显著高于全局 F1max, 说明 gap 来自"全局阈值不通用"
        - BE-CAS 治不了这个, 但 per-image 阈值能治

  源 B: 背景寄生响应 (这是 BE-CAS 假设的源)
        - 比较 P-AUROC 和 P-AUPR: AUROC 高但 AUPR 低, 说明背景有大量假正
        - 看 normal 样本的 dmap 分布 (mean/percentile): 若 normal 也有 0.3+ 的归一化响应, 说明 BE-CAS 假设成立
        - 若 normal 响应接近 0, 说明 BE-CAS 假设错误

  源 C: GT mask 边界 vs 预测边界的空间对齐
        - 计算"缺陷中心区域 F1"vs"缺陷边界区域 F1", 若中心高边界低, 说明 gap 来自边界歧义
        - 用 mask erode/dilate 制造中心和边界区, 分别评估

用法:
  python src/diagnose_gap.py --in_dir outputs/mvtec
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, binary_dilation
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, f1_score


def load_pred(raw_dir, stem):
    return np.load(os.path.join(raw_dir, f"{stem}.npy")).astype(np.float32)


def load_gt(ti, shape):
    if ti["is_normal"] or not ti.get("mask_path"):
        return np.zeros(shape, dtype=np.uint8)
    img = Image.open(ti["mask_path"]).convert("L")
    img = img.resize((shape[1], shape[0]), Image.NEAREST)
    return (np.asarray(img) > 0).astype(np.uint8)


def f1max_from_pred_gt(pred_flat, gt_flat):
    if len(np.unique(gt_flat)) < 2:
        return float("nan")
    prec, rec, _ = precision_recall_curve(gt_flat, pred_flat)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(np.max(f1[:-1]))


def source_a_perimage_threshold(dmaps, gts):
    """源 A: per-image Otsu 阈值 vs 全局 F1max.
    对每张 anomaly 图, 用 Otsu 自适应阈值算 F1, 然后平均.
    返回 (global_f1max, perimage_f1_mean)."""
    # 全局 F1max
    all_pred = np.concatenate([d.flatten() for d in dmaps])
    all_gt = np.concatenate([g.flatten() for g in gts])
    global_f1max = f1max_from_pred_gt(all_pred, all_gt)

    # per-image F1 (只在有正样本的图上算)
    per_image_f1s = []
    for d, g in zip(dmaps, gts):
        if g.sum() == 0:
            continue  # normal 图不算
        # Otsu 阈值 (在 Otsu 之上一点)
        try:
            threshold = _otsu(d.flatten())
            if threshold is None:
                continue
            pred_bin = (d > threshold).astype(np.uint8)
            f1 = f1_score(g.flatten(), pred_bin.flatten(), zero_division=0)
            per_image_f1s.append(f1)
        except Exception:
            pass
    perimage_mean = float(np.mean(per_image_f1s)) if per_image_f1s else float("nan")
    return global_f1max, perimage_mean


def _otsu(arr_flat, nbins=256):
    """简化 Otsu 阈值. arr_flat: 1D float."""
    if arr_flat.max() == arr_flat.min():
        return None
    hist, edges = np.histogram(arr_flat, bins=nbins)
    hist = hist.astype(float)
    total = hist.sum()
    if total == 0: return None
    prob = hist / total
    cumsum = np.cumsum(prob)
    cummean = np.cumsum(prob * np.arange(nbins))
    global_mean = cummean[-1]
    # between-class variance
    denom = cumsum * (1 - cumsum)
    denom[denom < 1e-12] = 1e-12
    sigma_b = ((global_mean * cumsum - cummean) ** 2) / denom
    # 最大方差的 bin
    idx = np.argmax(sigma_b[:-1])  # 排除末尾
    threshold = edges[idx + 1]
    return float(threshold)


def source_b_background_response(dmaps, gts, is_normals):
    """源 B: 评估背景寄生响应强度.
    比较 normal 样本的 dmap 响应 vs anomaly 样本缺陷区响应."""
    normal_dmaps = [d for d, n in zip(dmaps, is_normals) if n]
    anomaly_dmaps_with_pos = []
    for d, g, n in zip(dmaps, gts, is_normals):
        if n: continue
        if g.sum() > 0:
            # 取缺陷区的 dmap 值
            pos_vals = d[g > 0]
            anomaly_dmaps_with_pos.append(pos_vals)

    if not normal_dmaps or not anomaly_dmaps_with_pos:
        return None

    # normal 图的 dmap 统计 (归一化到 [0,1] by per-class max)
    all_d = np.concatenate([d.flatten() for d in dmaps])
    dmax = float(np.percentile(all_d, 99))  # 用 99 分位避免极值
    if dmax < 1e-9: dmax = float(all_d.max())

    normal_flat = np.concatenate([d.flatten() for d in normal_dmaps])
    normal_norm = normal_flat / dmax
    anomaly_pos = np.concatenate(anomaly_dmaps_with_pos) / dmax

    return {
        "normal_response_mean": float(normal_norm.mean()),
        "normal_response_p95": float(np.percentile(normal_norm, 95)),
        "anomaly_pos_mean": float(anomaly_pos.mean()),
        "anomaly_pos_p50": float(np.median(anomaly_pos)),
        "separation_ratio": float(anomaly_pos.mean() / (normal_norm.mean() + 1e-9)),
        # 若 separation_ratio > 3: BE-CAS 假设成立 (背景和缺陷能量差距大)
        # 若 separation_ratio < 1.5: BE-CAS 假设错误 (背景和缺陷能量差不多)
    }


def source_c_boundary_effect(dmaps, gts):
    """源 C: 缺陷中心 vs 边界的 F1 差距.
    对每个 GT mask, 用 erode 得到核心区, dilate-erode 得到边界环."""
    # 把所有图拼起来, 但分别评估中心和边界
    center_preds, center_gts = [], []
    boundary_preds, boundary_gts = [], []
    for d, g in zip(dmaps, gts):
        if g.sum() < 10: continue  # normal 或极小缺陷跳过
        # erode (核心区)
        eroded = binary_erosion(g, iterations=3)
        # dilate - erode (边界环, 厚度 6 像素)
        dilated = binary_dilation(g, iterations=3)
        boundary = dilated & ~eroded & (g | ~g)  # 简化: 直接用 dilated 减 eroded
        boundary = (dilated.astype(np.uint8) - eroded.astype(np.uint8)) > 0

        if eroded.sum() > 0:
            center_preds.append(d[eroded > 0])
            center_gts.append(np.ones(eroded.sum(), dtype=np.uint8))
        if boundary.sum() > 0:
            boundary_preds.append(d[boundary])
            # 边界区 GT 视为部分正
            boundary_gts.append(g[boundary])

    if not center_preds or not boundary_preds:
        return None

    # 中心区: 看预测值均值 (越高越好)
    center_vals = np.concatenate(center_preds)
    boundary_data = np.concatenate(boundary_preds)
    boundary_labels = np.concatenate(boundary_gts)

    return {
        "center_response_mean": float(center_vals.mean()),
        "boundary_pos_response": float(boundary_data[boundary_labels > 0].mean()) if (boundary_labels > 0).sum() > 0 else 0.0,
        "boundary_neg_response": float(boundary_data[boundary_labels == 0].mean()) if (boundary_labels == 0).sum() > 0 else 0.0,
        # 中心响应应明显高于边界响应, 否则说明缺陷中心本身就不够显著
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cats = sorted([d for d in os.listdir(args.in_dir)
                   if os.path.isdir(os.path.join(args.in_dir, d))])
    print(f"\n=== Gap Root-Cause Diagnosis on {os.path.basename(args.in_dir)}: {len(cats)} cats ===\n")
    print(f"{'category':<14} {'gap':>7} | {'srcA_global':>11} {'srcA_perimg':>12} {'Δ':>7} | "
          f"{'srcB_sep':>8} {'normal_r':>9} | {'srcC_center':>11} {'boundary':>9}")
    print("-" * 110)

    all_results = []
    for cat in cats:
        cat_dir = os.path.join(args.in_dir, cat)
        meta_path = os.path.join(cat_dir, "_meta.json")
        raw_dir = os.path.join(cat_dir, "_raw")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path) as f:
            meta = json.load(f)

        dmaps, gts, is_normals = [], [], []
        for ti in meta["test_images"]:
            stem = ti["stem"]
            dp = os.path.join(raw_dir, f"{stem}.npy")
            if not os.path.exists(dp): continue
            d = load_pred(raw_dir, stem)
            g = load_gt(ti, d.shape)
            dmaps.append(d); gts.append(g); is_normals.append(ti["is_normal"])

        if len(dmaps) < 5: continue

        # 全像素 AUROC + gap
        all_pred = np.concatenate([d.flatten() for d in dmaps])
        all_gt = np.concatenate([g.flatten() for g in gts])
        if len(np.unique(all_gt)) < 2: continue
        auroc = float(roc_auc_score(all_gt, all_pred))
        aupr = float(average_precision_score(all_gt, all_pred))
        f1max_g = f1max_from_pred_gt(all_pred, all_gt)
        gap = auroc - f1max_g

        # 源 A: per-image Otsu
        global_f1, perimg_f1 = source_a_perimage_threshold(dmaps, gts)
        src_a_delta = (perimg_f1 - global_f1) if not (np.isnan(perimg_f1) or np.isnan(global_f1)) else float("nan")

        # 源 B: 背景响应强度
        src_b = source_b_background_response(dmaps, gts, is_normals)
        sep_ratio = src_b["separation_ratio"] if src_b else float("nan")
        normal_r = src_b["normal_response_mean"] if src_b else float("nan")

        # 源 C: 边界效应
        src_c = source_c_boundary_effect(dmaps, gts)
        center_r = src_c["center_response_mean"] if src_c else float("nan")
        boundary_r = src_c["boundary_pos_response"] if src_c else float("nan")

        print(f"{cat:<14} {gap:>+7.3f} | {global_f1:>11.4f} {perimg_f1:>12.4f} {src_a_delta:>+7.3f} | "
              f"{sep_ratio:>8.2f} {normal_r:>9.3f} | {center_r:>11.3f} {boundary_r:>9.3f}")

        all_results.append({
            "category": cat, "AUROC": auroc, "AUPR": aupr, "F1max": global_f1, "gap": gap,
            "src_a_global_f1": global_f1, "src_a_perimage_f1": perimg_f1, "src_a_delta": src_a_delta,
            "src_b_separation": sep_ratio, "src_b_normal_response": normal_r,
            "src_c_center_response": center_r, "src_c_boundary_response": boundary_r,
        })

    # 宏平均 + 总结
    if not all_results:
        print("No valid categories."); return

    def mn(key): return float(np.nanmean([r[key] for r in all_results]))
    print("-" * 110)
    print(f"{'MACRO':<14} {mn('gap'):>+7.3f} | {mn('src_a_global_f1'):>11.4f} {mn('src_a_perimage_f1'):>12.4f} "
          f"{mn('src_a_delta'):>+7.3f} | {mn('src_b_separation'):>8.2f} {mn('src_b_normal_response'):>9.3f} | "
          f"{mn('src_c_center_response'):>11.3f} {mn('src_c_boundary_response'):>9.3f}")

    print(f"\n=== DIAGNOSIS VERDICT ===")
    print(f"  Source A (per-image threshold): ΔF1 = {mn('src_a_delta'):+.4f}")
    print(f"    {'🟢 significant' if mn('src_a_delta') > 0.05 else '🟡 small' if mn('src_a_delta') > 0.02 else '🔴 negligible'}")
    print(f"  Source B (background response): separation = {mn('src_b_separation'):.2f}, normal_response = {mn('src_b_normal_response'):.3f}")
    print(f"    {'🟢 BE-CAS assumption HOLDS (sep>3)' if mn('src_b_separation') > 3 else '🟡 weak separation' if mn('src_b_separation') > 1.5 else '🔴 BE-CAS assumption FALSE'}")
    print(f"  Source C (boundary effect): center = {mn('src_c_center_response'):.3f}, boundary = {mn('src_c_boundary_response'):.3f}")
    center_to_boundary = mn('src_c_center_response') / (mn('src_c_boundary_response') + 1e-9)
    print(f"    center/boundary ratio = {center_to_boundary:.2f}  {'🟢 strong center' if center_to_boundary > 1.5 else '🟡 diffuse'}")

    print(f"\n=== CONCLUSION ===")
    if mn('src_a_delta') > 0.05:
        print(f"  → gap 主要来源是【全局阈值不适配】, per-image 自适应阈值能解决.")
        print(f"  → BE-CAS 不是对的解法, 但 'per-image adaptive thresholding' 论文方向可行.")
    if mn('src_b_separation') > 3:
        print(f"  → BE-CAS 假设成立 (背景响应 vs 缺陷响应有 3x+ 差距).")
        print(f"  → MVTec 失败可能是实现问题, Real-IAD 上可能 work.")
    elif mn('src_b_separation') < 1.5:
        print(f"  → BE-CAS 假设错误 (背景响应 ≈ 缺陷响应).")
        print(f"  → 即使在 Real-IAD 上 BE-CAS 也大概率失败. 建议转路径.")

    out_json = os.path.join(args.in_dir, f"_gap_diagnosis_{os.path.basename(args.in_dir)}.json")
    # 只对数值字段算 macro
    numeric_keys = [k for k, v in all_results[0].items() if isinstance(v, (int, float))]
    with open(out_json, "w") as f:
        json.dump({"results": all_results,
                   "macro": {k: mn(k) for k in numeric_keys}}, f, indent=2,
                  default=lambda x: None if isinstance(x, float) and np.isnan(x) else x)
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()
