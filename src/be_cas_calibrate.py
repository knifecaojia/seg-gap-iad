#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MVE Exp1: BE-CAS (Background Energy Calibration) 核心验证实验.

假设 (BE-CAS 核心洞察):
  PatchCore 等 IAD 方法的 P-AUROC 高 (信号能分级), 但 P-F1max 低 (分割差).
  根因: 正常区有"寄生背景能量" (parasitic background energy).
  方法: 用训练集正常图的平均异常图作为背景能量模板, 从测试图减去它.

本脚本实现 3 种 BE 估计方式 + lambda 网格搜索:
  A. offline-perclass: B_C = mean_{I∈Train_C} A(I)  (用该类训练集估计)
  B. online-selflow:  B(I) = quantile(A(I), 30%)   (用测试图自身低分位)
  C. none (baseline): 不校准, 直接用 A

  校准: A_cal(I) = max(0, A(I) - lambda * B)
  评估: 在 A_cal 上重新计算 P-AUROC / P-AUPR / P-F1max, 比较 gap 变化

输入:
  - patchcore_infer.py 的 test 输出目录 (<out>/<dataset>/<cat>/_raw/*.npy)
  - 训练集根目录 (用于方式 A)
输出:
  - 校准后的距离图 + 每个 lambda 的评估对比表

用法:
  python src/be_cas_calibrate.py \
      --in_dir outputs/mvtec \
      --train_root D:/datasets/MVTec_AD/extracted \
      --dataset mvtec \
      --methods offline_perclass online_selflow none \
      --lambdas 0.0 0.3 0.5 0.7 1.0 1.5
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve


# ============================================================================
# 复用 PatchCore (从 patchcore_infer 导入)
# ============================================================================
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir, data_dir
from patchcore_infer import PatchCore, list_mvtec, list_visa, load_gt_mask


# ============================================================================
# 三种背景能量估计
# ============================================================================
def compute_bg_offline_perclass(pc, train_paths, max_imgs=50):
    """方式 A: 用训练集正常图算平均距离图, 作为该类背景能量模板.
    返回 (224, 224) float32."""
    if not train_paths:
        return None
    # 子采样 (节省时间, 50 张足够稳定)
    if len(train_paths) > max_imgs:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(train_paths), size=max_imgs, replace=False)
        paths = [train_paths[i] for i in idx]
    else:
        paths = train_paths
    dmaps = []
    for p in paths:
        try:
            dmap, _ = pc.predict_image(p)
            dmaps.append(dmap)
        except Exception:
            pass
    if not dmaps:
        return None
    return np.mean(dmaps, axis=0).astype(np.float32)


def compute_bg_online_selflow(dmap, q=0.30):
    """方式 B: 用测试图自身低 30% 分位均值作为标量背景估计.
    返回 (224, 224) float32 (广播的标量场)."""
    val = float(np.quantile(dmap, q))
    return np.full_like(dmap, val, dtype=np.float32)


# ============================================================================
# 评估 (与 eval_seg.py 一致, 内联以支持校准后重算)
# ============================================================================
def eval_dmaps(dmaps, gts):
    """dmaps, gts: list of (H, W) arrays. 返回 (auroc, aupr, f1max)."""
    pred_flat = np.concatenate([d.flatten() for d in dmaps])
    gt_flat = np.concatenate([g.flatten() for g in gts])
    if len(np.unique(gt_flat)) < 2:
        return float("nan"), float("nan"), float("nan")
    auroc = float(roc_auc_score(gt_flat, pred_flat))
    aupr = float(average_precision_score(gt_flat, pred_flat))
    prec, rec, _ = precision_recall_curve(gt_flat, pred_flat)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    f1max = float(np.max(f1[:-1]))
    return auroc, aupr, f1max


# ============================================================================
# 主流程
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True, help="patchcore 输出根目录 (含 <dataset>/<cat>/)")
    ap.add_argument("--train_root", required=True, help="训练集根目录")
    ap.add_argument("--dataset", required=True, choices=["mvtec", "visa", "realiad"])
    ap.add_argument("--methods", nargs="+", default=["offline_perclass", "online_selflow", "none"],
                    choices=["offline_perclass", "online_selflow", "none"])
    ap.add_argument("--lambdas", nargs="+", type=float, default=[0.0, 0.3, 0.5, 0.7, 1.0, 1.5])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--visa_split_csv", default=os.path.join(data_dir(), "visa", "split_csv", "1cls.csv"))
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()

    dataset_dir = os.path.join(args.in_dir, args.dataset)
    cats = sorted([d for d in os.listdir(dataset_dir)
                   if os.path.isdir(os.path.join(dataset_dir, d))])
    print(f"\n=== BE-CAS Calibration on {args.dataset}: {len(cats)} categories ===")
    print(f"Methods: {args.methods}")
    print(f"Lambdas: {args.lambdas}")

    # 加载 PatchCore (复用已 fit 的 memory bank, 通过重新 fit)
    # 注意: 为了对训练集正常图算背景能量, 我们需要重新加载模型
    pc = None
    if "offline_perclass" in args.methods:
        print("Loading PatchCore for offline background estimation...")
        pc = PatchCore(device=args.device, input_size=224, coreset_ratio=0.1)

    all_results = []  # [(cat, method, lambda, auroc, aupr, f1max)]
    bg_templates = {}  # cat -> bg_map (for offline_perclass)

    for ci, cat in enumerate(cats):
        cat_dir = os.path.join(dataset_dir, cat)
        meta_path = os.path.join(cat_dir, "_meta.json")
        raw_dir = os.path.join(cat_dir, "_raw")
        if not os.path.exists(meta_path):
            continue
        with open(meta_path) as f:
            meta = json.load(f)
        test_images = meta["test_images"]

        # 加载所有 test 距离图 + GT
        dmaps, gts, valid = [], [], []
        for ti in test_images:
            stem = ti["stem"]
            dp = os.path.join(raw_dir, f"{stem}.npy")
            if not os.path.exists(dp): continue
            dmap = np.load(dp).astype(np.float32)
            # GT: normal 样本或无 mask -> 全零; 否则加载并二值化
            if ti["is_normal"] or not ti.get("mask_path"):
                gt = np.zeros(dmap.shape, dtype=np.uint8)
            else:
                gt_img = Image.open(ti["mask_path"]).convert("L")
                gt_img = gt_img.resize((dmap.shape[1], dmap.shape[0]), Image.NEAREST)
                gt = (np.asarray(gt_img) > 0).astype(np.uint8)
            dmaps.append(dmap); gts.append(gt); valid.append(ti)

        if not dmaps:
            print(f"[{ci+1}/{len(cats)}] {cat}: no data, skip"); continue

        # 基线评估 (lambda=0)
        base_auroc, base_aupr, base_f1max = eval_dmaps(dmaps, gts)
        base_gap = base_auroc - base_f1max if not np.isnan(base_auroc) else float("nan")

        print(f"\n[{ci+1}/{len(cats)}] {cat}: baseline AUROC={base_auroc:.4f} F1max={base_f1max:.4f} gap={base_gap:+.4f}")

        # 方式 A: offline_perclass (一次性算该类背景模板)
        bg_offline = None
        if "offline_perclass" in args.methods and pc is not None:
            train, _ = ([], [])
            if args.dataset == "mvtec":
                train, _ = list_mvtec(cat, args.train_root)
            elif args.dataset == "visa":
                train, _ = list_visa(cat, args.train_root, args.visa_split_csv)
            train_paths = [t[0] for t in train]
            if train_paths:
                # fit memory bank (per-class)
                try:
                    pc.fit(train_paths)
                    bg_offline = compute_bg_offline_perclass(pc, train_paths, max_imgs=50)
                    if bg_offline is not None:
                        # 归一化背景模板到 [0, 1] (与 dmap 量纲解耦)
                        bg_max = bg_offline.max()
                        if bg_max > 0:
                            bg_offline_norm = bg_offline / bg_max
                        else:
                            bg_offline_norm = bg_offline
                        bg_templates[cat] = {"raw_max": float(bg_max)}
                except Exception as e:
                    print(f"  offline BG FAIL: {e}")
                    bg_offline = None

        # 网格搜索 lambda
        for method in args.methods:
            if method == "none":
                continue
            for lam in args.lambdas:
                if lam == 0.0: continue  # lambda=0 == baseline
                cal_dmaps = []
                for idx, dmap in enumerate(dmaps):
                    if method == "offline_perclass":
                        if bg_offline is None:
                            cal_dmaps = None; break
                        bg = bg_offline_norm
                    elif method == "online_selflow":
                        bg = compute_bg_online_selflow(dmap, q=0.30)
                    else:
                        cal_dmaps = None; break
                    cal = np.maximum(0, dmap - lam * bg).astype(np.float32)
                    cal_dmaps.append(cal)
                if cal_dmaps is None or len(cal_dmaps) != len(dmaps):
                    continue
                auroc, aupr, f1max = eval_dmaps(cal_dmaps, gts)
                delta_f1 = f1max - base_f1max if not (np.isnan(f1max) or np.isnan(base_f1max)) else float("nan")
                print(f"  {method:<20} λ={lam:.2f}: AUROC={auroc:.4f} F1max={f1max:.4f} ΔF1={delta_f1:+.4f}")
                all_results.append({
                    "category": cat, "method": method, "lambda": lam,
                    "P_AUROC": auroc, "P_AUPR": aupr, "P_F1max": f1max,
                    "delta_F1_vs_base": delta_f1,
                })

        # 记录基线
        all_results.append({
            "category": cat, "method": "baseline", "lambda": 0.0,
            "P_AUROC": base_auroc, "P_AUPR": base_aupr, "P_F1max": base_f1max,
            "delta_F1_vs_base": 0.0,
        })

    # 汇总: 按 method+lambda 算宏平均
    print(f"\n\n=== MACRO-AVG SUMMARY ({args.dataset}) ===")
    print(f"{'method':<22} {'lambda':>7} {'P-AUROC':>9} {'P-AUPR':>9} {'P-F1max':>9} {'ΔF1':>9}")
    print("-" * 70)
    summary_rows = []
    # baseline
    base_f1s = [r["P_F1max"] for r in all_results if r["method"] == "baseline" and not np.isnan(r["P_F1max"])]
    base_macro_f1 = float(np.mean(base_f1s)) if base_f1s else float("nan")
    print(f"{'baseline':<22} {'0.0':>7} {'-':>9} {'-':>9} {base_macro_f1:>9.4f} {'0.000':>9}")
    summary_rows.append({"method": "baseline", "lambda": 0.0, "macro_P_F1max": base_macro_f1, "delta_F1": 0.0})

    for method in args.methods:
        if method == "none": continue
        for lam in args.lambdas:
            if lam == 0.0: continue
            rs = [r for r in all_results if r["method"] == method and abs(r["lambda"] - lam) < 1e-6]
            if not rs: continue
            f1s = [r["P_F1max"] for r in rs if not np.isnan(r["P_F1max"])]
            if not f1s: continue
            mf1 = float(np.mean(f1s))
            delta = mf1 - base_macro_f1 if not np.isnan(base_macro_f1) else float("nan")
            print(f"{method:<22} {lam:>7.2f} {'-':>9} {'-':>9} {mf1:>9.4f} {delta:>+9.4f}")
            summary_rows.append({"method": method, "lambda": lam, "macro_P_F1max": mf1, "delta_F1": delta})

    # 保存
    out_json = args.out_json or os.path.join(args.in_dir, f"_becas_calibration_{args.dataset}.json")
    with open(out_json, "w") as f:
        json.dump({
            "dataset": args.dataset,
            "n_categories": len(cats),
            "baseline_macro_P_F1max": base_macro_f1,
            "summary": summary_rows,
            "per_category_per_lambda": all_results,
        }, f, indent=2, default=lambda x: None if isinstance(x, float) and np.isnan(x) else x)
    print(f"\nSaved: {out_json}")

    # 关键判据
    print(f"\n=== BE-CAS MVE VERDICT ===")
    best = max(summary_rows, key=lambda r: r["macro_P_F1max"] if not np.isnan(r["macro_P_F1max"]) else -1)
    best_delta = best["delta_F1"]
    print(f"  Best config: {best['method']} λ={best['lambda']:.2f}, macro F1max={best['macro_P_F1max']:.4f}")
    print(f"  Improvement vs baseline: ΔF1 = {best_delta:+.4f}")
    if best_delta >= 0.03:
        print(f"  🟢 GREEN: BE-CAS validated, P-F1max improved by ≥0.03 -> 立项")
    elif best_delta >= 0.01:
        print(f"  🟡 YELLOW: marginal gain, consider data-specific narrative")
    else:
        print(f"  🔴 RED: no gain, background energy is not the bottleneck -> 转路径")


if __name__ == "__main__":
    main()
