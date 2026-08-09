"""Compute background energy quantiles for audiojack to enrich tab_plateau.
Addresses R3 #3/#4: tab_plateau lacks bg absolute quantiles and operating threshold."""
import json
import os
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir
from eval_seg import load_pred_dmap, load_gt_mask

OUTPUTS = outputs_dir()
CAT_DIR = os.path.join(OUTPUTS, "realiad", "audiojack")
MAX_IMGS = 80  # enough for stable percentiles

with open(os.path.join(CAT_DIR, "_meta.json")) as f:
    meta = json.load(f)

anomaly = [ti for ti in meta["test_images"] if not ti["is_normal"]]
normal = [ti for ti in meta["test_images"] if ti["is_normal"]]
rng = np.random.default_rng(42)
if len(anomaly) > MAX_IMGS:
    anomaly = [anomaly[i] for i in rng.choice(len(anomaly), MAX_IMGS, replace=False)]
if len(normal) > MAX_IMGS:
    normal = [normal[i] for i in rng.choice(len(normal), MAX_IMGS, replace=False)]

def collect(imgs, want_gt=False):
    preds, gts = [], []
    for ti in imgs:
        stem = ti["stem"]
        p = os.path.join(CAT_DIR, "_raw", f"{stem}.npy")
        if not os.path.exists(p): continue
        d = load_pred_dmap(os.path.join(CAT_DIR, "_raw"), stem)
        preds.append(d.flatten())
        if want_gt:
            g = load_gt_mask(ti["mask_path"], d.shape[0], ti["is_normal"])
            gts.append(g.flatten())
    return np.concatenate(preds), (np.concatenate(gts) if want_gt else None)

# Anomaly images: defect region + halo region
anom_pred, anom_gt = collect(anomaly, want_gt=True)
defect_mask = anom_gt.astype(bool)
halo_mask = (binary_dilation(anom_gt.reshape(-1, 224*224).sum(0).reshape(224,224) if anom_gt.size > 224*224 else anom_gt[:224*224].reshape(224,224), iterations=5).flatten().astype(bool) if anom_gt.size == len(anom_pred) else None)

# Simpler: recompute halo per image
defect_scores = anom_pred[defect_mask]

# Background: all NORMAL image pixels (the far-field, true background distribution)
norm_pred, _ = collect(normal, want_gt=False)

def quantiles(arr, name):
    qs = [50, 90, 99, 99.9, 100]
    vals = np.percentile(arr, qs)
    print(f"{name}: n={len(arr):,}, mean={arr.mean():.3f}")
    for q, v in zip(qs, vals):
        print(f"  p{q}: {v:.3f}")
    print(f"  max: {arr.max():.3f}")
    return {f"p{q}": float(v) for q, v in zip(qs, vals)}, float(arr.mean()), float(arr.max())

print("="*60)
print("AUDIOJACK ENERGY DISTRIBUTION")
print("="*60)
def_q, def_mean, def_max = quantiles(defect_scores, "DEFECT region (anomaly imgs)")
print()
bg_q, bg_mean, bg_max = quantiles(norm_pred, "BACKGROUND (normal imgs, all pixels)")

# Operating threshold: p99.9 of ALL pixels in the concatenated test set (anomaly+normal)
all_pred = np.concatenate([anom_pred, norm_pred])
all_gt = np.concatenate([anom_gt, np.zeros_like(anom_gt)])
# Find optimal threshold (max F1) — this is p*
from eval_seg import fast_exact_f1max
# rank-based
order = np.argsort(-all_pred)
sl = all_gt[order]
n_pos = all_gt.sum()
cum_tp = np.cumsum(sl).astype(float)
cum_tot = np.arange(1, len(sl)+1, dtype=float)
prec = cum_tp / cum_tot
rec = cum_tp / n_pos
f1 = 2*prec*rec/(prec+rec+1e-12)
best = int(np.argmax(f1))
p_star_threshold = float(all_pred[order[best]])
# what percentile is this threshold?
p_star_percentile = float((all_pred < p_star_threshold).mean() * 100)
print()
print(f"OPERATING THRESHOLD p* (optimal F1):")
print(f"  threshold value: {p_star_threshold:.3f}")
print(f"  = {p_star_percentile:.2f}th percentile of all test pixels")
print(f"  optimal F1 at p*: {f1[best]:.4f}")

# Also p99.9 of normal pixels (deployment threshold)
deploy_thr = float(np.percentile(norm_pred, 99.9))
print(f"  deployment threshold (normal p99.9): {deploy_thr:.3f}")

# Save
out = {
    "defect": {"mean": def_mean, "max": def_max, **def_q},
    "background_normal": {"mean": bg_mean, "max": bg_max, **bg_q},
    "operating_threshold_p_star": p_star_threshold,
    "p_star_percentile": p_star_percentile,
    "deployment_threshold_normal_p99.9": deploy_thr,
    "ratio_defect_p99_bg_p99": def_q["p99"] / bg_q["p99"],
    "ratio_defect_mean_bg_mean": def_mean / bg_mean,
}
with open(os.path.join(OUTPUTS, "_r3_bg_quantiles.json"), "w") as f:
    json.dump(out, f, indent=2)
print(f"\nWrote outputs/_r3_bg_quantiles.json")
