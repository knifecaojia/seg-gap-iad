"""D1: Recompute plateau_ratio (defect p99/p50) for all 15 halo_multicat
categories using FULL pixels (no sampling), to unify with _r3_bg_quantiles.

The old _halo_multicat.json used sampled pixels (5000 per image), which
truncated the tail and gave plateau=1.085 for audiojack. The full-pixel
version gives 1.34. This script recomputes all 15 categories with full
pixels and updates the JSON.

Output: overwrites plateau_ratio and E_defect fields in _halo_multicat.json
        (also stores the old values as plateau_ratio_sampled for audit)
"""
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
HALO_JSON = os.path.join(OUTPUTS, "_halo_multicat.json")
DATASET_DIR = {"mvtec": "mvtec", "mvtec_ad2": "mvtec_ad2", "visa": "visa",
               "realiad": "realiad", "variety": "variety"}
MAX_ANOMALY_IMGS = 40  # match original


def recompute_plateau(rec):
    """Recompute E_defect (mean) and plateau (p99/p50) using FULL defect pixels."""
    dataset = rec["dataset"]
    category = rec["category"]
    cat_dir = os.path.join(OUTPUTS, DATASET_DIR[dataset], category)
    meta_path = os.path.join(cat_dir, "_meta.json")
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
        halo = binary_dilation(gt_bool, iterations=5) & ~gt_bool
        bg = ~(gt_bool | halo)
        # FULL pixels (no sampling) — this is the key change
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

    p50 = float(np.percentile(defect_flat, 50))
    p99 = float(np.percentile(defect_flat, 99))
    plateau = p99 / p50 if p50 > 0 else float("nan")

    return {
        "E_defect": float(defect_flat.mean()),
        "E_halo": float(halo_flat.mean()) if halo_flat.size > 0 else float("nan"),
        "E_background": float(bg_flat.mean()) if bg_flat.size > 0 else float("nan"),
        "plateau_ratio": float(plateau),
        "defect_p50": p50,
        "defect_p99": p99,
        "n_defect_pixels": int(defect_flat.size),
    }


def main():
    with open(HALO_JSON) as f:
        recs = json.load(f)

    print(f"Recomputing plateau for {len(recs)} categories (FULL pixels)...")
    updated = []
    for i, rec in enumerate(recs):
        print(f"  [{i+1}/{len(recs)}] {rec['dataset']}/{rec['category']}...", flush=True)
        new = recompute_plateau(rec)
        if new is None:
            print(f"    SKIP (no data)")
            updated.append(rec)
            continue
        # Audit: store old values
        rec["plateau_ratio_sampled"] = rec.get("plateau_ratio", None)
        rec["E_defect_sampled"] = rec.get("E_defect", None)
        # Update with full-pixel values
        rec["plateau_ratio"] = new["plateau_ratio"]
        rec["E_defect"] = new["E_defect"]
        rec["E_halo"] = new["E_halo"]
        rec["E_background"] = new["E_background"]
        rec["defect_p50"] = new["defect_p50"]
        rec["defect_p99"] = new["defect_p99"]
        rec["n_defect_pixels"] = new["n_defect_pixels"]
        # Recompute halo_score (E_halo/E_defect)
        if new["E_defect"] > 0 and new["E_halo"] == new["E_halo"]:
            rec["halo_score"] = new["E_halo"] / new["E_defect"]
        updated.append(rec)
        print(f"    plateau: {rec.get('plateau_ratio_sampled',0):.3f} (sampled) -> {rec['plateau_ratio']:.3f} (full)")

    # Macro stats
    ok = [r for r in updated if "plateau_ratio" in r and r["plateau_ratio"] == r["plateau_ratio"]]
    plateaus = [r["plateau_ratio"] for r in ok if r["category"] != "can"]  # exclude can (NaN-ish)
    halos = [r["halo_score"] for r in ok if r.get("halo_score") and r["halo_score"] == r["halo_score"]]
    print(f"\n=== MACRO (full pixels) ===")
    print(f"  halo/defect ratio: {np.mean(halos):.3f} ± {np.std(halos):.3f} (n={len(halos)})")
    print(f"  plateau p99/p50:   {np.mean(plateaus):.3f} ± {np.std(plateaus):.3f} (n={len(plateaus)})")

    with open(HALO_JSON, "w") as f:
        json.dump(updated, f, indent=2)
    print(f"\nWrote {HALO_JSON}")


if __name__ == "__main__":
    main()
