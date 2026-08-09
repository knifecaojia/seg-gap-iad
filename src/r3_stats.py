"""S1+S2: Compute bootstrap 95% CI for per-dataset macro gap (Table 1)
and paired Wilcoxon signed-rank test for LVG-AD Δ (Table 7).

Output: outputs/_r3_stats.json
"""
import json
import os
import sys
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir

OUTPUTS = outputs_dir()

# === S1: Bootstrap CI for per-dataset macro gap ===
analysis = json.load(open(f"{OUTPUTS}/_analysis_5datasets.json"))
cats = analysis["per_category"]

from collections import defaultdict
by_ds = defaultdict(list)
for c in cats:
    ds = c.get("dataset", "?")
    g = c.get("gap", c.get("gap_AUROC_F1"))
    if g is not None:
        by_ds[ds].append(g)

rng = np.random.default_rng(42)
N_BOOT = 10000

print("=== S1: Bootstrap 95% CI for per-dataset macro gap ===")
gap_ci = {}
for ds in sorted(by_ds):
    vals = np.array(by_ds[ds])
    n = len(vals)
    boots = np.array([rng.choice(vals, n, replace=True).mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    gap_ci[ds] = {
        "n": n,
        "mean": float(vals.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci_str": f"[{lo:.3f}, {hi:.3f}]",
    }
    print(f"  {ds:12s}: n={n}, mean={vals.mean():.3f}, 95% CI [{lo:.3f}, {hi:.3f}]")

# === S2: Paired Wilcoxon for LVG-AD Δ ===
print("\n=== S2: Paired Wilcoxon signed-rank test for LVG-AD Δ ===")
lvg_files = {
    "mvtec": f"{OUTPUTS}/mvtec/_lvg_ad_K5_sigma5.0.json",
    "mvtec_ad2": f"{OUTPUTS}/mvtec_ad2/_lvg_ad_multiply_K5_sigma5.0.json",
    "visa": f"{OUTPUTS}/visa/_lvg_ad_multiply_K5_sigma5.0.json",
    "realiad": f"{OUTPUTS}/realiad/_lvg_ad_K5_sigma5.0.json",
    "variety": f"{OUTPUTS}/variety/_lvg_ad_multiply_K5_sigma5.0.json",
}

lvg_tests = {}
for ds, path in lvg_files.items():
    try:
        d = json.load(open(path))
    except FileNotFoundError:
        # try alternate
        import glob
        alts = glob.glob(f"{OUTPUTS}/{ds}/_lvg_ad*.json")
        if not alts:
            print(f"  {ds}: no LVG file found")
            continue
        d = json.load(open(alts[0]))
    results = d.get("results", [])
    deltas = [r["delta"] for r in results if "delta" in r and r["delta"] == r["delta"]]
    if len(deltas) < 5:
        print(f"  {ds}: only {len(deltas)} categories, skipping test")
        lvg_tests[ds] = {"n": len(deltas), "mean_delta": float(np.mean(deltas)) if deltas else None}
        continue
    # Wilcoxon: test if delta is significantly different from 0
    try:
        stat, pval = stats.wilcoxon(deltas)
        # Also paired t-test
        t_stat, t_pval = stats.ttest_1samp(deltas, 0)
        significant = pval < 0.05
        lvg_tests[ds] = {
            "n": len(deltas),
            "mean_delta": float(np.mean(deltas)),
            "wilcoxon_stat": float(stat),
            "wilcoxon_p": float(pval),
            "ttest_p": float(t_pval),
            "significant_at_0.05": bool(significant),
        }
        sig_str = "***" if pval < 0.001 else ("**" if pval < 0.01 else ("*" if pval < 0.05 else "ns"))
        print(f"  {ds:12s}: n={len(deltas)}, mean Δ={np.mean(deltas):+.4f}, Wilcoxon p={pval:.4f} {sig_str}")
    except Exception as e:
        print(f"  {ds}: test failed ({e})")

out = {"gap_bootstrap_ci": gap_ci, "lvg_wilcoxon": lvg_tests}
with open(f"{OUTPUTS}/_r3_stats.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"\nWrote {OUTPUTS}/_r3_stats.json")
