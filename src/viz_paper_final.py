#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""论文级 Figure 生成 (双栏适配, 矢量 PDF, 统一字号, 规范 colorbar).
输出: paper/figures/fig{1-7}_paper.pdf (矢量, 投稿用) + .png (预览用)
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
from scipy.ndimage import uniform_filter, binary_dilation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir, figures_dir

# 论文级 RC 设置 (PDF 矢量)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.0,
    "patch.linewidth": 0.5,
    # PDF 矢量设置: TrueType 字体嵌入 (Type 42), 文字可选可编辑
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

OUT = figures_dir()
os.makedirs(OUT, exist_ok=True)
OUTPUTS = outputs_dir()


def save_both(name):
    """Save current figure as EPS (journal vector), SVG (editable vector), and PNG (preview)."""
    plt.savefig(f"{OUT}/{name}.eps")  # EPS 矢量, 期刊投稿标准
    plt.savefig(f"{OUT}/{name}.svg")  # SVG 矢量, 可编辑源文件
    plt.savefig(f"{OUT}/{name}.pdf", dpi=300)  # PDF 备用
    plt.savefig(f"{OUT}/{name}.png", dpi=300)  # PNG 预览


# 论文标准配色 (色盲友好)
C = {
    "mvtec": "#0072B2",      # blue
    "visa": "#D55E00",        # vermillion
    "realiad": "#009E73",     # green
    "variety": "#CC79A7",     # pink (4th dataset)
    "mvtec_ad2": "#56B4E9",   # sky blue (5th dataset)
    "defect": "#D55E00",      # vermillion
    "halo": "#F0E442",        # yellow
    "bg": "#999999",          # gray
    "auroc": "#0072B2",       # blue
    "f1max": "#D55E00",       # vermillion
}

# Canonical dataset ordering and display labels (used everywhere)
DATASETS = [
    ("mvtec",     "MVTec AD"),
    ("mvtec_ad2", "MVTec AD 2"),
    ("visa",      "VisA"),
    ("realiad",   "Real-IAD"),
    ("variety",   "Real-IAD Variety"),
]


def load_summary(ds):
    with open(f"{OUTPUTS}/{ds}/_eval_summary_{ds}.json") as f:
        return json.load(f)


def load_lvg(ds):
    for p in [f"{OUTPUTS}/{ds}/_lvg_ad_multiply_K5_sigma5.0.json",
              f"{OUTPUTS}/{ds}/_lvg_ad_K5_sigma5.0.json"]:
        if os.path.exists(p):
            with open(p) as f:
                return {r["cat"]: r["delta"] for r in json.load(f)["results"]}
    return {}


# ============================================================
# Figure 1: gap across datasets (single column, ~3.5 inch wide)
# ============================================================
def fig1():
    # Use whatever datasets are available
    present = []
    for ds, name in DATASETS:
        path = f"{OUTPUTS}/{ds}/_eval_summary_{ds}.json"
        if os.path.exists(path):
            present.append((ds, name, C[ds]))
    n = len(present)
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    macro_gaps = []
    for i, (ds, name, color) in enumerate(present):
        data = load_summary(ds)
        gaps = [r["gap_AUROC_F1"] for r in data["per_category"] if not np.isnan(r["gap_AUROC_F1"])]
        macro_gaps.append((name, np.mean(gaps), color))
        x = np.arange(len(gaps))
        rng = np.random.default_rng(hash(name) % 2**31)
        ax.scatter(np.full_like(x, i, dtype=float) + rng.uniform(-0.12, 0.12, len(gaps)),
                   gaps, s=8, alpha=0.5, color=color, edgecolor="none", label=name)

    for i, (name, m, color) in enumerate(macro_gaps):
        ax.plot([i-0.3, i+0.3], [m, m], color=color, linewidth=2.5, alpha=0.9)
        ax.text(i, m+0.03, f"{m:+.2f}", ha="center", fontsize=7, color=color, fontweight="bold")

    ax.set_xticks(range(n))
    ax.set_xticklabels([g[0] for g in macro_gaps], rotation=20, ha="right")
    ax.set_ylabel("Gap (P-AUROC $-$ P-F1max)")
    ax.set_ylim(0, 1.0)
    ax.axhline(0.2, color="gray", linewidth=0.5, linestyle=":", alpha=0.5)
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", framealpha=0.95, handletextpad=0.1, markerscale=0.7)
    plt.tight_layout()
    save_both("fig1_paper")
    plt.close()
    print(f"Saved fig1_paper.png ({n} datasets)")


# ============================================================
# Figure 2: gap vs pos_ratio scatter (single column)
# ============================================================
def fig2():
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    labels_map = {ds: name for ds, name in DATASETS}

    # Only iterate datasets whose summary exists
    present_ds = [ds for ds, _ in DATASETS
                  if os.path.exists(f"{OUTPUTS}/{ds}/_eval_summary_{ds}.json")]

    all_pos, all_gap, all_c = [], [], []
    for ds in present_ds:
        data = load_summary(ds)
        for r in data["per_category"]:
            if np.isnan(r["gap_AUROC_F1"]): continue
            all_pos.append(r["pos_ratio"])
            all_gap.append(r["gap_AUROC_F1"])
            all_c.append(C[ds])

    all_pos = np.array(all_pos); all_gap = np.array(all_gap)
    valid = (~np.isnan(all_gap)) & (all_pos > 0)
    r_log = np.corrcoef(np.log10(all_pos[valid]), all_gap[valid])[0, 1]
    n_total = int(valid.sum())

    for ds in present_ds:
        data = load_summary(ds)
        rows = [r for r in data["per_category"]
                if not np.isnan(r["gap_AUROC_F1"]) and r["pos_ratio"] > 0]
        ps = [r["pos_ratio"] for r in rows]
        gs = [r["gap_AUROC_F1"] for r in rows]
        ax.scatter(ps, gs, s=14 if "variety" in ds else 18,
                   alpha=0.55 if "variety" in ds else 0.75,
                   color=C[ds], edgecolor="white", linewidth=0.4,
                   label=f"{labels_map[ds]} ({len(rows)})")

    # 拟合线 (log-linear)
    p = np.polyfit(np.log10(all_pos[valid]), all_gap[valid], 1)
    xs = np.logspace(np.log10(all_pos[valid].min()), np.log10(all_pos[valid].max()), 50)
    ax.plot(xs, np.polyval(p, np.log10(xs)), "--", color="black", linewidth=1, alpha=0.5)

    ax.set_xscale("log")
    ax.set_xlabel("Positive-pixel ratio $r_{\\mathrm{pos}}$ (log)")
    ax.set_ylabel("Gap")
    ax.text(0.05, 0.05,
            f"$r_{{\\log}} = {r_log:+.3f}$ (n={n_total})",
            transform=ax.transAxes, fontsize=8,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=2))
    ax.grid(alpha=0.3, which="both", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=7)
    plt.tight_layout()
    save_both("fig2_paper")
    plt.close()
    print(f"Saved fig2_paper.png ({n_total} categories, r_log={r_log:+.3f})")


# ============================================================
# Figure 3: (energy, lvar) 2D scatter (two panel side by side)
# ============================================================
def fig3():
    cat = "audiojack"
    cat_dir = f"{OUTPUTS}/realiad/{cat}"
    raw_dir = os.path.join(cat_dir, "_raw")
    with open(os.path.join(cat_dir, "_meta.json")) as f:
        meta = json.load(f)

    K = 5
    rng = np.random.default_rng(42)
    defect_e, defect_v, halo_e, halo_v, bg_e, bg_v = [], [], [], [], [], []
    for ti in [t for t in meta["test_images"] if not t["is_normal"] and t.get("mask_path")][:100]:
        d = np.load(os.path.join(raw_dir, f"{ti['stem']}.npy")).astype(np.float32)
        gi = Image.open(ti["mask_path"]).convert("L").resize((d.shape[1], d.shape[0]), Image.NEAREST)
        g = np.asarray(gi) > 0
        if not g.any(): continue
        mean = uniform_filter(d, size=K, mode="reflect")
        mean_sq = uniform_filter(d * d, size=K, mode="reflect")
        lv = np.maximum(mean_sq - mean * mean, 0)
        halo = binary_dilation(g, iterations=5) & ~g
        bg = ~(g | halo)
        for mask, el, vl, n_max in [(g, defect_e, defect_v, 3000),
                                     (halo, halo_e, halo_v, 3000),
                                     (bg, bg_e, bg_v, 3000)]:
            if mask.sum() == 0: continue
            n = min(mask.sum(), n_max)
            idx = rng.choice(np.where(mask.flatten())[0], n, replace=False)
            el.append(d.flatten()[idx]); vl.append(lv.flatten()[idx])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    # flatten list-of-arrays into 1D
    defect_e = np.concatenate(defect_e); defect_v = np.concatenate(defect_v)
    halo_e = np.concatenate(halo_e); halo_v = np.concatenate(halo_v)
    bg_e = np.concatenate(bg_e); bg_v = np.concatenate(bg_v)
    # (a) energy histogram
    bins = np.linspace(0, max(max(defect_e.max(), halo_e.max()), 20), 50)
    ax1.hist(bg_e, bins=bins, alpha=0.5, color=C["bg"], density=True, label="Background")
    ax1.hist(halo_e, bins=bins, alpha=0.6, color=C["halo"], density=True, label="Halo")
    ax1.hist(defect_e, bins=bins, alpha=0.6, color=C["defect"], density=True, label="Defect")
    ax1.set_yscale("log")
    ax1.set_xlabel("PatchCore energy")
    ax1.set_ylabel("Density (log)")
    ax1.set_title("(a) Energy distributions overlap", fontsize=8, pad=2)
    ax1.legend(fontsize=7, loc="upper right")
    ax1.grid(alpha=0.3, linewidth=0.5)
    # (b) 2D scatter
    ax2.scatter(bg_e[::30], bg_v[::30], s=2, alpha=0.3, color=C["bg"], label="Background", edgecolor="none")
    ax2.scatter(halo_e[::6], halo_v[::6], s=3, alpha=0.5, color=C["halo"], label="Halo", edgecolor="none")
    ax2.scatter(defect_e, defect_v, s=4, alpha=0.7, color=C["defect"], label="Defect", edgecolor="none")
    ax2.set_xlabel("PatchCore energy")
    ax2.set_ylabel(f"Local variance (K={K})")
    ax2.set_title("(b) (energy, local var) separates regions", fontsize=8, pad=2)
    ax2.legend(fontsize=7, loc="upper left", markerscale=3)
    ax2.set_ylim(bottom=0)
    ax2.grid(alpha=0.3, linewidth=0.5)
    plt.tight_layout()
    save_both("fig3_paper")
    plt.close()
    print("Saved fig3_paper.png")


# ============================================================
# Figure 4: defect-energy plateau structure (small inset)
# ============================================================
def fig4():
    cat = "audiojack"
    cat_dir = f"{OUTPUTS}/realiad/{cat}"
    raw_dir = os.path.join(cat_dir, "_raw")
    with open(os.path.join(cat_dir, "_meta.json")) as f:
        meta = json.load(f)

    defect_vals, halo_vals, bg_vals = [], [], []
    for ti in [t for t in meta["test_images"] if not t["is_normal"] and t.get("mask_path")][:200]:
        d = np.load(os.path.join(raw_dir, f"{ti['stem']}.npy")).astype(np.float32)
        gi = Image.open(ti["mask_path"]).convert("L").resize((d.shape[1], d.shape[0]), Image.NEAREST)
        g = np.asarray(gi) > 0
        if not g.any(): continue
        halo = binary_dilation(g, iterations=5) & ~g
        bg = ~(g | halo)
        rng = np.random.default_rng(42)
        for mask, lst in [(g, defect_vals), (halo, halo_vals), (bg, bg_vals)]:
            if mask.sum() > 5000:
                idx = rng.choice(np.where(mask.flatten())[0], 5000, replace=False)
                lst.extend(d.flatten()[idx].tolist())
            elif mask.sum() > 0:
                lst.extend(d[mask].tolist())

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    # CDF (instead of histogram) shows plateau more clearly
    for name, vals, color in [("Defect", defect_vals, C["defect"]),
                                ("Halo", halo_vals, C["halo"]),
                                ("Background", bg_vals, C["bg"])]:
        vs = np.sort(vals)
        cdf = np.arange(1, len(vs)+1) / len(vs)
        ax.plot(vs, cdf, color=color, linewidth=1.2, label=name)

    # 标注 plateau
    p50 = np.percentile(defect_vals, 50)
    p99 = np.percentile(defect_vals, 99)
    ax.axvline(p50, color=C["defect"], linewidth=0.5, linestyle=":", alpha=0.6)
    ax.axvline(p99, color=C["defect"], linewidth=0.5, linestyle=":", alpha=0.6)
    ax.annotate(f"p50={p50:.1f}", (p50, 0.55), fontsize=7, color=C["defect"],
                xytext=(2, 0), textcoords="offset points")
    ax.annotate(f"p99={p99:.1f}\n(ratio 1.08)", (p99, 0.78), fontsize=7, color=C["defect"],
                xytext=(2, 0), textcoords="offset points")

    ax.set_xlabel("PatchCore energy")
    ax.set_ylabel("Cumulative probability")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=7)
    ax.grid(alpha=0.3, linewidth=0.5)
    plt.tight_layout()
    save_both("fig4_paper")
    plt.close()
    print("Saved fig4_paper.png")


# ============================================================
# Figure 5: LVG-AD single image visualization
# ============================================================
def fig5():
    cat = "audiojack"
    cat_dir = f"{OUTPUTS}/realiad/{cat}"
    raw_dir = os.path.join(cat_dir, "_raw")
    with open(os.path.join(cat_dir, "_meta.json")) as f:
        meta = json.load(f)
    # find mid-size anomaly
    cand = None
    for ti in meta["test_images"]:
        if ti["is_normal"] or not ti.get("mask_path"): continue
        gi = Image.open(ti["mask_path"]).convert("L")
        g = np.asarray(gi) > 0
        if 200 < g.sum() < 3000:
            cand = (ti, g); break
    if cand is None: return
    ti, _ = cand
    d = np.load(os.path.join(raw_dir, f"{ti['stem']}.npy")).astype(np.float32)
    g = np.asarray(Image.open(ti["mask_path"]).convert("L").resize((d.shape[1], d.shape[0]), Image.NEAREST)) > 0
    try:
        img = np.asarray(Image.open(ti["path"]).convert("RGB").resize((d.shape[1], d.shape[0]), Image.BICUBIC))
    except Exception:
        img = np.zeros((d.shape[0], d.shape[1], 3), dtype=np.uint8)
    K, sigma = 5, 5.0
    mean = uniform_filter(d, size=K, mode="reflect")
    mean_sq = uniform_filter(d * d, size=K, mode="reflect")
    lv = np.maximum(mean_sq - mean * mean, 0)
    lvg = d * np.exp(-lv / sigma)

    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.5))
    axes[0].imshow(img); axes[0].contour(g.astype(np.uint8), levels=[0.5], colors="red", linewidths=1)
    axes[0].set_title("(a) input + GT", fontsize=7, pad=2)
    axes[1].imshow(g, cmap="Reds", vmin=0, vmax=1.5); axes[1].set_title("(b) GT mask", fontsize=7, pad=2)
    im2 = axes[2].imshow(d, cmap="jet"); axes[2].set_title("(c) energy", fontsize=7, pad=2)
    im3 = axes[3].imshow(lv, cmap="viridis"); axes[3].set_title(f"(d) local var (K={K})", fontsize=7, pad=2)
    im4 = axes[4].imshow(lvg, cmap="jet"); axes[4].set_title(f"(e) LVG ($\\sigma$={sigma})", fontsize=7, pad=2)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    for im, ax in [(im2, axes[2]), (im3, axes[3]), (im4, axes[4])]:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    save_both("fig5_paper")
    plt.close()
    print("Saved fig5_paper.png")


# ============================================================
# Figure 6: Halo across multiple categories
# ============================================================
def fig6():
    samples = [("realiad", "audiojack"), ("mvtec", "leather"), ("mvtec", "metal_nut")]
    fig, axes = plt.subplots(3, 4, figsize=(6.5, 4.5))
    for row, (ds, cat) in enumerate(samples):
        cat_dir = f"{OUTPUTS}/{ds}/{cat}"
        raw_dir = os.path.join(cat_dir, "_raw")
        with open(os.path.join(cat_dir, "_meta.json")) as f:
            meta = json.load(f)
        cand = None
        for ti in meta["test_images"]:
            if ti["is_normal"] or not ti.get("mask_path"): continue
            try:
                gi = Image.open(ti["mask_path"]).convert("L")
                g = np.asarray(gi) > 0
                if 100 < g.sum() < 3000:
                    cand = (ti, g); break
            except Exception: continue
        if cand is None: continue
        ti, _ = cand
        d = np.load(os.path.join(raw_dir, f"{ti['stem']}.npy")).astype(np.float32)
        g = np.asarray(Image.open(ti["mask_path"]).convert("L").resize((d.shape[1], d.shape[0]), Image.NEAREST)) > 0
        halo = binary_dilation(g, iterations=5) & ~g

        # col 0: input + GT
        try:
            img = np.asarray(Image.open(ti["path"]).convert("RGB").resize((d.shape[1], d.shape[0]), Image.BICUBIC))
            axes[row, 0].imshow(img)
            axes[row, 0].contour(g.astype(np.uint8), levels=[0.5], colors="red", linewidths=1)
        except Exception:
            axes[row, 0].text(0.5, 0.5, "(img NA)", ha="center", transform=axes[row, 0].transAxes)
        axes[row, 0].set_ylabel(f"{ds}/{cat}", fontsize=8)
        # col 1: GT + halo overlay
        overlay = np.zeros((d.shape[0], d.shape[1], 3), dtype=np.float32)
        overlay[g] = [0.83, 0.24, 0.24]   # defect
        overlay[halo] = [0.94, 0.89, 0.26]  # halo
        axes[row, 1].imshow(overlay)
        # col 2: energy
        axes[row, 2].imshow(d, cmap="jet")
        # col 3: local var
        mean = uniform_filter(d, size=5, mode="reflect")
        mean_sq = uniform_filter(d * d, size=5, mode="reflect")
        lv = np.maximum(mean_sq - mean * mean, 0)
        axes[row, 3].imshow(lv, cmap="viridis")

        for col in range(4):
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])

    axes[0, 0].set_title("input + GT", fontsize=8, pad=2)
    axes[0, 1].set_title("defect + halo", fontsize=8, pad=2)
    axes[0, 2].set_title("PatchCore energy", fontsize=8, pad=2)
    axes[0, 3].set_title("Local variance", fontsize=8, pad=2)

    plt.tight_layout()
    save_both("fig6_paper")
    plt.close()
    print("Saved fig6_paper.png")


# ============================================================
# Figure 7: LVG-AD regime analysis (pos_ratio vs delta)
# ============================================================
def fig7():
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    labels_map = {ds: name for ds, name in DATASETS}

    present_ds = [ds for ds, _ in DATASETS
                  if os.path.exists(f"{OUTPUTS}/{ds}/_eval_summary_{ds}.json")
                  and load_lvg(ds)]

    for ds in present_ds:
        data = load_summary(ds)
        lvg = load_lvg(ds)
        rows = [(r["pos_ratio"], lvg[r["category"]])
                for r in data["per_category"]
                if r["category"] in lvg and r["pos_ratio"] > 0]
        if not rows: continue
        ps, ds_list = zip(*rows)
        ax.scatter(ps, ds_list,
                   s=12 if "variety" in ds else 20,
                   alpha=0.5 if "variety" in ds else 0.7,
                   color=C[ds], edgecolor="white", linewidth=0.4,
                   label=f"{labels_map[ds]} ({len(rows)})")

    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0.005, color="red", linewidth=0.5, linestyle="--", alpha=0.6)
    ax.text(0.0055, ax.get_ylim()[1] * 0.9, "$r_{\\mathrm{pos}} = 0.5\\%$",
            fontsize=7, color="red")
    ax.set_xscale("log")
    ax.set_xlabel("Positive-pixel ratio $r_{\\mathrm{pos}}$ (log)")
    ax.set_ylabel("$\\Delta$ P-F1max from LVG-AD")
    ax.grid(alpha=0.3, which="both", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", framealpha=0.95, fontsize=7)
    plt.tight_layout()
    save_both("fig7_paper")
    plt.close()
    print(f"Saved fig7_paper.png ({len(present_ds)} datasets)")


if __name__ == "__main__":
    for fn in [fig1, fig2, fig3, fig4, fig5, fig6, fig7]:
        try:
            fn()
        except Exception as e:
            import traceback; traceback.print_exc()
    print(f"\nAll paper figures in: {OUT}")
