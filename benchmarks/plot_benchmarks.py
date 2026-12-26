#!/usr/bin/env python3
"""Generate publication-grade benchmark charts and exact CSV-derived tables for BENCHMARKS.md.

Usage:
    python benchmarks/plot_benchmarks.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "benchmarks" / "data"
OUT_DIR = ROOT / "docs" / "assets"

# Colorblind-friendly Okabe-Ito inspired palette
PALETTE = {
    "tessel_m4 (u8)": "#0072B2",      # strong blue
    "tessel_m4 (f32)": "#56B4E9",     # sky blue
    "FAISS IVF-SQ8": "#D55E00",       # vermilion
    "FAISS HNSW-SQ8": "#E69F00",      # amber/orange
    "ScaNN AH+reorder": "#009E73",    # bluish green
    "hnswlib (f32)": "#CC79A7",       # reddish purple
    "USearch (f32)": "#4B5563",       # slate gray
}

MARKERS = {
    "tessel_m4 (u8)": "o",
    "tessel_m4 (f32)": "v",
    "FAISS IVF-SQ8": "s",
    "FAISS HNSW-SQ8": "^",
    "ScaNN AH+reorder": "D",
    "hnswlib (f32)": "P",
    "USearch (f32)": "X",
}

BG = "#fafafa"
PANEL_BG = "#ffffff"
BORDER = "#d4d4d8"
GRID = "#e4e4e7"
TEXT = "#18181b"
MUTED = "#52525b"

EXCLUDED_KEYS = {
    ("faiss_ivf_pqfs", "pq4fs"),
    ("faiss_ivf_pqfs_rflat", "pq4fs+f32"),
    ("usearch", "i8"),
    ("scann_ah", "ah4"),
}


def pretty_label(engine: str, precision: str) -> str | None:
    if (engine, precision) in EXCLUDED_KEYS:
        return None
    mapping = {
        ("tessel_m4", "u8"): "tessel_m4 (u8)",
        ("tessel_m4", "f32"): "tessel_m4 (f32)",
        ("faiss_ivf_sq8", "sq8"): "FAISS IVF-SQ8",
        ("faiss_hnsw_sq8", "sq8"): "FAISS HNSW-SQ8",
        ("scann_ah_reorder", "ah4+f32"): "ScaNN AH+reorder",
        ("hnswlib", "f32"): "hnswlib (f32)",
        ("usearch", "f32"): "USearch (f32)",
    }
    return mapping.get((engine, precision))


def load_rivals_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["engine"] != "bruteforce"].copy()
    df["label"] = [pretty_label(e, p) for e, p in zip(df["engine"], df["precision"])]
    df = df[df["label"].notna()].copy()

    # Fair metric: use faster batched latency/QPS-per-MB for Python-wrapped C++ engines,
    # single-query native latency/QPS-per-MB for Rust tessel_m4.
    df["fair_us"] = np.where(
        df["batch_us_per_q"].notna() & (df["engine"] != "tessel_m4"),
        pd.to_numeric(df["batch_us_per_q"], errors="coerce"),
        pd.to_numeric(df["p50_us"], errors="coerce"),
    )
    df["fair_qps_mb"] = np.where(
        df["qps_batch_per_mb"].notna() & (df["engine"] != "tessel_m4"),
        pd.to_numeric(df["qps_batch_per_mb"], errors="coerce"),
        pd.to_numeric(df["qps_per_mb"], errors="coerce"),
    )
    df["index_mb"] = pd.to_numeric(df["index_bytes"], errors="coerce") / 1e6
    df["build_s"] = pd.to_numeric(df["build_s"], errors="coerce")
    df["recall_at_10"] = pd.to_numeric(df["recall_at_10"], errors="coerce")
    df["p95_p50_ratio"] = pd.to_numeric(df["p95_p50_ratio"], errors="coerce")
    return df


def pareto_latency(sub: pd.DataFrame) -> pd.DataFrame:
    """Keep Pareto-optimal points (higher recall, lower latency), sorted ascending by recall."""
    s = sub.sort_values(["recall_at_10", "fair_us"], ascending=[False, True])
    keep = []
    min_lat = float("inf")
    for idx, row in s.iterrows():
        if row["fair_us"] < min_lat:
            keep.append(idx)
            min_lat = row["fair_us"]
    return sub.loc[keep].sort_values("recall_at_10")


def pareto_qps_mb(sub: pd.DataFrame) -> pd.DataFrame:
    """Keep Pareto-optimal points (higher recall, higher QPS/MB), sorted ascending by recall."""
    s = sub.sort_values(["recall_at_10", "fair_qps_mb"], ascending=[False, False])
    keep = []
    max_q = -1.0
    for idx, row in s.iterrows():
        if row["fair_qps_mb"] > max_q:
            keep.append(idx)
            max_q = row["fair_qps_mb"]
    return sub.loc[keep].sort_values("recall_at_10")


def interp_log_miss(pf: pd.DataFrame, target_r: float) -> float | None:
    """Interpolate latency in log(1 - recall) space (standard ANN curve linearization)."""
    rs = pf["recall_at_10"].to_numpy()
    ys = pf["fair_us"].to_numpy()
    if len(rs) < 1 or target_r > rs.max() or target_r < rs.min():
        return None
    for r, y in zip(rs, ys):
        if abs(r - target_r) < 1e-6:
            return float(y)
    idx = np.searchsorted(rs, target_r)
    if idx == 0 or idx >= len(rs):
        return None
    r0, r1 = rs[idx - 1], rs[idx]
    y0, y1 = ys[idx - 1], ys[idx]
    if abs(r1 - r0) < 1e-9:
        return float(min(y0, y1))
    x0 = math.log(max(1.0 - r0, 1e-6))
    x1 = math.log(max(1.0 - r1, 1e-6))
    xt = math.log(max(1.0 - target_r, 1e-6))
    t = (xt - x0) / (x1 - x0)
    # Log-latency interpolation mirrors straight segments on a log-y Pareto plot
    return float(math.exp(math.log(y0) + t * (math.log(y1) - math.log(y0))))


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(True, which="major", color=GRID, linewidth=0.8, zorder=0)
    ax.grid(True, which="minor", color=GRID, linewidth=0.4, alpha=0.5, zorder=0)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)
        spine.set_linewidth(0.9)
    ax.tick_params(colors=TEXT, labelsize=8.5)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def make_4panel(
    df: pd.DataFrame,
    title: str,
    subtitle: str,
    out_path: Path,
    order: list[str],
    l3_mib: float | None = None,
    c_offsets: dict[str, tuple[float, float]] | None = None,
    bar_gates: list[float] | None = None,
    xlim_r: tuple[float, float] = (0.80, 1.002),
) -> None:
    if bar_gates is None:
        bar_gates = [0.85, 0.90, 0.935, 0.95]
    if c_offsets is None:
        c_offsets = {}

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), facecolor=BG)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.08, wspace=0.22, hspace=0.33)

    fig.suptitle(title, fontsize=14.5, fontweight="bold", color=TEXT, y=0.968)
    fig.text(0.5, 0.930, subtitle, ha="center", va="center", fontsize=9.2, color=MUTED)

    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_axes(ax)

    # Panel A: Recall@10 vs Latency (Pareto)
    for lbl in order:
        sub = df[df["label"] == lbl]
        if sub.empty:
            continue
        pf = pareto_latency(sub)
        lw = 2.4 if lbl == "tessel_m4 (u8)" else 1.7
        ms = 6.0 if lbl == "tessel_m4 (u8)" else 5.0
        z = 5 if lbl == "tessel_m4 (u8)" else 3
        ax_a.plot(
            pf["recall_at_10"], pf["fair_us"],
            label=lbl, color=PALETTE[lbl], marker=MARKERS[lbl],
            linewidth=lw, markersize=ms, zorder=z,
        )
    ax_a.set_yscale("log")
    ax_a.set_xlim(*xlim_r)
    ax_a.set_xlabel("Recall@10 (exact normalized IP GT)", fontsize=9.5)
    ax_a.set_ylabel("Latency (µs / query, log scale — lower is better)", fontsize=9.5)
    ax_a.set_title("A. Recall@10 vs. Latency (tessel single-q vs. rivals batched)", fontsize=10.5, fontweight="bold", pad=8)

    # Panel B: Memory Efficiency (QPS/MB vs Recall@10)
    for lbl in order:
        sub = df[df["label"] == lbl]
        if sub.empty:
            continue
        pf = pareto_qps_mb(sub)
        lw = 2.4 if lbl == "tessel_m4 (u8)" else 1.7
        ms = 6.0 if lbl == "tessel_m4 (u8)" else 5.0
        z = 5 if lbl == "tessel_m4 (u8)" else 3
        ax_b.plot(
            pf["recall_at_10"], pf["fair_qps_mb"],
            label=lbl, color=PALETTE[lbl], marker=MARKERS[lbl],
            linewidth=lw, markersize=ms, zorder=z,
        )
    ax_b.set_yscale("log")
    ax_b.set_xlim(*xlim_r)
    ax_b.set_xlabel("Recall@10 (exact normalized IP GT)", fontsize=9.5)
    ax_b.set_ylabel("Throughput / Size (QPS / MB, log — higher is better)", fontsize=9.5)
    ax_b.set_title("B. Memory Efficiency (QPS / MB vs. Recall@10)", fontsize=10.5, fontweight="bold", pad=8)

    # Panel C: Build Time vs Serialized Size
    for lbl in order:
        sub = df[df["label"] == lbl]
        if sub.empty:
            continue
        # Use best-recall configuration for the build/size snapshot
        best = sub.sort_values(["recall_at_10", "fair_us"], ascending=[False, True]).iloc[0]
        x_mb = float(best["index_mb"])
        y_bs = float(best["build_s"])
        sz = 130 if lbl == "tessel_m4 (u8)" else 90
        ax_c.scatter(
            [x_mb], [y_bs],
            color=PALETTE[lbl], marker=MARKERS[lbl], s=sz,
            edgecolors="#18181b", linewidths=0.7, zorder=4, label=lbl,
        )
        dx, dy = c_offsets.get(lbl, (8, 5))
        ax_c.annotate(
            f"{lbl}\n({x_mb:.1f} MB, {y_bs:.1f}s)",
            xy=(x_mb, y_bs), xytext=(dx, dy),
            textcoords="offset points", fontsize=7.6, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#fafafa", edgecolor=BORDER, linewidth=0.6, alpha=0.92),
            zorder=6,
        )
    if l3_mib is not None:
        l3_mb_dec = l3_mib * 1.048576
        ax_c.axvline(l3_mb_dec, color="#dc2626", linestyle="--", linewidth=1.3, zorder=2)
        ylim_top = ax_c.get_ylim()[1]
        ax_c.text(
            l3_mb_dec * 1.04, ylim_top * 0.90,
            f"L3 cache boundary\n({l3_mib:.0f} MiB ≈ {l3_mb_dec:.1f} MB)",
            fontsize=7.6, color="#991b1b", va="top",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor="#fca5a5", linewidth=0.6),
        )
    ax_c.set_yscale("log")
    # Re-expand x and y slightly so text labels never clip against axes or ticks
    xmin, xmax = ax_c.get_xlim()
    ax_c.set_xlim(max(0.0, xmin * 0.8), xmax * 1.24)
    ymin, ymax = ax_c.get_ylim()
    ax_c.set_ylim(ymin * 0.72, ymax * 1.38)
    ax_c.set_xlabel("Serialized Index Size (MB, index_bytes / 1e6)", fontsize=9.5)
    ax_c.set_ylabel("Single-Thread Build Time (s, log scale)", fontsize=9.5)
    ax_c.set_title("C. Single-Thread Build Time vs. Serialized Size", fontsize=10.5, fontweight="bold", pad=8)

    # Panel D: Interpolated Matched-Recall Latency Bars
    present_labels = [lbl for lbl in order if not df[df["label"] == lbl].empty]
    n_eng = len(present_labels)
    x = np.arange(len(bar_gates))
    width = 0.78 / max(n_eng, 1)

    for i, lbl in enumerate(present_labels):
        pf = pareto_latency(df[df["label"] == lbl])
        vals = []
        for g in bar_gates:
            v = interp_log_miss(pf, g)
            vals.append(v if v is not None else np.nan)
        offset = (i - (n_eng - 1) / 2.0) * width
        bars = ax_d.bar(
            x + offset, vals, width=width * 0.92,
            color=PALETTE[lbl], edgecolor="#18181b", linewidth=0.4,
            label=lbl, zorder=3,
        )
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax_d.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v * 1.03,
                    f"{v:.0f}",
                    ha="center", va="bottom", fontsize=6.4, color=TEXT, rotation=90,
                )

    ax_d.set_xticks(x)
    ax_d.set_xticklabels([f"R@10 = {g:g}" for g in bar_gates], fontsize=8.8)
    ax_d.set_ylabel("Interpolated Latency (µs / query — lower is better)", fontsize=9.5)
    ax_d.set_title("D. Matched-Recall Latency (log-miss interpolated)", fontsize=10.5, fontweight="bold", pad=8)
    cur_ymax = ax_d.get_ylim()[1]
    ax_d.set_ylim(0, cur_ymax * 1.24)

    # Shared clean legend across the top below subtitle
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.908),
        ncol=min(len(labels), 5 if len(labels) <= 5 else 4), frameon=True,
        facecolor=PANEL_BG, edgecolor=BORDER, fontsize=8.6,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def print_tables(df: pd.DataFrame, title: str, order: list[str], gates: list[float]) -> None:
    print(f"\n==================== {title} ====================")
    print("\n--- Peak Recall@10, Size, Build Time ---")
    for lbl in order:
        sub = df[df["label"] == lbl]
        if sub.empty:
            continue
        b = sub.sort_values(["recall_at_10", "fair_us"], ascending=[False, True]).iloc[0]
        print(
            f"{lbl:18s} | cfg={b['config']:34s} | R@10={b['recall_at_10']:.4f} | "
            f"p50={b['p50_us']:.1f} us | batch={b['batch_us_per_q']} | p95/p50={b['p95_p50_ratio']:.3f} | "
            f"size={b['index_mb']:.2f} MB | build={b['build_s']:.1f}s"
        )

    print("\n--- Log-Miss Interpolated Latency (µs) & QPS/MB at Gates ---")
    for g in gates:
        print(f"\nGate R@10 = {g:.3f}:")
        for lbl in order:
            sub = df[df["label"] == lbl]
            if sub.empty:
                continue
            pf = pareto_latency(sub)
            lat = interp_log_miss(pf, g)
            best_row = sub.sort_values(["recall_at_10", "fair_us"], ascending=[False, True]).iloc[0]
            mb = float(best_row["index_mb"])
            if lat is not None:
                qps_mb = (1e6 / lat) / mb
                print(f"  {lbl:18s}: interp_lat={lat:6.1f} us | size={mb:6.2f} MB | interp_QPS/MB={qps_mb:7.1f}")
            else:
                print(f"  {lbl:18s}: N/A (max R@10={pf['recall_at_10'].max():.4f})")

    print("\n--- Raw Fastest Row Clearing Gate (single p50_us vs batch_us_per_q) ---")
    for g in gates:
        print(f"\nRaw gate >= {g:.3f}:")
        for lbl in order:
            sub = df[(df["label"] == lbl) & (df["recall_at_10"] >= g)]
            if sub.empty:
                continue
            b = sub.sort_values("fair_us").iloc[0]
            print(
                f"  {lbl:18s}: {b['config']:34s} | R@10={b['recall_at_10']:.4f} | "
                f"p50={b['p50_us']:.1f} | batch={b['batch_us_per_q']} | "
                f"p95/p50={b['p95_p50_ratio']:.3f} | size={b['index_mb']:.2f} MB | "
                f"QPS/MB_s={b['qps_per_mb']:.1f} | QPS/MB_b={b['qps_batch_per_mb']}"
            )


def print_compare_summary(path: Path) -> None:
    df = pd.read_csv(path)
    print("\n==================== Internal Ablations (ed9b1cb, Xeon 6973P-C, 480 MiB L3) ====================")
    for grid in ("32x32", "32x48", "32x64"):
        sub = df[(df["engine"] == "tessel_m4") & (df["config"].str.startswith(grid + ","))]
        if not sub.empty:
            print(f"M4 {grid} cluster_s = {sub['cluster_s'].iloc[0]:.2f}s")
    for c in (1024, 2048):
        sub = df[(df["engine"] == "m2_flat") & (df["config"].str.startswith(f"C={c},"))]
        if not sub.empty:
            print(f"M2 C={c} cluster_s = {sub['cluster_s'].iloc[0]:.2f}s")
    for g in (0.90, 0.935, 0.95):
        m4 = df[(df["engine"] == "tessel_m4") & (df["recall_at_10"] >= g)].sort_values("p50_us").iloc[0]
        m2 = df[(df["engine"] == "m2_flat") & (df["recall_at_10"] >= g)].sort_values("p50_us").iloc[0]
        print(
            f"Gate >= {g:.3f}: M4 {m4['precision']} {m4['config']} {m4['p50_us']:.1f} us vs "
            f"M2 {m2['precision']} {m2['config']} {m2['p50_us']:.1f} us "
            f"(ratio M2/M4 = {m2['p50_us'] / m4['p50_us']:.2f}x)"
        )
    # Tail ratio summary for 200k vs 1M
    m4_u8 = df[(df["engine"] == "tessel_m4") & (df["precision"] == "u8") & (df["recall_at_10"] >= 0.85)]
    print(f"200k M4 u8 median p95/p50 (R@10>=0.85) = {m4_u8['p95_p50_ratio'].median():.3f}")


def main() -> None:
    df_1m = load_rivals_csv(DATA_DIR / "runs_1m_rivals.csv")
    df_200k = load_rivals_csv(DATA_DIR / "runs_200k_rivals.csv")

    order_1m = [
        "tessel_m4 (u8)",
        "FAISS IVF-SQ8",
        "FAISS HNSW-SQ8",
        "ScaNN AH+reorder",
        "hnswlib (f32)",
    ]
    make_4panel(
        df_1m,
        title="SIFT-1M Single-Threaded Shootout (1,000,000 × 128D, Pure DRAM)",
        subtitle="AMD EPYC 7763 · AVX2-only · 32 MiB L3 (all engines spill to DRAM) · L2-normalized IP · tessel single-q vs. C++ rivals batched · commit 36c9aa0",
        out_path=OUT_DIR / "sift_1m_rivals.png",
        order=order_1m,
        l3_mib=32.0,
        c_offsets={
            "tessel_m4 (u8)": (10, 14),
            "FAISS IVF-SQ8": (10, -24),
            "FAISS HNSW-SQ8": (10, -8),
            "ScaNN AH+reorder": (-108, 12),
            "hnswlib (f32)": (-98, -32),
        },
        bar_gates=[0.85, 0.90, 0.935, 0.95],
        xlim_r=(0.82, 1.002),
    )

    order_200k = [
        "tessel_m4 (u8)",
        "tessel_m4 (f32)",
        "FAISS IVF-SQ8",
        "FAISS HNSW-SQ8",
        "ScaNN AH+reorder",
        "hnswlib (f32)",
        "USearch (f32)",
    ]
    make_4panel(
        df_200k,
        title="SIFT-200k Single-Threaded Shootout (200,000 × 128D, 32 MiB L3 Crossover)",
        subtitle="AMD EPYC 9V74 · AVX-512 · 32 MiB L3 (tessel u8 & FAISS IVF-SQ8 fit in L3; others spill) · tessel single-q vs. C++ rivals batched · commit 5f02006",
        out_path=OUT_DIR / "sift_200k_rivals.png",
        order=order_200k,
        l3_mib=32.0,
        c_offsets={
            "tessel_m4 (u8)": (10, -10),
            "FAISS IVF-SQ8": (10, 8),
            "FAISS HNSW-SQ8": (10, -18),
            "ScaNN AH+reorder": (-110, 4),
            "tessel_m4 (f32)": (8, -6),
            "hnswlib (f32)": (-105, -18),
            "USearch (f32)": (-106, -4),
        },
        bar_gates=[0.85, 0.90, 0.935, 0.95],
        xlim_r=(0.82, 1.002),
    )

    print_tables(df_1m, "SIFT-1M (36c9aa0)", order_1m, [0.85, 0.90, 0.935, 0.95, 0.965])
    print_tables(df_200k, "SIFT-200k (5f02006)", order_200k, [0.85, 0.90, 0.935, 0.95, 0.97])

    # Median p95/p50 tail ratios for honest caveats
    for name, d in (("1M", df_1m), ("200k", df_200k)):
        m = d[(d["label"] == "tessel_m4 (u8)") & (d["recall_at_10"] >= 0.85)]
        print(f"\nMedian p95/p50 tail ratio for tessel_m4 (u8) {name} (R@10>=0.85): {m['p95_p50_ratio'].median():.3f}")

    print_compare_summary(DATA_DIR / "runs_200k_compare.csv")


if __name__ == "__main__":
    main()
