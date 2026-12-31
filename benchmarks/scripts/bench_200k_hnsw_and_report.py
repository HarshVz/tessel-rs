#!/usr/bin/env python3
"""Run single-threaded C++ hnswlib on the exact split saved by bench_200k and build summary.md."""

from __future__ import annotations

import argparse
import csv
import json
import re
import resource
import time
from pathlib import Path

import numpy as np

CSV_HEADER = [
    "engine", "precision", "config", "build_s", "index_bytes", "rss_delta_mb",
    "recall_at_10", "p50_us", "p95_us", "qps_single", "qps_batch", "qps_per_mb",
    "avg_vecs_scored", "speedup_vs_bruteforce",
    "unique_vecs_scored", "dup_scored_ratio", "leaf_min", "leaf_p50", "leaf_p95",
    "leaf_max", "p95_p50_ratio", "cluster_s", "pack_s", "build_peak_rss_mb",
    "index_resident_rss_mb",
]


def _proc_mb(key: str) -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(key):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_hnsw(split_dir: Path, csv_path: Path, m: int = 16, efc: int = 200) -> float:
    import hnswlib

    t_all = time.perf_counter()
    meta = json.loads((split_dir / "meta.json").read_text(encoding="utf-8"))
    base = np.ascontiguousarray(np.load(split_dir / "base_128.npy"), dtype=np.float32)
    queries = np.ascontiguousarray(np.load(split_dir / "queries_128.npy"), dtype=np.float32)
    gt = np.load(split_dir / "gt_top10.npy")
    n, d = base.shape
    q_n = queries.shape[0]
    k = int(meta["k"])
    warmup = min(int(meta["warmup"]), q_n)
    bf_p50_us = float(meta["bf_p50_us"])

    rss_before = _proc_mb("VmRSS:")
    t0 = time.perf_counter()
    idx = hnswlib.Index(space="ip", dim=d)
    idx.init_index(max_elements=n, ef_construction=efc, M=m, random_seed=42)
    idx.set_num_threads(1)
    idx.add_items(base, np.arange(n, dtype=np.int32), num_threads=1)
    build_s = time.perf_counter() - t0
    resident_rss = max(0.0, _proc_mb("VmRSS:") - rss_before)
    peak_rss = _proc_mb("VmHWM:")

    tmp_idx = split_dir / "hnsw_128.bin"
    idx.save_index(str(tmp_idx))
    index_bytes = tmp_idx.stat().st_size
    tmp_idx.unlink(missing_ok=True)
    idx_mb_dec = max(index_bytes / 1e6, 1e-9)

    print(
        f"[hnswlib f32 M={m} efc={efc}] built in {build_s:.2f}s | "
        f"bytes={index_bytes} ({index_bytes / 1e6:.2f} MB) | res_rss={resident_rss:.1f} MB"
    )

    rows = []
    for ef in (16, 24, 32, 40, 48, 64, 128, 256):
        idx.set_ef(ef)
        for qi in range(warmup):
            idx.knn_query(queries[qi], k=k)

        p50s, p95s = [], []
        recall_sum = 0.0
        for p in range(3):
            lats = np.empty(q_n, dtype=np.float64)
            r_tmp = 0.0
            for j in range(q_n):
                t1 = time.perf_counter()
                labels, _ = idx.knn_query(queries[j], k=k)
                lats[j] = (time.perf_counter() - t1) * 1e6
                if p == 2:
                    gt_row = gt[j]
                    r_tmp += len(set(labels[0].tolist()) & set(gt_row.tolist())) / max(1, len(gt_row))
            p50s.append(float(np.percentile(lats, 50)))
            p95s.append(float(np.percentile(lats, 95)))
            if p == 2:
                recall_sum = r_tmp

        p50_us = float(np.median(p50s))
        p95_us = float(np.median(p95s))
        qps_single = 1e6 / max(p50_us, 0.01)

        idx.knn_query(queries[:warmup], k=k)
        tb0 = time.perf_counter()
        idx.knn_query(queries, k=k)
        batch_s = max(time.perf_counter() - tb0, 1e-9)
        qps_batch = q_n / batch_s

        qps_per_mb = qps_single / idx_mb_dec
        speedup = bf_p50_us / max(p50_us, 0.01)
        rows.append([
            "hnswlib", "f32", f"M={m},efc={efc},ef={ef}", f"{build_s:.3f}",
            str(index_bytes), f"{resident_rss:.2f}", f"{recall_sum / q_n:.6f}",
            f"{p50_us:.2f}", f"{p95_us:.2f}", f"{qps_single:.1f}", f"{qps_batch:.1f}",
            f"{qps_per_mb:.2f}", "N/A", f"{speedup:.2f}",
            "N/A", "N/A", "N/A", "N/A", "N/A", "N/A", f"{p95_us / max(p50_us, 0.01):.3f}",
            f"{build_s:.3f}", "0.000", f"{peak_rss:.2f}", f"{resident_rss:.2f}",
        ])

    need_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if need_header:
            writer.writerow(CSV_HEADER)
        writer.writerows(rows)
    return time.perf_counter() - t_all


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _f(row: dict[str, str], key: str, default: float = 0.0) -> float:
    v = row.get(key, "")
    if v in ("", "N/A", None):
        return default
    return float(v)


def _parse_l3_mib(machine_info_text: str) -> tuple[str, float | None]:
    """Parse `L3 cache:` line from `lscpu` output and convert to MiB if possible."""
    for line in machine_info_text.splitlines():
        if "L3 cache:" in line:
            raw = line.split("L3 cache:", 1)[1].strip()
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(KiB|MiB|GiB|KB|MB|GB)", raw, re.I)
            if not m:
                return raw, None
            val = float(m.group(1))
            unit = m.group(2).lower()
            if unit.startswith("g"):
                return raw, val * 1024.0
            if unit.startswith("k"):
                return raw, val / 1024.0
            return raw, val
    return "unknown", None


def _ols(rows: list[dict[str, str]]) -> tuple[float, float] | None:
    xs = [_f(r, "avg_vecs_scored") for r in rows]
    ys = [_f(r, "p50_us") for r in rows]
    if len(xs) < 2:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-6:
        return None
    slope_us_per_vec = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    intercept_us = my - slope_us_per_vec * mx
    return intercept_us, slope_us_per_vec * 1000.0  # (intercept_us, ns_per_vec)


def build_summary(
    csv_path: Path,
    machine_info_path: Path | None,
    out_md: Path,
    wall_s: float | None,
) -> str:
    rows = load_rows(csv_path)
    bf = next((r for r in rows if r["engine"] == "bruteforce"), None)
    machine_text = machine_info_path.read_text(encoding="utf-8").strip() if (machine_info_path and machine_info_path.exists()) else ""
    l3_raw, l3_mib = _parse_l3_mib(machine_text)

    lines: list[str] = ["# 200k Single-Threaded Benchmark Summary (`tessel` M4 vs `m2_flat` vs `hnswlib`)\n"]
    lines.append(
        "> **Scope:** `dataset=sift-200k (L2-normalized cosine/IP, NOT raw Euclidean ann-benchmarks)`. "
        "`hnswlib` is `f32`-only (no SQ8/quantized HNSW baseline in this run). "
        "Memory columns use serialized `index_bytes` (allocator-reused `res_rss` logged in CSV/log only).\n"
    )

    if machine_text:
        lines.append("## Machine & Environment\n```text\n" + machine_text + "\n```\n")
    if bf:
        lines.append(
            f"- **Exact Brute Force (`f32`) baseline:** `p50 = {_f(bf, 'p50_us'):.1f} µs`, "
            f"`p95 = {_f(bf, 'p95_us'):.1f} µs`, `index_bytes = {int(bf['index_bytes'])}` "
            f"({_f(bf, 'index_bytes') / 1e6:.2f} MB)"
        )
    if wall_s is not None:
        lines.append(f"- **Total end-to-end wall time:** `{wall_s:.1f}s`")
    lines.append(f"- **CSV rows logged:** `{len(rows)}`\n")

    engines = [
        ("tessel_m4", "f32"),
        ("tessel_m4", "u8"),
        ("m2_flat", "f32"),
        ("m2_flat", "u8"),
        ("hnswlib", "f32"),
    ]

    # Always-populated Peak R@10 table (tie-break by lowest p50_us)
    lines.append("## Peak R@10 per Engine / Precision (Tie-broken by Lowest `p50_us`)\n")
    lines.append(
        "| Engine | Precision | Config | R@10 | p50 (µs) | p95 (µs) | p95/p50 | "
        "Index (MB) | QPS/MB | Avg Scored | Dup Ratio | Build (s) | Cluster (s) | Speedup vs BF |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for eng, prec in engines:
        cands = [r for r in rows if r["engine"] == eng and r["precision"] == prec]
        if not cands:
            lines.append(f"| `{eng}` | `{prec}` | *(not run)* | — | — | — | — | — | — | — | — | — | — | — |")
            continue
        best = max(cands, key=lambda r: (_f(r, "recall_at_10"), -_f(r, "p50_us", 1e18)))
        lines.append(
            f"| `{eng}` | `{prec}` | `{best['config']}` | {_f(best, 'recall_at_10'):.4f} | "
            f"**{_f(best, 'p50_us'):.1f}** | {_f(best, 'p95_us'):.1f} | {best.get('p95_p50_ratio', 'N/A')} | "
            f"{_f(best, 'index_bytes') / 1e6:.2f} | {_f(best, 'qps_per_mb'):.1f} | "
            f"{best['avg_vecs_scored']} | {best.get('dup_scored_ratio', 'N/A')} | "
            f"{_f(best, 'build_s'):.1f} | {_f(best, 'cluster_s'):.1f} | {_f(best, 'speedup_vs_bruteforce'):.1f}x |"
        )
    lines.append("")

    # Recall gates (0.800, 0.850, 0.900, 0.935, 0.950)
    lines.append("## Fastest Config per Engine at Recall@10 Gates\n")
    lines.append(
        "| Gate | Engine | Precision | Config | R@10 | p50 (µs) | p95 (µs) | "
        "QPS (single) | QPS (batch) | Index (MB) | QPS/MB | Avg Scored | Speedup vs BF |"
    )
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for gate in (0.800, 0.850, 0.900, 0.935, 0.950):
        for eng, prec in engines:
            cands = [r for r in rows if r["engine"] == eng and r["precision"] == prec and _f(r, "recall_at_10") >= gate]
            if not cands:
                lines.append(f"| ≥{gate:.3f} | `{eng}` | `{prec}` | — | — | — | — | — | — | — | — | — | — |")
                continue
            best = min(cands, key=lambda r: _f(r, "p50_us", 1e18))
            lines.append(
                f"| ≥{gate:.3f} | `{eng}` | `{prec}` | `{best['config']}` | {_f(best, 'recall_at_10'):.4f} | "
                f"**{_f(best, 'p50_us'):.1f}** | {_f(best, 'p95_us'):.1f} | {_f(best, 'qps_single'):.0f} | "
                f"{best['qps_batch']} | {_f(best, 'index_bytes') / 1e6:.2f} | {_f(best, 'qps_per_mb'):.1f} | "
                f"{best['avg_vecs_scored']} | {_f(best, 'speedup_vs_bruteforce'):.1f}x |"
            )
    lines.append("")

    # OLS summary table: routing_us + ns/vec across M4 and M2 (C=1024 and C=2048)
    lines.append("## OLS Scan Model (`p50_us ≈ routing_us + ns/vec × avg_vecs_scored`)\n")
    lines.append("| Engine | Precision | Subset | Intercept (`routing_us`) | Slope (`ns/vec`) |")
    lines.append("|---|---|---|---:|---:|")
    ols_specs = [
        ("tessel_m4", "f32", "32x32,rep=0.15,k1=4,h=1", "32x32 rep=0.15 k1=4 h=1"),
        ("tessel_m4", "u8", "32x32,rep=0.15,k1=4,h=1", "32x32 rep=0.15 k1=4 h=1"),
        ("m2_flat", "f32", "C=1024,", "C=1024"),
        ("m2_flat", "u8", "C=1024,", "C=1024"),
        ("m2_flat", "f32", "C=2048,", "C=2048"),
        ("m2_flat", "u8", "C=2048,", "C=2048"),
    ]
    ols_map: dict[tuple[str, str, str], tuple[float, float]] = {}
    for eng, prec, substr, label in ols_specs:
        res = _ols([r for r in rows if r["engine"] == eng and r["precision"] == prec and substr in r["config"]])
        if res:
            ols_map[(eng, prec, label)] = res
            lines.append(f"| `{eng}` | `{prec}` | `{label}` | {res[0]:.1f} | **{res[1]:.2f}** |")
    lines.append("")

    # Key Callouts
    lines.append("## Key Callouts\n")

    # 1. Gate-level REP 0.00 -> 0.15 ablation across 32x32, 32x48, 32x64 (f32 and u8)
    lines.append("1. **REP Ablation (`0.00 → 0.15` at Recall@10 Gates across `32x32`, `32x48`, `32x64`):**\n")
    lines.append("   | Grid | Prec | Gate | `rep=0.00` p50 (µs) | `rep=0.00` MB | `rep=0.00` QPS/MB | `rep=0.15` p50 (µs) | `rep=0.15` MB | `rep=0.15` QPS/MB |")
    lines.append("   |---|---|---|---:|---:|---:|---:|---:|---:|")
    for grid in ("32x32", "32x48", "32x64"):
        for prec in ("u8", "f32"):
            for gate in (0.900, 0.935, 0.950, 0.970):
                c0 = [r for r in rows if r["engine"] == "tessel_m4" and r["precision"] == prec and f"{grid},rep=0.00" in r["config"] and _f(r, "recall_at_10") >= gate]
                c1 = [r for r in rows if r["engine"] == "tessel_m4" and r["precision"] == prec and f"{grid},rep=0.15" in r["config"] and _f(r, "recall_at_10") >= gate]
                if not c0 and not c1:
                    continue
                b0 = min(c0, key=lambda r: _f(r, "p50_us", 1e18)) if c0 else None
                b1 = min(c1, key=lambda r: _f(r, "p50_us", 1e18)) if c1 else None
                s0 = f"{_f(b0, 'p50_us'):.1f} | {_f(b0, 'index_bytes')/1e6:.2f} | {_f(b0, 'qps_per_mb'):.1f}" if b0 else "— | — | —"
                s1 = f"{_f(b1, 'p50_us'):.1f} | {_f(b1, 'index_bytes')/1e6:.2f} | {_f(b1, 'qps_per_mb'):.1f}" if b1 else "— | — | —"
                lines.append(f"   | `{grid}` | `{prec}` | ≥{gate:.3f} | {s0} | {s1} |")
    lines.append("")

    # 2. u8 vs f32 OLS & dynamic L3 cache fit
    u8_mb_max = max((_f(r, "index_bytes") / 1e6 for r in rows if r["precision"] == "u8"), default=0.0)
    f32_mb_max = max((_f(r, "index_bytes") / 1e6 for r in rows if r["precision"] == "f32"), default=0.0)
    if l3_mib is not None:
        u8_fit = "fits in L3" if u8_mb_max <= l3_mib * 1.048576 else "exceeds L3"
        f32_fit = "fits in L3" if f32_mb_max <= l3_mib * 1.048576 else "exceeds L3"
        l3_note = f"Runner L3 cache: `{l3_raw}` (`u8` max `{u8_mb_max:.1f} MB` → {u8_fit}; `f32` max `{f32_mb_max:.1f} MB` → {f32_fit})."
    else:
        l3_note = f"Runner L3 cache: `{l3_raw}` (`u8` max `{u8_mb_max:.1f} MB`; `f32` max `{f32_mb_max:.1f} MB`)."
    of = ols_map.get(("tessel_m4", "f32", "32x32 rep=0.15 k1=4 h=1"))
    ou = ols_map.get(("tessel_m4", "u8", "32x32 rep=0.15 k1=4 h=1"))
    if of and ou:
        lines.append(
            f"2. **`u8` vs `f32` OLS (`32x32 rep=0.15 k1=4 h=1`):** "
            f"`f32` = `{of[0]:.1f} µs` + **`{of[1]:.2f} ns/vec`**; "
            f"`u8 (SIMD)` = `{ou[0]:.1f} µs` + **`{ou[1]:.2f} ns/vec`** "
            f"(**`{of[1] / max(ou[1], 0.01):.2f}×`** scan ratio). {l3_note}"
        )
    else:
        lines.append(f"2. **`u8` vs `f32` OLS:** insufficient rows. {l3_note}")

    # 3. M4 vs M2 matched recall gates & matched leaf build times
    m4_build_1k = next((_f(r, "cluster_s") for r in rows if r["engine"] == "tessel_m4" and "32x32," in r["config"]), None)
    m2_build_1k = next((_f(r, "cluster_s") for r in rows if r["engine"] == "m2_flat" and "C=1024," in r["config"]), None)
    m4_build_2k = next((_f(r, "cluster_s") for r in rows if r["engine"] == "tessel_m4" and "32x64," in r["config"]), None)
    m2_build_2k = next((_f(r, "cluster_s") for r in rows if r["engine"] == "m2_flat" and "C=2048," in r["config"]), None)
    parts = []
    if m4_build_1k is not None and m2_build_1k is not None:
        parts.append(f"1024 leaves k-means: M4 `{m4_build_1k:.1f}s` vs M2 `{m2_build_1k:.1f}s` (`{m2_build_1k / max(m4_build_1k, 0.01):.1f}×` faster)")
    if m4_build_2k is not None and m2_build_2k is not None:
        parts.append(f"2048 leaves k-means: M4 `{m4_build_2k:.1f}s` vs M2 `{m2_build_2k:.1f}s` (`{m2_build_2k / max(m4_build_2k, 0.01):.1f}×` faster)")
    for gate in (0.90, 0.935, 0.95):
        m4c = [r for r in rows if r["engine"] == "tessel_m4" and _f(r, "recall_at_10") >= gate]
        m2c = [r for r in rows if r["engine"] == "m2_flat" and _f(r, "recall_at_10") >= gate]
        if m4c and m2c:
            bm4 = min(m4c, key=lambda r: _f(r, "p50_us", 1e18))
            bm2 = min(m2c, key=lambda r: _f(r, "p50_us", 1e18))
            parts.append(
                f"R@10≥{gate:.3f}: M4 `{_f(bm4, 'p50_us'):.1f} µs` ({bm4['precision']}) vs "
                f"M2 `{_f(bm2, 'p50_us'):.1f} µs` ({bm2['precision']}) (`{_f(bm2, 'p50_us') / max(_f(bm4, 'p50_us'), 0.01):.2f}×`)"
            )
    lines.append("3. **M4 vs M2:** " + ("; ".join(parts) if parts else "insufficient rows."))

    # 4. M4 vs hnswlib-128D
    hnsw_rows = [r for r in rows if r["engine"] == "hnswlib"]
    if not hnsw_rows:
        lines.append("4. **M4 vs `hnswlib-128D`:** `hnswlib` was not run (`--run-hnsw=false`).")
    else:
        cmp_parts = []
        for gate in (0.90, 0.935, 0.95):
            hc = [r for r in hnsw_rows if _f(r, "recall_at_10") >= gate]
            mc = [r for r in rows if r["engine"] == "tessel_m4" and _f(r, "recall_at_10") >= gate]
            if hc and mc:
                bh = min(hc, key=lambda r: _f(r, "p50_us", 1e18))
                bm = min(mc, key=lambda r: _f(r, "p50_us", 1e18))
                cmp_parts.append(
                    f"≥{gate:.3f}: M4 `{_f(bm, 'p50_us'):.1f} µs` ({bm['precision']}, {_f(bm, 'index_bytes')/1e6:.1f} MB, {_f(bm, 'qps_per_mb'):.1f} QPS/MB) "
                    f"vs hnswlib `{_f(bh, 'p50_us'):.1f} µs` (`{bh['config']}`, batch `{bh['qps_batch']}` QPS, {_f(bh, 'index_bytes')/1e6:.1f} MB, {_f(bh, 'qps_per_mb'):.1f} QPS/MB)"
                )
            elif hc:
                bh = min(hc, key=lambda r: _f(r, "p50_us", 1e18))
                cmp_parts.append(f"≥{gate:.3f}: hnswlib cleared at `{_f(bh, 'p50_us'):.1f} µs` ({bh['config']}); M4 did not clear")
        lines.append("4. **M4 vs `hnswlib-128D`:** " + ("; ".join(cmp_parts) if cmp_parts else "neither cleared gates."))

    # 5. Leaf-size skew & dup_scored_ratio
    m4_rep15 = [r for r in rows if r["engine"] == "tessel_m4" and "32x32,rep=0.15" in r["config"]]
    if m4_rep15:
        ex = m4_rep15[-1]
        lines.append(
            f"5. **Leaf-size skew & duplicate scoring (`32x32 rep=0.15`):** "
            f"`leaf=(min={ex['leaf_min']}, p50={ex['leaf_p50']}, p95={ex['leaf_p95']}, max={ex['leaf_max']})`, "
            f"`dup_scored_ratio={ex['dup_scored_ratio']}`, `p95/p50={ex['p95_p50_ratio']}`."
        )

    text = "\n".join(lines) + "\n"
    out_md.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--machine-info", default="")
    parser.add_argument("--out-md", default="summary.md")
    parser.add_argument("--run-hnsw", choices=["true", "false"], default="true")
    parser.add_argument("--wall-s", type=float, default=None)
    args = parser.parse_args()

    split_dir = Path(args.split_dir)
    csv_path = Path(args.csv)
    if args.run_hnsw == "true":
        run_hnsw(split_dir, csv_path)
    else:
        print("Skipping hnswlib (--run-hnsw=false)")

    mi_path = Path(args.machine_info) if args.machine_info else None
    md = build_summary(csv_path, mi_path, Path(args.out_md), args.wall_s)
    print(md)


if __name__ == "__main__":
    main()
