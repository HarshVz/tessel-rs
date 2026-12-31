#!/usr/bin/env python3
"""Single-threaded SIFT-200k rivals shootout: FAISS, USearch, Google ScaNN, hnswlib + summary_rivals.md."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np

CSV_HEADER = [
    "engine", "family", "precision", "config", "build_s", "index_bytes",
    "recall_at_10", "p50_us", "p95_us", "p95_p50_ratio",
    "qps_single", "qps_batch", "batch_us_per_q", "qps_per_mb",
    "qps_batch_per_mb", "speedup_vs_bruteforce",
]


def _append_rows(csv_path: Path, rows: list[list[str]]) -> None:
    need_hdr = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if need_hdr:
            w.writerow(CSV_HEADER)
        w.writerows(rows)


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _recall_single(ids: np.ndarray, gt_row: np.ndarray) -> float:
    return len(set(np.asarray(ids).reshape(-1).tolist()) & set(gt_row.tolist())) / max(1, len(gt_row))


def _measure_engine(
    *,
    engine: str,
    family: str,
    precision: str,
    config: str,
    build_s: float,
    index_bytes: int,
    bf_p50_us: float,
    queries: np.ndarray,
    gt: np.ndarray,
    warmup: int,
    single_fn: Callable[[np.ndarray], np.ndarray],
    batch_fn: Callable[[np.ndarray], np.ndarray],
    passes: int = 3,
) -> list[str]:
    q_n = queries.shape[0]
    for qi in range(min(warmup, q_n)):
        single_fn(queries[qi])

    p50s, p95s = [], []
    r_sum = 0.0
    for p in range(passes):
        lats = np.empty(q_n, dtype=np.float64)
        rt = 0.0
        for j in range(q_n):
            t0 = time.perf_counter()
            ids = single_fn(queries[j])
            lats[j] = (time.perf_counter() - t0) * 1e6
            if p == passes - 1:
                rt += _recall_single(ids, gt[j])
        p50s.append(float(np.percentile(lats, 50)))
        p95s.append(float(np.percentile(lats, 95)))
        if p == passes - 1:
            r_sum = rt

    p50_us = float(np.median(p50s))
    p95_us = float(np.median(p95s))
    ratio = p95_us / max(p50_us, 0.01)
    qps_single = 1e6 / max(p50_us, 0.01)

    # Single-threaded batch timing (3 passes -> median throughput)
    batch_fn(queries[: min(warmup, q_n)])
    b_qps_list = []
    for _ in range(passes):
        tb0 = time.perf_counter()
        batch_fn(queries)
        bs = max(time.perf_counter() - tb0, 1e-9)
        b_qps_list.append(q_n / bs)
    qps_batch = float(np.median(b_qps_list))
    batch_us_per_q = 1e6 / max(qps_batch, 1e-6)

    mb = max(index_bytes / 1e6, 1e-9)
    qps_per_mb = qps_single / mb
    qps_batch_per_mb = qps_batch / mb
    speedup = bf_p50_us / max(p50_us, 0.01)
    r10 = r_sum / q_n

    return [
        engine, family, precision, config, f"{build_s:.3f}", str(index_bytes),
        f"{r10:.6f}", f"{p50_us:.2f}", f"{p95_us:.2f}", f"{ratio:.3f}",
        f"{qps_single:.1f}", f"{qps_batch:.1f}", f"{batch_us_per_q:.2f}",
        f"{qps_per_mb:.2f}", f"{qps_batch_per_mb:.2f}", f"{speedup:.2f}",
    ]


def _sanity_check(engine: str, rows: list[list[str]]) -> None:
    if not rows:
        return
    max_r = max(float(r[6]) for r in rows)
    if max_r < 0.70:
        raise RuntimeError(f"Metric sanity check FAILED for {engine}: max R@10={max_r:.4f} (< 0.70)")


def run_hnswlib(base: np.ndarray, queries: np.ndarray, gt: np.ndarray, meta: dict, csv_path: Path) -> None:
    import hnswlib

    n, d = base.shape
    k = int(meta["k"])
    warmup = int(meta["warmup"])
    bf_p50 = float(meta["bf_p50_us"])

    t0 = time.perf_counter()
    idx = hnswlib.Index(space="ip", dim=d)
    idx.init_index(max_elements=n, ef_construction=200, M=16, random_seed=42)
    idx.set_num_threads(1)
    idx.add_items(base, np.arange(n, dtype=np.int32), num_threads=1)
    build_s = time.perf_counter() - t0

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tmp_path = tf.name
    try:
        idx.save_index(tmp_path)
        index_bytes = os.path.getsize(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    print(f"[hnswlib f32] build={build_s:.2f}s bytes={index_bytes} ({index_bytes/1e6:.2f} MB)")
    rows = []
    for ef in (16, 24, 32, 40, 48, 64, 128, 256):
        idx.set_ef(ef)
        rows.append(_measure_engine(
            engine="hnswlib", family="hnsw", precision="f32",
            config=f"M=16,efc=200,ef={ef}", build_s=build_s, index_bytes=index_bytes,
            bf_p50_us=bf_p50, queries=queries, gt=gt, warmup=warmup,
            single_fn=lambda q: idx.knn_query(q, k=k)[0][0],
            batch_fn=lambda qs: idx.knn_query(qs, k=k)[0],
        ))
    _sanity_check("hnswlib", rows)
    _append_rows(csv_path, rows)


def run_faiss(base: np.ndarray, queries: np.ndarray, gt: np.ndarray, meta: dict, csv_path: Path, notes: list[str]) -> None:
    import faiss

    faiss.omp_set_num_threads(1)
    n, d = base.shape
    k = int(meta["k"])
    warmup = int(meta["warmup"])
    bf_p50 = float(meta["bf_p50_us"])

    # 1. IVF1024,SQ8 & IVF2048,SQ8
    for nlist in (1024, 2048):
        try:
            t0 = time.perf_counter()
            idx = faiss.index_factory(d, f"IVF{nlist},SQ8", faiss.METRIC_INNER_PRODUCT)
            idx.train(base)
            idx.add(base)
            build_s = time.perf_counter() - t0
            index_bytes = int(len(faiss.serialize_index(idx)))
            print(f"[faiss_ivf_sq8 IVF{nlist},SQ8] build={build_s:.2f}s bytes={index_bytes} ({index_bytes/1e6:.2f} MB)")
            rows = []
            for np_val in (8, 16, 24, 32, 48, 64, 96, 128):
                idx.nprobe = np_val
                rows.append(_measure_engine(
                    engine="faiss_ivf_sq8", family="ivf", precision="sq8",
                    config=f"IVF{nlist},SQ8,nprobe={np_val}", build_s=build_s, index_bytes=index_bytes,
                    bf_p50_us=bf_p50, queries=queries, gt=gt, warmup=warmup,
                    single_fn=lambda q: idx.search(q[None, :], k)[1][0],
                    batch_fn=lambda qs: idx.search(qs, k)[1],
                ))
            _sanity_check(f"faiss_ivf_sq8_IVF{nlist}", rows)
            _append_rows(csv_path, rows)
            del idx
        except Exception as e:
            msg = f"faiss_ivf_sq8 (IVF{nlist}): {e}"
            print(f"SKIP {msg}")
            notes.append(msg)

    # 2. HNSW16,SQ8
    try:
        t0 = time.perf_counter()
        idx = faiss.index_factory(d, "HNSW16,SQ8", faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = 200
        idx.train(base)
        idx.add(base)
        build_s = time.perf_counter() - t0
        index_bytes = int(len(faiss.serialize_index(idx)))
        print(f"[faiss_hnsw_sq8 HNSW16,SQ8] build={build_s:.2f}s bytes={index_bytes} ({index_bytes/1e6:.2f} MB)")
        rows = []
        for ef in (16, 24, 32, 40, 48, 64, 128, 256):
            idx.hnsw.efSearch = ef
            rows.append(_measure_engine(
                engine="faiss_hnsw_sq8", family="hnsw", precision="sq8",
                config=f"HNSW16,SQ8,efc=200,ef={ef}", build_s=build_s, index_bytes=index_bytes,
                bf_p50_us=bf_p50, queries=queries, gt=gt, warmup=warmup,
                single_fn=lambda q: idx.search(q[None, :], k)[1][0],
                batch_fn=lambda qs: idx.search(qs, k)[1],
            ))
        _sanity_check("faiss_hnsw_sq8", rows)
        _append_rows(csv_path, rows)
        del idx
    except Exception as e:
        msg = f"faiss_hnsw_sq8: {e}"
        print(f"SKIP {msg}")
        notes.append(msg)

    # 3. IVF1024,PQ32x4fs (+ optional PQ64x4fs & RFlat if fast)
    for spec, eng_name in (
        ("IVF1024,PQ32x4fs", "faiss_ivf_pqfs"),
        ("IVF1024,PQ32x4fs,RFlat", "faiss_ivf_pqfs_rflat"),
        ("IVF1024,PQ64x4fs", "faiss_ivf_pqfs"),
    ):
        try:
            t0 = time.perf_counter()
            idx = faiss.index_factory(d, spec, faiss.METRIC_INNER_PRODUCT)
            idx.train(base)
            idx.add(base)
            build_s = time.perf_counter() - t0
            index_bytes = int(len(faiss.serialize_index(idx)))
            print(f"[{eng_name} {spec}] build={build_s:.2f}s bytes={index_bytes} ({index_bytes/1e6:.2f} MB)")
            if build_s > 60.0:
                notes.append(f"{eng_name} ({spec}): slow build {build_s:.1f}s (ran anyway)")
            is_rflat = "RFlat" in spec
            if is_rflat:
                idx_ivf = faiss.downcast_index(idx.base_index)
                params = faiss.SearchParametersIVF(nprobe=32)
            rows = []
            for np_val in (16, 32, 48, 64, 96, 128):
                if is_rflat:
                    idx_ivf.nprobe = np_val
                    idx.k_factor = 4
                    cfg = f"{spec},kfac=4,nprobe={np_val}"
                else:
                    idx.nprobe = np_val
                    cfg = f"{spec},nprobe={np_val}"
                rows.append(_measure_engine(
                    engine=eng_name, family="ivf_pq", precision="pq4fs" if not is_rflat else "pq4fs+f32",
                    config=cfg, build_s=build_s, index_bytes=index_bytes,
                    bf_p50_us=bf_p50, queries=queries, gt=gt, warmup=warmup,
                    single_fn=lambda q: idx.search(q[None, :], k)[1][0],
                    batch_fn=lambda qs: idx.search(qs, k)[1],
                ))
            max_r = max(float(r[6]) for r in rows)
            if max_r < 0.70:
                notes.append(f"{eng_name} ({spec}): low max R@10={max_r:.4f} (likely 4-bit PQ quantization ceiling)")
            _append_rows(csv_path, rows)
            del idx
        except Exception as e:
            msg = f"{eng_name} ({spec}): {e}"
            print(f"SKIP {msg}")
            notes.append(msg)


def run_usearch(base: np.ndarray, queries: np.ndarray, gt: np.ndarray, meta: dict, csv_path: Path, notes: list[str]) -> None:
    import usearch
    from usearch.index import Index as UIndex

    n, d = base.shape
    k = int(meta["k"])
    warmup = int(meta["warmup"])
    bf_p50 = float(meta["bf_p50_us"])
    keys = np.arange(n, dtype=np.uint64)
    print(f"usearch version: {getattr(usearch, '__version__', 'unknown')}")

    for dtype_str in ("i8", "f32"):
        try:
            t0 = time.perf_counter()
            idx = UIndex(
                ndim=d, metric="ip", dtype=dtype_str,
                connectivity=16, expansion_add=200, expansion_search=64,
            )
            idx.add(keys, base, threads=1)
            build_s = time.perf_counter() - t0
            try:
                index_bytes = int(idx.serialized_length)
            except Exception:
                with tempfile.NamedTemporaryFile(suffix=".usearch", delete=False) as tf:
                    p = tf.name
                try:
                    idx.save(p)
                    index_bytes = os.path.getsize(p)
                finally:
                    if os.path.exists(p):
                        os.remove(p)

            print(f"[usearch {dtype_str}] build={build_s:.2f}s bytes={index_bytes} ({index_bytes/1e6:.2f} MB)")
            rows = []
            for ef in (16, 24, 32, 40, 48, 64, 128, 256):
                idx.expansion_search = ef
                rows.append(_measure_engine(
                    engine="usearch", family="hnsw", precision=dtype_str,
                    config=f"M=16,efa=200,efs={ef}", build_s=build_s, index_bytes=index_bytes,
                    bf_p50_us=bf_p50, queries=queries, gt=gt, warmup=warmup,
                    single_fn=lambda q: idx.search(q, k, threads=1).keys,
                    batch_fn=lambda qs: idx.search(qs, k, threads=1).keys,
                ))
            _sanity_check(f"usearch_{dtype_str}", rows)
            _append_rows(csv_path, rows)
            del idx
        except Exception as e:
            msg = f"usearch ({dtype_str}): {e}"
            print(f"SKIP {msg}")
            notes.append(msg)


def run_scann(base: np.ndarray, queries: np.ndarray, gt: np.ndarray, meta: dict, csv_path: Path, notes: list[str]) -> None:
    try:
        import scann
    except Exception as e:
        msg = f"scann import failed: {e}"
        print(f"SKIP {msg}")
        notes.append(msg)
        return

    n, d = base.shape
    k = int(meta["k"])
    warmup = int(meta["warmup"])
    bf_p50 = float(meta["bf_p50_us"])

    for reorder_k, eng_name, prec in (
        (None, "scann_ah", "ah4"),
        (100, "scann_ah_reorder", "ah4+f32"),
    ):
        try:
            t0 = time.perf_counter()
            b = scann.scann_ops_pybind.builder(base, k, "dot_product")
            b = b.tree(num_leaves=1024, num_leaves_to_search=32, training_sample_size=min(n, 200_000))
            b = b.score_ah(2, anisotropic_quantization_threshold=0.2)
            if reorder_k is not None:
                b = b.reorder(reorder_k)
            searcher = b.build()
            build_s = time.perf_counter() - t0

            tmp_dir = Path(tempfile.mkdtemp(prefix="scann_ser_"))
            try:
                searcher.serialize(str(tmp_dir))
                index_bytes = _dir_bytes(tmp_dir)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

            print(f"[{eng_name} {prec}] build={build_s:.2f}s bytes={index_bytes} ({index_bytes/1e6:.2f} MB)")
            rows = []
            for lts in (16, 24, 32, 48, 64, 96, 128):
                pre = reorder_k if reorder_k is not None else -1
                rows.append(_measure_engine(
                    engine=eng_name, family="tree_ah", precision=prec,
                    config=f"leaves=1024,lts={lts}" + (f",reorder={reorder_k}" if reorder_k else ""),
                    build_s=build_s, index_bytes=index_bytes,
                    bf_p50_us=bf_p50, queries=queries, gt=gt, warmup=warmup,
                    single_fn=lambda q, l=lts, pr=pre: searcher.search(q, final_num_neighbors=k, pre_reorder_num_neighbors=pr, leaves_to_search=l)[0],
                    batch_fn=lambda qs, l=lts, pr=pre: searcher.search_batched(qs, final_num_neighbors=k, pre_reorder_num_neighbors=pr, leaves_to_search=l)[0],
                ))
            max_r = max(float(r[6]) for r in rows)
            if max_r < 0.70:
                notes.append(f"{eng_name}: low max R@10={max_r:.4f} (AH without reorder ceiling)")
            _append_rows(csv_path, rows)
            del searcher
        except Exception as e:
            msg = f"{eng_name}: {e}"
            print(f"SKIP {msg}")
            notes.append(msg)


def _f(row: dict[str, str], key: str, default: float = 0.0) -> float:
    v = row.get(key, "")
    return default if v in ("", "N/A", None) else float(v)


def _parse_l3_mib(text: str) -> tuple[str, float | None]:
    for line in text.splitlines():
        if "L3 cache:" in line:
            raw = line.split("L3 cache:", 1)[1].strip()
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(KiB|MiB|GiB|KB|MB|GB)", raw, re.I)
            if not m:
                return raw, None
            val, unit = float(m.group(1)), m.group(2).lower()
            if unit.startswith("g"): return raw, val * 1024.0
            if unit.startswith("k"): return raw, val / 1024.0
            return raw, val
    return "unknown", None


def build_summary(csv_path: Path, machine_info: Path | None, out_md: Path, wall_s: float, notes: list[str]) -> str:
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    bf = next((r for r in rows if r["engine"] == "bruteforce"), None)
    mtxt = machine_info.read_text(encoding="utf-8").strip() if (machine_info and machine_info.exists()) else ""
    l3_raw, l3_mib = _parse_l3_mib(mtxt)

    lines = ["# SIFT-200k Rivals Shootout (`tessel_m4` vs FAISS vs USearch vs ScaNN vs `hnswlib`)\n"]
    lines.append(
        "> **Scope:** Single-threaded (`taskset -c 0`, 1 thread everywhere), `sift-200k × 128D` L2-normalized "
        "(`cosine_l2_normalized_ip` across ALL engines, exact recomputed GT). Memory uses exact serialized `index_bytes`.\n"
    )
    if mtxt:
        lines.append("## Machine & Environment\n```text\n" + mtxt + "\n```\n")
    if bf:
        lines.append(
            f"- **Exact Brute Force (`f32`, 102.40 MB):** `p50 = {_f(bf, 'p50_us'):.1f} µs`, `p95 = {_f(bf, 'p95_us'):.1f} µs`"
        )
    lines.append(f"- **Runner L3 cache:** `{l3_raw}`")
    lines.append(f"- **Total end-to-end wall time:** `{wall_s:.1f}s` | **CSV rows:** `{len(rows)}`\n")

    # Unique (engine, precision) pairs in canonical order
    pairs: list[tuple[str, str]] = []
    for r in rows:
        if r["engine"] == "bruteforce":
            continue
        p = (r["engine"], r["precision"])
        if p not in pairs:
            pairs.append(p)

    # Peak R@10 & Build Speed Table
    lines.append("## Peak Recall@10 & Build Speed\n")
    lines.append("| Engine | Prec | Best Config | R@10 | p50 (µs) | Batch (µs/q) | p95/p50 | Index (MB) | L3 Fit | Build (s) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|---:|")
    for eng, prec in pairs:
        cs = [r for r in rows if r["engine"] == eng and r["precision"] == prec]
        b = max(cs, key=lambda r: (_f(r, "recall_at_10"), -_f(r, "p50_us", 1e18)))
        mb = _f(b, "index_bytes") / 1e6
        fit = ("yes" if mb <= l3_mib * 1.048576 else "no") if l3_mib else "—"
        lines.append(
            f"| `{eng}` | `{prec}` | `{b['config']}` | {_f(b, 'recall_at_10'):.4f} | "
            f"**{_f(b, 'p50_us'):.1f}** | {b['batch_us_per_q']} | {b['p95_p50_ratio']} | "
            f"{mb:.2f} | {fit} | {_f(b, 'build_s'):.1f} |"
        )
    lines.append("")

    # Recall Gates Table
    lines.append("## Fastest Config per Engine at Recall@10 Gates\n")
    lines.append("| Gate | Engine | Prec | Config | R@10 | p50 (µs) | Batch (µs/q) | Index (MB) | QPS/MB (single) | QPS/MB (batch) |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for gate in (0.850, 0.900, 0.935, 0.950, 0.970):
        for eng, prec in pairs:
            cs = [r for r in rows if r["engine"] == eng and r["precision"] == prec and _f(r, "recall_at_10") >= gate]
            if not cs:
                continue
            b = min(cs, key=lambda r: _f(r, "p50_us", 1e18))
            mb = _f(b, "index_bytes") / 1e6
            lines.append(
                f"| ≥{gate:.3f} | `{eng}` | `{prec}` | `{b['config']}` | {_f(b, 'recall_at_10'):.4f} | "
                f"**{_f(b, 'p50_us'):.1f}** | {b['batch_us_per_q']} | {mb:.2f} | "
                f"{_f(b, 'qps_per_mb'):.1f} | {b['qps_batch_per_mb']} |"
            )
    lines.append("")

    # Head-to-Head Callouts
    lines.append("## Head-to-Head Callouts (at `R@10 ≥ 0.950`)\n")
    def best_at(eng: str, prec: str | None = None, gate: float = 0.950) -> dict[str, str] | None:
        cs = [r for r in rows if r["engine"] == eng and (prec is None or r["precision"] == prec) and _f(r, "recall_at_10") >= gate]
        return min(cs, key=lambda r: _f(r, "p50_us", 1e18)) if cs else None

    m4 = best_at("tessel_m4", "u8", 0.950)
    def fmt_cmp(name: str, eng: str, prec: str | None = None) -> str:
        r = best_at(eng, prec, 0.950)
        if not m4:
            return f"- **{name}:** `tessel_m4 u8` did not clear 0.950."
        if not r:
            return f"- **{name}:** did not clear `R@10 ≥ 0.950` (or was skipped)."
        return (
            f"- **vs `{name}`:** M4 `u8` `{_f(m4, 'p50_us'):.1f} µs` (`{_f(m4, 'index_bytes')/1e6:.1f} MB`, `{_f(m4, 'qps_per_mb'):.1f}` QPS/MB, build `{_f(m4, 'build_s'):.1f}s`) "
            f"vs `{name}` `{_f(r, 'p50_us'):.1f} µs` (batch `{r['batch_us_per_q']} µs/q`, `{_f(r, 'index_bytes')/1e6:.1f} MB`, "
            f"`{_f(r, 'qps_per_mb'):.1f}` QPS/MB single / `{r['qps_batch_per_mb']}` batch, build `{_f(r, 'build_s'):.1f}s`)."
        )

    lines.append(fmt_cmp("faiss_ivf_sq8", "faiss_ivf_sq8"))
    lines.append(fmt_cmp("faiss_hnsw_sq8", "faiss_hnsw_sq8"))
    lines.append(fmt_cmp("usearch i8", "usearch", "i8"))
    lines.append(fmt_cmp("scann_ah_reorder", "scann_ah_reorder"))
    lines.append(fmt_cmp("faiss_ivf_pqfs_rflat", "faiss_ivf_pqfs_rflat"))
    lines.append(fmt_cmp("hnswlib f32", "hnswlib", "f32"))

    if notes:
        lines.append("\n### Skipped / Warning Notes")
        for n in notes:
            lines.append(f"- {n}")

    text = "\n".join(lines) + "\n"
    out_md.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--machine-info", default="")
    parser.add_argument("--out-md", default="summary_rivals.md")
    parser.add_argument("--wall-s", type=float, default=0.0)
    args = parser.parse_args()

    split_dir = Path(args.split_dir)
    csv_path = Path(args.csv)
    meta = json.loads((split_dir / "meta.json").read_text(encoding="utf-8"))
    base = np.ascontiguousarray(np.load(split_dir / "base_128.npy"), dtype=np.float32)
    queries = np.ascontiguousarray(np.load(split_dir / "queries_128.npy"), dtype=np.float32)
    gt = np.load(split_dir / "gt_top10.npy")
    notes: list[str] = []

    for label, fn in (
        ("hnswlib", lambda: run_hnswlib(base, queries, gt, meta, csv_path)),
        ("faiss", lambda: run_faiss(base, queries, gt, meta, csv_path, notes)),
        ("usearch", lambda: run_usearch(base, queries, gt, meta, csv_path, notes)),
        ("scann", lambda: run_scann(base, queries, gt, meta, csv_path, notes)),
    ):
        try:
            fn()
        except Exception as e:
            msg = f"{label} failed: {e}"
            print(f"ERROR {msg}")
            notes.append(msg)

    md = build_summary(csv_path, Path(args.machine_info) if args.machine_info else None, Path(args.out_md), args.wall_s, notes)
    print(md)


if __name__ == "__main__":
    main()
