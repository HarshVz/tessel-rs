"""Optional script to benchmark a cached .npy dataset via the `tessel` Python wrapper.

Usage:
    python scripts/bench_50k.py --corpus data/corpus_128_u32.npy --queries data/queries_128_u32.npy
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=str, required=True, help="C-order float32 .npy corpus")
    parser.add_argument("--queries", type=str, required=True, help="C-order float32 .npy queries")
    parser.add_argument("--out", type=str, default="index_50k.tssl")
    parser.add_argument("--quantize", choices=["f32", "u8"], default="f32")
    parser.add_argument("--parents", type=int, default=32)
    parser.add_argument("--children", type=int, default=32)
    parser.add_argument("--rep-budget", type=float, default=0.20)
    args = parser.parse_args()

    import tessel

    corpus = np.ascontiguousarray(np.load(args.corpus)[:50_000], dtype=np.float32)
    queries = np.ascontiguousarray(np.load(args.queries), dtype=np.float32)

    t0 = time.perf_counter()
    stats = tessel.build(
        corpus, args.out,
        parents=args.parents, children=args.children,
        seam_m=16, rep_budget=args.rep_budget,
        quantize=args.quantize, seed=42,
    )
    print(f"Built {args.out} in {time.perf_counter() - t0:.2f}s:", stats)

    idx = tessel.Index.load(args.out, mmap=True)
    for i in range(min(50, len(queries))):
        idx.search(queries[i], k=10, w=12, k1=4, hops=1)

    lats = []
    for i in range(min(500, len(queries))):
        t1 = time.perf_counter()
        idx.search(queries[i], k=10, w=12, k1=4, hops=1)
        lats.append((time.perf_counter() - t1) * 1e6)
    lats.sort()
    p50 = lats[len(lats) // 2]
    p95 = lats[int(len(lats) * 0.95)]
    print(f"tessel ({args.quantize}) p50={p50:.1f} us, p95={p95:.1f} us ({Path(args.out).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
