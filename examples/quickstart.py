"""Minimal end-to-end example for the `tessel` M4 vector search index."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import tessel


def make_clustered_data(
    n_docs: int = 5_000,
    dims: int = 128,
    n_queries: int = 50,
    n_topics: int = 32,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_topics, dims), dtype=np.float32)
    topic_ids = rng.integers(0, n_topics, size=n_docs)
    vectors = centers[topic_ids] + 0.35 * rng.standard_normal((n_docs, dims), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    q_src = rng.integers(0, n_docs, size=n_queries)
    queries = vectors[q_src] + 0.15 * rng.standard_normal((n_queries, dims), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors, dtype=np.float32), np.ascontiguousarray(queries, dtype=np.float32)


def exact_topk(vectors: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    sims = queries @ vectors.T
    return np.argsort(-sims, axis=1)[:, :k]


def main() -> None:
    print(f"tessel v{tessel.__version__} | SIMD kernels: {tessel.active_simd_kernels()}")

    vectors, queries = make_clustered_data()
    k = 10
    gt = exact_topk(vectors, queries, k)

    with tempfile.TemporaryDirectory() as tmpdir:
        for quantize in ("f32", "u8"):
            index_path = str(Path(tmpdir) / f"demo_{quantize}.tssl")

            # 1. Build a .tssl v1 index directly to disk
            stats = tessel.build(
                vectors,
                index_path,
                parents=16,
                children=16,
                seam_m=12,
                rep_budget=0.15,
                quantize=quantize,
                seed=42,
            )

            # 2. Load from disk (supports mmap=True) and verify bytes round-trip
            index = tessel.Index.load(index_path, mmap=True)
            reloaded = tessel.Index.from_bytes(index.to_bytes())

            # 3. Single-query & batch search
            ids_0, scores_0 = reloaded.search(queries[0], k=k, w=16, k1=4, hops=1)
            batch_ids, batch_scores = reloaded.search_batch(queries, k=k, w=16, k1=4, hops=1)
            assert np.array_equal(ids_0, batch_ids[0])
            assert np.allclose(scores_0, batch_scores[0])

            # 4. Compute Recall@10 against exact cosine ground truth
            hits = sum(len(set(batch_ids[i].tolist()) & set(gt[i].tolist())) for i in range(len(queries)))
            recall = hits / (len(queries) * k)
            size_mb = stats["index_bytes"] / (1024 * 1024)
            print(
                f"[{quantize}] {reloaded} | size={size_mb:.2f} MB | "
                f"rep_ratio={stats['rep_ratio']:.2f} | R@{k}={recall:.4f}"
            )


if __name__ == "__main__":
    main()
