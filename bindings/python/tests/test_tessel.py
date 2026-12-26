from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tessel


def _make_clustered(
    n_docs: int = 1200,
    dims: int = 64,
    n_queries: int = 20,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_topics = 24
    centers = rng.standard_normal((n_topics, dims), dtype=np.float32)
    topics = rng.integers(0, n_topics, size=n_docs)
    vecs = centers[topics] + 0.35 * rng.standard_normal((n_docs, dims), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    q_idx = rng.integers(0, n_docs, size=n_queries)
    queries = vecs[q_idx] + 0.12 * rng.standard_normal((n_queries, dims), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return np.ascontiguousarray(vecs, dtype=np.float32), np.ascontiguousarray(queries, dtype=np.float32)


@pytest.mark.parametrize("quantize", ["f32", "u8"])
def test_roundtrip_disk_mmap_and_bytes_parity(tmp_path: Path, quantize: str) -> None:
    vecs, queries = _make_clustered(1200, 64, 15, seed=11)
    out_path = str(tmp_path / f"idx_{quantize}.tssl")

    stats = tessel.build(
        vecs,
        out_path,
        parents=8,
        children=8,
        seam_m=8,
        rep_budget=0.20,
        quantize=quantize,
        iters=10,
        seed=11,
    )
    assert stats["n_docs"] == 1200
    assert stats["dims"] == 64
    assert stats["dtype"] == quantize
    assert abs(stats["rep_ratio"] - 1.20) <= 0.002
    assert stats["index_bytes"] == Path(out_path).stat().st_size

    idx_mem = tessel.Index.build(
        vecs,
        parents=8,
        children=8,
        seam_m=8,
        rep_budget=0.20,
        quantize=quantize,
        iters=10,
        seed=11,
    )
    idx_disk = tessel.Index.load(out_path, mmap=False)
    idx_mmap = tessel.Index.load(out_path, mmap=True)
    raw = idx_mem.to_bytes()
    assert raw == Path(out_path).read_bytes()
    idx_bytes = tessel.Index.from_bytes(raw)

    save_path = str(tmp_path / f"saved_{quantize}.tssl")
    idx_mem.save(save_path)
    assert Path(save_path).read_bytes() == raw

    assert len(idx_mem) == 1200
    assert idx_mem.n_docs == 1200
    assert idx_mem.n_stored == stats["n_stored"]
    assert idx_mem.dims == 64
    assert idx_mem.dtype == quantize
    assert idx_mem.index_bytes == len(raw)
    assert f"dtype='{quantize}'" in repr(idx_mem)

    for q in queries:
        id_m, sc_m = idx_mem.search(q, k=10, w=12, k1=4, hops=1)
        id_d, sc_d = idx_disk.search(q, k=10, w=12, k1=4, hops=1)
        id_mm, sc_mm = idx_mmap.search(q, k=10, w=12, k1=4, hops=1)
        id_b, sc_b = idx_bytes.search(q, k=10, w=12, k1=4, hops=1)

        assert id_m.dtype == np.uint32
        assert sc_m.dtype == np.float32
        assert np.array_equal(id_m, id_d)
        assert np.array_equal(id_m, id_mm)
        assert np.array_equal(id_m, id_b)
        assert np.array_equal(sc_m, sc_d)
        assert np.array_equal(sc_m, sc_mm)
        assert np.array_equal(sc_m, sc_b)

        # Scores must be descending and IDs must be deduplicated
        assert np.all(sc_m[:-1] >= sc_m[1:])
        assert len(set(id_m.tolist())) == len(id_m)


@pytest.mark.parametrize("quantize,min_recall", [("f32", 0.90), ("u8", 0.85)])
def test_recall_and_batch_search_parity(quantize: str, min_recall: float) -> None:
    vecs, queries = _make_clustered(2000, 64, 30, seed=42)
    idx = tessel.Index.build(
        vecs,
        parents=8,
        children=8,
        seam_m=10,
        rep_budget=0.20,
        quantize=quantize,
        iters=12,
        seed=42,
    )

    k = 10
    b_ids, b_scores = idx.search_batch(queries, k=k, w=16, k1=4, hops=1)
    assert b_ids.shape == (len(queries), k)
    assert b_scores.shape == (len(queries), k)
    assert b_ids.dtype == np.uint32
    assert b_scores.dtype == np.float32

    for i, q in enumerate(queries):
        s_ids, s_scores = idx.search(q, k=k, w=16, k1=4, hops=1)
        assert np.array_equal(b_ids[i], s_ids)
        assert np.array_equal(b_scores[i], s_scores)

    # Empty batch should return empty (0, k) arrays cleanly
    empty_ids, empty_scores = idx.search_batch(np.empty((0, 64), dtype=np.float32), k=k)
    assert empty_ids.shape == (0, k)
    assert empty_scores.shape == (0, k)

    # Check recall against brute-force cosine ground truth
    gt = np.argsort(-(queries @ vecs.T), axis=1)[:, :k]
    hits = sum(len(set(b_ids[i].tolist()) & set(gt[i].tolist())) for i in range(len(queries)))
    recall = hits / (len(queries) * k)
    assert recall >= min_recall, f"{quantize} R@{k}={recall:.4f} < {min_recall}"


def test_custom_doc_ids_and_matryoshka_dims() -> None:
    vecs, queries = _make_clustered(600, 128, 10, seed=99)
    doc_ids = (np.arange(600, dtype=np.uint32) * 10 + 1000)

    idx = tessel.Index.build(
        vecs,
        doc_ids=doc_ids,
        dims=64,
        parents=6,
        children=6,
        seam_m=6,
        rep_budget=0.15,
        quantize="f32",
        iters=8,
        seed=99,
    )
    assert idx.dims == 64

    # Both 64D truncated and full 128D Matryoshka queries should return identical results
    ids_64, sc_64 = idx.search(np.ascontiguousarray(queries[0, :64]), k=5, w=12, k1=4, hops=1)
    ids_128, sc_128 = idx.search(queries[0], k=5, w=12, k1=4, hops=1)
    assert np.array_equal(ids_64, ids_128)
    assert np.array_equal(sc_64, sc_128)
    assert all(int(x) in set(doc_ids.tolist()) for x in ids_64)


def test_simd_kernels_metadata() -> None:
    kernels = tessel.active_simd_kernels()
    assert set(kernels.keys()) == {"f32", "u8"}
    assert kernels["f32"] in {"avx512f_4acc", "avx2_fma_4acc", "scalar_4acc"}
    assert kernels["u8"] in {"avx512bw_i16_madd", "avx2_i16_madd", "scalar_i16"}


def test_error_handling(tmp_path: Path) -> None:
    vecs, queries = _make_clustered(128, 32, 2, seed=3)

    # Fortran-order (column-major) and strided non-contiguous vectors
    with pytest.raises(ValueError, match="C-contiguous"):
        tessel.Index.build(np.asfortranarray(vecs))
    with pytest.raises(ValueError, match="C-contiguous"):
        tessel.Index.build(vecs[::2, ::2])

    # Invalid quantize string
    with pytest.raises(ValueError, match="quantize"):
        tessel.Index.build(vecs, quantize="int4")  # type: ignore[arg-type]

    # Mismatched doc_ids length
    with pytest.raises(ValueError, match="doc_ids"):
        tessel.Index.build(vecs, doc_ids=np.arange(10, dtype=np.uint32))

    idx = tessel.Index.build(vecs, parents=4, children=4, seam_m=4, iters=5)

    # Short query vector
    with pytest.raises(ValueError, match="dims"):
        idx.search(np.ones(16, dtype=np.float32))

    # Short batch query dims
    with pytest.raises(ValueError, match="dims"):
        idx.search_batch(np.ones((2, 16), dtype=np.float32))

    # Corrupt / truncated bytes
    with pytest.raises(ValueError):
        tessel.Index.from_bytes(b"NOT_A_TSSL_FILE")

    raw = idx.to_bytes()
    with pytest.raises(ValueError):
        tessel.Index.from_bytes(raw[:-8])

    # Missing file on disk
    with pytest.raises(OSError):
        tessel.Index.load(str(tmp_path / "does_not_exist.tssl"))
