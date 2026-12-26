# Tessel Benchmarks

Raw single-threaded benchmark CSVs and chart generator for [docs/BENCHMARKS.md](../docs/BENCHMARKS.md).

## Stored Datasets

- `data/runs_1m_rivals.csv` — SIFT-1M (`1,000,000 × 128D`) single-threaded shootout on `AMD EPYC 7763` (AVX2-only, pure DRAM): `tessel_m4 (u8)` vs. `FAISS IVF-SQ8`, `FAISS HNSW-SQ8`, `ScaNN AH+reorder`, `hnswlib (f32)`.
- `data/runs_200k_rivals.csv` — SIFT-200k (`200,000 × 128D`) single-threaded shootout on `AMD EPYC 9V74` (AVX-512, `32 MiB` L3 crossover): `tessel_m4 (u8/f32)` vs. `FAISS`, `ScaNN`, `hnswlib`, `USearch`.
- `data/runs_200k_compare.csv` — SIFT-200k internal ablations (`M4` vs. flat `M2`, replication `rep=0.00` vs. `0.15`, SIMD kernel microbenchmarks) on `Intel Xeon 6973P-C`.

## Regenerating Charts & Tables

```bash
python3 -m pip install pandas matplotlib numpy
python3 benchmarks/plot_benchmarks.py
```

This writes `docs/assets/sift_1m_rivals.png` and `docs/assets/sift_200k_rivals.png` and prints the exact log-miss interpolated tables used in [docs/BENCHMARKS.md](../docs/BENCHMARKS.md).
