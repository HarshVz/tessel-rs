# Benchmarks

All numbers in this report are generated directly from the single-threaded benchmark CSVs in [`benchmarks/data/`](../benchmarks/data/) by [`benchmarks/plot_benchmarks.py`](../benchmarks/plot_benchmarks.py). No Rust algorithm or SIMD code was modified during documentation.

> **Important:** Raw latencies (`µs`) come from four different CPUs (`EPYC 7763`, `EPYC 9V74`, `EPYC 9V45`, and `Xeon 6973P-C`) with different SIMD tiers, L3 cache sizes, and timing conventions (single-query `p50` vs. 500-query batch average). Never compare absolute latencies across separate sections—compare engines only within the same section/machine.

---

## 1. TL;DR

- **50K independent sweep (`tessel-rs 0.1.3`, `EPYC 9V45`, batched 500 queries):** At `90%` `Recall@10`, `tessel_m4 (u8)` took **`11.81 µs/q`** vs. **`16.24 µs/q`** for full-precision `FAISS HNSW16 Flat (f32)` (~27% faster) and **`11.52 µs/q`** for `FAISS HNSW16 SQ8` (essentially tied, within pass-to-pass variation).
- **Compact, fast-building SQ8 IVF tier:** On SIFT-1M (`1,000,000 × 128D`, pure DRAM, AVX2-only), `tessel_m4 (u8)` is **1.7×–1.9× faster** than `FAISS IVF-SQ8` at matched recall (`0.85–0.95`), builds in `62.8s` single-threaded (**full 1M clustering**, vs. `362.3s–367.4s` for HNSW graphs), and matches `FAISS HNSW-SQ8` through `R@10 = 0.90` at **~half the serialized size** (`154.1 MB` vs. `272.3 MB`).
- **#1 memory efficiency (`QPS / MB`) through `R@10 = 0.95`:** At both `200k` and `1M`, `tessel_m4 (u8)` leads every valid engine on throughput per serialized megabyte through `0.95` recall (`34.3 QPS/MB` vs. `22.4` for `FAISS IVF-SQ8` and `22.2` for `FAISS HNSW-SQ8` at SIFT-1M `R@10 = 0.95`).
- **L3 cache crossover explains the `200k` vs. `1M` gap:** On SIFT-200k (`32 MiB` L3), `tessel_m4 (u8)` (`27.3–31.5 MB`) and `FAISS IVF-SQ8` (`27.7–28.3 MB`) fit inside L3 while HNSW/ScaNN spill into DRAM—so `tessel_m4 (u8)` beats `FAISS HNSW-SQ8` on raw latency (`49.7 µs` vs. `65.2 µs` at `0.95`). At SIFT-1M (`134–154 MB`), *every* engine spills to DRAM and HNSW catches up around `0.935–0.95`.
- **Where `tessel_m4 (u8)` loses:** Above `~0.95` recall and past `~0.97` peak recall, `f32`-backed engines win decisively. At SIFT-1M `R@10 = 0.965`, `ScaNN AH+reorder` (`108.7 µs`, `582.2 MB`) and `hnswlib (f32)` (`151.0 µs`, `660.5 MB`) are much faster than `tessel_m4 (u8)` (`374.0 µs`, `154.1 MB`) and reach `0.9930–0.9976` peak recall vs. `0.9678`.
- **No free lunch from replication:** Budgeted border replication (`rep=0.15`) raises peak recall slightly and improves `w`-matched recall, at the cost of `+14–15%` serialized size (`134.3 MB → 154.1 MB` at 1M). On SIFT-200k (`32x64`), `rep=0.00` actually wins on `QPS/MB` at `0.90` and `0.935`, while `rep=0.15` wins on raw latency only at `0.95`.

---

## 2. Methodology & Parity Rules

- **Dataset & Ground Truth:** Real SIFT1M (`128D` descriptors) from `hhy3/ann-datasets` (`sift-128-euclidean.hdf5`), L2-normalized to unit length (`float32`) so inner-product (`IP`) equals cosine similarity across every engine (`tessel`, `FAISS`, `ScaNN`, `hnswlib`, `USearch`).
- **Held-Out Queries:** `Q = 500` disjoint queries verified to have **0 exact matches** against all `200,000` or `1,000,000` base vectors. Because HDF5 precomputed neighbors use raw Euclidean distance on 1M vectors, exact top-10 ground truth was **recomputed** on each L2-normalized slice using brute-force inner product.
- **Strict Single-Threaded Execution:** Every run pinned to one core with `taskset -c 0` (where available), `RAYON_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `faiss.omp_set_num_threads(1)`, `hnswlib.set_num_threads(1)`, `usearch` `threads=1`, and single-threaded ScaNN `search()` / `search_batched()` (never `search_batched_parallel`).
- **Memory Metric:** Primary memory metric is **exact serialized `index_bytes`** (`index_bytes / 1e6` MB)—`.tssl` byte length for `tessel`, `faiss.serialize_index()` length for `FAISS`, saved directory total for `ScaNN`, saved `.bin` size for `hnswlib`, and `serialized_length` for `USearch`—avoiding misleading allocator-reused RSS deltas.
- **Timing Fairness (Single-Query vs. Batched):** `tessel` runs natively in Rust as a single-query loop (`p50_us`, `p95_us`, 3 timed passes after warmup). To avoid penalizing Python-wrapped C++ rivals for per-call FFI overhead, **all charts and log-miss interpolated tables plot rivals using their faster batched throughput (`batch_us_per_q` and `qps_batch_per_mb`)** against `tessel`'s single-query latency. Raw tables below list both single and batched rival numbers.
- **Interpolation:** Log-miss interpolated latencies interpolate linearly in `log(latency)` vs. `log(1 - Recall@10)` along each engine's Pareto frontier (matching straight segments on a log-latency vs. recall plot).

---

## 3. SIFT-1M Shootout (Pure DRAM, AVX2-Only — `36c9aa0`)

| Property | Value |
|---|---|
| GitHub Actions Run | `51519127232` (branch `bench/1m-rivals`, commit `36c9aa0`) |
| CPU / SIMD | `AMD EPYC 7763 64-Core Processor` (2 vCPUs), **AVX2-only** (no AVX-512) |
| L3 Cache | `32 MiB` (`≈ 33.6 MB`) — **all engines spill to DRAM** |
| Toolchain & Versions | `rustc 1.100.1`, `Python 3.12.16`, `numpy 2.5.5`, `faiss-cpu 1.16.1`, `hnswlib 0.8.0`, `scann 1.4.2` |
| Brute Force `f32` (`512 MB`) | `p50 = 25,303.8 µs`, `p95 = 26,297.2 µs` |
| End-to-End Wall Time | `997.0 s` |

![SIFT-1M Single-Threaded Shootout](assets/sift_1m_rivals.png)

### Build Speed, Serialized Size & Peak Recall@10

| Engine | Best-Recall Config | Peak R@10 | p50 (µs) | Batch (µs/q) | p95/p50 | Size (MB) | Build (s) | Build Scope |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `tessel_m4 (u8)` | `64x64,rep=0.15,k1=4,h=2,w=192` | `0.9678` | `548.3` | — | `1.239` | `154.10` (`134.30` at `rep=0`) | `62.8` | Full 1M clustering |
| `FAISS IVF-SQ8` | `IVF4096,SQ8,nprobe=192` | `0.9648` | `682.5` | `663.21` | `1.214` | `138.13` | `50.0` | `262,144` train sample |
| `FAISS HNSW-SQ8` | `HNSW16,SQ8,efc=200,ef=256` | `0.9722` | `473.7` | `442.46` | `1.128` | `272.26` | `367.4` | Full 1M graph |
| `ScaNN AH+reorder` | `leaves=2048,lts=192,reorder=100` | `0.9930` | `535.5` | `353.14` | `1.086` | `582.15` | `49.3` | `250,000` train sample |
| `hnswlib (f32)` | `M=16,efc=200,ef=256` | `0.9976` | `477.8` | `463.73` | `1.149` | `660.53` | `362.3` | Full 1M graph |

### Log-Miss Interpolated Matched-Recall Table (`tessel` single-q vs. rivals batched)

| Gate R@10 | `tessel_m4 (u8)` | `FAISS IVF-SQ8` | `FAISS HNSW-SQ8` | `ScaNN AH+reorder` | `hnswlib (f32)` |
|---:|---:|---:|---:|---:|---:|
| **`0.850`** | `67.7 µs` (`95.8 QPS/MB`) | `129.9 µs` (`55.7`) | `63.7 µs` (`57.6`) | `56.0 µs` (`30.7`) | `67.9 µs` (`22.3`) |
| **`0.900`** | `89.4 µs` (`72.6 QPS/MB`) | `173.3 µs` (`41.8`) | `89.6 µs` (`41.0`) | `68.5 µs` (`25.1`) | `90.2 µs` (`16.8`) |
| **`0.935`** | `141.3 µs` (`45.9 QPS/MB`) | `247.1 µs` (`29.3`) | `127.2 µs` (`28.9`) | `83.5 µs` (`20.6`) | `114.1 µs` (`13.3`) |
| **`0.950`** | `189.0 µs` (`34.3 QPS/MB`) | `323.4 µs` (`22.4`) | `165.3 µs` (`22.2`) | `93.4 µs` (`18.4`) | `127.4 µs` (`11.9`) |
| **`0.965`** | `374.0 µs` (`17.3 QPS/MB`) | N/A (max `0.9648`) | `238.3 µs` (`15.4`) | `108.7 µs` (`15.8`) | `151.0 µs` (`10.0`) |

### Raw Fastest Row Clearing Gate (Single `p50_us` vs. Batched `batch_us_per_q`)

| Gate | Engine | Config | R@10 | Single p50 (µs) | Batch (µs/q) | QPS/MB (single / batch) |
|---:|---|---|---:|---:|---:|---:|
| `≥ 0.900` | `tessel_m4 (u8)` | `64x64,rep=0.15,k1=2,h=2,w=32` | `0.9058` | `96.6` | — | `67.2` / — |
| `≥ 0.900` | `FAISS IVF-SQ8` | `IVF4096,SQ8,nprobe=48` | `0.9206` | `219.8` | `210.96` | `32.9` / `34.32` |
| `≥ 0.900` | `FAISS HNSW-SQ8` | `HNSW16,SQ8,efc=200,ef=48` | `0.9116` | `109.8` | `101.29` | `33.5` / `36.26` |
| `≥ 0.900` | `ScaNN AH+reorder` | `leaves=2048,lts=32,reorder=100` | `0.9164` | `91.8` | `74.95` | `18.7` / `22.92` |
| `≥ 0.900` | `hnswlib (f32)` | `M=16,efc=200,ef=40` | `0.9016` | `94.1` | `91.22` | `16.1` / `16.60` |
| `≥ 0.950` | `tessel_m4 (u8)` | `64x64,rep=0.15,k1=4,h=2,w=64` | `0.9518` | `194.2` | — | `33.4` / — |
| `≥ 0.950` | `FAISS IVF-SQ8` | `IVF4096,SQ8,nprobe=96` | `0.9556` | `378.5` | `370.14` | `19.1` / `19.56` |
| `≥ 0.950` | `FAISS HNSW-SQ8` | `HNSW16,SQ8,efc=200,ef=128` | `0.9648` | `249.5` | `234.71` | `14.7` / `15.65` |
| `≥ 0.950` | `ScaNN AH+reorder` | `leaves=2048,lts=48,reorder=100` | `0.9518` | `114.9` | `94.86` | `14.9` / `18.11` |
| `≥ 0.950` | `hnswlib (f32)` | `M=16,efc=200,ef=64` | `0.9556` | `139.7` | `133.96` | `10.8` / `11.30` |

**L3 → DRAM observation:** At 1M, DRAM latency dominates and smooths out `tessel_m4`'s leaf-size variance—median `p95/p50` tail ratio tightens from **`1.504×`** at 200k to **`1.278×`** at 1M (`R@10 ≥ 0.85`). Compared to `FAISS HNSW-SQ8`, `tessel_m4 (u8)` ties through `0.90`, trails by `11–14%` at `0.935–0.95`, uses **43% less memory** (`154.1 MB` vs. `272.3 MB`), and builds **5.8× faster** (`62.8s` vs. `367.4s`).

---

## 4. SIFT-200k Shootout (L3 Cache Crossover, AVX-512 — `5f02006`)

| Property | Value |
|---|---|
| GitHub Actions Run | `51511114203` (branch `bench/200k-rivals`, commit `5f02006`) |
| CPU / SIMD | `AMD EPYC 9V74 80-Core Processor` (2 vCPUs), **AVX-512F / BW / VNNI** |
| L3 Cache | `32 MiB` (`≈ 33.6 MB`) — `tessel_m4 (u8)` and `FAISS IVF-SQ8` fit; others spill |
| Toolchain & Versions | `rustc 1.100.1`, `Python 3.12.16`, `numpy 2.5.5`, `faiss-cpu 1.16.1`, `hnswlib 0.8.0`, `usearch 2.26.6`, `scann 1.4.2` |
| Brute Force `f32` (`102.40 MB`) | `p50 = 3,080.6 µs`, `p95 = 3,285.2 µs` |
| End-to-End Wall Time | `340.0 s` |

![SIFT-200k Single-Threaded Shootout](assets/sift_200k_rivals.png)

### Build Speed, Serialized Size, L3 Fit & Peak Recall@10

| Engine | Best-Recall Config | Peak R@10 | p50 (µs) | Batch (µs/q) | Size (MB) | 32 MiB L3 Fit | Build (s) |
|---|---|---:|---:|---:|---:|:---:|---:|
| `tessel_m4 (u8)` | `32x48,rep=0.15,k1=4,h=2,w=96` | `0.9736` | `98.6` | — | `31.23` (`27.27` at `rep=0`) | **Yes** | `5.1` |
| `tessel_m4 (f32)` | `32x48,rep=0.15,k1=4,h=2,w=96` | `0.9966` | `244.8` | — | `119.54` | No | `5.1` |
| `FAISS IVF-SQ8` | `IVF1024,SQ8,nprobe=128` | `0.9722` | `237.0` | `225.62` | `27.73` | **Yes** | `6.8` |
| `FAISS HNSW-SQ8` | `HNSW16,SQ8,efc=200,ef=256` | `0.9736` | `295.1` | `274.70` | `54.46` | No | `38.3` |
| `ScaNN AH+reorder` | `leaves=1024,lts=128,reorder=100` | `0.9978` | `95.3` | `77.55` | `117.08` | No | `14.4` |
| `hnswlib (f32)` | `M=16,efc=200,ef=256` | `0.9986` | `346.0` | `341.16` | `132.11` | No | `45.7` |
| `USearch (f32)` | `M=16,efa=200,efs=256` | `0.9986` | `638.4` | `593.66` | `132.11` | No | `69.9` |

### Log-Miss Interpolated Matched-Recall Table (`tessel` single-q vs. rivals batched)

| Gate R@10 | `tessel_m4 (u8)` | `tessel_m4 (f32)` | `FAISS IVF-SQ8` | `FAISS HNSW-SQ8` | `ScaNN AH+reorder` | `hnswlib (f32)` | `USearch (f32)` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.850`** | `21.1 µs` (`1516.9`) | `39.4 µs` (`212.2`) | `39.1 µs` (`921.2`) | `27.4 µs` (`669.0`) | N/A (min > `0.85`) | `36.1 µs` (`209.9`) | `68.3 µs` (`110.8`) |
| **`0.900`** | `27.0 µs` (`1187.6`) | `56.7 µs` (`147.6`) | `47.5 µs` (`759.1`) | `36.7 µs` (`499.8`) | `29.4 µs` (`290.9`) | `46.3 µs` (`163.5`) | `96.1 µs` (`78.8`) |
| **`0.935`** | `39.5 µs` (`811.5`) | `71.3 µs` (`117.3`) | `65.8 µs` (`548.1`) | `51.1 µs` (`359.5`) | `34.0 µs` (`251.5`) | `59.2 µs` (`127.8`) | `120.7 µs` (`62.7`) |
| **`0.950`** | `49.7 µs` (`644.0`) | `86.8 µs` (`96.4`) | `89.7 µs` (`401.8`) | `65.2 µs` (`281.4`) | `37.1 µs` (`230.3`) | `70.8 µs` (`106.9`) | `139.1 µs` (`54.4`) |
| **`0.970`** | `76.6 µs` (`417.9`) | `110.6 µs` (`75.6`) | `170.8 µs` (`211.1`) | `145.6 µs` (`126.1`) | `42.8 µs` (`199.5`) | `89.6 µs` (`84.4`) | `172.5 µs` (`43.9`) |

*(Values in parentheses are interpolated `QPS / MB`.)*

Because `tessel_m4 (u8)` fits inside the `32 MiB` L3 cache (`31.23 MB`), it is **1.3×–1.9× faster** than `FAISS HNSW-SQ8` across `0.85–0.97` recall, **1.7×–2.2× faster** than `FAISS IVF-SQ8`, and even edges out `ScaNN AH+reorder` through `0.90` recall (`27.0 µs` vs. `29.4 µs`). Once `tessel_m4 (u8)` and rivals both exceed L3 (as in the 1M run above), HNSW catches up around `0.935–0.95`.

---

## 5. SIFT-50k Independent Batched Sweep (`AMD EPYC 9V45`, `tessel-rs 0.1.3` — 30 Dec 2026)

| Property | Value |
|---|---|
| Dataset & Ground Truth | First `50,000` base vectors + `500` queries from SIFT1M (`128D`), L2-normalized, exact recomputed inner-product top-10 GT |
| CPU & Execution | `AMD EPYC 9V45`, single CPU thread (affinity pinned), warmed up, execution order shuffled across passes |
| Software Versions | `tessel-rs 0.1.3`, `faiss-cpu 1.16.1`, `Python 3.12`, `NumPy 2.3.5` |
| Timing Convention | **All engines timed identically on batches of 500 queries** (`median of 5 batch times ÷ 500`, `µs / query`) |
| Sweep Size | `352` raw rows (`312` Tessel configurations, `20` per FAISS HNSW variant) |

### Log-Miss Interpolated Matched-Recall Table (`µs / query`, batch average)

| Engine / Precision | `85%` | `90%` | `93.5%` | `95%` |
|---|---:|---:|---:|---:|
| `tessel_m4 (u8)` | `9.225` | **`11.812`** | `15.230` | `17.418` |
| `FAISS HNSW16 Flat (f32)` | `13.964` | `16.243` | `21.830` | `25.388` |
| `FAISS HNSW16 SQ8` | `9.173` | `11.523` | `15.314` | `17.192` |

- **Takeaway:** At `90%` `Recall@10`, `tessel_m4 (u8)` (`11.81 µs/q`; fastest observed row `≥ 90%` achieved `90.46%` at `12.356 µs/q`) used ~27% less time per query than full-precision `FAISS HNSW16 Flat (f32)` (`16.24 µs/q`), and tracked closely with `FAISS HNSW16 SQ8` (`11.52 µs/q`, `15.31 µs/q` at `93.5%`, `17.19 µs/q` at `95%`)—a gap small relative to pass-to-pass variation.
- **Methodology caveats:** Treat this 50k sweep as exploratory—the same `500`-query set was used to select and report the best settings across `312` Tessel vs. `20` FAISS configs, and neither build times nor single-query `p50`/`p95` tail latencies were recorded. Because this sweep uses batch-average timing on `EPYC 9V45`, do not compare raw `µs` against the single-query `200k` or `1M` sections above.

---

## 6. Internal Ablations & Engineering Notes (`ed9b1cb`)

Run `51494813670` on **`Intel(R) Xeon(R) 6973P-C`** (2 vCPUs, **AVX-512F / BW / VNNI**, **`480 MiB` L3**), `rustc 1.100.1`, `hnswlib 0.8.0`, brute force `f32` `p50 = 3,796.3 µs`, end-to-end wall time `228.0 s`.

- **SIMD Kernel Microbench (`20,000 × 128D`):**
  - `dot_f32_scalar`: `35.26 ns/vec`
  - `dot_f32_simd (avx512f_4acc)`: `18.14 ns/vec` (`1.94×` over scalar)
  - `dot_u8_f32_cast` (naive): `61.53 ns/vec`
  - `dot_u8_i16 (avx512bw_i16_madd)`: **`4.49 ns/vec`** (**`4.04×`** faster than SIMD `f32`)
- **OLS Latency Fit (`32x32, rep=0.15, k1=4, h=1`):**
  - `f32`: `16.4 µs + 14.10 ns/vec`
  - `u8`: `6.0 µs + 5.04 ns/vec` (`2.80×` leaf-scan speedup inside L3)
- **M4 (2-level pyramid) vs. Flat M2 Clustering Speed (`cluster_s`):**
  - `32x32` (1,024 leaves): `3.16s` vs. M2 `C=1024`: `26.43s` (**`8.4×`** faster)
  - `32x48` (1,536 leaves): `4.25s`
  - `32x64` (2,048 leaves): `5.57s` vs. M2 `C=2048`: `54.04s` (**`9.7×`** faster)
- **M4 vs. M2 Query Latency (`u8`, same `Intel Xeon`):**
  - `R@10 ≥ 0.900`: M4 `32x48,rep=0.00,k1=2,h=2,w=24` (`27.8 µs`) vs. M2 `C=1024,w=24` (`44.9 µs`) → **`1.61×`** faster
  - `R@10 ≥ 0.935`: M4 `32x48,rep=0.15,k1=4,h=1,w=32` (`41.0 µs`) vs. M2 `C=1024,w=32` (`55.5 µs`) → **`1.36×`** faster
  - `R@10 ≥ 0.950`: M4 `32x64,rep=0.15,k1=4,h=2,w=48` (`48.4 µs`) vs. M2 `C=1024,w=48` (`78.8 µs`) → **`1.63×`** faster
- **Replication (`rep=0.00` vs. `rep=0.15` on `32x64, u8`):**
  - `R@10 ≥ 0.900`: `rep=0.00` `30.3 µs` (`27.55 MB`, `1,196.5 QPS/MB`) vs. `rep=0.15` `32.8 µs` (`31.51 MB`, `968.5 QPS/MB`)
  - `R@10 ≥ 0.935`: `rep=0.00` `42.8 µs` (`847.9 QPS/MB`) vs. `rep=0.15` `48.4 µs` (`656.3 QPS/MB`)
  - `R@10 ≥ 0.950`: `rep=0.00` `55.4 µs` (`654.8 QPS/MB`) vs. `rep=0.15` `48.4 µs` (`655.2 QPS/MB`)
- **Tail Ratio (`p95/p50`):** Median `p95/p50` for `tessel_m4 (u8)` at `200k` is `1.667×` (`Xeon`, inside L3) and `1.504×` (`EPYC 9V74`, inside L3), dropping to `1.278×` on `1M` (`EPYC 7763`, pure DRAM).

---

## 7. Honest Limitations, Caveats & Excluded Baselines

### Limitations of `tessel_m4`
1. **Per-dim `u8` (SQ8) recall ceiling:** Without an `f32` rerank pass, `tessel_m4 (u8)` tops out around `0.9678` on SIFT-1M and `0.9736` on SIFT-200k. For `0.98–0.995+` recall, use `f32`-backed `ScaNN` or `hnswlib` (or `tessel_m4 (f32)` if build speed matters).
2. **Static / offline index:** `.tssl` is immutable once serialized. There is no online insert/update/delete or WAL.
3. **Single-threaded benchmarks only:** Multi-threaded QPS scaling and concurrent query contention were not benchmarked here.
4. **One dataset family (`128D` SIFT):** Results reflect dense, low-dimensional `128D` L2-normalized image descriptors (`SIFT`). Higher-dimensional text embeddings (`768D–1536D`) or skewed cluster distributions can shift optimal grid sizes, `rep_budget`, and quantization loss.
5. **Higher `p95/p50` tail inside L3:** Because leaf bucket sizes vary, `tessel_m4 (u8)` shows `1.50×–1.67×` `p95/p50` inside L3 (vs. `~1.13×–1.21×` for `FAISS` / `ScaNN`), tightening to `1.28×` at 1M DRAM.
6. **Build-sample asymmetry:** On SIFT-1M, `tessel_m4 (u8)` (`62.8s`) clustered **all 1,000,000** vectors directly, whereas `FAISS IVF-SQ8` (`50.0s`) and `ScaNN AH+reorder` (`49.3s`) trained on `~250k` subsamples.

### Excluded Rival Configurations (Honest Notes)
The following configurations ran in the `200k` shootout CSV (`benchmarks/data/runs_200k_rivals.csv`) but are **excluded from headline charts** because of configuration/API mismatches rather than fundamental engine limits:
- **`faiss_ivf_pqfs` (`PQ32x4fs` max `R@10 = 0.1906`, `PQ64x4fs` max `0.3198`) and `faiss_ivf_pqfs_rflat` (max `0.3878`):** Our 4-bit FastScan PQ inner-product residual setup degraded recall as `nprobe` increased, indicating a benchmark configuration bug.
- **`usearch i8` (max `R@10 = 0.7408`):** `USearch`'s `i8` quantization assumes symmetric `[-1, 1]` scaling, which mismatches non-negative L2-normalized SIFT vectors. `USearch (f32)` worked cleanly (`0.9986`) and *is* plotted.
- **`scann_ah` without reorder (max `R@10 = 0.6582`):** Pure 4-bit asymmetric hashing without the `f32` `reorder(100)` stage hits a low quantization ceiling. `ScaNN AH+reorder` worked cleanly (`0.9978`) and *is* plotted.

---

## 8. Reproducibility

Regenerate both figures and every table in this document offline from the stored CSVs:

```bash
python3 -m pip install pandas matplotlib numpy
python3 benchmarks/plot_benchmarks.py
```

Raw CSV data is stored directly in:
- [`benchmarks/data/runs_1m_rivals.csv`](../benchmarks/data/runs_1m_rivals.csv)
- [`benchmarks/data/runs_200k_rivals.csv`](../benchmarks/data/runs_200k_rivals.csv)
- [`benchmarks/data/runs_200k_compare.csv`](../benchmarks/data/runs_200k_compare.csv)
