# `tessel-rs`

Compact, fast Rust implementation of the **tessel M4** approximate nearest-neighbor (ANN) vector search engine:

- **2-level spherical pyramid (`parents × children`)** with spherical k-means partitioning
- **Cross-parent seam graph (`seam_m`, `hops`)** for recovering boundary neighbors across coarse cones
- **Budgeted border replication (`rep_budget`)** and **greedy nearest-neighbor leaf packing** for coalesced sequential scans
- **Runtime-dispatched SIMD kernels** (`AVX-512F`/`AVX2+FMA` for `f32`, `AVX-512BW`/`AVX2` for `u8 × i16 → i32`, plus zero-unsafe scalar fallbacks for ARM64 & WebAssembly)
- **Versioned `.tssl` v1 binary format** (`to_bytes()` / `from_bytes()`) shared identically across Rust, Python, and JS/WASM
- **Zero default dependencies** (`mmap` is optional via `--features mmap`), compiling cleanly to `wasm32-unknown-unknown`

## Quick Start

```rust
use tessel_rs::{BuildConfig, DType, Index, SearchConfig};

let n_docs = 256;
let dims = 32;
let vectors: Vec<f32> = (0..n_docs * dims)
    .map(|i| ((i as f32) * 0.13).sin())
    .collect();

let cfg = BuildConfig {
    parents: 4,
    children: 4,
    seam_m: 6,
    rep_budget: 0.15,
    dtype: DType::U8,
    iters: 10,
    seed: 42,
    ..Default::default()
};

let (index, stats) = Index::build(&vectors, n_docs, dims, None, &cfg)?;
let bytes = index.to_bytes();
let reloaded = Index::from_bytes(&bytes)?;

let hits = reloaded.search(&vectors[..dims], &SearchConfig { k: 5, w: 8, k1: 4, hops: 1 });
assert_eq!(hits[0].id, 0);
assert_eq!(stats.n_docs, n_docs);
# Ok::<(), tessel_rs::TesselError>(())
```

## Feature Flags

| Feature | Default | Description |
|---|---|---|
| `mmap` | off | Enables `Index::load(path, true)` memory-mapped reads via `memmap2`. |

## Benchmarks & Format

- **Benchmarks (SIFT-1M, SIFT-200k, SIMD microbenchmarks, ablations):** https://github.com/HarshVz/tessel-rs/blob/main/docs/BENCHMARKS.md
- **`.tssl` v1 Binary Format Spec:** https://github.com/HarshVz/tessel-rs/blob/main/docs/FORMAT.md
