# tessel (`tessel-rs`)

Fast, compact **M4 vector search index** in Rust with native **Python** (`pip install tessel-rs` → `import tessel`), **JS/WASM** (`npm install tessel-rs`), and **Rust** (`cargo add tessel-rs`) bindings sharing a single portable `.tssl` v1 binary format.

- **Compact & memory-efficient:** **#1 `QPS/MB`** through `R@10 = 0.95` on single-threaded SIFT-1M (`154.1 MB` at `rep=0.15`, `134.3 MB` at `rep=0.00` vs. `272.3 MB` for `FAISS HNSW-SQ8`).
- **Fast offline builds:** Clusters all 1M `128D` vectors single-threaded in **`62.8s`** (`5.8×` faster than HNSW graphs).
- **Portable runtime SIMD:** Explicit `AVX-512F`/`AVX2+FMA` (`f32`) and `AVX-512BW`/`AVX2` (`u8 × i16 → i32`) kernels dispatched at runtime via `is_x86_feature_detected!` (no `-C target-cpu=native`), plus zero-unsafe scalar fallbacks for ARM64 & WebAssembly (`126 KB` optimized `.wasm`).
- **Build once, search anywhere:** A `.tssl` v1 file built in Python or Rust loads identically in Node.js and browsers via `tessel-rs`.

![SIFT-1M Single-Threaded Shootout](docs/assets/sift_1m_rivals.png)

> Full methodology, hardware specs, SIFT-200k L3 crossover results, ablations, and honest limitations live in [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md).

---

## How `tessel` (M4) Works

Every index is serialized into one flat, 4-byte-aligned `.tssl` v1 buffer (see [**`docs/FORMAT.md`**](docs/FORMAT.md)) and queried with a reusable `SearchScratch` buffer (zero per-query heap allocations on the hot path):

1. **2-Level Spherical Pyramid (`parents × children`):** Vectors (optionally Matryoshka-truncated to `dims`) are L2-normalized and clustered into `parents` coarse L1 cones, each subdivided into `children` fine L0 leaves via spherical k-means.
2. **Cross-Parent Seam Graph (`seam_m`, `hops`):** Each L0 leaf links to its `seam_m` nearest leaves across *all* parents. Sideways `hops` expand across these seam links using a zero-allocation `u64` bitset to recover neighbors crossing coarse boundaries.
3. **Budgeted Border Replication & Greedy Walk Packing (`rep_budget`, `use_greedy_walk`):** Boundary vectors closest to a second leaf are optionally replicated up to `rep_budget` (e.g. `0.00` or `0.15`), and leaves are ordered along a greedy nearest-neighbor walk so co-visited slices lie physically adjacent.
4. **Coalesced SIMD Scan (`w`, `f32` / `u8`):** Top `w` routed leaves are sorted and merged into contiguous memory spans before scanning with runtime-dispatched AVX-512 / AVX2 / scalar kernels and inline top-`k` deduplication.

---

## Quick Start

### Python (`pip install tessel-rs`)

```python
import numpy as np
import tessel

vectors = np.random.randn(5_000, 128).astype(np.float32)
query = np.random.randn(128).astype(np.float32)

# Build in memory (or use tessel.build(vectors, "index.tssl", ...))
index = tessel.Index.build(
    vectors,
    parents=16,
    children=16,
    seam_m=12,
    rep_budget=0.15,
    quantize="u8",  # "f32" or "u8"
)

# Save/load (.tssl v1) with optional mmap, or serialize to bytes
index.save("index.tssl")
loaded = tessel.Index.load("index.tssl", mmap=True)

ids, scores = loaded.search(query, k=10, w=16, k1=4, hops=1)
```

See [`examples/quickstart.py`](examples/quickstart.py) for a full runnable example.

### JavaScript / TypeScript (`npm install tessel-rs`, WASM)

```js
import { TesselIndex } from "tessel-rs";

// Build in WASM, or load a .tssl file built in Python/Rust via TesselIndex.fromBytes(uint8Array)
const index = TesselIndex.build(vectorsF32, nDocs, dims, {
  parents: 16,
  children: 16,
  seamM: 12,
  repBudget: 0.15,
  quantize: "u8",
});

const bytes = index.toBytes();
const hits = index.search(queryF32, 10, 16, 4, 1); // [{ id, score }, ...]
index.free();
```

See [`examples/quickstart.mjs`](examples/quickstart.mjs) for a full Node.js example (in browsers, import default `init()` from `tessel-rs` first).

### Rust (`cargo add tessel-rs`)

```rust
use tessel_rs::{BuildConfig, DType, Index, SearchConfig};

let cfg = BuildConfig {
    parents: 16,
    children: 16,
    seam_m: 12,
    rep_budget: 0.15,
    dtype: DType::U8,
    ..Default::default()
};
let (index, stats) = Index::build(&vectors, n_docs, dims, None, &cfg)?;
let hits = index.search(&query, &SearchConfig { k: 10, w: 16, k1: 4, hops: 1 });
```

See [`crates/tessel-rs/examples/quickstart.rs`](crates/tessel-rs/examples/quickstart.rs).

---

## Headline Benchmark Summary

All benchmarks are strictly single-threaded (`taskset -c 0`, 1 thread across all libraries) on real L2-normalized `128D` SIFT vectors with exact recomputed inner-product ground truth (`Q = 500` disjoint queries). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full tables and caveats.

| Dataset & Runner | Gate `R@10` | `tessel_m4 (u8)` | `FAISS IVF-SQ8` | `FAISS HNSW-SQ8` | `ScaNN AH+reorder` | `hnswlib (f32)` |
|---|---:|---:|---:|---:|---:|---:|
| **SIFT-1M** (`EPYC 7763`, AVX2, pure DRAM) | **`0.900`** | `89.4 µs` (**`72.6`** QPS/MB) | `173.3 µs` (`41.8`) | `89.6 µs` (`41.0`) | `68.5 µs` (`25.1`) | `90.2 µs` (`16.8`) |
| **SIFT-1M** (`EPYC 7763`, AVX2, pure DRAM) | **`0.950`** | `189.0 µs` (**`34.3`** QPS/MB) | `323.4 µs` (`22.4`) | `165.3 µs` (`22.2`) | `93.4 µs` (`18.4`) | `127.4 µs` (`11.9`) |
| **SIFT-200k** (`EPYC 9V74`, AVX-512, `32 MiB` L3) | **`0.900`** | `27.0 µs` (**`1,187.6`** QPS/MB) | `47.5 µs` (`759.1`) | `36.7 µs` (`499.8`) | `29.4 µs` (`290.9`) | `46.3 µs` (`163.5`) |
| **SIFT-200k** (`EPYC 9V74`, AVX-512, `32 MiB` L3) | **`0.950`** | `49.7 µs` (**`644.0`** QPS/MB) | `89.7 µs` (`401.8`) | `65.2 µs` (`281.4`) | `37.1 µs` (`230.3`) | `70.8 µs` (`106.9`) |

**Key trade-offs & limitations:**
- `u8` (SQ8) without `f32` reranking caps peak recall near `0.968` (1M) / `0.974` (200k). Above `~0.95` recall or for `0.98–0.995+` peak recall, `f32`-backed `ScaNN` / `hnswlib` (or `tessel` `f32`) are a better fit at `3.8×–4.3×` the memory footprint.
- `.tssl` indexes are static/immutable once built (no online insert/delete).

---

## Repository Layout

```text
.
├── Cargo.toml                      # Workspace root (tessel-rs, tessel-python, tessel-js)
├── crates/tessel-rs/               # Zero-dep Rust M4 engine (optional `mmap` feature)
├── bindings/
│   ├── python/                     # PyO3 + rust-numpy + maturin (`tessel-rs` -> `import tessel`)
│   └── js/                         # wasm-bindgen Node & Web package (`tessel-rs`)
├── examples/                       # quickstart.py & quickstart.mjs
├── benchmarks/                     # Raw SIFT-200k / SIFT-1M CSVs & plotting script
├── docs/                           # FORMAT.md, BENCHMARKS.md, and benchmark charts
├── .github/workflows/              # ci.yml & release.yml (PyPI, npm, crates.io)
├── Dockerfile.dev                  # All-in-one Rust + Python + WASM/Node dev container
└── docker-compose.dev.yml
```

---

## Local Development (Docker)

No local Rust, MSVC, or WASM toolchain required—use the included dev container:

```bash
docker compose -f docker-compose.dev.yml build
docker compose -f docker-compose.dev.yml run --rm dev bash
```

Inside the container:

```bash
# Rust core tests, clippy, doctests & quickstart
cargo test -p tessel-rs --all-features
cargo clippy -p tessel-rs --all-targets --all-features -- -D warnings
cargo run -p tessel-rs --example quickstart --release

# Python extension build, pytest & quickstart
maturin develop --manifest-path bindings/python/Cargo.toml --release
pytest -v bindings/python/tests
python examples/quickstart.py

# JS/WASM (Node + Web) build, tests & quickstart
(cd bindings/js && npm run build && npm test)
node examples/quickstart.mjs
```

---

## Prior Art & Credits

`tessel` is a clean systems implementation building on established ideas from the ANN literature:
- **FAISS (`IVF`, `SQ8`):** Inverted-file partitioning and 8-bit scalar quantization (Johnson, Douze, Jégou — Meta AI).
- **HNSW:** Small-world graph navigation across neighborhood links (Malkov & Yashunin).
- **Microsoft SPANN:** Hierarchical centroid routing with boundary replication for balanced inverted lists (Chen et al.).
- **Google ScaNN:** Anisotropic partitioning and SIMD-friendly quantized scanning (Guo et al.).

## License

[MIT](LICENSE)
