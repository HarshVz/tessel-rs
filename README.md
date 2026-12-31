![tessel_m4 — Vector search on a single CPU thread.](docs/assets/cover.webp)

# tessel (`tessel-rs`)

[![CI](https://github.com/HarshVz/tessel-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshVz/tessel-rs/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/tessel-rs.svg)](https://pypi.org/project/tessel-rs/)
[![npm](https://img.shields.io/npm/v/tessel-rs.svg)](https://www.npmjs.com/package/tessel-rs)
[![crates.io](https://img.shields.io/crates/v/tessel-rs.svg)](https://crates.io/crates/tessel-rs)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](docs/papers/tessel-m4-paper.pdf)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A fast, compact vector search index written in Rust—with native **Python**, **JavaScript/WASM**, and **Rust** packages that share a single portable `.tssl` file format.

- **Tiny footprint:** Built-in `u8` quantization shrinks indexes by ~4× (`154 MB` for 1M 128D vectors vs. `272 MB` for FAISS HNSW-SQ8 and `661 MB` for hnswlib), leading all tested engines in throughput per MB through `0.95` recall.
- **Fast offline builds:** Indexes 1M vectors on a single CPU thread in **`62.8s`** (`5.8×` faster than HNSW graphs).
- **Zero-config hardware acceleration:** Automatically selects the fastest SIMD path supported by your CPU at runtime, with a `126 KB` WebAssembly build for browsers and Node.js.
- **Build once, search anywhere:** Build a `.tssl` index in Python or Rust, then ship and query the exact same file in Python, Rust, Node.js, or the browser.

![SIFT-1M Single-Threaded Shootout](docs/assets/sift_1m_rivals.png)

> Read the [**Tessel M4 Technical Paper (PDF)**](docs/papers/tessel-m4-paper.pdf) or the [**Full M1–M4 Study (PDF)**](docs/papers/tessel-technical-paper.pdf), and explore full SIFT-1M, SIFT-200k, SIFT-50k results, methodology, and honest trade-offs in [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md).

---

## Quick Start

### Python

```bash
pip install tessel-rs
```

```python
import numpy as np
import tessel

vectors = np.random.randn(5_000, 128).astype(np.float32)
query = np.random.randn(128).astype(np.float32)

# Build in memory (or write directly to disk with tessel.build(...))
index = tessel.Index.build(
    vectors,
    parents=16,
    children=16,
    seam_m=12,
    rep_budget=0.15,
    quantize="u8",  # "u8" (compact) or "f32" (highest recall)
)

# Save/load a single .tssl file (supports memory-mapped reads)
index.save("index.tssl")
loaded = tessel.Index.load("index.tssl", mmap=True)

ids, scores = loaded.search(query, k=10, w=16, k1=4, hops=1)
```

See [`examples/quickstart.py`](examples/quickstart.py) for a complete runnable script (including batch search and recall check).

### JavaScript / TypeScript (WASM)

```bash
npm install tessel-rs
```

```js
import { TesselIndex } from "tessel-rs";

// Build directly in JS/WASM, or load a .tssl file from Python/Rust with TesselIndex.fromBytes(bytes)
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

See [`examples/quickstart.mjs`](examples/quickstart.mjs) for a full Node.js example. In browsers, call the default `await init()` export before creating `TesselIndex`.

### Rust

```bash
cargo add tessel-rs
```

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
let (index, _stats) = Index::build(&vectors, n_docs, dims, None, &cfg)?;
let hits = index.search(&query, &SearchConfig { k: 10, w: 16, k1: 4, hops: 1 });
```

See [`crates/tessel-rs/examples/quickstart.rs`](crates/tessel-rs/examples/quickstart.rs).

---

## How It Works (High Level)

Every index is stored in one flat `.tssl` file ([spec](docs/FORMAT.md)):

1. **Two-level clustering (`parents × children`):** Vectors are L2-normalized and grouped into coarse parent clusters, each split into fine leaf buckets.
2. **Cross-boundary seam links (`seam_m`, `hops`):** Each leaf links to its nearest neighboring leaves across *all* parents, letting search hop sideways across cluster boundaries to recover missed neighbors.
3. **Optional border replication & contiguous packing (`rep_budget`):** Ambiguous boundary vectors can be replicated into their second-best leaf up to a fixed size budget, and neighboring leaves are laid out adjacent in memory for fast sequential scans.
4. **Compact scoring (`f32` / `u8`):** Candidate leaf ranges are merged and scanned with runtime-dispatched CPU SIMD (or scalar WASM), returning deduplicated top-`k` cosine similarity hits.

---

## Benchmarks & Trade-Offs

### SIFT-1M (`1M × 128D`, pure DRAM, single-threaded)

| Target `R@10` | `tessel (u8)` | `FAISS IVF-SQ8` | `FAISS HNSW-SQ8` | `ScaNN AH+reorder` | `hnswlib (f32)` |
|---:|---:|---:|---:|---:|---:|
| **`0.900`** | `89.4 µs` (**`72.6`** QPS/MB) | `173.3 µs` (`41.8`) | `89.6 µs` (`41.0`) | `68.5 µs` (`25.1`) | `90.2 µs` (`16.8`) |
| **`0.950`** | `189.0 µs` (**`34.3`** QPS/MB) | `323.4 µs` (`22.4`) | `165.3 µs` (`22.2`) | `93.4 µs` (`18.4`) | `127.4 µs` (`11.9`) |
| **Serialized Size** | **`154.1 MB`** (`134.3` at `rep=0`) | `138.1 MB` | `272.3 MB` | `582.2 MB` | `660.5 MB` |
| **1M Build Time** | **`62.8 s`** (full 1M) | `50.0 s` (262k sample) | `367.4 s` | `49.3 s` (250k sample) | `362.3 s` |

### SIFT-50k (`50k × 128D`, `AMD EPYC 9V45`, single-threaded batch µs/q)

Independent sweep using `tessel-rs 0.1.3` vs. `faiss-cpu 1.16.1` (median of 5 shuffled 500-query batch passes ÷ 500):

| Target `R@10` | `tessel (u8)` | `FAISS HNSW16 Flat (f32)` | `FAISS HNSW16 SQ8` |
|---:|---:|---:|---:|
| **`0.900`** | **`11.8 µs`** | `16.2 µs` | `11.5 µs` |
| **`0.950`** | **`17.4 µs`** | `25.4 µs` | `17.2 µs` |

At 90% Recall@10, `tessel (u8)` takes ~27% less time per query than full-precision `FAISS HNSW16 Flat` and stays within ~0.3 µs of `FAISS HNSW16 SQ8`. *(Exploratory sweep on a different CPU and batch timing convention—never compare raw `µs` across tables. See [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md) for full 50k/200k/1M tables, methodology, and caveats.)*

**When to choose something else:**
- Need `> 0.97` peak recall with lowest latency? Use `f32`-backed `ScaNN`, `hnswlib`, or `tessel (f32)` (quantized `u8` caps around `0.968` on SIFT-1M).
- Need real-time online inserts/deletes? `.tssl` indexes are static/immutable once built.

---

## Papers & Reproducibility Proofs

Every benchmark number, table, and chart is backed by compiled technical reports, raw CSVs, benchmark runners, and SHA-256 checksums:

| Artifact | Path | Description |
|---|---|---|
| **M4 Technical Report** | [`docs/papers/tessel-m4-paper.pdf`](docs/papers/tessel-m4-paper.pdf) | Standalone 8-page paper on `tessel_m4` design, SIMD kernels, SIFT-200k/1M shootouts, and replication ablations. |
| **Full M1–M4 Evolution Report** | [`docs/papers/tessel-technical-paper.pdf`](docs/papers/tessel-technical-paper.pdf) | 9-page study tracing M1 → M4 (including early Python/NumPy negative results and full Rust evaluations). |
| **Raw Benchmark CSVs & Runners** | [`benchmarks/`](benchmarks/README.md) | Raw CSVs (`runs_1m_rivals.csv`, `runs_200k_rivals.csv`, `runs_200k_compare.csv`, `phase1_runs.csv`) and benchmark harness scripts. |
| **Integrity Checksums** | [`docs/papers/MANIFEST_SHA256.txt`](docs/papers/MANIFEST_SHA256.txt) | SHA-256 manifest verifying all PDFs, figures, CSVs, and benchmark scripts (`sha256sum -c docs/papers/MANIFEST_SHA256.txt`). |

---

## Repository Layout

```text
.
├── Cargo.toml                      # Workspace root (tessel-rs, tessel-python, tessel-js)
├── crates/tessel-rs/               # Core Rust engine (zero default deps, optional `mmap`)
├── bindings/
│   ├── python/                     # Python/NumPy package (`pip install tessel-rs` -> `import tessel`)
│   └── js/                         # Node & Web WASM package (`npm install tessel-rs`)
├── examples/                       # quickstart.py & quickstart.mjs
├── benchmarks/                     # Raw CSVs, benchmark harnesses (`scripts/`), and chart plotter
├── docs/                           # FORMAT.md, BENCHMARKS.md, assets/, and papers/ (PDFs + proofs)
├── .github/workflows/              # ci.yml & release.yml
└── Dockerfile.dev                  # All-in-one Rust + Python + WASM/Node dev container
```

---

## Local Development (Docker)

```bash
docker compose -f docker-compose.dev.yml build
docker compose -f docker-compose.dev.yml run --rm dev bash
```

Inside the container:

```bash
# Rust tests & quickstart
cargo test -p tessel-rs --all-features
cargo run -p tessel-rs --example quickstart --release

# Python build, pytest & quickstart
maturin develop --manifest-path bindings/python/Cargo.toml --release
pytest -v bindings/python/tests
python examples/quickstart.py

# JS/WASM build, tests & quickstart
(cd bindings/js && npm run build && npm test)
node examples/quickstart.mjs
```

---

## Prior Art & License

`tessel` builds on established ideas from the ANN literature—FAISS (`IVF`, `SQ8`), HNSW, Microsoft SPANN, and Google ScaNN—implemented cleanly in Rust.

Licensed under [MIT](LICENSE).
