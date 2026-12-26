# tessel-rs (Python)

Fast, compact **M4 vector search index** written in Rust with native Python/NumPy bindings (`pip install tessel-rs` → `import tessel`).

- **2-level spherical pyramid (`parents × children`)** + **cross-parent seam graph (`seam_m`, `hops`)**
- **Budgeted border replication** & **greedy neighbor-walk leaf packing** for coalesced sequential scans
- **Runtime-dispatched SIMD kernels** (`AVX-512F`/`AVX2+FMA` for `f32`, `AVX-512BW`/`AVX2` for `u8 × i16 → i32`, plus scalar fallback)
- **Portable `.tssl` v1 format** — indexes built in Python load identically in Rust (`tessel-rs`) and JS/WASM (`npm install tessel-rs`)

## Install

```bash
pip install tessel-rs
```

## Quick Start

```python
import numpy as np
import tessel

vectors = np.random.randn(5_000, 128).astype(np.float32)
query = np.random.randn(128).astype(np.float32)

# Build an in-memory index (or write directly to disk with tessel.build(...))
index = tessel.Index.build(
    vectors,
    parents=16,
    children=16,
    seam_m=12,
    rep_budget=0.15,
    quantize="u8",  # "f32" or "u8"
)

index.save("index.tssl")
loaded = tessel.Index.load("index.tssl", mmap=True)

ids, scores = loaded.search(query, k=10, w=16, k1=4, hops=1)
```

Full benchmarks, `.tssl` binary format spec, and source: https://github.com/HarshVz/tessel-rs
