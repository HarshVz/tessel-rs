# tessel-rs (Python)

A fast, compact vector search index written in Rust with native Python/NumPy bindings (`pip install tessel-rs` → `import tessel`).

- **Compact memory footprint:** Built-in `u8` quantization shrinks indexes by ~4× with strong recall (`0.85–0.96+`), or use `f32` for up to `0.99+` recall.
- **Fast builds & zero server setup:** Pure in-process library with optional memory-mapped (`mmap=True`) loading.
- **Automatic hardware acceleration:** Uses runtime-detected CPU SIMD automatically with no special install flags.
- **Portable `.tssl` format:** Indexes built in Python can be loaded and queried identically in Rust (`tessel-rs`) and JavaScript/WebAssembly (`npm install tessel-rs`).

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

# Build in memory (or write directly to disk with tessel.build(...))
index = tessel.Index.build(
    vectors,
    parents=16,
    children=16,
    seam_m=12,
    rep_budget=0.15,
    quantize="u8",  # "u8" (compact) or "f32" (highest recall)
)

# Save/load a single .tssl file (supports mmap=True) or serialize with to_bytes()/from_bytes()
index.save("index.tssl")
loaded = tessel.Index.load("index.tssl", mmap=True)

ids, scores = loaded.search(query, k=10, w=16, k1=4, hops=1)
```

- **Full benchmarks (SIFT-1M & SIFT-200k vs. FAISS, ScaNN, hnswlib, USearch):** https://github.com/HarshVz/tessel-rs/blob/main/docs/BENCHMARKS.md
- **Binary format & source:** https://github.com/HarshVz/tessel-rs
