# tessel-rs (JS / WebAssembly)

A fast, compact WebAssembly (`~126 KB`) vector search index for Node.js, browsers, and edge runtimes—with zero runtime dependencies and full TypeScript types.

- **Build once, search anywhere:** Build `.tssl` indexes directly in JS/WASM, or load `.tssl` files built in Python (`pip install tessel-rs`) or Rust (`cargo add tessel-rs`) with exact search parity.
- **Compact & self-contained:** Supports both `u8` (~4× smaller) and `f32` precision in one portable binary buffer.

## Install

```bash
npm install tessel-rs
```

## Quick Start (Node.js)

```js
import { TesselIndex } from "tessel-rs";

const index = TesselIndex.build(vectorsF32, nDocs, dims, {
  parents: 16,
  children: 16,
  seamM: 12,
  repBudget: 0.15,
  quantize: "u8",
});

const bytes = index.toBytes(); // portable .tssl v1 Uint8Array
const hits = index.search(queryF32, 10, 16, 4, 1); // [{ id, score }, ...]
index.free();
```

In browsers, call the default `await init()` export before creating `TesselIndex`.

- **Full benchmarks (SIFT-1M & SIFT-200k vs. FAISS, ScaNN, hnswlib, USearch):** https://github.com/HarshVz/tessel-rs/blob/main/docs/BENCHMARKS.md
- **Binary format & source:** https://github.com/HarshVz/tessel-rs
