# tessel-rs (JS / WebAssembly)

Zero-dependency WebAssembly (`~126 KB` `.wasm`) bindings for the **tessel M4** vector search index — runs in Node.js, browsers, and edge runtimes with full TypeScript types.

- Build `.tssl` v1 indexes directly in JS/WASM or load `.tssl` files built in Python (`pip install tessel-rs`) or Rust (`cargo add tessel-rs`) with exact search parity.
- Supports both `f32` and compact per-dimension affine `u8` quantization.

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

Full benchmarks, `.tssl` binary format spec, and source: https://github.com/HarshVz/tessel-rs
