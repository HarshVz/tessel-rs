// Minimal end-to-end Node.js example for tessel-rs (WASM).
import { TesselIndex, activeSimdKernels, version } from "../bindings/js/pkg-node/tessel_js.js";

function makeRng(seed) {
  let state = BigInt(seed || 1);
  return () => {
    state ^= (state << 13n) & 0xffffffffffffffffn;
    state ^= state >> 7n;
    state ^= (state << 17n) & 0xffffffffffffffffn;
    return Number((state >> 40n) & 0xffffffn) / 16777216;
  };
}

function randn(rng) {
  return (rng() + rng() + rng() + rng() - 2.0) * 1.73;
}

function normalizeRows(arr, n, d) {
  for (let i = 0; i < n; i++) {
    let s = 0;
    const off = i * d;
    for (let j = 0; j < d; j++) s += arr[off + j] * arr[off + j];
    const inv = 1 / Math.sqrt(Math.max(s, 1e-24));
    for (let j = 0; j < d; j++) arr[off + j] *= inv;
  }
}

function makeClustered(nDocs = 2000, dims = 64, nQueries = 30, nTopics = 24, seed = 42) {
  const rng = makeRng(seed);
  const centers = new Float32Array(nTopics * dims);
  for (let i = 0; i < centers.length; i++) centers[i] = randn(rng);

  const vectors = new Float32Array(nDocs * dims);
  for (let i = 0; i < nDocs; i++) {
    const t = Math.floor(rng() * nTopics);
    for (let j = 0; j < dims; j++) {
      vectors[i * dims + j] = centers[t * dims + j] + 0.35 * randn(rng);
    }
  }
  normalizeRows(vectors, nDocs, dims);

  const queries = new Float32Array(nQueries * dims);
  for (let i = 0; i < nQueries; i++) {
    const src = Math.floor(rng() * nDocs);
    for (let j = 0; j < dims; j++) {
      queries[i * dims + j] = vectors[src * dims + j] + 0.12 * randn(rng);
    }
  }
  normalizeRows(queries, nQueries, dims);
  return { vectors, queries, nDocs, dims, nQueries };
}

function exactTopK(vectors, nDocs, dims, query, k) {
  const scored = new Array(nDocs);
  for (let i = 0; i < nDocs; i++) {
    let dot = 0;
    const off = i * dims;
    for (let j = 0; j < dims; j++) dot += vectors[off + j] * query[j];
    scored[i] = { id: i, score: dot };
  }
  scored.sort((a, b) => b.score - a.score);
  return new Set(scored.slice(0, k).map((x) => x.id));
}

console.log(`tessel-rs v${version()} | kernels:`, activeSimdKernels());

const { vectors, queries, nDocs, dims, nQueries } = makeClustered();
const k = 10;

for (const quantize of ["f32", "u8"]) {
  const idx = TesselIndex.build(vectors, nDocs, dims, {
    parents: 8,
    children: 8,
    seamM: 10,
    repBudget: 0.15,
    quantize,
    iters: 12,
    seed: 42,
  });

  // Round-trip through .tssl v1 binary bytes
  const bytes = idx.toBytes();
  idx.free();
  const reloaded = TesselIndex.fromBytes(bytes);

  const batch = reloaded.searchBatch(queries, nQueries, dims, k, 16, 4, 1);
  let hits = 0;
  for (let qi = 0; qi < nQueries; qi++) {
    const q = queries.subarray(qi * dims, (qi + 1) * dims);
    const gt = exactTopK(vectors, nDocs, dims, q, k);
    for (let j = 0; j < k; j++) {
      if (gt.has(batch.ids[qi * k + j])) hits++;
    }
  }
  const recall = hits / (nQueries * k);
  const sizeKb = (reloaded.indexBytes / 1024).toFixed(1);
  console.log(
    `[${quantize}] docs=${reloaded.nDocs} stored=${reloaded.nStored} dims=${reloaded.dims} ` +
      `size=${sizeKb} KB R@${k}=${recall.toFixed(4)}`
  );
  reloaded.free();
}
