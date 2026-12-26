import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { TesselIndex, activeSimdKernels, version } from "../pkg-node/tessel_js.js";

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

function makeClustered(nDocs = 1200, dims = 64, nQueries = 20, seed = 7) {
  const rng = makeRng(seed);
  const nTopics = 24;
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

test("metadata helpers return expected version and scalar wasm kernels", () => {
  assert.match(version(), /^\d+\.\d+\.\d+/);
  const kernels = activeSimdKernels();
  assert.equal(typeof kernels.f32, "string");
  assert.equal(typeof kernels.u8, "string");
});

for (const [quantize, minRecall] of [
  ["f32", 0.9],
  ["u8", 0.85],
]) {
  test(`build, toBytes/fromBytes parity, batch search, and recall (${quantize})`, () => {
    const { vectors, queries, nDocs, dims, nQueries } = makeClustered(1200, 64, 20, 19);
    const idx = TesselIndex.build(vectors, nDocs, dims, {
      parents: 8,
      children: 8,
      seamM: 10,
      repBudget: 0.2,
      quantize,
      iters: 12,
      seed: 19,
    });

    assert.equal(idx.nDocs, nDocs);
    assert.equal(idx.dims, dims);
    assert.equal(idx.dtype, quantize);
    assert.ok(Math.abs(idx.nStored / idx.nDocs - 1.2) <= 0.002);

    const bytes = idx.toBytes();
    assert.equal(bytes.byteLength, idx.indexBytes);
    const reloaded = TesselIndex.fromBytes(bytes);
    assert.deepEqual(reloaded.toBytes(), bytes);

    const k = 10;
    const batch = reloaded.searchBatch(queries, nQueries, dims, k, 16, 4, 1);
    assert.equal(batch.k, k);
    assert.equal(batch.ids.length, nQueries * k);
    assert.equal(batch.scores.length, nQueries * k);

    let hits = 0;
    for (let qi = 0; qi < nQueries; qi++) {
      const q = queries.subarray(qi * dims, (qi + 1) * dims);
      const resA = idx.search(q, k, 16, 4, 1);
      const resB = reloaded.search(q, k, 16, 4, 1);
      assert.deepEqual(resA, resB);
      assert.equal(resA.length, k);

      const seen = new Set();
      for (let j = 0; j < k; j++) {
        assert.equal(batch.ids[qi * k + j], resA[j].id);
        assert.ok(Math.abs(batch.scores[qi * k + j] - resA[j].score) < 1e-6);
        assert.ok(!seen.has(resA[j].id), "duplicate doc id in top-k");
        seen.add(resA[j].id);
        if (j > 0) assert.ok(resA[j - 1].score >= resA[j].score);
      }

      const gt = exactTopK(vectors, nDocs, dims, q, k);
      for (const h of resA) {
        if (gt.has(h.id)) hits++;
      }
    }

    const recall = hits / (nQueries * k);
    assert.ok(recall >= minRecall, `${quantize} R@${k}=${recall.toFixed(4)} < ${minRecall}`);

    // Empty batch
    const empty = reloaded.searchBatch(new Float32Array(0), 0, dims, k);
    assert.equal(empty.ids.length, 0);
    assert.equal(empty.scores.length, 0);

    idx.free();
    reloaded.free();
  });
}

test("custom docIds and Matryoshka dims prefix truncation", () => {
  const { vectors, queries, nDocs, dims } = makeClustered(400, 128, 5, 77);
  const docIds = new Uint32Array(nDocs);
  for (let i = 0; i < nDocs; i++) docIds[i] = 5000 + i * 3;
  const allowed = new Set(docIds);

  const idx = TesselIndex.build(vectors, nDocs, dims, {
    docIds,
    dims: 64,
    parents: 6,
    children: 6,
    seamM: 6,
    repBudget: 0.15,
    quantize: "f32",
    iters: 8,
    seed: 77,
  });
  assert.equal(idx.dims, 64);

  const qFull = queries.subarray(0, 128);
  const qPrefix = queries.subarray(0, 64);
  const rFull = idx.search(qFull, 5, 12, 4, 1);
  const rPrefix = idx.search(qPrefix, 5, 12, 4, 1);
  assert.deepEqual(rFull, rPrefix);
  for (const h of rFull) {
    assert.ok(allowed.has(h.id));
  }
  idx.free();
});

test("invalid inputs and corrupt .tssl buffers throw Errors", () => {
  assert.throws(() => TesselIndex.fromBytes(new Uint8Array([1, 2, 3, 4])), /header|format/i);

  const { vectors, nDocs, dims } = makeClustered(128, 32, 2, 5);
  assert.throws(
    () => TesselIndex.build(vectors, nDocs, dims, { quantize: "int4" }),
    /quantize/i
  );

  const idx = TesselIndex.build(vectors, nDocs, dims, { parents: 4, children: 4, seamM: 4, iters: 5 });
  const raw = idx.toBytes();
  assert.throws(() => TesselIndex.fromBytes(raw.subarray(0, raw.length - 8)), /truncated/i);
  assert.throws(() => idx.search(new Float32Array(16)), /dims/i);
  assert.throws(() => idx.searchBatch(new Float32Array(32), 2, 16), /dims/i);
  idx.free();
});

test("cross-language Python -> JS/WASM .tssl v1 parity (when fixture env is provided)", (t) => {
  const fixturePath = process.env.TESSEL_PARITY_FIXTURE;
  if (!fixturePath) {
    t.skip("Set TESSEL_PARITY_FIXTURE to run Python->WASM binary parity check");
    return;
  }
  const spec = JSON.parse(fs.readFileSync(fixturePath, "utf8"));
  for (const entry of spec.cases) {
    const bytes = new Uint8Array(fs.readFileSync(entry.tssl_path));
    const idx = TesselIndex.fromBytes(bytes);
    assert.equal(idx.dtype, entry.dtype);
    assert.equal(idx.nDocs, entry.n_docs);
    assert.equal(idx.dims, entry.dims);

    for (const qCase of entry.queries) {
      const q = new Float32Array(qCase.query);
      const hits = idx.search(q, qCase.k, qCase.w, qCase.k1, qCase.hops);
      assert.deepEqual(
        hits.map((h) => h.id),
        qCase.expected_ids,
        `ID mismatch for dtype=${entry.dtype}`
      );
      for (let i = 0; i < hits.length; i++) {
        assert.ok(
          Math.abs(hits[i].score - qCase.expected_scores[i]) < 1e-4,
          `Score mismatch at ${i} for dtype=${entry.dtype}: ${hits[i].score} vs ${qCase.expected_scores[i]}`
        );
      }
    }
    idx.free();
  }
});
