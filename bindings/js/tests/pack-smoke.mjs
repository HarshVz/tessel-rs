import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const pkgDir = path.resolve(__dirname, "..");

const REQUIRED_FILES = [
  "package.json",
  "README.md",
  "pkg-node/package.json",
  "pkg-node/tessel_js.js",
  "pkg-node/tessel_js.d.ts",
  "pkg-node/tessel_js_bg.wasm",
  "pkg-web/package.json",
  "pkg-web/tessel_js.js",
  "pkg-web/tessel_js.d.ts",
  "pkg-web/tessel_js_bg.wasm",
];

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "tessel-pack-"));
try {
  const npmCache = path.join(tmpDir, "npm-cache");
  const isWin = process.platform === "win32";
  const npmBin = isWin ? "npm.cmd" : "npm";
  const raw = execFileSync(
    npmBin,
    ["pack", "--json", "--pack-destination", tmpDir, "--cache", npmCache],
    {
      cwd: pkgDir,
      encoding: "utf8",
      shell: isWin,
      stdio: ["ignore", "pipe", "pipe"],
    }
  );

  const parsed = JSON.parse(raw);
  assert.ok(Array.isArray(parsed) && parsed.length === 1, "Expected single pack entry");
  const info = parsed[0];
  const fileMap = new Map(info.files.map((f) => [f.path, f.size]));

  for (const rel of REQUIRED_FILES) {
    assert.ok(fileMap.has(rel), `Missing required file in npm tarball: ${rel}`);
  }
  for (const wasm of ["pkg-node/tessel_js_bg.wasm", "pkg-web/tessel_js_bg.wasm"]) {
    const size = fileMap.get(wasm);
    assert.ok(size > 50_000, `Expected ${wasm} > 50000 bytes, got ${size}`);
  }

  const tgzPath = path.join(tmpDir, info.filename);
  const consumerDir = path.join(tmpDir, "consumer");
  const targetDir = path.join(consumerDir, "node_modules", "tessel-rs");
  fs.mkdirSync(targetDir, { recursive: true });
  fs.writeFileSync(
    path.join(consumerDir, "package.json"),
    JSON.stringify({ name: "tessel-pack-smoke", type: "module" })
  );

  execFileSync("tar", ["-xzf", tgzPath, "-C", targetDir, "--strip-components=1"], {
    stdio: "inherit",
  });

  const smokeScript = `
    import assert from "node:assert/strict";
    import { TesselIndex, version } from "tessel-rs";

    assert.match(version(), /^\\d+\\.\\d+\\.\\d+/);
    const nDocs = 32;
    const dims = 16;
    const vectors = new Float32Array(nDocs * dims);
    for (let i = 0; i < vectors.length; i++) {
      vectors[i] = Math.sin(i * 0.37 + 0.1);
    }
    const idx = TesselIndex.build(vectors, nDocs, dims, {
      parents: 4,
      children: 4,
      seamM: 4,
      repBudget: 0.1,
      quantize: "u8",
      iters: 6,
      seed: 42,
    });
    const hits = idx.search(vectors.subarray(0, dims), 5, 8, 4, 1);
    assert.ok(hits.length > 0, "Expected at least one search hit");
    assert.ok(Number.isFinite(hits[0].score), "Expected finite similarity score");
    idx.free();
    console.log("ESM tarball smoke test OK:", { version: version(), topHit: hits[0] });
  `;

  execFileSync(process.execPath, ["--input-type=module", "-e", smokeScript], {
    cwd: consumerDir,
    stdio: "inherit",
  });

  console.log(
    `pack-smoke OK: ${info.filename} (${info.files.length} files, ` +
      `node wasm=${fileMap.get("pkg-node/tessel_js_bg.wasm")}B, ` +
      `web wasm=${fileMap.get("pkg-web/tessel_js_bg.wasm")}B)`
  );
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
