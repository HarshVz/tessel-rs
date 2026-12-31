# Tessel Technical Papers & Reproducibility Proofs

Compiled technical reports, raw benchmark datasets, and SHA-256 integrity proofs for **`tessel` (`tessel-rs`)**.

## Papers

| Paper | Length | Focus |
|---|---:|---|
| [**`tessel-m4-paper.pdf`**](tessel-m4-paper.pdf) | 8 pages | Standalone **`tessel_m4`** technical report: architecture, 8-bit SIMD scoring, SIFT-200k/1M shootouts, and border-replication ablations. |
| [**`tessel-technical-paper.pdf`**](tessel-technical-paper.pdf) | 9 pages | Full **M1 → M4** design evolution: early Python/NumPy prototypes (including negative results on M1 and M3) through the Rust `tessel_m4` engine. |

## Supporting Proof Artifacts

- **Raw benchmark CSVs:** [`benchmarks/data/`](../../benchmarks/data/) (`phase1_runs.csv`, `runs_200k_compare.csv`, `runs_200k_rivals.csv`, `runs_1m_rivals.csv`)
- **Benchmark harness scripts:** [`benchmarks/scripts/`](../../benchmarks/scripts/)
- **PNG figures for docs:** [`docs/assets/`](../assets/) (`sift_1m_rivals.png`, `sift_200k_rivals.png`, `internal_m4_vs_m2.png`, `phase1_m1_m2_m3.png`)
- **Integrity manifest:** [`MANIFEST_SHA256.txt`](MANIFEST_SHA256.txt)

## Verifying Checksums

From the repository root:

```bash
sha256sum -c docs/papers/MANIFEST_SHA256.txt
```

## Public Reproduction Note

The LaTeX build scripts (`scripts/plot_paper_pdf.py`, `scripts/generate_paper_tables.py`, `scripts/generate_m4_paper_assets.py`) and historical benchmark CI workflows (`bench-*.yml`) cited in Section 9 of the PDFs are archived separately to keep this repository focused. Readers can regenerate the public SIFT-1M and SIFT-200k charts and interpolated tables offline from `benchmarks/data/*.csv` using:

```bash
python3 benchmarks/plot_benchmarks.py
```
