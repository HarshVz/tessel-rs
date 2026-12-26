# `.tssl` v1 Binary Format Specification

All multi-byte integers and floats are **little-endian**.
Every 32-bit typed array section is strictly **4-byte aligned**.

## Section Order

| Order | Section | Type | Byte Size | Notes |
|---:|---|---|---:|---|
| 1 | Header | `12 × u32` | `48` | Fixed header (`magic = 0x4C535354`, ASCII `"TSSL"`) |
| 2 | `l1_centroids` | `f32` | `P × D × 4` | L2-normalized `L1` parent centroids |
| 3 | `l0_centroids` | `f32` | `C × D × 4` | L2-normalized `L0` leaf centroids (greedy neighbor-walk order) |
| 4 | `parent_offsets` | `u32` | `(P + 1) × 4` | Parent `p` children span `parent_children[parent_offsets[p]..parent_offsets[p+1]]` |
| 5 | `parent_children` | `u32` | `C × 4` | Packed `L0` leaf IDs belonging to each parent |
| 6 | `leaf_offsets` | `u32` | `(C + 1) × 4` | Leaf `c` spans `[leaf_offsets[c], leaf_offsets[c+1])` inside `doc_ids` and `vectors` |
| 7 | `quant_params` | `f32` | `2 × D × 4` | Present **only** when `dtype == 1`: `dmin[D]`, then `dscale[D]` |
| 8 | `doc_ids` | `u32` | `N_rep × 4` | Caller primary keys (or `0..N-1`), aligned 1-to-1 with `vectors` |
| 9 | `seam_neighbors` | `u16` + pad | `C × m × 2` + `0 or 2` B | Top-`m` nearest `L0` centroids per leaf (cross-parent); zero-padded to 4-byte boundary |
| 10 | `vectors` | `f32` or `u8` | `N_rep × D × (4 or 1)` | Packed contiguously by leaf ID |

## Header Fields (48 Bytes)

| Byte Offset | Field | Type | Value / Meaning |
|---:|---|---|---|
| `0` | `magic` | `u32` | `0x4C535354` (`"TSSL"`) |
| `4` | `version` | `u32` | `1` |
| `8` | `n_docs` | `u32` | Original unique document count `N` |
| `12` | `n_stored` | `u32` | Total packed entries `N_rep` (`>= N` with border replication) |
| `16` | `p_parents` | `u32` | `L1` parent count `P` |
| `20` | `c_leaves` | `u32` | `L0` leaf count `C` (`C <= 65535`) |
| `24` | `dims` | `u32` | Vector dimensionality `D` |
| `28` | `seam_m` | `u32` | Sideways neighbors per leaf `m` |
| `32` | `dtype` | `u32` | `0` = `f32`, `1` = `u8` (per-dimension affine quantized) |
| `36` | `flags` | `u32` | `0` in v1 |
| `40` | `reserved_0` | `u32` | `0` |
| `44` | `reserved_1` | `u32` | `0` |

## Per-Dimension Affine `u8` Quantization (`dtype == 1`)

- `dmin[j] = min(x[:, j])`, `dmax[j] = max(x[:, j])`
- `dscale[j] = (dmax[j] - dmin[j]) / 255.0` (or `0.0` if span `<= 1e-12`)
- Encode: `q = clamp(round((x - dmin[j]) / dscale[j]), 0, 255)`
- Query shortcut: `q_scaled[j] = q[j] * dscale[j]`, `bias = dot(q, dmin)`, `score = dot(q_scaled, u8_vec) + bias`
