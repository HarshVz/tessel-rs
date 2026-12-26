//! 2-level spherical k-means builder with cross-parent seam graph,
//! greedy neighbor-walk packing, budgeted border replication, u8 quantization,
//! and zero-heap-churn M4 router & searcher.

use std::path::Path;

use crate::codec::{
    compute_offsets, encode_tssl_v1, read_f32_vec, read_u16_vec, read_u32_vec, Header, MAGIC,
    VERSION,
};
use crate::config::{BuildConfig, BuildStats, DType, SearchConfig, SearchHit, SearchStats};
use crate::error::TesselError;
use crate::simd::{dot_f32, dot_u8_i16, l2_normalize_in_place, prepare_u8_query_i16};

/// Tiny deterministic xorshift64 PRNG (zero external dependencies).
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    pub fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound.max(1)
    }
}

/// Spherical k-means returning unit-normalized `(centroids, assignments)`.
pub fn spherical_kmeans(
    vectors: &[f32],
    n: usize,
    d: usize,
    k: usize,
    iters: usize,
    seed: u64,
) -> (Vec<f32>, Vec<usize>) {
    let k = k.max(1).min(n);
    let mut rng = Rng::new(seed);

    // Deterministic unique subset initialization
    let mut chosen = vec![false; n];
    let mut centroids = vec![0.0f32; k * d];
    for c in 0..k {
        let mut idx = rng.next_usize(n);
        while chosen[idx] {
            idx = (idx + 1) % n;
        }
        chosen[idx] = true;
        centroids[c * d..(c + 1) * d].copy_from_slice(&vectors[idx * d..(idx + 1) * d]);
    }

    let mut assign = vec![0usize; n];
    let mut prev_assign = vec![usize::MAX; n];
    let mut sums = vec![0.0f64; k * d];
    let mut counts = vec![0usize; k];

    for _ in 0..iters.max(1) {
        let mut changed = false;
        for i in 0..n {
            let v = &vectors[i * d..(i + 1) * d];
            let mut best_c = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for c in 0..k {
                let s = dot_f32(v, &centroids[c * d..(c + 1) * d]);
                if s > best_s {
                    best_s = s;
                    best_c = c;
                }
            }
            if best_c != prev_assign[i] {
                changed = true;
            }
            assign[i] = best_c;
        }
        if !changed {
            break;
        }
        prev_assign.copy_from_slice(&assign);

        sums.fill(0.0);
        counts.fill(0);
        for i in 0..n {
            let c = assign[i];
            counts[c] += 1;
            let v = &vectors[i * d..(i + 1) * d];
            let acc = &mut sums[c * d..(c + 1) * d];
            for j in 0..d {
                acc[j] += v[j] as f64;
            }
        }

        for c in 0..k {
            let dst = &mut centroids[c * d..(c + 1) * d];
            if counts[c] == 0 {
                let r = rng.next_usize(n);
                dst.copy_from_slice(&vectors[r * d..(r + 1) * d]);
            } else {
                for j in 0..d {
                    dst[j] = sums[c * d + j] as f32;
                }
                l2_normalize_in_place(dst);
            }
        }
    }

    // Final assignment matching final centroids
    for i in 0..n {
        let v = &vectors[i * d..(i + 1) * d];
        let mut best_c = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for c in 0..k {
            let s = dot_f32(v, &centroids[c * d..(c + 1) * d]);
            if s > best_s {
                best_s = s;
                best_c = c;
            }
        }
        assign[i] = best_c;
    }

    (centroids, assign)
}

/// Greedy nearest-unvisited-neighbor walk starting at leaf `0`.
/// Returns `perm[packed_pos] = old_leaf_id`.
pub fn greedy_neighbor_walk(sim_matrix: &[f32], c: usize) -> Vec<usize> {
    let mut visited = vec![false; c];
    let mut order = Vec::with_capacity(c);
    let mut cur = 0usize;
    visited[cur] = true;
    order.push(cur);

    for _ in 1..c {
        let row = &sim_matrix[cur * c..(cur + 1) * c];
        let mut best_j = None;
        let mut best_s = f32::NEG_INFINITY;
        for j in 0..c {
            if !visited[j] && row[j] > best_s {
                best_s = row[j];
                best_j = Some(j);
            }
        }
        let next = match best_j {
            Some(j) => j,
            None => (0..c).find(|&j| !visited[j]).unwrap_or(0),
        };
        visited[next] = true;
        order.push(next);
        cur = next;
    }
    order
}

/// Fit per-dimension affine `u8` quantization and quantize all rows.
pub fn fit_u8_quant(vectors: &[f32], n: usize, d: usize) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
    let mut dmin = vec![f32::INFINITY; d];
    let mut dmax = vec![f32::NEG_INFINITY; d];
    for i in 0..n {
        let row = &vectors[i * d..(i + 1) * d];
        for j in 0..d {
            let x = row[j];
            if x < dmin[j] {
                dmin[j] = x;
            }
            if x > dmax[j] {
                dmax[j] = x;
            }
        }
    }

    let mut dscale = vec![0.0f32; d];
    let mut inv_scale = vec![0.0f32; d];
    for j in 0..d {
        let span = dmax[j] - dmin[j];
        if span > 1e-12 {
            dscale[j] = span / 255.0;
            inv_scale[j] = 1.0 / dscale[j];
        }
    }

    let mut q = vec![0u8; n * d];
    for i in 0..n {
        let src = &vectors[i * d..(i + 1) * d];
        let dst = &mut q[i * d..(i + 1) * d];
        for j in 0..d {
            if inv_scale[j] > 0.0 {
                let v = ((src[j] - dmin[j]) * inv_scale[j])
                    .round()
                    .clamp(0.0, 255.0);
                dst[j] = v as u8;
            }
        }
    }
    (dmin, dscale, q)
}

/// Reusable 2-level clustering, seam graph, greedy walk, and top-2 leaf assignments
/// so `f32`/`u8` and multiple `rep_budget` values share one k-means pass.
pub struct M4ClusterState {
    pub n_docs: usize,
    pub p_target: usize,
    pub c_leaves: usize,
    pub d: usize,
    pub seam_m: usize,
    pub cross_parent_edge_pct: f32,
    pub unit: Vec<f32>,
    pub l1_centroids: Vec<f32>,
    pub l0_centroids: Vec<f32>,
    pub parent_offsets: Vec<u32>,
    pub parent_children: Vec<u32>,
    pub seam_neighbors: Vec<u16>,
    pub best_leaf: Vec<usize>,
    pub sec_leaf: Vec<usize>,
    /// Sorted descending by ambiguity ratio `sec_s / best_s`.
    pub ambiguity_desc: Vec<(f32, usize)>,
    pub doc_ids: Vec<u32>,
}

/// Build a `.tssl` v1 index in memory, returning `(bytes, stats)`.
pub fn build_index_bytes(
    vectors: &[f32],
    n_docs: usize,
    in_dims: usize,
    doc_ids_opt: Option<&[u32]>,
    cfg: &BuildConfig,
) -> Result<(Vec<u8>, BuildStats), TesselError> {
    let state = build_m4_clusters(vectors, n_docs, in_dims, doc_ids_opt, cfg)?;
    Ok(pack_m4_from_clusters(&state, cfg.rep_budget, cfg.dtype))
}

/// Run L1+L0 spherical k-means, seam graph, greedy walk, and top-2 leaf assignments once.
pub fn build_m4_clusters(
    vectors: &[f32],
    n_docs: usize,
    in_dims: usize,
    doc_ids_opt: Option<&[u32]>,
    cfg: &BuildConfig,
) -> Result<M4ClusterState, TesselError> {
    if n_docs == 0 || in_dims == 0 {
        return Err(TesselError::InvalidInput(
            "vectors must be non-empty".to_string(),
        ));
    }
    let expected_len = n_docs
        .checked_mul(in_dims)
        .ok_or_else(|| TesselError::InvalidInput("n_docs * in_dims overflows usize".to_string()))?;
    if vectors.len() != expected_len {
        return Err(TesselError::InvalidInput(format!(
            "vectors length {} != n_docs ({n_docs}) * in_dims ({in_dims})",
            vectors.len()
        )));
    }
    if !cfg.rep_budget.is_finite() || cfg.rep_budget < 0.0 || cfg.rep_budget > 1.0 {
        return Err(TesselError::InvalidInput(format!(
            "rep_budget={} must be finite and in [0.0, 1.0]",
            cfg.rep_budget
        )));
    }
    let d = cfg.dims.unwrap_or(in_dims);
    if d == 0 || d > in_dims {
        return Err(TesselError::InvalidInput(format!(
            "invalid target dims={d} for input dims={in_dims}"
        )));
    }
    let doc_ids: Vec<u32> = if let Some(ids) = doc_ids_opt {
        if ids.len() != n_docs {
            return Err(TesselError::InvalidInput(format!(
                "doc_ids length {} != n_docs ({n_docs})",
                ids.len()
            )));
        }
        ids.to_vec()
    } else {
        (0..n_docs as u32).collect()
    };

    // 1. Slice Matryoshka prefix (if requested) and L2-normalize every vector
    let mut unit = vec![0.0f32; n_docs * d];
    for i in 0..n_docs {
        let dst = &mut unit[i * d..(i + 1) * d];
        dst.copy_from_slice(&vectors[i * in_dims..i * in_dims + d]);
        l2_normalize_in_place(dst);
    }

    // 2. Level-1 parent clustering
    let p_target = cfg.parents.max(1).min(n_docs);
    let (l1_centroids, l1_assign) =
        spherical_kmeans(&unit, n_docs, d, p_target, cfg.iters, cfg.seed);

    let mut parent_members: Vec<Vec<usize>> = vec![Vec::new(); p_target];
    for (i, &p) in l1_assign.iter().enumerate() {
        parent_members[p].push(i);
    }

    // Level-0 leaf clustering inside each non-empty parent
    let mut raw_l0_centroids: Vec<f32> = Vec::new();
    let mut raw_parent_of_leaf: Vec<usize> = Vec::new();

    for (p, members) in parent_members.iter().enumerate() {
        if members.is_empty() {
            continue;
        }
        let m_len = members.len();
        let k_sub = cfg.children.max(1).min(m_len);
        let mut sub_vecs = vec![0.0f32; m_len * d];
        for (li, &doc_i) in members.iter().enumerate() {
            sub_vecs[li * d..(li + 1) * d].copy_from_slice(&unit[doc_i * d..(doc_i + 1) * d]);
        }
        if k_sub == 1 {
            let mut mean = vec![0.0f32; d];
            for li in 0..m_len {
                for j in 0..d {
                    mean[j] += sub_vecs[li * d + j];
                }
            }
            l2_normalize_in_place(&mut mean);
            raw_l0_centroids.extend_from_slice(&mean);
            raw_parent_of_leaf.push(p);
        } else {
            let (sub_c, sub_a) = spherical_kmeans(
                &sub_vecs,
                m_len,
                d,
                k_sub,
                cfg.iters,
                cfg.seed + 101 + p as u64,
            );
            let mut counts = vec![0usize; k_sub];
            for &a in &sub_a {
                counts[a] += 1;
            }
            for lc in 0..k_sub {
                if counts[lc] > 0 {
                    raw_l0_centroids.extend_from_slice(&sub_c[lc * d..(lc + 1) * d]);
                    raw_parent_of_leaf.push(p);
                }
            }
        }
    }

    let c_leaves = raw_parent_of_leaf.len();
    if c_leaves > u16::MAX as usize {
        return Err(TesselError::InvalidInput(format!(
            "c_leaves={c_leaves} exceeds u16::MAX ({})",
            u16::MAX
        )));
    }

    // 3. Pairwise L0 similarity & sideways seam graph (top-m across ALL parents)
    let seam_m = cfg.seam_m.min(c_leaves.saturating_sub(1));
    let mut sim = vec![f32::NEG_INFINITY; c_leaves * c_leaves];
    for i in 0..c_leaves {
        let a = &raw_l0_centroids[i * d..(i + 1) * d];
        for j in (i + 1)..c_leaves {
            let s = dot_f32(a, &raw_l0_centroids[j * d..(j + 1) * d]);
            sim[i * c_leaves + j] = s;
            sim[j * c_leaves + i] = s;
        }
    }

    let mut raw_seam = vec![0u16; c_leaves * seam_m];
    if seam_m > 0 {
        let mut order_idx: Vec<usize> = (0..c_leaves).collect();
        for i in 0..c_leaves {
            let row = &sim[i * c_leaves..(i + 1) * c_leaves];
            order_idx.sort_unstable_by(|&a, &b| row[b].total_cmp(&row[a]));
            for slot in 0..seam_m {
                raw_seam[i * seam_m + slot] = order_idx[slot] as u16;
            }
        }
    }

    // 4. Greedy neighbor-walk packing (or identity order if disabled for ablation)
    let perm = if cfg.use_greedy_walk && c_leaves > 2 {
        greedy_neighbor_walk(&sim, c_leaves)
    } else {
        (0..c_leaves).collect()
    };
    let mut inv_perm = vec![0usize; c_leaves];
    for (new_id, &old_id) in perm.iter().enumerate() {
        inv_perm[old_id] = new_id;
    }

    let mut l0_centroids = vec![0.0f32; c_leaves * d];
    let mut parent_of_leaf = vec![0usize; c_leaves];
    let mut seam_neighbors = vec![0u16; c_leaves * seam_m];
    let mut cross_edges = 0usize;

    for (new_id, &old_id) in perm.iter().enumerate() {
        l0_centroids[new_id * d..(new_id + 1) * d]
            .copy_from_slice(&raw_l0_centroids[old_id * d..(old_id + 1) * d]);
        parent_of_leaf[new_id] = raw_parent_of_leaf[old_id];
        for slot in 0..seam_m {
            let old_nb = raw_seam[old_id * seam_m + slot] as usize;
            let new_nb = inv_perm[old_nb];
            seam_neighbors[new_id * seam_m + slot] = new_nb as u16;
            if raw_parent_of_leaf[old_nb] != raw_parent_of_leaf[old_id] {
                cross_edges += 1;
            }
        }
    }
    let total_edges = c_leaves * seam_m;
    let cross_parent_edge_pct = if total_edges > 0 {
        100.0 * (cross_edges as f32) / (total_edges as f32)
    } else {
        0.0
    };

    // Parent -> packed L0 children CSR
    let mut parent_offsets = vec![0u32; p_target + 1];
    let mut p_counts = vec![0u32; p_target];
    for &p in &parent_of_leaf {
        p_counts[p] += 1;
    }
    for p in 0..p_target {
        parent_offsets[p + 1] = parent_offsets[p] + p_counts[p];
    }
    let mut p_cursor = parent_offsets[..p_target].to_vec();
    let mut parent_children = vec![0u32; c_leaves];
    for (leaf_id, &p) in parent_of_leaf.iter().enumerate() {
        parent_children[p_cursor[p] as usize] = leaf_id as u32;
        p_cursor[p] += 1;
    }

    // 5. Budgeted Border Replication (top round(N * rep_budget) by sec_s / best_s)
    let mut best_leaf = vec![0usize; n_docs];
    let mut sec_leaf = vec![0usize; n_docs];
    let mut ambiguity = vec![(0.0f32, 0usize); n_docs];

    for i in 0..n_docs {
        let v = &unit[i * d..(i + 1) * d];
        let mut b_id = 0usize;
        let mut b_s = f32::NEG_INFINITY;
        let mut s_id = 0usize;
        let mut s_s = f32::NEG_INFINITY;
        for c in 0..c_leaves {
            let sc = dot_f32(v, &l0_centroids[c * d..(c + 1) * d]);
            if sc > b_s {
                s_s = b_s;
                s_id = b_id;
                b_s = sc;
                b_id = c;
            } else if sc > s_s {
                s_s = sc;
                s_id = c;
            }
        }
        best_leaf[i] = b_id;
        sec_leaf[i] = s_id;
        let ratio = s_s / b_s.max(1e-6);
        ambiguity[i] = (ratio, i);
    }

    let mut ambiguity_desc = ambiguity;
    ambiguity_desc.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    Ok(M4ClusterState {
        n_docs,
        p_target,
        c_leaves,
        d,
        seam_m,
        cross_parent_edge_pct,
        unit,
        l1_centroids,
        l0_centroids,
        parent_offsets,
        parent_children,
        seam_neighbors,
        best_leaf,
        sec_leaf,
        ambiguity_desc,
        doc_ids,
    })
}

/// Pack a `.tssl` v1 index (`f32` or `u8`) with budgeted replication from a reusable `M4ClusterState`.
pub fn pack_m4_from_clusters(
    state: &M4ClusterState,
    rep_budget: f32,
    dtype: DType,
) -> (Vec<u8>, BuildStats) {
    let (index, stats) = pack_index_from_clusters(state, rep_budget, dtype);
    let bytes = index.to_bytes();
    debug_assert_eq!(bytes.len(), stats.index_bytes);
    (bytes, stats)
}

/// Pack an in-memory `Index` directly from a reusable `M4ClusterState`.
pub fn pack_index_from_clusters(
    state: &M4ClusterState,
    rep_budget: f32,
    dtype: DType,
) -> (Index, BuildStats) {
    let n_docs = state.n_docs;
    let p_target = state.p_target;
    let c_leaves = state.c_leaves;
    let d = state.d;
    let seam_m = state.seam_m;

    let n_rep_extra = if rep_budget > 0.0 && c_leaves > 1 {
        ((n_docs as f32) * rep_budget).round() as usize
    } else {
        0
    }
    .min(n_docs);

    let mut leaf_counts = vec![0u32; c_leaves];
    for &b in &state.best_leaf {
        leaf_counts[b] += 1;
    }

    let mut rep_docs: Vec<(usize, usize)> = Vec::with_capacity(n_rep_extra);
    if n_rep_extra > 0 {
        for &(_, doc_idx) in state.ambiguity_desc.iter().take(n_rep_extra) {
            let target = state.sec_leaf[doc_idx];
            rep_docs.push((doc_idx, target));
            leaf_counts[target] += 1;
        }
    }

    let n_stored = n_docs + rep_docs.len();
    let mut leaf_offsets = vec![0u32; c_leaves + 1];
    for c in 0..c_leaves {
        leaf_offsets[c + 1] = leaf_offsets[c] + leaf_counts[c];
    }

    // 6. Pack doc_ids and vectors contiguously by leaf
    let mut write_pos = leaf_offsets[..c_leaves].to_vec();
    let mut packed_doc_ids = vec![0u32; n_stored];
    let mut packed_f32 = vec![0.0f32; n_stored * d];

    for i in 0..n_docs {
        let leaf = state.best_leaf[i];
        let dst = write_pos[leaf] as usize;
        write_pos[leaf] += 1;
        packed_doc_ids[dst] = state.doc_ids[i];
        packed_f32[dst * d..(dst + 1) * d].copy_from_slice(&state.unit[i * d..(i + 1) * d]);
    }
    for &(doc_idx, leaf) in &rep_docs {
        let dst = write_pos[leaf] as usize;
        write_pos[leaf] += 1;
        packed_doc_ids[dst] = state.doc_ids[doc_idx];
        packed_f32[dst * d..(dst + 1) * d]
            .copy_from_slice(&state.unit[doc_idx * d..(doc_idx + 1) * d]);
    }

    // Optional u8 quantization
    let (dmin, dscale, vectors_f32, vectors_u8) = if dtype == DType::U8 {
        let (dmin, dscale, vec_u8) = fit_u8_quant(&packed_f32, n_stored, d);
        (dmin, dscale, Vec::new(), vec_u8)
    } else {
        (Vec::new(), Vec::new(), packed_f32, Vec::new())
    };

    let header = Header {
        magic: MAGIC,
        version: VERSION,
        n_docs: n_docs as u32,
        n_stored: n_stored as u32,
        p_parents: p_target as u32,
        c_leaves: c_leaves as u32,
        dims: d as u32,
        seam_m: seam_m as u32,
        dtype,
        flags: 0,
        reserved_0: 0,
        reserved_1: 0,
    };
    let off = compute_offsets(&header).expect("valid newly built header offsets");

    let index = Index {
        header,
        l1_centroids: state.l1_centroids.clone(),
        l0_centroids: state.l0_centroids.clone(),
        parent_offsets: state.parent_offsets.clone(),
        parent_children: state.parent_children.clone(),
        leaf_offsets,
        dmin,
        dscale,
        doc_ids: packed_doc_ids,
        seam_neighbors: state.seam_neighbors.clone(),
        vectors_f32,
        vectors_u8,
        file_bytes: off.total_bytes,
    };

    let stats = BuildStats {
        n_docs,
        n_stored,
        p_parents: p_target,
        c_leaves,
        dims: d,
        seam_m,
        dtype,
        rep_ratio: (n_stored as f32) / (n_docs as f32),
        cross_parent_edge_pct: state.cross_parent_edge_pct,
        index_bytes: off.total_bytes,
    };

    (index, stats)
}

/// Reusable scratch buffers to keep queries free of per-query heap allocations.
pub struct SearchScratch {
    pub q: Vec<f32>,
    pub q_scaled: Vec<f32>,
    pub w_i16: Vec<i16>,
    pub bitset: Vec<u64>,
    pub touched_words: Vec<usize>,
    pub top_p_ids: Vec<u32>,
    pub top_p_scores: Vec<f32>,
    pub top_l_ids: Vec<u32>,
    pub top_l_scores: Vec<f32>,
    pub hop_seeds: Vec<u32>,
    pub hit_ids: Vec<u32>,
    pub hit_scores: Vec<f32>,
    pub ranges: Vec<(usize, usize)>,
}

impl SearchScratch {
    pub fn new(p_parents: usize, c_leaves: usize, dims: usize, max_k: usize, max_w: usize) -> Self {
        let n_words = c_leaves.div_ceil(64);
        Self {
            q: vec![0.0; dims],
            q_scaled: vec![0.0; dims],
            w_i16: vec![0i16; dims],
            bitset: vec![0u64; n_words],
            touched_words: Vec::with_capacity(n_words),
            top_p_ids: vec![0; p_parents.max(1)],
            top_p_scores: vec![f32::NEG_INFINITY; p_parents.max(1)],
            top_l_ids: vec![0; max_w.max(64).min(c_leaves.max(1))],
            top_l_scores: vec![f32::NEG_INFINITY; max_w.max(64).min(c_leaves.max(1))],
            hop_seeds: Vec::with_capacity(max_w.max(64)),
            hit_ids: vec![0; max_k.max(32)],
            hit_scores: vec![f32::NEG_INFINITY; max_k.max(32)],
            ranges: Vec::with_capacity(max_w.max(64)),
        }
    }

    #[inline]
    fn ensure_capacity(&mut self, dims: usize, k: usize, w: usize) {
        if self.q.len() < dims {
            self.q.resize(dims, 0.0);
        }
        if self.q_scaled.len() < dims {
            self.q_scaled.resize(dims, 0.0);
        }
        if self.w_i16.len() < dims {
            self.w_i16.resize(dims, 0);
        }
        if self.hit_ids.len() < k {
            self.hit_ids.resize(k, 0);
            self.hit_scores.resize(k, f32::NEG_INFINITY);
        }
        if self.top_l_ids.len() < w {
            self.top_l_ids.resize(w, 0);
            self.top_l_scores.resize(w, f32::NEG_INFINITY);
        }
    }

    #[inline]
    fn mark_visited(&mut self, leaf: usize) -> bool {
        let word = leaf >> 6;
        let mask = 1u64 << (leaf & 63);
        let cur = self.bitset[word];
        if (cur & mask) != 0 {
            return false;
        }
        if cur == 0 {
            self.touched_words.push(word);
        }
        self.bitset[word] = cur | mask;
        true
    }

    #[inline]
    fn clear_visited(&mut self) {
        for &w in &self.touched_words {
            self.bitset[w] = 0;
        }
        self.touched_words.clear();
    }
}

/// Insert `(id, score)` into a descending top-`k` array.
/// When `dedup == true`, checks if `id` is already present and keeps its max score.
#[inline]
pub fn insert_top_k(
    ids: &mut [u32],
    scores: &mut [f32],
    size: usize,
    k: usize,
    id: u32,
    score: f32,
    dedup: bool,
) -> usize {
    if dedup {
        for i in 0..size {
            if ids[i] == id {
                if score > scores[i] {
                    scores[i] = score;
                    let mut pos = i;
                    while pos > 0 && scores[pos] > scores[pos - 1] {
                        scores.swap(pos, pos - 1);
                        ids.swap(pos, pos - 1);
                        pos -= 1;
                    }
                }
                return size;
            }
        }
    }

    if size < k {
        let mut pos = size;
        while pos > 0 && score > scores[pos - 1] {
            scores[pos] = scores[pos - 1];
            ids[pos] = ids[pos - 1];
            pos -= 1;
        }
        scores[pos] = score;
        ids[pos] = id;
        return size + 1;
    }

    if score <= scores[k - 1] {
        return k;
    }
    let mut pos = k - 1;
    while pos > 0 && score > scores[pos - 1] {
        scores[pos] = scores[pos - 1];
        ids[pos] = ids[pos - 1];
        pos -= 1;
    }
    scores[pos] = score;
    ids[pos] = id;
    k
}

/// Merge touching `[leaf_offsets[c], leaf_offsets[c+1])` spans for sorted leaf IDs.
pub fn coalesce_ranges(sorted_leaves: &[u32], leaf_offsets: &[u32]) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(sorted_leaves.len());
    coalesce_ranges_into(sorted_leaves, leaf_offsets, &mut out);
    out
}

pub fn coalesce_ranges_into(
    sorted_leaves: &[u32],
    leaf_offsets: &[u32],
    out: &mut Vec<(usize, usize)>,
) {
    out.clear();
    if sorted_leaves.is_empty() {
        return;
    }
    let first = sorted_leaves[0] as usize;
    let mut cur_s = leaf_offsets[first] as usize;
    let mut cur_e = leaf_offsets[first + 1] as usize;

    for i in 1..sorted_leaves.len() {
        let cid = sorted_leaves[i] as usize;
        if cid == sorted_leaves[i - 1] as usize {
            continue;
        }
        let ns = leaf_offsets[cid] as usize;
        let ne = leaf_offsets[cid + 1] as usize;
        if ne <= ns {
            continue;
        }
        if cur_e <= cur_s {
            cur_s = ns;
            cur_e = ne;
        } else if ns == cur_e {
            cur_e = ne;
        } else {
            out.push((cur_s, cur_e));
            cur_s = ns;
            cur_e = ne;
        }
    }
    if cur_e > cur_s {
        out.push((cur_s, cur_e));
    }
}

/// Loaded `.tssl` v1 index (zero external runtime deps by default, WASM-ready).
pub struct Index {
    pub header: Header,
    pub l1_centroids: Vec<f32>,
    pub l0_centroids: Vec<f32>,
    pub parent_offsets: Vec<u32>,
    pub parent_children: Vec<u32>,
    pub leaf_offsets: Vec<u32>,
    pub dmin: Vec<f32>,
    pub dscale: Vec<f32>,
    pub doc_ids: Vec<u32>,
    pub seam_neighbors: Vec<u16>,
    pub vectors_f32: Vec<f32>,
    pub vectors_u8: Vec<u8>,
    pub file_bytes: usize,
}

impl Index {
    /// Build an in-memory `Index` directly from row-major `f32` vectors.
    pub fn build(
        vectors: &[f32],
        n_docs: usize,
        in_dims: usize,
        doc_ids: Option<&[u32]>,
        cfg: &BuildConfig,
    ) -> Result<(Self, BuildStats), TesselError> {
        let state = build_m4_clusters(vectors, n_docs, in_dims, doc_ids, cfg)?;
        Ok(pack_index_from_clusters(&state, cfg.rep_budget, cfg.dtype))
    }

    /// Serialize this index to the versioned `.tssl` v1 binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        encode_tssl_v1(
            &self.header,
            &self.l1_centroids,
            &self.l0_centroids,
            &self.parent_offsets,
            &self.parent_children,
            &self.leaf_offsets,
            &self.dmin,
            &self.dscale,
            &self.doc_ids,
            &self.seam_neighbors,
            &self.vectors_f32,
            &self.vectors_u8,
        )
    }

    /// Write this index to `path` in `.tssl` v1 format.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), TesselError> {
        let bytes = self.to_bytes();
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path.as_ref(), &bytes)?;
        Ok(())
    }

    /// Parse a `.tssl` v1 index from a byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TesselError> {
        let h = Header::from_bytes(bytes)?;
        let off = compute_offsets(&h)?;
        if bytes.len() < off.total_bytes {
            return Err(TesselError::InvalidFormat(format!(
                "truncated .tssl payload: got {} bytes, expected {}",
                bytes.len(),
                off.total_bytes
            )));
        }

        let p = h.p_parents as usize;
        let c = h.c_leaves as usize;
        let d = h.dims as usize;
        let n_rep = h.n_stored as usize;
        let m = h.seam_m as usize;

        let l1_centroids = read_f32_vec(bytes, off.l1_centroids, p * d);
        let l0_centroids = read_f32_vec(bytes, off.l0_centroids, c * d);
        let parent_offsets = read_u32_vec(bytes, off.parent_offsets, p + 1);
        let parent_children = read_u32_vec(bytes, off.parent_children, c);
        let leaf_offsets = read_u32_vec(bytes, off.leaf_offsets, c + 1);
        let (dmin, dscale) = if h.dtype == DType::U8 {
            (
                read_f32_vec(bytes, off.quant_params, d),
                read_f32_vec(bytes, off.quant_params + d * 4, d),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let doc_ids = read_u32_vec(bytes, off.doc_ids, n_rep);
        let seam_neighbors = read_u16_vec(bytes, off.seam_neighbors, c * m);
        let (vectors_f32, vectors_u8) = match h.dtype {
            DType::F32 => (read_f32_vec(bytes, off.vectors, n_rep * d), Vec::new()),
            DType::U8 => (
                Vec::new(),
                bytes[off.vectors..off.vectors + n_rep * d].to_vec(),
            ),
        };

        // Validate CSR offsets and graph indices so search never panics on corrupt inputs
        if parent_offsets[0] != 0 || parent_offsets[p] as usize != c {
            return Err(TesselError::InvalidFormat(
                "invalid parent_offsets bounds".to_string(),
            ));
        }
        for w in parent_offsets.windows(2) {
            if w[0] > w[1] {
                return Err(TesselError::InvalidFormat(
                    "non-monotonic parent_offsets".to_string(),
                ));
            }
        }
        if parent_children.iter().any(|&leaf| leaf as usize >= c) {
            return Err(TesselError::InvalidFormat(
                "parent_children contains out-of-range leaf id".to_string(),
            ));
        }
        if leaf_offsets[0] != 0 || leaf_offsets[c] as usize != n_rep {
            return Err(TesselError::InvalidFormat(
                "invalid leaf_offsets bounds".to_string(),
            ));
        }
        for w in leaf_offsets.windows(2) {
            if w[0] > w[1] {
                return Err(TesselError::InvalidFormat(
                    "non-monotonic leaf_offsets".to_string(),
                ));
            }
        }
        if seam_neighbors.iter().any(|&nb| nb as usize >= c) {
            return Err(TesselError::InvalidFormat(
                "seam_neighbors contains out-of-range leaf id".to_string(),
            ));
        }

        Ok(Self {
            header: h,
            l1_centroids,
            l0_centroids,
            parent_offsets,
            parent_children,
            leaf_offsets,
            dmin,
            dscale,
            doc_ids,
            seam_neighbors,
            vectors_f32,
            vectors_u8,
            file_bytes: off.total_bytes,
        })
    }

    /// Load a `.tssl` v1 index from disk (`mmap=true` requires the `mmap` feature).
    pub fn load(path: impl AsRef<Path>, mmap: bool) -> Result<Self, TesselError> {
        #[cfg(feature = "mmap")]
        if mmap {
            let f = std::fs::File::open(path.as_ref())?;
            let map = unsafe { memmap2::Mmap::map(&f) }?;
            return Self::from_bytes(&map);
        }
        let _ = mmap;
        let bytes = std::fs::read(path.as_ref())?;
        Self::from_bytes(&bytes)
    }

    pub fn new_scratch(&self, max_k: usize, max_w: usize) -> SearchScratch {
        SearchScratch::new(
            self.header.p_parents as usize,
            self.header.c_leaves as usize,
            self.header.dims as usize,
            max_k,
            max_w,
        )
    }

    pub fn search(&self, query: &[f32], cfg: &SearchConfig) -> Vec<SearchHit> {
        let mut scratch = self.new_scratch(cfg.k, cfg.w);
        self.search_with_scratch(query, cfg, &mut scratch).0
    }

    /// Checked variant of `search_with_scratch` that validates query dimensionality.
    pub fn try_search_with_scratch(
        &self,
        query: &[f32],
        cfg: &SearchConfig,
        scratch: &mut SearchScratch,
    ) -> Result<(Vec<SearchHit>, SearchStats), TesselError> {
        let d = self.header.dims as usize;
        if query.len() < d {
            return Err(TesselError::InvalidInput(format!(
                "query has {} dims, expected at least {d}",
                query.len()
            )));
        }
        Ok(self.search_with_scratch(query, cfg, scratch))
    }

    pub fn search_with_scratch(
        &self,
        query: &[f32],
        cfg: &SearchConfig,
        scratch: &mut SearchScratch,
    ) -> (Vec<SearchHit>, SearchStats) {
        let d = self.header.dims as usize;
        let p_total = self.header.p_parents as usize;
        let c_total = self.header.c_leaves as usize;
        let m = self.header.seam_m as usize;
        let k_use = cfg.k.max(1).min(self.header.n_docs as usize);
        let w_use = cfg.w.max(1).min(c_total);
        let k1_use = cfg.k1.max(1).min(p_total);

        scratch.ensure_capacity(d, k_use, w_use);
        scratch.q[..d].copy_from_slice(&query[..d]);
        l2_normalize_in_place(&mut scratch.q[..d]);

        // 1. L1 coarse routing
        let mut n_p = 0usize;
        for p in 0..p_total {
            let sc = dot_f32(&self.l1_centroids[p * d..(p + 1) * d], &scratch.q[..d]);
            n_p = insert_top_k(
                &mut scratch.top_p_ids,
                &mut scratch.top_p_scores,
                n_p,
                k1_use,
                p as u32,
                sc,
                false,
            );
        }
        let mut pins_scored = p_total;

        // 2. Score all L0 children under top-k1 parents (bitset dedup)
        let mut n_l = 0usize;
        for pi in 0..n_p {
            let p = scratch.top_p_ids[pi] as usize;
            let cs = self.parent_offsets[p] as usize;
            let ce = self.parent_offsets[p + 1] as usize;
            for idx in cs..ce {
                let leaf = self.parent_children[idx] as usize;
                if scratch.mark_visited(leaf) {
                    let sc = dot_f32(
                        &self.l0_centroids[leaf * d..(leaf + 1) * d],
                        &scratch.q[..d],
                    );
                    pins_scored += 1;
                    n_l = insert_top_k(
                        &mut scratch.top_l_ids,
                        &mut scratch.top_l_scores,
                        n_l,
                        w_use,
                        leaf as u32,
                        sc,
                        false,
                    );
                }
            }
        }

        // 3. Sideways seam hops
        if m > 0 && cfg.hops > 0 {
            for _hop in 0..cfg.hops {
                scratch.hop_seeds.clear();
                scratch
                    .hop_seeds
                    .extend_from_slice(&scratch.top_l_ids[..n_l]);
                let mut improved = false;
                for si in 0..scratch.hop_seeds.len() {
                    let u = scratch.hop_seeds[si] as usize;
                    let row = &self.seam_neighbors[u * m..(u + 1) * m];
                    for &nb in row {
                        let v = nb as usize;
                        if scratch.mark_visited(v) {
                            let sc =
                                dot_f32(&self.l0_centroids[v * d..(v + 1) * d], &scratch.q[..d]);
                            pins_scored += 1;
                            if n_l < w_use || sc > scratch.top_l_scores[w_use - 1] {
                                n_l = insert_top_k(
                                    &mut scratch.top_l_ids,
                                    &mut scratch.top_l_scores,
                                    n_l,
                                    w_use,
                                    v as u32,
                                    sc,
                                    false,
                                );
                                improved = true;
                            }
                        }
                    }
                }
                if !improved {
                    break;
                }
            }
        }
        scratch.clear_visited();

        // 4. Range coalescing over sorted top-w leaf IDs
        scratch.top_l_ids[..n_l].sort_unstable();
        coalesce_ranges_into(
            &scratch.top_l_ids[..n_l],
            &self.leaf_offsets,
            &mut scratch.ranges,
        );

        // 5. Scan coalesced spans + inline top-k dedup
        let dedup = self.header.n_stored > self.header.n_docs;
        let (bias, step) = if self.header.dtype == DType::U8 {
            prepare_u8_query_i16(
                &scratch.q[..d],
                &self.dmin,
                &self.dscale,
                &mut scratch.q_scaled[..d],
                &mut scratch.w_i16[..d],
            )
        } else {
            (0.0, 0.0)
        };

        let mut n_hits = 0usize;
        let mut vecs_scored = 0usize;
        for &(st, en) in &scratch.ranges {
            vecs_scored += en - st;
            match self.header.dtype {
                DType::F32 => {
                    let q = &scratch.q[..d];
                    for row in st..en {
                        let sc = dot_f32(&self.vectors_f32[row * d..(row + 1) * d], q);
                        if n_hits < k_use || sc > scratch.hit_scores[k_use - 1] {
                            n_hits = insert_top_k(
                                &mut scratch.hit_ids,
                                &mut scratch.hit_scores,
                                n_hits,
                                k_use,
                                self.doc_ids[row],
                                sc,
                                dedup,
                            );
                        }
                    }
                }
                DType::U8 => {
                    let w_q = &scratch.w_i16[..d];
                    for row in st..en {
                        let sc = (dot_u8_i16(w_q, &self.vectors_u8[row * d..(row + 1) * d]) as f32)
                            * step
                            + bias;
                        if n_hits < k_use || sc > scratch.hit_scores[k_use - 1] {
                            n_hits = insert_top_k(
                                &mut scratch.hit_ids,
                                &mut scratch.hit_scores,
                                n_hits,
                                k_use,
                                self.doc_ids[row],
                                sc,
                                dedup,
                            );
                        }
                    }
                }
            }
        }

        let hits = (0..n_hits)
            .map(|i| SearchHit {
                id: scratch.hit_ids[i],
                score: scratch.hit_scores[i],
            })
            .collect();
        let stats = SearchStats {
            spans: scratch.ranges.len(),
            pins_scored,
            vecs_scored,
        };
        (hits, stats)
    }
}
