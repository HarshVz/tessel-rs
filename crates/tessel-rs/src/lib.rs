//! `tessel-rs`: Fast, compact Rust M4 vector search engine.
//!
//! Implements a 2-level spherical pyramid (`parents × children`) with a cross-parent
//! seam graph, greedy neighbor-walk leaf packing, budgeted border replication, and
//! runtime-dispatched AVX-512 / AVX2 / scalar SIMD kernels.
//!
//! # Quick Start
//!
//! ```
//! use tessel_rs::{BuildConfig, DType, Index, SearchConfig};
//!
//! let n_docs = 128;
//! let dims = 32;
//! let vectors: Vec<f32> = (0..n_docs * dims)
//!     .map(|i| ((i as f32) * 0.17).sin())
//!     .collect();
//!
//! let cfg = BuildConfig {
//!     parents: 4,
//!     children: 4,
//!     seam_m: 6,
//!     rep_budget: 0.15,
//!     dtype: DType::U8,
//!     iters: 8,
//!     seed: 42,
//!     ..Default::default()
//! };
//!
//! let (index, stats) = Index::build(&vectors, n_docs, dims, None, &cfg)?;
//! let bytes = index.to_bytes();
//! let reloaded = Index::from_bytes(&bytes)?;
//!
//! let hits = reloaded.search(&vectors[..dims], &SearchConfig { k: 5, w: 8, k1: 4, hops: 1 });
//! assert!(!hits.is_empty());
//! assert_eq!(stats.n_docs, n_docs);
//! # Ok::<(), tessel_rs::TesselError>(())
//! ```

pub mod codec;
pub mod config;
pub mod error;
pub mod index;
pub mod simd;

pub use codec::{Header, SectionOffsets, HEADER_BYTES, MAGIC, VERSION};
pub use config::{BuildConfig, BuildStats, DType, SearchConfig, SearchHit, SearchStats};
pub use error::TesselError;
pub use index::{
    build_index_bytes, build_m4_clusters, coalesce_ranges, coalesce_ranges_into, fit_u8_quant,
    greedy_neighbor_walk, insert_top_k, pack_index_from_clusters, pack_m4_from_clusters,
    spherical_kmeans, Index, M4ClusterState, Rng, SearchScratch,
};
pub use simd::{active_f32_kernel_name, active_u8_kernel_name};

/// Build a `.tssl` v1 index and write it to `out_path`.
pub fn build(
    vectors: &[f32],
    n_docs: usize,
    in_dims: usize,
    out_path: impl AsRef<std::path::Path>,
    doc_ids: Option<&[u32]>,
    cfg: &BuildConfig,
) -> Result<BuildStats, TesselError> {
    let (bytes, stats) = build_index_bytes(vectors, n_docs, in_dims, doc_ids, cfg)?;
    if let Some(parent) = out_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(out_path.as_ref(), &bytes)?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::l2_normalize_in_place;
    use std::collections::HashSet;

    fn make_clustered(n: usize, d: usize, n_q: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut rng = Rng::new(seed);
        let rand_f = |r: &mut Rng| -> f32 {
            let mut s = 0.0f32;
            for _ in 0..4 {
                s += ((r.next_u64() >> 40) as f32) / (1u64 << 24) as f32 - 0.5;
            }
            s * 1.73
        };
        let n_topics = 32;
        let mut centers = vec![0.0f32; n_topics * d];
        for x in centers.iter_mut() {
            *x = rand_f(&mut rng);
        }

        let mut vecs = vec![0.0f32; n * d];
        for i in 0..n {
            let t = rng.next_usize(n_topics);
            for j in 0..d {
                vecs[i * d + j] = centers[t * d + j] + rand_f(&mut rng) * 0.45;
            }
            l2_normalize_in_place(&mut vecs[i * d..(i + 1) * d]);
        }

        let mut queries = vec![0.0f32; n_q * d];
        for i in 0..n_q {
            let src = rng.next_usize(n);
            for j in 0..d {
                queries[i * d + j] = vecs[src * d + j] + rand_f(&mut rng) * 0.15;
            }
            l2_normalize_in_place(&mut queries[i * d..(i + 1) * d]);
        }
        (vecs, queries)
    }

    #[test]
    fn round_trip_f32_and_u8_exact_parity() {
        let (vecs, queries) = make_clustered(1200, 64, 15, 7);
        let scfg = SearchConfig {
            k: 10,
            w: 12,
            k1: 4,
            hops: 1,
        };

        for dtype in [DType::F32, DType::U8] {
            let cfg = BuildConfig {
                parents: 8,
                children: 8,
                seam_m: 8,
                rep_budget: 0.20,
                dtype,
                iters: 10,
                seed: 7,
                ..Default::default()
            };
            let tmp = std::env::temp_dir().join(format!("tessel_rt_{}.tssl", dtype.name()));
            let (bytes, stats) = build_index_bytes(&vecs, 1200, 64, None, &cfg).unwrap();
            let idx_mem = Index::from_bytes(&bytes).unwrap();
            let (idx_direct, stats_direct) = Index::build(&vecs, 1200, 64, None, &cfg).unwrap();

            // to_bytes() must be bit-for-bit identical to build_index_bytes()
            assert_eq!(idx_mem.to_bytes(), bytes);
            assert_eq!(idx_direct.to_bytes(), bytes);
            assert_eq!(stats_direct.index_bytes, stats.index_bytes);

            idx_direct.save(&tmp).unwrap();
            let idx_disk = Index::load(&tmp, false).unwrap();
            #[cfg(feature = "mmap")]
            let idx_mm = Index::load(&tmp, true).unwrap();

            // Budgeted replication ratio must match 1.0 + rep_budget within ±0.001
            assert!(
                (stats.rep_ratio - 1.20).abs() <= 0.001,
                "rep_ratio={}",
                stats.rep_ratio
            );

            for i in 0..15 {
                let q = &queries[i * 64..(i + 1) * 64];
                let h_mem = idx_mem.search(q, &scfg);
                let h_direct = idx_direct.search(q, &scfg);
                let h_disk = idx_disk.search(q, &scfg);
                assert_eq!(h_mem, h_direct);
                assert_eq!(h_mem, h_disk);
                #[cfg(feature = "mmap")]
                assert_eq!(h_mem, idx_mm.search(q, &scfg));

                // Zero duplicate doc_ids in top-k
                let uniq: HashSet<u32> = h_mem.iter().map(|h| h.id).collect();
                assert_eq!(uniq.len(), h_mem.len(), "Duplicate doc_id found in top-k!");
            }
            let _ = std::fs::remove_file(&tmp);
        }
    }

    #[test]
    fn greedy_walk_reduces_avg_spans() {
        let (vecs, queries) = make_clustered(2000, 64, 40, 99);
        let scfg = SearchConfig {
            k: 10,
            w: 16,
            k1: 4,
            hops: 1,
        };

        let cfg_walk = BuildConfig {
            parents: 12,
            children: 12,
            seam_m: 12,
            rep_budget: 0.15,
            dtype: DType::F32,
            iters: 10,
            seed: 99,
            use_greedy_walk: true,
            ..Default::default()
        };
        let cfg_def = BuildConfig {
            use_greedy_walk: false,
            ..cfg_walk.clone()
        };

        let (b_walk, _) = build_index_bytes(&vecs, 2000, 64, None, &cfg_walk).unwrap();
        let (b_def, _) = build_index_bytes(&vecs, 2000, 64, None, &cfg_def).unwrap();
        let idx_walk = Index::from_bytes(&b_walk).unwrap();
        let idx_def = Index::from_bytes(&b_def).unwrap();

        let mut sp_walk = 0usize;
        let mut sp_def = 0usize;
        let mut s1 = idx_walk.new_scratch(10, 16);
        let mut s2 = idx_def.new_scratch(10, 16);
        for i in 0..40 {
            let q = &queries[i * 64..(i + 1) * 64];
            sp_walk += idx_walk.search_with_scratch(q, &scfg, &mut s1).1.spans;
            sp_def += idx_def.search_with_scratch(q, &scfg, &mut s2).1.spans;
        }
        assert!(
            sp_walk < sp_def,
            "Expected greedy walk ({sp_walk}) < default ({sp_def}) spans"
        );
    }

    #[test]
    fn invalid_inputs_and_corrupt_bytes_return_errors() {
        let cfg = BuildConfig::default();
        assert!(matches!(
            build_index_bytes(&[], 0, 16, None, &cfg),
            Err(TesselError::InvalidInput(_))
        ));
        assert!(matches!(
            Index::from_bytes(b"BAD!"),
            Err(TesselError::InvalidFormat(_))
        ));
        let (vecs, _) = make_clustered(64, 16, 1, 1);
        let small_cfg = BuildConfig {
            parents: 4,
            children: 4,
            seam_m: 4,
            rep_budget: 0.10,
            iters: 5,
            ..Default::default()
        };
        let (bytes, _) = build_index_bytes(&vecs, 64, 16, None, &small_cfg).unwrap();
        // Truncated buffer must fail cleanly
        assert!(matches!(
            Index::from_bytes(&bytes[..bytes.len() - 4]),
            Err(TesselError::InvalidFormat(_))
        ));
        // Short query must return InvalidInput
        let idx = Index::from_bytes(&bytes).unwrap();
        let mut scratch = idx.new_scratch(5, 8);
        assert!(matches!(
            idx.try_search_with_scratch(&[1.0; 8], &SearchConfig::default(), &mut scratch),
            Err(TesselError::InvalidInput(_))
        ));
    }
}
