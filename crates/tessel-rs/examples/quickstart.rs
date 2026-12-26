//! Minimal end-to-end Rust example for `tessel-rs`.

use tessel_rs::simd::l2_normalize_in_place;
use tessel_rs::{
    active_f32_kernel_name, active_u8_kernel_name, BuildConfig, DType, Index, Rng, SearchConfig,
};

fn make_clustered(n: usize, d: usize, n_q: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let rand_f = |r: &mut Rng| -> f32 {
        let mut s = 0.0f32;
        for _ in 0..4 {
            s += ((r.next_u64() >> 40) as f32) / (1u64 << 24) as f32 - 0.5;
        }
        s * 1.73
    };
    let n_topics = 24;
    let mut centers = vec![0.0f32; n_topics * d];
    for x in centers.iter_mut() {
        *x = rand_f(&mut rng);
    }

    let mut vecs = vec![0.0f32; n * d];
    for i in 0..n {
        let t = rng.next_usize(n_topics);
        for j in 0..d {
            vecs[i * d + j] = centers[t * d + j] + rand_f(&mut rng) * 0.35;
        }
        l2_normalize_in_place(&mut vecs[i * d..(i + 1) * d]);
    }

    let mut queries = vec![0.0f32; n_q * d];
    for i in 0..n_q {
        let src = rng.next_usize(n);
        for j in 0..d {
            queries[i * d + j] = vecs[src * d + j] + rand_f(&mut rng) * 0.12;
        }
        l2_normalize_in_place(&mut queries[i * d..(i + 1) * d]);
    }
    (vecs, queries)
}

fn exact_top_k(vecs: &[f32], n: usize, d: usize, q: &[f32], k: usize) -> Vec<u32> {
    let mut scored: Vec<(u32, f32)> = (0..n)
        .map(|i| {
            let dot: f32 = vecs[i * d..(i + 1) * d]
                .iter()
                .zip(q.iter())
                .map(|(a, b)| a * b)
                .sum();
            (i as u32, dot)
        })
        .collect();
    scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    scored.into_iter().take(k).map(|(id, _)| id).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "tessel-rs v{} | SIMD kernels: f32={}, u8={}",
        env!("CARGO_PKG_VERSION"),
        active_f32_kernel_name(),
        active_u8_kernel_name()
    );

    let (n_docs, dims, n_q, k) = (2000, 64, 30, 10);
    let (vecs, queries) = make_clustered(n_docs, dims, n_q, 42);
    let scfg = SearchConfig {
        k,
        w: 16,
        k1: 4,
        hops: 1,
    };

    for dtype in [DType::F32, DType::U8] {
        let cfg = BuildConfig {
            parents: 8,
            children: 8,
            seam_m: 10,
            rep_budget: 0.15,
            dtype,
            iters: 12,
            seed: 42,
            ..Default::default()
        };
        let (index, stats) = Index::build(&vecs, n_docs, dims, None, &cfg)?;
        let bytes = index.to_bytes();
        let reloaded = Index::from_bytes(&bytes)?;
        let mut scratch = reloaded.new_scratch(k, scfg.w);

        let mut hits_total = 0usize;
        for qi in 0..n_q {
            let q = &queries[qi * dims..(qi + 1) * dims];
            let gt = exact_top_k(&vecs, n_docs, dims, q, k);
            let (hits, _) = reloaded.try_search_with_scratch(q, &scfg, &mut scratch)?;
            hits_total += hits.iter().filter(|h| gt.contains(&h.id)).count();
        }
        let recall = (hits_total as f32) / ((n_q * k) as f32);
        println!(
            "[{}] docs={} stored={} dims={} size={:.1} KB R@{}={:.4}",
            dtype.name(),
            stats.n_docs,
            stats.n_stored,
            stats.dims,
            (stats.index_bytes as f64) / 1024.0,
            k,
            recall
        );
    }

    Ok(())
}
