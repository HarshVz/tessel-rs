//! Vector math kernels: explicit SIMD `f32` (AVX-512F / AVX2+FMA with 4 accumulators),
//! overflow-safe packed integer `u8×i16→i32` (AVX-512BW / AVX2), and scalar fallbacks.

/// Normalize `vec` in-place to unit L2 length. Leaves near-zero vectors unchanged.
pub fn l2_normalize_in_place(vec: &mut [f32]) {
    let sum = dot_f32(vec, vec);
    if sum > 1e-24 {
        let inv = 1.0 / sum.sqrt();
        for x in vec.iter_mut() {
            *x *= inv;
        }
    }
}

/// 4-way unrolled scalar `f32` dot product (fallback and reference for microbench/tests).
#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;

    let mut i = 0;
    let limit = n & !3;
    while i < limit {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }

    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();

    let mut i = 0;
    let limit64 = n & !63;
    while i < limit64 {
        let a0 = _mm512_loadu_ps(ap.add(i));
        let b0 = _mm512_loadu_ps(bp.add(i));
        acc0 = _mm512_fmadd_ps(a0, b0, acc0);

        let a1 = _mm512_loadu_ps(ap.add(i + 16));
        let b1 = _mm512_loadu_ps(bp.add(i + 16));
        acc1 = _mm512_fmadd_ps(a1, b1, acc1);

        let a2 = _mm512_loadu_ps(ap.add(i + 32));
        let b2 = _mm512_loadu_ps(bp.add(i + 32));
        acc2 = _mm512_fmadd_ps(a2, b2, acc2);

        let a3 = _mm512_loadu_ps(ap.add(i + 48));
        let b3 = _mm512_loadu_ps(bp.add(i + 48));
        acc3 = _mm512_fmadd_ps(a3, b3, acc3);

        i += 64;
    }

    let mut acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    let limit16 = n & !15;
    while i < limit16 {
        let av = _mm512_loadu_ps(ap.add(i));
        let bv = _mm512_loadu_ps(bp.add(i));
        acc = _mm512_fmadd_ps(av, bv, acc);
        i += 16;
    }

    let mut sum = _mm512_reduce_add_ps(acc);
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut i = 0;
    let limit32 = n & !31;
    while i < limit32 {
        let a0 = _mm256_loadu_ps(ap.add(i));
        let b0 = _mm256_loadu_ps(bp.add(i));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);

        let a1 = _mm256_loadu_ps(ap.add(i + 8));
        let b1 = _mm256_loadu_ps(bp.add(i + 8));
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);

        let a2 = _mm256_loadu_ps(ap.add(i + 16));
        let b2 = _mm256_loadu_ps(bp.add(i + 16));
        acc2 = _mm256_fmadd_ps(a2, b2, acc2);

        let a3 = _mm256_loadu_ps(ap.add(i + 24));
        let b3 = _mm256_loadu_ps(bp.add(i + 24));
        acc3 = _mm256_fmadd_ps(a3, b3, acc3);

        i += 32;
    }

    let mut acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let limit8 = n & !7;
    while i < limit8 {
        let av = _mm256_loadu_ps(ap.add(i));
        let bv = _mm256_loadu_ps(bp.add(i));
        acc = _mm256_fmadd_ps(av, bv, acc);
        i += 8;
    }

    // Horizontal reduction of 8 f32 lanes
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    let mut sum = _mm_cvtss_f32(s1);

    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

/// Fast explicit SIMD `f32` dot product with runtime AVX-512F / AVX2+FMA dispatch
/// (no `-C target-cpu=native` required) and scalar fallback.
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        return unsafe { dot_f32_avx512(a, b) };
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "avx512f"),
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        return unsafe { dot_f32_avx2(a, b) };
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "avx512f"),
        not(all(target_feature = "avx2", target_feature = "fma"))
    ))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { dot_f32_avx512(a, b) };
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    #[allow(unreachable_code)]
    dot_f32_scalar(a, b)
}

/// Return active `dot_f32` backend name for diagnostics and benchmark logging.
pub fn active_f32_kernel_name() -> &'static str {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        return "avx512f_4acc";
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "avx512f"),
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        return "avx2_fma_4acc";
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "avx512f"),
        not(all(target_feature = "avx2", target_feature = "fma"))
    ))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return "avx512f_4acc";
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return "avx2_fma_4acc";
        }
    }
    #[allow(unreachable_code)]
    "scalar_4acc"
}

/// Precompute `q_scaled[j] = q[j] * dscale[j]` and `bias = dot(q, dmin)` once per query.
#[inline]
pub fn prepare_u8_query(q: &[f32], dmin: &[f32], dscale: &[f32], q_scaled: &mut [f32]) -> f32 {
    let n = q.len();
    let mut bias = 0.0f32;
    for i in 0..n {
        let qv = q[i];
        bias += qv * dmin[i];
        q_scaled[i] = qv * dscale[i];
    }
    bias
}

/// Reference float-cast `u8` dot product (kept for unit-test parity & microbenchmarking).
#[inline]
pub fn dot_u8(q_scaled: &[f32], vec_u8: &[u8]) -> f32 {
    let n = q_scaled.len().min(vec_u8.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;

    let mut i = 0;
    let limit = n & !7;
    while i < limit {
        s0 += q_scaled[i] * (vec_u8[i] as f32);
        s1 += q_scaled[i + 1] * (vec_u8[i + 1] as f32);
        s2 += q_scaled[i + 2] * (vec_u8[i + 2] as f32);
        s3 += q_scaled[i + 3] * (vec_u8[i + 3] as f32);
        s4 += q_scaled[i + 4] * (vec_u8[i + 4] as f32);
        s5 += q_scaled[i + 5] * (vec_u8[i + 5] as f32);
        s6 += q_scaled[i + 6] * (vec_u8[i + 6] as f32);
        s7 += q_scaled[i + 7] * (vec_u8[i + 7] as f32);
        i += 8;
    }

    let mut sum = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    while i < n {
        sum += q_scaled[i] * (vec_u8[i] as f32);
        i += 1;
    }
    sum
}

/// Quantize `q_scaled` once per query into overflow-proof symmetric `i16` weights.
/// Returns `(bias, step)` such that `dot(q, x) ≈ bias + step * dot_u8_i16(w_i16, x_u8)`.
#[inline]
pub fn prepare_u8_query_i16(
    q: &[f32],
    dmin: &[f32],
    dscale: &[f32],
    q_scaled: &mut [f32],
    w_i16: &mut [i16],
) -> (f32, f32) {
    let n = q.len();
    let mut bias = 0.0f32;
    let mut w_abs_max = 0.0f32;
    for i in 0..n {
        let qv = q[i];
        bias += qv * dmin[i];
        let w = qv * dscale[i];
        q_scaled[i] = w;
        let a = w.abs();
        if a > w_abs_max {
            w_abs_max = a;
        }
    }
    if w_abs_max <= 1e-12 {
        for x in w_i16[..n].iter_mut() {
            *x = 0;
        }
        return (bias, 0.0);
    }
    // Guarantee sum_{i=0}^{n-1} (u8_i * |w_i16_i|) <= 2_000_000_000 < i32::MAX
    let q_max = (2_000_000_000usize / (255 * n.max(1))).min(32_767) as f32;
    let step = w_abs_max / q_max;
    let inv_step = 1.0 / step;
    for i in 0..n {
        w_i16[i] = (q_scaled[i] * inv_step).round().clamp(-q_max, q_max) as i16;
    }
    (bias, step)
}

/// Safe scalar 8-wide unrolled `u8 × i16 -> i32` dot product (zero `unsafe`).
#[inline]
pub fn dot_u8_i16_scalar(w_i16: &[i16], vec_u8: &[u8]) -> i32 {
    let n = w_i16.len().min(vec_u8.len());
    let mut s0 = 0i32;
    let mut s1 = 0i32;
    let mut s2 = 0i32;
    let mut s3 = 0i32;
    let mut s4 = 0i32;
    let mut s5 = 0i32;
    let mut s6 = 0i32;
    let mut s7 = 0i32;

    let mut i = 0;
    let limit = n & !7;
    while i < limit {
        s0 += (vec_u8[i] as i32) * (w_i16[i] as i32);
        s1 += (vec_u8[i + 1] as i32) * (w_i16[i + 1] as i32);
        s2 += (vec_u8[i + 2] as i32) * (w_i16[i + 2] as i32);
        s3 += (vec_u8[i + 3] as i32) * (w_i16[i + 3] as i32);
        s4 += (vec_u8[i + 4] as i32) * (w_i16[i + 4] as i32);
        s5 += (vec_u8[i + 5] as i32) * (w_i16[i + 5] as i32);
        s6 += (vec_u8[i + 6] as i32) * (w_i16[i + 6] as i32);
        s7 += (vec_u8[i + 7] as i32) * (w_i16[i + 7] as i32);
        i += 8;
    }

    let mut sum = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    while i < n {
        sum += (vec_u8[i] as i32) * (w_i16[i] as i32);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw")]
unsafe fn dot_u8_i16_avx512(w_i16: &[i16], vec_u8: &[u8]) -> i32 {
    use std::arch::x86_64::*;
    let n = w_i16.len().min(vec_u8.len());
    let mut acc = _mm512_setzero_si512();
    let mut i = 0;
    let limit = n & !31;
    let w_ptr = w_i16.as_ptr();
    let v_ptr = vec_u8.as_ptr();
    while i < limit {
        let v8 = _mm256_loadu_si256(v_ptr.add(i) as *const __m256i);
        let v16 = _mm512_cvtepu8_epi16(v8);
        let w16 = _mm512_loadu_si512(w_ptr.add(i) as *const __m512i);
        let prod = _mm512_madd_epi16(v16, w16);
        acc = _mm512_add_epi32(acc, prod);
        i += 32;
    }
    let mut sum = _mm512_reduce_add_epi32(acc);
    while i < n {
        sum += (*v_ptr.add(i) as i32) * (*w_ptr.add(i) as i32);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_u8_i16_avx2(w_i16: &[i16], vec_u8: &[u8]) -> i32 {
    use std::arch::x86_64::*;
    let n = w_i16.len().min(vec_u8.len());
    let mut acc = _mm256_setzero_si256();
    let mut i = 0;
    let limit = n & !15;
    let w_ptr = w_i16.as_ptr();
    let v_ptr = vec_u8.as_ptr();
    while i < limit {
        let v8 = _mm_loadu_si128(v_ptr.add(i) as *const __m128i);
        let v16 = _mm256_cvtepu8_epi16(v8);
        let w16 = _mm256_loadu_si256(w_ptr.add(i) as *const __m256i);
        let prod = _mm256_madd_epi16(v16, w16);
        acc = _mm256_add_epi32(acc, prod);
        i += 16;
    }
    let hi = _mm256_extracti128_si256(acc, 1);
    let lo = _mm256_castsi256_si128(acc);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0b10_11_00_01));
    let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b01_00_11_10));
    let mut sum = _mm_cvtsi128_si32(s1);
    while i < n {
        sum += (*v_ptr.add(i) as i32) * (*w_ptr.add(i) as i32);
        i += 1;
    }
    sum
}

/// Fast packed integer `u8 × i16 -> i32` dot product with runtime AVX-512BW / AVX2 dispatch.
#[inline]
pub fn dot_u8_i16(w_i16: &[i16], vec_u8: &[u8]) -> i32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    {
        return unsafe { dot_u8_i16_avx512(w_i16, vec_u8) };
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "avx512bw"),
        target_feature = "avx2"
    ))]
    {
        return unsafe { dot_u8_i16_avx2(w_i16, vec_u8) };
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "avx512bw"),
        not(target_feature = "avx2")
    ))]
    {
        if std::arch::is_x86_feature_detected!("avx512bw") {
            return unsafe { dot_u8_i16_avx512(w_i16, vec_u8) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { dot_u8_i16_avx2(w_i16, vec_u8) };
        }
    }
    #[allow(unreachable_code)]
    dot_u8_i16_scalar(w_i16, vec_u8)
}

/// Return active `dot_u8_i16` backend name for diagnostics and benchmark logging.
pub fn active_u8_kernel_name() -> &'static str {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    {
        return "avx512bw_i16_madd";
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "avx512bw"),
        target_feature = "avx2"
    ))]
    {
        return "avx2_i16_madd";
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "avx512bw"),
        not(target_feature = "avx2")
    ))]
    {
        if std::arch::is_x86_feature_detected!("avx512bw") {
            return "avx512bw_i16_madd";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "avx2_i16_madd";
        }
    }
    #[allow(unreachable_code)]
    "scalar_i16"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_simd_matches_scalar_various_lengths() {
        for &d in &[1usize, 7, 15, 33, 63, 64, 100, 128, 131] {
            let mut a: Vec<f32> = (0..d).map(|i| (i as f32 * 0.43 + 0.1).sin()).collect();
            let mut b: Vec<f32> = (0..d).map(|i| (i as f32 * 0.71 - 0.3).cos()).collect();
            let naive: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let simd = dot_f32(&a, &b);
            let scalar = dot_f32_scalar(&a, &b);
            assert!(
                (simd - naive).abs() < 1e-5,
                "D={d} raw: simd={simd} naive={naive} diff={}",
                (simd - naive).abs()
            );
            assert!(
                (scalar - naive).abs() < 1e-5,
                "D={d} scalar: scalar={scalar} naive={naive}"
            );

            // L2-normalized check
            l2_normalize_in_place(&mut a);
            l2_normalize_in_place(&mut b);
            let naive_n: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let simd_n = dot_f32(&a, &b);
            assert!(
                (simd_n - naive_n).abs() < 1e-5,
                "D={d} normalized: simd={simd_n} naive={naive_n}"
            );
        }
    }

    #[test]
    fn u8_i16_matches_scalar_and_ref_f32() {
        let d = 128usize;
        let q: Vec<f32> = (0..d).map(|i| (i as f32 * 0.37).sin()).collect();
        let dmin: Vec<f32> = (0..d).map(|i| -0.25 + (i as f32) * 0.001).collect();
        let dscale: Vec<f32> = (0..d).map(|i| 0.002 + (i % 7) as f32 * 0.0003).collect();
        let x_u8: Vec<u8> = (0..d).map(|i| ((i * 37 + 13) % 256) as u8).collect();

        let mut q_scaled = vec![0.0f32; d];
        let mut w_i16 = vec![0i16; d];
        let (bias, step) = prepare_u8_query_i16(&q, &dmin, &dscale, &mut q_scaled, &mut w_i16);
        let ref_score = dot_u8(&q_scaled, &x_u8) + bias;
        let scalar_i32 = dot_u8_i16_scalar(&w_i16, &x_u8);
        let simd_i32 = dot_u8_i16(&w_i16, &x_u8);
        assert_eq!(
            simd_i32, scalar_i32,
            "SIMD and scalar i32 must be bit-identical"
        );
        let simd_score = (simd_i32 as f32) * step + bias;
        let err = (simd_score - ref_score).abs();
        assert!(err < 1e-3, "u8_i16 vs ref float-cast diff too large: {err}");
    }
}
