#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
use crate::cpu::{simd_level, SimdLevel};
use crate::PremultipliedColorU8;

#[inline(always)]
pub fn div255_lowp(v: u16) -> u16 {
    (v + 255) >> 8
}

#[inline(always)]
pub fn scale_color(c: PremultipliedColorU8, cov: u16) -> PremultipliedColorU8 {
    PremultipliedColorU8::from_rgba_unchecked(
        div255_lowp(c.red() as u16 * cov) as u8,
        div255_lowp(c.green() as u16 * cov) as u8,
        div255_lowp(c.blue() as u16 * cov) as u8,
        div255_lowp(c.alpha() as u16 * cov) as u8,
    )
}

#[inline(always)]
pub fn blend_solid_src_over_pixel(
    s: PremultipliedColorU8,
    d: PremultipliedColorU8,
) -> PremultipliedColorU8 {
    let inv_a = 255u16 - s.alpha() as u16;
    PremultipliedColorU8::from_rgba_unchecked(
        (s.red() as u16 + div255_lowp(d.red() as u16 * inv_a)) as u8,
        (s.green() as u16 + div255_lowp(d.green() as u16 * inv_a)) as u8,
        (s.blue() as u16 + div255_lowp(d.blue() as u16 * inv_a)) as u8,
        (s.alpha() as u16 + div255_lowp(d.alpha() as u16 * inv_a)) as u8,
    )
}

#[inline(always)]
pub fn blend_solid_lerp_pixel(
    s: PremultipliedColorU8,
    d: PremultipliedColorU8,
    t: u16,
) -> PremultipliedColorU8 {
    let inv_t = 255u16 - t;
    PremultipliedColorU8::from_rgba_unchecked(
        div255_lowp(d.red() as u16 * inv_t + s.red() as u16 * t) as u8,
        div255_lowp(d.green() as u16 * inv_t + s.green() as u16 * t) as u8,
        div255_lowp(d.blue() as u16 * inv_t + s.blue() as u16 * t) as u8,
        div255_lowp(d.alpha() as u16 * inv_t + s.alpha() as u16 * t) as u8,
    )
}

#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn solid_src_over_span_avx2(dst: &mut [PremultipliedColorU8], s: PremultipliedColorU8) {
    use core::arch::x86_64::*;

    let len = dst.len();
    let mut i = 0;
    let zero = _mm256_setzero_si256();
    let v255 = _mm256_set1_epi16(255);
    let inv_a = _mm256_set1_epi16((255u16 - s.alpha() as u16) as i16);
    let sv_u32 = bytemuck::cast::<PremultipliedColorU8, i32>(s);
    let sv_bytes = _mm256_set1_epi32(sv_u32);
    let sv16 = _mm256_unpacklo_epi8(sv_bytes, zero);

    while i + 8 <= len {
        let dp = dst.as_mut_ptr().add(i) as *mut __m256i;
        let dv = _mm256_loadu_si256(dp);
        let d_lo = _mm256_unpacklo_epi8(dv, zero);
        let d_hi = _mm256_unpackhi_epi8(dv, zero);

        let scaled_lo = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(d_lo, inv_a), v255), 8);
        let scaled_hi = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(d_hi, inv_a), v255), 8);

        let out_lo = _mm256_add_epi16(sv16, scaled_lo);
        let out_hi = _mm256_add_epi16(sv16, scaled_hi);

        _mm256_storeu_si256(dp, _mm256_packus_epi16(out_lo, out_hi));
        i += 8;
    }

    while i < len {
        let d = dst.get_unchecked_mut(i);
        *d = blend_solid_src_over_pixel(s, *d);
        i += 1;
    }
}

#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn solid_lerp_span_avx2(
    dst: &mut [PremultipliedColorU8],
    s: PremultipliedColorU8,
    t: u16,
) {
    use core::arch::x86_64::*;

    let len = dst.len();
    let mut i = 0;
    let zero = _mm256_setzero_si256();
    let v255 = _mm256_set1_epi16(255);
    let inv_t = _mm256_set1_epi16((255u16 - t) as i16);
    let vt = _mm256_set1_epi16(t as i16);
    let sv_u32 = bytemuck::cast::<PremultipliedColorU8, i32>(s);
    let sv_bytes = _mm256_set1_epi32(sv_u32);
    let sv_scaled = _mm256_mullo_epi16(_mm256_unpacklo_epi8(sv_bytes, zero), vt);
    let sv_plus_255 = _mm256_add_epi16(sv_scaled, v255);

    while i + 8 <= len {
        let dp = dst.as_mut_ptr().add(i) as *mut __m256i;
        let dv = _mm256_loadu_si256(dp);
        let d_lo = _mm256_unpacklo_epi8(dv, zero);
        let d_hi = _mm256_unpackhi_epi8(dv, zero);

        let out_lo = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(d_lo, inv_t), sv_plus_255), 8);
        let out_hi = _mm256_srli_epi16(_mm256_add_epi16(_mm256_mullo_epi16(d_hi, inv_t), sv_plus_255), 8);

        _mm256_storeu_si256(dp, _mm256_packus_epi16(out_lo, out_hi));
        i += 8;
    }

    while i < len {
        let d = dst.get_unchecked_mut(i);
        *d = blend_solid_lerp_pixel(s, *d, t);
        i += 1;
    }
}

#[inline(always)]
pub fn solid_src_over_span(dst: &mut [PremultipliedColorU8], s: PremultipliedColorU8) {
    let sa = s.alpha();
    if sa == 0 {
        return;
    }
    if sa == 255 {
        dst.fill(s);
        return;
    }
    if dst.len() == 1 {
        dst[0] = blend_solid_src_over_pixel(s, dst[0]);
        return;
    }
    #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
    if dst.len() >= 8 && matches!(simd_level(), SimdLevel::Avx2 | SimdLevel::Avx512) {
        unsafe {
            solid_src_over_span_avx2(dst, s);
        }
        return;
    }
    for d in dst.iter_mut() {
        *d = blend_solid_src_over_pixel(s, *d);
    }
}

#[inline(always)]
pub fn solid_lerp_span(dst: &mut [PremultipliedColorU8], s: PremultipliedColorU8, t: u16) {
    if t == 0 {
        return;
    }
    if t == 255 {
        dst.fill(s);
        return;
    }
    if dst.len() == 1 {
        dst[0] = blend_solid_lerp_pixel(s, dst[0], t);
        return;
    }
    #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
    if dst.len() >= 8 && matches!(simd_level(), SimdLevel::Avx2 | SimdLevel::Avx512) {
        unsafe {
            solid_lerp_span_avx2(dst, s, t);
        }
        return;
    }
    for d in dst.iter_mut() {
        *d = blend_solid_lerp_pixel(s, *d, t);
    }
}

#[inline(always)]
pub fn mask_lerp_span(dst: &mut [u8], cov: u16) {
    if cov == 0 {
        return;
    }
    if cov == 255 {
        dst.fill(255);
        return;
    }
    let inv_c = 255u16 - cov;
    let src_term = 255u16 * cov + 255;
    for d in dst.iter_mut() {
        *d = ((*d as u16 * inv_c + src_term) >> 8) as u8;
    }
}
