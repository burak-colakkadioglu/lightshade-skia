use crate::cpu::{simd_level, SimdLevel};
use crate::{BlendMode, Mask, PixmapMut, PixmapPaint, PixmapRef, PremultipliedColorU8, Transform};

#[inline(always)]
fn div255_u16(v: u16) -> u16 {
    let t = v + 128;
    (t + (t >> 8)) >> 8
}

#[inline(always)]
fn blend_src_over_pixel(s: PremultipliedColorU8, d: PremultipliedColorU8) -> PremultipliedColorU8 {
    let sa = s.alpha();
    if sa == 0 {
        return d;
    }
    if sa == 255 {
        return s;
    }
    let inv_a = 255u16 - sa as u16;
    let r = (s.red() as u16 + div255_u16(d.red() as u16 * inv_a)).min(255) as u8;
    let g = (s.green() as u16 + div255_u16(d.green() as u16 * inv_a)).min(255) as u8;
    let b = (s.blue() as u16 + div255_u16(d.blue() as u16 * inv_a)).min(255) as u8;
    let a = (sa as u16 + div255_u16(d.alpha() as u16 * inv_a)).min(255) as u8;
    PremultipliedColorU8::from_rgba_unchecked(r, g, b, a)
}

#[inline(always)]
fn blend_src_over_pixel_cov(
    s: PremultipliedColorU8,
    d: PremultipliedColorU8,
    cov: u16,
) -> PremultipliedColorU8 {
    if cov == 0 || s.alpha() == 0 {
        return d;
    }
    let sr = div255_u16(s.red() as u16 * cov);
    let sg = div255_u16(s.green() as u16 * cov);
    let sb = div255_u16(s.blue() as u16 * cov);
    let sa = div255_u16(s.alpha() as u16 * cov);
    let inv_a = 255u16 - sa;
    let r = (sr + div255_u16(d.red() as u16 * inv_a)).min(255) as u8;
    let g = (sg + div255_u16(d.green() as u16 * inv_a)).min(255) as u8;
    let b = (sb + div255_u16(d.blue() as u16 * inv_a)).min(255) as u8;
    let a = (sa + div255_u16(d.alpha() as u16 * inv_a)).min(255) as u8;
    PremultipliedColorU8::from_rgba_unchecked(r, g, b, a)
}

#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn src_over_row_avx2(src: &[PremultipliedColorU8], dst: &mut [PremultipliedColorU8]) {
    use core::arch::x86_64::*;

    let len = src.len();
    let mut i = 0;
    let zero = _mm256_setzero_si256();
    let v255 = _mm256_set1_epi16(255);
    let v128 = _mm256_set1_epi16(128);
    let alpha_mask = _mm256_set1_epi32(0xFF00_0000u32 as i32);

    while i + 8 <= len {
        let sp = src.as_ptr().add(i) as *const __m256i;
        let dp = dst.as_mut_ptr().add(i) as *mut __m256i;
        let sv = _mm256_loadu_si256(sp);

        if _mm256_testz_si256(sv, sv) != 0 {
            i += 8;
            continue;
        }

        let sa_bytes = _mm256_and_si256(sv, alpha_mask);
        if _mm256_movemask_epi8(_mm256_cmpeq_epi8(sa_bytes, alpha_mask)) == -1 {
            _mm256_storeu_si256(dp, sv);
            i += 8;
            continue;
        }

        let dv = _mm256_loadu_si256(dp);

        let s_lo = _mm256_unpacklo_epi8(sv, zero);
        let s_hi = _mm256_unpackhi_epi8(sv, zero);
        let d_lo = _mm256_unpacklo_epi8(dv, zero);
        let d_hi = _mm256_unpackhi_epi8(dv, zero);

        let sa_lo = _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(s_lo, 0xFF), 0xFF);
        let sa_hi = _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(s_hi, 0xFF), 0xFF);

        let inv_lo = _mm256_sub_epi16(v255, sa_lo);
        let inv_hi = _mm256_sub_epi16(v255, sa_hi);

        let p_lo = _mm256_add_epi16(_mm256_mullo_epi16(d_lo, inv_lo), v128);
        let p_hi = _mm256_add_epi16(_mm256_mullo_epi16(d_hi, inv_hi), v128);

        let d_scaled_lo = _mm256_srli_epi16(_mm256_add_epi16(p_lo, _mm256_srli_epi16(p_lo, 8)), 8);
        let d_scaled_hi = _mm256_srli_epi16(_mm256_add_epi16(p_hi, _mm256_srli_epi16(p_hi, 8)), 8);

        let out_lo = _mm256_add_epi16(s_lo, d_scaled_lo);
        let out_hi = _mm256_add_epi16(s_hi, d_scaled_hi);

        let out = _mm256_packus_epi16(out_lo, out_hi);
        _mm256_storeu_si256(dp, out);
        i += 8;
    }

    while i < len {
        *dst.get_unchecked_mut(i) = blend_src_over_pixel(*src.get_unchecked(i), *dst.get_unchecked(i));
        i += 1;
    }
}

#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn src_over_row_opacity_avx2(
    src: &[PremultipliedColorU8],
    dst: &mut [PremultipliedColorU8],
    op_u16: u16,
) {
    use core::arch::x86_64::*;

    let len = src.len();
    let mut i = 0;
    let zero = _mm256_setzero_si256();
    let v255 = _mm256_set1_epi16(255);
    let v128 = _mm256_set1_epi16(128);
    let vop = _mm256_set1_epi16(op_u16 as i16);

    while i + 8 <= len {
        let sp = src.as_ptr().add(i) as *const __m256i;
        let dp = dst.as_mut_ptr().add(i) as *mut __m256i;
        let sv = _mm256_loadu_si256(sp);

        if _mm256_testz_si256(sv, sv) != 0 {
            i += 8;
            continue;
        }

        let dv = _mm256_loadu_si256(dp);

        let s_lo_raw = _mm256_unpacklo_epi8(sv, zero);
        let s_hi_raw = _mm256_unpackhi_epi8(sv, zero);

        let sp_lo = _mm256_add_epi16(_mm256_mullo_epi16(s_lo_raw, vop), v128);
        let sp_hi = _mm256_add_epi16(_mm256_mullo_epi16(s_hi_raw, vop), v128);
        let s_lo = _mm256_srli_epi16(_mm256_add_epi16(sp_lo, _mm256_srli_epi16(sp_lo, 8)), 8);
        let s_hi = _mm256_srli_epi16(_mm256_add_epi16(sp_hi, _mm256_srli_epi16(sp_hi, 8)), 8);

        let d_lo = _mm256_unpacklo_epi8(dv, zero);
        let d_hi = _mm256_unpackhi_epi8(dv, zero);

        let sa_lo = _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(s_lo, 0xFF), 0xFF);
        let sa_hi = _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(s_hi, 0xFF), 0xFF);

        let inv_lo = _mm256_sub_epi16(v255, sa_lo);
        let inv_hi = _mm256_sub_epi16(v255, sa_hi);

        let p_lo = _mm256_add_epi16(_mm256_mullo_epi16(d_lo, inv_lo), v128);
        let p_hi = _mm256_add_epi16(_mm256_mullo_epi16(d_hi, inv_hi), v128);

        let d_scaled_lo = _mm256_srli_epi16(_mm256_add_epi16(p_lo, _mm256_srli_epi16(p_lo, 8)), 8);
        let d_scaled_hi = _mm256_srli_epi16(_mm256_add_epi16(p_hi, _mm256_srli_epi16(p_hi, 8)), 8);

        let out_lo = _mm256_add_epi16(s_lo, d_scaled_lo);
        let out_hi = _mm256_add_epi16(s_hi, d_scaled_hi);

        let out = _mm256_packus_epi16(out_lo, out_hi);
        _mm256_storeu_si256(dp, out);
        i += 8;
    }

    while i < len {
        *dst.get_unchecked_mut(i) =
            blend_src_over_pixel_cov(*src.get_unchecked(i), *dst.get_unchecked(i), op_u16);
        i += 1;
    }
}

fn src_over_row_scalar(src: &[PremultipliedColorU8], dst: &mut [PremultipliedColorU8]) {
    for (&s, d) in src.iter().zip(dst.iter_mut()) {
        *d = blend_src_over_pixel(s, *d);
    }
}

fn src_over_row_opacity_scalar(
    src: &[PremultipliedColorU8],
    dst: &mut [PremultipliedColorU8],
    op_u16: u16,
) {
    for (&s, d) in src.iter().zip(dst.iter_mut()) {
        *d = blend_src_over_pixel_cov(s, *d, op_u16);
    }
}

pub fn try_draw_pixmap_fast(
    dst: &mut PixmapMut,
    x: i32,
    y: i32,
    src: PixmapRef,
    paint: &PixmapPaint,
    transform: Transform,
    mask: Option<&Mask>,
) -> bool {
    if transform.sx != 1.0
        || transform.sy != 1.0
        || transform.kx != 0.0
        || transform.ky != 0.0
        || !transform.tx.is_finite()
        || !transform.ty.is_finite()
        || transform.tx != (transform.tx as i32 as f32)
        || transform.ty != (transform.ty as i32 as f32)
    {
        return false;
    }

    if !matches!(paint.blend_mode, BlendMode::Source | BlendMode::SourceOver) {
        return false;
    }

    if !paint.opacity.is_finite() || paint.opacity < 0.0 {
        return false;
    }

    if let Some(m) = mask {
        if m.size() != dst.size() {
            log::warn!("Pixmap and Mask are expected to have the same size");
            return true;
        }
        if paint.blend_mode == BlendMode::Source {
            return false;
        }
    }

    let opacity = paint.opacity.min(1.0);
    let op_u16 = (opacity * 255.0 + 0.5) as u16;

    if paint.blend_mode == BlendMode::SourceOver && op_u16 == 0 {
        return true;
    }

    let dst_w = dst.width() as i64;
    let dst_h = dst.height() as i64;
    let src_w = src.width() as i64;
    let src_h = src.height() as i64;

    let dx0 = x as i64 + transform.tx as i32 as i64;
    let dy0 = y as i64 + transform.ty as i32 as i64;

    let clip_x0 = dx0.max(0);
    let clip_y0 = dy0.max(0);
    let clip_x1 = (dx0 + src_w).min(dst_w);
    let clip_y1 = (dy0 + src_h).min(dst_h);

    if clip_x0 >= clip_x1 || clip_y0 >= clip_y1 {
        return true;
    }

    let copy_w = (clip_x1 - clip_x0) as usize;
    let copy_h = (clip_y1 - clip_y0) as usize;
    let sx0 = (clip_x0 - dx0) as usize;
    let sy0 = (clip_y0 - dy0) as usize;
    let ux0 = clip_x0 as usize;
    let uy0 = clip_y0 as usize;
    let src_stride = src.width() as usize;
    let dst_stride = dst.width() as usize;

    let src_pixels = src.pixels();
    let dst_pixels = dst.pixels_mut();

    if paint.blend_mode == BlendMode::Source && mask.is_none() {
        if op_u16 == 255 {
            for row in 0..copy_h {
                let s_off = (sy0 + row) * src_stride + sx0;
                let d_off = (uy0 + row) * dst_stride + ux0;
                dst_pixels[d_off..d_off + copy_w]
                    .copy_from_slice(&src_pixels[s_off..s_off + copy_w]);
            }
            return true;
        }
        if op_u16 == 0 {
            for row in 0..copy_h {
                let d_off = (uy0 + row) * dst_stride + ux0;
                dst_pixels[d_off..d_off + copy_w].fill(PremultipliedColorU8::TRANSPARENT);
            }
            return true;
        }
        for row in 0..copy_h {
            let s_off = (sy0 + row) * src_stride + sx0;
            let d_off = (uy0 + row) * dst_stride + ux0;
            for (&s, d) in src_pixels[s_off..s_off + copy_w]
                .iter()
                .zip(dst_pixels[d_off..d_off + copy_w].iter_mut())
            {
                *d = PremultipliedColorU8::from_rgba_unchecked(
                    div255_u16(s.red() as u16 * op_u16) as u8,
                    div255_u16(s.green() as u16 * op_u16) as u8,
                    div255_u16(s.blue() as u16 * op_u16) as u8,
                    div255_u16(s.alpha() as u16 * op_u16) as u8,
                );
            }
        }
        return true;
    }

    if let Some(m) = mask {
        let mask_data = m.data();
        for row in 0..copy_h {
            let s_off = (sy0 + row) * src_stride + sx0;
            let d_off = (uy0 + row) * dst_stride + ux0;
            let s_row = &src_pixels[s_off..s_off + copy_w];
            let d_row = &mut dst_pixels[d_off..d_off + copy_w];
            let m_row = &mask_data[d_off..d_off + copy_w];
            if op_u16 == 255 {
                for i in 0..copy_w {
                    let ma = m_row[i] as u16;
                    if ma == 0 {
                        continue;
                    }
                    d_row[i] = if ma == 255 {
                        blend_src_over_pixel(s_row[i], d_row[i])
                    } else {
                        blend_src_over_pixel_cov(s_row[i], d_row[i], ma)
                    };
                }
            } else {
                for i in 0..copy_w {
                    let ma = m_row[i] as u16;
                    if ma == 0 {
                        continue;
                    }
                    let cov = div255_u16(op_u16 * ma);
                    d_row[i] = blend_src_over_pixel_cov(s_row[i], d_row[i], cov);
                }
            }
        }
        return true;
    }

    let use_avx2 = matches!(simd_level(), SimdLevel::Avx2 | SimdLevel::Avx512);
    let run_strip = |dst_strip: &mut [PremultipliedColorU8], ry0: usize, ry1: usize| {
        for row in ry0..ry1 {
            let s_off = (sy0 + row) * src_stride + sx0;
            let d_off = (row - ry0) * dst_stride + ux0;
            let s_row = &src_pixels[s_off..s_off + copy_w];
            let d_row = &mut dst_strip[d_off..d_off + copy_w];
            if op_u16 == 255 {
                #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
                if use_avx2 {
                    unsafe {
                        src_over_row_avx2(s_row, d_row);
                    }
                    continue;
                }
                src_over_row_scalar(s_row, d_row);
            } else {
                #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
                if use_avx2 {
                    unsafe {
                        src_over_row_opacity_avx2(s_row, d_row, op_u16);
                    }
                    continue;
                }
                src_over_row_opacity_scalar(s_row, d_row, op_u16);
            }
        }
    };

    #[cfg(feature = "parallel")]
    if copy_h >= 64 && copy_w * copy_h >= 260_000 && crate::parallel::max_threads() > 1 {
        let dst_addr = dst_pixels.as_mut_ptr() as usize;
        crate::parallel::parallel_rows(copy_h, 16, |ry0, ry1| {
            let start = (uy0 + ry0) * dst_stride;
            let len = (ry1 - ry0) * dst_stride;
            let strip = unsafe {
                core::slice::from_raw_parts_mut(
                    (dst_addr as *mut PremultipliedColorU8).add(start),
                    len,
                )
            };
            run_strip(strip, ry0, ry1);
        });
        let _ = use_avx2;
        return true;
    }

    let start = uy0 * dst_stride;
    run_strip(&mut dst_pixels[start..start + copy_h * dst_stride], 0, copy_h);
    let _ = use_avx2;
    true
}
