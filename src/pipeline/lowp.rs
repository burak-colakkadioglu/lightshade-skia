pub const STAGE_WIDTH: usize = 16;

pub mod baseline {
    pub use super::STAGE_WIDTH;
    pub use crate::wide::{f32x16, f32x8, u16x16};

    macro_rules! simd_fn {
        ($vis:vis fn $name:ident ($($args:tt)*) $(-> $ret:ty)? $body:block) => {
            $vis fn $name($($args)*) $(-> $ret)? $body
        };
    }

    macro_rules! simd_inline_fn {
        ($vis:vis fn $name:ident ($($args:tt)*) $(-> $ret:ty)? $body:block) => {
            #[inline(always)]
            $vis fn $name($($args)*) $(-> $ret)? $body
        };
    }

    macro_rules! simd_noinline_fn {
        ($vis:vis fn $name:ident ($($args:tt)*) $(-> $ret:ty)? $body:block) => {
            #[inline(never)]
            $vis fn $name($($args)*) $(-> $ret)? $body
        };
    }

    pub(self) use simd_fn;
    pub(self) use simd_inline_fn;
    pub(self) use simd_noinline_fn;

    #[inline(always)]
    pub(self) fn load_8888_tier(
        data: &[crate::PremultipliedColorU8; STAGE_WIDTH],
        r: &mut u16x16,
        g: &mut u16x16,
        b: &mut u16x16,
        a: &mut u16x16,
    ) {
        *r = u16x16([
            data[0].red() as u16, data[1].red() as u16, data[2].red() as u16, data[3].red() as u16,
            data[4].red() as u16, data[5].red() as u16, data[6].red() as u16, data[7].red() as u16,
            data[8].red() as u16, data[9].red() as u16, data[10].red() as u16, data[11].red() as u16,
            data[12].red() as u16, data[13].red() as u16, data[14].red() as u16, data[15].red() as u16,
        ]);
        *g = u16x16([
            data[0].green() as u16, data[1].green() as u16, data[2].green() as u16, data[3].green() as u16,
            data[4].green() as u16, data[5].green() as u16, data[6].green() as u16, data[7].green() as u16,
            data[8].green() as u16, data[9].green() as u16, data[10].green() as u16, data[11].green() as u16,
            data[12].green() as u16, data[13].green() as u16, data[14].green() as u16, data[15].green() as u16,
        ]);
        *b = u16x16([
            data[0].blue() as u16, data[1].blue() as u16, data[2].blue() as u16, data[3].blue() as u16,
            data[4].blue() as u16, data[5].blue() as u16, data[6].blue() as u16, data[7].blue() as u16,
            data[8].blue() as u16, data[9].blue() as u16, data[10].blue() as u16, data[11].blue() as u16,
            data[12].blue() as u16, data[13].blue() as u16, data[14].blue() as u16, data[15].blue() as u16,
        ]);
        *a = u16x16([
            data[0].alpha() as u16, data[1].alpha() as u16, data[2].alpha() as u16, data[3].alpha() as u16,
            data[4].alpha() as u16, data[5].alpha() as u16, data[6].alpha() as u16, data[7].alpha() as u16,
            data[8].alpha() as u16, data[9].alpha() as u16, data[10].alpha() as u16, data[11].alpha() as u16,
            data[12].alpha() as u16, data[13].alpha() as u16, data[14].alpha() as u16, data[15].alpha() as u16,
        ]);
    }

    #[inline(always)]
    pub(self) fn store_8888_tier(
        r: &u16x16,
        g: &u16x16,
        b: &u16x16,
        a: &u16x16,
        data: &mut [crate::PremultipliedColorU8; STAGE_WIDTH],
    ) {
        let r = r.as_slice();
        let g = g.as_slice();
        let b = b.as_slice();
        let a = a.as_slice();
        for i in 0..STAGE_WIDTH {
            data[i] = crate::PremultipliedColorU8::from_rgba_unchecked(
                r[i] as u8, g[i] as u8, b[i] as u8, a[i] as u8,
            );
        }
    }

    pub type StageFn = fn(p: &mut Pipeline);

    #[rustfmt::skip]
    mod imp {
        include!("lowp_impl.rs");
    }
    pub use imp::*;
}

#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn load_8888_avx2_impl(
    data: &[crate::PremultipliedColorU8; STAGE_WIDTH],
    r: &mut crate::wide::u16x16,
    g: &mut crate::wide::u16x16,
    b: &mut crate::wide::u16x16,
    a: &mut crate::wide::u16x16,
) {
    use core::arch::x86_64::*;

    let ptr = data.as_ptr() as *const __m256i;
    let p0 = _mm256_loadu_si256(ptr);
    let p1 = _mm256_loadu_si256(ptr.add(1));

    let mask = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
    );
    let s0 = _mm256_shuffle_epi8(p0, mask);
    let s1 = _mm256_shuffle_epi8(p1, mask);

    let u0 = _mm256_permute2x128_si256(s0, s1, 0x20);
    let u1 = _mm256_permute2x128_si256(s0, s1, 0x31);

    let rg = _mm256_unpacklo_epi32(u0, u1);
    let ba = _mm256_unpackhi_epi32(u0, u1);

    let rg_lanes = _mm256_permute4x64_epi64(rg, 0b11_01_10_00);
    let ba_lanes = _mm256_permute4x64_epi64(ba, 0b11_01_10_00);

    r.0 = bytemuck::cast(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(rg_lanes)));
    g.0 = bytemuck::cast(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(rg_lanes, 1)));
    b.0 = bytemuck::cast(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(ba_lanes)));
    a.0 = bytemuck::cast(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(ba_lanes, 1)));
}

#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn store_8888_avx2_impl(
    r: &crate::wide::u16x16,
    g: &crate::wide::u16x16,
    b: &crate::wide::u16x16,
    a: &crate::wide::u16x16,
    data: &mut [crate::PremultipliedColorU8; STAGE_WIDTH],
) {
    use core::arch::x86_64::*;

    let vr: __m256i = bytemuck::cast(r.0);
    let vg: __m256i = bytemuck::cast(g.0);
    let vb: __m256i = bytemuck::cast(b.0);
    let va: __m256i = bytemuck::cast(a.0);

    let rg_pack = _mm256_packus_epi16(vr, vg);
    let ba_pack = _mm256_packus_epi16(vb, va);

    let rg_inter = _mm256_unpacklo_epi8(rg_pack, _mm256_srli_si256(rg_pack, 8));
    let ba_inter = _mm256_unpacklo_epi8(ba_pack, _mm256_srli_si256(ba_pack, 8));

    let lo = _mm256_unpacklo_epi16(rg_inter, ba_inter);
    let hi = _mm256_unpackhi_epi16(rg_inter, ba_inter);

    let out0 = _mm256_permute2x128_si256(lo, hi, 0x20);
    let out1 = _mm256_permute2x128_si256(lo, hi, 0x31);

    let ptr = data.as_mut_ptr() as *mut __m256i;
    _mm256_storeu_si256(ptr, out0);
    _mm256_storeu_si256(ptr.add(1), out1);
}

#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
pub mod avx2 {
    pub use super::STAGE_WIDTH;
    pub use crate::wide::avx2::{f32x16, f32x8, u16x16};
    pub(self) use super::load_8888_avx2_impl as load_8888_tier;
    pub(self) use super::store_8888_avx2_impl as store_8888_tier;

    macro_rules! simd_fn {
        ($vis:vis fn $name:ident ($($args:tt)*) $(-> $ret:ty)? $body:block) => {
            #[target_feature(enable = "avx2", enable = "fma")]
            $vis unsafe fn $name($($args)*) $(-> $ret)? $body
        };
    }

    macro_rules! simd_inline_fn {
        ($vis:vis fn $name:ident ($($args:tt)*) $(-> $ret:ty)? $body:block) => {
            #[inline]
            #[target_feature(enable = "avx2", enable = "fma")]
            $vis unsafe fn $name($($args)*) $(-> $ret)? $body
        };
    }

    macro_rules! simd_noinline_fn {
        ($vis:vis fn $name:ident ($($args:tt)*) $(-> $ret:ty)? $body:block) => {
            #[inline(never)]
            #[target_feature(enable = "avx2", enable = "fma")]
            $vis unsafe fn $name($($args)*) $(-> $ret)? $body
        };
    }

    pub(self) use simd_fn;
    pub(self) use simd_inline_fn;
    pub(self) use simd_noinline_fn;

    pub type StageFn = unsafe fn(p: &mut Pipeline);

    #[rustfmt::skip]
    mod imp {
        include!("lowp_impl.rs");
    }
    pub use imp::*;
}

#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
pub mod avx512 {
    pub use super::STAGE_WIDTH;
    pub use crate::wide::avx2::{f32x16, f32x8, u16x16};
    pub(self) use super::load_8888_avx2_impl as load_8888_tier;
    pub(self) use super::store_8888_avx2_impl as store_8888_tier;

    macro_rules! simd_fn {
        ($vis:vis fn $name:ident ($($args:tt)*) $(-> $ret:ty)? $body:block) => {
            #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512dq", enable = "avx2", enable = "fma")]
            $vis unsafe fn $name($($args)*) $(-> $ret)? $body
        };
    }

    macro_rules! simd_inline_fn {
        ($vis:vis fn $name:ident ($($args:tt)*) $(-> $ret:ty)? $body:block) => {
            #[inline]
            #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512dq", enable = "avx2", enable = "fma")]
            $vis unsafe fn $name($($args)*) $(-> $ret)? $body
        };
    }

    macro_rules! simd_noinline_fn {
        ($vis:vis fn $name:ident ($($args:tt)*) $(-> $ret:ty)? $body:block) => {
            #[inline(never)]
            #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512dq", enable = "avx2", enable = "fma")]
            $vis unsafe fn $name($($args)*) $(-> $ret)? $body
        };
    }

    pub(self) use simd_fn;
    pub(self) use simd_inline_fn;
    pub(self) use simd_noinline_fn;

    pub type StageFn = unsafe fn(p: &mut Pipeline);

    #[rustfmt::skip]
    mod imp {
        include!("lowp_impl.rs");
    }
    pub use imp::*;
}
