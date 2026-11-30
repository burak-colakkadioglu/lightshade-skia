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

    pub type StageFn = fn(p: &mut Pipeline);

    #[rustfmt::skip]
    mod imp {
        include!("lowp_impl.rs");
    }
    pub use imp::*;
}

#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
pub mod avx2 {
    pub use super::STAGE_WIDTH;
    pub use crate::wide::avx2::{f32x16, f32x8, u16x16};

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
