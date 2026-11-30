#![allow(non_camel_case_types, dead_code)]

use bytemuck::cast;
use core::arch::x86_64::*;

pub use super::u16x16;

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C, align(32))]
pub struct f32x8(pub [f32; 8]);

unsafe impl bytemuck::Zeroable for f32x8 {}
unsafe impl bytemuck::Pod for f32x8 {}

impl Default for f32x8 {
    #[inline(always)]
    fn default() -> Self {
        Self([0.0; 8])
    }
}

impl f32x8 {
    #[inline(always)]
    pub fn splat(n: f32) -> Self {
        Self([n; 8])
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn floor(self) -> Self {
        let roundtrip = self.trunc_int().to_f32x8();
        roundtrip - roundtrip.cmp_gt(self).blend(Self::splat(1.0), Self::default())
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fract(self) -> Self {
        self - self.floor()
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn normalize(self) -> Self {
        self.max(Self::default()).min(Self::splat(1.0))
    }

    #[inline(always)]
    pub fn to_i32x8_bitcast(self) -> i32x8 {
        cast(self)
    }

    #[inline(always)]
    pub fn to_u32x8_bitcast(self) -> u32x8 {
        cast(self)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cmp_eq(self, rhs: Self) -> Self {
        cast(_mm256_cmp_ps(cast(self), cast(rhs), _CMP_EQ_OQ))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cmp_ne(self, rhs: Self) -> Self {
        cast(_mm256_cmp_ps(cast(self), cast(rhs), _CMP_NEQ_UQ))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cmp_ge(self, rhs: Self) -> Self {
        cast(_mm256_cmp_ps(cast(self), cast(rhs), _CMP_GE_OQ))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cmp_gt(self, rhs: Self) -> Self {
        cast(_mm256_cmp_ps(cast(self), cast(rhs), _CMP_GT_OQ))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cmp_le(self, rhs: Self) -> Self {
        cast(_mm256_cmp_ps(cast(self), cast(rhs), _CMP_LE_OQ))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cmp_lt(self, rhs: Self) -> Self {
        cast(_mm256_cmp_ps(cast(self), cast(rhs), _CMP_LT_OQ))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn blend(self, t: Self, f: Self) -> Self {
        cast(_mm256_blendv_ps(cast(f), cast(t), cast(self)))
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        let non_sign_bits = Self::splat(f32::from_bits(i32::MAX as u32));
        self & non_sign_bits
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn max(self, rhs: Self) -> Self {
        cast(_mm256_max_ps(cast(self), cast(rhs)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn min(self, rhs: Self) -> Self {
        cast(_mm256_min_ps(cast(self), cast(rhs)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn is_finite(self) -> Self {
        let shifted_exp_mask = u32x8::splat(0xFF000000);
        let u: u32x8 = cast(self);
        let shift_u = u.shl::<1>();
        let out = !(shift_u & shifted_exp_mask).cmp_eq(shifted_exp_mask);
        cast(out)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn round(self) -> Self {
        cast(_mm256_round_ps(
            cast(self),
            _MM_FROUND_NO_EXC | _MM_FROUND_TO_NEAREST_INT,
        ))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn round_int(self) -> i32x8 {
        cast(_mm256_cvtps_epi32(cast(self)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn trunc_int(self) -> i32x8 {
        cast(_mm256_cvttps_epi32(cast(self)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn recip_fast(self) -> Self {
        cast(_mm256_rcp_ps(cast(self)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn recip_sqrt(self) -> Self {
        cast(_mm256_rsqrt_ps(cast(self)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sqrt(self) -> Self {
        cast(_mm256_sqrt_ps(cast(self)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn powf(self, exp: f32) -> Self {
        let x = self;
        let e = x.to_i32x8_bitcast().to_f32x8() * Self::splat(1.0f32 / ((1 << 23) as f32));
        let m = (x.to_u32x8_bitcast() & u32x8::splat(0x007fffff) | u32x8::splat(0x3f000000))
            .to_f32x8_bitcast();

        let log2_x = e
            - Self::splat(124.225514990)
            - Self::splat(1.498030302) * m
            - Self::splat(1.725879990) / (Self::splat(0.3520887068) + m);

        let x = log2_x * Self::splat(exp);
        let f = x - x.floor();

        let mut a = x + Self::splat(121.274057500);
        a = a - f * Self::splat(1.490129070);
        a += Self::splat(27.728023300) / (Self::splat(4.84252568) - f);
        a *= Self::splat((1 << 23) as f32);

        let inf_bits = Self::splat(f32::INFINITY.to_bits() as f32);

        let x = a
            .max(Self::splat(0.0))
            .min(inf_bits)
            .round_int()
            .to_f32x8_bitcast();

        let skip = self.cmp_eq(Self::splat(0.0)) | self.cmp_eq(Self::splat(1.0));
        skip.blend(self, x)
    }
}

impl From<[f32; 8]> for f32x8 {
    #[inline(always)]
    fn from(v: [f32; 8]) -> Self {
        Self(v)
    }
}

impl From<f32x8> for [f32; 8] {
    #[inline(always)]
    fn from(v: f32x8) -> Self {
        v.0
    }
}

macro_rules! impl_f32x8_binop {
    ($trait:ident, $method:ident, $op:tt) => {
        impl core::ops::$trait for f32x8 {
            type Output = Self;
            #[inline(always)]
            fn $method(self, rhs: Self) -> Self::Output {
                Self([
                    self.0[0] $op rhs.0[0],
                    self.0[1] $op rhs.0[1],
                    self.0[2] $op rhs.0[2],
                    self.0[3] $op rhs.0[3],
                    self.0[4] $op rhs.0[4],
                    self.0[5] $op rhs.0[5],
                    self.0[6] $op rhs.0[6],
                    self.0[7] $op rhs.0[7],
                ])
            }
        }
    };
}

impl_f32x8_binop!(Add, add, +);
impl_f32x8_binop!(Sub, sub, -);
impl_f32x8_binop!(Mul, mul, *);
impl_f32x8_binop!(Div, div, /);

impl core::ops::AddAssign for f32x8 {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl core::ops::SubAssign for f32x8 {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl core::ops::MulAssign for f32x8 {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl core::ops::DivAssign for f32x8 {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl core::ops::BitAnd for f32x8 {
    type Output = Self;
    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self::Output {
        let a: [u32; 8] = cast(self.0);
        let b: [u32; 8] = cast(rhs.0);
        cast([
            a[0] & b[0],
            a[1] & b[1],
            a[2] & b[2],
            a[3] & b[3],
            a[4] & b[4],
            a[5] & b[5],
            a[6] & b[6],
            a[7] & b[7],
        ])
    }
}

impl core::ops::BitOr for f32x8 {
    type Output = Self;
    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self::Output {
        let a: [u32; 8] = cast(self.0);
        let b: [u32; 8] = cast(rhs.0);
        cast([
            a[0] | b[0],
            a[1] | b[1],
            a[2] | b[2],
            a[3] | b[3],
            a[4] | b[4],
            a[5] | b[5],
            a[6] | b[6],
            a[7] | b[7],
        ])
    }
}

impl core::ops::BitXor for f32x8 {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self::Output {
        let a: [u32; 8] = cast(self.0);
        let b: [u32; 8] = cast(rhs.0);
        cast([
            a[0] ^ b[0],
            a[1] ^ b[1],
            a[2] ^ b[2],
            a[3] ^ b[3],
            a[4] ^ b[4],
            a[5] ^ b[5],
            a[6] ^ b[6],
            a[7] ^ b[7],
        ])
    }
}

impl core::ops::Not for f32x8 {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self::Output {
        let a: [u32; 8] = cast(self.0);
        cast([!a[0], !a[1], !a[2], !a[3], !a[4], !a[5], !a[6], !a[7]])
    }
}

impl core::ops::Neg for f32x8 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self::Output {
        Self([
            -self.0[0], -self.0[1], -self.0[2], -self.0[3], -self.0[4], -self.0[5], -self.0[6],
            -self.0[7],
        ])
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
pub struct i32x8(pub [i32; 8]);

unsafe impl bytemuck::Zeroable for i32x8 {}
unsafe impl bytemuck::Pod for i32x8 {}

impl Default for i32x8 {
    #[inline(always)]
    fn default() -> Self {
        Self([0; 8])
    }
}

impl i32x8 {
    #[inline(always)]
    pub fn splat(n: i32) -> Self {
        Self([n; 8])
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn blend(self, t: Self, f: Self) -> Self {
        cast(_mm256_blendv_epi8(cast(f), cast(t), cast(self)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cmp_eq(self, rhs: Self) -> Self {
        cast(_mm256_cmpeq_epi32(cast(self), cast(rhs)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cmp_gt(self, rhs: Self) -> Self {
        cast(_mm256_cmpgt_epi32(cast(self), cast(rhs)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cmp_lt(self, rhs: Self) -> Self {
        cast(_mm256_cmpgt_epi32(cast(rhs), cast(self)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn to_f32x8(self) -> f32x8 {
        cast(_mm256_cvtepi32_ps(cast(self)))
    }

    #[inline(always)]
    pub fn to_u32x8_bitcast(self) -> u32x8 {
        cast(self)
    }

    #[inline(always)]
    pub fn to_f32x8_bitcast(self) -> f32x8 {
        cast(self)
    }
}

impl From<[i32; 8]> for i32x8 {
    #[inline(always)]
    fn from(v: [i32; 8]) -> Self {
        Self(v)
    }
}

impl From<i32x8> for [i32; 8] {
    #[inline(always)]
    fn from(v: i32x8) -> Self {
        v.0
    }
}

impl core::ops::Add for i32x8 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        Self([
            self.0[0].wrapping_add(rhs.0[0]),
            self.0[1].wrapping_add(rhs.0[1]),
            self.0[2].wrapping_add(rhs.0[2]),
            self.0[3].wrapping_add(rhs.0[3]),
            self.0[4].wrapping_add(rhs.0[4]),
            self.0[5].wrapping_add(rhs.0[5]),
            self.0[6].wrapping_add(rhs.0[6]),
            self.0[7].wrapping_add(rhs.0[7]),
        ])
    }
}

impl core::ops::Mul for i32x8 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        Self([
            self.0[0].wrapping_mul(rhs.0[0]),
            self.0[1].wrapping_mul(rhs.0[1]),
            self.0[2].wrapping_mul(rhs.0[2]),
            self.0[3].wrapping_mul(rhs.0[3]),
            self.0[4].wrapping_mul(rhs.0[4]),
            self.0[5].wrapping_mul(rhs.0[5]),
            self.0[6].wrapping_mul(rhs.0[6]),
            self.0[7].wrapping_mul(rhs.0[7]),
        ])
    }
}

impl core::ops::BitAnd for i32x8 {
    type Output = Self;
    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self([
            self.0[0] & rhs.0[0],
            self.0[1] & rhs.0[1],
            self.0[2] & rhs.0[2],
            self.0[3] & rhs.0[3],
            self.0[4] & rhs.0[4],
            self.0[5] & rhs.0[5],
            self.0[6] & rhs.0[6],
            self.0[7] & rhs.0[7],
        ])
    }
}

impl core::ops::BitOr for i32x8 {
    type Output = Self;
    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self([
            self.0[0] | rhs.0[0],
            self.0[1] | rhs.0[1],
            self.0[2] | rhs.0[2],
            self.0[3] | rhs.0[3],
            self.0[4] | rhs.0[4],
            self.0[5] | rhs.0[5],
            self.0[6] | rhs.0[6],
            self.0[7] | rhs.0[7],
        ])
    }
}

impl core::ops::BitXor for i32x8 {
    type Output = Self;
    #[inline(always)]
    fn bitxor(self, rhs: Self) -> Self::Output {
        Self([
            self.0[0] ^ rhs.0[0],
            self.0[1] ^ rhs.0[1],
            self.0[2] ^ rhs.0[2],
            self.0[3] ^ rhs.0[3],
            self.0[4] ^ rhs.0[4],
            self.0[5] ^ rhs.0[5],
            self.0[6] ^ rhs.0[6],
            self.0[7] ^ rhs.0[7],
        ])
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
pub struct u32x8(pub [u32; 8]);

unsafe impl bytemuck::Zeroable for u32x8 {}
unsafe impl bytemuck::Pod for u32x8 {}

impl Default for u32x8 {
    #[inline(always)]
    fn default() -> Self {
        Self([0; 8])
    }
}

impl u32x8 {
    #[inline(always)]
    pub fn splat(n: u32) -> Self {
        Self([n; 8])
    }

    #[inline(always)]
    pub fn to_i32x8_bitcast(self) -> i32x8 {
        cast(self)
    }

    #[inline(always)]
    pub fn to_f32x8_bitcast(self) -> f32x8 {
        cast(self)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cmp_eq(self, rhs: Self) -> Self {
        cast(_mm256_cmpeq_epi32(cast(self), cast(rhs)))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn shl<const RHS: i32>(self) -> Self {
        let shift: __m128i = cast([RHS as u64, 0]);
        cast(_mm256_sll_epi32(cast(self), shift))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn shr<const RHS: i32>(self) -> Self {
        let shift: __m128i = cast([RHS as u64, 0]);
        cast(_mm256_srl_epi32(cast(self), shift))
    }
}

impl core::ops::Not for u32x8 {
    type Output = Self;
    #[inline(always)]
    fn not(self) -> Self::Output {
        Self([
            !self.0[0], !self.0[1], !self.0[2], !self.0[3], !self.0[4], !self.0[5], !self.0[6],
            !self.0[7],
        ])
    }
}

impl core::ops::Add for u32x8 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        Self([
            self.0[0].wrapping_add(rhs.0[0]),
            self.0[1].wrapping_add(rhs.0[1]),
            self.0[2].wrapping_add(rhs.0[2]),
            self.0[3].wrapping_add(rhs.0[3]),
            self.0[4].wrapping_add(rhs.0[4]),
            self.0[5].wrapping_add(rhs.0[5]),
            self.0[6].wrapping_add(rhs.0[6]),
            self.0[7].wrapping_add(rhs.0[7]),
        ])
    }
}

impl core::ops::BitAnd for u32x8 {
    type Output = Self;
    #[inline(always)]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self([
            self.0[0] & rhs.0[0],
            self.0[1] & rhs.0[1],
            self.0[2] & rhs.0[2],
            self.0[3] & rhs.0[3],
            self.0[4] & rhs.0[4],
            self.0[5] & rhs.0[5],
            self.0[6] & rhs.0[6],
            self.0[7] & rhs.0[7],
        ])
    }
}

impl core::ops::BitOr for u32x8 {
    type Output = Self;
    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self([
            self.0[0] | rhs.0[0],
            self.0[1] | rhs.0[1],
            self.0[2] | rhs.0[2],
            self.0[3] | rhs.0[3],
            self.0[4] | rhs.0[4],
            self.0[5] | rhs.0[5],
            self.0[6] | rhs.0[6],
            self.0[7] | rhs.0[7],
        ])
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C, align(32))]
pub struct f32x16(pub f32x8, pub f32x8);

unsafe impl bytemuck::Zeroable for f32x16 {}
unsafe impl bytemuck::Pod for f32x16 {}

impl Default for f32x16 {
    #[inline(always)]
    fn default() -> Self {
        Self::splat(0.0)
    }
}

impl f32x16 {
    #[inline(always)]
    pub fn splat(n: f32) -> Self {
        Self(f32x8::splat(n), f32x8::splat(n))
    }

    #[inline(always)]
    pub fn abs(&self) -> Self {
        Self(self.0.abs(), self.1.abs())
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn cmp_gt(self, rhs: &Self) -> Self {
        Self(self.0.cmp_gt(rhs.0), self.1.cmp_gt(rhs.1))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn blend(self, t: Self, f: Self) -> Self {
        Self(self.0.blend(t.0, f.0), self.1.blend(t.1, f.1))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn normalize(&self) -> Self {
        Self(self.0.normalize(), self.1.normalize())
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn floor(&self) -> Self {
        let roundtrip = self.round();
        roundtrip - roundtrip.cmp_gt(self).blend(Self::splat(1.0), Self::splat(0.0))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sqrt(&self) -> Self {
        Self(self.0.sqrt(), self.1.sqrt())
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn round(&self) -> Self {
        Self(self.0.round(), self.1.round())
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn save_to_u16x16(&self, dst: &mut u16x16) {
        let n0 = self.0.0;
        let n1 = self.1.0;
        dst.0[0] = n0[0] as u16;
        dst.0[1] = n0[1] as u16;
        dst.0[2] = n0[2] as u16;
        dst.0[3] = n0[3] as u16;
        dst.0[4] = n0[4] as u16;
        dst.0[5] = n0[5] as u16;
        dst.0[6] = n0[6] as u16;
        dst.0[7] = n0[7] as u16;
        dst.0[8] = n1[0] as u16;
        dst.0[9] = n1[1] as u16;
        dst.0[10] = n1[2] as u16;
        dst.0[11] = n1[3] as u16;
        dst.0[12] = n1[4] as u16;
        dst.0[13] = n1[5] as u16;
        dst.0[14] = n1[6] as u16;
        dst.0[15] = n1[7] as u16;
    }
}

impl core::ops::Add<f32x16> for f32x16 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0, self.1 + rhs.1)
    }
}

impl core::ops::Sub<f32x16> for f32x16 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0 - rhs.0, self.1 - rhs.1)
    }
}

impl core::ops::Mul<f32x16> for f32x16 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        Self(self.0 * rhs.0, self.1 * rhs.1)
    }
}
