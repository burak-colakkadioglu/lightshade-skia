// Copyright 2016 Google Inc.
// Copyright 2020 Yevhenii Reizner
//
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

/*!
A raster pipeline implementation.

Despite having a lot of changes compared to `SkRasterPipeline`,
the core principles are the same:

1. A pipeline consists of stages.
1. A pipeline has a global context shared by all stages.
   Unlike Skia, were each stage has it's own, possibly shared, context.
1. Each stage has a high precision implementation. See `highp.rs`.
1. Some stages have a low precision implementation. See `lowp.rs`.
1. Each stage calls the "next" stage after its done.
1. During pipeline "compilation", if **all** stages have a lowp implementation,
   the lowp pipeline will be used. Otherwise, the highp variant will be used.
1. The pipeline "compilation" produces a list of function pointer.
   The last pointer is a pointer to the "return" function,
   which simply stops the execution of the pipeline.

This implementation is a bit tricky, but it gives the maximum performance.
A simple and straightforward implementation using traits and loops, like:

```ignore
trait StageTrait {
    fn apply(&mut self, pixels: &mut [Pixel]);
}

let stages: Vec<&mut dyn StageTrait>;
for stage in stages {
    stage.apply(pixels);
}
```

will be at least 20-30% slower. Not really sure why.

Also, since this module is all about performance, any kind of branching is
strictly forbidden. All stage functions must not use `if`, `match` or loops.
There are still some exceptions, which are basically an imperfect implementations
and should be optimized out in the future.
*/

use alloc::vec::Vec;

use arrayvec::ArrayVec;

use tiny_skia_path::NormalizedF32;

use crate::{Color, PremultipliedColor, PremultipliedColorU8, SpreadMode};
use crate::{PixmapRef, Transform};

pub use blitter::RasterPipelineBlitter;

use crate::geom::ScreenIntRect;
use crate::pixmap::SubPixmapMut;
use crate::wide::u32x8;

mod blitter;
#[rustfmt::skip] mod highp;
#[rustfmt::skip] mod lowp;
pub(crate) mod solid;

const MAX_STAGES: usize = 32; // More than enough.

#[allow(dead_code)]
#[derive(Copy, Clone, Debug)]
pub enum Stage {
    MoveSourceToDestination = 0,
    MoveDestinationToSource,
    Clamp0,
    ClampA,
    Premultiply,
    UniformColor,
    SeedShader,
    LoadDestination,
    Store,
    LoadDestinationU8,
    StoreU8,
    Gather,
    LoadMaskU8,
    MaskU8,
    ScaleU8,
    LerpU8,
    Scale1Float,
    Lerp1Float,
    DestinationAtop,
    DestinationIn,
    DestinationOut,
    DestinationOver,
    SourceAtop,
    SourceIn,
    SourceOut,
    SourceOver,
    Clear,
    Modulate,
    Multiply,
    Plus,
    Screen,
    Xor,
    ColorBurn,
    ColorDodge,
    Darken,
    Difference,
    Exclusion,
    HardLight,
    Lighten,
    Overlay,
    SoftLight,
    Hue,
    Saturation,
    Color,
    Luminosity,
    SourceOverRgba,
    Transform,
    Reflect,
    Repeat,
    Bilinear,
    Bicubic,
    PadX1,
    ReflectX1,
    RepeatX1,
    Gradient,
    EvenlySpaced2StopGradient,
    XYToUnitAngle,
    XYToRadius,
    XYTo2PtConicalFocalOnCircle,
    XYTo2PtConicalWellBehaved,
    XYTo2PtConicalSmaller,
    XYTo2PtConicalGreater,
    XYTo2PtConicalStrip,
    Mask2PtConicalNan,
    Mask2PtConicalDegenerates,
    ApplyVectorMask,
    Alter2PtConicalCompensateFocal,
    Alter2PtConicalUnswap,
    NegateX,
    ApplyConcentricScaleBias,
    GammaExpand2,
    GammaExpandDestination2,
    GammaCompress2,
    GammaExpand22,
    GammaExpandDestination22,
    GammaCompress22,
    GammaExpandSrgb,
    GammaExpandDestinationSrgb,
    GammaCompressSrgb,
}

pub const STAGES_COUNT: usize = Stage::GammaCompressSrgb as usize + 1;

impl PixmapRef<'_> {
    #[inline(always)]
    pub(crate) fn gather(&self, index: [u32; 8]) -> [PremultipliedColorU8; highp::STAGE_WIDTH] {
        let pixels = self.pixels();
        [
            pixels[index[0] as usize],
            pixels[index[1] as usize],
            pixels[index[2] as usize],
            pixels[index[3] as usize],
            pixels[index[4] as usize],
            pixels[index[5] as usize],
            pixels[index[6] as usize],
            pixels[index[7] as usize],
        ]
    }
}

impl SubPixmapMut<'_> {
    #[inline(always)]
    pub(crate) fn offset(&self, dx: usize, dy: usize) -> usize {
        self.real_width * (dy - self.y_offset) + dx
    }

    #[inline(always)]
    pub(crate) fn slice_at_xy(&mut self, dx: usize, dy: usize) -> &mut [PremultipliedColorU8] {
        let offset = self.offset(dx, dy);
        &mut self.pixels_mut()[offset..]
    }

    #[inline(always)]
    pub(crate) fn slice_mask_at_xy(&mut self, dx: usize, dy: usize) -> &mut [u8] {
        let offset = self.offset(dx, dy);
        &mut self.data[offset..]
    }

    #[inline(always)]
    pub(crate) fn slice4_at_xy(
        &mut self,
        dx: usize,
        dy: usize,
    ) -> &mut [PremultipliedColorU8; highp::STAGE_WIDTH] {
        let offset = self.offset(dx, dy);
        self.pixels_mut()[offset..].first_chunk_mut().unwrap()
    }

    #[inline(always)]
    pub(crate) fn slice16_at_xy(
        &mut self,
        dx: usize,
        dy: usize,
    ) -> &mut [PremultipliedColorU8; lowp::STAGE_WIDTH] {
        let offset = self.offset(dx, dy);
        self.pixels_mut()[offset..].first_chunk_mut().unwrap()
    }

    #[inline(always)]
    pub(crate) fn slice16_mask_at_xy(
        &mut self,
        dx: usize,
        dy: usize,
    ) -> &mut [u8; lowp::STAGE_WIDTH] {
        let offset = self.offset(dx, dy);
        self.data[offset..].first_chunk_mut().unwrap()
    }
}

#[derive(Copy, Clone, Default, Debug)]
pub struct AAMaskCtx {
    pub pixels: [u8; 2],
    pub stride: u32,  // can be zero
    pub shift: usize, // mask offset/position in pixmap coordinates
}

impl AAMaskCtx {
    #[inline(always)]
    pub fn copy_at_xy(&self, dx: usize, dy: usize, tail: usize) -> [u8; 2] {
        let offset = (self.stride as usize * dy + dx) - self.shift;
        // We have only 3 variants, so unroll them.
        match (offset, tail) {
            (0, 1) => [self.pixels[0], 0],
            (0, 2) => [self.pixels[0], self.pixels[1]],
            (1, 1) => [self.pixels[1], 0],
            _ => [0, 0], // unreachable
        }
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct MaskCtx<'a> {
    pub data: &'a [u8],
    pub real_width: u32,
}

impl MaskCtx<'_> {
    #[inline(always)]
    fn offset(&self, dx: usize, dy: usize) -> usize {
        self.real_width as usize * dy + dx
    }
}

#[derive(Clone, Default)]
pub struct Context {
    pub current_coverage: f32,
    pub sampler: SamplerCtx,
    pub uniform_color: UniformColorCtx,
    pub evenly_spaced_2_stop_gradient: EvenlySpaced2StopGradientCtx,
    pub gradient: GradientCtx,
    pub two_point_conical_gradient: TwoPointConicalGradientCtx,
    pub limit_x: TileCtx,
    pub limit_y: TileCtx,
    pub transform: Transform,
}

#[derive(Copy, Clone, Default, Debug)]
pub struct SamplerCtx {
    pub spread_mode: SpreadMode,
    pub inv_width: f32,
    pub inv_height: f32,
}

#[derive(Copy, Clone, Default, Debug)]
pub struct UniformColorCtx {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
    pub rgba: [u16; 4], // [0,255] in a 16-bit lane.
}

// A gradient color is an unpremultiplied RGBA not in a 0..1 range.
// It basically can have any float value.
#[derive(Copy, Clone, Default, Debug)]
pub struct GradientColor {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl GradientColor {
    pub fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        GradientColor { r, g, b, a }
    }
}

impl From<Color> for GradientColor {
    fn from(c: Color) -> Self {
        GradientColor {
            r: c.red(),
            g: c.green(),
            b: c.blue(),
            a: c.alpha(),
        }
    }
}

#[derive(Copy, Clone, Default, Debug)]
pub struct EvenlySpaced2StopGradientCtx {
    pub factor: GradientColor,
    pub bias: GradientColor,
}

#[derive(Clone, Default, Debug)]
pub struct GradientCtx {
    /// This value stores the actual colors count.
    /// `factors` and `biases` must store at least 16 values,
    /// since this is the length of a lowp pipeline stage.
    /// So any any value past `len` is just zeros.
    pub len: usize,
    pub factors: Vec<GradientColor>,
    pub biases: Vec<GradientColor>,
    pub t_values: Vec<NormalizedF32>,
}

impl GradientCtx {
    pub fn push_const_color(&mut self, color: GradientColor) {
        self.factors.push(GradientColor::new(0.0, 0.0, 0.0, 0.0));
        self.biases.push(color);
    }
}

#[derive(Copy, Clone, Default, Debug)]
pub struct TwoPointConicalGradientCtx {
    // This context is used only in highp, where we use Tx4.
    pub mask: u32x8,
    pub p0: f32,
    pub p1: f32,
}

#[derive(Copy, Clone, Default, Debug)]
pub struct TileCtx {
    pub scale: f32,
    pub inv_scale: f32, // cache of 1/scale
}

pub struct RasterPipelineBuilder {
    stages: ArrayVec<Stage, MAX_STAGES>,
    force_hq_pipeline: bool,
    pub ctx: Context,
}

impl RasterPipelineBuilder {
    pub fn new() -> Self {
        RasterPipelineBuilder {
            stages: ArrayVec::new(),
            force_hq_pipeline: false,
            ctx: Context::default(),
        }
    }

    pub fn set_force_hq_pipeline(&mut self, hq: bool) {
        self.force_hq_pipeline = hq;
    }

    pub fn push(&mut self, stage: Stage) {
        self.stages.push(stage);
    }

    pub fn push_transform(&mut self, ts: Transform) {
        if ts.is_finite() && !ts.is_identity() {
            self.stages.push(Stage::Transform);
            self.ctx.transform = ts;
        }
    }

    pub fn push_uniform_color(&mut self, c: PremultipliedColor) {
        let r = c.red();
        let g = c.green();
        let b = c.blue();
        let a = c.alpha();
        let rgba = [
            (r * 255.0 + 0.5) as u16,
            (g * 255.0 + 0.5) as u16,
            (b * 255.0 + 0.5) as u16,
            (a * 255.0 + 0.5) as u16,
        ];

        let ctx = UniformColorCtx { r, g, b, a, rgba };

        self.stages.push(Stage::UniformColor);
        self.ctx.uniform_color = ctx;
    }

    pub fn compile(self) -> RasterPipeline {
        if self.stages.is_empty() {
            return RasterPipeline {
                kind: RasterPipelineKind::HighBaseline {
                    functions: ArrayVec::new(),
                    tail_functions: ArrayVec::new(),
                },
                ctx: Context::default(),
            };
        }

        let is_lowp_compatible = self.stages.iter().all(|stage| {
            !lowp::baseline::fn_ptr_eq(lowp::baseline::STAGES[*stage as usize], lowp::baseline::null_fn)
        });

        let use_highp = self.force_hq_pipeline || !is_lowp_compatible;

        macro_rules! build_table {
            ($tier:ident :: $sub:ident) => {{
                let mut functions: ArrayVec<_, MAX_STAGES> = self
                    .stages
                    .iter()
                    .map(|stage| $tier::$sub::STAGES[*stage as usize] as $tier::$sub::StageFn)
                    .collect();
                functions.push($tier::$sub::just_return as $tier::$sub::StageFn);

                let mut tail_functions = functions.clone();
                for fun in &mut tail_functions {
                    if $tier::$sub::fn_ptr(*fun) == $tier::$sub::fn_ptr($tier::$sub::load_dst) {
                        *fun = $tier::$sub::load_dst_tail as $tier::$sub::StageFn;
                    } else if $tier::$sub::fn_ptr(*fun) == $tier::$sub::fn_ptr($tier::$sub::store) {
                        *fun = $tier::$sub::store_tail as $tier::$sub::StageFn;
                    } else if $tier::$sub::fn_ptr(*fun) == $tier::$sub::fn_ptr($tier::$sub::load_dst_u8) {
                        *fun = $tier::$sub::load_dst_u8_tail as $tier::$sub::StageFn;
                    } else if $tier::$sub::fn_ptr(*fun) == $tier::$sub::fn_ptr($tier::$sub::store_u8) {
                        *fun = $tier::$sub::store_u8_tail as $tier::$sub::StageFn;
                    } else if $tier::$sub::fn_ptr(*fun) == $tier::$sub::fn_ptr($tier::$sub::source_over_rgba) {
                        *fun = $tier::$sub::source_over_rgba_tail as $tier::$sub::StageFn;
                    }
                }
                (functions, tail_functions)
            }};
        }

        let kind = match (use_highp, crate::cpu::simd_level()) {
            #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
            (true, crate::cpu::SimdLevel::Avx512) => {
                let (functions, tail_functions) = build_table!(highp::avx512);
                RasterPipelineKind::HighAvx512 {
                    functions,
                    tail_functions,
                }
            }
            #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
            (true, crate::cpu::SimdLevel::Avx2) => {
                let (functions, tail_functions) = build_table!(highp::avx2);
                RasterPipelineKind::HighAvx2 {
                    functions,
                    tail_functions,
                }
            }
            (true, _) => {
                let (functions, tail_functions) = build_table!(highp::baseline);
                RasterPipelineKind::HighBaseline {
                    functions,
                    tail_functions,
                }
            }
            #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
            (false, crate::cpu::SimdLevel::Avx512) => {
                let (functions, tail_functions) = build_table!(lowp::avx512);
                RasterPipelineKind::LowAvx512 {
                    functions,
                    tail_functions,
                }
            }
            #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
            (false, crate::cpu::SimdLevel::Avx2) => {
                let (functions, tail_functions) = build_table!(lowp::avx2);
                RasterPipelineKind::LowAvx2 {
                    functions,
                    tail_functions,
                }
            }
            (false, _) => {
                let (functions, tail_functions) = build_table!(lowp::baseline);
                RasterPipelineKind::LowBaseline {
                    functions,
                    tail_functions,
                }
            }
        };

        RasterPipeline {
            kind,
            ctx: self.ctx,
        }
    }
}

pub enum RasterPipelineKind {
    HighBaseline {
        functions: ArrayVec<highp::baseline::StageFn, MAX_STAGES>,
        tail_functions: ArrayVec<highp::baseline::StageFn, MAX_STAGES>,
    },
    #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
    HighAvx2 {
        functions: ArrayVec<highp::avx2::StageFn, MAX_STAGES>,
        tail_functions: ArrayVec<highp::avx2::StageFn, MAX_STAGES>,
    },
    #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
    HighAvx512 {
        functions: ArrayVec<highp::avx512::StageFn, MAX_STAGES>,
        tail_functions: ArrayVec<highp::avx512::StageFn, MAX_STAGES>,
    },
    LowBaseline {
        functions: ArrayVec<lowp::baseline::StageFn, MAX_STAGES>,
        tail_functions: ArrayVec<lowp::baseline::StageFn, MAX_STAGES>,
    },
    #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
    LowAvx2 {
        functions: ArrayVec<lowp::avx2::StageFn, MAX_STAGES>,
        tail_functions: ArrayVec<lowp::avx2::StageFn, MAX_STAGES>,
    },
    #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
    LowAvx512 {
        functions: ArrayVec<lowp::avx512::StageFn, MAX_STAGES>,
        tail_functions: ArrayVec<lowp::avx512::StageFn, MAX_STAGES>,
    },
}

pub struct RasterPipeline {
    kind: RasterPipelineKind,
    pub ctx: Context,
}

impl RasterPipeline {
    #[inline(always)]
    fn run_rect(
        kind: &RasterPipelineKind,
        rect: &ScreenIntRect,
        aa_mask_ctx: AAMaskCtx,
        mask_ctx: MaskCtx,
        ctx: &mut Context,
        pixmap_src: PixmapRef,
        pixmap_dst: &mut SubPixmapMut,
    ) {
        match *kind {
            RasterPipelineKind::HighBaseline {
                ref functions,
                ref tail_functions,
            } => {
                highp::baseline::start(
                    functions.as_slice(),
                    tail_functions.as_slice(),
                    rect,
                    aa_mask_ctx,
                    mask_ctx,
                    ctx,
                    pixmap_src,
                    pixmap_dst,
                );
            }
            #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
            RasterPipelineKind::HighAvx2 {
                ref functions,
                ref tail_functions,
            } => unsafe {
                highp::avx2::start(
                    functions.as_slice(),
                    tail_functions.as_slice(),
                    rect,
                    aa_mask_ctx,
                    mask_ctx,
                    ctx,
                    pixmap_src,
                    pixmap_dst,
                );
            },
            #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
            RasterPipelineKind::HighAvx512 {
                ref functions,
                ref tail_functions,
            } => unsafe {
                highp::avx512::start(
                    functions.as_slice(),
                    tail_functions.as_slice(),
                    rect,
                    aa_mask_ctx,
                    mask_ctx,
                    ctx,
                    pixmap_src,
                    pixmap_dst,
                );
            },
            RasterPipelineKind::LowBaseline {
                ref functions,
                ref tail_functions,
            } => {
                lowp::baseline::start(
                    functions.as_slice(),
                    tail_functions.as_slice(),
                    rect,
                    aa_mask_ctx,
                    mask_ctx,
                    ctx,
                    pixmap_dst,
                );
            }
            #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
            RasterPipelineKind::LowAvx2 {
                ref functions,
                ref tail_functions,
            } => unsafe {
                lowp::avx2::start(
                    functions.as_slice(),
                    tail_functions.as_slice(),
                    rect,
                    aa_mask_ctx,
                    mask_ctx,
                    ctx,
                    pixmap_dst,
                );
            },
            #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
            RasterPipelineKind::LowAvx512 {
                ref functions,
                ref tail_functions,
            } => unsafe {
                lowp::avx512::start(
                    functions.as_slice(),
                    tail_functions.as_slice(),
                    rect,
                    aa_mask_ctx,
                    mask_ctx,
                    ctx,
                    pixmap_dst,
                );
            },
        }
    }

    pub fn run(
        &mut self,
        rect: &ScreenIntRect,
        aa_mask_ctx: AAMaskCtx,
        mask_ctx: MaskCtx,
        pixmap_src: PixmapRef,
        pixmap_dst: &mut SubPixmapMut,
    ) {
        #[cfg(feature = "parallel")]
        {
            let h = rect.height() as usize;
            let px = rect.width() as usize * h;
            let is_highp = matches!(
                self.kind,
                RasterPipelineKind::HighBaseline { .. }
            ) || {
                #[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
                {
                    matches!(
                        self.kind,
                        RasterPipelineKind::HighAvx2 { .. } | RasterPipelineKind::HighAvx512 { .. }
                    )
                }
                #[cfg(not(all(feature = "std", feature = "simd", target_arch = "x86_64")))]
                {
                    false
                }
            };
            let threshold = if is_highp { 120_000 } else { 260_000 };
            if h >= 64
                && px >= threshold
                && aa_mask_ctx.stride == 0
                && pixmap_dst.y_offset == 0
                && crate::parallel::max_threads() > 1
            {
                let row_bytes = pixmap_dst.real_width * pixmap_dst.bpp;
                let dst_addr = pixmap_dst.data.as_mut_ptr() as usize;
                let dst_len = pixmap_dst.data.len();
                let dst_size = pixmap_dst.size;
                let dst_real_width = pixmap_dst.real_width;
                let dst_bpp = pixmap_dst.bpp;
                let kind = &self.kind;
                let base_ctx = &self.ctx;

                crate::parallel::parallel_rows(h, 16, |ry0, ry1| {
                    let y0 = rect.y() as usize + ry0;
                    let y1 = rect.y() as usize + ry1;
                    let byte_start = y0 * row_bytes;
                    let byte_end = (y1 * row_bytes).min(dst_len);
                    let strip_slice = unsafe {
                        core::slice::from_raw_parts_mut(
                            (dst_addr + byte_start) as *mut u8,
                            byte_end - byte_start,
                        )
                    };
                    let mut strip_dst = SubPixmapMut {
                        data: strip_slice,
                        size: dst_size,
                        real_width: dst_real_width,
                        y_offset: y0,
                        bpp: dst_bpp,
                    };
                    let strip_rect = ScreenIntRect::from_xywh(
                        rect.x(),
                        y0 as u32,
                        rect.width(),
                        (ry1 - ry0) as u32,
                    )
                    .unwrap();
                    let mut local_ctx = base_ctx.clone();
                    Self::run_rect(
                        kind,
                        &strip_rect,
                        aa_mask_ctx,
                        mask_ctx,
                        &mut local_ctx,
                        pixmap_src,
                        &mut strip_dst,
                    );
                });
                return;
            }
        }

        Self::run_rect(
            &self.kind,
            rect,
            aa_mask_ctx,
            mask_ctx,
            &mut self.ctx,
            pixmap_src,
            pixmap_dst,
        );
    }
}

#[rustfmt::skip]
#[cfg(test)]
mod blend_tests {
    // Test blending modes.
    //
    // Skia has two kinds of a raster pipeline: high and low precision.
    // "High" uses f32 and "low" uses u16.
    // And for basic operations we don't need f32 and u16 simply faster.
    // But those modes are not identical. They can produce slightly different results
    // due rounding.

    use super::*;
    use crate::{BlendMode, Color, Pixmap, PremultipliedColorU8};
    use crate::geom::IntSizeExt;

    macro_rules! test_blend {
        ($name:ident, $mode:expr, $is_highp:expr, $r:expr, $g:expr, $b:expr, $a:expr) => {
            #[test]
            fn $name() {
                let mut pixmap = Pixmap::new(1, 1).unwrap();
                pixmap.fill(Color::from_rgba8(50, 127, 150, 200));

                let pixmap_src = PixmapRef::from_bytes(&[0, 0, 0, 0], 1, 1).unwrap();

                let mut p = RasterPipelineBuilder::new();
                p.set_force_hq_pipeline($is_highp);
                p.push_uniform_color(Color::from_rgba8(220, 140, 75, 180).premultiply());
                p.push(Stage::LoadDestination);
                p.push($mode.to_stage().unwrap());
                p.push(Stage::Store);
                let mut p = p.compile();
                let rect = pixmap.size().to_screen_int_rect(0, 0);
                p.run(&rect, AAMaskCtx::default(), MaskCtx::default(), pixmap_src,
                      &mut pixmap.as_mut().as_subpixmap());

                assert_eq!(
                    pixmap.as_ref().pixel(0, 0).unwrap(),
                    PremultipliedColorU8::from_rgba($r, $g, $b, $a).unwrap()
                );
            }
        };
    }

    macro_rules! test_blend_lowp {
        ($name:ident, $mode:expr, $r:expr, $g:expr, $b:expr, $a:expr) => (
            test_blend!{$name, $mode, false, $r, $g, $b, $a}
        )
    }

    macro_rules! test_blend_highp {
        ($name:ident, $mode:expr, $r:expr, $g:expr, $b:expr, $a:expr) => (
            test_blend!{$name, $mode, true, $r, $g, $b, $a}
        )
    }

    test_blend_lowp!(clear_lowp,              BlendMode::Clear,                 0,   0,   0,   0);
    // Source is a no-op
    test_blend_lowp!(destination_lowp,        BlendMode::Destination,          39, 100, 118, 200);
    test_blend_lowp!(source_over_lowp,        BlendMode::SourceOver,          167, 129,  88, 239);
    test_blend_lowp!(destination_over_lowp,   BlendMode::DestinationOver,      73, 122, 130, 239);
    test_blend_lowp!(source_in_lowp,          BlendMode::SourceIn,            122,  78,  42, 141);
    test_blend_lowp!(destination_in_lowp,     BlendMode::DestinationIn,        28,  71,  83, 141);
    test_blend_lowp!(source_out_lowp,         BlendMode::SourceOut,            34,  22,  12,  39);
    test_blend_lowp!(destination_out_lowp,    BlendMode::DestinationOut,       12,  30,  35,  59);
    test_blend_lowp!(source_atop_lowp,        BlendMode::SourceAtop,          133, 107,  76, 200);
    test_blend_lowp!(destination_atop_lowp,   BlendMode::DestinationAtop,      61,  92,  95, 180);
    test_blend_lowp!(xor_lowp,                BlendMode::Xor,                  45,  51,  46,  98);
    test_blend_lowp!(plus_lowp,               BlendMode::Plus,                194, 199, 171, 255);
    test_blend_lowp!(modulate_lowp,           BlendMode::Modulate,             24,  39,  25, 141);
    test_blend_lowp!(screen_lowp,             BlendMode::Screen,              170, 160, 146, 239);
    test_blend_lowp!(overlay_lowp,            BlendMode::Overlay,              92, 128, 106, 239);
    test_blend_lowp!(darken_lowp,             BlendMode::Darken,               72, 121,  88, 239);
    test_blend_lowp!(lighten_lowp,            BlendMode::Lighten,             166, 128, 129, 239);
    // ColorDodge in not available for lowp.
    // ColorBurn in not available for lowp.
    test_blend_lowp!(hard_light_lowp,         BlendMode::HardLight,           154, 128,  95, 239);
    // SoftLight in not available for lowp.
    test_blend_lowp!(difference_lowp,         BlendMode::Difference,          138,  57,  87, 239);
    test_blend_lowp!(exclusion_lowp,          BlendMode::Exclusion,           146, 121, 121, 239);
    test_blend_lowp!(multiply_lowp,           BlendMode::Multiply,             69,  90,  71, 238);
    // Hue in not available for lowp.
    // Saturation in not available for lowp.
    // Color in not available for lowp.
    // Luminosity in not available for lowp.

    test_blend_highp!(clear_highp,            BlendMode::Clear,                 0,   0,   0,   0);
    // Source is a no-op
    test_blend_highp!(destination_highp,      BlendMode::Destination,          39, 100, 118, 200);
    test_blend_highp!(source_over_highp,      BlendMode::SourceOver,          167, 128,  88, 239);
    test_blend_highp!(destination_over_highp, BlendMode::DestinationOver,      72, 121, 129, 239);
    test_blend_highp!(source_in_highp,        BlendMode::SourceIn,            122,  78,  42, 141);
    test_blend_highp!(destination_in_highp,   BlendMode::DestinationIn,        28,  71,  83, 141);
    test_blend_highp!(source_out_highp,       BlendMode::SourceOut,            33,  21,  11,  39);
    test_blend_highp!(destination_out_highp,  BlendMode::DestinationOut,       11,  29,  35,  59);
    test_blend_highp!(source_atop_highp,      BlendMode::SourceAtop,          133, 107,  76, 200);
    test_blend_highp!(destination_atop_highp, BlendMode::DestinationAtop,      61,  92,  95, 180);
    test_blend_highp!(xor_highp,              BlendMode::Xor,                  45,  51,  46,  98);
    test_blend_highp!(plus_highp,             BlendMode::Plus,                194, 199, 171, 255);
    test_blend_highp!(modulate_highp,         BlendMode::Modulate,             24,  39,  24, 141);
    test_blend_highp!(screen_highp,           BlendMode::Screen,              171, 160, 146, 239);
    test_blend_highp!(overlay_highp,          BlendMode::Overlay,              92, 128, 106, 239);
    test_blend_highp!(darken_highp,           BlendMode::Darken,               72, 121,  88, 239);
    test_blend_highp!(lighten_highp,          BlendMode::Lighten,             167, 128, 129, 239);
    test_blend_highp!(color_dodge_highp,      BlendMode::ColorDodge,          186, 192, 164, 239);
    test_blend_highp!(color_burn_highp,       BlendMode::ColorBurn,            54,  63,  46, 239);
    test_blend_highp!(hard_light_highp,       BlendMode::HardLight,           155, 128,  95, 239);
    test_blend_highp!(soft_light_highp,       BlendMode::SoftLight,            98, 124, 115, 239);
    test_blend_highp!(difference_highp,       BlendMode::Difference,          139,  58,  88, 239);
    test_blend_highp!(exclusion_highp,        BlendMode::Exclusion,           147, 121, 122, 239);
    test_blend_highp!(multiply_highp,         BlendMode::Multiply,             69,  89,  71, 239);
    test_blend_highp!(hue_highp,              BlendMode::Hue,                 128, 103,  74, 239);
    test_blend_highp!(saturation_highp,       BlendMode::Saturation,           59, 126, 140, 239);
    test_blend_highp!(color_highp,            BlendMode::Color,               139, 100,  60, 239);
    test_blend_highp!(luminosity_highp,       BlendMode::Luminosity,          100, 149, 157, 239);
}
