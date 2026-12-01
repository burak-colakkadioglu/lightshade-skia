use crate::{
    BlendMode, Color, ColorSpace, LengthU32, Paint, PixmapRef, PremultipliedColorU8, Shader,
};
use crate::{ALPHA_U8_OPAQUE, ALPHA_U8_TRANSPARENT};

use crate::alpha_runs::AlphaRun;
use crate::blitter::{Blitter, Mask};
use crate::color::AlphaU8;
use crate::geom::ScreenIntRect;
use crate::mask::SubMaskRef;
use crate::math::LENGTH_U32_ONE;
use crate::pipeline::{self, solid, RasterPipeline, RasterPipelineBuilder};
use crate::pixmap::SubPixmapMut;

#[derive(Copy, Clone)]
enum SolidFast {
    None,
    SrcOver(PremultipliedColorU8),
    Source(PremultipliedColorU8),
    Mask,
}

pub struct RasterPipelineBlitter<'a, 'b: 'a> {
    paint: Option<&'a Paint<'a>>,
    blend_mode: BlendMode,
    mask: Option<SubMaskRef<'a>>,
    pixmap_src: PixmapRef<'a>,
    pixmap: &'a mut SubPixmapMut<'b>,
    memset2d_color: Option<PremultipliedColorU8>,
    solid_fast: SolidFast,
    blit_anti_h_rp: Option<RasterPipeline>,
    blit_rect_rp: Option<RasterPipeline>,
    blit_mask_rp: Option<RasterPipeline>,
    is_mask: bool,
}

impl<'a, 'b: 'a> RasterPipelineBlitter<'a, 'b> {
    pub fn new(
        paint: &'a Paint<'a>,
        mask: Option<SubMaskRef<'a>>,
        pixmap: &'a mut SubPixmapMut<'b>,
    ) -> Option<Self> {
        if let Some(mask) = mask {
            if mask.size.width() != pixmap.size.width()
                || mask.size.height() != pixmap.size.height()
            {
                log::warn!("Pixmap and Mask are expected to have the same size");
                return None;
            }
        }

        match paint.blend_mode {
            BlendMode::Destination => return None,
            BlendMode::DestinationIn if paint.shader.is_opaque() && paint.is_solid_color() => {
                return None;
            }
            _ => {}
        }

        let mut blend_mode = paint.blend_mode;
        if paint.shader.is_opaque() && blend_mode == BlendMode::SourceOver && mask.is_none() {
            blend_mode = BlendMode::Source;
        }

        let mut memset2d_color = None;
        if paint.is_solid_color() && blend_mode == BlendMode::Source && mask.is_none() {
            if let Shader::SolidColor(ref color) = paint.shader {
                memset2d_color = Some(color.premultiply().to_color_u8());
            }
        }

        if blend_mode == BlendMode::Clear && !paint.anti_alias && mask.is_none() {
            blend_mode = BlendMode::Source;
            memset2d_color = Some(PremultipliedColorU8::TRANSPARENT);
        }

        let solid_fast = if !paint.force_hq_pipeline && paint.colorspace == ColorSpace::Linear {
            if let Shader::SolidColor(ref color) = paint.shader {
                let c = color.premultiply().to_color_u8();
                match blend_mode {
                    BlendMode::SourceOver => SolidFast::SrcOver(c),
                    BlendMode::Source => SolidFast::Source(c),
                    _ => SolidFast::None,
                }
            } else {
                SolidFast::None
            }
        } else {
            SolidFast::None
        };

        if matches!(solid_fast, SolidFast::None) {
            let mut probe = RasterPipelineBuilder::new();
            probe.set_force_hq_pipeline(paint.force_hq_pipeline);
            if !paint.shader.push_stages(paint.colorspace, &mut probe) {
                return None;
            }
        }

        let pixmap_src = match paint.shader {
            Shader::Pattern(ref patt) => patt.pixmap,
            _ => PixmapRef::from_bytes(&[0, 0, 0, 0], 1, 1).unwrap(),
        };

        Some(RasterPipelineBlitter {
            paint: Some(paint),
            blend_mode,
            mask,
            pixmap_src,
            pixmap,
            memset2d_color,
            solid_fast,
            blit_anti_h_rp: None,
            blit_rect_rp: None,
            blit_mask_rp: None,
            is_mask: false,
        })
    }

    pub fn new_mask(pixmap: &'a mut SubPixmapMut<'b>) -> Option<Self> {
        let color = Color::WHITE.premultiply();
        let memset2d_color = Some(color.to_color_u8());

        Some(RasterPipelineBlitter {
            paint: None,
            blend_mode: BlendMode::SourceOver,
            mask: None,
            pixmap_src: PixmapRef::from_bytes(&[0, 0, 0, 0], 1, 1).unwrap(),
            pixmap,
            memset2d_color,
            solid_fast: SolidFast::Mask,
            blit_anti_h_rp: None,
            blit_rect_rp: None,
            blit_mask_rp: None,
            is_mask: true,
        })
    }

    fn ensure_anti_h_rp(&mut self) -> &mut RasterPipeline {
        if self.blit_anti_h_rp.is_none() {
            let paint = self.paint.unwrap();
            let mut p = RasterPipelineBuilder::new();
            p.set_force_hq_pipeline(paint.force_hq_pipeline);
            let _ = paint.shader.push_stages(paint.colorspace, &mut p);
            if self.mask.is_some() {
                p.push(pipeline::Stage::MaskU8);
            }
            if self.blend_mode.should_pre_scale_coverage() {
                p.push(pipeline::Stage::Scale1Float);
                p.push(pipeline::Stage::LoadDestination);
                if let Some(stage) = paint.colorspace.expand_dest_stage() {
                    p.push(stage);
                }
                if let Some(blend_stage) = self.blend_mode.to_stage() {
                    p.push(blend_stage);
                }
            } else {
                p.push(pipeline::Stage::LoadDestination);
                if let Some(stage) = paint.colorspace.expand_dest_stage() {
                    p.push(stage);
                }
                if let Some(blend_stage) = self.blend_mode.to_stage() {
                    p.push(blend_stage);
                }
                p.push(pipeline::Stage::Lerp1Float);
            }
            if let Some(stage) = paint.colorspace.compress_stage() {
                p.push(stage);
            }
            p.push(pipeline::Stage::Store);
            self.blit_anti_h_rp = Some(p.compile());
        }
        self.blit_anti_h_rp.as_mut().unwrap()
    }

    fn ensure_rect_rp(&mut self) -> &mut RasterPipeline {
        if self.blit_rect_rp.is_none() {
            let paint = self.paint.unwrap();
            let mut p = RasterPipelineBuilder::new();
            p.set_force_hq_pipeline(paint.force_hq_pipeline);
            let _ = paint.shader.push_stages(paint.colorspace, &mut p);
            if self.mask.is_some() {
                p.push(pipeline::Stage::MaskU8);
            }
            if self.blend_mode == BlendMode::SourceOver && self.mask.is_none() {
                if let Some(stage) = paint.colorspace.compress_stage() {
                    p.push(stage);
                }
                p.push(pipeline::Stage::SourceOverRgba);
            } else {
                if self.blend_mode != BlendMode::Source {
                    p.push(pipeline::Stage::LoadDestination);
                    if let Some(blend_stage) = self.blend_mode.to_stage() {
                        if let Some(stage) = paint.colorspace.expand_dest_stage() {
                            p.push(stage);
                        }
                        p.push(blend_stage);
                    }
                }
                if let Some(stage) = paint.colorspace.compress_stage() {
                    p.push(stage);
                }
                p.push(pipeline::Stage::Store);
            }
            self.blit_rect_rp = Some(p.compile());
        }
        self.blit_rect_rp.as_mut().unwrap()
    }

    fn ensure_mask_rp(&mut self) -> &mut RasterPipeline {
        if self.blit_mask_rp.is_none() {
            let paint = self.paint.unwrap();
            let mut p = RasterPipelineBuilder::new();
            p.set_force_hq_pipeline(paint.force_hq_pipeline);
            let _ = paint.shader.push_stages(paint.colorspace, &mut p);
            if self.mask.is_some() {
                p.push(pipeline::Stage::MaskU8);
            }
            if self.blend_mode.should_pre_scale_coverage() {
                p.push(pipeline::Stage::ScaleU8);
                p.push(pipeline::Stage::LoadDestination);
                if let Some(stage) = paint.colorspace.expand_dest_stage() {
                    p.push(stage);
                }
                if let Some(blend_stage) = self.blend_mode.to_stage() {
                    p.push(blend_stage);
                }
            } else {
                p.push(pipeline::Stage::LoadDestination);
                if let Some(stage) = paint.colorspace.expand_dest_stage() {
                    p.push(stage);
                }
                if let Some(blend_stage) = self.blend_mode.to_stage() {
                    p.push(blend_stage);
                }
                p.push(pipeline::Stage::LerpU8);
            }
            if let Some(stage) = paint.colorspace.compress_stage() {
                p.push(stage);
            }
            p.push(pipeline::Stage::Store);
            self.blit_mask_rp = Some(p.compile());
        }
        self.blit_mask_rp.as_mut().unwrap()
    }

    #[inline(always)]
    fn blit_solid_span(&mut self, x: usize, y: usize, len: usize, cov: u16) {
        let start = self.pixmap.offset(x, y);
        let end = start + len;
        match self.solid_fast {
            SolidFast::Mask => {
                solid::mask_lerp_span(&mut self.pixmap.data[start..end], cov);
            }
            SolidFast::SrcOver(c) => {
                if let Some(mask) = self.mask {
                    let m_off = mask.real_width as usize * y + x;
                    let m_slice = &mask.data[m_off..m_off + len];
                    let dst = &mut self.pixmap.pixels_mut()[start..end];
                    let base = if cov == 255 { c } else { solid::scale_color(c, cov) };
                    for (d, &ma) in dst.iter_mut().zip(m_slice.iter()) {
                        if ma == 0 {
                            continue;
                        }
                        let sc = if ma == 255 {
                            base
                        } else {
                            solid::scale_color(base, ma as u16)
                        };
                        *d = solid::blend_solid_src_over_pixel(sc, *d);
                    }
                } else {
                    let sc = if cov == 255 { c } else { solid::scale_color(c, cov) };
                    solid::solid_src_over_span(&mut self.pixmap.pixels_mut()[start..end], sc);
                }
            }
            SolidFast::Source(c) => {
                if let Some(mask) = self.mask {
                    let m_off = mask.real_width as usize * y + x;
                    let m_slice = &mask.data[m_off..m_off + len];
                    let dst = &mut self.pixmap.pixels_mut()[start..end];
                    for (d, &ma) in dst.iter_mut().zip(m_slice.iter()) {
                        let sc = solid::scale_color(c, ma as u16);
                        *d = if cov == 255 {
                            sc
                        } else {
                            solid::blend_solid_lerp_pixel(sc, *d, cov)
                        };
                    }
                } else {
                    solid::solid_lerp_span(&mut self.pixmap.pixels_mut()[start..end], c, cov);
                }
            }
            SolidFast::None => unreachable!(),
        }
    }
}

impl Blitter for RasterPipelineBlitter<'_, '_> {
    fn blit_h(&mut self, x: u32, y: u32, width: LengthU32) {
        if !matches!(self.solid_fast, SolidFast::None) {
            self.blit_solid_span(x as usize, y as usize, width.get() as usize, 255);
            return;
        }
        let r = ScreenIntRect::from_xywh_safe(x, y, width, LENGTH_U32_ONE);
        self.blit_rect(&r);
    }

    fn blit_anti_h(&mut self, mut x: u32, y: u32, aa: &mut [AlphaU8], runs: &mut [AlphaRun]) {
        if !matches!(self.solid_fast, SolidFast::None) {
            let uy = y as usize;
            let mut aa_offset = 0;
            let mut run_offset = 0;
            let mut run_opt = runs[0];
            while let Some(run) = run_opt {
                let len = usize::from(run.get());
                let alpha = aa[aa_offset];
                if alpha != ALPHA_U8_TRANSPARENT {
                    self.blit_solid_span(x as usize, uy, len, alpha as u16);
                }
                x += len as u32;
                run_offset += len;
                aa_offset += len;
                run_opt = runs[run_offset];
            }
            return;
        }

        let mask_ctx = self.mask.map(|c| c.mask_ctx()).unwrap_or_default();

        let mut aa_offset = 0;
        let mut run_offset = 0;
        let mut run_opt = runs[0];
        while let Some(run) = run_opt {
            let width = LengthU32::from(run);

            match aa[aa_offset] {
                ALPHA_U8_TRANSPARENT => {}
                ALPHA_U8_OPAQUE => {
                    self.blit_h(x, y, width);
                }
                alpha => {
                    let rect = ScreenIntRect::from_xywh_safe(x, y, width, LENGTH_U32_ONE);
                    let pixmap_src = self.pixmap_src;
                    let rp = self.ensure_anti_h_rp();
                    rp.ctx.current_coverage = alpha as f32 * (1.0 / 255.0);
                    let mut rp_tmp = core::mem::replace(
                        &mut self.blit_anti_h_rp,
                        None,
                    )
                    .unwrap();
                    rp_tmp.run(
                        &rect,
                        pipeline::AAMaskCtx::default(),
                        mask_ctx,
                        pixmap_src,
                        self.pixmap,
                    );
                    self.blit_anti_h_rp = Some(rp_tmp);
                }
            }

            x += width.get();
            run_offset += usize::from(run.get());
            aa_offset += usize::from(run.get());
            run_opt = runs[run_offset];
        }
    }

    fn blit_v(&mut self, x: u32, y: u32, height: LengthU32, alpha: AlphaU8) {
        if !matches!(self.solid_fast, SolidFast::None) {
            if alpha != 0 {
                let ux = x as usize;
                let cov = alpha as u16;
                for dy in 0..height.get() {
                    self.blit_solid_span(ux, (y + dy) as usize, 1, cov);
                }
            }
            return;
        }
        let bounds = ScreenIntRect::from_xywh_safe(x, y, LENGTH_U32_ONE, height);
        let mask = Mask {
            image: [alpha, alpha],
            bounds,
            row_bytes: 0,
        };
        self.blit_mask(&mask, &bounds);
    }

    fn blit_anti_h2(&mut self, x: u32, y: u32, alpha0: AlphaU8, alpha1: AlphaU8) {
        if !matches!(self.solid_fast, SolidFast::None) {
            let ux = x as usize;
            let uy = y as usize;
            if alpha0 != 0 {
                self.blit_solid_span(ux, uy, 1, alpha0 as u16);
            }
            if alpha1 != 0 {
                self.blit_solid_span(ux + 1, uy, 1, alpha1 as u16);
            }
            return;
        }
        let bounds = ScreenIntRect::from_xywh(x, y, 2, 1).unwrap();
        let mask = Mask {
            image: [alpha0, alpha1],
            bounds,
            row_bytes: 2,
        };
        self.blit_mask(&mask, &bounds);
    }

    fn blit_anti_v2(&mut self, x: u32, y: u32, alpha0: AlphaU8, alpha1: AlphaU8) {
        if !matches!(self.solid_fast, SolidFast::None) {
            let ux = x as usize;
            let uy = y as usize;
            if alpha0 != 0 {
                self.blit_solid_span(ux, uy, 1, alpha0 as u16);
            }
            if alpha1 != 0 {
                self.blit_solid_span(ux, uy + 1, 1, alpha1 as u16);
            }
            return;
        }
        let bounds = ScreenIntRect::from_xywh(x, y, 1, 2).unwrap();
        let mask = Mask {
            image: [alpha0, alpha1],
            bounds,
            row_bytes: 1,
        };
        self.blit_mask(&mask, &bounds);
    }

    fn blit_rect(&mut self, rect: &ScreenIntRect) {
        if let Some(c) = self.memset2d_color {
            if self.is_mask {
                for y in 0..rect.height() {
                    let start = self
                        .pixmap
                        .offset(rect.x() as usize, (rect.y() + y) as usize);
                    let end = start + rect.width() as usize;
                    self.pixmap.data[start..end].fill(c.alpha());
                }
            } else {
                for y in 0..rect.height() {
                    let start = self
                        .pixmap
                        .offset(rect.x() as usize, (rect.y() + y) as usize);
                    let end = start + rect.width() as usize;
                    self.pixmap.pixels_mut()[start..end].fill(c);
                }
            }
            return;
        }

        if !matches!(self.solid_fast, SolidFast::None) {
            let ux = rect.x() as usize;
            let w = rect.width() as usize;
            for y in rect.y()..rect.bottom() {
                self.blit_solid_span(ux, y as usize, w, 255);
            }
            return;
        }

        let mask_ctx = self.mask.map(|c| c.mask_ctx()).unwrap_or_default();
        let pixmap_src = self.pixmap_src;
        let _ = self.ensure_rect_rp();
        let mut rp = self.blit_rect_rp.take().unwrap();
        rp.run(
            rect,
            pipeline::AAMaskCtx::default(),
            mask_ctx,
            pixmap_src,
            self.pixmap,
        );
        self.blit_rect_rp = Some(rp);
    }

    fn blit_mask(&mut self, mask: &Mask, clip: &ScreenIntRect) {
        if !matches!(self.solid_fast, SolidFast::None) {
            let shift = (mask.bounds.left() + mask.bounds.top() * mask.row_bytes) as usize;
            for y in clip.y()..clip.bottom() {
                let uy = y as usize;
                for x in clip.x()..clip.right() {
                    let off = (mask.row_bytes as usize * uy + x as usize) - shift;
                    let a = if off < 2 { mask.image[off] } else { 0 };
                    if a != 0 {
                        self.blit_solid_span(x as usize, uy, 1, a as u16);
                    }
                }
            }
            return;
        }

        let aa_mask_ctx = pipeline::AAMaskCtx {
            pixels: mask.image,
            stride: mask.row_bytes,
            shift: (mask.bounds.left() + mask.bounds.top() * mask.row_bytes) as usize,
        };

        let mask_ctx = self.mask.map(|c| c.mask_ctx()).unwrap_or_default();
        let pixmap_src = self.pixmap_src;
        let _ = self.ensure_mask_rp();
        let mut rp = self.blit_mask_rp.take().unwrap();
        rp.run(clip, aa_mask_ctx, mask_ctx, pixmap_src, self.pixmap);
        self.blit_mask_rp = Some(rp);
    }
}
