#[cfg(all(not(feature = "std"), feature = "no-std-float"))]
use tiny_skia_path::NoStdFloat;

use crate::pipeline::solid;
use crate::{
    BlendMode, ColorSpace, FillRule, Mask, Paint, Path, PathBuilder, PixmapMut,
    PremultipliedColorU8, Rect, Shader, Stroke, Transform,
};

const KAPPA: f32 = 0.552_284_8;

pub fn build_rounded_rect_path(rect: Rect, radius: f32) -> Option<Path> {
    let x = rect.x();
    let y = rect.y();
    let w = rect.width();
    let h = rect.height();
    let r = radius.clamp(0.0, (w * 0.5).min(h * 0.5));
    if r <= 0.0 {
        return Some(PathBuilder::from_rect(rect));
    }
    let k = r * KAPPA;
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    pb.line_to(x, y + r);
    pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    pb.close();
    pb.finish()
}

#[inline(always)]
fn cov_to_u16(cov: f32) -> u16 {
    (cov.clamp(0.0, 1.0) * 255.0 + 0.5) as u16
}

#[inline(always)]
fn blend_pixel(
    dst: &mut PremultipliedColorU8,
    color: PremultipliedColorU8,
    is_source: bool,
    cov: u16,
    mask_a: u8,
) {
    if cov == 0 || mask_a == 0 {
        return;
    }
    let eff = if mask_a == 255 {
        cov
    } else {
        solid::div255_lowp(cov * mask_a as u16)
    };
    if eff == 0 {
        return;
    }
    if is_source {
        if mask_a == 255 {
            *dst = if eff == 255 {
                color
            } else {
                solid::blend_solid_lerp_pixel(color, *dst, eff)
            };
        } else {
            let sc = solid::scale_color(color, mask_a as u16);
            *dst = if cov == 255 {
                sc
            } else {
                solid::blend_solid_lerp_pixel(sc, *dst, cov)
            };
        }
    } else {
        let sc = if eff == 255 {
            color
        } else {
            solid::scale_color(color, eff)
        };
        *dst = solid::blend_solid_src_over_pixel(sc, *dst);
    }
}

#[inline(always)]
fn blend_span(
    dst_row: &mut [PremultipliedColorU8],
    mask_row: Option<&[u8]>,
    color: PremultipliedColorU8,
    is_source: bool,
    cov: u16,
) {
    if cov == 0 || dst_row.is_empty() {
        return;
    }
    if let Some(m) = mask_row {
        for (d, &ma) in dst_row.iter_mut().zip(m.iter()) {
            blend_pixel(d, color, is_source, cov, ma);
        }
        return;
    }
    if is_source {
        solid::solid_lerp_span(dst_row, color, cov);
    } else {
        let sc = if cov == 255 {
            color
        } else {
            solid::scale_color(color, cov)
        };
        solid::solid_src_over_span(dst_row, sc);
    }
}

#[inline(always)]
fn extract_fast_params(
    paint: &Paint,
    transform: Transform,
    mask: Option<&Mask>,
    dst_w: u32,
    dst_h: u32,
) -> Option<(PremultipliedColorU8, bool, f32, f32, f32)> {
    if !paint.anti_alias || paint.force_hq_pipeline || paint.colorspace != ColorSpace::Linear {
        return None;
    }
    if transform.kx != 0.0
        || transform.ky != 0.0
        || transform.sx <= 0.0
        || !transform.sx.is_finite()
        || !transform.sy.is_finite()
        || !transform.tx.is_finite()
        || !transform.ty.is_finite()
        || (transform.sx - transform.sy).abs() > 1e-4
    {
        return None;
    }
    let Shader::SolidColor(ref c) = paint.shader else {
        return None;
    };
    let is_source = match paint.blend_mode {
        BlendMode::Source => true,
        BlendMode::SourceOver => false,
        _ => return None,
    };
    if let Some(m) = mask {
        if m.width() != dst_w || m.height() != dst_h {
            return None;
        }
    }
    let premul = c.premultiply().to_color_u8();
    let eff_source = is_source || (premul.alpha() == 255 && mask.is_none());
    Some((premul, eff_source, transform.sx, transform.tx, transform.ty))
}

#[inline(always)]
fn rrect_sdf(cx: f32, cy: f32, half_w: f32, half_h: f32, mid_x: f32, mid_y: f32, r: f32) -> f32 {
    let qx = (cx - mid_x).abs() - (half_w - r);
    let qy = (cy - mid_y).abs() - (half_h - r);
    let out_x = qx.max(0.0);
    let out_y = qy.max(0.0);
    let outside = (out_x * out_x + out_y * out_y).sqrt();
    let inside = qx.max(qy).min(0.0);
    outside + inside - r
}

pub fn fill_rounded_rect(
    dst: &mut PixmapMut,
    rect: Rect,
    radius: f32,
    paint: &Paint,
    transform: Transform,
    mask: Option<&Mask>,
) {
    let dst_w = dst.width();
    let dst_h = dst.height();
    let Some((color, is_source, scale, tx, ty)) =
        extract_fast_params(paint, transform, mask, dst_w, dst_h)
    else {
        if let Some(path) = build_rounded_rect_path(rect, radius) {
            dst.fill_path(&path, paint, FillRule::Winding, transform, mask);
        }
        return;
    };

    if !is_source && color.alpha() == 0 {
        return;
    }

    let x0 = rect.left() * scale + tx;
    let y0 = rect.top() * scale + ty;
    let x1 = rect.right() * scale + tx;
    let y1 = rect.bottom() * scale + ty;
    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 0.0 || h <= 0.0 {
        return;
    }

    let iy0 = (y0.floor() as i32 - 1).max(0);
    let iy1 = (y1.ceil() as i32 + 1).min(dst_h as i32);
    let ix0 = (x0.floor() as i32 - 1).max(0);
    let ix1 = (x1.ceil() as i32 + 1).min(dst_w as i32);
    if ix0 >= ix1 || iy0 >= iy1 {
        return;
    }

    let r = (radius * scale).clamp(0.0, (w * 0.5).min(h * 0.5));
    let half_w = w * 0.5;
    let half_h = h * 0.5;
    let mid_x = (x0 + x1) * 0.5;
    let mid_y = (y0 + y1) * 0.5;

    let inner_l = x0 + r;
    let inner_r = x1 - r;
    let inner_t = y0 + r;
    let inner_b = y1 - r;
    let r_out = r + 0.5;
    let r_in = (r - 0.5).max(0.0);
    let r_out_sq = r_out * r_out;
    let r_in_sq = r_in * r_in;

    let body_x0 = ((x0 + 0.5).ceil() as i32).clamp(ix0, ix1);
    let body_x1 = ((x1 - 0.5).floor() as i32).clamp(body_x0, ix1);

    let stride = dst_w as usize;
    let mask_data = mask.map(|m| m.data());
    let pixels = dst.pixels_mut();
    let total_rows = (iy1 - iy0) as usize;
    #[cfg(feature = "parallel")]
    let total_px = (ix1 - ix0) as usize * total_rows;

    let render_strip = |strip_pixels: &mut [PremultipliedColorU8], ry0: usize, ry1: usize| {
        for py in (iy0 + ry0 as i32)..(iy0 + ry1 as i32) {
            let cy = py as f32 + 0.5;
            let abs_row = py as usize * stride;
            let loc_row = (py - iy0 - ry0 as i32) as usize * stride;

            if cy >= inner_t && cy <= inner_b {
                let v_cov_f = ((cy - y0 + 0.5).min(y1 - cy + 0.5)).clamp(0.0, 1.0);
                let v_cov = cov_to_u16(v_cov_f);
                if v_cov == 0 {
                    continue;
                }
                for px in ix0..body_x0 {
                    let cx = px as f32 + 0.5;
                    let h_cov = ((cx - x0 + 0.5).min(x1 - cx + 0.5)).clamp(0.0, 1.0);
                    let cov = cov_to_u16(h_cov * v_cov_f);
                    let ma = mask_data.map_or(255, |m| m[abs_row + px as usize]);
                    blend_pixel(&mut strip_pixels[loc_row + px as usize], color, is_source, cov, ma);
                }
                if body_x1 > body_x0 {
                    let ls0 = loc_row + body_x0 as usize;
                    let ls1 = loc_row + body_x1 as usize;
                    let ms0 = abs_row + body_x0 as usize;
                    let ms1 = abs_row + body_x1 as usize;
                    let m_slice = mask_data.map(|m| &m[ms0..ms1]);
                    blend_span(&mut strip_pixels[ls0..ls1], m_slice, color, is_source, v_cov);
                }
                for px in body_x1..ix1 {
                    let cx = px as f32 + 0.5;
                    let h_cov = ((cx - x0 + 0.5).min(x1 - cx + 0.5)).clamp(0.0, 1.0);
                    let cov = cov_to_u16(h_cov * v_cov_f);
                    let ma = mask_data.map_or(255, |m| m[abs_row + px as usize]);
                    blend_pixel(&mut strip_pixels[loc_row + px as usize], color, is_source, cov, ma);
                }
            } else {
                let dy = if cy < inner_t { inner_t - cy } else { cy - inner_b };
                let dy_sq = dy * dy;
                if dy_sq >= r_out_sq {
                    continue;
                }
                let out_dx = (r_out_sq - dy_sq).sqrt();
                let row_l = ((inner_l - out_dx).floor() as i32).clamp(ix0, ix1);
                let row_r = ((inner_r + out_dx).ceil() as i32 + 1).clamp(row_l, ix1);

                if dy_sq < r_in_sq {
                    let in_dx = (r_in_sq - dy_sq).sqrt();
                    let solid_l = ((inner_l - in_dx).ceil() as i32).clamp(row_l, row_r);
                    let solid_r = ((inner_r + in_dx).floor() as i32).clamp(solid_l, row_r);

                    for px in row_l..solid_l {
                        let cx = px as f32 + 0.5;
                        let sd = rrect_sdf(cx, cy, half_w, half_h, mid_x, mid_y, r);
                        let cov = cov_to_u16(0.5 - sd);
                        let ma = mask_data.map_or(255, |m| m[abs_row + px as usize]);
                        blend_pixel(&mut strip_pixels[loc_row + px as usize], color, is_source, cov, ma);
                    }
                    if solid_r > solid_l {
                        let ls0 = loc_row + solid_l as usize;
                        let ls1 = loc_row + solid_r as usize;
                        let ms0 = abs_row + solid_l as usize;
                        let ms1 = abs_row + solid_r as usize;
                        let m_slice = mask_data.map(|m| &m[ms0..ms1]);
                        blend_span(&mut strip_pixels[ls0..ls1], m_slice, color, is_source, 255);
                    }
                    for px in solid_r..row_r {
                        let cx = px as f32 + 0.5;
                        let sd = rrect_sdf(cx, cy, half_w, half_h, mid_x, mid_y, r);
                        let cov = cov_to_u16(0.5 - sd);
                        let ma = mask_data.map_or(255, |m| m[abs_row + px as usize]);
                        blend_pixel(&mut strip_pixels[loc_row + px as usize], color, is_source, cov, ma);
                    }
                } else {
                    let flat_l = (inner_l.ceil() as i32).clamp(row_l, row_r);
                    let flat_r = (inner_r.floor() as i32).clamp(flat_l, row_r);
                    for px in row_l..flat_l {
                        let cx = px as f32 + 0.5;
                        let sd = rrect_sdf(cx, cy, half_w, half_h, mid_x, mid_y, r);
                        let cov = cov_to_u16(0.5 - sd);
                        let ma = mask_data.map_or(255, |m| m[abs_row + px as usize]);
                        blend_pixel(&mut strip_pixels[loc_row + px as usize], color, is_source, cov, ma);
                    }
                    if flat_r > flat_l {
                        let v_cov = cov_to_u16(((cy - y0 + 0.5).min(y1 - cy + 0.5)).clamp(0.0, 1.0));
                        if v_cov != 0 {
                            let ls0 = loc_row + flat_l as usize;
                            let ls1 = loc_row + flat_r as usize;
                            let ms0 = abs_row + flat_l as usize;
                            let ms1 = abs_row + flat_r as usize;
                            let m_slice = mask_data.map(|m| &m[ms0..ms1]);
                            blend_span(&mut strip_pixels[ls0..ls1], m_slice, color, is_source, v_cov);
                        }
                    }
                    for px in flat_r..row_r {
                        let cx = px as f32 + 0.5;
                        let sd = rrect_sdf(cx, cy, half_w, half_h, mid_x, mid_y, r);
                        let cov = cov_to_u16(0.5 - sd);
                        let ma = mask_data.map_or(255, |m| m[abs_row + px as usize]);
                        blend_pixel(&mut strip_pixels[loc_row + px as usize], color, is_source, cov, ma);
                    }
                }
            }
        }
    };

    #[cfg(feature = "parallel")]
    if total_rows >= 64 && total_px >= 260_000 && crate::parallel::max_threads() > 1 {
        let dst_addr = pixels.as_mut_ptr() as usize;
        crate::parallel::parallel_rows(total_rows, 16, |ry0, ry1| {
            let start = (iy0 as usize + ry0) * stride;
            let len = (ry1 - ry0) * stride;
            let strip = unsafe {
                core::slice::from_raw_parts_mut(
                    (dst_addr as *mut PremultipliedColorU8).add(start),
                    len,
                )
            };
            render_strip(strip, ry0, ry1);
        });
        return;
    }

    let start = iy0 as usize * stride;
    render_strip(&mut pixels[start..start + total_rows * stride], 0, total_rows);
}

pub fn stroke_rounded_rect(
    dst: &mut PixmapMut,
    rect: Rect,
    radius: f32,
    paint: &Paint,
    stroke: &Stroke,
    transform: Transform,
    mask: Option<&Mask>,
) {
    if stroke.width <= 0.0 || stroke.dash.is_some() {
        if let Some(path) = build_rounded_rect_path(rect, radius) {
            dst.stroke_path(&path, paint, stroke, transform, mask);
        }
        return;
    }

    let dst_w = dst.width();
    let dst_h = dst.height();
    let Some((color, is_source, scale, tx, ty)) =
        extract_fast_params(paint, transform, mask, dst_w, dst_h)
    else {
        if let Some(path) = build_rounded_rect_path(rect, radius) {
            dst.stroke_path(&path, paint, stroke, transform, mask);
        }
        return;
    };

    if !is_source && color.alpha() == 0 {
        return;
    }

    let x0 = rect.left() * scale + tx;
    let y0 = rect.top() * scale + ty;
    let x1 = rect.right() * scale + tx;
    let y1 = rect.bottom() * scale + ty;
    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 0.0 || h <= 0.0 {
        return;
    }

    let sw = stroke.width * scale;
    let hw = sw * 0.5;
    let r = (radius * scale).clamp(0.0, (w * 0.5).min(h * 0.5));
    let half_w = w * 0.5;
    let half_h = h * 0.5;
    let mid_x = (x0 + x1) * 0.5;
    let mid_y = (y0 + y1) * 0.5;

    let pad = hw + 1.5;
    let iy0 = ((y0 - pad).floor() as i32).max(0);
    let iy1 = ((y1 + pad).ceil() as i32).min(dst_h as i32);
    let ix0 = ((x0 - pad).floor() as i32).max(0);
    let ix1 = ((x1 + pad).ceil() as i32).min(dst_w as i32);
    if ix0 >= ix1 || iy0 >= iy1 {
        return;
    }

    let inner_l = x0 + r;
    let inner_r = x1 - r;
    let inner_t = y0 + r;
    let inner_b = y1 - r;
    let peak = sw.min(1.0);
    let eff_hw = hw.max(0.5);
    let r_out = r + eff_hw + 0.5;
    let r_in = (r - eff_hw - 0.5).max(0.0);
    let r_out_sq = r_out * r_out;
    let r_in_sq = r_in * r_in;

    let band_t = y0 + r.max(eff_hw) + 1.5;
    let band_b = y1 - r.max(eff_hw) - 1.5;
    let left_end = ((x0 + eff_hw + 1.5).ceil() as i32).clamp(ix0, ix1);
    let right_start = ((x1 - eff_hw - 1.5).floor() as i32).clamp(left_end, ix1);
    let flat_x0 = ((x0 + r.max(eff_hw) + 1.0).ceil() as i32).clamp(ix0, ix1);
    let flat_x1 = ((x1 - r.max(eff_hw) - 1.0).floor() as i32).clamp(flat_x0, ix1);

    let stride = dst_w as usize;
    let mask_data = mask.map(|m| m.data());
    let pixels = dst.pixels_mut();

    for py in iy0..iy1 {
        let cy = py as f32 + 0.5;
        let row_off = py as usize * stride;

        if cy >= band_t && cy <= band_b && left_end < right_start {
            for px in ix0..left_end {
                let cx = px as f32 + 0.5;
                let d = (cx - x0).abs();
                let cov = cov_to_u16(((eff_hw - d + 0.5).clamp(0.0, 1.0)) * peak);
                let ma = mask_data.map_or(255, |m| m[row_off + px as usize]);
                blend_pixel(&mut pixels[row_off + px as usize], color, is_source, cov, ma);
            }
            for px in right_start..ix1 {
                let cx = px as f32 + 0.5;
                let d = (cx - x1).abs();
                let cov = cov_to_u16(((eff_hw - d + 0.5).clamp(0.0, 1.0)) * peak);
                let ma = mask_data.map_or(255, |m| m[row_off + px as usize]);
                blend_pixel(&mut pixels[row_off + px as usize], color, is_source, cov, ma);
            }
        } else {
            let dy = if cy < inner_t {
                inner_t - cy
            } else if cy > inner_b {
                cy - inner_b
            } else {
                0.0
            };
            let dy_sq = dy * dy;
            if dy_sq >= r_out_sq {
                continue;
            }
            let out_dx = (r_out_sq - dy_sq).sqrt();
            let row_l = ((inner_l - out_dx).floor() as i32).clamp(ix0, ix1);
            let row_r = ((inner_r + out_dx).ceil() as i32 + 1).clamp(row_l, ix1);

            if dy_sq < r_in_sq {
                let in_dx = (r_in_sq - dy_sq).sqrt();
                let hole_l = ((inner_l - in_dx).ceil() as i32).clamp(row_l, row_r);
                let hole_r = ((inner_r + in_dx).floor() as i32).clamp(hole_l, row_r);

                for px in row_l..hole_l {
                    let cx = px as f32 + 0.5;
                    let sd = rrect_sdf(cx, cy, half_w, half_h, mid_x, mid_y, r);
                    let cov = cov_to_u16(((eff_hw - sd.abs() + 0.5).clamp(0.0, 1.0)) * peak);
                    let ma = mask_data.map_or(255, |m| m[row_off + px as usize]);
                    blend_pixel(&mut pixels[row_off + px as usize], color, is_source, cov, ma);
                }
                for px in hole_r..row_r {
                    let cx = px as f32 + 0.5;
                    let sd = rrect_sdf(cx, cy, half_w, half_h, mid_x, mid_y, r);
                    let cov = cov_to_u16(((eff_hw - sd.abs() + 0.5).clamp(0.0, 1.0)) * peak);
                    let ma = mask_data.map_or(255, |m| m[row_off + px as usize]);
                    blend_pixel(&mut pixels[row_off + px as usize], color, is_source, cov, ma);
                }
            } else {
                let fl = flat_x0.clamp(row_l, row_r);
                let fr = flat_x1.clamp(fl, row_r);
                for px in row_l..fl {
                    let cx = px as f32 + 0.5;
                    let sd = rrect_sdf(cx, cy, half_w, half_h, mid_x, mid_y, r);
                    let cov = cov_to_u16(((eff_hw - sd.abs() + 0.5).clamp(0.0, 1.0)) * peak);
                    let ma = mask_data.map_or(255, |m| m[row_off + px as usize]);
                    blend_pixel(&mut pixels[row_off + px as usize], color, is_source, cov, ma);
                }
                if fr > fl {
                    let d_edge = (cy - y0).abs().min((cy - y1).abs());
                    let cov = cov_to_u16(((eff_hw - d_edge + 0.5).clamp(0.0, 1.0)) * peak);
                    if cov != 0 {
                        let s0 = row_off + fl as usize;
                        let s1 = row_off + fr as usize;
                        let m_slice = mask_data.map(|m| &m[s0..s1]);
                        blend_span(&mut pixels[s0..s1], m_slice, color, is_source, cov);
                    }
                }
                for px in fr..row_r {
                    let cx = px as f32 + 0.5;
                    let sd = rrect_sdf(cx, cy, half_w, half_h, mid_x, mid_y, r);
                    let cov = cov_to_u16(((eff_hw - sd.abs() + 0.5).clamp(0.0, 1.0)) * peak);
                    let ma = mask_data.map_or(255, |m| m[row_off + px as usize]);
                    blend_pixel(&mut pixels[row_off + px as usize], color, is_source, cov, ma);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Color, Pixmap};

    #[test]
    fn analytic_rrect_fill_and_stroke_match_path() {
        let rect = Rect::from_xywh(16.0, 20.0, 220.0, 96.0).unwrap();
        let radius = 18.0;
        let path = build_rounded_rect_path(rect, radius).unwrap();

        let mut paint = Paint::default();
        paint.anti_alias = true;
        paint.set_color_rgba8(60, 140, 240, 190);

        let mut a = Pixmap::new(256, 140).unwrap();
        let mut b = Pixmap::new(256, 140).unwrap();
        a.fill(Color::from_rgba8(14, 16, 22, 255));
        b.fill(Color::from_rgba8(14, 16, 22, 255));

        a.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        b.fill_rounded_rect(rect, radius, &paint, Transform::identity(), None);

        let mut stroke = Stroke::default();
        stroke.width = 2.0;
        let mut spaint = Paint::default();
        spaint.anti_alias = true;
        spaint.set_color_rgba8(255, 255, 255, 160);

        a.stroke_path(&path, &spaint, &stroke, Transform::identity(), None);
        b.stroke_rounded_rect(rect, radius, &spaint, &stroke, Transform::identity(), None);

        let mut diff_px = 0usize;
        let mut total_abs = 0u64;
        for (pa, pb) in a.pixels().iter().zip(b.pixels().iter()) {
            let d = pa.red().abs_diff(pb.red())
                .max(pa.green().abs_diff(pb.green()))
                .max(pa.blue().abs_diff(pb.blue()))
                .max(pa.alpha().abs_diff(pb.alpha()));
            if d > 0 {
                diff_px += 1;
                total_abs += d as u64;
            }
        }
        let mean_diff = total_abs as f64 / (256.0 * 140.0);
        assert!(
            mean_diff < 0.35,
            "analytic rrect diverged too far from path: diff_px={diff_px}, mean_diff={mean_diff:.4}"
        );
    }

    #[cfg(feature = "std")]
    #[test]
    #[ignore]
    fn bench_analytic_rrect() {
        use std::time::Instant;

        let rect = Rect::from_xywh(32.0, 32.0, 960.0, 480.0).unwrap();
        let radius = 24.0;
        let path = build_rounded_rect_path(rect, radius).unwrap();

        let mut paint = Paint::default();
        paint.anti_alias = true;
        paint.set_color_rgba8(42, 46, 58, 210);

        let mut stroke = Stroke::default();
        stroke.width = 2.0;
        let mut spaint = Paint::default();
        spaint.anti_alias = true;
        spaint.set_color_rgba8(255, 255, 255, 80);

        let iters = 120;
        let mut pm = Pixmap::new(1024, 560).unwrap();

        for _ in 0..5 {
            pm.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            pm.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        }
        let fill_path_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        for _ in 0..5 {
            pm.fill_rounded_rect(rect, radius, &paint, Transform::identity(), None);
        }
        let t1 = Instant::now();
        for _ in 0..iters {
            pm.fill_rounded_rect(rect, radius, &paint, Transform::identity(), None);
        }
        let fill_rrect_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        for _ in 0..5 {
            pm.stroke_path(&path, &spaint, &stroke, Transform::identity(), None);
        }
        let t2 = Instant::now();
        for _ in 0..iters {
            pm.stroke_path(&path, &spaint, &stroke, Transform::identity(), None);
        }
        let stroke_path_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

        for _ in 0..5 {
            pm.stroke_rounded_rect(rect, radius, &spaint, &stroke, Transform::identity(), None);
        }
        let t3 = Instant::now();
        for _ in 0..iters {
            pm.stroke_rounded_rect(rect, radius, &spaint, &stroke, Transform::identity(), None);
        }
        let stroke_rrect_us = t3.elapsed().as_secs_f64() * 1e6 / iters as f64;

        std::hint::black_box(pm.data()[0]);
        std::eprintln!(
            "rrect_fill_960x480    path={fill_path_us:7.1}us  analytic={fill_rrect_us:7.1}us  speedup={:.2}x",
            fill_path_us / fill_rrect_us
        );
        std::eprintln!(
            "rrect_stroke_960x480  path={stroke_path_us:7.1}us  analytic={stroke_rrect_us:7.1}us  speedup={:.2}x",
            stroke_path_us / stroke_rrect_us
        );
    }
}
