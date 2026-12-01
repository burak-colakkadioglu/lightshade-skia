#[allow(dead_code)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum SimdLevel {
    Baseline = 0,
    Avx2 = 1,
    Avx512 = 2,
}

#[cfg(all(feature = "std", feature = "simd", target_arch = "x86_64"))]
mod detect {
    use super::SimdLevel;
    use core::sync::atomic::{AtomicU8, Ordering};

    const UNINIT: u8 = 255;
    static CACHED: AtomicU8 = AtomicU8::new(UNINIT);

    #[cfg(test)]
    static TEST_OVERRIDE: AtomicU8 = AtomicU8::new(UNINIT);

    #[inline]
    pub fn simd_level() -> SimdLevel {
        #[cfg(test)]
        {
            let ov = TEST_OVERRIDE.load(Ordering::Relaxed);
            if ov != UNINIT {
                return from_u8(ov);
            }
        }
        let v = CACHED.load(Ordering::Relaxed);
        if v != UNINIT {
            return from_u8(v);
        }
        let detected = detect_runtime();
        CACHED.store(detected as u8, Ordering::Relaxed);
        detected
    }

    #[cfg(test)]
    pub fn set_test_override(level: Option<SimdLevel>) {
        TEST_OVERRIDE.store(level.map_or(UNINIT, |l| l as u8), Ordering::Relaxed);
    }

    #[inline(never)]
    fn detect_runtime() -> SimdLevel {
        if let Ok(val) = std::env::var("LIGHTSHADE_SKIA_SIMD") {
            match val.as_str() {
                "baseline" | "sse2" => return SimdLevel::Baseline,
                "avx2" if std::is_x86_feature_detected!("avx2")
                    && std::is_x86_feature_detected!("fma") =>
                {
                    return SimdLevel::Avx2;
                }
                _ => {}
            }
        }
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
        {
            SimdLevel::Avx512
        } else if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            SimdLevel::Avx2
        } else {
            SimdLevel::Baseline
        }
    }

    #[inline(always)]
    fn from_u8(v: u8) -> SimdLevel {
        match v {
            2 => SimdLevel::Avx512,
            1 => SimdLevel::Avx2,
            _ => SimdLevel::Baseline,
        }
    }
}

#[cfg(not(all(feature = "std", feature = "simd", target_arch = "x86_64")))]
mod detect {
    use super::SimdLevel;

    #[inline(always)]
    pub const fn simd_level() -> SimdLevel {
        SimdLevel::Baseline
    }
}

pub use detect::simd_level;

#[cfg(all(test, feature = "std", feature = "simd", target_arch = "x86_64"))]
pub(crate) use detect::set_test_override;

#[cfg(all(test, feature = "std", feature = "simd", target_arch = "x86_64"))]
mod tests {
    use super::*;
    use alloc::vec;
    use crate::{
        BlendMode, Color, FillRule, FilterQuality, GradientStop, LinearGradient, Mask, Paint,
        PathBuilder, Pattern, Pixmap, Point, RadialGradient, Rect, SpreadMode, Stroke, Transform,
    };

    fn render_scene(force_hq: bool) -> Pixmap {
        let mut pm = Pixmap::new(256, 256).unwrap();
        pm.fill(Color::from_rgba8(18, 22, 30, 255));

        let mut pb = PathBuilder::new();
        pb.move_to(20.0, 20.0);
        pb.cubic_to(110.0, 5.0, 240.0, 60.0, 230.0, 180.0);
        pb.cubic_to(180.0, 245.0, 40.0, 240.0, 20.0, 20.0);
        pb.close();
        let path = pb.finish().unwrap();

        let grad = LinearGradient::new(
            Point::from_xy(0.0, 0.0),
            Point::from_xy(256.0, 256.0),
            vec![
                GradientStop::new(0.0, Color::from_rgba8(90, 180, 255, 220)),
                GradientStop::new(0.5, Color::from_rgba8(240, 100, 180, 200)),
                GradientStop::new(1.0, Color::from_rgba8(255, 210, 90, 240)),
            ],
            SpreadMode::Pad,
            Transform::identity(),
        )
        .unwrap();

        let mut paint = Paint::default();
        paint.shader = grad;
        paint.anti_alias = true;
        paint.force_hq_pipeline = force_hq;
        pm.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);

        let rgrad = RadialGradient::new(
            Point::from_xy(140.0, 120.0),
            0.0,
            Point::from_xy(140.0, 120.0),
            95.0,
            vec![
                GradientStop::new(0.0, Color::from_rgba8(255, 255, 255, 190)),
                GradientStop::new(1.0, Color::from_rgba8(40, 80, 220, 0)),
            ],
            SpreadMode::Pad,
            Transform::identity(),
        )
        .unwrap();
        let mut rpaint = Paint::default();
        rpaint.shader = rgrad;
        rpaint.blend_mode = BlendMode::Screen;
        rpaint.anti_alias = true;
        rpaint.force_hq_pipeline = force_hq;
        pm.fill_rect(
            Rect::from_xywh(30.0, 30.0, 196.0, 196.0).unwrap(),
            &rpaint,
            Transform::identity(),
            None,
        );

        let mut src = Pixmap::new(32, 32).unwrap();
        src.fill(Color::from_rgba8(120, 240, 160, 180));
        let mut spaint = Paint::default();
        spaint.shader = Pattern::new(
            src.as_ref(),
            SpreadMode::Repeat,
            FilterQuality::Bilinear,
            0.85,
            Transform::from_scale(1.37, 1.23),
        );
        spaint.anti_alias = true;
        spaint.force_hq_pipeline = force_hq;

        let mut mask = Mask::new(256, 256).unwrap();
        mask.fill_path(&path, FillRule::Winding, true, Transform::identity());

        let mut stroke = Stroke::default();
        stroke.width = 5.5;
        pm.stroke_path(&path, &spaint, &stroke, Transform::identity(), Some(&mask));
        pm
    }

    #[test]
    fn runtime_simd_tiers_match_baseline() {
        set_test_override(None);
        let detected = simd_level();

        for force_hq in [false, true] {
            set_test_override(Some(SimdLevel::Baseline));
            let base = render_scene(force_hq);

            set_test_override(Some(detected));
            let fast = render_scene(force_hq);

            let max_diff = base
                .data()
                .iter()
                .zip(fast.data().iter())
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(
                max_diff <= 1,
                "tier {detected:?} diverged from baseline (force_hq={force_hq}, max_diff={max_diff})"
            );
        }
        set_test_override(None);
    }

    #[test]
    #[ignore]
    fn bench_simd_tiers() {
        use std::time::Instant;

        set_test_override(None);
        let detected = simd_level();

        let mut pb = PathBuilder::new();
        pb.move_to(40.0, 40.0);
        pb.cubic_to(400.0, 10.0, 900.0, 200.0, 920.0, 620.0);
        pb.cubic_to(700.0, 940.0, 120.0, 880.0, 40.0, 40.0);
        pb.close();
        let path = pb.finish().unwrap();

        let mut src = Pixmap::new(256, 256).unwrap();
        src.fill(Color::from_rgba8(100, 180, 240, 200));

        let mut sprite_src = Pixmap::new(1024, 1024).unwrap();
        sprite_src.fill(Color::from_rgba8(100, 180, 240, 200));
        {
            let run_sprite = |level: SimdLevel, opacity: f32| -> f64 {
                set_test_override(Some(level));
                let mut pm = Pixmap::new(1024, 1024).unwrap();
                let pp = crate::PixmapPaint {
                    opacity,
                    blend_mode: BlendMode::SourceOver,
                    quality: FilterQuality::Nearest,
                };
                for _ in 0..5 {
                    pm.draw_pixmap(0, 0, sprite_src.as_ref(), &pp, Transform::identity(), None);
                }
                let iters = 40;
                let t0 = Instant::now();
                for _ in 0..iters {
                    pm.draw_pixmap(0, 0, sprite_src.as_ref(), &pp, Transform::identity(), None);
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                std::hint::black_box(pm.data()[0]);
                ms
            };
            for &(label, op) in &[("sprite_1to1_over_1024", 1.0f32), ("sprite_1to1_opac_1024", 0.7f32)] {
                let base_ms = run_sprite(SimdLevel::Baseline, op);
                let fast_ms = run_sprite(detected, op);
                std::eprintln!(
                    "{label:26} baseline={base_ms:.3}ms  {detected:?}={fast_ms:.3}ms  speedup={:.2}x",
                    base_ms / fast_ms
                );
            }
        }

        for &(label, force_hq, mode) in &[
            ("lowp_solid_alpha_1024", false, 0u8),
            ("lowp_linear_grad_1024", false, 1u8),
            ("highp_linear_grad_1024", true, 1u8),
            ("highp_bilinear_blit_1024", true, 2u8),
        ] {
            let run = |level: SimdLevel| -> f64 {
                set_test_override(Some(level));
                let mut pm = Pixmap::new(1024, 1024).unwrap();
                let mut paint = Paint::default();
                paint.anti_alias = true;
                paint.force_hq_pipeline = force_hq;
                match mode {
                    0 => paint.set_color_rgba8(80, 140, 255, 160),
                    1 => {
                        paint.shader = LinearGradient::new(
                            Point::from_xy(0.0, 0.0),
                            Point::from_xy(1024.0, 1024.0),
                            vec![
                                GradientStop::new(0.0, Color::from_rgba8(90, 180, 255, 220)),
                                GradientStop::new(0.5, Color::from_rgba8(240, 100, 180, 200)),
                                GradientStop::new(1.0, Color::from_rgba8(255, 210, 90, 240)),
                            ],
                            SpreadMode::Pad,
                            Transform::identity(),
                        )
                        .unwrap();
                    }
                    _ => {
                        paint.shader = Pattern::new(
                            src.as_ref(),
                            SpreadMode::Repeat,
                            FilterQuality::Bilinear,
                            0.85,
                            Transform::from_scale(1.37, 1.23),
                        );
                    }
                }
                for _ in 0..5 {
                    pm.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
                }
                let iters = 40;
                let t0 = Instant::now();
                for _ in 0..iters {
                    pm.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                std::hint::black_box(pm.data()[0]);
                ms
            };

            let base_ms = run(SimdLevel::Baseline);
            let fast_ms = run(detected);
            let speedup = base_ms / fast_ms;
            std::eprintln!(
                "{label:26} baseline={base_ms:.3}ms  {detected:?}={fast_ms:.3}ms  speedup={speedup:.2}x"
            );
        }
        set_test_override(None);
    }
}
