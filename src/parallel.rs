#[cfg(feature = "parallel")]
mod imp {
    use core::cell::Cell;
    use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::thread_local;

    const MAX_THREADS: usize = 8;
    const SPIN_ITERS: usize = 128;

    #[repr(C)]
    struct Job {
        func: fn(*const (), usize, usize),
        data: *const (),
        total_rows: usize,
        strips: usize,
        next_strip: AtomicUsize,
        done_workers: AtomicUsize,
    }

    struct Shared {
        gen: AtomicU64,
        parked: AtomicUsize,
        state: Mutex<(u64, usize)>,
        cv: Condvar,
    }

    struct Pool {
        workers: usize,
        busy: AtomicBool,
        shared: Arc<Shared>,
    }

    static POOL: OnceLock<Pool> = OnceLock::new();
    static CONFIGURED_THREADS: AtomicUsize = AtomicUsize::new(0);
    #[cfg(test)]
    static TEST_SINGLE: AtomicBool = AtomicBool::new(false);

    thread_local! {
        static IN_PARALLEL: Cell<bool> = const { Cell::new(false) };
    }

    #[cfg(test)]
    pub fn set_test_single(single: bool) {
        TEST_SINGLE.store(single, Ordering::Relaxed);
    }

    struct BusyGuard<'a>(&'a AtomicBool);
    impl Drop for BusyGuard<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
            IN_PARALLEL.with(|c| c.set(false));
        }
    }

    fn configured_thread_count() -> usize {
        let cached = CONFIGURED_THREADS.load(Ordering::Relaxed);
        if cached != 0 {
            return cached;
        }
        let count = std::env::var("LIGHTSHADE_SKIA_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(1, MAX_THREADS))
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .clamp(1, MAX_THREADS)
            });
        CONFIGURED_THREADS.store(count, Ordering::Relaxed);
        count
    }

    fn init_pool() -> Pool {
        let total = configured_thread_count();
        let workers = total.saturating_sub(1);
        let shared = Arc::new(Shared {
            gen: AtomicU64::new(0),
            parked: AtomicUsize::new(0),
            state: Mutex::new((0, 0)),
            cv: Condvar::new(),
        });

        for idx in 0..workers {
            let sh = Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name(std::format!("lightshade-skia-{idx}"))
                .spawn(move || worker_loop(sh));
        }

        Pool {
            workers,
            busy: AtomicBool::new(false),
            shared,
        }
    }

    fn worker_loop(shared: Arc<Shared>) {
        let mut last_gen = 0u64;
        loop {
            let mut cur_gen = shared.gen.load(Ordering::Acquire);
            if cur_gen == last_gen {
                for _ in 0..SPIN_ITERS {
                    core::hint::spin_loop();
                    cur_gen = shared.gen.load(Ordering::Acquire);
                    if cur_gen != last_gen {
                        break;
                    }
                }
            }

            let job_addr = {
                let mut guard = shared.state.lock().unwrap();
                if guard.0 == last_gen {
                    shared.parked.fetch_add(1, Ordering::Relaxed);
                    guard = shared.cv.wait_while(guard, |s| s.0 == last_gen).unwrap();
                    shared.parked.fetch_sub(1, Ordering::Relaxed);
                }
                last_gen = guard.0;
                guard.1
            };

            if job_addr != 0 {
                let job = unsafe { &*(job_addr as *const Job) };
                run_strips(job);
                job.done_workers.fetch_sub(1, Ordering::Release);
            }
        }
    }

    #[inline(always)]
    fn run_strips(job: &Job) {
        loop {
            let idx = job.next_strip.fetch_add(1, Ordering::Relaxed);
            if idx >= job.strips {
                break;
            }
            let y0 = idx * job.total_rows / job.strips;
            let y1 = (idx + 1) * job.total_rows / job.strips;
            if y0 < y1 {
                (job.func)(job.data, y0, y1);
            }
        }
    }

    #[inline(always)]
    pub fn max_threads() -> usize {
        #[cfg(test)]
        if TEST_SINGLE.load(Ordering::Relaxed) {
            return 1;
        }
        configured_thread_count()
    }

    pub fn parallel_rows<F>(total_rows: usize, min_rows_per_strip: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total_rows == 0 {
            return;
        }
        let max_t = max_threads();
        if max_t <= 1
            || total_rows < min_rows_per_strip * 2
            || IN_PARALLEL.with(|c| c.get())
        {
            f(0, total_rows);
            return;
        }

        let pool = POOL.get_or_init(init_pool);
        if pool.workers == 0
            || pool
                .busy
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
        {
            f(0, total_rows);
            return;
        }

        IN_PARALLEL.with(|c| c.set(true));
        let _guard = BusyGuard(&pool.busy);

        let total_threads = pool.workers + 1;
        let max_strips = (total_rows / min_rows_per_strip.max(1)).max(1);
        let strips = max_strips.min(total_threads * 2);

        fn trampoline<F: Fn(usize, usize) + Sync>(ptr: *const (), y0: usize, y1: usize) {
            let f = unsafe { &*(ptr as *const F) };
            f(y0, y1);
        }

        let job = Job {
            func: trampoline::<F>,
            data: (&f as *const F) as *const (),
            total_rows,
            strips,
            next_strip: AtomicUsize::new(0),
            done_workers: AtomicUsize::new(pool.workers),
        };

        let job_addr = (&job as *const Job) as usize;
        {
            let mut guard = pool.shared.state.lock().unwrap();
            let next_gen = guard.0.wrapping_add(1);
            guard.0 = next_gen;
            guard.1 = job_addr;
            pool.shared.gen.store(next_gen, Ordering::Release);
            if pool.shared.parked.load(Ordering::Relaxed) > 0 {
                pool.shared.cv.notify_all();
            }
        }

        run_strips(&job);

        while job.done_workers.load(Ordering::Acquire) != 0 {
            core::hint::spin_loop();
        }

        {
            let mut guard = pool.shared.state.lock().unwrap();
            guard.1 = 0;
        }
    }
}

#[cfg(not(feature = "parallel"))]
mod imp {
    #[inline(always)]
    #[allow(dead_code)]
    pub const fn max_threads() -> usize {
        1
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub fn parallel_rows<F>(total_rows: usize, _min_rows_per_strip: usize, f: F)
    where
        F: Fn(usize, usize),
    {
        if total_rows > 0 {
            f(0, total_rows);
        }
    }
}

#[allow(unused_imports)]
pub use imp::{max_threads, parallel_rows};

#[cfg(all(test, feature = "parallel"))]
mod tests {
    use super::imp::set_test_single;
    use crate::{
        BlendMode, Color, FillRule, FilterQuality, GradientStop, LinearGradient, Mask, Paint,
        PathBuilder, Pixmap, PixmapPaint, Point, RadialGradient, Rect, SpreadMode, Transform,
    };
    use alloc::vec;

    fn render_large_scene() -> Pixmap {
        let mut pm = Pixmap::new(640, 640).unwrap();
        pm.fill(Color::from_rgba8(12, 14, 20, 255));

        let lg = LinearGradient::new(
            Point::from_xy(0.0, 0.0),
            Point::from_xy(640.0, 640.0),
            vec![
                GradientStop::new(0.0, Color::from_rgba8(70, 130, 255, 210)),
                GradientStop::new(0.5, Color::from_rgba8(220, 90, 180, 190)),
                GradientStop::new(1.0, Color::from_rgba8(255, 200, 80, 220)),
            ],
            SpreadMode::Pad,
            Transform::identity(),
        )
        .unwrap();
        let mut p1 = Paint::default();
        p1.shader = lg;
        pm.fill_rect(
            Rect::from_xywh(0.0, 0.0, 640.0, 640.0).unwrap(),
            &p1,
            Transform::identity(),
            None,
        );

        let cg = RadialGradient::new(
            Point::from_xy(260.0, 260.0),
            20.0,
            Point::from_xy(360.0, 340.0),
            240.0,
            vec![
                GradientStop::new(0.0, Color::from_rgba8(255, 255, 255, 180)),
                GradientStop::new(1.0, Color::from_rgba8(30, 60, 180, 0)),
            ],
            SpreadMode::Pad,
            Transform::identity(),
        )
        .unwrap();
        let mut p2 = Paint::default();
        p2.shader = cg;
        p2.blend_mode = BlendMode::Screen;
        pm.fill_rect(
            Rect::from_xywh(40.0, 40.0, 560.0, 560.0).unwrap(),
            &p2,
            Transform::identity(),
            None,
        );

        let mut src = Pixmap::new(600, 600).unwrap();
        src.fill(Color::from_rgba8(80, 200, 140, 120));
        pm.draw_pixmap(
            20,
            20,
            src.as_ref(),
            &PixmapPaint {
                opacity: 0.75,
                blend_mode: BlendMode::SourceOver,
                quality: FilterQuality::Nearest,
            },
            Transform::identity(),
            None,
        );
        pm.draw_pixmap(
            0,
            0,
            src.as_ref(),
            &PixmapPaint {
                opacity: 0.4,
                blend_mode: BlendMode::SourceOver,
                quality: FilterQuality::Bilinear,
            },
            Transform::from_scale(1.06, 1.06),
            None,
        );

        let mut rp = Paint::default();
        rp.anti_alias = true;
        rp.set_color_rgba8(24, 28, 38, 180);
        pm.fill_rounded_rect(
            Rect::from_xywh(20.0, 20.0, 600.0, 600.0).unwrap(),
            36.0,
            &rp,
            Transform::identity(),
            None,
        );

        let mut mask = Mask::new(640, 640).unwrap();
        let mut pb = PathBuilder::new();
        pb.push_circle(320.0, 320.0, 300.0);
        mask.fill_path(&pb.finish().unwrap(), FillRule::Winding, true, Transform::identity());
        pm.apply_mask(&mask);
        pm
    }

    #[test]
    fn parallel_matches_single_thread_bit_exact() {
        set_test_single(true);
        let single = render_large_scene();
        set_test_single(false);
        let multi = render_large_scene();
        assert_eq!(single.data(), multi.data());
    }

    #[test]
    #[ignore]
    fn bench_parallel_speedup() {
        use std::time::Instant;

        let mut src = Pixmap::new(1024, 1024).unwrap();
        src.fill(Color::from_rgba8(90, 170, 240, 190));

        let lg = LinearGradient::new(
            Point::from_xy(0.0, 0.0),
            Point::from_xy(1024.0, 1024.0),
            vec![
                GradientStop::new(0.0, Color::from_rgba8(70, 130, 255, 210)),
                GradientStop::new(0.5, Color::from_rgba8(220, 90, 180, 190)),
                GradientStop::new(1.0, Color::from_rgba8(255, 200, 80, 220)),
            ],
            SpreadMode::Pad,
            Transform::identity(),
        )
        .unwrap();

        let full = Rect::from_xywh(0.0, 0.0, 1024.0, 1024.0).unwrap();
        let threads = super::max_threads();
        std::eprintln!("lightshade-skia parallel threads: {threads}");

        let cases: &[(&str, u8)] = &[
            ("highp_bilinear_blit_1024", 0),
            ("highp_linear_grad_1024", 1),
            ("lowp_linear_grad_1024", 2),
            ("sprite_1to1_over_1024", 3),
            ("sprite_1to1_opac_1024", 4),
            ("rrect_fill_1024", 5),
        ];

        for &(label, mode) in cases {
            let run = |single: bool| -> f64 {
                set_test_single(single);
                let mut pm = Pixmap::new(1024, 1024).unwrap();
                let mut p_grad = Paint::default();
                p_grad.shader = lg.clone();
                p_grad.force_hq_pipeline = mode == 1;
                let mut p_rr = Paint::default();
                p_rr.anti_alias = true;
                p_rr.set_color_rgba8(40, 48, 64, 210);
                let step = |pm: &mut Pixmap| match mode {
                    0 => pm.draw_pixmap(
                        0,
                        0,
                        src.as_ref(),
                        &PixmapPaint {
                            opacity: 0.85,
                            blend_mode: BlendMode::SourceOver,
                            quality: FilterQuality::Bilinear,
                        },
                        Transform::from_scale(1.03, 1.03),
                        None,
                    ),
                    1 | 2 => pm.fill_rect(full, &p_grad, Transform::identity(), None),
                    3 => pm.draw_pixmap(
                        0,
                        0,
                        src.as_ref(),
                        &PixmapPaint {
                            opacity: 1.0,
                            blend_mode: BlendMode::SourceOver,
                            quality: FilterQuality::Nearest,
                        },
                        Transform::identity(),
                        None,
                    ),
                    4 => pm.draw_pixmap(
                        0,
                        0,
                        src.as_ref(),
                        &PixmapPaint {
                            opacity: 0.7,
                            blend_mode: BlendMode::SourceOver,
                            quality: FilterQuality::Nearest,
                        },
                        Transform::identity(),
                        None,
                    ),
                    _ => pm.fill_rounded_rect(full, 32.0, &p_rr, Transform::identity(), None),
                };
                for _ in 0..5 {
                    step(&mut pm);
                }
                let iters = 40;
                let t0 = Instant::now();
                for _ in 0..iters {
                    step(&mut pm);
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                std::hint::black_box(pm.data()[0]);
                ms
            };

            let t1 = run(true);
            let tn = run(false);
            std::eprintln!(
                "{label:26} 1T={t1:6.3}ms  {threads}T={tn:6.3}ms  speedup={:.2}x",
                t1 / tn
            );
        }
        set_test_single(false);
    }
}
