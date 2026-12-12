//! Times `allocate` for the methods that run a solver or a clustering step, at 10, 100 and
//! 500 assets, and for those whose programs grow with the periods, at 250 to 5,000 periods.
//! After each method's weights it times a report on them, `data.run(&method).report()`, at
//! the same sizes under `report/`, so that what a report costs over the weights alone is each
//! pair's difference.
//!
//! ```bash
//! cargo bench
//! cargo bench -- 'MinCvar/100$'
//! cargo bench -- '^MinCvar/100$'
//! cargo bench -- '^periods'
//! cargo bench -- report/
//! ```
//!
//! A filter is a regular expression that matches anywhere in a benchmark's name, so
//! `MinCvar/100$` selects the weights and the report, and `^MinCvar/100$` the weights alone.
//! Without the `$` it selects `periods/MinCvar/1000` too, and `periods` without the `^`
//! selects the reports' as well.
//!
//! The solvers are private, so each one is measured through the methods that use it:
//! `MinVariance`, `MeanVariance`, `MaxSharpe` and `MaxDiversification` for the active-set QP
//! solver, `MinCvar` and `MinMad` for the LP, `MinCdar` for its cutting planes on the LP, `Hrp`
//! and `Herc` for the clustering, and `RiskParity` for its Newton iteration.
//! `MinVarianceGroups` adds groups that bind, which the QP solver holds at their limits. Each
//! run covers the whole of `allocate`, or of the report, including the sample covariance.
//!
//! `cargo test --all-targets` runs this file too, once per benchmark and unoptimized, so
//! there it checks only the smallest size.
//!
//! criterion is a native-only dev-dependency, so on wasm this is an empty program.

#[cfg(not(target_arch = "wasm32"))]
criterion::criterion_main!(native::benches);

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::hint::black_box;

    use criterion::{BenchmarkId, Criterion, criterion_group};
    use cutup::{
        Allocation, CutupError, Herc, Hrp, MaxDiversification, MaxSharpe, MeanVariance, MinCdar,
        MinCvar, MinMad, MinVariance, Returns, RiskParity, WeightBounds,
    };
    use cutup_testkit::random::SplitMix64;

    /// The sizes each method is timed at, in assets, with how many samples criterion takes at
    /// each. Its default is 100. Sizes where a solve takes over a tenth of a second get its minimum
    /// of 10, so the full run stays within minutes: at 100 samples, a 1-second solve takes over a
    /// minute and a half to measure.
    const SIZES: [(usize, usize); 3] = [(10, 100), (100, 100), (500, 100)];

    /// The sizes for the solver methods, where a solve at 500 assets can take over a tenth of
    /// a second: about 0.45 s for `MinVariance`, 1.9 s for `MinCvar`, 2.4 s for `MinMad` and
    /// 0.15 s for `MinCdar`.
    const SLOW_SIZES: [(usize, usize); 3] = [(10, 100), (100, 100), (500, 10)];

    /// The assets for the periods benchmarks.
    const PERIODS_ASSETS: usize = 20;

    /// The periods those are timed at, with how many samples criterion takes at each.
    const PERIODS: [(usize, usize); 3] = [(250, 100), (1000, 10), (5000, 10)];

    /// Periods per asset. Twice as many periods as assets keeps the sample covariance well
    /// conditioned at every size.
    const PERIODS_PER_ASSET: usize = 2;

    /// Common factors driving the returns, so assets are correlated as real ones are.
    const FACTORS: usize = 3;

    /// Daily-scale returns for `assets` assets over `periods` periods from a factor model: each
    /// asset has its own exposures to the common factors, a positive drift, and its own noise.
    /// The seed is fixed, so every run sees the same returns.
    fn returns(assets: usize, periods: usize) -> Returns {
        let mut rng = SplitMix64::new(0x5eed ^ assets as u64);

        let exposures: Vec<[f64; FACTORS]> = (0..assets)
            .map(|_| std::array::from_fn(|_| 0.5 + rng.open_uniform()))
            .collect();
        let drifts: Vec<f64> = (0..assets)
            .map(|_| 0.0002 + 0.0006 * rng.open_uniform())
            .collect();
        let noise: Vec<f64> = (0..assets)
            .map(|_| 0.005 + 0.015 * rng.open_uniform())
            .collect();

        let rows: Vec<Vec<f64>> = (0..periods)
            .map(|_| {
                let factors: [f64; FACTORS] = std::array::from_fn(|_| 0.006 * rng.normal());
                (0..assets)
                    .map(|i| {
                        let common: f64 =
                            exposures[i].iter().zip(&factors).map(|(b, f)| b * f).sum();
                        drifts[i] + common + noise[i] * rng.normal()
                    })
                    .collect()
            })
            .collect();

        Returns::new(&rows).expect("generated returns are finite and rectangular")
    }

    /// Whether this is a real benchmark run. `cargo bench` passes `--bench`; `cargo test` runs
    /// the same binary without it, and criterion then runs each benchmark once.
    fn benchmarking() -> bool {
        std::env::args().any(|arg| arg == "--bench")
    }

    /// What a benchmark times of a method on the data: its weights alone, or a report of them.
    trait Timed {
        /// What comes before a method's name in its benchmarks' names.
        const PREFIX: &'static str;

        /// Runs `method` on `data` and drops what it returns, which is part of the time.
        fn run<M: Allocation>(data: &Returns, method: &M) -> Result<(), CutupError>;
    }

    /// `Returns::allocate`: the weights alone.
    struct Weighed;

    impl Timed for Weighed {
        const PREFIX: &'static str = "";

        fn run<M: Allocation>(data: &Returns, method: &M) -> Result<(), CutupError> {
            data.allocate(method)
                .map(|weights| drop(black_box(weights)))
        }
    }

    /// `Returns::run` to its report: the weights with what the run can say about them.
    struct Reported;

    impl Timed for Reported {
        const PREFIX: &'static str = "report/";

        fn run<M: Allocation>(data: &Returns, method: &M) -> Result<(), CutupError> {
            data.run(method)
                .report()
                .map(|report| drop(black_box(report)))
        }
    }

    /// Times the `method` for each of `sizes` on the generated returns, under `name/assets`,
    /// after `T`'s prefix.
    fn bench_method<T: Timed, M: Allocation>(
        c: &mut Criterion,
        name: &str,
        method: impl Fn(usize) -> M,
        sizes: &[(usize, usize)],
    ) {
        let sizes = if benchmarking() { sizes } else { &sizes[..1] };
        let mut group = c.benchmark_group(format!("{}{name}", T::PREFIX));
        for &(assets, samples) in sizes {
            group.sample_size(samples);
            // Generated only if criterion's filter selects this benchmark.
            group.bench_function(BenchmarkId::from_parameter(assets), |b| {
                let data = returns(assets, PERIODS_PER_ASSET * assets);
                let method = method(assets);
                b.iter(|| {
                    T::run(black_box(&data), &method)
                        .unwrap_or_else(|e| panic!("{name} failed at {assets} assets: {e}"))
                });
            });
        }
        group.finish();
    }

    /// Times the `method` at [`PERIODS_ASSETS`] assets for each of [`PERIODS`], under
    /// `periods/name/periods`, after `T`'s prefix.
    fn bench_periods<T: Timed, M: Allocation>(c: &mut Criterion, name: &str, method: &M) {
        let periods = if benchmarking() {
            &PERIODS[..]
        } else {
            &PERIODS[..1]
        };
        let mut group = c.benchmark_group(format!("{}periods/{name}", T::PREFIX));
        for &(count, samples) in periods {
            group.sample_size(samples);
            group.bench_function(BenchmarkId::from_parameter(count), |b| {
                let data = returns(PERIODS_ASSETS, count);
                b.iter(|| {
                    T::run(black_box(&data), method)
                        .unwrap_or_else(|e| panic!("{name} failed at {count} periods: {e}"))
                });
            });
        }
        group.finish();
    }

    /// `MinVariance` with two groups that bind on the generated returns, which spread the
    /// weight about evenly: the first half of the assets at most 30% together, and every third
    /// asset, overlapping it, at least 40%.
    fn grouped(assets: usize) -> MinVariance {
        let bounds = WeightBounds::default()
            .group(0..assets / 2, 0.0, 0.3)
            .group((0..assets).step_by(3), 0.4, 1.0);
        MinVariance::default().bounds(bounds)
    }

    /// Times the `method`'s weights for each of `sizes`, and then a report of them: one after
    /// the other, so that the two are measured on the machine as it was for both.
    fn bench_both<M: Allocation>(
        c: &mut Criterion,
        name: &str,
        method: impl Fn(usize) -> M,
        sizes: &[(usize, usize)],
    ) {
        bench_method::<Weighed, M>(c, name, &method, sizes);
        bench_method::<Reported, M>(c, name, &method, sizes);
    }

    /// Times the `method`'s weights for each of [`PERIODS`], and then a report of them.
    fn bench_periods_both<M: Allocation>(c: &mut Criterion, name: &str, method: M) {
        bench_periods::<Weighed, M>(c, name, &method);
        bench_periods::<Reported, M>(c, name, &method);
    }

    fn allocate(c: &mut Criterion) {
        bench_both(c, "MinVariance", |_| MinVariance::default(), &SLOW_SIZES);
        bench_both(c, "MinVarianceGroups", grouped, &SLOW_SIZES);
        bench_both(
            c,
            "MeanVariance",
            |_| MeanVariance::risk_aversion(10.0),
            &SLOW_SIZES,
        );
        bench_both(c, "MaxSharpe", |_| MaxSharpe::default(), &SLOW_SIZES);
        bench_both(
            c,
            "MaxDiversification",
            |_| MaxDiversification::default(),
            &SLOW_SIZES,
        );
        bench_both(c, "MinCvar", |_| MinCvar::default(), &SLOW_SIZES);
        bench_both(c, "MinMad", |_| MinMad::default(), &SLOW_SIZES);
        bench_both(c, "MinCdar", |_| MinCdar::default(), &SLOW_SIZES);
        bench_both(c, "Hrp", |_| Hrp::default(), &SIZES);
        bench_both(c, "Herc", |_| Herc::default(), &SIZES);
        bench_both(c, "RiskParity", |_| RiskParity::default(), &SIZES);
        bench_periods_both(c, "MinCvar", MinCvar::default());
        bench_periods_both(c, "MinMad", MinMad::default());
        bench_periods_both(c, "MinCdar", MinCdar::default());
    }

    criterion_group!(benches, allocate);
}
