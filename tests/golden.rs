//! The golden corpus: what every method returns on every reference dataset, and what its
//! report says of it, recorded bit for bit.
//!
//! The reference tests check results against other implementations, to a tolerance. This
//! checks that results don't move at all. Each case is written down as the exact bits of every
//! number it returns, or as the error it returns, and any change to either fails. It's the net
//! under the refactors planned for 1.1 in `docs/ROADMAP.md`, which mustn't change a single
//! result.
//!
//! Results can differ in their last bits between platforms: a platform's maths library rounds
//! `exp` and `ln` its own way, and nalgebra's larger matrix products fuse each multiply and add
//! on some CPUs and not on others. So each target has its own file in `tests/golden/`. A target
//! without one, or x86_64 on a CPU without FMA and AVX2, skips the check.
//! `tests/golden/README.md` says when the corpus may change and how to update it.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use cutup::{
    Allocation, BlackLitterman, CovarianceConfig, CutupError, EqualWeight, Herc, Hrp,
    InverseVariance, InverseVolatility, Linkage, MaxDiversification, MaxSharpe, MeanVariance,
    MinCdar, MinCvar, MinMad, MinVariance, Report, Returns, RiskParity, ShrinkageTarget, View,
    WeightBounds, Weights,
};
use cutup_testkit::fixtures::{self, Kind};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

mod vertex;

/// The committed corpus for the target the test runs on, with its file's name, or `None` for a
/// target that has no file, or for x86_64 on a CPU without FMA and AVX2.
fn committed() -> Option<(&'static str, &'static str)> {
    if cfg!(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu"
    )) {
        // matrixmultiply picks its kernel when it runs: on a CPU with FMA and AVX2, as CI's
        // are, it fuses each multiply and add of a matrix product. Without them, as under
        // emulation or on a virtual machine's baseline CPU, it doesn't, and products round
        // differently.
        #[cfg(target_arch = "x86_64")]
        if !(std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx2")) {
            return None;
        }
        Some(("x86_64-linux.txt", include_str!("golden/x86_64-linux.txt")))
    } else if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        Some((
            "aarch64-macos.txt",
            include_str!("golden/aarch64-macos.txt"),
        ))
    } else if cfg!(all(target_arch = "wasm32", target_os = "unknown")) {
        Some(("wasm32.txt", include_str!("golden/wasm32.txt")))
    } else {
        None
    }
}

// A target without a file shows as ignored rather than passing. The run-time check for x86_64's
// CPU in `committed()` can't, so it passes, and says why only with `--nocapture`.
#[test]
#[cfg_attr(
    not(any(
        all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"),
        all(target_arch = "aarch64", target_os = "macos"),
        all(target_arch = "wasm32", target_os = "unknown"),
    )),
    ignore = "no golden corpus for this target"
)]
fn golden_corpus() {
    let corpus = corpus();
    let mut names = BTreeMap::new();
    for line in &corpus {
        let (name, _) = split(line);
        assert!(
            names.insert(name, ()).is_none(),
            "two cases are named {name}"
        );
    }

    let Some((file, committed)) = committed() else {
        println!("This target, or this CPU, has no golden corpus, so it isn't checked.");
        return;
    };
    if update(file, &corpus) {
        return;
    }
    let report = compare(committed, &corpus);
    assert!(
        report.is_empty(),
        "The golden corpus changed:\n\n{report}\nThe corpus on this target, for tests/golden/{file} \
         if every change is intended:\n\n{}",
        render(&corpus),
    );
}

/// Writes the corpus to its file when `CUTUP_GOLDEN_UPDATE` is set, and says whether it did.
#[cfg(not(target_arch = "wasm32"))]
fn update(file: &str, corpus: &[String]) -> bool {
    if std::env::var_os("CUTUP_GOLDEN_UPDATE").is_none() {
        return false;
    }
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(file);
    std::fs::write(&path, render(corpus)).expect("the golden corpus's file is writable");
    println!("Wrote {}", path.display());
    true
}

/// wasm has no file system: its corpus comes from the output of a run that fails.
#[cfg(target_arch = "wasm32")]
fn update(_file: &str, _corpus: &[String]) -> bool {
    false
}

fn render(corpus: &[String]) -> String {
    let mut text = String::from(
        "# The golden corpus, from tests/golden.rs. tests/golden/README.md says how to update it.\n",
    );
    for line in corpus {
        text.push_str(line);
        text.push('\n');
    }
    text
}

/// A case's name, and the rest of its line.
fn split(line: &str) -> (&str, &str) {
    line.split_once(' ').unwrap_or((line, ""))
}

/// One line for each case whose result changed, appeared or is gone, or nothing if none did.
fn compare(committed: &str, corpus: &[String]) -> String {
    let expected: BTreeMap<&str, &str> = committed
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(split)
        .collect();
    let actual: BTreeMap<&str, &str> = corpus.iter().map(|line| split(line)).collect();
    let mut report = String::new();
    for (name, was) in &expected {
        match actual.get(name) {
            None => writeln!(report, "- {name}: gone"),
            Some(now) if now != was => writeln!(report, "- {name}: {}", difference(was, now)),
            Some(_) => Ok(()),
        }
        .expect("writing to a String can't fail");
    }
    for name in actual.keys().filter(|name| !expected.contains_key(*name)) {
        writeln!(report, "- {name}: new").expect("writing to a String can't fail");
    }
    report
}

/// How a case's result changed: how many of its numbers did, and the first of them and by
/// how much, or what it was and is.
fn difference(was: &str, now: &str) -> String {
    let (Some(was_bits), Some(now_bits)) = (numbers(was), numbers(now)) else {
        return format!("was `{was}`, now `{now}`");
    };
    if was_bits.len() != now_bits.len() {
        return format!("had {} numbers, now {}", was_bits.len(), now_bits.len());
    }
    let changed: Vec<usize> = (0..was_bits.len())
        .filter(|&i| was_bits[i] != now_bits[i])
        .collect();
    // The same bits written another way, such as with a trailing space from a copied log.
    let Some(&first) = changed.first() else {
        return format!("the same numbers, written differently: was `{was}`, now `{now}`");
    };
    let (a, b) = (
        f64::from_bits(was_bits[first]),
        f64::from_bits(now_bits[first]),
    );
    format!(
        "{} of {} numbers changed. The first, at {first}, was {a:e} and is {b:e}: {}",
        changed.len(),
        was_bits.len(),
        ulps(a, b),
    )
}

/// The numbers of an `ok` result, as bits.
fn numbers(result: &str) -> Option<Vec<u64>> {
    result
        .strip_prefix("ok")?
        .split_whitespace()
        .map(|hex| u64::from_str_radix(hex, 16).ok())
        .collect()
}

/// How many representable values apart two numbers of the same sign are: 1 for neighbors.
fn ulps(a: f64, b: f64) -> String {
    if a.is_sign_negative() == b.is_sign_negative() {
        format!("{} ULPs apart", a.to_bits().abs_diff(b.to_bits()))
    } else {
        "their signs differ".to_string()
    }
}

/// Each case's line: its name, then `ok` and the bits of each number it returned in hex, or
/// `err` and the error, or `text` and some text, such as labels. An `ok` with no numbers is a
/// `None`.
///
/// A report is two lines, or its error on one: [`Corpus::report`].
#[derive(Default)]
struct Corpus {
    lines: Vec<String>,
}

impl Corpus {
    fn text(&mut self, name: &str, text: &str) {
        self.lines.push(format!("{name} text {text}"));
    }

    fn record(&mut self, name: &str, result: Result<Vec<f64>, CutupError>) {
        let line = match result {
            Ok(values) => {
                let mut line = format!("{name} ok");
                for value in values {
                    write!(line, " {:016x}", value.to_bits())
                        .expect("writing to a String can't fail");
                }
                line
            }
            Err(error) => format!("{name} err {error:?}"),
        };
        self.lines.push(line);
    }

    fn weights(&mut self, name: &str, result: Result<Weights, CutupError>) {
        self.record(name, result.map(|weights| weights.as_slice().to_vec()));
    }

    /// A report beside its weights, which the case's own line has. `{name}/report` is what
    /// it says in words: its status, what it optimized or `-`, the constraints that bind in
    /// their order, and its warnings. `{name}/report/numbers` is its numbers: the
    /// objective's value, the four residuals, and each binding constraint's shadow price,
    /// with whatever the report doesn't have left out. A run that fails is `{name}/report`
    /// alone, with the error.
    ///
    /// The solvers' steps aren't recorded: a refactor may take another number of them to the
    /// same result.
    fn report(&mut self, name: &str, result: Result<Report, CutupError>) {
        let name = format!("{name}/report");
        let report = match result {
            Ok(report) => report,
            Err(error) => return self.record(&name, Err(error)),
        };
        // An objective prints as its kind and its value, which is among the numbers.
        let objective = report.objective().map_or_else(
            || "-".to_string(),
            |objective| {
                let printed = format!("{objective:?}");
                let kind = printed.split('(').next().unwrap_or(&printed);
                kind.to_string()
            },
        );
        let binding: Vec<String> = report
            .binding()
            .iter()
            .map(|binding| binding.constraint().to_string())
            .collect();
        let warnings: Vec<String> = report
            .warnings()
            .iter()
            .map(|warning| format!("{warning:?}"))
            .collect();
        self.text(
            &name,
            &format!(
                "{:?} {objective} [{}] [{}]",
                report.status(),
                binding.join(", "),
                warnings.join(", "),
            ),
        );
        let residuals = report.kkt().into_iter().flat_map(|kkt| {
            [
                kkt.primal(),
                kkt.stationarity(),
                kkt.dual(),
                kkt.complementarity(),
            ]
        });
        let prices = report
            .binding()
            .iter()
            .map(|binding| binding.shadow_price());
        let numbers = report
            .objective()
            .map(|objective| objective.value())
            .into_iter()
            .chain(residuals)
            .chain(prices)
            .collect();
        self.record(&format!("{name}/numbers"), Ok(numbers));
    }
}

fn corpus() -> Vec<String> {
    let mut corpus = Corpus::default();
    for dataset in datasets() {
        dataset.run(&mut corpus);
    }
    degenerate(&mut corpus);
    corpus.lines
}

/// The problems of `tests/vertex/mod.rs`, whose optimum more than one set of shadow prices
/// certifies: the set a report gives is the one the solver ends with, and this is what says
/// if that changes.
fn degenerate(corpus: &mut Corpus) {
    let data = vertex::data();
    for case in vertex::cases() {
        let name = format!("degenerate/{}", case.name);
        corpus.weights(&name, data.allocate(case.method.as_ref()));
        corpus.report(&name, data.run(case.method.as_ref()).report());
    }
}

/// A reference dataset, and its simple returns: as given, or from its prices.
struct Dataset {
    name: String,
    data: Returns,
    returns: Vec<Vec<f64>>,
}

fn datasets() -> Vec<Dataset> {
    fixtures::datasets()
        .into_iter()
        .map(|dataset| {
            let data = match dataset.kind {
                Kind::Prices => Returns::from_prices(&dataset.rows),
                Kind::Returns => Returns::new(&dataset.rows),
            };
            Dataset {
                returns: dataset.returns(),
                data: data.expect("the reference datasets are valid input"),
                name: dataset.name,
            }
        })
        .collect()
}

/// `Ok` with one number.
fn one(value: f64) -> Result<Vec<f64>, CutupError> {
    Ok(vec![value])
}

/// `Ok` with a number, or with none for `None`.
fn maybe(value: Option<f64>) -> Result<Vec<f64>, CutupError> {
    Ok(value.into_iter().collect())
}

impl Dataset {
    fn run(&self, corpus: &mut Corpus) {
        let data = &self.data;
        let name = |case: &str| format!("{}/{case}", self.name);

        // Settings scaled to each dataset, so that most cases have a solution.
        let periods = self.returns.len();
        let n = self.returns[0].len();
        let count = n as f64;
        let equal = vec![1.0 / count; n];
        let means: Vec<f64> = (0..n)
            .map(|i| self.returns.iter().map(|row| row[i]).sum::<f64>() / periods as f64)
            .collect();
        let lowest = means.iter().copied().fold(f64::INFINITY, f64::min);
        let highest = means.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let target_return = lowest + 0.5 * (highest - lowest);
        // Between the min variance portfolio's volatility and the most volatile asset's.
        let target_volatility = (0..n)
            .map(|i| {
                let squares: f64 = self
                    .returns
                    .iter()
                    .map(|row| (row[i] - means[i]) * (row[i] - means[i]))
                    .sum();
                (squares / (periods - 1) as f64).sqrt()
            })
            .sum::<f64>()
            / count;
        let mu: Vec<f64> = (0..n).map(|i| 0.0005 + 0.0001 * i as f64).collect();
        let costs: Vec<f64> = (0..n).map(|i| 0.0005 + 0.0001 * i as f64).collect();
        let budgets: Vec<f64> = (1..=n)
            .map(|i| 2.0 * i as f64 / (count * (count + 1.0)))
            .collect();
        let half: Vec<usize> = (0..(n / 2).max(1)).collect();
        let capped = || WeightBounds::uniform(0.0, 0.6);
        let assets_and_groups = WeightBounds::uniform(0.0, 0.6)
            .asset(0usize, 0.05, 0.5)
            .group(half.clone(), 0.2, 0.7);
        let per_asset = WeightBounds::per_asset(
            (0..n)
                .map(|i| if i == 0 { 0.05 } else { 0.0 })
                .collect::<Vec<f64>>(),
            (0..n)
                .map(|i| (0.5 + 0.1 * i as f64).min(1.0))
                .collect::<Vec<f64>>(),
        );
        let given: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            1e-4 * (1.0 + 0.1 * i as f64)
                        } else {
                            0.3e-4
                        }
                    })
                    .collect()
            })
            .collect();

        let methods: Vec<(&str, Box<dyn Allocation>)> = vec![
            ("equal_weight", Box::new(EqualWeight)),
            ("inverse_volatility", Box::new(InverseVolatility)),
            ("inverse_variance", Box::new(InverseVariance)),
            ("min_variance", Box::new(MinVariance::default())),
            (
                "min_variance/short",
                Box::new(MinVariance::default().allow_short()),
            ),
            (
                "min_variance/capped",
                Box::new(MinVariance::default().bounds(capped())),
            ),
            (
                "min_variance/caps_too_low",
                Box::new(MinVariance::default().bounds(WeightBounds::uniform(0.0, 0.1))),
            ),
            (
                "min_variance/assets_and_groups",
                Box::new(MinVariance::default().bounds(assets_and_groups.clone())),
            ),
            (
                "min_variance/shrinkage",
                Box::new(MinVariance::default().shrinkage(0.1)),
            ),
            (
                "min_variance/ledoit_wolf_variance",
                Box::new(MinVariance::default().ledoit_wolf(ShrinkageTarget::ConstantVariance)),
            ),
            (
                "min_variance/ledoit_wolf_correlation",
                Box::new(MinVariance::default().ledoit_wolf(ShrinkageTarget::ConstantCorrelation)),
            ),
            (
                "min_variance/regularization",
                Box::new(MinVariance::default().regularization(1e-6)),
            ),
            (
                "min_variance/exponentially_weighted",
                Box::new(
                    MinVariance::default()
                        .covariance(CovarianceConfig::exponentially_weighted(10.0)),
                ),
            ),
            (
                "min_variance/exponentially_weighted_decay",
                Box::new(
                    MinVariance::default()
                        .covariance(CovarianceConfig::exponentially_weighted_decay(0.94)),
                ),
            ),
            (
                "min_variance/semicovariance",
                Box::new(MinVariance::default().covariance(CovarianceConfig::semicovariance())),
            ),
            (
                "min_variance/semicovariance_below",
                Box::new(
                    MinVariance::default()
                        .covariance(CovarianceConfig::semicovariance_below(0.001)),
                ),
            ),
            (
                "min_variance/short_shrinkage",
                Box::new(MinVariance::default().allow_short().shrinkage(0.2)),
            ),
            (
                "min_variance/max_turnover",
                Box::new(
                    MinVariance::default()
                        .current_weights(equal.clone())
                        .max_turnover(0.2),
                ),
            ),
            (
                "min_variance/turnover_penalty",
                Box::new(
                    MinVariance::default()
                        .current_weights(equal.clone())
                        .turnover_penalty(1e-4),
                ),
            ),
            (
                "min_variance/short_max_turnover",
                Box::new(
                    MinVariance::default()
                        .allow_short()
                        .current_weights(equal.clone())
                        .max_turnover(0.2),
                ),
            ),
            (
                "min_variance/groups_max_turnover",
                Box::new(
                    MinVariance::default()
                        .bounds(assets_and_groups.clone())
                        .current_weights(equal.clone())
                        .max_turnover(0.3),
                ),
            ),
            (
                "min_variance/per_asset_bounds",
                Box::new(MinVariance::default().bounds(per_asset.clone())),
            ),
            ("mean_variance", Box::new(MeanVariance::risk_aversion(10.0))),
            (
                "mean_variance/short",
                Box::new(MeanVariance::risk_aversion(10.0).allow_short()),
            ),
            (
                "mean_variance/target_return",
                Box::new(MeanVariance::target_return(target_return)),
            ),
            (
                "mean_variance/target_return_short",
                Box::new(MeanVariance::target_return(target_return).allow_short()),
            ),
            (
                "mean_variance/target_volatility",
                Box::new(MeanVariance::target_volatility(target_volatility)),
            ),
            (
                "mean_variance/target_volatility_short",
                Box::new(MeanVariance::target_volatility(target_volatility).allow_short()),
            ),
            (
                "mean_variance/capped",
                Box::new(MeanVariance::risk_aversion(10.0).bounds(capped())),
            ),
            (
                "mean_variance/expected_returns",
                Box::new(MeanVariance::risk_aversion(10.0).expected_returns(mu.clone())),
            ),
            (
                "mean_variance/shrinkage",
                Box::new(MeanVariance::risk_aversion(10.0).shrinkage(0.1)),
            ),
            (
                "mean_variance/transaction_costs",
                Box::new(
                    MeanVariance::risk_aversion(10.0)
                        .current_weights(equal.clone())
                        .transaction_costs(0.001),
                ),
            ),
            (
                "mean_variance/transaction_costs_per_asset",
                Box::new(
                    MeanVariance::risk_aversion(10.0)
                        .current_weights(equal.clone())
                        .transaction_costs_per_asset(costs.clone()),
                ),
            ),
            (
                "mean_variance/max_turnover",
                Box::new(
                    MeanVariance::risk_aversion(10.0)
                        .current_weights(equal.clone())
                        .max_turnover(0.3),
                ),
            ),
            (
                "mean_variance/turnover_penalty",
                Box::new(
                    MeanVariance::risk_aversion(10.0)
                        .current_weights(equal.clone())
                        .turnover_penalty(1e-4),
                ),
            ),
            (
                "mean_variance/target_return_costs",
                Box::new(
                    MeanVariance::target_return(target_return)
                        .current_weights(equal.clone())
                        .transaction_costs(0.0005),
                ),
            ),
            (
                "mean_variance/target_return_max_turnover",
                Box::new(
                    MeanVariance::target_return(target_return)
                        .current_weights(equal.clone())
                        .max_turnover(0.3),
                ),
            ),
            (
                "mean_variance/target_return_turnover_penalty",
                Box::new(
                    MeanVariance::target_return(target_return)
                        .current_weights(equal.clone())
                        .turnover_penalty(1e-4),
                ),
            ),
            (
                "mean_variance/target_return_groups",
                Box::new(
                    MeanVariance::target_return(target_return).bounds(assets_and_groups.clone()),
                ),
            ),
            (
                "mean_variance/short_max_turnover",
                Box::new(
                    MeanVariance::risk_aversion(10.0)
                        .allow_short()
                        .current_weights(equal.clone())
                        .max_turnover(0.3),
                ),
            ),
            (
                "mean_variance/short_transaction_costs",
                Box::new(
                    MeanVariance::risk_aversion(10.0)
                        .allow_short()
                        .current_weights(equal.clone())
                        .transaction_costs(0.001),
                ),
            ),
            (
                "mean_variance/groups_transaction_costs",
                Box::new(
                    MeanVariance::risk_aversion(10.0)
                        .bounds(assets_and_groups.clone())
                        .current_weights(equal.clone())
                        .transaction_costs(0.001),
                ),
            ),
            (
                "mean_variance/per_asset_bounds",
                Box::new(MeanVariance::risk_aversion(10.0).bounds(per_asset.clone())),
            ),
            (
                "mean_variance/invalid_risk_aversion",
                Box::new(MeanVariance::risk_aversion(-1.0)),
            ),
            ("max_sharpe", Box::new(MaxSharpe::default())),
            (
                "max_sharpe/short",
                Box::new(MaxSharpe::default().allow_short()),
            ),
            (
                "max_sharpe/risk_free_rate",
                Box::new(MaxSharpe::default().risk_free_rate(0.0001)),
            ),
            (
                "max_sharpe/expected_returns",
                Box::new(MaxSharpe::default().expected_returns(mu.clone())),
            ),
            (
                "max_sharpe/short_expected_returns",
                Box::new(
                    MaxSharpe::default()
                        .allow_short()
                        .expected_returns(mu.clone()),
                ),
            ),
            (
                "max_sharpe/shrinkage",
                Box::new(MaxSharpe::default().shrinkage(0.1)),
            ),
            (
                "max_diversification",
                Box::new(MaxDiversification::default()),
            ),
            (
                "max_diversification/shrinkage",
                Box::new(MaxDiversification::default().shrinkage(0.1)),
            ),
            (
                "max_diversification/ledoit_wolf",
                Box::new(
                    MaxDiversification::default().ledoit_wolf(ShrinkageTarget::ConstantCorrelation),
                ),
            ),
            ("risk_parity", Box::new(RiskParity::default())),
            (
                "risk_parity/budgets",
                Box::new(RiskParity::default().risk_budgets(budgets.clone())),
            ),
            (
                "risk_parity/shrinkage",
                Box::new(RiskParity::default().shrinkage(0.1)),
            ),
            ("hrp", Box::new(Hrp::default())),
            (
                "hrp/complete",
                Box::new(Hrp::default().linkage(Linkage::Complete)),
            ),
            (
                "hrp/average",
                Box::new(Hrp::default().linkage(Linkage::Average)),
            ),
            ("hrp/ward", Box::new(Hrp::default().linkage(Linkage::Ward))),
            ("hrp/shrinkage", Box::new(Hrp::default().shrinkage(0.1))),
            ("herc", Box::new(Herc::default())),
            (
                "herc/complete",
                Box::new(Herc::default().linkage(Linkage::Complete)),
            ),
            (
                "herc/average",
                Box::new(Herc::default().linkage(Linkage::Average)),
            ),
            (
                "herc/ward",
                Box::new(Herc::default().linkage(Linkage::Ward)),
            ),
            ("herc/two_clusters", Box::new(Herc::default().clusters(2))),
            (
                "herc/at_most_one_cluster",
                Box::new(Herc::default().max_clusters(1)),
            ),
            ("herc/shrinkage", Box::new(Herc::default().shrinkage(0.1))),
            ("min_cvar", Box::new(MinCvar::default())),
            (
                "min_cvar/confidence",
                Box::new(MinCvar::default().confidence(0.9)),
            ),
            (
                "min_cvar/capped",
                Box::new(MinCvar::default().bounds(capped())),
            ),
            (
                "min_cvar/assets_and_groups",
                Box::new(MinCvar::default().bounds(assets_and_groups.clone())),
            ),
            (
                "min_cvar/target_return",
                Box::new(MinCvar::default().target_return(target_return)),
            ),
            ("min_mad", Box::new(MinMad::default())),
            (
                "min_mad/downside",
                Box::new(MinMad::default().downside(0.0)),
            ),
            (
                "min_mad/downside_threshold",
                Box::new(MinMad::default().downside(0.001)),
            ),
            (
                "min_mad/capped",
                Box::new(MinMad::default().bounds(capped())),
            ),
            (
                "min_mad/target_return",
                Box::new(MinMad::default().target_return(target_return)),
            ),
            ("min_cdar", Box::new(MinCdar::default())),
            (
                "min_cdar/confidence",
                Box::new(MinCdar::default().confidence(0.99)),
            ),
            (
                "min_cdar/capped",
                Box::new(MinCdar::default().bounds(capped())),
            ),
            (
                "min_cdar/target_return",
                Box::new(MinCdar::default().target_return(target_return)),
            ),
        ];
        for (case, method) in &methods {
            corpus.weights(&name(case), data.allocate(method.as_ref()));
        }

        corpus.weights(
            &name("min_variance/given_matrix"),
            CovarianceConfig::matrix(&given)
                .and_then(|config| data.allocate(&MinVariance::default().covariance(config))),
        );

        // Each method's report, after the weights, so that a case's lines stay where they
        // were.
        for (case, method) in &methods {
            corpus.report(&name(case), data.run(method.as_ref()).report());
        }
        corpus.report(
            &name("min_variance/given_matrix"),
            CovarianceConfig::matrix(&given).and_then(|config| {
                data.run(&MinVariance::default().covariance(config))
                    .report()
            }),
        );

        // Expected-return estimates, and mean-variance on each.
        let estimates = [
            (
                "exponentially_weighted_mean",
                data.exponentially_weighted_mean(10.0),
            ),
            (
                "exponentially_weighted_mean_decay",
                data.exponentially_weighted_mean_decay(0.94),
            ),
            ("capm_returns", data.capm_returns(equal.clone(), 0.0001)),
            ("james_stein_mean", data.james_stein_mean()),
            ("bayes_stein_mean", data.bayes_stein_mean()),
        ];
        for (case, estimate) in estimates {
            corpus.record(&name(&format!("estimate/{case}")), estimate.clone());
            corpus.weights(
                &name(&format!("mean_variance/{case}")),
                estimate.and_then(|mu| {
                    data.allocate(&MeanVariance::risk_aversion(10.0).expected_returns(mu))
                }),
            );
        }

        // Black-Litterman: an absolute view, and a relative one with a confidence.
        let model = BlackLitterman::new(equal.clone(), 2.5)
            .view(View::absolute(0usize, 0.001))
            .view(View::relative(1usize, 0usize, 0.0005).confidence(0.7));
        let posterior = model.expected_returns(data);
        corpus.record(&name("black_litterman/prior"), model.prior_returns(data));
        corpus.record(&name("black_litterman/posterior"), posterior.clone());
        corpus.weights(
            &name("black_litterman/mean_variance"),
            posterior.clone().and_then(|mu| {
                data.allocate(&MeanVariance::risk_aversion(10.0).expected_returns(mu))
            }),
        );
        corpus.weights(
            &name("black_litterman/max_sharpe_posterior_covariance"),
            posterior.and_then(|mu| {
                let covariance = model.posterior_covariance(data)?;
                data.allocate(
                    &MaxSharpe::default()
                        .expected_returns(mu)
                        .covariance(covariance),
                )
            }),
        );
        // And a portfolio view with a variance of its own, with tau and a risk-free rate set.
        let spread: Vec<f64> = (0..n)
            .map(|i| match i {
                0 => 0.5,
                1 => -0.5,
                _ => 0.0,
            })
            .collect();
        let settings = BlackLitterman::new(equal.clone(), 2.5)
            .tau(0.1)
            .risk_free_rate(0.0001)
            .view(View::portfolio(spread, 0.0002).variance(1e-6));
        corpus.record(
            &name("black_litterman/settings/prior"),
            settings.prior_returns(data),
        );
        corpus.record(
            &name("black_litterman/settings/posterior"),
            settings.expected_returns(data),
        );

        // The frontier: each point's weights, then its return and volatility.
        for (case, method) in [
            ("frontier", MeanVariance::risk_aversion(1.0)),
            (
                "frontier/short",
                MeanVariance::risk_aversion(1.0).allow_short(),
            ),
        ] {
            corpus.record(
                &name(case),
                data.frontier(&method, 5).map(|points| {
                    points
                        .iter()
                        .flat_map(|point| {
                            let ends = [point.expected_return(), point.volatility()];
                            point.weights().as_slice().iter().copied().chain(ends)
                        })
                        .collect()
                }),
            );
        }

        // Rolling windows: a line for each window, named by its periods.
        let window = (periods / 2).max(2);
        let step = (periods / 4).max(1);
        let rolling: [(&str, Box<dyn Allocation>); 2] = [
            ("rolling/min_variance", Box::new(MinVariance::default())),
            ("rolling/hrp", Box::new(Hrp::default())),
        ];
        for (case, method) in rolling {
            match data.rolling(window).step(step).allocate(method) {
                Ok(windows) => {
                    for window in windows {
                        let periods = window.periods();
                        corpus.weights(
                            &name(&format!("{case}/{}..{}", periods.start, periods.end)),
                            window.into_weights(),
                        );
                    }
                }
                Err(error) => corpus.record(&name(case), Err(error)),
            }
        }

        // Statistics of equal weights.
        let equal_weights = data
            .allocate(&EqualWeight)
            .expect("equal weights can't fail");
        match data.stats(&equal_weights) {
            Ok(stats) => {
                corpus.record(&name("stats/expected_return"), one(stats.expected_return()));
                corpus.record(&name("stats/volatility"), one(stats.volatility()));
                corpus.record(&name("stats/sharpe_ratio"), maybe(stats.sharpe_ratio(0.0)));
                corpus.record(
                    &name("stats/sharpe_ratio_rate"),
                    maybe(stats.sharpe_ratio(0.0001)),
                );
                corpus.record(
                    &name("stats/diversification_ratio"),
                    maybe(stats.diversification_ratio()),
                );
                corpus.record(
                    &name("stats/risk_contributions"),
                    Ok(stats
                        .risk_contributions()
                        .map(<[f64]>::to_vec)
                        .unwrap_or_default()),
                );
                corpus.record(&name("stats/mad"), one(stats.mad()));
                corpus.record(&name("stats/max_drawdown"), one(stats.max_drawdown()));
                corpus.record(
                    &name("stats/average_drawdown"),
                    one(stats.average_drawdown()),
                );
                corpus.record(&name("stats/cvar"), stats.cvar(0.95).map(|v| vec![v]));
                corpus.record(&name("stats/cdar"), stats.cdar(0.95).map(|v| vec![v]));
                corpus.record(
                    &name("stats/downside_mad"),
                    stats.downside_mad(0.0).map(|v| vec![v]),
                );
                corpus.record(
                    &name("stats/downside_mad_threshold"),
                    stats.downside_mad(0.001).map(|v| vec![v]),
                );
            }
            Err(error) => corpus.record(&name("stats"), Err(error)),
        }
        match data.stats_with(&equal_weights, &CovarianceConfig::default().shrinkage(0.1)) {
            Ok(stats) => {
                corpus.record(&name("stats_with/volatility"), one(stats.volatility()));
                corpus.record(
                    &name("stats_with/sharpe_ratio"),
                    maybe(stats.sharpe_ratio(0.0001)),
                );
                corpus.record(
                    &name("stats_with/diversification_ratio"),
                    maybe(stats.diversification_ratio()),
                );
                corpus.record(
                    &name("stats_with/risk_contributions"),
                    Ok(stats
                        .risk_contributions()
                        .map(<[f64]>::to_vec)
                        .unwrap_or_default()),
                );
            }
            Err(error) => corpus.record(&name("stats_with"), Err(error)),
        }
        corpus.record(
            &name("measure/cvar"),
            data.cvar(&equal_weights, 0.95).map(|v| vec![v]),
        );
        corpus.record(
            &name("measure/mad"),
            data.mad(&equal_weights).map(|v| vec![v]),
        );
        corpus.record(
            &name("measure/downside_mad"),
            data.downside_mad(&equal_weights, 0.0).map(|v| vec![v]),
        );
        corpus.record(
            &name("measure/downside_mad_threshold"),
            data.downside_mad(&equal_weights, 0.001).map(|v| vec![v]),
        );
        corpus.record(
            &name("measure/cdar"),
            data.cdar(&equal_weights, 0.95).map(|v| vec![v]),
        );

        // Log returns, `clean`, and labels.
        corpus.weights(
            &name("log_returns/min_variance"),
            data.log_returns()
                .and_then(|logs| logs.allocate(&MinVariance::default())),
        );
        corpus.weights(
            &name("clean/min_variance"),
            data.allocate(&MinVariance::default())
                .and_then(|weights| weights.clean(0.05)),
        );
        // Labels in reverse column order, so that a label resolved by its position would show.
        let labels: Vec<String> = (0..n).rev().map(|i| format!("a{i}")).collect();
        let labeled = data.clone().labeled(labels);
        let by_label: Vec<(String, f64)> = (0..n).map(|i| (format!("a{i}"), mu[i])).collect();
        let labeled_min_variance = labeled.clone().and_then(|labeled| {
            labeled.allocate(
                &MinVariance::default()
                    .bounds(WeightBounds::uniform(0.0, 0.6).asset("a0", 0.05, 0.5))
                    .current_weights([("a0", 0.5), ("a1", 0.5)])
                    .max_turnover(0.5),
            )
        });
        if let Ok(weights) = &labeled_min_variance {
            corpus.text(
                &name("labeled/min_variance/labels"),
                &weights.labels().join(" "),
            );
        }
        corpus.weights(&name("labeled/min_variance"), labeled_min_variance);
        corpus.weights(
            &name("labeled/mean_variance"),
            labeled.and_then(|labeled| {
                labeled.allocate(&MeanVariance::risk_aversion(10.0).expected_returns(&by_label[..]))
            }),
        );
    }
}
