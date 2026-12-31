//! Fixtures and checks shared by the unit tests.

use crate::{
    Allocation, CovarianceConfig, MinVariance, Report, Returns, Warning, WeightBounds, Weights,
};
use nalgebra::{DMatrix, DVector, dmatrix};

// The generators and the dataset loader. They don't depend on cutup, so `cutup-testkit` gives
// the integration tests and the benchmarks these same files, which some parts of only those use.
#[allow(dead_code)]
mod fixtures;
mod random;

pub(crate) use random::{SplitMix64, factor_returns};

/// Six periods of prices for three assets whose returns covariance is full rank.
pub(crate) fn full_rank_prices() -> DMatrix<f64> {
    dmatrix![
        100.0, 50.0, 20.0;
        102.0, 49.0, 20.5;
        101.0, 51.5, 20.2;
        104.0, 51.0, 20.9;
        103.0, 52.5, 21.3;
        106.0, 52.0, 21.0
    ]
}

pub(crate) fn assert_weights_close(a: &Weights, b: &Weights, tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (wa, wb)) in a.iter().zip(b).enumerate() {
        assert!((wa - wb).abs() < tol, "asset {i}: {wa} vs {wb}");
    }
}

/// Whether a portfolio other than `report`'s does as well as it, for a method that's `within`
/// its `bounds`: whether, with some asset held a millionth off its weight, to either side,
/// the method reaches the same objective, to 1e-10 of it and the rounding of the largest
/// return. A check of [`Warning::NotUnique`](crate::Warning::NotUnique) that asks the method
/// itself, and nothing the warning is found by.
///
/// Where it's the only one, the objective is worse by the step times its slope, which only
/// a slope under a ten-thousandth of the objective would hide. So it finds a portfolio that's
/// nearly as good too, and says nothing of weights the warning is quiet on.
pub(crate) fn another_does_as_well<M: Allocation>(
    data: &Returns,
    bounds: &WeightBounds,
    report: &Report,
    within: impl Fn(WeightBounds) -> M,
) -> bool {
    const STEP: f64 = 1e-6;
    let resolved = bounds.resolve(data.labels()).unwrap();
    let best = report.objective().unwrap().value();
    let near = 1e-10 * best.abs() + 1e-15 * data.returns.amax();
    let weights = report.weights().as_slice();
    (0..weights.len()).any(|i| {
        let sides = [
            (resolved.lower[i], weights[i] - STEP),
            (weights[i] + STEP, resolved.upper[i]),
        ];
        sides.into_iter().any(|(lower, upper)| {
            let moved = within(bounds.clone().asset(i, lower, upper));
            let Ok(moved) = data.run(&moved).report() else {
                return false;
            };
            (moved.objective().unwrap().value() - best).abs() <= near
        })
    })
}

/// Whether `report` warns that its weights are one of several, having asserted that it warns
/// of nothing else, and of that only where [another does as well](another_does_as_well).
pub(crate) fn warns_only_of_another<M: Allocation + std::fmt::Debug>(
    data: &Returns,
    bounds: &WeightBounds,
    report: &Report,
    within: impl Fn(WeightBounds) -> M,
) -> bool {
    let method = within(bounds.clone());
    let several = report.warnings() == [Warning::NotUnique];
    assert!(
        several || report.warnings().is_empty(),
        "{method:?} {report:?}"
    );
    let another = several && another_does_as_well(data, bounds, report, within);
    assert_eq!(several, another, "{method:?} {report:?}");
    several
}

/// The rows of `m`, for `CovarianceConfig::matrix`.
pub(crate) fn rows(m: &DMatrix<f64>) -> Vec<Vec<f64>> {
    m.row_iter().map(|r| r.iter().copied().collect()).collect()
}

pub(crate) fn portfolio_variance(allocator: &Returns, weights: &Weights) -> f64 {
    let w = DVector::from_column_slice(weights.as_slice());
    (w.transpose() * &allocator.cov_matrix * &w)[(0, 0)]
}

pub(crate) fn sample_mean(allocator: &Returns) -> DVector<f64> {
    allocator.returns.row_mean().transpose()
}

/// Two rows of returns for three assets: Σ has rank 1, and the fully invested portfolio
/// `[4/7, 0, 3/7]` has zero variance.
pub(crate) fn rank_one_returns() -> DMatrix<f64> {
    dmatrix![
        0.01, 0.02, -0.01;
        -0.02, 0.01, 0.03
    ]
}

/// Returns of three uncorrelated assets whose variances are in the ratio 1 : 2 : 4, so the
/// minimum variance weights are inverse variance, 4/7, 2/7 and 1/7.
pub(crate) fn uncorrelated_returns() -> DMatrix<f64> {
    let s = [0.01, 0.01 * 2f64.sqrt(), 0.02];
    dmatrix![
        s[0], s[1], s[2];
        -s[0], s[1], -s[2];
        s[0], -s[1], -s[2];
        -s[0], -s[1], s[2]
    ]
}

/// Five assets driven by two factors, interleaved: assets 0, 2 and 4 follow the first
/// factor and assets 1 and 3 the second.
pub(crate) fn two_block_returns() -> DMatrix<f64> {
    let f1 = [0.010, -0.010, 0.020, -0.020, 0.005, -0.005, 0.012, -0.008];
    let f2 = [0.010, 0.010, -0.010, -0.010, 0.003, -0.003, -0.006, 0.009];
    let noise = [0.0011, -0.0007, 0.0004, -0.0013, 0.0009];
    DMatrix::from_fn(8, 5, |t, j| {
        let factor = if j % 2 == 0 { f1[t] } else { f2[t] };
        factor + noise[j] * ((t * (j + 2)) % 5) as f64
    })
}

pub(crate) fn sharpe(allocator: &Returns, weights: &Weights, risk_free_rate: f64) -> f64 {
    let w = DVector::from_column_slice(weights.as_slice());
    (sample_mean(allocator).dot(&w) - risk_free_rate)
        / portfolio_variance(allocator, weights).sqrt()
}

pub(crate) fn min_variance_return(allocator: &Returns) -> f64 {
    let w = DVector::from_column_slice(
        allocator
            .allocate(&MinVariance::default().allow_short())
            .unwrap()
            .as_slice(),
    );
    sample_mean(allocator).dot(&w)
}

/// Asset 1 is exactly 2 × asset 0 + 0.001, so (2, −1) is a fully invested portfolio with
/// zero variance that returns −0.001 every period.
pub(crate) fn collinear_returns() -> DMatrix<f64> {
    let base = [0.01, -0.02, 0.015, -0.005, 0.02, -0.01];
    DMatrix::from_fn(6, 2, |t, j| {
        if j == 0 {
            base[t]
        } else {
            2.0 * base[t] + 0.001
        }
    })
}

/// Each asset's share of the portfolio variance, `wᵢ (Σw)ᵢ / wᵀΣw`.
pub(crate) fn risk_shares(allocator: &Returns, weights: &Weights) -> Vec<f64> {
    let w = DVector::from_column_slice(weights.as_slice());
    let contributions = w.component_mul(&(&allocator.cov_matrix * &w));
    let total = contributions.sum();
    contributions.iter().map(|c| c / total).collect()
}

pub(crate) fn labeled() -> Returns {
    Returns::prices_matrix(full_rank_prices())
        .unwrap()
        .labeled(["SPY", "TLT", "GLD"])
        .unwrap()
}

/// The datasets in `tests/fixtures/datasets.json`, by name, as `tests/reference.rs` reads them.
pub(crate) fn datasets() -> Vec<(String, Returns)> {
    fixtures::datasets()
        .into_iter()
        .map(|dataset| {
            let data = match dataset.kind {
                fixtures::Kind::Prices => Returns::from_prices(&dataset.rows),
                fixtures::Kind::Returns => Returns::new(&dataset.rows),
            };
            (dataset.name, data.unwrap())
        })
        .collect()
}

/// Asserts `config`'s covariance on `data` is the fixture's `expected["covariance"]`, to
/// 1e-12 of its largest entry.
pub(crate) fn assert_reference(
    data: &Returns,
    config: &CovarianceConfig,
    expected: &serde_json::Value,
    what: &str,
) {
    let got = data.adjusted_covariance(config).unwrap();
    let want = DMatrix::from_row_iterator(
        got.nrows(),
        got.ncols(),
        expected["covariance"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap())),
    );
    assert!(
        (&got - &want).amax() <= 1e-12 * want.amax(),
        "{what}: {got} vs {want}"
    );
}
