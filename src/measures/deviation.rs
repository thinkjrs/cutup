//! Risk without squaring: the mean absolute deviation, and the mean shortfall below a
//! threshold.

use super::Scenarios;
use nalgebra::DMatrix;

/// The mean absolute deviation of `returns` from their `mean`.
pub(crate) fn mad(returns: &[f64], mean: f64) -> f64 {
    let total: f64 = returns.iter().map(|r| (r - mean).abs()).sum();
    total / returns.len() as f64
}

/// The mean shortfall of `returns` below `tau`: how far each falls short of it, or 0, on
/// average.
pub(crate) fn shortfall(returns: impl ExactSizeIterator<Item = f64>, tau: f64) -> f64 {
    let t = returns.len();
    let total: f64 = returns.map(|r| (tau - r).max(0.0)).sum();
    total / t as f64
}

/// The min-max form of the MAD over `returns`, a row per period, or with a threshold `tau` in
/// their units, of the mean shortfall below it: the deviations from each asset's mean, or the
/// shortfalls, as scenarios, a column per period, their weights within `[−1, 1]` for the
/// deviations and `[0, 1]` for the shortfalls, with no budget on them, starting at
/// [`rising`]. Each weight is within 1 rather than `1/T`: that scales the dual's optimum by
/// `T`, but not its multipliers, the weights, and keeps its entries near 1.
pub(crate) fn scenarios(returns: &DMatrix<f64>, tau: Option<f64>) -> Scenarios {
    let (t, n) = returns.shape();
    let (scenarios, weighting) = match tau {
        None => {
            let mean = returns.row_mean();
            let deviations = DMatrix::from_fn(n, t, |i, k| returns[(k, i)] - mean[i]);
            (deviations, (-1.0, 1.0))
        }
        Some(tau) => {
            let shortfalls = DMatrix::from_fn(n, t, |i, k| tau - returns[(k, i)]);
            (shortfalls, (0.0, 1.0))
        }
    };
    let start = rising(&scenarios);
    Scenarios {
        scenarios,
        weighting,
        budget: false,
        start,
        level: tau.unwrap_or(0.0),
    }
}

/// The most a weighting within `[low, high]` of each period makes of the periods' `sums`,
/// with no budget on it: each at whichever end makes more of it. With [`scenarios`]' sums at
/// a portfolio, that's `T` times its MAD, or its mean shortfall.
pub(crate) fn most(sums: &[f64], (low, high): (f64, f64)) -> f64 {
    sums.iter().map(|s| (low * s).max(high * s)).sum()
}

/// The periods whose `zₜ` start at their upper bound in [`MinMad`](crate::MinMad)'s program:
/// those where equal weights deviate upward, or fall short of the threshold, the column of
/// `scenarios` summing to more than 0.
///
/// Every asset row has a right-hand side of 0, so starting every `zₜ` at its lower bound, 0
/// for the shortfall, leaves those rows without a residual: a degenerate start, which the
/// linear program leaves only by widening its bounds, and more slowly. For the MAD, with
/// `zₜ` at `±1`, the signs of equal weights' deviations start `z` near where the optimum's are.
fn rising(scenarios: &DMatrix<f64>) -> Vec<usize> {
    (0..scenarios.ncols())
        .filter(|&k| scenarios.column(k).sum() > 0.0)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn the_most_a_weighting_makes_is_each_period_at_its_better_end() {
        let sums = [0.5, -0.25, 0.0, -1.0];
        assert_eq!(most(&sums, (-1.0, 1.0)), 1.75);
        assert_eq!(most(&sums, (0.0, 1.0)), 0.5);
        assert_eq!(most(&sums, (-2.0, 0.5)), 0.25 + 0.5 + 2.0);
        // It's the form's: the MAD's deviations and the shortfall's, times the periods.
        let returns = DMatrix::from_row_slice(4, 2, &[0.5, 0.25, -0.5, 0.0, 0.25, 0.5, 0.0, -0.25]);
        let held = nalgebra::DVector::from_vec(vec![0.5, 0.5]);
        let portfolio: Vec<f64> = (&returns * &held).iter().copied().collect();
        let mean = portfolio.iter().sum::<f64>() / 4.0;
        for tau in [None, Some(0.125)] {
            let form = scenarios(&returns, tau);
            assert_eq!(form.level, tau.unwrap_or(0.0));
            let sums = form.scenarios.tr_mul(&held);
            let expected = match tau {
                None => mad(&portfolio, mean),
                Some(tau) => shortfall(portfolio.iter().copied(), tau),
            };
            assert!(expected > 0.0);
            assert_eq!(most(sums.as_slice(), form.weighting), 4.0 * expected);
        }
    }

    #[test]
    fn the_start_is_where_equal_weights_rise() {
        // Columns summing to 2, −2, 0, 0.5 and −0.5: only those above 0 start at the upper
        // bound, a column that sums to exactly 0 not among them.
        let scenarios = DMatrix::from_column_slice(
            2,
            5,
            &[1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 0.25, 0.25, -0.25, -0.25],
        );
        assert_eq!(rising(&scenarios), vec![0, 3]);
    }
}
