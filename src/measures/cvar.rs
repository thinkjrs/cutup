//! Conditional value at risk: the average loss over the worst `1 − β` of the periods.

use super::Scenarios;
use super::tail::{tail_loss, tail_weight};
use crate::CutupError;
use nalgebra::DMatrix;

/// The CVaR at confidence `beta` of a portfolio's `returns`, one per period.
///
/// # Errors
///
/// [`CutupError::InvalidConfig`] for a `beta` outside (0, 1).
pub(crate) fn value(returns: &[f64], beta: f64) -> Result<f64, CutupError> {
    let cap = tail_weight(beta, returns.len())?;
    let losses = returns.iter().map(|r| -r).collect();
    Ok(tail_loss(losses, cap))
}

/// CVaR's min-max form over `returns`, a row per period, with each period weighing at most
/// `cap` in the tail: the losses as scenarios, a column per period, their weights within
/// `[0, cap]` and summing to 1, starting at [`starting_tail`].
pub(crate) fn scenarios(returns: &DMatrix<f64>, cap: f64) -> Scenarios {
    Scenarios {
        scenarios: returns.transpose().map(|r| -r),
        weighting: (0.0, cap),
        budget: true,
        start: starting_tail(returns, cap),
        level: 0.0,
    }
}

/// The scenarios whose `zₜ` start at `cap` in [`MinCvar`](crate::MinCvar)'s LP: those where
/// the equal-weight portfolio loses most, worst first, as many as the whole number nearest
/// `1/cap`, and at least one.
///
/// Every asset row of the LP has `b = 0`, so starting every `zₜ` at 0 leaves all those rows
/// without a residual: a degenerate start, which the LP leaves only by widening its bounds,
/// and more slowly. Starting these at the cap leaves asset `i`'s row a residual unless its
/// returns over them sum to zero, and starts `z` near a tail the optimum is likely to share.
/// From 200 assets that's faster than starting the first scenarios there: 0.31 s against
/// 0.48 s at 200, and 1.4 s against 2.7 s at 300.
///
/// The nearest whole number, not the floor: `1/cap` is `(1 − β)T`, which rounding can leave
/// just under a whole number, as for `β = 0.9` and `T = 10`. At least one, so that a cap over 1,
/// under one scenario's worth of tail, doesn't bring back the start at 0. Then `Σzₜ` can start
/// over 1, and the budget row's residual is negative, which phase 1 handles like any other.
fn starting_tail(returns: &DMatrix<f64>, cap: f64) -> Vec<usize> {
    let losses: Vec<f64> = returns.row_iter().map(|row| -row.sum()).collect();
    let mut scenarios: Vec<usize> = (0..returns.nrows()).collect();
    scenarios.sort_by(|&p, &q| losses[q].total_cmp(&losses[p]));
    let count = (1.0 / cap).round().max(1.0) as usize;
    scenarios.truncate(count.min(returns.nrows()));
    scenarios
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::dmatrix;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn the_start_is_the_equal_weight_tail_worst_first() {
        let returns = dmatrix![
            0.01, 0.02;
            -0.03, 0.01;
            -0.01, -0.04;
            0.00, -0.01;
            0.02, 0.01
        ];
        // At a cap of 1/2, two scenarios: the 5% loss, then the 2%.
        assert_eq!(starting_tail(&returns, 0.5), vec![2, 1]);
        // At 1/3, a third: the 1%.
        assert_eq!(starting_tail(&returns, 1.0 / 3.0), vec![2, 1, 3]);
        // Under one scenario's worth, still the worst, rather than every zₜ at 0.
        assert_eq!(starting_tail(&returns, 2.0), vec![2]);
        // A tail of 0.9 × 10 scenarios gives 1/cap just under 1, which still counts as one.
        let cap = 1.0 / ((1.0 - 0.9) * 10.0);
        assert!(1.0 / cap < 1.0);
        assert_eq!(starting_tail(&returns, cap), vec![2]);
    }
}
