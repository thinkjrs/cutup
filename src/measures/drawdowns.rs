//! Drawdowns: how far a running sum of returns is below its highest so far, period by
//! period, and the cuts CDaR, the tail of the drawdowns, is minimized by.

use super::tail::{Change, TIE, edge, tail_loss, tail_weight};
use crate::CutupError;
use crate::certificate::Pieces;
use crate::problem::{Cut, Cuts};
use nalgebra::{DMatrix, DVector};
use std::collections::BTreeMap;

/// The drawdown after each period of `returns`: how far their running sum, from 0 before the
/// first, is below its highest so far.
pub(crate) fn drawdowns(returns: &[f64]) -> impl Iterator<Item = f64> + '_ {
    let mut sum = 0.0f64;
    let mut peak = 0.0f64;
    returns.iter().map(move |r| {
        sum += r;
        peak = peak.max(sum);
        peak - sum
    })
}

/// The CDaR at confidence `beta` of a portfolio's `returns`, one per period: the average of
/// its worst `1 − β` drawdowns.
///
/// # Errors
///
/// [`CutupError::InvalidConfig`] for a `beta` outside (0, 1).
pub(crate) fn cdar(returns: &[f64], beta: f64) -> Result<f64, CutupError> {
    let cap = tail_weight(beta, returns.len())?;
    Ok(tail_loss(drawdowns(returns).collect(), cap))
}

/// The largest drawdown of a portfolio's `returns`.
pub(crate) fn max_drawdown(returns: &[f64]) -> f64 {
    drawdowns(returns).fold(0.0, f64::max)
}

/// The average drawdown of a portfolio's `returns`, over every period.
pub(crate) fn average_drawdown(returns: &[f64]) -> f64 {
    let total: f64 = drawdowns(returns).sum();
    total / returns.len() as f64
}

/// The running sums of a portfolio's scaled returns, to find its drawdowns and its cut.
pub(crate) struct Drawdowns<'a> {
    returns: &'a DMatrix<f64>,
    /// Row `k` is the sum of the first `k` periods' returns, each asset's: row 0 is 0.
    sums: DMatrix<f64>,
    cap: f64,
}

impl<'a> Drawdowns<'a> {
    pub(crate) fn new(returns: &'a DMatrix<f64>, cap: f64) -> Self {
        let (t, n) = returns.shape();
        let mut sums = DMatrix::zeros(t + 1, n);
        for k in 0..t {
            let next = sums.row(k) + returns.row(k);
            sums.set_row(k + 1, &next);
        }
        Self { returns, sums, cap }
    }
}

impl Drawdowns<'_> {
    /// The CDaR's [pieces](Pieces) around `weights`: what a small step from them adds to it.
    ///
    /// A drawdown is its peak's running sum less its period's, and the peak is the highest
    /// sum so far. So a step changes it by the most of what it adds to each sum as high as
    /// the peak, less what it adds to the period's. The CDaR is the [tail](edge) of the
    /// drawdowns, by those changes.
    ///
    /// Two sums are equal within [`TIE`] of the terms they sum and of the largest of the
    /// sums' entries, as two drawdowns are.
    pub(crate) fn pieces(&self, weights: &[f64]) -> Pieces {
        let w = DVector::from_column_slice(weights);
        let sums = &self.sums * &w;
        // A drawdown is one sum less another, each told by its terms and by the largest
        // entry of the sums, as a scenario's is.
        let size = 2.0 * (self.sums.abs() * w.abs()).max().max(self.sums.amax());
        let periods = self.returns.nrows();
        // Each period's drawdown, and the sums before it as high as its peak.
        let (mut peak, mut high) = (0.0f64, vec![0]);
        let (mut falls, mut peaks) = (Vec::with_capacity(periods), Vec::with_capacity(periods));
        for k in 1..=periods {
            peak = peak.max(sums[k]);
            high.push(k);
            high.retain(|&j| peak - sums[j] <= TIE * size);
            falls.push(peak - sums[k]);
            peaks.push(high.clone());
        }
        let edge = edge(&falls, self.cap, size);
        let mut pieces = Pieces::default();
        // What a step adds to each peak a drawdown at the edge falls from: so much of the
        // step where one sum is the peak, or where those that are have the same in every
        // asset, and otherwise an extra variable no less than any of theirs, one for all the
        // periods that fall from the same sums.
        let row = |k: usize| self.sums.row(k).transpose();
        let mut shared: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
        let mut changes: Vec<Option<Change>> = vec![None; periods];
        for &period in edge.above.iter().chain(&edge.level) {
            let mut from: Vec<usize> = Vec::new();
            for &peak in &peaks[period] {
                if !from.iter().any(|&kept| row(kept) == row(peak)) {
                    from.push(peak);
                }
            }
            changes[period] = Some(if let [only] = from[..] {
                (Some(row(only) - row(period + 1)), vec![])
            } else {
                let peak = *shared.entry(from.clone()).or_insert_with(|| {
                    let peak = pieces.extra(false);
                    for &k in &from {
                        pieces.at_most_zero(Some(row(k)), vec![(peak, -1.0)]);
                    }
                    peak
                });
                (Some(-row(period + 1)), vec![(peak, 1.0)])
            });
        }
        let change = |period: usize| changes[period].clone().expect("a period at the edge");
        edge.pieces(&mut pieces, self.cap, change);
        pieces
    }
}

impl Cuts for Drawdowns<'_> {
    /// The cut at `weights`, and their CDaR, in the scaled returns' units. The cut is
    /// `Σₜ qₜ(Sₚ₍ₜ₎ − Sₜ)`: `S` the running sums, `p(t)` the peak before period `t`, and `q` the
    /// tail's weight on each drawdown, the worst first, up to `cap` each and 1 in all. Its
    /// product with any weights is at most their CDaR, and with `weights` it's theirs.
    fn cut(&self, weights: &[f64]) -> Cut {
        let w = DVector::from_column_slice(weights);
        let portfolio = self.returns * &w;
        let (mut sum, mut peak, mut at) = (0.0f64, 0.0f64, 0);
        let mut falls: Vec<(f64, usize, usize)> = Vec::with_capacity(portfolio.len());
        for (k, r) in portfolio.iter().enumerate() {
            sum += r;
            if sum > peak {
                peak = sum;
                at = k + 1;
            }
            falls.push((peak - sum, at, k + 1));
        }
        // The worst first, the earlier of equal ones first. Only the worst ⌈1/cap⌉ are in the
        // tail, one more for rounding, as in `tail_loss`: only those are sorted.
        let worst_first = |a: &(f64, usize, usize), b: &(f64, usize, usize)| {
            b.0.total_cmp(&a.0).then(a.2.cmp(&b.2))
        };
        let tail = ((1.0 / self.cap).ceil() as usize + 1).min(falls.len());
        if tail < falls.len() {
            falls.select_nth_unstable_by(tail, worst_first);
        }
        falls[..tail].sort_by(worst_first);
        let mut cut = DVector::zeros(w.len());
        let (mut left, mut cdar) = (1.0f64, 0.0);
        for &(fall, from, to) in &falls[..tail] {
            let share = self.cap.min(left);
            for (i, c) in cut.iter_mut().enumerate() {
                *c += (self.sums[(from, i)] - self.sums[(to, i)]) * share;
            }
            cdar += share * fall;
            left -= share;
            if left <= 0.0 {
                break;
            }
        }
        Cut {
            gradient: cut,
            value: cdar,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::factor_returns;
    use crate::{Returns, Weights};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn a_cut_measures_cdar_at_its_weights_and_bounds_it_elsewhere() {
        let data = Returns::returns_matrix(factor_returns(5, 60, 11)).unwrap();
        let cap = tail_weight(0.8, 60).unwrap();
        let drawdowns = Drawdowns::new(&data.returns, cap);
        let weights = [0.4, 0.1, 0.2, 0.0, 0.3];
        let Cut {
            gradient: cut,
            value: cdar,
        } = drawdowns.cut(&weights);
        let want = data.cdar(&Weights::from(weights.to_vec()), 0.8).unwrap();
        assert!((cdar - want).abs() <= 1e-15, "{cdar} vs {want}");
        let at = cut.dot(&DVector::from_column_slice(&weights));
        assert!((at - want).abs() <= 1e-15, "{at} vs {want}");
        for other in [
            [0.2; 5],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.5, 0.0],
        ] {
            let below = cut.dot(&DVector::from_column_slice(&other));
            let actual = data.cdar(&Weights::from(other.to_vec()), 0.8).unwrap();
            assert!(below <= actual + 1e-15, "{below} > {actual}");
        }
    }

    #[test]
    fn a_cut_measures_from_the_earliest_of_equal_peaks() {
        // All on asset 0's half: the portfolio returns 0.5, then exactly 0, then −0.5, so the
        // running sum peaks at 0.5 after both the first and the second period. Asset by asset
        // the second period moved, so the two peaks give different cuts: the first is kept.
        let returns = DMatrix::from_row_slice(3, 2, &[0.5, 0.5, 0.25, -0.25, -0.75, -0.25]);
        let drawdowns = Drawdowns::new(&returns, tail_weight(0.9, 3).unwrap());
        let Cut {
            gradient: cut,
            value: cdar,
        } = drawdowns.cut(&[0.5, 0.5]);
        assert_eq!(cdar, 0.5);
        // The running sums after the first period less those after the third: (0.5, 0.5) − 0.
        assert_eq!(cut, DVector::from_vec(vec![0.5, 0.5]));
    }

    #[test]
    fn a_cut_counts_the_drawdown_rounding_leaves_in_the_tail() {
        // At β = 0.5 over 10 periods each of the worst 5 drawdowns weighs 0.2, which leaves about
        // 5.6e-17 of the tail for the sixth, as for CVaR. All on asset 0, the drawdowns shrink
        // from 0.10 after the first period to 0.01 after the tenth, so the sixth is after the
        // sixth period, and asset 1's only return, a loss of 1e200 in that period, reaches the
        // cut through it alone.
        let mut returns = DMatrix::zeros(10, 2);
        returns[(0, 0)] = -0.10;
        for k in 1..10 {
            returns[(k, 0)] = 0.01;
        }
        returns[(5, 1)] = -1e200;
        let drawdowns = Drawdowns::new(&returns, tail_weight(0.5, 10).unwrap());
        let cut = drawdowns.cut(&[1.0, 0.0]).gradient;
        assert!(cut[1] > 1e183, "{}", cut[1]);
    }

    #[test]
    fn a_drawdown_from_two_peaks_changes_by_the_more_of_theirs() {
        // All in the first asset, the sums are 4, 3, 4 and 7e-9, then 2 and 7e-9: the last
        // period's drawdown is the tail, and falls from the third sum or, within a billionth
        // of the 8 they're told against, the first. The sums differ, so the step adds the
        // more of the two, by a variable.
        let high = 1.0 + 7e-9;
        let returns = DMatrix::from_row_slice(4, 2, &[4.0, 0.0, -1.0, 0.0, high, 0.0, -2.0, 1.0]);
        let pieces = Drawdowns::new(&returns, 1.0).pieces(&[1.0, 0.0]);
        let third = 3.0 + high;
        let row = |a: f64, b: f64| Some(DVector::from_vec(vec![a, b]));
        assert_eq!(pieces.extra, [false, false, true]);
        let rows = [
            // Each peak's sums are at most the variable.
            (row(4.0, 0.0), vec![(0, -1.0)]),
            (row(third, 0.0), vec![(0, -1.0)]),
            // The variable less the period's sums is at most the threshold and the excess,
            // which are all of the tail.
            (
                row(-(third - 2.0), -1.0),
                vec![(0, 1.0), (1, -1.0), (2, -1.0)],
            ),
            (None, vec![(1, 1.0), (2, 1.0)]),
        ];
        assert_eq!(pieces.rows, rows);
    }

    #[test]
    fn a_drawdown_from_one_peak_or_from_equal_sums_changes_by_its_slope() {
        // Nothing moves in the second period, so the first two sums are the same in both
        // assets: one peak, and the last period's drawdown is its sums less the period's.
        let returns = DMatrix::from_row_slice(3, 2, &[1.0, 0.0, 0.0, 0.0, -1.0, -1.0]);
        let pieces = Drawdowns::new(&returns, 1.0).pieces(&[1.0, 0.0]);
        assert_eq!(pieces.extra, [false, true]);
        let rows = [
            (
                Some(DVector::from_vec(vec![1.0, 1.0])),
                vec![(0, -1.0), (1, -1.0)],
            ),
            (None, vec![(0, 1.0), (1, 1.0)]),
        ];
        assert_eq!(pieces.rows, rows);
    }
}
