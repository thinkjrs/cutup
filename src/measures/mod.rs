//! The risk measures the methods minimize and the statistics report: each one's value on a
//! portfolio's returns, and the form a solver minimizes it in, a quadratic form, the scenarios
//! of a min-max or the cuts of a cutting-plane method.

pub(crate) mod cvar;
pub(crate) mod deviation;
pub(crate) mod drawdowns;
pub(crate) mod tail;
pub(crate) mod variance;

use crate::certificate::Pieces;
use nalgebra::{DMatrix, DVector};

/// A measure's min-max form: the most a weighting `z` of the scenario vectors `dₜ`, within
/// bounds of its own, makes of `Σₜ zₜdₜᵀw`, which [`Portfolios::min_max`] minimizes over the
/// portfolios.
///
/// [`Portfolios::min_max`]: crate::dual::Portfolios::min_max
pub(crate) struct Scenarios {
    /// The `dₜ`, a column each, in the units the returns were scaled to.
    pub(crate) scenarios: DMatrix<f64>,
    /// The bounds of each `zₜ`.
    pub(crate) weighting: (f64, f64),
    /// Whether the `zₜ` sum to 1.
    pub(crate) budget: bool,
    /// The periods whose `zₜ` start at their upper bound.
    pub(crate) start: Vec<usize>,
    /// A constant in every scenario that's written as that much of each asset, which is the
    /// same on portfolios that sum to 1: the shortfall's threshold, and 0 without one. A
    /// unit more of budget doesn't add it, so the budget is priced without it.
    pub(crate) level: f64,
}

impl Scenarios {
    /// The worst case's [pieces](Pieces) around `weights`: what a small step from them adds
    /// to the most a weighting makes of the scenarios.
    ///
    /// Without a budget each scenario weighs whichever of its bounds makes more of it. One
    /// that comes to more than 0 keeps its upper bound across a small step, and one under 0
    /// its lower, so the step adds that much of each. One that comes to 0 adds the more of
    /// the two, by an extra variable no less than either. With a budget, as CVaR's, whose
    /// weighting is from 0, the worst case is a [tail](tail::edge) of the scenarios.
    ///
    /// A scenario is taken for 0, or two for equal, within [`tail::TIE`] of the terms they
    /// sum and of their largest entries. One taken so that isn't only adds a way for the
    /// step to cost.
    pub(crate) fn pieces(&self, weights: &DVector<f64>) -> Pieces {
        let scenarios = &self.scenarios;
        let sums = scenarios.tr_mul(weights);
        // What a sum is told from 0 against, or from another: the terms it sums, and
        // its scenario's largest entry, which a step of that much of a weight moves it by.
        // Without the entry, a sum the weights leave nothing but rounding is told by it.
        let terms = scenarios.abs().tr_mul(&weights.abs());
        let size = |t: usize| terms[t].max(scenarios.column(t).amax());
        let column = |t: usize| scenarios.column(t).into_owned();
        let (low, high) = self.weighting;
        let mut pieces = Pieces::default();
        if self.budget {
            let edge = tail::edge(sums.as_slice(), high, terms.max().max(scenarios.amax()));
            edge.pieces(&mut pieces, high, |t| (Some(column(t)), vec![]));
            return pieces;
        }
        let mut step = DVector::zeros(weights.len());
        let mut extra = Vec::new();
        for t in 0..scenarios.ncols() {
            if sums[t].abs() <= tail::TIE * size(t) {
                let more = pieces.extra(false);
                for bound in [low, high] {
                    pieces.at_most_zero(Some(column(t) * bound), vec![(more, -1.0)]);
                }
                extra.push((more, 1.0));
            } else {
                // Not 0, so its sign says which bound makes more of it.
                let bound = if sums[t].is_sign_positive() {
                    high
                } else {
                    low
                };
                step += column(t) * bound;
            }
        }
        pieces.at_most_zero(Some(step), extra);
        pieces
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    fn step(a: f64, b: f64) -> Option<DVector<f64>> {
        Some(DVector::from_vec(vec![a, b]))
    }

    #[test]
    fn a_worst_case_without_a_budget_has_a_piece_for_each_scenario_that_comes_to_nothing() {
        // At equal weights the first scenario comes to 0, the second to 1, the third to −1,
        // and the last is nothing at any weights.
        let form = Scenarios {
            scenarios: DMatrix::from_column_slice(
                2,
                4,
                &[1.0, -1.0, 2.0, 0.0, -4.0, 2.0, 0.0, 0.0],
            ),
            weighting: (-1.0, 3.0),
            budget: false,
            start: vec![],
            level: 0.0,
        };
        let pieces = form.pieces(&DVector::from_vec(vec![0.5, 0.5]));
        assert_eq!(pieces.extra, [false, false]);
        let rows = [
            // The first scenario's change at each bound is at most its variable, and so is
            // the last's.
            (step(-1.0, 1.0), vec![(0, -1.0)]),
            (step(3.0, -3.0), vec![(0, -1.0)]),
            (step(0.0, 0.0), vec![(1, -1.0)]),
            (step(0.0, 0.0), vec![(1, -1.0)]),
            // The second at its upper bound and the third at its lower, with the variables.
            (step(10.0, -2.0), vec![(0, 1.0), (1, 1.0)]),
        ];
        assert_eq!(pieces.rows, rows);
    }

    #[test]
    fn a_scenario_the_weights_leave_only_rounding_of_comes_to_nothing() {
        // All in the first asset, the scenario sums 1e-9 of terms no larger. It's 0 against
        // its other entry of 4, which a billionth of a weight would move it by more than.
        let form = Scenarios {
            scenarios: DMatrix::from_column_slice(2, 1, &[1e-9, 4.0]),
            weighting: (-1.0, 1.0),
            budget: false,
            start: vec![],
            level: 0.0,
        };
        let pieces = form.pieces(&DVector::from_vec(vec![1.0, 0.0]));
        assert_eq!(pieces.extra, [false]);
        assert_eq!(pieces.rows.len(), 3);
    }

    #[test]
    fn a_worst_case_with_a_budget_is_the_tail_of_its_scenarios() {
        // Every scenario comes to 1 at equal weights, so all three are level with the edge,
        // with the whole tail left for them.
        let form = Scenarios {
            scenarios: DMatrix::from_column_slice(2, 3, &[2.0, 0.0, 0.0, 2.0, 1.0, 1.0]),
            weighting: (0.0, 0.5),
            budget: true,
            start: vec![],
            level: 0.0,
        };
        let pieces = form.pieces(&DVector::from_vec(vec![0.5, 0.5]));
        assert_eq!(pieces.extra, [false, true, true, true]);
        let rows = [
            (step(2.0, 0.0), vec![(0, -1.0), (1, -1.0)]),
            (step(0.0, 2.0), vec![(0, -1.0), (2, -1.0)]),
            (step(1.0, 1.0), vec![(0, -1.0), (3, -1.0)]),
            (None, vec![(0, 1.0), (1, 0.5), (2, 0.5), (3, 0.5)]),
        ];
        assert_eq!(pieces.rows, rows);
    }
}
