//! Conditional value at risk: measuring it, and the long-only portfolio that minimizes it.

use crate::dual::{Portfolios, unit_scale};
use crate::measures::tail::{tail_loss, tail_weight};
use crate::measures::{self, Scenarios};
use crate::report::{Objective, Reporting};
use crate::solver::Steps;
use crate::{Allocation, Context, CutupError, Returns, Solution, WeightBounds, Weights};
use nalgebra::DVector;

#[cfg(feature = "serde")]
mod serde_impl;

/// The long-only portfolio with the lowest conditional value at risk (CVaR, or expected
/// shortfall): the average loss over the worst `1 − β` of the return scenarios, for a
/// confidence `β`, 0.95 by default (Rockafellar and Uryasev, 2000).
///
/// The scenarios are the returns in [`Returns`], one per row, each equally likely, so CVaR is in
/// their units and period: with daily returns, it's daily CVaR. When `(1 − β)T` isn't a whole
/// number of the `T` scenarios, the last one in the tail counts in part; when it's under one,
/// CVaR is the worst loss.
///
/// Unlike the variance-based methods it looks only at the scenarios' losses, not at a
/// covariance, so it can spread weight differently when returns are skewed or fat-tailed. It
/// needs enough scenarios to have a tail worth averaging: at 95% that's at least 20.
///
/// ```
/// use cutup::{MinCvar, Returns, WeightBounds};
///
/// let returns = [
///      [ 0.010, -0.020,  0.005],
///      [-0.004,  0.015,  0.002],
///      [ 0.007,  0.003, -0.006],
///      [ 0.002, -0.001,  0.004],
///      [-0.003,  0.006,  0.001],
/// ];
/// let data = Returns::new(&returns)?;
///
/// let method = MinCvar::default().confidence(0.8).bounds(WeightBounds::uniform(0.0, 0.6));
/// let weights = data.allocate(&method)?;
/// let cvar = data.cvar(&weights, 0.8)?;
///
/// // No asset alone does better.
/// for asset in 0..3 {
///     let mut alone = vec![0.0; 3];
///     alone[asset] = 1.0;
///     assert!(cvar <= data.cvar(&alone.into(), 0.8)? + 1e-12);
/// }
/// # Ok::<(), cutup::CutupError>(())
/// ```
///
/// # Errors
///
/// * [`CutupError::InvalidConfig`] if the confidence isn't in `(0, 1)`, or the target return
///   isn't finite.
/// * [`CutupError::InvalidAssetValue`] if an asset's lower bound is negative or not finite, or
///   its upper bound is below its lower bound or NaN. For [uniform](WeightBounds::uniform)
///   bounds, it's [`CutupError::InvalidConfig`].
/// * [`CutupError::DimensionMismatch`] if per-asset bounds don't have one entry per asset.
/// * [`CutupError::UnknownAsset`] or [`CutupError::DuplicateAsset`] if a setting names an
///   asset that isn't in the data, or names one twice.
/// * [`CutupError::InfeasibleBounds`] if the bounds can't sum to 1.
/// * [`CutupError::InvalidConfig`] if a [group](WeightBounds::group) has no members, its
///   lower limit is negative or not finite, or its upper limit is below it or NaN, or a
///   [named group](WeightBounds::named_group)'s name is empty.
/// * [`CutupError::InfeasibleGroups`] if no portfolio within the bounds meets every
///   [group](WeightBounds::group).
/// * [`CutupError::DuplicateConstraint`] if two [named groups](WeightBounds::named_group)
///   have the same name.
/// * [`CutupError::TargetReturnOutOfRange`] if no portfolio within the bounds and groups has
///   the target return, by the sample mean of the returns.
/// * [`CutupError::NotConverged`] if the linear program stops early, which only extreme inputs
///   should cause.
///
/// # Report
///
/// A [run](Returns::run)'s report certifies the weights: its objective is their CVaR, and
/// the budget, a target return, and each group and bound that binds has its
/// [price](crate::Binding::shadow_price) in CVaR per unit.
///
/// ```
/// use cutup::{Constraint, MinCvar, Returns, Status};
///
/// // Two assets that hedge each other, and a third that loses 1% either way.
/// let data = Returns::new(&[[-0.02, 0.02, -0.01], [0.02, -0.02, -0.01]])?;
/// let report = data.run(&MinCvar::default().confidence(0.5)).report()?;
/// assert_eq!(report.status(), Status::Optimal);
/// // Half in each of the hedge loses nothing, so a unit more to invest adds no CVaR.
/// assert!(report.objective().unwrap().value().abs() < 1e-15);
/// assert!(report.shadow_price(&Constraint::Budget).unwrap().abs() < 1e-15);
/// # Ok::<(), cutup::CutupError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(as = "serde_impl::Wire"))]
#[non_exhaustive]
#[must_use]
pub struct MinCvar {
    confidence: f64,
    bounds: WeightBounds,
    target_return: Option<f64>,
}

impl Default for MinCvar {
    fn default() -> Self {
        Self {
            confidence: 0.95,
            bounds: WeightBounds::default(),
            target_return: None,
        }
    }
}

impl MinCvar {
    /// Sets the confidence `β`, in `(0, 1)`: CVaR averages the worst `1 − β` of the
    /// scenarios. Defaults to 0.95.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{CutupError, MinCvar, Returns, Weights};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    /// ])?;
    /// let weights = data.allocate(&MinCvar::default().confidence(0.6))?;
    /// // It minimizes CVaR at this confidence: no more than equal weights'.
    /// let equal = Weights::from(vec![1.0 / 3.0; 3]);
    /// assert!(data.cvar(&weights, 0.6)? <= data.cvar(&equal, 0.6)?);
    ///
    /// let err = data.allocate(&MinCvar::default().confidence(1.0));
    /// assert_eq!(err, Err(CutupError::InvalidConfig { field: "confidence", value: 1.0 }));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn confidence(mut self, beta: f64) -> Self {
        self.confidence = beta;
        self
    }

    /// Keeps each weight within `bounds`. Defaults to long-only with no caps.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MinCvar, Returns, WeightBounds};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    /// ])?;
    /// let free = data.allocate(&MinCvar::default().confidence(0.6))?;
    /// let capped = MinCvar::default().confidence(0.6).bounds(WeightBounds::uniform(0.0, 0.4));
    /// let weights = data.allocate(&capped)?;
    /// // Uncapped, one asset holds more than 40%; capped, none does.
    /// assert!(free.iter().any(|&w| w > 0.4));
    /// assert!(weights.iter().all(|&w| w <= 0.4 + 1e-12));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn bounds(mut self, bounds: WeightBounds) -> Self {
        self.bounds = bounds;
        self
    }

    /// Requires an expected portfolio return, by the sample mean of the returns, of
    /// `target`.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{CutupError, MinCvar, Returns};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    /// ])?;
    /// let weights = data.allocate(&MinCvar::default().target_return(0.002))?;
    /// assert!((data.stats(&weights)?.expected_return() - 0.002).abs() < 1e-12);
    ///
    /// // No long-only portfolio earns more than its best asset.
    /// let err = data.allocate(&MinCvar::default().target_return(0.01));
    /// assert!(matches!(err, Err(CutupError::TargetReturnOutOfRange { .. })));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn target_return(mut self, target: f64) -> Self {
        self.target_return = Some(target);
        self
    }
}

impl Allocation for MinCvar {
    /// Solves the linear program's dual, which has a row per asset rather than per scenario.
    ///
    /// CVaR is the most a probability weighting `z` of the scenarios can make of the loss,
    /// `max zᵀ(−Rw)` over `0 ≤ zₜ ≤ 1/((1 − β)T)` with `Σzₜ = 1`, so minimizing it is a
    /// min-max. Swapping the two and writing the minimum over the portfolio as its own dual
    /// gives a maximization over `z` and that dual's multipliers, one row per asset, whose
    /// multipliers are the weights.
    fn allocate(&self, data: &Returns) -> Result<Weights, CutupError> {
        let (portfolios, form, unit) = self.program(data, &mut Steps::default())?;
        let (weights, _) = portfolios.min_max(&form, unit)?;
        Ok(data.weights(weights))
    }

    fn solve(&self, data: &Returns, context: &mut Context<'_>) -> Result<Solution, CutupError> {
        // A run has no options for a method to read yet.
        let _ = context;
        let mut reporting = Reporting::new(data);
        let (portfolios, form, unit) = self.program(data, reporting.steps())?;
        let solved = portfolios.solved(&form, unit, reporting.steps())?;
        // After the solve, which finds whatever is wrong with the bounds first.
        let called = reporting.called(Some(&self.bounds))?;
        let named = called.named();
        // The worst case at the weights is their CVaR on the scaled returns, whose losses
        // the scenarios are. The program minimizes that, so what's reported is one `unit`th
        // of its objective, and each price that much of its multiplier.
        let held = DVector::from_column_slice(&solved.weights);
        let cap = form.weighting.1;
        let value = tail_loss(form.scenarios.tr_mul(&held).as_slice().to_vec(), cap);
        // Each loss sums an asset's return times its weight, and a hedge's cancel, so the
        // CVaR is measured against the same tail of those terms' sizes: the most a weighting
        // makes of them.
        let sizes = form.scenarios.abs().tr_mul(&held.abs());
        let size = tail_loss(sizes.as_slice().to_vec(), cap);
        let worst = (value, size);
        let certified = portfolios.certify(&form, &solved, worst, (unit, 1.0 / unit), named);
        let weights = data.weights(solved.weights);
        let objective = Objective::Cvar(data.cvar(&weights, self.confidence)?);
        Ok(reporting.optimum(weights, objective, certified))
    }
}

impl MinCvar {
    /// The portfolios to choose from, CVaR's min-max form on the returns scaled, and the
    /// power of two they're scaled by. The programs that check the portfolios count their
    /// pivots in `steps`.
    fn program(
        &self,
        data: &Returns,
        steps: &mut Steps,
    ) -> Result<(Portfolios, Scenarios, f64), CutupError> {
        let returns = &data.returns;
        let cap = tail_weight(self.confidence, returns.nrows())?;
        let portfolios = Portfolios::new(data, &self.bounds, self.target_return, steps)?;
        // CVaR scales with the returns, and its minimizer doesn't change, so the program is
        // solved on returns scaled to at most 1 in size: next to the bounds and the budget's
        // entries, which don't scale, returns near 1e100 or 1e-100 leave the simplex method's
        // tolerances meaningless. A power of two, so that the scaling is exact.
        let unit = unit_scale(returns.amax());
        let returns = &(returns * unit);
        let form = measures::cvar::scenarios(returns, cap);
        Ok((portfolios, form, unit))
    }
}

impl Returns {
    /// The conditional value at risk of `weights` at confidence `beta`: the average loss over
    /// the worst `1 − β` of the return scenarios, each row of returns one equally likely
    /// scenario. When `(1 − β)T` isn't a whole number of the `T` scenarios, the last one in
    /// the tail counts in part; when it's under one, this is the worst loss. A gain counts as
    /// a negative loss, so CVaR can be negative.
    ///
    /// This is what [`MinCvar`] minimizes.
    ///
    /// As for [`Returns::stats`], the weights are taken relative to the largest of them in
    /// size, so one more than about `1e323` times smaller than it counts as 0, whatever its
    /// asset's returns.
    ///
    /// # Errors
    ///
    /// * [`CutupError::InvalidConfig`] if `beta` isn't in `(0, 1)`.
    /// * [`CutupError::DimensionMismatch`] if there isn't one weight per asset.
    /// * [`CutupError::LabelMismatch`] if the weights are labeled with other assets than the
    ///   data, or in another order. Weights labeled by column, such as `Weights::from(vec)`,
    ///   are taken in column order.
    /// * [`CutupError::NonFiniteWeight`] if a weight is NaN or infinite.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::Returns;
    ///
    /// // Losses of 4%, 2%, 1% and a 1% gain: the worst half averages 3%.
    /// let returns = [[-0.04], [-0.02], [-0.01], [0.01]];
    /// let data = Returns::new(&returns)?;
    /// let cvar = data.cvar(&vec![1.0].into(), 0.5)?;
    /// assert!((cvar - 0.03).abs() < 1e-15);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn cvar(&self, weights: &Weights, beta: f64) -> Result<f64, CutupError> {
        // The confidence is checked first, as it always was. The rest is `stats`'s, which
        // divides the weights by a power of two before they meet the returns: weights of
        // 1e308 and -1e308 times returns of 10 overflow before they cancel.
        tail_weight(beta, self.returns.nrows())?;
        self.portfolio_stats(weights, false)?.cvar(beta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::warns_only_of_another;
    use nalgebra::{DMatrix, dmatrix};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    fn allocator() -> Returns {
        Returns::returns_matrix(dmatrix![
             0.010, -0.020,  0.005;
            -0.004,  0.015,  0.002;
             0.007,  0.003, -0.006;
             0.002, -0.001,  0.004;
            -0.003,  0.006,  0.001;
             0.004, -0.008,  0.003;
            -0.006,  0.011, -0.002;
             0.001,  0.002, -0.004
        ])
        .unwrap()
    }

    /// The largest of a report's residuals.
    fn residual(report: &crate::Report) -> f64 {
        let kkt = report.kkt().unwrap();
        [kkt.stationarity(), kkt.dual(), kkt.complementarity()]
            .into_iter()
            .fold(kkt.primal(), f64::max)
    }

    #[test]
    fn a_report_certifies_the_weights_on_every_dataset() {
        let (mut reports, mut several) = (0, 0);
        for (name, data) in crate::test_support::datasets() {
            let n = data.labels().len();
            let mean = data.returns.row_mean().sum() / n as f64;
            for beta in [0.5, 0.9, 0.95] {
                let plain = MinCvar::default().confidence(beta);
                let grouped = WeightBounds::default().group([0, 1], 0.1, 0.4);
                let mut methods = vec![plain.clone()];
                if n >= 3 {
                    methods.push(plain.clone().bounds(WeightBounds::uniform(0.02, 0.6)));
                    methods.push(plain.clone().bounds(grouped.clone().group([2], 0.3, 1.0)));
                    methods.push(plain.clone().target_return(mean));
                    methods.push(plain.clone().bounds(grouped).target_return(mean));
                }
                for method in methods {
                    // Some of these bounds leave a dataset no portfolio.
                    let Ok(weights) = data.allocate(&method) else {
                        continue;
                    };
                    let report = data.run(&method).report().unwrap();
                    let what = format!("{name} {method:?}");
                    assert_eq!(report.weights(), &weights, "{what}");
                    assert_eq!(report.status(), crate::Status::Optimal, "{what} {report:?}");
                    assert!(residual(&report) <= 1e-12, "{what} {report:?}");
                    let cvar = data.cvar(&weights, beta).unwrap();
                    assert_eq!(report.objective(), Some(Objective::Cvar(cvar)), "{what}");
                    // Told of another portfolio only where one does as well.
                    let within = |bounds| method.clone().bounds(bounds);
                    let told = warns_only_of_another(&data, &method.bounds, &report, within);
                    several += usize::from(told);
                    let iterations = report.iterations().unwrap();
                    assert!(iterations.simplex() > 0, "{what}");
                    assert_eq!((iterations.active_set(), iterations.newton()), (0, 0));
                    reports += 1;
                }
            }
        }
        assert!(reports > 60, "{reports}");
        // Some of the datasets have assets that move together, or a measure of nothing.
        assert!(several > 0, "{several}");
    }

    #[test]
    fn a_report_prices_a_hedge_s_budget_and_its_group_s_cap() {
        // `groups_hold_a_hedge_at_their_limits`'s: CVaR is 0.02|A − B| + 0.01C, least at
        // A = B, where it's 0.01 of what the two leave of the budget. So a unit of budget is
        // worth 0.01, and a unit more of A, which B matches, takes 0.02 off.
        let data = Returns::returns_matrix(dmatrix![
            -0.02,  0.02, -0.01;
             0.02, -0.02, -0.01
        ])
        .unwrap();
        let bounds = WeightBounds::default().group(["0"], 0.0, 0.2);
        let method = MinCvar::default().confidence(0.5).bounds(bounds);
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.status(), crate::Status::Optimal, "{report:?}");
        let Some(Objective::Cvar(cvar)) = report.objective() else {
            panic!("{report:?}");
        };
        assert!((cvar - 0.006).abs() < 1e-15, "{cvar}");
        let cap = crate::Constraint::Group {
            name: "0".into(),
            side: crate::Side::Upper,
        };
        let prices: Vec<_> = report
            .binding()
            .iter()
            .map(|binding| (binding.constraint().clone(), binding.shadow_price()))
            .collect();
        assert_eq!(prices.len(), 2, "{prices:?}");
        assert_eq!(prices[0].0, crate::Constraint::Budget);
        assert!((prices[0].1 - 0.01).abs() < 1e-15, "{prices:?}");
        assert_eq!(prices[1].0, cap);
        assert!((prices[1].1 - 0.02).abs() < 1e-15, "{prices:?}");
    }

    #[test]
    fn a_report_s_prices_are_the_cvar_s_worth_of_each_limit() {
        // CVaR doubles with the portfolio, so the least of it is what its limits are worth
        // at their prices: the budget's and the target's, each floor's, and less each
        // cap's. On returns that the program scales by 8, with every kind of limit binding.
        let data = Returns::returns_matrix(crate::test_support::factor_returns(6, 40, 3)).unwrap();
        assert_eq!(unit_scale(data.returns.amax()), 8.0);
        let target = data.returns.row_mean().sum() / 6.0;
        let bounds = WeightBounds::uniform(0.1, 0.25)
            .group([0, 1], 0.0, 0.3)
            .group([2, 3], 0.4, 1.0);
        let method = MinCvar::default()
            .confidence(0.8)
            .bounds(bounds)
            .target_return(target);
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.status(), crate::Status::Optimal, "{report:?}");
        let mut kinds = [false; 6];
        let mut worth = 0.0;
        for binding in report.binding() {
            let price = binding.shadow_price();
            let (kind, limit) = match binding.constraint() {
                crate::Constraint::Budget => (0, 1.0),
                crate::Constraint::TargetReturn => (1, target),
                crate::Constraint::Bound { side, .. } => match side {
                    crate::Side::Lower => (2, 0.1),
                    crate::Side::Upper => (3, -0.25),
                },
                crate::Constraint::Group { name, side } => match (name.as_str(), side) {
                    ("0 + 1", crate::Side::Upper) => (4, -0.3),
                    ("2 + 3", crate::Side::Lower) => (5, 0.4),
                    other => panic!("{other:?}"),
                },
                other => panic!("{other:?}"),
            };
            assert!(price.abs() > 1e-4, "{binding:?}");
            kinds[kind] = true;
            worth += price * limit;
        }
        assert_eq!(kinds, [true; 6], "{report:?}");
        let cvar = report.objective().unwrap().value();
        assert!(cvar > 1e-3, "{cvar}");
        assert!((worth - cvar).abs() < 1e-12 * cvar, "{worth} {cvar}");
    }

    #[test]
    fn a_report_s_prices_are_what_a_little_more_of_a_limit_changes() {
        // Between two portfolios' worth of constraints the least CVaR is linear in a limit,
        // and its slope is the price: a target's what a unit more of it adds, and a cap's
        // what a unit more of it takes off.
        let data = allocator();
        let least = |target: f64, cap: f64| {
            let bounds = WeightBounds::default().group([0, 1], 0.0, cap);
            let method = MinCvar::default().bounds(bounds).target_return(target);
            data.run(&method).report().unwrap()
        };
        let cvar = |target: f64, cap: f64| least(target, cap).objective().unwrap().value();
        let (target, cap, step) = (0.0009, 0.6, 1e-6);
        let report = least(target, cap);
        assert_eq!(report.status(), crate::Status::Optimal, "{report:?}");
        let name = crate::Constraint::Group {
            name: "0 + 1".into(),
            side: crate::Side::Upper,
        };
        let priced = report
            .shadow_price(&crate::Constraint::TargetReturn)
            .unwrap();
        let slope = (cvar(target + step, cap) - cvar(target - step, cap)) / (2.0 * step);
        assert!(slope > 1.0, "{slope}");
        assert!((priced - slope).abs() < 1e-7 * slope, "{priced} {slope}");
        let priced = report.shadow_price(&name).unwrap();
        let slope = (cvar(target, cap - step) - cvar(target, cap + step)) / (2.0 * step);
        assert!(slope > 1e-3, "{slope}");
        assert!((priced - slope).abs() < 1e-7 * slope, "{priced} {slope}");
    }

    #[test]
    fn a_report_certifies_a_hedge_whose_cvar_is_only_its_rounding() {
        // B moves `ratio` times as far as A, the other way, so the two in that ratio lose
        // nothing in any period but what rounding leaves them: a CVaR near 1e-18, of returns
        // near 1e-2. The tail makes as little of them, and what the two differ by is measured
        // against the terms they sum, not against the nothing those come to. C loses 1%
        // whatever happens, and is left out.
        let moves = [
            0.013, -0.021, 0.008, -0.004, 0.017, -0.011, 0.006, -0.019, 0.002, 0.009, -0.007, 0.015,
        ];
        for ratio in [1.5, 0.7, 2.5] {
            let returns = DMatrix::from_fn(12, 3, |t, i| match i {
                0 => moves[t],
                1 => -ratio * moves[t],
                _ => -0.01,
            });
            let data = Returns::returns_matrix(returns).unwrap();
            for beta in [0.5, 0.8, 0.9] {
                let method = MinCvar::default().confidence(beta);
                let report = data.run(&method).report().unwrap();
                let what = format!("{ratio} {beta} {report:?}");
                assert_eq!(report.status(), crate::Status::Optimal, "{what}");
                assert!(residual(&report) <= 1e-12, "{what}");
                assert!(report.objective().unwrap().value().abs() < 1e-15, "{what}");
                assert_eq!(report.weights()[2], 0.0, "{what}");
            }
        }
    }

    #[test]
    fn a_report_certifies_a_hedge_that_s_every_asset() {
        // B moves one and a half times as far as A, the other way, and there's nothing
        // else: 0.6 of A and 0.4 of B lose nothing. The slope the tail gives the CVaR is
        // then nothing but the rounding of the returns it sums, in each asset, and is
        // measured against those, not against itself.
        let moves = [
            0.013, -0.021, 0.008, -0.004, 0.017, -0.011, 0.006, -0.019, 0.002, 0.009, -0.007, 0.015,
        ];
        let returns = DMatrix::from_fn(12, 2, |t, i| [moves[t], -1.5 * moves[t]][i]);
        let data = Returns::returns_matrix(returns).unwrap();
        for beta in [0.5, 0.8, 0.9] {
            let report = data
                .run(&MinCvar::default().confidence(beta))
                .report()
                .unwrap();
            let what = format!("{beta} {report:?}");
            assert_eq!(report.status(), crate::Status::Optimal, "{what}");
            assert!(residual(&report) <= 1e-12, "{what}");
            assert!(report.objective().unwrap().value().abs() < 1e-15, "{what}");
            let weights = report.weights();
            assert!((weights[0] - 0.6).abs() < 1e-12, "{what}");
        }
    }

    #[test]
    fn a_report_certifies_a_worst_loss_of_nothing() {
        // Whole percents. A third in B and two thirds in C lose nothing in the fifth period,
        // where neither moves, and nothing in the last, where B's 2% and C's 1% cancel to
        // what rounding leaves of them. Those are their worst, so the CVaR is that rounding,
        // and a tail on the fifth period makes nothing at all of terms that are nothing: the
        // two are measured against the terms the worst periods sum, near 1e-2.
        let data = Returns::returns_matrix(dmatrix![
            -0.01,  0.00,  0.02;
             0.01, -0.02,  0.02;
            -0.01,  0.02,  0.01;
             0.03,  0.02,  0.01;
            -0.01,  0.00,  0.00;
             0.02, -0.01,  0.01;
             0.03,  0.00,  0.01;
             0.01,  0.03,  0.02;
            -0.01,  0.00,  0.02;
            -0.01,  0.02, -0.01
        ])
        .unwrap();
        for beta in [0.9, 0.95] {
            let method = MinCvar::default().confidence(beta);
            let report = data.run(&method).report().unwrap();
            let what = format!("{beta} {report:?}");
            assert_eq!(report.status(), crate::Status::Optimal, "{what}");
            assert!(residual(&report) <= 1e-12, "{what}");
            assert!(report.objective().unwrap().value().abs() < 1e-15, "{what}");
            assert_eq!(report.weights()[0], 0.0, "{what}");
        }
    }

    #[test]
    fn cvar_rejects_weights_labeled_for_other_data() {
        let returns = dmatrix![
            -0.04, 0.01, 0.02;
            -0.02, 0.03, -0.01;
            0.01, -0.02, 0.00
        ];
        let data = |labels: [&str; 3]| {
            Returns::returns_matrix(returns.clone())
                .unwrap()
                .labeled(labels)
                .unwrap()
        };
        let allocator = data(["SPY", "TLT", "GLD"]);
        let weights = allocator.allocate(&crate::EqualWeight).unwrap();
        assert!(allocator.cvar(&weights, 0.5).is_ok());
        // Weights labeled by column are taken in column order.
        let by_column = Weights::from(vec![1.0 / 3.0; 3]);
        assert_eq!(
            allocator.cvar(&by_column, 0.5),
            allocator.cvar(&weights, 0.5)
        );
        assert_eq!(
            data(["SPY", "GLD", "TLT"]).cvar(&weights, 0.5),
            Err(CutupError::LabelMismatch {
                column: 1,
                expected: "GLD".into(),
                actual: "TLT".into()
            })
        );
    }

    #[test]
    fn cvar_averages_the_tail() {
        let allocator = Returns::returns_matrix(dmatrix![-0.04; -0.02; -0.01; 0.01]).unwrap();
        let one = Weights::from(vec![1.0]);
        // Half of four scenarios: the two worst, 4% and 2%.
        assert!((allocator.cvar(&one, 0.5).unwrap() - 0.03).abs() < 1e-15);
        // 30% of four is 1.2 scenarios: all of the 4% and a fifth of the 2%, over 1.2.
        let expected = (0.04 + 0.2 * 0.02) / 1.2;
        assert!((allocator.cvar(&one, 0.7).unwrap() - expected).abs() < 1e-15);
        // Under one scenario, the worst loss.
        assert!((allocator.cvar(&one, 0.9).unwrap() - 0.04).abs() < 1e-15);
    }

    /// Every scenario weight used to start at 0, which left the LP on a degenerate vertex
    /// that it didn't leave before the iteration cap, from about 200 assets. Unoptimized,
    /// this takes about 40 seconds, so `tests.yml` runs it with `--release`.
    #[test]
    #[ignore = "about 40 s unoptimized; tests.yml runs it with --release --ignored"]
    fn converges_on_two_hundred_assets() {
        let returns = crate::test_support::factor_returns(200, 400, 7);
        let allocator = Returns::returns_matrix(returns).unwrap();
        let weights = allocator.allocate(&MinCvar::default()).unwrap();
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(weights.iter().all(|&w| w >= 0.0));
        let cvar = allocator.cvar(&weights, 0.95).unwrap();
        let equal = allocator.allocate(&crate::EqualWeight).unwrap();
        assert!(cvar < allocator.cvar(&equal, 0.95).unwrap());
    }

    #[test]
    fn the_optimum_matches_its_own_cvar_and_beats_every_vertex() {
        let allocator = allocator();
        for beta in [0.5, 0.75, 0.9] {
            let weights = allocator
                .allocate(&MinCvar::default().confidence(beta))
                .unwrap();
            assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(weights.iter().all(|&w| w >= 0.0));
            let cvar = allocator.cvar(&weights, beta).unwrap();
            for asset in 0..3 {
                let mut alone = vec![0.0; 3];
                alone[asset] = 1.0;
                let single = allocator.cvar(&alone.into(), beta).unwrap();
                assert!(cvar <= single + 1e-15, "{beta}: {cvar} > {single}");
            }
        }
    }

    #[test]
    fn bounds_and_targets_hold() {
        let allocator = allocator();
        let mu = allocator.returns.row_mean();
        let target = (mu[0] + mu[1] + mu[2]) / 3.0 + 1e-4;
        let weights = allocator
            .allocate(
                &MinCvar::default()
                    .bounds(WeightBounds::uniform(0.1, 0.5))
                    .target_return(target),
            )
            .unwrap();
        assert!(weights.iter().all(|&w| (0.1..=0.5).contains(&w)));
        let achieved: f64 = weights.iter().zip(mu.iter()).map(|(w, m)| w * m).sum();
        assert!((achieved - target).abs() < 1e-15, "{achieved} vs {target}");
    }

    #[test]
    fn groups_hold_a_hedge_at_their_limits() {
        // A and B hedge each other, and C loses 1% in both scenarios, so at 50% the tail is
        // the worse scenario, and CVaR is 0.02|A − B| + 0.01C: least at A = B, as much of
        // them as the groups allow.
        let allocator = Returns::returns_matrix(dmatrix![
            -0.02,  0.02, -0.01;
             0.02, -0.02, -0.01
        ])
        .unwrap();
        let method = MinCvar::default().confidence(0.5);
        for (bounds, expected, cvar) in [
            (WeightBounds::default(), [0.5, 0.5, 0.0], 0.0),
            (
                WeightBounds::default().group(["0"], 0.0, 0.2),
                [0.2, 0.2, 0.6],
                0.006,
            ),
            (
                WeightBounds::default().group([2], 0.5, 1.0),
                [0.25, 0.25, 0.5],
                0.005,
            ),
        ] {
            let weights = allocator.allocate(&method.clone().bounds(bounds)).unwrap();
            for (w, e) in weights.iter().zip(expected) {
                assert!((w - e).abs() < 1e-15, "{weights:?}");
            }
            let achieved = allocator.cvar(&weights, 0.5).unwrap();
            assert!((achieved - cvar).abs() < 1e-15, "{achieved}");
        }
    }

    #[test]
    fn groups_that_cant_all_be_met_are_found_first() {
        let grouped = WeightBounds::default()
            .group([0], 0.6, 1.0)
            .group([1], 0.6, 1.0);
        assert_eq!(
            allocator().allocate(&MinCvar::default().bounds(grouped)),
            Err(CutupError::InfeasibleGroups { group: None })
        );
    }

    #[test]
    fn a_target_that_isnt_finite_is_found_before_the_groups() {
        let grouped = WeightBounds::default()
            .group([0], 0.6, 1.0)
            .group([1], 0.6, 1.0);
        let method = MinCvar::default().target_return(f64::INFINITY);
        assert_eq!(
            allocator().allocate(&method.bounds(grouped)),
            Err(CutupError::InvalidConfig {
                field: "target_return",
                value: f64::INFINITY,
            })
        );
    }

    #[test]
    fn groups_that_cant_all_be_met_are_found_with_a_target() {
        let grouped = WeightBounds::default()
            .group([0], 0.6, 1.0)
            .group([1], 0.6, 1.0);
        let method = MinCvar::default().target_return(0.001);
        assert_eq!(
            allocator().allocate(&method.bounds(grouped)),
            Err(CutupError::InfeasibleGroups { group: None })
        );
    }

    #[test]
    fn groups_and_targets_hold() {
        let allocator = allocator();
        let mu = allocator.returns.row_mean();
        // Without the group, A and B hold 0.634 at this target; with it, its cap.
        let target = 0.0009;
        let plain = MinCvar::default().target_return(target);
        let free = allocator.allocate(&plain).unwrap();
        assert!(free[0] + free[1] > 0.63);
        let weights = allocator
            .allocate(&plain.bounds(WeightBounds::default().group([0, 1], 0.0, 0.6)))
            .unwrap();
        assert!((weights[0] + weights[1] - 0.6).abs() < 1e-15, "{weights:?}");
        let achieved: f64 = weights.iter().zip(mu.iter()).map(|(w, m)| w * m).sum();
        assert!((achieved - target).abs() < 1e-15, "{achieved} vs {target}");
    }

    #[test]
    fn the_scale_of_the_returns_changes_nothing() {
        // From the fuzzer: at 1e96, the program's returns dwarfed its other entries, and the
        // simplex method's answer put everything on an asset its group capped at 0. Every
        // portfolio ties here, at the worst scenario's loss, so the answer only has to hold.
        let rows: [[f64; 5]; 15] = [
            [-1.0, -5.0, -170.0, -1.0, -1.0],
            [-1.0; 5],
            [-1.0; 5],
            [-1.0; 5],
            [-1.0; 5],
            [-1.0; 5],
            [-1.0; 5],
            [-1.0, -1.0, -1.0, -1.0, -250.0],
            [-1.0, -9729.0, -9767.0, -9767.0, -9767.0],
            [-9767.0; 5],
            [-1.0, -766.0, -1.0, -1.0, 5397.0],
            [5397.0; 5],
            [5397.0; 5],
            [5397.0, -1.0, -1.0, -17.0, 6143.0],
            [5911.0, 5911.0, 5911.0, -1.0, 0.0],
        ];
        for scale in [1e96, 1e-300] {
            let returns: Vec<[f64; 5]> = rows.iter().map(|row| row.map(|r| r * scale)).collect();
            let grouped = MinCvar::default().bounds(WeightBounds::default().group([0], 0.0, 0.0));
            let weights = Returns::new(&returns).unwrap().allocate(&grouped).unwrap();
            assert_eq!(weights[0], 0.0, "{scale}: {weights:?}");
        }
        // Where the answer is unique, it's the same at any scale.
        let base = allocator();
        let method = MinCvar::default().confidence(0.75);
        let expected = base.allocate(&method).unwrap();
        for scale in [1e100, 1e-100] {
            let scaled = Returns::returns_matrix(&base.returns * scale).unwrap();
            let weights = scaled.allocate(&method).unwrap();
            for (w, e) in weights.iter().zip(expected.iter()) {
                assert!(
                    (w - e).abs() < 1e-12,
                    "{scale}: {weights:?} vs {expected:?}"
                );
            }
        }
    }

    #[test]
    fn lower_bounds_summing_to_one_fix_the_weights() {
        // 1 − 0.9 rounds to just under 0.1, the first asset's room above its floor.
        let allocator = Returns::returns_matrix(dmatrix![
             0.010, -0.020;
            -0.004,  0.015;
             0.007,  0.003
        ])
        .unwrap();
        let weights = allocator
            .allocate(
                &MinCvar::default().bounds(WeightBounds::per_asset(vec![0.1, 0.9], vec![1.0, 1.0])),
            )
            .unwrap();
        assert!((weights[0] - 0.1).abs() < 1e-15 && (weights[1] - 0.9).abs() < 1e-15);
    }

    #[test]
    fn a_single_asset_takes_the_whole_budget() {
        let one = Returns::returns_matrix(dmatrix![0.01; -0.02; 0.005; 0.003]).unwrap();
        for allocator in [
            MinCvar::default(),
            MinCvar::default().target_return(-0.0005),
        ] {
            assert_eq!(one.allocate(&allocator).unwrap().as_slice(), &[1.0]);
        }
    }

    #[test]
    fn invalid_settings_are_rejected() {
        let allocator = allocator();
        for beta in [0.0, 1.0, f64::NAN] {
            assert!(matches!(
                allocator.allocate(&MinCvar::default().confidence(beta)),
                Err(CutupError::InvalidConfig {
                    field: "confidence",
                    ..
                })
            ));
        }
        assert!(matches!(
            allocator.allocate(&MinCvar::default().target_return(1.0)),
            Err(CutupError::TargetReturnOutOfRange { .. })
        ));
        for target in [f64::INFINITY, f64::NAN] {
            assert!(matches!(
                allocator.allocate(&MinCvar::default().target_return(target)),
                Err(CutupError::InvalidConfig {
                    field: "target_return",
                    ..
                })
            ));
        }
        assert_eq!(
            allocator.allocate(&MinCvar::default().bounds(WeightBounds::uniform(0.0, 0.2))),
            Err(CutupError::InfeasibleBounds {
                lower_sum: 0.0,
                upper_sum: 0.6000000000000001
            })
        );
        assert_eq!(
            allocator.cvar(&vec![1.0].into(), 0.5),
            Err(CutupError::DimensionMismatch {
                field: "weights",
                expected: 3,
                actual: 1
            })
        );
    }

    #[test]
    fn degenerate_scenarios_converge() {
        // A property test's shrunk input: most returns exactly zero, so the program is highly
        // degenerate. A reduced cost of pure rounding once entered here, moved nothing, and
        // left the basis singular.
        #[rustfmt::skip]
        let data = vec![
            0.049046206985969405, 0.0, 0.0, 0.018918236666771126, 0.0, 0.0, 0.0,
            0.02331762851401267, 0.0, -0.026903675628981525, 0.04253505321714205, 0.0,
            0.0361087756727277, 0.0, 0.034043311064955735, 0.0, 0.022568977423950948, 0.0,
            0.013270785074508322, 0.0, 0.0, -0.022042427374501777, 0.036451221073154974,
            0.0473428014604323, 0.0, -0.007958233019630202, -0.008144504154924737,
            -0.024854928967824912, 0.0, -0.035089569764353054, 0.049698982240741575, 0.0,
            0.02755697787157803, 0.0, 0.02358022931946681, -0.004670622996365131, 0.0, 0.0,
            0.0, 0.02242619203429917, 0.0, 0.0, 0.0, 0.039747808049717774,
            -0.01926202201906651, 0.001966764898914833, 0.0, 0.0, -0.025971216114690443, 0.0,
            0.0, -0.02382851848035964, 0.0013794705644694543, -0.004727636380476252,
        ];
        let allocator = Returns::returns_matrix(DMatrix::from_vec(9, 6, data)).unwrap();
        let beta = 0.8549681742164362;
        let weights = allocator
            .allocate(&MinCvar::default().confidence(beta))
            .unwrap();
        let cvar = allocator.cvar(&weights, beta).unwrap();
        let even = allocator.cvar(&vec![1.0 / 6.0; 6].into(), beta).unwrap();
        assert!(cvar <= even + 1e-15, "{cvar} > {even}");
    }

    #[test]
    fn cvar_of_weights_that_arent_finite_is_an_error() {
        // As for every other statistic of a portfolio. A NaN weight made its CVaR NaN, and an
        // infinite one an infinite loss, where `stats`, `mad` and `cdar` named the weight.
        let data = allocator();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let weights = vec![0.5, bad, 0.5].into();
            assert_eq!(
                data.cvar(&weights, 0.5),
                Err(CutupError::NonFiniteWeight {
                    column: 1,
                    asset: "1".into()
                })
            );
            assert_eq!(data.mad(&weights), data.cvar(&weights, 0.5));
        }
    }

    #[test]
    fn cvar_of_weights_whose_products_overflow_is_their_stats() {
        // Each weight times a return of 10 is past f64::MAX, though the two nearly cancel:
        // the losses were infinity less infinity, and the CVaR NaN.
        let data = Returns::new(&[[10.0, 9.5], [-4.0, -3.0], [7.0, 7.5], [2.0, 1.0]]).unwrap();
        let weights = vec![1e308, -1e308].into();
        assert_eq!(data.cvar(&weights, 0.5), Ok(7.5e307));
        assert_eq!(
            data.cvar(&weights, 0.5),
            data.stats(&weights).unwrap().cvar(0.5)
        );
        // The confidence is still the first thing checked.
        let invalid = vec![f64::NAN, 1.0].into();
        assert!(matches!(
            data.cvar(&invalid, 1.5),
            Err(CutupError::InvalidConfig {
                field: "confidence",
                ..
            })
        ));
    }
}
