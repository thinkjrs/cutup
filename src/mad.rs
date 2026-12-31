//! The portfolio with the lowest mean absolute deviation, or the lowest mean shortfall below a
//! threshold.

use crate::dual::{Portfolios, unit_scale};
use crate::measures::deviation::most;
use crate::measures::{self, Scenarios};
use crate::report::{Objective, Reporting};
use crate::solver::Steps;
use crate::{Allocation, Context, CutupError, Returns, Solution, WeightBounds, Weights};
use nalgebra::DVector;

#[cfg(feature = "serde")]
mod serde_impl;

/// The long-only portfolio with the lowest mean absolute deviation (MAD) of its return in each
/// period around their mean, `(1/T) Σₜ |rₜ − r̄|` (Konno and Yamazaki, 1991). With
/// [`downside`](Self::downside), the lowest mean shortfall below a threshold instead,
/// `(1/T) Σₜ max(τ − rₜ, 0)`, the first lower partial moment.
///
/// It's mean-variance without the squares: [`Returns::mad`] in place of the variance, so a
/// few large deviations count for less, and it looks only at the returns themselves, not a
/// covariance. Like [`MinCvar`](crate::MinCvar), it's a linear program, solved exactly.
///
/// ```
/// use cutup::{MinMad, Returns, WeightBounds};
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
/// let weights = data.allocate(&MinMad::default().bounds(WeightBounds::uniform(0.0, 0.6)))?;
/// let mad = data.mad(&weights)?;
/// // No asset alone does better.
/// for asset in 0..3 {
///     let mut alone = vec![0.0; 3];
///     alone[asset] = 1.0;
///     assert!(mad <= data.mad(&alone.into())? + 1e-12);
/// }
///
/// // The least shortfall below a loss of 0.1% a period.
/// let weights = data.allocate(&MinMad::default().downside(-0.001))?;
/// assert!(data.downside_mad(&weights, -0.001)? <= data.downside_mad(&vec![1.0 / 3.0; 3].into(), -0.001)?);
/// # Ok::<(), cutup::CutupError>(())
/// ```
///
/// # Errors
///
/// * [`CutupError::InvalidConfig`] if the threshold or the target return isn't finite.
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
/// A [run](Returns::run)'s report certifies the weights: its objective is their MAD, or with
/// a threshold their mean shortfall below it, and the budget, a target return, and each
/// group and bound that binds has its [price](crate::Binding::shadow_price) in that per
/// unit. The threshold is fixed, so the budget's price is what a unit more to invest changes
/// with the threshold where it is.
///
/// ```
/// use cutup::{Constraint, MinMad, Returns, Status, WeightBounds};
///
/// // A returns nothing and then 2%, and B loses 5% either way.
/// let data = Returns::new(&[[0.00, -0.05], [0.02, -0.05]])?;
/// let method = MinMad::default().downside(0.01).bounds(WeightBounds::uniform(0.0, 0.8));
/// let report = data.run(&method).report()?;
/// assert_eq!(report.status(), Status::Optimal);
/// // With 0.8 in A, the two periods are 2% and 0.4% short of 1%.
/// assert!((report.objective().unwrap().value() - 0.012).abs() < 1e-15);
/// // A unit more to invest goes to B, and leaves each period 5% further short.
/// assert!((report.shadow_price(&Constraint::Budget).unwrap() - 0.05).abs() < 1e-15);
/// # Ok::<(), cutup::CutupError>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(as = "serde_impl::Wire"))]
#[non_exhaustive]
#[must_use]
pub struct MinMad {
    bounds: WeightBounds,
    target_return: Option<f64>,
    downside: Option<f64>,
}

impl MinMad {
    /// Keeps each weight within `bounds`. Defaults to long-only with no caps.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MinMad, Returns, WeightBounds};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    /// ])?;
    /// let free = data.allocate(&MinMad::default())?;
    /// let weights = data.allocate(&MinMad::default().bounds(WeightBounds::uniform(0.0, 0.4)))?;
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
    /// use cutup::{CutupError, MinMad, Returns};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    /// ])?;
    /// let weights = data.allocate(&MinMad::default().target_return(0.002))?;
    /// assert!((data.stats(&weights)?.expected_return() - 0.002).abs() < 1e-12);
    ///
    /// // No long-only portfolio earns more than its best asset.
    /// let err = data.allocate(&MinMad::default().target_return(0.01));
    /// assert!(matches!(err, Err(CutupError::TargetReturnOutOfRange { .. })));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn target_return(mut self, target: f64) -> Self {
        self.target_return = Some(target);
        self
    }

    /// Minimizes the mean shortfall below `threshold`, a minimum acceptable return per period,
    /// rather than the deviation either side of the mean: only returns below the threshold
    /// count, by how far below it they are. See [`Returns::downside_mad`].
    ///
    /// The threshold is fixed. Below the portfolio's own mean, the shortfalls add up to the
    /// excesses above it, so they'd be half the MAD and the weights the same as without this.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{CutupError, MinMad, Returns, Weights};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    /// ])?;
    /// let weights = data.allocate(&MinMad::default().downside(0.0))?;
    /// // It minimizes the shortfall below 0: no more than equal weights'.
    /// let equal = Weights::from(vec![1.0 / 3.0; 3]);
    /// assert!(data.downside_mad(&weights, 0.0)? <= data.downside_mad(&equal, 0.0)?);
    ///
    /// let err = data.allocate(&MinMad::default().downside(f64::NAN));
    /// assert!(matches!(err, Err(CutupError::InvalidConfig { field: "threshold", .. })));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn downside(mut self, threshold: f64) -> Self {
        self.downside = Some(threshold);
        self
    }
}

impl Allocation for MinMad {
    /// Solves the linear program's dual, which has a row per asset rather than per period, as
    /// for [`MinCvar`](crate::MinCvar).
    ///
    /// The MAD is the most `Σₜ zₜ(rₜ − r̄)ᵀw` can be over `|zₜ| ≤ 1/T`. Since the weights sum
    /// to 1, the shortfall below `τ` in period `t` is `(τ1 − rₜ)ᵀw` where it's positive, so the
    /// mean shortfall is the most `Σₜ zₜ(τ1 − rₜ)ᵀw` can be over `0 ≤ zₜ ≤ 1/T`. Either way,
    /// minimizing it is a min-max, and the dual of the minimum over the portfolio turns it into
    /// a maximization with one row per asset, whose multipliers are the weights.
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
        // The worst case at the weights is the periods' deviations summed, or their
        // shortfalls: as many times the MAD, or the mean shortfall, as there are periods, on
        // the scaled returns. So what's reported is that much less of the program's
        // objective, and each price that much of its multiplier.
        let held = DVector::from_column_slice(&solved.weights);
        let value = most(form.scenarios.tr_mul(&held).as_slice(), form.weighting);
        // Each deviation sums an asset's times its weight, and a hedge's cancel, so the
        // worst case is measured against the same sum of those terms' sizes.
        let sizes = form.scenarios.abs().tr_mul(&held.abs());
        let size = most(sizes.as_slice(), form.weighting);
        let scale = 1.0 / (unit * data.returns.nrows() as f64);
        let certified = portfolios.certify(&form, &solved, (value, size), (unit, scale), named);
        let weights = data.weights(solved.weights);
        let objective = match self.downside {
            None => data.mad(&weights)?,
            Some(threshold) => data.downside_mad(&weights, threshold)?,
        };
        Ok(reporting.optimum(weights, Objective::Mad(objective), certified))
    }
}

impl MinMad {
    /// The portfolios to choose from, the min-max form of the MAD or the shortfall on the
    /// returns scaled, and the power of two they're scaled by. The programs that check the
    /// portfolios count their pivots in `steps`.
    fn program(
        &self,
        data: &Returns,
        steps: &mut Steps,
    ) -> Result<(Portfolios, Scenarios, f64), CutupError> {
        if let Some(threshold) = self.downside.filter(|t| !t.is_finite()) {
            return Err(CutupError::InvalidConfig {
                field: "threshold",
                value: threshold,
            });
        }
        let portfolios = Portfolios::new(data, &self.bounds, self.target_return, steps)?;
        let returns = &data.returns;
        // The program is solved on returns, and a threshold, scaled to at most 1 in size, as
        // for `MinCvar`: neither the MAD's minimizer nor the shortfall's changes with it.
        let largest = returns.amax().max(self.downside.map_or(0.0, f64::abs));
        let unit = unit_scale(largest);
        let returns = returns * unit;
        let form = measures::deviation::scenarios(&returns, self.downside.map(|t| t * unit));
        Ok((portfolios, form, unit))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp;
    use crate::test_support::{factor_returns, warns_only_of_another};
    use crate::{EqualWeight, MinVariance};
    use nalgebra::{DMatrix, DVector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    /// The least MAD, or the least mean shortfall below `threshold`, of a long-only portfolio
    /// with weights in `[lower, upper]`, solved as the primal program directly: minimize
    /// `(1/T) Σeₜ` subject to `eₜ ≥ dₜᵀw`, and for the MAD `eₜ ≥ −dₜᵀw`, with `eₜ ≥ 0`. A
    /// formulation of its own, with a row per period, to check the dual against.
    fn primal(data: &Returns, threshold: Option<f64>, (lower, upper): (f64, f64)) -> f64 {
        let returns = &data.returns;
        let (t, n) = returns.shape();
        let mean = returns.row_mean();
        let d = |k: usize, i: usize| match threshold {
            None => returns[(k, i)] - mean[i],
            Some(tau) => tau - returns[(k, i)],
        };
        let sides: &[f64] = if threshold.is_some() {
            &[1.0]
        } else {
            &[1.0, -1.0]
        };
        // Columns: w (n), e (t), a slack for each row. Rows: each side of each period, the budget.
        let rows = sides.len() * t + 1;
        let cols = n + t + sides.len() * t;
        let mut a = DMatrix::zeros(rows, cols);
        let mut row = 0;
        for &side in sides {
            for k in 0..t {
                // eₖ − side·dₖᵀw − s = 0.
                for i in 0..n {
                    a[(row, i)] = -side * d(k, i);
                }
                a[(row, n + k)] = 1.0;
                a[(row, n + t + row)] = -1.0;
                row += 1;
            }
        }
        for i in 0..n {
            a[(row, i)] = 1.0;
        }
        let mut b = DVector::zeros(rows);
        b[row] = 1.0;
        let c = DVector::from_fn(cols, |j, _| {
            if (n..n + t).contains(&j) {
                1.0 / t as f64
            } else {
                0.0
            }
        });
        let lower = DVector::from_fn(cols, |j, _| if j < n { lower } else { 0.0 });
        let upper = DVector::from_fn(cols, |j, _| if j < n { upper } else { f64::INFINITY });
        let lp::Outcome::Optimal(solution) = lp::solve(&c, &a, &b, &lower, &upper).unwrap() else {
            panic!("the primal has an optimum");
        };
        solution.objective
    }

    fn data() -> Returns {
        Returns::returns_matrix(factor_returns(6, 40, 5)).unwrap()
    }

    #[test]
    fn the_optimum_is_the_primal_programs() {
        let data = data();
        for (lower, upper) in [(0.0, 1.0), (0.0, 0.3), (0.05, 0.4)] {
            let bounds = WeightBounds::uniform(lower, upper);
            let weights = data
                .allocate(&MinMad::default().bounds(bounds.clone()))
                .unwrap();
            assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(weights.iter().all(|&w| (lower..=upper).contains(&w)));
            let mad = data.mad(&weights).unwrap();
            let best = primal(&data, None, (lower, upper));
            assert!((mad - best).abs() <= 1e-13, "{upper}: {mad} vs {best}");

            for threshold in [0.0, -0.004, 0.003] {
                let method = MinMad::default().bounds(bounds.clone()).downside(threshold);
                let weights = data.allocate(&method).unwrap();
                let shortfall = data.downside_mad(&weights, threshold).unwrap();
                let best = primal(&data, Some(threshold), (lower, upper));
                assert!(
                    (shortfall - best).abs() <= 1e-13,
                    "{upper}, {threshold}: {shortfall} vs {best}"
                );
            }
        }
    }

    #[test]
    fn the_optimum_beats_other_methods() {
        let data = data();
        let weights = data.allocate(&MinMad::default()).unwrap();
        let mad = data.mad(&weights).unwrap();
        for other in [
            data.allocate(&EqualWeight).unwrap(),
            data.allocate(&MinVariance::default()).unwrap(),
        ] {
            assert!(mad <= data.mad(&other).unwrap() + 1e-15);
        }
        // Minimizing the MAD isn't minimizing the variance.
        let variance = data.allocate(&MinVariance::default()).unwrap();
        assert!(mad < data.mad(&variance).unwrap());
    }

    #[test]
    fn a_threshold_no_period_falls_short_of_costs_nothing() {
        let data = data();
        let floor = data.returns.min();
        let weights = data
            .allocate(&MinMad::default().downside(floor - 0.01))
            .unwrap();
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(data.downside_mad(&weights, floor - 0.01), Ok(0.0));
    }

    #[test]
    fn bounds_groups_and_targets_hold() {
        let data = data();
        let mu = data.returns.row_mean();
        let target = mu.mean() + 2e-5;
        let method = MinMad::default()
            .bounds(WeightBounds::uniform(0.0, 0.5).group([0, 1, 2], 0.2, 0.4))
            .target_return(target);
        for method in [method.clone(), method.downside(0.0)] {
            let weights = data.allocate(&method).unwrap();
            assert!(weights.iter().all(|&w| (0.0..=0.5).contains(&w)));
            let group: f64 = weights.iter().take(3).sum();
            assert!((0.2 - 1e-12..=0.4 + 1e-12).contains(&group), "{group}");
            let achieved: f64 = weights.iter().zip(mu.iter()).map(|(w, m)| w * m).sum();
            assert!((achieved - target).abs() < 1e-15, "{achieved} vs {target}");
        }
    }

    #[test]
    fn the_scale_of_the_returns_changes_nothing() {
        let base = data();
        for method in [MinMad::default(), MinMad::default().downside(0.0)] {
            let expected = base.allocate(&method).unwrap();
            // Powers of two scale the program exactly.
            for scale in [2f64.powi(300), 2f64.powi(-300)] {
                let scaled = Returns::returns_matrix(&base.returns * scale).unwrap();
                assert_eq!(scaled.allocate(&method).unwrap(), expected);
            }
        }
        // A threshold scales with the returns too.
        let method = MinMad::default().downside(-0.004);
        let expected = base.allocate(&method).unwrap();
        let scale = 2f64.powi(200);
        let scaled = Returns::returns_matrix(&base.returns * scale).unwrap();
        let weights = scaled
            .allocate(&MinMad::default().downside(-0.004 * scale))
            .unwrap();
        assert_eq!(weights, expected);
    }

    #[test]
    fn a_threshold_past_every_return_takes_the_highest_mean() {
        // Every period falls short, by the threshold less the portfolio's return, so the least
        // mean shortfall is at the highest mean return: here all on the best asset.
        let data = data();
        let weights = data.allocate(&MinMad::default().downside(0.5)).unwrap();
        let mu = data.returns.row_mean();
        let best = mu.iter().copied().fold(f64::MIN, f64::max);
        let achieved: f64 = weights.iter().zip(mu.iter()).map(|(w, m)| w * m).sum();
        assert!((achieved - best).abs() <= 1e-15, "{weights:?}");
        // Far past the returns, each shortfall rounds to the threshold itself, so every
        // portfolio ties, but the answer is still one.
        let weights = data.allocate(&MinMad::default().downside(1e200)).unwrap();
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(weights.iter().all(|&w| w >= 0.0));
    }

    #[test]
    fn invalid_settings_are_rejected() {
        let data = data();
        for threshold in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                data.allocate(&MinMad::default().downside(threshold)),
                Err(CutupError::InvalidConfig {
                    field: "threshold",
                    ..
                })
            ));
        }
        assert!(matches!(
            data.allocate(&MinMad::default().target_return(f64::NAN)),
            Err(CutupError::InvalidConfig {
                field: "target_return",
                ..
            })
        ));
        assert!(matches!(
            data.allocate(&MinMad::default().target_return(1.0)),
            Err(CutupError::TargetReturnOutOfRange { .. })
        ));
        assert!(matches!(
            data.allocate(&MinMad::default().bounds(WeightBounds::uniform(0.0, 0.1))),
            Err(CutupError::InfeasibleBounds { .. })
        ));
        assert!(matches!(
            data.allocate(
                &MinMad::default().bounds(
                    WeightBounds::default()
                        .group([0, 1], 0.7, 1.0)
                        .group([1, 2], 0.0, 0.0)
                        .group([0], 0.0, 0.2)
                )
            ),
            Err(CutupError::InfeasibleGroups { .. })
        ));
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
            for threshold in [None, Some(0.0), Some(mean), Some(-0.01)] {
                let plain = match threshold {
                    None => MinMad::default(),
                    Some(threshold) => MinMad::default().downside(threshold),
                };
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
                    let measured = match threshold {
                        None => data.mad(&weights).unwrap(),
                        Some(threshold) => data.downside_mad(&weights, threshold).unwrap(),
                    };
                    assert_eq!(report.objective(), Some(Objective::Mad(measured)), "{what}");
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
        assert!(reports > 80, "{reports}");
        // Some of the datasets have assets that move together, or a measure of nothing.
        assert!(several > 0, "{several}");
    }

    #[test]
    fn a_report_s_prices_are_the_mad_s_worth_of_each_limit() {
        // The MAD doubles with the portfolio, so the least of it is what its limits are
        // worth at their prices: the budget's and the target's, each floor's, and less each
        // cap's. On returns that the program scales by 8, with every kind of limit binding.
        let data = Returns::returns_matrix(factor_returns(6, 40, 3)).unwrap();
        assert_eq!(unit_scale(data.returns.amax()), 8.0);
        let target = data.returns.row_mean().sum() / 6.0;
        let bounds = WeightBounds::uniform(0.1, 0.25)
            .group([0, 1], 0.0, 0.3)
            .group([2, 3], 0.4, 1.0);
        let method = MinMad::default().bounds(bounds).target_return(target);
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
            assert!(price.abs() > 1e-5, "{binding:?}");
            kinds[kind] = true;
            worth += price * limit;
        }
        assert_eq!(kinds, [true; 6], "{report:?}");
        let mad = report.objective().unwrap().value();
        assert!(mad > 1e-3, "{mad}");
        assert!((worth - mad).abs() < 1e-12 * mad, "{worth} {mad}");
    }

    #[test]
    fn a_report_prices_a_unit_of_budget_at_a_fixed_threshold() {
        // A returns nothing and then 2%, and B loses 5% either way. With A capped at 0.8,
        // both periods fall short of 1%: by 1% + 5%B, and by 1% − 2%A + 5%B, so the mean
        // shortfall is 1% + 5%B − 1%A, which is 1.2%. A unit more to invest goes to B and
        // adds 5%, and a unit more of A in B's place takes 6% off. The threshold stays
        // where it is: a unit of budget doesn't raise it by 1%.
        let data = Returns::returns_matrix(nalgebra::dmatrix![
            0.00, -0.05;
            0.02, -0.05
        ])
        .unwrap();
        let method = MinMad::default()
            .downside(0.01)
            .bounds(WeightBounds::uniform(0.0, 0.8));
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.status(), crate::Status::Optimal, "{report:?}");
        assert!((report.weights()[0] - 0.8).abs() < 1e-15, "{report:?}");
        let shortfall = report.objective().unwrap().value();
        assert!((shortfall - 0.012).abs() < 1e-15, "{shortfall}");
        let prices: Vec<_> = report
            .binding()
            .iter()
            .map(|binding| (binding.constraint().clone(), binding.shadow_price()))
            .collect();
        assert_eq!(prices.len(), 2, "{prices:?}");
        assert_eq!(prices[0].0, crate::Constraint::Budget);
        assert!((prices[0].1 - 0.05).abs() < 1e-15, "{prices:?}");
        let cap = crate::Constraint::Bound {
            asset: "0".into(),
            side: crate::Side::Upper,
        };
        assert_eq!(prices[1].0, cap);
        assert!((prices[1].1 - 0.06).abs() < 1e-15, "{prices:?}");
    }

    #[test]
    fn a_report_s_prices_are_what_a_little_more_of_a_limit_changes() {
        // Between two portfolios' worth of constraints the least MAD, or shortfall, is
        // linear in a limit, and its slope is the price: a target's what a unit more of it
        // adds, and a cap's what a unit more of it takes off. A budget of `b` is the same
        // problem in portfolios of 1, each `b` times as large: the threshold, the target
        // and the cap are then one `b`th of themselves, and the least is `b` times as much.
        let data = data();
        let mean = data.returns.row_mean().sum() / 6.0;
        for threshold in [None, Some(0.004), Some(-0.002)] {
            let least = |target: f64, cap: f64, budget: f64| {
                let bounds = WeightBounds::default().group([0, 1], 0.0, cap / budget);
                let method = MinMad::default()
                    .bounds(bounds)
                    .target_return(target / budget);
                let method = match threshold {
                    None => method,
                    Some(threshold) => method.downside(threshold / budget),
                };
                data.run(&method).report().unwrap()
            };
            let value = |target: f64, cap: f64, budget: f64| {
                budget * least(target, cap, budget).objective().unwrap().value()
            };
            let (target, cap, step) = (mean + 2e-4, 0.15, 1e-6);
            let report = least(target, cap, 1.0);
            let what = format!("{threshold:?} {report:?}");
            assert_eq!(report.status(), crate::Status::Optimal, "{what}");
            let close = |priced: f64, slope: f64| {
                assert!(slope.abs() > 1e-4, "{slope} {what}");
                assert!(
                    (priced - slope).abs() < 1e-6 * slope.abs(),
                    "{priced} {slope} {what}"
                );
            };
            let priced = report
                .shadow_price(&crate::Constraint::TargetReturn)
                .unwrap();
            let above = value(target + step, cap, 1.0);
            close(
                priced,
                (above - value(target - step, cap, 1.0)) / (2.0 * step),
            );
            let name = crate::Constraint::Group {
                name: "0 + 1".into(),
                side: crate::Side::Upper,
            };
            let priced = report.shadow_price(&name).unwrap();
            let above = value(target, cap + step, 1.0);
            close(
                priced,
                (value(target, cap - step, 1.0) - above) / (2.0 * step),
            );
            let priced = report.shadow_price(&crate::Constraint::Budget).unwrap();
            let above = value(target, cap, 1.0 + step);
            close(
                priced,
                (above - value(target, cap, 1.0 - step)) / (2.0 * step),
            );
        }
    }

    #[test]
    fn a_report_certifies_a_hedge_whose_mad_is_only_its_rounding() {
        // B moves `ratio` times as far as A, the other way, so the two in that ratio return
        // nothing in any period but what rounding leaves them: a MAD near 1e-18, of returns
        // near 1e-2, measured against the terms it sums and not against the nothing they
        // come to. C moves on its own, and is left out.
        let moves = [
            0.013, -0.021, 0.008, -0.004, 0.017, -0.011, 0.006, -0.019, 0.002, 0.009, -0.007, 0.015,
        ];
        for ratio in [1.5, 0.7, 2.5] {
            let returns = DMatrix::from_fn(12, 3, |t, i| match i {
                0 => moves[t],
                1 => -ratio * moves[t],
                _ => moves[(t + 5) % 12] - 0.001,
            });
            let data = Returns::returns_matrix(returns).unwrap();
            for method in [MinMad::default(), MinMad::default().downside(0.0)] {
                let report = data.run(&method).report().unwrap();
                let what = format!("{ratio} {method:?} {report:?}");
                assert_eq!(report.status(), crate::Status::Optimal, "{what}");
                assert!(residual(&report) <= 1e-12, "{what}");
                assert!(report.objective().unwrap().value().abs() < 1e-15, "{what}");
                assert_eq!(report.weights()[2], 0.0, "{what}");
            }
        }
    }

    #[test]
    fn a_report_certifies_a_threshold_no_period_falls_short_of() {
        // No period is short of a threshold below every return, so the shortfall is 0 at
        // any portfolio, and no weighting makes anything of it.
        let data = data();
        let floor = data.returns.min();
        let method = MinMad::default().downside(floor - 0.01);
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.status(), crate::Status::Optimal, "{report:?}");
        assert!(residual(&report) <= 1e-12, "{report:?}");
        assert_eq!(report.objective(), Some(Objective::Mad(0.0)));
    }

    /// As for `MinCvar`, the dual's rows start with residuals, so it doesn't stall on a
    /// degenerate vertex. Unoptimized, this takes about 35 seconds, so `tests.yml` runs it with
    /// `--release`, where it takes about 0.2.
    #[test]
    #[ignore = "about 35 s unoptimized; tests.yml runs it with --release --ignored"]
    fn converges_on_two_hundred_assets() {
        let data = Returns::returns_matrix(factor_returns(200, 400, 7)).unwrap();
        for method in [MinMad::default(), MinMad::default().downside(0.0)] {
            let weights = data.allocate(&method).unwrap();
            assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            let equal = data.allocate(&EqualWeight).unwrap();
            assert!(data.mad(&weights).unwrap() < data.mad(&equal).unwrap());
        }
    }
}
