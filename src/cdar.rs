//! The portfolio with the lowest conditional drawdown at risk.

use crate::certificate::{Called, Certified, Named};
use crate::dual::{Portfolios, unit_scale};
use crate::measures::drawdowns::Drawdowns;
use crate::measures::tail::tail_weight;
use crate::problem::Cuts;
use crate::report::{Objective, Reporting};
use crate::solver::{Steps, cuts};
use crate::{Allocation, Context, CutupError, Returns, Solution, WeightBounds, Weights};

#[cfg(feature = "serde")]
mod serde_impl;

/// The long-only portfolio with the lowest conditional drawdown at risk (CDaR): the average of
/// the worst `1 − β` of its drawdowns, for a confidence `β`, 0.95 by default (Chekhlov, Uryasev
/// and Zabarankin, 2005). See [`Returns::cdar`].
///
/// A drawdown is how far the running sum of the portfolio's returns, from 0 before the first
/// period, is below its highest so far, one after each period. The returns are summed, not
/// compounded, the form that keeps the program linear: with returns of a few percent a period,
/// the two differ only in the second order. When `(1 − β)T` isn't a whole number of the `T`
/// periods, the last drawdown in the tail counts in part; when it's under one, CDaR is the
/// maximum drawdown, so a `β` near 1 minimizes that.
///
/// It depends on the order of the rows of [`Returns`], which must be in time order: losses in
/// a row are a deeper drawdown than the same losses spread out. No other method's answer
/// changes when the periods are reordered, unless it's given an
/// [exponentially weighted covariance](crate::CovarianceConfig::exponentially_weighted), which
/// weights recent periods more. It looks at the path of the returns rather than their spread,
/// so it suits a budget that must not fall far behind its best, such as ad spend whose results
/// come in streaks.
///
/// ```
/// use cutup::{MinCdar, Returns, WeightBounds};
///
/// let returns = [
///      [ 0.010, -0.020,  0.005],
///      [-0.004,  0.015,  0.002],
///      [ 0.007,  0.003, -0.006],
///      [ 0.002, -0.001,  0.004],
///      [-0.003,  0.006,  0.001],
///      [-0.006, -0.002,  0.003],
/// ];
/// let data = Returns::new(&returns)?;
///
/// let method = MinCdar::default().confidence(0.5).bounds(WeightBounds::uniform(0.0, 0.6));
/// let weights = data.allocate(&method)?;
/// let cdar = data.cdar(&weights, 0.5)?;
///
/// // No asset alone does better.
/// for asset in 0..3 {
///     let mut alone = vec![0.0; 3];
///     alone[asset] = 1.0;
///     assert!(cdar <= data.cdar(&alone.into(), 0.5)? + 1e-12);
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
/// * [`CutupError::NotConverged`] if a linear program stops early, or the cuts don't meet the
///   optimum within 1,000 rounds, which only extreme inputs should cause.
///
/// # Report
///
/// A [run](Returns::run)'s report certifies the weights: its objective is their CDaR, and
/// the budget, a target return, and each group and bound that binds has its
/// [price](crate::Binding::shadow_price) in CDaR per unit. The certificate is the last
/// round's: its program's multipliers weigh its cuts into a slope of the CDaR at the weights,
/// and price the constraints. The iterations are the simplex method's pivots: in the programs
/// that check the bounds, the groups and a target return, and in every round.
///
/// ```
/// use cutup::{Constraint, MinCdar, Returns, Status};
///
/// let data = Returns::new(&[
///      [ 0.010, -0.020,  0.005],
///      [-0.004,  0.015,  0.002],
///      [ 0.007,  0.003, -0.006],
///      [ 0.002, -0.001,  0.004],
///      [-0.003,  0.006,  0.001],
///      [-0.006, -0.002,  0.003],
/// ])?;
/// let report = data.run(&MinCdar::default().confidence(0.5)).report()?;
/// assert_eq!(report.status(), Status::Optimal);
/// let cdar = report.objective().unwrap().value();
/// assert_eq!(cdar, data.cdar(report.weights(), 0.5)?);
/// // CDaR doubles with the portfolio, so with no other limit to hold it, a unit more to
/// // invest adds the CDaR itself.
/// assert!(cdar > 1e-4);
/// let budget = report.shadow_price(&Constraint::Budget).unwrap();
/// assert!((budget - cdar).abs() < 1e-15);
/// # Ok::<(), cutup::CutupError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(as = "serde_impl::Wire"))]
#[non_exhaustive]
#[must_use]
pub struct MinCdar {
    confidence: f64,
    bounds: WeightBounds,
    target_return: Option<f64>,
}

impl Default for MinCdar {
    fn default() -> Self {
        Self {
            confidence: 0.95,
            bounds: WeightBounds::default(),
            target_return: None,
        }
    }
}

impl MinCdar {
    /// Sets the confidence `β`, in `(0, 1)`: CDaR averages the worst `1 − β` of the
    /// drawdowns. Defaults to 0.95.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{CutupError, MinCdar, Returns, Weights};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    ///      [-0.006, -0.002,  0.003],
    /// ])?;
    /// let weights = data.allocate(&MinCdar::default().confidence(0.6))?;
    /// // It minimizes CDaR at this confidence: no more than equal weights'.
    /// let equal = Weights::from(vec![1.0 / 3.0; 3]);
    /// assert!(data.cdar(&weights, 0.6)? <= data.cdar(&equal, 0.6)?);
    ///
    /// let err = data.allocate(&MinCdar::default().confidence(1.0));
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
    /// use cutup::{MinCdar, Returns, WeightBounds};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    ///      [-0.006, -0.002,  0.003],
    /// ])?;
    /// let free = data.allocate(&MinCdar::default().confidence(0.6))?;
    /// let capped = MinCdar::default().confidence(0.6).bounds(WeightBounds::uniform(0.0, 0.4));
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
    /// use cutup::{CutupError, MinCdar, Returns};
    ///
    /// let data = Returns::new(&[
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    ///      [-0.006, -0.002,  0.003],
    /// ])?;
    /// let weights = data.allocate(&MinCdar::default().target_return(0.0012))?;
    /// assert!((data.stats(&weights)?.expected_return() - 0.0012).abs() < 1e-12);
    ///
    /// // No long-only portfolio earns more than its best asset.
    /// let err = data.allocate(&MinCdar::default().target_return(0.01));
    /// assert!(matches!(err, Err(CutupError::TargetReturnOutOfRange { .. })));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn target_return(mut self, target: f64) -> Self {
        self.target_return = Some(target);
        self
    }
}

impl Allocation for MinCdar {
    /// Solves by cutting planes (Kelley, 1960), with a program that grows with the rounds
    /// rather than the periods.
    ///
    /// CDaR is convex in the weights, and at any portfolio it's `gᵀw` for a cut `g`: the
    /// running sums' gap from each worst drawdown's peak, weighted by the tail. Every cut is
    /// below CDaR everywhere, so the most of the cuts so far is a lower bound on it. Each round
    /// minimizes that bound over the portfolios, a linear program with a row per cut, and adds
    /// a cut: at a point halfway from the best portfolio so far to the minimizer if that cut
    /// rules the minimizer out, otherwise at the minimizer, which always does. It stops when
    /// the best portfolio's CDaR meets the bound, to rounding, which makes it the optimum.
    /// Each round's program is the last's with a row more, so it starts from the basis the last
    /// ended at, and a few dual simplex pivots bring in the new cut.
    ///
    /// The full program, with rows for every period's peak and drawdown, takes about 90
    /// seconds at 1,000 periods. This way it's milliseconds there for tens of assets, and about
    /// 0.16 seconds for 500.
    fn allocate(&self, data: &Returns) -> Result<Weights, CutupError> {
        let (weights, _, ()) = self.solved(data, &mut Steps::default(), |_| Ok(()))?;
        Ok(data.weights(weights))
    }

    fn solve(&self, data: &Returns, context: &mut Context<'_>) -> Result<Solution, CutupError> {
        // A run has no options for a method to read yet.
        let _ = context;
        let mut reporting = Reporting::new(data);
        let certify = |ended: Ended<'_>| {
            // After the solve, which finds whatever is wrong with the bounds first. The
            // names are found here, while the solve still counts its steps in the report.
            let called = Called::new(data.labels(), Some(&self.bounds))?;
            Ok(ended.certify(called.named()))
        };
        let (weights, _, certified) = self.solved(data, reporting.steps(), certify)?;
        let weights = data.weights(weights);
        let objective = Objective::Cdar(data.cdar(&weights, self.confidence)?);
        Ok(reporting.optimum(weights, objective, certified))
    }
}

impl MinCdar {
    /// The weights, how many rounds of cuts they took, and what `then` makes of where the
    /// cuts [ended](Ended): see [`MinCdar::allocate`]. Every program's pivots count in
    /// `steps`.
    fn solved<T>(
        &self,
        data: &Returns,
        steps: &mut Steps,
        then: impl FnOnce(Ended<'_>) -> Result<T, CutupError>,
    ) -> Result<(Vec<f64>, usize, T), CutupError> {
        let returns = &data.returns;
        let (t, n) = returns.shape();
        let cap = tail_weight(self.confidence, t)?;
        let portfolios = Portfolios::new(data, &self.bounds, self.target_return, steps)?;
        // CDaR scales with the returns, and its minimizer doesn't change, so the program is
        // solved on returns scaled to at most 1 in size, as for `MinCvar`.
        let unit = unit_scale(returns.amax());
        let scaled = returns * unit;
        let drawdowns = Drawdowns::new(&scaled, cap);
        // Everything below is in the scaled returns' units: the cuts, the CDaRs and the bound.
        // They're sums over the same scaled returns, to about 1e-15 of the largest drawdown, and
        // the scaled returns are at most 1 in size, so a sum of `t` of them rounds by up to about
        // `tε`: below that, a CDaR of 0 and a bound of −1e-17 agree.
        let problem = portfolios.problem(unit);
        let settle = |x: &[f64]| portfolios.settle(x);
        let start = vec![1.0 / n as f64; n];
        let rounding = t as f64 * f64::EPSILON;
        let solved = cuts::solve(&problem, &settle, &drawdowns, (&start, rounding), steps)?;
        let made = then(Ended {
            portfolios: &portfolios,
            drawdowns: &drawdowns,
            solved: &solved,
            unit,
        })?;
        Ok((solved.point, solved.rounds, made))
    }
}

/// Where min CDaR's cutting planes ended, on returns scaled by `unit`.
struct Ended<'a> {
    portfolios: &'a Portfolios,
    drawdowns: &'a Drawdowns<'a>,
    solved: &'a cuts::Solved,
    unit: f64,
}

impl Ended<'_> {
    /// What certifies the weights, by the last round's program.
    fn certify(&self, named: Named<'_>) -> Certified {
        // The weights' own cut measures their CDaR, on the scaled returns.
        let cdar = self.drawdowns.cut(&self.solved.point).value;
        let pieces = self.drawdowns.pieces(&self.solved.point);
        (self.portfolios).certify_cuts(self.solved, (cdar, &pieces), self.unit, named)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp;
    use crate::test_support::{factor_returns, warns_only_of_another};
    use crate::{EqualWeight, MinCvar};
    use nalgebra::{DMatrix, DVector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    /// The least CDaR within `[lower, upper]`, with `target` as the expected return if given,
    /// from the full program (Chekhlov, Uryasev and Zabarankin, 2005), solved directly: a row
    /// for each period's peak and each period's excess over the tail's threshold `α`, with `u`
    /// the peaks less the running sums, minimize `α + cap Σzₜ` subject to `uₜ − uₜ₋₁ + rₜᵀw ≥
    /// 0`, `zₜ − uₜ + α ≥ 0`, `1ᵀw = 1` and `w, u, z ≥ 0`. A formulation of its own, with no
    /// cuts, to check them against.
    fn primal(data: &Returns, beta: f64, (lower, upper): (f64, f64), target: Option<f64>) -> f64 {
        let returns = &data.returns;
        let (t, n) = returns.shape();
        let cap = 1.0 / ((1.0 - beta) * t as f64);
        let rows = 2 * t + 1 + usize::from(target.is_some());
        let cols = n + 2 * t + 1 + 2 * t;
        let (u0, z0, alpha, s0) = (n, n + t, n + 2 * t, n + 2 * t + 1);
        let mut a = DMatrix::zeros(rows, cols);
        for k in 0..t {
            for i in 0..n {
                a[(k, i)] = returns[(k, i)];
            }
            a[(k, u0 + k)] = 1.0;
            if k > 0 {
                a[(k, u0 + k - 1)] = -1.0;
            }
            a[(k, s0 + k)] = -1.0;
            a[(t + k, z0 + k)] = 1.0;
            a[(t + k, u0 + k)] = -1.0;
            a[(t + k, alpha)] = 1.0;
            a[(t + k, s0 + t + k)] = -1.0;
        }
        let mut b = DVector::zeros(rows);
        for i in 0..n {
            a[(2 * t, i)] = 1.0;
        }
        b[2 * t] = 1.0;
        if let Some(target) = target {
            let mu = returns.row_mean();
            for i in 0..n {
                a[(2 * t + 1, i)] = mu[i];
            }
            b[2 * t + 1] = target;
        }
        let c = DVector::from_fn(cols, |j, _| match j {
            j if j == alpha => 1.0,
            j if (z0..z0 + t).contains(&j) => cap,
            _ => 0.0,
        });
        let low = DVector::from_fn(cols, |j, _| match j {
            j if j < n => lower,
            j if j == alpha => f64::NEG_INFINITY,
            _ => 0.0,
        });
        let high = DVector::from_fn(cols, |j, _| if j < n { upper } else { f64::INFINITY });
        let lp::Outcome::Optimal(solution) = lp::solve(&c, &a, &b, &low, &high).unwrap() else {
            panic!("the primal has an optimum");
        };
        solution.objective
    }

    fn data() -> Returns {
        Returns::returns_matrix(factor_returns(5, 60, 11)).unwrap()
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
                let plain = MinCdar::default().confidence(beta);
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
                    // Where a portfolio never falls, the slope is only the rounding of the
                    // cuts' weights, which is measured as a part of the tolerance.
                    assert!(residual(&report) <= 1e-10, "{what} {report:?}");
                    let cdar = data.cdar(&weights, beta).unwrap();
                    assert_eq!(report.objective(), Some(Objective::Cdar(cdar)), "{what}");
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
    fn a_report_s_prices_are_the_cdar_s_worth_of_each_limit() {
        // CDaR doubles with the portfolio, so the least of it is what its limits are worth
        // at their prices: the budget's and the target's, each floor's, and less each
        // cap's. On returns that the program scales by 8, with every kind of limit binding.
        let data = Returns::returns_matrix(factor_returns(6, 40, 3)).unwrap();
        assert_eq!(unit_scale(data.returns.amax()), 8.0);
        let target = data.returns.row_mean().sum() / 6.0;
        let bounds = WeightBounds::uniform(0.14, 0.25)
            .group([4, 5], 0.0, 0.3)
            .group([2, 3], 0.4, 1.0);
        let method = MinCdar::default()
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
                    crate::Side::Lower => (2, 0.14),
                    crate::Side::Upper => (3, -0.25),
                },
                crate::Constraint::Group { name, side } => match (name.as_str(), side) {
                    ("4 + 5", crate::Side::Upper) => (4, -0.3),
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
        let cdar = report.objective().unwrap().value();
        assert!(cdar > 1e-3, "{cdar}");
        assert!((worth - cdar).abs() < 1e-12 * cdar, "{worth} {cdar}");
    }

    #[test]
    fn a_report_s_prices_are_what_a_little_more_of_a_limit_changes() {
        // Between two portfolios' worth of constraints the least CDaR is linear in a limit,
        // and its slope is the price: a target's what a unit more of it adds, and a cap's
        // what a unit more of it takes off.
        let data = data();
        let mean = data.returns.row_mean().sum() / 5.0;
        let least = |target: f64, cap: f64| {
            let bounds = WeightBounds::default().group([0, 1], 0.0, cap);
            let method = MinCdar::default()
                .confidence(0.8)
                .bounds(bounds)
                .target_return(target);
            data.run(&method).report().unwrap()
        };
        let cdar = |target: f64, cap: f64| least(target, cap).objective().unwrap().value();
        let (target, cap, step) = (mean + 2e-4, 0.15, 1e-6);
        let report = least(target, cap);
        assert_eq!(report.status(), crate::Status::Optimal, "{report:?}");
        let name = crate::Constraint::Group {
            name: "0 + 1".into(),
            side: crate::Side::Upper,
        };
        let priced = report
            .shadow_price(&crate::Constraint::TargetReturn)
            .unwrap();
        let slope = (cdar(target + step, cap) - cdar(target - step, cap)) / (2.0 * step);
        assert!(slope.abs() > 1e-2, "{slope}");
        assert!(
            (priced - slope).abs() < 1e-6 * slope.abs(),
            "{priced} {slope}"
        );
        let priced = report.shadow_price(&name).unwrap();
        let slope = (cdar(target, cap - step) - cdar(target, cap + step)) / (2.0 * step);
        assert!(slope > 1e-4, "{slope}");
        assert!((priced - slope).abs() < 1e-6 * slope, "{priced} {slope}");
    }

    #[test]
    fn a_report_certifies_a_hedge_whose_cdar_is_only_its_rounding() {
        // B moves `ratio` times as far as A, the other way, so the two in that ratio never
        // move, and never fall but by what rounding leaves them: a CDaR near 1e-18, of
        // returns near 1e-2, measured against the parts it sums and not against the nothing
        // they come to. C falls 1% every period, and is left out.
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
                let method = MinCdar::default().confidence(beta);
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
    fn a_report_certifies_a_portfolio_that_never_falls() {
        // A rises every period, so all in A has no drawdown, and a CDaR of exactly 0: the
        // cut there is nothing in every asset, and whatever rounding leaves the earlier
        // cuts' weights is measured against those cuts, not against the nothing it sums to.
        let returns = DMatrix::from_fn(12, 3, |t, i| match i {
            0 => 0.001 + 0.0001 * t as f64,
            1 => [0.02, -0.03][t % 2],
            _ => [-0.01, 0.004, -0.02][t % 3],
        });
        let data = Returns::returns_matrix(returns).unwrap();
        for beta in [0.5, 0.9] {
            let report = data
                .run(&MinCdar::default().confidence(beta))
                .report()
                .unwrap();
            let what = format!("{beta} {report:?}");
            assert_eq!(report.status(), crate::Status::Optimal, "{what}");
            assert!(residual(&report) <= 1e-12, "{what}");
            assert_eq!(report.objective(), Some(Objective::Cdar(0.0)), "{what}");
        }
    }

    #[test]
    fn the_steps_are_every_program_s() {
        // A report's pivots are those of the programs that check the bounds and of every
        // round's, and `allocate` takes the same path to the same weights.
        let data = data();
        let method = MinCdar::default()
            .confidence(0.8)
            .bounds(WeightBounds::default().group([0, 1], 0.1, 0.4));
        let mut checking = Steps::default();
        let portfolios = Portfolios::new(&data, &method.bounds, None, &mut checking).unwrap();
        assert!(checking.simplex > 0);
        // The rounds' own, by the same cutting planes.
        let unit = unit_scale(data.returns.amax());
        let scaled = &data.returns * unit;
        let drawdowns = Drawdowns::new(&scaled, tail_weight(0.8, 60).unwrap());
        let problem = portfolios.problem(unit);
        let settle = |x: &[f64]| portfolios.settle(x);
        let start = (&[0.2; 5][..], 60.0 * f64::EPSILON);
        let mut cutting = Steps::default();
        let ended = cuts::solve(&problem, &settle, &drawdowns, start, &mut cutting).unwrap();
        assert!(cutting.simplex >= ended.rounds as u64);

        let mut steps = Steps::default();
        let (weights, rounds, ()) = method.solved(&data, &mut steps, |_| Ok(())).unwrap();
        assert_eq!(rounds, ended.rounds);
        assert_eq!(steps.simplex, checking.simplex + cutting.simplex);
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.iterations().unwrap().simplex(), steps.simplex);
        assert_eq!(report.weights().as_slice(), weights);
    }

    #[test]
    fn the_optimum_is_the_full_programs() {
        // Each confidence with one set of bounds, on 40 periods: the full program has two rows
        // a period, and cargo-mutants runs this for every mutant. The reference suite checks
        // more cases against SciPy's.
        let data = Returns::returns_matrix(factor_returns(5, 40, 11)).unwrap();
        for (beta, (lower, upper)) in [
            (0.5, (0.0, 1.0)),
            (0.8, (0.0, 0.35)),
            (0.95, (0.1, 0.5)),
            (0.99, (0.0, 1.0)),
        ] {
            let method = MinCdar::default()
                .confidence(beta)
                .bounds(WeightBounds::uniform(lower, upper));
            let weights = data.allocate(&method).unwrap();
            assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(weights.iter().all(|&w| (lower..=upper).contains(&w)));
            let cdar = data.cdar(&weights, beta).unwrap();
            let best = primal(&data, beta, (lower, upper), None);
            assert!(
                (cdar - best).abs() <= 1e-12 * best,
                "{beta}, {upper}: {cdar} vs {best}"
            );
        }
    }

    #[test]
    fn a_target_holds_at_the_least_cdar_that_reaches_it() {
        // 40 periods, as for the full program above.
        let data = Returns::returns_matrix(factor_returns(5, 40, 11)).unwrap();
        let mu = data.returns.row_mean();
        let target = mu.mean() + 1e-4;
        let weights = data
            .allocate(&MinCdar::default().confidence(0.9).target_return(target))
            .unwrap();
        let achieved: f64 = weights.iter().zip(mu.iter()).map(|(w, m)| w * m).sum();
        assert!((achieved - target).abs() < 1e-15, "{achieved} vs {target}");
        let cdar = data.cdar(&weights, 0.9).unwrap();
        let best = primal(&data, 0.9, (0.0, 1.0), Some(target));
        assert!((cdar - best).abs() <= 1e-12 * best, "{cdar} vs {best}");
    }

    #[test]
    fn groups_hold() {
        let data = data();
        let method = MinCdar::default().confidence(0.9).bounds(
            WeightBounds::uniform(0.0, 0.6)
                .group([0, 1], 0.3, 0.5)
                .group([3], 0.0, 0.1),
        );
        let weights = data.allocate(&method).unwrap();
        let group = weights[0] + weights[1];
        assert!((0.3 - 1e-12..=0.5 + 1e-12).contains(&group), "{group}");
        assert!(weights[3] <= 0.1 + 1e-12);
        // A portfolio that meets them all does no better.
        let cdar = data.cdar(&weights, 0.9).unwrap();
        let other = Weights::from(vec![0.2, 0.2, 0.3, 0.1, 0.2]);
        assert!(data.cdar(&other, 0.9).unwrap() >= cdar - 1e-15);
    }

    #[test]
    fn the_order_of_the_periods_matters() {
        // The same returns, reversed in time: CVaR's optimum doesn't change, CDaR's does.
        let data = data();
        let (t, n) = data.returns.shape();
        let reversed =
            Returns::returns_matrix(DMatrix::from_fn(t, n, |k, i| data.returns[(t - 1 - k, i)]))
                .unwrap();
        let cvar = |d: &Returns| {
            d.cvar(
                &d.allocate(&MinCvar::default().confidence(0.8)).unwrap(),
                0.8,
            )
            .unwrap()
        };
        assert!((cvar(&data) - cvar(&reversed)).abs() <= 1e-15);
        let forward = data.allocate(&MinCdar::default().confidence(0.8)).unwrap();
        let backward = reversed
            .allocate(&MinCdar::default().confidence(0.8))
            .unwrap();
        assert_ne!(forward, backward);
    }

    #[test]
    fn rising_assets_have_no_drawdown() {
        // Every asset rises every period, so every portfolio's CDaR is 0.
        let data = Returns::new(&[[0.01, 0.02], [0.02, 0.01], [0.015, 0.03]]).unwrap();
        let weights = data.allocate(&MinCdar::default().confidence(0.5)).unwrap();
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(data.cdar(&weights, 0.5), Ok(0.0));
    }

    #[test]
    fn a_cdar_far_below_the_returns_is_met_as_closely_as_a_large_one() {
        // Both assets gain a half, then lose about a billionth of that: δ and 3δ, then 2δ and
        // −3δ. With `w` in the first, the drawdown is (3 − 2w)δ after the second period and 3wδ
        // after the third, so the larger is least at w = 0.6, where it's 1.8δ. The first round's
        // bound is δ, from all in the first asset, whose drawdown is 3δ. That's 2δ apart: next
        // to nothing beside the returns, but more than the CDaR itself, and the tolerance
        // shrinks with the CDaR, down to the rounding of the sums.
        let d = 2f64.powi(-30);
        let data = Returns::new(&[[0.5, 0.5], [-d, -3.0 * d], [-2.0 * d, 3.0 * d]]).unwrap();
        let weights = data.allocate(&MinCdar::default()).unwrap();
        assert!(
            (weights[0] - 0.6).abs() < 1e-12 && (weights[1] - 0.4).abs() < 1e-12,
            "{weights:?}"
        );
        // To the rounding of running sums of about a half.
        let cdar = data.cdar(&weights, 0.95).unwrap();
        assert!((cdar - 1.8 * d).abs() <= f64::EPSILON, "{cdar}");
    }

    #[test]
    fn the_scale_of_the_returns_changes_nothing() {
        let base = data();
        let method = MinCdar::default().confidence(0.9);
        let expected = base.allocate(&method).unwrap();
        // Powers of two scale every round exactly.
        for scale in [2f64.powi(300), 2f64.powi(-300)] {
            let scaled = Returns::returns_matrix(&base.returns * scale).unwrap();
            assert_eq!(scaled.allocate(&method).unwrap(), expected);
        }
    }

    #[test]
    fn invalid_settings_are_rejected() {
        let data = data();
        for beta in [0.0, 1.0, f64::NAN] {
            assert!(matches!(
                data.allocate(&MinCdar::default().confidence(beta)),
                Err(CutupError::InvalidConfig {
                    field: "confidence",
                    ..
                })
            ));
        }
        assert!(matches!(
            data.allocate(&MinCdar::default().target_return(f64::INFINITY)),
            Err(CutupError::InvalidConfig {
                field: "target_return",
                ..
            })
        ));
        assert!(matches!(
            data.allocate(&MinCdar::default().target_return(1.0)),
            Err(CutupError::TargetReturnOutOfRange { .. })
        ));
        assert!(matches!(
            data.allocate(&MinCdar::default().bounds(WeightBounds::uniform(0.0, 0.1))),
            Err(CutupError::InfeasibleBounds { .. })
        ));
    }

    #[test]
    fn the_rounds_follow_the_stabilized_path() {
        // Each cut is chosen between the query's and the minimizer's, and the best portfolio
        // kept, so that the rounds are few; any other choice ends at the same optimum but takes
        // more of them here. Natively they take 4 and 3, 13 and 7, and 21 and 22 rounds. Where
        // the program ties, which optimal vertex a solve lands on moves a count by one: the
        // generated returns use `ln` and `cos`, which round differently on wasm, and the warm
        // start lands on a different vertex from a cold one. So each is held within a round or
        // two of 4 and 3, 13 and 7, and 21 and 22: the other choices took from 16 to 31.
        for ((n, t, seed), most) in [
            ((5, 60, 11), [6, 5]),
            ((8, 120, 3), [15, 9]),
            ((12, 200, 5), [23, 24]),
        ] {
            let data = Returns::returns_matrix(factor_returns(n, t, seed)).unwrap();
            for (beta, most) in [0.5, 0.9].into_iter().zip(most) {
                let method = MinCdar::default().confidence(beta);
                let counted = method.solved(&data, &mut Steps::default(), |_| Ok(()));
                let (_, rounds, ()) = counted.unwrap();
                assert!(
                    rounds <= most,
                    "{n} assets, {t} periods, β = {beta}: {rounds} rounds"
                );
            }
        }
    }

    /// The cuts' rounds stay few as the assets and periods grow. Unoptimized, this takes about
    /// 6 seconds, and longer on wasm, so `tests.yml` runs it with `--release`, where it takes
    /// under a tenth of one.
    #[test]
    #[ignore = "about 6 s unoptimized; tests.yml runs it with --release --ignored"]
    fn converges_on_a_hundred_assets_and_a_thousand_periods() {
        let data = Returns::returns_matrix(factor_returns(100, 1000, 7)).unwrap();
        let weights = data.allocate(&MinCdar::default()).unwrap();
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let equal = data.allocate(&EqualWeight).unwrap();
        assert!(data.cdar(&weights, 0.95).unwrap() < data.cdar(&equal, 0.95).unwrap());
    }

    #[test]
    fn a_weight_at_its_cap_stays_there_with_a_target() {
        // Proptest's case from CI: the program's weights summed to a little under 1, and
        // scaling them to 1 put the first 1.6e-15 past its cap.
        let returns = [
            [-0.004488634254980613, -0.025235570082166623],
            [-0.04250847420245197, 0.018577806946655492],
            [-0.016875579216448864, 0.04881471339713651],
            [0.036857007786115656, -0.006636398428428955],
            [-0.019839951177039437, -0.015499847057081685],
            [-0.024274187629390428, 0.0072066577036488805],
            [-0.02880211278690039, 0.022656306794358157],
            [-0.011130785460424909, -0.04911616657738737],
            [0.0076847315851126955, -0.018617761616031733],
            [-0.04672068986523843, 0.049183282025804506],
            [0.03194124607024602, -0.04333121902449858],
            [0.025410562439138615, 0.02931485370662247],
            [0.0019549081131279944, 0.015024892535261944],
            [0.028216607568658878, -0.040341019016731754],
            [-0.009565435481223855, -0.045006851127288534],
            [-0.006968368665694399, -0.005087350555409817],
            [-0.009582530628287554, -0.020023052421969716],
            [-0.03343029955232273, -0.01610896907456899],
            [0.011759545380343971, 0.038022150223539795],
            [-0.015408867420474625, -0.022309637192845327],
            [0.00941389723387038, -0.043158154294048214],
            [0.002676433055391128, -0.0454979032628847],
            [0.0341259386258664, 0.034290236102548576],
            [-0.04079699509280011, -0.030426203828473185],
            [1.6351234893723582e-5, 0.04431730476824647],
            [0.03401438014250109, -0.008522770068222697],
            [0.002500993473234479, -0.012774418947896955],
            [0.022784883421026216, 0.0008775365914696898],
            [-0.011611128661065005, -0.022695960185870733],
            [0.012495465667183717, 0.006175486686930921],
            [-0.04826974609615568, 0.04540727900255231],
        ];
        let data = Returns::new(&returns).unwrap();
        let (lower, upper) = (
            [0.18536871586158077, 0.043184018938788926],
            [0.8278326826187941, 0.6520725460275756],
        );
        let bounded = MinCdar::default()
            .confidence(0.9111411595350508)
            .bounds(WeightBounds::per_asset(lower.to_vec(), upper.to_vec()));
        let weights = data
            .allocate(&bounded.target_return(-0.003509108728703027))
            .unwrap();
        for i in 0..2 {
            assert!((lower[i]..=upper[i]).contains(&weights[i]), "{weights:?}");
        }
        assert!((weights.iter().sum::<f64>() - 1.0).abs() <= 2.0 * f64::EPSILON);
    }

    #[test]
    fn the_highest_target_is_reached() {
        // Proptest's case: the highest return any portfolio has is asset 0's, which only all
        // of the weight on it reaches, so the target and the budget pin the weights at their
        // bounds. The second round's program then failed with `NotConverged`: see the simplex
        // solver's `rows_met_at_bounds_leave_no_artificial_variable_basic`.
        let returns = [
            [-0.004176180274313767, 0.04763367722960217],
            [0.005646166605962695, 0.016558206500013054],
            [0.01633464374926477, 0.0],
            [-0.041436990276956485, -0.03204199103298189],
            [0.02689754132447556, -0.0369837559948253],
        ];
        let data = Returns::new(&returns).unwrap();
        let top = data
            .stats(&Weights::from(vec![1.0, 0.0]))
            .unwrap()
            .expected_return();
        let method = MinCdar::default()
            .confidence(0.5044607240693676)
            .target_return(top);
        // A weight that ends basic is solved for, and can be a unit in the last place off.
        let weights = data.allocate(&method).unwrap();
        assert!(
            (weights[0] - 1.0).abs() <= 2.0 * f64::EPSILON,
            "{weights:?}"
        );
        assert!(weights[1].abs() <= 2.0 * f64::EPSILON, "{weights:?}");
    }
}
