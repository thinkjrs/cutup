//! [`MeanVariance`]: Markowitz mean-variance optimization.

use super::min_variance::{bounded_min_variance, min_variance};
use super::{budget_rounding, correlation, in_null_space, long_only_weights, within_bounds};
use crate::certificate::{self, Certified, Named, Solve, certify};
use crate::constraints;
use crate::constraints::feasibility::{AtEnd, ReturnRange, feasible_start};
use crate::constraints::trading::{self, Costs, Rebalanced, Trading};
use crate::kkt;
use crate::measures::variance;
use crate::problem::{Constraints, Equalities, Multipliers, Origin, Problem};
use crate::report::{Binding, Certificate, Kkt, Objective as Reported};
use crate::solver::{Steps, active_set};
use crate::stats::{binary_exponent, pow2_scaled};
use crate::{
    Allocation, Constraint, Context, CovarianceConfig, CutupError, PerAsset, Returns, Solution,
    WeightBounds, Weights,
};
use nalgebra::{DMatrix, DVector};

#[cfg(feature = "serde")]
mod serde_impl;

/// Markowitz mean-variance optimization, with the budget constraint `1ᵀw = 1`. Long-only by
/// default.
///
/// Start from an objective. Unlike the other methods it has no default: a sensible risk
/// aversion depends on the period of the returns, and for per-period returns, whose variances
/// are small, it's large.
///
/// * [`MeanVariance::risk_aversion`] `γ`: maximize `μᵀw − (γ/2) wᵀΣw`.
/// * [`MeanVariance::target_return`] `ρ`: minimize `wᵀΣw` subject to `μᵀw = ρ`.
/// * [`MeanVariance::target_volatility`] `σ`: maximize `μᵀw` subject to `wᵀΣw ≤ σ²`.
///
/// The expected returns `μ` are the sample mean of the returns unless you set
/// [`MeanVariance::expected_returns`], for example from [`BlackLitterman`](crate::BlackLitterman).
///
/// # Long-only
///
/// By default `w ≥ 0`, and with [`MeanVariance::bounds`] each weight is between its bounds,
/// `lᵢ ≤ wᵢ ≤ uᵢ`. Solved exactly by the same active-set method as
/// [`MinVariance`](crate::MinVariance). When Σ is invertible and the long-short portfolio has no
/// short positions, the two agree. Unlike it, a risk aversion always has an optimum, since no
/// long-only portfolio can gain expected return without limit.
///
/// Only targets between the lowest and highest expected return of any portfolio within the
/// bounds can be reached. Those come from filling the bounds in order of expected return,
/// lowest or highest first; with the default bounds, they're the lowest and highest expected
/// return of any asset. A target within rounding of either end counts as at it.
///
/// When Σ is singular, several long-only portfolios can share the optimum, and which one is
/// returned depends on the solver's path. Add shrinkage or regularization for a unique answer.
///
/// # Long-short
///
/// With [`MeanVariance::allow_short`] there are no bounds. When Σ is invertible, with
/// `S = Σ⁻¹`, `A = 1ᵀS1`, `B = 1ᵀSμ`, `C = μᵀSμ` and `D = AC − B²`, the solutions are
/// `w = (1/γ) S(μ − η1)` with `η = (B − γ) / A`, and `w = [(C − Bρ) S1 + (Aρ − B) Sμ] / D`
/// (Merton, 1972). Both are computed through the KKT system instead, so a singular Σ gives an
/// exact optimum (as for [`MinVariance`](crate::MinVariance)) or an error when there is none.
///
/// # Rebalancing
///
/// From [current weights](MeanVariance::current_weights) `w₀`, with a risk aversion it
/// maximizes `μᵀw − (γ/2) wᵀΣw − κ‖w − w₀‖² − Σcᵢ|wᵢ − w₀ᵢ|`: the expected return net of
/// [transaction costs](MeanVariance::transaction_costs) `c` and a
/// [turnover penalty](MeanVariance::turnover_penalty) `κ`, optionally with the turnover
/// capped by [`MeanVariance::max_turnover`]. Costs and the penalty are in the units of the
/// returns.
///
/// With a target return, it minimizes `wᵀΣw + κ‖w − w₀‖²` at that return, optionally with
/// the turnover capped. With transaction costs, any of them above 0, the target is a floor on
/// the net return instead: `μᵀw − Σcᵢ|wᵢ − w₀ᵢ| ≥ ρ`. If the least variance portfolio, within
/// the bounds and the cap, already nets `ρ`, that's the answer; otherwise the net return is
/// exactly `ρ`. The net return is concave, so this is convex, and it's solved by a search on
/// the target's multiplier, each step the same kinked problem as with a risk aversion. Costs
/// of 0 charge nothing, and change nothing.
///
/// # Errors
///
/// * [`CutupError::InvalidConfig`] if the risk aversion is not finite and positive, the
///   target return is not finite, the target volatility is not finite and nonnegative, or the
///   covariance settings are invalid.
/// * [`CutupError::InvalidAssetValue`] if an expected return is not finite, or an asset's
///   lower bound is negative or not finite, or its upper bound is below its lower bound or NaN.
///   For [uniform](WeightBounds::uniform) bounds, it's [`CutupError::InvalidConfig`].
/// * [`CutupError::DimensionMismatch`] if per-asset bounds or the expected returns don't have
///   one entry per asset.
/// * [`CutupError::UnknownAsset`] or [`CutupError::DuplicateAsset`] if a setting names an
///   asset that isn't in the data, or names one twice.
/// * [`CutupError::InfeasibleBounds`] if the lower bounds sum to more than 1 or the upper
///   bounds to less, by more than `1e-12`.
/// * [`CutupError::InvalidConfig`] if a [group](WeightBounds::group) has no members, its
///   lower limit is negative or not finite, or its upper limit is below it or NaN, or a
///   [named group](WeightBounds::named_group)'s name is empty.
/// * [`CutupError::InfeasibleGroups`] if no portfolio within the bounds meets every
///   [group](WeightBounds::group).
/// * [`CutupError::DuplicateConstraint`] if two [named groups](WeightBounds::named_group)
///   have the same name.
/// * [`CutupError::NotSupported`] for
///   [Ledoit-Wolf shrinkage](crate::CovarianceConfig::ledoit_wolf) of an exponentially weighted
///   covariance, a semicovariance or a [given covariance](crate::CovarianceConfig::matrix): its
///   intensity is for the sample covariance.
/// * [`CutupError::DimensionMismatch`], with the field `covariance`, if a
///   [given covariance](crate::CovarianceConfig::matrix) doesn't have one row per asset.
/// * [`CutupError::TargetReturnOutOfRange`], long-only, for a target return below the lowest
///   or above the highest reachable within the bounds, by more than `1e-12` of `Σ|μᵢwᵢ|` for
///   the portfolio that reaches that end. With transaction costs, for a target above the
///   highest net return within the bounds and the cap, by more than `1e-12` of
///   `Σ|μᵢwᵢ| + Σcᵢ|wᵢ − w₀ᵢ|` there, with `lowest` −∞, since every target up to it is
///   reachable.
/// * [`CutupError::DegenerateExpectedReturns`], long-short, for a target return when every
///   asset has the same expected return and the target differs from it.
/// * [`CutupError::TargetVolatilityOutOfRange`] for a target volatility below the minimum
///   variance portfolio's, by more than `1e-12` of it.
/// * [`CutupError::Unbounded`], long-short, for a risk aversion or a target volatility when Σ
///   is singular and some fully invested portfolio gains expected return without adding
///   variance, or for a target return with transaction costs when one gains net return that
///   way: the least variance is reached along a whole line of portfolios.
/// * [`CutupError::ZeroVariance`] if any asset's returns have zero variance and neither
///   shrinkage nor regularization is applied.
/// * [`CutupError::NonFiniteCovariance`] if the adjusted covariance, or the covariance times
///   the risk aversion, isn't finite.
/// * [`CutupError::SingularCovariance`] if no finite weights can be computed, or the
///   covariance is too ill-conditioned for the weights to meet their constraints.
/// * [`CutupError::NotConverged`] if the long-only solver stops early, which only extreme
///   inputs should cause.
///
/// With rebalancing settings, also:
///
/// * [`CutupError::MissingCurrentWeights`] if one is set without current weights.
/// * [`CutupError::InvalidConfig`] if the current weights don't sum to 1 within `1e-9`, or
///   the cap, penalty or a uniform cost is negative or not finite.
/// * [`CutupError::InvalidAssetValue`] if a current weight isn't finite, or a per-asset cost
///   is negative or not finite.
/// * [`CutupError::DimensionMismatch`] if there isn't one current weight, or per-asset cost,
///   per asset.
/// * [`CutupError::InfeasibleTurnover`] if the cap is below the turnover needed to move the
///   current weights into the bounds, and to the target return if there is one without
///   transaction costs.
/// * [`CutupError::NotSupported`] for a cap, a penalty or costs with a target volatility.
///   Current weights alone are checked, and change nothing.
///
/// # Example
///
/// ```
/// use cutup::{MeanVariance, Returns, WeightBounds};
///
/// let returns = [
///      [ 0.010, -0.020,  0.005],
///      [-0.004,  0.015,  0.002],
///      [ 0.007,  0.003, -0.006],
///      [ 0.002, -0.001,  0.004],
///      [-0.003,  0.006,  0.001],
/// ];
/// let data = Returns::new(&returns)?;
/// let expected = [0.004, 0.006, 0.002];
///
/// // With little aversion to risk, the long-short portfolio leverages up on the highest
/// // expected returns and shorts the lowest.
/// let method = MeanVariance::risk_aversion(1.0).expected_returns(expected);
/// assert!(data.allocate(&method.clone().allow_short())?.iter().any(|&w| w < 0.0));
/// assert!(data.allocate(&method)?.iter().all(|&w| w >= 0.0));
///
/// // With at most 40% in any asset, the highest reachable return is
/// // 0.4 · 0.006 + 0.4 · 0.004 + 0.2 · 0.002 = 0.0044.
/// let target = MeanVariance::target_return(0.005).expected_returns(expected);
/// assert!(data.allocate(&target.clone().bounds(WeightBounds::uniform(0.0, 0.4))).is_err());
///
/// let weights = data.allocate(&target.bounds(WeightBounds::uniform(0.1, 0.6)))?;
/// let portfolio_return: f64 = weights.iter().zip(expected).map(|(w, m)| w * m).sum();
/// assert!((portfolio_return - 0.005).abs() < 1e-12);
///
/// // The highest expected return at a volatility of 1% a period.
/// let risk = MeanVariance::target_volatility(0.01).expected_returns(expected);
/// let weights = data.allocate(&risk)?;
/// assert!(data.stats(&weights)?.volatility() <= 0.01 + 1e-12);
///
/// // Rebalance net of 10 basis points a trade, turning over at most 20%.
/// let rebalance = MeanVariance::risk_aversion(100.0)
///     .current_weights([0.4, 0.3, 0.3])
///     .transaction_costs(0.001)
///     .max_turnover(0.2);
///
/// // Or hold the target return, turning over at most 20%.
/// let capped = MeanVariance::target_return(0.005)
///     .expected_returns(expected)
///     .current_weights([0.4, 0.3, 0.3])
///     .max_turnover(0.2);
/// # Ok::<(), cutup::CutupError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(as = "serde_impl::Wire"))]
#[non_exhaustive]
#[must_use]
pub struct MeanVariance {
    objective: Objective,
    expected_returns: Option<PerAsset>,
    covariance: CovarianceConfig,
    /// `None` when short positions are allowed.
    bounds: Option<WeightBounds>,
    trading: Trading,
}

impl MeanVariance {
    /// Maximizes `μᵀw − (γ/2) wᵀΣw` with risk aversion `gamma`. Larger values favor lower
    /// variance; as `γ → ∞` the result approaches the minimum variance portfolio.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{EqualWeight, MeanVariance, MinVariance, Returns, Weights};
    ///
    /// # let returns = [[0.010, -0.020, 0.005], [-0.004, 0.015, 0.002], [0.007, 0.003, -0.006], [0.002, -0.001, 0.004], [-0.003, 0.006, 0.001]];
    /// let data = Returns::new(&returns)?;
    /// let minimum = data.allocate(&MinVariance::default())?;
    ///
    /// // μᵀw − (γ/2) wᵀΣw, under the sample mean and covariance it uses by default.
    /// let utility = |gamma: f64, w: &Weights| -> Result<f64, cutup::CutupError> {
    ///     let stats = data.stats(w)?;
    ///     Ok(stats.expected_return() - gamma / 2.0 * stats.volatility().powi(2))
    /// };
    /// let weights = data.allocate(&MeanVariance::risk_aversion(100.0))?;
    /// assert!(utility(100.0, &weights)? > utility(100.0, &data.allocate(&EqualWeight)?)?);
    /// assert!(utility(100.0, &weights)? > utility(100.0, &minimum)?);
    ///
    /// // More aversion, less volatility, down toward the minimum variance portfolio's.
    /// let averse = data.allocate(&MeanVariance::risk_aversion(1000.0))?;
    /// let volatility = |w: &Weights| data.stats(w).map(|s| s.volatility());
    /// assert!(volatility(&averse)? < volatility(&weights)?);
    /// assert!(volatility(&minimum)? < volatility(&averse)?);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn risk_aversion(gamma: f64) -> Self {
        Self::new(Objective::RiskAversion(gamma))
    }

    /// Minimizes variance subject to an expected portfolio return of `target`. With
    /// [transaction costs](MeanVariance::transaction_costs), `target` is a floor on the return
    /// net of them; see [Rebalancing](MeanVariance#rebalancing).
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{CutupError, MeanVariance, Returns, Weights};
    ///
    /// let returns = [
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    /// ];
    /// // The sample means, its expected returns by default, are 0.0024, 0.0006 and 0.0012.
    /// let data = Returns::new(&returns)?;
    ///
    /// let weights = data.allocate(&MeanVariance::target_return(0.0018))?;
    /// let stats = data.stats(&weights)?;
    /// assert!((stats.expected_return() - 0.0018).abs() < 1e-12);
    ///
    /// // Half in the first asset and half in the last returns 0.0018 too, with more risk.
    /// let halves = data.stats(&Weights::from(vec![0.5, 0.0, 0.5]))?;
    /// assert!(stats.volatility() < halves.volatility());
    ///
    /// // Long-only, nothing returns more than the best asset.
    /// let error = data.allocate(&MeanVariance::target_return(0.003)).unwrap_err();
    /// assert!(matches!(error, CutupError::TargetReturnOutOfRange { highest, .. }
    ///     if (highest - 0.0024).abs() < 1e-12));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn target_return(target: f64) -> Self {
        Self::new(Objective::TargetReturn(target))
    }

    /// Maximizes the expected return subject to a volatility of at most `sigma`: the
    /// portfolio on the efficient frontier at that volatility, as PyPortfolioOpt's
    /// `efficient_risk`. `sigma` is a standard deviation, in the units and period of the
    /// returns.
    ///
    /// A `sigma` below the minimum variance portfolio's volatility, by more than `1e-12` of it,
    /// is [`CutupError::TargetVolatilityOutOfRange`]. Long-only, a `sigma` at or above the
    /// volatility of the highest-return portfolio within the bounds gives that portfolio: the
    /// limit doesn't bind. Long-short, the expected return grows without limit with the
    /// volatility, so it always binds, unless every asset has the same expected return, when
    /// the minimum variance portfolio is as good as any.
    ///
    /// Long-short, the solution is exact: every frontier portfolio is the minimum variance
    /// portfolio `w₀` plus a multiple of the direction `z` that adds expected return with the
    /// least variance, and `z` is uncorrelated with `w₀`, so the variance at `w₀ + tz` is
    /// `σ₀² + t²zᵀΣz`. Long-only, the variance on the frontier rises with the target return
    /// from the minimum variance portfolio's to the highest, so the target return is found by
    /// bisection until the two ends hold the same assets at their bounds. Between them the
    /// weights move in a straight line and the variance is a quadratic, solved exactly.
    ///
    /// Rebalancing settings aren't supported with a target volatility yet, and return
    /// [`CutupError::NotSupported`].
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{CutupError, MeanVariance, Returns};
    ///
    /// # let returns = [[0.010, -0.020, 0.005], [-0.004, 0.015, 0.002], [0.007, 0.003, -0.006], [0.002, -0.001, 0.004], [-0.003, 0.006, 0.001]];
    /// let data = Returns::new(&returns)?;
    ///
    /// // Between the minimum variance portfolio's volatility and the best asset's, it binds.
    /// let weights = data.allocate(&MeanVariance::target_volatility(0.002))?;
    /// let stats = data.stats(&weights)?;
    /// assert!((stats.volatility() - 0.002).abs() < 1e-12);
    ///
    /// // A portfolio with less risk returns less.
    /// let safer = data.stats(&data.allocate(&MeanVariance::target_return(0.0018))?)?;
    /// assert!(safer.volatility() < 0.002 && safer.expected_return() < stats.expected_return());
    ///
    /// // Above the best asset's volatility it doesn't bind: all in the best asset.
    /// let loose = data.allocate(&MeanVariance::target_volatility(0.01))?;
    /// assert_eq!(loose.as_slice(), [1.0, 0.0, 0.0]);
    ///
    /// // Below the minimum variance portfolio's, about 0.00073, nothing reaches it.
    /// assert!(matches!(
    ///     data.allocate(&MeanVariance::target_volatility(0.0005)),
    ///     Err(CutupError::TargetVolatilityOutOfRange { .. })
    /// ));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn target_volatility(sigma: f64) -> Self {
        Self::new(Objective::TargetVolatility(sigma))
    }

    fn new(objective: Objective) -> Self {
        Self {
            objective,
            expected_returns: None,
            covariance: CovarianceConfig::default(),
            bounds: Some(WeightBounds::default()),
            trading: Trading::default(),
        }
    }

    /// Uses `expected_returns`, [one per asset](PerAsset) in column order or by asset, instead
    /// of the sample mean of the returns. They're in the same units and period as the returns.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MeanVariance, MinVariance, Returns};
    ///
    /// # let returns = [[0.010, -0.020, 0.005], [-0.004, 0.015, 0.002], [0.007, 0.003, -0.006], [0.002, -0.001, 0.004], [-0.003, 0.006, 0.001]];
    /// let data = Returns::new(&returns)?.labeled(["A", "B", "C"])?;
    ///
    /// // With the same expected return for every asset, only the variance is left to minimize.
    /// let flat = MeanVariance::risk_aversion(10.0).expected_returns([0.001, 0.001, 0.001]);
    /// let minimum = data.allocate(&MinVariance::default())?;
    /// for (w, m) in data.allocate(&flat)?.iter().zip(&minimum) {
    ///     assert!((w - m).abs() < 1e-12);
    /// }
    ///
    /// // By asset, in any order, they're the same as in column order.
    /// let by_column = MeanVariance::risk_aversion(10.0).expected_returns([0.004, 0.006, 0.002]);
    /// let by_asset = MeanVariance::risk_aversion(10.0)
    ///     .expected_returns([("B", 0.006), ("A", 0.004), ("C", 0.002)]);
    /// assert_eq!(data.allocate(&by_asset)?, data.allocate(&by_column)?);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn expected_returns(mut self, expected_returns: impl Into<PerAsset>) -> Self {
        self.expected_returns = Some(expected_returns.into());
        self
    }

    covariance_setters!(MeanVariance, "MeanVariance::risk_aversion(1.0)");
    turnover_setters!(MeanVariance, "MeanVariance::risk_aversion(1.0)");

    /// Subtracts `κ‖w − w₀‖²` from the objective, pulling the weights toward the
    /// [current weights](MeanVariance::current_weights) `w₀`. `κ` is in the units of the
    /// returns. With a target return, `κ‖w − w₀‖²` is added to the variance instead, so `κ`
    /// is in the units of the variance there.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MeanVariance, Returns, Weights};
    ///
    /// # let returns = [[0.010, -0.020, 0.005], [-0.004, 0.015, 0.002], [0.007, 0.003, -0.006], [0.002, -0.001, 0.004], [-0.003, 0.006, 0.001]];
    /// let data = Returns::new(&returns)?;
    /// let current = [0.2, 0.3, 0.5];
    /// let turnover = |w: &Weights| -> f64 {
    ///     w.iter().zip(current).map(|(w, c)| (w - c).abs()).sum()
    /// };
    /// let rebalance = MeanVariance::risk_aversion(10.0).current_weights(current);
    ///
    /// // Without a penalty it trades everything into the first asset; the larger the
    /// // penalty, the closer it stays to the current weights.
    /// let free = data.allocate(&rebalance)?;
    /// let some = data.allocate(&rebalance.clone().turnover_penalty(0.01))?;
    /// let more = data.allocate(&rebalance.turnover_penalty(0.1))?;
    /// assert!((turnover(&free) - 1.6).abs() < 1e-12);
    /// assert!(turnover(&more) < turnover(&some) && turnover(&some) < turnover(&free));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn turnover_penalty(mut self, kappa: f64) -> Self {
        self.trading.penalty = Some(kappa);
        self
    }

    /// Charges `cost` per unit of weight traded, `Σ cost·|wᵢ − w₀ᵢ|`, against the expected
    /// return: 0.001 is 10 basis points. Needs [current weights](MeanVariance::current_weights).
    /// With a target return, the target is on the return net of them.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{CutupError, MeanVariance, Returns, Weights};
    ///
    /// # let returns = [[0.010, -0.020, 0.005], [-0.004, 0.015, 0.002], [0.007, 0.003, -0.006], [0.002, -0.001, 0.004], [-0.003, 0.006, 0.001]];
    /// let data = Returns::new(&returns)?;
    /// let current = [0.2, 0.3, 0.5];
    /// let turnover = |w: &Weights| -> f64 {
    ///     w.iter().zip(current).map(|(w, c)| (w - c).abs()).sum()
    /// };
    /// let rebalance = MeanVariance::risk_aversion(10.0).current_weights(current);
    ///
    /// // Free, it trades everything into the first asset; at 10 basis points, far less.
    /// assert!((turnover(&data.allocate(&rebalance)?) - 1.6).abs() < 1e-12);
    /// assert!(turnover(&data.allocate(&rebalance.clone().transaction_costs(0.001))?) < 0.2);
    ///
    /// // At 50 basis points no trade pays for itself.
    /// assert!(turnover(&data.allocate(&rebalance.transaction_costs(0.005))?) < 1e-12);
    ///
    /// // Without current weights there's nothing to trade from.
    /// let alone = MeanVariance::risk_aversion(10.0).transaction_costs(0.001);
    /// assert_eq!(data.allocate(&alone), Err(CutupError::MissingCurrentWeights));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn transaction_costs(mut self, cost: f64) -> Self {
        self.trading.costs = Some(Costs::Uniform(cost));
        self
    }

    /// Charges `costs[i]` per unit of asset `i`'s weight traded, [one per asset](PerAsset) in
    /// column order or by asset. See [`MeanVariance::transaction_costs`].
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MeanVariance, Returns};
    ///
    /// # let returns = [[0.010, -0.020, 0.005], [-0.004, 0.015, 0.002], [0.007, 0.003, -0.006], [0.002, -0.001, 0.004], [-0.003, 0.006, 0.001]];
    /// let data = Returns::new(&returns)?.labeled(["A", "B", "C"])?;
    /// let rebalance = MeanVariance::risk_aversion(10.0).current_weights([0.2, 0.3, 0.5]);
    ///
    /// // Free, it trades everything into A. Trading A is costly here, so it stays put, and
    /// // only B and C, free to trade, move.
    /// let costly_a = [("A", 1.0), ("B", 0.0), ("C", 0.0)];
    /// let weights = data.allocate(&rebalance.clone().transaction_costs_per_asset(costly_a))?;
    /// assert_eq!(data.allocate(&rebalance.clone())?.as_slice(), [1.0, 0.0, 0.0]);
    /// assert!((weights["A"] - 0.2).abs() < 1e-12);
    /// assert!((weights["C"] - 0.5).abs() > 0.1);
    ///
    /// // The same cost for every asset is `transaction_costs`.
    /// assert_eq!(
    ///     data.allocate(&rebalance.clone().transaction_costs_per_asset([0.001; 3]))?,
    ///     data.allocate(&rebalance.transaction_costs(0.001))?,
    /// );
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn transaction_costs_per_asset(mut self, costs: impl Into<PerAsset>) -> Self {
        self.trading.costs = Some(Costs::PerAsset(costs.into()));
        self
    }

    /// Keeps each weight within `bounds`, and the portfolio long-only. Replaces
    /// [`MeanVariance::allow_short`].
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MeanVariance, Returns, WeightBounds};
    ///
    /// # let returns = [[0.010, -0.020, 0.005], [-0.004, 0.015, 0.002], [0.007, 0.003, -0.006], [0.002, -0.001, 0.004], [-0.003, 0.006, 0.001]];
    /// let data = Returns::new(&returns)?;
    ///
    /// // Unbounded it's all in the first asset; between 10% and 50% that one is capped,
    /// // and the second is held at its floor.
    /// let bounds = WeightBounds::uniform(0.1, 0.5);
    /// let method = MeanVariance::risk_aversion(10.0).bounds(bounds.clone());
    /// let weights = data.allocate(&method)?;
    /// assert!((weights[0] - 0.5).abs() < 1e-12 && (weights[1] - 0.1).abs() < 1e-12);
    ///
    /// // It replaces `allow_short`.
    /// assert_eq!(MeanVariance::risk_aversion(10.0).allow_short().bounds(bounds), method);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn bounds(mut self, bounds: WeightBounds) -> Self {
        self.bounds = Some(bounds);
        self
    }

    /// Allows short positions, with no bounds on the weights. Replaces
    /// [`MeanVariance::bounds`].
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MeanVariance, Returns, WeightBounds};
    ///
    /// # let returns = [[0.010, -0.020, 0.005], [-0.004, 0.015, 0.002], [0.007, 0.003, -0.006], [0.002, -0.001, 0.004], [-0.003, 0.006, 0.001]];
    /// let data = Returns::new(&returns)?;
    /// let method = MeanVariance::risk_aversion(10.0);
    ///
    /// // Long-only it's all in the first asset; long-short it shorts the last to hold more.
    /// assert_eq!(data.allocate(&method)?.as_slice(), [1.0, 0.0, 0.0]);
    /// let weights = data.allocate(&method.clone().allow_short())?;
    /// assert!(weights[2] < 0.0 && weights[0] > 1.0);
    /// assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    ///
    /// // It replaces `bounds`.
    /// let bounded = method.clone().bounds(WeightBounds::uniform(0.1, 0.5));
    /// assert_eq!(bounded.allow_short(), method.allow_short());
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn allow_short(mut self) -> Self {
        self.bounds = None;
        self
    }
}

impl Allocation for MeanVariance {
    fn allocate(&self, data: &Returns) -> Result<Weights, CutupError> {
        let weights = match self.ended(data, &mut Steps::default())? {
            Solved::Utility(solve) | Solved::Variance(solve, _) => {
                solve.weights.iter().copied().collect()
            }
            Solved::Rebalanced(rebalanced) | Solved::Retargeted(rebalanced) => rebalanced.weights,
            Solved::Volatility(ended) => ended.weights,
        };
        Ok(data.weights(weights))
    }

    fn solve(&self, data: &Returns, context: &mut Context<'_>) -> Result<Solution, CutupError> {
        // A run has no options for a method to read yet.
        let _ = context;
        let mut steps = Steps::default();
        let ended = self.ended(data, &mut steps)?;
        let labels = data.labels();
        let names = match &self.bounds {
            Some(bounds) => Some(bounds.names(labels)?),
            None => None,
        };
        let named = Named {
            labels,
            bounds: names.as_ref(),
        };
        // Each of these is the weights, the objective's value and the certificate, for an
        // objective `scale` times its problem's. Each price is that many of its multiplier,
        // with that sign for an equality's: what a unit more of its target adds to the
        // objective.
        let solved = |solve: Solve, scale: f64| {
            let certified = certify(&solve, named, scale);
            let value = scale * solve.problem.objective.value(&solve.weights);
            let weights: Vec<f64> = solve.weights.iter().copied().collect();
            (weights, value, certified)
        };
        let rebalanced = |rebalanced: Rebalanced, scale: f64| {
            let weights = rebalanced.weights.clone();
            let (value, certified) = rebalanced.certify(named, scale);
            (weights, value, certified)
        };
        let (certified, objective): (_, fn(f64) -> Reported) = match ended {
            // The problem minimizes the utility negated, and with trading terms the utility
            // less its costs and its turnover penalty.
            Solved::Utility(solve) => (solved(*solve, -1.0), Reported::Utility),
            Solved::Rebalanced(ended) => (rebalanced(*ended, -1.0), Reported::Utility),
            // The problem minimizes half the variance, and with trading terms half of any
            // turnover penalty too. A target at an end of its range was solved on the end's
            // face, and is certified as the target's own problem.
            Solved::Variance(solve, end) => {
                let solve = match end {
                    Some(end) => end.restated(*solve),
                    None => *solve,
                };
                (solved(solve, 2.0), Reported::variance)
            }
            Solved::Retargeted(ended) => (rebalanced(*ended, 2.0), Reported::variance),
            // The most expected return at a volatility is certified as what it also is: an
            // optimum of the utility, at the risk aversion that volatility is worth.
            Solved::Volatility(ended) => (ended.certify(named), Reported::ExpectedReturn),
        };
        let (weights, value, certified) = certified;
        let certificate = Certificate {
            objective: objective(value),
            steps,
            warnings: certificate::warnings(data, &self.covariance, certified.several),
            kkt: certified.kkt,
            binding: certified.binding,
        };
        Ok(Solution::certified(data.weights(weights), certificate))
    }
}

/// What [`MeanVariance`]'s problem ends in.
enum Solved {
    /// At a risk aversion, the problem solved for its weights, with what its solver ended
    /// with: its objective is the utility, negated.
    Utility(Box<Solve>),
    /// At a risk aversion with trading terms, the rebalance: its problem's objective is the
    /// utility negated, less its costs and its turnover penalty, but for a constant.
    Rebalanced(Box<Rebalanced>),
    /// At a target return, the least variance's problem, solved: its objective is half the
    /// variance. For a target at an end of its range that's the problem on the end's face,
    /// and this has the target's own.
    Variance(Box<Solve>, Option<Box<AtEnd>>),
    /// At a target return with trading terms, the rebalance: its problem's objective is half
    /// the variance with any turnover penalty, but for a constant.
    Retargeted(Box<Rebalanced>),
    /// At a target volatility, the weights with the most expected return, and what they were
    /// found from.
    Volatility(Box<Volatility>),
}

/// The weights with the most expected return at a volatility, and what they were found from,
/// for a report to certify them by.
struct Volatility {
    /// The weights, as `allocate` returns them.
    weights: Vec<f64>,
    /// The covariance.
    cov: DMatrix<f64>,
    /// The expected returns.
    mu: DVector<f64>,
    /// The bounds as resolved, or `None` long-short.
    bounds: Option<active_set::Bounds>,
    /// The target volatility.
    sigma: f64,
}

impl Volatility {
    /// What a report says of the weights: themselves, the expected return they reach, the
    /// residuals of the optimality conditions, and each constraint that binds with its
    /// shadow price, in return.
    ///
    /// The most return at a volatility is the frontier's portfolio at that return, whose
    /// least-variance problem has a multiplier `λ` on the budget and `ρ` on the return. Divided
    /// by `ρ`, its conditions are those of the utility at a risk aversion of `1/ρ`, so that's
    /// the problem the weights are certified by: a unit more of budget adds `−λ/ρ` of return, a
    /// unit of each limit its own multiplier over `ρ`, and a unit more of volatility `σ/ρ`,
    /// which is where the target volatility binds. There are two other cases:
    ///
    /// - **Short of the target,** the weights are the most return the bounds allow, and
    ///   they're certified as [that linear program's](AtEnd::program) optimum.
    /// - **At the least volatility there is,** `ρ` is 0: one portfolio is left, a unit more
    ///   of volatility adds return without limit, and nothing has a price. The weights are
    ///   certified as the least variance's.
    ///
    /// The frontier's solve is the report's own, so its steps aren't the method's.
    fn certify(self, named: Named<'_>) -> (Vec<f64>, f64, Certified) {
        let Volatility {
            weights,
            cov,
            mu,
            bounds,
            sigma,
        } = self;
        let w = DVector::from_column_slice(&weights);
        let reached = mu.dot(&w);
        // The cap on the volatility, which no problem below has a row for, as a cap on the
        // variance, measured against the terms the variance sums: on a covariance that's
        // singular they cancel, and a variance within their rounding of the target is at it.
        let (variance, target) = (w.dot(&(&cov * &w)), sigma * sigma);
        let size = w.abs().dot(&(cov.abs() * w.abs())) + target;
        let binds = kkt::at_limit(variance, target, size);
        // What the weights are past the cap by, and what they're short of it by where it has
        // a multiplier.
        let capped =
            |kkt: Kkt, pushed: bool| kkt::with_floor(kkt, (-variance, -target), size, pushed);
        let own = || match &bounds {
            Some(bounds) => constraints::bounds::constraints(bounds),
            None => Constraints::none(mu.len()),
        };
        let frontier = match &bounds {
            Some(bounds) => frontier_at(&cov, &mu, bounds, reached),
            None => least_at_target(&cov, &mu, reached).map(|solve| (solve, None)),
        };
        // Each certificate with the cap in its residuals: `pushed` where it has a multiplier.
        let capped = |certified: Certified, pushed: bool| {
            let Certified {
                kkt,
                binding,
                several,
            } = certified;
            Certified {
                kkt: capped(kkt, pushed),
                binding,
                several,
            }
        };
        let certified = match frontier {
            Ok((_, Some(end))) if !binds => capped(certify(&end.program(w), named, -1.0), false),
            Ok((mut solve, end)) if binds => {
                solve.weights.clone_from(&w);
                let solve = match end {
                    Some(end) => end.restated(solve),
                    None => solve,
                };
                let (budget, target) = (
                    solve.multipliers.equalities[0],
                    solve.multipliers.equalities[1],
                );
                // A multiplier on the return that pushes no more than rounding of the budget's
                // is none: the least volatility there is.
                let pushes = target * mu.amax();
                if pushes <= kkt::TOLERANCE * budget.abs().max(pushes) {
                    let mut certified = certify(&solve, named, 2.0);
                    certified.binding.clear();
                    capped(certified, false)
                } else {
                    let aversion = 1.0 / target;
                    let multipliers = Multipliers {
                        equalities: DVector::from_element(1, budget * aversion),
                        rows: &solve.multipliers.rows * aversion,
                        turnover: None,
                    };
                    let solve = Solve {
                        problem: utility(&cov * aversion, &mu, own()),
                        weights: w,
                        multipliers,
                    };
                    let mut certified = certify(&solve, named, -1.0);
                    if binds {
                        // After the budget, where a target goes.
                        let price = sigma * aversion;
                        let target = Binding::new(Constraint::TargetVolatility, price);
                        let after = certified.binding.len().min(1);
                        certified.binding.insert(after, target);
                    }
                    capped(certified, true)
                }
            }
            // Short of the target with no end of a range to be at, or with no frontier to
            // read: every asset is expected to return the same, long-short. Then every
            // portfolio returns it, and the budget's multiplier is that return's.
            _ => {
                let mut constraints = own();
                let multipliers = Multipliers {
                    equalities: DVector::from_element(1, -mu.mean()),
                    rows: DVector::zeros(constraints.rows.a.ncols()),
                    turnover: None,
                };
                constraints.equalities = Equalities::budget(mu.len());
                let objective = crate::problem::Objective::linear(-&mu);
                let solve = Solve {
                    problem: Problem::new(objective, constraints),
                    weights: w,
                    multipliers,
                };
                capped(certify(&solve, named, -1.0), false)
            }
        };
        (weights, reached, certified)
    }
}

/// The frontier's solve at expected return `target` within `bounds`, and for a target at an
/// end of its range the target's own problem, which the solve is of the end's face. It's a
/// report's solve, whose steps aren't its method's.
fn frontier_at(
    cov: &DMatrix<f64>,
    mu: &DVector<f64>,
    bounds: &active_set::Bounds,
    target: f64,
) -> Result<(Solve, Option<AtEnd>), CutupError> {
    let steps = &mut Steps::default();
    let problem = ReturnRange::target_problem(mu, bounds.clone(), target, steps)?;
    let least = variance::least(cov, problem.constraints());
    let (weights, multipliers) = long_only_weights(&least, &problem.bounds, problem.start, steps)?;
    let solve = Solve {
        problem: least,
        weights: DVector::from_vec(weights),
        multipliers,
    };
    Ok((solve, problem.end))
}

impl MeanVariance {
    /// What these settings' problem on `data` ends in, with every solve's steps counted in
    /// `steps`. Its weights are the ones [`allocate`](Allocation::allocate) returns.
    fn ended(&self, data: &Returns, steps: &mut Steps) -> Result<Solved, CutupError> {
        let expected_returns = data.resolve("expected_returns", self.expected_returns.as_ref())?;
        if let (Objective::TargetVolatility(_), Some(setting)) =
            (self.objective, self.trading.first_setting())
        {
            return Err(CutupError::NotSupported {
                setting,
                with: "a target volatility",
            });
        }
        if self.trading.first_setting().is_some() {
            check_objective(self.objective)?;
            let covariance = || data.adjusted_covariance(&self.covariance);
            return match self.objective {
                Objective::RiskAversion(gamma) => {
                    let mu = data.expected_returns(expected_returns.as_ref())?;
                    let q = || Ok(covariance()? * gamma);
                    let bounds = self.bounds.as_ref();
                    let rebalanced =
                        trading::rebalance(data, q, mu, bounds, &self.trading, 2.0, steps)?;
                    Ok(Solved::Rebalanced(Box::new(rebalanced)))
                }
                Objective::TargetVolatility(_) => {
                    unreachable!("a target volatility with trading settings is rejected above")
                }
                // With costs the target is a net return, and at least it; otherwise the
                // expected return, exactly.
                Objective::TargetReturn(target) => {
                    let mu = data.expected_returns(expected_returns.as_ref())?;
                    let cap = self.trading.max_turnover.unwrap_or(f64::INFINITY);
                    let bounds = self.bounds.as_ref();
                    let (target, trading) = ((mu, target), &self.trading);
                    let rebalanced = if self.trading.costs.is_some() {
                        trading::rebalance_to_net_target(
                            data, covariance, target, bounds, trading, cap, steps,
                        )
                    } else {
                        trading::rebalance_to_target(
                            data, covariance, target, bounds, trading, cap, steps,
                        )
                    }?;
                    Ok(Solved::Retargeted(Box::new(rebalanced)))
                }
            };
        }
        self.trading.check(data.labels())?;
        self.solved(data, expected_returns.as_ref(), steps)
    }

    /// The problem these settings pose on `data` without trading terms, solved, with the
    /// solvers' steps counted in `steps`.
    fn solved(
        &self,
        data: &Returns,
        expected_returns: Option<&DVector<f64>>,
        steps: &mut Steps,
    ) -> Result<Solved, CutupError> {
        let (objective, covariance) = (self.objective, &self.covariance);
        match &self.bounds {
            Some(bounds) => {
                data.bounded_mean_variance(objective, expected_returns, covariance, bounds, steps)
            }
            None => data.mean_variance(objective, expected_returns, covariance),
        }
    }
}

impl Returns {
    /// The mean-variance portfolio with short positions allowed, for [`MeanVariance`].
    fn mean_variance(
        &self,
        objective: Objective,
        expected_returns: Option<&DVector<f64>>,
        covariance: &CovarianceConfig,
    ) -> Result<Solved, CutupError> {
        check_objective(objective)?;
        let n = self.cov_matrix.ncols();
        let mu = self.expected_returns(expected_returns)?;

        let cov = self.adjusted_covariance(covariance)?;

        let (weights, sigma) = match objective {
            Objective::RiskAversion(gamma) => {
                // Solved directly, in no steps.
                let problem = utility(cov * gamma, &mu, Constraints::none(n));
                let solved =
                    active_set::solve_equalities(&problem)?.ok_or(CutupError::Unbounded)?;
                return Ok(Solved::Utility(Box::new(Solve {
                    problem,
                    weights: solved.x,
                    multipliers: solved.multipliers,
                })));
            }
            Objective::TargetReturn(target) => {
                let solve = least_at_target(&cov, &mu, target)?;
                return Ok(Solved::Variance(Box::new(solve), None));
            }
            Objective::TargetVolatility(sigma) => (target_volatility(&cov, &mu, sigma)?, sigma),
        };
        Ok(Solved::Volatility(Box::new(Volatility {
            weights: weights.iter().copied().collect(),
            cov,
            mu,
            bounds: None,
            sigma,
        })))
    }

    /// The mean-variance portfolio within `bounds`, for [`MeanVariance`].
    fn bounded_mean_variance(
        &self,
        objective: Objective,
        expected_returns: Option<&DVector<f64>>,
        covariance: &CovarianceConfig,
        bounds: &WeightBounds,
        steps: &mut Steps,
    ) -> Result<Solved, CutupError> {
        check_objective(objective)?;
        let mu = self.expected_returns(expected_returns)?;
        let bounds = bounds.resolve(&self.labels)?;
        let target = match objective {
            Objective::RiskAversion(gamma) => {
                let cov = self.adjusted_covariance(covariance)?;
                let start = feasible_start(&bounds, steps)?;
                let problem = utility(cov * gamma, &mu, constraints::bounds::constraints(&bounds));
                let (weights, multipliers) = long_only_weights(&problem, &bounds, start, steps)?;
                return Ok(Solved::Utility(Box::new(Solve {
                    problem,
                    weights: DVector::from_vec(weights),
                    multipliers,
                })));
            }
            Objective::TargetReturn(target) => target,
            Objective::TargetVolatility(sigma) => {
                let cov = self.adjusted_covariance(covariance)?;
                let weights = bounded_target_volatility(&cov, &mu, &bounds, sigma, steps)?;
                let bounds = Some(bounds);
                return Ok(Solved::Volatility(Box::new(Volatility {
                    weights,
                    cov,
                    mu,
                    bounds,
                    sigma,
                })));
            }
        };
        // An unreachable target is rejected before the covariance is built.
        let problem = ReturnRange::target_problem(&mu, bounds, target, steps)?;
        let cov = self.adjusted_covariance(covariance)?;
        let least = variance::least(&cov, problem.constraints());
        let (weights, multipliers) =
            long_only_weights(&least, &problem.bounds, problem.start, steps)?;
        let solve = Solve {
            problem: least,
            weights: DVector::from_vec(weights),
            multipliers,
        };
        Ok(Solved::Variance(Box::new(solve), problem.end.map(Box::new)))
    }
}

impl Returns {
    /// The efficient frontier: `points` portfolios with the least variance for their
    /// expected return, at returns evenly spaced from the minimum variance portfolio's to the
    /// highest reachable, as PyPortfolioOpt's `efficient_return` at each.
    ///
    /// It uses `method`'s expected returns, covariance adjustments and bounds, and ignores its
    /// objective. The first point is the minimum variance portfolio, as
    /// [`MinVariance`](crate::MinVariance) with the same covariance and bounds finds it, and
    /// each after it is [`MeanVariance::target_return`] at its return:
    ///
    /// * Long-only, or within bounds, the last is the portfolio with the highest expected
    ///   return within the bounds.
    /// * Long-short, the expected return grows without limit, so the frontier stops at the
    ///   highest expected return of any one asset. If the minimum variance portfolio's return
    ///   is already at or above it, the frontier is that one point.
    ///
    /// When the range of returns is within `1e-12` of their size, as when every asset has the
    /// same expected return, the frontier is the single minimum variance portfolio.
    ///
    /// Each point's [expected return](FrontierPoint::expected_return) and
    /// [volatility](FrontierPoint::volatility) are under the method's expected returns and its
    /// adjusted covariance, which can differ from [`Returns::stats`]' sample estimates.
    ///
    /// # Errors
    ///
    /// * [`CutupError::InvalidConfig`] if `points` is less than 2.
    /// * [`CutupError::NotSupported`] if `method` has rebalancing settings.
    /// * [`CutupError::NonFiniteWeight`] if a point's weights aren't finite, as for
    ///   [`Returns::allocate`].
    /// * [`CutupError::NonFiniteCovariance`] if a point's volatility isn't finite, which
    ///   takes weights past about `1e154`.
    /// * [`CutupError::InvalidAssetValue`] for the expected return that's largest in size,
    ///   whichever its sign, if a point's expected return isn't finite, as with expected
    ///   returns near `f64::MAX` held long and short. So every point's numbers are finite.
    /// * Otherwise, the errors [`MeanVariance`] returns for its settings, other than for its
    ///   objective.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MeanVariance, MinVariance, Returns};
    ///
    /// let returns = [
    ///      [ 0.010, -0.020,  0.005],
    ///      [-0.004,  0.015,  0.002],
    ///      [ 0.007,  0.003, -0.006],
    ///      [ 0.002, -0.001,  0.004],
    ///      [-0.003,  0.006,  0.001],
    /// ];
    /// let data = Returns::new(&returns)?;
    /// let expected = [0.004, 0.006, 0.002];
    ///
    /// // The objective is ignored; the expected returns, covariance and bounds are used.
    /// let method = MeanVariance::risk_aversion(1.0).expected_returns(expected);
    /// let frontier = data.frontier(&method, 5)?;
    /// assert_eq!(frontier.len(), 5);
    ///
    /// // From the minimum variance portfolio to all in the asset with the highest return.
    /// assert_eq!(frontier[0].weights(), &data.allocate(&MinVariance::default())?);
    /// assert!((frontier[4].expected_return() - 0.006).abs() < 1e-12);
    ///
    /// // Each step up in return costs more volatility.
    /// for pair in frontier.windows(2) {
    ///     assert!(pair[0].expected_return() < pair[1].expected_return());
    ///     assert!(pair[0].volatility() < pair[1].volatility());
    /// }
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn frontier(
        &self,
        method: &MeanVariance,
        points: usize,
    ) -> Result<Vec<FrontierPoint>, CutupError> {
        if points < 2 {
            return Err(CutupError::InvalidConfig {
                field: "points",
                value: points as f64,
            });
        }
        let expected_returns =
            self.resolve("expected_returns", method.expected_returns.as_ref())?;
        if let Some(setting) = method.trading.first_setting() {
            return Err(CutupError::NotSupported {
                setting,
                with: "a frontier",
            });
        }
        method.trading.check(self.labels())?;
        let mu = self.expected_returns(expected_returns.as_ref())?;
        let bounds = match &method.bounds {
            Some(bounds) => Some(bounds.resolve(&self.labels)?),
            None => None,
        };
        let cov = self.adjusted_covariance(&method.covariance)?;
        // Before any point is solved, so a covariance it can't measure fails first.
        let risk = Risk::new(&cov)?;
        let (minimum, range) = match &bounds {
            Some(bounds) => (
                bounded_min_variance(&cov, bounds, &mut Steps::default())?,
                Some(ReturnRange::new(&mu, bounds, &mut Steps::default())?),
            ),
            None => (min_variance(&cov)?, None),
        };
        let highest = range
            .as_ref()
            .map_or_else(|| mu.max(), ReturnRange::highest);
        let lowest = portfolio_return(&mu, &minimum);
        let highest = highest.max(lowest);
        let mut portfolios = vec![minimum];
        if highest - lowest > 1e-12 * lowest.abs().max(highest.abs()) {
            for k in 1..points {
                // A weighted average, which can't overflow where the difference could.
                let t = k as f64 / (points - 1) as f64;
                let target = lowest * (1.0 - t) + highest * t;
                portfolios.push(match (&bounds, &range) {
                    (Some(bounds), Some(range)) => {
                        let steps = &mut Steps::default();
                        bounded_target_return(&cov, &mu, bounds, range, target, steps)?
                    }
                    _ => target_return(&cov, &mu, target)?,
                });
            }
        }
        portfolios
            .into_iter()
            .map(|w| self.frontier_point(&mu, &risk, &w))
            .collect()
    }

    /// The frontier's point at the weights `w`, or an error if a number of it isn't finite.
    fn frontier_point(
        &self,
        mu: &DVector<f64>,
        risk: &Risk,
        w: &DVector<f64>,
    ) -> Result<FrontierPoint, CutupError> {
        // As `allocate` checks every method's weights.
        if let Some(column) = w.iter().position(|w| !w.is_finite()) {
            return Err(CutupError::NonFiniteWeight {
                column,
                asset: self.labels[column].clone(),
            });
        }
        // A point's numbers are finite, as its weights are: one is read back from its JSON,
        // which has no number for one that isn't. Weights large enough to overflow the return
        // overflow the volatility first, so past that check it's the expected returns that
        // are too large.
        let volatility = risk.volatility(w) * risk.scale;
        if !volatility.is_finite() {
            return Err(CutupError::NonFiniteCovariance);
        }
        let expected_return = portfolio_return(mu, w);
        if !expected_return.is_finite() {
            let column = mu.iamax();
            return Err(CutupError::InvalidAssetValue {
                field: "expected_returns",
                column,
                asset: self.labels[column].clone(),
                value: mu[column],
            });
        }
        Ok(FrontierPoint {
            expected_return,
            volatility,
            weights: self.weights(w.iter().copied().collect()),
        })
    }
}

/// `μᵀw`. Where a term or a partial sum overflows and the sum itself doesn't, as with expected
/// returns near `f64::MAX` held long and short, both are scaled by powers of two first, which
/// is exact, so the result is infinite only where the sum is.
fn portfolio_return(mu: &DVector<f64>, w: &DVector<f64>) -> f64 {
    let direct = mu.dot(w);
    if direct.is_finite() {
        return direct;
    }
    let (a, b) = (binary_exponent(mu.amax()), binary_exponent(w.amax()));
    let scaled: f64 = (mu.iter().zip(w.iter()))
        .map(|(&mu, &w)| pow2_scaled(mu, -a) * pow2_scaled(w, -b))
        .sum();
    pow2_scaled(scaled, a + b)
}

/// A portfolio on the efficient frontier. The weights, expected return and volatility of one
/// from [`Returns::frontier`] are finite.
///
/// # Example
///
/// ```
/// use cutup::{MeanVariance, Returns};
///
/// # let returns = [[0.010, -0.020, 0.005], [-0.004, 0.015, 0.002], [0.007, 0.003, -0.006], [0.002, -0.001, 0.004], [-0.003, 0.006, 0.001]];
/// let data = Returns::new(&returns)?;
///
/// // Under the sample mean and covariance a method uses by default, a point's numbers are
/// // its weights' statistics.
/// for point in data.frontier(&MeanVariance::risk_aversion(1.0), 3)? {
///     let stats = data.stats(point.weights())?;
///     assert!((point.expected_return() - stats.expected_return()).abs() < 1e-12);
///     assert!((point.volatility() - stats.volatility()).abs() < 1e-12);
/// }
/// # Ok::<(), cutup::CutupError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(as = "serde_impl::PointWire"))]
#[non_exhaustive]
pub struct FrontierPoint {
    expected_return: f64,
    volatility: f64,
    weights: Weights,
}

impl FrontierPoint {
    /// The portfolio's expected return, `μᵀw`, under the method's expected returns.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MeanVariance, Returns};
    ///
    /// # let returns = [[0.010, -0.020, 0.005], [-0.004, 0.015, 0.002], [0.007, 0.003, -0.006], [0.002, -0.001, 0.004], [-0.003, 0.006, 0.001]];
    /// let data = Returns::new(&returns)?;
    /// let expected = [0.004, 0.006, 0.002];
    /// let method = MeanVariance::risk_aversion(1.0).expected_returns(expected);
    ///
    /// for point in data.frontier(&method, 3)? {
    ///     let mu_w: f64 = point.weights().iter().zip(expected).map(|(w, m)| w * m).sum();
    ///     assert!((point.expected_return() - mu_w).abs() < 1e-12);
    ///     // Not the sample mean's, which `Returns::stats` uses.
    ///     assert!(point.expected_return() > data.stats(point.weights())?.expected_return());
    /// }
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    #[must_use]
    pub fn expected_return(&self) -> f64 {
        self.expected_return
    }

    /// The portfolio's volatility, `sqrt(wᵀΣw)`, under the method's adjusted covariance.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{CovarianceConfig, MeanVariance, Returns};
    ///
    /// # let returns = [[0.010, -0.020, 0.005], [-0.004, 0.015, 0.002], [0.007, 0.003, -0.006], [0.002, -0.001, 0.004], [-0.003, 0.006, 0.001]];
    /// let data = Returns::new(&returns)?;
    /// let shrunk = CovarianceConfig::default().shrinkage(0.5);
    /// let method = MeanVariance::risk_aversion(1.0).covariance(shrunk.clone());
    ///
    /// for point in data.frontier(&method, 3)? {
    ///     // The volatility under the shrunk covariance, not the sample one.
    ///     let volatility = data.stats_with(point.weights(), &shrunk)?.volatility();
    ///     assert!((point.volatility() - volatility).abs() < 1e-12);
    ///     assert_ne!(point.volatility(), data.stats(point.weights())?.volatility());
    /// }
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    #[must_use]
    pub fn volatility(&self) -> f64 {
        self.volatility
    }

    /// The portfolio's weights.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MeanVariance, Returns};
    ///
    /// # let returns = [[0.010, -0.020, 0.005], [-0.004, 0.015, 0.002], [0.007, 0.003, -0.006], [0.002, -0.001, 0.004], [-0.003, 0.006, 0.001]];
    /// let data = Returns::new(&returns)?.labeled(["A", "B", "C"])?;
    /// let frontier = data.frontier(&MeanVariance::risk_aversion(1.0), 3)?;
    ///
    /// // Labeled as the data is, and fully invested.
    /// let weights = frontier[1].weights();
    /// assert_eq!(weights.labels(), ["A", "B", "C"]);
    /// assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    ///
    /// // The last point, at the highest return, is all in the asset with the highest mean.
    /// assert_eq!(frontier[2].weights().as_slice(), [1.0, 0.0, 0.0]);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    #[must_use]
    pub fn weights(&self) -> &Weights {
        &self.weights
    }
}

/// What a mean-variance optimization trades off, for [`MeanVariance`].
#[derive(Debug, Clone, Copy, PartialEq)]
enum Objective {
    /// Maximize `μᵀw − (γ/2) wᵀΣw` for a risk aversion `γ > 0`.
    RiskAversion(f64),
    /// Minimize `wᵀΣw` subject to an expected portfolio return `μᵀw` equal to this value.
    TargetReturn(f64),
    /// Maximize `μᵀw` subject to a volatility `sqrt(wᵀΣw)` of at most this value.
    TargetVolatility(f64),
}

/// Checks a mean-variance objective's parameter.
fn check_objective(objective: Objective) -> Result<(), CutupError> {
    match objective {
        Objective::RiskAversion(gamma) if !(gamma.is_finite() && gamma > 0.0) => {
            Err(CutupError::InvalidConfig {
                field: "risk_aversion",
                value: gamma,
            })
        }
        Objective::TargetReturn(target) if !target.is_finite() => Err(CutupError::InvalidConfig {
            field: "target_return",
            value: target,
        }),
        Objective::TargetVolatility(sigma) if !(sigma.is_finite() && sigma >= 0.0) => {
            Err(CutupError::InvalidConfig {
                field: "target_volatility",
                value: sigma,
            })
        }
        _ => Ok(()),
    }
}

/// Portfolio volatilities under a covariance, measured in correlation units scaled by the
/// largest volatility, so that neither the volatilities nor their squares overflow or
/// underflow on the way.
struct Risk {
    correlation: DMatrix<f64>,
    volatilities: DVector<f64>,
    /// The largest volatility, which [`Risk::volatilities`] are divided by.
    scale: f64,
}

impl Risk {
    fn new(cov: &DMatrix<f64>) -> Result<Self, CutupError> {
        let (correlation, volatilities) = correlation(cov)?;
        let scale = volatilities.max();
        Ok(Risk {
            correlation,
            volatilities: volatilities / scale,
            scale,
        })
    }

    /// `w` in scaled correlation units, `diag(σ)w / scale`.
    fn units(&self, w: &DVector<f64>) -> DVector<f64> {
        w.component_mul(&self.volatilities)
    }

    /// `xᵀCy` for `x` and `y` in scaled correlation units.
    fn product(&self, x: &DVector<f64>, y: &DVector<f64>) -> f64 {
        x.dot(&(&self.correlation * y))
    }

    /// The volatility of `w`, divided by [`Risk::scale`]. A variance that's NaN, from weights
    /// so large that it overflows both ways, stays NaN rather than reading as 0.
    fn volatility(&self, w: &DVector<f64>) -> f64 {
        let u = self.units(w);
        self.product(&u, &u).clamp(0.0, f64::INFINITY).sqrt()
    }
}

/// How far the volatility `target` is above `floor`, counting a variance within `rounding` of
/// the floor's as at it: `(target² − floor² − rounding) / (target + floor)`, written so that a
/// target far above the floor can't overflow, and never negative.
fn above_floor(target: f64, floor: f64, rounding: f64) -> f64 {
    (target - floor - rounding / (target + floor)).max(0.0)
}

/// How far [`Risk::product`] of `u` with itself can round. The correlations are at most 1, so
/// each of `Cu`'s sums of `n` terms is at most `Σ|uᵢ|`, and so are the dot product's terms
/// divided by `|uᵢ|`: `2n` sums of terms up to `(Σ|uᵢ|)²`.
fn variance_rounding(u: &DVector<f64>) -> f64 {
    let size = u.abs().sum();
    active_set::sum_rounding(2 * u.len(), size * size)
}

/// The minimum variance portfolio's volatility, divided by `risk`'s scale, checked against the
/// target `sigma`, also divided by it: a target below it by more than `1e-12` of it is out of
/// range, and one just below it is moved onto it.
fn volatility_floor(risk: &Risk, w: &DVector<f64>, sigma: f64) -> Result<f64, CutupError> {
    let floor = risk.volatility(w);
    let target = sigma / risk.scale;
    if target < floor * (1.0 - 1e-12) {
        return Err(CutupError::TargetVolatilityOutOfRange {
            target_volatility: sigma,
            minimum: floor * risk.scale,
        });
    }
    Ok(target.max(floor))
}

/// Mean-variance's problem at a risk aversion: minimize `½wᵀQw − μᵀw` over portfolios summing
/// to 1 within `constraints`, `Q` being the covariance times the risk aversion. Its linear term
/// is `−μ`, which the active set negates back.
fn utility(q: DMatrix<f64>, mu: &DVector<f64>, mut constraints: Constraints) -> Problem {
    constraints.equalities = Equalities::budget(mu.len());
    Problem::new(crate::problem::Objective::quadratic(q, -mu), constraints)
}

/// The long-short portfolio with the least variance at expected return `target`.
pub(crate) fn target_return(
    cov: &DMatrix<f64>,
    mu: &DVector<f64>,
    target: f64,
) -> Result<DVector<f64>, CutupError> {
    Ok(least_at_target(cov, mu, target)?.weights)
}

/// [`target_return`]'s problem, solved: directly, in no steps.
fn least_at_target(
    cov: &DMatrix<f64>,
    mu: &DVector<f64>,
    target: f64,
) -> Result<Solve, CutupError> {
    let constraints = Constraints {
        equalities: Equalities::target_return(mu, target),
        ..Constraints::none(cov.ncols())
    };
    let least = variance::least(cov, constraints);
    let solved =
        active_set::solve_equalities(&least)?.ok_or(CutupError::DegenerateExpectedReturns)?;
    Ok(Solve {
        problem: least,
        weights: solved.x,
        multipliers: solved.multipliers,
    })
}

/// The portfolio within `bounds` with the least variance at expected return `target`, `range`
/// being the range of expected returns `mu` and `bounds` build.
fn bounded_target_return(
    cov: &DMatrix<f64>,
    mu: &DVector<f64>,
    bounds: &active_set::Bounds,
    range: &ReturnRange,
    target: f64,
    steps: &mut Steps,
) -> Result<DVector<f64>, CutupError> {
    let problem = range.problem(mu, bounds.clone(), target, steps)?;
    let least = variance::least(cov, problem.constraints());
    let (weights, _) = long_only_weights(&least, &problem.bounds, problem.start, steps)?;
    Ok(DVector::from_vec(weights))
}

/// The long-short portfolio with the highest expected return at a volatility of at most
/// `sigma`, for [`MeanVariance::target_volatility`].
fn target_volatility(
    cov: &DMatrix<f64>,
    mu: &DVector<f64>,
    sigma: f64,
) -> Result<DVector<f64>, CutupError> {
    let n = mu.len();
    let minimum = min_variance(cov)?;
    let risk = Risk::new(cov)?;
    let target = volatility_floor(&risk, &minimum, sigma)?;
    // The direction z adding one unit of expected return with the least variance. Σw₀ is a
    // multiple of 1 and 1ᵀz = 0, so z is uncorrelated with w₀. There's none when every
    // expected return is the same: then w₀ is as good as any portfolio. Its equalities are the
    // formulation's, standing for no constraint of the portfolio's.
    let constraints = Constraints {
        equalities: Equalities {
            e: DMatrix::from_columns(&[DVector::from_element(n, 1.0), mu.clone()]),
            b: DVector::from_vec(vec![0.0, 1.0]),
            origins: vec![Origin::Formulation; 2],
        },
        ..Constraints::none(n)
    };
    let Some(solved) = active_set::solve_equalities(&variance::least(cov, constraints))? else {
        return Ok(minimum);
    };
    let direction = solved.x;
    // A direction with no variance gains expected return for free, without limit.
    let units = direction.component_mul(&risk.volatilities);
    if in_null_space(&risk.correlation, &units)? {
        return Err(CutupError::Unbounded);
    }
    let floor = risk.volatility(&minimum);
    // The step is √(target² − floor²) over the direction's volatility, as two roots so that a
    // target far above the floor can't overflow the product. A variance within rounding of the
    // floor's counts as at it, as long-only: a target an ulp above the floor stepped by the
    // square root of that, and moved the weights by 7e-9.
    let rounding = variance_rounding(&risk.units(&minimum));
    let step = above_floor(target, floor, rounding).sqrt() * (target + floor).sqrt()
        / risk.volatility(&direction);
    Ok(minimum + direction * step)
}

/// Which bound each weight is held at, if any, then which limit each group's total is: the
/// active set of a long-only solution.
///
/// A group's total held at a limit comes back within rounding of it, not on it: it's a sum of
/// its members, and [meeting the budget](within_bounds) moves one weight by what the weights'
/// sum misses 1 by, about `1e-16` whatever the limit's size. So a value within
/// [the budget's rounding](budget_rounding) of a limit counts as at it. Measured against the
/// limit's own size, a total of 0.03 that came back `1.1e-16` over its floor read as free, the
/// bisection below stopped between two portfolios that held different assets, and the step
/// along the line between them left the frontier, by 0.06 in a weight. Compared exactly,
/// rounding hid every lower bound of a solution on wasm, with the same result.
///
/// Read back from weights, which round, this is only where the bisection stops early:
/// [`target_volatility_search`] checks what it finds there against the frontier itself.
fn held(w: &DVector<f64>, bounds: &active_set::Bounds) -> Vec<Option<bool>> {
    let n = w.len();
    let rounding = budget_rounding(n);
    // A group's limit may be infinite, where nothing is held.
    let at = |value: f64, lower: f64, upper: f64| {
        if lower.is_finite() && value <= lower + rounding {
            Some(false)
        } else if upper.is_finite() && value >= upper - rounding {
            Some(true)
        } else {
            None
        }
    };
    let rows = &bounds.rows;
    let totals = rows.a.tr_mul(w);
    (0..n)
        .map(|i| at(w[i], bounds.lower[i], bounds.upper[i]))
        .chain((0..totals.len()).map(|k| at(totals[k], rows.lower[k], rows.upper[k])))
        .collect()
}

/// The long-only portfolio within `bounds` with the highest expected return at a volatility of
/// at most `sigma`, for [`MeanVariance::target_volatility`].
fn bounded_target_volatility(
    cov: &DMatrix<f64>,
    mu: &DVector<f64>,
    bounds: &active_set::Bounds,
    sigma: f64,
    steps: &mut Steps,
) -> Result<Vec<f64>, CutupError> {
    let same = |low: &DVector<f64>, high: &DVector<f64>| same_assets(low, high, bounds);
    Ok(target_volatility_search(cov, mu, bounds, sigma, same, steps)?.0)
}

/// Whether `low` and `high` hold the same assets at the same bounds, and the same groups at the
/// same limits, as [`held`] reads them.
fn same_assets(low: &DVector<f64>, high: &DVector<f64>, bounds: &active_set::Bounds) -> bool {
    held(low, bounds) == held(high, bounds)
}

/// How far above the frontier's variance at its return, as a fraction of it, a portfolio's can
/// be and still count as on the frontier. The two are solved for separately, and their returns
/// agree only to the solver's rounding, which moves the frontier's variance by about `1e-12`
/// of itself. A line between portfolios that hold different assets is above it by the square of
/// how far its weights are off: `1e-9` for weights `3e-5` off.
const ON_FRONTIER: f64 = 1e-9;

/// [`bounded_target_volatility`]'s portfolio, and how many portfolios on the frontier it solved
/// for on the way, given `same_assets`: whether two of them hold the same assets at the same
/// bounds, and the same groups at the same limits.
///
/// The search bisects the frontier's returns between the minimum variance portfolio's and the
/// highest. Between two portfolios that hold the same assets, the frontier is the straight
/// line between them, so it stops there and takes the point on that line at the target. That
/// saves most of the bisection, but `same_assets` reads what's held from weights, which round,
/// and a line between portfolios that hold different assets isn't the frontier. So the point is
/// checked: the frontier's own portfolio at its return has the least variance there, and the
/// point is on the frontier only if its variance is no higher, to [`ON_FRONTIER`] and the
/// rounding of a variance. If it's higher, `same_assets` isn't trusted again, and the bisection
/// carries on from the frontier's portfolio until its ends are an ulp or so apart, where the
/// line between them is as good as either. So the check can cost solves, but never the answer.
fn target_volatility_search(
    cov: &DMatrix<f64>,
    mu: &DVector<f64>,
    bounds: &active_set::Bounds,
    sigma: f64,
    same_assets: impl Fn(&DVector<f64>, &DVector<f64>) -> bool,
    steps: &mut Steps,
) -> Result<(Vec<f64>, usize), CutupError> {
    let minimum = bounded_min_variance(cov, bounds, steps)?;
    let risk = Risk::new(cov)?;
    let target = volatility_floor(&risk, &minimum, sigma)?;
    // Variances within rounding of each other can't be told apart, so one within it of the
    // target's counts as at it. The floor squared misses the minimum's own variance by an ulp,
    // and a step from the minimum by the square root of that moved the weights by 2e-8. On a
    // singular covariance, the least variance is reached all along a face of portfolios whose
    // variances differ only by rounding, and at the floor the answer is the one with the
    // highest return.
    let target_variance = target * target;
    let rounding = variance_rounding(&risk.units(&minimum));
    // From here, the target with that rounding.
    let target = (target_variance + rounding).sqrt();
    // Once, rather than at every target the search below solves at.
    let range = ReturnRange::new(mu, bounds, steps)?;
    let solves = std::cell::Cell::new(0);
    let mut at = |rho: f64| {
        solves.set(solves.get() + 1);
        bounded_target_return(cov, mu, bounds, &range, rho, steps)
    };
    // The variance on the frontier is convex in the target return, and no higher at the
    // minimum variance portfolio's return than the target's, so it's within the target from
    // there up to some return and above it after.
    let highest = range.highest();
    let top = at(highest)?;
    if risk.volatility(&top) <= target {
        return Ok((within_bounds(top.as_slice(), bounds), solves.get()));
    }
    let (mut low, mut high) = ((mu.dot(&minimum), minimum), (highest, top));
    let mut trusted = true;
    loop {
        for _ in 0..200 {
            let width = high.0 - low.0;
            if (trusted && same_assets(&low.1, &high.1))
                || width <= 4.0 * f64::EPSILON * low.0.abs().max(high.0.abs())
            {
                break;
            }
            let middle = low.0 + width / 2.0;
            let w = at(middle)?;
            if risk.volatility(&w) <= target {
                low = (middle, w);
            } else {
                high = (middle, w);
            }
        }
        // With the same assets held, the weights move in a straight line from low to high, and
        // the variance along it, at low + t·d, is at² + 2bt + c. The target's is at the larger
        // root.
        let d = &high.1 - &low.1;
        let (u, v) = (risk.units(&low.1), risk.units(&d));
        let (a, b, c) = (
            risk.product(&v, &v),
            risk.product(&u, &v),
            risk.product(&u, &u),
        );
        // Low is within the target, but for rounding, and a gap within rounding is none.
        let gap = (target_variance - c - rounding).max(0.0);
        #[allow(
            clippy::manual_clamp,
            reason = "f64::max drops a NaN from 0 / 0, which clamp keeps"
        )]
        let t = larger_root(a, b, gap).max(0.0).min(1.0);
        let weights = within_bounds((&low.1 + d * t).as_slice(), bounds);
        if !trusted {
            return Ok((weights, solves.get()));
        }
        // Whether that line was the frontier: see above. The check is one solve more than the
        // search made without it, and that solve failing isn't the search failing: it bisects
        // on from where it was, as when the check fails.
        let point = DVector::from_column_slice(&weights);
        let rho = mu.dot(&point);
        let Ok(frontier) = at(rho) else {
            trusted = false;
            continue;
        };
        let variance = |w: &DVector<f64>| {
            let u = risk.units(w);
            risk.product(&u, &u)
        };
        // To the rounding of a variance too, as the target's is taken above: just over the floor
        // of a singular covariance the two differ by less than they round by, though by more
        // than `ON_FRONTIER` of either.
        if variance(&point) <= variance(&frontier) * (1.0 + ON_FRONTIER) + rounding {
            return Ok((weights, solves.get()));
        }
        trusted = false;
        if risk.volatility(&frontier) <= target {
            low = (rho, frontier);
        } else {
            high = (rho, frontier);
        }
    }
}

/// The larger root `t` of `at² + 2bt = gap`, for `a ≥ 0` and `gap ≥ 0`, in whichever form
/// doesn't subtract nearly equal numbers.
fn larger_root(a: f64, b: f64, gap: f64) -> f64 {
    let root = (b * b + a * gap).sqrt();
    if b >= 0.0 {
        gap / (b + root)
    } else {
        (root - b) / a
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{
        assert_weights_close, factor_returns, full_rank_prices, portfolio_variance,
        rank_one_returns, sample_mean,
    };
    use crate::{Binding, Constraint, MinVariance, Report, Side, Status};
    use nalgebra::{dmatrix, dvector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn test_mean_variance_target_return() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let mu = sample_mean(&allocator);
        let target = mu.mean() * 1.5;
        let weights = allocator
            .allocate(&MeanVariance::target_return(target).allow_short())
            .unwrap();

        let w = DVector::from_column_slice(weights.as_slice());
        assert!((w.sum() - 1.0).abs() < 1e-12);
        assert!((mu.dot(&w) - target).abs() < 1e-12);
    }

    #[test]
    fn test_mean_variance_target_at_min_variance_return_is_min_variance() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let min_variance = allocator
            .allocate(&MinVariance::default().allow_short())
            .unwrap();
        let mu = sample_mean(&allocator);
        let target = mu.dot(&DVector::from_column_slice(min_variance.as_slice()));

        let weights = allocator
            .allocate(&MeanVariance::target_return(target).allow_short())
            .unwrap();
        assert_weights_close(&weights, &min_variance, 1e-9);
    }

    #[test]
    fn test_mean_variance_risk_aversion_first_order_condition() {
        // At the optimum of μᵀw − (γ/2) wᵀΣw subject to 1ᵀw = 1, μ − γΣw is a multiple of 1.
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let gamma = 3.0;
        let weights = allocator
            .allocate(&MeanVariance::risk_aversion(gamma).allow_short())
            .unwrap();

        let w = DVector::from_column_slice(weights.as_slice());
        let gradient = sample_mean(&allocator) - &allocator.cov_matrix * &w * gamma;
        assert!((w.sum() - 1.0).abs() < 1e-12);
        assert!(gradient.max() - gradient.min() < 1e-12);
    }

    #[test]
    fn test_mean_variance_high_risk_aversion_approaches_min_variance() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let weights = allocator
            .allocate(&MeanVariance::risk_aversion(1e9).allow_short())
            .unwrap();
        assert_weights_close(
            &weights,
            &allocator
                .allocate(&MinVariance::default().allow_short())
                .unwrap(),
            1e-6,
        );
    }

    #[test]
    fn test_mean_variance_equal_expected_returns() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let flat = DVector::from_element(3, 0.01);

        // With nothing to choose between on return, risk aversion reduces to minimum variance.
        let mean_variance = MeanVariance::risk_aversion(2.0).expected_returns(flat.as_slice());
        assert_weights_close(
            &allocator.allocate(&mean_variance.allow_short()).unwrap(),
            &allocator
                .allocate(&MinVariance::default().allow_short())
                .unwrap(),
            1e-9,
        );

        // And no portfolio can target any other return.
        let mean_variance = MeanVariance::target_return(0.02).expected_returns(flat.as_slice());
        assert_eq!(
            allocator.allocate(&mean_variance.allow_short()).err(),
            Some(CutupError::DegenerateExpectedReturns)
        );
    }

    #[test]
    fn test_mean_variance_defaults_to_sample_mean() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let default = MeanVariance::risk_aversion(5.0);
        let explicit = default
            .clone()
            .expected_returns(sample_mean(&allocator).as_slice());
        assert_eq!(
            allocator.allocate(&default.allow_short()).unwrap(),
            allocator.allocate(&explicit.allow_short()).unwrap()
        );
    }

    #[test]
    fn test_mean_variance_applies_covariance_config() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let plain = MeanVariance::risk_aversion(5.0);
        let shrunk = plain
            .clone()
            .covariance(CovarianceConfig::default().shrinkage(0.5));
        assert_ne!(
            allocator.allocate(&plain.clone().allow_short()).unwrap(),
            allocator.allocate(&shrunk.allow_short()).unwrap()
        );

        let invalid = plain.covariance(CovarianceConfig::default().shrinkage(2.0));
        assert_eq!(
            allocator.allocate(&invalid.allow_short()).err(),
            Some(CutupError::InvalidConfig {
                field: "shrinkage",
                value: 2.0
            })
        );
    }

    #[test]
    fn test_mean_variance_rejects_invalid_config() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        for gamma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            match allocator.allocate(&MeanVariance::risk_aversion(gamma).allow_short()) {
                Err(CutupError::InvalidConfig { field, .. }) => assert_eq!(field, "risk_aversion"),
                other => panic!("gamma {gamma} gave {other:?}"),
            }
        }
        match allocator.allocate(&MeanVariance::target_return(f64::NAN).allow_short()) {
            Err(CutupError::InvalidConfig { field, .. }) => assert_eq!(field, "target_return"),
            other => panic!("NaN target gave {other:?}"),
        }

        let mean_variance = MeanVariance::target_return(0.01)
            .expected_returns(DVector::from_vec(vec![0.01, f64::NAN, 0.02]).as_slice());
        match allocator.allocate(&mean_variance.allow_short()) {
            Err(CutupError::InvalidAssetValue { field, column, .. }) => {
                assert_eq!((field, column), ("expected_returns", 1))
            }
            other => panic!("NaN expected return gave {other:?}"),
        }

        let mean_variance = MeanVariance::target_return(0.01)
            .expected_returns(DVector::from_vec(vec![0.01, 0.02]).as_slice());
        assert_eq!(
            allocator.allocate(&mean_variance.allow_short()).err(),
            Some(CutupError::DimensionMismatch {
                field: "expected_returns",
                expected: 3,
                actual: 2
            })
        );
    }

    #[test]
    fn test_mean_variance_rejects_zero_variance() {
        let allocator =
            Returns::returns_matrix(dmatrix![0.1, 0.01; 0.1, -0.02; 0.1, 0.03]).unwrap();
        assert_eq!(
            allocator
                .allocate(&MeanVariance::risk_aversion(1.0).allow_short())
                .err(),
            Some(CutupError::ZeroVariance {
                column: 0,
                asset: "0".into()
            })
        );
    }

    #[test]
    fn test_long_only_mean_variance_matches_unconstrained_when_long() {
        // A diagonal covariance and close expected returns keep every unconstrained weight
        // positive, so the constraint is inactive.
        let (s1, s2, s3) = (0.01, 0.02, 0.04);
        let returns = dmatrix![
            s1, s2, s3;
            -s1, s2, -s3;
            s1, -s2, -s3;
            -s1, -s2, s3
        ];
        let allocator = Returns::returns_matrix(returns).unwrap();
        let expected = dvector![0.001, 0.002, 0.003];
        for mean_variance in [
            MeanVariance::risk_aversion(100.0),
            MeanVariance::target_return(0.0015),
        ] {
            let mean_variance = mean_variance.expected_returns(expected.as_slice());
            let unconstrained = allocator
                .allocate(&mean_variance.clone().allow_short())
                .unwrap();
            assert!(unconstrained.iter().all(|&w| w > 0.0), "{unconstrained:?}");
            assert_weights_close(
                &allocator.allocate(&mean_variance).unwrap(),
                &unconstrained,
                1e-12,
            );
        }
    }

    #[test]
    fn test_long_only_mean_variance_at_the_extremes() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let expected = dvector![0.001, 0.003, 0.002];

        // With almost no aversion to risk, everything goes to the highest expected return.
        let mean_variance = MeanVariance::risk_aversion(1e-9).expected_returns(expected.as_slice());
        assert_weights_close(
            &allocator.allocate(&mean_variance).unwrap(),
            &Weights::from(vec![0.0, 1.0, 0.0]),
            1e-12,
        );

        // Only the asset with the highest expected return reaches it.
        let mean_variance =
            MeanVariance::target_return(0.003).expected_returns(expected.as_slice());
        assert_weights_close(
            &allocator.allocate(&mean_variance).unwrap(),
            &Weights::from(vec![0.0, 1.0, 0.0]),
            1e-12,
        );
    }

    #[test]
    fn test_long_only_mean_variance_hits_the_target() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let expected = dvector![0.001, 0.003, 0.002];
        for target in [0.001, 0.0012, 0.0025, 0.0029] {
            let mean_variance =
                MeanVariance::target_return(target).expected_returns(expected.as_slice());
            let weights = allocator.allocate(&mean_variance).unwrap();
            let w = DVector::from_column_slice(weights.as_slice());
            assert!(w.iter().all(|&x| x >= 0.0), "{weights:?}");
            assert!((w.sum() - 1.0).abs() < 1e-12);
            assert!(
                (w.dot(&expected) - target).abs() < 1e-12 * target,
                "{weights:?}"
            );
        }
    }

    #[test]
    fn test_long_only_mean_variance_rejects_unreachable_targets() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let mean_variance = MeanVariance::target_return(0.004)
            .expected_returns(dvector![0.001, 0.003, 0.002].as_slice());
        assert_eq!(
            allocator.allocate(&mean_variance),
            Err(CutupError::TargetReturnOutOfRange {
                target_return: 0.004,
                lowest: 0.001,
                highest: 0.003
            })
        );

        // With equal expected returns, only that return can be targeted, by any portfolio.
        let flat = dvector![0.002, 0.002, 0.002];
        let mean_variance = MeanVariance::target_return(0.001).expected_returns(flat.as_slice());
        assert!(matches!(
            allocator.allocate(&mean_variance),
            Err(CutupError::TargetReturnOutOfRange { .. })
        ));
        let mean_variance = MeanVariance::target_return(0.002).expected_returns(flat.as_slice());
        assert_weights_close(
            &allocator.allocate(&mean_variance).unwrap(),
            &allocator.allocate(&MinVariance::default()).unwrap(),
            1e-12,
        );
    }

    #[test]
    fn test_long_only_mean_variance_target_edge_cases() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();

        // A target a rounding error above the highest expected return is that return.
        let expected = dvector![0.001, 0.003, 0.002];
        let mean_variance = MeanVariance::target_return(0.003 * (1.0 + 4.0 * f64::EPSILON))
            .expected_returns(expected.as_slice());
        assert_weights_close(
            &allocator.allocate(&mean_variance).unwrap(),
            &Weights::from(vec![0.0, 1.0, 0.0]),
            1e-12,
        );

        // highest − lowest overflows here, which mustn't spoil the starting point.
        let expected = dvector![-1e308, 1e308, 0.0];
        let mean_variance =
            MeanVariance::target_return(5e307).expected_returns(expected.as_slice());
        let weights = allocator.allocate(&mean_variance).unwrap();
        let w = DVector::from_column_slice(weights.as_slice());
        assert!(w.iter().all(|&x| x >= 0.0), "{weights:?}");
        assert!(
            (w.dot(&expected) - 5e307).abs() < 1e-12 * 5e307,
            "{weights:?}"
        );

        // An unreachable target is reported before the covariance is checked.
        let returns = dmatrix![0.01, 0.0; -0.02, 0.0; 0.03, 0.0];
        let allocator = Returns::returns_matrix(returns).unwrap();
        let mean_variance = MeanVariance::target_return(1.0);
        assert!(matches!(
            allocator.allocate(&mean_variance),
            Err(CutupError::TargetReturnOutOfRange { .. })
        ));
    }

    #[test]
    fn test_long_only_mean_variance_bounded_on_singular_covariance() {
        // Unconstrained, utility grows without limit (see the next test). Long-only, the
        // weights can't grow, so there is always an optimum.
        let allocator = Returns::returns_matrix(rank_one_returns()).unwrap();
        let mean_variance = MeanVariance::risk_aversion(2.0);
        assert_eq!(
            allocator.allocate(&mean_variance.clone().allow_short()),
            Err(CutupError::Unbounded)
        );
        let weights = allocator.allocate(&mean_variance).unwrap();
        assert!(weights.iter().all(|&w| w >= 0.0), "{weights:?}");
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_long_only_mean_variance_rejects_bad_input() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        assert_eq!(
            allocator.allocate(&MeanVariance::risk_aversion(0.0)),
            Err(CutupError::InvalidConfig {
                field: "risk_aversion",
                value: 0.0
            })
        );
        assert_eq!(
            allocator.allocate(&MeanVariance::target_return(f64::INFINITY)),
            Err(CutupError::InvalidConfig {
                field: "target_return",
                value: f64::INFINITY
            })
        );
        let mean_variance =
            MeanVariance::risk_aversion(1.0).expected_returns(dvector![0.01].as_slice());
        assert_eq!(
            allocator.allocate(&mean_variance),
            Err(CutupError::DimensionMismatch {
                field: "expected_returns",
                expected: 3,
                actual: 1
            })
        );
    }

    #[test]
    fn test_mean_variance_unbounded_on_singular_covariance() {
        // With Σ singular, d = [5, -7, 2] has Σd = 0 and 1ᵀd = 0, but μᵀd ≠ 0 for the sample
        // mean, so utility grows without limit along d.
        let allocator = Returns::returns_matrix(rank_one_returns()).unwrap();
        let mean_variance = MeanVariance::risk_aversion(2.0);
        assert_eq!(
            allocator
                .allocate(&mean_variance.clone().allow_short())
                .err(),
            Some(CutupError::Unbounded)
        );

        let shrunk = mean_variance.covariance(CovarianceConfig::default().shrinkage(0.1));
        assert!(allocator.allocate(&shrunk.allow_short()).is_ok());
    }

    #[test]
    fn test_mean_variance_target_on_singular_covariance() {
        let allocator = Returns::returns_matrix(rank_one_returns()).unwrap();
        let target = 0.004;
        let weights = allocator
            .allocate(&MeanVariance::target_return(target).allow_short())
            .unwrap();

        let w = DVector::from_column_slice(weights.as_slice());
        assert!((w.sum() - 1.0).abs() < 1e-12);
        assert!((sample_mean(&allocator).dot(&w) - target).abs() < 1e-12);
        assert!(portfolio_variance(&allocator, &weights) < 1e-18);
    }

    #[test]
    fn test_long_short_target_is_degenerate_on_one_asset_at_any_scale() {
        // One asset can only be held in full, so only its own return can be targeted. At these
        // scales the KKT check used to overflow and return a weight of about 8.9e172. Found by
        // the `allocate` fuzz target.
        let data = Returns::new_flat(&[-5e122, 2.4064e126], 1).unwrap();
        assert_eq!(
            data.allocate(&MeanVariance::target_return(1.065197824640524e299).allow_short()),
            Err(CutupError::DegenerateExpectedReturns)
        );
    }

    /// Six assets over three periods, from the `allocate` fuzz target. Asset 3 is constant, so
    /// a tiny regularization leaves its variance vastly smaller than the others', near 1e24.
    fn near_zero_variance_data() -> Returns {
        let values: Vec<f64> = [
            5119, 247, -17, -1, -1, -1, -256, -1, 8, -1, -65, -1, -32747, 0, -1, -1, -1, 3838,
        ]
        .iter()
        .map(|&v: &i32| f64::from(v) * 1e8)
        .collect();
        Returns::new_flat(&values, 6).unwrap()
    }

    #[test]
    fn test_long_short_risk_aversion_with_a_near_zero_variance_asset() {
        // At a regularization of 3.9e-308, asset 3's variance is some 1e332 times smaller than
        // the others'. The weights summed to −7.6e75, and then, once that was checked, the
        // solve returned SingularCovariance. Its null-space basis had the entry for asset 3,
        // near 1e-62, wrong in most of its digits, and converting back multiplied that by
        // about 1e50. The answer is the near-riskless asset 3 at every regularization the
        // pseudo-inverse's cutoff ignores. Found by the `allocate` fuzz target.
        let data = near_zero_variance_data();
        for (gamma, epsilon) in [
            (2.574958403566059e207, 3.909151256095177e-308),
            (1.0, 1e-4),
            (1.0, 1e-300),
        ] {
            let mean_variance = MeanVariance::risk_aversion(gamma)
                .allow_short()
                .regularization(epsilon);
            let weights = data.allocate(&mean_variance).unwrap();
            for (i, w) in weights.iter().enumerate() {
                let expected = if i == 3 { 1.0 } else { 0.0 };
                assert!((w - expected).abs() < 1e-9, "{weights:?}");
            }
        }
    }

    #[test]
    fn test_long_short_rebalance_with_a_near_zero_variance_asset() {
        // The same problem rebalanced, with costs or a cap. The optimum without them is the
        // start, and the current weights are, where that optimum can't be computed.
        let mean_variance = MeanVariance::risk_aversion(2.574958403566059e207)
            .allow_short()
            .regularization(3.909151256095177e-308)
            .current_weights(vec![1.0 / 6.0; 6]);
        for rebalance in [
            mean_variance.clone().transaction_costs(1e-3),
            mean_variance.max_turnover(10.0),
        ] {
            let weights = near_zero_variance_data().allocate(&rebalance).unwrap();
            let sum: f64 = weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-9, "{weights:?}");
        }
    }

    #[test]
    fn test_rebalance_to_target_with_a_near_zero_variance_asset() {
        // Rebalancing to a target return checked only the budget, and that only after dividing
        // by the weights' sum. Long-short, the target was missed through the same inaccurate
        // null-space basis; it's now met. Long-only, the budget and the target are parallel to
        // rounding once rescaled, so the target constraint was dropped and the weights earned
        // −1e8. That can't be solved in these units, so it's SingularCovariance.
        let data = near_zero_variance_data();
        let mu = data.expected_returns(None).unwrap();
        let rebalance = |target: f64, epsilon: f64| {
            MeanVariance::target_return(target)
                .regularization(epsilon)
                .current_weights(vec![1.0 / 6.0; 6])
                .max_turnover(10.0)
        };
        for target in [0.0, 1e9] {
            let weights = data
                .allocate(&rebalance(target, 1e-4).allow_short())
                .unwrap();
            let earned: f64 = weights.iter().zip(mu.iter()).map(|(w, m)| w * m).sum();
            let gross: f64 = weights
                .iter()
                .zip(mu.iter())
                .map(|(w, m)| (w * m).abs())
                .sum();
            assert!(
                (earned - target).abs() <= 1e-9 * gross,
                "{weights:?} earns {earned}"
            );
            assert!(matches!(
                data.allocate(&rebalance(target, 1e-100)),
                Err(CutupError::SingularCovariance)
            ));
        }
    }

    #[test]
    fn test_mean_variance_target_equal_to_common_return() {
        // Every fully invested portfolio earns the common return, so the target is met by the
        // minimum variance portfolio.
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let mean_variance = MeanVariance::target_return(0.01)
            .expected_returns(DVector::from_element(3, 0.01).as_slice());
        assert_weights_close(
            &allocator.allocate(&mean_variance.allow_short()).unwrap(),
            &allocator
                .allocate(&MinVariance::default().allow_short())
                .unwrap(),
            1e-9,
        );
    }

    fn volatility(data: &Returns, weights: &Weights) -> f64 {
        portfolio_variance(data, weights).sqrt()
    }

    fn return_of(data: &Returns, weights: &Weights) -> f64 {
        sample_mean(data).dot(&DVector::from_column_slice(weights.as_slice()))
    }

    #[test]
    fn test_target_volatility_long_short_is_mertons_frontier() {
        // With S = Σ⁻¹, A = 1ᵀS1, B = 1ᵀSμ, C = μᵀSμ and D = AC − B², the frontier's variance
        // at return ρ is (Aρ² − 2Bρ + C) / D, so volatility σ is at ρ = B/A + sqrt(D(Aσ² − 1))/A.
        let data = Returns::returns_matrix(factor_returns(5, 40, 7)).unwrap();
        let mu = sample_mean(&data);
        let s = data.cov_matrix.clone().try_inverse().unwrap();
        let ones = DVector::from_element(5, 1.0);
        let (a, b, c) = (
            ones.dot(&(&s * &ones)),
            ones.dot(&(&s * &mu)),
            mu.dot(&(&s * &mu)),
        );
        let d = a * c - b * b;
        let floor = (1.0 / a).sqrt();
        for sigma in [floor, 1.5 * floor, 3.0 * floor] {
            let rho = b / a + (d * (a * sigma * sigma - 1.0)).max(0.0).sqrt() / a;
            let merton = ((c - b * rho) * &s * &ones + (a * rho - b) * &s * &mu) / d;
            let weights = data
                .allocate(&MeanVariance::target_volatility(sigma).allow_short())
                .unwrap();
            assert_weights_close(&weights, &Weights::from(merton.as_slice().to_vec()), 1e-9);
            let got = volatility(&data, &weights);
            assert!((got - sigma).abs() <= 1e-12 * sigma, "{got} vs {sigma}");
        }
    }

    #[test]
    fn test_target_volatility_at_a_singular_floor_has_its_highest_return() {
        // The first two assets are the same, so every split of their weight has the least
        // variance. At the floor, or within rounding below it, the one with the most return
        // holds all of it in the one with the higher mean, whichever that is. Variances within
        // rounding of the floor's count as at it, which lets the weights move off the face by
        // the square root of that rounding: here 3e-8.
        let mut returns = factor_returns(3, 40, 5);
        let first = returns.column(0).into_owned();
        returns.set_column(1, &first);
        let data = Returns::returns_matrix(returns).unwrap();
        let minimum = data.allocate(&MinVariance::default()).unwrap();
        let floor = volatility(&data, &minimum);
        let pair = minimum[0] + minimum[1];
        for (mu, higher) in [([0.002, 0.001, 0.0015], 0), ([0.001, 0.002, 0.0015], 1)] {
            for sigma in [floor, floor * (1.0 - 1e-13)] {
                let weights = data
                    .allocate(&MeanVariance::target_volatility(sigma).expected_returns(mu))
                    .unwrap();
                assert_eq!(weights[1 - higher], 0.0, "{weights:?}");
                assert!((weights[higher] - pair).abs() < 1e-7, "{weights:?}");
                assert!((volatility(&data, &weights) - floor).abs() <= 1e-12 * floor);
            }
        }
    }

    #[test]
    fn test_above_the_floor_is_net_of_the_variance_rounding() {
        // (25 − 1 − 6) / 6 = 5 − 1 − 1.
        assert_eq!(above_floor(5.0, 1.0, 6.0), 3.0);
        // Within the rounding, at the floor.
        assert_eq!(above_floor(1.0, 1.0, 1.0), 0.0);
    }

    #[test]
    fn test_variance_rounding_is_a_few_ulps_of_its_terms() {
        // Σ|uᵢ| = 6, so 2·3 sums of terms up to 36, each rounding by 4ε of them.
        assert_eq!(
            variance_rounding(&dvector![1.0, -2.0, 3.0]),
            864.0 * f64::EPSILON
        );
    }

    #[test]
    fn test_target_volatility_at_its_floor_is_the_minimum() {
        for seed in 1..=8 {
            let data = Returns::returns_matrix(factor_returns(6, 40, seed)).unwrap();
            let minimum = data.allocate(&MinVariance::default()).unwrap();
            let floor = volatility(&data, &minimum);
            // At the floor computed here, which can be an ulp off the solver's by rounding
            // that differs between platforms, and within rounding below it, which is held at
            // the solver's. Squaring the floor back misses the minimum's variance by an ulp
            // about half the time, and stepping by the square root of that moved the weights by
            // 2e-8.
            for sigma in [floor, floor * (1.0 - 1e-13)] {
                let weights = data
                    .allocate(&MeanVariance::target_volatility(sigma))
                    .unwrap();
                assert_weights_close(&weights, &minimum, 1e-12);
            }
        }
    }

    #[test]
    fn test_target_volatility_long_only_is_on_the_frontier() {
        let data = Returns::returns_matrix(factor_returns(6, 40, 11)).unwrap();
        let mu = sample_mean(&data);
        let minimum = data.allocate(&MinVariance::default()).unwrap();
        let floor = volatility(&data, &minimum);
        let top = data
            .allocate(&MeanVariance::target_return(mu.max()))
            .unwrap();
        let ceiling = volatility(&data, &top);
        for fraction in [0.05, 0.3, 0.6, 0.95] {
            let sigma = floor + fraction * (ceiling - floor);
            let weights = data
                .allocate(&MeanVariance::target_volatility(sigma))
                .unwrap();
            assert!(weights.iter().all(|&w| w >= 0.0), "{weights:?}");
            let got = volatility(&data, &weights);
            assert!((got - sigma).abs() <= 1e-12 * sigma, "{got} vs {sigma}");
            // The least variance at its return, and a slightly higher return needs more.
            let rho = return_of(&data, &weights);
            let frontier = data.allocate(&MeanVariance::target_return(rho)).unwrap();
            assert_weights_close(&weights, &frontier, 1e-9);
            let above = data
                .allocate(&MeanVariance::target_return(rho + 1e-6 * (mu.max() - rho)))
                .unwrap();
            assert!(volatility(&data, &above) > sigma);
        }
        // From the top portfolio's volatility up, the limit doesn't bind.
        for sigma in [ceiling, 2.0 * ceiling] {
            let weights = data
                .allocate(&MeanVariance::target_volatility(sigma))
                .unwrap();
            assert_weights_close(&weights, &top, 1e-12);
        }
    }

    #[test]
    fn test_target_volatility_within_bounds() {
        let data = Returns::returns_matrix(factor_returns(6, 40, 11)).unwrap();
        let bounds = WeightBounds::uniform(0.05, 0.3);
        let floor = volatility(
            &data,
            &data
                .allocate(&MinVariance::default().bounds(bounds.clone()))
                .unwrap(),
        );
        let highest = ReturnRange::new(
            &sample_mean(&data),
            &bounds.resolve(data.labels()).unwrap(),
            &mut Steps::default(),
        )
        .unwrap()
        .highest();
        let top = data
            .allocate(&MeanVariance::target_return(highest).bounds(bounds.clone()))
            .unwrap();
        let sigma = (floor + volatility(&data, &top)) / 2.0;
        let weights = data
            .allocate(&MeanVariance::target_volatility(sigma).bounds(bounds.clone()))
            .unwrap();
        // Exactly, since the budget is met within the bounds.
        let within = |w: f64| (0.05..=0.3).contains(&w);
        assert!(weights.iter().all(|&w| within(w)), "{weights:?}");
        let got = volatility(&data, &weights);
        assert!((got - sigma).abs() <= 1e-12 * sigma, "{got} vs {sigma}");
        let rho = return_of(&data, &weights);
        let frontier = data
            .allocate(&MeanVariance::target_return(rho).bounds(bounds))
            .unwrap();
        assert_weights_close(&weights, &frontier, 1e-9);
    }

    #[test]
    fn test_target_volatility_below_the_minimum_is_out_of_range() {
        let data = Returns::returns_matrix(factor_returns(4, 30, 3)).unwrap();
        for method in [
            MeanVariance::target_volatility(0.0),
            MeanVariance::target_volatility(0.0).allow_short(),
        ] {
            let minimum = match method.bounds {
                Some(_) => MinVariance::default(),
                None => MinVariance::default().allow_short(),
            };
            let floor = volatility(&data, &data.allocate(&minimum).unwrap());
            let at = |sigma: f64| {
                let mut method = method.clone();
                method.objective = Objective::TargetVolatility(sigma);
                data.allocate(&method)
            };
            for sigma in [0.0, 0.99 * floor, floor * (1.0 - 2e-12)] {
                match at(sigma) {
                    Err(CutupError::TargetVolatilityOutOfRange {
                        target_volatility,
                        minimum,
                    }) => {
                        assert_eq!(target_volatility, sigma);
                        assert!(
                            (minimum - floor).abs() <= 1e-12 * floor,
                            "{minimum} vs {floor}"
                        );
                    }
                    other => panic!("{sigma}: {other:?}"),
                }
            }
            // Within rounding of the minimum, the minimum variance portfolio.
            let weights = at(floor * (1.0 - 5e-13)).unwrap();
            assert_weights_close(&weights, &data.allocate(&minimum).unwrap(), 1e-9);
        }
    }

    #[test]
    fn test_target_volatility_rejects_bad_settings() {
        let data = Returns::returns_matrix(factor_returns(3, 20, 5)).unwrap();
        for sigma in [-0.01, f64::NAN, f64::INFINITY] {
            for method in [
                MeanVariance::target_volatility(sigma),
                MeanVariance::target_volatility(sigma).allow_short(),
            ] {
                assert!(matches!(
                    data.allocate(&method),
                    Err(CutupError::InvalidConfig {
                        field: "target_volatility",
                        ..
                    })
                ));
            }
        }
        let method = || MeanVariance::target_volatility(0.02).current_weights([0.4, 0.3, 0.3]);
        for (method, setting) in [
            (method().max_turnover(0.2), "max_turnover"),
            (method().turnover_penalty(0.1), "turnover_penalty"),
            (method().transaction_costs(0.001), "transaction_costs"),
        ] {
            assert_eq!(
                data.allocate(&method),
                Err(CutupError::NotSupported {
                    setting,
                    with: "a target volatility"
                })
            );
        }
    }

    #[test]
    fn test_target_volatility_with_equal_or_free_returns() {
        // Every portfolio earns the common return, so the minimum variance one is as good as
        // any, at any volatility above its own.
        let data = Returns::prices_matrix(full_rank_prices()).unwrap();
        let flat = MeanVariance::target_volatility(1.0).expected_returns([0.01; 3]);
        assert_weights_close(
            &data.allocate(&flat.clone().allow_short()).unwrap(),
            &data
                .allocate(&MinVariance::default().allow_short())
                .unwrap(),
            1e-9,
        );
        assert_weights_close(
            &data.allocate(&flat).unwrap(),
            &data.allocate(&MinVariance::default()).unwrap(),
            1e-9,
        );
        // With Σ of rank 1, some change to the weights adds expected return with no variance.
        let rank_one = Returns::returns_matrix(rank_one_returns()).unwrap();
        assert_eq!(
            rank_one.allocate(&MeanVariance::target_volatility(1.0).allow_short()),
            Err(CutupError::Unbounded)
        );
    }

    #[test]
    fn test_target_volatility_far_above_the_returns() {
        let data = Returns::returns_matrix(factor_returns(4, 30, 17)).unwrap();
        let mu = sample_mean(&data);
        // Long-only, the limit doesn't bind, however large.
        let top = data
            .allocate(&MeanVariance::target_return(mu.max()))
            .unwrap();
        assert_weights_close(
            &data
                .allocate(&MeanVariance::target_volatility(f64::MAX))
                .unwrap(),
            &top,
            1e-12,
        );
        // Long-short, the weights grow with it, and the volatility is still σ.
        for sigma in [1e100, 1e150] {
            let weights = data
                .allocate(&MeanVariance::target_volatility(sigma).allow_short())
                .unwrap();
            let got = volatility(&data, &weights);
            assert!((got - sigma).abs() <= 1e-9 * sigma, "{got} vs {sigma}");
        }
    }

    #[test]
    fn test_target_volatility_stays_on_the_frontier_with_floors() {
        // A weight at a floor, or a group's total at one, that came back from meeting the
        // budget 1e-16 off it read as free, the search stopped between two portfolios that
        // held different assets, and the result left the frontier: in these cases of a sweep
        // by 0.001 to 0.06 in a weight. Each is now the frontier's portfolio at its return.
        // The sweep draws every case's data in turn, so the others are drawn and skipped.
        let failed: [(bool, &[usize]); 2] = [(false, &[164, 232, 262]), (true, &[326])];
        for (seed, (grouped, cases)) in (0x1234u64..).zip(failed) {
            let mut state = seed;
            let mut uniform = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 11) as f64 / (1u64 << 53) as f64
            };
            for case in 0..=*cases.last().unwrap() {
                let n = 3 + case % 5;
                let factor: Vec<f64> = (0..40).map(|_| uniform() * 0.04 - 0.02).collect();
                let load: Vec<f64> = (0..n).map(|_| uniform() * 1.5).collect();
                let size: Vec<f64> = (0..n).map(|_| 0.01 + 0.04 * uniform()).collect();
                let rows: Vec<Vec<f64>> = (0..40)
                    .map(|t| {
                        (0..n)
                            .map(|i| load[i] * factor[t] + size[i] * (uniform() - 0.5))
                            .collect()
                    })
                    .collect();
                let mu: Vec<f64> = (0..n).map(|_| 0.0005 + 0.005 * uniform()).collect();
                let bounds = if grouped {
                    WeightBounds::uniform(0.0, 1.0).group([0, 1], 0.02 + 0.06 * uniform(), 1.0)
                } else {
                    WeightBounds::uniform(0.3 / n as f64 * uniform(), 1.0)
                };
                if !cases.contains(&case) {
                    continue;
                }
                let data = Returns::new(&rows).unwrap();
                let method = |method: MeanVariance| {
                    method.expected_returns(mu.clone()).bounds(bounds.clone())
                };
                let frontier = data
                    .frontier(&method(MeanVariance::risk_aversion(1.0)), 2)
                    .unwrap();
                let (low, high) = (
                    volatility(&data, frontier[0].weights()),
                    volatility(&data, frontier[1].weights()),
                );
                for k in 1..6 {
                    let sigma = low + (high - low) * k as f64 / 6.0;
                    let weights = data
                        .allocate(&method(MeanVariance::target_volatility(sigma)))
                        .unwrap();
                    let rho: f64 = weights.iter().zip(&mu).map(|(w, m)| w * m).sum();
                    let on_frontier = data
                        .allocate(&method(MeanVariance::target_return(rho)))
                        .unwrap();
                    assert_weights_close(&weights, &on_frontier, 1e-9);
                }
            }
        }
    }

    #[test]
    fn test_target_volatility_checks_its_line_against_the_frontier() {
        let data = Returns::returns_matrix(factor_returns(6, 40, 11)).unwrap();
        // Long-only with a cap of a half, the frontier turns where assets come in and drop out,
        // so no one line runs its length.
        let bounds = WeightBounds::uniform(0.0, 0.5)
            .resolve(data.labels())
            .unwrap();
        let cov = data
            .adjusted_covariance(&CovarianceConfig::default())
            .unwrap();
        let mu = sample_mean(&data);
        // The volatilities at the frontier's ends, in the covariance's own units.
        let risk = Risk::new(&cov).unwrap();
        let range = ReturnRange::new(&mu, &bounds, &mut Steps::default()).unwrap();
        let steps = &mut Steps::default();
        let top = bounded_target_return(&cov, &mu, &bounds, &range, range.highest(), steps);
        let top = top.unwrap();
        let minimum = bounded_min_variance(&cov, &bounds, steps).unwrap();
        let (floor, ceiling) = (
            risk.volatility(&minimum) * risk.scale,
            risk.volatility(&top) * risk.scale,
        );
        for fraction in [0.2, 0.5, 0.8] {
            let sigma = floor + fraction * (ceiling - floor);
            let search = |same_assets: &dyn Fn(&DVector<f64>, &DVector<f64>) -> bool| {
                let steps = &mut Steps::default();
                target_volatility_search(&cov, &mu, &bounds, sigma, same_assets, steps).unwrap()
            };
            let (weights, solves) = search(&|low, high| same_assets(low, high, &bounds));
            // Reading every pair of portfolios as holding the same assets, the first line is
            // from the minimum variance portfolio to the highest return's, far off the
            // frontier. Its point is checked against the frontier and found above it, and the
            // search bisects to the end instead, to the same portfolio.
            let (misread, bisected) = search(&|_, _| true);
            for (w, m) in weights.iter().zip(&misread) {
                assert!((w - m).abs() < 1e-9, "{weights:?} vs {misread:?}");
            }
            // As it does reading none as the same, which never takes a line to check.
            let (never, all) = search(&|_, _| false);
            for (w, n) in weights.iter().zip(&never) {
                assert!((w - n).abs() < 1e-9, "{weights:?} vs {never:?}");
            }
            // A line that is the frontier passes the check, and saves most of the bisection:
            // about 50 halvings take a return's range down to an ulp of it.
            assert!(solves <= 20, "{solves}");
            assert!(all >= 40 && bisected >= 40, "{all} and {bisected}");
        }
    }

    #[test]
    fn test_target_volatility_check_allows_for_the_rounding_of_a_variance() {
        // More assets than periods, so the covariance is singular, and a target just above its
        // floor is a variance within what a variance rounds by. With a cap of a half, the line's
        // point and the frontier's portfolio at its return differed by a thousandth of that
        // rounding, but by a part in 600 of either variance: the check read the line as off the
        // frontier, and the search bisected to the end, 52 solves for 21.
        let data = Returns::returns_matrix(dmatrix![
             0.010, -0.020,  0.005,  0.012, -0.007,  0.003;
            -0.004,  0.015,  0.002, -0.011,  0.009,  0.001;
             0.007,  0.003, -0.006,  0.004,  0.002, -0.008;
             0.002, -0.001,  0.004, -0.003,  0.006,  0.005
        ])
        .unwrap();
        let cov = data
            .adjusted_covariance(&CovarianceConfig::default())
            .unwrap();
        let mu = sample_mean(&data);
        for cap in [1.0, 0.5, 0.3] {
            let bounds = WeightBounds::uniform(0.0, cap)
                .resolve(data.labels())
                .unwrap();
            let same = |low: &DVector<f64>, high: &DVector<f64>| same_assets(low, high, &bounds);
            let steps = &mut Steps::default();
            let searched = target_volatility_search(&cov, &mu, &bounds, 1e-9, same, steps);
            let (_, solves) = searched.unwrap();
            assert!(solves <= 35, "{cap}: {solves}");
        }
    }

    #[test]
    fn test_target_volatility_helpers() {
        // A floor of exactly 1, so a target exactly 1e-12 below it is the last one allowed.
        let risk = Risk::new(&DMatrix::identity(2, 2)).unwrap();
        let w = DVector::from_vec(vec![1.0, 0.0]);
        let edge = 1.0 * (1.0 - 1e-12);
        assert_eq!(volatility_floor(&risk, &w, edge), Ok(1.0));
        assert!(matches!(
            volatility_floor(&risk, &w, edge - 1e-16),
            Err(CutupError::TargetVolatilityOutOfRange { .. })
        ));

        let bounds = active_set::Bounds::new(
            DVector::from_vec(vec![0.1, 0.1, 0.1]),
            DVector::from_vec(vec![0.5, 0.5, 0.5]),
        );
        let w = DVector::from_vec(vec![0.1, 0.4, 0.5]);
        assert_eq!(held(&w, &bounds), vec![Some(false), None, Some(true)]);
        // Within the budget's rounding of a bound, and an ulp past that.
        let (lower, upper) = (0.1 + budget_rounding(3), 0.5 - budget_rounding(3));
        let w = DVector::from_vec(vec![lower, 0.4, upper]);
        assert_eq!(held(&w, &bounds), vec![Some(false), None, Some(true)]);
        let past =
            |x: f64, up: bool| f64::from_bits(if up { x.to_bits() + 1 } else { x.to_bits() - 1 });
        let w = DVector::from_vec(vec![past(lower, true), 0.4, past(upper, false)]);
        assert_eq!(held(&w, &bounds), vec![None, None, None]);
        // A group's total that came back 1.1e-16 over its floor of 0.03, the first weight
        // having taken what the four's sum missed 1 by: further than 0.03 itself rounds, but at
        // the floor all the same.
        let grouped = WeightBounds::uniform(0.0, 1.0)
            .group([0, 1], 0.03, 1.0)
            .resolve(&["a", "b", "c", "d"].map(String::from))
            .unwrap();
        let w = DVector::from_vec(vec![0.03000000000000011, 0.0, 0.525, 0.445]);
        assert!(w[0] > 0.03 + active_set::sum_rounding(4, 0.03));
        assert_eq!(
            held(&w, &grouped),
            vec![None, Some(false), None, None, Some(false)]
        );

        // at² + 2bt = gap: t = 7 for a = 1, b = −3, gap = 7. With b far larger than the rest,
        // (root − b) / a would cancel to 0, but t is about gap / 2b.
        assert_eq!(larger_root(1.0, -3.0, 7.0), 7.0);
        assert_eq!(larger_root(1.0, 1.0, 3.0), 1.0);
        let t = larger_root(1.0, 1e8, 1.0);
        assert!((t - 5e-9).abs() <= 1e-12 * 5e-9, "{t}");
    }

    #[test]
    fn test_risk_keeps_a_nan_volatility() {
        let correlated = DMatrix::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.9 });
        let risk = Risk::new(&correlated).unwrap();
        // No variance is no volatility.
        assert_eq!(risk.volatility(&DVector::zeros(3)), 0.0);
        // Overflowing to inf + inf − inf is NaN, not 0.
        let huge = DVector::from_vec(vec![1e308, 1e308, -1e308]);
        assert!(risk.volatility(&huge).is_nan());
    }

    #[test]
    fn test_target_volatility_scales_with_the_returns() {
        let returns = factor_returns(5, 40, 13);
        let data = Returns::returns_matrix(returns.clone()).unwrap();
        let floor = volatility(&data, &data.allocate(&MinVariance::default()).unwrap());
        for exponent in [-500, 500] {
            let scale = 2f64.powi(exponent);
            let scaled = Returns::returns_matrix(&returns * scale).unwrap();
            for method in [
                MeanVariance::target_volatility(1.3 * floor),
                MeanVariance::target_volatility(1.3 * floor).allow_short(),
            ] {
                let mut at_scale = method.clone();
                at_scale.objective = Objective::TargetVolatility(1.3 * floor * scale);
                assert_weights_close(
                    &scaled.allocate(&at_scale).unwrap(),
                    &data.allocate(&method).unwrap(),
                    1e-12,
                );
            }
        }
    }

    /// Checks `frontier` against `method`'s minimum variance and target return portfolios, and
    /// each point's return and volatility against its weights.
    fn assert_frontier(data: &Returns, method: &MeanVariance, frontier: &[FrontierPoint]) {
        let minimum = match &method.bounds {
            Some(bounds) => MinVariance::default().bounds(bounds.clone()),
            None => MinVariance::default().allow_short(),
        };
        assert_eq!(
            frontier[0].weights(),
            &data
                .allocate(&minimum.covariance(method.covariance.clone()))
                .unwrap()
        );
        // Under the method's expected returns and covariance.
        let given = data
            .resolve("expected_returns", method.expected_returns.as_ref())
            .unwrap();
        let mu = data.expected_returns(given.as_ref()).unwrap();
        let cov = data.adjusted_covariance(&method.covariance).unwrap();
        for point in frontier {
            let w = DVector::from_column_slice(point.weights().as_slice());
            assert_eq!(point.expected_return(), mu.dot(&w));
            let sigma = w.dot(&(&cov * &w)).sqrt();
            assert!((point.volatility() - sigma).abs() <= 1e-12 * sigma);
        }
        for point in &frontier[1..] {
            let mut target = method.clone();
            target.objective = Objective::TargetReturn(point.expected_return());
            assert_weights_close(point.weights(), &data.allocate(&target).unwrap(), 1e-9);
        }
    }

    #[test]
    fn test_frontier_long_only_runs_from_min_variance_to_the_highest_return() {
        let data = Returns::returns_matrix(factor_returns(6, 40, 11)).unwrap();
        let mu = sample_mean(&data);
        let method = MeanVariance::risk_aversion(1.0);
        let frontier = data.frontier(&method, 6).unwrap();
        assert_eq!(frontier.len(), 6);
        assert_frontier(&data, &method, &frontier);
        assert_eq!(frontier[5].expected_return(), mu.max());
        // Evenly spaced in return, rising in volatility.
        let lowest = frontier[0].expected_return();
        for (k, pair) in frontier.windows(2).enumerate() {
            let step = (mu.max() - lowest) / 5.0;
            let want = lowest + step * (k + 1) as f64;
            assert!((pair[1].expected_return() - want).abs() <= 1e-12 * mu.amax());
            assert!(pair[0].volatility() < pair[1].volatility());
            assert!(pair[1].weights().iter().all(|&w| w >= 0.0));
        }
        // Two points are its ends.
        let ends = data.frontier(&method, 2).unwrap();
        assert_eq!(ends[0], frontier[0]);
        assert_eq!(ends[1].expected_return(), mu.max());
    }

    #[test]
    fn test_frontier_long_short_stops_at_the_highest_asset_return() {
        let data = Returns::returns_matrix(factor_returns(6, 40, 11)).unwrap();
        let mu = sample_mean(&data);
        let method = MeanVariance::target_return(0.0)
            .allow_short()
            .shrinkage(0.2);
        let frontier = data.frontier(&method, 4).unwrap();
        assert_eq!(frontier.len(), 4);
        assert_frontier(&data, &method, &frontier);
        // Under the shrunk covariance, which the sample volatility doesn't use.
        let sample = data.frontier(&MeanVariance::target_return(0.0).allow_short(), 4);
        assert_ne!(sample.unwrap()[0], frontier[0]);
        assert!((frontier[3].expected_return() - mu.max()).abs() <= 4.0 * f64::EPSILON * mu.amax());
        assert!(frontier[3].weights().iter().any(|&w| w < 0.0));
        for pair in frontier.windows(2) {
            assert!(pair[0].volatility() < pair[1].volatility());
        }
    }

    #[test]
    fn test_frontier_within_bounds() {
        let data = Returns::returns_matrix(factor_returns(6, 40, 11)).unwrap();
        let bounds = WeightBounds::uniform(0.05, 0.3);
        let mu = sample_mean(&data);
        let method = MeanVariance::risk_aversion(1.0).bounds(bounds.clone());
        let frontier = data.frontier(&method, 5).unwrap();
        assert_frontier(&data, &method, &frontier);
        let highest = ReturnRange::new(
            &mu,
            &bounds.resolve(data.labels()).unwrap(),
            &mut Steps::default(),
        )
        .unwrap()
        .highest();
        assert!((frontier[4].expected_return() - highest).abs() <= 4.0 * f64::EPSILON * mu.amax());
        for point in &frontier {
            assert!(point.weights().iter().all(|&w| (0.05..=0.3).contains(&w)));
        }
    }

    #[test]
    fn test_frontier_of_one_return_is_one_point() {
        let data = Returns::returns_matrix(factor_returns(4, 30, 5)).unwrap();
        // Every expected return the same, or all 0, so there's nothing to trade volatility for.
        for expected in [[0.01; 4], [0.0; 4]] {
            for method in [
                MeanVariance::risk_aversion(1.0),
                MeanVariance::risk_aversion(1.0).allow_short(),
            ] {
                let method = method.expected_returns(expected);
                let frontier = data.frontier(&method, 5).unwrap();
                assert_eq!(frontier.len(), 1);
                assert_frontier(&data, &method, &frontier);
            }
        }
        // A range of 1e-9 of the returns is enough for a frontier.
        let close =
            MeanVariance::risk_aversion(1.0).expected_returns([0.01, 0.01, 0.01, 0.01 + 1e-11]);
        let frontier = data.frontier(&close, 5).unwrap();
        assert_eq!(frontier.len(), 5);
        // There the target pins the weights only to about ε·max|μ| over the range, far coarser
        // than 1e-9, so it's the returns that are checked: evenly spaced, to that resolution.
        assert_eq!(
            frontier[0].weights(),
            &data.allocate(&MinVariance::default()).unwrap()
        );
        let (lowest, highest) = (frontier[0].expected_return(), 0.01 + 1e-11);
        for (k, point) in frontier.iter().enumerate() {
            let want = lowest + (highest - lowest) * k as f64 / 4.0;
            assert!(
                (point.expected_return() - want).abs() <= 1e-15,
                "{k}: {point:?}"
            );
        }
        // Long-short, the minimum variance portfolio shorts an asset with a negative return
        // to earn more than any asset.
        let data = Returns::new(&[
            [0.010, 0.021, 0.004],
            [-0.008, -0.015, -0.002],
            [0.004, 0.009, 0.006],
            [-0.002, -0.006, -0.003],
            [0.006, 0.011, 0.001],
        ])
        .unwrap();
        let method = MeanVariance::risk_aversion(1.0)
            .expected_returns([0.0, -0.01, 0.0])
            .allow_short();
        let frontier = data.frontier(&method, 3).unwrap();
        assert_eq!(frontier.len(), 1);
        assert!(frontier[0].expected_return() > 0.0);
        // Long-only, it holds none of that asset, so earns 0, as much as any portfolio.
        let long_only = MeanVariance::risk_aversion(1.0).expected_returns([0.0, -0.01, 0.0]);
        let frontier = data.frontier(&long_only, 3).unwrap();
        assert_eq!(frontier.len(), 1);
        assert_eq!(frontier[0].expected_return(), 0.0);
    }

    #[test]
    fn test_frontier_rejects_bad_settings() {
        let data = Returns::returns_matrix(factor_returns(4, 30, 5)).unwrap();
        let method = MeanVariance::risk_aversion(1.0);
        for points in [0, 1] {
            assert_eq!(
                data.frontier(&method, points),
                Err(CutupError::InvalidConfig {
                    field: "points",
                    value: points as f64,
                })
            );
        }
        let rebalance = method.clone().current_weights([0.25; 4]).max_turnover(0.1);
        assert_eq!(
            data.frontier(&rebalance, 3),
            Err(CutupError::NotSupported {
                setting: "max_turnover",
                with: "a frontier",
            })
        );
        // Current weights alone change nothing, but are still checked.
        let current = method.clone().current_weights([0.25; 4]);
        assert_eq!(data.frontier(&current, 3), data.frontier(&method, 3));
        let unbalanced = method.clone().current_weights([0.5; 4]);
        assert!(matches!(
            data.frontier(&unbalanced, 3),
            Err(CutupError::InvalidConfig { .. })
        ));
        // The objective is ignored, even an invalid one.
        assert_eq!(
            data.frontier(&MeanVariance::risk_aversion(f64::NAN), 3),
            data.frontier(&method, 3)
        );
        assert!(matches!(
            data.frontier(&method.clone().expected_returns([0.0; 3]), 3),
            Err(CutupError::DimensionMismatch { .. })
        ));
        let infeasible = method.bounds(WeightBounds::uniform(0.0, 0.2));
        assert!(matches!(
            data.frontier(&infeasible, 3),
            Err(CutupError::InfeasibleBounds { .. })
        ));
    }

    #[test]
    fn test_frontier_scales_with_the_returns() {
        let returns = factor_returns(5, 40, 13);
        let data = Returns::returns_matrix(returns.clone()).unwrap();
        for method in [
            MeanVariance::risk_aversion(1.0),
            MeanVariance::risk_aversion(1.0).allow_short(),
        ] {
            let frontier = data.frontier(&method, 4).unwrap();
            for exponent in [-500, 500] {
                let scale = 2f64.powi(exponent);
                let scaled = Returns::returns_matrix(&returns * scale).unwrap();
                let at_scale = scaled.frontier(&method, 4).unwrap();
                for (got, want) in at_scale.iter().zip(&frontier) {
                    assert_weights_close(got.weights(), want.weights(), 1e-12);
                    let rho = got.expected_return() / scale;
                    assert!(
                        (rho - want.expected_return()).abs()
                            <= 1e-12 * want.expected_return().abs()
                    );
                    let sigma = got.volatility() / scale;
                    assert!((sigma - want.volatility()).abs() <= 1e-12 * want.volatility());
                }
            }
        }
    }

    /// Two assets that move together, the second twice as far, and a third on its own: the
    /// minimum variance portfolio is long the first and short the second.
    fn hedged() -> Returns {
        Returns::returns_matrix(dmatrix![
             0.010,  0.021,  0.003;
            -0.020, -0.041,  0.004;
             0.015,  0.0305, -0.002;
            -0.005, -0.009,  0.001;
             0.020,  0.0395, -0.003;
            -0.010, -0.020,  0.002
        ])
        .unwrap()
    }

    #[test]
    fn test_frontier_return_is_finite_where_only_its_terms_overflow() {
        // Every expected return is the same, near the largest number. Held long and short,
        // the terms of μᵀw overflow, and their sum is that return.
        let data = hedged();
        let method = MeanVariance::risk_aversion(1.0)
            .allow_short()
            .expected_returns([1.7e308; 3]);
        let frontier = data.frontier(&method, 5).unwrap();
        assert_eq!(frontier.len(), 1);
        let weights = frontier[0].weights();
        let terms: f64 = weights.iter().map(|w| 1.7e308 * w).sum();
        assert!(!terms.is_finite(), "{weights:?}");
        let rho = frontier[0].expected_return();
        assert!((rho / 1.7e308 - 1.0).abs() < 1e-12, "{rho}");
        // An ordinary return is the dot product itself, to the bit.
        let (mu, w) = (dvector![0.004, 0.006, 0.002], dvector![0.5, 0.25, 0.25]);
        assert_eq!(portfolio_return(&mu, &w), mu.dot(&w));
        // Scaled, each factor's power of two comes back: the largest number, 1.5 times and
        // less half of itself, is itself to a rounding of the products.
        let (mu, w) = (dvector![f64::MAX, f64::MAX], dvector![1.5, -0.5]);
        let rho = portfolio_return(&mu, &w);
        assert!((rho / f64::MAX - 1.0).abs() < 1e-15, "{rho}");
        // The weights' power of two comes back too: 3 and −2 are scaled by a half.
        let (mu, w) = (dvector![1e308, 1e308], dvector![3.0, -2.0]);
        let rho = portfolio_return(&mu, &w);
        assert!((rho / 1e308 - 1.0).abs() < 1e-15, "{rho}");
        let (mu, w) = (dvector![1e308, -1e308], dvector![1.5, -0.5]);
        assert_eq!(portfolio_return(&mu, &w), f64::INFINITY);
        let (mu, w) = (dvector![-1e308, 1e308], dvector![1.5, -0.5]);
        assert_eq!(portfolio_return(&mu, &w), f64::NEG_INFINITY);
    }

    #[test]
    fn test_frontier_return_that_overflows_is_an_error() {
        // Long the first and short the second, the minimum variance portfolio's return is
        // past the largest number: an error for the largest expected return, not a point
        // with an infinite one.
        let data = hedged();
        let method = MeanVariance::risk_aversion(1.0)
            .allow_short()
            .expected_returns([1.7e308, -1.6e308, 0.0]);
        assert_eq!(
            data.frontier(&method, 5).err(),
            Some(CutupError::InvalidAssetValue {
                field: "expected_returns",
                column: 0,
                asset: "0".into(),
                value: 1.7e308,
            })
        );
        // The largest in size, whichever its sign.
        let method = method.expected_returns([1.6e308, -1.7e308, 0.0]);
        assert_eq!(
            data.frontier(&method, 5).err(),
            Some(CutupError::InvalidAssetValue {
                field: "expected_returns",
                column: 1,
                asset: "1".into(),
                value: -1.7e308,
            })
        );
    }

    #[test]
    fn test_frontier_point_with_a_number_that_isnt_finite_is_an_error() {
        let data = hedged();
        let mu = dvector![0.004, 0.006, 0.002];
        let risk = Risk::new(&data.cov_matrix).unwrap();
        // Ordinary weights are a point with their return and volatility.
        let w = dvector![0.5, 0.25, 0.25];
        let point = data.frontier_point(&mu, &risk, &w).unwrap();
        assert_eq!(point.expected_return(), mu.dot(&w));
        let variance = (w.transpose() * &data.cov_matrix * &w)[(0, 0)];
        assert!((point.volatility() / variance.sqrt() - 1.0).abs() < 1e-12);
        // Weights whose variance overflows have no volatility, whatever their return.
        let w = dvector![1e200, -1e200, 1.0];
        assert_eq!(
            data.frontier_point(&mu, &risk, &w).err(),
            Some(CutupError::NonFiniteCovariance)
        );
        // And a weight that isn't finite is reported as one, before either.
        let w = dvector![0.5, f64::INFINITY, 0.5];
        assert_eq!(
            data.frontier_point(&mu, &risk, &w).err(),
            Some(CutupError::NonFiniteWeight {
                column: 1,
                asset: "1".into(),
            })
        );
    }

    /// Uncorrelated assets A, B and C with variances of `0.0004 / 3`, the same, and four times
    /// it, and expected returns of 0.1, 0.35 and 0.4: at a risk aversion of one over that
    /// variance, the utility is `μᵀw − ½(a² + b² + 4c²)`.
    fn priced() -> (Returns, MeanVariance) {
        let data = Returns::new(&[
            [0.01, 0.01, 0.02],
            [-0.01, 0.01, -0.02],
            [0.01, -0.01, -0.02],
            [-0.01, -0.01, 0.02],
        ])
        .unwrap()
        .labeled(["A", "B", "C"])
        .unwrap();
        let method = MeanVariance::risk_aversion(3.0 / 0.0004).expected_returns([0.1, 0.35, 0.4]);
        (data, method)
    }

    /// A report's weights, its objective's value and the constraints it says bind with their
    /// prices, each to 1e-9, the value and the prices in units of `unit`, once it's found
    /// optimal.
    fn certified(report: &Report, unit: f64) -> (Vec<f64>, f64, Vec<(Constraint, f64)>) {
        assert_eq!(report.status(), Status::Optimal, "{report:?}");
        assert!(report.kkt().unwrap().within_tolerance(), "{report:?}");
        let rounded = |value: f64| (value * 1e9).round() / 1e9;
        let priced = |binding: &Binding| {
            let price = rounded(binding.shadow_price() / unit);
            (binding.constraint().clone(), price)
        };
        (
            report.weights().iter().map(|&w| rounded(w)).collect(),
            rounded(report.objective().unwrap().value() / unit),
            report.binding().iter().map(priced).collect(),
        )
    }

    #[test]
    fn test_a_risk_aversion_reports_its_utility_and_what_the_budget_costs_it() {
        // Each slope of the utility, μᵢ − qᵢwᵢ, is the same −0.2 at (0.3, 0.55, 0.15), which
        // sums to 1: a unit more of budget would take 0.2 off the utility.
        let (data, method) = priced();
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.weights(), &data.allocate(&method).unwrap());
        let utility = |report: &Report| matches!(report.objective(), Some(Reported::Utility(_)));
        assert!(utility(&report), "{report:?}");
        let budget = (Constraint::Budget, -0.2);
        assert_eq!(
            certified(&report, 1.0),
            (vec![0.3, 0.55, 0.15], 0.04125, vec![budget.clone()])
        );
        assert!(report.warnings().is_empty());
        // The active set took the steps there were, and no other solver any.
        let iterations = report.iterations().unwrap();
        assert!(iterations.active_set() > 0, "{iterations:?}");
        assert_eq!(iterations.total(), iterations.active_set());

        // Long-short it's the same portfolio, solved for directly: in no steps at all.
        let short = method.allow_short();
        let report = data.run(&short).report().unwrap();
        assert_eq!(report.weights(), &data.allocate(&short).unwrap());
        assert!(utility(&report), "{report:?}");
        assert_eq!(
            certified(&report, 1.0),
            (vec![0.3, 0.55, 0.15], 0.04125, vec![budget])
        );
        assert_eq!(report.iterations().unwrap().total(), 0);
    }

    #[test]
    fn test_a_limit_is_priced_by_the_utility_that_relaxing_it_adds() {
        let (data, method) = priced();
        let within = |bounds: WeightBounds| {
            let method = method.clone().bounds(bounds);
            let report = data.run(&method).report().unwrap();
            assert_eq!(report.weights(), &data.allocate(&method).unwrap());
            certified(&report, 1.0)
        };
        // B capped at 0.4: A and C share the rest where their slopes are both −0.32, and B's
        // is 0.35 − 0.4, which is 0.27 above that: what a unit more of its cap adds.
        let capped = WeightBounds::default().asset("B", 0.0, 0.4);
        assert_eq!(
            within(capped),
            (
                vec![0.42, 0.4, 0.18],
                0.021,
                vec![(Constraint::Budget, -0.32), (Constraint::upper("B"), 0.27)]
            )
        );
        // C held up to 0.3: the others' slopes are −0.125, and C's is 0.4 − 1.2, which is
        // 0.675 below that: what a unit less of its floor adds.
        let floored = WeightBounds::default().asset("C", 0.3, 1.0);
        assert_eq!(
            within(floored),
            (
                vec![0.225, 0.475, 0.3],
                -0.009375,
                vec![
                    (Constraint::Budget, -0.125),
                    (Constraint::lower("C"), 0.675)
                ]
            )
        );
        // A and B at most a half together: C has the other half, at a slope of −1.6, and
        // theirs are both 0.1 − 0.125, which is 1.575 above that.
        let grouped = WeightBounds::default().named_group("pair", ["A", "B"], 0.0, 0.5);
        assert_eq!(
            within(grouped),
            (
                vec![0.125, 0.375, 0.5],
                -0.234375,
                vec![
                    (Constraint::Budget, -1.6),
                    (Constraint::group_upper("pair"), 1.575)
                ]
            )
        );
    }

    #[test]
    fn test_each_price_is_the_utility_that_relaxing_its_limit_adds() {
        // Five assets with floors and caps and a group over three of them, on a few draws of
        // returns: each limit that binds is relaxed by a little, and the utility rises by the
        // price times that little.
        let step = 1e-7;
        let mut checked = 0;
        for seed in 0..6 {
            let data = Returns::returns_matrix(factor_returns(5, 60, seed)).unwrap();
            let method =
                |floors: [f64; 5], caps: [f64; 5], group: (f64, f64)| {
                    let bounds = WeightBounds::per_asset(floors.to_vec(), caps.to_vec())
                        .named_group("first", [0, 1, 2], group.0, group.1);
                    MeanVariance::risk_aversion(10.0).bounds(bounds)
                };
            let utility = |method: &MeanVariance| {
                let report = data.run(method).report().unwrap();
                assert_eq!(report.status(), Status::Optimal, "{seed}");
                (report.objective().unwrap().value(), report)
            };
            let (floors, caps, group) = ([0.05; 5], [0.3; 5], (0.45, 0.55));
            let (at, report) = utility(&method(floors, caps, group));
            for binding in report.binding() {
                let (mut floors, mut caps, mut group) = (floors, caps, group);
                let column = |asset: &String| asset.parse::<usize>().unwrap();
                match binding.constraint() {
                    // The budget isn't a setting to relax.
                    Constraint::Budget => continue,
                    Constraint::Bound { asset, side } => match side {
                        Side::Lower => floors[column(asset)] -= step,
                        Side::Upper => caps[column(asset)] += step,
                    },
                    Constraint::Group { side, .. } => match side {
                        Side::Lower => group.0 -= step,
                        Side::Upper => group.1 += step,
                    },
                    other => panic!("{other}"),
                }
                let (relaxed, _) = utility(&method(floors, caps, group));
                let added = (relaxed - at) / step;
                let price = binding.shadow_price();
                assert!(price >= 0.0, "{seed}: {binding:?}");
                assert!(
                    (added - price).abs() <= 1e-4 * price + 1e-10,
                    "{seed}: {binding:?} adds {added}"
                );
                checked += 1;
            }
        }
        // Several limits bind on each draw.
        assert!(checked >= 12, "{checked}");
    }

    /// The variance of [`priced`]'s A, which its B has too, and its C four of.
    const UNIT: f64 = 0.0004 / 3.0;

    /// [`priced`]'s data at a target return, with expected returns of 0, 1 and 2. In units
    /// of A's variance, the variance is `a² + b² + 4c²`.
    fn targeted(target: f64) -> (Returns, MeanVariance) {
        let (data, _) = priced();
        let method = MeanVariance::target_return(target).expected_returns([0.0, 1.0, 2.0]);
        (data, method)
    }

    #[test]
    fn test_too_few_periods_are_a_warning_unless_the_covariance_is_given() {
        // Two periods of three assets are too few for a covariance estimated from them,
        // which shrinkage leaves with full rank.
        let data = Returns::returns_matrix(rank_one_returns()).unwrap();
        let methods = [
            MeanVariance::risk_aversion(2.5),
            MeanVariance::risk_aversion(2.5).allow_short(),
            MeanVariance::target_return(0.01),
        ];
        let too_few = || crate::Warning::TooFewPeriods {
            periods: 2,
            assets: 3,
        };
        let given =
            CovarianceConfig::matrix(&[[0.0004, 0.0, 0.0], [0.0, 0.0009, 0.0], [0.0, 0.0, 0.0016]])
                .unwrap();
        for method in methods {
            let report = data.run(&method.clone().shrinkage(0.5)).report().unwrap();
            assert_eq!(report.status(), Status::Optimal, "{report:?}");
            assert_eq!(report.warnings(), [too_few()], "{report:?}");
            // A covariance that's given isn't theirs, so there's nothing to warn of.
            let report = data
                .run(&method.covariance(given.clone()))
                .report()
                .unwrap();
            assert_eq!(report.status(), Status::Optimal, "{report:?}");
            assert_eq!(report.warnings(), [], "{report:?}");
        }
    }

    #[test]
    fn test_a_target_return_reports_its_variance_and_what_the_target_costs_it() {
        // At a return of 1, each slope, a, b and 4c, is the budget's multiplier plus the
        // target's times the asset's return: 2/9 and 1/3 give (2/9, 5/9, 2/9). Twice those
        // are what a unit more of budget and of return add to the variance, 5/9 of A's.
        let (data, method) = targeted(1.0);
        let short = method.clone().allow_short();
        let report = data.run(&short).report().unwrap();
        assert_eq!(report.weights(), &data.allocate(&short).unwrap());
        let variance = |report: &Report| matches!(report.objective(), Some(Reported::Variance(_)));
        assert!(variance(&report), "{report:?}");
        let expected = (
            vec![0.222222222, 0.555555556, 0.222222222],
            0.555555556,
            vec![
                (Constraint::Budget, 0.444444444),
                (Constraint::TargetReturn, 0.666666667),
            ],
        );
        assert_eq!(certified(&report, UNIT), expected);
        // Long-short it's solved for directly: in no steps at all.
        assert_eq!(report.iterations().unwrap().total(), 0);
        // Long-only it's the same portfolio, which the active set steps to.
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.weights(), &data.allocate(&method).unwrap());
        assert!(variance(&report), "{report:?}");
        assert_eq!(certified(&report, UNIT), expected);
        let iterations = report.iterations().unwrap();
        assert!(iterations.active_set() > 0, "{iterations:?}");
        assert_eq!(iterations.total(), iterations.active_set());

        // At 1.5, long-only, A is at its floor, and B and C have a half each, at slopes of
        // 0.5 and 2: −1 for the budget and 1.5 for the target, which leave 1 on A's floor.
        let (data, method) = targeted(1.5);
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.weights(), &data.allocate(&method).unwrap());
        assert_eq!(
            certified(&report, UNIT),
            (
                vec![0.0, 0.5, 0.5],
                1.25,
                vec![
                    (Constraint::Budget, -2.0),
                    (Constraint::TargetReturn, 3.0),
                    (Constraint::lower("A"), 2.0),
                ]
            )
        );
    }

    #[test]
    fn test_a_target_at_an_end_of_its_range_is_priced_from_inside_it() {
        // No asset above 0.6: the most return is the 1.6 of (0, 0.4, 0.6), where the slopes
        // are 0, 0.4 and 2.4. Just below it, the variance falls fastest by moving weight from
        // C to B, by 2 for each unit of return, which is the target's multiplier there. That
        // puts −1.6 on the budget, 1.6 on A's floor and nothing on C's cap.
        let within = |target: f64| {
            let (data, method) = targeted(target);
            let method = method.bounds(WeightBounds::uniform(0.0, 0.6));
            let report = data.run(&method).report().unwrap();
            assert_eq!(report.weights(), &data.allocate(&method).unwrap());
            certified(&report, UNIT)
        };
        assert_eq!(
            within(1.6),
            (
                vec![0.0, 0.4, 0.6],
                1.6,
                vec![
                    (Constraint::Budget, -3.2),
                    (Constraint::TargetReturn, 4.0),
                    (Constraint::lower("A"), 3.2),
                    (Constraint::upper("C"), 0.0),
                ]
            )
        );
        // The least is the 0.4 of (0.6, 0.4, 0), with slopes of 0.6, 0.4 and 0. Just above
        // it, moving weight from B to C takes 0.4 off the variance for each unit of return:
        // a negative multiplier, which puts 0.8 on the budget and −0.2 on A's cap.
        assert_eq!(
            within(0.4),
            (
                vec![0.6, 0.4, 0.0],
                0.52,
                vec![
                    (Constraint::Budget, 1.6),
                    (Constraint::TargetReturn, -0.8),
                    (Constraint::upper("A"), 0.4),
                    (Constraint::lower("C"), 0.0),
                ]
            )
        );
    }

    /// The lowest and highest expected return within `bounds` on `data`, by its sample means.
    fn range(data: &Returns, bounds: &WeightBounds) -> (f64, f64) {
        let mu = sample_mean(data);
        let bounds = bounds.resolve(data.labels()).unwrap();
        let steps = &mut Steps::default();
        let highest = ReturnRange::new(&mu, &bounds, steps).unwrap().highest();
        let lowest = -ReturnRange::new(&-mu, &bounds, steps).unwrap().highest();
        (lowest, highest)
    }

    #[test]
    fn test_a_targets_price_is_the_variance_a_unit_more_of_return_adds() {
        // Five assets between 0.05 and 0.35, on a few draws of returns. Inside the range the
        // target's price is the slope of the least variance against the target, and at each
        // end it's that slope from inside the range.
        for seed in 0..6 {
            let data = Returns::returns_matrix(factor_returns(5, 60, seed)).unwrap();
            let bounds = WeightBounds::uniform(0.05, 0.35);
            let (lowest, highest) = range(&data, &bounds);
            let at = |target: f64| {
                let method = MeanVariance::target_return(target).bounds(bounds.clone());
                let report = data.run(&method).report().unwrap();
                assert_eq!(report.status(), Status::Optimal, "{seed} at {target}");
                let price = report.shadow_price(&Constraint::TargetReturn).unwrap();
                (report.objective().unwrap().value(), price)
            };
            let step = 1e-6 * (highest - lowest);
            let close = |slope: f64, price: f64| (slope - price).abs() <= 1e-3 * price.abs();
            for share in [0.2, 0.5, 0.8] {
                let target = lowest + share * (highest - lowest);
                let (_, price) = at(target);
                let slope = (at(target + step).0 - at(target - step).0) / (2.0 * step);
                assert!(
                    close(slope, price),
                    "{seed} at {share}: {slope} and {price}"
                );
            }
            // Past the top there's no portfolio, so the variance rises to it from below.
            let (top, price) = at(highest);
            let slope = (top - at(highest - step).0) / step;
            assert!(
                price > 0.0 && close(slope, price),
                "{seed}: {slope} and {price}"
            );
            // And falls from the bottom, to where the least variance of all is.
            let (bottom, price) = at(lowest);
            let slope = (at(lowest + step).0 - bottom) / step;
            assert!(
                price < 0.0 && close(slope, price),
                "{seed}: {slope} and {price}"
            );
        }
    }

    #[test]
    fn test_targets_across_a_range_with_groups_are_certified() {
        // Six assets under two groups, where the range's ends and its starts come from the
        // simplex method: at each end and inside, the report is an optimum's, with a price
        // for the target.
        for seed in 0..6 {
            let data = Returns::returns_matrix(factor_returns(6, 60, seed)).unwrap();
            let bounds = WeightBounds::uniform(0.0, 0.5)
                .named_group("first", [0, 1, 2], 0.3, 0.6)
                .group([3, 4], 0.1, 0.5);
            let (lowest, highest) = range(&data, &bounds);
            for share in [0.0, 0.3, 0.7, 1.0] {
                let target = lowest + share * (highest - lowest);
                let method = MeanVariance::target_return(target).bounds(bounds.clone());
                let report = data.run(&method).report().unwrap();
                assert_eq!(report.weights(), &data.allocate(&method).unwrap());
                assert_eq!(
                    report.status(),
                    Status::Optimal,
                    "{seed} at {share}: {report:?}"
                );
                let price = report.shadow_price(&Constraint::TargetReturn).unwrap();
                assert!(price.is_finite(), "{seed} at {share}: {report:?}");
                // The top's is never negative, and the bottom's never positive.
                assert!(share != 1.0 || price >= 0.0, "{seed}: {report:?}");
                assert!(share != 0.0 || price <= 0.0, "{seed}: {report:?}");
                let limits = report.binding().iter().filter(|binding| {
                    !matches!(
                        binding.constraint(),
                        Constraint::Budget | Constraint::TargetReturn
                    )
                });
                for binding in limits {
                    let price = binding.shadow_price();
                    assert!(price >= 0.0 && price.is_finite(), "{seed}: {binding:?}");
                }
                assert!(report.iterations().unwrap().simplex() > 0, "{seed}");
            }
        }
    }

    #[test]
    fn test_costs_and_a_penalty_count_in_the_utility_reported() {
        // From (0.5, 0.35, 0.15), where a unit more of A, B and C adds −0.4, 0 and −0.2 to the
        // utility. At a cost of 0.05 a unit, selling A for B pays until their slopes are 0.1
        // apart, after 0.15 of it, and C's is too near either to trade. The budget's
        // multiplier is each traded slope with its cost: −0.25 + 0.05 and −0.15 − 0.05.
        let (data, method) = priced();
        let rebalance = method.current_weights([0.5, 0.35, 0.15]);
        let certified = |method: &MeanVariance| {
            let report = data.run(method).report().unwrap();
            assert_eq!(report.weights(), &data.allocate(method).unwrap());
            assert!(matches!(report.objective(), Some(Reported::Utility(_))));
            certified(&report, 1.0)
        };
        // The utility is 0.27 of return less 0.23125 of risk and 0.015 of costs.
        let costly = rebalance.clone().transaction_costs(0.05);
        let expected = (
            vec![0.35, 0.5, 0.15],
            0.02375,
            vec![(Constraint::Budget, -0.2)],
        );
        assert_eq!(certified(&costly), expected);
        // Long-short it's the same portfolio, with no bound to hold any of it.
        assert_eq!(certified(&costly.allow_short()), expected);
        // With a penalty of a half instead, each weight's slope less what it's moved is the
        // −0.2 of (0.4, 0.45, 0.15): 0.2575 of return less 0.22625 of risk and 0.01 of penalty.
        assert_eq!(
            certified(&rebalance.clone().turnover_penalty(0.5)),
            (
                vec![0.4, 0.45, 0.15],
                0.02125,
                vec![(Constraint::Budget, -0.2)]
            )
        );
        // At a cost of 0.25 a unit no trade pays, and the weights are the current ones as
        // they are: still an optimum, of 0.2325 of return less 0.23125 of risk.
        let (weights, utility, _) = certified(&rebalance.transaction_costs(0.25));
        assert_eq!((weights, utility), (vec![0.5, 0.35, 0.15], 0.00125));
    }

    #[test]
    fn test_each_price_of_a_rebalance_is_between_what_its_limit_adds_and_takes() {
        // Five assets with floors and caps, a group over three of them, costs, a penalty and
        // a turnover cap from equal weights, on a few draws of returns. Each limit that binds
        // is relaxed by a little, the cap among them, and tightened by as much: its price is
        // no less than the utility a unit of relaxing adds, and no more than what a unit of
        // tightening takes. Where the multipliers are the only ones, all three are the same.
        let step = 1e-7;
        let (mut checked, mut capped, mut exact) = (0, 0, 0);
        for seed in 0..6 {
            let data = Returns::returns_matrix(factor_returns(5, 60, seed)).unwrap();
            let method =
                |floors: [f64; 5], caps: [f64; 5], group: (f64, f64), turnover: f64| {
                    let bounds = WeightBounds::per_asset(floors.to_vec(), caps.to_vec())
                        .named_group("first", [0, 1, 2], group.0, group.1);
                    MeanVariance::risk_aversion(10.0)
                        .bounds(bounds)
                        .current_weights([0.2; 5])
                        .transaction_costs(0.0002)
                        .turnover_penalty(0.001)
                        .max_turnover(turnover)
                };
            let utility = |method: &MeanVariance| {
                let report = data.run(method).report().unwrap();
                assert_eq!(report.status(), Status::Optimal, "{seed}: {report:?}");
                (report.objective().unwrap().value(), report)
            };
            let (floors, caps, group, turnover) = ([0.05; 5], [0.3; 5], (0.45, 0.65), 0.3);
            let (at, report) = utility(&method(floors, caps, group, turnover));
            for binding in report.binding() {
                // The limit moved by `by`: relaxed if that's positive.
                let moved = |by: f64| {
                    let (mut floors, mut caps, mut group) = (floors, caps, group);
                    let mut turnover = turnover;
                    let column = |asset: &String| asset.parse::<usize>().unwrap();
                    match binding.constraint() {
                        Constraint::Bound { asset, side } => match side {
                            Side::Lower => floors[column(asset)] -= by,
                            Side::Upper => caps[column(asset)] += by,
                        },
                        Constraint::Group { side, .. } => match side {
                            Side::Lower => group.0 -= by,
                            Side::Upper => group.1 += by,
                        },
                        Constraint::Turnover => turnover += by,
                        other => panic!("{other}"),
                    }
                    utility(&method(floors, caps, group, turnover)).0
                };
                // The budget isn't a setting to relax.
                if binding.constraint() == &Constraint::Budget {
                    continue;
                }
                let added = (moved(step) - at) / step;
                let taken = (at - moved(-step)) / step;
                let price = binding.shadow_price();
                let rounding = 1e-4 * price + 1e-10;
                assert!(
                    0.0 <= price && added <= price + rounding && price <= taken + rounding,
                    "{seed}: {binding:?} between {added} and {taken}"
                );
                checked += 1;
                capped += usize::from(binding.constraint() == &Constraint::Turnover);
                exact += usize::from(taken - added <= 2.0 * rounding);
            }
        }
        // The cap binds on most draws, and other limits beside it, most of them exactly.
        assert!(capped >= 4 && checked >= 8, "{capped} of {checked}");
        assert!(2 * exact >= checked, "{exact} of {checked}");
    }

    /// The report of a rebalance of [`targeted`]'s assets to a target return, as
    /// [`certified`] reads it in units of A's variance, once its weights are found to be the
    /// ones `allocate` returns, and its objective a variance.
    fn retargeted(method: &MeanVariance) -> (Vec<f64>, f64, Vec<(Constraint, f64)>) {
        let (data, _) = priced();
        let report = data.run(method).report().unwrap();
        assert_eq!(report.weights(), &data.allocate(method).unwrap());
        assert!(matches!(report.objective(), Some(Reported::Variance(_))));
        certified(&report, UNIT)
    }

    #[test]
    fn test_a_rebalance_to_a_target_prices_the_target_and_the_cap() {
        // From (0.2, 0.6, 0.2), which returns the target of 1 already. The budget and the
        // target leave one way to move, a unit into each of A and C for two out of B, and the
        // least variance is 1/45 of that along. A turnover of 0.04 allows 0.01 of it: at
        // (0.21, 0.58, 0.21) the slopes are 0.21, 0.58 and 0.84, and buying costs the cap's
        // multiplier where selling saves it, so 0.0275 on the cap brings them to 0.2375 for
        // the budget and 0.315 for the target.
        let rebalance = targeted(1.0).1.current_weights([0.2, 0.6, 0.2]);
        assert_eq!(
            retargeted(&rebalance.clone().max_turnover(0.04)),
            (
                vec![0.21, 0.58, 0.21],
                0.5569,
                vec![
                    (Constraint::Budget, 0.475),
                    (Constraint::TargetReturn, 0.63),
                    (Constraint::Turnover, 0.055),
                ]
            )
        );
        // With a penalty of A's variance instead, it moves 1/75: the variance is 3129/5625
        // and the penalty 6/5625, and each slope has what it's moved in it.
        assert_eq!(
            retargeted(&rebalance.clone().turnover_penalty(UNIT)),
            (
                vec![0.213333333, 0.573333333, 0.213333333],
                0.557333333,
                vec![
                    (Constraint::Budget, 0.453333333),
                    (Constraint::TargetReturn, 0.64),
                ]
            )
        );
        // A cap of 0 leaves the weights where they are, at slopes of 0.2, 0.6 and 0.8. The
        // budget's 0.25 and the target's 0.3 are 0.05 from each, which is the cap's: a first
        // unit of turnover would save 0.1.
        assert_eq!(
            retargeted(&rebalance.max_turnover(0.0)),
            (
                vec![0.2, 0.6, 0.2],
                0.56,
                vec![
                    (Constraint::Budget, 0.5),
                    (Constraint::TargetReturn, 0.6),
                    (Constraint::Turnover, 0.1),
                ]
            )
        );
    }

    #[test]
    fn test_a_rebalance_to_a_target_at_an_end_of_its_range_is_priced_from_inside_it() {
        // No asset above 0.6, and the most return they allow: (0, 0.4, 0.6), which is the
        // only portfolio there, whatever the current weights and under a cap it's within. As
        // without trading terms, the target's multiplier is the slope from just below it.
        let top = targeted(1.6).1.bounds(WeightBounds::uniform(0.0, 0.6));
        let rebalance = top.current_weights([0.3, 0.3, 0.4]);
        let expected = (
            vec![0.0, 0.4, 0.6],
            1.6,
            vec![
                (Constraint::Budget, -3.2),
                (Constraint::TargetReturn, 4.0),
                (Constraint::lower("A"), 3.2),
                (Constraint::upper("C"), 0.0),
            ],
        );
        assert_eq!(retargeted(&rebalance.clone().max_turnover(2.0)), expected);
        // A cap of exactly what it takes to get there binds too, at a price of its own.
        let (weights, variance, binding) = retargeted(&rebalance.max_turnover(0.6));
        assert_eq!((weights, variance), (expected.0, expected.1));
        let named: Vec<&Constraint> = binding.iter().map(|(constraint, _)| constraint).collect();
        assert!(named.contains(&&Constraint::TargetReturn), "{binding:?}");
        assert!(named.contains(&&Constraint::Turnover), "{binding:?}");
    }

    #[test]
    fn test_a_target_net_of_costs_is_priced_where_it_binds() {
        // A half each in A and C, with none of B allowed, at a cost of a half a unit. Moving
        // t from A to C adds 2t of return and costs t, so a net return of 1.1 takes 0.1. At
        // (0.4, 0, 0.6) the slopes are 0.4 and 2.4, and the target's multiplier of 2 takes
        // its cost off A's and what C nets off C's, which leaves both the budget's −0.6.
        let within = WeightBounds::default().asset("B", 0.0, 0.0);
        let rebalance = |target: f64| {
            let method = targeted(target).1.bounds(within.clone());
            method
                .current_weights([0.5, 0.0, 0.5])
                .transaction_costs(0.5)
        };
        // B's own cap is priced too: a unit of it would let A's weight into B at no net
        // return, which saves 0.8.
        assert_eq!(
            retargeted(&rebalance(1.1)),
            (
                vec![0.4, 0.0, 0.6],
                1.6,
                vec![
                    (Constraint::Budget, -1.2),
                    (Constraint::TargetReturn, 4.0),
                    (Constraint::lower("B"), 0.0),
                    (Constraint::upper("B"), 0.8),
                ]
            )
        );
        // With a penalty of five of A's variance the weights are the same, the only ones that
        // net the target, and what's reported has the penalty's 0.1 in it. The slopes have
        // what each weight moved in them, −0.1 and 2.9, which takes 3 on the target, and
        // leaves B's cap nothing.
        assert_eq!(
            retargeted(&rebalance(1.1).turnover_penalty(5.0 * UNIT)),
            (
                vec![0.4, 0.0, 0.6],
                1.7,
                vec![
                    (Constraint::Budget, -3.2),
                    (Constraint::TargetReturn, 6.0),
                    (Constraint::lower("B"), 0.0),
                    (Constraint::upper("B"), 0.0),
                ]
            )
        );
        // The least variance of all, (0.8, 0, 0.2), nets 0.1 after its costs. A target below
        // that asks nothing of it, and isn't listed.
        assert_eq!(
            retargeted(&rebalance(0.05)),
            (
                vec![0.8, 0.0, 0.2],
                0.8,
                vec![
                    (Constraint::Budget, 1.6),
                    (Constraint::lower("B"), 0.0),
                    (Constraint::upper("B"), 1.6),
                ]
            )
        );
    }

    #[test]
    fn test_a_net_target_with_nothing_to_net_is_still_certified() {
        // No asset is expected to return anything, so the return net of costs is the costs
        // alone, negated, and a target of 0 leaves the current weights untraded. The net
        // return has no terms there, and it's still at its target, with a price.
        let data = priced().0;
        let method = MeanVariance::target_return(0.0)
            .current_weights([0.2, 0.3, 0.5])
            .transaction_costs(0.001);
        for method in [method.clone(), method.allow_short()] {
            let report = data.run(&method).report().unwrap();
            assert_eq!(report.weights(), &data.allocate(&method).unwrap());
            assert_eq!(report.weights().as_slice(), [0.2, 0.3, 0.5]);
            assert_eq!(report.status(), Status::Optimal, "{report:?}");
            let price = report.shadow_price(&Constraint::TargetReturn);
            assert!(price.is_some_and(|price| price > 0.0), "{report:?}");
        }
    }

    #[test]
    fn test_a_net_targets_price_is_between_what_a_unit_of_it_adds_and_saves() {
        // Five assets below a half each, from equal weights, at a cost and under a turnover
        // cap, on a few draws of returns. The target is a net return a third of the way from
        // the current weights' to the highest the bounds allow, which takes trading. Its
        // price is no more than the variance a unit more of target adds, and no less than
        // what a unit less saves.
        let mut exact = 0;
        for seed in 0..6 {
            let data = Returns::returns_matrix(factor_returns(5, 60, seed)).unwrap();
            let bounds = WeightBounds::uniform(0.0, 0.5);
            let held = sample_mean(&data).mean();
            let highest = range(&data, &bounds).1;
            let target = held + (highest - held) / 3.0;
            let at = |target: f64| {
                let method = MeanVariance::target_return(target)
                    .bounds(bounds.clone())
                    .current_weights([0.2; 5])
                    .transaction_costs(0.0002)
                    .max_turnover(0.8);
                let report = data.run(&method).report().unwrap();
                assert_eq!(report.weights(), &data.allocate(&method).unwrap());
                assert_eq!(report.status(), Status::Optimal, "{seed}: {report:?}");
                let price = report.shadow_price(&Constraint::TargetReturn);
                (report.objective().unwrap().value(), price)
            };
            let step = 1e-6 * (highest - held);
            let (variance, price) = at(target);
            let price = price.expect("the target binds");
            let added = (at(target + step).0 - variance) / step;
            let saved = (variance - at(target - step).0) / step;
            let rounding = 1e-3 * price;
            assert!(
                0.0 < price && saved <= price + rounding && price <= added + rounding,
                "{seed}: {price} between {saved} and {added}"
            );
            exact += usize::from(added - saved <= 2.0 * rounding);
        }
        assert!(exact >= 3, "{exact}");
    }

    #[test]
    fn test_a_cap_is_traded_up_to_where_a_trade_adds_no_variance() {
        // Four assets over three periods leave the covariance no variance to set against
        // some trades. Long-short at a risk aversion of 50 and a cost of a tenth of a
        // percent, a multiplier on the turnover either holds such a trade back or leaves it
        // worth making without limit, and the turnover jumps past the cap of 1 between two
        // multipliers. The weights are the ones between that turn over 1. The search used to
        // end at a turnover of 0.61, with a report that wasn't optimal.
        let data = Returns::returns_matrix(factor_returns(4, 3, 0)).unwrap();
        let method = MeanVariance::risk_aversion(50.0)
            .current_weights([0.25; 4])
            .allow_short()
            .transaction_costs(0.001)
            .max_turnover(1.0);
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.weights(), &data.allocate(&method).unwrap());
        let turnover: f64 = report.weights().iter().map(|w| (w - 0.25).abs()).sum();
        assert!((turnover - 1.0).abs() < 1e-14, "{turnover}");
        assert_eq!(report.status(), Status::Optimal, "{report:?}");
        // A penalty on the trades too small to matter gives every multiplier's objective a
        // minimum, and the search nothing to stall on. It ends at the same utility, less
        // what the penalty takes of it, and at the same price for the cap.
        let penalized = data
            .run(&method.clone().turnover_penalty(1e-9))
            .report()
            .unwrap();
        let utility = |report: &Report| report.objective().unwrap().value();
        let lost = utility(&report) - utility(&penalized);
        assert!((0.0..1e-7 * utility(&report)).contains(&lost), "{lost}");
        let price = |report: &Report| report.shadow_price(&Constraint::Turnover).unwrap();
        let apart = (price(&report) - price(&penalized)).abs();
        assert!(apart < 1e-6 * price(&report), "{apart}");
    }

    #[test]
    fn test_a_net_target_is_met_among_the_portfolios_of_no_variance() {
        // Six assets over four periods: long-only, a whole range of portfolios has no
        // variance. The one the solver finds without a target nets less than 0.42 percent
        // of costs, and the most any of them nets is 0.61 percent, so the target is met
        // among them, at no variance and no price, as a target gross of costs is. With any
        // multiplier on the target the search used to end at the one that nets the most,
        // with a report that wasn't optimal.
        let data = Returns::new(&[
            [0.01701, 0.005741, 0.028088, 0.009946, 0.021949, -0.011226],
            [
                -0.000132, -0.010053, -0.001366, 0.001184, 0.016273, 0.004599,
            ],
            [
                -0.028527, 0.010738, -0.034984, 0.023445, -0.002454, 0.012013,
            ],
            [0.00926, 0.014941, -0.009145, -0.00841, 0.015688, -0.005414],
        ])
        .unwrap();
        let (target, cost) = (0.0042, 0.0005);
        let method = MeanVariance::target_return(target)
            .current_weights([1.0 / 6.0; 6])
            .transaction_costs(cost);
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.weights(), &data.allocate(&method).unwrap());
        assert_eq!(report.status(), Status::Optimal, "{report:?}");
        let w = DVector::from_column_slice(report.weights().as_slice());
        let net = sample_mean(&data).dot(&w) - cost * w.add_scalar(-1.0 / 6.0).abs().sum();
        assert!((net - target).abs() < 1e-16, "{net}");
        assert!(
            report.objective().unwrap().value().abs() < 1e-18,
            "{report:?}"
        );
        assert_eq!(report.shadow_price(&Constraint::TargetReturn), Some(0.0));
        // Other portfolios of no variance net as much, and the report says these are one of
        // several.
        assert!(report.warnings().contains(&crate::Warning::NotUnique));
        // Gross of costs, the same target is met the same way.
        let gross = data
            .run(&MeanVariance::target_return(target))
            .report()
            .unwrap();
        let w = DVector::from_column_slice(gross.weights().as_slice());
        assert!((sample_mean(&data).dot(&w) - target).abs() < 1e-16);
        assert!(
            gross.objective().unwrap().value().abs() < 1e-18,
            "{gross:?}"
        );
    }

    #[test]
    fn test_a_net_target_never_ends_at_weights_that_ran_off() {
        // Sixteen assets over ten periods, long-short: some trade adds return net of its
        // cost and no variance, so with any multiplier on the target the objective has no
        // minimum. Where the solver says so, that's the error. Where its rounding ends such
        // a solve instead, it's at weights of 1e8, which the search used to return. The
        // least variance without the target nets less than it, and the weights are the
        // ones on the way from those to the far ones that net it: no variance, and the
        // largest of them 2.
        let data = Returns::returns_matrix(factor_returns(16, 10, 6)).unwrap();
        let (target, cost) = (0.002, 0.001);
        let method = MeanVariance::target_return(target)
            .current_weights([0.0625; 16])
            .allow_short()
            .transaction_costs(cost);
        match data.run(&method).report() {
            Err(error) => assert_eq!(error, CutupError::Unbounded),
            Ok(report) => {
                assert_eq!(report.weights(), &data.allocate(&method).unwrap());
                assert_eq!(report.status(), Status::Optimal, "{report:?}");
                let w = DVector::from_column_slice(report.weights().as_slice());
                assert!(w.amax() < 3.0, "{w:?}");
                let net = sample_mean(&data).dot(&w) - cost * w.add_scalar(-0.0625).abs().sum();
                assert!((net - target).abs() < 1e-15, "{net}");
                assert!(
                    report.objective().unwrap().value().abs() < 1e-15,
                    "{report:?}"
                );
                assert_eq!(report.shadow_price(&Constraint::TargetReturn), Some(0.0));
            }
        }
    }

    /// The report of [`priced`]'s assets at a target volatility, with expected returns of 0,
    /// 1 and 2, as [`certified`] reads it: the weights, the expected return and what binds.
    fn at_volatility(
        sigma: f64,
        settings: impl Fn(MeanVariance) -> MeanVariance,
    ) -> (Vec<f64>, f64, Vec<(Constraint, f64)>) {
        let (data, _) = priced();
        let method = MeanVariance::target_volatility(sigma).expected_returns([0.0, 1.0, 2.0]);
        let method = settings(method);
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.weights(), &data.allocate(&method).unwrap());
        assert!(matches!(
            report.objective(),
            Some(Reported::ExpectedReturn(_))
        ));
        certified(&report, 1.0)
    }

    #[test]
    fn test_a_target_volatility_reports_its_return_and_what_the_volatility_is_worth() {
        // A variance of 1.25 of A's is the frontier's at a return of 1.5, with a half each in
        // B and C. There the least variance has −1 on the budget, 1.5 on the return and 1 on
        // A's floor, in A's variance. Over the return's, a unit of budget adds 2/3 of return,
        // a unit off A's floor 2/3, and a unit of volatility σ over 1.5 of A's variance.
        let sigma = (1.25 * UNIT).sqrt();
        let (weights, reached, binding) = at_volatility(sigma, |method| method);
        assert_eq!((weights, reached), (vec![0.0, 0.5, 0.5], 1.5));
        let [budget, volatility, floor] = &binding[..] else {
            panic!("{binding:?}");
        };
        assert_eq!(budget, &(Constraint::Budget, 0.666666667));
        assert_eq!(floor, &(Constraint::lower("A"), 0.666666667));
        assert_eq!(volatility.0, Constraint::TargetVolatility);
        let worth = sigma / (1.5 * UNIT);
        assert!((volatility.1 - worth).abs() < 1e-6 * worth, "{binding:?}");

        // Long-short, a variance of 5/9 of A's is the frontier's at a return of 1, with 2/9
        // on the budget and 1/3 on the return.
        let sigma = (5.0 / 9.0 * UNIT).sqrt();
        let (weights, reached, binding) = at_volatility(sigma, MeanVariance::allow_short);
        assert_eq!(
            (weights, reached),
            (vec![0.222222222, 0.555555556, 0.222222222], 1.0)
        );
        let [budget, volatility] = &binding[..] else {
            panic!("{binding:?}");
        };
        assert_eq!(budget, &(Constraint::Budget, -0.666666667));
        assert_eq!(volatility.0, Constraint::TargetVolatility);
        let worth = sigma / (UNIT / 3.0);
        assert!((volatility.1 - worth).abs() < 1e-6 * worth, "{binding:?}");

        // A hundredth of return above the least variance's 2/3, the return's multiplier is a
        // hundredth of A's variance, a twentieth of the budget's: small, and still what the
        // volatility is priced by.
        let variance = 0.985 / 2.25 + 0.01 * (2.0 / 3.0 + 0.01);
        let near = at_volatility((variance * UNIT).sqrt(), MeanVariance::allow_short);
        assert_eq!(near.1, 0.676666667);
        assert_eq!(near.2[1].0, Constraint::TargetVolatility);
        // And with returns of a trillion times as much, the same portfolio has a multiplier
        // a trillionth of the size, which pushes as hard: it's the return it's a multiplier of.
        let scaled = |method: MeanVariance| method.expected_returns([0.0, 1e12, 2e12]);
        let (weights, reached, binding) = at_volatility((1.25 * UNIT).sqrt(), scaled);
        assert_eq!(weights, [0.0, 0.5, 0.5]);
        assert!((reached / 1.5e12 - 1.0).abs() < 1e-12, "{reached}");
        assert_eq!(binding[1].0, Constraint::TargetVolatility);
        // On the data's returns at a millionth of their size, a variance is 1e-16, and it's
        // still at its target within the rounding of the terms it sums, and no nearer: the
        // same portfolio, held by the volatility.
        let rows = [
            [0.01, 0.01, 0.02],
            [-0.01, 0.01, -0.02],
            [0.01, -0.01, -0.02],
            [-0.01, -0.01, 0.02],
        ];
        let small = Returns::new(&rows.map(|row| row.map(|r| r * 1e-6))).unwrap();
        let small = small.labeled(["A", "B", "C"]).unwrap();
        let method = MeanVariance::target_volatility((1.25 * UNIT).sqrt() * 1e-6)
            .expected_returns([0.0, 1.0, 2.0]);
        let (weights, reached, binding) = certified(&small.run(&method).report().unwrap(), 1.0);
        assert_eq!((weights, reached), (vec![0.0, 0.5, 0.5], 1.5));
        assert_eq!(binding[1].0, Constraint::TargetVolatility);
    }

    #[test]
    fn test_a_target_volatility_that_doesnt_bind_is_the_most_return_there_is() {
        // Above C's own volatility, all of it is in C, which returns 2: what a unit more of
        // budget would add. A unit off A's floor would add the 2 between their returns, and
        // off B's the 1. The volatility isn't what holds the weights, and isn't listed.
        assert_eq!(
            at_volatility(0.05, |method| method),
            (
                vec![0.0, 0.0, 1.0],
                2.0,
                vec![
                    (Constraint::Budget, 2.0),
                    (Constraint::lower("A"), 2.0),
                    (Constraint::lower("B"), 1.0),
                ]
            )
        );
        // With B returning 1.8, more than the three do on average, the prices are still the
        // program's own: C's 2 for the budget, and the 0.2 between them for B's floor.
        let near = |method: MeanVariance| method.expected_returns([0.0, 1.8, 2.0]);
        assert_eq!(
            at_volatility(0.05, near),
            (
                vec![0.0, 0.0, 1.0],
                2.0,
                vec![
                    (Constraint::Budget, 2.0),
                    (Constraint::lower("A"), 2.0),
                    (Constraint::lower("B"), 0.2),
                ]
            )
        );
        // With the same return expected of every asset, no portfolio returns more than
        // another: the least variance's is as good as any, and a unit of budget adds that
        // return, long-only and long-short.
        // At C's own volatility exactly, the same weights are held by the volatility too,
        // which then has a price.
        let (weights, reached, binding) = at_volatility((4.0 * UNIT).sqrt(), |method| method);
        assert_eq!((weights, reached), (vec![0.0, 0.0, 1.0], 2.0));
        let volatility = binding
            .iter()
            .find(|(constraint, _)| constraint == &Constraint::TargetVolatility);
        assert!(
            volatility.is_some_and(|(_, price)| *price > 0.0),
            "{binding:?}"
        );
        let flat = |method: MeanVariance| method.expected_returns([0.01; 3]);
        let expected = (
            vec![0.444444444, 0.444444444, 0.111111111],
            0.01,
            vec![(Constraint::Budget, 0.01)],
        );
        assert_eq!(at_volatility(0.05, flat), expected);
        assert_eq!(
            at_volatility(0.05, |method| flat(method).allow_short()),
            expected
        );
    }

    #[test]
    fn test_the_least_volatility_there_is_has_nothing_to_price() {
        // The least variance is 4/9 of A's, at (4/9, 4/9, 1/9), which returns 2/3. A target
        // at its volatility leaves that one portfolio, where a unit more of volatility would
        // add return without limit: it's certified as the least variance's, with no prices.
        let sigma = (4.0 / 9.0 * UNIT).sqrt();
        for settings in [|method| method, MeanVariance::allow_short] {
            assert_eq!(
                at_volatility(sigma, settings),
                (
                    vec![0.444444444, 0.444444444, 0.111111111],
                    0.666666667,
                    vec![]
                )
            );
        }
    }

    #[test]
    fn test_a_target_volatilitys_prices_are_between_what_relaxing_adds_and_tightening_takes() {
        // Five assets with floors, caps and a group, on a few draws of returns, at a
        // volatility between the least there is and the most return's. It and each limit that
        // binds are relaxed by a little and tightened by as much: each price is no less than
        // the return a unit of relaxing adds, and no more than what a unit of tightening takes.
        let (mut checked, mut exact, mut grouped) = (0, 0, 0);
        for seed in 0..6 {
            let data = Returns::returns_matrix(factor_returns(5, 60, seed)).unwrap();
            let method =
                |sigma: f64, floors: [f64; 5], caps: [f64; 5], group: (f64, f64)| {
                    let bounds = WeightBounds::per_asset(floors.to_vec(), caps.to_vec())
                        .named_group("first", [0, 1, 2], group.0, group.1);
                    MeanVariance::target_volatility(sigma).bounds(bounds)
                };
            let (floors, caps, group) = ([0.05; 5], [0.35; 5], (0.3, 0.7));
            // Halfway between the least volatility and that of the most return, which a
            // target far above either leaves.
            let volatility = |method: &dyn Allocation| {
                portfolio_variance(&data, &data.allocate(method).unwrap()).sqrt()
            };
            let bounds = WeightBounds::per_asset(floors.to_vec(), caps.to_vec()).named_group(
                "first",
                [0, 1, 2],
                group.0,
                group.1,
            );
            let least = volatility(&MinVariance::default().bounds(bounds));
            let most = volatility(&method(1.0, floors, caps, group));
            let sigma = (least + most) / 2.0;
            let reached = |method: &MeanVariance| {
                let report = data.run(method).report().unwrap();
                assert_eq!(report.status(), Status::Optimal, "{seed}: {report:?}");
                (report.objective().unwrap().value(), report)
            };
            let (at, report) = reached(&method(sigma, floors, caps, group));
            for binding in report.binding() {
                // The limit moved by `by`: relaxed if that's positive.
                let moved = |by: f64| {
                    let (mut sigma, mut floors, mut caps, mut group) = (sigma, floors, caps, group);
                    let column = |asset: &String| asset.parse::<usize>().unwrap();
                    match binding.constraint() {
                        Constraint::TargetVolatility => sigma += by,
                        Constraint::Bound { asset, side } => match side {
                            Side::Lower => floors[column(asset)] -= by,
                            Side::Upper => caps[column(asset)] += by,
                        },
                        Constraint::Group { side, .. } => match side {
                            Side::Lower => group.0 -= by,
                            Side::Upper => group.1 += by,
                        },
                        other => panic!("{other}"),
                    }
                    reached(&method(sigma, floors, caps, group)).0
                };
                // The budget isn't a setting to relax.
                if binding.constraint() == &Constraint::Budget {
                    continue;
                }
                let volatility = binding.constraint() == &Constraint::TargetVolatility;
                let step = if volatility { 1e-6 * sigma } else { 1e-7 };
                let added = (moved(step) - at) / step;
                let taken = (at - moved(-step)) / step;
                let price = binding.shadow_price();
                let rounding = 1e-3 * price + 1e-10;
                assert!(
                    0.0 <= price && added <= price + rounding && price <= taken + rounding,
                    "{seed}: {binding:?} between {added} and {taken}"
                );
                checked += 1;
                exact += usize::from(taken - added <= 2.0 * rounding);
                grouped += usize::from(matches!(binding.constraint(), Constraint::Group { .. }));
            }
            // The volatility binds on every draw.
            let price = report.shadow_price(&Constraint::TargetVolatility);
            assert!(price.is_some_and(|price| price > 0.0), "{seed}: {report:?}");
        }
        assert!(
            checked >= 12 && 2 * exact >= checked,
            "{exact} of {checked}"
        );
        // And the group on some, whose multiplier is the frontier's over the return's too.
        assert!(grouped >= 1, "{grouped}");
    }

    #[test]
    fn a_utility_that_overflows_to_nan_isnt_certified() {
        // Found by the fuzzer: returns near 1e136 at a risk aversion of 1.2e-319 put the
        // weights near 1e183, where the return and the variance's term both overflow and the
        // utility is their difference, NaN. The residuals are relative, and within the policy.
        let values = [
            17753.0, 14649.0, -13011.0, 4352.0, -256.0, -132.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
            -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -219.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
            -1.0,
        ]
        .map(|value| value * 1e132);
        let data = Returns::new_flat(&values, 3).unwrap();
        let method = MeanVariance::risk_aversion(1.2142e-319).allow_short();
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.weights(), &data.allocate(&method).unwrap());
        assert!(
            report.weights().iter().all(|w| w.abs() > 1e150),
            "{report:?}"
        );
        let utility = report.objective().unwrap().value();
        assert!(utility.is_nan(), "{report:?}");
        assert_eq!(report.status(), Status::Inexact, "{report:?}");
    }
}
