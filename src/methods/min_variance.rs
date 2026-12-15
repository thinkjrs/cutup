//! [`MinVariance`]: the minimum variance portfolio.

use super::long_only_weights;
use crate::certificate::{self, Named, Solve, certify};
use crate::constraints;
use crate::constraints::feasibility::feasible_start;
use crate::constraints::trading::{self, Rebalanced, Trading};
use crate::measures::variance;
use crate::problem::{Constraints, Equalities, Problem};
use crate::report::{Certificate, Objective};
use crate::solver::{Steps, active_set};
use crate::{
    Allocation, Context, CovarianceConfig, CutupError, PerAsset, Returns, Solution, WeightBounds,
    Weights,
};
use nalgebra::{DMatrix, DVector};

#[cfg(feature = "serde")]
mod serde_impl;

/// The minimum variance portfolio: minimize `wᵀΣw` subject to `1ᵀw = 1`. Long-only by
/// default.
///
/// It uses only the covariance matrix, not expected returns. For a portfolio that also
/// accounts for them, use [`MeanVariance`](crate::MeanVariance).
///
/// # Long-only
///
/// By default `w ≥ 0`, and with [`MinVariance::bounds`] each weight is between its bounds,
/// `lᵢ ≤ wᵢ ≤ uᵢ`. Where the long-short portfolio would short an asset, this leaves it out
/// instead and reweights the rest; when the long-short portfolio has no negative weights, the
/// two agree. There is no closed form, so the weights come from an active-set solver, which
/// finds the exact optimum in a finite number of steps, holding each asset at its lower
/// bound, at its upper bound, or between them.
///
/// When Σ is singular, several long-only portfolios can share the minimum variance, and which
/// one is returned depends on the solver's path. Add [shrinkage](MinVariance::shrinkage) for a
/// unique answer.
///
/// # Long-short
///
/// With [`MinVariance::allow_short`] there are no bounds, and when Σ is invertible this is the
/// global minimum variance portfolio `w = Σ⁻¹1 / 1ᵀΣ⁻¹1`.
///
/// When Σ is singular (no more rows of returns than assets, or perfectly collinear assets),
/// many portfolios share the minimum variance and the one with the smallest norm in
/// correlation units, `diag(σ)w`, is returned, so the choice doesn't depend on each asset's
/// units. That minimum is often zero, an artifact of fitting too little data. Add shrinkage
/// for a unique, better-conditioned answer.
///
/// # Rebalancing
///
/// From [current weights](MinVariance::current_weights) `w₀`, it can cap the turnover with
/// [`MinVariance::max_turnover`], or penalize it with [`MinVariance::turnover_penalty`].
/// Transaction costs are in units of return, so they only apply to
/// [`MeanVariance`](crate::MeanVariance), whose objective is too. For min variance with costs, use
/// mean-variance with zero expected returns:
/// `MeanVariance::risk_aversion(γ).expected_returns(vec![0.0; n]).transaction_costs(c)` minimizes
/// `(γ/2) wᵀΣw + Σcᵢ|wᵢ − w₀ᵢ|`, where `γ` is the rate at which you trade variance for cost.
///
/// # Errors
///
/// * [`CutupError::InvalidConfig`] if `regularization` is negative or not finite,
///   `shrinkage` is outside `[0, 1]`, or the half-life, decay or threshold of the covariance's
///   estimate is invalid.
/// * [`CutupError::InvalidAssetValue`] if an asset's lower bound is negative or not finite, or
///   its upper bound is below its lower bound or NaN. For [uniform](WeightBounds::uniform)
///   bounds, it's [`CutupError::InvalidConfig`].
/// * [`CutupError::DimensionMismatch`] if per-asset bounds don't have one entry per asset.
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
/// * [`CutupError::ZeroVariance`] if any asset's returns have zero variance and neither
///   shrinkage nor regularization is applied.
/// * [`CutupError::NonFiniteCovariance`] if the adjusted covariance isn't finite.
/// * [`CutupError::SingularCovariance`] if no finite weights can be computed, or the
///   covariance is too ill-conditioned for the weights to meet their constraints.
/// * [`CutupError::NotConverged`] if the long-only solver stops early, which only extreme
///   inputs should cause.
///
/// With rebalancing settings, also:
///
/// * [`CutupError::MissingCurrentWeights`] if one is set without current weights.
/// * [`CutupError::InvalidConfig`] if the current weights don't sum to 1 within `1e-9`, or
///   the cap or penalty is negative or not finite.
/// * [`CutupError::InvalidAssetValue`] if a current weight isn't finite.
/// * [`CutupError::DimensionMismatch`] if there isn't one current weight per asset.
/// * [`CutupError::InfeasibleTurnover`] if the cap is below the turnover needed to move the
///   current weights into the bounds.
///
/// # Example
///
/// ```
/// use cutup::{MinVariance, Returns, WeightBounds};
///
/// // The second asset moves with the first but twice as far, so the long-short minimum
/// // variance portfolio shorts it as a hedge.
/// let returns = [
///      [ 0.010,  0.021,  0.004],
///      [-0.008, -0.015, -0.002],
///      [ 0.004,  0.009,  0.006],
///      [-0.002, -0.006, -0.003],
///      [ 0.006,  0.011,  0.001],
/// ];
/// let data = Returns::new(&returns)?;
/// assert!(data.allocate(&MinVariance::default().allow_short())?[1] < 0.0);
///
/// let weights = data.allocate(&MinVariance::default())?;
/// assert_eq!(weights[1], 0.0);
/// assert!(weights[2] > 0.9);
///
/// // Capping every asset at 50% moves the rest of the weight to the next least risky.
/// let capped = data.allocate(&MinVariance::default().bounds(WeightBounds::uniform(0.0, 0.5)))?;
/// assert!((capped[2] - 0.5).abs() < 1e-12);
///
/// // Full shrinkage leaves no correlations to hedge, so every asset is held equally.
/// let shrunk = data.allocate(&MinVariance::default().shrinkage(1.0))?;
/// assert!(shrunk.iter().all(|w| (w - 1.0 / 3.0).abs() < 1e-12));
///
/// // Rebalance from the current weights, turning over at most 10%.
/// let rebalanced = data.allocate(
///     &MinVariance::default().current_weights([0.5, 0.3, 0.2]).max_turnover(0.1),
/// )?;
/// # Ok::<(), cutup::CutupError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(as = "serde_impl::Wire"))]
#[non_exhaustive]
#[must_use]
pub struct MinVariance {
    covariance: CovarianceConfig,
    /// `None` when short positions are allowed.
    bounds: Option<WeightBounds>,
    trading: Trading,
}

impl Default for MinVariance {
    fn default() -> Self {
        Self {
            covariance: CovarianceConfig::default(),
            bounds: Some(WeightBounds::default()),
            trading: Trading::default(),
        }
    }
}

impl MinVariance {
    covariance_setters!(MinVariance, "MinVariance::default()");
    turnover_setters!(MinVariance, "MinVariance::default()");

    /// Adds `κ‖w − w₀‖²` to the variance minimized, pulling the weights toward the
    /// [current weights](MinVariance::current_weights) `w₀`. `κ` is in the units of variance,
    /// so a meaningful value is on the scale of the assets' variances.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MinVariance, Returns};
    ///
    /// // Uncorrelated assets with variances σ² and 4σ², σ² = 0.0004 / 3.
    /// let returns = [
    ///      [ 0.01,  0.02],
    ///      [-0.01, -0.02],
    ///      [ 0.01, -0.02],
    ///      [-0.01,  0.02],
    /// ];
    /// let data = Returns::new(&returns)?;
    /// let from_half = MinVariance::default().current_weights([0.5, 0.5]);
    ///
    /// // Without a penalty, inverse variance: 0.8 and 0.2.
    /// let unpenalized = data.allocate(&from_half.clone().turnover_penalty(0.0))?;
    /// assert!((unpenalized[0] - 0.8).abs() < 1e-12);
    ///
    /// // From equal current weights, wᵢ ∝ 1 / (σᵢ² + κ). With κ = σ² that's 1/2 : 1/5, or
    /// // 5 : 2, part of the way back to 0.5.
    /// let weights = data.allocate(&from_half.turnover_penalty(0.0004 / 3.0))?;
    /// assert!((weights[0] - 5.0 / 7.0).abs() < 1e-12);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn turnover_penalty(mut self, kappa: f64) -> Self {
        self.trading.penalty = Some(kappa);
        self
    }

    /// Keeps each weight within `bounds`, and the portfolio long-only. Replaces
    /// [`MinVariance::allow_short`].
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MinVariance, Returns, WeightBounds};
    ///
    /// // Uncorrelated assets with variances 1 : 4, so inverse variance, 0.8 and 0.2.
    /// let returns = [
    ///      [ 0.01,  0.02],
    ///      [-0.01, -0.02],
    ///      [ 0.01, -0.02],
    ///      [-0.01,  0.02],
    /// ];
    /// let data = Returns::new(&returns)?;
    /// assert!((data.allocate(&MinVariance::default())?[0] - 0.8).abs() < 1e-12);
    ///
    /// // A cap of 60% binds, and the rest goes to the other asset.
    /// let capped = MinVariance::default().bounds(WeightBounds::uniform(0.0, 0.6));
    /// let weights = data.allocate(&capped)?;
    /// assert!((weights[0] - 0.6).abs() < 1e-12 && (weights[1] - 0.4).abs() < 1e-12);
    ///
    /// let bounds = WeightBounds::uniform(0.0, 0.6);
    /// assert_eq!(MinVariance::default().allow_short().bounds(bounds), capped);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn bounds(mut self, bounds: WeightBounds) -> Self {
        self.bounds = Some(bounds);
        self
    }

    /// Allows short positions, with no bounds on the weights. Replaces
    /// [`MinVariance::bounds`].
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MinVariance, Returns, WeightBounds};
    ///
    /// // The second asset moves with the first but twice as far, so it hedges the first.
    /// let returns = [
    ///      [ 0.010,  0.021,  0.004],
    ///      [-0.008, -0.015, -0.002],
    ///      [ 0.004,  0.009,  0.006],
    ///      [-0.002, -0.006, -0.003],
    ///      [ 0.006,  0.011,  0.001],
    /// ];
    /// let data = Returns::new(&returns)?;
    /// let short = data.allocate(&MinVariance::default().allow_short())?;
    /// assert!(short[1] < 0.0 && (short.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    /// assert_eq!(data.allocate(&MinVariance::default())?[1], 0.0);
    ///
    /// let capped = MinVariance::default().bounds(WeightBounds::uniform(0.0, 0.5));
    /// assert_eq!(capped.allow_short(), MinVariance::default().allow_short());
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn allow_short(mut self) -> Self {
        self.bounds = None;
        self
    }
}

impl Allocation for MinVariance {
    fn allocate(&self, data: &Returns) -> Result<Weights, CutupError> {
        if self.trading.first_setting().is_some() {
            let rebalanced = self.rebalanced(data, &mut Steps::default())?;
            return Ok(data.weights(rebalanced.weights));
        }
        let solve = self.solved(data, &mut Steps::default())?;
        Ok(data.weights(solve.weights.iter().copied().collect()))
    }

    fn solve(&self, data: &Returns, context: &mut Context<'_>) -> Result<Solution, CutupError> {
        // A run has no options for a method to read yet.
        let _ = context;
        let mut steps = Steps::default();
        let labels = data.labels();
        // After the solve, which finds whatever is wrong with the bounds first.
        let names = || match &self.bounds {
            Some(bounds) => bounds.names(labels).map(Some),
            None => Ok(None),
        };
        // The problem minimizes half the variance, with half of any turnover penalty, so the
        // objective reported is twice its own, and each price twice its multiplier.
        let (weights, variance, certified) = if self.trading.first_setting().is_some() {
            let rebalanced = self.rebalanced(data, &mut steps)?;
            let (weights, names) = (rebalanced.weights.clone(), names()?);
            let bounds = names.as_ref();
            let (variance, certified) = rebalanced.certify(Named { labels, bounds }, 2.0);
            (weights, variance, certified)
        } else {
            let solve = self.solved(data, &mut steps)?;
            let names = names()?;
            let bounds = names.as_ref();
            let certified = certify(&solve, Named { labels, bounds }, 2.0);
            // Without trading terms the objective is the variance alone, which a hedge's
            // terms cancel in: summed in doubled precision.
            let covariance = solve.problem.objective.quadratic.as_ref();
            let covariance = covariance.expect("the problem is a least variance");
            let variance = variance::at(covariance, &solve.weights);
            let weights = solve.weights.iter().copied().collect();
            (weights, variance, certified)
        };
        let certificate = Certificate {
            objective: Objective::variance(variance),
            steps,
            warnings: certificate::warnings(data, &self.covariance, certified.several),
            kkt: certified.kkt,
            binding: certified.binding,
        };
        Ok(Solution::certified(data.weights(weights), certificate))
    }
}

impl MinVariance {
    /// The rebalance these settings ask for from their current weights, with every solve's
    /// steps counted in `steps`: the variance with any turnover penalty, as half of both,
    /// under any turnover cap.
    fn rebalanced(&self, data: &Returns, steps: &mut Steps) -> Result<Rebalanced, CutupError> {
        trading::rebalance(
            data,
            || data.adjusted_covariance(&self.covariance),
            DVector::zeros(data.labels().len()),
            self.bounds.as_ref(),
            &self.trading,
            1.0,
            steps,
        )
    }

    /// The problem these settings pose on `data` without trading terms, solved: its weights
    /// are the ones [`allocate`](Allocation::allocate) returns, and the rest is what a report
    /// certifies them by. The solvers' steps count in `steps`.
    fn solved(&self, data: &Returns, steps: &mut Steps) -> Result<Solve, CutupError> {
        self.trading.check(data.labels())?;
        match &self.bounds {
            Some(bounds) => {
                let bounds = bounds.resolve(&data.labels)?;
                let cov = data.adjusted_covariance(&self.covariance)?;
                bounded(&cov, &bounds, steps)
            }
            None => long_short(&data.adjusted_covariance(&self.covariance)?),
        }
    }
}

/// Min variance's problem: the [least variance](variance::least) over portfolios summing to 1,
/// within `constraints`.
fn problem(cov: &DMatrix<f64>, mut constraints: Constraints) -> Problem {
    constraints.equalities = Equalities::budget(cov.ncols());
    variance::least(cov, constraints)
}

/// The long-short minimum variance portfolio. It always exists, since `wᵀΣw ≥ 0` on the
/// budget's plane and full investment is always feasible, so failing to find one is
/// numerical.
pub(super) fn min_variance(cov: &DMatrix<f64>) -> Result<DVector<f64>, CutupError> {
    Ok(long_short(cov)?.weights)
}

/// [`min_variance`]'s problem, solved: directly, in no steps.
fn long_short(cov: &DMatrix<f64>) -> Result<Solve, CutupError> {
    let problem = problem(cov, Constraints::none(cov.ncols()));
    let solved = active_set::solve_equalities(&problem)?.ok_or(CutupError::SingularCovariance)?;
    Ok(Solve {
        problem,
        weights: solved.x,
        multipliers: solved.multipliers,
    })
}

/// The minimum variance portfolio within resolved `bounds`, its steps counted in `steps`.
pub(super) fn bounded_min_variance(
    cov: &DMatrix<f64>,
    bounds: &active_set::Bounds,
    steps: &mut Steps,
) -> Result<DVector<f64>, CutupError> {
    Ok(bounded(cov, bounds, steps)?.weights)
}

/// [`bounded_min_variance`]'s problem, solved, its steps counted in `steps`.
fn bounded(
    cov: &DMatrix<f64>,
    bounds: &active_set::Bounds,
    steps: &mut Steps,
) -> Result<Solve, CutupError> {
    // Without groups, from a point strictly inside the bounds, the solver's first step is to
    // the unconstrained minimum variance portfolio; with the default bounds it's equal
    // weights. With groups, from a vertex that meets them.
    let start = feasible_start(bounds, steps)?;
    let problem = problem(cov, constraints::bounds::constraints(bounds));
    let (weights, multipliers) = long_only_weights(&problem, bounds, start, steps)?;
    Ok(Solve {
        problem,
        weights: DVector::from_vec(weights),
        multipliers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::factor_returns;
    use crate::test_support::{
        assert_weights_close, collinear_returns, full_rank_prices, portfolio_variance,
        rank_one_returns,
    };
    use crate::{Binding, Constraint, EqualWeight, Side, Status, Warning};
    use nalgebra::dmatrix;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn the_problems_linear_term_is_negative_zero() {
        // The active set negates it to the +0 min variance has always been solved with, so that
        // the solvers' arithmetic is the same to the sign of every zero. No result here tells
        // the two zeros apart, so the sign is checked itself.
        let problem = problem(&dmatrix![2.0, 0.5; 0.5, 1.0], Constraints::none(2));
        let linear = &problem.objective.linear;
        assert!(
            linear.iter().all(|c| *c == 0.0 && c.is_sign_negative()),
            "{linear}"
        );
    }

    #[test]
    fn test_long_short_min_variance() {
        let prices = dmatrix![
            100.0, 200.0, 300.0;
            110.0, 210.0, 310.0;
            120.0, 220.0, 320.0
        ];
        let allocator = Returns::prices_matrix(prices).unwrap();
        let weights = allocator
            .allocate(&MinVariance::default().allow_short())
            .unwrap();
        assert_eq!(weights.len(), 3);
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_min_variance_errors_on_non_finite_covariance() {
        let mut allocator = Returns::prices_matrix(full_rank_prices()).unwrap();

        // Unreachable through the constructors, which reject non-finite input; this guards the
        // pseudo-inverse, whose SVD would otherwise never converge.
        allocator.cov_matrix = dmatrix![
            f64::NAN, 0.0, 0.0;
            0.0, 1.0, 0.0;
            0.0, 0.0, 1.0
        ];
        assert_eq!(
            allocator
                .allocate(&MinVariance::default().allow_short())
                .err(),
            Some(CutupError::NonFiniteCovariance)
        );

        allocator.cov_matrix = DMatrix::from_element(3, 3, f64::NAN);
        assert_eq!(
            allocator
                .allocate(&MinVariance::default().allow_short())
                .err(),
            Some(CutupError::NonFiniteCovariance)
        );
    }

    #[test]
    fn test_min_variance_rejects_invalid_config() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let cases = [
            (Some(-1e-3), None, "regularization"),
            (Some(f64::NAN), None, "regularization"),
            (Some(f64::INFINITY), None, "regularization"),
            (None, Some(-0.1), "shrinkage"),
            (None, Some(1.5), "shrinkage"),
            (None, Some(f64::NAN), "shrinkage"),
        ];
        for (regularization, shrinkage, field) in cases {
            let mut config = CovarianceConfig::default();
            if let Some(epsilon) = regularization {
                config = config.regularization(epsilon);
            }
            if let Some(lambda) = shrinkage {
                config = config.shrinkage(lambda);
            }
            match allocator.allocate(
                &MinVariance::default()
                    .allow_short()
                    .covariance(config.clone()),
            ) {
                Err(CutupError::InvalidConfig { field: f, .. }) => assert_eq!(f, field),
                other => panic!("{config:?} gave {other:?}"),
            }
        }

        let edges = CovarianceConfig::default()
            .regularization(0.0)
            .shrinkage(1.0);
        assert!(
            allocator
                .allocate(&MinVariance::default().allow_short().covariance(edges))
                .is_ok()
        );
    }

    #[test]
    fn test_min_variance_diagonal_closed_form() {
        // Mutually orthogonal, zero-mean columns give a diagonal covariance, so the minimum
        // variance weights are proportional to 1 / σᵢ².
        let (s1, s2, s3) = (0.01, 0.02, 0.04);
        let returns = dmatrix![
            s1, s2, s3;
            -s1, s2, -s3;
            s1, -s2, -s3;
            -s1, -s2, s3
        ];
        let allocator = Returns::returns_matrix(returns).unwrap();
        let weights = allocator
            .allocate(&MinVariance::default().allow_short())
            .unwrap();

        let inverse = [1.0 / (s1 * s1), 1.0 / (s2 * s2), 1.0 / (s3 * s3)];
        let total: f64 = inverse.iter().sum();
        let expected = Weights::from(inverse.iter().map(|x| x / total).collect::<Vec<_>>());
        assert_weights_close(&weights, &expected, 1e-12);
    }

    #[test]
    fn test_min_variance_two_asset_closed_form() {
        let prices = full_rank_prices().columns(0, 2).into_owned();
        let allocator = Returns::prices_matrix(prices).unwrap();
        let weights = allocator
            .allocate(&MinVariance::default().allow_short())
            .unwrap();

        let cov = &allocator.cov_matrix;
        let (s11, s22, s12) = (cov[(0, 0)], cov[(1, 1)], cov[(0, 1)]);
        let w1 = (s22 - s12) / (s11 + s22 - 2.0 * s12);
        assert_weights_close(&weights, &Weights::from(vec![w1, 1.0 - w1]), 1e-12);
    }

    #[test]
    fn test_min_variance_beats_equal_weight() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let min_variance = allocator
            .allocate(&MinVariance::default().allow_short())
            .unwrap();
        let equal = allocator.allocate(&EqualWeight).unwrap();
        assert!(
            portfolio_variance(&allocator, &min_variance) <= portfolio_variance(&allocator, &equal)
        );
    }

    #[test]
    fn test_min_variance_rank_deficient_covariance() {
        // Three rows of returns for four assets: Σ has rank at most 2. The pseudo-inverse must
        // still give finite weights that sum to 1 and do no worse than equal weight.
        let prices = dmatrix![
            125.0, 1500.0, 210.0, 600.0;
            123.0, 1520.0, 215.0, 620.0;
            130.0, 1510.0, 220.0, 610.0;
            128.0, 1530.0, 225.0, 630.0
        ];
        let allocator = Returns::prices_matrix(prices).unwrap();
        let weights = allocator
            .allocate(&MinVariance::default().allow_short())
            .unwrap();

        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(weights.iter().all(|w| w.is_finite() && w.abs() < 10.0));
        assert!(
            portfolio_variance(&allocator, &weights)
                <= portfolio_variance(&allocator, &allocator.allocate(&EqualWeight).unwrap())
                    + 1e-15
        );
    }

    #[test]
    fn test_min_variance_finds_zero_variance_portfolio_on_singular_covariance() {
        let allocator = Returns::returns_matrix(rank_one_returns()).unwrap();
        let weights = allocator
            .allocate(&MinVariance::default().allow_short())
            .unwrap();
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(portfolio_variance(&allocator, &weights) < 1e-18);
    }

    #[test]
    fn test_min_variance_anti_correlated_pair() {
        // 1 lies in Σ's null space, so 1ᵀΣ⁺1 is rounding noise; the hedged pair has zero variance.
        let returns = dmatrix![0.01, -0.01; -0.02, 0.02; 0.03, -0.03];
        let allocator = Returns::returns_matrix(returns).unwrap();
        let weights = allocator
            .allocate(&MinVariance::default().allow_short())
            .unwrap();
        assert_weights_close(&weights, &Weights::from(vec![0.5, 0.5]), 1e-12);
    }

    #[test]
    fn test_min_variance_survives_inaccurate_svd() {
        // Heavily shrunk, this covariance is close to a multiple of I. nalgebra's SVD with a
        // convergence tolerance of exactly ε reconstructed its KKT matrix only to about 1e-2,
        // and the solve was rejected as inconsistent.
        let returns = DMatrix::from_vec(
            10,
            5,
            vec![
                0.014883239895260967,
                -0.01493530508682466,
                0.016430855321270307,
                -0.013476652725590775,
                0.048376573241446175,
                -0.01454922384002048,
                0.013863889151550382,
                0.03060490436889639,
                0.005947862449558874,
                0.007242902806749439,
                -0.049791777589274035,
                -0.010276099234288459,
                0.03787642939756265,
                -0.01009095345402214,
                0.039051035567899794,
                0.04379567627495853,
                -0.014218203192808818,
                -0.0009414262734083997,
                0.04410238107402796,
                -0.0023072042163211695,
                -0.036553907215322874,
                -0.0496177694619739,
                0.033432410527783465,
                -0.04522593873754994,
                -0.013996807386067985,
                0.04641859793989761,
                -0.019811327585646278,
                0.014370795975672165,
                -0.044680407876113194,
                -0.03280219001859793,
                -0.03639028312023631,
                0.03263436706874201,
                0.03115846887684503,
                -0.0029601214724074795,
                0.0035616215605822,
                0.02380399736864574,
                -0.02372734365258026,
                0.012992821815841767,
                0.012965514435532502,
                0.042600843138559705,
                -0.024029906325403177,
                0.0,
                0.04784068605333592,
                0.005896517391334338,
                -0.01686648883472212,
                0.048269384986887494,
                0.03695469685973938,
                0.015311227622385607,
                -0.03242117667024552,
                0.034392821320402465,
            ],
        );
        let allocator = Returns::returns_matrix(returns).unwrap();
        let config = CovarianceConfig::default().shrinkage(0.9832865013278819);
        let weights = allocator
            .allocate(
                &MinVariance::default()
                    .allow_short()
                    .covariance(config.clone()),
            )
            .unwrap();
        let cov = allocator.adjusted_covariance(&config).unwrap();
        let marginal = &cov * DVector::from_column_slice(weights.as_slice());
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        assert!(marginal.max() - marginal.min() < 1e-14 * marginal.amax());
        assert_weights_close(
            &allocator
                .allocate(&MinVariance::default().covariance(config))
                .unwrap(),
            &weights,
            1e-14,
        );
    }

    #[test]
    fn test_min_variance_on_rank_deficient_kkt() {
        // Three rows for four assets give Σ rank 2, and its KKT matrix a zero singular value.
        // nalgebra's SVD left a residual of about 4e-7 here, so the solve was rejected as
        // inconsistent; NumPy's solves it to rounding.
        let returns = DMatrix::from_vec(
            3,
            4,
            vec![
                0.03923072979353582,
                -0.027034431663761255,
                -0.02017662174798146,
                -0.030105448299475653,
                0.02262405031858968,
                0.01653614746213769,
                -0.009248234151376263,
                0.02095233950501841,
                -0.049975234461268725,
                -0.010174824524215684,
                -0.043910804533156975,
                0.04613336884944048,
            ],
        );
        let allocator = Returns::returns_matrix(returns).unwrap();
        // numpy.linalg.pinv's minimum-norm solution of the same KKT system, in correlation
        // units u = diag(σ)w.
        let expected = Weights::from(vec![0.275093649, 0.331571165, 0.219203116, 0.174132070]);
        assert_weights_close(
            &allocator
                .allocate(&MinVariance::default().allow_short())
                .unwrap(),
            &expected,
            1e-9,
        );
        let weights = allocator.allocate(&MinVariance::default()).unwrap();
        assert!(portfolio_variance(&allocator, &weights) < 1e-18);
    }

    #[test]
    fn test_long_only_min_variance_matches_unconstrained_when_long() {
        // A diagonal covariance gives all-positive minimum variance weights, so the
        // constraint is inactive.
        let (s1, s2, s3) = (0.01, 0.02, 0.04);
        let returns = dmatrix![
            s1, s2, s3;
            -s1, s2, -s3;
            s1, -s2, -s3;
            -s1, -s2, s3
        ];
        let allocator = Returns::returns_matrix(returns).unwrap();
        assert_weights_close(
            &allocator.allocate(&MinVariance::default()).unwrap(),
            &allocator
                .allocate(&MinVariance::default().allow_short())
                .unwrap(),
            1e-12,
        );
    }

    #[test]
    fn test_long_only_min_variance_drops_the_hedge() {
        // Unconstrained, (2, −1) hedges the collinear pair to zero variance. Long-only, any mix
        // of the two has more variance than the first asset alone.
        let allocator = Returns::returns_matrix(collinear_returns()).unwrap();
        assert!(
            allocator
                .allocate(&MinVariance::default().allow_short())
                .unwrap()[1]
                < 0.0
        );
        assert_eq!(
            allocator.allocate(&MinVariance::default()).unwrap(),
            Weights::from(vec![1.0, 0.0])
        );
    }

    #[test]
    fn test_long_only_min_variance_on_singular_covariance() {
        // [4/7, 0, 3/7] is long-only with zero variance, so the minimum is zero.
        let allocator = Returns::returns_matrix(rank_one_returns()).unwrap();
        let weights = allocator.allocate(&MinVariance::default()).unwrap();
        assert!(weights.iter().all(|&w| w >= 0.0), "{weights:?}");
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(portfolio_variance(&allocator, &weights) < 1e-18);

        let returns = dmatrix![0.01, -0.01; -0.02, 0.02; 0.03, -0.03];
        let allocator = Returns::returns_matrix(returns).unwrap();
        assert_weights_close(
            &allocator.allocate(&MinVariance::default()).unwrap(),
            &Weights::from(vec![0.5, 0.5]),
            1e-12,
        );
    }

    #[test]
    fn test_long_only_min_variance_is_optimal_on_short_histories() {
        // Fewer rows than assets make Σ singular, so the free problems have many minima. The
        // solver must still reach one that meets the optimality conditions: every asset held
        // has the portfolio's variance wᵀΣw as its marginal variance (Σw)ᵢ, and none left out
        // has less.
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 * 0.1 - 0.05
        };
        for case in 0..300 {
            let assets = 4 + case % 9;
            let rows = 2 + case % (assets - 1);
            let returns = DMatrix::from_fn(rows, assets, |_, _| next());
            let allocator = Returns::returns_matrix(returns).unwrap();
            let weights = allocator.allocate(&MinVariance::default()).unwrap();
            let w = DVector::from_column_slice(weights.as_slice());
            assert!(w.iter().all(|&x| x >= 0.0), "case {case}: {weights:?}");
            let long_only = Constraints::bounds(
                DVector::zeros(assets),
                DVector::from_element(assets, f64::INFINITY),
            );
            let problem = problem(&allocator.cov_matrix, long_only);
            let residuals = crate::kkt::fitted(&problem, &w);
            assert!(residuals.within_tolerance(), "case {case}: {residuals:?}");
        }
    }

    #[test]
    fn test_long_only_min_variance_rejects_bad_input() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let config = CovarianceConfig::default().shrinkage(1.5);
        assert_eq!(
            allocator.allocate(&MinVariance::default().covariance(config)),
            Err(CutupError::InvalidConfig {
                field: "shrinkage",
                value: 1.5
            })
        );

        let returns = dmatrix![0.01, 0.0; -0.02, 0.0; 0.03, 0.0];
        let allocator = Returns::returns_matrix(returns).unwrap();
        assert_eq!(
            allocator.allocate(&MinVariance::default()),
            Err(CutupError::ZeroVariance {
                column: 1,
                asset: "1".into()
            })
        );
    }

    #[test]
    fn test_min_variance_with_covariance_variants() {
        let prices = dmatrix![
            100.0, 200.0, 300.0;
            110.0, 210.0, 310.0;
            120.0, 220.0, 320.0
        ];
        let allocator = Returns::prices_matrix(prices).unwrap();

        let configs = [
            // 1. No regularization or shrinkage
            CovarianceConfig::default(),
            // 2. Regularization only
            CovarianceConfig::default().regularization(1e-6),
            // 3. Shrinkage only
            CovarianceConfig::default().shrinkage(0.1),
            // 4. Both regularization and shrinkage
            CovarianceConfig::default()
                .regularization(1e-6)
                .shrinkage(0.2),
        ];

        for config in &configs {
            let weights = allocator
                .allocate(
                    &MinVariance::default()
                        .allow_short()
                        .covariance(config.clone()),
                )
                .unwrap();
            assert_eq!(weights.len(), 3, "{config:?}");
            assert!(
                (weights.iter().sum::<f64>() - 1.0).abs() < 1e-6,
                "{config:?}"
            );
        }
    }

    /// The variance of A below: `0.0004 / 3`.
    const UNIT: f64 = 0.0004 / 3.0;

    /// Uncorrelated assets: A and B with a variance of [`UNIT`] each, and C with four of it.
    fn orthogonal() -> Returns {
        Returns::new(&[
            [0.01, 0.01, 0.02],
            [-0.01, 0.01, -0.02],
            [0.01, -0.01, -0.02],
            [-0.01, -0.01, 0.02],
        ])
        .unwrap()
        .labeled(["A", "B", "C"])
        .unwrap()
    }

    /// The constraints a report says bind, with each price in units of [`UNIT`], to 1e-12.
    fn prices(report: &crate::Report) -> Vec<(Constraint, f64)> {
        report
            .binding()
            .iter()
            .map(|binding: &Binding| {
                let price = binding.shadow_price() / UNIT;
                (binding.constraint().clone(), (price * 1e12).round() / 1e12)
            })
            .collect()
    }

    #[test]
    fn test_min_variance_reports_its_certificate() {
        // With variances of 1, 1 and 4, the weights are 4/9, 4/9 and 1/9, and the variance is
        // 4/9: the budget's multiplier, half of what a unit more of budget would add.
        let data = orthogonal();
        let method = MinVariance::default();
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.weights(), &data.allocate(&method).unwrap());
        assert_eq!(report.status(), Status::Optimal);
        let Some(crate::Objective::Variance(variance)) = report.objective() else {
            panic!("{:?}", report.objective());
        };
        assert!((variance / UNIT - 4.0 / 9.0).abs() < 1e-12, "{variance}");
        assert!(report.kkt().unwrap().within_tolerance(), "{report:?}");
        assert_eq!(prices(&report), [(Constraint::Budget, 0.888888888889)]);
        assert!(report.warnings().is_empty());
        // The active set took the steps there were, and no other solver any.
        let iterations = report.iterations().unwrap();
        assert!(iterations.active_set() > 0, "{iterations:?}");
        assert_eq!(iterations.total(), iterations.active_set());

        // Long-short it's the same portfolio, solved for directly: in no steps at all.
        let report = data.run(&method.allow_short()).report().unwrap();
        assert_eq!(report.status(), Status::Optimal);
        assert_eq!(prices(&report), [(Constraint::Budget, 0.888888888889)]);
        assert_eq!(report.iterations().unwrap().total(), 0);
    }

    #[test]
    fn test_min_variance_reports_no_variance_below_zero_with_more_assets_than_periods() {
        // Three periods of four to eight assets: long-short, some portfolio has no variance,
        // and the sum that's left of the covariance's rounding is below 0 about as often as
        // above. The returns are a multiplicative sequence's, so every target has the same.
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 33) as f64 / 2f64.powi(31) - 0.5) * 0.1
        };
        for case in 0..40 {
            let assets = 4 + case % 5;
            let rows: Vec<Vec<f64>> = (0..3)
                .map(|_| (0..assets).map(|_| next()).collect())
                .collect();
            let data = Returns::new(&rows).unwrap();
            let report = data
                .run(&MinVariance::default().allow_short())
                .report()
                .unwrap();
            let Some(crate::Objective::Variance(variance)) = report.objective() else {
                panic!("{:?}", report.objective());
            };
            assert!(variance >= 0.0, "{case}: {variance}");
            assert!(variance < 1e-15, "{case}: {variance}");
        }
    }

    #[test]
    fn test_min_variance_reports_the_variance_of_a_hedge_with_almost_none() {
        // Two assets of volatilities 1 and 2, correlated at ρ = 1 − δ for δ = 2⁻³⁰. The least
        // variance is 1 / 1ᵀΣ⁻¹1, the determinant 4(1 − ρ²) over 1 + 4 − 4ρ, which is
        // 4δ(2 − δ) / (1 + 4δ): about 7.45e-9, and no term of that cancels.
        let delta = 2f64.powi(-30);
        let rho = 1.0 - delta;
        let least = 4.0 * delta * (2.0 - delta) / (1.0 + 4.0 * delta);
        let data = Returns::new(&[[0.0; 2]; 2]).unwrap();
        let covariance = CovarianceConfig::matrix(&[[1.0, 2.0 * rho], [2.0 * rho, 4.0]]).unwrap();
        let method = MinVariance::default().covariance(covariance).allow_short();
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.status(), Status::Optimal, "{report:?}");
        let Some(crate::Objective::Variance(variance)) = report.objective() else {
            panic!("{:?}", report.objective());
        };
        // The weights are near 2 and −1, and the terms of their variance, each near 4, are
        // 5e8 times their sum: summed plainly, it's off in the ninth digit.
        let w = DVector::from_column_slice(report.weights().as_slice());
        let plain = w.dot(&(dmatrix![1.0, 2.0 * rho; 2.0 * rho, 4.0] * &w));
        assert!((plain - least).abs() > 1e-9 * least, "{plain} {least}");
        assert!(
            (variance - least).abs() < 1e-12 * least,
            "{variance} {least}"
        );
    }

    #[test]
    fn test_a_cap_and_a_group_are_priced_by_what_relaxing_them_saves() {
        // No asset above 0.4: A and B are held there, and C has the 0.2 that's left. Its slope,
        // 4 · 0.2, is the budget's multiplier, and each cap's is 0.4 less that: −0.4, so a
        // unit more of either cap saves 0.8 of variance.
        let data = orthogonal();
        let capped = MinVariance::default().bounds(WeightBounds::uniform(0.0, 0.4));
        let report = data.run(&capped).report().unwrap();
        assert_eq!(report.status(), Status::Optimal);
        assert_eq!(
            prices(&report),
            [
                (Constraint::Budget, 1.6),
                (Constraint::upper("A"), 0.8),
                (Constraint::upper("B"), 0.8),
            ]
        );
        assert_eq!(report.shadow_price(&Constraint::upper("C")), None);

        // A and B at most a half together: a quarter each, and C the other half, whose slope
        // of 2 is the budget's multiplier. The group's is 0.25 less that, so a unit more of it
        // saves 3.5: the variance, g²/2 + 4(1 − g)² at a total of g, falls by g − 8(1 − g).
        let grouped = |bounds: WeightBounds| {
            let report = data.run(&MinVariance::default().bounds(bounds)).report();
            prices(&report.unwrap())
        };
        let named = WeightBounds::default().named_group("paid", ["A", "B"], 0.0, 0.5);
        let paid = Constraint::group_upper("paid");
        assert_eq!(grouped(named), [(Constraint::Budget, 4.0), (paid, 3.5)]);
        // Without a name it goes by its members, in column order.
        let unnamed = WeightBounds::default().group(["B", "A"], 0.0, 0.5);
        let members = Constraint::group_upper("A + B");
        assert_eq!(
            grouped(unnamed),
            [(Constraint::Budget, 4.0), (members, 3.5)]
        );
        // And of two with the same members, the second by its number: the first, at 0.9,
        // doesn't bind.
        let twice = WeightBounds::default()
            .group(["A", "B"], 0.0, 0.9)
            .group(["A", "B"], 0.0, 0.5);
        let second = Constraint::group_upper("A + B (2)");
        assert_eq!(grouped(twice), [(Constraint::Budget, 4.0), (second, 3.5)]);
    }

    #[test]
    fn test_a_floor_is_priced_and_a_cap_nobody_set_isnt() {
        // B moves three times as far as A, with it: all of the weight goes to A, at the 1 that
        // B's floor leaves it. The slopes there are the variance v and 3v, so the budget's
        // multiplier is v, and B's floor holds the 2v that's left: 4v of variance for each
        // unit that floor is lowered. A has no cap to relax.
        let data = Returns::new(&[[0.01, 0.03], [-0.01, -0.03], [0.02, 0.06], [-0.02, -0.06]])
            .unwrap()
            .labeled(["A", "B"])
            .unwrap();
        let v = 0.001 / 3.0;
        let in_v = |report: &crate::Report| -> Vec<(Constraint, f64)> {
            let scaled = |binding: &Binding| ((binding.shadow_price() / v) * 1e9).round() / 1e9;
            let named = |binding: &Binding| (binding.constraint().clone(), scaled(binding));
            report.binding().iter().map(named).collect()
        };
        let report = data.run(&MinVariance::default()).report().unwrap();
        assert_eq!(report.weights().as_slice(), [1.0, 0.0]);
        assert_eq!(report.status(), Status::Optimal);
        assert_eq!(
            in_v(&report),
            [(Constraint::Budget, 2.0), (Constraint::lower("B"), 4.0)]
        );

        // With a cap of 1 that the bounds do give, A's cap binds too. However the solver
        // splits it, the cap and the floor hold that 4v between them, and the budget has what
        // the cap does on top of its 2v.
        let given = MinVariance::default().bounds(WeightBounds::uniform(0.0, 1.0));
        let report = data.run(&given).report().unwrap();
        let price = |constraint: Constraint| report.shadow_price(&constraint).unwrap() / v;
        let (cap, floor) = (price(Constraint::upper("A")), price(Constraint::lower("B")));
        assert!(cap >= 0.0 && floor >= 0.0, "{report:?}");
        assert!((cap + floor - 4.0).abs() < 1e-9, "{report:?}");
        assert!(
            (price(Constraint::Budget) - 2.0 - cap).abs() < 1e-9,
            "{report:?}"
        );
    }

    #[test]
    fn test_no_more_periods_than_assets_is_a_warning() {
        let rows = [
            [0.010, -0.020, 0.005],
            [-0.004, 0.015, 0.002],
            [0.007, 0.003, -0.006],
            [0.002, -0.001, 0.004],
        ];
        let report = |periods: usize| {
            let data = Returns::new(&rows[..periods]).unwrap();
            data.run(&MinVariance::default()).report().unwrap()
        };
        // As many periods as assets leave the sample covariance singular, which the solver
        // handles: the weights are still an optimum, and the report says what they lean on.
        let singular = report(3);
        assert_eq!(singular.status(), Status::Optimal);
        assert_eq!(
            singular.warnings(),
            [Warning::TooFewPeriods {
                periods: 3,
                assets: 3
            }]
        );
        // One more is enough.
        assert!(report(4).warnings().is_empty());
    }

    #[test]
    fn test_too_few_periods_are_no_warning_with_a_given_covariance() {
        // Two periods of three assets, and a covariance of full rank that isn't theirs: the
        // weights are the only optimum, and how few the periods are has no part in them.
        let data = Returns::returns_matrix(rank_one_returns()).unwrap();
        let given =
            CovarianceConfig::matrix(&[[0.0004, 0.0, 0.0], [0.0, 0.0009, 0.0], [0.0, 0.0, 0.0016]])
                .unwrap();
        for method in [MinVariance::default(), MinVariance::default().allow_short()] {
            let report = data
                .run(&method.covariance(given.clone()))
                .report()
                .unwrap();
            assert_eq!(report.status(), Status::Optimal);
            assert_eq!(report.warnings(), [], "{report:?}");
        }
        // Shrunk, the sample covariance has full rank too, and is still an estimate from
        // two periods.
        let shrunk = MinVariance::default().shrinkage(0.5);
        let report = data.run(&shrunk).report().unwrap();
        let too_few = Warning::TooFewPeriods {
            periods: 2,
            assets: 3,
        };
        assert_eq!(report.warnings(), [too_few], "{report:?}");
    }

    #[test]
    fn test_weights_that_are_one_of_several_say_so() {
        // Two periods of three assets leave the covariance a rank of 1, and long-short a
        // whole line of portfolios has no variance. The weights are one of them.
        let data = Returns::returns_matrix(rank_one_returns()).unwrap();
        let too_few = Warning::TooFewPeriods {
            periods: 2,
            assets: 3,
        };
        let report = data
            .run(&MinVariance::default().allow_short())
            .report()
            .unwrap();
        assert_eq!(report.status(), Status::Optimal);
        assert_eq!(report.warnings(), [too_few.clone(), Warning::NotUnique]);
        // Another is the weights moved along (−0.025, 0.035, −0.01), which sums to 0 and
        // returns the same in both periods.
        let way = [-0.025, 0.035, -0.01];
        let moved: Vec<f64> = report
            .weights()
            .iter()
            .zip(way)
            .map(|(w, d)| w + 10.0 * d)
            .collect();
        let volatility = |weights: &Weights| data.stats(weights).unwrap().volatility();
        assert!(volatility(report.weights()) < 1e-16);
        assert!(volatility(&data.weights(moved)) < 1e-16);
        // Long-only they're a third each, on the stretch of that line from (4/7, 0, 3/7) to
        // (0, 4/5, 1/5), and still one of several.
        let report = data.run(&MinVariance::default()).report().unwrap();
        assert_eq!(report.warnings(), [too_few.clone(), Warning::NotUnique]);
        assert!(volatility(&data.weights(vec![4.0 / 7.0, 0.0, 3.0 / 7.0])) < 1e-16);
        // With the second asset left out, (4/7, 0, 3/7) is all there is: trading one of the
        // others for the other adds variance.
        let without = WeightBounds::default().asset(1, 0.0, 0.0);
        let report = data
            .run(&MinVariance::default().bounds(without))
            .report()
            .unwrap();
        assert_eq!(report.warnings(), [too_few]);
        let expected = data.weights(vec![4.0 / 7.0, 0.0, 3.0 / 7.0]);
        assert_weights_close(report.weights(), &expected, 1e-15);
    }

    #[test]
    fn test_each_price_is_what_relaxing_its_limit_saves() {
        // Five assets with floors and caps and a group over three of them, on a few draws of
        // returns: each limit that binds is relaxed by a little, and the variance falls by the
        // price times that little.
        let step = 1e-7;
        let mut checked = 0;
        for seed in 0..6 {
            let data = Returns::returns_matrix(factor_returns(5, 60, seed)).unwrap();
            let method =
                |floors: [f64; 5], caps: [f64; 5], group: (f64, f64)| {
                    let bounds = WeightBounds::per_asset(floors.to_vec(), caps.to_vec())
                        .named_group("first", [0, 1, 2], group.0, group.1);
                    MinVariance::default().bounds(bounds)
                };
            let variance = |method: &MinVariance| {
                let report = data.run(method).report().unwrap();
                assert_eq!(report.status(), Status::Optimal, "{seed}");
                (report.objective().unwrap().value(), report)
            };
            let (floors, caps, group) = ([0.05; 5], [0.3; 5], (0.45, 0.55));
            let (at, report) = variance(&method(floors, caps, group));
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
                let (relaxed, _) = variance(&method(floors, caps, group));
                let saved = (at - relaxed) / step;
                let price = binding.shadow_price();
                assert!(price >= 0.0, "{seed}: {binding:?}");
                assert!(
                    (saved - price).abs() <= 1e-4 * price + 1e-10,
                    "{seed}: {binding:?} saves {saved}"
                );
                checked += 1;
            }
        }
        // Several limits bind on each draw.
        assert!(checked >= 12, "{checked}");
    }

    /// A report's weights, its variance and the constraints it says bind with their prices,
    /// each to 1e-9, the variance and the prices in units of [`UNIT`], once it's found
    /// optimal with the weights `allocate` returns.
    fn rebalanced(data: &Returns, method: &MinVariance) -> (Vec<f64>, f64, Vec<(Constraint, f64)>) {
        let report = data.run(method).report().unwrap();
        assert_eq!(report.weights(), &data.allocate(method).unwrap());
        assert_eq!(report.status(), Status::Optimal, "{report:?}");
        let rounded = |value: f64| (value * 1e9).round() / 1e9;
        let Some(crate::Objective::Variance(variance)) = report.objective() else {
            panic!("{:?}", report.objective());
        };
        let priced = |binding: &Binding| {
            let price = rounded(binding.shadow_price() / UNIT);
            (binding.constraint().clone(), price)
        };
        (
            report.weights().iter().map(|&w| rounded(w)).collect(),
            rounded(variance / UNIT),
            report.binding().iter().map(priced).collect(),
        )
    }

    #[test]
    fn test_a_turnover_penalty_counts_in_the_variance_reported() {
        // From a half each in A and B, with a penalty of A's variance. Each slope, the weight
        // times its variance plus what it's moved, is the budget's multiplier, 5/12, at
        // (11/24, 11/24, 1/12). The variance there is 258/576 of A's and the penalty 6/576:
        // 11/24 together, which is what's minimized, and reported.
        let data = orthogonal();
        let method = MinVariance::default()
            .current_weights([0.5, 0.5, 0.0])
            .turnover_penalty(UNIT);
        assert_eq!(
            rebalanced(&data, &method),
            (
                vec![0.458333333, 0.458333333, 0.083333333],
                0.458333333,
                vec![(Constraint::Budget, 0.833333333)]
            )
        );
    }

    #[test]
    fn test_a_turnover_cap_is_priced_by_the_variance_a_unit_more_of_it_saves() {
        // From (0.2, 0.2, 0.6), a turnover of 0.4 sells 0.2 of C for 0.1 each of A and B,
        // where the slopes are 0.3, 0.3 and 1.6. Buying costs the cap's multiplier and selling
        // saves it, so it's the 0.65 that brings both to the budget's 0.95: a unit more of
        // turnover would save 1.3 of A's variance.
        let data = orthogonal();
        let capped = |cap: f64| {
            MinVariance::default()
                .current_weights([0.2, 0.2, 0.6])
                .max_turnover(cap)
        };
        assert_eq!(
            rebalanced(&data, &capped(0.4)),
            (
                vec![0.3, 0.3, 0.4],
                0.82,
                vec![(Constraint::Budget, 1.9), (Constraint::Turnover, 1.3)]
            )
        );
        let steps = |cap: f64| data.run(&capped(cap)).report().unwrap().iterations();
        assert!(steps(0.4).unwrap().active_set() > 0);
        // A cap the least variance is within doesn't bind: it turns over 0.98.
        assert_eq!(
            rebalanced(&data, &capped(1.0)),
            (
                vec![0.444444444, 0.444444444, 0.111111111],
                0.444444444,
                vec![(Constraint::Budget, 0.888888889)]
            )
        );
        // A cap of 0 leaves the current weights, with nothing to solve. The slopes there are
        // 0.2, 0.2 and 2.4, so the budget's multiplier is halfway, at 1.3, and the cap's is
        // the 1.1 that either is from it: a first unit of turnover would save 2.2.
        assert_eq!(
            rebalanced(&data, &capped(0.0)),
            (
                vec![0.2, 0.2, 0.6],
                1.52,
                vec![(Constraint::Budget, 2.6), (Constraint::Turnover, 2.2)]
            )
        );
        assert_eq!(steps(0.0).unwrap().total(), 0);
    }
}
