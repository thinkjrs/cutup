//! [`RiskParity`]: equal or budgeted risk contributions.

use super::{correlation, in_null_space};
use crate::certificate;
use crate::problem::{Constraints, Objective, Problem};
use crate::solver::{Steps, newton};
use crate::{
    Allocation, Context, CovarianceConfig, CutupError, PerAsset, Returns, Solution, Weights, asset,
};
use nalgebra::{DMatrix, DVector};

#[cfg(feature = "serde")]
mod serde_impl;

/// The risk parity (equal risk contribution) portfolio, or risk budgeting with
/// [`RiskParity::risk_budgets`]: long-only weights where asset `i` contributes the share `bᵢ`
/// of the portfolio's variance, `wᵢ (Σw)ᵢ / wᵀΣw = bᵢ / Σⱼ bⱼ`. With equal budgets, the default,
/// every asset contributes the same share.
///
/// Unlike [`InverseVolatility`](crate::InverseVolatility), which gives equal risk contributions
/// when the assets are uncorrelated, or when every pair of them is equally correlated, this
/// accounts for every correlation. The weights are the unique solution, found by minimizing
/// `½ yᵀΣy − Σᵢ bᵢ ln yᵢ` over `y > 0` with Newton's method and a backtracking line search
/// (Spinu, 2013), then normalizing `y` to sum to 1. The result doesn't depend on the scale of
/// the returns or of the budgets.
///
/// The solution exists whenever every long-only portfolio has positive variance, which holds
/// when Σ is invertible and also for most singular Σ. When some long-only portfolio has zero
/// variance, a [`CutupError::SingularCovariance`] is returned; shrinkage or regularization
/// removes it. Risk budgets can span many orders of magnitude, up to about 10¹⁴ between the
/// largest and the smallest, beyond which the solver may stop early with
/// [`CutupError::NotConverged`].
///
/// The weights are positive and sum to 1.
///
/// # Errors
///
/// * [`CutupError::InvalidConfig`] if the covariance settings are invalid.
/// * [`CutupError::InvalidAssetValue`] if a risk budget isn't positive and finite.
/// * [`CutupError::DimensionMismatch`] if the risk budgets don't have one entry per asset.
/// * [`CutupError::UnknownAsset`] or [`CutupError::DuplicateAsset`] if a setting names an
///   asset that isn't in the data, or names one twice.
/// * [`CutupError::NotSupported`] for
///   [Ledoit-Wolf shrinkage](crate::CovarianceConfig::ledoit_wolf) of an exponentially weighted
///   covariance, a semicovariance or a [given covariance](crate::CovarianceConfig::matrix): its
///   intensity is for the sample covariance.
/// * [`CutupError::DimensionMismatch`], with the field `covariance`, if a
///   [given covariance](crate::CovarianceConfig::matrix) doesn't have one row per asset.
/// * [`CutupError::ZeroVariance`] if any asset's returns have zero variance and neither
///   shrinkage nor regularization is applied.
/// * [`CutupError::NonFiniteCovariance`] if the adjusted covariance isn't finite.
/// * [`CutupError::SingularCovariance`] if some long-only portfolio has zero variance.
/// * [`CutupError::NotConverged`] if the solver stops early, which takes risk budgets more
///   than about 10¹⁴ apart.
///
/// # Report
///
/// A [run](Returns::run)'s report has the status [`Converged`](crate::Status::Converged):
/// the weights are where an iteration stopped, not a program's optimum, so there's no
/// objective and nothing binds. Its [`kkt`](crate::Report::kkt) has one residual, in
/// `stationarity`: how far another step would have moved any weight, relative to it, as
/// last measured. The iterations are Newton's.
///
/// ```
/// use cutup::{Returns, RiskParity, Status};
///
/// let data = Returns::new(&[
///      [ 0.010, -0.020,  0.005],
///      [-0.004,  0.015,  0.002],
///      [ 0.007,  0.003, -0.006],
///      [ 0.002, -0.001,  0.004],
///      [-0.003,  0.006,  0.001],
/// ])?;
/// let report = data.run(&RiskParity::default()).report()?;
/// assert_eq!(report.status(), Status::Converged);
/// assert_eq!(report.objective(), None);
/// assert!(report.iterations().unwrap().newton() > 0);
/// assert!(report.kkt().unwrap().stationarity() <= 1e-9);
/// # Ok::<(), cutup::CutupError>(())
/// ```
///
/// # Example
///
/// ```
/// use cutup::{Returns, RiskParity};
///
/// // Uncorrelated assets with volatilities in the ratio 1 : 2.
/// let returns = [
///      [ 0.01,  0.02],
///      [-0.01, -0.02],
///      [ 0.01, -0.02],
///      [-0.01,  0.02],
/// ];
/// let data = Returns::new(&returns)?;
///
/// // Equal budgets: weights in inverse proportion to volatility, 2 : 1.
/// let weights = data.allocate(&RiskParity::default())?;
/// assert!((weights[0] - 2.0 / 3.0).abs() < 1e-12);
///
/// // Budgets 1 : 4: wᵢ ∝ sqrt(bᵢ) / σᵢ, so 1 : 1.
/// let weights = data.allocate(&RiskParity::default().risk_budgets([1.0, 4.0]))?;
/// assert!((weights[0] - 0.5).abs() < 1e-12);
/// # Ok::<(), cutup::CutupError>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(as = "serde_impl::Wire"))]
#[non_exhaustive]
#[must_use]
pub struct RiskParity {
    risk_budgets: Option<PerAsset>,
    covariance: CovarianceConfig,
}

impl RiskParity {
    /// Sets each asset's share of the portfolio's risk, [one per asset](PerAsset) in column
    /// order or by asset. Only the ratios matter, so they needn't sum to 1. Defaults to the same
    /// share for every asset.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{Returns, RiskParity};
    ///
    /// let returns = [
    ///     [ 0.010, -0.020,  0.005],
    ///     [-0.004,  0.015,  0.002],
    ///     [ 0.007,  0.003, -0.006],
    ///     [ 0.002, -0.001,  0.004],
    ///     [-0.003,  0.006,  0.001],
    /// ];
    /// let data = Returns::new(&returns)?.labeled(["A", "B", "C"])?;
    ///
    /// // Each asset's share of the variance is its budget's share of the total.
    /// let weights = data.allocate(&RiskParity::default().risk_budgets([1.0, 2.0, 3.0]))?;
    /// let stats = data.stats(&weights)?;
    /// let shares = stats.risk_contributions().unwrap();
    /// for (share, budget) in shares.iter().zip([1.0, 2.0, 3.0]) {
    ///     assert!((share - budget / 6.0).abs() < 1e-12);
    /// }
    ///
    /// // The same, by asset and scaled.
    /// let by_asset = RiskParity::default().risk_budgets([("C", 30.0), ("A", 10.0), ("B", 20.0)]);
    /// let scaled = data.allocate(&by_asset)?;
    /// assert!(scaled.iter().zip(weights.iter()).all(|(a, b)| (a - b).abs() < 1e-12));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn risk_budgets(mut self, risk_budgets: impl Into<PerAsset>) -> Self {
        self.risk_budgets = Some(risk_budgets.into());
        self
    }

    covariance_setters!(RiskParity, "RiskParity::default()");
}

impl Allocation for RiskParity {
    fn allocate(&self, data: &Returns) -> Result<Weights, CutupError> {
        let budgets = data.resolve("risk_budgets", self.risk_budgets.as_ref())?;
        let mut steps = Steps::default();
        let (weights, _) = data.risk_parity(budgets.as_ref(), &self.covariance, &mut steps)?;
        Ok(weights)
    }

    fn solve(&self, data: &Returns, context: &mut Context<'_>) -> Result<Solution, CutupError> {
        // A run has no options for a method to read yet.
        let _ = context;
        let budgets = data.resolve("risk_budgets", self.risk_budgets.as_ref())?;
        let mut steps = Steps::default();
        let (weights, decrement) =
            data.risk_parity(budgets.as_ref(), &self.covariance, &mut steps)?;
        // The decrement bounds the square of how far a step would still move each weight,
        // relative to it: its root is that distance.
        let warnings = certificate::warnings(data, &self.covariance, false);
        Ok(Solution::converged(
            weights,
            steps,
            decrement.sqrt(),
            warnings,
        ))
    }
}

impl Returns {
    /// The risk budgeting portfolio, for [`RiskParity`], with the decrement Newton's method
    /// stopped at: see [`newton::Converged::decrement`]. Its iterations count in `steps`.
    fn risk_parity(
        &self,
        risk_budgets: Option<&DVector<f64>>,
        covariance: &CovarianceConfig,
        steps: &mut Steps,
    ) -> Result<(Weights, f64), CutupError> {
        let n = self.cov_matrix.ncols();
        let budgets = match risk_budgets {
            Some(b) if b.len() != n => {
                return Err(CutupError::DimensionMismatch {
                    field: "risk_budgets",
                    expected: n,
                    actual: b.len(),
                });
            }
            Some(b) => {
                asset::check_values("risk_budgets", &self.labels, b.as_slice(), |b| {
                    b.is_finite() && b > 0.0
                })?;
                b.clone()
            }
            None => DVector::from_element(n, 1.0),
        };
        let cov = self.adjusted_covariance(covariance)?;
        let (w, decrement) = Returns::risk_budget_weights(&cov, &budgets, steps)?;
        Ok((self.weights(w.iter().copied().collect()), decrement))
    }

    /// Minimizes `f(y) = ½ yᵀΣy − bᵀ ln y` over `y > 0` with [`newton::solve`] and returns
    /// `y / 1ᵀy`, with the decrement the iteration stopped at. Its iterations count in `steps`.
    ///
    /// At the minimum, `yᵢ (Σy)ᵢ = bᵢ`, so the normalized `y` has the budgeted risk
    /// contributions. `f` is unbounded below exactly when a long-only `d` has `dᵀΣd = 0`: then
    /// `y` grows along `d`, and the normalized `y` approaches that zero-variance portfolio until
    /// the iteration breaks down. A failed iteration is classified by the variance of its last
    /// normalized `y`.
    ///
    /// The iteration runs on the correlation matrix `C`, in units `u = diag(σ)y`, where the
    /// risk contributions `uᵢ(Cu)ᵢ = yᵢ(Σy)ᵢ` are the same. The weights are then `u / σ`,
    /// normalized. That makes the tolerances independent of each asset's units.
    fn risk_budget_weights(
        cov: &DMatrix<f64>,
        budgets: &DVector<f64>,
        steps: &mut Steps,
    ) -> Result<(DVector<f64>, f64), CutupError> {
        let n = cov.ncols();
        let (sigma, volatilities) = correlation(cov)?;
        // Scaling b to a sum of 1 makes the tolerances below independent of its scale, and
        // doesn't change the normalized solution. Dividing b by its largest entry first keeps
        // the sum from overflowing.
        let b = budgets / budgets.max();
        let b = &b / b.sum();
        let failed = |y: &DVector<f64>| {
            let w = y / y.sum();
            if w.dot(&(&sigma * &w)) <= 1e-12 {
                CutupError::SingularCovariance
            } else {
                CutupError::NotConverged
            }
        };
        // When a long-only portfolio has zero variance, rounding can stall the iteration on
        // that direction, or let it converge on the rounding left in a singular C. So y is
        // checked with max diversification's null-space cutoff before it's returned.
        let finish = |u: &DVector<f64>| {
            if in_null_space(&sigma, u)? {
                return Err(CutupError::SingularCovariance);
            }
            let w = u.component_div(&volatilities);
            Ok(&w / w.sum())
        };

        // Start from inverse volatility, scaled so that yᵀΣy = 1 as at the solution.
        let mut y = sigma.diagonal().map(|v| 1.0 / v.sqrt());
        let start_variance = y.dot(&(&sigma * &y));
        if start_variance.is_nan() || start_variance <= 1e-12 * y.norm_squared() {
            return Err(CutupError::SingularCovariance);
        }
        y /= start_variance.sqrt();

        let problem = Problem::new(
            Objective {
                barrier: Some(b),
                ..Objective::quadratic(sigma.clone(), DVector::zeros(n))
            },
            Constraints::bounds(DVector::zeros(n), DVector::from_element(n, f64::INFINITY)),
        );
        match newton::solve(&problem, y, steps) {
            Ok(converged) => Ok((finish(&converged.y)?, converged.decrement)),
            Err(y) => Err(failed(&y)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::InverseVolatility;
    use crate::test_support::{
        assert_weights_close, collinear_returns, full_rank_prices, rank_one_returns, risk_shares,
    };
    use nalgebra::dmatrix;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn test_risk_parity_equalizes_risk_contributions() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let weights = allocator.allocate(&RiskParity::default()).unwrap();
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(weights.iter().all(|&w| w > 0.0));
        for share in risk_shares(&allocator, &weights) {
            assert!((share - 1.0 / 3.0).abs() < 1e-12, "{share}");
        }
    }

    #[test]
    fn test_risk_parity_meets_risk_budgets() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        // Spanning eight orders of magnitude, and not summing to 1.
        let budgets = [1e-8, 3.0, 1.0];
        let risk_parity =
            RiskParity::default().risk_budgets(DVector::from_row_slice(&budgets).as_slice());
        let weights = allocator.allocate(&risk_parity).unwrap();
        let total: f64 = budgets.iter().sum();
        for (share, budget) in risk_shares(&allocator, &weights).iter().zip(budgets) {
            assert!(
                (share - budget / total).abs() < 1e-12,
                "{share} vs {}",
                budget / total
            );
        }
    }

    #[test]
    fn test_risk_parity_converges_below_rounding_noise() {
        // Found by the property tests: near the solution the decrease a line search checks
        // for is below the rounding in the objective, so only full Newton steps finish.
        let returns = DMatrix::from_column_slice(
            5,
            2,
            &[
                -0.011054998419255687,
                0.02268592417867769,
                0.028346158812172808,
                -0.04316318369020081,
                0.04868903549835187,
                -0.01337776138331863,
                0.012639084624998789,
                -0.04497829673506405,
                -0.030576298169914445,
                -0.04666742643312797,
            ],
        );
        let allocator = Returns::returns_matrix(returns).unwrap();
        let risk_parity = RiskParity::default()
            .risk_budgets(
                DVector::from_row_slice(&[0.8571666963481355, 0.45606979884293564]).as_slice(),
            )
            .covariance(CovarianceConfig::default().shrinkage(0.29613802865778266));
        assert!(allocator.allocate(&risk_parity).is_ok());
    }

    #[test]
    fn test_risk_parity_extreme_budgets() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let budgets =
            |b: &[f64]| RiskParity::default().risk_budgets(DVector::from_row_slice(b).as_slice());
        // Budgets whose sum overflows give the same weights as equal budgets.
        assert_weights_close(
            &allocator
                .allocate(&budgets(&[1e308, 1e308, 1e308]))
                .unwrap(),
            &allocator.allocate(&RiskParity::default()).unwrap(),
            1e-15,
        );
        // Budgets 10¹⁴ apart still converge.
        let weights = allocator.allocate(&budgets(&[1.0, 1e-14, 1e-14])).unwrap();
        let shares = risk_shares(&allocator, &weights);
        // Rounding in (Σw)ᵢ limits a tiny share's relative accuracy, so compare absolutely.
        for (share, budget) in shares.iter().zip([1.0, 1e-14, 1e-14]) {
            assert!((share - budget).abs() < 1e-12, "{share} vs {budget}");
        }
        // Far beyond that the solver can stop early, which isn't a singular covariance.
        assert_eq!(
            allocator.allocate(&budgets(&[1.0, 1e-200, 1.0])),
            Err(CutupError::NotConverged)
        );
    }

    #[test]
    fn a_report_says_where_the_iteration_stopped_on_every_dataset() {
        let mut reports = 0;
        for (name, data) in crate::test_support::datasets() {
            let n = data.labels().len();
            let rising: Vec<f64> = (1..=n).map(|i| i as f64).collect();
            for budgets in [None, Some(rising)] {
                let method = match &budgets {
                    None => RiskParity::default(),
                    Some(budgets) => RiskParity::default().risk_budgets(budgets.as_slice()),
                };
                // Some datasets have a long-only portfolio that doesn't vary.
                let Ok(weights) = data.allocate(&method) else {
                    continue;
                };
                let report = data.run(&method).report().unwrap();
                let what = format!("{name} {budgets:?} {report:?}");
                assert_eq!(report.weights(), &weights, "{what}");
                assert_eq!(report.status(), crate::Status::Converged, "{what}");
                assert_eq!(report.objective(), None, "{what}");
                assert_eq!(report.binding(), [], "{what}");
                let iterations = report.iterations().unwrap();
                assert!(iterations.newton() > 0, "{what}");
                assert_eq!((iterations.active_set(), iterations.simplex()), (0, 0));

                // Only how far the iteration was from standing still is a residual, and it
                // stopped within the tolerance.
                let kkt = report.kkt().unwrap();
                assert_eq!(
                    (kkt.primal(), kkt.dual(), kkt.complementarity()),
                    (0.0, 0.0, 0.0)
                );
                let residual = kkt.stationarity();
                assert!((0.0..=1e-9).contains(&residual), "{what}");
                assert!(kkt.within_tolerance(), "{what}");
                // Each asset's share of the variance is its budget's share, as nearly as a
                // step that far could leave it: a weight off by `r` of itself moves a share
                // by about twice that, and the others' by as much again.
                let total: f64 = budgets.as_ref().map_or(n as f64, |b| b.iter().sum());
                let shares = risk_shares(&data, &weights);
                for (i, share) in shares.iter().enumerate() {
                    let want = budgets.as_ref().map_or(1.0, |b| b[i]) / total;
                    let off = (share - want).abs();
                    assert!(off <= (4.0 * residual + 1e-12) * want, "{i} {off} {what}");
                }

                let (periods, assets) = (data.period_count(), n);
                let too_few = crate::Warning::TooFewPeriods { periods, assets };
                let expected = if periods <= assets {
                    vec![too_few]
                } else {
                    vec![]
                };
                assert_eq!(report.warnings(), expected, "{what}");
                reports += 1;
            }
        }
        assert!(reports > 10, "{reports}");
    }

    #[test]
    fn a_report_s_residual_is_the_root_of_the_decrement_it_stopped_at() {
        let data = Returns::prices_matrix(full_rank_prices()).unwrap();
        let budgets = [1.0, 2.0, 5.0];
        let method = RiskParity::default().risk_budgets(budgets.as_slice());
        let cov = data
            .adjusted_covariance(&CovarianceConfig::default())
            .unwrap();
        let mut steps = Steps::default();
        let (weights, decrement) =
            Returns::risk_budget_weights(&cov, &DVector::from_vec(budgets.to_vec()), &mut steps)
                .unwrap();
        // The solver's own measure, which it stops for below 1e-20.
        assert!(decrement > 0.0 && decrement < 1e-20, "{decrement}");
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.weights().as_slice(), weights.as_slice());
        assert_eq!(report.kkt().unwrap().stationarity(), decrement.sqrt());
        // Every iteration, and nothing else.
        assert!((2..20).contains(&steps.newton), "{steps:?}");
        assert_eq!(report.iterations().unwrap().newton(), steps.newton);
        assert_eq!(report.iterations().unwrap().total(), steps.newton);
        // `allocate` takes the same steps to the same weights.
        assert_eq!(data.allocate(&method).unwrap(), *report.weights());
    }

    #[test]
    fn a_report_warns_of_too_few_periods_unless_the_covariance_is_given() {
        // Two periods of three assets. Shrunk, their covariance has full rank, and is
        // still an estimate from two periods.
        let data = Returns::returns_matrix(rank_one_returns()).unwrap();
        let report = data
            .run(&RiskParity::default().shrinkage(0.5))
            .report()
            .unwrap();
        assert_eq!(report.status(), crate::Status::Converged);
        let too_few = crate::Warning::TooFewPeriods {
            periods: 2,
            assets: 3,
        };
        assert_eq!(report.warnings(), [too_few], "{report:?}");
        // A covariance that isn't theirs has no part of how few they are.
        let given =
            CovarianceConfig::matrix(&[[0.0004, 0.0, 0.0], [0.0, 0.0009, 0.0], [0.0, 0.0, 0.0016]])
                .unwrap();
        let report = data
            .run(&RiskParity::default().covariance(given))
            .report()
            .unwrap();
        assert_eq!(report.status(), crate::Status::Converged);
        assert_eq!(report.warnings(), [], "{report:?}");
        // Uncorrelated, so the weights are in inverse proportion to the volatilities.
        let weights = report.weights();
        assert!((weights[0] / weights[1] - 1.5).abs() < 1e-12, "{weights:?}");
    }

    #[test]
    fn a_report_fails_as_the_weights_do() {
        let data = Returns::prices_matrix(full_rank_prices()).unwrap();
        let far = RiskParity::default().risk_budgets([1.0, 1e-200, 1.0].as_slice());
        assert!(matches!(
            data.run(&far).report(),
            Err(CutupError::NotConverged)
        ));
        let negative = RiskParity::default().risk_budgets([1.0, -1.0, 1.0].as_slice());
        assert_eq!(
            data.run(&negative).report().err(),
            data.allocate(&negative).err()
        );
    }

    #[test]
    fn test_risk_parity_stops_once_an_iteration_repeats() {
        // With budgets 10²⁰⁰ apart, the decrease the line search asks for rounds away within a
        // few iterations, and the step it then accepts leaves y exactly as it is. Every
        // iteration after that would be the same one, so the solver stops once it sees one
        // repeat, not at its cap of 500.
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let budgets = RiskParity::default().risk_budgets([1.0, 1e-200, 1.0].as_slice());
        assert_eq!(allocator.allocate(&budgets), Err(CutupError::NotConverged));
        let cov = allocator
            .adjusted_covariance(&CovarianceConfig::default())
            .unwrap();
        let mut steps = Steps::default();
        let stopped = Returns::risk_budget_weights(
            &cov,
            &DVector::from_vec(vec![1.0, 1e-200, 1.0]),
            &mut steps,
        );
        assert_eq!(stopped, Err(CutupError::NotConverged));
        let iterations = steps.newton;
        assert!((1..20).contains(&iterations), "{iterations}");
    }

    #[test]
    fn test_risk_parity_two_assets_is_inverse_volatility() {
        // With two assets, equal contributions mean w₀σ₀ = w₁σ₁ whatever the correlation.
        let allocator =
            Returns::prices_matrix(full_rank_prices().columns(0, 2).into_owned()).unwrap();
        assert_weights_close(
            &allocator.allocate(&RiskParity::default()).unwrap(),
            &allocator.allocate(&InverseVolatility).unwrap(),
            1e-12,
        );
    }

    #[test]
    fn test_risk_parity_ignores_return_and_budget_scale() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let scaled = Returns::returns_matrix(&allocator.returns * 1e-3).unwrap();
        let budgets = DVector::from_row_slice(&[1.0, 2.0, 3.0]);
        let risk_parity = RiskParity::default().risk_budgets(budgets.as_slice());
        let scaled_risk_parity = RiskParity::default().risk_budgets((budgets * 7.0).as_slice());
        assert_weights_close(
            &allocator.allocate(&risk_parity).unwrap(),
            &scaled.allocate(&scaled_risk_parity).unwrap(),
            1e-12,
        );
    }

    #[test]
    fn test_risk_parity_on_singular_covariance() {
        // Positively collinear assets have a singular Σ, but every long-only portfolio is risky.
        let allocator = Returns::returns_matrix(collinear_returns()).unwrap();
        let weights = allocator.allocate(&RiskParity::default()).unwrap();
        assert_weights_close(&weights, &Weights::from(vec![2.0 / 3.0, 1.0 / 3.0]), 1e-12);

        // Here the long-only portfolio (1, 1, 1) / 3 has zero variance.
        let allocator = Returns::returns_matrix(rank_one_returns()).unwrap();
        assert_eq!(
            allocator.allocate(&RiskParity::default()),
            Err(CutupError::SingularCovariance)
        );
        let risk_parity =
            RiskParity::default().covariance(CovarianceConfig::default().shrinkage(0.3));
        let weights = allocator.allocate(&risk_parity).unwrap();
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(weights.iter().all(|&w| w > 0.0));
    }

    #[test]
    fn test_risk_parity_anti_correlated_pair() {
        let returns = dmatrix![0.01, -0.01; -0.02, 0.02; 0.015, -0.015];
        let allocator = Returns::returns_matrix(returns).unwrap();
        assert_eq!(
            allocator.allocate(&RiskParity::default()),
            Err(CutupError::SingularCovariance)
        );
        let risk_parity =
            RiskParity::default().covariance(CovarianceConfig::default().regularization(1e-6));
        let weights = allocator.allocate(&risk_parity).unwrap();
        assert_weights_close(&weights, &Weights::from(vec![0.5, 0.5]), 1e-12);

        // Regularization of 5e-13 of the variance leaves the correlation that far from −1,
        // and the inverse volatility portfolio the iteration starts from with a variance of
        // 5e-13 of its size: under the 1e-12 that counts as none.
        let variance = allocator.cov_matrix[(0, 0)];
        let risk_parity = RiskParity::default().regularization(5e-13 * variance);
        assert_eq!(
            allocator.allocate(&risk_parity),
            Err(CutupError::SingularCovariance)
        );
    }

    #[test]
    fn test_risk_parity_rejects_invalid_config() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let budgets =
            |b: &[f64]| RiskParity::default().risk_budgets(DVector::from_row_slice(b).as_slice());
        assert_eq!(
            allocator.allocate(&budgets(&[1.0, 1.0])),
            Err(CutupError::DimensionMismatch {
                field: "risk_budgets",
                expected: 3,
                actual: 2
            })
        );
        for bad in [0.0, -1.0, f64::INFINITY] {
            assert_eq!(
                allocator.allocate(&budgets(&[1.0, bad, 1.0])),
                Err(CutupError::InvalidAssetValue {
                    field: "risk_budgets",
                    column: 1,
                    asset: "1".into(),
                    value: bad
                })
            );
        }
        assert!(matches!(
            allocator.allocate(&budgets(&[1.0, 1.0, f64::NAN])),
            Err(CutupError::InvalidAssetValue {
                field: "risk_budgets",
                column: 2,
                ..
            })
        ));
        let risk_parity =
            RiskParity::default().covariance(CovarianceConfig::default().shrinkage(2.0));
        assert_eq!(
            allocator.allocate(&risk_parity),
            Err(CutupError::InvalidConfig {
                field: "shrinkage",
                value: 2.0
            })
        );
    }

    #[test]
    fn test_risk_parity_rejects_zero_variance() {
        let returns = dmatrix![0.01, 0.0; -0.02, 0.0; 0.03, 0.0];
        let allocator = Returns::returns_matrix(returns).unwrap();
        assert_eq!(
            allocator.allocate(&RiskParity::default()),
            Err(CutupError::ZeroVariance {
                column: 1,
                asset: "1".into()
            })
        );
        // Regularization gives the constant asset a variance, and nearly all the weight.
        let risk_parity =
            RiskParity::default().covariance(CovarianceConfig::default().regularization(1e-8));
        let weights = allocator.allocate(&risk_parity).unwrap();
        assert!(weights[1] > 0.99);
    }
}
