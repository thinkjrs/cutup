//! [`MaxDiversification`]: the maximum diversification portfolio.

use super::{Ratio, long_only_max_ratio};
use crate::report::{Objective, Reporting};
use crate::solver::Steps;
use crate::{Allocation, Context, CovarianceConfig, CutupError, Returns, Solution, Weights};

#[cfg(feature = "serde")]
mod serde_impl;

/// The maximum diversification portfolio (Choueifaty and Coignard, 2008): maximize the
/// diversification ratio `σᵀw / sqrt(wᵀΣw)` subject to `1ᵀw = 1` and `w ≥ 0`, where `σ` holds
/// the assets' volatilities.
///
/// The ratio is the weighted average volatility over the portfolio's volatility, which is at least
/// 1, and is 1 only when the held assets are perfectly correlated. It is long-only by definition.
/// This is the long-only [`MaxSharpe`](crate::MaxSharpe) problem with `σ` in place of the excess
/// returns, solved the same way: with `y = w / σᵀw`, minimize `yᵀΣy` subject to `σᵀy = 1` and
/// `y ≥ 0`, then `w = y / 1ᵀy`. The solver works in correlation units `diag(σ)·y`, where that is
/// minimizing `vᵀCv` for the correlation matrix `C` subject to `1ᵀv = 1`, so assets whose
/// volatilities differ by many orders of magnitude stay accurate. For uncorrelated assets it is
/// inverse volatility weighting. With shrinkage or regularization, the volatilities are those of
/// the adjusted covariance.
///
/// When Σ is singular, several portfolios can share the maximum, and which one is returned
/// depends on the solver's path. Add shrinkage for a unique answer.
///
/// # Errors
///
/// * [`CutupError::InvalidConfig`] if `regularization` is negative or not finite,
///   `shrinkage` is outside `[0, 1]`, or the half-life, decay or threshold of the covariance's
///   estimate is invalid.
/// * [`CutupError::NotSupported`] for
///   [Ledoit-Wolf shrinkage](crate::CovarianceConfig::ledoit_wolf) of an exponentially weighted
///   covariance, a semicovariance or a [given covariance](crate::CovarianceConfig::matrix): its
///   intensity is for the sample covariance.
/// * [`CutupError::DimensionMismatch`], with the field `covariance`, if a
///   [given covariance](crate::CovarianceConfig::matrix) doesn't have one row per asset.
/// * [`CutupError::ZeroVariance`] if any asset's returns have zero variance and neither
///   shrinkage nor regularization is applied.
/// * [`CutupError::NonFiniteCovariance`] if the adjusted covariance isn't finite.
/// * [`CutupError::SingularCovariance`] if some long-only portfolio has no variance (in the
///   correlation matrix's null space, with the cutoff of long-short
///   [`MaxSharpe`](crate::MaxSharpe)), so the ratio has no upper bound, or no finite weights can be
///   computed.
/// * [`CutupError::NotConverged`] if the solver stops early, which only extreme inputs should
///   cause.
///
/// # Example
///
/// ```
/// use cutup::{MaxDiversification, Returns};
///
/// // Uncorrelated assets, with volatilities in the ratio 1 : 2 : 4.
/// let returns = [
///      [ 0.01,  0.02,  0.04],
///      [-0.01,  0.02, -0.04],
///      [ 0.01, -0.02, -0.04],
///      [-0.01, -0.02,  0.04],
/// ];
/// let data = Returns::new(&returns)?;
/// let weights = data.allocate(&MaxDiversification::default())?;
///
/// // Inverse volatility: 4 : 2 : 1.
/// for (w, expected) in weights.iter().zip([4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0]) {
///     assert!((w - expected).abs() < 1e-12);
/// }
///
/// // Fewer observations than assets: some long-only portfolio has no variance.
/// let data = Returns::new(&[
///      [ 0.01, -0.02,  0.03],
///      [-0.01,  0.02, -0.03],
/// ])?;
/// assert!(data.allocate(&MaxDiversification::default()).is_err());
/// assert!(data.allocate(&MaxDiversification::default().shrinkage(0.3)).is_ok());
/// # Ok::<(), cutup::CutupError>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(as = "serde_impl::Wire"))]
#[non_exhaustive]
#[must_use]
pub struct MaxDiversification {
    covariance: CovarianceConfig,
}

impl MaxDiversification {
    covariance_setters!(MaxDiversification, "MaxDiversification::default()");
}

impl Allocation for MaxDiversification {
    fn allocate(&self, data: &Returns) -> Result<Weights, CutupError> {
        let (ratio, _) = data.max_diversification(&self.covariance, &mut Steps::default())?;
        Ok(data.weights(ratio.weights))
    }

    fn solve(&self, data: &Returns, context: &mut Context<'_>) -> Result<Solution, CutupError> {
        // A run has no options for a method to read yet.
        let _ = context;
        let mut reporting = Reporting::new(data).leaning_on(&self.covariance);
        let (ratio, highest) = data.max_diversification(&self.covariance, reporting.steps())?;
        let reported = (
            Objective::DiversificationRatio as fn(f64) -> Objective,
            highest,
        );
        // The weighted volatilities have no rate taken off them.
        let (objective, certified) = ratio.certified(data, reported, 0.0);
        Ok(reporting.optimum(data.weights(ratio.weights), objective, certified))
    }
}

impl Returns {
    /// The maximum diversification portfolio, for [`MaxDiversification`], with the highest
    /// volatility, which the others are in units of.
    fn max_diversification(
        &self,
        covariance: &CovarianceConfig,
        steps: &mut Steps,
    ) -> Result<(Ratio, f64), CutupError> {
        let cov = self.adjusted_covariance(covariance)?;
        let volatilities = cov.diagonal().map(f64::sqrt);
        let (best, highest) = volatilities.argmax();
        let ratio = long_only_max_ratio(&cov, &(volatilities / highest), best, steps)?
            .ok_or(CutupError::SingularCovariance)?;
        Ok((ratio, highest))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{
        assert_weights_close, collinear_returns, full_rank_prices, rank_one_returns,
    };
    use crate::{InverseVariance, InverseVolatility, MaxSharpe, MinVariance, RiskParity};
    use nalgebra::{DMatrix, DVector, dmatrix, dvector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn test_max_diversification_matches_closed_form() {
        // When every asset is held, the optimum is v ∝ C⁻¹1 for the correlation matrix C, and
        // w ∝ v / σ. These correlations are unequal, so it isn't inverse volatility.
        let returns = dmatrix![
            0.01, 0.02, -0.01;
            -0.02, 0.01, 0.02;
            0.03, 0.01, 0.01;
            -0.01, -0.03, 0.0;
            0.0, 0.01, -0.02
        ];
        let allocator = Returns::returns_matrix(returns).unwrap();
        let cov = &allocator.cov_matrix;
        let sigma = cov.diagonal().map(f64::sqrt);
        let correlation = DMatrix::from_fn(3, 3, |i, j| cov[(i, j)] / (sigma[i] * sigma[j]));
        let v = correlation
            .lu()
            .solve(&DVector::from_element(3, 1.0))
            .unwrap();
        assert!(v.iter().all(|&v| v > 0.0), "{v}");
        let w = v.component_div(&sigma);
        let expected = Weights::from((&w / w.sum()).iter().copied().collect::<Vec<_>>());

        let weights = allocator.allocate(&MaxDiversification::default()).unwrap();
        assert_weights_close(&weights, &expected, 1e-12);
        assert_weights_close(
            &weights,
            &Weights::from(vec![0.29228043, 0.23774194, 0.46997763]),
            1e-8,
        );
    }

    #[test]
    fn test_volatilities_far_apart() {
        // Two uncorrelated assets have closed forms however far apart their volatilities are:
        // inverse volatility for max diversification and risk parity, inverse variance for
        // min variance, and (μᵢ / σᵢ²)-weighting for max Sharpe. Solving on Σ in raw units
        // got these wrong, or returned errors, at a gap of 1e8. The unit-free methods are
        // accurate relative to each weight. Min variance's weights are about 1 and s², so only
        // absolute accuracy means anything for the small one.
        let close = |weights: &Weights, expected: &Weights, s: f64| {
            for (w, e) in weights.iter().zip(expected.iter()) {
                assert!(
                    (w - e).abs() <= 1e-12 * e,
                    "s = {s}: {weights:?} vs {expected:?}"
                );
            }
        };
        let absolute = |weights: &Weights, expected: &Weights, s: f64| {
            for (w, e) in weights.iter().zip(expected.iter()) {
                assert!(
                    (w - e).abs() <= 1e-15,
                    "s = {s}: {weights:?} vs {expected:?}"
                );
            }
        };
        for s in [1e-4, 1e-8, 1e-12] {
            let returns = dmatrix![1.0, s; -1.0, s; 1.0, -s; -1.0, -s];
            let allocator = Returns::returns_matrix(returns).unwrap();
            let inverse_volatility = allocator.allocate(&InverseVolatility).unwrap();
            let inverse_variance = allocator.allocate(&InverseVariance).unwrap();
            close(
                &allocator.allocate(&MaxDiversification::default()).unwrap(),
                &inverse_volatility,
                s,
            );
            close(
                &allocator.allocate(&RiskParity::default()).unwrap(),
                &inverse_volatility,
                s,
            );
            absolute(
                &allocator
                    .allocate(&MinVariance::default().allow_short())
                    .unwrap(),
                &inverse_variance,
                s,
            );
            absolute(
                &allocator.allocate(&MinVariance::default()).unwrap(),
                &inverse_variance,
                s,
            );

            // Equal Sharpe ratios: μᵢ ∝ σᵢ gives weights ∝ 1 / σᵢ.
            let max_sharpe =
                MaxSharpe::default().expected_returns(dvector![0.1, 0.1 * s].as_slice());
            close(
                &allocator
                    .allocate(&max_sharpe.clone().allow_short())
                    .unwrap(),
                &inverse_volatility,
                s,
            );
            close(
                &allocator.allocate(&max_sharpe).unwrap(),
                &inverse_volatility,
                s,
            );
        }
    }

    #[test]
    fn test_max_diversification_with_variances_too_small_to_invert() {
        // Uncorrelated assets with volatilities in the ratio 1 : 2 : 4 get inverse volatility
        // weights whatever the scale of their returns. At 1e-155 the variances are near
        // 1e-309, and one over the largest is past f64::MAX: the volatilities are divided by
        // the largest, so the most volatile asset's is 1 and one unit of it meets the
        // constraint as it stands.
        let x = 1e-155;
        let returns = dmatrix![
            x, 2.0 * x, 4.0 * x;
            -x, 2.0 * x, -4.0 * x;
            x, -2.0 * x, -4.0 * x;
            -x, -2.0 * x, 4.0 * x
        ];
        let allocator = Returns::returns_matrix(returns).unwrap();
        assert!(allocator.cov_matrix[(2, 2)] < 1.0 / f64::MAX);
        let weights = allocator.allocate(&MaxDiversification::default()).unwrap();
        assert_weights_close(
            &weights,
            &Weights::from(vec![4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0]),
            1e-12,
        );
    }

    #[test]
    fn test_max_diversification_on_singular_covariance() {
        // [4/7, 0, 3/7] is long-only with zero variance, so the ratio has no upper bound.
        let allocator = Returns::returns_matrix(rank_one_returns()).unwrap();
        assert_eq!(
            allocator.allocate(&MaxDiversification::default()),
            Err(CutupError::SingularCovariance)
        );

        // Shrinkage gives every portfolio some variance.
        let config = CovarianceConfig::default().shrinkage(0.3);
        let weights = allocator
            .allocate(&MaxDiversification::default().covariance(config))
            .unwrap();
        assert!(weights.iter().all(|&w| w >= 0.0), "{weights:?}");
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        // The collinear pair's zero-variance hedge shorts one asset, so long-only the ratio
        // is bounded: every mix of perfectly correlated assets has a ratio of 1.
        let allocator = Returns::returns_matrix(collinear_returns()).unwrap();
        let weights = allocator.allocate(&MaxDiversification::default()).unwrap();
        assert!(weights.iter().all(|&w| w >= 0.0), "{weights:?}");
    }

    #[test]
    fn test_max_diversification_rejects_bad_input() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let config = CovarianceConfig::default().shrinkage(1.5);
        assert_eq!(
            allocator.allocate(&MaxDiversification::default().covariance(config)),
            Err(CutupError::InvalidConfig {
                field: "shrinkage",
                value: 1.5
            })
        );

        let returns = dmatrix![0.01, 0.0; -0.02, 0.0; 0.03, 0.0];
        let allocator = Returns::returns_matrix(returns).unwrap();
        assert_eq!(
            allocator.allocate(&MaxDiversification::default()),
            Err(CutupError::ZeroVariance {
                column: 1,
                asset: "1".into()
            })
        );
    }

    #[test]
    fn test_max_diversification_reports_its_ratio_and_its_residuals() {
        let data = Returns::prices_matrix(full_rank_prices()).unwrap();
        let method = MaxDiversification::default();
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.weights(), &data.allocate(&method).unwrap());
        assert_eq!(report.status(), crate::Status::Optimal, "{report:?}");
        assert!(report.kkt().unwrap().within_tolerance(), "{report:?}");
        // The ratio is the weighted volatilities over the portfolio's own, in the data's
        // units, whichever asset's volatility the solve was scaled by.
        let cov = &data.cov_matrix;
        let w = DVector::from_column_slice(report.weights().as_slice());
        let ratio = cov.diagonal().map(f64::sqrt).dot(&w) / w.dot(&(cov * &w)).sqrt();
        let Some(crate::Objective::DiversificationRatio(reported)) = report.objective() else {
            panic!("{report:?}");
        };
        assert!(
            (reported - ratio).abs() < 1e-12 * ratio,
            "{reported} {ratio}"
        );
        assert!(ratio > 1.0);
        // The active set's steps are counted, and nothing is warned of.
        let iterations = report.iterations().unwrap();
        assert!(iterations.active_set() > 0, "{iterations:?}");
        assert!(report.warnings().is_empty(), "{report:?}");
        // The budget binds and prices nothing, and each asset left out is at its floor.
        let binding = report.binding();
        assert_eq!(report.shadow_price(&crate::Constraint::Budget), Some(0.0));
        let left_out = report.weights().iter().filter(|&&w| w == 0.0).count();
        assert_eq!(binding.len() - 1, left_out, "{report:?}");
    }

    #[test]
    fn test_max_diversification_reports_warn_of_too_few_periods() {
        // Two periods of three assets, with the shrinkage that leaves every long-only
        // portfolio some variance.
        let data = Returns::new(&[[0.01, -0.02, 0.03], [-0.01, 0.02, -0.03]]).unwrap();
        let method = MaxDiversification::default().shrinkage(0.3);
        let report = data.run(&method).report().unwrap();
        let too_few = crate::Warning::TooFewPeriods {
            periods: 2,
            assets: 3,
        };
        assert_eq!(report.warnings(), [too_few], "{report:?}");
    }

    #[test]
    fn test_max_diversification_reports_no_warning_of_too_few_periods_with_a_given_covariance() {
        // The same two periods, and a covariance of full rank that isn't theirs: how few
        // the periods are has no part in it.
        let data = Returns::new(&[[0.01, -0.02, 0.03], [-0.01, 0.02, -0.03]]).unwrap();
        let given =
            CovarianceConfig::matrix(&[[0.0004, 0.0, 0.0], [0.0, 0.0009, 0.0], [0.0, 0.0, 0.0016]])
                .unwrap();
        let method = MaxDiversification::default().covariance(given);
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.status(), crate::Status::Optimal, "{report:?}");
        assert_eq!(report.warnings(), [], "{report:?}");
    }
}
