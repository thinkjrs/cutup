//! [`MaxSharpe`]: the maximum Sharpe ratio portfolio.

use super::{Ratio, correlation, long_only_max_ratio, normalized};
use crate::certificate::Solve;
use crate::eigen::SymmetricEigen;
use crate::measures::variance;
use crate::problem::{Constraints, Equalities, Multipliers, Origin};
use crate::report::Objective;
use crate::solver::Steps;
use crate::solver::active_set::norm;
use crate::stats::{binary_exponent, pow2_scaled};
use crate::{
    Allocation, Context, CovarianceConfig, CutupError, PerAsset, Returns, Solution, Weights,
};
use nalgebra::{DMatrix, DVector};

#[cfg(feature = "serde")]
mod serde_impl;

/// The maximum Sharpe ratio (tangency) portfolio: maximize `(μᵀw − r_f) / sqrt(wᵀΣw)` subject
/// to `1ᵀw = 1`. Long-only by default.
///
/// The expected returns `μ` are the sample mean of the returns unless you set
/// [`MaxSharpe::expected_returns`], and the risk-free rate `r_f` is 0 unless you set
/// [`MaxSharpe::risk_free_rate`].
///
/// # Long-only
///
/// With `y = w / (μ − r_f·1)ᵀw`, this is the convex problem of minimizing `yᵀΣy` subject to
/// `(μ − r_f·1)ᵀy = 1` and `y ≥ 0` (Cornuejols and Tütüncü, 2007, §8.2), and `w = y / 1ᵀy`. It
/// is solved exactly by the same active-set method as [`MinVariance`](crate::MinVariance).
///
/// A long-only portfolio has a positive Sharpe ratio only if some asset's expected return is
/// above the risk-free rate, so this needs the rate to be below the highest expected return,
/// not below the minimum variance portfolio's return as long-short does. An expected return
/// within `1e-10 · max(|r_f|, |μᵢ|)` of the rate counts as at it, a tolerance in each asset's
/// own units. When Σ is invertible and the long-short portfolio has no short positions, the
/// two agree.
///
/// When Σ is singular, several long-only portfolios can share the maximum, and which one is
/// returned depends on the solver's path. Add shrinkage or regularization for a unique answer.
///
/// # Long-short
///
/// With [`MaxSharpe::allow_short`], the solution is `w = Σ⁻¹(μ − r_f·1) / 1ᵀΣ⁻¹(μ − r_f·1)`.
///
/// The maximum exists only when the risk-free rate is below the expected return of the minimum
/// variance portfolio, `r_mvp = 1ᵀΣ⁻¹μ / 1ᵀΣ⁻¹1`. At or above it, the formula would give the
/// portfolio with the *lowest* Sharpe ratio, so an error is returned instead. A rate within
/// `1e-10 · Σ |wᵢμᵢ|` of `r_mvp`, for the minimum variance weights `w`, counts as at it: the
/// weights there are pure leverage on rounding noise.
///
/// When Σ is singular, its null space (portfolio changes that add no variance) decides the
/// outcome:
///
/// * If some fully invested change adds no variance but does add expected return, or a fully
///   invested zero-variance portfolio beats the risk-free rate, the Sharpe ratio is unbounded:
///   [`CutupError::Unbounded`].
/// * If a fully invested zero-variance portfolio exists but doesn't beat the risk-free rate,
///   it is the minimum variance portfolio and the rate isn't below its return:
///   [`CutupError::RiskFreeRateTooHigh`].
/// * Otherwise the weights above are computed with the pseudo-inverse, and are the
///   minimum-norm optimum in correlation units, as for [`MinVariance`](crate::MinVariance).
///
/// The null space is that of the correlation matrix `C`, with `Σ = diag(σ) C diag(σ)`, so the
/// outcome doesn't depend on each asset's units.
///
/// # Errors
///
/// * [`CutupError::InvalidConfig`] if the risk-free rate is not finite, or the covariance
///   settings are invalid.
/// * [`CutupError::InvalidAssetValue`] if an expected return is not finite.
/// * [`CutupError::DimensionMismatch`] if the expected returns don't have one entry per asset.
/// * [`CutupError::UnknownAsset`] or [`CutupError::DuplicateAsset`] if a setting names an
///   asset that isn't in the data, or names one twice.
/// * [`CutupError::NotSupported`] for
///   [Ledoit-Wolf shrinkage](crate::CovarianceConfig::ledoit_wolf) of an exponentially weighted
///   covariance, a semicovariance or a [given covariance](crate::CovarianceConfig::matrix): its
///   intensity is for the sample covariance.
/// * [`CutupError::DimensionMismatch`], with the field `covariance`, if a
///   [given covariance](crate::CovarianceConfig::matrix) doesn't have one row per asset.
/// * [`CutupError::NoPositiveExcessReturn`], long-only, if the risk-free rate is at or above
///   the highest expected return.
/// * [`CutupError::RiskFreeRateTooHigh`], long-short, if the risk-free rate is at or above the
///   minimum variance portfolio's expected return.
/// * [`CutupError::Unbounded`] when Σ is singular and the Sharpe ratio has no upper bound:
///   long-only, when some long-only portfolio with a positive excess return lies in the
///   correlation matrix's null space, with the long-short cutoff.
/// * [`CutupError::ZeroVariance`] if any asset's returns have zero variance and neither
///   shrinkage nor regularization is applied.
/// * [`CutupError::NonFiniteCovariance`] if the adjusted covariance isn't finite.
/// * [`CutupError::SingularCovariance`] if the covariance can't be decomposed or no finite
///   weights can be computed.
/// * [`CutupError::NotConverged`] if the long-only solver stops early, which only extreme
///   inputs should cause.
///
/// # Example
///
/// ```
/// use cutup::{MaxSharpe, Returns};
///
/// // Uncorrelated assets: the tangency weights are proportional to (μᵢ − r_f) / σᵢ².
/// let returns = [
///      [ 0.01,  0.02],
///      [-0.01, -0.02],
///      [ 0.01, -0.02],
///      [-0.01,  0.02],
/// ];
/// let data = Returns::new(&returns)?;
///
/// // σ² is in the ratio 1 : 4 and μ in the ratio 1 : 2, so the weights are 2 : 1.
/// let weights = data.allocate(&MaxSharpe::default().expected_returns([0.002, 0.004]))?;
/// assert!((weights[0] - 2.0 / 3.0).abs() < 1e-12);
/// assert!((weights[1] - 1.0 / 3.0).abs() < 1e-12);
///
/// // With a negative expected return, the tangency portfolio shorts the second asset, which
/// // long-only can't.
/// let method = MaxSharpe::default().expected_returns([0.002, -0.001]);
/// assert!(data.allocate(&method.clone().allow_short())?[1] < 0.0);
/// let weights = data.allocate(&method)?;
/// assert!((weights[0] - 1.0).abs() < 1e-12 && weights[1] == 0.0);
///
/// // 4% a year, for daily returns.
/// let method = MaxSharpe::default().risk_free_rate(0.04 / 252.0).shrinkage(0.1);
/// # Ok::<(), cutup::CutupError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(as = "serde_impl::Wire"))]
#[non_exhaustive]
#[must_use]
pub struct MaxSharpe {
    risk_free_rate: f64,
    expected_returns: Option<PerAsset>,
    covariance: CovarianceConfig,
    long_only: bool,
}

impl Default for MaxSharpe {
    fn default() -> Self {
        Self {
            risk_free_rate: 0.0,
            expected_returns: None,
            covariance: CovarianceConfig::default(),
            long_only: true,
        }
    }
}

impl MaxSharpe {
    /// Sets the risk-free rate per period, in the same units as the returns (a daily rate for
    /// daily returns). Defaults to 0.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{CutupError, MaxSharpe, Returns};
    ///
    /// // Uncorrelated assets with variances 1 : 4, so the weights are ∝ (μᵢ − r_f) / σᵢ².
    /// let returns = [
    ///      [ 0.01,  0.02],
    ///      [-0.01, -0.02],
    ///      [ 0.01, -0.02],
    ///      [-0.01,  0.02],
    /// ];
    /// let data = Returns::new(&returns)?;
    /// let method = MaxSharpe::default().expected_returns([0.003, 0.006]);
    ///
    /// // Excess returns 3 : 6 at a rate of 0, for weights 2 : 1, and 1 : 4 at 0.002, for 1 : 1.
    /// assert!((data.allocate(&method)?[0] - 2.0 / 3.0).abs() < 1e-12);
    /// let weights = data.allocate(&method.clone().risk_free_rate(0.002))?;
    /// assert!((weights[0] - 0.5).abs() < 1e-12);
    ///
    /// // Long-only, nothing beats a rate at the highest expected return.
    /// let too_high = data.allocate(&method.risk_free_rate(0.006));
    /// assert!(matches!(too_high, Err(CutupError::NoPositiveExcessReturn { .. })));
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn risk_free_rate(mut self, risk_free_rate: f64) -> Self {
        self.risk_free_rate = risk_free_rate;
        self
    }

    /// Uses `expected_returns`, [one per asset](PerAsset) in column order or by asset, instead
    /// of the sample mean of the returns. They're in the same units and period as the returns.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MaxSharpe, Returns};
    ///
    /// // Uncorrelated assets with variances 1 : 4, so the weights are ∝ μᵢ / σᵢ².
    /// let returns = [
    ///      [ 0.01,  0.02],
    ///      [-0.01, -0.02],
    ///      [ 0.01, -0.02],
    ///      [-0.01,  0.02],
    /// ];
    /// let data = Returns::new(&returns)?.labeled(["A", "B"])?;
    ///
    /// // Expected returns 1 : 4 offset the variances, for equal weights.
    /// let weights = data.allocate(&MaxSharpe::default().expected_returns([0.001, 0.004]))?;
    /// assert!((weights[0] - 0.5).abs() < 1e-12);
    ///
    /// // The same, by asset.
    /// let by_asset = MaxSharpe::default().expected_returns([("B", 0.004), ("A", 0.001)]);
    /// assert_eq!(data.allocate(&by_asset)?, weights);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn expected_returns(mut self, expected_returns: impl Into<PerAsset>) -> Self {
        self.expected_returns = Some(expected_returns.into());
        self
    }

    covariance_setters!(MaxSharpe, "MaxSharpe::default()");

    /// Allows short positions.
    ///
    /// # Example
    ///
    /// ```
    /// use cutup::{MaxSharpe, Returns};
    ///
    /// // Uncorrelated assets with variances 1 : 4, so the tangency weights are ∝ μᵢ / σᵢ².
    /// let returns = [
    ///      [ 0.01,  0.02],
    ///      [-0.01, -0.02],
    ///      [ 0.01, -0.02],
    ///      [-0.01,  0.02],
    /// ];
    /// let data = Returns::new(&returns)?;
    /// let method = MaxSharpe::default().expected_returns([0.002, -0.001]);
    ///
    /// // 0.002 : −0.001 / 4 is 8 : −1, so the second asset is shorted.
    /// let short = data.allocate(&method.clone().allow_short())?;
    /// assert!((short[0] - 8.0 / 7.0).abs() < 1e-12 && (short[1] + 1.0 / 7.0).abs() < 1e-12);
    ///
    /// // Long-only, it's left out instead.
    /// assert_eq!(data.allocate(&method)?[1], 0.0);
    /// # Ok::<(), cutup::CutupError>(())
    /// ```
    pub fn allow_short(mut self) -> Self {
        self.long_only = false;
        self
    }
}

impl Allocation for MaxSharpe {
    fn allocate(&self, data: &Returns) -> Result<Weights, CutupError> {
        let (ratio, _) = self.tangency(data, &mut Steps::default())?;
        Ok(data.weights(ratio.weights))
    }

    fn solve(&self, data: &Returns, context: &mut Context<'_>) -> Result<Solution, CutupError> {
        // A run has no options for a method to read yet.
        let _ = context;
        let mut steps = Steps::default();
        let (ratio, unit) = self.tangency(data, &mut steps)?;
        let reported = (Objective::SharpeRatio as fn(f64) -> Objective, unit);
        let rate = self.risk_free_rate;
        let certificate = ratio.certificate(data, &self.covariance, steps, reported, rate);
        Ok(Solution::certified(
            data.weights(ratio.weights),
            certificate,
        ))
    }
}

impl MaxSharpe {
    /// These settings' portfolio on `data`, with what its excess returns were divided by.
    fn tangency(&self, data: &Returns, steps: &mut Steps) -> Result<(Ratio, f64), CutupError> {
        let mu = data.resolve("expected_returns", self.expected_returns.as_ref())?;
        let (rate, covariance) = (self.risk_free_rate, &self.covariance);
        if self.long_only {
            data.long_only_max_sharpe(rate, mu.as_ref(), covariance, steps)
        } else {
            data.max_sharpe(rate, mu.as_ref(), covariance)
        }
    }
}

impl Returns {
    /// The maximum Sharpe ratio portfolio with short positions allowed, for [`MaxSharpe`],
    /// with the power of two its excess returns were divided by. It's a closed form, in no
    /// steps, and the optimum of the least variance subject to `(μ − r_f)ᵀy = 1` at
    /// `y = w / (μ − r_f)ᵀw`, by a multiplier of that variance: `Σy` is that many of `μ − r_f`.
    fn max_sharpe(
        &self,
        risk_free_rate: f64,
        expected_returns: Option<&DVector<f64>>,
        covariance: &CovarianceConfig,
    ) -> Result<(Ratio, f64), CutupError> {
        if !risk_free_rate.is_finite() {
            return Err(CutupError::InvalidConfig {
                field: "risk_free_rate",
                value: risk_free_rate,
            });
        }
        let mu = self.expected_returns(expected_returns)?;
        let cov = self.adjusted_covariance(covariance)?;
        let n = cov.ncols();
        let ones = DVector::from_element(n, 1.0);
        // The expected returns and the rate over the power of two at the largest of them in
        // size, as long-only divides them by the largest: exact, and the weights don't depend
        // on their scale, but a rate of -1.7e308 under a return of 1.7e308 is an excess return
        // past f64::MAX otherwise. Each is then below 2 in size, and an excess return below 4.
        // Only the return an error reports is scaled back.
        let exponent = binary_exponent(risk_free_rate.abs().max(mu.amax()));
        let rate = pow2_scaled(risk_free_rate, -exponent);
        let mu = mu.map(|m| pow2_scaled(m, -exponent));
        let excess = mu.add_scalar(-rate);
        let too_high = |min_variance_return: f64| CutupError::RiskFreeRateTooHigh {
            risk_free_rate,
            min_variance_return: pow2_scaled(min_variance_return, exponent),
        };

        // Decompose the correlation matrix C into its range and its null space, with
        // numpy.linalg.pinv's cutoff. In units u = Dw, with D = diag(σ), the variance is uᵀCu,
        // the budget (D⁻¹1)ᵀu and the excess return (D⁻¹(μ − r_f))ᵀu.
        let (correlation, volatilities) = correlation(&cov)?;
        // C is positive semidefinite, so its eigenvalues are its singular values.
        let eigen = SymmetricEigen::new(&correlation).ok_or(CutupError::SingularCovariance)?;
        let (range, null) = eigen.split(eigen.values.amax() * n as f64 * f64::EPSILON);
        let budget = ones.component_div(&volatilities);
        let earned = excess.component_div(&volatilities);

        if !null.is_empty() {
            // Coordinates of the budget and the excess returns in the null space.
            let a = DVector::from_iterator(null.len(), null.iter().map(|v| v.dot(&budget)));
            let b = DVector::from_iterator(null.len(), null.iter().map(|v| v.dot(&earned)));
            // With norms that can't overflow: near-zero volatilities make the budget and
            // the excess returns huge, and an infinite norm would make each check below false.
            let noise = 1e-9 * norm(&earned).max(f64::MIN_POSITIVE);
            let a_norm = norm(&a);
            if a_norm > 1e-9 * norm(&budget) {
                // A fully invested zero-variance portfolio exists, w0 ∝ D⁻¹ Σ aₖvₖ, earning
                // excess return b·a / a·a. Any part of b not along a is a budget-neutral,
                // variance-free change that adds return.
                let projected = b.dot(&(&a / a_norm));
                let along = projected / a_norm;
                if norm(&(&b - &a * along)) > noise || projected > noise {
                    return Err(CutupError::Unbounded);
                }
                return Err(too_high(rate + along));
            }
            if norm(&b) > noise {
                return Err(CutupError::Unbounded);
            }
        }

        // Σ⁺x = D⁻¹C⁺D⁻¹x restricted to the range, where every remaining solution lives, up to
        // a factor: the volatilities are divided by a power of two near the smallest, which
        // scales Σ⁺1 and Σ⁺(μ − r_f) alike, exactly, and so changes neither r_mvp nor the
        // weights. The inverse of a variance near 1e-308 is at f64::MAX, and one of a subnormal
        // variance is past it: Σ⁺1 summed to infinity, or held it, r_mvp was NaN, and no rate
        // compares as above NaN, so the check below was skipped.
        let nearest = binary_exponent(volatilities.min());
        let relative = volatilities.map(|v| pow2_scaled(v, -nearest));
        let pinv = |x: &DVector<f64>| {
            let x = x.component_div(&relative);
            range
                .iter()
                .fold(DVector::zeros(n), |acc, (sigma, v)| {
                    acc + v * (v.dot(&x) / sigma)
                })
                .component_div(&relative)
        };
        let inv_ones = pinv(&ones);
        let min_variance_return = inv_ones.dot(&mu) / inv_ones.sum();
        // The rounding in r_mvp comes from its terms wᵢμᵢ, which don't change when an asset is
        // rescaled.
        let terms = inv_ones.component_mul(&mu).abs().sum() / inv_ones.sum().abs();
        let threshold = min_variance_return - 1e-10 * terms;
        // No rate compares as at or above a NaN, as from a Σ⁺1 that sums to 0, so it would pass
        // as below r_mvp.
        if threshold.is_nan() {
            return Err(CutupError::SingularCovariance);
        }
        if rate >= threshold {
            return Err(too_high(min_variance_return));
        }

        let weights = normalized(pinv(&excess));
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(CutupError::SingularCovariance);
        }
        let w = DVector::from_column_slice(&weights);
        let y = &w / excess.dot(&w);
        let constraints = Constraints {
            equalities: Equalities {
                e: DMatrix::from_column_slice(n, 1, excess.as_slice()),
                b: DVector::from_element(1, 1.0),
                origins: vec![Origin::Formulation],
            },
            ..Constraints::none(n)
        };
        let multipliers = Multipliers {
            equalities: DVector::from_element(1, y.dot(&(&cov * &y))),
            rows: DVector::zeros(0),
            turnover: None,
        };
        let solve = Solve {
            problem: variance::least(&cov, constraints),
            weights: y,
            multipliers,
        };
        Ok((Ratio { weights, solve }, pow2_scaled(1.0, exponent)))
    }

    /// The long-only maximum Sharpe ratio portfolio, for [`MaxSharpe`], with the best asset's
    /// excess return, which the others are in units of.
    fn long_only_max_sharpe(
        &self,
        risk_free_rate: f64,
        expected_returns: Option<&DVector<f64>>,
        covariance: &CovarianceConfig,
        steps: &mut Steps,
    ) -> Result<(Ratio, f64), CutupError> {
        if !risk_free_rate.is_finite() {
            return Err(CutupError::InvalidConfig {
                field: "risk_free_rate",
                value: risk_free_rate,
            });
        }
        let mu = self.expected_returns(expected_returns)?;
        // Excess returns relative to the largest magnitude, so that neither they nor the
        // tolerance can overflow.
        let (best, highest_return) = mu.argmax();
        let scale = risk_free_rate.abs().max(mu.amax());
        let excess = mu.map(|m| m / scale - risk_free_rate / scale);
        // An excess return counts only beyond the rounding of its own terms, so that rescaling
        // one asset's returns doesn't change whether it has one. A zero scale means every
        // return and the rate are zero.
        let positive = |i: usize| excess[i] > 1e-10 * risk_free_rate.abs().max(mu[i].abs()) / scale;
        if scale == 0.0 || !(0..mu.len()).any(positive) {
            return Err(CutupError::NoPositiveExcessReturn {
                risk_free_rate,
                highest_return,
            });
        }
        let cov = self.adjusted_covariance(covariance)?;
        // Scaled so that the best asset's excess return is 1.
        let ratio = long_only_max_ratio(&cov, &(&excess / excess[best]), best, steps)?
            .ok_or(CutupError::Unbounded)?;
        Ok((ratio, excess[best] * scale))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{
        assert_weights_close, collinear_returns, full_rank_prices, min_variance_return,
        portfolio_variance, rank_one_returns, sample_mean, sharpe,
    };
    use crate::{
        Constraint, EqualWeight, Hrp, InverseVariance, InverseVolatility, MeanVariance,
        MinVariance, Side,
    };
    use nalgebra::{dmatrix, dvector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn test_long_only_max_sharpe_matches_unconstrained_when_long() {
        // Uncorrelated assets with positive excess returns: the tangency weights,
        // proportional to (μᵢ − r_f) / σᵢ², are all positive.
        let (s1, s2, s3) = (0.01, 0.02, 0.04);
        let returns = dmatrix![
            s1, s2, s3;
            -s1, s2, -s3;
            s1, -s2, -s3;
            -s1, -s2, s3
        ];
        let allocator = Returns::returns_matrix(returns).unwrap();
        let max_sharpe = MaxSharpe::default()
            .risk_free_rate(0.0005)
            .expected_returns(dvector![0.001, 0.002, 0.003].as_slice());
        let unconstrained = allocator
            .allocate(&max_sharpe.clone().allow_short())
            .unwrap();
        assert!(unconstrained.iter().all(|&w| w > 0.0), "{unconstrained:?}");
        assert_weights_close(
            &allocator.allocate(&max_sharpe).unwrap(),
            &unconstrained,
            1e-12,
        );
    }

    #[test]
    fn test_long_only_max_sharpe_risk_free_rate_limits() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let expected = dvector![0.001, 0.003, 0.002];
        let at = |rate: f64| {
            let max_sharpe = MaxSharpe::default()
                .risk_free_rate(rate)
                .expected_returns(expected.as_slice());
            (
                allocator.allocate(&max_sharpe.clone().allow_short()),
                allocator.allocate(&max_sharpe),
            )
        };

        // Just below the highest expected return, the unconstrained maximum doesn't exist,
        // but the long-only one does, and holds only that asset.
        let (unconstrained, long_only) = at(0.0029);
        assert!(matches!(
            unconstrained,
            Err(CutupError::RiskFreeRateTooHigh { .. })
        ));
        assert_weights_close(
            &long_only.unwrap(),
            &Weights::from(vec![0.0, 1.0, 0.0]),
            1e-9,
        );

        for rate in [0.003, 0.003 * (1.0 + 1e-12), 0.01] {
            assert!(matches!(
                at(rate).1,
                Err(CutupError::NoPositiveExcessReturn {
                    highest_return: 0.003,
                    ..
                })
            ));
        }
    }

    #[test]
    fn test_long_only_max_sharpe_extreme_returns() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let at = |rate: f64, expected: DVector<f64>| {
            let max_sharpe = MaxSharpe::default()
                .risk_free_rate(rate)
                .expected_returns(expected.as_slice());
            allocator.allocate(&max_sharpe)
        };

        // A subnormal excess return mustn't make the starting point infinite. With a zero
        // rate the weights don't depend on the scale of μ.
        assert_weights_close(
            &at(0.0, dvector![1e-310, 0.0, 0.0]).unwrap(),
            &at(0.0, dvector![1e-3, 0.0, 0.0]).unwrap(),
            1e-12,
        );

        // Neither the tolerance nor the excess returns may overflow.
        let weights = at(-1.7e308, dvector![1.7e308, 1.0, 1.0]).unwrap();
        assert!(weights.iter().all(|&w| w >= 0.0), "{weights:?}");
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        // The only excess return is too small, next to the largest return, for its square to
        // be more than 0. Its asset still holds everything: the excess returns are divided by
        // it, which leaves its own at 1.
        assert_weights_close(
            &at(0.0, dvector![1e-170, -1.0, -1.0]).unwrap(),
            &Weights::from(vec![1.0, 0.0, 0.0]),
            1e-12,
        );

        // Every return and the rate zero: no excess return at all.
        assert!(matches!(
            at(0.0, DVector::zeros(3)),
            Err(CutupError::NoPositiveExcessReturn { .. })
        ));

        // Nor is a return of zero at a rate of zero one, with the other returns below it.
        assert!(matches!(
            at(0.0, dvector![0.0, -0.01, -0.02]),
            Err(CutupError::NoPositiveExcessReturn {
                highest_return: 0.0,
                ..
            })
        ));
    }

    #[test]
    fn test_long_only_max_sharpe_unbounded_on_singular_covariance() {
        // [4/7, 0, 3/7] is long-only with zero variance, and with these expected returns its
        // excess return is positive, so the Sharpe ratio grows without limit.
        let allocator = Returns::returns_matrix(rank_one_returns()).unwrap();
        let max_sharpe =
            MaxSharpe::default().expected_returns(dvector![0.01, 0.0, 0.01].as_slice());
        assert_eq!(allocator.allocate(&max_sharpe), Err(CutupError::Unbounded));

        // Shrinkage gives every portfolio some variance.
        let max_sharpe = max_sharpe.covariance(CovarianceConfig::default().shrinkage(0.3));
        let weights = allocator.allocate(&max_sharpe).unwrap();
        assert!(weights.iter().all(|&w| w >= 0.0), "{weights:?}");
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_long_only_max_sharpe_rejects_bad_input() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let max_sharpe = MaxSharpe::default().risk_free_rate(f64::NAN);
        assert!(matches!(
            allocator.allocate(&max_sharpe),
            Err(CutupError::InvalidConfig {
                field: "risk_free_rate",
                ..
            })
        ));
        let max_sharpe = MaxSharpe::default().expected_returns(dvector![0.01].as_slice());
        assert_eq!(
            allocator.allocate(&max_sharpe),
            Err(CutupError::DimensionMismatch {
                field: "expected_returns",
                expected: 3,
                actual: 1
            })
        );
    }

    #[test]
    fn test_max_sharpe_closed_form() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let risk_free_rate = min_variance_return(&allocator) - 0.002;
        let max_sharpe = MaxSharpe::default().risk_free_rate(risk_free_rate);
        let weights = allocator.allocate(&max_sharpe.allow_short()).unwrap();

        let excess = sample_mean(&allocator).add_scalar(-risk_free_rate);
        let z = allocator.cov_matrix.try_inverse().unwrap() * excess;
        let expected = Weights::from((&z / z.sum()).iter().copied().collect::<Vec<_>>());
        assert_weights_close(&weights, &expected, 1e-10);
    }

    #[test]
    fn test_max_sharpe_beats_every_other_method() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let risk_free_rate = min_variance_return(&allocator) - 0.002;
        let max_sharpe = MaxSharpe::default().risk_free_rate(risk_free_rate);
        let best = sharpe(
            &allocator,
            &allocator.allocate(&max_sharpe.allow_short()).unwrap(),
            risk_free_rate,
        );

        let others = [
            allocator.allocate(&EqualWeight).unwrap(),
            allocator.allocate(&InverseVolatility).unwrap(),
            allocator.allocate(&InverseVariance).unwrap(),
            allocator
                .allocate(&MinVariance::default().allow_short())
                .unwrap(),
            allocator.allocate(&Hrp::default()).unwrap(),
            allocator
                .allocate(&MeanVariance::risk_aversion(50.0).allow_short())
                .unwrap(),
        ];
        for weights in &others {
            assert!(sharpe(&allocator, weights, risk_free_rate) <= best + 1e-12);
        }
    }

    #[test]
    fn test_max_sharpe_lies_on_the_efficient_frontier() {
        // The tangency portfolio is the minimum variance portfolio for its own return.
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let risk_free_rate = min_variance_return(&allocator) - 0.002;
        let tangency = allocator
            .allocate(
                &MaxSharpe::default()
                    .risk_free_rate(risk_free_rate)
                    .allow_short(),
            )
            .unwrap();
        let target = sample_mean(&allocator).dot(&DVector::from_column_slice(tangency.as_slice()));
        let frontier = allocator
            .allocate(&MeanVariance::target_return(target).allow_short())
            .unwrap();
        assert_weights_close(&tangency, &frontier, 1e-9);
    }

    #[test]
    fn test_max_sharpe_rejects_risk_free_rate_at_or_above_min_variance_return() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let threshold = min_variance_return(&allocator);
        for risk_free_rate in [threshold, threshold + 0.001] {
            let max_sharpe = MaxSharpe::default().risk_free_rate(risk_free_rate);
            match allocator.allocate(&max_sharpe.clone().allow_short()) {
                Err(CutupError::RiskFreeRateTooHigh {
                    risk_free_rate: got,
                    min_variance_return,
                }) => {
                    assert_eq!(got, risk_free_rate);
                    assert!((min_variance_return - threshold).abs() < 1e-12);
                }
                other => panic!("risk-free rate {risk_free_rate} gave {other:?}"),
            }
        }
    }

    #[test]
    fn test_max_sharpe_singular_covariance() {
        // The sample mean isn't in Σ's range, so some zero-variance portfolio earns excess
        // return and the Sharpe ratio has no maximum. Shrinkage restores one.
        let allocator = Returns::returns_matrix(rank_one_returns()).unwrap();
        assert_eq!(
            allocator
                .allocate(&MaxSharpe::default().allow_short())
                .err(),
            Some(CutupError::Unbounded)
        );

        // The fully invested zero-variance portfolio the rate is checked against returns
        // 0.0143. At a rate above that it no longer beats the rate, but the mean still has a
        // part that isn't along the budget: a change that takes no budget and adds no variance
        // adds return.
        assert_eq!(
            allocator
                .allocate(&MaxSharpe::default().risk_free_rate(0.02).allow_short())
                .err(),
            Some(CutupError::Unbounded)
        );

        let shrunk = MaxSharpe::default()
            .risk_free_rate(-0.01)
            .covariance(CovarianceConfig::default().shrinkage(0.5));
        let weights = allocator.allocate(&shrunk.allow_short()).unwrap();
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_max_sharpe_identical_assets() {
        // Two assets with the same returns: long one and short the other has no variance and
        // takes no budget, so no fully invested portfolio is free of variance. Expected to
        // return differently, that hedge earns the difference for nothing, and the Sharpe
        // ratio is unbounded whatever the rate.
        let rows = [0.01, -0.02, 0.015, -0.005].map(|r| [r, r]);
        let allocator = Returns::new(&rows).unwrap();
        for rate in [-0.01, 0.0, 0.01] {
            let max_sharpe = MaxSharpe::default()
                .risk_free_rate(rate)
                .expected_returns([0.002, 0.001]);
            assert_eq!(
                allocator.allocate(&max_sharpe.allow_short()).err(),
                Some(CutupError::Unbounded),
                "rate {rate}"
            );
        }

        // Expected to return the same, the hedge earns nothing, and the minimum-norm optimum
        // holds the two equally.
        let max_sharpe = MaxSharpe::default().expected_returns([0.002, 0.002]);
        assert_weights_close(
            &allocator.allocate(&max_sharpe.allow_short()).unwrap(),
            &Weights::from(vec![0.5, 0.5]),
            1e-12,
        );
    }

    #[test]
    fn test_max_sharpe_null_space_cutoff_grows_with_the_number_of_assets() {
        // The first two of four assets are correlated at 1 − kε, so long one and short the
        // other is an eigenvector of the correlation matrix with eigenvalue kε, under a
        // largest of 2. The cutoff is n·ε times the largest, 8ε for four assets. The covariance
        // and the expected returns are given, so the returns only count the assets.
        let allocator = Returns::new(&[[0.0; 4]; 2]).unwrap();
        let at = |k: f64| {
            let rho = 1.0 - k * f64::EPSILON;
            let covariance = CovarianceConfig::matrix(&[
                [1.0, rho, 0.0, 0.0],
                [rho, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ])
            .unwrap();
            let max_sharpe = MaxSharpe::default()
                .covariance(covariance)
                .expected_returns([0.02, 0.01, 0.01, 0.01]);
            allocator.allocate(&max_sharpe.allow_short())
        };

        // At 2ε the pair's hedge has no variance, and it earns the difference in their
        // expected returns, so the Sharpe ratio is unbounded.
        assert_eq!(at(2.0).err(), Some(CutupError::Unbounded));

        // At 32ε it has a variance, however small, and the maximum is an enormous position
        // in it.
        let weights = at(32.0).unwrap();
        assert!(weights[0] > 1e12 && weights[1] < -1e12, "{weights:?}");
    }

    #[test]
    fn test_max_sharpe_rate_tolerance_is_relative_to_the_min_variance_return() {
        // Two assets of variance 1 correlated at −0.98. The minimum variance portfolio holds
        // them equally and returns 0.015, the sum of 0.01 and 0.005, so a rate within 1.5e-12
        // of that counts as at it, however large Σ⁻¹1 is: 50 for each asset here. The
        // covariance and the expected returns are given, so the returns only count the assets.
        let allocator = Returns::new(&[[0.0; 2]; 2]).unwrap();
        let covariance = CovarianceConfig::matrix(&[[1.0, -0.98], [-0.98, 1.0]]).unwrap();
        let below = |gap: f64| {
            let max_sharpe = MaxSharpe::default()
                .covariance(covariance.clone())
                .expected_returns([0.02, 0.01])
                .risk_free_rate(0.015 - gap);
            allocator.allocate(&max_sharpe.allow_short())
        };
        assert!(matches!(
            below(1.5e-13),
            Err(CutupError::RiskFreeRateTooHigh { .. })
        ));

        // Ten times the tolerance below it, the tangency portfolio exists, with
        // w₀ = ½ + (μ₀ − μ₁)(1 + ρ) / (4·gap·(1 − ρ)).
        let weights = below(1.5e-11).unwrap();
        let expected = 0.5 + 0.01 * 0.02 / (4.0 * 1.5e-11 * 1.98);
        assert!((weights[0] / expected - 1.0).abs() < 1e-6, "{weights:?}");
        assert!(
            (weights[0] + weights[1] - 1.0).abs() < 1e-9 * weights[0],
            "{weights:?}"
        );
    }

    #[test]
    fn test_max_sharpe_collinear_assets() {
        let allocator = Returns::returns_matrix(collinear_returns()).unwrap();

        // The zero-variance portfolio is the minimum variance portfolio.
        assert_weights_close(
            &allocator
                .allocate(&MinVariance::default().allow_short())
                .unwrap(),
            &Weights::from(vec![2.0, -1.0]),
            1e-9,
        );

        // It returns −0.001, below a risk-free rate of 0: no maximum, and the threshold reported
        // is its return.
        match allocator.allocate(&MaxSharpe::default().allow_short()) {
            Err(CutupError::RiskFreeRateTooHigh {
                min_variance_return,
                ..
            }) => assert!((min_variance_return + 0.001).abs() < 1e-12),
            other => panic!("expected RiskFreeRateTooHigh, got {other:?}"),
        }

        // Below its return, the zero-variance portfolio has excess return and no risk, so the
        // Sharpe ratio is unbounded.
        let max_sharpe = MaxSharpe::default().risk_free_rate(-0.01);
        assert_eq!(
            allocator.allocate(&max_sharpe.allow_short()).err(),
            Some(CutupError::Unbounded)
        );
    }

    #[test]
    fn test_max_sharpe_just_below_the_threshold() {
        // A rate clearly below the threshold (by far more than the rounding tolerance) has a
        // maximum, however leveraged.
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let threshold = min_variance_return(&allocator);
        let max_sharpe = MaxSharpe::default().risk_free_rate(threshold - 1e-6);
        let weights = allocator.allocate(&max_sharpe.allow_short()).unwrap();
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_max_sharpe_finds_zero_variance_portfolios_at_any_scale() {
        // Short one unit of asset 1 for every two of asset 0 and the portfolio has zero
        // variance and zero return, so a risk-free rate of 0 is too high. At returns near
        // 1e-155, the budget 1/σ had a norm that overflowed, `∞ > ∞` was false, and the
        // check that finds that portfolio was skipped.
        for x in [1e-100, 1e-155] {
            let rows = [
                [x, 2.0 * x, 0.01],
                [-x, -2.0 * x, -0.02],
                [0.5 * x, x, 0.03],
            ];
            let data = Returns::new(&rows).unwrap();
            match data.allocate(&MaxSharpe::default().allow_short()) {
                Err(CutupError::RiskFreeRateTooHigh { .. }) => {}
                other => panic!("x = {x:e}: {other:?}"),
            }
        }
    }

    #[test]
    fn test_max_sharpe_weights_sum_to_one_when_their_sum_overflows() {
        // Shrinkage of 1.9e-314 leaves the three constant assets with variances near 1e-308,
        // so the unnormalized weights are huge and their sum overflows. Dividing by it used to
        // return all zeros, and the same overflow made the minimum-variance return NaN, which
        // skipped the risk-free rate check. Found by the `allocate` fuzz target.
        let rows = [
            [-1.0, -1.0, -9.0, -2263.0, -256.0, -1.0, -1.0, 21.0],
            [0.0, -1.0, -1.0, -1.0, -2049.0, -1.0, -1.0, -1.0],
        ];
        let data = Returns::new(&rows).unwrap();
        let max_sharpe = MaxSharpe::default()
            .shrinkage(1.881613435e-314)
            .allow_short();
        // The constant assets all return −1, so the minimum-variance return is −1, as it is
        // at any shrinkage that doesn't overflow.
        match data.allocate(&max_sharpe) {
            Err(CutupError::RiskFreeRateTooHigh {
                min_variance_return,
                ..
            }) => assert!(
                (min_variance_return + 1.0).abs() < 1e-9,
                "{min_variance_return}"
            ),
            other => panic!("{other:?}"),
        }
        match data.allocate(&max_sharpe.risk_free_rate(-2.0)) {
            Ok(weights) => {
                assert!(weights.iter().all(|w| w.is_finite()), "{weights:?}");
                let sum: f64 = weights.iter().sum();
                let gross: f64 = weights.iter().map(|w| w.abs()).sum();
                assert!((sum - 1.0).abs() <= 1e-9 * gross.max(1.0), "{weights:?}");
            }
            Err(e) => panic!("{e:?}"),
        }
    }

    #[test]
    fn test_max_sharpe_checks_the_rate_when_a_variance_has_no_finite_inverse() {
        // The third asset is constant, so regularization is all of its variance, and at 1e-309
        // or below that's subnormal, with an inverse past f64::MAX. It's the minimum variance
        // portfolio, returning 0.5. Its entry of Σ⁻¹1 was infinite and r_mvp NaN, which no rate
        // is at or above, so a rate of 0.55 got that portfolio, the lowest Sharpe ratio there
        // is, one of 0.5 got the other two assets, and the rest a singular covariance.
        let rows = [
            [0.01, 0.02, 0.5],
            [-0.01, 0.02, 0.5],
            [0.01, -0.02, 0.5],
            [-0.01, -0.02, 0.5],
        ];
        let data = Returns::new(&rows).unwrap();
        for epsilon in [1e-300, 1e-308, 1e-309, 1e-315, 1e-320] {
            let at = |rate: f64| {
                let max_sharpe = MaxSharpe::default().regularization(epsilon);
                data.allocate(&max_sharpe.allow_short().risk_free_rate(rate))
            };
            for rate in [0.5, 0.55, 1.0] {
                match at(rate) {
                    Err(CutupError::RiskFreeRateTooHigh {
                        min_variance_return,
                        ..
                    }) => assert!(
                        (min_variance_return - 0.5).abs() < 1e-12,
                        "{epsilon:e}: {min_variance_return}"
                    ),
                    other => panic!("{epsilon:e} at {rate}: {other:?}"),
                }
            }
            // Below it, the tangency portfolio is all but all in that asset too.
            for rate in [0.2, 0.45] {
                let weights = at(rate).unwrap();
                assert_weights_close(&weights, &Weights::from(vec![0.0, 0.0, 1.0]), 1e-12);
            }
        }
    }

    #[test]
    fn test_max_sharpe_returns_and_a_rate_whose_difference_overflows() {
        // The tangency portfolio doesn't depend on the scale of the expected returns and the
        // rate together. At 1.7e308, the first asset's excess return was infinite, and so were
        // the weights, reported as a singular covariance. Long-only never formed it.
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        let at = |scale: f64| {
            let max_sharpe = MaxSharpe::default()
                .risk_free_rate(-scale)
                .expected_returns([scale, 0.5 * scale, 0.25 * scale]);
            allocator.allocate(&max_sharpe.allow_short())
        };
        let weights = at(1.0).unwrap();
        for scale in [1.7e308, 1e-300] {
            assert_weights_close(&at(scale).unwrap(), &weights, 1e-12);
        }
        // And an error reports the minimum variance portfolio's return at its own scale.
        let too_high = |scale: f64| {
            let max_sharpe = MaxSharpe::default()
                .risk_free_rate(scale)
                .expected_returns([scale, 0.5 * scale, 0.25 * scale]);
            match allocator.allocate(&max_sharpe.allow_short()) {
                Err(CutupError::RiskFreeRateTooHigh {
                    min_variance_return,
                    ..
                }) => min_variance_return,
                other => panic!("{scale:e}: {other:?}"),
            }
        };
        let threshold = too_high(1.0);
        assert!((too_high(1.7e308) / 1.7e308 - threshold).abs() < 1e-12 * threshold.abs());
    }

    #[test]
    fn test_max_sharpe_rejects_invalid_config() {
        let allocator = Returns::prices_matrix(full_rank_prices()).unwrap();
        match allocator.allocate(&MaxSharpe::default().risk_free_rate(f64::NAN).allow_short()) {
            Err(CutupError::InvalidConfig { field, .. }) => assert_eq!(field, "risk_free_rate"),
            other => panic!("NaN risk-free rate gave {other:?}"),
        }
        let max_sharpe =
            MaxSharpe::default().expected_returns(DVector::from_vec(vec![0.01]).as_slice());
        assert_eq!(
            allocator.allocate(&max_sharpe.allow_short()).err(),
            Some(CutupError::DimensionMismatch {
                field: "expected_returns",
                expected: 3,
                actual: 1
            })
        );

        let constant = Returns::returns_matrix(dmatrix![0.1, 0.01; 0.1, -0.02; 0.1, 0.03]).unwrap();
        assert_eq!(
            constant.allocate(&MaxSharpe::default().allow_short()).err(),
            Some(CutupError::ZeroVariance {
                column: 0,
                asset: "0".into()
            })
        );
    }

    #[test]
    fn test_max_sharpe_reports_its_ratio_and_its_residuals() {
        let data = Returns::prices_matrix(full_rank_prices()).unwrap();
        // Long-only and long-short, at a rate that isn't 0, and with returns a thousand times
        // the sample's: the ratio is in the returns' own units, whatever the solve scaled
        // them by.
        let mu = sample_mean(&data);
        let scaled: Vec<f64> = mu.iter().map(|m| 1000.0 * m).collect();
        // And at a rate between the two highest returns, which leaves all but the best asset
        // out, long-only.
        let mut sorted: Vec<f64> = mu.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let high = (sorted[sorted.len() - 1] + sorted[sorted.len() - 2]) / 2.0;
        let (mut priced, mut budgets) = (0, 0);
        for (method, rate, unit) in [
            (MaxSharpe::default(), 0.0, 1.0),
            (MaxSharpe::default().risk_free_rate(high), high, 1.0),
            (
                MaxSharpe::default()
                    .risk_free_rate(1000.0 * high)
                    .expected_returns(scaled.clone()),
                1000.0 * high,
                1000.0,
            ),
            (MaxSharpe::default().risk_free_rate(-0.004), -0.004, 1.0),
            (MaxSharpe::default().allow_short(), 0.0, 1.0),
            (
                MaxSharpe::default().allow_short().risk_free_rate(-0.004),
                -0.004,
                1.0,
            ),
            (
                MaxSharpe::default().expected_returns(scaled.clone()),
                0.0,
                1000.0,
            ),
            (
                MaxSharpe::default()
                    .allow_short()
                    .expected_returns(scaled.clone()),
                0.0,
                1000.0,
            ),
        ] {
            let report = data.run(&method).report().unwrap();
            assert_eq!(report.weights(), &data.allocate(&method).unwrap());
            assert_eq!(report.status(), crate::Status::Optimal, "{report:?}");
            assert!(report.kkt().unwrap().within_tolerance(), "{report:?}");
            let w = DVector::from_column_slice(report.weights().as_slice());
            let ratio =
                (unit * mu.dot(&w) - rate) / portfolio_variance(&data, report.weights()).sqrt();
            let Some(crate::Objective::SharpeRatio(reported)) = report.objective() else {
                panic!("{report:?}");
            };
            assert!(
                (reported - ratio).abs() < 1e-12 * ratio,
                "{reported} {ratio}"
            );
            // Long-only is the active set's, and long-short a closed form, in no steps.
            let steps = report.iterations().unwrap().active_set();
            assert_eq!(steps > 0, method.long_only, "{report:?}");
            assert!(report.warnings().is_empty(), "{report:?}");
            // The budget binds. Long-short nothing else does, and long-only
            // each asset left out is at its floor, priced by the ratio's slope in its weight:
            // moving a millionth of the portfolio into it loses that much for each unit.
            let binding = report.binding();
            // The budget's price is what the ratio gains for each unit more to invest, at the
            // same rate. The most at a budget of `b` is the most at a rate of `rate / b`:
            // `(b·μᵀw − rate) / (b·σ)` for weights `w` that sum to 1. With no rate it's 0.
            let budget = report.shadow_price(&Constraint::Budget).unwrap();
            if rate == 0.0 {
                assert_eq!(budget, 0.0);
            } else {
                let step = 1e-6;
                let most = |budget: f64| {
                    let method = method.clone().risk_free_rate(rate / budget);
                    let report = data.run(&method).report().unwrap();
                    let Some(crate::Objective::SharpeRatio(most)) = report.objective() else {
                        panic!("{report:?}");
                    };
                    most
                };
                let gained = (most(1.0 + step) - most(1.0 - step)) / (2.0 * step);
                assert!(
                    (gained - budget).abs() <= 1e-6 * budget.abs(),
                    "{budget} {gained}"
                );
                budgets += 1;
            }
            assert_eq!(binding[0].constraint(), &Constraint::Budget);
            let left_out = report.weights().iter().filter(|&&w| w == 0.0).count();
            let floors = if method.long_only { left_out } else { 0 };
            assert_eq!(binding.len() - 1, floors, "{report:?}");
            let sharpe = |w: &DVector<f64>| {
                (unit * mu.dot(w) - rate) / w.dot(&(&data.cov_matrix * w)).sqrt()
            };
            for floor in &binding[1..] {
                let Constraint::Bound { asset, side } = floor.constraint() else {
                    panic!("{floor:?}");
                };
                assert_eq!(*side, Side::Lower);
                let column = data.labels().iter().position(|label| label == asset);
                let step = 1e-6;
                let mut moved = &w * (1.0 - step);
                moved[column.unwrap()] += step;
                let lost = (sharpe(&w) - sharpe(&moved)) / step;
                let price = floor.shadow_price();
                assert!(
                    price > 0.0 && (lost - price).abs() <= 1e-4 * price,
                    "{floor:?} loses {lost}"
                );
                priced += 1;
            }
        }
        // The high rate leaves two assets out, in the returns' units and in a thousand times
        // them: two floors priced for each.
        assert_eq!(budgets, 4);
        assert!(priced >= 4, "{priced}");
    }

    #[test]
    fn test_max_sharpe_reports_the_ratio_of_a_position_with_almost_no_variance() {
        // Four assets of variance 1, the first two correlated at ρ = 1 − δ for δ = 1000ε and
        // expected to return 0.02 and 0.01, as the other two are. The maximum is long the
        // first and short the second, and the square of its ratio is eᵀΣ⁻¹e: for the pair
        // (e₁² − 2ρe₁e₂ + e₂²) / (1 − ρ²), which is (0.0001 + 0.0004δ) / (δ(2 − δ)), and
        // 0.0001 for each of the other two. No term of that cancels.
        let delta = 1000.0 * f64::EPSILON;
        let rho = 1.0 - delta;
        let maximum = ((1e-4 + 4e-4 * delta) / (delta * (2.0 - delta)) + 2e-4).sqrt();
        assert!((maximum - 15005.9981797).abs() < 1e-7, "{maximum}");

        let allocator = Returns::new(&[[0.0; 4]; 2]).unwrap();
        let covariance = CovarianceConfig::matrix(&[
            [1.0, rho, 0.0, 0.0],
            [rho, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        .unwrap();
        let method = MaxSharpe::default()
            .covariance(covariance)
            .expected_returns([0.02, 0.01, 0.01, 0.01])
            .allow_short();
        let report = allocator.run(&method).report().unwrap();
        assert_eq!(report.status(), crate::Status::Optimal, "{report:?}");
        let Some(crate::Objective::SharpeRatio(reported)) = report.objective() else {
            panic!("{report:?}");
        };
        // The pair's scaled weights are near 1.6 and −1.6, and the terms of their variance,
        // each near 2.4, are 2e12 times its sum: summed plainly it came to a ratio of
        // 15008.3997, with residuals near 1e-16.
        assert!(
            (reported - maximum).abs() < 1e-12 * maximum,
            "{reported} {maximum}"
        );
    }

    #[test]
    fn test_max_sharpe_reports_the_ratio_its_weights_reach_between_nearly_equal_returns() {
        // Two assets of variance 1 correlated at ρ = 1 − δ for δ = 4ε, the first expected to
        // return a part in 2e7 more than the second: long the first and short the second,
        // many times over.
        let delta = 4.0 * f64::EPSILON;
        let rho = 1.0 - delta;
        let second = 0.0237;
        let first = second * (1.0 + 4.2146848510894035e-8);
        let allocator = Returns::new(&[[0.0; 2]; 2]).unwrap();
        let covariance = CovarianceConfig::matrix(&[[1.0, rho], [rho, 1.0]]).unwrap();
        let method = MaxSharpe::default()
            .covariance(covariance)
            .expected_returns([first, second])
            .allow_short();
        let report = allocator.run(&method).report().unwrap();
        let Some(crate::Objective::SharpeRatio(reported)) = report.objective() else {
            panic!("{report:?}");
        };
        // What the weights reach, with nothing that cancels. They sum to `total`, exactly,
        // as two of opposite signs within a factor of 2 do. The numerator is the second's
        // return on that and the difference of the two, exact too, on the first's weight.
        // The variance is total² − 2δw₁w₂, and w₁w₂ is below 0.
        let weights = report.weights();
        let (long, short) = (weights.as_slice()[0], weights.as_slice()[1]);
        assert!(long > 1e3 && short < -1e3, "{long} {short}");
        let total = long + short;
        let numerator = second * total + (first - second) * long;
        let variance = total * total - 2.0 * delta * long * short;
        let reached = numerator / variance.sqrt();
        // Stated at the scaled problem's weights it was 2.2e-9 of the ratio away: the
        // weights are those divided by their sum, and the rounding of that moves a numerator
        // that nearly cancels.
        assert!(
            (reported - reached).abs() < 1e-13 * reached,
            "{reported} {reached}"
        );
    }

    #[test]
    fn test_max_sharpe_reports_warn_of_several_optima_and_of_too_few_periods() {
        // Two assets with the same returns, expected to return the same: long one and short
        // the other changes nothing, so the weights, a half each, are one of several.
        let rows = [0.01, -0.02, 0.015, -0.005].map(|r| [r, r]);
        let data = Returns::new(&rows).unwrap();
        let method = MaxSharpe::default()
            .expected_returns([0.002, 0.002])
            .allow_short();
        let report = data.run(&method).report().unwrap();
        assert_eq!(report.status(), crate::Status::Optimal, "{report:?}");
        assert_eq!(report.warnings(), [crate::Warning::NotUnique]);

        // Two periods of three assets are too few, with the shrinkage that leaves a maximum:
        // long-only and long-short.
        let data = Returns::returns_matrix(rank_one_returns()).unwrap();
        let shrunk = MaxSharpe::default()
            .risk_free_rate(-0.01)
            .covariance(CovarianceConfig::default().shrinkage(0.5));
        for method in [shrunk.clone(), shrunk.allow_short()] {
            let report = data.run(&method).report().unwrap();
            let too_few = crate::Warning::TooFewPeriods {
                periods: 2,
                assets: 3,
            };
            assert_eq!(report.warnings(), [too_few], "{report:?}");
        }
    }

    #[test]
    fn test_max_sharpe_reports_no_warning_of_too_few_periods_with_a_given_covariance() {
        // Two periods of three assets, and a covariance of full rank that isn't theirs:
        // how few the periods are has no part in it, long-only or long-short.
        let data = Returns::returns_matrix(rank_one_returns()).unwrap();
        let given =
            CovarianceConfig::matrix(&[[0.0004, 0.0, 0.0], [0.0, 0.0009, 0.0], [0.0, 0.0, 0.0016]])
                .unwrap();
        let method = MaxSharpe::default()
            .expected_returns([0.002, 0.003, 0.004])
            .covariance(given);
        for method in [method.clone(), method.allow_short()] {
            let report = data.run(&method).report().unwrap();
            assert_eq!(report.status(), crate::Status::Optimal, "{report:?}");
            assert_eq!(report.warnings(), [], "{report:?}");
        }
    }
}
