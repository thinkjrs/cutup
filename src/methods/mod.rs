//! The allocation methods, one module each, and the solver code they share.

mod equal_weight;
mod herc;
mod hrp;
mod inverse;
mod max_diversification;
mod max_sharpe;
mod mean_variance;
mod min_variance;
mod risk_parity;

pub use equal_weight::EqualWeight;
pub use herc::Herc;
pub use hrp::Hrp;
pub use inverse::{InverseVariance, InverseVolatility};
pub use max_diversification::MaxDiversification;
pub use max_sharpe::MaxSharpe;
pub(crate) use mean_variance::target_return;
pub use mean_variance::{FrontierPoint, MeanVariance};
pub use min_variance::MinVariance;
pub use risk_parity::RiskParity;

use crate::certificate::{self, Named, Solve, certify};
use crate::eigen::SymmetricEigen;
use crate::measures::variance;
use crate::problem::{Constraints, Equalities, Multipliers, Origin, Problem};
use crate::report::{Binding, Certificate, Objective};
use crate::solver::{Steps, active_set};
use crate::{Constraint, CovarianceConfig, CutupError, Returns};
use nalgebra::{DMatrix, DVector};

/// Splits a covariance into the correlation matrix `C` and the volatilities `σ`, with
/// `Σ = diag(σ) C diag(σ)`. Working on `C` in units `u = diag(σ)w` keeps assets whose
/// volatilities are many orders of magnitude apart accurate, and makes cutoffs independent of
/// each asset's units.
///
/// Returns [`CutupError::SingularCovariance`] if some variance isn't positive or a
/// correlation isn't finite.
pub(crate) fn correlation(cov: &DMatrix<f64>) -> Result<(DMatrix<f64>, DVector<f64>), CutupError> {
    let volatilities = cov.diagonal().map(f64::sqrt);
    // Dividing by each volatility in turn, so that tiny volatilities' product can't underflow.
    let correlation = DMatrix::from_fn(cov.nrows(), cov.ncols(), |i, j| {
        cov[(i, j)] / volatilities[i] / volatilities[j]
    });
    // A variance that isn't positive leaves a volatility of 0 or NaN, and with it a diagonal
    // entry of 0/0 or NaN.
    if correlation.iter().any(|c| !c.is_finite()) {
        return Err(CutupError::SingularCovariance);
    }
    Ok((correlation, volatilities))
}

/// Solves `problem`, a portfolio's within resolved `bounds`, its own, on the active set from
/// the feasible `start`, and meets the budget [within the bounds](within_bounds), which only
/// moves the rounding the solver leaves. The weights come with the multipliers the solver
/// ended with, and its iterations count in `steps`.
pub(crate) fn long_only_weights(
    problem: &Problem,
    bounds: &active_set::Bounds,
    start: DVector<f64>,
    steps: &mut Steps,
) -> Result<(Vec<f64>, Multipliers), CutupError> {
    let solved = active_set::solve(problem, start, steps)?;
    Ok((
        within_bounds(solved.x.as_slice(), bounds),
        solved.multipliers,
    ))
}

/// `x` rescaled to sum to 1. For max Sharpe it maps `y` back to `w`; for long-short weights
/// with a budget `1ᵀx = 1`, it only removes the solver's rounding. Weights within bounds go
/// through [`within_bounds`] instead, since scaling could move one at a bound past it.
///
/// If the sum overflows, `x` is first divided by its largest magnitude: dividing finite
/// entries by an infinite sum would make every weight 0.
pub(crate) fn normalized(x: DVector<f64>) -> Vec<f64> {
    let total = x.sum();
    let largest = x.amax();
    let x = if !total.is_finite() && largest.is_finite() && largest > 0.0 {
        x / largest
    } else {
        x
    };
    let total = x.sum();
    x.iter().map(|w| w / total).collect()
}

/// How far the sum of `n` weights can round from 1: a few ulps of 1 for each. The budget is
/// only met to this, so a weight this near a bound can't be told from one on it.
pub(crate) fn budget_rounding(n: usize) -> f64 {
    active_set::sum_rounding(n, 1.0)
}

/// A solver's weights `x`, within `bounds` and summing to 1. A solver meets the budget's row
/// only to its tolerance, so `x` can sum to a little more or less than 1, and scaling it to 1,
/// as [`normalized`] does, could move a weight at its cap past it, or one at its floor below.
/// Instead:
///
/// * Each weight is clamped to its bounds, and one within [the budget's rounding](budget_rounding)
///   of a bound is put on it: a solver can leave an asset it doesn't hold at `1e-17` rather
///   than 0, as the multipliers of [`MinCvar`](crate::MinCvar)'s dual do.
/// * What the weights then miss of 1 goes to those with the most room toward it, each only as
///   far as its bounds: first those between their bounds, and only then those on the bound
///   they'd move away from, so that a weight of 0 stays 0. Bounds that a portfolio meets have
///   room for all of it.
///
/// Each weight then holds its own bounds exactly. Groups and a target hold to the rounding of
/// their sums, as they did when the weights were scaled: what moves is rounding, about `1e-15`.
pub(crate) fn within_bounds(x: &[f64], bounds: &active_set::Bounds) -> Vec<f64> {
    let (lower, upper) = (&bounds.lower, &bounds.upper);
    let rounding = budget_rounding(x.len());
    let mut weights: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let w = w.clamp(lower[i], upper[i]);
            if w - lower[i] <= rounding {
                lower[i]
            } else if upper[i] - w <= rounding {
                upper[i]
            } else {
                w
            }
        })
        .collect();
    let mut missing = 1.0 - weights.iter().sum::<f64>();
    let up = missing > 0.0;
    let room = |i: usize, w: f64| if up { upper[i] - w } else { w - lower[i] };
    // A weight at the bound it would move away from, such as one the program left at 0, takes
    // only what the weights between their bounds have no room for, so that rounding doesn't
    // move it off that bound.
    let leaves = |i: usize, w: f64| if up { w <= lower[i] } else { w >= upper[i] };
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by(|&i, &j| {
        leaves(i, weights[i])
            .cmp(&leaves(j, weights[j]))
            .then(room(j, weights[j]).total_cmp(&room(i, weights[i])))
    });
    for i in order {
        // Less than the half ulp of 1 that a sum short of it misses 1 by is no shortfall, only
        // what adding the shortfall to a weight between its bounds rounded off: not for a weight
        // at the bound it would leave to take.
        if missing == 0.0 || (leaves(i, weights[i]) && missing.abs() < f64::EPSILON / 2.0) {
            break;
        }
        let moved = (weights[i] + missing).clamp(lower[i], upper[i]);
        missing -= moved - weights[i];
        weights[i] = moved;
    }
    // A weight of -0.0, as one put on a floor of -0.0 is, is 0.0, which prints without a sign:
    // adding 0.0 makes it so and leaves every other weight as it is.
    weights.iter().map(|w| w + 0.0).collect()
}

/// Maximizes `aᵀw / sqrt(wᵀΣw)` over long-only portfolios summing to 1, for `a` with its
/// largest entry `a[best] = 1`. With `y = w / aᵀw` this is minimizing `yᵀΣy` subject to
/// `aᵀy = 1` and `y ≥ 0`, from one unit of `best`, then `w = y / 1ᵀy`.
///
/// Returns `None` if the optimum, in correlation units `u = diag(σ)w`, lies in the
/// correlation matrix's null space (see [`in_null_space`]), where the ratio has no upper
/// bound, so each caller can name its own error. The solve's iterations count in `steps`.
pub(crate) fn long_only_max_ratio(
    cov: &DMatrix<f64>,
    a: &DVector<f64>,
    best: usize,
    steps: &mut Steps,
) -> Result<Option<Ratio>, CutupError> {
    let n = cov.ncols();
    // Before the solve, so that correlations that can't be computed are reported as such.
    let (correlation, volatilities) = correlation(cov)?;
    let mut start = DVector::zeros(n);
    start[best] = 1.0;
    // Not a budget but aᵀy = 1, the formulation's, so the weights are y scaled to sum to 1.
    let constraints = Constraints {
        equalities: Equalities {
            e: DMatrix::from_column_slice(n, 1, a.as_slice()),
            b: DVector::from_element(1, 1.0),
            origins: vec![Origin::Formulation],
        },
        ..Constraints::bounds(DVector::zeros(n), DVector::from_element(n, f64::INFINITY))
    };
    let problem = variance::least(cov, constraints);
    let solved = active_set::solve(&problem, start, steps)?;
    let weights = normalized(solved.x.clone());

    let u = DVector::from_column_slice(weights.as_slice()).component_mul(&volatilities);
    if in_null_space(&correlation, &u)? {
        return Ok(None);
    }
    let solve = Solve {
        problem,
        weights: solved.x,
        multipliers: solved.multipliers,
    };
    Ok(Some(Ratio { weights, solve }))
}

/// A portfolio that maximizes a ratio `aᵀw / sqrt(wᵀΣw)`, with the problem it's the optimum
/// of once it's scaled: the least variance `½yᵀΣy` subject to `aᵀy = 1`, at `y = w / aᵀw`.
#[derive(Debug)]
pub(crate) struct Ratio {
    /// The weights `w`, which sum to 1.
    pub(crate) weights: Vec<f64>,
    /// The scaled problem, at `y`, by the multipliers it was solved with.
    pub(crate) solve: Solve,
}

impl Ratio {
    /// What a report says of these weights: the ratio, `unit` times `aᵀw / sqrt(wᵀΣw)` for
    /// an `a` that was divided by it, the residuals of the scaled problem's optimality
    /// conditions, and whether other weights reach the same ratio.
    ///
    /// The ratio is the one of the weights `w` themselves, which are `y` divided by its sum
    /// and rounded: where long and short positions nearly cancel in `aᵀw`, that rounding
    /// moves the ratio in its ninth digit, and a report states what the weights it's of
    /// reach. Both the numerator and the variance are summed [in doubled
    /// precision](variance::at): long-short, the weights are levered along whatever has the
    /// least variance, and summed plainly a ratio came out wrong in its fifth digit beside
    /// residuals near 1e-16, which are measured against the same terms. Weights whose
    /// variance is past `f64::MAX` leave the ratio to `y`, where the numerator is 1 and the
    /// ratio one over the root of the variance `yᵀΣy`.
    ///
    /// # Shadow prices
    ///
    /// The scaled problem's multipliers are in its own units, of variance for each unit of
    /// `y`, and what a limit on `w` is worth in the ratio comes from them. Its conditions are
    /// `Σy = λa + ν`, with `ν` the floors' multipliers, zero off the floors, so `yᵀΣy = λ`.
    /// At `w = y / 1ᵀy` the ratio is `R = 1 / √λ` and its numerator `aᵀw = 1 / 1ᵀy`, and its
    /// gradient `a / σ − (aᵀw) Σw / σ³` comes to `−ν · R³ · 1ᵀy`. So:
    ///
    /// - **a floor's price** is its multiplier times `R³ · 1ᵀy`: what the ratio gains for
    ///   each unit of weight the asset may go below it, which is never negative;
    /// - **the budget's price** is `rate / σ`, for a ratio `(μᵀw − rate) / σ` whose `a` is
    ///   `μ − rate`, and 0 for one with no rate. `aᵀw / σ` is the same at any multiple of the
    ///   weights, so its gradient has no part along them. But it's the ratio only at a budget
    ///   of 1, where `aᵀw` is `μᵀw − rate`: at a budget of `b` the ratio is
    ///   `(aᵀw + rate · (b − 1)) / σ`, a unit more to invest isn't charged the rate again,
    ///   and the ratio rises by `rate / σ`, which is `rate · (R / unit) · 1ᵀy`. A floor's
    ///   price is the same either way: moving one keeps the budget at 1.
    ///
    /// Both are in the reported ratio's units, `unit` times those of the `a` it was solved
    /// with, and `rate` is in the returns' own. The `covariance` is the method's, for what
    /// the report warns of.
    pub(crate) fn certificate(
        &self,
        data: &Returns,
        covariance: &CovarianceConfig,
        steps: Steps,
        (objective, unit): (fn(f64) -> Objective, f64),
        rate: f64,
    ) -> Certificate {
        let named = Named {
            labels: data.labels(),
            bounds: None,
        };
        // At a scale of 1, so that each floor's price is its multiplier `ν`.
        let certified = certify(&self.solve, named, 1.0);
        let form = self.solve.problem.objective.quadratic.as_ref();
        let form = form.expect("the scaled problem is a least variance");
        let a = self.solve.problem.constraints.equalities.e.column(0);
        let w = DVector::from_column_slice(&self.weights);
        let variance = variance::at(form, &w);
        let ratio = if variance.is_finite() {
            variance::along(&a.into_owned(), &w) / variance.sqrt()
        } else {
            1.0 / variance::at(form, &self.solve.weights).sqrt()
        };
        // The scaled problem has no budget and no caps, so what it holds are floors. Each is
        // priced a factor at a time, and never by the ratio's cube: a multiplier is of the
        // size of `1 / R²`, so `ν · R · R` stays in range where `R³` is past the largest
        // number, as it is for returns below about 1e-103, or under the smallest, as it is
        // for returns above about 1e103. The ratio and its prices are the same at any scale
        // of the returns.
        let (reported, total) = (unit * ratio, self.solve.weights.sum());
        let floors = certified.binding.iter().map(|floor| {
            // A floor that isn't pushed on is priced at nothing, whatever it's scaled by:
            // none of nothing is nothing, though the ratio or the sum of `y` be infinite.
            let price = match floor.shadow_price() {
                0.0 => 0.0,
                multiplier => multiplier * ratio * ratio * reported * total,
            };
            Binding::new(floor.constraint().clone(), price)
        });
        // With no rate the budget prices nothing, whatever the ratio.
        let budget = match rate {
            0.0 => 0.0,
            rate => rate * ratio * total,
        };
        let binding = std::iter::once(Binding::new(Constraint::Budget, budget))
            .chain(floors)
            .collect();
        Certificate {
            objective: objective(reported),
            steps,
            kkt: certified.kkt,
            binding,
            warnings: certificate::warnings(data, covariance, certified.several),
        }
    }
}

/// Whether `u` lies in the null space of the correlation matrix `c`, with the cutoff
/// long-short max Sharpe uses: a Rayleigh quotient `uᵀCu / uᵀu` within n·ε of the largest
/// eigenvalue. The trace, n, bounds that eigenvalue, so the decomposition is only needed near
/// the cutoff.
pub(crate) fn in_null_space(c: &DMatrix<f64>, u: &DVector<f64>) -> Result<bool, CutupError> {
    let n = c.ncols() as f64;
    let quotient = u.dot(&(c * u)) / u.norm_squared();
    let cutoff = |largest: f64| quotient <= n * f64::EPSILON * largest;
    if !cutoff(n) {
        return Ok(false);
    }
    let eigen = SymmetricEigen::new(c).ok_or(CutupError::SingularCovariance)?;
    Ok(cutoff(eigen.values.amax()))
}

/// The smallest variance HRP and HERC accept, `f64::MIN_POSITIVE / f64::EPSILON`, about
/// 1e-292. Above it, a covariance `ρσ²` with `|ρ|` above machine epsilon is a normal number,
/// so correlations keep full precision, and inverse variances can't overflow when summed.
/// Below it, covariances and then variances become subnormal and lose bits.
const SMALLEST_HIERARCHICAL_VARIANCE: f64 = f64::MIN_POSITIVE / f64::EPSILON;

impl Returns {
    /// Returns the correlation distance `dᵢⱼ = sqrt((1 − ρᵢⱼ) / 2)` between every pair of
    /// assets.
    ///
    /// Returns [`CutupError::NonFiniteCovariance`] if a variance is below
    /// [`SMALLEST_HIERARCHICAL_VARIANCE`].
    pub(crate) fn correlation_distance(&self) -> Result<DMatrix<f64>, CutupError> {
        let cov = &self.cov_matrix;
        if cov
            .diagonal()
            .iter()
            .any(|&v| v < SMALLEST_HIERARCHICAL_VARIANCE)
        {
            return Err(CutupError::NonFiniteCovariance);
        }
        // Dividing by each volatility in turn, so that tiny volatilities' product can't
        // underflow, as in `correlation`.
        let volatilities = cov.diagonal().map(f64::sqrt);
        let n = cov.ncols();
        let mut distance = DMatrix::zeros(n, n);
        for i in 0..n {
            for j in i + 1..n {
                let rho = cov[(i, j)] / volatilities[i] / volatilities[j];
                let d = ((1.0 - rho) / 2.0).clamp(0.0, 1.0).sqrt();
                distance[(i, j)] = d;
                distance[(j, i)] = d;
            }
        }
        Ok(distance)
    }
}

/// `cov` for HRP and HERC to split weight by, which only the ratios of its entries matter to.
///
/// A branch's risk is a sum of cluster variances, none larger than `cov`'s largest entry. If as
/// many of those as there are assets could sum past `f64::MAX`, `cov` is divided by a power of
/// two at least their number, which is exact and keeps every such sum finite: summed as they
/// were, two risks near `f64::MAX` are infinite, one branch of the split takes all of the weight,
/// and two infinite ones split it into NaN.
pub(crate) fn summable(cov: DMatrix<f64>) -> DMatrix<f64> {
    let n = cov.ncols();
    if cov.amax() * n as f64 <= f64::MAX {
        return cov;
    }
    cov / n.next_power_of_two() as f64
}

/// Returns the variance under `cov` of the inverse-variance portfolio over `cluster`.
pub(crate) fn cluster_variance(cov: &DMatrix<f64>, cluster: &[usize]) -> f64 {
    let weights = inverse_variance_weights(cov, cluster);
    let mut variance = 0.0;
    for (a, &i) in cluster.iter().enumerate() {
        for (b, &j) in cluster.iter().enumerate() {
            variance += weights[a] * weights[b] * cov[(i, j)];
        }
    }
    variance
}

/// Returns the inverse-variance weights under `cov` of the assets in `cluster`, summing
/// to 1.
///
/// Each is the smallest variance over the asset's own, the same once normalized as `1 / σ²`,
/// but in `(0, 1]`: inverses of variances near the smallest normal number would overflow, or
/// sum past `f64::MAX` and leave every weight 0. If the smallest is 0, as when an adjustment's
/// variance underflows, the assets with none split the weight, the limit of `1 / σ²`, in place
/// of `0 / 0`.
pub(crate) fn inverse_variance_weights(cov: &DMatrix<f64>, cluster: &[usize]) -> Vec<f64> {
    let smallest = cluster
        .iter()
        .map(|&i| cov[(i, i)])
        .fold(f64::INFINITY, f64::min);
    let inverse: Vec<f64> = cluster
        .iter()
        .map(|&i| match cov[(i, i)] {
            v if smallest == 0.0 => f64::from(v == 0.0),
            v => smallest / v,
        })
        .collect();
    let total: f64 = inverse.iter().sum();
    inverse.iter().map(|w| w / total).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WeightBounds;
    use crate::problem::Rows;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn a_ratio_is_its_weights_own_unless_their_variance_is_past_the_largest_number() {
        // Two uncorrelated assets of variance 1, each with a numerator of 1 a unit of
        // weight, and the scaled problem's optimum, a half of each.
        let ratio = |weights: &[f64]| {
            let constraints = Constraints {
                equalities: Equalities {
                    e: DMatrix::from_element(2, 1, 1.0),
                    b: DVector::from_element(1, 1.0),
                    origins: vec![Origin::Formulation],
                },
                ..Constraints::none(2)
            };
            let solve = Solve {
                problem: variance::least(&DMatrix::identity(2, 2), constraints),
                weights: DVector::from_element(2, 0.5),
                multipliers: Multipliers {
                    equalities: DVector::from_element(1, 0.5),
                    rows: DVector::zeros(0),
                    turnover: None,
                },
            };
            let ratio = Ratio {
                weights: weights.to_vec(),
                solve,
            };
            let data = Returns::new(&[[0.0; 2]; 3]).unwrap();
            let unit = (Objective::SharpeRatio as fn(f64) -> Objective, 3.0);
            let covariance = CovarianceConfig::default();
            ratio
                .certificate(&data, &covariance, Steps::default(), unit, 0.0)
                .objective
        };
        // Weights of 1 and 3 reach 4 over the root of 10, in units of 3.
        let own = Objective::SharpeRatio(3.0 * 4.0 / 10f64.sqrt());
        assert_eq!(ratio(&[1.0, 3.0]), own);
        // The variance of weights of 1e200 is past the largest number, and the ratio is the
        // scaled problem's: one over the root of a half, in units of 3.
        let scaled = Objective::SharpeRatio(3.0 / 0.5f64.sqrt());
        assert_eq!(ratio(&[1e200, 1e200]), scaled);
    }

    /// What a report on `ratio` lists as binding, in units of `unit`, on assets "0", "1", …
    fn priced(ratio: &Ratio, unit: f64) -> Vec<Binding> {
        priced_at(ratio, unit, 0.0)
    }

    /// [`priced`], for a ratio whose numerator has `rate` taken off it.
    fn priced_at(ratio: &Ratio, unit: f64, rate: f64) -> Vec<Binding> {
        let data = Returns::new(&vec![vec![0.0; ratio.weights.len()]; 3]).unwrap();
        let reported = (Objective::SharpeRatio as fn(f64) -> Objective, unit);
        let covariance = CovarianceConfig::default();
        ratio
            .certificate(&data, &covariance, Steps::default(), reported, rate)
            .binding
    }

    #[test]
    fn a_ratios_floor_is_priced_by_the_ratios_slope_and_its_budget_by_its_rate() {
        // Three uncorrelated assets of variance 1 that add 1, a half and minus a half to the
        // numerator for a unit of weight. The last is left out, and the scaled problem's
        // optimum is y = (0.8, 0.4, 0), by λ = 0.8 and a multiplier of 0.4 on its floor: the
        // weights are (2/3, 1/3, 0), and the ratio (5/6) / (√5/3), √1.25.
        let a = DVector::from_column_slice(&[1.0, 0.5, -0.5]);
        let cov = DMatrix::identity(3, 3);
        let ratio = long_only_max_ratio(&cov, &a, 0, &mut Steps::default())
            .unwrap()
            .unwrap();
        // The ratio's slope in the last weight is a₃ / σ, since Σw has none of it: −0.5 over
        // √5/3. A floor that low by a unit gains that much, in units of 3.
        let slope = 0.5 / (5f64.sqrt() / 3.0);
        // Which is the floor's multiplier times the cube of the ratio and the sum of y.
        assert!((slope - 0.4 * 1.25f64.sqrt().powi(3) * 1.2).abs() < 1e-15);
        // With a rate of 0.3 taken off the numerator, a unit more to invest isn't charged it
        // again: the budget's price is the rate over the volatility, whatever the unit, and
        // the floor's is the same.
        let charged = priced_at(&ratio, 3.0, 0.3);
        let budget = charged[0].shadow_price();
        assert_eq!(charged[0].constraint(), &Constraint::Budget);
        assert!(
            (budget - 0.3 / (5f64.sqrt() / 3.0)).abs() < 1e-15,
            "{budget}"
        );
        let binding = priced(&ratio, 3.0);
        assert_eq!(charged[1..], binding[1..]);
        assert_eq!(binding.len(), 2, "{binding:?}");
        // With no rate the budget prices nothing: twice the weights reach the same ratio.
        assert_eq!(binding[0], Binding::new(Constraint::Budget, 0.0));
        assert_eq!(binding[1].constraint(), &Constraint::lower("2"));
        let price = binding[1].shadow_price();
        assert!((price - 3.0 * slope).abs() < 1e-14, "{price} {slope}");
    }

    #[test]
    fn a_ratios_floor_that_isnt_pushed_on_is_priced_at_nothing_whatever_the_ratio() {
        // Two uncorrelated assets, the second adding nothing to the numerator: it's left out
        // with nothing on its floor. The first's variance is 1e-220, so the ratio is 1e110,
        // and its cube, which a floor's multiplier is scaled by, is past the largest number.
        let a = DVector::from_column_slice(&[1.0, 0.0]);
        let cov = DMatrix::from_diagonal(&DVector::from_column_slice(&[1e-220, 1.0]));
        let ratio = long_only_max_ratio(&cov, &a, 0, &mut Steps::default())
            .unwrap()
            .unwrap();
        assert_eq!(ratio.weights, [1.0, 0.0]);
        let binding = priced(&ratio, 1.0);
        let floor = Binding::new(Constraint::lower("1"), 0.0);
        assert_eq!(binding, [Binding::new(Constraint::Budget, 0.0), floor]);
    }

    #[test]
    fn a_ratios_floor_that_is_pushed_on_is_priced_where_the_ratios_cube_is_out_of_range() {
        // The case worked by hand, at variances of 1e-220 and of 1e220 in place of 1. The
        // weights are the same, and the ratio and the floor's price are those over the root
        // of the variance: about 1e110 and 1e-110. The floor's multiplier is 0.4 of the
        // variance, and the cube it's scaled by, past the largest number for the first and
        // under the smallest for the second, left a price of infinity and one of 0.
        let a = DVector::from_column_slice(&[1.0, 0.5, -0.5]);
        let slope = 0.5 / (5f64.sqrt() / 3.0);
        for variance in [1e-220, 1e220] {
            let cov = DMatrix::identity(3, 3) * variance;
            let ratio = long_only_max_ratio(&cov, &a, 0, &mut Steps::default())
                .unwrap()
                .unwrap();
            let binding = priced(&ratio, 3.0);
            assert_eq!(binding.len(), 2, "{variance}: {binding:?}");
            assert_eq!(binding[1].constraint(), &Constraint::lower("2"));
            let price = binding[1].shadow_price();
            let expected = 3.0 * slope / variance.sqrt();
            assert!(
                (price - expected).abs() <= 1e-13 * expected,
                "{variance}: {price} {expected}"
            );
        }
    }

    /// The most of `aᵀw / sqrt(wᵀΣw)` over portfolios that sum to 1, each weight at least 0
    /// but `asset`'s, which is at least `floor`: as a row of the scaled problem,
    /// `yᵢ − floor · 1ᵀy ≥ 0`, solved from `start`.
    fn most_with_floor(
        cov: &DMatrix<f64>,
        a: &DVector<f64>,
        (asset, floor): (usize, f64),
        start: &DVector<f64>,
    ) -> f64 {
        let n = cov.ncols();
        let mut lower = DVector::zeros(n);
        lower[asset] = f64::NEG_INFINITY;
        let mut row = DVector::from_element(n, -floor);
        row[asset] += 1.0;
        let constraints = Constraints {
            equalities: Equalities {
                e: DMatrix::from_column_slice(n, 1, a.as_slice()),
                b: DVector::from_element(1, 1.0),
                origins: vec![Origin::Formulation],
            },
            rows: Rows {
                a: DMatrix::from_column_slice(n, 1, row.as_slice()),
                lower: DVector::from_element(1, 0.0),
                upper: DVector::from_element(1, f64::INFINITY),
                origins: vec![Origin::Formulation],
            },
            ..Constraints::bounds(lower, DVector::from_element(n, f64::INFINITY))
        };
        let problem = variance::least(cov, constraints);
        let solved = active_set::solve(&problem, start.clone(), &mut Steps::default()).unwrap();
        let w = DVector::from_vec(normalized(solved.x));
        a.dot(&w) / w.dot(&(cov * &w)).sqrt()
    }

    #[test]
    fn a_ratios_floor_is_priced_by_what_lowering_it_gains() {
        // Factor returns of eight assets, with the numerator their mean less the fourth
        // highest, so that about half are left out. Each floor that binds is lowered by a
        // millionth, the problem solved again from where it was, and the gain for each unit
        // compared with the price: the two differ by the step's own order.
        let step = 1e-6;
        let (mut floors, mut pushing) = (0, 0);
        for seed in 0..12 {
            let returns = crate::test_support::factor_returns(8, 60, 0xf100 + seed);
            let data = Returns::returns_matrix(returns).unwrap();
            let cov = data.cov_matrix.clone();
            let mean = crate::test_support::sample_mean(&data);
            let mut sorted: Vec<f64> = mean.iter().copied().collect();
            sorted.sort_by(f64::total_cmp);
            let excess = mean.add_scalar(-sorted[4]);
            let (best, most) = excess.argmax();
            let a = &excess / most;
            let ratio = long_only_max_ratio(&cov, &a, best, &mut Steps::default())
                .unwrap()
                .unwrap();
            let w = DVector::from_column_slice(&ratio.weights);
            let at = a.dot(&w) / w.dot(&(&cov * &w)).sqrt();
            let binding = priced(&ratio, 1.0);
            assert_eq!(binding[0], Binding::new(Constraint::Budget, 0.0));
            for floor in &binding[1..] {
                let Constraint::Bound { asset, side } = floor.constraint() else {
                    panic!("{floor:?}");
                };
                assert_eq!(*side, crate::Side::Lower);
                let asset: usize = asset.parse().unwrap();
                assert_eq!(ratio.weights[asset], 0.0, "{seed}: {floor:?}");
                let lowered = most_with_floor(&cov, &a, (asset, -step), &ratio.solve.weights);
                let gained = (lowered - at) / step;
                let price = floor.shadow_price();
                assert!(
                    price >= 0.0 && (gained - price).abs() <= 1e-4 * price + 1e-7,
                    "{seed}: {floor:?} gains {gained}"
                );
                floors += 1;
                pushing += usize::from(price > 1e-3);
            }
            // An asset that's listed is left out, and every one that's left out is listed.
            let left_out = ratio.weights.iter().filter(|&&w| w == 0.0).count();
            assert_eq!(binding.len() - 1, left_out, "{seed}: {binding:?}");
        }
        assert!(floors >= 24 && pushing >= 20, "{pushing} of {floors}");
    }

    /// Bounds `lower ≤ w ≤ upper` with no groups, for [`within_bounds`].
    fn plain(lower: &[f64], upper: &[f64]) -> active_set::Bounds {
        let labels: Vec<String> = (0..lower.len()).map(|i| i.to_string()).collect();
        WeightBounds::per_asset(lower.to_vec(), upper.to_vec())
            .resolve(&labels)
            .unwrap()
    }

    #[test]
    fn weights_a_little_short_of_one_keep_a_weight_at_its_cap() {
        let bounds = plain(&[0.0; 3], &[0.5, 1.0, 1.0]);
        let x = [0.5, 0.3, 0.2 - 3e-15];
        // Scaling them to 1 moves the first past its cap.
        assert!(normalized(DVector::from_column_slice(&x))[0] > 0.5);
        let weights = within_bounds(&x, &bounds);
        assert_eq!(weights[0], 0.5);
        assert!((weights.iter().sum::<f64>() - 1.0).abs() <= 2.0 * f64::EPSILON);
        // The last, with the most room below its cap, takes what's missing.
        assert!(weights[1] == 0.3 && weights[2] > 0.2 - 3e-15);
    }

    #[test]
    fn weights_a_little_over_one_keep_a_weight_at_its_floor() {
        let bounds = plain(&[0.2, 0.0, 0.0], &[f64::INFINITY; 3]);
        let x = [0.2, 0.5, 0.3 + 3e-15];
        assert!(normalized(DVector::from_column_slice(&x))[0] < 0.2);
        let weights = within_bounds(&x, &bounds);
        assert_eq!(weights[0], 0.2);
        assert!((weights.iter().sum::<f64>() - 1.0).abs() <= 2.0 * f64::EPSILON);
        // The middle, with the most room above its floor, gives up what's over.
        assert!(weights[1] < 0.5 && weights[2] == 0.3 + 3e-15);
    }

    #[test]
    fn what_one_weight_has_no_room_for_goes_to_the_next() {
        // 0.375 short: the last has room for 0.3125 and the first for the other 0.0625, taken
        // in that order. Each is a binary fraction, so the sums are exact.
        let bounds = plain(&[0.0; 3], &[0.5, 0.25, 0.4375]);
        let weights = within_bounds(&[0.25, 0.25, 0.125], &bounds);
        assert_eq!(weights, [0.3125, 0.25, 0.4375]);
        // A weight past its bounds comes back to them first, and then the rest makes up 1.
        let weights = within_bounds(&[0.625, 0.25, 0.125], &bounds);
        assert_eq!(weights, [0.5, 0.25, 0.25]);
    }

    #[test]
    fn room_is_the_distance_to_the_bound() {
        // Short of 1, the first has 0.5 below its cap and the second 0.375, so the first takes
        // the 0.375: by the ratio to the cap, 2 against 4, the second would.
        let bounds = plain(&[0.0; 2], &[1.0, 0.5]);
        assert_eq!(within_bounds(&[0.5, 0.125], &bounds), [0.875, 0.125]);
        // Over 1, the first has 0.5 above its floor and the second 0.375, so the first gives up
        // the 0.125: by the sum with the floor, 0.5 against 0.875, the second would.
        let bounds = plain(&[0.0, 0.25], &[f64::INFINITY; 2]);
        assert_eq!(within_bounds(&[0.5, 0.625], &bounds), [0.375, 0.625]);
        // And by the ratio to the floor, 3 against 6, the second would here.
        let bounds = plain(&[0.25, 0.0625], &[f64::INFINITY; 2]);
        assert_eq!(within_bounds(&[0.75, 0.375], &bounds), [0.625, 0.375]);
    }

    #[test]
    fn a_weight_within_rounding_of_a_bound_is_on_it() {
        // A dual program's multipliers leave an asset it doesn't hold at rounding of 0, and a
        // weight held at a floor or a cap can come back an ulp inside it. Each is on its bound.
        let bounds = plain(&[0.0, 0.25, 0.0, 0.0], &[1.0, 1.0, 0.125, 1.0]);
        let x = [
            4e-17,
            0.25 + f64::EPSILON / 4.0,
            0.125 - f64::EPSILON / 16.0,
            0.625,
        ];
        assert!(x[1] > 0.25 && x[2] < 0.125);
        assert_eq!(within_bounds(&x, &bounds), [0.0, 0.25, 0.125, 0.625]);
        // Further from a bound than the weights' sum can round, a weight is its own: of four,
        // 16 ulps of 1.
        assert_eq!(budget_rounding(4), 16.0 * f64::EPSILON);
        let x = [1e-13, 0.25 + 1e-13, 0.125 - 1e-13, 0.625];
        let weights = within_bounds(&x, &bounds);
        assert!(weights[0] > 0.0 && weights[1] > 0.25 && weights[2] < 0.125);
    }

    #[test]
    fn a_weight_at_the_bound_it_would_leave_keeps_it() {
        // Short of 1, the weight at 0 has the most room below its cap, but the one between its
        // bounds takes what's missing, so the program's 0 stays 0.
        let bounds = plain(&[0.0; 3], &[1.0; 3]);
        assert_eq!(within_bounds(&[0.5, 0.375, 0.0], &bounds), [0.5, 0.5, 0.0]);
        // Over 1, the weight at its cap has the most room above its floor, but the one between
        // its bounds gives up what's over.
        let bounds = plain(&[0.0; 2], &[0.75, 1.0]);
        assert_eq!(within_bounds(&[0.75, 0.375], &bounds), [0.75, 0.25]);
        // Only what the weights between their bounds have no room for goes to one at a bound.
        let bounds = plain(&[0.0; 3], &[0.375, 0.5, 1.0]);
        assert_eq!(
            within_bounds(&[0.25, 0.375, 0.0], &bounds),
            [0.375, 0.5, 0.125]
        );
    }

    #[test]
    fn what_adding_the_shortfall_rounds_off_isnt_for_a_weight_at_its_bound() {
        // An ulp of 1 short. The first weight, with the most room, takes it, but 0.25 + 5·2⁻⁵⁵
        // is a tie that rounds to even, 2⁻⁵⁵ short of it, and the second, in [½, 1), can't hold
        // a step that small. The third, which the program left at 0, took it.
        let bounds = plain(&[0.0; 3], &[1.0; 3]);
        let ulp = f64::EPSILON;
        let x = [0.25 - 3.0 * ulp / 8.0, 0.75 - ulp / 2.0, 0.0];
        assert_eq!(1.0 - x.iter().sum::<f64>(), ulp);
        let weights = within_bounds(&x, &bounds);
        assert_eq!(weights, [0.25 + ulp / 2.0, 0.75 - ulp / 2.0, 0.0]);
        assert_eq!(weights.iter().sum::<f64>(), 1.0);
        // Over 1 by 97 ulps, of which the first two have room above their floors for 96.75. A
        // quarter of an ulp is nothing the sum can show, so the third stays at its cap.
        let bounds = plain(&[0.25, 0.5, 0.0], &[1.0, 1.0, 0.25]);
        let x = [0.25 + 64.75 * ulp, 0.5 + 32.0 * ulp, 0.25];
        assert_eq!(x.iter().sum::<f64>() - 1.0, 97.0 * ulp);
        let weights = within_bounds(&x, &bounds);
        assert_eq!(weights, [0.25, 0.5, 0.25]);
        // But half an ulp is a shortfall: the least a sum below 1 can miss it by. With every
        // weight on its floor, one of them has to take it. Each has room for just that, with
        // the others on theirs, and the first does.
        let floors = [0.5, 0.5 - ulp / 2.0, 0.0];
        let bounds = plain(&floors, &[1.0; 3]);
        assert_eq!(1.0 - floors.iter().sum::<f64>(), ulp / 2.0);
        let weights = within_bounds(&floors, &bounds);
        assert_eq!(weights, [0.5 + ulp / 2.0, 0.5 - ulp / 2.0, 0.0]);
        assert_eq!(weights.iter().sum::<f64>(), 1.0);
    }

    #[test]
    fn weights_that_sum_to_one_within_their_bounds_are_left_as_they_are() {
        let bounds = plain(&[0.0; 3], &[1.0; 3]);
        assert_eq!(
            within_bounds(&[0.5, 0.25, 0.25], &bounds),
            [0.5, 0.25, 0.25]
        );
        // But a weight of -0.0 comes back as 0.0.
        let weights = within_bounds(&[1.0, -0.0, 0.0], &bounds);
        assert!(weights.iter().all(|w| w.is_sign_positive()), "{weights:?}");
        // So does one on a floor of -0.0, which the bounds accept as 0.
        let signed = plain(&[-0.0; 3], &[1.0; 3]);
        assert!(signed.lower.iter().all(|l| l.is_sign_negative()));
        let weights = within_bounds(&[1.0, 0.0, -0.0], &signed);
        assert!(weights.iter().all(|w| w.is_sign_positive()), "{weights:?}");
    }

    #[test]
    fn a_sum_that_overflows_is_scaled_by_the_largest_entry_first() {
        // These sum to infinity, which would divide each of them to 0. Over the largest they're
        // 1, ½ and ½, which sum to 2.
        let x = [f64::MAX, f64::MAX / 2.0, f64::MAX / 2.0];
        assert!(x.iter().sum::<f64>().is_infinite());
        assert_eq!(
            normalized(DVector::from_column_slice(&x)),
            [0.5, 0.25, 0.25]
        );
        // Only then: a finite sum divides the entries as they are, into 3/8 and 5/8. Over the
        // largest first they'd be 0.6 and 1, and 0.6 over their sum is an ulp short of 3/8.
        let scaled = [3.0 / 5.0, 1.0];
        assert!(scaled[0] / (scaled[0] + scaled[1]) < 0.375);
        assert_eq!(
            normalized(DVector::from_column_slice(&[3.0, 5.0])),
            [0.375, 0.625]
        );
    }

    #[test]
    fn the_smallest_hierarchical_variance_is_accepted() {
        // Returns of 2⁻⁴⁸⁵, its negative and 0 have a variance of exactly 2⁻⁹⁷⁰, the smallest
        // accepted. The two assets' correlation is −½, so they're sqrt(¾) apart.
        let returns = |a: f64| Returns::new(&[[a, 0.0], [-a, a], [0.0, -a]]).unwrap();
        let data = returns(SMALLEST_HIERARCHICAL_VARIANCE.sqrt());
        assert_eq!(data.cov_matrix[(0, 0)], SMALLEST_HIERARCHICAL_VARIANCE);
        let distance = data.correlation_distance().unwrap();
        assert_eq!(distance[(0, 1)], 0.75f64.sqrt());
        // Returns half as large have a quarter of that variance, which isn't.
        assert_eq!(
            returns(SMALLEST_HIERARCHICAL_VARIANCE.sqrt() / 2.0).correlation_distance(),
            Err(CutupError::NonFiniteCovariance)
        );
    }

    #[test]
    fn an_asset_is_at_no_distance_from_itself() {
        // Two periods of ±1/32 have a variance of 2⁻⁹, and that over its square root twice
        // rounds to an ulp under 1: taken as a correlation, the asset would be 2⁻²⁷ from itself.
        let h = 0.03125;
        let data = Returns::new(&[[h, -h], [-h, h]]).unwrap();
        let variance = data.cov_matrix[(0, 0)];
        assert_eq!(variance, 2f64.powi(-9));
        assert!(variance / variance.sqrt() / variance.sqrt() < 1.0);
        // The two move exactly against each other, as far apart as assets can be.
        assert_eq!(
            data.correlation_distance().unwrap(),
            DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0])
        );
    }

    #[test]
    fn capped_qp_weights_stay_within_their_caps() {
        // On 0.3.12, which scaled them to sum to 1, 48 of these 2000 weights ended a few units
        // in the last place past their caps, from min variance and mean-variance alike: the
        // first, in case 8, at 0.23582384252457536 for a cap of 0.23582384252457533.
        let mut state: u64 = 0x5eed;
        let mut uniform = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for case in 0..200 {
            let n = 3 + case % 5;
            let rows: Vec<Vec<f64>> = (0..30)
                .map(|_| (0..n).map(|_| uniform() * 0.04 - 0.02).collect())
                .collect();
            let cap = (0.1f64.max(1.0 / n as f64 + 0.05) + uniform() * 0.5).min(0.9);
            let data = Returns::new(&rows).unwrap();
            let bounds = WeightBounds::uniform(0.0, cap);
            let min_variance = crate::MinVariance::default().bounds(bounds.clone());
            let mean_variance = crate::MeanVariance::risk_aversion(10.0).bounds(bounds);
            for weights in [data.allocate(&min_variance), data.allocate(&mean_variance)] {
                let weights = weights.unwrap();
                assert!(
                    weights.iter().all(|&w| (0.0..=cap).contains(&w)),
                    "case {case}, cap {cap}: {weights:?}"
                );
                assert!((weights.iter().sum::<f64>() - 1.0).abs() <= 1e-15);
            }
        }
    }
}
