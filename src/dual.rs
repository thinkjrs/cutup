//! The min-max linear program behind [`MinCvar`](crate::MinCvar) and
//! [`MinMad`](crate::MinMad): the portfolio within the bounds, groups and any target return
//! whose worst case is least, where the worst case is the most a weighting `z` of some
//! scenario vectors `dₜ`, within bounds of its own, can make of `Σₜ zₜdₜᵀw`.
//!
//! For CVaR the scenarios are the losses `−rₜ`, weighted by a probability `z` over the tail;
//! for the mean absolute deviation they're the deviations `rₜ − r̄`, weighted by `±1/T`.
//! Either way, minimizing over the portfolio is a min-max. Swapping the two and writing the
//! minimum over the portfolio as its own dual gives a maximization over `z` and that dual's
//! multipliers: `ν` for the budget, `η` for the target return, `λ⁺`, `λ⁻` for the bounds, and
//! `γ⁺`, `γ⁻` for the groups' floors and caps, subject to
//! `Dᵀz = ν1 + ημ + λ⁺ − λ⁻ + G(γ⁺ − γ⁻)`, one row per asset, where column `k` of `G` marks
//! group `k`'s members. The weights are those rows' multipliers, and the worst case is the
//! optimum. A group limit the bounds already meet has no multiplier. That program has a row
//! per asset rather than per scenario, and a row more if the weighting must sum to 1.

use crate::certificate::{self, Certified, Named, Pieces, Slope, Solve};
use crate::constraints::feasibility::{ReturnRange, feasible_start};
use crate::kkt::{self, Support};
use crate::measures::Scenarios;
use crate::methods::within_bounds;
use crate::problem::{Constraints, Equalities, Multipliers, Objective, Origin, Problem};
use crate::report::{Binding, TOLERANCE};
use crate::solver::Steps;
use crate::solver::active_set;
use crate::solver::cuts;
#[cfg(test)]
use crate::solver::cuts::Master;
use crate::solver::simplex::{self, Outcome, Start};
use crate::{Constraint, CutupError, Returns, WeightBounds, constraints};
use nalgebra::{DMatrix, DVector};

/// The portfolios a min-max method chooses from: within its bounds and groups, with its
/// target return if it has one, checked before any program is built.
pub(crate) struct Portfolios {
    bounds: active_set::Bounds,
    /// The target return and the sample mean it's reached by.
    target: Option<(f64, DVector<f64>)>,
}

impl Portfolios {
    /// Resolves `bounds` for `data`, and checks some portfolio within them meets every group
    /// and, with one, reaches `target_return`.
    ///
    /// Groups that can't all be met leave the dual unbounded rather than infeasible, so they're
    /// found first, from the portfolios themselves: by the range's ends with a target,
    /// otherwise by the simplex solver's start. Without groups, neither can fail. Those
    /// programs' pivots count in `steps`.
    ///
    /// # Errors
    ///
    /// The bounds' errors from [`WeightBounds`], [`CutupError::InfeasibleGroups`],
    /// [`CutupError::InvalidConfig`] for a target return that isn't finite, and
    /// [`CutupError::TargetReturnOutOfRange`].
    pub(crate) fn new(
        data: &Returns,
        bounds: &WeightBounds,
        target_return: Option<f64>,
        steps: &mut Steps,
    ) -> Result<Self, CutupError> {
        let bounds = bounds.resolve(data.labels())?;
        let target = match target_return {
            Some(target) if !target.is_finite() => {
                return Err(CutupError::InvalidConfig {
                    field: "target_return",
                    value: target,
                });
            }
            Some(target) => {
                let mu = data.returns.row_mean().transpose();
                Some((
                    ReturnRange::new(&mu, &bounds, steps)?.reachable(target)?,
                    mu,
                ))
            }
            None => {
                feasible_start(&bounds, steps)?;
                None
            }
        };
        Ok(Self { bounds, target })
    }

    /// The portfolio whose worst case over the scenarios is least, and that worst case.
    ///
    /// The form's scenarios are the `dₜ`, already multiplied by `unit`, the power of two the
    /// method scales its returns by so that they're near 1 next to the bounds and the budget,
    /// which don't scale. The target return is scaled by it here, and the worst case unscaled.
    /// Each `zₜ` lies within the form's weighting, and with its budget the `zₜ` sum to 1. The
    /// periods in its start begin their `zₜ` at its upper bound: see [`Start::Cold`].
    ///
    /// # Errors
    ///
    /// [`CutupError::NotConverged`] if the linear program stops early, which only extreme inputs
    /// should cause.
    pub(crate) fn min_max(
        &self,
        form: &Scenarios,
        unit: f64,
    ) -> Result<(Vec<f64>, f64), CutupError> {
        let solved = self.solved(form, unit, &mut Steps::default())?;
        Ok((solved.weights, solved.worst))
    }

    /// [`Portfolios::min_max`]'s portfolio and its worst case, with what the program ends
    /// with for a report to certify them by: the weighting `z`, and the multipliers of the
    /// budget, any target and the groups. The program's pivots count in `steps`.
    ///
    /// # Errors
    ///
    /// As for [`Portfolios::min_max`].
    pub(crate) fn solved(
        &self,
        form: &Scenarios,
        unit: f64,
        steps: &mut Steps,
    ) -> Result<MinMax, CutupError> {
        let Scenarios {
            scenarios,
            weighting,
            budget,
            start,
            level: _,
        } = form;
        let bounds = &self.bounds;
        let n = scenarios.nrows();
        let mut dual = Columns::new(*budget);
        // The dual's columns, in order: z (one per scenario), ν, then η with a target, λ⁺ (n),
        // λ⁻ (n), and a γ for each finite group limit. Resolved bounds are all finite, so every
        // asset has a λ⁻. Maximizing ν + ρη + lᵀλ⁺ − uᵀλ⁻ + Lᵀγ⁺ − Uᵀγ⁻ is minimizing its
        // negative.
        for scenario in scenarios.column_iter() {
            dual.push(scenario.iter().copied(), 1.0, 0.0, *weighting);
        }
        let free = (f64::NEG_INFINITY, f64::INFINITY);
        let budgeted = dual.push(std::iter::repeat_n(-1.0, n), 0.0, -1.0, free);
        let targeted = self
            .target
            .as_ref()
            .map(|(rho, mu)| dual.push(mu.iter().map(|m| -m * unit), 0.0, -rho * unit, free));
        let nonnegative = (0.0, f64::INFINITY);
        let unit_column =
            |i: usize, sign: f64| (0..n).map(move |j| if j == i { sign } else { 0.0 });
        for i in 0..n {
            dual.push(unit_column(i, -1.0), 0.0, -bounds.lower[i], nonnegative);
        }
        for i in 0..n {
            dual.push(unit_column(i, 1.0), 0.0, bounds.upper[i], nonnegative);
        }
        let rows = &bounds.rows;
        // Each group's columns: its floor's and its cap's.
        let mut grouped = Vec::new();
        for (k, members) in rows.a.column_iter().enumerate() {
            // A limit the bounds already meet is infinite, and has no multiplier.
            let limits = [(-1.0, -rows.lower[k]), (1.0, rows.upper[k])].map(|(sign, cost)| {
                cost.is_finite()
                    .then(|| dual.push(members.iter().map(|g| sign * g), 0.0, cost, nonnegative))
            });
            grouped.push(limits);
        }
        let a = DMatrix::from_columns(&dual.a);
        let mut b = DVector::zeros(a.nrows());
        if *budget {
            b[n] = 1.0;
        }
        // Its rows are the formulation's: an asset's each, whose multiplier is its weight, and
        // the weighting's budget.
        let constraints = Constraints {
            equalities: Equalities {
                e: a.transpose(),
                b,
                origins: vec![Origin::Formulation; a.nrows()],
            },
            ..Constraints::bounds(DVector::from_vec(dual.lower), DVector::from_vec(dual.upper))
        };
        let problem = Problem::new(Objective::linear(DVector::from_vec(dual.cost)), constraints);

        // The portfolio is feasible and the worst case is bounded below on it, so the dual has
        // an optimum.
        let solved = simplex::solve(&problem, Start::Cold(start), steps)?;
        let (Outcome::Optimal(solution), _) = solved else {
            return Err(CutupError::NotConverged);
        };
        let weights = within_bounds(&solution.y.as_slice()[..n], bounds);
        // The program's variables are the portfolio's multipliers: ν and η the budget's and
        // the target's, and a group's what its floor's leaves of its cap's, which is above 0
        // at the floor and below at the cap.
        let x = &solution.x;
        let at = |column: Option<usize>| column.map_or(0.0, |j| x[j]);
        let equalities = [Some(budgeted), targeted].into_iter().flatten();
        let multipliers = Multipliers {
            equalities: DVector::from_vec(equalities.map(|j| x[j]).collect()),
            rows: DVector::from_iterator(
                grouped.len(),
                grouped.iter().map(|&[floor, cap]| at(floor) - at(cap)),
            ),
            turnover: None,
        };
        Ok(MinMax {
            weights,
            worst: -solution.objective / unit,
            weighting: x.rows(0, scenarios.ncols()).into_owned(),
            multipliers,
        })
    }

    /// What certifies `solved`'s weights as the least worst case of `form`, in the weights
    /// alone: the residuals, and each of the caller's constraints that binds with its price.
    ///
    /// The worst case is the most any weighting makes of the scenarios, so the one the
    /// program ends with, `z`, gives it a slope at the weights: `g = Dz`, for the scenarios
    /// `D`. The weights are the optimum if they minimize `gᵀw` over the portfolios, which is
    /// [`certificate::certify`]'s to check by the program's multipliers, and if `g` is a slope
    /// there: `z` is a weighting, and `gᵀw` is all of `value`, the worst case at the weights
    /// in the scenarios' units, which the method measures. That's [`kkt::with_support`]'s.
    /// Then any other portfolio's worst case is at least `gᵀ` of it, which is at least `gᵀw`.
    /// The scenarios' own rows, one a period, never come into it.
    ///
    /// What `gᵀw` is short of `value` by, or past it, is measured against `size`, the
    /// method's measure of the worst case's terms: the same worst case of each scenario's
    /// `Σᵢ |dᵢwᵢ|`. A hedge's scenarios cancel, in `value` and in `g` alike, to far less than
    /// their terms, or to nothing but their rounding, which is no size to measure that
    /// rounding against. The slope's own conditions are measured against the terms each
    /// entry of `g` sums, by [`certificate::certify_among`], for the same reason. Neither
    /// is measured against less than the slope can be [told] to: the terms are at
    /// least that, and `size` at least what they come to at the weights.
    ///
    /// The objective reported is `scale` times the program's, which is in the scenarios'
    /// units, `unit` times the data's. A target's row is in those units too, so its price is
    /// `unit` times what the scale alone would make it.
    ///
    /// The form's [level](Scenarios::level) is a constant it wrote as that much of every
    /// asset, so the program's price of the budget has `Σₜ zₜ` of it in, which a unit more to
    /// invest wouldn't add. The budget's price is reported without it.
    pub(crate) fn certify(
        &self,
        form: &Scenarios,
        solved: &MinMax,
        worst: (f64, f64),
        units: (f64, f64),
        named: Named<'_>,
    ) -> Certified {
        let pieces = form.pieces(&DVector::from_column_slice(&solved.weights));
        let ended = Ended {
            weights: &solved.weights,
            weighting: &solved.weighting,
            multipliers: &solved.multipliers,
            pieces: &pieces,
        };
        self.certify_at(form, ended, worst, units, named)
    }

    /// [`Portfolios::certify`], by what a program [ended](Ended) with.
    fn certify_at(
        &self,
        form: &Scenarios,
        solved: Ended<'_>,
        (value, size): (f64, f64),
        (unit, scale): (f64, f64),
        named: Named<'_>,
    ) -> Certified {
        let weights = DVector::from_column_slice(solved.weights);
        let slope = &form.scenarios * solved.weighting;
        // The terms `g` sums, before any cancel, which the slope is measured against, and
        // no less than what a weighting can tell of its largest scenario: see `told`.
        let least = DVector::from_fn(weights.len(), |i, _| told(form.scenarios.row(i).amax()));
        let terms = (form.scenarios.abs() * solved.weighting.abs()).zip_map(&least, f64::max);
        let support = Support {
            weighting: solved.weighting.as_slice(),
            within: form.weighting,
            summing: form.budget,
            value,
            linear: slope.dot(&weights),
            size: size.max(terms.dot(&weights.abs())),
        };
        let solve = Solve {
            problem: Problem::new(Objective::linear(slope), self.problem(unit).constraints),
            weights,
            multipliers: solved.multipliers.clone(),
        };
        let slope = Slope {
            terms: &terms,
            pieces: solved.pieces,
        };
        let mut certified = certificate::certify_among(&solve, named, scale, Some(slope));
        certified.kkt = kkt::with_support(certified.kkt, &support);
        let level = form.level * solved.weighting.sum() * scale;
        for binding in &mut certified.binding {
            let price = binding.shadow_price();
            match binding.constraint() {
                Constraint::TargetReturn => {
                    *binding = Binding::new(Constraint::TargetReturn, price * unit);
                }
                Constraint::Budget => *binding = Binding::new(Constraint::Budget, price - level),
                _ => {}
            }
        }
        certified
    }

    /// [`Portfolios::certify`] for [cutting planes](cuts) over [`Portfolios::problem`]: what
    /// certifies the point they end with as the least of the function their cuts are of.
    ///
    /// That function is no less than the largest of the cuts, which is a min-max too: the
    /// cuts are its scenarios, and the weighting is what the last program's multipliers
    /// weigh them by, none below 0 and 1 in all. The program's other multipliers are the
    /// budget's, a target's and the groups', as [`cuts::Minimum::multipliers`] orders them.
    /// The point is the best the cutting planes found, which needn't be the last program's
    /// own: `value` is the function there, and what the weighted cuts make short of it is
    /// that certificate's slack, measured against the terms the cuts sum at the point.
    ///
    /// The cuts are in units `unit` times the data's, which the objective is reported in.
    ///
    /// The cuts only bound the function from below, so its `pieces` around the point are
    /// the function's own, for the caller to find, and not the cuts'.
    pub(crate) fn certify_cuts(
        &self,
        solved: &cuts::Solved,
        (value, pieces): (f64, &Pieces),
        unit: f64,
        named: Named<'_>,
    ) -> Certified {
        let constraints = self.problem(unit).constraints;
        let (equals, groups) = (constraints.equalities.e.ncols(), constraints.rows.a.ncols());
        let y = &solved.multipliers;
        let form = Scenarios {
            scenarios: DMatrix::from_columns(&solved.cuts),
            // Summing to 1, none is past it.
            weighting: (0.0, 1.0),
            budget: true,
            start: vec![],
            level: 0.0,
        };
        // The simplex method's sign for a row that holds the bound up is below 0.
        let weighting = -y.rows(equals + groups, solved.cuts.len());
        let multipliers = Multipliers {
            equalities: y.rows(0, equals).into_owned(),
            rows: y.rows(equals, groups).into_owned(),
            turnover: None,
        };
        let ended = Ended {
            weights: &solved.point,
            weighting: &weighting,
            multipliers: &multipliers,
            pieces,
        };
        self.certify_at(&form, ended, (value, 0.0), (unit, 1.0 / unit), named)
    }

    /// The portfolio whose largest `cutᵀw` over `cuts` is least, and that largest value, from
    /// scratch: see [`Master`]. For the tests, which check it against [`Portfolios::min_max`].
    ///
    /// # Errors
    ///
    /// [`CutupError::NotConverged`] if the linear program stops early.
    #[cfg(test)]
    pub(crate) fn min_of_max(
        &self,
        cuts: &[DVector<f64>],
        unit: f64,
    ) -> Result<(Vec<f64>, f64), CutupError> {
        let problem = self.problem(unit);
        let settle = |x: &[f64]| self.settle(x);
        let mut master = Master::new(&problem, &settle);
        for cut in cuts {
            master.add(cut.clone());
        }
        let minimum = master.solve(&mut Steps::default())?;
        Ok((minimum.point, minimum.bound))
    }

    /// The portfolios as a problem for [cutting planes](crate::solver::cuts), whose objective the
    /// cuts make: within the bounds and their groups, summing to 1, and reaching the target
    /// return if there's one. The cuts the cutting planes add over it must already be multiplied
    /// by `unit`, as the scenarios are; `unit` scales the target to match.
    pub(crate) fn problem(&self, unit: f64) -> Problem {
        let bounds = &self.bounds;
        let n = bounds.lower.len();
        let mut origins = vec![Origin::Budget];
        let mut b = vec![1.0];
        let scaled = self.target.as_ref().map(|(rho, mu)| {
            origins.push(Origin::TargetReturn);
            b.push(rho * unit);
            mu * unit
        });
        let e = DMatrix::from_fn(n, origins.len(), |i, j| match &scaled {
            Some(mu) if j == 1 => mu[i],
            _ => 1.0,
        });
        let mut constraints = constraints::bounds::constraints(bounds);
        constraints.equalities = Equalities {
            e,
            b: DVector::from_vec(b),
            origins,
        };
        Problem::new(Objective::linear(DVector::zeros(n)), constraints)
    }

    /// `x` as a portfolio's weights: each within its bounds, by [`within_bounds`].
    pub(crate) fn settle(&self, x: &[f64]) -> Vec<f64> {
        within_bounds(x, &self.bounds)
    }
}

/// The least an entry of a slope is measured against, for one whose scenarios are as large
/// as `largest`.
///
/// A weight of a weighting is exact to the rounding of the 1 it sums to or is within, not
/// of itself: one that should be 0 and is `1e-18` leaves that much of its scenario in the
/// slope. Where the worst case is exactly nothing, the slope is only that, and the terms it
/// sums are as small, so measured against them it's a residual of 1. It's a slope told as
/// finely as a weighting can tell one, so it's measured against the size that leaves that
/// rounding at the [tolerance](TOLERANCE): no residual is passed for it that the terms
/// themselves don't pass, unless they're that small beside the largest scenario.
fn told(largest: f64) -> f64 {
    largest * (f64::EPSILON / TOLERANCE)
}

/// What a program ended with, for [`Portfolios::certify`] to certify its weights by.
#[derive(Clone, Copy)]
struct Ended<'a> {
    /// The weights, each within its bounds.
    weights: &'a [f64],
    /// The weighting of the scenarios.
    weighting: &'a DVector<f64>,
    /// The multipliers of [`Portfolios::problem`]'s equalities and rows.
    multipliers: &'a Multipliers,
    /// The pieces around the weights of what's minimized: see [`Slope::pieces`].
    pieces: &'a Pieces,
}

/// A min-max program's portfolio, with what the program ends with.
#[derive(Debug, Clone)]
pub(crate) struct MinMax {
    /// The weights, each within its bounds.
    pub(crate) weights: Vec<f64>,
    /// The worst case, in the data's units.
    pub(crate) worst: f64,
    /// The weighting `z` of the scenarios that makes the worst case of the weights.
    weighting: DVector<f64>,
    /// The multipliers of [`Portfolios::problem`]'s equalities and rows, for the worst case in
    /// the scenarios' units.
    multipliers: Multipliers,
}

/// The columns of the dual linear program, each with its cost and bounds, in the order
/// they're pushed. Built a column at a time rather than at computed offsets, so that no
/// column's place depends on arithmetic.
struct Columns {
    /// Whether the scenarios' weights sum to 1, a row after the asset rows.
    budget: bool,
    a: Vec<DVector<f64>>,
    cost: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl Columns {
    fn new(budget: bool) -> Self {
        Self {
            budget,
            a: Vec::new(),
            cost: Vec::new(),
            lower: Vec::new(),
            upper: Vec::new(),
        }
    }

    /// A column with `assets` in the asset rows and, if there's one, `budget` in the row that
    /// sums the scenarios' weights. Returns the column's place.
    fn push(
        &mut self,
        assets: impl Iterator<Item = f64>,
        budget: f64,
        cost: f64,
        (lower, upper): (f64, f64),
    ) -> usize {
        let entries: Vec<f64> = if self.budget {
            assets.chain([budget]).collect()
        } else {
            assets.collect()
        };
        self.a.push(DVector::from_vec(entries));
        self.cost.push(cost);
        self.lower.push(lower);
        self.upper.push(upper);
        self.a.len() - 1
    }
}

/// The power of two that scales `largest`, the largest return in size, to between ½ and 1, or
/// 1 if it's 0. Within the exponents an `f64` can scale by in one step, so that a subnormal
/// `largest` is scaled up as far as that goes. The exponent is clamped as an `f64`, so that an
/// infinite `largest`, whose `log2` converts to `i32::MAX`, can't overflow adding 1 to it.
pub(crate) fn unit_scale(largest: f64) -> f64 {
    if largest > 0.0 {
        2f64.powi((-(largest.log2().floor() + 1.0)).clamp(-1022.0, 1022.0) as i32)
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn the_worst_case_is_the_optimum_unscaled() {
        // Returns of a few percent scale by 16, so the optimum has to be divided back by it.
        let data = Returns::returns_matrix(crate::test_support::factor_returns(4, 30, 3)).unwrap();
        let unit = unit_scale(data.returns.amax());
        assert_eq!(unit, 16.0);
        let beta = 0.8;
        let cap = crate::measures::tail::tail_weight(beta, 30).unwrap();
        let losses = Scenarios {
            scenarios: (&data.returns * unit).transpose().map(|r| -r),
            weighting: (0.0, cap),
            budget: true,
            start: vec![],
            level: 0.0,
        };
        let portfolios =
            Portfolios::new(&data, &WeightBounds::default(), None, &mut Steps::default()).unwrap();
        let (weights, worst) = portfolios.min_max(&losses, unit).unwrap();
        let cvar = data.cvar(&weights.into(), beta).unwrap();
        assert!(cvar > 0.0);
        assert!((worst - cvar).abs() <= 1e-15, "{worst} vs {cvar}");
    }

    #[test]
    fn a_certificate_tells_a_weighting_or_a_multiplier_that_s_off() {
        let data = Returns::returns_matrix(crate::test_support::factor_returns(5, 30, 9)).unwrap();
        let unit = unit_scale(data.returns.amax());
        let cap = crate::measures::tail::tail_weight(0.8, 30).unwrap();
        let form = crate::measures::cvar::scenarios(&(&data.returns * unit), cap);
        let bounds = WeightBounds::uniform(0.05, 0.4).group([0, 1], 0.3, 0.5);
        let mut steps = Steps::default();
        let portfolios = Portfolios::new(&data, &bounds, None, &mut steps).unwrap();
        // The bounds have a group, whose program finds a portfolio within it first.
        let checking = steps.simplex;
        assert!(checking > 0);
        let solved = portfolios.solved(&form, unit, &mut steps).unwrap();
        assert!(steps.simplex > checking);

        let weights = DVector::from_column_slice(&solved.weights);
        let losses = form.scenarios.tr_mul(&weights);
        let value = crate::measures::tail::tail_loss(losses.as_slice().to_vec(), cap);
        let sizes = form.scenarios.abs().tr_mul(&weights.abs());
        let size = crate::measures::tail::tail_loss(sizes.as_slice().to_vec(), cap);
        let named = Named {
            labels: data.labels(),
            bounds: None,
        };
        let kkt = |solved: &MinMax| {
            portfolios
                .certify(&form, solved, (value, size), (unit, 1.0 / unit), named)
                .kkt
        };
        let sound = kkt(&solved);
        let residuals = |kkt: &crate::report::Kkt| {
            [
                kkt.primal(),
                kkt.stationarity(),
                kkt.dual(),
                kkt.complementarity(),
            ]
        };
        assert!(residuals(&sound).iter().all(|&r| r <= 1e-12), "{sound:?}");

        // A budget's multiplier that's off leaves the slope unaccounted for.
        let mut off = solved.clone();
        off.multipliers.equalities[0] += 1e-3;
        let kkt_off = kkt(&off);
        assert!(
            kkt_off.stationarity().max(kkt_off.dual()) > 1e-6,
            "{kkt_off:?}"
        );

        // Weight moved from the worst period to the best is still a weighting, and makes
        // less of the losses than their worst case.
        let (worst, _) = losses.argmax();
        let (best, _) = losses.argmin();
        assert_eq!(
            (solved.weighting[worst], solved.weighting[best]),
            (cap, 0.0)
        );
        let mut off = solved.clone();
        off.weighting[worst] -= cap / 2.0;
        off.weighting[best] += cap / 2.0;
        let kkt_off = kkt(&off);
        let short = (losses[worst] - losses[best]) * cap / 2.0;
        assert!(kkt_off.complementarity() > 1e-3 * short, "{kkt_off:?}");

        // More than the cap on a period is no weighting, and sums to more than 1.
        let mut off = solved.clone();
        off.weighting[worst] += cap;
        let kkt_off = kkt(&off);
        assert!((kkt_off.dual() - 1.0).abs() < 1e-12, "{kkt_off:?}");
        assert!(kkt_off.stationarity() > 0.1 * cap, "{kkt_off:?}");
    }

    #[test]
    fn a_certificate_of_cuts_reads_the_last_program_s_multipliers() {
        // Cutting planes over the largest of eight fixed cuts, within bounds, a group and a
        // target: the function is the cuts' own most, so its value and size at a point are
        // the largest cut's there.
        struct Largest(Vec<DVector<f64>>);
        impl crate::problem::Cuts for Largest {
            fn cut(&self, x: &[f64]) -> crate::problem::Cut {
                let x = DVector::from_column_slice(x);
                let most = |a: &&DVector<f64>, b: &&DVector<f64>| a.dot(&x).total_cmp(&b.dot(&x));
                let gradient = self.0.iter().max_by(most).unwrap().clone();
                let value = gradient.dot(&x);
                crate::problem::Cut { gradient, value }
            }
        }
        let returns = crate::test_support::factor_returns(5, 30, 9);
        let data = Returns::returns_matrix(returns.clone()).unwrap();
        let unit = unit_scale(data.returns.amax());
        let largest = Largest(
            (0..8)
                .map(|k| (returns.row(k) - returns.row(k + 8)).transpose() * unit)
                .collect(),
        );
        let mu = data.returns.row_mean();
        let bounds = WeightBounds::uniform(0.05, 0.4).group([0, 1], 0.1, 0.2);
        let target = Some(0.4 * mu[0] + 0.3 * mu[2] + 0.3 * mu[4]);
        let portfolios = Portfolios::new(&data, &bounds, target, &mut Steps::default()).unwrap();
        let problem = portfolios.problem(unit);
        let settle = |x: &[f64]| portfolios.settle(x);
        let start = (&[0.2; 5][..], 0.0);
        let solved =
            cuts::solve(&problem, &settle, &largest, start, &mut Steps::default()).unwrap();
        use crate::problem::Cuts as _;
        let worst = largest.cut(&solved.point).value;
        assert!(worst > 1e-3, "{worst:?}");
        let names = bounds.names(data.labels()).unwrap();
        let named = Named {
            labels: data.labels(),
            bounds: Some(&names),
        };
        let certify = |solved: &cuts::Solved| {
            portfolios.certify_cuts(solved, (worst, &Pieces::default()), unit, named)
        };
        let sound = certify(&solved);
        let residuals = |kkt: &crate::report::Kkt| {
            [
                kkt.primal(),
                kkt.stationarity(),
                kkt.dual(),
                kkt.complementarity(),
            ]
        };
        assert!(
            residuals(&sound.kkt).iter().all(|&r| r <= 1e-12),
            "{sound:?}"
        );
        // The budget, the target and the group's floor or cap, each at a price: one `unit`th
        // of the program's multiplier, and the target's the multiplier itself.
        let y = &solved.multipliers;
        let prices: Vec<f64> = (sound.binding.iter().take(3))
            .map(Binding::shadow_price)
            .collect();
        assert!(y.rows(0, 3).iter().all(|m| m.abs() > 1e-6), "{y:?}");
        assert_eq!(prices, [y[0] / unit, y[1], y[2].abs() / unit]);
        assert!(matches!(
            sound.binding[2].constraint(),
            Constraint::Group { .. }
        ));

        // With a multiplier moved to a part it isn't of, the slope is unaccounted for.
        for (from, to) in [(0, 1), (1, 2), (2, 3)] {
            let mut off = cuts::Solved {
                point: solved.point.clone(),
                rounds: solved.rounds,
                multipliers: solved.multipliers.clone(),
                cuts: solved.cuts.clone(),
            };
            off.multipliers.swap_rows(from, to);
            let kkt = certify(&off).kkt;
            let most = residuals(&kkt).into_iter().fold(0.0, f64::max);
            assert!(most > 1e-6, "{from} {to} {kkt:?}");
        }

        // A cut of nothing adds nothing to the slope, whatever it's weighed by, so only the
        // weighting's own conditions tell. One weighed a quarter leaves it summing to 1.25,
        // off by a fifth of what it sums. With another at a quarter below 0 it sums to 1
        // again, and that one is no weight at all.
        let with = |weights: &[f64]| {
            let mut cuts = solved.cuts.clone();
            let mut multipliers = solved.multipliers.as_slice().to_vec();
            for weight in weights {
                cuts.push(DVector::zeros(5));
                multipliers.push(-weight);
            }
            let off = cuts::Solved {
                point: solved.point.clone(),
                rounds: solved.rounds,
                multipliers: DVector::from_vec(multipliers),
                cuts,
            };
            certify(&off).kkt
        };
        let kkt = with(&[0.25]);
        assert!((kkt.stationarity() - 0.2).abs() < 1e-15, "{kkt:?}");
        assert!(kkt.dual() <= 1e-12, "{kkt:?}");
        let kkt = with(&[0.25, -0.25]);
        assert!(kkt.stationarity() <= 1e-12, "{kkt:?}");
        assert_eq!(kkt.dual(), 0.25);
    }

    #[test]
    fn a_slope_is_told_to_the_rounding_of_its_largest_scenario() {
        // The rounding of 1, over the tolerance: what leaves a weight's rounding at it.
        assert_eq!(told(1.0), f64::EPSILON / 1e-9);
        assert_eq!(told(0.5), 0.5 * f64::EPSILON / 1e-9);
        assert_eq!(told(0.0), 0.0);
        assert!(told(1.0) > 2e-7 && told(1.0) < 3e-7);
    }

    #[test]
    fn one_large_scenario_doesn_t_pass_what_the_rest_wouldn_t() {
        // Returns of a few percent, and one gain of 1e5 in one asset, which the program's
        // scale takes to near 1 and the rest to near 1e-7. The tail has none of that
        // period, so the slope is of the rest's size, and a budget's multiplier off by a
        // thousandth of itself is as far off there as it would be without the gain.
        let mut returns = crate::test_support::factor_returns(5, 30, 9);
        returns[(3, 2)] = 1e5;
        let data = Returns::returns_matrix(returns).unwrap();
        let unit = unit_scale(data.returns.amax());
        let cap = crate::measures::tail::tail_weight(0.8, 30).unwrap();
        let form = crate::measures::cvar::scenarios(&(&data.returns * unit), cap);
        let portfolios =
            Portfolios::new(&data, &WeightBounds::default(), None, &mut Steps::default()).unwrap();
        let mut solved = portfolios
            .solved(&form, unit, &mut Steps::default())
            .unwrap();
        let weights = DVector::from_column_slice(&solved.weights);
        let losses = form.scenarios.tr_mul(&weights);
        let value = crate::measures::tail::tail_loss(losses.as_slice().to_vec(), cap);
        let sizes = form.scenarios.abs().tr_mul(&weights.abs());
        let size = crate::measures::tail::tail_loss(sizes.as_slice().to_vec(), cap);
        let named = Named {
            labels: data.labels(),
            bounds: None,
        };
        let certify = |solved: &MinMax| {
            portfolios
                .certify(&form, solved, (value, size), (unit, 1.0 / unit), named)
                .kkt
        };
        let sound = certify(&solved);
        assert!(sound.within_tolerance(), "{sound:?}");
        let budget = solved.multipliers.equalities[0];
        assert!(budget.abs() > 1e-9 && budget.abs() < 1e-5, "{budget}");
        solved.multipliers.equalities[0] *= 1.001;
        let off = certify(&solved);
        assert!(off.stationarity().max(off.dual()) > 1e-5, "{off:?}");
    }

    #[test]
    fn a_slope_is_measured_against_all_the_terms_it_sums() {
        // The MAD's form on some returns, and the same with each period as two of half its
        // size, weighted alike: the same slope, summing the same terms, though the largest
        // of them is half as large. So a multiplier that's off leaves the same residual.
        let data = Returns::returns_matrix(crate::test_support::factor_returns(5, 30, 9)).unwrap();
        let unit = unit_scale(data.returns.amax());
        let form = crate::measures::deviation::scenarios(&(&data.returns * unit), None);
        let portfolios =
            Portfolios::new(&data, &WeightBounds::default(), None, &mut Steps::default()).unwrap();
        let mut solved = portfolios
            .solved(&form, unit, &mut Steps::default())
            .unwrap();
        let weights = DVector::from_column_slice(&solved.weights);
        let most = crate::measures::deviation::most;
        let value = most(form.scenarios.tr_mul(&weights).as_slice(), form.weighting);
        let sizes = form.scenarios.abs().tr_mul(&weights.abs());
        let worst = (value, most(sizes.as_slice(), form.weighting));
        let named = Named {
            labels: data.labels(),
            bounds: None,
        };
        let units = (unit, 1.0 / (unit * 30.0));
        solved.multipliers.equalities[0] += 1e-3;
        let whole = portfolios.certify(&form, &solved, worst, units, named).kkt;
        assert!(whole.stationarity() > 1e-6, "{whole:?}");

        let halves = Scenarios {
            scenarios: DMatrix::from_fn(5, 60, |i, k| form.scenarios[(i, k / 2)] / 2.0),
            weighting: form.weighting,
            budget: false,
            start: vec![],
            level: 0.0,
        };
        solved.weighting = DVector::from_fn(60, |k, _| solved.weighting[k / 2]);
        let halved = portfolios
            .certify(&halves, &solved, worst, units, named)
            .kkt;
        // The same but for how the two round, which differs with the platform.
        let apart = (whole.stationarity() - halved.stationarity()).abs();
        assert!(apart <= 1e-9 * whole.stationarity(), "{whole:?} {halved:?}");
    }

    #[test]
    fn the_primal_and_the_dual_agree() {
        // The same min-max over some cuts, by the program with a row per cut and the one with
        // a row per asset, within bounds, two groups and a target. Returns that scale by 8.
        let returns = crate::test_support::factor_returns(5, 30, 9);
        let data = Returns::returns_matrix(returns.clone()).unwrap();
        let unit = unit_scale(data.returns.amax());
        assert_eq!(unit, 8.0);
        let cuts: Vec<DVector<f64>> = (0..8)
            .map(|k| returns.row(k).transpose() * unit - returns.row(k + 8).transpose() * unit)
            .collect();
        let mu = data.returns.row_mean();
        let bounds = WeightBounds::uniform(0.05, 0.4)
            .group([0, 1], 0.3, 0.5)
            .group([2, 3, 4], 0.0, 0.6);
        for target in [None, Some(0.4 * mu[0] + 0.3 * mu[2] + 0.3 * mu[4])] {
            let portfolios =
                Portfolios::new(&data, &bounds, target, &mut Steps::default()).unwrap();
            let (primal, worst) = portfolios.min_of_max(&cuts, unit).unwrap();
            let form = Scenarios {
                scenarios: DMatrix::from_columns(&cuts),
                weighting: (0.0, f64::INFINITY),
                budget: true,
                start: vec![],
                level: 0.0,
            };
            let (dual, worst_dual) = portfolios.min_max(&form, unit).unwrap();
            assert!(
                (worst / unit - worst_dual).abs() <= 1e-15,
                "{worst} vs {worst_dual}"
            );
            // Each one's worst case is its largest cut, unscaled.
            for weights in [&primal, &dual] {
                let w = DVector::from_column_slice(weights);
                let largest = cuts.iter().map(|c| c.dot(&w)).fold(f64::MIN, f64::max) / unit;
                assert!(
                    (largest - worst / unit).abs() <= 1e-15,
                    "{largest} vs {worst}"
                );
                assert!(weights.iter().all(|&x| (0.05..=0.4).contains(&x)));
                assert!((0.3 - 1e-15..=0.5 + 1e-15).contains(&(weights[0] + weights[1])));
                assert!(weights[2] + weights[3] + weights[4] <= 0.6 + 1e-15);
                if let Some(target) = target {
                    let achieved: f64 = weights.iter().zip(mu.iter()).map(|(w, m)| w * m).sum();
                    assert!((achieved - target).abs() <= 1e-17, "{achieved} vs {target}");
                }
            }
        }
    }

    #[test]
    fn each_round_from_the_last_matches_solving_from_scratch() {
        // Cuts added one at a time, each solve starting from the last, within bounds, a group
        // and a target, against the same cuts solved from scratch each time.
        let returns = crate::test_support::factor_returns(5, 30, 4);
        let data = Returns::returns_matrix(returns.clone()).unwrap();
        let unit = unit_scale(data.returns.amax());
        let mu = data.returns.row_mean();
        let bounds = WeightBounds::uniform(0.0, 0.5).group([1, 2], 0.2, 0.6);
        let target = Some(0.3 * mu[0] + 0.4 * mu[1] + 0.3 * mu[3]);
        let portfolios = Portfolios::new(&data, &bounds, target, &mut Steps::default()).unwrap();
        let problem = portfolios.problem(unit);
        let settle = |x: &[f64]| portfolios.settle(x);
        let mut master = Master::new(&problem, &settle);
        let mut cuts = Vec::new();
        for k in 0..12 {
            let cut = (returns.row(k).transpose() - returns.row(k + 12).transpose()) * unit;
            assert!(!master.contains(&cut));
            master.add(cut.clone());
            assert!(master.contains(&cut));
            cuts.push(cut);
            let minimum = master.solve(&mut Steps::default()).unwrap();
            let (weights, worst) = (minimum.point, minimum.bound);
            // Each solve leaves a basis for the next to start from, so the rounds after the
            // first are warm starts.
            assert!(master.is_warm(), "{k}");
            // Where the program ties, the two can land on different vertices, whose values
            // round differently, and differently again on wasm.
            let (_, scratch) = portfolios.min_of_max(&cuts, unit).unwrap();
            assert!(
                (worst - scratch).abs() <= 1e-12 * scratch.abs().max(1.0),
                "{k}: {worst} vs {scratch}"
            );
            assert!(weights.iter().all(|&w| (0.0..=0.5).contains(&w)));
        }
    }

    #[test]
    fn the_worst_case_can_be_below_0() {
        // Early cuts can lie below 0 everywhere: here −0.1 and −0.2 on every asset, so −0.1 at
        // any portfolio. The largest has no floor at 0.
        let data = Returns::returns_matrix(crate::test_support::factor_returns(3, 20, 1)).unwrap();
        let portfolios =
            Portfolios::new(&data, &WeightBounds::default(), None, &mut Steps::default()).unwrap();
        let cuts = [
            DVector::from_element(3, -0.1),
            DVector::from_element(3, -0.2),
        ];
        let (_, worst) = portfolios.min_of_max(&cuts, 1.0).unwrap();
        assert!((worst + 0.1).abs() <= 1e-15, "{worst}");
    }

    #[test]
    fn the_unit_scale_takes_the_largest_return_to_between_a_half_and_1() {
        for largest in [0.5, 0.75, 1.0, 3.0, 1e100, 1e-100, f64::MIN_POSITIVE] {
            let scaled = largest * unit_scale(largest);
            assert!((0.5..1.0).contains(&scaled), "{largest}: {scaled}");
        }
        assert_eq!(unit_scale(1.0), 0.5);
        // Past what one power of two can reach, as far as it goes.
        assert_eq!(unit_scale(f64::MAX), 2f64.powi(-1022));
        assert_eq!(unit_scale(f64::INFINITY), 2f64.powi(-1022));
        assert_eq!(unit_scale(5e-324), 2f64.powi(1022));
        assert_eq!(unit_scale(0.0), 1.0);
    }
}
