//! A solve's certificate: what a report says of a problem's solution beyond its weights.
//!
//! [`kkt::standing`] says how nearly the optimality conditions hold at the weights, and which
//! constraints hold there. This puts names to those: each constraint that binds becomes a
//! [`Binding`], by the [`Constraint`] the caller knows it as, with its shadow price in the units
//! of the objective the method reports.
//!
//! # Shadow prices
//!
//! A problem's multipliers are the sensitivities of its minimum: an equality's `λ` is what a
//! unit more on its right-hand side adds to the minimum, and a limit's multiplier is what a
//! unit of relaxing it takes off. A method reports an objective that's some `scale` times its
//! problem's, twice for a variance minimized as `½wᵀΣw`, and negative for one it maximizes by
//! minimizing its negative. So:
//!
//! - **an equality's price** is `scale · λ`: the change in the reported objective for each unit
//!   its target rises, with its sign;
//! - **a limit's price** is `|scale|` times the size of its multiplier: how much the reported
//!   objective improves for each unit the limit is relaxed, which is never negative. A
//!   multiplier with the wrong sign for its limit is the solver's error, and shows in the
//!   residual of dual feasibility: relaxing its limit gains nothing, so that's its price.
//!
//! # Caps that aren't an asset's own
//!
//! Resolved bounds cap each asset at what the other assets' floors leave of the budget, so a
//! weight can be held at a cap nobody set: with every other asset at its floor, it holds the
//! rest. Relaxing that cap means nothing, so it's never reported. Whatever multiplier the
//! solver left on it moves to the budget, whose column of ones reaches every asset alike, and
//! through the budget to the other assets' floors: the same optimum, certified by multipliers
//! of constraints the caller did set.

use crate::constraints::bounds::Names;
use crate::kkt::{self, Held, Standing};
use crate::problem::{Multipliers, Origin, Problem};
use crate::report::{Binding, Kkt, Warning};
use crate::solver::active_set;
use crate::{Constraint, CovarianceConfig, CutupError, Returns, Side, WeightBounds};
use nalgebra::{DMatrix, DVector};

/// A problem a method solved for its weights, with what the solver ended with.
#[derive(Debug)]
pub(crate) struct Solve {
    /// The problem.
    pub(crate) problem: Problem,
    /// The weights the method returns: the solver's, with the rounding it left of the budget
    /// moved within the bounds. For a ratio's scaled problem, which has no budget, they're
    /// that problem's own point `y`, and the method returns them scaled to sum to 1.
    pub(crate) weights: DVector<f64>,
    /// The multipliers the solver ended with.
    pub(crate) multipliers: Multipliers,
}

/// What a problem's constraints are called.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Named<'a> {
    /// The assets' labels, in column order.
    pub(crate) labels: &'a [String],
    /// The bounds' own names, for a problem within bounds.
    pub(crate) bounds: Option<&'a Names>,
}

/// What a problem's constraints are called, held for as long as a solve is certified by
/// them: [`Named`] borrows from it.
#[derive(Debug)]
pub(crate) struct Called<'a> {
    labels: &'a [String],
    bounds: Option<Names>,
}

impl<'a> Called<'a> {
    /// What the constraints of a problem over the assets `labels`, within `bounds` if it
    /// has any, are called, or what's wrong with the bounds there.
    pub(crate) fn new(
        labels: &'a [String],
        bounds: Option<&WeightBounds>,
    ) -> Result<Self, CutupError> {
        let bounds = match bounds {
            Some(bounds) => Some(bounds.names(labels)?),
            None => None,
        };
        Ok(Called { labels, bounds })
    }

    /// The names, to certify a solve by.
    pub(crate) fn named(&self) -> Named<'_> {
        Named {
            labels: self.labels,
            bounds: self.bounds.as_ref(),
        }
    }
}

/// What a solve's certificate comes to.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Certified {
    /// The residuals of the optimality conditions at the weights.
    pub(crate) kkt: Kkt,
    /// Each constraint that binds there, with its shadow price.
    pub(crate) binding: Vec<Binding>,
    /// Whether the weights are [one of several](one_of_several) that do as well.
    pub(crate) several: bool,
}

/// The residuals of `solve`'s optimality conditions at its weights, each constraint that
/// binds there with its shadow price, for a reported objective `scale` times the problem's,
/// and whether those weights are [one of several](one_of_several): see [the module](self).
///
/// The binding constraints come in the order of the problem's parts: its equalities, the
/// budget and then a target, the turnover cap, the groups in the order they were added, and
/// the assets' bounds in column order. A constraint whose two limits are equal binds at both.
pub(crate) fn certify(solve: &Solve, named: Named<'_>, scale: f64) -> Certified {
    certify_among(solve, named, scale, None)
}

/// [`certify`], for a linear cost each of whose entries is a sum of `terms` in size, which
/// its residuals are measured against: see [`kkt::standing_among`].
pub(crate) fn certify_among(
    solve: &Solve,
    named: Named<'_>,
    scale: f64,
    terms: Option<&DVector<f64>>,
) -> Certified {
    let Solve {
        problem,
        weights,
        multipliers,
    } = solve;
    let constraints = &problem.constraints;
    let standing = kkt::standing_among(problem, weights, multipliers, terms);
    let size = scale.abs();
    let n = weights.len();

    // A cap is an asset's own if its bounds give one no higher than the resolved one, which
    // the other floors may have lowered. Without bounds of the caller's, every bound is.
    let own_cap = |i: usize| {
        named
            .bounds
            .is_none_or(|names| names.caps[i] <= constraints.upper[i])
    };
    // What the solver left on caps that aren't, for the budget to carry: the least of them,
    // so that none is left pushing down on a weight nothing caps.
    let equalities = &constraints.equalities;
    let budget = (0..equalities.origins.len()).find(|&j| {
        equalities.origins[j] == Origin::Budget && equalities.e.column(j).iter().all(|&e| e == 1.0)
    });
    let shift = match budget {
        Some(_) => (0..n)
            .filter(|&i| !own_cap(i))
            .filter_map(|i| match standing.bounds[i] {
                Some((Held::Upper | Held::Both, multiplier)) => Some(multiplier),
                Some((Held::Lower, _)) | None => None,
            })
            .fold(0.0, f64::min),
        None => 0.0,
    };

    let mut binding = Vec::new();
    for (j, origin) in equalities.origins.iter().enumerate() {
        let carried = if budget == Some(j) { shift } else { 0.0 };
        let price = scale * (multipliers.equalities[j] + carried);
        match origin {
            Origin::Budget => binding.push(Binding::new(Constraint::Budget, price)),
            Origin::TargetReturn => binding.push(Binding::new(Constraint::TargetReturn, price)),
            // A formulation's own equality stands for no constraint of the caller's, and a
            // group or a turnover cap is never an equality.
            Origin::Group(_) | Origin::Turnover | Origin::Formulation => {}
        }
    }
    if standing.capped {
        let theta = multipliers.turnover.unwrap_or(0.0);
        let price = (size * theta).max(0.0);
        binding.push(Binding::new(Constraint::Turnover, price));
    }
    for (r, origin) in constraints.rows.origins.iter().enumerate() {
        let (Some(side), Origin::Group(group)) = (standing.rows[r], origin) else {
            continue;
        };
        let Some(name) = named.bounds.and_then(|names| names.groups.get(*group)) else {
            continue;
        };
        let constraint = |side: Side| Constraint::Group {
            name: name.clone(),
            side,
        };
        limits(
            &mut binding,
            constraint,
            (side, true),
            size * multipliers.rows[r],
        );
    }
    for i in 0..n {
        let Some((side, multiplier)) = standing.bounds[i] else {
            continue;
        };
        let constraint = |side: Side| Constraint::Bound {
            asset: named.labels[i].clone(),
            side,
        };
        limits(
            &mut binding,
            constraint,
            (side, own_cap(i)),
            size * (multiplier - shift),
        );
    }
    Certified {
        several: one_of_several(solve, &standing),
        kkt: standing.kkt,
        binding,
    }
}

/// Whether `solve`'s weights are one of several that reach its objective, as far as a
/// quadratic program's own form says: whether it has a direction of zero curvature, by
/// [the solver's measure](active_set::flat), among the weights that are
/// [free](Standing::free), which keeps every equality, every row that holds and, where the
/// cap has a multiplier, the turnover.
///
/// Weights that meet the optimality conditions have no slope along such a direction: the
/// conditions leave the objective's slope to the multipliers of what the direction keeps. So
/// a step along it, which the free weights have room for, is as good. Without a multiplier
/// the cap needn't be kept: one way along the direction turns over no more.
///
/// A linear program has other optima too, where a weight its vertex holds could move at no
/// cost. That's another condition, and it isn't told here.
fn one_of_several(solve: &Solve, standing: &Standing) -> bool {
    let Solve {
        problem,
        weights,
        multipliers,
    } = solve;
    let Some(q) = &problem.objective.quadratic else {
        return false;
    };
    let constraints = &problem.constraints;
    let free: Vec<usize> = (0..weights.len()).filter(|&i| standing.free[i]).collect();
    let mut kept: Vec<DVector<f64>> = constraints
        .equalities
        .e
        .column_iter()
        .map(|column| column.into_owned())
        .collect();
    let rows = constraints.rows.a.column_iter().zip(&standing.rows);
    kept.extend(rows.filter_map(|(row, held)| held.map(|_| row.into_owned())));
    // The turnover is a sum on each weight's side of its point, and the cap's multiplier
    // holds it where it is.
    let pushed = standing.capped && multipliers.turnover.is_some_and(|theta| theta > 0.0);
    if let (Some(kinks), true) = (&problem.objective.kinks, pushed) {
        kept.push(active_set::sides(weights, &kinks.at));
    }
    let kept = DMatrix::from_fn(free.len(), kept.len(), |i, j| kept[j][free[i]]);
    active_set::flat(&q.select_rows(&free).select_columns(&free), &kept)
}

/// What a report warns of: in `data`, for a method that leans on its covariance, no more
/// periods than assets, which leave the sample covariance singular, and in the weights, that
/// they're one of `several` that reach the same objective. A `covariance` that was given as a
/// matrix isn't estimated from the periods, so however few they are isn't warned of.
pub(crate) fn warnings(
    data: &Returns,
    covariance: &CovarianceConfig,
    several: bool,
) -> Vec<Warning> {
    let (periods, assets) = (data.period_count(), data.labels().len());
    let mut warnings = Vec::new();
    if periods <= assets && !covariance.is_given() {
        warnings.push(Warning::TooFewPeriods { periods, assets });
    }
    if several {
        warnings.push(Warning::NotUnique);
    }
    warnings
}

/// Adds the limits a constraint is `held` at to `binding`, each with its price, given its
/// multiplier times the objective's scale: what pushes up at its floor, and what pushes down
/// at its cap. So where its limits are equal, one of the two has all of it, and at either, a
/// multiplier of the wrong sign leaves a price of zero. Its cap is left out where `capped`
/// says it has none of its own.
fn limits(
    binding: &mut Vec<Binding>,
    constraint: impl Fn(Side) -> Constraint,
    (held, capped): (Held, bool),
    multiplier: f64,
) {
    let (floor, cap) = match held {
        Held::Lower => (true, false),
        Held::Upper => (false, true),
        Held::Both => (true, true),
    };
    if floor {
        let price = multiplier.max(0.0);
        binding.push(Binding::new(constraint(Side::Lower), price));
    }
    if cap && capped {
        let price = (-multiplier).max(0.0);
        binding.push(Binding::new(constraint(Side::Upper), price));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{Constraints, Equalities, Kinks, Objective, Rows};
    use nalgebra::{DMatrix, dmatrix, dvector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    const INF: f64 = f64::INFINITY;

    fn labels() -> Vec<String> {
        ["A", "B", "C"].map(String::from).to_vec()
    }

    /// The bounds' names: each asset's own cap, and the groups'.
    fn names(caps: &[f64], groups: &[&str]) -> Names {
        Names {
            groups: groups.iter().map(|&name| name.to_owned()).collect(),
            caps: DVector::from_column_slice(caps),
        }
    }

    /// `½xᵀQx + cᵀx` over portfolios summing to 1 within `bounds`, at `weights` by the
    /// budget's multiplier `lambda`.
    fn portfolio(
        (q, c): (DMatrix<f64>, DVector<f64>),
        (lower, upper): (&[f64], &[f64]),
        weights: &[f64],
        lambda: f64,
    ) -> Solve {
        let mut constraints = Constraints::bounds(
            DVector::from_column_slice(lower),
            DVector::from_column_slice(upper),
        );
        constraints.equalities = Equalities::budget(weights.len());
        Solve {
            problem: Problem::new(Objective::quadratic(q, c), constraints),
            weights: DVector::from_column_slice(weights),
            multipliers: Multipliers {
                equalities: dvector![lambda],
                rows: DVector::zeros(0),
                turnover: None,
            },
        }
    }

    /// The certificate's binding constraints, once its residuals are found within tolerance.
    fn binding(
        solve: &Solve,
        labels: &[String],
        bounds: Option<&Names>,
        scale: f64,
    ) -> Vec<Binding> {
        let Certified { kkt, binding, .. } = certify(solve, Named { labels, bounds }, scale);
        assert!(kkt.within_tolerance(), "{kkt:?}");
        binding
    }

    /// Whether `solve`'s weights are one of several, once they're found to be an optimum.
    fn several(solve: &Solve) -> bool {
        let labels = &labels();
        let named = Named {
            labels,
            bounds: None,
        };
        let certified = certify(solve, named, 2.0);
        assert!(certified.kkt.within_tolerance(), "{:?}", certified.kkt);
        certified.several
    }

    /// `½(a + b)² + ½c² + cᵀw` over a budget of 1, which moving weight between A and B adds
    /// nothing to but what `c` charges: within `bounds`, at `weights`, by the budget's
    /// multiplier `lambda`.
    fn two_alike(c: [f64; 3], bounds: (&[f64], &[f64]), weights: [f64; 3], lambda: f64) -> Solve {
        let q = dmatrix![1.0, 1.0, 0.0; 1.0, 1.0, 0.0; 0.0, 0.0, 1.0];
        portfolio(
            (q, DVector::from_column_slice(&c)),
            bounds,
            &weights,
            lambda,
        )
    }

    const OPEN: (&[f64], &[f64]) = (&[-INF, -INF, -INF], &[INF, INF, INF]);

    #[test]
    fn weights_are_one_of_several_along_a_way_that_adds_no_variance() {
        // At (0.25, 0.25, 0.5) every slope is the budget's 0.5, and trading A for B changes
        // nothing: (0.5, 0, 0.5) does as well.
        assert!(several(&two_alike([0.0; 3], OPEN, [0.25, 0.25, 0.5], 0.5)));
        // With A at its floor, at (0, 0.5, 0.5), only B and C are free, and trading one for
        // the other adds variance.
        let floors: (&[f64], &[f64]) = (&[0.0; 3], &[1.0; 3]);
        assert!(!several(&two_alike([0.0; 3], floors, [0.0, 0.5, 0.5], 0.5)));
        // A linear objective's other optima aren't told this way: every weight is free here,
        // and every portfolio does as well.
        let mut linear = two_alike([1.0; 3], OPEN, [0.25, 0.25, 0.5], 1.0);
        linear.problem.objective.quadratic = None;
        assert!(!several(&linear));
    }

    #[test]
    fn a_row_that_holds_is_kept_by_the_ways_weights_are_one_of_several() {
        // A group of A alone, held at its floor of a quarter, is moved by trading A for B, so
        // nothing is left that adds no variance. One of A and B together, held at a half, is
        // kept by it. And a group that doesn't hold keeps nothing.
        let grouped = |members: [f64; 3], (lower, upper): (f64, f64)| {
            let mut solve = two_alike([0.0; 3], OPEN, [0.25, 0.25, 0.5], 0.5);
            solve.problem.constraints.rows = Rows {
                a: DMatrix::from_column_slice(3, 1, &members),
                lower: dvector![lower],
                upper: dvector![upper],
                origins: vec![Origin::Group(0)],
            };
            solve.multipliers.rows = dvector![0.0];
            several(&solve)
        };
        assert!(!grouped([1.0, 0.0, 0.0], (0.25, 1.0)));
        assert!(grouped([1.0, 1.0, 0.0], (0.5, 1.0)));
        assert!(grouped([1.0, 0.0, 0.0], (0.0, 1.0)));
    }

    #[test]
    fn a_cap_with_a_multiplier_is_kept_by_the_ways_weights_are_one_of_several() {
        // From `at`, with the turnover at its cap of a quarter by a multiplier `theta`, and C
        // where it was.
        let turned = |c: [f64; 3], at: [f64; 3], theta: f64, lambda: f64| {
            let mut solve = two_alike(c, OPEN, [0.25, 0.25, 0.5], lambda);
            solve.problem.objective.kinks = Some(Kinks::free(DVector::from_column_slice(&at)));
            solve.problem.constraints.turnover = Some(0.25);
            solve.multipliers.turnover = Some(theta);
            several(&solve)
        };
        // A and B both bought: trading one for the other turns over the same, and does as
        // well. The cap's multiplier of a quarter is on each slope, and the budget's with it.
        assert!(turned([0.0; 3], [0.125, 0.125, 0.5], 0.25, 0.75));
        // A bought and B sold: trading A for B turns over more or less, which the cap's
        // multiplier charges for. These weights are alone, with what A returns and B costs
        // a quarter each way to make them an optimum.
        assert!(!turned([-0.25, 0.25, 0.0], [0.125, 0.375, 0.5], 0.25, 0.5));
        // Without a multiplier the cap holds nothing: selling A for B turns over less, at
        // no cost.
        assert!(turned([0.0; 3], [0.125, 0.375, 0.5], 0.0, 0.5));
    }

    #[test]
    fn a_report_warns_of_too_few_periods_and_of_weights_that_are_one_of_several() {
        let rows = [[0.01, 0.02, -0.01], [-0.02, 0.01, 0.03], [0.0, 0.01, 0.02]];
        let few = Returns::new(&rows[..2]).unwrap();
        let too_few = || Warning::TooFewPeriods {
            periods: 2,
            assets: 3,
        };
        let sample = CovarianceConfig::default();
        assert_eq!(warnings(&few, &sample, false), [too_few()]);
        assert_eq!(
            warnings(&few, &sample, true),
            [too_few(), Warning::NotUnique]
        );
        // One period more than assets is enough for the first, and the second is the
        // weights' own.
        let rows = [rows[0], rows[1], rows[2], [0.01, 0.0, -0.01]];
        let enough = Returns::new(&rows).unwrap();
        assert_eq!(warnings(&enough, &sample, false), []);
        assert_eq!(warnings(&enough, &sample, true), [Warning::NotUnique]);
    }

    #[test]
    fn a_report_warns_of_too_few_periods_only_for_a_covariance_estimated_from_them() {
        let few = Returns::new(&[[0.01, 0.02, -0.01], [-0.02, 0.01, 0.03]]).unwrap();
        let too_few = || Warning::TooFewPeriods {
            periods: 2,
            assets: 3,
        };
        // A given matrix is what it is however few the periods, adjusted or not, and what's
        // left to warn of is the weights' own.
        let given = CovarianceConfig::matrix(&[[4.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]);
        let given = given.unwrap();
        for covariance in [given.clone(), given.shrinkage(0.5).regularization(1e-6)] {
            assert_eq!(warnings(&few, &covariance, false), []);
            assert_eq!(warnings(&few, &covariance, true), [Warning::NotUnique]);
        }
        // Every other estimate is of the periods, with whatever adjusts it.
        for covariance in [
            CovarianceConfig::default().shrinkage(0.5),
            CovarianceConfig::default().regularization(1e-6),
            CovarianceConfig::default().ledoit_wolf(crate::ShrinkageTarget::ConstantVariance),
            CovarianceConfig::exponentially_weighted(10.0),
            CovarianceConfig::semicovariance(),
            CovarianceConfig::semicovariance_below(0.0),
        ] {
            assert_eq!(warnings(&few, &covariance, false), [too_few()]);
        }
    }

    #[test]
    fn a_cap_is_priced_by_what_relaxing_it_takes_off_the_objective() {
        // Variances of 1 and 4, as ½(2a² + 8b²), with A capped at half: the slopes there are
        // 1 and 4, so the budget's multiplier is B's 4 and the cap's is 1 − 4 = −3. For the
        // variance, twice the problem's objective, a unit more of budget adds 8, and a unit
        // more of cap takes 6 off: 2a − 8(1 − a) is −3 at a half, of half the variance.
        let labels = &labels()[..2];
        let q = dmatrix![2.0, 0.0; 0.0, 8.0];
        let solve = portfolio(
            (q, dvector![0.0, 0.0]),
            (&[0.0, 0.0], &[0.5, 1.0]),
            &[0.5, 0.5],
            4.0,
        );
        assert_eq!(
            binding(&solve, labels, Some(&names(&[0.5, 1.0], &[])), 2.0),
            [
                Binding::new(Constraint::Budget, 8.0),
                Binding::new(Constraint::upper("A"), 6.0),
            ]
        );
        // For an objective that's maximized, the budget's price changes sign with it, and the
        // cap's is still what relaxing it gains.
        assert_eq!(
            binding(&solve, labels, Some(&names(&[0.5, 1.0], &[])), -1.0),
            [
                Binding::new(Constraint::Budget, -4.0),
                Binding::new(Constraint::upper("A"), 3.0),
            ]
        );
    }

    #[test]
    fn a_cap_nobody_set_is_the_budgets_and_the_other_floors_to_carry() {
        // All of it in A, where the slopes are 2 and 4: B is at its floor, and A at the 1 that
        // B's floor leaves it, a cap of no one's. The solver may end with the budget's
        // multiplier at A's slope, and B's floor holding the 2 that's left of B's.
        let labels = &labels()[..2];
        let q = dmatrix![2.0, 4.0; 4.0, 16.0];
        let c = dvector![0.0, 0.0];
        let (bounds, weights) = ((&[0.0, 0.0][..], &[1.0, 1.0][..]), &[1.0, 0.0][..]);
        let none = names(&[INF, INF], &[]);
        let on_the_floor = portfolio((q.clone(), c.clone()), bounds, weights, 2.0);
        let expected = [
            Binding::new(Constraint::Budget, 4.0),
            Binding::new(Constraint::lower("B"), 4.0),
        ];
        assert_eq!(binding(&on_the_floor, labels, Some(&none), 2.0), expected);
        // Or with it at B's slope, and that 2 pushing A up against its cap. It's the same
        // optimum, and the same prices: nothing of A's own, which has no cap to relax.
        let on_the_cap = portfolio((q.clone(), c.clone()), bounds, weights, 4.0);
        assert_eq!(binding(&on_the_cap, labels, Some(&none), 2.0), expected);
        // Only the budget carries it. The same equality as a formulation's own stands for
        // nothing of the caller's, so there's nothing to price it by, or to move it to: the
        // cap, which is no one's, isn't there, and B's floor has the nothing it was left.
        let mut formulation = portfolio((q, c), bounds, weights, 4.0);
        formulation.problem.constraints.equalities.origins = vec![Origin::Formulation];
        assert_eq!(
            binding(&formulation, labels, Some(&none), 2.0),
            [Binding::new(Constraint::lower("B"), 0.0)]
        );

        // A cap of 1 that the bounds do give is A's own, and priced as the solver left it.
        let given = names(&[1.0, 1.0], &[]);
        assert_eq!(
            binding(&on_the_cap, labels, Some(&given), 2.0),
            [
                Binding::new(Constraint::Budget, 8.0),
                Binding::new(Constraint::upper("A"), 4.0),
                Binding::new(Constraint::lower("B"), 0.0),
            ]
        );
        // A price of zero has no sign, though it's the negative of a multiplier of 0.
        let prices = binding(&on_the_floor, labels, Some(&given), 2.0);
        assert_eq!(prices[1], Binding::new(Constraint::upper("A"), 0.0));
        assert!(prices[1].shadow_price().is_sign_positive());
    }

    #[test]
    fn a_multiplier_with_the_wrong_sign_prices_its_limit_at_nothing() {
        // Half in each of variances 1 and 4, as ½(2a² + 8b²), where the slopes are 1 and 4 and
        // the budget's multiplier is B's 4. That leaves −3 on A's bound, which is a cap's sign:
        // with A held there by a floor instead, the point isn't an optimum, the residual of
        // dual feasibility says so, and lowering that floor gains nothing.
        let labels = &labels()[..2];
        let q = dmatrix![2.0, 0.0; 0.0, 8.0];
        let wrong = |bounds: (&[f64], &[f64]), weights: &[f64], lambda: f64, caps: [f64; 2]| {
            let solve = portfolio((q.clone(), dvector![0.0, 0.0]), bounds, weights, lambda);
            let own = names(&caps, &[]);
            let bounds = Some(&own);
            let Certified { kkt, binding, .. } = certify(&solve, Named { labels, bounds }, 2.0);
            assert!(kkt.dual() > 0.25, "{kkt:?}");
            assert_eq!(kkt.stationarity(), 0.0, "{kkt:?}");
            binding
        };
        let floored = wrong((&[0.5, 0.0], &[1.0, 1.0]), &[0.5, 0.5], 4.0, [INF, INF]);
        assert_eq!(
            floored,
            [
                Binding::new(Constraint::Budget, 8.0),
                Binding::new(Constraint::lower("A"), 0.0),
            ]
        );
        // And at (0.9, 0.1) the slopes are 1.8 and 0.8, so A's bound has 1, a floor's sign:
        // raising a cap that holds it there gains nothing either.
        let capped = wrong((&[0.0, 0.0], &[0.9, 1.0]), &[0.9, 0.1], 0.8, [0.9, 1.0]);
        assert_eq!(
            capped,
            [
                Binding::new(Constraint::Budget, 1.6),
                Binding::new(Constraint::upper("A"), 0.0),
            ]
        );
    }

    #[test]
    fn an_asset_with_equal_bounds_binds_at_both() {
        // A fixed at a quarter, by a floor and a cap of its own, and B with the rest: the cap
        // no one gave it, at the 0.75 that A's floor leaves. The slopes are 0.5 and 6, so
        // with the budget's multiplier at B's 6, A's bound has −5.5: nothing at its floor, and
        // 11 of variance for each unit its cap is raised.
        let labels = &labels()[..2];
        let q = dmatrix![2.0, 0.0; 0.0, 8.0];
        let c = dvector![0.0, 0.0];
        let (bounds, weights) = ((&[0.25, 0.0][..], &[0.25, 0.75][..]), &[0.25, 0.75][..]);
        let own = names(&[0.25, INF], &[]);
        let expected = [
            Binding::new(Constraint::Budget, 12.0),
            Binding::new(Constraint::lower("A"), 0.0),
            Binding::new(Constraint::upper("A"), 11.0),
        ];
        let solve = portfolio((q.clone(), c.clone()), bounds, weights, 6.0);
        assert_eq!(binding(&solve, labels, Some(&own), 2.0), expected);
        // With a unit of it left on B's cap instead, the budget carries that unit, and A's
        // bound with it: the same prices.
        let solve = portfolio((q, c), bounds, weights, 7.0);
        assert_eq!(binding(&solve, labels, Some(&own), 2.0), expected);
    }

    /// `½‖x‖² + cᵀx` on three assets within 0 and 1, summing to 1, with a row on the total of
    /// `members` within `limits`: at `weights`, by the budget's multiplier and the row's.
    fn grouped(
        c: [f64; 3],
        (members, limits): ([f64; 3], (f64, f64)),
        weights: [f64; 3],
        (lambda, mu): (f64, f64),
    ) -> Solve {
        let q = DMatrix::identity(3, 3);
        let bounds = (&[0.0; 3][..], &[1.0; 3][..]);
        let mut solve = portfolio(
            (q, DVector::from_column_slice(&c)),
            bounds,
            &weights,
            lambda,
        );
        solve.problem.constraints.rows = Rows {
            a: DMatrix::from_column_slice(3, 1, &members),
            lower: dvector![limits.0],
            upper: dvector![limits.1],
            origins: vec![Origin::Group(0)],
        };
        solve.multipliers.rows = dvector![mu];
        solve
    }

    #[test]
    fn a_group_is_priced_by_its_name_at_the_limit_it_holds_at() {
        let labels = labels();
        let paid = names(&[INF; 3], &["paid"]);
        // A and B capped at half together: the slopes x + c leave −0.75 on each and 0.5 on C,
        // which is the budget's multiplier, so the cap's is −1.25.
        let capped = grouped(
            [-1.0, -1.0, 0.0],
            ([1.0, 1.0, 0.0], (-INF, 0.5)),
            [0.25, 0.25, 0.5],
            (0.5, -1.25),
        );
        assert_eq!(
            binding(&capped, &labels, Some(&paid), 1.0),
            [
                Binding::new(Constraint::Budget, 0.5),
                Binding::new(Constraint::group_upper("paid"), 1.25),
            ]
        );
        // B and C held up to 0.8 together: the budget's is A's slope, −0.8, and the floor's
        // the 1.2 that's left of the others' 0.4.
        let floored = grouped(
            [-1.0, 0.0, 0.0],
            ([0.0, 1.0, 1.0], (0.8, INF)),
            [0.2, 0.4, 0.4],
            (-0.8, 1.2),
        );
        assert_eq!(
            binding(&floored, &labels, Some(&paid), 1.0),
            [
                Binding::new(Constraint::Budget, -0.8),
                Binding::new(Constraint::group_lower("paid"), 1.2),
            ]
        );
        // A and B at 0.7 together, exactly: the floor has all of a multiplier that pushes up,
        // and the cap none of it.
        let exact = grouped(
            [0.0, 0.0, -1.0],
            ([1.0, 1.0, 0.0], (0.7, 0.7)),
            [0.35, 0.35, 0.3],
            (-0.7, 1.05),
        );
        assert_eq!(
            binding(&exact, &labels, Some(&paid), 1.0),
            [
                Binding::new(Constraint::Budget, -0.7),
                Binding::new(Constraint::group_lower("paid"), 1.05),
                Binding::new(Constraint::group_upper("paid"), 0.0),
            ]
        );
        // A group that doesn't hold isn't there, and its multiplier counts for nothing: the
        // weights that are optimal without it, under a cap of 0.9.
        let loose = grouped(
            [0.0, 0.0, 0.0],
            ([1.0, 1.0, 0.0], (-INF, 0.9)),
            [1.0 / 3.0; 3],
            (1.0 / 3.0, 0.0),
        );
        assert_eq!(
            binding(&loose, &labels, Some(&paid), 1.0),
            [Binding::new(Constraint::Budget, 1.0 / 3.0)]
        );
    }

    #[test]
    fn a_target_return_is_priced_and_a_formulations_own_equality_isnt() {
        // Variances of 1 and 4 at expected returns of 1 and 2, with a target of 1.5: half in
        // each. The slopes, 1 and 4, are the budget's multiplier and one and two of the
        // target's: −2 and 3.
        let labels = &labels()[..2];
        let q = dmatrix![2.0, 0.0; 0.0, 8.0];
        let mut solve = portfolio(
            (q, dvector![0.0, 0.0]),
            (&[-INF; 2], &[INF; 2]),
            &[0.5, 0.5],
            0.0,
        );
        solve.problem.constraints.equalities = Equalities::target_return(&dvector![1.0, 2.0], 1.5);
        solve.multipliers.equalities = dvector![-2.0, 3.0];
        assert_eq!(
            binding(&solve, labels, None, 2.0),
            [
                Binding::new(Constraint::Budget, -4.0),
                Binding::new(Constraint::TargetReturn, 6.0),
            ]
        );
        // The same equalities as a formulation's own stand for nothing of the caller's.
        solve.problem.constraints.equalities.origins = vec![Origin::Formulation; 2];
        assert_eq!(binding(&solve, labels, None, 2.0), []);
    }

    #[test]
    fn a_turnover_cap_is_priced_where_it_holds() {
        // From (0.25, 0.75) to a half each turns over a half. At that cap, a multiplier of
        // 0.75 on it is what each unit more of turnover is worth, in an objective twice the
        // problem's and maximized.
        let labels = &labels()[..2];
        let turned = |cap: f64| {
            let mut objective = Objective::linear(dvector![-0.75, 0.75]);
            objective.kinks = Some(Kinks::free(dvector![0.25, 0.75]));
            let mut constraints = Constraints::none(2);
            constraints.turnover = Some(cap);
            Solve {
                problem: Problem::new(objective, constraints),
                weights: dvector![0.5, 0.5],
                multipliers: Multipliers {
                    equalities: DVector::zeros(0),
                    rows: DVector::zeros(0),
                    turnover: Some(0.75),
                },
            }
        };
        let Certified {
            kkt,
            binding: prices,
            ..
        } = certify(
            &turned(0.5),
            Named {
                labels,
                bounds: None,
            },
            -2.0,
        );
        assert!(kkt.within_tolerance(), "{kkt:?}");
        assert_eq!(prices, [Binding::new(Constraint::Turnover, 1.5)]);
        // Below the cap its multiplier counts for nothing, which leaves these weights short
        // of optimal, and the cap out of what binds.
        let Certified {
            kkt,
            binding: prices,
            ..
        } = certify(
            &turned(1.0),
            Named {
                labels,
                bounds: None,
            },
            -2.0,
        );
        assert!(!kkt.within_tolerance(), "{kkt:?}");
        assert_eq!(prices, []);
    }
}
