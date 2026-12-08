//! Feasibility: a portfolio within resolved bounds and groups to start a solver from, and the
//! range of expected returns the portfolios within them reach, with the program the simplex
//! method finds both from.

use crate::CutupError;
use crate::certificate::Solve;
use crate::kkt;
use crate::problem::{Constraints, Equalities, Multipliers, Objective, Origin, Problem};
use crate::solver::Steps;
use crate::solver::active_set;
use crate::solver::simplex::{self, Outcome, Start};
use nalgebra::{DMatrix, DVector};

/// A portfolio summing to 1 within resolved `bounds`, to start the solver from:
/// [`interior_start`] without groups. With them, a vertex from the simplex method's first
/// phase, which also finds whether the groups can all be met at once.
///
/// The simplex method's pivots count in `steps`.
///
/// # Errors
///
/// [`CutupError::InfeasibleGroups`] with no name if they can't.
pub(crate) fn feasible_start(
    bounds: &active_set::Bounds,
    steps: &mut Steps,
) -> Result<DVector<f64>, CutupError> {
    let rows = &bounds.rows;
    let (n, r) = rows.a.shape();
    if r == 0 {
        return Ok(interior_start(bounds));
    }
    let infeasible = CutupError::InfeasibleGroups { group: None };
    let Some(w) = Program::new(bounds, None).vertex(n, steps)? else {
        return Err(infeasible);
    };
    // The simplex method accepts rows missed by up to 1e-9 of their terms, far more than the
    // rounding of a sum of weights, which the bounds and each group are held to. The solver
    // can't meet groups that only that looser tolerance can, so they can't all be met.
    if meets(bounds, &w, active_set::sum_rounding(n, 1.0)) {
        Ok(w)
    } else {
        Err(infeasible)
    }
}

/// The linear program over the weights `w`, then each group's total `tⱼ`: `1ᵀw = 1`, then
/// `μᵀw = ρ` for a target `(μ, ρ)` if there's one, then `aⱼᵀw − tⱼ = 0` for each group, with the
/// weights within resolved bounds and the totals within the groups' limits. Its rows are
/// labeled as the budget, the target return and each group.
struct Program {
    a: DMatrix<f64>,
    b: DVector<f64>,
    origins: Vec<Origin>,
    lower: DVector<f64>,
    upper: DVector<f64>,
}

impl Program {
    fn new(bounds: &active_set::Bounds, target: Option<(&DVector<f64>, f64)>) -> Self {
        let rows = &bounds.rows;
        let (n, r) = rows.a.shape();
        let first = 1 + usize::from(target.is_some());
        let mut a = DMatrix::zeros(first + r, n + r);
        let mut b = DVector::zeros(first + r);
        let mut origins = vec![Origin::Budget];
        a.row_mut(0).columns_mut(0, n).fill(1.0);
        b[0] = 1.0;
        if let Some((mu, rho)) = target {
            a.view_mut((1, 0), (1, n)).copy_from(&mu.transpose());
            b[1] = rho;
            origins.push(Origin::TargetReturn);
        }
        origins.extend((0..r).map(Origin::Group));
        a.view_mut((first, 0), (r, n))
            .copy_from(&rows.a.transpose());
        a.view_mut((first, n), (r, r)).fill_diagonal(-1.0);
        let both = |weights: &DVector<f64>, groups: &DVector<f64>| {
            DVector::from_iterator(n + r, weights.iter().chain(groups.iter()).copied())
        };
        Program {
            a,
            b,
            origins,
            lower: both(&bounds.lower, &rows.lower),
            upper: both(&bounds.upper, &rows.upper),
        }
    }

    /// The program at `cost`, from scratch, its pivots counted in `steps`.
    fn solve(&self, cost: &DVector<f64>, steps: &mut Steps) -> Result<Outcome, CutupError> {
        let constraints = Constraints {
            equalities: Equalities {
                e: self.a.transpose(),
                b: self.b.clone(),
                origins: self.origins.clone(),
            },
            ..Constraints::bounds(self.lower.clone(), self.upper.clone())
        };
        let problem = Problem::new(Objective::linear(cost.clone()), constraints);
        Ok(simplex::solve(&problem, Start::Cold(&[]), steps)?.0)
    }

    /// The `n` weights of a vertex of this program, from the simplex method with no objective,
    /// or `None` if it has none. With no objective, nothing is unbounded.
    fn vertex(&self, n: usize, steps: &mut Steps) -> Result<Option<DVector<f64>>, CutupError> {
        Ok(match self.solve(&DVector::zeros(self.a.ncols()), steps)? {
            Outcome::Optimal(solution) => Some(solution.x.rows(0, n).into_owned()),
            _ => None,
        })
    }

    /// The lowest expected return `μᵀw` within resolved `bounds`, from this program without a
    /// target, or with `highest` the highest, and the bounds of every portfolio that reaches
    /// it. [`CutupError::InfeasibleGroups`] if the program has no solution, or only one that
    /// misses the bounds or a group by more than the rounding of a sum, as [`feasible_start`]
    /// finds.
    ///
    /// Those portfolios are the program's optimal face: at an optimum with multipliers `y`,
    /// each variable whose reduced cost `cⱼ − aⱼᵀy` isn't 0 is held where the optimum has it,
    /// at a bound, by every optimum. So the face holds those weights and groups' totals there,
    /// and keeps the others' bounds. A reduced cost counts as 0 within the simplex method's own
    /// rounding of it. A group's total is never held with all of its members: its row has a
    /// basic variable, a member, the total or the row's artificial variable, and either of the
    /// last two leaves the total a reduced cost of 0.
    fn end(
        &self,
        mu: &DVector<f64>,
        bounds: &active_set::Bounds,
        highest: bool,
        steps: &mut Steps,
    ) -> Result<End, CutupError> {
        let (n, columns) = (mu.len(), self.a.ncols());
        let sign = if highest { -1.0 } else { 1.0 };
        let cost = DVector::from_fn(columns, |j, _| if j < n { sign * mu[j] } else { 0.0 });
        let Outcome::Optimal(solution) = self.solve(&cost, steps)? else {
            return Err(CutupError::InfeasibleGroups { group: None });
        };
        let x = &solution.x;
        let weights = x.rows(0, n).into_owned();
        // As for feasible_start: the simplex method accepts rows missed by up to 1e-9 of
        // their terms, so groups only that looser tolerance meets can't all be met.
        if !meets(bounds, &weights, active_set::sum_rounding(n, 1.0)) {
            return Err(CutupError::InfeasibleGroups { group: None });
        }
        let (reduced, held) = reduced_costs(&cost, &self.a, &solution.y);
        let mut face = bounds.clone();
        for j in (0..n).filter(|&j| held[j]) {
            face.lower[j] = weights[j];
            face.upper[j] = weights[j];
        }
        for k in (0..bounds.rows.a.ncols()).filter(|&k| held[n + k]) {
            face.rows.lower[k] = x[n + k];
            face.rows.upper[k] = x[n + k];
        }
        // The asset a target just inside the end moves weight into: of those at their lower
        // bound with room above them, the one whose reduced cost is least, as the greedy
        // fill's next in order. Not only those held: at a degenerate end, one can sit in the
        // basis at its bound, with a reduced cost of 0, and a basic variable comes back only
        // within rounding of its bound, so within 1e-12 of it counts, as the reference counts.
        let next = (0..n)
            .filter(|&j| {
                (weights[j] - bounds.lower[j]).abs() <= 1e-12 && weights[j] < bounds.upper[j]
            })
            .min_by(|&i, &j| reduced[i].abs().total_cmp(&reduced[j].abs()))
            .map_or(0.0, |j| mu[j].abs());
        let groups = solution.y.len() - 1;
        Ok(End {
            value: mu.dot(&weights),
            rounding: (mu.component_mul(&weights).abs() * 1e-12).sum() + next * 1e-12,
            face,
            holds: Holds {
                budget: solution.y[0],
                groups: solution.y.rows(1, groups).into_owned(),
                reduced: reduced.rows(0, n).into_owned(),
                held,
            },
        })
    }
}

/// The reduced costs `cⱼ − aⱼᵀy` of a linear program `min cᵀx` subject to `Ax = b` at an
/// optimum with multipliers `y`, and which aren't 0. As the simplex method counts them, each is
/// a difference of terms up to `|cⱼ| + |aⱼ|ᵀ|y|`, so only beyond `1e-9` of that counts, but
/// never less than `1e-14` of the largest such sum.
pub(super) fn reduced_costs(
    cost: &DVector<f64>,
    a: &DMatrix<f64>,
    y: &DVector<f64>,
) -> (DVector<f64>, Vec<bool>) {
    let reduced = cost - a.tr_mul(y);
    let magnitude = cost.abs() + a.abs().tr_mul(&y.abs());
    let floor = 1e-14 * magnitude.amax();
    let nonzero = (0..cost.len())
        .map(|j| reduced[j].abs() > (1e-9 * magnitude[j]).max(floor))
        .collect();
    (reduced, nonzero)
}

/// An end of the range of expected returns within the bounds, from [`Program::end`]: its
/// expected return, the rounding of that, the bounds of every portfolio that reaches it, and
/// what holds them.
struct End {
    value: f64,
    rounding: f64,
    face: active_set::Bounds,
    holds: Holds,
}

/// What holds an end of the range's face: the multipliers of the linear program the end is
/// the optimum of, within the bounds and the budget. It minimizes `sμᵀw`, `s` being 1 for the
/// lowest end and −1 for the highest, so with `y` for the budget, `y_g` for the groups' rows
/// `A` and the weights' reduced costs `d`, `sμ = y·1 + A·y_g + d`.
///
/// A weight whose reduced cost isn't 0 is held where the end has it, at a bound, and so is a
/// group's total, whose reduced cost is its row's multiplier.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Holds {
    /// The budget's multiplier, `y`.
    pub(super) budget: f64,
    /// Each group's row's, `y_g`.
    pub(super) groups: DVector<f64>,
    /// Each weight's reduced cost, `d`.
    pub(super) reduced: DVector<f64>,
    /// Which the face holds: each weight, then each group's total.
    pub(super) held: Vec<bool>,
}

/// A target at an end of the range. [`ReturnRange::problem`] poses it on the end's face with
/// only the budget, which the solvers resolve better than the target's own equality there.
/// This is the target's own problem, for a report to certify the face's optimum by.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AtEnd {
    /// The budget and the target.
    pub(super) equalities: Equalities,
    /// The bounds as resolved, before the face held any of them.
    pub(super) bounds: active_set::Bounds,
    /// Whether it's the highest end, or the lowest.
    pub(super) highest: bool,
    /// What holds the face.
    pub(super) holds: Holds,
}

impl AtEnd {
    /// This end as the optimum of the linear program it's the end of, at `weights`, by
    /// [what holds its face](Holds): the most expected return within the bounds as resolved
    /// and the budget, as the least of its negative, or for the lowest end the least. For a
    /// report of the most return the bounds allow, which no target stands behind.
    pub(crate) fn program(self, weights: DVector<f64>) -> Solve {
        let AtEnd {
            equalities,
            bounds,
            highest,
            holds,
        } = self;
        // The target's own column is the expected returns.
        let mu = equalities.e.column(1).into_owned();
        let cost = if highest { -mu } else { mu };
        let mut constraints = super::bounds::constraints(&bounds);
        constraints.equalities = Equalities::budget(weights.len());
        Solve {
            problem: Problem::new(Objective::linear(cost), constraints),
            weights,
            multipliers: Multipliers {
                equalities: DVector::from_element(1, holds.budget),
                rows: holds.groups,
                turnover: None,
            },
        }
    }

    /// The solve of the face's problem, restated as one of the target's own: the same
    /// objective and weights within the bounds as resolved, with the target's equality, and
    /// multipliers that meet its optimality conditions where the face's meet the face's.
    ///
    /// On the face, a held weight's multiplier `ν′` takes either sign, where its own bounds
    /// give it one. The target's equality is what the face stands in for, and
    /// [what holds the face](Holds) says what a multiplier on it does: `−sτ` on the target
    /// adds `τy` to the budget's, `τy_g` to the groups' and `τd` to each weight's, which
    /// pushes every held one toward the sign of the bound that holds it. So each `τ` from
    /// some least one up meets the target's conditions, and that least one is taken: the
    /// largest `−ν′/d` of a held weight or total with room between its own limits, or 0. It's
    /// the variance a unit of the target is worth from inside the range, by the multipliers
    /// the face's solver ended with.
    pub(crate) fn restated(self, solved: Solve) -> Solve {
        let AtEnd {
            equalities,
            bounds,
            highest,
            holds,
        } = self;
        let Holds {
            budget,
            groups,
            reduced,
            held,
        } = holds;
        let standing = kkt::standing(&solved.problem, &solved.weights, &solved.multipliers);
        let face = solved.multipliers;
        let n = reduced.len();
        let weights = (0..n)
            .filter(|&j| held[j] && bounds.lower[j] < bounds.upper[j])
            .filter_map(|j| standing.bounds[j].map(|(_, multiplier)| -multiplier / reduced[j]));
        let totals = (0..groups.len())
            .filter(|&k| held[n + k] && bounds.rows.lower[k] < bounds.rows.upper[k])
            .filter(|&k| standing.rows[k].is_some())
            .map(|k| -face.rows[k] / groups[k]);
        let tau = weights.chain(totals).fold(0.0, f64::max);
        let target = if highest { tau } else { -tau };
        let multipliers = Multipliers {
            equalities: DVector::from_column_slice(&[face.equalities[0] + tau * budget, target]),
            rows: &face.rows + groups * tau,
            turnover: face.turnover,
        };
        let Problem {
            objective,
            constraints: posed,
        } = solved.problem;
        let mut constraints = super::bounds::constraints(&bounds);
        constraints.equalities = equalities;
        constraints.turnover = posed.turnover;
        Solve {
            problem: Problem::new(objective, constraints),
            weights: solved.weights,
            multipliers,
        }
    }
}

/// Whether `w` sums to 1 and meets resolved `bounds`, groups included, each to within
/// `rounding`.
pub(super) fn meets(bounds: &active_set::Bounds, w: &DVector<f64>, rounding: f64) -> bool {
    let within = |x: &DVector<f64>, lower: &DVector<f64>, upper: &DVector<f64>| {
        (0..x.len()).all(|i| lower[i] - rounding <= x[i] && x[i] <= upper[i] + rounding)
    };
    let rows = &bounds.rows;
    let one = DVector::from_element(1, 1.0);
    within(&DVector::from_element(1, w.sum()), &one, &one)
        && within(w, &bounds.lower, &bounds.upper)
        && within(&rows.a.tr_mul(w), &rows.lower, &rows.upper)
}

/// A point strictly inside resolved `bounds` with weights summing to 1, where they allow one:
/// `l + t(u − l)` for the `t` that sums to 1. With the default bounds that's equal weights.
pub(crate) fn interior_start(bounds: &active_set::Bounds) -> DVector<f64> {
    let room = &bounds.upper - &bounds.lower;
    let t = match room.sum() {
        total if total > 0.0 => ((1.0 - bounds.lower.sum()) / total).clamp(0.0, 1.0),
        _ => 0.0,
    };
    &bounds.lower + room * t
}

/// A target-return problem from [`ReturnRange::target_problem`]: its equalities and bounds,
/// and a start that meets them. For a target at an end of the range, they're the end's face
/// and the budget, and `end` has the target's own problem.
pub(crate) struct TargetProblem {
    pub(crate) equalities: Equalities,
    pub(crate) bounds: active_set::Bounds,
    pub(crate) start: DVector<f64>,
    pub(crate) end: Option<AtEnd>,
}

impl TargetProblem {
    /// Its part of the problem form: the bounds, their groups' rows and the equalities.
    pub(crate) fn constraints(&self) -> Constraints {
        Constraints {
            equalities: self.equalities.clone(),
            ..super::bounds::constraints(&self.bounds)
        }
    }
}

/// The lowest and highest expected return of any portfolio within resolved bounds, and the
/// portfolios that reach them. Without groups: start every asset at its lower bound, then
/// raise assets to their upper bounds in order of expected return until the weights sum to 1.
/// With groups, which that can break, from the simplex method.
pub(crate) struct ReturnRange {
    pub(super) lowest: f64,
    pub(super) highest: f64,
    /// How far from the lowest and the highest a target is within rounding of them.
    pub(super) tolerances: (f64, f64),
    pub(super) ends: Ends,
}

/// How a [`ReturnRange`] found its ends, and what it keeps of them.
pub(super) enum Ends {
    /// Filled in order of expected return.
    Filled {
        /// The portfolios with the lowest and the highest expected return.
        weights: Box<(DVector<f64>, DVector<f64>)>,
        /// The expected return of the last asset raised above its lower bound by more than
        /// rounding leaves of the budget, for the lowest and the highest, or `None` if the
        /// lower bounds already sum to 1, to rounding.
        margins: (Option<f64>, Option<f64>),
        /// The assets by expected return, highest first, ties in column order.
        descending: Vec<usize>,
    },
    /// From the simplex method: the bounds of the portfolios at the lowest, and at the highest,
    /// each with what holds them.
    Faces(Box<(Face, Face)>),
}

/// An end's face from the simplex method: its bounds, and what holds them.
pub(super) type Face = (active_set::Bounds, Holds);

impl ReturnRange {
    /// [`CutupError::InfeasibleGroups`] if no portfolio within the bounds meets every group.
    /// With groups, the simplex method's pivots to each end count in `steps`.
    pub(crate) fn new(
        mu: &DVector<f64>,
        bounds: &active_set::Bounds,
        steps: &mut Steps,
    ) -> Result<Self, CutupError> {
        if bounds.rows.a.ncols() == 0 {
            return Ok(ReturnRange::filled(mu, bounds));
        }
        let program = Program::new(bounds, None);
        let (low, high) = (
            program.end(mu, bounds, false, steps)?,
            program.end(mu, bounds, true, steps)?,
        );
        Ok(ReturnRange {
            lowest: low.value,
            highest: high.value,
            tolerances: (low.rounding, high.rounding),
            ends: Ends::Faces(Box::new(((low.face, low.holds), (high.face, high.holds)))),
        })
    }

    /// [`ReturnRange::new`] without groups.
    fn filled(mu: &DVector<f64>, bounds: &active_set::Bounds) -> Self {
        // Stable sorts, so that ties are filled in column order, as argmin and argmax pick.
        // `total_cmp` puts -0 before +0, so the sorts compare each expected return plus 0,
        // which turns a -0 into +0 and leaves every other value as it is: they're a tie, as
        // `<` has them.
        let key: Vec<f64> = mu.iter().map(|&m| m + 0.0).collect();
        let mut ascending: Vec<usize> = (0..mu.len()).collect();
        ascending.sort_by(|&i, &j| key[i].total_cmp(&key[j]));
        let mut descending: Vec<usize> = (0..mu.len()).collect();
        descending.sort_by(|&i, &j| key[j].total_cmp(&key[i]));
        // What the raises' rounding can leave of the budget, as a sum of weights is held to: ten
        // caps of 0.1 leave 1.4e-16 of it.
        let spent = active_set::sum_rounding(mu.len(), 1.0);
        let fill = |order: &[usize]| {
            let mut weights = bounds.lower.clone();
            let mut left = 1.0 - bounds.lower.sum();
            let mut margin = None;
            for &i in order {
                if left <= 0.0 {
                    break;
                }
                let room = bounds.upper[i] - bounds.lower[i];
                let raise = room.min(left);
                if raise > 0.0 {
                    // A raise to the cap is the cap: l + (u − l) can round past u, or short of
                    // it, where the asset would pass for one with room left. A raise by what's
                    // left can still round past u.
                    weights[i] = if raise == room {
                        bounds.upper[i]
                    } else {
                        (weights[i] + raise).min(bounds.upper[i])
                    };
                    left -= raise;
                    // An asset raised only by what rounding left of the budget, so that the
                    // weights still sum to 1, isn't the margin: it's the next asset a target
                    // moves weight into, and as the margin it would be left out of that end's
                    // rounding.
                    if raise > spent {
                        margin = Some(mu[i]);
                    }
                }
            }
            (mu.dot(&weights), weights, margin)
        };
        let (lowest, lowest_weights, low_margin) = fill(&ascending);
        let (highest, highest_weights, high_margin) = fill(&descending);
        // The terms an end's expected return sums, and the next asset a target just inside it
        // moves weight into: the first in fill order with room left whose expected return isn't
        // tied with the margin's, since moving weight between those doesn't change the return.
        // Each term is scaled before summing, so that means near f64::MAX can't overflow.
        let rounding = |w: &DVector<f64>, order: &[usize], margin: Option<f64>| {
            let next = order
                .iter()
                .find(|&&i| w[i] < bounds.upper[i] && Some(mu[i]) != margin)
                .map_or(0.0, |&i| mu[i].abs());
            (mu.component_mul(w).abs() * 1e-12).sum() + next * 1e-12
        };
        ReturnRange {
            lowest,
            highest,
            tolerances: (
                rounding(&lowest_weights, &ascending, low_margin),
                rounding(&highest_weights, &descending, high_margin),
            ),
            ends: Ends::Filled {
                weights: Box::new((lowest_weights, highest_weights)),
                margins: (low_margin, high_margin),
                descending,
            },
        }
    }

    /// The highest expected return of any portfolio within the bounds.
    pub(crate) fn highest(&self) -> f64 {
        self.highest
    }

    /// Returns `target` if some portfolio within the bounds reaches it: one within rounding
    /// of the lowest or highest is moved onto it.
    ///
    /// Rounding is measured at each end on its own, as `1e-12` of `Σ|μᵢwᵢ| + |μₖ|`: the terms
    /// that end's portfolio sums for its expected return, and the expected return of `k`, the
    /// next asset in fill order with room left and not tied with the margin, which a target
    /// just inside the end moves weight into. A target closer than that needs a change in
    /// `k`'s weight below the rounding of the others'. A mean far from the rest widens only
    /// the tolerance of an end that holds its asset or would move into it next.
    pub(crate) fn reachable(&self, target: f64) -> Result<f64, CutupError> {
        let (lowest, highest) = (self.lowest, self.highest);
        let (low, high) = self.tolerances;
        if target < lowest - low || target > highest + high {
            return Err(CutupError::TargetReturnOutOfRange {
                target_return: target,
                lowest,
                highest,
            });
        }
        // From either side: just inside an end, only a sliver of portfolios next to its face
        // reach the target, and the solvers resolve that to rounding no better than the face.
        // In a range narrower than that, to the nearer end.
        let (below, above) = (target - lowest, highest - target);
        Ok(match (below <= low, above <= high) {
            (false, false) => target,
            (true, false) => lowest,
            (false, true) => highest,
            (true, true) if below < above => lowest,
            (true, true) => highest,
        })
    }

    /// The equalities and bounds of a long-only problem at expected return `target`, the
    /// budget and the target, and a start that meets them. At an end of the range, the bounds
    /// are those of the portfolios that reach it, its face, and the target needs no equality of
    /// its own.
    /// Without groups, those fill the bounds in order of expected return, so every asset but
    /// those tied at the margin is fixed, and a start inside the range holds only assets next
    /// to each other in expected return. With groups, the face and the start come from the
    /// simplex method, whose pivots count in `steps`.
    pub(crate) fn target_problem(
        mu: &DVector<f64>,
        bounds: active_set::Bounds,
        target: f64,
        steps: &mut Steps,
    ) -> Result<TargetProblem, CutupError> {
        ReturnRange::new(mu, &bounds, steps)?.problem(mu, bounds, target, steps)
    }

    /// [`ReturnRange::target_problem`] on this range, which `mu` and `bounds` built, so that a
    /// caller solving at many targets finds the range's ends once.
    pub(crate) fn problem(
        &self,
        mu: &DVector<f64>,
        bounds: active_set::Bounds,
        target: f64,
        steps: &mut Steps,
    ) -> Result<TargetProblem, CutupError> {
        let n = mu.len();
        let target = self.reachable(target)?;
        if target == self.lowest || target == self.highest {
            let highest = target == self.highest;
            let face = self.face(mu, &bounds, highest);
            let end = AtEnd {
                equalities: Equalities::target_return(mu, target),
                holds: self.holds(mu, highest),
                highest,
                bounds,
            };
            return Ok(TargetProblem {
                equalities: Equalities::budget(n),
                start: feasible_start(&face, steps)?,
                bounds: face,
                end: Some(end),
            });
        }
        Ok(TargetProblem {
            equalities: Equalities::target_return(mu, target),
            start: self.start(mu, &bounds, target, steps)?,
            bounds,
            end: None,
        })
    }

    /// What holds the face of the highest end, or the lowest. With groups, the simplex
    /// method's multipliers. Without them, the ends fill the bounds in order of expected
    /// return, so the budget's multiplier is the margin's own cost, `sμₘ`, and each weight's
    /// reduced cost is what its cost differs from that by: 0 for an asset tied with the
    /// margin, which the face leaves its bounds. Without a margin, the lower bounds sum to 1
    /// and leave one portfolio, held by its own bounds and nothing of the program's.
    fn holds(&self, mu: &DVector<f64>, highest: bool) -> Holds {
        let margins = match &self.ends {
            Ends::Filled { margins, .. } => margins,
            Ends::Faces(faces) => {
                return if highest {
                    faces.1.1.clone()
                } else {
                    faces.0.1.clone()
                };
            }
        };
        let margin = if highest { margins.1 } else { margins.0 };
        let n = mu.len();
        let Some(margin) = margin else {
            return Holds {
                budget: 0.0,
                groups: DVector::zeros(0),
                reduced: DVector::zeros(n),
                held: vec![false; n],
            };
        };
        let (budget, reduced) = if highest {
            (-margin, mu.map(|m| margin - m))
        } else {
            (margin, mu.map(|m| m - margin))
        };
        Holds {
            budget,
            groups: DVector::zeros(0),
            reduced,
            held: mu.iter().map(|&m| m != margin).collect(),
        }
    }

    /// A portfolio within the bounds reaching `target`. With every asset at its lower bound,
    /// the budget left over is a window laid along the assets sorted by expected return, each
    /// taking up to its room above its lower bound. At one end the window holds the highest
    /// return portfolio and at the other the lowest, and between them its return falls
    /// linearly from one breakpoint, where it meets an asset's edge, to the next. So the target
    /// is reached exactly by holding only assets next to each other in expected return. An
    /// asset whose expected return is far from the rest is held only if the target needs it:
    /// a start holding a little of every asset would leave it free in the solver's first step,
    /// where its expected return swamps the target's constraint.
    ///
    /// With groups, a vertex from the simplex method of the portfolios that reach the target.
    fn start(
        &self,
        mu: &DVector<f64>,
        bounds: &active_set::Bounds,
        target: f64,
        steps: &mut Steps,
    ) -> Result<DVector<f64>, CutupError> {
        let Ends::Filled {
            descending,
            weights,
            ..
        } = &self.ends
        else {
            // The target is inside the range, so some portfolio reaches it.
            return Program::new(bounds, Some((mu, target)))
                .vertex(mu.len(), steps)?
                .ok_or(CutupError::NotConverged);
        };
        // Divided by the largest in magnitude, so that no sum below can overflow. The target
        // is strictly inside the range, so some expected return isn't 0.
        let scale = mu.amax();
        let (mu, target) = (mu / scale, target / scale);
        let budget = 1.0 - bounds.lower.sum();
        // Highest first, ties in column order, as the highest return portfolio fills them.
        let order = descending;
        // Each asset's stretch of the line, no longer than the budget.
        let mut edges = vec![0.0];
        for &i in order {
            let room = (bounds.upper[i] - bounds.lower[i]).min(budget);
            edges.push(edges[edges.len() - 1] + room);
        }
        // The window starting `s` along the line. l + (u − l) can round past u.
        let at = |s: f64| {
            let mut w = bounds.lower.clone();
            for (k, &i) in order.iter().enumerate() {
                let held = edges[k + 1].min(s + budget) - edges[k].max(s);
                w[i] = (w[i] + held.max(0.0)).min(bounds.upper[i]);
            }
            w
        };
        // Where either end of the window meets an edge, from the start of the line. The window
        // reaches the lowest return portfolio, at or below the target, at the last edge less
        // the budget, so the search stops by then.
        let mut breaks: Vec<f64> = edges
            .iter()
            .flat_map(|&edge| [edge, edge - budget])
            .filter(|&s| s >= 0.0)
            .collect();
        breaks.sort_by(f64::total_cmp);
        // Each break's return is the next pair's high, so it's computed once.
        let mut high = mu.dot(&at(breaks[0]));
        for pair in breaks.windows(2) {
            let low = mu.dot(&at(pair[1]));
            if low <= target {
                #[allow(
                    clippy::manual_clamp,
                    reason = "f64::max drops the NaN of a segment that doesn't move the return, \
                              which clamp keeps"
                )]
                let t = ((high - target) / (high - low)).max(0.0).min(1.0);
                return Ok(at(pair[0] + t * (pair[1] - pair[0])));
            }
            high = low;
        }
        Ok(weights.0.clone())
    }

    /// The bounds of the portfolios with the highest expected return, or the lowest. Without
    /// groups, assets whose expected return is above the margin's (below it, for the lowest)
    /// are held at their upper bound, those on the other side at their lower bound, and only
    /// assets tied with the margin keep their bounds. With groups, the face the simplex method
    /// found.
    pub(super) fn face(
        &self,
        mu: &DVector<f64>,
        bounds: &active_set::Bounds,
        highest: bool,
    ) -> active_set::Bounds {
        let (weights, margins) = match &self.ends {
            Ends::Filled {
                weights, margins, ..
            } => (weights, margins),
            Ends::Faces(faces) => {
                return if highest {
                    faces.1.0.clone()
                } else {
                    faces.0.0.clone()
                };
            }
        };
        let (weights, margin) = if highest {
            (&weights.1, margins.1)
        } else {
            (&weights.0, margins.0)
        };
        let mut face = bounds.clone();
        for i in (0..mu.len()).filter(|&i| margin != Some(mu[i])) {
            face.lower[i] = weights[i];
            face.upper[i] = weights[i];
        }
        face
    }
}
