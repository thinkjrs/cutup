//! Convex quadratic programs: equality-constrained ones solved by the null-space method, and
//! ones with bounded variables solved by a primal active-set method on top of it.
//!
//! - [`kkt`]: the equality-constrained solve, by the null-space method.
//! - [`factor`]: the free variables' Cholesky factor and its updates.
//! - [`steps`]: segments, ratio tests and descent rays.
//! - [`slacks`]: rows as slack variables.
//! - [`turnover`]: a turnover cap, by its multiplier.

mod factor;
mod kkt;
mod slacks;
mod steps;
mod turnover;

use crate::CutupError;
use crate::problem::{Constraints, Multipliers, Objective, Problem};
use crate::solver::Steps;
use factor::{Factoring, solve_factored};
use kkt::{Solution, Units, checked, solve_noisy_kkt, step_noise};
use nalgebra::{DMatrix, DVector};
use slacks::{
    Slacked, meets_rows, scales_with_slacks, split_slacks, with_slack_steps, with_slacks,
};
use steps::{FAR, Segments, block, descent_ray, end_tolerances, ratio_test, within};

pub(crate) use crate::problem::Kinks;
pub(crate) use kkt::{flat, norm, solve_kkt};
use turnover::solve_turnover_capped;
pub(crate) use turnover::{meet, search_multiplier, sides};

/// Lower and upper bounds `l ≤ x ≤ u` on each variable, and on linear combinations of them,
/// [`Rows`]. Any bound may be infinite.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Bounds {
    pub(crate) lower: DVector<f64>,
    pub(crate) upper: DVector<f64>,
    pub(crate) rows: Rows,
}

/// Two-sided limits `lⱼ ≤ aⱼᵀx ≤ uⱼ` on linear combinations of the variables, one for each
/// column `aⱼ` of `a`, such as a cap and a floor on a group of weights' sum.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Rows {
    pub(crate) a: DMatrix<f64>,
    pub(crate) lower: DVector<f64>,
    pub(crate) upper: DVector<f64>,
}

impl Bounds {
    /// `lower ≤ x ≤ upper`, with no [`Rows`].
    pub(crate) fn new(lower: DVector<f64>, upper: DVector<f64>) -> Self {
        let n = lower.len();
        Bounds {
            lower,
            upper,
            rows: Rows {
                a: DMatrix::zeros(n, 0),
                lower: DVector::zeros(0),
                upper: DVector::zeros(0),
            },
        }
    }

    /// `x ≥ 0`, with no upper bound.
    #[cfg(test)]
    pub(crate) fn nonnegative(n: usize) -> Self {
        Bounds::new(DVector::zeros(n), DVector::from_element(n, f64::INFINITY))
    }
}

/// What the active set ends with.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Solved {
    /// The optimum.
    pub(crate) x: DVector<f64>,
    /// The multipliers it's optimal by, in the problem's units.
    pub(crate) multipliers: Multipliers,
}

/// Where a variable is: held at one of its segments' end points, or free inside a segment.
#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    At(usize),
    Free(usize),
}

/// Which end of its segment a variable reaches.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Side {
    Lower,
    Upper,
}

/// Solves `problem`, a convex quadratic program, starting from `start`, which must be feasible:
/// `minimize ½xᵀQx + cᵀx + Σᵢ κᵢ|xᵢ − aᵢ|` within its bounds, its equalities and its rows,
/// and its turnover cap if it has one, by [`solve_piecewise`], or with a cap,
/// [`solve_turnover_capped`]. The problem has no barrier, and no quadratic form means `Q = 0`.
/// A cap measures from the kinks' points, so it comes with kinks, and the caller checks that
/// some feasible `x` turns over at most it.
///
/// Each iteration counts in `steps`, over every solve a cap's search makes.
///
/// # Errors
///
/// As for [`solve_piecewise`], or with a cap, [`solve_turnover_capped`].
pub(crate) fn solve(
    problem: &Problem,
    start: DVector<f64>,
    steps: &mut Steps,
) -> Result<Solved, CutupError> {
    let Objective {
        quadratic,
        linear,
        kinks,
        barrier,
    } = &problem.objective;
    let Constraints {
        lower,
        upper,
        equalities,
        rows,
        turnover,
    } = &problem.constraints;
    debug_assert!(barrier.is_none(), "the active set has no barrier");
    debug_assert!(
        turnover.is_none() || kinks.is_some(),
        "a turnover cap measures from the kinks' points"
    );
    let n = problem.variables();
    let (zeros, none);
    let q = match quadratic {
        Some(q) => q,
        None => {
            zeros = DMatrix::zeros(n, n);
            &zeros
        }
    };
    let kinks = match kinks {
        Some(kinks) => kinks,
        None => {
            none = Kinks::none(n);
            &none
        }
    };
    // The solver minimizes `½xᵀQx − cᵀx`.
    let c = -linear;
    let bounds = Bounds {
        lower: lower.clone(),
        upper: upper.clone(),
        rows: Rows {
            a: rows.a.clone(),
            lower: rows.lower.clone(),
            upper: rows.upper.clone(),
        },
    };
    let terms = (q, &c, &equalities.e, &equalities.b);
    match *turnover {
        Some(cap) => solve_turnover_capped(terms, &bounds, (kinks, cap), start, steps),
        None => solve_piecewise(terms, &bounds, kinks, start, steps),
    }
}

/// The minimum of `problem`'s quadratic and linear terms subject to its equalities alone, and
/// the equalities' multipliers, by [`solve_kkt`]: its bounds, rows, kinks and cap are left out,
/// so the rows' multipliers and the cap's are 0. For a problem with none of them, such as a
/// long-short portfolio's, that's its optimum. It's solved for directly, in no steps.
///
/// # Errors
///
/// As for [`solve_kkt`], whose `Ok(None)` means the terms have no minimum on the equalities.
pub(crate) fn solve_equalities(problem: &Problem) -> Result<Option<Solved>, CutupError> {
    let n = problem.variables();
    let objective = &problem.objective;
    let zeros;
    let q = match &objective.quadratic {
        Some(q) => q,
        None => {
            zeros = DMatrix::zeros(n, n);
            &zeros
        }
    };
    let constraints = &problem.constraints;
    let equalities = &constraints.equalities;
    // The solve minimizes `½xᵀQx − cᵀx`, and its multipliers are those of `Qx − c + Eλ = 0`:
    // the conditions' are their negatives.
    let solution = solve_kkt(q, &-&objective.linear, &equalities.e, &equalities.b)?;
    Ok(solution.map(|(x, lambda)| Solved {
        x,
        multipliers: Multipliers {
            equalities: -lambda,
            rows: DVector::zeros(constraints.rows.a.ncols()),
            turnover: constraints.turnover.map(|_| 0.0),
        },
    }))
}

/// Solves `minimize ½ xᵀQx − cᵀx + Σᵢ κᵢ|xᵢ − aᵢ| subject to Eᵀx = b and l ≤ x ≤ u`, and the
/// bounds' [`Rows`], for a positive semidefinite `Q` and `κ ≥ 0`, starting from `start`, which
/// must be feasible. A bound may be infinite.
///
/// This is a primal active-set method (Nocedal and Wright, 2006, Algorithm 16.3). Each
/// variable's range is cut at its kink `aᵢ` into segments on which the objective is smooth,
/// with the kink's cost a linear term of `±κᵢ`. Variables in the active set are held at an end
/// of a segment, a bound or the kink, and each iteration solves the equality-constrained
/// problem in the others, each within its segment, with [`solve_kkt`]. If that solution stays
/// within the segments the method moves to it, and otherwise moves toward it until a variable
/// reaches an end, which joins the active set there. At an equality-constrained optimum, a
/// held variable leaves the active set if moving it into a segment next to it lowers the
/// objective: with `ν = Qx − c + Eλ` and that segment's slope `s`, if `ν + s < 0` going up or
/// `ν + s > 0` going down. At a lower bound that's `ν < 0`, at an upper bound `ν > 0`, and at
/// a kink `|ν| > κ`. When none does, `x` satisfies the KKT conditions and is optimal. When `Q`
/// is singular and the equality-constrained problem has no minimum, the method follows a
/// direction of zero curvature that lowers the objective instead.
///
/// A variable whose bounds are equal is fixed and never leaves the active set.
///
/// Rounding is measured for each variable, since in [`Units`] variables can differ in size by
/// as much as their variances do. A held variable is released against its own share of the
/// multipliers. A step that lands [`FAR`] smaller than the point it was solved from is solved
/// for again from where it lands. And a target counts as past an end of its segment by
/// [`end_tolerances`], which allow a variable the constraints determine their rounding too.
///
/// Each row `l ≤ aᵀx ≤ u` gets a slack variable `s = aᵀx` bounded by its limits, from
/// [`with_slacks`], so a row reaches a limit, is held there and is released as a variable is.
/// A slack that isn't held only measures its row, so each solve leaves it and its row out and
/// sets it from the step afterwards. That keeps the block of `Q` the solve factors free of the
/// slacks' zero curvature.
///
/// The returned `x` is clamped to the bounds, so rounding never leaves an entry outside them,
/// and a variable held at a bound or at its kink is exactly there. Its [`Multipliers`] are
/// those of the last solve, by which no held variable is released.
///
/// Each iteration counts in `steps`: a solve in the free variables with the step toward it, a
/// move along a direction of zero curvature, or a pass at a vertex, where no variable is free
/// to solve for.
///
/// # Errors
///
/// * [`CutupError::Unbounded`] if the objective decreases without limit.
/// * [`CutupError::SingularCovariance`] if the linear algebra fails, or the solution misses
///   `Eᵀx = b` in the original units, as [`solve_kkt`]'s can, or a row's limits, as
///   [`meets_rows`] measures them.
/// * [`CutupError::NotConverged`] if the iteration cap is reached, or a variable that would
///   lower the objective can't enter without the solver cycling. Only rounding trouble on
///   extreme inputs should cause either.
fn solve_piecewise(
    (q, c, e, b): (&DMatrix<f64>, &DVector<f64>, &DMatrix<f64>, &DVector<f64>),
    bounds: &Bounds,
    kinks: &Kinks,
    start: DVector<f64>,
    steps: &mut Steps,
) -> Result<Solved, CutupError> {
    let n = q.nrows();
    let rows = &bounds.rows;
    let Slacked { q, c, e, b } = with_slacks((q, c, e, b), &rows.a);
    // In the units of [`solve_kkt`], so that the tolerances below compare like with like. The
    // kinks move with x, and their slopes scale like c.
    let units = Units::scaled(&q, &c, &e, &b, scales_with_slacks(&q, &rows.a));
    let segments: Vec<Segments> = (0..n)
        .map(|i| {
            let scale = units.scales[i];
            Segments::new(
                bounds.lower[i] * scale,
                bounds.upper[i] * scale,
                kinks.at[i] * scale,
                kinks.slopes[i] / scale,
            )
        })
        .chain((0..rows.a.ncols()).map(|j| {
            let scale = units.scales[n + j];
            Segments::new(rows.lower[j] * scale, rows.upper[j] * scale, 0.0, 0.0)
        }))
        .collect();
    let start = DVector::from_iterator(
        q.nrows(),
        start
            .iter()
            .copied()
            .chain(rows.a.tr_mul(&start).iter().copied()),
    )
    .component_mul(&units.scales);
    let (u, multipliers) = solve_piecewise_in_units(
        (&units.k, &units.c, &units.e, &units.b),
        &segments,
        start,
        n,
        steps,
    )?;
    // A variable held at a bound or at its kink is exactly that point in units, the point
    // times its scale, and dividing by the scale again can round to either side of the point:
    // 0.1 · 3 / 3 is 0.10000000000000002, and 0.03 · √6 / √6 is 0.029999999999999995. So it
    // comes back as the point itself, on its bound or at the weight it was to stay at. The
    // others are clamped again here, as a nudge of rounding.
    let x = DVector::from_fn(n, |i, _| {
        let scale = units.scales[i];
        let held = [bounds.lower[i], bounds.upper[i], kinks.at[i]]
            .into_iter()
            .find(|point| point * scale == u[i]);
        within(
            held.unwrap_or(u[i] / scale),
            bounds.lower[i],
            bounds.upper[i],
        )
    });
    // Against the problem's own constraints, not the slacks' rows, which only measure each
    // row's sum: the slacks don't come back. A row whose variables all end at 0 leaves its slack
    // at rounding of 0, which, against no other term, is all residual. The rows' limits are
    // checked on x itself.
    let m = e.ncols() - rows.a.ncols();
    let x = checked(
        x,
        &e.view((0, 0), (n, m)).into_owned(),
        &b.rows(0, m).into_owned(),
        &units.column_scales[..m],
    )?;
    let x = meets_rows(x, rows, &units.scales)?;
    // The solves' multipliers are those of `Qx − c + Eλ = 0`, the equalities' and then each
    // slack's row's: the conditions' are their negatives.
    let multipliers = -units.original_multipliers(&multipliers);
    Ok(Solved {
        x,
        multipliers: Multipliers {
            equalities: multipliers.rows(0, m).into_owned(),
            rows: multipliers.rows(m, rows.a.ncols()).into_owned(),
            turnover: None,
        },
    })
}

/// [`solve_piecewise`] for a problem already in [`Units`], whose variables after the first
/// `originals` are [`with_slacks`]' slacks, one for each of the last columns of `E`. The
/// multipliers beside its optimum are its solves' own, those of `Qx − c + Eλ = 0` in these
/// units, one for each column of `E`.
fn solve_piecewise_in_units(
    (q, c, e, b): (&DMatrix<f64>, &DVector<f64>, &DMatrix<f64>, &DVector<f64>),
    segments: &[Segments],
    start: DVector<f64>,
    originals: usize,
    steps: &mut Steps,
) -> Result<Solution, CutupError> {
    let n = q.nrows();
    let first_slack_column = e.ncols() - (n - originals);
    let fixed: Vec<bool> = segments
        .iter()
        .map(|s| s.points[0] >= s.points[s.last()])
        .collect();
    let mut x = DVector::from_fn(n, |i, _| {
        let s = &segments[i];
        if fixed[i] {
            s.points[0]
        } else {
            start[i].clamp(s.points[0], s.points[s.last()])
        }
    });
    let mut state: Vec<State> = (0..n)
        .map(|i| {
            let s = &segments[i];
            if fixed[i] || x[i] <= s.points[0] {
                return State::At(0);
            }
            if x[i] >= s.points[s.last()] {
                return State::At(s.last());
            }
            match s.points.iter().position(|&p| p == x[i]) {
                Some(p) => State::At(p),
                None => State::Free(s.points.iter().rposition(|&p| p < x[i]).unwrap_or(0)),
            }
        })
        .collect();
    // Each variable's largest slope: a rate is measured against its own variable's terms.
    let slope_amax: Vec<f64> = segments
        .iter()
        .map(|s| s.slopes.iter().fold(0.0f64, |m, s| m.max(s.abs())))
        .collect();
    // The held variables that would lower the objective by moving into a segment next to
    // theirs, each with that rate and the segment, given the multipliers of a solve.
    let wrong_rates = |x: &DVector<f64>, state: &[State], multipliers: &DVector<f64>| {
        let gradient = q * x - c;
        let pushback = e * multipliers;
        // Each rate is a difference of its own variable's terms: its row of Q times the
        // largest variable, its linear term or its slopes, and its share of the multipliers.
        // Not of the largest in the problem: in these units a variable of near-zero variance
        // has a linear term, slopes and share that many times larger, next to which every
        // other variable's rate would pass for rounding.
        let largest = x.rows(0, originals).amax();
        (0..n)
            .filter(|&i| !fixed[i])
            .filter_map(|i| {
                let State::At(p) = state[i] else {
                    return None;
                };
                let s = &segments[i];
                let nu = gradient[i] + pushback[i];
                let terms = q.row(i).amax() * largest + c[i].abs().max(slope_amax[i]);
                let scale = terms.max(pushback[i].abs());
                // The objective's rate of decrease moving up into segment p, and down into
                // segment p − 1.
                let up = (p < s.last()).then(|| -(nu + s.slopes[p]));
                let down = (p > 0).then(|| nu + s.slopes[p - 1]);
                match (up, down) {
                    (Some(rate), _) if rate > 1e-9 * scale => Some((rate, i, p)),
                    (_, Some(rate)) if rate > 1e-9 * scale => Some((rate, i, p - 1)),
                    _ => None,
                }
            })
            .collect::<Vec<(f64, usize, usize)>>()
    };
    // Variables that were released and then blocked at once without x moving. Releasing them
    // again would loop, so they stay in the active set until x moves.
    let mut refused = vec![false; n];
    let mut released = None;
    // Where every variable was last freed at once, so that returning there without x moving
    // is caught.
    let mut freed_at: Option<DVector<f64>> = None;
    let mut factoring = Factoring::new();
    let constraints = (e.abs(), b.abs());

    for _ in 0..100 + 20 * n {
        steps.active_set += 1;
        let indices: Vec<usize> = (0..n)
            .filter(|&i| matches!(state[i], State::Free(_)))
            .collect();
        let (solved, slacks) = split_slacks(&indices, originals);
        // Every variable is held, as when starting from a vertex. Freeing all of them lets the
        // steps below block back the ones that belong where they are, one per step; at an
        // optimal vertex they block back onto it without x moving. Free slacks alone don't
        // count: they only measure their rows.
        if solved.is_empty() {
            // With every variable fixed, nothing holds x where it is but its bounds: there's
            // nothing for a multiplier to do.
            if fixed[..originals].iter().all(|&f| f) {
                return Ok((x, DVector::zeros(e.ncols())));
            }
            // Back at the same x, every variable blocked back at once. Steps never block the
            // last free variable in a constraint, which fixes it, so a variable in none
            // blocked last, at its optimum, which the release test decides. No constraint
            // has a free variable here but a slack, which only measures its row and pins the
            // row's multiplier at zero, so the multipliers are zero: any that leave nothing
            // wrong prove x optimal. A variable the test releases that blocks back at once is
            // refused, so the next return here can't release it again.
            if freed_at.as_ref() == Some(&x) {
                let multipliers = DVector::zeros(e.ncols());
                match release(&wrong_rates(&x, &state, &multipliers), &refused)? {
                    Some((i, segment)) => {
                        state[i] = State::Free(segment);
                        released = Some(i);
                    }
                    None => return Ok((x, multipliers)),
                }
                continue;
            }
            freed_at = Some(x.clone());
            for i in (0..n).filter(|&i| !fixed[i]) {
                if let State::At(p) = state[i] {
                    state[i] = State::Free(p.min(segments[i].last() - 1));
                }
            }
            continue;
        }
        // Each free variable's segment: its ends, and the slope of the kink's cost on it,
        // which joins the linear term.
        let free: Vec<(&Segments, usize)> = indices
            .iter()
            .map(|&i| match state[i] {
                State::Free(j) => (&segments[i], j),
                State::At(_) => unreachable!("only free variables are indexed"),
            })
            .collect();
        let lower: Vec<f64> = free.iter().map(|(s, j)| s.points[*j]).collect();
        let upper: Vec<f64> = free.iter().map(|(s, j)| s.points[j + 1]).collect();
        let slope = DVector::from_iterator(
            solved.len(),
            free.iter().map(|(s, j)| s.slopes[*j]).take(solved.len()),
        );
        let slack_columns: Vec<(usize, usize)> = slacks
            .iter()
            .map(|&i| (i, first_slack_column + i - originals))
            .collect();
        let kept = kept_columns(e, solved, &slack_columns, first_slack_column);
        let q_free = q.select_rows(solved).select_columns(solved);
        let c_free = c.select_rows(solved) - slope;
        let e_free = e.select_rows(solved).select_columns(&kept);
        let x_free = x.select_rows(&indices);
        let q_rows = q.select_rows(solved);
        // The variables without the slacks, whose sizes the tolerances below measure: a slack
        // sums up to all of them, and would loosen each tolerance up to that many times.
        let variables = x.rows(0, originals).into_owned();

        // Solve for the step from x rather than for the new point, so that when Q is singular
        // and the free problem has many minima, the target is the one closest to x. The
        // minimum-norm one could put a just-released variable outside its segment, blocking it
        // at once. The rows of Q over all of x include the pull of variables held at a
        // nonzero point.
        let gradient_free = &c_free - &q_rows * &x;
        let residuals = b - e.transpose() * &x;
        let residual = residuals.select_rows(&kept);
        let noise = step_noise(&q_rows, &variables, &c_free);
        // With Q positive definite on the free variables, from the factor kept across
        // iterations. Otherwise, or if that misses, from the eigendecomposition, which handles
        // a singular Q.
        let problem = (&q_free, &gradient_free, &e_free, &residual);
        let factored = factoring
            .update(q, solved)
            .and_then(|cholesky| solve_factored(cholesky, problem, noise));
        let solution = match factored {
            Some(solution) => Some(solution),
            None => {
                factoring.reset();
                solve_noisy_kkt(&q_free, &gradient_free, &e_free, &residual, noise)?
            }
        };
        let slack_steps = |step: DVector<f64>, residuals: Option<&DVector<f64>>| {
            with_slack_steps(step, (solved, &slack_columns), e, residuals)
        };
        let solution = solution.map(|(delta, multipliers)| {
            let mut all = DVector::zeros(e.ncols());
            for (k, &j) in kept.iter().enumerate() {
                all[j] = multipliers[k];
            }
            (slack_steps(delta, Some(&residuals)), all)
        });
        let Some((delta, multipliers)) = solution else {
            // Without a linear term on the free variables the free problem is bounded below:
            // the held variables only add Q_fh·x_h, which for a positive semidefinite Q lies in
            // the range of Q_ff. So it has a minimum, and the solve failed numerically.
            if c_free.iter().all(|&v| v == 0.0) {
                return Err(CutupError::SingularCovariance);
            }
            // No minimum on the free variables: move along a direction of zero curvature
            // until a variable reaches an end of its segment. The gradient includes the pull of
            // the held variables; its free variables' own part, Q_ff·x_f, is orthogonal to any
            // direction of zero curvature, so descent_ray leaves it out anyway.
            let direction = slack_steps(descent_ray(&q_free, &gradient_free, &e_free)?, None);
            let (step, blocking, side) =
                ratio_test(&x_free, &direction, &lower, &upper).ok_or(CutupError::Unbounded)?;
            for k in 0..indices.len() {
                x[indices[k]] = (x_free[k] + step * direction[k]).clamp(lower[k], upper[k]);
            }
            block(
                &mut x,
                &mut state,
                &mut refused,
                (indices[blocking], side),
                segments,
                step,
                released,
            );
            released = None;
            continue;
        };

        let target = &x_free + delta;

        // Step toward the target, stopping where the first variable reaches an end of its
        // segment. Entries within rounding of an end don't block, and are clamped to it
        // instead. Rounding is measured against all of x, since variables held at a nonzero
        // point feed the step: a lone free variable at its bound would otherwise block on a
        // step of 1e-17. And against the constraints, where they alone determine the free
        // variables and their rounding is more.
        let size = target.rows(0, solved.len()).amax().max(variables.amax());
        let tolerance = 1e-12 * size;
        let determining: &[usize] = if solved.len() <= kept.len() {
            &kept
        } else {
            &[]
        };
        let ends = end_tolerances(
            (&constraints.0, &constraints.1),
            &x,
            (&indices, &target),
            determining,
            tolerance,
        );
        let blocking = (0..indices.len())
            .filter_map(|k| {
                if target[k] < lower[k] - ends[k] {
                    Some((
                        (x_free[k] - lower[k]) / (x_free[k] - target[k]),
                        k,
                        Side::Lower,
                    ))
                } else if target[k] > upper[k] + ends[k] {
                    Some((
                        (upper[k] - x_free[k]) / (target[k] - x_free[k]),
                        k,
                        Side::Upper,
                    ))
                } else {
                    None
                }
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((step, k, side)) = blocking {
            for j in 0..indices.len() {
                x[indices[j]] =
                    (x_free[j] + step * (target[j] - x_free[j])).clamp(lower[j], upper[j]);
            }
            block(
                &mut x,
                &mut state,
                &mut refused,
                (indices[k], side),
                segments,
                step,
                released,
            );
            released = None;
            continue;
        }
        let mut moved = false;
        for (k, &i) in indices.iter().enumerate() {
            let next = target[k].clamp(lower[k], upper[k]);
            moved |= (next - x[i]).abs() > tolerance;
            x[i] = next;
        }
        if moved {
            refused.fill(false);
        }
        // The target is known to the rounding of the point it was solved from, which is what
        // the tolerance allows for. Landing somewhere far smaller, that rounding is no longer
        // small: next to the variables there, a target the tolerance took for one at its bound
        // can be one well past it, and the others were solved for as if it could go there. So
        // solve again from where the step landed, where the rounding is that point's own,
        // before releasing anything or calling it the optimum.
        if x.rows(0, originals).amax() * FAR < size {
            released = None;
            continue;
        }

        // Release the held variable that lowers the objective fastest by moving into a
        // segment next to it, if any.
        match release(&wrong_rates(&x, &state, &multipliers), &refused)? {
            Some((i, segment)) => {
                state[i] = State::Free(segment);
                released = Some(i);
            }
            None => return Ok((x, multipliers)),
        }
    }
    Err(CutupError::NotConverged)
}

/// The variable to release, and the segment to release it into, from the `wrong` rates of
/// the held variables: the fastest of those not `refused`, or `None` at the optimum, where
/// none is wrong. A refused variable that's wrong means `x` isn't optimal, but the solver
/// can't make progress on it: [`CutupError::NotConverged`].
fn release(
    wrong: &[(f64, usize, usize)],
    refused: &[bool],
) -> Result<Option<(usize, usize)>, CutupError> {
    let entering = wrong
        .iter()
        .filter(|&&(_, i, _)| !refused[i])
        .max_by(|a, b| a.0.total_cmp(&b.0));
    match entering {
        Some(&(_, i, segment)) => Ok(Some((i, segment))),
        None if wrong.is_empty() => Ok(None),
        None => Err(CutupError::NotConverged),
    }
}

/// The columns of `E` that a solve on the variables `solved` keeps: every one before
/// `first_slack`, `E`'s own, and each slack's row but those of the free `slacks`, given as
/// `(slack, column)`, and those with no entry on `solved`.
///
/// A free slack only measures its row, so it moves to keep its row once the step is known,
/// and the row's multiplier is 0. Without them, `Q`'s block on `solved` has no zero rows and
/// can be factored. A held slack's row on held variables alone has no entry on `solved`, so its
/// multiplier is 0 too, as for any dependent constraint, and keeping it would leave a zero
/// column in `E` that no factored solve takes.
fn kept_columns(
    e: &DMatrix<f64>,
    solved: &[usize],
    slacks: &[(usize, usize)],
    first_slack: usize,
) -> Vec<usize> {
    (0..e.ncols())
        .filter(|&j| {
            j < first_slack
                || (!slacks.iter().any(|&(_, column)| column == j)
                    && solved.iter().any(|&i| e[(i, j)] != 0.0))
        })
        .collect()
}

/// How far a sum of `terms` terms, none larger than `size`, can round: a few ulps of `size`
/// for each.
pub(crate) fn sum_rounding(terms: usize, size: f64) -> f64 {
    4.0 * terms as f64 * f64::EPSILON * size
}

#[cfg(test)]
mod tests {
    use super::factor::PIVOT_FLOOR;
    use super::kkt::{NullSpace, kkt_residual, reduced_hessian, within_rounding};
    use super::slacks::slack_scale;
    use super::turnover::{Found, between, kink_multiplier, settled, sides, stalled, within_reach};
    use super::*;
    use crate::problem::{Equalities, Origin};
    use crate::test_support::SplitMix64;
    use nalgebra::{Cholesky, dmatrix, dvector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    /// The problem form of `minimize ½xᵀQx − cᵀx subject to Eᵀx = b` and `bounds`, its
    /// equalities labeled as the formulation's.
    fn stated(
        (q, c, e, b): (&DMatrix<f64>, &DVector<f64>, &DMatrix<f64>, &DVector<f64>),
        bounds: &Bounds,
    ) -> Problem {
        let mut constraints = crate::constraints::bounds::constraints(bounds);
        constraints.equalities = Equalities {
            e: e.clone(),
            b: b.clone(),
            origins: vec![Origin::Formulation; e.ncols()],
        };
        Problem::new(Objective::quadratic(q.clone(), -c), constraints)
    }

    /// [`solve`] on the problem [`stated`]: what it ends with, and the iterations it took.
    fn counted(
        terms: (&DMatrix<f64>, &DVector<f64>, &DMatrix<f64>, &DVector<f64>),
        bounds: &Bounds,
        start: DVector<f64>,
    ) -> Result<(Solved, Steps), CutupError> {
        let mut steps = Steps::default();
        let solved = solve(&stated(terms, bounds), start, &mut steps)?;
        Ok((solved, steps))
    }

    /// The optimum [`counted`] ends with.
    fn solve_bounded(
        q: &DMatrix<f64>,
        c: &DVector<f64>,
        e: &DMatrix<f64>,
        b: &DVector<f64>,
        bounds: &Bounds,
        start: DVector<f64>,
    ) -> Result<DVector<f64>, CutupError> {
        Ok(counted((q, c, e, b), bounds, start)?.0.x)
    }

    /// [`solve_piecewise`]'s optimum, with a count of its own.
    fn piecewise(
        q: &DMatrix<f64>,
        c: &DVector<f64>,
        e: &DMatrix<f64>,
        b: &DVector<f64>,
        bounds: &Bounds,
        kinks: &Kinks,
        start: DVector<f64>,
    ) -> Result<DVector<f64>, CutupError> {
        Ok(solve_piecewise((q, c, e, b), bounds, kinks, start, &mut Steps::default())?.x)
    }

    /// What a search hands back where it ended at its limit, or at `λ = 0`: the solution and
    /// its multiplier, with no solution past the limit beside them.
    fn ended(solved: Solved, multiplier: f64) -> Result<Found, CutupError> {
        Ok(Found {
            solved,
            multiplier,
            past: None,
        })
    }

    /// A solution at `x` alone, with no constraints to have multipliers.
    fn at(x: f64) -> Solved {
        Solved {
            x: dvector![x],
            multipliers: Multipliers {
                equalities: DVector::zeros(0),
                rows: DVector::zeros(0),
                turnover: None,
            },
        }
    }

    fn budget(n: usize) -> (DMatrix<f64>, DVector<f64>) {
        (DMatrix::from_element(n, 1, 1.0), dvector![1.0])
    }

    fn solve_nonnegative(
        q: &DMatrix<f64>,
        c: &DVector<f64>,
        e: &DMatrix<f64>,
        b: &DVector<f64>,
        start: DVector<f64>,
    ) -> Result<DVector<f64>, CutupError> {
        solve_bounded(q, c, e, b, &Bounds::nonnegative(q.nrows()), start)
    }

    fn capped(upper: DVector<f64>) -> Bounds {
        Bounds::new(DVector::zeros(upper.len()), upper)
    }

    fn assert_close(a: &DVector<f64>, b: &DVector<f64>, tol: f64) {
        assert!((a - b).amax() < tol, "{a:?} vs {b:?}");
    }

    #[test]
    fn interior_optimum_matches_kkt_solve() {
        let q = dmatrix![2.0, 0.5, 0.0; 0.5, 1.0, 0.2; 0.0, 0.2, 3.0];
        let c = dvector![0.1, 0.2, 0.0];
        let (e, b) = budget(3);
        let (expected, _) = solve_kkt(&q, &c, &e, &b).unwrap().unwrap();
        assert!(expected.iter().all(|&x| x > 0.0));
        let x = solve_nonnegative(&q, &c, &e, &b, dvector![1.0, 0.0, 0.0]).unwrap();
        assert_close(&x, &expected, 1e-14);
    }

    #[test]
    fn multipliers_satisfy_stationarity() {
        let k = dmatrix![2.0, 0.5; 0.5, 1.0];
        let c = dvector![0.3, -0.1];
        let e = dmatrix![1.0, 2.0; 1.0, -1.0];
        let b = dvector![1.0, 0.5];
        let (x, lambda) = solve_kkt(&k, &c, &e, &b).unwrap().unwrap();
        assert_close(&(&k * &x + &e * &lambda), &c, 1e-14);
        assert_close(&(e.transpose() * &x), &b, 1e-14);
    }

    #[test]
    fn the_equalities_alone_minimize_the_problem_forms_objective() {
        // Minimize x₀² + ½x₁² + x₀ − x₁ subject to x₀ + x₁ = 1: stationarity gives
        // 2x₀ + 1 = x₁ − 1, so x = (−1/3, 4/3), where both slopes are 1/3, the budget's
        // multiplier. With the linear term's sign the other way the minimum would be (1, 0).
        // The bounds, a row, a kink and a cap, all of which x breaks, are left out, the row
        // and the cap with multipliers of 0.
        let mut objective = Objective::quadratic(dmatrix![2.0, 0.0; 0.0, 1.0], dvector![1.0, -1.0]);
        objective.kinks = Some(Kinks {
            at: dvector![0.5, 0.5],
            slopes: dvector![1.0, 1.0],
        });
        let mut constraints = Constraints::bounds(dvector![0.0, 0.0], dvector![1.0, 1.0]);
        constraints.equalities = crate::problem::Equalities::budget(2);
        constraints.rows = crate::problem::Rows {
            a: dmatrix![1.0; 2.0],
            lower: dvector![f64::NEG_INFINITY],
            upper: dvector![1.0],
            origins: vec![Origin::Formulation],
        };
        constraints.turnover = Some(0.1);
        let problem = Problem::new(objective, constraints);
        let Solved { x, multipliers } = solve_equalities(&problem).unwrap().unwrap();
        assert_close(&x, &dvector![-1.0 / 3.0, 4.0 / 3.0], 1e-15);
        assert_close(&multipliers.equalities, &dvector![1.0 / 3.0], 1e-15);
        assert_eq!(multipliers.rows, dvector![0.0]);
        assert_eq!(multipliers.turnover, Some(0.0));
        // Without a cap there's no multiplier for one.
        let mut constraints = Constraints::none(2);
        constraints.equalities = crate::problem::Equalities::budget(2);
        let objective = Objective::quadratic(dmatrix![2.0, 0.0; 0.0, 1.0], dvector![1.0, -1.0]);
        let alone = solve_equalities(&Problem::new(objective, constraints))
            .unwrap()
            .unwrap();
        assert_eq!(alone.x, x);
        assert_eq!(alone.multipliers.equalities, multipliers.equalities);
        assert_eq!(alone.multipliers.rows.len(), 0);
        assert_eq!(alone.multipliers.turnover, None);
    }

    #[test]
    fn inconsistent_constraints_are_caught_at_any_scale() {
        // x = 1 and x = b₁ can't both hold. At b₁ ≈ 1e299 the residuals' squares overflow,
        // which made the check pass and returned x as if it were optimal.
        let k = dmatrix![1.0];
        let c = dvector![0.0];
        let e = dmatrix![1.0, 1.0];
        for b1 in [2.0, 1e20, 1e299] {
            assert_eq!(
                solve_kkt(&k, &c, &e, &dvector![1.0, b1]).unwrap(),
                None,
                "{b1}"
            );
        }
    }

    #[test]
    fn the_noise_scales_with_k() {
        // K = 4 is scaled to 1, so the noise of 2 counts as 0.5 against the terms' 5.24: x = 1
        // and x = 1 + 6.5e-8 then disagree by more than 1e-8 of them, but not of 7.24 or more.
        let (k, c, e) = (dmatrix![4.0], dvector![0.0], dmatrix![1.0, 1.0]);
        let b = dvector![1.0, 1.0 + 6.5e-8];
        assert_eq!(solve_noisy_kkt(&k, &c, &e, &b, 2.0), Ok(None));
        assert!(solve_noisy_kkt(&k, &c, &e, &b, 8.0).unwrap().is_some());
    }

    #[test]
    fn the_step_noise_is_the_size_of_its_terms() {
        // 3 · 2 + 4.
        let noise = step_noise(
            &dmatrix![1.0, -3.0],
            &dvector![2.0, -1.0],
            &dvector![0.5, -4.0],
        );
        assert_eq!(noise, 10.0);
    }

    #[test]
    fn null_space_is_accurate_in_its_tiny_entries() {
        // For E = (s, 1), Z ∝ (1, −s). Householder got −s to rounding of 1, so at s = 1e-12
        // it was 2e-5 off relative to s, which converting back to x multiplies by 1/s.
        for s in [1e-4, 1e-12, 1e-50, 1e-200] {
            let z = NullSpace::new(&DMatrix::from_column_slice(2, 1, &[s, 1.0])).null;
            let ratio = -z[(1, 0)] / z[(0, 0)];
            assert!((ratio - s).abs() <= 1e-14 * s, "s = {s:e}: {ratio:e}");
        }
    }

    #[test]
    fn norm_does_not_overflow() {
        assert_eq!(norm(&dvector![3e300, 4e300]), 5e300);
        assert_eq!(norm(&dvector![3.0, 4.0]), 5.0);
        assert_eq!(norm(&DVector::<f64>::zeros(2)), 0.0);
        assert_eq!(norm(&dvector![f64::INFINITY, 1.0]), f64::INFINITY);
        assert!(norm(&dvector![f64::NAN, f64::INFINITY]).is_nan());
    }

    #[test]
    fn the_kkt_residual_is_measured_against_its_terms() {
        // Kx + Eλ − c = 8 + 5 − 1 and Eᵀx − b = 4 − 3; the terms are 2·4, 1·(4 + 5), 1, 3 and
        // the noise.
        let problem = (
            &dmatrix![2.0],
            &dvector![1.0],
            &dmatrix![1.0],
            &dvector![3.0],
        );
        let residual = kkt_residual(problem, &dvector![4.0], &dvector![5.0], 0.5);
        assert_eq!(residual, (13.0, 21.5));
    }

    #[test]
    fn a_residual_within_rounding_is_at_most_1e_8_of_its_terms() {
        let at = 1e-8 * 2.0;
        assert_eq!(within_rounding((at, 2.0)), Some(true));
        assert_eq!(
            within_rounding((f64::from_bits(at.to_bits() + 1), 2.0)),
            Some(false)
        );
        assert_eq!(within_rounding((f64::INFINITY, 2.0)), None);
        assert_eq!(within_rounding((f64::NAN, 2.0)), None);
        assert_eq!(within_rounding((0.0, f64::INFINITY)), None);
    }

    #[test]
    fn a_rows_limits_hold_to_rounding_of_its_terms_and_the_limit() {
        // A sum of 1 against limits of 1: its terms, 1, and the limit, 1, allow 2e-8 past it.
        let rows = |lower: f64, upper: f64| Rows {
            a: DMatrix::from_element(2, 1, 1.0),
            lower: dvector![lower],
            upper: dvector![upper],
        };
        let at = |sum: f64| dvector![sum / 2.0, sum / 2.0];
        let alike = dvector![1.0, 1.0];
        let free = (f64::NEG_INFINITY, f64::INFINITY);
        for (lower, upper, past) in [(free.0, 1.0, 1.0), (1.0, free.1, -1.0)] {
            assert!(meets_rows(at(1.0 + past * 1.5e-8), &rows(lower, upper), &alike).is_ok());
            assert_eq!(
                meets_rows(at(1.0 + past * 2.5e-8), &rows(lower, upper), &alike),
                Err(CutupError::SingularCovariance)
            );
        }
        // Exactly that far past, which holds: a sum of 1 against a cap 1e-8 of 1 and of the
        // cap below it, and of 0.75 against a floor as far above.
        let (cap, floor) = (0.999_999_980_000_000_2, 0.750_000_015_000_000_1);
        assert!(meets_rows(at(1.0), &rows(free.0, cap), &alike).is_ok());
        assert!(meets_rows(at(0.75), &rows(floor, free.1), &alike).is_ok());
    }

    #[test]
    fn negative_weight_is_clamped() {
        // Unconstrained, minimizing ½‖x‖² − 3x₀ over x₀ + x₁ = 1 gives (2, −1).
        let q = DMatrix::identity(2, 2);
        let c = dvector![3.0, 0.0];
        let (e, b) = budget(2);
        let x = solve_nonnegative(&q, &c, &e, &b, dvector![0.5, 0.5]).unwrap();
        assert_close(&x, &dvector![1.0, 0.0], 1e-15);
        assert_eq!(x[1], 0.0);
    }

    #[test]
    fn active_variables_are_released() {
        // From a vertex, both other variables must leave the active set to reach 1/3 each.
        let q = DMatrix::identity(3, 3);
        let (e, b) = budget(3);
        let x = solve_nonnegative(&q, &DVector::zeros(3), &e, &b, dvector![1.0, 0.0, 0.0]).unwrap();
        assert_close(&x, &DVector::from_element(3, 1.0 / 3.0), 1e-15);
    }

    #[test]
    fn linear_objective_follows_zero_curvature() {
        // With Q = 0 the free problem has no minimum, so the solver moves along rays until it
        // reaches the vertex with the largest cᵢ.
        let q = DMatrix::zeros(4, 4);
        let c = dvector![0.1, 0.4, -0.2, 0.3];
        let (e, b) = budget(4);
        let x = solve_nonnegative(&q, &c, &e, &b, DVector::from_element(4, 0.25)).unwrap();
        assert_close(&x, &dvector![0.0, 1.0, 0.0, 0.0], 1e-15);
    }

    #[test]
    fn a_ray_moves_every_free_variable_along_it() {
        // With Q = 0 and x₀ + 2x₁ + x₂ = 1, the ray is c = (1, 2, 0) less its part along the
        // constraint, (1, 2, −5) / 6, and x₂ reaches 0 after a step of 0.6. On the other two
        // c is the constraint's own (1, 2), so every point left is optimal, and they stay
        // where the ray put them: 0.6 of it from the start. The next solve only restores the
        // constraint, so a step that put them anywhere else would end at another optimum.
        let q = DMatrix::zeros(3, 3);
        let c = dvector![1.0, 2.0, 0.0];
        let e = dmatrix![1.0; 2.0; 1.0];
        let start = dvector![0.2, 0.15, 0.5];
        let x = solve_nonnegative(&q, &c, &e, &dvector![1.0], start).unwrap();
        assert_close(&x, &dvector![0.3, 0.35, 0.0], 1e-14);
    }

    #[test]
    fn the_descent_ray_is_the_projection_of_c_onto_the_flat_feasible_directions() {
        // With no curvature, the budget leaves every direction that sums to 0: c less its mean.
        let (e, _) = budget(3);
        let ray = descent_ray(&DMatrix::zeros(3, 3), &dvector![3.0, 0.0, 0.0], &e).unwrap();
        assert_close(&ray, &dvector![2.0, -1.0, -1.0], 1e-14);
        // Curvature in x₀ leaves (0, 1, −1) alone, and c = (3, 2, 0) has 2 / √2 along it.
        let q = dmatrix![1.0, 0.0, 0.0; 0.0, 0.0, 0.0; 0.0, 0.0, 0.0];
        let ray = descent_ray(&q, &dvector![3.0, 2.0, 0.0], &e).unwrap();
        assert_close(&ray, &dvector![0.0, 1.0, -1.0], 1e-14);
    }

    #[test]
    fn a_descent_ray_that_is_rounding_next_to_c_is_singular() {
        // c is (1, −1) along the one feasible direction, next to 1e14 across it: 1e-14 of c,
        // where 1e-12 of it counts as rounding.
        let (e, _) = budget(2);
        let c = dvector![1e14 + 1.0, 1e14 - 1.0];
        assert_eq!(
            descent_ray(&DMatrix::zeros(2, 2), &c, &e),
            Err(CutupError::SingularCovariance)
        );
        // A c that is all along that direction is its own ray, however small.
        let c = dvector![1e-14, -1e-14];
        let ray = descent_ray(&DMatrix::zeros(2, 2), &c, &e).unwrap();
        assert_close(&ray, &c, 1e-26);
    }

    #[test]
    fn ratio_test_ignores_rounding_noise() {
        let x = dvector![1.0, 1.0, 1.0];
        let (lower, upper) = ([0.0; 3], [f64::INFINITY; 3]);
        assert_eq!(
            ratio_test(&x, &dvector![1.0, -1e-20, 0.5], &lower, &upper),
            None
        );
        assert_eq!(
            ratio_test(&x, &dvector![1.0, -1e-20, -0.5], &lower, &upper),
            Some((2.0, 2, Side::Lower))
        );
    }

    #[test]
    fn ratio_test_stops_at_upper_bounds() {
        let x = dvector![1.0, 1.0];
        assert_eq!(
            ratio_test(&x, &dvector![1.0, 1.0], &[0.0, 0.0], &[4.0, 1.5]),
            Some((0.5, 1, Side::Upper))
        );
    }

    #[test]
    fn ratio_test_ignores_infinite_floors() {
        let x = dvector![1.0, 1.0];
        let lower = [f64::NEG_INFINITY, 0.0];
        assert_eq!(
            ratio_test(&x, &dvector![-1.0, 0.0], &lower, &[2.0, 2.0]),
            None
        );
    }

    #[test]
    fn ratio_test_divides_the_distance_to_an_end_by_the_speed_toward_it() {
        // From 1, a floor of 0.25 is 0.75 away and a cap of 2 is 1 away.
        let x = dvector![1.0, 1.0];
        let (lower, upper) = ([0.25, 0.0], [4.0, 2.0]);
        assert_eq!(
            ratio_test(&x, &dvector![-3.0, 2.0], &lower, &upper),
            Some((0.25, 0, Side::Lower))
        );
        assert_eq!(
            ratio_test(&x, &dvector![-1.0, 4.0], &lower, &upper),
            Some((0.25, 1, Side::Upper))
        );
    }

    #[test]
    fn ratio_test_takes_1e_12_of_the_largest_component_for_rounding() {
        // The first component has no end to reach. The second has one on either side, 1 away.
        let x = dvector![1.0, 1.0];
        let (lower, upper) = ([f64::NEG_INFINITY, 0.0], [f64::INFINITY, 2.0]);
        let step =
            |first: f64, second: f64| ratio_test(&x, &dvector![first, second], &lower, &upper);
        // Exactly 1e-12 of the first is rounding, and twice that isn't.
        assert_eq!(step(1.0, -1e-12), None);
        assert_eq!(step(1.0, 1e-12), None);
        assert_eq!(step(1.0, -2e-12), Some((1.0 / 2e-12, 1, Side::Lower)));
        assert_eq!(step(1.0, 2e-12), Some((1.0 / 2e-12, 1, Side::Upper)));
        // It grows and shrinks with the largest component.
        assert_eq!(step(1e6, -1e-9), None);
        assert_eq!(step(1e-6, -1e-15), Some((1.0 / 1e-15, 1, Side::Lower)));
    }

    #[test]
    fn cap_binds_and_the_rest_moves_to_other_variables() {
        // Unconstrained in x ≥ 0 the optimum is (1, 0); capping x₀ at 0.8 leaves 0.2 for x₁.
        let q = DMatrix::identity(2, 2);
        let c = dvector![3.0, 0.0];
        let (e, b) = budget(2);
        let x = solve_bounded(
            &q,
            &c,
            &e,
            &b,
            &capped(dvector![0.8, 1.0]),
            dvector![0.5, 0.5],
        )
        .unwrap();
        assert_close(&x, &dvector![0.8, 0.2], 1e-15);
        assert_eq!(x[0], 0.8);
    }

    #[test]
    fn variables_are_released_from_upper_bounds() {
        // From the vertex at both caps, x₂ must leave its cap to reach equal weights.
        let q = DMatrix::identity(3, 3);
        let (e, b) = budget(3);
        let bounds = capped(dvector![0.5, 0.5, 0.5]);
        let start = dvector![0.0, 0.5, 0.5];
        let x = solve_bounded(&q, &DVector::zeros(3), &e, &b, &bounds, start).unwrap();
        assert_close(&x, &DVector::from_element(3, 1.0 / 3.0), 1e-15);
    }

    #[test]
    fn floors_and_fixed_variables_hold() {
        // Minimizing ½‖x‖² − 3x₀ wants x₀ large; x₁'s floor of 0.3 and x₂ fixed at 0.1 leave
        // x₀ at most 0.6.
        let q = DMatrix::identity(3, 3);
        let c = dvector![3.0, 0.0, 0.0];
        let (e, b) = budget(3);
        let bounds = Bounds::new(dvector![0.0, 0.3, 0.1], dvector![1.0, 1.0, 0.1]);
        let x = solve_bounded(&q, &c, &e, &b, &bounds, dvector![0.3, 0.6, 0.1]).unwrap();
        assert_close(&x, &dvector![0.6, 0.3, 0.1], 1e-15);
    }

    #[test]
    fn linear_objective_fills_caps_in_order() {
        // With Q = 0 the optimum puts as much as the caps allow on the largest cᵢ first.
        let q = DMatrix::zeros(4, 4);
        let c = dvector![0.1, 0.4, -0.2, 0.3];
        let (e, b) = budget(4);
        let bounds = capped(DVector::from_element(4, 0.4));
        let x = solve_bounded(&q, &c, &e, &b, &bounds, DVector::from_element(4, 0.25)).unwrap();
        assert_close(&x, &dvector![0.2, 0.4, 0.0, 0.4], 1e-15);
    }

    #[test]
    fn a_single_feasible_point_is_returned() {
        let q = DMatrix::identity(2, 2);
        let (e, b) = budget(2);
        let bounds = capped(dvector![0.25, 0.75]);
        let x = solve_bounded(
            &q,
            &DVector::zeros(2),
            &e,
            &b,
            &bounds,
            dvector![0.25, 0.75],
        )
        .unwrap();
        assert_eq!(x, dvector![0.25, 0.75]);
        // With both variables fixed there, nothing holds them but their bounds: the budget's
        // multiplier is 0, found in the one iteration that finds nothing free to move.
        let fixed = Bounds::new(dvector![0.25, 0.75], dvector![0.25, 0.75]);
        let (solved, steps) = counted(
            (&q, &DVector::zeros(2), &e, &b),
            &fixed,
            dvector![0.25, 0.75],
        )
        .unwrap();
        assert_eq!(solved.x, dvector![0.25, 0.75]);
        assert_eq!(solved.multipliers.equalities, dvector![0.0]);
        assert_eq!(steps.active_set, 1);
    }

    #[test]
    fn a_vertex_every_variable_blocks_back_onto_has_multipliers_of_zero() {
        // ½‖x‖² + x₀ + x₁ over x ≥ 0 is least at the origin, where the solve starts with both
        // variables and the row x₀ + x₁ ≥ 0 held. Freeing them all, each variable blocks back
        // at once, and the fourth iteration finds nothing to release: the row's multiplier is
        // 0, and each slope, 1, is its own floor's to hold.
        let bounds = with_rows(
            Bounds::nonnegative(2),
            dmatrix![1.0; 1.0],
            dvector![0.0],
            dvector![f64::INFINITY],
        );
        let (q, c) = (DMatrix::identity(2, 2), dvector![-1.0, -1.0]);
        let (e, b) = (DMatrix::zeros(2, 0), DVector::zeros(0));
        let (solved, steps) = counted((&q, &c, &e, &b), &bounds, DVector::zeros(2)).unwrap();
        assert_eq!(solved.x, dvector![0.0, 0.0]);
        assert_eq!(solved.multipliers.rows, dvector![0.0]);
        assert_eq!(solved.multipliers.equalities.len(), 0);
        assert_eq!(steps.active_set, 4);
    }

    #[test]
    fn unbounded_objective_is_reported() {
        // x₀ = x₁ is the only constraint, so −(x₀ + x₁) falls without limit.
        let q = DMatrix::zeros(2, 2);
        let c = dvector![1.0, 1.0];
        let e = dmatrix![1.0; -1.0];
        let x = solve_nonnegative(&q, &c, &e, &dvector![0.0], dvector![1.0, 1.0]);
        assert_eq!(x, Err(CutupError::Unbounded));
    }

    #[test]
    fn singular_objective_with_no_descent_stays_feasible() {
        // Every portfolio has the same value under Q = 11ᵀ, so any feasible point is optimal.
        let q = DMatrix::from_element(3, 3, 1.0);
        let (e, b) = budget(3);
        let x = solve_nonnegative(&q, &DVector::zeros(3), &e, &b, dvector![0.2, 0.3, 0.5]).unwrap();
        assert!(x.iter().all(|&v| v >= 0.0), "{x:?}");
        assert!((x.sum() - 1.0).abs() < 1e-14);
    }

    /// Two variables summing to 1 with a diagonal `Q` and both kinks at `x₀ = a`: the
    /// objective in `t = x₀` is a parabola plus `(κ₀ + κ₁)|t − a|`, minimized in closed form.
    fn two_kinked(q: [f64; 2], c: [f64; 2], a: f64, kappa: [f64; 2]) -> f64 {
        let curvature = q[0] + q[1];
        let smooth = (c[0] - c[1] + q[1]) / curvature;
        let total = kappa[0] + kappa[1];
        if smooth > a + total / curvature {
            smooth - total / curvature
        } else if smooth < a - total / curvature {
            smooth + total / curvature
        } else {
            a
        }
    }

    #[test]
    fn kinks_match_the_closed_form() {
        let (e, b) = budget(2);
        let q = dmatrix![2.0, 0.0; 0.0, 1.0];
        for (c, a, kappa) in [
            ([0.9, 0.1], 0.3, [0.1, 0.05]),
            ([0.9, 0.1], 0.3, [0.5, 0.5]),
            ([-0.4, 0.3], 0.6, [0.02, 0.0]),
            ([0.2, 0.2], 0.5, [0.0, 0.0]),
        ] {
            let kinks = Kinks {
                at: dvector![a, 1.0 - a],
                slopes: DVector::from_row_slice(&kappa),
            };
            let expected = two_kinked([2.0, 1.0], c, a, kappa);
            for start in [dvector![0.5, 0.5], dvector![0.9, 0.1], dvector![a, 1.0 - a]] {
                let x = piecewise(
                    &q,
                    &DVector::from_row_slice(&c),
                    &e,
                    &b,
                    &Bounds::nonnegative(2),
                    &kinks,
                    start,
                )
                .unwrap();
                assert_close(&x, &dvector![expected, 1.0 - expected], 1e-14);
            }
        }
    }

    #[test]
    fn zero_slopes_change_nothing() {
        let q = dmatrix![2.0, 0.5, 0.0; 0.5, 1.0, 0.2; 0.0, 0.2, 3.0];
        let c = dvector![0.4, 0.2, -0.5];
        let (e, b) = budget(3);
        let bounds = Bounds::nonnegative(3);
        let start = DVector::from_element(3, 1.0 / 3.0);
        let kinks = Kinks {
            at: dvector![0.2, 0.3, 0.5],
            slopes: DVector::zeros(3),
        };
        assert_eq!(
            piecewise(&q, &c, &e, &b, &bounds, &kinks, start.clone()).unwrap(),
            solve_bounded(&q, &c, &e, &b, &bounds, start).unwrap()
        );
    }

    #[test]
    fn large_slopes_hold_every_variable_at_its_kink() {
        let q = dmatrix![2.0, 0.5, 0.0; 0.5, 1.0, 0.2; 0.0, 0.2, 3.0];
        let c = dvector![0.4, 0.2, -0.5];
        let (e, b) = budget(3);
        let at = dvector![0.2, 0.3, 0.5];
        let kinks = Kinks {
            at: at.clone(),
            slopes: DVector::from_element(3, 10.0),
        };
        for start in [DVector::from_element(3, 1.0 / 3.0), at.clone()] {
            let x = piecewise(&q, &c, &e, &b, &Bounds::nonnegative(3), &kinks, start).unwrap();
            assert_close(&x, &at, 1e-15);
        }
    }

    #[test]
    fn kinks_work_without_bounds() {
        // Long-short: x₀ wants to go below 0.
        let (e, b) = budget(2);
        let q = dmatrix![1.0, 0.0; 0.0, 1.0];
        let c = dvector![-2.0, 1.0];
        let free = Bounds::new(
            DVector::from_element(2, f64::NEG_INFINITY),
            DVector::from_element(2, f64::INFINITY),
        );
        let kinks = Kinks {
            at: dvector![0.5, 0.5],
            slopes: dvector![0.25, 0.25],
        };
        let x = piecewise(&q, &c, &e, &b, &free, &kinks, dvector![0.5, 0.5]).unwrap();
        let expected = two_kinked([1.0, 1.0], [-2.0, 1.0], 0.5, [0.25, 0.25]);
        assert!(expected < 0.0);
        assert_close(&x, &dvector![expected, 1.0 - expected], 1e-14);
    }

    #[test]
    fn a_kink_outside_the_bounds_is_one_sided() {
        // Holding 0.8 of x₀, capped at 0.5: x₀ can only fall, and selling it costs κ, so the
        // cost only pushes weight toward the cap.
        let (e, b) = budget(2);
        let q = dmatrix![1.0, 0.0; 0.0, 1.0];
        let bounds = capped(dvector![0.5, 1.0]);
        let kinks = Kinks {
            at: dvector![0.8, 0.2],
            slopes: dvector![0.1, 0.0],
        };
        let x = piecewise(
            &q,
            &DVector::zeros(2),
            &e,
            &b,
            &bounds,
            &kinks,
            dvector![0.3, 0.7],
        )
        .unwrap();
        assert_close(&x, &dvector![0.5, 0.5], 1e-15);
    }

    #[test]
    fn a_binding_turnover_cap_is_met_exactly() {
        let q = dmatrix![2.0, 0.5, 0.0; 0.5, 1.0, 0.2; 0.0, 0.2, 3.0];
        let c = dvector![0.4, 0.2, -0.5];
        let (e, b) = budget(3);
        let bounds = Bounds::nonnegative(3);
        let at = dvector![0.1, 0.1, 0.8];
        let kinks = Kinks {
            at: at.clone(),
            slopes: DVector::zeros(3),
        };
        let start = DVector::from_element(3, 1.0 / 3.0);
        let terms = (&q, &c, &e, &b);
        let mut alone = Steps::default();
        let free = solve_piecewise(terms, &bounds, &kinks, start.clone(), &mut alone).unwrap();
        let unconstrained = (&free.x - &at).abs().sum();
        let cap = unconstrained / 2.0;
        let mut steps = Steps::default();
        let capped =
            solve_turnover_capped(terms, &bounds, (&kinks, cap), start.clone(), &mut steps)
                .unwrap();
        assert!(((&capped.x - &at).abs().sum() - cap).abs() < 1e-14);
        // It binds, so its multiplier is above 0.
        assert!(capped.multipliers.turnover.unwrap() > 0.0, "{capped:?}");
        // The search's first solve is the one without the cap, and each one after it counts
        // with it.
        assert!(steps.active_set > alone.active_set, "{steps:?}");
        // A loose cap changes nothing: it takes that one solve, and its multiplier is 0.
        let mut steps = Steps::default();
        let loose =
            solve_turnover_capped(terms, &bounds, (&kinks, 2.0), start, &mut steps).unwrap();
        assert_eq!(free.multipliers.turnover, None);
        let multipliers = Multipliers {
            turnover: Some(0.0),
            ..free.multipliers
        };
        assert_eq!(loose.multipliers, multipliers);
        assert_eq!(loose.x, free.x);
        assert_eq!(steps, alone);
    }

    #[test]
    fn a_turnover_cap_is_a_cost_at_its_multiplier() {
        // On two variables the capped optimum moves t = x₀ from a by exactly cap / 2, and is
        // the closed form with the costs that stop it there.
        let (e, b) = budget(2);
        let q = dmatrix![2.0, 0.0; 0.0, 1.0];
        let c = dvector![0.9, 0.1];
        let kinks = Kinks {
            at: dvector![0.3, 0.7],
            slopes: dvector![0.0, 0.0],
        };
        let Solved { x, multipliers } = solve_turnover_capped(
            (&q, &c, &e, &b),
            &Bounds::nonnegative(2),
            (&kinks, 0.2),
            dvector![0.5, 0.5],
            &mut Steps::default(),
        )
        .unwrap();
        assert!(two_kinked([2.0, 1.0], [0.9, 0.1], 0.3, [0.0, 0.0]) > 0.4);
        assert_close(&x, &dvector![0.4, 0.6], 1e-14);
        // There the slopes are 2x₀ − 0.9 = −0.1 and x₁ − 0.1 = 0.5. The cap's multiplier adds
        // to the first, above its point, and takes from the second, below its own, and the
        // two meet at the budget's: 0.3 for the cap and 0.2 for the budget.
        let cap = multipliers.turnover.unwrap();
        assert!((cap - 0.3).abs() < 1e-13, "{cap}");
        assert_close(&multipliers.equalities, &dvector![0.2], 1e-13);
        assert_eq!(multipliers.rows.len(), 0);
    }

    #[test]
    fn the_multiplier_search_hands_back_the_solution_past_a_limit_it_jumps() {
        // g is 10 below λ = 7 and 1 from there up, with a limit of 3 between them. No λ
        // reaches it, and the bracket closes on 7 with a solution of 1 there and one of 10 at
        // the multiplier next below, which comes back beside it.
        let stepped = |from: f64, below: Option<f64>| {
            move |lambda: f64, _: DVector<f64>| {
                Ok(match (lambda < from, below) {
                    (true, Some(below)) => (below, Some(at(below))),
                    (true, None) => (f64::INFINITY, None),
                    (false, _) => (1.0, Some(at(1.0))),
                })
            }
        };
        let limit = || (3.0, |_: &DVector<f64>| 0.0);
        let found = search_multiplier(stepped(7.0, Some(10.0)), limit(), 1.0, dvector![0.0]);
        let next_below = f64::from_bits(7.0_f64.to_bits() - 1);
        let closed = Found {
            solved: at(1.0),
            multiplier: 7.0,
            past: Some((at(10.0), next_below)),
        };
        assert_eq!(found, Ok(closed));
        // Where the objective has no minimum below 7, there's no solution past the limit.
        let found = search_multiplier(stepped(7.0, None), limit(), 1.0, dvector![0.0]);
        assert_eq!(found, ended(at(1.0), 7.0));
        // A jump at 0 itself closes the bracket on 0 and the least multiplier there is, with
        // the solution at 0 the one past the limit.
        let least = f64::from_bits(1);
        let found = search_multiplier(stepped(least, Some(10.0)), limit(), 1.0, dvector![0.0]);
        let closed = Found {
            solved: at(1.0),
            multiplier: least,
            past: Some((at(10.0), 0.0)),
        };
        assert_eq!(found, Ok(closed));
    }

    #[test]
    fn two_solutions_meet_a_limit_at_the_first_point_between_them_within_it() {
        // From (1, 0.5) to (0, 0.5), the first entry is 0.25 three quarters of the way, and
        // the second stays where both have it. The multipliers are those of the solution
        // past the limit.
        let past = Solved {
            x: dvector![1.0, 0.5],
            multipliers: Multipliers {
                equalities: dvector![4.0],
                rows: dvector![-2.0],
                turnover: Some(3.0),
            },
        };
        let first = |x: &DVector<f64>| x[0];
        let met = meet(&dvector![0.0, 0.5], &past, 0.25, &first);
        assert_eq!(met.x, dvector![0.25, 0.5]);
        assert_eq!(met.multipliers, past.multipliers);
        // A limit only the solution within it meets is met there, exactly.
        let met = meet(&dvector![0.1, 0.5], &past, 0.1, &first);
        assert_eq!(met.x, dvector![0.1, 0.5]);
        // With the solution within the limit far off, the point is still placed to an ulp:
        // from 0.3, the first point at or below −0.34 on the way to −1e11.
        let near = Solved {
            x: dvector![0.3],
            ..at(0.0)
        };
        let met = meet(&dvector![-1e11], &near, -0.34, &first);
        assert!(
            met.x[0] <= -0.34 && met.x[0] > -0.34 - 1e-15,
            "{:e}",
            met.x[0]
        );
    }

    #[test]
    fn a_point_between_two_values_is_never_outside_them() {
        assert_eq!(between(2.0, 6.0, 0.25), 3.0);
        assert_eq!(between(6.0, 2.0, 0.25), 5.0);
        // Each end exactly, where a step from one by their difference rounds off it.
        assert_eq!(between(0.3, 0.9, 0.0), 0.3);
        assert_eq!(between(0.3, 0.9, 1.0), 0.9);
        assert_ne!(0.3 + (0.9 - 0.3), 0.9);
        // Two equal values stay what they are, where the two shares of one don't sum to it.
        let (value, step) = (0.1, 0.3);
        assert_ne!(value * (1.0 - step) + value * step, value);
        assert_eq!(between(value, value, step), value);
    }

    #[test]
    fn a_search_stalls_short_of_the_cap_by_a_multiplier_that_is_one() {
        // Short of a cap of 0.4 with a multiplier above a billionth of its scale.
        assert!(stalled(0.3, 0.4, (2e-9, 1.0)));
        // A turnover within a billionth of the cap is at it, and one past it is no stall.
        assert!(!stalled(0.4 * (1.0 - 1e-9), 0.4, (2e-9, 1.0)));
        assert!(!stalled(0.4, 0.4, (2e-9, 1.0)));
        assert!(!stalled(0.45, 0.4, (2e-9, 1.0)));
        // A multiplier of a billionth of its scale is none.
        assert!(!stalled(0.3, 0.4, (1e-9, 1.0)));
        assert!(!stalled(0.3, 0.4, (2e-9, 4.0)));
        assert!(!stalled(0.3, 0.4, (0.0, 1.0)));
    }

    #[test]
    fn every_variable_is_within_reach_of_its_point_at_twice_the_cap() {
        // A cap of an eighth reaches a quarter either way from 0.25 and 0.75, and no further
        // than the bounds already allow.
        let rows = Rows {
            a: dmatrix![1.0; 1.0],
            lower: dvector![0.5],
            upper: dvector![2.0],
        };
        let open = Bounds {
            lower: dvector![f64::NEG_INFINITY, 0.6],
            upper: dvector![0.4, f64::INFINITY],
            rows: rows.clone(),
        };
        let near = within_reach(&open, &dvector![0.25, 0.75], 0.125);
        assert_eq!(near.lower, dvector![0.0, 0.6]);
        assert_eq!(near.upper, dvector![0.4, 1.0]);
        assert_eq!(near.rows, rows);
    }

    #[test]
    fn a_turnover_cap_is_met_on_an_objective_with_no_curvature() {
        // All of x₀ is wanted, with nothing against it: −x₀ over a budget of 1, from
        // (0.2, 0.8). Below a multiplier of a half on the turnover, every unit moved gains
        // more than its two units of turnover cost, and from a half up none does: the
        // turnover jumps past a cap of 0.4, which is met between the two, at (0.4, 0.6).
        let (e, b) = budget(2);
        let q = DMatrix::zeros(2, 2);
        let c = dvector![1.0, 0.0];
        let kinks = Kinks {
            at: dvector![0.2, 0.8],
            slopes: dvector![0.0, 0.0],
        };
        // Within 0 and 1, all of x₁ moves below a half: a turnover of 1.6. With no bounds
        // the objective has no minimum there, and the search for one within reach of
        // (0.2, 0.8) ends at twice the cap from it either way, the same turnover.
        let unbounded = dvector![f64::INFINITY, f64::INFINITY];
        for bounds in [
            Bounds::new(dvector![0.0, 0.0], dvector![1.0, 1.0]),
            Bounds::new(-&unbounded, unbounded),
        ] {
            let Solved { x, multipliers } = solve_turnover_capped(
                (&q, &c, &e, &b),
                &bounds,
                (&kinks, 0.4),
                dvector![0.5, 0.5],
                &mut Steps::default(),
            )
            .unwrap();
            assert_close(&x, &dvector![0.4, 0.6], 1e-15);
            // The multiplier is the half at which the turnover jumps, and the budget's is
            // what x₁ gives up beside it: nothing of its own, and that half. The search
            // only closes on the half to the solver's tolerance for what's worth a step,
            // about 1e-8 of it, and the solve with the turnover held gives both outright.
            let cap = multipliers.turnover.unwrap();
            assert!((cap - 0.5).abs() < 1e-15, "{cap}");
            assert_close(&multipliers.equalities, &dvector![-0.5], 1e-15);
            assert_eq!(multipliers.rows.len(), 0);
        }
    }

    #[test]
    fn a_point_at_the_cap_is_solved_for_again_with_its_turnover_held() {
        // The objective above, at the point its cap of 0.4 is met at, with a multiplier of
        // 0.3 where the cap's is a half. Held at 0.4, as x₀ above its point less x₁ below
        // its own, the turnover's equality takes the 0.2 between them, with its sign: the
        // multiplier is 0.3 less −0.2. The budget's is beside it, as it was.
        let (e, b) = budget(2);
        let q = DMatrix::zeros(2, 2);
        let c = dvector![1.0, 0.0];
        let kinks = Kinks {
            at: dvector![0.2, 0.8],
            slopes: dvector![0.0, 0.0],
        };
        let bounds = Bounds::new(dvector![0.0, 0.0], dvector![1.0, 1.0]);
        let met = dvector![0.4, 0.6];
        let mut steps = Steps::default();
        let (again, multiplier) =
            settled((&q, &c, &e, &b), &bounds, (&kinks, 0.3), &met, &mut steps).unwrap();
        assert_close(&again.x, &met, 1e-15);
        assert!((multiplier - 0.5).abs() < 1e-15, "{multiplier}");
        assert_close(&again.multipliers.equalities, &dvector![-0.5], 1e-15);
        assert_eq!(again.multipliers.turnover, None);
        assert!(steps.active_set > 0);
        // A solve that fails settles nothing: the budget asks for more than the bounds hold.
        let over = dvector![3.0];
        let failed = settled(
            (&q, &c, &e, &over),
            &bounds,
            (&kinks, 0.3),
            &met,
            &mut steps,
        );
        assert_eq!(failed, None);
    }

    #[test]
    fn each_variable_is_on_a_side_of_its_point_or_at_it() {
        let x = dvector![0.3, 0.1, 0.2, -0.0];
        let at = dvector![0.2, 0.2, 0.2, 0.0];
        assert_eq!(sides(&x, &at), dvector![1.0, -1.0, 0.0, 0.0]);
    }

    #[test]
    fn the_multiplier_search_lands_on_a_linear_limit() {
        // g(λ) = 10 − λ, limit 3: doubling from 1 brackets λ = 7 between 4 and 8, where g is
        // 6 and 2, and the secant step lands on it: the solution there, and the multiplier.
        let mut tried = Vec::new();
        let solve = |lambda: f64, _: DVector<f64>| {
            tried.push(lambda);
            Ok((10.0 - lambda, Some(at(lambda))))
        };
        let found = search_multiplier(solve, (3.0, |_: &DVector<f64>| 0.0), 1.0, dvector![0.0]);
        assert_eq!(found, ended(at(7.0), 7.0));
        assert_eq!(tried, [0.0, 1.0, 2.0, 4.0, 8.0, 7.0]);
    }

    #[test]
    fn the_multiplier_search_accepts_zero_within_its_slack() {
        // At λ = 0, g is past the limit only by less than the slack, so that's the answer,
        // with a multiplier of 0.
        let solve = |lambda: f64, _: DVector<f64>| Ok((3.0005 - lambda, Some(at(lambda))));
        let found = search_multiplier(solve, (3.0, |_: &DVector<f64>| 1e-3), 1.0, dvector![0.0]);
        assert_eq!(found, ended(at(0.0), 0.0));
    }

    #[test]
    fn an_objective_unbounded_past_zero_stays_unbounded() {
        // Any other failure past λ = 0 is the arithmetic breaking down, but an objective with
        // no minimum is reported as such.
        let solve = |lambda: f64, _: DVector<f64>| {
            if lambda == 0.0 {
                Ok((5.0, Some(at(0.0))))
            } else {
                Err(CutupError::Unbounded)
            }
        };
        let found = search_multiplier(solve, (3.0, |_: &DVector<f64>| 0.0), 1.0, dvector![0.0]);
        assert_eq!(found, Err(CutupError::Unbounded));
    }

    #[test]
    fn a_failure_while_narrowing_the_multiplier_down_is_not_converging() {
        // g(λ) = 10 − λ, limit 3, bracketed between 4 and 8 as above, but the solve between
        // them fails: that's the arithmetic breaking down, as it is while bracketing.
        let solve = |lambda: f64, _: DVector<f64>| {
            if lambda > 4.0 && lambda < 8.0 {
                Err(CutupError::SingularCovariance)
            } else {
                Ok((10.0 - lambda, Some(at(lambda))))
            }
        };
        let found = search_multiplier(solve, (3.0, |_: &DVector<f64>| 0.0), 1.0, dvector![0.0]);
        assert_eq!(found, Err(CutupError::NotConverged));
    }

    #[test]
    fn a_secant_step_onto_an_end_of_the_bracket_is_bisected_instead() {
        // g steps down from `before` to the limit of 3 at λ = 6 and to `after` at λ = 8, so
        // the bracket is 4 to 8. Where g is 0.5 past the limit at 4 and 1e30 within it at 8,
        // the secant step rounds to 4 itself, and where it's 1e30 past at 4 and 0.5 within
        // at 8, to 8 itself. Neither splits the bracket, so the search bisects it, to 6.
        for (before, after) in [(3.5, -1e30), (1e30, 2.5)] {
            let mut tried = Vec::new();
            let solve = |lambda: f64, _: DVector<f64>| {
                tried.push(lambda);
                let g = match lambda {
                    l if l < 6.0 => before,
                    l if l < 8.0 => 3.0,
                    _ => after,
                };
                Ok((g, Some(at(lambda))))
            };
            let found = search_multiplier(solve, (3.0, |_: &DVector<f64>| 0.0), 1.0, dvector![0.0]);
            assert_eq!(found, ended(at(6.0), 6.0), "{before:e}");
            assert_eq!(tried, [0.0, 1.0, 2.0, 4.0, 8.0, 6.0], "{before:e}");
        }
    }

    #[test]
    fn the_multiplier_search_doubles_up_to_the_largest_multiplier_and_stops() {
        // No λ meets the limit. From a quarter of the largest float the bracket doubles to
        // half of it and to all of it, and the search ends there rather than at infinity.
        let mut tried = Vec::new();
        let solve = |lambda: f64, _: DVector<f64>| {
            assert!(lambda.is_finite());
            tried.push(lambda);
            Ok((10.0, Some(at(lambda))))
        };
        let first = f64::MAX / 4.0;
        let found = search_multiplier(solve, (3.0, |_: &DVector<f64>| 0.0), first, dvector![0.0]);
        assert_eq!(found, Err(CutupError::NotConverged));
        assert_eq!(tried, [0.0, first, f64::MAX / 2.0, f64::MAX]);
    }

    #[test]
    fn the_turnover_search_starts_where_every_variable_can_stay_at_its_kink() {
        // Qa − c = [2 − 1, 2 − 0], so the largest pull is 2.
        let kinks = Kinks {
            at: dvector![1.0, 2.0],
            slopes: DVector::zeros(2),
        };
        let q = dmatrix![2.0, 0.0; 0.0, 1.0];
        assert_eq!(kink_multiplier(&q, &dvector![1.0, 0.0], &kinks), 2.0);
        // With no pull at all, it starts at 1.
        assert_eq!(kink_multiplier(&q, &dvector![2.0, 2.0], &kinks), 1.0);
    }

    #[test]
    fn a_sum_rounds_by_a_few_ulps_of_its_terms() {
        assert_eq!(sum_rounding(3, 2.0), 24.0 * f64::EPSILON);
    }

    #[test]
    fn a_form_is_flat_along_a_way_of_no_curvature_that_its_constraints_leave() {
        // ½(x₀ + x₁)² + ½x₂² has no curvature along (1, −1, 0), which keeps a budget, and
        // which nothing at all keeps too.
        let k = dmatrix![1.0, 1.0, 0.0; 1.0, 1.0, 0.0; 0.0, 0.0, 1.0];
        let (budget, _) = budget(3);
        assert!(flat(&k, &budget));
        assert!(flat(&k, &DMatrix::zeros(3, 0)));
        // A constraint on x₀ beside the budget leaves only (0, 1, −1), which has curvature.
        assert!(!flat(&k, &dmatrix![1.0, 1.0; 1.0, 0.0; 1.0, 0.0]));
        // A form with curvature every way has none, and neither has one whose constraints
        // leave no way to move.
        assert!(!flat(&DMatrix::identity(3, 3), &budget));
        assert!(!flat(&k, &DMatrix::identity(3, 3)));
        // A form of zeros is flat whichever way is left.
        assert!(flat(&DMatrix::zeros(3, 3), &budget));
        // In its own units, a variance of 1e-20 beside one of 1 is curvature like it.
        assert!(!flat(
            &dmatrix![1e-20, 0.0; 0.0, 1.0],
            &DMatrix::zeros(2, 0)
        ));
        // No variables have no way to move, and a form that isn't a number says nothing.
        assert!(!flat(&DMatrix::zeros(0, 0), &DMatrix::zeros(0, 1)));
        assert!(!flat(&dmatrix![f64::NAN], &DMatrix::zeros(1, 0)));
    }

    /// `AAᵀ + I` for a fixed `A` with entries from −2 to 2.
    fn positive_definite_matrix(n: usize) -> DMatrix<f64> {
        let a = DMatrix::from_fn(n, n, |i, j| ((7 * i + 3 * j) % 5) as f64 - 2.0);
        &a * a.transpose() + DMatrix::identity(n, n)
    }

    /// `n` variables, the first two the same, so a block with both is singular, with a second
    /// pivot of exactly 0.
    fn repeated_variable(n: usize) -> DMatrix<f64> {
        let mut q = DMatrix::identity(n, n);
        q[(0, 1)] = 1.0;
        q[(1, 0)] = 1.0;
        q
    }

    #[test]
    fn a_factor_updated_a_variable_at_a_time_matches_a_fresh_one() {
        let q = positive_definite_matrix(12);
        let all: Vec<usize> = (0..12).collect();
        let mut factoring = Factoring::new();
        // Variables leaving, joining, both at once, and two joining a block of 12: a sixth, as
        // many as an update takes.
        for indices in [
            all.clone(),
            vec![0, 2, 3, 5, 6, 7, 8, 9, 10, 11],
            vec![0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11],
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            all.clone(),
            (0..10).collect(),
            all.clone(),
        ] {
            let block = q.select_rows(&indices).select_columns(&indices);
            let l = factoring.update(&q, &indices).unwrap().l();
            assert!((&l * l.transpose() - block).amax() < 1e-12, "{indices:?}");
        }
        assert_eq!(factoring.factorizations, 1);
        // Eleven joining one is factored afresh.
        factoring.update(&q, &[0]).unwrap();
        factoring.update(&q, &all).unwrap();
        assert_eq!(factoring.factorizations, 2);
    }

    #[test]
    fn a_block_is_factored_down_to_the_pivot_floor() {
        // The floor is a power of 2, so its square root squares back to it exactly.
        for (pivot, factored) in [(PIVOT_FLOOR, true), (PIVOT_FLOOR / 2.0, false)] {
            let mut q = DMatrix::identity(7, 7);
            q[(6, 6)] = pivot;
            let all: Vec<usize> = (0..7).collect();
            assert_eq!(Factoring::new().update(&q, &all).is_some(), factored);
            // And inserted into the factor of the others.
            let mut factoring = Factoring::new();
            factoring.update(&q, &all[..6]).unwrap();
            assert_eq!(factoring.update(&q, &all).is_some(), factored);
        }
    }

    #[test]
    fn an_insertion_that_makes_the_block_singular_stops_there() {
        // Inserting the third variable after the second would solve with the second's zero
        // pivot, which panics. The update is retried afresh, which finds the block singular
        // too.
        let q = repeated_variable(13);
        let mut factoring = Factoring::new();
        let others: Vec<usize> = [0].into_iter().chain(3..13).collect();
        factoring.update(&q, &others).unwrap();
        let all: Vec<usize> = (0..13).collect();
        assert!(factoring.update(&q, &all).is_none());
        assert_eq!(factoring.factorizations, 2);
    }

    #[test]
    fn a_block_containing_a_singular_one_is_not_factored_again() {
        let q = repeated_variable(3);
        let mut factoring = Factoring::new();
        assert!(factoring.update(&q, &[0, 1, 2]).is_none());
        assert!(factoring.update(&q, &[0, 1, 2]).is_none());
        assert_eq!(factoring.factorizations, 1);
        // Without the second variable it's positive definite, and factored afresh.
        assert!(factoring.update(&q, &[0, 2]).is_some());
        assert_eq!(factoring.factorizations, 2);
        // With it again, too many join to update, and the block contains the singular one. A
        // block without the first variable doesn't.
        assert!(factoring.update(&q, &[0, 1, 2]).is_none());
        assert_eq!(factoring.factorizations, 2);
        assert!(factoring.update(&q, &[1, 2]).is_some());
        assert_eq!(factoring.factorizations, 3);
    }

    #[test]
    fn a_reset_factor_is_computed_afresh() {
        let q = positive_definite_matrix(3);
        let mut factoring = Factoring::new();
        factoring.update(&q, &[0, 1, 2]).unwrap();
        factoring.update(&q, &[0, 1, 2]).unwrap();
        assert_eq!(factoring.factorizations, 1);
        factoring.reset();
        factoring.update(&q, &[0, 1, 2]).unwrap();
        assert_eq!(factoring.factorizations, 2);
    }

    #[test]
    fn the_range_space_solve_matches_the_null_space_one() {
        // A budget and a target return on means 5e-7 apart: close to parallel, so WᵀW loses
        // digits that the refinement brings back.
        let q = positive_definite_matrix(3);
        let c = dvector![0.3, -0.2, 0.1];
        let mu = dvector![0.02, 0.02 - 5e-7, 0.019];
        let e = DMatrix::from_columns(&[DVector::from_element(3, 1.0), mu]);
        let b = dvector![1.0, 0.0199];
        let cholesky = Cholesky::new(q.clone()).unwrap();
        let (x, multipliers) = solve_factored(&cholesky, (&q, &c, &e, &b), 0.0).unwrap();
        let (expected, expected_multipliers) =
            solve_noisy_kkt(&q, &c, &e, &b, 0.0).unwrap().unwrap();
        assert_close(&x, &expected, 1e-12);
        let size = expected_multipliers.amax();
        assert_close(&multipliers, &expected_multipliers, 1e-12 * size);
        // A few ulps of the budget, not under one: below 1 the spacing is 1.1e-16, so a
        // bound of 1e-16 only passes on a sum that rounds to exactly 1.
        assert_close(&(e.transpose() * &x), &b, 4.0 * f64::EPSILON);
    }

    #[test]
    fn nearly_dependent_constraints_are_left_to_the_null_space_solve() {
        // At unit length the columns' WᵀW has a second pivot of about 2⁻³⁰: positive, so it
        // factors, but below the floor.
        let q = DMatrix::identity(2, 2);
        let e = DMatrix::from_columns(&[dvector![1.0, 1.0], dvector![1.0, 1.0 + 1.0 / 16384.0]]);
        let b = e.transpose() * dvector![1.0, 0.0];
        let cholesky = Cholesky::new(q.clone()).unwrap();
        assert_eq!(
            solve_factored(&cholesky, (&q, &dvector![0.0, 0.0], &e, &b), 0.0),
            None
        );
    }

    /// `bounds` with the rows `lower ≤ aᵀx ≤ upper`.
    fn with_rows(
        bounds: Bounds,
        a: DMatrix<f64>,
        lower: DVector<f64>,
        upper: DVector<f64>,
    ) -> Bounds {
        Bounds {
            rows: Rows { a, lower, upper },
            ..bounds
        }
    }

    #[test]
    fn a_row_caps_a_group_of_variables() {
        // Alone, ½‖x‖² − x₀ − x₁ with x ≥ 0 splits the budget between x₀ and x₁. Capping their
        // sum at 0.5 leaves the rest to x₂: the slope x − c is λ1 + μ(1, 1, 0), with the
        // budget's λ = 0.5 and the row's μ = −1.25, negative for a row held at its cap.
        let q = DMatrix::identity(3, 3);
        let c = dvector![1.0, 1.0, 0.0];
        let (e, b) = budget(3);
        let alone = solve_nonnegative(&q, &c, &e, &b, DVector::from_element(3, 1.0 / 3.0)).unwrap();
        assert_close(&alone, &dvector![0.5, 0.5, 0.0], 1e-15);
        let bounds = with_rows(
            Bounds::nonnegative(3),
            dmatrix![1.0; 1.0; 0.0],
            dvector![0.0],
            dvector![0.5],
        );
        let (solved, _) = counted((&q, &c, &e, &b), &bounds, dvector![0.2, 0.2, 0.6]).unwrap();
        assert_close(&solved.x, &dvector![0.25, 0.25, 0.5], 1e-15);
        assert_close(&solved.multipliers.equalities, &dvector![0.5], 1e-15);
        assert_close(&solved.multipliers.rows, &dvector![-1.25], 1e-15);
        assert_eq!(solved.multipliers.turnover, None);
    }

    #[test]
    fn a_row_puts_a_floor_under_a_group_of_variables() {
        // Alone, ½‖x‖² − x₀ puts everything in x₀. A floor of 0.8 on x₁ + x₂ leaves it 0.2:
        // the slope x − c is λ1 + μ(0, 1, 1), with the budget's λ = −0.8 and the row's μ = 1.2,
        // positive for a row held at its floor.
        let q = DMatrix::identity(3, 3);
        let c = dvector![1.0, 0.0, 0.0];
        let (e, b) = budget(3);
        let bounds = with_rows(
            Bounds::nonnegative(3),
            dmatrix![0.0; 1.0; 1.0],
            dvector![0.8],
            dvector![f64::INFINITY],
        );
        let (solved, _) = counted((&q, &c, &e, &b), &bounds, dvector![0.0, 0.5, 0.5]).unwrap();
        assert_close(&solved.x, &dvector![0.2, 0.4, 0.4], 1e-15);
        assert_close(&solved.multipliers.equalities, &dvector![-0.8], 1e-15);
        assert_close(&solved.multipliers.rows, &dvector![1.2], 1e-15);
    }

    #[test]
    fn a_row_that_doesnt_bind_changes_nothing() {
        let q = positive_definite_matrix(5);
        let c = dvector![0.3, -0.2, 0.1, 0.4, 0.0];
        let (e, b) = budget(5);
        let start = DVector::from_element(5, 0.2);
        let alone = solve_nonnegative(&q, &c, &e, &b, start.clone()).unwrap();
        let bounds = with_rows(
            Bounds::nonnegative(5),
            dmatrix![1.0; 1.0; 0.0; 0.0; 1.0],
            dvector![0.0],
            dvector![1.0],
        );
        let (solved, _) = counted((&q, &c, &e, &b), &bounds, start).unwrap();
        assert_close(&solved.x, &alone, 1e-15);
        assert_eq!(solved.multipliers.rows, dvector![0.0]);
    }

    #[test]
    fn a_row_with_equal_limits_holds_its_sum() {
        // x₀ + x₁ = 0.7 exactly, as a second budget would: the slope x − c is λ1 + μ(1, 1, 0),
        // with the budget's λ = −0.7 from x₂ and the row's μ = 1.05.
        let q = DMatrix::identity(3, 3);
        let c = dvector![0.0, 0.0, 1.0];
        let (e, b) = budget(3);
        let bounds = with_rows(
            Bounds::nonnegative(3),
            dmatrix![1.0; 1.0; 0.0],
            dvector![0.7],
            dvector![0.7],
        );
        let (solved, _) = counted((&q, &c, &e, &b), &bounds, dvector![0.35, 0.35, 0.3]).unwrap();
        assert_close(&solved.x, &dvector![0.35, 0.35, 0.3], 1e-15);
        assert_close(&solved.multipliers.equalities, &dvector![-0.7], 1e-15);
        assert_close(&solved.multipliers.rows, &dvector![1.05], 1e-15);
    }

    #[test]
    fn a_held_row_on_held_variables_changes_nothing() {
        // x₂ and x₃ start at 0, holding their row at its floor too. Alone on x₀ and x₁,
        // ½‖x‖² − x₀ − 0.5x₁ splits the budget where the slope x − c is λ1, with λ = −0.25.
        let q = DMatrix::identity(4, 4);
        let c = dvector![1.0, 0.5, -1.0, -1.0];
        let (e, b) = budget(4);
        let bounds = with_rows(
            Bounds::nonnegative(4),
            dmatrix![0.0; 0.0; 1.0; 1.0],
            dvector![0.0],
            dvector![0.5],
        );
        let (solved, _) = counted((&q, &c, &e, &b), &bounds, dvector![0.5, 0.5, 0.0, 0.0]).unwrap();
        assert_close(&solved.x, &dvector![0.75, 0.25, 0.0, 0.0], 1e-15);
        assert_close(&solved.multipliers.equalities, &dvector![-0.25], 1e-15);
        // The row holds only variables that their own floors hold, each with the 1.25 that's
        // left of its slope, so the row's multiplier is 0.
        assert_eq!(solved.multipliers.rows, dvector![0.0]);
    }

    #[test]
    fn the_multipliers_are_in_the_problems_units() {
        // Variances of 4, 9 and 1, a budget written as 2x₀ + 2x₁ + 2x₂ = 2, and a floor of 2
        // under 2x₀ + 4x₁, which holds. The solver's units scale each variable by its
        // deviation and each constraint by its largest coefficient, and the multipliers come
        // back in the problem's own. With no bounds every variable is free, so the slope Qx is
        // Eλ + Aμ: 4x₀ = 2λ + 2μ, 9x₁ = 2λ + 4μ and x₂ = 2λ, which with the two constraints
        // give x = (5, 4, 4) / 13, λ = 2/13 and μ = 8/13, positive for a row at its floor.
        let q = DMatrix::from_diagonal(&dvector![4.0, 9.0, 1.0]);
        let (e, b) = (dmatrix![2.0; 2.0; 2.0], dvector![2.0]);
        let free = Bounds::new(
            DVector::from_element(3, f64::NEG_INFINITY),
            DVector::from_element(3, f64::INFINITY),
        );
        let bounds = with_rows(
            free,
            dmatrix![2.0; 4.0; 0.0],
            dvector![2.0],
            dvector![f64::INFINITY],
        );
        let terms = (&q, &DVector::zeros(3), &e, &b);
        let (solved, _) = counted(terms, &bounds, dvector![0.5, 0.5, 0.0]).unwrap();
        assert_close(&solved.x, &(dvector![5.0, 4.0, 4.0] / 13.0), 1e-15);
        assert_close(&solved.multipliers.equalities, &dvector![2.0 / 13.0], 1e-15);
        assert_close(&solved.multipliers.rows, &dvector![8.0 / 13.0], 1e-15);
    }

    /// The problem with each row's sum as a variable of its own, built here rather than by
    /// [`with_slacks`], solved without rows: Q is singular there, so it goes through the
    /// eigendecomposition rather than the factor.
    fn solve_with_explicit_slacks(
        (q, c, e, b): (&DMatrix<f64>, &DVector<f64>, &DMatrix<f64>, &DVector<f64>),
        bounds: &Bounds,
        start: &DVector<f64>,
    ) -> Result<DVector<f64>, CutupError> {
        let (n, r) = bounds.rows.a.shape();
        let m = e.ncols();
        let q_all = DMatrix::from_fn(
            n + r,
            n + r,
            |i, j| if i < n && j < n { q[(i, j)] } else { 0.0 },
        );
        let c_all = DVector::from_fn(n + r, |i, _| if i < n { c[i] } else { 0.0 });
        let e_all = DMatrix::from_fn(n + r, m + r, |i, j| match (i < n, j < m) {
            (true, true) => e[(i, j)],
            (true, false) => bounds.rows.a[(i, j - m)],
            (false, true) => 0.0,
            (false, false) => {
                if i - n == j - m {
                    -1.0
                } else {
                    0.0
                }
            }
        });
        let b_all = DVector::from_fn(m + r, |j, _| if j < m { b[j] } else { 0.0 });
        let sums = bounds.rows.a.tr_mul(start);
        let all = |x: &DVector<f64>, rows: &DVector<f64>| {
            DVector::from_iterator(n + r, x.iter().chain(rows.iter()).copied())
        };
        let explicit = Bounds::new(
            all(&bounds.lower, &bounds.rows.lower),
            all(&bounds.upper, &bounds.rows.upper),
        );
        let x = solve_bounded(&q_all, &c_all, &e_all, &b_all, &explicit, all(start, &sums))?;
        Ok(x.rows(0, n).into_owned())
    }

    /// A point within `bounds` and their rows with `Eᵀx = b`, from the simplex method's first
    /// phase, or `None` if there's none.
    fn feasible_point(e: &DMatrix<f64>, b: &DVector<f64>, bounds: &Bounds) -> Option<DVector<f64>> {
        let (n, r) = bounds.rows.a.shape();
        let m = e.ncols();
        let a = DMatrix::from_fn(m + r, n + r, |i, j| match (i < m, j < n) {
            (true, true) => e[(j, i)],
            (true, false) => 0.0,
            (false, true) => bounds.rows.a[(j, i - m)],
            (false, false) => {
                if i - m == j - n {
                    -1.0
                } else {
                    0.0
                }
            }
        });
        let rhs = DVector::from_fn(m + r, |i, _| if i < m { b[i] } else { 0.0 });
        let all = |x: &DVector<f64>, rows: &DVector<f64>| {
            DVector::from_iterator(n + r, x.iter().chain(rows.iter()).copied())
        };
        let lower = all(&bounds.lower, &bounds.rows.lower);
        let upper = all(&bounds.upper, &bounds.rows.upper);
        match crate::lp::solve(&DVector::zeros(n + r), &a, &rhs, &lower, &upper).unwrap() {
            crate::lp::Outcome::Optimal(solution) => Some(solution.x.rows(0, n).into_owned()),
            _ => None,
        }
    }

    #[test]
    fn rows_match_their_sums_as_variables_on_random_problems() {
        let mut rng = SplitMix64::new(0x5eed);
        let mut uniform = || rng.uniform();
        let (n, r) = (6, 3);
        let (e, b) = budget(n);
        let mut solved = 0;
        for case in 0..200 {
            let factors = DMatrix::from_fn(n, n, |_, _| 2.0 * uniform() - 1.0);
            // Every tenth case singular, with rank 3.
            let rank = if case % 10 == 0 { 3 } else { n };
            let factors = factors.columns(0, rank).into_owned();
            let q = &factors * factors.transpose();
            let c = DVector::from_fn(n, |_, _| 2.0 * uniform() - 1.0);
            let a = DMatrix::from_fn(n, r, |_, _| if uniform() < 0.5 { 1.0 } else { 0.0 });
            let lower = DVector::from_fn(r, |_, _| 0.3 * uniform());
            let upper = DVector::from_fn(r, |j, _| lower[j] + 0.1 + 0.6 * uniform());
            let bounds = with_rows(
                Bounds::new(DVector::zeros(n), DVector::from_element(n, 0.6)),
                a,
                lower,
                upper,
            );
            let Some(start) = feasible_point(&e, &b, &bounds) else {
                continue;
            };
            let problem = (&q, &c, &e, &b);
            let ended = counted(problem, &bounds, start.clone());
            let expected = solve_with_explicit_slacks(problem, &bounds, &start);
            let (Solved { x, multipliers }, expected) = match (ended, expected) {
                (Ok((ended, _)), Ok(expected)) => (ended, expected),
                (ended, expected) => panic!("case {case}: {ended:?} vs {expected:?}"),
            };
            let objective = |x: &DVector<f64>| 0.5 * x.dot(&(&q * x)) - c.dot(x);
            // A singular Q can have many optima, so the objectives are compared.
            assert!(
                (objective(&x) - objective(&expected)).abs() < 1e-12,
                "case {case}: {x:?} vs {expected:?}"
            );
            if rank == n {
                assert_close(&x, &expected, 1e-9);
            }
            let sums = bounds.rows.a.tr_mul(&x);
            for j in 0..r {
                assert!(
                    sums[j] >= bounds.rows.lower[j] - 1e-12,
                    "case {case}: {sums:?}"
                );
                assert!(
                    sums[j] <= bounds.rows.upper[j] + 1e-12,
                    "case {case}: {sums:?}"
                );
            }
            assert!((x.sum() - 1.0).abs() < 1e-12);
            let form = stated(problem, &bounds);
            let residuals = crate::kkt::fitted(&form, &x);
            assert!(residuals.within_tolerance(), "case {case}: {residuals:?}");
            // And with the multipliers the solver ended with, in place of the best fit.
            let residuals = crate::kkt::residuals(&form, &x, &multipliers);
            assert!(
                residuals.within_tolerance(),
                "case {case}: {residuals:?} with {multipliers:?}"
            );
            solved += 1;
        }
        assert!(solved > 100, "only {solved} feasible problems");
    }

    #[test]
    fn optima_meet_the_optimality_conditions_on_random_problems() {
        // A budget and up to one more equality, bounds that are finite, infinite or fixed, up
        // to two rows, a Q of full or low rank, variables from 1e-2 to 1e2 and objectives from
        // 1e-4 to 1e4. Each problem is feasible by construction, around a point within every
        // limit, and starts where the simplex method's first phase ends, as the methods do
        // with groups.
        let mut rng = SplitMix64::new(0x6b6b_7465);
        let mut uniform = || rng.uniform();
        for case in 0..400 {
            let n = 2 + case % 7;
            let rank = if case % 4 == 0 { 1 + case % n } else { n };
            let size = 10f64.powi((case % 5) as i32 - 2);
            let scale = 10f64.powi((case % 9) as i32 - 4);
            let factors = DMatrix::from_fn(n, rank, |_, _| 2.0 * uniform() - 1.0);
            let q = &factors * factors.transpose() * scale;
            let c = DVector::from_fn(n, |_, _| (2.0 * uniform() - 1.0) * scale * size);
            let inside = DVector::from_fn(n, |_, _| uniform() * size);
            let mut lower = DVector::zeros(n);
            let mut upper = DVector::zeros(n);
            for i in 0..n {
                let kind = uniform();
                (lower[i], upper[i]) = if kind < 0.1 {
                    (inside[i], inside[i])
                } else {
                    let below = uniform();
                    let above = uniform();
                    (
                        if below < 0.2 {
                            f64::NEG_INFINITY
                        } else {
                            inside[i] - below * size
                        },
                        if above < 0.2 {
                            f64::INFINITY
                        } else {
                            inside[i] + above * size
                        },
                    )
                };
            }
            let k = 1 + case % 2;
            let e = DMatrix::from_fn(
                n,
                k,
                |_, j| if j == 0 { 1.0 } else { 2.0 * uniform() - 1.0 },
            );
            let b = e.tr_mul(&inside);
            let r = case % 3;
            let a = DMatrix::from_fn(n, r, |_, _| 2.0 * uniform() - 1.0);
            let sums = a.tr_mul(&inside);
            let row_lower = DVector::from_fn(r, |j, _| match uniform() {
                u if u < 0.25 => f64::NEG_INFINITY,
                u => sums[j] - u * size,
            });
            let row_upper = DVector::from_fn(r, |j, _| match uniform() {
                u if u < 0.25 => f64::INFINITY,
                u => sums[j] + u * size,
            });
            let bounds = with_rows(Bounds::new(lower, upper), a, row_lower, row_upper);
            let start = feasible_point(&e, &b, &bounds)
                .unwrap_or_else(|| panic!("case {case}: no feasible point"));
            let problem = (&q, &c, &e, &b);
            let (Solved { x, multipliers }, _) = counted(problem, &bounds, start)
                .unwrap_or_else(|error| panic!("case {case}: {error:?}"));
            let form = stated(problem, &bounds);
            let residuals = crate::kkt::fitted(&form, &x);
            assert!(
                residuals.within_tolerance(),
                "case {case}: {residuals:?} at {x:?}"
            );
            // And with the multipliers the solver ended with, in place of the best fit.
            let residuals = crate::kkt::residuals(&form, &x, &multipliers);
            assert!(
                residuals.within_tolerance(),
                "case {case}: {residuals:?} with {multipliers:?} at {x:?}"
            );
        }
    }

    #[test]
    fn optima_with_costs_and_a_turnover_cap_meet_the_optimality_conditions() {
        // As above, with a cost on moving each variable from a point within every limit,
        // where the solve starts, and for half of the problems a cap on the turnover from it.
        // The conditions are checked by the multipliers the solver ends with, the cap's among
        // them. Q has full rank, so the turnover falls continuously as the cap's multiplier
        // rises, and the search for it lands on the cap.
        let mut rng = SplitMix64::new(0x6b69_6e6b);
        let mut uniform = || rng.uniform();
        let (mut costly, mut binding) = (0, 0);
        for case in 0..300 {
            let n = 2 + case % 6;
            let size = 10f64.powi((case % 5) as i32 - 2);
            let scale = 10f64.powi((case % 7) as i32 - 3);
            let factors = DMatrix::from_fn(n, n, |_, _| 2.0 * uniform() - 1.0);
            let q = (&factors * factors.transpose() + DMatrix::identity(n, n) * 0.1) * scale;
            let c = DVector::from_fn(n, |_, _| (2.0 * uniform() - 1.0) * scale * size);
            let inside = DVector::from_fn(n, |_, _| uniform() * size);
            let lower = DVector::from_fn(n, |i, _| match uniform() {
                u if u < 0.2 => f64::NEG_INFINITY,
                u => inside[i] - u * size,
            });
            let upper = DVector::from_fn(n, |i, _| match uniform() {
                u if u < 0.2 => f64::INFINITY,
                u => inside[i] + u * size,
            });
            let e = DMatrix::from_element(n, 1, 1.0);
            let b = e.tr_mul(&inside);
            let r = case % 3;
            let a = DMatrix::from_fn(n, r, |_, _| 2.0 * uniform() - 1.0);
            let sums = a.tr_mul(&inside);
            let row_lower = DVector::from_fn(r, |j, _| match uniform() {
                u if u < 0.25 => f64::NEG_INFINITY,
                u => sums[j] - u * size,
            });
            let row_upper = DVector::from_fn(r, |j, _| match uniform() {
                u if u < 0.25 => f64::INFINITY,
                u => sums[j] + u * size,
            });
            let bounds = with_rows(Bounds::new(lower, upper), a, row_lower, row_upper);
            // Three in ten variables move for free, and the rest at a cost on the scale of
            // the objective's slope.
            let slopes = DVector::from_fn(n, |_, _| match uniform() {
                u if u < 0.3 => 0.0,
                u => u * scale * size,
            });
            let cap = (case % 2 == 0).then(|| 0.2 * uniform() * size * n as f64);

            let mut constraints = crate::constraints::bounds::constraints(&bounds);
            constraints.equalities = Equalities {
                e,
                b,
                origins: vec![Origin::Formulation],
            };
            constraints.turnover = cap;
            let mut objective = Objective::quadratic(q, c);
            objective.kinks = Some(Kinks {
                at: inside.clone(),
                slopes,
            });
            let problem = Problem::new(objective, constraints);
            let Solved { x, multipliers } = solve(&problem, inside.clone(), &mut Steps::default())
                .unwrap_or_else(|error| panic!("case {case}: {error:?}"));
            let residuals = crate::kkt::residuals(&problem, &x, &multipliers);
            assert!(
                residuals.within_tolerance(),
                "case {case}: {residuals:?} with {multipliers:?} at {x:?}"
            );
            costly += usize::from((&x - &inside).amax() > 0.0);
            binding += usize::from(multipliers.turnover.is_some_and(|theta| theta > 0.0));
        }
        // Most of them move from where they started, and the cap binds on a good share of
        // the half that have one.
        assert!(
            costly > 200 && binding > 50,
            "{costly} moved, {binding} bound"
        );
    }

    #[test]
    fn a_slack_is_scaled_by_its_smallest_member_per_unit() {
        let scales = [0.1, 0.2, 0.3];
        // min(0.1 / 1, 0.3 / 2).
        assert_eq!(slack_scale(&scales, [1.0, 0.0, 2.0]), 0.1);
        assert_eq!(slack_scale(&scales, [0.0, -4.0, 0.0]), 0.05);
        assert_eq!(slack_scale(&scales, [0.0, 0.0, 0.0]), 1.0);
        // A scale that underflows to 0 can't be divided by.
        assert_eq!(slack_scale(&[1e-300], [1e300]), 1.0);
    }

    #[test]
    fn the_free_slacks_come_after_the_free_variables() {
        let indices = [0, 2, 3, 5];
        assert_eq!(split_slacks(&indices, 3), (&[0, 2][..], &[3, 5][..]));
        assert_eq!(split_slacks(&indices, 6), (&indices[..], &[][..]));
    }

    #[test]
    fn each_slack_gets_its_own_rows_scale_after_the_variables() {
        // Variables scaled 2 and 3, and two rows: x₀ + x₁ and 6x₁.
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 1.0, 6.0]);
        let mut q = DMatrix::zeros(4, 4);
        q[(0, 0)] = 4.0;
        q[(1, 1)] = 9.0;
        assert_eq!(
            scales_with_slacks(&q, &a),
            DVector::from_vec(vec![2.0, 3.0, 2.0, 0.5])
        );
    }

    #[test]
    fn a_solve_keeps_held_rows_on_the_variables_it_solves_for() {
        // Columns 0 and 1 are E's own, 2 to 4 slacks' rows: 2's slack is free, and 4 has no
        // entry on variables 0 and 1. Column 0 has none either, but E's own are kept.
        let e = dmatrix![
            0.0, 1.0, 1.0, 1.0, 0.0;
            0.0, 1.0, 0.0, 1.0, 0.0;
            1.0, 1.0, 1.0, 0.0, 1.0
        ];
        assert_eq!(kept_columns(&e, &[0, 1], &[(5, 2)], 2), vec![0, 1, 3]);
        assert_eq!(kept_columns(&e, &[0, 1, 2], &[], 2), vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn a_free_slack_moves_to_keep_its_row() {
        // Variables 0 and 1 are solved for, and slack 2 measures x₀ + 2x₁ in column 1.
        let e = dmatrix![1.0, 1.0; 1.0, 2.0; 0.0, -1.0];
        let step = dvector![0.1, -0.3];
        let slacks = [(2, 1)];
        // −Δs = 0.5 − (0.1 − 0.6).
        let residuals = dvector![0.0, 0.5];
        assert_eq!(
            with_slack_steps(step.clone(), (&[0, 1], &slacks), &e, Some(&residuals)),
            dvector![0.1, -0.3, -1.0]
        );
        // A direction: −Δs = 0 − (0.1 − 0.6).
        assert_eq!(
            with_slack_steps(step.clone(), (&[0, 1], &slacks), &e, None),
            dvector![0.1, -0.3, -0.5]
        );
        assert_eq!(
            with_slack_steps(step.clone(), (&[0, 1], &[]), &e, None),
            step
        );
    }

    #[test]
    fn a_weight_held_at_its_cap_comes_back_at_it_from_units() {
        // A variance of 9 scales x₀ by 3, and 0.1 · 3 / 3 rounds to 0.10000000000000002: held
        // at its cap of 0.1 in units, x₀ would come back a hair past it.
        let q = dmatrix![9.0, 0.0, 0.0; 0.0, 1.0, 0.0; 0.0, 0.0, 1.0];
        let c = dvector![10.0, 0.0, 0.0];
        let (e, b) = budget(3);
        let bounds = capped(dvector![0.1, 1.0, 1.0]);
        let x = solve_bounded(&q, &c, &e, &b, &bounds, dvector![0.1, 0.45, 0.45]).unwrap();
        assert_eq!(x[0], 0.1);
    }

    #[test]
    fn a_weight_held_at_its_floor_or_its_kink_comes_back_exactly_there() {
        // A variance of 5 scales x₀ by √5, and 0.45 · √5 / √5 rounds to 0.45000000000000007:
        // inside a floor of 0.45, where clamping doesn't catch it, and off a kink at 0.45.
        let q = dmatrix![5.0, 0.0, 0.0; 0.0, 1.0, 0.0; 0.0, 0.0, 1.0];
        let c = DVector::zeros(3);
        let (e, b) = budget(3);
        // x₀'s variance holds it at its floor.
        let floors = Bounds::new(dvector![0.45, 0.0, 0.0], dvector![1.0, 1.0, 1.0]);
        let x = solve_bounded(&q, &c, &e, &b, &floors, dvector![0.45, 0.275, 0.275]).unwrap();
        assert_eq!(x[0], 0.45);
        // A cost of 10 on leaving them holds every variable at its kink.
        let kinks = Kinks {
            at: dvector![0.45, 0.3, 0.25],
            slopes: dvector![10.0, 10.0, 10.0],
        };
        let x = piecewise(
            &q,
            &c,
            &e,
            &b,
            &capped(dvector![1.0, 1.0, 1.0]),
            &kinks,
            kinks.at.clone(),
        )
        .unwrap();
        assert_eq!(x, kinks.at);
    }

    #[test]
    fn a_nan_stays_nan_within_bounds() {
        assert!(within(f64::NAN, 0.0, 1.0).is_nan());
        assert_eq!(within(1.5, 0.0, 1.0), 1.0);
        assert_eq!(within(-0.5, 0.0, 1.0), 0.0);
        assert_eq!(within(0.25, 0.0, 1.0), 0.25);
    }

    #[test]
    fn test_an_optimum_at_the_origin_isnt_solved_for_again() {
        // Every variable starts at 0 and stays there, so the step lands at a point of size 0
        // from one of size 0: no smaller, with nothing to solve for again. Taken for smaller,
        // it would be solved for until the iterations ran out.
        let q = DMatrix::identity(2, 2);
        let e = dmatrix![1.0; -1.0];
        let x = solve_bounded(
            &q,
            &DVector::zeros(2),
            &e,
            &dvector![0.0],
            &Bounds::nonnegative(2),
            DVector::zeros(2),
        );
        assert_eq!(x, Ok(dvector![0.0, 0.0]));
    }

    #[test]
    fn an_optimum_at_the_origin_under_caps_of_0_doesnt_block_there() {
        // The same with x ≤ 0: every variable is freed at its cap, and its target is the cap
        // itself, with nothing for a tolerance to be measured against. A target at the cap
        // isn't past it, so nothing blocks; blocking there would step 0 / 0 of the way.
        let q = DMatrix::identity(2, 2);
        let e = dmatrix![1.0; -1.0];
        let bounds = Bounds::new(
            DVector::from_element(2, f64::NEG_INFINITY),
            DVector::zeros(2),
        );
        let x = solve_bounded(
            &q,
            &DVector::zeros(2),
            &e,
            &dvector![0.0],
            &bounds,
            DVector::zeros(2),
        );
        assert_eq!(x, Ok(dvector![0.0, 0.0]));
    }

    #[test]
    fn test_a_rate_within_rounding_of_its_terms_leaves_a_variable_held() {
        // x₁ is held at its cap of 0.6, where moving down would lower the objective at a rate
        // of 1e-8: its gradient, −9.6, and its share of the budget's multiplier, 9.6, cancel
        // to that. It's below 1e-9 of the terms it's a difference of, |Q|·|x| + |c| = 10.8,
        // so it's rounding, and x₁ stays at its cap. Measured against the multiplier's share
        // alone, 9.6, it would be released, to end 5e-9 lower.
        let q = DMatrix::identity(2, 2);
        let c = dvector![10.2 - 1e-8, 10.0];
        let (e, b) = budget(2);
        let bounds = Bounds::new(dvector![0.0, 0.0], dvector![0.6, 1.0]);
        let x = solve_bounded(&q, &c, &e, &b, &bounds, dvector![0.6, 0.4]).unwrap();
        assert_eq!(x[0], 0.6);
        assert!((x[1] - 0.4).abs() < 1e-15, "{x:?}");
    }

    #[test]
    fn a_rate_of_exactly_1e_9_of_its_terms_leaves_a_variable_held() {
        // x₀ is kept at 0.5 by its constraint. x₁ is in no constraint and has no linear term,
        // and is held at a bound of 0 with only its entry of Q, q, to pull it off through x₀: a
        // rate of |q|·0.5, against its own terms of max|Q₁ⱼ|·max|x| = 1 · 0.5. From a floor a
        // q < 0 would send it up, and from a cap a q > 0 down.
        let e = dmatrix![1.0; 0.0];
        let b = dvector![0.5];
        let floor = Bounds::nonnegative(2);
        let cap = Bounds::new(dvector![0.0, -1.0], dvector![1.0, 0.0]);
        for (bounds, sign) in [(&floor, -1.0), (&cap, 1.0)] {
            let solve = |pull: f64| {
                let q = dmatrix![1.0, sign * pull; sign * pull, 1.0];
                let c = dvector![0.5, 0.0];
                solve_bounded(&q, &c, &e, &b, bounds, dvector![0.5, 0.0]).unwrap()
            };
            // A rate of exactly 1e-9 of the terms, 5e-10, is still rounding.
            assert_eq!(solve(1e-9)[1], 0.0, "{sign}");
            // The next one up isn't, and x₁ goes where Q sends it, to -q·0.5.
            let past = f64::from_bits(1e-9f64.to_bits() + 1);
            assert!((solve(past)[1] + sign * past * 0.5).abs() < 1e-20, "{sign}");
        }
    }

    #[test]
    fn another_variables_terms_dont_hold_a_variable() {
        // x₂ is fixed at 0 with a linear term of 1e12, as a variable of near-zero variance has
        // in the solver's units, and x₁ is held at its floor with a linear term of 1e-6 to pull
        // it up. That's 2e-6 of x₁'s own terms, 0.5 + 1e-6, and not rounding, though it's far
        // below 1e-9 of x₂'s. So x₁ goes up, to c₁.
        let q = DMatrix::identity(3, 3);
        let c = dvector![0.5, 1e-6, 1e12];
        let e = dmatrix![1.0; 0.0; 0.0];
        let b = dvector![0.5];
        let bounds = Bounds::new(dvector![0.0, 0.0, 0.0], dvector![1.0, 1.0, 0.0]);
        let x = solve_bounded(&q, &c, &e, &b, &bounds, dvector![0.5, 0.0, 0.0]).unwrap();
        assert!((x[1] - 1e-6).abs() < 1e-20, "{x:?}");
        assert_eq!(x[2], 0.0);
    }

    #[test]
    fn test_end_tolerances_are_the_steps_or_a_determining_constraints_if_more() {
        // Three variables in two constraints, the first two of them free. With the targets,
        // the variables reach 6, 2 and 8, so the constraints' terms are
        // 0.5·6 + 1·2 + 0.25·8 + 1 = 8 and 2·2 + 3 = 7.
        let e = dmatrix![0.5, 0.0; 1.0, 2.0; 0.25, 0.0];
        let b = dvector![1.0, 3.0];
        let x = dvector![4.0, -2.0, 8.0];
        let target = dvector![-6.0, 1.0];
        let ends = |determining: &[usize], tolerance: f64| {
            end_tolerances((&e, &b), &x, (&[0, 1], &target), determining, tolerance)
        };
        let ulp = f64::EPSILON;
        // The first variable is in the first constraint alone, with an entry of 0.5: 4 ulps
        // of 8 / 0.5. The second is in both, and the first rounds it more: 8 / 1 against
        // 7 / 2.
        assert_eq!(ends(&[0, 1], 0.0), [64.0 * ulp, 32.0 * ulp]);
        // The second constraint alone determines nothing of the first variable.
        assert_eq!(ends(&[1], 0.0), [0.0, 14.0 * ulp]);
        // The step's own rounding, where that's more.
        assert_eq!(ends(&[0, 1], 40.0 * ulp), [64.0 * ulp, 40.0 * ulp]);
        assert_eq!(ends(&[0, 1], 1e-12), [1e-12, 1e-12]);
        // And with nothing determining, as for a solve with more free variables than
        // constraints, the step's alone.
        assert_eq!(ends(&[], 1e-20), [1e-20, 1e-20]);
    }

    #[test]
    fn test_a_row_whose_variables_hold_nothing_is_met_to_rounding() {
        // The first two variables are in a row held to 0, with twice the weight each. One of
        // them left at 1e-32 by a solve is the whole of the row's sum and of its terms, so
        // 1e-8 of the terms doesn't cover it. The rounding of a sum of three terms no larger
        // than 2 · 0.5 does: 12 ulps of 1, about 2.7e-15.
        let rows = |lower: f64, upper: f64| Rows {
            a: dmatrix![2.0; 2.0; 0.0],
            lower: dvector![lower],
            upper: dvector![upper],
        };
        let held = rows(0.0, 0.0);
        let alike = dvector![1.0, 1.0, 1.0];
        for left in [0.0, 1e-32, -1e-32, 1e-15, -1e-15] {
            let x = dvector![left, 0.0, 0.5];
            assert_eq!(meets_rows(x.clone(), &held, &alike), Ok(x), "{left:e}");
        }
        // Twice 2e-15 is past it, on either side.
        for left in [2e-15, -2e-15] {
            assert_eq!(
                meets_rows(dvector![left, 0.0, 0.5], &held, &alike),
                Err(CutupError::SingularCovariance),
                "{left:e}"
            );
        }
        // A limit that isn't 0 still has 1e-8 of itself, and of the row's terms.
        let floor = rows(0.4, f64::INFINITY);
        let x = dvector![0.1, 0.1 - 1e-9, 0.5];
        assert_eq!(meets_rows(x.clone(), &floor, &alike), Ok(x));
        assert_eq!(
            meets_rows(dvector![0.1, 0.1 - 1e-8, 0.5], &floor, &alike),
            Err(CutupError::SingularCovariance)
        );
    }

    #[test]
    fn test_a_row_takes_no_more_of_a_term_for_rounding_than_the_solvers_units_allow() {
        // The row above, held to 0, with a first variable of 2³⁰ times the second's scale. In
        // the solver's units the largest variable is the third, 0.25 · 2 = 0.5, and 1e-8 of
        // that is 4.7e-18 of the first, which at twice the weight is a term of 9.3e-18.
        let held = Rows {
            a: dmatrix![2.0; 2.0; 0.0],
            lower: dvector![0.0],
            upper: dvector![0.0],
        };
        let scales = dvector![2f64.powi(30), 1.0, 2.0];
        for left in [4.5e-18, -4.5e-18] {
            let x = dvector![left, 0.0, 0.25];
            assert_eq!(meets_rows(x.clone(), &held, &scales), Ok(x), "{left:e}");
        }
        // Twice 5e-18 is past it, though far within the row's rounding of 1.3e-15, which is
        // all that scales alike hold it to.
        let alike = dvector![1.0, 1.0, 1.0];
        for left in [5e-18, -5e-18] {
            let x = dvector![left, 0.0, 0.25];
            assert_eq!(
                meets_rows(x.clone(), &held, &scales),
                Err(CutupError::SingularCovariance),
                "{left:e}"
            );
            assert_eq!(meets_rows(x.clone(), &held, &alike), Ok(x), "{left:e}");
        }
    }

    #[test]
    fn a_constraint_is_measured_against_its_coefficients_and_the_solution() {
        // One constraint, `x₀ = 0`, and a solution that misses it by rounding next to a second
        // variable the constraint doesn't weigh. Its one term is the miss itself.
        let e = dmatrix![1.0; 0.0];
        let b = dvector![0.0];
        // Within 1e-8 of the largest coefficient, 1, times the largest variable, 100.
        let x = dvector![5e-7, 100.0];
        assert_eq!(checked(x.clone(), &e, &b, &[1.0]), Ok(x));
        // And not within it of 0.01.
        let x = dvector![1e-9, 0.01];
        assert_eq!(
            checked(x, &e, &b, &[1.0]),
            Err(CutupError::SingularCovariance)
        );
        // The largest coefficient is taken in the column's own scale, as the terms are: a
        // coefficient of 2 scaled by 2 is 1, and a miss of 2e-6 beside 100 is 2e-8 of it.
        let x = dvector![2e-6, 100.0];
        assert_eq!(
            checked(x, &dmatrix![2.0; 0.0], &b, &[2.0]),
            Err(CutupError::SingularCovariance)
        );
        // A constraint that weighs every variable alike is measured by its terms, as before.
        let e = dmatrix![1.0; 1.0];
        let b = dvector![1.0];
        let x = dvector![0.25, 0.75 + 1e-9];
        assert_eq!(checked(x.clone(), &e, &b, &[1.0]), Ok(x));
        let x = dvector![0.25, 0.75 + 1e-7];
        assert_eq!(
            checked(x, &e, &b, &[1.0]),
            Err(CutupError::SingularCovariance)
        );
    }

    #[test]
    fn a_constraint_counts_its_target_among_its_terms() {
        // A budget of 0.25 missed by 3.75e-9, which is 1.5e-8 of it. Next to the budget the
        // weights' terms come to 1 and the target to 1 more: 1e-8 of the two covers the miss,
        // and 1e-8 of the weights' alone wouldn't.
        let e = dmatrix![1.0; 1.0];
        let b = dvector![0.25];
        let x = dvector![0.0625, 0.1875 + 3.75e-9];
        assert_eq!(checked(x.clone(), &e, &b, &[1.0]), Ok(x));
        // Twice the miss is past both.
        let x = dvector![0.0625, 0.1875 + 7.5e-9];
        assert_eq!(
            checked(x, &e, &b, &[1.0]),
            Err(CutupError::SingularCovariance)
        );
    }

    #[test]
    fn a_miss_of_exactly_1e_8_of_a_constraints_measure_passes() {
        // `x₀ = 0` missed by 1, next to a second variable of 1e8 that it doesn't weigh: the
        // measure is the 1e8, and 1e-8 of it is the miss exactly.
        let e = dmatrix![1.0; 0.0];
        let b = dvector![0.0];
        let x = dvector![1.0, 1e8];
        assert_eq!(checked(x.clone(), &e, &b, &[1.0]), Ok(x));
        // Next to the largest variable below 1e8, the miss is past it.
        let x = dvector![1.0, f64::from_bits(1e8f64.to_bits() - 1)];
        assert_eq!(
            checked(x, &e, &b, &[1.0]),
            Err(CutupError::SingularCovariance)
        );
    }

    #[test]
    fn the_reduced_hessians_cutoff_is_relative_to_k_and_grows_with_its_size() {
        // Z keeps the second variable alone, so ZᵀKZ is 1 where K is as large as 2. The
        // cutoff is n + 1 = 3 ulps of the 2.
        let k = dmatrix![2.0, 0.0; 0.0, 1.0];
        let (eigen, cutoff) = reduced_hessian(&k, &dmatrix![0.0; 1.0]).unwrap();
        assert_eq!(eigen.values, dvector![1.0]);
        assert_eq!(cutoff, 6.0 * f64::EPSILON);
    }

    #[test]
    fn a_last_free_variable_in_no_constraint_can_end_at_its_bound() {
        // ½x² − 2x on 0 ≤ x ≤ 1, alone: the optimum is the cap, where the objective still
        // falls toward 2. Freed there, x blocks back at once, and with no constraint to keep
        // it free, every variable is held again at the same x. That's the optimum, which the
        // release test finds, not a solver that can't make progress.
        let (e, b) = (DMatrix::zeros(1, 0), DVector::zeros(0));
        let bounds = Bounds::new(dvector![0.0], dvector![1.0]);
        let (q, c) = (dmatrix![1.0], dvector![2.0]);
        for start in [0.0, 0.5, 1.0] {
            let x = solve_bounded(&q, &c, &e, &b, &bounds, dvector![start]);
            assert_eq!(x, Ok(dvector![1.0]), "{start}");
        }
        // Two such variables, pulled toward 2 and 3: from the origin x₁ reaches its cap first
        // and x₀ next. Freed together at (1, 1), x₀ blocks back first and x₁ last.
        let (e, b) = (DMatrix::zeros(2, 0), DVector::zeros(0));
        let bounds = Bounds::new(dvector![0.0, 0.0], dvector![1.0, 1.0]);
        let q = DMatrix::identity(2, 2);
        let x = solve_bounded(&q, &dvector![2.0, 3.0], &e, &b, &bounds, dvector![0.0, 0.0]);
        assert_eq!(x, Ok(dvector![1.0, 1.0]));
        // −x on [0, 1], with no curvature: the free problem has no minimum, so x moves along a
        // ray of zero curvature to its cap, and blocks back there the same way.
        let (e, b) = (DMatrix::zeros(1, 0), DVector::zeros(0));
        let bounds = Bounds::new(dvector![0.0], dvector![1.0]);
        let (q, c) = (dmatrix![0.0], dvector![1.0]);
        for start in [0.0, 0.5, 1.0] {
            let x = solve_bounded(&q, &c, &e, &b, &bounds, dvector![start]);
            assert_eq!(x, Ok(dvector![1.0]), "{start}");
        }
    }

    #[test]
    fn a_problem_with_no_variables_has_the_empty_solution() {
        // Nothing is free and nothing can be, which the first iteration finds.
        let none = DVector::zeros(0);
        let (q, e) = (DMatrix::zeros(0, 0), DMatrix::zeros(0, 0));
        let x = solve_bounded(&q, &none, &e, &none, &Bounds::nonnegative(0), none.clone());
        assert_eq!(x, Ok(none));
    }

    #[test]
    fn a_problem_with_no_quadratic_form_is_solved_with_q_zero() {
        // −x₀ − 2x₁ on the unit box, summing to 1: linear, so the optimum is the vertex that
        // puts all of it on x₁, the same as with a quadratic form of zeros.
        let (e, b) = budget(2);
        let mut constraints = Constraints::bounds(DVector::zeros(2), DVector::from_element(2, 1.0));
        constraints.equalities = crate::problem::Equalities {
            e: e.clone(),
            b: b.clone(),
            origins: vec![crate::problem::Origin::Budget],
        };
        let problem = Problem::new(Objective::linear(dvector![-1.0, -2.0]), constraints);
        let start = dvector![0.5, 0.5];
        let x = solve(&problem, start.clone(), &mut Steps::default()).map(|solved| solved.x);
        assert_eq!(x, Ok(dvector![0.0, 1.0]));
        let bounds = Bounds::new(DVector::zeros(2), DVector::from_element(2, 1.0));
        let zeros = DMatrix::zeros(2, 2);
        assert_eq!(
            x,
            solve_bounded(&zeros, &dvector![1.0, 2.0], &e, &b, &bounds, start)
        );
    }

    #[test]
    fn the_iterations_allowed_grow_by_several_for_each_variable() {
        // Fifty variables each go from 0 through a kink at 0.5 to a cap of 1, pulled by c = 2
        // against a cost of 0.25. Each is released from 0, blocks at its kink, is released
        // again and blocks at its cap, one of those an iteration: x₀, which its own constraint
        // keeps at 0.5, stays free, so they're never all freed at once. That's 200 iterations
        // and one more to find nothing left to release: more than 100, and more than 100 with
        // only one more for each variable.
        let n = 51;
        let but_first =
            |first: f64, rest: f64| DVector::from_fn(n, |i, _| if i == 0 { first } else { rest });
        let q = DMatrix::identity(n, n);
        let e = DMatrix::from_fn(n, 1, |i, _| if i == 0 { 1.0 } else { 0.0 });
        let kinks = Kinks {
            at: DVector::from_element(n, 0.5),
            slopes: but_first(0.0, 0.25),
        };
        let mut steps = Steps::default();
        let solved = solve_piecewise(
            (&q, &but_first(0.0, 2.0), &e, &dvector![0.5]),
            &capped(DVector::from_element(n, 1.0)),
            &kinks,
            but_first(0.5, 0.0),
            &mut steps,
        )
        .unwrap();
        assert_close(&solved.x, &but_first(0.5, 1.0), 1e-15);
        // Each of them counted, and nothing else did.
        assert_eq!(
            steps,
            Steps {
                active_set: 201,
                ..Steps::default()
            }
        );
    }

    #[test]
    fn a_variable_that_blocks_at_once_after_its_release_is_refused_until_x_moves() {
        let segments = [
            Segments::new(0.0, 1.0, 0.0, 0.0),
            Segments::new(0.0, 1.0, 0.0, 0.0),
        ];
        let blocked = |i: usize, side: Side, step: f64, released: Option<usize>| {
            let mut x = dvector![0.25, 0.5];
            let mut state = [State::Free(0), State::Free(0)];
            // The first variable was refused earlier.
            let mut refused = [true, false];
            block(
                &mut x,
                &mut state,
                &mut refused,
                (i, side),
                &segments,
                step,
                released,
            );
            (x[i], state[i], refused)
        };
        // Released and blocked without a step: back at its end and refused, as the first
        // variable still is.
        assert_eq!(
            blocked(1, Side::Lower, 0.0, Some(1)),
            (0.0, State::At(0), [true, true])
        );
        // Blocked without a step, but not the one just released.
        assert_eq!(
            blocked(1, Side::Upper, 0.0, Some(0)),
            (1.0, State::At(1), [true, false])
        );
        assert_eq!(
            blocked(1, Side::Upper, 0.0, None),
            (1.0, State::At(1), [true, false])
        );
        // After a step x has moved, and every refusal is lifted.
        assert_eq!(
            blocked(1, Side::Lower, 0.5, Some(1)),
            (0.0, State::At(0), [false, false])
        );
    }

    /// `½‖x‖² − cᵀx` with `c = (at + 1, 4, c₂)` over `x₀ + x₁ + x₂ = at + η` and
    /// `x₀ + 2x₁ = at`, with `x₁, x₂ ≥ 0`, from `(at, 0, 0)`: a start that meets the second
    /// constraint and misses the first by `η = 1e-9`, within what a solve takes for rounding.
    ///
    /// With `x₀` alone free the two constraints say the same of it, so the solve keeps the
    /// second, on which `x₀` stays where it is, and puts its multiplier there. That gives
    /// `x₁` a rate of 2 and `x₂` one of `c₂`. Released, `x₁` is in both constraints with
    /// `x₀`, and together they send it to `−η`: it blocks at once, without `x` moving.
    fn solve_from_a_start_off_by_rounding(at: f64, c2: f64) -> Result<DVector<f64>, CutupError> {
        let q = DMatrix::identity(3, 3);
        let c = dvector![at + 1.0, 4.0, c2];
        let e = dmatrix![1.0, 1.0; 1.0, 2.0; 1.0, 0.0];
        let b = dvector![at + 1e-9, at];
        let bounds = Bounds::new(
            dvector![f64::NEG_INFINITY, 0.0, 0.0],
            DVector::from_element(3, f64::INFINITY),
        );
        solve_bounded(&q, &c, &e, &b, &bounds, dvector![at, 0.0, 0.0])
    }

    #[test]
    fn a_refused_variable_is_released_again_once_x_has_moved() {
        // x₁ has the larger rate, is released first, blocks at once and is refused. The next
        // solve leaves x where it is, so x₁ stays refused and x₂, with a rate of 1, is released
        // instead. It takes up the η, which moves x, so x₁ is released again, and this time
        // has x₂ to move with: (−2, 1, 1) keeps both constraints, and the optimum is
        // (3 − η) / 6 along it from (at, 0, η).
        let eta = 1e-9;
        // From 1, the solve that leaves x where it is is measured against x₀. From the
        // origin there's nothing to measure it against, and no move is still no move.
        for at in [1.0, 0.0] {
            let x = solve_from_a_start_off_by_rounding(at, 1.0).unwrap();
            let along = (3.0 - eta) / 6.0;
            let expected = dvector![at - 2.0 * along, along, eta + along];
            assert_close(&x, &expected, 1e-12);
        }
    }

    #[test]
    fn a_refused_variable_that_would_still_lower_the_objective_is_not_converged() {
        // With c₂ = −1, x₂ belongs at 0 and nothing else moves x: x₁ would lower the
        // objective, and can't enter.
        assert_eq!(
            solve_from_a_start_off_by_rounding(1.0, -1.0),
            Err(CutupError::NotConverged)
        );
    }
}
