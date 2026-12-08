//! A turnover cap, met by searching for the multiplier that adds to every kink's slope.

use super::{Bounds, Kinks, Solved, solve_piecewise, sum_rounding};
use crate::CutupError;
use crate::solver::Steps;
use nalgebra::{DMatrix, DVector};

/// Solves [`solve_piecewise`]'s problem with the turnover `Σᵢ|xᵢ − aᵢ|` capped at `cap`, `a`
/// being the kinks' points. A multiplier `λ ≥ 0` on the cap adds `λ` to every slope, and the
/// turnover of the optimum with slopes `κ + λ` falls as `λ` grows, so [`search_multiplier`]
/// finds the `λ` that reaches the cap, each solve starting from the last solution within it.
/// That `λ` is the cap's multiplier, and the others are the ones the solve at it ended with.
/// Every solve's iterations count in `steps`.
///
/// The caller checks that some feasible `x` turns over at most `cap`. Then a large enough `λ`
/// reaches one: at the slopes `|Qa − c|` every variable that can stay at its kink does.
///
/// # Errors
///
/// Any error from [`solve_piecewise`] without the cap but [`CutupError::Unbounded`], which a
/// small `λ` only means is too small, or [`CutupError::NotConverged`] if no `λ` the solver can
/// handle, up to 2¹⁰⁰⁰ times that, reaches the cap.
pub(super) fn solve_turnover_capped(
    (q, c, e, b): (&DMatrix<f64>, &DVector<f64>, &DMatrix<f64>, &DVector<f64>),
    bounds: &Bounds,
    (kinks, cap): (&Kinks, f64),
    start: DVector<f64>,
    steps: &mut Steps,
) -> Result<Solved, CutupError> {
    let turnover = |x: &DVector<f64>| (x - &kinks.at).abs().sum();
    // The optimum with every slope raised by `extra`, and its turnover. An objective with no
    // minimum runs the weights off without limit, past any cap, so it turns over infinitely.
    let solve = |extra: f64, start: DVector<f64>| {
        let raised = Kinks {
            at: kinks.at.clone(),
            slopes: kinks.slopes.add_scalar(extra),
        };
        match solve_piecewise((q, c, e, b), bounds, &raised, start, steps) {
            Ok(solved) => Ok((turnover(&solved.x), Some(solved))),
            Err(CutupError::Unbounded) => Ok((f64::INFINITY, None)),
            Err(error) => Err(error),
        }
    };
    let Found {
        mut solved,
        multiplier,
        ..
    } = search_multiplier(
        solve,
        // Summing the turnover rounds by a few ulps of the largest weight, so within that of
        // the cap counts as at it.
        (cap, |x: &DVector<f64>| {
            sum_rounding(x.len(), x.amax().max(1.0))
        }),
        kink_multiplier(q, c, kinks),
        start,
    )?;
    solved.multipliers.turnover = Some(multiplier);
    Ok(solved)
}

/// The slope `max |Qa − c|` at which every variable that can stay at its kink `a` does, where
/// [`solve_turnover_capped`]'s search starts, or 1 if that's 0.
pub(super) fn kink_multiplier(q: &DMatrix<f64>, c: &DVector<f64>, kinks: &Kinks) -> f64 {
    let pull = (q * &kinks.at - c).amax();
    if pull > 0.0 { pull } else { 1.0 }
}

/// What [`search_multiplier`] ends with.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Found {
    /// The solution, within the limit.
    pub(crate) solved: Solved,
    /// Its multiplier.
    pub(crate) multiplier: f64,
    /// Where the search ended short of the limit with no multiplier left to try, the solution
    /// past the limit at the multiplier next below, with that multiplier, if the objective
    /// has a minimum there.
    pub(crate) past: Option<(Solved, f64)>,
}

/// Finds the multiplier `λ ≥ 0` of a constraint `g(x) ≤ limit` on a convex problem whose
/// other constraints `solve(λ, start)` handles, returning the solution there and that `λ`.
/// `solve` returns the optimum of the objective plus `λg`, starting from `start`, with its
/// `g`, or `(∞, None)` if that objective has no minimum. `g` at the optimum falls as `λ`
/// grows.
///
/// If `λ = 0` already meets the limit, within `slack` of the solution, that's the answer.
/// Otherwise `λ` is bracketed by doubling from `first`, and then found by alternating secant
/// and bisection steps, each solve starting from the last solution within the limit. When `g`
/// is piecewise linear in `λ`, as it is with the active set fixed, once both ends of the
/// bracket share an active set the secant step lands on the limit, and the search stops there.
///
/// The search can end with no `λ` left to try between a solution short of the limit and one
/// past it: `g` jumps there, as it does where the objective has no curvature along the way
/// from one to the other. It then returns the one short of the limit, and the one
/// [past](Found::past) it too, for the caller to [meet] the limit between them if the
/// first is too far short. The point between two optima at one `λ` is an optimum at it. A
/// solve that an objective with no minimum ends far off isn't one, and the caller knows
/// whether its problem has those.
///
/// # Errors
///
/// Any error from `solve` at `λ = 0`. At a larger `λ`, [`CutupError::Unbounded`] from `solve`,
/// and [`CutupError::NotConverged`] for any other error, or if no `λ` up to 2¹⁰⁰⁰ times `first`
/// meets the limit.
pub(crate) fn search_multiplier(
    mut solve: impl FnMut(f64, DVector<f64>) -> Result<(f64, Option<Solved>), CutupError>,
    (limit, slack): (f64, impl Fn(&DVector<f64>) -> f64),
    first: f64,
    start: DVector<f64>,
) -> Result<Found, CutupError> {
    let (mut low_value, unconstrained) = solve(0.0, start.clone())?;
    if let Some(solved) = unconstrained
        .as_ref()
        .filter(|solved| low_value <= limit + slack(&solved.x))
    {
        return Ok(Found {
            solved: solved.clone(),
            multiplier: 0.0,
            past: None,
        });
    }
    // The problem itself solved at λ = 0, so a failure only at a larger λ, while bracketing it
    // or narrowing it down, is its arithmetic breaking down short of the limit: no λ the solver
    // can handle reaches it. Unless the objective has no minimum, which no larger λ changes.
    let past_zero = |error: CutupError| match error {
        CutupError::Unbounded => error,
        _ => CutupError::NotConverged,
    };
    let mut low = 0.0;
    // The solution at `low`, the last one past the limit, if the objective has a minimum there.
    let mut past = unconstrained;
    let mut warm = past.as_ref().map_or(start, |solved| solved.x.clone());
    let mut high = first;
    // The best is the last solution within the limit, which is always the one at `high`.
    let (mut high_value, mut best) = loop {
        let solved = solve(high, warm.clone()).map_err(past_zero)?;
        match solved {
            (value, Some(solved)) if value <= limit + slack(&solved.x) => break (value, solved),
            (value, solved) => {
                (low, low_value) = (high, value);
                if let Some(solved) = &solved {
                    warm = solved.x.clone();
                }
                past = solved;
            }
        }
        if high > f64::MAX / 2.0 {
            return Err(CutupError::NotConverged);
        }
        high *= 2.0;
    };

    for step in 0.. {
        if high_value >= limit - slack(&best.x) {
            past = None;
            break;
        }
        let secant = low + (low_value - limit) / (low_value - high_value) * (high - low);
        let middle = if step % 2 == 0 && secant > low && secant < high {
            secant
        } else {
            low + (high - low) / 2.0
        };
        if middle <= low || middle >= high {
            // No multiplier is left between a solution short of the limit and one past it.
            break;
        }
        match solve(middle, best.x.clone()).map_err(past_zero)? {
            (value, Some(solved)) if value <= limit + slack(&solved.x) => {
                (high, high_value, best) = (middle, value, solved);
            }
            (value, solved) => (low, low_value, past) = (middle, value, solved),
        }
    }
    Ok(Found {
        solved: best,
        multiplier: high,
        past: past.map(|past| (past, low)),
    })
}

/// The point where `measure` meets `limit` between two solutions a multiplier apart: on the
/// way from `past`, where it's beyond the limit, to `within`, where it's short of it. The two
/// are optima at what is, to rounding, one multiplier, so every point between them is one too,
/// by the same multipliers, and the first of those points within the limit is the constrained
/// optimum. It's returned with `past`'s multipliers.
///
/// `measure` is convex along the way, so it's past the limit up to one point and within it
/// from there on. That point is bisected for, down to two neighbouring steps, in steps from
/// `past`. Where rounding has ended a solve with no minimum far off, `within` is that one,
/// the point is by `past`, and steps from `within` would be too coarse to place it. That's
/// also why the multipliers are `past`'s: a solution far off has them as coarse as it is.
pub(crate) fn meet(
    within: &DVector<f64>,
    past: &Solved,
    limit: f64,
    measure: &dyn Fn(&DVector<f64>) -> f64,
) -> Solved {
    let at = |step: f64| past.x.zip_map(within, |from, to| between(from, to, step));
    // Past the limit at `out`, and within it at `reached`.
    let (mut out, mut reached) = (0.0, 1.0);
    loop {
        let middle = out + (reached - out) / 2.0;
        if middle <= out || middle >= reached {
            break;
        }
        if measure(&at(middle)) <= limit {
            reached = middle;
        } else {
            out = middle;
        }
    }
    Solved {
        x: at(reached),
        multipliers: past.multipliers.clone(),
    }
}

/// The value `step` of the way from `from` to `to`: `from` at 0 and `to` at 1, exactly, and
/// never outside the two. Rounding alone could leave it an ulp outside them, which for two
/// weights at the same bound, or at the same point, is off it.
pub(super) fn between(from: f64, to: f64, step: f64) -> f64 {
    let value = from * (1.0 - step) + to * step;
    value.max(from.min(to)).min(from.max(to))
}
