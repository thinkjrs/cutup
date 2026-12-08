//! A turnover cap, met by searching for the multiplier that adds to every kink's slope.

use super::{Bounds, Kinks, Multipliers, Solved, solve_piecewise, sum_rounding};
use crate::CutupError;
use crate::kkt::TOLERANCE;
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
/// Where the objective has no curvature along a trade, a small `λ` leaves it no minimum: the
/// trade is worth making without limit. The solver can end such a solve far off, at a point
/// only rounding makes a minimum, and a solve started from there can end there too, at a
/// `λ` whose optimum is within the cap. The search then closes on that `λ` from above and
/// [stalls](stalled) short of the cap, above the `λ` that reaches it. So a search that
/// stalls is run again with every variable [within reach](within_reach) of its point, which
/// leaves the optimum where it is and gives every `λ` a minimum. The turnover still jumps
/// there, from short of the cap to past it between two `λ` with none between them, and the
/// answer is where it [meets](meet) the cap between the two solutions, [solved for
/// again](settled) with the turnover held there.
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
    // Summing the turnover rounds by a few ulps of the largest weight, so within that of the
    // cap counts as at it.
    let slack = |x: &DVector<f64>| sum_rounding(x.len(), x.amax().max(1.0));
    let first = kink_multiplier(q, c, kinks);
    // The search within `bounds`.
    let mut search = |bounds: &Bounds, start: DVector<f64>| {
        // The optimum with every slope raised by `extra`, and its turnover. An objective with
        // no minimum runs the weights off without limit, past any cap, so it turns over
        // infinitely.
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
        search_multiplier(solve, (cap, &slack), first, start)
    };
    let Found {
        mut solved,
        mut multiplier,
        ..
    } = search(bounds, start)?;
    if stalled(turnover(&solved.x), cap, (multiplier, first)) {
        let near = within_reach(bounds, &kinks.at, cap);
        // If that search fails, the solution short of the cap stands.
        if let Ok(found) = search(&near, solved.x.clone()) {
            (solved, multiplier) = match found.past {
                Some((past, below)) => {
                    let met = meet(&found.solved.x, &past, cap, &turnover);
                    // If the solve with the turnover held fails, or ends past the cap, the
                    // point between the two stands.
                    settled((q, c, e, b), bounds, (kinks, below), &met.x, steps)
                        .filter(|(again, _)| turnover(&again.x) <= cap + slack(&again.x))
                        .unwrap_or((met, below))
                }
                None => (found.solved, found.multiplier),
            };
        }
    }
    solved.multipliers.turnover = Some(multiplier);
    Ok(solved)
}

/// The optimum with the turnover held where it is at `met`, a point at the cap between two
/// solutions, and the cap's multiplier there, or `None` if the solve for it fails.
///
/// Between two solutions the weights are right to the solver's tolerance for what's worth
/// a step, and neither solution's multipliers are quite that point's: the `multiplier` the
/// search ended at is off by as much. On each variable's [side](sides) of its point the
/// turnover is a sum, `Σᵢ sᵢ(xᵢ − aᵢ)`, and held where it is by an equality beside the others
/// it leaves a problem the solver solves outright from `met`: the same point to that
/// tolerance, with its multipliers. The equality's own is what the cap's was off by.
pub(super) fn settled(
    (q, c, e, b): (&DMatrix<f64>, &DVector<f64>, &DMatrix<f64>, &DVector<f64>),
    bounds: &Bounds,
    (kinks, multiplier): (&Kinks, f64),
    met: &DVector<f64>,
    steps: &mut Steps,
) -> Option<(Solved, f64)> {
    let sides = sides(met, &kinks.at);
    let held = e.ncols();
    let mut with_turnover = e.clone().insert_column(held, 0.0);
    with_turnover.set_column(held, &sides);
    let levels = b.clone().insert_row(held, sides.dot(met));
    let raised = Kinks {
        at: kinks.at.clone(),
        slopes: kinks.slopes.add_scalar(multiplier),
    };
    let problem = (q, c, &with_turnover, &levels);
    let Solved { x, multipliers } =
        solve_piecewise(problem, bounds, &raised, met.clone(), steps).ok()?;
    let off = multipliers.equalities[held];
    let multipliers = Multipliers {
        equalities: multipliers.equalities.remove_row(held),
        ..multipliers
    };
    Some((Solved { x, multipliers }, multiplier - off))
}

/// Which side of its point in `at` each variable of `x` is on: 1 above it, −1 below it, and
/// 0 at it, where the variable adds nothing to the turnover.
pub(crate) fn sides(x: &DVector<f64>, at: &DVector<f64>) -> DVector<f64> {
    x.zip_map(at, |x, at| {
        if x > at {
            1.0
        } else if x < at {
            -1.0
        } else {
            0.0
        }
    })
}

/// Whether a search ended with the `turnover` short of the `cap`, by more than the billionth
/// of it that a report still reads as at the cap, and with a `multiplier` that is one, next
/// to its `scale`. A search that ends within that of the cap has met it. And with a
/// multiplier that's none, the cap isn't what holds the turnover short of it: the solution
/// is as good as any that turns over more.
pub(super) fn stalled(turnover: f64, cap: f64, (multiplier, scale): (f64, f64)) -> bool {
    turnover < cap * (1.0 - TOLERANCE) && multiplier > TOLERANCE * scale
}

/// `bounds` with every variable also within twice `cap` of its point in `at`. A turnover
/// within the cap leaves each variable within the cap of its point, so these bounds rule out
/// no such solution, and none is at them. With them the objective has a minimum whatever the
/// multiplier, at a turnover that can be past the cap.
pub(super) fn within_reach(bounds: &Bounds, at: &DVector<f64>, cap: f64) -> Bounds {
    let reach = cap + cap;
    Bounds {
        lower: bounds.lower.zip_map(at, |lower, at| lower.max(at - reach)),
        upper: bounds.upper.zip_map(at, |upper, at| upper.min(at + reach)),
        rows: bounds.rows.clone(),
    }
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
