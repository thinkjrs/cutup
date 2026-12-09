//! The optimality conditions of a problem's solution, and the tolerance they're held to: one
//! check for every solver's results, which a report's residuals come from.
//!
//! The problem is the [problem form](crate::problem)'s without a barrier, `minimize
//! ½xᵀQx + cᵀx + Σᵢ κᵢ|xᵢ − aᵢ|` subject to `Eᵀx = b`, `lᵣ ≤ Aᵀx ≤ uᵣ`, `l ≤ x ≤ u` and
//! `Σᵢ |xᵢ − aᵢ| ≤ τ`. `x` is optimal when it's feasible and multipliers `λ` for the
//! equalities, `μ` for the rows, `ν` for the bounds and `θ` for the turnover cap satisfy
//!
//! - **stationarity:** `Qx + c + (κ + θ)s = Eλ + Aμ + ν`, where `sᵢ` is the slope of
//!   `|xᵢ − aᵢ|`: −1 below `aᵢ`, 1 above it, and any value between them at it;
//! - **dual feasibility:** `μᵣ ≥ 0` for a row at its lower limit and `≤ 0` at its upper, and
//!   the same for `νᵢ` and the bounds, with either sign where both limits are equal, and
//!   `θ ≥ 0`;
//! - **complementary slackness:** `μᵣ = 0` for a row between its limits, `νᵢ = 0` for a
//!   variable between its bounds, and `θ = 0` for a turnover below its cap.
//!
//! Each condition's residual is measured against the size of the terms it's a difference of,
//! so that the same tolerance, [`TOLERANCE`], holds for problems of any scale.
//!
//! A constraint counts as holding within that tolerance, and only one that holds gets a
//! multiplier. So a multiplier where a constraint doesn't hold shows as a residual of
//! stationarity, and complementary slackness measures only what's left: a multiplier times
//! the slack its constraint holds within.
//!
//! The bounds' multipliers aren't given: `νᵢ` is what the others leave of the slope. At a
//! kink that's a range of values, as `sᵢ` is, and `νᵢ` is the one nearest 0.

use crate::problem::{Constraints, Multipliers, Objective, Problem};
use crate::report::Kkt;
use nalgebra::{DMatrix, DVector};

pub(crate) use crate::report::TOLERANCE;

/// Where a problem's constraints stand at a point, by a solver's multipliers: the residuals of
/// its optimality conditions, which of its constraints hold, and the multiplier that's left
/// for each bound that does.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Standing {
    /// The residuals.
    pub(crate) kkt: Kkt,
    /// For each variable held at a bound, which bound, and its multiplier `ν`: what the other
    /// multipliers leave of the slope, and at a kink the value nearest 0 of what they can.
    pub(crate) bounds: Vec<Option<(Held, f64)>>,
    /// The limit each row holds at, if either. Only a row that holds has its multiplier.
    pub(crate) rows: Vec<Option<Held>>,
    /// Whether the turnover is at its cap, where alone the cap's multiplier counts.
    pub(crate) capped: bool,
    /// Whether each variable is free to move either way: held at no bound, and not at a kink
    /// that has a slope or, under a cap that holds, turnover to add.
    pub(crate) free: Vec<bool>,
}

/// The residuals of `problem`'s optimality conditions at `x`, by the `multipliers` a solver
/// ended with: [`standing`]'s.
#[cfg(test)]
pub(crate) fn residuals(problem: &Problem, x: &DVector<f64>, multipliers: &Multipliers) -> Kkt {
    standing(problem, x, multipliers).kkt
}

/// Where `problem`'s constraints stand at `x`, by the `multipliers` a solver ended with: one
/// for each equality and each row, and the cap's where there's a cap. The problem has no
/// barrier.
///
/// A number that isn't one, in `x` or in a multiplier, leaves a residual that isn't finite,
/// which is never within the tolerance.
pub(crate) fn standing(problem: &Problem, x: &DVector<f64>, multipliers: &Multipliers) -> Standing {
    standing_among(problem, x, multipliers, None)
}

/// [`standing`], for a linear cost each of whose entries is itself a sum, of `terms` in
/// size. Where that sum cancels, as a hedge's scenarios do, the cost is far less than its
/// terms, or nothing but their rounding, and the slope is measured against the terms: the
/// cost is no size to measure its own rounding against.
pub(crate) fn standing_among(
    problem: &Problem,
    x: &DVector<f64>,
    multipliers: &Multipliers,
    terms: Option<&DVector<f64>>,
) -> Standing {
    let Objective {
        quadratic,
        linear,
        kinks,
        barrier,
    } = &problem.objective;
    debug_assert!(
        barrier.is_none(),
        "the conditions are those of a problem without a barrier"
    );
    let Constraints {
        lower,
        upper,
        equalities,
        rows,
        turnover,
    } = &problem.constraints;
    debug_assert_eq!(
        (multipliers.equalities.len(), multipliers.rows.len()),
        (equalities.e.ncols(), rows.a.ncols()),
        "a multiplier for each equality and each row"
    );
    let n = x.len();
    let x_abs = x.abs();
    let x_size = x.amax().max(f64::MIN_POSITIVE);

    // Primal feasibility: each equality and row against the terms it sums and its
    // coefficients times the largest variable, since every variable carries rounding of that
    // size, and each bound against the larger of it and the largest variable.
    let (e, b) = (&equalities.e, &equalities.b);
    let equality_values = e.tr_mul(x);
    let equality_sizes = sizes(e, &x_abs, x_size) + b.abs();
    let mut primal = 0.0;
    for j in 0..b.len() {
        let miss = relative(equality_values[j] - b[j], equality_sizes[j]);
        primal = worst(primal, miss);
    }
    let row_values = rows.a.tr_mul(x);
    let row_sizes = sizes(&rows.a, &x_abs, x_size);
    for r in 0..row_values.len() {
        let below = above(rows.lower[r] - row_values[r]);
        let over = above(row_values[r] - rows.upper[r]);
        primal = worst(primal, relative(worst(below, over), row_sizes[r]));
    }
    for i in 0..n {
        let below = relative(above(lower[i] - x[i]), lower[i].abs().max(x_size));
        let over = relative(above(x[i] - upper[i]), upper[i].abs().max(x_size));
        primal = worst(primal, worst(below, over));
    }
    // The turnover against its cap, whose terms are every variable and every point it's
    // measured from. Like a row's, the cap's multiplier counts only where the cap holds.
    let mut theta = 0.0;
    let mut cap_slack = 0.0;
    let mut capped = false;
    if let (Some(cap), Some(kinks)) = (turnover, kinks) {
        let total = (x - &kinks.at).abs().sum();
        let size = x_abs.sum() + kinks.at.abs().sum() + cap.abs();
        primal = worst(primal, relative(above(total - cap), size));
        if held(total, (f64::NEG_INFINITY, *cap), size).is_some() {
            theta = multipliers.turnover.unwrap_or(0.0);
            cap_slack = relative(total - cap, size);
            capped = true;
        }
    }

    // Which bounds and rows hold. Only those have a multiplier: one given for a row that
    // doesn't hold is left out, and shows as a residual of stationarity.
    let bound_side = bound_sides((lower, upper), x, x_size);
    let row_side: Vec<Option<Held>> = (0..row_values.len())
        .map(|r| held(row_values[r], (rows.lower[r], rows.upper[r]), row_sizes[r]))
        .collect();
    let lambda = &multipliers.equalities;
    let mu = DVector::from_fn(row_side.len(), |r, _| match row_side[r] {
        Some(_) => multipliers.rows[r],
        None => 0.0,
    });

    // The slope of the smooth terms, and what the multipliers push against it. Rounding in
    // the multipliers reaches every component, so each is measured against the slope's
    // largest terms, not its own.
    let linear_terms = terms.cloned().unwrap_or_else(|| linear.abs());
    let (smooth, smooth_terms) = match quadratic {
        Some(q) => (q * x + linear, q.abs() * &x_abs + linear_terms),
        None => (linear.clone(), linear_terms),
    };
    let pushed = e * lambda + &rows.a * &mu;
    let pushed_terms = e.abs() * lambda.abs() + rows.a.abs() * mu.abs();
    // Each variable's kink: its point, and its slope with the cap's multiplier on it. Never
    // a negative slope: a multiplier of the wrong sign that would make one counts as no cost
    // here, and shows as a residual of dual feasibility below.
    let kink = |i: usize| {
        kinks
            .as_ref()
            .map(|kinks| (kinks.at[i], (kinks.slopes[i] + theta).max(0.0)))
    };
    let slope_size = (0..n)
        .map(|i| smooth_terms[i] + pushed_terms[i] + kink(i).map_or(0.0, |(_, slope)| slope))
        .fold(0.0, f64::max);

    let mut stationarity = 0.0;
    let mut dual = 0.0;
    let mut complementarity = 0.0;
    let mut bounds = Vec::with_capacity(n);
    let mut free = Vec::with_capacity(n);
    for i in 0..n {
        // What's left of the slope for the bound's multiplier: one value away from a kink,
        // above it or below, and at it every value the kink's slope allows.
        let left = smooth[i] - pushed[i];
        let range = match kink(i) {
            Some((at, slope)) if is_at(x[i], at, x_size) => (left - slope, left + slope),
            Some((at, slope)) => {
                let one = left + slope.copysign(x[i] - at);
                (one, one)
            }
            None => (left, left),
        };
        let multiplier = nearest_zero(range);
        let nu = relative(multiplier, slope_size);
        match bound_side[i] {
            None => stationarity = worst(stationarity, nu),
            Some(side) => {
                dual = worst(dual, relative(wrong_sign(side, range), slope_size));
                let limit = match side {
                    Held::Upper => upper[i],
                    Held::Lower | Held::Both => lower[i],
                };
                let slack = relative(x[i] - limit, limit.abs().max(x_size));
                complementarity = worst(complementarity, nu * slack);
            }
        }
        bounds.push(bound_side[i].map(|side| (side, multiplier)));
        // At its kink a variable stays for a slope either way, or, with the turnover at its
        // cap, because leaving adds to it.
        let stays = matches!(
            kink(i),
            Some((at, slope)) if is_at(x[i], at, x_size) && (slope > 0.0 || capped)
        );
        free.push(bound_side[i].is_none() && !stays);
    }
    // A row's multiplier reaches the slope through its coefficients.
    for r in 0..row_side.len() {
        let Some(side) = row_side[r] else {
            continue;
        };
        let pull = mu[r] * rows.a.column(r).amax();
        dual = worst(dual, relative(wrong_sign(side, (pull, pull)), slope_size));
        let limit = match side {
            Held::Upper => rows.upper[r],
            Held::Lower | Held::Both => rows.lower[r],
        };
        let slack = relative(row_values[r] - limit, row_sizes[r]);
        complementarity = worst(complementarity, relative(pull, slope_size) * slack);
    }
    // The cap's multiplier is a cost on the turnover, so it's never negative, as a
    // multiplier at a lower limit never is.
    dual = worst(
        dual,
        relative(wrong_sign(Held::Lower, (theta, theta)), slope_size),
    );
    complementarity = worst(complementarity, relative(theta, slope_size) * cap_slack);

    Standing {
        kkt: Kkt {
            primal,
            stationarity,
            dual,
            complementarity,
        },
        bounds,
        rows: row_side,
        capped,
        free,
    }
}

/// Which of its limits a constraint holds at: its lower one, its upper one, or both where
/// they're equal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Held {
    Lower,
    Upper,
    Both,
}

/// Where `value` is against `lower` and `upper`, within [`TOLERANCE`] of `size`.
fn held(value: f64, (lower, upper): (f64, f64), size: f64) -> Option<Held> {
    let near = |limit: f64| limit.is_finite() && (value - limit).abs() <= TOLERANCE * size;
    match (near(lower), near(upper)) {
        (true, true) => Some(Held::Both),
        (true, false) => Some(Held::Lower),
        (false, true) => Some(Held::Upper),
        (false, false) => None,
    }
}

/// The side of its bounds each variable is held at, if either, each within the tolerance of
/// the larger of its nearer bound and the largest variable.
fn bound_sides(
    (lower, upper): (&DVector<f64>, &DVector<f64>),
    x: &DVector<f64>,
    x_size: f64,
) -> Vec<Option<Held>> {
    (0..x.len())
        .map(|i| {
            let size = lower[i].abs().min(upper[i].abs()).max(x_size);
            held(x[i], (lower[i], upper[i]), size)
        })
        .collect()
}

/// `kkt` with a floor the problem form has no row for, `value ≥ floor`, each measured against
/// `size`, the terms `value` sums. What the value is short of the floor by is a constraint's
/// violation. And where the floor has a multiplier above 0, as `pushed` says, what the value
/// is past it by is that multiplier's slack, counted in full: the multiplier's terms are
/// among the problem's own, which nothing here measures it against.
pub(crate) fn with_floor(kkt: Kkt, (value, floor): (f64, f64), size: f64, pushed: bool) -> Kkt {
    let short = relative(above(floor - value), size);
    let slack = if pushed {
        relative(value - floor, size)
    } else {
        0.0
    };
    Kkt {
        primal: worst(kkt.primal, short),
        complementarity: worst(kkt.complementarity, slack),
        ..kkt
    }
}

/// A worst case's support at a point: the weighting of its scenarios that a solver ended
/// with, and what it makes there against the worst case itself.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Support<'a> {
    /// The weight of each scenario.
    pub(crate) weighting: &'a [f64],
    /// The bounds each weight lies within.
    pub(crate) within: (f64, f64),
    /// Whether the weights sum to 1.
    pub(crate) summing: bool,
    /// The worst case at the point: the most any weighting makes there.
    pub(crate) value: f64,
    /// What this weighting makes there.
    pub(crate) linear: f64,
    /// The size of the terms `linear` sums, and of `value`.
    pub(crate) size: f64,
}

/// `kkt` with the conditions of a worst case's `support`, which the problem form has no rows
/// for: the problem is the weighting's own, linear, and optimal for the worst case only if
/// the weighting supports it.
///
/// - What the weighting's sum is off 1 by, against its weights and 1, is stationarity's: it's
///   the condition of the worst case's own variable, which the weights sum against.
/// - How far a weight is outside its bounds, against the larger of them, is the dual's, as
///   a multiplier of the wrong sign is: the weights are the multipliers of the scenarios'
///   rows. So is what the weighting makes above the worst case, which no weighting can.
/// - What it makes short of the worst case is complementary slackness's: the sum of each
///   scenario's weight times how far it is from the worst.
pub(crate) fn with_support(kkt: Kkt, support: &Support<'_>) -> Kkt {
    let (low, high) = support.within;
    let outside = support
        .weighting
        .iter()
        .map(|&z| worst(above(low - z), above(z - high)))
        .fold(0.0, worst);
    let unsummed = if support.summing {
        let total: f64 = support.weighting.iter().sum();
        let terms: f64 = support.weighting.iter().map(|z| z.abs()).sum();
        relative(total - 1.0, terms.max(1.0))
    } else {
        0.0
    };
    let (value, linear, size) = (support.value, support.linear, support.size);
    let over = relative(above(linear - value), size);
    let wrong = worst(relative(outside, low.abs().max(high.abs())), over);
    Kkt {
        stationarity: worst(kkt.stationarity, unsummed),
        dual: worst(kkt.dual, wrong),
        complementarity: worst(kkt.complementarity, relative(above(value - linear), size)),
        ..kkt
    }
}

/// Whether `value` is at `limit`, within [`TOLERANCE`] of `size`.
pub(crate) fn at_limit(value: f64, limit: f64, size: f64) -> bool {
    held(value, (limit, limit), size).is_some()
}

/// Whether `x` is at the point `at`, within the tolerance of the larger of it and the largest
/// variable.
fn is_at(x: f64, at: f64, x_size: f64) -> bool {
    held(x, (at, at), at.abs().max(x_size)).is_some()
}

/// The size of each column's sum at `x`: its terms, `Σᵢ |mᵢⱼxᵢ|`, and its largest coefficient
/// times the largest variable.
fn sizes(m: &DMatrix<f64>, x_abs: &DVector<f64>, x_size: f64) -> DVector<f64> {
    DVector::from_fn(m.ncols(), |j, _| {
        m.column(j).abs().dot(x_abs) + m.column(j).amax() * x_size
    })
}

/// `|value|` relative to `size`: `0` when the value is, and infinity when only the size is.
fn relative(value: f64, size: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else if size == 0.0 {
        f64::INFINITY
    } else {
        value.abs() / size
    }
}

/// The larger of two residuals, the first of two that are equal, or NaN if either is: one
/// that isn't a number never passes for none.
fn worst(a: f64, b: f64) -> f64 {
    if a < b || b.is_nan() { b } else { a }
}

/// The value nearest 0 from `low` to `high`, or NaN if either is.
fn nearest_zero((low, high): (f64, f64)) -> f64 {
    if low.is_nan() || high.is_nan() {
        f64::NAN
    } else {
        0.0_f64.clamp(low, high)
    }
}

/// The part of `value` above 0, or NaN if it is.
fn above(value: f64) -> f64 {
    nearest_zero((value, f64::INFINITY))
}

/// How far the values of `range` are from the sign a multiplier has at `side`: none negative
/// at a lower limit, none positive at an upper one, and either sign where the two are equal.
fn wrong_sign(side: Held, (low, high): (f64, f64)) -> f64 {
    match side {
        Held::Lower => nearest_zero((f64::NEG_INFINITY, high)),
        Held::Upper => nearest_zero((low, f64::INFINITY)),
        Held::Both => 0.0,
    }
}

/// [`residuals`] by the multipliers that fit `problem`'s conditions at `x` best, [`fit`]'s,
/// for a point no solver's multipliers came with.
#[cfg(test)]
pub(crate) fn fitted(problem: &Problem, x: &DVector<f64>) -> Kkt {
    residuals(problem, x, &fit(problem, x))
}

/// The multipliers `λ` of the equalities and `μ` of the rows that hold that best fit the
/// stationarity of the variables between their bounds, by least squares, for a problem
/// without kinks or a cap. Where those don't determine a multiplier, as when every variable
/// is at a bound and only the budget's `λ` is left, the one equality left takes the middle
/// of the values that give every held variable's multiplier its right sign.
#[cfg(test)]
fn fit(problem: &Problem, x: &DVector<f64>) -> Multipliers {
    let objective = &problem.objective;
    let Constraints {
        lower,
        upper,
        equalities,
        rows,
        turnover,
    } = &problem.constraints;
    assert!(
        objective.kinks.is_none() && turnover.is_none(),
        "kinks and a cap are checked by a solver's multipliers"
    );
    let (e, a) = (&equalities.e, &rows.a);
    let x_size = x.amax().max(f64::MIN_POSITIVE);
    let gradient = match &objective.quadratic {
        Some(q) => q * x + &objective.linear,
        None => objective.linear.clone(),
    };
    let bound_side = bound_sides((lower, upper), x, x_size);
    let free: Vec<usize> = (0..x.len()).filter(|&i| bound_side[i].is_none()).collect();
    let row_values = a.tr_mul(x);
    let row_sizes = sizes(a, &x.abs(), x_size);
    let active_rows: Vec<usize> = (0..row_values.len())
        .filter(|&r| held(row_values[r], (rows.lower[r], rows.upper[r]), row_sizes[r]).is_some())
        .collect();

    let (k, r) = (e.ncols(), active_rows.len());
    let columns = DMatrix::from_fn(gradient.len(), k + r, |i, j| {
        if j < k {
            e[(i, j)]
        } else {
            a[(i, active_rows[j - k])]
        }
    });
    let system = columns.select_rows(&free);
    let rhs = gradient.select_rows(&free);
    let unknowns = if free.is_empty() || k + r == 0 {
        DVector::zeros(k + r)
    } else {
        system
            .clone()
            .svd(true, true)
            .solve(&rhs, 1e-12 * system.amax())
            .unwrap_or_else(|_| DVector::zeros(k + r))
    };
    let mut lambda = unknowns.rows(0, k).into_owned();
    // An equality the free variables don't touch is left to the held ones' signs.
    let determined = |j: usize| free.iter().any(|&i| columns[(i, j)] != 0.0);
    if k == 1 && r == 0 && !determined(0) {
        let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
        for (i, side) in bound_side.iter().enumerate() {
            let coefficient = e[(i, 0)];
            if coefficient == 0.0 {
                continue;
            }
            // νᵢ = gᵢ − eᵢλ must be ≥ 0 at a lower bound and ≤ 0 at an upper one.
            let at = gradient[i] / coefficient;
            match (side, coefficient > 0.0) {
                (Some(Held::Lower), true) | (Some(Held::Upper), false) => high = high.min(at),
                (Some(Held::Upper), true) | (Some(Held::Lower), false) => low = low.max(at),
                _ => {}
            }
        }
        lambda[0] = match (low.is_finite(), high.is_finite()) {
            (true, true) => 0.5 * (low + high),
            (true, false) => low,
            (false, true) => high,
            (false, false) => 0.0,
        };
    }
    let mut mu = DVector::zeros(row_values.len());
    for (position, &row) in active_rows.iter().enumerate() {
        mu[row] = unknowns[k + position];
    }
    Multipliers {
        equalities: lambda,
        rows: mu,
        turnover: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp;
    use crate::problem::{Equalities, Kinks, Origin, Rows};
    use nalgebra::{dmatrix, dvector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn a_cost_that_s_a_sum_is_measured_against_its_terms() {
        // A cost of 2⁻⁶⁰ on each of two variables that share a budget, where each is what's
        // left of terms of 1 and of 4: with nothing pushing back, the first is all of its
        // slope, and a part in 4·2⁶⁰ of the largest of the terms.
        let tiny = 2f64.powi(-60);
        let constraints = Constraints {
            equalities: Equalities {
                e: DMatrix::from_element(2, 1, 1.0),
                b: dvector![1.0],
                origins: vec![Origin::Budget],
            },
            ..Constraints::bounds(dvector![0.0, 0.0], dvector![1.0, 1.0])
        };
        let problem = Problem::new(Objective::linear(dvector![tiny, tiny]), constraints);
        let x = dvector![0.5, 0.5];
        let none = Multipliers {
            equalities: dvector![0.0],
            rows: dvector![],
            turnover: None,
        };
        assert_eq!(standing(&problem, &x, &none).kkt.stationarity, 1.0);
        let terms = dvector![1.0, 4.0];
        let among = standing_among(&problem, &x, &none, Some(&terms));
        assert_eq!(among.kkt.stationarity, tiny / 4.0);
        // With a quadratic too, the terms stand in for the cost's among its own.
        let mut curved = problem.clone();
        curved.objective.quadratic = Some(DMatrix::identity(2, 2));
        let among = standing_among(&curved, &x, &none, Some(&terms));
        assert_eq!(among.kkt.stationarity, (0.5 + tiny) / 4.5);
        assert_eq!(standing(&curved, &x, &none).kkt.stationarity, 1.0);
    }

    #[test]
    fn a_support_s_conditions_each_have_their_residual() {
        let none = Kkt {
            primal: 0.0,
            stationarity: 0.0,
            dual: 0.0,
            complementarity: 0.0,
        };
        let support = Support {
            weighting: &[0.25, 0.75],
            within: (0.0, 1.0),
            summing: true,
            value: 2.0,
            linear: 2.0,
            size: 4.0,
        };
        assert_eq!(with_support(none, &support), none);
        // Each residual a problem already has stays, where it's the larger.
        let some = Kkt {
            primal: 0.5,
            stationarity: 0.9,
            dual: 0.8,
            complementarity: 0.7,
        };
        assert_eq!(with_support(some, &support), some);

        // A weighting that makes 2 of a worst case of 3, among terms of 4, is 1 short.
        let short = Support {
            value: 3.0,
            ..support
        };
        let complementarity = 0.25;
        assert_eq!(
            with_support(none, &short),
            Kkt {
                complementarity,
                ..none
            }
        );
        // One that makes 3 of a worst case of 2 is no weighting.
        let over = Support {
            linear: 3.0,
            ..support
        };
        assert_eq!(with_support(none, &over), Kkt { dual: 0.25, ..none });

        // A weight 1 above bounds of −2 and 4, or 1 below them, against the larger: 4.
        for (weighting, within) in [
            ([5.0, 0.0], (-2.0, 4.0)),
            ([-3.0, 0.0], (-2.0, 4.0)),
            ([3.0, 0.0], (-4.0, 2.0)),
            ([-5.0, 0.0], (-4.0, 2.0)),
        ] {
            let outside = Support {
                weighting: &weighting,
                within,
                summing: false,
                ..support
            };
            let kkt = with_support(none, &outside);
            assert_eq!(kkt, Kkt { dual: 0.25, ..none }, "{weighting:?}");
        }

        // Weights summing to 0.75 are 0.25 off, against 1, and weights of 2 and −0.5 are
        // 0.5 off, against their 2.5. Where they needn't sum to 1, neither is.
        for (weighting, stationarity) in [([0.5, 0.25], 0.25), ([2.0, -0.5], 0.2)] {
            let unsummed = Support {
                weighting: &weighting,
                within: (-1.0, 3.0),
                ..support
            };
            let kkt = with_support(none, &unsummed);
            assert_eq!(
                kkt,
                Kkt {
                    stationarity,
                    ..none
                }
            );
            let free = Support {
                summing: false,
                ..unsummed
            };
            assert_eq!(with_support(none, &free), none);
        }

        // What isn't a number isn't made out to be within anything.
        let unknown = Support {
            value: f64::NAN,
            ..support
        };
        let kkt = with_support(none, &unknown);
        assert!(kkt.dual.is_nan() && kkt.complementarity.is_nan(), "{kkt:?}");
    }

    const INF: f64 = f64::INFINITY;
    /// 2⁻³², about 2.3e-10: a distance within the tolerance of a size of 1, and one that sums
    /// and differences with the numbers below keep exactly.
    const TINY: f64 = 1.0 / 4_294_967_296.0;

    /// No multipliers, for a problem with bounds alone.
    fn none() -> Multipliers {
        Multipliers {
            equalities: DVector::zeros(0),
            rows: DVector::zeros(0),
            turnover: None,
        }
    }

    /// `½x² + cx` within `bounds`, alone, at `x`.
    fn alone(c: f64, bounds: (f64, f64), x: f64) -> Kkt {
        let objective = Objective::quadratic(dmatrix![1.0], dvector![c]);
        let constraints = Constraints::bounds(dvector![bounds.0], dvector![bounds.1]);
        residuals(&Problem::new(objective, constraints), &dvector![x], &none())
    }

    /// `½x² − 2x` on `[0, 1]`, alone.
    fn capped(x: f64) -> Kkt {
        alone(-2.0, (0.0, 1.0), x)
    }

    #[test]
    fn the_optimum_at_a_cap_meets_every_condition() {
        // At the cap, the gradient x − 2 = −1 pushes up against it: a multiplier with the
        // sign a cap's should have.
        assert!(capped(1.0).within_tolerance(), "{:?}", capped(1.0));
    }

    #[test]
    fn each_kind_of_failure_shows_in_its_own_residual() {
        // Between the bounds, the slope of −1.5 is left over, of terms of 0.5 and 2: not
        // stationary.
        let inside = capped(0.5);
        assert_eq!(inside.stationarity(), 0.6, "{inside:?}");
        assert_eq!((inside.primal(), inside.dual()), (0.0, 0.0), "{inside:?}");
        // At the floor, the slope of −2 pushes up, away from it: all of it the wrong sign for
        // a floor.
        let floor = capped(0.0);
        assert_eq!(
            (floor.dual(), floor.stationarity()),
            (1.0, 0.0),
            "{floor:?}"
        );
        // So is a slope of 3 that pushes down from a cap, of terms of 1 and 2.
        let cap = alone(2.0, (0.0, 1.0), 1.0);
        assert_eq!((cap.dual(), cap.stationarity()), (1.0, 0.0), "{cap:?}");
        // Past the cap by 0.5, at 1.5: infeasible.
        let past = capped(1.5);
        assert_eq!(past.primal(), 0.5 / 1.5, "{past:?}");
        // And below a floor of 2 by 1.5.
        let below = alone(0.0, (2.0, INF), 0.5);
        assert_eq!(below.primal(), 0.75, "{below:?}");
    }

    #[test]
    fn a_held_bound_has_the_multiplier_the_slope_leaves_it() {
        // ½x² − 2x on [0, 1], alone: at the cap the slope, −1, is the cap's multiplier, and
        // between the bounds none holds.
        let objective = Objective::quadratic(dmatrix![1.0], dvector![-2.0]);
        let constraints = Constraints::bounds(dvector![0.0], dvector![1.0]);
        let problem = Problem::new(objective, constraints);
        let at = |x: f64| standing(&problem, &dvector![x], &none());
        assert_eq!(at(1.0).bounds, [Some((Held::Upper, -1.0))]);
        assert_eq!(at(0.0).bounds, [Some((Held::Lower, -2.0))]);
        assert_eq!(at(0.5).bounds, [None]);
        assert!(at(1.0).rows.is_empty() && !at(1.0).capped);
        // And it's what the residuals come from.
        assert_eq!(at(1.0).kkt, residuals(&problem, &dvector![1.0], &none()));
    }

    #[test]
    fn a_variable_with_equal_bounds_takes_a_slope_of_either_sign() {
        for c in [-5.0, 5.0] {
            let fixed = alone(c, (1.0, 1.0), 1.0);
            assert!(fixed.within_tolerance(), "{c}: {fixed:?}");
        }
    }

    #[test]
    fn a_bound_held_within_the_tolerance_leaves_its_multiplier_times_the_slack() {
        // ½x² + x from a floor of 1, a little above it: the slope, 2 and that little, is all
        // the floor's multiplier, and the slack is that little of the point.
        let floor = alone(1.0, (1.0, INF), 1.0 + TINY);
        assert_eq!(floor.complementarity(), TINY / (1.0 + TINY), "{floor:?}");
        assert_eq!(
            (floor.dual(), floor.stationarity()),
            (0.0, 0.0),
            "{floor:?}"
        );
        assert!(floor.within_tolerance(), "{floor:?}");
        // ½x² − 3x up to a cap of 1, a little below it: the slope is 2 and that little, of
        // terms of 4 less it, and the slack is that little of the cap.
        let cap = alone(-3.0, (-INF, 1.0), 1.0 - TINY);
        let expected = (2.0 + TINY) / (4.0 - TINY) * TINY;
        assert_eq!(cap.complementarity(), expected, "{cap:?}");
        assert_eq!((cap.dual(), cap.stationarity()), (0.0, 0.0), "{cap:?}");
    }

    /// Nothing to minimize, on two free variables with `equalities` and `rows` on them.
    fn feasibility(equalities: Equalities, rows: Rows) -> Problem {
        let mut constraints = Constraints::none(2);
        constraints.equalities = equalities;
        constraints.rows = rows;
        Problem::new(Objective::linear(dvector![0.0, 0.0]), constraints)
    }

    #[test]
    fn a_broken_constraint_is_measured_against_its_terms() {
        // x₀ + 2x₁ is 11 at (3, 4), of terms of 3 and 8, and its largest coefficient times the
        // largest variable is 8 more.
        let x = dvector![3.0, 4.0];
        let coefficients = dmatrix![1.0; 2.0];
        let row = |lower: f64, upper: f64| Rows {
            a: coefficients.clone(),
            lower: dvector![lower],
            upper: dvector![upper],
            origins: vec![Origin::Formulation],
        };
        // As an equality with 9, it's 2 off, of those 19 and the 9.
        let equality = Equalities {
            e: coefficients.clone(),
            b: dvector![9.0],
            origins: vec![Origin::Formulation],
        };
        let multipliers = Multipliers {
            equalities: dvector![0.0],
            ..none()
        };
        let off = residuals(&feasibility(equality, Rows::none(2)), &x, &multipliers);
        assert_eq!(off.primal(), 2.0 / 28.0, "{off:?}");
        // As a row, it's 2 below a floor of 13 and 3 above a cap of 8, of the 19.
        let multipliers = Multipliers {
            rows: dvector![0.0],
            ..none()
        };
        let floor = feasibility(Equalities::none(2), row(13.0, INF));
        let below = residuals(&floor, &x, &multipliers);
        assert_eq!(below.primal(), 2.0 / 19.0, "{below:?}");
        let cap = feasibility(Equalities::none(2), row(-INF, 8.0));
        let above = residuals(&cap, &x, &multipliers);
        assert_eq!(above.primal(), 3.0 / 19.0, "{above:?}");
    }

    /// Two assets with variances 1 and 4, budgeted to 1, each within 0 and `upper`, and `x₀`
    /// within `row` as a row. Uncapped, min variance is (0.8, 0.2), where both marginal
    /// variances are 1.6.
    fn two_assets(upper: f64, row: (f64, f64)) -> Problem {
        let objective = Objective::quadratic(dmatrix![2.0, 0.0; 0.0, 8.0], dvector![0.0, 0.0]);
        let mut constraints = Constraints::bounds(dvector![0.0, 0.0], dvector![upper, upper]);
        constraints.equalities = Equalities::budget(2);
        constraints.rows = Rows {
            a: dmatrix![1.0; 0.0],
            lower: dvector![row.0],
            upper: dvector![row.1],
            origins: vec![Origin::Formulation],
        };
        Problem::new(objective, constraints)
    }

    #[test]
    fn the_budgets_multiplier_comes_from_the_free_variables() {
        let problem = two_assets(1.0, (-INF, INF));
        assert!(fitted(&problem, &dvector![0.8, 0.2]).within_tolerance());
        // An equal split isn't optimal: its marginal variances, 1 and 4, differ.
        assert!(fitted(&problem, &dvector![0.5, 0.5]).stationarity() > 0.1);
    }

    #[test]
    fn with_every_variable_held_the_budgets_multiplier_comes_from_their_signs() {
        // Capped at 0.5 each, the optimum is (0.5, 0.5), both at their caps. Any budget
        // multiplier from 1 to 4 keeps both caps' multipliers at or below 0.
        let problem = two_assets(0.5, (-INF, INF));
        assert!(fitted(&problem, &dvector![0.5, 0.5]).within_tolerance());
    }

    #[test]
    fn a_rows_multiplier_has_the_sign_of_its_side() {
        // x₀ + x₁ = 1, with variances 1 and 4 and a row capping x₀ at 0.6: the cap binds.
        let at_cap = fitted(&two_assets(INF, (-INF, 0.6)), &dvector![0.6, 0.4]);
        assert!(at_cap.within_tolerance(), "{at_cap:?}");
        // As a floor of 0.9, it binds too, holding x₀ above its optimum of 0.8.
        let floor = fitted(&two_assets(INF, (0.9, INF)), &dvector![0.9, 0.1]);
        assert!(floor.within_tolerance(), "{floor:?}");
        // The same point under a cap of 0.9 isn't optimal: the cap would hold x₀ down, where
        // the objective wants it lower anyway.
        let wrong = fitted(&two_assets(INF, (-INF, 0.9)), &dvector![0.9, 0.1]);
        assert!(wrong.dual() > 0.1, "{wrong:?}");
    }

    #[test]
    fn given_multipliers_are_checked_as_they_are() {
        // x₀ + x₁ = 1 with variances 1 and 4, and a row capping x₀, as above.
        let with = |cap: f64, x: [f64; 2], lambda: f64, mu: f64| {
            let multipliers = Multipliers {
                equalities: dvector![lambda],
                rows: dvector![mu],
                turnover: None,
            };
            let problem = two_assets(INF, (-INF, cap));
            residuals(&problem, &dvector![x[0], x[1]], &multipliers)
        };
        // At a cap of 0.6 the slopes, 1.2 and 3.2, are λ + μ and λ: λ = 3.2 and μ = −2.
        let optimal = with(0.6, [0.6, 0.4], 3.2, -2.0);
        assert!(optimal.within_tolerance(), "{optimal:?}");
        // With λ = 3 instead, 0.2 of each slope is left over, of terms that come to 6.2: the
        // slope of 1.2 against a λ of 3 and a μ of 2, or the slope of 3.2 against the 3.
        let off = with(0.6, [0.6, 0.4], 3.0, -2.0);
        assert!((off.stationarity() - 0.2 / 6.2).abs() < 1e-15, "{off:?}");
        // A cap of 0.9 holds x₀ where the objective wants it lower anyway: the slopes, 1.8 and
        // 0.8, take λ = 0.8 and μ = 1, which accounts for both but has the wrong sign for a cap,
        // all of it, of terms that come to 3.6.
        let wrong = with(0.9, [0.9, 0.1], 0.8, 1.0);
        assert_eq!(
            (wrong.dual(), wrong.stationarity()),
            (1.0 / 3.6, 0.0),
            "{wrong:?}"
        );
        // A row's multiplier is measured by its pull on the slope: with the row as 2x₀ ≤ 1.8,
        // a μ of 0.5 pulls as hard, and is as wrong.
        let mut doubled = two_assets(INF, (-INF, 1.8));
        doubled.constraints.rows.a = dmatrix![2.0; 0.0];
        let multipliers = Multipliers {
            equalities: dvector![0.8],
            rows: dvector![0.5],
            turnover: None,
        };
        let wrong = residuals(&doubled, &dvector![0.9, 0.1], &multipliers);
        assert_eq!(
            (wrong.dual(), wrong.stationarity()),
            (1.0 / 3.6, 0.0),
            "{wrong:?}"
        );
        // A multiplier for a row that doesn't hold is left out, and what it pushed is left of
        // the slope. Under that cap, (0.7, 0.3) has slopes of 1.4 and 2.4, which λ = 2.4 and
        // μ = −1 would account for if the row held.
        let slack = with(0.9, [0.7, 0.3], 2.4, -1.0);
        assert!(slack.stationarity() > 0.1, "{slack:?}");

        // Which limit a row holds at, if either, comes with the residuals.
        let rows = |row: (f64, f64), x: [f64; 2]| {
            let multipliers = Multipliers {
                equalities: dvector![0.0],
                rows: dvector![0.0],
                turnover: None,
            };
            standing(&two_assets(INF, row), &dvector![x[0], x[1]], &multipliers).rows
        };
        assert_eq!(rows((-INF, 0.6), [0.6, 0.4]), [Some(Held::Upper)]);
        assert_eq!(rows((0.6, INF), [0.6, 0.4]), [Some(Held::Lower)]);
        assert_eq!(rows((0.6, 0.6), [0.6, 0.4]), [Some(Held::Both)]);
        assert_eq!(rows((0.0, 0.9), [0.6, 0.4]), [None]);
    }

    #[test]
    fn a_linear_programs_duals_are_checked_as_given() {
        // minimize −x₀ − 2x₁ subject to x₀ + x₁ = 1 on [0, 1]²: x = (0, 1) and y = −2, so
        // x₀'s reduced cost, −1 − (−2) = 1, has a floor's sign.
        let (c, a, b) = (dvector![-1.0, -2.0], dmatrix![1.0, 1.0], dvector![1.0]);
        let (lower, upper) = (dvector![0.0, 0.0], dvector![1.0, 1.0]);
        let lp::Outcome::Optimal(solution) = lp::solve(&c, &a, &b, &lower, &upper).unwrap() else {
            panic!("not optimal");
        };
        let program = lp::program(&c, &a, &b, &lower, &upper);
        let duals = |y: DVector<f64>| Multipliers {
            equalities: y,
            ..none()
        };
        let optimal = residuals(&program, &solution.x, &duals(solution.y.clone()));
        assert!(optimal.within_tolerance(), "{optimal:?}");
        // With y = 0 instead, x₀'s reduced cost is −1: the wrong sign at its floor.
        let wrong = residuals(&program, &solution.x, &duals(dvector![0.0]));
        assert!(wrong.dual() > 0.1, "{wrong:?}");
    }

    /// `½x² + cx` with a row on `2x` within `limits`, at `x`, by the row's multiplier `mu`.
    fn doubled(c: f64, limits: (f64, f64), x: f64, mu: f64) -> Kkt {
        let mut constraints = Constraints::none(1);
        constraints.rows = Rows {
            a: dmatrix![2.0],
            lower: dvector![limits.0],
            upper: dvector![limits.1],
            origins: vec![Origin::Formulation],
        };
        let problem = Problem::new(
            Objective::quadratic(dmatrix![1.0], dvector![c]),
            constraints,
        );
        let multipliers = Multipliers {
            rows: dvector![mu],
            ..none()
        };
        residuals(&problem, &dvector![x], &multipliers)
    }

    #[test]
    fn a_row_held_within_the_tolerance_leaves_its_multiplier_times_the_slack() {
        // ½x² − 3x under 2x ≤ 2, a little below it. The slope, −2 less that little, is the
        // row's to hold, by a pull of as much on terms that come to 6, and the row is twice
        // that little from its cap, of a size of 4 less four times it.
        let cap = doubled(-3.0, (-INF, 2.0), 1.0 - TINY, -1.0 - TINY / 2.0);
        let slack = 2.0 * TINY / (4.0 - 4.0 * TINY);
        assert_eq!(cap.complementarity(), (2.0 + TINY) / 6.0 * slack, "{cap:?}");
        assert_eq!((cap.dual(), cap.stationarity()), (0.0, 0.0), "{cap:?}");
        assert!(cap.within_tolerance(), "{cap:?}");
        // ½x² + x over 2x ≥ 2, a little above it, the same way round the other limit.
        let floor = doubled(1.0, (2.0, INF), 1.0 + TINY, 1.0 + TINY / 2.0);
        let slack = 2.0 * TINY / (4.0 + 4.0 * TINY);
        let pull = (2.0 + TINY) / (4.0 + 2.0 * TINY);
        assert_eq!(floor.complementarity(), pull * slack, "{floor:?}");
        assert_eq!(
            (floor.dual(), floor.stationarity()),
            (0.0, 0.0),
            "{floor:?}"
        );
    }

    /// `½‖x‖² + cᵀx` on two variables summing to 1, each costing `slopes` to move from `at`,
    /// with the turnover capped at `cap` if there's one.
    fn kinked(c: [f64; 2], at: [f64; 2], slopes: [f64; 2], cap: Option<f64>) -> Problem {
        let mut objective = Objective::quadratic(DMatrix::identity(2, 2), dvector![c[0], c[1]]);
        objective.kinks = Some(Kinks {
            at: dvector![at[0], at[1]],
            slopes: dvector![slopes[0], slopes[1]],
        });
        let mut constraints = Constraints::none(2);
        constraints.equalities = Equalities::budget(2);
        constraints.turnover = cap;
        Problem::new(objective, constraints)
    }

    /// The budget's multiplier alone, and the cap's if there's one.
    fn budget(lambda: f64, theta: Option<f64>) -> Multipliers {
        Multipliers {
            equalities: dvector![lambda],
            turnover: theta,
            ..none()
        }
    }

    #[test]
    fn a_variable_is_free_off_its_bounds_and_off_a_kink_that_holds_it() {
        let free = |problem: &Problem, x: [f64; 2], theta: Option<f64>| {
            standing(problem, &dvector![x[0], x[1]], &budget(0.0, theta)).free
        };
        // Away from its kink a variable is free, whatever leaving the kink cost.
        let costly = kinked([0.0, 0.0], [0.5, 0.5], [0.25, 0.0], None);
        assert_eq!(free(&costly, [0.75, 0.25], None), [true, true]);
        // At it, the one with a slope either way stays, and the one without is free.
        assert_eq!(free(&costly, [0.5, 0.5], None), [false, true]);
        // Under a cap that holds, the one without a slope stays too: leaving adds turnover.
        let capped = kinked([0.0, 0.0], [0.5, 0.5], [0.0, 0.0], Some(0.0));
        assert_eq!(free(&capped, [0.5, 0.5], Some(0.0)), [false, false]);
        // A cap with room leaves it free.
        let loose = kinked([0.0, 0.0], [0.5, 0.5], [0.0, 0.0], Some(1.0));
        assert_eq!(free(&loose, [0.5, 0.5], Some(0.0)), [true, true]);
        // And a variable at a bound isn't, wherever its kink is.
        let mut bounded = kinked([0.0, 0.0], [0.25, 0.75], [0.0, 0.0], None);
        bounded.constraints.lower = dvector![0.0, 0.0];
        bounded.constraints.upper = dvector![1.0, 1.0];
        assert_eq!(free(&bounded, [0.0, 1.0], None), [false, false]);
        assert_eq!(free(&bounded, [0.5, 0.5], None), [true, true]);
    }

    #[test]
    fn at_a_kink_any_slope_within_the_kinks_is_stationary() {
        // Both variables at their kinks of 0.5, each costing 0.5 to move. With λ = 0.5, the
        // slopes x + c leave 0.25 and −0.25, within the 0.5 either way a kink allows.
        let x = dvector![0.5, 0.5];
        let within = kinked([0.25, -0.25], [0.5, 0.5], [0.5, 0.5], None);
        let kkt = residuals(&within, &x, &budget(0.5, None));
        assert!(kkt.within_tolerance(), "{kkt:?}");
        assert_eq!(kkt.stationarity(), 0.0, "{kkt:?}");
        // With c four times that they leave 1 and −1: 0.5 more than the kinks allow, of terms
        // of 0.5, 1, the λ and the kink's 0.5.
        let past = kinked([1.0, -1.0], [0.5, 0.5], [0.5, 0.5], None);
        let kkt = residuals(&past, &x, &budget(0.5, None));
        assert_eq!(kkt.stationarity(), 0.2, "{kkt:?}");
    }

    #[test]
    fn away_from_its_kink_a_variable_pays_the_kinks_slope() {
        // x₀ is above its kink and x₁ below its own, costing 0.5 and 0.25. With λ = 1 the
        // slopes x + c leave −0.5 and 0.25, which the kinks' slopes, up and down, cancel.
        let x = dvector![0.75, 0.25];
        let paid = kinked([-0.25, 1.0], [0.5, 0.5], [0.5, 0.25], None);
        let kkt = residuals(&paid, &x, &budget(1.0, None));
        assert!(kkt.within_tolerance(), "{kkt:?}");
        assert_eq!(kkt.stationarity(), 0.0, "{kkt:?}");
        // With nothing else left of the slopes, the kinks' own are: 0.5 on x₀, of terms of
        // 0.75, 0.25, the λ and that 0.5. At a kink that would be within what it allows.
        let unpaid = kinked([0.25, 0.75], [0.5, 0.5], [0.5, 0.25], None);
        let kkt = residuals(&unpaid, &x, &budget(1.0, None));
        assert_eq!(kkt.stationarity(), 0.2, "{kkt:?}");
    }

    #[test]
    fn a_kink_at_a_bound_gives_the_bounds_multiplier_its_range() {
        // ½x² + cx at 0, its floor and its kink, which costs 0.5 to leave.
        let at_floor = |c: f64, bounds: (f64, f64)| {
            let mut objective = Objective::quadratic(dmatrix![1.0], dvector![c]);
            objective.kinks = Some(Kinks {
                at: dvector![0.0],
                slopes: dvector![0.5],
            });
            let constraints = Constraints::bounds(dvector![bounds.0], dvector![bounds.1]);
            residuals(
                &Problem::new(objective, constraints),
                &dvector![0.0],
                &none(),
            )
        };
        // A pull of 0.25 upward is less than leaving costs, so the floor needs no multiplier.
        let held = at_floor(-0.25, (0.0, INF));
        assert!(held.within_tolerance(), "{held:?}");
        assert_eq!(held.dual(), 0.0, "{held:?}");
        // A pull of 1 is 0.5 more than it costs: that much of the wrong sign, of terms of 1
        // and the kink's 0.5.
        let pulled = at_floor(-1.0, (0.0, INF));
        assert_eq!(pulled.dual(), 0.5 / 1.5, "{pulled:?}");
        // And the same downward from a cap there.
        let pushed = at_floor(1.0, (-INF, 0.0));
        assert_eq!(pushed.dual(), 0.5 / 1.5, "{pushed:?}");
    }

    #[test]
    fn at_a_kink_a_bounds_multiplier_is_the_least_the_kink_leaves() {
        // ½x² + cx at 0, its floor and its kink, which costs 0.5 to leave: what's left of the
        // slope is c give or take that 0.5, and the floor's multiplier is the least of it.
        let at_floor = |c: f64| {
            let mut objective = Objective::quadratic(dmatrix![1.0], dvector![c]);
            objective.kinks = Some(Kinks {
                at: dvector![0.0],
                slopes: dvector![0.5],
            });
            let constraints = Constraints::bounds(dvector![0.0], dvector![INF]);
            standing(
                &Problem::new(objective, constraints),
                &dvector![0.0],
                &none(),
            )
            .bounds
        };
        assert_eq!(at_floor(-0.25), [Some((Held::Lower, 0.0))]);
        assert_eq!(at_floor(2.0), [Some((Held::Lower, 1.5))]);
        assert_eq!(at_floor(-1.0), [Some((Held::Lower, -0.5))]);
    }

    /// `cᵀx` on two free variables, with the turnover from `at` capped at `cap`.
    fn turned(c: [f64; 2], at: [f64; 2], cap: f64) -> Problem {
        let mut objective = Objective::linear(dvector![c[0], c[1]]);
        objective.kinks = Some(Kinks::free(dvector![at[0], at[1]]));
        let mut constraints = Constraints::none(2);
        constraints.turnover = Some(cap);
        Problem::new(objective, constraints)
    }

    /// The cap's multiplier alone.
    fn cost(theta: f64) -> Multipliers {
        Multipliers {
            turnover: Some(theta),
            ..none()
        }
    }

    #[test]
    fn a_turnover_past_its_cap_is_measured_against_its_terms() {
        // From (0.25, 0.75) to (0.5, 0.5) turns over 0.5, which is 0.25 past a cap of 0.25, of
        // the variables' 1, the points' 1 and the cap.
        let past = turned([0.0, 0.0], [0.25, 0.75], 0.25);
        let kkt = residuals(&past, &dvector![0.5, 0.5], &cost(0.0));
        assert_eq!(kkt.primal(), 0.25 / 2.25, "{kkt:?}");
    }

    #[test]
    fn the_caps_multiplier_is_a_cost_on_every_kink() {
        // x₀ is above its point and x₁ below its own, and the turnover is at its cap of 0.5,
        // a little past it. A multiplier of 0.75 costs each variable that much to have moved,
        // which c = (−0.75, 0.75) pays for.
        let x = dvector![0.5 + TINY, 0.5];
        let at_cap = turned([-0.75, 0.75], [0.25, 0.75], 0.5);
        let kkt = residuals(&at_cap, &x, &cost(0.75));
        assert!(kkt.within_tolerance(), "{kkt:?}");
        assert_eq!((kkt.stationarity(), kkt.dual()), (0.0, 0.0), "{kkt:?}");
        // The turnover is that little past the cap, of terms that come to 2.5 and it, and the
        // multiplier is half of the slope's terms, 0.75 of c and 0.75 of its own.
        let slack = TINY / (2.5 + TINY);
        assert_eq!(kkt.primal(), slack, "{kkt:?}");
        assert_eq!(kkt.complementarity(), 0.5 * slack, "{kkt:?}");
        // Under a cap of 1 the turnover is below it, so the multiplier is left out, and c is
        // all that's left of the slope.
        let below = turned([-0.75, 0.75], [0.25, 0.75], 1.0);
        let kkt = residuals(&below, &x, &cost(0.75));
        assert_eq!(kkt.stationarity(), 1.0, "{kkt:?}");
        assert_eq!((kkt.dual(), kkt.complementarity()), (0.0, 0.0), "{kkt:?}");
        // Whether the turnover is at its cap comes with the residuals.
        assert!(standing(&at_cap, &x, &cost(0.75)).capped);
        assert!(!standing(&below, &x, &cost(0.75)).capped);
    }

    #[test]
    fn the_caps_multiplier_adds_to_a_kinks_own_slope() {
        // As `away_from_its_kink_a_variable_pays_the_kinks_slope`, with half of x₀'s slope and
        // all of x₁'s from a cap's multiplier of 0.25: the turnover is at its cap of 0.5.
        let x = dvector![0.75, 0.25];
        let capped = kinked([-0.25, 1.0], [0.5, 0.5], [0.25, 0.0], Some(0.5));
        let kkt = residuals(&capped, &x, &budget(1.0, Some(0.25)));
        assert!(kkt.within_tolerance(), "{kkt:?}");
        assert_eq!(kkt.stationarity(), 0.0, "{kkt:?}");
        // Without it, 0.25 of each slope is left, of terms of 0.75, 0.25, the λ and x₀'s own
        // slope of 0.25.
        let kkt = residuals(&capped, &x, &budget(1.0, Some(0.0)));
        assert_eq!(kkt.stationarity(), 0.25 / 2.25, "{kkt:?}");
    }

    #[test]
    fn a_negative_multiplier_for_the_cap_is_the_wrong_sign() {
        // At the cap, with a multiplier of −0.5: no cost, so c is all that's left of the
        // slope, and the multiplier is half as large as c, of the wrong sign.
        let at_cap = turned([1.0, -1.0], [0.25, 0.75], 0.5);
        let kkt = residuals(&at_cap, &dvector![0.5, 0.5], &cost(-0.5));
        assert_eq!((kkt.dual(), kkt.stationarity()), (0.5, 1.0), "{kkt:?}");
    }

    #[test]
    fn a_limit_holds_within_the_tolerance_of_its_size() {
        assert_eq!(held(1.0, (1.0, INF), 1.0), Some(Held::Lower));
        assert_eq!(held(1.0, (-INF, 1.0), 1.0), Some(Held::Upper));
        assert_eq!(held(1.0, (1.0, 1.0), 1.0), Some(Held::Both));
        assert_eq!(held(0.5, (0.0, 1.0), 1.0), None);
        // 5e-9 past a limit is within 1e-9 of a size of 10, and not of a size of 0.1.
        assert_eq!(held(1.0 + 5e-9, (1.0, INF), 10.0), Some(Held::Lower));
        assert_eq!(held(1.0 + 5e-9, (1.0, INF), 0.1), None);
        // An infinite limit holds nothing, whatever the size.
        assert_eq!(held(1.0, (-INF, INF), INF), None);
    }

    #[test]
    fn a_floor_outside_the_problem_counts_in_the_residuals() {
        let none = Kkt {
            primal: 0.0,
            stationarity: 0.0,
            dual: 0.0,
            complementarity: 0.0,
        };
        // A value of 3 against a floor of 3.5, among terms of 4: an eighth short. Its
        // multiplier's slack is that eighth too, where it has one.
        let short = with_floor(none, (3.0, 3.5), 4.0, true);
        assert_eq!((short.primal, short.complementarity), (0.125, 0.125));
        assert_eq!(
            with_floor(none, (3.0, 3.5), 4.0, false).complementarity,
            0.0
        );
        // A value of 4.5 is past the floor by a quarter, which is no violation, and slack
        // only for a multiplier above 0.
        let past = with_floor(none, (4.5, 3.5), 4.0, true);
        assert_eq!((past.primal, past.complementarity), (0.0, 0.25));
        assert_eq!(with_floor(none, (4.5, 3.5), 4.0, false), none);
        // Whatever is worse already stays, and the other two are left as they are.
        let worse = Kkt {
            primal: 0.5,
            stationarity: 0.1,
            dual: 0.2,
            complementarity: 0.5,
        };
        assert_eq!(with_floor(worse, (3.0, 3.5), 4.0, true), worse);
        // At its limit within the tolerance of the size.
        assert!(at_limit(3.5 + 4e-9, 3.5, 4.0));
        assert!(!at_limit(3.5 + 4.1e-9, 3.5, 4.0));
    }

    #[test]
    fn a_residual_that_isnt_a_number_is_kept() {
        assert_eq!(relative(0.0, 0.0), 0.0);
        assert_eq!(relative(2.0, 0.0), INF);
        assert_eq!(relative(-3.0, 4.0), 0.75);
        assert_eq!((worst(1.0, 2.0), worst(2.0, 1.0)), (2.0, 2.0));
        assert!(worst(1.0, f64::NAN).is_nan() && worst(f64::NAN, 1.0).is_nan());
        // Of two that are equal, the first: no residual is 0 with a minus sign.
        assert!(worst(0.0, -0.0).is_sign_positive());
        assert_eq!(nearest_zero((1.0, 2.0)), 1.0);
        assert_eq!(nearest_zero((-2.0, -1.0)), -1.0);
        assert_eq!(nearest_zero((-1.0, 2.0)), 0.0);
        assert!(nearest_zero((f64::NAN, 1.0)).is_nan() && nearest_zero((-1.0, f64::NAN)).is_nan());
        assert_eq!((above(2.0), above(-2.0)), (2.0, 0.0));
        assert!(above(f64::NAN).is_nan());

        // So a multiplier that isn't a number leaves a residual that isn't finite, which is
        // never within the tolerance.
        let problem = two_assets(1.0, (-INF, INF));
        let multipliers = Multipliers {
            equalities: dvector![f64::NAN],
            rows: dvector![0.0],
            turnover: None,
        };
        let kkt = residuals(&problem, &dvector![0.8, 0.2], &multipliers);
        assert!(
            !kkt.stationarity().is_finite() && !kkt.within_tolerance(),
            "{kkt:?}"
        );
    }
}
