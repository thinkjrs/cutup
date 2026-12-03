//! Steps: each variable's segments between its bounds and its kink, how far a step goes
//! before a variable reaches an end of one, and the rays a singular objective falls along.

use super::kkt::{NullSpace, Scaled, norm, reduced_hessian};
use super::{Side, State, sum_rounding};
use crate::CutupError;
use nalgebra::{DMatrix, DVector};

/// One variable's range `[l, u]`, cut at its kink when that lies strictly inside, into
/// segments on which the objective is smooth. `slopes[j]` is the derivative of the kink's cost
/// on segment `j`: `−κ` below the kink and `+κ` above it.
#[derive(Debug, Clone)]
pub(super) struct Segments {
    pub(super) points: Vec<f64>,
    pub(super) slopes: Vec<f64>,
}

impl Segments {
    pub(super) fn new(lower: f64, upper: f64, at: f64, slope: f64) -> Self {
        if slope > 0.0 && lower < at && at < upper {
            Segments {
                points: vec![lower, at, upper],
                slopes: vec![-slope, slope],
            }
        } else {
            let side = if at <= lower { slope } else { -slope };
            Segments {
                points: vec![lower, upper],
                slopes: vec![if slope > 0.0 { side } else { 0.0 }],
            }
        }
    }

    pub(super) fn last(&self) -> usize {
        self.points.len() - 1
    }
}

/// `x` within `[lower, upper]`, or NaN if it's NaN, for [`checked`](super::kkt::checked) to
/// reject: `f64::max` would swap a NaN for the bound, and a failed solve would pass as one at
/// it.
pub(super) fn within(x: f64, lower: f64, upper: f64) -> f64 {
    if x.is_nan() {
        x
    } else {
        x.max(lower).min(upper)
    }
}

/// How far past an end of its segment each free variable's `target` can be and still count as
/// at it, for the free variables `indices` of `x`: `tolerance`, the step's rounding, or the
/// rounding of a constraint among `determining` that the variable is in, if that's more. A
/// constraint's sum rounds by a few ulps of its terms, `Σᵢ|Eᵢⱼ|·max(|xᵢ|, |targetᵢ|) + |bⱼ|`,
/// which moves a variable by that over its entry. `e` and `b` are `|E|` and `|b|`.
///
/// `determining` are the constraints of a solve with no more free variables than
/// constraints, and none otherwise. Each variable is then what the constraints leave it, and
/// known only to their rounding. That can be far more than the step's: after a step that
/// lands [`FAR`] smaller, the step's rounding is `1e-12` of the variables with the least
/// variance, and one with far more of it, alone free, is what the budget leaves it, to a few
/// ulps of the budget in its own units. With a target that rounding past its bound, it would
/// block, be released as wanted, and block again.
///
/// With more free variables than constraints, a target is where the objective puts it, as
/// exactly as the step. Allowed the constraints' rounding there, a target a little past a
/// bound would pass for one at it, which is what the second solve is there to find.
pub(super) fn end_tolerances(
    (e, b): (&DMatrix<f64>, &DVector<f64>),
    x: &DVector<f64>,
    (indices, target): (&[usize], &DVector<f64>),
    determining: &[usize],
    tolerance: f64,
) -> Vec<f64> {
    let mut reach = x.abs();
    for (k, &i) in indices.iter().enumerate() {
        reach[i] = reach[i].max(target[k].abs());
    }
    let terms = e.tr_mul(&reach) + b;
    indices
        .iter()
        .map(|&i| {
            determining
                .iter()
                .filter(|&&j| e[(i, j)] > 0.0)
                .map(|&j| sum_rounding(1, terms[j] / e[(i, j)]))
                .fold(tolerance, f64::max)
        })
        .collect()
}

/// How many times smaller than the point it was solved from a full step of
/// [`solve_piecewise_in_units`](super::solve_piecewise_in_units) lands before the solver solves
/// again from there: `2¹⁰`. The tolerances are `1e-12` of the larger point, so short of this
/// they're still about `1e-9` of the smaller one or less, which is what the release of a held
/// variable is measured to.
pub(super) const FAR: f64 = 1024.0;

/// Moves free variable `i` into the active set at the `side` end of its segment after a step
/// of length `step`. If `i` was just released and blocks without `x` moving, it is refused
/// re-entry until `x` moves.
pub(super) fn block(
    x: &mut DVector<f64>,
    state: &mut [State],
    refused: &mut [bool],
    (i, side): (usize, Side),
    segments: &[Segments],
    step: f64,
    released: Option<usize>,
) {
    let State::Free(j) = state[i] else {
        unreachable!("only free variables block");
    };
    let point = match side {
        Side::Lower => j,
        Side::Upper => j + 1,
    };
    x[i] = segments[i].points[point];
    state[i] = State::At(point);
    if step > 0.0 {
        refused.fill(false);
    } else if released == Some(i) {
        refused[i] = true;
    }
}

/// The largest step `t ≤ ∞` keeping `x + t·d` within `[lower, upper]`, the entry that reaches
/// an end there, and which end, or `None` if no entry moves toward a finite end. Components of
/// `d` within rounding of zero don't count as moving.
pub(super) fn ratio_test(
    x: &DVector<f64>,
    d: &DVector<f64>,
    lower: &[f64],
    upper: &[f64],
) -> Option<(f64, usize, Side)> {
    let tolerance = 1e-12 * d.amax();
    (0..x.len())
        .filter_map(|k| {
            if d[k] < -tolerance && lower[k].is_finite() {
                Some(((x[k] - lower[k]) / -d[k], k, Side::Lower))
            } else if d[k] > tolerance && upper[k].is_finite() {
                Some(((upper[k] - x[k]) / d[k], k, Side::Upper))
            } else {
                None
            }
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

/// A direction `d` with `Qd = 0` and `Eᵀd = 0` along which `−cᵀx` decreases: the projection
/// of `c` onto that null space.
pub(super) fn descent_ray(
    q: &DMatrix<f64>,
    c: &DVector<f64>,
    e: &DMatrix<f64>,
) -> Result<DVector<f64>, CutupError> {
    let problem = Scaled::new(q, e)?;
    let z = NullSpace::new(&problem.e).null;
    let (eigen, cutoff) = reduced_hessian(&problem.k, &z)?;
    let (_, null) = eigen.split(cutoff);
    let direction = null.iter().fold(DVector::zeros(q.nrows()), |direction, w| {
        let v = &z * w;
        let along = v.dot(c);
        direction + v * along
    });
    // The KKT system was inconsistent, so such a direction exists up to rounding; without one
    // the system was too ill-conditioned to tell.
    let length = norm(&direction);
    if length <= 1e-12 * norm(c) || length == 0.0 {
        return Err(CutupError::SingularCovariance);
    }
    Ok(direction)
}
