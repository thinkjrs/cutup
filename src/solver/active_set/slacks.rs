//! Rows as slack variables: each row `lⱼ ≤ aⱼᵀx ≤ uⱼ` gets a variable `sⱼ = aⱼᵀx` within
//! the row's limits, held and released as any variable is.

use super::kkt::diagonal_scales;
use super::{Rows, sum_rounding};
use crate::CutupError;
use nalgebra::{DMatrix, DVector};

/// `x`, or [`CutupError::SingularCovariance`] if some row's sum `aⱼᵀx` misses its limits by
/// more than `1e-8` of the size of its terms `Σᵢ|aᵢⱼxᵢ|` and the limit, as
/// [`checked`](super::kkt::checked) measures an equality, and the rounding of a sum of terms as
/// large as the row's largest could be, `maxᵢ|aᵢⱼ| · maxᵢ|xᵢ|`. No more of a term counts toward
/// that rounding than `1e-8` of the largest variable in the solver's units,
/// [`Units`](super::kkt::Units)' `scales` giving each variable's.
///
/// A slack held at a limit is solved for exactly, and the ratio test keeps a free one within
/// its limits, but only to the solver's rounding in [`Units`](super::kkt::Units). A variable
/// whose curvature is near 0, such as `1e-300`, has a scale near `1e-150` there, and so does
/// the slack of a row it's in. Its whole range is then within that rounding, and the row can be
/// missed by as much as its variables can hold. Clamping a variable to its bounds at the end
/// catches that for the bounds, but not for a row.
///
/// The rounding is for a row whose variables hold nothing, as a group capped at 0 is. One of
/// them left at `1e-32` by the solve is then the row's whole sum and all of its terms, which
/// no fraction of the terms allows for.
///
/// That rounding is in the units the problem was given in, and the solve's is in
/// [`Units`](super::kkt::Units), where a variable with far more variance than the ones that
/// hold the weight is far larger than they are at the same weight. `1e-15` of one, left in a
/// row held to 0, is within the row's rounding, and can be as large there as all the rest of
/// `x`, which was then solved for around it and isn't the optimum without it. A solve leaves a
/// variable that's to be 0 far less than `1e-8` of the largest in the solver's units, so a term
/// past that isn't rounding, and counts as a miss.
pub(super) fn meets_rows(
    x: DVector<f64>,
    rows: &Rows,
    scales: &DVector<f64>,
) -> Result<DVector<f64>, CutupError> {
    let largest = x
        .iter()
        .zip(scales.iter())
        .map(|(x, scale)| (x * scale).abs())
        .fold(0.0, f64::max);
    for (j, a) in rows.a.column_iter().enumerate() {
        let sum = a.dot(&x);
        let terms: f64 = a.iter().zip(x.iter()).map(|(a, x)| (a * x).abs()).sum();
        let left: f64 = a
            .iter()
            .zip(x.iter())
            .zip(scales.iter())
            .map(|((a, x), scale)| (a * x).abs().min(a.abs() * (1e-8 * largest / scale)))
            .sum();
        let rounding = sum_rounding(x.len(), a.amax() * x.amax()).min(left);
        let (lower, upper) = (rows.lower[j], rows.upper[j]);
        let within = lower - 1e-8 * (terms + lower.abs()) - rounding <= sum
            && sum <= upper + 1e-8 * (terms + upper.abs()) + rounding;
        if !within {
            return Err(CutupError::SingularCovariance);
        }
    }
    Ok(x)
}

/// The problem `(Q, c, E, b)` with a slack variable `sⱼ = aⱼᵀx` for each column `aⱼ` of `a`,
/// after `x`: no curvature or linear term, and a constraint `aⱼᵀx − sⱼ = 0` each, after `E`'s.
/// Bounding `sⱼ` then bounds `aⱼᵀx`, and the active-set method holds a row at a limit as it
/// holds any variable at a bound.
pub(super) fn with_slacks(
    (q, c, e, b): (&DMatrix<f64>, &DVector<f64>, &DMatrix<f64>, &DVector<f64>),
    a: &DMatrix<f64>,
) -> Slacked {
    let (n, r) = a.shape();
    let m = e.ncols();
    let mut q_all = DMatrix::zeros(n + r, n + r);
    q_all.view_mut((0, 0), (n, n)).copy_from(q);
    let mut e_all = DMatrix::zeros(n + r, m + r);
    e_all.view_mut((0, 0), (n, m)).copy_from(e);
    e_all.view_mut((0, m), (n, r)).copy_from(a);
    e_all.view_mut((n, m), (r, r)).fill_diagonal(-1.0);
    let zeros = |v: &DVector<f64>| {
        DVector::from_iterator(
            v.len() + r,
            v.iter().copied().chain(std::iter::repeat_n(0.0, r)),
        )
    };
    Slacked {
        q: q_all,
        c: zeros(c),
        e: e_all,
        b: zeros(b),
    }
}

/// A problem `(Q, c, E, b)` that [`with_slacks`] built. A struct rather than a tuple, so that
/// cargo-mutants doesn't try every combination of replacement values for its four parts.
pub(super) struct Slacked {
    pub(super) q: DMatrix<f64>,
    pub(super) c: DVector<f64>,
    pub(super) e: DMatrix<f64>,
    pub(super) b: DVector<f64>,
}

/// [`Units`](super::kkt::Units)' scales for `q`, which [`with_slacks`] padded with a slack for
/// each column of `a`: [`diagonal_scales`] for the variables, and [`slack_scale`] for the
/// slacks after them.
pub(super) fn scales_with_slacks(q: &DMatrix<f64>, a: &DMatrix<f64>) -> DVector<f64> {
    let n = a.nrows();
    let mut scales = diagonal_scales(q);
    for (j, column) in a.column_iter().enumerate() {
        scales[n + j] = slack_scale(&scales.as_slice()[..n], column.iter().copied());
    }
    scales
}

/// The scale of the slack variable `s = aᵀx` in [`Units`](super::kkt::Units), given the
/// variables' `scales`: `minᵢ scaleᵢ / |aᵢ|` over the variables in it, so that in units `s` is
/// a combination whose largest coefficient is 1, like a variable's own row. 1 if `a` is zero.
pub(super) fn slack_scale(scales: &[f64], a: impl IntoIterator<Item = f64>) -> f64 {
    let scale = a
        .into_iter()
        .zip(scales)
        .filter(|(a, _)| *a != 0.0)
        .map(|(a, s)| s / a.abs())
        .fold(f64::INFINITY, f64::min);
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

/// The free `indices`, in order, split into the variables before `originals` and the slacks
/// from it on.
pub(super) fn split_slacks(indices: &[usize], originals: usize) -> (&[usize], &[usize]) {
    indices.split_at(indices.partition_point(|&i| i < originals))
}

/// A step `δ` on the variables `solved`, extended to the free slacks: each `(i, j)` of
/// `slacks`, slack `i` with its constraint in column `j` of `E`, moves so that the constraint
/// holds after the step, `Eⱼᵀ(x + δ) = bⱼ`, given the `residuals` `b − Eᵀx`, or none for a
/// direction.
pub(super) fn with_slack_steps(
    step: DVector<f64>,
    (solved, slacks): (&[usize], &[(usize, usize)]),
    e: &DMatrix<f64>,
    residuals: Option<&DVector<f64>>,
) -> DVector<f64> {
    let moves = slacks.iter().map(|&(i, j)| {
        let residual = residuals.map_or(0.0, |r| r[j]);
        let others: f64 = solved
            .iter()
            .zip(step.iter())
            .map(|(&k, d)| e[(k, j)] * d)
            .sum();
        (residual - others) / e[(i, j)]
    });
    let len = step.len() + slacks.len();
    DVector::from_iterator(len, step.iter().copied().chain(moves))
}
