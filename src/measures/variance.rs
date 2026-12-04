//! Variance, `wᵀΣw`: the quadratic form the variance methods minimize. Its value stays with
//! the statistics, which scale the returns to keep it in range.

use crate::problem::{Constraints, Objective, Problem};
use nalgebra::{DMatrix, DVector};

/// The problem of minimizing `½wᵀΣw`, half the variance, which has the same minimizers, within
/// `constraints`, their equalities included.
///
/// Its linear term is `−0` in each entry. The active set minimizes `½xᵀQx − cᵀx`, so it
/// negates that to the `+0` the variance has always been minimized with, and the solvers'
/// arithmetic is the same to the sign of every zero.
pub(crate) fn least(cov: &DMatrix<f64>, constraints: Constraints) -> Problem {
    let n = cov.ncols();
    Problem::new(
        Objective::quadratic(cov.clone(), -DVector::zeros(n)),
        constraints,
    )
}
