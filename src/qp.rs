//! The active set as [`long_only_max_ratio`](crate::methods::long_only_max_ratio) calls it,
//! until max Sharpe and max diversification build their own problems: [`solve_bounded`] builds
//! the problem form of `minimize ½xᵀQx − cᵀx subject to Eᵀx = b` and the bounds, and solves it
//! with [`active_set::solve`]. Also the active set's types and helpers the methods share.

use crate::problem::{Equalities, Objective, Origin, Problem};
use crate::solver::active_set;
use crate::{CutupError, constraints};
use nalgebra::{DMatrix, DVector};

pub(crate) use crate::solver::active_set::{Bounds, Rows, norm, search_multiplier, sum_rounding};

/// Solves `minimize ½xᵀQx − cᵀx subject to Eᵀx = b and l ≤ x ≤ u`, and the bounds' [`Rows`],
/// for a positive semidefinite `Q`, starting from `start`, which must be feasible.
///
/// The bounds and their groups' rows are what [`constraints::bounds::constraints`] makes of
/// them. The equalities are labeled as the formulation's, since this doesn't know which is a
/// budget: its callers label them once they build the form themselves.
///
/// # Errors
///
/// As for [`active_set::solve`].
pub(crate) fn solve_bounded(
    q: &DMatrix<f64>,
    c: &DVector<f64>,
    e: &DMatrix<f64>,
    b: &DVector<f64>,
    bounds: &Bounds,
    start: DVector<f64>,
) -> Result<DVector<f64>, CutupError> {
    let mut constraints = constraints::bounds::constraints(bounds);
    constraints.equalities = Equalities {
        e: e.clone(),
        b: b.clone(),
        origins: vec![Origin::Formulation; e.ncols()],
    };
    let problem = Problem::new(Objective::quadratic(q.clone(), -c), constraints);
    active_set::solve(&problem, start)
}
