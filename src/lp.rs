//! The simplex method as the tests state their programs: each of these builds the problem
//! form of `minimize cᵀx subject to Ax = b and l ≤ x ≤ u`, where a bound may be infinite, and
//! solves it with [`simplex::solve`]. The methods build their own problems.

use crate::CutupError;
use crate::problem::{Constraints, Equalities, Objective, Origin, Problem};
use crate::solver::Steps;
use crate::solver::simplex::{self, Start};
use nalgebra::{DMatrix, DVector};

pub(crate) use crate::solver::simplex::Outcome;

/// `minimize cᵀx subject to Ax = b and l ≤ x ≤ u` in the problem form. Each row of `a` is an
/// equality labeled as the formulation's own, since these functions don't know which is a
/// budget or a target.
pub(crate) fn program(
    c: &DVector<f64>,
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    lower: &DVector<f64>,
    upper: &DVector<f64>,
) -> Problem {
    let mut constraints = Constraints::bounds(lower.clone(), upper.clone());
    constraints.equalities = Equalities {
        e: a.transpose(),
        b: b.clone(),
        origins: vec![Origin::Formulation; a.nrows()],
    };
    Problem::new(Objective::linear(c.clone()), constraints)
}

/// Solves `minimize cᵀx subject to Ax = b and l ≤ x ≤ u` from scratch.
///
/// # Errors
///
/// As for [`simplex::solve`].
pub(crate) fn solve(
    c: &DVector<f64>,
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    lower: &DVector<f64>,
    upper: &DVector<f64>,
) -> Result<Outcome, CutupError> {
    solve_from(c, a, b, lower, upper, &[])
}

/// [`solve`], with the variables in `at_upper` starting at their upper bound where it's
/// finite: [`Start::Cold`].
///
/// # Errors
///
/// As for [`simplex::solve`].
pub(crate) fn solve_from(
    c: &DVector<f64>,
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    lower: &DVector<f64>,
    upper: &DVector<f64>,
    at_upper: &[usize],
) -> Result<Outcome, CutupError> {
    let problem = program(c, a, b, lower, upper);
    Ok(simplex::solve(&problem, Start::Cold(at_upper), &mut Steps::default())?.0)
}

/// [`solve`], from `warm`, an earlier optimum's [`Basis`](simplex::Basis) for this problem, if
/// it can start there, returning the basis it ends at, if it can be a later start:
/// [`Start::Warm`].
///
/// # Errors
///
/// As for [`simplex::solve`].
pub(crate) fn solve_warm(
    c: &DVector<f64>,
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    lower: &DVector<f64>,
    upper: &DVector<f64>,
    warm: Option<&simplex::Basis>,
) -> Result<(Outcome, Option<simplex::Basis>), CutupError> {
    simplex::solve(
        &program(c, a, b, lower, upper),
        Start::Warm(warm),
        &mut Steps::default(),
    )
}
