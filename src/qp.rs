//! The active set as the methods call it: each of these builds the problem form of
//! `minimize ½xᵀQx − cᵀx + Σᵢ κᵢ|xᵢ − aᵢ| subject to Eᵀx = b`, the bounds and their rows, and
//! any turnover cap, and solves it with [`active_set::solve`].

use crate::CutupError;
use crate::problem::{self, Constraints, Equalities, Objective, Origin, Problem};
use crate::solver::active_set;
use nalgebra::{DMatrix, DVector};

pub(crate) use crate::solver::active_set::{
    Bounds, Kinks, Rows, norm, search_multiplier, solve_kkt, sum_rounding,
};

/// The problem form of `minimize ½xᵀQx − cᵀx + Σᵢ κᵢ|xᵢ − aᵢ| subject to Eᵀx = b` and
/// `bounds`, with the turnover capped at `cap` if it's given. Each of the bounds' rows is a
/// group's, in order, as resolving `WeightBounds` makes them. The equalities are labeled as the
/// formulation's, since these functions don't know which is a budget or a target: the methods
/// label them once they build the form themselves, in 1.0.5.
fn program(
    (q, c, e, b): (&DMatrix<f64>, &DVector<f64>, &DMatrix<f64>, &DVector<f64>),
    bounds: &Bounds,
    kinks: Option<&Kinks>,
    cap: Option<f64>,
) -> Problem {
    let mut objective = Objective::quadratic(q.clone(), -c);
    objective.kinks = kinks.cloned();
    let mut constraints = Constraints::bounds(bounds.lower.clone(), bounds.upper.clone());
    constraints.equalities = Equalities {
        e: e.clone(),
        b: b.clone(),
        origins: vec![Origin::Formulation; e.ncols()],
    };
    constraints.rows = problem::Rows {
        a: bounds.rows.a.clone(),
        lower: bounds.rows.lower.clone(),
        upper: bounds.rows.upper.clone(),
        origins: (0..bounds.rows.a.ncols()).map(Origin::Group).collect(),
    };
    constraints.turnover = cap;
    Problem::new(objective, constraints)
}

/// Solves `minimize ½xᵀQx − cᵀx subject to Eᵀx = b and l ≤ x ≤ u`, and the bounds' [`Rows`],
/// for a positive semidefinite `Q`, starting from `start`, which must be feasible.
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
    active_set::solve(&program((q, c, e, b), bounds, None, None), start)
}

/// [`solve_bounded`] with the costs `κᵢ|xᵢ − aᵢ|` of `kinks` added to the objective.
///
/// # Errors
///
/// As for [`active_set::solve`].
pub(crate) fn solve_piecewise(
    q: &DMatrix<f64>,
    c: &DVector<f64>,
    e: &DMatrix<f64>,
    b: &DVector<f64>,
    bounds: &Bounds,
    kinks: &Kinks,
    start: DVector<f64>,
) -> Result<DVector<f64>, CutupError> {
    active_set::solve(&program((q, c, e, b), bounds, Some(kinks), None), start)
}

/// [`solve_piecewise`] with the turnover `Σᵢ|xᵢ − aᵢ|` capped at `cap`, `a` being the kinks'
/// points. The caller checks that some feasible `x` turns over at most `cap`.
///
/// # Errors
///
/// As for [`active_set::solve`].
pub(crate) fn solve_turnover_capped(
    q: &DMatrix<f64>,
    c: &DVector<f64>,
    e: &DMatrix<f64>,
    b: &DVector<f64>,
    bounds: &Bounds,
    (kinks, cap): (&Kinks, f64),
    start: DVector<f64>,
) -> Result<DVector<f64>, CutupError> {
    active_set::solve(
        &program((q, c, e, b), bounds, Some(kinks), Some(cap)),
        start,
    )
}
