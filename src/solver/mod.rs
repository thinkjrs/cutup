//! The solvers: each takes a problem in the problem form, or the parts of one it handles.

pub(crate) mod active_set;
pub(crate) mod cuts;
pub(crate) mod newton;
pub(crate) mod simplex;

/// The steps the solvers take, by solver, counted as they go: what a run's caller hands each
/// solve, so that the counts of every program a method solves add up, the ones that end in an
/// error among them.
///
/// The counts are the same for the same input on the same target.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Steps {
    /// The active set's iterations: each solve of the equality-constrained problem in the free
    /// variables, each move along a direction of zero curvature, and each pass at a vertex,
    /// where no variable is free to solve for.
    pub(crate) active_set: u64,
    /// The simplex method's pivots, primal and dual: each exchange of a basic variable, and
    /// each move of a nonbasic one to its other bound.
    pub(crate) simplex: u64,
    /// Newton's method's iterations, the last among them, which may only find that there's no
    /// further to go.
    pub(crate) newton: u64,
}
