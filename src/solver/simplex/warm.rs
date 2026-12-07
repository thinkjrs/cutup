//! Warm starts: a later solve from the basis an earlier one ended at.

use super::Status;
use super::perturbation::PERTURBATION;
use super::pivots::{Perturbation, State};
use super::{Outcome, crossed, scaled};
use crate::solver::Steps;
use nalgebra::{DMatrix, DVector};

/// Where a solve ended: each row's basic variable and every variable's status, to start a later
/// solve from with [`Start::Warm`](super::Start::Warm).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Basis {
    pub(super) basis: Vec<usize>,
    pub(super) status: Vec<Status>,
}

impl Basis {
    /// The basis for the problem with one more row, last, and one more variable, last, that's
    /// basic in it: such as a slack for a new inequality.
    pub(crate) fn add_row(&mut self) {
        self.basis.push(self.status.len());
        self.status.push(Status::Basic);
    }
}

/// How many dual pivots a warm start takes repairing its basis, for `m` rows, before it gives
/// up for a solve from scratch. The dual pivots have no Bland's rule, as the primal ones do, so
/// a dual-degenerate basis could cycle until the iteration cap. Measured on 0.3.12, no repair
/// took more than 7 pivots in 32,498, all `MinCdar`'s, warm and cold, in its unit and property
/// tests. Past this, the warm start has cost this many pivots rather than the iteration cap's.
/// A solve from scratch has no fallback, and no cap but the iteration cap, as before.
pub(super) fn repair_cap(m: usize) -> usize {
    100 + 10 * m
}

/// A solve from `warm`, as [`Start::Warm`](super::Start::Warm) asks, or `None` if it can't
/// start or finish there, or if repairing the basis takes more than `repairs` dual pivots.
pub(super) fn from_basis(
    c: &DVector<f64>,
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    (lower, upper): (&DVector<f64>, &DVector<f64>),
    warm: &Basis,
    repairs: usize,
    steps: &mut Steps,
) -> Option<(Outcome, Option<Basis>)> {
    let (m, n) = a.shape();
    if m == 0 || warm.basis.len() != m || warm.status.len() != n || crossed(lower, upper) {
        return None;
    }
    // Each row's basic variable distinct, in range and marked basic, and no other marked so:
    // otherwise one marked basic outside the basis would be held at zero.
    let mut seen = vec![false; n];
    for &j in &warm.basis {
        if j >= n || seen[j] || warm.status[j] != Status::Basic {
            return None;
        }
        seen[j] = true;
    }
    if warm.status.iter().filter(|&&s| s == Status::Basic).count() != m {
        return None;
    }
    // Each nonbasic variable at the bound its status says, which must be finite.
    let mut x = DVector::zeros(n);
    for j in 0..n {
        x[j] = match warm.status[j] {
            Status::Lower if lower[j].is_finite() => lower[j],
            Status::Upper if upper[j].is_finite() => upper[j],
            Status::Free if !lower[j].is_finite() && !upper[j].is_finite() => 0.0,
            Status::Basic => 0.0,
            _ => return None,
        };
    }
    let (a, b, scales) = scaled(a, b);
    let mut problem = State {
        a_abs: a.abs(),
        a,
        b,
        lower: lower.clone(),
        upper: upper.clone(),
        x,
        basis: warm.basis.clone(),
        status: warm.status.clone(),
        perturbation: PERTURBATION,
        repairs,
        pivots: 0,
    };
    // The pivots it took are the caller's whether it finished here or not.
    let outcome = problem.finish(c, c, Perturbation::Repairing, &scales).ok();
    steps.simplex += problem.pivots;
    outcome
}

impl State {
    /// The basis as a start for a later solve, if every basic variable is one of the problem's
    /// first `n`, rather than an artificial one, which a later solve wouldn't have.
    pub(super) fn basis_of(&self, n: usize) -> Option<Basis> {
        self.basis.iter().all(|&j| j < n).then(|| Basis {
            basis: self.basis.clone(),
            status: self.status[..n].to_vec(),
        })
    }
}
