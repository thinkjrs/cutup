//! A solve from scratch: phase 1 from artificial variables, which finds a feasible basis
//! or that there's none, then phase 2 from it.

use super::factors::Factors;
use super::pivots::{Perturbation, State};
use super::warm::Basis;
use super::{Outcome, Solution, Status, crossed, scaled};
use crate::CutupError;
use crate::solver::Steps;
use nalgebra::{DMatrix, DVector};

/// A solve from scratch, as [`Start::Cold`](super::Start::Cold) asks, widening bounds on a
/// degenerate vertex by `perturbation` rather than
/// [`PERTURBATION`](super::perturbation::PERTURBATION), so that a test can widen them enough
/// that restoring them breaks some. Its pivots count in `steps` however it ends.
pub(super) fn solve_perturbing(
    c: &DVector<f64>,
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    (lower, upper): (&DVector<f64>, &DVector<f64>),
    at_upper: &[usize],
    perturbation: f64,
    steps: &mut Steps,
) -> Result<(Outcome, Option<Basis>), CutupError> {
    let (m, n) = a.shape();
    if crossed(lower, upper) {
        return Ok((Outcome::Infeasible, None));
    }
    if m == 0 {
        return Ok((unconstrained(c, lower, upper), None));
    }
    let (a, b, scales) = scaled(a, b);
    let (a, b) = (&a, &b);
    // Nonbasic variables start at a finite bound, the upper one if asked and it's finite, or at
    // zero if they have none. One rule gives both the value and the status, so they agree.
    let mut asked_upper = vec![false; n];
    for &j in at_upper {
        asked_upper[j] = true;
    }
    let (start, start_status): (Vec<f64>, Vec<Status>) = (0..n)
        .map(|j| match (lower[j].is_finite(), upper[j].is_finite()) {
            (_, true) if asked_upper[j] => (upper[j], Status::Upper),
            (true, _) => (lower[j], Status::Lower),
            (false, true) => (upper[j], Status::Upper),
            (false, false) => (0.0, Status::Free),
        })
        .unzip();
    let start = DVector::from_vec(start);
    let residual = b - a * &start;
    // Artificial variable i carries row i's residual, with the sign that makes it nonnegative.
    let mut columns = a.clone().resize_horizontally(n + m, 0.0);
    for i in 0..m {
        columns[(i, n + i)] = if residual[i] < 0.0 { -1.0 } else { 1.0 };
    }
    let mut problem = State {
        a_abs: columns.abs(),
        a: columns,
        b: b.clone(),
        lower: lower.clone().resize_vertically(n + m, 0.0),
        upper: upper.clone().resize_vertically(n + m, f64::INFINITY),
        x: start.resize_vertically(n + m, 0.0),
        basis: (n..n + m).collect(),
        status: start_status
            .into_iter()
            .chain(std::iter::repeat_n(Status::Basic, m))
            .collect(),
        perturbation,
        repairs: usize::MAX,
        pivots: 0,
    };
    for i in 0..m {
        problem.x[n + i] = residual[i].abs();
    }
    let outcome = phases(&mut problem, c, (a, b), &scales);
    steps.simplex += problem.pivots;
    outcome
}

/// Phase 1 and then phase 2 from `problem`, at its first basis of artificial variables, for
/// the costs `c` on the rows `a` and `b`, which `scales` scaled.
fn phases(
    problem: &mut State,
    c: &DVector<f64>,
    (a, b): (&DMatrix<f64>, &DVector<f64>),
    scales: &DVector<f64>,
) -> Result<(Outcome, Option<Basis>), CutupError> {
    let (m, n) = a.shape();

    let phase_one = DVector::from_fn(n + m, |j, _| if j >= n { 1.0 } else { 0.0 });
    // Phase 1 is bounded below by zero, and the ratio test never lets a variable past a
    // finite bound, so it always ends at an optimum: running off without limit would take
    // an artificial variable below zero.
    let Some(_) = problem.minimize(&phase_one, Perturbation::Off)? else {
        return Err(CutupError::NotConverged);
    };
    let infeasibility: f64 = problem.x.rows(n, m).sum();
    let scale = a.amax() * problem.x.rows(0, n).amax() + b.amax();
    if infeasibility > 1e-9 * scale.max(f64::MIN_POSITIVE) {
        return Ok((Outcome::Infeasible, None));
    }
    problem.drive_out_artificials(n)?;
    for j in n..n + m {
        problem.upper[j] = 0.0;
        if problem.status[j] != Status::Basic {
            problem.x[j] = 0.0;
        }
    }

    let cost = c.clone().resize_vertically(n + m, 0.0);
    problem.finish(c, &cost, Perturbation::Off, scales)
}

/// The optimum with no constraints but the bounds: each variable at the bound its cost
/// favors, or as close to zero as its bounds allow at zero cost. Unbounded if a favored bound
/// is infinite.
fn unconstrained(c: &DVector<f64>, lower: &DVector<f64>, upper: &DVector<f64>) -> Outcome {
    let x = DVector::from_fn(c.len(), |j, _| match c[j] {
        cost if cost > 0.0 => lower[j],
        cost if cost < 0.0 => upper[j],
        _ => 0.0f64.clamp(lower[j], upper[j]),
    });
    if x.iter().any(|v| !v.is_finite()) {
        return Outcome::Unbounded;
    }
    Outcome::Optimal(Solution {
        objective: c.dot(&x),
        x,
        y: DVector::zeros(0),
    })
}

impl State {
    /// Pivots each artificial variable still basic after phase 1, the first `n` variables being
    /// the problem's own, out of the basis for one of those with an entry in its row of `B⁻¹A`.
    /// Phase 1 ended feasible, so the artificial is at zero to within its tolerance, and it
    /// leaves at zero: the pivot is made only where that moves the entering variable and every
    /// basic one by no more than rounding, so that it moves nothing. Left in, it would be basic and fixed at zero in phase 2, where a
    /// change in its row that's only rounding can be the one thing to block a step, and
    /// pivoting on it leaves the basis singular. Nor could a later solve start from a basis
    /// with it, as [`State::basis_of`] says. The entry largest in size enters, for the
    /// steadiest pivot. A row with no entry beyond rounding is a combination of the others, and
    /// keeps its artificial, which nothing then moves.
    pub(super) fn drive_out_artificials(&mut self, n: usize) -> Result<(), CutupError> {
        // Most solves end phase 1 with none basic, and need no factors for it.
        if self.basis.iter().all(|&j| j < n) {
            return Ok(());
        }
        let mut factors = Factors::new(&self.a, &self.basis);
        for row in 0..self.basis.len() {
            if self.basis[row] < n {
                continue;
            }
            // The artificial's own entry is 1.
            let alpha = self.tableau_row(row, &factors)?;
            let pivot = 1e-9 * alpha.amax();
            let Some(entering) = (0..n)
                .filter(|&j| self.status[j] != Status::Basic && alpha[j].abs() > pivot)
                .max_by(|&p, &q| alpha[p].abs().total_cmp(&alpha[q].abs()).then(q.cmp(&p)))
            else {
                continue;
            };
            // Taking the artificial the rest of the way to zero moves the entering variable by
            // δ = x_k / d_r, and each basic variable by d_i·δ.
            let d = factors.solve(&self.a.column(entering).into_owned())?;
            let delta = self.x[self.basis[row]] / d[row];
            let rounding = |change: f64, x: f64| change.abs() <= 1e-12 * x.abs().max(1.0);
            let moves_nothing = rounding(delta, self.x[entering])
                && (0..d.len()).all(|i| rounding(d[i] * delta, self.x[self.basis[i]]));
            if moves_nothing {
                self.exchange(row, entering, (Status::Lower, 0.0), d, &mut factors);
            }
        }
        Ok(())
    }
}
