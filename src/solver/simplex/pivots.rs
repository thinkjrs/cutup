//! The primal simplex method's pivots, from a basis to an optimum or to a direction in
//! which the objective falls without limit.

use super::factors::Factors;
use super::warm::Basis;
use super::{Outcome, Solution, Status};
use crate::CutupError;
use nalgebra::{DMatrix, DVector};

/// How many pivots in a row may leave `x` where it was before the bounds are perturbed, or,
/// once they can't be, Bland's rule takes over.
pub(super) const STALL: usize = 10;

/// Where [`State::minimize`] is with perturbing the bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Perturbation {
    /// The bounds are the problem's own.
    Off,
    /// Some bounds are widened.
    On,
    /// The bounds were widened and are restored, and dual pivots repair any basic variable
    /// left beyond its own.
    Repairing,
    /// The bounds are restored, every basic variable is within them or within rounding of
    /// them, and they stay as they are.
    Done,
}

/// How many pivots [`State::minimize`] takes at most, for `m` rows and `total` variables.
pub(super) fn iteration_cap(m: usize, total: usize) -> usize {
    1000 + 100 * (m + total)
}

/// A step at which a variable reaches a bound: its length, the variable, and, for a basic
/// variable, its row and the bound it reaches.
pub(super) type Block = (f64, usize, Option<(usize, Status)>);

/// A linear program in the state the simplex method moves through.
pub(super) struct State {
    pub(super) a: DMatrix<f64>,
    /// `|A|`, entrywise, for the reduced costs' tolerances.
    pub(super) a_abs: DMatrix<f64>,
    pub(super) b: DVector<f64>,
    pub(super) lower: DVector<f64>,
    pub(super) upper: DVector<f64>,
    pub(super) x: DVector<f64>,
    /// The basic variable of each row.
    pub(super) basis: Vec<usize>,
    pub(super) status: Vec<Status>,
    /// How far [`State::perturb`] widens a bound, as
    /// [`PERTURBATION`](super::perturbation::PERTURBATION) describes.
    pub(super) perturbation: f64,
    /// How many dual pivots [`State::minimize`] takes repairing the basis before it gives up
    /// with [`CutupError::NotConverged`]: [`repair_cap`](super::warm::repair_cap) for a warm
    /// start, which then falls back to a solve from scratch, and no limit for that solve.
    pub(super) repairs: usize,
    /// The pivots taken so far, primal and dual: each exchange of a basic variable, and each
    /// move of a nonbasic one to its other bound.
    pub(super) pivots: u64,
}

impl State {
    /// The solution in the problem's first `n` variables, with the multipliers `y` of the rows
    /// as [`scaled`](super::scaled) scaled them, unscaled.
    pub(super) fn solution(
        &self,
        c: &DVector<f64>,
        y: &DVector<f64>,
        scales: &DVector<f64>,
    ) -> Solution {
        let x = self.x.rows(0, c.len()).into_owned();
        Solution {
            objective: c.dot(&x),
            x,
            y: y.component_div(scales),
        }
    }

    /// Minimizes `cost` from `start`, as [`State::minimize`], and gives the outcome in the
    /// problem's own variables, `c`'s, with the basis it ends at if a later solve can start
    /// there.
    pub(super) fn finish(
        &mut self,
        c: &DVector<f64>,
        cost: &DVector<f64>,
        start: Perturbation,
        scales: &DVector<f64>,
    ) -> Result<(Outcome, Option<Basis>), CutupError> {
        Ok(match self.minimize(cost, start)? {
            None => (Outcome::Unbounded, None),
            Some(y) => {
                let solution = self.solution(c, &y, scales);
                // An optimum past what f64 holds, which bounds more than `f64::MAX` apart can
                // reach, reads as unbounded, as one at an infinite bound does in
                // [`unconstrained`].
                if solution.objective.is_finite() && solution.x.iter().all(|v| v.is_finite()) {
                    (Outcome::Optimal(solution), self.basis_of(c.len()))
                } else {
                    (Outcome::Unbounded, None)
                }
            }
        })
    }

    /// Row `row` of `B⁻¹A`, from `B⁻ᵀeᵣ`.
    pub(super) fn tableau_row(
        &self,
        row: usize,
        factors: &Factors,
    ) -> Result<DVector<f64>, CutupError> {
        let unit = DVector::from_fn(self.basis.len(), |i, _| f64::from(i == row));
        Ok(self.a.tr_mul(&factors.solve_transpose(unit)?))
    }

    /// Brings `entering`, with `d = B⁻¹aⱼ`, into the basis at `row`, the variable it replaces
    /// leaving with `leaving`'s status and value.
    pub(super) fn exchange(
        &mut self,
        row: usize,
        entering: usize,
        leaving: (Status, f64),
        d: DVector<f64>,
        factors: &mut Factors,
    ) {
        let k = self.basis[row];
        (self.status[k], self.x[k]) = leaving;
        self.status[entering] = Status::Basic;
        self.basis[row] = entering;
        factors.update(&self.a, &self.basis, row, d);
        self.pivots += 1;
    }

    /// Minimizes `costᵀx` from the current basis, returning the multipliers `y` at the
    /// optimum, or `None` if the objective decreases without limit.
    ///
    /// From [`Perturbation::Repairing`], it first brings each basic variable beyond its bounds
    /// back with dual simplex pivots, as after restoring perturbed bounds: so a basis that's
    /// optimal for the costs but not feasible, such as an earlier optimum with a new row, is a
    /// start. Then, with no bounds widened yet, it may widen them as from [`Perturbation::Off`].
    pub(super) fn minimize(
        &mut self,
        cost: &DVector<f64>,
        start: Perturbation,
    ) -> Result<Option<DVector<f64>>, CutupError> {
        let (m, total) = self.a.shape();
        // Pivots in a row that didn't move x. Past a few, the bounds are widened, or if they
        // can't be, Bland's rule takes over until one does: only a run of such pivots can
        // cycle, and Bland's can't.
        let mut stalled = 0;
        let mut repairs = 0;
        let mut factors = Factors::new(&self.a, &self.basis);
        // The problem's own bounds, to restore after perturbing them, and which variables'
        // bounds are widened.
        let (lower, upper) = (self.lower.clone(), self.upper.clone());
        let mut perturbed = vec![false; total];
        let mut perturbation = start;
        for _ in 0..iteration_cap(m, total) {
            // The basic variables from the nonbasic ones, which sit exactly at their bounds.
            let nonbasic = DVector::from_fn(total, |j, _| {
                if self.status[j] == Status::Basic {
                    0.0
                } else {
                    self.x[j]
                }
            });
            let x_basis = factors.solve(&(&self.b - &self.a * nonbasic))?;
            for (i, &j) in self.basis.iter().enumerate() {
                self.x[j] = x_basis[i];
            }
            // Bᵀy = c_B from the same factors.
            let cost_basis = DVector::from_fn(m, |i, _| cost[self.basis[i]]);
            let y = factors.solve_transpose(cost_basis)?;
            let reduced = cost - self.a.tr_mul(&y);

            // Restoring the bounds moves the basic variables, and can leave some beyond theirs.
            // The basis is still optimal for the costs, which haven't changed, so dual simplex
            // pivots repair it, each keeping it optimal. One beyond its bound only by rounding
            // may have no variable to enter, and is left there.
            if perturbation == Perturbation::Repairing {
                if self.repair(&reduced, &mut factors)? {
                    repairs += 1;
                    if repairs > self.repairs {
                        return Err(CutupError::NotConverged);
                    }
                    stalled = 0;
                    continue;
                }
                // A warm start never widened any bounds, so it may still widen them on a
                // degenerate vertex rather than leave each stall to Bland's rule.
                perturbation = if perturbed.contains(&true) {
                    Perturbation::Done
                } else {
                    Perturbation::Off
                };
            }
            // A run of pivots that don't move x is on a degenerate vertex, where basic variables
            // sit at their bounds. Widening those bounds, each by a different amount, moves the
            // vertex apart, so later steps move x. Only when the run reaches STALL: past it,
            // Bland's rule has taken over, and widening a variable it brought into the basis
            // would hand the run back to Dantzig's, which can cycle.
            if stalled == STALL
                && matches!(perturbation, Perturbation::Off | Perturbation::On)
                && self.perturb(&mut perturbed)
            {
                perturbation = Perturbation::On;
                stalled = 0;
            }

            // The variable that improves the objective fastest, and the direction it moves in
            // (Dantzig's rule), or while stalled the lowest-indexed one (Bland's). Each reduced
            // cost cⱼ − aⱼᵀy is a difference of terms up to |cⱼ| + |aⱼ|ᵀ|y|, so it only counts
            // beyond rounding of that: a single tolerance would stop early on variables whose
            // terms are all small, as for an asset whose returns are orders of magnitude below
            // the others'. But never below rounding of the problem as a whole, which such a
            // variable can't tell apart from a true reduced cost: entering on that noise moves
            // nothing, and pivots on rounding.
            let magnitude = cost.abs() + self.a_abs.tr_mul(&y.abs());
            let floor = 1e-14 * magnitude.amax();
            let improving = (0..total).filter_map(|j| {
                let tolerance = (1e-9 * magnitude[j]).max(floor);
                let movable = self.upper[j] > self.lower[j];
                match self.status[j] {
                    Status::Lower if movable && reduced[j] < -tolerance => Some((j, 1.0)),
                    Status::Upper if movable && reduced[j] > tolerance => Some((j, -1.0)),
                    Status::Free if reduced[j].abs() > tolerance => Some((j, -reduced[j].signum())),
                    _ => None,
                }
            });
            let entering = if stalled < STALL {
                improving.max_by(|p, q| reduced[p.0].abs().total_cmp(&reduced[q.0].abs()))
            } else {
                improving.min_by_key(|p| p.0)
            };
            // The optimum is confirmed, and `x` and `y` returned, only from fresh factors, so
            // the eta matrices' rounding never reaches the solution.
            let Some((j, sign)) = entering else {
                if perturbation == Perturbation::On {
                    self.restore(&lower, &upper);
                    perturbation = Perturbation::Repairing;
                    continue;
                }
                if factors.etas.is_empty() {
                    return Ok(Some(y));
                }
                factors = Factors::new(&self.a, &self.basis);
                continue;
            };

            // Moving x_j by sign·t moves the basic variables by t·change, with d = B⁻¹aⱼ.
            let d = factors.solve(&self.a.column(j).into_owned())?;
            let change = d.scale(-sign);
            let pivot = 1e-9 * change.amax();
            // The step at which each variable reaches a bound, the entering one included, by
            // variable index: the smallest step wins, and among equal steps the lowest index.
            // Changes within rounding of zero don't block, so that a pivot is never on noise.
            // The entering variable blocks itself at its other bound whenever both are finite.
            // Bounds more than `f64::MAX` apart give a range of infinity, which blocks only if
            // nothing else does: it still isn't unbounded.
            let own = (self.lower[j].is_finite() && self.upper[j].is_finite())
                .then(|| (self.upper[j] - self.lower[j], j, None));
            // A step is never negative, and a step of zero is +0. `total_cmp` puts -0 before
            // +0, and `f64::max(-0.0, 0.0)` is either zero depending on the target, the
            // compiler and the optimization level: -0 unoptimized on x86_64 and wasm with Rust
            // 1.92, +0 on arm64. A -0 step would win a tie that the lowest index should, and
            // the same problem could end at another vertex.
            let step = |gap: f64, rate: f64| {
                let step = gap / rate;
                if step > 0.0 { step } else { 0.0 }
            };
            let ratio = |i: usize, counts: &dyn Fn(f64) -> bool| {
                let k = self.basis[i];
                let d = change[i];
                if d < 0.0 && counts(d) && self.lower[k].is_finite() {
                    Some((
                        step(self.x[k] - self.lower[k], -d),
                        k,
                        Some((i, Status::Lower)),
                    ))
                } else if d > 0.0 && counts(d) && self.upper[k].is_finite() {
                    Some((
                        step(self.upper[k] - self.x[k], d),
                        k,
                        Some((i, Status::Upper)),
                    ))
                } else {
                    None
                }
            };
            let smallest = |candidates: Vec<Block>| {
                candidates
                    .into_iter()
                    .chain(own)
                    .min_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)))
            };
            let mut blocking = smallest(
                (0..m)
                    .filter_map(|i| ratio(i, &|d| d.abs() > pivot))
                    .collect(),
            );
            // But a change that small still moves its variable, and a long enough step can
            // carry it past a bound. If one would end up beyond rounding of its bound, it
            // blocks too.
            let step = blocking.map_or(f64::INFINITY, |(step, _, _)| step);
            let overshoots = |i: usize| {
                let k = self.basis[i];
                let next = self.x[k] + step * change[i];
                let slack = 1e-12 * self.x[k].abs().max(1.0);
                change[i] != 0.0 && (next < self.lower[k] - slack || next > self.upper[k] + slack)
            };
            if (0..m).any(|i| change[i].abs() <= pivot && overshoots(i)) {
                // With nothing else to block the step, only a change that small stops it
                // running off without limit, and the eta matrices' rounding can make one where
                // the change is nothing: then pivoting on it leaves the basis singular. So such
                // a block, like unboundedness, counts only from fresh factors. An entering
                // variable's range that overflows blocks only if nothing else does, so it
                // counts as nothing blocking here.
                if blocking.is_none_or(|(step, _, _)| step.is_infinite())
                    && !factors.etas.is_empty()
                {
                    factors = Factors::new(&self.a, &self.basis);
                    continue;
                }
                blocking = smallest(
                    (0..m)
                        .filter_map(|i| ratio(i, &|d| d.abs() > pivot || overshoots(i)))
                        .collect(),
                );
            }
            // Unboundedness, like the optimum, is declared only from fresh factors: the eta
            // matrices' rounding could hide a change that blocks.
            let Some((step, _, leaving)) = blocking else {
                if factors.etas.is_empty() {
                    return Ok(None);
                }
                factors = Factors::new(&self.a, &self.basis);
                continue;
            };
            // Nor does a step of infinity, where only an overflowing range blocks: the same
            // rounding could hide a change that stops it sooner.
            if step.is_infinite() && !factors.etas.is_empty() {
                factors = Factors::new(&self.a, &self.basis);
                continue;
            }

            // A step stalls when the leaving variable moves within rounding of nothing. The
            // basic variables are recomputed each pivot, so even a degenerate step comes out
            // as noise rather than exactly zero.
            let stalls = leaving.is_some_and(|(row, _)| {
                let k = self.basis[row];
                step * change[row].abs() <= 1e-12 * self.x[k].abs().max(1.0)
            });
            stalled = if stalls { stalled + 1 } else { 0 };
            self.pivots += 1;
            // The entering variable is set here only if it reaches its other bound: if it
            // enters the basis, the next pivot solves for it with the other basic variables.
            match leaving {
                // The entering variable reaches its other bound before anything blocks it.
                None => {
                    self.status[j] = if sign > 0.0 {
                        Status::Upper
                    } else {
                        Status::Lower
                    };
                    self.x[j] = if sign > 0.0 {
                        self.upper[j]
                    } else {
                        self.lower[j]
                    };
                }
                Some((row, side)) => {
                    let k = self.basis[row];
                    self.status[k] = side;
                    self.x[k] = match side {
                        Status::Upper => self.upper[k],
                        _ => self.lower[k],
                    };
                    self.status[j] = Status::Basic;
                    self.basis[row] = j;
                    factors.update(&self.a, &self.basis, row, d);
                }
            }
        }
        Err(CutupError::NotConverged)
    }
}
