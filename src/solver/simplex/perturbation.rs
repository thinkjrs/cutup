//! Perturbation: widening the basic variables' bounds on a degenerate vertex, restoring
//! them at the optimum, and the dual pivots that bring back a variable left beyond them.

use super::Status;
use super::factors::Factors;
use super::pivots::State;
use crate::CutupError;
use nalgebra::DVector;

/// How far [`State::perturb`] widens a bound `l`, relative to `max(1, |l|)`: between this and
/// twice it, different for each bound. Far above rounding, so that the steps it allows count
/// as moving `x`, and small enough that restoring the bounds seldom leaves a basic variable
/// beyond one.
pub(super) const PERTURBATION: f64 = 1e-7;

impl State {
    /// Widens the finite bounds of each basic variable not yet perturbed, returning whether
    /// any had a finite bound to widen. Each bound `l` moves out by `self.perturbation` times
    /// `max(1, |l|)` times a factor from 1 to 2 that differs from bound to bound, so that no two
    /// variables reach their bounds on the same step. Widening keeps `x` within them, and a
    /// finite bound finite: one that would widen past what an f64 holds stops at `±f64::MAX`.
    pub(super) fn perturb(&mut self, perturbed: &mut [bool]) -> bool {
        // The fractional parts of the multiples of an irrational number spread evenly over
        // [0, 1).
        let spread = |k: usize| 1.0 + (k as f64 * std::f64::consts::SQRT_2).fract();
        let mut any = false;
        for &j in &self.basis {
            if perturbed[j] {
                continue;
            }
            perturbed[j] = true;
            if self.lower[j].is_finite() {
                let widening = self.perturbation * spread(2 * j) * self.lower[j].abs().max(1.0);
                self.lower[j] = (self.lower[j] - widening).max(f64::MIN);
                any = true;
            }
            if self.upper[j].is_finite() {
                let widening = self.perturbation * spread(2 * j + 1) * self.upper[j].abs().max(1.0);
                self.upper[j] = (self.upper[j] + widening).min(f64::MAX);
                any = true;
            }
        }
        any
    }

    /// Restores the problem's own bounds, moving each nonbasic variable back onto its bound.
    pub(super) fn restore(&mut self, lower: &DVector<f64>, upper: &DVector<f64>) {
        self.lower.copy_from(lower);
        self.upper.copy_from(upper);
        for j in 0..self.x.len() {
            match self.status[j] {
                Status::Lower => self.x[j] = lower[j],
                Status::Upper => self.x[j] = upper[j],
                Status::Basic | Status::Free => {}
            }
        }
    }

    /// The row of the basic variable furthest beyond one of its bounds, relative to
    /// `max(1, |x|)`, and how far, if any is beyond it by more than `1e-12` of that.
    pub(super) fn most_infeasible(&self) -> Option<(usize, f64)> {
        let beyond = |i: usize| {
            let k = self.basis[i];
            (self.lower[k] - self.x[k]).max(self.x[k] - self.upper[k]) / self.x[k].abs().max(1.0)
        };
        (0..self.basis.len())
            .map(|i| (i, beyond(i)))
            .filter(|&(_, excess)| excess > 1e-12)
            .max_by(|p, q| p.1.total_cmp(&q.1))
    }

    /// After the bounds are restored, a dual pivot on the basic variable furthest beyond its
    /// bounds, if any is beyond rounding of them, returning whether it took one. If none can
    /// enter, one within `1e-9` of `max(1, |x|)` is left there.
    ///
    /// # Errors
    ///
    /// [`CutupError::NotConverged`] if a basis can't be factored, or if nothing can bring back
    /// a basic variable further beyond its bound than that.
    pub(super) fn repair(
        &mut self,
        reduced: &DVector<f64>,
        factors: &mut Factors,
    ) -> Result<bool, CutupError> {
        let Some((row, excess)) = self.most_infeasible() else {
            return Ok(false);
        };
        if self.dual_pivot(row, reduced, factors)? {
            return Ok(true);
        }
        if excess > 1e-9 {
            return Err(CutupError::NotConverged);
        }
        Ok(false)
    }

    /// One pivot of the dual simplex method: the basic variable at `row`, beyond a bound, leaves
    /// the basis at that bound, and the nonbasic variable that enters is the one that keeps
    /// every reduced cost's sign, so the basis stays optimal for the costs.
    ///
    /// Row `row` of `B⁻¹A` is `α = Aᵀρ`, with `ρ = B⁻ᵀeᵣ`. Moving a nonbasic `xⱼ` by `t` moves
    /// the leaving variable by `−αⱼt`, so `xⱼ` can bring it back only if it's free to move the
    /// way that takes. The reduced costs then change by `−(dⱼ/αⱼ)α`, so the one with the
    /// smallest `|dⱼ/αⱼ|` enters: any other would push it past zero.
    ///
    /// Returns whether it pivoted. No variable can bring the leaving one back only if the
    /// problem is infeasible, which after phase 1 only rounding can make it.
    ///
    /// # Errors
    ///
    /// [`CutupError::NotConverged`] if a basis can't be factored.
    pub(super) fn dual_pivot(
        &mut self,
        row: usize,
        reduced: &DVector<f64>,
        factors: &mut Factors,
    ) -> Result<bool, CutupError> {
        let k = self.basis[row];
        // The bound the leaving variable is brought back to, and whether that's up.
        let bound = self.x[k].max(self.lower[k]).min(self.upper[k]);
        let rises = (bound - self.x[k]).is_sign_positive();
        let alpha = self.tableau_row(row, factors)?;
        let pivot = 1e-9 * alpha.amax();
        let Some(entering) = (0..self.x.len())
            .filter(|&j| alpha[j].abs() > pivot)
            .filter(|&j| {
                // The direction xⱼ must move in: against αⱼ to raise the leaving variable.
                let up = alpha[j].is_sign_negative() == rises;
                let movable = self.upper[j] > self.lower[j];
                match self.status[j] {
                    Status::Lower => movable && up,
                    Status::Upper => movable && !up,
                    Status::Free => true,
                    Status::Basic => false,
                }
            })
            .min_by(|&p, &q| {
                (reduced[p] / alpha[p])
                    .abs()
                    .total_cmp(&(reduced[q] / alpha[q]).abs())
                    .then(alpha[q].abs().total_cmp(&alpha[p].abs()))
                    .then(p.cmp(&q))
            })
        else {
            return Ok(false);
        };

        let d = factors.solve(&self.a.column(entering).into_owned())?;
        let side = if rises { Status::Lower } else { Status::Upper };
        self.exchange(row, entering, (side, bound), d, factors);
        Ok(true)
    }
}
