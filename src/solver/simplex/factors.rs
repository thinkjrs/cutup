//! The basis's factors: an LU factorization of an earlier basis, updated by eta matrices.

use crate::CutupError;
use nalgebra::{DMatrix, DVector, Dyn, LU};

/// How many eta matrices the basis's factors may carry before it's factored afresh.
pub(super) const REFACTOR: usize = 32;

/// The basis `B` as the LU factors of an earlier basis `B₀` times eta matrices `E₁ ⋯ Eₖ`, so
/// `B = B₀E₁⋯Eₖ`. Each `Eᵢ` is the identity with column `r` replaced by `d`, the entering
/// column in the basis before it, `B⁻¹aⱼ`, with `r` the row it entered at.
pub(super) struct Factors {
    pub(super) lu: LU<f64, Dyn, Dyn>,
    /// `lu`'s `L` and `U`, unpacked once rather than copied out on every transposed solve.
    pub(super) l: DMatrix<f64>,
    pub(super) u: DMatrix<f64>,
    pub(super) etas: Vec<(usize, DVector<f64>)>,
}

impl Factors {
    /// Factors the columns of `a` in `basis`.
    pub(super) fn new(a: &DMatrix<f64>, basis: &[usize]) -> Self {
        let lu = a.select_columns(basis).lu();
        Factors {
            l: lu.l(),
            u: lu.u(),
            lu,
            etas: Vec::new(),
        }
    }

    /// The factors of `basis`, whose column at `row` was just replaced by one with `d = B⁻¹aⱼ`
    /// in the basis before: one more eta matrix, or a fresh factorization once [`REFACTOR`]
    /// have built up. An eta matrix divides by its pivot `dᵣ`, so one below `1e-6` of the
    /// column's largest entry would amplify rounding by over a million in every later solve,
    /// and the new basis is factored afresh then too.
    pub(super) fn update(
        &mut self,
        a: &DMatrix<f64>,
        basis: &[usize],
        row: usize,
        d: DVector<f64>,
    ) {
        if self.etas.len() >= REFACTOR || d[row].abs() <= 1e-6 * d.amax() {
            *self = Factors::new(a, basis);
        } else {
            self.etas.push((row, d));
        }
    }

    /// `B⁻¹b`: `B₀⁻¹b`, then each `Eᵢ⁻¹` in turn.
    pub(super) fn solve(&self, b: &DVector<f64>) -> Result<DVector<f64>, CutupError> {
        let mut x = self.lu.solve(b).ok_or(CutupError::NotConverged)?;
        for (r, d) in &self.etas {
            let pivot = x[*r] / d[*r];
            x.axpy(-pivot, d, 1.0);
            x[*r] = pivot;
        }
        Ok(x)
    }

    /// `B⁻ᵀc`: each `Eᵢ⁻ᵀ` from the last, then `B₀⁻ᵀ`. `Eᵢᵀ` is the identity with row `r`
    /// replaced by `dᵀ`, so only entry `r` changes, to `(cᵣ − Σ_{i≠r} dᵢcᵢ) / dᵣ`.
    pub(super) fn solve_transpose(&self, c: DVector<f64>) -> Result<DVector<f64>, CutupError> {
        let mut y = c;
        for (r, d) in self.etas.iter().rev() {
            let others = d.dot(&y) - d[*r] * y[*r];
            y[*r] = (y[*r] - others) / d[*r];
        }
        // PB₀ = LU, so B₀ᵀ = UᵀLᵀP, solved by two triangular solves and the inverse
        // permutation.
        if !(self.u.tr_solve_upper_triangular_mut(&mut y)
            && self.l.tr_solve_lower_triangular_mut(&mut y))
        {
            return Err(CutupError::NotConverged);
        }
        self.lu.p().inv_permute_rows(&mut y);
        Ok(y)
    }
}
