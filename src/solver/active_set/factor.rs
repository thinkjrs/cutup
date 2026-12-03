//! The free variables' Cholesky factor, updated a variable at a time as the active set
//! changes.

use super::kkt::{Solution, kkt_residual, within_rounding};
use nalgebra::{Cholesky, DMatrix, DVector, Dyn};

/// The pivot `Lᵢᵢ²` of a Cholesky factor below which [`Factoring`] counts `Q`'s block on the
/// free variables as singular, leaving it to [`solve_noisy_kkt`](super::kkt::solve_noisy_kkt).
/// In [`Units`](super::kkt::Units), `Q` has a unit diagonal, so this is relative. It's `2⁻²⁶`,
/// about `1.5e-8`.
///
/// The smallest pivot only bounds the smallest eigenvalue from above, so a block can pass with
/// an eigenvalue below [`solve_noisy_kkt`](super::kkt::solve_noisy_kkt)'s cutoff, whose
/// direction that would treat as zero curvature. The factored solve then takes the block as
/// nonsingular, and [`within_rounding`] checks its solution.
pub(super) const PIVOT_FLOOR: f64 = 1.0 / 67_108_864.0;

/// Whether every pivot of `cholesky` is at least [`PIVOT_FLOOR`]. A NaN pivot isn't.
pub(super) fn positive_definite(cholesky: &Cholesky<f64, Dyn>) -> bool {
    cholesky
        .l_dirty()
        .diagonal()
        .iter()
        .all(|&p| p * p >= PIVOT_FLOOR)
}

/// A Cholesky factor `LLᵀ` of `Q`'s block on
/// [`solve_piecewise_in_units`](super::solve_piecewise_in_units)' free variables, kept from one
/// iteration to the next. The free set usually gains or loses one variable an iteration, and
/// updating `L` for that costs `O(k²)` for `k` free variables, where a fresh factor, or
/// [`solve_noisy_kkt`](super::kkt::solve_noisy_kkt)'s eigendecomposition, costs `O(k³)`.
pub(super) struct Factoring {
    /// The free variables in increasing order, and the factor of their block.
    pub(super) factor: Option<(Vec<usize>, Cholesky<f64, Dyn>)>,
    /// The last free set whose block was singular, or nearly so. Every set containing it is
    /// too, since every principal block of a positive definite matrix is positive definite.
    pub(super) singular: Option<Vec<usize>>,
    /// How many factors were computed afresh rather than updated.
    #[cfg(test)]
    pub(super) factorizations: usize,
}

impl Factoring {
    pub(super) fn new() -> Self {
        Factoring {
            factor: None,
            singular: None,
            #[cfg(test)]
            factorizations: 0,
        }
    }

    /// The factor of `q`'s block on `indices`, which are in increasing order, or `None` if
    /// that block is singular or nearly so. It's updated from the last one where [`updated`]
    /// can, and otherwise computed afresh unless the block contains the last singular one. An
    /// update that finds the block singular is retried afresh too, since over many updates the
    /// factor drifts by rounding.
    pub(super) fn update(
        &mut self,
        q: &DMatrix<f64>,
        indices: &[usize],
    ) -> Option<&Cholesky<f64, Dyn>> {
        let updated = self
            .factor
            .take()
            .and_then(|(held, cholesky)| updated(q, held, cholesky, indices));
        let factor = match updated {
            Some(cholesky) => cholesky,
            None => {
                let contains_singular = self
                    .singular
                    .as_ref()
                    .is_some_and(|s| s.iter().all(|i| indices.binary_search(i).is_ok()));
                if contains_singular {
                    return None;
                }
                #[cfg(test)]
                {
                    self.factorizations += 1;
                }
                let block = q.select_rows(indices).select_columns(indices);
                let Some(cholesky) = Cholesky::new(block).filter(positive_definite) else {
                    self.singular = Some(indices.to_vec());
                    return None;
                };
                cholesky
            }
        };
        Some(&self.factor.insert((indices.to_vec(), factor)).1)
    }

    /// Drops the factor, as when its solution missed [`within_rounding`], which a factor drifted
    /// over many updates can, so that the next one is computed afresh.
    pub(super) fn reset(&mut self) {
        self.factor = None;
    }
}

/// `cholesky`, the factor of `q`'s block on `held`, updated to the block on `indices`, both in
/// increasing order: each variable that left is removed, then each that joined is inserted,
/// each in `O(k²)`. `None` if an insertion makes the block singular, or nearly so; stopping
/// there also keeps the next insertion from solving with a zero pivot, which panics.
///
/// Also `None`, for a fresh factor instead, if more than a sixth of `indices` join: `j`
/// insertions into a block of `k` cost about `2jk²`, and a fresh factor `k³/3`. That happens
/// when every variable is freed at once.
pub(super) fn updated(
    q: &DMatrix<f64>,
    mut held: Vec<usize>,
    mut cholesky: Cholesky<f64, Dyn>,
    indices: &[usize],
) -> Option<Cholesky<f64, Dyn>> {
    let joining = indices
        .iter()
        .filter(|i| held.binary_search(i).is_err())
        .count();
    if 6 * joining > indices.len() {
        return None;
    }
    for position in (0..held.len()).rev() {
        if indices.binary_search(&held[position]).is_err() {
            cholesky = cholesky.remove_column(position);
            held.remove(position);
        }
    }
    // What is left is in `indices` in order, so each joining variable goes in at its position
    // there.
    for (position, &i) in indices.iter().enumerate() {
        if held.get(position) != Some(&i) {
            held.insert(position, i);
            let column = DVector::from_iterator(held.len(), held.iter().map(|&j| q[(j, i)]));
            cholesky = cholesky.insert_column(position, column);
            if !positive_definite(&cholesky) {
                return None;
            }
        }
    }
    Some(cholesky)
}

/// [`solve_noisy_kkt`](super::kkt::solve_noisy_kkt)'s problem for a positive definite `K` with
/// Cholesky factor `LLᵀ`, by the range-space method (Nocedal and Wright, 2006, §16.2): with `W
/// = L⁻¹E` and `h = L⁻¹c`, the multipliers solve `WᵀWλ = Wᵀh − b`, and `x = L⁻ᵀ(h − Wλ)`.
/// `None` if `E`'s columns are dependent, or nearly so, since the multipliers aren't unique
/// then, or if the solution fails [`within_rounding`]: the caller solves the problem with
/// [`solve_noisy_kkt`](super::kkt::solve_noisy_kkt) instead.
pub(super) fn solve_factored(
    cholesky: &Cholesky<f64, Dyn>,
    (k, c, e, b): (&DMatrix<f64>, &DVector<f64>, &DMatrix<f64>, &DVector<f64>),
    noise: f64,
) -> Option<Solution> {
    let l = cholesky.l_dirty();
    let mut w = l.solve_lower_triangular(e)?;
    // Each column of W at unit length, so that `WᵀW` has a unit diagonal and PIVOT_FLOOR is
    // relative to it, as it is for Q; the multipliers scale back by the lengths. A zero
    // column becomes NaN, which no factor accepts.
    let lengths = DVector::from_iterator(w.ncols(), w.column_iter().map(|column| column.norm()));
    for (mut column, length) in w.column_iter_mut().zip(lengths.iter()) {
        column /= *length;
    }
    let gram = Cholesky::new(w.transpose() * &w).filter(positive_definite)?;
    let solve = |c: &DVector<f64>, b: &DVector<f64>| -> Option<Solution> {
        let h = l.solve_lower_triangular(c)?;
        let scaled = gram.solve(&(w.transpose() * &h - b.component_div(&lengths)));
        let x = l.tr_solve_lower_triangular(&(h - &w * &scaled))?;
        Some((x, scaled.component_div(&lengths)))
    };
    let (x, multipliers) = solve(c, b)?;
    // `WᵀW` squares the conditioning of `W`, so where `E`'s columns are close to parallel, as
    // a budget and a target return on similar means are, `Eᵀx = b` holds only to that
    // conditioning. One step of iterative refinement, solving for the residuals, brings it to
    // rounding.
    let (dx, dm) = solve(&(c - k * &x - e * &multipliers), &(b - e.transpose() * &x))?;
    let (x, multipliers) = (x + dx, multipliers + dm);
    within_rounding(kkt_residual((k, c, e, b), &x, &multipliers, noise))?
        .then_some((x, multipliers))
}
