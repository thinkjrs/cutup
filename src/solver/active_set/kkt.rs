//! The equality-constrained solve, `minimize ½xᵀKx − cᵀx subject to Eᵀx = b`, by the
//! null-space method, in units that give `K` a unit diagonal, and the measures of rounding
//! its checks and the active set's share.

use crate::CutupError;
use crate::eigen::SymmetricEigen;
use nalgebra::{DMatrix, DVector};

/// A solution `x` and its constraint multipliers `λ`.
pub(super) type Solution = (DVector<f64>, DVector<f64>);

/// Solves `minimize ½ xᵀKx − cᵀx subject to Eᵀx = b` for a positive semidefinite `K`,
/// returning `x` and the multipliers `λ` of the KKT system `Kx + Eλ = c`, `Eᵀx = b`.
///
/// This is the null-space method (Nocedal and Wright, 2006, §16.2). With `Y` an orthonormal
/// basis for the range of `E` and `Z` one for the null space of `Eᵀ`, the smallest feasible
/// point is `x₀ = Yu`, and every feasible point is `x₀ + Zv`. The objective is then a
/// quadratic in `v` with the positive semidefinite Hessian `ZᵀKZ`, solved with its
/// pseudo-inverse (eigenvalues below `size · ε` of the largest count as zero, matching
/// `numpy.linalg.pinv`). Since `Y` and `Z` are orthogonal, a singular `K` still gives an exact
/// optimum, the one with the smallest norm in the rescaled variables below.
///
/// The variables are first rescaled to `u = Dx`, with `D = diag(sqrt(Kᵢᵢ))`, so that `K` has
/// a unit diagonal: a covariance becomes the correlation matrix. Then neither the solution
/// nor the cutoffs depend on each variable's units, and variables whose variances are many
/// orders of magnitude apart don't lose accuracy.
///
/// The solution is then checked against the KKT system. If it doesn't satisfy it, the problem
/// has no optimum, either because the objective is unbounded or because the constraints are
/// infeasible, and `Ok(None)` is returned. If it satisfies it there but not `Eᵀx = b` in the
/// original units, the problem is too ill-conditioned to solve, and
/// [`CutupError::SingularCovariance`] is returned.
pub(crate) fn solve_kkt(
    k: &DMatrix<f64>,
    c: &DVector<f64>,
    e: &DMatrix<f64>,
    b: &DVector<f64>,
) -> Result<Option<Solution>, CutupError> {
    let units = Units::new(k, c, e, b);
    let Some((u, multipliers)) = solve_noisy_kkt(&units.k, &units.c, &units.e, &units.b, 0.0)?
    else {
        return Ok(None);
    };
    let x = checked(units.original(&u), e, b, &units.column_scales)?;
    Ok(Some((x, units.original_multipliers(&multipliers))))
}

/// `x`, if it satisfies `Eᵀx = b` in the original units: each constraint to within `1e-8` of
/// the size of its terms `|Eᵢⱼxᵢ|` and `|bⱼ|`, computed so that huge terms can't overflow, or
/// of its largest coefficient times the largest variable where that's more. The terms alone
/// are no measure where the solution leaves out what a constraint weighs: a target return of
/// 0 with one asset's expected return and the rest at 0 holds none of that asset, and its
/// term is all rounding.
///
/// [`solve_noisy_kkt`] checks its solution in [`Units`], where a variable with a near-zero variance
/// has a tiny entry in `E`. Converting back multiplies that variable's rounding by its inverse
/// scale, which can leave the constraint unmet by orders of magnitude more than the terms'
/// rounding. Such a problem is too ill-conditioned to solve, so it's
/// [`CutupError::SingularCovariance`]. `column_scales` are [`Units`]' largest entry of each
/// column of `E`.
pub(super) fn checked(
    x: DVector<f64>,
    e: &DMatrix<f64>,
    b: &DVector<f64>,
    column_scales: &[f64],
) -> Result<DVector<f64>, CutupError> {
    for ((column, &target), &scale) in e.column_iter().zip(b.iter()).zip(column_scales) {
        let terms = (column / scale).component_mul(&x);
        let target = target / scale;
        let largest = terms.amax().max(target.abs());
        if !largest.is_finite() {
            return Err(CutupError::SingularCovariance);
        }
        if largest == 0.0 {
            continue;
        }
        let residual = terms.iter().map(|t| t / largest).sum::<f64>() - target / largest;
        let size =
            terms.iter().map(|t| (t / largest).abs()).sum::<f64>() + (target / largest).abs();
        let reach = (column / scale).amax() * x.amax() / largest;
        // A NaN entry, which `amax` skips over, leaves a NaN residual that no comparison fails.
        if residual.is_nan() || residual.abs() > 1e-8 * size.max(reach) {
            return Err(CutupError::SingularCovariance);
        }
    }
    Ok(x)
}

/// A problem in `x` restated in `u = Dx`, with `D = diag(sqrt(Kᵢᵢ))`: `K` becomes
/// `D⁻¹KD⁻¹`, with a unit diagonal, and `c` and the rows of `E` are divided by `D`. Bounds on
/// `x` scale by `D` like `x`, so `x ≥ 0` is unchanged. Each column of `E` and its entry of `b`
/// are also divided by the column's largest entry first, so that the division by `D` can't
/// overflow; that scales the multipliers, which are scaled back. A zero or non-finite `Kᵢᵢ` keeps its
/// variable's scale, so a linear objective's free block or a bad input passes through.
pub(super) struct Units {
    pub(super) k: DMatrix<f64>,
    pub(super) c: DVector<f64>,
    pub(super) e: DMatrix<f64>,
    pub(super) b: DVector<f64>,
    pub(super) scales: DVector<f64>,
    pub(super) column_scales: Vec<f64>,
}

impl Units {
    pub(super) fn new(
        k: &DMatrix<f64>,
        c: &DVector<f64>,
        e: &DMatrix<f64>,
        b: &DVector<f64>,
    ) -> Self {
        Units::scaled(k, c, e, b, diagonal_scales(k))
    }

    /// [`Units::new`] with the variables' scales given.
    pub(super) fn scaled(
        k: &DMatrix<f64>,
        c: &DVector<f64>,
        e: &DMatrix<f64>,
        b: &DVector<f64>,
        scales: DVector<f64>,
    ) -> Self {
        let column_scales: Vec<f64> = e
            .column_iter()
            .map(|column| match column.amax() {
                s if s.is_finite() && s > 0.0 => s,
                _ => 1.0,
            })
            .collect();
        // Dividing by each scale in turn, so that tiny scales' product can't underflow.
        Units {
            k: DMatrix::from_fn(k.nrows(), k.ncols(), |i, j| {
                k[(i, j)] / scales[i] / scales[j]
            }),
            c: c.component_div(&scales),
            e: DMatrix::from_fn(e.nrows(), e.ncols(), |i, j| {
                e[(i, j)] / column_scales[j] / scales[i]
            }),
            b: DVector::from_fn(b.len(), |j, _| b[j] / column_scales[j]),
            scales,
            column_scales,
        }
    }

    /// `x = D⁻¹u`.
    pub(super) fn original(&self, u: &DVector<f64>) -> DVector<f64> {
        u.component_div(&self.scales)
    }

    /// The multipliers of the original constraints.
    pub(super) fn original_multipliers(&self, multipliers: &DVector<f64>) -> DVector<f64> {
        DVector::from_fn(multipliers.len(), |j, _| {
            multipliers[j] / self.column_scales[j]
        })
    }
}

/// `sqrt(Kᵢᵢ)` for each variable, or 1 where that's zero or not finite: [`Units`]' scales.
pub(super) fn diagonal_scales(k: &DMatrix<f64>) -> DVector<f64> {
    k.diagonal().map(|v| match v.sqrt() {
        s if s.is_finite() && s > 0.0 => s,
        _ => 1.0,
    })
}

/// [`solve_kkt`] for a `c` computed from terms of size up to `noise`, which may have cancelled
/// to rounding error. A residual at that rounding level isn't taken as inconsistency.
pub(super) fn solve_noisy_kkt(
    k: &DMatrix<f64>,
    c: &DVector<f64>,
    e: &DMatrix<f64>,
    b: &DVector<f64>,
    noise: f64,
) -> Result<Option<Solution>, CutupError> {
    if k.iter().chain(c.iter()).any(|x| !x.is_finite()) {
        return Err(CutupError::NonFiniteCovariance);
    }
    let problem = Scaled::new(k, e)?;
    let (k, e) = (&problem.k, &problem.e);
    let c = c / problem.k_scale;
    let b = DVector::from_fn(b.len(), |j, _| b[j] / problem.column_scales[j]);

    let constraints = NullSpace::new(e);
    let x0 = constraints.smallest_feasible(&b);
    let z = &constraints.null;
    let gradient = z.transpose() * (&c - k * &x0);
    let (eigen, cutoff) = reduced_hessian(k, z)?;
    let (range, _) = eigen.split(cutoff);
    let v = range
        .iter()
        .fold(DVector::zeros(z.ncols()), |v, (value, w)| {
            v + w * (w.dot(&gradient) / value)
        });
    let x = x0 + z * v;
    let multipliers = constraints.multipliers(&(&c - k * &x));

    let residual = kkt_residual((k, &c, e, &b), &x, &multipliers, noise / problem.k_scale);
    match within_rounding(residual) {
        None => return Err(CutupError::SingularCovariance),
        Some(false) => return Ok(None),
        Some(true) => {}
    }
    if x.iter().any(|w| !w.is_finite()) {
        return Err(CutupError::SingularCovariance);
    }
    let multipliers = DVector::from_fn(multipliers.len(), |j, _| {
        multipliers[j] * problem.k_scale / problem.column_scales[j]
    });
    Ok(Some((x, multipliers)))
}

/// Whether the positive semidefinite `k` has a direction of zero curvature that leaves `Eᵀx`
/// as it is. Along one, a minimum of `½xᵀKx − cᵀx` subject to `Eᵀx = b` is reached at more
/// points than one.
///
/// It's what [`solve_noisy_kkt`] takes for one: in [`Units`], with `K` and `E` [`Scaled`], an
/// eigenvalue of the reduced Hessian `ZᵀKZ` within [`reduced_hessian`]'s cutoff. Where the
/// constraints leave no way to move there's none, and none to speak of where `K` isn't one
/// the solver takes.
pub(crate) fn flat(k: &DMatrix<f64>, e: &DMatrix<f64>) -> bool {
    let units = Units::new(k, &DVector::zeros(k.nrows()), e, &DVector::zeros(e.ncols()));
    let Ok(problem) = Scaled::new(&units.k, &units.e) else {
        return false;
    };
    let z = NullSpace::new(&problem.e).null;
    if z.ncols() == 0 {
        return false;
    }
    reduced_hessian(&problem.k, &z).is_ok_and(|(eigen, cutoff)| !eigen.split(cutoff).1.is_empty())
}

/// How far `x` and `λ` are from solving `Kx + Eλ = c`, `Eᵀx = b`, and the size of the terms
/// that residual is a difference of: `‖K‖‖x‖ + ‖E‖(‖x‖ + ‖λ‖) + ‖c‖ + ‖b‖`, plus `noise` for a
/// `c` that may have cancelled.
pub(super) fn kkt_residual(
    (k, c, e, b): (&DMatrix<f64>, &DVector<f64>, &DMatrix<f64>, &DVector<f64>),
    x: &DVector<f64>,
    multipliers: &DVector<f64>,
    noise: f64,
) -> (f64, f64) {
    let stationarity = norm(&(k * x + e * multipliers - c));
    let feasibility = norm(&(e.transpose() * x - b));
    let x_norm = norm(x);
    let size =
        norm(k) * x_norm + norm(e) * (x_norm + norm(multipliers)) + norm(c) + norm(b) + noise;
    (stationarity + feasibility, size)
}

/// Whether a [`kkt_residual`] is within `1e-8` of the size of its terms, or `None` if either
/// overflowed. A check that overflows can't tell a solution from an inconsistent system:
/// `∞ ≤ ∞` holds, so it would pass.
pub(super) fn within_rounding((residual, size): (f64, f64)) -> Option<bool> {
    if !residual.is_finite() || !size.is_finite() {
        return None;
    }
    Some(residual <= 1e-8 * size)
}

/// The Euclidean norm of `m`'s entries, computed on `m / max|mᵢⱼ|` so that squaring entries
/// above about 1e154 doesn't overflow. Infinite or NaN if an entry is.
pub(crate) fn norm<R: nalgebra::Dim, C: nalgebra::Dim, S: nalgebra::RawStorage<f64, R, C>>(
    m: &nalgebra::Matrix<f64, R, C, S>,
) -> f64 {
    if m.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let largest = m.amax();
    if largest == 0.0 || largest.is_infinite() {
        return largest;
    }
    largest * m.iter().map(|v| (v / largest).powi(2)).sum::<f64>().sqrt()
}

/// `K` and `E` put on a comparable scale, so that the cutoffs treat them alike: `K` divided by
/// its average diagonal entry, and each column of `E` by its largest entry. Scaling `K` and `c`
/// together, or a column of `E` with its entry of `b`, leaves the solution unchanged and
/// scales the multipliers.
pub(super) struct Scaled {
    pub(super) k: DMatrix<f64>,
    pub(super) e: DMatrix<f64>,
    pub(super) k_scale: f64,
    pub(super) column_scales: Vec<f64>,
}

impl Scaled {
    pub(super) fn new(k: &DMatrix<f64>, e: &DMatrix<f64>) -> Result<Self, CutupError> {
        // A zero K, as the free block of a linear objective is, keeps scale 1.
        let average = k.trace() / k.nrows() as f64;
        let k_scale = if average == 0.0 {
            1.0
        } else if average.is_finite() && average > 0.0 {
            average
        } else {
            return Err(CutupError::SingularCovariance);
        };
        let column_scales: Vec<f64> = e
            .column_iter()
            .map(|column| match column.amax() {
                s if s > 0.0 => s,
                _ => 1.0,
            })
            .collect();
        let e = DMatrix::from_fn(e.nrows(), e.ncols(), |i, j| e[(i, j)] / column_scales[j]);
        Ok(Scaled {
            k: k / k_scale,
            e,
            k_scale,
            column_scales,
        })
    }
}

/// The eigendecomposition of the reduced Hessian `ZᵀKZ`, and the cutoff below which its
/// eigenvalues count as zero.
pub(super) fn reduced_hessian(
    k: &DMatrix<f64>,
    z: &DMatrix<f64>,
) -> Result<(SymmetricEigen, f64), CutupError> {
    let eigen =
        SymmetricEigen::new(&(z.transpose() * k * z)).ok_or(CutupError::SingularCovariance)?;
    // Relative to K as well, so that a reduced Hessian that is all rounding error is zero.
    let largest = eigen.values.amax().max(k.amax());
    let cutoff = largest * (k.nrows() + 1) as f64 * f64::EPSILON;
    Ok((eigen, cutoff))
}

/// The constraint matrix `E` as `E = YT`, with `Y` an orthonormal basis for its range, and
/// `Z` an orthonormal basis for the null space of `Eᵀ`, which completes `Y`.
///
/// `Y` comes from Gram–Schmidt with column pivoting and reorthogonalization: each step takes
/// the column of `E` with the most left over after removing the earlier basis vectors, until
/// what is left is rounding. A column that never gets taken depends on the others. `Z` comes
/// from a Householder QR of `Y`.
pub(super) struct NullSpace {
    pub(super) range: DMatrix<f64>,
    pub(super) null: DMatrix<f64>,
    /// `T`, with a row per basis vector and a column per column of `E`.
    pub(super) coefficients: DMatrix<f64>,
    /// The column of `E` each basis vector was built from, in order.
    pub(super) pivots: Vec<usize>,
}

impl NullSpace {
    pub(super) fn new(e: &DMatrix<f64>) -> Self {
        let (n, m) = e.shape();
        let tolerance =
            n.max(m) as f64 * f64::EPSILON * e.column_iter().map(|c| c.norm()).fold(0.0, f64::max);
        let mut left = e.clone();
        let mut coefficients = DMatrix::zeros(n.min(m), m);
        let mut basis: Vec<DVector<f64>> = Vec::new();
        let mut pivots = Vec::new();
        let mut remaining: Vec<usize> = (0..m).collect();

        while basis.len() < n {
            let Some((position, norm)) = remaining
                .iter()
                .map(|&j| left.column(j).norm())
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(&b.1))
            else {
                break;
            };
            if norm <= tolerance {
                break;
            }
            let j = remaining.remove(position);
            let row = basis.len();
            let y = left.column(j) / norm;
            coefficients[(row, j)] = norm;
            for &l in &remaining {
                // Twice, so that rounding in the first pass doesn't leave y in the column.
                for _ in 0..2 {
                    let t = y.dot(&left.column(l));
                    coefficients[(row, l)] += t;
                    let updated = left.column(l) - &y * t;
                    left.set_column(l, &updated);
                }
            }
            basis.push(y);
            pivots.push(j);
        }

        let rank = basis.len();
        let range = if rank == 0 {
            DMatrix::zeros(n, 0)
        } else {
            DMatrix::from_columns(&basis)
        };
        // The last n − rank columns of a full Q, with Q's first columns spanning range(Y).
        let null = if rank == 0 {
            DMatrix::identity(n, n)
        } else {
            let mut q_transpose = DMatrix::identity(n, n);
            range.clone().qr().q_tr_mul(&mut q_transpose);
            let mut null = q_transpose.rows(rank, n - rank).transpose();
            // Householder leaves Z orthogonal to Y only to rounding of 1, so a tiny entry of
            // Z, where Y is near 1, can be wrong in all of its digits. That entry is a
            // near-zero-variance variable's, and converting back to x divides it by that
            // variable's tiny scale. Removing Y's part makes it accurate in itself: twice,
            // since the first pass can only cancel an error much larger than the entry.
            for _ in 0..2 {
                null -= &range * (range.transpose() * &null);
            }
            null
        };
        NullSpace {
            range,
            null,
            coefficients: coefficients.rows(0, rank).into_owned(),
            pivots,
        }
    }

    /// The smallest `x` with `Eᵀx = b` on the pivot columns: `x = Yu` with `Tᵀu = b`, solved
    /// by forward substitution, since column `pᵢ` of `T` is zero below row `i`. A dependent
    /// column's equation is left to the caller to check.
    pub(super) fn smallest_feasible(&self, b: &DVector<f64>) -> DVector<f64> {
        let mut u = DVector::zeros(self.pivots.len());
        for (i, &j) in self.pivots.iter().enumerate() {
            let known: f64 = (0..i).map(|k| self.coefficients[(k, j)] * u[k]).sum();
            u[i] = (b[j] - known) / self.coefficients[(i, j)];
        }
        &self.range * u
    }

    /// The `λ` that best solves `Eλ = g`: `Tλ = Yᵀg` on the pivot columns, solved by back
    /// substitution, with zero for dependent columns.
    pub(super) fn multipliers(&self, g: &DVector<f64>) -> DVector<f64> {
        let h = self.range.transpose() * g;
        let mut lambda = DVector::zeros(self.coefficients.ncols());
        for (i, &j) in self.pivots.iter().enumerate().rev() {
            let known: f64 = self.pivots[i + 1..]
                .iter()
                .map(|&l| self.coefficients[(i, l)] * lambda[l])
                .sum();
            lambda[j] = (h[i] - known) / self.coefficients[(i, j)];
        }
        lambda
    }
}

/// The size of the terms the free problem's linear term `c_f − Q_f·x` is a difference of,
/// `|Q_f|·|x| + |c_f|` in their largest entries, for [`solve_noisy_kkt`]'s `noise`.
pub(super) fn step_noise(q_rows: &DMatrix<f64>, x: &DVector<f64>, c_free: &DVector<f64>) -> f64 {
    q_rows.amax() * x.amax() + c_free.amax()
}
