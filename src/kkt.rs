//! The optimality conditions of a program's solution, and the tolerance they're held to: one
//! check for both solvers' results, in place of a check of each solver's own in its tests.
//!
//! The program is `minimize f(x) subject to Eᵀx = b, lᵣ ≤ Aᵀx ≤ uᵣ and l ≤ x ≤ u`, with `f`
//! quadratic, `½xᵀQx − cᵀx`, for the active-set solver, or linear, `cᵀx`, for the simplex
//! method. `x` is optimal when it's feasible and multipliers `λ` for the equalities, `μ` for
//! the rows and `ν` for the bounds satisfy
//!
//! - **stationarity:** `∇f(x) = Eλ + Aμ + ν`;
//! - **dual feasibility:** `μᵣ ≥ 0` for a row at its lower limit and `≤ 0` at its upper, and
//!   the same for `νᵢ` and the bounds, with either sign where both limits are equal;
//! - **complementary slackness:** `μᵣ = 0` for a row between its limits, and `νᵢ = 0` for a
//!   variable between its bounds.
//!
//! Each condition's residual is measured against the size of the terms it's a difference of,
//! so that the same tolerance, [`TOLERANCE`], holds for programs of any scale.
//!
//! A constraint counts as holding within that tolerance, and only one that holds gets a
//! multiplier. So a multiplier where a constraint doesn't hold shows as a residual of
//! stationarity, and complementary slackness measures only what's left: a multiplier times
//! the slack its constraint holds within.

use crate::solver::active_set::Bounds;
use nalgebra::{DMatrix, DVector};

pub(crate) use crate::report::TOLERANCE;

/// The four residuals of a point, each relative to the size of its terms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Residuals {
    /// The largest violation of an equality, a row or a bound.
    pub(crate) primal: f64,
    /// The largest component of `∇f(x) − Eλ − Aμ` on a variable between its bounds.
    pub(crate) stationarity: f64,
    /// The largest multiplier with the wrong sign.
    pub(crate) dual: f64,
    /// The largest product of a multiplier and the slack of its constraint.
    pub(crate) complementarity: f64,
}

impl Residuals {
    /// Whether every residual is within [`TOLERANCE`].
    pub(crate) fn within_tolerance(&self) -> bool {
        self.largest() <= TOLERANCE
    }

    /// The largest residual, or infinity if any is NaN.
    pub(crate) fn largest(&self) -> f64 {
        [
            self.primal,
            self.stationarity,
            self.dual,
            self.complementarity,
        ]
        .into_iter()
        .fold(
            0.0,
            |m, r| if r.is_nan() { f64::INFINITY } else { m.max(r) },
        )
    }
}

/// The residuals of `x` for `minimize ½xᵀQx − cᵀx subject to Eᵀx = b` and `bounds`, as the
/// active-set solver takes them, with the multipliers that fit the conditions best: by least
/// squares on the variables between their bounds, which determine them when they're free
/// enough to.
pub(crate) fn quadratic(
    (q, c, e, b): (&DMatrix<f64>, &DVector<f64>, &DMatrix<f64>, &DVector<f64>),
    bounds: &Bounds,
    x: &DVector<f64>,
) -> Residuals {
    let gradient = q * x - c;
    let terms = q.abs() * x.abs() + c.abs();
    check(&gradient, &terms, (e, b), bounds, x, None)
}

/// [`quadratic`] with the multipliers given, as the active-set solver returns them: `lambda`
/// for the equalities and `mu` for the rows, in place of the ones that fit best.
pub(crate) fn quadratic_with(
    (q, c, e, b): (&DMatrix<f64>, &DVector<f64>, &DMatrix<f64>, &DVector<f64>),
    bounds: &Bounds,
    x: &DVector<f64>,
    multipliers: (&DVector<f64>, &DVector<f64>),
) -> Residuals {
    let gradient = q * x - c;
    let terms = q.abs() * x.abs() + c.abs();
    check(&gradient, &terms, (e, b), bounds, x, Some(multipliers))
}

/// The residuals of `x` and the multipliers `y` for `minimize cᵀx subject to Ax = b and
/// l ≤ x ≤ u`, as the simplex method takes and returns them.
pub(crate) fn linear(
    (c, a, b): (&DVector<f64>, &DMatrix<f64>, &DVector<f64>),
    (lower, upper): (&DVector<f64>, &DVector<f64>),
    x: &DVector<f64>,
    y: &DVector<f64>,
) -> Residuals {
    let e = a.transpose();
    let bounds = Bounds::new(lower.clone(), upper.clone());
    check(
        c,
        &c.abs(),
        (&e, b),
        &bounds,
        x,
        Some((y, &DVector::zeros(0))),
    )
}

/// Which side of its limits a constraint holds at, if either.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Held {
    Lower,
    Upper,
    Both,
}

/// `|value|` relative to `size`: `0` when the value is, and infinity when only the size is.
fn relative(value: f64, size: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else if size == 0.0 {
        f64::INFINITY
    } else {
        value.abs() / size
    }
}

/// Where `value` is against `lower` and `upper`, within [`TOLERANCE`] of `size`.
fn held(value: f64, (lower, upper): (f64, f64), size: f64) -> Option<Held> {
    let near = |limit: f64| limit.is_finite() && (value - limit).abs() <= TOLERANCE * size;
    match (near(lower), near(upper)) {
        (true, true) => Some(Held::Both),
        (true, false) => Some(Held::Lower),
        (false, true) => Some(Held::Upper),
        (false, false) => None,
    }
}

/// The wrong-signed part of a multiplier for the side its constraint holds at.
fn wrong_sign(multiplier: f64, side: Option<Held>) -> f64 {
    match side {
        Some(Held::Lower) => (-multiplier).max(0.0),
        Some(Held::Upper) => multiplier.max(0.0),
        Some(Held::Both) => 0.0,
        None => multiplier.abs(),
    }
}

fn check(
    gradient: &DVector<f64>,
    gradient_terms: &DVector<f64>,
    (e, b): (&DMatrix<f64>, &DVector<f64>),
    bounds: &Bounds,
    x: &DVector<f64>,
    given: Option<(&DVector<f64>, &DVector<f64>)>,
) -> Residuals {
    let n = x.len();
    let rows = &bounds.rows;
    let x_size = x.amax().max(f64::MIN_POSITIVE);
    let x_abs = x.abs();

    // Primal feasibility: each equality and row against the terms it sums and its
    // coefficients times the largest variable, since every variable carries rounding of that
    // size, and each bound against the larger of it and the largest variable.
    let row_coefficients = |m: &DMatrix<f64>, j: usize| m.column(j).amax() * x_size;
    let equality_terms = e.abs().transpose() * &x_abs + b.abs();
    let equality_values = e.transpose() * x;
    let row_terms = rows.a.abs().transpose() * &x_abs;
    let row_values = rows.a.transpose() * x;
    let mut primal = (0..b.len())
        .map(|j| {
            let size = equality_terms[j] + row_coefficients(e, j);
            relative(equality_values[j] - b[j], size)
        })
        .fold(0.0, f64::max);
    let row_size = |r: usize| row_terms[r] + row_coefficients(&rows.a, r);
    for r in 0..row_values.len() {
        let (value, lower, upper) = (row_values[r], rows.lower[r], rows.upper[r]);
        let past = (lower - value).max(value - upper).max(0.0);
        primal = primal.max(relative(past, row_size(r)));
    }
    for i in 0..n {
        let (lower, upper) = (bounds.lower[i], bounds.upper[i]);
        let past = (lower - x[i]).max(x[i] - upper).max(0.0);
        let bound = if x[i] < lower { lower } else { upper };
        primal = primal.max(relative(past, bound.abs().max(x_size)));
    }

    // Which bounds and rows hold, and so which variables are free.
    let bound_side: Vec<Option<Held>> = (0..n)
        .map(|i| {
            held(
                x[i],
                (bounds.lower[i], bounds.upper[i]),
                bounds.lower[i].abs().min(bounds.upper[i].abs()).max(x_size),
            )
        })
        .collect();
    let row_side: Vec<Option<Held>> = (0..row_values.len())
        .map(|r| held(row_values[r], (rows.lower[r], rows.upper[r]), row_size(r)))
        .collect();
    let free: Vec<usize> = (0..n).filter(|&i| bound_side[i].is_none()).collect();
    let active_rows: Vec<usize> = (0..row_side.len())
        .filter(|&r| row_side[r].is_some())
        .collect();

    // The multipliers: the ones given, or the best fit of the free variables' conditions. Of
    // the rows', only those of the rows that hold, so one given for a row that doesn't is left
    // out, and shows as a residual of stationarity.
    let (lambda, mu_active) = match given {
        Some((lambda, mu)) => (lambda.clone(), mu.select_rows(&active_rows)),
        None => fit(gradient, (e, &rows.a), &free, &active_rows, &bound_side),
    };
    let mut mu = DVector::zeros(row_values.len());
    for (k, &r) in active_rows.iter().enumerate() {
        mu[r] = mu_active[k];
    }

    // What the multipliers leave of the gradient: on a free variable a stationarity residual,
    // and on a held one its bound's multiplier. Rounding in the multipliers reaches every
    // component, so each is measured against the gradient's largest terms, not its own.
    let pushed = e * &lambda + &rows.a * &mu;
    let pushed_terms = e.abs() * lambda.abs() + rows.a.abs() * mu.abs();
    let gradient_size = (gradient_terms + &pushed_terms).amax();
    let nu = gradient - &pushed;
    let mut stationarity: f64 = 0.0;
    let mut dual: f64 = 0.0;
    let mut complementarity: f64 = 0.0;
    for i in 0..n {
        let residual = relative(nu[i], gradient_size);
        match bound_side[i] {
            None => stationarity = stationarity.max(residual),
            Some(side) => {
                dual = dual.max(relative(wrong_sign(nu[i], Some(side)), gradient_size));
                let limit = match side {
                    Held::Upper => bounds.upper[i],
                    _ => bounds.lower[i],
                };
                let slack = relative(x[i] - limit, limit.abs().max(x_size));
                complementarity = complementarity.max(residual * slack);
            }
        }
    }
    // A row's multiplier reaches the gradient through its coefficients.
    for &r in &active_rows {
        let pull = mu[r] * rows.a.column(r).amax();
        let side = wrong_sign(pull, row_side[r]);
        dual = dual.max(relative(side, gradient_size));
        let limit = match row_side[r] {
            Some(Held::Upper) => rows.upper[r],
            _ => rows.lower[r],
        };
        let slack = relative(row_values[r] - limit, row_size(r));
        complementarity = complementarity.max(relative(pull, gradient_size) * slack);
    }
    Residuals {
        primal,
        stationarity,
        dual,
        complementarity,
    }
}

/// The multipliers `λ` of the equalities and `μ` of the active rows that best fit the
/// stationarity of the free variables, by least squares. Where those don't determine a
/// multiplier, as when every variable is at a bound and only the budget's `λ` is left, the
/// one equality left takes the middle of the values that give every held variable's
/// multiplier its right sign.
fn fit(
    gradient: &DVector<f64>,
    (e, a): (&DMatrix<f64>, &DMatrix<f64>),
    free: &[usize],
    active_rows: &[usize],
    bound_side: &[Option<Held>],
) -> (DVector<f64>, DVector<f64>) {
    let (k, r) = (e.ncols(), active_rows.len());
    let columns = DMatrix::from_fn(gradient.len(), k + r, |i, j| {
        if j < k {
            e[(i, j)]
        } else {
            a[(i, active_rows[j - k])]
        }
    });
    let system = columns.select_rows(free);
    let rhs = gradient.select_rows(free);
    let unknowns = if free.is_empty() || k + r == 0 {
        DVector::zeros(k + r)
    } else {
        system
            .clone()
            .svd(true, true)
            .solve(&rhs, 1e-12 * system.amax())
            .unwrap_or_else(|_| DVector::zeros(k + r))
    };
    let mut lambda = unknowns.rows(0, k).into_owned();
    let mu = unknowns.rows(k, r).into_owned();
    // An equality the free variables don't touch is left to the held ones' signs.
    let determined = |j: usize| free.iter().any(|&i| columns[(i, j)] != 0.0);
    if k == 1 && r == 0 && !determined(0) {
        let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
        for (i, side) in bound_side.iter().enumerate() {
            let coefficient = e[(i, 0)];
            if coefficient == 0.0 {
                continue;
            }
            // νᵢ = gᵢ − eᵢλ must be ≥ 0 at a lower bound and ≤ 0 at an upper one.
            let at = gradient[i] / coefficient;
            match (side, coefficient > 0.0) {
                (Some(Held::Lower), true) | (Some(Held::Upper), false) => high = high.min(at),
                (Some(Held::Upper), true) | (Some(Held::Lower), false) => low = low.max(at),
                _ => {}
            }
        }
        lambda[0] = match (low.is_finite(), high.is_finite()) {
            (true, true) => 0.5 * (low + high),
            (true, false) => low,
            (false, true) => high,
            (false, false) => 0.0,
        };
    }
    (lambda, mu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lp;
    use nalgebra::{dmatrix, dvector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    const INF: f64 = f64::INFINITY;

    /// `½x² − 2x` on `[0, 1]`, alone.
    fn capped(x: f64) -> Residuals {
        let (e, b) = (DMatrix::zeros(1, 0), DVector::zeros(0));
        let bounds = Bounds::new(dvector![0.0], dvector![1.0]);
        quadratic(
            (&dmatrix![1.0], &dvector![2.0], &e, &b),
            &bounds,
            &dvector![x],
        )
    }

    #[test]
    fn the_optimum_at_a_cap_meets_every_condition() {
        // At the cap, the gradient x − 2 = −1 pushes up against it: a multiplier with the
        // sign a cap's should have.
        assert!(capped(1.0).within_tolerance(), "{:?}", capped(1.0));
    }

    #[test]
    fn each_kind_of_failure_shows_in_its_own_residual() {
        // Between the bounds, the gradient of −1.5 is left over: not stationary.
        let inside = capped(0.5);
        assert!(
            inside.stationarity > 0.1 && inside.primal == 0.0,
            "{inside:?}"
        );
        // At the floor, it pushes up, away from the floor: the wrong sign for a floor.
        let floor = capped(0.0);
        assert!(floor.dual > 0.1 && floor.stationarity == 0.0, "{floor:?}");
        // Past the cap, infeasible.
        let past = capped(1.5);
        assert!(past.primal > 0.1, "{past:?}");
    }

    /// Two assets with variances 1 and 4, budgeted to 1, each capped at `upper`. Uncapped,
    /// min variance is (0.8, 0.2), where both marginal variances are 1.6.
    fn two_assets(x: DVector<f64>, upper: f64) -> Residuals {
        let q = dmatrix![2.0, 0.0; 0.0, 8.0];
        let (c, e, b) = (dvector![0.0, 0.0], dmatrix![1.0; 1.0], dvector![1.0]);
        let bounds = Bounds::new(dvector![0.0, 0.0], dvector![upper, upper]);
        quadratic((&q, &c, &e, &b), &bounds, &x)
    }

    #[test]
    fn the_budgets_multiplier_comes_from_the_free_variables() {
        assert!(two_assets(dvector![0.8, 0.2], 1.0).within_tolerance());
        // An equal split isn't optimal: its marginal variances, 1 and 4, differ.
        assert!(two_assets(dvector![0.5, 0.5], 1.0).stationarity > 0.1);
    }

    #[test]
    fn with_every_variable_held_the_budgets_multiplier_comes_from_their_signs() {
        // Capped at 0.5 each, the optimum is (0.5, 0.5), both at their caps. Any budget
        // multiplier from 1 to 4 keeps both caps' multipliers at or below 0.
        assert!(two_assets(dvector![0.5, 0.5], 0.5).within_tolerance());
    }

    #[test]
    fn a_rows_multiplier_has_the_sign_of_its_side() {
        // x₀ + x₁ = 1, with variances 1 and 4 and a row capping x₀ at 0.6: the cap binds.
        let q = dmatrix![2.0, 0.0; 0.0, 8.0];
        let (c, e, b) = (dvector![0.0, 0.0], dmatrix![1.0; 1.0], dvector![1.0]);
        let mut bounds = Bounds::nonnegative(2);
        bounds.rows.a = dmatrix![1.0; 0.0];
        bounds.rows.lower = dvector![-INF];
        bounds.rows.upper = dvector![0.6];
        let at_cap = quadratic((&q, &c, &e, &b), &bounds, &dvector![0.6, 0.4]);
        assert!(at_cap.within_tolerance(), "{at_cap:?}");
        // As a floor of 0.9, it binds too, holding x₀ above its optimum of 0.8.
        bounds.rows.lower = dvector![0.9];
        bounds.rows.upper = dvector![INF];
        let floor = quadratic((&q, &c, &e, &b), &bounds, &dvector![0.9, 0.1]);
        assert!(floor.within_tolerance(), "{floor:?}");
        // The same point under a cap of 0.9 isn't optimal: the cap would hold x₀ down, where
        // the objective wants it lower anyway.
        bounds.rows.lower = dvector![-INF];
        bounds.rows.upper = dvector![0.9];
        let wrong = quadratic((&q, &c, &e, &b), &bounds, &dvector![0.9, 0.1]);
        assert!(wrong.dual > 0.1, "{wrong:?}");
    }

    #[test]
    fn given_multipliers_are_checked_as_they_are() {
        // x₀ + x₁ = 1 with variances 1 and 4, and a row capping x₀, as above.
        let q = dmatrix![2.0, 0.0; 0.0, 8.0];
        let (c, e, b) = (dvector![0.0, 0.0], dmatrix![1.0; 1.0], dvector![1.0]);
        let with = |cap: f64, x: [f64; 2], lambda: f64, mu: f64| {
            let mut bounds = Bounds::nonnegative(2);
            bounds.rows.a = dmatrix![1.0; 0.0];
            bounds.rows.lower = dvector![-INF];
            bounds.rows.upper = dvector![cap];
            let multipliers = (&dvector![lambda], &dvector![mu]);
            quadratic_with(
                (&q, &c, &e, &b),
                &bounds,
                &dvector![x[0], x[1]],
                multipliers,
            )
        };
        // At a cap of 0.6 the slopes, 1.2 and 3.2, are λ + μ and λ: λ = 3.2 and μ = −2.
        let optimal = with(0.6, [0.6, 0.4], 3.2, -2.0);
        assert!(optimal.within_tolerance(), "{optimal:?}");
        // Any other λ leaves some of each slope over.
        let off = with(0.6, [0.6, 0.4], 3.0, -2.0);
        assert!(off.stationarity > 0.01, "{off:?}");
        // A cap of 0.9 holds x₀ where the objective wants it lower anyway: the slopes, 1.8 and
        // 0.8, take λ = 0.8 and μ = 1, which accounts for both but has the wrong sign for a cap.
        let wrong = with(0.9, [0.9, 0.1], 0.8, 1.0);
        assert!(wrong.dual > 0.1 && wrong.stationarity < 1e-15, "{wrong:?}");
        // A multiplier for a row that doesn't hold is left out, and what it pushed is left of
        // the slope. Under that cap, (0.7, 0.3) has slopes of 1.4 and 2.4, which λ = 2.4 and
        // μ = −1 would account for if the row held.
        let slack = with(0.9, [0.7, 0.3], 2.4, -1.0);
        assert!(slack.stationarity > 0.1, "{slack:?}");
    }

    #[test]
    fn a_linear_programs_duals_are_checked_as_given() {
        // minimize −x₀ − 2x₁ subject to x₀ + x₁ = 1 on [0, 1]²: x = (0, 1) and y = −2, so
        // x₀'s reduced cost, −1 − (−2) = 1, has a floor's sign.
        let (c, a, b) = (dvector![-1.0, -2.0], dmatrix![1.0, 1.0], dvector![1.0]);
        let (lower, upper) = (dvector![0.0, 0.0], dvector![1.0, 1.0]);
        let lp::Outcome::Optimal(solution) = lp::solve(&c, &a, &b, &lower, &upper).unwrap() else {
            panic!("not optimal");
        };
        let residuals = linear((&c, &a, &b), (&lower, &upper), &solution.x, &solution.y);
        assert!(residuals.within_tolerance(), "{residuals:?}");
        // With y = 0 instead, x₀'s reduced cost is −1: the wrong sign at its floor.
        let wrong = linear((&c, &a, &b), (&lower, &upper), &solution.x, &dvector![0.0]);
        assert!(wrong.dual > 0.1, "{wrong:?}");
    }
}
