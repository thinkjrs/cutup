//! Cutting planes: the least, over a problem's constraints, of a convex function made of the
//! linear pieces a [`Cuts`] gives, by Kelley's method with in-out stabilization, as CDaR's.

use crate::CutupError;
use crate::problem::{Constraints, Cuts, Equalities, Objective, Origin, Problem};
use crate::solver::Steps;
use crate::solver::simplex::{self, Basis, Outcome, Start};
use nalgebra::{DMatrix, DVector};

/// The most rounds of cuts [`solve`] takes before [`CutupError::NotConverged`]. Each adds a
/// cut its program didn't have, and there are finitely many, so it stops; in practice within
/// about 100, even at 500 assets and 1,000 periods.
const MAX_ROUNDS: usize = 1000;

/// How far toward the best point so far [`solve`] takes each cut, from the master's
/// minimizer: an in-out stabilization (Ben-Ameur and Neto, 2007). Kelley's cuts at the
/// minimizer alone zig-zag, and halfway takes about half as many rounds at 500 assets.
const STABILITY: f64 = 0.5;

/// Minimizes the convex function `cuts` makes over `problem`'s constraints, starting with the
/// cut at `start`, and returns the minimizer and how many rounds of cuts it took.
///
/// Each round minimizes the largest of the cuts so far, a lower bound on the function, with
/// [`Master`], and adds a cut: at a point halfway from the best point so far to the
/// minimizer if that cut rules the minimizer out, and otherwise at the minimizer, which
/// always does. It stops when the best point's value meets the bound, to `1e-12` of it or to
/// `rounding`, whichever is more, which makes that point the minimum, or when the minimizer's
/// cut is one the master already has, which makes the bound its value. The master's minimizers
/// are taken after `settle`, and `start` as it is.
///
/// # Errors
///
/// [`CutupError::NotConverged`] if a program stops early, or after [`MAX_ROUNDS`] rounds.
pub(crate) fn solve(
    problem: &Problem,
    settle: &dyn Fn(&[f64]) -> Vec<f64>,
    cuts: &impl Cuts,
    (start, rounding): (&[f64], f64),
    steps: &mut Steps,
) -> Result<(Vec<f64>, usize), CutupError> {
    let mut program = Master::new(problem, settle);
    program.add(cuts.cut(start).gradient);
    let mut best: Option<(Vec<f64>, f64)> = None;
    for round in 1..=MAX_ROUNDS {
        let (master, bound) = program.solve(steps)?;
        let master_cut = cuts.cut(&master);
        let (best_point, best_value) = match best.take() {
            Some((point, value)) if value <= master_cut.value => (point, value),
            _ => (master.clone(), master_cut.value),
        };
        // Within rounding of the bound.
        let tolerance = (1e-12 * best_value.abs()).max(rounding);
        if best_value - bound <= tolerance {
            return Ok((best_point, round));
        }
        // The cut at a point between the best so far and the minimizer, if it cuts the
        // minimizer off and the bound doesn't have it yet; otherwise the minimizer's own,
        // which always does.
        let query: Vec<f64> = best_point
            .iter()
            .zip(&master)
            .map(|(b, m)| STABILITY * b + (1.0 - STABILITY) * m)
            .collect();
        let query_cut = cuts.cut(&query);
        let separates =
            query_cut.gradient.dot(&DVector::from_column_slice(&master)) > bound + tolerance;
        let cut = if separates && !program.contains(&query_cut.gradient) {
            query_cut.gradient
        } else {
            master_cut.gradient
        };
        best = Some(if query_cut.value < best_value {
            (query, query_cut.value)
        } else {
            (best_point, best_value)
        });
        if program.contains(&cut) {
            // The minimizer's cut is one the bound already has, so the bound is its value,
            // and the best so far is no worse.
            let (point, _) = best.unwrap();
            return Ok((point, round));
        }
        program.add(cut);
    }
    Err(CutupError::NotConverged)
}

/// The point whose largest `cutᵀx` over the cuts so far is least, within a problem's
/// constraints, for cutting planes, which add a cut a round.
///
/// It's solved as `min η` subject to `cutᵀx ≤ η` for each cut, a row per cut: the bounds are
/// the variables' own, so with few cuts the program is small however many variables there
/// are. The problem's equalities come first, then a row for each of its rows, with a variable
/// `t` for its value within its limits, then the cuts.
///
/// Each cut is a row and a slack variable, both last, so the program after a new cut is the
/// last one with a row more, whose slack is basic in it. Each solve starts from the basis the
/// last ended at, the new slack added, with [`Start::Warm`]: a few dual pivots repair the cut
/// the last optimum violates, rather than solving from scratch.
pub(crate) struct Master<'a> {
    problem: &'a Problem,
    /// What becomes of the program's `x` before it's returned, such as weights held within
    /// their bounds.
    settle: &'a dyn Fn(&[f64]) -> Vec<f64>,
    cuts: Vec<DVector<f64>>,
    /// Where the last solve ended, with a row for each cut added since, if it can be a start.
    basis: Option<Basis>,
}

impl<'a> Master<'a> {
    /// The program over `problem`'s constraints, with no cuts yet. The problem's objective is
    /// the cuts', so it has none of its own.
    pub(crate) fn new(problem: &'a Problem, settle: &'a dyn Fn(&[f64]) -> Vec<f64>) -> Self {
        let Objective {
            quadratic,
            linear,
            kinks,
            barrier,
        } = &problem.objective;
        debug_assert!(
            quadratic.is_none()
                && kinks.is_none()
                && barrier.is_none()
                && linear.iter().all(|&c| c == 0.0),
            "the cuts are the objective"
        );
        debug_assert!(
            problem.constraints.turnover.is_none(),
            "the cutting planes take no turnover cap"
        );
        Master {
            problem,
            settle,
            cuts: Vec::new(),
            basis: None,
        }
    }

    /// Adds `cut`, a row the next solve has to meet.
    pub(crate) fn add(&mut self, cut: DVector<f64>) {
        self.cuts.push(cut);
        if let Some(basis) = &mut self.basis {
            basis.add_row();
        }
    }

    /// Whether `cut` is one the program already has.
    pub(crate) fn contains(&self, cut: &DVector<f64>) -> bool {
        self.cuts.contains(cut)
    }

    /// Whether the next solve can start from where the last ended.
    #[cfg(test)]
    pub(crate) fn is_warm(&self) -> bool {
        self.basis.is_some()
    }

    /// The point whose largest `cutᵀx` is least, settled, and that largest value.
    ///
    /// # Errors
    ///
    /// [`CutupError::NotConverged`] if the linear program stops early.
    pub(crate) fn solve(&mut self, steps: &mut Steps) -> Result<(Vec<f64>, f64), CutupError> {
        let Constraints {
            lower: bound_lower,
            upper: bound_upper,
            equalities,
            rows: limits,
            ..
        } = &self.problem.constraints;
        let n = bound_lower.len();
        let (equals, groups) = (equalities.e.ncols(), limits.a.ncols());
        // Columns: x (n), η, each row's value, then a slack for each cut. Rows: the equalities,
        // each row, then each cut. The cuts come last, so a new one adds a row and a column
        // after the others.
        let (eta, totals) = (n, n + 1);
        let slacks = totals + groups;
        let cols = slacks + self.cuts.len();
        let first_cut = equals + groups;
        let rows = first_cut + self.cuts.len();
        let mut a = DMatrix::zeros(rows, cols);
        let mut b = DVector::zeros(rows);
        for (j, coefficients) in equalities.e.column_iter().enumerate() {
            a.view_mut((j, 0), (1, n))
                .copy_from(&coefficients.transpose());
            b[j] = equalities.b[j];
        }
        for (g, members) in limits.a.column_iter().enumerate() {
            // Aᵀx − t = 0, with t within the row's limits.
            let row = equals + g;
            a.view_mut((row, 0), (1, n)).copy_from(&members.transpose());
            a[(row, totals + g)] = -1.0;
        }
        for (k, cut) in self.cuts.iter().enumerate() {
            // cutᵀx − η + s = 0, s ≥ 0.
            let row = first_cut + k;
            a.view_mut((row, 0), (1, n)).copy_from(&cut.transpose());
            a[(row, eta)] = -1.0;
            a[(row, slacks + k)] = 1.0;
        }
        let mut c = DVector::zeros(cols);
        c[eta] = 1.0;
        let lower = DVector::from_fn(cols, |j, _| match j {
            j if j < n => bound_lower[j],
            j if j == eta => f64::NEG_INFINITY,
            j if j < slacks => limits.lower[j - totals],
            _ => 0.0,
        });
        let upper = DVector::from_fn(cols, |j, _| match j {
            j if j < n => bound_upper[j],
            j if j == eta => f64::INFINITY,
            j if j < slacks => limits.upper[j - totals],
            _ => f64::INFINITY,
        });
        // Each of the problem's equalities and rows stands for what it did there, and a cut for
        // the formulation's own.
        let origins = (equalities.origins.iter().chain(&limits.origins).copied())
            .chain(std::iter::repeat_n(Origin::Formulation, self.cuts.len()))
            .collect();
        let mut constraints = Constraints::bounds(lower, upper);
        constraints.equalities = Equalities {
            e: a.transpose(),
            b,
            origins,
        };
        let program = Problem::new(Objective::linear(c), constraints);
        let (outcome, basis) = simplex::solve(&program, Start::Warm(self.basis.as_ref()), steps)?;
        self.basis = basis;
        let Outcome::Optimal(solution) = outcome else {
            return Err(CutupError::NotConverged);
        };
        let point = (self.settle)(&solution.x.as_slice()[..n]);
        Ok((point, solution.objective))
    }
}
