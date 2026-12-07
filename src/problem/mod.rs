//! The problem form: one description of an optimization problem, for every solver.
//!
//! A problem is to
//!
//! ```text
//! minimize    ½xᵀQx + cᵀx + Σᵢ κᵢ|xᵢ − aᵢ| − Σᵢ βᵢ ln xᵢ
//! subject to  Eᵀx = b
//!             lᵣ ≤ Aᵀx ≤ uᵣ
//!             l ≤ x ≤ u
//!             Σᵢ |xᵢ − aᵢ| ≤ τ
//! ```
//!
//! where every part but the linear term `cᵀx` and the bounds is optional: the [`Objective`] and
//! the [`Constraints`]. Each constraint's coefficients are a column of its matrix, with a row
//! per variable, and each equality and row says what it stands for, its [`Origin`], so that its
//! multiplier can be reported: a solver hands those back as the problem's [`Multipliers`]. A
//! convex function a solver builds from linear pieces comes from [`Cuts`] instead.
//!
//! The parts are for different solvers: the quadratic form, the kinks, the rows and the
//! turnover cap for the active set; a linear objective with equalities and bounds for the
//! simplex method; a quadratic form and a barrier, with no constraints, for Newton's method; and
//! cuts for the cutting planes. Inside, the active set minimizes `½xᵀQx − cᵀx`, so its entry
//! point negates `c` for it.
//!
//! [`Problem::new`] checks only that the parts' shapes agree, and only in a debug build, which
//! is the caller's to get right. [`Problem::check`] checks the numbers, for a caller that
//! hasn't already, but not the shapes.

mod constraints;
mod cuts;
mod multipliers;
mod objective;

pub(crate) use constraints::{Constraints, Equalities, Origin, Rows};
pub(crate) use cuts::{Cut, Cuts};
pub(crate) use multipliers::Multipliers;
pub(crate) use objective::{Kinks, Objective};

/// An objective, and the constraints its minimum is within.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Problem {
    pub(crate) objective: Objective,
    pub(crate) constraints: Constraints,
}

/// Which part of a problem [`Problem::check`] found a number wrong in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
// Nothing checks a problem until the methods build their own, in 1.0.5.
#[allow(dead_code)]
pub(crate) enum Part {
    /// `Q`.
    Quadratic,
    /// `c`.
    Linear,
    /// The kinks' points `a` or slopes `κ`.
    Kinks,
    /// The barrier's weights `β`.
    Barrier,
    /// `E` or `b`.
    Equalities,
    /// `A`, `lᵣ` or `uᵣ`.
    Rows,
    /// `l` or `u`.
    Bounds,
    /// The turnover cap `τ`, or the kinks' points it needs to measure from.
    Turnover,
}

impl Problem {
    /// `objective` within `constraints`.
    ///
    /// # Panics
    ///
    /// In a debug build, if the parts' shapes don't agree: every vector of the variables', and
    /// every matrix's row count, must be the objective's number of variables, and each
    /// equality and row needs its right-hand side or limits and its origin.
    pub(crate) fn new(objective: Objective, constraints: Constraints) -> Self {
        let n = objective.variables();
        if let Some(q) = &objective.quadratic {
            debug_assert_eq!(q.shape(), (n, n), "Q");
        }
        if let Some(kinks) = &objective.kinks {
            debug_assert_eq!((kinks.at.len(), kinks.slopes.len()), (n, n), "kinks");
        }
        if let Some(barrier) = &objective.barrier {
            debug_assert_eq!(barrier.len(), n, "barrier");
        }
        let Constraints {
            lower,
            upper,
            equalities,
            rows,
            ..
        } = &constraints;
        debug_assert_eq!((lower.len(), upper.len()), (n, n), "bounds");
        let k = equalities.e.ncols();
        debug_assert_eq!(equalities.e.nrows(), n, "E");
        debug_assert_eq!(
            (equalities.b.len(), equalities.origins.len()),
            (k, k),
            "b and origins"
        );
        let r = rows.a.ncols();
        debug_assert_eq!(rows.a.nrows(), n, "A");
        debug_assert_eq!(
            (rows.lower.len(), rows.upper.len(), rows.origins.len()),
            (r, r, r),
            "row limits and origins"
        );
        Problem {
            objective,
            constraints,
        }
    }

    /// The number of variables.
    pub(crate) fn variables(&self) -> usize {
        self.objective.variables()
    }

    /// Checks the problem's numbers: its coefficients are finite, its bounds and limits aren't
    /// NaN, and each lower one is below +∞ and each upper one above −∞, though either may be
    /// infinite on its own side, its kinks' slopes aren't negative, its barrier's weights are
    /// positive, and a turnover cap is finite, not negative, and has kinks' points to measure
    /// from. Finite bounds or limits that cross are a problem with no solution, which is a
    /// solver's to report, so they pass.
    ///
    /// # Errors
    ///
    /// The first [`Part`] it finds wrong, in the order of the variants.
    #[allow(dead_code)]
    pub(crate) fn check(&self) -> Result<(), Part> {
        let finite = |values: &[f64]| values.iter().all(|v| v.is_finite());
        // Limits that leave a value room: a lower one below +∞ and an upper one above −∞, which
        // NaN isn't either.
        let room = |lower: &[f64], upper: &[f64]| {
            lower.iter().all(|&l| l < f64::INFINITY) && upper.iter().all(|&u| u > f64::NEG_INFINITY)
        };
        let fail = |ok: bool, part: Part| if ok { Ok(()) } else { Err(part) };
        let Objective {
            quadratic,
            linear,
            kinks,
            barrier,
        } = &self.objective;
        fail(
            quadratic.as_ref().is_none_or(|q| finite(q.as_slice())),
            Part::Quadratic,
        )?;
        fail(finite(linear.as_slice()), Part::Linear)?;
        fail(
            kinks.as_ref().is_none_or(|kinks| {
                finite(kinks.at.as_slice())
                    && kinks
                        .slopes
                        .iter()
                        .all(|&s| (0.0..f64::INFINITY).contains(&s))
            }),
            Part::Kinks,
        )?;
        fail(
            barrier
                .as_ref()
                .is_none_or(|beta| beta.iter().all(|&b| b > 0.0 && b.is_finite())),
            Part::Barrier,
        )?;
        let Constraints {
            lower,
            upper,
            equalities,
            rows,
            turnover,
        } = &self.constraints;
        fail(
            finite(equalities.e.as_slice()) && finite(equalities.b.as_slice()),
            Part::Equalities,
        )?;
        fail(
            finite(rows.a.as_slice()) && room(rows.lower.as_slice(), rows.upper.as_slice()),
            Part::Rows,
        )?;
        fail(room(lower.as_slice(), upper.as_slice()), Part::Bounds)?;
        fail(
            turnover.is_none_or(|cap| (0.0..f64::INFINITY).contains(&cap) && kinks.is_some()),
            Part::Turnover,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{DMatrix, DVector, dmatrix, dvector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    const INF: f64 = f64::INFINITY;

    /// A change to make to a problem before checking it.
    type Change = Box<dyn Fn(&mut Problem)>;

    /// Two variables with every part: a quadratic form, kinks, a barrier, a budget, a group's
    /// row, finite and infinite bounds, and a turnover cap.
    fn full() -> Problem {
        let mut objective = Objective::quadratic(dmatrix![2.0, 0.5; 0.5, 1.0], dvector![-1.0, 0.0]);
        objective.kinks = Some(Kinks {
            at: dvector![0.5, 0.5],
            slopes: dvector![0.0, 0.01],
        });
        objective.barrier = Some(dvector![0.5, 0.5]);
        let mut constraints = Constraints::bounds(dvector![0.0, -INF], dvector![1.0, INF]);
        constraints.equalities = Equalities {
            e: dmatrix![1.0; 1.0],
            b: dvector![1.0],
            origins: vec![Origin::Budget],
        };
        constraints.rows = Rows {
            a: dmatrix![1.0; 0.0],
            lower: dvector![-INF],
            upper: dvector![0.6],
            origins: vec![Origin::Group(0)],
        };
        constraints.turnover = Some(0.2);
        Problem::new(objective, constraints)
    }

    #[test]
    fn a_problem_with_every_part_passes() {
        let problem = full();
        assert_eq!(problem.variables(), 2);
        assert_eq!(problem.check(), Ok(()));
    }

    #[test]
    fn a_linear_program_with_bounds_alone_passes() {
        let problem = Problem::new(
            Objective::linear(dvector![1.0, -1.0, 0.0]),
            Constraints::bounds(DVector::zeros(3), DVector::from_element(3, INF)),
        );
        assert_eq!(problem.variables(), 3);
        assert_eq!(problem.constraints.equalities.e.shape(), (3, 0));
        assert_eq!(problem.constraints.rows.a.shape(), (3, 0));
        assert_eq!(problem.check(), Ok(()));
    }

    /// `full()` with `change` made to it, checked.
    fn checked(change: impl FnOnce(&mut Problem)) -> Result<(), Part> {
        let mut problem = full();
        change(&mut problem);
        problem.check()
    }

    #[test]
    fn each_part_is_checked_for_what_it_needs() {
        let nan = f64::NAN;
        let cases: [(Part, Change); 17] = [
            (
                Part::Quadratic,
                Box::new(|p| p.objective.quadratic.as_mut().unwrap()[(0, 1)] = INF),
            ),
            (Part::Linear, Box::new(move |p| p.objective.linear[1] = nan)),
            (
                Part::Kinks,
                Box::new(|p| p.objective.kinks.as_mut().unwrap().at[0] = -INF),
            ),
            (
                Part::Kinks,
                Box::new(|p| p.objective.kinks.as_mut().unwrap().slopes[0] = -1e-300),
            ),
            (
                Part::Kinks,
                Box::new(|p| p.objective.kinks.as_mut().unwrap().slopes[1] = INF),
            ),
            (
                Part::Barrier,
                Box::new(|p| p.objective.barrier.as_mut().unwrap()[0] = 0.0),
            ),
            (
                Part::Barrier,
                Box::new(|p| p.objective.barrier.as_mut().unwrap()[1] = INF),
            ),
            (
                Part::Equalities,
                Box::new(move |p| p.constraints.equalities.e[(1, 0)] = nan),
            ),
            (
                Part::Equalities,
                Box::new(|p| p.constraints.equalities.b[0] = INF),
            ),
            (
                Part::Rows,
                Box::new(|p| p.constraints.rows.a[(0, 0)] = -INF),
            ),
            (
                Part::Rows,
                Box::new(move |p| p.constraints.rows.upper[0] = nan),
            ),
            // A lower limit of +∞, or an upper one of −∞, leaves no room at all.
            (Part::Rows, Box::new(|p| p.constraints.rows.lower[0] = INF)),
            (
                Part::Bounds,
                Box::new(move |p| p.constraints.upper[1] = nan),
            ),
            (Part::Bounds, Box::new(|p| p.constraints.lower[1] = INF)),
            (Part::Bounds, Box::new(|p| p.constraints.upper[0] = -INF)),
            (
                Part::Turnover,
                Box::new(|p| p.constraints.turnover = Some(-1e-300)),
            ),
            (Part::Turnover, Box::new(|p| p.objective.kinks = None)),
        ];
        for (expected, change) in cases {
            assert_eq!(checked(change), Err(expected));
        }
    }

    #[test]
    fn each_part_takes_the_values_at_the_edge_of_what_it_needs() {
        // A slope of 0 adds nothing, and is fine; so is -0.
        assert_eq!(
            checked(|p| p.objective.kinks.as_mut().unwrap().slopes[1] = -0.0),
            Ok(())
        );
        // A barrier's weight just above 0 keeps its variable positive.
        assert_eq!(
            checked(|p| p.objective.barrier.as_mut().unwrap()[0] = 1e-300),
            Ok(())
        );
        // An infinite limit or bound on its own side leaves that side open, and finite limits
        // may cross, for a solver to find there's no solution.
        assert_eq!(checked(|p| p.constraints.rows.upper[0] = INF), Ok(()));
        assert_eq!(checked(|p| p.constraints.lower[0] = -INF), Ok(()));
        assert_eq!(checked(|p| p.constraints.rows.lower[0] = 0.7), Ok(()));
        // A cap of 0 keeps every variable at its kink.
        assert_eq!(checked(|p| p.constraints.turnover = Some(0.0)), Ok(()));
        assert_eq!(
            checked(|p| p.constraints.turnover = Some(INF)),
            Err(Part::Turnover)
        );
        // No cap needs no kinks.
        assert_eq!(
            checked(|p| {
                p.constraints.turnover = None;
                p.objective.kinks = None;
            }),
            Ok(())
        );
    }

    #[test]
    fn the_first_part_wrong_is_the_one_reported() {
        let both = checked(|p| {
            p.objective.linear[0] = INF;
            p.constraints.lower[0] = f64::NAN;
        });
        assert_eq!(both, Err(Part::Linear));
    }

    #[test]
    fn free_kinks_cost_nothing() {
        let kinks = Kinks::free(dvector![0.25, 0.75]);
        assert_eq!(kinks.at, dvector![0.25, 0.75]);
        assert_eq!(kinks.slopes, DVector::zeros(2));
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "row limits")]
    fn a_row_without_its_limits_is_caught_in_debug_builds() {
        let mut constraints = Constraints::bounds(DVector::zeros(2), DVector::zeros(2));
        constraints.rows.a = DMatrix::zeros(2, 1);
        Problem::new(Objective::linear(DVector::zeros(2)), constraints);
    }
}
