//! Newton's method for a quadratic form and a barrier, `minimize ½yᵀQy − Σᵢ βᵢ ln yᵢ` over
//! `y > 0`, with no constraints: risk parity's problem.

use crate::problem::{Constraints, Objective, Problem};
use crate::solver::Steps;
use nalgebra::DVector;

// The Newton iterations the last solve on this thread ran, for the tests.
#[cfg(test)]
thread_local! {
    pub(crate) static ITERATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Minimizes `f(y) = ½yᵀQy − Σᵢ βᵢ ln yᵢ` over `y > 0`, from `start`, with Newton's method and
/// a backtracking line search (Spinu, 2013). `problem` has a quadratic form and a barrier, and
/// no linear term, kinks or constraints but `y > 0`, which the barrier keeps. For a positive
/// semidefinite `Q`, the barrier makes `f` strictly convex. When no nonzero `d ≥ 0` has
/// `dᵀQd = 0` as well, `f` has a minimum, and the iteration converges to it from any start.
///
/// Each step is the Newton step for the Hessian `Q + diag(βᵢ / yᵢ²)`. While the squared Newton
/// decrement, divided by the smallest `βᵢ`, is at least `1e-2`, the line search halves the step
/// until it stays positive and lowers `f` by a quarter of what the decrement predicts. Below
/// that, full steps stay positive and converge quadratically, and the iteration stops once the
/// scaled decrement is below `1e-20`, or stops falling, which leaves only rounding.
///
/// An iteration that comes back to an earlier one's `y` and scaled decrement, on which the next
/// depends alone, would repeat the same iterations to the cap of 500, so it stops there: see
/// [`Repeats`]. A `β` spread far beyond `10¹⁴` can leave `y` standing still, or cycling among
/// values an ulp apart.
///
/// Each iteration counts in `steps`, the last included, which may only find that there's no
/// further to go.
///
/// # Errors
///
/// The `y` it stopped at, when it can't go on: when an iteration repeats, the Hessian has no
/// Cholesky factor, the decrement isn't a nonnegative number, the line search shrinks the step
/// below `1e-10`, or the cap is reached. The caller says why, from where it stopped.
pub(crate) fn solve(
    problem: &Problem,
    start: DVector<f64>,
    steps: &mut Steps,
) -> Result<Converged, DVector<f64>> {
    // Measured by every iteration that gets as far as converging.
    let mut decrement = f64::NAN;
    let y = iterate(problem, start, steps, &mut decrement)?;
    Ok(Converged { y, decrement })
}

/// [`solve`]'s iteration, which leaves in `last` the scaled decrement each iteration measures.
fn iterate(
    problem: &Problem,
    start: DVector<f64>,
    steps: &mut Steps,
    last: &mut f64,
) -> Result<DVector<f64>, DVector<f64>> {
    let Objective {
        quadratic,
        linear,
        kinks,
        barrier,
    } = &problem.objective;
    debug_assert!(
        kinks.is_none() && linear.iter().all(|&c| c == 0.0),
        "Newton's method takes a quadratic form and a barrier"
    );
    let Constraints {
        lower,
        upper,
        equalities,
        rows,
        turnover,
    } = &problem.constraints;
    debug_assert!(
        equalities.e.ncols() == 0
            && rows.a.ncols() == 0
            && turnover.is_none()
            && lower.iter().all(|&l| l <= 0.0)
            && upper.iter().all(|&u| u == f64::INFINITY),
        "Newton's method takes no constraints"
    );
    let (Some(sigma), Some(b)) = (quadratic, barrier) else {
        unreachable!("Newton's method needs a quadratic form and a barrier");
    };
    let n = b.len();
    let smallest_budget = b.min();
    let objective = |y: &DVector<f64>| {
        0.5 * y.dot(&(sigma * y)) - b.iter().zip(y.iter()).map(|(b, y)| b * y.ln()).sum::<f64>()
    };
    let mut y = start;

    #[cfg(test)]
    ITERATIONS.set(0);
    let mut previous = f64::INFINITY;
    let mut repeats = Repeats::new();
    for _ in 0..500 {
        #[cfg(test)]
        ITERATIONS.set(ITERATIONS.get() + 1);
        steps.newton += 1;
        if repeats.check(&y, previous) {
            return Err(y);
        }
        let gradient = sigma * &y - b.component_div(&y);
        let mut hessian = sigma.clone();
        for i in 0..n {
            hessian[(i, i)] += b[i] / (y[i] * y[i]);
        }
        let Some(cholesky) = hessian.cholesky() else {
            return Err(y);
        };
        let step = cholesky.solve(&gradient);
        // The squared Newton decrement, which is never negative unless rounding has broken
        // the Hessian. Divided by the smallest budget, it bounds (Δᵢ / yᵢ)² for every i.
        let decrement = gradient.dot(&step);
        if decrement.is_nan() || decrement < 0.0 {
            return Err(y);
        }
        let scaled = decrement / smallest_budget;
        *last = scaled;

        if scaled < 1e-2 {
            // Close enough for full steps, which stay positive and converge quadratically.
            // A line search would only see rounding in f from here on.
            if scaled >= previous {
                // Rounding noise: y is as close as it gets.
                return Ok(y);
            }
            y -= step;
            if scaled < 1e-20 {
                return Ok(y);
            }
            previous = scaled;
            continue;
        }
        previous = f64::INFINITY;

        let current = objective(&y);
        let mut t = 1.0;
        loop {
            let candidate = &y - t * &step;
            if candidate.iter().all(|v| v.is_finite() && *v > 0.0)
                && objective(&candidate) <= current - 0.25 * t * decrement
            {
                y = candidate;
                break;
            }
            t *= 0.5;
            if t < 1e-10 {
                return Err(y);
            }
        }
    }
    Err(y)
}

/// Where Newton's method converged.
#[derive(Debug)]
pub(crate) struct Converged {
    /// The minimizer, to the method's tolerance.
    pub(crate) y: DVector<f64>,
    /// The squared Newton decrement over the smallest `β`, as last measured: at `y` where the
    /// decrement had stopped falling, and otherwise before the last full step to it, which
    /// only lowers it. It bounds `(Δᵢ / yᵢ)²`, the square of how far a step would still move
    /// each variable, relative to it.
    // Nothing reads it until risk parity's report does, in 1.1.0.
    #[allow(dead_code)]
    pub(crate) decrement: f64,
}

/// Catches the Newton iteration coming back to a state it was in, after which it would repeat
/// the same states to its cap. By Brent's method: the state at the 1st, 2nd, 4th, 8th, …
/// iteration is kept, and each later one compared with it, which catches a cycle within a few
/// times its length and the iterations before it, keeping only one state.
struct Repeats {
    kept: Option<(DVector<f64>, f64)>,
    iterations: usize,
    next: usize,
}

impl Repeats {
    fn new() -> Self {
        Repeats {
            kept: None,
            iterations: 0,
            next: 1,
        }
    }

    /// Whether `y` and `previous` are the state kept, which keeps them if this iteration is
    /// one whose state is kept.
    fn check(&mut self, y: &DVector<f64>, previous: f64) -> bool {
        if self
            .kept
            .as_ref()
            .is_some_and(|(kept, kept_previous)| kept == y && *kept_previous == previous)
        {
            return true;
        }
        self.iterations += 1;
        if self.iterations == self.next {
            self.kept = Some((y.clone(), previous));
            self.next *= 2;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{dmatrix, dvector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn it_returns_the_decrement_it_stopped_at_and_counts_its_iterations() {
        // ½(y₀² + 2y₁²) − ln y₀ − ln y₁ is least where each term's slope is its barrier's,
        // y₀ = 1 / y₀ and 2y₁ = 1 / y₁: at (1, 1/√2).
        let problem = Problem::new(
            Objective {
                barrier: Some(dvector![1.0, 1.0]),
                ..Objective::quadratic(dmatrix![1.0, 0.0; 0.0, 2.0], dvector![0.0, 0.0])
            },
            Constraints::bounds(dvector![0.0, 0.0], dvector![f64::INFINITY, f64::INFINITY]),
        );
        let mut steps = Steps::default();
        let converged = solve(&problem, dvector![3.0, 3.0], &mut steps).unwrap();
        assert!((converged.y[0] - 1.0).abs() < 1e-15, "{converged:?}");
        assert!(
            (converged.y[1] - 0.5_f64.sqrt()).abs() < 1e-15,
            "{converged:?}"
        );
        // The decrement last measured is the one it stopped for, below 1e-20: full steps square
        // it on the way down, so it never stalls among rounding first. It's never negative.
        assert!((0.0..1e-20).contains(&converged.decrement), "{converged:?}");

        // Every iteration counted, and nothing else did.
        let iterations = ITERATIONS.get() as u64;
        assert!((4..20).contains(&iterations), "{iterations}");
        assert_eq!(
            steps,
            Steps {
                newton: iterations,
                ..Steps::default()
            }
        );
        // A count is added to, so that a method that solves more than once counts them all.
        let again = solve(&problem, dvector![3.0, 3.0], &mut steps).unwrap();
        assert_eq!(again.y, converged.y);
        assert_eq!(again.decrement, converged.decrement);
        assert_eq!(steps.newton, 2 * iterations);
    }

    #[test]
    fn a_cycle_is_caught_within_a_few_times_its_length_and_the_iterations_before_it() {
        // The state at the 1st, 2nd, 4th and 8th check is kept, each in turn.
        let caught = |state: &dyn Fn(usize) -> (f64, f64)| {
            let mut repeats = Repeats::new();
            (0..100).position(|i| {
                let (y, previous) = state(i);
                repeats.check(&dvector![y], previous)
            })
        };
        // States 0 to 6, then 7, 8, 9 and 10 over and over: a cycle of 4 entered at the 8th
        // check, whose state is kept and comes back at the 12th.
        assert_eq!(
            caught(&|i| ((if i < 7 { i } else { 7 + (i - 7) % 4 }) as f64, 0.0)),
            Some(11)
        );
        // Standing still from the 6th check, at a state first kept at the 8th and seen again at
        // the 9th.
        assert_eq!(caught(&|i| (i.min(5) as f64, 0.0)), Some(8));
        // Nothing repeats when either half of the state never does.
        assert_eq!(caught(&|i| (i as f64, 0.0)), None);
        assert_eq!(caught(&|i| (0.0, i as f64)), None);
    }
}
