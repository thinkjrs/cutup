//! Turnover and transaction costs against current weights, for min variance and
//! mean-variance.

use crate::asset::check_values;
use crate::certificate::{self, Certified, Named, Solve};
use crate::constraints::feasibility::{AtEnd, ReturnRange, TargetProblem, feasible_start};
use crate::kkt::{self, Held};
use crate::methods::{normalized, target_return, within_bounds};
use crate::problem::{Constraints, Equalities, Kinks, Multipliers, Objective, Origin, Problem};
use crate::report::Binding;
use crate::solver::Steps;
use crate::solver::active_set;
use crate::solver::simplex::{self, Outcome, Start};
use crate::{Constraint, CutupError, PerAsset, Returns, WeightBounds};
use nalgebra::{DMatrix, DVector};

/// The trading settings of [`MinVariance`](crate::MinVariance) and
/// [`MeanVariance`](crate::MeanVariance): current weights, and what moving away from them
/// costs or is allowed.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Trading {
    pub(crate) current: Option<PerAsset>,
    pub(crate) penalty: Option<f64>,
    pub(crate) max_turnover: Option<f64>,
    pub(crate) costs: Option<Costs>,
}

/// Proportional transaction costs, per unit of weight traded.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Costs {
    Uniform(f64),
    PerAsset(PerAsset),
}

impl Trading {
    /// The first setting that changes the optimum, by name, or `None` if none does. Current
    /// weights alone don't.
    pub(crate) fn first_setting(&self) -> Option<&'static str> {
        if self.max_turnover.is_some() {
            Some("max_turnover")
        } else if self.penalty.is_some() {
            Some("turnover_penalty")
        } else if self.costs.is_some() {
            Some("transaction_costs")
        } else {
            None
        }
    }

    /// Checks the settings for the assets `labels`, returning the current weights, if any,
    /// divided by their sum, so that they sum to 1 but for that division's rounding: a sum
    /// within `1e-9` of 1 counts as rounding, but a turnover cap of 0 could never be met from
    /// weights that far from it. Current weights by asset are 0 for the assets they leave out.
    /// Returns the transaction costs per asset too.
    pub(crate) fn check(&self, labels: &[String]) -> Result<Checked, CutupError> {
        let n = labels.len();
        let nonnegative = |field: &'static str, value: f64| {
            if value.is_finite() && value >= 0.0 {
                Ok(())
            } else {
                Err(CutupError::InvalidConfig { field, value })
            }
        };
        if let Some(penalty) = self.penalty {
            nonnegative("turnover_penalty", penalty)?;
        }
        if let Some(cap) = self.max_turnover {
            nonnegative("max_turnover", cap)?;
        }
        let costs = match &self.costs {
            Some(Costs::Uniform(cost)) => {
                nonnegative("transaction_costs", *cost)?;
                DVector::from_element(n, *cost)
            }
            Some(Costs::PerAsset(costs)) => {
                let costs = costs.resolve("transaction_costs", labels, None)?;
                check_values("transaction_costs", labels, &costs, |c| {
                    c.is_finite() && c >= 0.0
                })?;
                DVector::from_vec(costs)
            }
            None => DVector::zeros(n),
        };
        let Some(current) = &self.current else {
            return match self.first_setting() {
                Some(_) => Err(CutupError::MissingCurrentWeights),
                None => Ok(Checked {
                    current: None,
                    costs,
                }),
            };
        };
        let current = current.resolve("current_weights", labels, Some(0.0))?;
        check_values("current_weights", labels, &current, f64::is_finite)?;
        let total: f64 = current.iter().sum();
        if (total - 1.0).abs() > 1e-9 {
            return Err(CutupError::InvalidConfig {
                field: "current_weights",
                value: total,
            });
        }
        Ok(Checked {
            current: Some(DVector::from_vec(current) / total),
            costs,
        })
    }
}

/// The settings [`Trading::check`] has checked, in column order.
pub(crate) struct Checked {
    /// The current weights, if any, divided by their sum: summing to 1 but for its rounding.
    pub(crate) current: Option<DVector<f64>>,
    /// The transaction costs per asset, 0 without any.
    pub(crate) costs: DVector<f64>,
}

/// Minimizes `½ wᵀQw − cᵀw + (h/2)κ‖w − w₀‖² + Σᵢ cᵢ|wᵢ − w₀ᵢ|` over portfolios summing to 1,
/// within `bounds` or, without them, long-short, and with the turnover `Σᵢ|wᵢ − w₀ᵢ|` capped
/// if `trading` caps it. `h` is the penalty's curvature in the caller's objective: 1 for min
/// variance's `wᵀΣw + κ‖w − w₀‖²`, which is twice `½ wᵀΣw + ½κ‖w − w₀‖²`, and 2 for
/// mean-variance's `−μᵀw + (γ/2) wᵀΣw + κ‖w − w₀‖²`. It's solved as a [`problem`] with the
/// trading terms, by the active set.
///
/// `q` builds `Q` once the settings, the bounds and the cap have been checked, so that what's
/// wrong with them is reported before what's wrong with the data, as without trading settings
/// and as [`rebalance_to_net_target`] does. Every solve's steps count in `steps`.
pub(crate) fn rebalance(
    data: &Returns,
    q: impl FnOnce() -> Result<DMatrix<f64>, CutupError>,
    c: DVector<f64>,
    bounds: Option<&WeightBounds>,
    trading: &Trading,
    curvature: f64,
    steps: &mut Steps,
) -> Result<Rebalanced, CutupError> {
    let (n, labels) = (c.len(), data.labels());
    let checked = trading.check(labels)?;
    let current = checked.current.ok_or(CutupError::MissingCurrentWeights)?;
    let bounds = resolve_bounds(bounds, labels)?;
    // First, so that groups that can't all be met say so before the cap is checked.
    let inside = if bounds.lower.iter().all(|l| l.is_finite()) {
        Some(feasible_start(&bounds, steps)?)
    } else {
        None
    };
    if let Some(cap) = trading.max_turnover {
        check_cap(&current, &bounds, cap, steps)?;
    }
    // Twice a penalty above half of f64::MAX is infinite, and no covariance plus it is finite,
    // where the largest finite one already holds every weight where it is.
    let penalty = (curvature * trading.penalty.unwrap_or(0.0)).min(f64::MAX);
    let q = q()? + DMatrix::identity(n, n) * penalty;
    // A cap of 0 leaves no portfolio but the current weights, if they're within the bounds.
    // After `q` is built, so that what building it finds wrong with the data, such as an asset
    // that never moves, is reported whatever the cap.
    let stay = trading.max_turnover == Some(0.0) && within(&current, &bounds);
    // The penalty `(h/2)κ‖w − w₀‖²` is in the problem's terms but for its constant.
    let constant = 0.5 * penalty * current.norm_squared();
    let c = c + &current * penalty;
    let kinks = Kinks {
        at: current.clone(),
        slopes: checked.costs,
    };
    // The problem form's linear term is `c` negated, which the active set negates back.
    let objective = Objective::quadratic(q, -c);
    let budget = (&bounds, Equalities::budget(n));
    let problem = problem(objective, budget, kinks, trading.max_turnover);
    if stay {
        return Ok(Rebalanced {
            weights: kept(&current),
            problem,
            multipliers: None,
            constant,
            end: None,
            net: None,
        });
    }
    // Long-short, the optimum without the kinks is a feasible start that, unlike the current
    // weights, isn't at every kink at once. Where there's none, as when a singular covariance
    // lets expected return grow without limit, the costs or the cap may still bound the
    // problem, and the current weights are a feasible start. So are they when the optimum is
    // too ill-conditioned to meet the budget: the solve below only needs somewhere to start.
    let start = match inside {
        Some(start) => start,
        None => match active_set::solve_equalities(&problem) {
            Ok(Some(solved)) => solved.x,
            Ok(None) | Err(CutupError::SingularCovariance) => current.clone(),
            Err(error) => return Err(error),
        },
    };
    let solved = active_set::solve(&problem, start, steps)?;
    Ok(Rebalanced {
        weights: fully_invested(solved.x, &bounds, &current),
        problem,
        multipliers: Some(solved.multipliers),
        constant,
        end: None,
        net: None,
    })
}

/// What a rebalance ends in: the weights to hold, and the problem they're the optimum of, for
/// a report to certify them by.
#[derive(Debug)]
pub(crate) struct Rebalanced {
    /// The weights, as `allocate` returns them: the solver's, fully invested, or the current
    /// ones as they are where nothing is traded.
    pub(crate) weights: Vec<f64>,
    /// The problem, with its trading terms.
    problem: Problem,
    /// What the solver ended with, or `None` where a cap of 0 left the current weights, and
    /// nothing to solve.
    multipliers: Option<Multipliers>,
    /// What the caller's objective has that the problem's leaves out: the penalty's constant,
    /// `(h/2)κ‖w₀‖²`.
    constant: f64,
    /// For a target return at an end of its range, the target's own problem, which this one
    /// stands in for on the end's face.
    end: Option<AtEnd>,
    /// For a target on the return net of costs, what the problem has of it.
    net: Option<NetTarget>,
}

/// A floor on the return net of costs, `μᵀw − Σᵢ cᵢ|wᵢ − w₀ᵢ| ≥ target`, which the problem
/// form has no row for. The problem solved has it in its objective instead, as its multiplier
/// `λ` times the net return: `λμ` in the linear term and `λc` on the kinks.
#[derive(Debug)]
struct NetTarget {
    /// The expected returns `μ`.
    mu: DVector<f64>,
    /// The costs `c`.
    costs: DVector<f64>,
    /// The current weights `w₀`.
    current: DVector<f64>,
    /// The target.
    target: f64,
    /// The multiplier `λ` the search for it ended at: 0 where the least variance already
    /// nets the target.
    multiplier: f64,
    /// The objective without the target's terms: the caller's own, but for the penalty's
    /// constant.
    own: Objective,
}

impl Rebalanced {
    /// What a report says of this rebalance, for an objective `scale` times its problem's:
    /// the objective's value at the weights, the residuals of the optimality conditions
    /// there, and each constraint that binds with its shadow price.
    ///
    /// The multipliers are the solver's, or under a cap of 0 the ones [`staying`] finds. A
    /// target at an end of its range is [restated](AtEnd::restated) as its own problem. And a
    /// target on the net return, which the problem has no row for, counts in the residuals
    /// as the floor it is, and binds, after the budget, where the net return is at it, at
    /// `scale` times its multiplier.
    pub(crate) fn certify(self, named: Named<'_>, scale: f64) -> (f64, Certified) {
        let weights = DVector::from_vec(self.weights);
        let multipliers = match self.multipliers {
            Some(multipliers) => multipliers,
            None => staying(&self.problem, &weights),
        };
        let mut solve = Solve {
            problem: self.problem,
            weights,
            multipliers,
        };
        if let Some(end) = self.end {
            solve = end.restated(solve);
        }
        let Certified {
            mut kkt,
            mut binding,
            several,
        } = certificate::certify(&solve, named, scale);
        let w = &solve.weights;
        let value = match self.net {
            None => solve.problem.objective.value(w),
            Some(net) => {
                let netted = net.mu.dot(w) - net.costs.dot(&(w - &net.current).abs());
                let size = net_size(&net.mu, &net.costs, &net.current, w);
                kkt = kkt::with_floor(kkt, (netted, net.target), size, net.multiplier > 0.0);
                if kkt::at_limit(netted, net.target, size) {
                    let price = scale * net.multiplier;
                    let target = Binding::new(Constraint::TargetReturn, price);
                    binding.insert(binding.len().min(1), target);
                }
                net.own.value(w)
            }
        };
        let certified = Certified {
            kkt,
            binding,
            several,
        };
        (scale * (value + self.constant), certified)
    }
}

/// The multipliers that certify `x`, every kink's own point, as `problem`'s optimum under a
/// turnover cap of 0, which leaves no other point: the least `θ` on the cap that some
/// multipliers `λ` of the equalities and `μ` of the rows that hold go with, and those. That
/// `θ` is what a first unit of turnover would gain.
///
/// With each weight at its kink, what the equalities and the rows push on it, `(Eλ + Aμ)ᵢ`,
/// is stationary within `κᵢ + θ` of its slope `gᵢ`, and a bound that holds a weight takes
/// whatever is past that on its own side. So it's at least `gᵢ − κᵢ − θ` for each weight its
/// floor doesn't hold, and at most `gᵢ + κᵢ + θ` for each its cap doesn't: a linear program in
/// `λ`, `μ` and `θ`, which the simplex method solves for the least `θ`.
///
/// Only rounding trouble fails that program. Then [`staying_on_the_budget`]'s multipliers
/// certify the same point, with a `θ` that may not be the least.
fn staying(problem: &Problem, x: &DVector<f64>) -> Multipliers {
    least_staying(problem, x).unwrap_or_else(|| staying_on_the_budget(problem, x))
}

/// [`staying`]'s linear program, solved, or `None` if the simplex method fails on it. Its
/// variables are `λ`, `μ` and `θ`, then a slack for each condition, and its pivots aren't
/// the method's to count.
fn least_staying(problem: &Problem, x: &DVector<f64>) -> Option<Multipliers> {
    let (objective, constraints) = (&problem.objective, &problem.constraints);
    let (e, a) = (&constraints.equalities.e, &constraints.rows.a);
    let (k, r) = (e.ncols(), a.ncols());
    // Which bounds and rows hold, as the check of the conditions reads them.
    let none = Multipliers {
        equalities: DVector::zeros(k),
        rows: DVector::zeros(r),
        turnover: Some(0.0),
    };
    let standing = kkt::standing(problem, x, &none);
    let slope = match &objective.quadratic {
        Some(q) => q * x + &objective.linear,
        None => objective.linear.clone(),
    };
    let cost = |i: usize| {
        objective
            .kinks
            .as_ref()
            .map_or(0.0, |kinks| kinks.slopes[i])
    };
    // Each condition: its weight, and 1 for "at least `gᵢ − κᵢ − θ`" or −1 for "at most
    // `gᵢ + κᵢ + θ`".
    let mut conditions = Vec::new();
    for (i, held) in standing.bounds.iter().enumerate() {
        let side = held.map(|(side, _)| side);
        if !matches!(side, Some(Held::Lower | Held::Both)) {
            conditions.push((i, 1.0));
        }
        if !matches!(side, Some(Held::Upper | Held::Both)) {
            conditions.push((i, -1.0));
        }
    }
    let m = conditions.len();
    let theta = k + r;
    let columns = theta + 1 + m;
    // `(Eλ + Aμ)ᵢ + θ − s = gᵢ − κᵢ` for the first kind and `(Eλ + Aμ)ᵢ − θ + s = gᵢ + κᵢ`
    // for the second, with a slack `s ≥ 0` of its own.
    let mut program = DMatrix::zeros(m, columns);
    let mut rhs = DVector::zeros(m);
    for (row, &(i, sign)) in conditions.iter().enumerate() {
        program.view_mut((row, 0), (1, k)).copy_from(&e.row(i));
        program.view_mut((row, k), (1, r)).copy_from(&a.row(i));
        program[(row, theta)] = sign;
        program[(row, theta + 1 + row)] = -sign;
        rhs[row] = slope[i] - sign * cost(i);
    }
    // `λ` takes either sign, a row's multiplier the sign of the limit it holds at, and `θ`
    // and the slacks are never negative. A row that doesn't hold has no multiplier.
    let mut lower = DVector::zeros(columns);
    let mut upper = DVector::from_element(columns, f64::INFINITY);
    lower.rows_mut(0, k).fill(f64::NEG_INFINITY);
    for j in 0..r {
        (lower[k + j], upper[k + j]) = match standing.rows[j] {
            Some(Held::Lower) => (0.0, f64::INFINITY),
            Some(Held::Upper) => (f64::NEG_INFINITY, 0.0),
            Some(Held::Both) => (f64::NEG_INFINITY, f64::INFINITY),
            None => (0.0, 0.0),
        };
    }
    let mut least = DVector::zeros(columns);
    least[theta] = 1.0;
    let constraints = Constraints {
        equalities: Equalities {
            e: program.transpose(),
            b: rhs,
            origins: vec![Origin::Formulation; m],
        },
        ..Constraints::bounds(lower, upper)
    };
    let program = Problem::new(Objective::linear(least), constraints);
    let solved = simplex::solve(&program, Start::Cold(&[]), &mut Steps::default());
    let Ok((Outcome::Optimal(solution), _)) = solved else {
        return None;
    };
    Some(Multipliers {
        equalities: solution.x.rows(0, k).into_owned(),
        rows: solution.x.rows(k, r).into_owned(),
        turnover: Some(solution.x[theta]),
    })
}

/// Multipliers that certify `x` as [`staying`]'s do, in closed form, with `λ` for the budget,
/// `θ` for the cap and 0 for the rest: the least `θ` where only the budget pushes on the
/// weights, and a valid one whatever else does.
///
/// A slope `gᵢ − λ` within `κᵢ + θ` of 0 is stationary, and a bound that holds a weight takes
/// whatever is past that on its own side. So `λ` is at least `gᵢ − κᵢ − θ` for each weight
/// above its floor, and at most `gᵢ + κᵢ + θ` for each below its cap. The least `θ` that
/// leaves room between the two is half of what the largest of the first is above the smallest
/// of the second by, or 0, and `λ` is halfway between them.
fn staying_on_the_budget(problem: &Problem, x: &DVector<f64>) -> Multipliers {
    let (objective, constraints) = (&problem.objective, &problem.constraints);
    let slope = match &objective.quadratic {
        Some(q) => q * x + &objective.linear,
        None => objective.linear.clone(),
    };
    let cost = |i: usize| {
        objective
            .kinks
            .as_ref()
            .map_or(0.0, |kinks| kinks.slopes[i])
    };
    let (mut least, mut most) = (f64::NEG_INFINITY, f64::INFINITY);
    for i in 0..x.len() {
        if x[i] > constraints.lower[i] {
            least = least.max(slope[i] - cost(i));
        }
        if x[i] < constraints.upper[i] {
            most = most.min(slope[i] + cost(i));
        }
    }
    let (lambda, theta) = match (least.is_finite(), most.is_finite()) {
        (true, true) => (0.5 * (least + most), (0.5 * (least - most)).max(0.0)),
        (true, false) => (least, 0.0),
        (false, true) => (most, 0.0),
        (false, false) => (0.0, 0.0),
    };
    let equalities = &constraints.equalities;
    let budget = |j: usize| equalities.origins[j] == Origin::Budget;
    Multipliers {
        equalities: DVector::from_fn(
            equalities.b.len(),
            |j, _| {
                if budget(j) { lambda } else { 0.0 }
            },
        ),
        rows: DVector::zeros(constraints.rows.a.ncols()),
        turnover: Some(theta),
    }
}

/// The problem of minimizing `objective` subject to `equalities` within `bounds`, with the
/// trading terms' part of it: the costs as `kinks` at the current weights, and the turnover
/// from them capped at `cap` if there's one.
fn problem(
    mut objective: Objective,
    (bounds, equalities): (&active_set::Bounds, Equalities),
    kinks: Kinks,
    cap: Option<f64>,
) -> Problem {
    objective.kinks = Some(kinks);
    let mut constraints = super::bounds::constraints(bounds);
    constraints.equalities = equalities;
    constraints.turnover = cap;
    Problem::new(objective, constraints)
}

/// Whether each of `weights` is within its own `bounds`, exactly.
fn within(weights: &DVector<f64>, bounds: &active_set::Bounds) -> bool {
    (0..weights.len()).all(|i| bounds.lower[i] <= weights[i] && weights[i] <= bounds.upper[i])
}

/// The `current` weights as the weights to hold, as they are: the answer when nothing is
/// traded. They sum to 1 as nearly as [`Trading::check`] could scale them to, and meeting the
/// budget from there would trade one of them by the rounding of that sum. A weight of -0.0
/// comes back as 0.0, as [`within_bounds`] returns it.
fn kept(current: &DVector<f64>) -> Vec<f64> {
    current.iter().map(|w| w + 0.0).collect()
}

/// The solver's `weights`, summing to 1: [within `bounds`](within_bounds) where they're finite,
/// or long-short, with none to keep, [scaled](normalized) to it. With every bound infinite,
/// every weight has the same room, and `within_bounds` would leave all of the rounding to the
/// first asset, even one the solver left at 0, where scaling leaves a 0 at 0.
///
/// Weights that are each within the rounding of a sum of them from the `current` ones trade
/// nothing, as when costs, a penalty or a cap leave no trade worth making, so they're the
/// current weights [as they are](kept), if those are within the bounds. The solver holds a
/// weight at its current one exactly, but it finds the last of them from the budget, an ulp
/// off, and meeting the budget again would move another.
fn fully_invested(
    weights: DVector<f64>,
    bounds: &active_set::Bounds,
    current: &DVector<f64>,
) -> Vec<f64> {
    let rounding = active_set::sum_rounding(current.len(), current.amax().max(1.0));
    // Not within it if it's NaN, which stays for `allocate` to reject.
    let held = |(w, c): (&f64, &f64)| (w - c).abs() <= rounding;
    if within(current, bounds) && weights.iter().zip(current.iter()).all(held) {
        return kept(current);
    }
    if bounds.lower.iter().all(|l| l.is_finite()) {
        within_bounds(weights.as_slice(), bounds)
    } else {
        normalized(weights)
    }
}

/// Minimizes `wᵀΣw + κ‖w − w₀‖²` over portfolios summing to 1 with expected return
/// `μᵀw = target`, within `bounds` or, without them, long-short, with the turnover
/// `Σᵢ|wᵢ − w₀ᵢ|` capped at `cap`, `κ` being `trading`'s penalty, if any. The caller sends
/// costs to [`rebalance_to_net_target`] instead. `cov` builds the covariance, once an
/// unreachable target has been rejected. Every solve's steps count in `steps`.
pub(crate) fn rebalance_to_target(
    data: &Returns,
    cov: impl FnOnce() -> Result<DMatrix<f64>, CutupError>,
    (mu, target): (DVector<f64>, f64),
    bounds: Option<&WeightBounds>,
    trading: &Trading,
    cap: f64,
    steps: &mut Steps,
) -> Result<Rebalanced, CutupError> {
    let (n, labels) = (mu.len(), data.labels());
    let current = trading
        .check(labels)?
        .current
        .ok_or(CutupError::MissingCurrentWeights)?;
    let penalty = trading.penalty.unwrap_or(0.0);
    let (
        cov,
        TargetProblem {
            equalities,
            bounds,
            start,
            end,
        },
    ) = match bounds {
        Some(bounds) => {
            let problem = ReturnRange::target_problem(&mu, bounds.resolve(labels)?, target, steps)?;
            (cov()?, problem)
        }
        None => {
            let cov = cov()?;
            // The least variance at the target, which meets the target's equalities.
            let start = target_return(&cov, &mu, target)?;
            let equalities = Equalities::target_return(&mu, target);
            let bounds = unbounded(n);
            (
                cov,
                TargetProblem {
                    equalities,
                    bounds,
                    start,
                    end: None,
                },
            )
        }
    };
    // With only the budget, as at an end of the range, the closed form gives the least.
    let minimum = if cap.is_infinite() {
        0.0
    } else if equalities.e.ncols() == 1 {
        minimum_turnover(&current, &bounds, steps)?
    } else {
        least_turnover(&current, &equalities, &bounds, steps)?
    };
    // A cap at the least turnover leaves only the portfolios that reach it, which the solver
    // finds only to the rounding of the target's constraint, a little worse than the linear
    // program. So within rounding of the least, as for bounds that sum to 1, counts as at it.
    let rounding = 1e-12 * minimum.max(1.0);
    if minimum > cap + rounding {
        return Err(CutupError::InfeasibleTurnover { minimum, cap });
    }
    // A cap of 0 leaves no portfolio but the current weights, if they're within the bounds.
    // They're at the target, or within the rounding above of it, or the least turnover to it
    // would be above the cap: no trade is what a cap of 0 asks for, rather than one of that
    // rounding to meet the target to the last place.
    let stay = cap == 0.0 && within(&current, &bounds);
    // Half of wᵀΣw + κ‖w − w₀‖², less a constant: ½wᵀ(Σ + κI)w − κw₀ᵀw. Its linear term in
    // the problem form is `κw₀` negated, which the active set negates back. With no costs, the
    // kinks only give the cap its points.
    let constant = 0.5 * penalty * current.norm_squared();
    let q = cov + DMatrix::identity(n, n) * penalty;
    let c = &current * penalty;
    let kinks = Kinks::free(current.clone());
    let cap = Some(cap.max(minimum + rounding));
    let problem = problem(
        Objective::quadratic(q, -c),
        (&bounds, equalities),
        kinks,
        cap,
    );
    if stay {
        return Ok(Rebalanced {
            weights: kept(&current),
            problem,
            multipliers: None,
            constant,
            end,
            net: None,
        });
    }
    let solved = active_set::solve(&problem, start, steps)?;
    Ok(Rebalanced {
        weights: fully_invested(solved.x, &bounds, &current),
        problem,
        multipliers: Some(solved.multipliers),
        constant,
        end,
        net: None,
    })
}

/// Minimizes `wᵀΣw + κ‖w − w₀‖²` over portfolios summing to 1 with a net return
/// `μᵀw − Σᵢ cᵢ|wᵢ − w₀ᵢ|` of at least `target`, within `bounds` or, without them, long-short,
/// with the turnover capped at `cap`, `κ` and `c` being `trading`'s penalty and costs. With
/// every cost 0, it's [`rebalance_to_target`].
///
/// The net return is concave, so this is convex. A multiplier `λ ≥ 0` on the target turns it
/// into the kinked problem `½wᵀ(Σ + κI)w − (κw₀ + λμ)ᵀw + λΣᵢ cᵢ|wᵢ − w₀ᵢ|`, whose optimum's
/// net return grows with `λ`, so [`active_set::search_multiplier`] finds the `λ` that reaches the
/// target. If the optimum at `λ = 0`, the least variance within the bounds and the cap,
/// already nets the target, that's the answer.
///
/// Where some trade adds no variance, the net return doesn't grow steadily: it jumps past the
/// target between two `λ` with none between them, which are 0 and the least `λ` there is
/// where the least variance is reached by more portfolios than one. The two solutions are
/// optima at what is, to rounding, one `λ`, and so is every point between them, so the answer
/// is the one that [nets the target](active_set::meet), by the lower `λ` and its
/// multipliers: at no variance more than the least, a target gross of costs is met the same
/// way.
///
/// # Errors
///
/// [`CutupError::Unbounded`], long-short, if `Σ + κI` is singular and some fully invested
/// portfolio adds net return without adding variance: the least variance is then reached
/// along a whole line of portfolios, and every `λ > 0` runs off along it.
/// [`CutupError::TargetReturnOutOfRange`] if no portfolio within the bounds and the cap nets
/// `target`, with `lowest` −∞, since every target up to `highest` is reachable, and
/// [`CutupError::InfeasibleTurnover`] if no portfolio within the bounds is within the cap,
/// both before `cov` builds the covariance.
pub(crate) fn rebalance_to_net_target(
    data: &Returns,
    cov: impl FnOnce() -> Result<DMatrix<f64>, CutupError>,
    (mu, target): (DVector<f64>, f64),
    bounds: Option<&WeightBounds>,
    trading: &Trading,
    cap: f64,
    steps: &mut Steps,
) -> Result<Rebalanced, CutupError> {
    let (n, labels) = (mu.len(), data.labels());
    let checked = trading.check(labels)?;
    // Costs of 0 charge nothing, so they change nothing: the target is the expected return,
    // exactly, as without them.
    if checked.costs.iter().all(|&cost| cost == 0.0) {
        return rebalance_to_target(data, cov, (mu, target), bounds, trading, cap, steps);
    }
    let current = checked.current.ok_or(CutupError::MissingCurrentWeights)?;
    let costs = checked.costs;
    let bounds = resolve_bounds(bounds, labels)?;
    // First, so that groups that can't all be met say so before the linear programs below.
    let start = if bounds.lower.iter().all(|l| l.is_finite()) {
        feasible_start(&bounds, steps)?
    } else {
        current.clone()
    };
    // A cap of 0 leaves no portfolio but the current weights, if they're within the bounds.
    let stay = cap == 0.0 && within(&current, &bounds);
    let cap = cap.max(check_cap(&current, &bounds, cap, steps)?);
    let (highest, rounding) = highest_net_return(&current, (&mu, &costs), &bounds, cap, steps)?;
    if target > highest + rounding {
        return Err(CutupError::TargetReturnOutOfRange {
            target_return: target,
            lowest: f64::NEG_INFINITY,
            highest,
        });
    }
    // A target within rounding of the highest is at it, which a large enough λ reaches.
    let target = target.min(highest);

    let penalty = trading.penalty.unwrap_or(0.0);
    let q = cov()? + DMatrix::identity(n, n) * penalty;
    let anchor = &current * penalty;
    let constant = 0.5 * penalty * current.norm_squared();
    // The problem at a multiplier `lambda` on the target.
    let posed = |lambda: f64| {
        let c = &anchor + &mu * lambda;
        let kinks = Kinks {
            at: current.clone(),
            slopes: &costs * lambda,
        };
        // The problem form's linear term is `c` negated, which the active set negates back.
        let objective = Objective::quadratic(q.clone(), -c);
        let budget = (&bounds, Equalities::budget(n));
        problem(objective, budget, kinks, cap.is_finite().then_some(cap))
    };
    // What a report certifies the weights by: the problem at the multiplier they were found
    // at, and the target that multiplier is of.
    let ended = |weights: Vec<f64>, multiplier: f64, multipliers: Option<Multipliers>| {
        let net = NetTarget {
            mu: mu.clone(),
            costs: costs.clone(),
            current: current.clone(),
            target,
            multiplier,
            own: Objective::quadratic(q.clone(), -&anchor),
        };
        Rebalanced {
            weights,
            problem: posed(multiplier),
            multipliers,
            constant,
            end: None,
            net: Some(net),
        }
    };
    if stay {
        return Ok(ended(kept(&current), 0.0, None));
    }
    let net = |w: &DVector<f64>| mu.dot(w) - costs.dot(&(w - &current).abs());
    let mut solve = |lambda: f64, start: DVector<f64>| {
        let solved = active_set::solve(&posed(lambda), start, steps)?;
        Ok((-net(&solved.x), Some(solved)))
    };
    // The net return is a sum over the assets, which rounds by a few ulps of its terms.
    let slack = |w: &DVector<f64>| active_set::sum_rounding(n, net_terms(&mu, &costs, &current, w));
    // The search doubles λ from its first value until it nets the target, then narrows it
    // down, so it finds λ from any first value the solver can handle. From the data's own
    // scale and, if the search doesn't converge from there, from 1, where it started before
    // that: neither start suits every problem. With one asset's returns far larger than the
    // rest, the scale is that asset's, and the solver can break down at a multiplier that
    // doubling from 1 never visits, as it can the other way round.
    let mut search = |first: f64| {
        active_set::search_multiplier(&mut solve, (-target, &slack), first, start.clone())
    };
    let found = match search(first_multiplier(&q, &mu, &costs)) {
        Err(CutupError::NotConverged) => search(1.0)?,
        found => found?,
    };
    // The search can end with the net return past the target, by more than a report reads as
    // at it, and no multiplier left to try before one that nets too little: where some trade
    // adds no variance, the net return jumps. Then the answer is where it meets the target
    // between the two solutions.
    let size = net_size(&mu, &costs, &current, &found.solved.x);
    let too_little = found
        .past
        .filter(|_| !kkt::at_limit(net(&found.solved.x), target, size));
    let (solved, multiplier) = match too_little {
        Some((past, below)) => {
            // What the search holds to its limit: the net return, negated.
            let short = |w: &DVector<f64>| -net(w);
            let met = active_set::meet(&found.solved.x, &past, -target, &short);
            (met, below)
        }
        None => (found.solved, found.multiplier),
    };
    let weights = fully_invested(solved.x, &bounds, &current);
    Ok(ended(weights, multiplier, Some(solved.multipliers)))
}

/// Where [`rebalance_to_net_target`]'s search for the target's multiplier `λ` starts. `λ` is
/// the variance given up for a unit of net return, so it's on the scale of `q`'s variances
/// over the returns `mu` and the `costs`: the largest of the one over the largest of the
/// others, or 1 if that's 0 or overflows.
///
/// From 1 whatever the data's scale, a `λ` many orders of magnitude above the one that nets
/// the target is the first tried. Long-short, the optimum there is leveraged by as many, the
/// solver loses the budget in its rounding, and the search failed without converging on
/// returns scaled down by `1e-8`, where `λ` scales with them.
fn first_multiplier(q: &DMatrix<f64>, mu: &DVector<f64>, costs: &DVector<f64>) -> f64 {
    match q.diagonal().amax() / (mu.amax() + costs.amax()) {
        ratio if ratio.is_finite() && ratio > 0.0 => ratio,
        _ => 1.0,
    }
}

/// The least turnover `Σᵢ|wᵢ − w₀ᵢ|` from `current` to a portfolio meeting `equalities` within
/// `bounds`. Unlike [`minimum_turnover`], it allows for constraints besides the budget, such as
/// a target return.
fn least_turnover(
    current: &DVector<f64>,
    equalities: &Equalities,
    bounds: &active_set::Bounds,
    steps: &mut Steps,
) -> Result<f64, CutupError> {
    let n = current.len();
    let trades = Trades::new(current, equalities, bounds, None);
    // The purchases and sales; not the weights or the groups' totals.
    let cost = DVector::from_fn(trades.columns(), |j, _| {
        if (n..3 * n).contains(&j) { 1.0 } else { 0.0 }
    });
    // A feasible portfolio exists, and turnover is bounded below by 0.
    match trades.solve(&cost, steps)? {
        Outcome::Optimal(solution) => Ok(solution.objective),
        _ => Err(CutupError::NotConverged),
    }
}

/// The highest net return `μᵀw − Σᵢ cᵢ|wᵢ − w₀ᵢ|` of a portfolio summing to 1 within `bounds`,
/// with the turnover capped at `cap`, and the rounding of the net return there, or infinity
/// if it grows without limit. The caller has checked that some portfolio is within the cap.
fn highest_net_return(
    current: &DVector<f64>,
    (mu, costs): (&DVector<f64>, &DVector<f64>),
    bounds: &active_set::Bounds,
    cap: f64,
    steps: &mut Steps,
) -> Result<(f64, f64), CutupError> {
    let n = current.len();
    let trades = Trades::new(
        current,
        &Equalities::budget(n),
        bounds,
        cap.is_finite().then_some(cap),
    );
    let cost = DVector::from_fn(trades.columns(), |j, _| match j {
        _ if j < n => -mu[j],
        _ if j < 3 * n => costs[j % n],
        _ => 0.0,
    });
    match trades.solve(&cost, steps)? {
        Outcome::Optimal(solution) => {
            let w = solution.x.rows(0, n).into_owned();
            // The net return rounds with its terms. And the program meets the budget exactly
            // only by trading what rounding leaves of it, at up to the dearest cost: with
            // expected returns of 0 that trade is the whole net return, and weights that net
            // a target exactly, such as the current ones, would read as out of reach.
            let budget = costs.amax() * active_set::sum_rounding(n, 1.0);
            Ok((
                -solution.objective,
                1e-12 * net_terms(mu, costs, current, &w) + budget,
            ))
        }
        Outcome::Unbounded => Ok((f64::INFINITY, 0.0)),
        Outcome::Infeasible => Err(CutupError::NotConverged),
    }
}

/// The terms of `w`'s net return from `current`, `Σᵢ|μᵢwᵢ| + Σᵢ cᵢ|wᵢ − w₀ᵢ|`, which its
/// rounding scales with.
fn net_terms(
    mu: &DVector<f64>,
    costs: &DVector<f64>,
    current: &DVector<f64>,
    w: &DVector<f64>,
) -> f64 {
    mu.component_mul(w).abs().sum() + costs.dot(&(w - current).abs())
}

/// What `w`'s net return from `current` is measured against in a report: its
/// [terms](net_terms), and the largest return and the largest cost times the largest weight,
/// since every weight carries rounding of that size. With no return expected of any asset
/// and nothing traded, the terms alone are 0.
fn net_size(
    mu: &DVector<f64>,
    costs: &DVector<f64>,
    current: &DVector<f64>,
    w: &DVector<f64>,
) -> f64 {
    net_terms(mu, costs, current, w) + (mu.amax() + costs.amax()) * w.amax()
}

/// The linear program over the weights `w` and the trades to them from `current`,
/// `w − w₀ = p − s`, with purchases `p` and sales `s` both nonnegative, so that `Σᵢ(pᵢ + sᵢ)`
/// is at least the turnover, and equal to it at an optimum that charges for trading. The
/// weights meet `eᵀw = b` within `bounds`, and with a cap a slack variable makes
/// `Σᵢ(pᵢ + sᵢ) ≤ cap` a row. Each of the bounds' groups gets a row too, `aⱼᵀw − tⱼ = 0`, with
/// its total `tⱼ` within its limits. The variables are `w`, `p` and `s`, then the cap's slack,
/// then the groups' totals. The trades' rows are the formulation's, and the others are labeled
/// as the equalities', the turnover cap and each group.
struct Trades {
    a: DMatrix<f64>,
    rhs: DVector<f64>,
    origins: Vec<Origin>,
    lower: DVector<f64>,
    upper: DVector<f64>,
}

impl Trades {
    fn new(
        current: &DVector<f64>,
        equalities: &Equalities,
        bounds: &active_set::Bounds,
        cap: Option<f64>,
    ) -> Self {
        let (e, b) = (&equalities.e, &equalities.b);
        let (n, k) = e.shape();
        let capped = usize::from(cap.is_some());
        let groups = &bounds.rows;
        let r = groups.a.ncols();
        let (rows, columns) = (n + k + capped + r, 3 * n + capped + r);
        let mut a = DMatrix::zeros(rows, columns);
        let mut rhs = DVector::zeros(rows);
        for i in 0..n {
            a[(i, i)] = 1.0;
            a[(i, n + i)] = -1.0;
            a[(i, 2 * n + i)] = 1.0;
            rhs[i] = current[i];
            for r in 0..k {
                a[(n + r, i)] = e[(i, r)];
            }
        }
        rhs.rows_mut(n, k).copy_from(b);
        if let Some(cap) = cap {
            a.row_mut(n + k).columns_mut(n, 2 * n + 1).fill(1.0);
            rhs[n + k] = cap;
        }
        let (first_row, first_total) = (rows - r, columns - r);
        a.view_mut((first_row, 0), (r, n))
            .copy_from(&groups.a.transpose());
        a.view_mut((first_row, first_total), (r, r))
            .fill_diagonal(-1.0);
        let mut origins = vec![Origin::Formulation; n];
        origins.extend(&equalities.origins);
        origins.extend(cap.map(|_| Origin::Turnover));
        origins.extend((0..r).map(Origin::Group));
        Trades {
            a,
            rhs,
            origins,
            lower: DVector::from_fn(columns, |j, _| match j {
                _ if j < n => bounds.lower[j],
                _ if j < first_total => 0.0,
                _ => groups.lower[j - first_total],
            }),
            upper: DVector::from_fn(columns, |j, _| match j {
                _ if j < n => bounds.upper[j],
                _ if j < first_total => f64::INFINITY,
                _ => groups.upper[j - first_total],
            }),
        }
    }

    fn columns(&self) -> usize {
        self.a.ncols()
    }

    /// The program at `cost`, from scratch, its pivots counted in `steps`.
    fn solve(&self, cost: &DVector<f64>, steps: &mut Steps) -> Result<Outcome, CutupError> {
        let constraints = Constraints {
            equalities: Equalities {
                e: self.a.transpose(),
                b: self.rhs.clone(),
                origins: self.origins.clone(),
            },
            ..Constraints::bounds(self.lower.clone(), self.upper.clone())
        };
        let problem = Problem::new(Objective::linear(cost.clone()), constraints);
        Ok(simplex::solve(&problem, Start::Cold(&[]), steps)?.0)
    }
}

/// `bounds` resolved for the assets `labels` or, without them, none: long-short.
fn resolve_bounds(
    bounds: Option<&WeightBounds>,
    labels: &[String],
) -> Result<active_set::Bounds, CutupError> {
    match bounds {
        Some(bounds) => bounds.resolve(labels),
        None => Ok(unbounded(labels.len())),
    }
}

/// No bounds on `n` weights.
fn unbounded(n: usize) -> active_set::Bounds {
    active_set::Bounds::new(
        DVector::from_element(n, f64::NEG_INFINITY),
        DVector::from_element(n, f64::INFINITY),
    )
}

/// The least turnover from `current` into `bounds`, or [`CutupError::InfeasibleTurnover`] if
/// it's above `cap` by more than summing it rounds by: a few ulps of the largest current
/// weight, or of 1. Long-short weights of 65 and -64 sum to 1 only to an ulp of 65, and that
/// far from 1 isn't a trade a cap of 0 leaves unmade.
fn check_cap(
    current: &DVector<f64>,
    bounds: &active_set::Bounds,
    cap: f64,
    steps: &mut Steps,
) -> Result<f64, CutupError> {
    let minimum = minimum_turnover(current, bounds, steps)?;
    if minimum > cap + active_set::sum_rounding(current.len(), current.amax().max(1.0)) {
        return Err(CutupError::InfeasibleTurnover { minimum, cap });
    }
    Ok(minimum)
}

/// The least turnover from `current` to a portfolio summing to 1 within `bounds`: move each
/// weight into its bounds, then make up what that left over or short of 1 on assets with room.
/// Every unit of that last step is turned over once, wherever it goes. With groups, which
/// that can break, from the linear program.
fn minimum_turnover(
    current: &DVector<f64>,
    bounds: &active_set::Bounds,
    steps: &mut Steps,
) -> Result<f64, CutupError> {
    let n = current.len();
    if bounds.rows.a.ncols() != 0 {
        return least_turnover(current, &Equalities::budget(n), bounds, steps);
    }
    let clipped = DVector::from_fn(n, |i, _| current[i].clamp(bounds.lower[i], bounds.upper[i]));
    Ok((&clipped - current).abs().sum() + (1.0 - clipped.sum()).abs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kkt;
    use crate::{Allocation, MeanVariance, MinVariance, Returns, WeightBounds, Weights};
    use nalgebra::{dmatrix, dvector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    fn allocator() -> Returns {
        Returns::returns_matrix(dmatrix![
             0.010, -0.020,  0.005;
            -0.004,  0.015,  0.002;
             0.007,  0.003, -0.006;
             0.002, -0.001,  0.004;
            -0.003,  0.006,  0.001
        ])
        .unwrap()
    }

    #[test]
    fn a_cap_trades_beside_an_asset_of_near_zero_variance() {
        // scales4's volatilities run from 1e-2 to 1e-10. In the solver's units, where every
        // variance is 1, the cap's slope on the 1e-10 asset is about 1e10 times the others',
        // and measured against it the first asset's rate passed for rounding: the cap kept the
        // current weights, though trading 0.3 of them, within the cap, earns far more.
        let data = crate::test_support::datasets()
            .into_iter()
            .find(|(name, _)| name == "scales4")
            .unwrap()
            .1;
        let mean = crate::test_support::sample_mean(&data);
        let utility = |w: &[f64]| {
            let weights = Weights::from(w.to_vec());
            mean.dot(&DVector::from_column_slice(w))
                - 5.0 * crate::test_support::portfolio_variance(&data, &weights)
        };
        let method = MeanVariance::risk_aversion(10.0)
            .current_weights([0.25; 4])
            .max_turnover(0.3);
        let weights = data.allocate(&method).unwrap();
        let better = [0.1, 0.25, 0.25, 0.4];
        assert!(
            utility(weights.as_slice()) >= utility(&better),
            "{weights:?}: {} against {}",
            utility(weights.as_slice()),
            utility(&better)
        );
        // Costs of 0.0014 kept the current weights the same way, though the trade the
        // method makes at costs of 0.00139 nets more at 0.0014 too.
        let net = |w: &[f64], cost: f64| {
            utility(w) - cost * w.iter().map(|x| (x - 0.25).abs()).sum::<f64>()
        };
        let at = |cost: f64| {
            data.allocate(
                &MeanVariance::risk_aversion(10.0)
                    .current_weights([0.25; 4])
                    .transaction_costs(cost),
            )
            .unwrap()
        };
        let trade = at(0.00139);
        let weights = at(0.0014);
        assert!(
            net(weights.as_slice(), 0.0014) >= net(trade.as_slice(), 0.0014),
            "{weights:?}: {} against {trade:?}: {}",
            net(weights.as_slice(), 0.0014),
            net(trade.as_slice(), 0.0014)
        );
    }

    #[test]
    fn settings_need_current_weights() {
        let allocator = allocator();
        for method in [
            MinVariance::default().max_turnover(0.1),
            MinVariance::default().turnover_penalty(1e-4),
        ] {
            assert_eq!(
                method.allocate(&allocator),
                Err(CutupError::MissingCurrentWeights)
            );
        }
        assert_eq!(
            MeanVariance::risk_aversion(10.0)
                .transaction_costs(0.001)
                .allocate(&allocator),
            Err(CutupError::MissingCurrentWeights)
        );
    }

    #[test]
    fn current_weights_are_checked_even_alone() {
        let allocator = allocator();
        let invalid = |value| {
            Err(CutupError::InvalidConfig {
                field: "current_weights",
                value,
            })
        };
        assert_eq!(
            MinVariance::default()
                .current_weights([0.5, 0.5, 0.5])
                .allocate(&allocator),
            invalid(1.5)
        );
        assert_eq!(
            MinVariance::default()
                .current_weights([0.5, 0.5])
                .max_turnover(0.1)
                .allocate(&allocator),
            Err(CutupError::DimensionMismatch {
                field: "current_weights",
                expected: 3,
                actual: 2
            })
        );
        // Current weights alone change nothing.
        assert_eq!(
            MinVariance::default()
                .current_weights([0.2, 0.3, 0.5])
                .allocate(&allocator),
            MinVariance::default().allocate(&allocator)
        );
    }

    #[test]
    fn settings_are_checked() {
        let allocator = allocator();
        let from = || MeanVariance::risk_aversion(10.0).current_weights([0.2, 0.3, 0.5]);
        let invalid = |field, value| Err(CutupError::InvalidConfig { field, value });
        assert_eq!(
            from().max_turnover(-0.1).allocate(&allocator),
            invalid("max_turnover", -0.1)
        );
        assert_eq!(
            from().turnover_penalty(-1.0).allocate(&allocator),
            invalid("turnover_penalty", -1.0)
        );
        assert_eq!(
            from().transaction_costs(-0.001).allocate(&allocator),
            invalid("transaction_costs", -0.001)
        );
        assert_eq!(
            from()
                .transaction_costs_per_asset([0.001, 0.002])
                .allocate(&allocator),
            Err(CutupError::DimensionMismatch {
                field: "transaction_costs",
                expected: 3,
                actual: 2
            })
        );
        for bad in [-0.001, f64::INFINITY] {
            assert_eq!(
                from()
                    .transaction_costs_per_asset([0.001, bad, 0.0])
                    .allocate(&allocator),
                Err(CutupError::InvalidAssetValue {
                    field: "transaction_costs",
                    column: 1,
                    asset: "1".into(),
                    value: bad
                })
            );
        }
    }

    fn net_return(weights: &Weights, current: [f64; 3], cost: f64) -> f64 {
        let mu = [0.0024, 0.0006, 0.0012];
        let gross: f64 = weights.iter().zip(mu).map(|(w, m)| w * m).sum();
        gross - cost * turnover(weights, current)
    }

    #[test]
    fn a_target_return_with_costs_is_a_floor_on_the_net_return() {
        // Expected returns 0.0024, 0.0006 and 0.0012; the current weights return 0.00126.
        // At a cost of 0.0004, moving a unit from the second asset to the first nets 0.001,
        // and from the third 0.0004, so all in the first nets the most: 0.00176.
        let allocator = allocator();
        let current = [0.2, 0.3, 0.5];
        let method = |target| {
            MeanVariance::target_return(target)
                .current_weights(current)
                .transaction_costs(0.0004)
        };
        let weights = method(0.0015).allocate(&allocator).unwrap();
        assert!((net_return(&weights, current, 0.0004) - 0.0015).abs() < 1e-15);
        // Within rounding of the highest net return, the target is at it.
        let weights = method(0.00176 + 1e-17).allocate(&allocator).unwrap();
        assert!((weights[0] - 1.0).abs() < 1e-12, "{weights}");
        let Err(CutupError::TargetReturnOutOfRange {
            target_return,
            lowest,
            highest,
        }) = method(0.0018).allocate(&allocator)
        else {
            panic!("expected TargetReturnOutOfRange");
        };
        assert_eq!((target_return, lowest), (0.0018, f64::NEG_INFINITY));
        assert!((highest - 0.00176).abs() < 1e-15, "{highest}");
        // Costs of 0 change nothing: the target is exact, as without them, even below the
        // least variance portfolio's return, where a floor wouldn't bind.
        let free = MeanVariance::target_return(0.0007).current_weights(current);
        let zero = free.clone().transaction_costs(0.0).allocate(&allocator);
        assert_eq!(zero, free.turnover_penalty(0.0).allocate(&allocator));
        assert!((net_return(&zero.unwrap(), current, 0.0) - 0.0007).abs() < 1e-15);
        // Below the least variance portfolio's net return, the target doesn't bind.
        assert_eq!(
            method(-1.0).allocate(&allocator),
            MinVariance::default().allocate(&allocator)
        );
        // A cap below the turnover into the bounds, 0.2, fails as such, before the target.
        let capped = method(0.0018)
            .max_turnover(0.1)
            .bounds(WeightBounds::uniform(0.0, 0.4))
            .allocate(&allocator);
        assert!(
            matches!(capped, Err(CutupError::InfeasibleTurnover { minimum, cap: 0.1 })
                if (minimum - 0.2).abs() < 1e-15),
            "{capped:?}"
        );
    }

    #[test]
    fn a_target_return_with_a_penalty_stays_closer_to_the_current_weights() {
        let allocator = allocator();
        let current = [0.2, 0.3, 0.5];
        let method = MeanVariance::target_return(0.0018).current_weights(current);
        let free = method
            .clone()
            .turnover_penalty(0.0)
            .allocate(&allocator)
            .unwrap();
        assert_eq!(
            Ok(&free),
            MeanVariance::target_return(0.0018)
                .allocate(&allocator)
                .as_ref()
        );
        let penalized = method.turnover_penalty(1e-3).allocate(&allocator).unwrap();
        // Still exactly at the target.
        assert!((net_return(&penalized, current, 0.0) - 0.0018).abs() < 1e-15);
        assert!(turnover(&penalized, current) < turnover(&free, current) - 0.01);
    }

    fn turnover(weights: &Weights, current: [f64; 3]) -> f64 {
        weights
            .iter()
            .zip(current)
            .map(|(w, c)| (w - c).abs())
            .sum()
    }

    #[test]
    fn a_capped_target_return_meets_its_target_within_the_cap() {
        // Expected returns 0.0024, 0.0006 and 0.0012; the current weights return 0.00126.
        let allocator = allocator();
        let mu = [0.0024, 0.0006, 0.0012];
        let current = [0.2, 0.3, 0.5];
        for method in [
            MeanVariance::target_return(0.0018),
            MeanVariance::target_return(0.0018).allow_short(),
        ] {
            let free = method.clone().allocate(&allocator).unwrap();
            assert!(turnover(&free, current) > 0.7);
            let capped = method
                .clone()
                .current_weights(current)
                .max_turnover(0.7)
                .allocate(&allocator)
                .unwrap();
            let achieved: f64 = capped.iter().zip(mu).map(|(w, m)| w * m).sum();
            assert!((achieved - 0.0018).abs() < 1e-17, "{achieved}");
            assert!((turnover(&capped, current) - 0.7).abs() < 1e-14);
            // A cap that doesn't bind changes nothing.
            let loose = method
                .current_weights(current)
                .max_turnover(10.0)
                .allocate(&allocator)
                .unwrap();
            for (w, f) in loose.iter().zip(free.iter()) {
                assert!((w - f).abs() < 1e-12, "{w} vs {f}");
            }
        }
    }

    #[test]
    fn a_target_return_needs_its_least_turnover() {
        // Raising the return from 0.00126 to 0.0018 most cheaply sells all 0.3 of the second
        // asset, the lowest, for the first, the highest: 0.6 of turnover.
        let current = [0.2, 0.3, 0.5];
        let method = MeanVariance::target_return(0.0018).current_weights(current);
        match method.clone().max_turnover(0.5).allocate(&allocator()) {
            Err(CutupError::InfeasibleTurnover { minimum, cap }) => {
                assert!((minimum - 0.6).abs() < 1e-15 && cap == 0.5, "{minimum}");
            }
            other => panic!("{other:?}"),
        }
        assert!(method.max_turnover(0.6).allocate(&allocator()).is_ok());
        // A cap of 0 keeps the current weights at their own return.
        let weights = MeanVariance::target_return(0.00126)
            .current_weights(current)
            .max_turnover(0.0)
            .allocate(&allocator())
            .unwrap();
        for (w, c) in weights.iter().zip(current) {
            assert!((w - c).abs() < 1e-15);
        }
    }

    #[test]
    fn a_cap_holds_with_equal_expected_returns() {
        // Every portfolio returns 0.004, so a cap of 0 keeps the current weights, long-only or
        // long-short.
        let current = [0.2, 0.3, 0.5];
        for method in [
            MeanVariance::target_return(0.004),
            MeanVariance::target_return(0.004).allow_short(),
        ] {
            let weights = method
                .expected_returns([0.004; 3])
                .current_weights(current)
                .max_turnover(0.0)
                .allocate(&allocator())
                .unwrap();
            assert!(turnover(&weights, current) < 1e-15, "{weights:?}");
        }
    }

    #[test]
    fn a_cap_below_the_least_turnover_isnt_raised() {
        // Expected returns 1e-14 apart: the least turnover to the target is about 0.5, and a
        // cap 1e-6 short of it is infeasible however badly the target is conditioned.
        let mu = [0.001, 0.001 + 1e-14, 0.001 + 5e-15];
        for long_short in [false, true] {
            let method = |cap: f64| {
                let method = MeanVariance::target_return(0.001 + 8e-15)
                    .expected_returns(mu)
                    .current_weights([0.2, 0.3, 0.5])
                    .max_turnover(cap);
                if long_short {
                    method.allow_short()
                } else {
                    method
                }
            };
            let Err(CutupError::InfeasibleTurnover { minimum, .. }) =
                method(0.0).allocate(&allocator())
            else {
                panic!("a cap of 0 can't reach the target");
            };
            assert!(matches!(
                method(minimum - 1e-6).allocate(&allocator()),
                Err(CutupError::InfeasibleTurnover { .. })
            ));
        }
    }

    #[test]
    fn an_unreachable_capped_target_is_rejected_before_the_covariance() {
        // The third asset never moves, so its variance is zero and the covariance can't be
        // built, but the target is out of range first, with a cap as without one.
        let allocator = Returns::returns_matrix(dmatrix![
            0.01, -0.02, 0.0;
            -0.004, 0.015, 0.0;
            0.007, 0.003, 0.0
        ])
        .unwrap();
        let method = MeanVariance::target_return(0.1).expected_returns([0.001, 0.002, 0.003]);
        let uncapped = method.allocate(&allocator);
        assert!(matches!(
            uncapped,
            Err(CutupError::TargetReturnOutOfRange { .. })
        ));
        assert_eq!(
            method
                .current_weights([0.2, 0.3, 0.5])
                .max_turnover(0.1)
                .allocate(&allocator),
            uncapped
        );
    }

    #[test]
    fn a_capped_target_at_the_top_of_the_bounds_is_their_face() {
        // At most half in each asset, the highest return is half each in the first and third,
        // 0.0018, which is 0.6 of turnover away.
        let method = MeanVariance::target_return(0.0018)
            .bounds(WeightBounds::uniform(0.0, 0.5))
            .current_weights([0.2, 0.3, 0.5]);
        assert!(matches!(
            method.clone().max_turnover(0.5).allocate(&allocator()),
            Err(CutupError::InfeasibleTurnover { .. })
        ));
        let weights = method.max_turnover(0.6).allocate(&allocator()).unwrap();
        for (w, want) in weights.iter().zip([0.5, 0.0, 0.5]) {
            assert!((w - want).abs() < 1e-15, "{w}");
        }
    }

    #[test]
    fn a_cap_too_small_to_reach_the_bounds_is_infeasible() {
        // Holding 70% of the first asset, with a cap of 50% on it: selling 20% and buying it
        // elsewhere turns over 40% at least.
        let method = MinVariance::default()
            .bounds(WeightBounds::uniform(0.0, 0.5))
            .current_weights([0.7, 0.2, 0.1]);
        let allocator = allocator();
        assert_eq!(
            method.clone().max_turnover(0.3).allocate(&allocator),
            Err(CutupError::InfeasibleTurnover {
                minimum: 0.4,
                cap: 0.3
            })
        );
        let weights = method.max_turnover(0.4).allocate(&allocator).unwrap();
        assert!(weights[0] <= 0.5 + 1e-15);
    }

    /// A rebalance from `current` of each kind: long-only, long-short, and within bounds and a
    /// group, which the second of these current weights is at the limit of.
    fn rebalances(current: [f64; 3]) -> [(&'static str, MeanVariance); 3] {
        let method = MeanVariance::risk_aversion(10.0).current_weights(current);
        let bounded = WeightBounds::uniform(0.0, 0.75).group([0, 1], 0.0, 0.9);
        [
            ("long-only", method.clone()),
            ("long-short", method.clone().allow_short()),
            ("bounds and a group", method.bounds(bounded)),
        ]
    }

    /// `current` as [`Trading::check`] scales it, to sum to 1 as nearly as it can.
    fn scaled(current: [f64; 3]) -> [f64; 3] {
        let total: f64 = current.iter().sum();
        current.map(|c| c / total)
    }

    #[test]
    fn a_zero_cap_keeps_the_current_weights() {
        // As they are. 0.3 + 0.6 + 0.1 is 0.9999999999999999, and each over that sums to
        // 1.0000000000000002: on 0.3.12, meeting the budget from weights the solver hadn't
        // moved traded one of them by that, and so did scaling them to it, long-short.
        assert_eq!(
            scaled([0.3, 0.6, 0.1]).iter().sum::<f64>(),
            1.0 + f64::EPSILON
        );
        for current in [[0.2, 0.3, 0.5], [0.3, 0.6, 0.1], [0.6, 0.1, 0.3]] {
            for method in [MinVariance::default(), MinVariance::default().allow_short()] {
                let weights = method.current_weights(current).max_turnover(0.0);
                let weights = weights.allocate(&allocator()).unwrap();
                assert_eq!(weights.as_slice(), scaled(current));
            }
            for (name, method) in rebalances(current) {
                let method = method.max_turnover(0.0);
                for method in [method.clone(), method.transaction_costs(0.001)] {
                    let weights = method.allocate(&allocator()).unwrap();
                    assert_eq!(weights.as_slice(), scaled(current), "{name}");
                }
            }
        }
        // Nor from long-short weights that sum to 1 only to an ulp of the largest of them, here
        // 7e-15 from it: more than three weights up to 1 round by, which read as a trade that
        // a cap of 0 didn't allow.
        let leveraged = [-37.88974406760603, -25.967278987291273, 64.8570230548973];
        let missed = (scaled(leveraged).iter().sum::<f64>() - 1.0).abs();
        assert!(missed > active_set::sum_rounding(3, 1.0), "{missed:e}");
        let [_, (_, method), _] = rebalances(leveraged);
        for method in [
            Box::new(method.max_turnover(0.0)) as Box<dyn Allocation>,
            Box::new(
                MinVariance::default()
                    .allow_short()
                    .current_weights(leveraged)
                    .max_turnover(0.0),
            ),
        ] {
            let weights = allocator().allocate(&method).unwrap();
            assert_eq!(weights.as_slice(), scaled(leveraged));
        }
        // But not outside the bounds, which only a trade can meet, and a cap of 0 allows none.
        let capped = MinVariance::default()
            .bounds(WeightBounds::uniform(0.0, 0.4))
            .current_weights([0.2, 0.3, 0.5])
            .max_turnover(0.0);
        assert!(matches!(
            capped.allocate(&allocator()),
            Err(CutupError::InfeasibleTurnover { cap: 0.0, .. })
        ));
    }

    #[test]
    fn a_zero_cap_keeps_the_current_weights_at_a_target_they_meet() {
        let data = allocator();
        let current = [0.3, 0.6, 0.1];
        let mu = data.expected_returns(None).unwrap();
        let held: f64 = mu.iter().zip(current).map(|(m, c)| m * c).sum();
        for method in [
            MeanVariance::target_return(held),
            MeanVariance::target_return(held).allow_short(),
            // With costs the target is a floor, which they meet with room to spare too.
            MeanVariance::target_return(held).transaction_costs(0.001),
            MeanVariance::target_return(held - 1.0).transaction_costs(0.001),
        ] {
            let method = method.current_weights(current).max_turnover(0.0);
            assert_eq!(method.allocate(&data).unwrap().as_slice(), scaled(current));
        }
        // With room to trade, they're where the rebalance starts, not where it ends: the target
        // they already meet is reached with less variance.
        let free = MeanVariance::target_return(held).current_weights(current);
        let weights = free.max_turnover(0.5).allocate(&data).unwrap();
        assert!(turnover(&weights, current) > 0.1, "{weights:?}");
        // Above what they return, net of any costs, no trade reaches the target.
        let above = MeanVariance::target_return(held + 1e-6).current_weights(current);
        assert!(matches!(
            above.clone().max_turnover(0.0).allocate(&data),
            Err(CutupError::InfeasibleTurnover { cap: 0.0, .. })
        ));
        assert!(matches!(
            above
                .transaction_costs(0.001)
                .max_turnover(0.0)
                .allocate(&data),
            Err(CutupError::TargetReturnOutOfRange { .. })
        ));
    }

    #[test]
    fn weights_no_trade_is_worth_come_back_as_they_are() {
        // At 10 a unit traded, far above any return, or with a penalty as far above any
        // variance, nothing trades. The solver holds each weight where it is but the last,
        // which it finds from the budget, an ulp off, and meeting the budget moved another.
        for current in [[0.2, 0.3, 0.5], [0.3, 0.6, 0.1], [0.6, 0.1, 0.3]] {
            for (name, method) in rebalances(current) {
                let costly = method.clone().transaction_costs(10.0);
                let weights = costly.allocate(&allocator()).unwrap();
                assert_eq!(weights.as_slice(), scaled(current), "{name}");
                // Nor with a penalty near the largest there is. Mean-variance's curvature is
                // twice it, which was infinite, and reported as a covariance that isn't finite.
                for penalty in [1e15, 1e308, f64::MAX] {
                    let penalized = method.clone().turnover_penalty(penalty);
                    let weights = penalized.allocate(&allocator()).unwrap();
                    assert_eq!(weights.as_slice(), scaled(current), "{name} at {penalty:e}");
                }
                // What's worth trading still is, and still meets the budget.
                let cheap = method.transaction_costs(1e-5);
                let weights = cheap.allocate(&allocator()).unwrap();
                assert!(turnover(&weights, current) > 0.01, "{name}: {weights:?}");
                assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-14, "{name}");
            }
            let penalized = MinVariance::default()
                .current_weights(current)
                .turnover_penalty(1e15);
            let weights = penalized.allocate(&allocator()).unwrap();
            assert_eq!(weights.as_slice(), scaled(current));
        }
    }

    #[test]
    fn current_weights_within_rounding_of_one_are_rescaled() {
        // Summing to 1 − 1e-10, which a cap of 0 could never be met from as given.
        let current = [0.2, 0.3, 0.4999999999];
        for method in [MinVariance::default(), MinVariance::default().allow_short()] {
            let weights = method
                .current_weights(current)
                .max_turnover(0.0)
                .allocate(&allocator())
                .unwrap();
            assert_eq!(weights.as_slice(), scaled(current));
        }
    }

    #[test]
    fn settings_are_checked_before_the_data() {
        // The second asset never moves, so no covariance can be built. What's wrong with the
        // settings, the bounds or the cap is reported first, as without trading settings: on
        // 0.3.12 each of these was the zero variance, but for a target return.
        let constant = Returns::returns_matrix(dmatrix![
            0.01, 0.0, 0.02;
            -0.02, 0.0, 0.01;
            0.03, 0.0, -0.01
        ])
        .unwrap();
        let zero_variance = Err(CutupError::ZeroVariance {
            column: 1,
            asset: "1".into(),
        });
        let current = Some([0.2, 0.3, 0.5]);
        // Min variance, a risk aversion and a target return, each capped.
        let capped = |current: Option<[f64; 3]>, cap: f64, bounds: Option<&WeightBounds>| {
            let mut min_variance = MinVariance::default().max_turnover(cap);
            let mut risk_aversion = MeanVariance::risk_aversion(10.0).max_turnover(cap);
            let mut target_return = MeanVariance::target_return(0.01).max_turnover(cap);
            if let Some(current) = current {
                min_variance = min_variance.current_weights(current);
                risk_aversion = risk_aversion.current_weights(current);
                target_return = target_return.current_weights(current);
            }
            if let Some(bounds) = bounds {
                min_variance = min_variance.bounds(bounds.clone());
                risk_aversion = risk_aversion.bounds(bounds.clone());
                target_return = target_return.bounds(bounds.clone());
            }
            [
                min_variance.allocate(&constant),
                risk_aversion.allocate(&constant),
                target_return.allocate(&constant),
            ]
        };
        for result in capped(None, 0.1, None) {
            assert_eq!(result, Err(CutupError::MissingCurrentWeights));
        }
        for result in capped(current, -0.1, None) {
            let (field, value) = ("max_turnover", -0.1);
            assert_eq!(result, Err(CutupError::InvalidConfig { field, value }));
        }
        let narrow = WeightBounds::uniform(0.0, 0.1);
        for result in capped(current, 0.1, Some(&narrow)) {
            assert!(
                matches!(result, Err(CutupError::InfeasibleBounds { .. })),
                "{result:?}"
            );
        }
        // A cap below the turnover into the bounds too, where there's no target to reach.
        let tight = WeightBounds::uniform(0.0, 0.4);
        let [min_variance, risk_aversion, _] = capped(current, 0.01, Some(&tight));
        for result in [min_variance, risk_aversion] {
            assert!(
                matches!(
                    result,
                    Err(CutupError::InfeasibleTurnover { cap: 0.01, .. })
                ),
                "{result:?}"
            );
        }
        // And the data's own trouble once the settings are in order, whatever the cap, even
        // one of 0, which keeps the current weights without a covariance.
        for cap in [0.5, 0.0] {
            let [min_variance, risk_aversion, _] = capped(current, cap, None);
            assert_eq!(min_variance, zero_variance);
            assert_eq!(risk_aversion, zero_variance);
        }
    }

    #[test]
    fn the_net_targets_search_starts_at_the_datas_scale() {
        // The largest variance, 4, over the largest return, 1.5, plus the largest cost, 0.5.
        let q = dmatrix![1.0, 0.5; 0.5, 4.0];
        let (mu, costs) = (dvector![-1.5, 0.5], dvector![0.25, 0.5]);
        assert_eq!(first_multiplier(&q, &mu, &costs), 2.0);
        // And from 1 where that's no scale to start at: no returns or costs to divide by, or
        // no variance at all.
        let nothing = DVector::zeros(2);
        assert_eq!(first_multiplier(&q, &nothing, &nothing), 1.0);
        assert_eq!(first_multiplier(&DMatrix::zeros(2, 2), &mu, &costs), 1.0);
    }

    #[test]
    fn a_net_target_the_scaled_start_misses_is_found_from_one() {
        // The third asset's returns are a million times the others', so the largest variance
        // over the largest return is its own, 4e6. Narrowing down from there, a solve at a
        // multiplier of 7.79e3 breaks down, and the search doesn't converge: from 1, where it
        // used to start, it never tries that multiplier, and finds the target.
        let returns = dmatrix![
             0.010, -0.020,  0.005e6;
            -0.004,  0.015,  0.002e6;
             0.007,  0.003, -0.006e6;
             0.002, -0.001,  0.004e6;
            -0.003,  0.006,  0.001e6
        ];
        let data = Returns::returns_matrix(returns).unwrap();
        let method = MeanVariance::target_return(600.0003)
            .current_weights([0.5, 0.5, 0.0])
            .transaction_costs(0.0004);
        let weights = data.allocate(&method).unwrap();
        let mu = data.expected_returns(None).unwrap();
        let net = mu.dot(&DVector::from_column_slice(weights.as_slice()))
            - 0.0004 * turnover(&weights, [0.5, 0.5, 0.0]);
        assert!((net - 600.0003).abs() < 1e-9 * 600.0, "{net}");
        assert!((weights[0] - 0.5).abs() < 1e-12, "{weights:?}");
    }

    #[test]
    fn a_net_target_is_found_at_any_scale_of_the_returns() {
        // The target's multiplier is a variance over a return, so it scales with the returns.
        // The search for it started at 1 whatever their scale: with returns 1e-8 of these it
        // first tried one 1e8 times too large, where the long-short optimum is leveraged by as
        // much, and failed there without converging.
        let returns = dmatrix![
             0.010, -0.020,  0.005;
            -0.004,  0.015,  0.002;
             0.007,  0.003, -0.006;
             0.002, -0.001,  0.004;
            -0.003,  0.006,  0.001
        ];
        let current = [0.2, 0.3, 0.5];
        let methods = |scale: f64| {
            let method = MeanVariance::target_return(0.0015 * scale)
                .current_weights(current)
                .transaction_costs(0.0004 * scale);
            [
                method.clone(),
                method.clone().allow_short(),
                method.clone().allow_short().max_turnover(0.8),
                method.allow_short().turnover_penalty(1e-5 * scale * scale),
            ]
        };
        let at = |scale: f64| -> Vec<Weights> {
            let data = Returns::returns_matrix(&returns * scale).unwrap();
            let allocate = |method: &MeanVariance| data.allocate(method).unwrap();
            methods(scale).iter().map(allocate).collect()
        };
        let base = at(1.0);
        for exponent in [-100, -30, -12, -8, 4, 30, 100] {
            for (weights, want) in at(10f64.powi(exponent)).iter().zip(&base) {
                for (w, b) in weights.iter().zip(want.iter()) {
                    assert!(
                        (w - b).abs() < 1e-9,
                        "1e{exponent}: {weights:?} vs {want:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_cap_bounds_an_unbounded_long_short_objective() {
        // Two periods of three assets: Σ is singular, so long-short mean-variance gains
        // expected return without limit, until a turnover cap stops it.
        let allocator = Returns::returns_matrix(dmatrix![
            0.01, -0.02, 0.005;
            -0.004, 0.015, 0.002
        ])
        .unwrap();
        let method = MeanVariance::risk_aversion(10.0).allow_short();
        assert_eq!(method.allocate(&allocator), Err(CutupError::Unbounded));
        let current = [0.3, 0.3, 0.4];
        let weights = method
            .current_weights(current)
            .max_turnover(0.2)
            .allocate(&allocator)
            .unwrap();
        let turnover: f64 = weights
            .iter()
            .zip(current)
            .map(|(w, c)| (w - c).abs())
            .sum();
        assert!((turnover - 0.2).abs() < 1e-15, "{turnover}");
    }

    #[test]
    fn the_least_turnover_into_groups_comes_from_the_linear_program() {
        // From (0.6, 0.3, 0.1), the second and third at least 0.9 together leave the first at
        // most 0.1, selling 0.5, and the first two at most 0.5 put at least 0.5 in the third,
        // buying 0.4 and 0.1 of the second: 1.0 in all. Each weight is within its own bounds
        // already, so clipping them into those misses it. Each order has one group's limit
        // first.
        let current = DVector::from_vec(vec![0.6, 0.3, 0.1]);
        let labels = ["A", "B", "C"].map(String::from);
        let floor = |bounds: WeightBounds| bounds.group(["B", "C"], 0.9, 1.0);
        let cap = |bounds: WeightBounds| bounds.group(["A", "B"], 0.0, 0.5);
        for bounds in [
            cap(floor(WeightBounds::default())),
            floor(cap(WeightBounds::default())),
        ] {
            let bounds = bounds.resolve(&labels).unwrap();
            // The program's pivots count, and the check of a cap solves it again.
            let mut steps = Steps::default();
            let minimum = minimum_turnover(&current, &bounds, &mut steps).unwrap();
            assert!((minimum - 1.0).abs() < 1e-15, "{minimum}");
            let once = steps.simplex;
            assert!(once > 0, "{steps:?}");
            assert!(matches!(
                check_cap(&current, &bounds, 0.9, &mut steps),
                Err(CutupError::InfeasibleTurnover { cap: 0.9, .. })
            ));
            assert_eq!(steps.simplex, 2 * once);
            assert_eq!((steps.active_set, steps.newton), (0, 0));
        }
        // Without groups, the least turnover is clipped into the bounds, with no program.
        let plain = WeightBounds::uniform(0.0, 0.5).resolve(&labels).unwrap();
        let mut steps = Steps::default();
        let least = check_cap(&current, &plain, 0.5, &mut steps).unwrap();
        assert!((least - 0.2).abs() < 1e-15, "{least}");
        assert_eq!(steps, Steps::default());
    }

    #[test]
    fn a_capped_rebalance_meets_the_groups() {
        let allocator = allocator();
        let current = [0.6, 0.3, 0.1];
        let grouped = WeightBounds::default()
            .group([1, 2], 0.9, 1.0)
            .group([0, 1], 0.0, 0.5);
        let method = MinVariance::default()
            .current_weights(current)
            .bounds(grouped);
        assert!(matches!(
            allocator.allocate(&method.clone().max_turnover(0.9)),
            Err(CutupError::InfeasibleTurnover { cap: 0.9, .. })
        ));
        // A cap of exactly the least turnover leaves only the portfolios that reach the groups
        // with it, and a penalty pulls toward the current weights.
        for (method, cap) in [
            (method.clone().max_turnover(1.0), 1.0),
            (method.turnover_penalty(1.0), f64::INFINITY),
        ] {
            let w = allocator.allocate(&method).unwrap();
            assert!(
                w[1] + w[2] >= 0.9 - 1e-15 && w[0] + w[1] <= 0.5 + 1e-15,
                "{w:?}"
            );
            let turnover: f64 = w.iter().zip(current).map(|(w, c)| (w - c).abs()).sum();
            assert!(turnover <= cap + 1e-12, "{turnover}");
        }
    }

    #[test]
    fn minimum_turnover_counts_both_sides_of_a_trade() {
        let bounds =
            active_set::Bounds::new(DVector::from_element(3, 0.1), DVector::from_element(3, 0.5));
        // Moving into the bounds sells 0.2 of the first asset and buys 0.1 of the third, 0.3 in
        // all, and leaves the weights summing to 0.9, so 0.1 more is bought.
        let current = DVector::from_vec(vec![0.7, 0.3, 0.0]);
        assert!(
            (minimum_turnover(&current, &bounds, &mut Steps::default()).unwrap() - 0.4).abs()
                < 1e-15
        );
        let least = least_turnover(
            &current,
            &Equalities::budget(3),
            &bounds,
            &mut Steps::default(),
        )
        .unwrap();
        assert!((least - 0.4).abs() < 1e-15, "{least}");
    }

    #[test]
    fn a_net_target_counts_in_a_rebalances_residuals_as_the_floor_it_is() {
        // Variances of 1 and 4, as ½(a² + 4b²), with returns of 0 and 2, from a half each at
        // a cost of a half. At a multiplier of 2 on the net return the problem has 4 of
        // return in B's linear term and slopes of 1 on both kinks, and (0.4, 0.6) is its
        // optimum by a budget's multiplier of −0.6: 0.4 − 1 for A, sold, and 2.4 − 4 + 1 for
        // B, bought. It nets 1.2 less 0.1 of costs.
        let (mu, costs) = (dvector![0.0, 2.0], dvector![0.5, 0.5]);
        let current = dvector![0.5, 0.5];
        let q = DMatrix::from_diagonal(&dvector![1.0, 4.0]);
        let rebalanced = |target: f64, multiplier: f64| {
            let mut objective = Objective::quadratic(q.clone(), dvector![0.0, -4.0]);
            objective.kinks = Some(Kinks {
                at: current.clone(),
                slopes: dvector![1.0, 1.0],
            });
            let mut constraints = Constraints::bounds(DVector::zeros(2), dvector![1.0, 1.0]);
            constraints.equalities = Equalities::budget(2);
            let net = NetTarget {
                mu: mu.clone(),
                costs: costs.clone(),
                current: current.clone(),
                target,
                multiplier,
                own: Objective::quadratic(q.clone(), DVector::zeros(2)),
            };
            Rebalanced {
                weights: vec![0.4, 0.6],
                problem: Problem::new(objective, constraints),
                multipliers: Some(Multipliers {
                    equalities: dvector![-0.6],
                    rows: DVector::zeros(0),
                    turnover: None,
                }),
                constant: 0.25,
                end: None,
                net: Some(net),
            }
        };
        let labels = ["A", "B"].map(String::from);
        let certify = |target: f64, multiplier: f64| {
            let named = Named {
                labels: &labels,
                bounds: None,
            };
            let (value, certified) = rebalanced(target, multiplier).certify(named, 2.0);
            (value, certified.kkt, certified.binding)
        };
        // At its target, it binds after the budget, at twice its multiplier, and the value is
        // twice the objective without the target's terms, 0.8, and the constant.
        let (value, kkt, binding) = certify(1.1, 2.0);
        assert!(kkt.within_tolerance(), "{kkt:?}");
        assert!((value - 2.1).abs() < 1e-15, "{value}");
        assert_eq!(
            binding,
            [
                Binding::new(Constraint::Budget, -1.2),
                Binding::new(Constraint::TargetReturn, 4.0)
            ]
        );
        // The net return is measured against its terms, 1.2 and 0.1, and the 2.5 of return
        // and cost on the largest weight's rounding: 2.8. A tenth past the target is that
        // much slack for a multiplier above 0, and none for one of 0, and it doesn't bind.
        let (_, kkt, binding) = certify(1.0, 2.0);
        assert!((kkt.complementarity - 0.1 / 2.8).abs() < 1e-15, "{kkt:?}");
        assert_eq!(kkt.primal, 0.0);
        assert_eq!(binding, [Binding::new(Constraint::Budget, -1.2)]);
        let (_, kkt, binding) = certify(1.0, 0.0);
        assert_eq!((kkt.primal, kkt.complementarity), (0.0, 0.0));
        assert_eq!(binding.len(), 1);
        // And a tenth short of it is a constraint's violation.
        let (_, kkt, _) = certify(1.2, 2.0);
        assert!((kkt.primal - 0.1 / 2.8).abs() < 1e-15, "{kkt:?}");
    }

    #[test]
    fn the_net_returns_size_is_its_terms_and_every_weights_rounding() {
        // Returns of 1 and −2 on (0.75, 0.25), from a half each at costs of 0.5 and 0.25: the
        // terms are 0.75 + 0.5 of return and 0.125 + 0.0625 of cost, and the largest weight
        // has 2 of return and 0.5 of cost for each unit of its rounding.
        let (mu, costs) = (dvector![1.0, -2.0], dvector![0.5, 0.25]);
        let (current, w) = (dvector![0.5, 0.5], dvector![0.75, 0.25]);
        assert_eq!(net_size(&mu, &costs, &current, &w), 1.4375 + 2.5 * 0.75);
        // With nothing expected of either and nothing traded, the costs' part is all of it.
        let none = DVector::zeros(2);
        assert_eq!(net_size(&none, &costs, &current, &current), 0.25);
    }

    #[test]
    fn net_terms_are_the_returns_and_costs_in_magnitude() {
        // |1·1| + |−2·0| and 0.5·|1 − 0.5| + 0.25·|0 − 0.5|.
        let terms = net_terms(
            &DVector::from_vec(vec![1.0, -2.0]),
            &DVector::from_vec(vec![0.5, 0.25]),
            &DVector::from_vec(vec![0.5, 0.5]),
            &DVector::from_vec(vec![1.0, 0.0]),
        );
        assert_eq!(terms, 1.375);
    }

    #[test]
    fn a_cap_at_the_least_turnover_into_the_bounds_counts_up_to_rounding() {
        // From all in the first asset to at most half in each: sell 0.5, buy 0.5.
        let current = DVector::from_vec(vec![1.0, 0.0, 0.0]);
        let bounds = active_set::Bounds::new(DVector::zeros(3), DVector::from_element(3, 0.5));
        let rounding = active_set::sum_rounding(3, 1.0);
        assert_eq!(
            check_cap(&current, &bounds, 1.0 - rounding, &mut Steps::default()),
            Ok(1.0)
        );
        assert_eq!(
            check_cap(
                &current,
                &bounds,
                1.0 - 2.0 * rounding,
                &mut Steps::default()
            ),
            Err(CutupError::InfeasibleTurnover {
                minimum: 1.0,
                cap: 1.0 - 2.0 * rounding
            })
        );
    }

    #[test]
    fn a_cap_within_rounding_of_a_least_turnover_above_one_is_at_it() {
        // From all in the asset with the lowest return to the highest return there is, which
        // only all in the third asset has: sell 1 and buy 1. Rounding is a part in 1e12 of that
        // least turnover of 2, so a cap 2e-12 below it is at it: with the rounding, it's 2 again.
        let method = |cap: f64| {
            MeanVariance::target_return(0.003)
                .expected_returns([0.001, 0.002, 0.003])
                .current_weights([1.0, 0.0, 0.0])
                .max_turnover(cap)
        };
        let cap = 2.0 - 2e-12;
        assert_eq!(cap + 2e-12, 2.0);
        let weights = method(cap).allocate(&allocator()).unwrap();
        for (w, want) in weights.iter().zip([0.0, 0.0, 1.0]) {
            assert!((w - want).abs() < 1e-15, "{w}");
        }
        // Twice as far below it, it isn't.
        assert_eq!(
            method(2.0 - 4e-12).allocate(&allocator()),
            Err(CutupError::InfeasibleTurnover {
                minimum: 2.0,
                cap: 2.0 - 4e-12
            })
        );
    }

    #[test]
    fn a_net_target_up_to_rounding_past_the_highest_is_at_it() {
        // All in the first asset nets the most, 0.00176, with terms 0.0024 + 0.0004·1.6. The
        // sample means, as the method computes them, so the boundary is exactly its own.
        let current = DVector::from_vec(vec![0.2, 0.3, 0.5]);
        let mu = allocator().expected_returns(None).unwrap();
        let costs = DVector::from_element(3, 0.0004);
        let bounds = active_set::Bounds::new(DVector::zeros(3), DVector::from_element(3, 1.0));
        let (highest, rounding) = highest_net_return(
            &current,
            (&mu, &costs),
            &bounds,
            f64::INFINITY,
            &mut Steps::default(),
        )
        .unwrap();
        assert!((highest - 0.00176).abs() < 1e-15, "{highest}");
        // With the cost of trading what rounding leaves of the budget.
        let budget = 0.0004 * active_set::sum_rounding(3, 1.0);
        assert!(
            (rounding - (1e-12 * 0.00304 + budget)).abs() < 1e-24,
            "{rounding}"
        );
        let method = |target| {
            MeanVariance::target_return(target)
                .current_weights([0.2, 0.3, 0.5])
                .transaction_costs(0.0004)
        };
        assert!(method(highest + rounding).allocate(&allocator()).is_ok());
        assert!(matches!(
            method(highest + 2.0 * rounding).allocate(&allocator()),
            Err(CutupError::TargetReturnOutOfRange { .. })
        ));
    }

    #[test]
    fn a_target_the_current_weights_meet_is_reachable_with_returns_of_zero() {
        // Every mean is exactly 0, so not trading nets exactly 0, and so does any target of 0.
        // But the program meets the budget only by trading what rounding leaves of it, which
        // costs about 5.5e-20 here, and with no return to the net there's nothing else for the
        // rounding allowed to scale with: the current weights read as out of reach.
        let data = Returns::new(&[
            [0.01, 0.02, 0.04],
            [-0.01, 0.02, -0.04],
            [0.01, -0.02, -0.04],
            [-0.01, -0.02, 0.04],
        ])
        .unwrap();
        let third = 1.0 / 3.0;
        let method = MeanVariance::target_return(0.0)
            .current_weights([third; 3])
            .transaction_costs(0.0005);
        let weights = data.allocate(&method).unwrap();
        for w in weights.iter() {
            assert!((w - third).abs() < 1e-15, "{weights:?}");
        }
        // With no turnover at all, the current weights themselves.
        let kept = data.allocate(&method.max_turnover(0.0)).unwrap();
        assert_eq!(kept.as_slice(), &[third; 3]);
    }

    #[test]
    fn fully_invested_weights_keep_zeros_long_short_and_caps_long_only() {
        // Long-short, every weight has infinite room, and meeting the budget within the bounds
        // would give all of the rounding to the first, the one the solver left at 0: scaled to
        // 1, it stays 0.
        let short = dvector![0.0, 0.625, 0.375 - 3e-16];
        let unbounded = active_set::Bounds::new(
            DVector::from_element(3, -f64::INFINITY),
            DVector::from_element(3, f64::INFINITY),
        );
        let current = dvector![0.25, 0.25, 0.5];
        let weights = fully_invested(short, &unbounded, &current);
        assert_eq!(weights[0], 0.0);
        assert!((weights.iter().sum::<f64>() - 1.0).abs() <= 2.0 * f64::EPSILON);
        // With finite bounds, within them: a weight at its cap stays there, where scaling to 1
        // would move it past.
        let capped = active_set::Bounds::new(DVector::zeros(3), dvector![0.5, 1.0, 1.0]);
        let weights = fully_invested(dvector![0.5, 0.3, 0.2 - 3e-15], &capped, &current);
        assert_eq!(weights[0], 0.5);
    }

    #[test]
    fn weights_within_rounding_of_the_current_ones_are_those() {
        // Of three weights, within 12 ulps of 1 each: the rounding of their sum.
        let rounding = active_set::sum_rounding(3, 1.0);
        let capped = active_set::Bounds::new(DVector::zeros(3), dvector![0.5, 1.0, 1.0]);
        let unbounded = active_set::Bounds::new(
            DVector::from_element(3, -f64::INFINITY),
            DVector::from_element(3, f64::INFINITY),
        );
        let current = dvector![0.5, 0.3, 0.2];
        for bounds in [&capped, &unbounded] {
            let near = dvector![0.5, 0.3 + rounding, 0.2 - rounding];
            assert_eq!(fully_invested(near, bounds, &current), [0.5, 0.3, 0.2]);
            // Past it, one is traded, and the weights are the solver's, summing to 1.
            let traded = dvector![0.5, 0.3 + 2.0 * rounding, 0.2 - 2.0 * rounding];
            let weights = fully_invested(traded, bounds, &current);
            assert!(weights[1] > 0.3 && weights[2] < 0.2, "{weights:?}");
        }
        // Current weights outside the bounds aren't the answer, however near.
        let outside = dvector![0.5 + rounding, 0.3, 0.2 - rounding];
        let weights = fully_invested(dvector![0.5, 0.3, 0.2 - rounding], &capped, &outside);
        assert_eq!(weights[0], 0.5);
        assert!((weights.iter().sum::<f64>() - 1.0).abs() <= 2.0 * f64::EPSILON);
        // A NaN is within nothing, and stays for `allocate` to reject.
        let weights = fully_invested(dvector![0.5, f64::NAN, 0.2], &unbounded, &current);
        assert!(weights.iter().any(|w| w.is_nan()), "{weights:?}");
        // A current weight of -0.0 comes back unsigned.
        let signed = dvector![-0.0, 0.5, 0.5];
        let weights = fully_invested(signed.clone(), &capped, &signed);
        assert!(weights.iter().all(|w| w.is_sign_positive()), "{weights:?}");
    }

    /// `½(q₀a² + q₁b²) + cᵀx` with costs at `x` itself, over portfolios summing to 1 within
    /// `bounds`, under a turnover cap of 0.
    fn held(
        (q, c): ([f64; 2], [f64; 2]),
        costs: [f64; 2],
        (lower, upper): ([f64; 2], [f64; 2]),
        x: [f64; 2],
    ) -> (Problem, DVector<f64>) {
        let x = DVector::from_column_slice(&x);
        let q = DMatrix::from_diagonal(&DVector::from_column_slice(&q));
        let mut objective = Objective::quadratic(q, DVector::from_column_slice(&c));
        objective.kinks = Some(Kinks {
            at: x.clone(),
            slopes: DVector::from_column_slice(&costs),
        });
        let mut constraints = Constraints::bounds(
            DVector::from_column_slice(&lower),
            DVector::from_column_slice(&upper),
        );
        constraints.equalities = Equalities::budget(2);
        constraints.turnover = Some(0.0);
        (Problem::new(objective, constraints), x)
    }

    /// The multipliers [`staying_on_the_budget`] gives the budget and the cap at `x`, once
    /// they're checked to meet the problem's conditions there.
    fn stays((problem, x): &(Problem, DVector<f64>)) -> (f64, f64) {
        let multipliers = staying_on_the_budget(problem, x);
        let kkt = kkt::standing(problem, x, &multipliers).kkt;
        assert!(kkt.within_tolerance(), "{kkt:?}");
        assert_eq!(multipliers.rows.len(), 0);
        (multipliers.equalities[0], multipliers.turnover.unwrap())
    }

    #[test]
    fn by_the_budget_alone_a_cap_of_zero_has_the_least_multiplier_that_holds_every_weight() {
        // Slopes of 0.5 and 1.5 at a half each, inside the bounds: the budget's multiplier is
        // halfway, and the cap's is the 0.5 that either slope is from it.
        let (plain, unit) = (([1.0, 3.0], [0.0; 2]), ([0.0; 2], [1.0; 2]));
        let x = [0.5, 0.5];
        assert_eq!(stays(&held(plain, [0.0; 2], unit, x)), (1.0, 0.5));
        // Costs hold a weight too: with 0.2 and 0.4, the budget's is between 1.5 − 0.4 and
        // 0.5 + 0.2, and the cap needs only the 0.2 either is from that.
        let (budget, cap) = stays(&held(plain, [0.2, 0.4], unit, x));
        assert!((budget - 0.9).abs() < 1e-15 && (cap - 0.2).abs() < 1e-15);
        // And costs of 0.6 each hold both alone: the cap's multiplier is 0.
        assert_eq!(stays(&held(plain, [0.6; 2], unit, x)), (1.0, 0.0));
    }

    #[test]
    fn by_the_budget_alone_a_cap_of_zero_leaves_a_bound_what_is_past_it() {
        // All in A, at its cap, where the slopes are 1 and 0: weight would move to B, which
        // only the cap stops, at half of that 1.
        let (plain, unit) = (([1.0, 3.0], [0.0; 2]), ([0.0; 2], [1.0; 2]));
        assert_eq!(stays(&held(plain, [0.0; 2], unit, [1.0, 0.0])), (0.5, 0.5));
        // With slopes of −1 and 0 it would move to A, which A's cap and B's floor stop: the
        // turnover's cap has nothing to hold, and the budget's is halfway between them.
        let pulled = ([1.0, 3.0], [-2.0, 0.0]);
        assert_eq!(
            stays(&held(pulled, [0.0; 2], unit, [1.0, 0.0])),
            (-0.5, 0.0)
        );
        // With every weight at its cap, the budget's multiplier is the largest slope, which
        // leaves each cap what it's below that by, and at its floor the smallest. With equal
        // bounds, which take either sign, it's 0.
        let x = [0.5, 0.5];
        let capped = held(plain, [0.0; 2], ([0.0; 2], x), x);
        assert_eq!(stays(&capped), (1.5, 0.0));
        let floored = held(plain, [0.0; 2], (x, [1.0; 2]), x);
        assert_eq!(stays(&floored), (0.5, 0.0));
        let fixed = held(plain, [0.0; 2], (x, x), x);
        assert_eq!(stays(&fixed), (0.0, 0.0));
    }

    #[test]
    fn by_the_budget_alone_a_cap_of_zero_gives_another_equality_nothing() {
        // The same half each, at a target return they meet: the budget has what it had, and
        // the target none of it.
        let (mut problem, x) = held(
            ([1.0, 3.0], [0.0; 2]),
            [0.0; 2],
            ([0.0; 2], [1.0; 2]),
            [0.5, 0.5],
        );
        problem.constraints.equalities = Equalities::target_return(&dvector![1.0, 2.0], 1.5);
        let multipliers = staying_on_the_budget(&problem, &x);
        assert_eq!(multipliers.equalities, dvector![1.0, 0.0]);
        assert_eq!(multipliers.turnover, Some(0.5));
        let kkt = kkt::standing(&problem, &x, &multipliers).kkt;
        assert!(kkt.within_tolerance(), "{kkt:?}");
        // The target can take all of it, with nothing left for the cap: the two slopes are
        // the budget's −0.5 and the target's 1 times each return.
        let least = staying(&problem, &x);
        assert!(
            (&least.equalities - dvector![-0.5, 1.0]).amax() < 1e-12,
            "{least:?}"
        );
        assert!(least.turnover.unwrap().abs() < 1e-12, "{least:?}");
        let kkt = kkt::standing(&problem, &x, &least).kkt;
        assert!(kkt.within_tolerance(), "{kkt:?}");
    }

    /// The multipliers [`staying`] gives at `x`, once they're checked to meet the problem's
    /// conditions there.
    fn least(problem: &Problem, x: &DVector<f64>) -> Multipliers {
        let multipliers = staying(problem, x);
        let kkt = kkt::standing(problem, x, &multipliers).kkt;
        assert!(kkt.within_tolerance(), "{kkt:?}");
        multipliers
    }

    #[test]
    fn a_cap_of_zero_is_priced_by_the_least_multiplier_of_all() {
        // Where the budget alone pushes on the weights and one multiplier does, the program
        // finds the closed form's: without costs, and with costs that hold part of it.
        let (plain, unit) = (([1.0, 3.0], [0.0; 2]), ([0.0; 2], [1.0; 2]));
        for (costs, expected) in [([0.0; 2], (1.0, 0.5)), ([0.2, 0.4], (0.9, 0.2))] {
            let (problem, x) = held(plain, costs, unit, [0.5, 0.5]);
            let multipliers = least(&problem, &x);
            let (budget, cap) = (multipliers.equalities[0], multipliers.turnover.unwrap());
            assert!((budget - expected.0).abs() < 1e-12, "{multipliers:?}");
            assert!((cap - expected.1).abs() < 1e-12, "{multipliers:?}");
        }
        // And where a bound holds what the cap would, the cap has nothing to hold.
        let pulled = held(([1.0, 3.0], [-2.0, 0.0]), [0.0; 2], unit, [1.0, 0.0]);
        assert_eq!(least(&pulled.0, &pulled.1).turnover, Some(0.0));

        // Variances of 1, 1 and 4 at (0.2, 0.6, 0.2), where the slopes are 0.2, 0.6 and 0.8.
        let x = dvector![0.2, 0.6, 0.2];
        let posed = |equalities: Equalities, rows: Option<crate::problem::Rows>| {
            let q = DMatrix::from_diagonal(&dvector![1.0, 1.0, 4.0]);
            let mut objective = Objective::quadratic(q, DVector::zeros(3));
            objective.kinks = Some(Kinks::free(x.clone()));
            let mut constraints =
                Constraints::bounds(DVector::zeros(3), DVector::from_element(3, 1.0));
            constraints.equalities = equalities;
            if let Some(rows) = rows {
                constraints.rows = rows;
            }
            constraints.turnover = Some(0.0);
            Problem::new(objective, constraints)
        };
        // By the budget alone, its multiplier is halfway between the largest and the smallest,
        // 0.3 from either.
        let budget = posed(Equalities::budget(3), None);
        assert!((least(&budget, &x).turnover.unwrap() - 0.3).abs() < 1e-12);
        // A target return they meet, at returns of 0, 1 and 2, takes what it can: 0.25 for
        // the budget and 0.3 for the target leave each slope 0.05 from them, which is what a
        // first unit of turnover would gain there, moving weight from B to A and C alike.
        let targeted = posed(
            Equalities::target_return(&dvector![0.0, 1.0, 2.0], 1.0),
            None,
        );
        let multipliers = least(&targeted, &x);
        assert!((&multipliers.equalities - dvector![0.25, 0.3]).amax() < 1e-12);
        assert!((multipliers.turnover.unwrap() - 0.05).abs() < 1e-12);
        let closed = staying_on_the_budget(&targeted, &x).turnover.unwrap();
        assert!((closed - 0.3).abs() < 1e-12);
        // And so does a group at its limit: with A and B capped at 0.8 together, the second
        // of two groups, weight can't move in from C, so the cap only keeps it from B to A,
        // whose slopes are 0.2 either side of halfway. The group's multiplier pushes down,
        // and the first group's, which doesn't hold, is none.
        let rows = crate::problem::Rows {
            a: dmatrix![0.0, 1.0; 0.0, 1.0; 1.0, 0.0],
            lower: dvector![f64::NEG_INFINITY, f64::NEG_INFINITY],
            upper: dvector![0.9, 0.8],
            origins: vec![Origin::Group(0), Origin::Group(1)],
        };
        let grouped = posed(Equalities::budget(3), Some(rows));
        let multipliers = least(&grouped, &x);
        assert!((multipliers.turnover.unwrap() - 0.2).abs() < 1e-12);
        assert_eq!(multipliers.rows[0], 0.0);
        assert!(multipliers.rows[1] < 0.0, "{multipliers:?}");
        let closed = staying_on_the_budget(&grouped, &x).turnover.unwrap();
        assert!((closed - 0.3).abs() < 1e-12);
    }
}
