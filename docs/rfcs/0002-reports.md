# RFC 0002: Reports and shadow prices

Status: Accepted · For: 1.1.0 · Builds on: [0001](0001-constraint-names.md)

## Summary

A run can return a `Report` instead of bare weights: the weights with the solve's status, its
objective, its iterations by solver, its KKT residuals, the binding constraints with their
shadow prices, and warnings. For the QP and LP methods, the report is a certificate that the
weights are optimal, or says by how much they miss one.

Runs start from a new builder, `Returns::run`, which [0003](0003-limits.md) extends with
limits. `Returns::allocate` stays as it is.

## Motivation

- **Optimal, or just weights?** cutup solves its programs exactly, but a caller can't see
  that today. A model-risk review asks for evidence: whether the solve converged, how far the
  optimality conditions are from holding, and what binds.
- **What does a constraint cost?** A shadow price says how much the objective would improve
  per unit a limit is relaxed: what a 40% cap, or a group's floor, costs in variance. Desks
  read them to decide which limits are worth arguing about.
- **Quiet problems.** Fewer periods than assets, or an optimum that isn't unique, give weights
  with no error today. A report can say so.

## The proposal

```rust
use cutup::{MinVariance, Returns, WeightBounds};

let data = Returns::new(&returns)?.labeled(["search", "social", "video", "email"])?;
let bounds = WeightBounds::uniform(0.0, 0.4)
    .named_group("paid", ["search", "social", "video"], 0.0, 0.7);
let method = MinVariance::default().bounds(bounds);

let report = data.run(&method).report()?;
assert!(report.status().is_optimal());
for binding in report.binding() {
    // "paid's cap: 2.1e-5", the variance saved per unit of weight the cap is raised.
    println!("{}: {:.1e}", binding.constraint(), binding.shadow_price());
}
// The same weights as data.allocate(&method)?.
let weights = report.weights();
```

### The run builder

`Returns::run<'a, A: Allocation + ?Sized>(&'a self, method: &'a A) -> Run<'a, A>` starts a
run of whatever `allocate` takes, and ends with one of:

- `.weights() -> Result<Weights, CutupError>`, the same as `allocate`;
- `.report() -> Result<Report, CutupError>`.

0003 adds `.limits(&Limits)` between them. A builder keeps one entry point as options arrive,
where separate methods would need one per combination: `allocate_with_report`,
`allocate_with`, and then both at once.

### The trait

`Allocation` gains a provided method that built-in methods override:

```rust
fn solve(&self, data: &Returns, context: &mut Context<'_>) -> Result<Solution, CutupError> {
    Ok(Solution::uncertified(self.allocate(data)?))
}
```

A method of your own needn't change. Its report has the status `Uncertified`, and nothing
else beyond the weights. `Context` and `Solution` are opaque: the run's options go in through
`Context`, and only the crate's solvers fill a `Solution`'s certificate. Opening either to
other crates is for the extension points in 1.33.0.

The implementations for `&A` and `Box<A>` pass `solve` through, so a built-in method behind a
reference or in a box reports as itself.

## Reference

### `Report`

Opaque, with getters, and serde and ts-rs behind their features:

| Getter | Type | What it is |
| --- | --- | --- |
| `weights()` | `&Weights` | The weights, as `allocate` returns them |
| `status()` | `Status` | How the weights were found |
| `objective()` | `Option<Objective>` | The objective's value at the weights, for the methods that optimize one |
| `iterations()` | `Option<Iterations>` | The solvers' steps, in all and by solver, summed over every program the method solved |
| `kkt()` | `Option<Kkt>` | The optimality conditions' residuals |
| `binding()` | `&[Binding]` | The binding constraints, each with its shadow price. Until 1.1.1, empty for `MaxSharpe` and `MaxDiversification`, whatever binds; from 1.1.1 they list the budget, at the risk-free rate over the volatility for `MaxSharpe` and at zero for `MaxDiversification`, and each asset at its floor, priced in the ratio |
| `shadow_price(&Constraint)` | `Option<f64>` | One constraint's, or `None` if it doesn't bind. Always `None` for those two methods before 1.1.1 |
| `warnings()` | `&[Warning]` | What the caller should know about the data or the solution |

Timings aren't in 1.1.0: they need a clock, which 0003 brings, and `timings()` comes with it.

### `Status`

A `#[non_exhaustive]` enum:

- `Optimal`: a QP or LP solved exactly, with its KKT residuals within the tolerance policy.
- `Inexact`: a QP or LP whose solver finished with residuals past the tolerance policy, as an
  ill-conditioned covariance can leave them. Its weights are still the ones `allocate`
  returns. The rest is reported as found, and is good only to the residuals `kkt()` shows:
  the objective, the iterations, and the binding constraints with the multipliers the solve
  ended with.
- `Converged`: an iterative method stopped at its tolerance: risk parity.
- `Rule`: weights by a rule, with nothing to optimize: equal weight, inverse volatility and
  variance, HRP and HERC.
- `Uncertified`: a method of your own, which the crate can't check.

`is_optimal()` is true for `Optimal` alone.

### `Iterations`

Where the work went, without a clock: `total()`, and by solver `active_set()` steps,
`simplex()` pivots and `newton()` steps, each a `u64`. `iterations()` is `Some` for every
method that solves a program, with every count 0 where it's solved directly, as a long-short
portfolio's is, and `None` for a rule and for a method of your own. The counts are the same
for the same input on the same target, so a test can pin them.

### `Objective`

A `#[non_exhaustive]` enum of what was optimized, each with its value: `Variance`,
`Utility` (return less risk aversion times variance, less costs), `ExpectedReturn` (at a
target volatility), `SharpeRatio`, `DiversificationRatio`, `Cvar`, `Mad`, `Cdar`. `value()`
gives the number. A turnover penalty counts in the objective it's set on, as the method
optimizes it.

### `Kkt`

The residuals of the optimality conditions at the weights, from 1.0.3's KKT checker, each
relative to its problem's scale under the tolerance policy:

- `primal`: the largest violation of a constraint;
- `stationarity`: the largest component of the Lagrangian's gradient;
- `dual`: the largest multiplier with the wrong sign;
- `complementarity`: the largest product of a multiplier and its constraint's slack.

`within_tolerance()` is true when all four are below the policy's limit.

### `Binding`

- `constraint() -> &Constraint`, from 0001.
- `shadow_price() -> f64`, in the objective's units per unit of the constraint's quantity:
  weight for bounds, groups, the budget and turnover, return for a target return, volatility
  for a target volatility.
  - **For an inequality,** the improvement in the objective per unit the limit is relaxed:
    zero or more.
  - **For an equality,** the budget or a target, the change in the objective per unit the
    target rises, with its sign.

### `Warning`

A `#[non_exhaustive]` enum, to start with:

- `TooFewPeriods { periods, assets }`: no more periods than assets, so the sample covariance
  is singular, and the methods that invert it lean on shrinkage or the solver's handling of a
  singular matrix. It's reported for a covariance estimated from the returns, and not for a
  matrix the caller gave. A Black-Litterman posterior covariance is held as a given matrix,
  so it isn't reported for one either: telling it apart would take a field on
  `CovarianceConfig` for where a matrix came from, in its equality and its JSON.
- `NotUnique`: other portfolios reach the same objective, so these weights are one of several.
  It's reported where the solver can tell. In 1.1.0 that's a QP with a direction of zero
  curvature among the weights it leaves free, one that keeps every equality, every group at
  a limit and a turnover cap that has a price. An LP's other optima are another condition
  than a vertex with several sets of shadow prices. 1.1.2 reports them for `MinCvar`,
  `MinMad` and `MinCdar`, as the open questions' decision on it says.

### What each method reports

| Method | Status | Objective | Certificate |
| --- | --- | --- | --- |
| `MinVariance`, `MeanVariance` (every objective, rebalancing included) | `Optimal` | `Variance`, `Utility` or `ExpectedReturn` | KKT and shadow prices |
| `MaxSharpe`, `MaxDiversification` | `Optimal` | the ratio | KKT of the transformed QP, and from 1.1.1 the shadow prices: until then `binding()` is empty |
| `MinCvar`, `MinMad`, `MinCdar` | `Optimal` | `Cvar`, `Mad`, `Cdar` | The LP's duals, CDaR's from its last master program |
| `RiskParity` | `Converged` | none | The Newton decrement, in `kkt` as `stationarity` |
| `EqualWeight`, `InverseVolatility`, `InverseVariance`, `Hrp`, `Herc` | `Rule` | none | none |
| Your own | `Uncertified` | none | none |

A QP or LP method whose residuals are past the tolerance policy reports `Inexact` where the
table says `Optimal`.

### JSON and TypeScript

A report serializes as an object of its getters, the weights in their usual format, with
`snake_case` keys and every number finite. The TypeScript types come from ts-rs, as for the
methods.

## Alternatives

- **`allocate_with_report(&method)`,** as the roadmap sketched. Simple for 1.1.0, but 0003's
  limits then need `allocate_with`, and a report with limits a third method.
- **A report as the only result,** returned by `allocate`. That breaks every caller, so it's a
  2.0 question, which the roadmap lists.
- **A second trait, `Certified`,** for methods with certificates. Two traits to implement,
  and `run` would need specialization or a second entry point to accept both.
- **Shadow prices as a map from strings.** 0001 explains why constraints get a type instead.

## Open questions

None left. Settled in review:

- **`MaxSharpe` and `MaxDiversification` report KKT only in 1.1.0.** They solve in transformed
  variables, `y = κw`, and their multipliers price the transformed problem's constraints.
  Mapping those to the ratio's sensitivity needs the scale `κ` at the optimum, and its own
  checks, so their shadow prices come in 1.1.1, as a task of its own, and `binding()` is
  empty until then.
- **At a degenerate vertex, the shadow prices are the multipliers the solver ends with.** They
  are one valid set of several, the same on every run, and cost nothing more to report. 1.1.2
  documents the rule, on `Binding::shadow_price` and the site's page on shadow prices, and
  tests it in `tests/degenerate.rs`: each price lies between its limit's two slopes, and the
  golden corpus records which set is reported.
- **Frontiers and rolling windows** get a report per point and per window in a later RFC.
- **Without a clock, a report says where the work went by iterations:** `iterations()` gives
  them in all and by solver, and `timings()` waits for 0003's clock.

Settled with them, since the code can't leave them open:

- **A solve whose residuals are past the tolerance policy** has a status of its own,
  `Inexact`, with its residuals and the same weights as `allocate`. A report never fails
  where `allocate` succeeds, and `Uncertified` stays a method of your own.
- **`Objective::ExpectedReturn`** is what a target volatility maximizes, which the draft's
  list left out.
- **A linear program's certificate is in the weights alone.** `MinCvar`, `MinMad` and
  `MinCdar` minimize the most a weighting of some scenarios makes of the portfolio. The
  weighting the program ends with gives that worst case a slope at the weights, and the
  residuals are those of the least of that slope over the portfolios, by the program's
  multipliers of the budget, a target and the groups, with the conditions of the weighting:
  that it's one, and that it makes all of the worst case at the weights. The scenarios' rows,
  one a period, aren't in the problem a report checks, which stays the size of the weights.
- **A target at an end of its range, for those three, has the price the program ends with**
  in 1.1.0. 1.1.2's rule for degenerate vertices keeps it: that price is one the target can
  have, and pricing it from inside the range, as the variance methods do, would change what
  a report says in a patch.
- **A shortfall's threshold stays where it is when the budget is priced.**
  `MinMad::downside`'s program writes the threshold as that much of each asset, which is
  the same on portfolios that sum to 1. Its multiplier of the budget is then the price at a
  threshold that grows with what's invested. A report takes that out: the budget's price is
  the change in the mean shortfall below the same threshold.
- **`MinCdar`'s certificate is its last round's.** The cuts that round's program has are
  the scenarios, and the multipliers of their rows the weighting: none below 0, and 1 in
  all. The weights reported are the best the rounds found, which the stabilized rounds don't
  always end at, so what the weighed cuts make short of the weights' CDaR is slack, within
  the tolerance the rounds stop at. How many rounds it took isn't in the report: the
  iterations are the pivots, which every round's count in.
- **A slope is measured against no less than it can be told to:** the rounding of its
  largest scenario, over the tolerance. A weight the program leaves at `1e-18` where 0 is
  meant puts that much of a scenario in the slope, and where the worst case is exactly 0
  that's all the slope is. Measured against the whole of the largest scenario, one period
  far larger than the rest would pass residuals the rest's terms don't.
- **`RiskParity`'s residual is a relative step.** Newton's method stops by its squared
  decrement over the smallest budget, which bounds the square of how far a step would still
  move each weight, relative to it. A report has its root, in `kkt().stationarity()`, so
  that it reads as the other methods' residuals do and the one tolerance fits it. The other
  three residuals are 0. A solve that converges is `Converged` whatever that residual:
  `within_tolerance()` says whether it's within the policy, and `Inexact` stays a
  program's.
- **`Warning::TooFewPeriods`** replaces the draft's `FewerPeriodsThanAssets`: as many periods
  as assets leave the sample covariance singular too.
- **`Warning::NotUnique`** is reported only where the solver can tell, which in 1.1.0 is a QP's
  direction of zero curvature. An LP's other optima are 1.1.2's, below. A report makes the check
  itself, on the problem it certifies and by the solver's own measure of zero curvature, with
  the weights no bound holds as the free ones. The solver's last solve can't say: under a
  turnover cap it's flat along a trade the cap itself pins, which is no other optimum. A
  weight at a bound that could leave it at no cost isn't looked at for a QP.
- **An LP's other optima are found by a small program of their own** (1.1.2). The CVaR, the
  MAD and the CDaR are each made of linear pieces, so around the weights each is the
  largest of a few linear functions: the losses level with the tail's edge, the deviations
  that come to nothing, the peaks a drawdown falls from. A step from the weights reaches
  another optimum exactly where it keeps them a portfolio and adds nothing to the measure,
  and both are linear conditions on the step. So the report solves for such a step, the
  least and the most it makes of a fixed direction, and warns where either isn't 0. A weight
  a bound holds may move off it, so one that leaves its limit at no cost is told too, which
  the QP check doesn't do. A simplex vertex is a corner of the optima, where no step goes
  both ways, so a check that asks for a two-way direction, as the QP's does, finds almost
  none of them. Two losses, deviations or sums within `1e-9` of each other count as equal,
  which keeps a kink that rounding would hide. The program's pivots aren't in
  `iterations()`. It isn't solved past 128 rows more than there are assets, which takes most
  of the measure being level at the weights, as with an asset that never moves: such a
  report doesn't warn. Each warning the tests see is checked by running the method again
  with a weight held off where it was, and comparing the objectives.
- **`run` takes whatever `allocate` takes,** an unsized method included, so `Run` carries the
  method's type.
- **A constraint binds where it holds within the tolerance policy,** whether or not the solver
  ended with it active, so one that holds without pushing binds at a price of zero.
- **An inequality's shadow price is never negative,** where the draft said zero or more, up to
  rounding. Rounding leaves a multiplier of either sign on a constraint that holds without
  pushing, and one of the wrong sign prices its limit at zero. Its size still shows in
  `kkt().dual()`.
- **A cap the bounds didn't give an asset isn't listed.** Resolved bounds cap each asset at
  what the other assets' floors leave of the budget, which is no limit of its own to relax.
  What the solver left on such a cap goes to the budget and, through it, the other floors:
  the same optimum, by multipliers of constraints the caller did set.
- **A target return at an end of its range is priced from inside the range.** Past the end
  there's no portfolio, so the least variance has a slope against the target on one side
  only, and that slope is the target's shadow price: zero or more at the highest return, and
  zero or less at the lowest. The solver works on the end's face, with only the budget, and
  the report restates what it ends with as multipliers of the target's own problem: the least
  on the target that gives each bound the face held the sign of its own limit.
- **A turnover cap of 0 is certified without a solve.** It leaves the current weights, where
  `allocate` solves nothing, so a report finds the multipliers itself, by a linear program of
  its own: the least on the cap that holds every weight where it is, over what the budget, a
  target and the groups that hold can each take, with a bound taking what's past it on its own
  side. That's what a first unit of turnover would gain.
- **A target volatility is certified as the utility's optimum it also is.** The most return
  at a volatility is the frontier's portfolio at that return, whose conditions, divided by the
  return's multiplier, are the utility's at a risk aversion of one over it. So each price is
  in return: the budget's, each limit's, and the volatility's own, which binds where the
  variance is at the target's within the rounding of its terms. Short of the target, the
  weights are the most return the bounds allow, certified as that linear program's optimum,
  and the volatility isn't listed. At the least volatility there is, one portfolio is left,
  a unit more of volatility would add return without limit, and nothing is priced: the
  weights are certified as the least variance's.
- **A target on the return net of costs binds as the floor it is.** The problem form has no
  row for it, so the solver has it in the objective, as its multiplier times the net return.
  A report counts what the net return is short of the target by as a violation, lists the
  target where the net return is at it, and prices it by that multiplier.

## Plan

- **1.0.3:** the KKT checker and tolerance policy, which the residuals come from.
- **1.1.0:** "Reports (M)", "Names for constraints (S)" from 0001, and "Shadow prices
  verified (S)", against HiGHS's duals for LPs and finite differences for QPs.
- **1.1.1:** reports in the fuzz targets, a report's cost timed, and the ratio methods'
  shadow prices.
- **1.1.2:** one report builder, the rule for degenerate vertices, and an LP's other optima.
- **1.3.0:** timings, with [0003](0003-limits.md)'s clock.
