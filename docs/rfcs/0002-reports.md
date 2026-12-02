# RFC 0002: Reports and shadow prices

Status: Draft · For: 1.1.0 · Builds on: [0001](0001-constraint-names.md)

## Summary

A run can return a `Report` instead of bare weights: the weights with the solve's status, its
objective, its iterations, its KKT residuals, the binding constraints with their shadow
prices, and warnings. For the QP and LP methods, the report is a certificate that the weights
are optimal.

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

`Returns::run(&self, method: &impl Allocation) -> Run<'_>` starts a run, and ends with one of:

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

## Reference

### `Report`

Opaque, with getters, and serde and ts-rs behind their features:

| Getter | Type | What it is |
| --- | --- | --- |
| `weights()` | `&Weights` | The weights, as `allocate` returns them |
| `status()` | `Status` | How the weights were found |
| `objective()` | `Option<Objective>` | The objective's value at the weights, for the methods that optimize one |
| `iterations()` | `Option<u64>` | The solver's steps: active-set steps, simplex pivots or Newton steps, summed over every program the method solved |
| `kkt()` | `Option<Kkt>` | The optimality conditions' residuals |
| `binding()` | `&[Binding]` | The binding constraints, each with its shadow price |
| `shadow_price(&Constraint)` | `Option<f64>` | One constraint's, or `None` if it doesn't bind |
| `warnings()` | `&[Warning]` | What the caller should know about the data or the solution |
| `timings()` | `Option<Timings>` | The estimation's and the solve's time, only with 0003's clock |

### `Status`

A `#[non_exhaustive]` enum:

- `Optimal`: a QP or LP solved exactly, with its KKT residuals within the tolerance policy.
- `Converged`: an iterative method stopped at its tolerance: risk parity.
- `Rule`: weights by a rule, with nothing to optimize: equal weight, inverse volatility and
  variance, HRP and HERC.
- `Uncertified`: a method of your own.

`is_optimal()` is true for `Optimal`.

### `Objective`

A `#[non_exhaustive]` enum of what was optimized, each with its value: `Variance`,
`Utility` (return less risk aversion times variance, less costs), `SharpeRatio`,
`DiversificationRatio`, `Cvar`, `Mad`, `Cdar`. `value()` gives the number.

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
    zero or more, up to rounding.
  - **For an equality,** the budget or a target, the change in the objective per unit the
    target rises, with its sign.

### `Warning`

A `#[non_exhaustive]` enum, to start with:

- `FewerPeriodsThanAssets { periods, assets }`: the sample covariance is singular, and the
  methods that invert it lean on shrinkage or the solver's handling of a singular matrix.
- `NotUnique`: other portfolios reach the same objective, such as an LP with a degenerate
  optimum or a QP with a direction of zero curvature, so these weights are one of several.

### What each method reports

| Method | Status | Objective | Certificate |
| --- | --- | --- | --- |
| `MinVariance`, `MeanVariance` (every objective, rebalancing included) | `Optimal` | `Variance` or `Utility` | KKT and shadow prices |
| `MaxSharpe`, `MaxDiversification` | `Optimal` | the ratio | KKT of the transformed QP; shadow prices: see the open questions |
| `MinCvar`, `MinMad`, `MinCdar` | `Optimal` | `Cvar`, `Mad`, `Cdar` | The LP's duals, CDaR's from its last master program |
| `RiskParity` | `Converged` | none | The Newton decrement, in `kkt` as `stationarity` |
| `EqualWeight`, `InverseVolatility`, `InverseVariance`, `Hrp`, `Herc` | `Rule` | none | none |
| Your own | `Uncertified` | none | none |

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

- **`MaxSharpe` and `MaxDiversification`** solve in transformed variables, `y = κw`. Their
  multipliers price the transformed problem's constraints, and mapping them to the ratio's
  sensitivity needs the scale `κ` at the optimum. Is that mapping worth shipping in 1.1.0, or
  do they report KKT only at first?
- **Degenerate vertices** have more than one valid set of shadow prices. 1.1.2 picks one by a
  documented rule. Which rule: the multipliers the solver ends with, or the smallest?
- **Frontiers and rolling windows:** a report per point and per window, as a later RFC.
- **`Timings` without a clock:** none at all, as proposed, or the iteration counts per phase
  instead?

## Plan

- **1.0.3:** the KKT checker and tolerance policy, which the residuals come from.
- **1.1.0:** "Reports (M)", "Names for constraints (S)" from 0001, and "Shadow prices
  verified (S)", against HiGHS's duals for LPs and finite differences for QPs.
- **1.1.1 and 1.1.2:** reports in the fuzz targets, a report's cost timed, one report builder,
  and the rule for degenerate vertices.
