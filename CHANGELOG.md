# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.1.1] - 2026-12-21

Reports checked, and the docs filled in. The two ratio methods' reports price what binds, as
the others' do, and a report no longer calls an objective that isn't a number optimal. The
fuzzer checks every report, and a report's cost is measured. The examples grow from nine to
fourteen and each checks what it prints, and the site gets a page for every method,
estimator and example. No weights change, and the public API is 1.1.0's.

### Changed

- **`MaxSharpe` and `MaxDiversification` reports price what binds.** Their `binding()` was
  empty, whatever bound. It now lists the budget and, long-only, each asset left out at its
  floor of 0, with what the ratio gains per unit of weight the asset may go below it. The
  budget's price is the risk-free rate over the portfolio's volatility for `MaxSharpe`, and
  zero for `MaxDiversification`, whose ratio is the same at any multiple of the weights. The
  prices are mapped from the scaled problem's multipliers and checked against the ratio's
  slope as each floor, or the budget, moves. No weights change.
- **The examples check what they print, and there are five more.** Each of the nine programs
  in `examples/` goes further than a call and a table: `compare` shows each method's
  volatility, `groups` what its limits cost in risk, `tail_risk` the mean and the CVaR at 99%,
  `rolling` the shocked asset's volatility and the turnover per window, and each asserts what
  its output is there to show. Five new ones cover what had none: `estimators`, `frontier`,
  `target_volatility`, `labels`, and `json` behind the `serde` feature. CI runs all fourteen.
- **The docs site, at [cutup.thinkjrs.dev](https://cutup.thinkjrs.dev),** which the crate's
  `homepage` and the README now name.
  - **Every method, estimator and guide has a page written for it:** what it's for, each
    option with its default, the errors it returns, a worked case with its numbers, and what
    it's verified against. 1.1.0's pages were the README's sections as they stood.
  - **Each example has a page** with its code, read from `examples/` as the site builds, a
    walk through it and its output.
  - **The changelog, the roadmap and the policies are pages,** from the repository's own
    files.
  - **For a program:** `/llms.txt` with a summary and a link to each page's Markdown,
    `/llms-full.txt`, `/robots.txt` and a sitemap, and each page as Markdown at its URL with
    `.md` added or to a request with `Accept: text/markdown`.
  - **Visitors can turn the site's analytics off.**
- **Rustdoc, corrected where writing the site's pages found it wrong or short:** the methods'
  lists of errors are complete, `RiskParity`'s says inverse volatility gives equal risk
  contributions when every pair of assets is equally correlated too, not only when they're
  uncorrelated, and four claims are qualified. No behaviour changes.
- **A report's cost is measured.** `docs/BENCHMARKS.md` has what `.report()` adds to
  `.weights()` for each benchmarked method, and `allocate` is as fast as 1.0.5's.
- **The fuzzer checks reports.** The `allocate` target checks every report it gets: residuals
  within the tolerance its status claims, shadow prices that are numbers, and every binding
  constraint named. It found the fix below.
- The test dependencies, the campaign app and the fuzz targets move `serde`, `serde_core` and
  `serde_derive` off their yanked 1.0.229, to 1.0.230. The crate's own requirement, `1.0.219`,
  doesn't change. CI checks the docs snippets' lock file for advisories and sources, as it
  does the campaign app's.

### Fixed

- **A report that said `Status::Optimal` of an objective that was NaN.** At weights past about
  `1e150`, as long-short mean-variance reaches on returns near `1e136` at a risk aversion near
  `1e-319`, the return and the variance's term both overflow and the utility, their difference,
  is NaN, while the residuals, which are relative, stay within the tolerance. A report whose
  objective or a shadow price isn't a number is now `Status::Inexact`. One past `f64::MAX` is
  infinite, as the statistics' are, and still an optimum's. No weights change. The fuzzer
  found it, once its `allocate` target checked reports.

## [1.1.0] - 2026-12-10

Reports and shadow prices. A run ends in a report: the weights with their status, the
objective, the solver's steps, the residuals of the optimality conditions, and each
constraint that binds with its shadow price, by name. Every built-in method reports, and the
methods that solve a program certify their weights. Constraints get names for it, and the
docs site has its first version. Two fixes change weights, both on covariances that some
trade adds no variance to.

### Added

- **Names for constraints** ([RFC 0001](docs/rfcs/0001-constraint-names.md)).
  - **`WeightBounds::named_group(name, members, lower, upper)`** adds a group with a name, and
    `CutupError::InfeasibleGroups` calls a named group by it. A name is given to one group
    only, or the bounds return the new `CutupError::DuplicateConstraint { name }`, and it
    isn't empty, or they return `InvalidConfig` for `group_name`. An unnamed group reads as it
    did.
  - **`Constraint`** is the identity of each constraint a method can carry: the budget, an
    asset's floor or cap by its label, a group's by its name, a target return, a target
    volatility and a turnover cap, with `Side` for which limit. Reports will price constraints
    by it.
  - **In JSON,** a group takes an optional `"name"`, written only for a named group, so every
    payload 1.0 writes reads and writes the same. A constraint is an object with its `kind`
    and its fields. The TypeScript types follow: `name?: string` on a group's limits.
- **Reports** ([RFC 0002](docs/rfcs/0002-reports.md)).
  - **`Returns::run(&method)`** starts a run, which ends in `.weights()`, the same as
    `allocate`, or in `.report()`: a `Report` of the weights with their `Status`, and where a
    method has them its `Objective`, its `Iterations` by solver, the `Kkt` residuals, the
    `Binding` constraints with their shadow prices, and `Warning`s.
  - **`Allocation::solve`** is what a run calls. It has a default, so a method of your own
    needn't change: its report says `Status::Uncertified`. Equal weight, inverse volatility,
    inverse variance, HRP and HERC say `Status::Rule`.
  - **In JSON,** a report is an object of its getters, with what it doesn't have left out,
    and the TypeScript types follow.
  - **`MinVariance` and `MeanVariance` certify their weights,** at every objective and
    rebalancing included: `Status::Optimal`, or `Inexact` with residuals past the tolerance,
    the variance, the utility or the expected return as the `Objective`, the active set's and
    the simplex method's steps, and each constraint that binds with its shadow price, in the
    objective's units per unit of weight, or of return or volatility for a target.
    - A target volatility is priced in return, where the volatility is at it. Short of it,
      the weights are the most return the bounds allow, and it isn't listed. At the least
      volatility there is, one portfolio is left and nothing has a price.
    - A turnover penalty and transaction costs count in the objective reported, and a
      turnover cap that binds has its price: what a unit more of turnover gains. A cap of 0,
      which leaves the current weights and nothing to solve, is priced by the least that
      holds every weight where it is.
    - With transaction costs, a target return is a floor on the return net of them. It's
      listed, and priced, where the net return is at it.
    - A constraint binds where it holds within the tolerance, and an inequality's price is
      never negative.
    - A cap the bounds didn't give an asset isn't listed: what the solver left on it is the
      budget's and the other floors' to carry.
    - A target return at the highest or the lowest its bounds allow is priced from inside
      that range.
    - No more periods than assets is `Warning::TooFewPeriods`, for a covariance estimated
      from them and not for a given matrix, which a Black-Litterman posterior covariance is
      held as.
    - Weights that are one of several are `Warning::NotUnique`: where the covariance has a
      direction of no variance among the weights nothing holds where they are, which keeps
      the budget, a target, each group at a limit and a turnover cap that has a price. A
      step along it reaches the same objective.
  - **`MaxSharpe` and `MaxDiversification` certify their weights:** `Status::Optimal`, or
    `Inexact`, with the ratio as the `Objective`, in the data's own units, and the residuals
    of the problem each solves once it's scaled, the least variance at a numerator of 1.
    Long-only that's the active set's, with its steps, and long-short max Sharpe is a closed
    form, in none. They warn as those two do, of too few periods and of weights that are one
    of several. Their `binding()` is empty: the scaled problem's multipliers aren't prices in
    the ratio. The ratio's variance is summed in doubled precision, as the one `MinVariance`
    reports without trading terms is: a long-short hedge's terms cancel to far less than
    any of them, and summed plainly they left a ratio its first four digits. The ratio is
    the one the weights themselves reach, with its numerator summed the same way, and a
    variance that rounding leaves below 0, as it can where some portfolio has none, is
    reported as 0.
  - **`MinCvar` certifies its weights:** `Status::Optimal`, or `Inexact`, with the CVaR of
    the weights as the `Objective`, the simplex method's pivots, and the budget, a target
    return, the groups and the bounds that bind, each with its price in CVaR per unit.
    - The residuals are in the weights alone. The tail the linear program ends with gives
      the CVaR a slope at the weights, and the conditions are those of the least of that
      slope over the portfolios, with one more: that the tail is the weights' own.
    - A target return at the highest or the lowest its bounds allow has the price the
      linear program ends with, which is one of those it can have.
    - It has no warnings: it estimates no covariance, and a linear program's other optima
      aren't told.
  - **`MinMad` certifies its weights** the same way: `Status::Optimal`, or `Inexact`, with
    the MAD of the weights as the `Objective`, or with `downside` their mean shortfall, the
    simplex method's pivots, and the same constraints with their prices, in that per unit.
    - With `downside`, the budget's price is what a unit more to invest changes with the
      threshold where it is. The linear program writes the threshold as that much of every
      asset, so its own price of the budget is of a threshold that grows with what's
      invested, and the report takes that out.
    - As for `MinCvar`, a target return at an end of its range has the price the linear
      program ends with, and there are no warnings.
  - **`MinCdar` certifies its weights** by its last round of cuts: `Status::Optimal`, or
    `Inexact`, with the CDaR of the weights as the `Objective`, the simplex method's pivots
    over every round, and the same constraints with their prices, in CDaR per unit.
    - The CDaR is nowhere less than the largest of the cuts, so they stand where the periods
      do for CVaR, weighed by the last program's multipliers. The weights are the best the
      rounds found, which needn't be that program's own, and what the weighed cuts make short
      of their CDaR is the certificate's slack.
    - The rounds themselves aren't reported. As for `MinCvar`, a target return at an end of
      its range has the price the last program ends with, and there are no warnings.
  - **A residual of these three is measured against no less than the slope can be told
    to.** A weight of the tail, or of a cut, is exact to the rounding of the 1 they sum to,
    not of itself: one that should be 0 and is `1e-18` leaves that much of its period in the
    slope. Where the measure is exactly 0, a portfolio that never falls or a threshold
    nothing is short of, that rounding is all the slope is. So each entry of the slope is
    measured against at least the rounding of its largest period over the tolerance, about
    `2e-7` of that period, which changes nothing unless the terms are that small beside it.
  - **`RiskParity` reports `Status::Converged`:** its weights are where Newton's method
    stopped, not a program's optimum, so the report has no `Objective` and nothing binds.
    - `iterations()` has the Newton steps.
    - `kkt()` has one residual, in `stationarity`: how far another step would have moved any
      weight, relative to that weight. It's the root of the decrement the iteration stops
      by, as measured before its last step, which only lowers it. The other three are 0.
    - It warns of too few periods, as the other methods that estimate a covariance do.
  - **The reference suite checks the shadow prices,** of `MinVariance` and `MeanVariance`
    long-only and of `MinCvar`, `MinMad` and `MinCdar`, on 133 of its cases: 1,100 prices
    of budgets, target returns, bounds and groups.
    - Each is the slope of the Python reference's optimal objective against the limit, from
      solving the case again with the limit moved either way. For the linear programs it's
      HiGHS's dual too.
    - At a degenerate vertex the slopes on either side differ, and cutup's price is checked
      to be between them.
  - **`examples/report.rs`** prints reports on five methods' weights for one ad budget, and
    checks a shadow price by relaxing the limit it prices. The README has a section on
    reports.
- **A docs site,** in `apps/docs`, which isn't part of the published crate: a Next.js app on
  Fumadocs, for Vercel. Its first version has getting started in Rust, choosing a method,
  every method with its math, the estimators, reports and shadow prices, the guides and what
  each method is verified against. A crate beside it runs the pages' Rust snippets as
  doctests, and CI runs those and builds the site.

### Changed

- **The solvers return what they end with,** inside the crate, for reports to read. The active
  set returns its multipliers beside its optimum, in the signs of the optimality conditions,
  and its search for a turnover cap's or a net target's multiplier returns the one it stops
  at. The cutting planes return their last program's multipliers, and Newton's method the
  decrement it stops at. Each solver counts its steps as it goes: the active set's iterations,
  the simplex method's pivots and Newton's iterations. No result changes.
- **The optimality conditions are checked over the problem form,** inside the crate, by the
  multipliers a solver ends with: one check for the active set's problems, with their costs
  and their turnover cap, and for the simplex method's. It's compiled with the crate, where
  it was the tests' alone, for reports to take their residuals from. No result changes.

### Fixed

- **A turnover cap on a covariance that some trade adds no variance to,** as with more assets
  than periods. Long-short at a risk aversion with transaction costs, such a trade is worth
  making without limit until the cap's multiplier holds it back. The solver could end a
  solve below that multiplier far off, at weights that only rounding makes a minimum, and the
  search for the multiplier then closed on the wrong one and ended short of the cap: at the
  current weights, untraded, for 22 of 32 settings tried on 200 assets over 100 periods. A
  search that ends short of its cap is now run again with every weight within twice the cap
  of where it stands, which rules out nothing the cap allows and leaves every multiplier a
  minimum. It ends where the turnover meets the cap between its last two solutions, solved
  for once more with the turnover held there. Those weights change: they trade up to the
  cap, for more utility. A search that reached its cap ends as it did.
- **A target return net of costs on such a covariance.** Where more portfolios than one have
  the least variance, the net return jumps between no multiplier on the target and the least
  there is, and the search ended past the target: at the one of those portfolios that nets
  the most, or, long-short where that most has no limit and the solver didn't say so, at
  weights of 1e8 and more. It now ends where the net return meets the target between the two
  solutions, as a target gross of costs does: at the least variance, with a price of 0 for
  the target. Those weights change, the golden corpus's
  `rank_deficient6/mean_variance/target_return_costs` among them, to the same numbers on
  every target. An objective the solver finds no minimum for is still
  `CutupError::Unbounded`.
- **A Black-Litterman posterior covariance at a very large `τ`.** It's the difference of two
  terms near `τΣ` where the views are certain, and past a `τ` of `1e15` or so that difference
  is rounding of either sign. Where it left a negative variance,
  `BlackLitterman::posterior_covariance` returned the matrix as a covariance all the same,
  and a method holding it wrote JSON it wouldn't read back. The posterior is now checked as
  `CovarianceConfig::matrix` checks a matrix, and one with a negative eigenvalue beyond
  rounding is `CutupError::IndefiniteCovariance`. No posterior that was a covariance changes.
  The fuzzer found it, on one asset at a `τ` of `6e257`, and it's as old as the posterior
  covariance.

## [1.0.5] - 2026-12-06

Every method builds its problem in the problem form and the solvers solve it directly, with
the risk measures and the constraints in modules of their own, and the old paths to the
solvers removed. No change to the public API and no change to any method's results.

### Changed

- **The constraints move to `constraints/`,** inside the crate: `WeightBounds` and their
  resolution in `bounds.rs`, the feasible starts and the range of reachable returns in
  `feasibility.rs`, and the trading terms in `trading.rs`. Resolved bounds give their part of
  the problem form, each group's row labeled as that group, which the solvers' wrappers and
  CDaR's cutting planes take from them. No result changes.
- **The risk measures move to `measures/`,** inside the crate: the tail CVaR and CDaR share in
  `tail.rs`, CVaR in `cvar.rs`, the MAD and the mean shortfall in `deviation.rs`, and the
  drawdowns, with CDaR's cuts, in `drawdowns.rs`. Each gives its value, which the statistics
  report, and the form a method minimizes it in: the scenarios of a min-max for CVaR and the
  MAD, and cuts for CDaR. No result changes.
- **Min variance builds its problem in the problem form,** inside the crate, with its budget
  labeled as one, and the active set solves it directly, long-short by its equality-constrained
  solve. Rebalancing, for min variance and mean-variance alike, adds the trading terms to its
  problem: the costs as kinks at the current weights, and the turnover cap. No result changes.
- **Mean-variance builds its problems the same way,** at a risk aversion, at a target return,
  on its frontier and in its target-volatility search, with the variance's quadratic form from
  `measures/` and a target return labeled as one. So does rebalancing to a target return, gross
  or net of costs. No result changes.
- **Long-only max Sharpe and max diversification build their problem the same way:** the
  least variance subject to `aᵀy = 1` and `y ≥ 0`, which they share. Risk parity's has been
  built this way since 1.0.4, and long-short max Sharpe is a closed form. No result changes.
- **Min CVaR and min MAD build their dual program the same way,** its rows labeled as the
  formulation's, and the simplex method solves it directly. Min CDaR's cutting planes have
  taken their problem this way since 1.0.4. No result changes.
- **The old paths are gone.** The linear programs behind the feasible starts, the range of
  reachable returns and the least turnover build their problems too, each row labeled as the
  budget, a target return, a group, the turnover cap or the formulation. `qp.rs` is removed,
  and `lp.rs` only states the tests' programs. No result changes.

## [1.0.4] - 2026-12-03

The solvers move into `solver/` and take one problem form, beside a fix for a linear
program's bound at the wrong infinity. No change to the public API and no change to any
method's results.

### Changed

- **One problem form for every solver,** inside the crate. Its objective is a quadratic form,
  a linear term, the costs of moving each variable and a barrier. Its constraints are bounds,
  equalities, two-sided rows, each with what it stands for, and a turnover cap.
- **The simplex method moves to `solver/simplex`,** split into its phases, warm starts,
  pivots, perturbation and factors, and its entry point takes the problem form. The functions
  the methods call build one, so no method changes, and no result moves by a bit.
- **The active set moves to `solver/active_set`,** split into its equality solve, Cholesky
  factor, steps, slack rows and turnover search, and takes the problem form the same way,
  kinks and turnover cap included.
- **CDaR's cutting planes move to `solver/cuts`, and risk parity's Newton method to
  `solver/newton`,** each taking the problem form: the cuts' master over the portfolios'
  constraints, with CDaR's drawdowns as its cuts, and a quadratic form with a barrier.
- The test dependencies and the campaign app move `pin-project-lite` off its yanked 0.2.17, to
  0.2.19.

### Fixed

- **A linear program's bound at the wrong infinity:** a lower bound of +∞, or an upper bound of
  −∞, leaves a variable no value. When its other bound was the same infinity, the simplex
  method didn't see that: it started the variable free at zero, or read the program as
  unbounded. It now reports the program infeasible. No method passes such bounds, so no result
  changes.

## [1.0.3] - 2026-12-02

Groundwork for 1.1.0: RFCs for its public additions, one check of the optimality conditions
for both solvers' tests, and one generator and dataset loader for the tests and benchmarks,
beside a solver fix. No change to the public API and no change to any method's results.

### Changed

- RFCs, in [`docs/rfcs`](https://github.com/thinkjrs/cutup/blob/main/docs/rfcs/README.md),
  for the public additions 1.1.0 to 1.3.0 plan: names for constraints, reports and shadow
  prices, and limits and cancellation. Each is a draft to settle before its code.
- **One check of a solution's optimality conditions,** for both solvers, in the tests:
  feasibility, stationarity, the multipliers' signs and complementary slackness, each relative
  to the size of the terms it's a difference of, and all held to one tolerance, 1e-9. It
  replaces the simplex method's own check and min variance's, and runs on 400 random
  quadratic programs with every kind of bound and row. It also settles a case 0.3.13 left:
  from a basis where a change at the simplex method's pivot tolerance should block, a program
  ends 2e-13 of a bound past it with an objective 2% off. That's within the tolerance, since
  the row holds the variable only as closely as rounding holds the bound, so it stays. Solved
  from scratch, the same program ends at its optimum, and scipy's HiGHS ends 5% off.
- **One generator and one dataset loader for the tests and benchmarks,** in place of six
  copies of SplitMix64 and three readers of the reference datasets. They're the unit tests'
  own, in `src/test_support/`, so the unit tests still build from the package, and an
  unpublished `cutup-testkit` crate gives the integration tests and the benchmarks the same
  files. Every random problem is the one it was.

### Fixed

- **A linear program's bound near `f64::MAX`:** on a degenerate vertex, the simplex method
  widens a basic variable's bounds by up to 2e-7 of themselves, and one within that of
  `f64::MAX` overflowed to infinity, so that nothing stopped the variable there until the
  bounds were restored. It now stops at `±f64::MAX`. No method passes such bounds, so no
  result changes.

## [1.0.2] - 2026-12-01

Three solver fixes and a CI check of the dependency floors, with no change to the public API
and no change to any method's results.

### Changed

- CI checks that cutup builds, on Rust 1.85 with every feature, with `serde` alone and with
  none, at the oldest versions of its dependencies that `Cargo.toml` allows: nalgebra 0.33.2,
  serde 1.0.219 and ts-rs 12.0.1. A project pinned to any of them builds cutup with that
  version, and until now only the newest were built.

### Fixed

- **Risk parity past its limit:** with risk budgets far more than 10¹⁴ apart, the decrease
  the solver's line search asks for rounds away. Its iterate then stood still, or cycled among
  a few values an ulp apart, and the iteration repeated itself, each time with a Cholesky
  factorization, until the cap of 500, before returning the `NotConverged` the docs promise.
  It now returns that as soon as an iteration repeats an earlier one: after 9 iterations, not
  500, for budgets 10²⁰⁰ apart, and within 25 for the cycles found near 10²⁸ apart. No weights
  change, and no budgets that converged stop converging.
- **A linear program's variable with bounds more than `f64::MAX` apart,** such as −1.5e308 to
  1.5e308: its range overflowed to infinity, and where nothing else blocked it, the simplex
  method read the program as unbounded rather than stopping the variable at its other bound.
  An optimum that's then past what an f64 holds, with an objective or a variable that
  overflows, still reads as unbounded, as one at an infinite bound does. No method passes such
  bounds, since weights resolve into [0, 1], or to ±∞ with `allow_short`, so no result
  changes.
- **The active-set solver's last free variable:** a solvable problem whose last free variable
  is in no equality constraint and has its optimum at a bound, such as `½x² − 2x` or `−x` on
  `0 ≤ x ≤ 1`, returned `NotConverged`. Freed at the optimum, the variable blocked back at
  once, and with every variable held again at the same point, the solver gave up. It now runs
  the optimality test there that ends every other solve, with the multipliers at zero, as no
  constraint has a variable free then that isn't a slack. No method reaches it: each keeps a
  variable of a constraint free, the budget's or, for the max-ratio methods, their one
  constraint's. So no result changes.

## [1.0.1] - 2026-12-01

Four fixes and a golden corpus in the tests, with no change to the public API.

### Changed

- A golden corpus in the tests records every method's results on every reference dataset,
  bit for bit, in one file per target, so CI on Linux and wasm, and a local run on macOS, fail
  on a change to any of them. The refactors planned for 1.1 have to reproduce it exactly.
  `tests/golden/README.md` says when it may change and how to update it.

### Fixed

- **A target return the current weights already meet:** with transaction costs, a target is
  checked against the highest net return a linear program finds within the bounds and the cap.
  That program meets the budget exactly only by trading what rounding leaves of it, at a cost,
  and the rounding allowed the target scaled only with the net return's terms. With expected
  returns of exactly 0 there are none, so a target of 0, which not trading meets, was
  `TargetReturnOutOfRange` with a highest of −5.6e-20, even with a turnover cap of 0. The
  rounding allowed now counts that trade, and such a target returns the current weights.
- **Ties in the simplex method:** the linear programs behind `MinCvar`, `MinMad` and
  `MinCdar`, turnover caps and trading costs, and target returns within group limits break
  ties between equal steps by the lowest index, but compared the steps with `total_cmp`, which
  puts -0 before +0, and a step of zero could be either. `f64::max(-0.0, 0.0)` depends on the
  target, the Rust version and the optimization level: it's -0 in unoptimized builds on x86_64
  and wasm with Rust 1.92, and +0 on arm64. So a problem with more than one optimal portfolio
  could return a different one of them on another platform or Rust version. A step of zero is
  now always +0. Only which optimum such a problem returns changes, never how good it is. The
  golden corpus found it: `MinMad` below 0 on a dataset with fewer periods than assets.
- **Expected returns of -0 and +0:** a target return without groups fills the ends of its
  range in order of expected return, ties in column order, but sorted with `total_cmp`, which
  puts -0 before +0. So expected returns of `[-0.0, 0.0, 0.01]` could start a target between
  the ends in another asset than `[0.0, 0.0, 0.01]` would, and end at other weights where the
  optimum isn't unique, or with other last bits where it is. A -0 and a +0 are now a tie.
- **Trading beside an asset of near-zero variance:** with a turnover cap, a turnover penalty or
  transaction costs, the solver moves a weight off its current value only if that improves the
  objective by more than `1e-9` of its terms, and it measured every weight against the largest
  linear term and the steepest slope of any asset. In the solver's units, where every variance
  is 1, an asset of near-zero variance has those far larger, and next to it the other weights'
  improvements passed for rounding. On `scales4`, whose volatilities run from 1e-2 to 1e-10,
  mean-variance with a cap of 0.3 kept the current weights at a utility of −7.10e-4, where
  trading reaches −2.81e-4, costs of 0.0014 kept them too, and min variance with a cap stopped
  short of its optimum. Each weight is now measured against its own terms. Five of the golden
  corpus's turnover cases on `scales4` move, each to the optimum, as Clarabel and exact
  arithmetic confirm.

## [1.0.0] - 2026-11-30

The API freeze: nothing breaks until 2.0. **Breaking:** the removal below is the only change
to the public API against 0.3.13, so code that builds on 0.3.13 without deprecation warnings
builds on 1.0.0 unchanged, and no weights change. The README's
[Upgrading](https://github.com/thinkjrs/cutup#upgrading) has the replacements,
and [`docs/UPGRADING.md`](https://github.com/thinkjrs/cutup/blob/main/docs/UPGRADING.md)
covers code written for 0.2.

### Removed

- `PortfolioAllocator`, the name `Returns` had before 0.3.0, and `Returns::from_returns`,
  the name `Returns::new` had. Both were deprecated in 0.3.0, with a note naming the
  replacement, and kept through 0.3.x. Use `Returns` and `Returns::new`.

### Changed

- Every public item has an example in its docs that asserts what the item does: 180 items,
  where 39 had one. The doctests run on every PR, so an example that stops being true fails
  CI. The settings that every covariance-based method shares, such as `shrinkage`, have an
  example for each method.
- The examples, in the docs and the README, label assets `"A"`, `"B"` and `"C"`, not as
  tickers: cutup is for any time series.
- `PortfolioStats::max_drawdown` is `#[must_use]`, as the other statistics are.
- CI checks every PR's public API against the commit the PR is based on, so a breaking
  change fails the PR that makes it whatever the last release was. Pushes are still checked
  against the newest release on crates.io, and on main at the level its version says: a
  0.3.x merged into main fails on anything breaking, where it was checked at major.
- The crate's `homepage` is gone from its manifest: it was the repository's URL, which
  `repository` already gives, and cargo warned about it on every build.
- The README's guide to upgrading from 0.2 moved to
  [`docs/UPGRADING.md`](https://github.com/thinkjrs/cutup/blob/main/docs/UPGRADING.md),
  and the README links to it. The README keeps the guide to upgrading from 0.3.
- The README says what 1.0 promises for the `nalgebra` and `ts-rs` features: moving either
  to a version that breaks its own API is a minor release, as raising the MSRV is. nalgebra
  0.35 needs Rust 1.89, so cutup stays on 0.33 until a 1.x raises the MSRV.

### Fixed

- **`BlackLitterman::tau`'s docs** said a larger `τ` moves the posterior further toward the
  views. That holds only for a view with an explicit nonzero `View::variance`: a default
  variance and one from a confidence are `τ` times the view portfolio's, so when every view
  has one of those `τ` cancels and the posterior returns don't change. They say so, and the
  posterior covariance still changes with `τ`.

## [0.3.13] - 2026-11-27

### Fixed

- **A group capped at 0:** `WeightBounds::group(members, 0.0, 0.0)`, which leaves its members
  out, failed with `SingularCovariance` for a third of the problems in a sweep, on ordinary
  data. The solver's last check allowed a group's total `1e-8` of its own terms, and a
  member left at `1e-32` by rounding was the whole of a total that should be 0. The check
  allows the rounding of the sum as well.
- **Assets whose returns differ in size by a few million times or more:** next to a
  volatile asset, one that's pegged, or close to cash, can have returns that much smaller.
  `MinVariance` and `MeanVariance` within bounds could then return weights that weren't the
  optimum, without an error, or fail with `SingularCovariance`: the first at a gap of `2e6`
  in a sweep, 6% of four-asset minimum variance problems at `1.7e7`, and 23% at `4e9`. The
  solver measured its tolerances against the largest quantity in a problem, and in its
  units, where every asset has a variance of 1, the assets' weights differ in size as their
  volatilities do. Two of them change:
  - a step that lands at weights far smaller than the ones it started from is solved for
    again from there, since its rounding was the starting point's;
  - a weight held at a bound is released by its own share of a constraint's multiplier,
    not the largest share in the problem.

  Against optima solved in exact arithmetic, 514 of 6,400 results in a sweep were wrong and
  none are now. Up to a gap of `1e7` every problem in the sweeps is solved, and beyond it
  more and more fail with `SingularCovariance` or `NotConverged`. The few that return other
  weights there are in the roadmap, with what else is left. Results on returns of like sizes
  are the same to the last bit, but for groups capped at 0 that now solve.
- **Rebalancing with costs or a turnover cap that ended in `NotConverged`:** 12 of 168,000
  problems in a sweep, with assets from `2¹⁴` to `2²³` apart, now solve. Where no more
  weights are free than there are constraints, each is what the constraints leave it, and
  a target the rounding of a constraint past its bound no longer stops the solver.
- **A covariance of your own with a variance rounded below 0:** `CovarianceConfig::matrix`
  allows eigenvalues a rounding below 0, and so a variance that small. Methods took it as
  given, the least risky asset there is: `MinVariance` and `Hrp` held nothing else, and
  `Herc`'s weights went below 0. They now return `ZeroVariance` for the asset, as for a
  variance of 0, unless shrinkage or regularization gives it a positive one. So do
  `BlackLitterman`'s prior and posterior returns and its posterior covariance.
- **A target return at an end of its range, with caps:** a target within rounding of the
  lowest or highest return is moved onto it, and that rounding left out the next asset a
  target moves weight into in two cases, so a target that close to the end was solved for
  instead, and put about `1e-14` in an asset the end doesn't hold:
  - an asset filled to its cap whose weight rounded short of it, since `l + (u − l)` isn't
    always `u`;
  - caps that use up the budget exactly, such as eleven assets capped at 0.1, where taking
    ten caps from 1 leaves `1.4e-16` for the eleventh.
- **`CovarianceConfig::matrix` near `f64::MAX`:** a covariance with entries above half of
  `f64::MAX` failed with `NotConverged`, and fixed shrinkage of one whose variances sum past
  `f64::MAX` with `NonFiniteCovariance`.
- **`CovarianceConfig::matrix_flat` with the wrong number of rows:** it reported the rows it
  was given as the number of assets. It reports a `DimensionMismatch` of the rows against
  `assets`, also for no values at all, which was `NoAssets`.
- **`Returns::cvar` with a weight that isn't finite:** it returned NaN or an infinite loss.
  It returns `NonFiniteWeight`, as `stats`, `mad` and `cdar` do. It's now `stats`'s own CVaR,
  as they are its MAD and CDaR, so weights near `f64::MAX` that cancel no longer overflow
  into NaN on the way. As there, a weight more than about `1e323` times smaller than the
  largest counts as 0.
- **Ledoit-Wolf shrinkage toward a constant correlation, with one asset's returns about
  `1e154` times smaller than another's:** the small asset's variance underflowed beside the
  large one's, and no shrinkage was applied, without a word. It returns `ZeroVariance` for
  that asset.
- **Caps on `MinVariance`, `MeanVariance` and rebalancing:** each weight stays within its
  bounds. The solver clamped the weights in its own units, and converting them back and then
  scaling them to sum to 1 could put a weight at its cap a few units in the last place past
  it: 48 of 2,000 capped weights did in a test. A weight the solver holds at a floor or a cap
  now comes back exactly on it, and the budget is met by the weights with room, as for
  `MinCvar`, `MinMad` and `MinCdar` in 0.3.12. A target return at either end of its range, and
  the frontier's last point, could also put a weight a unit in the last place past its cap:
  raised from its floor to its cap, `l + (u − l)` isn't always `u`.
- **Exact zeros from `MinCvar`, `MinMad` and `MinCdar`:** an asset the method doesn't hold has
  a weight of exactly 0, where it could come back as about `1e-16`, enough for a `w > 0`
  filter to count it as held: 13 of 279 solves in a sweep had such a weight. A weight within
  rounding of a bound, a few units in the last place of 1 for each asset, is now put on it.
- **Rebalancing errors:** with a turnover cap or a net-return target, a solve that fails while
  narrowing down its multiplier is `NotConverged`, as one that fails while bracketing it
  already was, rather than the solve's own error.
- **Rebalancing that trades nothing:** a turnover cap of 0, and costs or a penalty that leave
  no trade worth making, return the current weights as they are, as `max_turnover`'s docs
  say. They came back up to `3e-15` away, in 1,570 of 2,000 cases of a sweep: meeting the
  budget again moved one of them.
  - **Leveraged current weights:** a cap of 0 from long-short current weights such as 65 and
    -64, which sum to 1 only to an ulp of 65, failed with `InfeasibleTurnover`.
- **A target return with transaction costs, on returns of any scale:** long-short, it failed
  with `NotConverged` on returns scaled down by about `1e-8`. The search for the target's
  multiplier started at 1 whatever the data's scale. It now starts at the scale of the
  variances over the returns, and from 1 if it doesn't converge from there, which one asset
  on a far larger scale than the rest can cause.
- **The order of rebalancing's errors:** with trading settings, `MinVariance` and a risk
  aversion reported what's wrong with the data, such as a constant asset, before what's wrong
  with the settings, the bounds or the cap. Every method now reports its settings first, and
  a test holds each of them to it. With a target return, a cap no trade can meet depends on
  the expected returns, and is still reported after the data's own trouble.
- **A turnover penalty above half of `f64::MAX`:** `MeanVariance` failed with
  `NonFiniteCovariance`, where `MinVariance` held the current weights.
- **`MaxSharpe`, long-short, on extreme inputs:**
  - with a variance below about `5.6e-309`, whose inverse isn't finite, a risk-free rate
    above the minimum variance portfolio's return got the portfolio with the lowest Sharpe
    ratio rather than `RiskFreeRateTooHigh`;
  - with expected returns and a rate near `±f64::MAX`, whose difference overflows, it failed
    with `SingularCovariance`.
- **`Hrp` and `Herc` on variances near `f64::MAX`:** two branches' risks summed to infinity,
  and one branch took all of the weight, or the split was NaN.
- **`RollingAllocation::count`:** it allocated every window to count them. It now allocates
  none.
- **A setting that isn't finite, written to JSON and read back:** JSON writes NaN and the
  infinities as `null`, and `null` reads back as not set. A turnover cap of NaN, which
  `allocate` refuses with `InvalidConfig`, came back with no cap and allocated, and an
  exponentially weighted covariance with a half-life of NaN came back as the sample
  covariance. Serializing such a setting is now an error: the caps, penalties, costs and
  targets of the methods, the numbers of a `CovarianceConfig`, and a view's variance and
  confidence. So is serializing a setting that's always a number, whose `null` didn't read
  back at all: the confidence of `MinCvar` and `MinCdar`, a risk-free rate, Black-Litterman's
  risk aversion and `τ`, a view's return, and an asset's or a group's lower limit.
- **A bound of NaN or `-f64::INFINITY`, written to JSON and read back:** it was `null` too,
  which reads back as no cap, so an upper bound the builders refuse came back as none at
  all, and a NaN among values per asset as infinity. Only `f64::INFINITY` is written as
  `null`, and serializing the others is an error.
- **Bounds and values per asset in a format that writes `Some` in full,** such as RON: they
  didn't read back, and neither did a method with `expected_returns` or `current_weights`.
- **Malformed JSON inside values per asset:** JSON that ends early, or a stray comma, was
  reported as the wrong form of values. It's the reader's own error, and a value in none of
  the forms still says which forms there are.
- **A bound of the wrong type:** `{"upper": "x"}` said `data did not match any variant of
  untagged enum Side`. It says what a bound is.
- **A Black-Litterman view with a confidence near 0:** a confidence so small that its
  variance overflows, such as `f64::MIN_POSITIVE` on returns with a variance above 80,
  failed with `DegenerateViews`. It's left out, as at a confidence of 0.
- **A Black-Litterman prior that overflows:** with a risk aversion so large that `δΣw` isn't
  finite, `prior_returns` and `expected_returns` returned infinite returns as `Ok`. They
  return `InvalidConfig` for the risk aversion, or for a risk-free rate that takes a finite
  `δΣw` past `f64::MAX`.
- **The unit tests from the published crate:** they read four fixtures that the package
  left out, so `cargo test` didn't build there. The package has them.
- **A long-short target that leaves out the one asset with a return:** with expected
  returns such as `[-0.01, 0, 0]` and a target return of 0, or within about 1e-11 of it,
  `MeanVariance::target_return(..).allow_short()` returned `SingularCovariance`, and so did
  `Returns::frontier` at its last point. The optimum holds none of that asset, and the check
  on the solved system measured the constraint's miss against that asset's term, which is
  all rounding. A constraint is also allowed 1e-8 of its largest coefficient times the
  largest variable.
- **A config written as an array:** every method, `WeightBounds`, `CovarianceConfig`,
  `BlackLitterman`, a view and a frontier point also read from a JSON array, their fields by
  position: `[]` was any method's defaults, and `[[0, 1]]` a method with bounds. Each is
  documented as an object, and a field added or moved would have changed what an array
  meant. An array is now an error, as it is for an asset's bounds and a group's limits. A
  format that writes a struct as an array of its values, as MessagePack does through
  `rmp_serde::to_vec`, has to write the keys, as `to_vec_named` does.
- **A frontier point with a return that isn't finite:** `Returns::frontier` could return a
  point whose expected return was infinite or NaN, which JSON writes as `null` and doesn't
  read back.
  - **Where only the terms overflow:** with expected returns near `f64::MAX` held long and
    short, `μᵀw` overflowed term by term though the sum is an ordinary number. It's computed
    scaled by powers of two there, and is that number. Every other return is the same to
    the bit.
  - **Where the return itself overflows:** `InvalidAssetValue` for the expected return
    that's largest in size, and `NonFiniteCovariance` for a volatility that isn't finite. So
    every point's weights, return and volatility are finite.
  - **A point from elsewhere:** one read from a format that carries NaN or infinities isn't
    written when its return or volatility isn't finite, as a weight isn't.
- **A weight that isn't finite, written to JSON:** `Weights` with a NaN or an infinite weight
  wrote it as `null`, which doesn't read back as weights. Serializing them is now an error
  that names the asset, in any format, as for a setting. The weights `allocate` returns are
  always finite.

### Security

- **`Weights` read from a format that writes a map's length first,** such as MessagePack or
  CBOR: the length was reserved as claimed, so a few bytes claiming billions of entries
  could panic or abort on allocation. No more than 4,096 entries are reserved ahead.
- **`SECURITY.md`:** how to report a vulnerability, what counts as one, what cutup doesn't
  cap and a service should, and where the dependencies' `unsafe` is.
- **CI:**
  - the coverage, tests and reference workflows' tokens only read the repository, as the
    others' did;
  - the seconds typed into a fuzz run, and a PR's base branch, reach the shell as a
    variable's value, not as part of the command;
  - the campaign app's dependencies, which have a lock file of their own, are checked for
    advisories and sources.
- **The sample campaign app,** which isn't part of the published crate and is the one place
  here that takes requests from anyone:
  - **Limits:** a request is at most 16 KiB of JSON, which is a 413 past that, has at most
    32 groups in its method's bounds, and names each metric once. With the 100 frontier
    points and 100 rolling windows it already had, the slowest request found within them
    takes 1.5 s, where 400 groups took a frontier half a minute.
  - **Yields whose sum overflows:** each finite, with a sum past `f64::MAX`, they gave every
    platform a return of −1. Their average is taken without the sum.

### Changed

- The types whose builders return `Self` are `#[must_use]`: every method with settings,
  `WeightBounds`, `CovarianceConfig`, `BlackLitterman`, `View` and `Rolling`. So are the
  getters. A builder call whose result is dropped, such as `method.bounds(b);` on a line of
  its own, does nothing, and the compiler now warns about it.
- Tests and tooling:
  - a fourth fuzz target, `json`, reads arbitrary text as every type that deserializes. The
    `allocate` target only read JSON that cutup had written;
  - the mutants job's property tests are seeded, so a mutant is caught or missed the same
    way in every run, and it skips 1,100 mutants that never compiled;
  - three of clippy's pedantic lints are kept on: the two behind `#[must_use]`, and one
    that every public function returning a `Result` documents its errors;
  - tests for an asset's and values' conversions from references, a bound written as an
    integer in JSON, and nine errors' messages, which nothing covered;
  - tests for 95 of the 143 mutants that a full mutation run left uncaught: the solvers'
    tolerances, iteration caps and stall handling, max Sharpe's null-space branches, HRP's
    and HERC's split between halves with no variance, and others. The other 48 can't change
    a result, and `docs/MUTATION.md` says why.
- nalgebra's `macros` feature is off: only cutup's tests and doc examples used it. A build
  without features no longer compiles `nalgebra-macros`, `syn`, `quote` and `proc-macro2`.
  A crate that used `dmatrix!` or `dvector!` with its own nalgebra's default features off,
  relying on cutup to turn `macros` on, now turns it on itself.
- `MeanVariance::target_volatility` within bounds checks its portfolio against the frontier's
  own at the same return, at the cost of one more solve. Its search stops early between two
  portfolios that hold the same assets, which it reads from their weights, and those round:
  where the check fails, it bisects to the end instead. No result changes: about 8,000 random
  requests give the same weights as without the check, bit for bit.
- A warm start of the simplex solver, as `MinCdar` makes each round, gives up repairing its
  basis after `100 + 10m` dual pivots for `m` rows and solves from scratch, where a
  dual-degenerate basis could cycle until the iteration cap. No repair measured took more
  than 7. A solve from scratch is as before.

## [0.3.12] - 2026-11-23

### Added

- **Examples:** `rebalance`, `black_litterman`, `tail_risk` for `MinCvar`, and `drawdown` for
  `MinMad` and `MinCdar`. `compare` now runs those three too, and `groups` sets a floor on one
  asset. CI runs every example.
- **README:**
  - a guide to choosing a method by the question you're asking;
  - size limits: how long each method takes by assets and by periods, from the benchmarks;
  - a table of what each method is verified against;
  - the MSRV policy.
- **Benchmarks:** `MeanVariance`, `MaxSharpe`, `MaxDiversification` and `MinMad`, and
  `MinCvar`, `MinMad` and `MinCdar` at 20 assets from 250 to 5,000 periods.

### Fixed

- **Bounds:** `MinCvar`, `MinMad` and `MinCdar` keep every weight within its bounds. The
  simplex method meets the budget only to its tolerance, and scaling the weights to sum to 1
  could put one at its cap a few units in the last place past it. What the sum misses now
  goes to the weights with room for it.
- **`NotConverged` at a target only one portfolio reaches:** `MinCdar` failed this way at the
  highest return the bounds allow. The simplex solver could pivot on a change that was only
  rounding, which left its basis singular. It now takes such a pivot only from fresh factors.
  It also pivots artificial variables still basic after phase 1 out of the basis, which lets
  more of `MinCdar`'s rounds start from the last.
- **Docs:** `WeightBounds`' docs list `MinMad` and `MinCdar` among the methods that take
  bounds and groups.

### Changed

- `MinCdar` starts each round of cutting planes from where the last ended. Each round's
  program is the last's with a row for the new cut, so the simplex solver starts from the last
  basis and a few dual pivots bring the cut in, rather than solving from scratch. It reaches
  the same least CDaR, though where several portfolios tie for it, it can land on another of
  them. It's about 9 times faster at 100 assets and 18 at 500 in the benchmark, 8.7 ms and
  0.16 s. Anything the warm start can't do falls back to solving from scratch.
- The sample campaign app, which isn't part of the published crate:
  - **`MinMad` and `MinCdar`:** in its engine and form, with min MAD's shortfall threshold and
    min CVaR's and min CDaR's confidence.
  - **Statistics:** each result has the mean absolute deviation, the mean shortfall below the
    average, CDaR, and the maximum and average drawdowns, in a table of losses and
    drawdowns.
  - **Returns:** each is now a yield's excess over a benchmark, the average yield, 0.05 for 5%
    more, rather than the yield over the average, 1.05. On those, every running sum rose, so
    every drawdown was 0. Drawdowns include the drift, as on any P&L, so a portfolio below the
    benchmark falls further behind it every day.
    - **Unchanged:** the weights of the methods that don't depend on the returns' level.
    - **Changed:** `MaxSharpe`'s, since its risk-free rate of 0 is now the benchmark. Every
      expected return, CVaR and Sharpe ratio moves with them. So do the settings that are
      returns, a `target_return` and `MaxSharpe`'s `risk_free_rate`: 0 is now the benchmark,
      so a target of 1.02 for 2% more is now 0.02.
  - **Rolling windows:** each is measured against the average over its own days, and allocated
    by the engine rather than cutup's iterator, so no window sees days after it. Against the
    whole request's average, `MaxSharpe` failed in windows where every platform trailed it.
    The windows' JSON is the same.

## [0.3.11] - 2026-11-17

### Added

- `MinCdar`: the long-only portfolio with the lowest conditional drawdown at risk (Chekhlov,
  Uryasev and Zabarankin, 2005), the average of the worst `1 − β` of its drawdowns, or near
  `β = 1` the lowest maximum drawdown. It takes `.confidence(β)`, `.bounds(..)` with groups and
  `.target_return(..)`, as `MinCvar` does, and it's the one method that depends on the order of
  the periods. The full linear program has rows for every period and took 86 seconds at 1,000
  periods, so it's solved exactly by cutting planes instead (Kelley, 1960), each round a
  program with a row per cut, with in-out stabilization: about 0.08 s at 100 assets and 2.8 s
  at 500 in the benchmark. It serializes with the `serde` feature as `MinCvar` does, and has a
  TypeScript type with `ts-rs`. The reference suite checks it against the full program in
  SciPy's `linprog` and riskfolio-lib's `rm="CDaR"`, the fuzzer and the property tests cover
  it, and the benchmark times it.
- `MinMad`: the long-only portfolio with the lowest mean absolute deviation of its returns
  around their mean (Konno and Yamazaki, 1991), or with `.downside(threshold)` the lowest mean
  shortfall below a fixed minimum acceptable return. It takes `.bounds(..)` with groups and
  `.target_return(..)`, as `MinCvar` does, and is a linear program solved exactly through the
  same dual, with a row per asset rather than per period. A threshold that isn't finite is
  `InvalidConfig { field: "threshold" }`. It serializes with the `serde` feature as
  `{"bounds": .., "target_return": .., "downside": ..}`, and has a TypeScript type with
  `ts-rs`. The reference suite checks it against the primal program in SciPy's `linprog` and
  riskfolio-lib's `rm="MAD"` and `rm="FLPM"`, and the fuzzer and the property tests cover it.
- Deviation and drawdown risk in the portfolio statistics:
  - **`PortfolioStats::mad()`** and **`Returns::mad(&weights)`**: the mean absolute deviation
    of the portfolio's return around its mean.
  - **`PortfolioStats::downside_mad(threshold)`** and **`Returns::downside_mad(&weights,
    threshold)`**: the mean shortfall below a minimum acceptable return, the first lower
    partial moment. Below the portfolio's own mean it would be half the MAD, so the threshold
    is fixed.
  - **`PortfolioStats::cdar(beta)`** and **`Returns::cdar(&weights, beta)`**: the conditional
    drawdown at risk, the average of the worst `1 − β` of the drawdowns.
  - **`PortfolioStats::max_drawdown()`** and **`average_drawdown()`**.

  A drawdown is how far the running sum of the portfolio's returns, from 0 before the first
  period, is below its highest so far; the returns are summed, not compounded. Like CVaR, they
  are historical, so `Returns::stats_with` doesn't change them, and they're computed from the
  scaled returns, so only a value that's itself past `f64::MAX` overflows. The reference suite
  checks them against riskfolio-lib's `MAD`, `LPM`, `MDD_Abs`, `ADD_Abs` and `CDaR_Abs`, and the
  fuzzer checks they're never negative and that `stats_with` keeps them.

## [0.3.10] - 2026-11-14

### Added

- An optional `ts-rs` feature: TypeScript types, with ts-rs 12, for the JSON the `serde`
  feature reads and writes, which it turns on too. Every type that serializes implements
  `TS`, each generated from the private shape its JSON is written from rather than its fields,
  so a method is an object of its builders' settings. A key that's left out is optional, a
  value JSON writes as `null`, such as no cap or an infinite end of a range in an error, is
  `number | null`, and the methods with no settings are `Record<string, never>`. Golden tests
  pin each type, and an export test checks every import resolves.
- `Returns::period_count()`: the number of periods, rows of returns, so a rolling window can be
  chosen to fit.
- A sample app in `apps/campaigns`, which isn't part of the published crate. It splits an ad
  budget across six ad platforms, each an asset whose return on a day is what a unit of spend
  bought there, once for each of four metrics.
  - **Two engines:** a shared engine runs as native Vercel functions or as WebAssembly in a
    Web Worker, behind one Next.js page with a switch between them.
  - **Parity:** committed fixtures show the two engines give the same replies, to 1e-14.
  - **Types:** the frontend's TypeScript comes from the engine through the `ts-rs` feature.
  - **The page:** each metric's weights and statistics, the efficient frontier, weights over
    rolling windows, and JSON and CSV exports.
  - **Data:** a year of daily spend and results, with every volume scaled by one constant.
  - **Caveat:** it models no saturation, which the page says.

## [0.3.9] - 2026-11-13

### Added

- `Returns::rolling(window)` allocates over rolling windows of the data, giving weights over
  time: `data.rolling(60).step(5).allocate(method)` takes any `Allocation`, by value or by
  reference, and returns a `RollingAllocation`, an `ExactSizeIterator` and
  `DoubleEndedIterator` of `Window`s, oldest first. Skipping windows, as with `nth`, `skip`,
  `last` or `rev`, allocates only those reached. Each window is the method on its own rows
  alone, with the data's labels. Each
  `Window` has its `periods()`, a range of return rows, and its own `weights()` result, so
  one that fails, such as with `ZeroVariance` over a quiet stretch, doesn't stop the others.
  The last window ends at the last period. A window under 2 periods or longer than the data,
  or a step of 0, is `InvalidConfig`. It's not a backtest: no window's weights feed the next.
- An optional `serde` feature: `Serialize` and `Deserialize` for `Weights`, `Asset`,
  `PerAsset`, `WeightBounds`, `CovarianceConfig`, every method, `BlackLitterman`, `View` and
  `FrontierPoint`, and `Serialize` for `CutupError` and `Window`. Each method and config is
  an object whose keys are its builders, each with its argument, such as
  `{"risk_aversion": 50.0, "bounds": {"upper": 0.6}, "covariance": {"shrinkage": 0.1}}`.
  - **Defaults:** settings at their defaults are left out, and left out they're the defaults.
  - **Errors:** unknown keys, keys that exclude each other, and missing required ones.
  - **No cap:** an upper bound of `f64::INFINITY` is `null`.
  - **Checks:** a given covariance matrix is checked as `CovarianceConfig::matrix` checks it.
  - **Formats:** it needs a self-describing format, such as JSON.
- `examples/rolling.rs` recomputes min variance weights over rolling windows as one asset
  turns volatile, and the README has sections on rolling allocation and `serde`.

## [0.3.8] - 2026-11-13

### Added

- `WeightBounds::group(members, lower, upper)` limits the total weight of several assets at
  once, such as every ad channel on one platform or every signal from one source, by label
  or by column. Groups may overlap, an asset listed twice in a group counts once, and an
  upper limit of `f64::INFINITY` means no cap. `MinVariance`, every `MeanVariance`
  objective, with or without rebalancing, `Returns::frontier` and `MinCvar` take them.
- `CutupError::InfeasibleGroups { group }`: `group` names a group no portfolio summing to 1
  within the bounds can meet, by its members' labels joined with `" + "`, and is `None` when
  each group can be met but not all at once, which the simplex solver finds. A group's
  limits within `1e-12` of what its members can hold are rounding, as for the bounds.
- A `MinVarianceGroups` benchmark, with two binding groups that overlap.
- `examples/groups.rs` splits a budget across five ad channels with caps and floors on two
  platforms' channels, and puts each method's portfolio next to the one without groups. The
  README has a section on groups.

### Changed

- The active-set solver takes two-sided limits on sums of weights, each through a slack
  variable for the sum that it holds at a limit and releases as it does a weight. Free
  slacks are left out of each factored solve, so the Cholesky path still applies. At the
  end, each limit is checked on the weights themselves, to `1e-8` of the sum's terms and the
  limit. Assets with almost no variance, such as constant returns under a shrinkage of
  `1e-309`, are scaled near `1e-155` in the solver, where a limit on them is within its
  rounding. That's `SingularCovariance` rather than weights that miss the limit.
- With groups, the solver starts from a vertex the simplex solver finds, and the least
  turnover into the bounds for a turnover cap comes from the simplex solver too, since
  clipping each weight into its own bounds can break a group.
- With groups, the range of target returns comes from the simplex solver, since filling the
  bounds in order of expected return can break a group. At an end, the portfolios that
  reach it are the linear program's optimal face, read off its reduced costs, so the target
  needs no constraint of its own there, as without groups. Each end's rounding counts the
  asset at its lower bound with room whose reduced cost is least as the next a target moves
  into, the asset the fill would move into next.
- `MinCvar`'s dual gets a multiplier for each finite group limit, as for each bound. Groups
  that can't all be met are found first, by the simplex solver's start, since they'd leave
  the dual unbounded rather than infeasible.

### Fixed

- `MinCvar` solves on returns scaled by a power of two to at most 1 in size, which is exact
  and leaves the answer unchanged. Returns near `1e100` dwarfed the bounds and the budget in
  its linear program, and the simplex method could stop at a wrong vertex: one asset capped
  at 0 came back as `NonFiniteWeight`, and with the cap as a group, with that asset's
  weight at 1. The fuzzer found it once its `allocate` target took groups, and checked that
  each group's total is within its limits.

## [0.3.7] - 2026-11-11

### Added

- `MeanVariance::target_return(ρ)` takes `.transaction_costs(..)`, uniform or per asset,
  rather than returning `NotSupported`. The target is then a floor on the return net of
  them, `μᵀw − Σcᵢ|wᵢ − w₀ᵢ| ≥ ρ`: if the least variance portfolio within the bounds and any
  turnover cap already nets `ρ`, that's the answer, and otherwise the net return is `ρ`. The
  net return is concave, so this is convex, and it's solved by a search on the target's
  multiplier, each step the kinked problem a risk aversion solves. A target above the
  highest net return within the bounds and the cap, found by the simplex solver, is
  `TargetReturnOutOfRange` with that as `highest` and `lowest` −∞, since every target below
  it is reachable. Costs of 0 change nothing: the target stays exact.
- `MeanVariance::target_return(ρ)` takes `.turnover_penalty(κ)` too, minimizing
  `wᵀΣw + κ‖w − w₀‖²` at that return, so a target return no longer returns `NotSupported`
  for any rebalancing setting.

### Changed

- The simplex solver behind `MinCvar` and the least-turnover check for a capped target
  return updates its basis's LU factors in product form, factoring afresh once 32 eta matrices
  have built up or after a pivot below 1e-6 of its column's largest entry, rather than
  factoring every iteration. An optimum or an unbounded direction is always confirmed from
  fresh factors. `MinCvar` takes 1.06 s at 500 assets rather than 10.7 s, 8.6 ms at 100 rather
  than 28 ms, and 39 µs at 10 rather than 46 µs.
- The active-set solver behind long-only `MinVariance`, `MeanVariance`, `MaxSharpe` and
  `MaxDiversification`, and behind the rebalancing settings, keeps a Cholesky factor of the
  covariance's block on the weights it's solving for, updated as weights reach their bounds or
  leave them, rather than taking an eigendecomposition every iteration. A block that's
  singular, or has a pivot below `2⁻²⁶` of its diagonal, still goes through the
  eigendecomposition, as does a step whose solution misses the KKT conditions, after which the
  factor is computed afresh. `MinVariance` takes 0.23 s at 500 assets rather than 18.2 s,
  2.3 ms at 100 rather than 36.7 ms, and 10.7 µs at 10 rather than 31 µs.

### Fixed

- A long-only target return, for `MeanVariance` with or without a turnover cap and for
  `MinCvar`, is measured against the rounding of the end of the range it's near, `1e-12` of
  `Σ|μᵢwᵢ| + |μₖ|`, rather than `1e-12` of the larger end in magnitude. The sum is over that
  end's portfolio, and `k` is the next asset a target just inside it moves weight into. One
  expected return far from the rest, such as `−1000` beside means near `0.002`, no longer
  widens the tolerance at an end that neither holds its asset nor moves into it next. Targets just inside that end were
  moved onto it, which also collapsed a narrow `Returns::frontier`'s inner points onto its last;
  now they're solved as given. A target that far past the end is now
  `TargetReturnOutOfRange` rather than moved onto it.
- The long-only target-return solve starts from a portfolio holding only assets next to each
  other in expected return: the budget left after the lower bounds, slid along the assets
  sorted by expected return until it reaches the target. It started from a mix of the lowest
  and highest return portfolios, which held a little of every asset, so a far expected return
  left free in the first step swamped the target's constraint, and a target near the top
  beside one could fail with `SingularCovariance`.
- The simplex solver behind `MinCvar` and the least-turnover check for a capped target
  return gets off a degenerate vertex, where basic variables sit at their bounds, by widening
  those bounds. After 10 pivots in a row that don't move the solution, each basic variable's
  bounds widen by about `1e-7` of their size, by a different amount for each, and at the
  optimum they're restored, with dual simplex pivots to bring back any variable left beyond
  them. It used to switch to Bland's rule, which could run into the iteration cap: started
  with no scenario in its tail, `MinCvar` returned `NotConverged` after 16 s at 200 assets,
  and now solves in 0.1 s. Bland's rule stays for a vertex the widening doesn't resolve.
  `MinCvar` still starts from its worst scenarios, which is faster, so its times are
  unchanged.
- A long-only `MeanVariance::target_volatility(σ)` counts a variance within rounding of the
  target's as at it. At the minimum variance portfolio's volatility it gives that portfolio:
  squaring the volatility back could miss its variance by an ulp, and the step from it, the
  square root of that, moved the weights by up to 2e-8. With a singular covariance, it gives
  the highest-return portfolio among those with the least variance, where rounding could
  stop the search partway.
- A long-short `MeanVariance::target_volatility(σ)` counts a variance within rounding of the
  minimum variance portfolio's as at it too. A target an ulp above that portfolio's volatility
  stepped from it by the square root of the ulp, which moved the weights by 7e-9.
- A long-only `MeanVariance::target_volatility(σ)` counts a weight within `4nε` of a bound's
  size as at that bound. The solver returns a held weight within rounding of its bound, and
  compared exactly, that could hide every lower bound of a solution, as it did on wasm. The
  search then stopped between two portfolios holding different assets, and was off by 1e-3.

## [0.3.6] - 2026-11-10

### Added

- `MeanVariance::target_volatility(σ)`, the highest expected return at a volatility of at most
  `σ`: the efficient frontier portfolio at that risk, as PyPortfolioOpt's `efficient_risk`.
  Long-short it's exact, the minimum variance portfolio plus the least-variance direction that
  adds expected return. Long-only it searches over the target return until the frontier's ends
  hold the same assets at their bounds, then solves the quadratic between them exactly. Past the
  highest-return portfolio's volatility within the bounds, it returns that portfolio. A `σ`
  below the minimum variance portfolio's volatility is the new
  `CutupError::TargetVolatilityOutOfRange`, with that minimum. Rebalancing settings return
  `NotSupported` with it for now.
- `Returns::frontier(&method, n)`, the efficient frontier: `n` portfolios with the least
  variance at expected returns evenly spaced from the minimum variance portfolio's to the
  highest reachable, as PyPortfolioOpt's `efficient_return` at each. It takes any
  `MeanVariance` and uses its expected returns, covariance settings and bounds, ignoring its
  objective. Each `FrontierPoint` has its `expected_return()`, `volatility()` and `weights()`,
  under the method's expected returns and adjusted covariance. Long-only it ends at the
  highest-return portfolio within the bounds, and long-short at the highest expected return
  of any one asset. With no range of returns to cover, it's the minimum variance portfolio
  alone. Fewer than 2 points is `InvalidConfig`, and rebalancing settings return
  `NotSupported`.

## [0.3.5] - 2026-11-09

### Added

- `Returns::exponentially_weighted_mean(half_life)` and
  `exponentially_weighted_mean_decay(λ)`, each asset's exponentially weighted mean, to pass
  to `MeanVariance` or `MaxSharpe` through `.expected_returns(..)` in place of the sample
  mean. It's pandas' `ewm().mean()`, the mean the exponentially weighted covariance uses: each
  period's weight halves every `half_life` periods back from the last row, so a long half-life
  gives the sample mean and a short one the last period's returns. An invalid half-life or
  decay is `InvalidConfig`, as for the covariance.
- `Returns::capm_returns(market_weights, risk_free_rate)`, each asset's expected return under
  the capital asset pricing model, `r_f + βᵢ(E[r_m] − r_f)`, with its beta to the market
  portfolio from the sample covariance and the market's sample mean, as PyPortfolioOpt's
  `capm_return` computes it per period without compounding. The market weights are checked
  and normalized as `BlackLitterman`'s are, so capitalizations work too. A market with no
  variance is the new `CutupError::RisklessMarket`. For the returns the market implies through
  a risk aversion, `δΣw`, there's `BlackLitterman::prior_returns`.
- `Returns::james_stein_mean()` and `Returns::bayes_stein_mean()`, the sample means shrunk
  toward a common value to reduce their estimation error. James-Stein shrinks toward their
  average with riskfolio-lib's `"JS"` intensity, `(tr Σ − 2λ_max) / (T‖μ − μ̄1‖²)`, clamped to
  `[0, 1]`, so it keeps the average and gives the sample means for fewer than three assets.
  Bayes-Stein (Jorion, 1986) shrinks toward the minimum variance portfolio's mean, keeping that
  portfolio's return, with intensity `(n + 2) / (n + 2 + T(μ − μ₀1)ᵀΣ⁻¹(μ − μ₀1))`, riskfolio-lib's
  `"BS"` with target `"b2"`. It works in correlation units, with each asset scaled on its own,
  and returns `ZeroVariance` for a constant asset or `SingularCovariance` for a correlation
  matrix singular to rounding.
- `Returns::log_returns()`, a new `Returns` of the log returns `ln(1 + r)`, with the same
  labels, for every method to work on in place of simple returns. It's PyPortfolioOpt's
  `returns_from_prices(prices, log_returns=True)`, computed with `ln_1p`, so a return near 0 keeps
  its digits. A return of −1 or below has no log return and is the new
  `CutupError::TotalLoss`, with its row and column.

## [0.3.4] - 2026-11-09

### Added

- `CovarianceConfig::matrix(rows)`, `matrix_flat(values, assets)` and, with the `nalgebra`
  feature, `from_matrix`, for a covariance estimate of your own in place of the sample
  covariance, with one row and column per asset in column order. Every covariance-based method
  takes it through `.covariance(..)`, and shrinkage and regularization apply on top. It must be
  symmetric and positive semidefinite to rounding: entries within `1e-12` of the largest of
  their transposes are averaged, and eigenvalues down to `−10nε` of the largest are allowed.
  HRP and HERC still cluster on the returns' correlations. A covariance of another size than
  the data returns `DimensionMismatch`, and an asset given a variance of 0 `ZeroVariance`,
  unless an adjustment gives it one.
- `CutupError::AsymmetricCovariance` and `CutupError::IndefiniteCovariance`, for a given
  covariance that isn't symmetric or positive semidefinite beyond rounding.
- Ledoit-Wolf shrinkage: `CovarianceConfig::ledoit_wolf(target)`, and a `ledoit_wolf` setter
  on every covariance-based method, shrink the sample covariance with the intensity Ledoit and
  Wolf estimate from the returns, in place of a fixed `λ`. Whichever of `shrinkage` and
  `ledoit_wolf` is set last applies. `ShrinkageTarget::ConstantVariance` is the average
  variance times the identity, the target of `shrinkage`, with scikit-learn's
  `ledoit_wolf_shrinkage` intensity. `ShrinkageTarget::ConstantCorrelation` keeps each
  variance and sets every correlation to the average, with the intensity from Ledoit and
  Wolf's "Honey, I shrunk the sample covariance matrix". The intensity comes from the `1/T`
  moments the papers use, and applies to cutup's `T − 1` sample covariance. With a given
  covariance it's `NotSupported`, and a constant asset is `ZeroVariance` toward a constant
  correlation, or when the intensity is 0.
- Exponentially weighted covariances and semicovariances, as estimates in place of the sample
  covariance, which every covariance-based method takes through `.covariance(..)`, with
  shrinkage and regularization on top:
  - `CovarianceConfig::exponentially_weighted(half_life)`, or
    `exponentially_weighted_decay(λ)` with `λ = 2^(−1/half_life)`, weights the last row most.
    It's pandas' `ewm().cov()`, as in riskfolio-lib and skfolio: a weighted mean and the
    unbiased correction for the weights, so a long half-life gives the sample covariance.
  - `CovarianceConfig::semicovariance()` counts returns below each asset's mean, over `T − 1`,
    as riskfolio-lib does, and `semicovariance_below(threshold)` those below a fixed
    threshold, over `T`, as PyPortfolioOpt does.
  - HRP and HERC still cluster on the returns' correlations. An invalid half-life, decay or
    threshold is `InvalidConfig` when a method uses it, Ledoit-Wolf shrinkage of any of them is
    `NotSupported`, and an asset whose estimated variance is 0, such as one never below the
    threshold, is `ZeroVariance` unless an adjustment gives it one.
- `BlackLitterman::posterior_covariance(&data)`, the posterior covariance of the returns,
  `Σ + τΣ − τΣPᵀ(τPΣPᵀ + Ω)⁻¹PτΣ` (He and Litterman, 1999), as PyPortfolioOpt's `bl_cov` and
  riskfolio-lib's `black_litterman` compute it. It returns a `CovarianceConfig` holding it as a
  given covariance, to pass to a method's `covariance` setter alongside the posterior returns,
  with shrinkage and regularization still available on top. With no views it's `(1 + τ)Σ`. Its
  errors are those of `expected_returns`, and `NonFiniteCovariance` if it overflows.
- `Returns::stats_with(&weights, &covariance)`, the statistics of `Returns::stats` with the
  covariance a `CovarianceConfig` sets, as an allocation method would use it: the volatility,
  the Sharpe ratio's denominator, the diversification ratio and the risk shares come from its
  matrix, while the expected return is still the sample mean and the CVaR historical. With the
  default config it's `Returns::stats` exactly. A variance within `10nε` of the square of the
  positions' volatilities under the covariance, `Σᵢ|wᵢ|σᵢ`, counts as riskless: the rounding a
  covariance matrix's entries carry, the allowance `CovarianceConfig::matrix` gives eigenvalues.

### Fixed

- `InverseVariance` and `InverseVolatility` no longer return weights of 0 or NaN on variances
  near the smallest normal number, about 1e-308. Their inverses summed past `f64::MAX`, so every
  weight was 0, or, smaller, overflowed themselves, which returned `NonFiniteWeight`. Each
  variance is now divided by the smallest first. Found by fuzzing.
- `Returns::stats` counts a portfolio as riskless when its volatility is below `1e-10` of the
  sizes of its positions' largest returns, `Σᵢ|wᵢ| maxₜ|rₜᵢ|`: the rule for a constant asset,
  applied to each position. It was `1e-10` of the portfolio's own largest return, which is the
  same for one asset, but missed positions that cancel to within rounding. On returns near
  1e134, `MinCvar` weights that cancel to returns near 1e116 had a volatility and risk shares
  made of rounding, some of them infinite, and a hedge of an asset that counts as constant had
  risk shares of NaN. Found by fuzzing.
- `Returns::stats` risk contributions sum to 1 when subnormal weights carry the portfolio's
  return. Their products with the returns lose most of their bits, so weights of 1e-322 gave
  shares summing to 0.9995, and a share was multiplied by its weight before being rescaled, so
  one of 1.5e-323 underflowed to 0 and every share was NaN. Each weight is now rescaled first,
  and the shares divided by their sum. Found by fuzzing.
- `Hrp` and `Herc` no longer return weights of 0 on covariances with variances near the smallest
  normal number, about 1e-308: the same overflow as in `InverseVariance` above, in the
  inverse-variance weights they split by within each cluster. Each cluster's smallest variance
  is now divided by each asset's, which keeps every term in (0, 1]. Found by fuzzing, on a
  semicovariance of 0 regularized by 1.4e-308, but a given covariance reached it too. And
  where shrinkage underflows and leaves an asset with a variance of 0, as a shrinkage of 1e-30
  toward an average variance near 1e-300 does, the assets in its cluster with none now split
  its weight, the limit of `1 / σ²`, where `Herc` returned `NonFiniteWeight`.

## [0.3.3] - 2026-11-04

### Added

- `Returns::stats(&weights)`, which returns a `PortfolioStats` of any weights over the data: the
  expected return, the volatility, the Sharpe ratio at a risk-free rate, the diversification
  ratio, each asset's share of the variance, and CVaR at a confidence, the same as
  `Returns::cvar`. They're per period, with the sample mean and covariance, and computed from the
  portfolio's return in each period, scaled by powers of two, so they don't overflow and the
  variance can't round below 0. A volatility below `1e-10` of the portfolio's largest return
  counts as 0, as it does for an asset, and then the ratios and shares are `None`. It returns
  `DimensionMismatch` or `LabelMismatch` for weights that don't fit the data, as `cvar` does, and
  `NonFiniteWeight` for a weight that's NaN or infinite.
- `Weights::clean(cutoff)`, which sets every weight smaller in size than `cutoff` to 0 and
  rescales the rest to sum to 1, so results don't carry weights like 0.0003. Unlike
  PyPortfolioOpt's `clean_weights`, it rescales, so the weights can be passed back as current
  weights; that can move a weight just past its bounds or a turnover cap. It returns
  `InvalidConfig` for a cutoff that's negative or not finite, or one that leaves weights that
  can't be rescaled: it drops them all, or the shorts it keeps outweigh or all but cancel the
  longs. A weight that's NaN or infinite returns `NonFiniteWeight`.

## [0.3.2] - 2026-11-03

### Fixed

- `MinCvar` no longer returns `NotConverged` from about 200 assets. Its linear program started
  every scenario weight at 0, a degenerate start that it didn't leave before the iteration cap.
  It now starts the scenarios where the equal-weight portfolio loses most at their cap, and
  it's faster at every size: 28 ms rather than 0.96 s at 100 assets, and 11 s at 500. Where
  the optimum is unique, the weights are the same. Where several portfolios share the lowest
  CVaR, it can return a different one of them.
- Long-short `MeanVariance::target_return` no longer returns weights that miss the budget at
  extreme scales: one asset with returns near 1e126 and a target near 1e299 got a weight of
  about 8.9e172. The quadratic solver checks its solution against the constraints, and that
  check squared residuals near 1e299, overflowed, and passed. It's now computed without
  overflow, and returns `SingularCovariance` where it still can't be. Found by fuzzing.
- Long-short `MaxSharpe` no longer returns weights when the unnormalized weights sum past
  `f64::MAX`, as a shrinkage of 1.9e-314 on constant assets did. The same overflow made the
  minimum-variance return NaN, which skipped the risk-free rate check, so it returned weights
  where it should have returned `RiskFreeRateTooHigh`; below that rate, they were all zero. Both
  sums are now divided by their largest magnitude first. Found by fuzzing.
- Long-short `MeanVariance` no longer returns weights that miss the budget when one asset's
  variance is vanishingly small next to the others'. A regularization of 3.9e-308 on a
  constant asset left weights summing to about −7.6e75. The quadratic solver's null-space
  basis was accurate only to rounding of 1, so its tiny entry for that asset, near 1e-62, was
  wrong in most of its digits, and converting back to weights multiplied it by about 1e50. It's
  now accurate in its tiny entries, and that input returns the near-riskless asset. Long-short
  `MinVariance` and rebalancing use the same solver. Found by fuzzing.
- `MeanVariance`, `MinVariance`, long-only `MaxSharpe` and `MaxDiversification`, and
  rebalancing now check their solutions against the budget and any target return in the
  original units, and return `SingularCovariance` if they miss.
  Bounded solves were only rescaled to sum to 1, which hid a missed budget, and a target return
  wasn't rechecked: long-only rebalancing to a target of 0 on the input above earned −1e8.
  Long-short, it now meets the target. Long-only, the two constraints are parallel to rounding
  once rescaled, so it returns `SingularCovariance`.
- Long-short `MaxSharpe` no longer misses a fully invested zero-variance portfolio when asset
  volatilities are below about 1e-154. The checks that find one compared norms that
  overflowed, and `∞ > ∞` is false, so on two assets that offset exactly at returns near
  1e-155 it returned weights where it should have returned `RiskFreeRateTooHigh`. They're now
  computed without overflow.

## [0.3.1] - 2026-11-01

### Added

- `wasm32-unknown-unknown` is a tested target. CI builds for it with and without features, and
  runs the unit, integration and reference tests there, so weights match the reference
  implementations on wasm too.

### Fixed

- `Hrp` and `Herc` no longer fail with `NonFiniteCovariance` on returns between about 1e-81
  and 1e-146, where the product of two variances underflows to zero. Correlations are divided
  by each volatility in turn, as the other methods already do, so the weights match the same
  returns at any larger scale. Variances below about 1e-292, `f64::MIN_POSITIVE / f64::EPSILON`,
  still return `NonFiniteCovariance`: below it, covariances between assets are subnormal and
  lose precision, and a cluster's inverse variances can sum past `f64::MAX`.

### Changed

- The code is split into modules: one per method under `methods/`, and `error`, `weights`,
  `covariance`, `bounds` and `returns` for the shared types. `lib.rs` keeps the crate docs,
  the module list and the re-exports. Nothing public moved: every item is still at the crate
  root, and no weights change.
- The crate is `#![forbid(unsafe_code)]`. It had no `unsafe` code before either; now it can't
  gain any.
- The crates.io description lists cutup's allocation methods, where it described a general
  library for dividing resources, and the keywords are `portfolio`, `allocation`,
  `optimization`, `finance` and `quant`.

## [0.3.0] - 2026-10-30

### Added

- `.covariance(..)` on `Hrp` and `Herc`, with the `shrinkage(λ)` and `regularization(ε)`
  shortcuts the other covariance-based methods have. They adjust only the risk split: the
  variances that divide weight between clusters and within them. The hierarchy stays on the
  sample correlations, so `Hrp::cluster_order` and HERC's clusters don't change. Results
  match riskfolio-lib's `HCPortfolio` with `method_cov="shrunk"` and `leaf_order=False`, and
  the reference tests have 35 new cases for them.
- `Returns::from_prices_flat` and `Returns::new_flat`, which take one flat, row-major slice
  and the number of assets, such as a JavaScript `Float64Array`.
- A `nalgebra` feature, off by default, with `Returns::from_prices_matrix` and
  `Returns::from_matrix` for `DMatrix` input and `From<Weights> for DVector<f64>`. It tracks
  the nalgebra version cutup depends on.
- `CutupError::RaggedRows`, for rows of different lengths, or flat input whose length isn't
  a multiple of the number of assets.
- Asset labels. `Returns::labeled([..])` names the assets, for example with their tickers,
  and `Returns::labels` returns them; without labels, each asset's label is its column, `"0"`,
  `"1"`, and so on. `Weights` carries them, with `weight(label)`, `weights[label]`, `labels()`
  and `labeled()`, which iterates over `(label, weight)` pairs. `iter()`, indexing by column
  and `as_slice()` are unchanged.
- Settings can name assets by label. `View::absolute` and `View::relative` take an `Asset`, a
  column or a label, and `WeightBounds::asset(asset, lower, upper)` bounds one asset. Every
  setting with a value per asset takes `PerAsset` values: in column order, as before, or
  pairs of an asset and its value, as an array, a `Vec`, a slice, a `HashMap` or a
  `BTreeMap`, or `Weights`, by their labels, so last period's weights can be the current
  weights even if the assets change order. That's `WeightBounds::per_asset`, `BlackLitterman::new`'s market weights,
  `View::portfolio`, `current_weights`, `expected_returns`, `risk_budgets` and
  `transaction_costs_per_asset`. Pairs must give every asset a value, except current weights
  and view portfolios, where an asset left out is 0.
- `CutupError::UnknownAsset`, with the `Asset` as given, for a label that isn't in the data
  or a column out of range, and `CutupError::DuplicateAsset { column, asset }`, for a label repeated in
  `labeled`, an asset given twice, or a relative view of an asset against itself. `Asset`
  has `label()` and `column()`, and displays as its label or as `column 3`.
- `CutupError::InvalidAssetValue { field, column, asset, value }`, for one asset's value out
  of range in a per-asset setting: an asset's bound, a market weight, view portfolio weight,
  current weight, expected return, risk budget or per-asset transaction cost. Settings that
  aren't per asset, including uniform bounds and costs, still return `InvalidConfig`.
- `Display` for `Weights`: a table of each asset's label and weight, with 4 decimals or the
  precision given, as in `{weights:.2}`.
- `IntoIterator` for `Weights` by value, yielding each weight in column order.
- `Debug`, `Clone` and `PartialEq` for `Returns`, and `Hash` for `Linkage`. A test checks
  that every public type is `Send + Sync`.
- `CutupError::LabelMismatch`, which `Returns::cvar` returns for weights labeled with other
  assets than the data, or in another order. Weights labeled by column, such as
  `Weights::from(vec)`, are still taken in column order.

### Removed

- The API deprecated in 0.2.8: every `PortfolioAllocator::*_allocation*` method,
  `PortfolioAllocator::hrp_cluster_order`, `run_portfolio_allocation`, and the config
  structs only they took: `MeanVarianceConfig`, `MeanVarianceObjective`,
  `MaxSharpeConfig`, `RiskParityConfig`, `HrpConfig` and `HercConfig`. Use
  `Returns::allocate` with the method values, and `Hrp::cluster_order`;
  [`docs/UPGRADING.md`](https://github.com/thinkjrs/cutup/blob/main/docs/UPGRADING.md),
  the README's "Upgrading from 0.2" section until 1.0.0, maps each one to its replacement.
- `Weights::to_hashmap`, left over from when methods returned a `HashMap`. Use
  `weights.iter().copied().enumerate().collect::<HashMap<_, _>>()`, or `as_slice()`.

### Changed

- `PortfolioAllocator` is now `Returns`: it holds the returns and their covariance, and the
  methods are values passed to `Returns::allocate`. The returns constructor is
  `Returns::new`. `Allocation::allocate` takes `&Returns`.
- `Returns::from_prices` and `Returns::new` take rows, `&[R]` for any
  `R: AsRef<[f64]>`, such as `&[[f64; N]]` or `&[Vec<f64>]`, instead of a nalgebra `DMatrix`,
  so nalgebra is no longer part of cutup's public API without the `nalgebra` feature.
- `CovarianceConfig`'s setters are `shrinkage(λ)` and `regularization(ε)`, without `with_`,
  like every other setter. Its fields are private: set them through the setters, and read
  them with the new `lambda()` and `epsilon()`, which return the λ and ε set, or `None`.
- The minimum supported Rust version is 1.85, up from 1.78, and the crate is on edition 2024.
  CI tests on 1.85 rather than 1.78. A crate's edition doesn't affect the crates that depend
  on it.
- `Hrp` and `Herc` are no longer `Copy` or `Eq`, since they now hold a `CovarianceConfig`.
  They're still `Debug`, `Clone`, `PartialEq` and `Default`; clone one to reuse it.
- `InverseVolatility` and `InverseVariance` are no longer `#[non_exhaustive]`, so they can be
  written as plain `InverseVolatility` and `InverseVariance`, as `EqualWeight` can.
  `default()` still works.
- The per-asset setters take `impl Into<PerAsset>` instead of `impl Into<Vec<f64>>`. Every
  type of `f64`s that converted into a `Vec<f64>` still works: arrays, `Vec`s, slices,
  `Box<[f64]>`, `VecDeque<f64>` and `Cow<[f64]>`. `WeightBounds::per_asset` took `Vec<f64>`s,
  so a bare `.collect()` passed to it no longer infers its type; collect into a `Vec<f64>`.
- A `View` on an asset column out of range returns `CutupError::UnknownAsset`, and a relative
  view of an asset against itself `CutupError::DuplicateAsset`, instead of
  `CutupError::InvalidConfig` with the field `view_asset`.
- Errors name assets by label as well as column, so their payloads can stay fixed through
  1.x. `ZeroVariance` and `NonFiniteWeight` are `{ column, asset }`, with `asset` the label,
  instead of `{ asset }` with the column, and their messages give both, or only the column
  for data without labels. A per-asset value out of range is an `InvalidAssetValue` rather
  than an `InvalidConfig`.
- `CutupError::DimensionMismatch` has a `field` naming the setting, or `weights` or `labels`,
  and its message names it.
- `Weights` compare their labels as well as their values, so weights from labeled data
  aren't equal to `Weights::from(vec)` with the same values, which are labeled by column.

### Deprecated

- `PortfolioAllocator`, now an alias for `Returns`, and `Returns::from_returns`, the old name
  of `Returns::new`. Both still compile, with a warning, and are removed in 1.0.0.

## [0.2.8] - 2026-10-29

### Added

- `MinCvar`, the long-only portfolio with the lowest conditional value at risk (expected
  shortfall) over the historical return scenarios, at a confidence of 0.95 by default, with
  `.bounds(..)` and `.target_return(..)`. It's solved exactly as the dual of the
  Rockafellar-Uryasev linear program, which has a row per asset rather than per scenario.
  `PortfolioAllocator::cvar` measures any portfolio's CVaR.
- `MeanVariance::target_return(..)` takes `.max_turnover(..)`: the lowest variance at the
  target return within the turnover cap, long-only, within bounds or long-short.
  `CutupError::InfeasibleTurnover` reports the least turnover that reaches the target, from
  a linear program. `.turnover_penalty(..)` and `.transaction_costs(..)` with a target
  return still return `CutupError::NotSupported`: both are in the units of the returns, and
  the objective is a variance.
- An internal linear program solver, `src/lp.rs`: a two-phase revised simplex method with
  bounded variables, taking the most improving variable and falling back to Bland's rule
  when degenerate pivots stall it. It's checked against `scipy.optimize.linprog` on 70
  random problems (`reference/lp.py`, run in CI), and by a property test that every optimum
  satisfies the optimality conditions.
- Min CVaR reference cases on every dataset, against `linprog` on the primal program and
  cross-checked against PyPortfolioOpt and riskfolio-lib, and property tests: the optimum
  beats every long-only portfolio tried, meets its bounds and target, and doesn't depend on
  the order of scenarios or assets.
- `Hrp::cluster_order`, the order HRP puts the assets in, replacing
  `PortfolioAllocator::hrp_cluster_order`.
- An "Upgrading from the method API" table in the README, from each deprecated method and
  config setting to its replacement.
- Target-return rebalancing reference cases, with the target as a second equality in the
  support enumeration and the least turnover from `linprog`, cross-checked against
  PyPortfolioOpt, and a property test that a capped target return meets its target within
  the cap.

### Changed

- A long-only target return within rounding of the lowest or highest return the bounds
  allow, just inside the range, is now treated as that end, as one just outside it already
  was, and in a range narrower than rounding, to the nearer end. Only a sliver of portfolios
  next to the end reaches such a target, and the solvers resolve it no better than rounding.
- A turnover cap that the solver's arithmetic breaks down short of, on extreme inputs,
  returns `CutupError::NotConverged`, as documented, rather than an error such as
  `NonFiniteCovariance` from the breakdown.
- The method docs, with each method's algorithm, errors and examples, are on the method
  values, such as `MinVariance` and `Hrp`, rather than on the deprecated methods.
- The reference, integration and unit tests run through `allocate`. A property test checks
  that each deprecated method, which now builds a method value from its config, returns
  what that value returns when built with its own setters, defaults included.

### Deprecated

- Every `PortfolioAllocator::*_allocation*` method, `PortfolioAllocator::hrp_cluster_order`
  and `run_portfolio_allocation`, with the config structs only they take:
  `MeanVarianceConfig`, `MeanVarianceObjective`, `MaxSharpeConfig`, `RiskParityConfig`,
  `HrpConfig` and `HercConfig`. Use `PortfolioAllocator::allocate` with the method values
  instead. Each deprecation note names the replacement, and each method still returns
  exactly what its replacement does. They'll be removed in 0.3.0. `CovarianceConfig` and
  `WeightBounds` stay, since the method values take them.

## [0.2.7] - 2026-10-28

### Added

- The `Allocation` trait and `PortfolioAllocator::allocate`, one entry point for every
  method. Each method is a value built from `default()` and chained settings:
  `EqualWeight`, `InverseVolatility`, `InverseVariance`, `MinVariance`, `MeanVariance`,
  `MaxSharpe`, `MaxDiversification`, `RiskParity`, `Hrp` and `Herc`, as in
  `allocator.allocate(&MinVariance::default().bounds(WeightBounds::uniform(0.0, 0.3)))`.
  `MinVariance`, `MeanVariance` and `MaxSharpe` are long-only unless `.allow_short()` is
  called. `MeanVariance` has no default, since a sensible risk aversion depends on the
  period of the returns: start from `MeanVariance::risk_aversion` or
  `MeanVariance::target_return`. Expected returns and risk budgets take plain `Vec<f64>`s or
  arrays. Each value gives exactly the weights of the `PortfolioAllocator` method it wraps,
  and those methods are unchanged. `Allocation` is implemented for `&A` and `Box<A>`, so a
  `Vec<Box<dyn Allocation>>` runs without `.as_ref()`.
- `From<Vec<f64>> for Weights`, so you can implement `Allocation` for methods of your own.
  `allocate` checks there's one weight per asset (`CutupError::DimensionMismatch`
  otherwise) and that each is finite (the new `CutupError::NonFiniteWeight` otherwise).
- The `basic` and `compare` examples use `allocate`.
- A property test that every method value gives the same weights or error as the method it
  wraps, including through the `shrinkage` and `regularization` shortcuts, and integration
  tests that mix methods, including one defined outside the crate, in a
  `Vec<Box<dyn Allocation>>`, and that `allocate` rejects malformed weights.
- Black-Litterman expected returns: `BlackLitterman::new(market_weights, delta)` gives the
  market-implied prior `π = δΣw_mkt + r_f` (`prior_returns`), and `expected_returns` blends
  it with views, `π + τΣPᵀ(τPΣPᵀ + Ω)⁻¹(Q − Pπ)`. Views are `View::absolute`,
  `View::relative` and `View::portfolio`. Each view's variance defaults to `τpᵀΣp` (He and
  Litterman), or is set with `.variance(ω)`, or as an Idzorek confidence from 0 to 1 with
  `.confidence(c)`. `τ` defaults to 0.05, and the covariance takes the same shrinkage and
  regularization setters as the allocation methods. Market capitalizations are normalized
  to weights. The result is a `Vec<f64>` for `MeanVariance` or `MaxSharpe`.
- Rebalancing from current weights, on `MinVariance` and on `MeanVariance` with a risk
  aversion: `.current_weights(w₀)` with `.max_turnover(T)`, capping `Σ|wᵢ − w₀ᵢ|` at `T`, and
  `.turnover_penalty(κ)`, adding `κ‖w − w₀‖²`. `MeanVariance` also takes
  `.transaction_costs(c)` and `.transaction_costs_per_asset([..])`, maximizing the expected
  return net of `Σcᵢ|wᵢ − w₀ᵢ|`. Min variance doesn't take costs, which are in units of
  return; mean-variance with zero expected returns gives min variance with costs. All work
  long-only, within bounds, or long-short. The active-set solver now cuts each weight's
  range at its current weight, where costs make the objective kinked, so the results are
  exact; a cap is solved through its multiplier, a cost added to every asset, found by
  bisection.
- `CutupError::MissingCurrentWeights`, `CutupError::InfeasibleTurnover` for a cap below the
  turnover needed to move the current weights into the bounds, and
  `CutupError::NotSupported`, returned for trading settings with a target return.
- Rebalancing reference cases, from support enumeration over five states per asset and
  cross-checked against PyPortfolioOpt on cvxpy to 1e-6, and property tests: rebalanced
  weights satisfy the KKT conditions with costs, caps hold and bind, settings that cost
  nothing change nothing, and higher costs never trade more.
- `CutupError::DegenerateViews`, returned when certain views repeat or contradict each
  other, or nearly do, or when a view with the default variance or a confidence is on a
  portfolio with no variance, which would make it certain.
- Black-Litterman reference cases against PyPortfolioOpt's `BlackLittermanModel`, to 1e-15,
  and property tests: mean-variance on the implied returns, at the same risk aversion,
  recovers the market weights, and certain views hold exactly.

## [0.2.6] - 2026-10-27

### Added

- Per-asset weight bounds for long-only min variance and mean-variance:
  `PortfolioAllocator::long_only_min_variance_allocation_with_bounds` and
  `PortfolioAllocator::long_only_mean_variance_allocation_with_bounds`, taking a
  `WeightBounds` built with `WeightBounds::uniform` or `WeightBounds::per_asset`. Each
  asset's weight stays between its floor and its cap; `f64::INFINITY` means no cap. The
  active-set solver now holds each variable at its lower bound, its upper bound, or
  between them, so the results are exact, as without bounds.
- `CutupError::InfeasibleBounds`, returned when the floors sum to more than 1 or the caps
  to less, by more than `1e-12`. Bounds within that of the budget, such as ten caps of 0.1,
  are rescaled to sum to 1, which moves each by at most `1e-12` of itself.
- Reference cases with bounds, against support enumeration over each asset at its floor,
  at its cap, or free, and cross-checked against PyPortfolioOpt. Property tests: bounded
  weights satisfy the KKT conditions for min variance and both mean-variance objectives,
  tightening a cap never lowers the variance, and bounds that never bind change nothing.

### Changed

- `CutupError::TargetReturnOutOfRange` reports the lowest and highest return reachable
  within the bounds. Without bounds those are still the lowest and highest expected return
  of any asset.
- The sum-to-one property test checks long-only methods to `1e-12`. Only the long-short
  methods, whose weights can be in the thousands, are checked relative to their largest
  position.

### Fixed

- The `compare` example's method column fits its longest label, so every row's weights line
  up.

## [0.2.5] - 2026-10-27

### Added

- `PortfolioAllocator::long_only_mean_variance_allocation`: mean-variance with no short
  positions, for a risk aversion or a target return, taking the same `MeanVarianceConfig`
  as `mean_variance_allocation`. Solved exactly by the active-set method behind long-only
  min variance. A risk aversion always has an optimum, even on a singular covariance.
- `CutupError::TargetReturnOutOfRange`, returned when a long-only target return is below
  the lowest or above the highest expected return of any asset.
- Reference cases against support enumeration, now shared with long-only min variance, and
  property tests: the weights satisfy the KKT conditions for both objectives, and match
  unconstrained mean-variance when it has no short positions.
- `PortfolioAllocator::long_only_max_sharpe_allocation`: the maximum Sharpe ratio portfolio
  with no short positions, taking the same `MaxSharpeConfig` as `max_sharpe_allocation`.
  Solved exactly by the active-set method, after the change of variables that makes it a
  convex quadratic program. It exists whenever some asset's expected return is above the
  risk-free rate, even where the unconstrained maximum doesn't.
- `CutupError::NoPositiveExcessReturn`, returned when no asset's expected return is above
  the risk-free rate, so no long-only portfolio has a positive Sharpe ratio.
- Reference cases for long-only max Sharpe against support enumeration, with unbounded
  cases decided by linear programming, and property tests: the weights satisfy the KKT
  conditions and have the highest Sharpe ratio of any long-only method.
- `PortfolioAllocator::max_diversification_allocation` and
  `max_diversification_allocation_with_config`: the maximum diversification portfolio
  (Choueifaty and Coignard, 2008), which maximizes the ratio of weighted average volatility
  to portfolio volatility, with optional covariance adjustments. Long-only by definition,
  and solved like long-only max Sharpe on the correlation matrix, so assets whose
  volatilities differ by many orders of magnitude stay accurate. Returns
  `SingularCovariance` when some long-only portfolio has no variance.
- Reference cases for max diversification against the same support enumeration, including
  a dataset with volatilities eight orders of magnitude apart, and property tests: the
  weights satisfy the KKT conditions, have the highest diversification ratio of any
  long-only method, and don't depend on column order, return scale or any one asset's
  units.
- Reference cases on a dataset with volatilities eight orders of magnitude apart for every
  covariance-based method, with the Python references also working in correlation units,
  and property tests: rescaling one asset's returns only rescales its weight in max
  diversification, risk parity and long-only max Sharpe, and risk parity has no answer on a
  rank-one covariance exactly when max diversification has none.

### Changed

- On a singular covariance, min variance, mean-variance and max Sharpe return the
  minimum-norm optimum in correlation units `diag(σ)w` instead of in the weights, so which
  of the tied portfolios is returned doesn't depend on each asset's units. Weights on
  singular covariances can differ from 0.2.4's.

### Fixed

- Min variance, mean-variance, max Sharpe, their long-only versions and risk parity work in
  correlation units, so assets whose volatilities are many orders of magnitude apart stay
  accurate. At a gap of about 1e8, they gave wrong weights, or returned `SingularCovariance`,
  `Unbounded` or `RiskFreeRateTooHigh` where an answer exists. Singular cutoffs use the
  correlation matrix, so they don't depend on units either.
- Max Sharpe's tolerance for a risk-free rate at the minimum variance return is relative to
  that portfolio's terms `wᵢμᵢ`, which don't depend on units, instead of the largest expected
  return.
- Risk parity checks its result against max diversification's null-space cutoff before
  returning, so rounding on a covariance with a zero-variance long-only portfolio can't
  give weights instead of `SingularCovariance`.

## [0.2.4] - 2026-10-26

### Added

- `PortfolioAllocator::long_only_min_variance_allocation` and
  `long_only_min_variance_allocation_with_config`: the minimum variance portfolio with no
  short positions, with optional covariance adjustments. Solved exactly by a primal
  active-set method, written for cutup so it adds no dependencies.
- Reference cases against support enumeration, and property tests: the weights satisfy the
  KKT conditions and have the lowest variance of any long-only method.

### Fixed

- Min variance, mean-variance and max Sharpe could return `SingularCovariance`, or slightly
  inaccurate weights, on valid input: a heavily shrunk covariance, or a rank-deficient one
  from fewer observations than assets. nalgebra's SVD can return factors that don't
  reconstruct the matrix, by up to 1e-2. cutup no longer uses it. Equality-constrained
  problems are solved by the null-space method, with the reduced system and max Sharpe's
  covariance decomposed by Jacobi rotations, which reconstruct it to within rounding. Results are
  unchanged up to rounding, including the minimum-norm weights on a singular covariance.

## [0.2.3] - 2026-10-23

### Added

- `PortfolioAllocator::risk_parity_allocation` and `risk_parity_allocation_with_config` with
  `RiskParityConfig`: the long-only portfolio where every asset contributes the same share
  of variance, or a share set by risk budgets, with optional covariance adjustments. Solved
  with Newton's method (Spinu, 2013); returns `SingularCovariance` when a long-only
  portfolio has zero variance, where no solution exists.
- `CutupError::NotConverged`, returned when an iterative solver stops before reaching a
  solution that exists, which risk parity does only for budgets more than about 10¹⁴ apart.
- `PortfolioAllocator::herc_allocation` and `herc_allocation_with_config` with
  `HercConfig`: Hierarchical Equal Risk Contribution (Raffinot, 2017) as riskfolio-lib
  implements it, with any linkage, and the number of clusters either fixed or chosen by
  the two-difference gap statistic. Results match riskfolio-lib up to floating-point
  rounding and don't depend on column order, except where merges tie at the cut.
- Reference cases for both, against coordinate descent and riskfolio-lib, and property
  tests: risk parity meets its budgets, HERC ignores column order, and both are long-only
  and ignore return scale.

## [0.2.2] - 2026-10-22

### Added

- `PortfolioAllocator::max_sharpe_allocation` with `MaxSharpeConfig`: the unconstrained
  maximum Sharpe ratio (tangency) portfolio for a risk-free rate, with optional expected
  returns and covariance adjustments. On a singular covariance it returns the
  minimum-norm optimum, or decides from Σ's null space whether the Sharpe ratio is unbounded
  or the risk-free rate is too high.
- `CutupError::RiskFreeRateTooHigh`, returned when the risk-free rate is at or above the
  minimum variance portfolio's return, where no maximum exists.
- HRP linkage choice: `HrpConfig` with `Linkage::{Single, Complete, Average, Ward}`, and
  `PortfolioAllocator::hrp_allocation_with_config`. Every linkage follows SciPy's
  `linkage` algorithm and tie-breaking rule step for step, so results match
  PyPortfolioOpt's `HRPOpt` up to floating-point rounding.
- `PortfolioAllocator::hrp_cluster_order`, the order HRP puts the assets in.
- Property tests (`tests/properties.rs`) checking invariants on random returns: weights
  sum to 1, long-only methods never short, minimum variance has the lowest variance,
  results don't depend on column order or return scale, mean-variance meets its objective,
  and max Sharpe has the highest Sharpe ratio.
- `examples/compare.rs`, running every method on the same data, and a table in the README
  for choosing a method.

### Changed

- HRP's clustering moved into a private `cluster` module. Results are unchanged.

### Documented

- HRP, like the original algorithm and `HRPOpt`, can depend on the order of the input
  columns: reordering them can move where the recursive bisection splits. Found by the new
  property tests.

## [0.2.1] - 2026-10-22

### Added

- `PortfolioAllocator::inverse_volatility_allocation`: weights proportional to `1 / σᵢ`.
- `PortfolioAllocator::inverse_variance_allocation`: weights proportional to `1 / σᵢ²`.
- Integration tests that check every allocation method against independent Python
  reference implementations (NumPy closed forms, PyPortfolioOpt for HRP) on fixed
  datasets, including singular and ill-conditioned ones. See `reference/README.md`.

## [0.2.0] - 2026-10-22

0.2.0 fixes how every covariance-based method computed its weights, and
changes the API so that bad input returns an error instead of a meaningless
result. **Expect different weights from every method except equal weight**, and
see [Migrating from 0.1.x](#migrating-from-01x) below.

### Fixed

- **Covariance is computed from returns, not prices.** 0.1.x took the
  covariance of raw price levels, so assets with large prices dominated it and
  minimum variance and HRP weights were wrong. Prices are now converted to
  simple returns (`p_t / p_{t-1} - 1`, as in `pandas.DataFrame.pct_change`)
  first.
- **HRP clusters assets.** 0.1.x bisected assets in column order, so its result
  depended on how the input columns were arranged. HRP now runs the López de
  Prado (2016) algorithm: single-linkage clustering on correlation distance,
  then recursive bisection by inverse-variance cluster risk. Results match
  PyPortfolioOpt's `HRPOpt` up to floating-point rounding.
- **Shrinkage targets the average variance.** `λ·I` became `λ·μ·I` with
  `μ = trace(Σ) / n`, so shrinkage behaves the same at any scale of returns.
  At typical return variances (around 1e-4), the old target overwhelmed Σ even
  at small λ.
- **Singular covariance matrices give a true minimum.** With no more rows of
  returns than assets, or with perfectly collinear assets, minimum variance
  and mean-variance used to invert a singular matrix and return arbitrary
  weights. They now solve the constrained problem exactly, or return an error
  when it has no solution.
- Minimum variance no longer panics when the covariance can't be inverted.

### Added

- `PortfolioAllocator::from_prices` and `PortfolioAllocator::from_returns`
  constructors, which validate their input.
- `CutupError`, returned for empty input, too few rows, NaN or infinite values,
  non-positive prices, zero-variance assets, out-of-range configuration, and
  problems with no solution.
- `Weights`, an ordered result type: one weight per asset, in column order.
- `PortfolioAllocator::mean_variance_allocation` with `MeanVarianceConfig`: the
  Markowitz portfolio for a risk aversion or a target return, using expected
  returns (the sample mean by default).
- `CovarianceConfig`, with `with_shrinkage` and `with_regularization` builders.

### Changed

- `mvo_allocation` is renamed `min_variance_allocation`, and
  `mvo_allocation_with_config` is renamed
  `min_variance_allocation_with_config`. The method always computed the
  global minimum variance portfolio and never used expected returns. "Mean-variance"
  now refers to `mean_variance_allocation`.
- `MvoConfig` is renamed `CovarianceConfig`. It is `#[non_exhaustive]`, so it's
  built with `CovarianceConfig::default().with_shrinkage(..)` rather than a
  struct literal.
- Allocation methods return `Weights` instead of `HashMap<usize, f64>`.
- Constructors, `min_variance_allocation*`, `mean_variance_allocation`,
  `hrp_allocation` and `run_portfolio_allocation` return `Result`.
  `ew_allocation` can't fail and returns `Weights` directly.
- The demo binary moved to `examples/basic.rs`, so `cargo install cutup` no
  longer installs it.

### Removed

- `PortfolioAllocator::new`. Use `PortfolioAllocator::from_prices`, which
  returns a `Result`.
- `mvo_allocation`, `mvo_allocation_with_config` and `MvoConfig` (see Changed).

### Migrating from 0.1.x

```rust
// 0.1.x
let allocator = PortfolioAllocator::new(prices);
let weights = allocator.mvo_allocation_with_config(&MvoConfig {
    regularization: Some(1e-6),
    shrinkage: Some(0.1),
});
let first = weights[&0];

// 0.2.0
let allocator = PortfolioAllocator::from_prices(prices)?;
let config = CovarianceConfig::default()
    .with_regularization(1e-6)
    .with_shrinkage(0.1);
let weights = allocator.min_variance_allocation_with_config(&config)?;
let first = weights[0];
```

- Replace `PortfolioAllocator::new(prices)` with
  `PortfolioAllocator::from_prices(prices)?`.
- Replace `mvo_allocation` with `min_variance_allocation`, and add `?` to the
  allocation calls that now return `Result`.
- Read weights by position (`weights[i]`, `weights.get(i)`, `weights.iter()`),
  or call `weights.to_hashmap()` to keep the old `HashMap<usize, f64>` shape.
- Re-check any stored or expected weights: minimum variance, HRP and shrinkage
  results all change with the fixes above.
- Regularization is still an absolute ε added to the diagonal, so scale it to
  your returns' variances.

## [0.1.4] and earlier

Initial releases. See the [tags](https://github.com/thinkjrs/cutup/tags).

[Unreleased]: https://github.com/thinkjrs/cutup/compare/1.1.1...HEAD
[1.1.1]: https://github.com/thinkjrs/cutup/compare/1.1.0...1.1.1
[1.1.0]: https://github.com/thinkjrs/cutup/compare/1.0.5...1.1.0
[1.0.5]: https://github.com/thinkjrs/cutup/compare/1.0.4...1.0.5
[1.0.4]: https://github.com/thinkjrs/cutup/compare/1.0.3...1.0.4
[1.0.3]: https://github.com/thinkjrs/cutup/compare/1.0.2...1.0.3
[1.0.2]: https://github.com/thinkjrs/cutup/compare/1.0.1...1.0.2
[1.0.1]: https://github.com/thinkjrs/cutup/compare/1.0.0...1.0.1
[1.0.0]: https://github.com/thinkjrs/cutup/compare/0.3.13...1.0.0
[0.3.13]: https://github.com/thinkjrs/cutup/compare/0.3.12...0.3.13
[0.3.12]: https://github.com/thinkjrs/cutup/compare/0.3.11...0.3.12
[0.3.11]: https://github.com/thinkjrs/cutup/compare/0.3.10...0.3.11
[0.3.10]: https://github.com/thinkjrs/cutup/compare/0.3.9...0.3.10
[0.3.9]: https://github.com/thinkjrs/cutup/compare/0.3.8...0.3.9
[0.3.8]: https://github.com/thinkjrs/cutup/compare/0.3.7...0.3.8
[0.3.7]: https://github.com/thinkjrs/cutup/compare/0.3.6...0.3.7
[0.3.6]: https://github.com/thinkjrs/cutup/compare/0.3.5...0.3.6
[0.3.5]: https://github.com/thinkjrs/cutup/compare/0.3.4...0.3.5
[0.3.4]: https://github.com/thinkjrs/cutup/compare/0.3.3...0.3.4
[0.3.3]: https://github.com/thinkjrs/cutup/compare/0.3.2...0.3.3
[0.3.2]: https://github.com/thinkjrs/cutup/compare/0.3.1...0.3.2
[0.3.1]: https://github.com/thinkjrs/cutup/compare/0.3.0...0.3.1
[0.3.0]: https://github.com/thinkjrs/cutup/compare/0.2.8...0.3.0
[0.2.8]: https://github.com/thinkjrs/cutup/compare/0.2.7...0.2.8
[0.2.7]: https://github.com/thinkjrs/cutup/compare/0.2.6...0.2.7
[0.2.6]: https://github.com/thinkjrs/cutup/compare/0.2.5...0.2.6
[0.2.5]: https://github.com/thinkjrs/cutup/compare/0.2.4...0.2.5
[0.2.4]: https://github.com/thinkjrs/cutup/compare/0.2.3...0.2.4
[0.2.3]: https://github.com/thinkjrs/cutup/compare/0.2.2...0.2.3
[0.2.2]: https://github.com/thinkjrs/cutup/compare/0.2.1...0.2.2
[0.2.1]: https://github.com/thinkjrs/cutup/compare/0.2.0...0.2.1
[0.2.0]: https://github.com/thinkjrs/cutup/compare/0.1.4...0.2.0
[0.1.4]: https://github.com/thinkjrs/cutup/releases/tag/0.1.4
