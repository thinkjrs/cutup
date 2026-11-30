# cutup roadmap: 1.0 to 2.0

Status: agreed · Last updated: 2026-11-30 · Current release: 1.0.0

This plans cutup from 1.0.0 to 2.0.0. It has three goals, in the order adoption needs them:

1. **Reach.** A Python package, a JavaScript package, a C library, a command-line tool and a
   service; a docs site; apps that run as they are; and benchmarks on the machines firms
   actually use.
2. **Parity, then more.** Every feature the major allocation libraries share, checked against
   them, and what they can't offer: exact optima with certificates, the same bits on every
   platform, one engine in every language, and scale through factor structure.
3. **The engineering under both.** A composable solver core, faster numerics, refactoring and
   testing, so that breadth doesn't cost the quality 1.0 has.

[`ROADMAP-1.0.md`](ROADMAP-1.0.md) is the plan from 0.3.0 to 1.0.0, with what each release
shipped. As there, each release here gets an "As built" section when it ships.

## Where 1.0 stands

### Strengths

- **Exact solvers and one dependency.** A hand-written active-set QP solver and a bounded
  simplex return exact optima, to rounding, for every variance-based and polyhedral method.
  The only dependency is nalgebra.
- **Verified.** Fixtures from PyPortfolioOpt 1.6.0, Riskfolio-Lib 7.4.0, SciPy's HiGHS,
  scikit-learn, pandas and closed forms, checked for drift in CI. 640 unit tests, 202
  doctests, 59 property tests run at 50,000 cases before each release, 98.7% line coverage,
  98.5% of viable mutants caught, four fuzz targets, and a semver check on every PR.
- **Fast on small and medium problems.** Microseconds at 10 assets and milliseconds at 100
  for most methods.
- **Portable.** It builds for wasm. The campaign app runs the same engine on Vercel and in the
  browser.
- **Stable interfaces.** The 1.0 API, a documented JSON format through serde, and TypeScript
  types through ts-rs.
- **Domain-neutral.** An asset is any return series: an ad platform, a forecasting model, a
  data source.

### Gaps

- **Reach.** Rust only: no Python or npm package, no C ABI, no CLI or service. The docs are
  docs.rs and the README. There are eight `cargo run` examples and one sample app. The
  benchmarks come from one laptop, under whatever load it had.
- **Breadth.**
  - Risk measures: variance, CVaR, MAD and the mean shortfall below a threshold, and CDaR.
    No exact semivariance, worst realization, Gini mean difference, ulcer index, entropic
    measure (EVaR, EDaR) or higher moment.
  - Objectives: the best ratio is the Sharpe ratio alone, and risk parity is for variance
    alone. No other measure has a utility, a ratio or a cap.
  - Constraints: bounds and groups on five methods (`MinVariance`, `MeanVariance`, `MinCvar`,
    `MinMad`, `MinCdar`), turnover on two and costs on one. No general linear constraints,
    leverage, neutrality, tracking error or cardinality.
  - Estimators: no OAS, single-factor Ledoit-Wolf, factor model, denoising, Gerber
    statistic, graphical lasso, robust covariance or entropy pooling.
  - Hierarchical: HRP and HERC on Pearson correlations and variance only. No NCO, Schur
    complementary allocation, other codependence or other measure.
  - Workflow: weights over rolling windows, but no out-of-sample evaluation,
    cross-validation, discrete allocation or resampling.
- **Scale.**
  - The QP solver steps with a pseudo-inverse from an eigendecomposition: exact on singular
    problems, but O(n³) at each change of the active set. `MinVariance` takes 0.45 s at 500
    assets, and 1,000 isn't timed.
  - The simplex is dense: `MinCvar` and `MinMad` take 1.9 to 2.4 s at 500 assets.
  - The eigensolver is Jacobi, starting from nalgebra's eigenvectors, because nalgebra's own
    decompositions can be off by 1e-3.
  - Nothing uses factor structure or a second thread.
- **Enterprise.** CI runs Linux x86_64 and wasm, never Windows, macOS or arm64. No SBOM,
  signed artifacts or provenance. No limits or cancellation for untrusted input. No
  written determinism guarantee, and results already differ in the last bits between Linux,
  macOS and wasm. One maintainer.

## The landscape

Checked on 2026-11-30 from each project's README, docs and package index ([sources](#sources)).
It moves: skfolio shipped eight releases in the three days before. Re-check it every quarter.

| Library | Latest | Language | Licence | Solver | Known for |
| --- | --- | --- | --- | --- | --- |
| PyPortfolioOpt | 1.6.0, 2026-02-26 | Python | MIT | cvxpy | The most used. Mean-variance, Black-Litterman, HRP, the critical line algorithm, discrete allocation. Almost fifteen months passed between its last two releases. |
| Riskfolio-Lib | 7.4.1, 2026-11-04 | Python | BSD-3 | cvxpy: Clarabel by default, MOSEK recommended for the exponential- and power-cone measures | The widest catalog of risk measures: 26 in mean-risk, 22 in risk parity, about 34 in HRP, HERC and NCO. Worst-case mean-variance, OWA, Excel reports. |
| skfolio | 1.15.7, 2026-11-29 | Python | BSD-3 | cvxpy with Clarabel; SCIP, Gurobi or MOSEK for cardinality | scikit-learn's API. Priors (entropy and opinion pooling, factor models, vine copulas), walk-forward and combinatorial purged cross-validation. |
| cvxportfolio | 1.5.1, 2025-07-06 | Python | GPL-3.0 | cvxpy | Single- and multi-period optimization in a market simulator, with spread, impact and borrow costs. |
| Finalytics | 1.0.0, November 2026 | Rust, with Python and npm (wasm) packages | MIT or Apache-2.0 | Clarabel, from its manifest | The nearest to cutup. 15 methods, robust and resampled mean-variance, factor models, backtests, accounting, attribution, HTML reports, and a docs site that runs examples in the browser. |
| PortfolioOptimisers.jl | 0.34.23, November 2026 | Julia | EUPL-1.2 | JuMP with Clarabel and HiGHS | Over 50 risk measures, Schur and NCO, entropy pooling, cross-validation. |
| MATLAB Financial Toolbox | R2026b | MATLAB | commercial | MathWorks' solvers, MINLP for cardinality | Conditional (semicontinuous) bounds, cardinality, buy and sell turnover and costs, tracking error, a backtest engine. Common on bank desks. |
| PortfolioAnalytics | 2.1.2, 2026-04-10 | R | GPL-3 | ROI, CVXR, DEoptim, random portfolios | A general framework of constraints and objectives, including non-convex ones by global search. |

The other Rust crates are small: rust-portfolio-opt (a PyPortfolioOpt port, 0.2.0), ledge (a
factor-structured QP kernel, 0.2.0) and riskparity (last released in 2023). cutup had 468
downloads in the last 90 days, and 3,985 in all.

What follows from it:

- **Python has the users.** Every library people use day to day is Python on cvxpy. A
  first-class Python package does more for adoption than any one method.
- **The bar for breadth** is Riskfolio-Lib's risk measures and skfolio's workflow. Matching
  both, method for method, is the parity target.
- **The bar for migration** is PyPortfolioOpt's API: it has the most users and the slowest
  releases.
- **cvxpy's costs are cutup's openings.**
  - It compiles the problem before every solve.
  - Its solvers stop at a tolerance rather than an exact optimum.
  - Parts of the catalog want a commercial solver to be fast (MOSEK, for the exponential and
    power cones), and cardinality needs a separate mixed-integer solver.
  - It runs in Python only, and its results move with solver versions.
- **Finalytics proves the shape,** a Rust core with Python and wasm packages and runnable
  docs, and it's ahead on reach. cutup's edge has to be exactness, determinism, verification
  and scale, and it has to be shown, in published benchmarks and a validation page, not
  claimed.

## What parity or better means

**Parity:** every feature in the matrix below that two of the major libraries share, or that
one of them is known for, is in cutup and cross-checked against at least one of them, or it's
listed under [Not planned](#not-planned) with the reason.

**Better,** in ways that are measured, not claimed:

- **Exact.** For quadratic and linear programs, the weights are the exact optimum to rounding,
  with a KKT certificate and a shadow price for each constraint by name.
- **Fast.** Less time from returns to weights than the cvxpy libraries at every size in the
  benchmark grid, on the same machine, end to end, with the harness published.
- **Deterministic.** The same inputs give the same bits on every supported platform, x86_64,
  arm64 and wasm alike, on one thread or many.
- **Verified.** Every method, measure and estimator is checked in CI against an independent
  implementation, with the tolerance published.
- **Everywhere.** One engine for Rust, Python, JavaScript, C, the command line and services.
  No external solver, licence server or network.
- **Stable.** The API, the JSON format and the Python API don't break until 2.0.

## Principles

Carried over from 1.0, and still binding:

- One theme per release. Minors are additive and change no default. A result changes in a
  minor only when the old one was wrong, with a CHANGELOG line saying which inputs.
- A deprecated item stays for at least one minor, and goes only in 2.0.
- Every release passes the full suite on stable and the MSRV, clippy and `cargo doc` with
  `-D warnings`, the reference drift checks, and three property runs at
  `PROPTEST_CASES=50000`. The full mutation run and the fuzz campaign run once, before each
  release.
- Names are domain-neutral: groups, not sectors.

New for 1.x:

- **The core stays pure computation.** No files, networks, data downloads or plots in the
  crate: those belong to the CLI, the service, the bindings and the apps. Out-of-sample
  evaluation on returns you pass in is computation, so it's in. A market simulator with data
  feeds isn't.
- **Exact where the problem allows.** Quadratic and polyhedral problems get exact solvers.
  Tolerance-based solvers are only for problems with no finite active set, such as the
  exponential cone, and their tolerance is documented and reported.
- **One implementation per risk measure.** The measure in `stats`, the optimizer's
  formulation and the risk contributions come from one type, so they can't disagree.
- **Refactors change no bits.** A refactor reproduces every fixture and golden output bit for
  bit, or it isn't a refactor.
- **Heavy pieces stay optional.** Any dependency beyond the linear algebra sits behind a
  feature that's off by default: `conic`, `parallel`, `arrow`.
- **An RFC for each public addition.** Everything added in 1.x is permanent until 2.0, so its
  name and shape get a short written proposal first.
- **A feature is done when:**
  1. its Rust API has an asserted doctest, serde support and TypeScript types;
  2. a reference fixture comes from at least one independent implementation, with its
     tolerance in `reference/README.md`;
  3. property tests check its optimality conditions or invariants;
  4. a fuzz target reaches it;
  5. the benchmarks time it, and the size limits list it;
  6. the docs site has its page: the math, when to use it, examples in Rust, Python and
     JavaScript, and its "verified against" row;
  7. the Python and JavaScript packages expose it, in the same release or their next one;
  8. the migration guides and the parity matrix say so.

## Parity matrix

✅ supported · ◐ partly · — no · ? not confirmed from the sources. **Plan** is the release
that closes the gap. The tracks are the work outside the crate, [below](#tracks).
Abbreviations: PPO PyPortfolioOpt, RF Riskfolio-Lib, SK skfolio, CVXP cvxportfolio, FIN
Finalytics.

### Objectives and risk measures

| Feature | PPO | RF | SK | CVXP | FIN | cutup 1.0 | Plan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Min variance; mean-variance by risk aversion, target return or target volatility | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | |
| Max Sharpe | ✅ | ✅ | ✅ | ◐ | ✅ | ◐ no bounds | 1.4 |
| Exact frontier: the critical line algorithm | ✅ | — | — | — | ? | ◐ point by point | 1.6 |
| Semivariance, semideviation | ✅ | ✅ | ✅ | — | ✅ | ◐ semicovariance estimate only | 1.5 |
| MAD, first lower partial moment | — | ✅ | ✅ | — | ? | ✅ | |
| CVaR | ✅ | ✅ | ✅ | — | ✅ | ✅ | |
| CDaR | ✅ | ✅ | ✅ | — | ✅ | ✅ | |
| Max and average drawdown | — | ✅ | ✅ | — | ? | ◐ as CDaR's limits | 1.5 |
| Worst realization, range | — | ✅ | ◐ worst realization | — | ? | — | 1.5 |
| Gini mean difference, tail Gini, CVaR range, OWA | — | ✅ | ◐ Gini mean difference | — | ? | — | 1.5 |
| Ulcer index | — | ✅ | ✅ | — | ? | — | 1.5 |
| EVaR, EDaR, RLVaR, RLDaR | — | ✅ | ◐ EVaR, EDaR | — | ? | — | 1.10 |
| Kelly, log utility | — | ✅ | — | — | ? | — | 1.10 |
| Skewness and kurtosis | — | ✅ | ◐ measured only | — | — | — | Not planned |
| Utility, ratio, max return and caps for any measure | ◐ semivariance, CVaR, CDaR | ✅ | ✅ | ◐ | ◐ | ◐ variance | 1.6 |
| Frontier for any measure | ◐ the same three | ✅ | ✅ | — | ✅ | ◐ variance | 1.6 |
| Risk parity and risk budgets, variance | — | ✅ | ✅ | — | ✅ | ✅ | |
| Risk budgeting, other measures | — | ✅ | ✅ | — | ? | — | 1.6 |
| Relaxed risk parity | — | ✅ | — | — | — | — | 1.6 |
| Max diversification | — | ? | ✅ | — | ✅ | ✅ | |
| Worst-case mean-variance, box and ellipsoidal sets | — | ✅ | ◐ uncertainty sets | ◐ worst-case risk | ✅ | — | 1.10 |
| Resampled frontier | — | — | — | — | ✅ | — | 1.13 |
| Distributionally robust CVaR | — | — | ✅ | — | — | — | 1.13 |
| Random portfolios | — | — | ✅ | — | — | — | 1.13 |
| Stacking methods | — | — | ✅ | — | — | — | 1.17 |
| Multi-period optimization | — | — | — | ✅ | — | — | Not planned |
| Custom objectives | ✅ cvxpy | — | ? | ✅ cvxpy | ◐ | ◐ your own `Allocation` | 1.18 |

### Hierarchical methods

| Feature | PPO | RF | SK | CVXP | FIN | cutup 1.0 | Plan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HRP | ✅ | ✅ | ✅ | — | ✅ | ✅ | |
| HERC | — | ✅ | ✅ | — | ? | ✅ | |
| NCO | — | ✅ | ✅ | — | ? | — | 1.12 |
| Schur complementary allocation | — | ? | ✅ | — | ? | — | 1.12 |
| Other risk measures in the splits | — | ✅ | ✅ | — | ? | — | 1.12 |
| Codependence other than Pearson | — | ✅ | ✅ | — | ? | — | 1.12 |
| Linkage methods | ✅ | ✅ with DBHT | ✅ | — | ✅ | ◐ four | 1.12 |
| Weight bounds | — | ✅ | ? | — | ? | — | 1.4 |

### Constraints

| Feature | PPO | RF | SK | CVXP | FIN | cutup 1.0 | Plan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Per-asset bounds | ✅ | ✅ | ✅ | ✅ | ✅ | ◐ five methods | 1.4 |
| Groups | ✅ | ✅ | ✅ | ◐ factor limits | ✅ | ◐ five methods | 1.4 |
| General linear constraints | ✅ cvxpy | ✅ tables | ✅ text | ? | ? | — | 1.4 |
| Budget other than 1, leverage, long and short caps | ◐ market neutral | ✅ | ✅ | ✅ | ◐ cash | — | 1.4 |
| Dollar, beta and factor neutrality | ◐ market neutral | ✅ | ◐ linear | ✅ | ✅ factor exposure | — | 1.3, 1.4 |
| L1 and L2 penalties | ◐ L2 | — | ✅ | — | ? | — | 1.4 |
| Effective number of assets | — | ✅ | — | — | ? | — | 1.4 |
| Risk-contribution constraints | — | ✅ | — | — | — | — | 1.6 |
| Caps on any risk measure | ◐ one at a time | ✅ | ? | ✅ | ? | ◐ volatility | 1.6 |
| Tracking error | ✅ objective | ✅ | ✅ | ✅ | ✅ | — | 1.8 |
| Turnover | ◐ cvxpy | ✅ | ✅ | ✅ | ✅ | ◐ two methods | 1.16 |
| Buy and sell turnover | — | — | — | ✅ trade limits | ? | — | 1.16 |
| Proportional costs | ✅ | ? | ✅ | ✅ | ✅ | ◐ mean-variance | 1.16 |
| Spread, market impact, borrow costs | — | — | — | ✅ | ◐ quadratic costs | — | 1.16 |
| Participation limits | — | — | — | ✅ | — | — | 1.16 |
| Cardinality | — | ✅ | ✅ | — | ◐ trade count | — | 1.9 |
| Thresholds, minimum holding if held | — | — | ✅ | — | — | — | 1.9 |
| Network and centrality constraints | — | ✅ | — | — | — | — | Not planned |

### Estimators and priors

| Feature | PPO | RF | SK | CVXP | FIN | cutup 1.0 | Plan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Historical, exponentially weighted and CAPM means | ✅ | ✅ | ✅ | ◐ | ? | ✅ | |
| James-Stein and Bayes-Stein means | — | ✅ | ✅ | — | ? | ✅ | |
| BOP shrinkage | — | ✅ | ✅ | — | ? | — | 1.7 |
| Geometric mean | ✅ | ? | ? | — | ? | — | 1.7 |
| Sample, exponentially weighted and semi covariance | ✅ | ✅ | ✅ | ◐ | ◐ | ✅ | |
| Ledoit-Wolf | ✅ three targets | ✅ | ✅ | — | ✅ | ◐ two targets | 1.7 |
| OAS | ✅ | ✅ | ✅ | — | ✅ | — | 1.7 |
| Nonlinear shrinkage | — | — | — | — | ? | — | 1.7 |
| Denoising, detoning | — | ✅ | ✅ | — | ? | — | 1.7 |
| Gerber statistic | — | ✅ | ✅ | — | ? | — | 1.7 |
| Graphical lasso | — | ✅ | ✅ | — | ? | — | 1.7 |
| Robust covariance | ◐ scikit-learn | — | — | — | ? | — | 1.7 |
| Positive semidefinite repair | ✅ | ? | ? | — | ? | — | 1.7 |
| Factor models: statistical, regression, vendor | — | ✅ | ✅ | ✅ | ✅ | — | 1.3 |
| Factor risk decomposition | — | ✅ | ✅ | — | ✅ | — | 1.3 |
| Black-Litterman | ✅ | ✅ | ✅ | — | ✅ | ✅ | |
| Black-Litterman on factor views | — | ✅ | ? | — | ? | — | 1.11 |
| Entropy pooling | — | ✅ | ✅ | — | — | — | 1.11 |
| Opinion pooling | — | — | ✅ | — | — | — | 1.11 |
| Probability-weighted scenarios | — | ◐ entropy pooling | ✅ | — | ? | — | 1.5 |
| Bootstrap uncertainty sets | — | ✅ | ✅ | — | ? | — | 1.13 |
| Synthetic scenarios from copulas | — | — | ✅ vines | — | ◐ bootstrap | — | 1.13, without vines |

### Workflow and analytics

| Feature | PPO | RF | SK | CVXP | FIN | cutup 1.0 | Plan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Weights over rolling windows | — | — | ✅ | ✅ | ✅ | ✅ | |
| Out-of-sample evaluation with costs and fees | — | — | ✅ | ✅ | ✅ | — | 1.17 |
| Walk-forward and purged cross-validation, search | — | — | ✅ | ◐ sweeps | ? | — | 1.17 |
| Pre-selection | — | — | ✅ | — | ◐ screening | — | 1.17 |
| Discrete allocation | ✅ | — | — | ◐ rounded trades | ✅ | — | 1.9 |
| Performance statistics | ◐ | ✅ | ✅ | ✅ | ✅ | ◐ | 1.17 |
| Risk contributions for any measure | — | ✅ | ✅ | — | ✅ | ◐ variance | 1.6 |
| Missing data | — | — | ? | ✅ universe over time | ? | — | 1.15 |
| Factor attribution | — | ◐ risk | ✅ | — | ✅ | — | 1.3 risk, 1.17 returns |
| Plots | ✅ | ✅ | ✅ | ✅ | ◐ in reports | — | Track A |
| Reports | — | ✅ Excel | — | — | ✅ HTML | — | Tracks D, G |
| Bundled datasets | ◐ | — | ✅ | ◐ downloads | ✅ | ◐ samples | Tracks A, F |
| Accounting, attribution against holdings | — | — | — | — | ✅ | — | Not planned |

### Platforms and assurance

| Feature | PPO | RF | SK | CVXP | FIN | cutup 1.0 | Plan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Python | ✅ | ✅ | ✅ | ✅ | ✅ | — | Track A |
| scikit-learn's API | — | — | ✅ | — | — | — | Track A |
| JavaScript and wasm | — | — | — | — | ✅ | ◐ builds, no package | Track B |
| Rust | — | — | — | — | ✅ | ✅ | |
| C ABI, for C++, Java, C# and Go | — | — | — | — | — | — | Track C |
| Command line, service | — | — | — | — | — | — | Tracks D, E |
| No extra solver for any feature | ◐ discrete allocation's LP | ◐ MOSEK advised, MIP for cardinality | ◐ MIP for cardinality | ✅ | ✅ | ✅ | keep |
| Exact optima with certificates | ◐ CLA | — | — | — | — | ◐ exact, no certificate | 1.1 |
| A written determinism guarantee | ? | ? | ? | ? | ? | — | 1.2 |
| Checked against other libraries in CI | ? | ? | ? | ? | ✅ claimed | ✅ | keep |

Beyond these five:

- **MATLAB** adds conditional budgets and group ratios (1.4), conditional bounds (1.9), buy
  and sell costs and turnover (1.16), and management and performance fees in backtests
  (1.17).
- **PortfolioAnalytics** adds random portfolios (1.13, as a baseline) and global search for
  non-convex objectives (not planned).
- **PortfolioOptimisers.jl** adds higher-moment measures and phylogeny constraints (not
  planned), and near-optimal centering (considered in 1.13).

### Where cutup goes beyond them

| What | Release |
| --- | --- |
| Exact optima for every QP and LP, with KKT certificates and shadow prices by name | 1.1 |
| Infeasibility explained: the smallest set of constraints that conflict | 1.1 |
| Limits, deadlines and cancellation, for services | 1.1 |
| The same bits on x86_64, arm64 and wasm | 1.2 |
| Factor-structured solves at 10,000 assets | 1.3 |
| Nonlinear shrinkage (Ledoit and Wolf, 2020) | 1.7 |
| Cardinality and thresholds without a mixed-integer solver, by branch and bound on the exact solvers, with the gap reported | 1.9 |
| One engine in Rust, Python, JavaScript, C, a CLI, a service and Excel, with one JSON format | Tracks A to E, G |
| A validation pack for model-risk reviews | Track J |
| A public conformance suite of problems with certified optima | Track I |

## The composable core

Riskfolio-Lib's breadth is a product: about 26 measures, 4 objectives and a dozen constraint
families. One type per combination would be hundreds of code paths, each needing fixtures,
properties and mutants. So methods have to compose: a method compiles to a problem, and the
problem picks a solver.

The layers:

1. **Data.** `Returns`, later with scenario probabilities (1.5), a period index and a
   missing-data policy (1.15).
2. **Estimates.** Expected returns; a covariance that's dense, factor-structured or
   diagonal; scenarios with probabilities. Estimators sit behind traits, public in 1.18.
3. **Measures.** Each risk measure is one type with its value, its risk contributions, and
   its formulation: quadratic terms, linear rows, a cut generator (a subgradient by sorting,
   as CDaR's cutting planes use now), or a cone.
4. **Constraints.** One internal set: bounds, groups, linear rows, budget, leverage,
   exposures, turnover and costs, integer conditions.
5. **Problem.** An objective (minimize risk, maximize return, utility, ratio, tracking),
   measures and constraints, compiled to an internal form: variables, linear rows, a
   quadratic form, cuts, cones and integers.
6. **Solvers,** picked by the problem's class:

   | Class | Solver | Exact | Status |
   | --- | --- | --- | --- |
   | QP, linear constraints | active set, `qp.rs` | yes | exists; Cholesky steps with rank-one updates in 1.2, dual warm starts in 1.9 |
   | QP with factor structure | active set on `w` and `y = Bᵀw`, solving through the Woodbury identity | yes | 1.3 |
   | LP | bounded revised simplex, `lp.rs` | yes | exists; sparse LU in 1.14 |
   | Convex and piecewise linear | cutting planes with in-out stabilization, `cdar.rs` | yes | exists for CDaR; generalized in 1.5 |
   | Parametric QP | homotopy on the active set: the critical line algorithm | yes | 1.6 |
   | Smooth convex over a polyhedron | Newton's method within the constraints, as risk parity's | to tolerance | exists for risk parity; generalized in 1.6 |
   | Conic: second-order, exponential, power | Clarabel behind `conic`, or in-house | to tolerance | 1.10 |
   | Mixed integer | branch and bound over the above, warm-started | exact, or best with a gap | 1.9 |

7. **Methods.** Today's method types stay, as shorthands that compile to the same problems.
   A new `MeanRisk` covers the matrix. Golden tests prove the shorthands' bits don't move.
8. **Reports.** `allocate_with_report` returns the weights with the status, the objective,
   the iterations, KKT residuals, the shadow price of each binding constraint by name,
   warnings (fewer periods than assets, weights at their bounds) and timings.

A sketch of the additions. The names are placeholders for their RFCs.

```rust,ignore
// Any measure with any objective.
let w = data.allocate(&MeanRisk::minimize(Risk::Cvar { confidence: 0.95 }).bounds(bounds))?;
let w = data.allocate(&MeanRisk::max_ratio(Risk::Cdar { confidence: 0.95 }))?;
let w = data.allocate(
    &MeanRisk::max_return()
        .risk_at_most(Risk::Variance, 1e-4)
        .risk_at_most(Risk::Cvar { confidence: 0.99 }, 0.03),
)?;
let frontier = data.frontier(&MeanRisk::minimize(Risk::Mad), 50)?;

// Certificates and shadow prices.
let report = data.allocate_with_report(&MinVariance::default().bounds(bounds))?;
let cost_of_cap = report.shadow_price("group A")?;

// Limits for input you don't control.
let w = data.allocate_with(&method, &Limits::default().max_iterations(10_000).cancel_on(&flag))?;
```

## Releases

Sizes compare to 0.3.x releases: **S** like 0.3.3 (statistics and `clean`), **M** like 0.3.8
(groups), **L** like 0.3.11 (`MinMad` and `MinCdar`), **XL** bigger than any of them. A
release that outgrows its theme splits.

### 1.1: solver core, reports and limits (XL)

Everything after it composes on this core, and reports and limits are what services and
model-risk reviewers ask for first.

- **The core.** The problem form and solver dispatch above, with today's methods compiled to
  it.
- **A golden corpus:** inputs and methods with their weights hashed bit for bit, per target.
  Every refactor keeps it.
- **The refactor:**
  - `qp.rs` (3,090 lines), `mean_variance.rs` (2,648), `lp.rs` (2,411), `bounds.rs` (2,139)
    and `covariance.rs` (2,081) split along the layers, into `solver/`, `constraints/`,
    `measures/`, `estimators/` and `problem/`;
  - the measures in `stats.rs`, `cvar.rs`, `mad.rs` and `cdar.rs` become one type each;
  - one tolerance policy and one KKT checker for every solver;
  - `test_support.rs` grows into an internal testkit crate (`publish = false`) for the
    benchmarks, the bindings and the fuzzers.
- **Reports:** `allocate_with_report`, with shadow prices by constraint name.
- **Infeasibility explained.** A deletion filter over the constraints finds a smallest set
  that conflicts, and the error names it: "group A's floor of 0.6 and group B's of 0.5 sum
  past 1".
- **Limits.** Iteration budgets, a cancellation flag checked every iteration, and a deadline
  through a clock the caller passes in, since `Instant::now` panics on
  `wasm32-unknown-unknown`.

Verified: the golden corpus; KKT checks after every solve in the tests; shadow prices against
finite differences and HiGHS's duals.

Done when every 1.0 fixture and golden hash reproduces bit for bit, and every QP and LP
method returns a report with a certificate.

### 1.2: numerics: linear algebra, determinism and MSRV 1.89 (L)

- **The QP's steps.** Cholesky with rank-one updates while the reduced Hessian is positive
  definite, keeping the eigen path for singular ones.
- **The backend.** Benchmark nalgebra 0.35, faer and an optional LAPACK on the benchmark VM,
  from 100 to 5,000 assets:
  - Cholesky and its updates;
  - the symmetric eigendecomposition, to replace Jacobi sweeps past a few hundred assets;
  - the covariance as a symmetric rank-k product.

  Accuracy counts as much as speed: nalgebra's decompositions are why `eigen.rs` exists.
- **Determinism.** The likely cause of today's cross-platform differences: `exp`, `ln`,
  `exp_m1` and `powf` call each platform's own math library, and Rust leaves `powi`'s
  precision to the platform.
  - Those four go through one portable implementation (the `libm` crate), and the 37 `powi`
    calls become multiplications, so x86_64, arm64 and wasm agree bit for bit.
  - A backend that picks SIMD kernels at run time can sum in a different order on AVX2 and
    AVX-512 machines, so the chosen one needs a fixed-kernel mode, on by default.
  - The guarantee goes in the README, and CI compares golden hashes across targets.
- **MSRV 1.89,** released in August 2025, inside the six-month rule, for nalgebra 0.35 behind
  the `nalgebra` feature. That also clears the `paste` advisory `deny.toml` ignores.

Results move in the last bits on some platforms, once, with a CHANGELOG line.

Done when the benchmark VM shows this release no slower than 1.1 at any size and faster from
500 assets, and golden hashes match across all CI targets.

### 1.3: factor models and scale (L)

Desks run on vendor risk models with thousands of names and tens of factors. It's the first
thing a desk's evaluation tries.

- **A `FactorModel`:** loadings `B` (n × k), a factor covariance `F` and specific variances
  `D`, by label. From a vendor's files, or estimated:
  - statistically, by principal components, with the number of factors chosen by a rule such
    as the Marchenko-Pastur edge;
  - by regression on factor returns you pass in.
- **Solves that use the structure.** The QP in `w` and `y = Bᵀw`, with Woodbury solves on the
  free set: O(nk² + k³) instead of O(n³). For `MinVariance`, `MeanVariance`, `MaxSharpe` and
  `RiskParity` now, and tracking error in 1.8.
- **Exposure constraints:** bounds on `Bᵀw` per factor, and neutrality.
- **Factor risk in `stats`:** factor and specific risk, each factor's and group's
  contribution, and marginal contributions.

Verified: against the dense solve on the same covariance; Riskfolio-Lib and skfolio for
estimated models; cvxportfolio's `FactorModelCovariance`.

Done when long-only min variance with bounds solves 5,000 assets on 50 factors within a
second on the benchmark VM (a target to confirm there), and the factor and dense paths agree
to the published tolerance.

### 1.4: constraints everywhere (L)

- **Bounds and groups on every method the math allows:**
  - `MaxSharpe` and `MaxDiversification`: bounds stay linear after their change of
    variables;
  - `RiskParity`: with bounds, risk budgets no longer have a unique answer, so the docs say
    which formulation, such as Richard and Roncalli's;
  - `Hrp` and `Herc`: bounded bisection, as Riskfolio-Lib and skfolio do it.
- **General linear constraints** by label, `Linear::new().term("A", 1.0).term("B",
  -2.0).at_most(0.0)`, or as text, `"A + B <= 0.3"` or `"A >= 2 * B"`, with ratios between
  groups.
- **Budget and leverage:** a budget other than 1 (cash, or 0 for market neutral), gross
  leverage `‖w‖₁ ≤ L`, caps on the long and the short side, as in 130/30.
- **Neutrality:** dollar, beta (from betas you pass in, or estimated against a benchmark
  series), and any exposure vector.
- **Penalties:** L1 and L2, on weights or on trades.
- **A minimum effective number of assets,** `1 / Σwᵢ² ≥ k`: a convex quadratic constraint,
  solved exactly by the parametric method target volatility uses.
- **`Weights` for budgets other than 1:** what they sum to, and `clean` keeping it.

Verified: PyPortfolioOpt (L2, market neutral), Riskfolio-Lib (budget, short limits, the
effective number of assets, linear tables), skfolio (text constraints).

### 1.5: risk measures (L)

Each new measure is one type, with its value, contributions and formulation:

- semivariance and semideviation, below the mean or a threshold: an exact QP;
- worst realization and range: LPs;
- the OWA family, by cutting planes on the simplex as CDaR's: the Gini mean difference, tail
  Gini, CVaR range, and OWA weights of your own;
- CVaR and MAD by cutting planes too (Künzi-Bay and Mayer's method, for CVaR), as the path
  for many periods beside the current dual LP, picked by size with equal results;
- maximum and average drawdown as measures of their own rather than CDaR's limits, and the
  ulcer index as a QP;
- the first and second lower partial moments.

Each is minimized through `MeanRisk::minimize(Risk::…)`, with bounds, groups, linear
constraints and a target return, and measured in `stats`. Scenario probabilities come to
every scenario measure here, equal by default, ready for entropy pooling in 1.11.

Verified: Riskfolio-Lib for all of them, skfolio and PyPortfolioOpt for theirs, and HiGHS on
the full programs.

### 1.6: every objective for every measure (L)

- **`MeanRisk`:** minimize risk; maximize return under caps on one measure or several at
  once; utility, the return less λ times the risk; the best ratio of return to risk, by the
  Charnes-Cooper change of variables for positively homogeneous measures; and the frontier for
  each.
- **The exact variance frontier** by the critical line algorithm: every corner portfolio, so a
  frontier at any density costs one pass.
- **Risk budgeting for every convex, positively homogeneous measure** (CVaR, MAD, CDaR and
  the rest), by the log-barrier program variance's uses, with cuts for the non-smooth ones;
  and relaxed risk parity.
- **Constraints on risk contributions:** bounds on each asset's or group's share of the
  variance.
- **Risk contributions for every measure** in `stats`, by Euler's decomposition.

Verified: Riskfolio-Lib (each objective, and `rp_optimization` for each measure), skfolio
(`MAXIMIZE_RATIO`), PyPortfolioOpt (`CLA`).

### 1.7: estimators (M)

- **Means:** geometric (compounded), BOP shrinkage, the market's implied risk aversion from a
  market series, and an equal-weight prior for Black-Litterman.
- **Covariance:**
  - OAS, and Ledoit-Wolf toward a single-factor target;
  - nonlinear shrinkage, by Ledoit and Wolf's analytical formula (2020);
  - denoising (Marchenko-Pastur, by a constant residual eigenvalue or target shrinkage) and
    detoning;
  - the Gerber statistic;
  - the graphical lasso, for a sparse precision matrix;
  - robust: the minimum covariance determinant, by FastMCD;
  - rank-based: Kendall's and Spearman's, mapped to Pearson's;
  - nearest positive semidefinite repair, by Higham's method, for a matrix you pass in, opt
    in.

Verified: scikit-learn (OAS, Ledoit-Wolf, `MinCovDet`, `GraphicalLasso`), PyPortfolioOpt (the
single-factor target, `fix_nonpositive_semidefinite`), Riskfolio-Lib and skfolio (Gerber,
denoising, detoning), Ledoit and Wolf's published code.

### 1.8: benchmark-relative portfolios (M)

- **A benchmark,** as weights or a return series, on any method: active weights, and bounds
  on them.
- **Tracking error:** minimized, for index tracking, or capped as a quadratic constraint by
  the parametric method. Ex-ante from the covariance or the factor model, ex-post from
  returns.
- **The active manager's problems:** the best information ratio, and the most active return
  within a tracking-error budget.
- **In `stats`:** tracking error, the information ratio, and active risk by factor.

Verified: PyPortfolioOpt (ex-ante and ex-post tracking error), skfolio (`BenchmarkTracker`),
Riskfolio-Lib (its tracking-error constraint).

### 1.9: integer decisions (XL)

- **Branch and bound** over the active-set QP and the simplex: each node warm-started from its
  parent by dual steps, best-first with dives, a node and time budget, and the gap in the
  report.
- **Conditions:** cardinality (at most or at least k assets), per group too; thresholds (if
  held, at least m: semicontinuous weights); a minimum trade size, at most k trades, and a
  fixed cost per trade.
- **Heuristics past the exact sizes,** with the gap reported: rounding with local search, and
  iterative thresholding.
- **Discrete allocation:** weights to whole units (shares, contracts, increments of spend)
  within a budget. Greedy, as PyPortfolioOpt's, and exact by branch and bound, long and short,
  with lot sizes.
- **Size limits** measured, saying where exact stops and the heuristics start.

Verified: enumeration on small problems; skfolio and Riskfolio-Lib with SCIP or HiGHS on
medium ones; PyPortfolioOpt's greedy allocation.

### 1.10: conic risk and robust optimization (L)

Open decision 2 comes first: Clarabel behind `conic`, or an in-house solver.

- EVaR, EDaR, RLVaR, RLDaR and the entropic risk measure.
- Kelly (log utility), with risk constraints.
- Worst-case mean-variance with box and ellipsoidal uncertainty sets, given, or estimated by
  1.13's bootstrap.
- Second-order caps, such as a volatility cap under another objective, and market impact
  (trades to the power 3/2) for 1.16.
- The solver's tolerance in each report.

Verified: Riskfolio-Lib with Clarabel at tight tolerance, and MOSEK where a licence allows;
skfolio for EVaR and EDaR.

### 1.11: views and priors (L)

- **A `Prior`,** scenarios with probabilities or moments, that any method takes.
- **Entropy pooling** (Meucci, 2008): views on means, volatilities, correlations, rankings
  and CVaR, as equalities or inequalities, solved through its dual by Newton's method.
- **Opinion pooling:** several priors, with confidences.
- **Black-Litterman** on factor views (augmented and Bayesian), and on any prior.

Verified: Riskfolio-Lib and skfolio (entropy pooling), Meucci's published code, skfolio
(opinion pooling).

### 1.12: hierarchical methods (L)

- **Codependence:** Spearman, Kendall, distance correlation, mutual information and
  variation of information, lower tail dependence, Gerber.
- **Linkage:** weighted, centroid and median besides today's four, and optimal leaf ordering.
  DBHT under open decision 11.
- **Any risk measure for the splits** in HRP and HERC.
- **New methods:** NCO, with any method inside the clusters and across them; Schur
  complementary allocation (Cotton, 2024), which runs from HRP to min variance; HCAA
  (Raffinot, 2017).

Verified: Riskfolio-Lib (HRP, HERC and NCO with each measure and codependence), skfolio
(Schur, NCO, distances), SciPy (linkage, leaf ordering).

### 1.13: resampling, uncertainty sets and baselines (M)

- **Randomness** inside cutup from a small counter-based generator, with the seed in the
  method, so results reproduce everywhere.
- **The bootstrap** (stationary, circular and moving blocks), and uncertainty sets for the
  means and the covariance from it.
- **The resampled frontier** and resampled weights (Michaud). Confirm the method's patent
  status before shipping.
- **Distributionally robust CVaR** over a Wasserstein ball, an LP.
- **Synthetic scenarios** from Gaussian and Student-t copulas.
- **Random portfolios,** uniform over the constraints, as a baseline. Near-optimal centering
  considered here too.

Verified: Riskfolio-Lib (the bootstrap), skfolio (distributionally robust CVaR, uncertainty
sets, copulas), Finalytics (resampling, as a cross-check).

### 1.14: performance (L)

- **Warm starts** across rolling windows, frontier points, resampled draws and
  branch-and-bound nodes.
- **Rolling estimates updated** by adding the new period and dropping the old, O(n²) a step
  instead of a recomputation.
- **A `parallel` feature** for rolling windows, frontiers, resampling, cross-validation folds,
  branch and bound and batches, with results identical to serial ones.
- **A batch API:** many methods or many portfolios on one data set, sharing estimates and
  factorizations.
- **Sessions for repeated solves:** update the expected returns or the current weights and
  re-solve warm, the intraday case.
- **Sparse LU** in the simplex for large scenario programs, and SIMD128 builds for wasm.

Done when, on the benchmark VM, with targets to confirm on its first run:

- `MinVariance` with bounds at 1,000 assets within 0.1 s;
- `MinCvar` at 500 assets and 1,000 scenarios within 0.2 s;
- ten years of daily rolling min variance on 100 assets within 2 s on one thread;
- serial and parallel results equal bit for bit.

### 1.15: data handling (M)

- **Missing values** under a policy: drop the periods, estimate pairwise and repair to
  positive semidefinite, or use the longest common history. Assets with shorter histories by
  Stambaugh's method. Scenario measures use complete periods.
- **An optional period index,** timestamps or labels, carried through rolling windows and
  evaluation, and periods per year for annualized statistics.
- **Arrow interchange** behind `arrow`, which the Python package uses for pandas, polars and
  pyarrow input without copies.

Verified: pandas' pairwise covariance, and fixtures by hand for each policy.

### 1.16: trading costs and turnover everywhere (M)

- Turnover caps and penalties and proportional costs on every method that takes current
  weights, the scenario methods included.
- Per-asset buy and sell costs, buy and sell turnover separately, tiered costs (piecewise
  linear and convex), market impact (with `conic`), the spread, borrow and holding costs on
  shorts, and limits on trades as a fraction of volume.
- No-trade bands: trade only the assets outside them.

Verified: cvxportfolio's cost models on single-period problems, PyPortfolioOpt's
`transaction_cost`, and MATLAB's buy and sell semantics by hand.

### 1.17: evaluation and model selection (L)

- **Walk-forward evaluation** on returns you pass in:
  - rebalancing every k periods, on index dates, or past a drift threshold;
  - weights drifting between rebalances;
  - costs, management fees, and performance fees with a high-water mark;
  - cash.

  Out come returns, weights, turnover and costs over time.
- **Cross-validation,** walk-forward and combinatorial purged with an embargo, with scores,
  and a grid search over method settings: closures in Rust, scikit-learn's `GridSearchCV` in
  Python.
- **Stacking:** methods combined by their out-of-sample results.
- **Pre-selection:** drop correlated assets, keep the top k by a measure, keep the
  non-dominated.
- **More statistics:** Sortino, Calmar and Omega ratios; the information ratio; VaR,
  historical, Gaussian and Cornish-Fisher; skewness and kurtosis; the tail ratio; up and down
  capture; the hit rate; the probabilistic and deflated Sharpe ratios; the effective number of
  bets; realized factor attribution.

Verified: skfolio (cross-validation and measures), cvxportfolio (backtests of single-period
policies with matched costs), and the published formulas.

### 1.18: extension points (M)

- **Public traits** for your own covariance and expected-return estimators, priors and risk
  measures (a value and a subgradient, or linear rows), usable in every method, and for smooth
  convex objectives (a value, a gradient, and a Hessian if you have one) over cutup's
  constraints.
- **Python callables** for them, slower and documented as such.
- **An RFC per trait** on whether it's sealed: an open trait can gain methods only with
  defaults.

Verified: a built-in reimplemented through the traits, compared bit for bit.

### Then

The parity page: every row ✅, or under Not planned with its reason. Then 2.0.

## 2.0.0

2.0 is a cleanup, as 1.0 was a freeze: features land in 1.x, where nobody has to migrate for
them. It ships when the list below justifies a break, not on a date. Each candidate needs an
RFC with evidence from 1.x:

- Remove what 1.x deprecated.
- `CutupError`: variants that may gain fields become `#[non_exhaustive]`, and its 30-odd
  variants are grouped by kind (input, estimation, infeasible, numerical, limits).
- The report as the main result, if 1.x shows most callers want it.
- `Returns` with probabilities, a period index and missing data as first-class fields, if
  their 1.x additions read awkwardly.
- One `Constraints` value for every method, if per-method builders duplicate.
- A second JSON format, only if needed, with every 1.x payload still readable.
- An MSRV and edition bump.

The Python and JavaScript packages break with the crate, never alone. 2.0 passes every gate
1.0 did, with a migration guide covering each break and a `cargo public-api` diff that
matches the RFCs exactly. 1.x gets security and correctness fixes for 12 months after it
(open decision 14).

## Not planned

- Data downloads, feeds or storage in the crate. The apps may fetch data.
- Plots in the crate. The Python package and the docs site draw them.
- A market simulator with order books and fills, accounting, tax lots, and attribution
  against a benchmark's holdings (Brinson). Finalytics and others do these, and cutup's
  inputs and outputs plug into them.
- Multi-period optimization, as cvxportfolio's: reconsider after 2.0, if users ask.
- Semidefinite programs: optimizing higher moments (skewness, kurtosis), and network and
  centrality constraints, unless the conic solver brings SDP cheaply.
- Vine copulas.
- Global search for non-convex objectives (differential evolution, particle swarms).
- GPUs.
- Telemetry of any kind.

## Tracks

Work outside the crate's releases. Each track ships on its own cadence, tied to the crate
releases it needs.

### Track A: Python

Goal: `pip install cutup` gives Python users everything the crate does, faster than the cvxpy
libraries, in an API they already know.

- **Package.** `cutup` on PyPI, held since 2026-11-30 by a placeholder, 0.0.1, until the
  first alpha. Built with PyO3 and maturin as `abi3-py310` wheels, so one wheel per platform covers CPython 3.10
  to 3.14, plus free-threaded builds for 3.13t and 3.14t.
- **Platforms.** manylinux_2_28 (RHEL 8 and later) on x86_64 and aarch64, musllinux, macOS
  on arm64 and x86_64, Windows on x64 and arm64, Pyodide for the docs site's runners, and an
  sdist. conda-forge after 1.0. manylinux2014, for RHEL 7, only if someone needs it (open
  decision 10).
- **Data in and out.** NumPy arrays; pandas DataFrames, whose columns become the labels and
  whose index becomes the period index; polars and pyarrow through the Arrow PyCapsule
  interface, with no pyarrow dependency and no copies. Weights come back as a pandas Series.
- **API.** The Rust builders as Python classes with keyword arguments:
  `cutup.MinVariance(bounds=(0, 0.4), shrinkage=0.1).allocate(returns)`. Reports as
  dataclasses. Errors as exception classes that mirror `CutupError`, with its fields.
- **scikit-learn.** `cutup.sklearn` estimators with `fit`, `predict` and `weights_`, for
  pipelines and `GridSearchCV`, as skfolio's.
- **A PyPortfolioOpt shim.** `cutup.compat.pypfopt`:
  - `EfficientFrontier`, `risk_models`, `expected_returns`, `HRPOpt`,
    `BlackLittermanModel`, `CLA` and `DiscreteAllocation`, for the paths cutup covers, so
    existing code changes one import;
  - anything that needs cvxpy raises an error that says what to use instead;
  - CI runs the same calls through PyPortfolioOpt and the shim and compares them.
- **Plots.** A `cutup[plot]` extra: the frontier, weights, the dendrogram, risk contributions
  and drawdowns, with matplotlib or plotly.
- **Speed.** Solves release the GIL, batch calls avoid per-call overhead, and the overhead
  per call is measured and published.
- **Typing and docs.** `.pyi` stubs and `py.typed`, checked with mypy and pyright, and an API
  reference generated into the docs site.
- **Tests.** pytest and Hypothesis; parity tests against PyPortfolioOpt, Riskfolio-Lib and
  skfolio in the same process, pinned; notebooks run in CI; API compatibility checked with
  griffe from the package's 1.0.
- **Versions.** The package's major and minor follow the crate's, and its patches are its
  own. Released from CI by trusted publishing, with attestations.

### Track B: JavaScript and TypeScript

- **Package.** `@cutup/core`, under the npm organization `cutup`, held since 2026-11-30.
  The bare `cutup` belongs to an unrelated package, one 0.1.0 from 2015 with about 25
  downloads a month, and npm's dispute process could still bring it over (open decision 6).
  It grows out of `apps/campaigns/wasm`.
- **Shape.** ESM, typed by the ts-rs types, with the JSON method objects as the API and typed
  helpers over them; a Web Worker wrapper, so a solve never blocks a page; for browsers,
  Node, Deno, Bun and edge runtimes.
- **Size.** The campaign app's engine is 605 KB after `wasm-opt`. The budget for the core is
  1 MB uncompressed, with a SIMD128 build where it's supported.
- **Tests.** vitest in Node, and Playwright in Chromium, Firefox and WebKit, on the crate's
  fixtures.
- **Released** from CI with provenance.

### Track C: C ABI and other languages

- **`cutup-capi`:** a C ABI with opaque handles, one JSON-in, JSON-out call that covers every
  method, and typed calls for the common ones; a cbindgen header; shared and static libraries
  per platform, with pkg-config and CMake files.
- **Samples,** tested in CI, for C++, C# (P/Invoke), Java (the Foreign Function and Memory
  API, JDK 22 and later), Go (cgo) and Julia (`ccall`). Bank stacks are Java, C# and C++ as
  much as Python.
- **An R package** with extendr, on CRAN, if PortfolioAnalytics users ask.
- **Checks:** AddressSanitizer, UBSan and Valgrind on the samples, and the header diffed each
  release as the ABI check.

### Track D: command line

- A `cutup` binary: `allocate`, `frontier`, `stats`, `rolling`, `evaluate` (with 1.17),
  `schema` (the JSON Schema of the methods) and `validate` (checks a method file).
- CSV, Parquet, Arrow IPC and JSON in; a table, CSV, JSON or Parquet out. The method comes
  from flags, or from a JSON or TOML file in the serde format.
- Exit codes and messages for scripts, and streaming reads for large files.
- Distributed through GitHub releases with checksums and attestations, cargo-binstall,
  Homebrew, Scoop, winget and a container image.
- Snapshot tests of its output.

### Track E: allocation service

- **`cutup-server`** on axum: `POST /v1/allocate`, `/v1/frontier`, `/v1/stats` and
  `/v1/evaluate`, taking the JSON format, with OpenAPI 3.1 generated from the types. gRPC
  later, if asked.
- **Operations:** limits per request from 1.1 (size, iterations, deadline), as the campaign
  app has; health and readiness checks; Prometheus metrics; structured logs with `tracing`.
- **Deployment:** stateless, as a distroless container that runs as non-root, with a Helm
  chart and a compose file. Authentication is the gateway's job.
- **Load-tested** on the benchmark VM, with throughput and latency published.
- **Security:** a threat model in `SECURITY.md`, and its request parsing fuzzed.

### Track F: docs site

Goal: a quant or an engineer goes from nothing to weights in five minutes in their own
language, and a reviewer finds the math, the tests and the limits of every method.

- **Stack.** Starlight (Astro) on Vercel, decided: MDX with interactive islands for the wasm
  demos, KaTeX for the math, Pagefind search, and static pages.
- **Domain.** Such as cutup.dev (open decision 6).
- **Sections:**
  - **Get started:** Rust, Python, JavaScript, the CLI and Docker, each to a first allocation
    in five minutes.
  - **Tutorials:** from prices to weights; comparing methods; rebalancing with costs; a factor
    model; walk-forward evaluation; allocating an ad budget; weighting a forecast ensemble.
  - **How-to recipes,** aiming at 50 and more: cap a group, add views, use a vendor's risk
    model, track a benchmark, limit how many assets, handle missing data, choose a covariance
    estimator, read shadow prices, explain an infeasible problem, run in a browser, run in
    Excel.
  - **Concepts:** estimation error, shrinkage, the risk measures and when each fits,
    hierarchical methods, robust and resampled optimization, how each solver works,
    tolerances and determinism, units and annualizing.
  - **Reference:**
    - every method, measure and estimator, with its math, inputs, the constraints it takes,
      its cost in time, its size limits, references, and what it's verified against;
    - the JSON format and its schema;
    - every error, with its causes and fixes;
    - the CLI, and the service's OpenAPI;
    - links to docs.rs and the Python and TypeScript references.
  - **Migration** from PyPortfolioOpt, Riskfolio-Lib, skfolio and MATLAB's portfolio
    objects, side by side, each snippet tested to give the same weights.
  - **Validation:** the verified-against table with tolerances, test and mutation counts,
    fuzzing hours, coverage and known limits, also as the validation pack (Track J).
  - **Benchmarks:** the results as charts, with the machine each ran on, the method, the
    harness and the raw data.
  - **A playground** running the wasm engine in the page: paste or upload returns, or pick a
    sample; choose a method and constraints; see the weights, the frontier, risk
    contributions and the report. The state lives in the URL, and the result exports as JSON
    or CSV, or as the same call in Rust, Python or JavaScript.
  - The app gallery, the changelog, this roadmap, the versioning, support and security
    policies, and how to cite cutup.
- **Versions.** One living site that marks every item with the release that added it, as
  docs.rs marks features, and a frozen copy per major.
- **Checks in CI:** every snippet compiled or run in Rust, Python and JavaScript; links
  (lychee); prose (Vale, with a style for the project's voice); accessibility (axe); a
  page-weight budget.

### Track G: ready-to-use apps

Ready to use means: one command or button runs it; it bundles sample data it's allowed to;
it takes your own data without code; it's tested on every cutup release; the gallery has a
screenshot of it; and anything that listens on a network has had a security review.

| App | For | What it is | Phase |
| --- | --- | --- | --- |
| Playground | everyone | The docs site's wasm page | 1 |
| CLI | operations, scheduled jobs | Track D | 1 |
| Notebooks | Python quants | A quickstart, each method, the PyPortfolioOpt cookbook's equivalents, a factor model, drawdown control, HRP against mean-variance out of sample, Black-Litterman, entropy pooling, cross-validation. Each opens in Colab and Binder | 1 to 5 |
| Allocation service | platform teams | Track E, with compose and Helm | 2 |
| Portfolio dashboard | analysts | Streamlit: upload returns, pick methods and constraints, compare them, download the weights. One click on Streamlit Community Cloud, or Docker | 2 |
| Excel add-in | desks | An Office add-in that runs the wasm engine inside Excel, with `=CUTUP.ALLOCATE(...)` functions, a task pane and no server | 3 |
| Integration samples | engineers | C++, Java, C# and Go through the C ABI, and a Rust service reading Kafka | 3 |
| Forecast ensemble weights | ML teams | Weights for forecasting models from their errors, by min variance or HRP, outside finance | 3 |
| Rebalancer | PMs, operations | Positions, prices and targets in; a trade list out, with turnover, costs and whole units. CLI and container | 4 |
| Campaign allocator, second version | marketers | The existing app with the 0.3.10 leftovers: remembering each visitor's engine, a side-by-side table, and form controls for groups, rebalancing and views. A deploy button | 4 |
| Risk report | risk teams | An HTML report of weights, risk decomposition and stress statistics, from the CLI or Python | 4 |
| By demand | | A desktop app (Tauri), a Polars plugin, a DuckDB extension, an R package | |

### Track H: benchmarks

Goal: numbers anyone can reproduce, against the libraries people use, with the harness public,
for close to nothing.

**Where they run:**

1. **Every PR:** instruction counts, which are stable on shared runners (Valgrind-based:
   CodSpeed's free tier for open source, or iai-callgrind). A regression past a threshold
   fails the PR unless it's labelled. Free.
2. **Each release, and each PR that changes a solver: one basic VM.** A small x86 instance
   with dedicated vCPUs, such as Hetzner's CCX13 or AWS's c7i.large, created for the run from a
   pinned image and deleted after it. A run costs cents, and a year of them a few dollars.
   This is "the benchmark VM" everywhere else in this plan, and the README's size limits come
   from it, with the machine named.
3. **A university HPC cluster, if access comes through:** the sizes the VM can't reach in
   reasonable time (5,000 to 10,000 assets), many cores for `parallel`, and the comparisons
   with the Python libraries at scale.
4. **Locally:** the Apple M5 as now, and Chrome, Firefox and Safari for wasm.

**Method.**

- Dedicated vCPUs and nothing else running, several repetitions, and medians with
  interquartile ranges.
- Pinned toolchains and image.
- Each result stored with the machine's details: lscpu, the kernel, the microcode and rustc.
- Builds for baseline x86-64 (what wheels ship), x86-64-v3 and native, to show what each
  level is worth.
- A container limited to 2 CPUs on the same VM, since services run that way.

**Workloads.**

- Each method from 10 to 1,000 assets on the VM, and to 5,000 (10,000 with a factor model) on
  the cluster, with periods from half the assets to 5,000. The VM also runs the targeted
  sizes a release names, such as 1.2's linear algebra and 1.3's factor models at 5,000
  assets.
- Constraint sets from none, through bounds, groups, linear, turnover and factor, to
  cardinality; cold and warm.
- Rolling windows, frontiers and resampling; batch throughput with threads, on the cluster.
- Python's overhead per call, and wasm against native.

**Data.** The seeded factor generator the benchmarks use now, with calibrated variants:
crisis correlations, fat tails, fewer periods than assets. Real series only where their
licence allows redistribution: check Ken French's and FRED's terms, series by series.

**Competitors.**

- The same problems through PyPortfolioOpt, Riskfolio-Lib, skfolio, cvxportfolio and
  Finalytics, pinned, with their default solvers and with tuned settings: on the VM, and at
  scale on the cluster.
- Time to weights, end to end and solve only, and accuracy: the objective's gap and the
  constraints' violation against certified optima.
- Each project's maintainers invited to review the harness before anything is published, and
  the results say where cutup loses.

**Infrastructure.** A script that uses the provider's CLI to create the VM, run the tag's
harness, copy the JSON results back and delete the VM, with a hard lifetime cap so a stuck run
can't keep billing. Started by hand, or by a workflow holding a token scoped to that one
project.

**What it produces:** the benchmark pages, the README's size limits, and a comparison report
each phase, with the harness's version and the machine named.

### Track I: testing and assurance

- **Platforms.** The full suite on Windows (MSVC), macOS (arm64) and Linux arm64, besides
  Linux x86_64 and wasm as now. musl and a big-endian target (s390x under QEMU) build and test
  monthly.
- **The golden corpus,** compared across every CI target and against the last release, from
  1.1.
- **Certificates and properties.**
  - Every QP and LP solve checked for its KKT conditions in tests.
  - Invariances: permuting assets, scaling returns, adding an asset that gets nothing.
  - Monotonicity, along frontiers.
  - Metamorphic relations, such as a duplicated asset splitting its weight.
- **The reference suite** grows each release: Riskfolio-Lib, skfolio, PyPortfolioOpt,
  scikit-learn, HiGHS, Clarabel at tight tolerance, and closed forms or enumeration where
  nothing else exists. PortfolioAnalytics and MATLAB where a licence allows.
- **Differential fuzzing.** Random problems through cutup and through Clarabel or HiGHS, with
  their objectives compared. New fuzz targets for every new API, the CLI's and the service's
  parsers, and the C ABI.
- **Mutation.** Keep 98% and more caught, with the per-PR job as now.
- **Numerical stress.** Condition numbers to 1e12, near-duplicate assets, fewer periods than
  assets, extreme scales (as now), degenerate LPs, with the outcomes documented.
- **Bindings.** pytest and Hypothesis, vitest and Playwright, and the C samples under
  sanitizers, all on the same fixtures.
- **Compatibility, surface by surface:**
  - cargo-semver-checks, as now;
  - griffe for the Python API;
  - snapshots of the TypeScript types;
  - a corpus of JSON payloads from every release that must keep reading;
  - the C header's diff.
- **Performance gates** from Track H's first tier.
- **Docs.** Every snippet and notebook runs in CI.
- **A public conformance suite.** The reference problems with their certified optima and
  certificates, published as data under an open licence for any library to test against.
- **Release gates,** on top of 1.0's: every CI platform, the bindings' suites, the golden
  hashes, the JSON corpus, the docs build and a benchmark smoke run.

### Track J: enterprise readiness

- **Licence.** MIT, as now (open decision 1).
- **Supply chain:**
  - cargo-deny, as now;
  - cargo-vet audits for each new dependency: faer or nalgebra, Clarabel, PyO3,
    wasm-bindgen;
  - CycloneDX SBOMs for every artifact;
  - trusted publishing from CI to crates.io, PyPI and npm, with build provenance (GitHub
    artifact attestations, Sigstore);
  - reproducible builds where the toolchains allow;
  - the OpenSSF Scorecard and Best Practices badges.
- **Platform tiers,** as Rust's:
  - tier 1, tested on every PR, with binaries shipped: Linux x86_64 (glibc) and aarch64,
    Windows x86_64 (MSVC), macOS aarch64, wasm32;
  - tier 2, built every release: musl, macOS x86_64, Windows aarch64, WASI;
  - tier 3: the rest.
- **Air-gapped installs.** No network at build or import time, vendored sources, offline
  wheels, and the docs as a download.
- **Model risk.** A validation pack each release: the methodology, assumptions and
  limitations; the verified-against results with tolerances; the test, mutation and fuzzing
  evidence; and known failure modes. Shaped for reviews under the Fed's SR 11-7 and the PRA's
  SS1/23.
- **Support policy.** A minor about monthly, and patches as needed; 1.x supported for 12
  months after 2.0; the MSRV policy, as now; the JSON format's compatibility promise; and
  response times for security reports in `SECURITY.md`.
- **Observability.** An optional `tracing` feature with spans for estimation, solving and
  their phases, costing nothing when off.
- **Governance.** `CONTRIBUTING.md`, a code of conduct, issue and PR templates, sign-off by
  DCO, the RFC process for public API, a `CITATION.cff`, and a second maintainer as a goal.

### Track K: adoption

**Positioning:** the portfolio construction engine you can embed anywhere. Exact,
deterministic, verified and fast: one Rust core for Python, JavaScript, C, the command line
and services.

| Audience | Uses today | What cutup offers | First thing to try |
| --- | --- | --- | --- |
| Quant researchers | PyPortfolioOpt, Riskfolio-Lib, skfolio | The same methods, faster and exact, with a one-import migration | The Python package, the migration guides and the notebooks |
| Desk and platform engineers | In-house C++ or Java, MATLAB, commercial optimizers | Embeddable, deterministic and auditable, with no licence server | Factor models, the C ABI, the service and the validation pack |
| Web and product developers | A Python service they call | Runs in the browser and at the edge | The npm package and the playground |
| Operations and risk analysts | Excel | Allocation inside Excel, on their own machine | The Excel add-in and the CLI |
| Teams outside finance | Spreadsheets and rules of thumb | A general allocator for any return series | The campaign app and the ensemble example |

**Launches,** one per phase, each with something to try:

- Phase 1: cutup for Python (beta), the docs site and the playground. Show HN, r/rust,
  r/quant, This Week in Rust, the Rust users forum.
- Phase 2: the benchmark report against the Python libraries, after their maintainers have
  reviewed the harness, and factor models at 5,000 assets.
- Phase 3: PyPortfolioOpt parity and the one-import shim; a JOSS paper submitted; the Excel
  add-in's beta.
- Phase 5: parity with Riskfolio-Lib and skfolio, and the conformance suite.
- Talks: PyData, EuroRust or RustConf, and a practitioner conference such as QuantMinds.

**Listings:** awesome-quant, awesome-rust and the Rust science lists, the pandas and Polars
ecosystem pages, and an OpenBB extension.

**Writing:** one long article per release, covering the method, its math and its benchmark;
essays on why exact and why deterministic; and case studies from the first users.

**Community:** GitHub Discussions, good-first issues each release, a reply to every new issue
within two working days, and a contributor guide that covers the reference suite.

**Metrics,** tracked monthly:

- downloads from crates.io, PyPI and npm, against today's baseline of 468 from crates.io in
  90 days;
- dependents on each;
- stars and forks;
- docs site visits and playground runs, from privacy-friendly analytics;
- issues and PRs from outside;
- known users in production.

Targets get set at the end of Phase 1, once the Python package has a baseline.

## Phases

The quarters are indicative. 0.3.0 to 1.0.0 took a month, but bindings, a docs site and
benchmark infrastructure are new kinds of work. Re-plan at the end of each phase.

| Phase | When | Crate | Tracks | Done when |
| --- | --- | --- | --- | --- |
| 0. Setup | December 2026 | | Open decisions 6 and 8; CI on Windows, macOS and arm64; trusted publishing from CI; governance files; the benchmark harness's skeleton; the names held | The decisions are recorded here |
| 1. Reach | Q1 2027 | 1.1, 1.2 | The Python beta, on 1.0's features and reports; the docs site and playground; the CLI; the benchmark VM's first run | `pip install cutup` works on every tier-1 platform, the docs are live, and the first benchmark report is out |
| 2. Desk essentials | Q2 2027 | 1.3 to 1.6 | Python 1.0; npm 1.0; the service; notebooks; the dashboard; the PyPortfolioOpt shim for what exists; the first comparison report | A desk-style problem runs end to end from Python: 5,000 assets on a vendor-style factor model, with linear constraints and neutrality |
| 3. Breadth | Q3 2027 | 1.7 to 1.10 | The C ABI and samples; the Excel add-in's beta; the validation pack; a JOSS submission | PyPortfolioOpt parity, except cvxpy's custom objectives (1.18), and the migration guide complete |
| 4. Depth | Q4 2027 | 1.11 to 1.14 | The rebalancer; the campaign app's second version; the conformance suite | Riskfolio-Lib's and skfolio's measures, priors and hierarchical methods covered |
| 5. Workflow | Q1 2028 | 1.15 to 1.18 | Evaluation notebooks; the second comparison report | The parity page is all ✅ or Not planned |
| 6. 2.0 | Q2 2028 or later | 2.0 | Long-term support for 1.x | |

## Open decisions

Agreed on 2026-11-30: the plan as a whole, with one basic VM for benchmarks instead of a
fleet across three clouds, MIT kept, and Starlight for the docs.

| # | Decision | Options | Recommendation | By |
| --- | --- | --- | --- | --- |
| 1 | Licence | MIT; MIT OR Apache-2.0 | Decided: MIT, as now | Done |
| 2 | Conic solver | Clarabel behind `conic`; in-house; both | Clarabel behind `conic`: pure Rust, Apache-2.0, and cvxpy's default solver. Use it as a test oracle everywhere, and go in-house only where benchmarks or wasm size call for it | Prototype in 1.5, decide by 1.10 |
| 3 | Linear algebra | nalgebra 0.35; faer; LAPACK as a feature | Decide on the benchmark VM's numbers for accuracy, speed and determinism: faer if it wins from 500 assets and a fixed-kernel mode keeps the guarantee | 1.2 |
| 4 | Integer problems | out of scope, as 1.0 said; in-house branch and bound | In, with documented limits and gaps. Desks expect cardinality, and skfolio, Riskfolio-Lib and MATLAB have it | 1.9 |
| 5 | Evaluation in the crate | in; a separate crate; out | In, as pure computation, with no feeds or simulator | 1.17 |
| 6 | Names | PyPI `cutup`; npm `cutup` (unused since 2015), `@cutup/core` or `@thinkjrs/cutup`; a docs domain | Done on 2026-11-30: `cutup` on PyPI, held by a placeholder, 0.0.1, and the npm organization `cutup`, for `@cutup/core`. Still to do: buy a short domain, and ask npm's dispute process for the bare name if it's wanted | Phase 0 |
| 7 | Docs stack | Starlight; Docusaurus; Nextra; mdBook | Decided: Starlight on Vercel | Done |
| 8 | Repository layout | one repository; several | One, with the bindings, apps, docs and benchmarks, so a change and its bindings land together | Phase 0 |
| 9 | Benchmark spend | one VM; three clouds; metal | Decided: one basic VM, created for each run, and a university HPC cluster if access comes through | Done |
| 10 | manylinux floor | 2_28 (RHEL 8); 2014 (RHEL 7) | 2_28, and 2014 only if a user needs it | Phase 1 |
| 11 | DBHT linkage | build it; skip it | Skip until asked: planar filtered graphs are a lot of code for one linkage | 1.12 |
| 12 | Multi-period optimization | in 1.x; after 2.0 | After 2.0, if asked | |
| 13 | Commercial support | none; offered | Decide after Phase 2: procurement at large firms often wants a vendor | Phase 2 |
| 14 | Long-term support for 1.x | 6, 12 or 24 months | 12 months after 2.0 | 2.0 |

## Risks

| Risk | What keeps it small |
| --- | --- |
| One maintainer for a much bigger surface | Releases from CI, the RFC process, a second maintainer, and no track started before the one it depends on ships |
| Breadth wears down the quality bar | The definition of done, the composable core first, and no feature without fixtures |
| Benchmark claims get challenged | A public harness, pinned versions, maintainers' review before publishing, accuracy beside speed, and the cases cutup loses published too |
| One VM says little about other CPUs | Each result names its machine; the laptops and, if access comes through, the cluster add others; anyone can run the public harness on their own hardware |
| Competitors move fast: skfolio ships weekly, and Finalytics has the same shape | The landscape re-checked each quarter, and competing on exactness, determinism and reach rather than on counts of features |
| The conic dependency's MSRV, size or maintenance | Behind a feature, checked as an oracle, with an in-house fallback |
| Bindings multiply the maintenance | One JSON format and one testkit across all of them, with stubs and types generated |
| Python packaging's edge cases: old glibc, Windows on arm, Pyodide | Platform tiers, and wheels built on every PR |
| Integer problems beyond what branch and bound solves in time | Documented limits, time budgets, reported gaps, and heuristics past them |

## Sources

Gathered on 2026-11-30.

- PyPortfolioOpt: [GitHub](https://github.com/PyPortfolio/PyPortfolioOpt),
  [docs](https://pyportfolioopt.readthedocs.io/en/latest/),
  [PyPI](https://pypi.org/project/pyportfolioopt/)
- Riskfolio-Lib: [GitHub](https://github.com/dcajasn/Riskfolio-Lib),
  [docs](https://riskfolio-lib.readthedocs.io/en/latest/),
  [PyPI](https://pypi.org/project/Riskfolio-Lib/)
- skfolio: [GitHub](https://github.com/skfolio/skfolio), [API](https://skfolio.org/api.html)
- cvxportfolio: [GitHub](https://github.com/cvxgrp/cvxportfolio),
  [docs](https://www.cvxportfolio.com/en/stable/),
  [PyPI](https://pypi.org/project/cvxportfolio/)
- Finalytics: [GitHub](https://github.com/sigmafieldlabs/finalytics),
  [docs](https://sigmafield.app/libraries/finalytics)
- PortfolioOptimisers.jl: [GitHub](https://github.com/dcelisgarza/PortfolioOptimisers.jl)
- PortfolioAnalytics: [CRAN](https://cran.r-project.org/package=PortfolioAnalytics),
  [GitHub](https://github.com/braverock/PortfolioAnalytics)
- MATLAB: [Portfolio](https://www.mathworks.com/help/finance/portfolio.html),
  [PortfolioCVaR](https://www.mathworks.com/help/finance/portfoliocvar.html),
  [PortfolioMAD](https://www.mathworks.com/help/finance/portfoliomad.html),
  [backtest framework](https://www.mathworks.com/help/finance/portfolio-backtest-framework.html)
- Rust crates: crates.io's search API.
