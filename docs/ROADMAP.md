# cutup roadmap: 1.0 to 2.0

Status: agreed · Last updated: 2026-12-21 · Current release: 1.1.1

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

- One feature per minor, with one to three patches after it. Minors are additive and change
  no default. A result changes only when the old one was wrong, or in its last bits from a
  documented change of arithmetic, with a CHANGELOG line saying which inputs.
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
  name and shape get a short written proposal first, in [`docs/rfcs`](rfcs/README.md).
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
| Max Sharpe | ✅ | ✅ | ✅ | ◐ | ✅ | ◐ no bounds | 1.7.0 |
| Exact frontier: the critical line algorithm | ✅ | — | — | — | ? | ◐ point by point | 1.13.0 |
| Semivariance, semideviation | ✅ | ✅ | ✅ | — | ✅ | ◐ semicovariance estimate only | 1.10.0 |
| MAD, first lower partial moment | — | ✅ | ✅ | — | ? | ✅ | |
| CVaR | ✅ | ✅ | ✅ | — | ✅ | ✅ | |
| CDaR | ✅ | ✅ | ✅ | — | ✅ | ✅ | |
| Max and average drawdown | — | ✅ | ✅ | — | ? | ◐ as CDaR's limits | 1.10.0 |
| Worst realization, range | — | ✅ | ◐ worst realization | — | ? | — | 1.10.0 |
| Gini mean difference, tail Gini, CVaR range, OWA | — | ✅ | ◐ Gini mean difference | — | ? | — | 1.11.0 |
| Ulcer index | — | ✅ | ✅ | — | ? | — | 1.10.0 |
| EVaR, EDaR, RLVaR, RLDaR | — | ✅ | ◐ EVaR, EDaR | — | ? | — | 1.20.0 |
| Kelly, log utility | — | ✅ | — | — | ? | — | 1.21.0 |
| Skewness and kurtosis | — | ✅ | ◐ measured only | — | — | — | Not planned |
| Utility, ratio, max return and caps for any measure | ◐ semivariance, CVaR, CDaR | ✅ | ✅ | ◐ | ◐ | ◐ variance | 1.12.0 |
| Frontier for any measure | ◐ the same three | ✅ | ✅ | — | ✅ | ◐ variance | 1.12.0 |
| Risk parity and risk budgets, variance | — | ✅ | ✅ | — | ✅ | ✅ | |
| Risk budgeting, other measures | — | ✅ | ✅ | — | ? | — | 1.14.0 |
| Relaxed risk parity | — | ✅ | — | — | — | — | 1.14.0 |
| Max diversification | — | ? | ✅ | — | ✅ | ✅ | |
| Worst-case mean-variance, box and ellipsoidal sets | — | ✅ | ◐ uncertainty sets | ◐ worst-case risk | ✅ | — | 1.21.0 |
| Resampled frontier | — | — | — | — | ✅ | — | 1.26.0 |
| Distributionally robust CVaR | — | — | ✅ | — | — | — | 1.26.0 |
| Random portfolios | — | — | ✅ | — | — | — | 1.26.0 |
| Stacking methods | — | — | ✅ | — | — | — | 1.32.0 |
| Multi-period optimization | — | — | — | ✅ | — | — | Not planned |
| Custom objectives | ✅ cvxpy | — | ? | ✅ cvxpy | ◐ | ◐ your own `Allocation` | 1.33.0 |

### Hierarchical methods

| Feature | PPO | RF | SK | CVXP | FIN | cutup 1.0 | Plan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HRP | ✅ | ✅ | ✅ | — | ✅ | ✅ | |
| HERC | — | ✅ | ✅ | — | ? | ✅ | |
| NCO | — | ✅ | ✅ | — | ? | — | 1.25.0 |
| Schur complementary allocation | — | ? | ✅ | — | ? | — | 1.25.0 |
| Other risk measures in the splits | — | ✅ | ✅ | — | ? | — | 1.24.0 |
| Codependence other than Pearson | — | ✅ | ✅ | — | ? | — | 1.24.0 |
| Linkage methods | ✅ | ✅ with DBHT | ✅ | — | ✅ | ◐ four | 1.24.0 |
| Weight bounds | — | ✅ | ? | — | ? | — | 1.7.0 |

### Constraints

| Feature | PPO | RF | SK | CVXP | FIN | cutup 1.0 | Plan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Per-asset bounds | ✅ | ✅ | ✅ | ✅ | ✅ | ◐ five methods | 1.7.0 |
| Groups | ✅ | ✅ | ✅ | ◐ factor limits | ✅ | ◐ five methods | 1.7.0 |
| General linear constraints | ✅ cvxpy | ✅ tables | ✅ text | ? | ? | — | 1.8.0 |
| Budget other than 1, leverage, long and short caps | ◐ market neutral | ✅ | ✅ | ✅ | ◐ cash | — | 1.9.0 |
| Dollar, beta and factor neutrality | ◐ market neutral | ✅ | ◐ linear | ✅ | ✅ factor exposure | — | 1.6.0, 1.8.0 |
| L1 and L2 penalties | ◐ L2 | — | ✅ | — | ? | — | 1.9.0 |
| Effective number of assets | — | ✅ | — | — | ? | — | 1.9.0 |
| Risk-contribution constraints | — | ✅ | — | — | — | — | 1.14.0, if a sound method fits |
| Caps on any risk measure | ◐ one at a time | ✅ | ? | ✅ | ? | ◐ volatility | 1.12.0 |
| Tracking error | ✅ objective | ✅ | ✅ | ✅ | ✅ | — | 1.17.0 |
| Turnover | ◐ cvxpy | ✅ | ✅ | ✅ | ✅ | ◐ two methods | 1.30.0 |
| Buy and sell turnover | — | — | — | ✅ trade limits | ? | — | 1.30.0 |
| Proportional costs | ✅ | ? | ✅ | ✅ | ✅ | ◐ mean-variance | 1.30.0 |
| Spread, market impact, borrow costs | — | — | — | ✅ | ◐ quadratic costs | — | 1.30.0 |
| Participation limits | — | — | — | ✅ | — | — | 1.30.0 |
| Cardinality | — | ✅ | ✅ | — | ◐ trade count | — | 1.18.0 |
| Thresholds, minimum holding if held | — | — | ✅ | — | — | — | 1.18.0 |
| Network and centrality constraints | — | ✅ | — | — | — | — | Not planned |

### Estimators and priors

| Feature | PPO | RF | SK | CVXP | FIN | cutup 1.0 | Plan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Historical, exponentially weighted and CAPM means | ✅ | ✅ | ✅ | ◐ | ? | ✅ | |
| James-Stein and Bayes-Stein means | — | ✅ | ✅ | — | ? | ✅ | |
| BOP shrinkage | — | ✅ | ✅ | — | ? | — | 1.16.0 |
| Geometric mean | ✅ | ? | ? | — | ? | — | 1.16.0 |
| Sample, exponentially weighted and semi covariance | ✅ | ✅ | ✅ | ◐ | ◐ | ✅ | |
| Ledoit-Wolf | ✅ three targets | ✅ | ✅ | — | ✅ | ◐ two targets | 1.15.0 |
| OAS | ✅ | ✅ | ✅ | — | ✅ | — | 1.15.0 |
| Nonlinear shrinkage | — | — | — | — | ? | — | 1.15.0 |
| Denoising, detoning | — | ✅ | ✅ | — | ? | — | 1.15.0 |
| Gerber statistic | — | ✅ | ✅ | — | ? | — | 1.16.0 |
| Graphical lasso | — | ✅ | ✅ | — | ? | — | 1.16.0 |
| Robust covariance | ◐ scikit-learn | — | — | — | ? | — | 1.16.0 |
| Positive semidefinite repair | ✅ | ? | ? | — | ? | — | 1.15.0 |
| Factor models: statistical, regression, vendor | — | ✅ | ✅ | ✅ | ✅ | — | 1.5.0, 1.6.0 |
| Factor risk decomposition | — | ✅ | ✅ | — | ✅ | — | 1.5.0 |
| Black-Litterman | ✅ | ✅ | ✅ | — | ✅ | ✅ | |
| Black-Litterman on factor views | — | ✅ | ? | — | ? | — | 1.23.0 |
| Entropy pooling | — | ✅ | ✅ | — | — | — | 1.22.0 |
| Opinion pooling | — | — | ✅ | — | — | — | 1.22.0 |
| Probability-weighted scenarios | — | ◐ entropy pooling | ✅ | — | ? | — | 1.10.0 |
| Bootstrap uncertainty sets | — | ✅ | ✅ | — | ? | — | 1.26.0 |
| Synthetic scenarios from copulas | — | — | ✅ vines | — | ◐ bootstrap | — | 1.26.0, without vines |

### Workflow and analytics

| Feature | PPO | RF | SK | CVXP | FIN | cutup 1.0 | Plan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Weights over rolling windows | — | — | ✅ | ✅ | ✅ | ✅ | |
| Out-of-sample evaluation with costs and fees | — | — | ✅ | ✅ | ✅ | — | 1.31.0 |
| Walk-forward and purged cross-validation, search | — | — | ✅ | ◐ sweeps | ? | — | 1.31.0 |
| Pre-selection | — | — | ✅ | — | ◐ screening | — | 1.32.0 |
| Discrete allocation | ✅ | — | — | ◐ rounded trades | ✅ | — | 1.19.0 |
| Performance statistics | ◐ | ✅ | ✅ | ✅ | ✅ | ◐ | 1.32.0 |
| Risk contributions for any measure | — | ✅ | ✅ | — | ✅ | ◐ variance | 1.14.0 |
| Missing data | — | — | ? | ✅ universe over time | ? | — | 1.28.0 |
| Factor attribution | — | ◐ risk | ✅ | — | ✅ | — | 1.5.0 risk, 1.32.0 returns |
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
| Exact optima with certificates | ◐ CLA | — | — | — | — | ◐ exact, no certificate | 1.1.0 |
| A written determinism guarantee | ? | ? | ? | ? | ? | — | 1.4.0 |
| Checked against other libraries in CI | ? | ? | ? | ? | ✅ claimed | ✅ | keep |

Beyond these five:

- **MATLAB** adds conditional budgets and group ratios (1.8.0), conditional bounds (1.18.0),
  buy and sell costs and turnover (1.30.0), and management and performance fees in
  backtests (1.31.0).
- **PortfolioAnalytics** adds random portfolios (1.26.0, as a baseline) and global search for
  non-convex objectives (not planned).
- **PortfolioOptimisers.jl** adds higher-moment measures and phylogeny constraints (not
  planned), and near-optimal centering (considered in 1.26.0).

### Where cutup goes beyond them

| What | Release |
| --- | --- |
| Exact optima for every QP and LP, with KKT certificates and shadow prices by name | 1.1.0, and the two ratio methods' prices in 1.1.1 |
| Infeasibility explained: the smallest set of constraints that conflict | 1.2.0 |
| Limits, deadlines and cancellation, for services | 1.3.0 |
| The same bits on x86_64, arm64 and wasm | 1.4.0 |
| Factor-structured solves at 10,000 assets | 1.5.0 |
| Nonlinear shrinkage (Ledoit and Wolf, 2020) | 1.15.0 |
| Cardinality and thresholds without a mixed-integer solver, by branch and bound on the exact solvers, with the gap reported | 1.18.0 |
| One engine in Rust, Python, JavaScript, C, a CLI, a service and Excel, with one JSON format | Tracks A to E, G |
| A validation pack for model-risk reviews | Track J |
| A public conformance suite of problems with certified optima | Track I |

## The composable core

Riskfolio-Lib's breadth is a product: about 26 measures, 4 objectives and a dozen constraint
families. One type per combination would be hundreds of code paths, each needing fixtures,
properties and mutants. So methods have to compose: a method compiles to a problem, and the
problem picks a solver.

The layers:

1. **Data.** `Returns`, later with scenario probabilities (1.10.0), a period index and a
   missing-data policy (1.28.0).
2. **Estimates.** Expected returns; a covariance that's dense, factor-structured or
   diagonal; scenarios with probabilities. Estimators sit behind traits, public in 1.33.0.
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
   | QP, linear constraints | active set, `solver/active_set` | yes | exists; Cholesky steps with rank-one updates in 1.4.2, dual warm starts in 1.17.2 |
   | QP with factor structure | active set on `w` and `y = Bᵀw`, solving through the Woodbury identity | yes | 1.5.0 |
   | LP | bounded revised simplex, `solver/simplex` | yes | exists; sparse LU in 1.27.1 |
   | Convex and piecewise linear | cutting planes with in-out stabilization, `solver/cuts` | yes | exists for CDaR; generalized in 1.10.1 and 1.11.0 |
   | Parametric QP | homotopy on the active set: the critical line algorithm | yes | 1.13.0 |
   | Smooth convex over a polyhedron | Newton's method within the constraints, as risk parity's, `solver/newton` | to tolerance | exists for risk parity; generalized in 1.14.0 |
   | Conic: second-order, exponential, power | Clarabel behind `conic`, or in-house | to tolerance | 1.20.0 |
   | Mixed integer | branch and bound over the above, warm-started | exact, or best with a gap | 1.18.0 |

7. **Methods.** Today's method types stay, as shorthands that compile to the same problems.
   A new `MeanRisk` covers the matrix. Golden tests prove the shorthands' bits don't move.
8. **Reports.** `data.run(&method).report()` returns the weights with the status, the
   objective, the iterations by solver, KKT residuals, the shadow price of each binding
   constraint by name, and warnings (too few periods, an optimum that isn't unique). Timings
   come with 1.3.0's clock.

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

// Certificates and shadow prices, as RFCs 0001 and 0002 settled them.
let report = data.run(&MinVariance::default().bounds(bounds)).report()?;
let cost_of_cap = report.shadow_price(&Constraint::group_upper("A"));

// Limits for input you don't control, on the same builder.
let limits = Limits::default().max_iterations(10_000).cancel_on(&flag);
let w = data.run(&method).limits(&limits).weights()?;
```

## Releases

The plan is written in versions, which follow semantic versioning:

- **A minor release, N.M.0,** ships one feature: new public API, an MSRV bump, or a
  deliberate change of method. Its PRs collect on develop and ship together.
- **Patch releases, N.M.1 to N.M.3,** follow each minor with the work it leaves: refactors,
  tweaks, speedups that keep the API, verification, docs and examples. The internal
  groundwork for the next minor rides in them too. A patch never adds public API.
- **Fixes** from each minor's reviews, its fuzz campaign and its users go into the next
  patch, a batch at a time. Every patch takes them, so they aren't listed below.

Tasks aren't numbered, so the only numbers here are versions. A task is about one PR. Sizes
compare to 0.3.x releases: **S** like 0.3.3 (statistics and `clean`), **M** like 0.3.8
(groups), **L** like 0.3.11 (`MinMad` and `MinCdar`). A minor that outgrows its feature
splits.

Every release, minor or patch, ends the same way:

1. The CHANGELOG entry, and the README's features, method guide and size limits where they
   change.
2. Its docs and examples merged: the site's pages, the migration guides and the parity
   matrix updated, and the new examples running in CI.
3. For a minor, the Python and JavaScript packages exposing everything new, in the same
   release or the next patch (Tracks A and B).
4. The checks: the suite on stable and the MSRV, clippy and docs with `-D warnings`, the
   reference drift checks, three property runs at 50,000 cases, the golden corpus on every
   target, and `cargo public-api` against the last release: additions only for a minor, no
   change for a patch.
5. The full mutation run in CI and the fuzz campaign, once.
6. `tgrs`, `tgrf`, `cargo publish`, the GitHub release, and the release's "As built" section
   here.

### 1.0.1: the golden corpus and four fixes

A patch ahead of 1.1.0: the golden corpus changes no code, and its review found three bugs.

As built:

- **The golden corpus (#103):** each number's bits recorded in place of a hash, so a failure
  says which numbers moved and by how many ULPs. 1,074 cases, in one file per target: macOS
  on arm64, Linux on x86_64 with FMA and AVX2, and wasm.
- **Fixes:** a tie in the simplex method that broke differently by platform (#103), expected
  returns of -0 and +0 (#104), a net target return the current weights already meet (#105),
  and trading beside an asset of near-zero variance (#106).
- **The release's checks:**
  - the public API against 1.0.0: no change;
  - mutation: 42 missed of 3,266 viable, all among 1.0.0's 48, and none on a line the fixes
    changed. The golden corpus catches the other six;
  - fuzzing: four targets for 30 minutes each, 51 million inputs between them, and no crash.

### 1.0.2: the solver limits 0.3.13 left

0.3.13's analysis left four limits in the solvers, listed in `ROADMAP-1.0.md`. Three are fixed
here, before 1.0.4 moves the solvers, so that the move changes no bits. None changes what a
method returns: no method reaches the first two, and the third returns the error its docs
promise, only sooner. The fourth, the simplex method's tolerance, is 1.0.3's.

Tasks:

- **The active set's last free variable (S).** `qp.rs` returns `NotConverged` for a solvable
  problem whose last free variable is in no equality constraint and has its optimum at a
  bound, such as `½x² − 2x` on `0 ≤ x ≤ 1`: it frees every variable, blocks again with a step
  of 0 and gives up. No method reaches it, since the budget is over every asset, but the
  solver's docs promise the general problem.
- **A linear program's range (S).** A variable whose finite bounds are more than `f64::MAX`
  apart, such as −1.5e308 to 1.5e308, has a range that overflows, and where nothing else
  blocks its step the program reads as unbounded. No method passes such bounds: weights
  resolve into [0, 1], or to ±∞ with `allow_short`, and group limits start at 0.
- **Risk parity past its limit (S).** With budgets more than about 10¹⁴ apart, it repeats an
  iteration that no longer moves the weights until its cap of 500, then returns the
  `NotConverged` its docs promise. It returns that as soon as they stop moving.
- **The dependency floors in CI (S).** A job that resolves the direct dependencies to their
  declared minimums and checks the library on 1.85 with every feature and with none. It leaves
  the test dependencies out, since serde_json 1.0.154 needs serde 1.0.220, past the library's
  floor of 1.0.219. CI only.
- **Release.** The checks, one mutation run and one fuzz campaign, as for 1.0.1.

As built:

- **Risk parity (#108):** stops once an iteration repeats an earlier one's `y` and step
  state, by Brent's method, rather than only when `y` stands still. The review found the
  difference: budgets near 10²⁸ apart cycle among four values an ulp apart, and those now stop
  within 25 iterations, and budgets 10²⁰⁰ apart within 9, not 500.
- **The linear program's range (#109):** an overflowing range blocks with an infinite step,
  taken only from fresh factors, and an optimum past what f64 holds still reads as unbounded,
  as one at an infinite bound does. Both came from the review.
- **The active set (#110):** back where every variable was freed, without x moving, the
  release test runs with zero multipliers, the exact ones there. The review found `−x`, whose
  last solve follows a ray and has no multipliers to reuse.
- **The dependency floors (#107):** the `minimal-versions` job checks every feature, `serde`
  alone, and none. Whether to pin its nightly is left open.
- **The release's checks:**
  - the public API against 1.0.1, with every feature and with none: no change;
  - mutation: 41 missed of 3,283 viable, all among 1.0.1's 42, and every mutant on a line the
    fixes changed caught;
  - fuzzing: four targets for 30 minutes each, 46.5 million inputs between them, and no
    crash.

### 1.0.3: groundwork

The first of three patches that rebuild 1.0's internals into the composable core, so that
1.1.0 has a core to add reports to. None changes the public API, and the refactors change no
bits.

Tasks:

- **RFCs (S).** The report, limits and cancellation, and names for constraints, since a shadow
  price needs one: groups and linear rows get optional names.
- **KKT checker and tolerance policy (M).** One module checking feasibility, stationarity, dual
  feasibility and complementary slackness for QP and LP solutions, under one scale-aware
  tolerance policy, in place of each solver's own checks in the tests. The policy also settles
  the simplex method's tolerance, which 0.3.13 left: it ignores a change at or below 1e-9 of
  its column's largest, so a program with a coefficient of 1e-9 beside one of 1 ends 2e-10 past
  a bound with an objective 2% off, as a test pins. And widening a bound for perturbation keeps
  it finite: one within about 2e-7 of `f64::MAX` becomes infinite, as #109's review found.
- **Testkit crate (S).** `test_support.rs` becomes `cutup-testkit` (`publish = false`):
  generators, fixture loaders and the KKT checker, for the tests, the benchmarks and the fuzz
  targets.
- **Release.**

As built:

- **RFCs (#111):** drafts for names for constraints (0001), reports and shadow prices (0002),
  and limits and cancellation (0003), in `docs/rfcs/`, whose README has the process. Each is
  settled before its code.
- **KKT checker and tolerance policy (#112):**
  - **The checker:** `src/kkt.rs` holds each residual to 1e-9 of the terms it's a difference
    of. It's test-only until 1.1.0's reports call it. It replaces the simplex method's own
    check and min variance's, and runs on 400 seeded random quadratic programs, on wasm too.
  - **The pinned case:** the policy settles it without a re-solve. The answer ends 2e-13 of its
    bound past it, under the 1e-12 that restoring perturbed bounds already leaves, so any
    trigger that caught it would fire on ordinary solves. Solved from scratch, the same
    program ends at its optimum, and HiGHS ends 5% off.
  - **Widened bounds** stop at `±f64::MAX`.
- **Testkit (#113):** one SplitMix64 and one dataset loader, in place of six copies of the one
  and three readers of the datasets. The fuzz targets need neither.
  - **The KKT checker stays in cutup,** where 1.1.0's reports will need it.
  - **The code lives in `src/test_support/`.** cutup's package ships `src` and drops a path
    dependency, and `cargo package` leaves out any directory with its own `Cargo.toml`.
    `cutup-testkit` is a crate of `#[path]` declarations over that code, for the integration
    tests and the benchmarks.
  - **It isn't a workspace member,** so the minimal-versions job never resolves its
    dependencies.
- **The release's checks:**
  - the public API against 1.0.2, with every feature and with none: no change;
  - mutation: the same 41 missed of 3,283 viable as 1.0.2, and the 18 mutants on the
    library's changed lines, where it widens a bound, all caught;
  - fuzzing: four targets for 30 minutes each, 50.0 million inputs between them, and no
    crash.

### 1.0.4: the problem form and the solvers

Tasks:

- **Problem form (L).** The internal types: variables, linear rows, a quadratic form, cut
  generators, an objective, and one constraint set for bounds, groups, turnover and costs.
  Built beside today's code, and used by nothing yet.
- **Solvers into `solver/` (L).** `qp.rs` and `lp.rs` split into the active set and the simplex
  (factorization, steps, ratio tests, warm starts), CDaR's cutting planes into `solver/cuts`,
  and risk parity's Newton method into `solver/newton`, each taking the problem form. No bits
  change.
- **Release.**

As built:

- **The problem form (#114):** `src/problem/`, one `Problem` of an objective and constraints.
  - **The objective** is `½xᵀQx + cᵀx`, the kinks' costs `Σᵢ κᵢ|xᵢ − aᵢ|`, and a barrier
    `−Σᵢ βᵢ ln xᵢ`.
  - **The constraints** are bounds, equalities and two-sided rows, each row labeled with the
    constraint it stands for as RFC 0001 proposes, and a turnover cap from the kinks' points.
  - **Cuts** come from a `Cuts`, not a field.
  - **`Problem::check`** checks the numbers, and nothing calls it until 1.0.5's methods build
    their own problems. It rejects a lower bound of +∞ or an upper one of −∞, which the review
    found leaves a variable no value.
- **The solvers (#115, #116, #117):** each moved whole, split into files, and given an entry
  point that takes a `Problem`. The functions the methods call build one, so the methods are
  unchanged until 1.0.5, and the golden corpus didn't move.
  - **`solver/simplex`:** phases, warm starts, pivots, perturbation and factors. It now reads a
    bound of +∞ below or −∞ above as no room, so such a program is infeasible.
  - **`solver/active_set`:** the equality solve, the Cholesky factor, steps, slack rows and the
    turnover search.
  - **`solver/cuts`:** CDaR's loop, with the master program built from a problem's constraints.
  - **`solver/newton`:** risk parity's iteration, on a quadratic form and a barrier.
- **The PRs' mutation checks:** the `diff` job counts moved code as new. So it mutated the
  whole of each solver and missed exactly the survivors 1.0.3's run had there, and the active
  set's ran past its two-hour cap.
- **The release's checks:**
  - the public API against 1.0.3, with every feature and with none: no change;
  - mutation: the same 41 missed of 3,322 viable as 1.0.3, each where its code moved, and the
    39 new viable mutants all caught;
  - fuzzing: four targets for 30 minutes each, 44.2 million inputs between them, and no
    crash.

### 1.0.5: every method on the core

Done when every 1.0 fixture and golden case reproduces bit for bit through the core, and the
old paths are gone.

Tasks:

- **Measures as types (M).** `measures/`: variance, CVaR, MAD, downside MAD, CDaR and the
  drawdowns, each with its value, contributions and formulation. `stats.rs`, `cvar.rs`,
  `mad.rs`, `cdar.rs` and `dual.rs` call them.
- **Constraints module (M).** `bounds.rs` and `turnover.rs` split into `constraints/`: bounds,
  groups, their resolution and feasibility checks, and trading terms, each emitting rows of the
  problem form.
- **Variance methods on the core (L).** `MinVariance`, `MeanVariance` (with its frontier and
  target volatility), `MaxSharpe`, `MaxDiversification` and `RiskParity` compile to the problem
  form, and `mean_variance.rs` and `covariance.rs` split along the layers. A PR per method,
  with the golden corpus unchanged after each.
- **Scenario methods on the core (M).** `MinCvar`, `MinMad` and `MinCdar` the same way.
- **Release.**

As built:

- **The constraints (#118):** `constraints/`, with `bounds.rs`, `feasibility.rs` and
  `trading.rs`. Resolved bounds give their part of the problem form, each group's row labeled
  as that group.
- **The measures (#119):** `measures/`, with the tail CVaR and CDaR share, CVaR, the MAD and
  the mean shortfall, and the drawdowns with CDaR's cuts. Each gives its value, which the
  statistics report, and the form a method minimizes it in. The variance's quadratic form came
  with mean-variance (#121); its value stays with the statistics, which scale it to keep it in
  range, and no measure gives its contributions yet, since nothing calls them before 1.1.0.
- **The methods (#120 to #123):** min variance, mean-variance (its frontier and target
  volatility too), long-only max Sharpe and max diversification build their problems, and the
  active set solves them directly, long-short by its equality-constrained solve. Rebalancing
  adds the trading terms: the costs as kinks at the current weights, and the turnover cap. Min
  CVaR's and min MAD's dual program goes to the simplex method directly. Risk parity and min
  CDaR had built their problems since 1.0.4, and long-short max Sharpe is a closed form.
  - **Labels:** the budget, a target return, each group and the turnover cap are labeled as
    such; a dual program's rows and other rows a formulation adds, as the formulation's.
  - **The bits:** each problem's linear term is the exact negation of the one the old path
    passed, since the active set negates it, so min variance's is `−0`. A test checks that sign,
    which no result shows.
- **The old paths (#124):** the feasibility and trading programs build their problems too,
  `qp.rs` is gone, and `lp.rs` only states the tests' programs. `Problem::check` still has no
  caller: each method checks its inputs before it builds its problem, as it did before.
- **The release's checks:**
  - the public API against 1.0.4, with every feature and with none: no change;
  - the golden corpus on macOS, wasm, and x86_64 under Rosetta at every PR: no change;
  - the properties three times at 50,000 cases: the first found the statistics' expected return
    held to the means' rounding, too tight where two assets' means cancel, which 1.0.4 fails
    the same way. #125 measures it against the returns', and all three runs pass;
  - mutation: the same 41 missed of 3,354 viable as 1.0.4, each where its code moved, and the
    32 new viable mutants all caught;
  - fuzzing: four targets for 30 minutes each, 37.9 million inputs between them, and no
    crash.

### 1.1.0: reports and shadow prices

The first feature on the core, and what services and model-risk reviewers ask for first.

- **Reports:** `data.run(&method).report()` returns the weights with the status, the
  objective, the iterations by solver, KKT residuals, the binding constraints, the shadow
  price of each by name, and warnings. [RFC 0002](rfcs/0002-reports.md) has the API.
- **Names for constraints:** every constraint gets an identity, and groups take optional
  names, so a shadow price has one. [RFC 0001](rfcs/0001-constraint-names.md) has the API.

Verified: KKT checks after every solve in the tests; shadow prices against finite
differences and HiGHS's duals.

Done when every QP and LP method returns a report with a certificate.

Tasks:

- **Names for constraints (S).** `Constraint`, and optional names on groups, in serde and the
  TypeScript types, carried into reports and errors. Linear rows take theirs in 1.8.0.
- **Reports (M).** The run builder and `Report`: status, objective, iterations by solver, KKT
  residuals, binding constraints, shadow prices by name and warnings, with serde and
  TypeScript types. `MaxSharpe` and `MaxDiversification` report KKT only until 1.1.1, and
  timings wait for 1.3.0's clock.
- **Shadow prices verified (S).** Against HiGHS's duals for LPs and finite differences for QPs,
  in the reference suite.
- **Docs (L).** The site's first version: Next.js on Vercel at cutup.thinkjrs.dev, getting
  started in Rust, the method reference and "Choosing a method" from the README, the
  validation page from `reference/README.md`, and pages for reports and shadow prices. CI
  builds it and runs its snippets.
- **Examples (S).** `examples/report.rs`: a report, and the shadow prices of its binding
  constraints.
- **Release.**

As built:

- **Names for constraints (#127):** `Constraint` and `Side`, `WeightBounds::named_group`, and
  `CutupError::DuplicateConstraint`, in JSON and the TypeScript types. RFCs 0001 and 0002 were
  accepted first (#126).
- **Reports (#128 to #147):** `Returns::run`, `Report` and its types, and `Allocation::solve`
  with a default that says `Status::Uncertified`.
  - **The solvers** return what they end with, and the optimality conditions are checked over
    the problem form, inside the crate (#129, #131).
  - **Certified:** min variance and mean-variance at every objective, their rebalances and
    target volatility included (#132 to #137), with `Warning::NotUnique` (#138); max Sharpe and
    max diversification (#139); min CVaR, min MAD and min CDaR (#143 to #145).
  - **The ratios** went further than planned: they report their ratio as the objective and
    warn as the others do, where the plan had their residuals alone. Their shadow prices are
    still 1.1.1's.
  - **Risk parity** reports `Status::Converged` (#146), and the five rules `Status::Rule`. A
    test checks that no built-in method is left on the default (#147).
- **Shadow prices verified (#148):** 1,100 prices on 133 of the reference suite's cases, each
  against the slope of the Python reference's optimum, and for the linear programs HiGHS's
  duals too.
- **The example and the README (#149):** `examples/report.rs`, and a section on reports.
- **The site (#151):** Next.js on Fumadocs in `apps/docs`, 27 pages, with search. A crate
  beside it runs the pages' Rust snippets as doctests and fails on a page that names another
  version of cutup, and `docs.yml` runs those and builds the site. The Vercel project and the
  domain come with the release.
- **Fixes on the way:**
  - the multiplier search for a turnover cap or a net target on a covariance that some trade
    adds no variance to (#136), which changes those weights and one golden case,
    `rank_deficient6/mean_variance/target_return_costs`, to the same numbers on every target;
  - the variance and the ratio a report states, summed in doubled precision (#140, #142), and
    no too-few-periods warning for a given covariance (#141);
  - a Black-Litterman posterior covariance that rounding leaves indefinite is an error (#150).
    The release's first fuzz campaign found it, in 1.0.5 too.
- **The release's checks:**
  - the public API against 1.0.5: 144 items added with every feature and 116 with none, and
    none removed or changed;
  - the golden corpus on macOS, wasm, and x86_64 under Rosetta: no change but #136's case;
  - the properties three times at 50,000 cases: all 59 pass each time;
  - mutation: the same 41 missed, of 3,880 viable, as 1.0.5, and the 526 new viable mutants
    all caught or timed out;
  - fuzzing: four targets for 30 minutes each, 37.5 million inputs between them, and no
    crash, on the code with #150's fix.

### 1.1.1: reports checked, and the site filled in

Tasks:

- **Reports in the fuzz targets (S).** The `allocate` target checks every report's
  certificate: residuals within the tolerance policy, shadow prices finite, and every binding
  constraint named.
- **A report's cost (S).** Its overhead over `allocate`, timed at each benchmark size, and
  anything past a few percent taken off the default path.
- **The ratios' shadow prices (S).** `MaxSharpe` and `MaxDiversification` report the price of
  each binding constraint, mapped from the transformed problem's multipliers and checked
  against finite differences. 1.1.0 reports their KKT residuals alone.
- **The site (S).** The changelog, this roadmap and the policies as pages, and the README
  and docs.rs pointing to it. Search came with 1.1.0's first version.
- **The site's domain (S).** 1.1.0 deployed to `cutup-docs.vercel.app`, with
  `cutup.thinkjrs.dev` attached to the project and waiting on its DNS record, a CNAME for
  `cutup`. Once it resolves, a deploy moves the pages' social images to it, and the README's
  and docs.rs's links name it.
- **The site's pages, expanded (L).** 21 of 1.1.0's 27 pages are the README's sections as
  they stood. Each gets written for the site: what the method or estimator is for, when to
  pick it and when not to, every option with its default, the errors it returns, and a worked
  case with its numbers explained. The guides grow the same way, and the method reference
  links each method to its page, its example and what it's verified against.
- **Examples, more thorough (M).** Each program in `examples/` goes further than one call and
  a table: the data it uses and why, the choices a user would face, what the output says and
  a check of it, as `report.rs` checks a shadow price. New ones cover what has none: the
  estimators, a frontier, target volatility, labels and JSON.
- **The examples' code on the site (M).** The examples page becomes a section with a page per
  program, showing the code from `examples/` itself, read at build time so it can't drift,
  with its output and a walk through it. CI already runs the examples, and the site's build
  fails on a page whose program is gone.
- **The lockfiles off a yanked serde (S).** `serde`, `serde_core` and `serde_derive` 1.0.229
  were yanked after 1.1.0's lockfiles took them. All four lockfiles move to a release that
  isn't, and cargo-deny reads `apps/docs/snippets/Cargo.lock` as it does the others.
- **What 1.1.0's reviews left (S).** The rustdoc of `RiskParity` says inverse volatility gives
  equal risk shares only for uncorrelated assets, which the site's page corrected. And a docs
  URL answers with HTML or Markdown by `Accept` without saying `Vary: Accept` on the HTML:
  checked on Vercel, and set if a cache in front could serve the wrong one.
- **A site a program can read (S).** The docs are for a language model as much as a person.
  `/llms.txt` opens with a summary and where everything is, and its link to the introduction,
  a 404 on Vercel, answers. `/robots.txt` and `/sitemap.xml` exist, the sitemap from the
  pages themselves. Each page's HTML points to its Markdown, and `/llms-full.txt` leaves the
  roadmap and the changelog out, which were nearly a third of it. CI asks the built site for
  each of these as a reader would.
- **Release.**

As built:

- **Reports in the fuzz targets (#154):** the `allocate` target checks every report it gets.
  It found a report that said `Status::Optimal` of an objective that was NaN, which is now
  `Status::Inexact` (#153).
- **A report's cost (#155):** `allocate` is no slower than 1.0.5's, so nothing came off the
  default path. A report is within 3% of the weights alone from 100 assets for min variance,
  mean-variance and the linear programs, and more where a solve takes microseconds.
  `docs/BENCHMARKS.md` has each.
- **The ratios' shadow prices (#156, #157):** the budget and, long-only, each asset at its
  floor of 0. 157 prices on 31 cases, each against the slope of the Python reference's
  optimum.
- **The site (#158 to #162, #168):** 47 pages, from 27. Every method, estimator and guide has
  a page written for it, each example a page with its code read from `examples/`, and the
  changelog, this roadmap and the policies are pages from the repository's own files. It's
  at `cutup.thinkjrs.dev`, which the crate's `homepage` and the README name.
  - Past the plan: the production site loads Google Tag Manager (#163), and a visitor can turn
    its analytics off (#167).
- **The examples (#165, #166):** the nine check what they print, and five more make
  fourteen: `estimators`, `frontier`, `target_volatility`, `labels` and `json`.
- **The lockfiles (#169):** `serde`, `serde_core` and `serde_derive` at 1.0.230 in all four,
  and a cargo-deny job for the snippets' lockfile.
- **What 1.1.0's reviews left (#164, #170):** `RiskParity`'s rustdoc, and the README and
  rustdoc wherever else the site's pages found them wrong. `Vary: Accept` isn't set: Next.js
  sets a page's `Vary` itself and drops any other, and both answers must be revalidated on
  every request, so no cache serves one for the other. `proxy.ts` says so.
- **A site a program can read (#170):** as planned, with `yarn check:machine` asking the
  built site, or a deployment, for each file.
- **The release's checks:**
  - the public API against 1.1.0: no change, with every feature or with none;
  - the golden corpus on macOS, wasm and Linux: no change;
  - the properties three times at 50,000 cases: all 59 pass each time;
  - mutation: the same 41 missed, of 3,895 viable, as 1.1.0, and the 15 new viable mutants
    all caught;
  - fuzzing: four targets for 30 minutes each, 33.7 million inputs between them, and no
    crash.

### 1.1.2: one path for reports

Tasks:

- **One report builder (M).** Every solver fills its report through one builder, and the
  per-solver code 1.1.0 left goes, with the golden corpus and every report unchanged.
- **Degenerate duals (S).** Where a vertex has more than one valid set of shadow prices, the
  one reported follows a documented rule, with tests.
- **An LP's other optima (M).** `Warning::NotUnique` for `MinCvar`, `MinMad` and `MinCdar`,
  where another portfolio reaches the same objective, with tests. 1.1.0 reports it for the QP
  methods alone.
- **Release.**

### 1.2.0: infeasibility explained

- **Infeasibility explained.** A deletion filter over the constraints finds a smallest set
  that conflicts, and the error names it: "group A's floor of 0.6 and group B's of 0.5 sum
  past 1".

Verified: each set found is infeasible alone, and feasible with any one of its constraints
dropped.

Tasks:

- **RFC (S).** The error's variant, and how it names each constraint: by the names from
  1.1.0, or by its kind and assets.
- **Infeasibility explained (M).** A deletion filter over bounds, groups, turnover and targets
  finds a smallest conflicting set, and a new `CutupError` variant carries it and names it.
- **Docs (S).** The recipe "explain an infeasible problem", and the error's page.
- **Examples (S).** `examples/report.rs` with an infeasible problem and its explanation.
- **Release.**

### 1.2.1: explanations at speed

Tasks:

- **Warm filtering (M).** Each of the deletion filter's solves warm-started from the one
  before, and its time at each benchmark size on the benchmark pages.
- **A fuzz target (S).** Random infeasible constraint sets, each explanation checked to be
  infeasible alone and feasible with any one of its constraints dropped.
- **Release.**

### 1.3.0: limits and cancellation

- **Limits.** Iteration budgets, a cancellation flag checked every iteration, and a deadline
  through a clock the caller passes in, since `Instant::now` panics on
  `wasm32-unknown-unknown`. A service needs them for input it doesn't control.

Tasks:

- **Limits and cancellation (M).** `Limits` on the run builder,
  `data.run(&method).limits(&limits)`: iteration budgets, a cancellation flag and a clock the
  caller passes in for deadlines, checked in every solver's loop, with an error for each, a
  report's timings from the same clock, and tests on wasm.
- **Docs (S).** Pages for limits and cancellation, and for running cutup in a service.
- **Examples (M).** The CLI's first version (Track D): `allocate`, `frontier` and `stats` on
  CSV, with the limits as flags.
- **Release.**

### 1.3.1: limits in use

Tasks:

- **Limits in the fuzz targets (S).** Every target runs with small budgets too, so a limit
  that trips mid-solve leaves nothing half done.
- **The campaign app on limits (S).** Its request caps move onto `Limits`, the way a service
  would use them.
- **Release.**

### 1.4.0: the same bits on every target

- **Determinism.** The likely causes of today's cross-platform differences: `exp`, `ln`,
  `exp_m1` and `powf` call each platform's own math library, Rust leaves `powi`'s precision
  to the platform, and nalgebra's products go through matrixmultiply, which picks SIMD
  kernels by the CPU at run time.
  - Those four go through one portable implementation (the `libm` crate), and the 37 `powi`
    calls become multiplications.
  - The products run on fixed kernels, so x86_64, arm64 and wasm agree bit for bit, on any
    CPU.
  - The guarantee goes in the README, and CI compares the golden corpus across targets.
- **MSRV 1.89,** released in August 2025, inside the six-month rule, for nalgebra 0.35 behind
  the `nalgebra` feature. That also clears the `paste` advisory `deny.toml` ignores.

Results move in the last bits on some platforms, once, with a CHANGELOG line.

Done when the golden corpus is one file, which every CI target matches.

Tasks:

- **Portable math (S).** `exp`, `ln`, `exp_m1` and `powf` through the `libm` crate, and the 37
  `powi` calls as multiplications. The golden hashes regenerate once, with a CHANGELOG line.
- **Fixed kernels (M).** The products that go through matrixmultiply's choice of kernel at run
  time move to fixed-order loops, or to a kernel fixed at build time, so the bits don't
  depend on the CPU.
- **The same bits on every target (S).** CI compares golden hashes across Linux on x86_64 and
  arm64, macOS, Windows and wasm, and the README states the guarantee.
- **MSRV 1.89 and nalgebra 0.35 (S).** `rust-version`, the CI matrix, the README's policy,
  nalgebra 0.35 behind its feature, and `deny.toml` without the `paste` exception.
- **Docs (S).** The determinism guarantee as a concepts page.
- **Release.**

### 1.4.1: the benchmark baseline and the backend study

Tasks:

- **Benchmark baseline (S).** Needs Track H's VM script. 1.4.0 timed on the benchmark VM from
  10 to 5,000 assets, with the Cholesky factorization, the eigendecomposition and the
  covariance timed alone too.
- **Linear algebra study (M).** nalgebra 0.35, faer and LAPACK behind an internal interface,
  compared for accuracy (reconstruction against the Jacobi results), speed, determinism (bits
  under AVX2 and AVX-512 builds), wasm size and MSRV. The write-up closes open decision 3.
- **Release.**

### 1.4.2: Cholesky steps

The steps' arithmetic changes, so the golden corpus regenerates once, for every target
together, with a CHANGELOG line.

Tasks:

- **Cholesky steps in the active set (L).** The reduced Hessian factored once and updated by
  rank one at each change of the active set, with the eigen path kept for singular or
  ill-conditioned ones.
- **Release.**

### 1.4.3: the eigensolver, the covariance and the playground

Done when the benchmark VM shows 1.4.3 no slower than 1.4.0 at any size and faster from 500
assets, with every target's bits still equal.

Tasks:

- **Eigendecomposition (M).** The chosen backend's symmetric solver past a size threshold,
  refined by Jacobi sweeps where backward stability needs it, and Jacobi alone below it.
- **Covariance as a rank-k product (S).** Blocked, in a fixed order, so the bits match across
  targets.
- **Docs (S).** The benchmark pages from the VM's runs, and the README's size limits from the
  VM.
- **Examples (M).** The playground's first version, on the npm package's first build (Track B).
- **Release.**

### 1.5.0: factor models

Desks run on vendor risk models with thousands of names and tens of factors. It's the first
thing a desk's evaluation tries.

- **A `FactorModel`:** loadings `B` (n × k), a factor covariance `F` and specific variances
  `D`, by label, from a vendor's files.
- **Solves that use the structure.** The QP in `w` and `y = Bᵀw`, with Woodbury solves on the
  free set: O(nk² + k³) instead of O(n³). For `MinVariance`, `MeanVariance`, `MaxSharpe` and
  `RiskParity`, and tracking error in 1.17.0.
- **Factor risk in `stats`:** factor and specific risk, each factor's and group's
  contribution, and marginal contributions.

Verified: against the dense solve on the same covariance, and cvxportfolio's
`FactorModelCovariance`.

Done when long-only min variance with bounds solves 5,000 assets on 50 factors within a
second on the benchmark VM (a target to confirm there), and the factor and dense paths agree
to the published tolerance.

Tasks:

- **RFC (S).** The `FactorModel` type, its serde shape, and how it enters `CovarianceConfig`.
- **`FactorModel` (M).** Loadings by asset label and factor name, a factor covariance checked
  positive semidefinite, and specific variances, from vendor-style arrays or maps, with an
  error for each mismatch.
- **Factor-structured active set (L).** The QP in `w` and `y = Bᵀw`, with Woodbury solves on
  the free set and no n × n matrix, for `MinVariance` and `MeanVariance` with bounds, groups
  and turnover.
- **`MaxSharpe` and `RiskParity` on factor models (M).** Their steps with products by `BFBᵀ +
  D` in O(nk).
- **Factor risk in `stats` (S).** Factor and specific risk, each factor's and group's
  contribution, and marginal contributions.
- **Docs (M).** A factor-model tutorial and a recipe for a vendor's model, getting started in
  Python with the beta (Track A), and the first migration guide, from PyPortfolioOpt, for
  what exists.
- **Examples (M).** `examples/factor_model.rs`, and the first notebooks: a quickstart, each
  method, and a factor model.
- **Release.**

### 1.5.1: factor models verified at scale

Tasks:

- **Verification (M).** Properties: the factor and dense paths agree on random models.
  Fixtures: cvxportfolio's `FactorModelCovariance`.
- **Scale benchmarks (S).** 1,000 to 10,000 assets on 20 to 100 factors, against the one-second
  target.
- **Release.**

### 1.5.2: one active set for both paths

Tasks:

- **Shared steps (M).** The factor-structured and dense active sets share their steps
  through one interface, and the code 1.5.0 duplicated goes, with both paths' bits
  unchanged.
- **A fuzz target (S).** Factor models from arbitrary JSON, through every method that takes
  one.
- **Release.**

### 1.6.0: estimated factor models and exposure constraints

- **Estimated factor models:**
  - statistically, by principal components, with the number of factors chosen by a rule such
    as the Marchenko-Pastur edge;
  - by regression on factor returns you pass in.
- **Exposure constraints:** bounds on `Bᵀw` per factor, and neutrality.

Verified: Riskfolio-Lib and skfolio for estimated models.

Tasks:

- **RFC (S).** The estimators' settings, and exposure constraints by factor name.
- **Statistical factor models (M).** Principal components of the covariance, or of the returns
  when there are fewer periods than assets; the number of factors by the Marchenko-Pastur edge
  or a share of the variance; specific variances from the residuals.
- **Regression factor models (M).** Each asset regressed on factor returns you pass in, with an
  optional ridge; the factor covariance from the factor returns, and specific variances from
  the residuals.
- **Exposure constraints (S).** Bounds on each factor's exposure by name, and neutrality.
- **Reference fixtures (M).** Riskfolio-Lib's and skfolio's estimated models.
- **Docs (S).** Recipes for a statistical model and for exposure limits.
- **Examples (S).** A notebook that estimates a model from returns and limits its
  exposures.
- **Release.**

### 1.6.1: the number of factors

Tasks:

- **The default rule (S).** The Marchenko-Pastur edge and a share of the variance, compared
  on the reference datasets and out of sample, and the default documented with the
  comparison.
- **Release.**

### 1.7.0: bounds and groups on every method

- **Bounds and groups on every method the math allows:**
  - `MaxSharpe` and `MaxDiversification`: bounds stay linear after their change of
    variables;
  - `RiskParity`: with bounds, risk budgets no longer have a unique answer, so the docs say
    which formulation, such as Richard and Roncalli's;
  - `Hrp` and `Herc`: bounded bisection, as Riskfolio-Lib and skfolio do it.

Verified: PyPortfolioOpt, Riskfolio-Lib and skfolio, for the methods each of them bounds.

Tasks:

- **RFC (S).** Bounds and groups on the five methods, and the errors when one can't meet
  them.
- **Bounds and groups on `MaxSharpe` and `MaxDiversification` (M).** Scaled by the change of
  variables.
- **Bounds on `RiskParity` (M).** Richard and Roncalli's formulation, with the docs saying the
  answer is no longer unique.
- **Bounds on `Hrp` and `Herc` (M).** Bounded bisection, as Riskfolio-Lib's, with an error when
  the bounds can't be met.
- **Docs (S).** Each method's page says which constraints it takes.
- **Examples (S).** `examples/groups.rs` with `MaxSharpe` and `Hrp` under the same caps.
- **Release.**

### 1.7.1: the compatibility table

Tasks:

- **Compatibility table (S).** Every method against every family of constraints, tested
  exhaustively and printed in the docs.
- **Fuzz targets (S).** Bounds and groups through each of the five methods.
- **Release.**

### 1.8.0: linear constraints and neutrality

- **General linear constraints** by label, `Linear::new().term("A", 1.0).term("B",
  -2.0).at_most(0.0)`, or as text, `"A + B <= 0.3"` or `"A >= 2 * B"`, with ratios between
  groups.
- **Neutrality:** dollar, beta (from betas you pass in, or estimated against a benchmark
  series), and any exposure vector.

Verified: skfolio (text constraints), Riskfolio-Lib (linear tables), PyPortfolioOpt (market
neutral).

Tasks:

- **RFC (S).** Linear constraints, as a builder and as text with its grammar, their names,
  as RFC 0001's `Constraint::Row`, and neutrality.
- **Linear constraints by label (M).** `Linear`, as rows of the problem form, on every QP and
  LP method, and in the infeasibility explanations.
- **Constraints as text (M).** A parser for `"A + B <= 0.3"`, `"A >= 2 * B"` and group names,
  with errors that point at the column, and a fuzz target.
- **Neutrality (S).** Dollar, beta (given, or estimated against a benchmark series) and any
  exposure vector.
- **Docs (M).** A constraints guide with the compatibility table, and recipes: cap a group,
  constraints as text, market neutral.
- **Examples (S).** `examples/constraints.rs`.
- **Release.**

### 1.8.1: the parser's errors

Tasks:

- **Better messages (S).** The parser's errors tuned on what its fuzz target and its users
  write: the column, what was expected there, and the nearest name for a misspelled asset
  or group.
- **Release.**

### 1.9.0: budget, leverage and penalties

- **Budget and leverage:** a budget other than 1 (cash, or 0 for market neutral), gross
  leverage `‖w‖₁ ≤ L`, caps on the long and the short side, as in 130/30.
- **Penalties:** L1 and L2, on weights or on trades.
- **A minimum effective number of assets,** `1 / Σwᵢ² ≥ k`: a convex quadratic constraint,
  solved exactly by the parametric method target volatility uses.
- **`Weights` for budgets other than 1:** what they sum to, and `clean` keeping it.

Verified: PyPortfolioOpt (L2), Riskfolio-Lib (budget, short limits, the effective number of
assets).

Tasks:

- **RFC (S).** Budget, leverage and caps on each side, penalties, and what `Weights` sum to
  when the budget isn't 1.
- **Budget, leverage and caps on each side (L).** A budget other than 1, gross leverage by
  splitting weights into long and short parts, and caps on each side, for the variance and
  scenario methods.
- **Penalties (M).** L1 by split variables and L2 in the quadratic form, on weights or on
  trades.
- **Effective number of assets (M).** `Σwᵢ² ≤ 1/k` by the parametric method target volatility
  uses.
- **`Weights` with any budget (S).** Their sums, `clean` keeping the budget, display and serde.
- **Docs (S).** Recipes for 130/30 and for holding cash, and the constraints guide extended.
- **Examples (M).** The allocation service's first version (Track E), with compose and Helm,
  and its pages with its OpenAPI.
- **Release.**

### 1.9.1: leverage at scale

Tasks:

- **The split's cost (S).** Long and short parts timed at each benchmark size, and the factor
  path given the same split.
- **Release.**

### 1.10.0: `MeanRisk` and scenario probabilities

Each new measure is one type, with its value, contributions and formulation:

- semivariance and semideviation, below the mean or a threshold: an exact QP;
- worst realization and range: LPs;
- maximum and average drawdown as measures of their own rather than CDaR's limits, and the
  ulcer index as a QP;
- the first and second lower partial moments.

Each is minimized through `MeanRisk::minimize(Risk::…)`, with bounds, groups, linear
constraints and a target return, and measured in `stats`. Scenario probabilities come to
every scenario measure here, equal by default, ready for entropy pooling in 1.22.0.

Verified: Riskfolio-Lib for all of them, skfolio and PyPortfolioOpt for theirs, and HiGHS on
the full programs.

Tasks:

- **RFC (S).** `MeanRisk::minimize`, the `Risk` enum (`#[non_exhaustive]`), and probabilities
  on scenarios.
- **Scenario probabilities (M).** Probabilities on periods through every scenario measure,
  mean, covariance and statistic. Equal ones reproduce today's bits.
- **`MeanRisk::minimize` (S).** Dispatch from `Risk` to each measure's formulation. `MinCvar`,
  `MinMad` and `MinCdar` become shorthands, golden-tested.
- **Semivariance and semideviation (M).** The exact QP, below the mean or a threshold, with its
  size limits.
- **Worst realization and range (S).** LPs.
- **Drawdown measures (M).** Max and average drawdown as measures of their own, and the ulcer
  index as a QP.
- **Lower partial moments (S).** The first as today's downside MAD, and the second as a QP.
- **Every measure in `stats` (S).** From the measure types.
- **Reference fixtures (M).** Riskfolio-Lib for all of them, skfolio and PyPortfolioOpt for
  theirs, and HiGHS on the full programs.
- **Docs (M).** A page per risk measure (its math, when it fits, references, and what it's
  verified against), and a guide to choosing one.
- **Examples (M).** `examples/risk_measures.rs`, comparing them on one data set, and the
  portfolio dashboard.
- **Release.**

### 1.10.1: cutting planes for CVaR and MAD

Tasks:

- **CVaR and MAD by cutting planes (M).** Künzi-Bay and Mayer's method, picked over the dual LP
  by size, with equal results as a property.
- **Release.**

### 1.10.2: measures hardened

Tasks:

- **Probabilities in the fuzz targets (S).** Random scenario probabilities through every
  scenario measure, with equal ones giving the same bits as none.
- **Size limits (S).** Each new measure timed at each benchmark size, with its limits listed.
- **Release.**

### 1.11.0: OWA measures

- **The OWA family,** by cutting planes on the simplex as CDaR's: the Gini mean difference,
  tail Gini, CVaR range, and OWA weights of your own.

Verified: Riskfolio-Lib, and skfolio for the Gini mean difference.

Tasks:

- **RFC (S).** The OWA measures in `Risk`, and OWA weights of your own.
- **OWA by cutting planes (L).** A cut generator by sorting, with CDaR's in-out stabilization:
  the Gini mean difference, tail Gini, CVaR range, and OWA weights of your own.
- **Reference fixtures (S).** Riskfolio-Lib's OWA measures, and skfolio's Gini mean
  difference.
- **Docs (S).** A page for each OWA measure.
- **Release.**

### 1.11.1: one cut generator, and the conic prototype

Tasks:

- **One cut generator (S).** CDaR's and the OWA measures' cutting planes share one generator
  in `solver/cuts`, with both measures' bits unchanged.
- **Conic prototype, not shipped (S).** Clarabel on EVaR and EDaR problems, for open decision
  2.
- **Release.**

### 1.12.0: every objective for every measure

- **`MeanRisk`:** minimize risk; maximize return under caps on one measure or several at
  once; utility, the return less λ times the risk; the best ratio of return to risk, by the
  Charnes-Cooper change of variables for positively homogeneous measures; and the frontier
  for each.

Verified: Riskfolio-Lib (each objective), skfolio (`MAXIMIZE_RATIO`).

Tasks:

- **RFC (S).** The objectives, risk caps and frontiers for any measure.
- **Max return under risk caps (M).** One measure or several capped at once: rows for the
  polyhedral ones, and the parametric method for the quadratic ones.
- **Utility for every measure (S).**
- **Best ratio for every measure (M).** The Charnes-Cooper change of variables for positively
  homogeneous measures, with the risk-free rate, and an error when no portfolio beats it.
- **Frontier for every measure (M).** Points by return or by risk, warm-started along the way.
- **Reference fixtures (M).** Riskfolio-Lib's objectives for each measure, and skfolio's
  `MAXIMIZE_RATIO`.
- **Docs (M).** Pages for the objectives and frontiers, and the PyPortfolioOpt migration
  guide extended.
- **Examples (S).** `examples/frontiers.rs`: a frontier per measure.
- **Release.**

### 1.12.1: frontiers warm

Tasks:

- **Warm frontiers (S).** Each point warm-started from the one before for every measure,
  timed against cold starts on the benchmark pages.
- **A frontiers notebook (S).**
- **Release.**

### 1.13.0: the critical line algorithm

- **The exact variance frontier** by the critical line algorithm: every corner portfolio, so
  a frontier at any density costs one pass.

Verified: PyPortfolioOpt (`CLA`).

Tasks:

- **RFC (S).** The corner portfolios as a type, and the points between them.
- **The critical line algorithm (L).** Every corner portfolio of the variance frontier, and any
  point between them exactly, cross-checked against PyPortfolioOpt's `CLA`.
- **Docs (S).** The critical line algorithm's page.
- **Examples (S).** `examples/frontiers.rs` with the corner portfolios.
- **Release.**

### 1.13.1: the variance frontier on its corners

Tasks:

- **Frontier from corners (S).** `Returns::frontier` for variance computed from the corner
  portfolios: the same points, exact, for a fraction of the solves, with a CHANGELOG line if
  any point's last bits move.
- **Release.**

### 1.14.0: risk budgeting for every measure

- **Risk budgeting for every convex, positively homogeneous measure** (CVaR, MAD, CDaR and
  the rest), by the log-barrier program variance's uses, with cuts for the non-smooth ones;
  and relaxed risk parity.
- **Constraints on risk contributions:** bounds on each asset's or group's share of the
  variance, after a study: they aren't convex, and Riskfolio-Lib relaxes them to a
  semidefinite program. They ship only with a sound method; otherwise they move to Not
  planned.
- **Risk contributions for every measure** in `stats`, by Euler's decomposition.

Verified: Riskfolio-Lib (`rp_optimization` for each measure).

Tasks:

- **RFC (S).** Risk budgets for any measure, and relaxed risk parity.
- **Risk budgeting for every measure (L).** The log-barrier program, with cuts for the
  non-smooth measures and Newton's method in each round.
- **Relaxed risk parity (M).**
- **Risk-contribution constraints: a study (S).** They aren't convex. Ship them with a sound
  method, such as sequential convex programming with a certificate of feasibility, or move them
  to Not planned.
- **Risk contributions for every measure (S).** Euler's decomposition in `stats`, with
  subgradients for the non-smooth measures.
- **Reference fixtures (M).** Riskfolio-Lib's `rp_optimization` for each measure.
- **Docs (S).** Pages for risk budgeting by measure, and for risk contributions.
- **Release.**

### 1.14.1: one Newton solver

Tasks:

- **Shared Newton steps (M).** Risk parity's Newton method and the new risk budgeting share
  `solver/newton`, with variance's bits unchanged.
- **Release.**

### 1.15.0: covariance shrinkage and cleaning

- **Covariance:**
  - OAS, and Ledoit-Wolf toward a single-factor target;
  - nonlinear shrinkage, by Ledoit and Wolf's analytical formula (2020);
  - denoising (Marchenko-Pastur, by a constant residual eigenvalue or target shrinkage) and
    detoning;
  - nearest positive semidefinite repair, by Higham's method, for a matrix you pass in, opt
    in.

Verified: scikit-learn (OAS, Ledoit-Wolf), PyPortfolioOpt (the single-factor target,
`fix_nonpositive_semidefinite`), Riskfolio-Lib and skfolio (denoising, detoning), Ledoit and
Wolf's published code.

Tasks:

- **RFC (S).** Names for the new covariance settings.
- **OAS and single-factor Ledoit-Wolf (S).**
- **Nonlinear shrinkage (M).** Ledoit and Wolf's analytical formula, on 1.4.3's
  eigendecomposition.
- **Denoising and detoning (M).** A Marchenko-Pastur fit, with a constant residual eigenvalue
  or target shrinkage, and the market component removed for detoning.
- **Positive semidefinite repair (S).** Higham's nearest matrix, opt in for matrices you pass
  in.
- **Reference fixtures (M).** scikit-learn, PyPortfolioOpt, Riskfolio-Lib, skfolio, and
  Ledoit and Wolf's code.
- **Docs (M).** A guide to choosing a covariance estimator, with each estimator's page.
- **Release.**

### 1.15.1: estimators on hard data

Tasks:

- **Estimators in the fuzz targets (S).** Each new estimator on constant columns, fewer
  periods than assets, and extreme scales.
- **Release.**

### 1.16.0: robust and sparse estimators, and new means

- **Means:** geometric (compounded), BOP shrinkage, the market's implied risk aversion from a
  market series, and an equal-weight prior for Black-Litterman.
- **Covariance:**
  - the Gerber statistic;
  - the graphical lasso, for a sparse precision matrix;
  - robust: the minimum covariance determinant, by the deterministic algorithm (DetMCD),
    since FastMCD's random starts would break determinism;
  - rank-based: Kendall's and Spearman's, mapped to Pearson's.

Verified: scikit-learn (`MinCovDet`, `GraphicalLasso`), Riskfolio-Lib and skfolio (Gerber).

Tasks:

- **RFC (S).** Names for the new means and estimators.
- **Means (S).** Geometric, BOP shrinkage, the market's implied risk aversion from a market
  series, and an equal-weight prior for Black-Litterman.
- **Gerber statistic (S).**
- **Graphical lasso (M).** Block coordinate descent for a sparse precision matrix, at a given
  penalty, and from 1.31.0 one chosen by cross-validation.
- **Minimum covariance determinant (M).** DetMCD, which needs no random starts.
- **Rank-based correlations (S).** Kendall's and Spearman's, mapped to Pearson's and repaired.
- **Reference fixtures (M).** scikit-learn's `MinCovDet` and `GraphicalLasso`, with the MCD
  compared by its determinant since scikit-learn's is random, and Riskfolio-Lib's and
  skfolio's Gerber.
- **Examples (S).** `examples/estimators.rs`, comparing estimators out of sample, and its
  notebook.
- **Release.**

### 1.16.1: estimators at speed

Tasks:

- **Size limits (S).** The graphical lasso and the MCD timed at each benchmark size, with
  their limits listed.
- **Release.**

### 1.17.0: benchmark-relative portfolios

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

Tasks:

- **RFC (S).** Benchmarks, as weights or a return series, on any method, and the tracking-error
  settings.
- **Benchmarks and active bounds (S).**
- **Minimum tracking error (M).** The QP on active weights, dense or factor-structured.
- **Tracking-error cap (M).** By the parametric method.
- **Ex-post tracking error (S).** From the portfolio's and the benchmark's returns.
- **Information ratio, and alpha within a budget (M).** The best ratio in active weights, and
  the most active return under a tracking-error cap.
- **Active statistics (S).** Tracking error, the information ratio, and active risk by factor.
- **Reference fixtures (M).** PyPortfolioOpt's tracking-error objectives, skfolio's
  `BenchmarkTracker`, and Riskfolio-Lib's constraint.
- **Docs (S).** Benchmark-relative recipes: track an index, cap tracking error, maximize the
  information ratio.
- **Examples (M).** `examples/tracking.rs`, and the integration samples through the C ABI
  (Track C): C++, Java, C# and Go.
- **Release.**

### 1.17.1: tracking at scale

Tasks:

- **Factor-structured tracking (S).** Minimum tracking error on a factor model, timed at
  5,000 assets against the dense path and checked to agree with it.
- **Release.**

### 1.17.2: dual warm starts

Internal groundwork for 1.18.0's branch and bound: no API, and every result unchanged.

Tasks:

- **Dual warm starts (L).** The active set re-solving by dual steps from the parent's solution
  after a bound changes, and the simplex's dual pivots generalized.
- **Release.**

### 1.18.0: cardinality and thresholds

- **Branch and bound** over the active-set QP and the simplex: each node warm-started from
  its parent by dual steps, best-first with dives, a node and time budget, and the gap in the
  report.
- **Conditions:** cardinality (at most or at least k assets), per group too, and thresholds
  (if held, at least m: semicontinuous weights).

Verified: enumeration on small problems; skfolio and Riskfolio-Lib with SCIP or HiGHS on
medium ones.

Tasks:

- **RFC (S).** Cardinality, thresholds and trade counts; node and time budgets; and the gap in
  reports.
- **Branch and bound (L).** Best-first search with dives, bounds from the relaxations, pruning,
  budgets and gaps, in a deterministic order.
- **Cardinality (M).** At most or at least k assets, overall and per group.
- **Thresholds (S).** Each weight 0, or between its floor and its cap.
- **Reference fixtures (M).** Enumeration on small problems, and SCIP or HiGHS through
  skfolio and Riskfolio-Lib on medium ones.
- **Docs (M).** Pages for cardinality and thresholds, with their size limits and gaps, and
  the validation pack's first version (Track J).
- **Examples (S).** `examples/cardinality.rs`.
- **Release.**

### 1.18.1: heuristics and size limits

Tasks:

- **Heuristics (M).** Rounding with local search, and iterative thresholding, as incumbents and
  past the exact sizes, with gaps from the relaxations.
- **Size limits (S).** Measured, saying where exact stops.
- **Release.**

### 1.19.0: trading conditions and discrete allocation

- **Trading conditions:** a minimum trade size, at most k trades, and a fixed cost per trade.
- **Discrete allocation:** weights to whole units (shares, contracts, increments of spend)
  within a budget. Greedy, as PyPortfolioOpt's, and exact by branch and bound, long and
  short, with lot sizes.

Verified: PyPortfolioOpt's greedy allocation, and enumeration on small problems.

Tasks:

- **RFC (S).** Trading conditions, and discrete allocation's input and result.
- **Trading conditions (M).** A minimum trade size, at most k trades, and a fixed cost per
  trade.
- **Discrete allocation (M).** Whole units from weights, prices and a budget: greedy, as
  PyPortfolioOpt's, and exact; long and short; with lot sizes and the cash left over.
- **Docs (S).** Pages for trading conditions and discrete allocation.
- **Examples (M).** `examples/discrete_allocation.rs`, and the Excel add-in's beta.
- **Release.**

### 1.19.1: the branching rule

Tasks:

- **Node order (S).** Branching and node-selection rules compared on the benchmark set, and
  the internal default chosen by the gap closed per second.
- **Release.**

### 1.20.0: the conic backend and entropic risk

Open decision 2 comes first: Clarabel behind `conic`, or an in-house solver.

- **EVaR, EDaR, RLVaR, RLDaR and the entropic risk measure,** behind `conic`.
- **The solver's tolerance in each report.**

Verified: Riskfolio-Lib with Clarabel at tight tolerance, and MOSEK where a licence allows;
skfolio for EVaR and EDaR.

Tasks:

- **Decision 2 (S).** From 1.11.1's prototype: Clarabel behind `conic`, or in-house.
- **Conic backend (M).** The problem form's cones passed to the solver, its tolerance in the
  report, and the feature off by default.
- **EVaR and entropic risk (M).**
- **EDaR, RLVaR and RLDaR (M).**
- **Reference fixtures (M).** Riskfolio-Lib with Clarabel at tight tolerance, MOSEK where a
  licence allows, and skfolio.
- **Docs (S).** Pages for the conic measures, with each one's tolerance.
- **Release.**

### 1.20.1: conic tolerances

Tasks:

- **Tolerances per measure (S).** The tolerance each measure needs to match the references
  at their tight settings, measured and documented on its page.
- **Release.**

### 1.21.0: Kelly, robust mean-variance and second-order caps

- **Kelly** (log utility), with risk constraints.
- **Worst-case mean-variance** with box and ellipsoidal uncertainty sets, given, or estimated
  by 1.26.0's bootstrap once it lands.
- **Second-order caps,** such as a volatility cap under another objective, and market impact
  (trades to the power 3/2) for 1.30.0.

Verified: Riskfolio-Lib with Clarabel at tight tolerance.

Tasks:

- **RFC (S).** Kelly, uncertainty sets as input, and second-order caps.
- **Kelly (M).** Log utility, with risk constraints.
- **Worst-case mean-variance (M).** Box and ellipsoidal sets, given, and from 1.26.0's
  bootstrap once it lands.
- **Second-order caps (S).** Volatility caps under other objectives.
- **Market impact (S).** Trades to the power 3/2, for 1.30.0.
- **Docs (S).** Pages for Kelly and robust optimization, and the migration guide from
  Riskfolio-Lib.
- **Examples (M).** `examples/robust.rs`, and the forecast-ensemble app.
- **Release.**

### 1.21.1: Kelly at scale

Tasks:

- **Size limits (S).** Kelly and worst-case mean-variance timed at each benchmark size
  through the conic backend, with their limits listed.
- **Release.**

### 1.22.0: priors, views and entropy pooling

- **A `Prior`,** scenarios with probabilities or moments, that any method takes.
- **Entropy pooling** (Meucci, 2008): views on means, volatilities, correlations, rankings
  and CVaR, as equalities or inequalities, solved through its dual by Newton's method.
- **Opinion pooling:** several priors, with confidences.

Verified: Riskfolio-Lib and skfolio (entropy pooling), Meucci's published code, skfolio
(opinion pooling).

Tasks:

- **RFC (S).** The `Prior` type, and how methods take it.
- **Priors (M).** Scenarios with probabilities, or moments, accepted by every method.
- **Entropy pooling (L).** The relative-entropy problem through its dual, by Newton's method
  with a safeguarded line search, for equality and inequality views.
- **Views (M).** Means, volatilities, correlations and rankings, and CVaR by repeated pooling.
- **Opinion pooling (S).**
- **Reference fixtures (M).** Riskfolio-Lib, skfolio and Meucci's code.
- **Docs (S).** Pages for priors and entropy pooling, and the migration guide from skfolio.
- **Examples (S).** `examples/views.rs`, and an entropy-pooling notebook.
- **Release.**

### 1.22.1: entropy pooling hardened

Tasks:

- **A fuzz target (S).** Random views, consistent and contradictory, through entropy
  pooling: each result meets its views, or fails with an error that names the ones that
  conflict.
- **Release.**

### 1.23.0: Black-Litterman on factor views and on any prior

- **Black-Litterman** on factor views (augmented and Bayesian), and on any prior.

Verified: Riskfolio-Lib (factor views).

Tasks:

- **RFC (S).** Factor views, and Black-Litterman on a `Prior`.
- **Black-Litterman on factor views (M).** Augmented and Bayesian.
- **Black-Litterman on any prior (S).**
- **Docs (S).** Black-Litterman's new forms.
- **Release.**

### 1.23.1: one posterior

Tasks:

- **One posterior (S).** 1.0's model and the new forms compute their posterior through one
  path, with 1.0's bits unchanged.
- **Release.**

### 1.24.0: codependence, linkage and measures in the splits

- **Codependence:** Spearman, Kendall, distance correlation, mutual information and variation
  of information, lower tail dependence, Gerber.
- **Linkage:** weighted, centroid and median besides today's four, and optimal leaf ordering.
  DBHT under open decision 11.
- **Any risk measure for the splits** in HRP and HERC.

Verified: Riskfolio-Lib (HRP and HERC with each measure and codependence), SciPy (linkage,
leaf ordering).

Tasks:

- **RFC (S).** Codependence and linkage settings, and measures in the splits.
- **Codependence (M).** Spearman, Kendall, distance correlation, mutual information and
  variation of information, lower tail dependence and Gerber, each with its distance.
- **Linkage and leaf ordering (M).** Weighted, centroid and median linkage, and optimal leaf
  ordering, matching SciPy.
- **Risk measures in the splits (M).** HRP and HERC with any measure.
- **Reference fixtures (M).** Riskfolio-Lib and SciPy.
- **Docs (S).** Pages for codependence and linkage.
- **Release.**

### 1.24.1: clustering at scale

Tasks:

- **Size limits (S).** The new linkages and optimal leaf ordering timed past 1,000 assets,
  with their limits listed.
- **Release.**

### 1.25.0: NCO, Schur complementary allocation and HCAA

- **New methods:** NCO, with any method inside the clusters and across them; Schur
  complementary allocation (Cotton, 2024), which runs from HRP to min variance; HCAA
  (Raffinot, 2017).

Verified: Riskfolio-Lib (NCO), skfolio (Schur complementary allocation, NCO).

Tasks:

- **RFC (S).** The three methods and their settings.
- **NCO (M).** Any method inside the clusters and across them.
- **Schur complementary allocation (M).**
- **HCAA (S).**
- **Reference fixtures (M).** Riskfolio-Lib and skfolio.
- **Docs (S).** Pages for NCO, Schur complementary allocation and HCAA.
- **Examples (M).** `examples/hierarchical.rs`, and the rebalancer.
- **Release.**

### 1.25.1: the seeded generator

Internal groundwork for 1.26.0: no API.

Tasks:

- **A counter-based generator (S).** Written in cutup, with the same stream on every platform
  and no dependency.
- **Release.**

### 1.26.0: resampling and uncertainty sets

- **Randomness** inside cutup from 1.25.1's counter-based generator, with the seed in the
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

Tasks:

- **RFC (S).** Seeds, and which methods take one.
- **Bootstraps and uncertainty sets (M).** Stationary, circular and moving blocks, and box and
  ellipsoidal sets for the means and the covariance.
- **Resampling (M).** Michaud's frontier and weights, after the patent check.
- **Distributionally robust CVaR (M).** Over a Wasserstein ball, as an LP.
- **Copula scenarios (M).** Gaussian and Student-t copulas with empirical marginals.
- **Random portfolios (S).** Uniform over the constraints, by hit-and-run.
- **Near-optimal centering: a study (S).**
- **Reference fixtures (M).** Riskfolio-Lib, skfolio and Finalytics.
- **Docs (S).** Pages for resampling and uncertainty sets, and how seeds reproduce results.
- **Examples (M).** `examples/resampling.rs`, and the campaign allocator's second version.
- **Release.**

### 1.26.1: warm starts and rolling updates

Tasks:

- **Warm starts everywhere (M).** Across rolling windows, frontier points, resampled draws and
  branch-and-bound nodes.
- **Rolling updates (M).** Means and covariances updated by adding a period and dropping one,
  recomputed at intervals to bound drift, in a fixed order.
- **Release.**

### 1.27.0: `parallel`, batches and sessions

- **A `parallel` feature** for rolling windows, frontiers, resampling, cross-validation
  folds, branch and bound and batches, with results identical to serial ones.
- **A batch API:** many methods or many portfolios on one data set, sharing estimates and
  factorizations.
- **Sessions for repeated solves:** update the expected returns or the current weights and
  re-solve warm, the intraday case.

Tasks:

- **RFC (S).** `parallel`, batches and sessions.
- **`parallel` (M).** Threads for windows, frontiers, resampling, folds, nodes and batches,
  with results bit-identical to serial ones.
- **Batches (M).** Many methods or portfolios on one data set, sharing estimates and
  factorizations.
- **Sessions (M).** A solver state re-solved warm after new expected returns or current
  weights.
- **Docs (S).** Pages for batches, sessions and `parallel`.
- **Examples (M).** `examples/batch.rs`, and the risk report from the CLI and Python.
- **Release.**

### 1.27.1: sparse LU, wasm SIMD and the targets

Done when, on the benchmark VM, with targets to confirm on its first run:

- `MinVariance` with bounds at 1,000 assets within 0.1 s;
- `MinCvar` at 500 assets and 1,000 scenarios within 0.2 s;
- ten years of daily rolling min variance on 100 assets within 2 s on one thread;
- serial and parallel results equal bit for bit.

Tasks:

- **Sparse LU (L).** In the simplex, with Forrest-Tomlin updates, for large scenario programs.
- **wasm (S).** SIMD128 builds, and the 1 MB budget.
- **The targets (S).** Measured on the benchmark VM, with the README's size limits redone.
- **Release.**

### 1.28.0: missing data and a period index

- **Missing values** under a policy: drop the periods, estimate pairwise and repair to
  positive semidefinite, or use the longest common history. Assets with shorter histories by
  Stambaugh's method. Scenario measures use complete periods.
- **An optional period index,** timestamps or labels, carried through rolling windows and
  evaluation, and periods per year for annualized statistics.

Verified: pandas' pairwise covariance, and fixtures by hand for each policy.

Tasks:

- **RFC (S).** Missing-data policies, and the period index.
- **Missing values (M).** NaN accepted under a policy: dropped periods, pairwise estimates
  repaired to positive semidefinite, or the longest common history.
- **Shorter histories (M).** Stambaugh's method.
- **Period index (S).** Timestamps or labels through rolling windows and evaluation, and
  periods per year for annualized statistics.
- **Reference fixtures (S).** pandas' pairwise covariance, and each policy by hand.
- **Docs (S).** Pages for missing values and the period index.
- **Examples (S).** `examples/missing_data.rs`.
- **Release.**

### 1.28.1: missing data hardened

Tasks:

- **A fuzz target (S).** Patterns of missing values through every policy and every method.
- **Release.**

### 1.29.0: Arrow

- **Arrow interchange** behind `arrow`, which the Python package uses for pandas, polars and
  pyarrow input without copies.

Tasks:

- **RFC (S).** The `arrow` feature and the types it takes.
- **Arrow (M).** Record batches in and out without copies, behind `arrow`, for the Python
  package.
- **Docs (S).** The Arrow page.
- **Examples (S).** A notebook loading pandas and polars data.
- **Release.**

### 1.29.1: no copies, tested

Tasks:

- **Copies counted (S).** Tests that count allocations, showing Arrow input reaches the
  solver without a copy for each type `arrow` takes.
- **Release.**

### 1.30.0: costs and turnover on every method

- Turnover caps and penalties and proportional costs on every method that takes current
  weights, the scenario methods included.
- Per-asset buy and sell costs, buy and sell turnover separately, tiered costs (piecewise
  linear and convex), market impact (with `conic`), the spread, borrow and holding costs on
  shorts, and limits on trades as a fraction of volume.
- No-trade bands: trade only the assets outside them.

Verified: cvxportfolio's cost models on single-period problems, PyPortfolioOpt's
`transaction_cost`, and MATLAB's buy and sell semantics by hand.

Tasks:

- **RFC (S).** The cost models and their settings.
- **Turnover and costs everywhere (M).** On every method that takes current weights, the
  scenario methods included.
- **Buy and sell (S).** Separate costs, and one-way turnover caps.
- **Tiered costs (S).** Piecewise linear and convex.
- **Spread and borrow (S).**
- **Market impact (S).** 1.21.0's term, with `conic`.
- **Participation limits (S).** Trades as a fraction of volume, from prices and the portfolio's
  value.
- **No-trade bands (S).**
- **Reference fixtures (M).** cvxportfolio, PyPortfolioOpt, and MATLAB's semantics.
- **Docs (S).** Trading recipes: costs, turnover, no-trade bands and participation.
- **Examples (S).** `examples/rebalance.rs` extended to the new costs, and the rebalancer using
  them.
- **Release.**

### 1.30.1: costs hardened

Tasks:

- **Costs in the fuzz targets (S).** Each cost model at its extremes, through every method
  that takes current weights.
- **Release.**

### 1.31.0: walk-forward evaluation and cross-validation

- **Walk-forward evaluation** on returns you pass in:
  - rebalancing every k periods, on index dates, or past a drift threshold;
  - weights drifting between rebalances;
  - costs, management fees, and performance fees with a high-water mark;
  - cash.

  Out come returns, weights, turnover and costs over time.
- **Cross-validation,** walk-forward and combinatorial purged with an embargo, with scores,
  and a grid search over method settings: closures in Rust, scikit-learn's `GridSearchCV` in
  Python.

Verified: skfolio (cross-validation), cvxportfolio (backtests of single-period policies with
matched costs).

Tasks:

- **RFC (S).** The evaluation API and its result.
- **Walk-forward evaluation (L).** Schedules by period count, dates or drift; weights drifting
  between rebalances; costs; management fees, and performance fees with a high-water mark;
  cash.
- **Cross-validation (M).** Walk-forward, and combinatorial purged with an embargo.
- **Grid search (S).** Over method settings, by closures.
- **The graphical lasso's penalty (S).** Chosen by cross-validation, as 1.16.0 left for this
  release.
- **Reference fixtures (M).** skfolio's cross-validation, and cvxportfolio's backtests with
  matched costs.
- **Docs (M).** A walk-forward tutorial, and pages for cross-validation and grid search.
- **Examples (M).** `examples/evaluate.rs`, and the evaluation notebooks.
- **Release.**

### 1.31.1: evaluation at speed

Tasks:

- **Evaluation's speed (S).** Walk-forward on 1.26.1's warm starts and rolling updates,
  timed against 1.27.1's two-second target.
- **Release.**

### 1.32.0: stacking, pre-selection and more statistics

- **Stacking:** methods combined by their out-of-sample results.
- **Pre-selection:** drop correlated assets, keep the top k by a measure, keep the
  non-dominated.
- **More statistics:** Sortino, Calmar and Omega ratios; the information ratio; VaR,
  historical, Gaussian and Cornish-Fisher; skewness and kurtosis; the tail ratio; up and down
  capture; the hit rate; the probabilistic and deflated Sharpe ratios; the effective number
  of bets; realized factor attribution.

Verified: skfolio (measures), and the published formulas.

Tasks:

- **RFC (S).** Stacking, pre-selection and the new statistics.
- **Stacking (M).**
- **Pre-selection (S).**
- **More statistics (M).** Sortino, Calmar and Omega ratios, the information ratio, VaR three
  ways, skewness and kurtosis, the tail ratio, capture ratios, the hit rate, the probabilistic
  and deflated Sharpe ratios, and the effective number of bets.
- **Realized factor attribution (S).**
- **Reference fixtures (M).** skfolio's measures, and the published formulas.
- **Docs (M).** Pages for the new statistics, and the second comparison report on the
  benchmark pages.
- **Release.**

### 1.32.1: statistics hardened

Tasks:

- **Statistics in the fuzz targets (S).** Every new statistic on constant series, a single
  period and extreme values.
- **Release.**

### 1.33.0: extension points

- **Public traits** for your own covariance and expected-return estimators, priors and risk
  measures (a value and a subgradient, or linear rows), usable in every method, and for smooth
  convex objectives (a value, a gradient, and a Hessian if you have one) over cutup's
  constraints.
- **Python callables** for them, slower and documented as such.
- **An RFC per trait** on whether it's sealed: an open trait can gain methods only with
  defaults.

Verified: a built-in reimplemented through the traits, compared bit for bit.

Tasks:

- **RFCs (S).** One per trait, on whether it's sealed and which of its methods have defaults.
- **Estimator traits (M).** Covariance, expected returns and priors.
- **Risk-measure trait (M).** A value and a subgradient, or linear rows, usable by `MeanRisk`
  and the cutting planes.
- **Smooth objectives (M).** A value, a gradient and an optional Hessian, minimized over
  cutup's constraints.
- **Built-ins through the traits (S).** One of each reimplemented and compared bit for bit.
- **Docs (S).** An extension guide: your own estimator, risk measure and objective.
- **Examples (S).** `examples/custom_measure.rs`.
- **Release.**

### 1.33.1: the extension guide filled in

Tasks:

- **The guide from its first users (S).** The extension guide filled in from the first
  estimators, measures and objectives written outside cutup, with an example for each
  trait.
- **Release.**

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
releases it needs. The docs site (Track F) and the apps (Track G) are scheduled as each
release's docs and examples tasks; the other tracks by [phase](#phases).

### Track A: Python

Goal: `pip install cutup` gives Python users everything the crate does, faster than the cvxpy
libraries, in an API they already know.

- **Package.** `cutup` on PyPI, held since 2026-11-30 by a placeholder, 0.0.1, until the
  first alpha. Built with PyO3 and maturin as `abi3-py310` wheels, so one wheel per platform
  covers CPython 3.10 to 3.14, plus free-threaded builds for 3.13t and 3.14t.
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
  The bare `cutup` belongs to an unrelated package from 2015, and stays with it. It grows out
  of `apps/campaigns/wasm`.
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

- A `cutup` binary: `allocate`, `frontier`, `stats`, `rolling`, `evaluate` (with 1.31.0),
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
- **Operations:** limits per request from 1.3.0 (size, iterations, deadline), as the campaign
  app has; health and readiness checks; Prometheus metrics; structured logs with `tracing`.
- **Deployment:** stateless, as a distroless container that runs as non-root, with a Helm
  chart and a compose file. Authentication is the gateway's job.
- **Load-tested** on the benchmark VM, with throughput and latency published.
- **Security:** a threat model in `SECURITY.md`, and its request parsing fuzzed.

### Track F: docs site

Goal: a quant or an engineer goes from nothing to weights in five minutes in their own
language, and a reviewer finds the math, the tests and the limits of every method.

- **Stack.** Next.js on Vercel, with Fumadocs, decided on 2026-12-10 in place of Starlight,
  so that the site and the sample app are one stack: MDX with client components for the
  wasm demos, KaTeX for the math, Fumadocs' built-in search, and static pages. It's in
  `apps/docs`, and a crate there runs the pages' Rust snippets as doctests.
- **Domain.** cutup.thinkjrs.dev for now: a CNAME to Vercel where thinkjrs.dev's DNS is, and
  no domain to buy. A domain of its own can come later, with redirects.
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
  sizes a release names, such as 1.4's linear algebra and 1.5.0's factor models at 5,000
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
  1.4.0, when every target gives the same bits.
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
- **Support policy.** A minor per feature, with one to three patches after it; 1.x
  supported for 12 months after 2.0; the MSRV policy, as now; the JSON format's
  compatibility promise; and response times for security reports in `SECURITY.md`.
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
| 0. Setup | December 2026 | | Open decision 8; CI on Windows, macOS and arm64; trusted publishing from CI; governance files; the benchmark harness's skeleton; the names held | The decisions are recorded here |
| 1. Reach | Q1 2027 | 1.0.3 to 1.4.3 | The Python beta, on 1.0's features and reports; the docs site and playground; the CLI; the benchmark VM's first run | `pip install cutup` works on every tier-1 platform, the docs are live, and the first benchmark report is out |
| 2. Desk essentials | Q2 2027 | 1.5.0 to 1.14.1 | Python 1.0; npm 1.0; the service; notebooks; the dashboard; the PyPortfolioOpt shim for what exists; the first comparison report | A desk-style problem runs end to end from Python: 5,000 assets on a vendor-style factor model, with linear constraints and neutrality |
| 3. Breadth | Q3 2027 | 1.15.0 to 1.21.1 | The C ABI and samples; the Excel add-in's beta; the validation pack; a JOSS submission | PyPortfolioOpt parity, except cvxpy's custom objectives (1.33.0), and the migration guide complete |
| 4. Depth | Q4 2027 | 1.22.0 to 1.27.1 | The rebalancer; the campaign app's second version; the conformance suite | Riskfolio-Lib's and skfolio's measures, priors and hierarchical methods covered |
| 5. Workflow | Q1 2028 | 1.28.0 to 1.33.1 | Evaluation notebooks; the second comparison report | The parity page is all ✅ or Not planned |
| 6. 2.0 | Q2 2028 or later | 2.0 | Long-term support for 1.x | |

## Open decisions

Agreed on 2026-11-30: the plan as a whole, with one basic VM for benchmarks instead of a
fleet across three clouds, MIT kept, and Starlight for the docs, which became Next.js on
2026-12-10. Re-cut on 2026-12-02 into
a minor per feature, each followed by one to three patches.

| # | Decision | Options | Recommendation | By |
| --- | --- | --- | --- | --- |
| 1 | Licence | MIT; MIT OR Apache-2.0 | Decided: MIT, as now | Done |
| 2 | Conic solver | Clarabel behind `conic`; in-house; both | Clarabel behind `conic`: pure Rust, Apache-2.0, and cvxpy's default solver. Use it as a test oracle everywhere, and go in-house only where benchmarks or wasm size call for it | Prototype in 1.11.1, decide by 1.20.0 |
| 3 | Linear algebra | nalgebra 0.35; faer; LAPACK as a feature | Decide on the benchmark VM's numbers for accuracy, speed and determinism: faer if it wins from 500 assets and a fixed-kernel mode keeps the guarantee | 1.4.1 |
| 4 | Integer problems | out of scope, as 1.0 said; in-house branch and bound | In, with documented limits and gaps. Desks expect cardinality, and skfolio, Riskfolio-Lib and MATLAB have it | 1.18.0 |
| 5 | Evaluation in the crate | in; a separate crate; out | In, as pure computation, with no feeds or simulator | 1.31.0 |
| 6 | Names | PyPI `cutup`; npm `cutup` (unused since 2015), `@cutup/core` or `@thinkjrs/cutup`; a docs domain | Decided on 2026-11-30: `cutup` on PyPI, held by a placeholder, 0.0.1; `@cutup/core` under the npm organization `cutup`, without asking for the bare name; the docs at cutup.thinkjrs.dev for now | Done |
| 7 | Docs stack | Starlight; Docusaurus; Nextra; Fumadocs; mdBook | Decided on 2026-12-10: Next.js with Fumadocs on Vercel, in place of Starlight | Done |
| 8 | Repository layout | one repository; several | One, with the bindings, apps, docs and benchmarks, so a change and its bindings land together | Phase 0 |
| 9 | Benchmark spend | one VM; three clouds; metal | Decided: one basic VM, created for each run, and a university HPC cluster if access comes through | Done |
| 10 | manylinux floor | 2_28 (RHEL 8); 2014 (RHEL 7) | 2_28, and 2014 only if a user needs it | Phase 1 |
| 11 | DBHT linkage | build it; skip it | Skip until asked: planar filtered graphs are a lot of code for one linkage | 1.24.0 |
| 12 | Multi-period optimization | in 1.x; after 2.0 | After 2.0, if asked | |
| 13 | Commercial support | none; offered | Decide after Phase 2: procurement at large firms often wants a vendor | Phase 2 |
| 14 | Long-term support for 1.x | 6, 12 or 24 months | 12 months after 2.0 | 2.0 |
| 15 | The dependency floors job's nightly | pinned to a date; floating | Floating, and pinned the day a nightly breaks it, since a pin has to be bumped by hand | 1.0.3 |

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
