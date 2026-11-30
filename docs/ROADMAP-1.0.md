# cutup release plan: 0.3.x to 1.0.0

Status: done · Last updated: 2026-11-30 · Shipped: 1.0.0

This plans the releases from 0.3.0 to 1.0.0. They've all shipped, so it's kept as a record.
The plan from 1.0.0 to 2.0.0 is [`ROADMAP.md`](ROADMAP.md).

## Release rules

- **Breaking changes go in 0.3.0 only.**
  - Before 1.0, Cargo treats 0.3.1 as compatible with 0.3.0, so anyone who
    depends on `cutup = "0.3"` gets every 0.3.x on their next
    `cargo update`.
  - A breaking change in 0.3.1 or later would break their build.
  - Every release after 0.3.0 is additive, and none changes a default.
- **One theme per release.** Removal, cleanup and features ship separately,
  so each CHANGELOG entry has one theme and each release is easy to bisect.
- **1.0.0 is a freeze, not a feature release.** It's tagged when 0.3.x has
  gone a few releases without needing a breaking change. The API at that point
  becomes 1.0.0.
- **Every release** passes the full suite on stable and on the MSRV, clippy
  and `cargo doc` with `-D warnings`, the reference drift checks, and three
  property runs at `PROPTEST_CASES=50000`.

## Releases

| Release | Theme | Breaking |
| --- | --- | --- |
| 0.3.0 | Remove the deprecated API, make every breaking change planned before 1.0, add `.covariance(..)` to `Hrp` and `Herc`, and move to MSRV 1.85 with edition 2024 | Yes |
| 0.3.1 | Structure and tooling: split `lib.rs` into modules, a correlation underflow fix, tidying, and CI checks | No |
| 0.3.2 | Measurement: benchmarks, mutation testing and fuzzing | No |
| 0.3.3 | Portfolio statistics and `Weights::clean` | No |
| 0.3.4 | Covariance input and estimators | No |
| 0.3.5 | Expected-return estimators and log returns | No |
| 0.3.6 | Efficient frontier and target volatility | No |
| 0.3.7 | Solver work: costs with a target return, LP speed | No |
| 0.3.8 | Group constraints | No |
| 0.3.9 | Rolling allocation and the `serde` feature | No |
| 0.3.10 | Sample campaign allocation app, native and WebAssembly | No |
| 0.3.11 | Deviation and drawdown risk: `MinMad`, `MinCdar` and their statistics | No |
| 0.3.12 | Finishing before the freeze: the campaign app's new methods, `MinCdar`'s warm start, and the docs 1.0 needs | No |
| 0.3.13 | Security, analysis and refactoring, with no change to the public API | No |
| Later 0.3.x or 1.x | NCO | No |
| 1.0.0 | API freeze, and the removal of the names deprecated in 0.3.0 | Yes |

This order is agreed. A release can still split or merge if it grows, as long
as each keeps one theme.

## 0.3.0: remove the deprecated API and make the breaking changes

### Removed

- `src/deprecated.rs` and its `pub use` in `lib.rs`:
  - the 21 `PortfolioAllocator::*_allocation*` methods;
  - `PortfolioAllocator::hrp_cluster_order`;
  - `run_portfolio_allocation`;
  - `MeanVarianceConfig`, `MeanVarianceObjective`, `MaxSharpeConfig`,
    `RiskParityConfig`, `HrpConfig` and `HercConfig`.
- **The tests that exist only for them:**
  - the `deprecated_methods_match_their_replacements` property;
  - the `run_portfolio_allocation` tests;
  - the `hrp_cluster_order` test;
  - the `compile_fail` doctests in `deprecated.rs`.
- **README:** the two upgrade tables from 0.2.8 move into the "Upgrading from
  0.2" section described under PRs below, and link to the 0.2.8 docs on
  docs.rs, which keep the deprecation notes.
- **CHANGELOG:** a `### Removed` section.

### Breaking changes

1. **`CovarianceConfig` setters.** `with_shrinkage` and `with_regularization`
   become `shrinkage` and `regularization`, matching every other setter, and
   its fields become private.
2. **`InverseVolatility` and `InverseVariance` lose `#[non_exhaustive]`.**
   Then `&InverseVolatility` works the way `&EqualWeight` does. Removing the
   attribute isn't breaking in itself, but it belongs with this cleanup.
3. **`Weights::to_hashmap` is removed.** It's left over from when results
   were `HashMap`s; `iter()` and `into_vec()` cover the same ground.

### Carried over from the earlier plan

The earlier plan had these for 0.3.0 too, and they're agreed. Each is
breaking, so 0.3.0 is the only release before 2.0 that can make it.

4. **`PortfolioAllocator` becomes `Returns`.** It holds the data, not a
   method, now that methods are values.
   - `PortfolioAllocator` stays as a deprecated alias through 0.3.x, so
     upgrading to 0.3.0 doesn't also force a rename.
   - The returns constructor is `Returns::new`, since `Returns::from_returns`
     repeats itself, with `new_flat` and, with the `nalgebra` feature,
     `from_matrix`. `from_returns` stays as a deprecated name for `new`; the
     flat and matrix forms were never released under their old names.
   - Both deprecated names live in `src/deprecated.rs`. 1.0.0 deletes the
     file, the one removal in 1.0.0, and each deprecation note says so.
5. **Plain Rust inputs; nalgebra becomes internal.**
   - Constructors take `&[f64]` in row-major order with the asset count, or
     `&[Vec<f64>]` rows, instead of a `DMatrix`.
   - An optional `nalgebra` feature adds constructors from `DMatrix<f64>` and
     a conversion from `Weights` to `DVector<f64>`, documented as tracking
     nalgebra's version. Vectors going in need no feature: the setters take
     `impl Into<Vec<f64>>`, which `v.as_slice()` satisfies, and the orphan
     rule rules out a `From<DVector<f64>> for Vec<f64>` in cutup.
   - Then a nalgebra major release never forces a cutup major after 1.0.
6. **Asset labels.**
   - `Returns::labeled([..])` names the columns, without `with_`, like every
     other setter. Without labels, they're named `"0"`, `"1"`, …, so there's
     one code path.
   - `Weights` carries the labels, with `weight("SPY")`, `weights["SPY"]`,
     `labels()` and `labeled()`, which iterates over `(label, weight)` pairs.
     The sample app returns weights keyed by campaign name.
   - `iter()`, indexing and `as_slice()` still go by column, as for a slice,
     so labels were added without changing `Weights`' iteration type.
   - Every setting that names an asset takes an `Asset`, a column or a
     label: `View::absolute` and `View::relative`, and
     `WeightBounds::asset(..)` for one asset's bounds. Every setting with a
     value per asset takes `PerAsset` values, in column order or as pairs of
     an asset and its value: bounds, market weights, view portfolios, current
     weights, expected returns, risk budgets and transaction costs.
   - New errors: `UnknownAsset` and `DuplicateAsset`.
7. **Standard traits on every public type.**
   - `Debug`, `Clone` and `PartialEq` everywhere, including `Returns`, `Default`
     on every method value with a sensible default, and `Copy` where it's free,
     such as `Linkage`. `MeanVariance`, `BlackLitterman` and `View` have no
     `Default`: they need an objective, market weights or a view.
   - `Send + Sync`, asserted by a compile-time test in `tests/integration.rs`.
   - `Display` for `Weights`, as a labeled table, and `IntoIterator` by value.
   - Checked against the Rust API guidelines: C-COMMON-TRAITS, C-GETTER,
     C-CONV, C-ITER, C-SEND-SYNC and C-GOOD-ERR.
8. **Settled `CutupError` payloads.**
   - Each variant's fields are fixed before 0.3.0. Errors about one asset at
     allocation time name it by column and label: `ZeroVariance`,
     `NonFiniteWeight` and the new `InvalidAssetValue`. `DimensionMismatch`
     names its setting, and `UnknownAsset` carries the `Asset` as given.
     `InfeasibleBounds` stays as sums, since it's about every asset at once,
     and `NonFiniteValue` and `NonPositivePrice` keep their row and column,
     since they're found before any labels exist.
   - The enum stays `#[non_exhaustive]`, so 1.x can add variants; changing a
     payload after 0.3.0 would be breaking. Variants aren't
     `#[non_exhaustive]`, so an `Allocation` of your own can build them.

### Added in this release

9. **`.covariance(..)` on `Hrp` and `Herc`**, with the `shrinkage` and
   `regularization` shortcuts every other covariance-based method has.
   - **Breaking:** `Hrp` and `Herc` lose `Copy` and `Eq`, since a
     `CovarianceConfig` holds `f64`s. They keep `Debug`, `Clone`,
     `PartialEq` and `Default`.
   - **What it changes:** only the risk split, meaning the cluster variances
     and the inverse-variance weights within clusters. The hierarchy, and so
     `Hrp::cluster_order`, stays on the sample correlations. That's what
     riskfolio-lib (`method_cov="shrunk"`) does. PyPortfolioOpt's `HRPOpt`
     ignores `cov_matrix` when it's given the returns. Shrinking toward a scaled
     identity also pulls the correlations toward zero, so it could reshape the
     tree.
   - **Constant assets** still return `ZeroVariance`, even with shrinkage:
     their correlation distance is undefined whatever the covariance.
   - **Reference cases:**
     - HRP against riskfolio-lib's `HCPortfolio.optimization(model="HRP",
       rm="MV", method_cov="shrunk", dict_cov={"alpha": λ},
       leaf_order=False)`. `leaf_order=False` matches the tree's plain leaf
       order, which cutup and PyPortfolioOpt use; riskfolio's default applies
       SciPy's optimal leaf ordering.
     - Cross-checked against PyPortfolioOpt's `HRPOpt` steps, its linkage,
       `_get_quasi_diag` and `_raw_hrp_allocation`, run on the sample
       correlations and the adjusted covariance.
     - HERC against riskfolio-lib with the same shrunk covariance.
     - Regularization, which riskfolio has no option for, through its
       `custom_cov` with the adjusted matrix computed in NumPy.
     - sklearn's `ShrunkCovariance`, which riskfolio uses, divides by `n`
       rather than `n − 1`. HRP and HERC weights don't change when the
       covariance is scaled, so shrinkage still matches; regularization
       depends on scale, so its cases pass the `n − 1` matrix.
     - Three λ values on four existing datasets, including the singular and
       ill-conditioned ones, with single linkage, plus a Ward HRP case, fixed
       numbers of HERC clusters, and two ε values, alone and with shrinkage.
   - **Tests:** shrinkage changes the weights but not the cluster order, full
     shrinkage matches clustering with equal variances, invalid settings
     return `InvalidConfig`, and the HRP and HERC properties run with random
     shrinkage.

10. **MSRV 1.85 and edition 2024**, up from 1.78 and edition 2021.
    - **Why now:** raising the MSRV is breaking for anyone on an older
      compiler, so 0.3.0 is the only release before 1.0 that can do it. The
      MSRV set here holds through 0.3.x and into 1.0.
    - **What 1.85 brings:**
      - edition 2024, the current edition, which 1.85 is the first to support.
        Let chains (`if let Some(x) = a && x > 0`) need it too, but they're
        stable only from 1.88, so they stay off-limits while the MSRV is 1.85;
      - `#[expect(lint)]` (1.81), which warns once the lint it silences stops
        firing, in place of `#[allow]`;
      - the MSRV-aware dependency resolver (1.84), which picks dependency
        versions that build on the declared MSRV.
    - **Why 1.85 and not newer:** Debian 13 (trixie) ships rustc 1.85, so
      users who build with their distribution's compiler are covered. It's
      also well over a year old, past the six-month minimum lag of the MSRV
      policy.
    - **No dependency forces it:** the highest requirement among them is
      `matrixmultiply`'s 1.75.
    - **The work:**
      - `rust-version = "1.85.0"` and `edition = "2024"` in `Cargo.toml`;
      - the CI matrix moves from 1.78.0 to 1.85.0;
      - the step in `tests.yml` that regenerated `Cargo.lock` for the 1.78 job
        if it was in the version 4 format goes. 1.78 can't read version 4 and
        1.85 can. The committed lockfile is version 3, so the step never ran.
        The edition 2024 resolver doesn't change a committed lockfile; it
        picks versions that build on the MSRV only when the lockfile is
        regenerated or updated, so the 1.85 job is what catches a locked
        version that needs a newer Rust;
      - `cargo fix --edition` for the mechanical changes, in a commit of
        their own so the review can skip it;
      - the README's MSRV, and a CHANGELOG entry.

Done already in 0.2.7 and 0.2.8: methods as values, setters without `with_`,
long-only by default with `.allow_short()`, and the deprecation of the method
API.

### PRs

In this order, since later ones build on earlier ones:

- **PR A:** the removal.
- **PR B:** changes 1 to 3: the `CovarianceConfig` setters, the unit
  structs, and `Weights::to_hashmap`.
- **PR C:** change 10, MSRV 1.85 and edition 2024, so every later PR is
  written against the new edition.
- **PR D:** change 9, `.covariance(..)` on `Hrp` and `Herc`, after PR B has
  renamed the `CovarianceConfig` setters it builds on.
- **PR E:** change 5, plain inputs, so the rename and labels are built on the
  new constructors.
- **PR F:** change 4, `Returns` and the deprecated alias.
- **PR G:** change 6, asset labels.
- **PR H:** changes 7 and 8, the traits and error payloads, as the last pass
  over the public API.

The README gets an "Upgrading from 0.2" section covering every change above,
the removed methods, `with_` setters, `Returns`, plain inputs, labels and the
MSRV, and
the CHANGELOG a table from each 0.2 form to its 0.3 form.

## 0.3.1: structure and tooling

No API changes and no new features: the code is reorganized, checked more
strictly in CI, and one bug that makes HRP and HERC fail on tiny variances is
fixed. The old 0.3.2 tidying and CI tooling moved here, since they're the same
kind of release as the split.

### Split `lib.rs` (#34)

`lib.rs` was 5,500 lines. Each method's code lived there while its type lived
in `allocation.rs`. The split is pure moves, with no logic or API changes, so
the review checks only that.

- **Shared types:** `error.rs` (`CutupError`), `weights.rs` (`Weights`),
  `covariance.rs` (`CovarianceConfig` and the adjusted covariance), and
  `bounds.rs` (`WeightBounds`, `ReturnRange` and `interior_start`).
- **Methods:** one module per method under `methods/`, holding its type, its
  private solver code and its unit tests:
  - `equal_weight`, `inverse` (volatility and variance), `min_variance`,
    `mean_variance`, `max_sharpe`, `max_diversification`, `risk_parity`,
    `hrp` and `herc`;
  - `cvar`, `black_litterman` and `turnover` stay where they are.
- **`allocation.rs`** keeps the `Allocation` trait and its impls for `&A` and
  `Box<A>`.
- **`lib.rs`** keeps the crate docs, the module list and the re-exports.
- **Also needed:** `returns.rs` for `Returns`, its constructors and validation,
  and `methods/mod.rs` for the solver code several methods share, such as
  `long_only_weights`, `correlation` and HRP and HERC's cluster helpers. Unit
  test fixtures are in a test-only `test_support.rs`.

### Correlation underflow in HRP and HERC (#35)

- **The bug:** `correlation_distance` divides each covariance by
  `sqrt(σᵢᵢ·σⱼⱼ)`, and for variances near 1e-160 that product underflows to
  zero, so HRP and HERC fail with `NonFiniteCovariance`.
- **The fix:** `correlation_distance` divides each covariance by each
  volatility in turn, as `methods::correlation` and the other methods
  already do.
- **A cutoff:** variances below `f64::MIN_POSITIVE / f64::EPSILON`, about
  1e-292, still return `NonFiniteCovariance`. Below it, covariances between
  assets are subnormal and lose precision, and a cluster's inverse variances
  can sum past `f64::MAX`.
- **Weights:** returns between about 1e-81 and 1e-146 get weights instead of
  an error, matching the same data at unit scale. Other inputs move only by
  rounding, and all the reference cases still match.

### Tidying

- **Conversion leftovers:** the conversion to `allocate` left variables named
  `config` that hold method values, and clones that aren't needed. The tests
  named after the old methods were renamed in 0.3.0.
- **`docs/PLAN.md`:** fold anything still open into this document, and keep
  the rest as history or remove it.
- **`Cargo.toml`:** a description and keywords that fit a portfolio
  allocation crate.

### Tooling

- **Lint jobs in CI:** clippy and `cargo doc` with `-D warnings` on stable
  and the MSRV, and `cargo fmt --check` on stable, in `lint.yml`. They run
  on every PR and every push to `main` and `develop`, so they check the
  release rule for everything merged through a PR. A change made on a release
  branch is still checked by hand before tagging, since `main` is linted only
  once the tag is pushed. Beta and nightly stay test-only, so a new lint there
  doesn't fail a PR.
- **`#![forbid(unsafe_code)]`.** cutup has no `unsafe` code; this makes that
  a guarantee.
- **`cargo-semver-checks` in CI**, in `semver.yml`, against the newest
  release on crates.io, with and without features, so 0.3.x stays additive.
  It runs on every PR and every push to `main`, `develop` and release
  branches, since releases reach `main` without a PR. `tgrf` pushes only
  after tagging, so a change made on a release branch is checked before its
  tag only if the branch is pushed first. Moved here from the 1.0.0 list.
- **WebAssembly as a supported target:**
  - a CI build for `wasm32-unknown-unknown`, which already succeeds with no
    changes as of 0.2.8;
  - the unit, integration and reference tests run under wasm with
    `wasm-bindgen-test`, so anything that breaks only on wasm shows up here
    rather than in the sample app;
  - the property tests stay native, since `proptest` needs other features and
    a `getrandom` backend to build for wasm.
- **`cargo-deny`** for dependency licenses, security advisories, duplicate
  versions and sources, in `deny.yml`, configured by `deny.toml`:
  - licenses are limited to MIT, Apache-2.0 and Unicode-3.0;
  - every check also runs weekly on `main`, since advisories appear without
    anyone pushing;
  - RUSTSEC-2024-0436 is ignored: `paste` is unmaintained and comes in through
    `nalgebra` and `simba`. Dropping it takes `nalgebra` 0.35, which needs Rust
    1.89, above the MSRV, and it's a maintenance notice, not a vulnerability.

### PRs

Each is its own PR into `develop`, in this order:

- **#34:** the split (merged).
- **#35:** the correlation fix (merged).
- **#36:** tidying the conversion leftovers, `docs/PLAN.md` and `Cargo.toml` (merged).
- **#37:** lint jobs and `#![forbid(unsafe_code)]` (merged).
- **#38:** `cargo-semver-checks` (merged).
- **#39:** WebAssembly, the CI build and the tests under `wasm-bindgen-test` (merged).
- **#40:** `cargo-deny` (merged).

## 0.3.2: measurement

No API changes. These measure the code rather than change it, and each is
larger than the 0.3.1 tooling.

- **Benchmarks** with `criterion`, for the active-set solver, the LP, the
  clustering methods and risk parity, at 10, 100 and 500 assets. Moved here
  from the 1.0.0 list so 0.3.7's solver work is measured before and after.
  `docs/BENCHMARKS.md` has the 0.3.1 baseline:
  - `MinVariance` takes 18 s at 500 assets;
  - `MinCvar` was benchmarked only up to 100 assets, since at 200 its LP's
    phase 1 stalled on a degenerate vertex and returned `NotConverged`. It now
    starts from the equal-weight portfolio's worst scenarios, which fixes that
    and makes it 34 times faster at 100 assets.
- **Mutation testing** with `cargo-mutants`, which reports code changes that
  no test notices: weak assertions that coverage doesn't show. CI mutates the
  lines each PR changes, and the whole crate weekly; `docs/MUTATION.md`
  describes the setup and the mutants known to survive.
- **Fuzzing** of the constructors and setters with `cargo-fuzz`, to show no
  input panics. The `MinCvar` clamp panic from the #23 review is the kind of
  bug it finds. `fuzz/` has three targets, `returns`, `allocate` and
  `weights`, which CI builds on every PR and runs weekly; `docs/FUZZING.md`
  describes them and lists what they've found.

## 0.3.3: portfolio statistics and `Weights::clean`

- **`Returns::stats(&weights)`:** expected return, volatility, Sharpe ratio,
  diversification ratio, each asset's share of the variance, and CVaR at a
  given confidence, in a `PortfolioStats`. On `Returns`, like `cvar` and
  `allocate`, since it needs the data. They use the sample mean and
  covariance; 0.3.4 adds `stats_with` for a covariance config.
- **`Weights::clean(cutoff)`:** sets weights below `cutoff` to zero and
  rescales the rest to sum to 1, so results don't carry weights like 0.0003.
  PyPortfolioOpt's `clean_weights` only sets them to zero, and riskfolio-lib
  and skfolio don't clean weights after solving at all; skfolio's
  `threshold_long` and `threshold_short` keep small positions out in the
  solver, with a mixed-integer program. Rescaling keeps the sum at 1, so the
  result can be passed back as current weights, at the cost of moving weights
  at a bound just past it.

## 0.3.4: covariance input and estimators

Everything that sets the covariance a method uses goes on `CovarianceConfig`,
which every covariance-based method already takes, so a setting reaches all of
them at once and two methods on the same data can use different estimates.

- **Covariance input:** `CovarianceConfig::matrix(rows)`, `matrix_flat` and,
  with `nalgebra`, `from_matrix`, for a covariance estimate of your own in
  place of the sample covariance. It's checked for symmetry and positive
  semidefiniteness to rounding, and shrinkage and regularization apply on top.
- **Ledoit-Wolf**, which estimates the shrinkage intensity from the data
  rather than taking a fixed λ, toward the constant-variance (`μ·I`) and
  constant-correlation targets. It takes the place of a fixed λ: whichever is
  set last applies. Moved here from the 1.x candidates.
- **An exponentially weighted (EWMA) covariance**, and **semicovariance**, for
  downside risk, as bases in place of the sample covariance:
  `CovarianceConfig::exponentially_weighted(half_life)` or
  `exponentially_weighted_decay(λ)`, pandas' `ewm().cov()`, and
  `semicovariance()` below each mean or `semicovariance_below(threshold)`.
- **The Black-Litterman posterior covariance**,
  `Σ_BL = Σ + τΣ − τΣPᵀ(τPΣPᵀ + Ω)⁻¹PτΣ` ("note 2", deferred since 0.2.7):
  `BlackLitterman::posterior_covariance(&data)`, a `CovarianceConfig` to pass
  to a method's `covariance` setter.
- **Statistics under a covariance config:** `data.stats_with(&weights,
  &config)`, alongside the sample statistics of `data.stats`: the volatility,
  ratios and risk shares from the config's matrix, the expected return and
  CVaR from the returns.

## 0.3.5: expected-return estimators and log returns

Split from 0.3.4, so that release is about the covariance alone.

Each estimator is a method on `Returns` giving one expected return per asset,
to pass to `.expected_returns(..)`, like `BlackLitterman::expected_returns`.

- **Exponentially weighted mean:** `data.exponentially_weighted_mean(half_life)`
  and `exponentially_weighted_mean_decay(λ)`, pandas' `ewm().mean()`, the mean
  the 0.3.4 exponentially weighted covariance uses.
- **CAPM returns:** `data.capm_returns(market_weights, risk_free_rate)`, the
  risk-free rate plus each asset's beta to the market portfolio times the
  market's excess return, as PyPortfolioOpt's `capm_return`. The equilibrium
  returns `δΣw` were already public as `BlackLitterman::prior_returns`, so
  there's no `implied_returns`.
- **James-Stein and Bayes-Stein:** `data.james_stein_mean()`, shrinking the
  sample means toward their average with riskfolio-lib's intensity clamped to
  `[0, 1]`, and `data.bayes_stein_mean()`, toward the minimum variance
  portfolio's mean, as Jorion (1986) has it, in correlation units.
- **Log returns:** `data.log_returns()`, a new `Returns` of `ln(1 + r)` with
  the same labels, computed with `ln_1p`. A return of −1 or below is the new
  `CutupError::TotalLoss`. Simple returns stay the default.

## 0.3.6: efficient frontier and target volatility

- **`data.frontier(&method, n)`:** `n` portfolios along the efficient
  frontier of any `MeanVariance`'s expected returns, covariance and bounds, at
  returns evenly spaced from the minimum variance portfolio's to the highest
  reachable: within the bounds long-only, the highest asset mean long-short.
  Each `FrontierPoint` carries its expected return, volatility and weights.
- **`MeanVariance::target_volatility(σ)`:** the highest expected return at a
  volatility of at most `σ`, PyPortfolioOpt's `efficient_risk`. Long-short in
  closed form; long-only by searching over the target return, whose range is
  bounded, rather than the risk aversion, then solving exactly on the last
  stretch. Past the highest-return portfolio's volatility it returns that
  portfolio, and below the minimum variance portfolio's it's the new
  `CutupError::TargetVolatilityOutOfRange`.

## 0.3.7: solver work

- **Costs with a target return:** transaction costs as a net-return target,
  `μᵀw − Σcᵢ|wᵢ − w₀ᵢ| ≥ ρ`, so `MeanVariance::target_return(..)` takes
  `.transaction_costs(..)` instead of returning `NotSupported`. Solved by a
  search on the target's multiplier, sharing its bracket and secant steps with
  the turnover cap's. Above the highest net return, from the simplex solver,
  it's `TargetReturnOutOfRange` with `lowest` −∞. A turnover penalty works
  with a target return too, added to the variance.
- **LP speed:** product-form LU updates in the simplex solver, refactoring
  once 32 eta matrices build up rather than every iteration. `MinCvar` went from 10.7 s to
  1.06 s at 500 assets, from 28 ms to 8.6 ms at 100 and from 46 µs to 39 µs
  at 10. Computing the
  reduced costs and their magnitudes in one pass over the columns was slower
  than nalgebra's two vectorized products, by 15% at 10 assets, so it's not
  done.
- **Degenerate starts in the LP:** after 10 pivots that don't move the
  solution, the simplex solver widens the basic variables' bounds by about
  `1e-7`, a different amount for each, and restores them at the optimum, with
  dual simplex pivots for any variable left beyond its bounds. Started with no
  scenario in its tail, `MinCvar` at 200 assets returned `NotConverged` after
  16 s under Bland's rule, and now solves in 0.1 s. `MinCvar` keeps its
  starting point, which is still faster. The turnover LP widens its bounds at
  100 and 200 assets too, but its time is in the QP, so it's no faster.
- **Factorization reuse** in the active-set solver: profiling `MinVariance`
  at 500 assets, 18 s a solve, put about two-thirds of its time in the
  symmetric eigendecomposition of each KKT solve. The solver now keeps a
  Cholesky factor of the covariance's block on the free weights, updated in
  `O(k²)` as a weight joins or leaves, and solves by the range-space method
  with a step of iterative refinement. A singular or nearly singular block
  still goes through the eigendecomposition. `MinVariance` went from 18.2 s to
  0.23 s at 500 assets, from 36.7 ms to 2.3 ms at 100 and from 31 µs to
  10.7 µs at 10. The changed rounding uncovered three things in the
  long-only target volatility: at the floor it stepped 2e-8 off the minimum
  variance portfolio, with a singular covariance the search could stop short
  of the highest-return portfolio at the floor, and on wasm weights a rounding
  off their bounds hid which assets were held. Variances within rounding of the
  target now count as at it, and weights within rounding of a bound as on it.
- **The target return's rounding tolerance:** `ReturnRange` moved a target
  within `1e-12 · max(|lowest|, |highest|)` of an end of the bounds' range of
  returns onto that end, so one mean far from the rest widened it even at an
  end that doesn't hold that asset, and a narrow frontier's inner points
  collapsed onto its last (raised in #61's review). Each end now rounds by
  `Σ|μᵢwᵢ|` of its own portfolio plus `|μₖ|` of the next asset a target just
  inside it moves into. That uncovered the solve's start, a mix of
  the lowest and highest return portfolios, which left the far asset free and
  failed near the top; it now slides the budget along the assets sorted by
  expected return, holding only neighbors.

## 0.3.8: group constraints

- **Caps and floors on groups of assets**, such as the ad channels on one
  platform: "search and shopping at most 40%", "video and social at least
  30%". `WeightBounds::group` takes the members by label or by column, and
  groups may overlap.
- **Solver work:** the bulk of this release. Moved here from the 1.x
  candidates.
  - The active-set solver takes two-sided limits on sums of weights, each
    through a slack variable for the sum that it holds at a limit and releases
    as it does a weight.
  - The simplex solver finds a start that meets every group, the least
    turnover into them, and the range of target returns, with the portfolios
    at each end read off its reduced costs.
- **Which methods:** `MinVariance`, every `MeanVariance` objective with or
  without rebalancing, and `Returns::frontier` through the active-set solver,
  then `MinCvar` through a multiplier for each group limit in its dual.

## 0.3.9: rolling allocation and `serde`

- **Rolling allocation:** `data.rolling(60).step(5).allocate(method)`
  recomputes any method's weights over rolling windows of the data, giving
  weights over time. Each window has its own result, and the last ends at the
  last period. Pure computation, not backtesting.
- **An optional `serde` feature** for `Weights`, bounds, covariance configs,
  every method and Black-Litterman, and `Serialize` for `CutupError` and
  rolling windows. Each method is an object whose keys are its builders, a
  format that doesn't follow the internals. Moved here from the 1.0.0 list,
  since the sample app's backends pass JSON.

## 0.3.10: sample campaign allocation app

A Next.js app in `apps/campaigns` that splits an ad budget across ad
platforms. The same Rust runs on Vercel as native serverless functions or in
the browser as WebAssembly, and a switch picks which. The crate's `include`
list keeps `apps/` out of the published package. With the crate, this release
adds the `ts-rs` feature and `Returns::period_count()`.

- **Model:** each ad platform is an asset, and the weights are shares of the
  budget.
  - **Returns:** a platform's return on a day is what a unit of spend bought
    there, for each of impressions, clicks, link clicks and views. Each is
    divided by its average over the request's platforms and days, and every
    method allocates once per metric.
  - **Days:** only days on which every chosen platform spent count.
  - **Caveat, stated in the app:** results are taken to grow in proportion to
    spend, so saturation isn't modeled.
- **Data:** a year of six platforms' daily spend and results, committed with
  every volume scaled by one constant, so the yields are real and the totals
  aren't.
- **Engine:** `engine/` holds the request and response types, the returns, and
  the calls to cutup. Its `respond(&str)` gives the JSON reply and its status
  to a JSON request, and both backends send it as it is.
  - **Methods:** a request takes any of cutup's methods as its `serde` JSON,
    with a frontier and rolling windows, each capped at 100 solves per
    metric.
- **Backends:**
  - **Native:** `api/allocate.rs` and `api/platforms.rs`, each a
    `vercel_runtime` 2 function on the `vercel-rust` runtime. They need Rust
    1.88, while the engine and the wasm wrapper keep 1.85.
  - **Browser:** `wasm/` wraps the engine with wasm-bindgen, taking and
    returning JSON strings rather than `JsValue`s.
- **Parity:** committed request fixtures and their replies, checked natively
  and on wasm with `wasm-bindgen-test-runner`, to 1e-14 of each number or of 1.
- **Frontend:**
  - **Engines:** one `Engine` interface over the server and a Web Worker
    running the wasm, which starts when the browser engine is picked.
  - **Timing:** each result says which engine answered, the round trip, and
    the engine's own time, from `server-timing` on the server.
  - **Types:** ts-rs generates the TypeScript types from the engine, committed
    and checked by an engine test.
  - **Charts:** each metric's weights and statistics, the efficient frontier,
    weights over rolling windows and the sample's weekly yields, each with a
    table view.
  - **Exports:** JSON and CSV.
- **Build:** `scripts/build-wasm.sh` builds the wasm with a size-optimized
  profile, `wasm-bindgen` and `wasm-opt`. It fetches the tools it lacks, so
  Vercel's build runs it, and `wasm-opt` takes the wasm from 908 KB to 605 KB.
- **CI:** the native workspace on stable, the engine and wrapper on 1.85 and
  on wasm, and the frontend's formatting, types, tests and full build.
- **Left for later:**
  - remembering each visitor's engine;
  - a table comparing methods side by side;
  - form controls for groups, rebalancing and Black-Litterman views, which
    the request's JSON already takes.

## 0.3.11: deviation and drawdown risk

Two measures of risk that don't square deviations, each with a method that
minimizes it and the statistic that measures it. Both are linear programs, so
they reuse the simplex solver behind `MinCvar`.

- **Statistics:** on `PortfolioStats`, and on `Returns` for each measure a
  method minimizes, as `Returns::cvar` is for `MinCvar`.
  - `mad()`, the mean absolute deviation around the mean;
  - `downside_mad(threshold)`, the mean shortfall below a minimum acceptable
    return, the first lower partial moment. Below the portfolio's own mean it
    would be half the MAD, so the threshold is fixed;
  - `cdar(β)`, the average of the worst `1 − β` of the drawdowns, with
    `max_drawdown()` and `average_drawdown()`.

  A drawdown is how far the running sum of the returns, from 0 before the
  first period, is below its highest so far. The returns are summed, not
  compounded, the form that keeps the programs linear. Each is checked
  against riskfolio-lib.
- **`MinMad`:** the portfolio with the lowest mean absolute deviation, or with
  `.downside(threshold)` the lowest mean shortfall below the threshold. Takes
  `.bounds(..)` with groups and `.target_return(..)`, as `MinCvar` does. Like
  `MinCvar`, it solves a dual with a row per asset rather than per period:
  the MAD is the most `Σₜ zₜ(rₜ − r̄)ᵀw` can be over `|zₜ| ≤ 1`, which scales
  the optimum but not the weights. `MinCvar`'s dual moved into `src/dual.rs`,
  which both build through.
- **`MinCdar`:** the portfolio with the lowest CDaR, with `.confidence(β)`,
  bounds, groups and a target return.
  - **Why not the full program:** it has about `2T` rows, and the benchmark
    before building on it took 86 to 96 seconds at 1,000 periods.
  - **Cutting planes instead** (Kelley, 1960): each round minimizes the most of
    the cuts so far, a program with a row per cut, and adds a cut halfway from
    the best portfolio so far to the minimizer, an in-out stabilization.
  - **Speed:** about 0.08 s at 100 assets and 2.8 s at 500 in the benchmark,
    where each round as `MinCvar`'s dual took 602 s at 500.
- **Wiring:** `serde` and `ts-rs` for both methods, the `allocate` fuzz target,
  the reference suite against SciPy's `linprog` and riskfolio-lib, and README
  sections, each with an example, in place of a separate
  `examples/drawdown.rs`. `MinCdar` is in the benchmark.
- **Mutation testing:** six mutants of `MinCdar`'s loop can't change its
  result, the tolerance and path kinds `docs/MUTATION.md` lists. The new tests
  pushed the full run's shards past 120 minutes, so the slowest tests were
  trimmed and each shard has 180.
- **Left for later:**
  - the campaign app: both methods in its engine and form, and the new
    statistics in its table;
  - warm-starting `MinCdar`'s program from the last round's basis, the next
    saving, which needs a warm start in the simplex solver.

## 0.3.12: finishing before the freeze

Three pieces, an exception to one theme a release: each finishes something
0.3.10 or 0.3.11 started, or that 1.0 needs, and none is big enough for a
release of its own. Each is its own PR, so the CHANGELOG has a section for
each.

### The campaign app's new methods

What 0.3.11 left for later.

- **Engine:** `MinMad` and `MinCdar` in `Method`, with the bindings
  regenerated and parity fixtures for each, natively and on wasm.
- **Form:** both in the method list, with the downside threshold for `MinMad`
  and the confidence for `MinCdar`.
- **Statistics:** MAD, the mean shortfall below 0, CDaR, and the maximum and
  average drawdowns in each result's table, through the engine's `Stats`.
- **Caps:** `MinCdar` runs once per metric and once per rolling window, so
  the time a request can take is measured against the native function's limit
  before the caps stay as they are.

### Warm-starting `MinCdar`

- **The cost now:** each round re-solves the master program from scratch,
  though it's the last round's with one more row: 2.8 s at 500 assets.
- **The change:** the simplex solver takes a starting basis and returns its
  final one, and `MinCdar` starts each round from the last. A new cut is a row
  the last optimum may violate, so the solver repairs that with dual simplex
  pivots, which it already uses when restoring bounds.
- **When:** benchmarked before it's kept, against the cold start: it stays
  only if it's faster at 100 and 500 assets and gives the same weights.

### The docs 1.0 needs

Moved here from "Later 0.3.x or 1.x" and the 1.0.0 list.

- **Examples:** one per topic in `examples/`, covering rebalancing with
  costs, Black-Litterman views, `MinCvar`, bounds and group constraints, and
  `MinMad` and `MinCdar`.
- **A method-selection guide** in the crate docs: which method fits which
  question, which use expected returns, which are long-only, and how each
  scales.
- **A "verified against" table** in the README: the reference suite checks
  against PyPortfolioOpt, riskfolio-lib and SciPy, which is currently noted
  only in the Testing section.
- **Documented size limits**, from the benchmarks: how many assets and
  periods each method handles in practice.
- **An MSRV policy in the README:**
  - the MSRV is 1.85 from 0.3.0, and stays there through 0.3.x and 1.0.0;
  - after 1.0, an MSRV bump is a minor release, never a patch;
  - the MSRV stays at least six months behind the latest stable Rust.

### As built

- **The campaign app (#89):** `MinMad` and `MinCdar` in its engine and form,
  and the new statistics in a table of losses and drawdowns. Its returns
  became each yield's excess over the average yield, measured per rolling
  window, so drawdowns are no longer all 0 and no window sees later days.
- **The warm start (#90):** 18 times faster at 500 assets, 0.16 s against
  2.8 s, and 9 at 100, past the bar the roadmap set. Where the program ties,
  it can land on another optimal portfolio with the same least CDaR.
- **The docs (#91):** all five pieces as planned, with four new examples, and
  the existing `groups` example covering bounds and groups. The size limits
  came from a fresh benchmark of every solver method, and of the three linear
  programs by periods, and CI now runs every example.
- **Two fixes (#92),** which property tests found while #91's CI ran, both
  from before the warm start:
  - `MinCvar`, `MinMad` and `MinCdar` scaled their weights to sum to 1, which
    could put a weight at its cap a few units in the last place past it. What
    the sum misses now goes to the weights with room;
  - `MinCdar` returned `NotConverged` at the highest target the bounds allow.
    The simplex solver now takes a pivot that only rounding blocks only from
    fresh factors, and pivots leftover artificial variables out after phase 1,
    which was planned for 0.3.13.
- **The release's mutation run:** 142 of about 3,000 viable mutants survived,
  against 106 at 0.3.11. See 0.3.13's analysis for what that showed.

## 0.3.13: security, analysis and refactoring

The last release before the freeze: a review of the whole crate, so that
1.0.0 freezes code that's been audited, not just tested. Like every release
after 0.3.0, it changes no public API and no default, so refactoring is of
the internals. Its scope is settled when it starts.

- **Security:**
  - every path from untrusted input, JSON through `serde` included, checked
    for panics, unbounded allocation and unbounded work, with the limits that
    exist documented and the ones that don't added as errors;
  - `cargo deny` and the dependency tree reviewed, and anything not needed
    removed;
  - `#![forbid(unsafe_code)]` kept, and the dependencies' `unsafe` noted;
  - a `SECURITY.md` with how to report a vulnerability.
- **Analysis:**
  - the known mutation survivors in `docs/MUTATION.md` revisited, each either
    caught by a new test or confirmed as unable to change a result, and the
    baseline there, from 0.3.2, brought up to date;
  - a full mutation run that can be compared with the last: 0.3.12's had
    about 20 survivors in files that hadn't changed since 0.3.11, where they
    were caught. The property tests aren't seeded, so a mutant only they
    catch is caught in some runs and not others. Seed them in the mutants
    job, or catch those mutants with fixed tests;
  - cargo-mutants' return-value replacements for `lp::scaled`, which returns
    a tuple of matrices: 633 of them, none of which compile, filled a shard
    of 0.3.12's run. Skip them;
  - coverage gaps, from the coverage job, closed or explained;
  - longer fuzz campaigns, and fuzz targets for anything new since 0.3.2;
  - clippy's pedantic lints, adopted where they find something real.
- **Refactoring:**
  - the solvers, `lp.rs`, `qp.rs` and `dual.rs`, for duplication and for code
    the methods reach into;
  - consistent names, docs and errors across the methods, where that doesn't
    change the API;
  - anything the analysis turns up.
- **From the 0.3.12 reviews,** all three done in the solvers' audit:
  - a warm start's dual pivots that repair its basis are capped at
    `100 + 10m`, where no repair measured took more than 7;
  - the warm and cold solves share their finish;
  - the QP methods meet the budget within the bounds, as the LP methods do,
    where 48 of 2,000 capped weights in a test had ended past their caps.
- **From the solvers' audit,** both done in the methods' audit:
  - a turnover cap of 0, and costs or a penalty that leave no trade worth
    making, return the current weights as they are;
  - the target-volatility search no longer depends on how weights round. It
    still reads which assets a portfolio holds from its weights, to stop
    early, but checks the point it takes there against the frontier, and
    bisects to the end where that fails. Passing the solver's own active
    set out wouldn't have been enough: the frontier's ends are solved within
    other bounds than the user's, so their sets don't compare.
- **Consistent errors across the methods,** checked in the methods' audit:
  every method reports what's wrong with its settings before what's wrong
  with the data, which a test now holds each of them to. Rebalancing with
  `MinVariance` or a risk aversion was the one exception.
- **From the data and estimation audit,** done in its own PR: the QP solver
  measured its tolerances against the largest quantity in a problem. With
  assets whose returns differ in size by a few million times or more,
  `MinVariance` and `MeanVariance` within bounds returned weights that
  weren't the optimum, or `SingularCovariance`. Two of them changed: a step
  that lands far smaller than where it started is solved for again from
  there, and a held variable is released by its own share of the
  multipliers. Against optima solved in exact arithmetic, 514 of 6,400
  results were wrong, and none are. The review found a group capped at 0
  failing with `SingularCovariance` for a third of ordinary problems, which
  is fixed too: the last check on a group's total allows the rounding of
  the sum. Left as they are, each an error rather than wrong weights:
  - with caps and assets at three scales `2²⁴` apart or more, up to four in
    ten problems end in `NotConverged`. The asset with the least variance
    can hold its whole cap within the rounding of the others, its target
    past the cap is clamped as rounding, and the budget goes unmet. Counting
    a target as past its bound by `1e-12` of the problem in the variable's
    own units solved these, and stopped rebalancing that `develop` solved,
    from a gap of `2¹⁴`: that's below what a solve rounds by there, and a
    variable on its current weight or its bound blocks on nothing. It's not
    in;
  - with floors or a risk aversion, the failures from a gap of `2⁴⁰` are
    the ones `develop` has;
  - a group constraint on assets `4e9` apart or more is
    `SingularCovariance` in about a fifth of cases: two constraints that
    differ only in an asset whose entry is that much smaller than the
    others' are the same constraint to the solve's Gram–Schmidt;
  - rebalancing with costs and a turnover cap on assets `2e9` apart or more
    fails more often than it did: measured by each weight's own share, the
    search for the cap's multiplier doesn't reach the cap on some problems,
    and doubles until it overflows;
  - a step that stops at one variable's end can leave another a rounding
    short of its own, `3.6e-18` in one case, free and not at rest. A search
    over costs then never sees the weights it's looking for. Of 168,000
    rebalancing results with assets up to `2²³` apart, one problem that
    solved ends in `NotConverged` this way, and 12 that did now solve;
  - a direction of zero curvature, which a singular covariance has, still
    counts a component within `1e-12` of the direction's largest as not
    moving, whatever its asset's scale. That's untested with assets of
    different scales;
  - a target volatility wasn't measured with assets of different scales,
    nor were the methods that don't run on this solver.
- **From that PR's review,** found on the way and not the solver's:
  - at an end of a target return's range, only expected returns that are
    exactly equal are tied and left to the solver. Two sample means a
    rounding apart aren't, so a target on the higher one returns that
    asset alone, where the least variance mix of the two has the same
    return to rounding. The review's case: `[0, 0, 0, 1]` for
    `[0.52, 0, 0, 0.48]`, at twice the variance;
  - with a risk aversion, two assets `2²⁸` times smaller than the rest
    whose expected returns tie come back as one of them: splitting them
    by variance is worth `4e-11` of the objective, below the `1e-9` a held
    weight is released by;
  - a target return next to assets `2³²` or more smaller than the one that
    carries the return splits the rest among them differently from the
    exact optimum, by up to all of it: the variance of either split is the
    same to rounding.
- **From the analysis,** done:
  - a full mutation run, seeded, without the 1,100 mutants that never
    compile: 49 missed of 3,259 viable, against 142 at 0.3.12. Tests catch 95
    of the 143 the run before them missed, and the 48 left can't change a
    result. `docs/MUTATION.md` has the baseline and the 48 by kind;
  - coverage is 98.7% of lines, and the 57 outside the tests that nothing
    runs are in `docs/MUTATION.md` by kind;
  - a fourth fuzz target, `json`, reads arbitrary text as every type that
    deserializes;
  - three of clippy's pedantic lints are kept on: the types whose builders
    return `Self` and the getters are `#[must_use]`, and every public
    function that returns a `Result` documents its errors;
  - found and fixed: a long-short target that leaves out the one asset with
    a return was refused as `SingularCovariance`, a frontier point could
    have a return that isn't finite, and every config also read from an
    array of its fields.
- **From the analysis,** left as they are:
  - the active-set solver returns `NotConverged` for a solvable problem
    whose last free variable is in no equality constraint and has its
    optimum at a bound, such as `½x² − 2x` on `0 ≤ x ≤ 1` alone. It frees
    every variable, blocks again with a step of 0 and gives up. No method
    reaches it: the budget is over every asset, and the max-ratio methods
    keep a variable of their one constraint free. The solver's own docs
    promise the general problem;
  - a variable of a linear program whose finite bounds are more than
    `f64::MAX` apart, such as −1.5e308 to 1.5e308, has a range that
    overflows, and where nothing else blocks its step the program reads as
    unbounded;
  - the simplex solver ignores a change at or below 1e-9 of the largest in
    its column unless its variable would end past a bound by more than
    rounding. A program built on that tolerance, with a coefficient of 1e-9
    beside one of 1, ends 2e-10 past a bound with an objective 2% off. A
    test pins it;
  - risk parity at its limit, budgets more than about 1e14 apart, repeats an
    iteration that no longer moves the weights until its cap of 500 before
    it returns `NotConverged`. It could stop as soon as they stop moving;
  - 48 mutants no test catches, each of which can't change a result:
    `docs/MUTATION.md` has them by kind.
- **From the security audit,** done:
  - the campaign app, the one place here that takes requests from anyone,
    caps a request at 16 KiB of JSON and 32 groups and takes each metric
    once, beside its 100 frontier points and 100 rolling windows;
  - nalgebra's `macros` feature is off, so a build without features has no
    `nalgebra-macros`, `syn`, `quote` or `proc-macro2`;
  - the workflows' tokens only read, what's typed into one reaches its shell
    as a value, and the campaign app's dependencies are checked for
    advisories;
  - `SECURITY.md` says how to report a vulnerability, what cutup doesn't cap
    and where the dependencies' `unsafe` is.
- **From the security audit,** left as they are:
  - cutup caps no problem's size. Nothing found reserves or computes out of
    proportion to its input, and time and memory in proportion to it, about
    the cube of the assets, are a service's to cap for its callers:
    `SECURITY.md` says what to cap. A cap inside cutup would be a new error
    and a new default;
  - an integer setting of 2^32 or more, such as `Herc::clusters` or an
    asset's column, parses on a 64-bit target and not on wasm32, where
    `usize` is 32 bits. Both refuse it, the one when it's used and the other
    when it's read. Reading it the same on both would change the settings'
    types;
  - the campaign app's function reads a request's whole body before its
    16 KiB limit applies, so the limit bounds what's parsed and not what's
    read, and a long body that isn't UTF-8 is a 400, not a 413. Stopping the
    read early needs checking on Vercel that the reply still arrives;
  - a frontier point whose expected return or volatility overflowed was
    `Ok`, and wrote that number to JSON as `null`, which doesn't read back.
    Done in the analysis PR: `Returns::frontier` returns an error for such a
    point, and computes a return whose terms overflow and whose sum doesn't;
  - the workflows take six third-party actions by a tag or a branch their
    owners can move, `dtolnay/rust-toolchain@master` among them. Every
    workflow's token only reads and nothing publishes from CI, so what a
    moved tag could reach is Codecov's token. Pinning each to a commit
    means bumping the pins, by hand or with Dependabot.
- **From the API and serde audit,** left as they are:
  - weights read from JSON are in the order of their keys, which not every
    reader keeps: `serde_json::Value` sorts them. Used with the data in
    another order they're a `LabelMismatch`, which the README now says.
    Matching weights to the data by label, whatever their order, would take
    every method that reads weights;
  - with serde_json's `arbitrary_precision` feature on anywhere in a build,
    a bound or a value per asset written as a decimal doesn't parse: it
    hands a number to an untagged enum as a map. The README says so;
  - a bound or a value per asset that's NaN or `-f64::INFINITY` doesn't
    serialize, and the error gives the value but not the setting or the
    asset it's in, where a setting's names its key. `allocate` names both
    for the same value. Naming them when writing would take a check of each
    list under its key in every method's serializer.
- **From the data and estimation audit,** left as they are:
  - `Returns::stats` takes its weights relative to the largest, so one more
    than about `1e323` times smaller counts as 0, whatever its asset's
    returns. Its docs say so;
  - returns below about `1e-150` in size have variances an `f64` can't hold,
    and the methods that use one return `ZeroVariance` for assets that
    aren't constant, `NonFiniteCovariance` or, with shrinkage,
    `SingularCovariance`. Between about `1e-154` and `1e-162` an `f64`
    holds a variance with only some of its digits, and the methods that
    still return weights there lose digits with it, without an error, as
    their tests at those scales allow. The README's size limits say so.
    Telling underflow from a constant asset would take a new error, which
    is an API change;
  - weights labeled `"0"`, `"1"`, … are taken by column, as documented, so
    they can't be told from weights of data labeled that way in another
    order;
  - `Returns::allocate` labels a custom method's weights with the data's
    labels, as documented, without comparing any they carry.
- **From the methods' audit,** for the analysis PR: with transaction costs
  within about `1e-3` of half the spread of the expected returns, a
  long-short net-return target failed in 865 of 400,000 forced cases of its
  property test, as it did on 0.3.12. A trade from the lowest return to the
  highest then nets almost nothing, and the weights that reach the target
  are leveraged by thousands. Checked at the release, after the solvers'
  audits: 20,000 forced cases returned either the weights, netting the
  target to rounding, or `TargetReturnOutOfRange`, which is the right error
  from half the spread up, where no trade nets a gain. No other error came
  back. The rest of the property, that a lower target never has more
  variance, wasn't forced.

### As built

- **The solvers (#93) and the methods (#94):** the audits of `lp.rs`,
  `qp.rs` and `dual.rs` and of every method, with the three items from
  0.3.12's reviews and the same errors, in the same order, across the
  methods.
- **Data and estimation (#95):** the audit of the constructors, the
  covariance estimators and the statistics. What it left is listed above.
- **The solver's tolerances (#96):** a group capped at 0 failed with
  `SingularCovariance` on 395 of 1,200 ordinary problems, and assets of very
  different scales could get wrong weights: of 6,400 such problems, 514 wrong
  answers became none.
- **The API and its JSON (#97):** a setting or a bound that isn't finite no
  longer vanishes in a JSON round trip, bounds and values per asset read
  back from formats that spell out `Some`, and reading weights can't be made
  to reserve gigabytes.
- **Security (#98):** limits on what one request to the campaign app can ask
  for, read-only tokens in CI, nalgebra's macros out of a build without
  features, and `SECURITY.md`.
- **Analysis (#99):** three more bugs fixed, a long-short target refused as
  `SingularCovariance`, a frontier point with a return that isn't finite,
  and configs that also read from an array. Tests for 95 mutants that
  nothing caught, a fourth fuzz target and three of clippy's pedantic lints.
- **The release's checks:**
  - mutation: 49 missed of 3,259 viable, against 142 at 0.3.12, and 48 of
    them can't change a result;
  - fuzzing: four targets for 30 minutes each, 50 million inputs between
    them, and no crash. It was the `json` target's first run.

## Later 0.3.x or 1.x

- **Nested Clustered Optimization** (López de Prado): any method inside and
  across the clusters HRP and HERC already build.

## 1.0.0: API freeze

Worked through during 0.3.x. Nothing new lands in 1.0.0 itself.
`cargo-semver-checks` moved to 0.3.1, the benchmarks to 0.3.2, and `serde`
to 0.3.9.

- **Moved earlier:** the MSRV policy, the documented size limits and the
  method-selection guide go in 0.3.12.
- **Docs:** an asserted doctest on every public item. Done after 0.3.13: 180
  of 182 items, from 39. The other two were the deprecated names below.
- **Removal:** `src/deprecated.rs`, with the `PortfolioAllocator` alias and
  `Returns::from_returns`. Done after 0.3.13.
- **The semver check,** which allows the removal:
  - on main it's at the level of the version in `Cargo.toml`, so a 0.3.x
    cut from develop fails on the removal when `tgrf` pushes it to main,
    before `cargo publish`, and 1.0.0 passes at major. A `release/0.x`
    branch, when one is pushed, is at minor; develop is at major until
    1.0.0 is out;
  - at major it fails nothing, so every PR is now checked at minor against
    its base commit instead, which the removal's PR couldn't be: its
    removal was the break that check catches;
  - after 1.0.0, develop's pushes go back to minor, as part of the release,
    once 1.0.0 is on crates.io: `tgrf` pushes develop before `cargo publish`,
    and at minor that push would be checked against 0.3.13 and fail on the
    removal. Done after 1.0.0 was published.
- **Audit:** `cargo public-api` diffed against the last 0.3.x before
  tagging. Run after the removal: against 0.3.13 the only changes are the
  two removed names. It runs again on the release branch.

### As built

- **Doctests (#100):** an asserted example on 180 of the 182 public items,
  from 39, and `BlackLitterman::tau`'s docs corrected: `τ` cancels from the
  posterior returns when every view's variance follows it.
- **The removal (#101):** `src/deprecated.rs`, with `PortfolioAllocator` and
  `Returns::from_returns`.
- **The semver check (#102):** each PR checked at minor against its base
  commit, and main's pushes at the level of their version.
- **The release's checks:**
  - the public API on the release branch, with every feature and with none,
    against 0.3.13 on crates.io: the two removed names, and nothing else;
  - mutation: the full run on the release's code, 48 missed of 3,259 viable,
    the same 48 that `docs/MUTATION.md` lists;
  - fuzzing: four targets for 30 minutes each, 57 million inputs between
    them, and no crash. The code it ran differs from the release's only in
    the manifest's `homepage`.

## After 1.0.0

- **1.0.x patches:** bug and doc fixes only.
  - A fix that changes the weights for some input is allowed only when the old
    weights were wrong, and the CHANGELOG says which inputs are affected.
- **1.x minors:** additive changes, meaning new methods, estimators, setters,
  features and error variants, plus MSRV bumps and new nalgebra or ts-rs
  versions behind their features. nalgebra 0.35 needs Rust 1.89, so it waits
  for a minor that raises the MSRV.
- **Deprecations:**
  - a deprecated item stays for at least one minor release, with a note naming
    its replacement;
  - it's removed only in 2.0.
- **Fixtures:** updating a reference fixture or a property's expected value
  needs a CHANGELOG line saying why.
- **Candidates for 1.x minors:** whatever of "Later 0.3.x or 1.x" hasn't
  shipped, plus discrete allocation (whole shares or spend increments),
  resampled and robust optimization, and fixed or tiered transaction costs.
  Cardinality limits ("at most k assets") need a mixed-integer solver and stay
  out of scope.

## Open decisions

None. 0.3.13's scope was settled from what the analysis found: see
[0.3.13](#0313-security-analysis-and-refactoring).
