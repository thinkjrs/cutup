# Cutup: A Rust Portfolio Allocation Library

[![Crates.io](https://img.shields.io/crates/v/cutup)](https://crates.io/crates/cutup)
[![Build Status](https://github.com/thinkjrs/cutup/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/thinkjrs/cutup/actions/workflows/tests.yml?query=branch%3Amain)
[![codecov](https://codecov.io/gh/thinkjrs/cutup/branch/main/graph/badge.svg)](https://codecov.io/gh/thinkjrs/cutup)
[![Docs.rs](https://docs.rs/cutup/badge.svg)](https://docs.rs/cutup)
[![License](https://img.shields.io/crates/l/cutup)](https://crates.io/crates/cutup)

**[Documentation](https://cutup.thinkjrs.dev/docs):** a guide to every method, estimator and report, with the [changelog](https://cutup.thinkjrs.dev/docs/changelog) and the [roadmap](https://cutup.thinkjrs.dev/docs/roadmap). The API reference is on [docs.rs](https://docs.rs/cutup).

Cutup is a Rust library for portfolio allocation strategies, providing implementations for various allocation methods. 

It's designed to be efficient and easy to use.

Here are some of the allocation methods included in this library:

- **Minimum Variance (GMV)**, unconstrained or long-only
- **Mean-Variance Optimization (MVO)**, unconstrained or long-only
- **Maximum Sharpe Ratio (tangency portfolio)**, unconstrained or long-only
- **Equal Weight Allocation (EW)**
- **Inverse Volatility and Inverse Variance**
- **Maximum Diversification**
- **Risk Parity (Equal Risk Contribution) and Risk Budgeting**
- **Hierarchical Risk Parity (HRP)**
- **Hierarchical Equal Risk Contribution (HERC)**
- **Minimum CVaR (expected shortfall)**, from historical scenarios
- **Minimum mean absolute deviation (MAD)**, or the least mean shortfall below a threshold
- **Minimum CDaR (conditional drawdown at risk)**, from the path of the returns
- **Black-Litterman expected returns**, to feed mean-variance or max Sharpe
- **Bounds and group limits**: caps and floors on each asset and on groups of assets
- **Rebalancing** from current weights: turnover caps, turnover penalties and transaction costs
- **Efficient frontier and target volatility** for mean-variance
- **Estimators**: exponentially weighted, CAPM, James-Stein and Bayes-Stein means; Ledoit-Wolf shrinkage, exponentially weighted covariance and semicovariance, or a covariance of your own
- **Rolling allocation** over windows of the data
- **Portfolio statistics** for any weights: expected return, volatility, Sharpe ratio, risk contributions, CVaR, MAD and drawdowns
- **Asset labels**, such as tickers, on the data and the weights, and in every per-asset setting
- **JSON and TypeScript** with the `serde` and `ts-rs` features, and WebAssembly builds

Inputs are plain Rust slices, so you don't need a matrix library. cutup uses `nalgebra` internally, and its optional `nalgebra` feature accepts `DMatrix` input directly.

## Features

- **Minimum Variance**: The global minimum variance portfolio, using only the covariance matrix. Optional shrinkage, with a fixed intensity or Ledoit-Wolf's estimate, and regularization via `CovarianceConfig`, which every covariance-based method takes, in place of the sample covariance an exponentially weighted one or a semicovariance, or a covariance of your own with `CovarianceConfig::matrix`.
- **Long-Only Minimum Variance**: The lowest-variance portfolio with no short positions, solved exactly by a built-in active-set solver. Cap or floor each asset's weight with `WeightBounds`, and the total weight of groups of assets with `WeightBounds::group`.
- **Mean-Variance Optimization**: The Markowitz portfolio for a given risk aversion, target return or target volatility, and the efficient frontier, using expected returns (the sample mean by default, an exponentially weighted mean, CAPM returns, or James-Stein and Bayes-Stein shrinkage) and the covariance matrix.
- **Long-Only Mean-Variance**: The same objectives with no short positions, solved exactly by the active-set solver. Also takes `WeightBounds` and their groups.
- **Maximum Sharpe Ratio**: The tangency portfolio for a given risk-free rate, using expected returns and the covariance matrix.
- **Long-Only Maximum Sharpe Ratio**: The highest Sharpe ratio with no short positions, solved exactly by the active-set solver.
- **EW Allocation**: Assigns equal weights to all assets.
- **Inverse Volatility / Inverse Variance**: Weights each asset by `1 / σ` or `1 / σ²`, ignoring correlations. Simple risk-based weights that are always positive.
- **Maximum Diversification**: The long-only portfolio with the highest ratio of weighted average volatility to portfolio volatility, using only the covariance matrix.
- **Risk Parity**: Long-only weights where every asset contributes the same share of portfolio variance, accounting for correlations. Set unequal shares with `RiskParity::risk_budgets`.
- **HRP Allocation**: Uses hierarchical clustering and recursive bisection for risk-based allocation. Choose single, complete, average or Ward linkage with `Hrp::linkage`, and inspect the cluster order with `Hrp::cluster_order`.
- **HERC Allocation**: Cuts the same clustering into groups, chosen by a gap statistic or set with `Herc::clusters`, then splits risk down the tree and by inverse variance within each group.
- **Minimum CVaR**: The long-only portfolio with the lowest average loss over the worst `1 − β` of the historical return scenarios, solved exactly as a linear program by a built-in simplex solver. Takes weight bounds, groups and a target return, and `cvar` measures any portfolio's CVaR.
- **Minimum MAD**: The long-only portfolio with the lowest mean absolute deviation of its returns around their mean, or with `.downside(threshold)` the lowest mean shortfall below a threshold, solved exactly as a linear program by the same simplex solver. Takes weight bounds, groups and a target return, and `mad` and `downside_mad` measure any portfolio's.
- **Minimum CDaR**: The long-only portfolio with the lowest average of the worst `1 − β` of its drawdowns, or near `β = 1` the lowest maximum drawdown, solved exactly by cutting planes on the same simplex solver, so it stays fast however many periods there are. Takes weight bounds, groups and a target return, and `cdar` measures any portfolio's.
- **Rebalancing**: From your current weights, cap the turnover of min variance and mean-variance, with a risk aversion or a target return, penalize it, or, for mean-variance, charge proportional transaction costs against the expected return. With a target return, costs make it a floor on the net return. Solved exactly by the same active-set solver.
- **Black-Litterman**: Expected returns that blend the returns the market portfolio implies with your views on some assets, each with a variance or an Idzorek confidence. Pass them to `MeanVariance` or `MaxSharpe`, with the posterior covariance if you like.
- **Portfolio Statistics**: `data.stats(&weights)` gives any weights' expected return, volatility, Sharpe ratio, diversification ratio, risk contributions, CVaR, mean absolute deviation and drawdowns, to compare methods on the same data, and `data.stats_with(&weights, &covariance)` the same under a covariance config.
- **Reports**: `data.run(&method).report()` gives the weights with what the run can say about them: whether they're optimal, the objective's value, the solvers' steps, how nearly the optimality conditions hold, and each constraint that binds with its shadow price, what relaxing it by a unit would gain.
- **Rolling Allocation**: `data.rolling(60).allocate(method)` recomputes any method's weights over rolling windows of the data, giving weights over time, with each window's own result.
- **JSON**: With the `serde` feature, weights, bounds, covariance configs and every method serialize and deserialize, each method as an object of its builders' settings.
- **Fully Unit-Tested**: Includes test cases for correctness verification.

## Choosing a method

Start from the question you're asking:

- **What's a baseline that needs no estimates?** `EqualWeight`, or `InverseVolatility` to give riskier assets less.
- **What's the least risk?** `MinVariance` by variance, `MinCvar` by the average loss in the worst periods, `MinMad` by the mean absolute deviation or the shortfall below a threshold, and `MinCdar` by drawdowns, the one whose measure depends on the order of the periods.
- **What's the best return for the risk, from expected returns I trust?** `MeanVariance` for a risk aversion, a target return or a target volatility, and `MaxSharpe` for the best ratio. With views rather than a full set of returns, blend them into the market's with `BlackLitterman` first.
- **How do I spread the risk without expected returns?** `RiskParity` for equal risk from each asset, `MaxDiversification` for the most diversified, and `Hrp` or `Herc` when the data is short or the covariance is near singular, since they never invert it.
- **How do I trade from what I hold?** `MinVariance` or `MeanVariance` with `.current_weights(..)`, then a turnover cap or a penalty, or for `MeanVariance` transaction costs.

Each method is a value you pass to `Returns::allocate`. Methods that can short are long-only unless you call `.allow_short()`. [Size limits](#size-limits) says how many assets and periods each handles.

| Method | Uses | Long-only | Notes |
| --- | --- | --- | --- |
| `EqualWeight` | nothing | ✅ | A baseline that needs no estimates and can't fail. |
| `InverseVolatility` | volatilities | ✅ | Riskier assets get less; correlations are ignored. |
| `InverseVariance` | variances | ✅ | A stronger tilt than inverse volatility. Equals min variance when assets are uncorrelated. |
| `MinVariance` | covariance | ✅ by default | The lowest-variance portfolio. Long-only, it usually concentrates in a few low-risk assets and holds none of the rest; `.bounds(..)` caps or floors each asset, or groups of them. Long-short, it's sensitive to estimation error, so consider `.shrinkage(..)`. From `.current_weights(..)`, `.max_turnover(..)` and `.turnover_penalty(..)` limit trading. |
| `MeanVariance` | covariance, expected returns | ✅ by default | Markowitz, built from `MeanVariance::risk_aversion(..)`, `MeanVariance::target_return(..)` or `MeanVariance::target_volatility(..)`. Most sensitive to the expected returns you supply. Long-only, a target return must lie between the lowest and highest expected return, or the lowest and highest return the bounds and groups allow; `.bounds(..)` caps or floors each asset, or groups of them. `.transaction_costs(..)`, `.max_turnover(..)` and `.turnover_penalty(..)` rebalance from `.current_weights(..)`, with a risk aversion or a target return; with a target return and costs, the target is a floor on the return net of them. |
| `MaxSharpe` | covariance, expected returns, risk-free rate | ✅ by default | The tangency portfolio. Long-only, it only needs some asset's expected return above the risk-free rate; long-short, the risk-free rate must be below the min variance portfolio's return. |
| `MinCvar` | return scenarios | ✅ | The lowest average loss in the worst `1 − β` of the scenarios, 5% by default. Looks at the losses themselves rather than a covariance, so it reacts to skew and fat tails; needs enough scenarios for a tail, at least 20 at 95%. `.bounds(..)` and `.target_return(..)` work as for mean-variance. |
| `MinMad` | returns | ✅ | The lowest mean absolute deviation: mean-variance's risk without the squares, so a few large deviations count for less. `.downside(τ)` counts only shortfalls below a fixed threshold `τ`. `.bounds(..)` and `.target_return(..)` work as for mean-variance. |
| `MinCdar` | returns, in time order | ✅ | The lowest average of the worst `1 − β` of the drawdowns, 5% by default, or near `β = 1` the lowest maximum drawdown. It depends on the order of the periods: losses in a row cost more than the same losses spread out. No other method does, unless it's given an exponentially weighted covariance. `.bounds(..)` and `.target_return(..)` work as for mean-variance. |
| `MaxDiversification` | covariance | ✅ | The most diversified portfolio: the highest weighted average volatility per unit of portfolio volatility. Inverse volatility when assets are uncorrelated. Needs every long-only portfolio to have some variance, so consider shrinkage when data is short. |
| `RiskParity` | covariance | ✅ | Every asset contributes the same risk, or the shares set by `.risk_budgets(..)`. Diversifies more than inverse volatility when correlations differ. Needs every long-only portfolio to have some variance, so consider shrinkage when data is short. |
| `Hrp` | covariance, correlations | ✅ | Clusters correlated assets, then splits risk between clusters. Never inverts the covariance, so it's robust when data is short. |
| `Herc` | covariance, correlations | ✅ | Like HRP, but splits where the clustering tree branches and groups similar assets, so the result doesn't depend on column order. |

Long-only methods never return negative weights. The others can. To see every method on the same data:

```bash
cargo run --example compare
```

### Size limits

How long one `allocate` takes, from `cargo bench` on an Apple M5, on generated daily returns with twice as many periods as assets. The same code can take twice as long on a busy machine as on an idle one, so read these as orders of magnitude. [`docs/BENCHMARKS.md`](https://github.com/thinkjrs/cutup/blob/main/docs/BENCHMARKS.md) has the setup.

| Method | 10 assets | 100 assets | 500 assets |
| --- | --- | --- | --- |
| `Hrp` | 3 µs | 0.12 ms | 2.6 ms |
| `Herc` | 4 µs | 0.38 ms | 8.5 ms |
| `RiskParity` | 5 µs | 0.46 ms | 40 ms |
| `MaxSharpe` | 9 µs | 0.36 ms | 9.2 ms |
| `MaxDiversification` | 14 µs | 0.75 ms | 23 ms |
| `MinVariance` | 23 µs | 4.7 ms | 0.45 s |
| `MinVariance`, with two groups that bind | 33 µs | 0.59 ms | 14 ms |
| `MeanVariance` | 27 µs | 4.9 ms | 0.45 s |
| `MinCdar` | 23 µs | 8.7 ms | 0.15 s |
| `MinCvar` | 78 µs | 15 ms | 1.9 s |
| `MinMad` | 85 µs | 19 ms | 2.4 s |

The three methods whose cost grows with the periods, at 20 assets:

| Method | 250 periods | 1,000 periods | 5,000 periods |
| --- | --- | --- | --- |
| `MinCdar` | 1.0 ms | 3.2 ms | 11 ms |
| `MinCvar` | 0.96 ms | 5.4 ms | 69 ms |
| `MinMad` | 1.4 ms | 10 ms | 0.21 s |

In practice:

- **Up to 500 assets:** every method answers within a few seconds, and most within milliseconds.
- **The fastest at 500 assets** are `Hrp`, `Herc` and `MaxSharpe`, each under 10 ms.
- **`MinVariance` and `MeanVariance`** grow about as the cube of the assets, so 1,000 would take a few seconds at that rate. Bounds and groups that bind leave the solver fewer free weights, and make it faster. `MaxSharpe` and `MaxDiversification`, on the same solver, are faster on these returns.
- **`MinCvar` and `MinMad`** grow with the assets and the periods together: about as the cube of the assets at two periods each. `MinCdar` solves its program by cutting planes, and grows the slowest of the three with either.
- **Rolling allocation** runs the method once per window, so multiply by the number of windows.
- **`EqualWeight`, `InverseVolatility` and `InverseVariance`** aren't benchmarked: they solve nothing.
- **No cap of its own:** cutup takes a problem of any size, and its time and memory grow with it as above. Where the data or the settings come from someone you don't trust, cap them first: [`SECURITY.md`](https://github.com/thinkjrs/cutup/blob/main/SECURITY.md) says what to cap.
- **Scale:** returns can be in any units. Every method works whatever their common scale, from about `1e-140` to `1e150` in size, given settings that are returns or variances, such as a target return, in the same units. A variance is the square of a return, so beyond that an `f64` can't hold it. Past the large end, `Returns::new` returns `NonFiniteCovariance`. Past the small end, the methods that use a variance return `ZeroVariance` or `NonFiniteCovariance` rather than weights, or with shrinkage `SingularCovariance`. The small end comes on gradually: for returns between about `1e-154` and `1e-162` in size, an `f64` holds a variance with only some of its digits, so the methods that still return weights there return them with fewer correct digits the smaller the returns, and no error. `MinCvar`, `MinMad` and `MinCdar` never square a return, and go on down to `1e-300`.
- **Assets of different scales:** the assets' returns needn't be of like size either, as a pegged asset's aren't next to a volatile one's. `MinVariance`, `MaxSharpe`, and `MeanVariance` with a risk aversion or a target return, return the optimum with returns up to `1e7` times apart, in every case of a sweep checked against exact arithmetic. Further apart, more and more of them fail with `SingularCovariance` or `NotConverged`.

## Installation

Add `cutup` to your `Cargo.toml`:

```toml
[dependencies]
cutup = "1.1.0"
```

cutup 1.0 and 0.3 need Rust 1.85 or newer, and CI tests every change on 1.85 with every feature and with none. cutup 0.2 needs 1.78. The minimum supported Rust version (MSRV) changes only by these rules:

- **Through 0.3.x and 1.0.0:** it stays at 1.85.
- **After 1.0:** raising it is a minor release, never a patch, and the CHANGELOG says so.
- **How far back:** it stays at least six months behind the latest stable Rust, so any toolchain from the last six months builds cutup.

To pass nalgebra matrices in and get `DVector` weights out, turn on the `nalgebra` feature. It tracks the nalgebra version cutup depends on, currently 0.33:

```toml
[dependencies]
cutup = { version = "1.1.0", features = ["nalgebra"] }
```

To read methods from JSON and write weights to it, turn on the `serde` feature: see [JSON with `serde`](#json-with-serde).

```toml
[dependencies]
cutup = { version = "1.1.0", features = ["serde"] }
```

For TypeScript types that match that JSON, turn on the `ts-rs` feature, which turns on `serde` too. Every type that serializes then implements [ts-rs](https://docs.rs/ts-rs)' `TS`. Exporting them takes ts-rs 12 as a dependency of your own, for its `TS` trait and its `Config`. A key that's left out is optional in TypeScript, and a value JSON writes as `null`, such as no cap, is `number | null`.

```toml
[dependencies]
cutup = { version = "1.1.0", features = ["ts-rs"] }
ts-rs = "12"
```

The `nalgebra` and `ts-rs` features follow those crates' versions. After 1.0, moving either to a version that breaks its own API is a minor cutup release, as raising the MSRV is, and the CHANGELOG says so. To stay on a nalgebra or ts-rs version, pin cutup's minor version, such as `cutup = "~1.1"`. The rest of the API, including the JSON the `serde` feature reads and writes, breaks only in 2.0.

Then export each type, with the types it uses, from a build script or a test:

```rust,ignore
use cutup::MeanVariance;
use ts_rs::TS;

MeanVariance::export_all(&ts_rs::Config::new().with_out_dir("bindings"))?;
```

## Usage

Pass prices to `Returns::from_prices`, one row per period and one value per asset in each row. Rows can be arrays, `Vec`s or slices. Prices are converted to simple returns, and every covariance-based method works on the covariance of those returns. If you already have returns, use `Returns::new` instead. For log returns, convert either with `data.log_returns()`: see [Log returns](#log-returns).

For data in one flat, row-major slice, such as a JavaScript `Float64Array` or a CSV read row by row, use `from_prices_flat(&values, assets)` or `new_flat(&values, assets)`. With the `nalgebra` feature, `from_prices_matrix` and `from_matrix` take a `DMatrix`.

Build a method from `default()`, or for mean-variance from its objective, and chained settings, and pass it to `allocate`. Any type that implements the `Allocation` trait works, including your own. The `PortfolioAllocator` methods from 0.2, such as `min_variance_allocation`, were removed in 0.3.0: see [Upgrading from 0.2](https://github.com/thinkjrs/cutup/blob/main/docs/UPGRADING.md).

Allocation methods return `Weights`: one weight per asset, in the same order as the columns of your input, and labeled with the assets: see [Labels](#labels). Bad input (no assets, too few rows, NaN or infinite values, non-positive prices) returns a `CutupError` instead of producing meaningless weights.

```rust
use cutup::{
    CutupError, EqualWeight, Hrp, InverseVolatility, MeanVariance, MinVariance,
    Returns, WeightBounds,
};

fn main() -> Result<(), CutupError> {
    let prices = [
        [125.0, 1500.0, 210.0, 600.0],
        [123.0, 1520.0, 215.0, 620.0],
        [130.0, 1510.0, 220.0, 610.0],
        [128.0, 1530.0, 225.0, 630.0],
        [131.0, 1525.0, 223.0, 640.0],
        [129.5, 1550.0, 228.0, 635.0],
        [133.0, 1545.0, 226.0, 650.0],
        [135.5, 1560.0, 231.0, 645.0],
        [134.0, 1580.0, 229.0, 660.0],
        [137.0, 1575.0, 234.0, 668.0],
        [136.0, 1600.0, 238.0, 662.0],
        [139.5, 1595.0, 236.0, 675.0],
        [141.0, 1615.0, 241.0, 680.0],
    ];

    let data = Returns::from_prices(&prices)?;

    let min_variance_weights = data.allocate(&MinVariance::default().allow_short())?;
    // No asset above 40%.
    let capped_weights =
        data.allocate(&MinVariance::default().bounds(WeightBounds::uniform(0.0, 0.4)))?;
    // Risk aversion is in the units of your returns: per-period returns have small variances,
    // so meaningful values are large. Shrinking the sample covariance toward its average
    // variance reduces estimation error.
    let mean_variance_weights =
        data.allocate(&MeanVariance::risk_aversion(100.0).shrinkage(0.1))?;
    let ew_weights = data.allocate(&EqualWeight)?;
    let inverse_volatility_weights = data.allocate(&InverseVolatility)?;
    let hrp_weights = data.allocate(&Hrp::default())?;

    println!("Min Variance Weights: {:?}", min_variance_weights.as_slice());
    println!("Capped Min Variance Weights: {:?}", capped_weights.as_slice());
    println!("Mean-Variance Weights: {:?}", mean_variance_weights.as_slice());
    println!("EW Weights: {:?}", ew_weights.as_slice());
    println!("Inverse Volatility Weights: {:?}", inverse_volatility_weights.as_slice());
    println!("HRP Weights: {:?}", hrp_weights.as_slice());

    Ok(())
}
```

Solvers can leave weights like 0.0003 on assets they barely use. `weights.clean(0.001)` sets every weight smaller in size than 0.001 to 0 and rescales the rest to sum to 1. Unlike PyPortfolioOpt's `clean_weights`, it rescales, so the result can be passed back as current weights. Rescaling can move a weight just past its bounds or a turnover cap.

### Labels

Name the assets with `labeled`, for example with their tickers. The weights carry the labels, and every setting that takes an asset or a value per asset takes them too: bounds, Black-Litterman views and market weights, current weights, expected returns, risk budgets and transaction costs. Values per asset can be in column order, as before, or pairs of a label and a value, in any order, as an array, a `Vec` or a `HashMap`. Without labels, each asset's label is its column: `"0"`, `"1"`, and so on.

```rust
use cutup::{CutupError, MinVariance, Returns, WeightBounds};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.003,  0.006,  0.001],
    ];
    let data = Returns::new(&returns)?.labeled(["A", "B", "C"])?;

    let weights = data.allocate(
        &MinVariance::default()
            // No asset above 60%, and at most 10% in C.
            .bounds(WeightBounds::uniform(0.0, 0.6).asset("C", 0.0, 0.1))
            // Current weights left out are 0.
            .current_weights([("A", 0.6), ("B", 0.4)])
            .max_turnover(0.2),
    )?;
    assert!(weights["C"] <= 0.1 + 1e-12);
    for (ticker, weight) in weights.labeled() {
        println!("{ticker}: {weight:.4}");
    }
    Ok(())
}
```

`println!("{weights}")` prints the same labels and weights as a table, with 4 decimals, or `{weights:.2}` for 2. `weights.iter()`, `weights[i]` and `as_slice()` still go by column. A label that isn't in the data returns `CutupError::UnknownAsset`, and one given twice `CutupError::DuplicateAsset`. Errors about one asset, such as `ZeroVariance`, give both its label and its column.

### Group constraints

`WeightBounds::group(members, lower, upper)` limits the total weight of several assets at once, such as every ad channel on one platform, every signal from one source or every fund in one asset class, on top of each asset's own bounds. Members are labels or columns. Groups can overlap, an asset listed twice in one counts once, and an upper limit of `f64::INFINITY` means no cap. `MinVariance`, `MeanVariance` with any objective, with or without rebalancing, `Returns::frontier`, `MinCvar`, `MinMad` and `MinCdar` take them.

```rust
use cutup::{CutupError, MinVariance, Returns, WeightBounds};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.004,  0.002,  0.030, -0.020,  0.015],
        [-0.002,  0.003, -0.025,  0.030, -0.010],
        [ 0.003, -0.001,  0.040, -0.015,  0.020],
        [-0.001,  0.004, -0.030,  0.025, -0.012],
        [ 0.002, -0.002,  0.020, -0.010,  0.008],
        [ 0.003,  0.001, -0.015,  0.020, -0.005],
        [-0.003,  0.002,  0.035, -0.025,  0.018],
        [ 0.002, -0.001, -0.020,  0.015, -0.008],
    ];
    let data = Returns::new(&returns)?
        .labeled(["search", "shopping", "video", "social", "display"])?;

    // Alone, min variance puts 83% in search and shopping, the two steadiest, and 6% in
    // video and social.
    let bounds = WeightBounds::default()
        // At most 40% in search and shopping together.
        .group(["search", "shopping"], 0.0, 0.4)
        // At least 30% in video and social together.
        .group(["video", "social"], 0.3, 1.0);
    let weights = data.allocate(&MinVariance::default().bounds(bounds))?;
    assert!((weights["search"] + weights["shopping"] - 0.4).abs() < 1e-12);
    assert!((weights["video"] + weights["social"] - 0.3).abs() < 1e-12);
    println!("{weights}");
    Ok(())
}
```

A group holds to the rounding of its sum, as the weights sum to 1 to theirs, and limits within `1e-12` of what its members can hold together are taken as rounding. An empty group, a floor that isn't finite and nonnegative, or a cap that's NaN or below the floor returns `CutupError::InvalidConfig`, and a member that isn't one of the assets `CutupError::UnknownAsset`. A group no portfolio within the bounds can meet returns `CutupError::InfeasibleGroups`, naming it by its members' labels in column order, joined with `" + "`, and groups that can each be met but not all at once return it with no name. `WeightBounds::named_group(name, members, lower, upper)` gives a group a name, which the error calls it by instead: a group of fifty assets reads as `paid`. A name is given to one group only and isn't empty, or the bounds return `CutupError::DuplicateConstraint` or `CutupError::InvalidConfig`. With groups, a target return must lie in the range of returns the bounds and groups allow together. For a longer example, with the plain answer, a target return and the error, run:

```bash
cargo run --example groups
```

### Log returns

`Returns::from_prices` computes simple returns, `p_t / p_{t-1} - 1`, as pandas' `pct_change` does. `data.log_returns()` converts any `Returns` to log returns, `ln(1 + r)`, keeping the labels, and every method then works on those. It's PyPortfolioOpt's `returns_from_prices(prices, log_returns=True)`, computed with `ln_1p` so small returns keep their digits. A return of −100% or worse has no log, and gives `CutupError::TotalLoss`. Log returns don't add up across assets, so statistics and the methods that weight returns, such as mean-variance, work with `Σwᵢ ln(1 + rᵢ)`, close to the portfolio's log return `ln(1 + Σwᵢrᵢ)` only while returns are small.

```rust
use cutup::{CutupError, MinVariance, Returns};

fn main() -> Result<(), CutupError> {
    let prices = [
        [125.0, 1500.0, 210.0],
        [123.0, 1520.0, 215.0],
        [130.0, 1510.0, 220.0],
        [128.0, 1530.0, 225.0],
        [131.0, 1525.0, 223.0],
    ];
    let data = Returns::from_prices(&prices)?.log_returns()?;
    let weights = data.allocate(&MinVariance::default())?;
    println!("Min variance, log returns: {:?}", weights.as_slice());
    Ok(())
}
```

### Target volatility

`MeanVariance::target_volatility(σ)` gives the highest expected return at a volatility of at most `σ`, the efficient frontier portfolio at that risk, like PyPortfolioOpt's `efficient_risk`. `σ` is a standard deviation per period, in the units of the returns. Below the minimum variance portfolio's volatility no portfolio is that safe, and it returns `CutupError::TargetVolatilityOutOfRange` with that minimum. Long-only, from the volatility of the highest-return portfolio within the bounds up, the limit doesn't bind and that portfolio is returned.

Here the limit binds. The highest-return portfolio within the bounds, 40% and 60% in the first two assets, has a volatility of about 0.005853, so a `σ` of 0.003 is below it, and the weights' volatility is 0.003. They return 0.004823 under the expected returns given.

```rust
use cutup::{CutupError, MeanVariance, Returns, WeightBounds};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.003,  0.006,  0.001],
    ];
    let data = Returns::new(&returns)?;
    let expected = [0.004, 0.006, 0.002];
    let method = MeanVariance::target_volatility(0.003)
        .expected_returns(expected)
        .bounds(WeightBounds::uniform(0.0, 0.6));
    let weights = data.allocate(&method)?;

    // The limit binds: the volatility is the target.
    let volatility = data.stats(&weights)?.volatility();
    assert!((volatility - 0.003).abs() < 1e-12);
    // The expected return under `expected`. `data.stats` uses the sample mean instead.
    let expected_return: f64 = weights.iter().zip(expected).map(|(w, m)| w * m).sum();
    assert!((expected_return - 0.004823).abs() < 5e-7);
    println!("{expected_return:.6} at a volatility of {volatility:.4}");
    Ok(())
}
```

### Efficient frontier

`data.frontier(&method, n)` traces the efficient frontier: `n` portfolios with the least variance for their expected return, at returns evenly spaced from the minimum variance portfolio's to the highest reachable, each with its expected return, volatility and weights. It uses the method's expected returns, covariance settings and bounds, and ignores its objective. Long-only, it ends at the highest-return portfolio within the bounds; long-short, where the return has no limit, at the highest expected return of any one asset. When there's no range of returns to cover, as when every expected return is the same, it's the minimum variance portfolio alone.

```rust
use cutup::{CutupError, MeanVariance, Returns, WeightBounds};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.003,  0.006,  0.001],
    ];
    let data = Returns::new(&returns)?;
    let method = MeanVariance::risk_aversion(1.0)
        .expected_returns([0.004, 0.006, 0.002])
        .bounds(WeightBounds::uniform(0.0, 0.6));
    for point in data.frontier(&method, 5)? {
        println!(
            "{:.4} at a volatility of {:.4}: {:?}",
            point.expected_return(),
            point.volatility(),
            point.weights().as_slice()
        );
    }
    Ok(())
}
```

### Rolling allocation

`data.rolling(window)` gives windows of `window` periods each, and `.step(k)` moves each one `k` periods past the one before, 1 by default. `.allocate(method)` then allocates with any method, by value or by reference, over each window, oldest first. The result is weights over time. A period is a row of returns: from prices, period `t` is the return from row `t` to row `t + 1`.

The last window ends at the last period, so with a step over 1 the first periods are the ones left out, not the latest. Each window is the method on its own rows alone, with its own covariance and expected returns and the data's labels. It's pure computation, not a backtest: no window's weights feed the next's current weights.

```rust
use cutup::{CutupError, MinVariance, Returns, WeightBounds};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.003,  0.006,  0.001],
        [ 0.004, -0.008,  0.003],
        [-0.006,  0.011, -0.002],
        [ 0.001,  0.002, -0.004],
    ];
    let data = Returns::new(&returns)?.labeled(["A", "B", "C"])?;

    // Windows of 4 periods, 2 apart: 0..4, 2..6 and 4..8.
    let method = MinVariance::default().bounds(WeightBounds::uniform(0.0, 0.6));
    for window in data.rolling(4).step(2).allocate(method)? {
        match window.weights() {
            Ok(weights) => println!("{:?}: {weights:.2}", window.periods()),
            Err(error) => println!("{:?}: {error}", window.periods()),
        }
    }
    Ok(())
}
```

Each window has its own `Result`, so a window the method can't allocate doesn't stop the others. An example is `ZeroVariance`, where an asset's returns don't move over a stretch. To stop at the first window that fails instead, collect into a `Result`, as in `let weights: Result<Vec<_>, _> = windows.map(Window::into_weights).collect();`. A window under 2 periods or longer than the data, or a step of 0, is `CutupError::InvalidConfig` from `allocate`, before any window runs. For a longer example, run:

```bash
cargo run --example rolling
```

### Rebalancing

Give `MinVariance` or `MeanVariance` your current weights to rebalance from them. Turnover is the total weight bought and sold, `Σ|wᵢ − w₀ᵢ|`. Transaction costs are in units of return, so only mean-variance takes them; for min variance with costs, use mean-variance with zero expected returns.

```rust
use cutup::{CutupError, MeanVariance, MinVariance, Returns};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.003,  0.006,  0.001],
    ];
    let data = Returns::new(&returns)?;
    let current = [0.5, 0.3, 0.2];

    // The lowest-variance portfolio within 10% turnover of the current one.
    let capped = data.allocate(&MinVariance::default().current_weights(current).max_turnover(0.1))?;
    let turnover: f64 = capped.iter().zip(current).map(|(w, c)| (w - c).abs()).sum();
    assert!(turnover <= 0.1 + 1e-12);

    // Mean-variance net of 10 basis points a trade.
    let net = data.allocate(
        &MeanVariance::risk_aversion(100.0)
            .current_weights(current)
            .transaction_costs(0.001),
    )?;
    println!("Rebalanced weights: {:?}", net.as_slice());
    Ok(())
}
```

### Black-Litterman

Black-Litterman estimates expected returns rather than allocating. Start from the market weights (or capitalizations) and the market's risk aversion δ, add views, and pass the result to a method that uses expected returns:

```rust
use cutup::{BlackLitterman, CutupError, MeanVariance, Returns, View};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.003,  0.006,  0.001],
    ];
    let data = Returns::new(&returns)?;

    let mu = BlackLitterman::new([0.5, 0.3, 0.2], 2.5)
        // Asset 0 returns 0.1% a period, and you're 60% sure of it.
        .view(View::absolute(0, 0.001).confidence(0.6))
        // Asset 1 beats asset 2 by 0.05% a period.
        .view(View::relative(1, 2, 0.0005))
        .expected_returns(&data)?;

    let weights = data.allocate(&MeanVariance::risk_aversion(2.5).expected_returns(mu))?;
    println!("Black-Litterman weights: {:?}", weights.as_slice());
    Ok(())
}
```

`posterior_covariance` gives the posterior covariance too, `Σ + τΣ` less what the views resolve, as a `CovarianceConfig` to pass along with the posterior returns:

```rust
use cutup::{BlackLitterman, CutupError, MeanVariance, Returns, View};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.003,  0.006,  0.001],
    ];
    let data = Returns::new(&returns)?;
    let model = BlackLitterman::new([0.5, 0.3, 0.2], 2.5)
        .view(View::relative(1, 2, 0.0005).confidence(0.7));

    let method = MeanVariance::risk_aversion(2.5)
        .expected_returns(model.expected_returns(&data)?)
        .covariance(model.posterior_covariance(&data)?);
    let weights = data.allocate(&method)?;
    println!("Black-Litterman weights, posterior covariance: {:?}", weights.as_slice());
    Ok(())
}
```

### Exponentially weighted mean

In place of the sample mean, `data.exponentially_weighted_mean(half_life)` gives each asset's mean with recent periods weighted more: each period's weight halves every `half_life` periods back from the last row. `exponentially_weighted_mean_decay(λ)` takes the decay instead. It's pandas' `ewm().mean()`, the mean `CovarianceConfig::exponentially_weighted` uses, so the two go together:

```rust
use cutup::{CovarianceConfig, CutupError, MaxSharpe, Returns};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.006,  0.008, -0.003],
    ];
    let data = Returns::new(&returns)?;
    let method = MaxSharpe::default()
        .expected_returns(data.exponentially_weighted_mean(3.0)?)
        .covariance(CovarianceConfig::exponentially_weighted(3.0));
    let weights = data.allocate(&method)?;
    println!("Max Sharpe, recent: {:?}", weights.as_slice());
    Ok(())
}
```

### CAPM returns

`data.capm_returns(market_weights, risk_free_rate)` gives each asset the expected return the capital asset pricing model does, `r_f + βᵢ(E[r_m] − r_f)`: its beta to the market portfolio, from the sample covariance, times the market's mean excess return. The market weights are one per asset, in column order or by label, and capitalizations work too. With equal weights it's PyPortfolioOpt's `capm_return`, per period and without compounding. For the returns the market weights imply through a risk aversion instead, `δΣw`, use `BlackLitterman::prior_returns`.

```rust
use cutup::{CutupError, MaxSharpe, Returns};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.006,  0.008, -0.003],
    ];
    let data = Returns::new(&returns)?.labeled(["A", "B", "C"])?;
    // Market capitalizations, and a risk-free rate of 0.01% a period.
    let capm = data.capm_returns([("A", 600.0), ("B", 300.0), ("C", 100.0)], 0.0001)?;
    let weights = data.allocate(&MaxSharpe::default().risk_free_rate(0.0001).expected_returns(capm))?;
    println!("Max Sharpe, CAPM returns: {:?}", weights.as_slice());
    Ok(())
}
```

### James-Stein and Bayes-Stein means

Sample means are noisy, and mean-variance and max Sharpe amplify their differences. `data.james_stein_mean()` shrinks them toward their average, and `data.bayes_stein_mean()` toward the minimum variance portfolio's mean (Jorion, 1986), each by an intensity estimated from the data: the closer the means are next to their noise, the more they're shrunk. James-Stein keeps the average of the means, and Bayes-Stein the minimum variance portfolio's return.

```rust
use cutup::{CutupError, MeanVariance, Returns};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005,  0.003],
        [-0.004,  0.015,  0.002, -0.001],
        [ 0.007,  0.003, -0.006,  0.004],
        [ 0.002, -0.001,  0.004,  0.000],
        [-0.006,  0.008, -0.003,  0.002],
        [ 0.004, -0.002,  0.001, -0.003],
    ];
    let data = Returns::new(&returns)?;
    let method = MeanVariance::risk_aversion(3.0).expected_returns(data.bayes_stein_mean()?);
    let weights = data.allocate(&method)?;
    println!("Mean-variance, Bayes-Stein: {:?}", weights.as_slice());
    Ok(())
}
```

### Ledoit-Wolf shrinkage

`.shrinkage(λ)` takes a fixed intensity. `.ledoit_wolf(target)` estimates it from the returns instead, with Ledoit and Wolf's formulas for the intensity that minimizes the expected error, toward one of two targets: `ShrinkageTarget::ConstantVariance`, the average variance with no correlation, as `.shrinkage(λ)` uses, or `ShrinkageTarget::ConstantCorrelation`, each asset's own variance with the average correlation between them. Whichever of the two is set last applies. Its intensity is for the sample covariance, so it isn't supported with the other estimates below or a covariance of your own.

```rust
use cutup::{CutupError, MinVariance, Returns, ShrinkageTarget};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.006,  0.008, -0.003],
    ];
    let data = Returns::new(&returns)?;
    let method = MinVariance::default().ledoit_wolf(ShrinkageTarget::ConstantCorrelation);
    let weights = data.allocate(&method)?;
    println!("Min variance, shrunk: {:?}", weights.as_slice());
    Ok(())
}
```

### Exponentially weighted covariance and semicovariance

In place of the sample covariance, `CovarianceConfig::exponentially_weighted(half_life)` weights recent periods more: each period's weight halves every `half_life` periods back from the last row. `exponentially_weighted_decay(λ)` takes the decay instead, such as RiskMetrics' daily 0.94, a half-life of about 11.2 periods. It's pandas' `ewm().cov()`, so a long half-life gives the sample covariance.

For downside risk, `CovarianceConfig::semicovariance()` counts only the returns below each asset's mean, and `semicovariance_below(threshold)` only those below a threshold such as 0 or a risk-free rate per period. Shrinkage and regularization apply on top of each.

```rust
use cutup::{CovarianceConfig, CutupError, MinVariance, Returns, RiskParity};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.006,  0.008, -0.003],
    ];
    let data = Returns::new(&returns)?;
    let recent = CovarianceConfig::exponentially_weighted(3.0);
    let downside = CovarianceConfig::semicovariance_below(0.0).shrinkage(0.1);

    let min_variance = data.allocate(&MinVariance::default().covariance(recent))?;
    let risk_parity = data.allocate(&RiskParity::default().covariance(downside))?;
    println!("Min variance, recent: {:?}", min_variance.as_slice());
    println!("Risk parity, downside: {:?}", risk_parity.as_slice());
    Ok(())
}
```

### Your own covariance

Every covariance-based method uses the sample covariance of your returns unless you give it another estimate, such as one from a factor model or another library, with `CovarianceConfig::matrix`. It takes one row and one column per asset, in column order, and checks the matrix is symmetric and positive semidefinite, to rounding. Shrinkage and regularization still apply on top of it.

```rust
use cutup::{CovarianceConfig, CutupError, MinVariance, Returns, RiskParity};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
    ];
    let data = Returns::new(&returns)?;
    let covariance = CovarianceConfig::matrix(&[
        [1.0e-4, 2.0e-5, 0.0],
        [2.0e-5, 4.0e-4, 1.0e-5],
        [0.0, 1.0e-5, 9.0e-5],
    ])?;

    let min_variance = data.allocate(&MinVariance::default().covariance(covariance.clone()))?;
    let risk_parity = data.allocate(&RiskParity::default().covariance(covariance.shrinkage(0.1)))?;
    println!("Min variance: {:?}", min_variance.as_slice());
    println!("Risk parity: {:?}", risk_parity.as_slice());
    Ok(())
}
```

### Mean absolute deviation

`MinMad` is the long-only portfolio with the lowest mean absolute deviation of its returns around their mean, `(1/T) Σₜ |rₜ − r̄|` (Konno and Yamazaki, 1991). It's the variance's role without the squares, so a few large deviations count for less, and it needs no covariance. With `.downside(threshold)`, it's the lowest mean shortfall below a minimum acceptable return instead, `(1/T) Σₜ max(τ − rₜ, 0)`: only returns below `τ` count. The threshold is fixed, since below the portfolio's own mean the shortfalls would be half the MAD, with the same weights. Both are linear programs, solved exactly like `MinCvar`, and take bounds, groups and a target return. `data.mad(&weights)` and `data.downside_mad(&weights, threshold)` measure any portfolio.

```rust
use cutup::{CutupError, MinMad, MinVariance, Returns, WeightBounds};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.003,  0.006,  0.001],
    ];
    let data = Returns::new(&returns)?;

    let least = data.allocate(&MinMad::default().bounds(WeightBounds::uniform(0.0, 0.6)))?;
    let variance = data.allocate(&MinVariance::default())?;
    println!("MAD {:.5} for min MAD, {:.5} for min variance", data.mad(&least)?, data.mad(&variance)?);

    // The least average shortfall below a loss of 0.1% a period.
    let downside = data.allocate(&MinMad::default().downside(-0.001))?;
    println!("short of -0.1% by {:.5} a period", data.downside_mad(&downside, -0.001)?);
    Ok(())
}
```

### Drawdown risk

`MinCdar` is the long-only portfolio with the lowest conditional drawdown at risk (Chekhlov, Uryasev and Zabarankin, 2005): the average of its worst `1 − β` drawdowns, 5% by default. A drawdown is how far the running sum of the portfolio's returns, from 0 before the first period, is below its highest so far, one after each period; the returns are summed, not compounded, which keeps the program linear. With `(1 − β)T` under one period, CDaR is the maximum drawdown, so a confidence near 1 minimizes that.

It depends on the order of the rows, which must be in time order: losses in a row are a deeper drawdown than the same losses spread out. No other method's answer changes when the periods are reordered, unless it's given an [exponentially weighted covariance](#exponentially-weighted-covariance-and-semicovariance), which weights recent periods more. So it suits a budget or a book that mustn't fall far behind its best. It takes bounds, groups and a target return. The full linear program has rows for every period and takes over a minute at 1,000 periods, so `MinCdar` solves it by cutting planes, on a program with a row per cut that each round starts from where the last ended, in milliseconds at that size for tens of assets and a fraction of a second for hundreds. `data.cdar(&weights, β)` measures any portfolio, and `data.stats(&weights)` gives the maximum and average drawdowns too.

```rust
use cutup::{CutupError, MinCdar, MinCvar, Returns};

fn main() -> Result<(), CutupError> {
    // Asset 0 loses three periods in a row; asset 1's losses are as large but spread out.
    let returns = [
        [ 0.012,  0.004, 0.002],
        [-0.010, -0.010, 0.001],
        [-0.010,  0.012, 0.001],
        [-0.010, -0.010, 0.002],
        [ 0.015,  0.012, 0.001],
        [ 0.013, -0.010, 0.002],
        [ 0.010,  0.012, 0.001],
    ];
    let data = Returns::new(&returns)?;

    let cdar = data.allocate(&MinCdar::default().confidence(0.7))?;
    let cvar = data.allocate(&MinCvar::default().confidence(0.7))?;
    for (name, weights) in [("min CDaR", &cdar), ("min CVaR", &cvar)] {
        let stats = data.stats(weights)?;
        println!(
            "{name}: {:.2?}, CDaR {:.4}, max drawdown {:.4}",
            weights.as_slice(),
            stats.cdar(0.7)?,
            stats.max_drawdown(),
        );
    }
    Ok(())
}
```

### Portfolio statistics

`data.stats(&weights)` measures any weights on the same returns: the expected return, the volatility, the Sharpe ratio at a risk-free rate, the diversification ratio, each asset's share of the variance, CVaR at a confidence, the mean absolute deviation, the mean shortfall below a threshold, and drawdowns: the largest, the average, and CDaR, the average of the worst ones at a confidence. They're per period, in the units of the returns, with the sample mean and covariance, so methods are compared on the same footing whatever settings produced their weights. A riskless portfolio, such as cash, has a volatility of 0, and no Sharpe ratio, diversification ratio or risk shares.

A drawdown is how far the running sum of the portfolio's returns, from 0 before the first period, is below its highest so far, after each period. The returns are summed rather than compounded, as linear programs for drawdown risk take them, so with returns of a few percent a period the two differ only in the second order. Unlike the other measures, drawdowns depend on the order of the periods: losses in a row are a deeper drawdown than the same losses spread out.

```rust
use cutup::{CutupError, Hrp, MinVariance, Returns, RiskParity};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.003,  0.006,  0.001],
    ];
    let data = Returns::new(&returns)?;

    for (name, weights) in [
        ("min variance", data.allocate(&MinVariance::default())?),
        ("risk parity", data.allocate(&RiskParity::default())?),
        ("HRP", data.allocate(&Hrp::default())?),
    ] {
        let stats = data.stats(&weights)?;
        println!(
            "{name}: return {:.5}, volatility {:.5}, Sharpe {:.2}, risk shares {:.2?}, CVaR {:.5}",
            stats.expected_return(),
            stats.volatility(),
            // 4% a year, for daily returns.
            stats.sharpe_ratio(0.04 / 252.0).unwrap_or(f64::NAN),
            stats.risk_contributions().unwrap_or_default(),
            stats.cvar(0.8)?,
        );
        println!(
            "    MAD {:.5}, short of 0 by {:.5}, max drawdown {:.5}, CDaR {:.5}",
            stats.mad(),
            stats.downside_mad(0.0)?,
            stats.max_drawdown(),
            stats.cdar(0.8)?,
        );
    }
    Ok(())
}
```

`data.stats_with(&weights, &covariance)` measures them under a `CovarianceConfig` instead, such as the one a method was given, an exponentially weighted covariance or a Black-Litterman posterior: the volatility, the Sharpe ratio, the diversification ratio and the risk shares use its matrix, while the expected return, CVaR, deviations and drawdowns stay those of the returns. With the default config it's `data.stats(&weights)`.

```rust
use cutup::{CovarianceConfig, CutupError, MinVariance, Returns};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.010, -0.020,  0.005],
        [-0.004,  0.015,  0.002],
        [ 0.007,  0.003, -0.006],
        [ 0.002, -0.001,  0.004],
        [-0.003,  0.006,  0.001],
    ];
    let data = Returns::new(&returns)?;
    let recent = CovarianceConfig::exponentially_weighted(2.0);
    let weights = data.allocate(&MinVariance::default().covariance(recent.clone()))?;

    let sample = data.stats(&weights)?;
    let weighted = data.stats_with(&weights, &recent)?;
    println!(
        "volatility {:.5} on the sample covariance, {:.5} on the one it was optimized for",
        sample.volatility(),
        weighted.volatility(),
    );
    Ok(())
}
```

### Reports

`data.allocate(&method)` returns the weights alone. `data.run(&method)` starts the same run, which ends in `.weights()`, the same weights, or in `.report()`: a `Report` of them with what the run can say about how they were found.

```rust
use cutup::{Constraint, CutupError, MinVariance, Returns, WeightBounds};

fn main() -> Result<(), CutupError> {
    let returns = [
        [ 0.004,  0.002,  0.030, -0.020,  0.015],
        [-0.002,  0.003, -0.025,  0.030, -0.010],
        [ 0.003, -0.001,  0.040, -0.015,  0.020],
        [-0.001,  0.004, -0.030,  0.025, -0.012],
        [ 0.002, -0.002,  0.020, -0.010,  0.008],
        [ 0.003,  0.001, -0.015,  0.020, -0.005],
        [-0.003,  0.002,  0.035, -0.025,  0.018],
        [ 0.002, -0.001, -0.020,  0.015, -0.008],
    ];
    let data = Returns::new(&returns)?
        .labeled(["search", "shopping", "video", "social", "display"])?;

    // At most half the budget on search and shopping's platform, which min variance alone
    // would give 83%.
    let bounds = WeightBounds::default()
        .named_group("search platform", ["search", "shopping"], 0.0, 0.5);
    let report = data.run(&MinVariance::default().bounds(bounds)).report()?;

    println!("{}", report.weights());
    println!("optimal: {}", report.status().is_optimal());
    if let Some(objective) = report.objective() {
        println!("variance: {:e}", objective.value());
    }
    // Each constraint the weights are held by, with its price.
    for binding in report.binding() {
        println!("{}: {:e}", binding.constraint(), binding.shadow_price());
    }
    // One constraint's price, or `None` if it doesn't bind: the variance a unit more of the
    // budget on that platform would take off.
    let cost_of_cap = report.shadow_price(&Constraint::group_upper("search platform"));
    assert!(cost_of_cap.is_some_and(|price| price > 0.0));
    Ok(())
}
```

A report has:

- **`weights()`:** the ones `allocate` returns.
- **`status()`:** how they were found, and so what the report certifies. See the table below.
- **`objective()`:** what the method optimized and its value at the weights, such as `Objective::Variance` or `Objective::Cvar`, in the units of your returns.
- **`iterations()`:** the solvers' steps, in all and for the active-set method, the simplex method and Newton's method each.
- **`kkt()`:** the residuals of the optimality conditions at the weights, primal, stationarity, dual and complementarity, each relative to the size of its terms. `within_tolerance()` says whether all four are within `1e-9`.
- **`binding()`:** the constraints that hold with equality at the weights, each with its shadow price. `shadow_price(&constraint)` looks one up.
- **`warnings()`:** `Warning::TooFewPeriods` for a covariance estimated from no more periods than assets, and `Warning::NotUnique` where the solver can tell that other weights reach the same objective.

What a method doesn't have is `None` or empty.

| Status | Methods | What it says |
| --- | --- | --- |
| `Optimal` | `MinVariance`, `MeanVariance`, `MaxSharpe`, `MaxDiversification`, `MinCvar`, `MinMad`, `MinCdar` | The optimality conditions hold at the weights within `1e-9`. |
| `Inexact` | The same | The solver finished, with a residual past that tolerance: the weights are the solver's best, and `kkt()` says how far off they are. |
| `Converged` | `RiskParity` | Its iteration met its own stopping rule. There are no optimality conditions to check, and the one residual is how far another step would have moved a weight. |
| `Rule` | `EqualWeight`, `InverseVolatility`, `InverseVariance`, `Hrp`, `Herc` | The weights are a formula's: nothing was optimized, so there's nothing to certify. |
| `Uncertified` | A method of your own | It implements `allocate` only. Implement `Allocation::solve` to report more. |

A constraint is named by a `Constraint`: `Constraint::Budget`, an asset's floor or cap with `Constraint::lower(label)` and `Constraint::upper(label)`, a group's with `Constraint::group_lower(name)` and `Constraint::group_upper(name)`, `Constraint::TargetReturn`, `Constraint::TargetVolatility` and `Constraint::Turnover`. A group added with `named_group` goes by its name, and one added with `group` by its members' labels joined with `" + "`.

A shadow price is in the objective's units per unit of the constraint's quantity: weight for a bound, a group, the budget and a turnover cap, return for a target return, and volatility for a target volatility.

- **For a limit,** it's what the objective gains per unit the limit is relaxed, and it's never negative. A limit that holds without pushing on the weights binds at a price of zero.
- **For the budget or a target return,** it's the change in the objective per unit the target rises, with its sign: a target return above what min variance earns has a positive price in variance, and one below it a negative price.
- **It's a slope at the weights,** so it prices a small change. As a limit is relaxed, each further unit gains no more than the last, and past some point the limit stops binding.
- **Some optima have more than one set of prices,** such as a linear program's vertex that more constraints hold than it takes. A price is then one of those its constraint can have.
- **`MaxSharpe` and `MaxDiversification` price in the ratio.** Long-only, each asset left out binds at its floor: its price is what the ratio gains per unit of weight the asset may go below 0. The budget's price is the risk-free rate over the portfolio's volatility for `MaxSharpe`, and zero for `MaxDiversification`, whose ratio is the same at any multiple of the weights.

`tests/reference.rs` checks the prices against the slope of the Python reference's optimal objective as each limit moves, and against HiGHS's duals for the linear programs: see [`reference/README.md`](https://github.com/thinkjrs/cutup/blob/main/reference/README.md). For reports on five methods, and a price checked by relaxing its constraint, run:

```bash
cargo run --example report
```

### JSON with `serde`

With the `serde` feature, these all serialize and deserialize:
- `Weights`, `Asset` and `PerAsset`;
- `WeightBounds` and `CovarianceConfig`;
- `Constraint` and `Side`;
- a `Report` and its parts;
- every method, plus `BlackLitterman` and `View`;
- `FrontierPoint`.

`CutupError` and rolling windows serialize, but don't deserialize. The format follows the API rather than cutup's internals: **each method or config is an object whose keys are its builders**, each with its argument. A builder without one, such as `allow_short` or `semicovariance`, takes `true`.

```rust,ignore
use cutup::{MeanVariance, Returns, Weights};

let method: MeanVariance = serde_json::from_str(r#"{
    "risk_aversion": 50.0,
    "bounds": {
        "upper": 0.6,
        "groups": [{"members": ["A", "B"], "lower": 0.0, "upper": 0.7}]
    },
    "covariance": {"shrinkage": 0.1}
}"#)?;
// The same as MeanVariance::risk_aversion(50.0)
//     .bounds(WeightBounds::uniform(0.0, 0.6).group(["A", "B"], 0.0, 0.7))
//     .shrinkage(0.1)
let weights = data.allocate(&method)?;
let json = serde_json::to_string(&weights)?; // {"A":…,"B":…,"C":…}
let back: Weights = serde_json::from_str(&json)?;
```

The forms:

| Type | JSON |
| --- | --- |
| `Asset` | its column, `2`, or its label, `"A"` |
| `PerAsset` | `[0.6, 0.4]` in column order, `{"A": 0.6, "B": 0.4}` by label, or `[[0, 0.6], ["B", 0.4]]` pairs |
| `Weights` | `{"A": 0.6, "B": 0.4}`, in column order |
| `WeightBounds` | `{"lower": 0.0, "upper": 0.3, "assets": [{"asset": "C", "lower": 0.0, "upper": 0.1}], "groups": [{"members": ["A", "B"], "lower": 0.0, "upper": 0.4}]}`; a named group has its `"name"` too, `{"name": "paid", "members": …}` |
| `Constraint` | `{"kind": "budget"}`, `{"kind": "bound", "asset": "A", "side": "upper"}` or `{"kind": "group", "name": "paid", "side": "lower"}`; the other kinds are `"target_return"`, `"target_volatility"` and `"turnover"` |
| `CovarianceConfig` | `{"exponentially_weighted": 11.2, "shrinkage": 0.1}`, or `{"matrix": [[1e-4, 0.0], [0.0, 4e-4]]}`, `{"semicovariance": true}`, `{"ledoit_wolf": "constant_correlation"}` |
| A method | `{"target_return": 0.001, "expected_returns": {"A": 0.0012, "B": 0.0004}, "allow_short": true}`; `{}` for `EqualWeight` or a method's defaults |
| `View` | `{"absolute": "A", "q": 0.001}`, `{"relative": ["A", "B"], "q": 0.0005, "confidence": 0.5}` or `{"portfolio": [0.5, -0.5], "q": 0.0002, "variance": 1e-6}` |
| A rolling window | `{"start": 0, "end": 60, "weights": {…}}`, or `"error"` in place of `"weights"` |
| `Report` | `{"weights": {…}, "status": "rule", "binding": [], "warnings": []}`, with `"objective"`, `"iterations"` and `"kkt"` where it has them |
| `CutupError` | `"no_assets"`, or `{"invalid_config": {"field": "risk_aversion", "value": -1.0}}` |

**Rules:**
- **Defaults:** a setting that's left out is the default, and a method's setting at its default is left out when writing, so `MinVariance::default()` is `{}`. Bounds that aren't the default are written with both `lower` and `upper`. Reading, the bounds' own `lower` left out is 0 and their `upper` left out is no cap, as for `WeightBounds::default()`.
- **Errors:**
  - An unknown key, such as `"uper"`.
  - An array where an object is expected: a method, bounds, an asset's bounds, a group's limits, a covariance config, a Black-Litterman model, a view and a frontier point are each an object.
  - Keys that exclude each other, such as `bounds` with `allow_short`, or two objectives.
  - A missing required key, such as mean-variance's objective.
- **No cap is `null`:** an upper bound of `f64::INFINITY` is written as `null`, which JSON can carry. Inside `assets` and `groups` only an explicit `null` reads back as no cap, so an asset's or a group's missing `upper` is an error.
- **Nothing else that isn't finite is written:** serializing a setting, a bound or a value per asset that's NaN or `-f64::INFINITY` is an error, and so is a setting, or an asset's or a group's `lower`, that's `f64::INFINITY`, and a weight among `Weights`, or a frontier point's return or volatility, that isn't finite. JSON would write each as `null`, which reads back as not set, as no cap, or not at all. A value per asset of `f64::INFINITY` is `null`, as a cap is. An error's value is written as it is, so one that isn't finite is `null`.
- **Weights are in the order of their keys:** read them with a reader that keeps it, as `serde_json::from_str`, `from_slice` and `from_reader` do. `serde_json::Value` sorts an object's keys unless serde_json's `preserve_order` feature is on, and weights read through it in another order than the data's are a `LabelMismatch` when used with the data.
- **Checks:** a given covariance matrix is checked as `CovarianceConfig::matrix` checks it. Everything else is checked when a method uses it, as for the builders.
- **Formats:** values per asset take several forms and limits can be `null`, so this needs a self-describing format such as JSON, not one like bincode. It also needs one that writes an object's keys: MessagePack through `rmp_serde::to_vec` writes an object as an array of its values, which is an error to read, and `rmp_serde::to_vec_named` writes the keys. serde_json's `arbitrary_precision` feature, turned on anywhere in a build, hands numbers over in a form these don't read: a bound or a value per asset written as a decimal then fails to parse.

<a id="upgrading-from-03"></a>

### Upgrading

cutup's own API breaks only in 2.0. A minor release can still raise the Rust version it needs, or move the `nalgebra` and `ts-rs` features to a breaking version of those crates, as [Installation](#installation) says. Code that builds on 1.0 builds on 1.1.0 unchanged. [Upgrading](https://cutup.thinkjrs.dev/docs/upgrading) covers every version, with the fixes that change weights.

1.0.0 breaks one thing: it removes the two names that 0.3.0 deprecated. Code that builds on 0.3.13 without deprecation warnings builds on 1.0.0 unchanged, and no weights change.

| Removed | Replacement |
| --- | --- |
| `PortfolioAllocator` | `Returns` |
| `Returns::from_returns(&rows)` | `Returns::new(&rows)` |

Code written for 0.2 has more to change, since 0.3.0 made the methods values passed to `allocate`: [`docs/UPGRADING.md`](https://github.com/thinkjrs/cutup/blob/main/docs/UPGRADING.md) maps each name it removed to its replacement.

## Examples

Each runs with `cargo run --example <name>` and prints a table to compare.

| Example | What it shows |
| --- | --- |
| [`basic`](https://github.com/thinkjrs/cutup/blob/main/examples/basic.rs) | Min variance from prices, long-only and long-short, against an equal split. |
| [`compare`](https://github.com/thinkjrs/cutup/blob/main/examples/compare.rs) | Every method's weights on the same prices, side by side. |
| [`groups`](https://github.com/thinkjrs/cutup/blob/main/examples/groups.rs) | Caps and a floor on single assets and on groups of them, with min variance, mean-variance and min CVaR, and the errors for groups no portfolio can meet. |
| [`rebalance`](https://github.com/thinkjrs/cutup/blob/main/examples/rebalance.rs) | Trading from current weights: min variance with no limit, a turnover cap and a turnover penalty, and mean-variance net of transaction costs. |
| [`black_litterman`](https://github.com/thinkjrs/cutup/blob/main/examples/black_litterman.rs) | The sample mean, the market-implied returns and both blended with views, and mean-variance on each. |
| [`tail_risk`](https://github.com/thinkjrs/cutup/blob/main/examples/tail_risk.rs) | Min CVaR against min variance on an asset with rare large losses, at two confidences and with a target return. |
| [`drawdown`](https://github.com/thinkjrs/cutup/blob/main/examples/drawdown.rs) | Min MAD, the least shortfall and min CDaR against min variance, on two assets with the same returns in a different order. |
| [`rolling`](https://github.com/thinkjrs/cutup/blob/main/examples/rolling.rs) | Min variance weights over rolling windows as one asset turns volatile. |
| [`report`](https://github.com/thinkjrs/cutup/blob/main/examples/report.rs) | Reports on five methods' weights under the `groups` example's limits: the status, the objective, the solvers' steps, the residuals and each binding constraint's shadow price, and one price checked by relaxing its constraint. |
| [`estimators`](https://github.com/thinkjrs/cutup/blob/main/examples/estimators.rs) | The same short history under three covariance estimates and three estimates of the means, and how far the weights move with each. |
| [`frontier`](https://github.com/thinkjrs/cutup/blob/main/examples/frontier.rs) | The efficient frontier's points, with min variance at its left end and max Sharpe placed on it. |
| [`target_volatility`](https://github.com/thinkjrs/cutup/blob/main/examples/target_volatility.rs) | The most return at a set volatility: where the target binds, what happens on either side of that, and its shadow price checked by raising it. |
| [`labels`](https://github.com/thinkjrs/cutup/blob/main/examples/labels.rs) | Weights, settings, a report and errors by the assets' names, and the same answer with the columns in another order. |
| [`json`](https://github.com/thinkjrs/cutup/blob/main/examples/json.rs) | Methods and their settings read from JSON, and weights, a report and an error written to it. Needs the `serde` feature: `cargo run --features serde --example json`. |

## Sample app

[`apps/campaigns`](https://github.com/thinkjrs/cutup/tree/main/apps/campaigns) is a Next.js app that splits an ad budget across six ad platforms with cutup. Each platform is an asset, and its return on a day is what a unit of spend bought there: impressions, clicks, link clicks or views.
- **Two engines:** the same Rust runs on Vercel as native serverless functions or in the browser as WebAssembly, and a switch picks which. Each result says which engine answered and how long it took.
- **The features it uses:** requests and replies are JSON through the `serde` feature, and the frontend's TypeScript types come from the `ts-rs` feature.
- **Packaging:** it isn't part of the published crate.

## Testing

```bash
cargo test
```

Besides unit tests and doctests, `tests/reference.rs` and the solvers' unit tests check every method and estimator against independent Python implementations, on fixed datasets that include singular and ill-conditioned ones.

`cargo bench` times the solver and clustering methods at 10, 100 and 500 assets, and the linear programs at 250 to 5,000 periods, then a report on each: [size limits](#size-limits) sums up the weights' times. [`docs/BENCHMARKS.md`](https://github.com/thinkjrs/cutup/blob/main/docs/BENCHMARKS.md) has the baseline numbers.

`fuzz/` holds fuzz targets for the constructors, every allocation method, `Weights` and the JSON every type reads, run with `cargo +nightly fuzz run <target>`. [`docs/FUZZING.md`](https://github.com/thinkjrs/cutup/blob/main/docs/FUZZING.md) describes them.

`cargo mutants` checks that the tests notice small changes to the code. [`docs/MUTATION.md`](https://github.com/thinkjrs/cutup/blob/main/docs/MUTATION.md) describes the setup and the mutants known to survive.

### Verified against

Each is checked against the reference, and where a library implements the same thing, cross-checked against it too. Where an optimum needn't be unique, as for the linear programs, the test compares the objective rather than the weights.

| What | Reference | Cross-checked against |
| --- | --- | --- |
| `EqualWeight`, `InverseVolatility`, `InverseVariance` | Closed forms in NumPy | |
| `MinVariance`, `MeanVariance` and `MaxSharpe`, long-short | Closed forms in NumPy, minimum-norm when Σ is singular | |
| `MinVariance` and `MeanVariance`, long-only, with bounds and groups | Support enumeration: the exact solution on every subset of assets | PyPortfolioOpt |
| Target volatility and the efficient frontier | Closed forms, or support enumeration and SciPy's `brentq` long-only | PyPortfolioOpt |
| `MaxSharpe` long-only, `MaxDiversification` | Support enumeration, and SciPy's `linprog` for unbounded ratios | |
| `RiskParity` | Cyclical coordinate descent | |
| `Hrp` | PyPortfolioOpt, and riskfolio-lib with shrinkage or regularization | PyPortfolioOpt |
| `Herc` | riskfolio-lib | |
| Rebalancing: turnover caps, penalties and costs | Support enumeration, and SciPy's `linprog` for the reachable range | PyPortfolioOpt |
| `MinCvar` | SciPy's `linprog` (HiGHS) on the primal program | PyPortfolioOpt, riskfolio-lib |
| `MinMad` | SciPy's `linprog` (HiGHS) on the primal program | riskfolio-lib |
| `MinCdar` | SciPy's `linprog` (HiGHS) on the full program | riskfolio-lib |
| The simplex solver | SciPy's `linprog` (HiGHS) on random programs | |
| `BlackLitterman` | PyPortfolioOpt for the returns, and the posterior covariance written out in NumPy | PyPortfolioOpt and riskfolio-lib, for the posterior covariance |
| Ledoit-Wolf shrinkage | scikit-learn, and the constant-correlation estimate written out from Ledoit and Wolf's code | PyPortfolioOpt |
| Exponentially weighted and semi covariances | Their definitions in NumPy | pandas, riskfolio-lib, PyPortfolioOpt |
| Exponentially weighted, CAPM, James-Stein and Bayes-Stein means | Their definitions in NumPy | pandas, riskfolio-lib, PyPortfolioOpt |
| `PortfolioStats` | Closed forms in NumPy | PyPortfolioOpt, riskfolio-lib |
| Log returns | NumPy's `log1p` | PyPortfolioOpt |

[`reference/README.md`](https://github.com/thinkjrs/cutup/blob/main/reference/README.md) gives each reference and its tolerance in full. The expected values are committed, so `cargo test` doesn't need Python, and when either side changes, CI checks the Python still reproduces them.

## License

This project is licensed under the MIT License.
