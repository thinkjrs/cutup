# Upgrading from 0.2

This is for code written against cutup 0.2. The [README](https://github.com/thinkjrs/cutup#upgrading) covers the step from 0.3 to 1.0, which only removes two names, and the tables below already give their 1.0 replacements, so they take 0.2 code straight to 1.0.

0.3.0 removed the `PortfolioAllocator` methods, `run_portfolio_allocation` and the config structs that were deprecated in 0.2.8. Their [0.2.8 docs](https://docs.rs/cutup/0.2.8/cutup/) still have the deprecation notes. In 0.2.8, each one returned exactly what `allocate` returns for its replacement, so switching changes no weights. The old min variance, mean-variance and max Sharpe methods are long-short unless their name starts with `long_only_`, while `MinVariance`, `MeanVariance` and `MaxSharpe` are long-only unless you call `.allow_short()`. The other methods were always long-only.

| Removed | Replacement |
| --- | --- |
| `allocator.ew_allocation()` | `data.allocate(&EqualWeight)?` |
| `inverse_volatility_allocation()` | `allocate(&InverseVolatility)` |
| `inverse_variance_allocation()` | `allocate(&InverseVariance)` |
| `min_variance_allocation()` | `allocate(&MinVariance::default().allow_short())` |
| `min_variance_allocation_with_config(&c)` | `allocate(&MinVariance::default().allow_short().covariance(c))` |
| `long_only_min_variance_allocation()` | `allocate(&MinVariance::default())` |
| `long_only_min_variance_allocation_with_config(&c)` | `allocate(&MinVariance::default().covariance(c))` |
| `long_only_min_variance_allocation_with_bounds(&c, &b)` | `allocate(&MinVariance::default().covariance(c).bounds(b))` |
| `mean_variance_allocation(&MeanVarianceConfig::risk_aversion(γ))` | `allocate(&MeanVariance::risk_aversion(γ).allow_short())` |
| `long_only_mean_variance_allocation(&MeanVarianceConfig::target_return(ρ))` | `allocate(&MeanVariance::target_return(ρ))` |
| `long_only_mean_variance_allocation_with_bounds(&config, &b)` | `allocate(&MeanVariance::risk_aversion(γ).bounds(b))`, or `target_return(ρ)` |
| `max_sharpe_allocation(&config)` | `allocate(&MaxSharpe::default().allow_short())` |
| `long_only_max_sharpe_allocation(&config)` | `allocate(&MaxSharpe::default())` |
| `max_diversification_allocation()`, `_with_config(&c)` | `allocate(&MaxDiversification::default())`, `.covariance(c)` |
| `risk_parity_allocation()`, `_with_config(&config)` | `allocate(&RiskParity::default())` |
| `hrp_allocation()`, `_with_config(&config)` | `allocate(&Hrp::default())` |
| `hrp_cluster_order(&config)` | `Hrp::default().linkage(l).cluster_order(&data)` |
| `herc_allocation()`, `_with_config(&config)` | `allocate(&Herc::default())` |
| `run_portfolio_allocation(prices)` | `Returns::from_prices(&prices)?.allocate(&MinVariance::default().allow_short())` |

The config structs' settings are setters on the values, without the `with_`:

| Removed | Replacement |
| --- | --- |
| `.with_expected_returns(dvector![..])` | `.expected_returns([..])`, which takes a `Vec<f64>`, an array or a slice, such as `mu.as_slice()` for a `DVector` |
| `.with_risk_budgets(dvector![..])` | `.risk_budgets([..])` |
| `.with_covariance(c)` | `.covariance(c)`, or `.shrinkage(λ)` and `.regularization(ε)` directly |
| `.with_risk_free_rate(r)` | `.risk_free_rate(r)` |
| `.with_linkage(l)`, `.with_clusters(k)`, `.with_max_clusters(m)` | `.linkage(l)`, `.clusters(k)`, `.max_clusters(m)` |

The other changes in 0.3.0 that code can meet:

| 0.2 | 0.3 |
| --- | --- |
| `CovarianceConfig::default().with_shrinkage(λ).with_regularization(ε)` | `CovarianceConfig::default().shrinkage(λ).regularization(ε)`. Its fields are private: set them with these, and read them with `config.lambda()` and `config.epsilon()` instead of `config.shrinkage` and `config.regularization`. |
| `weights.to_hashmap()` | `weights.iter().copied().enumerate().collect::<HashMap<_, _>>()`, `weights.labeled().collect::<HashMap<_, _>>()` by label, or `weights.as_slice()` |
| `InverseVolatility::default()`, `InverseVariance::default()` | Unchanged, and now also plain `InverseVolatility` and `InverseVariance`, as with `EqualWeight` |
| `PortfolioAllocator` | `Returns`, since it holds the data and the methods are values. `PortfolioAllocator` was a deprecated alias through 0.3.x, and 1.0.0 removes it. |
| `from_prices(dmatrix![..])`, `from_returns(dmatrix![..])` | `Returns::from_prices(&[[..], ..])` and `Returns::new(&[[..], ..])` with rows, or `from_prices_flat(&values, assets)` and `new_flat(&values, assets)` with one row-major slice. To keep passing a `DMatrix`, turn on the `nalgebra` feature and call `from_prices_matrix(m)` or `from_matrix(m)`. `from_returns` was a deprecated name for `new` through 0.3.x, and 1.0.0 removes it. |
| `Hrp` and `Herc` are `Copy` and `Eq` | They're `Clone` and `PartialEq`, since they now take `.covariance(..)`, `.shrinkage(λ)` and `.regularization(ε)`. Clone a value to reuse it. |
| `WeightBounds::per_asset(lower, upper)` takes `Vec<f64>`s | It takes values per asset, in column order or by asset. Arrays, `Vec`s and slices still work, but a bare `.collect()` passed to it no longer infers its type: collect into a `Vec<f64>`. |
| Rust 1.78 or newer | Rust 1.85 or newer. cutup itself moves to edition 2024, which doesn't affect crates that depend on it. |

Code that matches on errors, or compares weights, meets five more:

- **Errors name assets by label as well as column.** `ZeroVariance` and `NonFiniteWeight` are `{ column, asset }`, with `asset` the label, where they were `{ asset }` with the column.
- **A per-asset value out of range** is `InvalidAssetValue`, where it was `InvalidConfig`.
- **`DimensionMismatch` has a `field`** naming the setting.
- **A Black-Litterman `View`** on a column out of range is `UnknownAsset`, and a relative view of an asset against itself `DuplicateAsset`, where both were `InvalidConfig`.
- **`Weights` compare their labels** as well as their values. Weights from labeled data aren't equal to `Weights::from(vec)` with the same values, which are labeled by column.
