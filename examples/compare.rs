//! Runs every allocation method on the same prices and prints the weights side by side, with
//! each row's volatility.
//!
//! ```bash
//! cargo run --example compare
//! ```
//!
//! The data is the `basic` example's: 13 periods of 4 assets' prices, here as rows. It's small
//! on purpose, so that 20 rows of weights fit on a screen and a difference between two methods
//! can be traced to a column. The cost of so short a history is the tail measures' setting,
//! below. Several methods are here twice, with the setting a user would most often change:
//! short positions, shrinkage, a cap, the linkage.

use cutup::{
    Allocation, CutupError, EqualWeight, Herc, Hrp, InverseVariance, InverseVolatility, Linkage,
    MaxDiversification, MaxSharpe, MeanVariance, MinCdar, MinCvar, MinMad, MinVariance, Returns,
    RiskParity, WeightBounds,
};

/// The cap on each asset in the capped row.
const CAP: f64 = 0.3;

fn main() -> Result<(), CutupError> {
    #[rustfmt::skip]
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

    // Boxed as `dyn Allocation`, methods of different types go in one list, as a method chosen
    // at run time would be held.
    let methods: Vec<(&str, Box<dyn Allocation>)> = vec![
        // Three rules that solve nothing: the first ignores the data, and the other two look
        // at each asset's own risk and at no correlation.
        ("Equal weight", Box::new(EqualWeight)),
        ("Inverse volatility", Box::new(InverseVolatility)),
        ("Inverse variance", Box::new(InverseVariance)),
        // The optimizers are long-only by default, and `allow_short` removes the floor of 0.
        (
            "Min variance",
            Box::new(MinVariance::default().allow_short()),
        ),
        // Shrinkage blends the sample covariance with a scaled identity: 0 is the sample's,
        // and 1 ignores the correlations. 12 periods estimate them poorly, which is its case.
        (
            "Min variance, 20% shrinkage",
            Box::new(MinVariance::default().allow_short().shrinkage(0.2)),
        ),
        ("Long-only min variance", Box::new(MinVariance::default())),
        (
            "Long-only min variance, ≤ 30% each",
            Box::new(MinVariance::default().bounds(WeightBounds::uniform(0.0, CAP))),
        ),
        // Risk aversion γ trades expected return against variance. Returns per period are
        // small, so it takes a γ this large for the variance to count for much.
        (
            "Mean-variance, γ = 100",
            Box::new(MeanVariance::risk_aversion(100.0).allow_short()),
        ),
        (
            "Long-only mean-variance, γ = 100",
            Box::new(MeanVariance::risk_aversion(100.0)),
        ),
        (
            "Max Sharpe, r_f = 0",
            Box::new(MaxSharpe::default().allow_short()),
        ),
        (
            "Long-only max Sharpe, r_f = 0",
            Box::new(MaxSharpe::default()),
        ),
        // 12 periods of returns are too few for a tail of 5%, the default, so these look at the
        // worst 25%: 3 periods, or for CDaR 3 drawdowns.
        (
            "Min CVaR, worst 25%",
            Box::new(MinCvar::default().confidence(0.75)),
        ),
        ("Min MAD", Box::new(MinMad::default())),
        (
            "Min CDaR, worst 25%",
            Box::new(MinCdar::default().confidence(0.75)),
        ),
        (
            "Max diversification",
            Box::new(MaxDiversification::default()),
        ),
        ("Risk parity", Box::new(RiskParity::default())),
        // The hierarchical methods cluster the assets first, and the linkage is how the
        // distance between two clusters is measured. Single is the default.
        ("HRP, single linkage", Box::new(Hrp::default())),
        (
            "HRP, Ward linkage",
            Box::new(Hrp::default().linkage(Linkage::Ward)),
        ),
        ("HERC, single linkage", Box::new(Herc::default())),
        (
            "HERC, Ward linkage",
            Box::new(Herc::default().linkage(Linkage::Ward)),
        ),
    ];

    // Padding counts characters, so the widest label sets the column.
    let width = methods
        .iter()
        .map(|(name, _)| name.chars().count())
        .max()
        .unwrap_or(0)
        + 2;
    println!(
        "{:<width$}{:>9}{:>9}{:>9}{:>9}{:>12}",
        "Method", "Asset 0", "Asset 1", "Asset 2", "Asset 3", "volatility"
    );
    let mut rows = Vec::new();
    for (name, method) in &methods {
        let weights = data.allocate(method)?;
        // The volatility of the weights' return per period, by the sample covariance.
        let volatility = data.stats(&weights)?.volatility();
        print!("{name:<width$}");
        for w in &weights {
            print!("{w:>9.3}");
        }
        println!("{volatility:>12.5}");
        rows.push((*name, weights, volatility));
    }

    let row = |name: &str| {
        let found = rows.iter().find(|(row, _, _)| *row == name);
        found.expect("a row by that name")
    };
    let least = row("Min variance").2;
    let least_long_only = row("Long-only min variance").2;
    for (name, weights, volatility) in &rows {
        // Every method spends the whole budget.
        let total: f64 = weights.iter().sum();
        assert!((total - 1.0).abs() < 1e-9, "{name} sums to {total}");
        // No row has less volatility than min variance, and no row without a short position
        // less than long-only min variance: that is what each of the two minimizes.
        assert!(*volatility >= least - 1e-12, "{name}");
        if weights.iter().all(|w| *w >= 0.0) {
            assert!(*volatility >= least_long_only - 1e-12, "{name}");
        }
    }
    // Equal weight has more than twice the least volatility here, and the cap holds.
    assert!(row("Equal weight").2 > 2.0 * least);
    let capped = &row("Long-only min variance, ≤ 30% each").1;
    assert!(capped.iter().all(|w| *w <= CAP + 1e-9));
    Ok(())
}
