//! The shortest whole program: prices in, min variance weights out, and what they buy over an
//! equal split.
//!
//! ```bash
//! cargo run --example basic
//! ```
//!
//! The data is 13 periods of 4 assets' prices in one flat slice, one period after another, as a
//! CSV read row by row or a JavaScript `Float64Array` gives them. 13 prices make 12 returns,
//! which is few, but enough to read every number here by eye. An asset is any series a share of
//! a budget can go to. Each row prints the weights, then their variance and volatility per
//! period.

use cutup::{CutupError, EqualWeight, MinVariance, Returns, Weights};

/// The number of assets, which is how many values of the flat slice make a period.
const ASSETS: usize = 4;

fn main() -> Result<(), CutupError> {
    #[rustfmt::skip]
    let prices = [
        125.0, 1500.0, 210.0, 600.0,
        123.0, 1520.0, 215.0, 620.0,
        130.0, 1510.0, 220.0, 610.0,
        128.0, 1530.0, 225.0, 630.0,
        131.0, 1525.0, 223.0, 640.0,
        129.5, 1550.0, 228.0, 635.0,
        133.0, 1545.0, 226.0, 650.0,
        135.5, 1560.0, 231.0, 645.0,
        134.0, 1580.0, 229.0, 660.0,
        137.0, 1575.0, 234.0, 668.0,
        136.0, 1600.0, 238.0, 662.0,
        139.5, 1595.0, 236.0, 675.0,
        141.0, 1615.0, 241.0, 680.0,
    ];

    // Prices become simple returns, each period's change over the one before. For rows rather
    // than a flat slice use `from_prices`, and for returns you already have, `new` or
    // `new_flat`.
    let data = Returns::from_prices_flat(&prices, ASSETS)?;

    // The baseline to beat: the same share in each asset, which uses nothing from the data.
    let equal = data.allocate(&EqualWeight)?;
    // Min variance is long-only by default: no weight below 0, and none above 1.
    let long_only = data.allocate(&MinVariance::default())?;
    // Allowing short positions removes the floor of 0, so a weight can be negative.
    let long_short = data.allocate(&MinVariance::default().allow_short())?;

    println!(
        "{:<24}{:>9}{:>9}{:>9}{:>9}{:>12}{:>12}",
        "", "Asset 0", "Asset 1", "Asset 2", "Asset 3", "variance", "volatility"
    );
    let equal_variance = row(&data, "Equal weight", &equal)?;
    let long_only_variance = row(&data, "Long-only min variance", &long_only)?;
    let long_short_variance = row(&data, "Min variance", &long_short)?;

    // The weights are in the order of the columns. `as_slice` gives them as `&[f64]`, to pass
    // on to whatever spends the budget.
    println!(
        "\nLong-only min variance weights: {:?}",
        long_only.as_slice()
    );

    // Every portfolio is the whole budget.
    for weights in [&equal, &long_only, &long_short] {
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
    // Long-only weights are within 0 and 1, and here the third asset is left out: it's at its
    // floor of 0, where the long-short portfolio shorts it.
    assert!(long_only.iter().all(|w| (0.0..=1.0).contains(w)));
    assert!(long_only[2].abs() < 1e-12 && long_short[2] < -1e-3);
    // Min variance has less than a quarter of the equal split's variance here, and removing
    // the floor can only lower it further.
    assert!(long_only_variance < 0.25 * equal_variance);
    assert!(long_short_variance < long_only_variance);
    Ok(())
}

/// Prints `weights` in a row after `name`, then their variance and volatility, and returns the
/// variance.
fn row(data: &Returns, name: &str, weights: &Weights) -> Result<f64, CutupError> {
    let volatility = data.stats(weights)?.volatility();
    let variance = volatility * volatility;
    print!("{name:<24}");
    for w in weights {
        print!("{w:>9.3}");
    }
    println!("{variance:>12.4e}{volatility:>12.5}");
    Ok(variance)
}
