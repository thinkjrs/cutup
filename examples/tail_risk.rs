//! Compares min variance with min CVaR on three assets, one of which earns a steady carry and
//! now and then loses a lot at once.
//!
//! ```bash
//! cargo run --example tail_risk
//! ```
//!
//! Variance counts gains and losses alike and squares them, so an asset whose volatility looks
//! modest can still hide rare, large losses. CVaR at `β` is the average loss over the worst
//! `1 − β` of the periods, so it looks at those losses directly.
//!
//! The data is 500 periods of three assets, generated from sines so that every run sees the
//! same history, with a loss of 3% added to `carry` one period in 50. That makes 10 crashes,
//! against tails of 25 periods at 95% and 5 at 99%, so the first tail has room for all of them
//! and the second for half. Each row prints the weights, then the mean return, the volatility,
//! the CVaR at 95% and at 99% and the worst period, all per period.

use cutup::{CutupError, MinCvar, MinVariance, PortfolioStats, Returns, WeightBounds, Weights};

const ASSETS: [&str; 3] = ["bonds", "carry", "equity"];

/// The last row's expected return, by the sample mean: 0.03% a period.
const TARGET: f64 = 0.0003;

/// The last row's cap on each asset.
const CAP: f64 = 0.6;

/// 500 periods of returns. Carry earns 0.08% a period with little noise but loses 3% one
/// period in 50. Bonds are steady, and equity is riskier with symmetric swings.
fn returns() -> Vec<[f64; 3]> {
    (0..500)
        .map(|t| {
            let s = t as f64;
            let crash = if t % 50 == 17 { -0.03 } else { 0.0 };
            [
                0.0001 + 0.003 * (1.3 * s).sin() + 0.001 * (3.7 * s).cos(),
                0.0008 + 0.002 * (2.9 * s).cos() + crash,
                0.0004 + 0.008 * (0.7 * s).sin() + 0.004 * (2.3 * s).cos(),
            ]
        })
        .collect()
}

fn main() -> Result<(), CutupError> {
    let data = Returns::new(&returns())?.labeled(ASSETS)?;

    print!("{:<30}", "");
    for asset in ASSETS {
        print!("{asset:>9}");
    }
    println!(
        "{:>10}{:>12}{:>10}{:>10}{:>10}",
        "mean", "volatility", "CVaR 95", "CVaR 99", "worst"
    );
    let least_variance = data.allocate(&MinVariance::default())?;
    let by_variance = row(&data, "Min variance", &least_variance)?;

    // The confidence β sets the tail: the worst 5% of periods, the default, or the worst 1%.
    // A higher β looks at rarer losses and needs more history for them: 500 periods leave 25
    // in the first tail and 5 in the second.
    let at_95 = data.allocate(&MinCvar::default().confidence(0.95))?;
    let by_cvar_95 = row(&data, "Min CVaR at 0.95", &at_95)?;
    let at_99 = data.allocate(&MinCvar::default().confidence(0.99))?;
    let by_cvar_99 = row(&data, "Min CVaR at 0.99", &at_99)?;

    // Min CVaR alone holds mostly bonds, and earns what they earn. A target return, by the
    // sample mean, and a cap on each asset, as for mean-variance: the least CVaR among the
    // portfolios that earn the target.
    let method = MinCvar::default()
        .target_return(TARGET)
        .bounds(WeightBounds::uniform(0.0, CAP));
    let targeted = data.allocate(&method)?;
    let by_target = row(&data, "  0.03% a period, each ≤ 60%", &targeted)?;

    // Each of the first three rows is the best of the four at the measure it minimizes: min
    // variance at volatility, and each min CVaR at the CVaR of its own confidence. The last
    // row minimizes under a target and a cap, so it's the best at none.
    let rows = [&by_variance, &by_cvar_95, &by_cvar_99, &by_target];
    for other in rows {
        assert!(by_variance.volatility() <= other.volatility() + 1e-12);
        assert!(by_cvar_95.cvar(0.95)? <= other.cvar(0.95)? + 1e-12);
        assert!(by_cvar_99.cvar(0.99)? <= other.cvar(0.99)? + 1e-12);
    }
    // The point of the example: min CVaR holds less than half of min variance's `carry`, and
    // takes more than a tenth off the 95% CVaR, for a little more volatility.
    assert!(at_95["carry"] < 0.5 * least_variance["carry"]);
    assert!(at_99["carry"] < at_95["carry"] - 0.01);
    assert!(by_cvar_95.cvar(0.95)? < 0.9 * by_variance.cvar(0.95)?);
    assert!(by_cvar_95.volatility() > by_variance.volatility() + 1e-5);
    // The last row earns its target within its cap, which the rows above don't, and pays for
    // it in tail risk.
    assert!(by_target.expected_return() >= TARGET - 1e-9);
    assert!(targeted.iter().all(|w| *w <= CAP + 1e-9));
    assert!(by_cvar_95.expected_return() < TARGET - 1e-4);
    assert!(by_target.cvar(0.95)? > 1.5 * by_cvar_95.cvar(0.95)?);
    Ok(())
}

/// Prints `weights` in a row after `name`, then their mean return, volatility, CVaR at 95% and
/// at 99% and worst period, and returns the statistics those come from.
fn row(data: &Returns, name: &str, weights: &Weights) -> Result<PortfolioStats, CutupError> {
    let stats = data.stats(weights)?;
    print!("{name:<30}");
    for w in weights {
        print!("{w:>9.3}");
    }
    // CVaR at a confidence near 1 is the worst single period.
    println!(
        "{:>10.5}{:>12.5}{:>10.5}{:>10.5}{:>10.5}",
        stats.expected_return(),
        stats.volatility(),
        stats.cvar(0.95)?,
        stats.cvar(0.99)?,
        stats.cvar(0.999)?,
    );
    Ok(stats)
}
