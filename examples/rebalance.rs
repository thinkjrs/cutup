//! Rebalances a four-asset portfolio from its current weights: min variance with no limit, with
//! a turnover cap and with a turnover penalty, then mean-variance net of transaction costs.
//!
//! ```bash
//! cargo run --example rebalance
//! ```
//!
//! The data is 120 periods of four assets, generated from sines so that every run and every
//! machine sees the same history. Their risks are far apart, from bonds to commodities, and
//! the current weights are a quarter in each, so the portfolio a method wants is a long way
//! from the one held, and how far to trade toward it is the question.
//!
//! Turnover is the total weight bought and sold, `Σ|wᵢ − w₀ᵢ|`, so moving 10% from one asset
//! to another is a turnover of 0.2. Each row prints the weights, their turnover from the
//! current ones and their volatility, all per period.

use cutup::{CutupError, MeanVariance, MinVariance, Returns, Weights};

const ASSETS: [&str; 4] = ["bonds", "credit", "equity", "commodities"];

/// The weights held now, which every row trades from.
const CURRENT: [f64; 4] = [0.25, 0.25, 0.25, 0.25];

/// The turnover caps, the wider first.
const CAPS: [f64; 2] = [0.2, 0.05];

/// The turnover penalties κ, in units of variance, so they're small, as variances per period
/// are.
const PENALTIES: [f64; 2] = [0.00001, 0.0001];

/// The costs of trading, in units of the expected return per period: a trade's cost spread
/// over the periods it's held. 0.0001 is 1% held for 100 periods.
const COSTS: [f64; 2] = [0.00003, 0.0001];

/// Mean-variance's risk aversion.
const GAMMA: f64 = 10.0;

/// 120 periods of returns: bonds steady, credit a little riskier, equity and commodities the
/// riskiest, each with its own cycles so that they're imperfectly correlated.
fn returns() -> Vec<[f64; 4]> {
    (0..120)
        .map(|t| {
            let t = t as f64;
            let market = 0.010 * (0.7 * t).sin();
            [
                0.0002 + 0.002 * (1.3 * t).cos(),
                0.0003 + 0.3 * market + 0.003 * (2.1 * t).sin(),
                0.0006 + market + 0.008 * (0.4 * t).cos(),
                0.0004 - 0.4 * market + 0.012 * (1.7 * t).sin(),
            ]
        })
        .collect()
}

fn main() -> Result<(), CutupError> {
    let data = Returns::new(&returns())?.labeled(ASSETS)?;

    print!("{:<34}", "");
    for asset in ASSETS {
        print!("{asset:>12}");
    }
    println!("{:>10}{:>12}", "turnover", "volatility");
    // A turnover cap of 0 keeps the current weights, which gives their volatility.
    let current = MinVariance::default()
        .current_weights(CURRENT)
        .max_turnover(0.0);
    let held = row(&data, "Current", &data.allocate(&current)?)?;

    // Min variance as if from cash: it moves as far as it takes.
    let free = row(
        &data,
        "Min variance",
        &data.allocate(&MinVariance::default())?,
    )?;

    // A cap is for a hard limit, such as a trading budget: the least variance within it, each
    // trade going where it cuts the most.
    let mut capped = Vec::new();
    for cap in CAPS {
        let method = MinVariance::default()
            .current_weights(CURRENT)
            .max_turnover(cap);
        let weights = data.allocate(&method)?;
        capped.push(row(&data, &format!("  turnover at most {cap}"), &weights)?);
    }

    // A penalty κ‖w − w₀‖² on trading instead, for when trading is a cost to weigh rather
    // than a limit: it trades less the higher κ, but nothing fixes the turnover in advance.
    let mut penalized = Vec::new();
    for kappa in PENALTIES {
        let method = MinVariance::default()
            .current_weights(CURRENT)
            .turnover_penalty(kappa);
        let weights = data.allocate(&method)?;
        penalized.push(row(&data, &format!("  penalty {kappa}"), &weights)?);
    }

    // Mean-variance net of proportional costs: a trade has to earn its cost back, so higher
    // costs leave the weights nearer the current.
    let method = MeanVariance::risk_aversion(GAMMA);
    let costless = row(&data, "Mean-variance", &data.allocate(&method)?)?;
    let mut costed = Vec::new();
    for cost in COSTS {
        let method = MeanVariance::risk_aversion(GAMMA)
            .current_weights(CURRENT)
            .transaction_costs(cost);
        let weights = data.allocate(&method)?;
        costed.push(row(&data, &format!("  costs {cost}"), &weights)?);
    }

    // Each cap is met, and met exactly: with more than a turnover of 1 to go, all of a cap is
    // used.
    assert!(held.turnover.abs() < 1e-9 && free.turnover > 1.0);
    for (cap, row) in CAPS.iter().zip(&capped) {
        assert!((row.turnover - cap).abs() < 1e-9);
    }
    // The less trading allowed, the less volatility comes off: no limit, then the wider cap,
    // then the tighter, then no trade at all.
    assert!(free.volatility < capped[0].volatility - 1e-4);
    assert!(capped[0].volatility < capped[1].volatility - 1e-4);
    assert!(capped[1].volatility < held.volatility - 1e-4);
    // A higher penalty trades less, and so does a higher cost.
    assert!(penalized[1].turnover < penalized[0].turnover - 0.1);
    assert!(penalized[0].turnover < free.turnover - 0.1);
    assert!(costed[1].turnover < costed[0].turnover - 0.1);
    assert!(costed[0].turnover < costless.turnover - 0.1);
    Ok(())
}

/// What a row printed after its weights.
struct Row {
    /// The total weight bought and sold from the current weights.
    turnover: f64,
    /// The weights' volatility per period.
    volatility: f64,
}

/// Prints `weights` in a row after `name`, then their turnover and volatility, and returns
/// those two.
fn row(data: &Returns, name: &str, weights: &Weights) -> Result<Row, CutupError> {
    let turnover: f64 = weights
        .iter()
        .zip(CURRENT)
        .map(|(w, c)| (w - c).abs())
        .sum();
    let volatility = data.stats(weights)?.volatility();
    print!("{name:<34}");
    for w in weights {
        print!("{w:>12.3}");
    }
    println!("{turnover:>10.3}{volatility:>12.5}");
    Ok(Row {
        turnover,
        volatility,
    })
}
