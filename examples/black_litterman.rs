//! Blends the returns a market portfolio implies with two views, and compares mean-variance on
//! the sample mean, on the market's returns and on the blend.
//!
//! ```bash
//! cargo run --example black_litterman
//! ```
//!
//! The sample mean of a short history is a noisy estimate, and mean-variance on it bets hard on
//! the noise. Black-Litterman starts instead from the returns that make the market portfolio
//! optimal, `π = δΣw_mkt`, and moves them toward your views as far as your confidence in each.
//!
//! The data is 60 periods of four regions' returns, about monthly in scale, generated from
//! sines so that every run sees the same history. A common factor moves all four, as one does
//! any set of series that share a market, and each has its own cycle and its own mean on top.
//! The means are far enough apart for mean-variance on them to end in one asset, which is the
//! failure the model is for. The market's weights are made up, and are the model's other
//! input: any weights you'd hold with no view of your own would do, such as last quarter's
//! split of a budget.

use cutup::{BlackLitterman, CutupError, MeanVariance, Returns, View};

const ASSETS: [&str; 4] = ["us", "europe", "japan", "emerging"];

/// Each asset's share of the market's value.
const MARKET: [f64; 4] = [0.6, 0.2, 0.1, 0.1];

/// The market's risk aversion δ, used both to imply its returns and to allocate. 2.5 is a
/// common choice. It scales the implied returns, and allocating at the same δ is what gives
/// the market's weights back.
const DELTA: f64 = 2.5;

/// The first view: Japan returns 0.15% a month.
const JAPAN_VIEW: f64 = 0.0015;

/// The second view: emerging markets beat Europe by 0.05% a month.
const SPREAD_VIEW: f64 = 0.0005;

/// 60 periods of returns, about monthly in scale, driven by a common factor with each region's
/// own cycle on top.
fn returns() -> Vec<[f64; 4]> {
    (0..60)
        .map(|t| {
            let t = t as f64;
            let world = 0.03 * (0.5 * t).sin();
            [
                0.008 + world + 0.015 * (1.1 * t).cos(),
                0.004 + 0.9 * world + 0.020 * (1.7 * t).sin(),
                0.002 + 0.7 * world + 0.025 * (0.8 * t).cos(),
                0.006 + 1.2 * world + 0.035 * (2.3 * t).sin(),
            ]
        })
        .collect()
}

fn main() -> Result<(), CutupError> {
    let rows = returns();
    let data = Returns::new(&rows)?.labeled(ASSETS)?;

    // With no views the model is the market alone.
    let market = BlackLitterman::new(MARKET, DELTA);
    let model = market
        .clone()
        // A view on one asset's return, and how sure you are of it: a confidence of 0 drops
        // the view, 1 makes it certain, and 0.5 is the default uncertainty.
        .view(View::absolute("japan", JAPAN_VIEW).confidence(0.5))
        // A view on one asset against another, with the default uncertainty, in proportion to
        // that bet's own variance. `View::variance` sets it outright instead.
        .view(View::relative("emerging", "europe", SPREAD_VIEW));

    let sample = data.allocate(&MeanVariance::risk_aversion(DELTA))?;
    let prior = market.prior_returns(&data)?;
    let posterior = model.expected_returns(&data)?;

    println!("Expected returns, % a month");
    header("");
    values("Sample mean", &sample_mean(&rows), 100.0);
    values("Market-implied", &prior, 100.0);
    values("With the views", &posterior, 100.0);

    println!("\nMean-variance weights at δ = {DELTA}");
    header("");
    // On the sample mean, mean-variance bets everything on the asset with the best history.
    values("Sample mean", sample.as_slice(), 1.0);
    // With no views, the market's own returns give back its weights.
    let implied = MeanVariance::risk_aversion(DELTA).expected_returns(prior.clone());
    let implied = data.allocate(&implied)?;
    values("Market-implied", implied.as_slice(), 1.0);
    // The views tilt from there, toward Japan and emerging markets, and away from Europe.
    let blended = MeanVariance::risk_aversion(DELTA).expected_returns(posterior.clone());
    let tilted = data.allocate(&blended)?;
    values("With the views", tilted.as_slice(), 1.0);
    // The posterior covariance, `Σ + τΣ` less what the views resolve, in place of the sample's.
    // At the default τ of 0.05, it moves the weights by 0.02 at most here.
    let posterior_risk = blended.covariance(model.posterior_covariance(&data)?);
    let with_posterior_risk = data.allocate(&posterior_risk)?;
    values(
        "  posterior covariance",
        with_posterior_risk.as_slice(),
        1.0,
    );

    // On the sample mean, one asset takes everything.
    assert!(sample["us"] > 1.0 - 1e-9);
    // Implying the market's returns and allocating on them is a round trip: the weights are
    // the market's.
    for (weight, market) in implied.iter().zip(MARKET) {
        assert!((weight - market).abs() < 1e-9);
    }
    // Each view moves its return part of the way from the market's to the view, not past it:
    // Japan's return, and emerging markets' lead over Europe.
    let (japan, emerging, europe) = (2, 3, 1);
    assert!(prior[japan] + 1e-4 < posterior[japan] && posterior[japan] < JAPAN_VIEW - 1e-4);
    let prior_spread = prior[emerging] - prior[europe];
    let posterior_spread = posterior[emerging] - posterior[europe];
    assert!(prior_spread + 1e-5 < posterior_spread && posterior_spread < SPREAD_VIEW - 1e-5);
    // The weights follow: more in Japan and in emerging markets, and less in Europe.
    assert!(tilted["japan"] > implied["japan"] + 0.05);
    assert!(tilted["emerging"] > implied["emerging"] + 0.01);
    assert!(tilted["europe"] < implied["europe"] - 0.05);
    // The posterior covariance moves no weight by more than 0.02.
    for (a, b) in tilted.iter().zip(&with_posterior_risk) {
        assert!((a - b).abs() < 0.02);
    }
    Ok(())
}

/// Each asset's mean return, which mean-variance uses by default.
fn sample_mean(rows: &[[f64; 4]]) -> Vec<f64> {
    (0..ASSETS.len())
        .map(|i| rows.iter().map(|row| row[i]).sum::<f64>() / rows.len() as f64)
        .collect()
}

/// Prints the asset names after `name`'s width.
fn header(name: &str) {
    print!("{name:<26}");
    for asset in ASSETS {
        print!("{asset:>10}");
    }
    println!();
}

/// Prints `values`, each times `scale`, in a row after `name`.
fn values(name: &str, values: &[f64], scale: f64) {
    print!("{name:<26}");
    for v in values {
        print!("{:>10.3}", v * scale);
    }
    println!();
}
