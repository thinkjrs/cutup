//! Puts the same twelve weeks of returns through three covariance estimates and three
//! estimates of the means, and shows how far the weights move with each.
//!
//! ```bash
//! cargo run --example estimators
//! ```
//!
//! Each column is an ad channel's weekly return on spend, made up for the example: search
//! and shopping move together, as video and social do, and the other two go their own way.
//! Twelve weeks of six channels is a short history: the sample covariance has 21 numbers to
//! estimate from 72, and each mean rests on twelve. That's when the choice of estimate
//! matters, and when shrinking one toward something simpler pays. `display` is calm for eight
//! weeks and swings in the last four, for the estimate that weighs recent weeks more.

use cutup::{
    CovarianceConfig, CutupError, MeanVariance, MinVariance, Returns, ShrinkageTarget, Weights,
};

const CHANNELS: [&str; 6] = ["search", "shopping", "video", "social", "display", "email"];
const EQUAL: f64 = 1.0 / CHANNELS.len() as f64;
const WEEKS: f64 = RETURNS.len() as f64;

/// Mean-variance's risk aversion: high enough here that it holds several channels.
const GAMMA: f64 = 60.0;

#[rustfmt::skip]
const RETURNS: [[f64; 6]; 12] = [
    [ 0.0081,  0.0226,  0.0097,  0.0051,  0.0084,  0.0180],
    [-0.0091, -0.0152,  0.0066, -0.0002,  0.0096,  0.0236],
    [-0.0044,  0.0016,  0.0006, -0.0140,  0.0053,  0.0108],
    [ 0.0299,  0.0317,  0.0090,  0.0126,  0.0079,  0.0059],
    [ 0.0124,  0.0134,  0.0069,  0.0058,  0.0021, -0.0198],
    [-0.0077,  0.0018, -0.0014, -0.0134,  0.0079, -0.0101],
    [-0.0025, -0.0052, -0.0022, -0.0051,  0.0025,  0.0085],
    [ 0.0013,  0.0099,  0.0126,  0.0093, -0.0022, -0.0111],
    [ 0.0023,  0.0144, -0.0085, -0.0150, -0.0086,  0.0245],
    [-0.0034, -0.0044,  0.0171,  0.0110,  0.0062, -0.0061],
    [-0.0049, -0.0124,  0.0284,  0.0178, -0.0155,  0.0034],
    [ 0.0000,  0.0004,  0.0340,  0.0164, -0.0028,  0.0055],
];

fn main() -> Result<(), CutupError> {
    let data = Returns::new(&RETURNS)?.labeled(CHANNELS)?;

    // The covariance. Each is a setting on any method that uses one; min variance uses
    // nothing else, so its weights show the covariance alone.
    let sample = CovarianceConfig::default();
    // Ledoit-Wolf estimates how far to shrink from the returns. Toward a constant variance,
    // every channel drifts to the average variance and every correlation to 0.
    let constant_variance = sample
        .clone()
        .ledoit_wolf(ShrinkageTarget::ConstantVariance);
    // Toward a constant correlation, each channel keeps its variance: for when the channels'
    // volatilities differ for good reason and it's the correlations that are in doubt.
    let constant_correlation = sample
        .clone()
        .ledoit_wolf(ShrinkageTarget::ConstantCorrelation);
    // A half-life of four weeks: a week counts half as much as one four weeks after it. It
    // follows a change, and leans on fewer weeks, so it's the noisier estimate. Ledoit-Wolf
    // is for the sample covariance only, and a fixed intensity steadies this one.
    let recent = CovarianceConfig::exponentially_weighted(4.0);
    let recent_shrunk = recent.clone().shrinkage(0.3);

    println!("Min variance, by covariance");
    header("from equal");
    let mut from_equal = Vec::new();
    let mut display = Vec::new();
    for (name, config) in [
        ("Sample", &sample),
        ("Ledoit-Wolf, variance", &constant_variance),
        ("Ledoit-Wolf, correlation", &constant_correlation),
        ("Half-life of 4 weeks", &recent),
        ("  shrunk 30%", &recent_shrunk),
    ] {
        let weights = data.allocate(&MinVariance::default().covariance(config.clone()))?;
        // How far the weights are from a sixth each: the largest gap.
        let gap = weights
            .iter()
            .map(|w| (w - EQUAL).abs())
            .fold(0.0, f64::max);
        row(name, weights.iter().copied(), 1.0, gap);
        from_equal.push(gap);
        display.push(weights["display"]);
    }

    // Shrinking toward a constant variance pulls min variance toward equal weights, which is
    // min variance on that target: its Ledoit-Wolf row is nearer a sixth each than the
    // sample's, and so is the shrunk row than the one above. The constant correlation target
    // keeps each variance, so it has no such pull, and here its row is a little nearer too.
    assert!(from_equal[1] < from_equal[0] && from_equal[2] < from_equal[0]);
    assert!(from_equal[4] < from_equal[3]);
    // Weighing recent weeks more sees `display`'s last four, and holds less of it.
    assert!(display[3] < display[0] - 0.01);

    // The intensity isn't returned, and can be read off two variances: under the constant
    // variance target each is the sample's, moved that fraction of the way to their average.
    let variances = |config| -> Result<Vec<f64>, CutupError> {
        (0..CHANNELS.len())
            .map(|channel| {
                let mut alone = vec![0.0; CHANNELS.len()];
                alone[channel] = 1.0;
                let volatility = data.stats_with(&Weights::from(alone), config)?.volatility();
                Ok(volatility * volatility)
            })
            .collect()
    };
    let (of_sample, shrunk) = (variances(&sample)?, variances(&constant_variance)?);
    let intensity = 1.0 - (shrunk[0] - shrunk[1]) / (of_sample[0] - of_sample[1]);
    println!("\nLedoit-Wolf's intensity toward a constant variance: {intensity:.3}");
    assert!(intensity > 0.0 && intensity < 1.0);
    let average = of_sample.iter().sum::<f64>() / CHANNELS.len() as f64;
    for (shrunk, sample) in shrunk.iter().zip(&of_sample) {
        let expected = (1.0 - intensity) * sample + intensity * average;
        assert!((shrunk - expected).abs() < 1e-9 * average);
    }
    // The constant correlation target leaves every variance where it was.
    for (kept, sample) in variances(&constant_correlation)?.iter().zip(&of_sample) {
        assert!((kept - sample).abs() < 1e-9 * average);
    }

    // The means. Mean-variance and max Sharpe use the sample means unless given others, and
    // lean on the highest. Both of these move every mean the same fraction of the way to one
    // value: James-Stein to the average of the means, and Bayes-Stein to the mean of the
    // long-short min variance portfolio.
    let means: Vec<f64> = (0..CHANNELS.len())
        .map(|channel| RETURNS.iter().map(|week| week[channel]).sum::<f64>() / WEEKS)
        .collect();
    let james_stein = data.james_stein_mean()?;
    let bayes_stein = data.bayes_stein_mean()?;

    println!("\nMeans, % a week");
    header("intensity");
    let center = means.iter().sum::<f64>() / CHANNELS.len() as f64;
    let min_variance = data.allocate(&MinVariance::default().allow_short())?;
    let safest = data.stats(&min_variance)?.expected_return();
    // The intensity isn't returned either: it's how far a mean moved, over how far it was
    // from the target. `video` is read here, whose mean is the furthest from both.
    let moved = |shrunk: &[f64], target: f64| (means[2] - shrunk[2]) / (means[2] - target);
    let alpha = moved(&james_stein, center);
    let beta = moved(&bayes_stein, safest);
    row("Sample", means.iter().copied(), 100.0, 0.0);
    row("James-Stein", james_stein.iter().copied(), 100.0, alpha);
    row("Bayes-Stein", bayes_stein.iter().copied(), 100.0, beta);

    // James-Stein's intensity is 0 where one direction has half the variance or more, and
    // then it returns the sample means with no error. Here it's well above 0, the same for
    // every channel, and the average of the means is kept.
    assert!(alpha > 0.1 && alpha < 0.9, "{alpha}");
    for (shrunk, mean) in james_stein.iter().zip(&means) {
        assert!((shrunk - ((1.0 - alpha) * mean + alpha * center)).abs() < 1e-12);
    }
    assert!((james_stein.iter().sum::<f64>() / CHANNELS.len() as f64 - center).abs() < 1e-12);
    // Bayes-Stein's is the same for every channel too, toward the safest portfolio's mean.
    assert!(beta > 0.0 && beta < 1.0, "{beta}");
    for (shrunk, mean) in bayes_stein.iter().zip(&means) {
        assert!((shrunk - ((1.0 - beta) * mean + beta * safest)).abs() < 1e-12);
    }

    println!("\nMean-variance at a risk aversion of {GAMMA}, by means");
    header("largest");
    let mut largest = Vec::new();
    for (name, expected) in [
        ("Sample", &means),
        ("James-Stein", &james_stein),
        ("Bayes-Stein", &bayes_stein),
    ] {
        let method = MeanVariance::risk_aversion(GAMMA).expected_returns(expected);
        let weights = data.allocate(&method)?;
        let top = weights.iter().copied().fold(0.0, f64::max);
        row(name, weights.iter().copied(), 1.0, top);
        largest.push(top);
    }
    // With the means closer together there's less to bet on, so the largest weight is
    // smaller on either set of shrunk means than on the sample's.
    assert!(largest[1] < largest[0] - 0.01 && largest[2] < largest[0] - 0.01);
    Ok(())
}

/// Prints the channels as column heads, then `last`.
fn header(last: &str) {
    let channels = CHANNELS.map(|channel| format!("{channel:>9}")).concat();
    println!("{:<26}{channels}{last:>12}", "");
}

/// Prints a row named `name`: `values` times `scale`, then `last`.
fn row(name: &str, values: impl Iterator<Item = f64>, scale: f64, last: f64) {
    print!("{name:<26}");
    for value in values {
        print!("{:>9.3}", scale * value);
    }
    println!("{last:>12.3}");
}
