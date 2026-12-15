//! Recomputes min variance weights over rolling windows of 20 periods, 5 apart, and prints how
//! they move as one asset turns volatile halfway through.
//!
//! ```bash
//! cargo run --example rolling
//! ```
//!
//! The data is 60 periods of three assets, generated from sines so that every run sees the
//! same history. The second asset, `turns`, has five times its volatility from period 30 on,
//! and the other two don't change, so any move in the weights has one cause and a known date.
//! Each row is a window: the periods it covers, the weights on them, the volatility of `turns`
//! within the window, and the turnover from the window before, `Σ|wᵢ − w₀ᵢ|`.

use cutup::{CutupError, MinVariance, Returns, WeightBounds};

const ASSETS: [&str; 3] = ["steady", "turns", "other"];

/// The column of the asset that turns volatile.
const TURNS: usize = 1;

/// The period from which it has five times its volatility.
const SHOCK: usize = 30;

/// The periods in a window. A shorter window follows a change sooner and estimates the
/// covariance from less, so its weights move more from one window to the next.
const WINDOW: usize = 20;

/// The periods from one window's start to the next: how often the weights are recomputed.
const STEP: usize = 5;

/// The most any one asset may take.
const CAP: f64 = 0.8;

/// 60 periods of returns: three assets with their own cycles, the second with five times its
/// volatility from period 30 on.
fn returns() -> Vec<[f64; 3]> {
    (0..60)
        .map(|t| {
            let shock = if t >= SHOCK { 5.0 } else { 1.0 };
            let t = t as f64;
            [
                0.004 * (0.9 * t).sin() + 0.002 * (2.3 * t).cos(),
                shock * (0.003 * (1.7 * t + 1.0).sin() + 0.001 * (0.4 * t).cos()),
                0.006 * (0.6 * t + 2.0).sin() - 0.002 * (1.1 * t).cos(),
            ]
        })
        .collect()
}

fn main() -> Result<(), CutupError> {
    let rows = returns();
    let data = Returns::new(&rows)?.labeled(ASSETS)?;
    // The method is the same for every window, with a cap so that no window ends in one asset.
    let method = MinVariance::default().bounds(WeightBounds::uniform(0.0, CAP));

    print!("{:<10}", "Periods");
    for asset in ASSETS {
        print!("{asset:>9}");
    }
    println!("{:>14}{:>10}", "turns' vol", "turnover");
    // What each window gave `turns`, by whether the window is all before the change, across
    // it, or all after.
    let (mut before, mut across, mut after) = (Vec::new(), Vec::new(), Vec::new());
    let mut previous: Option<Vec<f64>> = None;
    for window in data.rolling(WINDOW).step(STEP).allocate(&method)? {
        let periods = window.periods();
        print!("{:<10}", format!("{}..{}", periods.start, periods.end));
        // A window's weights are a `Result` of their own, so one window that fails doesn't
        // stop the ones after it.
        let weights = match window.weights() {
            Ok(weights) => weights,
            Err(error) => {
                println!("  {error}");
                continue;
            }
        };
        for w in weights {
            print!("{w:>9.3}");
        }
        print!("{:>14.5}", volatility(&rows[periods.clone()], TURNS));
        // What it takes to trade from the last window's weights to this one's.
        match &previous {
            Some(previous) => {
                let turnover: f64 = weights
                    .iter()
                    .zip(previous)
                    .map(|(w, p)| (w - p).abs())
                    .sum();
                println!("{turnover:>10.3}");
            }
            None => println!(),
        }
        previous = Some(weights.as_slice().to_vec());

        // Every window's weights are a whole budget within the cap.
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!(weights.iter().all(|w| (0.0..=CAP + 1e-9).contains(w)));
        if periods.end <= SHOCK {
            before.push(weights[TURNS]);
        } else if periods.start >= SHOCK {
            after.push(weights[TURNS]);
        } else {
            across.push(weights[TURNS]);
        }
    }

    // The whole history at once, for comparison: one set of weights for all 60 periods.
    print!("{:<10}", "all");
    let whole = data.allocate(&method)?;
    for w in &whole {
        print!("{w:>9.3}");
    }
    println!("{:>14.5}", volatility(&rows, TURNS));

    // Three windows are all before the change, three across it and three all after, and none
    // failed.
    assert!(before.len() == 3 && across.len() == 3 && after.len() == 3);
    // The weights follow the change: every window before it gives `turns` over 0.4, and every
    // window with a volatile period in it under 0.2.
    assert!(before.iter().all(|w| *w > 0.4));
    assert!(across.iter().chain(&after).all(|w| *w < 0.2));
    // The whole history gives it under 0.2 too, with nothing to say it once had 0.4.
    assert!(whole[TURNS] < 0.2);
    Ok(())
}

/// The sample standard deviation of column `asset` over `rows`.
fn volatility(rows: &[[f64; 3]], asset: usize) -> f64 {
    let n = rows.len() as f64;
    let mean = rows.iter().map(|row| row[asset]).sum::<f64>() / n;
    let squares: f64 = rows.iter().map(|row| (row[asset] - mean).powi(2)).sum();
    (squares / (n - 1.0)).sqrt()
}
