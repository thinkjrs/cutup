//! Traces the efficient frontier of five ad channels, and finds min variance and max Sharpe
//! on it.
//!
//! ```bash
//! cargo run --example frontier
//! ```
//!
//! Each column is a channel's daily return on spend, the data of the `groups` and `report`
//! examples: two steady channels that earn little, and three that earn more and swing more.
//! With returns and risks that far apart there's a real choice between them, and the frontier
//! is that choice laid out: for each return on offer, the split of the budget that earns it
//! with the least volatility.

use cutup::{CutupError, MaxSharpe, MeanVariance, MinVariance, Returns, Weights};

const CHANNELS: [&str; 5] = ["search", "shopping", "video", "social", "display"];

/// How many portfolios to trace. Their returns are evenly spaced, so more points fill in the
/// curve between the same two ends.
const POINTS: usize = 9;

fn main() -> Result<(), CutupError> {
    #[rustfmt::skip]
    let returns = [
        [ 0.0076,  0.0108,  0.0351,  0.0251,  0.0066],
        [ 0.0012,  0.0053, -0.0408, -0.0059, -0.0027],
        [ 0.0044, -0.0036,  0.0632, -0.0111,  0.0337],
        [ 0.0017,  0.0035,  0.0634, -0.0286,  0.0175],
        [ 0.0082, -0.0025,  0.0321, -0.0061,  0.0178],
        [ 0.0012,  0.0097,  0.0092,  0.0043,  0.0068],
        [-0.0040,  0.0060,  0.0101,  0.0216,  0.0115],
        [ 0.0074, -0.0024,  0.0255,  0.0072,  0.0078],
        [ 0.0012, -0.0063, -0.0380, -0.0450,  0.0189],
        [ 0.0020, -0.0005,  0.0216, -0.0054, -0.0049],
        [ 0.0005,  0.0020, -0.0100, -0.0144,  0.0093],
        [ 0.0120,  0.0017,  0.0519,  0.0345,  0.0011],
        [-0.0071, -0.0036,  0.0011,  0.0203, -0.0014],
        [-0.0021,  0.0090,  0.0009, -0.0035,  0.0055],
        [-0.0066,  0.0060, -0.0554, -0.0101, -0.0278],
        [-0.0038,  0.0042,  0.0451,  0.0181,  0.0074],
        [-0.0086,  0.0087, -0.0220,  0.0071,  0.0038],
        [ 0.0029, -0.0077, -0.0131,  0.0079, -0.0206],
        [ 0.0023,  0.0002, -0.0484,  0.0079,  0.0018],
        [ 0.0062, -0.0013,  0.0268,  0.0028,  0.0143],
        [-0.0070,  0.0019, -0.0205,  0.0153, -0.0044],
        [ 0.0010,  0.0012,  0.0221, -0.0080,  0.0104],
        [ 0.0006, -0.0012, -0.0297,  0.0185,  0.0021],
        [ 0.0024,  0.0074, -0.0083,  0.0110, -0.0041],
    ];
    let data = Returns::new(&returns)?.labeled(CHANNELS)?;

    // The frontier takes a mean-variance method for its settings and ignores its objective,
    // so the risk aversion here is never used. What it reads are the choices that shape the
    // curve: the expected returns, here the sample means for want of a forecast, any
    // adjustment to the covariance, and the bounds, here long-only with no cap.
    let settings = MeanVariance::risk_aversion(1.0);
    let frontier = data.frontier(&settings, POINTS)?;

    println!(
        "{:<12}{:>9}{:>14}{:>8}  {}",
        "",
        "return %",
        "volatility %",
        "ratio",
        CHANNELS.map(|channel| format!("{channel:>9}")).concat()
    );
    for (i, point) in frontier.iter().enumerate() {
        let name = format!("Point {i}");
        row(
            &name,
            point.expected_return(),
            point.volatility(),
            point.weights(),
        );
    }

    // Max Sharpe is the frontier's portfolio with the most return for each unit of
    // volatility, here over a rate of 0, the default. It's rarely one of the points traced,
    // so it's found on its own and then placed between two of them.
    let best = data.allocate(&MaxSharpe::default())?;
    let stats = data.stats(&best)?;
    let ratio = stats.expected_return() / stats.volatility();
    row(
        "Max Sharpe",
        stats.expected_return(),
        stats.volatility(),
        &best,
    );

    // What the table says, checked. The left end is min variance, weight for weight, and the
    // right end is the whole budget on the channel with the highest mean, video.
    let (first, last) = (&frontier[0], &frontier[POINTS - 1]);
    let min_variance = data.allocate(&MinVariance::default())?;
    for (on_frontier, alone) in first.weights().iter().zip(&min_variance) {
        assert!((on_frontier - alone).abs() < 1e-12);
    }
    assert!((last.weights()["video"] - 1.0).abs() < 1e-9);

    // The returns are evenly spaced, and each step up costs more volatility than the one
    // before it: the curve bends away from the return.
    let step = (last.expected_return() - first.expected_return()) / (POINTS - 1) as f64;
    let mut cost = 0.0;
    for pair in frontier.windows(2) {
        assert!((pair[1].expected_return() - pair[0].expected_return() - step).abs() < 1e-12);
        let added = pair[1].volatility() - pair[0].volatility();
        assert!(added > cost, "{added} after {cost}");
        cost = added;
    }

    // No point has a better ratio than max Sharpe, and max Sharpe is on the curve: the least
    // volatility at its return is its own.
    for point in &frontier {
        assert!(point.expected_return() / point.volatility() <= ratio + 1e-9);
    }
    let at_its_return = MeanVariance::target_return(stats.expected_return());
    let on_the_curve = data.stats(&data.allocate(&at_its_return)?)?;
    assert!((on_the_curve.volatility() - stats.volatility()).abs() < 1e-9);
    let after = frontier
        .iter()
        .position(|point| point.expected_return() > stats.expected_return())
        .expect("max Sharpe earns less than the last point");
    println!(
        "\nMax Sharpe sits between points {} and {after}.",
        after - 1
    );
    Ok(())
}

/// Prints a portfolio as a row named `name`: its return and volatility in percent, the first
/// over the second, and its weights.
fn row(name: &str, expected_return: f64, volatility: f64, weights: &Weights) {
    print!(
        "{name:<12}{:>9.3}{:>14.3}{:>8.3}  ",
        100.0 * expected_return,
        100.0 * volatility,
        expected_return / volatility
    );
    for weight in weights {
        print!("{weight:>9.3}");
    }
    println!();
}
