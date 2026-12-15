//! Asks mean-variance for the most return at a set volatility, across the range where the
//! target binds and on both sides of it.
//!
//! ```bash
//! cargo run --example target_volatility
//! ```
//!
//! Each column is a channel's daily return on spend, the data of the `frontier` example. A
//! target volatility is a risk budget: "the day-to-day swing in what the spend returns may be
//! this large, so earn the most within it". These channels' volatilities run from 0.5% to
//! 3.5% a day, so there's a wide range of budgets to ask for, and two ends to fall off.

use cutup::{Constraint, CutupError, MeanVariance, MinVariance, Report, Returns, WeightBounds};

const CHANNELS: [&str; 5] = ["search", "shopping", "video", "social", "display"];

/// How far the check below moves the target: 0.01% a day.
const STEP: f64 = 0.0001;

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

    // The least volatility any split of the budget has is min variance's. That's the floor
    // for a target: ask for it before picking one.
    let floor = data
        .stats(&data.allocate(&MinVariance::default())?)?
        .volatility();
    println!("Min variance's volatility: {:.3}% a day\n", 100.0 * floor);

    println!(
        "{:<26}{:>9}{:>13}  {}{:>10}",
        "Target, % a day",
        "return %",
        "volatility %",
        CHANNELS.map(|channel| format!("{channel:>9}")).concat(),
        "price"
    );

    // Long-only, with the sample means: the defaults. Between the floor and the volatility
    // of the channel with the highest mean, video at 3.461%, the target binds, and a larger
    // one buys more return.
    let mut earned = 0.0;
    for target in [0.0045, 0.006, 0.01, 0.03] {
        let report = run(&data, "", &MeanVariance::target_volatility(target), target)?;
        let stats = data.stats(report.weights())?;
        assert!((stats.volatility() - target).abs() < 1e-9);
        assert!(report.shadow_price(&Constraint::TargetVolatility).is_some());
        assert!(stats.expected_return() > earned);
        earned = stats.expected_return();
    }

    // Above that the target can't be reached without shorting: no long-only split swings more
    // than everything on video. The answer is that portfolio at its own volatility, not an
    // error, and its report doesn't list the target among what binds.
    let loose = run(&data, "", &MeanVariance::target_volatility(0.04), 0.04)?;
    let stats = data.stats(loose.weights())?;
    assert!((loose.weights()["video"] - 1.0).abs() < 1e-9);
    assert!(stats.volatility() < 0.04 - 1e-3);
    assert_eq!(loose.shadow_price(&Constraint::TargetVolatility), None);

    // Bounds move both ends. With no channel above 35%, the most a portfolio can earn is
    // lower, and so is the volatility past which a target stops binding: 2% is past it here.
    let capped = MeanVariance::target_volatility(0.02).bounds(WeightBounds::uniform(0.0, 0.35));
    let capped = run(&data, ", each ≤ 35%", &capped, 0.02)?;
    assert!(data.stats(capped.weights())?.volatility() < 0.02 - 1e-3);
    assert_eq!(capped.shadow_price(&Constraint::TargetVolatility), None);

    // Long-short there's no upper end: more volatility always buys more return, so the same
    // 4% binds.
    let short = MeanVariance::target_volatility(0.04).allow_short();
    let short = run(&data, ", long-short", &short, 0.04)?;
    assert!((data.stats(short.weights())?.volatility() - 0.04).abs() < 1e-9);

    // Below the floor nothing is that safe, and that's an error, which carries the floor.
    let error = data
        .allocate(&MeanVariance::target_volatility(0.003))
        .expect_err("0.3% is below the floor");
    println!("\n{error}");
    match error {
        CutupError::TargetVolatilityOutOfRange { minimum, .. } => {
            assert!((minimum - floor).abs() < 1e-12);
        }
        other => panic!("{other:?}"),
    }

    // The price column is the target's shadow price: the return a unit more of volatility
    // adds. Times a step of 0.01%, against solving again with the target that much higher:
    let before = data
        .run(&MeanVariance::target_volatility(0.0045))
        .report()?;
    let after = data.allocate(&MeanVariance::target_volatility(0.0045 + STEP))?;
    let price = before
        .shadow_price(&Constraint::TargetVolatility)
        .expect("the target binds at 0.45%");
    let gained =
        data.stats(&after)?.expected_return() - data.stats(before.weights())?.expected_return();
    println!("\nRaising the target from 0.45% to 0.46%:");
    println!("  its price says  {:.4e}", price * STEP);
    println!("  solving again   {:.4e}", gained);
    // The price is the slope at 0.45%, and the frontier flattens as the risk rises, so the
    // price is the most a step can gain.
    assert!(gained < price * STEP && gained > 0.95 * price * STEP);
    Ok(())
}

/// Runs `method`, prints its row after `target` and `note`, and returns its report.
fn run(
    data: &Returns,
    note: &str,
    method: &MeanVariance,
    target: f64,
) -> Result<Report, CutupError> {
    let report = data.run(method).report()?;
    let stats = data.stats(report.weights())?;
    print!(
        "{:<26}{:>9.3}{:>13.3}  ",
        format!("{:.2}{note}", 100.0 * target),
        100.0 * stats.expected_return(),
        100.0 * stats.volatility()
    );
    for weight in report.weights() {
        print!("{weight:>9.3}");
    }
    // A target that doesn't bind has no price: the report lists only what binds.
    match report.shadow_price(&Constraint::TargetVolatility) {
        Some(price) => println!("{price:>10.4}"),
        None => println!("{:>10}", "-"),
    }
    Ok(report)
}
