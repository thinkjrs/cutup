//! Splits a budget across five ad channels with caps and floors on groups of them, and puts
//! each portfolio next to the one with the same method and no groups.
//!
//! ```bash
//! cargo run --example groups
//! ```
//!
//! The data is 24 days of five channels, typed in as a table the way a daily export would be
//! read. Each column is a channel's daily return on spend: what a unit spent that day brought
//! back, less the unit. Search and shopping are the steadiest columns and video the widest, so
//! min variance fills search and shopping to their caps, which is what the groups are there to
//! stop. Search and shopping run on one platform, and video and social on another, so the
//! groups limit what goes to each platform, on top of a cap on each channel and a floor on
//! one. Each row prints the weights, the two groups' totals and the risk the method minimized,
//! so the last column says what the groups cost.

use cutup::{
    Allocation, CutupError, MeanVariance, MinCvar, MinVariance, Report, Returns, WeightBounds,
};

const CHANNELS: [&str; 5] = ["search", "shopping", "video", "social", "display"];

/// An average daily return on spend of 0.3%, by the sample mean, for mean-variance.
const TARGET: f64 = 0.003;

/// The most of the budget any one channel may take.
const CHANNEL_CAP: f64 = 0.35;

/// The least video may take, a minimum spend agreed with it.
const VIDEO_FLOOR: f64 = 0.05;

/// The most search and shopping's platform may take.
const SEARCH_PLATFORM_CAP: f64 = 0.4;

/// The least video and social's platform may take.
const VIDEO_PLATFORM_FLOOR: f64 = 0.3;

/// How near a limit a total has to be to count as at it, and how far past one rounding may go.
const TOLERANCE: f64 = 1e-9;

/// A method, built with the bounds it's given.
type Method = fn(WeightBounds) -> Box<dyn Allocation>;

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

    // Bounds on single channels first: one pair for all of them, then one channel's own,
    // which replaces the uniform pair for that channel.
    let plain = WeightBounds::uniform(0.0, CHANNEL_CAP).asset("video", VIDEO_FLOOR, CHANNEL_CAP);
    // A group is a floor and a cap on its members' total. A side with nothing to say takes 0
    // or 1, which no total can pass.
    let grouped = plain
        .clone()
        .group(["search", "shopping"], 0.0, SEARCH_PLATFORM_CAP)
        .group(["video", "social"], VIDEO_PLATFORM_FLOOR, 1.0);

    // Three methods that take bounds, each with its own measure of risk: variance, variance at
    // a target return, and the average loss of the worst 25% of days. 24 days are too few for
    // CVaR's default tail of 5%, which would be about one day.
    let methods: [(&str, Method); 3] = [
        ("Min variance", |bounds| {
            Box::new(MinVariance::default().bounds(bounds))
        }),
        ("Mean-variance, 0.3% a day", |bounds| {
            Box::new(MeanVariance::target_return(TARGET).bounds(bounds))
        }),
        ("Min CVaR, worst 25% of days", |bounds| {
            Box::new(MinCvar::default().confidence(0.75).bounds(bounds))
        }),
    ];

    print!("{:<32}", "Method");
    for channel in CHANNELS {
        print!("{channel:>9}");
    }
    println!("{:>14}{:>14}{:>12}", "search+shop", "video+social", "risk");
    for (name, method) in methods {
        // A report has the weights and the value of what the method minimized.
        let free = data.run(&*method(plain.clone())).report()?;
        let held = data.run(&*method(grouped.clone())).report()?;
        let free_risk = row(name, &free);
        let held_risk = row("  with groups", &held);

        for report in [&free, &held] {
            let weights = report.weights();
            // The whole budget, within each channel's own bounds.
            assert!((weights.iter().sum::<f64>() - 1.0).abs() < TOLERANCE);
            assert!(weights.iter().all(|w| *w <= CHANNEL_CAP + TOLERANCE));
            assert!(weights["video"] >= VIDEO_FLOOR - TOLERANCE);
        }
        // Without the groups each method breaks both limits, and with them both bind: the
        // totals are at the limits, not only within them.
        let (search_platform, video_platform) = totals(&free);
        assert!(search_platform > SEARCH_PLATFORM_CAP + 0.05);
        assert!(video_platform < VIDEO_PLATFORM_FLOOR - 0.05);
        let (search_platform, video_platform) = totals(&held);
        assert!((search_platform - SEARCH_PLATFORM_CAP).abs() < TOLERANCE);
        assert!((video_platform - VIDEO_PLATFORM_FLOOR).abs() < TOLERANCE);
        // A limit that binds costs something: the risk is higher with the groups.
        assert!(held_risk > free_risk);
    }

    // Groups no portfolio can meet are an error rather than a portfolio that misses them: one
    // group past what its members' caps allow, and then two that can each be met, but not
    // together.
    let beyond_its_caps = plain.clone().group(["search", "shopping"], 0.75, 1.0);
    let not_together =
        plain
            .clone()
            .group(["search", "shopping"], 0.6, 1.0)
            .group(["video", "social"], 0.5, 1.0);
    let mut errors = Vec::new();
    for bounds in [beyond_its_caps, not_together] {
        if let Err(error) = data.allocate(&MinVariance::default().bounds(bounds)) {
            println!("\n{error}");
            errors.push(error);
        }
    }
    // The first error names its group, by its members. The second has no one group to name.
    assert!(matches!(
        &errors[..],
        [
            CutupError::InfeasibleGroups { group: Some(group) },
            CutupError::InfeasibleGroups { group: None },
        ] if group == "search + shopping"
    ));
    Ok(())
}

/// What `report`'s weights put on search and shopping's platform, and on video and social's.
fn totals(report: &Report) -> (f64, f64) {
    let weights = report.weights();
    (
        weights["search"] + weights["shopping"],
        weights["video"] + weights["social"],
    )
}

/// Prints `report`'s weights in a row after `name`, then the two groups' totals and the risk
/// the method minimized, which it returns.
fn row(name: &str, report: &Report) -> f64 {
    let (search_platform, video_platform) = totals(report);
    let risk = report.objective().map_or(f64::NAN, |risk| risk.value());
    print!("{name:<32}");
    for w in report.weights() {
        print!("{w:>9.3}");
    }
    println!("{search_platform:>14.3}{video_platform:>14.3}{risk:>12.4e}");
    risk
}
