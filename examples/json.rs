//! Reads three methods and their settings from JSON, as a service would from its requests,
//! and writes weights, a report and an error back, with the `serde` feature.
//!
//! ```bash
//! cargo run --example json --features serde
//! ```
//!
//! Each column is a channel's daily return on spend, the data of the `groups` example, and
//! the limits are that example's too, written as JSON here. Reach for this when the settings
//! are chosen outside the Rust code: by a frontend, a job's config or another service. When
//! they're fixed in code, the builders are shorter and the compiler checks them.

use cutup::{
    Allocation, MeanVariance, MinVariance, Returns, RiskParity, ShrinkageTarget, WeightBounds,
    Weights,
};
use std::error::Error;

const CHANNELS: [&str; 5] = ["search", "shopping", "video", "social", "display"];

/// Mean-variance with a target return of 0.3% a day and the `groups` example's limits, on a
/// covariance shrunk by Ledoit-Wolf. Each key is a builder and its value the argument, apart
/// from the covariance setters, which are keys of `covariance`. A key left out is the default.
const MEAN_VARIANCE: &str = r#"{
    "target_return": 0.003,
    "bounds": {
        "upper": 0.35,
        "assets": [{"asset": "video", "lower": 0.05, "upper": 0.35}],
        "groups": [
            {"name": "search platform", "members": ["search", "shopping"], "lower": 0.0, "upper": 0.4},
            {"name": "video platform", "members": ["video", "social"], "lower": 0.3, "upper": null}
        ]
    },
    "covariance": {"ledoit_wolf": "constant_correlation"}
}"#;

/// Risk parity with twice the risk on display as on each other channel: values per asset, by
/// label here, or in column order as an array.
const RISK_PARITY: &str =
    r#"{"risk_budgets": {"search": 1, "shopping": 1, "video": 1, "social": 1, "display": 2}}"#;

fn main() -> Result<(), Box<dyn Error>> {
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
    // The returns aren't read from JSON by cutup: they're rows of numbers, which a service
    // reads as such. The labels are what the JSON's settings name channels by.
    let data = Returns::new(&returns)?.labeled(CHANNELS)?;

    // Three requests, each a method's name and its settings. `{}` is every default.
    println!("Weights, as written");
    for (name, settings) in [
        ("min_variance", "{}"),
        ("risk_parity", RISK_PARITY),
        ("mean_variance", MEAN_VARIANCE),
    ] {
        let weights = data.allocate(&*method(name, settings)?)?;
        // Weights write as an object from each label to its weight, in column order.
        println!("  {name:<14}{}", serde_json::to_string(&weights)?);
    }

    // What was read is the method the builders make, so JSON is another way to write the
    // same settings and not a second set of them.
    let read: MeanVariance = serde_json::from_str(MEAN_VARIANCE)?;
    let limits = WeightBounds::uniform(0.0, 0.35)
        .asset("video", 0.05, 0.35)
        .named_group("search platform", ["search", "shopping"], 0.0, 0.4)
        .named_group("video platform", ["video", "social"], 0.3, f64::INFINITY);
    let built = MeanVariance::target_return(0.003)
        .bounds(limits)
        .ledoit_wolf(ShrinkageTarget::ConstantCorrelation);
    assert_eq!(read, built);

    // Written back, a setting at its default is left out and no cap is `null`. Reading that
    // gives the same method again.
    let written = serde_json::to_string_pretty(&read)?;
    println!("\nThe mean-variance settings, written back\n{written}");
    assert_eq!(serde_json::from_str::<MeanVariance>(&written)?, read);

    // A report writes as one object of its parts, `serde_json::to_string(&report)`, and each
    // part writes alone too. These are the ones to act on: how the weights were found, what
    // was minimized, and each constraint that binds with its shadow price.
    let report = data.run(&read).report()?;
    println!("\nIts report");
    println!("  status     {}", serde_json::to_string(&report.status())?);
    println!(
        "  objective  {}",
        serde_json::to_string(&report.objective())?
    );
    for binding in report.binding() {
        println!("  binding    {}", serde_json::to_string(binding)?);
    }
    let whole = serde_json::to_value(&report)?;
    assert_eq!(whole["status"], "optimal");
    assert_eq!(whole["binding"][1]["constraint"]["kind"], "target_return");

    // The round trip is exact: every weight reads back as the number that was written.
    // That takes serde_json's `float_roundtrip` feature, and a reader that keeps the order
    // of the keys, as `from_str` does and `serde_json::Value` doesn't.
    let text = serde_json::to_string(report.weights())?;
    let back: Weights = serde_json::from_str(&text)?;
    assert_eq!(&back, report.weights());
    assert_eq!(back.labels(), CHANNELS);
    assert_eq!(data.stats(&back)?, data.stats(report.weights())?);
    assert!((back["search"] + back["shopping"] - 0.4).abs() < 1e-9);

    // Reading checks the shape: a misspelled key is the format's error, with its place.
    let misspelled = serde_json::from_str::<MinVariance>(r#"{"bounds": {"uper": 0.35}}"#);
    let error = misspelled.expect_err("`uper` isn't a key");
    println!("\nA misspelled key\n  {error}");
    assert!(error.to_string().starts_with("unknown field `uper`"));

    // It doesn't check the values. A target no portfolio within the limits earns reads, and
    // is the method's error when it runs, which writes as JSON too.
    let method: MeanVariance = serde_json::from_str(r#"{"target_return": 0.5}"#)?;
    let error = data
        .allocate(&method)
        .expect_err("50% a day is out of reach");
    println!(
        "\nA target out of reach\n  {}",
        serde_json::to_string(&error)?
    );
    Ok(())
}

/// The method a request names, with its settings. cutup has no type for "any method", so
/// the name is the service's to define, and each method reads its own settings.
fn method(name: &str, settings: &str) -> Result<Box<dyn Allocation>, Box<dyn Error>> {
    Ok(match name {
        "min_variance" => Box::new(serde_json::from_str::<MinVariance>(settings)?),
        "mean_variance" => Box::new(serde_json::from_str::<MeanVariance>(settings)?),
        "risk_parity" => Box::new(serde_json::from_str::<RiskParity>(settings)?),
        other => return Err(format!("no method is named `{other}`").into()),
    })
}
