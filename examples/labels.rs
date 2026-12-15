//! Names five ad channels once, then reads weights, writes settings and reads a report and
//! errors by those names, and gets the same answer with the columns in another order.
//!
//! ```bash
//! cargo run --example labels
//! ```
//!
//! Each column is a channel's daily return on spend, the data of the `groups` example. Labels
//! earn their keep where the columns mean something to whoever reads the result, where
//! settings come from somewhere that doesn't know the column order, and where that order can
//! change from one run to the next. So the same data comes in twice here: once as it is, and
//! once as another export might deliver it, with the columns reversed.

use cutup::{Constraint, CutupError, MeanVariance, MinVariance, Returns, WeightBounds};

const CHANNELS: [&str; 5] = ["search", "shopping", "video", "social", "display"];

#[rustfmt::skip]
const RETURNS: [[f64; 5]; 24] = [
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

fn main() -> Result<(), CutupError> {
    // One label per column, in column order. Without this call each asset's label is its
    // column number as a string, "0" to "4".
    let data = Returns::new(&RETURNS)?.labeled(CHANNELS)?;

    // Settings name a channel by its label. A column number works too, as `.asset(2, ..)`,
    // and then means whatever is third in this data. The group's name is what a report calls
    // it by.
    let limits = WeightBounds::uniform(0.0, 0.35)
        .asset("video", 0.05, 0.35)
        .named_group("search platform", ["shopping", "search"], 0.0, 0.4);
    let method = MinVariance::default().bounds(limits.clone());
    let report = data.run(&method).report()?;
    let weights = report.weights();

    // The weights carry the labels, and print as a table of them: 4 decimals, or as many as
    // the format asks for.
    println!("Min variance, at most 35% a channel and 40% on the search platform\n{weights}\n");

    // Read one by name. Indexing panics on a name no channel has, for names written in the
    // code, and `weight` returns `None`, for names that come from outside it.
    println!("video by name    {:.4}", weights["video"]);
    println!("video by column  {:.4}", weights[2]);
    println!("radio            {:?}", weights.weight("radio"));
    assert_eq!(weights["video"], weights[2]);
    assert_eq!(weights.weight("video"), weights.get(2));
    assert_eq!(weights.weight("radio"), None);

    // Or walk them in column order, each with its label.
    let largest = weights
        .labeled()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("there are five");
    println!("largest          {} at {:.4}", largest.0, largest.1);

    // A report names what binds the same way: a channel's floor or cap by its label, and a
    // group's by its name.
    println!("\nWhat holds these weights, and its shadow price:");
    for binding in report.binding() {
        println!(
            "  {:<24}{:>11.4e}",
            binding.constraint().to_string(),
            binding.shadow_price()
        );
    }
    let floor = report.shadow_price(&Constraint::lower("video"));
    assert!(floor.is_some_and(|price| price > 0.0));
    assert!(
        report
            .shadow_price(&Constraint::group_upper("search platform"))
            .is_some()
    );

    // The same returns with the columns reversed, labeled to match. Nothing else changes: the
    // limits above still name the same channels.
    let reversed: Vec<Vec<f64>> = RETURNS
        .iter()
        .map(|day| day.iter().rev().copied().collect())
        .collect();
    let mut names = CHANNELS;
    names.reverse();
    let other = Returns::new(&reversed)?.labeled(names)?;
    let again = other.allocate(&method)?;
    println!("\nWith the columns reversed\n{again:.2}");
    assert_eq!(again.labels()[0], "display");
    for (channel, weight) in weights.labeled() {
        // By label the two agree, to rounding. By column they don't: `again[0]` is display.
        assert!((again[channel] - weight).abs() < 1e-9, "{channel}");
    }

    // A value for each asset goes by label too: as pairs in any order, a map, or weights.
    // These hold the first run's weights and trade nothing, on the data in the other order.
    let hold = MinVariance::default()
        .current_weights(weights)
        .max_turnover(0.0);
    let held = other.allocate(&hold)?;
    assert!((held["search"] - weights["search"]).abs() < 1e-12);

    // Labels are checked when they're given, and the names in a setting when a method uses
    // it. Each error names what it's about: the label, the column, or the setting whose count
    // is off.
    let unlabeled = Returns::new(&RETURNS)?;
    let six = unlabeled.clone().labeled(["a", "b", "c", "d", "e", "f"]);
    let twice = unlabeled.labeled(["a", "b", "c", "d", "a"]);
    let radio = MinVariance::default().bounds(limits.asset("radio", 0.0, 0.1));
    // Values by label have to cover every channel, and these leave shopping out.
    let four = [
        ("video", 0.004),
        ("search", 0.001),
        ("display", 0.004),
        ("social", 0.002),
    ];
    let four = MeanVariance::risk_aversion(50.0).expected_returns(four);
    let errors = [
        ("Six labels", six.expect_err("for five columns")),
        ("A label twice", twice.expect_err("`a` is there twice")),
        (
            "A limit on radio",
            data.allocate(&radio).expect_err("no radio"),
        ),
        (
            "Four expected returns",
            data.allocate(&four).expect_err("for five"),
        ),
        // The weights of the reversed data, measured on this one.
        (
            "Weights in another order",
            data.stats(&again).expect_err("reversed"),
        ),
    ];
    println!("\nErrors");
    for (what, error) in &errors {
        println!("  {what:<26}{error}");
    }
    assert!(matches!(
        errors[0].1,
        CutupError::DimensionMismatch { actual: 6, .. }
    ));
    let (column, asset) = (4, "a".into());
    assert_eq!(errors[1].1, CutupError::DuplicateAsset { column, asset });
    let asset = "radio".into();
    assert_eq!(errors[2].1, CutupError::UnknownAsset { asset });
    assert!(matches!(
        errors[3].1,
        CutupError::DimensionMismatch { actual: 4, .. }
    ));
    assert!(matches!(
        errors[4].1,
        CutupError::LabelMismatch { column: 0, .. }
    ));
    Ok(())
}
