//! `Warning::NotUnique` from the methods whose measures are made of linear pieces: the CVaR,
//! the mean absolute deviation and the CDaR. A report warns where another portfolio reaches
//! the same objective, and each warning is checked here by finding one: the method is run
//! again with a weight held off where it was.

use cutup::{Allocation, MinCdar, MinCvar, MinMad, Report, Returns, Warning, WeightBounds};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

/// How far a weight is held off where the method left it.
const STEP: f64 = 0.01;

/// Eight periods of A, B and C, and with `twin`, of D, whose returns are B's.
fn data(twin: bool) -> Returns {
    let rows = [
        [0.010, 0.012, 0.060],
        [-0.008, -0.014, -0.050],
        [0.006, 0.010, 0.045],
        [-0.004, -0.009, -0.055],
        [0.007, 0.011, 0.050],
        [-0.009, -0.006, -0.040],
        [0.005, 0.013, 0.035],
        [-0.006, -0.012, -0.045],
    ];
    let rows: Vec<Vec<f64>> = rows
        .iter()
        .map(|row| {
            let mut row = row.to_vec();
            if twin {
                row.push(row[1]);
            }
            row
        })
        .collect();
    let labels = ["A", "B", "C", "D"];
    let returns = Returns::new(&rows).expect("the returns are finite");
    returns
        .labeled(labels[..rows[0].len()].iter().copied())
        .expect("a label for each asset")
}

/// Each asset's own bounds: A is capped at a half and C at a fifth, so that B has weight,
/// or B and its twin between them.
const OWN: [(&str, f64, f64); 4] = [
    ("A", 0.0, 0.5),
    ("B", 0.0, 1.0),
    ("C", 0.0, 0.2),
    ("D", 0.0, 1.0),
];

/// The bounds, with `held`'s asset within other limits than its own.
fn bounds(held: Option<(&str, f64, f64)>) -> WeightBounds {
    OWN.iter()
        .filter(|(asset, ..)| *asset != "D")
        .copied()
        .chain(held)
        .fold(WeightBounds::default(), |bounds, (asset, lower, upper)| {
            bounds.asset(asset, lower, upper)
        })
}

type Method = fn(WeightBounds) -> Box<dyn Allocation>;

fn methods() -> [(&'static str, Method); 4] {
    [
        ("min_cvar", |bounds| {
            Box::new(MinCvar::default().confidence(0.75).bounds(bounds))
        }),
        ("min_mad", |bounds| {
            Box::new(MinMad::default().bounds(bounds))
        }),
        ("min_mad/downside", |bounds| {
            Box::new(MinMad::default().downside(0.0).bounds(bounds))
        }),
        ("min_cdar", |bounds| {
            Box::new(MinCdar::default().confidence(0.75).bounds(bounds))
        }),
    ]
}

fn value(report: &Report) -> f64 {
    report.objective().expect("each method minimizes").value()
}

#[test]
fn a_report_warns_where_an_assets_twin_could_hold_some_of_its_weight() {
    let data = data(true);
    for (name, method) in methods() {
        let report = data.run(method(bounds(None)).as_ref()).report().unwrap();
        assert_eq!(report.warnings(), [Warning::NotUnique], "{name}");
        // B and its twin have weight between them, and the twin is held a step off its own:
        // below it where it has that much, and otherwise above.
        let weights = report.weights().as_slice();
        let (b, d) = (weights[1], weights[3]);
        assert!(b + d > 2.0 * STEP, "{name}: {weights:?}");
        let held = if d >= STEP {
            ("D", 0.0, d - STEP)
        } else {
            ("D", d + STEP, 1.0)
        };
        let other = data
            .run(method(bounds(Some(held))).as_ref())
            .report()
            .unwrap();
        let moved = (other.weights().as_slice()[3] - d).abs();
        assert!(moved > STEP - 1e-9, "{name}: {moved}");
        // The other portfolio does as well, to rounding.
        let (best, as_good) = (value(&report), value(&other));
        assert!(
            (as_good - best).abs() <= 1e-12 * best.abs(),
            "{name}: {best} and {as_good}"
        );
    }
}

#[test]
fn a_report_doesnt_warn_where_every_other_portfolio_does_worse() {
    let data = data(false);
    for (name, method) in methods() {
        let report = data.run(method(bounds(None)).as_ref()).report().unwrap();
        assert_eq!(report.warnings(), [], "{name}");
        let best = value(&report);
        let weights = report.weights().as_slice();
        // Each asset held a step off its weight, to either side where its bounds have room.
        let mut others = 0;
        for (&(asset, lower, upper), &weight) in OWN.iter().zip(weights) {
            for held in [(asset, lower, weight - STEP), (asset, weight + STEP, upper)] {
                if held.1 > held.2 {
                    continue;
                }
                let Ok(other) = data.run(method(bounds(Some(held))).as_ref()).report() else {
                    continue;
                };
                assert!(
                    value(&other) > best + 1e-9,
                    "{name}: {held:?} reaches {} against {best}",
                    value(&other)
                );
                others += 1;
            }
        }
        assert!(others >= 2, "{name}: {others}");
    }
}
