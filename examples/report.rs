//! Reports on five methods' weights for the same ad budget, and what a shadow price says,
//! checked by relaxing the constraint it prices.
//!
//! ```bash
//! cargo run --example report
//! ```
//!
//! Each column is a channel's daily return on spend, as in the `groups` example, under the
//! same limits: no channel above 35%, at least 5% on video, at most 40% on search and
//! shopping's platform and at least 30% on video and social's. Here the two groups have
//! names, which a report calls them by. Those limits are why this data: three of the five
//! methods end up held by several of them at once, so their reports have prices to read.

use cutup::{
    Allocation, Constraint, CutupError, EqualWeight, MeanVariance, MinCvar, MinVariance, Objective,
    Report, Returns, RiskParity, Status, WeightBounds,
};

const CHANNELS: [&str; 5] = ["search", "shopping", "video", "social", "display"];

/// An average daily return on spend of 0.35%, by the sample mean, for mean-variance: more than
/// min variance earns under these limits, 0.30%, so the target costs variance.
const TARGET: f64 = 0.0035;

/// How far the check below moves a limit: a hundredth of the budget.
const STEP: f64 = 0.01;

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

    let methods: [(&str, Box<dyn Allocation>); 5] = [
        (
            "Min variance",
            Box::new(MinVariance::default().bounds(limits(0.4))),
        ),
        (
            "Mean-variance, 0.35% a day",
            Box::new(MeanVariance::target_return(TARGET).bounds(limits(0.4))),
        ),
        (
            "Min CVaR, worst 25% of days",
            Box::new(MinCvar::default().confidence(0.75).bounds(limits(0.4))),
        ),
        // These two take no limits. Risk parity's weights are where its iteration stopped,
        // and equal weight is a rule, with nothing to optimize or to certify.
        ("Risk parity", Box::new(RiskParity::default())),
        ("Equal weight", Box::new(EqualWeight)),
    ];
    let mut reports = Vec::new();
    for (name, method) in &methods {
        // A run ends in the weights alone, as `allocate` does, or in a report of them.
        let report = data.run(&**method).report()?;
        print(name, &report);
        reports.push(report);
    }
    // What the statuses claim. The three programs are optimal, with every optimality
    // condition within the tolerance, and each is held by at least three constraints.
    for report in &reports[..3] {
        assert!(report.status().is_optimal());
        assert!(report.kkt().is_some_and(|kkt| kkt.within_tolerance()));
        assert!(report.binding().len() >= 3);
    }
    // Risk parity's iteration converged, equal weight is a rule, and neither is held by
    // anything.
    assert_eq!(reports[3].status(), Status::Converged);
    assert_eq!(reports[4].status(), Status::Rule);
    assert!(reports[3].binding().is_empty() && reports[4].binding().is_empty());

    // A shadow price is what the objective gains for each unit its constraint is relaxed, so
    // it says what a limit costs before it's renegotiated. Min variance's price for the cap
    // on search and shopping's platform, times a hundredth of the budget, against what a cap
    // a hundredth higher takes off the variance:
    let cap = Constraint::group_upper("search platform");
    let before = data
        .run(&MinVariance::default().bounds(limits(0.4)))
        .report()?;
    let after = data
        .run(&MinVariance::default().bounds(limits(0.4 + STEP)))
        .report()?;
    // A constraint that doesn't bind has no price, and the cap binds at 40%.
    let predicted = before.shadow_price(&cap).expect("the cap binds") * STEP;
    let (Some(before), Some(after)) = (before.objective(), after.objective()) else {
        unreachable!("min variance reports its variance");
    };
    let gained = before.value() - after.value();
    println!("Raising {cap} from 40% to 41%, with min variance:");
    println!("  its price says  {predicted:.4e}");
    println!("  solving again   {gained:.4e}");
    // The price is the slope at 40%, and the gain flattens as the cap rises, so the price is
    // the most a hundredth can gain: the second solve gains a little less, within 5% of it.
    assert!(gained > 0.0 && gained <= predicted);
    assert!(gained > 0.95 * predicted);
    Ok(())
}

/// The limits on the channels and on the two platforms, with `cap` on search and shopping's.
fn limits(cap: f64) -> WeightBounds {
    WeightBounds::uniform(0.0, 0.35)
        .asset("video", 0.05, 0.35)
        .named_group("search platform", ["search", "shopping"], 0.0, cap)
        .named_group("video platform", ["video", "social"], 0.3, 1.0)
}

/// Prints everything `report` has, after `name`.
fn print(name: &str, report: &Report) {
    println!("{name}");
    print!("  weights     ");
    for (channel, weight) in CHANNELS.iter().zip(report.weights()) {
        print!(" {channel} {weight:.3} ");
    }
    println!();
    // `Optimal` is weights whose optimality conditions hold within the tolerance, `Inexact`
    // is ones where they don't quite, `Converged` an iteration that met its own stopping
    // rule, and `Rule` a formula.
    println!("  status       {:?}", report.status());
    if let Some(objective) = report.objective() {
        let what = match objective {
            Objective::Variance(_) => "variance",
            Objective::Cvar(_) => "CVaR",
            _ => "objective",
        };
        println!("  {what:<12} {:.4e}", objective.value());
    }
    if let Some(iterations) = report.iterations() {
        println!(
            "  steps        {} active-set, {} simplex, {} Newton",
            iterations.active_set(),
            iterations.simplex(),
            iterations.newton()
        );
    }
    // How far each optimality condition is from holding, relative to the size of its terms.
    if let Some(kkt) = report.kkt() {
        println!(
            "  residuals    primal {:.0e}, stationarity {:.0e}, dual {:.0e}, complementarity {:.0e}",
            kkt.primal(),
            kkt.stationarity(),
            kkt.dual(),
            kkt.complementarity()
        );
    }
    // The constraints the weights are held by, each with its price in the objective's units:
    // per unit of weight for a limit and the budget, and per unit of return for the target.
    for binding in report.binding() {
        println!(
            "  {:<24} {:>11.4e}",
            binding.constraint().to_string(),
            binding.shadow_price()
        );
    }
    for warning in report.warnings() {
        println!("  warning      {warning:?}");
    }
    println!();
}
