//! Shadow prices at a degenerate vertex, where more than one set of them certifies the
//! optimum. The rule a report follows there: its prices are the multipliers the solver ends
//! with. That's one valid set of several, and the same one on every run.
//!
//! `tests/vertex/mod.rs` has the problems. `tests/golden.rs` records the prices themselves,
//! so that a change to which set is reported shows.

use cutup::{Objective, Report, Status};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test as test;

mod vertex;

use vertex::Case;

/// How far a limit is moved to measure the objective's slope to either side of it.
const STEP: f64 = 1e-3;

fn report(case: &Case) -> Report {
    vertex::data()
        .run(case.method.as_ref())
        .report()
        .unwrap_or_else(|error| panic!("{}: {error:?}", case.name))
}

/// A report's objective as a cost, which the method minimizes: a utility counts negated.
fn cost(report: &Report) -> f64 {
    match report.objective().expect("each case optimizes something") {
        Objective::Utility(value) => -value,
        objective => objective.value(),
    }
}

/// The cost of the case at `index` with its limit `limit` moved by `step` from the vertex.
fn cost_with(index: usize, limit: usize, step: f64) -> f64 {
    let cases = vertex::cases_within(|second| second.vertex().moved(limit, step));
    cost(&report(&cases[index]))
}

#[test]
fn the_cases_are_optima_at_a_vertex_more_constraints_hold_than_pin_it_down() {
    for case in vertex::cases() {
        let report = report(&case);
        assert_eq!(report.status(), Status::Optimal, "{}", case.name);
        assert!(
            report.kkt().is_some_and(|kkt| kkt.within_tolerance()),
            "{}: {:?}",
            case.name,
            report.kkt()
        );
        for (weight, expected) in report.weights().as_slice().iter().zip(vertex::WEIGHTS) {
            assert!((weight - expected).abs() < 1e-12, "{}", case.name);
        }
        // The budget and the three limits, on three weights.
        assert_eq!(report.binding().len(), 4, "{}", case.name);
        for (constraint, _) in case.second.constraints() {
            assert!(
                report.shadow_price(&constraint).is_some(),
                "{}: {constraint} doesn't bind",
                case.name
            );
        }
    }
}

/// Any valid price of a limit is a slope of the least cost against it, which is convex. So
/// relaxing the limit by a step gains no more than the price times the step, and tightening
/// it by one loses no less.
#[test]
fn a_price_at_a_degenerate_vertex_is_between_the_slopes_to_either_side() {
    for (index, case) in vertex::cases().iter().enumerate() {
        let at = report(case);
        let mut kinked = false;
        for (limit, (constraint, raised)) in case.second.constraints().into_iter().enumerate() {
            let price = at.shadow_price(&constraint).expect("the limit binds");
            let relax = if raised { STEP } else { -STEP };
            let gain = cost(&at) - cost_with(index, limit, relax);
            let loss = cost_with(index, limit, -relax) - cost(&at);
            let rounding = 1e-9 * loss.abs().max(price * STEP);
            assert!(
                gain <= price * STEP + rounding,
                "{}: relaxing {constraint} gains {gain:e}, above its price of {price:e} a unit",
                case.name
            );
            assert!(
                loss >= price * STEP - rounding,
                "{}: tightening {constraint} loses {loss:e}, below its price of {price:e} a unit",
                case.name
            );
            assert!(price >= 0.0, "{}: {constraint} at {price:e}", case.name);
            kinked |= loss > 2.0 * gain.max(0.0) + rounding;
        }
        // The vertex has more than one price to give: a limit's two slopes there differ.
        assert!(kinked, "{}: every limit has one slope", case.name);
    }
}

#[test]
fn the_prices_at_a_degenerate_vertex_are_the_same_on_every_run() {
    for (index, case) in vertex::cases().iter().enumerate() {
        let first = report(case);
        // The same method again, and one built again from scratch.
        assert_eq!(first.binding(), report(case).binding(), "{}", case.name);
        let rebuilt = &vertex::cases()[index];
        assert_eq!(first.binding(), report(rebuilt).binding(), "{}", case.name);
    }
}
