//! The tail of a distribution of losses: the average of its worst `1 − β`, which CVaR and
//! CDaR both are, over losses and over drawdowns.

use crate::CutupError;

/// The average of the worst `losses`, each weighing `cap` up to a total of 1: their CVaR, for
/// `cap` from [`tail_weight`].
pub(crate) fn tail_loss(mut losses: Vec<f64>, cap: f64) -> f64 {
    let t = losses.len();
    // Only the worst ⌈1/cap⌉ losses are in the tail, one more for rounding: those go first, and
    // only they're sorted.
    let tail = ((1.0 / cap).ceil() as usize + 1).min(t);
    if tail < t {
        losses.select_nth_unstable_by(tail, |a, b| b.total_cmp(a));
    }
    losses[..tail].sort_by(|a, b| b.total_cmp(a));
    let mut left = 1.0f64;
    let mut total = 0.0;
    for &loss in &losses[..tail] {
        let share = cap.min(left);
        total += share * loss;
        left -= share;
        if left <= 0.0 {
            break;
        }
    }
    total
}

/// The weight `1/((1 − β)T)` of each of `t` scenarios in the tail at confidence `beta`.
pub(crate) fn tail_weight(beta: f64, t: usize) -> Result<f64, CutupError> {
    if !(beta > 0.0 && beta < 1.0) {
        return Err(CutupError::InvalidConfig {
            field: "confidence",
            value: beta,
        });
    }
    Ok(1.0 / ((1.0 - beta) * t as f64))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn tail_loss_counts_the_scenario_rounding_leaves_in_the_tail() {
        // At β = 0.5 over 10 scenarios each of the worst 5 weighs 0.2, which leaves about
        // 5.6e-17 of the tail for the sixth.
        let cap = tail_weight(0.5, 10).unwrap();
        let mut losses = vec![0.0; 5];
        losses.extend([-1e300; 5]);
        assert!(tail_loss(losses, cap) < -1e283);
    }
}
