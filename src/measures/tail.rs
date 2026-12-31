//! The tail of a distribution of losses: the average of its worst `1 − β`, which CVaR and
//! CDaR both are, over losses and over drawdowns.

use crate::CutupError;
use crate::certificate::{Pieces, Sum};
use nalgebra::DVector;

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

/// How near two losses are, against the size of the terms they sum, for a tail to take them
/// for equal, and how little of a loss's weight is none of it.
pub(crate) const TIE: f64 = 1e-9;

/// Where a tail of losses ends, each weighing some `cap` up to a total of 1: which losses a
/// small step leaves in it whole, and which it could weigh one way or another.
pub(crate) struct Edge {
    /// The losses worse than the last one in the tail. Each weighs `cap`, before a small
    /// step and after.
    pub(crate) above: Vec<usize>,
    /// The losses equal to the last one in the tail, in it or not. After a step, the worst
    /// of them have what weight is left.
    pub(crate) level: Vec<usize>,
    /// The weight left for those.
    pub(crate) left: f64,
}

/// The [edge](Edge) of the tail of `losses`. Two losses are equal within [`TIE`] of `size`,
/// the size of the terms they sum: taking more for equal than are only says the tail could
/// weigh them otherwise, where it couldn't.
pub(crate) fn edge(losses: &[f64], cap: f64, size: f64) -> Edge {
    let mut order: Vec<usize> = (0..losses.len()).collect();
    order.sort_by(|&a, &b| losses[b].total_cmp(&losses[a]));
    // As `tail_loss` weighs them, but for a weight that's only rounding.
    let (mut left, mut last) = (1.0f64, 0);
    for position in 0..order.len() {
        let share = cap.min(left);
        if share <= TIE * cap {
            break;
        }
        last = position;
        left -= share;
    }
    let Some(&end) = order.get(last) else {
        return Edge {
            above: vec![],
            level: vec![],
            left: 0.0,
        };
    };
    let near = TIE * size;
    let above: Vec<usize> = (0..losses.len())
        .filter(|&t| losses[t] - losses[end] > near)
        .collect();
    let level: Vec<usize> = (0..losses.len())
        .filter(|&t| (losses[t] - losses[end]).abs() <= near)
        .collect();
    let left = (1.0 - cap * above.len() as f64).clamp(0.0, cap * level.len() as f64);
    Edge { above, level, left }
}

impl Edge {
    /// Adds to `pieces` what a step adds to the tail, where it [changes](Change) loss `t`
    /// by `change(t)`: that's at most 0.
    ///
    /// The losses above the edge add `cap` of their changes. Those level with it add the
    /// most a weighting within `cap` each, and what's left in all, makes of theirs: which is
    /// the least of `left · α + cap · Σ vₜ` over a threshold `α` and each one's excess
    /// `vₜ ≥ 0` over it, no less than its change less `α`.
    pub(crate) fn pieces(&self, pieces: &mut Pieces, cap: f64, change: impl Fn(usize) -> Change) {
        let threshold = pieces.extra(false);
        let (mut step, mut extra): Change = (None, vec![(threshold, self.left)]);
        let add = |step: &mut Option<DVector<f64>>, more: Option<DVector<f64>>, by: f64| {
            if let Some(more) = more {
                *step = Some(
                    step.take()
                        .map_or_else(|| &more * by, |sum| sum + &more * by),
                );
            }
        };
        for &t in &self.above {
            let (more, others) = change(t);
            add(&mut step, more, cap);
            extra.extend(others.into_iter().map(|(k, entry)| (k, entry * cap)));
        }
        for &t in &self.level {
            let excess = pieces.extra(true);
            let (change, mut others) = change(t);
            others.extend([(threshold, -1.0), (excess, -1.0)]);
            pieces.at_most_zero(change, others);
            extra.push((excess, cap));
        }
        pieces.at_most_zero(step, extra);
    }
}

/// What a step changes a loss by, to first order.
pub(crate) type Change = Sum;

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

    /// The edge of the tail of `losses`, equal within [`TIE`] of 1.
    fn at(losses: &[f64], cap: f64) -> (Vec<usize>, Vec<usize>, f64) {
        let Edge { above, level, left } = edge(losses, cap, 1.0);
        (above, level, left)
    }

    #[test]
    fn a_tails_edge_is_its_last_loss_with_the_weight_the_worse_ones_leave() {
        // Two losses in whole: the second is the edge, and has all of its weight.
        assert_eq!(at(&[1.0, 5.0, 3.0, 4.0, 2.0], 0.5), (vec![1], vec![3], 0.5));
        // Two in whole and half of a third.
        let (above, level, left) = at(&[5.0, 4.0, 3.0, 2.0], 0.4);
        assert_eq!((above, level), (vec![0, 1], vec![2]));
        assert!((left - 0.2).abs() < 1e-15, "{left}");
        // A cap past 1 leaves the worst all of the tail.
        assert_eq!(at(&[3.0, 7.0], 2.0), (vec![], vec![1], 1.0));
        // Nothing has no edge.
        assert_eq!(at(&[], 0.5), (vec![], vec![], 0.0));
    }

    #[test]
    fn the_losses_equal_to_the_edge_are_level_with_it_in_the_tail_or_out() {
        // The second loss is the last in the tail, and the third and the fifth are its equal.
        let tied = [5.0, 3.0, 3.0, 1.0, 3.0];
        assert_eq!(at(&tied, 0.5), (vec![0], vec![1, 2, 4], 0.5));
        // More weight than the losses level with the edge can take leaves them all of theirs.
        assert_eq!(at(&[3.0, 3.0], 0.25), (vec![], vec![0, 1], 0.5));
        // Equal is within a billionth of the size: 5e-10 apart at a size of 2, and not at a
        // tenth. Without a size nothing is, the edge itself aside.
        let near = [1.0, 1.0 + 5e-10, 0.0];
        let level = |size: f64| edge(&near, 1.0, size).level;
        assert_eq!(level(2.0), [0, 1]);
        assert_eq!(level(0.1), [1]);
        let Edge { above, level, left } = edge(&[2.0, 1.0], 1.0, 0.0);
        assert_eq!((above, level, left), (vec![], vec![0], 1.0));
    }

    #[test]
    fn a_weight_thats_only_rounding_is_none_of_the_tail() {
        // At β = 0.5 over 10 losses the worst 5 weigh 0.2 each, which leaves about 5.6e-17
        // for the sixth: the edge is the fifth.
        let cap = tail_weight(0.5, 10).unwrap();
        let losses: Vec<f64> = (0..10).map(|k| 10.0 - k as f64).collect();
        let (above, level, left) = at(&losses, cap);
        assert_eq!((above, level), (vec![0, 1, 2, 3], vec![4]));
        assert!((left - 0.2).abs() < 1e-15, "{left}");
        // A billionth of the tail is some of it, though: twice the least that counts.
        let (above, level, left) = at(&[3.0, 2.0, 1.0], 0.5 - 5e-10);
        assert_eq!((above, level), (vec![0, 1], vec![2]));
        assert!((left - 1e-9).abs() < 1e-15, "{left}");
    }

    #[test]
    fn a_tails_pieces_weigh_the_losses_above_its_edge_and_the_most_of_those_level() {
        let edge = Edge {
            above: vec![0, 3],
            level: vec![1, 2],
            left: 0.25,
        };
        let mut pieces = Pieces::default();
        let peak = pieces.extra(false);
        let step = |a: f64, b: f64| Some(DVector::from_vec(vec![a, b]));
        edge.pieces(&mut pieces, 0.5, |t| match t {
            0 => (step(1.0, 0.0), vec![]),
            1 => (None, vec![(peak, 1.0)]),
            2 => (step(1.0, 1.0), vec![]),
            _ => (step(0.0, 2.0), vec![(peak, 3.0)]),
        });
        // After the caller's variable come the threshold, free, and each level loss's
        // excess over it, which is at least 0.
        assert_eq!(pieces.extra, [false, false, true, true]);
        let rows = [
            // Each level loss's change is at most the threshold and its excess.
            (None, vec![(0, 1.0), (1, -1.0), (2, -1.0)]),
            (step(1.0, 1.0), vec![(1, -1.0), (3, -1.0)]),
            // Half of each loss above, what's left of the threshold, and half of each excess.
            (
                step(0.5, 1.0),
                vec![(1, 0.25), (0, 1.5), (2, 0.5), (3, 0.5)],
            ),
        ];
        assert_eq!(pieces.rows, rows);
    }
}
