//! Variance, `wᵀΣw`: the quadratic form the variance methods minimize. Its value stays with
//! the statistics, which scale the returns to keep it in range, but for the one a report
//! states [at] its weights.

use crate::problem::{Constraints, Objective, Problem};
use nalgebra::{DMatrix, DVector};

/// The problem of minimizing `½wᵀΣw`, half the variance, which has the same minimizers, within
/// `constraints`, their equalities included.
///
/// Its linear term is `−0` in each entry. The active set minimizes `½xᵀQx − cᵀx`, so it
/// negates that to the `+0` the variance has always been minimized with, and the solvers'
/// arithmetic is the same to the sign of every zero.
pub(crate) fn least(cov: &DMatrix<f64>, constraints: Constraints) -> Problem {
    let n = cov.ncols();
    Problem::new(
        Objective::quadratic(cov.clone(), -DVector::zeros(n)),
        constraints,
    )
}

/// `xᵀΣx`, the variance at `x`, summed in doubled precision, for a report to state.
///
/// Long and short positions in assets that move together are large and leave little variance,
/// so the terms `xᵢΣᵢⱼxⱼ` are far larger than their sum and cancel: at a correlation of
/// `1 − 1000ε` the plain sum keeps three digits. Each term here is a product with what its
/// rounding lost, and the sum carries what its own rounding lost, so the result is the plain
/// sum's of twice as many digits. The fused multiply-add behind it is exact on every target
/// but slow on one without the instruction, which a report can afford and a solver's steps
/// can't.
///
/// A variance with a term, or a sum of them on the way, past `f64::MAX` has no rounding to
/// recover, and is the plain sum, even where the variance itself is in range.
pub(crate) fn at(cov: &DMatrix<f64>, x: &DVector<f64>) -> f64 {
    let (mut sum, mut lost) = (0.0, 0.0);
    for (j, column) in cov.column_iter().enumerate() {
        for (i, &entry) in column.iter().enumerate() {
            let (scaled, low) = two_product(x[i], entry);
            let (term, error) = two_product(scaled, x[j]);
            let (total, rounding) = two_sum(sum, term);
            sum = total;
            lost += rounding + low.mul_add(x[j], error);
        }
    }
    let variance = sum + lost;
    if variance.is_finite() {
        variance
    } else {
        x.dot(&(cov * x))
    }
}

/// `aᵀx` summed in doubled precision, as [`at`] sums a variance: the numerator of a ratio a
/// report states, which cancels where long and short positions have nearly the same `a`. One
/// with a term or a sum past `f64::MAX` is the plain sum.
pub(crate) fn along(a: &DVector<f64>, x: &DVector<f64>) -> f64 {
    let (mut sum, mut lost) = (0.0, 0.0);
    for (&a, &x) in a.iter().zip(x.iter()) {
        let (term, error) = two_product(a, x);
        let (total, rounding) = two_sum(sum, term);
        sum = total;
        lost += rounding + error;
    }
    let along = sum + lost;
    if along.is_finite() { along } else { a.dot(x) }
}

/// `a + b` rounded, and what the rounding lost: the two sum to `a + b` exactly, unless the
/// sum overflows.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_summed = sum - a;
    let a_summed = sum - b_summed;
    (sum, (a - a_summed) + (b - b_summed))
}

/// `a · b` rounded, and what the rounding lost, which a fused multiply-add computes exactly:
/// the two sum to `a · b`, unless the product overflows or what's lost is subnormal.
fn two_product(a: f64, b: f64) -> (f64, f64) {
    let product = a * b;
    (product, a.mul_add(b, -product))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{dmatrix, dvector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    /// `2^k`.
    fn pow2(k: i32) -> f64 {
        2f64.powi(k)
    }

    #[test]
    fn a_sum_comes_with_what_its_rounding_lost() {
        // 2⁻⁶⁰ is below half an ulp of 1, so the sum is 1 and all of it is lost, whichever
        // of the two it is.
        assert_eq!(two_sum(1.0, pow2(-60)), (1.0, pow2(-60)));
        assert_eq!(two_sum(pow2(-60), 1.0), (1.0, pow2(-60)));
        // 3 + (2⁻⁵¹ + 2⁻⁵³) is 3 + 2⁻⁵¹, an ulp of 2 above 3, and 2⁻⁵³ is lost. From the
        // other side of it, 3 + (2⁻⁵⁰ − 2⁻⁵³) rounds up to 3 + 2⁻⁵⁰, and −2⁻⁵³ is.
        let three = 3.0 + pow2(-51);
        assert_eq!(two_sum(3.0, pow2(-51) + pow2(-53)), (three, pow2(-53)));
        assert_eq!(
            two_sum(pow2(-50) - pow2(-53), 3.0),
            (3.0 + pow2(-50), -pow2(-53))
        );
        // A sum that's exact loses nothing.
        assert_eq!(two_sum(0.375, -0.125), (0.25, 0.0));
    }

    #[test]
    fn a_product_comes_with_what_its_rounding_lost() {
        // (1 + 2⁻³⁰)² is 1 + 2⁻²⁹ + 2⁻⁶⁰, and the last of those is below half an ulp of 1.
        let a = 1.0 + pow2(-30);
        assert_eq!(two_product(a, a), (1.0 + pow2(-29), pow2(-60)));
        // (1 + 2⁻³⁰)(1 − 2⁻³⁰) is 1 − 2⁻⁶⁰, which rounds to 1.
        assert_eq!(two_product(a, 1.0 - pow2(-30)), (1.0, -pow2(-60)));
        // A product that's exact loses nothing.
        assert_eq!(two_product(3.0, -0.125), (-0.375, 0.0));
    }

    #[test]
    fn a_variance_in_range_is_the_plain_one() {
        // At (1, 2): 2 + 16 on the diagonal, less 3 twice, each −1.5 at 1 · 2.
        let cov = dmatrix![2.0, -1.5; -1.5, 4.0];
        let x = dvector![1.0, 2.0];
        assert_eq!(at(&cov, &x), 12.0);
        assert_eq!(at(&cov, &x), x.dot(&(&cov * &x)));
        // Not symmetric, to tell a row from a column: 2 · 3 · 5 is the only term.
        let cov = dmatrix![0.0, 3.0; 0.0, 0.0];
        assert_eq!(at(&cov, &dvector![2.0, 5.0]), 30.0);
        assert_eq!(at(&cov, &dvector![2.0, 0.0]), 0.0);
        // No assets have no variance.
        assert_eq!(at(&DMatrix::zeros(0, 0), &DVector::zeros(0)), 0.0);
    }

    #[test]
    fn a_variance_keeps_what_its_products_round_off() {
        // One asset, of variance 1, at a = 1 + 2⁻³⁰, and another, of variance −1, at 1: the
        // form is a² − 1, exactly 2⁻²⁹ + 2⁻⁶⁰. The plain product rounds a² to 1 + 2⁻²⁹, and
        // the 2⁻⁶⁰ goes with it.
        let a = 1.0 + pow2(-30);
        let cov = dmatrix![1.0, 0.0; 0.0, -1.0];
        let x = dvector![a, 1.0];
        assert_eq!(x.dot(&(&cov * &x)), pow2(-29));
        assert_eq!(at(&cov, &x), pow2(-29) + pow2(-60));
        // With the rounding in the first of a term's two products: a variance of a at 1,
        // and of −1 at a, is a − a², exactly −2⁻³⁰ − 2⁻⁶⁰.
        let cov = dmatrix![a, 0.0; 0.0, -1.0];
        let x = dvector![1.0, a];
        assert_eq!(at(&cov, &x), -pow2(-30) - pow2(-60));
        // And in both: a variance of a at a is a³, 1 + 3·2⁻³⁰ + 3·2⁻⁶⁰ + 2⁻⁹⁰, less 1 and
        // 3·2⁻³⁰ at two more assets. The first product, a², loses 2⁻⁶⁰, and the second,
        // (1 + 2⁻²⁹)a, loses 2⁻⁵⁹: three of 2⁻⁶⁰ together, and 2⁻⁹⁰ is past the doubled
        // precision's last place by itself but not beside them.
        let cov = dmatrix![a, 0.0, 0.0; 0.0, -1.0, 0.0; 0.0, 0.0, -3.0];
        let x = dvector![a, 1.0, pow2(-15)];
        assert_eq!(at(&cov, &x), 3.0 * pow2(-60) + pow2(-90));
    }

    #[test]
    fn a_variance_keeps_what_its_sum_rounds_off() {
        // 2⁶⁰ + 1 − 2⁶⁰ is 1, and summed plainly 0: the 1 is below an ulp of 2⁶⁰.
        let cov = dmatrix![1.0, 0.0, 0.0; 0.0, 1.0, 0.0; 0.0, 0.0, -1.0];
        let x = dvector![pow2(30), 1.0, pow2(30)];
        assert_eq!(x.dot(&(&cov * &x)), 0.0);
        assert_eq!(at(&cov, &x), 1.0);
        // A long and a short position of 2⁵⁰ in two assets correlated at 1 − 2⁻⁴⁰, beside one
        // of 1 + 2⁻³⁰ in a third and one of 2³⁰ in a fourth, of variance −2: 2¹⁰¹ less
        // 2¹⁰¹(1 − 2⁻⁴⁰), which is 2⁶¹, then 1 + 2⁻²⁹ + 2⁻⁶⁰, which is below an ulp of 2⁶¹,
        // less 2⁶¹. Summed plainly, the third's is gone before the fourth's leaves room for it.
        let rho = 1.0 - pow2(-40);
        let cov = dmatrix![
            1.0, rho, 0.0, 0.0;
            rho, 1.0, 0.0, 0.0;
            0.0, 0.0, 1.0, 0.0;
            0.0, 0.0, 0.0, -2.0
        ];
        let x = dvector![pow2(50), -pow2(50), 1.0 + pow2(-30), pow2(30)];
        assert_eq!(x.dot(&(&cov * &x)), 0.0);
        assert_eq!(at(&cov, &x), 1.0 + pow2(-29));
    }

    #[test]
    fn a_numerator_keeps_what_its_products_and_its_sum_round_off() {
        // In range, it's the plain sum.
        assert_eq!(along(&dvector![0.5, 0.25], &dvector![2.0, -8.0]), -1.0);
        // (1 + 2⁻³⁰)² is 1 + 2⁻²⁹ + 2⁻⁶⁰, whose last term a product rounds off, and less
        // 1 + 2⁻²⁹ that's all there is.
        let (a, x) = (
            dvector![1.0 + pow2(-30), -1.0],
            dvector![1.0 + pow2(-30), 1.0 + pow2(-29)],
        );
        assert_eq!(a.dot(&x), 0.0);
        assert_eq!(along(&a, &x), pow2(-60));
        // 2⁶⁰ + 1 is 2⁶⁰, so summed plainly the 1 is gone before the 2⁶⁰ is taken back out.
        let (a, x) = (dvector![1.0, 0.5, 1.0], dvector![pow2(60), 2.0, -pow2(60)]);
        assert_eq!(a.dot(&x), 0.0);
        assert_eq!(along(&a, &x), 1.0);
        // Past the largest number there's no rounding to recover.
        let (a, x) = (dvector![f64::MAX, f64::MAX], dvector![2.0, 2.0]);
        assert_eq!(along(&a, &x), f64::INFINITY);
    }

    #[test]
    fn a_variance_past_the_largest_number_is_the_plain_sum() {
        // 1e200² is infinite, and what its rounding lost isn't a number.
        let cov = dmatrix![1.0];
        assert_eq!(at(&cov, &dvector![1e200]), f64::INFINITY);
        assert_eq!(at(&dmatrix![-1.0], &dvector![1e200]), f64::NEG_INFINITY);
        // So it is beside a term that's in range.
        let cov = dmatrix![1.0, 0.0; 0.0, 1.0];
        assert_eq!(at(&cov, &dvector![1e200, 1.0]), f64::INFINITY);
    }
}
