//! The objective, `½xᵀQx + cᵀx + Σᵢ κᵢ|xᵢ − aᵢ| − Σᵢ βᵢ ln xᵢ`.

use nalgebra::{DMatrix, DVector};

/// What a problem minimizes: a linear term, and any of a quadratic form, kinks and a barrier.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Objective {
    /// `Q`, symmetric and positive semidefinite, if the objective is quadratic: the caller's to
    /// get right, since [`Problem::check`](super::Problem::check) checks only that it's finite.
    pub(crate) quadratic: Option<DMatrix<f64>>,
    /// `c`, one entry per variable.
    pub(crate) linear: DVector<f64>,
    /// The costs `κᵢ|xᵢ − aᵢ|` of moving each variable from `aᵢ`, if there are any.
    pub(crate) kinks: Option<Kinks>,
    /// `β` in `−Σᵢ βᵢ ln xᵢ`, positive, which keeps each variable above 0, if there's a
    /// barrier.
    pub(crate) barrier: Option<DVector<f64>>,
}

impl Objective {
    /// `cᵀx` alone.
    pub(crate) fn linear(c: DVector<f64>) -> Self {
        Objective {
            quadratic: None,
            linear: c,
            kinks: None,
            barrier: None,
        }
    }

    /// `½xᵀQx + cᵀx`.
    pub(crate) fn quadratic(q: DMatrix<f64>, c: DVector<f64>) -> Self {
        Objective {
            quadratic: Some(q),
            ..Objective::linear(c)
        }
    }

    /// The number of variables.
    pub(crate) fn variables(&self) -> usize {
        self.linear.len()
    }

    /// The value at `x` of every term but the barrier: `½xᵀQx + cᵀx + Σᵢ κᵢ|xᵢ − aᵢ|`.
    pub(crate) fn value(&self, x: &DVector<f64>) -> f64 {
        let quadratic = self
            .quadratic
            .as_ref()
            .map_or(0.0, |q| 0.5 * x.dot(&(q * x)));
        let kinks = self
            .kinks
            .as_ref()
            .map_or(0.0, |kinks| kinks.slopes.dot(&(x - &kinks.at).abs()));
        quadratic + self.linear.dot(x) + kinks
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{dmatrix, dvector};
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn an_objectives_value_is_its_terms_together() {
        // At (1, 2): half of 2 + 16 from the quadratic form, 3 − 2 from the linear term, and
        // 2 · 0.5 + 1 · 1 from the kinks.
        let x = dvector![1.0, 2.0];
        let linear = Objective::linear(dvector![3.0, -1.0]);
        assert_eq!(linear.value(&x), 1.0);
        let mut objective = Objective::quadratic(dmatrix![2.0, 0.0; 0.0, 4.0], dvector![3.0, -1.0]);
        assert_eq!(objective.value(&x), 10.0);
        objective.kinks = Some(Kinks {
            at: dvector![0.5, 3.0],
            slopes: dvector![2.0, 1.0],
        });
        assert_eq!(objective.value(&x), 12.0);
    }
}

/// The costs `κᵢ|xᵢ − aᵢ|` of moving each variable from `aᵢ`: kinks in the objective at `a`,
/// such as trading costs from the current weights. A slope of 0 adds nothing.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Kinks {
    /// `a`, where each variable's cost is 0.
    pub(crate) at: DVector<f64>,
    /// `κ`, each at least 0.
    pub(crate) slopes: DVector<f64>,
}

impl Kinks {
    /// No kinks, for `n` variables: each at 0, costing nothing.
    pub(crate) fn none(n: usize) -> Self {
        Kinks::free(DVector::zeros(n))
    }

    /// Kinks at `at` that cost nothing, so that a turnover cap has points to measure from.
    pub(crate) fn free(at: DVector<f64>) -> Self {
        let slopes = DVector::zeros(at.len());
        Kinks { at, slopes }
    }
}
