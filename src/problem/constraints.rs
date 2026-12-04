//! The constraints: bounds on each variable, equalities, two-sided rows and a turnover cap.

use nalgebra::{DMatrix, DVector};

/// Everything a problem's variables must meet:
///
/// - `l ≤ x ≤ u`, on each variable;
/// - `Eᵀx = b`, the [`Equalities`];
/// - `lᵣ ≤ Aᵀx ≤ uᵣ`, the [`Rows`];
/// - `Σᵢ |xᵢ − aᵢ| ≤ τ`, the turnover from the objective's kinks' points `a`, if there's a cap.
///
/// Any bound or limit may be infinite.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Constraints {
    /// `l`.
    pub(crate) lower: DVector<f64>,
    /// `u`.
    pub(crate) upper: DVector<f64>,
    /// `Eᵀx = b`.
    pub(crate) equalities: Equalities,
    /// `lᵣ ≤ Aᵀx ≤ uᵣ`.
    pub(crate) rows: Rows,
    /// `τ`, the most the turnover from the kinks' points may be, if it's capped.
    pub(crate) turnover: Option<f64>,
}

impl Constraints {
    /// `lower ≤ x ≤ upper`, and nothing else.
    pub(crate) fn bounds(lower: DVector<f64>, upper: DVector<f64>) -> Self {
        let n = lower.len();
        Constraints {
            lower,
            upper,
            equalities: Equalities::none(n),
            rows: Rows::none(n),
            turnover: None,
        }
    }

    /// No constraints on `n` variables: each is free, within `−∞` and `∞`.
    pub(crate) fn none(n: usize) -> Self {
        Constraints::bounds(
            DVector::from_element(n, f64::NEG_INFINITY),
            DVector::from_element(n, f64::INFINITY),
        )
    }
}

/// `Eᵀx = b`: one equality for each column of `e`, with its origin.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Equalities {
    /// `E`, a row per variable and a column per equality.
    pub(crate) e: DMatrix<f64>,
    /// `b`, one per equality.
    pub(crate) b: DVector<f64>,
    /// What each equality stands for.
    pub(crate) origins: Vec<Origin>,
}

impl Equalities {
    /// No equalities, on `n` variables.
    pub(crate) fn none(n: usize) -> Self {
        Equalities {
            e: DMatrix::zeros(n, 0),
            b: DVector::zeros(0),
            origins: Vec::new(),
        }
    }

    /// The budget alone, `1ᵀx = 1`, on `n` variables.
    pub(crate) fn budget(n: usize) -> Self {
        Equalities {
            e: DMatrix::from_element(n, 1, 1.0),
            b: DVector::from_element(1, 1.0),
            origins: vec![Origin::Budget],
        }
    }

    /// The budget and a target return: `1ᵀx = 1` and `μᵀx = target`.
    pub(crate) fn target_return(mu: &DVector<f64>, target: f64) -> Self {
        Equalities {
            e: DMatrix::from_columns(&[DVector::from_element(mu.len(), 1.0), mu.clone()]),
            b: DVector::from_vec(vec![1.0, target]),
            origins: vec![Origin::Budget, Origin::TargetReturn],
        }
    }
}

/// `lᵣ ≤ Aᵀx ≤ uᵣ`: two-sided limits on linear combinations of the variables, one for each
/// column of `a`, with its origin, such as a floor and a cap on a group's total.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Rows {
    /// `A`, a row per variable and a column per row of the constraints.
    pub(crate) a: DMatrix<f64>,
    /// `lᵣ`, one per row.
    pub(crate) lower: DVector<f64>,
    /// `uᵣ`, one per row.
    pub(crate) upper: DVector<f64>,
    /// What each row stands for.
    pub(crate) origins: Vec<Origin>,
}

impl Rows {
    /// No rows, on `n` variables.
    pub(crate) fn none(n: usize) -> Self {
        Rows {
            a: DMatrix::zeros(n, 0),
            lower: DVector::zeros(0),
            upper: DVector::zeros(0),
            origins: Vec::new(),
        }
    }
}

/// What an equality or a row stands for, so that its multiplier can be reported against a
/// constraint of the user's: within the crate, the counterpart of the `Constraint` that
/// [RFC 0001](https://github.com/thinkjrs/cutup/blob/main/docs/rfcs/0001-constraint-names.md)
/// proposes. A variable's bounds need none, since its index says which they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Origin {
    /// The weights sum to the budget.
    Budget,
    /// A target return.
    TargetReturn,
    /// The `g`th of the method's groups, in the order they were added. Its name comes from the
    /// bounds, under the rules RFC 0001 settles.
    Group(usize),
    /// A turnover cap, where a formulation writes it as a row rather than as the
    /// [`Constraints`]' cap.
    Turnover,
    /// A row a method's formulation adds, such as a dual program's, that stands for no
    /// constraint of the user's.
    Formulation,
}
