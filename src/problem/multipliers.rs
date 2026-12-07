//! The multipliers of a problem's constraints at a solution.

use nalgebra::DVector;

/// The multipliers of a problem's constraints at its optimum `x`, in the signs of the
/// optimality conditions: `g = Eλ + Aμ + ν`, where `g` is the slope at `x` of the objective and
/// of `θ` times the turnover, and `ν` is what's left of it on a variable held at a bound. For
/// the problem form's objective, `g` is `Qx + c` and, for each variable, `κᵢ + θ` times the
/// slope of `|xᵢ − aᵢ|`, which at the kink itself is any from −1 to 1.
///
/// So the multiplier of a constraint that holds `x` up, at its lower limit, is never negative,
/// and that of one that holds it down, at its upper limit, never positive, each to the
/// solver's rounding.
///
/// They're the ones a solver ended with. Where more than one set fits, as at a vertex with
/// more constraints holding than variables, another solver may end with another.
#[derive(Debug, Clone, PartialEq)]
// Nothing reads them until the methods' reports do, in 1.1.0.
#[allow(dead_code)]
pub(crate) struct Multipliers {
    /// `λ`, one for each equality, of either sign.
    pub(crate) equalities: DVector<f64>,
    /// `μ`, one for each row: 0 for a row between its limits, and of either sign for one whose
    /// limits are equal.
    pub(crate) rows: DVector<f64>,
    /// `θ`, for a problem with a turnover cap: 0 for a cap that doesn't bind, and never
    /// negative.
    pub(crate) turnover: Option<f64>,
}
