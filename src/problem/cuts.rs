//! Cuts: the linear pieces a cutting-plane solver builds a convex function from.

use nalgebra::DVector;

/// A linear function that bounds a convex, positively homogeneous `f`, with `f(ty) = t f(y)`
/// for `t ≥ 0`, from below everywhere and meets it at the point it was made at: `f(y) ≥ gᵀy`
/// for every `y`, and `f(x) = gᵀx` there, to rounding. A convex `f` that isn't homogeneous,
/// such as `f(y) = 1`, has no such cut.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Cut {
    /// `g`, a subgradient of `f` at the point.
    pub(crate) gradient: DVector<f64>,
    /// `f` at the point, as the generator measures it, rather than `gᵀx`'s rounding of it.
    pub(crate) value: f64,
}

/// Makes the cut of a convex, positively homogeneous function at a point, such as CDaR's, on
/// summed returns, at a portfolio.
pub(crate) trait Cuts {
    /// The cut at `x`.
    fn cut(&self, x: &[f64]) -> Cut;
}
