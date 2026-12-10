//! The risk measures the methods minimize and the statistics report: each one's value on a
//! portfolio's returns, and the form a solver minimizes it in, a quadratic form, the scenarios
//! of a min-max or the cuts of a cutting-plane method.

pub(crate) mod cvar;
pub(crate) mod deviation;
pub(crate) mod drawdowns;
pub(crate) mod tail;
pub(crate) mod variance;

use nalgebra::DMatrix;

/// A measure's min-max form: the most a weighting `z` of the scenario vectors `dₜ`, within
/// bounds of its own, makes of `Σₜ zₜdₜᵀw`, which [`Portfolios::min_max`] minimizes over the
/// portfolios.
///
/// [`Portfolios::min_max`]: crate::dual::Portfolios::min_max
pub(crate) struct Scenarios {
    /// The `dₜ`, a column each, in the units the returns were scaled to.
    pub(crate) scenarios: DMatrix<f64>,
    /// The bounds of each `zₜ`.
    pub(crate) weighting: (f64, f64),
    /// Whether the `zₜ` sum to 1.
    pub(crate) budget: bool,
    /// The periods whose `zₜ` start at their upper bound.
    pub(crate) start: Vec<usize>,
    /// A constant in every scenario that's written as that much of each asset, which is the
    /// same on portfolios that sum to 1: the shortfall's threshold, and 0 without one. A
    /// unit more of budget doesn't add it, so the budget is priced without it.
    pub(crate) level: f64,
}
