//! The constraints a method's weights are held to: each asset's bounds and the groups'
//! limits, from [`WeightBounds`], and the trading terms, turnover and its costs, from a
//! method's current weights.

pub(crate) mod bounds;
pub(crate) mod feasibility;
pub(crate) mod trading;

pub use bounds::WeightBounds;
