//! The active set's types and helpers the methods share, re-exported from
//! [`solver::active_set`](crate::solver::active_set) until the methods name it directly.

pub(crate) use crate::solver::active_set::{Bounds, Rows, norm, search_multiplier, sum_rounding};
