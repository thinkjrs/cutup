//! The active set as the methods call it, from
//! [`solver::active_set`](crate::solver::active_set).

pub(crate) use crate::solver::active_set::{
    Bounds, Kinks, Rows, norm, search_multiplier, solve_bounded, solve_kkt, solve_piecewise,
    solve_turnover_capped, sum_rounding,
};
