//! [`Constraint`]: the identity of each constraint a method can carry.

use std::fmt;

#[cfg(feature = "serde")]
mod serde_impl;

/// Which limit of an asset's bounds or of a group: its floor or its cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS))]
pub enum Side {
    /// The floor: the least the weight, or the group's total, may be.
    Lower,
    /// The cap: the most it may be.
    Upper,
}

/// A constraint a method can carry, by what it is: the identity a shadow price or an
/// explanation of an infeasible problem names it by.
///
/// An asset's bounds go by its label, and a group's limits by its name: the one
/// [`WeightBounds::named_group`](crate::WeightBounds::named_group) gave it, or for a
/// [`group`](crate::WeightBounds::group) its members' labels joined with `" + "`. There's only
/// one of each of the others.
///
/// With the `serde` feature, a constraint is an object with its `kind` in snake case and its
/// fields: `{"kind": "group", "name": "paid", "side": "upper"}`, or `{"kind": "budget"}`.
///
/// # Example
///
/// ```
/// use cutup::{Constraint, Side};
///
/// let cap = Constraint::group_upper("paid");
/// assert_eq!(cap, Constraint::Group { name: "paid".into(), side: Side::Upper });
/// assert_eq!(cap.to_string(), "paid's cap");
/// assert_eq!(Constraint::lower("search").to_string(), "search's floor");
/// assert_eq!(Constraint::Budget.to_string(), "budget");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[cfg_attr(feature = "serde", serde(tag = "kind", rename_all = "snake_case"))]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS))]
#[non_exhaustive]
pub enum Constraint {
    /// The weights sum to the budget, 1.
    Budget,
    /// An asset's floor or cap.
    Bound {
        /// The asset's label.
        asset: String,
        /// Which of its bounds.
        side: Side,
    },
    /// A group's floor or cap.
    Group {
        /// The group's name.
        name: String,
        /// Which of its limits.
        side: Side,
    },
    /// A target return, gross or net of costs.
    TargetReturn,
    /// A target volatility.
    TargetVolatility,
    /// A turnover cap.
    Turnover,
}

impl Constraint {
    /// The floor of the asset labeled `asset`.
    #[must_use]
    pub fn lower(asset: impl Into<String>) -> Self {
        Constraint::Bound {
            asset: asset.into(),
            side: Side::Lower,
        }
    }

    /// The cap of the asset labeled `asset`.
    #[must_use]
    pub fn upper(asset: impl Into<String>) -> Self {
        Constraint::Bound {
            asset: asset.into(),
            side: Side::Upper,
        }
    }

    /// The floor of the group named `name`.
    #[must_use]
    pub fn group_lower(name: impl Into<String>) -> Self {
        Constraint::Group {
            name: name.into(),
            side: Side::Lower,
        }
    }

    /// The cap of the group named `name`.
    #[must_use]
    pub fn group_upper(name: impl Into<String>) -> Self {
        Constraint::Group {
            name: name.into(),
            side: Side::Upper,
        }
    }
}

/// A side as the limit it is.
fn limit(side: Side) -> &'static str {
    match side {
        Side::Lower => "floor",
        Side::Upper => "cap",
    }
}

/// A constraint as a message names it: `budget`, `search's cap`, `paid's floor`,
/// `target return`, `target volatility` or `turnover cap`.
impl fmt::Display for Constraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Constraint::Budget => f.write_str("budget"),
            Constraint::Bound { asset: of, side } | Constraint::Group { name: of, side } => {
                write!(f, "{of}'s {}", limit(*side))
            }
            Constraint::TargetReturn => f.write_str("target return"),
            Constraint::TargetVolatility => f.write_str("target volatility"),
            Constraint::Turnover => f.write_str("turnover cap"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn each_constraint_reads_as_a_message_names_it() {
        for (constraint, message) in [
            (Constraint::Budget, "budget"),
            (Constraint::lower("search"), "search's floor"),
            (Constraint::upper("search"), "search's cap"),
            (Constraint::group_lower("paid"), "paid's floor"),
            (Constraint::group_upper("paid"), "paid's cap"),
            (Constraint::TargetReturn, "target return"),
            (Constraint::TargetVolatility, "target volatility"),
            (Constraint::Turnover, "turnover cap"),
        ] {
            assert_eq!(constraint.to_string(), message);
        }
    }

    #[test]
    fn the_constructors_name_the_side() {
        let bound = |side| Constraint::Bound {
            asset: "search".into(),
            side,
        };
        let group = |side| Constraint::Group {
            name: "paid".into(),
            side,
        };
        assert_eq!(Constraint::lower("search"), bound(Side::Lower));
        assert_eq!(Constraint::upper("search"), bound(Side::Upper));
        assert_eq!(Constraint::group_lower("paid"), group(Side::Lower));
        assert_eq!(Constraint::group_upper("paid"), group(Side::Upper));
        // An asset and a group of one name are different constraints.
        assert_ne!(Constraint::upper("paid"), Constraint::group_upper("paid"));
    }
}
