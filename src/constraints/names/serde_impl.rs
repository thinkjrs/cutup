//! `Deserialize` for [`Constraint`], which derives `Serialize`: an object with a `kind` in
//! snake case and that kind's fields, and nothing else.
//!
//! ```json
//! {"kind": "group", "name": "paid", "side": "upper"}
//! {"kind": "bound", "asset": "search", "side": "lower"}
//! {"kind": "budget"}
//! ```

use super::{Constraint, Side};
use crate::serde_support::object;
use serde::de::Error;
use serde::{Deserialize, Deserializer};

/// A constraint's kind, as its `kind` names it.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    Budget,
    Bound,
    Group,
    TargetReturn,
    TargetVolatility,
    Turnover,
}

/// Every kind's fields at once, so that one a kind doesn't have is seen, and refused. Read
/// through the derive on `Constraint` itself, a kind without fields would take any, and an
/// array would read as an object, its kind first.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fields {
    kind: Kind,
    #[serde(default)]
    asset: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    side: Option<Side>,
}

impl<'de> Deserialize<'de> for Constraint {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let Fields {
            kind,
            asset,
            name,
            side,
        } = object(deserializer)?;
        let alone = |constraint: Constraint, kind: &str| match (&asset, &name, &side) {
            (None, None, None) => Ok(constraint),
            _ => Err(D::Error::custom(format!(
                "a `{kind}` constraint has no fields but its kind"
            ))),
        };
        match kind {
            Kind::Budget => alone(Constraint::Budget, "budget"),
            Kind::TargetReturn => alone(Constraint::TargetReturn, "target_return"),
            Kind::TargetVolatility => alone(Constraint::TargetVolatility, "target_volatility"),
            Kind::Turnover => alone(Constraint::Turnover, "turnover"),
            Kind::Bound => match (asset, name, side) {
                (Some(asset), None, Some(side)) => Ok(Constraint::Bound { asset, side }),
                _ => Err(D::Error::custom(
                    "a `bound` constraint has an `asset` and a `side`, and no `name`",
                )),
            },
            Kind::Group => match (asset, name, side) {
                (None, Some(name), Some(side)) => Ok(Constraint::Group { name, side }),
                _ => Err(D::Error::custom(
                    "a `group` constraint has a `name` and a `side`, and no `asset`",
                )),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    #[test]
    fn a_constraint_is_its_kind_and_its_fields() {
        for (constraint, json) in [
            (Constraint::Budget, json!({"kind": "budget"})),
            (
                Constraint::lower("search"),
                json!({"kind": "bound", "asset": "search", "side": "lower"}),
            ),
            (
                Constraint::group_upper("paid"),
                json!({"kind": "group", "name": "paid", "side": "upper"}),
            ),
            (Constraint::TargetReturn, json!({"kind": "target_return"})),
            (
                Constraint::TargetVolatility,
                json!({"kind": "target_volatility"}),
            ),
            (Constraint::Turnover, json!({"kind": "turnover"})),
        ] {
            assert_eq!(serde_json::to_value(&constraint).unwrap(), json);
            let text = serde_json::to_string(&constraint).unwrap();
            assert_eq!(
                serde_json::from_str::<Constraint>(&text).unwrap(),
                constraint
            );
        }
        assert_eq!(serde_json::to_value(Side::Lower).unwrap(), json!("lower"));
        assert_eq!(
            serde_json::from_value::<Side>(json!("upper")).unwrap(),
            Side::Upper
        );
    }

    #[test]
    fn anything_but_a_kinds_own_object_is_rejected() {
        let read = |json: serde_json::Value| serde_json::from_value::<Constraint>(json);
        // No kind, an unknown one, and a field no kind has.
        for json in [
            json!({}),
            json!({"kind": "leverage"}),
            json!({"kind": "group", "name": "paid", "side": "upper", "members": []}),
            json!({"kind": "bound", "asset": "search", "side": "middle"}),
        ] {
            assert!(read(json.clone()).is_err(), "{json}");
        }
        // A field missing, or one of another kind, says which fields the kind has.
        for (json, message) in [
            (
                json!({"kind": "group", "name": "paid"}),
                "a `group` constraint has a `name` and a `side`, and no `asset`",
            ),
            (
                json!({"kind": "group", "name": "paid", "side": "upper", "asset": "search"}),
                "a `group` constraint has a `name` and a `side`, and no `asset`",
            ),
            (
                json!({"kind": "bound", "name": "search", "side": "upper"}),
                "a `bound` constraint has an `asset` and a `side`, and no `name`",
            ),
            (
                json!({"kind": "budget", "side": "upper"}),
                "a `budget` constraint has no fields but its kind",
            ),
            (
                json!({"kind": "turnover", "name": "cap"}),
                "a `turnover` constraint has no fields but its kind",
            ),
            (
                json!({"kind": "target_return", "asset": "search"}),
                "a `target_return` constraint has no fields but its kind",
            ),
            (
                json!({"kind": "target_volatility", "side": "lower"}),
                "a `target_volatility` constraint has no fields but its kind",
            ),
        ] {
            let error = read(json.clone()).unwrap_err().to_string();
            assert_eq!(error, message, "{json}");
        }
        // An array with the kind first, which the derive alone would read, and a bare kind.
        for json in [
            json!(["budget"]),
            json!(["group", "paid", "upper"]),
            json!("budget"),
        ] {
            assert!(read(json.clone()).is_err(), "{json}");
        }
        // A field of null is one left out, as for every setting.
        assert_eq!(
            read(json!({"kind": "budget", "asset": null})).unwrap(),
            Constraint::Budget
        );
    }
}
