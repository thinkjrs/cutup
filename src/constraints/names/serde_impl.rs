//! `Serialize` and `Deserialize` for [`Constraint`]: an object with a `kind` in snake case and
//! that kind's fields, and nothing else.
//!
//! ```json
//! {"kind": "group", "name": "paid", "side": "upper"}
//! {"kind": "bound", "asset": "search", "side": "lower"}
//! {"kind": "budget"}
//! ```

use super::{Constraint, Side};
use crate::serde_support::object;
use serde::de::Error;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A constraint's kind, as its `kind` names it.
#[derive(Serialize, Deserialize)]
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
/// through a derive on `Constraint` itself, a kind without fields would take any, and an
/// array would read as an object, its kind first.
///
/// A constraint is written through it too, so that it reads back from whatever wrote it. A
/// derive on `Constraint` writes its kind as a string and each field as it is, and this reads
/// the kind as a variant and each field as an `Option`: the same in JSON, but not in a format
/// that tells them apart, such as RON, which spells out `Some`.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Fields {
    kind: Kind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    asset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    side: Option<Side>,
}

impl Serialize for Constraint {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let alone = |kind| Fields {
            kind,
            asset: None,
            name: None,
            side: None,
        };
        match self {
            Constraint::Budget => alone(Kind::Budget),
            Constraint::Bound { asset, side } => Fields {
                asset: Some(asset.clone()),
                side: Some(*side),
                ..alone(Kind::Bound)
            },
            Constraint::Group { name, side } => Fields {
                name: Some(name.clone()),
                side: Some(*side),
                ..alone(Kind::Group)
            },
            Constraint::TargetReturn => alone(Kind::TargetReturn),
            Constraint::TargetVolatility => alone(Kind::TargetVolatility),
            Constraint::Turnover => alone(Kind::Turnover),
        }
        .serialize(serializer)
    }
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
    use serde::ser::{self, Impossible, SerializeStruct};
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
            // Its kind first, then its fields, with none it doesn't have.
            let text = serde_json::to_string(&constraint).unwrap();
            assert!(text.starts_with(r#"{"kind":""#), "{text}");
            assert!(!text.contains("null"), "{text}");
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

    /// A format that tells a variant from a string, and `Some` from what it holds, as RON does:
    /// it writes each as text that says which it was handed.
    struct Spelled;

    /// What [`Spelled`] has no use for, which is everything a constraint isn't written as.
    type Refused = Impossible<String, serde::de::value::Error>;

    macro_rules! refused {
        ($($method:ident($($argument:ty),*) -> $ok:ty,)*) => {$(
            fn $method(self, $(_: $argument),*) -> Result<$ok, Self::Error> {
                Err(ser::Error::custom(stringify!($method)))
            }
        )*};
    }

    impl Serializer for Spelled {
        type Ok = String;
        type Error = serde::de::value::Error;
        type SerializeSeq = Refused;
        type SerializeTuple = Refused;
        type SerializeTupleStruct = Refused;
        type SerializeTupleVariant = Refused;
        type SerializeMap = Refused;
        type SerializeStruct = Record;
        type SerializeStructVariant = Refused;

        fn serialize_str(self, text: &str) -> Result<String, Self::Error> {
            Ok(format!("{text:?}"))
        }

        fn serialize_some<T: ?Sized + Serialize>(self, held: &T) -> Result<String, Self::Error> {
            Ok(format!("Some({})", held.serialize(Spelled)?))
        }

        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            variant: &'static str,
        ) -> Result<String, Self::Error> {
            Ok(variant.to_owned())
        }

        fn serialize_struct(self, _: &'static str, _: usize) -> Result<Record, Self::Error> {
            Ok(Record(Vec::new()))
        }

        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            name: &'static str,
            _: &T,
        ) -> Result<String, Self::Error> {
            Err(ser::Error::custom(name))
        }

        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            name: &'static str,
            _: u32,
            _: &'static str,
            _: &T,
        ) -> Result<String, Self::Error> {
            Err(ser::Error::custom(name))
        }

        refused! {
            serialize_bool(bool) -> String,
            serialize_i8(i8) -> String,
            serialize_i16(i16) -> String,
            serialize_i32(i32) -> String,
            serialize_i64(i64) -> String,
            serialize_u8(u8) -> String,
            serialize_u16(u16) -> String,
            serialize_u32(u32) -> String,
            serialize_u64(u64) -> String,
            serialize_f32(f32) -> String,
            serialize_f64(f64) -> String,
            serialize_char(char) -> String,
            serialize_bytes(&[u8]) -> String,
            serialize_none() -> String,
            serialize_unit() -> String,
            serialize_unit_struct(&'static str) -> String,
            serialize_seq(Option<usize>) -> Refused,
            serialize_tuple(usize) -> Refused,
            serialize_tuple_struct(&'static str, usize) -> Refused,
            serialize_tuple_variant(&'static str, u32, &'static str, usize) -> Refused,
            serialize_map(Option<usize>) -> Refused,
            serialize_struct_variant(&'static str, u32, &'static str, usize) -> Refused,
        }
    }

    /// A struct's fields as [`Spelled`] writes them, in the order they're handed over.
    struct Record(Vec<String>);

    impl SerializeStruct for Record {
        type Ok = String;
        type Error = serde::de::value::Error;

        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), Self::Error> {
            self.0.push(format!("{key}: {}", value.serialize(Spelled)?));
            Ok(())
        }

        fn end(self) -> Result<String, Self::Error> {
            Ok(format!("({})", self.0.join(", ")))
        }
    }

    #[test]
    fn a_constraint_is_written_as_what_reads_it() {
        // Its kind as a variant and each field it has as `Some`, which is what its reader asks
        // for. Written as a string and as the field alone, as a derive on `Constraint` writes
        // them, they're the same JSON, and nothing a format that tells them apart reads back.
        for (constraint, written) in [
            (Constraint::Budget, "(kind: budget)"),
            (
                Constraint::lower("search"),
                r#"(kind: bound, asset: Some("search"), side: Some(lower))"#,
            ),
            (
                Constraint::group_upper("paid"),
                r#"(kind: group, name: Some("paid"), side: Some(upper))"#,
            ),
            (Constraint::TargetReturn, "(kind: target_return)"),
            (Constraint::TargetVolatility, "(kind: target_volatility)"),
            (Constraint::Turnover, "(kind: turnover)"),
        ] {
            assert_eq!(constraint.serialize(Spelled).unwrap(), written);
        }
    }

    #[test]
    fn a_constraint_reads_from_its_kinds_own_fields_alone() {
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
