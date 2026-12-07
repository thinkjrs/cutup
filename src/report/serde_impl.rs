//! `Serialize` and `Deserialize` for a [`Report`] and its parts. A report is an object of its
//! getters, with what's `None` left out:
//!
//! ```json
//! {
//!   "weights": {"A": 0.5, "B": 0.3, "C": 0.2},
//!   "status": "optimal",
//!   "objective": {"kind": "variance", "value": 0.000125},
//!   "iterations": {"total": 10, "active_set": 5, "simplex": 2, "newton": 3},
//!   "kkt": {"primal": 1e-17, "stationarity": 2e-16, "dual": 4e-17, "complementarity": 3e-18},
//!   "binding": [
//!     {"constraint": {"kind": "group", "name": "paid", "side": "upper"}, "shadow_price": 2.1e-5}
//!   ],
//!   "warnings": [{"kind": "too_few_periods", "periods": 5, "assets": 7}, {"kind": "not_unique"}]
//! }
//! ```
//!
//! Every number is finite: one that isn't can't be written, since JSON would hold it as a
//! `null` that doesn't read back. Each part is written through the fields it's read through,
//! so that it reads back from whatever format wrote it, and is read from an object alone, with
//! an unknown key an error.

use super::{Binding, Iterations, Kkt, Objective, Report, Status, Warning};
use crate::serde_support::{finite, object};
use crate::{Constraint, Weights};
use serde::de::Error;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Serialize, Deserialize)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(rename = "Report"))]
#[serde(deny_unknown_fields)]
pub(super) struct Wire {
    weights: Weights,
    status: Status,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts-rs", ts(optional))]
    objective: Option<Objective>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts-rs", ts(optional))]
    iterations: Option<Iterations>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts-rs", ts(optional))]
    kkt: Option<Kkt>,
    binding: Vec<Binding>,
    warnings: Vec<Warning>,
}

impl Serialize for Report {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Wire {
            weights: self.weights.clone(),
            status: self.status,
            objective: self.objective,
            iterations: self.iterations,
            kkt: self.kkt,
            binding: self.binding.clone(),
            warnings: self.warnings.clone(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Report {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire: Wire = object(deserializer)?;
        Ok(Report {
            weights: wire.weights,
            status: wire.status,
            objective: wire.objective,
            iterations: wire.iterations,
            kkt: wire.kkt,
            binding: wire.binding,
            warnings: wire.warnings,
        })
    }
}

/// The steps as they're written: each solver's, and their total beside them.
#[derive(Serialize, Deserialize)]
#[cfg_attr(feature = "ts-rs", derive(ts_rs::TS), ts(rename = "Iterations"))]
#[serde(deny_unknown_fields)]
pub(super) struct IterationsWire {
    #[cfg_attr(feature = "ts-rs", ts(type = "number"))]
    total: u64,
    #[cfg_attr(feature = "ts-rs", ts(type = "number"))]
    active_set: u64,
    #[cfg_attr(feature = "ts-rs", ts(type = "number"))]
    simplex: u64,
    #[cfg_attr(feature = "ts-rs", ts(type = "number"))]
    newton: u64,
}

impl Serialize for Iterations {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        IterationsWire {
            total: self.total(),
            active_set: self.active_set,
            simplex: self.simplex,
            newton: self.newton,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Iterations {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire: IterationsWire = object(deserializer)?;
        let iterations = Iterations {
            active_set: wire.active_set,
            simplex: wire.simplex,
            newton: wire.newton,
        };
        // The total is the solvers' sum, so one that isn't was written by something else.
        if wire.total != iterations.total() {
            return Err(D::Error::custom(format!(
                "`total` is {}, where the solvers' steps sum to {}",
                wire.total,
                iterations.total()
            )));
        }
        Ok(iterations)
    }
}

/// What an [`Objective`] is of, as its `kind` names it.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ObjectiveKind {
    Variance,
    Utility,
    ExpectedReturn,
    SharpeRatio,
    DiversificationRatio,
    Cvar,
    Mad,
    Cdar,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObjectiveFields {
    kind: ObjectiveKind,
    value: f64,
}

impl Serialize for Objective {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let value = self.value();
        finite(&[("value", Some(value))])?;
        let kind = match self {
            Objective::Variance(_) => ObjectiveKind::Variance,
            Objective::Utility(_) => ObjectiveKind::Utility,
            Objective::ExpectedReturn(_) => ObjectiveKind::ExpectedReturn,
            Objective::SharpeRatio(_) => ObjectiveKind::SharpeRatio,
            Objective::DiversificationRatio(_) => ObjectiveKind::DiversificationRatio,
            Objective::Cvar(_) => ObjectiveKind::Cvar,
            Objective::Mad(_) => ObjectiveKind::Mad,
            Objective::Cdar(_) => ObjectiveKind::Cdar,
        };
        ObjectiveFields { kind, value }.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Objective {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let ObjectiveFields { kind, value } = object(deserializer)?;
        Ok(match kind {
            ObjectiveKind::Variance => Objective::Variance(value),
            ObjectiveKind::Utility => Objective::Utility(value),
            ObjectiveKind::ExpectedReturn => Objective::ExpectedReturn(value),
            ObjectiveKind::SharpeRatio => Objective::SharpeRatio(value),
            ObjectiveKind::DiversificationRatio => Objective::DiversificationRatio(value),
            ObjectiveKind::Cvar => Objective::Cvar(value),
            ObjectiveKind::Mad => Objective::Mad(value),
            ObjectiveKind::Cdar => Objective::Cdar(value),
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct KktFields {
    primal: f64,
    stationarity: f64,
    dual: f64,
    complementarity: f64,
}

impl Serialize for Kkt {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        finite(&[
            ("primal", Some(self.primal)),
            ("stationarity", Some(self.stationarity)),
            ("dual", Some(self.dual)),
            ("complementarity", Some(self.complementarity)),
        ])?;
        KktFields {
            primal: self.primal,
            stationarity: self.stationarity,
            dual: self.dual,
            complementarity: self.complementarity,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Kkt {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let fields: KktFields = object(deserializer)?;
        Ok(Kkt {
            primal: fields.primal,
            stationarity: fields.stationarity,
            dual: fields.dual,
            complementarity: fields.complementarity,
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BindingFields {
    constraint: Constraint,
    shadow_price: f64,
}

impl Serialize for Binding {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        finite(&[("shadow_price", Some(self.shadow_price))])?;
        BindingFields {
            constraint: self.constraint.clone(),
            shadow_price: self.shadow_price,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Binding {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let fields: BindingFields = object(deserializer)?;
        Ok(Binding {
            constraint: fields.constraint,
            shadow_price: fields.shadow_price,
        })
    }
}

/// A [`Warning`]'s kind, as its `kind` names it.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum WarningKind {
    TooFewPeriods,
    NotUnique,
}

/// Every kind's fields at once, as a constraint's are read, so that one a kind doesn't have
/// is seen, and refused.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WarningFields {
    kind: WarningKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    periods: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    assets: Option<usize>,
}

impl Serialize for Warning {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match *self {
            Warning::TooFewPeriods { periods, assets } => WarningFields {
                kind: WarningKind::TooFewPeriods,
                periods: Some(periods),
                assets: Some(assets),
            },
            Warning::NotUnique => WarningFields {
                kind: WarningKind::NotUnique,
                periods: None,
                assets: None,
            },
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Warning {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let WarningFields {
            kind,
            periods,
            assets,
        } = object(deserializer)?;
        match (kind, periods, assets) {
            (WarningKind::TooFewPeriods, Some(periods), Some(assets)) => {
                Ok(Warning::TooFewPeriods { periods, assets })
            }
            (WarningKind::TooFewPeriods, ..) => Err(D::Error::custom(
                "a `too_few_periods` warning has its `periods` and its `assets`",
            )),
            (WarningKind::NotUnique, None, None) => Ok(Warning::NotUnique),
            (WarningKind::NotUnique, ..) => Err(D::Error::custom(
                "a `not_unique` warning has no fields but its kind",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::full;
    use super::*;
    use crate::serde_support::spelled::Spelled;
    use crate::{EqualWeight, Returns};
    use serde_json::json;
    #[cfg(target_arch = "wasm32")]
    use wasm_bindgen_test::wasm_bindgen_test as test;

    fn round_trip<T>(value: &T, json: serde_json::Value)
    where
        T: Serialize + for<'de> Deserialize<'de> + PartialEq + std::fmt::Debug,
    {
        assert_eq!(serde_json::to_value(value).unwrap(), json);
        let text = serde_json::to_string(value).unwrap();
        assert_eq!(&serde_json::from_str::<T>(&text).unwrap(), value);
    }

    #[test]
    fn a_report_is_an_object_of_its_getters() {
        round_trip(
            &full(),
            json!({
                "weights": {"A": 0.5, "B": 0.3, "C": 0.2},
                "status": "optimal",
                "objective": {"kind": "variance", "value": 1.25e-4},
                "iterations": {"total": 10, "active_set": 5, "simplex": 2, "newton": 3},
                "kkt": {
                    "primal": 1e-17,
                    "stationarity": 2e-16,
                    "dual": 4e-17,
                    "complementarity": 3e-18
                },
                "binding": [
                    {"constraint": {"kind": "budget"}, "shadow_price": -2.5e-4},
                    {
                        "constraint": {"kind": "group", "name": "paid", "side": "upper"},
                        "shadow_price": 2.1e-5
                    }
                ],
                "warnings": [
                    {"kind": "too_few_periods", "periods": 5, "assets": 7},
                    {"kind": "not_unique"}
                ]
            }),
        );
    }

    #[test]
    fn what_a_report_doesnt_have_is_left_out() {
        let data = Returns::new(&[[0.01, 0.03], [0.02, 0.01]])
            .unwrap()
            .labeled(["A", "B"])
            .unwrap();
        // A rule's report: no objective, iterations or residuals, and nothing binding.
        round_trip(
            &data.run(&EqualWeight).report().unwrap(),
            json!({
                "weights": {"A": 0.5, "B": 0.5},
                "status": "rule",
                "binding": [],
                "warnings": []
            }),
        );
    }

    #[test]
    fn each_status_and_objective_is_its_name_in_snake_case() {
        for (status, name) in [
            (Status::Optimal, "optimal"),
            (Status::Inexact, "inexact"),
            (Status::Converged, "converged"),
            (Status::Rule, "rule"),
            (Status::Uncertified, "uncertified"),
        ] {
            round_trip(&status, json!(name));
        }
        for (objective, kind) in [
            (Objective::Variance(1.5), "variance"),
            (Objective::Utility(1.5), "utility"),
            (Objective::ExpectedReturn(1.5), "expected_return"),
            (Objective::SharpeRatio(1.5), "sharpe_ratio"),
            (
                Objective::DiversificationRatio(1.5),
                "diversification_ratio",
            ),
            (Objective::Cvar(1.5), "cvar"),
            (Objective::Mad(1.5), "mad"),
            (Objective::Cdar(1.5), "cdar"),
        ] {
            round_trip(&objective, json!({"kind": kind, "value": 1.5}));
        }
    }

    #[test]
    fn each_part_is_written_as_what_reads_it() {
        // A kind as a variant and a field one kind alone has as `Some`, which is what each
        // part's reader asks for: the same JSON as a string and the field alone, and all a
        // format that tells them apart reads back.
        assert_eq!(
            Objective::SharpeRatio(1.5).serialize(Spelled).unwrap(),
            "(kind: sharpe_ratio, value: 1.5)"
        );
        let too_few = Warning::TooFewPeriods {
            periods: 5,
            assets: 7,
        };
        assert_eq!(
            too_few.serialize(Spelled).unwrap(),
            "(kind: too_few_periods, periods: Some(5), assets: Some(7))"
        );
        assert_eq!(
            Warning::NotUnique.serialize(Spelled).unwrap(),
            "(kind: not_unique)"
        );
        assert_eq!(Status::Inexact.serialize(Spelled).unwrap(), "inexact");
        // The steps, the residuals and a binding constraint are their fields.
        let steps = Iterations {
            active_set: 5,
            simplex: 2,
            newton: 3,
        };
        assert_eq!(
            steps.serialize(Spelled).unwrap(),
            "(total: 10, active_set: 5, simplex: 2, newton: 3)"
        );
        assert_eq!(
            full().kkt.unwrap().serialize(Spelled).unwrap(),
            "(primal: 1e-17, stationarity: 2e-16, dual: 4e-17, complementarity: 3e-18)"
        );
        assert_eq!(
            full().binding[1].serialize(Spelled).unwrap(),
            concat!(
                r#"(constraint: (kind: group, name: Some("paid"), side: Some(upper)), "#,
                "shadow_price: 2.1e-5)"
            )
        );
    }

    #[test]
    fn a_number_that_isnt_finite_isnt_written() {
        let refused = |report: &Report, key: &str| {
            let error = serde_json::to_string(report).unwrap_err().to_string();
            assert!(error.contains(&format!("`{key}`")), "{error}");
        };
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut report = full();
            report.objective = Some(Objective::Utility(bad));
            refused(&report, "value");

            let mut report = full();
            report.binding[1].shadow_price = bad;
            refused(&report, "shadow_price");

            for (which, key) in ["primal", "stationarity", "dual", "complementarity"]
                .into_iter()
                .enumerate()
            {
                let mut report = full();
                let kkt = report.kkt.as_mut().unwrap();
                *[
                    &mut kkt.primal,
                    &mut kkt.stationarity,
                    &mut kkt.dual,
                    &mut kkt.complementarity,
                ][which] = bad;
                refused(&report, key);
            }
        }
    }

    #[test]
    fn a_report_reads_from_its_own_object_alone() {
        let whole = serde_json::to_value(full()).unwrap();
        let read = |json: serde_json::Value| serde_json::from_value::<Report>(json);
        assert!(read(whole.clone()).is_ok());
        // A key that isn't a getter's, at the top and in each part.
        let with = |path: &[&str], key: &str| {
            let mut json = whole.clone();
            let mut part = &mut json;
            for step in path {
                part = match step.parse::<usize>() {
                    Ok(index) => &mut part[index],
                    Err(_) => &mut part[*step],
                };
            }
            part[key] = json!(1);
            json
        };
        for path in [
            &[][..],
            &["objective"],
            &["iterations"],
            &["kkt"],
            &["binding", "0"],
            &["warnings", "0"],
            &["warnings", "1"],
        ] {
            let error = read(with(path, "extra")).unwrap_err().to_string();
            assert!(error.contains("unknown field `extra`"), "{path:?}: {error}");
        }
        // What a report always has, left out.
        for key in ["weights", "status", "binding", "warnings"] {
            let mut json = whole.clone();
            json.as_object_mut().unwrap().remove(key);
            let error = read(json).unwrap_err().to_string();
            assert!(error.contains(&format!("missing field `{key}`")), "{error}");
        }
        // An array in place of the object, for the report and for a part of it.
        assert!(read(json!([{"A": 1.0}, "rule", [], []])).is_err());
        let mut json = whole.clone();
        json["objective"] = json!(["variance", 1.25e-4]);
        assert!(read(json).is_err());
        let mut json = whole.clone();
        json["kkt"] = json!([0.0, 0.0, 0.0, 0.0]);
        assert!(read(json).is_err());
    }

    #[test]
    fn a_part_that_doesnt_fit_its_kind_is_refused() {
        let error = |json: serde_json::Value| {
            serde_json::from_value::<Warning>(json)
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            error(json!({"kind": "too_few_periods", "periods": 5})),
            "a `too_few_periods` warning has its `periods` and its `assets`"
        );
        assert_eq!(
            error(json!({"kind": "too_few_periods", "assets": 7})),
            "a `too_few_periods` warning has its `periods` and its `assets`"
        );
        assert_eq!(
            error(json!({"kind": "not_unique", "periods": 5})),
            "a `not_unique` warning has no fields but its kind"
        );
        assert_eq!(
            error(json!({"kind": "not_unique", "assets": 7})),
            "a `not_unique` warning has no fields but its kind"
        );
        assert!(serde_json::from_value::<Warning>(json!({"kind": "late"})).is_err());
        assert!(
            serde_json::from_value::<Objective>(json!({"kind": "skew", "value": 1.0})).is_err()
        );
        assert!(serde_json::from_value::<Objective>(json!({"kind": "variance"})).is_err());
        assert!(serde_json::from_value::<Status>(json!("stalled")).is_err());
        // A total that isn't the solvers' steps together.
        let steps = json!({"total": 9, "active_set": 5, "simplex": 2, "newton": 3});
        assert_eq!(
            serde_json::from_value::<Iterations>(steps)
                .unwrap_err()
                .to_string(),
            "`total` is 9, where the solvers' steps sum to 10"
        );
        // And counts so large that their sum would overflow read back, with the total they
        // were written with.
        let most = Iterations {
            active_set: u64::MAX,
            simplex: 1,
            newton: 0,
        };
        round_trip(
            &most,
            json!({"total": u64::MAX, "active_set": u64::MAX, "simplex": 1, "newton": 0}),
        );
    }
}
