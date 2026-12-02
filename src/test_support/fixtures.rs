//! The reference datasets in `tests/fixtures/datasets.json`, from `reference/inputs.py`, and
//! the helpers that read numbers out of the fixtures' JSON.

use nalgebra::DMatrix;
use serde_json::Value;

/// `tests/fixtures/datasets.json`: each dataset by name, with its `kind`, `"prices"` or
/// `"returns"`, and its `data`, an array of rows.
pub const DATASETS: &str = include_str!("../../tests/fixtures/datasets.json");

/// What a dataset's rows hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Prices.
    Prices,
    /// Simple returns.
    Returns,
}

/// A reference dataset.
#[derive(Debug, Clone)]
pub struct Dataset {
    /// Its name in the file.
    pub name: String,
    /// What its rows hold.
    pub kind: Kind,
    /// One row per period, with a value for each asset.
    pub rows: Vec<Vec<f64>>,
}

impl Dataset {
    /// Its simple returns: its rows, or from prices, each period's over the one before, less 1.
    pub fn returns(&self) -> Vec<Vec<f64>> {
        match self.kind {
            Kind::Returns => self.rows.clone(),
            Kind::Prices => self
                .rows
                .windows(2)
                .map(|pair| {
                    pair[1]
                        .iter()
                        .zip(&pair[0])
                        .map(|(now, before)| now / before - 1.0)
                        .collect()
                })
                .collect(),
        }
    }
}

/// The reference datasets, by name.
///
/// # Panics
///
/// If [`DATASETS`] isn't an object of datasets with a known kind and rows of numbers.
pub fn datasets() -> Vec<Dataset> {
    let parsed: Value = serde_json::from_str(DATASETS).expect("datasets.json is valid JSON");
    let datasets = parsed.as_object().expect("datasets.json is an object");
    datasets
        .iter()
        .map(|(name, dataset)| {
            let kind = match dataset["kind"].as_str() {
                Some("prices") => Kind::Prices,
                Some("returns") => Kind::Returns,
                other => panic!("dataset {name} has an unknown kind {other:?}"),
            };
            Dataset {
                name: name.clone(),
                kind,
                rows: rows(&dataset["data"]),
            }
        })
        .collect()
}

/// A JSON array of numbers.
///
/// # Panics
///
/// If `values` isn't one.
pub fn floats(values: &Value) -> Vec<f64> {
    values
        .as_array()
        .expect("expected an array of numbers")
        .iter()
        .map(|v| v.as_f64().expect("expected a number"))
        .collect()
}

/// A JSON array of rows of numbers.
///
/// # Panics
///
/// If `rows` isn't one.
pub fn rows(rows: &Value) -> Vec<Vec<f64>> {
    rows.as_array()
        .expect("data is an array of rows")
        .iter()
        .map(floats)
        .collect()
}

/// Rows of equal length as a matrix.
pub fn matrix(rows: &[Vec<f64>]) -> DMatrix<f64> {
    DMatrix::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}
