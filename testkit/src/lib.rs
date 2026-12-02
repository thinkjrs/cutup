//! Generators and fixture loaders shared by cutup's tests and benchmarks.
//!
//! - [`random`]: SplitMix64, for random problems that are the same on every run and every
//!   target, and the factor model the unit tests draw returns from.
//! - [`fixtures`]: the reference datasets, and the helpers that read numbers out of the
//!   fixtures' JSON.
//!
//! Both are the unit tests' own modules, from `src/test_support/`, which don't depend on cutup.
//! They live there because cutup's package ships `src` and drops a path dependency, so the unit
//! tests build from it. This crate gives the integration tests and the benchmarks the same code.

#![warn(missing_docs)]

#[path = "../../src/test_support/fixtures.rs"]
pub mod fixtures;
#[path = "../../src/test_support/random.rs"]
pub mod random;
