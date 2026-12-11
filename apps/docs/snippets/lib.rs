//! The site's pages, as documentation, so that `cargo test` runs their Rust snippets. See
//! `build.rs`.
//!
//! The pages are MDX, not rustdoc's Markdown, so its lints on links and HTML don't apply.
#![allow(rustdoc::all)]

include!(concat!(env!("OUT_DIR"), "/pages.rs"));
