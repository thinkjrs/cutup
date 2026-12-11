//! Writes one item per page under `content/docs`, each with the page as its documentation, so
//! that rustdoc runs every Rust code block in it as a doctest. A page added later is picked up
//! without listing it anywhere. Also fails on a page whose `Cargo.toml` lines name another
//! version of cutup than the crate's.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::{env, fs};

fn main() {
    let content = Path::new(env!("CARGO_MANIFEST_DIR")).join("../content/docs");
    let content = content.canonicalize().expect("the pages' directory");
    println!("cargo:rerun-if-changed={}", content.display());

    let mut pages = Vec::new();
    collect(&content, &mut pages);
    pages.sort();
    assert!(!pages.is_empty(), "no pages under {}", content.display());

    // The crate's version, which a page's `Cargo.toml` lines have to name: a release changes
    // it, and nothing else says that a page still shows the last one.
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../Cargo.toml");
    println!("cargo:rerun-if-changed={}", manifest.display());
    let manifest = fs::read_to_string(&manifest).expect("reading the crate's Cargo.toml");
    let version = manifest
        .lines()
        .find_map(|line| line.strip_prefix("version = \"")?.strip_suffix('"'))
        .expect("the crate's version");

    let mut items = String::new();
    for (index, page) in pages.iter().enumerate() {
        println!("cargo:rerun-if-changed={}", page.display());
        let text = fs::read_to_string(page).expect("reading a page");
        for (number, line) in text.lines().enumerate() {
            if let Some(named) = named_version(line) {
                assert!(
                    named == version,
                    "{}:{}: names cutup {named}, and the crate is {version}",
                    page.display(),
                    number + 1
                );
            }
        }
        // The name is the page's path, so a failing doctest says which page it's in.
        let name: String = page
            .strip_prefix(&content)
            .expect("a page under the directory")
            .with_extension("")
            .to_string_lossy()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        writeln!(
            items,
            "#[doc = include_str!({:?})]\npub mod page_{index}_{name} {{}}",
            page.display().to_string()
        )
        .expect("writing to a string");
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR")).join("pages.rs");
    fs::write(out, items).expect("writing the pages' items");
}

/// The cutup version a line of a `Cargo.toml` asks for, as `cutup = "1.2.3"` and
/// `cutup = { version = "1.2.3", features = ["serde"] }` do.
fn named_version(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("cutup = ")?;
    let rest = rest.strip_prefix("{ version = ").unwrap_or(rest);
    rest.strip_prefix('"')?.split('"').next()
}

/// Every `.mdx` file under `dir`, into `pages`.
fn collect(dir: &Path, pages: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("reading the pages' directory") {
        let path = entry.expect("a directory entry").path();
        if path.is_dir() {
            collect(&path, pages);
        } else if path.extension().is_some_and(|extension| extension == "mdx") {
            pages.push(path);
        }
    }
}
