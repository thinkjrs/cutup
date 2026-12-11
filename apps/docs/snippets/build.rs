//! Writes one item per page under `content/docs`, each with the page as its documentation, so
//! that rustdoc runs every Rust code block in it as a doctest. A page added later is picked up
//! without listing it anywhere.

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

    let mut items = String::new();
    for (index, page) in pages.iter().enumerate() {
        println!("cargo:rerun-if-changed={}", page.display());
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
