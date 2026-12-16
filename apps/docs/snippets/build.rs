//! Writes one item per page under `content/docs`, each with the page as its documentation, so
//! that rustdoc runs every Rust code block in it as a doctest. A page added later is picked up
//! without listing it anywhere. Also fails on a page that names another version of cutup than
//! the crate's, in a `Cargo.toml` line or in a sentence that quotes one.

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

    example_pages(&content);

    let mut items = String::new();
    for (index, page) in pages.iter().enumerate() {
        println!("cargo:rerun-if-changed={}", page.display());
        let text = fs::read_to_string(page).expect("reading a page");
        for (number, line) in text.lines().enumerate() {
            for named in named_versions(line) {
                assert!(
                    names(named, version),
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

/// Fails on a program in the repository's `examples/` that the site doesn't show: one with no
/// page under `content/docs/examples`, a page that doesn't include it, or one left out of the
/// section's index or its sidebar. The other way round is the site's own build, which fails
/// on a page that includes a file that isn't there.
fn example_pages(content: &Path) {
    let programs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    println!("cargo:rerun-if-changed={}", programs.display());
    let section = content.join("examples");
    let read = |file: &str| {
        let path = section.join(file);
        fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    };
    let (index, sidebar) = (read("index.mdx"), read("meta.json"));

    let mut shown = 0;
    for entry in fs::read_dir(&programs).expect("reading the examples' directory") {
        let path = entry.expect("a directory entry").path();
        if path.extension().is_none_or(|extension| extension != "rs") {
            continue;
        }
        let name = path.file_stem().expect("a file's name").to_string_lossy();
        let page = section.join(format!("{name}.mdx"));
        let text = fs::read_to_string(&page)
            .unwrap_or_else(|_| panic!("examples/{name}.rs has no page at {}", page.display()));
        assert!(
            text.contains(&format!(">../../../../../examples/{name}.rs</include>")),
            "{} doesn't include examples/{name}.rs",
            page.display()
        );
        assert!(
            index.contains(&format!("](/docs/examples/{name})")),
            "examples/index.mdx has no link to /docs/examples/{name}"
        );
        assert!(
            sidebar.contains(&format!("\"{name}\"")),
            "examples/meta.json doesn't list {name}"
        );
        shown += 1;
    }
    assert!(shown > 0, "no programs in {}", programs.display());
}

/// The cutup versions a line asks for, as `cutup = "1.2.3"` and
/// `cutup = { version = "1.2.3", features = ["serde"] }` do: on a `Cargo.toml` line of their
/// own or quoted in a sentence, and with `version` anywhere among the table's keys.
fn named_versions(line: &str) -> impl Iterator<Item = &str> {
    line.split("cutup = ").skip(1).filter_map(|rest| {
        let rest = match rest.strip_prefix('"') {
            Some(version) => version,
            None => {
                let table = rest.strip_prefix('{')?.split('}').next()?;
                table.split_once("version = \"")?.1
            }
        };
        rest.split('"').next()
    })
}

/// Whether what a page asks for is the crate's version: the version itself, or `~1.2` for
/// its minor, as a line that pins one writes it.
fn names(named: &str, version: &str) -> bool {
    match named.strip_prefix('~') {
        Some(minor) => version
            .strip_prefix(minor)
            .is_some_and(|patch| patch.starts_with('.')),
        None => named == version,
    }
}

/// Every `.md` and `.mdx` file under `dir`, into `pages`: the site serves both.
fn collect(dir: &Path, pages: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("reading the pages' directory") {
        let path = entry.expect("a directory entry").path();
        if path.is_dir() {
            collect(&path, pages);
        } else if path
            .extension()
            .is_some_and(|extension| extension == "md" || extension == "mdx")
        {
            pages.push(path);
        }
    }
}
