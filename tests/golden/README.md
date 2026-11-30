# The golden corpus

`tests/golden.rs` runs every method, with each family of its settings, on every dataset in
`tests/fixtures/datasets.json`. It runs the expected-return estimates, Black-Litterman, the
frontier, rolling windows, the statistics, log returns, labels and `clean` the same way. Each
result is recorded here, bit for bit:

```text
two_asset/min_variance ok 3fd0b6c870298aa5 3fe7a49bc7eb3aae
orthogonal3/min_variance/caps_too_low err InfeasibleBounds { lower_sum: 0.0, upper_sum: 0.30000000000000004 }
```

A line is a case's name, then `ok` and the bits of each number it returned in hex, or `err` and
the error. An `ok` with no numbers is a `None`.

The reference tests check results against other implementations, to a tolerance. This checks
that results don't move at all, which is what a refactor needs: the 1.1 releases in
`docs/ROADMAP.md` move the solvers, measures and constraints into new modules, and mustn't
change a single result.

## One file per target

A platform's maths library rounds `exp`, `ln` and the like its own way, so a result can differ
in its last bits from one platform to another. Each target has its own file:

| File | Target | Checked by |
| --- | --- | --- |
| `aarch64-macos.txt` | macOS on Apple silicon | local runs |
| `x86_64-linux.txt` | Linux on x86_64 | CI's tests, coverage and mutants |
| `wasm32.txt` | `wasm32-unknown-unknown` | CI's wasm job |

A target without a file skips the check.

## When it may change

Only when a result is meant to change:

- a bug fix that changes some results;
- a numerical change the roadmap plans, such as 1.2's portable maths;
- a new case, which adds lines and changes none.

The PR says which cases changed and why, and so does the CHANGELOG, with which inputs move. A
refactor never changes it.

## Updating it

When the check fails, it lists each case that changed, which of its numbers, and by how many
ULPs, then prints the whole corpus for the target it ran on.

- **The target you're on:** `CUTUP_GOLDEN_UPDATE=1 cargo test --test golden` rewrites its file.
- **wasm,** which has no file system:
  `CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner cargo test --target wasm32-unknown-unknown --test golden`
  prints the corpus when it fails, indented. Copy it into `wasm32.txt` without the indent.
- **A target you can't run,** such as CI's Linux: copy the corpus from the failing job's log.
