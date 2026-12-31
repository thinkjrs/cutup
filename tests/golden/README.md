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
the error, or `text` and some text, such as the labels a labeled result carries. An `ok` with no
numbers is a `None`.

## Reports

Each method's case has its report too, from `data.run(&method).report()`, on two lines:

```text
two_asset/min_variance/capped/report text Optimal Variance [budget, 1's cap] []
two_asset/min_variance/capped/report/numbers ok 3ef285253715fe37 0000000000000000 0000000000000000 0000000000000000 0000000000000000 3f0ed30b30784f22 3f0481d49fa3dc31
```

- **`report`** is what it says in words: its status, what it optimized, or `-` for a method
  that optimizes nothing, the constraints that bind, in the report's order, and its warnings.
- **`report/numbers`** is the objective's value, the four residuals, primal, stationarity,
  dual and complementarity, and each binding constraint's shadow price in that order. What a
  report doesn't have is left out: a rule's line is a bare `ok`.

A run that fails is the `report` line alone, with its error. The solvers' steps aren't
recorded, since a refactor may take another number of them to the same result.

The cases named `degenerate/…` are the problems of `tests/vertex/mod.rs`, on data of their
own. More than one set of shadow prices certifies each one's optimum, and a report gives the
set the solver ends with, so these lines are what says if that set changes.

The reference tests check results against other implementations, to a tolerance. This checks
that results don't move at all, which is what a refactor needs: the 1.1 releases in
`docs/ROADMAP.md` move the solvers, measures and constraints into new modules, and mustn't
change a single result.

## One file per target

A result can differ in its last bits from one platform to another, for two reasons:

- A platform's maths library rounds `exp`, `ln` and the like its own way.
- nalgebra hands larger matrix products, such as `prices10x60`'s covariance, to matrixmultiply,
  which picks its kernel when it runs. The kernels for arm64, and for x86_64 with FMA and AVX2,
  fuse each multiply and add. The one wasm runs doesn't, and that's most of the cases where
  `wasm32.txt` differs.

So each target has its own file:

| File | Target | Checked by |
| --- | --- | --- |
| `aarch64-macos.txt` | macOS on Apple silicon | local runs |
| `x86_64-linux.txt` | Linux on x86_64 with glibc, on a CPU with FMA and AVX2 | CI's tests, coverage and mutants |
| `wasm32.txt` | `wasm32-unknown-unknown` | CI's wasm job |

On a target not in the table, such as x86_64 macOS or arm64 Linux, the test shows as ignored.
On x86_64 Linux without FMA and AVX2, such as under emulation or on a virtual machine's
baseline CPU, it passes without checking. Every file in the table has to exist, since each
target's build includes all three.

## When it may change

Only when a result is meant to change:

- a bug fix that changes some results;
- a numerical change the roadmap plans, such as 1.2's portable maths;
- a new case, which adds lines and changes none.

The PR says which cases changed and why, and so does the CHANGELOG, with which inputs move. A
refactor never changes it.

The platform can also change under it: a new runner image's glibc, or a new Rust's `libm` on
wasm, can round `exp` and `ln` differently. Then only that target's file changes, and the PR
says which update moved it.

## Updating it

When the check fails, it lists each case that changed: how many of its numbers did, and the
first of them, before and after, and how many ULPs apart. Then it prints the whole corpus for
the target it ran on.

- **The target you're on:** `CUTUP_GOLDEN_UPDATE=1 cargo test --test golden` rewrites its file.
- **wasm,** which has no file system:
  `CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner cargo test --target wasm32-unknown-unknown --test golden`
  prints the corpus when it fails, indented. Copy it into `wasm32.txt` without the indent.
- **A target you can't run,** such as CI's Linux: copy the corpus from the failing job's log.
- **macOS,** which no CI job runs: when results change, regenerate `aarch64-macos.txt` on a Mac
  with Apple silicon, or the next run there fails on cases that have nothing to do with it.
