# RFC 0003: Limits and cancellation

Status: Draft · For: 1.3.0 · Builds on: [0002](0002-reports.md)'s run builder

## Summary

A run can carry `Limits`: a budget of iterations, a cancellation flag, and a time limit on a
clock the caller passes in. Every solver checks them at every iteration, and stops with an
error when one trips. Nothing partial comes back.

## Motivation

- **Input you don't control.** A service, or the campaign app, solves whatever a request
  sends. The only bounds today are the solvers' own iteration caps, there to stop cycling,
  not to bound time:
  - 100 + 20n active-set steps;
  - 1,000 + 100(m + n) simplex pivots;
  - 500 Newton steps for risk parity;
  - 1,000 rounds of CDaR's cutting planes.

  At a few thousand assets or scenarios, those caps allow minutes of work.
- **Cancellation.** A UI that starts a solve should be able to stop it when the inputs change,
  as the campaign app's form does.
- **wasm has no clock.** `std::time::Instant::now` panics on `wasm32-unknown-unknown`, so the
  crate can't read the time itself. The caller has to pass a clock in.

## The proposal

```rust
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};
use cutup::{Limits, MinCvar};

let cancel = AtomicBool::new(false);
let start = Instant::now();
let clock = || start.elapsed();
let limits = Limits::default()
    .max_iterations(100_000)
    .cancel_on(&cancel)
    .clock(&clock)
    .time_limit(Duration::from_millis(250));

let weights = data.run(&MinCvar::default()).limits(&limits).weights()?;
```

In a browser, the clock reads `performance.now()`, through the caller's own `web-sys` or
`js-sys`:

```rust
let clock = || Duration::from_secs_f64(performance.now() / 1e3);
```

A report from the same run, `data.run(&method).limits(&limits).report()?`, fills its timings
from the same clock.

## Reference

### `Limits<'a>`

`Limits::default()` limits nothing. Its setters:

| Setter | What it limits |
| --- | --- |
| `max_iterations(u64)` | The solver's steps over the whole run: active-set steps, simplex pivots, primal and dual, and Newton steps, summed over every program the method solves, CDaR's rounds and rebalancing's searches included |
| `cancel_on(&'a AtomicBool)` | Stops once the flag reads true, checked at every step with a relaxed load |
| `clock(&'a dyn Fn() -> Duration)` | The time: any monotonic reading, from any origin |
| `time_limit(Duration)` | Stops once the clock reads this much past its reading when the run started |

`Limits` borrows the flag and the clock, so it holds no allocation and needs no `Send` or
`'static`.

### Timings

[0002](0002-reports.md) left a report's timings to this RFC, since they need its clock.
`Report::timings() -> Option<Timings>` is `None` for a run without a clock. `Timings` has
`estimation()` and `solve()`, each a `Duration`: the time spent estimating the method's
inputs, and the time in its solvers. JSON writes each as seconds.

### Errors

Three new `CutupError` variants, which `#[non_exhaustive]` allows in a minor:

- `IterationLimit { limit: u64 }`;
- `Cancelled`;
- `TimeLimit { limit: Duration }`, which JSON writes as seconds.

A `time_limit` without a `clock` is a mistake that would otherwise pass silently, so it's
`InvalidConfig { field: "time_limit", .. }`, raised when the run starts.

### Semantics

- **Checked every step.** Every solver loop checks the limits once per step. A step costs at
  least O(n²) work, so a relaxed load and a call of the clock are noise beside it.
- **No partial weights.** A run that stops returns its error. Weights from mid-solve needn't
  meet the constraints, so returning them would invite their use.
- **The solvers' own caps stay,** as backstops below any limit: a run limited to more
  iterations than a solver allows still stops at the solver's cap, with `NotConverged`, as
  now.
- **The rules and the estimates aren't limited.** Equal weight, inverse volatility, HRP and
  HERC have no iterations, and estimating a covariance has none either. A cancellation is
  seen at the first solver step after it.
- **Your own methods** get the limits through 0002's `Context`, and ignore them unless they
  check: the crate can't stop a loop it doesn't own.

### Rolling windows and frontiers

One run's limits cover all of it: a rolling allocation's windows and a frontier's points share
one iteration budget and one time limit, since a caller limits the call, not each part.

## Alternatives

- **One hook, `stop_when(&dyn Fn() -> bool)`,** with the caller's flag and clock inside it.
  Smaller, but every stop would be one error, and a report couldn't time anything.
- **Owned limits,** `Arc<AtomicBool>` and a boxed `Send + Sync` clock, so `Limits` has no
  lifetime and can sit in a struct. It costs an allocation per run, and the borrowed form
  covers the cases in sight: a stack frame or a worker's handler.
- **`std::time::Instant` on native targets,** and nothing on wasm. Two behaviors by target,
  and the crate's only clock would be the one target that can't use it.
- **Limits as method settings,** such as `MinCvar::default().max_iterations(..)`. That mixes a
  run's resources into the method, and the JSON format would carry them.

## Open questions

- **`time_limit` or `deadline`?** The roadmap says deadline. A deadline is a point in time,
  though, and this limit is a length of time on the caller's clock. The name should say which.
- **Should a simplex pivot on a 5,000-row program count the same as an active-set step on ten
  variables?** This proposal says yes. Iterations are a backstop against runaway work, and
  time is for the time limit.
- **Best-so-far weights.** Some phases have a feasible point, such as the simplex method's
  phase 2. Returning one on a time limit would need its own status and a way to mark it as
  not optimal, so it's left out.

## Plan

- **1.3.0:** "Limits and cancellation (M)", on the core that 1.0.4 and 1.0.5 build, where
  each solver loop is in one place, with tests on wasm.
- **1.3.1:** limits in the fuzz targets, and the campaign app's request caps moved onto them.
