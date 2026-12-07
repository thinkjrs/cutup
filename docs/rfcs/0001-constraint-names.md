# RFC 0001: Names for constraints

Status: Accepted · For: 1.1.0 · Needed by: [0002](0002-reports.md), and 1.2.0's explanations

## Summary

Every constraint a method can carry gets a stable identity, `Constraint`, so that a report can
price it ([0002](0002-reports.md)) and an error can name it (1.2.0). Groups, the one kind with
no natural name, can take one: `WeightBounds::named_group`.

## Motivation

- **Reports price constraints.** 1.1.0 reports the shadow price of each binding constraint,
  so a caller can ask what a cap costs. That needs a way to say which cap.
- **Errors name them.** 1.2.0 explains an infeasible problem by the smallest set of
  constraints that conflict. That needs the same identities.
- **Groups have no name today.** `InfeasibleGroups` names a group by its members joined with
  `" + "`. That's unreadable for a group of fifty assets, and two groups with the same members
  and different limits read the same.
- **Linear constraints are coming** in 1.8.0, and they'll need names for the same reasons.

## The proposal

```rust
use cutup::{Constraint, MinVariance, WeightBounds};

let bounds = WeightBounds::uniform(0.0, 0.4)
    // Named: reports and errors call it "paid".
    .named_group("paid", ["search", "social", "video"], 0.2, 0.6)
    // Unnamed, as today: "email + affiliate".
    .group(["email", "affiliate"], 0.0, 0.3);
let method = MinVariance::default().bounds(bounds);

// With 0002's report:
let report = data.run(&method).report()?;
if let Some(price) = report.shadow_price(&Constraint::group_upper("paid")) {
    println!("relaxing paid's cap by 0.01 would lower the variance by {}", 0.01 * price);
}
```

`group` keeps working unchanged, so no existing code or JSON changes.

## Reference

### `Constraint`

A `#[non_exhaustive]` enum, with `Clone`, `PartialEq`, `Eq`, `Hash`, `Debug` and `Display`,
and serde and ts-rs behind their features:

| Variant | What it is | `Display` |
| --- | --- | --- |
| `Budget` | The weights sum to the budget, 1 | `budget` |
| `Bound { asset: String, side: Side }` | An asset's floor or cap, by its label | `search's cap` |
| `Group { name: String, side: Side }` | A group's floor or cap, by its name | `paid's floor` |
| `TargetReturn` | A target return, gross or net of costs | `target return` |
| `TargetVolatility` | A target volatility | `target volatility` |
| `Turnover` | A turnover cap | `turnover cap` |

`Side` is `Lower` or `Upper`. Constructors save typing: `Constraint::lower(asset)`,
`Constraint::upper(asset)`, `Constraint::group_lower(name)` and
`Constraint::group_upper(name)`.
1.8.0 adds `Row { name }` for linear constraints, which `#[non_exhaustive]` allows.

In JSON, a constraint is an object with a `kind`, `snake_case`, and its fields:

```json
{"kind": "group", "name": "paid", "side": "upper"}
{"kind": "bound", "asset": "search", "side": "lower"}
{"kind": "budget"}
```

### Group names

- **`WeightBounds::named_group(name, members, lower, upper)`** adds a group with a name.
- **`group(members, lower, upper)`** names it by its members' labels joined with `" + "`, as
  `InfeasibleGroups` does today: in the data's column order, whatever order they were given
  in, and each once. On data whose columns are `affiliate`, then `email`,
  `.group(["email", "affiliate"], ..)` is `affiliate + email`.
- **In JSON,** a group takes an optional `"name"`, written only when it was given, so every
  payload 1.0 writes reads and writes the same. In TypeScript, `name?: string`.

### Rules

- **A given name is non-empty, and unique among a method's groups.** Both are checked when
  the bounds are resolved. A repeated one is a new variant, `CutupError::DuplicateConstraint
  { name }`, and an empty one is `InvalidConfig { field: "group_name", .. }`.
- **A derived name may repeat,** since two groups with the same members are allowed today, and
  refusing them now would break code that runs. One that's taken, by a given name or by an
  earlier derived one, gets ` (2)`, ` (3)`, and so on: the first that's free, in the order
  the groups were added. A given name is never changed.
- **`InfeasibleGroups { group }`** names a group by its name when it has one. For an unnamed
  group it doesn't change: its members' labels in column order, joined with `" + "`, with no
  number. So two unnamed groups of the same members read the same in that error, as they do
  in 1.0, though a report tells them apart. That's kept on purpose, so that the error's text
  for an unnamed group is what 1.0 wrote. 1.2.0's explanations name a group by its
  `Constraint`, number included.

## Alternatives

- **Strings everywhere,** such as `report.shadow_price("group paid")`. Simpler, but kinds can
  collide, an asset called `budget` for one, and a typo is only found at run time.
- **Names for every constraint,** the budget and the turnover cap included. Nothing needs
  them: there's only one of each.
- **Identity by position,** "group 2". It changes meaning when a group is added or removed.
- **A name on `group` itself,** such as `group(members, lower, upper).named("paid")`. A setter
  that applies to the group added last is easy to misuse, and `WeightBounds` has no other.

## Open questions

None left. Settled in review:

- **Repeated derived names get ` (2)`, ` (3)`,** as proposed. Refusing those groups would turn
  away bounds that resolve today, which a minor can't do.
- **Per-asset bounds take no names.** The asset's label is the name.

## Plan

1.1.0's "Names for constraints (S)" implements it, with serde and the TypeScript types, in
the JSON fuzz target, and with a test that a payload 1.0 writes reads and writes the same.
0002 uses it for shadow prices, and 1.2.0 for its explanations.
