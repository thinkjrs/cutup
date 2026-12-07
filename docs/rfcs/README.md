# RFCs

Everything added to the public API in 1.x stays until 2.0, so each addition gets a short
written proposal first, as the [roadmap](../ROADMAP.md)'s principles ask.

- **When:** a new public type, function, method or trait method, an error variant, a feature,
  or a change to the JSON format. Not for internal changes, fixes, docs or tests.
- **How:** write it as `NNNN-short-name.md`, with the next number, in the sections below, and
  open a PR with it. The discussion happens on the PR, and it merges as **Accepted**, before
  the code that implements it.
- **After:** the PRs that implement it link it, and the release that ships it changes its
  status to **Shipped in X.Y.Z**. Changing an accepted RFC takes a new one that says what it
  replaces.

The sections: Summary, Motivation, The proposal (with examples), Reference (types, JSON and
TypeScript, errors), Alternatives, Open questions, and Plan.

| RFC | Title | Status | For |
| --- | --- | --- | --- |
| [0001](0001-constraint-names.md) | Names for constraints | Accepted | 1.1.0 |
| [0002](0002-reports.md) | Reports and shadow prices | Accepted | 1.1.0 |
| [0003](0003-limits.md) | Limits and cancellation | Draft | 1.3.0 |
