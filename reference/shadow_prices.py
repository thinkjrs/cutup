"""Reference shadow prices for the reports of cutup's programs.

    uv run --project reference python reference/shadow_prices.py           # rewrite
    uv run --project reference python reference/shadow_prices.py --check   # compare

Writes tests/fixtures/shadow_prices.json, which tests/reference.rs checks each report's
shadow prices against. The cases are generate.py's own, with their weights in
tests/fixtures/expected.json: the long-only quadratic programs, the linear ones and the ratios.

A shadow price is what a unit of a constraint's limit is worth in the objective, so the
reference is the slope of the optimal objective against that limit: each case is solved again
with the limit moved either way, by generate.py's reference for the method, and the slope
taken on each side. The two differ where the limit is at a kink, a degenerate vertex with
several sets of multipliers, and any multiplier is between them: a price is a pair, the
least and the most it can be, with the tolerance it's known to. A side with no portfolio, as past the end of a target's range,
is null. The budget's limit is the 1 the weights sum to.

For the linear programs HiGHS's own duals are recorded too, wherever they're between the two
slopes. They aren't always: generate.py lowers each cap to what the other floors leave of
the budget, and HiGHS may put a multiplier on such a cap that a caller's limits don't have.

Each price is in cutup's convention. For a bound, a group's limit or any other inequality,
the improvement in the objective per unit the limit is relaxed. For the budget or a target,
the change in the objective per unit it rises: the objective a report states, so for the
utility or a ratio, which is maximized, its own change.

A ratio's limits are the budget and, long-only, each asset's floor of 0. Its most with one
moved is found in the weights less the floor, v = w − l·eᵢ ≥ 0, which sum to b − l: the
ratio's numerator and volatility are those of w = (I + t·eᵢ1ᵀ)v with t = l / (b − l), so it's
the long-only ratio problem generate.py solves, on a covariance and a numerator seen through
that matrix. The Sharpe ratio's rate isn't scaled with the budget: its numerator for weights
summing to b is (μ − r_f/b)ᵀw. No multiplier of any problem is read.
"""

import importlib.metadata
import json
import platform
import sys

import numpy as np

import generate
from fixtures import FIXTURES, write_json

EXPECTED = FIXTURES / "expected.json"
OUTPUT = FIXTURES / "shadow_prices.json"

LINEAR = {"min_cvar": generate.min_cvar, "min_mad": generate.min_mad, "min_cdar": generate.min_cdar}
QUADRATIC = ("long_only_min_variance", "long_only_mean_variance")
# The ratios: the Sharpe ratio long-short, with a budget alone, and long-only, and the
# diversification ratio, which is long-only.
RATIOS = ("max_sharpe", "long_only_max_sharpe", "max_diversification")
# The methods solved by enumerating supports: the long-short Sharpe ratio is a closed form.
ENUMERATED = (*QUADRATIC, "long_only_max_sharpe", "max_diversification")

# The first step a limit is moved by, as a share of its unit: a weight for a bound, a group
# or the budget, and for a target the spread of the expected returns. It's halved until two
# steps give the same slope, which they do once no kink is within two steps of the limit.
STEP = 1e-3
HALVINGS = 6
# A ratio isn't a quadratic in a limit, so its slope from three points is off by about the
# step's square, a quarter as much at each halving, and two steps take more halvings to
# agree. At six, a slope's last two steps differed by as little as 1.0007 times what they
# may, which rounding on another platform decides either way. At eight, by under half.
RATIO_HALVINGS = 8
# The most supports a case's enumeration may have. Each price takes a dozen solves.
SUPPORTS = 3000


class Case:
    """A case's limits, and its optimal objective as a function of them."""

    def __init__(self, case: dict, returns: np.ndarray):
        self.method = case["method"]
        self.params = case.get("params", {})
        self.returns = returns
        n = returns.shape[1]
        bounds = generate.weight_bounds_or_default(self.params, n)
        # Without bounds a method is long-only, with no caps.
        self.lower, self.upper = bounds if bounds is not None else (np.zeros(n), np.full(n, np.inf))
        self.groups = [[list(members), float(low), float(high)] for members, low, high in self.params.get("groups", [])]
        self.mu = np.array(self.params["expected_returns"], dtype=float) if "expected_returns" in self.params else returns.mean(axis=0)
        self.target = self.params.get("target_return")
        self.cov = generate.adjust(np.cov(returns, rowvar=False), self.params.get("shrinkage"), self.params.get("regularization"))

    def constraints(self) -> list[tuple[str, int | None]]:
        """Each limit a caller set, by kind and index. A cap of 1 or more is none: the budget
        caps every weight of a long-only portfolio there."""
        n = len(self.lower)
        out: list[tuple[str, int | None]] = [("budget", None)]
        if self.method == "max_sharpe":
            return out
        # With every expected return the same, a target is the budget again.
        if self.target is not None and np.ptp(self.mu) > 0.0:
            out.append(("target_return", None))
        out += [("lower", i) for i in range(n)]
        out += [("upper", i) for i in range(n) if self.upper[i] < 1.0]
        out += [("group_lower", j) for j in range(len(self.groups))]
        out += [("group_upper", j) for j, group in enumerate(self.groups) if group[2] < 1.0]
        return out

    def unit(self, kind: str) -> float:
        return float(np.ptp(self.mu)) if kind == "target_return" else 1.0

    def moved(self, kind: str, index: int | None, by: float):
        """The limits with one moved by `by`: (lower, upper, groups, target, budget)."""
        lower, upper = self.lower.copy(), self.upper.copy()
        groups = [list(group) for group in self.groups]
        target, budget = self.target, 1.0
        match kind:
            case "budget":
                budget += by
            case "target_return":
                target += by
            case "lower":
                lower[index] += by
            case "upper":
                upper[index] += by
            case "group_lower":
                groups[index][1] += by
            case "group_upper":
                groups[index][2] += by
        return lower, upper, groups, target, budget

    def value(self, kind: str | None = None, index: int | None = None, by: float = 0.0, detail: dict | None = None) -> float | None:
        """The optimal objective with a limit moved, as a quantity to minimize: the utility or
        a ratio is negated. None where no portfolio meets the limits."""
        lower, upper, groups, target, budget = self.moved(kind, index, by)
        if self.method in RATIOS:
            return self.ratio(lower, budget)
        if self.method in LINEAR:
            return self.linear(lower, upper, groups, target, budget, detail)
        return self.quadratic(lower, upper, groups, target, budget)

    def linear(self, lower, upper, groups, target, budget, detail) -> float | None:
        """Each measure is homogeneous: a portfolio summing to s is s times one summing to 1
        within every limit over s, and so is its CVaR, MAD or CDaR."""
        params = {key: self.params[key] for key in ("confidence",) if key in self.params}
        params["lower_bounds"], params["upper_bounds"] = lower / budget, upper / budget
        if groups:
            params["groups"] = [[members, low / budget, high / budget] for members, low, high in groups]
        if target is not None:
            params["target_return"] = target / budget
        if "downside" in self.params:
            params["downside"] = self.params["downside"] / budget
        outcome = LINEAR[self.method](self.returns, params, {} if detail is None else detail)
        return None if isinstance(outcome, str) else budget * outcome[1]

    def quadratic(self, lower, upper, groups, target, budget) -> float | None:
        n = len(lower)
        a = np.zeros((n, len(groups)))
        for j, (members, _, _) in enumerate(groups):
            a[members, j] = 1.0
        limits = (a, np.array([g[1] for g in groups]), np.array([g[2] for g in groups])) if groups else None
        gamma = self.params.get("risk_aversion")
        if gamma is not None:
            k, c, e, b = gamma * self.cov, self.mu, np.ones((n, 1)), np.array([budget])
        elif target is not None:
            k, c, e, b = self.cov, np.zeros(n), np.column_stack([np.ones(n), self.mu]), np.array([budget, target])
        else:
            k, c, e, b = self.cov, np.zeros(n), np.ones((n, 1)), np.array([budget])
        w = generate.long_only_grouped(k, c, e, b, lower, upper, limits)
        if w is None:
            return None
        variance = float(w @ self.cov @ w)
        return variance if gamma is None else -(float(self.mu @ w) - 0.5 * gamma * variance)

    def ratio(self, lower, budget) -> float | None:
        """The most of the ratio over weights summing to `budget`, each at least its floor,
        of which one at most isn't 0, negated. Long-short there are no floors, and the most at
        a budget of b is the most at a rate of r_f / b, of b times the weights."""
        rate = self.params.get("risk_free_rate", 0.0)
        a = np.sqrt(np.diag(self.cov)) if self.method == "max_diversification" else self.mu - rate / budget
        if self.method == "max_sharpe":
            w = generate.max_sharpe(self.cov, self.mu, rate / budget)
            if isinstance(w, str):
                return None
        else:
            n = len(lower)
            moved = np.flatnonzero(lower)
            through = np.eye(n)
            if len(moved) > 0:
                (i,) = moved
                through[i] += lower[i] / (budget - lower[i])
            v = generate.long_only(through.T @ self.cov @ through, np.zeros(n), (through.T @ a)[:, None], np.array([1.0]))
            if v is None:
                return None
            w = through @ v
        w = budget * w / w.sum()
        return -float(a @ w) / float(np.sqrt(w @ self.cov @ w))

    def supports(self) -> int:
        states = np.prod([1 if u <= l else 2 if np.isinf(u) else 3 for l, u in zip(self.lower, self.upper)])
        return int(states) * 3 ** len(self.groups)

    def at_an_end(self) -> bool:
        """Whether a target return is at an end of its range, to 1e-6 of the expected returns'
        spread. One portfolio is left there, or a face of them, and whether a limit moved by a
        step leaves any is decided by rounding, which differs between platforms."""
        if self.target is None:
            return False
        limits = None
        if self.groups:
            a = np.zeros((len(self.lower), len(self.groups)))
            for j, (members, _, _) in enumerate(self.groups):
                a[members, j] = 1.0
            limits = (a, np.array([g[1] for g in self.groups]), np.array([g[2] for g in self.groups]))
        lowest, highest = generate.range_ends(self.mu, (self.lower, np.minimum(self.upper, 1.0)), limits)[:2]
        margin = 1e-6 * float(np.ptp(self.mu))
        return not lowest + margin < self.target < highest - margin

    def maximized(self) -> bool:
        return self.method in RATIOS or ("risk_aversion" in self.params and self.method in QUADRATIC)


def slope(case: Case, base: float, kind: str, index: int | None, sign: float, agree: float) -> tuple[bool, float | None]:
    """The slope of the objective against a limit on one side of it, from the three points
    at 0, h and 2h, which a quadratic's slope at 0 is exact from, as a line's is, and a
    ratio's is to about the step's square. (True, None) where that side has no portfolio, and
    (False, None) where no two steps agree."""
    last = None
    for halving in range(RATIO_HALVINGS if case.method in RATIOS else HALVINGS):
        h = sign * STEP * case.unit(kind) / 2**halving
        near, far = case.value(kind, index, h), case.value(kind, index, 2 * h)
        if near is None or far is None:
            last = None
            continue
        found = (-3 * base + 4 * near - far) / (2 * h)
        if last is not None and abs(found - last) <= agree:
            return True, found
        last = found
    return (True, None) if last is None else (False, None)


def duals(case: Case, result) -> dict[tuple[str, int | None], float]:
    """HiGHS's marginals as prices: the weights are the first variables, the budget and the
    target the equalities, and the groups the last inequalities, caps then floors."""
    n, r = len(case.lower), len(case.groups)
    out = {("budget", None): float(result.eqlin.marginals[0])}
    if case.target is not None:
        out[("target_return", None)] = float(result.eqlin.marginals[1])
    for i in range(n):
        out[("lower", i)] = float(result.lower.marginals[i])
        out[("upper", i)] = -float(result.upper.marginals[i])
    rows = result.ineqlin.marginals
    for j in range(r):
        out[("group_upper", j)] = -float(rows[len(rows) - 2 * r + j])
        out[("group_lower", j)] = -float(rows[len(rows) - r + j])
    return out


def prices(case: Case) -> dict | None:
    detail: dict = {}
    base = case.value(detail=detail)
    if base is None:
        return None
    linear = case.method in LINEAR
    highs = duals(case, detail["result"]) if linear else {}
    # HiGHS solves to about 1e-10 of the returns' scale, and a slope divides that by a step.
    # The enumeration is exact to rounding.
    size = float(np.abs(case.returns).max()) if linear else abs(base)
    agree = (1e-6 if linear else 1e-8) * size
    rows, skipped = [], 0
    for kind, index in case.constraints():
        # A slope is the objective's rounding over a step, and a target's step is that much
        # smaller than a weight's, so its slope is that much less sure.
        within = agree / case.unit(kind)
        (known_below, below), (known_above, above) = (slope(case, base, kind, index, sign, within) for sign in (-1.0, 1.0))
        if not (known_below and known_above):
            skipped += 1
            continue
        # A cap's price and a group cap's are of relaxing it, which raises the limit. So is
        # the utility's change with the budget or a target: the negated utility's, negated.
        rising = kind in ("upper", "group_upper") or (case.maximized() and kind in ("budget", "target_return"))
        low, high = (None if above is None else -above, None if below is None else -below) if rising else (below, above)
        dual = highs.get((kind, index))
        if dual is not None and not ((low is None or dual >= low - within) and (high is None or dual <= high + within)):
            dual = None
        rows.append([kind, index, low, high, dual, float(f"{within:.1e}")])
    objective = -base if case.maximized() else base
    return {"objective": objective, "tolerance": float(f"{agree:.1e}"), "skipped": skipped, "prices": rows}


def cases() -> list[dict]:
    datasets = json.loads(generate.DATASETS.read_text())
    returns = {name: generate.load_returns(dataset) for name, dataset in datasets.items()}
    out = []
    for expected in json.loads(EXPECTED.read_text())["cases"]:
        params = expected.get("params", {})
        if expected["method"] not in (*LINEAR, *QUADRATIC, *RATIOS) or "error" in expected or "target_volatility" in params:
            continue
        # scales4's variances span sixteen orders of magnitude, which a step of a weight
        # doesn't resolve.
        if expected["dataset"] == "scales4":
            continue
        # near_singular4's long-short Sharpe optimum is good to about 1e-6 of its slope, a
        # closed form through a covariance that's nearly singular, so whether two steps
        # agree to 1e-8 is chance, and differs between platforms.
        if expected["dataset"] == "near_singular4" and expected["method"] == "max_sharpe":
            continue
        case = Case(expected, returns[expected["dataset"]])
        if case.at_an_end():
            continue
        if expected["method"] in ENUMERATED and case.supports() > SUPPORTS:
            continue
        found = prices(case)
        if found is None:
            raise ValueError(f"no reference optimum for {expected['dataset']} {expected['method']} {params}")
        out.append({"dataset": expected["dataset"], "method": expected["method"], **({"params": params} if params else {}), **found})
    return out


def drift(committed: dict, fresh: dict) -> list[str]:
    problems = []
    if len(committed["cases"]) != len(fresh["cases"]):
        return [f"{len(committed['cases'])} committed cases, {len(fresh['cases'])} regenerated"]
    for old, new in zip(committed["cases"], fresh["cases"]):
        label = f"{new['dataset']} {new['method']} {new.get('params', {})}"
        if any(old.get(key) != new.get(key) for key in ("dataset", "method", "params", "skipped")):
            problems.append(f"{label}: the case changed")
            continue
        # A slope divides HiGHS's rounding by a step, so one platform's is within the
        # tolerance of another's, not a tenth of it.
        if [row[:2] for row in old["prices"]] != [row[:2] for row in new["prices"]]:
            problems.append(f"{label}: the constraints changed")
            continue
        triples = [(old["objective"], new["objective"], max(old["tolerance"], new["tolerance"]))]
        triples += [(a, b, max(old_row[5], new_row[5])) for old_row, new_row in zip(old["prices"], new["prices"]) for a, b in zip(old_row[2:5], new_row[2:5])]
        for a, b, allowed in triples:
            # Written as "not <=" so that a NaN counts as drift.
            if (a is None) != (b is None) or (a is not None and not abs(a - b) <= allowed):
                problems.append(f"{label}: {a} became {b} (allowed {allowed:.0e})")
                break
    return problems


def main() -> None:
    versions = {"python": platform.python_version()}
    for package in ["numpy", "scipy"]:
        versions[package] = importlib.metadata.version(package)
    fresh = {"generated_with": versions, "cases": cases()}
    count = sum(len(case["prices"]) for case in fresh["cases"])
    if "--check" in sys.argv[1:]:
        problems = drift(json.loads(OUTPUT.read_text()), fresh)
        for problem in problems:
            print(problem)
        print(f"{len(problems)} of {len(fresh['cases'])} cases drifted from {OUTPUT}")
        sys.exit(1 if problems else 0)
    write_json(OUTPUT, fresh)
    skipped = sum(case["skipped"] for case in fresh["cases"])
    with_duals = sum(row[4] is not None for case in fresh["cases"] for row in case["prices"])
    print(f"wrote {count} prices of {len(fresh['cases'])} cases to {OUTPUT}: {with_duals} with HiGHS's duals, {skipped} skipped")


if __name__ == "__main__":
    main()
