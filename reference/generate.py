"""Computes reference weights for cutup's integration tests.

    uv run --project reference python reference/generate.py           # write
    uv run --project reference python reference/generate.py --check   # compare

Reads tests/fixtures/datasets.json and writes tests/fixtures/expected.json, which
tests/reference.rs checks cutup against. Each method's reference is independent of
cutup's implementation:

* Equal weight: 1 / n.
* Inverse volatility and inverse variance: 1 / σ and 1 / σ² from np.var, normalized.
* Minimum variance and mean-variance: NumPy closed forms when the covariance is well
  conditioned, otherwise the minimum-norm solution of the KKT system from
  numpy.linalg.lstsq. Expected errors are decided from the null space of the
  covariance, not by running the same solver as cutup.

  Every covariance-based reference works in correlation units u = diag(σ)w, as cutup
  does: Σ = diag(σ) C diag(σ), linear solves and pseudo-inverses go through the
  correlation matrix C, minimum norms are of u, and null spaces and condition numbers are
  C's. Then nothing depends on each asset's units, and assets whose volatilities are many
  orders of magnitude apart stay accurate.
* Long-only minimum variance and mean-variance: support enumeration. On every subset of
  assets, the KKT system with the others held at zero gives that subset's optimum, if it
  is feasible. Among the candidates with no negative weights, the best objective is the
  long-only optimum, since each candidate is feasible and the optimum is one of them. This
  checks neither the multipliers' signs nor uses an iterative solver, unlike cutup's
  active-set method. Only covariances that aren't singular are used, where the optimum is
  unique. A target return outside the assets' expected returns, by more than 1e-12 of
  Σ|μᵢwᵢ| + |μₖ|, over the portfolio at the end it's past and the next asset k a target
  inside it moves into, is an error.

  With weight bounds, each asset is held at its lower bound, at its upper bound, or left
  free. The range of reachable target returns comes from scipy.optimize.linprog, not the
  greedy fill cutup uses, and bounds that can't sum to 1 are an error. Each bounded result
  is cross-checked against PyPortfolioOpt's EfficientFrontier with the same weight_bounds,
  which uses cvxpy, to 1e-5.

  With groups, each group is also inactive, at its floor or at its cap; an active group's
  total is one more equality on the support, and every candidate must meet every group to
  1e-9. The optimum holds some groups at a limit, so it's among the candidates. Groups no
  portfolio within the bounds meets, alone or together, are an error, decided by
  scipy.optimize.linprog. The cross-check adds them through PyPortfolioOpt's
  add_sector_constraints, or one constraint per limit where groups overlap, on Clarabel at
  a tolerance of 1e-12: cvxpy's default solver stops well short of these optima. With
  groups, the range of target returns comes from linprog with the groups' rows, and each
  end's rounding takes the asset at its lower bound with room above it whose reduced cost,
  from HiGHS's marginals, is least as the next. Target volatilities, frontier points and
  rebalancing to a target take groups the same way.
* Target volatility, the highest expected return at a volatility of at most σ: long-short,
  Merton's closed form for the return on the frontier at σ, ρ = B/A + sqrt(D(Aσ² − 1))/A,
  then the target-return portfolio there, or with Σ singular the minimum variance
  portfolio plus the least-variance direction adding return, from the KKT system's
  minimum-norm solution. Long-only, scipy.optimize.brentq finds the target return whose
  support-enumerated frontier portfolio has volatility σ, between the minimum variance
  portfolio's return and the highest reachable; at or above the highest-return portfolio's
  volatility, that portfolio. A σ below the minimum variance portfolio's volatility, by
  more than 1e-12 of it, is an error, and so is a free direction adding return with no
  variance, long-short. Each long-only case is cross-checked against PyPortfolioOpt's
  efficient_risk, to 1e-4: cvxpy meets its volatility constraint only to its own tolerance.
* Efficient frontier: each point on its own, the minimum variance portfolio first, then
  the target-return portfolio above, by the closed form or support enumeration, at
  returns evenly spaced up to the highest reachable, the highest asset mean long-short.
  Each is cross-checked against PyPortfolioOpt's efficient_return, to 1e-6, with cvxpy's
  CLARABEL solver at a tolerance of 1e-12 in place of its default, OSQP.
* Long-only max Sharpe: the same support enumeration, on the change of variables
  y = w / (μ − r_f)ᵀw that turns it into minimizing yᵀΣy subject to (μ − r_f)ᵀy = 1 and
  y ≥ 0. An unbounded Sharpe ratio is decided by scipy.optimize.linprog finding a
  long-only portfolio in the correlation matrix's null space (eigenvalues within n·ε of
  the largest, from numpy.linalg.eigh) with positive excess return.
* Max diversification: the same support enumeration and linear program as long-only max
  Sharpe, with the volatilities in place of the excess returns.
* Max Sharpe: the NumPy closed form Σ⁻¹(μ − r_f) / 1ᵀΣ⁻¹(μ − r_f); the minimum-norm
  least-squares solution when Σ is singular.
* Risk parity: cyclical coordinate descent (Griveau-Billion et al., 2013) run to
  convergence, a different algorithm from cutup's Newton iteration. Expected errors are
  decided by finding a long-only portfolio with zero variance with scipy.optimize.nnls.
* HRP: PyPortfolioOpt's HRPOpt, for each linkage method. With shrinkage or regularization,
  riskfolio-lib's HCPortfolio with model="HRP", rm="MV" and leaf_order=False, cross-checked
  against HRPOpt's clustering and bisection on the adjusted covariance.
* HERC: riskfolio-lib's HCPortfolio with model="HERC" and rm="MV", for each linkage
  method, for fixed numbers of clusters, and with shrinkage or regularization. Shrinkage
  goes through riskfolio-lib's method_cov="shrunk", and regularization through custom_cov.
* Turnover and transaction costs, for min variance and mean-variance from current weights
  w₀: support enumeration with five states per asset, at its lower bound, at its upper
  bound, at w₀, or free above or below w₀, where the cost cᵢ|wᵢ − w₀ᵢ| is the linear term
  ±cᵢ. A turnover cap adds, on each support, a candidate with the cap as an equality
  Σ sign(wᵢ − w₀ᵢ)(wᵢ − w₀ᵢ) = T. With a target return and costs, the target is a floor
  on the net return μᵀw − Σcᵢ|wᵢ − w₀ᵢ|, which on a support is linear, so it adds a
  candidate with it as an equality too; a target above the highest net return, from
  scipy.optimize.linprog, is an expected error. The best feasible candidate is the
  optimum, as above. The
  objective is written out from each method's definition, not from cutup's. Each result
  is cross-checked against PyPortfolioOpt, with an L1 cost, a squared-distance objective
  and an L1 constraint on cvxpy with Clarabel at tight tolerances, to 1e-6. A cap below the turnover needed to
  move w₀ into the bounds is an expected error. Groups are enumerated as above, and the
  least turnover into them comes from scipy.optimize.linprog.
* Min CVaR: scipy.optimize.linprog (HiGHS) on the primal Rockafellar-Uryasev program, one
  constraint per scenario, independent of the dual cutup solves. The optimal portfolio
  needn't be unique, so cases hold the CVaR of linprog's weights, which the test compares,
  along with the weights. HiGHS stops within about 1e-10 of the optimum, so cutup's exact
  vertex must be no worse than that CVaR, and no more than 1e-9 of the returns' scale
  better. Each is cross-checked against PyPortfolioOpt's EfficientCVaR and
  riskfolio-lib's rm="CVaR" on cvxpy, by CVaR, to 1e-6.
* Min MAD: scipy.optimize.linprog (HiGHS) on the primal program, two constraints per period
  for the mean absolute deviation and one for the mean shortfall below a threshold, which it
  keeps as a constant where cutup folds it into the weights through the budget. Cases hold
  the MAD or the shortfall of linprog's weights, compared as for min CVaR. Long-only cases
  with no caps, groups or target are cross-checked against riskfolio-lib's rm="MAD" and
  rm="FLPM", with the threshold as its minimum acceptable return, on cvxpy, to 1e-6.
* Min CDaR: scipy.optimize.linprog (HiGHS) on the full program (Chekhlov, Uryasev and
  Zabarankin, 2005), with each period's peak and its excess over the tail's threshold as
  variables, independent of the cutting planes cutup solves by. Cases hold the CDaR of
  linprog's weights, compared as for min CVaR. Long-only cases with no caps, groups or target
  are cross-checked against riskfolio-lib's rm="CDaR" on cvxpy, to 1e-6.
* Black-Litterman: PyPortfolioOpt's market_implied_prior_returns and
  BlackLittermanModel.bl_returns, with its "default" (He-Litterman) and "idzorek" view
  uncertainties, or, when a case mixes kinds of view, a diagonal Ω built row by row with
  BlackLittermanModel.default_omega and idzorek_method. These cases hold expected returns,
  not weights.

With --check, nothing is written: the cases are recomputed and compared with the
committed file, failing if any weight moved by more than a tenth of its tolerance or
any case changed shape. CI runs this so the fixtures can't drift from the pinned
reference implementations. The comparison is numeric rather than byte-for-byte
because NumPy's linear algebra can differ in the last bits between platforms.
"""

import importlib.metadata
import itertools
import json
import platform
import sys

import cvxpy as cp
import numpy as np
import pandas as pd
import riskfolio
from pypfopt import EfficientCVaR, EfficientFrontier, HRPOpt
from pypfopt.black_litterman import BlackLittermanModel, market_implied_prior_returns
import scipy.cluster.hierarchy as sch
import scipy.spatial.distance as ssd
from scipy.optimize import brentq, linprog, nnls

from fixtures import FIXTURES, write_json

DATASETS = FIXTURES / "datasets.json"
OUTPUT = FIXTURES / "expected.json"

# Covariances better conditioned than this use the closed forms.
WELL_CONDITIONED = 1e12


def load_returns(dataset: dict) -> np.ndarray:
    data = pd.DataFrame(dataset["data"], dtype=float)
    if dataset["kind"] == "prices":
        data = data.pct_change().dropna()
    return data.to_numpy()


def adjust(cov: np.ndarray, shrinkage: float | None, regularization: float | None) -> np.ndarray:
    n = cov.shape[0]
    if shrinkage is not None:
        cov = shrinkage * (np.trace(cov) / n) * np.eye(n) + (1.0 - shrinkage) * cov
    if regularization is not None:
        cov = cov + regularization * np.eye(n)
    return cov


def correlation(cov: np.ndarray) -> np.ndarray:
    volatilities = np.sqrt(np.diag(cov))
    return cov / volatilities[:, None] / volatilities[None, :]


def unit_scales(k: np.ndarray) -> np.ndarray:
    """sqrt(diag K), or 1 where that isn't positive: u = Dx gives K a unit diagonal."""
    scales = np.sqrt(np.clip(np.diag(k), 0.0, None))
    return np.where(scales > 0.0, scales, 1.0)


def well_conditioned(cov: np.ndarray) -> bool:
    return np.linalg.cond(correlation(cov)) < WELL_CONDITIONED


def solve(cov: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Σ⁻¹x = D⁻¹C⁻¹D⁻¹x."""
    d = np.sqrt(np.diag(cov))
    return np.linalg.solve(correlation(cov), x / d) / d


def pinv(cov: np.ndarray, x: np.ndarray) -> np.ndarray:
    """D⁻¹C⁺D⁻¹x, the minimum-norm solution in correlation units."""
    d = np.sqrt(np.diag(cov))
    return np.linalg.pinv(correlation(cov)) @ (x / d) / d


def kkt_min_norm(k: np.ndarray, c: np.ndarray, e: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimum-norm solution of [K E; Eᵀ 0][w; λ] = [c; b], in units u = Dw with
    D = diag(sqrt(Kᵢᵢ)). Each column of E is first divided by its largest entry, with b."""
    n, m = e.shape
    d = unit_scales(k)
    k, c, e, b = in_units(k, c, e, b, d)
    kkt = np.block([[k, e], [e.T, np.zeros((m, m))]])
    solution, *_ = np.linalg.lstsq(kkt, np.concatenate([c, b]), rcond=None)
    return solution[:n] / d


def in_units(k: np.ndarray, c: np.ndarray, e: np.ndarray, b: np.ndarray, d: np.ndarray):
    """The problem in u = Dx, with each column of E and its entry of b divided by the
    column's largest entry."""
    columns = np.abs(e).max(axis=0)
    columns = np.where(columns > 0.0, columns, 1.0)
    return k / d[:, None] / d[None, :], c / d, e / columns / d[:, None], b / columns


def free_fraction(cov: np.ndarray, v: np.ndarray) -> float:
    """How much of v, relative to its size, a change to a fully invested portfolio that
    adds no variance can pick up: in correlation units, the norm of D⁻¹v's projection onto
    {f : Cf = 0, (D⁻¹1)ᵀf = 0} over the norm of D⁻¹v."""
    d = np.sqrt(np.diag(cov))
    free = free_directions(correlation(cov), 1.0 / d)
    return float(np.linalg.norm(free.T @ (v / d)) / np.linalg.norm(v / d))


def free_directions(corr: np.ndarray, budget: np.ndarray) -> np.ndarray:
    """Orthonormal basis of {f : Cf = 0, budgetᵀf = 0}."""
    stacked = np.vstack([corr, budget / np.abs(budget).max()])
    _, singular, vt = np.linalg.svd(stacked)
    rank = int((singular > singular.max() * max(stacked.shape) * np.finfo(float).eps).sum())
    return vt[rank:].T


def min_variance(cov: np.ndarray) -> np.ndarray:
    n = cov.shape[0]
    ones = np.ones(n)
    if well_conditioned(cov):
        inv_ones = solve(cov, ones)
        return inv_ones / inv_ones.sum()
    return kkt_min_norm(cov, np.zeros(n), ones[:, None], np.array([1.0]))


def long_only(
    k: np.ndarray,
    c: np.ndarray,
    e: np.ndarray,
    b: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
    check=None,
) -> np.ndarray | None:
    """Minimizes ½wᵀKw − cᵀw subject to Eᵀw = b and l ≤ w ≤ u, by default w ≥ 0, by support
    enumeration: every variable is held at its lower bound, at its upper bound, or left free.
    Works in units u = Dw with D = diag(sqrt(Kᵢᵢ)), which change neither the objective nor
    which points are within the bounds. `check`, if given, must accept a candidate too."""
    n, m = e.shape
    lower = np.zeros(n) if lower is None else np.asarray(lower, dtype=float)
    upper = np.full(n, np.inf) if upper is None else np.asarray(upper, dtype=float)
    d = unit_scales(k)
    k, c, e, b = in_units(k, c, e, b, d)
    lower, upper = lower * d, upper * d
    # 0: at the lower bound, 1: at the upper bound, 2: free.
    choices = [
        (0,) if upper[i] <= lower[i] else (0, 2) if np.isinf(upper[i]) else (0, 1, 2)
        for i in range(n)
    ]
    best, best_value = None, np.inf
    for states in itertools.product(*choices):
        support = [i for i in range(n) if states[i] == 2]
        held = [i for i in range(n) if states[i] != 2]
        candidate = np.zeros(n)
        for i in held:
            candidate[i] = upper[i] if states[i] == 1 else lower[i]
        # The free variables' problem, with the held ones moved to the right-hand side.
        c_s = c[support] - k[np.ix_(support, held)] @ candidate[held]
        b_s = b - e[held].T @ candidate[held]
        if not support:
            # No feasible point with every variable at a bound here, such as a single
            # asset away from the target. Each row against its own terms, as below.
            if np.any(np.abs(b_s) > 1e-12 * (np.abs(e).T @ np.abs(candidate) + np.abs(b))):
                continue
        else:
            k_s, e_s = k[np.ix_(support, support)], e[support]
            if np.linalg.cond(k_s) < WELL_CONDITIONED:
                # Kx = c − Eλ, so the multipliers solve (EᵀK⁻¹E)λ = EᵀK⁻¹c − b. Unlike a
                # least-squares solve of the whole KKT matrix, this stays accurate when E's
                # entries are many orders of magnitude apart. Each constraint is first scaled
                # by its largest entry on this support, not over every asset: an expected
                # return far from the rest, off the support, would otherwise leave the target's
                # row nearly a multiple of the budget's, and squaring that conditioning in
                # EᵀK⁻¹E loses the target.
                largest = np.abs(e_s).max(axis=0)
                largest[largest == 0] = 1.0
                e_s, b_s = e_s / largest, b_s / largest
                k_e, k_c = np.linalg.solve(k_s, e_s), np.linalg.solve(k_s, c_s)
                lam, *_ = np.linalg.lstsq(e_s.T @ k_e, e_s.T @ k_c - b_s, rcond=None)
                x = k_c - k_e @ lam
                # Each row against its own terms: one constraint's entries far larger than
                # another's, such as a far expected return beside the budget, mustn't loosen
                # the other.
                residual, size = e_s.T @ x - b_s, np.abs(e_s).T @ np.abs(x) + np.abs(b_s)
            else:
                kkt = np.block([[k_s, e_s], [e_s.T, np.zeros((m, m))]])
                rhs = np.concatenate([c_s, b_s])
                solution, *_ = np.linalg.lstsq(kkt, rhs, rcond=None)
                x = solution[: len(support)]
                residual, size = kkt @ solution - rhs, np.abs(kkt).max() * np.abs(solution).max() + np.abs(rhs).max()
            # No feasible point on this support, such as a single asset away from the target.
            if np.any(np.abs(residual) > 1e-9 * size):
                continue
            if np.any(x < lower[support]) or np.any(x > upper[support]):
                continue
            candidate[support] = x
        if check is not None and not check(candidate / d):
            continue
        value = 0.5 * candidate @ k @ candidate - c @ candidate
        if value < best_value:
            best, best_value = candidate, value
    # None when no support is feasible, such as an unreachable target return.
    return None if best is None else best / d


def weight_groups(params: dict, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The case's groups, from `groups`, each [members by column, lower, upper]: a matrix with
    a column of ones on each group's members, and the limits. None without any."""
    if "groups" not in params:
        return None
    a = np.zeros((n, len(params["groups"])))
    for j, (members, _, _) in enumerate(params["groups"]):
        a[members, j] = 1.0
    lower = np.array([group[1] for group in params["groups"]], dtype=float)
    upper = np.array([group[2] for group in params["groups"]], dtype=float)
    return a, lower, upper


def meets_groups(groups, w: np.ndarray) -> bool:
    """Whether w's total in each group is within its limits, to 1e-9."""
    a, lower, upper = groups
    totals = a.T @ w
    return bool(np.all(totals >= lower - 1e-9) and np.all(totals <= upper + 1e-9))


def group_states(groups):
    """Every way the groups can sit: each inactive (None), at its floor, or at its cap."""
    _, lower, upper = groups
    return itertools.product(*[
        (None, lower[j]) + ((upper[j],) if np.isfinite(upper[j]) and upper[j] > lower[j] else ())
        for j in range(len(lower))
    ])


def grouped(solve, groups, objective):
    """The best of `solve(rows, check)` over every state of the groups, each active group's
    total held at its limit by `rows`, a list of (column, limit), and every group's limits
    checked by `check`. Without groups, `solve([], None)`. The optimum holds some groups at a
    limit, so it's among the candidates, and every candidate meets every group."""
    if groups is None:
        return solve([], None)
    a = groups[0]
    best, best_value = None, np.inf
    for states in group_states(groups):
        rows = [(a[:, j], limit) for j, limit in enumerate(states) if limit is not None]
        w = solve(rows, lambda w: meets_groups(groups, w))
        if w is not None and objective(w) < best_value:
            best, best_value = w, objective(w)
    return best


def long_only_grouped(k, c, e, b, lower=None, upper=None, groups=None) -> np.ndarray | None:
    """long_only with the groups' limits too, each active group's total as one more column of E."""
    def solve(rows, check):
        e_all = np.column_stack([e] + [column for column, _ in rows])
        b_all = np.concatenate([b, [limit for _, limit in rows]])
        return long_only(k, c, e_all, b_all, lower, upper, check)
    return grouped(solve, groups, lambda w: 0.5 * w @ k @ w - c @ w)


def groups_infeasible(lower: np.ndarray, upper: np.ndarray, groups) -> bool:
    """Whether no portfolio summing to 1 within the bounds meets every group, from
    scipy.optimize.linprog."""
    a, group_lower, group_upper = groups
    n = len(lower)
    a_ub = np.vstack([a.T, -a.T])
    b_ub = np.concatenate([np.minimum(group_upper, 1.0), -group_lower])
    box = list(zip(lower, np.minimum(upper, 1.0)))
    result = linprog(np.zeros(n), A_ub=a_ub, b_ub=b_ub, A_eq=np.ones((1, n)), b_eq=[1.0], bounds=box, method="highs")
    return result.status == 2


def group_rows(groups, extra: int = 0):
    """The groups as linprog's A_ub and b_ub over the weights and `extra` more variables, or
    (None, None) without groups."""
    if groups is None:
        return None, None
    a, lower, upper = groups
    r = a.shape[1]
    a_ub = np.vstack([np.hstack([a.T, np.zeros((r, extra))]), np.hstack([-a.T, np.zeros((r, extra))])])
    return a_ub, np.concatenate([np.minimum(upper, 1.0), -lower])


def add_groups(frontier, groups) -> None:
    """The groups as PyPortfolioOpt constraints: through add_sector_constraints when no asset
    is in two, otherwise one constraint per limit."""
    if groups is None:
        return
    a, lower, upper = groups
    if np.all(a.sum(axis=1) <= 1):
        mapper = {i: f"group{np.argmax(a[i])}" if a[i].any() else "none" for i in range(a.shape[0])}
        names = [f"group{j}" for j in range(a.shape[1])]
        frontier.add_sector_constraints(mapper, dict(zip(names, lower)), dict(zip(names, np.minimum(upper, 1.0))))
        return
    for j in range(a.shape[1]):
        column, low, high = a[:, j], lower[j], min(upper[j], 1.0)
        frontier.add_constraint(lambda w, column=column, low=low: column @ w >= low)
        frontier.add_constraint(lambda w, column=column, high=high: column @ w <= high)


def weight_bounds(params: dict, n: int) -> tuple[np.ndarray, np.ndarray] | None:
    """The case's weight bounds, from `bounds` for every asset or per-asset `lower_bounds` and
    `upper_bounds`, or None."""
    if "bounds" in params:
        lower, upper = params["bounds"]
        return np.full(n, float(lower)), np.full(n, float(upper))
    if "lower_bounds" in params:
        return np.array(params["lower_bounds"], dtype=float), np.array(params["upper_bounds"], dtype=float)
    return None


def weight_bounds_or_default(params: dict, n: int) -> tuple[np.ndarray, np.ndarray] | None:
    """weight_bounds, but with groups and no bounds the default long-only bounds, as cutup puts
    groups alone on WeightBounds::default()."""
    bounds = weight_bounds(params, n)
    if bounds is None and "groups" in params:
        return np.zeros(n), np.ones(n)
    return bounds


def infeasible(bounds: tuple[np.ndarray, np.ndarray]) -> bool:
    lower, upper = bounds
    return lower.sum() > 1.0 + 1e-12 or upper.sum() < 1.0 - 1e-12


def return_range(mu: np.ndarray, bounds: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
    """The lowest and highest expected return of a portfolio summing to 1 within the bounds,
    from two linear programs."""
    return range_ends(mu, bounds)[:2]


def end_rounding(mu: np.ndarray, lower: np.ndarray, upper: np.ndarray, highest: bool) -> float:
    """How far past an end of the range a target is within rounding of it: 1e-12 of Σ|μᵢwᵢ|
    for the end's portfolio, filled greedily in order of expected return, plus |μₖ| for the
    next asset in that order with room left and not tied with the last one raised, which a
    target just inside the end moves weight into."""
    order = np.argsort(-mu if highest else mu, kind="stable")
    w, left, margin = lower.astype(float).copy(), 1.0 - lower.sum(), None
    for i in order:
        if left <= 0.0:
            break
        raise_by = min(upper[i] - lower[i], left)
        if raise_by > 0.0:
            w[i] += raise_by
            left -= raise_by
            margin = mu[i]
    nxt = next((abs(mu[i]) for i in order if w[i] < upper[i] and mu[i] != margin), 0.0)
    return 1e-12 * (float(np.abs(mu * w).sum()) + nxt)


def range_ends(mu: np.ndarray, bounds: tuple[np.ndarray, np.ndarray] | None, groups=None):
    """The lowest and highest expected return within the bounds, or long-only without them,
    and each end's rounding, from end_rounding, or with groups group_end_rounding. The bounds
    are resolved as cutup resolves them: each cap lowered to what the other floors leave."""
    n = len(mu)
    lower, upper = bounds if bounds is not None else (np.zeros(n), np.ones(n))
    upper = np.minimum(upper, 1.0 - (lower.sum() - lower))
    box = list(zip(lower, upper))
    a_ub, b_ub = group_rows(groups)
    budget = {"A_eq": np.ones((1, n)), "b_eq": [1.0], "A_ub": a_ub, "b_ub": b_ub, "bounds": box}
    lowest, highest = linprog(mu, **budget), linprog(-mu, **budget)
    if lowest.status != 0 or highest.status != 0:
        raise ValueError(f"linprog failed: {lowest.message} / {highest.message}")
    if groups is None:
        low, high = end_rounding(mu, lower, upper, False), end_rounding(mu, lower, upper, True)
    else:
        low, high = group_end_rounding(mu, lowest, lower, upper), group_end_rounding(mu, highest, lower, upper)
    return float(lowest.fun), float(-highest.fun), low, high


def group_end_rounding(mu: np.ndarray, result, lower: np.ndarray, upper: np.ndarray) -> float:
    """end_rounding with groups, from linprog's solution at an end: 1e-12 of Σ|μᵢwᵢ|, plus
    |μₖ| for the asset k at its lower bound with room above it whose reduced cost, from the
    marginals HiGHS reports, is least."""
    w = result.x
    reduced = np.abs(result.lower.marginals)
    at_floor = [j for j in range(len(mu)) if abs(w[j] - lower[j]) <= 1e-12 and w[j] < upper[j]]
    nxt = abs(mu[min(at_floor, key=lambda j: reduced[j])]) if at_floor else 0.0
    return 1e-12 * (float(np.abs(mu * w).sum()) + nxt)


def out_of_range(ends: tuple[float, float, float, float], target: float) -> bool:
    """Whether `target` is past either of range_ends' ends by more than its rounding."""
    lowest, highest, low, high = ends
    return not lowest - low <= target <= highest + high


def long_only_min_variance(cov: np.ndarray, params: dict) -> np.ndarray | str:
    n = cov.shape[0]
    bounds = weight_bounds_or_default(params, n)
    if bounds is None:
        return long_only(cov, np.zeros(n), np.ones((n, 1)), np.array([1.0]))
    if infeasible(bounds):
        return "InfeasibleBounds"
    groups = weight_groups(params, n)
    if groups is not None and groups_infeasible(*bounds, groups):
        return "InfeasibleGroups"
    weights = long_only_grouped(cov, np.zeros(n), np.ones((n, 1)), np.array([1.0]), *bounds, groups)
    cross_check(cov, None, bounds, weights, lambda frontier: frontier.min_volatility(), groups)
    return weights


def long_only_mean_variance(cov: np.ndarray, mu: np.ndarray, params: dict) -> np.ndarray | str:
    n = cov.shape[0]
    bounds = weight_bounds_or_default(params, n)
    if bounds is not None and infeasible(bounds):
        return "InfeasibleBounds"
    bounds_or_none = bounds or (None, None)
    if "risk_aversion" in params:
        gamma = params["risk_aversion"]
        groups = weight_groups(params, n)
        if groups is not None and groups_infeasible(*bounds, groups):
            return "InfeasibleGroups"
        weights = long_only_grouped(gamma * cov, mu, np.ones((n, 1)), np.array([1.0]), *bounds_or_none, groups)
        if bounds is not None:
            cross_check(cov, mu, bounds, weights, lambda frontier: frontier.max_quadratic_utility(gamma), groups)
        return weights
    target = params["target_return"]
    groups = weight_groups(params, n)
    if groups is not None and groups_infeasible(*bounds, groups):
        return "InfeasibleGroups"
    ends = range_ends(mu, bounds, groups)
    if out_of_range(ends, target):
        return "TargetReturnOutOfRange"
    lowest, highest = ends[:2]
    target = min(max(target, lowest), highest)
    weights = long_only_grouped(cov, np.zeros(n), np.column_stack([np.ones(n), mu]), np.array([1.0, target]), *bounds_or_none, groups)
    # PyPortfolioOpt only accepts targets strictly inside the range.
    if bounds is not None and lowest < target < highest:
        cross_check(cov, mu, bounds, weights, lambda frontier: frontier.efficient_return(target), groups)
    return weights


def cross_check(cov, mu, bounds, weights, optimize, groups=None) -> None:
    """Checks bounded weights against PyPortfolioOpt's EfficientFrontier with the same
    weight bounds, which solves the problem with cvxpy. That solver is only accurate to
    about 1e-6, so this catches a wrong reference rather than setting the fixture. It's
    skipped when Σ itself is badly conditioned, as when volatilities are orders of
    magnitude apart: cvxpy's absolute tolerances can't tell such variances apart."""
    if np.linalg.cond(cov) > 1e8:
        return
    lower, upper = bounds
    # With groups, cvxpy's default solver stops well short of optimum at these variances'
    # scale, so Clarabel at tight tolerances, as for rebalancing.
    solver = {} if groups is None else {"solver": "CLARABEL", "solver_options": {"tol_gap_abs": 1e-12, "tol_gap_rel": 1e-12, "tol_feas": 1e-12, "max_iter": 500}}
    frontier = EfficientFrontier(mu, cov, weight_bounds=list(zip(lower, np.minimum(upper, 1.0))), **solver)
    add_groups(frontier, groups)
    optimize(frontier)
    theirs = np.array(list(frontier.weights))
    # efficient_return asks for a return of at least the target, which only matches an
    # equality where the target is above the minimum variance portfolio's return.
    if mu is not None and abs(theirs @ mu - weights @ mu) > 1e-9 * np.abs(mu).max():
        return
    if np.abs(theirs - weights).max() > 1e-5:
        raise ValueError(f"PyPortfolioOpt disagrees: {theirs} vs {weights}")


def risk_aversion(cov: np.ndarray, mu: np.ndarray, gamma: float) -> np.ndarray | str:
    n = cov.shape[0]
    ones = np.ones(n)
    if well_conditioned(cov):
        inv_ones = solve(cov, ones)
        inv_mu = solve(cov, mu)
        a, b = ones @ inv_ones, ones @ inv_mu
        eta = (b - gamma) / a
        return (inv_mu - eta * inv_ones) / gamma
    # Unbounded when some variance-free change to the portfolio raises expected return.
    if free_fraction(cov, mu) > 1e-9:
        return "Unbounded"
    return kkt_min_norm(gamma * cov, mu, ones[:, None], np.array([1.0]))


def target_return(cov: np.ndarray, mu: np.ndarray, target: float) -> np.ndarray | str:
    n = cov.shape[0]
    ones = np.ones(n)
    # With every expected return equal (relative to their size), only that return can
    # be targeted.
    scale = np.abs(mu).max()
    if np.ptp(mu) <= 1e-12 * scale and abs(target - mu.mean()) > 1e-12 * max(scale, abs(target)):
        return "DegenerateExpectedReturns"
    if well_conditioned(cov):
        inv_ones = solve(cov, ones)
        inv_mu = solve(cov, mu)
        a, b, c = ones @ inv_ones, ones @ inv_mu, mu @ inv_mu
        d = a * c - b * b
        return ((c - b * target) * inv_ones + (a * target - b) * inv_mu) / d
    return kkt_min_norm(cov, np.zeros(n), np.column_stack([ones, mu]), np.array([1.0, target]))


def volatility(cov: np.ndarray, w: np.ndarray) -> float:
    """sqrt(wᵀΣw) in correlation units, so assets of very different scales stay accurate."""
    d = np.sqrt(np.diag(cov))
    u = w * d
    return float(np.sqrt(max(u @ correlation(cov) @ u, 0.0)))


def below_floor(sigma: float, floor: float) -> bool:
    return sigma < floor * (1.0 - 1e-12)


def target_volatility(cov: np.ndarray, mu: np.ndarray, sigma: float) -> np.ndarray | str:
    """The long-short portfolio with the highest expected return at a volatility of at most
    σ, or the error cutup should return."""
    n = cov.shape[0]
    ones = np.ones(n)
    minimum = min_variance(cov)
    floor = volatility(cov, minimum)
    if below_floor(sigma, floor):
        return "TargetVolatilityOutOfRange"
    sigma = max(sigma, floor)
    scale = np.abs(mu).max()
    if np.ptp(mu) <= 1e-12 * scale:
        return minimum
    if well_conditioned(cov):
        inv_ones = solve(cov, ones)
        inv_mu = solve(cov, mu)
        a, b, c = ones @ inv_ones, ones @ inv_mu, mu @ inv_mu
        d = a * c - b * b
        rho = b / a + np.sqrt(max(d * (a * sigma * sigma - 1.0), 0.0)) / a
        return target_return(cov, mu, rho)
    # Some change to the portfolio that adds no variance adds expected return.
    if free_fraction(cov, mu) > 1e-9:
        return "Unbounded"
    direction = kkt_min_norm(cov, np.zeros(n), np.column_stack([ones, mu]), np.array([0.0, 1.0]))
    step = np.sqrt((sigma - floor) * (sigma + floor)) / volatility(cov, direction)
    return minimum + step * direction


def long_only_target_volatility(cov: np.ndarray, mu: np.ndarray, params: dict) -> np.ndarray | str:
    """The long-only portfolio within the case's bounds with the highest expected return at a
    volatility of at most σ, or the error cutup should return."""
    n = cov.shape[0]
    sigma = params["target_volatility"]
    bounds = weight_bounds_or_default(params, n)
    if bounds is not None and infeasible(bounds):
        return "InfeasibleBounds"
    groups = weight_groups(params, n)
    if groups is not None and groups_infeasible(*bounds, groups):
        return "InfeasibleGroups"
    bounds_or_none = bounds or (None, None)
    budget = (np.ones((n, 1)), np.array([1.0]))
    minimum = long_only_grouped(cov, np.zeros(n), *budget, *bounds_or_none, groups)
    floor = volatility(cov, minimum)
    if below_floor(sigma, floor):
        return "TargetVolatilityOutOfRange"

    def at(rho: float) -> np.ndarray:
        return long_only_grouped(cov, np.zeros(n), np.column_stack([np.ones(n), mu]), np.array([1.0, rho]), *bounds_or_none, groups)

    highest = mu.max() if bounds is None else range_ends(mu, bounds, groups)[1]
    top = at(highest)
    if volatility(cov, top) <= sigma:
        weights = top
    else:
        low = float(mu @ minimum)
        rho = brentq(lambda r: volatility(cov, at(r)) - sigma, low, highest, xtol=1e-18, rtol=4 * np.finfo(float).eps, maxiter=500)
        weights = at(rho)
    # With every expected return equal, any portfolio within the volatility is optimal, and so
    # is any at the top within it, where the grouped cases' tied assets can split either way.
    at_top = groups is not None and volatility(cov, top) <= sigma
    if np.linalg.cond(cov) <= 1e8 and np.ptp(mu) > 1e-12 * np.abs(mu).max() and not at_top:
        lower, upper = bounds if bounds is not None else (np.zeros(n), np.ones(n))
        solver = {} if groups is None else {"solver": "CLARABEL", "solver_options": {"tol_gap_abs": 1e-12, "tol_gap_rel": 1e-12, "tol_feas": 1e-12, "max_iter": 500}}
        frontier = EfficientFrontier(mu, cov, weight_bounds=list(zip(lower, np.minimum(upper, 1.0))), **solver)
        add_groups(frontier, groups)
        frontier.efficient_risk(sigma)
        theirs = np.array(list(frontier.weights))
        # cvxpy meets the volatility constraint only to its tolerance, which moves the weights
        # more than a fixed return does.
        if np.abs(theirs - weights).max() > 1e-4:
            raise ValueError(f"PyPortfolioOpt disagrees on target volatility {sigma}: {theirs} vs {weights}")
    return weights


def frontier_ends(cov: np.ndarray, mu: np.ndarray, params: dict, long_short: bool):
    """The minimum variance portfolio, its expected return and the highest on the frontier,
    which has only that one point if the two are within 1e-12 of their size."""
    n = cov.shape[0]
    if long_short:
        minimum, highest = min_variance(cov), mu.max()
    else:
        bounds = weight_bounds_or_default(params, n)
        groups = weight_groups(params, n)
        minimum = long_only_grouped(cov, np.zeros(n), np.ones((n, 1)), np.array([1.0]), *(bounds or (None, None)), groups)
        highest = mu.max() if bounds is None else range_ends(mu, bounds, groups)[1]
    lowest = float(mu @ minimum)
    highest = max(float(highest), lowest)
    one_point = not highest - lowest > 1e-12 * max(abs(lowest), abs(highest))
    return minimum, lowest, highest, one_point


def frontier(cov: np.ndarray, mu: np.ndarray, params: dict, long_short: bool) -> np.ndarray | str:
    """Point `point` of `points` on the efficient frontier: the minimum variance portfolio,
    then the least-variance portfolios at returns evenly spaced up to the highest."""
    n = cov.shape[0]
    bounds = None if long_short else weight_bounds_or_default(params, n)
    if bounds is not None and infeasible(bounds):
        return "InfeasibleBounds"
    groups = None if long_short else weight_groups(params, n)
    if groups is not None and groups_infeasible(*bounds, groups):
        return "InfeasibleGroups"
    minimum, lowest, highest, one_point = frontier_ends(cov, mu, params, long_short)
    point = params["point"]
    if point == 0:
        return minimum
    if one_point:
        raise ValueError(f"a frontier of one point has no point {point}")
    t = point / (params["points"] - 1)
    rho = lowest * (1.0 - t) + highest * t
    if long_short:
        weights = target_return(cov, mu, rho)
        lower, upper = None, None
    else:
        lower, upper = bounds or (np.zeros(n), np.ones(n))
        weights = long_only_grouped(cov, np.zeros(n), np.column_stack([np.ones(n), mu]), np.array([1.0, rho]), lower, upper, groups)
    # PyPortfolioOpt only accepts targets below the highest return, and its absolute
    # tolerances can't tell apart variances of badly conditioned covariances.
    if rho < highest and np.linalg.cond(cov) <= 1e8:
        # Long-short, PyPortfolioOpt needs bounds to find the highest return it accepts, so
        # these are ten times wider than any weight, where they can't bind.
        wide = 10.0 * max(np.abs(weights).max(), 1.0)
        box = [(-wide, wide)] * n if long_short else list(zip(lower, np.minimum(upper, 1.0)))
        # cvxpy's default for a quadratic program, OSQP, is accurate only to about 1e-3 in the
        # weights here, so this asks an interior-point solver for 1e-12.
        tight = {"tol_gap_abs": 1e-12, "tol_gap_rel": 1e-12, "tol_feas": 1e-12}
        ef = EfficientFrontier(mu, cov, weight_bounds=box, solver="CLARABEL", solver_options=tight)
        add_groups(ef, groups)
        ef.efficient_return(rho)
        theirs = np.array(list(ef.weights))
        if np.abs(theirs - weights).max() > 1e-6 * max(np.abs(weights).max(), 1.0):
            raise ValueError(f"PyPortfolioOpt disagrees on the frontier at {rho}: {theirs} vs {weights}")
    return weights


def max_sharpe(cov: np.ndarray, mu: np.ndarray, risk_free_rate: float) -> np.ndarray | str:
    """The tangency portfolio, or the error cutup should return.

    Expected errors are decided from first principles: the minimum variance portfolio (from
    min_variance above) and its variance and return, and the null space of Σ from NumPy's
    SVD. Nothing here runs cutup's algorithm.
    """
    n = cov.shape[0]
    excess = mu - risk_free_rate
    w_mvp = min_variance(cov)
    r_mvp = float(w_mvp @ mu)
    u_mvp = np.sqrt(np.diag(cov)) * w_mvp

    # A fully invested portfolio with zero variance is the minimum variance portfolio.
    if u_mvp @ correlation(cov) @ u_mvp <= 1e-12 * (u_mvp @ u_mvp):
        return "Unbounded" if r_mvp > risk_free_rate else "RiskFreeRateTooHigh"
    # A variance-free, budget-neutral change that adds expected return.
    if free_fraction(cov, excess) > 1e-9:
        return "Unbounded"
    if risk_free_rate >= r_mvp - 1e-10 * np.abs(w_mvp * mu).sum():
        return "RiskFreeRateTooHigh"
    z = solve(cov, excess) if well_conditioned(cov) else pinv(cov, excess)
    return z / z.sum()


def long_only_max_ratio(cov: np.ndarray, a: np.ndarray) -> np.ndarray | None:
    """Maximizes aᵀw / sqrt(wᵀΣw) over long-only w summing to 1, for a with a positive
    entry, or None when the ratio is unbounded."""
    n = cov.shape[0]
    # The highest aᵀw of a long-only portfolio w = D⁻¹Nz, for N the null space of the
    # correlation matrix: in correlation units u = Dw, the objective is (D⁻¹a)ᵀu and the
    # budget (D⁻¹1)ᵀu, each divided by its largest entry.
    d = np.sqrt(np.diag(cov))
    values, vectors = np.linalg.eigh(correlation(cov))
    null = vectors[:, values <= n * np.finfo(float).eps * values.max()]
    if null.shape[1] > 0:
        earned, budget = a / d, 1.0 / d
        zero_variance = linprog(
            -(earned / np.abs(earned).max()) @ null,
            A_ub=-null,
            b_ub=np.zeros(n),
            A_eq=((budget / budget.max()) @ null)[None, :],
            b_eq=[1.0],
            bounds=(None, None),
        )
        if zero_variance.status not in (0, 2):
            raise ValueError(f"linprog failed: {zero_variance.message}")
        if zero_variance.status == 0:
            w = null @ zero_variance.x / d
            if a @ (w / w.sum()) > 1e-9 * np.abs(a).max():
                return None
    y = long_only(cov, np.zeros(n), a[:, None], np.array([1.0]))
    return y / y.sum()


def long_only_max_sharpe(cov: np.ndarray, mu: np.ndarray, risk_free_rate: float) -> np.ndarray | str:
    excess = mu - risk_free_rate
    if np.all(excess <= 1e-10 * np.maximum(abs(risk_free_rate), np.abs(mu))):
        return "NoPositiveExcessReturn"
    weights = long_only_max_ratio(cov, excess)
    return "Unbounded" if weights is None else weights


def max_diversification(cov: np.ndarray) -> np.ndarray | str:
    weights = long_only_max_ratio(cov, np.sqrt(np.diag(cov)))
    return "SingularCovariance" if weights is None else weights


def min_variance_return(cov: np.ndarray, mu: np.ndarray) -> float:
    return float(min_variance(cov) @ mu)


def hrp(returns: np.ndarray, linkage: str, params: dict) -> np.ndarray:
    if "shrinkage" not in params and "regularization" not in params:
        weights = HRPOpt(pd.DataFrame(returns)).optimize(linkage_method=linkage)
        return np.array([weights[i] for i in range(returns.shape[1])])
    weights = hierarchical(returns, "HRP", linkage, None, params)
    cross_check_hrp(returns, linkage, params, weights)
    return weights


def hierarchical_covariance(returns: np.ndarray, params: dict) -> dict:
    """riskfolio-lib's arguments for the covariance that splits HRP's or HERC's weight.

    Shrinkage alone goes through its own method_cov="shrunk", sklearn's ShrunkCovariance.
    That divides by n rather than n − 1, which HRP and HERC weights don't depend on, since
    scaling the covariance scales every variance alike. Regularization does depend on scale,
    so it goes through custom_cov, with the n − 1 matrix adjusted in NumPy.
    """
    shrinkage, regularization = params.get("shrinkage"), params.get("regularization")
    if shrinkage is None and regularization is None:
        return {}
    if regularization is None:
        return {"method_cov": "shrunk", "dict_cov": {"alpha": shrinkage}}
    cov = adjust(np.cov(returns, rowvar=False), shrinkage, regularization)
    columns = [str(i) for i in range(returns.shape[1])]
    return {"method_cov": "custom_cov", "custom_cov": pd.DataFrame(cov, index=columns, columns=columns)}


def hierarchical(returns: np.ndarray, model: str, linkage: str, clusters: int | None, params: dict) -> np.ndarray:
    """riskfolio-lib's HRP or HERC with rm="MV". The hierarchy is built on the Pearson
    correlations of the returns, whatever the covariance. leaf_order=False keeps the tree's
    plain leaf order, which cutup and HRPOpt use; riskfolio-lib's default reorders the
    leaves with SciPy's optimal_leaf_ordering, which moves HRP's midpoint splits."""
    data = pd.DataFrame(returns, columns=[str(i) for i in range(returns.shape[1])])
    weights = riskfolio.HCPortfolio(returns=data).optimization(
        model=model,
        codependence="pearson",
        rm="MV",
        linkage=linkage,
        k=clusters,
        leaf_order=False,
        **hierarchical_covariance(returns, params),
    )
    return weights["weights"].to_numpy()


def cross_check_hrp(returns: np.ndarray, linkage: str, params: dict, weights: np.ndarray) -> None:
    """Checks HRP with an adjusted covariance against PyPortfolioOpt's HRPOpt steps.
    HRPOpt(returns, cov_matrix=..) ignores cov_matrix when it has the returns, and given
    only the covariance it clusters on that covariance's correlations, so its clustering
    and bisection are run here on the sample correlations and the adjusted covariance."""
    frame = pd.DataFrame(returns)
    corr = frame.corr()
    distance = np.sqrt(np.clip((1.0 - corr) / 2.0, a_min=0.0, a_max=1.0))
    clusters = sch.linkage(ssd.squareform(distance, checks=False), linkage)
    order = corr.index[HRPOpt._get_quasi_diag(clusters)].tolist()
    cov = adjust(np.cov(returns, rowvar=False), params.get("shrinkage"), params.get("regularization"))
    theirs = HRPOpt._raw_hrp_allocation(pd.DataFrame(cov), order).sort_index().to_numpy()
    if np.abs(theirs - weights).max() > 1e-12:
        raise ValueError(f"PyPortfolioOpt disagrees: {theirs} vs {weights}")


def risk_parity(cov: np.ndarray, budgets: np.ndarray) -> np.ndarray | str:
    """The risk budgeting portfolio, or the error cutup should return.

    Each coordinate step solves Σᵢᵢ yᵢ² + (Σy − Σᵢᵢ yᵢ)ᵢ yᵢ − bᵢ = 0 for yᵢ > 0, which
    minimizes ½ yᵀΣy − bᵀ ln y in that coordinate. When a long-only portfolio has zero
    variance there is no minimum.

    It runs on the correlation matrix in units u = diag(σ)y, where the risk contributions
    are the same, and divides by the volatilities at the end.
    """
    n = cov.shape[0]
    volatilities = np.sqrt(np.diag(cov))
    cov = correlation(cov)
    budgets = budgets / budgets.sum()
    # min dᵀΣd over long-only d summing to 1, as a least-squares problem in Σ's square root.
    values, vectors = np.linalg.eigh(cov)
    root = np.sqrt(np.clip(values, 0.0, None))[:, None] * vectors.T
    weight = 1e4
    d, _ = nnls(np.vstack([root, weight * np.ones(n)]), np.r_[np.zeros(n), weight])
    if d @ cov @ d <= 1e-12:
        return "SingularCovariance"

    y = 1.0 / np.sqrt(np.diag(cov))
    y /= np.sqrt(y @ cov @ y)
    for _ in range(100_000):
        previous = y.copy()
        for i in range(n):
            c = cov[i] @ y - cov[i, i] * y[i]
            y[i] = (-c + np.sqrt(c * c + 4.0 * cov[i, i] * budgets[i])) / (2.0 * cov[i, i])
        if np.max(np.abs(y - previous) / y) < 1e-14:
            w = y / volatilities
            return w / w.sum()
    raise ValueError("coordinate descent didn't converge")


def herc(returns: np.ndarray, linkage: str, clusters: int | None, params: dict) -> np.ndarray:
    return hierarchical(returns, "HERC", linkage, clusters, params)


def kinked(
    k: np.ndarray,
    c: np.ndarray,
    current: np.ndarray,
    costs: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    cap: float | None,
    target: tuple[np.ndarray, float] | None = None,
    net: np.ndarray | None = None,
    rows=(),
    check=None,
) -> np.ndarray | None:
    """Minimizes ½wᵀKw − cᵀw + Σᵢ costsᵢ|wᵢ − currentᵢ| subject to 1ᵀw = 1, l ≤ w ≤ u, with a
    target (μ, ρ) μᵀw = ρ, and with a cap Σᵢ|wᵢ − currentᵢ| ≤ cap, by support enumeration
    over five states per asset. With `net`, per-asset costs cᵢ, the target is instead a net
    return μᵀw − Σᵢ cᵢ|wᵢ − currentᵢ| ≥ ρ. On a support that's linear, so each support has a
    candidate without it and one with it as an equality. `rows`, pairs (a, limit), hold aᵀw at
    the limit, and `check`, if given, must accept a candidate too."""
    n = len(c)
    # 0: lower bound, 1: upper bound, 2: at current, 3: free above it, 4: free below it.
    def choices(i):
        out = []
        if np.isfinite(lower[i]):
            out.append(0)
        if np.isfinite(upper[i]) and upper[i] > lower[i]:
            out.append(1)
        if lower[i] <= current[i] <= upper[i]:
            out.append(2)
        if current[i] < upper[i] and upper[i] > lower[i]:
            out.append(3)
        if current[i] > lower[i] and upper[i] > lower[i]:
            out.append(4)
        return out

    def objective(w):
        return 0.5 * w @ k @ w - c @ w + costs @ np.abs(w - current)

    best, best_value = None, np.inf
    for states in itertools.product(*(choices(i) for i in range(n))):
        free = [i for i in range(n) if states[i] >= 3]
        held = [i for i in range(n) if states[i] < 3]
        w = np.zeros(n)
        for i in held:
            w[i] = (lower[i], upper[i], current[i])[states[i]]
        sign = np.array([1.0 if states[i] == 3 else -1.0 for i in free])
        options = [(capped, netted) for capped in ([False, True] if cap is not None else [False]) for netted in ([False, True] if net is not None else [False])]
        for capped, netted in options:
            if not free:
                candidates = [w.copy()]
            else:
                columns = [np.ones(len(free))]
                rhs = [1.0 - w[held].sum()]
                if target is not None and net is None:
                    columns.append(target[0][free])
                    rhs.append(target[1] - target[0][held] @ w[held])
                if netted:
                    mu, rho = target
                    # μᵀw − Σ_held cᵢ|wᵢ − currentᵢ| − Σ_free cᵢ sᵢ (wᵢ − currentᵢ) = ρ.
                    columns.append(mu[free] - net[free] * sign)
                    rhs.append(rho - mu[held] @ w[held] + net[held] @ np.abs(w[held] - current[held]) - (net[free] * sign) @ current[free])
                if capped:
                    columns.append(sign)
                    rhs.append(cap - np.abs(w[held] - current[held]).sum() + sign @ current[free])
                for column, limit in rows:
                    columns.append(column[free])
                    rhs.append(limit - column[held] @ w[held])
                e = np.column_stack(columns)
                m = e.shape[1]
                kkt = np.block([[k[np.ix_(free, free)], e], [e.T, np.zeros((m, m))]])
                linear = c[free] - sign * costs[free] - k[np.ix_(free, held)] @ w[held]
                solution, *_ = np.linalg.lstsq(kkt, np.concatenate([linear, rhs]), rcond=None)
                candidate = w.copy()
                candidate[free] = solution[: len(free)]
                candidates = [candidate]
            for candidate in candidates:
                tolerance = 1e-12 * max(1.0, np.abs(candidate).max())
                if abs(candidate.sum() - 1.0) > 1e-9:
                    continue
                if target is not None and net is None and abs(target[0] @ candidate - target[1]) > 1e-9 * np.abs(target[0]).max():
                    continue
                if net is not None and target[0] @ candidate - net @ np.abs(candidate - current) < target[1] - 1e-9 * np.abs(target[0]).max():
                    continue
                if np.any(candidate < lower - tolerance) or np.any(candidate > upper + tolerance):
                    continue
                moved = candidate[free] - current[free]
                if np.any(sign * moved < -tolerance):
                    continue
                if cap is not None and np.abs(candidate - current).sum() > cap + 1e-12:
                    continue
                if check is not None and not check(candidate):
                    continue
                value = objective(candidate)
                if value < best_value:
                    best, best_value = candidate, value
    return best


def rebalance(cov: np.ndarray, mu: np.ndarray, params: dict, mean_variance: bool) -> np.ndarray | str:
    """Min variance, wᵀΣw + κ‖w − w₀‖², or mean-variance, −μᵀw + (γ/2) wᵀΣw + κ‖w − w₀‖²
    + Σcᵢ|wᵢ − w₀ᵢ|, from current weights w₀, as ½wᵀKw − cᵀw plus the costs. With a target
    return ρ, mean-variance is wᵀΣw + κ‖w − w₀‖² subject to μᵀw = ρ, or with costs to a net
    return μᵀw − Σcᵢ|wᵢ − w₀ᵢ| ≥ ρ."""
    n = cov.shape[0]
    current = np.array(params["current_weights"], dtype=float)
    kappa = params.get("turnover_penalty", 0.0)
    cap = params.get("max_turnover")
    costs = params.get("transaction_costs", 0.0)
    costs = np.full(n, costs) if np.isscalar(costs) else np.array(costs, dtype=float)
    if params.get("long_short"):
        lower, upper = np.full(n, -np.inf), np.full(n, np.inf)
    else:
        bounds = weight_bounds(params, n)
        lower, upper = bounds if bounds is not None else (np.zeros(n), np.full(n, np.inf))
        # Each cap lowered to what the other floors leave, as cutup resolves them.
        upper = np.minimum(upper, 1.0 - (lower.sum() - lower))
    groups = weight_groups(params, n)
    if groups is not None and groups_infeasible(lower, upper, groups):
        return "InfeasibleGroups"
    target, net = None, None
    if mean_variance and "target_return" in params:
        rho = params["target_return"]
        if "transaction_costs" in params:
            # The cap is checked first, as only the budget limits it.
            if cap is not None and turnover_into_bounds(current, lower, upper, groups) > cap + 1e-12:
                return "InfeasibleTurnover"
            if rho > highest_net_return(current, mu, costs, lower, upper, cap, groups) + 1e-12:
                return "TargetReturnOutOfRange"
            net = costs
        elif np.all(np.isfinite(lower)):
            if out_of_range(range_ends(mu, (lower, upper), groups), rho):
                return "TargetReturnOutOfRange"
        target = (mu, rho)
        k, c = 2 * cov + 2 * kappa * np.eye(n), 2 * kappa * current
    elif mean_variance:
        gamma = params["risk_aversion"]
        k, c = gamma * cov + 2 * kappa * np.eye(n), mu + 2 * kappa * current
    else:
        k, c = 2 * cov + 2 * kappa * np.eye(n), 2 * kappa * current
    # With costs, the cap was checked above.
    if cap is not None and net is None:
        if target is None:
            minimum = turnover_into_bounds(current, lower, upper, groups)
        else:
            minimum = least_turnover(current, mu, target[1], lower, upper, groups)
        if minimum > cap + 1e-12:
            return "InfeasibleTurnover"
    # With a target, costs only count against its net return.
    charged = np.zeros(n) if target is not None else costs
    def objective(w):
        return 0.5 * w @ k @ w - c @ w + charged @ np.abs(w - current)

    weights = grouped(lambda rows, check: kinked(k, c, current, charged, lower, upper, cap, target, net, rows, check), groups, objective)
    cross_check_rebalance(cov, mu, current, kappa, costs, cap, lower, upper, weights, params if mean_variance else None, groups)
    return weights


def turnover_into_bounds(current: np.ndarray, lower: np.ndarray, upper: np.ndarray, groups=None) -> float:
    """The least turnover from current to a portfolio summing to 1 within the bounds: clip each
    weight into its bounds, then trade what that leaves over or short of 1. With groups, from
    scipy.optimize.linprog over w and the purchases and sales w − current = p − s."""
    if groups is not None:
        n = len(current)
        a, group_lower, group_upper = groups
        a_eq = np.vstack([
            np.hstack([np.eye(n), -np.eye(n), np.eye(n)]),
            np.concatenate([np.ones(n), np.zeros(2 * n)]),
        ])
        a_ub = np.vstack([np.hstack([a.T, np.zeros((a.shape[1], 2 * n))]), np.hstack([-a.T, np.zeros((a.shape[1], 2 * n))])])
        b_ub = np.concatenate([np.minimum(group_upper, 1.0), -group_lower])
        box = list(zip(lower, upper)) + [(0, None)] * (2 * n)
        tight = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
        cost = np.concatenate([np.zeros(n), np.ones(2 * n)])
        result = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=np.concatenate([current, [1.0]]), bounds=box, method="highs", options=tight)
        if result.status != 0:
            raise ValueError(f"turnover into groups: {result.message}")
        return result.fun
    clipped = np.clip(current, lower, upper)
    return np.abs(clipped - current).sum() + abs(1.0 - clipped.sum())


def highest_net_return(current: np.ndarray, mu: np.ndarray, costs: np.ndarray, lower: np.ndarray, upper: np.ndarray, cap: float | None, groups=None) -> float:
    """The highest μᵀw − Σᵢ cᵢ|wᵢ − currentᵢ| over portfolios summing to 1 within the bounds
    and the cap, from scipy.optimize.linprog over w and the purchases and sales
    w − current = p − s, or infinity if it's unbounded."""
    n = len(current)
    c = np.concatenate([-mu, costs, costs])
    a_eq = np.vstack([
        np.hstack([np.eye(n), -np.eye(n), np.eye(n)]),
        np.concatenate([np.ones(n), np.zeros(2 * n)]),
    ])
    b_eq = np.concatenate([current, [1.0]])
    a_ub = None if cap is None else np.concatenate([np.zeros(n), np.ones(2 * n)])[None, :]
    b_ub = None if cap is None else [cap]
    group_a, group_b = group_rows(groups, 2 * n)
    if group_a is not None:
        a_ub = group_a if a_ub is None else np.vstack([a_ub, group_a])
        b_ub = group_b if b_ub is None else np.concatenate([b_ub, group_b])
    box = [(None if np.isinf(l) else l, None if np.isinf(u) else u) for l, u in zip(lower, upper)] + [(0, None)] * (2 * n)
    tight = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
    result = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=box, method="highs", options=tight)
    if result.status == 3:
        return np.inf
    if result.status != 0:
        raise ValueError(f"highest net return: {result.message}")
    return -result.fun


def least_turnover(current: np.ndarray, mu: np.ndarray, rho: float, lower: np.ndarray, upper: np.ndarray, groups=None) -> float:
    """The least Σᵢ|wᵢ − currentᵢ| over portfolios summing to 1 with μᵀw = ρ within the bounds,
    from scipy.optimize.linprog over w and the purchases and sales w − current = p − s."""
    n = len(current)
    c = np.concatenate([np.zeros(n), np.ones(2 * n)])
    a_eq = np.vstack([
        np.hstack([np.eye(n), -np.eye(n), np.eye(n)]),
        np.concatenate([np.ones(n), np.zeros(2 * n)]),
        np.concatenate([mu, np.zeros(2 * n)]),
    ])
    b_eq = np.concatenate([current, [1.0, rho]])
    box = [(None if np.isinf(l) else l, None if np.isinf(u) else u) for l, u in zip(lower, upper)] + [(0, None)] * (2 * n)
    tight = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
    a_ub, b_ub = group_rows(groups, 2 * n)
    result = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=box, method="highs", options=tight)
    if result.status != 0:
        raise ValueError(f"least turnover: {result.message}")
    return result.fun


def cross_check_rebalance(cov, mu, current, kappa, costs, cap, lower, upper, weights, mean_variance, groups=None) -> None:
    """Checks a rebalance against PyPortfolioOpt on cvxpy, with Clarabel at tight
    tolerances, to 1e-6. Unlike the other cross-checks it holds even on near_singular4."""
    bounds = [(None if np.isinf(l) else l, None if np.isinf(u) else u) for l, u in zip(lower, upper)]
    # Clarabel at tight tolerances: at its defaults it stops about 2e-5 short at the kinks.
    tight = {"tol_gap_abs": 1e-12, "tol_gap_rel": 1e-12, "tol_feas": 1e-12, "max_iter": 500}
    frontier = EfficientFrontier(mu, cov, weight_bounds=bounds, solver="CLARABEL", solver_options=tight)
    targeted = mean_variance is not None and "target_return" in mean_variance
    if np.any(costs > 0) and not targeted:
        frontier.add_objective(lambda w: cp.sum(cp.multiply(costs, cp.abs(w - current))))
    if kappa > 0:
        frontier.add_objective(lambda w: kappa * cp.sum_squares(w - current))
    if cap is not None:
        frontier.add_constraint(lambda w: cp.norm(w - current, 1) <= cap)
    add_groups(frontier, groups)
    if targeted and "transaction_costs" in mean_variance:
        rho = mean_variance["target_return"]
        frontier.add_constraint(lambda w: mu @ w - cp.sum(cp.multiply(costs, cp.abs(w - current))) >= rho)
        frontier.min_volatility()
    elif targeted:
        rho = mean_variance["target_return"]
        frontier.add_constraint(lambda w: mu @ w == rho)
        frontier.min_volatility()
    elif mean_variance is not None:
        frontier.max_quadratic_utility(mean_variance["risk_aversion"])
    else:
        frontier.min_volatility()
    theirs = np.array(list(frontier.weights))
    if np.abs(theirs - weights).max() > 1e-6:
        raise ValueError(f"PyPortfolioOpt disagrees: {theirs} vs {weights}")


def cvar(returns: np.ndarray, weights: np.ndarray, beta: float) -> float:
    """The average loss over the worst 1 − β of the scenarios, the last one in part."""
    losses = np.sort(-(returns @ weights))[::-1]
    cap = 1.0 / ((1.0 - beta) * len(losses))
    total, left = 0.0, 1.0
    for loss in losses:
        share = min(cap, left)
        total += share * loss
        left -= share
        if left <= 0:
            break
    return total


def min_cvar(returns: np.ndarray, params: dict, detail: dict | None = None) -> tuple[np.ndarray, float] | str:
    """minimize α + Σuₜ / ((1 − β)T) subject to uₜ ≥ −rₜᵀw − α, u ≥ 0, 1ᵀw = 1, the bounds,
    the groups, and μᵀw = ρ for a target, over x = (w, α, u). The primal, where cutup solves
    the dual. With `detail`, linprog's result is left in it under "result", for its
    marginals, and the cross-check is skipped: shadow_prices.py solves each case many times
    over, with a limit moved."""
    t, n = returns.shape
    beta = params.get("confidence", 0.95)
    bounds = weight_bounds_or_default(params, n)
    lower, upper = bounds if bounds is not None else (np.zeros(n), np.full(n, np.inf))
    if infeasible((lower, upper)):
        return "InfeasibleBounds"
    upper = np.minimum(upper, 1.0 - (lower.sum() - lower))
    groups = weight_groups(params, n)
    if groups is not None and groups_infeasible(lower, upper, groups):
        return "InfeasibleGroups"
    mu = returns.mean(axis=0)
    a_eq, b_eq = [np.concatenate([np.ones(n), [0.0], np.zeros(t)])], [1.0]
    if "target_return" in params:
        ends = range_ends(mu, (lower, upper), groups)
        target = params["target_return"]
        if out_of_range(ends, target):
            return "TargetReturnOutOfRange"
        lowest, highest = ends[:2]
        a_eq.append(np.concatenate([mu, [0.0], np.zeros(t)]))
        b_eq.append(min(max(target, lowest), highest))
    # −rₜᵀw − α − uₜ ≤ 0, then the groups' limits.
    a_ub = np.hstack([-returns, -np.ones((t, 1)), -np.eye(t)])
    b_ub = np.zeros(t)
    group_a, group_b = group_rows(groups, 1 + t)
    if group_a is not None:
        a_ub, b_ub = np.vstack([a_ub, group_a]), np.concatenate([b_ub, group_b])
    c = np.concatenate([np.zeros(n), [1.0], np.full(t, 1.0 / ((1.0 - beta) * t))])
    box = [(l, None if np.isinf(u) else u) for l, u in zip(lower, upper)] + [(None, None)] + [(0, None)] * t
    tight = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
    result = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=np.array(a_eq), b_eq=b_eq, bounds=box, method="highs", options=tight)
    weights = result.x[:n]
    value = cvar(returns, weights, beta)
    # HiGHS solves to about 1e-10 of the returns' scale, so its weights' CVaR is that close to
    # the optimum, and never below it.
    if abs(value - result.fun) > 1e-8 * np.abs(returns).max():
        raise ValueError(f"CVaR of the weights {value} differs from the program's {result.fun}")
    if detail is not None:
        detail["result"] = result
        return weights, value
    cross_check_cvar(returns, beta, lower, upper, "target_return" in params, value, groups)
    return weights, value


def cross_check_cvar(returns, beta, lower, upper, targeted, value, groups=None) -> None:
    """Checks the optimal CVaR against PyPortfolioOpt's EfficientCVaR, with the groups, and
    without them riskfolio-lib, both on cvxpy, to 1e-6 of it. Targets are skipped: both ask
    for a return of at least the target, not exactly it."""
    if targeted:
        return
    n = returns.shape[1]
    bounds = [(l, None if np.isinf(u) else u) for l, u in zip(lower, upper)]
    tight = {"tol_gap_abs": 1e-12, "tol_gap_rel": 1e-12, "tol_feas": 1e-12, "max_iter": 500}
    frontier = EfficientCVaR(np.zeros(n), pd.DataFrame(returns), beta=beta, weight_bounds=bounds, solver="CLARABEL", solver_options=tight)
    add_groups(frontier, groups)
    frontier.min_cvar()
    theirs = cvar(returns, np.asarray(frontier.weights, dtype=float), beta)
    if abs(theirs - value) > 1e-6 * max(abs(value), 1e-3):
        raise ValueError(f"PyPortfolioOpt's CVaR {theirs} differs from {value}")
    if groups is None and np.all(lower == 0) and np.all(np.isinf(upper) | (upper >= 1)):
        portfolio = riskfolio.Portfolio(returns=pd.DataFrame(returns))
        portfolio.assets_stats(method_mu="hist", method_cov="hist")
        portfolio.alpha = 1.0 - beta
        portfolio.solvers = ["CLARABEL"]
        weights = portfolio.optimization(model="Classic", rm="CVaR", obj="MinRisk", hist=True)
        theirs = cvar(returns, weights["weights"].to_numpy(), beta)
        if abs(theirs - value) > 1e-6 * max(abs(value), 1e-3):
            raise ValueError(f"riskfolio's CVaR {theirs} differs from {value}")


def mad(returns: np.ndarray, weights: np.ndarray, threshold: float | None) -> float:
    """The mean absolute deviation of the portfolio's returns around their mean, or with a
    threshold the mean shortfall below it."""
    portfolio = returns @ weights
    if threshold is None:
        return float(np.abs(portfolio - portfolio.mean()).mean())
    return float(np.maximum(threshold - portfolio, 0.0).mean())


def min_mad(returns: np.ndarray, params: dict, detail: dict | None = None) -> tuple[np.ndarray, float] | str:
    """minimize Σeₜ / T subject to eₜ ≥ (rₜ − μ)ᵀw and eₜ ≥ −(rₜ − μ)ᵀw, or with a threshold
    τ to eₜ ≥ τ − rₜᵀw alone, e ≥ 0, 1ᵀw = 1, the bounds, the groups, and μᵀw = ρ for a
    target, over x = (w, e). The primal, where cutup solves the dual, and with the threshold
    as a constant, where cutup folds it into the weights through the budget. `detail` is as
    for min_cvar."""
    t, n = returns.shape
    threshold = params.get("downside")
    bounds = weight_bounds_or_default(params, n)
    lower, upper = bounds if bounds is not None else (np.zeros(n), np.full(n, np.inf))
    if infeasible((lower, upper)):
        return "InfeasibleBounds"
    upper = np.minimum(upper, 1.0 - (lower.sum() - lower))
    groups = weight_groups(params, n)
    if groups is not None and groups_infeasible(lower, upper, groups):
        return "InfeasibleGroups"
    mu = returns.mean(axis=0)
    a_eq, b_eq = [np.concatenate([np.ones(n), np.zeros(t)])], [1.0]
    if "target_return" in params:
        ends = range_ends(mu, (lower, upper), groups)
        target = params["target_return"]
        if out_of_range(ends, target):
            return "TargetReturnOutOfRange"
        lowest, highest = ends[:2]
        a_eq.append(np.concatenate([mu, np.zeros(t)]))
        b_eq.append(min(max(target, lowest), highest))
    if threshold is None:
        # ±(rₜ − μ)ᵀw − eₜ ≤ 0.
        deviations = returns - mu
        a_ub = np.vstack([np.hstack([deviations, -np.eye(t)]), np.hstack([-deviations, -np.eye(t)])])
        b_ub = np.zeros(2 * t)
    else:
        # −rₜᵀw − eₜ ≤ −τ.
        a_ub = np.hstack([-returns, -np.eye(t)])
        b_ub = np.full(t, -threshold)
    group_a, group_b = group_rows(groups, t)
    if group_a is not None:
        a_ub, b_ub = np.vstack([a_ub, group_a]), np.concatenate([b_ub, group_b])
    c = np.concatenate([np.zeros(n), np.full(t, 1.0 / t)])
    box = [(l, None if np.isinf(u) else u) for l, u in zip(lower, upper)] + [(0, None)] * t
    tight = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
    result = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=np.array(a_eq), b_eq=b_eq, bounds=box, method="highs", options=tight)
    weights = result.x[:n]
    value = mad(returns, weights, threshold)
    if abs(value - result.fun) > 1e-8 * np.abs(returns).max():
        raise ValueError(f"MAD of the weights {value} differs from the program's {result.fun}")
    if detail is not None:
        detail["result"] = result
        return weights, value
    cross_check_mad(returns, threshold, lower, upper, "target_return" in params or groups is not None, value)
    return weights, value


def cross_check_mad(returns, threshold, lower, upper, skipped, value) -> None:
    """Checks the optimal MAD against riskfolio-lib's rm="MAD", and the mean shortfall against
    its rm="FLPM" with the threshold as its minimum acceptable return, on cvxpy, to 1e-6 of it,
    by the MAD of their weights. Long-only with no caps, no groups and no target: riskfolio-lib
    asks for a return of at least a target, not exactly it."""
    if skipped or not (np.all(lower == 0) and np.all(np.isinf(upper) | (upper >= 1))):
        return
    portfolio = riskfolio.Portfolio(returns=pd.DataFrame(returns))
    portfolio.assets_stats(method_mu="hist", method_cov="hist")
    portfolio.solvers = ["CLARABEL"]
    if threshold is None:
        weights = portfolio.optimization(model="Classic", rm="MAD", obj="MinRisk", hist=True)
    else:
        weights = portfolio.optimization(model="Classic", rm="FLPM", obj="MinRisk", rf=threshold, hist=True)
    theirs = mad(returns, weights["weights"].to_numpy(), threshold)
    if abs(theirs - value) > 1e-6 * max(abs(value), 1e-3):
        raise ValueError(f"riskfolio's {'MAD' if threshold is None else 'FLPM'} {theirs} differs from {value}")


def cdar(returns: np.ndarray, weights: np.ndarray, beta: float) -> float:
    """The average of the worst 1 − β of the drawdowns of the running sum of the returns, from
    0 before the first period, the last one in part."""
    running = np.cumsum(returns @ weights)
    falls = np.maximum.accumulate(np.concatenate([[0.0], running]))[1:] - running
    return cvar(-falls[:, None], np.ones(1), beta)


def min_cdar(returns: np.ndarray, params: dict, detail: dict | None = None) -> tuple[np.ndarray, float] | str:
    """minimize α + Σzₜ / ((1 − β)T) subject to uₜ ≥ Sₜᵀw, uₜ ≥ uₜ₋₁, u₀ = 0 (each period's
    peak), zₜ ≥ uₜ − Sₜᵀw − α, z ≥ 0, 1ᵀw = 1, the bounds, the groups, and μᵀw = ρ for a
    target, over x = (w, u, z, α), with S the running sums of the returns: the full program,
    where cutup adds cuts to a smaller one. `detail` is as for min_cvar."""
    t, n = returns.shape
    beta = params.get("confidence", 0.95)
    bounds = weight_bounds_or_default(params, n)
    lower, upper = bounds if bounds is not None else (np.zeros(n), np.full(n, np.inf))
    if infeasible((lower, upper)):
        return "InfeasibleBounds"
    upper = np.minimum(upper, 1.0 - (lower.sum() - lower))
    groups = weight_groups(params, n)
    if groups is not None and groups_infeasible(lower, upper, groups):
        return "InfeasibleGroups"
    mu = returns.mean(axis=0)
    sums = np.cumsum(returns, axis=0)
    width = n + 2 * t + 1
    a_eq, b_eq = [np.concatenate([np.ones(n), np.zeros(2 * t + 1)])], [1.0]
    if "target_return" in params:
        ends = range_ends(mu, (lower, upper), groups)
        target = params["target_return"]
        if out_of_range(ends, target):
            return "TargetReturnOutOfRange"
        lowest, highest = ends[:2]
        a_eq.append(np.concatenate([mu, np.zeros(2 * t + 1)]))
        b_eq.append(min(max(target, lowest), highest))
    rows, b_ub = [], []
    for k in range(t):
        # Sₖᵀw − uₖ ≤ 0.
        row = np.zeros(width)
        row[:n], row[n + k] = sums[k], -1.0
        rows.append(row), b_ub.append(0.0)
        # uₖ₋₁ − uₖ ≤ 0, with u₋₁ = 0, which the bound u ≥ 0 covers for k = 0.
        if k > 0:
            row = np.zeros(width)
            row[n + k - 1], row[n + k] = 1.0, -1.0
            rows.append(row), b_ub.append(0.0)
        # uₖ − Sₖᵀw − α − zₖ ≤ 0.
        row = np.zeros(width)
        row[:n], row[n + k], row[n + t + k], row[-1] = -sums[k], 1.0, -1.0, -1.0
        rows.append(row), b_ub.append(0.0)
    a_ub, b_ub = np.array(rows), np.array(b_ub)
    group_a, group_b = group_rows(groups, 2 * t + 1)
    if group_a is not None:
        a_ub, b_ub = np.vstack([a_ub, group_a]), np.concatenate([b_ub, group_b])
    c = np.concatenate([np.zeros(n + t), np.full(t, 1.0 / ((1.0 - beta) * t)), [1.0]])
    box = [(l, None if np.isinf(u) else u) for l, u in zip(lower, upper)] + [(0, None)] * (2 * t) + [(None, None)]
    tight = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
    result = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=np.array(a_eq), b_eq=b_eq, bounds=box, method="highs", options=tight)
    weights = result.x[:n]
    value = cdar(returns, weights, beta)
    if abs(value - result.fun) > 1e-8 * np.abs(returns).max() * t:
        raise ValueError(f"CDaR of the weights {value} differs from the program's {result.fun}")
    if detail is not None:
        detail["result"] = result
        return weights, value
    cross_check_cdar(returns, beta, lower, upper, "target_return" in params or groups is not None, value)
    return weights, value


def cross_check_cdar(returns, beta, lower, upper, skipped, value) -> None:
    """Checks the optimal CDaR against riskfolio-lib's rm="CDaR", by the CDaR of its weights,
    to 1e-6 of it. Long-only with no caps, no groups and no target, as for min MAD."""
    if skipped or not (np.all(lower == 0) and np.all(np.isinf(upper) | (upper >= 1))):
        return
    portfolio = riskfolio.Portfolio(returns=pd.DataFrame(returns))
    portfolio.assets_stats(method_mu="hist", method_cov="hist")
    portfolio.alpha = 1.0 - beta
    portfolio.solvers = ["CLARABEL"]
    weights = portfolio.optimization(model="Classic", rm="CDaR", obj="MinRisk", hist=True)
    theirs = cdar(returns, weights["weights"].to_numpy(), beta)
    if abs(theirs - value) > 1e-6 * max(abs(value), 1e-3):
        raise ValueError(f"riskfolio's CDaR {theirs} differs from {value}")


def black_litterman(cov: np.ndarray, params: dict) -> np.ndarray:
    """Posterior expected returns. Each view is {"absolute": i}, {"relative": [long, short]}
    or {"portfolio": weights}, with a return "q" and optionally a "variance" or a
    "confidence"."""
    n = cov.shape[0]
    prior = market_implied_prior_returns(
        pd.Series(params["market_weights"]),
        params["risk_aversion"],
        pd.DataFrame(cov),
        params.get("risk_free_rate", 0.0),
    ).to_numpy()
    tau = params.get("tau", 0.05)
    views = params.get("views", [])
    if not views:
        return prior
    p = np.zeros((len(views), n))
    for row, view in zip(p, views):
        if "absolute" in view:
            row[view["absolute"]] = 1.0
        elif "relative" in view:
            row[view["relative"][0]], row[view["relative"][1]] = 1.0, -1.0
        else:
            row[:] = view["portfolio"]
    q = np.array([view["q"] for view in views])
    if any("variance" in view and "confidence" in view for view in views):
        raise ValueError("a view sets at most one of variance or confidence")
    kinds = {"variance" if "variance" in v else "confidence" if "confidence" in v else "default" for v in views}
    if kinds == {"default"}:
        omega, confidences = "default", None
    elif kinds == {"confidence"}:
        omega, confidences = "idzorek", [view["confidence"] for view in views]
    else:
        variances = []
        for row, view in zip(p, views):
            row = row.reshape(1, -1)
            if "variance" in view:
                variances.append(view["variance"])
            elif "confidence" in view:
                omega_row = BlackLittermanModel.idzorek_method([view["confidence"]], cov, prior, [view["q"]], row, tau)
                variances.append(omega_row[0, 0])
            else:
                variances.append(BlackLittermanModel.default_omega(cov, row, tau)[0, 0])
        omega, confidences = np.diag(variances), None
    model = BlackLittermanModel(
        pd.DataFrame(cov), pi=prior, P=p, Q=q, omega=omega, view_confidences=confidences, tau=tau
    )
    return model.bl_returns().to_numpy()


def run(case: dict, returns: np.ndarray, adjusted: np.ndarray) -> np.ndarray | str:
    params = case.get("params", {})
    mu = np.array(params["expected_returns"]) if "expected_returns" in params else returns.mean(axis=0)
    match case["method"]:
        case "equal_weight":
            return np.full(returns.shape[1], 1.0 / returns.shape[1])
        case "inverse_volatility":
            raw = 1.0 / np.sqrt(np.var(returns, axis=0, ddof=1))
            return raw / raw.sum()
        case "inverse_variance":
            raw = 1.0 / np.var(returns, axis=0, ddof=1)
            return raw / raw.sum()
        case "min_variance":
            return min_variance(adjusted)
        case "long_only_min_variance":
            return long_only_min_variance(adjusted, params)
        case "long_only_mean_variance" if "target_volatility" in params:
            return long_only_target_volatility(adjusted, mu, params)
        case "long_only_mean_variance":
            return long_only_mean_variance(adjusted, mu, params)
        case "frontier":
            return frontier(adjusted, mu, params, long_short=True)
        case "long_only_frontier":
            return frontier(adjusted, mu, params, long_short=False)
        case "mean_variance" if "target_volatility" in params:
            return target_volatility(adjusted, mu, params["target_volatility"])
        case "mean_variance" if "risk_aversion" in params:
            return risk_aversion(adjusted, mu, params["risk_aversion"])
        case "mean_variance":
            return target_return(adjusted, mu, params["target_return"])
        case "max_sharpe":
            return max_sharpe(adjusted, mu, params.get("risk_free_rate", 0.0))
        case "long_only_max_sharpe":
            return long_only_max_sharpe(adjusted, mu, params.get("risk_free_rate", 0.0))
        case "max_diversification":
            return max_diversification(adjusted)
        case "risk_parity":
            budgets = np.array(params.get("risk_budgets", np.ones(returns.shape[1])), dtype=float)
            return risk_parity(adjusted, budgets)
        case "hrp":
            return hrp(returns, params.get("linkage", "single"), params)
        case "herc":
            return herc(returns, params.get("linkage", "single"), params.get("clusters"), params)
        case "black_litterman":
            return black_litterman(adjusted, params)
        case "min_cvar":
            return min_cvar(returns, params)
        case "min_mad":
            return min_mad(returns, params)
        case "min_cdar":
            return min_cdar(returns, params)
        case "rebalance_min_variance":
            return rebalance(adjusted, mu, params, mean_variance=False)
        case "rebalance_mean_variance":
            return rebalance(adjusted, mu, params, mean_variance=True)
    raise ValueError(f"unknown method {case['method']}")


def cases(datasets: dict) -> list[dict]:
    """The (dataset, method, params) combinations to check, with tolerances."""
    exact, solver, clustering = 0.0, 1e-9, 1e-12
    out = []
    for name in datasets:
        out.append({"dataset": name, "method": "risk_parity", "tolerance": solver})
        out.append({"dataset": name, "method": "equal_weight", "tolerance": exact})
        out.append({"dataset": name, "method": "min_variance", "tolerance": solver})
        out.append({"dataset": name, "method": "hrp", "tolerance": clustering})
        out.append({"dataset": name, "method": "inverse_volatility", "tolerance": clustering})
        out.append({"dataset": name, "method": "inverse_variance", "tolerance": clustering})
        for linkage in ["complete", "average", "ward"]:
            out.append({"dataset": name, "method": "hrp", "params": {"linkage": linkage}, "tolerance": clustering})

    for name in ["two_blocks5", "prices10x60", "near_singular4", "rank_deficient6"]:
        out.append({"dataset": name, "method": "min_variance", "params": {"shrinkage": 0.3}, "tolerance": solver})

    # The long-only optimum is unique only when Σ isn't singular, so the singular datasets
    # are used with shrinkage.
    for name in ["orthogonal3", "two_asset", "two_blocks5", "prices10x60", "near_singular4"]:
        out.append({"dataset": name, "method": "long_only_min_variance", "tolerance": solver})
    for name in ["two_blocks5", "prices10x60", "near_singular4", "rank_deficient6", "collinear2"]:
        out.append({"dataset": name, "method": "long_only_min_variance", "params": {"shrinkage": 0.3}, "tolerance": solver})
    for name in ["prices10x60", "near_singular4"]:
        out.append({"dataset": name, "method": "long_only_min_variance", "params": {"regularization": 1e-5}, "tolerance": solver})
    for name in ["prices10x60", "near_singular4"]:
        out.append({"dataset": name, "method": "min_variance", "params": {"regularization": 1e-5}, "tolerance": solver})

    # Long-only mean-variance, like long-only min variance, only on covariances that aren't
    # singular. Low risk aversions and targets near the highest return make the constraint bind.
    for name, gamma in [("orthogonal3", 50.0), ("two_asset", 50.0), ("two_blocks5", 100.0),
                        ("prices10x60", 100.0), ("prices10x60", 5.0), ("near_singular4", 100.0)]:
        out.append({"dataset": name, "method": "long_only_mean_variance", "params": {"risk_aversion": gamma}, "tolerance": solver})
    for name in ["rank_deficient6", "collinear2"]:
        out.append({
            "dataset": name,
            "method": "long_only_mean_variance",
            "params": {"risk_aversion": 100.0, "shrinkage": 0.3},
            "tolerance": solver,
        })
    out.append({
        "dataset": "prices10x60",
        "method": "long_only_mean_variance",
        "params": {
            "risk_aversion": 100.0,
            "expected_returns": [0.0010, 0.0004, 0.0007, 0.0002, 0.0012, 0.0005, 0.0003, 0.0008, 0.0006, 0.0009],
        },
        "tolerance": solver,
    })
    for name, fraction in [("two_asset", 0.5), ("two_blocks5", 0.75), ("prices10x60", 0.5),
                           ("prices10x60", 0.9), ("near_singular4", 0.75)]:
        mu = load_returns(datasets[name]).mean(axis=0)
        target = round(float(mu.min() + fraction * (mu.max() - mu.min())), 6)
        out.append({"dataset": name, "method": "long_only_mean_variance", "params": {"target_return": target}, "tolerance": solver})
    out.append({
        "dataset": "rank_deficient6",
        "method": "long_only_mean_variance",
        "params": {"target_return": 0.005, "shrinkage": 0.3},
        "tolerance": solver,
    })
    # Every expected return is zero, so only zero can be targeted.
    out.append({"dataset": "orthogonal3", "method": "long_only_mean_variance", "params": {"target_return": 0.0}, "tolerance": solver})
    out.append({"dataset": "orthogonal3", "method": "long_only_mean_variance", "params": {"target_return": 0.01}, "tolerance": solver})
    out.append({"dataset": "prices10x60", "method": "long_only_mean_variance", "params": {"target_return": 0.01}, "tolerance": solver})
    out.append({
        "dataset": "near_singular4",
        "method": "min_variance",
        "params": {"shrinkage": 0.2, "regularization": 1e-6},
        "tolerance": solver,
    })

    for name, gamma in [("orthogonal3", 50.0), ("two_asset", 50.0), ("two_blocks5", 100.0),
                        ("prices10x60", 100.0), ("near_singular4", 100.0), ("rank_deficient6", 100.0)]:
        out.append({"dataset": name, "method": "mean_variance", "params": {"risk_aversion": gamma}, "tolerance": solver})
    out.append({
        "dataset": "rank_deficient6",
        "method": "mean_variance",
        "params": {"risk_aversion": 100.0, "shrinkage": 0.3},
        "tolerance": solver,
    })
    out.append({
        "dataset": "prices10x60",
        "method": "mean_variance",
        "params": {
            "risk_aversion": 100.0,
            "expected_returns": [0.0010, 0.0004, 0.0007, 0.0002, 0.0012, 0.0005, 0.0003, 0.0008, 0.0006, 0.0009],
        },
        "tolerance": solver,
    })

    for name in ["two_asset", "two_blocks5", "prices10x60", "near_singular4", "rank_deficient6"]:
        returns = load_returns(datasets[name])
        target = round(1.25 * float(returns.mean()), 6)
        out.append({"dataset": name, "method": "mean_variance", "params": {"target_return": target}, "tolerance": solver})
    out.append({"dataset": "orthogonal3", "method": "mean_variance", "params": {"target_return": 0.01}, "tolerance": solver})

    # Max Sharpe at a risk-free rate just below the minimum variance return, where the
    # maximum exists, plus the error cases.
    for name in ["two_asset", "two_blocks5", "prices10x60", "near_singular4"]:
        returns = load_returns(datasets[name])
        threshold = min_variance_return(np.cov(returns, rowvar=False), returns.mean(axis=0))
        rate = round(threshold - abs(threshold) * 0.5 - 1e-4, 6)
        out.append({"dataset": name, "method": "max_sharpe", "params": {"risk_free_rate": rate}, "tolerance": solver})
    out.append({"dataset": "prices10x60", "method": "max_sharpe", "params": {"risk_free_rate": 0.0, "shrinkage": 0.3}, "tolerance": solver})
    out.append({
        "dataset": "prices10x60",
        "method": "max_sharpe",
        "params": {
            "risk_free_rate": 0.0001,
            "expected_returns": [0.0010, 0.0004, 0.0007, 0.0002, 0.0012, 0.0005, 0.0003, 0.0008, 0.0006, 0.0009],
        },
        "tolerance": solver,
    })
    out.append({"dataset": "prices10x60", "method": "max_sharpe", "params": {"risk_free_rate": 0.01}, "tolerance": solver})
    out.append({"dataset": "rank_deficient6", "method": "max_sharpe", "tolerance": solver})
    out.append({"dataset": "rank_deficient6", "method": "max_sharpe", "params": {"risk_free_rate": -0.01, "shrinkage": 0.3}, "tolerance": solver})
    # The collinear pair's zero-variance portfolio returns −0.001: below it, the Sharpe ratio
    # is unbounded; above it, the rate is too high.
    out.append({"dataset": "collinear2", "method": "max_sharpe", "params": {"risk_free_rate": 0.0}, "tolerance": solver})
    out.append({"dataset": "collinear2", "method": "max_sharpe", "params": {"risk_free_rate": -0.01}, "tolerance": solver})
    out.append({"dataset": "collinear2", "method": "max_sharpe", "params": {"risk_free_rate": 0.0, "shrinkage": 0.3}, "tolerance": solver})

    # Long-only max Sharpe at rates below every expected return and at the middle of their
    # range. On two_asset and prices10x60 the middle, like 0.004 on prices10x60, is between
    # the minimum variance return and the highest expected return, where only the long-only
    # maximum exists.
    for name in ["two_asset", "two_blocks5", "prices10x60", "near_singular4"]:
        mu = load_returns(datasets[name]).mean(axis=0)
        for fraction in [-0.5, 0.5]:
            rate = round(float(mu.min() + fraction * (mu.max() - mu.min())), 6)
            out.append({"dataset": name, "method": "long_only_max_sharpe", "params": {"risk_free_rate": rate}, "tolerance": solver})
    out.append({"dataset": "orthogonal3", "method": "long_only_max_sharpe", "params": {"risk_free_rate": -0.01}, "tolerance": solver})
    out.append({"dataset": "prices10x60", "method": "long_only_max_sharpe", "params": {"risk_free_rate": 0.004}, "tolerance": solver})
    out.append({
        "dataset": "prices10x60",
        "method": "long_only_max_sharpe",
        "params": {
            "risk_free_rate": 0.0001,
            "expected_returns": [0.0010, 0.0004, 0.0007, 0.0002, 0.0012, 0.0005, 0.0003, 0.0008, 0.0006, 0.0009],
        },
        "tolerance": solver,
    })
    for name in ["rank_deficient6", "collinear2"]:
        out.append({"dataset": name, "method": "long_only_max_sharpe", "params": {"shrinkage": 0.3}, "tolerance": solver})
        out.append({"dataset": name, "method": "long_only_max_sharpe", "params": {"risk_free_rate": -0.01}, "tolerance": solver})
    out.append({"dataset": "prices10x60", "method": "long_only_max_sharpe", "params": {"risk_free_rate": 0.01}, "tolerance": solver})
    out.append({"dataset": "orthogonal3", "method": "long_only_max_sharpe", "tolerance": solver})

    # Max diversification on every dataset. The singular ones have their optimum unique only
    # with shrinkage, or have no maximum at all: rank_deficient6 has a long-only portfolio with
    # zero variance.
    for name in ["orthogonal3", "two_asset", "two_blocks5", "prices10x60", "near_singular4"]:
        out.append({"dataset": name, "method": "max_diversification", "tolerance": solver})
    for name in ["two_blocks5", "prices10x60", "rank_deficient6", "collinear2"]:
        out.append({"dataset": name, "method": "max_diversification", "params": {"shrinkage": 0.3}, "tolerance": solver})
    out.append({"dataset": "near_singular4", "method": "max_diversification", "params": {"regularization": 1e-5}, "tolerance": solver})
    out.append({"dataset": "rank_deficient6", "method": "max_diversification", "tolerance": solver})
    # Volatilities eight orders of magnitude apart, with expected returns in proportion to
    # them, so that every asset matters.
    out.append({"dataset": "scales4", "method": "max_diversification", "tolerance": solver})
    out.append({"dataset": "scales4", "method": "long_only_min_variance", "tolerance": solver})
    scaled_mu = [3.471e-04, 7.583e-07, 6.112e-10, 1.783e-12]
    for gamma in [1e6, 1e10]:
        for method in ["mean_variance", "long_only_mean_variance"]:
            out.append({"dataset": "scales4", "method": method, "params": {"risk_aversion": gamma, "expected_returns": scaled_mu}, "tolerance": solver})
    for method in ["mean_variance", "long_only_mean_variance"]:
        out.append({"dataset": "scales4", "method": method, "params": {"target_return": 6.942e-06, "expected_returns": scaled_mu}, "tolerance": solver})
    for method in ["max_sharpe", "long_only_max_sharpe"]:
        out.append({"dataset": "scales4", "method": method, "params": {"expected_returns": scaled_mu}, "tolerance": solver})

    # Weight bounds on long-only min variance and mean-variance: caps and floors that bind,
    # bounds no portfolio summing to 1 meets, and targets inside, at the end of, and beyond
    # the range of returns the bounds allow.
    for name, params in [
        ("orthogonal3", {"bounds": [0.0, 0.4]}),
        ("two_blocks5", {"bounds": [0.0, 0.3]}),
        ("prices10x60", {"bounds": [0.0, 0.15]}),
        ("prices10x60", {"bounds": [0.05, 0.3]}),
        ("near_singular4", {"lower_bounds": [0.1, 0.0, 0.1, 0.0], "upper_bounds": [0.5, 0.6, 1.0, 0.35]}),
        ("scales4", {"bounds": [0.0, 0.5]}),
        ("rank_deficient6", {"bounds": [0.0, 0.25], "shrinkage": 0.3}),
        ("orthogonal3", {"bounds": [0.0, 0.3]}),
        ("two_blocks5", {"bounds": [0.25, 1.0]}),
    ]:
        out.append({"dataset": name, "method": "long_only_min_variance", "params": params, "tolerance": solver})
    mu10 = [0.0010, 0.0004, 0.0007, 0.0002, 0.0012, 0.0005, 0.0003, 0.0008, 0.0006, 0.0009]
    # The first two assets tie, and a cap of 40% splits the weight left at the margin between
    # them at the highest return, 0.4 · 0.0012 + 0.6 · 0.0010.
    tied = [0.0010, 0.0010, 0.0007, 0.0002, 0.0012, 0.0005, 0.0003, 0.0008, 0.0006, 0.0009]
    for name, params in [
        ("two_blocks5", {"risk_aversion": 5.0, "bounds": [0.0, 0.35]}),
        ("prices10x60", {"risk_aversion": 5.0, "bounds": [0.0, 0.2]}),
        ("prices10x60", {"risk_aversion": 100.0, "bounds": [0.02, 0.25], "expected_returns": mu10}),
        # A cap of 25% allows returns from 0.00035 to 0.000975.
        ("prices10x60", {"target_return": 0.0008, "bounds": [0.0, 0.25], "expected_returns": mu10}),
        ("prices10x60", {"target_return": 0.000975, "bounds": [0.0, 0.25], "expected_returns": mu10}),
        ("prices10x60", {"target_return": 0.001, "bounds": [0.0, 0.25], "expected_returns": mu10}),
        ("prices10x60", {"target_return": 0.00108, "bounds": [0.0, 0.4], "expected_returns": tied}),
        ("two_blocks5", {"risk_aversion": 5.0, "bounds": [0.0, 0.15]}),
    ]:
        out.append({"dataset": name, "method": "long_only_mean_variance", "params": params, "tolerance": solver})
    # A mean far below the rest, which the top of the range doesn't hold: it doesn't widen the
    # top's rounding, so targets within 1e-12 of 1000 of the top are solved as given rather
    # than moved onto it, and one just over it is out of range. The last needs a little of
    # the far asset.
    far = [-1000.0, 0.002, 0.0015, 0.001, 0.0005]
    for target in [0.002 - 1e-10, 0.002 - 5e-13, 0.0019, 0.0012, 0.002 + 1e-14, 0.0004]:
        out.append({"dataset": "two_blocks5", "method": "long_only_mean_variance", "params": {"target_return": target, "expected_returns": far}, "tolerance": solver})

    # Target volatility: between the minimum variance and highest-return portfolios', above the
    # latter's, where the limit doesn't bind, and below the former's, an error. Long-short, the
    # return grows without limit with the volatility, and rank_deficient6 has a free direction.
    def significant(x: float) -> float:
        return float(f"{x:.6g}")

    for name, params in [
        ("two_asset", {}),
        ("two_blocks5", {}),
        ("prices10x60", {}),
        ("near_singular4", {}),
        ("orthogonal3", {}),
        ("prices10x60", {"bounds": [0.0, 0.2]}),
        ("prices10x60", {"bounds": [0.05, 0.3], "expected_returns": mu10}),
        ("rank_deficient6", {"shrinkage": 0.3}),
        ("scales4", {"expected_returns": scaled_mu}),
    ]:
        returns = load_returns(datasets[name])
        cov = adjust(np.cov(returns, rowvar=False), params.get("shrinkage"), params.get("regularization"))
        mu = np.array(params.get("expected_returns", returns.mean(axis=0)))
        n = cov.shape[0]
        bounds = weight_bounds(params, n) or (None, None)
        floor = volatility(cov, long_only(cov, np.zeros(n), np.ones((n, 1)), np.array([1.0]), *bounds))
        highest = mu.max() if bounds[0] is None else return_range(mu, bounds)[1]
        top = volatility(cov, long_only(cov, np.zeros(n), np.column_stack([np.ones(n), mu]), np.array([1.0, highest]), *bounds))
        for sigma in [floor + 0.5 * (top - floor), 2.0 * top, 0.5 * floor]:
            out.append({"dataset": name, "method": "long_only_mean_variance", "params": {**params, "target_volatility": significant(sigma)}, "tolerance": solver})
    for name in ["two_asset", "two_blocks5", "prices10x60", "near_singular4", "orthogonal3"]:
        cov = np.cov(load_returns(datasets[name]), rowvar=False)
        floor = volatility(cov, min_variance(cov))
        for multiple in [1.5, 3.0, 0.5]:
            out.append({"dataset": name, "method": "mean_variance", "params": {"target_volatility": significant(multiple * floor)}, "tolerance": solver})
    # Its minimum variance is 0 to rounding, so only the free direction is checked.
    out.append({"dataset": "rank_deficient6", "method": "mean_variance", "params": {"target_volatility": 0.01}, "tolerance": solver})
    out.append({"dataset": "scales4", "method": "mean_variance", "params": {"target_volatility": 2e-6, "expected_returns": scaled_mu}, "tolerance": solver})

    # Efficient frontiers of five points, each point a case: long-only, within bounds and
    # long-short. orthogonal3's expected returns are all 0, so its frontier is one point.
    for method, name, params in [
        ("long_only_frontier", "two_asset", {}),
        ("long_only_frontier", "two_blocks5", {}),
        ("long_only_frontier", "prices10x60", {}),
        ("long_only_frontier", "near_singular4", {}),
        ("long_only_frontier", "orthogonal3", {}),
        ("long_only_frontier", "prices10x60", {"bounds": [0.0, 0.2]}),
        ("long_only_frontier", "prices10x60", {"bounds": [0.05, 0.3], "expected_returns": mu10}),
        ("long_only_frontier", "rank_deficient6", {"shrinkage": 0.3}),
        ("long_only_frontier", "scales4", {"expected_returns": scaled_mu}),
        ("frontier", "two_asset", {}),
        ("frontier", "two_blocks5", {}),
        ("frontier", "prices10x60", {}),
        ("frontier", "near_singular4", {}),
        ("frontier", "orthogonal3", {}),
        ("frontier", "rank_deficient6", {"shrinkage": 0.3}),
        ("frontier", "prices10x60", {"expected_returns": mu10, "shrinkage": 0.1}),
        ("frontier", "scales4", {"expected_returns": scaled_mu}),
    ]:
        returns = load_returns(datasets[name])
        cov = adjust(np.cov(returns, rowvar=False), params.get("shrinkage"), params.get("regularization"))
        mu = np.array(params.get("expected_returns", returns.mean(axis=0)))
        one_point = frontier_ends(cov, mu, params, method == "frontier")[3]
        for point in range(1 if one_point else 5):
            out.append({"dataset": name, "method": method, "params": {**params, "points": 5, "point": point}, "tolerance": solver})
    out.append({"dataset": "prices10x60", "method": "long_only_frontier", "params": {"bounds": [0.0, 0.05], "points": 3, "point": 0}, "tolerance": solver})

    # rank_deficient6 has a long-only portfolio with zero variance, so it only has a risk
    # parity portfolio once shrinkage removes it.
    out.append({"dataset": "rank_deficient6", "method": "risk_parity", "params": {"shrinkage": 0.3}, "tolerance": solver})
    out.append({"dataset": "near_singular4", "method": "risk_parity", "params": {"regularization": 1e-5}, "tolerance": solver})
    out.append({
        "dataset": "prices10x60",
        "method": "risk_parity",
        "params": {"risk_budgets": [4.0, 1.0, 1.0, 2.0, 0.5, 1.0, 3.0, 1.0, 1.0, 0.25]},
        "tolerance": solver,
    })
    out.append({"dataset": "two_asset", "method": "risk_parity", "params": {"risk_budgets": [3.0, 1.0]}, "tolerance": solver})

    # riskfolio-lib can't choose a number of clusters for two assets.
    for name in [name for name, dataset in datasets.items() if len(dataset["data"][0]) > 2]:
        for linkage in ["single", "complete", "average", "ward"]:
            out.append({"dataset": name, "method": "herc", "params": {"linkage": linkage}, "tolerance": clustering})
    for clusters in [1, 2, 4, 10]:
        out.append({"dataset": "prices10x60", "method": "herc", "params": {"clusters": clusters}, "tolerance": clustering})
    out.append({"dataset": "prices10x60", "method": "herc", "params": {"linkage": "ward", "clusters": 5}, "tolerance": clustering})
    out.append({"dataset": "two_blocks5", "method": "herc", "params": {"linkage": "average", "clusters": 3}, "tolerance": clustering})

    # HRP and HERC with an adjusted covariance, which changes the risk split but not the
    # hierarchy. Full shrinkage leaves every variance equal, and rank_deficient6's singular
    # covariance is no obstacle, since neither method inverts it.
    for name in ["two_blocks5", "prices10x60", "near_singular4", "rank_deficient6"]:
        for lam in [0.1, 0.5, 1.0]:
            out.append({"dataset": name, "method": "hrp", "params": {"shrinkage": lam}, "tolerance": clustering})
            out.append({"dataset": name, "method": "herc", "params": {"shrinkage": lam}, "tolerance": clustering})
    out.append({"dataset": "prices10x60", "method": "hrp", "params": {"linkage": "ward", "shrinkage": 0.3}, "tolerance": clustering})
    out.append({"dataset": "prices10x60", "method": "herc", "params": {"clusters": 4, "shrinkage": 0.3}, "tolerance": clustering})
    out.append({"dataset": "two_blocks5", "method": "herc", "params": {"linkage": "average", "clusters": 3, "shrinkage": 0.3}, "tolerance": clustering})
    for name in ["prices10x60", "near_singular4"]:
        for method in ["hrp", "herc"]:
            out.append({"dataset": name, "method": method, "params": {"regularization": 1e-5}, "tolerance": clustering})
            out.append({"dataset": name, "method": method, "params": {"shrinkage": 0.2, "regularization": 1e-6}, "tolerance": clustering})

    # Rebalancing from current weights: turnover caps that bind and don't, a turnover penalty,
    # transaction costs, uniform and per asset, with bounds the current weights break, long-
    # short, and a cap too small to reach the bounds.
    for name, params in [
        ("orthogonal3", {"current_weights": [0.6, 0.3, 0.1], "max_turnover": 0.2}),
        ("orthogonal3", {"current_weights": [0.6, 0.3, 0.1], "max_turnover": 2.0}),
        ("orthogonal3", {"current_weights": [0.6, 0.3, 0.1], "max_turnover": 0.0}),
        ("two_asset", {"current_weights": [0.9, 0.1], "max_turnover": 0.1}),
        ("two_blocks5", {"current_weights": [0.2] * 5, "max_turnover": 0.15}),
        ("two_blocks5", {"current_weights": [0.5, 0.0, 0.0, 0.25, 0.25], "turnover_penalty": 2e-4}),
        ("two_blocks5", {"current_weights": [0.5, 0.0, 0.0, 0.25, 0.25], "turnover_penalty": 1e-4, "max_turnover": 0.3}),
        ("near_singular4", {"current_weights": [0.1, 0.2, 0.3, 0.4], "max_turnover": 0.25}),
        ("near_singular4", {"current_weights": [0.1, 0.2, 0.3, 0.4], "max_turnover": 0.25, "bounds": [0.0, 0.35]}),
        ("near_singular4", {"current_weights": [0.1, 0.2, 0.3, 0.4], "max_turnover": 0.05, "bounds": [0.0, 0.35]}),
        ("two_blocks5", {"current_weights": [0.4, 0.3, 0.1, 0.1, 0.1], "max_turnover": 0.2, "long_short": True}),
    ]:
        out.append({"dataset": name, "method": "rebalance_min_variance", "params": params, "tolerance": solver})
    mu5 = [0.0012, 0.0004, 0.0009, 0.0002, 0.0007]
    for name, params in [
        ("two_blocks5", {"risk_aversion": 50.0, "expected_returns": mu5, "current_weights": [0.2] * 5, "transaction_costs": 0.0005}),
        ("two_blocks5", {"risk_aversion": 50.0, "expected_returns": mu5, "current_weights": [0.2] * 5, "transaction_costs": [0.001, 0.0, 0.0005, 0.0002, 0.002]}),
        ("two_blocks5", {"risk_aversion": 50.0, "expected_returns": mu5, "current_weights": [0.2] * 5, "transaction_costs": 0.0002, "max_turnover": 0.3}),
        ("two_blocks5", {"risk_aversion": 50.0, "expected_returns": mu5, "current_weights": [0.2] * 5, "turnover_penalty": 1e-3, "transaction_costs": 0.0001}),
        ("two_blocks5", {"risk_aversion": 20.0, "expected_returns": mu5, "current_weights": [0.4, 0.3, 0.1, 0.1, 0.1], "transaction_costs": 0.0003, "long_short": True}),
        ("two_blocks5", {"risk_aversion": 20.0, "expected_returns": mu5, "current_weights": [0.4, 0.3, 0.1, 0.1, 0.1], "transaction_costs": 0.0003, "max_turnover": 0.4, "long_short": True}),
        ("orthogonal3", {"risk_aversion": 100.0, "expected_returns": [0.002, 0.001, 0.0], "current_weights": [0.1, 0.1, 0.8], "transaction_costs": 0.0002, "bounds": [0.0, 0.5]}),
        ("near_singular4", {"risk_aversion": 100.0, "current_weights": [0.25] * 4, "transaction_costs": 0.0001, "max_turnover": 0.1}),
        # A target return with a cap: binding, too small for the target, slack, at the current
        # weights' own return, long-short, at the top of the bounded range, and out of range.
        ("two_blocks5", {"target_return": 0.0009, "expected_returns": mu5, "current_weights": [0.2] * 5, "max_turnover": 0.6}),
        ("two_blocks5", {"target_return": 0.0009, "expected_returns": mu5, "current_weights": [0.2] * 5, "max_turnover": 0.3}),
        ("two_blocks5", {"target_return": 0.0009, "expected_returns": mu5, "current_weights": [0.2] * 5, "max_turnover": 2.0}),
        ("two_blocks5", {"target_return": 0.00068, "expected_returns": mu5, "current_weights": [0.2] * 5, "max_turnover": 0.0}),
        ("two_blocks5", {"target_return": 0.0009, "expected_returns": mu5, "current_weights": [0.2] * 5, "max_turnover": 0.0}),
        ("two_blocks5", {"target_return": 0.0011, "expected_returns": mu5, "current_weights": [0.4, 0.3, 0.1, 0.1, 0.1], "max_turnover": 0.8, "long_short": True}),
        ("orthogonal3", {"target_return": 0.0012, "expected_returns": [0.002, 0.001, 0.0], "current_weights": [0.1, 0.1, 0.8], "max_turnover": 1.2, "bounds": [0.0, 0.5]}),
        ("orthogonal3", {"target_return": 0.0015, "expected_returns": [0.002, 0.001, 0.0], "current_weights": [0.1, 0.1, 0.8], "max_turnover": 1.6, "bounds": [0.0, 0.5]}),
        ("orthogonal3", {"target_return": 0.0015, "expected_returns": [0.002, 0.001, 0.0], "current_weights": [0.1, 0.1, 0.8], "max_turnover": 1.0, "bounds": [0.0, 0.5]}),
        ("near_singular4", {"target_return": 0.0013, "expected_returns": [0.001, 0.002, 0.0015, 0.0005], "current_weights": [0.1, 0.2, 0.3, 0.4], "max_turnover": 0.25}),
        ("two_blocks5", {"target_return": 0.002, "expected_returns": mu5, "current_weights": [0.2] * 5, "max_turnover": 0.3}),
        # A target return with a penalty, alone and with a cap: still an equality.
        ("two_blocks5", {"target_return": 0.0009, "expected_returns": mu5, "current_weights": [0.5, 0.0, 0.0, 0.25, 0.25], "turnover_penalty": 2e-4}),
        ("two_blocks5", {"target_return": 0.0009, "expected_returns": mu5, "current_weights": [0.5, 0.0, 0.0, 0.25, 0.25], "turnover_penalty": 1e-4, "max_turnover": 0.4}),
        # A target net return with costs: binding, slack below the least variance portfolio's
        # net return, per asset with bounds, with a cap, with a penalty, long-short with a cap,
        # just under the highest net return, and above it.
        ("two_blocks5", {"target_return": 0.0009, "expected_returns": mu5, "current_weights": [0.2] * 5, "transaction_costs": 0.0001}),
        ("two_blocks5", {"target_return": 0.0002, "expected_returns": mu5, "current_weights": [0.2] * 5, "transaction_costs": 0.0005}),
        ("orthogonal3", {"target_return": 0.0012, "expected_returns": [0.002, 0.001, 0.0], "current_weights": [0.1, 0.1, 0.8], "transaction_costs": [0.0004, 0.0001, 0.0], "bounds": [0.0, 0.5]}),
        ("two_blocks5", {"target_return": 0.00085, "expected_returns": mu5, "current_weights": [0.2] * 5, "transaction_costs": 0.0001, "max_turnover": 0.6}),
        ("two_blocks5", {"target_return": 0.0009, "expected_returns": mu5, "current_weights": [0.5, 0.0, 0.0, 0.25, 0.25], "transaction_costs": 0.0002, "turnover_penalty": 1e-4}),
        ("two_blocks5", {"target_return": 0.0009, "expected_returns": mu5, "current_weights": [0.4, 0.3, 0.1, 0.1, 0.1], "transaction_costs": 0.0003, "max_turnover": 0.8, "long_short": True}),
        ("two_blocks5", {"target_return": 0.00103, "expected_returns": mu5, "current_weights": [0.2] * 5, "transaction_costs": 0.0001}),
        ("two_blocks5", {"target_return": 0.0009, "expected_returns": mu5, "current_weights": [0.2] * 5, "transaction_costs": 0.0005}),
    ]:
        out.append({"dataset": name, "method": "rebalance_mean_variance", "params": params, "tolerance": solver})

    # Min CVaR on every dataset at the default 95%, so with fewer than 20 scenarios the tail is
    # the worst one, and at 50% and 90%; with bounds; and with targets inside and beyond the
    # range of returns.
    for name in datasets:
        out.append({"dataset": name, "method": "min_cvar", "tolerance": solver})
        for beta in [0.5, 0.9]:
            out.append({"dataset": name, "method": "min_cvar", "params": {"confidence": beta}, "tolerance": solver})
    for name, params in [
        ("prices10x60", {"bounds": [0.0, 0.15]}),
        ("prices10x60", {"confidence": 0.9, "bounds": [0.05, 0.3]}),
        ("two_blocks5", {"confidence": 0.8, "lower_bounds": [0.1, 0.0, 0.0, 0.1, 0.0], "upper_bounds": [0.5, 0.4, 1.0, 1.0, 0.3]}),
        ("prices10x60", {"confidence": 0.9, "target_return": 0.0006}),
        ("two_blocks5", {"confidence": 0.8, "target_return": 0.002, "bounds": [0.0, 0.5]}),
        ("prices10x60", {"target_return": 0.05}),
        ("prices10x60", {"bounds": [0.0, 0.05]}),
    ]:
        out.append({"dataset": name, "method": "min_cvar", "params": params, "tolerance": solver})

    # Min CVaR with groups, each holding a group at its floor or cap: alone, overlapping, on
    # bounds, and with targets, one past the top the groups leave though not the bounds'.
    # Then groups that can't all be met.
    blocks_bounds = {"lower_bounds": [0.1, 0.0, 0.0, 0.1, 0.0], "upper_bounds": [0.5, 0.4, 1.0, 1.0, 0.3]}
    for name, params in [
        ("prices10x60", {"groups": [[[4, 5, 6], 0.0, 0.5]]}),
        ("prices10x60", {"confidence": 0.9, "groups": [[[0, 2, 3], 0.2, 1.0]]}),
        ("prices10x60", {"confidence": 0.8, "groups": [[[5, 6], 0.0, 0.4], [[4, 5], 0.0, 0.35]]}),
        ("prices10x60", {"confidence": 0.9, "bounds": [0.0, 0.3], "groups": [[[1, 8], 0.35, 1.0]]}),
        ("prices10x60", {"confidence": 0.9, "target_return": 0.0006, "groups": [[[4, 5, 6], 0.0, 0.3]]}),
        ("prices10x60", {"confidence": 0.9, "target_return": 0.004, "groups": [[[5, 8], 0.0, 0.5]]}),
        ("prices10x60", {"confidence": 0.9, "target_return": 0.0045, "groups": [[[5, 8], 0.0, 0.5]]}),
        ("two_blocks5", {"groups": [[[1, 4], 0.0, 0.6]]}),
        ("two_blocks5", {"confidence": 0.8, **blocks_bounds, "target_return": -0.0004, "groups": [[[1, 3], 0.0, 0.35]]}),
        ("prices10x60", {"groups": [[[0, 1], 0.6, 1.0], [[2, 3], 0.6, 1.0]]}),
    ]:
        out.append({"dataset": name, "method": "min_cvar", "params": params, "tolerance": solver})

    # Min MAD and the least mean shortfall on every dataset, then with bounds, groups and
    # targets, inside and beyond the range of returns, and bounds and groups that can't be met.
    for name in datasets:
        out.append({"dataset": name, "method": "min_mad", "tolerance": solver})
        for threshold in [0.0, -0.005]:
            out.append({"dataset": name, "method": "min_mad", "params": {"downside": threshold}, "tolerance": solver})
    for name, params in [
        ("prices10x60", {"bounds": [0.0, 0.15]}),
        ("prices10x60", {"downside": 0.001, "bounds": [0.05, 0.3]}),
        ("two_blocks5", {**blocks_bounds}),
        ("two_blocks5", {"downside": -0.002, **blocks_bounds}),
        ("prices10x60", {"target_return": 0.0006}),
        ("prices10x60", {"downside": 0.0, "target_return": 0.0006}),
        ("two_blocks5", {"target_return": 0.002, "bounds": [0.0, 0.5]}),
        ("prices10x60", {"groups": [[[4, 5, 6], 0.0, 0.3]]}),
        ("prices10x60", {"downside": 0.0, "bounds": [0.0, 0.3], "groups": [[[1, 8], 0.35, 1.0]]}),
        ("prices10x60", {"target_return": 0.0006, "groups": [[[4, 5, 6], 0.0, 0.3]]}),
        ("prices10x60", {"target_return": 0.05}),
        ("prices10x60", {"bounds": [0.0, 0.05]}),
        ("prices10x60", {"downside": 0.0, "groups": [[[0, 1], 0.6, 1.0], [[2, 3], 0.6, 1.0]]}),
    ]:
        out.append({"dataset": name, "method": "min_mad", "params": params, "tolerance": solver})

    # Min CDaR on every dataset at the default 95%, and at 50% and 90%; then with bounds,
    # groups and targets, inside and beyond the range of returns, and bounds that can't be met.
    for name in datasets:
        out.append({"dataset": name, "method": "min_cdar", "tolerance": solver})
        for beta in [0.5, 0.9]:
            out.append({"dataset": name, "method": "min_cdar", "params": {"confidence": beta}, "tolerance": solver})
    for name, params in [
        ("prices10x60", {"bounds": [0.0, 0.15]}),
        ("prices10x60", {"confidence": 0.9, "bounds": [0.05, 0.3]}),
        ("two_blocks5", {"confidence": 0.8, **blocks_bounds}),
        ("prices10x60", {"confidence": 0.9, "target_return": 0.0006}),
        ("two_blocks5", {"confidence": 0.8, "target_return": 0.002, "bounds": [0.0, 0.5]}),
        ("prices10x60", {"confidence": 0.9, "groups": [[[4, 5, 6], 0.0, 0.3]]}),
        ("prices10x60", {"confidence": 0.8, "bounds": [0.0, 0.3], "groups": [[[1, 8], 0.35, 1.0]]}),
        ("prices10x60", {"confidence": 0.9, "target_return": 0.0006, "groups": [[[4, 5, 6], 0.0, 0.3]]}),
        ("prices10x60", {"target_return": 0.05}),
        ("prices10x60", {"bounds": [0.0, 0.05]}),
        ("prices10x60", {"groups": [[[0, 1], 0.6, 1.0], [[2, 3], 0.6, 1.0]]}),
    ]:
        out.append({"dataset": name, "method": "min_cdar", "params": params, "tolerance": solver})

    # Black-Litterman expected returns: the prior alone, then each kind of view and of view
    # uncertainty, alone and mixed. Market capitalizations, not weights, on prices10x60.
    caps10 = [12.0, 3.5, 8.0, 1.2, 20.0, 4.4, 2.5, 9.1, 6.3, 5.0]
    linear = 1e-15
    for name, params in [
        ("prices10x60", {"market_weights": caps10, "risk_aversion": 2.5}),
        ("prices10x60", {"market_weights": caps10, "risk_aversion": 3.0, "risk_free_rate": 0.0001}),
        ("prices10x60", {"market_weights": caps10, "risk_aversion": 2.5, "views": [
            {"absolute": 4, "q": 0.002},
            {"relative": [0, 3], "q": 0.0005},
            {"portfolio": [0.5, 0.0, 0.5, 0.0, 0.0, -0.5, 0.0, -0.5, 0.0, 0.0], "q": 0.0003},
        ]}),
        ("prices10x60", {"market_weights": caps10, "risk_aversion": 2.5, "tau": 0.2, "views": [
            {"absolute": 4, "q": 0.002, "confidence": 0.8},
            {"relative": [0, 3], "q": 0.0005, "confidence": 0.3},
        ]}),
        ("prices10x60", {"market_weights": caps10, "risk_aversion": 2.5, "views": [
            {"absolute": 4, "q": 0.002, "confidence": 0.05},
            {"relative": [0, 3], "q": 0.0005, "confidence": 0.95},
        ]}),
        ("prices10x60", {"market_weights": caps10, "risk_aversion": 2.5, "shrinkage": 0.3, "views": [
            {"absolute": 4, "q": 0.002, "variance": 1e-6},
            {"relative": [0, 3], "q": 0.0005, "confidence": 0.6},
            {"absolute": 9, "q": -0.001},
            {"relative": [8, 1], "q": 0.0002, "confidence": 1.0},
        ]}),
        ("two_blocks5", {"market_weights": [0.3, 0.2, 0.2, 0.15, 0.15], "risk_aversion": 2.5, "views": [
            {"relative": [0, 3], "q": 0.001},
        ]}),
        ("near_singular4", {"market_weights": [0.25, 0.25, 0.25, 0.25], "risk_aversion": 2.0, "views": [
            {"absolute": 0, "q": 0.001, "confidence": 0.5},
            {"relative": [1, 2], "q": 0.0005, "variance": 0.0},
        ]}),
        ("orthogonal3", {"market_weights": [0.5, 0.3, 0.2], "risk_aversion": 2.5, "regularization": 1e-5, "views": [
            {"absolute": 2, "q": 0.01, "variance": 0.0},
        ]}),
    ]:
        out.append({"dataset": name, "method": "black_litterman", "params": params, "tolerance": linear})

    # Groups on long-only min variance and mean-variance: caps and floors on several assets'
    # total, disjoint and overlapping, with per-asset bounds and shrinkage, one group no
    # portfolio meets, and groups each portfolio can meet alone but not all at once.
    for name, params in [
        ("orthogonal3", {"bounds": [0.0, 1.0], "groups": [[[0, 1], 0.0, 0.5]]}),
        ("two_blocks5", {"bounds": [0.0, 0.4], "groups": [[[0, 1, 2], 0.0, 0.5], [[3, 4], 0.75, 1.0]]}),
        ("two_blocks5", {"bounds": [0.0, 1.0], "groups": [[[0, 1, 2], 0.0, 0.15], [[2, 3], 0.5, 0.6]]}),
        ("near_singular4", {"lower_bounds": [0.1, 0.0, 0.1, 0.0], "upper_bounds": [0.5, 0.6, 1.0, 0.35], "groups": [[[0, 3], 0.4, 0.7]]}),
        ("scales4", {"bounds": [0.0, 1.0], "groups": [[[0, 1], 0.6, 1.0]]}),
        ("rank_deficient6", {"bounds": [0.0, 0.5], "shrinkage": 0.3, "groups": [[[0, 1, 2], 0.0, 0.4], [[1, 4, 5], 0.35, 0.6]]}),
        ("orthogonal3", {"bounds": [0.0, 0.4], "groups": [[[0, 1], 0.9, 1.0]]}),
        ("orthogonal3", {"bounds": [0.0, 1.0], "groups": [[[0, 1], 0.7, 1.0], [[1, 2], 0.7, 1.0], [[0, 2], 0.7, 1.0]]}),
    ]:
        out.append({"dataset": name, "method": "long_only_min_variance", "params": params, "tolerance": solver})
    for name, params in [
        ("two_blocks5", {"risk_aversion": 5.0, "bounds": [0.0, 1.0], "expected_returns": mu5, "groups": [[[0, 2], 0.0, 0.4]]}),
        ("two_blocks5", {"risk_aversion": 50.0, "bounds": [0.0, 0.5], "expected_returns": mu5, "groups": [[[0, 1, 2], 0.0, 0.6], [[2, 3, 4], 0.5, 1.0]]}),
        ("near_singular4", {"risk_aversion": 100.0, "bounds": [0.0, 1.0], "groups": [[[1, 2], 0.0, 0.3], [[0, 1], 0.4, 1.0]]}),
        ("rank_deficient6", {"risk_aversion": 20.0, "shrinkage": 0.3, "bounds": [0.0, 0.4], "groups": [[[0, 1], 0.0, 0.3], [[1, 2, 3], 0.2, 0.5]]}),
    ]:
        out.append({"dataset": name, "method": "long_only_mean_variance", "params": params, "tolerance": solver})
    # Rebalancing with groups: a cap at exactly the least turnover into them, which clipping
    # each weight misses, and below it; a turnover penalty; costs, with and without a cap.
    for method, name, params in [
        ("rebalance_min_variance", "orthogonal3", {"current_weights": [0.6, 0.3, 0.1], "max_turnover": 1.0, "groups": [[[1, 2], 0.9, 1.0], [[0, 1], 0.0, 0.5]]}),
        ("rebalance_min_variance", "orthogonal3", {"current_weights": [0.6, 0.3, 0.1], "max_turnover": 0.9, "groups": [[[1, 2], 0.9, 1.0], [[0, 1], 0.0, 0.5]]}),
        ("rebalance_min_variance", "orthogonal3", {"current_weights": [0.6, 0.3, 0.1], "max_turnover": 0.5, "groups": [[[0, 2], 0.0, 0.5]]}),
        ("rebalance_min_variance", "two_blocks5", {"current_weights": [0.5, 0.0, 0.0, 0.25, 0.25], "turnover_penalty": 2e-4, "groups": [[[0, 1], 0.0, 0.3]]}),
        ("rebalance_mean_variance", "two_blocks5", {"risk_aversion": 50.0, "expected_returns": mu5, "current_weights": [0.2] * 5, "transaction_costs": 0.0005, "groups": [[[0, 2], 0.0, 0.35]]}),
        ("rebalance_mean_variance", "two_blocks5", {"risk_aversion": 50.0, "expected_returns": mu5, "current_weights": [0.2] * 5, "transaction_costs": 0.0002, "max_turnover": 0.3, "groups": [[[0, 2, 4], 0.0, 0.5], [[1, 3], 0.25, 1.0]]}),
        ("rebalance_mean_variance", "near_singular4", {"risk_aversion": 100.0, "current_weights": [0.25] * 4, "transaction_costs": 0.0001, "bounds": [0.0, 0.5], "groups": [[[0, 1], 0.85, 1.0]]}),
        ("rebalance_min_variance", "orthogonal3", {"current_weights": [0.6, 0.3, 0.1], "turnover_penalty": 1e-4, "groups": [[[0, 1], 0.7, 1.0], [[1, 2], 0.7, 1.0], [[0, 2], 0.7, 1.0]]}),
    ]:
        out.append({"dataset": name, "method": method, "params": params, "tolerance": solver})

    # Groups with a target: target returns inside the range, at each end, where the last two
    # assets tie, so the top's face leaves the split between them to the solver, and past it;
    # target volatilities inside, above the top's and below the floor; frontier points; and
    # rebalancing to a target with a cap, a penalty and costs. Groups no portfolio meets at
    # once are an error before any target.
    tied5 = [0.0012, 0.0004, 0.0009, 0.0007, 0.0007]
    capped = {"bounds": [0.0, 1.0], "expected_returns": tied5, "groups": [[[0, 2], 0.0, 0.4]]}
    # Tighter, so that the group binds inside the range too, which then runs to 0.000825.
    tight = {**capped, "groups": [[[0, 2], 0.0, 0.25]]}
    near = {"bounds": [0.0, 1.0], "groups": [[[1, 2], 0.0, 0.3], [[0, 1], 0.4, 1.0]]}
    pairs = {"bounds": [0.0, 1.0], "groups": [[[0, 1], 0.7, 1.0], [[1, 2], 0.7, 1.0], [[0, 2], 0.7, 1.0]]}
    for name, params in [
        ("two_blocks5", {**tight, "target_return": 0.0008}),
        ("two_blocks5", {**capped, "target_return": 0.0009}),
        ("two_blocks5", {**capped, "target_return": 0.0004}),
        ("two_blocks5", {**capped, "target_return": 0.001}),
        ("near_singular4", {**near, "target_return": 0.001}),
        ("orthogonal3", {**pairs, "target_return": 0.0}),
        ("two_blocks5", {**capped, "target_volatility": 0.0068}),
        ("two_blocks5", {**capped, "target_volatility": 0.0075}),
        ("two_blocks5", {**capped, "target_volatility": 0.0065}),
        ("near_singular4", {**near, "target_volatility": 0.0093}),
    ]:
        out.append({"dataset": name, "method": "long_only_mean_variance", "params": params, "tolerance": solver})
    for name, params in [
        ("two_blocks5", {**tight, "points": 4, "point": 1}),
        ("two_blocks5", {**tight, "points": 4, "point": 2}),
        ("two_blocks5", {**tight, "points": 4, "point": 3}),
        ("near_singular4", {**near, "points": 3, "point": 1}),
    ]:
        out.append({"dataset": name, "method": "long_only_frontier", "params": params, "tolerance": solver})
    rebalanced = {**tight, "current_weights": [0.2] * 5}
    for params in [
        {**rebalanced, "target_return": 0.0008, "max_turnover": 1.0},
        {**rebalanced, "target_return": 0.0008, "max_turnover": 0.65},
        {**rebalanced, "target_return": 0.0008, "max_turnover": 0.0},
        {**rebalanced, "target_return": 0.0008, "turnover_penalty": 1e-4},
        {**rebalanced, "target_return": 0.00065, "transaction_costs": 0.0002},
        {**rebalanced, "target_return": 0.00065, "transaction_costs": 0.0002, "max_turnover": 0.5},
    ]:
        out.append({"dataset": "two_blocks5", "method": "rebalance_mean_variance", "params": params, "tolerance": solver})
    return out


def drift(committed: dict, fresh: dict) -> list[str]:
    """Differences between the committed fixtures and a fresh run that exceed noise."""
    problems = []
    if len(committed["cases"]) != len(fresh["cases"]):
        return [f"{len(committed['cases'])} committed cases, {len(fresh['cases'])} regenerated"]
    for old, new in zip(committed["cases"], fresh["cases"]):
        label = f"{new['dataset']} / {new['method']} {new.get('params', {})}"
        keys = ("dataset", "method", "params", "error")
        if any(old.get(key) != new.get(key) for key in keys) or ("weights" in old) != ("weights" in new):
            problems.append(f"{label}: case changed")
            continue
        # Tolerances come from the condition number, which carries platform noise, so
        # only a change of more than 2x counts as a different tolerance rule.
        old_tol, new_tol = old["tolerance"], new["tolerance"]
        if (old_tol == 0) != (new_tol == 0) or (old_tol and not 0.5 <= new_tol / old_tol <= 2.0):
            problems.append(f"{label}: tolerance changed from {old_tol} to {new_tol}")
        if "weights" not in new:
            continue
        old_w, new_w = np.array(old["weights"]), np.array(new["weights"])
        if old_w.shape != new_w.shape:
            problems.append(f"{label}: {old_w.size} committed weights, {new_w.size} regenerated")
            continue
        allowed = max(old["tolerance"], new["tolerance"]) / 10
        moved = np.max(np.abs(old_w - new_w) / np.maximum(np.abs(old_w), 1.0))
        # Written as "not <=" so that a NaN counts as drift.
        if not moved <= allowed:
            problems.append(f"{label}: weights moved by {moved:.2e} (allowed {allowed:.0e})")
    return problems


def main() -> None:
    check = "--check" in sys.argv[1:]
    datasets = json.loads(DATASETS.read_text())
    returns_by_dataset = {name: load_returns(dataset) for name, dataset in datasets.items()}
    results = []
    for case in cases(datasets):
        returns = returns_by_dataset[case["dataset"]]
        params = case.get("params", {})
        adjusted = adjust(np.cov(returns, rowvar=False), params.get("shrinkage"), params.get("regularization"))
        outcome = run(case, returns, adjusted)
        if isinstance(outcome, tuple):
            outcome, case[{"min_mad": "mad", "min_cdar": "cdar"}.get(case["method"], "cvar")] = outcome
        if isinstance(outcome, str):
            case["error"] = outcome
        elif not np.all(np.isfinite(outcome)):
            raise ValueError(f"non-finite reference weights for {case}: {outcome}")
        else:
            case["weights"] = [float(w) for w in outcome]
        if case["method"] in ("rebalance_min_variance", "rebalance_mean_variance", "min_variance", "long_only_min_variance", "long_only_mean_variance", "long_only_max_sharpe", "max_diversification", "mean_variance", "max_sharpe", "frontier", "long_only_frontier"):
            # A numerically singular covariance has its null space truncated, which
            # every solver does alike. Short of that, any solver loses about cond(Σ) · ε
            # of accuracy, so ill-conditioned cases get a proportionally looser tolerance.
            # Every solve is in correlation units, so its accuracy depends on the
            # correlation matrix's conditioning, not on each asset's units.
            condition = float(np.linalg.cond(correlation(adjusted)))
            case["condition_number"] = float(f"{condition:.3e}")
            singular = condition > 1.0 / (adjusted.shape[0] * np.finfo(float).eps)
            if not singular:
                case["tolerance"] = max(case["tolerance"], float(f"{condition * 1e-14:.1e}"))
        results.append(case)

    versions = {"python": platform.python_version()}
    for package in ["numpy", "pandas", "scipy", "pyportfolioopt", "riskfolio-lib"]:
        versions[package] = importlib.metadata.version(package)
    fresh = {"generated_with": versions, "cases": results}

    if check:
        problems = drift(json.loads(OUTPUT.read_text()), fresh)
        for problem in problems:
            print(problem)
        print(f"{len(problems)} of {len(results)} cases drifted from {OUTPUT}")
        sys.exit(1 if problems else 0)

    write_json(OUTPUT, fresh)
    errors = sum("error" in case for case in results)
    print(f"wrote {len(results)} cases ({errors} expected errors) to {OUTPUT}")


if __name__ == "__main__":
    main()
