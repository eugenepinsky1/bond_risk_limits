import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from backtest import bootstrap_indices, run_schedule
from bonds import add_omitted, beta_absolute, beta_least_squares
from quantile_ranges import RANGES, max_yield, width
from risk_measures import MEASURES, NORMAL_VALUE, exchange_rate, order_weights, risk, risk_and_gradient, solve, t_m
from theory import mixture, student_t


@pytest.fixture
def panel():
    rng = np.random.default_rng(3)
    chol = np.linalg.cholesky(0.7 * np.eye(8) + 0.3)
    return rng.standard_t(4, size=(126, 8)) @ chol.T * np.linspace(0.5, 2, 8) / 100


def test_definitions():
    x = np.sort(np.random.default_rng(1).standard_t(3, size=400))
    lo, hi = x[:200], x[200:]
    h = np.abs(x - np.median(x)).mean()
    assert risk("mad", x) == pytest.approx(h)
    assert t_m(x) == pytest.approx((np.abs(lo - np.median(lo)).mean() + np.abs(hi - np.median(hi)).mean()) / 2 / h)
    assert risk("lscale", x) == pytest.approx(np.abs(x[:, None] - x).sum() / (400 * 399) / 2)


@pytest.mark.parametrize("measure", MEASURES)
def test_normal_constants(measure):
    assert risk(measure, np.random.default_rng(5).normal(size=400_000)) == pytest.approx(NORMAL_VALUE[measure], rel=0.01)


@pytest.mark.parametrize("measure", MEASURES[1:])
@pytest.mark.parametrize("n", [126, 252])
def test_convexity_condition(measure, n):
    assert (np.diff(order_weights(measure, n)) >= -1e-14).all()


@pytest.mark.parametrize("p, ratio", [(0.01, 5), (0.05, 3), (0.2, 3)])
def test_proposition_1(p, ratio):
    e = mixture(p, ratio)
    states = np.array([1.0, ratio**2])
    prob = np.array([1 - p, p])
    sigma = (prob @ states) ** 0.5
    pair = np.sqrt((states[:, None] + states) / 2)
    assert e["mad"] == pytest.approx(sigma / (prob @ np.sqrt(states)), rel=1e-3)
    assert e["lscale"] == pytest.approx(sigma / (prob @ pair @ prob), rel=1e-3)
    assert e["mad"] > e["lscale"] > 1


def test_ranking_fails_for_a_two_point_distribution():
    x = np.repeat([0.0, 1.0], [60_000, 40_000])
    assert exchange_rate("mad", x) == pytest.approx(0.98, abs=0.005)
    assert exchange_rate("lscale", x) == pytest.approx(1.15, abs=0.005)


def test_raw_ordering():
    rng = np.random.default_rng(7)
    for x in (rng.normal(size=300), rng.exponential(size=300), rng.random(300), rng.standard_t(2, size=300)):
        assert risk("mad", x) / 2 <= risk("lscale", x) <= risk("mad", x) * 300 / 299
        assert risk("mad", x) <= risk("vol", x)


def test_student_t_with_many_degrees_of_freedom_is_nearly_normal():
    assert all(abs(v - 1) < 0.005 for v in student_t(500).values())


@pytest.mark.parametrize("measure", MEASURES)
def test_limit_is_respected_and_optimal(measure, panel):
    income = np.linspace(0.01, 0.06, 8)
    limit = risk(measure, panel[:, 3])
    w, ok = solve(measure, panel, objective=income, limit=limit, cap=0.6)
    f = lambda v: risk_and_gradient(measure, panel, v)
    assert ok and w.sum() == pytest.approx(1) and w.max() <= 0.6 + 1e-9 and f(w)[0] <= limit * (1 + 2e-6)
    rng = np.random.default_rng(6)
    for _ in range(4):
        z = minimize(lambda v: -v @ income * 100, rng.dirichlet(np.ones(8)), jac=lambda v: -income * 100, bounds=[(0, 0.6)] * 8,
                     constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1},
                                  {"type": "ineq", "fun": lambda v: 1 - f(v)[0] / limit, "jac": lambda v: -f(v)[1] / limit}])
        if abs(z.x.sum() - 1) < 1e-6 and f(z.x)[0] <= limit * (1 + 1e-6):
            assert z.x @ income <= w @ income + 1e-6


@pytest.mark.parametrize("measure", MEASURES)
def test_fixed_exposure(measure, panel):
    beta = beta_least_squares(panel, panel[:, 4])
    w, ok = solve(measure, panel, exposure=(beta, 0.5), cap=0.6)
    assert ok and w.sum() == pytest.approx(1) and w @ beta == pytest.approx(0.5)


def test_sensitivities():
    rng = np.random.default_rng(8)
    z = rng.normal(size=300)
    x = np.column_stack([0.5 * z + rng.normal(size=300) * 0.1, -z + rng.normal(size=300) * 0.1])
    assert beta_least_squares(x, z) == pytest.approx([0.5, -1], abs=0.03)
    x[:3] += 50  # outliers move least squares but not the absolute-deviation fit
    assert beta_absolute(x, z) == pytest.approx([0.5, -1], abs=0.03)


def test_buy_and_hold_drifts():
    r = np.array([[0.1, 0.0], [0.0, 0.1], [0.1, 0.0]])
    out, turnover = run_schedule(np.array([[0.5, 0.5]]), r, np.zeros(3), np.array([0]), 1, 0, 0.01)
    assert np.prod(1 + out) == pytest.approx(0.5 * 1.21 + 0.5 * 1.1) and turnover == 0


def test_bootstrap_blocks():
    i = next(bootstrap_indices(50_000, 1))
    assert np.mean(np.diff(i) != 1) == pytest.approx(1 / 21, rel=0.1)


@pytest.mark.parametrize("tail", RANGES.values())
def test_quantile_limit(tail, panel):
    income = np.linspace(0.01, 0.06, 8)
    limit = width(panel[:, 3], tail)
    w, values = max_yield(panel, tail, income, limit, 0.6, [np.ones(8) / 8, np.eye(8)[0]])
    assert w.sum() == pytest.approx(1) and w.max() <= 0.6 + 1e-9
    assert width(panel @ w, tail) <= limit * (1 + 1e-6) and w @ income == pytest.approx(max(values))


def test_quantile_range_is_not_convex():
    x = np.array([[-9, 0], [0, -9], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [1, 0], [0, 1]], float)
    assert width(x @ [0.5, 0.5], 0.1) > (width(x[:, 0], 0.1) + width(x[:, 1], 0.1)) / 2


def test_omitted_distribution_is_restored_once():
    days = pd.to_datetime(["2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21"])
    close = pd.DataFrame({"TLH": [100.0, 100.0, 99.0, 99.0], "TLT": [50.0, 50.0, 49.5, 49.5]}, index=days)
    price = close.assign(TLT=[49.5, 49.5, 49.5, 49.5])
    paid = pd.DataFrame({"TLH": [0.0], "TLT": [0.5]}, index=days[[2]])
    omitted = {("2026-12-18", "TLH"): 1.0, ("2026-12-18", "TLT"): 0.5}
    once = add_omitted(price, close, paid, omitted)
    assert np.allclose(once[0]["TLH"].pct_change().iloc[1:], 0)
    assert once[0]["TLT"].equals(price["TLT"])
    assert once[2].loc["2026-12-18", "TLH"] == 1.0 and price["TLH"].iloc[0] == 100.0
    twice = add_omitted(*once, omitted)
    assert all(a.equals(b) for a, b in zip(once, twice))
