"""Exchange rates for heavy-tailed distributions, by numerical integration of the quantile function."""
import numpy as np
from scipy import stats

_u = (np.arange(2_000_000) + 0.5) / 2e6
_t = 2 * _u - 1
_SCORES = {
    "mad": np.where(_u < 0.5, -1.0, 1.0),
    "mad_tail": np.where(_u < 0.25, -2.0, np.where(_u >= 0.75, 2.0, 0.0)),
    "lscale": _t,
    "lscale_tail": _t + (5 * _t**3 - 3 * _t) / 3,  # theta = 2/3
    "cvar": np.where(_u < 0.05, -19.0, 1.0),
}
_normal = stats.norm.ppf(_u)
_C = {m: (_normal * s).mean() for m, s in _SCORES.items()}


def _rates(quantiles, sigma):
    return {m: _C[m] * sigma / (quantiles * s).mean() for m, s in _SCORES.items()}


def student_t(dof):
    return _rates(stats.t.ppf(_u, dof), (dof / (dof - 2)) ** 0.5)


def mixture(p, ratio):
    """Normal returns whose volatility is `ratio` times larger on a share `p` of days."""
    x = np.linspace(-50, 50, 1_000_001)
    cdf = (1 - p) * stats.norm.cdf(x) + p * stats.norm.cdf(x / ratio)
    return _rates(np.interp(_u, cdf, x), (1 - p + p * ratio**2) ** 0.5)


def quantile_range_rates(p):
    """Exchange rates of the range between quantiles p and 1 - p for two heavy-tailed distributions."""
    normal = 2 * stats.norm.ppf(1 - p)
    x = np.linspace(-50, 50, 1_000_001)
    cdf = 0.95 * stats.norm.cdf(x) + 0.05 * stats.norm.cdf(x / 5)
    high, low = np.interp([1 - p, p], cdf, x)
    return {"t4": normal * 2**0.5 / (2 * stats.t.ppf(1 - p, 4)), "mixture": normal * (0.95 + 0.05 * 25) ** 0.5 / (high - low)}
