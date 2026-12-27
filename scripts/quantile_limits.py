"""Yield-seeking portfolios under limits on quantile ranges, compared with a volatility limit.

python scripts/quantile_limits.py   ->  results/quantile_limits.csv   (about 6 minutes on two cores)

Run after run_backtests.py, whose portfolios serve as starting points.
"""
import os
import pickle
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

from run_backtests import FILE, ROOT, settings  # also sets the import path
from backtest import DAYS, bootstrap_indices, staggered
from bonds import CLASS, load_panels
from compare_measures import STATS, statistics
from quantile_ranges import RANGES, exchange_rate, max_yield, width
from risk_measures import MEASURES
from theory import quantile_range_rates


def job(a):
    s, name = a
    p, tail = PANEL, RANGES[name]
    key, cap, window = s[2:5]
    weights, vol, spread = np.zeros((len(p.starts), len(p.funds))), np.zeros(len(p.starts)), []
    for k, i in enumerate(p.starts):
        x = p.returns[i - window:i]
        limit = width(p.benchmarks[key][i - window:i], tail)
        w, values = max_yield(x, tail, p.yields[i], limit, cap, [RUNS[s, m]["weights"][k] for m in MEASURES])
        assert w is not None and width(x @ w, tail) <= limit * (1 + 1e-6)
        weights[k], vol[k] = w, (x @ w).std()
        spread.append(max(values) - min(values))
    return weights, vol, np.mean(spread)


def start_worker():
    global PANEL, RUNS
    PANEL, RUNS = load_panels()["main"], pickle.loads(FILE.read_bytes())


if __name__ == "__main__":
    start_worker()
    group = [s for s in settings() if s[0] == "main" and s[1] == "limit" and not s[5]]
    with Pool(initializer=start_worker) as pool:
        solved = dict(zip([(s, n) for s in group for n in RANGES], pool.map(job, [(s, n) for s in group for n in RANGES], chunksize=1)))
    cash = PANEL.cash[PANEL.starts[0]:]
    runs = {k: staggered(v[0], PANEL.returns, PANEL.cash, PANEL.starts, 3, 2e-4) for k, v in solved.items()}
    names = ["vol", "mad"] + list(RANGES)
    r = np.stack([[RUNS[s, n]["base"] if n in MEASURES else runs[s, n][0] for n in names] for s in group])
    point = statistics(r, cash)
    draws = np.stack([statistics(r[:, :, i], cash[i]).mean(1) for i in bootstrap_indices(len(cash), 2000)])
    funds = {f: PANEL.returns[PANEL.starts[0]:, PANEL.funds.index(f)] for f in ("IEF", "HYG")}
    risky = [i for i, f in enumerate(PANEL.funds) if CLASS[f] in ("High yield", "Emerging")]
    rows = []
    for name, tail in RANGES.items():
        j = names.index(name)
        w = np.stack([solved[s, name][0] for s in group])
        row = {"range": name, **quantile_range_rates(tail), **{f: exchange_rate(x, tail) for f, x in funds.items()},
               "allowed": np.mean([100 * ((solved[s, name][1] / RUNS[s, "vol"]["window_vol"]).mean() - 1) for s in group]),
               "yield": (w * PANEL.yields[PANEL.starts]).sum(2).mean() * 100, "high_yield_and_emerging": w[:, :, risky].sum(2).mean() * 100,
               "turnover": np.mean([runs[s, name][1] for s in group]), "yield_spread_of_local_optima_bp": 1e4 * np.mean([solved[s, name][2] for s in group])}
        for q, stat in enumerate(STATS):
            low, high = np.percentile(draws[:, q, j], [2.5, 97.5])
            row.update({stat: point[q, :, j].mean(), f"{stat}_low": low, f"{stat}_high": high, f"{stat}_positive": (point[q, :, j] > 0).sum()})
        gap = draws[:, 0, j] - draws[:, 0, 1]
        row.update(minus_mad=(point[0, :, j] - point[0, :, 1]).mean(), minus_mad_low=np.percentile(gap, 2.5), minus_mad_high=np.percentile(gap, 97.5))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "quantile_limits.csv", index=False, float_format="%.10g")
    print(out.set_index("range").T.round(3).to_string())
