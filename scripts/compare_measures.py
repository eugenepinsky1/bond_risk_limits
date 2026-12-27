"""Differences from the volatility portfolio with bootstrap confidence intervals, and average holdings.

python scripts/compare_measures.py   ->  results/differences.csv, averages.csv, allowed_vs_realized.csv
"""
import pickle

import numpy as np
import pandas as pd

from run_backtests import CAPS, FILE, ROOT, TARGETS, WINDOWS, settings  # also sets the import path
from backtest import DAYS, bootstrap_indices, worst_loss
from bonds import BENCHMARKS, CLASS, CLASSES, MAIN, load_panels
from risk_measures import MEASURES, risk

STATS = ["volatility", "worst_loss", "sharpe"]


def statistics(r, cash):
    """(statistic, setting, measure): percentage differences in volatility and loss, difference in Sharpe ratio."""
    k = int(0.01 * r.shape[2])
    vol = r.std(2)
    loss = -np.partition(r, k, axis=2)[:, :, :k].mean(2)
    sharpe = (r - cash).mean(2) / (r - cash).std(2) * DAYS**0.5
    return np.stack([100 * (vol / vol[:, :1] - 1), 100 * (loss / loss[:, :1] - 1), sharpe - sharpe[:, :1]])


def compare(label, group, series="base", days=None, resamples=1000):
    p = panels[group[0][0]]
    r = np.stack([[runs[s, m][series] for m in MEASURES] for s in group])
    cash = p.cash[p.starts[0]:]
    if days is not None:
        r, cash = r[:, :, days], cash[days]
    point = statistics(r, cash)
    draws = np.stack([statistics(r[:, :, i], cash[i]).mean(1) for i in bootstrap_indices(len(cash), resamples)])
    for j, m in enumerate(MEASURES[1:], 1):
        row = {"variation": label, "measure": m, "settings": len(group)}
        for q, name in enumerate(STATS):
            mean, d = point[q, :, j].mean(), draws[:, q, j]
            low, high = np.percentile(d, [2.5, 97.5])
            row.update({name: mean, f"{name}_low": low, f"{name}_high": high,
                        f"{name}_p": (1 + (np.abs(d - mean) >= abs(mean)).sum()) / (resamples + 1),
                        f"{name}_positive": (point[q, :, j] > 0).sum()})
        rows.append(row)
    return point, draws


if __name__ == "__main__":
    panels, runs, rows = load_panels(), pickle.loads(FILE.read_bytes()), []
    main = panels["main"]
    dates = main.dates[main.starts[0]:]
    stress = (dates >= "2020-02-20") & (dates <= "2020-04-30")
    early = dates < "2018-01-01"
    pick = lambda panel, design, variant="": [s for s in settings() if (s[0], s[1], s[5]) == (panel, design, variant)]
    averages = []
    for design, keys in (("limit", BENCHMARKS), ("rate", TARGETS)):
        g = pick("main", design)
        point, draws = compare(f"{design}: all", g, resamples=2000)
        i, j = MEASURES.index("mad"), MEASURES.index("lscale")
        gap = draws[:, 0, i] - draws[:, 0, j]
        print(design, "volatility, H minus second L-moment:", (point[0, :, i] - point[0, :, j]).mean().round(2), np.percentile(gap, [2.5, 97.5]).round(2))
        compare(f"{design}: without Feb 20 to Apr 30, 2020", g, days=~stress, resamples=2000)
        compare(f"{design}: 2009-2017", g, days=early, resamples=2000)
        compare(f"{design}: 2018-2026", g, days=~early, resamples=2000)
        for name in ("monthly", "semiannual", "cost10"):
            compare(f"{design}: {name}", g, series=name)
        for k in keys:
            compare(f"{design}: key {k}", [s for s in g if s[2] == k])
        for c in CAPS:
            compare(f"{design}: cap {c}", [s for s in g if s[3] == c])
        for w in WINDOWS:
            compare(f"{design}: window {w}", [s for s in g if s[4] == w])
        for panel, variant in (("treasury", ""), ("wide", ""), ("main", "5day"), ("main", "lad")):
            if pick(panel, design, variant):
                compare(f"{design}: {panel} {variant}".strip(), pick(panel, design, variant))
        for m in MEASURES:
            w = np.stack([runs[s, m]["weights"] for s in g])
            r = np.stack([runs[s, m]["base"] for s in g])
            value = np.cumprod(1 + r, 1)
            excess = r - main.cash[main.starts[0]:]
            averages.append({
                "design": design, "measure": m, "volatility": r.std(1).mean() * DAYS**0.5 * 100,
                "worst_loss": np.mean([worst_loss(x) for x in r]) * 100,
                "drawdown": (1 - value / np.maximum.accumulate(value, 1)).max(1).mean() * 100,
                "return": (value[:, -1] ** (DAYS / r.shape[1]) - 1).mean() * 100,
                "sharpe": (excess.mean(1) / excess.std(1)).mean() * DAYS**0.5,
                "turnover": np.mean([runs[s, m]["turnover"] for s in g]),
                **{c: w[:, :, [MAIN.index(f) for f in MAIN if CLASS[f] == c]].sum(2).mean() * 100 for c in CLASSES},
                "yield": (w * main.yields[main.starts]).sum(2).mean() * 100})
    pd.DataFrame(rows).to_csv(ROOT / "results" / "differences.csv", index=False, float_format="%.10g")
    pd.DataFrame(averages).to_csv(ROOT / "results" / "averages.csv", index=False, float_format="%.10g")

    points = []
    for s in pick("main", "limit") + pick("treasury", "limit"):
        for m in MEASURES[1:]:
            a, b = runs[s, m], runs[s, "vol"]
            points.append({"funds": s[0], "benchmark": s[2], "cap": s[3], "window": s[4], "measure": m,
                           "allowed": 100 * ((a["window_vol"] / b["window_vol"]).mean() - 1),
                           "realized": 100 * (a["base"].std() / b["base"].std() - 1)})
    points = pd.DataFrame(points)
    points.to_csv(ROOT / "results" / "allowed_vs_realized.csv", index=False, float_format="%.10g")
    q = points[points.funds == "main"]
    print("correlation of allowed and realized extra volatility:", round(q.allowed.corr(q.realized), 2))
    binds = [np.mean([risk(m, main.returns[i - s[4]:i] @ runs[s, m]["weights"][k]) >= 0.999 * risk(m, main.benchmarks[s[2]][i - s[4]:i])
                      for k, i in enumerate(main.starts)]) for s in pick("main", "limit") for m in MEASURES]
    print(f"the limit binds at {np.mean(binds):.0%} of dates on average, at least {min(binds):.0%}")
