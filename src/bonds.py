"""Fund lists, data, and the portfolios of the paper."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import DAYS, first_starts
from risk_measures import risk, solve

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

CLASS = {
    "SHV": "Bills",
    **dict.fromkeys(["SHY", "IEI", "IEF", "TLH", "TLT", "GOVT", "AGZ"], "Treasury"),
    **dict.fromkeys(["TIP", "STIP"], "TIPS"),
    "MBB": "Mortgage",
    **dict.fromkeys(["MUB", "SUB"], "Municipal"),
    **dict.fromkeys(["IGSB", "IGIB", "IGLB", "LQD", "USIG", "SLQD", "FLOT"], "IG corporate"),
    **dict.fromkeys(["HYG", "SHYG", "USHY", "FALN"], "High yield"),
    **dict.fromkeys(["EMB", "LEMB"], "Emerging"),
}
CLASSES = ["Bills", "Treasury", "TIPS", "Mortgage", "Municipal", "IG corporate", "High yield", "Emerging"]
MAIN = ["SHV", "SHY", "IEI", "IEF", "TLH", "TLT", "TIP", "MBB", "MUB", "IGSB", "IGIB", "LQD", "HYG", "EMB"]
TREASURY = ["SHV", "SHY", "IEI", "IEF", "TLH", "TLT"]
BENCHMARKS = ["AGG", "IEI", "IEF"]


@dataclass
class Panel:
    funds: list
    dates: pd.DatetimeIndex
    returns: np.ndarray
    cash: np.ndarray
    yields: np.ndarray      # trailing 12-month distributions / price, known the day before
    benchmarks: dict
    starts: np.ndarray      # positions of the rebalancing dates


def load_panels():
    """main: 14 funds from 2009; treasury: six of them; wide: 26 funds that enter after a year of data."""
    read = lambda f: pd.read_csv(DATA / f, index_col="Date", parse_dates=True)
    price, close, paid = read("adjusted_close.csv"), read("close.csv"), read("distributions.csv")
    bill = read("treasury_bill.csv").iloc[:, 0]
    cash = bill.reindex(price.index).ffill().shift(1).clip(lower=0) / 100 / DAYS
    yields = (paid.reindex(price.index).fillna(0).rolling(DAYS).sum() / close).shift(1)
    common = price[MAIN].dropna().index

    def panel(funds, wide=False):
        r = (price[funds].loc["2005-01-01":] if wide else price[funds].loc[common]).pct_change().iloc[1:]
        first = "2008-01-01" if wide else str(r.index[DAYS].date())
        return Panel(funds, r.index, r.to_numpy(), cash.reindex(r.index).to_numpy(), yields[funds].reindex(r.index).to_numpy(),
                     {b: price[b].pct_change().reindex(r.index).to_numpy() for b in BENCHMARKS}, first_starts(r.index, first))

    return {"main": panel(MAIN), "treasury": panel(TREASURY), "wide": panel([f for f in price if f in CLASS], wide=True)}


def beta_least_squares(x, z):
    d = z - z.mean()
    return ((x - x.mean(0)) * d[:, None]).sum(0) / (d**2).sum()


def beta_absolute(x, z):
    """Slopes that minimize the sum of absolute residuals, by reweighted least squares."""
    out = []
    for col in x.T:
        a, b = 0.0, np.polyfit(z, col, 1)[0]
        for _ in range(60):
            w = 1 / np.maximum(np.abs(col - a - b * z), 1e-7)
            zm, cm = (w * z).sum() / w.sum(), (w * col).sum() / w.sum()
            new = (w * (z - zm) * (col - cm)).sum() / (w * (z - zm) ** 2).sum()
            a = cm - new * zm
            if abs(new - b) < 1e-8:
                break
            b = new
        out.append(new)
    return np.array(out)


def five_day(x):
    return sum(x[4 - j: len(x) - j] for j in range(5))


def target_weights(panel, setting, measure):
    """Weights at every rebalancing date, the number of dates without a solution, and in-window volatility.

    setting = (panel name, design, key, cap, window, variant)
      design "limit"  maximize yield with risk no larger than that of benchmark `key`
      design "rate"   minimize risk with sensitivity `key` to IEF
      variant         "", "5day" (overlapping five-day returns), or "lad" (absolute-deviation sensitivities)
    """
    name, design, key, cap, window, variant = setting
    p, dates = panel, panel.starts
    weights, volatility, failed = np.zeros((len(dates), len(p.funds))), np.zeros(len(dates)), 0
    reference = p.benchmarks[key] if design == "limit" else p.returns[:, p.funds.index("IEF")]
    for k, i in enumerate(dates):
        ok = ~np.isnan(p.returns[i - window:i]).any(0) & ~np.isnan(p.yields[i])
        if name == "wide":
            ok &= ~np.isnan(p.returns[max(0, i - DAYS):i]).any(0)
        x, z = p.returns[i - window:i][:, ok], reference[i - window:i]
        if variant == "5day":
            x, z = five_day(p.returns[i - window - 4:i][:, ok]), five_day(reference[i - window - 4:i])
        if design == "limit":
            w, solved = solve(measure, x, objective=p.yields[i][ok], limit=risk(measure, z), cap=cap)
        else:
            beta = (beta_absolute if variant == "lad" else beta_least_squares)(x, z)
            w, solved = solve(measure, x, exposure=(beta, key), cap=cap)
        failed += not solved
        weights[k, ok], volatility[k] = w, (x @ w).std()
    return weights, failed, volatility
