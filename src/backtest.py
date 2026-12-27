"""Rebalancing schedules, drifting holdings, costs, and the bootstrap."""
import numpy as np

DAYS = 252


def month_starts(index):
    ym = np.asarray(index.year * 12 + index.month)
    return np.array([np.argmax(ym == m) for m in np.unique(ym)])


def first_starts(index, start):
    """Month starts on or after the date `start`."""
    s = month_starts(index)
    return s[index[s] >= start]


def run_schedule(weights, returns, cash, starts, every, offset, cost):
    """Daily returns when rebalancing every `every` months, first at month `offset`.

    Holdings drift between rebalancing dates. `cost` is charged per unit of risky-asset
    turnover, measured from the drifted holdings. The initial purchase is free.
    """
    first, n = starts[0], len(returns)
    out = np.empty(n - first)
    hold = np.zeros(returns.shape[1])
    in_cash, turnover = 1.0, 0.0
    dates = set(range(offset, len(starts), every)) | {0}
    for k, a in enumerate(starts):
        b = starts[k + 1] if k + 1 < len(starts) else n
        charge = 0.0
        if k in dates:
            traded = np.abs(weights[k] - hold).sum() if k else 0.0
            turnover += traded
            charge = cost * traded
            hold, in_cash = weights[k].copy(), 1 - weights[k].sum()
        risky = np.cumprod(1 + returns[a:b], 0) * hold
        safe = np.cumprod(1 + cash[a:b]) * in_cash
        value = risky.sum(1) + safe
        r = value / np.r_[1, value[:-1]] - 1
        r[0] = (1 + r[0]) * (1 - charge) - 1
        out[a - first:b - first] = r
        hold, in_cash = risky[-1] / value[-1], safe[-1] / value[-1]
    return out, turnover / ((n - first) / DAYS)


def staggered(weights, returns, cash, starts, every, cost):
    """Capital split equally over all possible starting months, so no single month matters."""
    runs = [run_schedule(weights, returns, cash, starts, every, o, cost) for o in range(every)]
    value = np.cumprod(1 + np.array([r for r, _ in runs]), 1).mean(0)
    return value / np.r_[1, value[:-1]] - 1, np.mean([t for _, t in runs])


def worst_loss(r, share=0.01):
    """Average loss on the worst `share` of days."""
    k = int(share * len(r))
    return -np.partition(r, k)[:k].mean()


def bootstrap_indices(n, resamples, seed=4, mean_block=21):
    """Stationary bootstrap of Politis and Romano (1994)."""
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        new = rng.random(n) < 1 / mean_block
        new[0] = True
        start = rng.integers(0, n, n)
        block = np.cumsum(new) - 1
        first = np.flatnonzero(new)
        yield (start[first][block] + np.arange(n) - first[block]) % n
