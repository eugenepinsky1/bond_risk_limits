"""Solve every portfolio in the paper and store weights and daily returns.

python scripts/run_backtests.py   ->  results/backtests.pkl (not tracked; about 5 minutes on two cores)
"""
import itertools
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from backtest import staggered
from bonds import BENCHMARKS, ROOT, load_panels, target_weights
from risk_measures import MEASURES

CAPS, WINDOWS, TARGETS = (0.3, 0.6, 1.0), (126, 252), (0.4, 0.6, 0.8, 1.0)
FILE = ROOT / "results" / "backtests.pkl"


def settings():
    s = [("main", "limit", b, c, w, "") for b, c, w in itertools.product(BENCHMARKS, CAPS, WINDOWS)]
    s += [("main", "rate", t, c, w, "") for t, c, w in itertools.product(TARGETS, CAPS, WINDOWS)]
    for w in WINDOWS:
        s.append(("treasury", "limit", "IEI", 0.6, w, ""))
        s += [(p, "limit", b, 0.6, w, v) for b in BENCHMARKS for p, v in (("wide", ""), ("main", "5day"))]
        s += [(p, "rate", t, 0.6, w, v) for t in TARGETS[:3]
              for p, v in (("treasury", ""), ("wide", ""), ("main", "lad"), ("main", "5day"))]
    return s


def job(a):
    return a, target_weights(PANELS[a[0][0]], *a)


def start_worker():
    global PANELS
    PANELS = load_panels()


if __name__ == "__main__":
    panels = load_panels()
    with Pool(initializer=start_worker) as pool:
        solved = pool.map(job, [(s, m) for s in settings() for m in MEASURES], chunksize=3)
    out, failed = {}, 0
    for (s, m), (w, f, vol) in solved:
        failed += f
        p = panels[s[0]]
        run = lambda every, cost: staggered(w, np.nan_to_num(p.returns), p.cash, p.starts, every, cost)
        r, turnover = run(3, 2e-4)
        out[s, m] = {"weights": w, "window_vol": vol, "base": r, "turnover": turnover}
        if s[0] == "main" and not s[5]:
            out[s, m].update(cost10=run(3, 1e-3)[0], monthly=run(1, 2e-4)[0], semiannual=run(6, 2e-4)[0])
    FILE.write_bytes(pickle.dumps(out))
    print(f"{sum(len(o['weights']) for o in out.values())} problems, {failed} without a solution")
