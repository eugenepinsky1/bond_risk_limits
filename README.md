# How Much Volatility Fits Under a Risk Limit?

Code for the working paper *How Much Volatility Fits Under a Risk Limit? Median MAD, L-Moments, and Tail Risk in Bond ETF Portfolios* by Eugene Pinsky.

A portfolio may be no riskier than its benchmark. How much volatility that allows depends on the measure in which risk is stated, because measures differ in how they treat heavy tails. We compare six measures on US bond ETFs from 2009 to 2026.

| Name in code | Measure |
|---|---|
| `vol` | Standard deviation |
| `mad` | H, mean absolute deviation about the **median** |
| `mad_tail` | H(1 + T_M), where T_M is the MAD-based kurtosis |
| `lscale` | Second L-moment (half of Gini's mean difference) |
| `lscale_tail` | Second L-moment plus the largest multiple of the fourth that stays convex |
| `cvar` | Mean minus the average of the worst 5% of returns |

## Main result

Portfolios that maximize yield under a risk limit, compared with a volatility limit, averaged over 18 settings:

| Limit stated in | Realized volatility | Average loss on the worst 1% of days |
|---|---|---|
| `mad` | +4.0% | +3.7% |
| `mad_tail` | +2.0% | +1.7% |
| `lscale` | +2.0% | +1.7% |
| `lscale_tail` | 0.0% | -0.1% |
| `cvar` | -2.7% | -3.0% |

Sharpe ratios do not differ reliably.

## Run it

```
pip install -r requirements.txt
pytest                                   # no data needed
python scripts/download_data.py          # Yahoo Finance prices, written to data/
python scripts/run_backtests.py          # about 3 minutes on two cores
python scripts/compare_measures.py       # about 3 minutes
python scripts/make_paper_outputs.py     # tables and figures, written to paper/
```

The paper uses data through 24 December 2026. A later download adds days and may change adjusted prices slightly, so results will not match to the last digit.

## Design

- **Risk limit** (`limit`): maximize the trailing 12-month distribution yield, with risk no larger than that of AGG, IEI or IEF in the same window.
- **Fixed rate exposure** (`rate`): minimize risk with a given sensitivity to IEF.
- **Settings:** weight caps of 30%, 60% and none; windows of 126 and 252 days. Results are averaged over all settings.
- **No look-ahead:** weights use only data from before the rebalancing date.
- **Schedule:** quarterly, averaged over the three possible starting months, with drifting holdings and costs of 2 basis points.
- **Confidence intervals:** stationary bootstrap with an average block of 21 days. Weights are taken as given.

## Files

```
src/risk_measures.py            measures, exchange rate, and solver
src/theory.py                   exchange rates for Student t and mixture distributions
src/bonds.py                    fund lists, data, and portfolio problems
src/backtest.py                 schedules, costs, and bootstrap
scripts/                        the steps listed above
tests/                          definitions, Proposition 1, solver, and backtest checks
results/differences.csv         differences from the volatility portfolio, with intervals
results/averages.csv            performance and holdings
results/allowed_vs_realized.csv extra volatility in the window and afterward
results/funds.csv               scale and shape of each fund
```

In `differences.csv`, volatility and worst loss are percentages of the volatility portfolio's value, and `sharpe` is a difference.

## Known limits

- 19 of the 104,544 optimizations are not solved to tolerance, all in robustness checks. In 18 of them, on the first date of the wider sample (2 January 2008), too few funds or too little benchmark history is available; all six measures then hold the same position until the next rebalancing. The other one stops within a few parts per million of the solution.
- Prices are used as reported, including departures from net asset value in March 2020.
- IGSB, IGIB, IGLB and USIG changed indices on 1 August 2018.

## License

The code is released under the MIT License. The data are not covered by it.
