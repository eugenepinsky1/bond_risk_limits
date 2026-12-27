"""LaTeX tables and PDF figures of the paper. Run after compare_measures.py.

python scripts/make_paper_outputs.py   ->  paper/tables/*.tex, paper/figures/*.pdf, results/funds.csv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from run_backtests import ROOT
from bonds import CLASSES, DATA, MAIN, load_panels
from risk_measures import MEASURES, exchange_rate, t_m
from theory import mixture, student_t

OTHERS = MEASURES[1:]
NAME = {"mad": "$H$", "mad_tail": "$H(1+T_M)$", "lscale": r"$\lambda_2$", "lscale_tail": r"$\lambda_2+\theta\lambda_4$", "cvar": "CVaR"}
COLOR = {"mad": "#0072B2", "mad_tail": "#4A9CC9", "lscale": "#D55E00", "lscale_tail": "#C98A00", "cvar": "#6B6B6B"}
MARKER = {"mad": "s", "mad_tail": "D", "lscale": "^", "lscale_tail": "v", "cvar": "o"}
LINE = {"mad": "-", "mad_tail": "--", "lscale": "-", "lscale_tail": "--", "cvar": ":"}
HOLDINGS = {
    "SHV": "Treasury bills", "SHY": "Treasury 1--3 years", "IEI": "Treasury 3--7 years", "IEF": "Treasury 7--10 years",
    "TLH": "Treasury 10--20 years", "TLT": "Treasury 20+ years", "TIP": "TIPS", "MBB": "Agency mortgages", "MUB": "Municipal",
    "IGSB": "Short-term IG corporate", "IGIB": "Medium-term IG corporate", "LQD": "IG corporate",
    "HYG": "High-yield corporate", "EMB": "Emerging-market (USD)", "AGG": "US aggregate (benchmark)"}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "lines.linewidth": 1.3})


def num(x, d=1):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.replace("-", "")
    return s.replace("-", "$-$")


def table(name, rows):
    (ROOT / "paper" / "tables" / f"{name}.tex").write_text("\n".join(" & ".join(r) + r" \\" if isinstance(r, list) else r for r in rows) + "\n")


def funds_table(main):
    price = pd.read_csv(DATA / "adjusted_close.csv", index_col="Date", parse_dates=True)
    paid = pd.read_csv(DATA / "distributions.csv", index_col="Date", parse_dates=True).reindex(price.index).fillna(0)
    close = pd.read_csv(DATA / "close.csv", index_col="Date", parse_dates=True)
    yields = (paid.rolling(252).sum() / close).shift(1)
    first = main.starts[0]
    rows, facts = [], []
    for f in MAIN + ["AGG"]:
        x = price[f].pct_change().reindex(main.dates[first:]).to_numpy()
        fact = {"fund": f, "volatility": x.std(ddof=1) * 252**0.5 * 100, "yield": yields[f].reindex(main.dates[main.starts]).mean() * 100,
                "t_m": t_m(x), "worst_day": x.min() * 100, **{m: exchange_rate(m, x) for m in OTHERS}}
        facts.append(fact)
        if f == "AGG":
            rows.append(r"\midrule")
        rows.append([f, HOLDINGS[f], num(fact["volatility"]), num(fact["yield"]), num(fact["t_m"], 3), num(fact["worst_day"])]
                    + [num(fact[m], 2) for m in OTHERS])
    table("funds", rows)
    facts = pd.DataFrame(facts).set_index("fund")
    facts.to_csv(ROOT / "results" / "funds.csv", float_format="%.10g")
    return facts


def theory_table():
    cases = [(f"Student $t$, {v} degrees of freedom", student_t(v)) for v in (8, 5, 4, 3)]
    cases += [(rf"Mixture, {round(p * 100)}\% stress days, ${r}\times$ volatility", mixture(p, r)) for p, r in ((0.01, 5), (0.05, 3), (0.05, 5), (0.2, 3))]
    table("theory", [[label] + [num(e[m], 2) for m in OTHERS] for label, e in cases])


def main_table(name, design, avg, diff):
    a = avg[avg.design == design].set_index("measure")
    d = diff[diff.variation == f"{design}: all"].set_index("measure")
    line = lambda label, column, digits: [label] + [num(a.loc[m, column], digits) for m in MEASURES]
    label = {"Bills": "Treasury bills", "Treasury": "Other Treasuries", "Mortgage": "Mortgages", "Municipal": "Municipals",
             "IG corporate": "IG corporates", "Emerging": "Emerging markets"}
    table(name, [r"\multicolumn{7}{l}{\emph{Realized performance, averages over settings}}\\",
                 line(r"Volatility (\% per year)", "volatility", 2), line(r"Worst-1\% loss (\% per day)", "worst_loss", 2),
                 line(r"Maximum drawdown (\%)", "drawdown", 1), line(r"Return (\% per year)", "return", 2),
                 line("Sharpe ratio", "sharpe", 2), line("Turnover (per year)", "turnover", 2),
                 r"\midrule", r"\multicolumn{7}{l}{\emph{Average holdings (\%)}}\\"]
          + [line(label.get(c, c), c, 1) for c in CLASSES] + [line(r"Distribution yield (\%)", "yield", 2)])
    rows = []
    for text, s, k in ((r"Volatility (\%)", "volatility", 1), (r"Worst-1\% loss (\%)", "worst_loss", 1), ("Sharpe ratio", "sharpe", 3)):
        rows += [[text, "--"] + [num(d.loc[m, s], k) for m in OTHERS],
                 ["", ""] + [f"[{num(d.loc[m, s + '_low'], k)}, {num(d.loc[m, s + '_high'], k)}]" for m in OTHERS],
                 [rf"\quad settings above zero (of {d.settings.iloc[0]})", ""] + [str(d.loc[m, s + "_positive"]) for m in OTHERS]]
    table(name + "_diff", rows)


def variation_tables(diff):
    d = diff.set_index(["variation", "measure"])

    def cell(v, m, s):
        q = d.loc[(v, m)]
        return num(q[s]) + ("*" if q[s + "_low"] * q[s + "_high"] > 0 else "")

    shared = [("Excluding 20 February to 30 April 2020", "without Feb 20 to Apr 30, 2020"), ("2009--2017", "2009-2017"), ("2018--2026", "2018-2026")]
    limit = [("All 18 settings", "all")] + shared + [None] + [(f"Benchmark: {b}", f"key {b}") for b in ("AGG", "IEI", "IEF")]
    limit += [(r"Cap 30\%", "cap 0.3"), (r"Cap 60\%", "cap 0.6"), ("No cap", "cap 1.0"), ("126-day window", "window 126"), ("252-day window", "window 252"), None,
              ("Monthly rebalancing", "monthly"), ("Semiannual rebalancing", "semiannual"), ("Costs of 10 basis points", "cost10"),
              ("Five-day returns in estimation", "main 5day"), None, ("26 funds, from 2008", "wide"), ("Treasury funds only", "treasury")]
    table("robust", [r"\midrule" if x is None else [x[0]] + [cell(f"limit: {x[1]}", m, "volatility") for m in OTHERS]
                     + [cell(f"limit: {x[1]}", m, "worst_loss") for m in ("mad", "lscale", "cvar")] for x in limit])
    rate = [("All 24 settings", "all")] + shared + [(f"Target sensitivity {t}", f"key {t}") for t in (0.4, 0.6, 0.8, 1.0)]
    rate += [("Sensitivity from absolute-deviation regression", "main lad"), ("Five-day returns in estimation", "main 5day"),
             ("26 funds, from 2008", "wide"), ("Treasury funds only", "treasury")]
    table("durrobust", [[label] + [cell(f"rate: {v}", m, "worst_loss") for m in OTHERS] for label, v in rate])


def quantile_table(q):
    q = q.set_index("range")
    columns = ["iqr", "range90", "range95"]
    line = lambda label, c, k: [label] + [num(q.loc[n, c], k) for n in columns]
    rows = [r"\multicolumn{4}{l}{\emph{Exchange rate $e_\rho$}}\\", line("Student $t$, 4 degrees of freedom", "t4", 2),
            line(r"Mixture, 5\% stress days, $5\times$ volatility", "mixture", 2), line("IEF (Treasury 7--10 years)", "IEF", 2),
            line("HYG (high yield)", "HYG", 2), r"\midrule",
            r"\multicolumn{4}{l}{\emph{Difference from the volatility limit, with 95\% confidence interval}}\\",
            line(r"Volatility allowed in the window (\%)", "allowed", 1)]
    for label, c, k in ((r"Realized volatility (\%)", "volatility", 1), (r"Worst-1\% loss (\%)", "worst_loss", 1), ("Sharpe ratio", "sharpe", 3)):
        rows += [line(label, c, k), [""] + [f"[{num(q.loc[n, c + '_low'], k)}, {num(q.loc[n, c + '_high'], k)}]" for n in columns],
                 [r"\quad settings above zero (of 18)"] + [str(q.loc[n, c + "_positive"]) for n in columns]]
    rows += [r"\midrule", line(r"High-yield and emerging-market funds (\%)", "high_yield_and_emerging", 1), line(r"Distribution yield (\%)", "yield", 2)]
    table("quantile", rows)


def exchange_figure(facts):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    dof = [3, 3.5, 4, 5, 6, 8, 10, 15, 20, 30]
    rates = [student_t(v) for v in dof]
    f = facts.loc[MAIN].sort_values("mad")
    for m in OTHERS:
        a.plot(dof, [e[m] for e in rates], color=COLOR[m], ls=LINE[m], marker=MARKER[m], ms=3.5, label=NAME[m])
        b.plot(f[m], range(len(f)), ls="", marker=MARKER[m], ms=4, color=COLOR[m])
    a.axhline(1, color="#1a1a1a", lw=0.8)
    a.set_xscale("log")
    a.set_xticks([3, 5, 10, 20, 30], ["3", "5", "10", "20", "30"])
    a.minorticks_off()
    a.set(xlabel="Degrees of freedom of the $t$ distribution", ylabel=r"Exchange rate $e_\rho$")
    b.axvline(1, color="#1a1a1a", lw=0.8)
    b.set_yticks(range(len(f)), f.index)
    b.set_xlabel(r"Exchange rate $e_\rho$, 2009–2026")
    b.grid(axis="y", color="#e6e6e6", lw=0.5)
    b.set_axisbelow(True)
    fig.subplots_adjust(bottom=0.27, left=0.08, right=0.99, top=0.93, wspace=0.32)
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", ncols=5)
    for ax, letter in ((a, "a"), (b, "b")):
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.savefig(ROOT / "paper" / "figures" / "exchange.pdf")


def realized_figure(points):
    fig, ax = plt.subplots(figsize=(4.6, 3.5))
    for m in OTHERS:
        q = points[points.measure == m]
        filled, hollow = q[q.funds == "main"], q[q.funds == "treasury"]
        ax.plot(filled.allowed, filled.realized, ls="", marker=MARKER[m], ms=4.5, color=COLOR[m], alpha=0.85, label=NAME[m])
        ax.plot(hollow.allowed, hollow.realized, ls="", marker=MARKER[m], ms=6, mfc="white", mec=COLOR[m], mew=1.2, zorder=5)
    ax.plot([], [], ls="", marker="s", ms=6, mfc="white", mec="#1a1a1a", label="Treasury funds only")
    ax.plot([-9, 13], [-9, 13], color="#9a9a9a", lw=0.8, zorder=0)
    ax.axhline(0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.axvline(0, color="#d0d0d0", lw=0.6, zorder=0)
    ax.set(xlim=(-6, 12.5), ylim=(-7, 9), xlabel="Extra volatility allowed in the estimation window (%)", ylabel="Extra volatility realized (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.subplots_adjust(left=0.13, right=0.7, bottom=0.15, top=0.97)
    fig.savefig(ROOT / "paper" / "figures" / "realized.pdf")


if __name__ == "__main__":
    for d in ("tables", "figures"):
        (ROOT / "paper" / d).mkdir(parents=True, exist_ok=True)
    differences, averages = (pd.read_csv(ROOT / "results" / f"{n}.csv") for n in ("differences", "averages"))
    facts = funds_table(load_panels()["main"])
    theory_table()
    main_table("main", "limit", averages, differences)
    main_table("duration", "rate", averages, differences)
    variation_tables(differences)
    quantile_table(pd.read_csv(ROOT / "results" / "quantile_limits.csv"))
    exchange_figure(facts)
    realized_figure(pd.read_csv(ROOT / "results" / "allowed_vs_realized.csv"))
