"""Download daily prices of iShares (BlackRock) bond ETFs from Yahoo Finance.

Install once:   pip install --upgrade yfinance pandas
Run:            python scripts/download_data.py

Writes to data/:
  adjusted_close.csv   one column per fund, adjusted for distributions (use this for returns)
  close.csv            unadjusted closing prices
  volume.csv           shares traded
  distributions.csv    cash distributions per share
  treasury_bill.csv    13-week Treasury bill rate in percent (^IRX)
  summary.csv          first and last date, missing days, and unusual moves for each fund
"""
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

START = "2002-07-01"  # before the first iShares bond funds began trading
END = "2027-01-01"    # Yahoo leaves out the end date, so this includes 31 December 2026
OUT = Path(__file__).resolve().parent.parent / "data"

FUNDS = {
    # US Treasuries, short to long
    "SHV": "Treasury, up to 1 year",
    "SHY": "Treasury, 1-3 years",
    "IEI": "Treasury, 3-7 years",
    "IEF": "Treasury, 7-10 years",
    "TLH": "Treasury, 10-20 years",
    "TLT": "Treasury, 20+ years",
    "GOVT": "Treasury, all maturities",
    # inflation-linked
    "STIP": "TIPS, 0-5 years",
    "TIP": "TIPS, all maturities",
    # agency and mortgage
    "AGZ": "Agency bonds",
    "MBB": "Mortgage-backed securities",
    # investment-grade corporate
    "FLOT": "Floating-rate, investment grade",
    "SLQD": "Corporate, 0-5 years",
    "IGSB": "Corporate, 1-5 years",
    "IGIB": "Corporate, 5-10 years",
    "IGLB": "Corporate, 10+ years",
    "LQD": "Corporate, liquid investment grade",
    "USIG": "Corporate, broad investment grade",
    # high yield
    "SHYG": "High yield, 0-5 years",
    "HYG": "High yield, liquid",
    "USHY": "High yield, broad",
    "FALN": "Fallen angels",
    # emerging markets
    "EMB": "Emerging markets, US dollar",
    "LEMB": "Emerging markets, local currency",
    # municipal
    "SUB": "Municipal, short-term",
    "MUB": "Municipal, all maturities",
    # broad market
    "AGG": "US aggregate bond market",
    "IUSB": "US total bond market",
}


def download(ticker, tries=4):
    """Daily history of one ticker. Tries again if Yahoo returns nothing."""
    problem = "no data returned"
    for attempt in range(tries):
        try:
            h = yf.Ticker(ticker).history(start=START, end=END, auto_adjust=False, actions=True)
            if not h.empty:
                h.index = pd.to_datetime(h.index.strftime("%Y-%m-%d"))
                h.index.name = "Date"
                return h[~h.index.duplicated(keep="last")]
        except Exception as e:
            problem = e
        time.sleep(5 * (attempt + 1))
    print(f"  {ticker}: FAILED ({problem})")
    return None


def main():
    OUT.mkdir(exist_ok=True)
    data = {}
    for t in list(FUNDS) + ["^IRX"]:
        h = download(t)
        if h is not None:
            data[t] = h
            print(f"  {t}: {h.index[0].date()} to {h.index[-1].date()}, {len(h)} days")
        time.sleep(1)  # be polite to Yahoo

    funds = [t for t in FUNDS if t in data]
    if not funds:
        raise SystemExit("Nothing was downloaded. Check the connection, or update yfinance and try again.")

    def table(column):
        return pd.DataFrame({t: data[t][column] for t in funds}).sort_index()

    adjusted = table("Adj Close")
    adjusted.to_csv(OUT / "adjusted_close.csv")
    table("Close").to_csv(OUT / "close.csv")
    table("Volume").to_csv(OUT / "volume.csv")
    distributions = table("Dividends").fillna(0)
    distributions[(distributions != 0).any(axis=1)].to_csv(OUT / "distributions.csv")
    if "^IRX" in data:
        data["^IRX"]["Close"].rename("rate_percent").to_csv(OUT / "treasury_bill.csv")

    last_day = adjusted.index[-1]
    rows = []
    for t in funds:
        p = adjusted[t].loc[adjusted[t].first_valid_index():]
        r = p.dropna().pct_change().dropna()
        # a jump of more than 3% that mostly reverses the next day often means a wrong price
        next_day = r.shift(-1)
        reversal = (r.abs() > 0.03) & (r * next_day < 0) & (next_day.abs() > 0.7 * r.abs())
        rows.append({
            "ticker": t, "fund": FUNDS[t],
            "first": p.index[0].date(), "last": p.last_valid_index().date(), "days": int(p.notna().sum()),
            "missing_days": int(p.isna().sum()),
            "unchanged_days_pct": round((r == 0).mean() * 100, 1),
            "worst_day_pct": round(r.min() * 100, 2), "worst_day": r.idxmin().date(),
            "best_day_pct": round(r.max() * 100, 2), "best_day": r.idxmax().date(),
            "days_to_check": " ".join(str(d.date()) for d in r.index[reversal]),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    print("\n" + summary.drop(columns=["fund", "days_to_check"]).to_string(index=False))
    print(f"\nSaved {len(funds)} of {len(FUNDS)} funds to {OUT.resolve()}")
    missing = [t for t in FUNDS if t not in data]
    if missing:
        print("Not downloaded:", ", ".join(missing), "- run the script again later.")
    early = summary.loc[pd.to_datetime(summary["last"]) < last_day, "ticker"].tolist()
    if early:
        print("These funds end before the others:", ", ".join(early))
    if last_day < pd.Timestamp("2026-12-31"):
        print(f"The data end on {last_day.date()}. For all of December 2026, run this again "
              "after the market closes on 31 December.")


if __name__ == "__main__":
    main()
