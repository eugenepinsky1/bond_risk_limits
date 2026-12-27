# Data

Nothing in this folder is tracked by Git except this file. The prices come from Yahoo Finance and may not be redistributed, so please do not commit them. `python scripts/download_data.py` creates:

| File | Contents |
|---|---|
| `adjusted_close.csv` | Closing prices of 28 iShares bond ETFs, adjusted for distributions |
| `close.csv` | Unadjusted closing prices |
| `distributions.csv` | Cash distributions per share, on the dates when any fund paid |
| `treasury_bill.csv` | 13-week Treasury bill rate in percent (`^IRX`) |
| `volume.csv`, `summary.csv` | Volume and data checks, not used by the other scripts |

The tests need no data.
