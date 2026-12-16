"""
Fetch public context data. No API keys are needed.

* Weekly 30-year fixed mortgage rate (Freddie Mac PMMS), from FRED; if FRED does
  not answer, from Freddie Mac's own PMMS history file.
* By city, annual: median household income (Census SAIPE) and the FHFA
  All-Transactions House Price Index, from FRED.

If a download fails, the existing file is kept, so the weekly job never breaks.
"""
from __future__ import annotations

import io
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

CITIES = {"51710": "Norfolk", "51810": "Virginia Beach", "51550": "Chesapeake", "51800": "Suffolk"}
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={ids}&cosd={start}"
FREDDIE = "https://www.freddiemac.com/pmms/docs/PMMS_history.csv"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/131.0 Safari/537.36",
    "Accept": "text/csv,text/plain,*/*",
}


def get(url: str, tries: int = 3) -> str:
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=45) as r:
                return r.read().decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(5 * (i + 1))
    raise last


def mortgage_rates() -> pd.DataFrame:
    try:
        df = pd.read_csv(io.StringIO(get(FRED.format(ids="MORTGAGE30US", start="2023-01-01"))))
        df.columns = ["week_ending", "rate_30yr"]
        print("mortgage rates from FRED")
    except Exception as e:  # noqa: BLE001
        print("FRED unavailable for mortgage rates:", e, "- trying Freddie Mac")
        raw = pd.read_csv(io.StringIO(get(FREDDIE)))
        date_col = next(c for c in raw.columns if "date" in c.lower())
        rate_col = next(c for c in raw.columns if "30" in c and "p" not in c.lower().replace("pmms", ""))
        df = pd.DataFrame({"week_ending": pd.to_datetime(raw[date_col], errors="coerce"),
                           "rate_30yr": pd.to_numeric(raw[rate_col], errors="coerce")}).dropna()
        df = df[df.week_ending >= "2023-01-01"]
        df["week_ending"] = df.week_ending.dt.strftime("%Y-%m-%d")
        print("mortgage rates from Freddie Mac")
    df["rate_30yr"] = pd.to_numeric(df.rate_30yr, errors="coerce")
    return df.dropna()


def city_stats() -> pd.DataFrame:
    ids = [f"MHIVA{f}A052NCEN" for f in CITIES] + [f"ATNHPIUS{f}A" for f in CITIES]
    w = pd.read_csv(io.StringIO(get(FRED.format(ids=",".join(ids), start="2015-01-01"))))
    rows = []
    for f, city in CITIES.items():
        for _, r in w.iterrows():
            rows.append({"city": city, "year": int(str(r.iloc[0])[:4]),
                         "house_price_index_2000_100": pd.to_numeric(r.get(f"ATNHPIUS{f}A"), errors="coerce"),
                         "median_household_income": pd.to_numeric(r.get(f"MHIVA{f}A052NCEN"), errors="coerce")})
    return pd.DataFrame(rows)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    try:
        m = mortgage_rates()
        if len(m) > 50:
            m.to_csv(out / "public_mortgage_rates.csv", index=False)
            print("mortgage rates:", len(m), "rows, latest", m.iloc[-1].tolist())
    except Exception as e:  # noqa: BLE001
        print("WARN mortgage rates not refreshed; previous file kept:", e)
    try:
        c = city_stats()
        if c.median_household_income.notna().sum() >= 4:
            c.to_csv(out / "public_city_stats.csv", index=False)
            print("city stats:", len(c), "rows")
    except Exception as e:  # noqa: BLE001
        print("WARN city stats not refreshed; previous file kept:", e)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
