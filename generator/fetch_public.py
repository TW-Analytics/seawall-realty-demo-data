"""
Fetch public context data from FRED (Federal Reserve Bank of St. Louis).

No API key is needed: each series is downloaded from FRED's CSV endpoint.
If a download fails, the existing file is kept so the weekly job never breaks.

Series used
-----------
* MORTGAGE30US           Freddie Mac 30-Year Fixed Rate Mortgage Average (weekly)
* MHIVA{fips}A052NCEN    Census SAIPE median household income, by city (annual)
* ATNHPIUS{fips}A        FHFA All-Transactions House Price Index, by city (annual, 2000=100)
"""
from __future__ import annotations

import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

CITIES = {"51710": "Norfolk", "51810": "Virginia Beach", "51550": "Chesapeake", "51800": "Suffolk"}
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}"


def fred(series_id: str, start: str) -> pd.DataFrame:
    req = urllib.request.Request(URL.format(sid=series_id, start=start),
                                 headers={"User-Agent": "tidewater-analytics-demo"})
    with urllib.request.urlopen(req, timeout=60) as r:
        df = pd.read_csv(io.StringIO(r.read().decode()))
    df.columns = ["date", "value"]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna()


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    try:
        m = fred("MORTGAGE30US", "2023-01-01").rename(columns={"date": "week_ending", "value": "rate_30yr"})
        m.to_csv(out / "public_mortgage_rates.csv", index=False)
        print("mortgage rates:", len(m), "rows, latest", m.iloc[-1].tolist())
    except Exception as e:  # keep the previous file
        ok = False
        print("WARN mortgage rates not refreshed:", e)

    rows = []
    try:
        for fips, city in CITIES.items():
            inc = fred(f"MHIVA{fips}A052NCEN", "2015-01-01")
            hpi = fred(f"ATNHPIUS{fips}A", "2015-01-01")
            for df, col in ((inc, "median_household_income"), (hpi, "house_price_index_2000_100")):
                for d, v in zip(df.date, df.value):
                    rows.append({"city": city, "year": int(str(d)[:4]), "measure": col, "value": v})
        pd.DataFrame(rows).pivot_table(index=["city", "year"], columns="measure", values="value") \
            .reset_index().to_csv(out / "public_city_stats.csv", index=False)
        print("city stats:", len(rows), "values")
    except Exception as e:
        ok = False
        print("WARN city stats not refreshed:", e)
    if not ok:
        print("Some public series were not refreshed; previous files kept.")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
