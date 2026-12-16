"""
Seawall and Oak Realty - synthetic real estate data generator
=============================================================

Builds the dataset behind the Tidewater Analytics "Real Estate Market and
Team Dashboard" demo. Seawall and Oak Realty is a FICTIONAL 8-agent team
working Norfolk, Virginia Beach, Chesapeake and Suffolk.

Two kinds of data
-----------------
* Synthetic: every listing, sale, agent, lead and commission. Neighborhood
  names are real places, but no listing or price belongs to a real property.
* Public context (see fetch_public.py): the weekly 30-year mortgage rate
  (Freddie Mac PMMS via FRED) drives market speed in the simulation, and city
  income and house price index series are shown alongside.

Planted stories
---------------
1. Military PCS season: listings surge May-July, inventory thins in the fall.
2. When mortgage rates rise, days on market and price cuts rise with them.
3. Flood-zone homes sell slower and for less per square foot.
4. Referrals and past clients convert about 5x better than paid online leads,
   yet most of the marketing budget goes to paid online sources.
5. One agent closes the most deals at the lowest average price.
6. Overpriced listings (5%+ above estimated value) sit far longer and are
   much more likely to take a price cut, which powers the pricing what-if.

History is deterministic: each day draws from its own seed, so re-running
later reproduces the past and extends it.

Usage:  python generator/generate.py --as-of 2026-12-16 --out data
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

START = dt.date(2024, 1, 1)
MASTER_SEED = 2024_0101
COMMISSION_RATE = 0.025
AGENT_SPLIT = 0.70
PRICE_SCALE = 0.80                 # calibrates synthetic prices to the region
LEAD_START = dt.date(2023, 6, 1)   # team pipeline warms up before the reporting window


def seed_for(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16) ^ MASTER_SEED


# --------------------------------------------------------------------------- master data
# id, name, city, price per sqft (Jan 2024), flood share, listing volume weight
NEIGHBORHOODS = [
    ("NOR-GHE", "Ghent", "Norfolk", 285, 0.10, 1.2), ("NOR-LAR", "Larchmont", "Norfolk", 300, 0.35, 0.9),
    ("NOR-COL", "Colonial Place", "Norfolk", 255, 0.30, 0.7), ("NOR-OCV", "Ocean View", "Norfolk", 240, 0.55, 1.3),
    ("NOR-EBE", "East Beach", "Norfolk", 375, 0.70, 0.6), ("NOR-PKP", "Park Place", "Norfolk", 175, 0.05, 0.8),
    ("NOR-WRD", "Wards Corner", "Norfolk", 205, 0.05, 0.9), ("NOR-EDG", "Edgewater", "Norfolk", 265, 0.65, 0.5),
    ("NOR-FMP", "Fairmount Park", "Norfolk", 180, 0.05, 0.7),
    ("VB-NEND", "North End", "Virginia Beach", 510, 0.30, 0.6), ("VB-GRN", "Great Neck", "Virginia Beach", 325, 0.15, 1.0),
    ("VB-HIL", "Hilltop", "Virginia Beach", 280, 0.05, 1.1), ("VB-KEM", "Kempsville", "Virginia Beach", 230, 0.03, 1.4),
    ("VB-RMF", "Red Mill", "Virginia Beach", 245, 0.03, 1.1), ("VB-SAN", "Sandbridge", "Virginia Beach", 440, 0.80, 0.5),
    ("VB-BAY", "Bayside", "Virginia Beach", 240, 0.20, 1.0), ("VB-SAL", "Salem", "Virginia Beach", 225, 0.03, 1.2),
    ("VB-LYN", "Lynnhaven", "Virginia Beach", 270, 0.25, 1.0),
    ("CHE-GBR", "Great Bridge", "Chesapeake", 245, 0.05, 1.3), ("CHE-GRE", "Greenbrier", "Chesapeake", 230, 0.03, 1.2),
    ("CHE-HIC", "Hickory", "Chesapeake", 250, 0.05, 0.9), ("CHE-WBR", "Western Branch", "Chesapeake", 235, 0.10, 1.1),
    ("CHE-DCR", "Deep Creek", "Chesapeake", 210, 0.10, 0.9), ("CHE-SNO", "South Norfolk", "Chesapeake", 190, 0.20, 0.7),
    ("CHE-GRA", "Grassfield", "Chesapeake", 240, 0.03, 0.9),
    ("SUF-HBV", "Harbour View", "Suffolk", 245, 0.15, 0.9), ("SUF-NSU", "North Suffolk", "Suffolk", 235, 0.05, 1.0),
    ("SUF-DTN", "Downtown Suffolk", "Suffolk", 175, 0.05, 0.6), ("SUF-HOL", "Holland", "Suffolk", 190, 0.03, 0.4),
    ("SUF-KFK", "Kings Fork", "Suffolk", 215, 0.03, 0.7),
]
NB = pd.DataFrame(NEIGHBORHOODS, columns=["neighborhood_id", "neighborhood", "city", "base_ppsf",
                                          "flood_share", "volume_weight"])

AGENTS = pd.DataFrame([
    # id, name, role, start, conversion skill, typical price multiplier, home city
    ("AG01", "Avery Collins", "Team Lead", "2016-03-01", 1.15, 1.20, "Virginia Beach"),
    ("AG02", "Marcus Bell", "Senior Agent", "2018-06-01", 1.05, 1.10, "Norfolk"),
    ("AG03", "Priya Natarajan", "Senior Agent", "2019-02-01", 1.10, 1.15, "Chesapeake"),
    ("AG04", "Diego Ramirez", "Agent", "2020-09-01", 0.95, 1.00, "Virginia Beach"),
    ("AG05", "Hannah Whitfield", "Agent", "2021-04-01", 1.00, 1.05, "Suffolk"),
    ("AG06", "Jordan Pierce", "Agent", "2021-08-01", 1.25, 0.68, "Norfolk"),
    ("AG07", "Lauren Fitch", "Agent", "2022-05-01", 0.90, 1.00, "Chesapeake"),
    ("AG08", "Sam Okafor", "Buyer Specialist", "2023-03-01", 0.95, 0.95, "Virginia Beach"),
], columns=["agent_id", "agent_name", "role", "start_date", "skill", "price_mult", "home_city"])
AGENT_WEIGHTS = np.array([0.13, 0.14, 0.13, 0.12, 0.11, 0.17, 0.10, 0.10])

# source, leads/day, cost per lead, lead->appt, appt->signed, signed->closed, buyer share, channel
SOURCES = pd.DataFrame([
    ("Zillow", 2.2, 62.0, 0.11, 0.34, 0.68, 0.75, "Paid online"),
    ("Realtor.com", 0.8, 55.0, 0.10, 0.33, 0.66, 0.75, "Paid online"),
    ("Social Ads", 2.4, 19.0, 0.06, 0.30, 0.64, 0.65, "Paid online"),
    ("Website", 1.0, 9.0, 0.15, 0.40, 0.70, 0.60, "Owned"),
    ("Open House", 0.6, 22.0, 0.22, 0.42, 0.72, 0.70, "Events"),
    ("Military Relocation", 0.45, 35.0, 0.36, 0.60, 0.82, 0.70, "Referral network"),
    ("Past Client", 0.30, 25.0, 0.58, 0.74, 0.90, 0.45, "Referral network"),
    ("Sphere of Influence", 0.32, 12.0, 0.52, 0.68, 0.86, 0.50, "Referral network"),
], columns=["lead_source", "per_day", "cost_per_lead", "p_appt", "p_signed", "p_closed",
            "buyer_share", "channel"])
SUBSCRIPTIONS = {"Zillow": 1500.0, "Realtor.com": 600.0, "Website": 250.0}   # monthly fixed fees


def pcs_season(d: dt.date) -> float:
    """Listing volume index: military PCS moves peak May-July."""
    doy = d.timetuple().tm_yday
    return 0.75 + 0.55 * math.exp(-0.5 * ((doy - 172) / 38) ** 2) + 0.15 * math.exp(-0.5 * ((doy - 100) / 30) ** 2)


def dom_season(d: dt.date) -> float:
    m = d.month
    return {12: 1.35, 1: 1.4, 2: 1.2, 3: 0.95, 4: 0.85, 5: 0.8, 6: 0.85, 7: 0.9, 8: 1.0, 9: 1.05,
            10: 1.1, 11: 1.25}[m]


def load_rates(path: Path) -> pd.Series:
    r = pd.read_csv(path, parse_dates=["week_ending"]).set_index("week_ending")["rate_30yr"]
    days = pd.date_range("2023-01-01", "2030-12-31", freq="D")
    return r.reindex(days.union(r.index)).sort_index().ffill().bfill().reindex(days)


def appreciation(d: dt.date) -> float:
    """Price level relative to Jan 2024: about 4.5% a year, slower in 2026."""
    years = (d - START).days / 365.25
    return (1.045 ** min(years, 2.0)) * (1.025 ** max(0.0, years - 2.0))


def logistic(x):
    return 1 / (1 + np.exp(-x))


def simulate_listings(as_of: dt.date, rates: pd.Series):
    rows = []
    n_days = (as_of - START).days
    weights = NB.volume_weight.to_numpy()
    for i in range(n_days):
        d = START + dt.timedelta(days=i)
        rng = np.random.default_rng(seed_for("listings", d.isoformat()))
        rate = float(rates.loc[pd.Timestamp(d)])
        wk = 0.35 if d.weekday() >= 5 else 1.15            # fewer new listings on weekends
        lam = 0.205 * weights * pcs_season(d) * wk * math.exp(-0.10 * (rate - 6.5))
        counts = rng.poisson(lam)
        u = rng.random((len(NB), 6, 12))                   # fixed-shape draws keep history stable
        z = rng.standard_normal((len(NB), 6, 8))
        for j in np.flatnonzero(counts):
            nb = NB.iloc[j]
            for k in range(min(counts[j], 6)):
                uu, zz = u[j, k], z[j, k]
                ptype = "Single Family" if uu[0] < 0.70 else ("Townhouse" if uu[0] < 0.88 else "Condo")
                base_sqft = {"Single Family": 2050, "Townhouse": 1600, "Condo": 1150}[ptype]
                sqft = int(round(base_sqft * math.exp(0.25 * zz[0]) / 10) * 10)
                beds = int(np.clip(round(sqft / 620 + 0.4 * zz[1]), 1, 6))
                baths = float(np.clip(round((beds * 0.7 + 0.3 * zz[2]) * 2) / 2, 1, 5))
                year_built = int(np.clip(1985 + 25 * zz[3], 1905, 2025))
                flood = bool(uu[1] < nb.flood_share)
                type_mult = {"Single Family": 1.0, "Townhouse": 0.92, "Condo": 0.88}[ptype]
                value = sqft * nb.base_ppsf * PRICE_SCALE * type_mult * appreciation(d) * math.exp(0.08 * zz[4]) \
                    * (0.87 if flood else 1.0)
                est_value = value * (1 + 0.025 * zz[5])     # what an AVM would say at listing time
                premium = 0.012 + 0.045 * zz[6]            # how far above true value the seller lists
                list_price = round(value * (1 + premium) / 1000) * 1000
                # market speed
                heat = math.exp(0.65 * (rate - 6.5)) * dom_season(d) * (1.4 if flood else 1.0)
                dom_mean = 21 * heat * math.exp(7.0 * max(premium, -0.02))
                dom = int(max(1, round(-dom_mean * math.log(max(1e-6, uu[2] * uu[3])) / 2)))
                p_cut = float(logistic(-2.1 + 22 * premium + 0.55 * (rate - 6.5) + 0.5 * flood))
                cut = uu[4] < p_cut
                cut_pct = 0.025 + 0.035 * uu[5] if cut else 0.0
                p_expire = float(logistic(-3.4 + 18 * premium + 0.4 * (rate - 6.5)))
                expired = uu[6] < p_expire
                cur_price = round(list_price * (1 - cut_pct) / 1000) * 1000
                if premium < 0:
                    sale = value * (1 - 0.55 * premium + 0.012 * zz[7])
                else:
                    sale = min(cur_price, value * (1 - 0.004 + 0.018 * zz[7]))
                sale = round(sale / 500) * 500
                contract = d + dt.timedelta(days=dom)
                close = contract + dt.timedelta(days=int(28 + 14 * uu[7]))
                off_market = d + dt.timedelta(days=int(90 + 60 * uu[8])) if expired else None
                # team share of the market: listing side
                team_listing = uu[9] < 0.045
                rows.append({
                    "listing_id": f"L{d:%y%m%d}{j:02d}{k}", "neighborhood_id": nb.neighborhood_id,
                    "property_type": ptype, "beds": beds, "baths": baths, "sqft": sqft,
                    "year_built": year_built, "flood_zone": "Flood zone" if flood else "Not in flood zone",
                    "list_date": d, "original_list_price": list_price, "estimated_value": round(est_value, -3),
                    "price_cut": cut, "current_list_price": cur_price,
                    "contract_date": None if expired else contract,
                    "close_date": None if expired else close, "sale_price": None if expired else sale,
                    "off_market_date": off_market, "days_on_market": dom,
                    "team_listing": team_listing, "mortgage_rate_at_list": round(rate, 2),
                    "_cut_day": int(dom * (0.4 + 0.3 * uu[10])),
                })
    df = pd.DataFrame(rows)
    # status as of the as-of date
    asof = pd.Timestamp(as_of)
    for c in ("list_date", "contract_date", "close_date", "off_market_date"):
        df[c] = pd.to_datetime(df[c])
    status = np.where(df.off_market_date.notna() & (df.off_market_date <= asof), "Expired",
             np.where(df.close_date.notna() & (df.close_date <= asof), "Sold",
             np.where(df.contract_date.notna() & (df.contract_date <= asof), "Pending", "Active")))
    df["status"] = status
    live_days = (asof - df.list_date).dt.days
    df["days_on_market"] = np.where(df.status.isin(["Active", "Expired"]),
                                    np.minimum(live_days, (df.off_market_date.fillna(asof) - df.list_date).dt.days),
                                    df.days_on_market)
    # a cut only counts once it has happened
    cut_happened = df.price_cut & (df._cut_day <= live_days)
    df["price_cut"] = cut_happened
    df["current_list_price"] = np.where(cut_happened, df.current_list_price, df.original_list_price)
    for c in ("contract_date", "close_date"):
        df.loc[df[c] > asof, c] = pd.NaT
    df.loc[df.status != "Sold", "sale_price"] = np.nan
    df.loc[df.status == "Active", "off_market_date"] = pd.NaT
    df["list_premium_pct"] = ((df.original_list_price / df.estimated_value - 1) * 100).round(1)
    df["sale_to_list"] = (df.sale_price / df.original_list_price).round(4)
    df["price_per_sqft"] = (df.sale_price / df.sqft).round(2)
    df = df.drop(columns=["_cut_day"])
    return df


def market_monthly(listings: pd.DataFrame, as_of: dt.date) -> pd.DataFrame:
    months = pd.date_range(START, as_of, freq="MS")
    out = []
    for m in months:
        eom = min(m + pd.offsets.MonthEnd(0), pd.Timestamp(as_of))
        l = listings
        active = (l.list_date <= eom) & ~(l.contract_date <= eom) & ~(l.off_market_date <= eom)
        pending = (l.contract_date <= eom) & ~(l.close_date <= eom)
        new = (l.list_date >= m) & (l.list_date <= eom)
        closed = (l.close_date >= m) & (l.close_date <= eom)
        g = pd.DataFrame({"neighborhood_id": l.neighborhood_id, "a": active, "p": pending, "n": new, "c": closed}) \
            .groupby("neighborhood_id").sum().reset_index()
        g["month_start"] = m.date()
        out.append(g)
    mm = pd.concat(out).rename(columns={"a": "active_listings_eom", "p": "pending_eom",
                                        "n": "new_listings", "c": "closed_sales"})
    return mm[["month_start", "neighborhood_id", "new_listings", "closed_sales", "active_listings_eom", "pending_eom"]]


# --------------------------------------------------------------------------- team
def simulate_team(as_of: dt.date, rates: pd.Series):
    leads, n_days = [], (as_of - LEAD_START).days
    nb_by_city = {c: NB[NB.city == c].reset_index(drop=True) for c in NB.city.unique()}
    for i in range(n_days):
        d = LEAD_START + dt.timedelta(days=i)
        rng = np.random.default_rng(seed_for("leads", d.isoformat()))
        counts = rng.poisson(SOURCES.per_day.to_numpy() *
                             np.where(SOURCES.lead_source == "Military Relocation", pcs_season(d) ** 1.5, 1.0) *
                             (0.6 if d.weekday() == 6 else 1.0))
        u = rng.random((len(SOURCES), 8, 14))
        z = rng.standard_normal((len(SOURCES), 8, 3))
        for s in np.flatnonzero(counts):
            src = SOURCES.iloc[s]
            for k in range(min(counts[s], 8)):
                uu, zz = u[s, k], z[s, k]
                a = int(np.searchsorted(np.cumsum(AGENT_WEIGHTS), uu[0] * AGENT_WEIGHTS.sum()))
                ag = AGENTS.iloc[a]
                if pd.Timestamp(ag.start_date) > pd.Timestamp(d):
                    a, ag = 0, AGENTS.iloc[0]
                skill = ag.skill
                buyer = uu[1] < src.buyer_share
                appt = uu[2] < min(0.95, src.p_appt * skill)
                signed = appt and uu[3] < min(0.95, src.p_signed * skill)
                closed = signed and uu[4] < min(0.97, src.p_closed * (0.95 + 0.1 * skill))
                appt_d = d + dt.timedelta(days=int(2 + 12 * uu[5])) if appt else None
                sign_d = appt_d + dt.timedelta(days=int(2 + 18 * uu[6])) if signed else None
                contract_d = sign_d + dt.timedelta(days=int((25 + 50 * uu[7]) if buyer else (12 + 45 * uu[7]))) \
                    if signed else None
                close_d = contract_d + dt.timedelta(days=int(28 + 14 * uu[8])) if signed else None
                # where and how much
                cities = list(nb_by_city)
                city = ag.home_city if uu[9] < 0.65 else cities[int(uu[10] * len(cities)) % len(cities)]
                nbs = nb_by_city[city]
                nb = nbs.iloc[int(uu[11] * len(nbs)) % len(nbs)]
                sqft = 1900 * math.exp(0.22 * zz[0])
                price = sqft * nb.base_ppsf * PRICE_SCALE * appreciation(max(d, START)) * ag.price_mult * math.exp(0.10 * zz[1])
                price = round(price / 1000) * 1000
                lost_d = None
                if not closed:
                    last = sign_d or appt_d or d
                    lost_d = last + dt.timedelta(days=int(10 + 40 * uu[12]))
                leads.append({
                    "lead_id": f"LD{d:%y%m%d}{s}{k}", "created_date": d, "lead_source": src.lead_source,
                    "agent_id": ag.agent_id, "client_type": "Buyer" if buyer else "Seller",
                    "neighborhood_id": nb.neighborhood_id, "appointment_date": appt_d, "signed_date": sign_d,
                    "contract_date": contract_d if closed else None, "close_date": close_d if closed else None,
                    "expected_price": price, "_lost": lost_d,
                })
    df = pd.DataFrame(leads)
    asof = pd.Timestamp(as_of)
    for c in ("created_date", "appointment_date", "signed_date", "contract_date", "close_date", "_lost"):
        df[c] = pd.to_datetime(df[c])
        if c != "created_date":
            df.loc[df[c] > asof, c] = pd.NaT
    df["stage"] = np.select(
        [df.close_date.notna(), df.contract_date.notna(), df._lost.notna(), df.signed_date.notna(),
         df.appointment_date.notna()],
        ["Closed", "Under Contract", "Lost", "Active Client", "Appointment Set"], "New Lead")
    df["lost_date"] = df._lost
    df = df.drop(columns=["_lost"])
    df["has_appointment"] = df.appointment_date.notna().astype(int)
    df["has_signed"] = df.signed_date.notna().astype(int)
    df["has_closed"] = df.close_date.notna().astype(int)
    # cohort used for goal-planner conversion rates: leads old enough to have played out
    df["mature_cohort"] = ((df.created_date <= asof - pd.Timedelta(days=150)) &
                           (df.created_date > asof - pd.Timedelta(days=515))).astype(int)

    tx = df[(df.stage == "Closed") & (df.close_date >= pd.Timestamp(START))].copy()
    tx["transaction_id"] = tx.lead_id.str.replace("LD", "TX", regex=False)
    tx["side"] = np.where(tx.client_type == "Buyer", "Buyer side", "Listing side")
    tx["sale_price"] = tx.expected_price
    tx["commission_rate"] = COMMISSION_RATE
    tx["gci"] = (tx.sale_price * COMMISSION_RATE).round(2)
    tx["agent_income"] = (tx.gci * AGENT_SPLIT).round(2)
    tx["team_income"] = (tx.gci - tx.agent_income).round(2)
    tx["days_lead_to_close"] = (tx.close_date - tx.created_date).dt.days
    transactions = tx[["transaction_id", "lead_id", "agent_id", "lead_source", "side", "neighborhood_id",
                       "contract_date", "close_date", "sale_price", "commission_rate", "gci",
                       "agent_income", "team_income", "days_lead_to_close"]]

    # open pipeline -> expected closings over the next 13 weeks
    fc = []
    for r in df[df.stage.isin(["Under Contract", "Active Client"])].itertuples():
        rng = np.random.default_rng(seed_for("fc", r.lead_id))
        if r.stage == "Under Contract":
            exp_close = r.contract_date + pd.Timedelta(days=35)
            if exp_close <= asof:
                exp_close = asof + pd.Timedelta(days=int(3 + 10 * rng.random()))
            prob = 0.92
        else:
            exp_close = max(asof, r.signed_date) + pd.Timedelta(days=int(45 + 45 * rng.random()))
            prob = 0.48
        if exp_close > asof + pd.Timedelta(days=91):
            continue
        gci = r.expected_price * COMMISSION_RATE
        fc.append({"lead_id": r.lead_id, "agent_id": r.agent_id, "lead_source": r.lead_source,
                   "stage": r.stage, "expected_close_date": exp_close.date(), "probability": prob,
                   "expected_price": r.expected_price, "gci_if_closed": round(gci, 2),
                   "weighted_gci": round(gci * prob, 2)})
    forecast = pd.DataFrame(fc)
    df = df[df.created_date >= pd.Timestamp(START)].copy()

    # marketing spend by month and source
    df["month_start"] = df.created_date.dt.to_period("M").dt.to_timestamp()
    spend = df.groupby(["month_start", "lead_source"]).size().rename("leads").reset_index()
    spend = spend.merge(SOURCES[["lead_source", "cost_per_lead"]], on="lead_source")
    spend["spend"] = (spend.leads * spend.cost_per_lead +
                      spend.lead_source.map(SUBSCRIPTIONS).fillna(0)).round(2)
    spend = spend[["month_start", "lead_source", "leads", "spend"]]
    df = df.drop(columns=["month_start", "expected_price"])
    return df, transactions, forecast, spend


def build_dates(as_of: dt.date) -> pd.DataFrame:
    days = pd.date_range(START, as_of + dt.timedelta(days=120), freq="D")
    d = pd.DataFrame({"date": days.date})
    t = pd.to_datetime(d.date)
    d["year"] = t.dt.year
    d["quarter"] = "Q" + t.dt.quarter.astype(str)
    d["month"] = t.dt.strftime("%Y-%m")
    d["month_name"] = t.dt.strftime("%b %Y")
    d["month_start"] = t.dt.to_period("M").dt.to_timestamp().dt.date
    d["week_start"] = (t - pd.to_timedelta(t.dt.weekday, unit="D")).dt.date
    d["is_future"] = (t > pd.Timestamp(as_of)).astype(int)
    d["days_from_today"] = (t - pd.Timestamp(as_of)).dt.days
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=dt.date.today().isoformat())
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    as_of = dt.date.fromisoformat(a.as_of)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rates = load_rates(out / "public_mortgage_rates.csv")
    if not (out / "public_city_stats.csv").exists():
        pd.DataFrame(columns=["city", "year", "house_price_index_2000_100", "median_household_income"]) \
            .to_csv(out / "public_city_stats.csv", index=False)

    listings = simulate_listings(as_of, rates)
    monthly = market_monthly(listings, as_of)
    leads, tx, forecast, spend = simulate_team(as_of, rates)
    agents = AGENTS[["agent_id", "agent_name", "role", "start_date", "home_city"]]
    sources = SOURCES[["lead_source", "channel", "cost_per_lead"]]
    nb = NB[["neighborhood_id", "neighborhood", "city", "flood_share"]].copy()
    nb["flood_share"] = nb.flood_share.round(2)

    tables = {"dim_neighborhood": nb, "dim_agent": agents, "dim_lead_source": sources,
              "dim_date": build_dates(as_of), "fact_listings": listings, "fact_market_monthly": monthly,
              "fact_leads": leads, "fact_transactions": tx, "fact_pipeline_forecast": forecast,
              "fact_marketing_spend": spend}
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False, date_format="%Y-%m-%d")
    (out / "_as_of.txt").write_text(as_of.isoformat() + "\n")
    print(f"as of {as_of}: " + ", ".join(f"{k}={len(v):,}" for k, v in tables.items()))


if __name__ == "__main__":
    main()
