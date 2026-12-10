"""Deterministic SYNTHETIC sample data. Every company, person and number here is fictional.

The generator deliberately injects realistic defects so the quality layer has work to do:
messy headers, inconsistent identifiers, duplicates, nulls, out-of-range values, unknown
tickers, an invalid LEI, an empty filing, a duplicated filing and HTML/boilerplate noise.
"""

from __future__ import annotations

import string
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Company:
    company_id: str
    ticker: str
    name: str
    sector: str
    country: str
    ceo: str
    cfo: str
    base_revenue: float  # USD m per quarter
    margin: float
    highlight: str  # distinctive fact for the earnings call
    guidance: str
    risk: str
    strategy: str  # distinctive fact for the annual report


COMPANIES: list[Company] = [
    Company(
        "CMP001",
        "NWCH",
        "Northwind Capital Holdings",
        "Financials",
        "US",
        "Dana Whitfield",
        "Marcus Lee",
        1850,
        0.24,
        "Net interest margin expanded to 3.4% as deposit costs stabilised, and the bank "
        "launched a tokenised money-market fund for institutional clients.",
        "Management expects mid-single-digit loan growth and stable credit costs next year.",
        "A sharp fall in policy rates would compress net interest income.",
        "The group is consolidating three regional banking charters into one to cut "
        "compliance overhead.",
    ),
    Company(
        "CMP002",
        "BPEN",
        "Bluepeak Energy Corp",
        "Energy",
        "US",
        "Rafael Ortega",
        "Ingrid Moss",
        2600,
        0.11,
        "Bluepeak commissioned the 1.2 GW Seabright offshore wind farm ahead of schedule, "
        "its largest renewable asset to date.",
        "Capital expenditure guidance was raised to USD 3.1 billion, weighted to renewables.",
        "Volatile natural gas prices and turbine supply-chain delays remain key risks.",
        "Bluepeak plans to derive 40% of operating income from low-carbon assets by 2030.",
    ),
    Company(
        "CMP003",
        "HLXB",
        "Helix Biotherapeutics Inc.",
        "Health Care",
        "US",
        "Priya Raman",
        "Tom Becker",
        640,
        0.18,
        "The Phase III trial of HLX-204 in moderate-to-severe psoriasis met its primary "
        "endpoint, with 71% of patients achieving clear skin at week 16.",
        "Helix intends to file for regulatory approval of HLX-204 in the first half of next year.",
        "Pricing pressure from drug-reimbursement reform could limit uptake of new therapies.",
        "Research spending is concentrated on immunology, which represents 70% of the pipeline.",
    ),
    Company(
        "CMP004",
        "GRRI",
        "Granite Ridge Industrials plc",
        "Industrials",
        "GB",
        "Oliver Grant",
        "Sasha Novak",
        1220,
        0.09,
        "The order backlog reached a record USD 4.8 billion, driven by rail signalling "
        "contracts in Northern Europe.",
        "Organic revenue growth of 6% to 8% is expected for the coming fiscal year.",
        "Steel price inflation and skilled-labour shortages could squeeze project margins.",
        "Granite Ridge is divesting its legacy pump business to focus on rail and automation.",
    ),
    Company(
        "CMP005",
        "LARC",
        "Lumen Arc Semiconductors",
        "Information Technology",
        "US",
        "Kenji Watanabe",
        "Elena Petrova",
        2100,
        0.27,
        "Lumen Arc began volume shipments of Halo, its 3-nanometre AI accelerator chip, to "
        "two hyperscale data-centre customers.",
        "Gross margin is guided to 58% to 60% as Halo production ramps.",
        "Export controls on advanced chips could restrict sales to some regions.",
        "The company is co-investing in an advanced packaging facility in Arizona.",
    ),
    Company(
        "CMP006",
        "SAFC",
        "Saffron Consumer Brands Ltd",
        "Consumer Staples",
        "GB",
        "Amara Okafor",
        "James Hollis",
        1480,
        0.12,
        "Cocoa input costs rose 38% year over year, partly offset by price increases across "
        "the confectionery portfolio.",
        "Saffron expects volumes to recover in the second half as price elasticity eases.",
        "Further commodity inflation, especially cocoa and sugar, is the main margin risk.",
        "Saffron is shifting marketing spend toward its premium tea and snacks brands.",
    ),
    Company(
        "CMP007",
        "CRVD",
        "Corvid Logistics Inc.",
        "Industrials",
        "US",
        "Hannah Brooks",
        "Victor Alvarez",
        980,
        0.07,
        "Corvid opened an automated cross-dock hub in Rotterdam that cut parcel handling "
        "time by 30%.",
        "Freight volumes are expected to grow low single digits with pricing broadly flat.",
        "A slowdown in cross-border e-commerce would reduce parcel volumes.",
        "Corvid is electrifying 25% of its urban delivery fleet over the next three years.",
    ),
    Company(
        "CMP008",
        "AURC",
        "Aurora Cloud Systems Inc.",
        "Information Technology",
        "US",
        "Liam O'Connell",
        "Fatima Zahra",
        760,
        0.21,
        "Annual recurring revenue passed USD 2 billion and Aurora opened a sovereign cloud "
        "region in Frankfurt for regulated customers.",
        "Aurora guides to 22% subscription revenue growth and improving free-cash-flow margin.",
        "Hyperscaler price competition could slow new customer acquisition.",
        "Aurora is embedding data-residency controls in every product tier.",
    ),
    Company(
        "CMP009",
        "TDWU",
        "Tidewater Utilities Co.",
        "Utilities",
        "US",
        "George Patel",
        "Rachel Kim",
        890,
        0.15,
        "The state commission approved Tidewater's rate case, allowing a 9.8% return on "
        "equity on the regulated water network.",
        "Rate-base growth of 7% per year is expected through the planning period.",
        "Drought conditions and storm-related outages could raise operating costs.",
        "Tidewater is replacing 400 miles of lead service lines under a federal programme.",
    ),
    Company(
        "CMP010",
        "MRDG",
        "Meridian Retail Group",
        "Consumer Discretionary",
        "US",
        "Chloe Martin",
        "Daniel Price",
        3100,
        0.05,
        "Same-store sales grew 4.1%, and Meridian announced it is closing 35 underperforming "
        "stores.",
        "Meridian expects flat to slightly positive comparable sales for the holiday season.",
        "Weaker discretionary spending by lower-income households is the key demand risk.",
        "Meridian is expanding its private-label apparel range to lift gross margin.",
    ),
    Company(
        "CMP011",
        "QLMT",
        "Quarry Lane Materials",
        "Materials",
        "AU",
        "Isabel Ferreira",
        "Noah Fischer",
        720,
        0.19,
        "Quarry Lane produced its first battery-grade lithium carbonate from the Atacama brine "
        "project.",
        "Lithium output is guided to 18,000 tonnes next year as the brine project ramps.",
        "Lithium price volatility could delay the second phase of the Atacama expansion.",
        "Quarry Lane signed an offtake agreement with a European battery maker.",
    ),
    Company(
        "CMP012",
        "OSTI",
        "Ostrander Insurance Group",
        "Financials",
        "US",
        "William Hart",
        "Mei Chen",
        1350,
        0.10,
        "The combined ratio improved to 92.5% despite hurricane catastrophe losses of "
        "USD 310 million.",
        "Ostrander expects mid-teens growth in specialty lines premiums.",
        "Climate-driven catastrophe losses and reinsurance costs remain elevated.",
        "Ostrander is exiting personal auto insurance in two coastal states.",
    ),
]

# A company that should be quarantined (invalid LEI) - documents about it must not be indexed.
JUNK = Company(
    "CMP013",
    "VXLY",
    "Vexley Holdings",
    "Financials",
    "US",
    "Pat Doe",
    "Sam Roe",
    100,
    0.1,
    "",
    "",
    "",
    "",
)

NBSP, LDQUO, RDQUO = chr(0xA0), chr(0x201C), chr(0x201D)  # typographic noise

NAME_VARIANTS = {  # how other systems spell the company (exercises entity resolution)
    "CMP001": "NORTHWIND CAPITAL HOLDINGS, INC.",
    "CMP002": "Bluepeak Enrgy Corporation",  # typo -> fuzzy match
    "CMP003": "Helix Biotherapeutics",
    "CMP004": "Granite Ridge Industrials PLC",
    "CMP005": "Lumen Arc Semiconductors Corp",
    "CMP006": "Saffron Consumer Brands Limited",
    "CMP007": "Corvid Logistics",
    "CMP008": "The Aurora Cloud Systems Inc",
    "CMP009": "Tidewater Utilities Company",
    "CMP010": "Meridian Retail Group Inc",
    "CMP011": "Quarry Lane Materials Ltd",
    "CMP012": "Ostrander Insurance Group, Inc.",
}


def _code(rng: np.random.Generator, n: int, alphabet: str) -> str:
    return "".join(rng.choice(list(alphabet), size=n))


def _identifiers(rng: np.random.Generator, country: str) -> tuple[str, str]:
    lei = _code(rng, 18, string.ascii_uppercase + string.digits) + _code(rng, 2, string.digits)
    isin = (
        country
        + _code(rng, 9, string.ascii_uppercase + string.digits)
        + _code(rng, 1, string.digits)
    )
    return lei, isin


def _quarters(end: date, n: int = 8) -> list[tuple[int, int, date]]:
    """Last ``n`` calendar quarters that closed at least 30 days before ``end``."""
    cutoff = end - timedelta(days=30)
    year, q = cutoff.year, (cutoff.month - 1) // 3  # previous complete quarter
    if q == 0:
        year, q = year - 1, 4
    out = []
    for _ in range(n):
        q_end = (pd.Timestamp(year=year, month=q * 3, day=1) + pd.offsets.MonthEnd(0)).date()
        out.append((year, q, q_end))
        year, q = (year - 1, 4) if q == 1 else (year, q - 1)
    return list(reversed(out))


def make_companies(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for c in COMPANIES:
        lei, isin = _identifiers(rng, c.country)
        rows.append(
            {
                "Company ID": c.company_id,
                "Symbol": c.ticker,
                "Legal Name": c.name,
                "Sector": c.sector,
                "Country": c.country,
                "LEI": lei,
                "ISIN": isin,
            }
        )
    rows[7]["Symbol"] = " aurc "  # whitespace / case noise
    rows.append(
        {
            "Company ID": JUNK.company_id,
            "Symbol": JUNK.ticker,
            "Legal Name": JUNK.name,
            "Sector": JUNK.sector,
            "Country": "US",
            "LEI": "BADLEI123",
            "ISIN": "US0000000000",
        }
    )
    rows.append(dict(rows[2]))  # exact duplicate row
    return pd.DataFrame(rows)


def make_prices(rng: np.random.Generator, end: date) -> pd.DataFrame:
    days = pd.bdate_range(end=pd.Timestamp(end), periods=252)
    frames = []
    for c in COMPANIES:
        start = rng.uniform(20, 300)
        vol = rng.uniform(0.01, 0.03)
        close = start * np.exp(np.cumsum(rng.normal(0.0003, vol, len(days))))
        open_ = np.r_[start, close[:-1]] * (1 + rng.normal(0, vol / 3, len(days)))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, len(days))))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, len(days))))
        frames.append(
            pd.DataFrame(
                {
                    "Trade Date": days,
                    "Symbol": c.ticker,
                    "Open": open_.round(2),
                    "High": high.round(2),
                    "Low": low.round(2),
                    "Close Price": close.round(2),
                    "Volume": rng.integers(200_000, 5_000_000, len(days)),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    df["Close Price"] = df["Close Price"].astype("float64")

    idx = rng.choice(len(df), size=20, replace=False)
    df.loc[idx[:6], "Close Price"] = np.nan  # nulls
    df.loc[idx[6:9], "Close Price"] = -df.loc[idx[6:9], "Close Price"].abs()  # negative prices
    df.loc[idx[9:13], "Symbol"] = df.loc[idx[9:13], "Symbol"].str.lower() + " "  # resolvable noise
    unknown = df.iloc[idx[13:18]].copy()
    unknown["Symbol"] = "ZZZZ"  # ticker missing from the master
    conflict = df.iloc[[idx[18]]].copy()
    conflict["Close Price"] = conflict["Close Price"] * 1.05  # same key, different value
    dupes = df.iloc[rng.choice(len(df), size=12, replace=False)]  # exact duplicates
    return pd.concat([df, unknown, conflict, dupes], ignore_index=True)


def make_fundamentals(
    rng: np.random.Generator, end: date, isins: dict[str, str]
) -> tuple[pd.DataFrame, dict[str, list[dict[str, float]]]]:
    """Return the messy spreadsheet plus the clean series (used to keep documents consistent)."""
    rows = []
    truth: dict[str, list[dict[str, float]]] = {}
    for c in COMPANIES:
        revenue = c.base_revenue
        for i, (year, q, _) in enumerate(_quarters(end)):
            revenue *= 1 + rng.normal(0.015, 0.03)
            net_income = revenue * (c.margin + rng.normal(0, 0.015))
            shares = c.base_revenue / 9
            use_isin = i % 2 == 0
            truth.setdefault(c.company_id, []).append(
                {"year": year, "quarter": q, "revenue": revenue, "net_income": net_income}
            )
            rows.append(
                {
                    "Company": "" if use_isin else NAME_VARIANTS[c.company_id],
                    "ISIN": isins[c.company_id] if use_isin else "",
                    "FY": year,
                    "Quarter": q,
                    "Revenue (USD m)": round(revenue, 1),
                    "Net Income (USD m)": round(net_income, 1),
                    "Diluted EPS": round(net_income / shares, 2),
                    "Currency": "usd" if i == 3 else "USD",
                }
            )
    df = pd.DataFrame(rows).astype({"Diluted EPS": object})
    df.loc[5, "Diluted EPS"] = "n/a"  # explicit null marker -> null -> warning
    df.loc[41, "Diluted EPS"] = "TBC"  # unparseable -> coercion failure -> null -> warning
    df.loc[17, "Revenue (USD m)"] = -abs(df.loc[17, "Revenue (USD m)"])  # out of range
    extra = df.iloc[[0]].copy()
    extra[["Company", "ISIN"]] = ["Unknown Widgets LLC", ""]  # unresolvable entity
    messy = pd.concat([df, extra, df.iloc[[10]]], ignore_index=True)  # + one exact duplicate
    return messy, truth


def _front_matter(c: Company, doc_type: str, day: date, title: str) -> str:
    return (
        f"---\nticker: {c.ticker}\ncompany: {c.name}\ndoc_type: {doc_type}\n"
        f"date: {day.isoformat()}\ntitle: {title}\n---\n"
    )


def earnings_call(c: Company, fundamentals: pd.DataFrame, call_date: date) -> str:
    latest = fundamentals.iloc[-1]
    prior = fundamentals.iloc[-5] if len(fundamentals) >= 5 else fundamentals.iloc[0]
    growth = (latest["revenue"] / prior["revenue"] - 1) * 100
    q, fy = int(latest["quarter"]), int(latest["year"])
    return (
        _front_matter(c, "earnings_call", call_date, f"Q{q} FY{fy} earnings call notes")
        + f"""
# {c.name} - Q{q} FY{fy} Earnings Call

Page 1 of 2

<p>Chief Executive Officer {c.ceo} opened the call by thanking employees and noting that the
quarter was &ldquo;in line with our plan&rdquo;.</p>

Revenue for Q{q} FY{fy} was USD {latest["revenue"]:,.1f} million, a change of {growth:+.1f}% year
over year, and net income was USD {latest["net_income"]:,.1f} million.

{c.highlight}

Chief Financial Officer {c.cfo} discussed the outlook. {c.guidance}

Page 2 of 2

During the question-and-answer session, analysts asked about risks. Management said:
{LDQUO}{c.risk}{RDQUO}

Confidential - for internal use only
This document contains forward-looking statements that involve risks and uncertainties.
"""
    )


def annual_report(c: Company, year: int, report_date: date) -> str:
    return (
        _front_matter(c, "annual_report", report_date, f"FY{year} annual report excerpt")
        + f"""
{c.name.upper()} - ANNUAL REPORT {year} (EXCERPT)

Business overview. {c.name} operates in the {c.sector.lower()} sector and is headquartered in
{ {"US": "the United States", "GB": "the United Kingdom", "AU": "Australia"}[c.country] }.
The company is led by Chief Executive Officer (CEO) {c.ceo}.

Strategy.{NBSP}{c.strategy}

Risk factors. {c.risk} In addition, changes in interest rates, foreign exchange movements and
cyber-security incidents could adversely affect results of operations.

Governance. The board met eleven times during the year. The audit committee oversees financial
reporting, internal controls and the external auditor.

Page 7 of 120
"""
    )


def generate(out_dir: Path, end: date | None = None, seed: int = 42) -> dict[str, int]:
    """Write companies.csv, prices.parquet, fundamentals.xlsx and documents/ under ``out_dir``."""
    end = end or date.today()
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    docs_dir = out_dir / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    for old in docs_dir.glob("*"):
        old.unlink()

    companies = make_companies(rng)
    companies.to_csv(out_dir / "companies.csv", index=False)
    isins = dict(zip(companies["Company ID"], companies["ISIN"], strict=False))

    prices = make_prices(rng, end)
    prices.to_parquet(out_dir / "prices.parquet", index=False)

    fundamentals, truth = make_fundamentals(rng, end, isins)
    with pd.ExcelWriter(out_dir / "fundamentals.xlsx") as writer:
        fundamentals.to_excel(writer, sheet_name="fundamentals", index=False)

    quarters = _quarters(end)
    last_year, _, last_q_end = quarters[-1]
    n_docs = 0
    for c in COMPANIES:
        f = pd.DataFrame(truth[c.company_id])
        call_date = last_q_end + timedelta(days=int(rng.integers(20, 35)))
        (docs_dir / f"{c.ticker}_earnings_call_{call_date}.md").write_text(
            earnings_call(c, f, call_date), encoding="utf-8"
        )
        report_year = last_year - 1
        report_date = date(last_year, 3, 1) + timedelta(days=int(rng.integers(0, 25)))
        (docs_dir / f"{c.ticker}_annual_report_{report_date}.txt").write_text(
            annual_report(c, report_year, report_date), encoding="utf-8"
        )
        n_docs += 2

    # Defective documents
    (docs_dir / f"VXLY_press_release_{last_q_end}.md").write_text(
        _front_matter(JUNK, "press_release", last_q_end, "Vexley announces strategic review")
        + "Vexley Holdings today announced a strategic review of its options including a sale of "
        "the company. The board has appointed advisers and expects to conclude the review soon.\n",
        encoding="utf-8",
    )
    (docs_dir / f"LARC_press_release_{last_q_end}.md").write_text(
        _front_matter(COMPANIES[4], "press_release", last_q_end, "Placeholder") + "TBD.\n",
        encoding="utf-8",
    )  # empty stub -> has_content fails
    first = sorted(docs_dir.glob("HLXB_earnings_call_*.md"))[0]
    (docs_dir / "HLXB_earnings_call_copy.md").write_text(
        first.read_text(encoding="utf-8"), encoding="utf-8"
    )  # duplicate content
    n_docs += 3

    return {
        "companies": len(companies),
        "prices": len(prices),
        "fundamentals": len(fundamentals),
        "documents": n_docs,
    }
