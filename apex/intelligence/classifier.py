"""Deterministic news classifier — the cheap first pass.

Runs on EVERY article before any LLM is involved (spec: cheap deterministic
filtering first, AI only for relevant/triggered records). Keyword/rule based;
returns a ``NewsClassification``-shaped dict. The Ollama worker may refine it,
but this alone keeps the pipeline useful with zero GPU.
"""

from __future__ import annotations

import re
from typing import Any

# Event-type keyword rules: (event_type, [keywords]). First match wins;
# ordered roughly by specificity.
_RULES: list[tuple[str, list[str]]] = [
    ("earnings_surprise", ["eps beats", "eps miss", "profit beats", "profit misses",
                           "net profit rises", "net profit falls", "revenue beats",
                           "quarterly results", "q1 results", "q2 results",
                           "q3 results", "q4 results", "pat rises", "pat falls"]),
    ("order_win", ["wins order", "order win", "bags order", "bagged order",
                   "secures order", "order worth", "contract worth", "crore order",
                   "mn order", "awarding of order", "award of order",
                   "receipt of order", "order(s)/contract(s)", "new order"]),
    ("contract_award", ["contract award", "contract received", "contract secured",
                        "contract wins", "awarded contract", "award of contract",
                        "awarding of contract", "letter of award", "loa received"]),
    ("government_tender", ["tender", "government contract", " PSU ", "psu order",
                           "defence order", "defense order", "railway order"]),
    ("ma_activity", ["acquisition", "acquires", "merger", "takeover", "buyout",
                     "stake acquisition", "to acquire", "demerger"]),
    ("fundraising", ["fundraise", "fund raising", "qip", "fpo", "follow-on",
                     "preferential issue", "raises ₹", "raises rs", "bond issue",
                     "narrows", "warrant"])
    ,
    ("debt_reduction", ["debt free", "reduces debt", "debt repayment", "repays debt",
                        "prepayment", "deleverag"]),
    ("promoter_buy", ["promoter buying", "promoter acquires", "promoter stake buy",
                      "bulk deal", "block deal"]),
    ("promoter_sell", ["promoter selling", "promoter stake sell", "promoter exits",
                       "offloading stake"]),
    ("insider_buy", ["insider buying", "director buying", "ceo buys", "cfo buys"]),
    ("insider_sell", ["insider selling", "director selling", "ceo sells"]),
    ("share_pledge", ["pledges", "pledged stake", "pledged shares", "shares pledged", "pledge"]),
    ("pledge_reduction", ["pledge reduction", "unpledged", "releases pledge"]),
    ("mgmt_change", ["ceo resigns", "cfo resigns", "md resigns", "director resigns",
                     "management change", "appoints ceo", "new ceo", "cfo named"]),
    ("auditor_resignation", ["auditor resigns", "auditor resignation", "statutory auditor"]),
    ("litigation", ["litigation", "sues", "sued by", "court case", "sebi order",
                    "penalty", "fine of", "fraud", "scam"]),
    ("regulatory_action", ["sebi order", "sebi penalty", "rbi action", "regulatory action",
                           "show cause", "cease and desist"]),
    ("capacity_expansion", ["capacity expansion", "new plant", "new factory",
                            "capex", "expansion plan", "new facility", "greenfield"]),
    ("product_launch", ["launches", "unveils", "new product", "product launch"]),
    ("regulatory_approval", ["approval received", "drug approval", "licence granted",
                             "license granted", "npa", "usfda approval", "fda approval"]),
    ("policy_change", ["policy", "budget", "government announces", "rbi policy",
                       "repo rate", "rate cut", "rate hike"]),
    ("commodity_move", ["crude oil", "oil prices", "gold prices", "steel prices",
                        "metal prices", "commodity prices"]),
    ("supply_chain", ["supply chain", "chip shortage", "semiconductor shortage",
                      "export ban", "sanctions"]),
    ("geopolitical", ["war", "conflict", "sanctions", "tariff", "trade war",
                      "geopolitical"]),
    ("sector_development", ["sector", "industry", "market rally", "market crash",
                            "sensex", "nifty", "s&p 500", "nasdaq", "dow jones"]),
]

_FINANCE_TICKERS = re.compile(r"\b[A-Z][A-Z&\-]{1,15}\b")
_STOP_ACRONYMS = {
    "RBI", "SEBI", "NSE", "BSE", "NSDL", "CDSL", "MPC", "FPI", "FII", "DII",
    "PSU", "IPO", "FPO", "QIP", "OFS", "GDP", "CPI", "WPI", "PMI", "IIP",
    "GST", "TDS", "PAN", "KYC", "EMI", "NPA", "CAR", "ROE", "ROA", "ROCE",
    "EBITDA", "PAT", "EPS", "PE", "PB", "PS", "EV", "FY", "Q1", "Q2", "Q3",
    "Q4", "YOY", "QOQ", "MOM", "USD", "INR", "EUR", "GBP", "JPY", "US", "UK",
    "EU", "UAE", "IMF", "ECB", "FED", "SEC", "FDA", "USFDA", "DOJ", "FTC",
    "NYSE", "NASDAQ", "MCX", "NCDEX", "AI", "IT", "SUV", "ETF", "REIT",
    "INVIT", "NFO", "SIP", "AUM", "NAV", "AMC", "RTA", "AGM", "EGM", "BOD",
    "CEO", "CFO", "COO", "CTO", "MD", "ED", "ID", "XBRL", "PDF", "URL",
    "API", "BPS", "CR", "MN", "BN", "THE", "AND", "FOR", "WITH", "FROM",
    "LTD", "LIMITED", "INC", "CORP", "PLC", "LLC", "PVT", "WARN", "WAR",
}
_RULE_REGEXES: list[tuple[str, list[re.Pattern[str]]]] = [
    (
        et,
        [
            re.compile(r"\b" + re.escape(kw.strip()) + r"\b", re.IGNORECASE)
            if kw.strip().replace(" ", "").isalnum()
            else re.compile(re.escape(kw.strip()), re.IGNORECASE)
            for kw in kws
        ],
    )
    for et, kws in _RULES
]
_MARKET_WORDS = re.compile(
    r"\b(stock|share|shares|nifty|sensex|bse|nse|nasdaq|nyse|s&p|dow|ipo|etf|"
    r"market cap|dividend|bonus|split|quarterly|fy\d{2,4}|crore|lakh|million|"
    r"billion|usd|inr|rupee|dollar)\b",
    re.IGNORECASE,
)

_SECTOR_WORDS = {
    "it": "IT", "software": "IT", "bank": "Banking", "banking": "Banking",
    "pharma": "Pharma", "pharmaceutical": "Pharma", "healthcare": "Healthcare",
    "auto": "Auto", "automobile": "Auto", "oil": "Oil & Gas", "gas": "Oil & Gas",
    "energy": "Energy", "power": "Power", "steel": "Metals", "metal": "Metals",
    "cement": "Cement", "fmcg": "FMCG", "retail": "Retail", "realty": "Realty",
    "telecom": "Telecom", "media": "Media", "defence": "Defence",
    "defense": "Defence", "chemical": "Chemicals", "agro": "Agro",
    "finance": "NBFC", "nbfc": "NBFC", "insurance": "Insurance",
}

_POSITIVE = re.compile(
    r"\b(beats?|surges?|soars?|jumps?|rallies|wins?|growth|profit|expands?|"
    r"approval|record|high|upgrade|buy)\b", re.IGNORECASE)
_NEGATIVE = re.compile(
    r"\b(misses?|falls?|drops?|plunges?|crashes?|loss|fraud|penalty|resigns?|"
    r"downgrade|sell|concern|risk|cut|layoff|default)\b", re.IGNORECASE)


def classify(title: str, content: str = "") -> dict[str, Any]:
    """Return a NewsClassification-shaped dict. Cheap and deterministic."""
    text = f"{title}\n{content[:4000]}".lower()
    full = f"{title}\n{content[:4000]}"

    is_financial = bool(_MARKET_WORDS.search(text)) or any(
        rx.search(text) for _, rxs in _RULE_REGEXES for rx in rxs
    )

    event_type = "other"
    for et, rxs in _RULE_REGEXES:
        if any(rx.search(text) for rx in rxs):
            event_type = et
            break

    # Companies: capitalised tokens excluding common regulatory/macro acronyms.
    companies = sorted(
        t for t in set(_FINANCE_TICKERS.findall(full))
        if t not in _STOP_ACRONYMS
    )[:10]

    sector = None
    for word, sec in _SECTOR_WORDS.items():
        if word in text:
            sector = sec
            break

    pos = len(_POSITIVE.findall(full))
    neg = len(_NEGATIVE.findall(full))
    sentiment = max(-1.0, min(1.0, (pos - neg) / max(pos + neg, 1)))

    # Materiality heuristic: official-sounding + big numbers + event type.
    materiality = 0.15
    if event_type not in {"other", "sector_development"}:
        materiality += 0.25
    if re.search(r"\d+\s*(crore|lakh|million|billion|mn|bn|%)", text):
        materiality += 0.2
    if any(w in text for w in ("sebi", "rbi", "usfda", "fda", "supreme court")):
        materiality += 0.15
    materiality = round(min(1.0, materiality), 3)

    country = "OTHER"
    if re.search(r"\b(nse|bse|nifty|sensex|sebi|rbi|india|indian)\b", text):
        country = "IN"
    elif re.search(
        r"\b(nasdaq|nyse|s&p|dow|sec |us |u\.s\.|fed |fda|wall street)\b", text
    ):
        country = "US"

    summary = title.strip()[:200]
    return {
        "is_financial_news": is_financial,
        "event_type": event_type if is_financial else "not_financial",
        "companies_mentioned": companies,
        "sector": sector,
        "country": country,
        "materiality": materiality,
        "sentiment": round(sentiment, 3),
        "summary": summary,
        "key_facts": [],
        "classifier": "deterministic_v1",
    }
