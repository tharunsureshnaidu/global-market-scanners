"""Collective investment verdict engine — spec Phase 6/7/11.

One central assessment per security that reasons over ALL independent
evidence families and returns a research classification:

    STRONG_BUY_CANDIDATE | BUY_CANDIDATE | HOLD_WATCH | AVOID |
    HIGH_RISK | INSUFFICIENT_EVIDENCE | NO_RECOMMENDATION

Design rules (non-negotiable):

- **Domains are the independence unit.** All ML members collapse into
  one ``quantitative`` domain — ten correlated models cannot outvote
  one fundamental finding. News flows through classified ``Event``s,
  so events+catalysts is one domain, not two.
- **No arbitrary weights.** Each domain contributes a direction vote
  (-1/0/+1) scaled by its own confidence; the verdict thresholds are
  documented constants, not fitted parameters.
- **Vetoes before consensus.** Financial distress, extreme promoter
  pledging and severe governance flags can force HIGH_RISK/AVOID
  regardless of how bullish the price action looks.
- **Conflicts are surfaced, not averaged away.** Bullish quant +
  deteriorating fundamentals is recorded as a conflict and caps the
  verdict at HOLD_WATCH.
- **Abstention is a first-class output.** Missing domains reduce
  confidence; too little evidence yields INSUFFICIENT_EVIDENCE, never
  a forced call.
- Verdicts are horizon-labelled (``swing``/``medium``/``long`` map to
  decision horizons 20d/60d/126d) — a great business and a great
  trade are different questions.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import desc, select

from apex.db import SessionLocal, init_db
from apex.logging import get_logger
from apex.models import (
    DirectionPrediction,
    Event,
    EventSecurity,
    EventTypeStats,
    InvestmentVerdict,
    OwnershipSnapshot,
    PledgeSnapshot,
    Security,
)

log = get_logger("apex.research.verdict")

VERDICTS = (
    "STRONG_BUY_CANDIDATE", "BUY_CANDIDATE", "HOLD_WATCH", "AVOID",
    "HIGH_RISK", "INSUFFICIENT_EVIDENCE", "NO_RECOMMENDATION",
)
HORIZON_MAP = {"swing": "20d", "medium": "60d", "long": "126d"}
MODEL_VERSION = "verdict_v1"

_MIN_KNOWN_DOMAINS = 2          # below -> INSUFFICIENT_EVIDENCE
_STRONG_MIN_POSITIVE = 4        # domains agreeing bullish
_STRONG_MIN_SCORE = 0.45        # weighted direction in [-1, 1]
_BUY_MIN_POSITIVE = 3
_BUY_MIN_SCORE = 0.25
_AVOID_MIN_NEGATIVE = 3
_AVOID_SCORE = -0.40
_PLEDGE_DANGER_PCT = 50.0       # % of promoter holding pledged
_EVENT_LOOKBACK_DAYS = 30
_OWNERSHIP_LOOKBACK_QUARTERS = 4


def _domain(name: str, direction: str, confidence: float,
            score: float | None = None, data: dict | None = None,
            evidence: list | None = None,
            limitations: list | None = None) -> dict[str, Any]:
    return {"domain": name, "direction": direction,
            "confidence": round(float(confidence), 3),
            "score": score, "data": data or {},
            "evidence": evidence or [],
            "limitations": limitations or []}


def _unknown(name: str, reason: str) -> dict[str, Any]:
    return _domain(name, "unknown", 0.0, limitations=[reason])


# ---------------------------------------------------------- collectors

def _find_security(symbol: str, market: str) -> Security | None:
    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    base = sym.split(".")[0]  # RELIANCE.NS -> RELIANCE
    with SessionLocal() as s:
        for cand in dict.fromkeys((sym, base)):
            sec = s.execute(
                select(Security).where(
                    Security.country == country,
                    Security.symbol == cand)
                .limit(1)).scalar_one_or_none()
            if sec is not None:
                return sec
        # last resort: provider_refs yfinance symbol match
        try:
            suffix = ".NS" if country == "IN" else ""
            for cand in dict.fromkeys((sym, base, f"{base}{suffix}")):
                sec = s.execute(
                    select(Security).where(
                        Security.country == country,
                        Security.provider_refs["yfinance"].as_string()
                        == cand)
                    .limit(1)).scalar_one_or_none()
                if sec is not None:
                    return sec
        except Exception:  # noqa: BLE001 - JSON path is best-effort
            pass
    return None


def _price_frame(country: str, sec: Security | None,
                 symbol: str) -> pd.DataFrame:
    import os
    from apex.analysis import prices as price_store
    suffix = ".NS" if country == "IN" else ""
    cands = ([sec.yf_symbol, sec.symbol, symbol, f"{symbol}{suffix}"]
             if sec is not None else
             [symbol, f"{symbol}{suffix}"])
    for cand in cands:
        if not cand:
            continue
        df = price_store.load(country, cand)
        if not df.empty:
            return df
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        primary = (sec.yf_symbol if sec is not None else f"{symbol}{suffix}")
        if primary:
            df = price_store.ensure_fresh(country, primary, min_bars=250, max_stale_days=1)
            if not df.empty:
                return df
    return pd.DataFrame()


def _d_fundamental(sec: Security | None) -> tuple[dict, dict | None]:
    """Business quality + profitability + governance from filings."""
    if sec is None:
        return _unknown("fundamental", "security not found"), None
    from apex.analysis import fundamentals as fund_mod
    from apex.analysis import scoring as scoring_mod

    import os
    fund = fund_mod.latest_snapshot(sec.security_id)
    if not fund and not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            fund_mod.snapshot_security(sec)
            fund = fund_mod.latest_snapshot(sec.security_id)
        except Exception:  # noqa: BLE001
            pass
    if not fund:
        return _unknown("fundamental", "no fundamental snapshot"), None
    q, mq = scoring_mod.score_quality(fund)
    g, mg = scoring_mod.score_growth(fund)
    gv, _ = scoring_mod.score_governance(fund)
    comp = float(np.mean([q, g, gv]))
    direction = ("positive" if comp >= 60 else
                 "negative" if comp <= 40 else "neutral")
    flags = (fund.get("flags") or {})
    reds = flags.get("red_flags", []) if isinstance(flags, dict) else []
    conf = max(0.2, min(0.9, 0.9 - 0.1 * len(set(mq + mg))))
    d = _domain(
        "fundamental", direction, conf, score=round(comp, 1),
        data={"quality": round(q, 1), "growth": round(g, 1),
              "governance": round(gv, 1),
              "period_end": str(fund.get("period_end", "")),
              "pe_ratio": fund.get("pe_ratio"),
              "debt_equity": fund.get("debt_equity"),
              "roe": fund.get("roe"),
              "fcf": fund.get("fcf"),
              "red_flags": reds[:10]},
        evidence=[f"quality={q:.0f} growth={g:.0f} governance={gv:.0f}"]
        + [f"red_flag:{r}" for r in reds[:5]],
        limitations=[f"missing:{m}" for m in sorted(set(mq + mg))][:8])
    return d, fund


def _d_valuation(fund: dict | None) -> dict:
    if not fund:
        return _unknown("valuation", "no fundamentals for valuation")
    from apex.analysis import scoring as scoring_mod
    v, miss = scoring_mod.score_valuation(fund)
    direction = ("positive" if v >= 60 else
                 "negative" if v <= 35 else "neutral")
    return _domain(
        "valuation", direction, 0.6 if not miss else 0.35,
        score=round(v, 1),
        data={"pe_ratio": fund.get("pe_ratio"),
              "pb_ratio": fund.get("pb_ratio"),
              "score": round(v, 1)},
        evidence=[f"valuation pillar {v:.0f}/100"],
        limitations=[f"missing:{m}" for m in miss])


def _d_technical(df: pd.DataFrame) -> tuple[dict, dict | None]:
    """Trend/momentum/volatility from price action only."""
    if df is None or df.empty or len(df) < 60:
        return _unknown("technical", "insufficient price history"), None
    from apex.analysis import technical as tech
    from apex.analysis import scoring as scoring_mod

    d = df.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None)
    d = d.sort_values("date").reset_index(drop=True)
    sig = tech.latest_signal(d)
    if not sig:
        return _unknown("technical", "no signal computable"), None
    t, mt = scoring_mod.score_technical(sig)
    m, _ = scoring_mod.score_momentum(sig)
    comp = float(np.mean([t, m]))
    direction = ("positive" if comp >= 60 else
                 "negative" if comp <= 40 else "neutral")
    out = _domain(
        "technical", direction, 0.7, score=round(comp, 1),
        data={"close": sig.get("close"), "as_of": sig.get("date"),
              "above_sma200": sig.get("above_sma200"),
              "ret_63d": sig.get("ret_63d"),
              "dist_52w_high": sig.get("dist_52w_high"),
              "rsi14": sig.get("rsi14"),
              "atr_pct": sig.get("atr_pct")},
        evidence=[f"trend={t:.0f} momentum={m:.0f}"],
        limitations=[f"missing:{x}" for x in mt][:5])
    return out, sig


def _d_quantitative(symbol: str, country: str,
                    decision_horizon: str) -> dict:
    """Latest persisted direction prediction + its honesty gates."""
    with SessionLocal() as s:
        row = s.execute(
            select(DirectionPrediction).where(
                DirectionPrediction.market == country,
                DirectionPrediction.symbol == symbol,
                DirectionPrediction.horizon == decision_horizon)
            .order_by(desc(DirectionPrediction.as_of_date))
            .limit(1)).scalar_one_or_none()
        if row is None:
            # try store-key symbol variants (IN prices are keyed .NS)
            alts = [symbol]
            if country == "IN":
                alts.append(f"{symbol}.NS")
            for alt in alts:
                row = s.execute(
                    select(DirectionPrediction).where(
                        DirectionPrediction.market == country,
                        DirectionPrediction.symbol == alt,
                        DirectionPrediction.horizon == decision_horizon)
                    .order_by(desc(DirectionPrediction.as_of_date))
                    .limit(1)).scalar_one_or_none()
                if row is not None:
                    break
    if row is None:
        return _unknown("quantitative",
                        f"no {decision_horizon} direction prediction")
    abstains = row.abstain_reasons or []
    if row.direction == "ABSTAIN":
        return _domain("quantitative", "neutral", 0.3,
                       data={"direction": "ABSTAIN",
                             "as_of": str(row.as_of_date),
                             "abstain_reasons": abstains[:5]},
                       evidence=["model abstained"],
                       limitations=["abstained:" + ";".join(abstains[:3])])
    direction = ("positive" if row.direction == "UP" else
                 "negative" if row.direction == "DOWN" else "neutral")
    conf = 0.75 if not abstains else 0.45
    if (row.member_spread or 0) > 0.3:
        conf *= 0.7
    p_outperform = row.p_outperform if row.p_outperform is not None else row.p_up
    return _domain(
        "quantitative", direction, conf,
        data={"direction": row.direction, "p_outperform": p_outperform,
              "expected_return": row.expected_return,
              "as_of": str(row.as_of_date),
              "regime": row.regime,
              "member_spread": row.member_spread,
              "n_members": row.n_members},
        evidence=[f"ensemble {row.direction} "
                  f"P(outperform)={p_outperform} over {decision_horizon}"],
        limitations=[f"abstain_note:{a}" for a in abstains[:3]])


def _d_events(sec: Security | None, symbol: str,
              country: str) -> dict:
    """Recent classified events/catalysts + measured type effects."""
    if sec is None:
        return _unknown("events", "security not found")
    since = datetime.now(timezone.utc).replace(tzinfo=None) \
        - timedelta(days=_EVENT_LOOKBACK_DAYS)
    with SessionLocal() as s:
        evs = s.execute(
            select(Event).join(EventSecurity,
                               EventSecurity.event_id == Event.event_id)
            .where(EventSecurity.security_id == sec.security_id,
                   Event.published_at >= since)
            .order_by(desc(Event.published_at)).limit(50)).scalars().all()
        types = {str(getattr(e.event_type, "value", e.event_type))
                 for e in evs}
        stats = {}
        if types:
            for st in s.execute(select(EventTypeStats).where(
                    EventTypeStats.market == country,
                    EventTypeStats.usable.is_(True))).scalars().all():
                et = str(getattr(st.event_type, "value",
                                 st.event_type))
                if et in types:
                    stats[et] = {"mean_car_post": st.mean_car_post,
                                 "n_evaluated": st.n_evaluated}
    if not evs:
        return _unknown("events", "no events in lookback window")
    pos = sum(1 for e in evs if e.direction == "positive")
    neg = sum(1 for e in evs if e.direction == "negative")
    mat = float(np.mean([e.materiality or 0 for e in evs]))
    net = (pos - neg) / max(1, len(evs))
    measured_pos = sum(1 for v in stats.values()
                       if (v["mean_car_post"] or 0) > 0)
    measured_neg = sum(1 for v in stats.values()
                       if (v["mean_car_post"] or 0) < 0)
    if net > 0.15 or measured_pos > measured_neg:
        direction = "positive"
    elif net < -0.15 or measured_neg > measured_pos:
        direction = "negative"
    else:
        direction = "neutral"
    conf = min(0.8, 0.3 + 0.1 * len(evs))
    return _domain(
        "events", direction, conf,
        data={"n_events": len(evs), "positive": pos, "negative": neg,
              "mean_materiality": round(mat, 3),
              "measured_types": stats,
              "lookback_days": _EVENT_LOOKBACK_DAYS},
        evidence=[f"{len(evs)} events ({pos}+/{neg}-) "
                  f"30d, mean_mat={mat:.2f}"]
        + [f"measured:{k} CAR={v['mean_car_post']:+.3f}"
           for k, v in list(stats.items())[:5]],
        limitations=["event direction is classification, not outcome"])


def _d_ownership(symbol: str, country: str,
                 sec: Security | None) -> dict:
    """Promoter/institutional positioning + pledge risk."""
    cands = {symbol}
    if sec is not None:
        cands.update({sec.symbol, sec.yf_symbol})
    if country == "IN":
        cands.add(f"{symbol}.NS")
    cands.discard(None)
    with SessionLocal() as s:
        snaps = s.execute(
            select(OwnershipSnapshot).where(
                OwnershipSnapshot.market == country,
                OwnershipSnapshot.symbol.in_(list(cands)))
            .order_by(desc(OwnershipSnapshot.pattern_date))
            .limit(_OWNERSHIP_LOOKBACK_QUARTERS)).scalars().all()
        pledge = s.execute(
            select(PledgeSnapshot).where(
                PledgeSnapshot.market == country,
                PledgeSnapshot.symbol.in_(list(cands)))
            .order_by(desc(PledgeSnapshot.as_of)).limit(1)
            ).scalar_one_or_none()
    if not snaps:
        return _unknown("ownership", "no shareholding snapshots")
    latest, prev = snaps[0], (snaps[1] if len(snaps) > 1 else None)

    def _delta(a, b):
        return round(a - b, 3) if (a is not None and b is not None) else None

    d_prom = _delta(latest.promoter_pct,
                    prev.promoter_pct if prev else None)
    d_fii = _delta(latest.fii_pct, prev.fii_pct if prev else None)
    d_dii = _delta(latest.dii_pct, prev.dii_pct if prev else None)
    pledge_pct = (pledge.pct_of_promoter if pledge else
                  latest.promoter_pledged_pct)

    # insider flow from events
    ins_buy = ins_sell = 0
    if sec is not None:
        since = datetime.now(timezone.utc).replace(tzinfo=None) \
            - timedelta(days=90)
        with SessionLocal() as s:
            rows = s.execute(
                select(Event.event_type, Event.direction).join(
                    EventSecurity,
                    EventSecurity.event_id == Event.event_id).where(
                    EventSecurity.security_id == sec.security_id,
                    Event.published_at >= since)).all()
        for et, dr in rows:
            etv = str(getattr(et, "value", et))
            if "insider" in etv or "promoter" in etv:
                if dr == "positive":
                    ins_buy += 1
                elif dr == "negative":
                    ins_sell += 1

    score = 50.0
    if d_prom is not None:
        score += max(-20, min(20, d_prom * 4))
    if d_fii is not None:
        score += max(-10, min(10, d_fii * 2))
    if d_dii is not None:
        score += max(-10, min(10, d_dii * 2))
    score += min(15, ins_buy * 5) - min(15, ins_sell * 5)
    if pledge_pct is not None:
        score -= min(30, pledge_pct / 2)
    score = float(np.clip(score, 0, 100))
    direction = ("positive" if score >= 60 else
                 "negative" if score <= 40 else "neutral")
    conf = 0.65 if prev else 0.4
    return _domain(
        "ownership", direction, conf, score=round(score, 1),
        data={"pattern_date": str(latest.pattern_date),
              "promoter_pct": latest.promoter_pct,
              "d_promoter": d_prom, "d_fii": d_fii, "d_dii": d_dii,
              "pledge_pct_of_promoter": pledge_pct,
              "insider_buys_90d": ins_buy, "insider_sells_90d": ins_sell},
        evidence=[f"promoter {latest.promoter_pct}% "
                  f"(Δ{d_prom}), FII {latest.fii_pct}% (Δ{d_fii})",
                  f"pledge={pledge_pct}% of promoter"
                  if pledge_pct is not None else "no pledge data",
                  f"insider {ins_buy}B/{ins_sell}S 90d"],
        limitations=["quarterly reported data — stale by design"])


def _d_risk(df: pd.DataFrame, fund: dict | None,
            sig: dict | None) -> dict:
    """Volatility, drawdown, leverage — higher score = safer."""
    parts, miss = [], []
    if df is not None and not df.empty and len(df) >= 60:
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None)
        d = d.sort_values("date")
        close = d["close"].astype(float)
        ret = close.pct_change().dropna()
        vol = float(ret.tail(60).std() * np.sqrt(252)) \
            if len(ret) >= 20 else None
        peak = close.tail(120).cummax()
        dd = float(((close.tail(120) / peak) - 1).min()) \
            if len(close) >= 20 else None
        if vol is not None:
            parts.append(("vol", np.clip(100 - vol * 200, 0, 100)))
        if dd is not None:
            parts.append(("drawdown", np.clip(100 + dd * 150, 0, 100)))
    else:
        miss.append("price_history")
    if fund:
        de = fund.get("debt_equity")
        if de is not None:
            parts.append(("leverage",
                          np.clip(100 - max(0, de - 0.5) * 40, 0, 100)))
        beta = fund.get("beta")
        if beta is not None:
            parts.append(("beta", np.clip(100 - abs(beta - 1) * 60,
                                          0, 100)))
    else:
        miss.append("fundamentals")
    if not parts:
        return _unknown("risk", "no risk inputs")
    score = float(np.mean([v for _, v in parts]))
    direction = ("negative" if score < 35 else
                 "positive" if score >= 65 else "neutral")
    return _domain(
        "risk", direction, 0.6, score=round(score, 1),
        data={"components": {k: round(v, 1) for k, v in parts}},
        evidence=[f"risk score {score:.0f}/100 (higher=safer)"],
        limitations=[f"missing:{m}" for m in miss])


# ------------------------------------------------------------- engine

def _detect_conflicts(domains: dict[str, dict]) -> list[dict]:
    """Cross-domain contradictions — surfaced, never averaged away."""
    out = []
    q = domains.get("quantitative", {})
    f = domains.get("fundamental", {})
    t = domains.get("technical", {})
    o = domains.get("ownership", {})
    r = domains.get("risk", {})
    v = domains.get("valuation", {})

    def _strong(d):
        return d.get("direction") in ("positive", "negative") \
            and (d.get("confidence") or 0) >= 0.5

    if _strong(q) and _strong(f) and q["direction"] != f["direction"]:
        out.append({"pair": "quantitative_vs_fundamental",
                    "detail": "model direction contradicts "
                              "fundamental quality — possible "
                              "priced-in move or model error"})
    if _strong(t) and _strong(r) and t["direction"] == "positive" \
            and r["direction"] == "negative":
        out.append({"pair": "technical_vs_risk",
                    "detail": "bullish price action with elevated "
                              "risk (vol/drawdown/leverage)"})
    if _strong(o) and _strong(f) and o["direction"] == "positive" \
            and f["direction"] == "negative":
        out.append({"pair": "ownership_vs_fundamental",
                    "detail": "insiders/institutions accumulating "
                              "while fundamentals deteriorate — "
                              "ownership alone is insufficient"})
    if _strong(v) and v["direction"] == "negative" \
            and _strong(q) and q["direction"] == "positive":
        out.append({"pair": "quantitative_vs_valuation",
                    "detail": "model upside on an expensive "
                              "valuation — upside may already "
                              "be priced in"})
    return out


def _decide(domains: dict[str, dict], conflicts: list[dict],
            country: str) -> tuple[str, float, list[str], dict]:
    """Ordered rule engine → (verdict, confidence, reasons, invalidation)."""
    known = {k: v for k, v in domains.items()
             if v.get("direction") in ("positive", "negative", "neutral")
             and (v.get("confidence") or 0) > 0}
    n_known = len(known)
    reasons: list[str] = []

    if n_known < _MIN_KNOWN_DOMAINS:
        return ("INSUFFICIENT_EVIDENCE", 0.2,
                [f"only {n_known} evidence domains available"], {})

    pos = [k for k, v in known.items() if v["direction"] == "positive"]
    neg = [k for k, v in known.items() if v["direction"] == "negative"]
    neu = [k for k, v in known.items() if v["direction"] == "neutral"]

    # weighted direction score: vote × confidence, normalized
    wsum = sum(v.get("confidence", 0) for v in known.values()) or 1.0
    score = sum(
        ({"positive": 1, "negative": -1, "neutral": 0}[v["direction"]])
        * v.get("confidence", 0) for v in known.values()) / wsum

    # ---- vetoes -----------------------------------------------------
    own = domains.get("ownership", {})
    pledge = (own.get("data") or {}).get("pledge_pct_of_promoter")
    if pledge is not None and pledge >= _PLEDGE_DANGER_PCT:
        return ("HIGH_RISK", 0.8,
                [f"promoter pledge {pledge:.0f}% of holdings — "
                 "forced-selling risk"],
                {"invalidation": "pledge ratio falls below 25% "
                                 "or promoter stake rises"})

    risk = domains.get("risk", {})
    fund = domains.get("fundamental", {})
    reds = (fund.get("data") or {}).get("red_flags") or []
    severe_reds = [r for r in reds
                   if any(k in str(r).lower() for k in
                          ("fraud", "insider_trading", "auditor",
                           "regulatory", "pledge", "debt_default"))]
    if severe_reds:
        return ("HIGH_RISK", 0.75,
                [f"governance red flags: {severe_reds[:3]}"], {})
    if risk.get("direction") == "negative" \
            and (risk.get("score") or 100) < 25 \
            and fund.get("direction") == "negative":
        return ("HIGH_RISK", 0.7,
                ["compounding fundamental weakness + severe "
                 "market/liquidity risk"], {})

    # ---- consensus ---------------------------------------------------
    blocking_conflict = any(
        c["pair"] in ("quantitative_vs_fundamental",
                      "quantitative_vs_valuation")
        for c in conflicts)
    agreement = max(len(pos), len(neg)) / max(1, n_known)

    if score >= _STRONG_MIN_SCORE and len(pos) >= _STRONG_MIN_POSITIVE \
            and not blocking_conflict and agreement >= 0.6:
        verdict = "STRONG_BUY_CANDIDATE"
    elif score >= _BUY_MIN_SCORE and len(pos) >= _BUY_MIN_POSITIVE \
            and not blocking_conflict:
        verdict = "BUY_CANDIDATE"
    elif score <= _AVOID_SCORE and len(neg) >= _AVOID_MIN_NEGATIVE:
        verdict = "AVOID"
    elif fund.get("direction") == "negative" \
            and domains.get("valuation", {}).get("direction") == "negative":
        verdict = "AVOID"
        reasons.append("fundamentals and valuation both negative")
    elif not pos and not neg:
        verdict = "NO_RECOMMENDATION"
        reasons.append("all evidence domains neutral — no edge")
    else:
        verdict = "HOLD_WATCH"
        if blocking_conflict:
            reasons.append("cross-domain conflict caps verdict at "
                           "HOLD_WATCH")
        if len(neu) >= n_known - 1:
            reasons.append("evidence mostly neutral — awaiting "
                           "confirmation")

    # confidence: coverage × agreement, capped by conflicts
    conf = min(0.9, 0.25 + 0.12 * n_known + 0.3 * agreement)
    if conflicts:
        conf = min(conf, 0.65)
    if verdict in ("HOLD_WATCH", "NO_RECOMMENDATION"):
        conf = min(conf, 0.6)

    invalidation = {
        "quantitative": "direction prediction flips or abstains",
        "fundamental": "next filing shows margin/cash-flow "
                       "deterioration",
        "technical": "price closes below 2×ATR14 structural stop",
        "ownership": "promoter/pledge deterioration",
    }
    reasons.insert(0, f"score={score:+.2f} pos={len(pos)} "
                     f"neg={len(neg)} neu={len(neu)}")
    return verdict, round(conf, 3), reasons, invalidation


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars to plain python."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return obj


def assess_security(symbol: str, market: str = "IN", *,
                    horizon: str = "swing", persist: bool = True,
                    as_of: date | None = None) -> dict[str, Any]:
    """Full collective verdict for one security.

    Returns the complete 15-field assessment: verdict, horizon,
    per-domain findings, conflicts, missing evidence, confidence,
    reasons and invalidation conditions.
    """
    init_db()
    country = "IN" if market.lower() in {"india", "in"} else "US"
    horizon_label = horizon if horizon in HORIZON_MAP else "swing"
    decision_horizon = HORIZON_MAP.get(horizon_label, "20d")

    sec = _find_security(symbol, country)
    sym_key = (sec.symbol if sec is not None else symbol.strip().upper())
    df = _price_frame(country, sec, sym_key)

    # gather domains
    fund_dom, fund = _d_fundamental(sec)
    tech_dom, sig = _d_technical(df)
    domains = {
        "fundamental": fund_dom,
        "valuation": _d_valuation(fund),
        "technical": tech_dom,
        "quantitative": _d_quantitative(sym_key, country,
                                        decision_horizon),
        "events": _d_events(sec, sym_key, country),
        "ownership": _d_ownership(sym_key, country, sec),
        "risk": _d_risk(df, fund, sig),
    }

    missing = sorted({lim for d in domains.values()
                      for lim in d.get("limitations", [])
                      if d["direction"] == "unknown"})

    conflicts = _detect_conflicts(domains)
    verdict, confidence, reasons, invalidation = _decide(
        domains, conflicts, country)

    domains = _jsonable(domains)
    conflicts = _jsonable(conflicts)
    missing = _jsonable(missing[:15])
    reasons = _jsonable(reasons)
    invalidation = _jsonable(invalidation)

    today = as_of or date.today()
    payload = {
        "as_of_date": str(today), "market": country,
        "symbol": sym_key, "security_id": sec.security_id
        if sec is not None else None,
        "horizon_label": horizon_label,
        "decision_horizon": decision_horizon,
        "verdict": verdict, "confidence": confidence,
        "domain_assessments": domains,
        "conflicts": conflicts,
        "missing_info": missing[:15],
        "reasons": reasons,
        "invalidation": invalidation,
        "model_version": MODEL_VERSION,
    }

    if persist and sec is not None:
        try:
            with SessionLocal() as s:
                existing = s.execute(select(InvestmentVerdict).where(
                    InvestmentVerdict.as_of_date == today,
                    InvestmentVerdict.market == country,
                    InvestmentVerdict.symbol == sym_key,
                    InvestmentVerdict.horizon_label == horizon_label)
                ).scalar_one_or_none()
                if existing is None:
                    s.add(InvestmentVerdict(
                        as_of_date=today, market=country,
                        symbol=sym_key,
                        security_id=sec.security_id,
                        horizon_label=horizon_label,
                        decision_horizon=decision_horizon,
                        verdict=verdict, confidence=confidence,
                        domain_assessments=domains,
                        conflicts=conflicts, missing_info=missing[:15],
                        reasons=reasons, invalidation=invalidation,
                        model_version=MODEL_VERSION))
                    s.commit()
        except Exception as exc:  # noqa: BLE001
            log.warning("verdict_persist_failed", error=str(exc)[:200])

    return payload


def latest_verdict(symbol: str, market: str = "IN", *,
                   horizon: str = "swing") -> dict | None:
    """Most recent persisted verdict for a security."""
    country = "IN" if market.lower() in {"india", "in"} else "US"
    horizon_label = horizon if horizon in HORIZON_MAP else "swing"
    with SessionLocal() as s:
        row = s.execute(
            select(InvestmentVerdict).where(
                InvestmentVerdict.market == country,
                InvestmentVerdict.symbol == symbol.strip().upper(),
                InvestmentVerdict.horizon_label == horizon_label)
            .order_by(desc(InvestmentVerdict.as_of_date),
                      desc(InvestmentVerdict.created_at))
            .limit(1)).scalar_one_or_none()
        if row is None:
            return None
        return {
            "verdict_id": row.verdict_id,
            "as_of_date": str(row.as_of_date),
            "market": row.market, "symbol": row.symbol,
            "security_id": row.security_id,
            "horizon_label": row.horizon_label,
            "decision_horizon": row.decision_horizon,
            "verdict": row.verdict, "confidence": row.confidence,
            "domain_assessments": row.domain_assessments,
            "conflicts": row.conflicts,
            "missing_info": row.missing_info,
            "reasons": row.reasons,
            "invalidation": row.invalidation,
            "model_version": row.model_version,
            "created_at": str(row.created_at),
        }


def verdict_summary(market: str = "IN", *, days: int = 7,
                    limit: int = 200) -> dict[str, Any]:
    """Recent verdict distribution + per-verdict symbol lists."""
    country = "IN" if market.lower() in {"india", "in"} else "US"
    since = date.today() - timedelta(days=days)
    with SessionLocal() as s:
        rows = s.execute(
            select(InvestmentVerdict).where(
                InvestmentVerdict.market == country,
                InvestmentVerdict.as_of_date >= since)
            .order_by(desc(InvestmentVerdict.as_of_date))
            .limit(limit)).scalars().all()
    by_verdict: dict[str, list[str]] = {}
    for r in rows:
        by_verdict.setdefault(r.verdict, []).append(r.symbol)
    return {"market": country, "days": days,
            "n_verdicts": len(rows),
            "distribution": {k: len(v)
                             for k, v in sorted(by_verdict.items())},
            "symbols": {k: sorted(set(v))[:50]
                        for k, v in by_verdict.items()}}


__all__ = ["assess_security", "latest_verdict", "verdict_summary",
           "VERDICTS", "HORIZON_MAP"]
