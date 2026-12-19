"""Unified direction & decision engine — the platform's central product.

For every eligible security and horizon, emits ONE conclusion:
UP / DOWN / NEUTRAL / ABSTAIN — never a wall of model outputs.

Evidence stack (all real, all persisted):
- ``ml.meta`` — OOF-stacked, calibrated P(outperform benchmark).
- ``ml.quantile`` — per-quantile return bands → P(ret>0), P(ret<0),
  P(|ret|<band), expected return, distribution width.
- ``analysis.costs`` — market transaction-cost band sets the neutral
  zone: |expected return| below round-trip cost is economically
  meaningless → NEUTRAL regardless of probability.
- ``analysis.data_quality`` / price-store freshness → ABSTAIN gate.
- ``analysis.regime`` — current regime label attached to every row.

Hard rules (directive §B/G):
- NEUTRAL is a first-class answer — conflicting or sub-cost evidence
  never gets forced into UP/DOWN.
- ABSTAIN when data is stale, members failed, disagreement is extreme,
  or the meta-model itself failed OOF sanity checks.
- Model agreement count is NOT confidence — epistemic spread and
  member weights come from OOF performance, not headcount.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from apex.logging import get_logger

log = get_logger("apex.research.decisions")

# ------------------------------------------------------------------ config

@dataclass
class DirectionConfig:
    """Economic + statistical thresholds — all configurable."""
    horizon: str = "20d"
    # probability gates (on calibrated P(outperform))
    up_p: float = 0.62          # P(outperform) needed for UP lean
    down_p: float = 0.38        # P(outperform) <= this → DOWN lean
    # economic neutral band: |expected return| below this → NEUTRAL
    neutral_band: float = 0.0   # set per market from costs (fraction)
    # abstention gates
    min_members: int = 2
    max_member_spread: float = 0.45   # epistemic disagreement cap
    max_data_staleness_days: int = 7
    min_oof_auc: float = 0.52         # meta sanity floor
    min_quantile_coverage: float = 0.5
    cost_bps_one_way: float = 15.0    # used when neutral_band==0
    task: str = "C_outperform"
    meta_method: str = "logistic"     # logistic | dma | bma


# ---------------------------------------------------------------- helpers

def _neutral_band_for(market: str, horizon_days: int) -> float:
    """Round-trip cost expressed as a return fraction over the horizon.

    Costs are per-trade; a position held `horizon_days` must overcome
    ~2× one-way cost to be economically meaningful. We approximate with
    the market's realistic one-way bps (IN ~15, US ~1-3 → use 8/2).
    """
    one_way = 0.0015 if market.upper() == "IN" else 0.0003
    return float(2 * one_way)  # round-trip fraction of notional


def _interp_cdf(bands: dict[str, float], qs: list[float],
                vals: list[float], x: float) -> float:
    """Linear-interpolated P(X <= x) from quantile points."""
    pts = sorted(zip(qs, vals))
    if x <= pts[0][1]:
        return float(pts[0][0])
    if x >= pts[-1][1]:
        return float(pts[-1][0])
    for (q0, v0), (q1, v1) in zip(pts, pts[1:]):
        if v0 <= x <= v1:
            if v1 == v0:
                return float(q0)
            return float(q0 + (q1 - q0) * (x - v0) / (v1 - v0))
    return 0.5


def _band_probs(band_row: dict[str, Any]) -> dict[str, float]:
    """P(ret>0), P(ret<0), P(|ret|<neutral) from quantile bands.

    Quantiles available: q05,q25,q50(median),q75,q95 → CDF at 0 gives
    P(ret<=0); the neutral band uses the IQR-ish middle mass.
    """
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    vals = [band_row.get(k) for k in ("q05", "q25", "median", "q75", "q95")]
    if any(v is None for v in vals):
        return {"p_pos": None, "p_neg": None, "p_neutral": None}
    p_neg = _interp_cdf(band_row, qs, vals, 0.0)
    p_pos = 1.0 - p_neg
    # neutral = mass within ±neutral_band/2 of 0 — approximate via
    # CDF difference; caller supplies band via closure below
    return {"p_pos": round(p_pos, 4), "p_neg": round(p_neg, 4),
            "_cdf": p_neg, "_vals": vals, "_qs": qs}


def _p_within(band_row: dict[str, Any], half_width: float) -> float | None:
    """P(|ret| <= half_width) from the quantile band."""
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    vals = [band_row.get(k) for k in ("q05", "q25", "median", "q75", "q95")]
    if any(v is None for v in vals):
        return None
    cdf_hi = _interp_cdf(band_row, qs, vals, half_width)
    cdf_lo = _interp_cdf(band_row, qs, vals, -half_width)
    return round(max(0.0, cdf_hi - cdf_lo), 4)


def _freshness(market: str, symbol: str, max_days: int) -> dict[str, Any]:
    """Last-bar age vs benchmark — ABSTAIN gate input."""
    from apex.analysis import prices as price_store
    df = price_store.load(market, symbol)
    if df.empty:
        return {"stale": True, "reason": "no price data",
                "last_date": None, "age_days": None}
    last = pd.to_datetime(df["date"].iloc[-1]).tz_localize(None)
    age = (pd.Timestamp.now().tz_localize(None) - last).days
    return {"stale": age > max_days, "last_date": str(last.date()),
            "age_days": int(age)}


def _regime(market: str) -> str:
    try:
        from apex.analysis import regime as regime_mod
        return regime_mod.current_regime(market)["regime"].value
    except Exception:  # noqa: BLE001
        return "unknown"


# ---------------------------------------------------------------- decide

def decide_market(
    market: str,
    *,
    horizon: str = "20d",
    models: list[str] | None = None,
    limit: int = 100,
    n_splits: int = 5,
    train_size: int = 500,
    test_size: int = 120,
    config: DirectionConfig | None = None,
    persist: bool = True,
    external: bool = False,
    ablation: bool = False,
) -> dict[str, Any]:
    """One conclusion per security for ``market`` at ``horizon``.

    Returns UP/DOWN/NEUTRAL/ABSTAIN rows with calibrated probabilities,
    expected returns, uncertainty, evidence, and abstain reasons.
    """
    from apex.ml import datasets as ds_mod
    from apex.ml import meta as meta_mod
    from apex.ml import quantile as qmod
    from apex.ml import tasks as task_mod

    cfg = config or DirectionConfig(horizon=horizon)
    country = "IN" if market.lower() in {"india", "in"} else "US"
    # diverse CPU ensemble: linear + complementary GBM/RF families —
    # member disagreement (epistemic spread) is only meaningful when
    # inductive biases actually differ
    model_names = models or ["logistic_reg", "hgb_clf", "lgbm_clf",
                             "xgb_clf", "rf_clf", "catboost_clf"]
    horizon_days = task_mod._hz(horizon)
    cfg.neutral_band = cfg.neutral_band or _neutral_band_for(
        country, horizon_days)

    # ---- 1. classification dataset → OOF → meta -------------------------
    ds = ds_mod.build_dataset(country, cfg.task, horizon=horizon,
                              limit=limit, external=external)
    if "error" in ds:
        return ds
    # chrono_wf → anchored expanding walk-forward OOF tiling the full
    # post-warmup timeline: every row is predicted by members trained
    # only on earlier data (train tail purged by label_span+embargo in
    # date space). purged_cv remains available for comparison but is
    # NOT chronological — it can train a fold's members on later regimes.
    oof_res = meta_mod.member_oof_predictions(
        ds, model_names, splitter="chrono_wf", n_splits=n_splits,
        train_size=train_size, embargo=horizon_days,
        label_span=horizon_days, kind="classification")
    if "error" in oof_res:
        return {**oof_res, "stage": "oof"}
    fitted = meta_mod.fit_meta(oof_res["oof"], oof_res["member_cols"],
                               honest_eval=True)
    if "error" in fitted:
        return {**fitted, "stage": "meta_fit"}

    latest = meta_mod.member_latest_scores(
        ds, oof_res["members"], holdout_bars=horizon_days)
    if "error" in latest:
        return {**latest, "stage": "latest_scores"}

    # meta probability per symbol — method-selectable combiner
    member_cols = oof_res["member_cols"]
    p_out: dict[str, float] = {}
    member_mat_rows = []
    for sym, scores in latest["scores"].items():
        vec = [scores.get(c, np.nan) for c in member_cols]
        if not np.isfinite(vec).all():
            continue
        member_mat_rows.append((sym, vec))
    if member_mat_rows:
        Xmeta = np.asarray([v for _, v in member_mat_rows])
        pvals = _meta_probs(cfg.meta_method, oof_res["oof"],
                            fitted, Xmeta, member_cols)
        for (sym, _), pv in zip(member_mat_rows, pvals):
            if np.isfinite(pv):
                p_out[sym] = float(pv)

    # ---- 2. return bands → absolute direction ---------------------------
    ds_ret = ds_mod.build_dataset(country, "B_return", horizon=horizon,
                                  limit=limit, external=external)
    bands: dict[str, dict] = {}
    if "error" not in ds_ret:
        band_res = qmod.predict_bands(ds_ret)
        if "error" not in band_res:
            for b in band_res.get("bands", []):
                if b["date"] == latest["as_of"]:
                    bands[b["symbol"]] = b

    # ---- 3. per-symbol decision -----------------------------------------
    regime = _regime(country)
    symbols = sorted(set(p_out) | set(bands))
    rows = []
    for sym in symbols:
        rows.append(_decide_one(
            sym, country, horizon, p_out.get(sym), bands.get(sym),
            cfg, regime, fitted, latest.get("scores", {}).get(sym, {}),
            oof_res["members"],
            event_ctx=_event_context(country, sym),
            latest_feature_date=latest["as_of"] if sym in p_out else None))

    # ---- 3b. §E attribute enrichment (sector + signal features) ---------
    attrs = _symbol_attrs(country, symbols, ds)

    # ---- 4. rankings ----------------------------------------------------
    rankings = _rankings(rows, attrs)

    out = {
        "market": country, "horizon": horizon, "regime": regime,
        "generated_at": pd.Timestamp.now().isoformat(),
        "config": {k: getattr(cfg, k) for k in
                   ("up_p", "down_p", "neutral_band", "min_members",
                    "max_member_spread", "min_oof_auc", "meta_method")},
        "meta": {"method": cfg.meta_method,
                 "oof_metrics": fitted.get("oof_metrics"),
                 "metrics_note": fitted.get("metrics_note"),
                 "train_metrics_on_oof": fitted.get("train_metrics_on_oof"),
                 "diversity": meta_mod.member_diversity(
                     oof_res["oof"], oof_res["member_cols"]),
                 "coef": fitted.get("coef"),
                 "members": oof_res["members"],
                 "n_oof": oof_res["n_rows"],
                 "splitter": "chrono_wf",
                 **({"ablation": meta_mod.ablation_stats(
                     oof_res["oof"], oof_res["member_cols"])}
                    if ablation else {})},
        "counts": _counts(rows),
        "rankings": rankings,
        "decisions": rows,
        "disclaimer": ("quantitative research output — probabilities are "
                       "model estimates calibrated on out-of-fold data; "
                       "not investment advice"),
    }

    if persist:
        try:
            from apex.ml import contracts as _c
            _c.register_features()
            _c.record_run(
                model_name=f"meta_{cfg.meta_method}",
                task=cfg.task,
                kind="ensemble",
                horizon=horizon,
                features=list(ds.get("feature_names") or []),
                universe=f"{country}_top{limit}",
                benchmark="^NSEI" if country == "IN" else "SPY",
                metrics={
                    **(fitted.get("oof_metrics") or {}),
                    "n_oof": oof_res.get("n_rows"),
                    "n_members": len(oof_res.get("members") or []),
                },
                notes=f"members={','.join(oof_res.get('members') or [])}",
            )
            out["persistence"] = _c.snapshot_decisions(out)
        except Exception as exc:  # noqa: BLE001
            out["persistence"] = {"error": str(exc)[:200]}
    return out


def _meta_probs(method: str, oof: pd.DataFrame,
                fitted_logistic: dict, X_members: np.ndarray,
                member_cols: list[str]) -> np.ndarray:
    """Dispatch to the selected meta-combiner. All train on OOF only."""
    from apex.ml import meta as meta_mod
    if method == "dma":
        w = meta_mod.dma_weights(oof, member_cols)
        weights = w.get("weights") or {}
        if not weights:
            return np.full(X_members.shape[0], np.nan)
        midx = {c: i for i, c in enumerate(member_cols)}
        out = np.zeros(X_members.shape[0])
        wsum = 0.0
        for c, wi in weights.items():
            j = midx.get(c)
            if j is not None:
                out += wi * X_members[:, j]
                wsum += wi
        return out / wsum if wsum else np.full(X_members.shape[0], np.nan)
    if method == "bma":
        bma = meta_mod.bma_weights(oof, member_cols)
        if "subsets" not in bma:
            return np.full(X_members.shape[0], np.nan)
        return meta_mod.bma_predict(bma, X_members)
    # default: logistic OOF stack (calibrated)
    return meta_mod.meta_predict(fitted_logistic, X_members)


def _event_context(market: str, symbol: str) -> dict[str, Any] | None:
    """Recent events + measured type-level effects for ``symbol``.

    Evidence context only — type-level stats are cross-sectional
    averages, NOT symbol-specific predictions, so they never move the
    direction vote until ablation proves incremental value.
    """
    try:
        from apex.intelligence import event_stats as es
        ctx = es.symbol_event_context(market, symbol, recent_days=30)
    except Exception:  # noqa: BLE001
        return None
    if not ctx or (ctx.get("n_recent", 0) == 0
                   and ctx.get("stats_available", 0) == 0):
        return None
    # slim payload for the decision row
    recent = {}
    for et, evs in (ctx.get("recent") or {}).items():
        mats = [e.get("materiality") or 0.0 for e in evs]
        recent[et] = {"n": len(evs),
                      "max_materiality": round(max(mats), 3)}
    return {
        "n_recent": ctx.get("n_recent", 0),
        "recent_by_type": recent,
        "measured": ctx.get("measured") or {},
    }


def _decide_one(
    sym: str, market: str, horizon: str,
    p_out: float | None, band: dict | None,
    cfg: DirectionConfig, regime: str,
    fitted: dict, member_scores: dict, members: list[str],
    event_ctx: dict | None = None,
    latest_feature_date: str | None = None,
) -> dict[str, Any]:
    """One security → one decision with full evidence payload."""
    reasons: list[str] = []

    # --- abstention gates first -----------------------------------------
    fresh = _freshness(market, sym, cfg.max_data_staleness_days)
    if fresh["stale"]:
        reasons.append(f"stale data ({fresh.get('reason') or fresh.get('age_days')})")

    probs = np.asarray([member_scores.get(f"p_{m}", np.nan)
                        for m in members], dtype=float)
    probs = probs[np.isfinite(probs)]
    n_members = int(probs.size)
    spread = float(probs.std()) if n_members else 1.0
    if n_members < cfg.min_members:
        reasons.append(f"only {n_members} member predictions")
    if spread > cfg.max_member_spread:
        reasons.append(f"member disagreement {spread:.2f} > "
                       f"{cfg.max_member_spread}")

    oof_auc = (fitted.get("oof_metrics") or {}).get("auc")
    if oof_auc is not None and oof_auc < cfg.min_oof_auc:
        reasons.append(f"meta OOF AUC {oof_auc} < {cfg.min_oof_auc}")

    if band is None:
        reasons.append("no return-band forecast")

    # --- evidence ---------------------------------------------------------
    band_probs = _band_probs(band) if band else \
        {"p_pos": None, "p_neg": None}
    p_pos = band_probs.get("p_pos")
    p_neg = band_probs.get("p_neg")
    p_neutral_band = _p_within(band, cfg.neutral_band / 2) \
        if band else None
    e_ret = band.get("median") if band else None
    uncertainty = None
    if band:
        uncertainty = round(
            (band.get("q95", 0) - band.get("q05", 0)) / 2.0, 5)

    # §A completion — volatility, tail risk, underperformance prob
    expected_vol = None
    expected_shortfall = None
    if band:
        q05, q95 = band.get("q05"), band.get("q95")
        if q05 is not None and q95 is not None:
            # normal-approx sigma from the 90% band width
            expected_vol = round((q95 - q05) / 2.5631, 5)
        expected_shortfall = q05  # worst-tail quantile proxy (honest:
        # labelled as q05, not a fitted ES)
    p_under = round(1 - p_out, 4) if p_out is not None else None

    # §G — decompose uncertainty into its three honest sources
    data_unc = 1.0 if fresh["stale"] else \
        min(1.0, max(0.0, (fresh.get("age_days") or 0)
                     / cfg.max_data_staleness_days))
    uncertainty_breakdown = {
        # aleatoric: inherent dispersion of the return forecast
        "aleatoric": uncertainty,
        # epistemic: disagreement among member models
        "epistemic": round(spread, 4) if n_members else None,
        # data: staleness/missing-input penalty
        "data": round(data_unc, 4),
    }
    # composite confidence: penalized by all three sources
    conf = None
    if uncertainty is not None:
        conf = round(max(0.0, min(1.0,
                   1.0 - uncertainty * 4.0
                   - (spread if n_members else 0.5) * 0.5
                   - data_unc * 0.5)), 4)

    # The classifier yields a probability, with no forecast of benchmark
    # return magnitude from which to compute an expected excess return.
    e_excess = None

    # --- direction classification ----------------------------------------
    direction, why = _classify(
        p_out=p_out, p_pos=p_pos, p_neg=p_neg, e_ret=e_ret,
        cfg=cfg, reasons=reasons)

    # supporting / contradicting families by member proba direction
    support, contradict = _family_split(member_scores, members, p_out)

    return {
        "symbol": sym, "market": market, "horizon": horizon,
        "direction": direction, "direction_reason": why,
        "p_up": round(p_out, 4) if p_out is not None else None,
        "p_down": round(1 - p_out, 4) if p_out is not None else None,
        "p_neutral": p_neutral_band,
        "p_positive_return": p_pos,
        "p_negative_return": p_neg,
        "p_underperform": p_under,
        "p_outperform": p_out,
        "expected_return": e_ret,
        "expected_excess_return": e_excess,
        "expected_volatility": expected_vol,
        "expected_shortfall_q05": expected_shortfall,
        "confidence": conf,
        "uncertainty_breakdown": uncertainty_breakdown,
        "predictive_distribution": (
            {k: band.get(k) for k in
             ("q05", "q25", "median", "q75", "q95")} if band else None),
        "uncertainty": uncertainty,
        "member_spread": round(spread, 4),
        "n_members": n_members,
        "supporting_families": support,
        "contradicting_families": contradict,
        "regime": regime,
        "abstain_reasons": reasons,
        "data_freshness": fresh,
        "event_context": event_ctx,
        "model_versions": {"meta": "logistic_oof_v1",
                           "members": members},
        "evidence": {
            "quantitative": {
                "p_up": round(p_out, 4) if p_out is not None else None,
                "p_down": round(1 - p_out, 4)
                if p_out is not None else None,
                "p_neutral": p_neutral_band,
                "p_positive_return": p_pos,
                "p_negative_return": p_neg,
                "p_underperform": p_under,
                "expected_return": e_ret,
                "expected_excess_return": e_excess,
                "expected_volatility": expected_vol,
                "expected_shortfall_q05": expected_shortfall,
                "uncertainty": uncertainty,
                "uncertainty_breakdown": uncertainty_breakdown,
                "confidence": conf,
                "member_spread": round(spread, 4),
                "n_members": n_members,
                "regime": regime,
                "meta_method": cfg.meta_method,
                "neutral_band": cfg.neutral_band,
                "up_p": cfg.up_p, "down_p": cfg.down_p,
            },
            "data_freshness": fresh,
            "forecast_inputs": {"benchmark_probability_date": latest_feature_date,
                                "return_distribution_date": band.get("date") if band else None},
            "events": event_ctx,
            "provenance": ("ml.meta OOF + ml.quantile bands + costs "
                           "+ event_type_stats (context only)"),
        },
    }


def _classify(*, p_out, p_pos, p_neg, e_ret, cfg, reasons) -> tuple[str, str]:
    """UP/DOWN/NEUTRAL/ABSTAIN — economic thresholds, never forced."""
    if reasons:
        # hard gates → ABSTAIN only for data/model failures; weak
        # evidence alone → NEUTRAL (handled below)
        hard = [r for r in reasons if r.startswith(
            ("stale", "only", "member disagreement", "meta OOF"))]
        if hard:
            return "ABSTAIN", "; ".join(hard)
    if p_out is None or e_ret is None:
        return "ABSTAIN", "missing probability or return estimate"

    up_evidence = (p_out >= cfg.up_p) and (e_ret > cfg.neutral_band)
    down_evidence = (p_out <= cfg.down_p) and (e_ret < -cfg.neutral_band)
    weak = (cfg.down_p < p_out < cfg.up_p) or \
        abs(e_ret) <= cfg.neutral_band

    # conflicting signals: prob says up but return says down (or vice
    # versa) → NEUTRAL, never force
    conflict = (p_out >= cfg.up_p and e_ret < -cfg.neutral_band) or \
        (p_out <= cfg.down_p and e_ret > cfg.neutral_band)

    if conflict:
        if e_ret > 0:
            return "NEUTRAL", "Qualification conflict: positive modeled return with benchmark underperformance signal"
        return "NEUTRAL", "Qualification conflict: negative modeled return with benchmark outperformance signal"
    if up_evidence:
        return "UP", f"P(out)={p_out:.2f}≥{cfg.up_p}, E[r]={e_ret:+.3f}"
    if down_evidence:
        return "DOWN", f"P(out)={p_out:.2f}≤{cfg.down_p}, E[r]={e_ret:+.3f}"
    if weak:
        return "NEUTRAL", (f"sub-threshold evidence "
                           f"(P(out)={p_out:.2f}, E[r]={e_ret:+.3f}, "
                           f"band=±{cfg.neutral_band:.4f})")
    return "NEUTRAL", "insufficient directional evidence"


def _family_split(member_scores: dict, members: list[str],
                  p_out: float | None) -> tuple[list[str], list[str]]:
    """Which members lean with/against the consensus direction."""
    if p_out is None:
        return [], []
    support, contradict = [], []
    for m in members:
        p = member_scores.get(f"p_{m}")
        if p is None:
            continue
        if abs(p - p_out) < 0.15:
            (support if p > 0.5 else contradict).append(m)
        elif p > 0.5 and p_out > 0.5:
            support.append(m)
        elif p < 0.5 and p_out < 0.5:
            support.append(m)
        else:
            contradict.append(m)
    return sorted(set(support)), sorted(set(contradict))


def _counts(rows: list[dict]) -> dict[str, int]:
    out = {"UP": 0, "DOWN": 0, "NEUTRAL": 0, "ABSTAIN": 0}
    for r in rows:
        out[r["direction"]] = out.get(r["direction"], 0) + 1
    return out


def _symbol_attrs(country: str, symbols: list[str],
                  ds: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per-symbol sector + latest signal features for §E boards.

    Sector comes from the Security master; momentum/growth/value
    signals are the symbol's most recent feature row in the dataset —
    the same causal panel the models saw, no extra lookahead.
    """
    attrs: dict[str, dict[str, Any]] = {s: {} for s in symbols}
    sec_ids: dict[str, str] = {}
    try:
        from sqlalchemy import select
        from apex.db import SessionLocal, init_db
        from apex.models import Security
        init_db()
        with SessionLocal() as s:
            q = select(Security.security_id, Security.symbol,
                       Security.sector, Security.exchange).where(
                Security.country == country,
                Security.symbol.in_(symbols))
            for sid, sym, sector, exch in s.execute(q).all():
                sec_ids[sym] = sid
                attrs[sym]["sector"] = sector or "unknown"
                attrs[sym]["exchange"] = exch or "unknown"
    except Exception:  # noqa: BLE001
        pass
    # market cap = shares_outstanding (latest PIT XBRL) x last close —
    # US only; absent data stays absent (no imputation)
    if country == "US" and sec_ids:
        try:
            from sqlalchemy import select
            from apex.db import SessionLocal
            from apex.models import FundamentalSnapshot
            from apex.analysis import prices as price_store
            latest_fy: dict[str, dict] = {}
            with SessionLocal() as s:
                q = select(FundamentalSnapshot).where(
                    FundamentalSnapshot.security_id.in_(
                        sec_ids.values()),
                    FundamentalSnapshot.metric_set == "sec_xbrl_fy")
                for snap in s.execute(q).scalars().all():
                    cur = latest_fy.get(snap.security_id)
                    if cur is None or snap.period_end > cur[0]:
                        latest_fy[snap.security_id] = (
                            snap.period_end, snap.metrics or {})
            sym_by_sid = {v: k for k, v in sec_ids.items()}
            for sid, (_, mets) in latest_fy.items():
                sh = mets.get("shares_outstanding")
                if not sh:
                    continue
                sym = sym_by_sid.get(sid)
                if not sym:
                    continue
                df = price_store.load(country, sym)
                if df.empty:
                    continue
                px = float(df["close"].iloc[-1])
                if px > 0:
                    attrs[sym]["market_cap"] = float(sh) * px
        except Exception:  # noqa: BLE001
            pass
    xdf = ds.get("X")
    if xdf is not None and len(xdf) and "symbol" in xdf.columns:
        try:
            xdf = xdf.copy()
            xdf["date"] = pd.to_datetime(xdf["date"])
            last = xdf.sort_values("date").groupby("symbol").tail(1) \
                .set_index("symbol")
            for col in ("mom_12_1", "vol_adj_mom_63", "ret_63d",
                        "revenue_growth", "earnings_growth",
                        "profit_margin", "pe_ratio", "pb_ratio",
                        "rv_21d"):
                if col in last.columns:
                    for sym, val in last[col].items():
                        if sym in attrs and pd.notna(val):
                            attrs[sym][col] = float(val)
        except Exception:  # noqa: BLE001
            pass
    return attrs


def _rankings(rows: list[dict],
              attrs: dict[str, dict[str, Any]] | None = None
              ) -> dict[str, list[dict]]:
    """§E ranking boards — each sorted by its own criterion."""
    attrs = attrs or {}

    def _a(r, key):
        return attrs.get(r["symbol"], {}).get(key)

    def top(key, n=15, reverse=True, pred=None, attr=None):
        cand = []
        for r in rows:
            if pred and not pred(r):
                continue
            v = _a(r, attr) if attr else r.get(key)
            if v is not None:
                cand.append((v, r))
        cand.sort(key=lambda t: t[0], reverse=reverse)
        return [{"symbol": r["symbol"], "direction": r["direction"],
                 (attr or key): round(float(v), 5)}
                for v, r in cand[:n]]

    decided = [r for r in rows if r["direction"] != "ABSTAIN"]

    def _ra_key(r):
        e, u = r.get("expected_return"), r.get("uncertainty")
        return (e / (u + 1e-6)) if (e is not None and u) else None

    ra = sorted([r for r in decided if _ra_key(r) is not None],
                key=_ra_key, reverse=True)[:15]
    agree = sorted(decided,
                   key=lambda r: r["n_members"] - r["member_spread"] * 10,
                   reverse=True)[:15]
    down_risk = sorted([r for r in rows
                        if r["direction"] == "DOWN"
                        and r.get("p_down") is not None],
                       key=lambda r: r["p_down"], reverse=True)[:15]
    return {
        "upside": top("p_up", pred=lambda r: r["direction"] == "UP"),
        "downside": top("p_down", pred=lambda r: r["direction"] == "DOWN"),
        "outperform_prob": top("p_outperform"),
        "risk_adjusted": [
            {"symbol": r["symbol"], "direction": r["direction"],
             "score": round(_ra_key(r), 4)} for r in ra],
        "model_agreement": [
            {"symbol": r["symbol"], "direction": r["direction"],
             "n_members": r["n_members"],
             "spread": r["member_spread"]} for r in agree],
        "highest_uncertainty": top("uncertainty"),
        "downside_risk": [
            {"symbol": r["symbol"], "direction": r["direction"],
             "p_down": r["p_down"]} for r in down_risk],
        # §E remaining boards — signal-driven where fundamentals exist
        "momentum": top(None, attr="mom_12_1", pred=lambda r: True),
        "growth_inflections": [
            {"symbol": r["symbol"], "direction": r["direction"],
             "revenue_growth": _a(r, "revenue_growth"),
             "earnings_growth": _a(r, "earnings_growth")}
            for _, r in sorted(
                [(sum(x for x in (_a(r, "revenue_growth"),
                                  _a(r, "earnings_growth"))
                      if x is not None), r)
                 for r in decided
                 if _a(r, "revenue_growth") is not None
                 or _a(r, "earnings_growth") is not None],
                key=lambda t: t[0], reverse=True)[:15]],
        "undervalued": top(None, attr="pe_ratio", reverse=False,
                           pred=lambda r: (_a(r, "pe_ratio") or 0) > 0),
        "by_market_cap": {
            "mega": top(None, attr="market_cap", n=15),
            "small": top(None, attr="market_cap", n=15,
                         reverse=False),
        } if any(_a(r, "market_cap") for r in rows) else {},
        "by_sector": _group_boards(rows, decided, attrs, "sector"),
        "by_exchange": _group_boards(rows, decided, attrs, "exchange"),
    }


def _group_boards(rows: list[dict], decided: list[dict],
                  attrs: dict[str, dict[str, Any]], key: str
                  ) -> dict[str, list]:
    """Top-3 UP candidates per group key (sector/exchange)."""
    groups: dict[str, list] = {}
    for r in decided:
        if r["direction"] != "UP":
            continue
        g = attrs.get(r["symbol"], {}).get(key) or "unknown"
        groups.setdefault(g, []).append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        rs.sort(key=lambda r: r.get("p_up") or 0, reverse=True)
        out[g] = [{"symbol": r["symbol"], "p_up": r["p_up"]}
                  for r in rs[:3]]
    return out


# ------------------------------------------------------------- resolution

def _resolve_rows(preds: list[dict], country: str, horizon_days: int,
                  *, bdf=None) -> list[dict]:
    """Realized-return resolution for prediction dicts — shared by
    ``resolve_directions`` and the event-context ablation so both use
    identical entry/exit math."""
    from apex.analysis import prices as price_store

    if bdf is None:
        bench = "^NSEI" if country == "IN" else "SPY"
        bdf = price_store.load(country, bench)
        if bdf.empty:
            bdf = price_store.fetch_yf(bench, period="5y")
    from apex.core.markets import MARKETS
    from apex.predictions.ledger import return_between, session_window

    if bdf.empty:
        return []
    bench_close = (bdf.drop_duplicates("date", keep="last").set_index("date")
                   .sort_index()["close"].astype(float))
    cutoff = MARKETS[country].now_local().date()
    results = []
    for p in preds:
        # Persisted live forecasts cannot enter at a close before publication.
        # Research replay inputs without an issuance date use their snapshot date.
        issued = pd.Timestamp(p.get("issued_on") or p["as_of"]).date()
        window = session_window(bench_close, issued, horizon_days, cutoff)
        if window is None:
            continue
        df = price_store.load(country, p.get("yf_symbol") or p["symbol"])
        if df.empty:
            continue
        stock = (df.drop_duplicates("date", keep="last").set_index("date")
                 .sort_index()["close"].astype(float))
        entry, exit = window
        ret = return_between(stock, entry, exit)
        b_ret = return_between(bench_close, entry, exit)
        if ret is None or b_ret is None:
            continue
        results.append({**p, "realized_return": ret, "benchmark_return": b_ret,
                        "excess_return": ret - b_ret, "entry_date": entry.date(),
                        "exit_date": exit.date()})

    return results


def resolve_directions(
    market: str,
    *,
    horizon: str = "20d",
    as_of: date | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Score persisted direction_predictions against realized returns.

    For each snapshot older than the horizon, compute the stock's
    forward return and benchmark return over the horizon window, then
    report directional accuracy, per-class precision, calibration,
    rank IC, and top-K — the §F accountability metrics.
    """
    from sqlalchemy import select

    from apex.analysis import prices as price_store
    from apex.db import SessionLocal, init_db
    from datetime import timezone
    from zoneinfo import ZoneInfo

    from apex.core.markets import MARKETS
    from apex.models import DirectionPrediction, Security

    init_db()
    country = "IN" if market.lower() in {"india", "in"} else "US"
    if not horizon.endswith("d") or not horizon[:-1].isdigit() or int(horizon[:-1]) < 1:
        return {"error": "horizon must be a positive number of trading sessions", "horizon": horizon}
    horizon_days = int(horizon[:-1])

    with SessionLocal() as s:
        q = select(DirectionPrediction, Security).outerjoin(
            Security, DirectionPrediction.security_id == Security.security_id
        ).where(
            DirectionPrediction.market == country,
            DirectionPrediction.horizon == horizon)
        if as_of:
            q = q.where(DirectionPrediction.as_of_date == as_of)
        rows = s.execute(q.order_by(
            DirectionPrediction.as_of_date.desc()).limit(5000)
        ).all()
        preds = [{
            "symbol": r.symbol, "direction": r.direction,
            "p_up": r.p_up, "p_outperform": r.p_outperform,
            "expected_return": r.expected_return,
            "as_of": r.as_of_date, "regime": r.regime or "",
            "issued_on": max(r.as_of_date, r.created_at.replace(tzinfo=timezone.utc)
                             .astimezone(ZoneInfo(MARKETS[country].timezone)).date()),
            "yf_symbol": sec.yf_symbol if sec else r.symbol,
            "sector": (sec.sector if sec else None) or "unknown",
            "event_context": (r.evidence or {}).get("event_context"),
        } for r, sec in rows]

    if not preds:
        return {"error": "no direction_predictions to resolve",
                "market": country, "horizon": horizon}

    bench = "^NSEI" if country == "IN" else "SPY"
    bdf = price_store.load(country, bench)
    if bdf.empty:
        bdf = price_store.fetch_yf(bench, period="5y")

    results = _resolve_rows(preds, country, horizon_days, bdf=bdf)

    metrics = _eval_metrics(results)
    as_of_dates = sorted({str(r["as_of"])[:10] for r in results})
    out = {"market": country, "horizon": horizon,
           "as_of": as_of_dates[-1] if as_of_dates else None,
           "as_of_dates": as_of_dates,
           "n_predictions": len(preds), "n_resolved": len(results),
           "n_unresolved": len(preds) - len(results), "metrics": metrics,
           "sample": results[:10]}
    if persist and results:
        try:
            from apex.ml import contracts as _c
            out["eval_persisted"] = _c.record_direction_eval(out)
        except Exception as exc:  # noqa: BLE001
            out["eval_persisted"] = {"error": str(exc)[:200]}
    return out


def _eval_metrics(results: list[dict], *,
                  _nested: bool = False) -> dict[str, Any]:
    if not results:
        return {"error": "nothing resolved yet"}
    decided = [r for r in results if r["direction"] in {"UP", "DOWN"}]
    # directional correctness: UP & ret>0 | DOWN & ret<0
    correct = [r for r in decided
               if (r["direction"] == "UP" and r["realized_return"] > 0)
               or (r["direction"] == "DOWN"
                   and r["realized_return"] < 0)]
    acc = len(correct) / len(decided) if decided else None
    # per-class precision
    prec = {}
    for cls in ("UP", "DOWN"):
        cls_rows = [r for r in decided if r["direction"] == cls]
        hits = [r for r in cls_rows
                if (cls == "UP" and r["realized_return"] > 0)
                or (cls == "DOWN" and r["realized_return"] < 0)]
        prec[cls] = round(len(hits) / len(cls_rows), 4) \
            if cls_rows else None
    # The model's probability target is beating the benchmark.
    paired = [
        (r.get("p_outperform") if r.get("p_outperform") is not None else r.get("p_up"),
         r.get("excess_return"))
        for r in results
    ]
    paired = [(p, excess) for p, excess in paired if p is not None and excess is not None]
    calib = None
    ic = None
    top_k = None
    if paired:
        mean_p = float(np.mean([p for p, _ in paired]))
        outcome_rate = float(np.mean([excess > 0 for _, excess in paired]))
        calib = {"n": len(paired), "mean_p_outperform": round(mean_p, 4),
                 "realized_outperformance_rate": round(outcome_rate, 4),
                 "gap": round(mean_p - outcome_rate, 4)}
    if len(paired) >= 10:
        from scipy.stats import spearmanr

        probs, excess = zip(*paired)
        if len(set(probs)) > 1 and len(set(excess)) > 1:
            ic = round(float(spearmanr(probs, excess).statistic), 4)
        ranked = sorted(paired, key=lambda pair: pair[0], reverse=True)[:5]
        top_k = {"top5_mean_excess": round(float(np.mean([x for _, x in ranked])), 5),
                 "universe_mean_excess": round(float(np.mean(excess)), 5)}
    by_regime: dict[str, Any] = {}
    if not _nested:
        for key in ("regime", "sector"):
            groups: dict[str, list[dict]] = {}
            for r in results:
                groups.setdefault(r.get(key) or "unknown", []).append(r)
            for name, sub in groups.items():
                if 10 <= len(sub) < len(results):
                    by_regime[f"{key}:{name}"] = _eval_metrics(
                        sub, _nested=True)
    # expected vs realized — calibration of the return forecast itself
    evr = None
    erows = [r for r in results
             if r.get("expected_return") is not None
             and r.get("realized_return") is not None]
    if len(erows) >= 10:
        exp = np.array([r["expected_return"] for r in erows])
        rea = np.array([r["realized_return"] for r in erows])
        evr = {"n": len(erows),
               "mean_expected": round(float(exp.mean()), 5),
               "mean_realized": round(float(rea.mean()), 5),
               "bias": round(float(exp.mean() - rea.mean()), 5),
               "corr": round(float(np.corrcoef(exp, rea)[0, 1]), 4)
               if np.std(exp) > 0 and np.std(rea) > 0 else None}
    # neutral-class performance: did NEUTRAL names actually stay flat?
    neut = [r for r in results if r["direction"] == "NEUTRAL"]
    dec = [r for r in results if r["direction"] != "NEUTRAL"
           and r["direction"] != "ABSTAIN"]
    neut_perf = None
    if neut and dec:
        ma_n = float(np.mean([abs(r["realized_return"]) for r in neut]))
        ma_d = float(np.mean([abs(r["realized_return"]) for r in dec]))
        neut_perf = {"n_neutral": len(neut),
                     "mean_abs_ret_neutral": round(ma_n, 5),
                     "mean_abs_ret_decided": round(ma_d, 5),
                     "neutral_capture": round(ma_n / ma_d, 4)
                     if ma_d else None,
                     "note": ("<1 = NEUTRAL names were genuinely "
                              " quieter than decided names")}
    return {
        "n_decided": len(decided),
        "n_neutral": sum(r["direction"] == "NEUTRAL" for r in results),
        "n_abstain": sum(r["direction"] == "ABSTAIN" for r in results),
        "directional_accuracy": round(acc, 4) if acc is not None else None,
        "precision": prec, "calibration": calib,
        "rank_ic_outperformance": ic, "rank_ic_p_up": ic, "top_k": top_k,
        "by_regime": by_regime,
        "expected_vs_realized": evr,
        "neutral_performance": neut_perf,
        "note": ("completed matched market sessions; absent or incomplete "
                 "stock histories are excluded from the evaluated sample"),
    }


__all__ = ["decide_market", "resolve_directions", "DirectionConfig"]
