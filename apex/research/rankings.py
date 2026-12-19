"""Full-market multi-horizon & category ranking engine + LTR/ML benchmarking.

Evaluates every eligible priced security in IN and US across:
- Horizons: short_term (5d), swing (20d), medium_term (60d), long_term (252d)
- Categories: undervalued, growth, momentum, institutional_accumulation,
  event_driven, turnaround, compounders, contrarian
and benchmarks Learning-to-Rank (lgbm_rank) + classical ML baselines on
chronological walk-forward OOF Rank IC, NDCG@10, and Precision@10.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import desc, func, select

from apex.db import SessionLocal
from apex.logging import get_logger
from apex.ml import contracts, pit_store, rankeval, zoo
from apex.models import (
    Event,
    EventSecurity,
    FundamentalSnapshot,
    ListingStatus,
    OwnershipSnapshot,
    Security,
    SignalScore,
)

log = get_logger("apex.research.rankings")

HORIZON_MAP: dict[str, str] = {
    "short_term": "5d",
    "swing": "20d",
    "medium_term": "60d",
    "long_term": "252d",
}

CATEGORIES: tuple[str, ...] = (
    "undervalued",
    "growth",
    "momentum",
    "institutional_accumulation",
    "event_driven",
    "turnaround",
    "compounders",
    "contrarian",
)

RANKING_FEATURE_COLS: tuple[str, ...] = (
    "ret_1d", "ret_5d", "ret_20d", "ret_60d", "ret_126d", "ret_252d",
    "mom_12_1", "dist_sma20", "dist_sma50", "dist_sma200", "drawdown_52w",
    "rv_21d", "rv_63d", "downside_dev_21", "rvol_20d", "amihud_20d", "hl_range_20d",
)


def _pct_rank(s: pd.Series, *, ascending: bool = True) -> pd.Series:
    """Cross-sectional 0..100 percentile rank; NaNs stay neutral (50.0)."""
    valid = pd.to_numeric(s, errors="coerce")
    if valid.notna().sum() < 3:
        return pd.Series(50.0, index=s.index)
    r = valid.rank(pct=True, ascending=ascending) * 100.0
    return r.fillna(50.0)


def _enrich_cross_section(market: str, feat_df: pd.DataFrame) -> pd.DataFrame:
    """Join security metadata, fundamentals, ownership, scores, and 30d events."""
    mkt = "IN" if market.upper() in {"IN", "INDIA"} else "US"
    if feat_df.empty:
        return feat_df

    cutoff_30d = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=30)
    with SessionLocal() as s:
        secs = s.execute(
            select(Security).where(
                Security.country == mkt,
                Security.status == ListingStatus.ACTIVE,
            )
        ).scalars().all()
        sec_map = {sec.symbol.upper(): sec for sec in secs}

        # Latest fundamentals per security_id
        f_rows = s.execute(
            select(FundamentalSnapshot)
            .order_by(FundamentalSnapshot.retrieved_at.desc())
        ).scalars().all()
        fund_map: dict[str, dict[str, Any]] = {}
        for f in f_rows:
            if f.security_id not in fund_map and isinstance(f.metrics, dict):
                fund_map[f.security_id] = f.metrics

        # Latest ownership per symbol
        o_rows = s.execute(
            select(OwnershipSnapshot)
            .where(OwnershipSnapshot.market == mkt)
            .order_by(OwnershipSnapshot.pattern_date.desc())
        ).scalars().all()
        own_map: dict[str, OwnershipSnapshot] = {}
        for o in o_rows:
            if o.symbol.upper() not in own_map:
                own_map[o.symbol.upper()] = o

        # Latest SignalScore per security_id
        sc_rows = s.execute(
            select(SignalScore)
            .order_by(desc(SignalScore.created_at))
            .limit(4000)
        ).scalars().all()
        sc_map: dict[str, SignalScore] = {}
        for sc in sc_rows:
            if sc.security_id not in sc_map:
                sc_map[sc.security_id] = sc

        # 30d Event counts & materiality per security_id
        ev_rows = s.execute(
            select(EventSecurity.security_id, func.count(Event.event_id), func.max(Event.materiality), func.avg(Event.sentiment))
            .join(Event, Event.event_id == EventSecurity.event_id)
            .where(Event.created_at >= cutoff_30d)
            .group_by(EventSecurity.security_id)
        ).all()
        ev_map = {
            sid: {"n_events": int(cnt or 0), "max_mat": float(mat or 0.0), "avg_sent": float(sent or 0.0)}
            for sid, cnt, mat, sent in ev_rows
        }

    records: list[dict[str, Any]] = []
    for _, row in feat_df.iterrows():
        sym = str(row["symbol"]).upper()
        sec = sec_map.get(sym)
        if sec is None:
            continue
        f = fund_map.get(sec.security_id, {})
        o = own_map.get(sym)
        sc = sc_map.get(sec.security_id)
        ev = ev_map.get(sec.security_id, {})

        inst_pct = None
        if o is not None:
            if mkt == "IN":
                inst_pct = (o.fii_pct or 0.0) + (o.dii_pct or 0.0)
            else:
                inst_pct = o.fii_pct

        records.append({
            **row.to_dict(),
            "security_id": sec.security_id,
            "sector": sec.sector,
            "exchange": sec.exchange,
            "pe_ratio": f.get("pe_ratio"),
            "pb_ratio": f.get("pb_ratio"),
            "roe": f.get("roe"),
            "roce": f.get("roce"),
            "revenue_growth": f.get("revenue_growth"),
            "earnings_growth": f.get("earnings_growth"),
            "profit_margin": f.get("profit_margin"),
            "debt_equity": f.get("debt_equity"),
            "market_cap": f.get("market_cap"),
            "promoter_pct": o.promoter_pct if o else None,
            "inst_pct": inst_pct,
            "pledged_pct": o.promoter_pledged_pct if o else None,
            "opp_score": sc.opportunity_score if sc else None,
            "regime": sc.regime if sc else "",
            "n_events_30d": ev.get("n_events", 0),
            "max_mat_30d": ev.get("max_mat", 0.0),
            "avg_sent_30d": ev.get("avg_sent", 0.0),
        })
    return pd.DataFrame(records)


def _compute_category_scores(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Compute cross-sectional 0..100 ranking scores for each horizon and category."""
    r_ret5 = _pct_rank(df["ret_5d"])
    r_ret20 = _pct_rank(df["ret_20d"])
    r_ret60 = _pct_rank(df["ret_60d"])
    r_ret252 = _pct_rank(df["ret_252d"])
    r_mom12 = _pct_rank(df["mom_12_1"])
    r_rvol = _pct_rank(df["rvol_20d"])
    r_sma20 = _pct_rank(df["dist_sma20"])
    r_sma50 = _pct_rank(df["dist_sma50"])
    r_sma200 = _pct_rank(df["dist_sma200"])
    r_low_vol21 = _pct_rank(df["rv_21d"], ascending=False)
    r_low_vol63 = _pct_rank(df["rv_63d"], ascending=False)
    r_dd_deep = _pct_rank(df["drawdown_52w"], ascending=False)  # more negative -> higher rank

    r_pe_low = _pct_rank(df["pe_ratio"].where(pd.to_numeric(df["pe_ratio"], errors="coerce") > 0), ascending=False)
    r_pb_low = _pct_rank(df["pb_ratio"].where(pd.to_numeric(df["pb_ratio"], errors="coerce") > 0), ascending=False)
    r_roe = _pct_rank(df["roe"])
    r_roce = _pct_rank(df["roce"].fillna(df["roe"]))
    r_rev_g = _pct_rank(df["revenue_growth"])
    r_eps_g = _pct_rank(df["earnings_growth"])
    r_margin = _pct_rank(df["profit_margin"])
    r_low_de = _pct_rank(df["debt_equity"], ascending=False)
    r_inst = _pct_rank(df["inst_pct"])
    r_ev = _pct_rank(df["n_events_30d"] * (0.5 + df["max_mat_30d"]))
    r_sent = _pct_rank(df["avg_sent_30d"])
    r_opp = _pct_rank(df["opp_score"])

    return {
        # Horizons
        "horizon:5d": 0.35 * r_rvol + 0.30 * r_sma20 + 0.20 * r_ret5 + 0.15 * r_low_vol21,
        "horizon:20d": 0.35 * r_ret20 + 0.25 * r_sma50 + 0.20 * r_rvol + 0.20 * r_opp,
        "horizon:60d": 0.30 * r_ret60 + 0.25 * r_mom12 + 0.25 * r_roe + 0.20 * r_pe_low,
        "horizon:252d": 0.30 * r_mom12 + 0.25 * r_roce + 0.20 * r_rev_g + 0.15 * r_low_vol63 + 0.10 * r_low_de,
        # Thematic Categories
        "category:undervalued": 0.40 * r_pe_low + 0.30 * r_pb_low + 0.20 * r_roe + 0.10 * r_low_de,
        "category:growth": 0.40 * r_rev_g + 0.35 * r_eps_g + 0.25 * r_roe,
        "category:momentum": 0.30 * r_ret20 + 0.30 * r_ret60 + 0.25 * r_mom12 + 0.15 * r_sma200,
        "category:institutional_accumulation": 0.45 * r_inst + 0.30 * r_rvol + 0.25 * r_ret20,
        "category:event_driven": 0.50 * r_ev + 0.25 * r_sent + 0.25 * r_rvol,
        "category:turnaround": 0.35 * r_dd_deep + 0.35 * r_ret20 + 0.30 * r_rev_g,
        "category:compounders": 0.35 * r_roce + 0.25 * r_margin + 0.20 * r_low_de + 0.20 * r_ret252,
        "category:contrarian": 0.45 * r_dd_deep + 0.35 * r_pe_low + 0.20 * r_roe,
    }


def rank_market(
    market: str,
    *,
    persist: bool = True,
    top_n: int = 100,
    refresh_panel: bool = False,
) -> dict[str, Any]:
    """Evaluate all eligible securities in ``market`` across horizons & categories."""
    mkt = "IN" if market.upper() in {"IN", "INDIA"} else "US"
    if refresh_panel or not pit_store.panel_path(mkt).exists():
        pit_store.materialize_price_features(mkt)

    latest = pit_store.query_latest_features(mkt)
    if latest.empty:
        return {"market": mkt, "error": "no price features available", "n_universe": 0}

    df = _enrich_cross_section(mkt, latest)
    if df.empty:
        return {"market": mkt, "error": "no active securities matched", "n_universe": 0}

    # Basic liquidity/quality eligibility gate
    min_dv = 250_000.0 if mkt == "IN" else 100_000.0
    eligible = df[(df["close"] > 0) & (df["dollar_vol_20d"].fillna(min_dv) >= min_dv)].copy()
    if len(eligible) < 20:
        eligible = df[df["close"] > 0].copy()

    scores = _compute_category_scores(eligible)
    as_of = date.today()
    rankings_summary: dict[str, list[dict[str, Any]]] = {}
    persisted_total = 0

    for key, ser in scores.items():
        kind_prefix, sub = key.split(":", 1)
        task_name = f"rank_{kind_prefix}" if kind_prefix == "horizon" else f"cat_{sub}"
        horizon = sub if kind_prefix == "horizon" else "20d"

        work = eligible[["symbol", "sector", "close", "ret_5d", "ret_20d", "ret_60d", "ret_252d",
                         "pe_ratio", "roe", "roce", "inst_pct", "opp_score", "regime"]].copy()
        work["rank_score"] = ser.round(2)
        work = work.sort_values("rank_score", ascending=False).head(top_n).reset_index(drop=True)

        picks: list[dict[str, Any]] = []
        for idx, r in work.iterrows():
            picks.append({
                "rank": int(idx) + 1,
                "symbol": str(r["symbol"]),
                "score": float(r["rank_score"]),
                "p_outperform": round(float(r["rank_score"]) / 100.0, 4),
                "regime": str(r["regime"] or ""),
                "sector": r["sector"],
                "close": round(float(r["close"]), 2),
                "ret_20d": round(float(r["ret_20d"]), 4) if pd.notna(r["ret_20d"]) else None,
            })
        rankings_summary[key] = picks

        if persist and picks:
            res = contracts.snapshot_rankings(
                {
                    "market": mkt,
                    "task": task_name,
                    "horizon": horizon,
                    "regime": str(work["regime"].dropna().iloc[0]) if work["regime"].dropna().any() else "",
                    "recommendations": picks,
                    "ensemble": {"members": ["cross_sectional_v1"], "n_scored": len(eligible)},
                },
                as_of=as_of,
            )
            persisted_total += int(res.get("snapshotted") or 0)

    return {
        "market": mkt,
        "as_of": str(as_of),
        "n_universe": int(len(df)),
        "n_eligible": int(len(eligible)),
        "categories": list(scores.keys()),
        "persisted_rows": persisted_total,
        "top_preview": {k: v[:5] for k, v in rankings_summary.items()},
    }


def benchmark_rankers(
    market: str,
    *,
    horizon: str = "20d",
    max_symbols: int = 120,
    n_splits: int = 3,
    model_names: list[str] | None = None,
    persist_runs: bool = True,
) -> dict[str, Any]:
    """Benchmark Learning-to-Rank (lgbm_rank) & classical ML models OOF on PIT features."""
    mkt = "IN" if market.upper() in {"IN", "INDIA"} else "US"
    panel = pit_store.query_panel(mkt)
    if panel.empty:
        return {"market": mkt, "error": "empty PIT panel"}

    target_col = f"fwd_ret_{horizon}"
    if target_col not in panel.columns:
        return {"market": mkt, "error": f"unsupported horizon {horizon!r}"}

    # Keep top liquid symbols so benchmark stays fast & representative on 16GB CPU
    liq = panel.groupby("symbol")["dollar_vol_20d"].median().nlargest(max_symbols).index
    sub = panel[panel["symbol"].isin(liq)].dropna(subset=[target_col]).copy()
    sub = sub.sort_values(["date", "symbol"]).reset_index(drop=True)
    if len(sub) < 600:
        return {"market": mkt, "error": "insufficient rows for walk-forward"}

    feats = [c for c in RANKING_FEATURE_COLS if c in sub.columns]
    dates = sorted(sub["date"].unique())
    n_dates = len(dates)
    if n_dates < 60:
        return {"market": mkt, "error": "insufficient distinct dates"}

    # Anchored chronological walk-forward folds in date space
    min_train_d = max(40, n_dates // 2)
    step_d = max(10, (n_dates - min_train_d) // max(n_splits, 1))
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        tr_end = min_train_d + k * step_d
        te_end = min(n_dates, tr_end + step_d) if k < n_splits - 1 else n_dates
        if tr_end >= te_end:
            break
        purge_idx = max(0, tr_end - 22)  # purge overlapping forward label tail
        tr_dates = set(dates[:purge_idx])
        te_dates = set(dates[tr_end:te_end])
        tr_mask = sub["date"].isin(tr_dates).values
        te_mask = sub["date"].isin(te_dates).values
        if tr_mask.sum() >= 200 and te_mask.sum() >= 50:
            folds.append((tr_mask, te_mask))

    if not folds:
        return {"market": mkt, "error": "no valid chronological folds"}

    candidates = model_names or [
        "ridge_reg", "elastic_net", "lasso_reg", "numpy_ridge",
        "hgb_reg", "lgbm_reg", "lgbm_rank",
    ]
    contracts.register_features()

    X_all = sub[feats].astype(float)
    y_all = sub[target_col].astype(float).values
    results: list[dict[str, Any]] = []

    for mname in candidates:
        try:
            spec = zoo.get_model(mname)
        except Exception as exc:  # noqa: BLE001
            results.append({"model": mname, "error": str(exc)[:120]})
            continue

        oof_rows: list[pd.DataFrame] = []
        for tr_mask, te_mask in folds:
            X_tr = X_all.loc[tr_mask].copy()
            X_te = X_all.loc[te_mask].copy()
            med = X_tr.median().fillna(0.0)
            X_tr = X_tr.fillna(med).replace([np.inf, -np.inf], 0.0)
            X_te = X_te.fillna(med).replace([np.inf, -np.inf], 0.0)
            y_tr = y_all[tr_mask]

            try:
                est = spec["factory"]()
                if mname == "lgbm_rank":
                    # Decile integer relevance labels per date + group sizes for LGBMRanker
                    tr_sub = sub.loc[tr_mask, ["date"]].copy()
                    tr_sub["y"] = y_tr
                    rel = tr_sub.groupby("date")["y"].rank(pct=True)
                    y_rel = np.clip((rel * 9).fillna(0).astype(int).values, 0, 9)
                    groups = tr_sub.groupby("date", sort=False).size().tolist()
                    est.fit(X_tr.values, y_rel, group=groups)
                else:
                    est.fit(X_tr.values, y_tr)
                preds = np.asarray(est.predict(X_te.values), dtype=float)
            except Exception:  # noqa: BLE001
                continue

            oof_rows.append(pd.DataFrame({
                "date": sub.loc[te_mask, "date"].values,
                "symbol": sub.loc[te_mask, "symbol"].values,
                "score": preds,
                "ret": y_all[te_mask],
            }))

        if not oof_rows:
            continue
        oof_df = pd.concat(oof_rows, ignore_index=True)
        ic_s = rankeval.daily_rank_ic(oof_df, method="spearman")
        ndcg = rankeval.ndcg_at_k(oof_df, k=10)
        prec = rankeval.precision_at_k(oof_df, k=10, q=0.8)
        mae = float(np.mean(np.abs(oof_df["score"] - oof_df["ret"])))
        metrics = {
            "rank_ic_mean": round(float(ic_s.mean()), 4) if len(ic_s) else None,
            "rank_ic_ir": round(float(ic_s.mean() / ic_s.std()), 3) if len(ic_s) > 1 and ic_s.std() > 0 else None,
            "ndcg_10": ndcg.get("ndcg"),
            "precision_10": prec.get("precision"),
            "mae": round(mae, 5),
            "n_oof_rows": int(len(oof_df)),
            "n_dates": int(len(ic_s)),
        }
        results.append({"model": mname, "family": spec.get("family", ""), **metrics})

        if persist_runs:
            contracts.record_run(
                model_name=mname,
                task="cross_sectional_ranking",
                kind=spec.get("kind", "ranking"),
                horizon=horizon,
                features=feats,
                universe=f"{mkt}_top{max_symbols}",
                benchmark="^NSEI" if mkt == "IN" else "SPY",
                metrics=metrics,
                notes=f"chrono_wf n_splits={len(folds)} via pit_store",
            )

    results.sort(key=lambda r: (r.get("rank_ic_mean") or -9.0), reverse=True)
    return {
        "market": mkt,
        "horizon": horizon,
        "n_symbols": int(sub["symbol"].nunique()),
        "n_rows": int(len(sub)),
        "folds": len(folds),
        "leaderboard": results,
    }


__all__ = [
    "HORIZON_MAP",
    "CATEGORIES",
    "rank_market",
    "benchmark_rankers",
]
