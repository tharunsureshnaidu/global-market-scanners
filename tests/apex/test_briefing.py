"""Tests for research.briefing — qualification gates + NO_RECOMMENDATION."""
from __future__ import annotations

import os
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

import pytest  # noqa: E402

from apex.research import briefing as br  # noqa: E402


def _row(sym="AAA", **kw):
    base = {
        "symbol": sym, "direction": "UP", "p_up": 0.7, "p_down": 0.3,
        "p_neutral": 0.1, "p_outperform": 0.66, "p_underperform": 0.34,
        "expected_return": 0.02, "expected_excess_return": 0.015,
        "expected_volatility": 0.25, "expected_shortfall_q05": -0.05,
        "confidence": 0.6, "uncertainty": 0.1,
        "uncertainty_breakdown": {"aleatoric": 0.1, "epistemic": 0.05,
                                  "data": 0.0},
        "member_spread": 0.1, "n_members": 4, "regime": "bull",
        "data_freshness": {"stale": False, "age_days": 1},
        "supporting_families": ["hgb"], "contradicting_families": [],
        "as_of": "2026-01-02",
    }
    base.update(kw)
    return base


def _payload(rows):
    return {"market": "US", "horizon": "20d", "regime": "bull",
            "decisions": rows, "meta": {"members": ["a", "b"]}}


def test_qualify_row_clean_pass():
    cfg = br.BriefingConfig()
    res = br.qualify_row(_row(), cfg, dollar_vol=1e8)
    assert res["passed"] and res["failures"] == []


def test_qualify_row_each_gate_fails():
    cfg = br.BriefingConfig()
    res = br.qualify_row(_row(direction="DOWN", p_up=0.4, p_outperform=0.4,
                              expected_return=-0.01,
                              data_freshness={"stale": True}),
                         cfg, dollar_vol=1e3)
    gates = {f["gate"] for f in res["failures"]}
    assert {"direction", "data", "probability", "economics",
            "liquidity"} <= gates


def test_briefing_no_recommendation_when_all_fail():
    rows = [_row("AAA", direction="NEUTRAL", p_up=0.5),
            _row("BBB", direction="ABSTAIN", p_up=None)]
    out = br.build_briefing(_payload(rows), market="US",
                            liquidity=False, persist=False)
    assert out["verdict"] == "NO_RECOMMENDATION"
    assert out["recommendation"] is None
    assert out["screened"] == 2
    assert out["gate_funnel"]["direction"]["fail"] == 2
    assert out["near_misses"]  # decided rows reported honestly


def test_briefing_recommendation_picks_best_qualifier():
    rows = [
        _row("AAA", p_up=0.66, uncertainty=0.2),
        _row("BBB", p_up=0.75, uncertainty=0.05),
        _row("CCC", direction="DOWN", p_up=0.3),
    ]
    out = br.build_briefing(_payload(rows), market="US",
                            liquidity=False, persist=False)
    assert out["verdict"] == "RECOMMENDATION"
    # BBB has higher p_up and lower uncertainty -> higher pick score
    assert out["recommendation"]["symbol"] == "BBB"
    assert out["n_qualified"] == 2
    assert out["runner_ups"][0]["symbol"] == "AAA"
    rec = out["recommendation"]
    for k in ("p_up", "expected_return", "expected_volatility",
              "confidence", "uncertainty", "evidence", "model_versions"):
        assert k in rec


def test_briefing_liquidity_gate():
    cfg = br.BriefingConfig(min_dollar_vol=5e7)
    rows = [_row("AAA")]
    out = br.build_briefing(_payload(rows), market="US", cfg=cfg,
                            liquidity=False, persist=False)
    # no dollar_vol supplied -> liquidity gate not evaluated -> passes
    assert out["verdict"] == "RECOMMENDATION"


def test_briefing_persistence_shape():
    rows = [_row("AAA")]
    out = br.build_briefing(_payload(rows), market="US",
                            liquidity=False, persist=False)
    assert "persistence" not in out  # persist=False


def test_briefing_persists_recommendation_snapshot():
    from apex.db import SessionLocal, init_db
    from apex.models import RecommendationSnapshot
    from sqlalchemy import select

    init_db()
    rows = [_row("AAA")]
    out = br.build_briefing(_payload(rows), market="US",
                            liquidity=False, persist=True)
    assert "persistence" in out and "error" not in out["persistence"]
    with SessionLocal() as s:
        snap = s.execute(select(RecommendationSnapshot).where(
            RecommendationSnapshot.task == "morning_briefing",
            RecommendationSnapshot.market == "US")
        ).scalars().first()
    assert snap is not None
    assert snap.payload["briefing"]["verdict"] == "RECOMMENDATION"
    assert snap.payload["briefing"]["recommendation"]["symbol"] == "AAA"


def test_policy_eval_forward_return_and_empty():
    import pandas as pd

    from apex.analysis import prices as price_store
    from apex.research import policy_eval as pe

    idx = pd.bdate_range("2025-01-01", periods=40)
    df = pd.DataFrame({"date": idx,
                       "close": [100 + i for i in range(40)],
                       "volume": [1000] * 40})
    price_store.save("US", "POLTEST", df)
    # entry at bar0=100, exit at bar20=120 -> +20%
    fr = pe._forward_return("US", "POLTEST", "2025-01-01", 20)
    assert fr is not None and abs(fr - 0.20) < 1e-6
    # window beyond data -> honest None
    assert pe._forward_return("US", "POLTEST", "2025-02-20", 20) is None
    assert pe._forward_return("US", "NOSUCHSYM", "2025-01-01", 20) is None


def test_load_universe_frames_ranks_by_dollar_volume():
    import pandas as pd

    from apex.analysis import prices as price_store
    from apex.ml import datasets as dsm

    idx = pd.bdate_range("2025-01-01", periods=310)
    # LIQUID: high price*volume; ILLIQ: same bars, tiny volume;
    # THIN: only 100 bars -> fails min_bars
    base = {"date": idx, "open": 10.0, "high": 10.0, "low": 10.0,
            "close": 10.0}
    price_store.save("US", "LIQUIDX", pd.DataFrame(
        {**base, "volume": 1e6}))
    price_store.save("US", "ILLIQX", pd.DataFrame(
        {**base, "volume": 10}))
    price_store.save("US", "THINX", pd.DataFrame(
        {"date": idx[:100], "open": 1.0, "high": 1.0, "low": 1.0,
         "close": 1.0, "volume": 1e9}).iloc[:100])
    frames = dsm.load_universe_frames(
        "US", symbols=["THINX", "ILLIQX", "LIQUIDX"],
        limit=2, min_bars=300)
    assert list(frames) == ["LIQUIDX", "ILLIQX"]
