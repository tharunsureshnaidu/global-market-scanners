"""APEX CLI.

    python -m apex init-db
    python -m apex run                      # scheduler, all workers
    python -m apex worker <name> [--once]  # single worker
    python -m apex api                      # FastAPI dashboard/API
    python -m apex status                   # worker heartbeats + health
    python -m apex score AAPL -m us         # ad-hoc opportunity score
    python -m apex predict                  # emit today's predictions
    python -m apex eval                     # resolve due predictions
    python -m apex regime                   # current regime IN/US
    python -m apex llm-bench                # Ollama model benchmark
    python -m apex universe sync            # force universe sync now
"""

from __future__ import annotations

import sys
from typing import Optional

import click

from apex.logging import configure_logging


@click.group()
@click.option("--log-level", default="INFO", show_default=True)
@click.option("--log-json", is_flag=True)
@click.pass_context
def cli(ctx, log_level: str, log_json: bool) -> None:
    """APEX — dual-market market intelligence engine."""
    configure_logging(log_level, log_json)
    ctx.ensure_object(dict)


@cli.command("init-db")
def init_db_cmd() -> None:
    """Create database schema (bootstrap; Alembic for evolution)."""
    from apex.db import init_db

    init_db()
    click.echo("schema created")


@cli.command("run")
@click.option("--workers", default="", help="Comma-separated subset; empty=all")
@click.option("--tick", type=int, default=None, help="Scheduler tick seconds")
def run_cmd(workers: str, tick: int | None) -> None:
    """Start the scheduler with all (or selected) workers."""
    from apex.config import SETTINGS
    from apex.db import init_db
    from apex.scheduler import (
        Scheduler,
        acquire_scheduler_lock,
        build_default_workers,
        release_scheduler_lock,
        scheduler_lock_pid,
    )

    init_db()
    if not acquire_scheduler_lock():
        click.echo(
            f"scheduler already running (pid {scheduler_lock_pid()}); exiting"
        )
        return
    all_workers = build_default_workers()
    if workers:
        wanted = {w.strip() for w in workers.split(",") if w.strip()}
        all_workers = [w for w in all_workers if w.name in wanted]
    sched = Scheduler(all_workers, tick_seconds=tick or SETTINGS.worker_tick_seconds)
    click.echo(f"scheduler running: {[w.name for w in all_workers]}")
    try:
        sched.run_forever()
    except KeyboardInterrupt:
        sched.stop()
    finally:
        release_scheduler_lock()


@cli.command("worker")
@click.argument("name")
@click.option("--once", is_flag=True, help="Run once and exit (default: loop)")
def worker_cmd(name: str, once: bool) -> None:
    """Run a single worker."""
    from apex.workers.registry import get

    w = get(name)
    if once:
        w.run_once()
        click.echo(f"{name}: done")
        return
    w.start()
    try:
        while True:
            import time

            time.sleep(3600)
    except KeyboardInterrupt:
        w.stop()


@cli.command("workers")
def workers_cmd() -> None:
    """List registered workers and schedules."""
    from apex.workers.registry import WORKERS

    for name, cls in sorted(WORKERS.items()):
        inst = cls()
        click.echo(f"{name:24s} {inst.schedule.kind:10s} {inst.description}")


@cli.command("status")
def status_cmd() -> None:
    """Show worker heartbeats + health report."""
    import json

    from apex.workers.health import health_report

    click.echo(json.dumps(health_report(), indent=2, default=str))


@cli.command("score")
@click.argument("symbol")
@click.option("-m", "--market", type=click.Choice(["us", "india", "IN", "US"]),
              default="us")
def score_cmd(symbol: str, market: str) -> None:
    """Ad-hoc opportunity score for one ticker."""
    from sqlalchemy import select

    from apex.analysis import fundamentals as fund_mod
    from apex.analysis import prices as price_store
    from apex.analysis import regime as regime_mod
    from apex.analysis import scoring as scoring_mod
    from apex.analysis import technical as tech
    from apex.db import SessionLocal
    from apex.models import Security

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    with SessionLocal() as s:
        sec = s.execute(
            select(Security).where(Security.symbol == sym)
            .where(Security.country == country)
        ).scalar_one_or_none()
        if sec is None:
            # try yfinance ref
            sec = s.execute(
                select(Security).where(
                    Security.provider_refs["yfinance"].as_string()
                    == (f"{sym}.NS" if country == "IN" else sym)
                )
            ).scalar_one_or_none()
    if sec is None:
        click.echo(f"security not found: {sym} ({country}) — run universe sync")
        sys.exit(2)

    yf_sym = sec.yf_symbol
    df = price_store.load(country, yf_sym)
    if len(df) < 60:
        df = price_store.fetch_yf(yf_sym, period="1y")
    sig = tech.latest_signal(df) if len(df) >= 60 else None
    fund = fund_mod.latest_snapshot(sec.security_id)
    try:
        regime = regime_mod.current_regime(country)["regime"].value
    except Exception:  # noqa: BLE001
        regime = None
    res = scoring_mod.score_security(fund=fund, sig=sig, regime=regime)
    click.echo(f"{sec.symbol} ({country}) score={res['opportunity_score']} "
               f"state={res['state']}")
    for k, v in res["components"].items():
        click.echo(f"  {k:22s} {v:6.2f}")
    if res["missing_info"]:
        click.echo(f"  missing: {', '.join(res['missing_info'])}")


@cli.command("predict")
def predict_cmd() -> None:
    """Emit today's predictions from latest scores."""
    from apex.workers.predictions import PredictionWorker

    PredictionWorker().run_once()
    click.echo("predictions emitted")


@cli.command("eval")
def eval_cmd() -> None:
    """Resolve due predictions + show ledger metrics."""
    import json

    from apex.predictions.ledger import ledger_metrics, resolve_due

    res = resolve_due()
    click.echo(f"resolved: {res}")
    click.echo(json.dumps(ledger_metrics(), indent=2, default=str))


@cli.command("regime")
def regime_cmd() -> None:
    """Show current market regime for IN and US."""
    from apex.analysis import regime as regime_mod

    for mkt in ("IN", "US"):
        try:
            r = regime_mod.current_regime(mkt)
            click.echo(f"{mkt}: {r['regime'].value} "
                       f"(conf {r['confidence']:.2f}) {r['metrics']}")
        except Exception as exc:  # noqa: BLE001
            click.echo(f"{mkt}: error {exc}")


@cli.command("llm-bench")
@click.option("--models", default="", help="Comma-separated model names")
def llm_bench_cmd(models: str) -> None:
    """Benchmark local Ollama models (RAM/CPU/tokens-per-sec)."""
    import json

    from apex.ai.ollama import benchmark

    ms = [m.strip() for m in models.split(",") if m.strip()] or None
    click.echo(json.dumps(benchmark(ms), indent=2))


@cli.command("universe")
@click.argument("action", type=click.Choice(["sync"]))
def universe_cmd(action: str) -> None:
    """Force-run the universe worker now."""
    from apex.workers.universe import UniverseWorker

    UniverseWorker().run_once()
    click.echo("universe sync done")


@cli.command("eval-models")
@click.option("--models", default="", help="Comma-separated Ollama models")
@click.option("--limit", type=int, default=0, help="Max dataset examples")
def eval_models_cmd(models: str, limit: int) -> None:
    """Benchmark Ollama models on the frozen labeled eval dataset."""
    import json

    from apex.ai.evaluate import run as eval_run

    ms = [m.strip() for m in models.split(",") if m.strip()] or None
    click.echo(json.dumps(eval_run(models=ms, limit=limit or None),
                          indent=2, default=str))


@cli.command("backtest")
@click.option("--rule", default="mom_12_1",
              type=click.Choice(["mom_12_1", "sma200", "buy_hold",
                                 "zscore_mr", "bollinger_mr", "rsi_rev",
                                 "voladj_mom", "tsmom", "donchian",
                                 "dual_mom"]))
@click.option("-m", "--market", default="US")
@click.option("--limit", type=int, default=50)
@click.option("--horizon", type=int, default=21)
@click.option("--cost-bps", type=float, default=None,
              help="Per-side cost in bps; omit for market-specific "
                   "schedule (IN ~12bps, US ~0.5bps)")
def backtest_cmd(rule: str, market: str, limit: int, horizon: int,
                 cost_bps: float | None) -> None:
    """Point-in-time backtest of a built-in rule over stored prices."""
    import json

    from apex.analysis import backtest as bt

    fns = {
        "mom_12_1": bt.mom_12_1_signal(),
        "sma200": bt.sma200_trend,
        "buy_hold": bt.buy_and_hold_baseline(),
        "zscore_mr": bt.zscore_mr_signal(),
        "bollinger_mr": bt.bollinger_mr_signal(),
        "rsi_rev": bt.rsi_reversion_signal(),
        "voladj_mom": bt.vol_adj_momentum_signal(),
        "tsmom": bt.tsmom_signal(),
        "donchian": bt.donchian_breakout_signal(),
        "dual_mom": bt.dual_momentum_signal(),
    }
    res = bt.evaluate_universe(market.upper(), fns[rule], limit=limit,
                               horizon=horizon, cost_bps=cost_bps,
                               bench_symbol="SPY" if market.upper() == "US"
                               else "^NSEI")
    from apex.research.experiments import record_experiment

    record_experiment(
        hypothesis=f"{rule} produces positive net excess returns vs benchmark",
        subject=f"backtest:{rule} {market.upper()}",
        params={"limit": limit, "horizon": horizon, "cost_bps": cost_bps,
                "min_history": 252},
        variants_tried=1,
        method="pit_walkforward_next_open",
        benchmark="SPY" if market.upper() == "US" else "^NSEI",
        cost_assumptions={"cost_bps_per_side": cost_bps},
        results=res.metrics,
        conclusion=("recorded — see metrics; n may be too small for any gate"),
        gate="RESEARCH_ONLY",
    )
    res.trades = res.trades[:10]  # keep CLI output bounded; full list in memory
    click.echo(json.dumps(
        {"rule": res.rule_name, "market": res.market,
         "params": res.params, "metrics": res.metrics,
         "sample_trades": [t.__dict__ for t in res.trades]},
        indent=2, default=str))


@cli.command("factors")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
def factors_cmd(symbol: str, market: str) -> None:
    """Piotroski F-score + Greenblatt ROC/EY for one ticker (yfinance)."""
    import json

    import yfinance as yf

    from apex.analysis import factors

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    yf_sym = f"{sym}.NS" if country == "IN" else sym
    out = factors.fetch_factors_yf(yf_sym)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("valuation")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
@click.option("--model", default="all",
              type=click.Choice(["all", "dcf", "graham", "altman", "beneish", "ddm"]))
@click.option("--wacc", type=float, default=0.09)
@click.option("--growth", type=float, default=0.08)
@click.option("--terminal-growth", type=float, default=0.025)
def valuation_cmd(symbol: str, market: str, model: str, wacc: float,
                  growth: float, terminal_growth: float) -> None:
    """Run valuation/forensic models for one ticker (yfinance data)."""
    import json

    import yfinance as yf

    from apex.analysis import factors as fac  # noqa: F401
    from apex.analysis import fundamentals as fund_mod
    from apex.analysis import valuation as val

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    yf_sym = f"{sym}.NS" if country == "IN" else sym
    t = yf.Ticker(yf_sym)
    info = t.info or {}
    out: dict = {"symbol": yf_sym}

    def shift(df):
        """Drop the most-recent column -> prior-year frame."""
        return df.iloc[:, 1:] if df is not None and df.shape[1] > 1 else df

    inc, bal, cf = t.financials, t.balance_sheet, t.cashflow
    snap = fund_mod.extract_metrics(info) if info else {}

    if model in {"all", "graham"}:
        out["graham_defensive"] = val.graham_defensive(snap)
    if model in {"all", "altman"}:
        def cell(df, *names):
            if df is None or df.empty:
                return None
            idx = df.index.astype(str).str.lower()
            for n in names:
                hits = df.index[idx.str.contains(n.lower(), regex=False)]
                if len(hits):
                    try:
                        v = float(df.loc[hits[0]].iloc[0])
                        return v if v == v else None
                    except Exception:
                        return None
            return None
        mve = (info.get("marketCap") or 0)
        shares = info.get("sharesOutstanding") or snap.get("shares_outstanding")
        out["altman_z"] = val.altman_z(
            working_capital=(
                (cell(bal, "Total Current Assets") or 0)
                - (cell(bal, "Total Current Liabilities") or 0)
                if cell(bal, "Total Current Assets") is not None else None),
            total_assets=cell(bal, "Total Assets"),
            retained_earnings=cell(bal, "Retained Earnings"),
            ebit=cell(inc, "Operating Income", "EBIT"),
            market_cap_equity=mve or None,
            total_liabilities=cell(bal, "Total Liabilities Net Minority Interest",
                                   "Total Liabilities"),
            revenue=cell(inc, "Total Revenue", "Revenue"),
        )
    if model in {"all", "beneish"}:
        out["beneish_m"] = val.beneish_m(inc, shift(inc), bal, shift(bal),
                                         cf, shift(cf))
    if model in {"all", "dcf"}:
        fcf = snap.get("fcf")
        shares = snap.get("shares_outstanding")
        net_debt = ((snap.get("total_debt") or 0) - (snap.get("total_cash") or 0))
        out["dcf_fcff"] = val.dcf_fcff(
            fcf_ttm=fcf, growth_5y=growth, wacc=wacc,
            terminal_growth=terminal_growth, net_debt=net_debt,
            shares_out=shares,
        )
    if model in {"all", "ddm"}:
        div = info.get("dividendYield") or snap.get("dividend_yield")
        # dividendYield is a yield, not DPS — use trailing annual dividend if
        # present, else skip with note
        dps = info.get("trailingAnnualDividendRate")
        out["gordon_ddm"] = (val.gordon_ddm(dps, growth=0.05,
                                            required_return=wacc)
                             if dps else {"skipped": "no dividend data"})
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("screens")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
@click.option("--live", is_flag=True, help="Fetch fresh yfinance info")
def screens_cmd(symbol: str, market: str, live: bool) -> None:
    """Lynch classification + GARP screen + quality score for one ticker."""
    import json

    from sqlalchemy import select

    from apex.analysis import fundamentals as fund_mod
    from apex.analysis import screens as scr
    from apex.db import SessionLocal
    from apex.models import Security

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    metrics = None
    if live:
        import yfinance as yf
        yf_sym = f"{sym}.NS" if country == "IN" else sym
        metrics = fund_mod.extract_metrics(yf.Ticker(yf_sym).info or {})
    else:
        with SessionLocal() as s:
            sec = s.execute(
                select(Security).where(Security.symbol == sym)
                .where(Security.country == country)
            ).scalar_one_or_none()
        if sec is not None:
            snap = fund_mod.latest_snapshot(sec.security_id)
            metrics = {k: v for k, v in (snap or {}).items()
                       if k != "flags"}
    if metrics is None:
        click.echo(json.dumps({"error": "no fundamentals — pass --live or "
                               "run a fundamentals snapshot worker"}))
        sys.exit(2)
    click.echo(json.dumps({
        "symbol": sym, "market": country,
        "lynch": scr.lynch_classify(metrics),
        "garp": scr.garp_screen(metrics),
        "quality": scr.quality_score(metrics),
    }, indent=2, default=str))


@cli.command("risk")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
@click.option("--bench", default="", help="Benchmark symbol (default SPY/^NSEI)")
@click.option("--period", default="1y")
def risk_cmd(symbol: str, market: str, bench: str, period: str) -> None:
    """Beta/alpha, VaR/CVaR, performance metrics from stored prices."""
    import json

    from apex.analysis import prices as price_store
    from apex.analysis import risk as risk_mod

    country = "US" if market.lower() in {"us", "usa"} else "IN"
    sym = symbol.strip().upper()
    df = price_store.load(country, sym)
    if df.empty or len(df) < 60:
        df = price_store.fetch_yf(f"{sym}.NS" if country == "IN" else sym,
                                  period=period)
    if df.empty:
        click.echo(json.dumps({"error": f"no price data for {sym}"}))
        sys.exit(2)
    rets = risk_mod.daily_returns(df["close"].values)
    bench_sym = bench or ("SPY" if country == "US" else "^NSEI")
    bdf = price_store.load(country, bench_sym)
    if bdf.empty:
        bdf = price_store.fetch_yf(bench_sym, period=period)
    out = {"symbol": sym, "market": country, "n_bars": len(df),
           "benchmark": bench_sym}
    out["performance"] = risk_mod.performance(rets)
    out["var_cvar_95"] = risk_mod.var_cvar(rets, 0.95)
    if not bdf.empty:
        brets = risk_mod.daily_returns(bdf["close"].values)
        n = min(len(rets), len(brets))
        out["beta_alpha"] = risk_mod.beta_alpha(rets[-n:], brets[-n:])
        out["performance"]["benchmark"] = risk_mod.performance(
            brets[-n:])
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("portfolio")
@click.option("-m", "--market", default="US")
@click.option("--symbols", default="", help="Comma-separated; default: top scored")
@click.option("--limit", type=int, default=20)
def portfolio_cmd(market: str, symbols: str, limit: int) -> None:
    """Compare weightings (equal/cap/inv-vol/min-var) on stored prices."""
    import json

    import pandas as pd

    from apex.analysis import portfolio as pf
    from apex.analysis import prices as price_store
    from apex.analysis import risk as risk_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    if symbols:
        syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    else:
        from pathlib import Path
        root = price_store.SETTINGS.price_dir / country
        syms = sorted(p.stem for p in root.glob("*.parquet"))[:limit] \
            if root.exists() else []
    if len(syms) < 2:
        click.echo(json.dumps({"error": "need >=2 symbols with price data"}))
        sys.exit(2)
    frames = {}
    for sym in syms:
        df = price_store.load(country, sym)
        if not df.empty:
            frames[sym] = df.set_index("date")["close"]
    px = pd.DataFrame(frames).sort_index()
    rets = px.pct_change().dropna(how="all")
    caps = {}
    try:
        from sqlalchemy import select
        from apex.db import SessionLocal
        from apex.models import Security
        with SessionLocal() as s:
            for sym in syms:
                sec = s.execute(select(Security).where(
                    Security.symbol == sym,
                    Security.country == country)).scalar_one_or_none()
                if sec is not None:
                    from apex.analysis import fundamentals as fm
                    snap = fm.latest_snapshot(sec.security_id) or {}
                    if snap.get("market_cap"):
                        caps[sym] = snap["market_cap"]
    except Exception:  # noqa: BLE001
        pass
    out = pf.compare_weightings(syms, rets, caps=caps or None)
    out["market"] = country
    out["symbols"] = syms
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("portfolio-build")
@click.option("-m", "--market", default="US")
@click.option("--horizon", default="20d")
@click.option("--top-n", type=int, default=10)
@click.option("--scheme", default="risk_parity",
              type=click.Choice(["equal_weight", "market_cap_weight",
                                 "inverse_vol", "min_variance",
                                 "risk_parity", "vol_target_10",
                                 "max_diversification"]))
@click.option("--sector-cap", type=float, default=0.30,
              help="Max count fraction per sector (0=off)")
@click.option("--min-dollar-vol", type=float, default=None,
              help="Liquidity floor on 20d median dollar volume")
@click.option("--no-persist", is_flag=True)
def portfolio_build_cmd(market: str, horizon: str, top_n: int,
                        scheme: str, sector_cap: float,
                        min_dollar_vol: float, no_persist: bool) -> None:
    """§20 — hypothetical portfolio from latest decide() UP rankings.

    Selects top-N UP names with a sector cap, prices the weighting
    schemes on stored bars, reports exposure/concentration/turnover/
    benchmark-relative stats, and appends a PortfolioSimulation row.
    """
    import json

    from apex.analysis import portfolio_build as pb

    out = pb.build_portfolio(
        market, horizon=horizon, top_n=top_n, scheme=scheme,
        sector_cap=sector_cap or None, min_dollar_vol=min_dollar_vol,
        persist=not no_persist)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("size")
@click.option("-m", "--market", default="US")
@click.option("--symbols", default="",
              help="Comma-separated; default: first stored symbols")
@click.option("--limit", type=int, default=10)
@click.option("--equity", type=float, default=100_000.0)
@click.option("--top", type=int, default=10)
@click.option("--stop", type=float, default=0.05,
              help="Stop-loss fraction for fixed_risk (0 disables)")
def size_cmd(market: str, symbols: str, limit: int, equity: float,
             top: int, stop: float) -> None:
    """Compare position-sizing rules over stored OHLCV bars."""
    import json

    from apex.analysis import prices as price_store
    from apex.analysis import sizing as sz

    country = "IN" if market.lower() in {"india", "in"} else "US"
    if symbols:
        syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    else:
        root = price_store.SETTINGS.price_dir / country
        syms = sorted(p.stem for p in root.glob("*.parquet"))[:limit] \
            if root.exists() else []
    bars = {}
    for sym in syms:
        df = price_store.load(country, sym)
        if len(df) >= 60:
            bars[sym] = df
    if not bars:
        click.echo(json.dumps({"error": "no symbols with >=60 bars"}))
        sys.exit(2)
    out = sz.compare_sizing(bars, equity=equity, top=top,
                            stop_loss=stop if stop > 0 else None)
    out["market"] = country
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("event-study")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
@click.option("--pre", type=int, default=5)
@click.option("--post", type=int, default=10)
def event_study_cmd(symbol: str, market: str, pre: int, post: int) -> None:
    """Market-adjusted event study over stored events for one ticker."""
    import json

    from sqlalchemy import select

    from apex.analysis import event_study as es
    from apex.analysis import prices as price_store
    from apex.db import SessionLocal
    from apex.models import Event, EventSecurity, Security

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    with SessionLocal() as s:
        sec = s.execute(select(Security).where(Security.symbol == sym)
                        .where(Security.country == country)
                        ).scalar_one_or_none()
        if sec is None:
            click.echo(json.dumps({"error": f"security not found: {sym}"}))
            sys.exit(2)
        rows = s.execute(
            select(Event)
            .join(EventSecurity, Event.event_id == EventSecurity.event_id)
            .where(EventSecurity.security_id == sec.security_id)
            .where(Event.published_at.isnot(None))
            .order_by(Event.published_at.desc()).limit(50)
        ).scalars().all()
    if not rows:
        click.echo(json.dumps({"error": "no events with published_at"}))
        sys.exit(2)
    df = price_store.load(country, sec.yf_symbol or sym)
    if df.empty:
        df = price_store.fetch_yf(sec.yf_symbol or sym, period="2y")
    bench_sym = "SPY" if country == "US" else "^NSEI"
    bdf = price_store.load(country, bench_sym)
    if bdf.empty:
        bdf = price_store.fetch_yf(bench_sym, period="2y")
    events = [{"published_at": ev.published_at, "headline": ev.headline,
               "direction": ev.direction} for ev in rows]
    out = es.event_study(df, bdf, events, pre=pre, post=post)
    out["symbol"] = sym
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("factor-xsec")
@click.option("-m", "--market", default="US")
@click.option("--limit", type=int, default=30)
@click.option("--horizon", type=int, default=21)
def factor_xsec_cmd(market: str, limit: int, horizon: int) -> None:
    """Cross-sectional factor IC over the stored price universe."""
    import json

    import pandas as pd

    from apex.analysis import factor_research as fr
    from apex.analysis import prices as price_store
    from apex.analysis import risk as risk_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    root = price_store.SETTINGS.price_dir / country
    if not root.exists():
        click.echo(json.dumps({"error": "no price store for market"}))
        sys.exit(2)
    syms = sorted(p.stem for p in root.glob("*.parquet"))[:limit]
    frames = {}
    for sym in syms:
        df = price_store.load(country, sym)
        if len(df) > 300:
            frames[sym] = df.set_index("date")["close"]
    if len(frames) < 10:
        click.echo(json.dumps({"error": "need >=10 symbols with >300 bars",
                               "have": len(frames)}))
        sys.exit(2)
    px = pd.DataFrame(frames).sort_index()
    rets = px.pct_change()
    formation = [rets.index[-63], rets.index[-42], rets.index[-21]]
    # price-based factors only (fundamentals PIT panel is future work)
    panels = {}
    for i, fd in enumerate(formation):
        pos = rets.index.get_loc(fd)
        win = rets.iloc[pos - 63:pos + 1]
        mom = (1 + win.iloc[:-21]).prod() - 1
        vol = win.std()
        panels.setdefault("momentum", []).append(mom)
        panels.setdefault("low_vol", []).append(-vol)
        panels.setdefault("reversal", []).append(
            -((1 + win.iloc[-21:]).prod() - 1))
    factor_by_date = {
        k: pd.DataFrame(v, index=formation) for k, v in panels.items()}
    out = fr.ic_series(rets, factor_by_date, horizon=horizon, step=21)
    out["market"] = country
    out["n_symbols"] = len(frames)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("report")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
@click.option("--live", is_flag=True, help="Include live valuation models")
def report_cmd(symbol: str, market: str, live: bool) -> None:
    """17-section evidence-based company research report."""
    import json

    from sqlalchemy import select

    from apex.db import SessionLocal
    from apex.models import Security
    from apex.research import company_report

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    with SessionLocal() as s:
        sec = s.execute(select(Security).where(Security.symbol == sym)
                        .where(Security.country == country)
                        ).scalar_one_or_none()
    if sec is None:
        click.echo(json.dumps({"error": f"security not found: {sym} ({country})"}))
        sys.exit(2)
    out = company_report.build_report(sec.security_id, include_live=live)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("ml-models")
def ml_models_cmd() -> None:
    """ML capability map + evaluation registry contents."""
    import json

    from apex.ml import evaluate as ml

    click.echo(json.dumps({
        "capabilities": ml.available_estimators(),
        "registry": ml.list_registry(limit=20),
    }, indent=2, default=str))


@cli.command("forensics")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
def forensics_cmd(symbol: str, market: str) -> None:
    """Forensic accounting ratios (Sloan accruals, FCF conversion,
    receivables/inventory vs revenue, leverage) for one ticker."""
    import json

    import yfinance as yf

    from apex.analysis import forensics as fore
    from apex.analysis import fundamentals as fund_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    yf_sym = f"{sym}.NS" if country == "IN" else sym
    t = yf.Ticker(yf_sym)
    info = t.info or {}
    snap = fund_mod.extract_metrics(info) if info else {}
    out = fore.forensic_report(t.income_stmt, t.balance_sheet,
                               t.cashflow,
                               ebitda=snap.get("ebitda"))
    out["symbol"] = yf_sym
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("pairs")
@click.argument("symbol_a")
@click.argument("symbol_b")
@click.option("-m", "--market", default="us")
@click.option("--period", default="2y")
@click.option("--window", type=int, default=60)
@click.option("--backtest", is_flag=True,
              help="Also run the two-leg z-score backtest")
@click.option("--entry-z", type=float, default=2.0)
@click.option("--exit-z", type=float, default=0.5)
def pairs_cmd(symbol_a: str, symbol_b: str, market: str,
              period: str, window: int, backtest: bool,
              entry_z: float, exit_z: float) -> None:
    """Pairs-trading diagnostics: hedge ratio, spread z-score,
    mean-reversion half-life. --backtest adds the two-leg engine."""
    import json

    import yfinance as yf

    from apex.analysis import pairs as pair_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    suffix = ".NS" if country == "IN" else ""
    a = yf.Ticker(symbol_a.strip().upper() + suffix)
    b = yf.Ticker(symbol_b.strip().upper() + suffix)
    ca = a.history(period=period)["Close"]
    cb = b.history(period=period)["Close"]
    out = pair_mod.pairs_diagnostics(ca, cb, window=window)
    out["symbols"] = [symbol_a.upper(), symbol_b.upper()]
    out["market"] = country
    if backtest:
        out["backtest"] = pair_mod.pairs_backtest(
            ca, cb, entry_z=entry_z, exit_z=exit_z)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("stress")
@click.argument("symbols")
@click.option("-m", "--market", default="us")
@click.option("--period", default="2y")
@click.option("--horizon", type=int, default=126)
@click.option("--sims", type=int, default=2000)
@click.option("--shock", default="",
              help="Comma-separated SYMBOL:PCT shocks, e.g. AAPL:-0.2,MSFT:-0.1")
def stress_cmd(symbols: str, market: str, period: str, horizon: int,
               sims: int, shock: str) -> None:
    """Portfolio stress: historical worst windows + block-bootstrap
    Monte Carlo + optional instantaneous shock scenario."""
    import json

    import numpy as np
    import pandas as pd
    import yfinance as yf

    from apex.analysis import stress as stress_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    suffix = ".NS" if country == "IN" else ""
    syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    closes = {}
    for sym in syms:
        df = yf.Ticker(sym + suffix).history(period=period)
        if not df.empty:
            closes[sym] = df["Close"]
    if len(closes) < 1:
        click.echo(json.dumps({"error": "no price data"}))
        sys.exit(2)
    px = pd.DataFrame(closes).sort_index()
    rets = px.pct_change()
    weights = {s: 1.0 / len(closes) for s in closes.columns}
    port_rets = rets[list(closes.columns)].mul(
        pd.Series(weights)).sum(axis=1).dropna().values
    out = {
        "historical_stress": stress_mod.historical_stress(
            rets, weights, window=20, n_scenarios=5),
        "monte_carlo": stress_mod.monte_carlo(
            port_rets, horizon_days=horizon, n_sims=sims),
    }
    if shock:
        shocks = {}
        for part in shock.split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                shocks[k.strip().upper()] = float(v)
        out["scenario_shock"] = stress_mod.scenario_shock(weights, shocks)
    out["symbols"] = syms
    out["weights"] = weights
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("validate")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
@click.option("--period", default="5y")
@click.option("--trials", type=int, default=1,
              help="Number of strategy variants tried (for DSR)")
def validate_cmd(symbol: str, market: str, period: str,
                 trials: int) -> None:
    """Statistical validation of a return stream: deflated Sharpe,
    bootstrap CI, multiple-testing context."""
    import json

    import numpy as np
    import yfinance as yf

    from apex.analysis import validation as val

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    yf_sym = f"{sym}.NS" if country == "IN" else sym
    df = yf.Ticker(yf_sym).history(period=period)
    if df.empty or len(df) < 60:
        click.echo(json.dumps({"error": "insufficient price history"}))
        sys.exit(2)
    rets = df["Close"].pct_change().dropna().values
    out = {
        "symbol": yf_sym,
        "deflated_sharpe": val.deflated_sharpe(rets, n_trials=trials),
        "bootstrap_mean": val.bootstrap_ci(rets, stat="mean", n_boot=1000),
        "bootstrap_sharpe": val.bootstrap_ci(rets, stat="sharpe",
                                             n_boot=1000),
    }
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("magic")
@click.option("-m", "--market", default="US")
@click.option("--limit", type=int, default=40,
              help="Max symbols to fetch (each costs ~3 yfinance calls)")
@click.option("--symbols", default="",
              help="Comma-separated tickers; default = stored price universe")
@click.option("--top-frac", type=float, default=0.2)
@click.option("--progress", is_flag=True)
def magic_cmd(market: str, limit: int, symbols: str, top_frac: float,
              progress: bool) -> None:
    """Magic Formula (Greenblatt ROC+EY) screen over a bounded universe."""
    import json

    from apex.analysis import magic_formula as mf
    from apex.analysis import prices as price_store

    country = "IN" if market.lower() in {"india", "in"} else "US"
    if symbols.strip():
        syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    else:
        root = price_store.SETTINGS.price_dir / country
        syms = sorted(p.stem for p in root.glob("*.parquet")) \
            if root.exists() else []
        # stored stems for IN are already .NS-suffixed; keep as-is
    if not syms:
        click.echo(json.dumps({"error": "empty universe — pass --symbols "
                                       "or populate data/prices/<mkt>/"}))
        sys.exit(2)
    syms = syms[:limit]
    if progress:
        click.echo(f"screening {len(syms)} {country} symbols…", err=True)
    out = mf.screen_universe(syms, market=country, top_frac=top_frac,
                             progress=progress)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("pit-panel")
@click.option("--as-of", default="",
              help="YYYY-MM-DD; default = today")
@click.option("--country", default="", help="US or IN; default = all")
@click.option("--coverage", is_flag=True,
              help="Show snapshot-history coverage instead of a panel")
def pit_panel_cmd(as_of: str, country: str, coverage: bool) -> None:
    """Point-in-time fundamentals panel from snapshot history."""
    import json
    from datetime import date as _date

    from apex.analysis import pit_panel as pp
    from apex.db import SessionLocal

    with SessionLocal() as s:
        if coverage:
            out = pp.coverage_report(s, country=country or None)
        else:
            d = _date.fromisoformat(as_of) if as_of else _date.today()
            panel = pp.panel_asof(s, d, country=country or None)
            out = {"as_of": d.isoformat(), "n_symbols": len(panel),
                   "symbols": sorted(panel)[:200],
                   "sample": {k: panel[k] for k in sorted(panel)[:5]},
                   "coverage": pp.coverage_report(s, country=country or None)}
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("search")
@click.argument("query")
@click.option("--limit", type=int, default=8)
def search_cmd(query: str, limit: int) -> None:
    """Keyword search across methodology resources, documents, news."""
    import json

    from apex.research import search as search_mod

    out = search_mod.search(query, limit=limit)
    click.echo(json.dumps(out, indent=2, default=str))


def _maybe_flatten(ds: dict, sequence: str) -> dict:
    """Apply datasets.flatten_sequences when --sequence 'L:f1,f2,...'."""
    if not sequence:
        return ds
    try:
        left, feats = sequence.split(":", 1)
        seq_len = int(left.strip())
        feat_list = [f.strip() for f in feats.split(",") if f.strip()]
    except ValueError:
        return {"error": "--sequence must be 'seq_len:feat1,feat2,...'"}
    from apex.ml import datasets as ds_mod
    return ds_mod.flatten_sequences(ds, seq_len=seq_len,
                                    seq_features=feat_list)


@cli.command("zoo-status")
def zoo_status_cmd() -> None:
    """Model-zoo capability map: runnable vs stubbed per family."""
    import json

    from apex.ml import zoo

    click.echo(json.dumps(zoo.zoo_status(), indent=2))


@cli.command("zoo-train")
@click.argument("model")
@click.option("-m", "--market", default="US")
@click.option("--task", default="C_outperform",
              help="A_rank|B_return|C_outperform|D_downside|E_trend|F_event")
@click.option("--horizon", default="20d")
@click.option("--limit", type=int, default=40)
@click.option("--symbols", default="")
@click.option("--sequence", default="",
              help="e.g. '10:ret_1d,rv_21d,rvol_20d,dist_sma50,mom_12_1' "
                   "— flatten to lag-major seq for LSTM/seq models")
def zoo_train_cmd(model: str, market: str, task: str, horizon: str,
                  limit: int, symbols: str, sequence: str) -> None:
    """Build a dataset and train+eval one zoo model end-to-end."""
    import json

    from apex.ml import datasets as ds_mod
    from apex.ml import zoo

    syms = [s.strip().upper() for s in symbols.split(",") if s.strip()] \
        or None
    ds = ds_mod.build_dataset(market, task, horizon=horizon, symbols=syms,
                              limit=limit)
    if "error" in ds:
        click.echo(json.dumps(ds))
        sys.exit(2)
    ds = _maybe_flatten(ds, sequence)
    if "error" in ds:
        click.echo(json.dumps(ds))
        sys.exit(2)
    click.echo(f"dataset: {ds['n_rows']} rows × {len(ds['feature_names'])} "
               f"features, {ds['n_symbols']} symbols, task={ds['task']}",
               err=True)
    out = zoo.train_eval(model, ds)
    out["dataset_meta"] = ds["meta"]
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("zoo-compare")
@click.option("-m", "--market", default="US")
@click.option("--task", default="C_outperform")
@click.option("--horizon", default="20d")
@click.option("--models", default="",
              help="Comma-separated zoo names; default: runnable classifiers")
@click.option("--limit", type=int, default=40)
def zoo_compare_cmd(market: str, task: str, horizon: str, models: str,
                    limit: int) -> None:
    """Train a set of zoo models on one dataset and rank them."""
    import json

    from apex.ml import datasets as ds_mod
    from apex.ml import zoo

    if models:
        names = [m.strip() for m in models.split(",") if m.strip()]
    else:
        st = zoo.zoo_status()
        names = [n for n in st["families"]["tree"]["runnable"]
                 if n.endswith("_clf")] + \
                [n for n in st["families"]["classical"]["runnable"]
                 if n.endswith(("logistic", "svc_clf"))]
    ds = ds_mod.build_dataset(market, task, horizon=horizon, limit=limit)
    if "error" in ds:
        click.echo(json.dumps(ds))
        sys.exit(2)
    click.echo(f"dataset: {ds['n_rows']} rows, task={ds['task']}, "
               f"models={len(names)}", err=True)
    results = []
    for name in names:
        try:
            r = zoo.train_eval(name, ds)
            r["model"] = name
            results.append(r)
            click.echo(f"  {name}: done", err=True)
        except Exception as exc:  # noqa: BLE001
            results.append({"model": name, "error": str(exc)[:200]})
            click.echo(f"  {name}: FAILED {exc}", err=True)
    ranking = zoo.compare([r for r in results if "test" in r],
                          metric=None)
    click.echo(json.dumps({
        "task": ds["task"], "market": ds["market"],
        "horizon": ds["horizon"], "n_rows": ds["n_rows"],
        "ranking": ranking,
        "errors": [r for r in results if "error" in r],
    }, indent=2, default=str))


@cli.command("zoo-registry")
@click.option("--status", default="")
def zoo_registry_cmd(status: str) -> None:
    """List model_registry lifecycle rows (candidate/shadow/prod/retired)."""
    import json

    from apex.ml import zoo

    click.echo(json.dumps(zoo.registry_rows(status or None), indent=2,
                          default=str))


@cli.command("wf-eval")
@click.argument("model")
@click.option("-m", "--market", default="US")
@click.option("--task", default="C_outperform")
@click.option("--horizon", default="20d")
@click.option("--splitter", default="walk_forward",
              type=click.Choice(["walk_forward", "rolling", "purged_cv"]))
@click.option("--train", type=int, default=500)
@click.option("--test", type=int, default=120)
@click.option("--splits", type=int, default=5)
@click.option("--limit", type=int, default=40)
@click.option("--sequence", default="",
              help="e.g. '10:ret_1d,rv_21d,rvol_20d,dist_sma50,mom_12_1'")
def wf_eval_cmd(model: str, market: str, task: str, horizon: str,
                splitter: str, train: int, test: int, splits: int,
                limit: int, sequence: str) -> None:
    """Walk-forward / purged-CV evaluation of one zoo model."""
    import json

    from apex.ml import datasets as ds_mod
    from apex.ml import walkforward as wf_mod

    ds = ds_mod.build_dataset(market, task, horizon=horizon, limit=limit)
    if "error" in ds:
        click.echo(json.dumps(ds))
        sys.exit(2)
    ds = _maybe_flatten(ds, sequence)
    if "error" in ds:
        click.echo(json.dumps(ds))
        sys.exit(2)
    out = wf_mod.evaluate_wf_factory(
        model, ds, splitter=splitter, train_size=train, test_size=test,
        n_splits=splits, embargo=20, label_span=20)
    out["dataset"] = {"task": ds["task"], "n_rows": ds["n_rows"],
                      "n_symbols": ds["n_symbols"]}
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("ensemble-eval")
@click.option("-m", "--market", default="US")
@click.option("--task", default="C_outperform")
@click.option("--horizon", default="20d")
@click.option("--models", default="hgb_clf,rf_clf,lgbm_clf,et_clf")
@click.option("--limit", type=int, default=40)
def ensemble_eval_cmd(market: str, task: str, horizon: str, models: str,
                      limit: int) -> None:
    """Walk-forward eval of an ensemble vs its member models."""
    import json

    import numpy as np
    import pandas as pd

    from apex.ml import datasets as ds_mod
    from apex.ml import ensemble as ens_mod
    from apex.ml import zoo

    names = [m.strip() for m in models.split(",") if m.strip()]
    ds = ds_mod.build_dataset(market, task, horizon=horizon, limit=limit)
    if "error" in ds:
        click.echo(json.dumps(ds))
        sys.exit(2)
    X, y, feats = zoo._xy_arrays(ds)
    Xdf = ds["X"]
    if "date" in Xdf.columns:
        order = np.argsort(pd.to_datetime(Xdf["date"]).values,
                           kind="stable")
        X, y = X[order], y[order]
    kind = "classification" if "binary" in str(
        ds.get("meta", {}).get("label_kind", "")) or task != "B_return" \
        else "regression"
    out = ens_mod.evaluate_ensemble(names, X, y, kind=kind,
                                    train_size=500, test_size=120,
                                    n_splits=4)
    out["dataset"] = {"task": ds["task"], "n_rows": ds["n_rows"]}
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("recommend")
@click.option("-m", "--market", default="US")
@click.option("--task", default="C_outperform")
@click.option("--horizon", default="20d")
@click.option("--top", type=int, default=20)
@click.option("--limit", type=int, default=60)
@click.option("--models", default="")
def recommend_cmd(market: str, task: str, horizon: str, top: int,
                  limit: int, models: str) -> None:
    """Ranked, explained, invalidation-aware recommendations."""
    import json

    from apex.research import recommender

    names = [m.strip() for m in models.split(",") if m.strip()] or None
    out = recommender.recommend_market(
        market, task=task, horizon=horizon, top_n=top, limit=limit,
        models=names)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("alpha-search")
@click.option("-m", "--market", default="US")
@click.option("--tasks", default="C_outperform",
              help="Comma-separated task keys")
@click.option("--horizons", default="20d")
@click.option("--blocks", default="all,momentum")
@click.option("--models", default="")
@click.option("--limit", type=int, default=40)
@click.option("--max-evals", type=int, default=24)
@click.option("--no-wf", is_flag=True, help="Skip walk-forward confirm")
def alpha_search_cmd(market: str, tasks: str, horizons: str, blocks: str,
                     models: str, limit: int, max_evals: int,
                     no_wf: bool) -> None:
    """Bounded automated alpha discovery across zoo × features × tasks."""
    import json

    from apex.ml import alphasearch

    out = alphasearch.alpha_search(
        market,
        tasks=tuple(t.strip() for t in tasks.split(",") if t.strip()),
        horizons=tuple(h.strip() for h in horizons.split(",") if h.strip()),
        feature_blocks=tuple(b.strip() for b in blocks.split(",")
                             if b.strip()),
        models=[m.strip() for m in models.split(",") if m.strip()] or None,
        limit=limit, max_evals=max_evals, wf_confirm=not no_wf)
    click.echo(json.dumps(out, indent=2, default=str))


def _load_bars(country: str, sym: str):
    """Load OHLCV bars for a symbol; fetch from yfinance if absent."""
    from apex.analysis import prices as price_store

    df = price_store.load(country, sym)
    if df.empty:
        yf = f"{sym}.NS" if country == "IN" else sym
        df = price_store.fetch_yf(yf, period="2y")
    return df


@cli.command("stats-run")
@click.argument("symbol")
@click.option("-m", "--market", default="US")
@click.option("--model", default="arima",
              type=click.Choice(["arima", "sarima", "garch", "egarch",
                                 "kalman", "hmm", "gmm"]))
@click.option("--horizon", type=int, default=20)
@click.option("--window", type=int, default=0, help="0 = all stored")
def stats_run_cmd(symbol: str, market: str, model: str, horizon: int,
                  window: int) -> None:
    """Per-series statistical model (ARIMA/GARCH/Kalman/HMM)."""
    import json

    from apex.ml import statistical

    country = "IN" if market.lower() in {"india", "in"} else "US"
    df = _load_bars(country, symbol)
    if df.empty:
        click.echo(json.dumps({"error": f"no bars for {symbol} ({country})"}))
        sys.exit(2)
    out = statistical.run_series(
        df, model, horizon=horizon, window=window or None)
    out["symbol"] = symbol
    out["market"] = country
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("quantile")
@click.option("-m", "--market", default="US")
@click.option("--horizon", default="20d")
@click.option("--symbol", default="", help="Single symbol, else panel")
@click.option("--limit", type=int, default=40)
@click.option("--qs", default="0.05,0.25,0.5,0.75,0.95")
def quantile_cmd(market: str, horizon: str, symbol: str, limit: int,
                 qs: str) -> None:
    """Quantile return bands — distributional forecasts, not points."""
    import json

    import numpy as np

    from apex.ml import quantile as qmod

    qs_t = tuple(float(q) for q in qs.split(",") if q.strip())
    country = "IN" if market.lower() in {"india", "in"} else "US"
    if symbol:
        out = qmod.predict_symbol_bands(country, symbol,
                                        horizon=horizon, quantiles=qs_t)
    else:
        from apex.ml import datasets as ds_mod
        ds = ds_mod.build_dataset(country, "B_return", horizon=horizon,
                                  limit=limit)
        if "error" in ds:
            click.echo(json.dumps(ds))
            sys.exit(2)
        out = qmod.predict_bands(ds, quantiles=qs_t)
        out["market"] = country
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("decide")
@click.option("-m", "--market", default="US")
@click.option("--horizon", default="20d",
              help="5d|10d|20d|60d|90d|126d|252d")
@click.option("--models", default="",
              help="Comma-separated member models (default: GBM/RF/LGBM/ET)")
@click.option("--limit", type=int, default=40)
@click.option("--n-splits", type=int, default=3)
@click.option("--train-size", type=int, default=500)
@click.option("--test-size", type=int, default=120)
@click.option("--up-p", type=float, default=None,
              help="Calibrated P(outperform) gate for UP")
@click.option("--down-p", type=float, default=None,
              help="P(outperform) <= this leans DOWN")
@click.option("--meta-method", default="logistic",
              type=click.Choice(["logistic", "dma", "bma"]),
              help="Meta-combiner: OOF logistic stack, DMA, or BMA")
@click.option("--external", is_flag=True,
              help="Attach macro/COT/news-attention feature families")
@click.option("--ablation", is_flag=True,
              help="§C leave-one-member-out incremental-value test")
@click.option("--explain", "explain_n", type=int, default=0,
              help="Attach §8 explanations to top-N decided rows "
                   "(0=off; template always on when >0)")
@click.option("--no-llm", is_flag=True,
              help="Template explanations only, skip Ollama")
@click.option("--no-persist", is_flag=True)
def decide_cmd(market: str, horizon: str, models: str, limit: int,
               n_splits: int, train_size: int, test_size: int,
               up_p: float, down_p: float, meta_method: str,
               external: bool, ablation: bool, explain_n: int,
               no_llm: bool, no_persist: bool) -> None:
    """Unified UP/DOWN/NEUTRAL/ABSTAIN decision per security+ horizon.

    The central product: OOF-stacked calibrated probabilities +
    quantile return bands + economic thresholds → one conclusion per
    security, persisted immutably for accountability.
    """
    import json

    from apex.research import decisions

    cfg = decisions.DirectionConfig(horizon=horizon,
                                    meta_method=meta_method)
    if up_p is not None:
        cfg.up_p = up_p
    if down_p is not None:
        cfg.down_p = down_p
    names = [m.strip() for m in models.split(",") if m.strip()] or None
    out = decisions.decide_market(
        market, horizon=horizon, models=names, limit=limit,
        n_splits=n_splits, train_size=train_size, test_size=test_size,
        config=cfg, persist=not no_persist, external=external,
        ablation=ablation)
    if explain_n > 0 and "decisions" in out:
        from apex.research import explain as explain_mod
        out = explain_mod.explain_decisions(
            out, top_n=explain_n, use_llm=not no_llm)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("briefing")
@click.option("-m", "--market", default="IN",
              type=click.Choice(["IN", "US", "India", "india"]))
@click.option("--horizon", default="20d")
@click.option("--limit", type=int, default=40)
@click.option("--from-db", is_flag=True,
              help="Use latest persisted direction_predictions "
                   "(no retraining)")
@click.option("--min-p-up", type=float, default=None)
@click.option("--min-dollar-vol", type=float, default=None)
@click.option("--no-persist", is_flag=True)
def briefing_cmd(market: str, horizon: str, limit: int, from_db: bool,
                 min_p_up: float, min_dollar_vol: float,
                 no_persist: bool) -> None:
    """§9/§10 — daily morning briefing: one pick or NO_RECOMMENDATION.

    Runs decide() (or reads the latest snapshot with --from-db), applies
    every qualification gate, and reports the gate funnel + near-misses.
    A NO_RECOMMENDATION verdict is a valid, persisted outcome.
    """
    import json

    from apex.research import briefing as br

    cfg = br.BriefingConfig(horizon=horizon)
    if min_p_up is not None:
        cfg.min_p_up = min_p_up
    if min_dollar_vol is not None:
        cfg.min_dollar_vol = min_dollar_vol
    out = br.run_morning(market, horizon=horizon, limit=limit,
                         from_db=from_db, persist=not no_persist,
                         cfg=cfg)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("policy-eval")
@click.option("-m", "--market", default="US",
              type=click.Choice(["IN", "US", "India", "india"]))
@click.option("--horizon", default="20d")
@click.option("--limit-days", type=int, default=None)
def policy_eval_cmd(market: str, horizon: str, limit_days) -> None:
    """§11 — replay persisted decide snapshots through the briefing
    gates and score the POLICY vs ungated/baseline picks on realized
    forward returns. Skips unresolved windows honestly."""
    import json

    from apex.research import policy_eval as pe
    out = pe.policy_eval(market, horizon, limit_days=limit_days)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("drift")
@click.option("-m", "--market", default="US")
@click.option("--horizon", default="20d")
@click.option("--recent", type=int, default=3,
              help="Recent eval snapshots in the drift window")
@click.option("--baseline", type=int, default=10,
              help="Prior eval snapshots as baseline")
def drift_cmd(market: str, horizon: str, recent: int,
              baseline: int) -> None:
    """Model drift report — recent direction_evals vs trailing baseline."""
    import json

    from apex.research import drift as drift_mod

    out = drift_mod.drift_report(
        market, horizon, recent_windows=recent,
        baseline_windows=baseline)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("prices-backfill")
@click.option("-m", "--market", default="US",
              type=click.Choice(["US", "IN", "ALL"]))
@click.option("--period", default="10y",
              help="yfinance period for the deep refetch")
@click.option("--min-bars", type=int, default=1000,
              help="Skip symbols already having this many bars")
@click.option("--limit", type=int, default=0,
              help="Max symbols to process (0 = all)")
@click.option("--from-universe", is_flag=True,
              help="Enumerate Security table (adds missing symbols); "
                   "default only deepens existing parquet files")
@click.option("--batch-size", type=int, default=0,
              help="If >0, use bulk yf.download batches of this size "
                   "(much faster for large universes)")
@click.option("--sleep", type=float, default=0.5,
              help="Seconds between fetches/batches")
def prices_backfill_cmd(market: str, period: str, min_bars: int,
                        limit: int, from_universe: bool,
                        batch_size: int, sleep: float) -> None:
    """Deepen price history — the audit's #1 data-depth fix.

    Refetches each symbol's full ``--period`` and overwrites the parquet
    (auto_adjust makes vintages inconsistent, so append is unsafe for
    deep history). Existing deep files are skipped.
    """
    import json
    import time

    from apex.analysis import prices as price_store

    markets = ["US", "IN"] if market == "ALL" else [market]
    results = []
    for mkt in markets:
        if from_universe:
            syms = price_store.universe_yf_symbols(
                mkt, limit=limit or None, min_bars=min_bars)
        else:
            syms = price_store.stored_symbols(mkt)
            if min_bars:
                syms = [s for s in syms
                        if len(price_store.load(mkt, s)) < min_bars]
            if limit:
                syms = syms[:limit]
        if batch_size > 0:
            click.echo(f"[{mkt}] batch mode, size={batch_size}")
            r = price_store.backfill_batch(
                mkt, syms, period=period, batch_size=batch_size,
                min_bars=min_bars, sleep=sleep)
            results.append({"market": mkt, **r})
            continue
        click.echo(f"[{mkt}] {len(syms)} symbols to backfill "
                   f"(period={period}, min_bars={min_bars})")
        for i, sym in enumerate(syms, 1):
            try:
                r = price_store.backfill_symbol(
                    mkt, sym, period=period, min_bars=min_bars)
            except Exception as exc:  # noqa: BLE001
                r = {"symbol": sym, "error": str(exc)[:200]}
            results.append({"market": mkt, **r})
            if i % 10 == 0 or i == len(syms):
                click.echo(f"  {i}/{len(syms)} done")
            if sleep:
                time.sleep(sleep)
    ok = sum(1 for r in results if "bars" in r and "error" not in r)
    ok += sum(int(r.get("fetched", 0)) for r in results)
    err = sum(1 for r in results
              if "error" in r and "fetched" not in r)
    err += sum(int(r.get("n_errors", 0)) for r in results)
    skip = sum(1 for r in results if "skipped" in r)
    skip += sum(int(r.get("skipped_deep", 0)) for r in results)
    click.echo(json.dumps(
        {"processed": len(results), "backfilled": ok,
         "skipped": skip, "errors": err,
         "first_errors": [r for r in results if "error" in r][:10]},
        indent=2, default=str))


@cli.command("sec-facts")
@click.argument("symbol")
@click.option("-c", "--cik", default="", help="CIK override")
@click.option("--no-fetch", is_flag=True, help="Cache-only mode")
def sec_facts_cmd(symbol: str, cik: str, no_fetch: bool) -> None:
    """SEC XBRL companyfacts → PIT fundamental snapshots (US only).

    Each snapshot row carries the filing's ``filed`` date — true
    point-in-time fundamentals for backtests, not retrieval-time PIT.
    """
    import json

    from sqlalchemy import select

    from apex.connectors import secfacts
    from apex.db import SessionLocal, init_db
    from apex.models import Security

    init_db()
    country = "US"
    with SessionLocal() as s:
        sec = s.execute(select(Security).where(
            Security.country == country,
            Security.symbol == symbol.upper())).scalar_one_or_none()
        if sec is None:
            click.echo(json.dumps({"error": f"{symbol} not in "
                                   "US security master"}))
            sys.exit(2)
        if cik:
            sec.provider_refs = {**(sec.provider_refs or {}),
                                 "cik": cik}
        out = secfacts.snapshot_cik(s, sec, fetch=not no_fetch)
        s.commit()
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("rank-eval")
@click.option("-m", "--market", default="US")
@click.option("--task", default="A_rank")
@click.option("--horizon", default="20d")
@click.option("--member", default="__ensemble__",
              help="model_name in ensemble_predictions "
                   "('__ensemble__' = combined score)")
def rank_eval_cmd(market: str, task: str, horizon: str,
                  member: str) -> None:
    """Cross-sectional ranking metrics on persisted predictions (§8.7)."""
    import json

    from apex.ml import rankeval

    out = rankeval.eval_ensemble_predictions(
        market, task=task, horizon=horizon, member=member)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("decide-resolve")
@click.option("-m", "--market", default="US")
@click.option("--horizon", default="20d")
@click.option("--as-of", default="", help="YYYY-MM-DD snapshot date")
@click.option("--no-persist", is_flag=True)
def decide_resolve_cmd(market: str, horizon: str, as_of: str,
                       no_persist: bool) -> None:
    """Score persisted direction_predictions vs realized returns."""
    import json
    from datetime import date as _date

    from apex.research import decisions

    as_of_d = None
    if as_of:
        try:
            as_of_d = _date.fromisoformat(as_of)
        except ValueError:
            click.echo(json.dumps({"error": f"bad --as-of {as_of!r}"}))
            sys.exit(2)
    out = decisions.resolve_directions(
        market, horizon=horizon, as_of=as_of_d, persist=not no_persist)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("source-status")
@click.option("--probe", is_flag=True,
              help="Live HTTP probe every reachable source (slow)")
@click.option("--key", default="", help="Probe one source key only")
def source_status_cmd(probe: bool, key: str) -> None:
    """External data source catalogue — status, auth, licence, adapter."""
    import json

    from apex.connectors import sources as src_mod

    if key:
        out = src_mod.probe_source(key)
        click.echo(json.dumps(
            {"source": key, "ok": out.ok, "data": out.data,
             "error": out.error, "meta": out.meta}, indent=2, default=str))
        return
    if probe:
        results = src_mod.probe_all(timeout=12)
        summary = src_mod.source_status()
        ok = sum(1 for v in results.values()
                 if isinstance(v, dict) and v.get("ok"))
        fail = sum(1 for v in results.values()
                   if isinstance(v, dict) and v.get("ok") is False)
        click.echo(json.dumps(
            {"summary": summary, "probe_ok": ok, "probe_fail": fail,
             "results": results}, indent=2, default=str))
    else:
        click.echo(json.dumps(src_mod.source_status(), indent=2,
                              default=str))


@cli.command("alt-fetch")
@click.argument("source")
@click.argument("query", required=False, default="")
@click.option("--market", default="", help="US|IN hint for macro fns")
def alt_fetch_cmd(source: str, query: str, market: str) -> None:
    """Ad-hoc pull from an integrated alt-data connector.

    Sources: gdelt (query=news terms), worldbank (market=US|IN),
    imf (query=indicator code), cftc (query=market name),
    openalex/crossref (query=research terms), secfacts (query=CIK).
    """
    import json

    from apex.connectors import altdata, us as us_conn

    s = source.lower()
    if s == "gdelt":
        out = altdata.gdelt_articles(query or "stock market",
                                     market=market)
    elif s == "worldbank":
        out = altdata.worldbank_macro(market or query or "US")
    elif s == "imf":
        out = altdata.imf_macro_snapshot()
    elif s == "cftc":
        out = altdata.cftc_cot_snapshot([query] if query else None)
    elif s == "openalex":
        out = altdata.openalex_search(query or "asset pricing")
    elif s == "crossref":
        out = altdata.crossref_search(query or "market efficiency")
    elif s == "secfacts":
        out = altdata.edgar_company_facts(query or "0000320193")
    elif s in ("alpha", "tiingo", "eodhd", "twelvedata", "marketstack",
               "findatasets", "nasdaqdl"):
        fn = {"alpha": altdata.alphavantage_quote,
              "tiingo": altdata.tiingo_daily,
              "eodhd": altdata.eodhd_daily,
              "twelvedata": altdata.twelvedata_quote,
              "marketstack": altdata.marketstack_eod,
              "findatasets": altdata.financialdatasets_fundamentals,
              "nasdaqdl": altdata.nasdaq_data_link}[s]
        out = fn(query or "AAPL")
    else:
        out = us_conn.edgar_submissions(query or "0000320193") \
            if s == "secsubs" else None
        if out is None:
            click.echo(json.dumps({"error": f"unknown source {source!r}; "
                                   "see apex source-status"}))
            sys.exit(2)
    click.echo(json.dumps(
        {"ok": out.ok, "source": out.source, "error": out.error,
         "meta": out.meta,
         "data": out.data if not isinstance(out.data, (bytes,))
         else f"<{len(out.data)} bytes>"},
        indent=2, default=str)[:20000])


@cli.command("zoo-importance")
@click.argument("model")
@click.option("-m", "--market", default="US")
@click.option("--task", default="C_outperform")
@click.option("--horizon", default="20d")
@click.option("--limit", type=int, default=40)
@click.option("--repeats", type=int, default=5)
def zoo_importance_cmd(model: str, market: str, task: str, horizon: str,
                       limit: int, repeats: int) -> None:
    """Permutation feature importance for a zoo model on the panel."""
    import json

    import numpy as np
    import pandas as pd

    from apex.ml import datasets as ds_mod
    from apex.ml import importance as imp_mod
    from apex.ml import tasks as task_mod
    from apex.ml import zoo

    ds = ds_mod.build_dataset(market, task, horizon=horizon, limit=limit)
    if "error" in ds:
        click.echo(json.dumps(ds))
        sys.exit(2)
    X, y, feats = zoo._xy_arrays(ds)
    Xdf = ds["X"]
    if "date" in Xdf.columns:
        order = np.argsort(pd.to_datetime(Xdf["date"]).values,
                           kind="stable")
        X, y = X[order], y[order]
    kind = task_mod.TASKS.get(task, {}).get("kind", "binary")
    kind = "classification" if kind in ("binary", "binary+regression") \
        else "regression"
    if kind == "classification" and len(np.unique(y)) > 2:
        y = (y > np.nanmedian(y)).astype(float)
    out = imp_mod.permutation_importance(
        model, X, y, feats, kind=kind, n_repeats=repeats)
    out["dataset"] = {"task": task, "n_rows": ds["n_rows"]}
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("features-registry")
@click.option("--register", is_flag=True, help="Upsert feature_definitions")
def features_registry_cmd(register: bool) -> None:
    """Canonical feature registry — definitions, blocks, versions."""
    import json

    from sqlalchemy import select

    from apex.db import SessionLocal, init_db
    from apex.ml import contracts as _c
    from apex.models import FeatureDefinition

    init_db()
    out = {"version": _c.feature_set_version()}
    if register:
        out["register"] = _c.register_features()
    with SessionLocal() as s:
        rows = s.execute(select(FeatureDefinition).order_by(
            FeatureDefinition.block, FeatureDefinition.name)).scalars().all()
        out["n_defined"] = len(rows)
        out["features"] = [{
            "name": r.name, "block": r.block, "lookback": r.lookback_days,
            "formula": r.formula, "version": r.version}
            for r in rows]
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("model-runs")
@click.option("--model", default="")
@click.option("--limit", type=int, default=50)
def model_runs_cmd(model: str, limit: int) -> None:
    """Experiment log — model_runs table (hyperparams, windows, metrics)."""
    import json

    from sqlalchemy import select

    from apex.db import SessionLocal, init_db
    from apex.models import ModelRun

    init_db()
    q = select(ModelRun).order_by(ModelRun.created_at.desc()).limit(limit)
    if model:
        q = q.where(ModelRun.model_name == model)
    with SessionLocal() as s:
        rows = s.execute(q).scalars().all()
        click.echo(json.dumps([{
            "run_id": r.run_id, "model": r.model_name, "task": r.task,
            "horizon": r.horizon, "seed": r.seed,
            "feature_set": r.feature_set_version,
            "data_version": r.data_version,
            "test": (r.metrics or {}).get("test"),
            "status": r.status, "created_at": str(r.created_at)}
            for r in rows], indent=2, default=str))


@cli.command("alphas")
@click.option("--advance", default="", help="candidate_id to transition")
@click.option("--to", default="", help="target status")
@click.option("--notes", default="")
@click.option("--limit", type=int, default=50)
def alphas_cmd(advance: str, to: str, notes: str, limit: int) -> None:
    """Alpha candidate lifecycle — list or advance FSM state."""
    import json

    from sqlalchemy import select

    from apex.db import SessionLocal, init_db
    from apex.ml import contracts as _c
    from apex.models import AlphaCandidate

    init_db()
    if advance and to:
        out = _c.advance_alpha(advance, to, notes=notes,
                               method="manual")
        click.echo(json.dumps(out, indent=2))
        return
    with SessionLocal() as s:
        rows = s.execute(select(AlphaCandidate).order_by(
            AlphaCandidate.discovered_at.desc()).limit(limit)
        ).scalars().all()
        click.echo(json.dumps([{
            "candidate_id": r.candidate_id, "name": r.name,
            "status": r.status, "source": r.source, "market": r.market,
            "metrics": r.metrics, "updated_at": str(r.updated_at)}
            for r in rows], indent=2, default=str))


@cli.command("alpha-health")
@click.option("-m", "--market", default="")
def alpha_health_cmd(market: str) -> None:
    """§12 alpha health — redundancy, decay, lifecycle analytics."""
    import json

    from apex.research import alpha_health as ah

    click.echo(json.dumps(
        ah.alpha_health(market or None), indent=2, default=str))


@cli.command("foundation-eval")
@click.argument("symbol")
@click.option("-m", "--market", default="US")
@click.option("--model", default="amazon/chronos-t5-small")
@click.option("--horizon", type=int, default=20)
@click.option("--windows", type=int, default=3)
@click.option("--returns", is_flag=True,
              help="Forecast log returns instead of price levels")
def foundation_eval_cmd(symbol: str, market: str, model: str,
                        horizon: int, windows: int, returns: bool) -> None:
    """Foundation-model forecast eval vs naive/drift baselines."""
    import json

    import numpy as np

    from apex.ml import foundation as fmod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    df = _load_bars(country, symbol)
    if df.empty:
        click.echo(json.dumps({"error": f"no bars for {symbol}"}))
        sys.exit(2)
    close = df["close"].astype(float)
    series = np.log(close / close.shift(1)).dropna() if returns \
        else close
    out = fmod.evaluate_foundation(series, prediction_length=horizon,
                                   model_id=model,
                                   n_eval_windows=windows)
    out["symbol"] = symbol
    out["market"] = country
    out["series"] = "log_returns" if returns else "price_level"
    click.echo(json.dumps(out, indent=2, default=str))


@cli.group("evidence")
def evidence_group() -> None:
    """Inspect the evidence plane: events, provenance, investigations."""


@evidence_group.command("symbol")
@click.argument("symbol")
@click.option("-m", "--market", default="IN")
@click.option("--days", type=int, default=90)
@click.option("--limit", type=int, default=25)
def evidence_symbol_cmd(symbol: str, market: str, days: int,
                        limit: int) -> None:
    """Event timeline for one symbol with provenance fields."""
    import json
    from datetime import datetime, timedelta

    from sqlalchemy import select

    from apex.db import SessionLocal
    from apex.models import (Event, EventSecurity, EventType, Security,
                             SourceTier, VerificationStatus)

    country = market.upper()
    since = datetime.utcnow() - timedelta(days=days)
    with SessionLocal() as s:
        sec = s.execute(select(Security).where(
            Security.symbol == symbol.upper(),
            Security.country == country)).scalars().first()
        if sec is None:
            click.echo(json.dumps({"error": f"security not found: "
                                   f"{symbol} ({country})"}))
            sys.exit(2)
        rows = s.execute(
            select(Event)
            .join(EventSecurity,
                  EventSecurity.event_id == Event.event_id)
            .where(EventSecurity.security_id == sec.security_id,
                   (Event.event_date >= since) |
                   (Event.published_at >= since))
            .order_by(Event.event_date.desc().nullslast())
            .limit(limit)).scalars().all()
    out = [{
        "event_id": e.event_id,
        "type": e.event_type.value,
        "headline": e.headline[:200],
        "event_date": str(e.event_date),
        "published_at": str(e.published_at),
        "materiality": round(e.materiality, 3),
        "direction": e.direction,
        "confidence": e.confidence,
        "source_tier": e.source_tier.value,
        "verification": e.verification.value,
        "evidence_kind": (e.evidence or {}).get("kind"),
        "evidence_keys": sorted((e.evidence or {}).keys())[:12],
        "model_version": e.model_version,
    } for e in rows]
    click.echo(json.dumps({
        "symbol": sec.symbol, "market": country, "days": days,
        "n_events": len(out), "events": out,
        "note": "evidence_kind/kind links each event to its source "
                "payload; use `evidence event <id>` for the full record",
    }, indent=2, default=str))


@evidence_group.command("event")
@click.argument("event_id")
def evidence_event_cmd(event_id: str) -> None:
    """Full provenance dump for one event (incl. evidence payloads)."""
    import json

    from sqlalchemy import select

    from apex.db import SessionLocal
    from apex.models import Event, EventSecurity, Security

    with SessionLocal() as s:
        ev = s.get(Event, event_id)
        if ev is None:
            click.echo(json.dumps({"error": "event not found"}))
            sys.exit(2)
        links = s.execute(
            select(Security.symbol, EventSecurity.role)
            .join(EventSecurity,
                  EventSecurity.security_id == Security.security_id)
            .where(EventSecurity.event_id == ev.event_id)).all()
    click.echo(json.dumps({
        "event_id": ev.event_id, "type": ev.event_type.value,
        "country": ev.country, "sector": ev.sector,
        "headline": ev.headline, "summary": ev.summary,
        "event_date": str(ev.event_date),
        "published_at": str(ev.published_at),
        "created_at": str(ev.created_at),
        "confidence": ev.confidence, "materiality": ev.materiality,
        "sentiment": ev.sentiment, "direction": ev.direction,
        "source_tier": ev.source_tier.value,
        "verification": ev.verification.value,
        "model_version": ev.model_version,
        "securities": [{"symbol": sym, "role": role}
                       for sym, role in links],
        "evidence": ev.evidence,
        "contradictory_evidence": ev.contradictory_evidence,
    }, indent=2, default=str))


@evidence_group.command("investigation")
@click.argument("inv_id")
def evidence_inv_cmd(inv_id: str) -> None:
    """Full investigation trail: plan, tasks, findings, evidence."""
    import json

    from apex.orchestrator.orchestrator import get_investigation

    out = get_investigation(inv_id)
    if out is None:
        click.echo(json.dumps({"error": "investigation not found"}))
        sys.exit(2)
    click.echo(json.dumps(out, indent=2, default=str))


@evidence_group.command("summary")
@click.option("-m", "--market", default="IN")
@click.option("--days", type=int, default=7)
def evidence_summary_cmd(market: str, days: int) -> None:
    """Provenance health: event counts by type/tier/verification."""
    import json
    from collections import Counter
    from datetime import datetime, timedelta

    from sqlalchemy import select

    from apex.db import SessionLocal
    from apex.models import Event

    since = datetime.utcnow() - timedelta(days=days)
    with SessionLocal() as s:
        rows = s.execute(select(Event).where(
            (Event.event_date >= since) |
            (Event.published_at >= since),
            Event.country == market.upper()).limit(2000)).scalars().all()
    click.echo(json.dumps({
        "market": market.upper(), "days": days, "n_events": len(rows),
        "by_type": dict(Counter(e.event_type.value for e in rows)
                        .most_common(15)),
        "by_tier": dict(Counter(e.source_tier.value for e in rows)),
        "by_verification": dict(Counter(e.verification.value
                                        for e in rows)),
        "material_events": sum(1 for e in rows
                               if e.materiality >= 0.6),
    }, indent=2, default=str))


@cli.command("investigate")
@click.argument("query")
@click.option("-k", "--kind", default="user",
              type=click.Choice(["company", "market", "event", "anomaly",
                                 "institutional", "user"]))
@click.option("-m", "--market", default="IN")
@click.option("--symbol", default=None,
              help="Skip entity resolution; use this symbol directly")
@click.option("--max-seconds", type=int, default=120)
@click.option("--json", "as_json", is_flag=True,
              help="Emit the full investigation payload as JSON")
def investigate_cmd(query: str, kind: str, market: str, symbol: str | None,
                    max_seconds: int, as_json: bool) -> None:
    """Run a budgeted intelligence investigation (orchestrator)."""
    import json

    from apex.orchestrator.orchestrator import InvestigationBudget, \
        run_investigation

    out = run_investigation(
        kind, query, market=market, symbol=symbol,
        budget=InvestigationBudget(max_seconds=max_seconds))
    if as_json:
        click.echo(json.dumps(out, indent=2, default=str))
        return
    click.echo(f"investigation {out.get('investigation_id')} "
               f"[{out.get('status')}] kind={kind} query={query!r}")
    for f in out.get("findings", []):
        mark = "ok  " if f.get("ok") else "FAIL"
        click.echo(f"  [{mark}] {f.get('capability')}: "
                   f"{f.get('summary') or f.get('error') or ''}")
    click.echo(f"tasks={out.get('n_tasks')} failed={out.get('n_failed')} "
               f"elapsed={out.get('elapsed_s')}s")
    click.echo(f"inspect: python -m apex evidence investigation "
               f"{out.get('investigation_id')}")


@cli.command("event-stats")
@click.option("-m", "--market", default="IN")
@click.option("--horizon", type=int, default=10)
@click.option("--lookback", type=int, default=270)
@click.option("--recompute", is_flag=True,
              help="Recompute stats from stored events + prices first")
def event_stats_cmd(market: str, horizon: int, lookback: int,
                    recompute: bool) -> None:
    """Measured post-event abnormal returns per event type."""
    import json

    from apex.intelligence.event_stats import (compute_market_stats,
                                               latest_stats)

    if recompute:
        r = compute_market_stats(market.upper(), horizon_days=horizon,
                                 lookback_days=lookback)
        click.echo(f"recomputed: {json.dumps(r, default=str)}")
    out = latest_stats(market.upper(), horizon_days=horizon,
                       lookback_days=lookback)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.group("ir")
def ir_group() -> None:
    """Manage IR/newsroom source registry (per-company feeds/pages)."""


@ir_group.command("list")
@click.option("-m", "--market", default=None)
@click.option("--all", "show_all", is_flag=True,
              help="Include disabled sources")
def ir_list_cmd(market: str | None, show_all: bool) -> None:
    """List registered IR/newsroom sources."""
    import json

    from apex.intelligence.ir import list_sources

    rows = list_sources(market=market, enabled_only=not show_all)
    click.echo(json.dumps(rows, indent=2, default=str))


@ir_group.command("add")
@click.argument("symbol")
@click.argument("url")
@click.option("-m", "--market", default="IN")
@click.option("--kind", default="html", type=click.Choice(["html", "rss"]))
@click.option("--name", default="")
def ir_add_cmd(symbol: str, url: str, market: str, kind: str,
               name: str) -> None:
    """Register a company IR page or RSS feed for crawling."""
    import json

    from apex.intelligence.ir import register_source

    click.echo(json.dumps(
        register_source(symbol, url, market=market, kind=kind,
                        name=name), indent=2, default=str))


@ir_group.command("crawl")
@click.option("-m", "--market", default=None)
def ir_crawl_cmd(market: str | None) -> None:
    """Poll all enabled IR sources now (same as the ir_pages worker)."""
    import json

    from apex.intelligence.ir import crawl_sources

    click.echo(json.dumps(crawl_sources(market=market),
                          indent=2, default=str))


@ir_group.command("toggle")
@click.argument("source_id")
@click.option("--off", "disable", is_flag=True, help="Disable instead")
def ir_toggle_cmd(source_id: str, disable: bool) -> None:
    """Enable or disable an IR source by source_id."""
    from apex.intelligence.ir import set_enabled

    ok = set_enabled(source_id, not disable)
    click.echo("ok" if ok else "source not found")
    if not ok:
        sys.exit(2)


@cli.command("ablation")
@click.option("-m", "--market", default="IN")
@click.option("--horizon", default="20d")
@click.option("--limit", type=int, default=5000)
def ablation_cmd(market: str, horizon: str, limit: int) -> None:
    """P2e: does event_context correlate with better resolved outcomes?

    Segments direction_predictions by attached event context and
    reports an explicit gate-readiness verdict — evidence only."""
    import json

    from apex.research.ablation import run_event_ablation

    click.echo(json.dumps(run_event_ablation(market, horizon=horizon,
                                             limit=limit),
                          indent=2, default=str))


@cli.command("verdict")
@click.argument("symbol", required=False)
@click.option("-m", "--market", default="IN")
@click.option("--horizon", default="swing",
              type=click.Choice(["swing", "medium", "long"]))
@click.option("--latest", is_flag=True,
              help="show latest persisted verdict instead of re-assessing")
@click.option("--summary", is_flag=True,
              help="verdict distribution across recent assessments")
def verdict_cmd(symbol: str, market: str, horizon: str,
                latest: bool, summary: bool) -> None:
    """Collective investment verdict — multi-domain evidence synthesis.

    Research classification only (STRONG_BUY_CANDIDATE … NO_RECOMMENDATION),
    never a trading instruction. --summary ignores SYMBOL."""
    import json

    from apex.research import verdict as vmod

    if summary or not symbol:
        if not summary:
            click.echo("usage: apex verdict SYMBOL [-m IN] "
                       "[--horizon swing|medium|long] | "
                       "apex verdict --summary")
            return
        click.echo(json.dumps(vmod.verdict_summary(market),
                              indent=2, default=str))
        return
    if latest:
        out = vmod.latest_verdict(symbol, market, horizon=horizon)
        if out is None:
            click.echo(f"no persisted verdict for {symbol} "
                       f"({horizon}) — run without --latest to assess")
            return
    else:
        out = vmod.assess_security(symbol, market, horizon=horizon,
                                   persist=True)
    # compact console view; full JSON via --json not needed, print all
    click.echo(f"{out['symbol']} [{out['market']}] "
               f"{out['horizon_label']} -> {out['verdict']} "
               f"(conf {out['confidence']:.2f})")
    for name, d in (out.get("domain_assessments") or {}).items():
        click.echo(f"  {name:14s} {d['direction']:9s} "
                   f"conf={d['confidence']:.2f} score={d.get('score')}")
    for c in out.get("conflicts") or []:
        click.echo(f"  CONFLICT {c['pair']}: {c['detail']}")
    for r in out.get("reasons") or []:
        click.echo(f"  - {r}")
    if out.get("missing_info"):
        click.echo(f"  missing: {', '.join(out['missing_info'][:6])}")


@cli.command("api")
@click.option("--host", default="127.0.0.1")
@click.option("--port", type=int, default=8700)
def api_cmd(host: str, port: int) -> None:
    """Serve the APEX API + dashboard."""
    import uvicorn

    uvicorn.run("apex.api.main:app", host=host, port=port, reload=False)


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
