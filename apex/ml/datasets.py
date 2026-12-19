"""Dataset assembly — join feature store rows to task labels.

``build_dataset`` is the single entry point the zoo uses:

1. Load OHLCV for a universe from the price store (or caller frames).
2. ``features.build_panel`` → one row per (date, symbol) with features.
3. Build the task label via ``tasks`` builders on the close panel.
4. Merge on (date, symbol); return X/y/groups ready for
   ``evaluate.evaluate_classifier`` / regressors.

Leakage contract: features at bar t use data ≤ t; labels measure
returns *after* t. The time-split in the harness then trains on earlier
rows and tests on later ones — combined, this is a causal pipeline.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from apex.analysis import prices as price_store
from apex.ml import features as feat_mod
from apex.ml import tasks as task_mod


def load_universe_frames(
    market: str,
    symbols: list[str] | None = None,
    *,
    limit: int = 60,
    min_bars: int = 300,
) -> dict[str, pd.DataFrame]:
    """Load stored OHLCV frames for a market universe.

    Default universe = parquet stems in ``data/prices/<MKT>/`` — the
    symbols the workers actually track. ``min_bars`` drops thin histories.
    """
    country = "IN" if market.lower() in {"india", "in"} else "US"
    if symbols is None:
        root = price_store.SETTINGS.price_dir / country
        stems = sorted(p.stem for p in root.glob("*.parquet")) \
            if root.exists() else []
    else:
        stems = list(symbols)
    # rank candidates by tradability — median dollar volume over the
    # last 60 bars — then keep the top ``limit``. Alphabetical-first
    # selection filled the universe with illiquid small-caps that fail
    # min_bars and starve the panel.
    scored: list[tuple[float, str, pd.DataFrame]] = []
    for sym in stems:
        df = price_store.load(country, sym)
        if len(df) < min_bars:
            continue
        try:
            dv = float((df["close"].astype(float)
                        * df["volume"].astype(float))
                       .tail(60).median())
        except Exception:  # noqa: BLE001
            dv = 0.0
        scored.append((dv if np.isfinite(dv) else 0.0, sym, df))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return {sym: df for _, sym, df in scored[:limit]}


def close_panel(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide close-price panel (dates × symbols) from OHLCV frames."""
    cols = {}
    for sym, df in frames.items():
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None) \
            .dt.normalize()
        cols[sym] = d.set_index("date")["close"]
    return pd.DataFrame(cols).sort_index()


def benchmark_series(market: str,
                     index: pd.DatetimeIndex) -> pd.Series | None:
    """Benchmark close aligned to ``index`` — ^NSEI for IN, SPY for US."""
    country = "IN" if market.lower() in {"india", "in"} else "US"
    bench = "^NSEI" if country == "IN" else "SPY"
    df = price_store.load(country, bench)
    if df.empty:
        df = price_store.fetch_yf(bench, period="5y")
    if df.empty:
        return None
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None).dt.normalize()
    s = d.set_index("date")["close"]
    return s.reindex(index)


def build_dataset(
    market: str,
    task: str = "C_outperform",
    *,
    horizon: str = "20d",
    symbols: list[str] | None = None,
    limit: int = 60,
    min_bars: int = 200,
    feature_subset: list[str] | None = None,
    fund_by_symbol: dict[str, dict[str, Any]] | None = None,
    event_dates: dict[str, list[str]] | None = None,
    external: bool = False,
    external_opts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble ``{X, y, feature_names, meta}`` for one prediction task.

    ``task`` keys come from ``tasks.TASKS`` (A_rank, B_return,
    C_outperform, D_downside, E_trend, F_event). For D_downside returns
    two label series under ``y``/``y_shortfall``.
    """
    frames = load_universe_frames(market, symbols, limit=limit,
                                  min_bars=min_bars)
    if len(frames) < 5:
        return {"error": f"need >=5 symbols with >={min_bars} bars, "
                         f"have {len(frames)}"}
    panel_close = close_panel(frames)
    bench = benchmark_series(market, panel_close.index)

    # features
    feat_panel = feat_mod.build_panel(
        frames, fund_by_symbol=fund_by_symbol)
    feat_panel["date"] = pd.to_datetime(feat_panel["date"])

    # labels
    tkey = task if task in task_mod.TASKS else task.upper()
    labels: dict[str, pd.Series] = {}
    extra: dict[str, Any] = {}
    if tkey == "A_rank":
        if bench is None:
            return {"error": "no benchmark series for task A"}
        labels["y"] = task_mod.task_a_rank(panel_close, bench, horizon)
    elif tkey == "B_return":
        labels["y"] = task_mod.task_b_return(panel_close, horizon)
    elif tkey == "C_outperform":
        if bench is None:
            return {"error": "no benchmark series for task C"}
        labels["y"] = task_mod.task_c_outperform(panel_close, bench,
                                                 horizon)
    elif tkey == "D_downside":
        dd = task_mod.task_d_downside(panel_close, horizon)
        labels["y"] = dd["p_neg"]
        labels["y_shortfall"] = dd["shortfall"]
    elif tkey == "E_trend":
        labels["y"] = task_mod.task_e_trend(panel_close)
    elif tkey == "F_event":
        if not event_dates:
            return {"error": "task F needs event_dates={sym: [dates]}"}
        labels["y"] = task_mod.task_f_event(panel_close, event_dates)
    else:
        return {"error": f"unknown task {task!r}; choices: "
                         f"{sorted(task_mod.TASKS)}"}

    # merge features + labels on (date, symbol)
    feat_idx = feat_panel.set_index(["date", "symbol"])
    cols = feature_subset or [c for c in feat_mod.ALL_FEATURES
                              if c in feat_idx.columns]
    all_features = feat_idx[cols]
    latest_date = panel_close.index.max()
    latest = all_features.loc[all_features.index.get_level_values("date") == latest_date]
    latest = latest.loc[latest.notna().mean(axis=1) >= 0.5]
    X = all_features
    y = labels["y"]
    common = X.index.intersection(y.index)
    X, y = X.loc[common], y.loc[common]
    # drop rows with undefined labels (e.g. forward horizon past data end)
    # and rows where >50% of features are NaN
    valid_y = y.notna()
    X, y = X.loc[valid_y], y.loc[valid_y]
    keep = X.notna().mean(axis=1) >= 0.5
    X, y = X.loc[keep], y.loc[keep]
    if X.empty:
        return {"error": "no complete training labels and feature rows"}

    # Attach external inputs to both the training panel and the unlabeled
    # inference rows using their own feature dates, then reuse training medians.
    ext_cols: list[str] = []
    if external:
        from apex.ml import external as ext_mod

        features = pd.concat([X, latest[~latest.index.isin(X.index)]])
        attached = ext_mod.attach_external(
            features.reset_index(), market, **(external_opts or {}))
        ext_cols = [c for c in ext_mod.EXTERNAL_FEATURES if c in attached.columns]
        joined = attached.set_index(["date", "symbol"])
        X = joined.loc[X.index]
        latest = joined.loc[latest.index]
    X = X.astype(float).replace([np.inf, -np.inf], np.nan)
    fill = X.median().fillna(0.0)
    X = X.fillna(fill)
    latest = latest.reindex(columns=X.columns).astype(float)
    latest = latest.replace([np.inf, -np.inf], np.nan).fillna(fill)
    label_dates = pd.Series(panel_close.index, index=panel_close.index)
    label_ends = label_dates.shift(-task_mod._hz(horizon)) if tkey in {
        "A_rank", "B_return", "C_outperform", "D_downside"
    } else None

    out: dict[str, Any] = {
        "task": tkey, "market": market.upper(),
        "horizon": horizon if tkey != "E_trend" else "20d",
        "n_rows": int(len(X)), "n_symbols": int(X.index.get_level_values(
            "symbol").nunique()),
        "feature_names": list(X.columns),
        "date_range": [str(X.index.get_level_values("date").min().date()),
                       str(X.index.get_level_values("date").max().date())],
        "X": X.reset_index(), "y": y.reset_index(), "X_latest": latest.reset_index(),
        "meta": {"universe_size": len(frames),
                 "benchmark": "^NSEI" if market.upper() == "IN" else "SPY",
                 "label_kind": task_mod.TASKS.get(
                     tkey, {}).get("kind", "unknown")},
    }
    if label_ends is not None:
        out["label_end"] = label_ends.reindex(X.index.get_level_values("date")).to_numpy()
    if "y_shortfall" in labels:
        ys = labels["y_shortfall"]
        common2 = X.index.intersection(ys.index)
        out["y_shortfall"] = ys.loc[common2].reset_index()
    # per-date cross-section sizes for rank-aware metrics
    out["cs_sizes"] = X.index.get_level_values("date").value_counts() \
        .rename("n").reset_index()
    return out


def flatten_sequences(
    dataset: dict[str, Any],
    *,
    seq_len: int = 10,
    seq_features: list[str] | None = None,
) -> dict[str, Any]:
    """Convert a panel dataset into lag-major flattened sequences.

    For every (symbol, date) row, emits ``seq_len * k`` columns ordered
    lag-major: ``{feat}#L0, {feat}#L1, ...`` per feature — i.e. columns
    are grouped by lag first, so a (n, seq_len*k) array reshapes cleanly
    to (n, seq_len, k) for ``deep.TorchLSTM*``.

    Rows without a full ``seq_len`` history per symbol are dropped.
    """
    Xdf, ydf = dataset.get("X"), dataset.get("y")
    if Xdf is None or ydf is None or Xdf.empty:
        return {"error": "empty dataset"}
    feats = seq_features or [
        c for c in dataset.get("feature_names", Xdf.columns)
        if c not in ("date", "symbol")]
    feats = [f for f in feats if f in Xdf.columns]
    if not feats:
        return {"error": "no sequence features available"}
    if seq_len < 2:
        return {"error": "seq_len must be >= 2"}

    ycol = [c for c in ydf.columns if c not in ("date", "symbol")]
    if not ycol:
        return {"error": "no label column in y"}
    ycol = ycol[0]

    merged = Xdf.merge(
        ydf[["date", "symbol", ycol]].rename(columns={ycol: "__y__"}),
        on=["date", "symbol"], how="inner")
    if merged.empty:
        return {"error": "no aligned (date,symbol) rows"}
    merged["date"] = pd.to_datetime(merged["date"])
    merged = merged.sort_values(["symbol", "date"]).reset_index(drop=True)

    out_rows = []
    y_rows = []
    meta_rows = []
    for _sym, g in merged.groupby("symbol", sort=False):
        g = g.reset_index(drop=True)
        if len(g) < seq_len:
            continue
        arr = g[feats].to_numpy(dtype=float)
        for i in range(seq_len - 1, len(g)):
            # lag-major: for lag l, all k features (oldest lag first? we
            # use lag l = seq_len-1-i so L0 = most recent)
            row = {}
            for l in range(seq_len):
                src = i - (seq_len - 1 - l)  # l=seq_len-1 -> current
                for j, f in enumerate(feats):
                    row[f"{f}#L{l}"] = arr[src, j]
            out_rows.append(row)
            y_rows.append(g.iloc[i]["__y__"])
            meta_rows.append({"date": g.iloc[i]["date"],
                              "symbol": _sym})

    if not out_rows:
        return {"error": "no rows with full sequence history"}
    Xnew = pd.DataFrame(out_rows)
    Xnew.insert(0, "symbol", [m["symbol"] for m in meta_rows])
    Xnew.insert(0, "date", [m["date"] for m in meta_rows])
    ynew = pd.DataFrame({"date": [m["date"] for m in meta_rows],
                         "symbol": [m["symbol"] for m in meta_rows],
                         "y": y_rows})
    return {
        "task": dataset.get("task"), "market": dataset.get("market"),
        "horizon": dataset.get("horizon"),
        "n_rows": int(len(Xnew)),
        "n_symbols": int(Xnew["symbol"].nunique()),
        "feature_names": [f"{f}#L{l}" for l in range(seq_len)
                          for f in feats],
        "seq_len": seq_len, "seq_base_features": feats,
        "date_range": [str(pd.Timestamp(Xnew["date"].min()).date()),
                       str(pd.Timestamp(Xnew["date"].max()).date())],
        "X": Xnew, "y": ynew,
        "meta": {**(dataset.get("meta") or {}),
                 "sequence": {"seq_len": seq_len, "features": feats}},
    }


__all__ = [
    "load_universe_frames", "close_panel", "benchmark_series",
    "build_dataset", "flatten_sequences",
]
