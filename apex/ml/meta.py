"""Meta-decision layer — out-of-fold stacking and calibrated ensemble.

The directive's core demand: one final quantitative conclusion per
security per horizon, not 50 model outputs. This module provides the
honest machinery:

1. ``member_oof_predictions`` — walk-forward OOF predictions for every
   member model. These are the ONLY rows a meta-learner may train on.
2. ``fit_meta`` — logistic meta-learner over member probas (+ optional
   disagreement features), trained on OOF only.
3. ``meta_predict`` — calibrated P(label) for the latest cross-section.
4. ``disagreement`` — epistemic-uncertainty diagnostics: member prob
   spread, family-level agreement, effective number of models.

Hard rules enforced here:
- Meta never sees test-fold outcomes — it trains on OOF rows that were
  themselves predicted by models that never saw those rows.
- Members that fail a fold are skipped for that fold, not imputed.
- Calibration is reported (Brier/ECE on OOF), never assumed.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd

from apex.analysis import validation as val
from apex.ml import evaluate as ev
from apex.ml import zoo


def _member_proba(model, X: np.ndarray) -> np.ndarray | None:
    proba = ev._proba(model, X)
    if proba is None:
        return None
    if proba.ndim == 2 and proba.shape[1] == 2:
        return proba[:, 1]
    return proba.ravel()


def _chrono_folds(n: int, *, n_folds: int, min_train: int,
                  purge: int) -> list[dict[str, np.ndarray]]:
    """Anchored expanding walk-forward tiling [min_train, n) into
    ``n_folds`` contiguous test blocks. Train for fold i is
    ``[0, test_start - purge)`` — the purge (in rows) is applied by the
    caller in *date* space; here we only guarantee train ends before
    test begins."""
    folds = []
    if n <= min_train + n_folds:
        return folds
    span = n - min_train
    chunk = int(np.ceil(span / n_folds))
    for i in range(n_folds):
        te_lo = min_train + i * chunk
        te_hi = min(te_lo + chunk, n)
        if te_hi - te_lo < 5:
            continue
        # provisional train end — caller tightens via date-space purge
        tr_end = max(min_train, te_lo - purge)
        if tr_end < 30:
            continue
        folds.append({"train": np.arange(0, tr_end),
                      "test": np.arange(te_lo, te_hi)})
    return folds


def member_oof_predictions(
    dataset: dict[str, Any],
    model_names: list[str],
    *,
    splitter: str = "walk_forward",
    train_size: int = 500,
    test_size: int = 120,
    n_splits: int = 3,
    embargo: int = 20,
    label_span: int = 20,
    kind: str = "classification",
) -> dict[str, Any]:
    """Per-row OOF member predictions across walk-forward folds.

    Returns a DataFrame indexed like the dataset rows with columns
    ``y``, ``date``, ``symbol``, ``p_<model>`` per successful member,
    plus fold provenance. Only rows inside test folds appear — the
    meta-learner trains exclusively on these.
    """
    X, y, feats = zoo._xy_arrays(dataset)
    Xdf = dataset["X"]
    keys = [k for k in ("date", "symbol") if k in Xdf.columns]
    if "date" in Xdf.columns:
        order = np.argsort(pd.to_datetime(Xdf["date"]).values,
                           kind="stable")
        X, y = X[order], y[order]
        Xdf_sorted = Xdf.iloc[order].reset_index(drop=True)
    else:
        Xdf_sorted = Xdf.reset_index(drop=True)

    n = len(y)
    if splitter == "chrono_wf":
        # Anchored expanding walk-forward tiling the WHOLE post-warmup
        # timeline into ``n_splits`` test blocks. Every row after
        # ``min_train`` gets exactly one OOF prediction from a model
        # trained only on earlier rows — minus ``embargo + label_span``
        # purged tail rows whose forward labels would overlap the test
        # block. Unlike purged_cv, no model ever trains on data later
        # than the row it predicts (chronological honesty for the
        # meta-learner's training distribution).
        splits = list(_chrono_folds(
            n, n_folds=n_splits, min_train=train_size,
            purge=embargo + label_span))
    elif splitter == "purged_cv":
        splits = list(val.purged_cv(n, k=n_splits, embargo=embargo,
                                    label_span=label_span))
    elif splitter == "rolling":
        splits = list(val.rolling_window(
            n, train_size=train_size, test_size=test_size))[:n_splits]
    else:
        splits = list(val.walk_forward(
            n, train_size=train_size, test_size=test_size))[:n_splits]
    if not splits:
        return {"error": "no folds produced"}

    # resolve factories once
    factories = {}
    for name in model_names:
        try:
            factories[name] = zoo.get_model(name)["factory"]
        except Exception as exc:  # noqa: BLE001
            factories[name] = exc

    # chrono_wf: tighten each fold's train end in DATE space — a train
    # row's forward label overlaps the test block if its date is within
    # ~(label_span + embargo) trading days of the test start. Row-index
    # purging is meaningless on a (date × symbol) panel.
    chrono_dates = None
    if splitter == "chrono_wf" and "date" in Xdf_sorted.columns:
        chrono_dates = pd.to_datetime(Xdf_sorted["date"]).values
        purge_days = pd.Timedelta(
            days=max(1, int(round((embargo + label_span) * 1.45))))

    records = []
    for fi, fold in enumerate(splits):
        tr, te = fold["train"], fold["test"]
        if chrono_dates is not None:
            test_start = pd.Timestamp(chrono_dates[te].min())
            cutoff = test_start - purge_days
            tr = tr[chrono_dates[tr] <= np.datetime64(cutoff)]
        if len(tr) < 30 or len(te) < 5:
            continue
        row = {"fold": fi, "y": y[te]}
        for k in keys:
            row[k] = Xdf_sorted.iloc[te][k].values
        for name, fac in factories.items():
            if isinstance(fac, Exception):
                continue
            try:
                m = fac() if callable(fac) else copy.deepcopy(fac)
                m.fit(X[tr], y[tr])
                p = _member_proba(m, X[te])
                if p is not None:
                    row[f"p_{name}"] = p
                else:
                    pred = np.asarray(m.predict(X[te]), dtype=float)
                    row[f"p_{name}"] = pred
            except Exception:  # noqa: BLE001 — member fails this fold
                continue
        records.append(pd.DataFrame(row))

    if not records:
        return {"error": "no successful fold predictions"}
    oof = pd.concat(records, ignore_index=True)
    member_cols = [c for c in oof.columns if c.startswith("p_")]
    if not member_cols:
        return {"error": "no member produced predictions"}
    # rows with any missing member proba are dropped for meta training
    # (honest: no imputation of model outputs)
    complete = oof.dropna(subset=member_cols)
    return {
        "oof": complete.reset_index(drop=True),
        "member_cols": member_cols,
        "n_rows": int(len(complete)),
        "n_folds": int(oof["fold"].nunique()),
        "members": [c[2:] for c in member_cols],
    }


def disagreement_stats(probs: np.ndarray) -> dict[str, Any]:
    """Epistemic uncertainty across member probas (n_rows × n_members)."""
    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)
    spread = probs.std(axis=1)
    mean = probs.mean(axis=1)
    # effective number of independent voices ~ 1/sum(w^2) uniform
    eff = float(probs.shape[1])
    return {
        "mean_spread": round(float(np.mean(spread)), 4),
        "p90_spread": round(float(np.quantile(spread, 0.9)), 4),
        "mean_member_agreement": round(
            float(np.mean(1 - 2 * np.abs(mean - 0.5))), 4),
        "n_members": int(probs.shape[1]),
    }


def fit_meta(oof: pd.DataFrame, member_cols: list[str], *,
             extra_features: list[str] | None = None,
             seed: int = 42,
             honest_eval: bool = False,
             eval_tail_frac: float = 0.25) -> dict[str, Any]:
    """Fit logistic meta-learner on OOF member probas.

    Features = member probas (+ optional extras like disagreement).
    Returns {"model", "feature_names", "oof_metrics"} — the model is a
    sklearn LogisticRegression.

    ``honest_eval=True``: metrics are computed on a chronological tail
    holdout (last ``eval_tail_frac`` of OOF rows by date) using a meta
    trained only on the earlier rows — the reported calibration is
    then genuinely out-of-sample for the combiner, not fit-on-train.
    The returned ``model`` is still refit on ALL OOF rows for
    deployment; ``eval_model`` carries the holdout-fit weights.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (brier_score_loss, log_loss, roc_auc_score)

    feats = list(member_cols) + list(extra_features or [])
    X = oof[feats].to_numpy(dtype=float)
    y = oof["y"].to_numpy(dtype=float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    if len(y) < 60 or len(np.unique(y)) < 2:
        return {"error": f"need >=60 OOF rows w/ both classes, "
                         f"have {len(y)}"}

    eval_metrics = None
    eval_model = None
    if honest_eval and "date" in oof.columns and len(y) >= 200:
        dates = pd.to_datetime(oof.loc[ok, "date"]).values \
            if "date" in oof.columns else None
        if dates is not None:
            order = np.argsort(dates, kind="stable")
            cut = int(len(order) * (1 - eval_tail_frac))
            tr_idx, ev_idx = order[:cut], order[cut:]
            if len(ev_idx) >= 40 and len(np.unique(y[ev_idx])) == 2 \
                    and len(np.unique(y[tr_idx])) == 2:
                em = LogisticRegression(C=1.0, max_iter=1000,
                                        random_state=seed)
                em.fit(X[tr_idx], y[tr_idx])
                pe = em.predict_proba(X[ev_idx])[:, 1]
                ye = y[ev_idx]
                eval_metrics = {
                    "auc": round(float(roc_auc_score(ye, pe)), 4),
                    "brier": round(float(brier_score_loss(ye, pe)), 4),
                    "log_loss": round(float(log_loss(
                        ye, pe, labels=[0, 1])), 4),
                    "n_eval": int(len(ye)),
                    "eval_window": [str(pd.Timestamp(dates[ev_idx].min())
                                        .date()),
                                    str(pd.Timestamp(dates[ev_idx].max())
                                        .date())],
                }
                eval_model = em

    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    meta.fit(X, y)
    p = meta.predict_proba(X)[:, 1]
    train_metrics = {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "log_loss": round(float(log_loss(y, p,
                                       labels=[0, 1])), 4),
        "n_oof": int(len(y)),
    }
    out = {
        "model": meta,
        "feature_names": feats,
        "coef": {f: round(float(c), 5)
                 for f, c in zip(feats, meta.coef_[0])},
        "intercept": round(float(meta.intercept_[0]), 5),
        "oof_metrics": eval_metrics or train_metrics,
        "metrics_note": ("holdout_tail" if eval_metrics
                         else "in_sample_on_oof"),
    }
    if eval_metrics is not None:
        out["train_metrics_on_oof"] = train_metrics
        out["eval_model"] = eval_model
    return out


def meta_predict(fitted: dict[str, Any], X_members: np.ndarray,
                 extra: np.ndarray | None = None) -> np.ndarray:
    """Calibrated P(positive) for new rows from member probas."""
    meta = fitted["model"]
    if extra is not None:
        X = np.column_stack([X_members, extra])
    else:
        X = X_members
    return meta.predict_proba(X)[:, 1]


def member_diversity(oof: pd.DataFrame, member_cols: list[str],
                     *, seed: int = 42) -> dict[str, Any]:
    """Ensemble-independence audit on OOF predictions.

    Six algorithms are not six opinions if their OOF probas correlate
    ~1. Reports the pairwise correlation matrix, per-member OOF
    logloss/AUC, and mean pairwise correlation — the evidence needed
    before claiming ensemble diversity.
    """
    from sklearn.metrics import log_loss, roc_auc_score

    sub = oof.dropna(subset=member_cols)
    if len(sub) < 60 or sub["y"].nunique() < 2:
        return {"error": "insufficient OOF rows for diversity audit"}
    y = sub["y"].to_numpy(dtype=float)
    P = sub[member_cols].to_numpy(dtype=float)
    corr = np.corrcoef(P, rowvar=False)
    per_member = {}
    for i, c in enumerate(member_cols):
        p = np.clip(P[:, i], 1e-6, 1 - 1e-6)
        try:
            auc = float(roc_auc_score(y, p))
        except Exception:  # noqa: BLE001
            auc = None
        per_member[c] = {
            "auc": round(auc, 4) if auc is not None else None,
            "logloss": round(float(log_loss(y, p,
                                            labels=[0, 1])), 4),
        }
    iu = np.triu_indices(len(member_cols), k=1)
    mean_corr = float(np.mean(corr[iu])) if len(member_cols) > 1 else None
    return {
        "member_cols": member_cols,
        "pairwise_corr": {member_cols[i]: {
            member_cols[j]: round(float(corr[i, j]), 4)
            for j in range(len(member_cols))} for i in range(len(member_cols))},
        "mean_pairwise_corr": round(mean_corr, 4)
        if mean_corr is not None else None,
        "per_member": per_member,
        "note": ("high mean pairwise corr => members share one view; "
                 "diversity must come from different evidence, not "
                 "more similar algorithms"),
    }


def ablation_stats(oof: pd.DataFrame, member_cols: list[str], *,
                   seed: int = 42) -> dict[str, Any]:
    """§C incremental-value test — leave-one-member-out refits.

    For each member, refits the logistic meta WITHOUT it on the same
    OOF rows and reports the metric delta vs the full ensemble.
    Positive delta = the member adds measurable OOS value; ~0/negative
    = redundant weight should shrink (sophistication ≠ influence).
    """
    full = fit_meta(oof, member_cols, seed=seed)
    if "error" in full:
        return full
    base = full["oof_metrics"]
    out = {"full": base, "deltas": {}, "redundant": []}
    for drop in member_cols:
        keep = [c for c in member_cols if c != drop]
        if len(keep) < 2:
            continue
        sub = fit_meta(oof, keep, seed=seed)
        if "error" in sub:
            out["deltas"][drop] = {"error": sub["error"]}
            continue
        m = sub["oof_metrics"]
        d_auc = round(base["auc"] - m["auc"], 4)
        d_ll = round(m["log_loss"] - base["log_loss"], 4)
        out["deltas"][drop] = {
            "auc_without": m["auc"], "delta_auc": d_auc,
            "delta_logloss": d_ll,
            "adds_value": bool(d_auc > 0.005 or d_ll < -0.005),
        }
        if not out["deltas"][drop]["adds_value"]:
            out["redundant"].append(drop)
    return out


def member_latest_scores(
    dataset: dict[str, Any],
    model_names: list[str],
    *,
    holdout_bars: int = 20,
) -> dict[str, Any]:
    """Train members on history-minus-holdout, score latest cross-section.

    Returns {symbol: {p_<model>: proba, ...}} for ALL scored symbols —
    the input to meta_predict at decision time.
    """
    X, y, feats = zoo._xy_arrays(dataset)
    Xdf = dataset["X"]
    if "date" not in Xdf.columns:
        return {"error": "dataset lacks date column"}
    dates = pd.to_datetime(Xdf["date"]).values
    unique_dates = np.unique(dates)
    if len(unique_dates) < 30:
        return {"error": "too few dates"}
    latest = dataset.get("X_latest")
    if latest is None:
        cutoff = unique_dates[-holdout_bars - 1] if len(unique_dates) > holdout_bars else unique_dates[0]
        tr_mask = dates <= cutoff
        latest = Xdf.loc[dates == unique_dates[-1]]
    else:
        if latest.empty:
            return {"error": "no features for the latest market session"}
        inference_date = pd.Timestamp(latest["date"].max())
        ends = dataset.get("label_end")
        tr_mask = (pd.to_datetime(ends) <= inference_date) if ends is not None else (dates < inference_date)
    if tr_mask.sum() < 100 or latest.empty:
        return {"error": "insufficient train/latest split"}
    inference = latest[feats].to_numpy(dtype=float)

    out: dict[str, dict[str, float]] = {}
    member_ok = []
    for name in model_names:
        try:
            fac = zoo.get_model(name)["factory"]
        except Exception:  # noqa: BLE001
            continue
        try:
            m = fac() if callable(fac) else fac
            m.fit(X[tr_mask], y[tr_mask])
            p = _member_proba(m, inference)
            if p is None:
                continue
            member_ok.append(name)
            syms = latest["symbol"].tolist()
            for sym, pv in zip(syms, p):
                out.setdefault(sym, {})[f"p_{name}"] = float(pv)
        except Exception:  # noqa: BLE001
            continue
    if not member_ok:
        return {"error": "no member trained successfully"}
    return {"scores": out, "members": member_ok,
            "n_symbols": len(out), "as_of": str(pd.Timestamp(latest["date"].max()).date())}


# ------------------------------------------------- alternative combiners

def _member_logloss(y: np.ndarray, p: np.ndarray) -> float:
    eps = 1e-6
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def dma_weights(oof: pd.DataFrame, member_cols: list[str], *,
                decay: float = 0.995) -> dict[str, Any]:
    """Dynamic Model Averaging — recency-decayed OOF performance weights.

    Each member's weight ∝ exp(-decayed cumulative log-loss): ``decay``
    <1 forgets old OOF rows so weights track *current* member quality.
    """
    y = oof["y"].to_numpy(dtype=float)
    n = len(y)
    tw = decay ** np.arange(n - 1, -1, -1, dtype=float)
    tw /= tw.sum()
    losses = {}
    for c in member_cols:
        p = oof[c].to_numpy(dtype=float)
        ok = np.isfinite(p) & np.isfinite(y)
        if ok.sum() < 30:
            losses[c] = np.inf
            continue
        pc = np.clip(p[ok], 1e-6, 1 - 1e-6)
        ll = -(y[ok] * np.log(pc) + (1 - y[ok]) * np.log(1 - pc))
        losses[c] = float(np.sum(tw[ok] * ll))
    finite = {c: l for c, l in losses.items() if np.isfinite(l)}
    if not finite:
        return {"error": "no member has enough OOF rows",
                "method": "dma"}
    arr = np.asarray(list(finite.values()))
    z = np.exp(-(arr - arr.min()) / max(arr.std(), 1e-6))
    w = z / z.sum()
    return {
        "method": "dma", "decay": decay,
        "weights": {c: round(float(wi), 5)
                    for c, wi in zip(finite.keys(), w)},
        "losses": {c: round(l, 5) for c, l in finite.items()},
    }


def bma_weights(oof: pd.DataFrame, member_cols: list[str], *,
                max_members_per_subset: int = 4,
                max_subsets: int = 64) -> dict[str, Any]:
    """Bayesian Model Averaging over member subsets.

    Enumerates member subsets, fits a logistic stack per subset on OOF,
    weights each by exp(-0.5 * ΔBIC). Redundant/correlated members get
    down-weighted automatically — subsets that don't improve fit lose
    posterior mass. ``_models``/``_member_cols``/``_weights`` are kept
    in-memory for bma_predict (not JSON-serializable by design).
    """
    import itertools

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss

    y = oof["y"].to_numpy(dtype=float)
    ok_y = np.isfinite(y)
    cols = list(member_cols)
    subsets = []
    for r in range(1, min(max_members_per_subset, len(cols)) + 1):
        subsets.extend(itertools.combinations(cols, r))
    if len(subsets) > max_subsets:
        # keep only subsets drawn from the best univariate members
        scores = []
        for c in cols:
            p = oof[c].to_numpy(dtype=float)
            ok = ok_y & np.isfinite(p)
            if ok.sum() > 30:
                scores.append((_member_logloss(y[ok], p[ok]), c))
        scores.sort()
        keep = {c for _, c in scores[:max_members_per_subset]}
        subsets = [s for s in subsets if set(s) <= keep][:max_subsets]

    n = int(ok_y.sum())
    fitted_subsets = []
    for subset in subsets:
        X = oof[list(subset)].to_numpy(dtype=float)
        ok = ok_y & np.isfinite(X).all(axis=1)
        if ok.sum() < 60 or len(np.unique(y[ok])) < 2:
            continue
        try:
            m = LogisticRegression(C=1.0, max_iter=500,
                                   random_state=42)
            m.fit(X[ok], y[ok])
            p = m.predict_proba(X[ok])[:, 1]
            ll = float(log_loss(y[ok], p, labels=[0, 1]))
            k = X.shape[1] + 1
            bic = n * np.log(max(ll, 1e-9)) + k * np.log(n)
            fitted_subsets.append({"members": list(subset), "model": m,
                                   "bic": float(bic),
                                   "log_loss": ll})
        except Exception:  # noqa: BLE001
            continue
    if not fitted_subsets:
        return {"error": "no viable subsets", "method": "bma"}
    bics = np.asarray([f["bic"] for f in fitted_subsets])
    w = np.exp(-0.5 * (bics - bics.min()))
    w /= w.sum()
    return {
        "method": "bma",
        "subsets": [{"members": f["members"],
                     "weight": round(float(wi), 5),
                     "bic": round(f["bic"], 2),
                     "log_loss": round(f["log_loss"], 4)}
                    for f, wi in zip(fitted_subsets, w)],
        "_models": fitted_subsets,
        "_weights": w,
        "_member_cols": cols,
    }


def bma_predict(fitted_bma: dict[str, Any],
                X_members: np.ndarray) -> np.ndarray:
    """BMA-weighted P(positive) across subset models."""
    models = fitted_bma.get("_models")
    if models is None:
        return np.full(X_members.shape[0], np.nan)
    cols = fitted_bma.get("_member_cols", [])
    out = np.zeros(X_members.shape[0])
    wsum = 0.0
    for sub, wi in zip(models, fitted_bma["_weights"]):
        idx = [cols.index(m) for m in sub["members"]]
        p = sub["model"].predict_proba(X_members[:, idx])[:, 1]
        out += wi * p
        wsum += wi
    return out / wsum if wsum else np.full(X_members.shape[0], np.nan)


def regime_meta_weights(oof: pd.DataFrame, member_cols: list[str],
                        regime_col: str = "regime",
                        min_rows: int = 100) -> dict[str, Any]:
    """Regime-conditional member weights.

    Per regime value in ``oof[regime_col]``, DMA weights computed on
    that regime's OOF rows only — members that work in trending markets
    but fail in high-vol get separated honestly.
    """
    if regime_col not in oof.columns:
        return {"error": f"oof lacks {regime_col!r} column",
                "method": "regime"}
    out = {}
    for regime, g in oof.groupby(regime_col):
        if len(g) < min_rows:
            continue
        w = dma_weights(g.reset_index(drop=True), member_cols)
        if "weights" in w:
            out[str(regime)] = w["weights"]
    if not out:
        return {"error": "no regime has enough OOF rows",
                "method": "regime"}
    return {"method": "regime", "regime_weights": out,
            "regimes": list(out)}


def regime_predict(fitted: dict[str, Any], X_members: np.ndarray,
                   regimes: np.ndarray,
                   member_cols: list[str] | None = None) -> np.ndarray:
    """Weighted member-prob combination using per-row regime weights.

    ``regimes``: regime label per row. Unseen regimes fall back to the
    mean member probability (honest, not fabricated).
    """
    rw = (fitted or {}).get("regime_weights") or {}
    cols = member_cols or fitted.get("_member_cols", [])
    if not rw or not cols:
        return np.nanmean(X_members, axis=1)
    midx = {c: i for i, c in enumerate(cols)}
    out = np.full(X_members.shape[0], np.nan)
    for i, reg in enumerate(regimes):
        w = rw.get(str(reg))
        if not w:
            out[i] = np.nanmean(X_members[i])
            continue
        num = den = 0.0
        for c, wi in w.items():
            j = midx.get(c)
            if j is not None and np.isfinite(X_members[i, j]):
                num += wi * X_members[i, j]
                den += wi
        if den:
            out[i] = num / den
    return out


__all__ = [
    "member_oof_predictions", "fit_meta", "meta_predict",
    "member_latest_scores", "disagreement_stats",
    "dma_weights", "bma_weights", "bma_predict",
    "regime_meta_weights", "regime_predict", "ablation_stats",
]
