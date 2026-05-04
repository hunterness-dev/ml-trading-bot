# =============================================================================
# train_model.py – Model training, evaluation, and persistence
# =============================================================================
"""
Workflow
--------
1. Load OHLCV data (from cache or API).
2. Engineer features and labels (features.py).
3. Chronological 70 / 15 / 15 split.
4. Hyper-parameter search for RandomForest and XGBoost using
   TimeSeriesSplit + RandomizedSearchCV.
5. Pick winner by validation macro-F1.
6. Evaluate on held-out test set and print classification report.
7. Save best_model.pkl, scaler.pkl, and feature_importance.png.
"""

import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless backend – no display needed
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import classification_report, f1_score
from xgboost import XGBClassifier

import config
from data_fetcher import fetch_historical_data
from features import prepare_dataset

logger = logging.getLogger(__name__)

# ── File paths ────────────────────────────────────────────────────────────────
MODEL_PATH = "best_model.pkl"
SCALER_PATH = "scaler.pkl"
FI_PLOT_PATH = "feature_importance.png"


# =============================================================================
# Helper – chronological split
# =============================================================================

def chronological_split(X: pd.DataFrame, y: pd.Series,
                         train_frac: float = 0.70,
                         val_frac: float = 0.15):
    """
    Split feature matrix and labels preserving time order.

    Returns (X_train, y_train, X_val, y_val, X_test, y_test)
    """
    n = len(X)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

    logger.info(
        "Split sizes – train: %d  val: %d  test: %d",
        len(X_train), len(X_val), len(X_test)
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


# =============================================================================
# Helper – hyper-parameter search
# =============================================================================

def _search_rf(X_train: pd.DataFrame, y_train: pd.Series) -> RandomForestClassifier:
    """RandomizedSearchCV for RandomForestClassifier with TimeSeriesSplit."""
    param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 8, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
        "class_weight": ["balanced", "balanced_subsample"],
    }
    base = RandomForestClassifier(random_state=42, n_jobs=-1)
    tscv = TimeSeriesSplit(n_splits=3)
    search = RandomizedSearchCV(
        base,
        param_dist,
        n_iter=20,
        cv=tscv,
        scoring="f1_macro",
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )
    search.fit(X_train, y_train)
    logger.info("RF best params: %s  CV F1=%.4f", search.best_params_, search.best_score_)
    return search.best_estimator_


def _search_xgb(X_train: pd.DataFrame, y_train: pd.Series) -> XGBClassifier:
    """RandomizedSearchCV for XGBoostClassifier with TimeSeriesSplit."""
    # XGBoost requires labels in [0, n_classes-1]; map {-1,0,1} → {0,1,2}
    label_map = {-1: 0, 0: 1, 1: 2}
    y_mapped = y_train.map(label_map)

    param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
        "gamma": [0, 0.1, 0.3],
    }
    base = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    tscv = TimeSeriesSplit(n_splits=3)
    search = RandomizedSearchCV(
        base,
        param_dist,
        n_iter=20,
        cv=tscv,
        scoring="f1_macro",
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )
    search.fit(X_train, y_mapped)
    logger.info("XGB best params: %s  CV F1=%.4f", search.best_params_, search.best_score_)
    # Store the inverse map on the estimator so predict() can remap
    best = search.best_estimator_
    best._label_map = label_map
    best._inv_label_map = {v: k for k, v in label_map.items()}
    return best


# =============================================================================
# Feature importance plot
# =============================================================================

def _plot_feature_importance(model, feature_names: list, path: str) -> None:
    """Save a horizontal bar chart of feature importances."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        logger.warning("Model has no feature_importances_ attribute – skipping plot.")
        return

    fi = pd.Series(importances, index=feature_names).sort_values()
    top_n = fi.tail(20)   # show top 20

    fig, ax = plt.subplots(figsize=(10, 8))
    top_n.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title("Top-20 Feature Importances", fontsize=14)
    ax.set_xlabel("Importance")
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Feature importance plot saved to %s", path)


# =============================================================================
# Evaluation helper (applies confidence threshold)
# =============================================================================

def _evaluate(model, X: pd.DataFrame, y_true: pd.Series,
               label_prefix: str = "Val", is_xgb: bool = False,
               threshold: float = config.CONFIDENCE_THRESHOLD) -> float:
    """
    Return macro F1 on rows where max probability >= threshold.
    Rows below threshold are treated as HOLD (0).
    """
    proba = model.predict_proba(X)
    max_proba = proba.max(axis=1)

    raw_preds = model.predict(X)

    if is_xgb:
        inv = getattr(model, "_inv_label_map", {0: -1, 1: 0, 2: 1})
        raw_preds = np.array([inv[p] for p in raw_preds])

    # Apply confidence gate
    preds = np.where(max_proba >= threshold, raw_preds, 0)

    f1 = f1_score(y_true, preds, average="macro", zero_division=0)
    logger.info(
        "%s – macro F1 (thresh=%.2f): %.4f  | covered: %d/%d rows",
        label_prefix, threshold, f1,
        (max_proba >= threshold).sum(), len(y_true)
    )
    print(f"\n{label_prefix} Classification Report (confidence ≥ {threshold}):")
    print(classification_report(y_true, preds, zero_division=0))
    return f1


# =============================================================================
# Main training entry-point
# =============================================================================

def train(force_refresh: bool = False) -> None:
    """
    Full training pipeline.  Saves best_model.pkl, scaler.pkl, and
    feature_importance.png to the working directory.
    """
    # ── 1. Data ───────────────────────────────────────────────────────────
    logger.info("Loading historical data …")
    df = fetch_historical_data(
        symbol=config.SYMBOL,
        interval=config.INTERVAL,
        days=config.LOOKBACK_DAYS,
        force_refresh=force_refresh,
    )

    # ── 2. Features & labels ──────────────────────────────────────────────
    logger.info("Engineering features …")
    X, y, scaler = prepare_dataset(df)

    # ── 3. Chronological split ────────────────────────────────────────────
    X_train, y_train, X_val, y_val, X_test, y_test = chronological_split(X, y)

    # ── 4. Hyper-parameter search ─────────────────────────────────────────
    logger.info("Searching RandomForest hyper-parameters …")
    rf_model = _search_rf(X_train, y_train)

    logger.info("Searching XGBoost hyper-parameters …")
    xgb_model = _search_xgb(X_train, y_train)

    # ── 5. Validation comparison ──────────────────────────────────────────
    rf_f1 = _evaluate(rf_model, X_val, y_val, label_prefix="RF Val", is_xgb=False)

    # For XGB validation we need remapped labels
    y_val_xgb = y_val.map(getattr(xgb_model, "_label_map", {-1: 0, 0: 1, 1: 2}))
    xgb_f1_raw = _evaluate(xgb_model, X_val, y_val_xgb,
                            label_prefix="XGB Val (mapped)", is_xgb=True)
    # Re-evaluate with original labels for fair comparison
    inv = getattr(xgb_model, "_inv_label_map", {0: -1, 1: 0, 2: 1})
    xgb_preds_val = np.array([inv[p] for p in xgb_model.predict(X_val)])
    xgb_f1 = f1_score(y_val, xgb_preds_val, average="macro", zero_division=0)
    logger.info("XGB Val macro F1 (original labels): %.4f", xgb_f1)

    # ── 6. Pick winner ────────────────────────────────────────────────────
    if rf_f1 >= xgb_f1:
        best_model = rf_model
        is_xgb_best = False
        logger.info("✓ RandomForest selected (F1=%.4f vs XGB F1=%.4f)", rf_f1, xgb_f1)
    else:
        best_model = xgb_model
        is_xgb_best = True
        logger.info("✓ XGBoost selected (F1=%.4f vs RF F1=%.4f)", xgb_f1, rf_f1)

    # ── 7. Final test evaluation ──────────────────────────────────────────
    if is_xgb_best:
        y_test_eval = y_test.map(getattr(best_model, "_label_map", {-1: 0, 0: 1, 1: 2}))
        _evaluate(best_model, X_test, y_test_eval, label_prefix="Test (XGB)", is_xgb=True)
    else:
        _evaluate(best_model, X_test, y_test, label_prefix="Test (RF)", is_xgb=False)

    # ── 8. Persist artefacts ──────────────────────────────────────────────
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    logger.info("Model saved → %s", MODEL_PATH)
    logger.info("Scaler saved → %s", SCALER_PATH)

    _plot_feature_importance(best_model, list(X.columns), FI_PLOT_PATH)
    logger.info("Training complete.")


# =============================================================================
# CLI entry-point
# =============================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train()
