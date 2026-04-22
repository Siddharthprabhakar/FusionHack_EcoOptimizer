"""Model layer: training, prediction, optimization."""

import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

FEATURES = ["AT", "V", "AP", "RH"]
TARGET   = "PE"


@st.cache_resource
def load_and_train(data_path: str = "data/Data.csv"):
    """Train RF and return (model, dataframe, metrics_dict)."""
    if not os.path.exists(data_path):
        np.random.seed(42)
        n = 5000
        AT = np.random.uniform(5, 35, n)
        V  = np.random.uniform(25, 80, n)
        AP = np.random.uniform(990, 1030, n)
        RH = np.random.uniform(30, 100, n)
        PE = 500 - 1.5*AT - 0.5*V + 0.1*AP + 0.1*RH + np.random.normal(0, 2, n)
        df = pd.DataFrame({"AT": AT, "V": V, "AP": AP, "RH": RH, "PE": PE})
    else:
        df = pd.read_csv(data_path)

    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)

    preds = model.predict(X_te)
    metrics = {
        "r2":  r2_score(y_te, preds),
        "mae": mean_absolute_error(y_te, preds),
        "n_train": len(X_tr),
        "n_test":  len(X_te),
    }
    return model, df, metrics


def predict_output(model, AT, V, AP, RH) -> float:
    X = pd.DataFrame({"AT": [AT], "V": [V], "AP": [AP], "RH": [RH]})
    return float(model.predict(X)[0])


def predict_with_uncertainty(model, AT, V, AP, RH):
    """
    Use tree variance as a cheap uncertainty proxy.
    Returns (mean, std) across all trees in the forest.
    """
    X = pd.DataFrame({"AT": [AT], "V": [V], "AP": [AP], "RH": [RH]})
    tree_preds = np.array([tree.predict(X)[0] for tree in model.estimators_])
    return float(tree_preds.mean()), float(tree_preds.std())


def optimize_vacuum(model, AT, AP, RH, v_min, v_max, steps=100):
    """Sweep V, return best V, best PE, sweep arrays."""
    v_candidates = np.linspace(v_min, v_max, steps)
    X_search = pd.DataFrame({
        "AT": np.repeat(AT, steps),
        "V":  v_candidates,
        "AP": np.repeat(AP, steps),
        "RH": np.repeat(RH, steps),
    })
    pe_profile = model.predict(X_search)
    best_idx   = int(np.argmax(pe_profile))
    return v_candidates[best_idx], pe_profile[best_idx], v_candidates, pe_profile


def optimize_vacuum_with_band(model, AT, AP, RH, v_min, v_max, steps=100):
    """Same as optimize_vacuum but also returns ±1σ band from tree variance."""
    v_candidates = np.linspace(v_min, v_max, steps)
    X_search = pd.DataFrame({
        "AT": np.repeat(AT, steps),
        "V":  v_candidates,
        "AP": np.repeat(AP, steps),
        "RH": np.repeat(RH, steps),
    })
    tree_preds = np.stack([t.predict(X_search) for t in model.estimators_])
    mean = tree_preds.mean(axis=0)
    std  = tree_preds.std(axis=0)
    best_idx = int(np.argmax(mean))
    return v_candidates[best_idx], mean[best_idx], v_candidates, mean, std


def feature_importance(model) -> pd.DataFrame:
    """Return tidy dataframe of (feature, importance) sorted descending."""
    imp = pd.DataFrame({
        "feature":    FEATURES,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    return imp