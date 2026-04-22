"""Insights layer: derive business/operational meaning from the model."""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.neighbors import NearestNeighbors

from model import FEATURES

# ── Constants for impact translation ──────────────────────────────────────────
CO2_PER_MWH_GAS = 0.40   # tonnes CO2 per MWh (natural gas combined cycle)
AVG_HOME_KWH_MONTH = 900  # typical US home monthly consumption
PRICE_PER_MWH_USD  = 50   # wholesale electricity, rough


@st.cache_data
def sensitivity_analysis(_model, AT, V, AP, RH, df_stats: dict, steps: int = 40):
    """
    For each feature, hold the other three fixed and sweep that feature
    across its dataset range. Returns a dict of {feature: (x_values, pe_values)}.

    The leading underscore in `_model` tells Streamlit not to hash it.
    """
    base = {"AT": AT, "V": V, "AP": AP, "RH": RH}
    results = {}
    for feat in FEATURES:
        f_min, f_max = df_stats[f"{feat}_min"], df_stats[f"{feat}_max"]
        xs = np.linspace(f_min, f_max, steps)
        X = pd.DataFrame({f: np.repeat(base[f], steps) for f in FEATURES})
        X[feat] = xs
        results[feat] = (xs, _model.predict(X))
    return results


def tornado_data(sensitivity: dict, current: dict) -> pd.DataFrame:
    """
    Turn sensitivity sweeps into tornado-chart data:
    for each feature, show min & max PE achievable by varying it alone.
    """
    rows = []
    for feat, (xs, pes) in sensitivity.items():
        rows.append({
            "feature":  feat,
            "pe_min":   float(pes.min()),
            "pe_max":   float(pes.max()),
            "pe_range": float(pes.max() - pes.min()),
            "current":  float(current[feat]),
        })
    return pd.DataFrame(rows).sort_values("pe_range", ascending=True)


def historical_percentile(current_pe: float, df: pd.DataFrame) -> float:
    """Return the percentile rank (0-100) of current_pe within the dataset."""
    return float((df["PE"] < current_pe).mean() * 100)


def find_similar_conditions(model, df, AT, V, AP, RH, k: int = 50):
    """
    Find k most similar historical rows (Euclidean on standardised features).
    Returns those rows' actual PE values.
    """
    X = df[FEATURES].values
    mu, sigma = X.mean(axis=0), X.std(axis=0)
    X_std = (X - mu) / sigma
    q_std = (np.array([AT, V, AP, RH]) - mu) / sigma

    nn = NearestNeighbors(n_neighbors=k).fit(X_std)
    _, idxs = nn.kneighbors([q_std])
    return df.iloc[idxs[0]]["PE"].values


def operating_envelope(_model, AP, RH, at_range, v_range, grid: int = 30):
    """
    2D grid of predicted PE across (V, AT) with AP/RH fixed.
    Returns (AT_axis, V_axis, PE_matrix).
    """
    at_vals = np.linspace(at_range[0], at_range[1], grid)
    v_vals  = np.linspace(v_range[0],  v_range[1],  grid)
    AT_mesh, V_mesh = np.meshgrid(at_vals, v_vals)

    X = pd.DataFrame({
        "AT": AT_mesh.ravel(),
        "V":  V_mesh.ravel(),
        "AP": np.repeat(AP, grid*grid),
        "RH": np.repeat(RH, grid*grid),
    })
    Z = _model.predict(X).reshape(V_mesh.shape)
    return at_vals, v_vals, Z


# ── Business translation ──────────────────────────────────────────────────────
def co2_equivalent(mw_gain: float, hours: int = 24*365) -> float:
    """MW gained, sustained over `hours`, in tonnes CO2 avoided."""
    mwh = mw_gain * hours
    return mwh * CO2_PER_MWH_GAS


def homes_powered(mw_gain: float, hours: int = 24) -> float:
    """How many homes the recovered energy powers, daily basis."""
    daily_kwh = mw_gain * hours * 1000
    return daily_kwh / (AVG_HOME_KWH_MONTH / 30)


def revenue_impact(mw_gain: float, hours: int = 24*365) -> float:
    """Rough annualised revenue gain at wholesale rate."""
    return mw_gain * hours * PRICE_PER_MWH_USD


# ── Out-of-distribution check ─────────────────────────────────────────────────
def ood_score(AT, V, AP, RH, df) -> dict:
    """
    Flag inputs sitting beyond the 1st/99th percentile of training data.
    Returns which features are OOD.
    """
    q = {}
    vals = {"AT": AT, "V": V, "AP": AP, "RH": RH}
    for f in FEATURES:
        lo, hi = df[f].quantile(0.01), df[f].quantile(0.99)
        q[f] = {"ok": lo <= vals[f] <= hi, "lo": lo, "hi": hi, "val": vals[f]}
    return q