import joblib

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# CONFIG / CONSTANTS
# ---------------------------------------------------------
TREE_BUNDLE_PATH = "tree_bundle.joblib"
GP_BUNDLE_PATH = "gp_bundle.joblib"
DEFAULT_CSV_PATH = "rock1.csv"


# ---------------------------------------------------------
# MODELS & METADATA
# ---------------------------------------------------------
@st.cache_resource
def load_bundles(
    tree_path: str = "tree_bundle.joblib",
    gp_path: str = "gp_bundle.joblib",
):
    tree_bundle = joblib.load(tree_path)
    gp_bundle = joblib.load(gp_path)

    features = tree_bundle["features"]
    targets = tree_bundle["targets"]
    static_cols = [c for c in features if c.endswith("_rock")]
    dyn_cols = ["rain", "snow", "Acid", "Temp"]
    lag_cols = dyn_cols + [f"{c}_lag1" for c in dyn_cols] + [f"{c}_lag2" for c in dyn_cols]

    return tree_bundle, gp_bundle, features, targets, static_cols, dyn_cols, lag_cols



# ---------------------------------------------------------
# RAW DATA → DEFAULT ROCK
# ---------------------------------------------------------
@st.cache_data
def load_rock_defaults_from_csv(
    csv_path: str = DEFAULT_CSV_PATH,
    sep: str = ";",
    rock_number: int = 1,
    static_cols_needed: List[str] | None = None,
) -> Dict[str, float]:
    df_raw = pd.read_csv(csv_path, sep=sep)
    if "Rock_number" not in df_raw.columns:
        return {}

    rock_rows = df_raw[df_raw["Rock_number"] == rock_number]
    if rock_rows.empty:
        return {}

    static_cols_in_raw = [c for c in df_raw.columns if c.endswith("_rock")]
    raw_static = rock_rows.iloc[0][static_cols_in_raw]

    def to_float(x):
        s = str(x).replace(",", ".")
        try:
            return float(s)
        except ValueError:
            return np.nan

    if static_cols_needed is None:
        static_cols_needed = static_cols_in_raw

    rock_defaults = {
        col: to_float(val)
        for col, val in raw_static.items()
        if col in static_cols_needed
    }
    return rock_defaults


# ---------------------------------------------------------
# FEATURE MATRIX
# ---------------------------------------------------------
def build_feature_matrix(
    rock_features: Dict[str, float],
    events: List[Dict],
    features: List[str],
    static_cols: List[str],
    dyn_cols: List[str],
    lag_cols: List[str],
) -> pd.DataFrame:
    if not events:
        return pd.DataFrame(columns=features)

    n = len(events)
    base = pd.DataFrame(index=range(n))

    # Static features
    for col in static_cols:
        base[col] = rock_features.get(col, 0.0)

    # Dynamic features
    rain, snow, acids, temps = [], [], [], []
    for ev in events:
        etype = ev.get("event_type", "rain")
        a = float(ev.get("acid", 0.0))
        t = float(ev.get("temp", -5.0))

        if etype == "rain":
            rain.append(1.0)
            snow.append(0.0)
        else:
            rain.append(0.0)
            snow.append(1.0)

        acids.append(a)
        temps.append(t)

    base["rain"] = rain
    base["snow"] = snow
    base["Acid"] = acids
    base["Temp"] = temps

    # Lags within the sequence
    for col in dyn_cols:
        base[f"{col}_lag1"] = base[col].shift(1)
        base[f"{col}_lag2"] = base[col].shift(2)

    base[lag_cols] = base[lag_cols].fillna(0.0)

    # Same feature set / order as training
    X_new = base.reindex(columns=features, fill_value=0.0)
    return X_new


# ---------------------------------------------------------
# PREDICTIONS
# ---------------------------------------------------------
def predict_leachates(
    events: List[Dict],
    rock_features: Dict[str, float],
    tree_bundle: dict,
    features: List[str],
    targets: List[str],
    static_cols: List[str],
    dyn_cols: List[str],
    lag_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X_new = build_feature_matrix(
        rock_features=rock_features,
        events=events,
        features=features,
        static_cols=static_cols,
        dyn_cols=dyn_cols,
        lag_cols=lag_cols,
    )
    if X_new.empty:
        return pd.DataFrame(columns=targets), X_new

    x_scaler = tree_bundle["x_scaler"]
    y_scaler = tree_bundle["y_scaler"]
    model = tree_bundle["model"]

    X_scaled = x_scaler.transform(X_new)
    y_pred_scaled = model.predict(X_scaled)
    y_pred = y_scaler.inverse_transform(y_pred_scaled)

    pred_df = pd.DataFrame(y_pred, columns=targets)
    pred_df.index = np.arange(1, len(events) + 1)
    return pred_df, X_new


# ---------------------------------------------------------
# GP EQUATION
# ---------------------------------------------------------
def gp_equation_to_latex(eq: str, target_name: str) -> str:
    safe_target = target_name.replace("_", r"\_")
    safe_eq = eq.replace("\\", r"\\").replace("_", r"\_")
    return r"\widehat{%s}^{(\mathrm{scaled})} = \text{%s}" % (safe_target, safe_eq)
