import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sklearn.tree import plot_tree

from utils import (
    gp_equation_to_latex,
    load_bundles,
    load_rock_defaults_from_csv,
    predict_leachates,
)

# ---------------------------------------------------------
# 1. CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="Rock Leaching Predictor",
    layout="wide",
)

st.title("Rock Leaching Predictor")
st.markdown(
    """
This app predicts leachate concentrations after a sequence of weather/acid events on a rock,
using the trained Decision Tree and Genetic Programming (GP) models from the notebook.
"""
)

# ---------------------------------------------------------
# 2. LOAD MODELS & METADATA
# ---------------------------------------------------------
tree_bundle, gp_bundle, FEATURES, TARGETS, STATIC_COLS, DYN_COLS, LAG_COLS = load_bundles()

GP_TARGET_NAME = gp_bundle.get("target_name", "Sulfate_leachate")
GP_EXPLICIT_EQ = gp_bundle.get("explicit_equation", "")

# ---------------------------------------------------------
# 3. LOAD DEFAULT ROCK
# ---------------------------------------------------------
default_rock_1 = load_rock_defaults_from_csv(
    static_cols_needed=STATIC_COLS,
)

# ---------------------------------------------------------
# 4. SIDEBAR: INPUTS
# ---------------------------------------------------------
st.sidebar.header("Rock configuration")

rock_mode = st.sidebar.radio(
    "Rock input mode",
    ["Pre-fill from Rock 1", "Manual"],
)

rock_inputs = {}
if rock_mode == "Pre-fill from Rock 1" and default_rock_1:
    st.sidebar.markdown("Using defaults inferred from Rock 1 in `all_data_cleaned.csv`.")
    for col in STATIC_COLS:
        default_val = float(default_rock_1.get(col, 0.0))
        rock_inputs[col] = st.sidebar.number_input(col, value=default_val)
else:
    st.sidebar.markdown("Enter rock characteristics manually.")
    for col in STATIC_COLS:
        rock_inputs[col] = st.sidebar.number_input(col, value=0.0)

st.sidebar.markdown("---")
st.sidebar.header("Sequence S")
n_events = st.sidebar.number_input(
    "Number of events in S",
    min_value=1,
    max_value=50,
    value=10,
    step=1,
)

events = []
for i in range(int(n_events)):
    with st.sidebar.expander(f"Event {i + 1}"):
        etype = st.selectbox(
            "Event type",
            ["rain", "snow"],
            key=f"etype_{i}",
        )
        acid = st.number_input("Acidity (aᵢ)", value=0.0, key=f"acid_{i}")
        temp = st.number_input("Temperature (tᵢ)", value=-5.0, key=f"temp_{i}")
        events.append({"event_type": etype, "acid": acid, "temp": temp})

st.sidebar.markdown("---")
st.sidebar.header("Explanations")
default_target_index = (
    TARGETS.index(GP_TARGET_NAME) if GP_TARGET_NAME in TARGETS else 0
)
target = st.sidebar.selectbox(
    "Leachate to monitor",
    options=TARGETS,
    index=max(0, default_target_index),
)

run_button = st.sidebar.button("Run prediction")

# ---------------------------------------------------------
# 5. MAIN: RUN & DISPLAY
# ---------------------------------------------------------
if run_button:
    st.subheader("Predicted leachates per event")

    pred_df, X_new = predict_leachates(
        events=events,
        rock_features=rock_inputs,
        tree_bundle=tree_bundle,
        features=FEATURES,
        targets=TARGETS,
        static_cols=STATIC_COLS,
        dyn_cols=DYN_COLS,
        lag_cols=LAG_COLS,
    )

    if pred_df.empty:
        st.warning("No events or invalid configuration.")
    else:

        st.dataframe(pred_df.style.format(precision=3))

        st.markdown("---")
        st.subheader("Model explanations")

        # Decision Tree
        st.markdown("**Decision Tree structure (truncated depth)**")
        fig, ax = plt.subplots(figsize=(18, 8))
        plot_tree(
            tree_bundle["model"],
            feature_names=FEATURES,
            filled=True,
            max_depth=3,
            fontsize=6,
            ax=ax,
        )
        st.pyplot(fig)

        # GP equation
        st.markdown(f"**GP explicit equation for {GP_TARGET_NAME} (scaled space)**")
        if GP_EXPLICIT_EQ:
            latex_eq = gp_equation_to_latex(GP_EXPLICIT_EQ, GP_TARGET_NAME)
            st.latex(latex_eq)
            st.caption(
                "This equation is learned in standardized (scaled) feature space; "
                "it corresponds to the GP model trained on the same features as the tree."
            )
        else:
            st.info("No explicit GP equation string found in `gp_bundle.pkl`.")
else:
    st.info("Configure the rock and the sequence S in the sidebar, then click **Run prediction**.")
