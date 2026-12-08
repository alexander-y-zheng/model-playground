"""Naive Bayes page. Owner: D (docs/PROJECT_PLAN.md, Section 7D)."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from components.api_client import post_train
from components.boundary_chart import decision_boundary_chart
from components.charts import confusion_matrix_chart, metrics_panel, roc_chart
from components.inputs import feature_picker, split_settings
from components.intro import model_intro

# Variable Definitions
CLASS_NAMES = ["No diabetes", "Diabetes"]
SMOOTHING_OPTIONS = [float(f"1e{exp}") for exp in range(-12, 0)]
REAL_US_RATE = 0.14

st.set_page_config(page_title="Naive Bayes · Model Playground", page_icon="🧪", layout="wide")
st.title("Naive Bayes")

model_intro(
    "Naive Bayes",
    "Naive Bayes combines a **prior** (how common diabetes is) with **likelihoods** "
    "(how each feature looks within each class). It *naively* assumes the features are "
    "independent of each other once you know the class.",
    try_this=[
        "Set the prior to 0.14 (the real US rate): how does recall change, and why?",
        "Gaussian NB treats HighBP (0/1) as a bell curve. Is that reasonable? Compare with Bernoulli.",
        "Pick BMI + Age (Gaussian): why is the decision boundary curved?",
    ],
)

# Variant: outside the form so switching it updates the settings right away
variant = st.radio(
    "Variant", ["gaussian", "bernoulli"], horizontal=True, format_func=str.title,
    help="Gaussian fits a bell curve to each feature. Bernoulli treats each feature as yes/no, "
         "so it only accepts binary features.",
)
default_features = ["BMI", "Age"] if variant == "gaussian" else ["HighBP", "HighChol", "Smoker"]

# Settings form: the API is only called when "Train model" is clicked
with st.form("naive_bayes_form"):
    features = feature_picker(default=default_features)
    test_size, seed = split_settings()

    col1, col2 = st.columns(2)
    if variant == "gaussian":
        var_smoothing = col1.select_slider(
            "Variance smoothing", options=SMOOTHING_OPTIONS, value=1e-9,
            format_func=lambda value: f"{value:.0e}",
            help="A tiny amount added to every variance so no bell curve is infinitely narrow.",
        )
        alpha = 1.0
    else:
        alpha = col1.slider(
            "Alpha (smoothing)", 0.01, 10.0, 1.0,
            help="Pretends every yes/no was seen a few extra times, so no probability is exactly 0.",
        )
        var_smoothing = 1e-9

    learn_prior = col2.checkbox(
        "Learn the prior from the data", value=True,
        help="Our sample is 50/50, so the learned prior is about 0.5.",
    )
    prior = col2.slider(
        "Prior P(diabetes)", 0.01, 0.99, 0.5, step=0.01,
        help=f"Used when the box above is unchecked. The real US rate is about {REAL_US_RATE}.",
    )
    submitted = st.form_submit_button("Train model", type="primary")

if submitted:
    if not features:
        st.warning("Pick at least one feature.")
    else:
        payload = {
            "features": features,
            "test_size": test_size,
            "random_state": seed,
            "params": {
                "variant": variant,
                "var_smoothing": var_smoothing,
                "alpha": alpha,
                "prior_diabetes": None if learn_prior else prior,
            },
        }
        result = post_train("naive_bayes", payload)
        if result:
            st.session_state["naive_bayes_result"] = result

            # recall/precision for each prior tried with the same setup,
            # so the prior chart can draw a curve. A new setup starts a new curve.
            setup = (variant, tuple(sorted(features)), test_size, seed)
            if st.session_state.get("nb_prior_setup") != setup:
                st.session_state["nb_prior_setup"] = setup
                st.session_state["nb_prior_history"] = {}
            used_prior = round(result["model_details"]["class_prior"][1], 2)
            st.session_state["nb_prior_history"][used_prior] = {
                "recall": result["metrics"]["recall"],
                "precision": result["metrics"]["precision"],
            }

# Results: read from session state so they survive reruns
result = st.session_state.get("naive_bayes_result")
if not result:
    st.info("Choose features and settings, then click **Train model**.")
    st.stop()

# Shared panels (same on every model page)
metrics_panel(result["metrics"], cached=result.get("cached", False))
col1, col2 = st.columns(2)
with col1:
    confusion_matrix_chart(result["confusion_matrix"])
with col2:
    roc_chart(result["roc_curve"], result["metrics"]["roc_auc"])

st.subheader("Decision boundary")
decision_boundary_chart(result.get("decision_boundary"), key="naive_bayes_decision_boundary")

st.divider()
details = result["model_details"]

# 1. Gaussian: one bell curve per class for the chosen feature
if details.get("gaussian"):
    st.subheader("What the model learned: a bell curve per class")
    gaussian = details["gaussian"]
    feature = st.selectbox("Feature", list(gaussian), key="nb_gaussian_feature")
    means = gaussian[feature]["mean"]
    variances = gaussian[feature]["var"]
    stds = [np.sqrt(v) for v in variances]

    low = min(m - 4 * s for m, s in zip(means, stds))
    high = max(m + 4 * s for m, s in zip(means, stds))
    x = np.linspace(low, high, 300)

    fig = go.Figure()
    for i, name in enumerate(CLASS_NAMES):
        density = np.exp(-((x - means[i]) ** 2) / (2 * variances[i])) / np.sqrt(2 * np.pi * variances[i])
        fig.add_trace(go.Scatter(x=x, y=density, mode="lines",
                                 name=f"{name} (mean {means[i]:.1f})"))

    fig.update_layout(title=f"P({feature} | class)", xaxis_title=feature,
                      yaxis_title="Density", height=400,
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig)
    st.caption("Where the curves pull apart, this feature helps tell the classes apart. "
               "Yes/no features like HighBP get squeezed into a bell curve, which is what "
               "Bernoulli fixes.")

# 2. Bernoulli: P(feature = yes) in each class
if details.get("bernoulli"):
    st.subheader("What the model learned: how often each answer is yes")
    rows = details["bernoulli"]
    names = [row["feature"] for row in rows]
    fig = go.Figure([
        go.Bar(name=CLASS_NAMES[0], x=names, y=[row["p_given_no"] for row in rows]),
        go.Bar(name=CLASS_NAMES[1], x=names, y=[row["p_given_yes"] for row in rows]),
    ])
    fig.update_layout(barmode="group", title="P(feature = yes | class)",
                      yaxis_tickformat=".0%", yaxis_range=[0, 1], height=400,
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig)
    st.caption("A big gap between the two bars means that answer is strong evidence for one class.")

# 3. The prior and what it does to recall
st.subheader("The prior")
col3, col4 = st.columns(2)

with col3:
    class_prior = details["class_prior"]
    fig = go.Figure(go.Bar(x=CLASS_NAMES, y=class_prior,
                           text=[f"{p:.0%}" for p in class_prior], textposition="auto"))
    fig.update_layout(title="Prior used by this model", yaxis_tickformat=".0%",
                      yaxis_range=[0, 1], height=400)
    st.plotly_chart(fig)
    st.caption("What the model assumes before looking at any feature.")

with col4:
    history = st.session_state.get("nb_prior_history", {})
    priors = sorted(history)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=priors, y=[history[p]["recall"] for p in priors],
                             mode="lines+markers", name="Recall"))
    fig.add_trace(go.Scatter(x=priors, y=[history[p]["precision"] for p in priors],
                             mode="lines+markers", name="Precision"))
    fig.add_vline(x=REAL_US_RATE, line_dash="dash", line_color="gray",
                  annotation_text=f"real US rate ({REAL_US_RATE})")
    fig.update_layout(title="Your experiments: prior vs. recall and precision",
                      xaxis_title="Prior P(diabetes)", xaxis_range=[0, 1],
                      yaxis_tickformat=".0%", yaxis_range=[0, 1], height=400,
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig)
    if len(priors) < 2:
        st.caption("Uncheck 'Learn the prior', try a few different priors, and train again "
                   "to draw the curve.")
    else:
        st.caption("A lower prior makes the model more cautious about predicting diabetes, "
                   "so it catches fewer real cases (recall drops).")