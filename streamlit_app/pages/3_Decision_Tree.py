"""Decision tree page. Owner: C (docs/PROJECT_PLAN.md, Section 7C)."""

# Imports
import plotly.graph_objects as go
import streamlit as st

from components.api_client import post_train
from components.charts import confusion_matrix_chart, metrics_panel, roc_chart
from components.inputs import feature_picker, split_settings
from components.intro import model_intro
from components.boundary_chart import decision_boundary_chart

st.set_page_config(page_title="Decision Tree · Model Playground", page_icon="🧪", layout="wide")
st.title("Decision Tree")

model_intro(
    "a Decision Tree",
    "A decision tree is a flowchart: each question splits the data on one feature, "
    "and each leaf gives a prediction. Trees are easy to read, but deep trees can "
    "memorize the training data (**overfitting**).",
    try_this=[
        "Set max depth = 20: why is train accuracy almost 100% but test accuracy lower?",
        "Which feature does the tree split on first?",
        "Pick BMI + Age: why is the decision boundary made of rectangles?",
    ],
)

# --- Settings form: the API is only called when "Train model" is clicked -----
with st.form("tree_form"):
    features = feature_picker(default=["BMI", "Age", "GenHlth", "HighBP"])
    test_size, seed = split_settings()

    col1, col2, col3 = st.columns(3)
    max_depth = col1.slider(
        "Max depth", 1, 20, 4,
        help="How many questions deep the tree can go. Deeper trees can overfit.",
    )
    min_samples_leaf = col2.slider(
        "Min samples per leaf", 1, 200, 1,
        help="Fewest training rows allowed in a leaf. Bigger values make a simpler tree.",
    )
    criterion = col3.radio(
        "Split criterion", ["gini", "entropy"], horizontal=True,
        help="How the tree scores a possible question: Gini impurity or entropy.",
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
                "max_depth": max_depth,
                "min_samples_leaf": min_samples_leaf,
                "criterion": criterion,
            },
        }
        result = post_train("tree", payload)
        if result:
            st.session_state["tree_result"] = result

# --- Results: read from session state so they survive reruns ------------------
result = st.session_state.get("tree_result")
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
decision_boundary_chart(result.get("decision_boundary"), key="tree_decision_boundary")

st.divider()
details = result["model_details"]

# 1. The tree itself
st.subheader("The tree")
caption = f"{details['n_leaves']} leaves, depth {details['actual_depth']}."
if details["actual_depth"] > 4:
    caption += " The diagram shows the top 4 levels so it stays readable."
st.caption(caption)
st.graphviz_chart(details["tree_dot"])

col3, col4 = st.columns(2)

# 2. Train vs. test accuracy across depths: the overfitting gap
with col3:
    curve = details["depth_curve"]
    depths = [point["depth"] for point in curve]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=depths, y=[p["train_accuracy"] for p in curve],
                             mode="lines+markers", name="Train accuracy"))
    fig.add_trace(go.Scatter(x=depths, y=[p["test_accuracy"] for p in curve],
                             mode="lines+markers", name="Test accuracy"))
    chosen_depth = result.get("params", {}).get("max_depth")
    if chosen_depth:
        fig.add_vline(x=chosen_depth, line_dash="dash", line_color="gray",
                      annotation_text=f"your depth ({chosen_depth})")
    fig.update_layout(title="Accuracy vs. tree depth", xaxis_title="Max depth",
                      yaxis_title="Accuracy", yaxis_tickformat=".0%", height=400,
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig)
    st.caption("Where the lines pull apart, the tree is memorizing the training data.")

# 3. Feature importance
with col4:
    importances = details["feature_importances"][::-1]  # biggest bar on top
    fig = go.Figure(go.Bar(x=[i["value"] for i in importances],
                           y=[i["feature"] for i in importances], orientation="h"))
    fig.update_layout(title="Feature importance", xaxis_title="Share of the tree's decisions",
                      xaxis_tickformat=".0%", height=400)
    st.plotly_chart(fig)
    st.caption("How much each feature's questions improved the tree's predictions.")
