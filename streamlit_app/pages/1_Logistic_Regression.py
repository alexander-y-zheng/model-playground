import plotly.graph_objects as go
import streamlit as st

from components.api_client import post_train
from components.charts import confusion_matrix_chart, metrics_panel, roc_chart
from components.inputs import feature_picker, split_settings
from components.intro import model_intro
from components.boundary_chart import CLASS_COLORS, decision_boundary_chart

# C values for the slider, evenly spaced on a log scale (1-2-5 steps per power of 10).
# A plain slider from 0.001 to 100 would spend almost all its length above 1,
# where nothing interesting happens; this way each power of 10 gets equal room.
C_OPTIONS = [
    0.001, 0.002, 0.005,
    0.01, 0.02, 0.05,
    0.1, 0.2, 0.5,
    1.0, 2.0, 5.0,
    10.0, 20.0, 50.0,
    100.0,
]

# coefficient bar colors, matching the decision boundary chart:
# the "Diabetes" color raises risk, the "No diabetes" color lowers it
RAISES_RISK_COLOR = CLASS_COLORS[1]
LOWERS_RISK_COLOR = CLASS_COLORS[0]
DROPPED_COLOR = "lightgray"

st.set_page_config(page_title="Logistic Regression · Model Playground", page_icon="🧪", layout="wide")
st.title("Logistic Regression")

model_intro(
    "Logistic Regression",
    "Logistic regression is a linear model for binary classification. It predicts the probability of a class label using a logistic function. "
    "The model is trained by finding the best-fitting parameters that minimize the difference between predicted probabilities and actual class labels.",
    try_this=[
        "Add Smoker and PhysActivity, then set penalty = L1 and C = 0.01: "
        "which coefficients become exactly 0?",
        "Slide the threshold to 0.3: what happens to recall?",
        "Pick BMI + Age: notice the decision boundary is a straight line.",
    ],
)

# --- Settings form: the API is only called when "Train model" is clicked -----
with st.form("logistic_form"):
    features = feature_picker(default=["BMI", "Age", "GenHlth", "HighBP"])
    test_size, seed = split_settings()

    col1, col2 = st.columns(2)
    # select_slider snaps to the values in C_OPTIONS, so the slider is logarithmic
    C = col1.select_slider(
        "Inverse regularization strength (C)",
        options=C_OPTIONS,
        value=1.0,
        format_func=lambda c: f"{c:g}",  # shows 0.001 and 100, not 0.001000 and 100.0
        help="Smaller C shrinks the weights more, which can prevent overfitting. "
        "Each step multiplies C by about 2-2.5x.",
    )
    penalty = col2.radio(
        "Penalty type", ["l1", "l2"], horizontal=True,
        help="l1 regularization (Lasso) can lead to sparse models, while l2 regularization (Ridge) can help with multicollinearity.",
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
            "params": {"C": C, "penalty": penalty},
        }
        result = post_train("logistic", payload)
        if result:
            st.session_state["logistic_result"] = result


# --- Results section: only show if the model has been trained -----
result = st.session_state.get("logistic_result")
if not result:
    st.info("Choose features and hyperparameters, then click 'Train model' to see the results.")
    st.stop()

# shared panels
metrics_panel(result["metrics"], cached=result.get("cached", False))
col1, col2 = st.columns(2)
with col1:
    confusion_matrix_chart(result["confusion_matrix"])
with col2:
    roc_chart(result["roc_curve"], result["metrics"]["roc_auc"])

st.subheader("Decision boundary")
decision_boundary_chart(result.get("decision_boundary"), key="logistic_decision_boundary")

st.divider()
details = result["model_details"]

# --- 1. Coefficients: how much each feature pushes the prediction ------------
st.subheader("Feature weights (coefficients)")

# the API sorts biggest effect first; Plotly draws bars bottom-up, so reverse
# the list to put the biggest bar on top
coefficients = details["coefficients"][::-1]
values = [item["value"] for item in coefficients]
bar_colors = [
    RAISES_RISK_COLOR if value > 0 else LOWERS_RISK_COLOR if value < 0 else DROPPED_COLOR
    for value in values
]

fig = go.Figure(
    go.Bar(
        x=values,
        y=[item["feature"] for item in coefficients],
        orientation="h",
        marker_color=bar_colors,
        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    )
)
fig.add_vline(x=0, line_color="gray")
fig.update_layout(
    title="Weight per feature (standardized units)",
    xaxis_title="← lowers diabetes risk · raises diabetes risk →",
    height=max(250, 40 * len(coefficients) + 120),  # taller when there are more features
    margin=dict(t=50, b=10),
)
st.plotly_chart(fig, key="logistic_coefficients")

caption = (
    "Features were scaled to the same units before training, so bar lengths can be compared: "
    "a weight of 0.5 means one standard deviation more of that feature raises the "
    f"log-odds of diabetes by 0.5. Intercept (starting point): {details['intercept']:.3f}."
)
dropped = [item["feature"] for item in details["coefficients"] if item["value"] == 0]
if dropped:
    caption += f" **Dropped by regularization (weight exactly 0):** {', '.join(dropped)}."
st.caption(caption)

st.divider()

# --- 2. Threshold: trade precision against recall ------------------------------
# This slider is outside the form and only reads from session state, so moving
# it redraws the charts instantly without retraining the model.
st.subheader("Decision threshold")
st.markdown(
    "The model outputs a probability. The **threshold** is the cutoff above which a person "
    "is labeled *diabetes*. The metrics at the top of the page use 0.5."
)

curve = details["threshold_curve"]
thresholds = [point["threshold"] for point in curve]

# select_slider over the exact thresholds the API computed, so the chosen value
# always matches an entry in the curve (no 0.30000000000000004 surprises)
threshold = st.select_slider(
    "Threshold",
    options=thresholds,
    value=0.5,
    format_func=lambda t: f"{t:.2f}",
    key="logistic_threshold",
)
point = curve[thresholds.index(threshold)]

col1, col2, col3 = st.columns(3)
col1.metric("Precision", f"{point['precision']:.1%}",
            help="Of the people labeled diabetes at this threshold, how many actually have it.")
col2.metric("Recall", f"{point['recall']:.1%}",
            help="Of the people who actually have diabetes, how many this threshold catches.")
col3.metric("People labeled diabetes", point["tp"] + point["fp"],
            help="Lower thresholds label more people as diabetes.")

col1, col2 = st.columns(2)

# precision and recall at every threshold, with the chosen one marked
with col1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=thresholds, y=[p["precision"] for p in curve],
                             mode="lines+markers", name="Precision"))
    fig.add_trace(go.Scatter(x=thresholds, y=[p["recall"] for p in curve],
                             mode="lines+markers", name="Recall"))
    fig.add_vline(x=threshold, line_dash="dash", line_color="gray",
                  annotation_text=f"threshold = {threshold:.2f}")
    fig.update_layout(
        title="Precision and recall vs. threshold",
        xaxis_title="Threshold",
        yaxis_title="Score",
        yaxis_tickformat=".0%",
        yaxis_range=[0, 1.05],
        height=380,
        margin=dict(t=50, b=10),
        legend=dict(orientation="h", y=-0.25),
    )
    st.plotly_chart(fig, key="logistic_threshold_curve")

# the confusion matrix at the chosen threshold, from the counts the API stored
with col2:
    confusion_matrix_chart(
        [[point["tn"], point["fp"]], [point["fn"], point["tp"]]],
        key="logistic_threshold_confusion_matrix",
    )

st.caption(
    "Lower the threshold to catch more people with diabetes (recall goes up), "
    "at the cost of more false alarms (precision goes down)."
)
