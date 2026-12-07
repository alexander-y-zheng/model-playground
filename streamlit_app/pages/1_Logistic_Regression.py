import streamlit as st

from components.api_client import post_train
from components.charts import confusion_matrix_chart, metrics_panel, roc_chart
from components.inputs import feature_picker, split_settings
from components.intro import model_intro
from components.boundary_chart import decision_boundary_chart

st.set_page_config(page_title="Logistic Regression · Model Playground", page_icon="🧪", layout="wide")
st.title("Logistic Regression")

model_intro(
    "Logistic Regression",
    "Logistic regression is a linear model for binary classification. It predicts the probability of a class label using a logistic function. "
    "The model is trained by finding the best-fitting parameters that minimize the difference between predicted probabilities and actual class labels.",
    try_this=[
        "What happens to the decision boundary when you add more features?",
        "How does changing the regularization strength affect the model's performance?",
        "Why might logistic regression struggle with non-linear decision boundaries?",
    ],
)

# --- Settings form: the API is only called when "Train model" is clicked -----
with st.form("logistic_form"):
    features = feature_picker(default=["BMI", "Age", "GenHlth", "HighBP"])
    test_size, seed = split_settings()

    col1, col2 = st.columns(2)
    C = col1.slider(
        "Inverse regularization strength (C)", 0.001, 100.0, 1.0, step=0.001,
        help="Smaller C shrinks the weights more, which can prevent overfitting.",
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


st.info("🚧 Coming soon. Owner: Member A (docs/PROJECT_PLAN.md, Section 7A).")
