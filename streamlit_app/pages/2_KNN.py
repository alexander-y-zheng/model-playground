"""K-Nearest Neighbors model page. Owner: B."""

import plotly.graph_objects as go
import streamlit as st

from components.api_client import post_train
from components.boundary_chart import decision_boundary_chart
from components.charts import (
    confusion_matrix_chart,
    metrics_panel,
    roc_chart,
)
from components.inputs import feature_picker, split_settings
from components.intro import model_intro


# --------------------------------------------------
# Page setup and introduction
# --------------------------------------------------

st.set_page_config(
    page_title="KNN · Model Playground",
    page_icon="🧪",
    layout="wide",
)

st.title("K-Nearest Neighbors")

model_intro(
    title="How K-Nearest Neighbors works",
    explanation=(
        "K-Nearest Neighbors (KNN) predicts whether someone has diabetes "
        "by looking at the k most similar observations in the training data. "
        "It assigns a prediction based on the classes of those neighbors. "
        "A small k makes the model more sensitive to individual observations, "
        "while a larger k generally produces smoother predictions. "
        "Because KNN relies on distances, scaling the features is especially important."
    ),
    try_this=[
        "Compare a small k (such as 1 or 3) with a larger k (such as 25 or 49).",
        "Compare Euclidean and Manhattan distance metrics.",
        "Toggle feature scaling and compare the resulting performance.",
    ],
)


# --------------------------------------------------
# Model configuration form
# --------------------------------------------------

with st.form("knn_form"):
    st.subheader("Configure your model")

    features = feature_picker(default=["BMI", "Age"])
    test_size, seed = split_settings()

    st.markdown("**KNN parameters**")

    k = st.slider(
        "Number of neighbors (k)",
        min_value=1,
        max_value=50,
        value=5,
        step=1,
        help="The number of nearest training observations used to make each prediction.",
    )

    metric = st.selectbox(
        "Distance metric",
        options=["euclidean", "manhattan"],
        index=0,
        help="Euclidean measures straight-line distance. Manhattan measures distance along feature dimensions.",
    )

    weights = st.selectbox(
        "Neighbor weights",
        options=["uniform", "distance"],
        index=0,
        help="Uniform gives every neighbor equal influence. Distance gives closer neighbors more influence.",
    )

    scale = st.checkbox(
        "Scale features using StandardScaler",
        value=True,
        help="Standardization puts features on comparable scales before calculating distances.",
    )

    submitted = st.form_submit_button(
        "Train model",
        type="primary",
        use_container_width=True,
    )


# --------------------------------------------------
# Submit training request
# --------------------------------------------------

if submitted:
    if not features:
        st.error("Please select at least one feature.")
    else:
        payload = {
            "features": features,
            "test_size": test_size,
            "random_state": seed,
            "params": {
                "n_neighbors": k,
                "metric": metric,
                "weights": weights,
                "scale": scale,
            },
        }

        # Remove the previous result so a failed request does not leave
        # an old result displayed as though it came from this submission.
        st.session_state.pop("knn_result", None)

        response = post_train("knn", payload)

        if response is not None:
            st.session_state["knn_result"] = response


# --------------------------------------------------
# Display training results
# --------------------------------------------------

result = st.session_state.get("knn_result")

if result:
    st.divider()
    st.header("Model results")

    # Shared performance metrics
    metrics_panel(
        result["metrics"],
        cached=result.get("cached", False),
    )

    # Shared confusion matrix and ROC curve
    col1, col2 = st.columns(2)

    with col1:
        confusion_matrix_chart(
            result["confusion_matrix"],
            key="knn_confusion_matrix",
        )

    with col2:
        roc_chart(
            result["roc_curve"],
            result["metrics"]["roc_auc"],
            key="knn_roc_curve",
        )

    # Shared decision boundary visualization
    st.subheader("Decision boundary")
    decision_boundary_chart(
        result.get("decision_boundary"),
        key="knn_decision_boundary",
    )

    # --------------------------------------------------
    # KNN-specific visualizations
    # --------------------------------------------------

    st.divider()
    st.header("KNN-specific analysis")

    model_details = result.get("model_details", {})

    # Chart 1: Training and testing accuracy across k values
    k_curve = model_details.get("k_curve", [])

    if k_curve:
        k_values = [item["k"] for item in k_curve]
        train_accuracies = [
            item["train_accuracy"] for item in k_curve
        ]
        test_accuracies = [
            item["test_accuracy"] for item in k_curve
        ]

        fig_k = go.Figure()

        fig_k.add_trace(
            go.Scatter(
                x=k_values,
                y=train_accuracies,
                mode="lines+markers",
                name="Training accuracy",
            )
        )

        fig_k.add_trace(
            go.Scatter(
                x=k_values,
                y=test_accuracies,
                mode="lines+markers",
                name="Testing accuracy",
            )
        )

        fig_k.add_vline(
            x=result["params"]["n_neighbors"],
            line_dash="dash",
            line_color="gray",
            annotation_text="Selected k",
        )

        fig_k.update_layout(
            title="Accuracy across different k values",
            xaxis_title="Number of neighbors (k)",
            yaxis_title="Accuracy",
            yaxis=dict(range=[0, 1]),
            height=400,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
            ),
        )

        st.plotly_chart(
            fig_k,
            use_container_width=True,
            key="knn_accuracy_curve",
        )

        st.caption(
            "This chart compares training and testing accuracy for different "
            "values of k. A large gap between the two can indicate overfitting."
        )
    else:
        st.info("Accuracy-by-k data is not available for this run.")

    # Chart 2: Training feature ranges
    feature_ranges = model_details.get("feature_ranges", [])

    if feature_ranges:
        range_features = [
            item["feature"] for item in feature_ranges
        ]
        range_widths = [
            item["max"] - item["min"] for item in feature_ranges
        ]
        range_customdata = [
            [item["min"], item["max"]]
            for item in feature_ranges
        ]

        fig_ranges = go.Figure(
            go.Bar(
                x=range_widths,
                y=range_features,
                orientation="h",
                customdata=range_customdata,
                hovertemplate=(
                    "Feature: %{y}<br>"
                    "Minimum: %{customdata[0]:.2f}<br>"
                    "Maximum: %{customdata[1]:.2f}<br>"
                    "Range width: %{x:.2f}"
                    "<extra></extra>"
                ),
            )
        )

        fig_ranges.update_layout(
            title="Observed feature ranges in training data",
            xaxis_title="Range width (maximum − minimum)",
            yaxis_title="Feature",
            height=max(400, len(feature_ranges) * 25),
            showlegend=False,
        )

        st.plotly_chart(
            fig_ranges,
            use_container_width=True,
            key="knn_feature_ranges",
        )

        st.caption(
            "Each bar shows the difference between a feature's maximum and "
            "minimum training values. Feature units differ, so range widths "
            "should not be compared directly across different features."
        )
    else:
        st.info("Feature range data is not available for this run.")

    # --------------------------------------------------
    # Model configuration summary
    # --------------------------------------------------

    st.divider()
    st.subheader("Run configuration")

    config_col1, config_col2, config_col3, config_col4 = st.columns(4)

    with config_col1:
        st.metric(
            "Selected k",
            result["params"]["n_neighbors"],
        )

    with config_col2:
        st.metric(
            "Distance metric",
            result["params"]["metric"].capitalize(),
        )

    with config_col3:
        st.metric(
            "Neighbor weights",
            result["params"]["weights"].capitalize(),
        )

    with config_col4:
        st.metric(
            "Feature scaling",
            "Enabled" if model_details.get("scaled") else "Disabled",
        )

    st.caption(
        f"Features: {', '.join(result['features'])} "
        f"| Training rows: {result['n_train']:,} "
        f"| Testing rows: {result['n_test']:,}"
    )

else:
    st.info("Configure your KNN model above and select **Train model** to see results.")
