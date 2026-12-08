"""Shared result panels for every model page. Owner: C (docs/PROJECT_PLAN.md, Section 6).

    result = st.session_state.get("tree_result")
    if result:
        metrics_panel(result["metrics"], cached=result["cached"])
        col1, col2 = st.columns(2)
        with col1:
            confusion_matrix_chart(result["confusion_matrix"])
        with col2:
            roc_chart(result["roc_curve"], result["metrics"]["roc_auc"])
"""

import plotly.graph_objects as go
import streamlit as st

CLASS_LABELS = ["No diabetes", "Diabetes"]
OVERFIT_GAP = 0.10  # train accuracy this much above test accuracy → show a warning


def metrics_panel(metrics: dict, cached: bool = False) -> None:
    """One row of st.metric tiles, including train vs. test accuracy.

    metrics: the TrainResponse "metrics" dict
        {accuracy, train_accuracy, precision, recall, f1, roc_auc}
    cached: pass result["cached"] to show the "⚡ cached" badge.
    """
    gap = metrics["train_accuracy"] - metrics["accuracy"]
    cols = st.columns(6)
    cols[0].metric("Test accuracy", f"{metrics['accuracy']:.1%}",
                   help="Share of test-set people the model labels correctly.")
    cols[1].metric("Train accuracy", f"{metrics['train_accuracy']:.1%}",
                   delta=f"{gap:+.1%} vs. test", delta_color="off",
                   help="Accuracy on the data the model trained on. "
                   "Much higher than test accuracy means overfitting.")
    cols[2].metric("Precision", f"{metrics['precision']:.1%}",
                   help="Of the people predicted to have diabetes, how many actually do.")
    cols[3].metric("Recall", f"{metrics['recall']:.1%}",
                   help="Of the people who actually have diabetes, how many the model catches.")
    cols[4].metric("F1", f"{metrics['f1']:.3f}",
                   help="Balance of precision and recall (1.0 is perfect).")
    cols[5].metric("ROC AUC", f"{metrics['roc_auc']:.3f}",
                   help="How well the model ranks people by risk (0.5 = coin flip, 1.0 = perfect).")

    if gap > OVERFIT_GAP:
        st.warning(
            f"Train accuracy is {gap:.0%} higher than test accuracy: "
            "the model may be memorizing the training data (overfitting)."
        )
    if cached:
        st.caption("⚡ cached: these settings were trained before, so the result came back instantly.")


def confusion_matrix_chart(cm: list[list[int]], key: str | None = None) -> None:
    """Plotly heatmap of [[TN, FP], [FN, TP]]."""
    names = [["True negatives", "False positives"], ["False negatives", "True positives"]]
    text = [[f"{names[i][j]}<br><b>{cm[i][j]}</b>" for j in range(2)] for i in range(2)]

    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=[f"Predicted: {label}" for label in CLASS_LABELS],
            y=[f"Actual: {label}" for label in CLASS_LABELS],
            text=text,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")  # "Actual: No diabetes" on top
    fig.update_layout(title="Confusion matrix (test set)", height=380, margin=dict(t=50, b=10))
    st.plotly_chart(fig, key=key)


def roc_chart(roc_curve: dict, auc: float, key: str | None = None) -> None:
    """Plotly ROC curve from {"fpr": [...], "tpr": [...]}, with a coin-flip diagonal."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=roc_curve["fpr"],
            y=roc_curve["tpr"],
            mode="lines",
            name=f"Model (AUC = {auc:.3f})",
            hovertemplate="False positive rate: %{x:.2f}<br>True positive rate: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Coin flip (AUC = 0.5)",
            line=dict(dash="dash", color="gray"), hoverinfo="skip",
        )
    )
    fig.update_layout(
        title=f"ROC curve (AUC = {auc:.3f})",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate (recall)",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.02]),
        legend=dict(x=0.55, y=0.08),
        height=380,
        margin=dict(t=50, b=10),
    )
    st.plotly_chart(fig, key=key)
