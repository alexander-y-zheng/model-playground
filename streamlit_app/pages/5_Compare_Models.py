"""Compare Models page. Owner: C (docs/PROJECT_PLAN.md, Section 7, stretch)."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.api_client import compare_runs, get_runs
from components.intro import model_intro

st.set_page_config(page_title="Compare Models · Model Playground", page_icon="🧪", layout="wide")
st.title("Compare Models")

MODEL_NAMES = {
    "logistic": "Logistic Regression",
    "knn": "KNN",
    "tree": "Decision Tree",
    "naive_bayes": "Naive Bayes",
}
COMPARE_METRICS = {"accuracy": "Accuracy", "recall": "Recall", "f1": "F1", "roc_auc": "ROC AUC"}
MAX_SELECTED = 10  # matches MAX_COMPARE in src/routes/runs.py

model_intro(
    "model comparison",
    "Every model you train on the other pages is saved as a **run**. Pick two or more "
    "runs below to see their test-set scores side by side. Compare runs that used the "
    "same features to see which *model* does better, or the same model with different "
    "settings to see what each setting changes.",
    try_this=[
        "Train a Decision Tree and a KNN on the same features: which has the higher recall?",
        "Compare a depth-4 tree with a depth-20 tree: which scores better on the test set?",
        "Which model gets the highest ROC AUC using only BMI + Age?",
    ],
)

# --- Pick which runs to show ---------------------------------------------------
filter_label = st.selectbox("Show runs from", ["All models", *MODEL_NAMES.values()])
model_type = next((key for key, name in MODEL_NAMES.items() if name == filter_label), None)

runs = get_runs(model_type=model_type, limit=100)
if runs is None:
    st.stop()  # get_runs already showed the error
if not runs:
    st.info("No runs yet. Train a model on one of the model pages, then come back here.")
    st.stop()


def short_params(params: dict) -> str:
    """{"max_depth": 4, "criterion": "gini"} -> "max_depth=4, criterion=gini"."""
    return ", ".join(f"{name}={value}" for name, value in params.items())


table = pd.DataFrame(
    [
        {
            "Run": run["run_id"],
            "Model": MODEL_NAMES.get(run["model_type"], run["model_type"]),
            "Features": ", ".join(run["features"]),
            "Settings": short_params(run["params"]),
            **{label: run["metrics"][key] for key, label in COMPARE_METRICS.items()},
            "Trained": run["created_at"],
        }
        for run in runs
    ]
)

st.subheader("Past runs")
st.caption(f"Tick the box at the start of each row to select runs (2 to {MAX_SELECTED}).")
event = st.dataframe(
    table,
    hide_index=True,
    on_select="rerun",
    selection_mode="multi-row",
    key="runs_table",
    column_config={
        label: st.column_config.NumberColumn(format="%.3f") for label in COMPARE_METRICS.values()
    },
)

selected_ids = [int(table.iloc[row]["Run"]) for row in event.selection.rows if row < len(table)]
if len(selected_ids) < 2:
    st.info("Select at least 2 runs to compare them.")
    st.stop()
if len(selected_ids) > MAX_SELECTED:
    st.warning(f"Select at most {MAX_SELECTED} runs so the chart stays readable.")
    st.stop()

compared = compare_runs(selected_ids)
if not compared:
    st.stop()  # compare_runs already showed the error

# --- Grouped bar chart of the main metrics --------------------------------------
st.divider()
st.subheader("Side by side")
labels = [f"#{run['run_id']} {MODEL_NAMES.get(run['model_type'], run['model_type'])}" for run in compared]

fig = go.Figure(
    [
        go.Bar(
            name=label,
            x=list(COMPARE_METRICS.values()),
            y=[run["metrics"][key] for key in COMPARE_METRICS],
            text=[f"{run['metrics'][key]:.2f}" for key in COMPARE_METRICS],
            textposition="outside",
        )
        for label, run in zip(labels, compared)
    ]
)
fig.update_layout(
    barmode="group",
    title="Test-set metrics",
    yaxis=dict(range=[0, 1.1], tickformat=".0%"),
    height=420,
    legend=dict(orientation="h", y=-0.15),
)
st.plotly_chart(fig, key="compare_metrics_chart")

# One line per metric naming the best run
best_lines = []
for key, metric_label in COMPARE_METRICS.items():
    best_label, best_run = max(zip(labels, compared), key=lambda pair: pair[1]["metrics"][key])
    best_lines.append(f"- **{metric_label}:** {best_label} ({best_run['metrics'][key]:.3f})")
st.markdown("**Best on each metric**\n" + "\n".join(best_lines))

# --- Full details, one column per run --------------------------------------------
with st.expander("All settings and metrics"):
    details = pd.DataFrame(
        {
            label: {
                "Model": MODEL_NAMES.get(run["model_type"], run["model_type"]),
                "Features": ", ".join(run["features"]),
                "Settings": short_params(run["params"]),
                "Test size": f"{run['test_size']:.0%}",
                "Seed": str(run["random_state"]),
                "Test accuracy": f"{run['metrics']['accuracy']:.3f}",
                "Train accuracy": f"{run['metrics']['train_accuracy']:.3f}",
                "Precision": f"{run['metrics']['precision']:.3f}",
                "Recall": f"{run['metrics']['recall']:.3f}",
                "F1": f"{run['metrics']['f1']:.3f}",
                "ROC AUC": f"{run['metrics']['roc_auc']:.3f}",
                "Training time": f"{run['duration_ms']:.0f} ms",
            }
            for label, run in zip(labels, compared)
        }
    )
    st.dataframe(details)

if len({frozenset(run["features"]) for run in compared}) > 1:
    st.caption(
        "⚠️ These runs used different features, so differences can come from the features "
        "as well as the models."
    )
