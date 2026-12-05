"""Shared decision boundary chart for every model page. Owner: A (docs/PROJECT_PLAN.md, Section 6).

Draws the "decision_boundary" field of a TrainResponse (built by src/ml/boundary.py):

    {"x_feature": "BMI", "y_feature": "Age",
     "x": [60 values], "y": [60 values],
     "z": [60][60] P(diabetes), with z[i][j] at (x[j], y[i]),
     "points": [{"x": 31, "y": 9, "label": 1}, ...]}      # <= 400 training rows

or None when the user didn't pick exactly 2 non-binary features.

Usage on a model page:

    result = st.session_state.get("tree_result")
    if result:
        decision_boundary_chart(result["decision_boundary"])
"""

# imports
import plotly.graph_objects as go
import streamlit as st

from components.api_client import ApiError, _fetch_features
from components.charts import CLASS_LABELS

# constants
# - the message shown when boundary is None (wording is in the plan, Section 6)
# - the probability where the prediction flips from "no" to "yes"
# - one color per class, used for BOTH the points and the shading
#   (so "red = diabetes" means the same thing everywhere on the chart)
# - chart height, to match the confusion matrix and ROC charts in charts.py (380)


NO_BOUNDARY_MESSAGE = "Decision boundary not available: please select exactly 2 non-binary features."
DECISION_THRESHOLD = 0.5
CLASS_COLORS = ["#BE188C", "#EE8742"]
CHART_HEIGHT = 380

# _axis_title(feature) -> str
def _axis_title(feature):
    """Return a readable axis title for one feature name."""
    # _fetch_features() is cached, so calling it per title is free. It's used instead of
    # get_features() so an API outage doesn't print one st.error per axis title;
    # the page's feature picker already shows that error once.
    try:
        features = _fetch_features()
    except ApiError:
        features = None

    if features:
        for feature_info in features:
            if feature_info["name"] == feature:
                return feature_info["label"]
    return feature


def _contour_trace(boundary):
    """Build the probability contour for one decision boundary dict."""
    # Use the boundary data to create a Plotly Contour trace
    return go.Contour(
        x=boundary["x"],
        y=boundary["y"],
        z=boundary["z"],
        # low P(diabetes) fades from the "No diabetes" dot color to white at the
        # threshold, then to the "Diabetes" dot color, so shading and dots match
        colorscale=[
            [0, CLASS_COLORS[0]],
            [DECISION_THRESHOLD, "white"],
            [1, CLASS_COLORS[1]],
        ],
        opacity=0.5,
        # smooth shading (confidence) plus a single line where the prediction flips
        contours=dict(
            coloring="heatmap",
            start=DECISION_THRESHOLD,
            end=DECISION_THRESHOLD,
            size=1,
        ),
        line=dict(width=2, color="black"),
        zmin = 0,
        zmax = 1,
        colorbar=dict(title="P(diabetes)"),
        hovertemplate="P(diabetes): %{z:.2f}<br>" + _axis_title(boundary["x_feature"]) + ": %{x}<br>" + _axis_title(boundary["y_feature"]) + ": %{y}<extra></extra>",
    )


# _point_traces(boundary) -> list[go.Scatter]
def _point_traces(boundary):
    """Build one scatter trace of training points per class."""
    # Split the points by class label, so each class gets its own trace
    # keys are the class numbers 0 and 1, matching point["label"]
    points_by_class = {label: [] for label in range(len(CLASS_LABELS))}
    for point in boundary["points"]:
        label = point["label"]
        points_by_class[label].append(point)

    # Create a scatter trace for each class
    traces = []
    for label, points in points_by_class.items():
        traces.append(
            go.Scatter(
                x=[point["x"] for point in points],
                y=[point["y"] for point in points],
                mode="markers",
                name=CLASS_LABELS[label],
                marker=dict(
                    color=CLASS_COLORS[label],
                    size=8,
                    # see-through, so spots where many people overlap look darker
                    opacity=0.6,
                    line=dict(width=1, color="black"),
                ),
            )
        )
    return traces

# build_boundary_figure(boundary) -> go.Figure
# Puts the contour and the point traces into one figure and sets the layout
# (title, axis titles from x_feature / y_feature, height, legend position).
# Kept separate from Streamlit on purpose: it returns a plain figure, so a test
# can check it without running a Streamlit page.
def build_boundary_figure(boundary):
    """Return the Plotly figure for a (non-None) decision boundary dict."""
    contour = _contour_trace(boundary)
    points = _point_traces(boundary)

    fig = go.Figure(data=[contour] + points)

    fig.update_layout(
        title=f"Decision boundary: {boundary['x_feature']} vs {boundary['y_feature']}",
        xaxis_title=_axis_title(boundary["x_feature"]),
        yaxis_title=_axis_title(boundary["y_feature"]),
        height=CHART_HEIGHT,
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
    )
    return fig

# decision_boundary_chart(boundary, key=None) -> None
def decision_boundary_chart(boundary, key=None):
    """Draw the shared decision boundary chart, or explain why there isn't one."""
    if boundary is None:
        st.info(NO_BOUNDARY_MESSAGE)
        return

    # build the figure and draw it
    fig = build_boundary_figure(boundary)
    st.plotly_chart(fig, key=key)

    # short caption
    st.caption("This chart shows the model's predicted probability of diabetes (shading) and the training people (points). The prediction flips from 'no' to 'yes' at the 0.5 contour line.")
