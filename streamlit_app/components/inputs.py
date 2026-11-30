"""Shared form inputs for every model page. Owner: C (docs/PROJECT_PLAN.md, Section 6).

Use these inside the page's st.form, so the API is only called on "Train model":

    with st.form("tree_form"):
        features = feature_picker(default=["BMI", "Age"])
        test_size, seed = split_settings()
        ...
"""

import pandas as pd
import streamlit as st

from components.api_client import get_features


def feature_picker(
    default: list[str] | None = None,
    allowed_kinds: list[str] | None = None,
    key: str | None = None,
) -> list[str]:
    """Multiselect of dataset features, showing readable labels.

    default: feature names selected at first load, e.g. ["BMI", "Age"].
    allowed_kinds: only offer these kinds, e.g. ["binary"] for Bernoulli Naive Bayes.
        Kinds are "binary", "ordinal", "count" and "continuous".
    Returns the selected feature *names* (what the API expects).
    """
    features = get_features()
    if not features:
        # get_features() already showed the error; keep the page usable.
        return list(default or [])

    if allowed_kinds:
        features = [f for f in features if f["kind"] in allowed_kinds]
    by_name = {f["name"]: f for f in features}
    default = [name for name in (default or []) if name in by_name]

    selected = st.multiselect(
        "Features",
        options=list(by_name),
        default=default,
        format_func=lambda name: f"{by_name[name]['label']} ({name})",
        help="The survey answers the model learns from. "
        "Pick exactly 2 non-binary features (e.g. BMI + Age) to see the decision boundary.",
        key=key,
    )

    with st.expander("What do these features mean?"):
        table = pd.DataFrame(features)[["name", "label", "kind", "description"]]
        st.dataframe(table, hide_index=True)

    return selected


def split_settings(key: str | None = None) -> tuple[float, int]:
    """Test-set size slider and random seed input. Returns (test_size, random_state)."""
    prefix = f"{key}_" if key else ""
    col1, col2 = st.columns(2)
    with col1:
        test_size = st.slider(
            "Test set size",
            min_value=0.1,
            max_value=0.5,
            value=0.2,
            step=0.05,
            help="Share of rows held back to measure accuracy on data the model hasn't seen.",
            key=f"{prefix}test_size" if key else None,
        )
    with col2:
        seed = st.number_input(
            "Random seed",
            min_value=0,
            value=42,
            step=1,
            help="Controls the train/test split. Same seed + same settings = same result.",
            key=f"{prefix}seed" if key else None,
        )
    return float(test_size), int(seed)
