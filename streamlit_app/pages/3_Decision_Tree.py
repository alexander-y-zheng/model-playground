"""Decision tree page. Owner: C (docs/PROJECT_PLAN.md, Section 7C)."""

# Imports 
import plotly.graph_objects as go
import streamlit as st

from components.api_client import post_train
from components.charts import confusion_matrix_chart, metrics_panel, roc_chart
from components.inputs import feature_picker, split_settings
from components.intro import model_intro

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
