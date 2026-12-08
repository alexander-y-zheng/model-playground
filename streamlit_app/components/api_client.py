"""HTTP client for the FastAPI backend. Owner: C (docs/PROJECT_PLAN.md, Section 6).

get_health() was added by A for the Home page. Every other function returns the
parsed JSON on success, or shows an st.error box and returns None on failure.
"""

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
TIMEOUT_SECONDS = 30  # training requests can take a few seconds
HEALTH_TIMEOUT_SECONDS = 5  # health check should answer instantly; keeps Home fast if the API hangs

API_DOWN_MESSAGE = (
    f"Can't reach the API at {API_URL}. "
    "Start it in another terminal with `uvicorn main:app --reload`, then try again."
)


class ApiError(Exception):
    """Raised when the API returns an error response."""


def get_health() -> dict | None:
    """Return the API's /health response, or None if the API isn't reachable."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=HEALTH_TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None

def _error_detail(response: requests.Response) -> str:
    """Turn an error response into one readable sentence."""
    try:
        detail = response.json().get("detail", "")
    except ValueError:
        return response.text or response.reason

    if isinstance(detail, list):
        messages = []
        for error in detail:
            location = ".".join(str(part) for part in error.get("loc", [])[1:])
            message = error.get("msg", "invalid value")
            messages.append(f"{location}: {message}" if location else message)
        return "; ".join(messages)
    return str(detail)

def _request(method: str, path: str, **kwargs):
    """Send a request; raise ApiError with a readable message if it fails."""
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=TIMEOUT_SECONDS, **kwargs)
    except requests.ConnectionError:
        raise ApiError(API_DOWN_MESSAGE)
    except requests.Timeout:
        raise ApiError(f"The API took longer than {TIMEOUT_SECONDS} s to answer {path}.")
    except requests.RequestException as error:
        raise ApiError(f"Request to {path} failed: {error}")

    if response.status_code >= 400:
        raise ApiError(f"API error {response.status_code}: {_error_detail(response)}")
    return response.json()

@st.cache_data(ttl=300, show_spinner=False)
def _fetch_features() -> list[dict]:
    # The feature list never changes while the app runs, so cache it for 5 minutes.
    # Errors raise instead of returning, so a failed call isn't cached.
    return _request("GET", "/features")


def get_features() -> list[dict] | None:
    """Feature metadata from GET /features.

    Each item: {"name", "label", "description", "kind", "min_value", "max_value"}.
    """
    try:
        return _fetch_features()
    except ApiError as error:
        st.error(str(error))
        return None


def post_train(model_type: str, payload: dict) -> dict | None:
    """Train a model via POST /train/<model_type> and return the TrainResponse.

    model_type: "logistic" | "knn" | "tree" | "naive_bayes"
    payload: {"features": [...], "test_size": 0.2, "random_state": 42, "params": {...}}

    Save the result in st.session_state[f"{model_type}_result"] so charts
    survive Streamlit reruns without calling the API again.
    """
    try:
        with st.spinner("Training model..."):
            return _request("POST", f"/train/{model_type}", json=payload)
    except ApiError as error:
        st.error(str(error))
        return None


def get_runs(model_type: str | None = None, limit: int = 20) -> list[dict] | None:
    """Past training runs from GET /runs, newest first."""
    params = {"limit": limit}
    if model_type:
        params["model_type"] = model_type
    try:
        return _request("GET", "/runs", params=params)
    except ApiError as error:
        st.error(str(error))
        return None


def compare_runs(run_ids: list[int]) -> list[dict] | None:
    """Several runs side by side from GET /runs/compare, in the order given."""
    try:
        return _request("GET", "/runs/compare", params={"ids": ",".join(map(str, run_ids))})
    except ApiError as error:
        st.error(str(error))
        return None
