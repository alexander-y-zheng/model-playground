# Model Playground

An interactive tool that teaches how four traditional classification models work: logistic regression, k-nearest neighbors, decision trees and Naive Bayes. Users choose features and hyperparameters, train each model live on CDC diabetes survey data, and see how the model performs and *why* it behaves the way it does.

**Architecture:** Streamlit interface → HTTP → FastAPI → scikit-learn, with SQLite for the dataset and training-run history.

> Educational tool only. Predictions are not medical advice.

The full team plan (API contract, schemas, ownership, timeline) is in [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md).

## Team and features

| Member | Feature | Branch / PR | What a user can do | Tests |
|---|---|---|---|---|
| A —  Alex Zheng | Logistic Regression page + `/train/logistic` | `feature/logistic-regression` | Tune C (log-scale slider) and the L1/L2 penalty, see which features raise or lower risk and which ones L1 drops, move the threshold to trade precision vs. recall | `tests/test_logistic.py` |
| A —  Alex Zheng | Shared decision boundary (all model pages) | `feature/decision-boundary` #8, `feat/boundary_chart` #12 | Pick 2 non-binary features (e.g. BMI + Age) and see how the model divides the space | `tests/test_boundary.py` |
| B —  David Alberino Jr | KNN page + `/train/knn` | `feature/knn`  | Tune k, metric, scaling, see the accuracy-vs-k curve and why scaling matters | `tests/test_knn.py` |
| C —  Megan Anderson | Decision Tree page + `/train/tree` | `feature/decision-tree`  | Tune depth and leaf size, see the tree diagram and overfitting curve | `tests/test_tree.py` |
| C —  Megan Anderson | Run history + Compare Models page | `feature/run-history`, `feature/compare-models`  | Browse past training runs and compare models side by side | `tests/test_runs.py` |
| D —  Joel Guerra | Naive Bayes page + `/train/naive_bayes` | `feature/naive-bayes`  | Switch Gaussian/Bernoulli, set the prior, see learned class distributions | `tests/test_naive_bayes.py` |
| D —  Joel Guerra | Training cache | `setup/training-pipeline`  | Re-run a previous setting and get the result instantly | `tests/test_cache.py` |

## Setup

Requires Python 3.11 or newer.

```bash
git clone https://github.com/alexander-y-zheng/model-playground.git
cd model-playground
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

Install dependencies:

```bash
pip install -r requirements.txt
```

## Data

_Coming in the data PR (Member B)._ The app uses a balanced 5,000-row sample of the CDC Diabetes Health Indicators dataset (BRFSS 2015, [UCI ML Repository id 891](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)). The sample is committed as `data/diabetes_sample.csv`, so no download is needed. Build the SQLite database with:

```bash
python -m scripts.load_data
```

## Run the app

Start the API and the interface in two separate terminals (both with the virtual environment activated):

```bash
uvicorn main:app --reload             # API docs at http://localhost:8000/docs
streamlit run streamlit_app/Home.py   # opens http://localhost:8501
```

The interface expects the API at `http://localhost:8000`. To use a different address, set the `API_URL` environment variable before starting Streamlit.

## Run the tests

```bash
pytest
```

Tests use a temporary SQLite database and never modify `data/app.db`.

## Caching

Training results are cached so that re-running the same settings returns instantly.

- **What is cached:** the full training response for each request (metrics, charts data, model details). Cached responses come back with `"cached": true`, and the pages show a cached badge.
- **Cache key:** `train:{model_type}:{sha256(...)}`, hashed from everything that changes the result: the features (sorted, so order doesn't matter), the model's params, `test_size`, `random_state`, and the dataset version.
- **Expiry:** entries expire after 1 hour.
- **Invalidation:** the dataset version is stored in the `app_meta` table. Calling `bump_dataset_version()` after reloading the data changes every cache key, so old results stop matching.
- **Run history:** a cache hit does not save a new row to `training_runs`, so run history and Compare Models only show real trainings.
- **Implementation:** `src/cache.py` uses an in-memory fakeredis store (the MP3 pattern). `redis` is pinned to 8.1.0 because fakeredis 2.40.0 crashes with redis 8.2.0. Tests: `tests/test_cache.py`.

## Project structure

```
model-playground/
├── main.py              # FastAPI app: middleware + routers
├── data_pipeline/       # cleaning and validation functions (from MP1–MP3)
├── src/
│   ├── config.py        # paths and settings
│   ├── database.py      # SQLite helpers
│   ├── middleware.py    # request logging (from MP2)
│   ├── utils.py         # logging setup
│   ├── ml/              # model training code
│   └── routes/          # one router per feature
├── streamlit_app/
│   ├── Home.py          # Streamlit entry point
│   ├── components/      # API client and shared UI components
│   └── pages/           # one page per model
├── scripts/             # data download and loading scripts
├── data/                # diabetes_sample.csv (committed), app.db (generated)
├── fixtures/            # small datasets for tests
├── tests/
└── docs/PROJECT_PLAN.md
```

## Contributing

1. Update `main`, then branch from it: `git checkout main`, `git pull origin main`, `git checkout -b feature/<name>`.
2. While working, bring in teammates' merged work: `git fetch origin`, then `git merge origin/main`.
3. Push your branch and open a pull request into `main`.
4. Review rotation: A reviews B, B reviews C, C reviews D, D reviews A.
5. Merge only after approval.
