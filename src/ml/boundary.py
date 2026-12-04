"""Shared decision boundary for every model page. Owner: A (docs/PROJECT_PLAN.md, Section 6)."""

# imports
import numpy as np
import pandas as pd

# constants: grid size (60), max points (400), the percentile bounds,
# the kinds that count as drawable, and a seed for sampling

GRID_SIZE = 60
MAX_POINTS = 400
LOWER_PERCENTILE = 0.01
UPPER_PERCENTILE = 0.99
DRAWABLE_KINDS = {"continuous", "ordinal", "count"}
SEED = 42

# _can_draw(features, feature_kinds) -> bool
# True only for exactly 2 features, both non-binary
def _can_draw(features, feature_kinds):
    """Return True if the decision boundary can be drawn for these features."""
    if len(features) != 2:
        return False

    kinds = [feature_kinds[feature] for feature in features]
    return all(kind in DRAWABLE_KINDS for kind in kinds)

# _axis_values(column) -> GRID_SIZE evenly spaced values
# range comes from the training data, ignoring extreme outliers
def _axis_values(column):
    """Determine the axis values for a feature column, ignoring extreme outliers.

    Args:
        column: One feature's training values (pandas Series), e.g. X_train["BMI"].

    Returns:
        GRID_SIZE evenly spaced values (NumPy array) from the 1st to the 99th percentile.
    """
    lower = column.quantile(LOWER_PERCENTILE)
    upper = column.quantile(UPPER_PERCENTILE)

    # if lower and upper are equal, take max and min instead, to avoid a single value
    if lower == upper:
        lower = column.min()
        upper = column.max()

    # if still equal, add bounds around the single value to create a range
    if lower == upper:
        lower -= 1
        upper += 1

    return np.linspace(lower, upper, num = GRID_SIZE)

# _predict_grid(model, x_values, y_values, features) -> 60×60 nested list of P(diabetes)
# decide (and document!) which dimension is rows
def _predict_grid(model, x_values, y_values, features):
    """Predict the probability of diabetes for each point in a grid defined by x_values and y_values.

    Args:
        model: A trained scikit-learn model.
        x_values: 1D array of values for the first feature.
        y_values: 1D array of values for the second feature.
        features: List of two feature names corresponding to x_values and y_values.

    Returns:
        A 2D nested list (60x60) where each element is the predicted probability of diabetes
        for the corresponding point in the grid.
        Rows follow y_values and columns follow x_values: z[i][j] is the prediction at
        (x_values[j], y_values[i]), which is the layout Plotly's contour expects.
    """
    # Create a meshgrid from the x and y values
    xx, yy = np.meshgrid(x_values, y_values)

    # Flatten the meshgrid to create a 2D array of points
    grid_points = np.c_[xx.ravel(), yy.ravel()]

    # wrap points in a DataFrame with the correct feature names
    grid_df = pd.DataFrame(grid_points, columns=features)

    # predict the probabilities for each point in the grid
    probabilities = model.predict_proba(grid_df)

    # keep only column 1, P(diabetes), then fold it back into the grid shape (60x60)
    probabilities = probabilities[:, 1].reshape(xx.shape)

    # round to 3 decimal places for consistency
    probabilities = np.round(probabilities, 3)

    # return the probabilities as a nested list
    return probabilities.tolist()


# _sample_points(X_train, y_train, features) -> list of {"x", "y", "label"}
# at most MAX_POINTS, same result every time
def _sample_points(X_train, y_train, features):
    """Pick up to MAX_POINTS training rows to draw on top of the boundary.

    Args:
        X_train: The training feature data (DataFrame).
        y_train: The training labels (Series or array, same order as X_train).
        features: List of two feature names; the first is x, the second is y.

    Returns:
        A list of {"x": ..., "y": ..., "label": 0 or 1} dicts with plain Python values.
    """
    x_feature, y_feature = features

    # give the labels the same index as X_train, so each sampled row keeps its own label
    labels = pd.Series(y_train, index=X_train.index)

    # use every row if there are few enough, otherwise a fixed random sample (same seed = same picture)
    if len(X_train) > MAX_POINTS:
        sample = X_train.sample(n=MAX_POINTS, random_state=SEED)
    else:
        sample = X_train

    # look up the sampled rows' labels by index instead of sampling y_train separately
    sample_labels = labels.loc[sample.index]

    # .tolist() turns NumPy numbers into plain Python ones, so the result can become JSON
    points = []
    for x, y, label in zip(
        sample[x_feature].tolist(),
        sample[y_feature].tolist(),
        sample_labels.tolist(),
    ):
        points.append({"x": x, "y": y, "label": int(label)})

    return points

# compute_decision_boundary(model, X_train, y_train, features, feature_kinds) -> dict | None
# None unless _can_draw; otherwise the plan's dict:
# x_feature, y_feature, x, y, z, points (all plain Python types)
def compute_decision_boundary(model, X_train, y_train, features, feature_kinds):
    """Compute the decision boundary for a model and two features.

    Args:
        model: A trained scikit-learn model.
        X_train: The training feature data (DataFrame).
        y_train: The training labels (Series).
        features: List of two feature names to use for the boundary.
        feature_kinds: Dict mapping feature names to their kinds.

    Returns:
        None unless exactly 2 non-binary features are selected. Otherwise a dict:
        {"x_feature", "y_feature", "x": [60], "y": [60], "z": [60][60] P(diabetes),
         "points": [<= 400 {"x", "y", "label"}]}
    """
    if not _can_draw(features, feature_kinds):
        return None

    # the first feature is the x axis, the second is the y axis
    x_feature, y_feature = features

    # 60 values per axis, from the training data the model actually saw
    x_values = _axis_values(X_train[x_feature])
    y_values = _axis_values(X_train[y_feature])

    # the model's P(diabetes) at every grid point (rows = y, columns = x)
    z = _predict_grid(model, x_values, y_values, features)

    # real training people to draw on top of the shading
    points = _sample_points(X_train, y_train, features)

    # round the axis values like z, and turn them into plain lists for JSON
    return {
        "x_feature": x_feature,
        "y_feature": y_feature,
        "x": np.round(x_values, 3).tolist(),
        "y": np.round(y_values, 3).tolist(),
        "z": z,
        "points": points,
    }