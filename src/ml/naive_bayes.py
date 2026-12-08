"""Naive Bayes model: build_model() and explain(). Owner: D (docs/PROJECT_PLAN.md, Section 7D). """

import numpy as np 
from sklearn.naive_bayes import BernoulliNB, GaussianNB

# build model
def build_model(params: dict):
    """An unfitted GaussianNB or BernoulliNB from the request params.
    
    params: {"variant", "var_smoothing", "alpha", "prior_diabetes"} (run_training passes a dict)
    prior_diabetes = None lets the model learn the prior from the training data.
    """
    p = params["prior_diabetes"]
    priors = None if p is None else [1 - p, p]

    if params["variant"] == "bernoulli":
        return BernoulliNB(alpha=params["alpha"], class_prior=priors)

    return GaussianNB(var_smoothing=params["var_smoothing"], priors=priors)

# explain model
def explain(model, data: dict) -> dict:
    """The Naive Bayes-specific model_details for the response.
    
    data comes from run_training: {"X_train, "X_test", "y_train", "y_test", "features"}
    Row 0 of each learned array is "no diabetes", row 1 is diabetes."
    """
    features = data["features"]
    

    if isinstance(model, GaussianNB):
        class_prior = model.class_prior_
        gaussian = {
            feature: {
                "mean": np.round(model.theta_[:, i], 4).tolist(),
                "var": np.round(model.var_[:, i], 4).tolist(),
            }
            for i, feature in enumerate(features)
        }
        bernoulli = None
    else:
        class_prior = np.exp(model.class_log_prior_)
        probs = np.exp(model.feature_log_prob_)
        gaussian = None
        bernoulli = [
            {
                "feature": feature,
                "p_given_no": round(float(probs[0, i]), 4),
                "p_given_yes": round(float(probs[1, i]), 4),
            }
            for i, feature in enumerate(features)
        ]
    return {
        "class_prior": np.round(class_prior, 4).tolist(),
        "gaussian": gaussian,
        "bernoulli": bernoulli
    }


