"""Every algorithm in the catalog builds and fits with its default settings."""

import numpy as np
import pytest

from kerniq_api.catalog import ALGORITHMS
from kerniq_classic.train import build_estimator

rng = np.random.default_rng(0)
X = np.abs(rng.normal(size=(120, 4)))  # non-negative, for NMF and multinomial naive Bayes
y_cls = (X[:, 0] + X[:, 1] > 1.6).astype(int)
y_reg = X @ [1.0, 2.0, -1.0, 0.5]

SLOW = {"tsne", "umap"}
FORECAST = {n for n, a in ALGORITHMS.items() if a["task"] == "forecasting"}  # see test_forecast.py


@pytest.mark.parametrize("name", sorted(set(ALGORITHMS) - SLOW - FORECAST))
def test_builds_and_fits_with_defaults(name):
    spec = ALGORITHMS[name]
    est = build_estimator(name, {}, 0)
    if "n_estimators" in est.get_params():
        est.set_params(n_estimators=10)
    if spec["task"] == "classification":
        est.fit(X, y_cls)
        assert est.predict(X).shape == (120,)
    elif spec["task"] == "regression":
        est.fit(X, y_reg)
        assert est.predict(X).shape == (120,)
    elif spec["task"] == "dimensionality_reduction":
        assert est.fit_transform(X).shape[0] == 120
    else:
        est.fit(X)


def test_none_choice_and_text_params():
    est = build_estimator("random_forest", {"max_features": "default", "class_weight": "balanced"}, 0)
    assert est.max_features == "sqrt" and est.class_weight == "balanced"  # library default kept
    assert build_estimator("random_forest", {"max_features": "1.0"}, 0).max_features == 1.0
    assert build_estimator("mlp_classifier", {"hidden_layer_sizes": "64, 32"}, 0).hidden_layer_sizes == (64, 32)
    assert build_estimator("hist_gradient_boosting", {"early_stopping": "False"}, 0).early_stopping is False
