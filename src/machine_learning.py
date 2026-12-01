"""Chronological machine-learning comparison for current-format white-ball appearances."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.dummy import DummyClassifier  # type: ignore[reportMissingModuleSource]
from sklearn.ensemble import RandomForestClassifier  # type: ignore[reportMissingModuleSource]
from sklearn.linear_model import LogisticRegression  # type: ignore[reportMissingModuleSource]
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)  # type: ignore[reportMissingModuleSource]
from sklearn.pipeline import make_pipeline  # type: ignore[reportMissingModuleSource]
from sklearn.preprocessing import StandardScaler  # type: ignore[reportMissingModuleSource]


def train_models(feature_data: pd.DataFrame) -> dict[str, Any]:
    data = feature_data.sort_values("Draw Date").reset_index(drop=True)
    unique_dates = sorted(data["Draw Date"].unique())
    if len(unique_dates) < 10:
        raise ValueError(
            "Not enough distinct draw dates for a chronological train/test split."
        )
    split_at = int(len(unique_dates) * 0.8)
    cutoff = unique_dates[split_at]
    train: pd.DataFrame = data.loc[data["Draw Date"] < cutoff]
    test: pd.DataFrame = data.loc[data["Draw Date"] >= cutoff]

    features: list[str] = [
        "recent_frequency",
        "historical_frequency",
        "draws_since_last_seen",
    ]
    X_train: pd.DataFrame = train.loc[:, features]
    y_train: NDArray[Any] = cast(NDArray[Any], train["target"].to_numpy())
    X_test: pd.DataFrame = test.loc[:, features]
    y_test: NDArray[Any] = cast(NDArray[Any], test["target"].to_numpy())

    models: dict[str, Any] = {
        "Logistic Regression (baseline)": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        "Random Forest (advanced)": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "Dummy (prevalence reference)": DummyClassifier(strategy="prior"),
    }
    results: dict[str, dict[str, float | int]] = {}
    predictions: dict[str, dict[str, NDArray[Any]]] = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        probability: NDArray[Any] = cast(
            NDArray[Any], model.predict_proba(X_test)[:, 1]
        )
        predicted: NDArray[Any] = np.asarray(probability >= 0.5, dtype=int)
        metrics = {
            "Accuracy": float(accuracy_score(y_test, predicted)),
            "ROC AUC": float(roc_auc_score(y_test, probability))
            if len(np.unique(y_test)) == 2
            else float("nan"),
            "PR AUC": float(average_precision_score(y_test, probability)),
            "Brier score": float(brier_score_loss(y_test, probability)),
            "Test observations": len(y_test),
            "Positive rate": float(np.mean(y_test)),
        }
        results[name] = metrics
        predictions[name] = {"y_true": y_test, "probability": probability}
    return {
        "metrics": pd.DataFrame(results).T,
        "models": models,
        "predictions": predictions,
        "cutoff": pd.Timestamp(cutoff),
        "train_rows": len(train),
        "test_rows": len(test),
        "feature_names": features,
    }
