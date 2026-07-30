"""Leakage-safe training utilities for logistic and gradient-boosted models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = [
    "home_court",
    "net_rating_diff",
    "recent_form_diff",
    "rest_diff",
    "pace_diff",
    "matchup_diff",
    "injury_impact_diff",
]


@dataclass
class CandidateResult:
    name: str
    model: Any
    metrics: dict[str, float]


def time_split(
    frame: pd.DataFrame, holdout_season: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = frame.loc[frame["season"] != holdout_season].copy()
    test = frame.loc[frame["season"] == holdout_season].copy()
    if train.empty or test.empty:
        raise ValueError("Time split requires both training and holdout rows.")
    if train["game_date"].max() >= test["game_date"].min():
        raise ValueError("Holdout season overlaps training dates.")
    return train, test


def _evaluate(model: Any, test: pd.DataFrame) -> dict[str, float]:
    y_true = test["home_win"].astype(int)
    probabilities = model.predict_proba(test[FEATURE_NAMES])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "log_loss": float(log_loss(y_true, probabilities)),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }


def train_candidates(frame: pd.DataFrame, holdout_season: str) -> list[CandidateResult]:
    train, test = time_split(frame, holdout_season)
    y_train = train["home_win"].astype(int)

    preprocessing = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                FEATURE_NAMES,
            )
        ]
    )
    logistic = Pipeline(
        [
            ("preprocess", preprocessing),
            (
                "model",
                LogisticRegression(max_iter=2_000, C=0.8, random_state=24),
            ),
        ]
    )
    logistic.fit(train[FEATURE_NAMES], y_train)

    gradient = Pipeline(
        [
            (
                "impute",
                SimpleImputer(strategy="median"),
            ),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_depth=4,
                    learning_rate=0.06,
                    max_iter=180,
                    random_state=24,
                ),
            ),
        ]
    )
    calibrated_gradient = CalibratedClassifierCV(gradient, method="sigmoid", cv=4)
    calibrated_gradient.fit(train[FEATURE_NAMES], y_train)

    return [
        CandidateResult("Logistic regression", logistic, _evaluate(logistic, test)),
        CandidateResult(
            "Calibrated gradient boost",
            calibrated_gradient,
            _evaluate(calibrated_gradient, test),
        ),
    ]


def select_candidate(candidates: list[CandidateResult]) -> CandidateResult:
    return min(
        candidates,
        key=lambda candidate: (
            candidate.metrics["log_loss"],
            candidate.metrics["brier"],
        ),
    )


def reliability_bins(
    y_true: np.ndarray, probabilities: np.ndarray, bins: int = 10
) -> list[dict[str, float]]:
    edges = np.linspace(0, 1, bins + 1)
    output: list[dict[str, float]] = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        mask = (probabilities >= low) & (
            probabilities <= high if high == 1 else probabilities < high
        )
        if not mask.any():
            continue
        output.append(
            {
                "predicted": float(probabilities[mask].mean()),
                "observed": float(y_true[mask].mean()),
                "count": int(mask.sum()),
            }
        )
    return output
