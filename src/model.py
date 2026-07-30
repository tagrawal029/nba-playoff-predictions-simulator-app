"""Explainable matchup probability engine with optional trained-model loading."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .constants import FEATURE_LABELS, STATUS_WEIGHTS


@dataclass(frozen=True)
class MatchupResult:
    home_win_probability: float
    away_win_probability: float
    features: dict[str, float]
    contributions: dict[str, float]
    home_missing_impact: float
    away_missing_impact: float
    model_name: str


def _logistic(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def missing_player_impact(
    players: list[dict[str, Any]],
    status_overrides: dict[str, str] | None = None,
) -> float:
    """Aggregate expected unavailable impact using pregame status weights."""

    status_overrides = status_overrides or {}
    total = 0.0
    for player in players:
        status = status_overrides.get(player["id"], player["status"])
        availability = STATUS_WEIGHTS.get(status, STATUS_WEIGHTS["Questionable"])
        total += (
            float(player["impact"])
            * float(player["minutes_share"])
            * (1.0 - availability)
        )
    return total


class ProbabilityEngine:
    """Use a trained sklearn bundle when available, else an honest demo model."""

    def __init__(self, artifact_path: str | None = None) -> None:
        configured = artifact_path or os.getenv("MODEL_ARTIFACT_PATH")
        self.artifact_path = Path(configured) if configured else None
        self.bundle = self._load_bundle()

    def _load_bundle(self) -> Any | None:
        if not self.artifact_path or not self.artifact_path.exists():
            return None
        try:
            import joblib

            return joblib.load(self.artifact_path)
        except Exception:
            return None

    @property
    def model_name(self) -> str:
        if self.bundle:
            return self.bundle.get("model_name", "Calibrated model")
        return "Transparent demo baseline"

    @property
    def is_trained(self) -> bool:
        return self.bundle is not None

    def _features(
        self,
        home: dict[str, Any],
        away: dict[str, Any],
        home_missing: float,
        away_missing: float,
        home_rest: float,
        away_rest: float,
    ) -> dict[str, float]:
        home_matchup = home["off_rating"] - away["def_rating"]
        away_matchup = away["off_rating"] - home["def_rating"]
        return {
            "home_court": 1.0,
            "net_rating_diff": home["net_rating"] - away["net_rating"],
            "recent_form_diff": home["recent_win_pct"] - away["recent_win_pct"],
            "rest_diff": home_rest - away_rest,
            "pace_diff": home["pace"] - away["pace"],
            "matchup_diff": home_matchup - away_matchup,
            "injury_impact_diff": away_missing - home_missing,
        }

    def predict(
        self,
        home: dict[str, Any],
        away: dict[str, Any],
        home_players: list[dict[str, Any]],
        away_players: list[dict[str, Any]],
        status_overrides: dict[str, str] | None = None,
        home_rest: float | None = None,
        away_rest: float | None = None,
    ) -> MatchupResult:
        home_missing = missing_player_impact(home_players, status_overrides)
        away_missing = missing_player_impact(away_players, status_overrides)
        features = self._features(
            home,
            away,
            home_missing,
            away_missing,
            home_rest if home_rest is not None else home["rest_days"],
            away_rest if away_rest is not None else away["rest_days"],
        )

        if self.bundle:
            vector = [[features[name] for name in self.bundle["feature_names"]]]
            probability = float(self.bundle["model"].predict_proba(vector)[0][1])
            coefficients = self.bundle.get("display_coefficients", {})
            contributions = {
                name: float(coefficients.get(name, 0.0)) * value
                for name, value in features.items()
            }
        else:
            coefficients = {
                "home_court": 0.32,
                "net_rating_diff": 0.11,
                "recent_form_diff": 1.25,
                "rest_diff": 0.10,
                "pace_diff": 0.009,
                "matchup_diff": 0.035,
                "injury_impact_diff": 0.34,
            }
            contributions = {
                name: coefficients[name] * value for name, value in features.items()
            }
            probability = _logistic(sum(contributions.values()) - 0.06)

        probability = min(max(probability, 0.04), 0.96)
        return MatchupResult(
            home_win_probability=probability,
            away_win_probability=1.0 - probability,
            features=features,
            contributions=contributions,
            home_missing_impact=home_missing,
            away_missing_impact=away_missing,
            model_name=self.model_name,
        )


def readable_contributions(
    result: MatchupResult,
) -> list[tuple[str, float]]:
    return sorted(
        [
            (FEATURE_LABELS.get(name, name), value)
            for name, value in result.contributions.items()
        ],
        key=lambda item: abs(item[1]),
        reverse=True,
    )
