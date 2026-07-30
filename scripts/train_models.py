#!/usr/bin/env python3
"""Train, compare, and save the best calibrated game model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training import FEATURE_NAMES, select_candidate, train_candidates  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", default="data/processed/games.csv")
    parser.add_argument("--holdout-season", required=True)
    parser.add_argument("--output", default="artifacts/model_bundle.joblib")
    args = parser.parse_args()

    frame = pd.read_csv(ROOT / args.games, parse_dates=["game_date"])
    candidates = train_candidates(frame, args.holdout_season)
    selected = select_candidate(candidates)

    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": selected.name,
            "model": selected.model,
            "feature_names": FEATURE_NAMES,
            "display_coefficients": {},
        },
        output,
    )
    report = {
        "holdout_season": args.holdout_season,
        "selected_model": selected.name,
        "candidates": [
            {"name": candidate.name, **candidate.metrics} for candidate in candidates
        ],
    }
    (output.parent / "model_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
