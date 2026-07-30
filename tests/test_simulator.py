from __future__ import annotations

from src.data import _load_local_snapshot, players_for_team
from src.model import ProbabilityEngine
from src.simulator import (
    default_playoff_field,
    projected_bracket,
    run_playoff_simulations,
    series_win_probability,
)


def load_snapshot() -> dict:
    return _load_local_snapshot()


def test_default_field_uses_all_play_in_seeds() -> None:
    snapshot = load_snapshot()
    field = default_playoff_field(snapshot)
    assert len(snapshot["teams"]) == 30
    assert field["West"][10] == "GSW"
    assert field["East"][9] == "CHA"


def test_series_probability_is_bounded_and_favors_stronger_team() -> None:
    snapshot = load_snapshot()
    teams = {team["id"]: team for team in snapshot["teams"]}
    probability = series_win_probability(
        ProbabilityEngine(),
        teams["BOS"],
        teams["MIA"],
        players_for_team(snapshot, "BOS"),
        players_for_team(snapshot, "MIA"),
    )
    assert 0 < probability < 1
    assert probability > 0.5


def test_simulated_title_odds_sum_to_one() -> None:
    snapshot = load_snapshot()
    results = run_playoff_simulations(
        snapshot,
        ProbabilityEngine(),
        simulations=500,
        random_seed=24,
    )
    total = sum(team["champion"] for team in results.values())
    assert abs(total - 1.0) < 1e-9
    assert results["GSW"]["playoffs"] > 0
    assert results["UTA"]["playoffs"] == 0


def test_projected_bracket_contains_every_round_and_a_champion() -> None:
    snapshot = load_snapshot()
    projection = projected_bracket(snapshot, ProbabilityEngine())
    west_play_in_ids = {
        team_id
        for game in projection["play_in"]["West"]["games"]
        for team_id in (game["team_a_id"], game["team_b_id"])
    }
    assert "GSW" in west_play_in_ids
    assert len(projection["East"]["first_round"]) == 4
    assert len(projection["East"]["semifinals"]) == 2
    assert len(projection["West"]["conference_final"]) == 1
    assert projection["finals"]["round"] == "NBA Finals"
    assert projection["champion_id"] in {team["id"] for team in snapshot["teams"]}


def test_chaos_scenario_changes_reproducible_title_odds() -> None:
    snapshot = load_snapshot()
    chalk = run_playoff_simulations(
        snapshot,
        ProbabilityEngine(),
        simulations=500,
        random_seed=24,
        chaos_level=0,
    )
    chaos = run_playoff_simulations(
        snapshot,
        ProbabilityEngine(),
        simulations=500,
        random_seed=24,
        chaos_level=80,
    )
    assert chalk != chaos
    assert abs(sum(team["champion"] for team in chaos.values()) - 1.0) < 1e-9
