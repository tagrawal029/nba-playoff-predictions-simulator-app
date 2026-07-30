from __future__ import annotations

from src.constants import STATUS_WEIGHTS
from src.data import _load_local_snapshot
from src.model import ProbabilityEngine, missing_player_impact


def snapshot() -> dict:
    return _load_local_snapshot()


def test_status_weights_are_monotonic() -> None:
    assert STATUS_WEIGHTS["Available"] > STATUS_WEIGHTS["Probable"]
    assert STATUS_WEIGHTS["Probable"] > STATUS_WEIGHTS["Questionable"]
    assert STATUS_WEIGHTS["Questionable"] > STATUS_WEIGHTS["Doubtful"]
    assert STATUS_WEIGHTS["Doubtful"] > STATUS_WEIGHTS["Out"]


def test_out_status_increases_missing_impact() -> None:
    players = [
        {
            "id": "p1",
            "status": "Available",
            "impact": 6.0,
            "minutes_share": 0.75,
        }
    ]
    available = missing_player_impact(players)
    out = missing_player_impact(players, {"p1": "Out"})
    assert available == 0
    assert out == 4.5


def test_stronger_home_team_is_favored() -> None:
    data = snapshot()
    teams = {team["id"]: team for team in data["teams"]}
    rosters = {
        team_id: [player for player in data["players"] if player["team_id"] == team_id]
        for team_id in teams
    }
    result = ProbabilityEngine().predict(
        teams["BOS"],
        teams["MIA"],
        rosters["BOS"],
        rosters["MIA"],
    )
    assert result.home_win_probability > 0.5


def test_losing_star_reduces_win_probability() -> None:
    data = snapshot()
    teams = {team["id"]: team for team in data["teams"]}
    bos_players = [player for player in data["players"] if player["team_id"] == "BOS"]
    nyk_players = [player for player in data["players"] if player["team_id"] == "NYK"]
    engine = ProbabilityEngine()
    healthy = engine.predict(teams["BOS"], teams["NYK"], bos_players, nyk_players)
    injured = engine.predict(
        teams["BOS"],
        teams["NYK"],
        bos_players,
        nyk_players,
        {"jayson-tatum": "Out"},
    )
    assert injured.home_win_probability < healthy.home_win_probability
