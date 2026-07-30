from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.data import _load_local_snapshot
from src.refresh import (
    NoCurrentInjuryReport,
    default_roster_season,
    default_standings_season,
    discover_latest_pdf,
    merge_injury_records,
    merge_roster_assignments,
    merge_standings,
    validate_snapshot,
)


def load_snapshot() -> dict:
    return _load_local_snapshot()


class FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self) -> None:
        return None


class FakeSession:
    def __init__(self, html: str) -> None:
        self.html = html

    def get(self, *_args, **_kwargs) -> FakeResponse:
        return FakeResponse(self.html)


def test_discovery_selects_only_injury_report_pdfs() -> None:
    session = FakeSession(
        """
        <a href="/rules.pdf">Official Rulebook</a>
        <a href="/reports/Injury-Report_2026-04-10_06PM.pdf">Download</a>
        """
    )
    result = discover_latest_pdf("https://official.nba.com/season/", session)
    assert result.endswith("Injury-Report_2026-04-10_06PM.pdf")


def test_discovery_ignores_unrelated_pdfs() -> None:
    session = FakeSession('<a href="/rules.pdf">Official Rulebook</a>')
    with pytest.raises(NoCurrentInjuryReport):
        discover_latest_pdf("https://official.nba.com/season/", session)


def test_roster_season_rolls_over_at_start_of_offseason() -> None:
    assert default_roster_season(datetime(2026, 7, 1, tzinfo=timezone.utc)) == "2026-27"
    assert (
        default_roster_season(datetime(2026, 6, 30, tzinfo=timezone.utc)) == "2025-26"
    )
    assert (
        default_standings_season(datetime(2026, 7, 1, tzinfo=timezone.utc)) == "2025-26"
    )
    assert (
        default_standings_season(datetime(2026, 10, 1, tzinfo=timezone.utc))
        == "2026-27"
    )


def test_roster_merge_moves_players_across_the_full_league_pool() -> None:
    snapshot = load_snapshot()
    for player in snapshot["players"]:
        if player["name"] == "Jaylen Brown":
            player["team_id"] = "BOS"
        if player["name"] == "Luka Doncic":
            player["team_id"] = "DAL"
    snapshot["players"].append(
        {
            "id": "damian-lillard",
            "team_id": "MIL",
            "name": "Damian Lillard",
            "status": "Available",
            "impact": 4.6,
            "minutes_share": 0.72,
        }
    )
    updated = merge_roster_assignments(
        snapshot,
        {
            "Jaylen Brown": "PHI",
            "Damian Lillard": "POR",
            "Luka Dončić": "LAL",
        },
        roster_season="2026-27",
    )
    players = {player["name"]: player for player in updated["players"]}
    assert players["Jaylen Brown"]["team_id"] == "PHI"
    assert players["Luka Doncic"]["team_id"] == "LAL"
    assert players["Damian Lillard"]["team_id"] == "POR"
    assert updated["meta"]["roster_season"] == "2026-27"


def test_standings_merge_updates_all_30_teams() -> None:
    snapshot = load_snapshot()
    rows = []
    for team in snapshot["teams"]:
        city, team_name = team["name"].rsplit(" ", 1)
        if team["id"] == "POR":
            city, team_name = "Portland", "Trail Blazers"
        rows.append(
            {
                "TeamCity": city,
                "TeamName": team_name,
                "Conference": team["conference"],
                "PlayoffRank": team["seed"],
                "WINS": team["wins"],
                "LOSSES": team["losses"],
                "WinPCT": team["wins"] / 82,
                "L10": "6-4",
                "PointsPG": 116.0,
                "OppPointsPG": 113.0,
                "DiffPointsPG": 3.0,
            }
        )
    updated = merge_standings(
        snapshot,
        rows,
        standings_season="2025-26",
    )
    warriors = next(team for team in updated["teams"] if team["id"] == "GSW")
    assert warriors["seed"] == 10
    assert warriors["recent_win_pct"] == 0.6
    assert updated["meta"]["standings_season"] == "2025-26"


def test_merge_updates_reported_player_and_defaults_others_available() -> None:
    snapshot = load_snapshot()
    updated = merge_injury_records(
        snapshot,
        [
            {
                "player_name": "Jayson Tatum",
                "status": "Questionable",
                "reason": "Example",
            }
        ],
        "https://example.com/report.pdf",
    )
    players = {player["name"]: player for player in updated["players"]}
    assert players["Jayson Tatum"]["status"] == "Questionable"
    assert players["Jaylen Brown"]["status"] == "Available"


def test_validation_rejects_incomplete_bracket() -> None:
    snapshot = load_snapshot()
    snapshot["teams"] = snapshot["teams"][:-1]
    with pytest.raises(ValueError):
        validate_snapshot(snapshot)
