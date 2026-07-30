"""Best-of-seven and full-bracket Monte Carlo simulation."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from typing import Any

import numpy as np

from .data import players_for_team, teams_by_id
from .model import ProbabilityEngine

SERIES_HOME_PATTERN = (True, True, False, False, True, False, True)
PlayoffField = dict[str, dict[int, str]]


def _with_chaos(probability: float, chaos_level: float) -> float:
    """Flatten series probabilities toward 50/50 for higher-chaos scenarios."""

    bounded_chaos = min(100.0, max(0.0, float(chaos_level)))
    retained_edge = 1.0 - (0.62 * bounded_chaos / 100.0)
    return 0.5 + (probability - 0.5) * retained_edge


def series_win_probability(
    engine: ProbabilityEngine,
    team_a: dict[str, Any],
    team_b: dict[str, Any],
    team_a_players: list[dict[str, Any]],
    team_b_players: list[dict[str, Any]],
    status_overrides: dict[str, str] | None = None,
    team_a_has_home_court: bool = True,
) -> float:
    """Exact series probability under the NBA 2-2-1-1-1 schedule."""

    probabilities: list[float] = []
    for team_a_is_home_slot in SERIES_HOME_PATTERN:
        team_a_is_home = (
            team_a_is_home_slot if team_a_has_home_court else not team_a_is_home_slot
        )
        if team_a_is_home:
            result = engine.predict(
                team_a,
                team_b,
                team_a_players,
                team_b_players,
                status_overrides,
                home_rest=2,
                away_rest=2,
            )
            probabilities.append(result.home_win_probability)
        else:
            result = engine.predict(
                team_b,
                team_a,
                team_b_players,
                team_a_players,
                status_overrides,
                home_rest=2,
                away_rest=2,
            )
            probabilities.append(result.away_win_probability)

    @lru_cache(maxsize=None)
    def solve(wins_a: int, wins_b: int, game_index: int) -> float:
        if wins_a == 4:
            return 1.0
        if wins_b == 4:
            return 0.0
        p = probabilities[game_index]
        return p * solve(wins_a + 1, wins_b, game_index + 1) + (1.0 - p) * solve(
            wins_a, wins_b + 1, game_index + 1
        )

    return solve(0, 0, 0)


def _home_court(team_a: dict[str, Any], team_b: dict[str, Any]) -> bool:
    if team_a.get("conference") == team_b.get("conference"):
        return int(team_a["seed"]) < int(team_b["seed"])
    if team_a["net_rating"] == team_b["net_rating"]:
        return int(team_a["seed"]) < int(team_b["seed"])
    return float(team_a["net_rating"]) > float(team_b["net_rating"])


def default_playoff_field(
    snapshot: dict[str, Any],
    max_seed: int = 10,
) -> PlayoffField:
    """Return the current conference field from standings rank."""

    field: PlayoffField = {}
    for conference in ("East", "West"):
        seeds = {
            int(team["seed"]): team["id"]
            for team in snapshot["teams"]
            if team["conference"] == conference and 1 <= int(team["seed"]) <= max_seed
        }
        expected = set(range(1, max_seed + 1))
        if set(seeds) != expected:
            raise ValueError(
                f"{conference} field must contain seeds 1 through {max_seed}."
            )
        field[conference] = seeds
    return field


def _validated_field(
    snapshot: dict[str, Any],
    field: PlayoffField | None,
) -> PlayoffField:
    resolved = field or default_playoff_field(snapshot)
    teams = teams_by_id(snapshot)
    for conference in ("East", "West"):
        seeds = resolved.get(conference, {})
        if set(seeds) != set(range(1, 11)):
            raise ValueError(
                f"{conference} playoff field must contain seeds 1 through 10."
            )
        ids = list(seeds.values())
        if len(set(ids)) != 10:
            raise ValueError(f"{conference} playoff field contains duplicate teams.")
        if any(
            team_id not in teams or teams[team_id]["conference"] != conference
            for team_id in ids
        ):
            raise ValueError(f"{conference} playoff field contains an invalid team.")
    return resolved


def run_playoff_simulations(
    snapshot: dict[str, Any],
    engine: ProbabilityEngine,
    status_overrides: dict[str, str] | None = None,
    simulations: int = 20_000,
    random_seed: int = 24,
    chaos_level: float = 0,
    field: PlayoffField | None = None,
) -> dict[str, dict[str, float]]:
    teams = teams_by_id(snapshot)
    rosters = {team_id: players_for_team(snapshot, team_id) for team_id in teams}
    rng = np.random.default_rng(random_seed)
    counters: dict[str, Counter[str]] = defaultdict(Counter)
    series_probability_cache: dict[tuple[str, str], float] = {}
    game_probability_cache: dict[tuple[str, str], float] = {}
    playoff_field = _validated_field(snapshot, field)

    def play_series(team_a_id: str, team_b_id: str) -> str:
        key = (team_a_id, team_b_id)
        if key not in series_probability_cache:
            team_a = teams[team_a_id]
            team_b = teams[team_b_id]
            series_probability_cache[key] = _with_chaos(
                series_win_probability(
                    engine,
                    team_a,
                    team_b,
                    rosters[team_a_id],
                    rosters[team_b_id],
                    status_overrides,
                    team_a_has_home_court=_home_court(team_a, team_b),
                ),
                chaos_level,
            )
        return team_a_id if rng.random() < series_probability_cache[key] else team_b_id

    def play_game(home_id: str, away_id: str) -> str:
        key = (home_id, away_id)
        if key not in game_probability_cache:
            result = engine.predict(
                teams[home_id],
                teams[away_id],
                rosters[home_id],
                rosters[away_id],
                status_overrides,
                home_rest=2,
                away_rest=2,
            )
            game_probability_cache[key] = _with_chaos(
                result.home_win_probability,
                chaos_level,
            )
        return home_id if rng.random() < game_probability_cache[key] else away_id

    for _ in range(simulations):
        conference_champions: list[str] = []
        for conference in ("East", "West"):
            seeds = playoff_field[conference]
            seven_game_winner = play_game(seeds[7], seeds[8])
            seven_game_loser = seeds[8] if seven_game_winner == seeds[7] else seeds[7]
            elimination_winner = play_game(seeds[9], seeds[10])
            eight_seed = play_game(seven_game_loser, elimination_winner)
            playoff_seeds = {
                **{seed: seeds[seed] for seed in range(1, 7)},
                7: seven_game_winner,
                8: eight_seed,
            }
            for team_id in playoff_seeds.values():
                counters["playoffs"][team_id] += 1
            first_round = [
                play_series(playoff_seeds[1], playoff_seeds[8]),
                play_series(playoff_seeds[4], playoff_seeds[5]),
                play_series(playoff_seeds[3], playoff_seeds[6]),
                play_series(playoff_seeds[2], playoff_seeds[7]),
            ]
            for team_id in first_round:
                counters["second_round"][team_id] += 1
            semifinals = [
                play_series(first_round[0], first_round[1]),
                play_series(first_round[2], first_round[3]),
            ]
            for team_id in semifinals:
                counters["conference_finals"][team_id] += 1
            conference_champion = play_series(semifinals[0], semifinals[1])
            counters["finals"][conference_champion] += 1
            conference_champions.append(conference_champion)

        champion = play_series(conference_champions[0], conference_champions[1])
        counters["champion"][champion] += 1

    output: dict[str, dict[str, float]] = {}
    for team_id in teams:
        output[team_id] = {
            stage: counters[stage][team_id] / simulations
            for stage in (
                "playoffs",
                "second_round",
                "conference_finals",
                "finals",
                "champion",
            )
        }
    return output


def projected_first_round(
    snapshot: dict[str, Any],
    engine: ProbabilityEngine,
    status_overrides: dict[str, str] | None = None,
    chaos_level: float = 0,
    field: PlayoffField | None = None,
) -> list[dict[str, Any]]:
    teams = teams_by_id(snapshot)
    projection = projected_bracket(
        snapshot,
        engine,
        status_overrides,
        chaos_level,
        field,
    )
    rows: list[dict[str, Any]] = []
    for conference in ("East", "West"):
        for matchup in projection[conference]["first_round"]:
            team_a = teams[matchup["team_a_id"]]
            team_b = teams[matchup["team_b_id"]]
            probability = matchup["team_a_probability"]
            rows.append(
                {
                    "conference": conference,
                    "favorite": team_a["name"]
                    if probability >= 0.5
                    else team_b["name"],
                    "team_a": team_a,
                    "team_b": team_b,
                    "team_a_probability": probability,
                }
            )
    return rows


def projected_bracket(
    snapshot: dict[str, Any],
    engine: ProbabilityEngine,
    status_overrides: dict[str, str] | None = None,
    chaos_level: float = 0,
    field: PlayoffField | None = None,
) -> dict[str, Any]:
    """Build a deterministic, probability-labeled bracket for exploration."""

    teams = teams_by_id(snapshot)
    rosters = {team_id: players_for_team(snapshot, team_id) for team_id in teams}
    playoff_field = _validated_field(snapshot, field)

    def matchup(
        team_a_id: str,
        team_b_id: str,
        round_name: str,
        conference: str,
        team_a_seed: int | None = None,
        team_b_seed: int | None = None,
    ) -> dict[str, Any]:
        team_a = teams[team_a_id]
        team_b = teams[team_b_id]
        probability = _with_chaos(
            series_win_probability(
                engine,
                team_a,
                team_b,
                rosters[team_a_id],
                rosters[team_b_id],
                status_overrides,
                team_a_has_home_court=_home_court(team_a, team_b),
            ),
            chaos_level,
        )
        return {
            "round": round_name,
            "conference": conference,
            "team_a_id": team_a_id,
            "team_b_id": team_b_id,
            "team_a_probability": probability,
            "winner_id": team_a_id if probability >= 0.5 else team_b_id,
            "team_a_seed": team_a_seed or int(team_a["seed"]),
            "team_b_seed": team_b_seed or int(team_b["seed"]),
        }

    def play_in_game(
        home_id: str,
        away_id: str,
        label: str,
        conference: str,
    ) -> dict[str, Any]:
        result = engine.predict(
            teams[home_id],
            teams[away_id],
            rosters[home_id],
            rosters[away_id],
            status_overrides,
            home_rest=2,
            away_rest=2,
        )
        probability = _with_chaos(
            result.home_win_probability,
            chaos_level,
        )
        return {
            "round": "Play-In",
            "label": label,
            "conference": conference,
            "team_a_id": home_id,
            "team_b_id": away_id,
            "team_a_probability": probability,
            "winner_id": home_id if probability >= 0.5 else away_id,
            "team_a_seed": int(teams[home_id]["seed"]),
            "team_b_seed": int(teams[away_id]["seed"]),
        }

    output: dict[str, Any] = {"play_in": {}}
    conference_champions: list[str] = []
    for conference in ("East", "West"):
        seeds = playoff_field[conference]
        seven_game = play_in_game(
            seeds[7],
            seeds[8],
            "7 / 8 · Winner claims 7",
            conference,
        )
        seven_game_loser = seeds[8] if seven_game["winner_id"] == seeds[7] else seeds[7]
        elimination_game = play_in_game(
            seeds[9],
            seeds[10],
            "9 / 10 · Elimination",
            conference,
        )
        eight_game = play_in_game(
            seven_game_loser,
            elimination_game["winner_id"],
            "Final chance · Winner claims 8",
            conference,
        )
        playoff_seeds = {
            **{seed: seeds[seed] for seed in range(1, 7)},
            7: seven_game["winner_id"],
            8: eight_game["winner_id"],
        }
        seed_by_team = {team_id: seed for seed, team_id in playoff_seeds.items()}
        output["play_in"][conference] = {
            "games": [seven_game, elimination_game, eight_game],
            "seed_7_id": playoff_seeds[7],
            "seed_8_id": playoff_seeds[8],
        }
        first_round = [
            matchup(
                playoff_seeds[1],
                playoff_seeds[8],
                "First round",
                conference,
                1,
                8,
            ),
            matchup(
                playoff_seeds[4],
                playoff_seeds[5],
                "First round",
                conference,
                4,
                5,
            ),
            matchup(
                playoff_seeds[3],
                playoff_seeds[6],
                "First round",
                conference,
                3,
                6,
            ),
            matchup(
                playoff_seeds[2],
                playoff_seeds[7],
                "First round",
                conference,
                2,
                7,
            ),
        ]
        semifinals = [
            matchup(
                first_round[0]["winner_id"],
                first_round[1]["winner_id"],
                "Conference semifinals",
                conference,
                seed_by_team[first_round[0]["winner_id"]],
                seed_by_team[first_round[1]["winner_id"]],
            ),
            matchup(
                first_round[2]["winner_id"],
                first_round[3]["winner_id"],
                "Conference semifinals",
                conference,
                seed_by_team[first_round[2]["winner_id"]],
                seed_by_team[first_round[3]["winner_id"]],
            ),
        ]
        conference_final = [
            matchup(
                semifinals[0]["winner_id"],
                semifinals[1]["winner_id"],
                "Conference final",
                conference,
                seed_by_team[semifinals[0]["winner_id"]],
                seed_by_team[semifinals[1]["winner_id"]],
            )
        ]
        output[conference] = {
            "first_round": first_round,
            "semifinals": semifinals,
            "conference_final": conference_final,
        }
        conference_champions.append(conference_final[0]["winner_id"])

    finals = matchup(
        conference_champions[0],
        conference_champions[1],
        "NBA Finals",
        "NBA",
    )
    output["finals"] = finals
    output["champion_id"] = finals["winner_id"]
    return output
