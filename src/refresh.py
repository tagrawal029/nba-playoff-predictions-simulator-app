"""Official injury-report discovery, parsing, validation, and persistence."""

from __future__ import annotations

import io
import os
import re
import unicodedata
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urljoin

import pdfplumber
import requests
from bs4 import BeautifulSoup

from .constants import STATUS_ORDER

STATUS_LOOKUP = {status.lower(): status for status in STATUS_ORDER}


class NoCurrentInjuryReport(RuntimeError):
    """Raised when the official season page has no published injury PDF."""


def default_injury_report_page(now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    start_year = now.year if now.month >= 9 else now.year - 1
    end_year = (start_year + 1) % 100
    return (
        "https://official.nba.com/"
        f"nba-injury-report-{start_year}-{end_year:02d}-season/"
    )


def default_roster_season(now: datetime | None = None) -> str:
    """Return the roster season, rolling over when the offseason begins."""

    now = now or datetime.now(timezone.utc)
    start_year = now.year if now.month >= 7 else now.year - 1
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def default_standings_season(now: datetime | None = None) -> str:
    """Return the active season, or the latest completed season in summer."""

    now = now or datetime.now(timezone.utc)
    start_year = now.year if now.month >= 10 else now.year - 1
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def _player_key(name: str) -> str:
    ascii_name = (
        unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    )
    return re.sub(r"[^a-z]", "", ascii_name.lower())


def fetch_current_roster_assignments(
    season: str | None = None,
) -> dict[str, str]:
    """Fetch current NBA player-to-team assignments from the NBA stats API."""

    from nba_api.stats.endpoints import commonallplayers

    roster_season = season or default_roster_season()
    endpoint = commonallplayers.CommonAllPlayers(
        is_only_current_season=1,
        league_id="00",
        season=roster_season,
        timeout=45,
    )
    rows = endpoint.get_normalized_dict().get("CommonAllPlayers", [])
    assignments = {
        row["DISPLAY_FIRST_LAST"]: row["TEAM_ABBREVIATION"].upper()
        for row in rows
        if row.get("DISPLAY_FIRST_LAST") and row.get("TEAM_ABBREVIATION")
    }
    if not assignments:
        raise RuntimeError(
            f"The NBA roster endpoint returned no assignments for {roster_season}."
        )
    return assignments


def fetch_current_standings(
    season: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch all 30 conference standings rows from the NBA stats API."""

    from nba_api.stats.endpoints import leaguestandingsv3

    standings_season = season or default_standings_season()
    endpoint = leaguestandingsv3.LeagueStandingsV3(
        league_id="00",
        season=standings_season,
        season_type="Regular Season",
        timeout=45,
    )
    rows = endpoint.get_normalized_dict().get("Standings", [])
    if len(rows) != 30:
        raise RuntimeError(
            f"The NBA standings endpoint returned {len(rows)} teams "
            f"for {standings_season}; expected 30."
        )
    return rows


def _last_ten_win_pct(record: str, fallback: float) -> float:
    match = re.fullmatch(r"\s*(\d+)-(\d+)\s*", record or "")
    if not match:
        return fallback
    wins, losses = (int(value) for value in match.groups())
    games = wins + losses
    return wins / games if games else fallback


def merge_standings(
    snapshot: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    standings_season: str,
) -> dict[str, Any]:
    """Merge official rank and record data into the 30-team league pool."""

    updated = deepcopy(snapshot)
    by_name = {
        _player_key(f"{row.get('TeamCity', '')} {row.get('TeamName', '')}"): row
        for row in rows
    }
    matched = 0
    for team in updated["teams"]:
        row = by_name.get(_player_key(team["name"]))
        if not row:
            continue
        wins = int(row["WINS"])
        losses = int(row["LOSSES"])
        games = wins + losses
        team.update(
            {
                "seed": int(row["PlayoffRank"]),
                "wins": wins,
                "losses": losses,
                "recent_win_pct": _last_ten_win_pct(
                    str(row.get("L10", "")),
                    wins / games if games else 0.5,
                ),
            }
        )
        if row.get("DiffPointsPG") is not None:
            team["net_rating"] = float(row["DiffPointsPG"])
        if row.get("PointsPG") is not None:
            team["off_rating"] = float(row["PointsPG"])
        if row.get("OppPointsPG") is not None:
            team["def_rating"] = float(row["OppPointsPG"])
        matched += 1

    if matched != 30:
        raise RuntimeError(
            f"Matched {matched} of 30 NBA standings teams; refusing partial merge."
        )

    source_url = (
        "https://www.nba.com/standings"
        f"?Season={standings_season}&GroupBy=conf&Section=ab"
    )
    source_urls = updated["meta"].setdefault("source_urls", [])
    if source_url not in source_urls:
        source_urls.append(source_url)
    updated["meta"].update(
        {
            "standings_season": standings_season,
            "standings_as_of": datetime.now(timezone.utc).isoformat(),
            "standings_source_url": source_url,
            "standings_source_label": "Official NBA conference standings",
        }
    )
    return updated


def merge_roster_assignments(
    snapshot: dict[str, Any],
    assignments: dict[str, str],
    *,
    roster_season: str,
) -> dict[str, Any]:
    """Move tracked players to their latest team in the 30-team league pool."""

    updated = deepcopy(snapshot)
    team_ids = {team["id"] for team in updated["teams"]}
    normalized = {
        _player_key(name): team_id.upper() for name, team_id in assignments.items()
    }
    current_players: list[dict[str, Any]] = []
    for player in updated["players"]:
        current_team = normalized.get(_player_key(player["name"]))
        if current_team is None:
            current_players.append(player)
            continue
        if current_team not in team_ids:
            continue
        player["team_id"] = current_team
        current_players.append(player)

    updated["players"] = current_players
    roster_source = "https://www.nba.com/players"
    source_urls = updated["meta"].setdefault("source_urls", [])
    if roster_source not in source_urls:
        source_urls.append(roster_source)
    updated["meta"].update(
        {
            "roster_season": roster_season,
            "roster_as_of": datetime.now(timezone.utc).isoformat(),
            "roster_source_url": roster_source,
        }
    )
    return updated


def discover_latest_pdf(page_url: str, session: requests.Session | None = None) -> str:
    client = session or requests.Session()
    response = client.get(
        page_url,
        timeout=30,
        headers={"User-Agent": "RIM-MODEL/1.0 portfolio research project"},
    )
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    links: list[str] = []
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        descriptor = f"{anchor.get_text(' ', strip=True)} {href}".lower()
        if ".pdf" not in href.lower() or "injury" not in descriptor:
            continue
        full_url = urljoin(page_url, href)
        if full_url not in links:
            links.append(full_url)
    if not links:
        raise NoCurrentInjuryReport(
            "The official season page does not currently publish an injury-report PDF."
        )
    return links[0]


def download_pdf(pdf_url: str, session: requests.Session | None = None) -> bytes:
    client = session or requests.Session()
    response = client.get(
        pdf_url,
        timeout=45,
        headers={"User-Agent": "RIM-MODEL/1.0 portfolio research project"},
    )
    response.raise_for_status()
    return response.content


def _normalize_header(value: str | None) -> str:
    cleaned = re.sub(r"\s+", " ", value or "").strip().lower()
    aliases = {
        "player name": "player_name",
        "current status": "status",
        "team": "team",
        "reason": "reason",
        "matchup": "matchup",
        "game date": "game_date",
        "game time": "game_time",
    }
    return aliases.get(cleaned, cleaned.replace(" ", "_"))


def parse_injury_pdf(content: bytes) -> list[dict[str, str]]:
    """Extract tabular official injury rows without using postgame information."""

    records: list[dict[str, str]] = []
    with pdfplumber.open(io.BytesIO(content)) as document:
        for page in document.pages:
            for table in page.extract_tables() or []:
                if not table:
                    continue
                header_index = next(
                    (
                        index
                        for index, row in enumerate(table[:4])
                        if row
                        and any("player" in (cell or "").lower() for cell in row)
                        and any("status" in (cell or "").lower() for cell in row)
                    ),
                    None,
                )
                if header_index is None:
                    continue
                headers = [_normalize_header(cell) for cell in table[header_index]]
                for row in table[header_index + 1 :]:
                    values = [re.sub(r"\s+", " ", cell or "").strip() for cell in row]
                    record = dict(zip(headers, values, strict=False))
                    status = STATUS_LOOKUP.get(record.get("status", "").lower())
                    player_name = record.get("player_name", "")
                    if not status or not player_name:
                        continue
                    record["status"] = status
                    records.append(record)
    if not records:
        raise RuntimeError(
            "The latest official PDF contained no parseable injury rows."
        )
    return records


def merge_injury_records(
    snapshot: dict[str, Any],
    records: list[dict[str, str]],
    report_url: str,
) -> dict[str, Any]:
    updated = deepcopy(snapshot)
    by_name = {_player_key(record["player_name"]): record for record in records}
    for player in updated["players"]:
        key = _player_key(player["name"])
        record = by_name.get(key)
        player["status"] = record["status"] if record else "Available"
        player["status_reason"] = record.get("reason", "") if record else ""

    updated["meta"].update(
        {
            "mode": "live",
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "source_label": "Official NBA injury report + validated NBA statistics",
            "source_urls": [report_url, "https://github.com/swar/nba_api"],
            "notice": "",
        }
    )
    return updated


def validate_snapshot(snapshot: dict[str, Any]) -> None:
    team_ids = {team["id"] for team in snapshot.get("teams", [])}
    if len(team_ids) != 30:
        raise ValueError("A complete NBA snapshot must contain all 30 teams.")
    if any(player["team_id"] not in team_ids for player in snapshot.get("players", [])):
        raise ValueError("A player references a team missing from the snapshot.")
    invalid = {
        player["status"]
        for player in snapshot.get("players", [])
        if player["status"] not in STATUS_ORDER
    }
    if invalid:
        raise ValueError(f"Unknown injury statuses: {sorted(invalid)}")
    for conference in ("East", "West"):
        seeds = {
            int(team["seed"])
            for team in snapshot["teams"]
            if team["conference"] == conference
        }
        if seeds != set(range(1, 16)):
            raise ValueError(
                f"{conference} standings ranks must be exactly 1 through 15."
            )


def persist_supabase(
    snapshot: dict[str, Any],
    *,
    include_injury_snapshot: bool = True,
) -> None:
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError("Supabase credentials are required for automatic refresh.")

    from supabase import create_client

    client = create_client(url, key)
    captured_at = snapshot["meta"]["captured_at"]
    client.table("app_snapshots").upsert(
        {
            "snapshot_key": "latest",
            "captured_at": captured_at,
            "payload": snapshot,
            "source_urls": snapshot["meta"].get("source_urls", []),
            "validation_status": "valid",
        },
        on_conflict="snapshot_key",
    ).execute()
    if not include_injury_snapshot:
        return

    injury_rows = [
        {
            "captured_at": captured_at,
            "player_key": player["id"],
            "player_name": player["name"],
            "team_key": player["team_id"],
            "status": player["status"],
            "reason": player.get("status_reason", ""),
            "source_url": snapshot["meta"]["source_urls"][0],
        }
        for player in snapshot["players"]
    ]
    client.table("injury_snapshots").insert(injury_rows).execute()
