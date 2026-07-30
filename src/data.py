"""Snapshot loading with Supabase-first and local-cache fallback behavior."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOCAL_SNAPSHOT = ROOT / "data" / "demo_snapshot.json"
LEAGUE_POOL = ROOT / "data" / "league_2025_26.json"


def _hydrate_league_pool(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Attach the canonical 30-team standings pool to a forecast snapshot."""

    with LEAGUE_POOL.open("r", encoding="utf-8") as handle:
        league = json.load(handle)

    updated = deepcopy(snapshot)
    if len(updated.get("teams", [])) < 30:
        updated["teams"] = league["teams"]
    if updated.get("meta", {}).get("mode") != "live":
        existing_player_ids = {player["id"] for player in updated.get("players", [])}
        updated.setdefault("players", []).extend(
            player
            for player in league.get("tracked_players", [])
            if player["id"] not in existing_player_ids
        )

    league_meta = league["meta"]
    source_urls = updated.setdefault("meta", {}).setdefault("source_urls", [])
    if league_meta["source_url"] not in source_urls:
        source_urls.append(league_meta["source_url"])
    updated["meta"].setdefault("standings_season", league_meta["season"])
    updated["meta"].setdefault("standings_as_of", league_meta["standings_as_of"])
    updated["meta"].setdefault("standings_source_url", league_meta["source_url"])
    updated["meta"].setdefault("standings_source_label", league_meta["source_label"])
    updated["meta"].setdefault("standings_notice", league_meta["metrics_notice"])
    if updated["meta"].get("mode") != "live":
        updated["meta"]["source_label"] = (
            "Official 2025-26 standings · demonstration forecast ratings"
        )
        existing_notice = updated["meta"].get("notice", "").rstrip()
        if league_meta["metrics_notice"] not in existing_notice:
            updated["meta"]["notice"] = (
                f"{existing_notice} {league_meta['metrics_notice']}"
            ).strip()
    return updated


def _load_local_snapshot(path: Path = LOCAL_SNAPSHOT) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return _hydrate_league_pool(json.load(handle))


def _load_supabase_snapshot() -> dict[str, Any] | None:
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        return None

    try:
        from supabase import create_client

        client = create_client(url, key)
        response = (
            client.table("app_snapshots")
            .select("payload,captured_at,validation_status")
            .eq("snapshot_key", "latest")
            .limit(1)
            .execute()
        )
        if not response.data:
            return None
        row = response.data[0]
        if row.get("validation_status") != "valid":
            return None
        payload = row["payload"]
        payload.setdefault("meta", {})["captured_at"] = row["captured_at"]
        payload["meta"]["mode"] = "live"
        return payload
    except Exception:
        return None


def load_snapshot() -> dict[str, Any]:
    """Load the latest validated snapshot, falling back to the bundled cache."""

    live = _load_supabase_snapshot()
    return _hydrate_league_pool(live) if live is not None else _load_local_snapshot()


def teams_by_id(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {team["id"]: team for team in snapshot["teams"]}


def players_for_team(snapshot: dict[str, Any], team_id: str) -> list[dict[str, Any]]:
    return [player for player in snapshot["players"] if player["team_id"] == team_id]
