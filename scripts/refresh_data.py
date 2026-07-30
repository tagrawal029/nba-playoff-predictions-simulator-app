#!/usr/bin/env python3
"""Refresh the latest official injury snapshot and publish it to Supabase."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_snapshot  # noqa: E402
from src.refresh import (  # noqa: E402
    NoCurrentInjuryReport,
    default_injury_report_page,
    default_roster_season,
    default_standings_season,
    discover_latest_pdf,
    download_pdf,
    fetch_current_roster_assignments,
    fetch_current_standings,
    merge_injury_records,
    merge_roster_assignments,
    merge_standings,
    parse_injury_pdf,
    persist_supabase,
    validate_snapshot,
)


def main() -> None:
    snapshot = load_snapshot()
    standings_season = os.getenv("NBA_STANDINGS_SEASON") or default_standings_season()
    try:
        standings = fetch_current_standings(standings_season)
        snapshot = merge_standings(
            snapshot,
            standings,
            standings_season=standings_season,
        )
        print(f"Refreshed all {len(standings)} team standings for {standings_season}.")
    except Exception as error:
        print(f"Standings refresh unavailable ({error}); keeping cached ranks.")

    roster_season = os.getenv("NBA_ROSTER_SEASON") or default_roster_season()
    try:
        assignments = fetch_current_roster_assignments(roster_season)
        snapshot = merge_roster_assignments(
            snapshot,
            assignments,
            roster_season=roster_season,
        )
        print(
            f"Refreshed {len(assignments)} current player-team assignments "
            f"for {roster_season}."
        )
    except Exception as error:
        print(f"Roster refresh unavailable ({error}); keeping known assignments.")

    page_url = os.getenv("NBA_INJURY_REPORT_PAGE") or default_injury_report_page()
    has_injury_report = True
    try:
        pdf_url = discover_latest_pdf(page_url)
    except NoCurrentInjuryReport as error:
        print(f"{error} Keeping the last validated injury statuses.")
        has_injury_report = False
        pdf_url = ""
        records = []
        updated = snapshot
    else:
        records = parse_injury_pdf(download_pdf(pdf_url))
        updated = merge_injury_records(snapshot, records, pdf_url)

    validate_snapshot(updated)

    if os.getenv("WRITE_LOCAL_SNAPSHOT", "").lower() == "true":
        output_path = ROOT / "data" / "latest_snapshot.json"
        output_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")

    persist_supabase(
        updated,
        include_injury_snapshot=has_injury_report,
    )
    if has_injury_report:
        print(
            f"Published {len(records)} official injury rows from {pdf_url} "
            f"at {updated['meta']['captured_at']}."
        )
    else:
        print("Published the roster refresh without a new injury snapshot.")


if __name__ == "__main__":
    main()
