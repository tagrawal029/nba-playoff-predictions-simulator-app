"""RIM//MODEL — an explainable NBA matchup and playoff simulator."""

from __future__ import annotations

import os
from datetime import datetime
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.constants import STATUS_ORDER
from src.data import load_snapshot, players_for_team, teams_by_id
from src.model import ProbabilityEngine, readable_contributions
from src.simulator import (
    default_playoff_field,
    projected_bracket,
    run_playoff_simulations,
)

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="NBA Playoff Predictions Simulator App",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

with (ROOT / "assets" / "styles.css").open("r", encoding="utf-8") as css_file:
    st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)


@st.cache_data(ttl=3600)
def get_snapshot() -> dict:
    return load_snapshot()


snapshot = get_snapshot()
teams = teams_by_id(snapshot)
engine = ProbabilityEngine()
meta = snapshot["meta"]
is_demo = meta.get("mode") != "live"
captured_at = datetime.fromisoformat(meta["captured_at"]).strftime(
    "%b %d, %Y · %I:%M %p"
)
roster_as_of = (
    datetime.fromisoformat(meta["roster_as_of"]).strftime("%b %d, %Y")
    if meta.get("roster_as_of")
    else None
)


def all_status_overrides() -> dict[str, str]:
    return {
        player["id"]: st.session_state.get(f"status_{player['id']}", player["status"])
        for player in snapshot["players"]
    }


def reset_snapshot_statuses() -> None:
    for player in snapshot["players"]:
        st.session_state[f"status_{player['id']}"] = player["status"]


def team_plate(team: dict, side: str) -> None:
    home_text = "HOME COURT" if side == "home" else "ROAD"
    st.markdown(
        f"""
        <div class="team-plate" data-code="{team["id"]}"
             style="--team-color:{team["color"]}">
          <div class="team-meta">{team["conference"]} · CONF RANK {team["seed"]} · {home_text}</div>
          <div class="team-name">{team["name"]}</div>
          <div class="team-statline">
            <span>NET {team["net_rating"]:+.1f}</span>
            <span>PACE {team["pace"]:.1f}</span>
            <span>FORM {team["recent_win_pct"]:.0%}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def availability_editor(team: dict) -> None:
    roster = players_for_team(snapshot, team["id"])
    st.markdown(
        f'<div class="section-kicker">{team["id"]} availability</div>',
        unsafe_allow_html=True,
    )
    for player in roster:
        left, right = st.columns([1.2, 1])
        with left:
            st.markdown(
                f"""
                <div class="availability-row">
                  <div>
                    <div class="player-name">{player["name"]}</div>
                    <div class="player-impact">Impact {player["impact"]:.1f} · Rotation share {player["minutes_share"]:.0%}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with right:
            current = st.session_state.get(f"status_{player['id']}", player["status"])
            st.selectbox(
                f"{player['name']} status",
                STATUS_ORDER,
                index=STATUS_ORDER.index(current),
                key=f"status_{player['id']}",
                label_visibility="collapsed",
            )


def contribution_chart(result, home: dict, away: dict) -> go.Figure:
    contributions = readable_contributions(result)
    labels = [item[0] for item in contributions][::-1]
    values = [item[1] for item in contributions][::-1]
    colors = [home["color"] if value >= 0 else away["color"] for value in values]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            hovertemplate="%{y}: %{x:.3f} log-odds<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#49515b", line_width=1)
    fig.update_layout(
        height=310,
        margin=dict(l=8, r=8, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#aab2bc", size=12),
        xaxis=dict(
            title="",
            showgrid=True,
            gridcolor="rgba(255,255,255,.06)",
            zeroline=False,
            tickformat=".1f",
        ),
        yaxis=dict(title="", showgrid=False),
        showlegend=False,
    )
    return fig


def champion_chart(
    results: dict[str, dict[str, float]],
    spotlight_id: str | None = None,
) -> go.Figure:
    ranked = sorted(
        (
            (teams[team_id]["short_name"], values["champion"], teams[team_id]["color"])
            for team_id, values in results.items()
        ),
        key=lambda row: row[1],
        reverse=True,
    )[:10]
    fig = go.Figure(
        go.Bar(
            x=[row[1] for row in ranked][::-1],
            y=[row[0] for row in ranked][::-1],
            orientation="h",
            marker_color=[row[2] for row in ranked][::-1],
            marker_opacity=[
                1.0
                if spotlight_id is None or teams[spotlight_id]["short_name"] == row[0]
                else 0.42
                for row in ranked
            ][::-1],
            text=[f"{row[1]:.1%}" for row in ranked][::-1],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        height=430,
        margin=dict(l=8, r=55, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#aab2bc", size=12),
        xaxis=dict(
            title="",
            tickformat=".0%",
            showgrid=True,
            gridcolor="rgba(255,255,255,.06)",
            zeroline=False,
        ),
        yaxis=dict(title="", showgrid=False),
        showlegend=False,
    )
    return fig


def roll_playoff_seed() -> None:
    current = int(st.session_state.get("playoff_seed", 24))
    st.session_state["playoff_seed"] = ((current * 73 + 41) % 9999) or 1


def compact_html(markup: str) -> str:
    """Keep generated HTML out of Markdown's indented-code parsing path."""

    return "".join(line.strip() for line in markup.splitlines())


def bracket_match_card(
    matchup: dict,
    spotlight_id: str,
) -> str:
    team_a = teams[matchup["team_a_id"]]
    team_b = teams[matchup["team_b_id"]]
    probability_a = matchup["team_a_probability"]
    winner_id = matchup["winner_id"]
    is_spotlight = spotlight_id in {
        matchup["team_a_id"],
        matchup["team_b_id"],
    }

    def team_line(team: dict, probability: float, display_seed: int) -> str:
        team_id = team["id"]
        classes = ["bracket-team"]
        if team_id == winner_id:
            classes.append("winner")
        if team_id == spotlight_id:
            classes.append("spotlight-team")
        return compact_html(
            f"""
          <div class="{" ".join(classes)}">
            <span class="bracket-seed">{display_seed}</span>
            <span class="bracket-name">{escape(team["short_name"])}</span>
            <span class="bracket-prob">{probability:.0%}</span>
          </div>
            """
        )

    card_classes = "bracket-card spotlight-card" if is_spotlight else "bracket-card"
    return compact_html(
        f"""
      <div class="{card_classes}"
           style="--team-a:{team_a["color"]};--team-b:{team_b["color"]}">
        {team_line(team_a, probability_a, int(matchup.get("team_a_seed", team_a["seed"])))}
        {team_line(team_b, 1 - probability_a, int(matchup.get("team_b_seed", team_b["seed"])))}
      </div>
        """
    )


def bracket_round(
    title: str,
    matchups: list[dict],
    spotlight_id: str,
    extra_class: str = "",
) -> str:
    cards = "".join(bracket_match_card(matchup, spotlight_id) for matchup in matchups)
    return compact_html(
        f"""
      <div class="bracket-round {extra_class}">
        <div class="bracket-round-label">{escape(title)}</div>
        <div class="bracket-round-stack count-{len(matchups)}">{cards}</div>
      </div>
        """
    )


def bracket_explorer(
    projection: dict,
    spotlight_id: str,
) -> str:
    champion = teams[projection["champion_id"]]
    finals = projection["finals"]
    return compact_html(
        f"""
      <section class="bracket-shell" aria-label="Projected NBA playoff bracket">
        <div class="bracket-pan-hint">Drag horizontally to explore the full bracket</div>
        <div class="bracket-scroll">
          <div class="bracket-grid">
            {bracket_round("East first round", projection["East"]["first_round"], spotlight_id, "delay-1")}
            {bracket_round("East semifinals", projection["East"]["semifinals"], spotlight_id, "delay-2")}
            {bracket_round("East final", projection["East"]["conference_final"], spotlight_id, "delay-3")}
            <div class="bracket-finals delay-4">
              <div class="bracket-round-label">NBA Finals</div>
              {bracket_match_card(finals, spotlight_id)}
              <div class="champion-lockup" style="--champion:{champion["color"]}">
                <span>Projected champion</span>
                <strong>{escape(champion["short_name"])}</strong>
                <small>Conference rank {champion["seed"]} · {champion["conference"]}</small>
              </div>
            </div>
            {bracket_round("West final", projection["West"]["conference_final"], spotlight_id, "delay-3")}
            {bracket_round("West semifinals", projection["West"]["semifinals"], spotlight_id, "delay-2")}
            {bracket_round("West first round", projection["West"]["first_round"], spotlight_id, "delay-1")}
          </div>
        </div>
      </section>
        """
    )


def play_in_explorer(
    projection: dict,
    spotlight_id: str,
) -> str:
    conference_lanes = []
    for conference in ("East", "West"):
        play_in = projection["play_in"][conference]
        game_cards = "".join(
            compact_html(
                f"""
              <div class="play-in-game">
                <div class="play-in-label">{escape(game["label"])}</div>
                {bracket_match_card(game, spotlight_id)}
              </div>
                """
            )
            for game in play_in["games"]
        )
        seven = teams[play_in["seed_7_id"]]
        eight = teams[play_in["seed_8_id"]]
        conference_lanes.append(
            compact_html(
                f"""
              <div class="play-in-lane">
                <div class="play-in-heading">{conference} play-in</div>
                <div class="play-in-games">{game_cards}</div>
                <div class="play-in-advancers">
                  <span>Projected through</span>
                  <strong>7 · {escape(seven["short_name"])}</strong>
                  <strong>8 · {escape(eight["short_name"])}</strong>
                </div>
              </div>
                """
            )
        )
    return compact_html(
        f"""
      <section class="play-in-shell" aria-label="Projected NBA play-in tournament">
        <div class="play-in-topline">
          <span>Play-in gateway</span>
          <strong>Seeds 7–10 fight for two playoff spots</strong>
        </div>
        <div class="play-in-grid">{"".join(conference_lanes)}</div>
      </section>
        """
    )


def spotlight_path(
    team_id: str,
    results: dict[str, dict[str, float]],
) -> str:
    team = teams[team_id]
    stages = results[team_id]
    path = [
        ("Make playoffs", stages["playoffs"]),
        ("Second round", stages["second_round"]),
        ("Conference finals", stages["conference_finals"]),
        ("NBA Finals", stages["finals"]),
        ("Champion", stages["champion"]),
    ]
    cards = "".join(
        compact_html(
            f"""
          <div class="path-step">
            <div class="path-label">{escape(label)}</div>
            <div class="path-value">{probability:.1%}</div>
            <div class="path-track">
              <div style="width:{probability * 100:.1f}%"></div>
            </div>
          </div>
            """
        )
        for label, probability in path
    )
    return compact_html(
        f"""
      <div class="spotlight-panel" style="--spotlight:{team["color"]}">
        <div class="spotlight-meta">
          {team["conference"]} · Conference rank {team["seed"]} · Focus path
        </div>
        <div class="spotlight-name">{escape(team["name"])}</div>
        <div class="path-grid">{cards}</div>
      </div>
        """
    )


st.markdown(
    f"""
    <div class="top-rail">
      <div class="brand">
        <div class="brand-mark"></div>
        <div class="brand-word">RIM//MODEL</div>
      </div>
      <div class="status-strip">
        <span class="status-dot {"demo" if is_demo else ""}"></span>
        {"Demo snapshot" if is_demo else "Live snapshot"} · {captured_at}
      </div>
    </div>
    <section class="hero">
      <div class="eyebrow">NBA probability lab / 01</div>
      <h1 class="hero-title">Forecast the bracket.<br><em>Stress-test the roster.</em></h1>
      <div class="hero-copy">
        An explainable playoff model that turns team form, matchup quality,
        rest, and player availability into game, series, and title odds.
      </div>
      <div class="source-note">
        {meta["source_label"]}
        {" · Rosters checked " + roster_as_of if roster_as_of else ""}
        · Refresh target: hourly · Cached fallback enabled
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)

if is_demo:
    st.markdown(
        f'<div class="callout"><strong>DEMONSTRATION MODE.</strong> {meta["notice"]}</div>',
        unsafe_allow_html=True,
    )

views = ["MATCHUP LAB", "PLAYOFF SIM", "MODEL ROOM"]
default_view = os.getenv("RIMMODEL_DEFAULT_VIEW", views[0])
view = st.radio(
    "Product view",
    views,
    index=views.index(default_view) if default_view in views else 0,
    horizontal=True,
    label_visibility="collapsed",
)


if view == "MATCHUP LAB":
    st.markdown(
        '<div class="section-kicker">Single-game forecast</div><div class="section-title">Build the matchup</div>',
        unsafe_allow_html=True,
    )
    controls = st.columns([1, 1, 0.55, 0.55])
    team_options = list(teams)
    with controls[0]:
        away_id = st.selectbox(
            "Away team",
            team_options,
            index=team_options.index("DAL"),
            format_func=lambda team_id: teams[team_id]["name"],
        )
    with controls[1]:
        default_home = "BOS" if away_id != "BOS" else "OKC"
        home_id = st.selectbox(
            "Home team",
            [team_id for team_id in team_options if team_id != away_id],
            index=[team_id for team_id in team_options if team_id != away_id].index(
                default_home
            ),
            format_func=lambda team_id: teams[team_id]["name"],
        )
    with controls[2]:
        away_rest = st.number_input("Away rest", 0, 7, int(teams[away_id]["rest_days"]))
    with controls[3]:
        home_rest = st.number_input("Home rest", 0, 7, int(teams[home_id]["rest_days"]))

    away = teams[away_id]
    home = teams[home_id]
    overrides = all_status_overrides()
    result = engine.predict(
        home,
        away,
        players_for_team(snapshot, home_id),
        players_for_team(snapshot, away_id),
        overrides,
        home_rest=home_rest,
        away_rest=away_rest,
    )

    left, center, right = st.columns([1, 1.35, 1])
    with left:
        team_plate(away, "away")
    with center:
        home_width = result.home_win_probability * 100
        away_width = 100 - home_width
        st.markdown(
            f"""
            <div class="prob-stage">
              <div class="section-kicker">{result.model_name}</div>
              <div class="prob-head">
                <div class="prob-side">
                  <div class="prob-number">{result.away_win_probability:.0%}</div>
                  <div class="prob-team">{away["short_name"]} win</div>
                </div>
                <div class="prob-divider">×</div>
                <div class="prob-side right">
                  <div class="prob-number">{result.home_win_probability:.0%}</div>
                  <div class="prob-team">{home["short_name"]} win</div>
                </div>
              </div>
              <div class="prob-track">
                <div style="width:{away_width:.1f}%;background:{away["color"]}"></div>
                <div style="width:{home_width:.1f}%;background:{home["color"]}"></div>
              </div>
              <div class="prob-foot">
                <span>Pregame probability</span>
                <span>Calibrated target</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        team_plate(home, "home")

    st.markdown("<br>", unsafe_allow_html=True)
    driver_col, availability_col = st.columns([1.15, 1], gap="large")
    with driver_col:
        st.markdown(
            '<div class="section-kicker">Why the line moved</div><div class="section-title">Probability drivers</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            contribution_chart(result, home, away),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        stat_cols = st.columns(3)
        values = [
            (
                f"{result.home_missing_impact:.2f}",
                f"{home['id']} missing impact",
            ),
            (
                f"{result.away_missing_impact:.2f}",
                f"{away['id']} missing impact",
            ),
            (
                f"{result.features['net_rating_diff']:+.1f}",
                "Net rating edge",
            ),
        ]
        for column, (value, label) in zip(stat_cols, values, strict=True):
            with column:
                st.markdown(
                    f'<div class="micro-stat"><div class="micro-value">{value}</div><div class="micro-label">{label}</div></div>',
                    unsafe_allow_html=True,
                )

    with availability_col:
        st.markdown(
            '<div class="section-kicker">Scenario controls</div><div class="section-title">Availability board</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Latest known status is preselected. Change any player to recalculate immediately."
        )
        availability_editor(away)
        st.markdown("<br>", unsafe_allow_html=True)
        availability_editor(home)
        st.button(
            "RESET TO SNAPSHOT STATUS",
            on_click=reset_snapshot_statuses,
        )


elif view == "PLAYOFF SIM":
    if "playoff_seed" not in st.session_state:
        st.session_state["playoff_seed"] = 24
    st.markdown(
        '<div class="section-kicker">Monte Carlo futures</div><div class="section-title">Playoff simulation room</div>',
        unsafe_allow_html=True,
    )
    setting_cols = st.columns([0.58, 0.42, 0.72, 0.56])
    with setting_cols[0]:
        simulation_count = st.number_input(
            "Simulations", 1_000, 50_000, 20_000, step=1_000
        )
    with setting_cols[1]:
        random_seed = st.number_input(
            "Random seed",
            min_value=1,
            max_value=9999,
            key="playoff_seed",
        )
    with setting_cols[2]:
        chaos_level = st.slider(
            "Bracket chaos",
            0,
            100,
            20,
            step=5,
            help="Higher values flatten series odds toward 50/50 and create more upsets.",
        )
    with setting_cols[3]:
        st.markdown(
            '<div class="control-kicker">Fresh sample</div>',
            unsafe_allow_html=True,
        )
        st.button(
            "ROLL NEW UNIVERSE",
            on_click=roll_playoff_seed,
            use_container_width=True,
        )

    official_field = default_playoff_field(snapshot)
    source_col, source_note_col = st.columns([0.8, 1.2])
    with source_col:
        field_source = st.radio(
            "Bracket field",
            ["OFFICIAL STANDINGS", "CUSTOM FIELD"],
            horizontal=True,
            help=(
                "Official standings use the latest validated conference ranks. "
                "Custom field lets you replace and reseed the top ten."
            ),
        )
    with source_note_col:
        standings_label = meta.get(
            "standings_source_label",
            "Official NBA conference standings",
        )
        standings_season = meta.get("standings_season", "Current season")
        st.markdown(
            compact_html(
                f"""
              <div class="field-source-note">
                <span>Field source</span>
                <strong>{escape(standings_label)}</strong>
                <small>{escape(standings_season)} · Seeds 7–10 enter the play-in</small>
              </div>
                """
            ),
            unsafe_allow_html=True,
        )

    active_field = official_field
    if field_source == "CUSTOM FIELD":
        east_names = [
            teams[team_id]["name"] for team_id in official_field["East"].values()
        ]
        west_names = [
            teams[team_id]["name"] for team_id in official_field["West"].values()
        ]
        field_frame = pd.DataFrame(
            {
                "Seed": list(range(1, 11)),
                "East": east_names,
                "West": west_names,
            }
        )
        team_id_by_name = {team["name"]: team_id for team_id, team in teams.items()}
        with st.expander("EDIT THE TOP-TEN FIELD", expanded=True):
            st.caption(
                "Choose one unique team per row. Seeds 1–6 qualify directly; "
                "seeds 7–10 enter the play-in."
            )
            edited_field = st.data_editor(
                field_frame,
                hide_index=True,
                use_container_width=True,
                num_rows="fixed",
                disabled=["Seed"],
                column_config={
                    "Seed": st.column_config.NumberColumn(width="small"),
                    "East": st.column_config.SelectboxColumn(
                        options=[
                            team["name"]
                            for team in snapshot["teams"]
                            if team["conference"] == "East"
                        ],
                        required=True,
                    ),
                    "West": st.column_config.SelectboxColumn(
                        options=[
                            team["name"]
                            for team in snapshot["teams"]
                            if team["conference"] == "West"
                        ],
                        required=True,
                    ),
                },
                key="custom_playoff_field",
            )
        east_selection = list(edited_field["East"])
        west_selection = list(edited_field["West"])
        if len(set(east_selection)) < 10 or len(set(west_selection)) < 10:
            st.error(
                "Each conference needs ten unique teams. "
                "The official field remains active until duplicates are removed."
            )
        else:
            active_field = {
                "East": {
                    seed: team_id_by_name[name]
                    for seed, name in zip(range(1, 11), east_selection, strict=True)
                },
                "West": {
                    seed: team_id_by_name[name]
                    for seed, name in zip(range(1, 11), west_selection, strict=True)
                },
            }

    chaos_label = (
        "CHALK"
        if chaos_level < 25
        else "BALANCED"
        if chaos_level < 60
        else "MAXIMUM CHAOS"
    )
    st.markdown(
        f"""
        <div class="simulation-strip">
          <span class="sim-live"></span>
          <strong>{int(simulation_count):,} futures</strong>
          <span>Seed {int(random_seed)}</span>
          <span>Scenario: {chaos_label}</span>
          <span>NBA 2–2–1–1–1 schedule</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    overrides = all_status_overrides()
    state_key = (
        int(simulation_count),
        int(random_seed),
        int(chaos_level),
        tuple(sorted(overrides.items())),
        tuple(
            (conference, seed, team_id)
            for conference in ("East", "West")
            for seed, team_id in sorted(active_field[conference].items())
        ),
    )
    if st.session_state.get("simulation_state_key") != state_key:
        with st.spinner("Casting bracket futures…"):
            st.session_state["simulation_results"] = run_playoff_simulations(
                snapshot,
                engine,
                overrides,
                simulations=int(simulation_count),
                random_seed=int(random_seed),
                chaos_level=int(chaos_level),
                field=active_field,
            )
            st.session_state["simulation_state_key"] = state_key
    results = st.session_state["simulation_results"]

    active_team_ids = {
        team_id
        for conference in ("East", "West")
        for team_id in active_field[conference].values()
    }
    spotlight_options = sorted(
        active_team_ids,
        key=lambda team_id: results[team_id]["champion"],
        reverse=True,
    )
    bracket_title_col, spotlight_control_col = st.columns([1.35, 0.65])
    with bracket_title_col:
        st.markdown(
            '<div class="section-kicker">Every round, one canvas</div><div class="section-title">Projected bracket</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "The bracket follows the most likely winner in each series. "
            "Hover the cards and spotlight a team to trace its path."
        )
    with spotlight_control_col:
        spotlight_id = st.selectbox(
            "Spotlight path",
            spotlight_options,
            format_func=lambda team_id: (
                f"{teams[team_id]['name']} · {results[team_id]['champion']:.1%} title"
            ),
        )

    projection = projected_bracket(
        snapshot,
        engine,
        overrides,
        chaos_level=int(chaos_level),
        field=active_field,
    )
    st.markdown(
        play_in_explorer(projection, spotlight_id),
        unsafe_allow_html=True,
    )
    st.markdown(
        bracket_explorer(projection, spotlight_id),
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    chart_col, path_col = st.columns([1.04, 0.96], gap="large")
    with chart_col:
        st.markdown(
            '<div class="section-kicker">Title field</div><div class="section-title">Championship odds</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            champion_chart(results, spotlight_id),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with path_col:
        st.markdown(
            '<div class="section-kicker">Follow one team</div><div class="section-title">Spotlight path</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            spotlight_path(spotlight_id, results),
            unsafe_allow_html=True,
        )
        st.caption(
            "Change player availability in Matchup Lab; those overrides persist "
            "into every bracket simulation."
        )

    probability_rows = []
    for team_id, stages in results.items():
        probability_rows.append(
            {
                "Team": teams[team_id]["name"],
                "Conference": teams[team_id]["conference"],
                "Rank": teams[team_id]["seed"],
                "Record": (
                    f"{teams[team_id].get('wins', 0)}–{teams[team_id].get('losses', 0)}"
                ),
                "Make playoffs": stages["playoffs"],
                "Second round": stages["second_round"],
                "Conference finals": stages["conference_finals"],
                "NBA Finals": stages["finals"],
                "Champion": stages["champion"],
            }
        )
    probability_frame = pd.DataFrame(probability_rows).sort_values(
        "Champion", ascending=False
    )
    with st.expander("OPEN ALL 30 TEAM PROBABILITY TABLE"):
        st.caption(
            "All 30 teams remain available in Matchup Lab. Teams outside the "
            "selected top ten show 0% postseason odds."
        )
        st.dataframe(
            probability_frame.style.format(
                {
                    "Make playoffs": "{:.1%}",
                    "Second round": "{:.1%}",
                    "Conference finals": "{:.1%}",
                    "NBA Finals": "{:.1%}",
                    "Champion": "{:.1%}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


else:
    st.markdown(
        '<div class="section-kicker">Trust before theater</div><div class="section-title">Model room</div>',
        unsafe_allow_html=True,
    )
    if engine.is_trained:
        st.success(
            f"Loaded production artifact: {engine.model_name}. Evaluation is sourced from its holdout report."
        )
    else:
        st.markdown(
            '<div class="callout"><strong>NO FAKE SCOREBOARD.</strong> The repository does not invent model accuracy for the demonstration snapshot. Run the training pipeline on validated historical data to populate holdout log loss, calibration, accuracy, and ROC-AUC.</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="flow">
          <div class="flow-step"><div class="flow-num">01</div><div class="flow-title">Collect</div><div class="flow-copy">NBA game logs, team form, player history, timestamped injury reports.</div></div>
          <div class="flow-step"><div class="flow-num">02</div><div class="flow-title">Shift</div><div class="flow-copy">Every rolling feature stops before tip-off. No postgame availability leakage.</div></div>
          <div class="flow-step"><div class="flow-num">03</div><div class="flow-title">Compare</div><div class="flow-copy">Logistic baseline versus calibrated gradient boosting on a future-season holdout.</div></div>
          <div class="flow-step"><div class="flow-num">04</div><div class="flow-title">Ship</div><div class="flow-copy">Hourly injury refresh, validated snapshot, cached fallback, visible timestamp.</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(4)
    metric_values = [
        ("PRIMARY", "Log loss"),
        ("CALIBRATION", "Brier score"),
        ("SECONDARY", "ROC-AUC"),
        ("HOLDOUT", "Newest season"),
    ]
    for column, (value, label) in zip(metric_cols, metric_values, strict=True):
        with column:
            st.markdown(
                f'<div class="micro-stat"><div class="micro-value">{value}</div><div class="micro-label">{label}</div></div>',
                unsafe_allow_html=True,
            )

    detail_left, detail_right = st.columns(2)
    with detail_left:
        st.markdown(
            '<div class="section-kicker">Feature contract</div><div class="section-title">Known before tip-off</div>',
            unsafe_allow_html=True,
        )
        feature_rows = [
            ("Team quality", "Offensive, defensive, and net rating"),
            ("Form", "Season-to-date plus shifted rolling ten games"),
            ("Context", "Home court, rest differential, pace"),
            ("Players", "Minutes share, usage, efficiency, estimated impact"),
            ("Availability", "Empirical probability by official injury status"),
        ]
        for title, copy in feature_rows:
            st.markdown(
                f'<div class="availability-row"><div><div class="player-name">{title}</div><div class="player-impact">{copy}</div></div></div>',
                unsafe_allow_html=True,
            )
    with detail_right:
        st.markdown(
            '<div class="section-kicker">Guardrails</div><div class="section-title">Leakage controls</div>',
            unsafe_allow_html=True,
        )
        guardrails = [
            ("Time split", "Newest completed season remains untouched"),
            ("Injuries", "Only timestamped pregame reports are eligible"),
            ("Rolling data", "Current game is shifted out of every feature"),
            ("Missing reports", "Fallback to team-only prediction"),
            ("Truth in UI", "Freshness and demo/live state stay visible"),
        ]
        for title, copy in guardrails:
            st.markdown(
                f'<div class="availability-row"><div><div class="player-name">{title}</div><div class="player-impact">{copy}</div></div></div>',
                unsafe_allow_html=True,
            )


st.markdown(
    """
    <div class="footer-line">
      <span>RIM//MODEL · Explainable basketball forecasts</span>
      <span>No betting advice · Probabilities, not promises</span>
    </div>
    """,
    unsafe_allow_html=True,
)
