"""Shared model and product constants."""

STATUS_WEIGHTS = {
    "Available": 1.00,
    "Probable": 0.88,
    "Questionable": 0.52,
    "Limited": 0.65,
    "Doubtful": 0.16,
    "Out": 0.00,
}

STATUS_ORDER = [
    "Available",
    "Probable",
    "Questionable",
    "Limited",
    "Doubtful",
    "Out",
]

FEATURE_LABELS = {
    "home_court": "Home court",
    "net_rating_diff": "Net rating edge",
    "recent_form_diff": "Recent form",
    "rest_diff": "Rest advantage",
    "pace_diff": "Pace profile",
    "matchup_diff": "Offense vs. defense",
    "injury_impact_diff": "Player availability",
}
