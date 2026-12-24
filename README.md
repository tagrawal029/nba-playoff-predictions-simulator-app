# NBA Playoff Simulator

Pick who's hurt, then play out the NBA playoffs 20,000 times and see who wins the title.

![The simulation page, with a projected bracket](docs/playoff-after.png)

I made this as a Streamlit app with three pages:

- Matchup Lab gives the win probability for any two of the 30 teams. You can sit or return players and see what changes.
- Playoff Sim runs the whole postseason, including the play-in for seeds 7 to 10, and shows each team's title odds. You can follow one team's path or turn up "bracket chaos" for more upsets.
- Model Room shows which features the model uses and how it's tested.

![The play-in games for seeds 7 to 10](docs/warriors-play-in.png)

## What's real and what's a demo

A fresh copy has no live data and no trained model, so it opens in Demonstration Mode with sample data. It says so on screen and doesn't show an accuracy number. For real predictions you need both (below).

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Train a model

Put your games in `data/processed/games.csv` with these columns: `game_date`, `season`, `home_win` (0 or 1), `home_court`, `net_rating_diff`, `recent_form_diff`, `rest_diff`, `pace_diff`, `matchup_diff` and `injury_impact_diff`.

Only use what was known before tip-off. Rolling stats have to be shifted by a game, and injuries need a timestamped pregame report.

```bash
python scripts/train_models.py \
  --holdout-season 2024-25 \
  --games data/processed/games.csv
```

This trains a logistic regression and a gradient boosting model, tests both on the season you held out, and saves the better one to `artifacts/model_bundle.joblib`.

## Refresh the injuries

1. Create a Supabase project and run `supabase/schema.sql` in its SQL editor.
2. Add `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` to the app's environment and to the repo's GitHub Actions secrets.
3. Run the `Refresh NBA availability snapshot` workflow whenever you want new data. It only runs when you start it.

When the season changes, you can also set the `NBA_INJURY_REPORT_PAGE` repository variable. If the database is down, the app uses the copy saved in the repo. If there's no current injury report, the refresh keeps the last injury statuses.

## Tests

```bash
pytest -q
```
