# NBA Playoff Predictions Simulator

RIM//MODEL is a Streamlit app that predicts NBA playoff games and simulates the whole postseason. It looks at team quality, recent form, matchups, rest, and which players are actually available before a game, then uses that to forecast single games, best-of-seven series, and each team's odds of winning the title.

If there's no validated Supabase snapshot or trained model available, the app opens in Demonstration Mode. In that mode it shows sample data and does not report any accuracy numbers, so it's always clear what's real and what's a demo.

## What's in the app

The app has three views. Matchup Lab gives win probabilities for any game between the 30 teams, and you can sit or return players to see which factors are driving the prediction. Playoff Sim runs 20,000 simulations you can reproduce, with a full round-by-round bracket, the 7 to 10 play-in tournament, official or custom fields, a path view for any team, a "bracket chaos" slider, and rerolls. Model Room shows the features the model uses, how leakage is prevented, how models are compared, and whether the app is running on live or demo data.

## Run it locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Refresh the live data

Create a Supabase project and run `supabase/schema.sql` in its SQL editor. Then add `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` to the app environment and to the repo's GitHub Actions secrets. When the season changes, you can also set the `NBA_INJURY_REPORT_PAGE` repository variable. After that, run the `Refresh NBA availability snapshot` workflow whenever you want new data.

The workflow only runs when you start it manually. It pulls the current standings and every player's current team first, then merges in the latest injury report, so seeds and injuries line up with the right teams. The app always reads the latest validated snapshot and shows when it was taken. If the database can't be reached, it falls back to the bundled cache, and if the NBA has no current injury report, the refresh stops and keeps the last good snapshot.

## Train on historical games

Create `data/processed/games.csv` with the columns `game_date`, `season`, `home_win` (0 or 1), `home_court`, `net_rating_diff`, `recent_form_diff`, `rest_diff`, `pace_diff`, `matchup_diff` and `injury_impact_diff`.

Every rolling stat has to be shifted so it only uses information from before tip-off. Injury features are only allowed when there's a timestamped pregame report.

```bash
python scripts/train_models.py \
  --holdout-season 2024-25 \
  --games data/processed/games.csv
```

The script trains a logistic regression and a calibrated gradient boosting model, picks the one with the better holdout log loss and Brier score, and saves it to `artifacts/model_bundle.joblib`.

## Tests

```bash
pytest -q
```
