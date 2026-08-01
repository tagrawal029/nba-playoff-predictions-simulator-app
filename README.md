# NBA Playoff Predictions Simulator App

RIM//MODEL is the product experience inside the NBA Playoff Predictions
Simulator App. It combines team
quality, recent form, matchup context, rest, and pregame player availability to
forecast games, simulate best-of-seven series, and estimate championship odds.

The interface deliberately distinguishes real evidence from demonstration
content. Without a validated Supabase snapshot and trained model artifact, the
app launches in **Demonstration Mode** and never invents accuracy metrics.

## Product views

- **Matchup Lab** — game win probabilities, adjustable player availability, and
  plain-language probability drivers across all 30 teams.
- **Playoff Sim** — 20,000 reproducible simulations with a full round-by-round
  bracket, a 7–10 play-in tournament, official or custom fields, team spotlight
  paths, a bracket-chaos control, and universe rerolls.
- **Model Room** — feature contract, leakage controls, model-comparison method,
  and live-versus-demo status.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Run a live refresh manually

1. Create a Supabase project.
2. Run `supabase/schema.sql` in its SQL editor.
3. Add `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` to the app environment and
   the repository's GitHub Actions secrets.
4. Set the optional `NBA_INJURY_REPORT_PAGE` repository variable when the
   season changes.
5. Run the `Refresh NBA availability snapshot` workflow whenever you want to
   update the data.

The workflow runs only when manually dispatched. It refreshes all 30 conference
standings and current NBA player-to-team assignments before merging the latest
injury report, so bracket rank and player availability stay attached to the
correct teams. The app reads only the latest validated snapshot, keeps a
timestamp visible, and falls back to the bundled cache when the database cannot
be reached. If the official NBA page has no current report, the refresh exits
cleanly and preserves the last validated snapshot.

## Train on historical games

Create `data/processed/games.csv` with:

- `game_date`, `season`, and binary `home_win`
- `home_court`
- `net_rating_diff`
- `recent_form_diff`
- `rest_diff`
- `pace_diff`
- `matchup_diff`
- `injury_impact_diff`

Every rolling value must be shifted so it contains information available before
tip-off. Injury features are permitted only when a timestamped pregame report
exists.

```bash
python scripts/train_models.py \
  --holdout-season 2024-25 \
  --games data/processed/games.csv
```

The script compares logistic regression with calibrated gradient boosting,
selects by holdout log loss and Brier score, and writes the winning artifact to
`artifacts/model_bundle.joblib`.

## Test

```bash
pytest -q
```
