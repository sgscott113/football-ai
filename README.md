# Fantasy Football Points Predictor

Predicts weekly PPR points for NFL quarterbacks, running backs, wide receivers and tight ends. Each position has its own small Transformer, which reads a player's last 8 games, his longer history and the upcoming matchup. It has to beat simpler models on past seasons to stay in use. Scoring is full PPR, with 4 points per passing touchdown, 1 per 25 passing yards and −2 per interception.

## Setup

Python 3.14, from the repository root:

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

On Linux the default torch wheel includes CUDA support. If it doesn't match your GPU driver, pick another at https://pytorch.org/get-started/locally. Everything falls back to the CPU when there is no GPU.

## Weekly predictions

    python predict.py                        # next week with games to play, every position
    python predict.py --position RB          # one position, quicker
    python predict.py --season 2026 --week 15
    python predict.py --model ridge          # simpler model, trains instantly

This downloads the latest data, retrains on every game before that week, and saves a ranked list per position to `data/predictions/`. All four positions take about 4 minutes on a GPU.

- Run it after Monday night's stats are published, and again after the final injury reports.
- Predictions assume the player plays. Players listed as Out or Doubtful are put last, without a rank.
- `expected_touches` is how many carries and targets we expect, after making each team's players at that position add up. For quarterbacks it counts dropbacks (pass attempts and sacks) and carries.
- `start_chance` (quarterbacks only) is the chance he starts, based mostly on his share of the team's dropbacks in its last 1 and 3 games and any games missed. Each team's chances add up to 1, and the team's dropbacks are split by them. Quarterbacks under 10% are listed with ruled-out players, without a rank. Teams whose likeliest starter is under 80% are listed as unclear: check the news there.
- `teammate_touches_out` is the work (carries and targets a game) left behind by teammates who are out. `teammate_touches_back` is work belonging to available teammates who missed some of the team's last 8 games.
- It stops with an error if stats or snap counts for a finished game aren't published yet.
- Week 1 can't be predicted until nflverse publishes that season's files.

## Keeping score against the experts

    python tracker.py                        # every finished week this season
    python tracker.py --week 15              # one week, with the biggest disagreements

Each `predict.py` run with the default model saves its predictions to `track_record/`, only for games that haven't kicked off. The last save before each kickoff is the one that counts. Commit that folder: it can't be recreated later.

Expert rankings are used only here, for scoring. They never reach the model or the weekly list. The archive usually captures them on Fridays, so Thursday games count toward our average miss but not the comparison.

## Comparing models

    python data_load.py                      # build the train/validation/test files
    python benchmark.py                      # score every model on the validation season (RB)
    python benchmark.py --position WR        # or TE or QB; expert_benchmark.py takes this too
    python benchmark.py --by-week
    python expert_benchmark.py               # compare with FantasyPros expert rankings, 2021-2024
    python run_experiment.py                 # one RB Transformer in detail, with plots

Rules:

- Seasons are set in `config.py`: train 2014-2023, validation 2024, test 2025. Rerun `data_load.py` after changing them.
- The main metric is MAE in PPR points. "Regulars" average 8+ carries and targets over their recent games (5+ for WR, 4+ for TE, 20+ dropbacks and carries for QB).
- Make every modelling decision on past seasons up to 2024. Only run `python benchmark.py --final-test` once v1 is finished.
- The model `predict.py` uses by default (`DEFAULT_MODEL`) should be the benchmark's winner.

## Model inputs

- Last 8 games, across seasons: carries, targets, yards, touchdowns, PPR points and share of snaps. Quarterbacks have pass attempts, passing yards and touchdowns, interceptions and sacks in place of the receiving stats.
- Longer history: average points and touches over the last 16 and 32 games and the long run, best stretch, draft position and years played.
- Matchup: points the opponent has allowed to the position recently, the team's implied score and spread from betting lines, home or away.
- Availability: teammates' work left behind by absences, work coming back as teammates return or join, weeks missed, games this season, change of team.
- Workload: expected touches for the player, his rivals and the team's whole position group, adjusted so each group adds up.

## Files

| File | Purpose |
|---|---|
| `predict.py` | Weekly predictions |
| `benchmark.py` | Compares all models on the same games |
| `baseline.py` | Simple models to beat |
| `tracker.py` | Scores saved weekly predictions against the experts |
| `expert_benchmark.py` | Compares us with weekly expert consensus rankings |
| `model.py`, `dataset.py`, `train.py` | The Transformer, its data format and training |
| `data_load.py` | Cleans stats, builds game histories, writes the splits |
| `features.py` | Longer history, matchup, betting and availability inputs |
| `workload.py` | Expected touches that add up across each team's position group |
| `download.py` | Cached nflverse downloads |
| `config.py` | Paths, season splits, position settings and the list of inputs |
| `metrics.py`, `evaluate_model.py` | Shared metrics and the detailed report |
| `run_experiment.py`, `*_visualization.py` | Detailed run and plots |

## Tests

    python -m pytest

## Data

All data comes from [nflverse](https://github.com/nflverse/nflverse-data/releases) and is cached in `data/raw/`. Files for a season still in progress are downloaded again on each run. Nothing under `data/` is committed. Past expert rankings come from the [DynastyProcess](https://github.com/dynastyprocess/data) archive of FantasyPros.
