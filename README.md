# Fantasy Football RB Points Prediction

Summary
This directory contains the code for the final project of the DSCI_D590 AI On Ramp course. The project builds a sequence-based model (Transformer) to predict fantasy points (PPR) for running backs using up to 8 previous games. It includes data ingestion, dataset utilities, model definition, training/evaluation pipelines, backtesting and visualizations.

Contents
- backtest_module.py — helper functions to backtest predictions for a player/league.
- baseline.py — simple models (recent averages, linear, ridge) that the Transformer has to beat.
- benchmark.py — scores every model on the same rows with the same metrics.
- predict.py — ranked RB predictions for an upcoming week.
- metrics.py — point-prediction metrics shared by all scripts.
- config.py — feature / target names and other lightweight configuration.
- data_load.py — downloads NFL weekly data, cleans it, builds 8‑week sequences and saves CSV splits:
  - rb_sequences_full.csv
  - rb_train.csv
  - rb_val.csv
  - rb_test.csv
- dataset.py — RBSequenceDataset (PyTorch Dataset) that returns:
  - seq_feats [T, F], seq_mask [T], context_feats [C], y_reg, y_cls
- evaluate_model.py — functions to backtest/evaluate model on players and the league; returns metrics & league DataFrame.
- league_visualization.py — functions to generate league-level plots (MAE heatmap, ROC, calibration, etc.).
- player_visualization.py — functions to generate player-level plots and dashboards.
- model.py — RBTransformerModel (positional encoding, transformer encoder, regression + 3‑class classification head).
- run_experiment.py — high-level experiment runner: builds datasets, initializes model, trains, loads best checkpoint, evaluates and generates plots.
- train.py — training & evaluation functions (train_one_epoch, evaluate, run_training).

Requirements
Python 3.14 with the packages in requirements.txt (including PyTorch). From the repository root:

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

On Linux the default torch wheel includes CUDA support. If it doesn't match your GPU driver, pick another at https://pytorch.org/get-started/locally. Scripts fall back to the CPU when no GPU is available.

Quick start (recommended)
1. Clone repository and change directory
   git clone https://github.com/sgscott113/football-ai.git
   cd football-ai

2. Install dependencies (see Requirements above)

3. Prepare data (downloads NFL weekly data and creates sequence CSVs)
   python data_load.py
   Output files will be saved to data/

4. Run the full experiment (train, evaluate, plots)
   python run_experiment.py
   This script:
   - Initializes RBTransformerModel
   - Trains with early stopping and saves best model at data/best_model.pth
   - Evaluates on the validation season
   - Runs a backtest for a sample player and generates player/league plots

Weekly predictions
  python predict.py
- Finds the next week with games to play, downloads the latest stats, rosters, schedule and injury report, and saves a ranked list to data/predictions/. Add --season and --week to choose a week.
- Uses ridge regression (PRODUCTION_MODEL in baseline.py), refitted each time on every game before that week.
- Predictions assume the player plays. Injury status is shown but doesn't change the number. Players ruled out are listed last.
- Run it after Monday night's stats are published, and again after the final injury reports.

Common single-step usage
- Compare all models on the validation season (--by-week adds a weekly breakdown):
  python benchmark.py

- Data pipeline only:
  python data_load.py

- Run full experiment (training + evaluation + plots):
  python run_experiment.py

Evaluation rules
- Seasons are set in config.py: train 2009-2023, validation 2024, test 2025. Rerun data_load.py after changing them.
- The main metric is MAE in PPR points. The score to beat is the average of the last 8 games.
- Make every modelling decision on the validation season. Only run `python benchmark.py --final-test` once v1 is finished.

- Every regular-season RB game is scored, from a player's second game onward. History carries over between seasons.
- "Regulars" in the benchmark are players averaging 8+ carries and targets over their recent games.

Tests
  python -m pytest

Notes on configuration
- The main feature list and target name are in config.py. Edit config.py if you want to change which columns are used.
- run_experiment.py accepts parameters (inside the file’s run_experiment function signature). To change hyperparameters (batch size, lr, epochs, save path), edit run_experiment.py or import/run the function from a Python session.

Outputs
Suggested output directories (and where scripts write by default):
- data/
  - rb_sequences_full.csv, rb_train.csv, rb_val.csv, rb_test.csv
  - best_model.pth
  - plots/players/
  - plots/league/

Reproducibility & PyTorch (CUDA) advice
- requirements.txt sets minimum versions, not exact pins.
- Do NOT force a CUDA-specific torch wheel in requirements.txt; see Requirements above.

Developer / contributor notes
- train.py provides modular training utilities. If you want to run only training or integrate with other experiment frameworks, import run_training() and evaluate() from train.py.
- If you add heavy outputs (models, figures, logs), add them to .gitignore (e.g., data/models/, data/plots/).
- Consider adding an INSTALL.md or Dockerfile for fully reproducible environments.

Troubleshooting
- If data_load.py fails to download data, check that your network allows access to github.com. The script stops with an error rather than continuing without real data. Season files come from https://github.com/nflverse/nflverse-data/releases/tag/stats_player and are cached in data/raw/; delete a cached file to download it again.
- If CUDA/PyTorch issues occur, verify your NVIDIA driver and CUDA compatibility with nvidia-smi and the PyTorch install guide.
