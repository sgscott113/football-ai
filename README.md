# Fantasy Football RB Points Prediction

Summary
This directory contains the code for the final project of the DSCI_D590 AI On Ramp course. The project builds a sequence-based model (Transformer) to predict fantasy points (PPR) for running backs using an 8-week history. It includes data ingestion, dataset utilities, model definition, training/evaluation pipelines, backtesting and visualizations.

Contents
- backtest_module.py — helper functions to backtest predictions for a player/league.
- baseline.py — simple linear regression baseline that trains/evaluates on the flattened 8-week features.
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
A requirements.txt file has been added. Install non-PyTorch dependencies with:

pip install -r requirements.txt

Important: For PyTorch (torch) install the wheel that matches your CUDA runtime. Example for CUDA 12.8:

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
See https://pytorch.org/get-started/locally for the exact command for your environment.

Quick start (recommended)
1. Clone repository and change directory
   git clone https://github.com/sgscott113/sgsDSCID590_aiOnRamp.git
   cd sgsDSCID590_aiOnRamp

2. Install dependencies
   pip install -r final_project2/requirements.txt
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

3. Prepare data (downloads NFL weekly data and creates sequence CSVs)
   python final_project2/data_load.py
   Output files will be saved to final_project2/data/

4. Run the full experiment (train, evaluate, plots)
   python final_project2/run_experiment.py
   This script:
   - Initializes RBTransformerModel
   - Trains with early stopping and saves best model at final_project2/data/best_model.pth
   - Evaluates on test season (default 2024)
   - Runs a backtest for a sample player and generates player/league plots

Common single-step usage
- Baseline evaluation:
  python final_project2/baseline.py

- Data pipeline only:
  python final_project2/data_load.py

- Run full experiment (training + evaluation + plots):
  python final_project2/run_experiment.py

Notes on configuration
- The main feature list and target name are in final_project2/config.py. Edit config.py if you want to change which columns are used.
- run_experiment.py accepts parameters (inside the file’s run_experiment function signature). To change hyperparameters (batch size, lr, epochs, save path), edit run_experiment.py or import/run the function from a Python session.

Outputs
Suggested output directories (and where scripts write by default):
- final_project2/data/
  - rb_sequences_full.csv, rb_train.csv, rb_val.csv, rb_test.csv
  - best_model.pth
  - plots/players/
  - plots/league/

Reproducibility & PyTorch (CUDA) advice
- The repo pins non-PyTorch packages in final_project2/requirements.txt for reproducibility.
- Do NOT force a CUDA-specific torch wheel in requirements.txt. Install the correct PyTorch wheel for your CUDA version (CUDA 12.8 in your environment) using the official PyTorch instructions. This prevents installing an incompatible wheel.

Developer / contributor notes
- train.py provides modular training utilities. If you want to run only training or integrate with other experiment frameworks, import run_training() and evaluate() from final_project2/train.py.
- If you add heavy outputs (models, figures, logs), add them to .gitignore (e.g., final_project2/data/models/, final_project2/data/plots/).
- Consider adding an INSTALL.md or Dockerfile for fully reproducible environments.

Troubleshooting
- If data_load.py fails to download data, ensure nfl_data_py is installed and your network allows access. Check package docs: https://github.com/ckornacker/nfl_data_py
- If CUDA/PyTorch issues occur, verify your NVIDIA driver and CUDA compatibility with nvidia-smi and the PyTorch install guide.
