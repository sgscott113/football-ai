"""
Fantasy Football RB Points Prediction
This script runs a full training + evaluation experiment for the RB Transformer model.
"""

from config import MODEL_PATH, feature_columns, target_column
import os
import torch
import pandas as pd
from torch.utils.data import DataLoader

from data_load import main as load_rb_data
from dataset import RBSequenceDataset
from model import RBTransformerModel
from train import run_training, evaluate
from evaluate_model import evaluate_model
from backtest_module import backtest_player, backtest_league
from player_visualization import generate_all_player_plots
from league_visualization import generate_league_plots


def run_experiment(
    train_df,
    val_df,
    test_df,
    sequence_length=8,
    batch_size=64,
    num_epochs=20,
    lr=1e-3,
    lambda_reg=1.0,
    lambda_cls=1.0,
    d_model=128,
    patience=5,
    save_path=MODEL_PATH,
    device=None,
):
    # Device selection
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    train_dataset = RBSequenceDataset(train_df, sequence_length)
    val_dataset = RBSequenceDataset(val_df, sequence_length)
    test_dataset = RBSequenceDataset(test_df, sequence_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    seq_feature_dim = len(train_dataset.feature_names)
    context_dim = len(train_dataset.context_cols)

    # Initialize model
    print("Initializing model...")
    model = RBTransformerModel(
        seq_feature_dim=seq_feature_dim,
        context_dim=context_dim,
        d_model=d_model,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    run_training(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs=num_epochs,
        lambda_reg=lambda_reg,
        lambda_cls=lambda_cls,
        patience=patience,
        save_path=save_path,
    )

    # Load best model
    print("Loading best model...")
    model.load_state_dict(torch.load(save_path, map_location=device))

    # Final evaluation on test set
    print("\nEvaluating on test set...")
    test_metrics = evaluate(model, test_loader, device)

    return model, test_metrics


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading datasets...")
    sequences_df, train_df, val_df, test_df = load_rb_data()
    model, test_metrics = run_experiment(train_df, val_df, test_df, device=device)

    print("===== FINAL TEST METRICS =====")
    for section, values in test_metrics.items():
        print(f"\n[{section.upper()}]")

        if isinstance(values, dict):
            for metric, val in values.items():
                if isinstance(val, (int, float)):
                    print(f"  {metric}: {val:.4f}")
                else:
                    print(f"  {metric}: {val}")
        else:
            print(f"  {values:.4f}")

    # Backtest - sample a player who appears in the test season
    available_players = test_df['player_name'].unique()
    player_name = available_players[0] if len(available_players) > 0 else None
    
    if player_name:
        print(f"\nRunning backtest for {player_name}...")

        df_player = backtest_player(
            model=model,
            df=sequences_df,
            player_name=player_name,
            feature_columns=feature_columns,
            target_column=target_column,
            device=device
        )

        # Only visualize if we have results
        if len(df_player) > 0:
            print(f"Generated backtest results with {len(df_player)} predictions")
            generate_all_player_plots(df_player, player_name)
        else:
            print(f"No backtest results for {player_name}")
    else:
        print("No players found in dataset for backtesting")

    print("\nGenerating league-wide analysis...")
    league_results = evaluate_model(
        model=model,
        sequences_df=sequences_df,
        feature_columns=feature_columns,
        target_column="target_points",
        dataset_cls=RBSequenceDataset,
        test_season=2024,
        device=device
    )

    metrics = league_results["metrics"]
    league_df = league_results["league_df"]

    # Generate league plots
    if len(league_df) > 0:
        generate_league_plots(league_df)
        print("✓ League plots generated")
    else:
        print("No league data for visualization")
