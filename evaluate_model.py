"""
Fantasy Football RB Points Prediction
This script contains functions to evaluate the RB Transformer model on test data.
"""

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from config import VAL_SEASON
from metrics import regression_metrics


def backtest_player(
    model,
    df,
    player_name,
    feature_columns,
    target_column,
    season=None,
    device="cpu",
    sequence_length=8,
    dataset_cls=None
):
    assert dataset_cls is not None, "You must pass your RBSequenceDataset class as dataset_cls"

    model.eval()
    model.to(device)

    # Filter player rows
    player_df = df[df["player_name"] == player_name].copy()
    if season is not None:
        player_df = player_df[player_df["season"] == season].copy()

    if player_df.empty:
        return pd.DataFrame(columns=[
            "week", "season", "player_name", "actual",
            "predicted_points", "predicted_startable_prob",
            "predicted_startable", "actual_startable"
        ])

    player_df = player_df.sort_values("target_week")

    dataset = dataset_cls(player_df, sequence_length=sequence_length)
    results = []

    for i in range(len(dataset)):
        batch = dataset[i]

        seq_feats = batch["seq_feats"].unsqueeze(0).to(device)
        seq_mask = batch["seq_mask"].unsqueeze(0).to(device)
        context_feats = batch["context_feats"].unsqueeze(0).to(device)

        with torch.no_grad():
            pred_reg, logits_cls = model(seq_feats, seq_mask, context_feats)

        # Convert logits → probabilities
        probs = torch.softmax(logits_cls, dim=-1)
        
        # Define startable = mid + spike
        prob_startable = (probs[0, 1] + probs[0, 2]).item()
        pred_startable = 1 if prob_startable >= 0.5 else 0

        row = player_df.iloc[i]

        results.append({
            "week": int(row["target_week"]),
            "season": int(row["season"]),
            "player_name": player_name,
            "actual": float(row[target_column]),
            "predicted_points": float(pred_reg.item()),
            "predicted_startable_prob": prob_startable,
            "predicted_startable": pred_startable,
            "actual_startable": 1 if row[target_column] >= 10 else 0,
            "opponent": row["opponent"],
            "team": row["team"]
        })

    return pd.DataFrame(results)

def evaluate_model(
    model,
    sequences_df,
    feature_columns,
    target_column,
    dataset_cls,
    test_season=VAL_SEASON,
    device="cpu"
):
    model.eval()
    model.to(device)

    test_df = sequences_df[sequences_df["season"] == test_season].copy()
    rb_names = test_df["player_name"].unique()

    print(f"Evaluating on season {test_season} with {len(rb_names)} players...")

    all_results = []

    for name in rb_names:
        df_player = backtest_player(
            model=model,
            df=test_df,
            player_name=name,
            feature_columns=feature_columns,
            target_column=target_column,
            season=test_season,
            device=device,
            dataset_cls=dataset_cls
        )
        if not df_player.empty:
            all_results.append(df_player)

    if not all_results:
        raise ValueError("No backtest results produced. Check filters and dataset configuration.")

    league_df = pd.concat(all_results, ignore_index=True)

    y_true = league_df["actual"].values
    y_pred = league_df["predicted_points"].values

    regression = regression_metrics(y_true, y_pred)
    mae, rmse, r2 = regression["mae"], regression["rmse"], regression["r2"]

    league_df["abs_error"] = np.abs(league_df["actual"] - league_df["predicted_points"])
    mae_by_season = league_df.groupby("season")["abs_error"].mean()

    print("\n## MAE by Season")
    print(mae_by_season.round(3).to_string())

    league_df["actual_hit"] = league_df["actual_startable"]
    league_df["pred_hit"] = league_df["predicted_startable"]

    acc = accuracy_score(league_df["actual_hit"], league_df["pred_hit"])
    prec = precision_score(league_df["actual_hit"], league_df["pred_hit"], zero_division=0)
    rec = recall_score(league_df["actual_hit"], league_df["pred_hit"], zero_division=0)
    f1 = f1_score(league_df["actual_hit"], league_df["pred_hit"], zero_division=0)

    player_mae = (
        league_df.groupby("player_name")["abs_error"]
        .mean()
        .sort_values()
    )

    week_mae = league_df.groupby("week")["abs_error"].mean()

    print("\n# Model Evaluation Summary")
    print(f"- **Season:** {test_season}")
    print(f"- **Samples:** {len(league_df)}")
    print(f"- **Players:** {len(rb_names)}\n")

    print("## Regression metrics")
    print(f"- **MAE:** {mae:.3f}")
    print(f"- **RMSE:** {rmse:.3f}")
    print(f"- **R²:** {r2:.3f}\n")

    print("## Classification metrics (from BCE head)")
    print(f"- **Accuracy:** {acc:.3f}")
    print(f"- **Precision:** {prec:.3f}")
    print(f"- **Recall:** {rec:.3f}")
    print(f"- **F1 score:** {f1:.3f}\n")

    print("## Best 10 players by MAE (easiest to predict)")
    print(player_mae.head(10).round(3).to_string())
    print("\n## Worst 10 players by MAE (hardest to predict)")
    print(player_mae.tail(10).round(3).to_string())

    metrics = {
        "test_season": test_season,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "player_mae": player_mae,
        "week_mae": week_mae,
    }

    return {
        "metrics": metrics,
        "league_df": league_df,
    }

