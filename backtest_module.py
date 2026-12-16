import torch
import pandas as pd
from config import VAL_SEASON
from dataset import RBSequenceDataset

def backtest_player(
    model, df, player_name, feature_columns, target_column,
    season=VAL_SEASON, device="cpu"
):
    model.eval()
    model.to(device)

    player_df = df[(df["player_name"] == player_name) & (df["season"] == season)].copy()
    player_df = player_df.sort_values("target_week").reset_index(drop=True)

    temp_dataset = RBSequenceDataset(player_df, sequence_length=8)

    results = []

    for i in range(len(temp_dataset)):
        batch = temp_dataset[i]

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
            "actual": float(row[target_column]),
            "predicted_points": float(pred_reg.item()),
            "predicted_startable_prob": prob_startable,
            "predicted_startable": pred_startable,
            "actual_startable": 1 if row[target_column] >= 10 else 0,
        })

    return pd.DataFrame(results)


def backtest_league(model, df, sequence_length=8, target_column="target_points", device="cpu"):
    model.eval()
    model.to(device)

    df = df.reset_index(drop=True)
    temp_dataset = RBSequenceDataset(df, sequence_length=sequence_length)

    results = []

    with torch.no_grad():
        for i in range(len(temp_dataset)):
            batch = temp_dataset[i]

            seq_feats = batch["seq_feats"].unsqueeze(0).to(device)
            seq_mask = batch["seq_mask"].unsqueeze(0).to(device)
            context_feats = batch["context_feats"].unsqueeze(0).to(device)

            pred_reg, logits_cls = model(seq_feats, seq_mask, context_feats)

            # Convert logits → probabilities
            probs = torch.softmax(logits_cls, dim=-1)

            # Define startable = mid + spike
            prob_startable = (probs[0, 1] + probs[0, 2]).item()
            pred_startable = 1 if prob_startable >= 0.5 else 0

            row = df.iloc[i]

            results.append({
                "player_name": row["player_name"],
                "season": int(row["season"]),
                "week": int(row["target_week"]),
                "actual": float(row[target_column]),
                "predicted_points": float(pred_reg.item()),
                "predicted_startable_prob": prob_startable,
                "predicted_startable": pred_startable,
                "actual_startable": 1 if row[target_column] >= 10 else 0,
            })

    return pd.DataFrame(results)
