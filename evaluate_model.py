"""Detailed report on one model's predictions."""

import numpy as np
import pandas as pd

from config import target_column
from metrics import regression_metrics


def backtest(df, predicted):
    """One row per game with the actual and predicted points, as the plots expect"""
    results = df[["player_id", "player_name", "season", "team", "opponent"]].copy()
    results["week"] = df["target_week"]
    results["actual"] = df[target_column]
    results["predicted_points"] = predicted
    results["abs_error"] = np.abs(results["actual"] - results["predicted_points"])
    # "Startable" means 10+ PPR points
    results["actual_startable"] = (results["actual"] >= 10).astype(int)
    results["predicted_startable"] = (results["predicted_points"] >= 10).astype(int)
    return results.sort_values(["season", "week"]).reset_index(drop=True)


def print_report(results, min_games=8):
    scores = regression_metrics(results["actual"], results["predicted_points"])
    print(f"\nSeasons {sorted(results['season'].unique().tolist())}, {len(results)} games, "
          f"{results['player_id'].nunique()} players")
    for name, value in scores.items():
        print(f"  {name}: {value:.3f}")
    hits = results["actual_startable"] == results["predicted_startable"]
    print(f"  right side of 10 points: {hits.mean():.1%}")

    # Grouped by id, because some players share a short name
    players = results.groupby("player_id").agg(
        player=("player_name", "last"), games=("week", "size"), mae=("abs_error", "mean"),
        avg_points=("actual", "mean"),
    )
    players = players[players["games"] >= min_games].sort_values("mae").round(2)
    print(f"\nEasiest to predict ({min_games}+ games)")
    print(players.head(10).to_string(index=False))
    print(f"\nHardest to predict ({min_games}+ games)")
    print(players.tail(10).to_string(index=False))
