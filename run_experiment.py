"""
Train one Transformer, save it, and report on it in detail with plots.

Scores the validation season. Use benchmark.py to compare models.
"""

from config import MODEL_PATH, TRAIN_SEASONS, VAL_SEASON
from benchmark import load_split
from evaluate_model import backtest, print_report
from league_visualization import generate_league_plots
from player_visualization import generate_all_player_plots
from train import predict_points, train_transformer


def main():
    train_df = load_split("RB", "train", TRAIN_SEASONS)
    val_df = load_split("RB", "val", [VAL_SEASON])

    model = train_transformer(train_df, save_path=MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    results = backtest(val_df, predict_points(model, val_df))
    print_report(results)

    # Sample player: the season's top scorer
    top = results.groupby("player_id")["actual"].sum().idxmax()
    player = results[results["player_id"] == top]
    generate_all_player_plots(player, player["player_name"].iloc[0])
    generate_league_plots(results)
    print("\nPlots saved under data/plots/")


if __name__ == "__main__":
    main()
