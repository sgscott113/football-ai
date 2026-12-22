"""
Score every model on the same rows with the same metrics.

    python benchmark.py                  # validation season, use this for all decisions
    python benchmark.py --position WR    # RB, WR or TE
    python benchmark.py --by-week        # also break MAE down by week
    python benchmark.py --final-test     # held-out season, only for the finished v1
"""

import argparse

import numpy as np
import pandas as pd

from baseline import BASELINES, REFERENCE
from config import DATA_DIR, POSITIONS, TEST_SEASON, TRAIN_SEASONS, VAL_SEASON, TOUCH_COLUMN_ENDINGS, target_column, feature_columns_in
from metrics import regression_metrics
from train import predict_points, train_transformer


def load_split(position, name, seasons):
    path = DATA_DIR / f"{position.lower()}_{name}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python data_load.py")
    df = pd.read_csv(path)
    if set(df["season"]) != set(seasons):
        raise SystemExit(f"{path} doesn't match the seasons in config.py. Run: python data_load.py")
    return df


def is_regular(df, position):
    """Players with enough recent touches to be real lineup options"""
    cols = [c for c in feature_columns_in(df) if c.endswith(TOUCH_COLUMN_ENDINGS)]
    return (df[cols].sum(axis=1) / df["games_available"] >= POSITIONS[position]["regular_touches"]).to_numpy()


def main():
    parser = argparse.ArgumentParser(description="Score every model on the same rows")
    parser.add_argument("--position", choices=POSITIONS, default="RB")
    parser.add_argument("--seeds", type=int, default=5, help="Transformer training runs (0 to skip)")
    parser.add_argument("--by-week", action="store_true", help="also show MAE by week")
    parser.add_argument("--final-test", action="store_true", help="score the held-out test season")
    args = parser.parse_args()

    train_df = load_split(args.position, "train", TRAIN_SEASONS)
    val_df = load_split(args.position, "val", [VAL_SEASON])
    eval_df = load_split(args.position, "test", [TEST_SEASON]) if args.final_test else val_df
    season = TEST_SEASON if args.final_test else VAL_SEASON

    predictions = {name: fit(train_df)(eval_df) for name, fit in BASELINES.items()}
    runs = []
    for seed in range(args.seeds):
        print(f"Training Transformer (seed {seed})...")
        model = train_transformer(train_df, seed=seed, save_path=None, verbose=False)
        runs.append(predict_points(model, eval_df))
    if runs:
        predictions[f"Transformer (average of {args.seeds})"] = np.mean(runs, axis=0)

    actual = eval_df[target_column]
    regular = is_regular(eval_df, args.position)
    full_history = (eval_df["games_available"] == 8).to_numpy()
    rows = {}
    for name, predicted in predictions.items():
        error = np.abs(predicted - actual.to_numpy())
        rows[name] = {
            **regression_metrics(actual, predicted),
            "mae_regulars": error[regular].mean(),
            "mae_under_8_games": error[~full_history].mean(),
        }
    table = pd.DataFrame(rows).T
    table["mae_vs_ref"] = table["mae"] - table.loc[REFERENCE, "mae"]

    kind = "FINAL TEST" if args.final_test else "validation"
    print(f"\n{args.position}: trained on {min(TRAIN_SEASONS)}-{max(TRAIN_SEASONS)} ({len(train_df)} rows), scored on {season} ({kind}), {len(eval_df)} rows: "
          f"{regular.sum()} regulars, {(~full_history).sum()} with under 8 past games")
    print(f"Reference: {REFERENCE}. Negative mae_vs_ref beats it.\n")
    print(table.sort_values("mae").round(3).to_string())
    if runs:
        singles = [regression_metrics(actual, run)["mae"] for run in runs]
        print(f"\nSingle Transformer runs, MAE: {', '.join(f'{m:.3f}' for m in singles)}")

    if args.by_week:
        errors = pd.DataFrame({n: abs(p - actual) for n, p in predictions.items()})
        by_week = errors.groupby(eval_df["target_week"]).mean()
        by_week.insert(0, "rows", eval_df.groupby("target_week").size())
        print("\nMAE by week\n")
        print(by_week.round(2).to_string())


if __name__ == "__main__":
    main()
