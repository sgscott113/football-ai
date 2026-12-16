"""
Score every model on the same rows with the same metrics.

    python benchmark.py                  # validation season, use this for all decisions
    python benchmark.py --by-week        # also break MAE down by week
    python benchmark.py --final-test     # held-out season, only for the finished v1
"""

import argparse
import contextlib
import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from baseline import BASELINES, REFERENCE
from config import DATA_DIR, TEST_SEASON, TRAIN_SEASONS, VAL_SEASON, feature_columns, target_column
from metrics import regression_metrics


def load_split(name, seasons):
    path = DATA_DIR / f"rb_{name}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python data_load.py")
    df = pd.read_csv(path)
    if set(df["season"]) != set(seasons):
        raise SystemExit(f"{path} doesn't match the seasons in config.py. Run: python data_load.py")
    return df


def is_regular(df, min_touches=8):
    """Players averaging 8+ carries and targets in recent games, i.e. real lineup options"""
    cols = [c for c in feature_columns if c.endswith(("_carries", "_targets"))]
    return (df[cols].sum(axis=1) / df["games_available"] >= min_touches).to_numpy()


def transformer_predictions(train_df, val_df, eval_df, seed):
    from run_experiment import run_experiment
    from train import predict_points

    # A temporary checkpoint, so benchmarking never replaces data/best_model.pth
    with tempfile.TemporaryDirectory() as tmp, \
            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        model, _ = run_experiment(
            train_df, val_df, eval_df, seed=seed, save_path=Path(tmp) / "model.pth"
        )
        return predict_points(model, eval_df)


def main():
    parser = argparse.ArgumentParser(description="Score every model on the same rows")
    parser.add_argument("--seeds", type=int, default=5, help="Transformer training runs (0 to skip)")
    parser.add_argument("--by-week", action="store_true", help="also show MAE by week")
    parser.add_argument("--final-test", action="store_true", help="score the held-out test season")
    args = parser.parse_args()

    train_df = load_split("train", TRAIN_SEASONS)
    val_df = load_split("val", [VAL_SEASON])
    eval_df = load_split("test", [TEST_SEASON]) if args.final_test else val_df
    season = TEST_SEASON if args.final_test else VAL_SEASON

    predictions = {name: fit(train_df)(eval_df) for name, fit in BASELINES.items()}
    for seed in range(args.seeds):
        print(f"Training Transformer (seed {seed})...")
        predictions[f"Transformer (seed {seed})"] = transformer_predictions(
            train_df, val_df, eval_df, seed
        )

    actual = eval_df[target_column]
    regular = is_regular(eval_df)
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
    if args.seeds:
        seeds = table[table.index.str.startswith("Transformer")]
        table = table.drop(seeds.index)
        table.loc[f"Transformer (mean of {args.seeds})"] = seeds.mean()
    table["mae_vs_ref"] = table["mae"] - table.loc[REFERENCE, "mae"]

    kind = "FINAL TEST" if args.final_test else "validation"
    print(f"\nTrained on {min(TRAIN_SEASONS)}-{max(TRAIN_SEASONS)} ({len(train_df)} rows), scored on {season} ({kind}), {len(eval_df)} rows: "
          f"{regular.sum()} regulars, {(~full_history).sum()} with under 8 past games")
    print(f"Reference: {REFERENCE}. Negative mae_vs_ref beats it.\n")
    print(table.sort_values("mae").round(3).to_string())
    if args.seeds:
        print(f"\nTransformer MAE by seed: {', '.join(f'{m:.3f}' for m in seeds['mae'])}")

    if args.by_week:
        errors = pd.DataFrame({n: abs(p - actual) for n, p in predictions.items()})
        if args.seeds:
            cols = list(seeds.index)
            errors["Transformer"] = errors[cols].mean(axis=1)
            errors = errors.drop(columns=cols)
        by_week = errors.groupby(eval_df["target_week"]).mean()
        by_week.insert(0, "rows", eval_df.groupby("target_week").size())
        print("\nMAE by week\n")
        print(by_week.round(2).to_string())


if __name__ == "__main__":
    main()
