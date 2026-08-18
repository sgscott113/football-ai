"""
Fantasy Football RB Points Prediction 
This script prints various league-wide visualizations based on model predictions.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, precision_recall_curve

LEAGUE_PLOT_DIR = "final_project2/data/plots/league"


def ensure_dir():
    os.makedirs(LEAGUE_PLOT_DIR, exist_ok=True)


# ---------------------------------------------------------
# 1. Weekly League-Wide MAE Heatmap
# ---------------------------------------------------------
def plot_weekly_mae_heatmap(df):
    ensure_dir()

    pivot = df.pivot_table(
        index="player_name",
        columns="week",
        values="abs_error",
        aggfunc="mean"
    )

    plt.figure(figsize=(16, 10))
    sns.heatmap(pivot, cmap="coolwarm", center=0, linewidths=0.3)
    plt.title("League-Wide Weekly MAE Heatmap")
    plt.xlabel("Week")
    plt.ylabel("Player")
    plt.tight_layout()
    plt.savefig(f"{LEAGUE_PLOT_DIR}/weekly_mae_heatmap.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 2. Error by Opponent (Defense)
# ---------------------------------------------------------
def plot_error_by_defense(df):
    ensure_dir()

    defense_mae = df.groupby("opponent")["abs_error"].mean().sort_values()

    plt.figure(figsize=(12, 6))
    defense_mae.plot(kind="bar")
    plt.title("Average MAE by Opponent Defense")
    plt.xlabel("Defense")
    plt.ylabel("MAE")
    plt.tight_layout()
    plt.savefig(f"{LEAGUE_PLOT_DIR}/error_by_defense.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 3. Error by Team (Offense)
# ---------------------------------------------------------
def plot_error_by_team(df):
    ensure_dir()

    team_mae = df.groupby("team")["abs_error"].mean().sort_values()

    plt.figure(figsize=(12, 6))
    team_mae.plot(kind="bar")
    plt.title("Average MAE by Offensive Team")
    plt.xlabel("Team")
    plt.ylabel("MAE")
    plt.tight_layout()
    plt.savefig(f"{LEAGUE_PLOT_DIR}/error_by_team.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 4. Error Distribution (Histogram + KDE)
# ---------------------------------------------------------
def plot_error_distribution(df):
    ensure_dir()

    plt.figure(figsize=(10, 6))
    sns.histplot(df["abs_error"], kde=True, bins=30)
    plt.title("League-Wide Absolute Error Distribution")
    plt.xlabel("Absolute Error")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"{LEAGUE_PLOT_DIR}/error_distribution.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 5. Spike Week Detection Summary
# ---------------------------------------------------------
def plot_spike_summary(df, spike_threshold=20):
    ensure_dir()

    df["actual_spike"] = df["actual"] >= spike_threshold
    df["pred_spike"] = df["predicted_points"] >= spike_threshold

    summary = pd.crosstab(df["actual_spike"], df["pred_spike"])

    plt.figure(figsize=(6, 5))
    sns.heatmap(summary, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Spike Week Detection (≥{spike_threshold} pts)")
    plt.xlabel("Predicted Spike")
    plt.ylabel("Actual Spike")
    plt.tight_layout()
    plt.savefig(f"{LEAGUE_PLOT_DIR}/spike_summary.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 6. Calibration Curve (Startable Probability)
# ---------------------------------------------------------
def plot_calibration_curve(df, bins=10):
    ensure_dir()

    df["bin"] = pd.qcut(df["predicted_startable_prob"], q=bins, duplicates="drop")
    grouped = df.groupby("bin", observed=True).agg(
        mean_pred=("predicted_startable_prob", "mean"),
        actual_rate=("actual_startable", "mean")
    )

    plt.figure(figsize=(8, 6))
    plt.plot(grouped["mean_pred"], grouped["actual_rate"], marker="o")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title("Calibration Curve (Startable Probability)")
    plt.xlabel("Predicted Probability")
    plt.ylabel("Actual Startable Rate")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{LEAGUE_PLOT_DIR}/calibration_curve.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 7. ROC Curve
# ---------------------------------------------------------
def plot_roc_curve(df):
    ensure_dir()

    fpr, tpr, _ = roc_curve(df["actual_startable"], df["predicted_startable_prob"])
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{LEAGUE_PLOT_DIR}/roc_curve.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 8. Precision-Recall Curve
# ---------------------------------------------------------
def plot_precision_recall_curve(df):
    ensure_dir()

    precision, recall, _ = precision_recall_curve(
        df["actual_startable"], df["predicted_startable_prob"]
    )

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision)
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{LEAGUE_PLOT_DIR}/precision_recall_curve.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 9. Rolling League MAE
# ---------------------------------------------------------
def plot_rolling_league_mae(df, window=3):
    ensure_dir()

    weekly_mae = df.groupby("week")["abs_error"].mean()
    rolling = weekly_mae.rolling(window).mean()

    plt.figure(figsize=(12, 5))
    plt.plot(weekly_mae.index, weekly_mae.values, marker="o", label="Weekly MAE")
    plt.plot(rolling.index, rolling.values, marker="o", label=f"Rolling MAE (window={window})")
    plt.title("League-Wide Rolling MAE")
    plt.xlabel("Week")
    plt.ylabel("MAE")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{LEAGUE_PLOT_DIR}/rolling_mae.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# Master Function: Generate All League Plots
# ---------------------------------------------------------
def generate_league_plots(df):
    df = df.copy()
    df["abs_error"] = np.abs(df["actual"] - df["predicted_points"])

    plot_weekly_mae_heatmap(df)
    plot_error_by_defense(df)
    plot_error_by_team(df)
    plot_error_distribution(df)
    plot_spike_summary(df)
    plot_calibration_curve(df)
    plot_roc_curve(df)
    plot_precision_recall_curve(df)
    plot_rolling_league_mae(df)
