"""
Fantasy Football RB Points Prediction
This script provides functions to visualize player performance using various plots.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import numpy as np
import os

PLOT_DIR = "final_project2/data/plots/players"

def ensure_dir():
    os.makedirs(PLOT_DIR, exist_ok=True)


# ---------------------------------------------------------
# 1. Actual vs Predicted Line Plot
# ---------------------------------------------------------
def plot_line(df, player_name):
    ensure_dir()
    plt.figure(figsize=(12, 5))
    plt.plot(df["week"], df["actual"], marker="o", label="Actual")
    plt.plot(df["week"], df["predicted_points"], marker="o", label="Predicted")
    plt.title(f"{player_name} – Actual vs Predicted Fantasy Points")
    plt.xlabel("Week")
    plt.ylabel("Fantasy Points")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{player_name}_line.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 2. Scatter: Actual vs Predicted
# ---------------------------------------------------------
def plot_scatter(df, player_name):
    ensure_dir()
    plt.figure(figsize=(6, 6))
    plt.scatter(df["actual"], df["predicted_points"], alpha=0.7)

    min_val = min(df["actual"].min(), df["predicted_points"].min())
    max_val = max(df["actual"].max(), df["predicted_points"].max())
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="red")

    plt.title(f"{player_name} – Actual vs Predicted Scatter")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{player_name}_scatter.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 3. Residual Plot
# ---------------------------------------------------------
def plot_residuals(df, player_name):
    ensure_dir()
    residuals = df["actual"] - df["predicted_points"]

    plt.figure(figsize=(12, 5))
    plt.axhline(0, color="black", linewidth=1)
    plt.plot(df["week"], residuals, marker="o")
    plt.title(f"{player_name} – Residuals (Actual - Predicted)")
    plt.xlabel("Week")
    plt.ylabel("Residual")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{player_name}_residuals.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 4. Season-by-Season Comparison
# ---------------------------------------------------------
def plot_by_season(df, player_name):
    ensure_dir()
    plt.figure(figsize=(12, 5))

    for season, df_season in df.groupby("season"):
        plt.plot(df_season["week"], df_season["actual"], marker="o", label=f"{season} Actual")
        plt.plot(df_season["week"], df_season["predicted_points"], marker="o", linestyle="--", label=f"{season} Predicted")

    plt.title(f"{player_name} – Season-by-Season Comparison")
    plt.xlabel("Week")
    plt.ylabel("Fantasy Points")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{player_name}_season_compare.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 5. Startable Probability Curve
# ---------------------------------------------------------
def plot_startable_prob(df, player_name):
    ensure_dir()
    plt.figure(figsize=(12, 5))

    plt.plot(df["week"], df["predicted_startable_prob"], marker="o", label="Predicted Probability")
    plt.scatter(df["week"], df["actual_startable"], color="green", label="Actual Startable (0/1)")

    plt.axhline(0.5, linestyle="--", color="red", label="Threshold 0.5")

    plt.title(f"{player_name} – Startable Probability Over Time")
    plt.xlabel("Week")
    plt.ylabel("Probability")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{player_name}_startable_prob.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 6. Classification Confusion Timeline
# ---------------------------------------------------------
def plot_confusion_timeline(df, player_name):
    ensure_dir()
    plt.figure(figsize=(12, 4))

    colors = df["actual_startable"] == df["predicted_startable"]
    colors = colors.map({True: "green", False: "red"})

    plt.scatter(df["week"], df["predicted_startable"], c=colors, s=80)

    plt.title(f"{player_name} – Classification Timeline (Green=Correct, Red=Wrong)")
    plt.xlabel("Week")
    plt.ylabel("Predicted Startable (0/1)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{player_name}_confusion_timeline.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 7. Spike Week Detection
# ---------------------------------------------------------
def plot_spike_detection(df, player_name, spike_threshold=20):
    ensure_dir()
    plt.figure(figsize=(12, 5))

    actual_spikes = df["actual"] >= spike_threshold
    predicted_spikes = df["predicted_points"] >= spike_threshold

    plt.scatter(df["week"], df["actual"], c=actual_spikes.map({True: "green", False: "gray"}), label="Actual Spike")
    plt.scatter(df["week"], df["predicted_points"], c=predicted_spikes.map({True: "red", False: "gray"}), marker="x", label="Predicted Spike")

    plt.title(f"{player_name} – Spike Week Detection (≥{spike_threshold} pts)")
    plt.xlabel("Week")
    plt.ylabel("Fantasy Points")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{player_name}_spike_detection.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 8. Error vs Predicted Probability (Calibration Insight)
# ---------------------------------------------------------
def plot_error_vs_prob(df, player_name):
    ensure_dir()
    abs_error = np.abs(df["actual"] - df["predicted_points"])

    plt.figure(figsize=(8, 6))
    sns.regplot(x=df["predicted_startable_prob"], y=abs_error, lowess=True)

    plt.title(f"{player_name} – Error vs Startable Probability")
    plt.xlabel("Predicted Startable Probability")
    plt.ylabel("Absolute Error")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{player_name}_error_vs_prob.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 9. Rolling MAE
# ---------------------------------------------------------
def plot_rolling_mae(df, player_name, window=3):
    ensure_dir()
    rolling_mae = np.abs(df["actual"] - df["predicted_points"]).rolling(window).mean()

    plt.figure(figsize=(12, 5))
    plt.plot(df["week"], rolling_mae, marker="o")
    plt.title(f"{player_name} – Rolling MAE (window={window})")
    plt.xlabel("Week")
    plt.ylabel("Rolling MAE")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{player_name}_rolling_mae.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# 10. Player Dashboard (Multi‑subplot)
# ---------------------------------------------------------
def plot_dashboard(df, player_name):
    ensure_dir()
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))

    # Line plot
    axs[0, 0].plot(df["week"], df["actual"], marker="o", label="Actual")
    axs[0, 0].plot(df["week"], df["predicted_points"], marker="o", label="Predicted")
    axs[0, 0].set_title("Actual vs Predicted")
    axs[0, 0].grid(True)
    axs[0, 0].legend()

    # Residuals
    residuals = df["actual"] - df["predicted_points"]
    axs[0, 1].axhline(0, color="black")
    axs[0, 1].plot(df["week"], residuals, marker="o")
    axs[0, 1].set_title("Residuals")
    axs[0, 1].grid(True)

    # Startable probability
    axs[1, 0].plot(df["week"], df["predicted_startable_prob"], marker="o")
    axs[1, 0].scatter(df["week"], df["actual_startable"], color="green")
    axs[1, 0].axhline(0.5, linestyle="--", color="red")
    axs[1, 0].set_title("Startable Probability")
    axs[1, 0].grid(True)

    # Error vs probability
    abs_error = np.abs(df["actual"] - df["predicted_points"])
    axs[1, 1].scatter(df["predicted_startable_prob"], abs_error)
    axs[1, 1].set_title("Error vs Probability")
    axs[1, 1].grid(True)

    plt.suptitle(f"{player_name} – Player Dashboard", fontsize=16)
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/{player_name}_dashboard.png", dpi=150)
    plt.close()


# ---------------------------------------------------------
# Master function to generate all plots
# ---------------------------------------------------------
def generate_all_player_plots(df, player_name):
    plot_line(df, player_name)
    plot_scatter(df, player_name)
    plot_residuals(df, player_name)
    plot_by_season(df, player_name)
    plot_startable_prob(df, player_name)
    plot_confusion_timeline(df, player_name)
    plot_spike_detection(df, player_name)
    plot_error_vs_prob(df, player_name)
    plot_rolling_mae(df, player_name)
    plot_dashboard(df, player_name)
