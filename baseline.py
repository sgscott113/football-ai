"""
Simple models the Transformer has to beat.

Each entry in BASELINES takes the training rows and returns a function that
predicts points for any rows with the same columns. Run benchmark.py to score them.
"""

import numpy as np
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import feature_columns, target_column

# Oldest to newest
POINTS_COLUMNS = [c for c in feature_columns if c.endswith("_points")]


def train_mean(train_df):
    mean = train_df[target_column].mean()
    return lambda df: np.full(len(df), mean)


def recent_average(games):
    def fit(train_df):
        return lambda df: df[POINTS_COLUMNS[-games:]].mean(axis=1).to_numpy()
    return fit


def fitted(make_estimator):
    def fit(train_df):
        estimator = make_estimator().fit(train_df[feature_columns], train_df[target_column])
        return lambda df: estimator.predict(df[feature_columns])
    return fit


# The score to beat
REFERENCE = "Average of last 8"

BASELINES = {
    "Training mean": train_mean,
    "Last game": recent_average(1),
    "Average of last 3": recent_average(3),
    REFERENCE: recent_average(8),
    "Linear regression": fitted(LinearRegression),
    # Regularisation strength is chosen by cross-validation inside the training rows
    "Ridge regression": fitted(
        lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 17)))
    ),
}
