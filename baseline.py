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


def with_gaps_filled(df):
    """Features with games a player doesn't have yet set to their average so far"""
    features = df[feature_columns].copy()
    for stat in {c.split("_", 3)[3] for c in feature_columns}:
        cols = [c for c in feature_columns if c.split("_", 3)[3] == stat]
        average = features[cols].mean(axis=1)
        features[cols] = features[cols].apply(lambda col: col.fillna(average))
    return features


def fitted(make_estimator):
    def fit(train_df):
        estimator = make_estimator().fit(with_gaps_filled(train_df), train_df[target_column])
        return lambda df: estimator.predict(with_gaps_filled(df))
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

# Used by predict.py. Change it only when another model wins in benchmark.py.
PRODUCTION_MODEL = "Ridge regression"
