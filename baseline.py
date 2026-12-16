"""
Fantasy Football RB Points Prediction
This script implements a baseline linear regression model for predicting fantasy football running back points.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import math

from config import DATA_DIR

def load_data():
    train_df = pd.read_csv(DATA_DIR / "rb_train.csv")
    val_df   = pd.read_csv(DATA_DIR / "rb_val.csv")
    test_df  = pd.read_csv(DATA_DIR / "rb_test.csv")

    return train_df, val_df, test_df

def extract_features(df):
    ''' Extract features, flatten the 8-week sequence + include context features. '''

    # All columns that start with week_minus_
    seq_cols = [c for c in df.columns if c.startswith("week_minus_")]

    # Context columns
    context_cols = [
        "opponent",
        "team"
    ]

    # Convert categorical columns to numeric codes
    for col in ["opponent", "team"]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("category").cat.codes

    X = df[seq_cols + context_cols].values.astype(np.float32)
    y = df["target_points"].values.astype(np.float32)
    return X, y

def evaluate_split(name, X, y):
    preds = baseline.predict(X)

    mae  = mean_absolute_error(y, preds)
    rmse = math.sqrt(mean_squared_error(y, preds))
    r2   = r2_score(y, preds)

    print(f"\n===== {name} METRICS =====")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²:   {r2:.4f}")

    return mae, rmse, r2

if __name__ == "__main__":
    print("Run baseline test...")

    train_df, val_df, test_df = load_data()

    X_train, y_train = extract_features(train_df)
    
    baseline = LinearRegression()
    baseline.fit(X_train, y_train)

    X_val,   y_val   = extract_features(val_df)
    X_test,  y_test  = extract_features(test_df)

    evaluate_split("TRAIN", X_train, y_train)
    evaluate_split("VAL",   X_val,   y_val)
    evaluate_split("TEST",  X_test,  y_test)
