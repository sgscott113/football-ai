"""Training and prediction for the RB Transformer model."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import CONTEXT_FEATURES, MODEL_PATH, sequence_features_in, target_column
from dataset import RBSequenceDataset
from metrics import regression_metrics
from model import RBTransformerModel


def predict_points(model, df, batch_size=1024):
    """Predicted points for each row of df, in order"""
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        preds = [
            model(*(batch[k].to(device) for k in ("seq_feats", "seq_mask", "context_feats"))).cpu()
            for batch in DataLoader(RBSequenceDataset(df), batch_size=batch_size)
        ]
    return torch.cat(preds).numpy()


def split_recent(df, rows=1500):
    """Split off the most recent weeks, about one season's worth of games"""
    when = df["season"] * 100 + df["target_week"]
    newest_first = when.value_counts().sort_index(ascending=False)
    cutoff = newest_first.index[newest_first.cumsum().searchsorted(rows)]
    return df[when < cutoff], df[when >= cutoff]


def train_transformer(
    train_df,
    seed=0,
    batch_size=64,
    num_epochs=40,
    lr=5e-4,
    weight_decay=0.01,
    patience=5,
    device=None,
    save_path=MODEL_PATH,
    verbose=True,
    **model_options,
):
    """
    Train on all but the most recent weeks in train_df, which decide when to stop.

    Stopping on training rows keeps the validation season out of training, so
    the Transformer is compared with the simple models on equal terms.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    fit_df, stop_df = split_recent(train_df)
    fit_data = RBSequenceDataset(fit_df)

    # Fix weight initialisation, batch order and dropout
    torch.manual_seed(seed)
    model = RBTransformerModel(len(sequence_features_in(fit_df)), len(CONTEXT_FEATURES), **model_options)
    model.fit_scaling(fit_data)
    model.to(device)

    loader = DataLoader(fit_data, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    best_rmse, best_state, epochs_since_best = float("inf"), None, 0
    for epoch in range(1, num_epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            batch = {name: values.to(device) for name, values in batch.items()}
            optimizer.zero_grad()
            predicted = model(batch["seq_feats"], batch["seq_mask"], batch["context_feats"])
            loss = loss_fn(predicted / model.target_std, batch["y_reg"] / model.target_std)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        scores = regression_metrics(stop_df[target_column], predict_points(model, stop_df))
        if verbose:
            print(f"Epoch {epoch:02d} | Train loss {np.mean(losses):.4f} | "
                  f"held-back MAE {scores['mae']:.3f} | RMSE {scores['rmse']:.3f}")

        if scores["rmse"] < best_rmse:
            best_rmse, epochs_since_best = scores["rmse"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            epochs_since_best += 1
            if epochs_since_best >= patience:
                break

    model.load_state_dict(best_state)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_path)
    return model


def fit_transformer(train_df, seeds=5):
    """Average of several training runs, with the same interface as baseline.BASELINES"""
    models = [train_transformer(train_df, seed=s, save_path=None, verbose=False) for s in range(seeds)]
    return lambda df: np.mean([predict_points(m, df) for m in models], axis=0, dtype=np.float64)
