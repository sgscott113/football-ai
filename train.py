"""
Fantasy Football RB Points Prediction
This script contains functions to train and evaluate the RB Transformer model.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from config import MODEL_PATH
from metrics import regression_metrics
from dataset import RBSequenceDataset
from model import RBTransformerModel


# ---------------------------------------------------------
# 1. Train One Epoch (Regression + BCE Classification)
# ---------------------------------------------------------
def train_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    lambda_reg=1.0,
    lambda_cls=1.0,
):
    model.train()
    total_loss = 0.0
    total_samples = 0

    criterion_reg = nn.MSELoss()
    criterion_cls = nn.CrossEntropyLoss()

    for batch in tqdm(dataloader, desc="Training", leave=False):
        seq_feats = batch["seq_feats"].to(device)
        seq_mask = batch["seq_mask"].to(device)
        context_feats = batch["context_feats"].to(device)

        y_reg = batch["y_reg"].to(device).float()
        y_cls = batch["y_cls"].to(device).long()

        optimizer.zero_grad()

        # Forward pass
        pred_reg, logits_cls = model(seq_feats, seq_mask, context_feats)

        # Losses
        loss_reg = criterion_reg(pred_reg, y_reg)
        loss_cls = criterion_cls(logits_cls, y_cls)

        loss = lambda_reg * loss_reg + lambda_cls * loss_cls

        # Backprop
        loss.backward()
        optimizer.step()

        # Logging
        batch_size = seq_feats.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


# ---------------------------------------------------------
# 2. Evaluate on Validation Loader
# ---------------------------------------------------------
def evaluate(model, dataloader, device):
    model.eval()

    total_reg_loss = 0.0
    total_cls_loss = 0.0
    total_samples = 0

    criterion_reg = nn.MSELoss()
    criterion_cls = nn.CrossEntropyLoss()

    all_y_reg = []
    all_pred_reg = []

    all_y_cls = []
    all_pred_cls = []

    with torch.no_grad():
        for batch in dataloader:
            seq_feats = batch["seq_feats"].to(device)
            seq_mask = batch["seq_mask"].to(device)
            context_feats = batch["context_feats"].to(device)

            y_reg = batch["y_reg"].to(device).float()
            y_cls = batch["y_cls"].to(device).long()

            pred_reg, logits_cls = model(seq_feats, seq_mask, context_feats)

            # Losses
            loss_reg = criterion_reg(pred_reg, y_reg)
            loss_cls = criterion_cls(logits_cls, y_cls)

            batch_size = seq_feats.size(0)
            total_reg_loss += loss_reg.item() * batch_size
            total_cls_loss += loss_cls.item() * batch_size
            total_samples += batch_size

            pred_cls = torch.argmax(logits_cls, dim=1)

            # Collect predictions
            all_y_reg.append(y_reg.cpu())
            all_pred_reg.append(pred_reg.cpu())

            all_y_cls.append(y_cls.cpu())
            all_pred_cls.append(pred_cls.cpu())

    # Concatenate
    all_y_reg = torch.cat(all_y_reg).numpy()
    all_pred_reg = torch.cat(all_pred_reg).numpy()

    all_y_cls = torch.cat(all_y_cls).numpy()
    all_pred_cls = torch.cat(all_pred_cls).numpy()

    # Regression metrics
    regression = regression_metrics(all_y_reg, all_pred_reg)

    # Classification metrics
    accuracy = accuracy_score(all_y_cls, all_pred_cls)
    precision = precision_score(all_y_cls, all_pred_cls, zero_division=0)
    recall = recall_score(all_y_cls, all_pred_cls, zero_division=0)
    f1 = f1_score(all_y_cls, all_pred_cls, zero_division=0)

    return {
        "regression": regression,
        "classification": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "losses": {
            "reg_loss": total_reg_loss / total_samples,
            "cls_loss": total_cls_loss / total_samples,
        }
    }


def predict_points(model, df, batch_size=256):
    """Predicted points for each row of df, in order"""
    device = next(model.parameters()).device
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in DataLoader(RBSequenceDataset(df), batch_size=batch_size):
            pred_reg, _ = model(
                batch["seq_feats"].to(device),
                batch["seq_mask"].to(device),
                batch["context_feats"].to(device),
            )
            preds.append(pred_reg.cpu())
    return torch.cat(preds).numpy()


# ---------------------------------------------------------
# 3. Full Training Loop
# ---------------------------------------------------------
def run_training(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs=20,
    lambda_reg=1.0,
    lambda_cls=1.0,
    patience=5,
    save_path=MODEL_PATH,
):

    best_val_loss = float("inf")
    best_state = None

    print("Starting training...")
    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            lambda_reg=lambda_reg,
            lambda_cls=lambda_cls,
        )

        val_metrics = evaluate(model, val_loader, device)

        # Compute total validation loss
        val_total_loss = (
            val_metrics["losses"]["reg_loss"] +
            val_metrics["losses"]["cls_loss"]
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Total Loss: {val_total_loss:.4f} | "
            f"Val MAE: {val_metrics['regression']['mae']:.3f} | "
            f"Val RMSE: {val_metrics['regression']['rmse']:.3f} | "
            f"Val F1: {val_metrics['classification']['f1']:.3f}"
        )

        # Early stopping on total loss
        if val_total_loss < best_val_loss:
            best_val_loss = val_total_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            print(f"New best model at epoch {epoch} (loss={val_total_loss:.4f})")
        else:
            patience_counter += 1
            print(f"No improvement ({patience_counter}/{patience})")

            if patience_counter >= patience:
                print("Early stopping triggered")
                break

    # ---- Save Best Model ----
    if best_state is not None:
        torch.save(best_state, save_path)
        print(f"Best model saved to {save_path}")
    else:
        print("Warning: No best model was captured.")

    return model
