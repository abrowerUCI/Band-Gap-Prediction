import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def _to_tensor(a):
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(-1, 1)  # targets must match the model's (batch, 1) output
    return torch.from_numpy(a)


def train_model(model, X_train, y_train, X_val=None, y_val=None,
          epochs=200, batch_size=64, lr=1e-3, weight_decay=0.0,
          patience=30, seed=0, verbose=True):
    """Train a regression model with Adam + MSE loss.

    X/y can be numpy arrays, pandas objects, or tensors. Features should already be
    scaled (e.g. StandardScaler fit on the training set only).
    If validation data is given, the weights with the lowest validation loss are
    restored at the end, and training stops after `patience` epochs without improvement.
    """
    torch.manual_seed(seed)

    train_loader = DataLoader(TensorDataset(_to_tensor(X_train), _to_tensor(y_train)),
                              batch_size=batch_size, shuffle=True)
    has_val = X_val is not None and y_val is not None
    if has_val:
        X_val_t, y_val_t = _to_tensor(X_val), _to_tensor(y_val)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {"train_loss": [], "val_loss": []}
    best_val, best_state, epochs_no_improve = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(xb)
        train_loss = running_loss / len(train_loader.dataset)
        history["train_loss"].append(train_loss)

        if has_val:
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(X_val_t), y_val_t).item()
            history["val_loss"].append(val_loss)

            if val_loss < best_val:
                best_val, best_state, epochs_no_improve = val_loss, copy.deepcopy(model.state_dict()), 0
            else:
                epochs_no_improve += 1
    '''
        if verbose and (epoch == 1 or epoch % 10 == 0):
            msg = f"Epoch {epoch:4d} | train MSE {train_loss:.4f}"
            if has_val:
                msg += f" | val MSE {val_loss:.4f}"
            print(msg)

        if has_val and epochs_no_improve >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} (best val MSE {best_val:.4f})")
            break
    '''
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(_to_tensor(X)).numpy().ravel()
