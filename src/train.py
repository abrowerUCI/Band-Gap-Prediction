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
          epochs=200, batch_size=64, lr=1e-3, weight_decay=1e-2,
          patience=30, seed=0, verbose=True, lr_scheduler=False):
    """Train a regression model with Adam + MSE loss.

    X/y can be numpy arrays, pandas objects, or tensors. Features should already be
    scaled (e.g. StandardScaler fit on the training set only).
    If validation data is given, the weights with the lowest validation loss are
    restored at the end, and training stops after `patience` epochs without improvement.
    With `lr_scheduler=True` (requires validation data), the learning rate is halved
    whenever validation loss hasn't improved for 10 epochs.

    Returns (model, history, best_epoch), where best_epoch is the 1-indexed epoch whose
    weights are returned.
    """
    torch.manual_seed(seed)

    train_loader = DataLoader(TensorDataset(_to_tensor(X_train), _to_tensor(y_train)),
                              batch_size=batch_size, shuffle=True)
    has_val = X_val is not None and y_val is not None
    if has_val:
        X_val_t, y_val_t = _to_tensor(X_val), _to_tensor(y_val)

    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = None
    if lr_scheduler and has_val:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)

    history = {"train_loss": [], "val_loss": [], "lr": []}
    best_val, best_state, best_epoch, epochs_no_improve = float("inf"), None, 0, 0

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
        history["lr"].append(optimizer.param_groups[0]["lr"])

        if has_val:
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(X_val_t), y_val_t).item()
            history["val_loss"].append(val_loss)
            if scheduler is not None:
                scheduler.step(val_loss)

            if val_loss < best_val:
                best_val, best_state, best_epoch, epochs_no_improve = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
            else:
                epochs_no_improve += 1

        if has_val and epochs_no_improve >= patience:
            break
        
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epoch  # no validation data: the returned model is from the last epoch
    return model, history, best_epoch

def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(_to_tensor(X)).numpy().ravel()
