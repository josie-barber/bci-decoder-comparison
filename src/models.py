"""The two decoders: a Wiener filter and an LSTM."""

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from src import config as cfg


def flatten(X):
    """(samples, lags, neurons) -> (samples, lags * neurons) for the linear model."""
    return X.reshape(len(X), -1)


def train_wiener(data):
    """Wiener filter = ridge regression on lagged spike counts.
    The ridge strength is picked on the validation set."""
    best_alpha, best_r2 = None, -np.inf
    for alpha in cfg.RIDGE_ALPHAS:
        model = Ridge(alpha=alpha).fit(flatten(data.X_train), data.Y_train)
        r2 = r2_score(data.Y_val, model.predict(flatten(data.X_val)))
        print(f"  alpha={alpha:<7} val R² = {r2:.3f}")
        if r2 > best_r2:
            best_alpha, best_r2 = alpha, r2
    print("  Chosen alpha:", best_alpha)
    return Ridge(alpha=best_alpha).fit(flatten(data.X_train), data.Y_train)


class LSTMDecoder(nn.Module):
    """One LSTM layer reads the 10 bins in order; a linear layer outputs x/y velocity."""

    def __init__(self, n_neurons, hidden=cfg.HIDDEN_SIZE):
        super().__init__()
        self.lstm = nn.LSTM(n_neurons, hidden, num_layers=1, batch_first=True)
        self.out = nn.Linear(hidden, 2)

    def forward(self, x):            # x: (batch, lags, neurons)
        h, _ = self.lstm(x)
        return self.out(h[:, -1])    # last time step


def train_lstm(data, device):
    """Train with Adam + early stopping on validation loss. Returns the model and loss history."""
    model = LSTMDecoder(data.X_train.shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
    loss_fn = nn.MSELoss()

    Xtr, Ytr = torch.tensor(data.X_train).to(device), torch.tensor(data.Y_train).to(device)
    Xva, Yva = torch.tensor(data.X_val).to(device), torch.tensor(data.Y_val).to(device)

    best_val, best_state, wait = np.inf, None, 0
    history = {"train": [], "val": []}
    for epoch in range(cfg.MAX_EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(Xtr), cfg.BATCH_SIZE):
            b = perm[i:i + cfg.BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[b]), Ytr[b])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            history["train"].append(loss_fn(model(Xtr), Ytr).item())
            history["val"].append(loss_fn(model(Xva), Yva).item())

        if history["val"][-1] < best_val:
            best_val, wait = history["val"][-1], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.PATIENCE:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    # return a CPU copy with the best weights (CPU = fair timing vs. Wiener)
    best = LSTMDecoder(data.X_train.shape[2])
    best.load_state_dict(best_state)
    best.eval()
    print(f"  Best validation loss: {best_val:.4f}")
    return best, history


def predict_lstm(model, X):
    with torch.no_grad():
        return model(torch.tensor(X)).numpy()
