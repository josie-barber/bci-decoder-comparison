"""Metrics, success-criteria check and plots."""

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save plots to files, no pop-up windows
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error

from src import config as cfg


def accuracy(data, Y_pred):
    """R² and RMSE in real velocity units."""
    y = data.to_real_units(data.Y_test)
    p = data.to_real_units(Y_pred)
    return r2_score(y, p), np.sqrt(mean_squared_error(y, p))


def ms_per_bin(predict, X, n=500):
    """Average time to predict one bin, one sample at a time (like real-time use)."""
    n = min(n, len(X))
    start = time.perf_counter()
    for i in range(n):
        predict(X[i:i + 1])
    return (time.perf_counter() - start) / n * 1000


def results_table(r2, rmse, ms, params):
    table = pd.DataFrame({"R²": r2, "RMSE": rmse, "ms per bin": ms, "parameters": params},
                         index=["Wiener filter", "LSTM"]).round(3)
    table.to_csv(os.path.join(cfg.RESULTS_DIR, "results_table.csv"))
    return table


def check_criteria(r2_w, r2_l, ms_w, ms_l, params_w, params_l):
    gain = (r2_l - r2_w) / abs(r2_w) * 100
    lines = [
        f"R² gain of LSTM over Wiener: {gain:+.1f}% -> "
        f"{'MET' if gain >= cfg.R2_GAIN_TARGET else 'NOT MET'} (target: +{cfg.R2_GAIN_TARGET:.0f}%)",
        f"Wiener speed: {ms_w:.3f} ms/bin -> {'MET' if ms_w < cfg.MAX_MS_PER_BIN else 'NOT MET'}",
        f"LSTM speed:   {ms_l:.3f} ms/bin -> {'MET' if ms_l < cfg.MAX_MS_PER_BIN else 'NOT MET'}",
        f"LSTM uses {params_l / params_w:.1f}x the parameters "
        f"({params_l:,} vs {params_w:,}) for a {gain:+.1f}% change in R²",
    ]
    text = "\n".join(lines)
    with open(os.path.join(cfg.RESULTS_DIR, "success_criteria.txt"), "w") as f:
        f.write(text + "\n")
    return text


def plot_training(history):
    plt.figure()
    plt.plot(history["train"], label="train")
    plt.plot(history["val"], label="validation")
    plt.xlabel("epoch"); plt.ylabel("MSE loss"); plt.title("LSTM training"); plt.legend()
    plt.savefig(os.path.join(cfg.RESULTS_DIR, "lstm_training.png"), dpi=150)
    plt.close()


def plot_r2(r2_w, r2_l):
    plt.figure()
    plt.bar(["Wiener filter", "LSTM"], [r2_w, r2_l], color=["#888888", "#3b6fb6"])
    for i, v in enumerate([r2_w, r2_l]):
        plt.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    plt.ylabel("Test R²"); plt.title("Decoding accuracy on held-out trials")
    plt.savefig(os.path.join(cfg.RESULTS_DIR, "r2_comparison.png"), dpi=150)
    plt.close()


def plot_predictions(data, pred_w, pred_l, n_trials=3):
    true = data.to_real_units(data.Y_test)
    pw, pl = data.to_real_units(pred_w), data.to_real_units(pred_l)
    n = n_trials * data.n_pred
    t = np.arange(n) * cfg.BIN

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for k, name in enumerate(["x velocity", "y velocity"]):
        axes[k].plot(t, true[:n, k], "k", label="actual")
        axes[k].plot(t, pw[:n, k], "--", color="#888888", label="Wiener")
        axes[k].plot(t, pl[:n, k], color="#3b6fb6", label="LSTM")
        axes[k].set_ylabel(name)
        for b in range(1, n_trials):
            axes[k].axvline(b * data.n_pred * cfg.BIN, color="lightgray", lw=1)
    axes[0].legend(loc="upper right")
    axes[1].set_xlabel(f"time (s), {n_trials} test trials back to back")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.RESULTS_DIR, "predicted_vs_actual.png"), dpi=150)
    plt.close()
