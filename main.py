"""Compare a Wiener filter and an LSTM for decoding hand velocity from monkey motor cortex.

Run from the repo root:  python main.py
Results are saved to results/.
"""

import os
import numpy as np
import torch

from src import config as cfg
from src import data as d
from src import models as m
from src import evaluate as ev


def main():
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    os.makedirs(cfg.RESULTS_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n1. Data")
    d.download()
    spikes, velocity = d.bin_trials(*d.load())
    data = d.Dataset(spikes, velocity)

    print("\n2. Wiener filter")
    wiener = m.train_wiener(data)

    print(f"\n3. LSTM (training on {device})")
    lstm, history = m.train_lstm(data, device)

    print("\n4. Evaluation on test trials")
    pred_w = wiener.predict(m.flatten(data.X_test))
    pred_l = m.predict_lstm(lstm, data.X_test)
    r2_w, rmse_w = ev.accuracy(data, pred_w)
    r2_l, rmse_l = ev.accuracy(data, pred_l)

    ms_w = ev.ms_per_bin(lambda x: wiener.predict(m.flatten(x)), data.X_test)
    ms_l = ev.ms_per_bin(lambda x: m.predict_lstm(lstm, x), data.X_test)

    params_w = wiener.coef_.size + wiener.intercept_.size
    params_l = sum(p.numel() for p in lstm.parameters())

    print(ev.results_table([r2_w, r2_l], [rmse_w, rmse_l], [ms_w, ms_l], [params_w, params_l]))

    print("\n5. Success criteria")
    print(ev.check_criteria(r2_w, r2_l, ms_w, ms_l, params_w, params_l))

    ev.plot_training(history)
    ev.plot_r2(r2_w, r2_l)
    ev.plot_predictions(data, pred_w, pred_l)
    print(f"\nTable, criteria and plots saved in {cfg.RESULTS_DIR}/")


if __name__ == "__main__":
    main()
