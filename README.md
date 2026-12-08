# Comparing Linear and Neural Network Decoders Using Monkey Brain Signals

**Team:** Dana Brooks, Amanda Nemshin, Josie Barber

Rajangam et al. (2016) showed monkeys can drive a wheelchair using a linear **Wiener filter** decoder, but its predicted velocities correlated only weakly with actual movement. This project asks whether a modern **LSTM** decodes movement from motor cortex more accurately, and whether that gain is worth the added complexity.

## Approach

| | |
|---|---|
| **Data** | [MC_Maze](https://dandiarchive.org/dandiset/000128) (Neural Latents Benchmark): spiking from monkey M1 and PMd during reaching |
| **Target** | Hand velocity (x, y) |
| **Input** | Spike counts in 100 ms bins, 10 most recent bins, z-scored per neuron |
| **Model 1** | Wiener filter: ridge regression on the lagged spike counts |
| **Model 2** | LSTM: 1 layer, 64 hidden units, early stopping |
| **Split** | 70 / 15 / 15 train / validation / test, by trial |

Both models get identical inputs, targets, splits and metrics.

## Success criteria

- **Accuracy:** LSTM test R² at least 10% higher than the Wiener filter (RMSE also reported)
- **Speed:** each model predicts a 100 ms bin in under 100 ms
- **Complexity:** accuracy gain weighed against the extra parameters

## Repo structure

```
├── main.py              # runs the full experiment
├── src/
│   ├── config.py        # all settings (bin size, lags, model sizes, criteria)
│   ├── data.py          # download, load, bin, split, z-score
│   ├── models.py        # Wiener filter and LSTM
│   └── evaluate.py      # metrics, success criteria, plots
├── notebooks/
│   └── BCI_Decoder_Comparison.ipynb   # same pipeline as a Colab notebook
├── data/                # dataset is downloaded here (not committed)
├── results/             # outputs are saved here (not committed)
└── requirements.txt
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The first run downloads the MC_Maze training file (a few hundred MB) into `data/`. A GPU is used if available, but the LSTM is small enough to train on a laptop CPU.

## Outputs (`results/`)

- `results_table.csv`: R², RMSE, ms per bin and parameter count for each model
- `success_criteria.txt`: whether each criterion was met
- `r2_comparison.png`: test R² for each model
- `predicted_vs_actual.png`: decoded vs. actual velocity on sample test trials
- `lstm_training.png`: training and validation loss

## Notes

- Each prediction uses the current bin plus the 9 before it (1 s of history).
- MC_Maze contains reaching, not wheelchair driving, so this project compares decoding accuracy only.

## Reference

Rajangam, S., Tseng, P.-H., Yin, A., et al. (2016). Wireless cortical brain-machine interface for whole-body navigation in primates. *Scientific Reports*, 6, 22170.
