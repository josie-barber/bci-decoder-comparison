"""All settings for the experiment, in one place."""

SEED = 0

# Data
DANDISET_ID = "000128"                 # MC_Maze (Neural Latents Benchmark)
NWB_PATH = "data/mc_maze_train.nwb"
RESULTS_DIR = "results"

# Binning (following Rajangam et al., 2016)
BIN = 0.1           # 100 ms bins
N_LAGS = 10         # input = the 10 most recent bins (current + 9 before)
PRED_START = -0.5   # predict from 0.5 s before movement onset...
PRED_END = 1.0      # ...to 1.0 s after it

# Train / validation / test split (by trial)
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15

# Wiener filter
RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000, 10000]

# LSTM
HIDDEN_SIZE = 64
LEARNING_RATE = 1e-3
BATCH_SIZE = 128
MAX_EPOCHS = 200
PATIENCE = 10       # early stopping

# Success criteria (from the proposal)
R2_GAIN_TARGET = 10.0   # LSTM R² must be >= 10% higher than Wiener
MAX_MS_PER_BIN = 100.0  # each prediction must take < 100 ms
