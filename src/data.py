"""Download, load, bin and split the MC_Maze data."""

import os
import numpy as np
from pynwb import NWBHDF5IO, TimeSeries

from src import config as cfg


def download():
    """Download the MC_Maze train file from DANDI (skipped if already there)."""
    if os.path.exists(cfg.NWB_PATH):
        print("Data already downloaded")
        return
    from dandi.dandiapi import DandiAPIClient

    os.makedirs(os.path.dirname(cfg.NWB_PATH), exist_ok=True)
    with DandiAPIClient() as client:
        for asset in client.get_dandiset(cfg.DANDISET_ID).get_assets():
            if "train" in asset.path:
                print("Downloading", asset.path, "(this takes a few minutes)")
                asset.download(cfg.NWB_PATH)
                return


def load():
    """Return spike times per neuron, hand velocity (+ timestamps) and trial onsets."""
    with NWBHDF5IO(cfg.NWB_PATH, "r") as io:
        nwb = io.read()

        spike_times = [np.sort(np.asarray(nwb.units.get_unit_spike_times(i)))
                       for i in range(len(nwb.units))]

        hand_vel = next(o for o in nwb.objects.values()
                        if isinstance(o, TimeSeries) and o.name == "hand_vel")
        vel = np.asarray(hand_vel.data[:], dtype=float)
        if hand_vel.timestamps is not None:
            vel_t = np.asarray(hand_vel.timestamps[:])
        else:
            vel_t = hand_vel.starting_time + np.arange(len(vel)) / hand_vel.rate

        trials = nwb.trials.to_dataframe()

    # keep trials that have hand data and a movement onset
    if "split" in trials:
        trials = trials[trials["split"].isin(["train", "val"])]
    onsets = trials["move_onset_time"].dropna().to_numpy()

    print(f"{len(spike_times)} neurons, {len(onsets)} trials")
    return spike_times, vel, vel_t, onsets


def bin_trials(spike_times, vel, vel_t, onsets):
    """Cut each trial into 100 ms bins around movement onset.

    Returns spikes (trials, bins, neurons) as counts and
    velocity (trials, bins, 2) as the mean x/y velocity in each bin.
    """
    n_pred = round((cfg.PRED_END - cfg.PRED_START) / cfg.BIN)
    n_bins = n_pred + cfg.N_LAGS - 1   # extra bins so every prediction has full history

    all_counts, all_vel = [], []
    for onset in onsets:
        start = onset + cfg.PRED_START - (cfg.N_LAGS - 1) * cfg.BIN
        edges = start + np.arange(n_bins + 1) * cfg.BIN

        counts = np.stack([np.diff(np.searchsorted(st, edges)) for st in spike_times], axis=1)

        idx = np.searchsorted(vel_t, edges)
        v = np.array([vel[idx[i]:idx[i + 1]].mean(axis=0) if idx[i + 1] > idx[i]
                      else [np.nan, np.nan] for i in range(n_bins)])

        all_counts.append(counts)
        all_vel.append(v)

    spikes = np.array(all_counts, dtype=float)
    velocity = np.array(all_vel)

    good = ~np.isnan(velocity).any(axis=(1, 2))   # drop trials with missing hand data
    print("Binned spikes:", spikes[good].shape, " velocity:", velocity[good].shape)
    return spikes[good], velocity[good]


class Dataset:
    """Splits trials into train/val/test, z-scores, and builds lagged samples."""

    def __init__(self, spikes, velocity):
        rng = np.random.default_rng(cfg.SEED)
        order = rng.permutation(len(spikes))
        n_train = int(cfg.TRAIN_FRAC * len(order))
        n_val = int(cfg.VAL_FRAC * len(order))
        train, val, test = (order[:n_train], order[n_train:n_train + n_val],
                            order[n_train + n_val:])

        # z-score using training trials only (no test leakage)
        n_neurons = spikes.shape[2]
        mu = spikes[train].reshape(-1, n_neurons).mean(axis=0)
        sd = spikes[train].reshape(-1, n_neurons).std(axis=0)
        sd[sd == 0] = 1
        self.spikes = (spikes - mu) / sd

        self.v_mu = velocity[train].reshape(-1, 2).mean(axis=0)
        self.v_sd = velocity[train].reshape(-1, 2).std(axis=0)
        self.velocity = (velocity - self.v_mu) / self.v_sd

        self.n_pred = spikes.shape[1] - cfg.N_LAGS + 1
        self.X_train, self.Y_train = self._samples(train)
        self.X_val, self.Y_val = self._samples(val)
        self.X_test, self.Y_test = self._samples(test)
        print(f"Samples: train {len(self.X_train)}, val {len(self.X_val)}, test {len(self.X_test)}")

    def _samples(self, trial_ids):
        """One sample per predicted bin: 10 most recent bins -> velocity in the last bin."""
        X, Y = [], []
        for t in trial_ids:
            for j in range(self.n_pred):
                X.append(self.spikes[t, j:j + cfg.N_LAGS])
                Y.append(self.velocity[t, j + cfg.N_LAGS - 1])
        return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)

    def to_real_units(self, Y):
        """Undo velocity z-scoring."""
        return Y * self.v_sd + self.v_mu
