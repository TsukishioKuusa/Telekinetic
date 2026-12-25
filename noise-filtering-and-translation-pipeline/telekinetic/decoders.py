"""Thought decoders. Class 0 is always rest; the others are the mental tasks of config.toml.

  eegnet   primary model
  shallow  ShallowConvNet benchmark
  psd_lda  Welch 8-12 Hz power + LDA benchmark
  muse     plain Muse baseline: the five band powers per electrode of the raw EEG + LDA
  artifact control, not a brain decoder: eye, muscle and movement features only

All share fit(data, y, classes) and predict(data) -> (n, classes) probabilities, where data
is a dict with X_eeg (filtered) and X_raw, both (n, 4, 256), and X_imu (n, 6, 52).
Only JSON and tensor weights are saved, never pickled objects.
"""
import json
import warnings
from pathlib import Path

import numpy as np

from . import WINDOW
from .dsp import alpha_log_power, band_powers


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    return np.exp(x) / np.exp(x).sum(axis=1, keepdims=True)


class LdaDecoder:
    """Standardised features and shrinkage LDA; subclasses define the features."""

    def fit(self, data, y, classes):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        x = self.features(data)
        self.mean, self.std = x.mean(axis=0), x.std(axis=0) + 1e-9
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                         priors=np.full(classes, 1 / classes))
        lda.fit((x - self.mean) / self.std, y)
        coef, intercept = lda.coef_, lda.intercept_
        if classes == 2:  # scikit-learn stores one row for two classes
            coef, intercept = np.vstack((0 * coef, coef)), np.append(0, intercept)
        self.coef, self.intercept = coef, intercept
        return self

    def predict(self, data):
        x = (self.features(data) - self.mean) / self.std
        return softmax(x @ self.coef.T + self.intercept)

    def state(self):
        return {k: np.asarray(getattr(self, k)).tolist() for k in ("mean", "std", "coef", "intercept")}

    def load(self, state, folder):
        for key, value in state.items():
            setattr(self, key, np.asarray(value))
        return self


class PsdLda(LdaDecoder):
    name = "psd_lda"

    @staticmethod
    def features(data):
        return alpha_log_power(data["X_eeg"])


class MuseBands(LdaDecoder):
    name = "muse"

    @staticmethod
    def features(data):
        bands = ((1, 4), (4, 8), (7.5, 13), (13, 30), (30, 44))
        return band_powers(data["X_raw"], bands)


class ArtifactOnly(LdaDecoder):
    name = "artifact"

    @staticmethod
    def features(data):
        eyes_and_muscles = band_powers(data["X_raw"], ((1, 4), (65, 95)))
        imu = data["X_imu"]
        return np.hstack((eyes_and_muscles, imu.mean(axis=2), np.log10(imu.std(axis=2) + 1e-4)))


class TorchDecoder:
    """Shared training code of the two braindecode networks."""
    epochs = 60
    max_steps = 2000  # long recordings need fewer passes over the data
    threads = 4

    def _build(self):
        import torch
        torch.set_num_threads(self.threads)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self._network()

    def _input(self, data):
        import torch
        return torch.tensor((data["X_eeg"] - self.mean) / self.std, dtype=torch.float32)

    def fit(self, data, y, classes, seed=0):
        import torch
        clean, self.classes = data["X_eeg"], classes
        torch.manual_seed(seed)
        self.mean = clean.mean(axis=(0, 2), keepdims=True)[0]
        self.std = clean.std(axis=(0, 2), keepdims=True)[0] + 1e-6
        self.net = self._build()
        x, target = self._input(data), torch.tensor(np.asarray(y), dtype=torch.long)
        count = np.bincount(y, minlength=classes)
        weight = torch.tensor(len(y) / (classes * np.maximum(count, 1)), dtype=torch.float32)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-2)
        self.net.train()
        passes = min(self.epochs, max(1, self.max_steps * 32 // len(x)))
        for _ in range(passes):
            order = torch.randperm(len(x))
            for batch in order.split(32):
                if len(batch) < 2:
                    continue  # batch norm needs at least two windows
                optimizer.zero_grad()
                loss_fn(self.net(x[batch]), target[batch]).backward()
                optimizer.step()
        self.net.eval()
        return self

    def predict(self, data):
        import torch
        with torch.inference_mode():
            return self.net(self._input(data)).softmax(1).numpy()

    def state(self):
        return dict(mean=self.mean.tolist(), std=self.std.tolist(), classes=self.classes)

    def save_weights(self, folder):
        import torch
        torch.save(self.net.state_dict(), Path(folder) / f"{self.name}.pt")

    def load(self, state, folder):
        import torch
        self.mean, self.std = np.asarray(state["mean"]), np.asarray(state["std"])
        self.classes = state["classes"]
        self.net = self._build()
        self.net.load_state_dict(torch.load(Path(folder) / f"{self.name}.pt", weights_only=True))
        self.net.eval()
        return self


class EEGNetDecoder(TorchDecoder):
    name = "eegnet"

    def _network(self):
        # EEGNetv4 was renamed to EEGNet in braindecode 1.x.
        from braindecode import models
        cls = getattr(models, "EEGNet", None) or models.EEGNetv4
        return cls(n_chans=4, n_outputs=self.classes, n_times=WINDOW)


class ShallowDecoder(TorchDecoder):
    name = "shallow"

    def _network(self):
        from braindecode.models import ShallowFBCSPNet
        return ShallowFBCSPNet(n_chans=4, n_outputs=self.classes, n_times=WINDOW, final_conv_length="auto")


DECODERS = {c.name: c for c in (EEGNetDecoder, ShallowDecoder, PsdLda, MuseBands, ArtifactOnly)}


def save_model(folder, decoders, gates, labels, info):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for decoder in decoders:
        if hasattr(decoder, "save_weights"):
            decoder.save_weights(folder)
    meta = dict(labels=labels, gates=gates, info=info, decoders={d.name: d.state() for d in decoders})
    (folder / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_model(folder, name, config):
    """Return (decoder, config with this user's calibrated gate thresholds)."""
    meta = json.loads((Path(folder) / "model.json").read_text(encoding="utf-8"))
    if meta.get("labels") != labels_of(config):
        raise ValueError(f"Mô hình học {meta.get('labels')} nhưng config.toml dùng {labels_of(config)}. "
                         "Hãy hiệu chuẩn lại.")
    return DECODERS[name]().load(meta["decoders"][name], folder), merge(config, meta["gates"])


def labels_of(config):
    return ["rest", *config["tasks"]]


def merge(config, gates):
    return {k: {**v, **gates.get(k, {})} for k, v in config.items()}
