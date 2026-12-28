"""Log band power of every channel and logistic regression, the classical decoder."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import data
from baselines.common.reference import load_fold, load_reference_config, scored_epochs
from baselines.common.scoring import save_predictions, score_run


def band_powers(x: np.ndarray, sampling_rate: float, bands: list) -> np.ndarray:
    """Log power of every channel in every band that the signal's rate can hold.

    Parameters
    ----------
    x : np.ndarray
        ``[n, C, samples]``.
    sampling_rate : float
        Hz.
    bands : list
        ``[low, high]`` in Hz.

    Returns
    -------
    np.ndarray
        ``[n, C * bands]``.
    """
    window = np.hanning(x.shape[-1])
    power = np.abs(np.fft.rfft(x.astype(np.float64) * window, axis=-1)) ** 2
    frequency = np.fft.rfftfreq(x.shape[-1], 1 / sampling_rate)
    kept = [(frequency >= low) & (frequency < high) for low, high in bands]
    kept = [mask for mask in kept if mask.any()]
    values = np.stack([power[..., mask].mean(-1) for mask in kept], axis=-1)
    return np.log(values + 1e-12).reshape(len(x), -1)


def run(spec: dict, settings: dict, out_dir: Path, quick: bool) -> dict:
    """Fit the decoder on the training recordings and score it.

    Parameters
    ----------
    spec : dict
        Contents of ``ours.yaml``: ``bands`` and the ``regularisation`` values; the one with the
        highest validation macro-F1 is kept.
    settings : dict
        Contents of ``baselines/settings.yaml``.
    out_dir : Path
        Output folder.
    quick : bool
        Smoke test (the decoder is fast, so nothing is left out).

    Returns
    -------
    dict
        Scores and parameter count.
    """
    cfg = load_reference_config(Path(settings["reference_run"]))
    split = load_fold(Path(settings["fold"]))
    arrays, _, _ = data.load_dataset(cfg)
    bands = [band for band in spec["bands"] if band[0] < cfg.data.lowpass]
    sets = {}
    for name, members in split.items():
        features, labels, names, onsets = [], [], [], []
        for member in members:
            epochs = arrays[member][2]
            used = epochs["stage"] >= 0
            if name == "train":
                used &= epochs["peak"] <= cfg.data.artifact_uv
            rows = np.flatnonzero(used)
            features.append(band_powers(epochs["X"][rows], cfg.data.sfreq, bands))
            labels.append(epochs["stage"][rows].astype(int))
            names += [member] * len(rows)
            onsets += epochs["onset"][rows].tolist()
        sets[name] = (np.concatenate(features), np.concatenate(labels), names, onsets)

    best, model = -1.0, None
    for strength in spec["regularisation"]:
        candidate = make_pipeline(StandardScaler(), LogisticRegression(
            C=strength, max_iter=5000, class_weight="balanced"))
        candidate.fit(*sets["train"][:2])
        score = f1_score(sets["val"][1], candidate.predict(sets["val"][0]), average="macro")
        if score > best:
            best, model = score, candidate
    x, _, names, onsets = sets["test"]
    probability = np.zeros((len(x), len(cfg.data.stages)))
    probability[:, model.classes_] = model.predict_proba(x)
    path = out_dir / "predictions.npz"
    save_predictions(path, np.array(names), np.array(onsets), probability.argmax(-1), probability)
    result = score_run(cfg, scored_epochs(cfg, split["test"]), path)
    weights = model[-1]
    result.update({"parameters": int(weights.coef_.size + weights.intercept_.size),
                   "val_best_macro_f1": float(best), "quick": quick})
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    return result
