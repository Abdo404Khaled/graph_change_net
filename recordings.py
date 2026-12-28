"""Readers of the datasets other than ANPHY-Sleep: Dreem DOD-H / DOD-O and ds004752.

A reader names the channels and their positions, lists the recordings, and opens one of them as
a :class:`Recording`. Filtering, referencing and caching are done by ``data.load_recording`` and
are the same for every dataset.
"""
from __future__ import annotations

import csv
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np


@dataclass
class Recording:
    """One recording, as windows with a class and the stretches of signal they are filtered in.

    Parameters
    ----------
    read : callable
        ``(first sample, last sample) -> [C, samples]`` in microvolts.
    starts : np.ndarray
        First sample of every window ``[n]``.
    stage : np.ndarray
        Class index of every window ``[n]``, -1 where it has none.
    onset : np.ndarray
        Onset of every window in seconds ``[n]``.
    blocks : list of tuple
        ``(first window, last window + 1, first sample, last sample + 1)``: the samples are
        filtered together and the windows are cut from the result.
    """

    read: Callable[[int, int], np.ndarray]
    starts: np.ndarray
    stage: np.ndarray
    onset: np.ndarray
    blocks: list[tuple[int, int, int, int]]


EXTRA_POSITIONS = {"EOG1": np.array([-0.055, 0.069, -0.045]), "EOG2": np.array([0.055, 0.069, -0.045]),
                   "EMG": np.array([0.0, 0.085, -0.115]), "ECG": np.array([-0.05, 0.05, -0.35])}


def recorded_rate(data) -> float:
    """Sampling rate the recordings must have.

    Parameters
    ----------
    data : DataConfig
        ``recorded_hz`` and ``sfreq``.

    Returns
    -------
    float
        Hz.
    """
    return data.recorded_hz or data.sfreq


def electrode_positions(names: list[str]) -> np.ndarray:
    """Positions of 10-20 electrodes or of bipolar derivations.

    Parameters
    ----------
    names : list of str
        ``C3`` or ``C3_M2``; a derivation sits halfway between its two electrodes. Eye, chin and
        heart channels get rough positions below the scalp electrodes.

    Returns
    -------
    np.ndarray
        ``[n, 3]`` in metres, from MNE's ``standard_1020`` montage.
    """
    positions = mne.channels.make_standard_montage("standard_1020").get_positions()["ch_pos"]
    positions = {name.upper(): xyz for name, xyz in positions.items()} | EXTRA_POSITIONS
    return np.array([np.mean([positions[part.upper()] for part in name.split("_")], axis=0)
                     for name in names], dtype=np.float32)


class DreemReader:
    """Dreem Open Datasets: one ``.h5`` per night, bipolar derivations, a consensus hypnogram.

    The files label the unit mV, but the stored values are microvolts (a standard deviation of
    about 10 in sleep). They were band-limited to about 45 Hz by the publisher. The hypnogram
    holds one value per 30 s, 0 to 4 for W, N1, N2, N3 and REM and -1 where unscored.

    Parameters
    ----------
    cfg : Config
        ``paths.data_root`` is the folder of the ``.h5`` files; ``data.exclude`` lists records to
        leave out.
    """

    def __init__(self, cfg):
        self.data = cfg.data
        self.files = [path for path in sorted(Path(cfg.paths.data_root).glob("*.h5"))
                      if path.stem not in cfg.data.exclude and not path.name.startswith(".")]
        if not self.files:
            raise FileNotFoundError(f"no .h5 recordings in {cfg.paths.data_root} "
                                    "(download them with scripts/download_datasets.py)")

    def montage(self) -> tuple[list[str], np.ndarray]:
        """Derivations of ``data.signals`` present in every recording, and their positions.

        Returns
        -------
        names : list of str
            Derivations such as ``C3_M2``, sorted.
        coords : np.ndarray
            ``[C, 3]``.
        """
        import h5py

        common = None
        for path in self.files:
            with h5py.File(path, "r") as record:
                names = {name for group in self.data.signals for name in record["signals"][group]}
            common = names if common is None else common & names
        names = sorted(common, key=lambda name: ("_" not in name, name))
        return names, electrode_positions(names)

    def recordings(self) -> list[tuple[str, Path]]:
        """Every night.

        Returns
        -------
        list of tuple
            ``(record id, path)``.
        """
        return [(path.stem, path) for path in self.files]

    def open(self, path: Path, channels: list[str]) -> Recording:
        """Open one night.

        Parameters
        ----------
        path : Path
            ``.h5`` file.
        channels : list of str
            Derivations to read, in order.

        Returns
        -------
        Recording
            Consecutive 30 s epochs, filtered in chunks of ``data.block_s`` with ``data.pad_s`` of
            real signal on both sides, as for ANPHY-Sleep.

        Raises
        ------
        ValueError
            If the recording does not have the configured rate.
        """
        import h5py

        data = self.data
        with h5py.File(path, "r") as record:
            sfreq = float(record["signals/eeg"].attrs["fs"])
            if sfreq != recorded_rate(data):
                raise ValueError(f"{path.stem}: recorded at {sfreq} Hz, not {recorded_rate(data)} Hz")
            hypnogram = record["hypnogram"][:]
            source = {name: record["signals"][group][name] for group in data.signals
                      for name in record["signals"][group]}
            signal = np.stack([source[name][:] for name in channels])
        window = int(round(data.window_s * sfreq))
        n_epochs = min(len(hypnogram), signal.shape[1] // window)
        starts = np.arange(n_epochs) * window
        stage = hypnogram[:n_epochs].astype(np.int8)
        stage[(stage < 0) | (stage >= len(data.stages))] = -1
        rows, pad = max(1, int(data.block_s // data.window_s)), int(data.pad_s * sfreq)
        blocks = [(first, min(first + rows, n_epochs), max(0, first * window - pad),
                   min(signal.shape[1], min(first + rows, n_epochs) * window + pad))
                  for first in range(0, n_epochs, rows)]
        return Recording(lambda lo, hi: signal[:, lo:hi].astype(np.float64), starts, stage,
                         starts / sfreq, blocks)


def read_table(path: Path) -> list[dict[str, str]]:
    """Rows of a BIDS ``.tsv`` file.

    Parameters
    ----------
    path : Path
        Tab-separated file with a header.

    Returns
    -------
    list of dict
        Column name to text.
    """
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_edf(path: Path) -> mne.io.BaseRaw:
    """Open an EDF file, also when its header holds an impossible start time.

    Parameters
    ----------
    path : Path
        EDF recording; it is never modified.

    Returns
    -------
    mne.io.BaseRaw
        The loaded recording. If the start time cannot be parsed, a temporary copy with a valid
        one is read instead; only the time stamp differs.
    """
    try:
        return mne.io.read_raw_edf(path, preload=True, verbose=False)
    except ValueError:
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / path.name
            content = bytearray(path.read_bytes())
            content[168:184] = b"01.01.0000.00.00"
            copy.write_bytes(content)
            return mne.io.read_raw_edf(copy, preload=True, verbose=False)


class VerbalWorkingMemoryReader:
    """OpenNeuro ds004752: a Sternberg task with scalp EEG and intracranial EEG of one patient.

    Each session is one recording. A trial lasts 8 s: fixation 1 s, encoding 2 s, maintenance
    3 s, then the probe and the response. The files hold the trials end to end, so the signal
    jumps between trials; every trial is therefore filtered on its own, and
    ``data.trial_windows`` should leave out its first and last second. The EDF headers leave the
    unit blank; the stored values are microvolts, as the channel tables say.

    Parameters
    ----------
    cfg : Config
        ``data.patient`` (``sub-11``), ``data.modality`` (``eeg`` or ``ieeg``),
        ``data.trial_windows`` (``[period, onset in seconds]`` pairs) and ``data.target``
        (``phase``: the period; ``set_size``: the number of letters).
    """

    def __init__(self, cfg):
        self.data = cfg.data
        if cfg.data.modality not in ("eeg", "ieeg"):
            raise ValueError(f"data.modality must be eeg or ieeg, not {cfg.data.modality!r}")
        root = Path(cfg.paths.data_root) / cfg.data.patient
        self.files = sorted(root.glob(f"ses-*/{cfg.data.modality}/*_{cfg.data.modality}.edf"))
        if not self.files:
            raise FileNotFoundError(f"no {cfg.data.modality} recordings of {cfg.data.patient!r} in "
                                    f"{cfg.paths.data_root}")

    def table(self, path: Path, kind: str) -> list[dict[str, str]]:
        """A sidecar table of one recording.

        Parameters
        ----------
        path : Path
            EDF recording.
        kind : str
            ``events``, ``channels`` or ``electrodes``.

        Returns
        -------
        list of dict
            Its rows.
        """
        return read_table(path.with_name(path.name.replace(f"_{self.data.modality}.edf",
                                                           f"_{kind}.tsv")))

    def montage(self) -> tuple[list[str], np.ndarray]:
        """Channels present in every session with a known position.

        Returns
        -------
        names : list of str
            In the order of the first session.
        coords : np.ndarray
            ``[C, 3]``: MNI coordinates in millimetres (intracranial) or ``standard_1020``.
        """
        sessions = [[row["name"] for row in self.table(path, "channels")] for path in self.files]
        names = [name for name in sessions[0] if all(name in session for session in sessions)]
        if self.data.modality == "eeg":
            return names, electrode_positions(names)
        coords = {}
        for row in self.table(self.files[0], "electrodes"):
            try:
                coords[row["name"]] = [float(row[axis]) for axis in "xyz"]
            except ValueError:
                continue
        names = [name for name in names if name in coords and np.isfinite(coords[name]).all()]
        return names, np.array([coords[name] for name in names], dtype=np.float32)

    def recordings(self) -> list[tuple[str, Path]]:
        """Every session of the patient.

        Returns
        -------
        list of tuple
            ``(sub-XX_ses-YY, path)``.
        """
        return [("_".join(path.name.split("_")[:2]), path) for path in self.files]

    def open(self, path: Path, channels: list[str]) -> Recording:
        """Open one session.

        Parameters
        ----------
        path : Path
            EDF recording.
        channels : list of str
            Channels to read, in order.

        Returns
        -------
        Recording
            The windows of every trial. Artifact trials, and for ``set_size`` trials without one
            of the task's set sizes, have class -1.

        Raises
        ------
        ValueError
            If the recording does not have the configured rate or ``data.target`` is unknown.
        """
        data = self.data
        raw = read_edf(path)
        sfreq = float(raw.info["sfreq"])
        if sfreq != recorded_rate(data):
            raise ValueError(f"{path.name}: recorded at {sfreq} Hz, not {recorded_rate(data)} Hz")
        signal = raw.get_data(picks=channels)
        periods = [(period, float(onset)) for period, onset in data.trial_windows]
        starts, stage, blocks = [], [], []
        for row in self.table(path, "events"):
            first, last = int(row["begSample"]) - 1, int(row["endSample"])
            if last > signal.shape[1]:
                continue
            blocks.append((len(starts), len(starts) + len(periods), first, last))
            valid = int(float(row["Artifact"])) == 0
            for period, onset in periods:
                if data.target == "phase":
                    label = period
                elif data.target == "set_size":
                    label = f"load{int(float(row['SetSize']))}"
                else:
                    raise ValueError(f"data.target must be phase or set_size, not {data.target!r}")
                starts.append(first + int(round(onset * sfreq)))
                stage.append(data.stages.index(label) if valid and label in data.stages else -1)
        starts = np.array(starts, dtype=np.int64)
        return Recording(lambda lo, hi: signal[:, lo:hi], starts, np.array(stage, dtype=np.int8),
                         starts / sfreq, blocks)


READERS = {"dreem": DreemReader, "verbal_wm": VerbalWorkingMemoryReader}


def reader(cfg) -> DreemReader | VerbalWorkingMemoryReader:
    """The reader ``data.dataset`` names.

    Parameters
    ----------
    cfg : Config
        Run settings.

    Returns
    -------
    DreemReader or VerbalWorkingMemoryReader
        Ready to list and open recordings.

    Raises
    ------
    ValueError
        If the dataset is unknown.
    """
    if cfg.data.dataset not in READERS:
        raise ValueError(f"data.dataset must be anphy or one of {sorted(READERS)}, "
                         f"not {cfg.data.dataset!r}")
    return READERS[cfg.data.dataset](cfg)
