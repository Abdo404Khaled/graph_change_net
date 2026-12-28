"""Every run on ds004752 (verbal working memory) for one patient and one kind of electrode.

Usage: ``python scripts/verbal_wm.py --patient sub-11 --modality ieeg``. For both tasks (trial
period and memory load), each session is the test set once, the next one the validation set, and
the others train. GraphChangeNet, its graph ablations (trial period only) and the baselines run on
the same data and splits. A run whose ``metrics.json`` exists is skipped, so the command can be
repeated after an interruption. ``--patients`` lists the patients with enough sessions.
"""
from __future__ import annotations

import argparse
import gc
import sys
import traceback
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import recordings  # noqa: E402
import run as experiment_runner  # noqa: E402
from baselines.run import run_experiment  # noqa: E402
from config import merge, resolve  # noqa: E402

BASELINES = ("bandpower", "eegnet", "shallowconvnet")
MIN_SESSIONS = 3


def experiment_name(task: str, modality: str) -> str:
    """Configuration of a task on one kind of electrode.

    Parameters
    ----------
    task : str
        ``phase`` or ``load``.
    modality : str
        ``eeg`` or ``ieeg``.

    Returns
    -------
    str
        File name in ``configs/`` without its extension.
    """
    return f"verbal_wm_{task}" + ("_ieeg" if modality == "ieeg" else "")


def patients() -> list[str]:
    """Patients with at least three sessions, so that one can train, one validate and one test.

    Returns
    -------
    list of str
        Folder names, sorted.
    """
    root = resolve("verbal_wm_phase").paths.data_root
    return [folder.name for folder in sorted(root.glob("sub-*"))
            if len(list(folder.glob("ses-*/eeg/*_eeg.edf"))) >= MIN_SESSIONS]


def patient_settings(task: str, patient: str, modality: str) -> tuple[dict, int]:
    """Settings that follow from a patient's recordings.

    The sampling rate differs between patients. Everything the configuration gives in samples
    keeps its duration: the time shift of the augmentation (0.1 s) and the STFT windows of stage 1
    (an eighth, a quarter and half a second).

    Parameters
    ----------
    task, patient, modality : str
        What to run.

    Returns
    -------
    overrides : dict
        Nested settings.
    n_sessions : int
        Sessions, which is the number of test groups.
    """
    overrides = {"data": {"patient": patient, "modality": modality}}
    cfg = resolve(experiment_name(task, modality), [overrides])
    reader = recordings.reader(cfg)
    rate = float(reader.table(reader.files[0], "channels")[0]["sampling_frequency"])
    overrides["data"]["sfreq"] = rate
    overrides["augment"] = {"time_roll": round(rate / 10)}
    overrides["pretrain"] = {"stft_sizes": [2 * round(rate / 16), 2 * round(rate / 8),
                                            2 * round(rate / 4)]}
    overrides["split"] = {"n_test_groups": len(reader.files)}
    return overrides, len(reader.files)


def main() -> None:
    """Run everything that is missing for one patient, or list the patients."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patients", action="store_true", help="list the patients and exit")
    parser.add_argument("--patient")
    parser.add_argument("--modality", choices=("eeg", "ieeg"))
    parser.add_argument("--quick", action="store_true", help="one session, one training pass")
    args = parser.parse_args()
    if args.patients:
        print(" ".join(patients()))
        return
    ablations = yaml.safe_load((ROOT / "configs/graph_ablations.yaml").read_text())
    failed = []
    for task in ("phase", "load"):
        base = experiment_name(task, args.modality)
        overrides, n_sessions = patient_settings(task, args.patient, args.modality)
        variants = {"": {}, **(ablations if task == "phase" else {})}
        for session in range(1 if args.quick else n_sessions):
            fold = merge(overrides, {"split": {"test_group": session}})
            for model in (*variants, *BASELINES):
                name = f"{base}_{args.patient}" + (f"_{model}" if model in ablations else "")
                try:
                    if model in BASELINES:
                        done = (ROOT / "baselines/results" / model
                                / f"{name}_rot{session}" / "metrics.json")
                        if args.quick or not done.exists():
                            run_experiment(model, base, fold, name, args.quick)
                    else:
                        quick = [yaml.safe_load((ROOT / "configs/quick.yaml").read_text())]
                        cfg = resolve(base, [fold, variants[model], *(quick if args.quick else []),
                                             {"evaluation": {"plots": False}}],
                                      name=name + ("_quick" if args.quick else ""))
                        if args.quick or not (cfg.run_dir / "metrics.json").exists():
                            experiment_runner.run(cfg)
                except Exception:
                    traceback.print_exc()
                    failed.append(f"{name}_rot{session}" + (f" {model}" if model else ""))
                gc.collect()
                torch.cuda.empty_cache()
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
