"""Every run on ds004752 (verbal working memory) with one session of one patient as the test set.

Usage: ``python scripts/verbal_wm.py --patient sub-11 --modality ieeg --task phase --session 0``.
Tasks are ``phase`` (trial period) and ``load`` (letters held in memory). The next session validates
and the others train. ``configs/verbal_wm_runs.yaml`` lists the inputs: the recorded rate and 1 kHz,
with the usual pass band or the full band, and each baseline's own rate and band. GraphChangeNet and
every baseline run on the shared inputs; a baseline also runs on its own; the graph ablations use
the recorded rate. Recordings slower than an input's rate skip that input. Runs whose
``metrics.json`` exists are skipped, so the command can be repeated after an interruption.
"""
from __future__ import annotations

import argparse
import gc
import math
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
MARKERS = ROOT / "runs/verbal_wm_done"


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


def patient_settings(task: str, patient: str, modality: str, source: dict,
                     length: dict) -> dict | None:
    """Settings that follow from a patient's recordings and an input.

    Everything the configuration gives in samples keeps its duration: the time shift of the
    augmentation (0.1 s) and the STFT windows of stage 1 (an eighth, a quarter and half a second).
    A pass over one patient is a few steps to about a hundred, so the length of training is given
    in steps and converted to passes; every model gets the same stage 2.

    Parameters
    ----------
    task, patient, modality : str
        What to run.
    source : dict
        One entry of ``inputs``: ``rate`` in Hz (the recorded rate when missing) and ``data``
        settings.
    length : dict
        ``length`` of ``configs/verbal_wm_runs.yaml``.

    Returns
    -------
    dict or None
        Nested settings, or None if the recordings are slower than the requested rate.
    """
    overrides = {"data": {"patient": patient, "modality": modality, **source.get("data", {})}}
    cfg = resolve(experiment_name(task, modality), [overrides])
    reader = recordings.reader(cfg)
    recorded = float(reader.table(reader.files[0], "channels")[0]["sampling_frequency"])
    rate = source.get("rate", recorded)
    if rate > recorded:
        return None
    overrides["data"] |= {"sfreq": rate, "recorded_hz": recorded if rate != recorded else 0.0}
    overrides["augment"] = {"time_roll": round(rate / 10)}
    overrides["pretrain"] = {"stft_sizes": [2 * round(rate / 16), 2 * round(rate / 8),
                                            2 * round(rate / 4)]}
    trials = [sum(int(float(row["Artifact"])) == 0 and int(float(row["SetSize"])) > 0
                  for row in reader.table(path, "events")) for path in reader.files]
    overrides["split"] = {"n_test_groups": len(trials)}
    windows = sum(trials) * len(cfg.data.trial_windows) * (len(trials) - 2) / len(trials)
    first, second = length["pretrain"], length["finetune"]
    per_pass = max(1, int(windows // cfg.loader.batch_size))
    epochs = math.ceil(first["steps"] / per_pass)
    overrides["pretrain"] |= {"epochs": epochs,
                              "patience": math.ceil(first["patience"] / per_pass),
                              "val_every": max(1, epochs // first["validations"])}
    per_pass = max(1, int(windows // cfg.finetune.batch_size))
    overrides["finetune"] = {"epochs": math.ceil(second["steps"] / per_pass),
                             "freeze_epochs": math.ceil(second["freeze"] / per_pass),
                             "warmup_epochs": math.ceil(second["warmup"] / per_pass),
                             "patience": math.ceil(second["patience"] / per_pass)}
    return overrides


def planned_runs(task: str, modality: str, plan: dict) -> list[tuple[str, str]]:
    """Every model with every input it runs on.

    Parameters
    ----------
    task, modality : str
        What to run.
    plan : dict
        Contents of ``configs/verbal_wm_runs.yaml``.

    Returns
    -------
    list of tuple
        ``(model, input)``; the model is ``""`` for GraphChangeNet, an ablation or a baseline.
    """
    shared = plan["plan"][task][modality]
    runs = [(model, source) for source in shared for model in ("", *BASELINES)]
    runs += [(model, f"own_{model}") for model in BASELINES if f"own_{model}" in plan["inputs"]]
    return runs + [(model, "native") for model in plan["ablations"] if task == "phase"]


def main() -> None:
    """Run everything that is missing for one test session."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--modality", choices=("eeg", "ieeg"), required=True)
    parser.add_argument("--task", choices=("phase", "load"), required=True)
    parser.add_argument("--session", type=int, required=True, help="test session, from 0")
    parser.add_argument("--quick", action="store_true", help="one training pass per run")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--baselines-scratch", action="store_true",
                         help="only the baselines, the whole network at one learning rate")
    variant.add_argument("--full-rate", action="store_true",
                         help="only GraphChangeNet and its ablations: stage 2 again at one "
                              "learning rate, from the stage 1 weights of the finished runs")
    args = parser.parse_args()
    ablations = yaml.safe_load((ROOT / "configs/graph_ablations.yaml").read_text())
    plan = yaml.safe_load((ROOT / "configs/verbal_wm_runs.yaml").read_text())
    base, failed = experiment_name(args.task, args.modality), []
    settings = {}
    for model, source in planned_runs(args.task, args.modality, plan):
        if source not in settings:
            settings[source] = patient_settings(args.task, args.patient, args.modality,
                                                plan["inputs"][source], plan["length"])
        if settings[source] is None:
            continue
        if args.baselines_scratch and model not in BASELINES:
            continue
        if args.full_rate and model in BASELINES:
            continue
        fold = merge(settings[source], {"split": {"test_group": args.session}})
        name = f"{base}_{args.patient}_{source}" + (f"_{model}" if model in ablations else "")
        if args.baselines_scratch:
            fold = merge(fold, plan["baselines_scratch"])
            name += "_scratch"
        pretrained = None
        if args.full_rate:
            fold = merge(fold, plan["full_rate"])
            pretrained = ROOT / "runs" / f"{name}_rot{args.session}" / "pretrain_best.pt"
            name += "_fullrate"
        try:
            if model in BASELINES:
                done = (ROOT / "baselines/results" / model / f"{name}_rot{args.session}"
                        / "metrics.json")
                if args.quick or not done.exists():
                    run_experiment(model, base, fold, name, args.quick)
            else:
                layers = [fold, ablations.get(model, {}), {"evaluation": {"plots": False}}]
                if args.quick:
                    layers.append(yaml.safe_load((ROOT / "configs/quick.yaml").read_text()))
                cfg = resolve(base, layers, name=name + ("_quick" if args.quick else ""))
                if args.quick or not (cfg.run_dir / "metrics.json").exists():
                    experiment_runner.run(cfg, pretrained)
        except Exception:
            traceback.print_exc()
            failed.append(f"{name}_rot{args.session} {model}")
        gc.collect()
        torch.cuda.empty_cache()
    if failed:
        sys.exit(f"failed: {failed}")
    if not args.quick:
        MARKERS.mkdir(parents=True, exist_ok=True)
        marker = f"{args.task}_{args.modality}_{args.patient}_{args.session}"
        suffix = "_scratch" if args.baselines_scratch else "_fullrate" if args.full_rate else ""
        (MARKERS / (marker + suffix)).touch()


if __name__ == "__main__":
    main()
