from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import yaml

import data
from config import Config, dotted, resolve

ROOT = Path(__file__).resolve().parent
CONFIGS = ("native", "ours", "cnn2s", "causal")


def fit_to_input(spec: dict, cfg: Config, n_channels: int) -> dict:
    """The unified configuration of a baseline, resized to another dataset's input.

    ``ours.yaml`` holds sizes for 83 electrodes at 1 kHz. The channel count, the sampling rate and
    the samples per epoch are replaced, and the first kernels of MSTGCN's feature network keep
    their duration. Nothing else changes.

    Parameters
    ----------
    spec : dict
        Contents of ``ours.yaml``, or a part of it.
    cfg : Config
        Configuration of the experiment.
    n_channels : int
        Channels of its recordings.

    Returns
    -------
    dict
        The resized configuration.
    """
    sizes = {"n_channels": n_channels, "in_channels": n_channels, "sampling_rate": cfg.data.sfreq,
             "pool_samples": int(round(cfg.data.sfreq * cfg.data.window_s)),
             "patch_samples": int(round(cfg.data.sfreq))}
    fitted = {}
    for key, value in spec.items():
        if key == "feature_net":
            fitted[key] = {branch: {name: (max(1, round(size * cfg.data.sfreq / 1000))
                                           if name in ("kernel", "stride") else size)
                                    for name, size in first.items()}
                           for branch, first in value.items()}
        elif isinstance(value, dict):
            fitted[key] = fit_to_input(value, cfg, n_channels)
        else:
            fitted[key] = sizes.get(key, value)
    return fitted


def run_experiment(model: str, experiment: str, overrides: dict, name: str | None,
                   quick: bool) -> dict:
    """Run one baseline in the unified configuration on the data and split of an experiment.

    The baseline reads the experiment's recordings, preparation, split and stage-2 recipe, exactly
    as ``run.py --config <experiment>`` does. The experiment does not have to be finished: its
    configuration and split are written to ``<output>/reference`` and take the place of the
    reference run. Outputs go to ``<results_dir>/<model>/<experiment>[_rot<k>]``.

    Parameters
    ----------
    model : str
        Sub-package name.
    experiment : str
        Configuration in ``configs/``, such as ``dod_h``.
    overrides : dict
        Nested settings merged on top, such as the test group.
    name : str or None
        Name used for the output folder instead of the experiment's.
    quick : bool
        Smoke test.

    Returns
    -------
    dict
        The run's scores.
    """
    settings = yaml.safe_load((ROOT / "settings.yaml").read_text())
    cfg = resolve(experiment, [overrides], name=name or Path(experiment).stem)
    arrays, channels, _ = data.load_dataset(cfg)
    out_dir = (Path(settings["results_dir"]) / model
               / (cfg.experiment + ("_quick" if quick else "")))
    reference = out_dir / "reference"
    reference.mkdir(parents=True, exist_ok=True)
    (reference / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    (reference / "fold.json").write_text(json.dumps(data.split_subjects(cfg, arrays), indent=1))
    settings |= {"reference_run": str(reference.resolve()),
                 "fold": str((reference / "fold.json").resolve())}
    spec = fit_to_input(yaml.safe_load((ROOT / model / "ours.yaml").read_text()), cfg,
                        len(channels))
    (out_dir / "config.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    runner = importlib.import_module(f"baselines.{model}.runner")
    return runner.run(spec, settings, out_dir, quick)


def run(model: str, config: str, quick: bool, fold: Path | None = None) -> dict:
    """Run one baseline under one configuration and score it on the fold's test nights.

    ``baselines/<model>/<config>.yaml`` holds the configuration and
    ``baselines/<model>/runner.py`` its ``run(config, settings, out_dir, quick)``.
    Outputs go to ``<results_dir>/<model>/<config>`` (``_quick`` appended for
    smoke tests): the configuration used, the predictions and ``metrics.json``.
    A fold other than the one in ``settings.yaml`` (a run of a rotation,
    written by ``scripts/write_rotation_folds.py``) replaces it for this run,
    and the output folder gets ``_<fold file stem>`` appended so the runs of a
    rotation do not overwrite each other or the fold-0 results.

    Parameters
    ----------
    model : str
        Sub-package name, e.g. ``anysleep``.
    config : str
        ``native``, ``ours``, ``cnn2s`` (the graph models with the shared
        waveform CNN of Juvina & Nicolae, trained in two stages) or
        ``causal`` (the native configuration with past-only context).
    quick : bool
        Smoke test on a few nights, items and steps.
    fold : Path, optional
        Fold file to use instead of ``settings["fold"]``.

    Returns
    -------
    dict
        The run's scores.

    Raises
    ------
    ValueError
        If the configuration name is unknown.
    FileNotFoundError
        If ``fold`` is given and does not exist.
    """
    if config not in CONFIGS:
        raise ValueError(f"config must be one of {CONFIGS}, not {config!r}")
    settings = yaml.safe_load((ROOT / "settings.yaml").read_text())
    spec = yaml.safe_load((ROOT / model / f"{config}.yaml").read_text())
    suffix = ""
    if fold is not None:
        if not fold.exists():
            raise FileNotFoundError(f"fold file {fold} does not exist")
        settings["fold"] = str(fold)
        suffix = f"_{fold.stem}"
    out_dir = (Path(settings["results_dir"]) / model
               / (config + suffix + ("_quick" if quick else "")))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    runner = importlib.import_module(f"baselines.{model}.runner")
    return runner.run(spec, settings, out_dir, quick)


def main() -> None:
    """Command line: one baseline in one configuration.

    ``python -m baselines.run <model> <native|ours|cnn2s|causal> [--fold FILE] [--quick]`` on
    ANPHY-Sleep, or ``python -m baselines.run <model> ours --experiment dod_h --set
    split.test_group=0`` on the data and split of any experiment.
    """
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("model")
    parser.add_argument("config", choices=CONFIGS)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--fold", type=Path, default=None,
                        help="fold file to use instead of settings.yaml's (e.g. baselines/folds/rot3.json)")
    parser.add_argument("--experiment", default=None,
                        help="config whose data and split to use (unified configuration only)")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                        help="settings merged on the experiment")
    args = parser.parse_args()
    if args.experiment:
        if args.config != "ours" or args.fold:
            parser.error("--experiment goes with the configuration 'ours' and without --fold")
        result = run_experiment(args.model, args.experiment, dotted(args.set), None, args.quick)
    else:
        result = run(args.model, args.config, args.quick, args.fold)
    print(json.dumps({key: result[key] for key in ("n_epochs", "test", "parameters")
                      if key in result}, indent=1, default=float))


if __name__ == "__main__":
    main()
