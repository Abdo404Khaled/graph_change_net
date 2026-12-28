from __future__ import annotations

from pathlib import Path

from baselines.common.networks import run_network
from baselines.shallowconvnet.model import ShallowConvNet


def run(spec: dict, settings: dict, out_dir: Path, quick: bool) -> dict:
    """Train and score ShallowConvNet in our unified configuration.

    Parameters
    ----------
    spec : dict
        Contents of ``ours.yaml``.
    settings : dict
        Contents of ``baselines/settings.yaml``.
    out_dir : Path
        Output folder.
    quick : bool
        Smoke test.

    Returns
    -------
    dict
        Scores and parameter count.
    """
    return run_network(ShallowConvNet, spec, settings, out_dir, quick)
