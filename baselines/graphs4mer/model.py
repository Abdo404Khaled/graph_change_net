"""GraphS4mer (Tang et al., CHIL 2023) on our runs of epochs.

The S4 layers are upstream's own (``model/s4.py`` of github.com/tsy935/graphs4mer at the commit
``scripts/baselines_setup.sh`` pins, MIT). The rest of ``model/graphs4mer.py`` is written here for
dense graphs, so torch-geometric is not needed: the graph has at most a few dozen nodes, and the
GINE layer below computes the same sum over the same edges. Every epoch of a run is classified
alone, as upstream does, and upstream's graph regularisation is not used, as for the other graph
baselines in our configuration.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

UPSTREAM = Path(__file__).resolve().parent / "upstream" / "model" / "s4.py"


def upstream_s4() -> types.ModuleType:
    """Import upstream's ``s4.py`` without its unused dependencies.

    It imports a logging helper of PyTorch Lightning and a decoder this model does not use; both
    are replaced by placeholders during the import only.

    Returns
    -------
    ModuleType
        The module, with ``S4Model``.

    Raises
    ------
    FileNotFoundError
        If the upstream repository has not been fetched.
    """
    if not UPSTREAM.exists():
        raise FileNotFoundError(f"{UPSTREAM} is missing; run scripts/baselines_setup.sh")
    placeholders = {name: types.ModuleType(name) for name in
                    ("pytorch_lightning", "pytorch_lightning.utilities", "model",
                     "model.decoders")}
    placeholders["pytorch_lightning.utilities"].rank_zero_only = lambda function: function
    placeholders["model.decoders"].SequenceDecoder = nn.Module
    kept = {name: sys.modules.get(name) for name in placeholders}
    sys.modules.update(placeholders)
    try:
        spec = importlib.util.spec_from_file_location("graphs4mer_upstream_s4", UPSTREAM)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, original in kept.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original
    return module


class GraphS4mer(nn.Module):
    """S4 on every channel, a learned graph per interval, one GINE layer, pooling.

    Parameters
    ----------
    n_channels, n_samples, n_classes : int
        Input and output sizes.
    sampling_rate : float
        Hz.
    interval_s : float
        Length of the interval one graph covers, in seconds.
    hidden, state, layers : int
        Width, state size and number of the S4 layers.
    neighbours : int
        Neighbours in the cosine graph mixed into the learned one.
    residual_weight : float
        Share of that cosine graph.
    threshold : float
        Edges at or below this weight are removed.
    dropout : float
        Dropout.
    """

    def __init__(self, n_channels: int, n_samples: int, sampling_rate: float, n_classes: int,
                 interval_s: float, hidden: int, state: int, layers: int, neighbours: int,
                 residual_weight: float, threshold: float, dropout: float):
        super().__init__()
        self.interval = round(interval_s * sampling_rate)
        if n_samples % self.interval:
            raise ValueError(f"{n_samples} samples are not whole intervals of {self.interval}")
        self.neighbours, self.residual_weight = neighbours, residual_weight
        self.threshold = threshold
        self.temporal = upstream_s4().S4Model(
            d_input=1, d_model=hidden, d_state=state, channels=1, n_layers=layers,
            dropout=dropout, prenorm=False, l_max=n_samples, bidirectional=False, postact=None,
            add_decoder=False, pool=False, temporal_pool=None)
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.edge = nn.Linear(1, hidden)
        self.update = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, n_classes)

    def graph(self, nodes: torch.Tensor) -> torch.Tensor:
        """Weighted undirected graph of every interval.

        Parameters
        ----------
        nodes : torch.Tensor
            ``[N, C, hidden]``.

        Returns
        -------
        torch.Tensor
            ``[N, C, C]``: attention mixed with the cosine nearest-neighbour graph, pruned.
        """
        attention = self.query(nodes) @ self.key(nodes).mT / nodes.shape[-1] ** 0.5
        attention = attention.softmax(-1)
        attention = (attention + attention.mT) / 2
        unit = nodes / nodes.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        value, index = (unit @ unit.mT).topk(min(self.neighbours, nodes.shape[1]), dim=-1)
        cosine = torch.zeros_like(attention).scatter_(-1, index, value.to(attention.dtype))
        cosine = cosine.clamp(min=0)
        cosine = (cosine + cosine.mT) / 2
        eye = torch.eye(nodes.shape[1], device=nodes.device, dtype=cosine.dtype)
        cosine = cosine * (1 - eye) + eye
        mixed = self.residual_weight * cosine + (1 - self.residual_weight) * attention
        return mixed * (mixed > self.threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Class logits of every epoch.

        Parameters
        ----------
        x : torch.Tensor
            ``[..., C, samples]``.

        Returns
        -------
        torch.Tensor
            ``[..., n_classes]``.
        """
        lead, (channels, samples) = x.shape[:-2], x.shape[-2:]
        with torch.autocast(x.device.type, enabled=False):
            states = self.temporal(x.float().reshape(-1, samples, 1))
        states = states.unflatten(1, (-1, self.interval)).mean(2)
        states = states.unflatten(0, (-1, channels)).transpose(1, 2)
        epochs, intervals = states.shape[:2]
        nodes = states.flatten(0, 1)
        graph = self.graph(nodes)
        eye = torch.eye(channels, device=x.device, dtype=graph.dtype)
        graph = graph * (1 - eye) + eye
        messages = F.relu(nodes.unsqueeze(1) + self.edge(graph.unsqueeze(-1)))
        gathered = (messages * (graph != 0).unsqueeze(-1)).sum(2)
        nodes = self.dropout(F.leaky_relu(self.update(nodes + gathered)))
        pooled = nodes.view(epochs, intervals, channels, -1).mean(1).sum(1)
        return self.classifier(pooled).view(*lead, -1)
