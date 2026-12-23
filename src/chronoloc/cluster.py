"""Several crash records in one window (Section S1.1): clusters and their joint decoding by sweeps."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
import torch

from .config import Config, Road
from .decoder import Decoded, GantryArrival, Grid, Observations, Record, ShockwaveDecoder, build_geometry
from .priors import Estimates
from .queue_model import QueuePath


def observation_window(record: Record, cfg: Config):
    """(t_from, t_to, x_from, x_to) of the observation window O of a record."""
    w = cfg.window
    return (record.t_rep - w.t_before, record.t_rep + w.t_after + w.t_extra,
            record.x_rep - w.x_upstream - w.x_extra, record.x_rep + w.x_downstream)


def clusters(records: Sequence[Record], cfg: Config) -> List[List[int]]:
    """Records on the same roadway are linked when their observation windows overlap; linked records form a cluster."""
    n = len(records)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    win = [observation_window(r, cfg) for r in records]
    for i in range(n):
        for j in range(i + 1, n):
            if records[i].route != records[j].route:
                continue
            a, b = win[i], win[j]
            if a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


@dataclass
class ClusterResult:
    decoded: List[Decoded]
    queues: List[Optional[QueuePath]]
    sweeps: int                      # sweeps that were run
    settled: bool                    # the queues stayed unchanged in the last sweep


def decode_cluster(decoder: ShockwaveDecoder, records: Sequence[Record], road: Road,
                   observations: Sequence[Observations], est: Estimates,
                   gantries: Optional[Sequence[Optional[GantryArrival]]] = None, max_pairs: Optional[int] = None,
                   queues_only: bool = False) -> ClusterResult:
    """Decode the records of one cluster jointly.

    Starting without queues for the other records, every sweep runs Algorithm 1 with maxima for each record in the
    order of the reported times, with the queues of the other records fixed, and keeps its most probable queue. The
    sweeps stop when the queues stay unchanged or after ``n_sweeps`` sweeps. The posterior of each record is then
    computed once with the other queues fixed.
    """
    n = len(records)
    gantries = list(gantries) if gantries is not None else [None] * n
    geos = [build_geometry(observations[i].series, Grid(records[i], decoder.cfg, road)) for i in range(n)]
    queues: List[Optional[QueuePath]] = [None] * n
    sweeps, settled = 0, True
    if n > 1:
        order = np.argsort([r.t_rep for r in records], kind="stable")
        settled = False
        for sweeps in range(1, decoder.cfg.decoder.n_sweeps + 1):
            changed = False
            for i in order:
                others = [queues[j] for j in range(n) if j != i and queues[j] is not None]
                new = decoder.most_probable_queue(records[i], road, observations[i], est, others, gantries[i],
                                                  max_pairs, geos[i])
                same = (new is None and queues[i] is None) or (new is not None and new.same_as(queues[i]))
                changed |= not same
                queues[i] = new
            if not changed:
                settled = True
                break
    if queues_only:
        return ClusterResult([], queues, sweeps, settled)
    decoded = []
    with torch.no_grad():
        for i in range(n):
            others = [queues[j] for j in range(n) if j != i and queues[j] is not None]
            decoded.append(decoder.decode(records[i], road, observations[i], est, others, gantries[i], max_pairs,
                                          geos[i]))
    return ClusterResult(decoded, queues, sweeps, settled)
