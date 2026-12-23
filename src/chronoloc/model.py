"""ChronoLoc: trajectory encoder, shockwave decoding layer and output module in one object."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .cluster import ClusterResult, clusters, decode_cluster, observation_window
from .config import Config, Road
from .decoder import Decoded, GantryArrival, Observations, Record, ShockwaveDecoder
from .encoder import TrajectoryEncoder, encode
from .output import QuantityOutput, outputs
from .passages import VehicleCandidates, vehicle_candidates
from .priors import Estimates
from .queue_model import QueuePath
from .trajectory import Series


@dataclass
class Correction:
    """Result for one record before calibration."""

    record: Record
    time: QuantityOutput
    position: QuantityOutput
    p_no_queue: float
    queue: Optional[QueuePath]        # most probable queue kept for this record in its cluster (None alone)
    decoded: Decoded


class ChronoLoc:
    def __init__(self, cfg: Config = Config()):
        cfg.check()
        self.cfg = cfg
        self.encoder = TrajectoryEncoder(cfg.encoder)
        self.decoder = ShockwaveDecoder(cfg)

    # ------------------------------------------------------------------ parameters
    def n_parameters(self) -> Dict[str, int]:
        """Numbers of trained parameters of the encoder and of the decoding layer."""
        return {"encoder": self.encoder.n_parameters(),
                "decoding_layer": sum(p.numel() for p in self.decoder.parameters())}

    def state_dict(self):
        return {"encoder": self.encoder.state_dict(), "decoder": self.decoder.state_dict()}

    def load_state_dict(self, state) -> None:
        self.encoder.load_state_dict(state["encoder"])
        self.decoder.load_state_dict(state["decoder"])

    # ------------------------------------------------------------------ from series to observations
    def window_series(self, record: Record, series: Sequence[Series]) -> List[Series]:
        """Parts of the series that lie inside the observation window of the record."""
        t_a, t_b, x_a, x_b = observation_window(record, self.cfg)
        out = []
        for s in series:
            t = s.times
            ok = s.has & (t >= t_a) & (t <= t_b) & (s.x >= x_a) & (s.x <= x_b)
            idx = np.flatnonzero(ok)
            if idx.size >= 2:
                a, b = idx[0], idx[-1] + 1
                out.append(Series(s.vehicle, s.t0 + a, s.has[a:b].copy(), s.x[a:b].copy(), s.v[a:b].copy()))
        return out

    def observe(self, series: Sequence[Series], est: Estimates,
                fixed: Optional[Sequence[VehicleCandidates]] = None) -> Observations:
        """Run the encoder and the passage decoding; returns paths, candidates, weights and picks.

        The graph to the encoder is kept, so that the second training stage can update the task heads.
        """
        scores = encode(self.encoder, series) if series else []
        cands = []
        for i, (s, (xi, e_in, e_out)) in enumerate(zip(series, scores)):
            cands.append(vehicle_candidates(s, xi.double(), e_in.double(), e_out.double(), self.cfg.encoder,
                                            est.median_shift, None if fixed is None else fixed[i]))
        return Observations(list(series), cands)

    # ------------------------------------------------------------------ correction of records
    def correct(self, records: Sequence[Record], road: Road, series: Sequence[Sequence[Series]], est: Estimates,
                gantries: Optional[Sequence[Optional[GantryArrival]]] = None, max_pairs: Optional[int] = None) -> List[Correction]:
        """Correct the records of one roadway; ``series[i]`` holds the probe series of record i.

        Records whose observation windows overlap are decoded jointly. Returns one ``Correction`` per record, with
        the estimates, the intervals at the nominal level and the two decisions; ``calibration`` turns them into
        calibrated intervals.
        """
        self.encoder.eval()
        gantries = list(gantries) if gantries is not None else [None] * len(records)
        out: List[Optional[Correction]] = [None] * len(records)
        with torch.no_grad():
            obs = [self.observe(self.window_series(r, s), est) for r, s in zip(records, series)]
            for group in clusters(records, self.cfg):
                res: ClusterResult = decode_cluster(self.decoder, [records[i] for i in group], road,
                                                    [obs[i] for i in group], est, [gantries[i] for i in group],
                                                    max_pairs)
                for i, dec, queue in zip(group, res.decoded, res.queues):
                    time, position = outputs(dec.posterior, dec.prior, dec.grid.t_edges, dec.grid.x_edges,
                                             self.cfg.output)
                    out[i] = Correction(records[i], time, position, dec.p_no_queue, queue, dec)
        return out
