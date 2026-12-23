"""Settings of ChronoLoc.

The defaults follow the paper (Section 4.6 and Supplementary Section S1.5) where it states a value. The values that
the paper does not state are marked "not stated in the paper" below and listed in the README. The classes are plain
containers, so an experiment can change a value without touching the code that uses it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Tuple, Union

import numpy as np

KMH = 1.0 / 3.6


@dataclass(frozen=True)
class WindowConfig:
    """Search window W and observation window O of one record (Section 3.1)."""

    t_before: float = 3600.0      # T^-: W starts this long before the reported time (s)
    t_after: float = 1800.0       # T^+: W ends this long after the reported time (s)
    x_upstream: float = 1500.0    # X^-: W starts this far upstream of the reported position (m)
    x_downstream: float = 1500.0  # X^+: W ends this far downstream of the reported position (m)
    t_extra: float = 10800.0      # T^q: O extends this much later than W (s)
    x_extra: float = 5000.0       # X^q: O extends this far upstream of W (m)
    cell_t: float = 10.0          # cell of W in time (s)
    cell_x: float = 25.0          # cell of W in position (m)

    @property
    def length(self) -> float:
        """X_O, the length of the observation window (m)."""
        return self.x_upstream + self.x_extra + self.x_downstream

    @property
    def duration(self) -> float:
        """Time span of the observation window (s)."""
        return self.t_before + self.t_after + self.t_extra


@dataclass(frozen=True)
class EncoderConfig:
    """Trajectory encoder and passage decoding (Sections 3.3, S1.2 and S1.5)."""

    v_scale: float = 30.0         # v_s (m/s)
    a_scale: float = 1.0          # a_s (m/s^2)
    unit_len: int = 8             # p_u, seconds per input unit
    width: int = 64               # d_h
    n_layers: int = 3             # N_g, global Transformer layers
    n_heads: int = 4              # N_h
    ff_width: int = 256           # feed-forward width of a global layer (not stated in the paper)
    local_span: int = 12          # p_loc, seconds to either side in the local attention
    dropout: float = 0.1
    dv_units: float = 3.0         # change of the unit mean speed that puts a unit into B_i (m/s)
    v_free: float = 60.0 * KMH    # free-flow threshold (m/s)
    v_slow: float = 20.0 * KMH    # low-speed threshold (m/s)
    v_return: float = 40.0 * KMH  # speed that ends a labeled passage (m/s)
    max_passages: int = 2         # M
    slow_search: float = 120.0    # the crossing point looks this far after the entry pick (s)
    speed_avg: float = 10.0       # T_v, averaging time of the two speeds (s)
    min_speed_diff: float = 3.0   # below this difference the pick is shifted by the median shift (m/s)
    sigma_min: float = 1.0        # lower bound of the time scale of a pick (s)
    min_candidate_weight: float = 1e-3  # a candidate that the series shows with less probability is dropped
                                        # (not stated in the paper)
    time_encoding_scale: float = 1.0    # scales of the two sinusoidal encodings (s, m; not stated in the paper)
    dist_encoding_scale: float = 10.0


@dataclass(frozen=True)
class DecoderConfig:
    """Shockwave decoding layer (Sections 3.4, S1.1, S1.3 and S1.5)."""

    step: float = 10.0            # Delta (s)
    length_step: float = 25.0     # Delta_L (m)
    # seven levels of the arrival state a_n (log factors of the historical flow) and five of the discharge state
    # d_n (shares of capacity); the paper states their numbers, not their values
    arrival_levels: Tuple[float, ...] = (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75)
    discharge_levels: Tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)
    lag_max: float = 900.0        # upper bound of the lag (s)
    duration_max: float = 7200.0  # upper bound of D (s)
    release_spacing: float = 60.0           # spacing of the grid of release times (s)
    release_refinement: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)  # multiples of b0_out / w around each exit pick
    n_sweeps: int = 3             # N_sw
    sigma_pos: float = 15.0       # positioning error of the probe data (m)
    min_ar_sd_ratio: float = 0.2  # lower bound of sigma_a as a share of the spacing of the arrival levels
                                  # (not stated in the paper)
    # starting values of the trained parameters (not stated in the paper)
    init_ar_coef: float = 0.95    # c_a
    init_ar_sd: float = 0.10      # sigma_a
    init_redraw: float = 0.02     # p_d
    init_miss: float = 0.10       # gamma
    init_other: float = 0.05      # epsilon_0
    init_scale_factor: float = 1.0  # lambda_sigma
    no_queue_rule: str = "posterior"  # "posterior": no queue if the posterior probability of that state exceeds
                                      # one half (Section S1.1); "max": if that state beats the best single queue
    memory_budget: float = 1.0e9  # bytes that the largest array of one batch of pairs may take


@dataclass(frozen=True)
class OutputConfig:
    """Intervals, recoverability decision and calibration (Sections 3.6 and S1.5)."""

    alpha: float = 0.1            # 1 - alpha is the nominal coverage
    precision_t: float = 300.0    # H^T (s)
    precision_x: float = 250.0    # H^X (m)


@dataclass(frozen=True)
class TrainingConfig:
    """Two-stage training (Sections 3.5 and S1.5)."""

    weight_decay: float = 0.01
    grad_clip: float = 1.0
    holdout_share: float = 0.15   # training crashes held out for early stopping
    # first stage
    lr_encoder: float = 1e-3
    batch_series: int = 64
    max_epochs_1: int = 60
    patience_1: int = 5
    # second stage
    lr_heads: float = 3e-4
    lr_decoder: float = 1e-2
    crashes_per_update: int = 8
    max_epochs_2: int = 20
    patience_2: int = 3
    vehicles_per_crash: int = 60
    crash_weight: float = 10.0    # lambda_cr
    crash_weight_grid: Tuple[float, ...] = (1.0, 3.0, 10.0, 30.0)


@dataclass(frozen=True)
class Config:
    window: WindowConfig = field(default_factory=WindowConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def check(self) -> None:
        w, d = self.window, self.decoder

        def multiple(value: float, unit: float) -> bool:
            return value / unit >= 1 - 1e-9 and abs(value / unit - round(value / unit)) < 1e-9

        if not multiple(w.cell_x, d.length_step):
            raise ValueError("cell_x must be a multiple of length_step")
        if not multiple(w.cell_t, d.step):
            raise ValueError("cell_t must be a multiple of the step")
        for name, value in (("t_before", w.t_before), ("t_after", w.t_after), ("t_extra", w.t_extra),
                            ("lag_max", d.lag_max)):
            if not multiple(value, d.step):
                raise ValueError(f"{name} must be a multiple of the step")
        if not multiple(w.t_before + w.t_after, w.cell_t):
            raise ValueError("the time span of the search window must be a multiple of cell_t")
        if w.t_extra < d.lag_max + d.release_spacing:
            raise ValueError("t_extra must cover the largest lag and one spacing of the release times")
        if d.no_queue_rule not in ("max", "posterior"):
            raise ValueError("no_queue_rule must be 'max' or 'posterior'")


@dataclass(frozen=True)
class Road:
    """Traffic parameters of one roadway (Section 3.4.1).

    ``flow`` is the historical flow in veh/s: a constant, or a function of the time in seconds. A function should be
    piecewise constant (for example one value per hour), as the layer builds one table of transitions for every
    distinct value. ``arrival_sd_factor`` multiplies sigma_a for this road; Section S1.3 uses a larger sigma_a on
    roads without flow detectors and does not state by how much.
    """

    u: float                                          # free-flow speed (m/s)
    w: float                                          # wave speed (m/s)
    kj: float                                         # jam density (veh/m)
    flow: Union[float, Callable[[np.ndarray], np.ndarray]]   # historical flow q_bar(t) (veh/s)
    arrival_sd_factor: float = 1.0

    @property
    def capacity(self) -> float:
        return self.kj * self.u * self.w / (self.u + self.w)

    def historical_flow(self, t):
        t = np.asarray(t, dtype=float)
        if callable(self.flow):
            return np.asarray(self.flow(t), dtype=float)
        return np.full(t.shape, float(self.flow))
