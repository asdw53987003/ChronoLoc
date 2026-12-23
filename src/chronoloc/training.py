"""Two-stage training (Sections 3.5 and S1.5).

The first stage trains the encoder on labeled passages, Eq. (21). The second stage adds the posterior mass of the
cell that holds the verified time and position, Eq. (22), and updates the parameters of the decoding layer, the
three task heads and the last global layer.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .cluster import clusters, decode_cluster
from .config import Config, Road
from .decoder import Observations, Record, ShockwaveDecoder
from .encoder import Batch, TrajectoryEncoder
from .model import ChronoLoc
from .passages import VehicleCandidates, passage_constraint, passage_loss
from .priors import Estimates
from .queue_model import QueuePath
from .trajectory import Series


@dataclass
class LabeledSeries:
    series: Series
    passages: List[Tuple[int, int]]           # labeled passages (a, b)
    masked: np.ndarray                        # seconds of slowdowns with an unknown cause


@dataclass
class TrainingCrash:
    record: Record
    t_true: float
    x_true: float
    items: List[LabeledSeries]                # probe series inside the observation window with their labels
    road: Road
    fixed: Optional[List[VehicleCandidates]] = None       # candidates held fixed in the second stage
    pairs: Optional[Tuple[np.ndarray, np.ndarray]] = None  # evaluated pairs (x0, t_c), held fixed
    others: List[QueuePath] = field(default_factory=list)  # queues of the other records of the cluster


# --------------------------------------------------------------------------------------------- first stage
def _crop(item: LabeledSeries, rng: np.random.Generator) -> LabeledSeries:
    """Crop the start of a series at a random second before its first labeled passage or masked second.

    The elapsed time and distance then carry no information about the reported time and position.
    """
    s = item.series
    limit = min([a for a, _ in item.passages] + list(np.flatnonzero(item.masked)[:1]) + [s.n_seconds - 2])
    limit = max(int(limit) - 1, 0)
    if limit < 1:
        return item
    start = int(rng.integers(0, limit + 1))
    start = int(np.flatnonzero(s.has)[np.searchsorted(np.flatnonzero(s.has), start)])
    if start == 0 or start > limit:
        return item
    return LabeledSeries(s.crop(start), [(a - start, b - start) for a, b in item.passages], item.masked[start:])


def _length_buckets(lengths: Sequence[int], batch: int, rng: np.random.Generator, pool: int = 16) -> np.ndarray:
    """Random order in which the series of a batch have similar lengths, to limit the padding."""
    order = rng.permutation(len(lengths))
    chunks = [order[a:a + batch * pool] for a in range(0, len(order), batch * pool)]
    chunks = [c[np.argsort(np.asarray(lengths)[c], kind="stable")] for c in chunks]
    batches = [c[a:a + batch] for c in chunks for a in range(0, len(c), batch)]
    return np.concatenate([batches[i] for i in rng.permutation(len(batches))]) if batches else order


def _passage_batch_loss(encoder: TrajectoryEncoder, items: Sequence[LabeledSeries]) -> torch.Tensor:
    """Sum of L_pas over the series of a batch.

    Series with more than M labeled passages are left out, and so are series with a labeled entry or exit at a
    second that the entry and exit heads do not score.
    """
    m = encoder.cfg.max_passages
    items = [it for it in items if len(it.passages) <= m]
    if not items:
        return torch.zeros((), requires_grad=True)
    batch = Batch([it.series for it in items], encoder.cfg, next(encoder.parameters()).device)
    xi, eta_in, eta_out = encoder(batch)
    k = xi.shape[1]
    cons = np.full((len(items), k), 2, dtype=np.int64)
    for i, it in enumerate(items):
        cons[i, :it.series.n_seconds] = passage_constraint(it.series.n_seconds, it.passages, it.masked)
    loss = passage_loss(xi.double(), eta_in.double(), eta_out.double(), batch.lengths,
                        torch.as_tensor(cons, device=xi.device), m)
    scorable = loss.detach() < 1e20            # a labeled entry or exit outside the scored seconds has no score
    return torch.where(scorable, loss, torch.zeros_like(loss)).sum()


def passage_loss_mean(encoder: TrajectoryEncoder, items: Sequence[LabeledSeries], batch_size: int = 64) -> float:
    """Mean passage loss per series, without updating the encoder."""
    encoder.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        order = np.argsort([it.series.n_seconds for it in items])
        for a in range(0, len(items), batch_size):
            part = [items[i] for i in order[a:a + batch_size]]
            total += float(_passage_batch_loss(encoder, part))
            n += len(part)
    return total / max(n, 1)


def holdout_split(clusters: Sequence, share: float, rng: np.random.Generator) -> set:
    """Clusters held out for early stopping: a random share of the clusters of the training crashes, at least one."""
    unique = sorted(set(clusters), key=str)
    n = min(max(int(round(share * len(unique))), 1), len(unique))
    return {unique[i] for i in rng.choice(len(unique), size=n, replace=False)}


def train_encoder(encoder: TrajectoryEncoder, train: Sequence[LabeledSeries], holdout: Sequence[LabeledSeries],
                  cfg: Config, seed: int = 0, max_epochs: Optional[int] = None,
                  log: Optional[Callable[[str], None]] = None) -> List[float]:
    """First stage: AdamW with cosine decay on the passage loss, early stopping on the held-out crashes.

    Returns the held-out loss of every epoch; the encoder ends with the parameters of the best epoch.
    """
    tc = cfg.training
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    epochs = tc.max_epochs_1 if max_epochs is None else max_epochs
    opt = torch.optim.AdamW(encoder.parameters(), lr=tc.lr_encoder, weight_decay=tc.weight_decay)
    n_batches = max(int(math.ceil(len(train) / tc.batch_series)), 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * n_batches)
    best, best_state, since, history = math.inf, copy.deepcopy(encoder.state_dict()), 0, []
    for epoch in range(epochs):
        encoder.train()
        order = _length_buckets([it.series.n_seconds for it in train], tc.batch_series, rng)
        for a in range(0, len(train), tc.batch_series):
            part = [_crop(train[i], rng) for i in order[a:a + tc.batch_series]]
            loss = _passage_batch_loss(encoder, part) / len(part)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), tc.grad_clip)
            opt.step()
            sched.step()
        held = passage_loss_mean(encoder, holdout if len(holdout) else train, tc.batch_series)
        history.append(held)
        if log:
            log(f"stage 1, epoch {epoch + 1}: held-out passage loss {held:.4f}")
        if held < best - 1e-6:
            best, best_state, since = held, copy.deepcopy(encoder.state_dict()), 0
        else:
            since += 1
            if since >= tc.patience_1:
                break
    encoder.load_state_dict(best_state)
    return history


# --------------------------------------------------------------------------------------------- second stage
def verified_cell(grid, t_true: float, x_true: float) -> Optional[Tuple[int, int]]:
    """Cell of the search window that holds the verified time and position (None outside the window)."""
    it = int(np.floor((t_true - grid.t_edges[0]) / (grid.t_edges[1] - grid.t_edges[0])))
    ix = int(np.floor((x_true - grid.x_edges[0]) / (grid.x_edges[1] - grid.x_edges[0])))
    if 0 <= it < grid.n_t and 0 <= ix < grid.n_x:
        return it, ix
    return None


def crash_term(decoder: ShockwaveDecoder, crash: TrainingCrash, obs: Observations, est: Estimates,
               weight: float = 1.0, max_pairs: Optional[int] = None, backward: bool = True) -> Optional[float]:
    """-log P_g* of Eq. (22) for one crash; with ``backward`` its gradient times ``weight`` is accumulated.

    The recursion is differentiated in two passes, which keeps the memory of one batch of pairs only. The first
    pass computes log Gamma of every pair without a graph and the derivative of the loss with respect to it. The
    second pass repeats the recursion batch by batch with a graph and propagates these derivatives to the
    quantities shared by all pairs, from which one backward pass reaches the parameters.
    """
    prob = decoder.prepare(crash.record, crash.road, obs, est, crash.others)
    cell = verified_cell(prob.grid, crash.t_true, crash.x_true)
    if cell is None:
        return None
    site, t_rel = crash.pairs if crash.pairs is not None else decoder.release_times(prob)
    with torch.no_grad():
        log_gamma = decoder.all_pairs(prob, site, t_rel, "sum")
    leaf = log_gamma.clone().requires_grad_(True)
    log_post = decoder.assemble(prob, site, t_rel, leaf)[0]
    loss = -log_post[cell[0], cell[1]]
    if not backward:
        return float(loss.detach())
    loss.backward()
    coef = leaf.grad
    shared = {k: v.detach().requires_grad_(True) for k, v in prob.shared.items()}
    if max_pairs is None:
        max_pairs = decoder.pairs_per_batch(prob.grid, "sum", graph_steps=prob.grid.n_steps)
    order = np.argsort(t_rel, kind="stable")
    for a in range(0, site.size, max_pairs):
        idx = order[a:a + max_pairs]
        c = coef[torch.as_tensor(idx)]
        if float(c.abs().sum()) == 0.0:
            continue
        part = decoder.recursion(prob, site[idx], t_rel[idx], "sum", shared)
        (weight * (c * part).sum()).backward()
    keys = [k for k in shared if shared[k].grad is not None and prob.shared[k].requires_grad]
    if keys:
        torch.autograd.backward([prob.shared[k] for k in keys], [shared[k].grad for k in keys])
    return float(loss.detach())


def fix_candidates(model: ChronoLoc, crashes: Sequence[TrainingCrash], est: Estimates) -> None:
    """Candidates and evaluated pairs of every crash, computed once and held fixed in the second stage."""
    model.encoder.eval()
    with torch.no_grad():
        for c in crashes:
            obs = model.observe([it.series for it in c.items], est)
            c.fixed = [VehicleCandidates(v.candidates, v.log_weights.detach()) for v in obs.candidates]
            prob = model.decoder.prepare(c.record, c.road, obs, est)
            c.pairs = model.decoder.release_times(prob)


def update_other_queues(model: ChronoLoc, crashes: Sequence[TrainingCrash], est: Estimates) -> None:
    """Most probable queues of the other records of every cluster, from the current parameters."""
    model.encoder.eval()
    by_route: Dict[object, List[int]] = {}
    for i, c in enumerate(crashes):
        by_route.setdefault(c.record.route, []).append(i)
    with torch.no_grad():
        for idx in by_route.values():
            recs = [crashes[i].record for i in idx]
            for group in clusters(recs, model.cfg):
                members = [idx[g] for g in group]
                if len(members) < 2:
                    crashes[members[0]].others = []
                    continue
                obs = [model.observe([it.series for it in crashes[i].items], est, crashes[i].fixed) for i in members]
                res = decode_cluster(model.decoder, [crashes[i].record for i in members], crashes[members[0]].road,
                                     obs, est, queues_only=True)
                for j, i in enumerate(members):
                    crashes[i].others = [q for k, q in enumerate(res.queues) if k != j and q is not None]


def holdout_log_posterior(model: ChronoLoc, crashes: Sequence[TrainingCrash], est: Estimates) -> float:
    """Mean log posterior mass of the verified cells of the held-out crashes."""
    model.encoder.eval()
    vals = []
    with torch.no_grad():
        for c in crashes:
            obs = model.observe([it.series for it in c.items], est, c.fixed)
            loss = crash_term(model.decoder, c, obs, est, backward=False)
            if loss is not None:
                vals.append(-loss)
    return float(np.mean(vals)) if vals else float("nan")


def train_second_stage(model: ChronoLoc, train: Sequence[TrainingCrash], holdout: Sequence[TrainingCrash],
                       est: Estimates, seed: int = 0, crash_weight: Optional[float] = None,
                       max_epochs: Optional[int] = None, log: Optional[Callable[[str], None]] = None) -> List[float]:
    """Second stage of Section 3.5.

    Each step draws a fixed number of the probe vehicles of a crash; the parameters are updated after every
    ``crashes_per_update`` crashes; training stops when the log posterior of the verified values on the held-out
    crashes has not improved for ``patience_2`` epochs. The model keeps the parameters with the highest value, which
    are those it had before the stage if no epoch improves on them. Returns the value before the stage, followed by
    the value after every epoch.
    """
    tc = model.cfg.training
    weight = tc.crash_weight if crash_weight is None else crash_weight
    epochs = tc.max_epochs_2 if max_epochs is None else max_epochs
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    enc_params = model.encoder.second_stage_parameters()
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    for p in enc_params:
        p.requires_grad_(True)
    dec_params = list(model.decoder.parameters())
    opt = torch.optim.AdamW([{"params": enc_params, "lr": tc.lr_heads, "weight_decay": tc.weight_decay},
                             {"params": dec_params, "lr": tc.lr_decoder, "weight_decay": 0.0}])
    fix_candidates(model, list(train) + list(holdout), est)
    held_set = holdout if len(holdout) else train
    update_other_queues(model, list(train) + list(holdout), est)
    best, since = holdout_log_posterior(model, held_set, est), 0
    history = [best]
    best_state = copy.deepcopy(model.state_dict())
    if log:
        log(f"stage 2, before: held-out log posterior of the verified cells {best:.4f}")
    for epoch in range(epochs):
        if epoch:
            update_other_queues(model, list(train) + list(holdout), est)
        model.encoder.train()
        opt.zero_grad()
        pending = 0
        for i in rng.permutation(len(train)):
            c = train[i]
            n = len(c.items)
            keep = np.sort(rng.choice(n, tc.vehicles_per_crash, replace=False)) if n > tc.vehicles_per_crash \
                else np.arange(n)
            items = [c.items[k] for k in keep]
            if not items:
                continue
            obs = model.observe([it.series for it in items], est, [c.fixed[k] for k in keep])
            sub = TrainingCrash(c.record, c.t_true, c.x_true, items, c.road, None, c.pairs, c.others)
            crash_term(model.decoder, sub, obs, est, weight)
            _passage_batch_loss(model.encoder, items).backward()
            pending += 1
            if pending == tc.crashes_per_update:
                torch.nn.utils.clip_grad_norm_(enc_params + dec_params, tc.grad_clip)
                opt.step()
                opt.zero_grad()
                pending = 0
        if pending:
            torch.nn.utils.clip_grad_norm_(enc_params + dec_params, tc.grad_clip)
            opt.step()
            opt.zero_grad()
        held = holdout_log_posterior(model, held_set, est)
        history.append(held)
        if log:
            log(f"stage 2, epoch {epoch + 1}: held-out log posterior of the verified cells {held:.4f}")
        if held > best + 1e-6:
            best, best_state, since = held, copy.deepcopy(model.state_dict()), 0
        else:
            since += 1
            if since >= tc.patience_2:
                break
    model.load_state_dict(best_state)
    for p in model.encoder.parameters():
        p.requires_grad_(True)
    return history


def select_crash_weight(model: ChronoLoc, train, holdout, est, seed: int = 0, max_epochs: Optional[int] = None,
                        log: Optional[Callable[[str], None]] = None) -> float:
    """Choose lambda_cr from the grid by the held-out log posterior of the verified values.

    Every value starts from the parameters that the model has when this function is called; the model ends with the
    parameters of the best value. Of two values with the same result, the smaller one is kept.
    """
    start = copy.deepcopy(model.state_dict())
    best, best_weight, best_state = -math.inf, None, start
    for weight in model.cfg.training.crash_weight_grid:
        model.load_state_dict(copy.deepcopy(start))
        history = train_second_stage(model, train, holdout, est, seed, weight, max_epochs, log)
        score = max(history)
        if score > best:
            best, best_weight, best_state = score, weight, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return float(best_weight)
