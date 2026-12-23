"""Evidence of one vehicle (Sections 3.4.2, S1.1 and A.3)."""
from __future__ import annotations

from itertools import combinations
from typing import List, Sequence

import torch


def subsets(n: int):
    """All sets of {0, ..., n - 1} as (bit mask, members)."""
    for size in range(n + 1):
        for members in combinations(range(n), size):
            yield sum(1 << j for j in members), members


def other_cause(eps0: torch.Tensor, max_passages: int) -> torch.Tensor:
    """e_rho, rho = 0, ..., M: probability of rho passages of another cause, proportional to eps0 ** rho."""
    powers = eps0 ** torch.arange(max_passages + 1, dtype=eps0.dtype, device=eps0.device)
    return powers / powers.sum()


def likelihood_weights(log_pi: torch.Tensor, share: torch.Tensor, n_cand: int) -> torch.Tensor:
    """omega^J = pi^J / pi_bar_|J| for every set J, by bit mask."""
    size = torch.tensor([bin(s).count("1") for s in range(1 << n_cand)], device=log_pi.device)
    return torch.exp(log_pi) / share[size]


def matching_sums(f: Sequence[Sequence[torch.Tensor]], cands: Sequence[int], queues: Sequence[int], one):
    """Sum over the order-preserving matchings with k pairs of the product of the match terms, for every k."""
    out = [one]
    for k in range(1, min(len(cands), len(queues)) + 1):
        total = None
        for cs in combinations(cands, k):
            for qs in combinations(queues, k):
                prod = one
                for c, q in zip(cs, qs):
                    prod = prod * f[c][q]
                total = prod if total is None else total + prod
        out.append(total)
    return out


def series_likelihood(omega, e, gamma, f, n_cand: int, n_queues: int):
    """l_i(Q) of Eq. (S.1); with n_queues = 0 it is l0 of Eq. (12)."""
    one = omega.new_ones(())
    total = omega.new_zeros(())
    queues = list(range(n_queues))
    for mask, members in subsets(n_cand):
        sums = matching_sums(f, members, queues, one)
        for k, g in enumerate(sums):
            total = total + omega[mask] * g * gamma ** (n_queues - k) * (1 - gamma) ** k * e[len(members) - k]
    return total


def place_weights(omega, e, gamma, f, n_cand: int, n_queues: int) -> List[List[torch.Tensor]]:
    """Weights of Eq. (S.3) for every place of the decoded queue among the other queues.

    ``out[place][j]`` multiplies the match term of candidate j with the decoded queue when ``place`` of the other
    queues lie before it on the path. With n_queues = 0 the single place gives the weights of Eq. (12).
    """
    one = omega.new_ones(())
    out = []
    for place in range(n_queues + 1):
        before, after = list(range(place)), list(range(place, n_queues))
        row = []
        for j in range(n_cand):
            total = omega.new_zeros(())
            for mask, members in subsets(n_cand):
                if j not in members:
                    continue
                left = matching_sums(f, [c for c in members if c < j], before, one)
                right = matching_sums(f, [c for c in members if c > j], after, one)
                for k1, g1 in enumerate(left):
                    for k2, g2 in enumerate(right):
                        k = k1 + k2
                        total = total + (omega[mask] * g1 * g2 * gamma ** (n_queues - k) * (1 - gamma) ** k
                                         * e[len(members) - 1 - k])
            row.append(total)
        out.append(row)
    return out


def pick_scale(spread, gap: float, factor, sigma_min: float):
    """Error scale of a pick time (Section A.3): max{sigma_min, gap / 2, lambda_sigma * spread}."""
    floor = spread.new_tensor(max(sigma_min, 0.5 * gap))
    return torch.maximum(floor, factor * spread)


def entry_term(dist, v_in, sigma_in, s_back, sigma_pos: float):
    """phi_in of Eq. (15); ``dist`` is the distance of the crossing point from the back at the same time."""
    scale = sigma_pos + torch.clamp(v_in + s_back, min=0.0) * sigma_in
    norm = sigma_pos + v_in * sigma_in
    return torch.exp(-dist.abs() / scale) / (2.0 * norm)


def exit_term(dist, v_out, sigma_out, since_release, w: float, sigma_pos: float):
    """phi_out of Eq. (15); ``dist`` is the distance of the exit pick from the front at the pick time."""
    norm = sigma_pos + v_out * sigma_out
    scale = norm + w * torch.minimum(sigma_out, torch.clamp(since_release, min=0.0))
    return torch.exp(-dist.abs() / scale) / (2.0 * norm)
