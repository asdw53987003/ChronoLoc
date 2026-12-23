"""Passage decoding against the enumeration of all passage sequences of a short series."""
import itertools

import numpy as np
import pytest
import torch

from chronoloc.passages import (PassageTable, log_partition, most_probable_passages, passage_constraint,
                                passage_loss)

M = 2


def enumerate_sequences(xi, eta_in, eta_out):
    k = len(xi)
    passages = [(a, b) for a in range(k) for b in range(a + 1, k + 1)]

    def score(a, b):
        return xi[a:b].sum() + (eta_in[a] if a > 0 else 0.0) + (eta_out[b] if b < k else 0.0)

    seqs = [()]
    for m in range(1, M + 1):
        for combo in itertools.combinations(passages, m):
            if all(combo[i + 1][0] >= combo[i][1] + 1 for i in range(m - 1)):
                seqs.append(combo)
    return seqs, np.array([sum(score(a, b) for a, b in s) for s in seqs])


def random_scores(seed, k=9):
    rng = np.random.default_rng(seed)
    xi, eta_in, eta_out = rng.normal(0, 1, k), rng.normal(-1, 1, k), rng.normal(-1, 1, k)
    scored = rng.random(k) < 0.7                        # B_i
    eta_in[~scored] = -np.inf
    eta_out[~scored] = -np.inf
    return xi, eta_in, eta_out


@pytest.mark.parametrize("seed", range(6))
def test_normalizing_sum_and_most_probable_passages(seed):
    xi, eta_in, eta_out = random_scores(seed)
    seqs, scores = enumerate_sequences(xi, eta_in, eta_out)
    want = np.log(np.exp(scores).sum())
    t = lambda z: torch.tensor(z)
    chain = log_partition(t(xi)[None], t(eta_in)[None], t(eta_out)[None], torch.tensor([len(xi)]), M)
    table = PassageTable.build(t(xi), t(eta_in), t(eta_out))
    assert float(chain) == pytest.approx(want, abs=1e-9)
    assert float(table.log_partition(M)) == pytest.approx(want, abs=1e-9)
    assert tuple(most_probable_passages(xi, eta_in, eta_out, M)) == seqs[int(np.argmax(scores))]


@pytest.mark.parametrize("seed", range(6))
def test_candidate_weights_and_passage_probabilities(seed):
    xi, eta_in, eta_out = random_scores(seed)
    seqs, scores = enumerate_sequences(xi, eta_in, eta_out)
    prob = np.exp(scores - np.log(np.exp(scores).sum()))
    t = lambda z: torch.tensor(z)
    table = PassageTable.build(t(xi), t(eta_in), t(eta_out))
    cands = []
    for _ in range(M):
        nxt = table.best_passage(cands)
        if nxt is None:
            break
        cands.append(nxt)
    cands.sort()

    def assigned(p):
        best, most = -1, 0
        for j, (ca, cb) in enumerate(cands):
            shared = max(0, min(p[1], cb) - max(p[0], ca))
            if shared > most:
                best, most = j, shared
        return best

    want = np.zeros(1 << len(cands))
    in_seq = {}
    for s, pr in zip(seqs, prob):
        mask = 0
        for p in s:
            in_seq[p] = in_seq.get(p, 0.0) + pr
            if assigned(p) >= 0:
                mask |= 1 << assigned(p)
        want[mask] += pr
    got = torch.exp(table.set_weights(cands, M)).numpy()
    assert got.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(got, want, atol=1e-12)
    log_p = table.passage_probability(M)
    for i, a in enumerate(table.entries):
        for j, b in enumerate(table.exits):
            if a < b:
                assert float(torch.exp(log_p[i, j])) == pytest.approx(in_seq.get((a, b), 0.0), abs=1e-12)


def test_passage_loss_is_minus_log_probability_of_the_labeled_sequences():
    xi, eta_in, eta_out = random_scores(11)
    seqs, scores = enumerate_sequences(xi, eta_in, eta_out)
    t = lambda z: torch.tensor(z)
    table = PassageTable.build(t(xi), t(eta_in), t(eta_out))
    label = table.best_passage()
    masked = np.zeros(len(xi), dtype=bool)
    free_from = min(label[1] + 2, len(xi))
    masked[free_from:] = True                           # other passages are allowed only in these seconds
    cons = torch.tensor(passage_constraint(len(xi), [label], masked))[None]
    loss = passage_loss(t(xi)[None], t(eta_in)[None], t(eta_out)[None], torch.tensor([len(xi)]), cons, M)

    def allowed(s):
        if label not in s:
            return False
        return all(p == label or p[0] >= free_from for p in s)

    num = sum(np.exp(sc) for s, sc in zip(seqs, scores) if allowed(s))
    assert float(loss) == pytest.approx(-np.log(num / np.exp(scores).sum()), abs=1e-9)
    assert float(loss) >= 0.0
