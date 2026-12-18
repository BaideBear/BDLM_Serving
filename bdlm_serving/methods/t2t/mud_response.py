"""The response atlas M/U/D estimator, shared by its report and the online probe."""
from functools import lru_cache

import numpy as np


def question_prior(qs, targets):
    uniq, inv = np.unique(qs, return_inverse=True)
    if not len(uniq):
        return None
    means = np.vstack([np.bincount(inv, weights=col)/np.bincount(inv)
                       for col in targets.T]).T
    return means.mean(axis=0), len(uniq)


def nearest(qs, x, v):
    distances = np.abs(x-v).sum(axis=1)
    eligible = np.flatnonzero(distances <= .5)
    order = eligible[np.argsort(distances[eligible], kind="stable")]
    _, first = np.unique(qs[order], return_index=True)
    take = order[np.sort(first)[:24]]
    w = np.exp(-distances[take]/.125)
    return take, w


def shrink(local, parent, weights):
    effective = weights.sum()**2/(weights@weights)
    alpha = effective/(effective+8)
    return alpha*np.average(local, axis=0, weights=weights)+(1-alpha)*parent, effective


class MUDResponse:
    """Fit the published M2T/F estimator from the checked atlas numeric export."""

    def __init__(self, data, *, model, index_sha256):
        B = {"llada20": 32, "llada21": 32, "gemma": 256, "sdar": 32}[model]
        if (data["model"], data["B"], data["index_sha256"]) != (model, B, index_sha256):
            raise ValueError("response corpus identity mismatch")
        self.B = B
        self.offers = (B//8, B//4, B//2, B, 2*B)
        rows = [[] for _ in self.offers]
        for question, _path, _dataset, name, _end, states in data["paths"]:
            if name not in ("frozen90", "extension90"):
                continue
            for state in states:
                _, *mud = state[2]
                arms = state[7]
                base = arms[3][0]
                for j, (m2t, decoder, encoder, *_other) in enumerate(arms):
                    rows[j].append((question, mud, (base, m2t-base, decoder+encoder)))
        self.models = {}
        for offer, records in zip(self.offers, rows):
            if records:
                questions, coords, targets = map(np.asarray, zip(*records))
                parent, count = question_prior(questions, targets)
                self.models[offer] = questions, coords/B, targets, parent, count
        if not all(q in self.models for q in self.offers[:-1]):
            raise ValueError("response corpus is missing ordinary budgets")
        self.estimate = lru_cache(maxsize=8192)(self._estimate)

    def _estimate(self, m, u, d, offer):
        if not 0 <= m <= self.B or min(u, d) < 0 or u+d > self.B:
            raise ValueError("invalid head-block state")
        model = self.models.get(offer)
        if model is None:
            return None
        questions, coords, targets, parent, count = model
        take, weights = nearest(questions, coords, np.asarray((m, u, d))/self.B)
        out, effective = shrink(targets[take], parent, weights) if len(take) else (parent, 0.)
        return dict(m2t=max(0., float(out[0]+out[1])), forwards=float(out[2]),
                    near=len(take), effective=float(effective), pool_questions=count)
