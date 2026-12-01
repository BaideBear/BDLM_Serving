"""Protocol fixtures only. No weights, CPU model or synthetic TPF estimates."""
from contextlib import contextmanager
from copy import deepcopy

import pytest

from experiments.t2t.serving_slots.response90.online import (
    Journal, legal_offers, random_offer, run_mother)


def state(gate=False, tail=False):
    head = dict(M=2, U=0, D=1, valid=32)
    return dict(terminal=False, settled=True, head=head, tail=head.copy() if tail else None,
                open_legal=gate, tail_usable=tail, fingerprint="initial", irrevocable_non_special=4)


def test_eligibility_and_replay():
    assert legal_offers(state(), 32) == (4, 8, 16, 32)
    for s in (state(True), state(None, True)):
        assert legal_offers(s, 32)[-1] == 64
    with pytest.raises(ValueError, match="unresolved"):
        legal_offers(state(None), 32)
    assert legal_offers(dict(terminal=True), 32) == ()
    assert {random_offer(256, 17000, t) for t in range(128)} == {32, 64, 128, 256}


class Fixture:
    def __init__(self):
        self.dispatch = []

    @contextmanager
    def open_mother(self, task, path):
        yield {"ticks": 0, "branch": False}

    @contextmanager
    def fork_candidate(self, x):
        yield dict(deepcopy(x), branch=True)

    def advance_mother(self, x, path, offer):
        assert path == "native" and offer is None and not x["branch"]
        x["ticks"] += 1
        return {"decoder_f": 2}

    def snapshot(self, x):
        return state() | dict(terminal=self.finished(x), fingerprint=str(x["ticks"]))

    def step_many(self, actions, *, target_rows):
        assert target_rows == 512
        self.dispatch.append(tuple(q for _, q in actions))
        for x, _ in actions:
            assert x["branch"]
            x["ticks"] += 1
        return [dict(decoder_f=1, encoder_f=1, decoder_q=q, encoder_q=32, m2t=0, t2t=1)
                for _, q in actions]

    def finished(self, x):
        return x["ticks"] == (3 if x["branch"] else 2)

    def terminal_result(self, x):
        assert self.finished(x)
        return dict(final_non_special=9, reason="eos", score=0, output_sha256="fixture")

    def synchronize(self):
        pass


def test_atomic_group_and_completion(tmp_path):
    import json
    db = tmp_path/"shard.sqlite"
    journal, backend = Journal(db, {"manifest": "example"}), Fixture()
    kw = dict(model="llada21", task=dict(index=0, task_id="example", seed=42), path="native")
    run_mother(backend, journal, **kw)
    assert backend.dispatch == [(4, 8, 16, 32), (16,)*4]
    rows = journal.db.execute("select data from anchors").fetchall()
    assert len(rows) == 1  # no prefill/terminal anchors
    result = json.loads(rows[0][0])
    assert all(v["numerator"] == 5 and v["denominator"] == 4 for v in result["final"].values())
    run_mother(backend, journal, **kw)
    assert len(backend.dispatch) == 2
    with pytest.raises(ValueError, match="differs"):
        Journal(db, {"manifest": "another"})
    journal.close()
