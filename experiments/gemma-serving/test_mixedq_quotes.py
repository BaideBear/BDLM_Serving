"""Check every quoted position against the frozen projection boundary, without a forward."""
import sys
from pathlib import Path

import unittest

from mixedq_quotes import B, FULL, head_snapshot, mud, opening_signal, quote_menu

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from test_gemma_combined_request import Canvas, Sampler, StrictRows, dynamic_state


class Boundary(Exception):
    pass


def sample_state(case):
    r = dynamic_state(B)
    r._no_accepted_eos = lambda head: case != "eos"
    if case != "cold":
        r.rows.initialized = FULL
        r.rows.accepted = frozenset(range(144))
        r.bank.live = list(range(r.origin, r.origin + B))
    if case == "writeback":
        r.rows.dirty = frozenset(range(100))
    if case in ("partial_verify", "verify"):
        r.rows.accepted = FULL
        if case == "partial_verify":
            r.cursor, r.sampler.phase = 249, "closing"
    if case == "park":
        r.tail = Canvas(1, StrictRows(48), Sampler())
    if case == "rebuild":
        r.ordinal, r.rebuild, r.bank.live = 1, True, []
    return r


def check_projection(case):
    req = sample_state(case)
    def no_spawn():
        raise AssertionError("quoting touched tail RNG")
    req._spawn = no_spawn
    before = (head_snapshot(req), mud(req), req.tail, req.cursor)
    menu = quote_menu(req, signal=case not in ("cold", "park", "rebuild"))
    assert (head_snapshot(req), mud(req), req.tail, req.cursor) == before
    assert (512 in [o.offer for o in menu]) == (case in ("warm", "writeback", "verify", "park"))
    if case == "partial_verify":
        assert all(len(o.positions) == 7 and not o.sample for o in menu)
    if case == "rebuild":
        assert [o.offer for o in menu] == [B]
    for quote in menu:
        r = sample_state(case)
        r._spawn = lambda: Canvas(1, StrictRows(48), Sampler())

        def capture(states, pos, sampled=(), *args):
            raise Boundary(tuple(pos), bool(sampled))

        r._apply = r._project = capture
        with unittest.TestCase().assertRaises(Boundary) as exc:
            r.step(quote.offer)
        assert exc.exception.args == (quote.positions, quote.sample)


class QuoteTests(unittest.TestCase):
    def test_fifo_uses_seven_physical_rows_for_partial_close(self):
        from importlib import import_module
        planner_input = import_module("experiments.gemma-serving.mixedq_fifo").planner_input
        r = sample_state("partial_verify")
        options = quote_menu(r, False)
        predicted, default = planner_input(options, mud(r), None)
        self.assertEqual(predicted, [default])
        self.assertEqual((default.offer, default.rows, default.gain), (B, 7, 0.))
        self.assertEqual(default.flags, next(q.flags for q in options if q.offer == B))

    def test_parity(self):
        for case in ("cold", "warm", "writeback", "eos", "verify", "partial_verify", "park", "rebuild"):
            with self.subTest(case=case):
                check_projection(case)

    def test_gate_counts_new_accepts_not_net_delta(self):
        r = sample_state("cold")
        r.rows.accepted = FULL - set(range(5))
        before = head_snapshot(r)
        r.rows.accepted = FULL - {4, 5, 6}
        assert opening_signal(before, r)
        r.ordinal += 1
        assert not opening_signal(before, r)


if __name__ == "__main__":
    unittest.main()
