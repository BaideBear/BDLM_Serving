from types import SimpleNamespace
import unittest

from experiments.fixed_batch_edge import edge


class DB:
    def __init__(self):
        self._cells = {("prompt32", "head"): {
            16: {q: {"iter": {"p50_ms": 12+.05*q}} for q in (64, 72, 80, 88)},
            32: {q: {"iter": {"p50_ms": 30+.12*q}} for q in (128, 136, 144, 152)}}}
        self._blocked = {}
        self.config = {"runtime_row_limit": 256}


class BoundaryTest(unittest.TestCase):
    def test_interpolation_and_two_edges(self):
        db = DB()
        for q, status in [(60, "edge_low"), (64, "exact"), (75, "interp_S"), (96, "edge_high")]:
            r = edge.lookup(db, 16, q)
            self.assertEqual(r["status"], status)
            self.assertAlmostEqual(r["time_ms"], 12+.05*q)
            self.assertTrue(all(n == 16 for n, _ in r["anchors"]))

    def test_hard_limits_and_absent_slice(self):
        db = DB()
        for n, q in [(16, 15), (16, 257), (17, 80)]:
            self.assertIsNone(edge.lookup(db, n, q)["time_ms"])
        db = DB()
        db._blocked = {("prompt32", "head"): {(16, 62)}}
        self.assertIsNone(edge.lookup(db, 16, 60)["time_ms"])

    def test_no_clock_respects_mandatory_and_cap(self):
        def a(rows, gain):
            return SimpleNamespace(rows=rows, gain=gain, offer=rows)
        menus = [[a(1, 0)], [a(4, 1), a(8, 3)], [a(4, 1), a(8, 9)]]
        self.assertEqual([v.rows for v in edge.no_clock(menus, 13)], [1, 4, 8])
