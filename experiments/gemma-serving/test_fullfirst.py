from collections import Counter
from types import SimpleNamespace
import unittest

from .mixedq_fifo import first_block_menu, check_first_parts
from .mixedq_quotes import B, Projection


class FirstPhysicalForward(unittest.TestCase):
    def setUp(self):
        self.req = SimpleNamespace(origin=122, ordinal=0)
        self.small, self.full, self.joint = tuple(
            Projection(q, tuple(range(122, 122+q)), True, 0) for q in (32, B, 2*B))

    def test_cold_head_and_promotion(self):
        self.assertEqual(first_block_menu((self.small, self.full), self.req, set()), (self.full,))
        self.req.ordinal = 1
        small = Projection(32, tuple(range(378,410)), True, 0)
        full = Projection(B, tuple(range(378,634)), True, 0)
        self.assertEqual(first_block_menu((small,full), self.req, {0}), (full,))
        self.assertEqual(first_block_menu((small,full), self.req, {0,1}), (small,full))

    def test_joint_admission_must_sample(self):
        close = Projection(2*B,self.joint.positions,False,0)
        self.assertEqual(first_block_menu((self.full,close),self.req,{0}), (self.full,))
        self.assertIn(self.joint,first_block_menu((self.full,self.joint),self.req,{0}))

    def test_verify_actual_positions_and_only_bill_once(self):
        lane, ledger = SimpleNamespace(visited={0}), Counter()
        part = dict(ordinal=1, rows=list(range(B)), sampled=[0], admitted=[])
        with self.assertRaises(RuntimeError):
            check_first_parts(lane,dict(parts=[part]),ledger)
        self.assertEqual(lane.visited,{0})
        part.update(sampled=list(range(B)),admitted=[7,9])
        for _ in range(2):
            check_first_parts(lane,dict(parts=[part]),ledger)
        self.assertEqual((ledger["first_rows"],ledger["first_blocks"],ledger["first_m2t"]),(B,1,2))
