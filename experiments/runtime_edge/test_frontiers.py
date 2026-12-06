import copy
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from experiments.soft_headroom10 import overlay


class Lookup:
    def __init__(self):
        self.n = 8
        self.db = SimpleNamespace(config={"runtime_row_limit": 192})
        self.row_target = 64

    def lookup(self, rows, flags):
        return dict(status="exact" if rows % 9 else "unsupported", context="prompt32",
                    phase="head" if rows % 17 else "tail", time_ms=10+rows/128)

    def edge_runtime_lookup(self, rows):
        return self.lookup(rows, 0)


class FrontierParity(unittest.TestCase):
    def test_exact_decisions_across_many_rounds(self):
        rng = random.Random(20261206)
        controls = [Lookup(), Lookup()]
        for _ in range(250):
            menus, traces = [], []
            for rid in range(8):
                menu = [SimpleNamespace(offer=q, gain=rng.choice([0., 0., .5, 1., 2.]),
                                        rows=rng.randint(1,q), flags=rng.randrange(4)) for q in (4,8,16,32,64)]
                rng.shuffle(menu)
                a = rng.choice(menu)
                menus.append(menu)
                traces.append(dict(rid=rid, offer=a.offer, quoted_rows=a.rows, predicted_m2t=a.gain))
            original = dict(fallback_reason=None, predicted_iter=controls[0].lookup(
                sum(t["quoted_rows"] for t in traces), 0))
            outputs = []
            for fast, policy in enumerate(controls):
                rc, tr = copy.deepcopy(original), copy.deepcopy(traces)
                with patch.object(overlay, "REUSE_FRONTIER", fast), patch.object(overlay, "MODE", "include_zero"), \
                        patch("experiments.fixed_batch_interp.curve.slice_for", return_value=((), (), .1)):
                    overlay.apply(policy, tr, rc, menus)
                outputs.append((rc, tr, dict(getattr(policy, "_hr_last", {}))))
            self.assertEqual(outputs[0], outputs[1])
