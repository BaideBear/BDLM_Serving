from copy import deepcopy
import unittest

from tools.llada_q8_width_comparison import compare, delta, summarize


class WidthComparison(unittest.TestCase):
    def setUp(self):
        self.tasks = [dict(index=i, task_id=str(i), seed=17000+i) for i in range(90)]
        base = {i: dict(task_id=str(i), seed=17000+i, correct=True, F=3, Q=17,
                        N=6, over=0, peak=8) for i in range(90)}
        self.arms = {k: deepcopy(base) for k in ("strict8", "opening16", "opening32")}

    def test_macro_and_pooled_are_different(self):
        a, b = self.arms["strict8"][0], self.arms["strict8"][1]
        b.update(F=9, N=9, Q=50)
        s = summarize([a, b])
        self.assertEqual(s["macro_TPF"], 1.5)
        self.assertAlmostEqual(s["TE"], 15/67)

    def test_pair_counts_and_native_writeback_above_opening_width(self):
        self.arms["strict8"][5]["correct"] = False
        self.arms["opening16"][5].update(F=2, Q=25, peak=17, over=9)
        r = compare(self.arms, self.tasks, "original30")
        pair = r["paired"]["opening16_minus_strict8"]
        self.assertEqual(pair["gains"], [5])
        self.assertEqual(pair["losses"], [])
        self.assertEqual(pair["delta"], {"N": 0, "F": -1, "Q": 8, "over": 9})
        self.assertEqual(pair["fewer_F"], 1)

    def test_missing_case_not_wrong_or_zero(self):
        del self.arms["opening16"][88]
        compare(self.arms, self.tasks, "original30")
        with self.assertRaisesRegex(ValueError, "missing 88"):
            compare(self.arms, self.tasks, "frozen90")

    def test_identity_and_cap(self):
        self.arms["opening16"][3]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "mismatch"):
            compare(self.arms, self.tasks, "original30")
        self.arms["opening16"][3]["seed"] -= 1
        self.arms["strict8"][0].update(peak=9, over=1)
        with self.assertRaisesRegex(ValueError, "invalid strict8"):
            compare(self.arms, self.tasks, "original30")
