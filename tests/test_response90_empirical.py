from collections import Counter, defaultdict
import unittest

from tools.response90_empirical import record, reduce_group, stage


def bill(n, f=1, enc=0):
    return dict(dN=n, decoder_f=f, encoder_f=enc, decoder_q=32, m2t=0, t2t=0)


class EmpiricalTest(unittest.TestCase):
    def test_equal_question_weight_and_paired_change(self):
        a = defaultdict(lambda: defaultdict(Counter))
        for i in (0, 0, 0):
            record(a, i, {32: bill(4), 64: bill(4, 1, 1)})
        record(a, 1, {32: bill(0), 64: bill(2)})
        lo, hi = reduce_group(a)
        self.assertEqual((lo["question_mean"], lo["anchor_mean"]), (2, 3))
        self.assertEqual((hi["question_mean"], hi["anchor_mean"]), (2, 2))
        self.assertEqual((hi["up"], hi["tie"], hi["down"]), (1, 0, 3))
        self.assertEqual((hi["questions"], hi["anchors"], hi["forwards"]), (2, 4, 7))

    def test_gate_geometry_and_states(self):
        head = dict(start=0, M=64, U=0, D=0, valid=256)
        r = dict(state=dict(head=head, tail=None), offers=[32, 64, 128, 256])
        self.assertEqual(stage("gemma", r, None), ("head_only", "tail"))
        r["offers"].append(512)
        self.assertEqual(stage("gemma", r, None), ("can_open", "tail"))
        r["state"]["tail"] = head
        self.assertEqual(stage("gemma", r, None), ("resident", "tail"))
        head.update(M=65)
        self.assertEqual(stage("gemma", r, None)[1], "rolling")
        head.update(U=1)
        self.assertEqual(stage("gemma", r, None)[1], "unbuilt")
        head.update(M=0)
        r["offers"].pop()
        self.assertEqual(stage("gemma", r, None), ("parked", "no_masks"))

    def test_absent_2b_is_not_a_zero_or_a_comparison(self):
        a = defaultdict(lambda: defaultdict(Counter))
        record(a, 0, {32: bill(0)})
        self.assertEqual([x["q"] for x in reduce_group(a)], [32])
        record(a, 1, {32: bill(1), 64: bill(0)})
        with self.assertRaisesRegex(ValueError, "unpaired"):
            reduce_group(a)
