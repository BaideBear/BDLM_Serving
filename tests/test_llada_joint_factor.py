import json
import unittest
from types import SimpleNamespace

from experiments.t2t.serving_slots.ordered_p.llada_joint_factor import (
    attach_identity,
    compare,
    expected_sampled,
    merge_block,
    summary,
    writeback_rows,
)

MASK = 156895


def block(start, dirty):
    return SimpleNamespace(start=start, dirty=frozenset(dirty))


class TestWritebackRows(unittest.TestCase):
    def test_fires_once_and_records_block(self):
        fired = set()
        b = block(32, [35, 33])
        self.assertEqual(writeback_rows(b, (), fired), (33, 35))
        self.assertIn(32, fired)
        self.assertEqual(writeback_rows(b, (), fired), ())

    def test_never_fires_when_control_already_sampled(self):
        fired = set()
        self.assertEqual(writeback_rows(block(32, [33]), (32,), fired), ())
        self.assertEqual(fired, set())

    def test_no_dirty_rows_does_not_mark_block(self):
        fired = set()
        self.assertEqual(writeback_rows(block(32, []), (), fired), ())
        self.assertEqual(fired, set())

    def test_merge_block_stays_sorted_and_is_identity_without_extra(self):
        self.assertEqual(merge_block((0, 1, 2), ()), (0, 1, 2))
        self.assertEqual(merge_block((), (5, 3)), (3, 5))
        self.assertEqual(merge_block((0, 2), (1, 3)), (0, 1, 2, 3))


class TestExpectedSampled(unittest.TestCase):
    def test_control_is_head_then_tail(self):
        got = expected_sampled(0, 32, list(range(32)), list(range(32, 64)),
                               list(range(32)), list(range(32, 64)), [], set(), False)
        self.assertEqual(got, list(range(64)))

    def test_tail_writeback_adds_sorted_once(self):
        fired = set()
        got = expected_sampled(0, 32, list(range(32)), list(range(32, 64)),
                               list(range(32)), [], set(range(32, 34)),
                               fired, True)
        self.assertEqual(got, list(range(34)))
        self.assertEqual(fired, {32})
        again = expected_sampled(0, 32, list(range(32)), list(range(32, 64)),
                                 list(range(32)), [], set(), fired, True)
        self.assertEqual(again, list(range(32)))

    def test_head_writeback_precedes_tail_rows(self):
        fired = set()
        got = expected_sampled(0, 32, list(range(32)), list(range(32, 64)),
                               [], list(range(32, 64)), {1, 5}, fired, True)
        self.assertEqual(got, [1, 5] + list(range(32, 64)))
        self.assertEqual(got, sorted(got))


def event(head_sampled, tail_sampled, dirty, updates):
    return dict(q=64, F=1, F_index=1, visible_kv=64, layer_physical_q=[64] * 20,
                expert_extra_calls=19, layer_kv_writes=[64] * 20,
                phase="dense_joint", rows=list(range(64)), masked_kv=[], head_start=0,
                head_rows=list(range(32)), tail_rows=list(range(32, 64)),
                cold=[], prefix=[], dirty_before=sorted(dirty), dirty_paid=sorted(dirty),
                sampled=list(head_sampled) + list(tail_sampled),
                updates=list(updates), retired=[], promoted=[], dirty_after=[],
                discarded_debt=[])


def case(trace):
    return {"case": dict(origin=0, input_sha256="x", output_ids=[1, 2, 3], trace=trace)}


class TestCompare(unittest.TestCase):
    def test_valid_resolved_edit(self):
        control = event(range(32), [], {32, 33}, [(5, MASK, 7)])
        treatment = event(range(34), [], {32, 33}, [(5, MASK, 7), (32, 11, 12)])
        got = compare(case([control]), case([treatment]), MASK)
        self.assertEqual(got["added"], [32, 33])
        self.assertEqual(got["edits"], [(32, 11, 12)])

    def test_unsorted_sampler_is_rejected(self):
        control = event(range(32), [], {32, 33}, [])
        treatment = event([0] + list(range(32, 34)) + list(range(1, 32)), [], {32, 33}, [])
        with self.assertRaises(RuntimeError):
            compare(case([control]), case([treatment]), MASK)

    def test_unpaid_row_is_rejected(self):
        control = event(range(32), [], {32}, [])
        treatment = event(range(34), [], {32}, [])
        with self.assertRaises(RuntimeError):
            compare(case([control]), case([treatment]), MASK)

    def test_new_mask_admission_is_rejected(self):
        control = event(range(32), [], {32, 33}, [])
        treatment = event(range(34), [], {32, 33}, [(32, MASK, 12)])
        with self.assertRaises(RuntimeError):
            compare(case([control]), case([treatment]), MASK)

    def test_identical_pair_returns_none(self):
        e = event(range(32), [], {32}, [])
        self.assertIsNone(compare(case([e]), case([e]), MASK))


class TestAttachIdentity(unittest.TestCase):
    def test_supplies_the_pairing_fields_compare_needs(self):
        control_event = event(range(32), [], {32, 33}, [])
        treatment_event = event(range(34), [], {32, 33}, [(32, 11, 12)])
        control = {"case": attach_identity(dict(output_ids=[1], trace=[control_event]), [5, 6, 7])}
        treatment = {"case": attach_identity(dict(output_ids=[1], trace=[treatment_event]), [5, 6, 7])}
        self.assertEqual(control["case"]["origin"], 3)
        self.assertIn("input_sha256", control["case"])
        self.assertEqual(compare(control, treatment, MASK)["added"], [32, 33])


def row(index, correct, n, f, q, fork=None, edits=0):
    ev = {"head_rows": list(range(32)), "tail_rows": list(range(32, 64))}
    arm = lambda: dict(correct=correct, N=n, F=f, Q=q, failure=None, trace=[ev])
    return dict(index=index, fork=(dict(added=[0] * (edits and 1), edits=[1] * edits)
                                   if fork else None),
                control=arm(), treatment=arm())


class TestSummary(unittest.TestCase):
    def test_cohorts_and_both_correct_gap(self):
        rows = [row(i, i < 65, 10, 2, 8, fork=(i % 2 == 0)) for i in range(90)]
        s = summary(rows)
        self.assertEqual(s["all90"]["both_correct"]["cases"], 65)
        self.assertEqual(s["all90"]["control_only"], 0)
        self.assertEqual(s["all90"]["treated_cases"], 45)
        self.assertAlmostEqual(s["all90"]["control"]["macro_TPF"], 5.0)
        self.assertAlmostEqual(s["all90"]["control"]["decoder_TE"], 10 / 8)


if __name__ == "__main__":
    unittest.main()
