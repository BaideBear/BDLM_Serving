import unittest

from experiments.t2t.serving_slots.ordered_p.llada_q32_post_edit import (
    audit_compact,
    compare,
    dirty_edit_trigger,
    is_dirty_edit,
    summarize,
)

MASK = 156895


def trigger(**kw):
    base = dict(sampled=(), masks=frozenset(), stopping=False, rows=(0, 2),
                dirty={0, 2}, fired=None, head_start=0, q=32)
    base.update(kw)
    return dirty_edit_trigger(**base)


class TestTrigger(unittest.TestCase):
    def test_only_partial_mask_free_dirty_writeback_once(self):
        self.assertTrue(trigger())
        self.assertFalse(trigger(sampled=(0,)))
        self.assertFalse(trigger(masks=frozenset({5})))
        self.assertFalse(trigger(stopping=True))
        self.assertFalse(trigger(rows=()))
        self.assertFalse(trigger(fired=0))
        self.assertFalse(trigger(dirty=set(range(32))))  # full debt offer
        self.assertFalse(trigger(rows=(0, 9)))

    def test_is_dirty_edit_requires_same_rows(self):
        self.assertTrue(is_dirty_edit(dict(head_mask_count=0, sampled=[0, 2], rows=[0, 2])))
        self.assertFalse(is_dirty_edit(dict(head_mask_count=1, sampled=[0, 2], rows=[0, 2])))
        self.assertFalse(is_dirty_edit(dict(head_mask_count=0, sampled=[], rows=[0, 2])))


def events(edit):
    e1 = dict(phase="ordinary", q=32, F=1, rows=list(range(32)), sampled=list(range(32)),
              actual_q=32, layer_physical_q=[32] * 20, visible_kv=32, offer=32, tick=0,
              dirty_before=[], dirty=[], cold=[], mask=[], prefix=[],
              admitted=[0, 1], edited=[], revoked=[], written_absolute=[0, 1],
              dirty_after=[0, 1])
    e2 = dict(phase="ordinary", q=2, F=1, rows=[0, 1], sampled=([0, 1] if edit else []),
              actual_q=2, layer_physical_q=[2] * 20, visible_kv=32, offer=32, tick=1,
              dirty_before=[0, 1], dirty=[0, 1], cold=[], mask=[], prefix=[],
              admitted=[], edited=([0] if edit else []), revoked=[],
              written_absolute=([0] if edit else []), dirty_after=([0] if edit else []))
    o1 = dict(head_mask_count=32, sampled=list(range(32)), rows=list(range(32)),
              paid_dirty=[], head_start=0)
    o2 = dict(head_mask_count=0, sampled=([0, 1] if edit else []), rows=[0, 1],
              paid_dirty=[0, 1], head_start=0)
    return dict(F=2, Q=34, trace=[e1, e2], ordinary=[o1, o2], output_ids=[7, 8], failure=None)


class TestAudit(unittest.TestCase):
    def test_control_and_treatment(self):
        c = audit_compact(events(False), "control", MASK)
        t = audit_compact(events(True), "treatment", MASK)
        self.assertEqual(c["heads"], 0)
        self.assertEqual(t["heads"], 1)
        self.assertEqual(t["total_edits"], 1)

    def test_control_may_not_sample_the_drain(self):
        with self.assertRaises(RuntimeError):
            audit_compact(events(True), "control", MASK)

    def test_factor_must_not_add_rows(self):
        e = events(True)
        e["trace"][1]["rows"] = [0, 1, 9]
        e["trace"][1]["sampled"] = [0, 1, 9]
        e["trace"][1]["q"] = e["trace"][1]["actual_q"] = 3
        e["trace"][1]["layer_physical_q"] = [3] * 20
        e["ordinary"][1]["rows"] = [0, 1, 9]
        with self.assertRaises(RuntimeError):
            audit_compact(e, "treatment", MASK)

    def test_factor_may_not_admit_mask(self):
        e = events(True)
        e["trace"][1]["admitted"] = [0]
        e["trace"][1]["written_absolute"] = [0]
        with self.assertRaises(RuntimeError):
            audit_compact(e, "treatment", MASK)


class TestCompare(unittest.TestCase):
    def test_identical_fork_is_the_same_projection(self):
        got = compare(events(False), events(True), MASK)
        self.assertEqual(got["rows"], [0, 1])
        self.assertEqual(got["edited"], [0])

    def test_write_outside_projection_is_rejected(self):
        t = events(True)
        t["trace"][1]["written_absolute"] = [0, 5]
        with self.assertRaises(RuntimeError):
            compare(events(False), t, MASK)


def row(index, correct, n, f, q, edits=0):
    arm = dict(correct=correct, N=n, F=f, Q=q, failure=None,
               audit=dict(edit_events=[dict(F=1, edited=[1] * edits, revoked=[])] if edits else [],
                          total_edits=edits))
    return dict(index=index, control=arm, treatment=arm)


class TestSummary(unittest.TestCase):
    def test_cohorts(self):
        rows = [row(i, i < 40, 10, 2, 8, edits=(i % 3 == 0)) for i in range(90)]
        s = summarize(rows)
        self.assertEqual(s["all90"]["cases"], 90)
        self.assertEqual(s["all90"]["control"]["correct"], 40)
        self.assertEqual(s["all90"]["treatment_only"], 0)
        self.assertAlmostEqual(s["all90"]["control"]["macro_TPF"], 5.0)
        self.assertEqual(s["all90"]["both_correct"]["cases"], 40)
        self.assertEqual(s["all90"]["treatment"]["edit_events"], 30)


if __name__ == "__main__":
    unittest.main()
