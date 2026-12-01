import unittest

from experiments.t2t.serving_slots.ordered_p.open_cost_diagnostic import diagnostic, project, summarize


class OpenCostTest(unittest.TestCase):
    def test_credit_is_per_request_including_no_open_cases(self):
        s = dict(N=12,F=4,correct=True)
        l = dict(N=15,F=6,correct=False)
        rows = [project(0,s,l,1,rebuild=2),project(1,s,s,0)]
        d = diagnostic(rows)
        self.assertEqual(d["L"]["measured"]["macro_TPF"], (15/6+3)/2)
        self.assertEqual(d["L"]["free_early"]["ties"], 2)
        self.assertEqual(d["L"]["free_all_open_and_rebuild"]["macro_TPF"], 4)
        self.assertEqual((d["S_correct"],d["L_correct"]), (2,1))

    def test_exhausted_or_overlapping_credits_rejected(self):
        r = dict(N=2,F=3,correct=True)
        with self.assertRaisesRegex(ValueError,"call partition"):
            project(0,r,r,2,1)

    def test_partial_and_duplicate_cases_cannot_make_a_report(self):
        r = dict(N=2,F=3,correct=True)
        for size in (1,90):
            with self.assertRaisesRegex(ValueError,"unique full"):
                summarize([project(0,r,r,0)]*size,None)
