import json
import tempfile
import unittest
from pathlib import Path

from tools import ordered_request_matrix as matrix


class FixedMatrixTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        name = "llada21-q8.json"
        self.source = json.loads((matrix.ROOT/"paired_results"/name).read_bytes())
        self.path = self.folder/name

    def test_no_interpolation_or_plotting_of_unsealed_arms(self):
        t = matrix.collect(self.folder)
        self.assertNotIn(("llada21", 8, "L (tail OPEN)", "all90"), t)
        self.assertEqual(list(matrix.runs([4, 8, 16], {4, 16})), [[0], [2]])
        self.assertNotIn(("gemma", 512, "S p=1/4", "all90"), t)

    def test_rejects_partial_pair(self):
        self.source["cohorts"]["all90"]["paired"]["L-D"]["comparator"]["cases"] = 89
        self.path.write_text(json.dumps(self.source))
        with self.assertRaisesRegex(ValueError, "invalid result"):
            matrix.collect(self.folder)

    def test_rejects_wrong_efficiency_denominator(self):
        r = self.source["cohorts"]["all90"]["paired"]["L-D"]["comparator"]
        r["pooled_TE"] = r["N"]/(1+r["decoder_Q"])
        self.path.write_text(json.dumps(self.source))
        with self.assertRaisesRegex(ValueError, "not decoder TE"):
            matrix.collect(self.folder)

    def test_exact_parent_and_cohorts(self):
        self.path.write_text(json.dumps(self.source))
        t = matrix.collect(self.folder)
        for co in matrix.COHORTS:
            self.assertEqual(t["llada21",8,"S p=1/8",co]["correct"],
                             self.source["cohorts"][co]["paired"]["L-S"]["comparator"]["correct"])
            self.assertEqual(t["llada21",8,"L (tail OPEN)",co]["macro_TPF"],
                             self.source["cohorts"][co]["paired"]["L-S"]["candidate"]["macro_TPF"])
