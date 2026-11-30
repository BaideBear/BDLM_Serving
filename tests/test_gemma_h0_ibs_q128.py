from hashlib import sha256
import json
from pathlib import Path
import unittest

from experiments.t2t.serving_slots.ordered_p import gemma_h0_ibs_q128 as audit


class Q128Compact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(audit.__file__)
        cls.result = json.loads(path.with_name("gemma_h0_ibs_q128_compact.json").read_text())
        cls.source = path.read_bytes()

    def test_panel_and_deltas(self):
        self.assertEqual(self.result["source_sha256"], sha256(self.source).hexdigest())
        self.assertFalse(self.result["newly_measured"])
        pairs = self.result["pairs"]
        self.assertEqual([p["index"] for p in pairs], list(range(90)))
        self.assertEqual(len({p["input_sha256"] for p in pairs}), 90)
        for p in pairs:
            a, b = p["candidate"], p["ibs"]
            self.assertEqual(p["candidate_minus_ibs"], {k: a[k] - b[k] for k in audit.KEYS})
            self.assertEqual(p["quality"] == "gain", a["correct"] and not b["correct"])
            self.assertEqual(p["quality"] == "loss", b["correct"] and not a["correct"])
            self.assertTrue(a["eos"] and b["eos"])
            self.assertLessEqual(b["max_decoder_Q"], 128)
            for arm in (a, b):
                self.assertEqual(arm["F"], arm["decoder_F"] + arm["encoder_F"])
                self.assertEqual(arm["encoder_Q"], 256 * arm["encoder_F"])

    def test_cohorts_and_binding(self):
        pairs = self.result["pairs"]
        for key, group in (("all90", pairs), ("original30", pairs[:30]), ("new60", pairs[30:])):
            self.assertEqual(audit.summary(group), self.result["cohorts"][key])
        cap = self.result["cohorts"]["all90"]["hard_cap"]
        self.assertEqual((cap["binding_cases"], cap["binding_calls"], cap["max_proposed_Q"]), (42, 47, 129))
