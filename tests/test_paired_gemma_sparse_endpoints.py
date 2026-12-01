import json
from pathlib import Path
import unittest

from tools.paired_gemma_sparse_endpoints import canonical_h0, cohorts


def row(index, n, f, correct=True, **overrides):
    return dict(dict(index=index, dataset="gsm8k", task_id=f"case/{index}", seed=17000+index,
                     input_sha256=f"{index:064x}", output_ids_sha256=f"{index:064x}",
                     N=n, F=f, correct=correct, decoder_Q=32*f, encoder_F=0), **overrides)


class PairedGemmaSparse(unittest.TestCase):
    def test_exact_tpf_tie_with_different_counts(self):
        left = [row(i, 1, 3, i != 0) for i in range(90)]
        right = [row(i, 2, 6, i != 30) for i in range(90)]
        right[1] = row(1, 2, 5)
        right[31] = row(31, 2, 7)
        got = cohorts(left, right)
        self.assertEqual((got["all90"]["TPF_up"], got["all90"]["TPF_equal"],
                          got["all90"]["TPF_down"]), (1, 88, 1))
        self.assertEqual(got["original30"]["gained"], [0])
        self.assertEqual(got["new60"]["lost"], [30])
        self.assertEqual(got["all90"]["upper_minus_lower"]["N"], 90)

    def test_input_hash_and_panel_must_match(self):
        left = [row(i, 1, 1) for i in range(90)]
        right = list(left)
        right[64] = row(64, 1, 1, input_sha256="bad")
        with self.assertRaisesRegex(ValueError, "not the same request"):
            cohorts(left, right)
        with self.assertRaisesRegex(ValueError, "not 90"):
            cohorts(left[:-1], right[:-1])

    def test_normalizes_h0_without_overwriting_conflicting_input(self):
        ident = row(2, 1, 1)
        source = {"index": 2, "seed": ident["seed"], "task_id": ident["task_id"],
                  "N": 2, "F": 3, "decoder_F": 2, "encoder_F": 1,
                  "decoder_Q": 64, "correct": True, "output_sha256": "b"*64}
        normalized = canonical_h0(source, ident, 32)
        self.assertEqual(normalized["dataset"], ident["dataset"])
        self.assertEqual(normalized["output_ids_sha256"], source["output_sha256"])
        with self.assertRaisesRegex(ValueError, "H0 case identity"):
            canonical_h0(dict(source, input_sha256="stale"), ident, 32)

    def test_archived_cohorts_add_up_and_keep_cross_card_separate(self):
        path = (Path(__file__).resolve().parents[1] /
                "experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/gemma-sparse-adjacent.json")
        report = json.loads(path.read_bytes())
        self.assertEqual(set(report["same_H0"]), {"32:64", "64:128"})
        self.assertEqual(set(report["cross_card"]), {"128:256"})
        cross = report["cross_card"]["128:256"]
        self.assertEqual(cross["state"], "verified_cross_card")
        self.assertFalse(cross["same_physical_card"])
        for pair in [*report["same_H0"].values(), cross]:
            full, original, added = (pair["cohorts"][k] for k in ("all90", "original30", "new60"))
            self.assertEqual([full["n"], original["n"], added["n"]], [90, 30, 60])
            for k in ("TPF_up", "TPF_equal", "TPF_down"):
                self.assertEqual(full[k], original[k]+added[k])
            for k in ("N", "F", "decoder_Q", "correct"):
                self.assertEqual(full["upper_minus_lower"][k],
                                 original["upper_minus_lower"][k]+added["upper_minus_lower"][k])
