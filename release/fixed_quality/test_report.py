from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from release.fixed_quality import report


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs, self.scores = self.root / "runs", self.root / "scores"
        self.ids = ["0", "1"]
        gsm_digest = write(self.root / "gsm8k/manifest.json",
                           {"samples": [{"task_id": ident} for ident in self.ids]})
        patches = [patch.object(report, "DATASETS", {"gsm8k": 2}),
                   patch.object(report, "MANIFESTS", {"gsm8k": gsm_digest})]
        for change in patches:
            change.start()
            self.addCleanup(change.stop)
        self.ip = self.runs / "llada/gsm8k/q32.verified.json"
        self.sp = self.scores / "llada-gsm8k-q32.json"
        self.receipt = dict(schema="fixed-quality-cell-v1", model="llada", arm="q32",
                            batch=64, cap=512, unique=2, manifest_sha256=gsm_digest,
                            outputs_sha256="f" * 64, ledger=dict(
                                schema="fixed-quality-budget-v1", arm="q32", base_q=32,
                                allows_joint=False, requests=256, joint_requests=0,
                                offer_counts={"requested_q32": 256}))
        self.score = dict(schema="fixed-quality-score-v1", dataset="gsm8k", inference=self.receipt,
                          total=2, scores={"audit": 2, "raw": 1}, empty=0,
                          tokenizer_sha256=report.TOKENIZERS["llada"],
                          detail=dict(source_sha256=report.SCORERS["gsm8k"],
                                      audit={"0": True, "1": True}, raw={"0": True, "1": False}))

    def collect(self):
        return report.collect(self.runs, self.scores, self.root)

    def test_pending_verified_and_scored_are_distinct(self):
        self.assertEqual({r["state"] for r in self.collect()}, {"pending"})
        write(self.ip, self.receipt)
        self.assertEqual({r["state"] for r in self.collect()}, {"pending", "verified"})
        write(self.sp, self.score)
        rows = self.collect()
        self.assertEqual({r["state"] for r in rows}, {"pending", "scored"})
        self.assertIn("2/2（100.00%）", report.markdown(rows))

    def test_refuses_score_without_inference(self):
        write(self.sp, self.score)
        with self.assertRaisesRegex(ValueError, "score without inference"):
            self.collect()

    def test_rejects_cross_block_evidence_for_pure_b(self):
        self.receipt["ledger"]["offer_counts"]["requested_q64_joint_spawn"] = 1
        write(self.ip, self.receipt)
        with self.assertRaisesRegex(ValueError, "invalid fixed-Q witness"):
            self.collect()

    def test_rejects_incomplete_score_even_if_total_is_right(self):
        write(self.ip, self.receipt)
        self.score["detail"]["audit"] = {"999": True, "0": True}
        write(self.sp, self.score)
        with self.assertRaisesRegex(ValueError, "invalid audit score or coverage"):
            self.collect()

    def test_rejects_score_from_different_outputs(self):
        write(self.ip, self.receipt)
        self.receipt["outputs_sha256"] = "e" * 64
        write(self.sp, self.score)
        with self.assertRaisesRegex(ValueError, "unexpected score receipt"):
            self.collect()

    def test_joint_pair_reports_opposite_flips_at_equal_score(self):
        self.score["detail"]["audit"]["1"] = False
        self.score["scores"]["audit"] = 1
        write(self.ip, self.receipt)
        write(self.sp, self.score)
        joint = dict(self.receipt, arm="q32-2b", outputs_sha256="e" * 64,
                     ledger=dict(self.receipt["ledger"], arm="q32-2b", allows_joint=True,
                                 joint_requests=1, offer_counts={
                                     "requested_q32": 255, "requested_q64_joint_spawn": 1,
                                 }))
        write(self.ip.with_name("q32-2b.verified.json"), joint)
        score = dict(self.score, inference=joint, detail=dict(self.score["detail"],
                     audit={"0": False, "1": True}))
        write(self.sp.with_name("llada-gsm8k-q32-2b.json"), score)
        rows = self.collect()
        paired = [r["paired_vs_q32"] for r in rows if "paired_vs_q32" in r]
        self.assertEqual(paired, [{"metric": "audit", "gained": 1, "lost": 1}])
        self.assertIn("| 1 | 1 | +0 | +0.00 |", report.markdown(rows))
