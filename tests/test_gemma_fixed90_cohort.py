"""CPU-only contract tests for the Gemma fixed90 adapter."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from experiments.t2t.serving_slots import fixed90_gate
from tools import gemma_fixed90_cohort as cohort
from tools.gemma_fixed_physical_rows import digest


class FakeTensor:
    device = SimpleNamespace(type="cpu")
    ndim, shape = 2, (1, 2)

    def __init__(self, values):
        self.values = values

    def __getitem__(self, i):
        return SimpleNamespace(tolist=lambda: self.values)


class FakeProcessor:
    def __init__(self, mask):
        self.mask = mask

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        return dict(input_ids=FakeTensor([2, 88]), attention_mask=FakeTensor(self.mask),
                    mm_token_type_ids=FakeTensor([0, 0]))


class CohortTests(unittest.TestCase):
    def test_tensor_digest_binds_non_id_inputs(self):
        good, bad = FakeProcessor([1, 1]), FakeProcessor([1, 0])
        task = dict(index=0, prompt="synthetic")

        def tensor_digest(data):
            return digest({k: v.values for k, v in data.items()})

        expected = digest(dict(input_ids=[2, 88], attention_mask=[1, 1], mm_token_type_ids=[0, 0]))
        self.assertEqual(cohort.replay_input(good, tensor_digest, task, expected), [2, 88])
        for p, sha in ((good, digest([2, 88])), (bad, expected)):
            with self.assertRaisesRegex(ValueError, "tensor digest drift"):
                cohort.replay_input(p, tensor_digest, task, sha)

    def test_manifest_pins_exact_bytes_and_whole_ledger(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"rec.ndjson"
            data = b'{"index": 7}\n'
            p.write_bytes(data)
            pin = cohort.sha256(data).hexdigest()
            self.assertEqual(cohort.Evidence(p.parent).ledger(p.name, pin), [{"index": 7}])
            p.write_bytes(data.rstrip())
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                cohort.Evidence(p.parent).ledger(p.name, pin)
            with self.assertRaisesRegex(ValueError, "Truncated"):
                cohort.Evidence(p.parent).ledger(p.name, cohort.sha256(data.rstrip()).hexdigest())
        for order in ([0], [0, 0], [1, 0], [False, 1]):
            with self.assertRaisesRegex(ValueError, "coverage"):
                cohort.coverage([dict(index=i) for i in order], [0, 1])

    def test_document_gate_contract_and_unverified_rejection(self):
        samples = [dict(index=i, task_id=f"toy/{i}", dataset="gsm8k", seed=17000+i) for i in cohort.IDS]
        rows = {}
        for s in samples:
            rows[s["index"]] = dict(s, N=3, F=2, Q=128, peak=128, decoder_F=1, encoder_F=1,
                 encoder_Q=256, prefill_Q=2, over=0, build_Q=0, rolling_Q=128,
                 later_first_full_F=0, later_first_full_Q=0, extra_full_admission_F=0,
                 terminal="eos", correct=True, official_rescore_verified=True, native_prompt_verified=True,
                 **{k: digest([s, k]) for k in ("native_input_sha256", "native_receipt_sha256",
                                                "native_raw_sha256", "receipt_sha256", "raw_sha256")})
        q = 128
        doc = cohort.document(q, rows, {}, {}, {})
        lock = {("gemma", q): (cohort.EXECUTOR, cohort.SOURCE[q], cohort.CHECKPOINT, cohort.physical.SCORER_SHA)}
        key, groups = fixed90_gate.audited(doc, samples, lock)
        self.assertEqual((key, groups["frozen90"]["n"], groups["frozen90"]["history_Q"]),
                         (("gemma", q), 90, 11520))
        self.assertEqual(doc["seal_digests"]["0"], digest([doc["seal_context_sha256"], doc["cases"]["0"]]))
        rows[0]["native_prompt_verified"] = False
        with self.assertRaisesRegex(ValueError, "Unverified case"):
            cohort.document(q, rows, {}, {}, {})
        rows.pop(0)
        with self.assertRaisesRegex(ValueError, "Incomplete cohort"):
            cohort.document(q, rows, {}, {}, {})


if __name__ == "__main__":
    unittest.main()
