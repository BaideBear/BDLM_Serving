"""Focused CPU tests for the frozen SDAR native FIFO plan/driver boundary."""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def load(name, path=None):
    spec = importlib.util.spec_from_file_location(
        name,
        path or HERE / f"{name}.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module

native_contract = load("native_contract")
native_fifo = load("native_fifo")


class FakeTokenizer:
    mask_token_id = 151669
    mask_token = "<|MASK|>"
    eos_ids = {151643, 151645}

    def convert_ids_to_tokens(self, token_id):
        return self.mask_token if token_id == self.mask_token_id else f"token-{token_id}"

    def encode(self, text, *, add_special_tokens=False):
        if text == self.mask_token:
            return [self.mask_token_id]
        return [len(text) % 1000 + 10, len(text) % 997 + 20]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt,
                            return_dict=False):
        assert messages[0]["role"] == "user"
        assert add_generation_prompt is True
        text = "chat:" + messages[0]["content"]
        if tokenize:
            return self.encode(text)
        return text


def tasks():
    rows = []
    for index in range(90, 180):
        prompt = f"frozen prompt {index}"
        rows.append({
            "index": index,
            "dataset": "fixture",
            "task_id": str(index),
            "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        })
    return rows


class NativeSdarFifoPlanTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.plan, built = native_fifo.build_sdar_fifo_plan(
            tasks(),
            self.tokenizer,
            source_contract={
                "schema": native_fifo.SOURCE_CONTRACT_SCHEMA,
                "mask_id": 151669,
                "requested_block_size": 32,
            },
        )
        self.built = built

    def test_pins_256_warmup_and_2048_timed_requests(self):
        self.assertEqual(self.plan.warmup_count, 256)
        self.assertEqual(self.plan.measurement_count, 2048)
        self.assertEqual(len(self.built["warmup_requests"]), 256)
        self.assertEqual(len(self.built["measurement_requests"]), 2048)
        self.assertEqual(self.plan.generation_cap, 512)
        self.assertEqual(self.plan.block_size, 32)
        self.assertEqual(self.plan.algorithm, "LowConfidence")
        self.assertEqual(self.plan.threshold, 0.9)
        self.assertEqual(self.plan.mask_id, 151669)

    def test_preserves_frozen_llada_order_and_cyclic_head(self):
        expected = json.loads(json.dumps([
            task["index"] for task in self.built["ordered_tasks"]
        ]))
        self.assertEqual(expected[0], 156)
        self.assertEqual(len(expected), 90)
        self.assertEqual(len(set(expected)), 90)
        self.assertEqual(
            self.plan.measurement_request_ids,
            tuple(self.plan.measurement_request_ids),
        )
        warm_rids = self.plan.warmup_request_ids
        measured_rids = self.plan.measurement_request_ids
        self.assertEqual(warm_rids[0], "sdar-fifo-warm-00000")
        self.assertEqual(measured_rids[0], "sdar-fifo-measure-00000")
        self.assertEqual(len(set(warm_rids) & set(measured_rids)), 0)

    def test_prompt_inputs_exclude_mask_and_have_per_phase_digests(self):
        warm = self.built["warmup_requests"]
        measured = self.built["measurement_requests"]
        for request in (*warm, *measured):
            self.assertNotIn(151669, request.input_ids)
            self.assertTrue(request.input_ids)
            self.assertEqual(request.max_new_tokens, 512)
        self.assertNotEqual(
            self.plan.warmup_input_sha256,
            self.plan.measurement_input_sha256,
        )
        expected_first = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": "frozen prompt 105"}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )
        self.assertEqual(tuple(warm[0].input_ids), tuple(expected_first))

    def test_plan_rejects_nonpinned_counts_and_bad_source(self):
        with self.assertRaisesRegex(native_fifo.SdarFifoPlanError, "warmup_count=256"):
            native_fifo.build_sdar_requests(tasks(), self.tokenizer, warmup_count=255)
        with self.assertRaisesRegex(native_fifo.SdarFifoPlanError, "source contract"):
            native_fifo.build_sdar_fifo_plan(
                tasks(), self.tokenizer, source_contract={"schema": "other"},
            )

    def test_plan_json_is_safe_and_complete(self):
        payload = self.plan.to_dict()
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        self.assertIn("measurement_request_ids", text)
        self.assertNotIn("input_ids", text)

    def test_run_boundary_requires_observed_physical_ledger(self):
        class MissingLedger:
            max_active = 32
            identity = {"backend": "unqualified"}
            def open(self, request): return request
            def advance(self, active): raise AssertionError("must not run")
            def release(self, handle): pass
            def synchronize(self): pass

        with self.assertRaisesRegex(
            native_fifo.SdarFifoPlanError,
            "observed physical ledger",
        ):
            native_fifo.run_prepared_fifo(
                self.built["warmup_requests"],
                self.built["measurement_requests"],
                MissingLedger(),
                max_active=32,
            )

    def test_shared_native_driver_runs_a_small_equivalent_wave(self):
        # Use the same shared LLaDA native driver on a tiny slice to verify the
        # SDAR backend boundary contract without starting SGLang or CUDA.
        requests = tuple(native_fifo.NativeRequest(
            rid=f"tiny-{index}",
            input_ids=(10 + index, 20 + index),
            seed=index,
            max_new_tokens=256,
        ) for index in range(4))
        forwards = []

        class TinyNativeBackend:
            max_active = 4
            identity = {"backend": "cpu_wave_contract_fixture"}
            def __init__(self):
                self.active = set()
            def open(self, request):
                self.active.add(request.rid)
                return request.rid
            def advance(self, active):
                count = len(active)
                forwards.append(count)
                completed = tuple(native_fifo._native_fifo.NativeResult(
                    rid=handle,
                    output_ids=tuple([100] * 256),
                    committed_tokens=256,
                    stop="cap",
                    decoder_forwards=1,
                    decoder_q=32,
                    generation_encoder_forwards=0,
                    generation_encoder_q=0,
                    prefill_q=2,
                    decoder_m2t=1,
                ) for handle in active)
                return native_fifo._native_fifo.NativeWave(
                    completed=completed,
                    decoder_q=count * 32,
                    decoder_active_counts=tuple([1] * count),
                    decoder_m2t=count,
                )
            def release(self, handle): self.active.remove(handle)
            def synchronize(self): pass
            def physical_ledger(self):
                return {"observed": True, "forwards": forwards}

        backend = TinyNativeBackend()
        report = native_fifo.run_fifo(requests, backend, max_active=4)
        self.assertEqual(report["completed_requests"], 4)
        self.assertEqual(report["decoder_forwards"], 4)
        self.assertEqual(report["decoder_query_rows"], 4 * 32)
        self.assertEqual(report["decoder_request_participations"], 4)
        self.assertEqual(report["decoder_m2t"], 4)
        self.assertEqual(backend.active, set())
        self.assertTrue(backend.physical_ledger()["observed"])


if __name__ == "__main__":
    unittest.main()
