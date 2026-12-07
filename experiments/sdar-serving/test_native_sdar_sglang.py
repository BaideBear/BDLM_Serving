"""CPU tests for the native SGLang SDAR backend/ledger boundary."""
from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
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

native_fifo = load("sdar_native_fifo", HERE / "native_fifo.py")
native_sglang = load("sdar_native_sglang", HERE / "native_sdar_sglang.py")


class FakeEngine:
    def __init__(self, responses):
        self.responses = dict(responses)
        self.requests = []

    async def async_generate(self, *, input_ids, sampling_params, rid, stream=True):
        assert stream is False
        assert sampling_params["temperature"] == 0.0
        assert sampling_params["top_p"] == 1.0
        self.requests.append((rid, tuple(input_ids)))
        return {
            "output_ids": self.responses[rid],
            "meta_info": {"finish_reason": {"type": "length"}},
        }


def write_ledger(path):
    records = [
        {
            "record": "physical_forward",
            "call_seq": 1,
            "scheduler_seq": 1,
            "physical_q": 64,
            "active_requests": 2,
            "rows_by_seq": {"r1": 32, "r2": 32},
            "unknown_pool_indices": 0,
            "forward_mode": "DLLM_EXTEND",
        },
        {
            "record": "physical_forward",
            "call_seq": 2,
            "scheduler_seq": 1,
            "physical_q": 64,
            "active_requests": 2,
            "rows_by_seq": {"r1": 32, "r2": 32},
            "unknown_pool_indices": 0,
            "forward_mode": "DLLM_EXTEND",
        },
        {
            "record": "dllm_scheduler_call",
            "scheduler_seq": 1,
            "mask_to_token": 5,
            "m2t_by_seq": {"r1": 2, "r2": 3},
            "rows": 64,
            "unknown_pool_indices": 0,
        },
    ]
    with path.open("w") as handle:
        for row in records:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    return records


class NativeSdarSglangBackendTest(unittest.TestCase):
    def test_algorithm_config_pins_b32_and_threshold(self):
        self.assertEqual(
            native_sglang.algorithm_config_payload(),
            {"block_size": 32, "threshold": 0.9},
        )
        with self.assertRaises(ValueError):
            native_sglang.algorithm_config_payload(block_size=4)
        with self.assertRaises(ValueError):
            native_sglang.algorithm_config_payload(threshold=1.0)

    def test_prepare_run_creates_config_and_empty_physical_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "fresh"
            prepared = native_sglang.prepare_run(
                checkpoint="/tmp/not-loaded",
                output=output,
                max_active=32,
            )
            self.assertEqual(
                prepared["algorithm_config"],
                {"block_size": 32, "threshold": 0.9},
            )
            self.assertTrue(Path(prepared["ledger_path"]).exists())
            self.assertEqual(
                native_sglang.ledger_summary(prepared["ledger_path"]),
                {
                    "schema": "sdar-sglang-physical-ledger-summary-v1",
                    "physical_forwards": 0,
                    "physical_q": 0,
                    "scheduler_calls": 0,
                    "mask_to_token": 0,
                    "rows_by_seq": {},
                    "m2t_by_seq": {},
                },
            )

    def test_ledger_summary_aggregates_rows_m2t_and_forwards(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ledger.jsonl"
            write_ledger(path)
            summary = native_sglang.ledger_summary(path)
        self.assertEqual(summary["physical_forwards"], 2)
        self.assertEqual(summary["physical_q"], 128)
        self.assertEqual(summary["scheduler_calls"], 1)
        self.assertEqual(summary["mask_to_token"], 5)
        self.assertEqual(summary["rows_by_seq"], {"r1": 64, "r2": 64})
        self.assertEqual(summary["m2t_by_seq"], {"r1": 2, "r2": 3})

    def test_backend_maps_physical_rows_m2t_and_delivered_special_ids(self):
        requests = tuple(native_fifo.NativeRequest(
            rid=f"r{index}",
            input_ids=(1, 2),
            seed=index,
            max_new_tokens=256,
        ) for index in (1, 2))
        engine = FakeEngine({
            "r1": [10] * 256,
            "r2": [20] * 255 + [151669],
        })
        ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
        write_ledger(ledger)
        special = {151643, 151645, 151669}
        backend = native_sglang.SGLangNativeBackend(
            engine,
            max_active=2,
            special_ids=special,
            ledger_path=ledger,
            poll_seconds=0.01,
        )
        report = native_fifo.run_fifo(requests, backend, max_active=2)
        self.assertEqual(report["completed_requests"], 2)
        self.assertEqual(report["decoder_forwards"], 2)
        self.assertEqual(report["decoder_query_rows"], 128)
        self.assertEqual(report["decoder_request_participations"], 4)
        self.assertEqual(report["decoder_m2t"], 5)
        self.assertEqual(report["results"][0]["output_ids"], tuple([10] * 256))
        self.assertEqual(report["results"][0]["decoder_m2t"], 2)
        self.assertEqual(len(report["results"][1]["output_ids"]), 256)
        self.assertEqual(report["results"][1]["committed_tokens"], 255)
        self.assertEqual(report["results"][1]["decoder_m2t"], 3)
        self.assertEqual(report["results"][0]["decoder_q"], 64)
        self.assertEqual(report["results"][1]["decoder_q"], 64)
        backend.close()

    def test_build_server_args_pins_native_algorithm_and_capacity(self):
        try:
            from sglang.srt.server_args import ServerArgs
        except ImportError:
            self.skipTest("SGLang unavailable")
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "algorithm.yaml"
            native_sglang.write_algorithm_config(config_path)
            args = native_sglang.build_server_args(
                checkpoint="/tmp/not-loaded",
                algorithm_config_path=config_path,
                max_active=32,
                log_level="error",
            )
            self.assertIsInstance(args, ServerArgs)
            self.assertEqual(args.model_path, "/tmp/not-loaded")
            self.assertEqual(args.dllm_algorithm, "LowConfidence")
            self.assertEqual(args.max_running_requests, 32)
            self.assertTrue(args.disable_overlap_schedule)
            self.assertTrue(args.disable_radix_cache)

    def test_actual_packed_rows_follow_lengths(self):
        import torch
        mapping = native_sglang._OBSERVER_STATE["rid_by_pool_index"]
        from unittest.mock import patch
        with patch.dict(mapping, {13:"a", 21:"b"}, clear=True):
            batch = SimpleNamespace(input_ids=torch.zeros(64), req_pool_indices=torch.tensor([13,21]))
            self.assertEqual(native_sglang._row_rids(batch), (["a"]*32+["b"]*32, []))
            batch.extend_seq_lens_cpu = [5,59]
            self.assertEqual(native_sglang._row_rids(batch), (["a"]*5+["b"]*59, []))
            batch.extend_seq_lens_cpu = [1,1]
            with self.assertRaisesRegex(RuntimeError, "physical Q"):
                native_sglang._row_rids(batch)

    def test_backend_preserves_progress_for_unfinished_requests(self):
        class SlowEngine:
            async def async_generate(self, **kwargs):
                if kwargs["rid"] == "slow":
                    await asyncio.sleep(0.2)
                return {"output_ids": [1, 2], "meta_info": {"finish_reason": {"type": "eos"}}}

        request = native_fifo.NativeRequest("slow", (1,), seed=1, max_new_tokens=256)
        fast = native_fifo.NativeRequest("fast", (2,), seed=2, max_new_tokens=256)
        ledger = Path(tempfile.mkdtemp()) / "ledger.jsonl"
        # Leave the ledger incomplete on the first no-completion poll.
        with ledger.open("w") as handle:
            handle.write(json.dumps({
                "record": "physical_forward", "call_seq": 1, "scheduler_seq": 1,
                "physical_q": 64, "active_requests": 2,
                "rows_by_seq": {"slow": 32, "fast": 32}, "unknown_pool_indices": 0,
                "forward_mode": "DLLM_EXTEND",
            }) + "\n")
            handle.write(json.dumps({
                "record": "dllm_scheduler_call", "scheduler_seq": 1,
                "mask_to_token": 4, "m2t_by_seq": {"slow": 2, "fast": 2}, "rows": 64,
                "unknown_pool_indices": 0,
            }) + "\n")
        backend = native_sglang.SGLangNativeBackend(
            SlowEngine(),
            max_active=2,
            special_ids={151669},
            ledger_path=ledger,
            poll_seconds=0.005,
        )
        handle = backend.open(request)
        hfast = backend.open(fast)
        wave = backend.advance((handle,hfast))
        self.assertEqual([r.rid for r in wave.completed], ["fast"])
        self.assertEqual(wave.decoder_q, 64)
        self.assertEqual(wave.decoder_active_counts, (2,))
        self.assertEqual(wave.decoder_m2t, 4)
        backend.release(hfast)
        wave = backend.advance((handle,))
        self.assertEqual(len(wave.completed), 1)
        self.assertEqual(wave.completed[0].decoder_m2t, 2)
        self.assertEqual((wave.decoder_q,wave.decoder_active_counts,wave.decoder_m2t), (0,(),0))
        backend.close()


if __name__ == "__main__":
    unittest.main()
