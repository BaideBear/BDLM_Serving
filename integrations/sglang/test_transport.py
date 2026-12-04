"""CPU-only transport tests against real classes from the patched SGLang pin.

Run directly with patched checkout's python/ and this repository on PYTHONPATH.
No model is loaded. Binder and runner configuration are test doubles.
"""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from bdlm_serving.runtime.mixedq_plan import (
    MixedQReceipt, RequestReceipt, ResidentSlot, TailState, WriteSlot,
)
from bdlm_serving.runtime.mixedq_request_srt import _Driver, _Live
from sglang.srt.managers.schedule_batch import ModelWorkerBatch, Req, ScheduleBatch
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.sampling.sampling_params import SamplingParams


class TransportTest(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES empty")
        self.pool = ReqToTokenPool(2, 160, "cpu", enable_memory_saver=False)
        self.config = SimpleNamespace(block_size=32)
        self.runner = SimpleNamespace(
            device="cpu", req_to_token_pool=self.pool, token_to_kv_pool=object(),
            attn_backend=object(), model_is_mrope=False,
            server_args=SimpleNamespace(enable_lora=False, attention_backend="torch_native"),
        )
        self.reqs = [
            Req(rid, "", [23], SamplingParams(), dllm_config=self.config)
            for rid in ("short", "long")
        ]
        for req, row in zip(self.reqs, self.pool.alloc(2)):
            req.req_pool_idx, req.dllm_block_offset = row, 128
        self.short = self.receipt("short", 4, 32, (48, 33, 61), 1000)
        self.short = replace(self.short, resident=(
            ResidentSlot(62, 1062, 2),
            ResidentSlot(63, 1063, 2, dirty=True),
        ))
        self.long = self.receipt("long", 64, 64, (110, 64, 102, 89, 71), 2000, True)
        for req, record in zip(self.reqs, (self.short, self.long)):
            for entry in (*record.writes, *record.resident):
                self.pool.write((req.req_pool_idx, entry.position), entry.slot)
        # Deliberately opposite the native schedule order, with unsorted Q rows.
        self.receipts = MixedQReceipt((self.long, self.short))
        self.tokens = {(r.request_id, p): 5000 + p + 100 * i
                       for i, r in enumerate(self.receipts.requests) for p in r.query_positions}
        self.adapter = SimpleNamespace(run_triton_layer=Mock())
        self.bind = Mock(side_effect=self.bind_cpu)
        parallel = patch.object(forward_batch_info, "get_moe_expert_parallel_world_size",
                                return_value=1)
        parallel.start()
        self.addCleanup(parallel.stop)

    @staticmethod
    def receipt(rid, budget, start, positions, offset, tail=False):
        return RequestReceipt(
            request_id=rid, requested_q=budget, query_positions=positions,
            block_start=start, prefix_end=start, head_end=start + 32, kv_epoch=2,
            writes=tuple(WriteSlot(position=p, slot=offset + p) for p in reversed(positions)),
            tail_state=TailState.OPEN if tail else TailState.CLOSED,
            tail_end=start + 64 if tail else None,
        )

    def bind_cpu(self, fb, plan):
        self.assertIsInstance(fb, ForwardBatch)
        self.assertEqual(fb.positions.tolist(), list(plan.request_order_positions))
        for group in plan.groups:
            row = fb.req_pool_indices[group.request_index].item()
            self.assertEqual(self.pool.req_to_token[row, list(group.read.positions)].tolist(),
                             list(group.read.slots))
        fb.bdlm_mixedq = self.adapter

    def test_batched_leases_preserve_row_addresses_and_allocator_order(self):
        def trace(batched, need_sort):
            pool = ReqToTokenPool(3, 32, "cpu", enable_memory_saver=False)
            allocator = TokenToKVPoolAllocator(18, torch.bfloat16, "cpu", None, need_sort)
            runner = SimpleNamespace(req_to_token_pool=pool, token_to_kv_pool_allocator=allocator)
            driver = _Driver(runner, dict(vocab_size=128, num_hidden_layers=1), None, {},
                             schedule_transport=True, frozen=True, batch_kv_leases=batched)
            first, survivor = (_Live(None, row) for row in pool.alloc(2))
            driver.reserve_wave([(first, (), 5, 0), (survivor, (), 7, 0)])
            # Sorting may occur between two sequential allocations when the immediate free
            # list is short. Its order must still agree even when released slots are lower.
            driver.release_wave([first])
            newest = _Live(None, pool.alloc(1)[0])
            driver.reserve_wave([(survivor, (), 10, 0), (newest, (), 5, 0)])
            driver.reserve_wave([(survivor, (), 6, 0), (newest, (), 7, 0)])  # parked survivor
            addresses = pool.req_to_token.tolist()
            leases = (survivor.slots, newest.slots)
            if batched:
                driver.release_wave([newest, survivor])
            else:
                driver.release(newest)
                driver.release(survivor)
            self.assertEqual(driver.available(), {"request_rows": 3, "kv_slots": 18})
            self.assertFalse(pool.req_to_token.any().item())
            return addresses, leases, allocator.alloc(18).tolist(), pool.free_slots

        for need_sort in (False, True):
            with self.subTest(need_sort=need_sort):
                self.assertEqual(trace(True, need_sort), trace(False, need_sort))

    def schedule(self, reqs=None):
        return ScheduleBatch(
            reqs=list(self.reqs if reqs is None else reqs), device="cpu", dllm_config=self.config,
            req_to_token_pool=self.pool, model_config=SimpleNamespace(is_encoder_decoder=False),
        )

    def prepared(self):
        batch = self.schedule()
        transport = batch.prepare_for_bdlm_mixedq(self.receipts, self.tokens, bind=self.bind)
        return batch, transport

    def test_native_three_class_sparse_transport(self):
        batch, step = self.prepared()
        worker = batch.get_model_worker_batch()
        self.assertIsInstance(worker, ModelWorkerBatch)
        self.assertIsNot(worker.reqs, batch.reqs)
        self.assertIs(worker.bdlm_mixedq_transport, step)
        with patch.object(forward_batch_info, "compute_position",
                          side_effect=AssertionError("native position generation called")):
            forward = ForwardBatch.init_new(worker, self.runner)
        self.assertIs(forward.bdlm_mixedq_transport, step)
        self.assertIs(forward.bdlm_mixedq, self.adapter)
        self.assertEqual([r.request_id for r in step.plan.requests], ["short", "long"])
        self.assertEqual(forward.positions.tolist(), [48, 33, 61, 110, 64, 102, 89, 71])
        self.assertEqual(forward.input_ids.tolist(), [5148, 5133, 5161, 5110, 5064, 5102, 5089, 5071])
        self.assertEqual(forward.out_cache_loc.tolist(), [1048, 1033, 1061, 2110, 2064, 2102, 2089, 2071])
        self.assertEqual(forward.req_pool_indices.tolist(), [0, 1])
        self.assertEqual(forward.extend_seq_lens.tolist(), [3, 5])
        self.assertEqual(forward.extend_start_loc.tolist(), [0, 3])
        # 62 is readable but not selected; 63 is dirty and must not extend the
        # short request. The long request's end comes from its tail group.
        self.assertEqual(batch.orig_seq_lens.tolist(), [63, 111])
        for carrier in (batch, worker, forward):
            self.assertEqual(carrier.seq_lens.tolist(), [63, 111])
            self.assertEqual(carrier.seq_lens_cpu.tolist(), [63, 111])
            self.assertEqual(carrier.seq_lens_sum, 174)
        self.assertEqual(batch.prefix_lens, [60, 106])
        self.assertEqual(worker.extend_prefix_lens, [60, 106])
        self.assertEqual(forward.extend_prefix_lens.tolist(), [60, 106])
        self.assertEqual(forward.num_token_non_padded_cpu, 8)
        self.bind.assert_called_once_with(forward, step.plan)
        with self.assertRaisesRegex(ValueError, "already issued"):
            batch.get_model_worker_batch()
        with self.assertRaisesRegex(ValueError, "already consumed"):
            ForwardBatch.init_new(worker, self.runner)
        step.begin_forward(forward)
        with self.assertRaisesRegex(ValueError, "already used"):
            step.begin_forward(forward)

    def test_clipped_end_fits_pool_smaller_than_block(self):
        self.pool = ReqToTokenPool(1, 2, "cpu", enable_memory_saver=False)
        self.runner.req_to_token_pool = self.pool
        req = self.reqs[0]
        req.req_pool_idx = self.pool.alloc(1)[0]
        self.pool.write((req.req_pool_idx, slice(0, 2)), torch.tensor([1, 2], dtype=torch.int32))
        record = replace(self.receipt("short", 4, 0, (1,), 1),
                         resident=(ResidentSlot(0, 1, 2),))
        batch = self.schedule([req])
        step = batch.prepare_for_bdlm_mixedq(
            MixedQReceipt((record,)), {("short", 1): 23}, bind=self.bind)
        group, = step.plan.groups
        self.assertEqual(group.read.end, 32)
        self.assertEqual(group.read.positions, (0, 1))
        forward = ForwardBatch.init_new(batch.get_model_worker_batch(), self.runner)
        self.assertEqual(forward.seq_lens.tolist(), [2])
        self.assertEqual(forward.extend_prefix_lens.tolist(), [1])
        self.assertEqual(forward.positions.tolist(), [1])
        self.assertEqual(forward.out_cache_loc.tolist(), [2])

        forward.seq_lens[0] = 32
        with self.assertRaisesRegex(ValueError, "seq_lens changed"):
            step.begin_forward(forward)
        forward.seq_lens[0] = 2
        step.begin_forward(forward)

    def test_untagged_native_dllm_keeps_contiguous_positions(self):
        batch = self.schedule([self.reqs[0]])
        batch.forward_mode = ForwardMode.DLLM_EXTEND
        batch.input_ids = torch.ones(32, dtype=torch.int64)
        batch.req_pool_indices = torch.tensor([0])
        batch.seq_lens = batch.seq_lens_cpu = torch.tensor([160])
        batch.out_cache_loc = torch.arange(1, 33)
        batch.seq_lens_sum = 160
        batch.prefix_lens, batch.extend_lens, batch.extend_logprob_start_lens = [128], [32], [0]
        batch.extend_num_tokens = 32
        forward = ForwardBatch.init_new(batch.get_model_worker_batch(), self.runner)
        self.assertIsNone(forward.bdlm_mixedq_transport)
        self.assertIsNone(forward.bdlm_mixedq)
        self.assertEqual(forward.positions.tolist(), list(range(128, 160)))

    def test_filter_before_freeze_rejects_receipt_for_old_membership(self):
        batch = self.schedule()
        batch.sampling_info = Mock()
        batch.req_pool_indices = batch.output_ids = torch.tensor([0, 1])
        batch.seq_lens = batch.seq_lens_cpu = batch.orig_seq_lens = torch.tensor([64, 128])
        batch.filter_batch(keep_indices=[1])
        with self.assertRaisesRegex(ValueError, "receipt IDs"):
            batch.prepare_for_bdlm_mixedq(self.receipts, self.tokens, bind=self.bind)
        tokens = {key: val for key, val in self.tokens.items() if key[0] == "long"}
        batch.prepare_for_bdlm_mixedq(MixedQReceipt((self.long,)), tokens, bind=self.bind)
        fb = ForwardBatch.init_new(batch.get_model_worker_batch(), self.runner)
        self.assertEqual(fb.req_pool_indices.tolist(), [1])
        self.assertEqual(fb.positions.tolist(), list(self.long.query_positions))

    def test_frozen_filter_merge_copy_and_native_prepare_fail_closed(self):
        batch, _ = self.prepared()
        native = self.schedule()
        for mutate in (lambda: batch.filter_batch(keep_indices=[]),
                       lambda: batch.filter_batch(keep_indices=[1, 0]),
                       lambda: batch.merge_batch(native), lambda: native.merge_batch(batch),
                       lambda: native.mix_with_running(batch), batch.copy,
                       batch.prepare_for_decode, batch.prepare_for_extend, batch.prepare_for_idle):
            with self.assertRaisesRegex(ValueError, "batch is frozen"):
                mutate()
        with self.assertRaisesRegex(ValueError, "fresh ScheduleBatch"):
            batch.prepare_for_bdlm_mixedq(self.receipts, self.tokens, bind=self.bind)
        batch.reqs.reverse()
        with self.assertRaisesRegex(ValueError, "IDs, order"):
            batch.get_model_worker_batch()

    def test_equal_length_worker_req_reorder_and_worker_copy_are_rejected(self):
        batch, _ = self.prepared()
        with self.assertRaisesRegex(ValueError, "not the prepared batch"):
            replace(batch).get_model_worker_batch()
        worker = batch.get_model_worker_batch()
        with self.assertRaisesRegex(ValueError, "not the issued batch"):
            ForwardBatch.init_new(replace(worker), self.runner)
        worker.reqs.reverse()
        with self.assertRaisesRegex(ValueError, "IDs, order"):
            ForwardBatch.init_new(worker, self.runner)
        self.bind.assert_not_called()

    def test_token_write_slot_and_forward_position_tampering(self):
        batch, step = self.prepared()
        worker = batch.get_model_worker_batch()
        for field in ("input_ids", "out_cache_loc", "req_pool_indices"):
            before = getattr(worker, field)[0].item()
            getattr(worker, field)[0] = before + 1
            with self.assertRaisesRegex(ValueError, field):
                ForwardBatch.init_new(worker, self.runner)
            getattr(worker, field)[0] = before
        forward = ForwardBatch.init_new(worker, self.runner)
        forward.positions[0] = 128
        with self.assertRaisesRegex(ValueError, "positions changed"):
            step.begin_forward(forward)

    def test_batched_field_checks_reread_current_data_at_each_handoff(self):
        batch, step = self.prepared()
        step.batch_field_checks = True
        step.field_check_ms = {}

        batch.input_ids[0] += 1
        with self.assertRaisesRegex(ValueError, "input_ids changed"):
            batch.get_model_worker_batch()
        batch.input_ids[0] -= 1
        worker = batch.get_model_worker_batch()

        # Reuse the reference from send, while comparing the current carrier and a mixed dtype.
        worker.out_cache_loc = worker.out_cache_loc.to(torch.int32)
        worker.out_cache_loc[0] += 1
        with self.assertRaisesRegex(ValueError, "out_cache_loc changed"):
            ForwardBatch.init_new(worker, self.runner)
        worker.out_cache_loc[0] -= 1
        forward = ForwardBatch.init_new(worker, self.runner)

        forward.positions[0] += 1
        with self.assertRaisesRegex(ValueError, "positions changed"):
            step.begin_forward(forward)
        forward.positions[0] -= 1
        self.pool.write((0, 62), 99)
        with self.assertRaisesRegex(ValueError, "ownership changed"):
            step.begin_forward(forward)
        self.pool.write((0, 62), 1062)
        step.begin_forward(forward)
        self.assertEqual(step.field_check_ms.keys(), {"schedule", "worker", "ready"})

    def test_pool_release_and_same_numeric_row_reuse_invalidate_worker(self):
        batch, _ = self.prepared()
        worker = batch.get_model_worker_batch()
        self.pool.free([0])
        self.assertEqual(self.pool.alloc(1), [0])
        # Preserve Req identity, pool row number and table contents.
        with self.assertRaisesRegex(ValueError, "lease was replaced or released"):
            ForwardBatch.init_new(worker, self.runner)
        self.bind.assert_not_called()

    def test_superseded_step_cannot_launch_even_with_same_visual_geometry(self):
        batch, step = self.prepared()
        forward = ForwardBatch.init_new(batch.get_model_worker_batch(), self.runner)
        self.prepared()
        with self.assertRaisesRegex(ValueError, "lease was replaced"):
            step.begin_forward(forward)

    def test_request_table_remap_after_bind_is_rejected(self):
        batch, step = self.prepared()
        forward = ForwardBatch.init_new(batch.get_model_worker_batch(), self.runner)
        self.pool.write((0, 48), 99)
        with self.assertRaisesRegex(ValueError, "ownership changed"):
            step.begin_forward(forward)

    def test_prepared_ownership_rereads_a_visible_unselected_slot_at_launch(self):
        from bdlm_serving.runtime.mixedq_srt import PreparedReadOwnership

        def prepare_ownership(fb, plan):
            self.bind_cpu(fb, plan)
            owners = fb.req_pool_indices.tolist()
            self.adapter.read_ownership = PreparedReadOwnership(
                plan, owners, self.pool.req_to_token)
            self.assertTrue(self.adapter.read_ownership.matches(self.pool.req_to_token))

        self.bind.side_effect = prepare_ownership
        batch, step = self.prepared()
        forward = ForwardBatch.init_new(batch.get_model_worker_batch(), self.runner)
        self.pool.write((0, 62), 99)
        with self.assertRaisesRegex(ValueError, "ownership changed"):
            step.begin_forward(forward)
        self.pool.write((0, 62), 1062)
        step.begin_forward(forward)

    def test_missing_inputs_or_adapter_never_fall_back(self):
        batch = self.schedule()
        wrong = {**self.tokens, ("short", 128): 123}
        with self.assertRaisesRegex(ValueError, "exactly the chosen rows"):
            batch.prepare_for_bdlm_mixedq(self.receipts, wrong, bind=self.bind)
        self.assertIsNone(batch.bdlm_mixedq_transport)
        batch.prepare_for_bdlm_mixedq(self.receipts, self.tokens, bind=Mock())
        worker = batch.get_model_worker_batch()
        with self.assertRaisesRegex(ValueError, "native fallback forbidden"):
            ForwardBatch.init_new(worker, self.runner)
        with self.assertRaisesRegex(ValueError, "already consumed"):
            ForwardBatch.init_new(worker, self.runner)


if __name__ == "__main__":
    unittest.main()
