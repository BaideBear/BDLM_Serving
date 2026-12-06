"""CPU-only tests for the real-engine lifecycle glue and FIFO contract."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import unittest

import optimus_lmdeploy_fifo as fifo
from optimus_engine_glue import (
    EngineLifecycleGlue,
    EngineLifecycleUnmaskTap,
)


class RecordingBridge:
    """Minimal contract mock; lifecycle ordering is the item under test."""

    def __init__(self):
        self.prefill_events = []
        self.unmask_events = []
        self.commits = []
        self._pending = {}

    def identities(self, model_metas):
        pairs = []
        for meta in model_metas:
            pair = meta.get("bdlm_gemma_native_identity")
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("bad native identity")
            pairs.append(tuple(pair))
        return tuple(pairs)

    def bind_engine_glue(self, glue):
        self.glue = glue

    def settle_native_unmask(self, identity, *, absolute_positions,
                             proposal_ids, accepted):
        self.unmask_events.append(
            (identity, tuple(int(value) for value in absolute_positions),
             tuple(int(value) for value in proposal_ids),
             tuple(bool(value) for value in accepted))
        )

    def offer_engine_prefill(self, identity, event):
        self._pending[identity] = event

    def prefill_from_context(self, context):
        identity = self.identities(context.model_metas)[0]
        event = self._pending.pop(identity)
        self.prefill_events.append((identity, event, context))
        return event

    def commit_native_block(self, *, identity, full_encoder_token_ids,
                            full_engine_positions):
        self.commits.append(
            (identity, tuple(full_encoder_token_ids.tolist()),
             tuple(full_engine_positions.tolist()))
        )


def fake_runner(prompt=(1, 2, 3), seed=1234, rid="r0"):
    plan = fifo.PlannedRequest(
        rid=rid,
        input_ids=tuple(prompt),
        max_new_tokens=16,
        seed=seed,
    )
    admission = SimpleNamespace(plan=plan)
    return SimpleNamespace(
        _admissions={1: admission},
        batch_tap=None,
        unmask_tap=None,
        session_id_base=1,
    )


class OptimusEngineGlueTest(unittest.TestCase):
    def test_finishing_one_session_only_releases_its_model_state(self):
        calls = []
        async def end(session):
            calls.append(("end", session))
        bridge = RecordingBridge()
        bridge.release_native_request = lambda identity: calls.append(("release", identity))
        runner = fake_runner()
        runner.instance = SimpleNamespace(async_end=end)
        glue = EngineLifecycleGlue(bridge)
        glue.bind_runner(runner)
        glue._register_rid((1, 9), "a")
        glue._register_rid((2, 17), "b")
        asyncio.run(runner.finish_native_session(1))
        self.assertEqual(calls, [("end", 1), ("release", (1, 9))])
        self.assertEqual(glue._live_sessions, {2: (2, 17)})

    def test_identity_transport_true_prompt_mask_suffix_and_fifo_geometry(self):
        bridge = RecordingBridge()
        runner = fake_runner(prompt=(1, 2, 3), seed=1234, rid="r0")
        glue = EngineLifecycleGlue(bridge)
        glue.bind_runner(runner)
        maker = SimpleNamespace()

        def create_model_inputs(messages, is_prefill):
            return SimpleNamespace(
                model_metas=[message.model_meta for message in messages],
                seq_length=[len(tuple(message.token_ids))],
                history_lengths=[0],
            )

        maker.create_model_inputs = create_model_inputs
        glue.batch_tap.install(maker)
        message = SimpleNamespace(
            seq_id=77,
            session_id=1,
            token_ids=np.array([1, 2, 3, 99, 99, 99, 99, 99], dtype=np.int64),
            dllm_mask=np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=np.uint8),
            model_meta=None,
        )
        model_inputs = maker.create_model_inputs([message], True)
        identity = glue.bridge.identities(model_inputs.model_metas)[0]
        self.assertEqual(glue.batch_tap.identity_rows, 1)
        self.assertFalse(glue.batch_tap.identity_mismatches)
        event = glue.consume_prefill_event(identity)
        self.assertEqual(identity, (1, 77))
        self.assertEqual(event.true_prompt_ids, (1, 2, 3))
        self.assertEqual(event.dispatched_count, 8)
        self.assertEqual(event.mask_suffix_count, 5)
        self.assertEqual(event.suffix_dllm_mask, (0, 0, 0, 0, 0))
        self.assertEqual(event.seed, 1234)
        self.assertEqual(glue.rid_for_identity(identity), "r0")
        self.assertEqual(len(glue.batch_tap.records), 1)
        self.assertEqual(glue.batch_tap.forwards[0].encoder_q, 3)
        self.assertEqual(glue.batch_tap.identity_mismatches, [])
        glue.batch_tap.uninstall()

    def test_native_unmask_outcomes_are_forwarded_without_deciding(self):
        bridge = RecordingBridge()
        glue = EngineLifecycleGlue(bridge)
        glue.bind_runner(fake_runner())
        tap = EngineLifecycleUnmaskTap(glue)
        block = 8
        prior_active = np.array([0, 1, 1, 0, 1, 1, 1, 1], dtype=np.uint8)
        output_active = np.array([1, 1, 1, 0, 1, 1, 1, 1], dtype=np.uint8)
        proposals = np.array([11, 12, 13, 14, 15, 16, 17, 18], dtype=np.int64)
        valid_ids = np.array([1, 2, 3, 91, 92, 93, 94, 95, 96, 97, 98], dtype=np.int64)
        message = SimpleNamespace(
            seq_id=9,
            session_id=1,
            dllm_mask=prior_active,
            valid_ids=valid_ids,
            num_valid_ids=len(valid_ids),
            num_history_ids=3,
            dllm_block_length=block,
        )

        def update_running(running, batched_outputs, model_inputs):
            running[0].dllm_mask = output_active
            return "native-result"

        strategy = SimpleNamespace(update_running=update_running)
        outputs = SimpleNamespace(
            extra_outputs=SimpleNamespace(dllm_mask=torch.tensor(output_active)),
            next_token_ids=torch.tensor(proposals),
        )
        model_inputs = SimpleNamespace(is_decoding=True)
        tap.install(strategy)
        result = strategy.update_running([message], outputs, model_inputs)
        self.assertEqual(result, "native-result")
        self.assertEqual(len(tap.unmask_events), 1)
        event = tap.unmask_events[0]
        self.assertEqual(event.rid, "r0")
        self.assertEqual(event.absolute_positions, (3, 6))
        self.assertEqual(event.proposal_ids, (11, 14))
        self.assertEqual(event.accepted, (True, False))
        self.assertEqual(tap.errors, [])
        self.assertEqual(
            bridge.unmask_events,
            [((1, 9), (3, 6), (11, 14), (True, False))],
        )
        self.assertEqual(tap.errors, [])
        tap.uninstall()

    def test_sparse_canvas_only_settles_native_dense_offsets(self):
        from optimus_canvas import GemmaCanvas
        bridge = RecordingBridge()
        runner = fake_runner()
        runner._admissions[2] = runner._admissions[1]
        glue = EngineLifecycleGlue(bridge)
        glue.bind_runner(runner)
        tap = glue.unmask_tap
        messages = [SimpleNamespace(seq_id=i, session_id=i, num_history_ids=3,
                                   dllm_block_length=4, dllm_mask=np.zeros(4),
                                   valid_ids=np.arange(3), num_valid_ids=3) for i in (1, 2)]
        make = lambda i: GemmaCanvas(seed=i, vocab_size=256, block_size=4,
                                     output_cap=4, device="cpu")
        canvases = {i: make(i) for i in (1, 2)}
        def settle(identity, *, absolute_positions, proposal_ids, accepted):
            canvases[identity[0]].settle_evaluated_masks(
                torch.tensor(absolute_positions)-3, proposal_ids, accepted)
        bridge.settle_native_unmask = settle
        outputs = SimpleNamespace(
            extra_outputs=SimpleNamespace(dllm_mask=torch.tensor([[0, 0, 1, 0],[0, 0, 0, 0]])),
            next_token_ids=torch.arange(8))
        tap._emit_events(tap._snapshots(messages), messages, outputs, SimpleNamespace(
            is_decoding=True, processing_mask_dense_offsets=torch.tensor([2, 4])))
        self.assertEqual([e.absolute_positions for e in tap.unmask_events], [(5,), (3,)])
        for i, row, token, accepted in [(1, 2, 2, True), (2, 0, 4, False)]:
            expected = make(i)
            expected.settle_evaluated_masks(torch.tensor([row]), torch.tensor([token]),
                                            torch.tensor([accepted]))
            self.assertTrue(torch.equal(canvases[i].inputs(torch.arange(4)), expected.inputs(torch.arange(4))))
            self.assertTrue(torch.equal(canvases[i].generator.get_state(), expected.generator.get_state()))

    def test_native_all_unmasked_block_emits_engine_commit_event(self):
        bridge = RecordingBridge()
        glue = EngineLifecycleGlue(bridge)
        glue.bind_runner(fake_runner())
        tap = EngineLifecycleUnmaskTap(glue)
        block = 8
        prompt = np.array([1, 2, 3], dtype=np.int64)
        active = np.arange(10, 18, dtype=np.int64)
        valid_ids = np.concatenate((prompt, active))
        prior_active = np.ones(block, dtype=np.uint8)
        message = SimpleNamespace(
            seq_id=8,
            session_id=1,
            dllm_mask=prior_active,
            valid_ids=valid_ids,
            num_valid_ids=len(valid_ids),
            num_history_ids=3,
            dllm_block_length=block,
        )

        def update_running(running, batched_outputs, model_inputs):
            # The native sequence strategy promotes the completed block and
            # appends a fresh masked block.
            message.num_history_ids += block
            message.valid_ids = np.concatenate(
                (valid_ids, np.full(block, 99, dtype=np.int64))
            )
            message.dllm_mask = np.zeros(block, dtype=np.uint8)
            return None

        strategy = SimpleNamespace(update_running=update_running)
        outputs = SimpleNamespace(
            extra_outputs=SimpleNamespace(
                dllm_mask=torch.tensor(prior_active)
            ),
            next_token_ids=torch.tensor(active),
        )
        tap.install(strategy)
        strategy.update_running([message], outputs, SimpleNamespace(is_decoding=True))
        self.assertEqual(len(tap.commit_events), 1)
        event = tap.commit_events[0]
        self.assertEqual(event.block_start, 3)
        self.assertEqual(event.block_length, 8)
        self.assertEqual(event.token_ids, tuple(range(10, 18)))
        self.assertEqual(len(bridge.commits), 1)
        committed_ids, committed_positions = bridge.commits[0][1:]
        self.assertEqual(committed_ids, tuple(valid_ids.tolist()))
        self.assertEqual(committed_positions, tuple(range(len(valid_ids))))
        self.assertEqual(tap.errors, [])
        tap.uninstall()

    def test_mixed_prefill_and_aligned_prompt_use_physical_history(self):
        for prompt_len in (3, 8, 11):
            with self.subTest(prompt_len=prompt_len):
                prompt = tuple(range(prompt_len))
                glue = EngineLifecycleGlue(RecordingBridge())
                glue.bind_runner(fake_runner(prompt=prompt))
                tap = EngineLifecycleUnmaskTap(glue)
                end = ((prompt_len + 7) // 8) * 8
                prior = np.array([1] * prompt_len + [0] * (end-prompt_len))
                msg = SimpleNamespace(session_id=1, seq_id=9, num_history_ids=0,
                                      dllm_block_length=8, num_valid_ids=prompt_len,
                                      valid_ids=np.arange(prompt_len), dllm_mask=prior)
                snap = tap._snapshots([msg])
                out = SimpleNamespace(extra_outputs=SimpleNamespace(dllm_mask=torch.ones(8)),
                                      next_token_ids=torch.arange(end-8, end))
                msg.num_valid_ids, msg.valid_ids, msg.num_history_ids = end, np.arange(end), end-8
                tap._emit_events(snap, [msg], out, SimpleNamespace(is_decoding=False))
                if prompt_len != end:
                    self.assertEqual(tap.unmask_events[0].absolute_positions, tuple(range(prompt_len, end)))
                self.assertFalse(tap.commit_events)
                msg.dllm_mask = np.ones(8)
                snap = tap._snapshots([msg])
                msg.num_history_ids = end
                out.extra_outputs.dllm_mask = torch.full((8,), 2)
                tap._emit_events(snap, [msg], out, SimpleNamespace(is_decoding=True))
                self.assertEqual(len(tap.commit_events), int(prompt_len != end))

    def test_bridge_reports_once_through_fifo_decoder_bridge_contract(self):
        tap = fifo.ModelForwardTap(require_controller=False)
        records = []
        tap._current_index = 0
        bridge = SimpleNamespace(
            _forward_tap=None,
            _reported_forwards=set(),
        )

        def report_decoder(step):
            records.append(step)

        tap.report_decoder = report_decoder
        from optimus_gemma_model_bridge import OptimusGemmaModelBridge

        # Bind the unbound contract method to a lightweight stand-in: this
        # checks the exact FIFO report interface, not model construction.
        OptimusGemmaModelBridge.attach(bridge, tap)
        OptimusGemmaModelBridge._report_decoder(
            bridge,
            phase="decode",
            decoder_rows=17,
            encoder_rows=0,
            m2t=5,
            rows_by_seq={7: 10, 8: 7},
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].phase, "decode")
        self.assertEqual(records[0].decoder_rows, 17)
        self.assertEqual(records[0].encoder_rows, 0)
        self.assertEqual(records[0].m2t, 5)
        self.assertEqual(records[0].rows_by_seq, {7: 10, 8: 7})

        # A phase boundary re-attaches the same tap after FIFO reset.  Index 0
        # may be reused, but must produce a second DecoderStep.
        OptimusGemmaModelBridge.attach(bridge, tap)
        bridge._forward_tap._current_index = 0
        OptimusGemmaModelBridge._report_decoder(
            bridge,
            phase="prefill",
            decoder_rows=8,
            encoder_rows=8,
            rows_by_seq={7: 5, 8: 3},
        )
        self.assertEqual(len(records), 2)
        self.assertEqual(records[1].phase, "prefill")
        self.assertEqual(records[1].rows_by_seq, {7: 5, 8: 3})

        outside = SimpleNamespace(
            _forward_tap=None,
            _reported_forwards=set(),
        )
        OptimusGemmaModelBridge.attach(outside, tap)
        outside._forward_tap = tap
        outside._forward_tap._current_index = None
        from optimus_gemma_model_bridge import OptimusGemmaModelBridgeError
        with self.assertRaises(OptimusGemmaModelBridgeError):
            OptimusGemmaModelBridge._report_decoder(
                outside,
                phase="decode",
                decoder_rows=1,
            )


if __name__ == "__main__":
    unittest.main()
