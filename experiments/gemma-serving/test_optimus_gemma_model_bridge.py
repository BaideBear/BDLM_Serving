"""No-GPU tests for the native Optimus Gemma model bridge."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def load_bridge():
    """Import the outer bridge in a temporary model-slot package layout."""
    root = Path(tempfile.mkdtemp(prefix="optimus-model-bridge-pkg-"))
    pkg = root / "bridge_pkg"
    (pkg / "utils").mkdir(parents=True)
    for path in (
        pkg / "__init__.py",
        pkg / "utils/__init__.py",
    ):
        path.write_text("")
    (pkg / "utils/cudagraph.py").write_text("class CudaGraphMixin:\n    pass\n")
    copies = {
        HERE / "optimus_diffusion_gemma_adapter.py": pkg / "diffusion_gemma.py",
        HERE / "optimus_packed.py": pkg / "packed_batch.py",
        HERE / "optimus_canvas.py": pkg / "optimus_canvas.py",
        HERE / "optimus_gemma_encoder.py": pkg / "optimus_gemma_encoder.py",
        HERE / "optimus_gemma_state.py": pkg / "optimus_gemma_state.py",
        HERE / "optimus_request_identity.py": pkg / "optimus_request_identity.py",
        HERE / "optimus_gemma_packed_wave_kv.py": (
            pkg / "optimus_gemma_packed_wave_kv.py"
        ),
        HERE.parent / "t2t/serving_slots/gemma_wave_kv.py": (
            pkg / "gemma_wave_kv.py"
        ),
        HERE / "optimus_gemma_model_bridge.py": (
            pkg / "optimus_gemma_model_bridge.py"
        ),
    }
    for source, destination in copies.items():
        shutil.copy(source, destination)
    sys.path.insert(0, str(root))
    import bridge_pkg.optimus_gemma_model_bridge as bridge_module
    return bridge_module


@contextmanager
def cpu_grouped_mm():
    """Use Transformers' loop fallback for CUDA-only grouped MoE on CPU."""
    try:
        import transformers.integrations.moe as moe
        original = moe._grouped_mm

        def fallback(input, weight, offs=None):
            return torch.ops.transformers.grouped_mm_fallback(
                input, weight, offs=offs
            )

        moe._grouped_mm = fallback
    except ImportError:
        original = None
    try:
        yield
    finally:
        if original is not None:
            moe._grouped_mm = original


class OptimusGemmaModelBridgeTest(unittest.TestCase):
    def test_outer_registration_contract_without_main_adapter_edit(self):
        bridge_module = load_bridge()
        self.assertTrue(issubclass(
            bridge_module.OptimusGemmaModelBridge,
            bridge_module.ModelSlot,
        ))
        target = bridge_module.model_registration_target()
        self.assertEqual(
            target,
            "lmdeploy.pytorch.models.optimus_gemma_model_bridge."
            "OptimusGemmaModelBridge",
        )
        self.assertNotIn("controller", target)

    def test_request_local_canvas_uses_native_mask_proposal_and_acceptance(self):
        bridge_module = load_bridge()
        from bridge_pkg.optimus_canvas import GemmaCanvas

        canvas = GemmaCanvas(
            seed=17,
            vocab_size=32,
            block_size=8,
            output_cap=16,
            device="cpu",
        )
        rows = torch.tensor([0, 2, 5], dtype=torch.long)
        original = canvas.inputs(rows).clone()
        proposal = torch.tensor([11, 12, 13], dtype=torch.long)
        accepted = torch.tensor([True, False, True])
        canvas.settle_evaluated_masks(rows, proposal, accepted)
        self.assertFalse(torch.equal(original, canvas.inputs(rows)))
        settled = canvas.inputs(rows)
        self.assertEqual(int(settled[0]), 11)
        self.assertEqual(int(settled[2]), 13)
        self.assertNotEqual(int(settled[1]), 12)
        self.assertTrue(torch.isfinite(settled).all())

    @unittest.skipIf(
        __import__("importlib").util.find_spec(
            "transformers"
        ) is None
        or getattr(
            __import__("transformers", fromlist=[""]),
            "DiffusionGemmaForBlockDiffusion",
            None,
        ) is None,
        "actual Transformers DiffusionGemma implementation unavailable",
    )
    def test_registered_slot_prefill_decode_sparse_self_kv_and_commit(self):
        bridge_module = load_bridge()
        from transformers import DiffusionGemmaConfig, DiffusionGemmaTextConfig

        try:
            from transformers.models.gemma4.configuration_gemma4 import (
                Gemma4VisionConfig,
            )
        except ImportError:
            self.skipTest("native Transformers lacks Gemma4VisionConfig")
        text_config = DiffusionGemmaTextConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            moe_intermediate_size=16,
            num_experts=2,
            top_k_experts=1,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_global_key_value_heads=1,
            head_dim=8,
            global_head_dim=8,
            layer_types=["sliding_attention", "full_attention"],
            sliding_window=12,
            rope_parameters={
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
            },
            use_bidirectional_attention="vision",
            final_logit_softcapping=30.0,
        )
        vision_config = Gemma4VisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            patch_size=4,
            position_embedding_size=64,
        )
        config = DiffusionGemmaConfig(
            canvas_length=256,
            text_config=text_config,
            vision_config=vision_config,
        )
        config._attn_implementation = "sdpa"
        bridge = bridge_module.OptimusGemmaModelBridge(
            config,
            SimpleNamespace(build_ctx=SimpleNamespace(dllm_config=None)),
            block_length=8,
            output_cap=32,
            dtype=torch.float32,
            device="cpu",
        ).eval()
        identity = (1234, 7)
        meta = {bridge_module.IDENTITY_KEY: identity}
        prompt_ids = torch.tensor([[10, 11, 12]], dtype=torch.long)
        prompt_positions = torch.arange(3, dtype=torch.long).unsqueeze(0)

        with cpu_grouped_mm():
            prefill = bridge.prefill_native(
                identity=identity,
                token_ids=prompt_ids,
                engine_positions=prompt_positions,
                attention_mask=torch.ones_like(prompt_ids),
                seed=91,
            )
            self.assertEqual(prefill.rid, "1234:7")
            self.assertEqual(prefill.lifecycle_receipt.prompt_token_count, 3)
            self.assertEqual(
                int(prefill.encoder_receipt.cache.get_seq_length()), 3
            )
            self.assertEqual(bridge.prompt_length(identity), 3)
            self.assertEqual(bridge.active_block_origin(identity), 3)
            canvas_ids = bridge.canvas_inputs(identity, (0, 1, 2))
            self.assertEqual(tuple(canvas_ids.shape), (3,))

            def decode(relative_rows):
                rows = torch.tensor(relative_rows, dtype=torch.long)
                context = SimpleNamespace(
                    model_metas=[dict(meta)],
                    input_ids=bridge.canvas_inputs(identity, rows).unsqueeze(0),
                    position_ids=(rows + 3).unsqueeze(0),
                    q_seqlens=[len(relative_rows)],
                    q_start_loc=[0],
                    history_lengths=[3],
                    block_offsets=None,
                    attn_metadata=None,
                    decoder_attention_mask=None,
                    cache_config=SimpleNamespace(block_size=1),
                )
                prepared = bridge.prepare_inputs_for_generation(
                    prefill.encoder_receipt.cache,
                    context=context,
                )
                self.assertEqual(
                    int(prepared["past_key_values"].get_seq_length()),
                    int(prefill.encoder_receipt.cache.get_seq_length()),
                )
                with torch.inference_mode(), cpu_grouped_mm():
                    hidden = bridge.forward(**prepared)
                    logits = bridge.get_logits(hidden)
                self.assertEqual(tuple(logits.shape), (1, len(rows), 64))
                return prepared, logits

            first_prepared, first_logits = decode((0, 1, 2))
            self.assertIsNone(first_prepared["self_conditioning_logits"])
            bank = bridge.ensure_bank(identity)
            self.assertEqual(bank.live, [3, 4, 5])
            self.assertTrue(torch.isfinite(first_logits).all())

            # Native unmask results are inputs only; no confidence threshold or
            # acceptance decision is made here.
            bridge.settle_native_unmask(
                identity,
                absolute_positions=torch.tensor([3, 5], dtype=torch.long),
                proposal_ids=torch.tensor([21, 23], dtype=torch.long),
                accepted=torch.tensor([True, True]),
            )

            second_prepared, second_logits = decode((0, 2))
            self.assertIsNotNone(second_prepared["self_conditioning_logits"])
            self.assertEqual(
                second_prepared["self_conditioning_mask"].tolist(),
                [[True, True]],
            )
            self.assertEqual(bank.live, [3, 4, 5])
            self.assertTrue(torch.isfinite(second_logits).all())

            # Perturb a prior computed resident row that is *not* selected in
            # this sparse wave.  The selected output changes, proving WaveKV
            # reads prior computed positions rather than only current Q.
            with torch.inference_mode():
                saved_key = bank.buffers[0][0][..., 1, :].clone()
                bank.buffers[0][0][..., 1, :] += 0.25
                _, perturbed_logits = decode((0, 2))
                bank.buffers[0][0][..., 1, :] = saved_key
            drift = float(
                (second_logits - perturbed_logits).abs().max()
            )
            self.assertGreater(drift, 0.0)

            full_ids = torch.cat(
                (
                    prompt_ids,
                    bridge.canvas_inputs(identity, range(8)).unsqueeze(0),
                ),
                dim=1,
            )
            full_positions = torch.arange(11, dtype=torch.long)
            with cpu_grouped_mm():
                commit = bridge.commit_native_block(
                    identity=identity,
                    full_encoder_token_ids=full_ids.flatten(),
                    full_engine_positions=full_positions,
                )
            self.assertEqual(commit.rid, "1234:7")
            self.assertEqual(commit.lifecycle_receipt.block_index, 0)
            self.assertEqual(
                int(commit.encoder_receipt.cache.get_seq_length()), 11
            )
            self.assertEqual(
                bridge.lifecycle.committed_block_count(commit.rid), 1
            )
            self.assertEqual(bridge.active_block_origin(identity), 11)
            self.assertEqual(bank.live, [])


    @unittest.skipIf(
        __import__("importlib").util.find_spec(
            "transformers"
        ) is None
        or getattr(
            __import__("transformers", fromlist=[""]),
            "DiffusionGemmaForBlockDiffusion",
            None,
        ) is None,
        "actual Transformers DiffusionGemma implementation unavailable",
    )
    def test_packed_multi_rid_matches_independent_requests_and_keeps_ownership(self):
        bridge_module = load_bridge()
        from transformers import DiffusionGemmaConfig, DiffusionGemmaTextConfig
        from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig

        text_config = DiffusionGemmaTextConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            moe_intermediate_size=16,
            num_experts=2,
            top_k_experts=1,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_global_key_value_heads=1,
            head_dim=8,
            global_head_dim=8,
            layer_types=["sliding_attention", "full_attention"],
            sliding_window=12,
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
            },
            use_bidirectional_attention="vision",
            final_logit_softcapping=30.0,
        )
        vision_config = Gemma4VisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            patch_size=4,
            position_embedding_size=64,
        )
        config = DiffusionGemmaConfig(
            canvas_length=256,
            text_config=text_config,
            vision_config=vision_config,
        )
        config._attn_implementation = "sdpa"
        torch.manual_seed(8128)
        packed_bridge = bridge_module.OptimusGemmaModelBridge(
            config,
            SimpleNamespace(build_ctx=SimpleNamespace(dllm_config=None)),
            block_length=8,
            output_cap=32,
            dtype=torch.float32,
            device="cpu",
        ).eval()
        independent_bridge = bridge_module.OptimusGemmaModelBridge(
            config,
            SimpleNamespace(build_ctx=SimpleNamespace(dllm_config=None)),
            block_length=8,
            output_cap=32,
            dtype=torch.float32,
            device="cpu",
        ).eval()
        # Independent comparison must exercise the same weights, not a second
        # random initialization.
        independent_bridge.load_state_dict(packed_bridge.state_dict())
        identities = ((700, 1), (700, 2))
        prompts = (
            torch.tensor([[10, 11]], dtype=torch.long),
            torch.tensor([[20, 21, 22]], dtype=torch.long),
        )
        seeds = (101, 202)
        with cpu_grouped_mm():
            packed_prefills = []
            for identity, tokens, seed in zip(identities, prompts, seeds):
                packed_prefills.append(
                    packed_bridge.prefill_native(
                        identity=identity,
                        token_ids=tokens,
                        engine_positions=torch.arange(
                            tokens.shape[1], dtype=torch.long
                        ).unsqueeze(0),
                        attention_mask=torch.ones_like(tokens),
                        seed=seed,
                    )
                )
            independent_prefills = []
            for identity, tokens, seed in zip(identities, prompts, seeds):
                independent_prefills.append(
                    independent_bridge.prefill_native(
                        identity=identity,
                        token_ids=tokens,
                        engine_positions=torch.arange(
                            tokens.shape[1], dtype=torch.long
                        ).unsqueeze(0),
                        attention_mask=torch.ones_like(tokens),
                        seed=seed,
                    )
                )

        self.assertNotEqual(
            packed_bridge.canvas_inputs(identities[0], (0,)).tolist(),
            packed_bridge.canvas_inputs(identities[1], (0,)).tolist(),
        )
        self.assertEqual(
            [
                item.lifecycle_receipt.prompt_token_count
                for item in packed_prefills
            ],
            [2, 3],
        )

        first_rows = ((0, 1, 3), (0, 2))
        second_rows = ((1, 3), (1, 2))

        def packed_decode(rows_by_request):
            q_lengths = [len(rows) for rows in rows_by_request]
            input_rows = []
            position_rows = []
            histories = []
            for identity, rows in zip(identities, rows_by_request):
                origin = packed_bridge.active_block_origin(identity)
                canvas_rows = packed_bridge.canvas_inputs(identity, rows)
                input_rows.extend(canvas_rows.tolist())
                position_rows.extend(origin + row for row in rows)
                histories.append(packed_bridge.prompt_length(identity))
            context = SimpleNamespace(
                model_metas=[
                    {bridge_module.IDENTITY_KEY: identity}
                    for identity in identities
                ],
                input_ids=torch.tensor(input_rows, dtype=torch.long).unsqueeze(0),
                position_ids=torch.tensor(position_rows, dtype=torch.long).unsqueeze(0),
                q_seqlens=q_lengths,
                q_start_loc=[0, q_lengths[0]],
                history_lengths=histories,
                block_offsets=None,
                decoder_attention_mask=None,
                attn_metadata=None,
                cache_config=SimpleNamespace(block_size=1),
            )
            requested_positions = tuple(position_rows)
            with cpu_grouped_mm():
                prepared = packed_bridge.prepare_inputs_for_generation(None, context=context)
                self.assertEqual(prepared["q_seqlens"], q_lengths)
                self.assertEqual(
                    tuple(prepared["_optimus_plan"].positions.tolist()),
                    requested_positions,
                )
                self.assertEqual(
                    int(prepared["past_key_values"].get_seq_length()),
                    sum(histories),
                )
                with torch.inference_mode():
                    hidden = packed_bridge.forward(**prepared)
                    logits = packed_bridge.get_logits(hidden)
            stats = packed_bridge.last_packed_stats
            self.assertEqual(stats["mode"], "packed_varlen")
            self.assertEqual(stats["batch"], 2)
            self.assertEqual(stats["physical_compute_rows"], sum(q_lengths))
            self.assertEqual(stats["padded_rows"], 0)
            self.assertFalse(stats["padding_present"])
            self.assertFalse(stats["kv_padding_present"])
            self.assertEqual(stats["kv_rows"], sum(histories))
            return logits

        def independent_decode(rows_by_request):
            outputs = []
            for identity, rows in zip(identities, rows_by_request):
                origin = independent_bridge.active_block_origin(identity)
                context = SimpleNamespace(
                    model_metas=[{bridge_module.IDENTITY_KEY: identity}],
                    input_ids=independent_bridge.canvas_inputs(
                        identity, rows
                    ).unsqueeze(0),
                    position_ids=torch.tensor(
                        [origin + row for row in rows], dtype=torch.long
                    ).unsqueeze(0),
                    q_seqlens=[len(rows)],
                    q_start_loc=[0],
                    history_lengths=[independent_bridge.prompt_length(identity)],
                    block_offsets=None,
                    decoder_attention_mask=None,
                    attn_metadata=None,
                    cache_config=SimpleNamespace(block_size=1),
                )
                with cpu_grouped_mm():
                    prepared = independent_bridge.prepare_inputs_for_generation(
                        None,
                        context=context,
                    )
                    with torch.inference_mode():
                        hidden = independent_bridge.forward(**prepared)
                        outputs.append(independent_bridge.get_logits(hidden)[0])
            return outputs

        with cpu_grouped_mm():
            packed_first = packed_decode(first_rows)
            independent_first = independent_decode(first_rows)
        self.assertEqual(tuple(packed_first.shape), (1, 5, 64))
        for index, output in enumerate(independent_first):
            torch.testing.assert_close(
                packed_first[0],
                torch.cat(independent_first, dim=0),
                rtol=0,
                atol=2e-5,
            )
        bank_a = packed_bridge.ensure_bank(identities[0])
        bank_b = packed_bridge.ensure_bank(identities[1])
        self.assertEqual(bank_a.live, [2, 3, 5])
        self.assertEqual(bank_b.live, [3, 5])
        # Workload-affordable guard: refuse a mask above budget before any
        # HF allocation instead of serializing requests behind the caller's
        # back or risking OOM.
        original_budget = packed_bridge.mask_element_budget
        packed_bridge.mask_element_budget = 1
        with self.assertRaisesRegex(
            bridge_module.OptimusGemmaModelBridgeError,
            "packed resident mask",
        ):
            packed_decode(second_rows)
        packed_bridge.mask_element_budget = original_budget

        with cpu_grouped_mm():
            packed_second = packed_decode(second_rows)
            independent_second = independent_decode(second_rows)
        torch.testing.assert_close(
            packed_second[0],
            torch.cat(independent_second, dim=0),
            rtol=0,
            atol=2e-5,
        )
        self.assertEqual(bank_a.live, [2, 3, 5])
        self.assertEqual(bank_b.live, [3, 4, 5])
        # Native sparse rows stayed in engine order; refreshed rows are legal
        # in a later wave and reuse resident K/V rather than being rejected.
        refreshed_a = {row + 2 for row in second_rows[0]}
        refreshed_b = {row + 3 for row in second_rows[1]}
        self.assertTrue(refreshed_a.issubset(bank_a.live))
        self.assertTrue(refreshed_b.issubset(bank_b.live))

        # Ownership: perturb only B's current native token.  A must not move;
        # B must move.  This checks the block-diagonal packed mask, not merely
        # state partitioning.
        q_lengths = [2, 2]
        input_a = packed_bridge.canvas_inputs(identities[0], second_rows[0])
        input_b = packed_bridge.canvas_inputs(identities[1], second_rows[1])
        perturbed_b = input_b.clone()
        perturbed_b[1] = (int(perturbed_b[1]) + 7) % 64
        position_a = [2 + row for row in second_rows[0]]
        position_b = [4 + row for row in second_rows[1]]
        context = SimpleNamespace(
            model_metas=[
                {bridge_module.IDENTITY_KEY: identities[0]},
                {bridge_module.IDENTITY_KEY: identities[1]},
            ],
            input_ids=torch.cat((input_a, perturbed_b)).unsqueeze(0),
            position_ids=torch.tensor(
                position_a + position_b, dtype=torch.long
            ).unsqueeze(0),
            q_seqlens=q_lengths,
            q_start_loc=[0, 2],
            history_lengths=[2, 3],
            block_offsets=None,
            decoder_attention_mask=None,
            attn_metadata=None,
            cache_config=SimpleNamespace(block_size=1),
        )
        with cpu_grouped_mm(), torch.inference_mode():
            prepared = packed_bridge.prepare_inputs_for_generation(None, context=context)
            perturbed = packed_bridge.get_logits(packed_bridge.forward(**prepared))
        a_drift = float((packed_second[0, :2] - perturbed[0, :2]).abs().max())
        b_drift = float((packed_second[0, 2:] - perturbed[0, 2:]).abs().max())
        self.assertLessEqual(a_drift, 1e-5)
        self.assertGreater(b_drift, 1e-5)



    @unittest.skipIf(
        __import__("importlib").util.find_spec(
            "transformers"
        ) is None
        or getattr(
            __import__("transformers", fromlist=[""]),
            "DiffusionGemmaForBlockDiffusion",
            None,
        ) is None,
        "actual Transformers DiffusionGemma implementation unavailable",
    )
    def test_mixed_prefill_suffix_logits_match_independent_then_first_decode(self):
        bridge_module = load_bridge()
        from transformers import DiffusionGemmaConfig, DiffusionGemmaTextConfig
        from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig

        text_config = DiffusionGemmaTextConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            moe_intermediate_size=16,
            num_experts=2,
            top_k_experts=1,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_global_key_value_heads=1,
            head_dim=8,
            global_head_dim=8,
            layer_types=["sliding_attention", "full_attention"],
            sliding_window=12,
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
            },
            use_bidirectional_attention="vision",
            final_logit_softcapping=30.0,
        )
        vision_config = Gemma4VisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            patch_size=4,
            position_embedding_size=64,
        )
        config = DiffusionGemmaConfig(
            canvas_length=256,
            text_config=text_config,
            vision_config=vision_config,
        )
        config._attn_implementation = "sdpa"
        torch.manual_seed(4242)
        mixed = bridge_module.OptimusGemmaModelBridge(
            config,
            SimpleNamespace(build_ctx=SimpleNamespace(dllm_config=None)),
            block_length=8,
            output_cap=32,
            dtype=torch.float32,
            device="cpu",
        ).eval()
        single = bridge_module.OptimusGemmaModelBridge(
            config,
            SimpleNamespace(build_ctx=SimpleNamespace(dllm_config=None)),
            block_length=8,
            output_cap=32,
            dtype=torch.float32,
            device="cpu",
        ).eval()
        single.load_state_dict(mixed.state_dict())
        single.eval()

        identities = ((810, 1), (810, 2))
        prompts = (
            torch.tensor([[1, 2, 3]], dtype=torch.long),
            torch.tensor([[4, 5, 6, 7, 8]], dtype=torch.long),
        )
        # Real LMDeploy DLLM placeholder rows.  The bridge must replace them
        # with same-seed Gemma vocabulary canvas IDs before the HF model.
        suffixes = (
            torch.zeros((1, 5), dtype=torch.long),
            torch.zeros((1, 3), dtype=torch.long),
        )
        seeds = (81, 82)
        prompt_lengths = [3, 5]
        lengths = [8, 8]

        reports = []
        forward_tap = SimpleNamespace(
            _current_index=0,
            report_decoder=lambda step: reports.append(step),
        )
        mixed.attach(forward_tap)

        def offer(bridge_obj, index, seed):
            prompt = prompts[index].flatten().tolist()
            suffix = suffixes[index].flatten().tolist()
            bridge_obj.offer_engine_prefill(
                identities[index],
                SimpleNamespace(
                    true_prompt_ids=tuple(prompt),
                    dispatched_count=len(prompt) + len(suffix),
                    mask_suffix_count=len(suffix),
                    suffix_dllm_mask=tuple([0] * len(suffix)),
                    seed=seed,
                ),
            )

        def mixed_context():
            all_ids = torch.cat((prompts[0], suffixes[0], prompts[1], suffixes[1]), dim=1)
            all_positions = torch.cat(
                (
                    torch.arange(8, dtype=torch.long),
                    torch.arange(8, dtype=torch.long),
                ),
                dim=0,
            ).unsqueeze(0)
            return SimpleNamespace(
                model_metas=[
                    {bridge_module.IDENTITY_KEY: identity}
                    for identity in identities
                ],
                input_ids=all_ids,
                position_ids=all_positions,
                attention_mask=None,  # Native StepContext omits it for equal-length packed rows.
                q_seqlens=lengths,
                q_start_loc=[0, 8],
                history_lengths=[0, 0],
                block_offsets=None,
                attn_metadata=SimpleNamespace(block_offsets=torch.empty(0, dtype=torch.int32)),
                cache_config=SimpleNamespace(block_size=1),
                is_decoding=False,
            )

        with cpu_grouped_mm():
            offer(mixed, 0, seeds[0])
            offer(mixed, 1, seeds[1])
            context = mixed_context()
            prepared = mixed.prepare_inputs_for_generation(None, context=context)
            self.assertIs(prepared["attn_metadata"], context.attn_metadata)
            self.assertEqual(prepared["q_seqlens"], [5, 3])
            self.assertEqual(prepared["q_start_loc"], [0, 5])
            self.assertEqual(
                int(prepared["past_key_values"].get_seq_length()), 8
            )
            self.assertEqual(
                tuple(prepared["position_ids"].flatten().tolist()),
                (3, 4, 5, 6, 7, 5, 6, 7),
            )
            expected_canvas = torch.cat(
                (
                    mixed.canvas_inputs(identities[0], range(5)),
                    mixed.canvas_inputs(identities[1], range(3)),
                ),
                dim=0,
            ).unsqueeze(0)
            self.assertEqual(
                tuple(prepared["input_ids"].flatten().tolist()),
                tuple(expected_canvas.flatten().tolist()),
            )
            self.assertNotEqual(
                tuple(prepared["input_ids"].flatten().tolist()),
                tuple(torch.zeros((1, 8), dtype=torch.long).flatten().tolist()),
            )
            proof = mixed.hf_kv_ownership_proof()
            self.assertEqual(proof["declared_owner"], "hf")
            self.assertFalse(proof["last_paged_kv_audit"]["native_cache_forwarded"])
            self.assertFalse(proof["last_paged_kv_audit"]["block_table_forwarded"])
            self.assertEqual(
                proof["last_paged_kv_audit"]["hf_cache_source"],
                "packed_lifecycle_dynamic_cache",
            )
            mixed_hidden = mixed.forward(**prepared)
            with self.assertRaisesRegex(bridge_module.OptimusGemmaModelBridgeError,
                                        "original block-tail rows"):
                mixed.get_logits(mixed_hidden.flip([1]))
            mixed_logits = mixed.get_logits(mixed_hidden[0][None])

        self.assertEqual(tuple(mixed_hidden.shape), (1, 16, 16))
        self.assertEqual(tuple(mixed_logits.shape), (1, 16, 64))
        self.assertTrue(torch.count_nonzero(mixed_hidden[0, :3]).item() == 0)
        self.assertTrue(torch.count_nonzero(mixed_hidden[0, 8:13]).item() == 0)
        self.assertTrue(torch.count_nonzero(mixed_logits[0, 8:]).item() > 0)
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0].phase, "prefill")
        self.assertEqual(reports[0].decoder_rows, 8)
        self.assertEqual(reports[0].encoder_rows, 8)
        self.assertIsNone(reports[0].m2t)
        self.assertEqual(reports[0].rows_by_seq, {1: 5, 2: 3})
        stats = mixed.last_packed_stats
        self.assertEqual(stats["mode"], "packed_varlen")
        self.assertEqual(stats["batch"], 2)
        self.assertEqual(stats["useful_rows"], 8)
        self.assertEqual(stats["physical_compute_rows"], 8)
        self.assertEqual(stats["padded_rows"], 0)
        self.assertFalse(stats["padding_present"])

        # Independent one-request contexts use the same weights, seed, prompt,
        # suffix rows, positions, and order.
        single_logits = []
        with cpu_grouped_mm():
            for index in range(2):
                offer(single, index, seeds[index])
                context = SimpleNamespace(
                    model_metas=[{bridge_module.IDENTITY_KEY: identities[index]}],
                    input_ids=torch.cat(
                        (prompts[index], suffixes[index]), dim=1
                    ),
                    position_ids=torch.arange(
                        lengths[index], dtype=torch.long
                    ).unsqueeze(0),
                    attention_mask=torch.ones(
                        (1, lengths[index]), dtype=torch.long
                    ),
                    q_seqlens=[lengths[index]],
                    q_start_loc=[0],
                    history_lengths=[0],
                    block_offsets=None,
                    attn_metadata=None,
                    cache_config=SimpleNamespace(block_size=1),
                    is_decoding=False,
                )
                prepared = single.prepare_inputs_for_generation(None, context=context)
                hidden = single.forward(**prepared)
                output = single.get_logits(hidden)
                single_logits.append(output[0, prompt_lengths[index]:])

        torch.testing.assert_close(
            mixed_logits[0, 3:8], single_logits[0], rtol=0, atol=2e-5
        )
        torch.testing.assert_close(
            mixed_logits[0, 13:], single_logits[1], rtol=0, atol=2e-5
        )

        # Cross to the first sparse decode.  Prefill suffix logits have already
        # populated request-scoped self-conditioning.
        decode_rows = ((0, 2), (1, 2))
        decode_q = [2, 2]
        sampling_rows = torch.tensor([1, 3])
        # Real decode contexts also carry DLLM placeholders plus paged-block
        # sentinels.  Neither may become Gemma model input or HF cache input.
        decode_ids = torch.zeros((1, 4), dtype=torch.long)
        decode_positions = torch.tensor(
            [3, 5, 6, 7], dtype=torch.long
        ).unsqueeze(0)
        context = SimpleNamespace(
            model_metas=[
                {bridge_module.IDENTITY_KEY: identity}
                for identity in identities
            ],
            input_ids=decode_ids,
            source_inputs=SimpleNamespace(processing_mask_row_indices=sampling_rows),
            block_offsets=torch.tensor([[-1, -1], [-1, -1]], dtype=torch.long),
            position_ids=decode_positions,
            q_seqlens=decode_q,
            q_start_loc=[0, 2],
            history_lengths=torch.tensor(prompt_lengths),
            decoder_attention_mask=None,
            attn_metadata=None,
            cache_config=SimpleNamespace(block_size=1),
            is_decoding=True,
        )
        with cpu_grouped_mm(), torch.inference_mode():
            # The next FIFO phase re-attaches the same decoder bridge.  FIFO
            # reset_counters clears its records, so native forward index 0 may
            # be reused; bridge attach must reset dedup state.
            mixed.attach(forward_tap)
            forward_tap._current_index = 0
            native_paged_cache = [SimpleNamespace(sentinel_block_id=-1)]
            prepared = mixed.prepare_inputs_for_generation(
                native_paged_cache,
                context=context,
            )
            self.assertIsNotNone(prepared["self_conditioning_logits"])
            self.assertEqual(
                prepared["self_conditioning_mask"].tolist(),
                [[True, True, True, True]],
            )
            expected_decode_canvas = torch.cat(
                (
                    mixed.canvas_inputs(identities[0], [0, 2]),
                    mixed.canvas_inputs(identities[1], [1, 2]),
                ),
                dim=0,
            ).unsqueeze(0)
            self.assertTrue(torch.equal(prepared["input_ids"], expected_decode_canvas))
            self.assertIsNone(prepared["block_offsets"])
            proof = mixed.hf_kv_ownership_proof()
            self.assertTrue(proof["last_paged_kv_audit"]["native_cache_seen"])
            self.assertEqual(
                proof["last_paged_kv_audit"]["native_cache_type"],
                "list",
            )
            self.assertFalse(
                proof["last_paged_kv_audit"]["native_cache_forwarded"]
            )
            self.assertEqual(proof["last_paged_kv_audit"]["paged_sentinel_count"], 4)
            self.assertFalse(proof["last_paged_kv_audit"]["block_table_forwarded"])
            self.assertFalse(proof["paged_sentinels_forwarded"])
            decode_hidden = mixed.forward(**prepared)
            with self.assertRaisesRegex(Exception, "processing_mask_row_indices"):
                mixed.get_logits(decode_hidden.index_select(1, torch.tensor([0, 2])))
            decode_logits = mixed.get_logits(decode_hidden.index_select(1, sampling_rows))
        self.assertEqual(tuple(decode_logits.shape), (1, 2, 64))
        self.assertTrue(torch.isfinite(decode_logits).all())
        self.assertEqual(mixed.last_packed_stats["physical_compute_rows"], 4)
        self.assertEqual(mixed.last_packed_stats["padded_rows"], 0)
        self.assertEqual(len(reports), 2)
        self.assertEqual(reports[1].phase, "decode")
        self.assertEqual(reports[1].decoder_rows, 4)
        self.assertEqual(reports[1].encoder_rows, 0)
        self.assertIsNone(reports[1].m2t)
        self.assertEqual(reports[1].rows_by_seq, {1: 2, 2: 2})



        # The first sparse decode must also equal independent one-request
        # decodes on the same weights and the same prefill-established state.
        independent_decode_logits = []
        with cpu_grouped_mm(), torch.inference_mode():
            for index, rows in enumerate(decode_rows):
                context = SimpleNamespace(
                    model_metas=[{bridge_module.IDENTITY_KEY: identities[index]}],
                    input_ids=suffixes[index][0, list(rows)].unsqueeze(0),
                    position_ids=torch.tensor(
                        [prompt_lengths[index] + row for row in rows],
                        dtype=torch.long,
                    ).unsqueeze(0),
                    q_seqlens=[len(rows)],
                    q_start_loc=[0],
                    history_lengths=[prompt_lengths[index]],
                    block_offsets=None,
                    decoder_attention_mask=None,
                    attn_metadata=None,
                    cache_config=SimpleNamespace(block_size=1),
                    is_decoding=True,
                )
                prepared = single.prepare_inputs_for_generation(
                    None,
                    context=context,
                )
                hidden = single.forward(**prepared)
                independent_decode_logits.append(single.get_logits(hidden)[0])
        torch.testing.assert_close(
            decode_logits[0],
            torch.cat(independent_decode_logits, dim=0).index_select(0, sampling_rows),
            rtol=0,
            atol=2e-5,
        )


if __name__ == "__main__":
    unittest.main()
