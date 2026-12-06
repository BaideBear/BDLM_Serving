import unittest
from unittest import mock

import torch


def transformers_diffusion_gemma():
    try:
        import transformers
        from transformers import DiffusionGemmaForBlockDiffusion
        return transformers, DiffusionGemmaForBlockDiffusion
    except ImportError:
        return None, None


class OptimusGemmaEncoderTest(unittest.TestCase):
    def test_input_normalization_keeps_device(self):
        from optimus_gemma_encoder import _one_tensor
        source = torch.empty((1, 8), device="meta", dtype=torch.int32)
        normalized = _one_tensor(source, source="embedding input")
        self.assertEqual(normalized.device, source.device)
        self.assertEqual(normalized.dtype, torch.long)

    def test_identity_helper_is_required_not_guessed(self):
        from optimus_gemma_encoder import (
            OptimusGemmaEncoderError,
            OptimusGemmaEncoderKVBridge,
        )
        bridge = object.__new__(OptimusGemmaEncoderKVBridge)
        with self.assertRaises(OptimusGemmaEncoderError):
            bridge._identity(None, model_metas=[{"wrong": (1, 2)}])
        self.assertEqual(bridge._identity((1, 2)), (1, 2))

    @unittest.skipIf(transformers_diffusion_gemma()[1] is None,
                     "actual Transformers DiffusionGemma implementation unavailable")
    def test_actual_transformers_prompt_commit_and_packed_reads(self):
        _, DiffusionGemmaForBlockDiffusion = transformers_diffusion_gemma()
        try:
            from transformers import DiffusionGemmaConfig, DiffusionGemmaTextConfig
        except ImportError:
            from transformers.models.diffusion_gemma.configuration_diffusion_gemma import (
                DiffusionGemmaConfig,
                DiffusionGemmaTextConfig,
            )
        try:
            from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig
        except ImportError:
            Gemma4VisionConfig = None
        from optimus_gemma_encoder import OptimusGemmaEncoderKVBridge
        import transformers.integrations.moe as moe

        # Actual checkpoint architecture (5 sliding + 1 full, RoPE parameters,
        # softcapping, causal encoder, global/full versus sliding geometry),
        # reduced for a CPU no-GPU forward.  No frozen benchmark or weights.
        text_config = DiffusionGemmaTextConfig(
            vocab_size=96,
            hidden_size=16,
            intermediate_size=32,
            moe_intermediate_size=16,
            num_experts=2,
            top_k_experts=1,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_global_key_value_heads=1,
            head_dim=4,
            global_head_dim=4,
            layer_types=["sliding_attention"] * 5 + ["full_attention"],
            sliding_window=8,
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
        # The real DiffusionGemma model constructs its encoder's vision tower
        # via AutoModel.from_config(config.vision_config), even when the
        # encoder KV lifecycle exercises only the text path.  Preserve the
        # actual gemma4_vision config type with tiny valid geometry.
        vision_config = Gemma4VisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=4,
            patch_size=4,
            position_embedding_size=64,
        )
        model = DiffusionGemmaForBlockDiffusion(
            DiffusionGemmaConfig(text_config=text_config, vision_config=vision_config)
        ).eval()
        bridge = OptimusGemmaEncoderKVBridge(model, block_length=8)

        # The remote native build uses CUDA-only ``aten::_grouped_mm`` for the
        # real MoE.  On the required no-GPU CPU check, substitute Transformers'
        # own loop fallback without changing routing, weights, masks, or model
        # semantics.  This patch exists only inside this test.
        cpu_grouped_mm = (
            lambda input, weight, offs=None: torch.ops.transformers.grouped_mm_fallback(
                input, weight, offs=offs
            )
        )

        identities = ((101, 1), (102, 2))
        prompts = (
            (
                torch.tensor([[11, 12, 13, 14, 15, 16]]),
                torch.arange(6, dtype=torch.long).unsqueeze(0),
            ),
            (
                torch.tensor([[21, 22, 23]]),
                torch.arange(3, dtype=torch.long).unsqueeze(0),
            ),
        )
        with mock.patch.object(moe, "_grouped_mm", cpu_grouped_mm):
            for identity, (tokens, positions) in zip(identities, prompts):
                receipt = bridge.prefill(
                    identity=identity,
                    token_ids=tokens,
                    engine_positions=positions,
                    attention_mask=torch.ones_like(tokens),
                )
                self.assertEqual(receipt.prompt_length, tokens.shape[1])
                self.assertEqual(receipt.cache.get_seq_length(), tokens.shape[1])

        # Native ``sequence.get_prefill_token_ids()`` may pad through a block
        # boundary with placeholder generation IDs.  The bridge must encode the
        # engine-masked real prefix only; the cache proves no placeholder row
        # reached the actual encoder.
        padded_native_tokens = torch.tensor(
            [[21, 22, 23, 95, 95, 95, 95, 95]], dtype=torch.long
        )
        padded_native_positions = torch.arange(8, dtype=torch.long).unsqueeze(0)
        padded_native_mask = torch.tensor(
            [[1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.long
        )
        with mock.patch.object(moe, "_grouped_mm", cpu_grouped_mm):
            padded_receipt = bridge.prefill(
                identity=(103, 3),
                token_ids=padded_native_tokens,
                engine_positions=padded_native_positions,
                attention_mask=padded_native_mask,
            )
        self.assertEqual(padded_receipt.prompt_length, 3)
        self.assertEqual(padded_receipt.cache.get_seq_length(), 3)
        self.assertEqual(
            padded_receipt.source,
            "native.prompt_prefill.unpadded_prefix",
        )
        self.assertTrue(
            torch.equal(bridge._tokens[(103, 3)], padded_native_tokens[:, :3])
        )
        with mock.patch.object(moe, "_grouped_mm", cpu_grouped_mm):
            for length, increment in ((8, 5), (16, 8)):
                full = torch.arange(21, 21 + length).reshape(1, -1)
                update = bridge.commit_block(
                    identity=(103, 3), full_token_ids=full,
                    full_engine_positions=torch.arange(length).reshape(1, -1),
                    full_attention_mask=torch.ones_like(full),
                )
                self.assertEqual(update.incremental_length, increment)
                self.assertEqual(update.cache.get_seq_length(), length)

        commit_tokens = (
            torch.cat(
                (
                    prompts[0][0],
                    torch.tensor([[31, 32, 33, 34, 35, 36, 37, 38]]),
                ),
                dim=1,
            ),
            torch.cat(
                (
                    prompts[1][0],
                    torch.tensor([[41, 42, 43, 44, 45, 46, 47, 48]]),
                ),
                dim=1,
            ),
        )
        commit_position_rows = (
            torch.arange(14, dtype=torch.long).unsqueeze(0),
            torch.arange(11, dtype=torch.long).unsqueeze(0),
        )
        with mock.patch.object(moe, "_grouped_mm", cpu_grouped_mm):
            for identity, tokens, positions in zip(
                identities, commit_tokens, commit_position_rows
            ):
                receipt = bridge.commit_block(
                    identity=identity,
                    full_token_ids=tokens,
                    full_engine_positions=positions,
                    full_attention_mask=torch.ones_like(tokens),
                )
                self.assertEqual(receipt.incremental_length, 8)

        views = bridge.views(identities)
        self.assertEqual([view.sequence_length for view in views], [14, 11])
        self.assertEqual([view.prompt_length for view in views], [6, 3])
        self.assertEqual([view.committed_blocks for view in views], [1, 1])
        self.assertEqual(len(views[0].per_layer_shapes), 6)
        for view, expected in zip(views, (14, 11)):
            self.assertEqual(view.cache.get_seq_length(), expected)
            self.assertEqual(len(view.cache.layers), 6)

        padded = bridge.padded_batch(identities)
        self.assertEqual(padded.max_length, 14)
        self.assertEqual(padded.sequence_lengths, (14, 11))
        self.assertEqual(padded.layer_max_lengths, (7, 7, 7, 7, 7, 14))
        for layer_type, key, value, valid in zip(
            padded.layer_types, padded.keys, padded.values, padded.kv_valid
        ):
            self.assertEqual(key.ndim, 4)
            self.assertEqual(value.ndim, 4)
            self.assertEqual(key.shape[0], 2)
            self.assertEqual(value.shape[0], 2)
            expected_length = 14 if layer_type == "full_attention" else 7
            self.assertEqual(key.shape[2], expected_length)
            self.assertEqual(value.shape[2], expected_length)
            self.assertEqual(valid.shape, (2, expected_length))
            if layer_type == "full_attention":
                self.assertEqual(key.shape[1], 1)
                self.assertEqual(value.shape[1], 1)
                self.assertEqual(key.shape[3], 4)
                self.assertEqual(value.shape[3], 4)
                self.assertEqual(
                    valid.tolist(), [[True] * 14, [False] * 3 + [True] * 11]
                )
            else:
                self.assertEqual(key.shape[1], 2)
                self.assertEqual(value.shape[1], 2)
                self.assertEqual(key.shape[3], 4)
                self.assertEqual(value.shape[3], 4)
                self.assertEqual(valid.tolist(), [[True] * 7, [True] * 7])

    def test_malformed_native_identity_becomes_bridge_error(self):
        from optimus_gemma_encoder import (
            OptimusGemmaEncoderError,
            OptimusGemmaEncoderKVBridge,
        )
        bridge = object.__new__(OptimusGemmaEncoderKVBridge)
        with self.assertRaises(OptimusGemmaEncoderError):
            bridge._identity(None, model_metas=[{"wrong": (1, 2)}])
        with self.assertRaises(OptimusGemmaEncoderError):
            bridge._identity("guess")

    def test_native_padded_prefill_geometry_is_reduced_not_encoded(self):
        from optimus_gemma_encoder import (
            OptimusGemmaEncoderError,
            native_prompt_prefix,
        )

        token_ids = torch.tensor([[7, 8, 9, 95, 95, 95]], dtype=torch.long)
        positions = torch.arange(6, dtype=torch.long).unsqueeze(0)
        mask = torch.tensor([[1, 1, 1, 0, 0, 0]], dtype=torch.long)
        ids, encoder_positions, encoder_mask = native_prompt_prefix(
            token_ids, positions, mask
        )
        self.assertTrue(torch.equal(ids, token_ids[:, :3]))
        self.assertTrue(torch.equal(encoder_positions, positions[:, :3]))
        self.assertTrue(torch.equal(encoder_mask, mask[:, :3]))

        with self.assertRaises(OptimusGemmaEncoderError):
            native_prompt_prefix(
                token_ids,
                positions,
                torch.tensor([[0, 1, 1, 1, 1, 1]], dtype=torch.long),
            )
        with self.assertRaises(OptimusGemmaEncoderError):
            native_prompt_prefix(
                token_ids,
                positions,
                torch.tensor([[1, 1, 0, 1, 1, 1]], dtype=torch.long),
            )
