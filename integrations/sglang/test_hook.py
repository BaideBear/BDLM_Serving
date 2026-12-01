"""CPU-only control-flow tests of definitions extracted from patched SGLang.

Usage: python3 test_hook.py /path/to/patched/sglang
No SGLang or torch imports; mocks do not establish attention/KV correctness.
"""

import ast
import sys
import unittest
from dataclasses import dataclass
from enum import IntEnum, auto
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Protocol
from unittest.mock import Mock, patch


def load_definitions(checkout):
    """Execute the actual definitions, omitting unrelated imports and methods."""
    srt = checkout / "python/sglang/srt"
    definitions = [ast.parse("from __future__ import annotations").body[0]]
    for path, selections in {
        "model_executor/forward_batch_info.py": {
            "BdlmMixedQMetadata": None,
            "ForwardMode": None,
            "ForwardBatch": {"validate_bdlm_mixedq"},
        },
        "layers/attention/triton_backend.py": {
            "TritonAttnBackend": {"init_forward_metadata", "forward_extend"}
        },
        "model_executor/model_runner.py": {
            "ModelRunner": {"_forward_raw", "forward_extend"}
        },
        "models/utils.py": {"enable_fused_set_kv_buffer": None},
    }.items():
        source = (srt / path).read_text()
        compile(source, str(srt / path), "exec")
        tree = ast.parse(source)
        for name, methods in selections.items():
            node = next(n for n in tree.body if getattr(n, "name", None) == name)
            if methods is not None:
                node.body = [
                    n
                    for n in node.body
                    if isinstance(n, ast.AnnAssign)
                    or getattr(n, "name", None) in methods
                ]
            definitions.append(node)
    module = ModuleType("sglang_hook_under_test")
    sys.modules[module.__name__] = module
    module.__dict__.update(
        dataclass=dataclass,
        IntEnum=IntEnum,
        auto=auto,
        Protocol=Protocol,
        AttentionBackend=object,
        AttentionType=SimpleNamespace(ENCODER_ONLY="encoder"),
        logit_capping_mod=lambda method, cap: cap,
        torch=SimpleNamespace(empty_like=Mock(return_value=Mock()), bfloat16=object()),
        _is_cuda=True,
    )
    exec(
        compile(ast.Module(body=definitions, type_ignores=[]), "<hook>", "exec"),
        module.__dict__,
    )
    return module


class HookTests(unittest.TestCase):
    def setUp(self):
        self.mode = code.ForwardMode
        self.backend = code.TritonAttnBackend()
        self.batch = code.ForwardBatch(
            forward_mode=self.mode.EXTEND,
            batch_size=1,
            input_ids=object(),
            req_pool_indices=object(),
            seq_lens=object(),
            out_cache_loc=object(),
            seq_lens_sum=1,
            attn_backend=self.backend,
            token_to_kv_pool=Mock(dtype=code.torch.bfloat16),
        )
        self.q, self.k, self.v = Mock(), Mock(), Mock()
        self.layer = SimpleNamespace(
            qk_head_dim=64,
            v_head_dim=64,
            tp_q_head_num=2,
            logit_capping_method="tanh",
            logit_cap=0,
            is_cross_attention=False,
            attn_type="decoder",
            sliding_window_size=None,
            layer_id=1,
            scaling=0.125,
            xai_temperature_len=-1,
        )
        self.adapter = Mock()

    def extend(self, save=True, sinks=None):
        return self.backend.forward_extend(
            self.q, self.k, self.v, self.layer, self.batch, save, sinks
        )

    def test_tagged_init_and_dispatch_own_the_layer(self):
        self.batch.bdlm_mixedq = self.adapter
        for mode in (self.mode.EXTEND, self.mode.DLLM_EXTEND):
            self.batch.forward_mode = mode
            self.backend.forward_metadata = object()
            self.backend.init_forward_metadata(self.batch)
            self.assertIsNone(self.backend.forward_metadata)
            self.adapter.run_triton_layer.assert_not_called()
            for save in (True, False):
                self.assertIs(
                    self.extend(save), self.adapter.run_triton_layer.return_value
                )
                self.adapter.run_triton_layer.assert_called_once_with(
                    self.q, self.k, self.v, self.layer, self.batch, save
                )
                self.adapter.reset_mock()
        self.batch.token_to_kv_pool.set_kv_buffer.assert_not_called()

    def test_unsupported_tags_do_not_fall_back(self):
        self.batch.bdlm_mixedq = self.adapter
        for mode in set(self.mode) - {self.mode.EXTEND, self.mode.DLLM_EXTEND}:
            self.batch.forward_mode = mode
            with self.subTest(mode=mode), self.assertRaisesRegex(
                ValueError, "requires EXTEND"
            ):
                self.backend.init_forward_metadata(self.batch)
        self.batch.forward_mode = self.mode.EXTEND
        self.batch.spec_info = object()
        with self.assertRaisesRegex(ValueError, "speculative"):
            self.extend()
        self.batch.spec_info = None
        self.batch.spec_algorithm = Mock(is_none=Mock(return_value=False))
        with self.assertRaisesRegex(ValueError, "speculative"):
            self.extend()
        self.batch.spec_algorithm = None
        with self.assertRaisesRegex(ValueError, "sinks"):
            self.extend(sinks=object())
        self.batch.bdlm_mixedq = object()
        with self.assertRaisesRegex(TypeError, "run_triton_layer"):
            self.backend.init_forward_metadata(self.batch)
        self.adapter.run_triton_layer.assert_not_called()
        self.batch.token_to_kv_pool.set_kv_buffer.assert_not_called()

    def test_untagged_extend_keeps_native_write_and_dispatch(self):
        self.assertIsNone(self.batch.bdlm_mixedq)
        self.backend.forward_metadata = Mock()
        self.backend.extend_attention_fwd = Mock()
        self.backend._forward_extend_unified = Mock()
        self.backend.enable_deterministic = False
        self.extend()
        self.batch.token_to_kv_pool.set_kv_buffer.assert_called_once_with(
            self.layer, self.batch.out_cache_loc, self.k, self.v
        )
        self.backend.extend_attention_fwd.assert_called_once()
        self.assertIs(self.backend.extend_attention_fwd.call_args.args[10], True)
        self.backend.enable_deterministic = True
        self.assertIs(
            self.extend(save=False), self.backend._forward_extend_unified.return_value
        )
        self.backend._forward_extend_unified.assert_called_once()
        self.assertEqual(self.batch.token_to_kv_pool.set_kv_buffer.call_count, 1)

    def test_tag_disables_fused_model_write(self):
        self.assertTrue(code.enable_fused_set_kv_buffer(self.batch))
        self.batch.bdlm_mixedq = self.adapter
        self.assertFalse(code.enable_fused_set_kv_buffer(self.batch))

    def test_runner_skips_both_graph_paths_only_for_tagged_batch(self):
        runner = code.ModelRunner()
        runner.device = "cuda"
        runner.attn_backend = self.backend
        runner.support_pp = False
        runner.is_generation = True
        runner.model = Mock()
        runner.graph_runner = Mock(can_run=Mock(return_value=True))
        runner.piecewise_cuda_graph_runner = Mock(can_run=Mock(return_value=True))
        self.batch.prepare_attn_tp_scatter_input = Mock()
        self.batch.forward_mode = self.mode.DLLM_EXTEND
        self.assertEqual(
            runner._forward_raw(self.batch, False, None),
            (runner.graph_runner.replay.return_value, True),
        )
        self.batch.forward_mode = self.mode.EXTEND
        self.assertEqual(
            runner._forward_raw(self.batch, False, None),
            (runner.piecewise_cuda_graph_runner.replay.return_value, False),
        )
        runner.graph_runner.reset_mock()
        runner.piecewise_cuda_graph_runner.reset_mock()
        self.batch.forward_mode = self.mode.DLLM_EXTEND
        self.batch.bdlm_mixedq = self.adapter
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.layers.attention.triton_backend": SimpleNamespace(
                    TritonAttnBackend=code.TritonAttnBackend
                ),
                "sglang.srt.layers.communicator": SimpleNamespace(
                    get_attn_tp_context=lambda: Mock(
                        use_input_scattered=Mock(return_value=False)
                    )
                ),
            },
        ):
            self.assertEqual(
                runner._forward_raw(self.batch, False, None),
                (runner.model.forward.return_value, False),
            )
            self.batch.global_num_tokens_cpu = [1]
            with self.assertRaisesRegex(ValueError, "unpadded"):
                runner._forward_raw(self.batch, False, None)
            self.batch.global_num_tokens_cpu = None
            self.batch.attn_backend = object()
            with self.assertRaisesRegex(ValueError, "TritonAttnBackend"):
                runner._forward_raw(self.batch, False, None)
        runner.graph_runner.can_run.assert_not_called()
        runner.piecewise_cuda_graph_runner.can_run.assert_not_called()
        runner.model.forward.assert_called_once_with(
            self.batch.input_ids, None, self.batch
        )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    code = load_definitions(Path(sys.argv.pop()))
    unittest.main()
