"""CPU-only loading/header audit and packed decoder semantic regression tests.

Example (the native venv's stock Transformers 4.57.1 is insufficient)::

    CUDA_VISIBLE_DEVICES="" PYTHONPATH="$HF512_DEPS:$NATIVE_SOURCE/engine" \
      "$NATIVE_PY" optimus_weight_load_test.py \
      --checkpoint "$CHECKPOINT" --native-source "$NATIVE_SOURCE"

Uses tiny real tensors for loading tests, including the real LMDeploy loader
when --native-source is supplied. The 26B checkpoint is read ONLY as index and
safetensors JSON headers. No get_tensor(), GPU allocation, or full checkpoint
load occurs in the header audit. Native config registration is reported
separately: success here does not qualify the engine's heterogeneous KV cache,
forward, scheduler or lifecycle.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from dataclasses import fields
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from transformers import DiffusionGemmaConfig

HERE = Path(__file__).resolve().parent
NATIVE_SOURCE = None
ADAPTER = None
SEMANTIC_EVIDENCE = []
NEGATIVE_CONTROLS = {}


def load_adapter():
    """Import the local adapter without replacing the deployed LMDeploy file."""
    global ADAPTER
    if ADAPTER is not None:
        return ADAPTER
    with tempfile.TemporaryDirectory(prefix="optimus-weight-import-") as root:
        pkg = Path(root) / "weight_adapter_pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        shutil.copy2(HERE / "optimus_diffusion_gemma_adapter.py", pkg / "model.py")
        shutil.copy2(HERE / "optimus_packed.py", pkg / "packed_batch.py")
        sys.path.insert(0, root)
        try:
            ADAPTER = importlib.import_module("weight_adapter_pkg.model")
        finally:
            sys.path.remove(root)
    return ADAPTER


def config():
    cfg = DiffusionGemmaConfig(
        canvas_length=256,
        text_config=dict(
            vocab_size=64, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_experts=4, top_k_experts=2,
            moe_intermediate_size=8, num_attention_heads=2,
            num_key_value_heads=1, num_global_key_value_heads=1,
            head_dim=8, global_head_dim=8, sliding_window=12,
            layer_types=["sliding_attention", "full_attention"],
        ),
        vision_config=dict(
            hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, head_dim=8,
        ),
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def adapter(cfg=None, *, empty=True, dtype=torch.float32):
    ctx = SimpleNamespace(
        build_ctx=SimpleNamespace(dllm_config=SimpleNamespace(block_length=256))
    )
    return load_adapter().DiffusionGemmaForBlockDiffusion(
        cfg or config(), ctx, device="cpu", dtype=dtype,
        weight_init="empty" if empty else "eager",
    )


def unique_checkpoint(model):
    state = model.model.state_dict(keep_vars=True)
    groups = defaultdict(list)
    for name, tensor in state.items():
        groups[id(tensor)].append(name)
    # Prefer decoder names, like the real checkpoint, while dropping aliases.
    names = [
        next((n for n in group if n.startswith("model.decoder.")), group[0])
        for group in groups.values()
    ]
    return {n: state[n].detach().clone() for n in names}


class WeightLoadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.reference = adapter(empty=False)
        self.weights = unique_checkpoint(self.reference)

    def assert_loaded(self, target, dtype=torch.float32):
        target.update_weights()
        self.assertTrue(target.weight_loading_report()["complete"])
        for name, tensor in self.reference.model.state_dict().items():
            actual = target.model.state_dict()[name]
            self.assertTrue(torch.equal(actual, tensor.to(dtype=actual.dtype)), name)
        self.assertIs(
            target.lm_head.weight, target.model.model.decoder.embed_tokens.weight
        )
        self.assertIs(
            target.model.model.encoder.language_model.layers[0].self_attn.q_proj.weight,
            target.model.model.decoder.layers[0].self_attn.q_proj.weight,
        )
        self.assertFalse(any(p.is_meta for p in target.parameters()))
        self.assertFalse(any(b.is_meta for b in target.buffers()))

    def test_empty_initialization_preserves_real_nonpersistent_buffers(self):
        target = adapter()
        self.assertTrue(all(p.is_meta for p in target.parameters()))
        a = dict(self.reference.model.named_buffers())
        b = dict(target.model.named_buffers())
        state_names = set(target.model.state_dict())
        for name, value in b.items():
            self.assertFalse(value.is_meta, name)
            if name not in state_names:
                self.assertTrue(torch.equal(value, a[name]), name)

    def test_three_shards_omitted_ties_and_repeated_finalize(self):
        target = adapter()
        rows = list(self.weights.items())
        for shard in (rows[::3], rows[1::3], rows[2::3]):
            target.load_weights(iter(shard))
            self.assertFalse(target.weight_loading_report()["complete"])
        self.assert_loaded(target)
        self.assert_loaded(target)
        self.assertEqual(target.weight_loading_report()["calls"], 3)
        with self.assertRaisesRegex(RuntimeError, "finalized"):
            target.load_weights([])

    def test_old_strict_false_missing_keys_are_not_checkpoint_coverage(self):
        # Even a COMPLETE checkpoint legitimately omits tied state_dict names.
        eager = adapter(empty=False)
        missing, unexpected = eager.model.load_state_dict(self.weights, strict=False)
        self.assertGreater(len(missing), 0)
        self.assertFalse(unexpected)
        groups = eager._weight_groups.values()
        self.assertTrue(all(set(names) & set(self.weights) for names in groups))

    def test_bfloat16_materialization(self):
        target = adapter(dtype=torch.bfloat16)
        target.load_weights(iter(self.weights.items()))
        self.assert_loaded(target, torch.bfloat16)
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in target.parameters()))

    def test_missing_group_is_checked_only_at_end(self):
        target = adapter()
        rows = list(self.weights.items())
        target.load_weights(rows[:-1])
        with self.assertRaisesRegex(RuntimeError, "incomplete.*1 untied"):
            target.update_weights()
        target.load_weights(rows[-1:])
        self.assert_loaded(target)

    def test_stream_is_consumed_one_tensor_at_a_time(self):
        target = adapter()
        rows = list(self.weights.items())

        def stream():
            for index, row in enumerate(rows):
                self.assertEqual(target.weight_loading_report()["loaded_names"], index)
                yield row

        target.load_weights(stream())
        self.assert_loaded(target)

    def test_bad_shape_unknown_duplicate_and_poisoned_session(self):
        name, value = next(iter(self.weights.items()))
        for rows, message in (
            ([(name, value.reshape(-1)[:1])], "shape mismatch"),
            ([("unknown.weight", value)], "unexpected"),
            ([(name, value), (name, value)], "duplicate"),
            ([(name, torch.empty_like(value, device="meta"))], "tensor is meta"),
        ):
            with self.subTest(message=message):
                target = adapter()
                with self.assertRaisesRegex(ValueError, message):
                    target.load_weights(rows)
                with self.assertRaisesRegex(RuntimeError, "previously failed"):
                    target.update_weights()
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    target.load_weights([])

    def test_redundant_alias_must_agree(self):
        target = adapter()
        target.load_weights(self.weights.items())
        value = self.weights["model.decoder.embed_tokens.weight"]
        target.load_weights([("lm_head.weight", value)])
        self.assert_loaded(target)
        bad = adapter()
        bad.load_weights(self.weights.items())
        with self.assertRaisesRegex(ValueError, "conflicting tied"):
            bad.load_weights([("lm_head.weight", value + 1)])

    def test_actual_lmdeploy_per_shard_loader_and_update_hook(self):
        if NATIVE_SOURCE is None:
            self.skipTest("--native-source is required for real LMDeploy")
        from safetensors.torch import save_file
        from lmdeploy.pytorch.weight_loader.model_weight_loader import load_model_weights

        target = adapter()
        with tempfile.TemporaryDirectory(prefix="optimus-tiny-shards-") as root:
            root = Path(root)
            rows = list(self.weights.items())
            index = {}
            for shard in range(3):
                name = f"model-{shard + 1:05d}-of-00003.safetensors"
                part = dict(rows[shard::3])
                save_file(part, str(root / name))
                index.update({key: name for key in part})
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": index})
            )
            # Calls the actual native wrapper, including .to(cpu), eval() and
            # update_weights(), with no monkeypatch to the loading protocol.
            load_model_weights(target, str(root), device=torch.device("cpu"))
        self.assertEqual(target.weight_loading_report()["calls"], 3)
        self.assert_loaded(target)


class PackedSemanticTests(unittest.TestCase):
    """Independent per-request/per-position oracle, including both layer types."""

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(319)
        self.target = adapter(empty=False).eval()
        # Torch 2.8 grouped_mm has no CPU kernel. This is a CPU reference
        # selection only; the production adapter's expert routing is unchanged.
        self.target.model.set_experts_implementation("eager")
        self.histories = [17, 7]
        self.lengths = [3, 5]
        self.block_size = 2
        self.ids = torch.tensor([[11, 12, 13, 21, 22, 23, 24, 25]])
        self.positions = torch.tensor([17, 18, 19, 7, 8, 9, 10, 11])
        # Disjoint native block tables, unequal history, history > window.
        self.table = torch.tensor([
            list(range(9)), list(range(9, 13)) + [-1] * 5,
        ])
        self.paged = [
            [torch.randn(13, 2, 1, 8), torch.randn(13, 2, 1, 8)]
            for _ in range(2)
        ]
        self.logits = torch.randn(1, 8, 64) * 3
        self.kw = dict(
            q_seqlens=self.lengths, q_start_loc=[0, 3],
            block_offsets=self.table, history_lengths=self.histories, block_size=2,
        )

    def oracle(self, flags, *, canvas_valid=None, configured_cache=True):
        """Use actual HF cache policy, then explicitly execute HF decoder layers.

        No adapter gather, gate or attention-mask helper is used here. The
        independent conditioning formula permits token-varying flags although
        HF's public self_conditioning_mask accepts only a batch scalar.
        """
        from transformers.cache_utils import DynamicCache

        decoder = self.target.model.model.decoder
        outputs, per_layer = [], [[], []]
        cursor = 0
        for request, (history, q_len) in enumerate(zip(self.histories, self.lengths)):
            ids = self.ids[:, cursor:cursor + q_len]
            pos = self.positions[None, cursor:cursor + q_len]
            if configured_cache:
                cache = DynamicCache(config=self.target.config.text_config)
            else:
                cache = DynamicCache()
            blocks = self.table[request]
            blocks = blocks[blocks >= 0]
            for index, (k, v) in enumerate(self.paged):
                key = k[blocks].reshape(-1, 1, 8)[:history].permute(1, 0, 2)[None]
                val = v[blocks].reshape(-1, 1, 8)[:history].permute(1, 0, 2)[None]
                cache.update(key, val, index)
            embeds = decoder.embed_tokens(ids)
            soft = (
                self.logits[:, cursor:cursor + q_len].float().softmax(-1)
                @ decoder.embed_tokens.weight
            ) * decoder.embed_tokens.embed_scale
            soft = soft * flags[:, cursor:cursor + q_len, None].to(soft.dtype)
            hidden = decoder.self_conditioning(embeds, soft)
            for index, layer in enumerate(decoder.layers):
                layer_type = self.target.config.text_config.layer_types[index]
                rotary = decoder.rotary_emb(hidden, pos, layer_type)
                mask = None
                if canvas_valid is not None:
                    prefix = torch.ones(
                        1, cache.layers[index].keys.shape[-2], dtype=torch.bool,
                    )
                    row = torch.cat((
                        prefix, canvas_valid[:, cursor:cursor + q_len],
                    ), dim=-1)
                    mask = row[:, None, None, :].expand(1, 1, q_len, row.shape[-1])
                hidden = layer(
                    hidden, position_embeddings=rotary, attention_mask=mask,
                    position_ids=pos, past_key_values=cache,
                )
                per_layer[index].append(hidden)
            outputs.append(decoder.norm(hidden))
            cursor += q_len
        return torch.cat(outputs, dim=1), [
            torch.cat(rows, dim=1) for rows in per_layer
        ]

    def run_and_compare(self, label, flags, *, request_flags=None, canvas_valid=None):
        with torch.inference_mode():
            reference, ref_layers = self.oracle(flags, canvas_valid=canvas_valid)
            for layout, budget in (("packed_varlen", 1 << 26), ("padded_ragged", 0)):
                self.target.mask_element_budget = budget
                seen = {}
                handles = [
                    layer.register_forward_hook(
                        lambda _m, _a, out, i=i: seen.__setitem__(i, out.clone())
                    ) for i, layer in enumerate(self.target.model.model.decoder.layers)
                ]
                try:
                    actual = self.target.forward(
                        self.ids, self.positions, self.paged,
                        self_conditioning_logits=self.logits,
                        self_conditioning_mask=(
                            flags if request_flags is None else request_flags
                        ),
                        decoder_attention_mask=canvas_valid, **self.kw,
                    )
                finally:
                    for handle in handles:
                        handle.remove()
                torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
                layer_errors = []
                for index in range(2):
                    if layout == "padded_ragged":
                        values = torch.cat((
                            seen[index][0:1, :3], seen[index][1:2, :5],
                        ), dim=1)
                    else:
                        values = seen[index]
                    torch.testing.assert_close(
                        values, ref_layers[index], atol=1e-5, rtol=1e-5,
                    )
                    layer_errors.append(float((values - ref_layers[index]).abs().max()))
                SEMANTIC_EVIDENCE.append({
                    "case": label, "layout": layout,
                    "max_abs_error": float((actual - reference).abs().max()),
                    "per_layer_max_abs_error": layer_errors,
                    "physical_rows": self.target.last_packed_stats["physical_compute_rows"],
                })
            serial = self.target.forward_reference(
                self.ids, self.positions, self.paged,
                self_conditioning_logits=self.logits,
                self_conditioning_mask=flags,
                decoder_attention_mask=canvas_valid, **self.kw,
            )
            torch.testing.assert_close(serial, reference, atol=1e-5, rtol=1e-5)

    def test_mixed_fresh_visited_requests_both_orders(self):
        self.run_and_compare(
            "fresh_visited", torch.tensor([[False] * 3 + [True] * 5]),
            request_flags=torch.tensor([False, True]),
        )
        self.run_and_compare(
            "visited_fresh", torch.tensor([[True] * 3 + [False] * 5]),
            request_flags=torch.tensor([True, False]),
        )

    def test_mixed_positions_and_canvas_validity(self):
        flags = torch.tensor([[True, False, True, False, True, False, True, False]])
        self.run_and_compare("token_gates", flags)
        self.run_and_compare(
            "token_gates_masked_canvas", flags,
            canvas_valid=torch.tensor([[True, False, True, True, True, False, True, True]]),
        )

    def test_old_collapsed_gates_and_full_only_masks_are_discriminated(self):
        flags = torch.tensor([[True] * 3 + [False] * 5])
        with torch.inference_mode():
            expected, layers = self.oracle(flags)
            collapsed, _ = self.oracle(torch.zeros_like(flags))
            full_only, full_layers = self.oracle(flags, configured_cache=False)
        NEGATIVE_CONTROLS.update(
            collapsed_gate_visited_output_drift=float(
                (expected[:, :3] - collapsed[:, :3]).abs().max()
            ),
            lost_sliding_first_layer_drift=float((layers[0] - full_layers[0]).abs().max()),
            lost_sliding_final_output_drift=float((expected - full_only).abs().max()),
        )
        for value in NEGATIVE_CONTROLS.values():
            self.assertGreater(value, 1e-5)

    def test_conditioning_hook_is_removed_on_error(self):
        module = self.target.model.model.decoder.self_conditioning
        before = len(module._forward_pre_hooks)
        with patch.object(self.target.model.model, "forward", side_effect=RuntimeError("probe")):
            with self.assertRaisesRegex(RuntimeError, "probe"):
                self.target._conditioned_decoder_call(
                    token_gate=torch.ones(1, 8, dtype=torch.bool),
                    decoder_input_ids=self.ids,
                )
        self.assertEqual(len(module._forward_pre_hooks), before)


def checkpoint_audit(path: Path):
    """Read all shard headers and validate every key/shape with a meta model."""
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    index_path = path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weights = index["weight_map"]
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    cfg._attn_implementation = "sdpa"
    model = adapter(cfg, empty=True, dtype=torch.bfloat16)
    state = model.model.state_dict(keep_vars=True)
    headers, hashes = {}, {}
    byte_count = 0
    problems = []
    for shard in sorted(set(weights.values())):
        shard_path = (path / shard).resolve()
        if shard_path.parent != path.resolve():
            raise ValueError("checkpoint shard path escapes checkpoint directory")
        with shard_path.open("rb") as handle:
            size_bytes = handle.read(8)
            header_size = struct.unpack("<Q", size_bytes)[0]
            if header_size > 64 * 1024 * 1024:
                raise ValueError("unreasonable safetensors header size")
            raw = handle.read(header_size)
        header = json.loads(raw)
        hashes[shard] = hashlib.sha256(size_bytes + raw).hexdigest()
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            if name in headers:
                problems.append(f"duplicate header key: {name}")
            headers[name] = entry
            if weights.get(name) != shard:
                problems.append(f"index/header shard mismatch: {name}")
            start, end = entry["data_offsets"]
            byte_count += end - start
            if end < start or 8 + header_size + end > shard_path.stat().st_size:
                problems.append(f"invalid tensor offsets: {name}")
    if set(weights) != set(headers):
        problems.append("index/header key sets differ")
    for name, entry in headers.items():
        if name not in state:
            problems.append(f"unexpected key: {name}")
        elif tuple(entry["shape"]) != tuple(state[name].shape):
            problems.append(f"shape mismatch: {name}")
    groups = model._weight_groups
    uncovered = [names for names in groups.values() if not set(names) & set(weights)]
    if uncovered:
        problems.append(f"{len(uncovered)} uncovered independent tensor groups")
    if byte_count != index["metadata"]["total_size"]:
        problems.append("header bytes differ from index metadata total_size")
    text = cfg.text_config
    result = {
        "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256((path / "config.json").read_bytes()).hexdigest(),
        "shards": len(hashes), "index_keys": len(weights),
        "state_names": len(state), "independent_groups": len(groups),
        "independent_parameter_groups": len(list(model.model.parameters())),
        "independent_persistent_buffer_groups": sum(
            not model._weight_slots[names[0]][2] for names in groups.values()
        ),
        "omitted_tied_aliases": len(set(state) - set(weights)),
        "uncovered_groups": len(uncovered), "tensor_bytes": byte_count,
        "header_dtype_counts": dict(Counter(e["dtype"] for e in headers.values())),
        "shard_header_sha256": hashes,
        "layer_types": dict(Counter(text.layer_types)),
        "sliding_kv": [text.num_key_value_heads, text.head_dim],
        "full_kv": [text.num_global_key_value_heads, text.global_head_dim],
        "hf_config_types": [cfg.model_type, text.model_type, cfg.vision_config.model_type],
        "hf_config_registry": {
            name: CONFIG_MAPPING[name].__name__ for name in
            (cfg.model_type, text.model_type, cfg.vision_config.model_type)
        },
        "old_full_strict_false_missing_names": len(set(state) - set(weights)),
        "old_first_shard_missing_names": len(set(state) - {
            name for name, shard in weights.items() if shard == sorted(hashes)[0]
        }),
        "problems": problems, "ok": not problems,
    }
    return result, cfg


def native_audit(source: Path, cfg):
    """Inspect actual registration/config builder, without changing either."""
    from lmdeploy.pytorch.config import ModelConfig
    from lmdeploy.pytorch.models.module_map import MODULE_MAP

    path = source / "engine/lmdeploy/pytorch/weight_loader/model_weight_loader.py"
    tree = ast.parse(path.read_text())
    per_shard = any(
        isinstance(n, ast.For) and any(
            isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
            and c.func.attr == "load_weights" for c in ast.walk(n)
        ) for n in ast.walk(tree)
    )
    result = {
        "loader_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "load_weights_inside_shard_loop": per_shard,
        "model_map_target": MODULE_MAP.get("DiffusionGemmaForBlockDiffusion"),
        "native_cache_config_fields": [
            f.name for f in fields(ModelConfig)
            if any(token in f.name for token in ("layer", "head", "window"))
        ],
    }
    try:
        native = ModelConfig.from_hf_config(cfg)
        result["model_config"] = {
            name: getattr(native, name) for name in
            ("num_layers", "num_key_value_heads", "head_dim", "sliding_window")
        }
        result["model_config_ready"] = True
    except Exception as exc:
        result["model_config_ready"] = False
        result["model_config_error"] = f"{type(exc).__name__}: {exc}"
    result["heterogeneous_kv_requires_separate_lifecycle_qualification"] = True
    return result


def main(argv=None):
    global NATIVE_SOURCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--native-source", type=Path)
    args = parser.parse_args(argv)
    NATIVE_SOURCE = args.native_source
    if NATIVE_SOURCE:
        sys.path.insert(0, str(NATIVE_SOURCE / "engine"))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WeightLoadTests)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(PackedSemanticTests))
    tests = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {
        "schema": "optimus-gemma-weight-load-cpu-v1",
        "qualification_scope": "tiny CPU load/decoder semantics and real checkpoint headers",
        "formal_timing_qualified": False,
        "tests_run": tests.testsRun, "tests_skipped": len(tests.skipped),
        "tests_ok": tests.wasSuccessful(), "torch": torch.__version__,
        "packed_semantics": SEMANTIC_EVIDENCE,
        "negative_controls": NEGATIVE_CONTROLS,
        "adapter_sha256": hashlib.sha256(
            (HERE / "optimus_diffusion_gemma_adapter.py").read_bytes()
        ).hexdigest(),
    }
    if args.checkpoint:
        audit, cfg = checkpoint_audit(args.checkpoint)
        report["checkpoint"] = audit
        if NATIVE_SOURCE:
            report["native"] = native_audit(NATIVE_SOURCE, cfg)
    report["cuda_initialized"] = torch.cuda.is_initialized()
    report["ok"] = (
        tests.wasSuccessful() and not report["cuda_initialized"]
        and report.get("checkpoint", {}).get("ok", True)
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
