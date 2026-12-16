"""CPU source-contract tests for native SGLang SDAR."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module

contract = load("native_contract")


MODEL_SOURCE = r'''
class SDARForCausalLM(nn.Module):
    return_full_logits = True

EntryClass = SDARForCausalLM
'''

CONFIG_SOURCE = r'''
DLLM_PARAMS = {
    "LLaDA2MoeModelLM": {"block_size": 32, "mask_id": 156895},
    "SDARForCausalLM": {"block_size": 4, "mask_id": 151669},
}
        block_size = algorithm_config.get("block_size", block_size)
'''

LOW_SOURCE = r'''
class LowConfidence(DllmAlgorithm):
        self.threshold = config.algorithm_config.get("threshold", 0.95)
        mask_index = forward_batch.input_ids == self.mask_id
                x = torch.argmax(curr_logits, dim=-1)
                p = torch.squeeze(
                    torch.gather(
                        F.softmax(curr_logits, dim=-1),
                        dim=-1,
                        index=torch.unsqueeze(x, -1),
                    ),
                    -1,
                )
                confidence = torch.where(block_mask_index, p, -np.inf)
                transfer_index = confidence > self.threshold
                    _, select_index = torch.topk(confidence, k=1)
'''

REQ_SOURCE = r'''
            self.dllm_ids = (
                self.origin_input_ids
                + [self.dllm_config.mask_id] * self.dllm_config.block_size
            )
        if is_prefill_phase:
        is_prefill_phase = self.dllm_config.mask_id not in input_block
'''

OUTPUT_SOURCE = r'''
    def process_batch_result_dllm(
            req.output_ids.append(next_token_id)
            req.check_finished()
'''

CHECKPOINT = {
    "architectures": ["SDARForCausalLM"],
    "eos_token_id": 151643,
    "vocab_size": 151936,
}
GENERATION = {
    "do_sample": True,
    "temperature": 0.6,
    "top_k": 20,
    "top_p": 0.95,
    "eos_token_id": [151645, 151643],
}


class NativeSdarSourceContractTest(unittest.TestCase):
    def test_model_entry_and_full_logits_are_pinned(self):
        facts = contract.parse_sdar_model_source(MODEL_SOURCE)
        self.assertEqual(facts["architecture"], "SDARForCausalLM")
        self.assertEqual(facts["entry_class"], "SDARForCausalLM")
        self.assertTrue(facts["return_full_logits"])
        with self.assertRaises(contract.SdarSourceContractError):
            contract.parse_sdar_model_source("EntryClass = OtherModel")

    def test_moe_entry_uses_the_same_dllm_contract(self):
        moe_source = MODEL_SOURCE.replace("SDARForCausalLM", "SDARMoeForCausalLM")
        moe_config = CONFIG_SOURCE.replace("SDARForCausalLM", "SDARMoeForCausalLM")
        facts = contract.parse_sdar_model_source(moe_source, "SDARMoeForCausalLM")
        self.assertEqual(facts["architecture"], "SDARMoeForCausalLM")
        config = contract.parse_dllm_config_source(moe_config, "SDARMoeForCausalLM")
        self.assertEqual((config["default_block_size"], config["mask_id"]), (4, 151669))
        checkpoint = dict(CHECKPOINT, architectures=["SDARMoeForCausalLM"])
        self.assertEqual(
            contract._checkpoint_contract(checkpoint, GENERATION)["architecture"],
            "SDARMoeForCausalLM",
        )

    def test_native_defaults_and_b32_override(self):
        facts = contract.parse_dllm_config_source(CONFIG_SOURCE)
        self.assertEqual(facts["default_block_size"], 4)
        self.assertEqual(facts["requested_block_size"], 32)
        self.assertEqual(facts["mask_id"], 151669)
        self.assertTrue(facts["block_size_override_supported"])
        with self.assertRaises(contract.SdarSourceContractError):
            contract.parse_dllm_config_source(
                CONFIG_SOURCE.replace("151669", "999999")
            )

    def test_low_confidence_is_argmax_not_generation_sampling(self):
        facts = contract.parse_low_confidence_source(LOW_SOURCE)
        self.assertEqual(facts["algorithm"], "LowConfidence")
        self.assertEqual(facts["default_threshold"], 0.95)
        self.assertEqual(facts["experiment_threshold"], 0.9)
        self.assertEqual(facts["proposal"], "argmax(logits)")
        self.assertEqual(facts["confidence"], "softmax probability of argmax")
        self.assertFalse(facts["supports_generation_sampling"])
        self.assertIn("temperature/top-k/top-p are not applied",
                      facts["sampling_semantics"])

    def test_mask_suffix_and_completion_semantics(self):
        req = contract.parse_dllm_req_source(REQ_SOURCE)
        output = contract.parse_scheduler_output_source(OUTPUT_SOURCE)
        self.assertEqual(req["initial_suffix"], "one block of mask_id")
        self.assertEqual(req["mask_selection"], "input_ids == mask_id; no row rewrite")
        self.assertEqual(
            output["completion"],
            "each returned block token is appended and checked in order",
        )
        self.assertEqual(
            output["eos_implementation"], "Req.check_finished / EOS token ids"
        )

    def test_checkpoint_config_and_generation_eos(self):
        facts = contract._checkpoint_contract(CHECKPOINT, GENERATION)
        self.assertEqual(facts["architecture"], "SDARForCausalLM")
        self.assertEqual(facts["config_eos_token_id"], 151643)
        self.assertEqual(facts["generation_eos_ids"], [151645, 151643])
        self.assertEqual(facts["resolved_eos_set"], [151643, 151645])
        self.assertEqual(
            facts["recommended_sampling"],
            {"do_sample": True, "temperature": 0.6, "top_k": 20, "top_p": 0.95},
        )
        bad = dict(GENERATION, eos_token_id=[151645])
        with self.assertRaises(contract.SdarSourceContractError):
            contract._checkpoint_contract(CHECKPOINT, bad)

    def test_full_fake_root_contract_records_mismatch_without_patches(self):
        root = Path(__import__("tempfile").mkdtemp(prefix="sdar-sglang-"))
        (root / "srt/models").mkdir(parents=True)
        (root / "srt/dllm/algorithm").mkdir(parents=True)
        (root / "srt/dllm/mixin").mkdir(parents=True)
        (root / "srt/managers").mkdir(parents=True)
        files = {
            "models/sdar.py": MODEL_SOURCE,
            "dllm/config.py": CONFIG_SOURCE,
            "dllm/algorithm/low_confidence.py": LOW_SOURCE,
            "dllm/mixin/req.py": REQ_SOURCE,
            "dllm/mixin/scheduler.py": "class SchedulerDllmMixin: pass\n",
            "managers/scheduler_output_processor_mixin.py": OUTPUT_SOURCE,
        }
        for relative, text in files.items():
            (root / "srt" / relative).write_text(text)
        checkpoint = root / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text(json.dumps(CHECKPOINT))
        (checkpoint / "generation_config.json").write_text(json.dumps(GENERATION))
        facts = contract.build_source_contract(
            sglang_root=root,
            checkpoint_root=checkpoint,
            verify_hashes=False,
        )
        self.assertEqual(facts["schema"], "sdar-sglang-native-source-contract-v1")
        self.assertEqual(facts["algorithm_config"]["block_size"], 32)
        self.assertEqual(facts["algorithm_config"]["threshold"], 0.9)
        self.assertFalse(facts["supports_generation_sampling"])
        mismatch_kinds = [item["condition"] for item in facts["condition_mismatches"]]
        self.assertIn("checkpoint recommended sampling", mismatch_kinds)
        self.assertIn("B32", mismatch_kinds)
        self.assertEqual(facts["resolved_eos_set"], [151643, 151645])
        self.assertTrue(facts["contract_sha256"])


if __name__ == "__main__":
    unittest.main()
