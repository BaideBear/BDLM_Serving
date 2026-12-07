from __future__ import annotations

from contextlib import contextmanager
import os
import subprocess
import sys
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from release import gsm8k_workload as official_workload
from release.llada_gsm.capacity import load_kv_sizing, required_max_total_tokens
from release.llada_gsm.runner_common import native_counter_audit
from release.llada_gsm.scoring import ScoringError, score_official
from release.llada_gsm.workload import (
    CAP, GSM8K_UNIQUE, QueueItem, QueuePlan, Workload, Sample, build_queue,
    load_workload, measurement_count)


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is True and add_generation_prompt is True
        text = messages[0]["content"]
        if "PROMPT_MARK:" in text:
            seed = int(text.rsplit("PROMPT_MARK:", 1)[1].split()[0])
        else:
            seed = sum(ord(value) for value in text[-100:]) % 97
        return list(range(seed % 97, seed % 97 + 100 + seed % 17))

    def decode(self, ids, skip_special_tokens=True):
        kept = [item for item in ids if item != 156892] if skip_special_tokens else ids
        return ",".join(str(item) for item in kept)

    @property
    def eos_token_id(self):
        return 156892

    def convert_tokens_to_ids(self, token):
        return 156895 if token == "<|mask|>" else None


def bare_workload():
    rows = []
    for index in range(GSM8K_UNIQUE):
        prompt = "Question: long five-shot context " + "x" * (120 + index % 31) + \
                 f"\nPROMPT_MARK:{index}\nAnswer:"
        rows.append({"task_id": f"bare/{index}", "prompt": prompt,
                     "reference": f"reason #### {index}", "seed": 17000 + index})
    return {"samples": rows}


def official_manifest():
    rng_rows = []
    samples = []
    rng = official_workload.random.Random(official_workload.FEWSHOT_SEED)
    for index in range(GSM8K_UNIQUE):
        prompt = (f"Question: long test {index} " + "x" * (120 + index % 31) +
                  f"\nAnswer: {official_workload.ANSWER_INSTRUCTION}")
        fewshot = [f"gsm8k/train/{value:04d}"
                   for value in rng.sample(range(official_workload.TRAIN_COUNT), 5)]
        samples.append({
            "index": index, "dataset": "gsm8k", "task_id": f"gsm8k/test/{index:04d}",
            "prompt": prompt,
            "prompt_sha256": official_workload.sha256_bytes(prompt.encode()),
            "reference": f"reason ... #### {index % 101}", "seed": 17000 + index,
            "fewshot_ids": fewshot,
        })
    manifest = {
        "schema": official_workload.SCHEMA, "dataset": "gsm8k", "config": "main",
        "split": "test", "unique_count": official_workload.TEST_COUNT,
        "upstream_revision": official_workload.UPSTREAM_REVISION,
        "sources": official_workload._source_metadata(),
        "scorer": official_workload._scorer_metadata(),
        "fewshot": {"count": 5, "split": "train", "seed": 1234,
                    "selection": official_workload.RENDERING and
                    "random.Random(seed).sample per test item in source order"},
        "request_seed_base": 17000,
        "rendering": official_workload.deepcopy(official_workload.RENDERING),
        "generation": official_workload.deepcopy(official_workload.GENERATION),
        "reference_usage": "offline scoring only; raw upstream answer",
        "samples": samples,
    }
    manifest["task_ids_sha256"] = official_workload.sha256_bytes(
        official_workload._json_bytes([row["task_id"] for row in samples]))
    manifest["samples_sha256"] = official_workload.sha256_bytes(
        official_workload._json_bytes(samples))
    official_workload.validate_manifest(manifest)
    return manifest


def write_json(path: Path, value) -> Path:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


class TestWorkloadAndQueue(unittest.TestCase):
    def test_registered_counts(self):
        self.assertEqual([measurement_count(GSM8K_UNIQUE, batch) for batch in
                          (16, 32, 64, 128, 256)], [1328, 1344, 1344, 1408, 1536])

    def test_bridge_and_first_pass_are_complete(self):
        payload = bare_workload()
        with tempfile.TemporaryDirectory() as directory:
            path = write_json(Path(directory) / "workload.json", payload)
            workload = load_workload(path)
            self.assertIsNone(workload.manifest)
            rows = workload.bridge_rows()
            self.assertEqual(len(rows), GSM8K_UNIQUE)
            self.assertEqual(rows[1000]["prompt"], payload["samples"][1000]["prompt"])
            plan = build_queue(workload, FakeTokenizer(), batch=128)
            self.assertEqual((plan.count, plan.warmup_count), (1408, 256))
            first = plan.first_pass()
            self.assertEqual([row.ordinal for row in first], list(range(GSM8K_UNIQUE)))
            self.assertEqual({row.task_id for row in first},
                             {row["task_id"] for row in payload["samples"]})
            self.assertTrue(any(len(row.input_ids) > 100 for row in plan.measurement))

    def test_official_manifest_is_required_for_run_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_json(Path(directory) / "manifest.json", official_manifest())
            workload = load_workload(manifest, require_manifest=True)
            self.assertIsNotNone(workload.manifest)
            plan = build_queue(workload, FakeTokenizer(), batch=16)
            self.assertEqual((plan.count, len(plan.first_pass())), (1328, 1319))
            with self.assertRaises(ValueError):
                load_workload(Path(directory) / "missing.json", require_manifest=True)

    def test_capacity_formula(self):
        self.assertEqual(required_max_total_tokens(1300, CAP, 256), (1300 + 512) * 256)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps({
                "architectures": ["LLaDA2MoeModelLM"], "num_hidden_layers": 20,
                "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128,
                "torch_dtype": "bfloat16"}))
            sizing = load_kv_sizing(root)
            self.assertEqual(sizing.bytes_per_token, 40960)


class TestOfficialScoring(unittest.TestCase):
    def test_official_scorer_is_the_only_answer_judge(self):
        workload = Workload(
            tuple(Sample(row["task_id"], row["prompt"], row["reference"], row["seed"], row["index"])
                  for row in official_manifest()["samples"]),
            "test-sha", "memory", official_manifest())
        rows = [{
            "rid": f"m-{index:05d}", "ordinal": index, "queue_index": index,
            "task_id": f"gsm8k/test/{index:04d}", "first_pass": True,
            "text": f"reason test index {index}", "stop": "eos",
            "output_source": "engine_existing_output",
        } for index in range(GSM8K_UNIQUE)]
        captured = {}
        def fake_load(path):
            captured["path"] = path
            return lambda completion, target: True
        with patch.object(official_workload, "load_official_scorer", fake_load):
            score = score_official(workload, rows, "pinned-dataset.py")
        self.assertEqual(captured["path"], "pinned-dataset.py")
        self.assertEqual(score["metric"], "openai/grade-school-math:dataset.py:is_correct")
        self.assertEqual((score["scored"], score["correct"]), (GSM8K_UNIQUE, GSM8K_UNIQUE))
        self.assertTrue(score["quality_publishable"])
        self.assertTrue(all(row["correct"] for row in score["per_task"]))

    def test_exported_ids_are_decoded_offline_then_officially_scored(self):
        workload = Workload(
            tuple(Sample(row["task_id"], row["prompt"], row["reference"], row["seed"], row["index"])
                  for row in official_manifest()["samples"]),
            "test-sha", "memory", official_manifest())
        rows = [{
            "ordinal": index, "queue_index": index,
            "task_id": f"gsm8k/test/{index:04d}", "first_pass": True,
            "output_ids": [42, 156892], "stop": "eos",
            "output_source": "same_inference_request_report",
        } for index in range(GSM8K_UNIQUE)]
        rows[-1]["output_ids"] = []
        with patch.object(official_workload, "load_official_scorer",
                          lambda path: lambda completion, target: completion == "42"):
            score = score_official(workload, rows, "pinned-dataset.py", tokenizer=FakeTokenizer())
        self.assertEqual(score["correct"], GSM8K_UNIQUE - 1)
        self.assertEqual(score["scored"], GSM8K_UNIQUE)
        self.assertEqual(score["per_task"][0]["output_ids_present"], True)

    def test_missing_output_is_rejected(self):
        manifest = official_manifest()
        workload = Workload(
            tuple(Sample(row["task_id"], row["prompt"], row["reference"], row["seed"], row["index"])
                  for row in manifest["samples"][:-1]), "sha", "memory", manifest)
        rows = [{
            "ordinal": index, "queue_index": index,
            "task_id": f"gsm8k/test/{index:04d}", "first_pass": True,
            "text": "completion", "output_source": "engine_existing_output",
        } for index in range(GSM8K_UNIQUE - 1)]
        with self.assertRaises(ScoringError):
            score_official(workload, [], "pinned-dataset.py", tokenizer=FakeTokenizer())


class TestMixedQSameInferenceExport(unittest.TestCase):
    def test_report_pop_exports_existing_ids_after_stop_clock(self):
        from release.llada_gsm import tools as package_tools
        from release.llada_gsm.tools import mixedq_scheduler32 as shadow
        import bdlm_serving.runtime.mixedq_request_srt as runtime
        manifest = official_manifest()
        samples = tuple(Sample(row["task_id"], row["prompt"], row["reference"], row["seed"],
                               row["index"]) for row in manifest["samples"])
        workload = Workload(samples, "sha", "memory", manifest)
        plan_rows = tuple(QueueItem(f"m-{index:05d}", "measurement", index, index,
                                    f"gsm8k/test/{index:04d}", (), 17000 + index, CAP, True)
                          for index in range(2))
        plan = QueuePlan(plan_rows, plan_rows, 2, 2, 16, CAP, 1, 1, "queue-sha", "workload-sha")

        class FakeBaseDriver:
            def __init__(self, *args, **kwargs):
                self.report = args[3]
                self.report["requests"] = {}

        class FakeOriginal:
            def run_window(self, *args, request_count=None, **kwargs):
                driver = runtime._Driver(None, None, None, {}, _unused=FakeBaseDriver)
                live = driver.report["requests"]
                live["fifo-0000-task-000"] = {"output_ids": [42, 156892], "stop": "eos"}
                live["fifo-0001-task-001"] = {"output_ids": [43], "stop": "max_new_tokens"}
                live.pop("fifo-0001-task-001")
                live.pop("fifo-0000-task-000")
                return "speed-result"

        original = FakeOriginal()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(runtime, "_Driver", FakeBaseDriver):
                target = Path(directory) / "n16"
                shadow.install_output_export(original, plan, target)
                self.assertEqual(original.run_window(request_count=2), "speed-result")
                self.assertFalse(target.with_suffix(".outputs.pending.jsonl").exists())
                self.assertFalse(shadow.EXPORT_RECEIPT["written"])
                self.assertEqual(original.run_window(request_count=2), "speed-result")
            rows = [json.loads(line) for line in
                    target.with_suffix(".outputs.pending.jsonl").read_text().splitlines()]
            self.assertEqual([row["ordinal"] for row in rows], [0, 1])
            self.assertEqual([row["output_ids"] for row in rows], [[42, 156892], [43]])
            self.assertEqual({row["output_source"] for row in rows},
                             {"same_inference_request_report"})
            self.assertTrue(shadow.EXPORT_RECEIPT["written"])
            self.assertTrue(shadow.EXPORT_RECEIPT["written_after_stop_clock"])


class TestLaunchContract(unittest.TestCase):
    def test_guarded_sitecustomize_beats_h800_code_root_prepend(self):
        with tempfile.TemporaryDirectory() as directory:
            code_root = Path(directory)
            (code_root / "tools").mkdir()
            (code_root / "tools" / "__init__.py").write_text("")
            (code_root / "tools" / "mixedq_scheduler32.py").write_text(
                "SHADOW_MODULE = 'code-root'\n")
            target = Path(__file__).resolve().parents[1]
            repo = target.parent.parent
            path = f"{code_root}:{target}:{repo}"
            program = ("import tools.mixedq_scheduler32 as module; "
                       "print(module.SHADOW_MODULE)")
            guarded = dict(os.environ, PYTHONPATH=path, LLADA_GSM_MIXEDQ_ROOT=str(code_root),
                           LLADA_GSM_MIXEDQ_SHADOW="1", PYTHONDONTWRITEBYTECODE="1")
            value = subprocess.check_output([sys.executable, "-B", "-c", program],
                                            env=guarded, text=True).strip()
            self.assertEqual(value, "release.llada_gsm.tools.mixedq_scheduler32")
            # This control proves the test really reproduced h800's CODE_ROOT prepend.
            unguarded = dict(os.environ, PYTHONPATH=path, PYTHONDONTWRITEBYTECODE="1")
            unguarded.pop("LLADA_GSM_MIXEDQ_SHADOW", None)
            value = subprocess.check_output([sys.executable, "-B", "-c", program],
                                            env=unguarded, text=True).strip()
            self.assertEqual(value, "code-root")

    def test_native_counter_contract_forbids_estimation(self):
        audit = native_counter_audit()
        self.assertFalse(audit["observed"])
        for name in ("decoder_forwards", "decoder_q", "decoder_m2t", "decoder_t2t"):
            self.assertIsNone(audit[name])
        self.assertEqual(audit["estimation_policy"], "forbidden")

    def test_native_holder_contract_and_child_args(self):
        import importlib
        handoff = importlib.import_module("experiments.sdar-serving.gpu_handoff")
        from release.llada_gsm.holder import contract, install_entry
        original_entries = dict(handoff.ENTRIES)
        original_child_args = handoff.child_args
        try:
            install_entry(handoff)
            self.assertIn("llada-gsm-native", handoff.ENTRIES)
            child = handoff.child_args(
                "llada-gsm-native", 4, Path("/tmp/holder-run"),
                ["--workload", "manifest.json", "--batch", "256"])
            self.assertIn("--gpu-uuid", child)
            self.assertIn(handoff.UUID[4], child)
            self.assertIn("--output", child)
            report = contract(4, "/tmp/holder-run", sys.executable, child)
            self.assertTrue(report["holder"]["restore_on_exit"])
            self.assertEqual(report["holder"]["uuid"], handoff.UUID[4])
            self.assertFalse(report["gpu_started_in_contract"])
        finally:
            handoff.ENTRIES.clear()
            handoff.ENTRIES.update(original_entries)
            handoff.child_args = original_child_args

    def test_run_sh_dry_run_resolves_relative_manifest_file(self):
        repo = Path(__file__).resolve().parents[3]
        runner = repo / "release" / "llada_gsm" / "run.sh"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            workload = root / "manifest.json"
            write_json(workload, official_manifest())
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            output = "relative-output"
            env = dict(os.environ,
                       LLADA_GSM_PY=sys.executable,
                       LLADA_GSM_MIXEDQ_CODE_ROOT=str(repo),
                       PYTHONDONTWRITEBYTECODE="1")
            native = subprocess.check_output(
                [str(runner), "--arm", "native", "--batch", "16", "--workload",
                 str(workload), "--checkpoint", str(checkpoint), "--output", output,
                 "--gpu", "4", "--dry-run"], env=env, text=True)
            native_contract = json.loads(native)
            self.assertEqual(Path(native_contract["workload"]), workload.resolve())
            self.assertEqual(native_contract["holder"]["physical_gpu"], 4)
            # Do not silently run the original unoptimized or unpinned tree.
            rejected = subprocess.run(
                [str(runner), "--arm", "mixedq", "--batch", "16", "--workload",
                 str(workload), "--checkpoint", str(checkpoint), "--output", output,
                 "--gpu", "4", "--dry-run"], env=env, text=True, capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("missing sealed edge-r2 copy", rejected.stderr)

    def test_shadow_main_cannot_launch_mixedq(self):
        from release.llada_gsm.tools import mixedq_scheduler32 as shadow
        with self.assertRaisesRegex(RuntimeError, "use the sealed GSM8K launcher"):
            shadow.main()


if __name__ == "__main__":
    unittest.main()
