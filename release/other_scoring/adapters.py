"""Render frozen inputs and adapt unique first-pass continuations for scorers.

Preparation only: no scoring entry point is imported, called, or reimplemented.
In particular, importing upstream MBPP utils would execute its code self-test;
we read its literal few-shot examples using ast.literal_eval instead.
"""

from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path
import re

from .sources import LOCK_SHA256, VerifiedSources, json_bytes, jsonl, parse_json, sha256, write_new


TASKS = {
    "humaneval": {"count": 164, "config": None, "split": "test", "num_fewshot": 0},
    "mbpp": {"count": 500, "config": "full", "split": "test", "num_fewshot": 3},
    "ifeval": {"count": 541, "config": None, "split": "train", "num_fewshot": 0},
}
HUMAN_DATA = "human_eval/data/HumanEval.jsonl.gz"
MBPP_DATA = "google_research/mbpp/mbpp.jsonl"
IFEVAL_DATA = "google_research/instruction_following_eval/data/input_data.jsonl"
MBPP_UTILS = "lm_eval/lm_eval/tasks/mbpp/utils.py"
MBPP_YAML = "lm_eval/lm_eval/tasks/mbpp/mbpp.yaml"
SCHEMA = "other-scoring-workload/v1"


def text(value, label, *, empty=False):
    if not isinstance(value, str) or "\x00" in value or (not empty and not value.strip()):
        raise ValueError(f"{label} must be text" + ("" if empty else " and nonempty"))
    return value


def integer(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def digest(value, label):
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def fewshot_literals(raw: bytes) -> list[dict]:
    """Read a literal return value, without executing any upstream Python."""
    tree = ast.parse(raw.decode("utf-8"))
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == "list_fewshot_samples"]
    if len(functions) != 1 or len(functions[0].body) != 1:
        raise ValueError("unsupported upstream few-shot function")
    node = functions[0].body[0]
    if not isinstance(node, ast.Return):
        raise ValueError("few-shot examples must be a literal return value")
    examples = ast.literal_eval(node.value)
    if not isinstance(examples, list) or [e["task_id"] for e in examples] != [2, 3, 4]:
        raise ValueError("expected the official MBPP three examples, IDs 2, 3, 4")
    return examples


def _yaml_string(raw: bytes, key: str) -> str:
    """Read a JSON-quoted scalar in the pinned YAML; never construct !function."""
    values = [line[len(key) + 2:] for line in raw.decode("utf-8").splitlines()
              if line.startswith(key + ": ")]
    if len(values) != 1:
        raise ValueError(f"missing or ambiguous template field: {key}")
    result = json.loads(values[0])
    return text(result, key, empty=True)


def render_mbpp(doc: dict, examples: list[dict], template: str) -> str:
    """Render the upstream simple template without changing candidate code."""
    if len(examples) != 3 or [e["task_id"] for e in examples] != [2, 3, 4]:
        raise ValueError("MBPP must use the three task-config examples")

    def render(item):
        values = {"text": text(item["text"], "MBPP text")}
        if len(item["test_list"]) != 3:
            raise ValueError("MBPP requires the original three assertions")
        values.update({f"test_list[{i}]": text(t, "test assertion")
                       for i, t in enumerate(item["test_list"])})
        matches = re.findall(r"{{(.*?)}}", template)
        if set(matches) != set(values):
            raise ValueError("unsupported upstream MBPP prompt template")
        return re.sub(r"{{(.*?)}}", lambda match: values[match.group(1)], template)

    shots = [render(example) + text(example["code"], "few-shot code") + "\n[DONE]"
             for example in examples]
    return "\n\n".join(shots) + "\n\n" + render(doc)


def _reference(task, ref):
    if not isinstance(ref, dict):
        raise ValueError("reference must retain the original document object")
    if task == "humaneval":
        for key in ("task_id", "prompt", "entry_point", "canonical_solution", "test"):
            text(ref.get(key), "HumanEval " + key)
    elif task == "mbpp":
        integer(ref.get("task_id"), "MBPP task_id")
        text(ref.get("text"), "MBPP text")
        text(ref.get("code"), "MBPP canonical code")
        if not isinstance(ref.get("test_list"), list) or len(ref["test_list"]) != 3:
            raise ValueError("MBPP reference must contain three test_list assertions")
        for assertion in ref["test_list"]:
            text(assertion, "MBPP assertion")
    else:
        integer(ref.get("key"), "IFEval key")
        text(ref.get("prompt"), "IFEval prompt")
        instructions, kwargs = ref.get("instruction_id_list"), ref.get("kwargs")
        if (not isinstance(instructions, list) or not instructions
                or not isinstance(kwargs, list) or len(instructions) != len(kwargs)):
            raise ValueError("IFEval instruction IDs and kwargs must align")
        for instruction, arguments in zip(instructions, kwargs):
            text(instruction, "instruction ID")
            if not isinstance(arguments, dict):
                raise ValueError("IFEval instruction kwargs must be objects")


def build_manifest(task: str, source_dir: str | Path) -> dict:
    """Freeze the complete split in original source order. No queue padding."""
    if task not in TASKS:
        raise ValueError("task must be humaneval, mbpp or ifeval")
    sources = VerifiedSources(source_dir)
    examples, template = [], None
    if task == "humaneval":
        docs = sources.records(HUMAN_DATA)
    elif task == "mbpp":
        docs = [d for d in sources.records(MBPP_DATA) if 11 <= d["task_id"] <= 510]
        examples = fewshot_literals(sources.raw(MBPP_UTILS))
        config = sources.raw(MBPP_YAML)
        if _yaml_string(config, "target_delimiter") != "":
            raise ValueError("unexpected MBPP target delimiter")
        template = _yaml_string(config, "doc_to_text")
    else:
        docs = sources.records(IFEVAL_DATA)
    samples = []
    for index, doc in enumerate(docs):
        _reference(task, doc)
        if task == "humaneval":
            task_id, source_id, prompt = doc["task_id"], doc["task_id"], doc["prompt"]
        elif task == "mbpp":
            source_id = doc["task_id"]
            task_id, prompt = f"mbpp/{source_id}", render_mbpp(doc, examples, template)
        else:
            source_id = doc["key"]
            task_id, prompt = f"ifeval/{source_id}", doc["prompt"]
        samples.append({
            "index": index, "task_id": task_id, "source_id": source_id,
            "prompt": prompt, "prompt_sha256": sha256(prompt.encode("utf-8")),
            "reference": deepcopy(doc), "seed": 17000 + index,
            "fewshot_ids": [e["task_id"] for e in examples],
        })
    manifest = {
        "schema": SCHEMA, "task": task, **TASKS[task],
        "source_lock_sha256": LOCK_SHA256,
        "samples": samples,
        "samples_sha256": sha256(json_bytes(samples)),
        "task_ids_sha256": sha256(json_bytes([s["task_id"] for s in samples])),
        "generation_limit": 512,
        "reference_usage": "offline scoring only",
    }
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: dict) -> None:
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("task"), str)
            or manifest["task"] not in TASKS):
        raise ValueError("unknown workload task")
    task = manifest["task"]
    fixed = {"schema": SCHEMA, **TASKS[task], "source_lock_sha256": LOCK_SHA256,
             "generation_limit": 512, "reference_usage": "offline scoring only"}
    for key, value in fixed.items():
        if key not in manifest or json_bytes(manifest[key]) != json_bytes(value):
            raise ValueError(f"frozen manifest field mismatch: {key}")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or len(samples) != TASKS[task]["count"]:
        raise ValueError("manifest must contain the complete unique evaluation split")
    ids, prompts = set(), set()
    for i, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError("sample must be an object")
        if integer(sample.get("index"), "index") != i:
            raise ValueError("sample order mismatch")
        if integer(sample.get("seed"), "seed") != 17000 + i:
            raise ValueError("request seed mismatch")
        task_id = text(sample.get("task_id"), "task_id")
        if task_id in ids:
            raise ValueError("duplicate task_id")
        ids.add(task_id)
        prompt = text(sample.get("prompt"), "prompt")
        if digest(sample.get("prompt_sha256"), "prompt_sha256") != sha256(prompt.encode("utf-8")):
            raise ValueError("prompt SHA-256 mismatch")
        ref = sample.get("reference")
        _reference(task, ref)
        if task == "humaneval":
            if task_id != f"HumanEval/{i}" or sample.get("source_id") != task_id:
                raise ValueError("HumanEval must cover IDs 0..163 in source order")
            if ref["task_id"] != task_id or prompt != ref["prompt"]:
                raise ValueError("HumanEval must preserve the raw function prompt")
        elif task == "mbpp":
            if (task_id != f"mbpp/{i + 11}" or type(sample.get("source_id")) is not int
                    or sample["source_id"] != i + 11 or ref["task_id"] != i + 11):
                raise ValueError("MBPP full/test must cover IDs 11..510")
        else:
            if (type(sample.get("source_id")) is not int or sample["source_id"] != ref["key"]
                    or task_id != f"ifeval/{ref['key']}" or prompt != ref["prompt"]):
                raise ValueError("IFEval key/prompt mismatch")
            if prompt in prompts:
                raise ValueError("duplicate IFEval prompt would overwrite official lookup")
        prompts.add(prompt)
        if sample.get("fewshot_ids") != ([2, 3, 4] if task == "mbpp" else []):
            raise ValueError("few-shot selection mismatch")
    for key, value in (("samples_sha256", samples),
                       ("task_ids_sha256", [s["task_id"] for s in samples])):
        if digest(manifest.get(key), key) != sha256(json_bytes(value)):
            raise ValueError(f"{key} mismatch")


def load_manifest(path: str | Path, source_dir: str | Path,
                  expected_sha256: str | None = None) -> dict:
    raw = Path(path).read_bytes()
    if expected_sha256 is not None and sha256(raw) != digest(expected_sha256, "manifest SHA-256"):
        raise ValueError("manifest file SHA-256 mismatch")
    manifest = parse_json(raw)
    validate_manifest(manifest)
    if manifest != build_manifest(manifest["task"], source_dir):
        raise ValueError("manifest differs from pinned upstream source rendering")
    return manifest


def requests(manifest: dict) -> list[dict]:
    """Engine-neutral unique inputs. Never include scoring references."""
    validate_manifest(manifest)
    return [{k: s[k] for k in ("task_id", "prompt", "prompt_sha256", "seed")}
            for s in manifest["samples"]]


def align_outputs(manifest: dict, outputs: list[dict]) -> list[str]:
    """Check a caller-selected unique first pass; never choose among repeats."""
    validate_manifest(manifest)
    if not isinstance(outputs, list):
        raise ValueError("outputs must be JSONL records")
    samples = {s["task_id"]: s for s in manifest["samples"]}
    by_id = {}
    for output in outputs:
        if not isinstance(output, dict):
            raise ValueError("output record must be an object")
        task_id = output.get("task_id")
        if not isinstance(task_id, str) or task_id not in samples:
            raise ValueError(f"unknown output task_id: {task_id!r}")
        if task_id in by_id:
            raise ValueError(f"duplicate output task_id: {task_id}")
        completion = text(output.get("completion"), "completion", empty=True)
        sample = samples[task_id]
        if "prompt_sha256" in output and output["prompt_sha256"] != sample["prompt_sha256"]:
            raise ValueError("output prompt SHA-256 mismatch")
        if "request_index" in output:
            if integer(output["request_index"], "request_index") != sample["index"]:
                raise ValueError("output is not the unique first-pass request")
        by_id[task_id] = completion
    if len(by_id) != len(samples):
        raise ValueError(f"incomplete first pass: {len(samples) - len(by_id)} missing task IDs")
    return [by_id[s["task_id"]] for s in manifest["samples"]]


def scoring_payload(task: str, manifest: dict, outputs: list[dict]) -> dict:
    """Return scorer input *data*. Preserve raw continuations, including fences."""
    if task != manifest.get("task"):
        raise ValueError("scorer task/workload mismatch")
    aligned = align_outputs(manifest, outputs)
    samples = manifest["samples"]
    if task == "humaneval":
        return {"samples": [{"task_id": s["source_id"], "completion": c}
                            for s, c in zip(samples, aligned)]}
    if task == "mbpp":
        return {
            "references": ["\n".join(s["reference"]["test_list"]) for s in samples],
            "predictions": [[c] for c in aligned],
        }
    return {"responses": [{"prompt": s["prompt"], "response": c}
                          for s, c in zip(samples, aligned)]}


def _jsonl_bytes(rows):
    return b"".join(json_bytes(row) + b"\n" for row in rows)


def prepare_bundle(manifest_path: str | Path, source_dir: str | Path,
                   outputs_path: str | Path, destination: str | Path,
                   expected_sha256: str | None = None) -> dict:
    """Create an auditable, non-executable scoring input bundle in a new dir."""
    manifest = load_manifest(manifest_path, source_dir, expected_sha256)
    raw_outputs = Path(outputs_path).read_bytes()
    payload = scoring_payload(manifest["task"], manifest, jsonl(raw_outputs))
    task = manifest["task"]
    sources = VerifiedSources(source_dir)
    if task == "humaneval":
        files = {"samples.jsonl": _jsonl_bytes(payload["samples"]),
                 "problems.jsonl.gz": sources.raw(HUMAN_DATA)}
        invocation = {
            "entrypoint": "human_eval.evaluation.evaluate_functional_correctness",
            "kwargs": {"sample_file": "samples.jsonl", "problem_file": "problems.jsonl.gz", "k": [1]},
            "metrics": ["pass@1"],
        }
    elif task == "mbpp":
        files = {"code_eval_inputs.json": json_bytes(payload) + b"\n",
                 "task_map.jsonl": _jsonl_bytes(
                     [{"task_id": s["task_id"], "code_eval_index": s["index"],
                       "source_id": s["source_id"]} for s in manifest["samples"]])}
        invocation = {
            "entrypoint": "lm_eval.tasks.mbpp.utils.pass_at_1",
            "kwargs_file": "code_eval_inputs.json",
            "executor": "hf_code_eval/code_eval.py (pinned local source, k=[1])",
            "metrics": ["pass@1"],
            "attribution": "Google original MBPP tests + Hugging Face code_eval executor",
        }
    else:
        files = {"input_data.jsonl": sources.raw(IFEVAL_DATA),
                 "responses.jsonl": _jsonl_bytes(payload["responses"])}
        invocation = {
            "module": "instruction_following_eval.evaluation_main",
            "flags": {"input_data": "input_data.jsonl", "input_response_data": "responses.jsonl",
                      "output_dir": "official_results"},
            "metrics": ["prompt_level_strict_acc", "inst_level_strict_acc",
                        "prompt_level_loose_acc", "inst_level_loose_acc"],
            "primary_metric": "prompt_level_strict_acc",
        }
    files["sources.lock.json"] = Path(__file__).with_name("sources.lock.json").read_bytes()
    files["first_pass.jsonl"] = raw_outputs
    receipt = {
        "schema": "other-scoring-bundle/v1", "task": task, "count": TASKS[task]["count"],
        "status": "prepared_not_scored", "source_lock_sha256": LOCK_SHA256,
        "manifest_sha256": sha256(Path(manifest_path).read_bytes()),
        "samples_sha256": manifest["samples_sha256"],
        "task_ids_sha256": manifest["task_ids_sha256"],
        "first_pass_sha256": sha256(raw_outputs),
        "invocation": invocation,
        "files": {name: {"sha256": sha256(raw), "bytes": len(raw)} for name, raw in files.items()},
        "pending_acceptance": [
            "Real inference first-pass export and matching run receipt",
            "Pinned scorer dependencies and runtime environment receipt",
        ] + (["Independent CPU sandbox: no network/credentials; resource limits; execution tests"]
             if task in ("humaneval", "mbpp") else
             ["Official IFEval strict/loose evaluation and NLTK/language resources"]),
    }
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for name, raw in files.items():
        with (destination / name).open("xb") as stream:
            stream.write(raw)
    write_new(destination / "bundle.json", receipt)
    return receipt
