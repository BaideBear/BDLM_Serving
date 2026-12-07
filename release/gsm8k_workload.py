"""Frozen GSM8K main/test inputs and a separate, official offline scorer.

CPU only. No queue expansion, model imports, tokenization, or inference here.
``load_manifest`` and ``iter_requests`` never import the official scorer (which
itself imports torch). Only the explicit ``score`` command does so.

Build from the pinned upstream train.jsonl/test.jsonl, then share the resulting
manifest and source files between engines. References are *raw upstream answers*
and must never be sent as part of an inference request. Each test document gets
five train examples, drawn in test order with random.Random(1234), without chat
wrapping. Request seeds are 17000 + test index. Measurement queue construction
belongs to release/benchmark_queue.py.

The rendering follows the release protocol's Question/Answer, full train
solutions and blank-line separators, with an explicit final-answer instruction.
Scoring follows the user's updated protocol: upstream dataset.py:is_correct,
NOT lm-evaluation-harness strict-match. There is no local answer extractor.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
from typing import Any, Iterable


UPSTREAM_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
UPSTREAM_BASE = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    f"{UPSTREAM_REVISION}/grade_school_math"
)
SOURCE_SHA256 = {
    "train.jsonl": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test.jsonl": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
SCORER_SHA256 = "c22b81bccaaebfd1123be296e8b3c3dca3ddc704c46b70bf4a50603bb627e197"
TRAIN_COUNT = 7473
TEST_COUNT = 1319
FEWSHOT_COUNT = 5
FEWSHOT_SEED = 1234
REQUEST_SEED_BASE = 17000
SCHEMA = "gsm8k-workload/v1"
ANSWER_INSTRUCTION = "Solve step by step and end your response with #### <number>."
RENDERING = {
    "doc_to_text": "Question: {question}\nAnswer:",
    "target_delimiter": " ",
    "fewshot_delimiter": "\n\n",
    "query_suffix": " " + ANSWER_INSTRUCTION,
    "chat_template": None,
}
GENERATION = {
    "max_new_tokens": 512,
    "until": ["Question:", "</s>", "<|im_end|>"],
    "do_sample": False,
    "temperature": 0.0,
}


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json(raw: bytes):
    def invalid_constant(value):
        raise ValueError(f"non-finite JSON constant: {value}")

    return json.loads(raw, object_pairs_hook=_object, parse_constant=invalid_constant)


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{label} must be nonempty text without NUL")
    return value


def _integer(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _digest(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def read_split(path: str | Path, split: str) -> list[dict]:
    """Read only byte-identical upstream main data, in upstream line order."""
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")
    raw = Path(path).read_bytes()
    if sha256_bytes(raw) != SOURCE_SHA256[f"{split}.jsonl"]:
        raise ValueError(f"{split} source SHA-256 mismatch")
    rows = [_read_json(line) for line in raw.splitlines()]
    expected = TRAIN_COUNT if split == "train" else TEST_COUNT
    if len(rows) != expected:
        raise ValueError(f"{split} must contain {expected} documents")
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != {"question", "answer"}:
            raise ValueError(f"{split}/{i}: expected question and answer")
        _text(row["question"], f"{split}/{i} question")
        _text(row["answer"], f"{split}/{i} answer")
    return rows


def render_prompt(question: str, examples: list[dict]) -> str:
    """Render five full solutions and the unanswered query; no test answer."""
    _text(question, "question")
    if not isinstance(examples, list) or len(examples) != FEWSHOT_COUNT:
        raise ValueError("exactly five train examples are required")
    shots = []
    for example in examples:
        if not isinstance(example, dict):
            raise ValueError("train example must be an object")
        q = _text(example.get("question"), "train question")
        a = _text(example.get("answer"), "train answer")
        shots.append(f"Question: {q}\nAnswer: {a}")
    return "\n\n".join(shots) + f"\n\nQuestion: {question}\nAnswer: {ANSWER_INSTRUCTION}"


def _source_metadata() -> dict:
    return {
        name: {
            "file": name,
            "url": f"{UPSTREAM_BASE}/data/{name}",
            "sha256": digest,
        }
        for name, digest in SOURCE_SHA256.items()
    }


def _scorer_metadata() -> dict:
    return {
        "file": "dataset.py",
        "url": f"{UPSTREAM_BASE}/dataset.py",
        "sha256": SCORER_SHA256,
        "entrypoint": "is_correct",
        "execution": "offline-only",
    }


def build_manifest(source_dir: str | Path) -> dict:
    """Freeze all 1,319 unique test items. Does not download or import a scorer."""
    source_dir = Path(source_dir)
    train = read_split(source_dir / "train.jsonl", "train")
    test = read_split(source_dir / "test.jsonl", "test")
    rng = random.Random(FEWSHOT_SEED)
    samples = []
    for i, doc in enumerate(test):
        indices = rng.sample(range(TRAIN_COUNT), FEWSHOT_COUNT)
        prompt = render_prompt(doc["question"], [train[j] for j in indices])
        samples.append({
            "index": i,
            "dataset": "gsm8k",
            "task_id": f"gsm8k/test/{i:04d}",
            "prompt": prompt,
            "prompt_sha256": sha256_bytes(prompt.encode("utf-8")),
            "reference": doc["answer"],
            "seed": REQUEST_SEED_BASE + i,
            "fewshot_ids": [f"gsm8k/train/{j:04d}" for j in indices],
        })
    result = {
        "schema": SCHEMA,
        "dataset": "gsm8k",
        "config": "main",
        "split": "test",
        "unique_count": TEST_COUNT,
        "upstream_revision": UPSTREAM_REVISION,
        "sources": _source_metadata(),
        "scorer": _scorer_metadata(),
        "fewshot": {"count": FEWSHOT_COUNT, "split": "train", "seed": FEWSHOT_SEED,
                    "selection": "random.Random(seed).sample per test item in source order"},
        "request_seed_base": REQUEST_SEED_BASE,
        "rendering": deepcopy(RENDERING),
        "generation": deepcopy(GENERATION),
        "reference_usage": "offline scoring only; raw upstream answer",
        "samples": samples,
        "task_ids_sha256": sha256_bytes(_json_bytes([s["task_id"] for s in samples])),
        "samples_sha256": sha256_bytes(_json_bytes(samples)),
    }
    validate_manifest(result)
    return result


def validate_manifest(manifest: dict) -> None:
    """Validate structure, complete ordered IDs, seeds and content digests."""
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    expected = {
        "schema": SCHEMA, "dataset": "gsm8k", "config": "main", "split": "test",
        "unique_count": TEST_COUNT, "upstream_revision": UPSTREAM_REVISION,
        "sources": _source_metadata(), "scorer": _scorer_metadata(),
        "fewshot": {"count": FEWSHOT_COUNT, "split": "train", "seed": FEWSHOT_SEED,
                    "selection": "random.Random(seed).sample per test item in source order"},
        "request_seed_base": REQUEST_SEED_BASE, "rendering": RENDERING,
        "generation": GENERATION,
        "reference_usage": "offline scoring only; raw upstream answer",
    }
    for key, value in expected.items():
        # JSON comparison distinguishes bools/floats from integer metadata.
        if key not in manifest or _json_bytes(manifest[key]) != _json_bytes(value):
            raise ValueError(f"manifest {key} does not match the frozen protocol")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or len(samples) != TEST_COUNT:
        raise ValueError(f"samples must contain the full {TEST_COUNT}-item test split")
    rng = random.Random(FEWSHOT_SEED)
    for i, row in enumerate(samples):
        if not isinstance(row, dict):
            raise ValueError(f"sample {i} must be an object")
        if row.get("task_id") != f"gsm8k/test/{i:04d}":
            raise ValueError(f"sample {i}: task_id duplicate, missing, or out of order")
        if _integer(row.get("index"), "index") != i or row.get("dataset") != "gsm8k":
            raise ValueError(f"sample {i}: invalid index or dataset")
        if _integer(row.get("seed"), "seed") != REQUEST_SEED_BASE + i:
            raise ValueError(f"sample {i}: seed mismatch")
        prompt = _text(row.get("prompt"), "prompt")
        _text(row.get("reference"), "reference")
        if not prompt.endswith("\nAnswer: " + ANSWER_INSTRUCTION):
            raise ValueError(f"sample {i}: missing final-answer instruction")
        if _digest(row.get("prompt_sha256"), "prompt_sha256") != sha256_bytes(prompt.encode("utf-8")):
            raise ValueError(f"sample {i}: prompt SHA-256 mismatch")
        expected_ids = [f"gsm8k/train/{j:04d}" for j in rng.sample(range(TRAIN_COUNT), FEWSHOT_COUNT)]
        if row.get("fewshot_ids") != expected_ids:
            raise ValueError(f"sample {i}: few-shot IDs mismatch")
    for key, value in (
        ("samples_sha256", samples),
        ("task_ids_sha256", [s["task_id"] for s in samples]),
    ):
        if _digest(manifest.get(key), key) != sha256_bytes(_json_bytes(value)):
            raise ValueError(f"{key} mismatch")


def load_manifest(path: str | Path, expected_sha256: str | None = None) -> dict:
    """Verify the file and reconstruct it against adjacent pinned data.

    Run once before inference timing. No scorer file is read or imported.
    Keep train.jsonl and test.jsonl beside the manifest for source verification.
    """
    path = Path(path)
    raw = path.read_bytes()
    if expected_sha256 is not None:
        if sha256_bytes(raw) != _digest(expected_sha256, "expected_sha256"):
            raise ValueError("manifest file SHA-256 mismatch")
    manifest = _read_json(raw)
    validate_manifest(manifest)
    if manifest != build_manifest(path.parent):
        raise ValueError("manifest differs from the pinned source rendering")
    return manifest


def iter_requests(manifest: dict) -> Iterable[dict]:
    """Yield one pass of engine-neutral inputs, with no scoring references."""
    validate_manifest(manifest)
    for sample in manifest["samples"]:
        yield {key: sample[key] for key in ("task_id", "prompt", "prompt_sha256", "seed")}


def load_official_scorer(path: str | Path):
    """OFFLINE ONLY: verify the complete upstream file before importing it."""
    path = Path(path)
    raw = path.read_bytes()
    if sha256_bytes(raw) != SCORER_SHA256:
        raise ValueError("official dataset.py SHA-256 mismatch")
    # Compile the verified bytes, avoiding stale .pyc and a read/execute race.
    spec = importlib.util.spec_from_loader("_gsm8k_official_dataset", loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module.is_correct


def score_offline(manifest: dict, outputs: Iterable[dict], scorer_path: str | Path) -> dict:
    """Score a *complete unique pass* with official is_correct, after inference.

    Each output must contain task_id and completion (decoded continuation only).
    Failed/empty generations use completion=""; retain every ID and the full
    denominator. Queue padding/repeats must be removed by the queue's first-pass
    bookkeeping before invoking this command. Duplicates/missing/unknown IDs
    are rejected, not silently skipped or scored with a smaller denominator.
    """
    validate_manifest(manifest)
    expected_ids = {s["task_id"] for s in manifest["samples"]}
    by_id = {}
    for output in outputs:
        if not isinstance(output, dict):
            raise ValueError("output must be an object")
        task_id = output.get("task_id")
        if not isinstance(task_id, str) or task_id not in expected_ids:
            raise ValueError(f"unknown output task_id: {task_id!r}")
        if task_id in by_id:
            raise ValueError(f"duplicate output task_id: {task_id}")
        if not isinstance(output.get("completion"), str):
            raise ValueError(f"{task_id}: completion must be text; use empty text for failure")
        by_id[task_id] = output["completion"]
    if set(by_id) != expected_ids:
        raise ValueError(f"incomplete first pass: {len(expected_ids - set(by_id))} missing IDs")
    is_correct = load_official_scorer(scorer_path)
    rows = [
        {"task_id": sample["task_id"],
         "correct": bool(is_correct(by_id[sample["task_id"]], {"answer": sample["reference"]}))}
        for sample in manifest["samples"]
    ]
    correct = sum(row["correct"] for row in rows)
    return {
        "metric": "openai/grade-school-math:dataset.py:is_correct",
        "scorer": _scorer_metadata(), "samples_sha256": manifest["samples_sha256"],
        "count": TEST_COUNT, "correct": correct, "accuracy": correct / TEST_COUNT,
        "results": rows,
    }


def _write_new(path: str | Path, value: Any) -> str:
    raw = _json_bytes(value) + b"\n"
    with Path(path).open("xb") as stream:
        stream.write(raw)
    return sha256_bytes(raw)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="freeze unique inputs; no queue expansion")
    build.add_argument("--source-dir", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    for command in ("verify", "score"):
        child = commands.add_parser(command)
        child.add_argument("--manifest", type=Path, required=True)
        child.add_argument("--sha256")
        if command == "score":
            child.add_argument("--outputs", type=Path, required=True, help="first-pass completion JSONL")
            child.add_argument("--scorer", type=Path, required=True, help="pinned official dataset.py")
            child.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "build":
        if args.output.parent.resolve() != args.source_dir.resolve():
            parser.error("manifest must be beside train.jsonl and test.jsonl")
        manifest = build_manifest(args.source_dir)
        digest = _write_new(args.output, manifest)
    else:
        guard = nullcontext()
        if args.command == "score":
            if __package__:
                from .phase_gate import offline_scoring
            else:
                from phase_gate import offline_scoring
            guard = offline_scoring()
        try:
            with guard:
                manifest = load_manifest(args.manifest, args.sha256)
                digest = sha256_bytes(args.manifest.read_bytes())
                if args.command == "score":
                    outputs = [_read_json(line) for line in args.outputs.read_bytes().splitlines()]
                    result = score_offline(manifest, outputs, args.scorer)
                    digest = _write_new(args.output, result)
                    print(json.dumps({k: v for k, v in result.items() if k != "results"}))
        except BlockingIOError:
            parser.exit(75, "benchmark phase busy; no score written\n")
    print(json.dumps({"command": args.command, "unique_count": manifest["unique_count"],
                      "sha256": digest, "samples_sha256": manifest["samples_sha256"],
                      "task_ids_sha256": manifest["task_ids_sha256"]}))


if __name__ == "__main__":
    main()
