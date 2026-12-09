"""Top-level ``samples`` workload bridge and finite GSM8K FIFO construction.

The JSON contract is explicit and deliberately keeps the complete five-shot
prompt::

    {"samples": [{"task_id": "...", "prompt": "...",
                  "reference": "...", "seed": 123}, ...]}

``prompt`` is the full benchmark prompt.  Neither planning nor the bridge
truncates or shortens it.  LLaDA's registered chat template is applied only
after validation, separately for each distinct question.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

CAP = 512
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
GSM8K_UNIQUE = 1319
EOS_ID = 156892
MASK_ID = 156895
EXPECTED_COUNTS = {
    (GSM8K_UNIQUE, 16): 1328,
    (GSM8K_UNIQUE, 32): 1344,
    (GSM8K_UNIQUE, 64): 1344,
    (GSM8K_UNIQUE, 128): 1408,
    (GSM8K_UNIQUE, 256): 1536,
}


class WorkloadError(ValueError):
    pass


class QueueSourceUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Sample:
    task_id: str
    prompt: str
    reference: str | dict
    seed: int
    index: int

    def identity(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "task_id": self.task_id,
            "prompt_sha256": _text_sha256(self.prompt),
            "prompt_utf8_bytes": len(self.prompt.encode("utf-8")),
            "reference_sha256": (_text_sha256(self.reference) if isinstance(self.reference, str)
                                 else _canonical_sha256(self.reference)),
            "seed": self.seed,
        }

    def bridge_row(self) -> dict[str, str | int]:
        """Return the complete row; this is an audit interface, not a preview."""
        return {"task_id": self.task_id, "prompt": self.prompt,
                "reference": self.reference, "seed": self.seed}


@dataclass(frozen=True)
class Workload:
    samples: tuple[Sample, ...]
    payload_sha256: str
    source: str
    manifest: Mapping[str, Any] | None = None

    @property
    def unique_count(self) -> int:
        return len(self.samples)

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(sample.task_id for sample in self.samples)

    def bridge_rows(self) -> list[dict[str, str | int]]:
        return [sample.bridge_row() for sample in self.samples]


def _text_sha256(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _canonical_sha256(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    return sha256(blob).hexdigest()


def load_workload(path: str | Path, *, expected_unique: int | None = GSM8K_UNIQUE,
                  require_manifest: bool = False) -> Workload:
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise WorkloadError(f"cannot read workload {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise WorkloadError(f"workload is not valid JSON: {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise WorkloadError("workload top level must be an object")
    rows = raw.get("samples")
    if not isinstance(rows, list) or not rows:
        raise WorkloadError("workload top level must contain a nonempty 'samples' list")
    manifest: Mapping[str, Any] | None = None
    if raw.get("schema") == "sharegpt-serving-workload/v1":
        rows = raw.get("samples")
        if not isinstance(rows, list) or not rows or raw.get("count") != len(rows):
            raise WorkloadError("ShareGPT manifest has no samples or a count mismatch")
        if len({r.get("task_id") for r in rows}) != len(rows):
            raise WorkloadError("ShareGPT manifest has duplicate task IDs")
        return Workload(samples=tuple(
            Sample(index=i, task_id=str(r["task_id"]), prompt=str(r["prompt"]),
                   reference=r.get("reference", {"scoring": "not_applicable"}),
                   seed=int(r.get("seed", 17000 + i))) for i, r in enumerate(rows)),
            payload_sha256=sha256(path.read_bytes()).hexdigest(), source=str(path), manifest=raw)
    other = raw.get("schema") == "other-scoring-workload/v1"
    if other:
        from release.eval_manifest import checked
        checked(path, raw)
        expected_unique = raw["count"]
        manifest = raw
    elif raw.get("schema") is not None:
        from release.gsm8k_workload import SCHEMA, validate_manifest
        if raw["schema"] != SCHEMA:
            raise WorkloadError(f"workload schema must be {SCHEMA!r}")
        try:
            validate_manifest(raw)
        except ValueError as exc:
            raise WorkloadError(f"official GSM8K manifest is invalid: {exc}") from exc
        manifest = raw

    samples: list[Sample] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise WorkloadError(f"samples[{index}] must be an object")
        missing = [key for key in ("task_id", "prompt", "reference", "seed")
                   if key not in row]
        if missing:
            raise WorkloadError(f"samples[{index}] is missing fields {missing}")
        task_id, prompt, reference, seed = (
            row["task_id"], row["prompt"], row["reference"], row["seed"])
        if not isinstance(task_id, str) or not task_id:
            raise WorkloadError(f"samples[{index}].task_id must be a nonempty string")
        if task_id in seen:
            raise WorkloadError(f"repeated task_id {task_id!r}")
        seen.add(task_id)
        if not isinstance(prompt, str) or not prompt:
            raise WorkloadError(
                f"samples[{index}].prompt must be a nonempty string; refusing to synthesize a 5-shot prompt")
        if not other and (not isinstance(reference, str) or not reference):
            raise WorkloadError(f"samples[{index}].reference must be a nonempty string")
        if type(seed) is not int or seed < 0 or seed >= (1 << 63):
            raise WorkloadError(f"samples[{index}].seed must be an integer in [0, 2**63)")
        samples.append(Sample(task_id, prompt, reference, seed, index))

    if expected_unique is not None and len(samples) != expected_unique:
        raise WorkloadError(
            f"formal GSM8K requires {expected_unique} unique samples; got {len(samples)}")
    workload = Workload(tuple(samples), _canonical_sha256([asdict(s) for s in samples]),
                        str(path), manifest)
    if require_manifest and manifest is None:
        raise WorkloadError(
            "run/plan requires gsm8k-workload/v1 metadata because official scoring "
            "must call release.gsm8k_workload.score_offline")
    return workload


def queue_source_module():
    try:
        return importlib.import_module("release.benchmark_queue")
    except ModuleNotFoundError as exc:
        raise QueueSourceUnavailable(
            "release/benchmark_queue.py is required; do not duplicate its queue formula"
        ) from exc


def measurement_count(unique_count: int, batch: int) -> int:
    if type(unique_count) is not int or unique_count <= 0:
        raise WorkloadError("unique_count must be a positive integer")
    if batch not in BATCHES:
        raise WorkloadError(f"batch must be one of {BATCHES}")
    module = queue_source_module()
    function = getattr(module, "measurement_count", None)
    if not callable(function):
        raise QueueSourceUnavailable("release.benchmark_queue lacks measurement_count")
    count = function(unique_count, batch)
    if type(count) is not int or count <= 0:
        raise WorkloadError("measurement_count returned a nonpositive non-integer")
    if count % batch:
        raise WorkloadError(f"count {count} is not a multiple of batch {batch}")
    expected = EXPECTED_COUNTS.get((unique_count, batch))
    if expected is not None and count != expected:
        raise WorkloadError(
            f"queue source returned {count} for ({unique_count}, {batch}); expected {expected}")
    return count


def queue_rows(unique_count: int, batch: int) -> list[dict[str, int | bool]]:
    module = queue_source_module()
    generator = getattr(module, "measurement_rows", None)
    if not callable(generator):
        raise QueueSourceUnavailable("release.benchmark_queue lacks measurement_rows")
    return [dict(ordinal=ordinal, queue_index=index, first_pass=bool(score))
            for ordinal, index, score in generator(unique_count, batch)]


@dataclass(frozen=True)
class QueueItem:
    rid: str
    phase: str
    ordinal: int
    queue_index: int
    task_id: str
    input_ids: tuple[int, ...]
    seed: int
    max_new_tokens: int
    first_pass: bool

    def manifest(self) -> dict[str, Any]:
        return {
            "rid": self.rid,
            "phase": self.phase,
            "ordinal": self.ordinal,
            "queue_index": self.queue_index,
            "task_id": self.task_id,
            "input_ids_sha256": _text_sha256(json.dumps(
                list(self.input_ids), separators=(",", ":"))),
            "input_ids_length": len(self.input_ids),
            "seed": self.seed,
            "max_new_tokens": self.max_new_tokens,
            "first_pass": self.first_pass,
        }


@dataclass(frozen=True)
class QueuePlan:
    warmup: tuple[QueueItem, ...]
    measurement: tuple[QueueItem, ...]
    count: int
    unique_count: int
    batch: int
    cap: int
    min_prompt_tokens: int
    max_prompt_tokens: int
    queue_sha256: str
    workload_sha256: str

    @property
    def warmup_count(self) -> int:
        return len(self.warmup)

    def all_rows(self) -> tuple[QueueItem, ...]:
        return (*self.warmup, *self.measurement)

    def first_pass(self) -> tuple[QueueItem, ...]:
        return tuple(row for row in self.measurement if row.first_pass)

    def manifests(self) -> list[dict[str, Any]]:
        return [row.manifest() for row in self.all_rows()]


def load_llada_tokenizer(checkpoint: str | Path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint), local_files_only=True, trust_remote_code=False)
    if tokenizer.eos_token_id != EOS_ID:
        raise WorkloadError(f"LLaDA EOS id is {tokenizer.eos_token_id!r}, expected {EOS_ID}")
    if tokenizer.convert_tokens_to_ids("<|mask|>") != MASK_ID:
        raise WorkloadError("LLaDA <|mask|> token does not have the registered id")
    return tokenizer


def build_queue(workload: Workload, tokenizer, *, batch: int,
                warmup_count: int | None = None, cap: int = CAP) -> QueuePlan:
    if batch not in BATCHES:
        raise WorkloadError(f"batch must be one of {BATCHES}")
    if cap != CAP:
        raise WorkloadError("formal GSM8K speed cap is exactly 512")
    expected_warmup = max(256, 2 * batch)
    if batch < 16 and os.environ.get("MIXEDQ_WARMUP_COUNT"):
        expected_warmup = int(os.environ["MIXEDQ_WARMUP_COUNT"])
    if warmup_count is None:
        warmup_count = expected_warmup
    if warmup_count != expected_warmup:
        raise WorkloadError(
            f"LLaDA warmup must be max(256, 2*batch) = {expected_warmup}, got {warmup_count}")

    count = measurement_count(workload.unique_count, batch)
    rows = queue_rows(workload.unique_count, batch)
    if len(rows) != count:
        raise WorkloadError("queue source count and rows disagree")
    cache: dict[str, tuple[int, ...]] = {}

    def item(phase: str, ordinal: int, queue_index: int, first_pass: bool) -> QueueItem:
        sample = workload.samples[queue_index]
        ids = cache.get(sample.prompt)
        if ids is None:
            encoded = tokenizer.apply_chat_template(
                [{"role": "user", "content": sample.prompt}], tokenize=True,
                add_generation_prompt=True)
            if hasattr(encoded, "tolist"):
                encoded = encoded.tolist()
            ids = tuple(int(value) for value in encoded)
            if not ids or any(value < 0 for value in ids):
                raise WorkloadError(f"invalid prompt token IDs for {sample.task_id}")
            if MASK_ID in ids:
                raise WorkloadError(f"prompt {sample.task_id} contains the generation mask")
            cache[sample.prompt] = ids
        prefix = "w" if phase == "warmup" else "m"
        return QueueItem(f"llada-gsm-{prefix}-{ordinal:05d}", phase, ordinal, queue_index,
                         sample.task_id, ids, sample.seed, cap, first_pass)

    warmup = tuple(item("warmup", ordinal, ordinal % workload.unique_count, False)
                   for ordinal in range(warmup_count))
    measurement = tuple(item("measurement", row["ordinal"], row["queue_index"],
                             row["first_pass"]) for row in rows)
    if len({row.rid for row in (*warmup, *measurement)}) != warmup_count + count:
        raise WorkloadError("request IDs are not unique")
    first_ids = {row.task_id for row in measurement if row.first_pass}
    if batch < 16 and os.environ.get("MIXEDQ_MEASUREMENT_COUNT"):
        if len(first_ids) != count:
            raise WorkloadError("the tiny first pass must cover the measured subset once")
    elif first_ids != set(workload.task_ids) or len(first_ids) != workload.unique_count:
        raise WorkloadError("the formal first pass does not cover the workload exactly once")
    lengths = [len(row.input_ids) for row in measurement]
    return QueuePlan(warmup=warmup, measurement=measurement, count=count,
                     unique_count=workload.unique_count, batch=batch, cap=cap,
                     min_prompt_tokens=min(lengths), max_prompt_tokens=max(lengths),
                     queue_sha256=_canonical_sha256([row.manifest() for row in (*warmup, *measurement)]),
                     workload_sha256=workload.payload_sha256)
