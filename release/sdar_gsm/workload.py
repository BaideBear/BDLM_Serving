"""Workload and formal queue construction for SDAR GSM8K serving.

The workload JSON contract is deliberately small and explicit:

    {
      "samples": [
        {"task_id": "...", "prompt": "...", "reference": "...", "seed": 123}
      ]
    }

``prompt`` is the complete benchmark prompt supplied by the workload producer
(for GSM8K this is the fixed five-shot prompt).  It is *not* shortened to the
historical 32-token/short-input profile.  The model's own chat template is
applied afterwards, so the physical native prompt is longer than the raw
workload prompt; KV sizing therefore uses the templated token IDs, never the
raw text length.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from hashlib import sha256
import importlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

CAP = 512
WARMUP_REQUESTS = 256
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
GSM8K_UNIQUE = 1319

# The current formal queue table.  The adapter still reads the value from
# ``release.benchmark_queue.measurement_count``; this table is a cross-check,
# not a replacement source of truth.
EXPECTED_COUNTS = {
    (GSM8K_UNIQUE, 16): 1328,
    (GSM8K_UNIQUE, 32): 1344,
    (GSM8K_UNIQUE, 64): 1344,
    (GSM8K_UNIQUE, 128): 1408,
    (GSM8K_UNIQUE, 256): 1536,
}


class WorkloadError(ValueError):
    """The workload JSON does not satisfy the formal serving contract."""


class QueueSourceUnavailable(RuntimeError):
    """``release.benchmark_queue`` is not present in the current checkout."""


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
            "prompt_sha256": sha256(self.prompt.encode("utf-8")).hexdigest(),
            "reference_sha256": (sha256(self.reference.encode("utf-8")).hexdigest()
                                 if isinstance(self.reference, str) else _canonical_sha256(self.reference)),
            "seed": self.seed,
        }


@dataclass(frozen=True)
class Workload:
    samples: tuple[Sample, ...]
    payload_sha256: str
    source: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    manifest: Mapping[str, Any] | None = None

    @property
    def unique_count(self) -> int:
        return len(self.samples)

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(sample.task_id for sample in self.samples)

    def prompt_sha256_list(self) -> list[str]:
        return [sha256(sample.prompt.encode("utf-8")).hexdigest()
                for sample in self.samples]

    def seed_list(self) -> list[int]:
        return [sample.seed for sample in self.samples]


def _canonical_sha256(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    return sha256(blob).hexdigest()


def load_workload(path: str | Path, *, expected_unique: int | None = GSM8K_UNIQUE) -> Workload:
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise WorkloadError(f"cannot read workload {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise WorkloadError(f"workload is not JSON: {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise WorkloadError("workload top level must be a JSON object")
    if raw.get("schema") == "sharegpt-serving-workload/v1":
        rows = raw.get("samples")
        if not isinstance(rows, list) or not rows or raw.get("count") != len(rows):
            raise WorkloadError("ShareGPT manifest has no samples or a count mismatch")
        if len({r.get("task_id") for r in rows}) != len(rows):
            raise WorkloadError("ShareGPT manifest has duplicate task IDs")
        return Workload(samples=tuple(
            Sample(index=i, task_id=str(r["task_id"]), prompt=str(r["prompt"]),
                   reference=r.get("reference"), seed=int(r.get("seed", 17000 + i)))
            for i, r in enumerate(rows)),
            payload_sha256=sha256(path.read_bytes()).hexdigest(), source=str(path), manifest=raw)
    other = False
    if raw.get("schema") == "other-scoring-workload/v1":
        from release.eval_manifest import checked
        other = checked(path, raw)
        expected_unique = raw["count"]
    rows = raw.get("samples")
    if not isinstance(rows, list) or not rows:
        raise WorkloadError("workload top level must contain a nonempty 'samples' list")
    samples: list[Sample] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise WorkloadError(f"samples[{index}] must be an object")
        missing = [key for key in ("task_id", "prompt", "reference", "seed")
                   if key not in row]
        if missing:
            raise WorkloadError(f"samples[{index}] is missing {missing}")
        task_id = row["task_id"]
        prompt = row["prompt"]
        reference = row["reference"]
        seed = row["seed"]
        if not isinstance(task_id, str) or not task_id.strip():
            raise WorkloadError(f"samples[{index}].task_id must be a nonempty string")
        if task_id in seen:
            raise WorkloadError(f"repeated task_id {task_id!r}")
        seen.add(task_id)
        if not isinstance(prompt, str) or not prompt.strip():
            raise WorkloadError(f"samples[{index}].prompt must be a nonempty string")
        if not other and (not isinstance(reference, str) or not reference.strip()):
            raise WorkloadError(f"samples[{index}].reference must be a nonempty string")
        if type(seed) is not int or seed < 0 or seed >= (1 << 63):
            raise WorkloadError(f"samples[{index}].seed must be an integer in [0, 2**63)")
        samples.append(Sample(task_id=task_id, prompt=prompt, reference=reference,
                              seed=seed, index=index))
    if expected_unique is not None and len(samples) != expected_unique:
        raise WorkloadError(
            f"formal GSM8K requires {expected_unique} unique samples; got {len(samples)}"
        )
    payload = _canonical_sha256([asdict(sample) for sample in samples])
    metadata = {key: value for key, value in raw.items() if key != "samples"}
    manifest = raw if other else None
    if metadata.get("schema") == "gsm8k-workload/v1":
        try:
            gsm8k = importlib.import_module("release.gsm8k_workload")
            gsm8k.validate_manifest(dict(raw))
            manifest = dict(raw)
        except Exception as exc:
            raise WorkloadError(f"gsm8k-workload/v1 manifest is invalid: {exc}") from exc
    return Workload(samples=tuple(samples), payload_sha256=payload, source=str(path),
                    metadata=metadata, manifest=manifest)


def queue_source_module():
    """Import the authoritative formal queue table.

    This checkout is intentionally not allowed to duplicate the queue formula
    as a production fallback.  A missing module is an availability failure and
    must be fixed by supplying the registered ``release/benchmark_queue.py``.
    """
    try:
        return importlib.import_module("release.benchmark_queue")
    except ModuleNotFoundError as exc:
        raise QueueSourceUnavailable(
            "release.benchmark_queue is missing from this checkout; the formal "
            "GSM8K request count cannot be sourced.  Provide the registered "
            "release/benchmark_queue.py before planning or running."
        ) from exc


def measurement_count(unique_count: int, batch: int) -> int:
    if type(unique_count) is not int or unique_count <= 0:
        raise WorkloadError("unique_count must be a positive integer")
    if batch not in BATCHES:
        raise WorkloadError(f"batch must be one of {BATCHES}")
    module = queue_source_module()
    fn = getattr(module, "measurement_count", None)
    if not callable(fn):
        raise QueueSourceUnavailable(
            "release.benchmark_queue does not expose measurement_count(unique_count, batch)"
        )
    count = fn(unique_count, batch)
    if type(count) is not int or count <= 0:
        raise WorkloadError("release.benchmark_queue.measurement_count returned a nonpositive integer")
    if os.environ.get("BDLM_QUALITY_SPEED_QUEUE") == "1":
        return count
    if count % batch:
        raise WorkloadError(
            f"measurement count {count} is not a multiple of batch {batch}"
        )
    tiny = batch < 16 and os.environ.get("MIXEDQ_MEASUREMENT_COUNT")
    minimum = max(unique_count, module.MIN_REQUESTS.get(batch, 0))
    if not tiny and (count < minimum or count - minimum >= batch):
        raise WorkloadError(
            f"measurement count {count} is not the smallest complete-batch cover of {unique_count}"
        )
    expected = EXPECTED_COUNTS.get((unique_count, batch))
    if expected is not None and count != expected:
        raise WorkloadError(
            f"release.benchmark_queue returned {count} for ({unique_count}, {batch}); "
            f"the registered formal table is {expected}"
        )
    return count


def measurement_rows(unique_count: int, batch: int) -> list[tuple[int, int, bool]]:
    """Return (ordinal, frozen index, first_pass) from the queue source.

    The registered module exposes ``measurement_rows``; use it when present so
    the adapter does not maintain a second queue-index implementation.
    """
    module = queue_source_module()
    fn = getattr(module, "measurement_rows", None)
    if callable(fn):
        rows = list(fn(unique_count, batch))
        expected = measurement_count(unique_count, batch)
        if len(rows) != expected:
            raise WorkloadError(
                f"benchmark_queue.measurement_rows yielded {len(rows)} rows; "
                f"measurement_count says {expected}"
            )
        for position, (ordinal, index, first_pass) in enumerate(rows):
            if (type(ordinal) is not int or type(index) is not int
                    or type(first_pass) is not bool
                    or ordinal != position
                    or index != ordinal % unique_count
                    or first_pass != (ordinal < unique_count)):
                raise WorkloadError("benchmark_queue.measurement_rows is inconsistent")
        return [(ordinal, index, first_pass) for ordinal, index, first_pass in rows]
    return [(ordinal, ordinal % unique_count, ordinal < unique_count)
            for ordinal in range(measurement_count(unique_count, batch))]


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
    raw_prompt_tokens: int
    templated_prompt_tokens: int

    def manifest(self) -> dict[str, Any]:
        return {
            "rid": self.rid,
            "phase": self.phase,
            "ordinal": self.ordinal,
            "queue_index": self.queue_index,
            "task_id": self.task_id,
            "input_ids_sha256": sha256(
                json.dumps(list(self.input_ids), separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "seed": self.seed,
            "max_new_tokens": self.max_new_tokens,
            "first_pass": self.first_pass,
            "raw_prompt_tokens": self.raw_prompt_tokens,
            "templated_prompt_tokens": self.templated_prompt_tokens,
            "prefix_tokens": self.templated_prompt_tokens - self.raw_prompt_tokens,
        }


@dataclass(frozen=True)
class QueuePlan:
    warmup: tuple[QueueItem, ...]
    measurement: tuple[QueueItem, ...]
    count: int
    unique_count: int
    batch: int
    cap: int
    max_templated_prompt_tokens: int
    min_templated_prompt_tokens: int
    max_raw_prompt_tokens: int
    max_prefix_tokens: int
    queue_sha256: str

    def native_requests(self):
        driver = importlib.import_module("experiments.gemma-serving.native_fifo")
        return tuple(
            driver.NativeRequest(
                rid=item.rid,
                input_ids=item.input_ids,
                seed=item.seed,
                max_new_tokens=item.max_new_tokens,
            )
            for item in (*self.warmup, *self.measurement)
        )

    def warmup_requests(self, request_class=None):
        if request_class is None:
            request_class = importlib.import_module("experiments.gemma-serving.native_fifo").NativeRequest
        return tuple(
            request_class(
                rid=item.rid,
                input_ids=item.input_ids,
                seed=item.seed,
                max_new_tokens=item.max_new_tokens,
            )
            for item in self.warmup
        )

    def measurement_requests(self, request_class=None):
        if request_class is None:
            request_class = importlib.import_module("experiments.gemma-serving.native_fifo").NativeRequest
        return tuple(
            request_class(
                rid=item.rid,
                input_ids=item.input_ids,
                seed=item.seed,
                max_new_tokens=item.max_new_tokens,
            )
            for item in self.measurement
        )


def _tokenize(tokenizer, prompt: str) -> tuple[tuple[int, ...], int]:
    """Return (native chat-templated IDs, raw prompt IDs length).

    The chat template is the registered SDAR native helper so native and
    Mixed-Q consume byte-identical token IDs.  Raw length is diagnostic only;
    it is never used for KV sizing.
    """
    native = importlib.import_module("experiments.sdar-serving.native_fifo")
    ids = native.apply_sdar_chat_template(tokenizer, prompt)
    raw = tokenizer.encode(prompt, add_special_tokens=False)
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, list):
        raw = list(raw)
    return tuple(ids), len(raw)


def build_queue(workload: Workload, tokenizer, *, batch: int,
                warmup_count: int = WARMUP_REQUESTS, cap: int = CAP) -> QueuePlan:
    tiny = batch < 16 and os.environ.get("MIXEDQ_MEASUREMENT_COUNT")
    if batch not in BATCHES:
        raise WorkloadError(f"batch must be one of {BATCHES}")
    warmup_override = os.environ.get("MIXEDQ_WARMUP_COUNT")
    if warmup_override is not None:
        warmup_count = int(warmup_override)
    if warmup_count < 0 or (warmup_count == 0 and not os.environ.get("BDLM_FIXED_Q_ARM")):
        raise WorkloadError("zero warmup is reserved for fixed-budget quality runs")
    if warmup_override is None and warmup_count != WARMUP_REQUESTS and batch >= 16:
        raise WorkloadError("the registered SDAR formal warmup is 256 requests without an override")
    if cap != CAP:
        raise WorkloadError("the formal serving cap is exactly 512 new tokens")
    smoke_override = (
        os.environ.get("TP2_SMOKE") == "1"
        and os.environ.get("MIXEDQ_MEASUREMENT_COUNT")
    )
    count = measurement_count(workload.unique_count, batch)
    if smoke_override:
        count = int(os.environ["MIXEDQ_MEASUREMENT_COUNT"])
        if count <= 0 or count % batch:
            raise WorkloadError(
                "TP2 smoke measurement count must be a positive multiple of batch"
            )
    cache: dict[str, tuple[tuple[int, ...], int]] = {}

    def item(phase: str, ordinal: int, queue_index: int, first_pass: bool) -> QueueItem:
        sample = workload.samples[queue_index]
        if sample.prompt not in cache:
            cache[sample.prompt] = _tokenize(tokenizer, sample.prompt)
        ids, raw_len = cache[sample.prompt]
        if not ids or any(type(token) is not int or token < 0 for token in ids):
            raise WorkloadError(f"tokenizer returned invalid IDs for {sample.task_id}")
        if 151669 in ids:
            raise WorkloadError(f"prompt {sample.task_id} contains the SDAR MASK token")
        prefix = "w" if phase == "warmup" else "m"
        rid = f"sdar-gsm-{prefix}-{ordinal:05d}"
        return QueueItem(
            rid=rid,
            phase=phase,
            ordinal=ordinal,
            queue_index=queue_index,
            task_id=sample.task_id,
            input_ids=ids,
            seed=sample.seed,
            max_new_tokens=cap,
            first_pass=first_pass,
            raw_prompt_tokens=raw_len,
            templated_prompt_tokens=len(ids),
        )

    warmup = tuple(
        item("warmup", ordinal, ordinal % workload.unique_count, False)
        for ordinal in range(warmup_count)
    )
    measured_rows = measurement_rows(workload.unique_count, batch)
    if smoke_override:
        measured_rows = measured_rows[:count]
    measurement = tuple(
        item("measurement", ordinal, queue_index, first_pass)
        for ordinal, queue_index, first_pass in measured_rows
    )
    if len({row.rid for row in (*warmup, *measurement)}) != warmup_count + count:
        raise WorkloadError("warmup and measurement request IDs are not unique")
    first_pass_ids = {row.task_id for row in measurement if row.first_pass}
    if smoke_override:
        pass
    elif tiny:
        if len(first_pass_ids) != count:
            raise WorkloadError("the tiny first pass must cover the measured subset once")
    elif first_pass_ids != set(workload.task_ids) or len(first_pass_ids) != workload.unique_count:
        raise WorkloadError("the first formal pass does not cover every workload task exactly once")
    if any(row.ordinal >= workload.unique_count and row.first_pass for row in measurement):
        raise WorkloadError("a padded batch ordinal was marked as first pass")
    queue_digest = _canonical_sha256([row.manifest() for row in (*warmup, *measurement)])
    templated = [row.templated_prompt_tokens for row in measurement]
    raw = [row.raw_prompt_tokens for row in measurement]
    prefixes = [row.templated_prompt_tokens - row.raw_prompt_tokens
                for row in measurement]
    return QueuePlan(
        warmup=warmup,
        measurement=measurement,
        count=count,
        unique_count=workload.unique_count,
        batch=batch,
        cap=cap,
        max_templated_prompt_tokens=max(templated),
        min_templated_prompt_tokens=min(templated),
        max_raw_prompt_tokens=max(raw),
        max_prefix_tokens=max(prefixes),
        queue_sha256=queue_digest,
    )
