"""Finite-FIFO input and result accounting contract for Gemma serving.

This module deliberately contains no model, tokenizer download, CUDA or HTTP
code.  A runner supplies the already loaded Gemma tokenizer and the registered
extension90 corpus.  The contract then fixes the shared warmup/measurement
inputs and audits an independently recorded execution ledger.

Metric definitions used here:
* ``q_per_forward`` is physical decoder Q divided by physical decoder forwards.
* ``q_per_active`` is physical decoder Q divided by total request
  participations in decoder forwards (one participation per active request in
  one wave).  It is intentionally different from ``q_per_forward``.
* ``m2t_per_forward`` is the independently billed M2T total divided by physical
  decoder forwards.  It is never derived from committed output tokens.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bdlm_serving.evaluation.response_extension import load_tasks


CONTRACT_SCHEMA = "gemma-serving-fifo-contract-v2"
SUMMARY_SCHEMA = "gemma-serving-fifo-result-summary-v1"
QUEUE_PROTOCOL = "finite_fifo_closed_loop_refill_and_drain"
COHORT = "extension90"
WORKLOAD_SEED = 20261206
GEMMA_IDS_SHA = "45eb744f247f15455a34d6d559f46d42479a663a010f8a10df3bba62bfe76b3f"
SHUFFLED_TASK_INDEX_SHA256 = "b9d2da03e78e0cde17df49f9c16d259adef2e2a250e740d8c9e0ac621747ed65"
MEASUREMENT_REQUESTS = 2048
WARMUP_MINIMUM = 256
GENERATION_CAP = 512
TEMPLATE_KIND = "gemma_native_chat_template"
BATCH_SIZES = (2, 4, 8, 16, 32, 64)
_SEED_MODULUS = 1 << 63


class ContractError(ValueError):
    """The proposed shared input is not the registered finite-FIFO fixture."""


class ResultRejected(ValueError):
    """The execution ledger is incomplete or attempts an invalid comparison."""


class OomExcluded(ResultRejected):
    """An OOM run is excluded; it has no performance-data receipt."""

    def __init__(self, receipt: dict[str, Any]):
        self.receipt = receipt
        super().__init__(str(receipt.get("reason", "OOM excluded without data")))


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def apply_gemma_native_template(tokenizer: Any, prompt: str) -> tuple[int, ...]:
    """Apply the tokenizer's own Gemma chat template without a local wrapper."""

    if not callable(getattr(tokenizer, "apply_chat_template", None)):
        raise ContractError("Gemma input requires tokenizer.apply_chat_template")
    messages = [{"role": "user", "content": prompt}]
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if (
        not isinstance(encoded, list)
        or not encoded
        or any(type(item) is not int or item < 0 for item in encoded)
    ):
        raise ContractError("native Gemma template did not return nonempty integer IDs")
    return tuple(encoded)


def llada_extension90_task_order(
    tasks: Mapping[int, Mapping[str, Any]] | Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Apply the LLaDA serving workload's one ``Random(20261206)`` shuffle."""

    ordered_tasks = list(tasks.values() if isinstance(tasks, Mapping) else tasks)
    random.Random(WORKLOAD_SEED).shuffle(ordered_tasks)
    indices = [task["index"] for task in ordered_tasks]
    digest = hashlib.sha256(
        json.dumps(indices, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if digest != SHUFFLED_TASK_INDEX_SHA256:
        raise ContractError("shuffled extension90 order does not match LLaDA serving")
    return ordered_tasks


def _request_seed(phase: str, ordinal: int) -> int:
    suffix = f":{phase}"
    material = (
        f"{CONTRACT_SCHEMA}:request-seed:{WORKLOAD_SEED}:{suffix}:{ordinal}".encode(
            "utf-8"
        )
    )
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % _SEED_MODULUS


def _prompt_digest(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _validate_extension90_tasks(tasks: Mapping[int, Mapping[str, Any]] | Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = [dict(row) for row in (tasks.values() if isinstance(tasks, Mapping) else tasks)]
    if len(rows) != 90 or [row.get("index") for row in rows] != list(range(90, 180)):
        raise ContractError("extension90 must contain exactly indices 90..179 once each")
    identities: set[tuple[Any, ...]] = set()
    for row in rows:
        required = {"index", "dataset", "task_id", "prompt", "prompt_sha256"}
        missing = sorted(required - set(row))
        if missing:
            raise ContractError(f"extension90 task is missing {missing}")
        prompt = row["prompt"]
        if not isinstance(prompt, str):
            raise ContractError("extension90 prompt must be text")
        digest = _prompt_digest(prompt)
        if row["prompt_sha256"] != digest:
            raise ContractError(f"extension90 prompt digest mismatch for index {row['index']}")
        identity = (row["dataset"], row["task_id"], row["prompt_sha256"])
        if identity in identities:
            raise ContractError("extension90 contains a repeated task identity")
        identities.add(identity)
    return rows


def load_extension90_snapshot(corpus_path: str | Path) -> tuple[list[dict[str, Any]], str]:
    path = Path(corpus_path)
    tasks = load_tasks(path, COHORT)
    manifest = json.loads((ROOT / "benchmarks/response_extension/manifest.json").read_text())
    rows = _validate_extension90_tasks([
        dict(tasks[entry["index"]], prompt_sha256=entry["prompt_sha256"])
        for entry in manifest["samples"]
    ])
    return rows, manifest["samples_sha256"]


@dataclass(frozen=True)
class FifoRequest:
    rid: str
    phase: str
    ordinal: int
    task_index: int
    dataset: str
    task_id: str
    prompt: str
    input_ids: tuple[int, ...]
    input_ids_sha256: str
    prompt_sha256: str
    seed: int
    max_new_tokens: int
    template_kind: str

    def identity(self) -> dict[str, Any]:
        return {
            "rid": self.rid,
            "phase": self.phase,
            "ordinal": self.ordinal,
            "task_index": self.task_index,
            "dataset": self.dataset,
            "task_id": self.task_id,
            "input_ids_sha256": self.input_ids_sha256,
            "prompt_sha256": self.prompt_sha256,
            "seed": self.seed,
            "max_new_tokens": self.max_new_tokens,
            "template_kind": self.template_kind,
        }

    def http_payload(self) -> dict[str, Any]:
        """Return a runner-independent control payload for this request."""

        return {
            "rid": self.rid,
            "input_ids": list(self.input_ids),
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": self.max_new_tokens,
                "custom_params": {"bdlm_seed": self.seed},
            },
        }


@dataclass(frozen=True)
class FifoContract:
    schema: str
    batch_size: int
    cohort: str
    workload_seed: int
    generation_cap: int
    template_kind: str
    queue_protocol: str
    corpus_manifest_sha256: str
    warmup_requests: tuple[FifoRequest, ...]
    measurement_requests: tuple[FifoRequest, ...]
    warmup_input_sha256: str
    measurement_input_sha256: str
    contract_sha256: str

    @property
    def warmup_count(self) -> int:
        return len(self.warmup_requests)

    @property
    def measurement_count(self) -> int:
        return len(self.measurement_requests)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "batch_size": self.batch_size,
            "cohort": self.cohort,
            "workload_seed": self.workload_seed,
            "generation_cap": self.generation_cap,
            "template_kind": self.template_kind,
            "queue_protocol": self.queue_protocol,
            "corpus_manifest_sha256": self.corpus_manifest_sha256,
            "warmup_count": self.warmup_count,
            "measurement_count": self.measurement_count,
            "warmup_input_sha256": self.warmup_input_sha256,
            "measurement_input_sha256": self.measurement_input_sha256,
            "warmup_request_ids": [request.rid for request in self.warmup_requests],
            "measurement_request_ids": [request.rid for request in self.measurement_requests],
            "measurement_requests": [request.identity() for request in self.measurement_requests],
        }


def _build_requests(
    tasks: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    phase: str,
    count: int,
    batch_size: int,
) -> tuple[tuple[FifoRequest, ...], str]:
    requests: list[FifoRequest] = []
    phase_prefix = "warm" if phase == "warmup" else "measure"
    # Both phases restart at the head of the same shuffled 90-task sequence.
    for ordinal, task in enumerate(tasks[i % len(tasks)] for i in range(count)):
        prompt = task["prompt"]
        ids = apply_gemma_native_template(tokenizer, prompt)
        prompt_digest = _prompt_digest(prompt)
        requests.append(
            FifoRequest(
                rid=f"gemma-fifo-{phase_prefix}-{ordinal:05d}",
                phase=phase,
                ordinal=ordinal,
                task_index=int(task["index"]),
                dataset=str(task["dataset"]),
                task_id=str(task["task_id"]),
                prompt=prompt,
                input_ids=ids,
                input_ids_sha256=hashlib.sha256(
                    json.dumps(list(ids), separators=(",", ":")).encode("utf-8")
                ).hexdigest(),
                prompt_sha256=prompt_digest,
                seed=_request_seed(phase, ordinal),
                max_new_tokens=GENERATION_CAP,
                template_kind=TEMPLATE_KIND,
            )
        )
    seeds = [request.seed for request in requests]
    if len(seeds) != len(set(seeds)):
        raise ContractError(f"{phase} request seeds are not unique")
    identity = [request.identity() | {"input_ids": list(request.input_ids)} for request in requests]
    digest = canonical_sha256(identity)
    return tuple(requests), digest


def build_fifo_contract(
    tasks: Mapping[int, Mapping[str, Any]] | Iterable[Mapping[str, Any]],
    tokenizer: Any,
    *,
    batch_size: int,
    corpus_manifest_sha256: str | None = None,
) -> FifoContract:
    """Build the shared fixture for one finite-FIFO serving arm."""

    if type(batch_size) is not int or batch_size not in BATCH_SIZES:
        raise ContractError(f"batch size must be one of {BATCH_SIZES}")
    rows = _validate_extension90_tasks(tasks)
    ordered_tasks = llada_extension90_task_order(rows)
    if corpus_manifest_sha256 is None:
        manifest_path = ROOT / "benchmarks/response_extension/manifest.json"
        corpus_manifest_sha256 = json.loads(manifest_path.read_text())["samples_sha256"]

    warmup_requests, warmup_digest = _build_requests(
        ordered_tasks,
        tokenizer,
        phase="warmup",
        count=max(WARMUP_MINIMUM, 2 * batch_size),
        batch_size=batch_size,
    )
    measurement_requests, measurement_digest = _build_requests(
        ordered_tasks,
        tokenizer,
        phase="measurement",
        count=MEASUREMENT_REQUESTS,
        batch_size=batch_size,
    )
    warm_ids = {request.rid for request in warmup_requests}
    measurement_ids = {request.rid for request in measurement_requests}
    if warm_ids & measurement_ids or len(warm_ids) != len(warmup_requests) or len(
        measurement_ids
    ) != len(measurement_requests):
        raise ContractError("warmup and measurement request IDs must be finite and disjoint")

    base = FifoContract(
        schema=CONTRACT_SCHEMA,
        batch_size=batch_size,
        cohort=COHORT,
        workload_seed=WORKLOAD_SEED,
        generation_cap=GENERATION_CAP,
        template_kind=TEMPLATE_KIND,
        queue_protocol=QUEUE_PROTOCOL,
        corpus_manifest_sha256=corpus_manifest_sha256,
        warmup_requests=warmup_requests,
        measurement_requests=measurement_requests,
        warmup_input_sha256=warmup_digest,
        measurement_input_sha256=measurement_digest,
        contract_sha256="",
    )
    contract_sha = canonical_sha256(base.to_dict())
    return (
        FifoContract(
            schema=base.schema,
            batch_size=base.batch_size,
            cohort=base.cohort,
            workload_seed=base.workload_seed,
            generation_cap=base.generation_cap,
            template_kind=base.template_kind,
            queue_protocol=base.queue_protocol,
            corpus_manifest_sha256=base.corpus_manifest_sha256,
            warmup_requests=base.warmup_requests,
            measurement_requests=base.measurement_requests,
            warmup_input_sha256=base.warmup_input_sha256,
            measurement_input_sha256=base.measurement_input_sha256,
            contract_sha256=contract_sha,
        )
    )


def _require_int(value: Any, field: str, *, minimum: int | None = 0) -> int:
    if type(value) is not int or (minimum is not None and value < minimum):
        qualifier = "" if minimum is None else f" >= {minimum}"
        raise ResultRejected(f"{field} must be an integer{qualifier}")
    return value


def _expected_wave_view(index: int, wave: Mapping[str, Any]) -> dict[str, Any]:
    groups = wave.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ResultRejected(f"wave {index} has no nonempty decoder groups")
    rids: list[str] = []
    q_total = 0
    m2t_total = 0
    for position, group in enumerate(groups):
        if not isinstance(group, Mapping):
            raise ResultRejected(f"wave {index} group {position} is not an object")
        rid = group.get("rid")
        if not isinstance(rid, str) or not rid:
            raise ResultRejected(f"wave {index} group {position} has no rid")
        if rid in rids:
            raise ResultRejected(f"wave {index} repeats owner {rid}")
        rids.append(rid)
        q_total += _require_int(group.get("q"), f"wave {index} group {rid} q")
        m2t_total += _require_int(group.get("m2t"), f"wave {index} group {rid} m2t")
    active = wave.get("active")
    if active is None:
        active = len(groups)
    active = _require_int(active, f"wave {index} active", minimum=1)
    if active != len(groups):
        raise ResultRejected(f"wave {index} active count disagrees with groups")
    physical_forward = wave.get("physical_forward", 1)
    if _require_int(physical_forward, f"wave {index} physical_forward", minimum=1) != 1:
        raise ResultRejected(f"wave {index} is not one physical decoder forward")
    if "q" in wave and _require_int(wave["q"], f"wave {index} q") != q_total:
        raise ResultRejected(f"wave {index} top-level Q disagrees with groups")
    if "m2t" in wave and _require_int(wave["m2t"], f"wave {index} m2t") != m2t_total:
        raise ResultRejected(f"wave {index} top-level M2T disagrees with groups")
    encoder_calls = _require_int(
        wave.get("encoder_calls", 0), f"wave {index} encoder_calls"
    )
    encoder_q = _require_int(wave.get("encoder_q", 0), f"wave {index} encoder_q")
    work_remaining_after = _require_int(
        wave.get("work_remaining_after"),
        f"wave {index} work_remaining_after",
    )
    if wave.get("oom") is True:
        raise OomExcluded(
            {
                "schema": SUMMARY_SCHEMA,
                "status": "oom_excluded",
                "accepted": False,
                "metrics": None,
                "reason": f"wave {index} recorded OOM",
            }
        )
    return {
        "rids": tuple(rids),
        "active": active,
        "q": q_total,
        "m2t": m2t_total,
        "encoder_calls": encoder_calls,
        "encoder_q": encoder_q,
        "work_remaining_after": work_remaining_after,
    }


def _validate_occupancy(waves: Sequence[Mapping[str, Any]], views: Sequence[dict[str, Any]], batch_size: int) -> None:
    partial_positions = [i for i, view in enumerate(views) if view["active"] < batch_size]
    for i, view in enumerate(views):
        if view["active"] > batch_size:
            raise ResultRejected(f"wave {i} exceeds the configured active limit")
        if view["active"] < batch_size and view["work_remaining_after"] > 0:
            raise ResultRejected(
                f"wave {i} is partial while {view['work_remaining_after']} units of work remain"
            )
    if partial_positions:
        first = partial_positions[0]
        if any(i not in partial_positions for i in range(first, len(views))):
            raise ResultRejected("partial drain waves are not a contiguous tail")
        for i in partial_positions:
            if views[i]["work_remaining_after"] != 0:
                raise ResultRejected(f"trailing partial wave {i} still claims remaining work")


def validate_client_dispatches(dispatches, rids, bs):
    if not isinstance(dispatches, list) or not dispatches:
        raise ResultRejected("missing client refill ledger")
    active, cursor = set(), 0
    for d in dispatches:
        added, done = d["admitted"], d["completed"]
        target = min(bs - len(active), len(rids) - cursor)
        if added != rids[cursor:cursor + target]:
            raise ResultRejected("client did not fill every free FIFO slot in order")
        cursor += len(added)
        active.update(added)
        if (not done or len(set(done)) != len(done) or not set(done) <= active
                or d["pending"] != len(rids) - cursor or d["active_before_wait"] != len(active)):
            raise ResultRejected("client queue or completion ledger mismatch")
        active.difference_update(done)
    if active or cursor != len(rids):
        raise ResultRejected("client FIFO not drained")


def _validate_warmup_receipt(contract: FifoContract, receipt: Mapping[str, Any] | None) -> None:
    if not isinstance(receipt, Mapping):
        raise ResultRejected("measurement result is missing the separate warmup receipt")
    if receipt.get("status") == "oom" or receipt.get("oom") is True:
        raise OomExcluded(
            {
                "schema": SUMMARY_SCHEMA,
                "status": "oom_excluded",
                "accepted": False,
                "metrics": None,
                "reason": "warmup recorded OOM",
            }
        )
    if receipt.get("status") != "complete":
        raise ResultRejected("warmup did not complete before measurement")
    if receipt.get("separate") is not True:
        raise ResultRejected("warmup was not recorded as a separate phase")
    rids = receipt.get("rids")
    expected = [request.rid for request in contract.warmup_requests]
    if rids != expected:
        raise ResultRejected("warmup receipt does not match the finite-FIFO contract")
    if "input_sha256" in receipt and receipt["input_sha256"] != contract.warmup_input_sha256:
        raise ResultRejected("warmup input digest mismatch")


def _validate_request(
    contract: FifoContract,
    expected: Mapping[str, FifoRequest],
    appearances: Counter[str],
    q_by_rid: Counter[str],
    m2t_by_rid: Counter[str],
    ordinal: int,
    row: Mapping[str, Any],
    *,
    special_ids: Sequence[int] | None = None,
) -> tuple[str, dict[str, Any]]:
    rid = row.get("rid")
    if not isinstance(rid, str) or rid not in expected:
        raise ResultRejected(f"measurement request {ordinal} is not in the contract")
    if row.get("phase") not in (None, "measurement"):
        raise ResultRejected(f"{rid} is not a measurement request")
    output_tokens = _require_int(row.get("output_tokens"), f"{rid} output_tokens")
    if output_tokens > contract.generation_cap:
        raise ResultRejected(f"{rid} exceeded generation cap {contract.generation_cap}")
    output_ids = row.get("output_ids")
    if output_ids is not None and (not isinstance(output_ids, list) or len(output_ids) != output_tokens):
        raise ResultRejected(f"{rid} output token count disagrees with output_ids")
    finish = row.get("finish_reason")
    if finish not in ("eos", "length"):
        raise ResultRejected(f"{rid} has invalid finish reason {finish!r}")
    # Delivered (non-special) tokens can be fewer than the raw stream when the
    # engine emits specials.  When the row carries the audited raw count, the
    # length rule is checked against it; otherwise the original rule stands.
    raw_tokens = row.get("raw_output_tokens")
    if raw_tokens is not None:
        # The frozen reference is capped at generation_cap with no exceptions.
        raw_tokens = _require_int(raw_tokens, f"{rid} raw_output_tokens")
        if raw_tokens < output_tokens:
            raise ResultRejected(f"{rid} has fewer raw than delivered tokens")
        raw_ids = row.get("raw_output_ids")
        if not isinstance(raw_ids, list) or len(raw_ids) != raw_tokens:
            raise ResultRejected(
                f"{rid} raw token count disagrees with raw_output_ids"
            )
        if raw_tokens > contract.generation_cap:
            raise ResultRejected(f"{rid} raw stream exceeded generation cap")
        if finish == "length" and raw_tokens != contract.generation_cap:
            raise ResultRejected(f"{rid} claimed length stop below cap")
        if special_ids is not None:
            specials = {int(t) for t in special_ids}
            recomputed = [int(t) for t in raw_ids if int(t) not in specials]
            if recomputed != list(output_ids):
                raise ResultRejected(
                    f"{rid} delivered ids do not match the tokenizer filter over "
                    "raw_output_ids"
                )
    elif finish == "length" and output_tokens != contract.generation_cap:
        raise ResultRejected(f"{rid} claimed length stop below cap")

    forwards = _require_int(row.get("decoder_forwards"), f"{rid} decoder_forwards")
    decoder_q = _require_int(row.get("decoder_q"), f"{rid} decoder_q")
    m2t = _require_int(row.get("m2t"), f"{rid} m2t")
    encoder_calls = _require_int(row.get("encoder_calls", 0), f"{rid} encoder_calls")
    encoder_q = _require_int(row.get("encoder_q", 0), f"{rid} encoder_q")
    if forwards != appearances[rid]:
        raise ResultRejected(f"{rid} request forward ledger disagrees with decoder waves")
    if decoder_q != q_by_rid[rid]:
        raise ResultRejected(f"{rid} request Q ledger disagrees with decoder waves")
    if m2t != m2t_by_rid[rid]:
        raise ResultRejected(f"{rid} request M2T ledger disagrees with decoder waves")
    if row.get("oom") is True:
        raise OomExcluded(
            {
                "schema": SUMMARY_SCHEMA,
                "status": "oom_excluded",
                "accepted": False,
                "metrics": None,
                "reason": f"{rid} recorded OOM",
            }
        )
    return rid, {
        "rid": rid,
        "output_tokens": output_tokens,
        "m2t": m2t,
        "decoder_forwards": forwards,
        "decoder_q": decoder_q,
        "encoder_calls": encoder_calls,
        "encoder_q": encoder_q,
        "finish_reason": finish,
    }


def summarize_fifo_result(
    contract: FifoContract,
    result: Mapping[str, Any],
    *,
    tokenizer: Any = None,
    special_ids: Sequence[int] | None = None,
    occupancy_basis: str = "physical_full",
) -> dict[str, Any]:
    """Audit an independently recorded finite-FIFO run and return its metrics.

    When the caller supplies the installed tokenizer (or the special ids it
    resolves to), the delivered ids of every raw-carrying row are re-derived
    from ``raw_output_ids`` and compared, so the filter is confirmed externally
    instead of taken from the row.
    """
    if special_ids is None and tokenizer is not None:
        special_ids = tuple(int(t) for t in (getattr(tokenizer, "all_special_ids", ()) or ()))

    if not isinstance(result, Mapping):
        raise ResultRejected("result must be an object")
    raw_status = result.get("status")
    if raw_status == "oom" or result.get("oom") is True:
        raise OomExcluded(
            {
                "schema": SUMMARY_SCHEMA,
                "status": "oom_excluded",
                "accepted": False,
                "metrics": None,
                "reason": str(result.get("reason", "OOM excluded without data")),
            }
        )
    if raw_status != "complete":
        raise ResultRejected(f"result status is {raw_status!r}, not complete")
    if result.get("batch_size") != contract.batch_size:
        raise ResultRejected("result batch size differs from the contract")
    if result.get("contract_sha256") != contract.contract_sha256:
        raise ResultRejected("result was not produced by this FIFO contract")

    _validate_warmup_receipt(contract, result.get("warmup"))
    waves = result.get("waves")
    if not isinstance(waves, list) or not waves:
        raise ResultRejected("result has no physical decoder waves")
    views = [_expected_wave_view(i, wave) for i, wave in enumerate(waves)]
    expected_rids = [request.rid for request in contract.measurement_requests]
    if occupancy_basis == "physical_full":
        _validate_occupancy(waves, views, contract.batch_size)
    elif occupancy_basis == "max_live_requests":
        validate_client_dispatches(result.get("client_dispatches"), expected_rids, contract.batch_size)
        if max(view["active"] for view in views) != contract.batch_size:
            raise ResultRejected("decoder never reached target width or exceeded it")
    else:
        raise ResultRejected("unknown occupancy basis")
    expected = {request.rid: request for request in contract.measurement_requests}
    appearances: Counter[str] = Counter()
    q_by_rid: Counter[str] = Counter()
    m2t_by_rid: Counter[str] = Counter()
    for view in views:
        unknown = set(view["rids"]) - set(expected)
        if unknown:
            raise ResultRejected(f"decoder wave contains non-measurement owners: {sorted(unknown)}")
        appearances.update(view["rids"])
    # Reconcile per-owner Q/M2T only after wave ownership has been checked.
    for wave in waves:
        for group in wave["groups"]:
            q_by_rid[group["rid"]] += group["q"]
            m2t_by_rid[group["rid"]] += group["m2t"]

    rows = result.get("requests")
    if isinstance(rows, Mapping):
        raw_rows = list(rows.values())
    elif isinstance(rows, list):
        raw_rows = rows
    else:
        raise ResultRejected("result is missing the per-request ledger")
    seen: set[str] = set()
    request_views: list[dict[str, Any]] = []
    for ordinal, row in enumerate(raw_rows):
        if not isinstance(row, Mapping):
            raise ResultRejected(f"measurement request {ordinal} is not an object")
        rid, view = _validate_request(
            contract,
            expected,
            appearances,
            q_by_rid,
            m2t_by_rid,
            ordinal,
            row,
            special_ids=special_ids,
        )
        if rid in seen:
            raise ResultRejected(f"measurement request {rid} is repeated")
        seen.add(rid)
        request_views.append(view)
    if seen != set(expected_rids):
        missing = sorted(set(expected_rids) - seen)
        extra = sorted(seen - set(expected_rids))
        raise ResultRejected(f"measurement ledger mismatch; missing={missing}, extra={extra}")

    started = result.get("started_monotonic_ns")
    finished = result.get("finished_monotonic_ns")
    started = _require_int(started, "started_monotonic_ns")
    finished = _require_int(finished, "finished_monotonic_ns")
    if finished <= started:
        raise ResultRejected("measurement clock does not advance")
    wall_seconds = (finished - started) / 1_000_000_000
    if "wall_seconds" in result and abs(float(result["wall_seconds"]) - wall_seconds) > 1e-9:
        raise ResultRejected("wall_seconds disagrees with monotonic clock endpoints")

    decoder_forwards = len(views)
    active_participations = sum(view["active"] for view in views)
    q_total = sum(view["q"] for view in views)
    m2t_total = sum(view["m2t"] for view in views)
    output_total = sum(view["output_tokens"] for view in request_views)
    request_m2t_total = sum(view["m2t"] for view in request_views)
    request_q_total = sum(view["decoder_q"] for view in request_views)
    request_forward_total = sum(view["decoder_forwards"] for view in request_views)
    if m2t_total != request_m2t_total:
        raise ResultRejected("wave and request M2T ledgers disagree")
    if q_total != request_q_total:
        raise ResultRejected("wave and request physical Q ledgers disagree")
    if active_participations != request_forward_total:
        raise ResultRejected("wave participations and request forward ledgers disagree")

    if result.get("m2t_ledger") is not None:
        ledger = result["m2t_ledger"]
        if ledger.get("source") != "independent_actual" or ledger.get("total") != m2t_total:
            raise ResultRejected("independent M2T receipt mismatch")
    if result.get("output_ledger") is not None:
        ledger = result["output_ledger"]
        if ledger.get("source") != "independent_actual" or ledger.get("committed_tokens") != output_total:
            raise ResultRejected("independent committed-output receipt mismatch")

    full_waves = sum(view["active"] == contract.batch_size for view in views)
    drain_waves = len(views) - full_waves
    encoder_calls = sum(view["encoder_calls"] for view in views)
    encoder_q = sum(view["encoder_q"] for view in views)
    request_encoder_calls = sum(view["encoder_calls"] for view in request_views)
    request_encoder_q = sum(view["encoder_q"] for view in request_views)
    if encoder_calls != request_encoder_calls or encoder_q != request_encoder_q:
        raise ResultRejected("wave and request encoder ledgers disagree")

    histogram = Counter(view["active"] for view in views)
    finish_reasons = Counter(view["finish_reason"] for view in request_views)
    return {
        "schema": SUMMARY_SCHEMA,
        "status": "accepted",
        "accepted": True,
        "batch_size": contract.batch_size,
        "contract_sha256": contract.contract_sha256,
        "measurement_input_sha256": contract.measurement_input_sha256,
        "measurement_count": contract.measurement_count,
        "warmup_count": contract.warmup_count,
        "warmup_separate": True,
        "wall_seconds": wall_seconds,
        "decoder_forward_count": decoder_forwards,
        "active_participations": active_participations,
        "occupancy": {
            "basis": occupancy_basis,
            "waves": decoder_forwards,
            "full_waves": full_waves,
            "partial_waves": drain_waves,
            "partial_while_queued": sum(v["active"] < contract.batch_size and
                                        v["work_remaining_after"] > 0 for v in views),
            "drain_waves": sum(v["active"] < contract.batch_size and
                               v["work_remaining_after"] == 0 for v in views),
            "active_histogram": dict(sorted(histogram.items())),
            "mean_active": active_participations / decoder_forwards,
            "full_wave_fraction": full_waves / decoder_forwards,
        },
        "m2t_ledger": {
            "source": "independent_actual",
            "total": m2t_total,
            "per_decoder_forward": m2t_total / decoder_forwards,
            "per_second": m2t_total / wall_seconds,
        },
        "output_ledger": {
            "source": "independent_actual",
            "committed_tokens": output_total,
            "committed_tokens_per_second": output_total / wall_seconds,
            "finish_reasons": dict(sorted(finish_reasons.items())),
            "truncations": finish_reasons["length"],
        },
        "physical_decoder_q": {
            "total": q_total,
            "q_per_forward": q_total / decoder_forwards,
            "q_per_active": q_total / active_participations,
        },
        "encoder_ledger": {
            "calls": encoder_calls,
            "q": encoder_q,
        },
        "metric_definitions": {
            "m2t_per_decoder_forward": "independent M2T total / physical decoder forwards",
            "q_per_forward": "physical decoder Q / physical decoder forwards",
            "q_per_active": "physical decoder Q / total request participations",
            "committed_tokens_per_second": "independent committed output tokens / wall seconds",
        },
    }
