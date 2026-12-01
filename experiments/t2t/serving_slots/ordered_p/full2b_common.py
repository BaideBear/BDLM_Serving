"""Pure contracts for the direct two-block (2B) admission arm.

This module is deliberately stdlib-only.  It contains the row, gate and
visibility rules that both the CPU reference probe and the GPU runner use.
Nothing here imports torch, so it can be audited on a laptop without weights.

The arm is *not* FlowBlock W2 and is not a gated tail experiment:

* at ``offer == 2 * block`` every denoising forward projects every valid row
  of the current physical block and every valid row of its successor;
* the successor is opened as soon as a successor exists (no 1/4, 1/2 or 0.80
  admission threshold);
* attention stays block-causal: a head row never sees a successor row, a
  successor row sees the head, and rows inside one block are bidirectional.

``audit_*`` helpers either return ``[]`` or a list of explicit violations.
They never coerce a violation into a warning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

SCHEMA = "full2b-v1"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    block: int
    offer: int
    executor: str
    route: str
    admission: str


MODELS = {
    "llada21": ModelSpec(
        name="llada21",
        block=32,
        offer=64,
        executor="LLaDABudgetRequest(ablation='00')",
        route="dense_joint",
        admission="none: source branch returns dense_joint before any tail gate",
    ),
    "gemma": ModelSpec(
        name="gemma",
        block=256,
        offer=512,
        executor="AblationRequest(ablation='00', top_gate='eager')",
        route="dense_joint",
        admission="none: top_gate='eager' and no flowblock spawn threshold",
    ),
}


def spec(model: str) -> ModelSpec:
    try:
        return MODELS[model]
    except KeyError as exc:
        raise ValueError(f"unknown full2b model {model!r}; choose from {sorted(MODELS)}") from exc


def parse_indices(text: str, *, total: int = 90) -> tuple[int, ...]:
    """Parse ``0-89``, ``0,2,4`` or a mixture into a sorted unique tuple."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("indices must be a non-empty string")
    out: set[int] = set()
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            raise ValueError(f"empty index chunk in {text!r}")
        if "-" in chunk:
            left, right = chunk.split("-", 1)
            if not left.isdigit() or not right.isdigit():
                raise ValueError(f"invalid range {chunk!r}")
            lo, hi = int(left), int(right)
            if lo > hi:
                raise ValueError(f"descending range {chunk!r}")
            out.update(range(lo, hi + 1))
        else:
            if not chunk.isdigit():
                raise ValueError(f"invalid index {chunk!r}")
            out.add(int(chunk))
    if not out or min(out) < 0 or max(out) >= total:
        raise ValueError(f"indices must lie in [0,{total - 1}]: {sorted(out)}")
    return tuple(sorted(out))


def _as_list(values: Iterable[int]) -> list[int]:
    return [int(v) for v in values]


def full_block_rows(start: int, origin: int, end: int, block: int) -> tuple[int, ...]:
    """Valid generated rows of one physical block.

    ``start`` is the physical block start.  Prompt positions before ``origin``
    are excluded; positions at or after ``end`` are excluded.  The result is
    empty when the block is entirely outside the request.
    """
    lo = max(int(start), int(origin))
    hi = min(int(end), int(start) + int(block))
    return tuple(range(lo, hi)) if hi > lo else ()


def dual_window(head_start: int, origin: int, end: int, block: int) -> dict:
    """Return the two valid physical canvases for the current head."""
    head = full_block_rows(head_start, origin, end, block)
    tail_start = int(head_start) + int(block)
    tail = full_block_rows(tail_start, origin, end, block)
    return dict(
        head_start=int(head_start),
        head=list(head),
        tail_start=tail_start,
        tail=list(tail),
        has_next=bool(tail),
        end=min(int(end), tail_start + int(block)),
    )


def dense_joint_rows(
    head_start: int,
    origin: int,
    end: int,
    block: int,
    dirty: Iterable[int] = (),
) -> tuple[int, ...]:
    """Rows the direct 2B arm must project when no terminal barrier is active.

    This is the union of both complete valid canvases plus outstanding write
    debt.  It is intentionally independent of the unresolved-MASK count: a
    full head with zero accepted rows still opens the successor.
    """
    window = dual_window(head_start, origin, end, block)
    rows = set(window["head"]) | set(window["tail"])
    rows.update(_as_list(dirty))
    return tuple(sorted(rows))


def block_index(position: int, block: int, anchor: int = 0) -> int:
    return (int(position) - int(anchor)) // int(block)


def expected_visible(query: int, key: int, block: int, anchor: int = 0) -> bool:
    """True when ``query`` may attend ``key`` under a physical block mask."""
    return block_index(key, block, anchor) <= block_index(query, block, anchor)


def _squeeze2d(value):
    """Convert [1,1,Q,K] / [1,Q,K] / [Q,K] to a nested 2-D Python list."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    while (
        isinstance(value, list)
        and len(value) == 1
        and isinstance(value[0], list)
        and value[0]
        and isinstance(value[0][0], list)
    ):
        value = value[0]
    if not isinstance(value, list) or not value or not isinstance(value[0], list):
        raise TypeError("expected a 2-D mask")
    width = len(value[0])
    if any(not isinstance(row, list) or len(row) != width for row in value):
        raise ValueError("ragged mask")
    return value


def audit_bool_visibility(
    mask,
    queries: Sequence[int],
    keys: Sequence[int],
    block: int,
    anchor: int = 0,
) -> list[dict]:
    """Audit a boolean visibility mask (True == may attend)."""
    rows = _squeeze2d(mask)
    queries, keys = _as_list(queries), _as_list(keys)
    if len(rows) != len(queries) or any(len(r) != len(keys) for r in rows):
        return [dict(kind="shape", queries=len(queries), keys=len(keys),
                     got=(len(rows), len(rows[0]) if rows else 0))]
    out = []
    for i, q in enumerate(queries):
        for j, k in enumerate(keys):
            want = expected_visible(q, k, block, anchor)
            got = bool(rows[i][j])
            if got != want:
                out.append(dict(kind="visibility", query=q, key=k, want=want, got=got,
                                query_index=i, key_index=j))
    return out


def audit_additive_visibility(
    bias,
    queries: Sequence[int],
    keys: Sequence[int],
    block: int,
    anchor: int = 0,
    *,
    tol: float = 1e-6,
    block_floor: float = -1e30,
) -> list[dict]:
    """Audit an additive attention bias (0 == visible, very negative == hidden)."""
    rows = _squeeze2d(bias)
    queries, keys = _as_list(queries), _as_list(keys)
    if len(rows) != len(queries) or any(len(r) != len(keys) for r in rows):
        return [dict(kind="shape", queries=len(queries), keys=len(keys),
                     got=(len(rows), len(rows[0]) if rows else 0))]
    out = []
    for i, q in enumerate(queries):
        for j, k in enumerate(keys):
            want = expected_visible(q, k, block, anchor)
            got = float(rows[i][j])
            ok = abs(got) <= tol if want else got <= block_floor
            if not ok:
                out.append(dict(kind="visibility", query=q, key=k, want=want, got=got,
                                query_index=i, key_index=j))
    return out


def gate_evidence(head_masks: int, head_width: int) -> dict:
    """Describe whether registered tail gates would have blocked this opening."""
    head_masks, head_width = int(head_masks), int(head_width)
    if head_width <= 0 or not 0 <= head_masks <= head_width:
        raise ValueError("head_masks/head_width are inconsistent")
    quarter = 4 * head_masks > head_width
    half = 2 * head_masks > head_width
    eighth = 8 * head_masks > head_width
    return dict(
        head_masks=head_masks,
        head_width=head_width,
        unresolved_share=(head_masks / head_width),
        quarter_would_block=quarter,
        half_would_block=half,
        eighth_would_block=eighth,
        open_defies_quarter_gate=bool(head_masks and quarter),
    )


_GATED_ROUTES = {
    "sparse", "build_sample", "flowblock", "flowblock_w2", "flowblock-w2",
    "w2", "w2_step", "flow_w2_step", "guarded_w2",
}


def gated_policy_reasons(
    *,
    route: str | None = None,
    top_gate: str | None = None,
    spawn_threshold=None,
    policy: dict | None = None,
) -> list[str]:
    """Return human-readable reasons a configuration is a gated W2/tail arm."""
    reasons: list[str] = []
    if route in _GATED_ROUTES:
        reasons.append(f"route={route!r} is not the direct dense_joint route")
    if top_gate in {"off", "half", "quarter"}:
        reasons.append(f"top_gate={top_gate!r} is a tail gate")
    if spawn_threshold is not None:
        reasons.append(f"spawn_threshold={spawn_threshold!r} is a tail gate")
    if policy:
        for key in ("flowblock_spawn_threshold", "spawn_threshold", "open_at"):
            if policy.get(key) is not None:
                reasons.append(f"policy[{key!r}]={policy[key]!r} is a tail gate")
        if policy.get("top_gate") not in (None, "eager"):
            reasons.append(f"policy['top_gate']={policy.get('top_gate')!r} is not eager")
        for key in ("single512_stop", "stop_at_single_2b", "stop_at_single_b_only"):
            if policy.get(key):
                reasons.append(f"policy[{key!r}] adds a stopping gate")
    return reasons


def _gate_record(evidence: dict | None, head_masks, head_width) -> dict:
    if evidence is None:
        return gate_evidence(0 if head_masks is None else head_masks,
                             1 if head_width is None else head_width)
    return gate_evidence(evidence.get("head_masks", head_masks),
                          evidence.get("head_width", head_width))


def audit_llada_event(event: dict, origin: int, end: int, block: int = 32) -> dict:
    """Audit one LLaDA trace event emitted by ``Full2BLLaDARequest``."""
    phase = event.get("phase")
    if phase != "dense_joint":
        if phase in _GATED_ROUTES:
            return dict(kind="gated_route", phase=phase, ok=False, dual=False,
                        two_full_blocks=False,
                        violations=[dict(kind="gated_route", route=phase)])
        return dict(kind="barrier", phase=phase, ok=True, dual=False,
                    two_full_blocks=False, violations=[])
    ev = event.get("full2b")
    if not isinstance(ev, dict):
        return dict(kind="dense_joint", phase=phase, ok=False, dual=True,
                    two_full_blocks=False,
                    violations=[dict(kind="missing_evidence", detail="no full2b carrier")])
    rows = _as_list(event.get("rows", ()))
    expected = dense_joint_rows(
        head_start=int(ev["head_start"]),
        origin=int(origin),
        end=int(ev["end"]),
        block=int(block),
        dirty=ev.get("dirty", ()),
    )
    if tuple(expected) != tuple(ev.get("expected_rows", ())):
        return dict(kind="dense_joint", phase=phase, ok=False, dual=True,
                    two_full_blocks=False,
                    violations=[dict(kind="planner_reference_mismatch",
                                     expected=list(expected),
                                     carried=ev.get("expected_rows"))])
    missing = sorted(set(expected) - set(rows))
    extra = sorted(set(rows) - set(expected))
    head_block = set(full_block_rows(int(ev["head_start"]), origin, ev["end"], block))
    tail_block = set(full_block_rows(int(ev["split"]), origin, ev["end"], block))
    two_full = bool(tail_block) and (head_block | tail_block).issubset(rows)
    gate = _gate_record(None, ev.get("head_masks"), ev.get("head_width"))
    debt = set(_as_list(ev.get("dirty") or ()))
    violations = []
    if missing or extra:
        violations.append(dict(kind="rows", missing=missing, extra=extra))
    if ev.get("has_next") and not two_full:
        violations.append(dict(kind="tail_not_full", head=sorted(head_block),
                               tail=sorted(tail_block), rows=rows))
    terminal_tail = sorted(p for p in rows if p >= int(ev["split"]))
    if not ev.get("has_next"):
        # A parked successor's outstanding writes are still paid after an EOS
        # in the head.  That is debt, not a fresh admission.  Only a tail row
        # outside captured debt would be an illegal terminal opening.
        stray = [p for p in terminal_tail if p not in debt]
        if stray:
            violations.append(dict(kind="terminal_tail_present", rows=stray))
    return dict(
        kind="dense_joint",
        phase=phase,
        ok=not violations,
        dual=bool(ev.get("has_next")),
        has_next=bool(ev.get("has_next")),
        two_full_blocks=bool(two_full),
        rows=rows,
        head=sorted(head_block),
        tail=sorted(tail_block),
        terminal_tail_debt=terminal_tail if not ev.get("has_next") else [],
        gate=gate,
        violations=violations,
    )


def audit_gemma_event(event: dict, origin: int, end: int, block: int = 256) -> dict:
    """Audit one Gemma trace event emitted by ``AblationRequest(top_gate='eager')``."""
    route = event.get("route")
    if route != "dense_joint":
        if route in _GATED_ROUTES:
            return dict(kind="gated_route", phase=route, ok=False, dual=False,
                        two_full_blocks=False,
                        violations=[dict(kind="gated_route", route=route)])
        return dict(kind="barrier", phase=route, ok=True, dual=False,
                    two_full_blocks=False, violations=[])
    ordinal = int(event.get("ordinal", 0))
    base = int(origin) + block * ordinal
    head_block = set(full_block_rows(base, origin, end, block))
    tail_start = base + block
    tail_block = set(full_block_rows(tail_start, origin, end, block))
    debtor = set(_as_list(event.get("dirty_before_absolute") or ()))
    expected = head_block | tail_block
    rows = _as_list(event.get("positions", ()))
    missing = sorted(expected - set(rows))
    extra = sorted(set(rows) - expected - debtor)
    two_full = bool(tail_block) and (head_block | tail_block).issubset(rows)
    gate = _gate_record(None, event.get("head_mask_before"), block)
    opened = event.get("opened")
    opened_this_tick = opened is not None and int(opened) == ordinal + 1
    # The opening tick reports the new successor ordinal.  Later dense ticks
    # report opened=None because the successor is already resident.
    tail_opened = opened is None or opened_this_tick
    violations = []
    if missing or extra:
        violations.append(dict(kind="rows", missing=missing, extra=extra))
    if not two_full:
        violations.append(dict(kind="tail_not_full", head=sorted(head_block),
                               tail=sorted(tail_block), rows=rows))
    if not tail_opened:
        violations.append(dict(kind="tail_not_opened", opened=opened, ordinal=ordinal))
    return dict(
        kind="dense_joint",
        phase=route,
        ok=not violations,
        dual=bool(tail_block),
        has_next=bool(tail_block),
        two_full_blocks=bool(two_full),
        rows=rows,
        head=sorted(head_block),
        tail=sorted(tail_block),
        gate=gate,
        tail_opened=bool(tail_opened),
        opened_this_tick=bool(opened_this_tick),
        violations=violations,
    )


def classify_event(model: str, event: dict, origin: int, end: int) -> dict:
    if model == "llada21":
        return audit_llada_event(event, origin, end, spec(model).block)
    return audit_gemma_event(event, origin, end, spec(model).block)


def aggregate(
    model: str,
    events: Sequence[dict],
    origin: int,
    end: int,
    *,
    require_dual: bool = False,
) -> dict:
    """Aggregate per-forward audits into one case or cohort receipt."""
    block = spec(model).block
    parts = [classify_event(model, e, origin, end) for e in events]
    dual = [p for p in parts if p["dual"]]
    dense = [p for p in parts if p["kind"] == "dense_joint"]
    violations = [p for p in parts if not p["ok"]]
    gate_witness = sum(
        bool(p["two_full_blocks"] and p.get("gate", {}).get("open_defies_quarter_gate"))
        for p in dual
    )
    ok = not violations and all(p["two_full_blocks"] for p in dual)
    if model == "gemma" and require_dual and dual and not any(
        p.get("opened_this_tick") for p in dual
    ):
        ok = False
    if require_dual and not dual:
        ok = False
    return dict(
        schema=SCHEMA,
        model=model,
        block=block,
        offer=spec(model).offer,
        events=len(parts),
        dense_joint=len(dense),
        dual_events=len(dual),
        full_ab_events=sum(p["two_full_blocks"] for p in dual),
        opened_events=sum(p.get("opened_this_tick", False) for p in dual),
        gate_would_block_events=sum(
            bool(p.get("gate", {}).get("quarter_would_block")) for p in dual
        ),
        gate_witness=gate_witness,
        violations=violations,
        ok=bool(ok),
    )


def assert_not_gated_w2(
    *,
    route: str | None = None,
    top_gate: str | None = None,
    spawn_threshold=None,
    policy: dict | None = None,
) -> None:
    reasons = gated_policy_reasons(
        route=route, top_gate=top_gate, spawn_threshold=spawn_threshold, policy=policy
    )
    if reasons:
        raise ValueError("refusing a gated/W2 executor for full2b: " + "; ".join(reasons))
