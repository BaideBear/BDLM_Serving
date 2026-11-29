"""Contracts for Q256 native S, independent tail L and boundary control D."""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .gemma_open32 import OPEN_ROWS, P, OpenToken

B = 256
CAP = 2048
STRONG = "native_argmax_step256"
SPARSE = "sparse_strict_q256_no_prefix"
BRIDGE = "native_argmax_open32_bridge"
OPEN_ROUTE = "bridge_argmax_open32"
REBUILD_ROUTE = "bridge_argmax_rebuild32"
ARMS = ("S", "D", "L")
PRIMARY = ("S", "L")
SHARES = ((0, 1), (1, 8), (1, 4), (3, 8))


class BridgeArgmaxError(RuntimeError):
    """Fail closed; never relabel a sparse or gated parent."""


def require(ok, message):
    if not ok:
        raise BridgeArgmaxError(message)


def tail_ready(*, unresolved, eos_in_head=False, successor_exists=True,
               tail_exists=False, head_advanced=False, cap_blocks=None, head=0):
    """OPEN32 eligibility after a normal native parent transaction."""
    cap_room = cap_blocks is None or head + 1 < cap_blocks
    return (not head_advanced and not tail_exists and cap_room and successor_exists
            and not eos_in_head and 0 < 4 * unresolved <= B)


def signal_offer(*, arm, step, head, origin, unresolved, accepted_ids=(), eos=(),
                 cap_blocks, head_advanced=False, tail_exists=False, opened=(),
                 has_clean_snapshot=False):
    """``head`` is the current ordinal; both OpenToken starts are absolute."""
    require(arm in ARMS, "unknown bridge arm")
    require(0 <= unresolved <= B, "invalid unresolved count")
    if arm == "S" or tail_exists:
        return None, None
    eos_in_head = not set(accepted_ids).isdisjoint(eos)
    if arm == "L" and has_clean_snapshot and tail_ready(
            unresolved=unresolved, eos_in_head=eos_in_head,
            head_advanced=head_advanced, cap_blocks=cap_blocks, head=head):
        kind, target = "tail", head + 1
    elif arm == "D" and head_advanced and head > 0 and head < cap_blocks \
            and unresolved == B and not eos_in_head:
        kind, target = "boundary", head
    else:
        return None, None
    start = origin + B * target
    if start in opened:
        return None, None
    token = OpenToken(kind, start, start - B, step, step)
    return token, dict(event="signal", **asdict(token), unresolved=unresolved,
                       valid=B, arm=arm)


def parent_event_contract(event):
    require(event.get("offer") == B and event.get("q") == B,
            "strong native parent changed the Q256 offer")
    require(event.get("route") == "dense_single",
            "strong native parent route changed")
    require(len(event.get("positions", [])) == B,
            "strong native parent is not a full physical canvas")
    require(event.get("native_draft") is not None or not event.get("stop_reason"),
            "parent delivery must use the captured native argmax")


def open_event_contract(event, *, target_ordinal, origin):
    require(event.get("route") == OPEN_ROUTE, "wrong bridge OPEN route")
    require(event.get("offer") == OPEN_ROWS and event.get("q") == OPEN_ROWS,
            "OPEN is not exactly 32 physical rows")
    require(len(event.get("positions", [])) == OPEN_ROWS,
            "OPEN physical row count differs")
    require(type(origin) is int and type(target_ordinal) is int and target_ordinal > 0
            and event.get("positions") == list(range(origin + B * target_ordinal,
                                                 origin + B * target_ordinal + OPEN_ROWS)),
            "OPEN rows are not the cold successor prefix")
    require(event.get("generation_F") == event.get("decoder_F") == 1
            and event.get("physical_generation_Q") == event.get("decoder_Q") == OPEN_ROWS
            and event.get("encoded") is False
            and event.get("encoder_F") == event.get("encoder_Q") == 0,
            "OPEN physical bill differs")
    if event["bridge"]["kind"] == "tail":
        for key in ("sampler_age", "initialized", "accepted", "dirty"):
            before, after = f"head_{key}_before", f"head_{key}_after"
            require(before in event and after in event and event[before] == event[after],
                    f"OPEN changed the parent {key}")


def audit_bridge_report(report, *, arm, p):
    """Keep the original S-facing audit entry point."""
    failures = []
    if report.get("kind") != BRIDGE:
        failures.append("E_KIND")
    if report.get("arm") != arm:
        failures.append("E_ARM_MISMATCH")
    if report.get("p_sha") != p.digest():
        failures.append("E_P_MISMATCH")
    if report.get("parent_kind") != STRONG:
        failures.append("E_PARENT_KIND")
    if report.get("q") != B:
        failures.append("E_PARENT_OFFER")
    trace = report.get("trace", [])
    opens = [e for e in trace if e.get("route") == OPEN_ROUTE]
    parent = [e for e in trace if e.get("route") == "dense_single"]
    starts = [e.get("opened") for e in opens]
    if None in starts or len(set(starts)) != len(starts):
        failures.append("E_OPEN_COUNT")
    if arm == "S" and opens:
        failures.append("E_S_OPENED")
    if arm == "D" and any(e.get("bridge", {}).get("kind") == "tail" for e in opens):
        failures.append("E_D_TAIL_OPEN")
    if report.get("open_F", len(opens)) != len(opens):
        failures.append("E_OPEN_LEDGER")
    rebuilds = [e for e in trace if e.get("route") == REBUILD_ROUTE]
    if report.get("rebuild_F") != len(rebuilds) or \
            report.get("rebuild_Q") != OPEN_ROWS * len(rebuilds) or (arm != "L" and rebuilds):
        failures.append("E_REBUILD_LEDGER")
    for event in opens:
        try:
            open_event_contract(event, target_ordinal=(event.get("bridge", {}).get("target_ordinal")),
                                origin=report.get("origin"))
        except BridgeArgmaxError as exc:
            failures.append(f"E_OPEN_CONTRACT:{exc}")
        if arm == "L" and (event.get("bridge", {}).get("kind") != "tail"
                           or not event.get("bridge", {}).get("parked")):
            failures.append("E_TAIL_NOT_PARKED")
    for event in parent:
        try:
            parent_event_contract(event)
        except BridgeArgmaxError as exc:
            failures.append(f"E_PARENT_CONTRACT:{exc}")
    return sorted(set(failures))


def compare_to_native_parent(native, bridge):
    """Exact delivered IDs and native parent tape/bill comparison."""
    checks = {}
    checks["input_sha256_equal"] = native.get("input_sha") == bridge.get("input_sha256")
    checks["output_ids_equal"] = native.get("ids") == bridge.get("output_ids")
    nm, bm = native["metrics"], bridge["parent_bill"]
    for key in ("D", "D_Q", "E", "E_Q", "F", "Q", "blocks", "hits",
                "prefill_Q", "sample_D", "verify_D"):
        checks[f"{key}_equal"] = nm.get(key) == bm.get(key)
    nt = [(e.get("tick"), e.get("ordinal"), e.get("offer"), e.get("q"),
           e.get("route"), e.get("positions"), e.get("parts")) for e in native.get("steps", [])]
    bt = [(e.get("tick"), e.get("ordinal"), e.get("offer"), e.get("q"),
           e.get("route"), e.get("positions"), e.get("parts")) for e in bridge.get("parent_trace", [])]
    checks["parent_tape_equal"] = nt == bt
    checks["ok"] = (all(v is True for v in checks.values())
                    and bridge.get("failures") == [])
    return checks


def label(kind):
    require(kind in (STRONG, SPARSE, BRIDGE), "unknown Q256 tape kind")
    return kind


def check():
    return dict(module=__file__, block=B, native_q=B, open_rows=OPEN_ROWS,
                strong=STRONG, sparse_diagnostic=SPARSE, bridge=BRIDGE,
                arms=list(ARMS), primary=list(PRIMARY), shares=[f"{a}/{b}" for a,b in SHARES],
                mechanism="native S unchanged; L opens once per successor, reads the clean "
                          "head KV snapshot, and pays Q32 to rebuild after the encoder boundary")
