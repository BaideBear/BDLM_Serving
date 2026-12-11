"""Change only the requested offer; keep each model's paid execution path."""
from collections import Counter
from importlib import import_module
import os


B = 32
ARMS = {"q4": 4, "q8": 8, "q16": 16, "q32": 32, "q32-2b": 32}
ARM_ENV = "BDLM_FIXED_Q_ARM"
GATE_ENV = "BDLM_2B_HEAD_MASK_GATE"
CLEAN_ENV = "BDLM_2B_REQUIRE_CLEAN_HEAD"


def configured_arm():
    arm = os.getenv(ARM_ENV)
    if arm is not None and arm not in ARMS:
        raise ValueError(f"unknown fixed quality arm: {arm!r}")
    return arm


def configured_gate():
    raw = os.getenv(GATE_ENV)
    if raw is None:
        return None
    value = int(raw)
    if value < 0:
        raise ValueError("head-mask gate must be non-negative")
    return value


class Ledger:
    def __init__(self, arm):
        self.arm = arm
        self.gate = configured_gate() if arm == "q32-2b" else None
        self.requests = set()
        self.joint_requests = set()
        self.counts = Counter()

    def gate_successor(self, successor, head_masks, head_dirty=0):
        if successor not in ("spawn", "resident"):
            return successor
        clean = os.getenv(CLEAN_ENV) == "1"
        if clean and head_dirty:
            self.counts["gated_by_head_dirty"] += 1
            return None
        if self.gate is not None and head_masks > self.gate:
            self.counts["gated_by_head_masks"] += 1
            return None
        return successor

    def offer(self, successor):
        if successor not in (None, "spawn", "resident", "eos_debt"):
            raise ValueError("unknown successor state")
        if successor == "eos_debt":
            if self.arm != "q32-2b":
                raise RuntimeError("a single-block arm holds successor EOS debt")
            return 2 * B
        if self.arm == "q32-2b" and successor in ("spawn", "resident"):
            return 2 * B
        return ARMS[self.arm]

    def record(self, rid, successor, offer, rows, sampled, head, *, origin, eos_limit):
        split = head + B
        head_rows = tuple(r for r in rows if r < split)
        tail_rows = tuple(r for r in rows if r >= split)
        if (offer != self.offer(successor) or not rows or len(rows) > offer
                or tuple(sorted(set(rows))) != tuple(rows)
                or not set(sampled).issubset(rows)
                or rows[0] < head or rows[-1] >= head + 2 * B):
            raise RuntimeError("fixed-budget quote violates its physical window")
        if offer <= B:
            if tail_rows:
                raise RuntimeError("single-block offer selected successor rows")
            self.counts[f"requested_q{offer}"] += 1
            self.counts["q64_eligible_not_taken"] += int(successor in ("spawn", "resident"))
        elif successor == "eos_debt":
            if sampled or not tail_rows or len(rows) > eos_limit:
                raise RuntimeError("EOS cleanup is not a bounded successor writeback")
            self.counts["requested_q64_eos_writeback"] += 1
        else:
            if (head_rows != tuple(range(max(head, origin), split))
                    or tail_rows != tuple(range(split, split + B))):
                raise RuntimeError(f"Q64 must project both blocks' valid rows; "
                                   f"head={head} origin={origin} rows={tuple(rows)}")
            self.counts[f"requested_q64_joint_{successor}"] += 1
            self.joint_requests.add(rid)
        self.requests.add(rid)

    def receipt(self):
        return {
            "schema": "fixed-quality-budget-v1",
            "arm": self.arm,
            "base_q": ARMS[self.arm],
            "allows_joint": self.arm == "q32-2b",
            "head_mask_gate": self.gate,
            "requests": len(self.requests),
            "joint_requests": len(self.joint_requests),
            "offer_counts": dict(sorted(self.counts.items())),
        }


class LLaDAFixed:
    """Use the scheduler's own eligibility and quote; bypass gain/time selection."""

    def __init__(self, parent, scheduler, arm):
        self.parent = parent
        self.scheduler = scheduler
        self.ledger = Ledger(arm)

    def __getattr__(self, name):
        # Preserve runtime setup e.g. the paid planning-head representation.
        return getattr(self.parent, name)

    def choose(self, ready, *, audit_menu_reuse=False):
        # There is no dynamic menu to compare. Fixed quotes are checked on every call.
        chosen = []
        for live in ready:
            state = live.state
            head = state.ctrl.block(state.head)
            successor = self.scheduler.successor_offer(state)
            successor = self.ledger.gate_successor(successor, len(head.masks), len(head.dirty))
            offer = self.ledger.offer(successor)
            call = state.quote_budget(offer)
            rid = state.spec.request_id
            self.ledger.record(rid, successor, offer, call.rows, call.sampled,
                               state.head, origin=state.origin, eos_limit=2 * B)
            chosen.append(dict(
                rid=rid, revision=call.revision, successor_offer=successor,
                M=len(head.masks), U=head.size-len(head.resident), D=len(head.dirty),
                k=int(successor in ("spawn", "resident")), paid_spawn_fired=state.spawn_fired,
                alternatives=None, offer=offer, quoted_rows=len(call.rows), predicted_m2t=None,
            ))
        return chosen, dict(preview_ms=0., solver_ms=0., coverage=None,
                            predicted_iter=None, fallback_reason=None, hr=None)


def install_llada(scheduler, arm):
    run_window = scheduler.run_window

    def fixed_window(runner, config, bind, prompts, special, n, policy,
                     *, warmup_policy=None, **kwargs):
        if warmup_policy is not None or n != 64 or kwargs.get("request_count") is None:
            raise RuntimeError("fixed quality expects the finite BS64 FIFO")
        policy = LLaDAFixed(policy, scheduler, arm)
        rounds, summary = run_window(runner, config, bind, prompts, special, n, policy, **kwargs)
        summary["fixed_quality"] = policy.ledger.receipt()
        if summary["fixed_quality"]["requests"] != kwargs["request_count"]:
            raise RuntimeError("fixed quality budget ledger has an incomplete roster")
        return rounds, summary

    scheduler.run_window = fixed_window


class SDARFixed:
    def __init__(self, arm):
        self.ledger = Ledger(arm)

    @staticmethod
    def successor(ctrl, menu):
        if 2 * B not in menu:
            return None
        if ctrl.eos_stop is not None:
            return "eos_debt"
        return "resident" if ctrl.head + B in ctrl.opened else "spawn"

    def advance(self, driver, _policy, _gains, *, reserve=False):
        wave = import_module("experiments.sdar-serving.srt_wave")
        offers, quotes = [], []
        for live in driver.live:
            state = live.state
            ctrl = state.controller
            menu = ctrl.menu()
            successor = self.successor(ctrl, menu)
            successor = self.ledger.gate_successor(successor, len(ctrl.masks(ctrl.span())), len(ctrl.dirty))
            offer = self.ledger.offer(successor)
            if offer not in menu:
                raise RuntimeError(f"fixed SDAR offer {offer} is not in {menu!r}")
            rows, sampled = ctrl._call_plan(offer)
            self.ledger.record(state.spec.request_id, successor, offer, rows, sampled,
                               ctrl.head, origin=state.origin, eos_limit=B)
            offers.append(offer)
            quotes.append((rows, sampled))
        selected, events, plan = wave.execute(driver, offers, reserve=reserve)
        for (rows, sampled), (_, call, _), event in zip(quotes, selected, events, strict=True):
            if ((call.rows, call.sampled) != (rows, sampled)
                    or event["Q"] != len(rows) or event["T2T"] != 0):
                raise RuntimeError("executed SDAR wave differs from the fixed offer")
        return {"actual_q": sum(len(rows) for rows, _ in quotes)}, selected, events, plan
