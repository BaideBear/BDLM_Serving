"""Measure 32 straight decoder waves on a closed-loop FIFO at fixed target concurrency."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager, nullcontext
from copy import copy
import gc
import marshal
from functools import lru_cache
from hashlib import sha256
from itertools import count, cycle, islice
from operator import itemgetter
import json
import os
from importlib.metadata import version
from pathlib import Path
from random import Random
from time import perf_counter_ns, thread_time_ns

from bdlm_serving.methods.t2t.mud_response import MUDResponse
from bdlm_serving.runtime.mixedq_budget_input import BudgetGrant, BudgetVector, InvalidBudgetVector, OrderedBudgetVector
from bdlm_serving.runtime.mixedq_budget_solver import Action, profile_row_coordinate, solve, solve_greedy, solve_priced
from bdlm_serving.runtime.mixedq_gain_table import GainTable
from bdlm_serving.runtime.mixedq_native_planner import (
    NATIVE_QUOTE_FIELDS, POSITION_KEYS, NativePricePlanner, NumericPriceChoice, NumericPriceMenus,
    load_native_budget_validator, load_native_paid_block, load_native_quote_state,
)
from bdlm_serving.runtime.mixedq_prefix_cost import ClosingPrefixCost
from bdlm_serving.runtime.mixedq_stage_bias import STAGE_ARMS, advance_block_rounds, decoder_row_limit, stage_offer
from bdlm_serving.runtime.mixedq_timedb import TimeDB, fingerprint


B, CAP, WARMUP, MEASURED = 32, 512, 8, 32
COUNTS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
OFFERS = (4, 8, 16, B, 2*B)
TAIL, CLOSING = 1, 2
# A closing wave outside the closing TimeDB's measured n band is priced with the
# ordinary phase estimate instead of falling through to the safe minimum rows.
CLOSING_MAIN_FALLBACK = os.environ.get("MIXEDQ_CLOSING_FALLBACK", "1") == "1"
ATLAS_SHA = "a69be8496244f7fbfe4eb0f2c18cc6380fa67580291051a1471cca1a151fe766"
FIXED_ORDER = ("fixed", "dynamic", "dynamic", "fixed")
PREVIEW_ORDER = ("full_preview", "rows_preview", "rows_preview", "full_preview")
LIGHT_FIXED_ORDER = ("fixed_rows", "dynamic_rows", "dynamic_rows", "fixed_rows",
                     "dynamic_rows", "fixed_rows", "fixed_rows", "dynamic_rows")
SAMPLE_ORDER = ("request_sampling", "batch_sampling", "batch_sampling", "request_sampling")
SOLVER_ORDER = ("full_rows_dp", "bounded_rows_dp", "bounded_rows_dp", "full_rows_dp")
RESIDENT_ORDER = ("rebuild_residents", "reuse_residents", "reuse_residents", "rebuild_residents")
PREFIX_ORDER = ("reuse_residents", "committed_prefix", "committed_prefix", "reuse_residents")
TIME_ORDER = ("prior_time", "updated_time", "updated_time", "prior_time")
LOGIT_ORDER = ("elementwise_logits", "extrema_logits", "extrema_logits", "elementwise_logits")
HEAD_CLOSE_ORDER = ("raw_m2t", "reward_head_close", "reward_head_close", "raw_m2t")
PREFILL_ORDER = ("prefill_full_logits", "prefill_kv_only", "prefill_kv_only", "prefill_full_logits")
PREFILL_ATTN_ORDER = ("prefill_triton", "prefill_alternate", "prefill_alternate", "prefill_triton")
PREFILL_WIDTHS = (16, 32, 64)
PREFILL_WIDTH_ORDERS = {
    (lo, hi): (f"prefill_width_{lo}", f"prefill_width_{hi}", f"prefill_width_{hi}", f"prefill_width_{lo}")
    for lo in PREFILL_WIDTHS for hi in PREFILL_WIDTHS if lo < hi
}
LIVE_PREFILL_ORDER = ("delayed_split", "delayed_mixed", "delayed_mixed", "delayed_split")
REQUEST_METADATA_ORDER = ("original_metadata", "ordered_visibility", "indexed_group_trace",
                          "shared_joint_reads", "shared_joint_reads", "indexed_group_trace",
                          "ordered_visibility", "original_metadata")
HOST_EDIT_ORDER = ("tensor_edits", "host_scalar_edits", "host_scalar_edits", "tensor_edits")
READ_OWNERSHIP_ORDER = ("rebuilt_read_ownership", "shared_read_ownership",
                        "shared_read_ownership", "rebuilt_read_ownership")
QUOTE_MENU_ORDER = ("separate_quotes", "shared_menu", "shared_menu", "separate_quotes")
QUOTE_USAGE_ORDER = ("materialized_rows", "row_counts", "row_counts", "materialized_rows")
MENU_REUSE_ORDER = ("count_menu", "reuse_menu", "reuse_menu", "count_menu")
PROJECTION_ORDER = ("full_visibility", "prefix_visibility", "prefix_visibility", "full_visibility")
PROJECTION_ROWS_ORDER = ("preview_rows", "direct_rows", "direct_rows", "preview_rows")
PAID_PREFIX_ORDER = ("paid_full_visibility", "paid_prefix_visibility", "paid_prefix_visibility", "paid_full_visibility")
DIRECT_TRANSPORT_ORDER = ("native_transport", "direct_transport", "direct_transport", "native_transport")
READ_PREFIX_ORDER = ("validate_full_read", "validate_read_suffix", "validate_read_suffix", "validate_full_read")
BATCH_PLANNER_ORDER = ("object_planner", "batch_planner", "batch_planner", "object_planner")
NATIVE_PLANNER_ORDER = ("numpy_price", "native_price", "native_price", "numpy_price")
COUNTED_MENU_ORDER = ("ordinary_menu", "counted_menu", "counted_menu", "ordinary_menu")
GAIN_TABLE_ORDER = ("online_gains", "table_gains", "table_gains", "online_gains")
ORDERED_BUDGET_ORDER = ("mapped_budget", "ordered_budget", "ordered_budget", "mapped_budget")
COMPACT_STATE_ORDER = ("block_state", "compact_state", "compact_state", "block_state")
SLOT_ENTRY_ORDER = ("fresh_slot_entries", "reused_slot_entries", "reused_slot_entries", "fresh_slot_entries")
COMBINED_PLAN_ORDER = ("current_plan", "combined_plan", "combined_plan", "current_plan")
SAMPLED_LOGIT_ORDER = ("full_vocab_rows", "sampled_vocab_rows", "sampled_vocab_rows", "full_vocab_rows")
PRIVATE_LAYOUT_ORDER = ("receipt_layout", "compiled_layout", "compiled_layout", "receipt_layout")
BATCH_UPLOAD_ORDER = ("individual_uploads", "batched_uploads", "batched_uploads", "individual_uploads")
PREWRITE_HEAD_ORDER = ("fresh_prewrite_head", "cached_prewrite_head", "cached_prewrite_head", "fresh_prewrite_head")
LEDGER_PREFIX_ORDER = ("scan_ledger", "prefix_ledger", "prefix_ledger", "scan_ledger")
DEVICE_OWNERSHIP_ORDER = ("separate_device_checks", "fused_device_checks", "fused_device_checks",
                          "separate_device_checks")
GROUPED_PRICE_ORDER = ("per_request_price", "grouped_price", "grouped_price", "per_request_price")
NATIVE_QUOTE_ORDER = ("python_quotes", "native_quotes", "native_quotes", "python_quotes")
ORDINARY_CHOICE_ORDER = ("recomputed_choice", "reused_choice", "reused_choice", "recomputed_choice")
TERMINAL_QUOTE_ORDER = ("full_terminal_menu", "terminal_debt_counts", "terminal_debt_counts", "full_terminal_menu")
JOINT_CHOICE_ORDER = ("recomputed_joint_choice", "reused_joint_choice", "reused_joint_choice", "recomputed_joint_choice")
UNIQUE_PRICE_ORDER = ("all_price_vectors", "unique_price_vectors", "unique_price_vectors", "all_price_vectors")
DECODER_MOE_ORDER = ("default_decoder_moe", "tuned_decoder_moe", "tuned_decoder_moe", "default_decoder_moe")
REUSED_PAYMENT_MODES = frozenset((*UNIQUE_PRICE_ORDER, *DECODER_MOE_ORDER))
POST_PREWRITE_MODES = frozenset((*LEDGER_PREFIX_ORDER, *DEVICE_OWNERSHIP_ORDER, *GROUPED_PRICE_ORDER,
                                *NATIVE_QUOTE_ORDER, *ORDINARY_CHOICE_ORDER, *TERMINAL_QUOTE_ORDER, *JOINT_CHOICE_ORDER,
                                *REUSED_PAYMENT_MODES))
ORDERED_EXECUTION = frozenset(("ordered_budget", *COMPACT_STATE_ORDER, *SLOT_ENTRY_ORDER, *COMBINED_PLAN_ORDER,
                              *SAMPLED_LOGIT_ORDER, *PRIVATE_LAYOUT_ORDER, *BATCH_UPLOAD_ORDER,
                              *PREWRITE_HEAD_ORDER, *POST_PREWRITE_MODES))
STABLE_TABLE_ORDERS = frozenset((*ORDERED_BUDGET_ORDER, *COMPACT_STATE_ORDER, *SLOT_ENTRY_ORDER,
                                *COMBINED_PLAN_ORDER, *SAMPLED_LOGIT_ORDER, *PRIVATE_LAYOUT_ORDER,
                                *BATCH_UPLOAD_ORDER, *PREWRITE_HEAD_ORDER, *POST_PREWRITE_MODES))
NATIVE_MENU_MODES = frozenset((*COUNTED_MENU_ORDER, *GAIN_TABLE_ORDER, *STABLE_TABLE_ORDERS))
READY_GAIN_MODES = frozenset(("table_gains", *STABLE_TABLE_ORDERS))
PRICE_ORDER = ("exact_dp_price_reference", "resource_price", "resource_price", "exact_dp_price_reference")
KV_LEASE_ORDER = ("sequential_kv_leases", "batched_kv_leases", "batched_kv_leases", "sequential_kv_leases")
TRANSPORT_CHECK_ORDER = ("per_field_transport", "batched_transport", "batched_transport", "per_field_transport")
SLOT_CHECK_ORDER = ("full_slot_map", "setwise_slot_checks", "setwise_slot_checks", "full_slot_map")
SPAWN_ORDER = ("original_spawn", "delay_early_spawn", "delay_early_spawn", "original_spawn")


def elapsed(start):
    return (perf_counter_ns()-start)/1e6


def phase(flags):
    if flags & CLOSING:
        return "closing"
    return "joint" if flags & TAIL else "head"


def successor_offer(state):
    controller = state.ctrl
    if controller.eos_stop is not None:
        return "eos_debt" if state.may_execute_2b() else None
    # Mirror the native quote-state gate so the live reference lane and the
    # packed numeric columns agree on k when the gate is active.
    gate = os.environ.get("BDLM_2B_HEAD_MASK_GATE")
    if gate is not None:
        head = controller.block(state.head)
        if len(head.masks) > int(gate):
            return None
    tail = state.head+B
    resident = tail in controller.early_resident
    spawn = state.spawn_fired is True
    if not (resident or spawn) or not state.may_execute_2b():
        return None
    if resident:
        return "resident"
    if spawn and controller._cold_full(tail):
        return "spawn"
    return None


def _numeric_joint_quote(state, start, size, has_mask, dirty):
    successor = successor_offer(state)
    if successor is None:
        return None
    usage = state._joint_budget_usage(start, size, has_mask, dirty)
    if usage is None:
        return successor, 0, False, False
    return successor, usage.rows, usage.sampled, usage.closes_head


def settles_head(state, head, call):
    if call.sampled:
        return False
    if call.phase == "paid_eos":
        return state.dirty.issubset(call.rows)
    return not head.masks and head.dirty.union(
        set(range(head.start, head.start+head.size))-head.resident).issubset(call.rows)


def distinct_head_settlements(head, block_end, candidates):
    """Find choices that definitely retire the head when the legal menu can defer it."""
    if head.masks or len(candidates) < 2:
        return frozenset()
    required = head.dirty | (set(range(head.start, head.start+head.size)) - head.resident)
    retiring = frozenset(q for q, call in candidates.items() if required.issubset(call.rows)
                         and all(row >= block_end for row in call.sampled))
    return retiring if len(retiring) < len(candidates) else frozenset()


def quote_menu(offers, quote):
    accepted = {}
    for q in offers:
        try:
            accepted[q] = quote(q)
        except InvalidBudgetVector:
            continue
    return accepted


@lru_cache(maxsize=128)
def _terminal_action(offer, rows, flags):
    action = Action(offer, rows, 0., flags)
    return (action,), action


def _counted_menu_key(size, mud, counts, successor, law):
    dirty, required, mask, prefix, joint = counts
    return size, mud, dirty, required, mask, min(prefix, OFFERS[2]*law.num//law.den), joint, successor, law


class BudgetPolicy:
    def __init__(self, atlas, db, closing_db=None, prefix_cost=None, *, trace_alternatives=True,
                 rows_only=False, bound_rows=True, row_target=None, head_close_bonus=0., delay_early_spawn=False,
                 shared_quote_menu=False, profile_quotes=False, price_search=False, quote_usage=False,
                 reuse_menu=False, batch_planner=False, native_price=None, counted_menu=False,
                 gain_table=None, compact_state=False, native_quote_state=None, terminal_counts=False,
                 numeric_menus=None, numeric_menu_columns=False, profile_numeric_quotes=False,
                 numeric_joint_menu=False, numeric_eos_menu=False, batched_quote=False, packed_paid_head=False,
                 stage_mode=None, numeric_solver=None):
        if shared_quote_menu and not rows_only:
            raise ValueError("the shared menu produces rows-only quotes")
        if quote_usage and not shared_quote_menu:
            raise ValueError("budget usage requires shared quotes")
        if reuse_menu and not quote_usage:
            raise ValueError("menu reuse requires count-only quotes")
        if batch_planner and not (quote_usage and price_search):
            raise ValueError("batch planner requires count-only menus and price scheduling")
        if counted_menu and not (batch_planner and reuse_menu):
            raise ValueError("reusable counted menus require count-only batched planning")
        if compact_state and not counted_menu:
            raise ValueError("compact state requires a count-only menu cache")
        if native_quote_state is not None and not compact_state:
            raise ValueError("native quote reads require the compact menu cache")
        if terminal_counts and not quote_usage:
            raise ValueError("terminal counts require the rows-only usage menu")
        if numeric_menus is not None and (not compact_state or native_price is None or gain_table is None
                or not terminal_counts or trace_alternatives or native_quote_state is not None
                or prefix_cost is not None or head_close_bonus or delay_early_spawn):
            raise ValueError("numeric menus require the frozen count-only price path and gain table")
        if numeric_menu_columns and numeric_menus is None:
            raise ValueError("numeric state columns require native numeric menus")
        if (numeric_joint_menu or numeric_eos_menu) and not numeric_menu_columns:
            raise ValueError("batching joint or EOS menus requires numeric state columns")
        if batched_quote and not (numeric_joint_menu and numeric_eos_menu):
            raise ValueError("the batched quote workspace requires both joint and EOS menus")
        if packed_paid_head and not batched_quote:
            raise ValueError("packed paid heads require the batched quote workspace")
        self.atlas, self.db, self.closing_db = atlas, db, closing_db
        self.prefix_cost = prefix_cost
        self.prefix_rows = None
        self.n = None
        self.costs = {}
        self.trace_alternatives = trace_alternatives
        self.rows_only = rows_only
        self.bound_rows = bound_rows
        self.row_target = row_target
        self.time_headroom = float(os.environ.get("SCHEDULER_PRICE_TIME_HEADROOM", "1.00") or 0)
        self.row_targets = {}
        self.row_time_budgets = {}
        self.disable_soft_row_cap = (row_target is not None
                                     and os.environ.get("LLADA_EXPERIMENT_DISABLE_SOFT_Q_CAP") == "1")
        self.stage_mode = stage_mode
        self.numeric_solver = numeric_solver
        self.audit_same_state = False
        self.profile_closing_coordinate = False
        self.head_close_bonus = head_close_bonus
        self.delay_early_spawn = delay_early_spawn
        self.shared_quote_menu = shared_quote_menu
        self.profile_quotes = profile_quotes
        self.price_search = price_search
        self.quote_usage = quote_usage
        self.request_menus = {} if reuse_menu else None
        self.batch_planner = batch_planner
        self.native_price = native_price
        self.counted_menu = counted_menu
        self.gain_table = gain_table
        self.compact_state = compact_state
        self.native_quote_state = native_quote_state
        self.native_quote_scratch = [] if native_quote_state is not None else None
        self.terminal_counts = terminal_counts
        self.numeric_menus = numeric_menus
        self.numeric_menu_columns = numeric_menu_columns
        self.profile_numeric_quotes = profile_numeric_quotes
        self.numeric_eos_menu = numeric_eos_menu
        self.batched_quote = batched_quote
        self.packed_paid_head = packed_paid_head
        if batched_quote:
            self.numeric_quote_options = (None, True, POSITION_KEYS, True) if packed_paid_head else (
                None, True, POSITION_KEYS)
        elif numeric_eos_menu:
            self.numeric_quote_options = (_numeric_joint_quote if numeric_joint_menu else None, True)
        else:
            self.numeric_quote_options = (_numeric_joint_quote,) if numeric_joint_menu else ()
        self.numeric_scratch = None

    def row_target_for(self, n):
        """Row target raised to the measured Q support inside a time headroom.

        ``n * 2320 / 256`` assumes the bs256 rows-per-request budget holds at
        every batch. Below bs256 the wave is far from compute bound, so the same
        latency budget buys several times the rows (n=16: 145 rows = 27 ms vs the
        bs256 target's 242 ms). The price solver should be allowed to spend that
        slack instead of being capped at the linear cut, which otherwise leaves
        the small-batch GPU idle (bs16 util ~53%).
        """
        if self.row_target is None or self.time_headroom <= 0 or n is None:
            return self.row_target
        if n not in self.row_targets:
            target = self.row_target
            base = self.db.lookup(n, target, config_hash=self.db.config_hash,
                                  context="prompt32", phase="head", online=False)
            if base["status"] != "unsupported" and base.get("iter"):
                cap = self.time_headroom * base["iter"]["p50_ms"]
                self.row_time_budgets[n] = cap
                for total in self.db.support(n, context="prompt32", phase="head"):
                    if total <= target:
                        continue
                    cell = self.db.lookup(n, total, config_hash=self.db.config_hash,
                                          context="prompt32", phase="head", online=False)
                    if cell["status"] != "unsupported" and cell["iter"]["p50_ms"] <= cap:
                        target = total
            self.row_targets[n] = target
        return self.row_targets[n]

    def lookup(self, rows, flags):
        key = self.n, rows, flags
        if key not in self.costs:
            band = phase(flags)
            use_closing = band == "closing" and self.closing_db is not None
            if band == "closing" and self.closing_db is None:
                # No closing table was sampled on this geometry: price the drain wave on the
                # ordinary phase of the main TimeDB instead of refusing the whole wave.
                band = phase(flags & ~CLOSING)
            db, context = (self.closing_db, "live_fifo") if use_closing else (self.db, "prompt32")
            cell = db.lookup(self.n, rows, config_hash=db.config_hash, context=context, phase=band, online=False)
            closing_unpriced = use_closing and CLOSING_MAIN_FALLBACK and (
                (cell["status"] == "unsupported"
                 and cell.get("reason") in ("missing_bracket_or_known_failure", "outside_measured_n",
                                            "context_or_phase_uncovered"))
                or cell["status"] in ("extrapolated", "clamped"))
            if closing_unpriced:
                # The closing context was profiled on the high-concurrency closing
                # band (n = 128/256) only. Below it the closing slice has no bracket,
                # and an unsupported price collapses the whole wave to the safe
                # minimum, which regresses small batches (BS32: 80% of waves).
                # The closing slice is also too sparse to extrapolate safely, so any
                # query outside its measured n/S box is priced on the ordinary phase.
                # Price the same wave with the ordinary phase estimate instead.
                band = phase(flags & ~CLOSING)
                cell = self.db.lookup(self.n, rows, config_hash=self.db.config_hash, context="prompt32",
                                      phase=band, online=False)
                context = "prompt32"
            status, anchors = cell["status"], cell["matched_cells"]
            if status == "interpolated":
                status = "interp_S" if all(n == self.n for n, _ in anchors) else "interp_nS"
            self.costs[key] = dict(status=status, phase=band, context=context, anchors=anchors,
                                   time_ms=cell.get("iter", {}).get("p50_ms"), reason=cell.get("reason"))
        baseline = self.costs[key]
        if (self.prefix_cost is not None and baseline["context"] == "live_fifo"
                and baseline["status"] != "unsupported"):
            correction = self.prefix_cost.correction(self.n, rows, self.prefix_rows)
            if correction is not None:
                adjustment, clipped = correction
                baseline = dict(baseline, time_ms=baseline["time_ms"]+adjustment,
                                prefix_adjustment_ms=adjustment, prefix_clipped=clipped)
        if self.disable_soft_row_cap and baseline["status"] != "unsupported":
            original_limit = self.row_target_for(self.n)
            time_budget = self.row_time_budgets.get(self.n)
            if (rows > original_limit and time_budget is not None
                    and baseline["time_ms"] > time_budget):
                return dict(baseline, status="unsupported", time_ms=None, reason="existing_time_budget")
        return baseline

    def request_menu(self, state, head, mud, successor, *, counts=None):
        start = perf_counter_ns() if self.profile_quotes else 0
        offers = OFFERS if successor is not None else OFFERS[:-1]
        if self.quote_usage:
            quoted_calls = state.quote_budget_usage(offers, head=head, direct_joint=self.batch_planner, counts=counts)
        elif self.shared_quote_menu:
            quoted_calls = state.quote_budgets(offers, head=head)
        else:
            quoted_calls = quote_menu(offers, state.quote_budget if self.rows_only else state.select)
        quote_time = elapsed(start) if self.profile_quotes else 0.
        quoted = {}
        for q, call in quoted_calls.items():
            if self.quote_usage:
                rows, sampled, tail, closes, _ = call
            else:
                rows, sampled = len(call.rows), bool(call.sampled)
                tail = any(row >= state.head+B for row in call.rows)
                closes = settles_head(state, head, call)
            flags = (TAIL if tail else 0) | (CLOSING if closes else 0)
            quoted[q] = rows, sampled, flags
        default_q = B if B in quoted else 2*B
        if default_q not in quoted:
            raise RuntimeError("frozen Request has no validated fallback offer")
        default_rows, _, flags = quoted[default_q]
        mandatory = state.ctrl.eos_stop is not None or all(not sampled for _, sampled, _ in quoted.values())
        defer_spawn = (self.delay_early_spawn and not mandatory and successor == "spawn"
                       and mud[0] > B//4 and 2*B in quoted)
        predicted = {}
        for q, (rows, sampled, flags_q) in quoted.items():
            if (mandatory and q != default_q) or (defer_spawn and q == 2*B):
                continue
            # A paid writeback has deterministic zero M2T from the quote.
            gain = 0.
            if sampled:
                if self.gain_table is not None:
                    gain = self.gain_table.get(*mud, q)
                else:
                    estimate = self.atlas.estimate(*mud, q)
                    gain = estimate["m2t"] if estimate is not None else None
            if gain is not None:
                predicted[q] = Action(q, rows, gain, flags_q)
        if not predicted:
            raise RuntimeError("response corpus has no prediction for a mandatory fallback")
        safe = predicted.get(default_q) or Action(default_q, default_rows, 0., flags)
        eligible = frozenset()
        if self.head_close_bonus and not mandatory and not head.masks:
            if self.quote_usage:
                eligible = frozenset(q for q in predicted if quoted_calls[q].pays_head)
                if len(eligible) == len(predicted):
                    eligible = frozenset()
            else:
                eligible = distinct_head_settlements(head, state.head+B, {q: quoted_calls[q] for q in predicted})
        base = {q: predicted[q].gain for q in eligible}
        actions = tuple(Action(a.offer, a.rows, a.gain+self.head_close_bonus, a.flags)
                        if a.offer in eligible else a for a in predicted.values())
        return (actions, safe, base, int(2*B in quoted and successor in {"resident", "spawn"}), defer_spawn), quote_time

    def _numeric_reference_lane(self, state, *, audit):
        paid_head = state.paid_head_for_planning()
        if state.ctrl.eos_stop is not None:
            mud, q, rows, tail, closes = state.terminal_budget_state()
            menu, _ = _terminal_action(q, rows, (TAIL if q == 2*B else 0) | (CLOSING if closes else 0))
            k, successor = 0, "eos_debt" if tail else None
        elif audit:
            head = state.ctrl.block(state.head)
            mud = len(head.masks), head.size-len(head.resident), len(head.dirty)
            successor = successor_offer(state)
            menu, _, _, k, _ = self.request_menu(state, head, mud, successor)[0]
        else:
            successor = successor_offer(state)
            law = state.ctrl.law
            size, mud, counts = state.compact_budget_state(paid_head, successor is not None, OFFERS[2]*law.num//law.den)
            key = _counted_menu_key(size, mud, counts, successor, law)
            cached = self.request_menus.get(key)
            if cached is None:
                head = state.ctrl.block(state.head) if paid_head is None else paid_head
                cached, _ = self.request_menu(state, head, mud, successor, counts=counts)
                if len(self.request_menus) < 8192:
                    self.request_menus[key] = cached
            menu, _, _, k, _ = cached
        return menu, (state.spec.request_id, state.ctrl.version, *mud, k, successor, state.spawn_fired,
                      paid_head is not None)

    def _choose_numeric(self, ready, *, audit):
        start = perf_counter_ns()
        self.n = len(ready)
        if self.numeric_scratch is None or self.numeric_scratch.n != self.n:
            self.numeric_scratch = NumericPriceMenus(self.n, column_state=self.numeric_menu_columns,
                                                     reuse_workspace=self.batched_quote)
        batch = self.numeric_scratch
        columns = batch.state_columns
        split_quote = self.profile_numeric_quotes and not audit
        native_start = perf_counter_ns() if split_quote else 0
        native_eos_hits = packed_head_hits = 0
        if columns is None:
            states = self.numeric_menus(ready, self.gain_table.flat, batch.rows, batch.offers)
            hit_markers = states
            native_hits = sum(item is not None for item in states)
        else:
            hits = self.numeric_menus(ready, self.gain_table.flat, batch.rows, batch.offers, columns,
                                      *self.numeric_quote_options)
            if self.packed_paid_head:
                native_hits, native_eos_hits, packed_head_hits = hits
            elif self.numeric_eos_menu:
                native_hits, native_eos_hits = hits
            else:
                native_hits = hits
            hit_markers = columns[0]
        if split_quote:
            native_ns = perf_counter_ns() - native_start
            fallback_ns = [0, 0, 0]
            fallback_counts = [0, 0, 0]
        terminal_hits = native_eos_hits
        checked = NumericPriceMenus(self.n) if audit else None
        for i, hit in enumerate(hit_markers):
            if hit is not None and not audit:
                continue
            fallback_start = perf_counter_ns() if split_quote else 0
            state = ready[i].state
            terminal = state.ctrl.eos_stop is not None
            terminal_hits += terminal and hit is None
            menu, reference = self._numeric_reference_lane(state, audit=audit)
            ordered, record = self.native_price._pack_menu(menu)
            if record is None:
                return None
            if hit is None:
                batch.set_menu(i, ordered, record)
                if columns is None:
                    states[i] = reference
                else:
                    batch.set_state(i, reference)
            else:
                meta = hit if columns is None else tuple(col[i] for col in columns)
                if meta != reference:
                    raise RuntimeError("numeric planner state differs from the live frozen state")
            if checked is not None:
                checked.set_menu(i, ordered, record)
            if split_quote:
                bucket = 0 if terminal else 1 if reference[6] in ("resident", "spawn") else 2
                fallback_ns[bucket] += perf_counter_ns() - fallback_start
                fallback_counts[bucket] += 1
        if checked is not None and (batch.rows != checked.rows or batch.offers != checked.offers):
            raise RuntimeError("numeric offers, rows, gains or phase differ from the frozen menu")
        quote_profile = (dict(numeric_quote_split=dict(
            native_ms=native_ns/1e6, native_hits=native_hits,
            fallback_ms=[ns/1e6 for ns in fallback_ns], fallback_counts=fallback_counts))
            if split_quote else {})
        preview_ms = elapsed(start)
        start = perf_counter_ns()
        physical_limit = self.db.config["runtime_row_limit"]
        minimum = batch.row_floor() if self.row_target is not None else None
        target = None if self.disable_soft_row_cap else self.row_target_for(self.n)
        row_limit = decoder_row_limit(physical_limit, target, minimum,
                                      strict=self.stage_mode is not None)
        stage = None
        if self.stage_mode is not None:
            metadata = states if columns is None else zip(*columns)
            stage = [stage_offer(self.stage_mode, B, live.block_rounds[0], meta[2], meta[6], width)
                     for live, meta, width in zip(ready, metadata, self.native_price.stage_widths(batch), strict=True)]
        solver = self.numeric_solver or "price"
        if self.profile_closing_coordinate:
            actions = profile_row_coordinate(batch.legal_menus(), row_limit=row_limit, prefer_flag=CLOSING)
            flags = 0
            for action in actions:
                flags |= action.flags
            best = NumericPriceChoice(sum(a.rows for a in actions), None, [a.offer for a in actions],
                                      [a.rows for a in actions], [a.gain for a in actions])
            solver, coverage = "profile_coordinate", {}
            quote_profile["profile_prospective_phase"] = phase(flags)
        elif solver == "price":
            best, coverage = self.native_price.solve_numeric(
                batch, row_limit=row_limit, lookup=self.lookup, audit=audit,
                preferred=[q for _, q in stage] if stage and self.stage_mode != "off" else None)
        else:
            solve_menu = solve_greedy if solver == "greedy" else solve
            best, coverage = solve_menu(batch.legal_menus(), row_limit=row_limit, lookup=self.lookup)
            if best is not None and columns is not None:
                best = NumericPriceChoice(best.rows, best.time_receipt,
                                          [a.offer for a in best.actions], [a.rows for a in best.actions],
                                          [a.gain for a in best.actions])
        solver_ms = elapsed(start)
        if best is None:
            # The existing policy owns safety fallback, including the exact DP.
            return None
        if best.rows > row_limit:
            raise RuntimeError("native numeric planner exceeded admitted rows")
        comparison = {}
        if self.audit_same_state:
            if solver != "price" or columns is None or stage is not None:
                raise RuntimeError("same-state audit requires neutral column-based price decisions")
            menus = batch.legal_menus()
            trial, _ = solve_greedy(menus, row_limit=row_limit, lookup=self.lookup)
            exact, _ = solve(menus, row_limit=row_limit, lookup=self.lookup)
            if exact is None:
                raise RuntimeError("DP did not recover a supported price decision")
            score = sum(best.gains)/best.time_receipt["time_ms"]
            upper = exact.gain/exact.time_ms
            if max(score, trial.gain/trial.time_ms if trial else 0.) > upper + 1e-9*max(1., upper):
                raise RuntimeError("heuristic exceeded exact objective on the same quote menu")
            comparison["same_state"] = dict(
                menu_sha256=fingerprint([[(a.offer, a.rows, a.gain, a.flags) for a in m] for m in menus]),
                row_limit=row_limit, price_score=score, dp_score=upper,
                greedy_score=trial.gain/trial.time_ms if trial else None,
                dp_rows=exact.rows, greedy_rows=trial.rows if trial else None,
                dp_gain=exact.gain, dp_time_ms=exact.time_ms,
                dp_changed=sum(a.offer != q for a, q in zip(exact.actions, best.offers, strict=True)),
                greedy_changed=(sum(a.offer != q for a, q in zip(trial.actions, best.offers, strict=True))
                                if trial else None))
            if self.audit_same_state == "execute":
                comparison["_dp_vector"] = [(a.offer, a.rows) for a in exact.actions]
        if columns is None:
            traces = [
                dict(rid=rid, revision=rev, M=m, U=u, D=d, k=k, successor_offer=successor,
                     paid_spawn_fired=spawn, deferred_early_spawn=False, alternatives=None,
                     offer=a.offer, quoted_rows=a.rows, predicted_m2t=a.gain)
                for (rid, rev, m, u, d, k, successor, spawn, _), a in zip(states, best.actions, strict=True)
            ]
            paid_head_hits = sum(meta[-1] for meta in states)
        else:
            traces = [
                dict(rid=rid, revision=rev, M=m, U=u, D=d, k=k, successor_offer=successor,
                     paid_spawn_fired=spawn, deferred_early_spawn=False, alternatives=None,
                     offer=offer, quoted_rows=q, predicted_m2t=gain)
                for rid, rev, m, u, d, k, successor, spawn, _, offer, q, gain in
                zip(*columns, best.offers, best.paid_rows, best.gains, strict=True)
            ]
            paid_head_hits = sum(columns[-1])
        if stage is not None:
            for live, row, (label, preferred) in zip(ready, traces, stage, strict=True):
                row.update(block_rounds=live.block_rounds[0], request_stage=label, preferred_offer=preferred,
                           stage_bonus=int(row["offer"] == preferred))
        return traces, dict(preview_ms=preview_ms, solver_ms=solver_ms, coverage=coverage, solver=solver,
                            price_fallback=False, numeric_menu_hits=native_hits, numeric_wave_fallback=False,
                            paid_head_hits=paid_head_hits,
                            terminal_quote_hits=terminal_hits,
                            numeric_eos_hits=native_eos_hits,
                            prefix_rows=None, gain_policy="m2t", predicted_iter=best.time_receipt,
                            fallback_reason=None, row_target=self.row_target, legal_row_floor=minimum,
                            soft_row_overrun=(max(0, best.rows-self.row_target_for(self.n))
                                              if minimum is not None else 0),
                            **({"native_price_profile": self.native_price.profile_receipt}
                               if self.native_price.profile_receipt is not None else {}),
                            **({"packed_paid_head_hits": packed_head_hits} if self.packed_paid_head else {}),
                            **quote_profile, **comparison)

    def choose(self, ready, *, audit_price=False, audit_row_target=None, audit_menu_reuse=False):
        if self.numeric_menus is not None and 1 <= len(ready) <= 512 and not audit_price:
            attempt = self._choose_numeric(tuple(ready), audit=audit_menu_reuse)
            if attempt is not None:
                if audit_menu_reuse and not self.profile_closing_coordinate:
                    baseline, receipt = self._choose(ready, audit_menu_reuse=True)
                    if attempt[0] != baseline or attempt[1]["coverage"] != receipt["coverage"]:
                        raise RuntimeError("numeric price plan differs from the frozen decision")
                return attempt
        rows, receipt = self._choose(ready, audit_price=audit_price, audit_row_target=audit_row_target,
                                     audit_menu_reuse=audit_menu_reuse)
        if self.numeric_menus is not None:
            receipt.update(numeric_menu_hits=0, numeric_wave_fallback=True)
        return rows, receipt

    def _choose(self, ready, *, audit_price=False, audit_row_target=None, audit_menu_reuse=False):
        start = perf_counter_ns()
        self.n = len(ready)
        if self.prefix_cost is not None:
            self.prefix_rows = sum(live.state.head for live in ready)
        menus, fallback, traces, rewarded = [], [], [], []
        quote_time = 0.
        reuse_attempts = reuse_hits = 0
        paid_head_hits = compact_reads = 0
        native_hits = 0
        terminal_hits = 0
        cache = self.request_menus
        precached = self.native_quote_scratch
        if precached is not None:
            slots = self.n * NATIVE_QUOTE_FIELDS
            if slots != len(precached):
                precached = self.native_quote_scratch = [None] * slots
            self.native_quote_state(ready, cache, precached)
        for i, live in enumerate(ready):
            state = live.state
            if self.terminal_counts and state.ctrl.eos_stop is not None:
                mud, q, rows, has_tail_debt, closes = state.terminal_budget_state()
                successor = "eos_debt" if has_tail_debt else None
                flags = (TAIL if q == 2*B else 0) | (CLOSING if closes else 0)
                menu, safe = _terminal_action(q, rows, flags)
                if audit_menu_reuse:
                    head = state.ctrl.block(state.head)
                    expected_mud = len(head.masks), head.size-len(head.resident), len(head.dirty)
                    reference, _ = self.request_menu(state, head, expected_mud, successor_offer(state))
                    if mud != expected_mud or (menu, safe, {}, 0, False) != reference:
                        raise RuntimeError("terminal debt counts differ from the frozen Request")
                terminal_hits += 1
                menus.append(menu)
                fallback.append(safe)
                rewarded.append({})
                traces.append(dict(rid=state.spec.request_id, revision=state.ctrl.version, M=mud[0], U=mud[1], D=mud[2],
                                   k=0, successor_offer=successor, paid_spawn_fired=state.spawn_fired,
                                   deferred_early_spawn=False,
                                   alternatives=[[q, rows, 0., phase(flags)]] if self.trace_alternatives else None))
                continue
            cached = precached[i * NATIVE_QUOTE_FIELDS] if precached is not None else None
            if cached is not None:
                offset = i * NATIVE_QUOTE_FIELDS
                # Index the reused columns directly so a hit needs no Python tuple allocation.
                rid, revision = precached[offset+1], precached[offset+2]
                masks, unresolved, dirty = precached[offset+3], precached[offset+4], precached[offset+5]
                spawned = precached[offset+6]
                if audit_menu_reuse:
                    head = state.ctrl.block(state.head)
                    expected_mud = len(head.masks), head.size-len(head.resident), len(head.dirty)
                    if (successor_offer(state) is not None
                            or (rid, revision, (masks, unresolved, dirty), spawned) != (
                                state.spec.request_id, state.ctrl.version, expected_mud, state.spawn_fired)
                            or cached != self.request_menu(state, head, expected_mud, None)[0]):
                        raise RuntimeError("native cached quote differs from the frozen Request")
                native_hits += 1
                paid_head_hits += state.paid_head_for_planning() is not None
                reuse_attempts += 1
                reuse_hits += 1
                menu, safe, base, k, defer_spawn = cached
                menus.append(menu)
                fallback.append(safe)
                rewarded.append(base)
                alternatives = ([[a.offer, a.rows, base.get(a.offer, a.gain), phase(a.flags)] for a in menu]
                                if self.trace_alternatives else None)
                traces.append(dict(rid=rid, revision=revision, M=masks, U=unresolved, D=dirty, k=k,
                                   successor_offer=None, paid_spawn_fired=spawned, deferred_early_spawn=defer_spawn,
                                   alternatives=alternatives))
                continue
            head = state.paid_head_for_planning() if self.batch_planner else None
            if head is not None:
                paid_head_hits += 1
                if audit_menu_reuse and head != state.ctrl.block(state.head):
                    raise RuntimeError("retirement and next-wave head snapshots differ")
            successor = successor_offer(state)
            compact = self.compact_state and state.ctrl.eos_stop is None
            if compact:
                law = state.ctrl.law
                limit = OFFERS[2]*law.num//law.den
                size, mud, counts = state.compact_budget_state(head, successor is not None, limit)
                compact_reads += head is None
                if audit_menu_reuse:
                    reference = state.ctrl.block(state.head)
                    rd, required, mask, prefix, joint = state.counted_budget_state(reference, successor is not None)
                    if (size != reference.size
                            or mud != (len(reference.masks), reference.size-len(reference.resident),
                                       len(reference.dirty))
                            or counts != (rd, required, mask, min(prefix, limit), joint)):
                        raise RuntimeError("compact numeric state differs from the live head block")
            else:
                if head is None:
                    head = state.ctrl.block(state.head)
                size = head.size
                mud = len(head.masks), size-len(head.resident), len(head.dirty)
                counts = None
            key = None
            if self.counted_menu and state.ctrl.eos_stop is None:
                law = state.ctrl.law
                if counts is None:
                    counts = state.counted_budget_state(head, successor is not None)
                key = _counted_menu_key(size, mud, counts, successor, law)
            elif cache is not None and successor is None and head.masks and state.ctrl.eos_stop is None:
                mask, prefix = state.ordinary_quote_counts(head)
                law = state.ctrl.law
                # No ordinary sparse offer can consume more prefix than the largest sparse tier.
                prefix = min(prefix, OFFERS[2]*law.num//law.den)
                key = head.size, mud, mask, prefix, law
            if key is not None:
                reuse_attempts += 1
                cached = cache.get(key)
                if cached is None:
                    if head is None:
                        head = state.ctrl.block(state.head)
                    cached, cost = self.request_menu(state, head, mud, successor, counts=counts)
                    quote_time += cost
                    if len(cache) < 8192:
                        cache[key] = cached
                else:
                    reuse_hits += 1
                    if audit_menu_reuse and cached != self.request_menu(
                            state, head if head is not None else state.ctrl.block(state.head), mud, successor)[0]:
                        raise RuntimeError("cached ordinary menu differs from the live state")
            else:
                cached, cost = self.request_menu(state, head, mud, successor)
                quote_time += cost
            menu, safe, base, k, defer_spawn = cached
            menus.append(menu)
            fallback.append(safe)
            rewarded.append(base)
            alternatives = ([[a.offer, a.rows, base.get(a.offer, a.gain), phase(a.flags)] for a in menu]
                            if self.trace_alternatives else None)
            traces.append(dict(rid=state.spec.request_id, revision=state.ctrl.version, M=mud[0], U=mud[1], D=mud[2],
                               k=k,
                               successor_offer=successor, paid_spawn_fired=state.spawn_fired,
                               deferred_early_spawn=defer_spawn,
                               alternatives=alternatives))
        if self.stage_mode is not None:
            for i, (live, row, menu) in enumerate(zip(ready, traces, menus, strict=True)):
                rounds = live.block_rounds[0]
                label, preferred = stage_offer(self.stage_mode, B, rounds, row["M"],
                                               row["successor_offer"], len(menu))
                row.update(block_rounds=rounds, request_stage=label, preferred_offer=preferred, stage_bonus=0)
                if preferred:
                    for a in menu:
                        if a.offer == preferred:
                            rewarded[i] = {preferred: a.gain}
                            menus[i] = tuple(Action(x.offer, x.rows, x.gain+int(x.offer == preferred), x.flags)
                                             for x in menu)
                            break
        preview_ms = elapsed(start)
        start = perf_counter_ns()
        physical_limit = self.db.config["runtime_row_limit"]
        row_limit = physical_limit
        minimum = None
        if self.row_target is not None:
            minimum = sum(min(action.rows for action in menu) for menu in menus)
            if not self.disable_soft_row_cap:
                row_limit = decoder_row_limit(physical_limit, self.row_target_for(self.n), minimum,
                                              strict=self.stage_mode is not None)
        price_fallback = False
        best, coverage = None, {}
        if self.price_search:
            if self.native_price is None:
                best, coverage = solve_priced(menus, row_limit=row_limit, lookup=self.lookup,
                                              pack_records=self.batch_planner)
            else:
                best, coverage = self.native_price.solve(menus, row_limit=row_limit, lookup=self.lookup,
                                                         audit=audit_menu_reuse)
                if audit_menu_reuse and (best, coverage) != solve_priced(
                        menus, row_limit=row_limit, lookup=self.lookup, pack_records=self.batch_planner,
                        probes_per_mask=self.native_price.probes_per_mask):
                    raise RuntimeError("native price search changed the decision or TimeDB coverage")
            price_fallback = best is None and "over_capacity" not in coverage
        allow_dp = os.environ.get("SDAR_PLAN_DP", "0") == "1"
        if (not self.price_search or price_fallback) and allow_dp:
            best, coverage = solve(menus, row_limit=row_limit, lookup=self.lookup, bound_rows=self.bound_rows)
        elif (not self.price_search or price_fallback) and best is None:
            # DP removed: the price search must answer; an unsupported menu falls
            # through to the same safe actions the FIFO policy uses.
            coverage = coverage if isinstance(coverage, dict) else {}
        solver_ms = elapsed(start)
        shadow = {}
        if audit_price:
            audit_limit = row_limit
            if audit_row_target is not None:
                floor = sum(min(a.rows for a in menu) for menu in menus)
                audit_limit = min(physical_limit, max(floor, audit_row_target))
            reference = best
            exact_ms = solver_ms
            if audit_limit != row_limit or self.price_search:
                tick = perf_counter_ns()
                reference, _ = solve(menus, row_limit=audit_limit, lookup=self.lookup, bound_rows=self.bound_rows)
                exact_ms = elapsed(tick)
            tick = perf_counter_ns()
            trial, trial_coverage = solve_priced(menus, row_limit=audit_limit, lookup=self.lookup)
            trial_ms = elapsed(tick)
            ref_score = reference.gain/reference.time_ms if reference else None
            trial_score = trial.gain/trial.time_ms if trial else None
            if trial_score is not None and (ref_score is None or trial_score-ref_score > 1e-9*max(1., ref_score)):
                raise RuntimeError("price audit exceeded the exact DP objective on the same menu")
            shadow["price_audit"] = dict(
                menu_sha256=fingerprint([[(a.offer, a.rows, a.gain, a.flags) for a in menu] for menu in menus]),
                row_limit=audit_limit, exact_objective=ref_score, price_objective=trial_score,
                exact_Q=reference.rows if reference else None, price_Q=trial.rows if trial else None,
                exact_flags=reference.flags if reference else None, price_flags=trial.flags if trial else None,
                exact_ms=exact_ms, price_ms=trial_ms, price_coverage=trial_coverage)
        actions = fallback if best is None else best.actions
        fallback_reason = None if best else "no_supported_runtime"
        if best is None and sum(a.rows for a in actions) > row_limit:
            # Keep each request's mandatory payments while fitting the physical wave.
            # The menu already excludes shorter alternatives for mandatory settlements.
            actions = []
            for menu, base in zip(menus, rewarded, strict=True):
                cheapest = min(menu, key=lambda a: (a.rows, -base.get(a.offer, a.gain), a.offer))
                actions.append(Action(cheapest.offer, cheapest.rows, base.get(cheapest.offer, cheapest.gain),
                                      cheapest.flags))
            fallback_reason = "no_supported_runtime_use_minimum_legal_rows"
        if sum(a.rows for a in actions) > row_limit:
            raise RuntimeError("minimum legal FIFO wave exceeds the admitted row budget")
        for item, action, base in zip(traces, actions, rewarded, strict=True):
            item.update(offer=action.offer, quoted_rows=action.rows, predicted_m2t=base.get(action.offer, action.gain))
            if self.stage_mode is not None:
                item["stage_bonus"] = int(best is not None and action.offer in base)
            if self.head_close_bonus:
                bonus = self.head_close_bonus if best is not None and action.offer in base else 0.
                item.update(head_close_offers=sorted(base), head_close_bonus=bonus, adjusted_gain=action.gain)
        return traces, dict(preview_ms=preview_ms, solver_ms=solver_ms, coverage=coverage,
                            **({"quote_ms": quote_time} if self.profile_quotes else {}),
                            **({"menu_reuse": dict(eligible=reuse_attempts, hits=reuse_hits)}
                               if cache is not None else {}),
                            **({"paid_head_hits": paid_head_hits} if self.batch_planner else {}),
                            **({"compact_state_reads": compact_reads} if self.compact_state else {}),
                            **({"native_quote_hits": native_hits} if self.native_quote_state is not None else {}),
                            **({"terminal_quote_hits": terminal_hits} if self.terminal_counts else {}),
                            **({"native_price_profile": self.native_price.profile_receipt}
                               if self.native_price is not None and self.native_price.profile_receipt is not None else {}),
                            solver="price" if self.price_search else "dp", price_fallback=price_fallback,
                            **shadow,
                            prefix_rows=self.prefix_rows,
                            gain_policy="head_close" if self.head_close_bonus else "m2t",
                            predicted_iter=best.time_receipt if best else None,
                            fallback_reason=fallback_reason, row_target=self.row_target,
                            legal_row_floor=minimum,
                            soft_row_overrun=(max(0, sum(a.rows for a in actions)-self.row_target_for(self.n))
                                              if self.row_target is not None else 0))


class FixedBlockPolicy:
    """Keep the frozen Request and its required payments, without searching budgets."""

    def __init__(self, db, *, rows_only=False):
        self.db = db
        self.rows_only = rows_only

    def choose(self, ready):
        start = perf_counter_ns()
        traces = []
        for live in ready:
            state = live.state
            head = state.ctrl.block(state.head)
            successor = successor_offer(state)
            quote = state.quote_budget if self.rows_only else state.select
            try:
                offer = B
                call = quote(offer)
            except InvalidBudgetVector:
                if successor != "eos_debt":
                    raise
                offer = 2*B
                call = quote(offer)
                tail_debt = {row for row in state.dirty if row >= state.head+B}
                if (not tail_debt or not tail_debt.issubset(call.rows)
                        or call.phase != "paid_eos" or call.sampled):
                    raise RuntimeError("fixed-block control did not settle its required tail debt")
            traces.append(dict(rid=state.spec.request_id, revision=call.revision,
                               M=len(head.masks), U=head.size-len(head.resident), D=len(head.dirty),
                               k=int(successor in {"resident", "spawn"}), successor_offer=successor,
                               paid_spawn_fired=state.spawn_fired, alternatives=None,
                               offer=offer, quoted_rows=len(call.rows), predicted_m2t=None))
        if sum(row["quoted_rows"] for row in traces) > self.db.config["runtime_row_limit"]:
            raise RuntimeError("fixed-block vector exceeds the admitted row limit")
        return traces, dict(preview_ms=elapsed(start), solver_ms=0., coverage=None, prefix_rows=None,
                            predicted_iter=None, fallback_reason=None)


def workload(corpus, checkpoint, seed, cohort="frozen90"):
    from transformers import AutoTokenizer
    from bdlm_serving.evaluation.response_extension import load_tasks

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    if tokenizer.eos_token_id != 156892 or tokenizer.convert_tokens_to_ids("<|mask|>") != 156895:
        raise ValueError("tokenizer no longer matches the registered LLaDA decoder")
    tasks = list(load_tasks(corpus, cohort).values())
    Random(seed).shuffle(tasks)
    prompts = [(task["index"], tuple(tokenizer.apply_chat_template(
        [{"role": "user", "content": task["prompt"]}], tokenize=True, add_generation_prompt=True)))
        for task in tasks]
    return prompts, frozenset(tokenizer.all_special_ids) | {156892, 156895}


def inventory(ready):
    rows = []
    for live in ready:
        state = live.state
        ctrl = state.ctrl
        head = ctrl.block(ctrl.head)
        tail = ctrl.block(ctrl.head+B) if ctrl.head+B in ctrl.early_resident else None
        outstanding = head.size-len(head.masks)
        if tail is not None:
            outstanding += tail.size-len(tail.masks)
        rows.append(dict(rid=state.spec.request_id, committed=len(state.tokens), revision=ctrl.version,
                         head=state.head, debt=len(state.dirty), M=len(head.masks),
                         U=head.size-len(head.resident), D=len(head.dirty), decoded_pending=outstanding))
    return rows


@contextmanager
def observe_gc(enabled):
    if not enabled:
        yield None
        return
    events, starts = [], {}

    def record(phase, info):
        generation = info["generation"]
        now = perf_counter_ns()
        if phase == "start":
            starts[generation] = now
        elif generation in starts:
            start = starts.pop(generation)
            events.append((start, generation, (now-start)/1e6))

    gc.callbacks.append(record)
    try:
        yield events
    finally:
        gc.callbacks.remove(record)


@contextmanager
def compare_gc(defer_gen2, freeze_startup=False):
    """Compare automatic generation-2 collection against deferral to a window boundary."""
    thresholds = gc.get_threshold()
    arm_start = start = perf_counter_ns()
    gc.collect(2)
    receipt = {"pre_window_gc_ms": elapsed(start), "upstream_frozen_objects": gc.get_freeze_count()}
    if freeze_startup:
        start = perf_counter_ns()
        gc.freeze()
        receipt.update(startup_freeze_ms=elapsed(start), startup_frozen_objects=gc.get_freeze_count())
    if defer_gen2:
        gc.set_threshold(thresholds[0], thresholds[1], 2**31-1)
    gc_off = os.environ.get("SCHEDULER_GC_OFF") == "1"
    if gc_off:
        gc.collect(2)
        gc.disable()
    try:
        yield receipt
    finally:
        if gc_off:
            gc.enable()
        gc.set_threshold(*thresholds)
        if freeze_startup:
            # The isolated single-arm process exits after this benchmark. No
            # request created inside the window was moved to the frozen set.
            start = perf_counter_ns()
            gc.unfreeze()
            receipt["startup_unfreeze_ms"] = elapsed(start)
        start = perf_counter_ns()
        receipt["arm_elapsed_before_final_gc_ms"] = (start-arm_start)/1e6
        receipt["post_window_collected"] = gc.collect(2)
        receipt["post_window_gc_ms"] = elapsed(start)
        receipt["arm_elapsed_through_final_gc_ms"] = elapsed(arm_start)


def _configured_moe_forward(forward, configs):
    from tools.mixedq_decoder_grid import with_llada_moe_config

    called = {q: with_llada_moe_config(forward, config) for q, config in configs.items()}

    def tuned(batch):
        rows = batch.input_ids.numel()
        bucket = min(called, key=lambda q: abs(q-rows))
        return called[bucket](forward_batch=batch)

    return tuned


def run_window(runner, config, bind, prompts, special, n, policy, *, inspect_wave=None,
               gc_events=None, batch_frozen_sampling=False, audit_samples=False, warmup_policy=None,
               reuse_committed_residents=False, use_committed_prefix=False, reduce_logit_extrema=False,
               audit_tail_delivery=False, prefill_kv_only=False, prefill_width=16, complete_first_cycle=False,
               steady_windows=1, trace_retention="full",
               reuse_ordered_visibility=False, index_trace_groups=False, audit_request_metadata=False,
               share_joint_reads=False, host_edit_selection=False, reuse_read_ownership=False,
               audit_quotes=False, audit_price=False, batch_kv_leases=False, prefill_backend="sglang_triton",
               compare_menu_reuse=False, profile_projection=False, reuse_projection_prefix=False,
               direct_projection_rows=False, profile_settlement=False, reuse_paid_prefix=False, direct_transport=False,
               reuse_read_prefix=False, profile_decoder_plan=False, ordered_budget=False, reuse_slot_entries=False,
               sampled_vocab_rows=False, profile_vocab_rows=False, use_private_layout=False, batch_uploads=False,
               reuse_prewrite_head=False, prefix_ledger=False, private_device_validation=False,
               reuse_ordinary_choice=False, reuse_joint_choice=False, decoder_moe_configs=None,
               batch_transport_checks=False, time_transport_checks=False, setwise_slot_checks=False,
               profile_prefill=False, delayed_prefill=False, mixed_prefill=False, budget_validator=None,
               paid_block_factory=None, compact_decoder_audit=False, unique_prompt_ownership=False,
               tune_prefill_moe=False, batch_kv_reclaims=False, replay_rounds=(), request_count=None):
    import torch
    from bdlm_serving.runtime.mixedq_llada_v1 import FrozenState
    from bdlm_serving.runtime.mixedq_request import RequestSpec
    from bdlm_serving.runtime.mixedq_request_srt import _Driver
    from bdlm_serving.runtime.mixedq_timing import WaveTiming, capture_host_trace, host_nvtx, mark_host_wave
    from tools.mixedq_tail_attribution import TailDelivery
    from tools.mixedq_timedb_profile import classify

    report = {}
    tuned_forward = (_configured_moe_forward(runner.forward, decoder_moe_configs)
                     if decoder_moe_configs is not None else None)
    driver = _Driver(runner, config, bind, report, schedule_transport=True, backend="flashinfer_fa2",
                     prefill_backend=prefill_backend, audit_kv=False, frozen=True, single_schedule_plan=True,
                     batch_frozen_sampling=batch_frozen_sampling, reuse_committed_residents=reuse_committed_residents,
                     use_committed_prefix=use_committed_prefix, reduce_logit_extrema=reduce_logit_extrema,
                     prefill_kv_only=prefill_kv_only, reuse_ordered_visibility=reuse_ordered_visibility,
                     index_trace_groups=index_trace_groups, share_joint_reads=share_joint_reads,
                     host_edit_selection=host_edit_selection, reuse_read_ownership=reuse_read_ownership,
                     batch_kv_leases=batch_kv_leases, batch_kv_reclaims=batch_kv_reclaims,
                     batch_transport_checks=batch_transport_checks,
                     time_transport_checks=time_transport_checks, setwise_slot_checks=setwise_slot_checks,
                     profile_projection=profile_projection, reuse_projection_prefix=reuse_projection_prefix,
                     direct_projection_rows=direct_projection_rows, profile_settlement=profile_settlement,
                     reuse_paid_prefix=reuse_paid_prefix, direct_transport=direct_transport,
                     reuse_read_prefix=reuse_read_prefix, profile_decoder_plan=profile_decoder_plan,
                     reuse_slot_entries=reuse_slot_entries, use_sampled_logits=sampled_vocab_rows,
                     use_private_layout=use_private_layout, batch_uploads=batch_uploads,
                     prefix_ledger=prefix_ledger, private_device_validation=private_device_validation,
                     host_fa2_metadata=os.environ.get("SCHEDULER_HOST_FA2_METADATA") == "1",
                     packed_decoder_readback=os.environ.get("SCHEDULER_PACKED_DECODER_READBACK") == "1",
                     unique_prompt_ownership=unique_prompt_ownership, decoder_forward=tuned_forward,
                     prefill_forward=tuned_forward if tune_prefill_moe else None)
    prompt_scratch = None
    prompt_scratch_mode = os.environ.get("SCHEDULER_PROMPT_QK_SCRATCH", "0")
    if prompt_scratch_mode not in {"0", "1", "2"}:
        raise ValueError("prompt Q/K scratch must be 0 (off), 1 (output) or 2 (packed input and output)")
    if prompt_scratch_mode != "0":
        from functools import partial

        from bdlm_serving.runtime.mixedq_prompt_scratch import PromptQKNormScratch

        if not prefill_kv_only or not tune_prefill_moe or mixed_prefill or delayed_prefill:
            raise ValueError("Q/K scratch requires standalone eager KV-only prefill with the tuned model")
        started = perf_counter_ns()
        prompt_scratch = PromptQKNormScratch(runner.model, max_rows=512, pack_input=prompt_scratch_mode == "2")
        driver.prefill_forward = partial(prompt_scratch.run, tuned_forward)
        report["prompt_qk_scratch"] = dict(bytes=prompt_scratch.bytes, setup_ms=elapsed(started), max_rows=512,
                                         packed_input=prompt_scratch_mode == "2")
    fa2_reuse = None
    if os.environ.get("SCHEDULER_FA2_WORKSPACE_REUSE") == "1":
        from bdlm_serving.runtime.mixedq_backends import DecoderFA2Workspace

        if (not driver.use_private_layout or not driver.direct_transport or delayed_prefill or mixed_prefill
                or os.environ.get("SCHEDULER_HOST_KV_LEASES") != "1"
                or os.environ.get("SCHEDULER_HOST_FA2_METADATA") == "1"):
            raise ValueError("FA2 workspace reuse requires serial standalone prefill and private Host KV")
        mark = perf_counter_ns()
        fa2_reuse = DecoderFA2Workspace(runner.device)
        fa2_setup_ms = elapsed(mark)
    capacity = driver.available()
    if n > capacity["request_rows"] or n*(max(len(p) for _, p in prompts)+CAP) > capacity["kv_slots"]:
        raise ValueError("FIFO request and KV credit exceeds allocated capacity")
    if n*B > policy.db.config["runtime_row_limit"]:
        raise ValueError("FIFO cannot admit even one full head block per request under the row cap")
    finite = request_count is not None
    record_q64_counts = finite and os.environ.get("SCHEDULER_RECORD_Q64_COUNTS") == "1"
    if finite and (request_count < 2*n or complete_first_cycle or delayed_prefill or mixed_prefill
                   or inspect_wave or replay_rounds or trace_retention != "events"):
        raise ValueError("fixed-count runs require compact traces and standalone dynamic refill")
    queue = enumerate(islice(cycle(prompts), request_count) if finite else cycle(prompts))
    finite_completed = set()
    measured_outputs = {}
    finite_stops = Counter()
    timer = WaveTiming(runner.device, thread_phases=gc_events is not None)
    replay_rounds = frozenset(replay_rounds)
    if replay_rounds:
        if not ordered_budget or mixed_prefill:
            raise ValueError("same-state decoder replay requires ordered grants and standalone prefill")
        from tools.mixedq_budget_replay import replay_decoder_wave, wave_outcome
        replay_timer = WaveTiming(runner.device)
    driver.decoder_timing_selected = compare_menu_reuse or profile_projection
    if profile_prefill:
        driver.prefill_timing = WaveTiming(runner.device)
    defer_last_prompt_check = os.environ.get("SCHEDULER_DEFER_LAST_PROMPT_CHECK") == "1"
    defer_all_prompt_checks = os.environ.get("SCHEDULER_DEFER_ALL_PROMPT_CHECKS") == "1"
    if defer_all_prompt_checks and not (defer_last_prompt_check and unique_prompt_ownership and prefill_kv_only
                                        and steady_windows == 2):
        raise ValueError("inter-group overlap requires deferred validation and unique KV-only prompt ownership")
    driver.packed_prompt_metadata = os.environ.get("SCHEDULER_PACKED_PROMPT_METADATA") == "1"
    driver.packed_prompt_groups = 0
    if driver.packed_prompt_metadata and not (
            prefill_kv_only and unique_prompt_ownership and prefill_backend == "sglang_triton"
            and not delayed_prefill and not mixed_prefill):
        raise ValueError("packed prompt metadata needs separate KV-only Triton prefill with unique ownership")
    joint_prelaunch_ab = os.environ.get("SCHEDULER_JOINT_PRELAUNCH_AB") == "1"
    driver.joint_prelaunch_checks = os.environ.get("SCHEDULER_JOINT_PRELAUNCH_CHECKS") == "1"
    driver.joint_prelaunch_waves = 0
    if (joint_prelaunch_ab or driver.joint_prelaunch_checks) and not (
            joint_prelaunch_ab and defer_last_prompt_check and driver.use_private_layout
            and driver.host_fa2_metadata and not fa2_reuse):
        raise ValueError("joint prelaunch checks require private FA2 host metadata and deferred prompt validation")
    if joint_prelaunch_ab:
        driver.private_device_validation = True
    if driver.audit_read_ownership and not (
            steady_windows == 2 and driver.use_private_layout and driver.reuse_read_ownership
            and not driver.private_device_validation and not mixed_prefill and not replay_rounds):
        raise ValueError("ownership A/B requires two windows on the separate private decoder path")
    packed_upload = os.environ.get("SCHEDULER_PACK_COMPACT_OWNERSHIP")
    if packed_upload is not None and (
            packed_upload not in ("0", "1") or not driver.audit_read_ownership
            or not driver.compact_private_ownership or driver.device_prefix_cache is not None):
        raise ValueError("compact upload A/B requires separate compact ownership without a device prefix cache")
    slot_prefix_ab = os.environ.get("SCHEDULER_PRIVATE_SLOT_PREFIX_AB") == "1"
    if slot_prefix_ab and not (profile_decoder_plan and steady_windows == 2 and driver.use_private_layout
                               and not mixed_prefill and not delayed_prefill and not replay_rounds):
        raise ValueError("slot prefix A/B requires two private layout windows with plan receipts")
    paid_keys_ab = os.environ.get("SCHEDULER_PAID_KEYS_AB") == "1"
    partitioned_paid_keys = os.environ.get("SCHEDULER_PARTITIONED_PAID_KEYS") == "1"
    if paid_keys_ab and not (slot_prefix_ab and reuse_paid_prefix):
        raise ValueError("paid-key A/B requires the combined private decoder path")
    cpu_waves = tuple(map(int, os.environ.get("SCHEDULER_DECODER_CPU_WAVES", "").split()))
    cpu_profiles = {}
    if cpu_waves:
        from bdlm_serving.runtime.mixedq_timing import DecoderCpuProfile

        if (not driver.use_private_layout or mixed_prefill or delayed_prefill or replay_rounds
                or len(set(cpu_waves)) != len(cpu_waves)
                or any(not 0 <= wave < steady_windows*MEASURED for wave in cpu_waves)):
            raise ValueError("decoder CPU probes require distinct measured standalone private decoder waves")
    prompt_trace = None
    allocator_history = os.environ.get("SCHEDULER_PROMPT_ALLOC_HISTORY", "")
    prime_mib = os.environ.get("SCHEDULER_PROMPT_PRIME_SMALL_POOL")
    prime_charged = os.environ.get("SCHEDULER_PROMPT_PRIME_CHARGE") == "1"
    prime_receipt = None
    if prime_charged and (
            prime_mib not in ("0", "4") or n != 256 or steady_windows != 2 or not prefill_kv_only
            or mixed_prefill or delayed_prefill or profile_prefill or allocator_history
            or any(os.environ.get(key) == "1" for key in (
                "SCHEDULER_PROMPT_TRACE", "SCHEDULER_PROMPT_ALLOC_STATS", "SCHEDULER_LAYOUT_PHASES"))):
        raise ValueError("charged small-pool trial requires two uninstrumented 256-request windows")
    if prime_mib is not None:
        from bdlm_serving.runtime.mixedq_timing import PROMPT_SMALL_POOL_PRIME_MIBS, prime_prompt_small_pool

        if not prime_charged and (
                prime_mib not in tuple(map(str, PROMPT_SMALL_POOL_PRIME_MIBS)) or n != 256 or steady_windows != 2
                or os.environ.get("SCHEDULER_PROMPT_ALLOC_STATS") != "1"
                or os.environ.get("SCHEDULER_PROMPT_TRACE") != "1" or allocator_history):
            raise ValueError("small-pool diagnostic needs two traced 256-request windows without allocator stacks")
    if allocator_history and (os.environ.get("SCHEDULER_PROMPT_TRACE") != "1" or n != 256):
        raise ValueError("prompt allocator history requires the 256-request prompt trace")
    if os.environ.get("SCHEDULER_PROMPT_TRACE") == "1":
        if profile_prefill or delayed_prefill or mixed_prefill or not prefill_kv_only:
            raise ValueError("prompt trace requires standalone KV-only prefill without other prefill timing")
        from bdlm_serving.runtime.mixedq_timing import PromptAllocatorHistory, PromptTrace

        profile_waves = tuple(map(int, os.environ.get("SCHEDULER_PROMPT_CALL_WAVES", "").split()))
        if any(not 0 <= wave < steady_windows * MEASURED for wave in profile_waves):
            raise ValueError("prompt call profile waves must fit inside the measured windows")
        history = None
        if allocator_history:
            wave, q = map(int, allocator_history.split(":"))
            if not 0 <= wave < steady_windows * MEASURED or q <= 0 or profile_waves:
                raise ValueError("allocator history requires one measured WAVE:Q and no CPU call profile")
            history = PromptAllocatorHistory(runner.device, wave, q, Path(os.environ["RESULT_DIR"]) /
                                            f"prompt-allocator-wave{wave}-q{q}.json")
        prompt_trace = PromptTrace(
            runner.device, schedstat=os.environ.get("SCHEDULER_PROMPT_SCHEDSTAT") == "1",
            profile_waves=profile_waves, memory_stats=os.environ.get("SCHEDULER_PROMPT_ALLOC_STATS") == "1",
            allocator_history=history)
    nsys_waves = int(os.environ.get("SCHEDULER_NSYS_WAVES", "0"))
    nsys_offset = int(os.environ.get("SCHEDULER_NSYS_OFFSET", "0"))
    if not 0 <= nsys_waves <= MEASURED or nsys_offset < 0 or nsys_offset+nsys_waves > steady_windows*MEASURED:
        raise ValueError("Nsight capture must fit inside the measured waves")
    if defer_last_prompt_check and (profile_prefill or delayed_prefill or mixed_prefill or not prefill_kv_only):
        raise ValueError("deferred prompt validation needs standalone unprofiled KV-only prefill")
    max_prefill_q = runner.server_args.max_prefill_tokens

    def fill(*, wave, defer_first=False, defer_last_check=False):
        admitted = []
        first_forward = len(report["prefill_waves"])
        gap = n-len(driver.live)
        pending, pending_q = [], 0
        deferred = []

        def submit(*, last=False):
            jobs = [(live, tuple(range(live.state.origin)), live.state.origin, 0) for live in pending]
            if defer_first and not deferred:
                driver.reserve_wave(jobs)
                deferred.extend(jobs)
            else:
                defer = defer_last_check and (last or defer_all_prompt_checks)
                driver.pay_prompt_jobs(jobs, defer_prompt_check=defer)
                if defer and not last:
                    if driver.pending_prompt_check is None:
                        raise RuntimeError("deferred inter-group prompt check did not enqueue")
            pending.clear()

        for offset, (index, prompt) in islice(queue, gap):
            prompt_q = len(prompt)
            if prompt_q > max_prefill_q:
                raise ValueError("a FIFO request exceeds the prompt prefill row limit")
            if len(pending) == prefill_width or pending_q+prompt_q > max_prefill_q:
                submit()
                pending_q = 0
            rid = f"fifo-{offset:04d}-task-{index:03d}"
            spec = RequestSpec(rid, prompt, B, CAP)
            pending.append(driver.admit(FrozenState(spec, 156895, (156892,), driver.vocab, observe_spawn=True,
                                                    observe_planning_head=getattr(policy, "batch_planner", False),
                                                    reuse_prewrite_head=reuse_prewrite_head,
                                                    reuse_ordinary_choice=reuse_ordinary_choice,
                                                    reuse_joint_choice=reuse_joint_choice,
                                                    paid_block_factory=paid_block_factory,
                                                    retain_paid_history=trace_retention == "full")))
            admitted.append((rid, prompt_q))
            if offset < quality_size:
                quality_targets[rid] = dict(index=index, decoder_F=0, decoder_Q=0)
                if n < quality_size:
                    quality_admissions.append((rid, prompt_q, wave))
            pending_q += prompt_q
        if pending:
            submit(last=True)
        groups = report["prefill_waves"][first_forward:]
        group_q = [sum(len(r["positions"]) for r in group) for group in groups]
        deferred_q = sum(len(rows) for _, rows, _, _ in deferred)
        if (sum(group_q)+deferred_q != sum(length for _, length in admitted)
                or max((*group_q, deferred_q)) > max_prefill_q
                or any(not 1 <= len(group) <= prefill_width for group in groups)):
            raise RuntimeError("physical prompt prefill differs from the admitted FIFO")
        profile, driver.prefill_samples = driver.prefill_samples, []
        if profile_prefill and [(v["requests"], v["q"]) for v in profile] != [
                (len(group), q) for group, q in zip(groups, group_q, strict=True)]:
            raise RuntimeError("prefill timing differs from physical prompt groups")
        return admitted, group_q, profile, deferred

    rounds, warmup, completed = [], [], []
    sample_steps = [] if audit_samples else None
    tail_delivery = TailDelivery(B, special) if audit_tail_delivery else None
    tail_audit_ms = 0.
    quality_size = len(prompts) if complete_first_cycle else 0
    if complete_first_cycle and len({index for index, _ in prompts}) != quality_size:
        raise ValueError("the registered quality cohort must contain distinct questions")
    quality_targets, quality_results = {}, {}
    quality_admissions = []
    quality_completed_at = quality_completed_ms = None
    followup = Counter()
    audited_quotes = Counter()
    steady = []
    steady_boundary_ns = None
    steady_gc_start = 0
    steady_rounds = steady_windows*MEASURED
    ready_waves = tuple(map(int, os.environ.get("SCHEDULER_PROMPT_READY_WAVES", "").split()))
    ready_probe = None
    if ready_waves:
        from bdlm_serving.runtime.mixedq_timing import PromptReadyProbe

        if not (defer_last_prompt_check and not defer_all_prompt_checks and driver.use_private_layout
                and not driver.audit_private_layout and not driver.private_device_validation
                and not delayed_prefill and not mixed_prefill and not replay_rounds
                and all(0 <= wave < steady_rounds for wave in ready_waves)):
            raise ValueError("prompt readiness probe needs standalone deferred prompt and separate private decoder bind")
        ready_probe = PromptReadyProbe(torch.cuda.Event(), ready_waves)
        driver.prompt_ready_probe = ready_probe
    driver.decoder_pinned_uploads = os.environ.get("SCHEDULER_DECODER_PINNED_UPLOADS") == "1"
    if driver.decoder_pinned_uploads and not (
            ready_probe is not None and driver.direct_transport
            and os.environ.get("SCHEDULER_HOST_KV_LEASES") == "1"):
        raise ValueError("decoder pinned-upload experiment requires private Host KV and the readiness probe")
    window_end = WARMUP+MEASURED
    steady_end = WARMUP+steady_rounds
    steady_counts = Counter()
    initial_decoder_receipts = None
    packed_trace = None
    trace_pack_ms = 0.
    host_kv_leases = os.environ.get("SCHEDULER_HOST_KV_LEASES") == "1"
    if host_kv_leases:
        if replay_rounds or delayed_prefill or mixed_prefill:
            raise ValueError("host KV leases require standalone FIFO without allocator shadow replay")
        driver.begin_host_kv_leases()
    try:
        torch.cuda.reset_peak_memory_stats(runner.device)
        initial_forwards = driver.physical_forwards
        tick = perf_counter_ns()
        fifo_start = tick
        initial, initial_prefill_q, initial_prefill_profile, _ = fill(wave=0)
        if finite and driver.physical_forwards-initial_forwards != len(initial_prefill_q):
            raise RuntimeError("initial physical forwards differ from the prompt ledger")
        timer.stream.synchronize()
        initial_ms = elapsed(tick)
        initial_peak_bytes = torch.cuda.max_memory_allocated(runner.device)
        for i in count():
            if finite and len(finite_completed) == request_count:
                timer.stream.synchronize()
                window_ms = elapsed(fifo_start)
                break
            if nsys_waves and i == WARMUP+nsys_offset:
                trace = capture_host_trace(timer.stream)
                trace.__enter__()
            if nsys_waves and i == WARMUP+nsys_offset+nsys_waves:
                trace.__exit__(None, None, None)
            if not finite and steady_windows > 1 and WARMUP < i <= steady_end and (i-WARMUP) % MEASURED == 0:
                timer.stream.synchronize()
                boundary_ns = perf_counter_ns()
                if gc_events is not None:
                    events = gc_events[steady_gc_start:]
                    steady_counts.update(dict(gen2=sum(generation == 2 for _, generation, _ in events),
                                              gen2_gc_ms=sum(ms for _, generation, ms in events if generation == 2),
                                              inline_gc_ms=sum(ms for _, _, ms in events)))
                    steady_gc_start = len(gc_events)
                retained = (sum(len(live.state.ctrl.records) for live in driver.live)
                            if trace_retention == "full" else 0)
                steady.append(dict(first_round=i-WARMUP-MEASURED, decoder_F=MEASURED,
                                   wall_ms=(boundary_ns-steady_boundary_ns)/1e6,
                                   historical_events_retained=retained, **steady_counts))
                steady_boundary_ns = boundary_ns
                steady_counts.clear()
            if not finite and i == window_end:
                timer.stream.synchronize()
                window_ms = steady[0]["wall_ms"] if steady else elapsed(window_start)
                window_peak_bytes = torch.cuda.max_memory_allocated(runner.device)
                after = inventory(driver.live)
                initial_decoder_receipts = report["decoder_waves"] if audit_request_metadata else None
                report["decoder_waves"] = []
                if trace_retention == "packed":
                    # Preserve the exact 40-wave proof without retaining its Python
                    # object graph in the live serving window. Encoding is charged
                    # to the contiguous steady clock.
                    tick = perf_counter_ns()
                    packed_trace = marshal.dumps((rounds, warmup, sample_steps, initial_decoder_receipts, completed))
                    rounds = warmup = sample_steps = initial_decoder_receipts = completed = None
                    trace_pack_ms = elapsed(tick)
                tail_receipt = tail_delivery.finish(driver.live) if tail_delivery is not None else None
                quality_start = perf_counter_ns()
                quality_remaining = quality_size-len(quality_results)
            following = not finite and i >= window_end
            if not finite and i >= steady_end and len(quality_results) == quality_size:
                break
            if not finite and i == WARMUP:
                if prime_mib is not None and not prime_charged:
                    prime_receipt = prime_prompt_small_pool(runner.device, int(prime_mib))
                torch.cuda.reset_peak_memory_stats(runner.device)
                window_start = perf_counter_ns()
                steady_boundary_ns = window_start
                if prime_charged:
                    prime_receipt = dict(prime_prompt_small_pool(runner.device, int(prime_mib)),
                                         charged_first_window=True)
                    steady_counts["prompt_small_pool_charged_ms"] = prime_receipt["setup_ms"]
                if gc_events is not None:
                    steady_gc_start = len(gc_events)
                before = inventory(driver.live)
            start = perf_counter_ns()
            tracing_prompt = prompt_trace is not None and WARMUP <= i < steady_end
            if tracing_prompt:
                driver.prompt_trace = prompt_trace
                prompt_trace.begin_wave(i-WARMUP)
            if gc_events is not None:
                thread_start, gc_start = thread_time_ns(), len(gc_events)
            prefill_start = perf_counter_ns()
            if ready_probe is not None:
                ready_probe.begin(i-WARMUP)
            original_forwards = driver.physical_forwards
            previous = tuple(driver.live) if delayed_prefill else None
            first_prefill = len(report["prefill_waves"])
            if nsys_waves and WARMUP+nsys_offset <= i < WARMUP+nsys_offset+nsys_waves:
                mark_host_wave(i-WARMUP)
            with host_nvtx("admission_prefill"):
                admitted, prefill_q, prefill_profile, deferred = fill(
                    wave=i+1, defer_first=delayed_prefill,
                    defer_last_check=defer_last_prompt_check and i >= WARMUP)
            prefill_ms = elapsed(prefill_start)
            if ready_probe is not None:
                ready_probe.mark("after_prefill")
            if gc_events is not None:
                prefill_thread_ms = (thread_time_ns()-thread_start)/1e6
            ready = tuple(driver.live) if previous is None else previous
            if delayed_prefill and (not ready or len(ready)+len(admitted) != n):
                raise RuntimeError("delayed admission changed the old decoder roster or lost a request")
            if audit_quotes and i < WARMUP:
                for live in ready:
                    state = live.state
                    offers = OFFERS if successor_offer(state) is not None else OFFERS[:-1]
                    expected = quote_menu(offers, state.quote_budget)
                    head = state.ctrl.block(state.head)
                    got = state.quote_budgets(offers, head=head)
                    if list(got.items()) != list(expected.items()):
                        raise RuntimeError("shared quote menu changed a legal offer, row, or sampler decision")
                    if policy.gain_table is not None:
                        mud = len(head.masks), head.size-len(head.resident), len(head.dirty)
                        for q, call in got.items():
                            if call.sampled:
                                estimate = policy.atlas.estimate(*mud, q)
                                if policy.gain_table.get(*mud, q) != (None if estimate is None else estimate["m2t"]):
                                    raise RuntimeError("materialized M2T estimate differs from the frozen atlas")
                    if policy.quote_usage:
                        split = state.head+B
                        required = head.dirty | (set(range(head.start, head.start+head.size))-head.resident)
                        usage = state.quote_budget_usage(offers, head=head, direct_joint=policy.batch_planner)
                        expected_usage = {
                            q: (len(call.rows), bool(call.sampled), any(r >= split for r in call.rows),
                                settles_head(state, head, call),
                                call.phase != "paid_eos" and not head.masks and required.issubset(call.rows)
                                and all(r >= split for r in call.sampled))
                            for q, call in expected.items()
                        }
                        if list(usage.items()) != list(expected_usage.items()):
                            raise RuntimeError("budget usage differs from materialized frozen menu")
                    audited_quotes.update(call.phase for call in got.values())
                    audited_quotes["states"] += 1
            inputs = [len(live.state.tokens) for live in ready]
            chooser = warmup_policy if i < WARMUP and warmup_policy is not None else policy
            if getattr(policy, "same_state_probe", False):
                chooser.audit_same_state = WARMUP <= i < WARMUP + MEASURED
                if i-WARMUP in replay_rounds:
                    chooser.audit_same_state = "execute"
            choose_start = perf_counter_ns()
            quote_wave = driver.decoder_wave
            if audit_price and i < WARMUP:
                chosen, selection = chooser.choose(ready, audit_price=True,
                                                   audit_row_target=policy.row_target_for(len(ready)))
            elif compare_menu_reuse and i < WARMUP and (chooser is policy or policy.numeric_solver):
                chosen, selection = chooser.choose(ready, audit_menu_reuse=True)
            else:
                chosen, selection = chooser.choose(ready)
            if getattr(policy, "stage_mode", None) is not None or getattr(policy, "numeric_solver", None):
                billed = sum(row["quoted_rows"] for row in chosen)
                floor = selection["legal_row_floor"]
                cap = policy.row_target_for(len(ready))
                limit = cap if policy.stage_mode is not None else max(cap, floor)
                if billed > limit:
                    raise RuntimeError("phase policy exceeded the decoder Q envelope")
            selection["planner_ms"] = elapsed(choose_start)
            if chooser is not policy and chooser.costs is not policy.costs:
                policy.choose(ready)  # Prime the alternate time table without advancing this warmup state.
            elif compare_menu_reuse and chooser is not policy and not policy.numeric_solver:
                policy.choose(ready, audit_menu_reuse=True)
            if inspect_wave is not None:
                inspect_wave(driver, ready, chosen, i-WARMUP, timer)
            pending_q = sum(len(rows) for _, rows, _, _ in deferred)
            run_mixed = bool(deferred and mixed_prefill and i >= WARMUP
                             and pending_q+sum(row["quoted_rows"] for row in chosen) <= max_prefill_q)
            mixed_q = pending_q if run_mixed else 0
            if deferred and not run_mixed:
                prefill_start = perf_counter_ns()
                driver.pay_prompt_jobs(deferred)
                prefill_q.append(pending_q)
                prefill_ms += elapsed(prefill_start)

            replay_results = None
            if i-WARMUP in replay_rounds:
                target = policy.row_target_for(len(ready))
                dp = selection.pop("_dp_vector")
                price = [(row["offer"], row["quoted_rows"]) for row in chosen]
                arms = (("price", price), ("dp", dp))
                if (i-WARMUP) % 2:
                    arms = arms[::-1]
                replay_results = {}
                for tag, rows in arms:
                    offers, actual = zip(*rows, strict=True)
                    if sum(actual) > target:
                        raise RuntimeError("same-state replay exceeds the registered cap")
                    replay_results[tag] = replay_decoder_wave(
                        driver, ready, offers, actual, replay_timer, special, budget_validator)

            def budget_source(wave, _states):
                return BudgetVector(wave, tuple(BudgetGrant(row["rid"], row["revision"], row["offer"])
                                                for row in chosen))

            def ordered_budget_source():
                return OrderedBudgetVector(quote_wave, tuple(map(itemgetter("rid", "revision", "offer"), chosen)))

            driver.decoder_timing = timer
            driver.audit_private_layout = use_private_layout and i < WARMUP
            if cpu_waves and i-WARMUP in cpu_waves:
                driver.decoder_cpu_profile = DecoderCpuProfile()
            audit_ownership_wave = not finite and driver.audit_read_ownership and WARMUP <= i < steady_end
            if audit_ownership_wave:
                driver.decoder_ownership_receipt = None
            if reuse_prewrite_head and i <= WARMUP:
                for live in ready:
                    live.state.audit_prewrite_head = i < WARMUP
            timer.begin()
            record_decoder_trace = not finite and not (compact_decoder_audit and following and tail_delivery is None)
            with fa2_reuse.wave() if fa2_reuse is not None else nullcontext():
                paid = driver.decode(one_wave=True, budget_source=None if ordered_budget else budget_source,
                                     ordered_budget_source=ordered_budget_source if ordered_budget else None,
                                     eligible=previous,
                                     prompt_jobs=deferred if run_mixed else (),
                                     ordered_budget_validator=budget_validator, record_trace=record_decoder_trace)
            timing = timer.finish()
            if ready_probe is not None:
                ready_probe.end()
            if paid_keys_ab and WARMUP <= i < steady_end:
                hits = sum(live.state.used_partitioned_paid_keys for live in ready)
                if bool(hits) != partitioned_paid_keys:
                    raise RuntimeError("paid-key A/B did not exercise the expected comparison")
                steady_counts.update(paid_key_waves=1, partitioned_paid_keys=hits)
            if driver.decoder_cpu_profile is not None:
                cpu_profiles[i-WARMUP] = driver.decoder_cpu_profile.collect(len(ready))
                driver.decoder_cpu_profile = None
            if audit_ownership_wave:
                receipt = driver.decoder_ownership_receipt
                expected = "compact" if driver.compact_private_ownership else "expanded"
                if receipt is None or receipt[:2] != (expected, False) or not 0 < receipt[2] == receipt[3]:
                    raise RuntimeError("ownership A/B did not execute the expected full separate comparison")
                method, _, checked, _ = receipt
                steady_counts[f"ownership_{method}_waves"] += 1
                steady_counts["ownership_checked_rows"] += checked
                typed_prefix = os.environ.get("SCHEDULER_TYPED_KV_PREFIX")
                if typed_prefix is not None:
                    typed_rows = (driver.decoder_plan_profile or {}).get("typed_prefix_rows", 0)
                    if expected != "compact" or not 0 <= typed_rows <= checked or (
                            typed_prefix == "1") != (typed_rows > 0):
                        raise RuntimeError("typed KV prefix did not exercise the registered compact mode")
                    steady_counts.update(typed_prefix_rows=typed_rows, typed_prefix_waves=int(typed_rows > 0))
                if packed_upload is not None:
                    packed = driver.decoder_packed_ownership_upload
                    if packed != (packed_upload == "1"):
                        raise RuntimeError("compact ownership upload did not exercise the configured mode")
                    steady_counts["packed_ownership_upload_waves"] += packed
            if replay_results is not None:
                actual = wave_outcome(ready, inputs, paid, special)
                if any(replay_results["price"][key] != value for key, value in actual.items()):
                    raise RuntimeError(f"price replay changed the real decoder transition at wave {i-WARMUP}")
                selection["same_state"].update(executed=replay_results, price_verified=True)
                print(f"same-state replay wave={i-WARMUP} price={actual['M2T']} "
                      f"dp={replay_results['dp']['M2T']}", flush=True)
            if paid_block_factory is not None:
                states = [live.state for live in ready]
                timing["packed_heads_built"] = sum(s.packed_heads_built for s in states)
                timing["packed_heads_published"] = sum(s._paid_head is not None and len(s._paid_head) == 4
                                                       for s in states)
                if WARMUP <= i < steady_end and os.environ.get("SCHEDULER_NATIVE_PAID_SPAN_AB") == "1":
                    steady_counts.update(native_paid_snapshots=timing["packed_heads_built"],
                                         native_paid_span_snapshots=(timing["packed_heads_built"]
                                             if os.environ.get("SCHEDULER_NATIVE_PAID_SPAN") == "1" else 0),
                                         native_paid_snapshot_waves=1)
            if profile_vocab_rows:
                timing["vocab_projection_rows"] = driver.decoder_vocab_rows
                timing["sampled_vocab_rows"] = driver.decoder_compact_logits
            if reuse_prewrite_head:
                timing["prewrite_head_reused"] = sum(live.state.reused_prewrite_head for live in ready)
            if reuse_ordinary_choice:
                timing["ordinary_choice_reused"] = sum(live.state.reused_ordinary_choice for live in ready)
            if reuse_joint_choice:
                timing["joint_choice_reused"] = sum(live.state.reused_joint_choice for live in ready)
            if profile_projection:
                projection = driver.decoder_projection_profile
                if projection is None or projection["quoted_requests"] != len(ready):
                    raise RuntimeError("projection timing missed selected requests")
                timing["projection_profile"] = projection
            if profile_settlement:
                settlement = driver.decoder_settlement_profile
                if settlement is None or settlement["paid_requests"] != len(ready):
                    raise RuntimeError("settlement timing missed paid requests")
                timing["settlement_profile"] = settlement
                timing["budget_vector_ms"] = driver.decoder_budget_vector_ms
            if profile_decoder_plan:
                details = driver.decoder_plan_profile
                if details is None or details["groups"] < len(ready):
                    raise RuntimeError("decoder plan timing is missing attention groups")
                timing["decoder_plan_profile"] = details
                if slot_prefix_ab and WARMUP <= i < steady_end:
                    prefix_groups = details["prefix_groups"]
                    slots = details["slot_prefix_groups"]
                    if not prefix_groups or slots != (prefix_groups if driver.use_slot_prefix else 0):
                        raise RuntimeError("slot prefix A/B did not exercise the expected layout")
                    steady_counts.update(slot_prefix_waves=1, prefix_groups=prefix_groups, slot_prefix_groups=slots,
                                         compiled_layout_ms=details["compiled_layout_ms"])
                    if os.environ.get("SCHEDULER_LAYOUT_PHASES") == "1":
                        phases = details.get("layout_thread_phases_ns")
                        if phases is None or phases["requests"] != len(ready):
                            raise RuntimeError("layout phase profiling missed the measured roster")
                        steady_counts.update({"layout_thread_ns_" + k: v for k, v in phases.items()
                                              if k != "requests"})
                        steady_counts.update(layout_phase_waves=1, layout_phase_requests=phases["requests"])
                    if "indexed_prefix_reused_slots" in details:
                        steady_counts.update(prefix_alias_index_waves=1,
                                             prefix_alias_reused_slots=details["indexed_prefix_reused_slots"])
                    if driver.split_private_read_prefix:
                        if details.get("split_prefix_groups") != slots or slots <= 0:
                            raise RuntimeError("split read prefix did not cover all slot prefix groups")
                        steady_counts.update(split_prefix_waves=1, split_prefix_groups=slots)
                    if driver.device_prefix_cache is not None:
                        saved, staged, suffix = (details[k] for k in ("reused_rows", "staged_rows", "suffix_rows"))
                        if saved < 0 or saved + staged + suffix != details["ownership_rows"]:
                            raise RuntimeError("device prefix transport does not account for all checked slots")
                        steady_counts.update(device_prefix_waves=1, device_prefix_saved_rows=saved,
                                             device_prefix_staged_rows=staged, device_prefix_suffix_rows=suffix)
            if time_transport_checks:
                checks = driver.transport_field_check_ms
                if checks.keys() != {"schedule", "worker", "ready"}:
                    raise RuntimeError("expected transport checks at each decoder handoff")
                timing["transport_field_check_ms"] = checks
            retired, new_tokens = 0, 0
            finished = []
            for live, old, row, bill in zip(ready, inputs, chosen, paid, strict=True):
                if (row["rid"], row["offer"], row["quoted_rows"]) != (
                        bill["request_id"], bill["requested_q"], bill["actual_q"]):
                    raise RuntimeError("executed request differs from its preview")
                state = live.state
                committed = sum(t not in special for t in state.tokens[old:])
                event = state.last_event
                if getattr(policy, "stage_mode", None) is not None:
                    start_block = bill["block_start"]
                    positions = event["rows"]
                    head_paid = positions[0] < start_block+B
                    tail_paid = positions[-1] >= start_block+B
                    advance, remainder = divmod(state.head-start_block, B)
                    if remainder and not state.done:
                        raise RuntimeError("live request advanced by a partial physical block")
                    if not state.done:
                        live.block_rounds = advance_block_rounds(
                            *live.block_rounds, head_paid=head_paid, tail_paid=tail_paid, promotion=advance)
                m2t = sum(before_id == state.mask_id and after_id != state.mask_id
                          for _, before_id, after_id in event["updates"])
                row.update(actual_rows=bill["actual_q"], m2t=m2t, committed=committed)
                if record_decoder_trace:
                    row.update(tail_q=bill["tail_q"], paid_phase=bill["phase"], retired=event["retired"],
                               block_start=bill["block_start"], visible_k=[g["read_count"] for g in bill["groups"]])
                if tail_delivery is not None:
                    audit_start = perf_counter_ns()
                    tail_delivery.record(i-WARMUP, state, old, row)
                    if i >= WARMUP:
                        tail_audit_ms += elapsed(audit_start)
                if row.get("head_close_bonus") and bill["block_start"] not in event["retired"]:
                    raise RuntimeError("a rewarded head settlement did not retire")
                new_tokens += committed
                retired += len(event["retired"])
                target = quality_targets.get(row["rid"])
                if target is not None:
                    target["decoder_F"] += 1
                    target["decoder_Q"] += bill["actual_q"]
                if state.done:
                    completion = dict(rid=row["rid"], after_round=i-WARMUP, reason=state.stop_reason,
                                      committed=sum(t not in special for t in state.tokens),
                                      output_ids=list(state.tokens))
                    finished.append(completion)
                    if target is not None:
                        quality_results[row["rid"]] = {**target, **completion}
                        if len(quality_results) == quality_size:
                            quality_completed_at = i+1
                            quality_completed_ms = (elapsed(quality_start) if following else 0.)
            driver.live[:] = [live for live in driver.live if not live.released]
            total_prompt_q = sum(prefill_q)+mixed_q
            if tracing_prompt:
                prompt_trace.end_wave(prefill_ms=prefill_ms, wall_ms=elapsed(start),
                                      prefill_q=prefill_q, decoder_q=sum(row["actual_rows"] for row in chosen))
                driver.prompt_trace = None
            if delayed_prefill:
                paid_prompts = [(rc["request_id"], len(rc["positions"]))
                                for group in report["prefill_waves"][first_prefill:] for rc in group]
                if sorted(paid_prompts) != sorted(admitted):
                    raise RuntimeError("every admitted request must pay exactly one full prefill this wave")
                physical_forwards = driver.physical_forwards-original_forwards
                if physical_forwards != 1+len(prefill_q):
                    raise RuntimeError("physical forwards differ from the decoder and standalone prompt ledger")
            if not finite and steady_windows > 1 and WARMUP <= i < steady_end:
                if getattr(policy, "stage_mode", None) is not None or getattr(policy, "numeric_solver", None):
                    steady_counts["cap_excess_waves"] += int(billed > policy.row_target_for(len(ready)))
                    steady_counts["max_decoder_Q"] = max(steady_counts["max_decoder_Q"], billed)
                    steady_counts["cap_excess_Q"] += max(0, billed-policy.row_target_for(len(ready)))
                if getattr(policy, "numeric_solver", None):
                    steady_counts["solver_ms"] += selection["solver_ms"]
                    steady_counts["planner_ms"] += selection["planner_ms"]
                    steady_counts["solver_mode_mismatches"] += int(
                        selection["solver"] != policy.numeric_solver or selection["numeric_wave_fallback"])
                    prediction = selection["predicted_iter"]
                    if prediction is not None:
                        gain = sum(row["predicted_m2t"] for row in chosen)
                        steady_counts["predicted_M2T"] += gain
                        steady_counts["predicted_iter_ms"] += prediction["time_ms"]
                if getattr(policy, "stage_mode", None) is not None:
                    for row in chosen:
                        stage = row["request_stage"]
                        steady_counts[f"stage_{stage}_requests"] += 1
                        steady_counts[f"stage_{stage}_Q"] += row["actual_rows"]
                        steady_counts[f"stage_{stage}_M2T"] += row["m2t"]
                        steady_counts[f"stage_{stage}_preferred_selected"] += row["stage_bonus"]
                steady_counts.update(dict(
                    committed=new_tokens, M2T=sum(row["m2t"] for row in chosen),
                    actual_Q=sum(row["actual_rows"] for row in chosen), prefill_Q=total_prompt_q,
                    prefill_F=len(prefill_q), request_rounds=len(ready),
                    underfilled=bool(len(ready) < n), completed=len(finished),
                    forward_cuda_ms=timing["forward_cuda_ms"],
                    budget_total_ms=selection["planner_ms"]+timing["budget_vector_ms"],
                    fallback_rounds=bool(selection["fallback_reason"])))
                if os.environ.get("SCHEDULER_HOST_KV_CLEAR_AB") == "1":
                    lengths = [len(live.slots) for live in ready if live.state.done]
                    if len(lengths) != len(finished) or any(not length for length in lengths):
                        raise RuntimeError("retirement does not match the cleared request rows")
                    slots = sum(lengths)
                    if driver.batch_host_kv_clear:
                        if driver.decoder_reclaim_clear != (len(lengths), slots, int(bool(slots))):
                            raise RuntimeError("batched request clears did not cover the retired requests")
                        steady_counts["batch_clear_waves"] += int(bool(slots))
                    steady_counts.update(reclaim_cleared_slots=slots,
                                         reclaim_clear_launches=(int(bool(slots)) if driver.batch_host_kv_clear
                                                                 else len(lengths)))
                if defer_all_prompt_checks:
                    steady_counts["intergroup_checks_deferred"] += max(0, len(prefill_q)-1)
                if "numeric_wave_fallback" in selection:
                    steady_counts["numeric_fallback_rounds"] += selection["numeric_wave_fallback"]
                if os.environ.get("SCHEDULER_SET_ACTIVE_VISIBILITY") == "1":
                    hits = sum(live.state.used_set_active_visibility for live in ready)
                    if not hits:
                        raise RuntimeError("active visibility A/B did not exercise the candidate")
                    steady_counts.update(set_active_visibility_waves=1, set_active_visibility_requests=hits)
                if profile_settlement:
                    steady_counts.update(detailed_decoder_waves=int(record_decoder_trace),
                                         decoder_bookkeeping_ms=settlement["bookkeeping_ms"],
                                         decoder_ledger_audit_ms=settlement["ledger_audit_ms"],
                                         decoder_sample_commit_ms=timing["phase_wall_ms"]["sample_and_commit"],
                                         decoder_layout_ms=timing["phase_wall_ms"]["receipt_and_validation_plan"],
                                         decoder_bind_ms=timing["phase_wall_ms"]["worker_and_bind"],
                                         standalone_prefill_wall_ms=prefill_ms)
                    if profile_prefill:
                        steady_counts["prefill_bind_ms"] += sum(
                            entry["phase_wall_ms"]["worker_and_bind"] for entry in prefill_profile)
                        steady_counts["prefill_forward_cuda_ms"] += sum(
                            entry["forward_cuda_ms"] for entry in prefill_profile)
            if finite:
                remaining = request_count-len(finite_completed)
                if len(ready) != min(n, remaining):
                    raise RuntimeError("fixed FIFO did not fill its available request rows")
                if driver.physical_forwards-original_forwards != 1+len(prefill_q):
                    raise RuntimeError("finite FIFO physical forwards differ from the decoder and prefill ledger")
                receipt = dict(round=i+1, n_actual=len(ready), remaining_at_start=remaining,
                               actual_Q=sum(r["actual_rows"] for r in chosen),
                               M2T=sum(r["m2t"] for r in chosen), committed=new_tokens,
                               prefill_F=len(prefill_q)+(len(initial_prefill_q) if i == 0 else 0),
                               prefill_Q=total_prompt_q+(sum(initial_prefill_q) if i == 0 else 0),
                               forward_cuda_ms=timing["forward_cuda_ms"], prefill_ms=prefill_ms,
                               completed=len(finished), fallback=selection["fallback_reason"])
                if record_q64_counts:
                    receipt["q64_selected_requests"] = sum(row["offer"] == 64 for row in chosen)
                    receipt["q64_physical_requests"] = sum(row["actual_rows"] == 64 for row in chosen)
                rounds.append(receipt)
                for request in finished:
                    rid = request["rid"]
                    if rid in finite_completed:
                        raise RuntimeError("fixed FIFO returned the same request twice")
                    finite_completed.add(rid)
                    finite_stops[request["reason"]] += 1
                    measured_outputs[rid] = (request["reason"], request["output_ids"])
                    driver.report["requests"].pop(rid)
                driver.report["prefill_waves"].clear()
                driver.report["decoder_waves"].clear()
                continue
            if following:
                followup["decoder_F"] += 1
                followup["prefill_Q"] += total_prompt_q
                if delayed_prefill:
                    followup["standalone_prefill_F"] += len(prefill_q)
                    followup["mixed_F"] += run_mixed
                followup["fallback_rounds"] += selection["fallback_reason"] is not None
                driver.report["prefill_waves"].clear()
                driver.report["decoder_waves"].clear()
                for request in finished:
                    driver.report["requests"].pop(request["rid"])
                if complete_first_cycle and (followup["decoder_F"] % 16 == 0 or quality_completed_at == i+1):
                    print(f"quality: {len(quality_results)}/{quality_size} "
                          f"registered requests after {i+1} waves", flush=True)
                continue
            completed.extend(finished)
            wall = elapsed(start)
            if sample_steps is not None:
                sample_steps.append([(live.state.spec.request_id, live.state.last_event["updates"],
                                      live.state.spawn_fired) for live in ready])
            observed = classify({b["phase"] for b in paid}, 0, bool(retired or finished),
                                any(b["tail_q"] for b in paid))
            saved = dict(round=i-WARMUP, n_actual=len(ready), decoder_F=1, prefill_ms=prefill_ms,
                         prefill_F=len(prefill_q), prefill_Q=total_prompt_q, prefill_group_q=prefill_q,
                         actual_Q=sum(row["actual_rows"] for row in chosen), committed=new_tokens,
                         M2T=sum(row["m2t"] for row in chosen), admitted=admitted, completed=len(finished),
                         wall_ms=wall, observed_phase=observed, requests=chosen, **selection, **timing)
            if delayed_prefill:
                saved.update(mixed_prefill_q=mixed_q, mixed_F=int(run_mixed),
                             physical_F=physical_forwards,
                             split_row_limit=bool(deferred and mixed_prefill and i >= WARMUP and not run_mixed))
            if profile_prefill:
                saved["prefill_profile"] = prefill_profile
            if gc_events is not None:
                saved.update(thread_wall_components=dict(prefill_thread_ms=prefill_thread_ms,
                             wave_thread_ms=(thread_time_ns()-thread_start)/1e6),
                             planner_offset_ms=(choose_start-start)/1e6,
                             gc_events_ms=[[(started-start)/1e6, generation, duration]
                                           for started,generation,duration in gc_events[gc_start:]])
            (warmup if i < WARMUP else rounds).append(saved)
        if complete_first_cycle:
            timer.stream.synchronize()
            followup_ms = elapsed(quality_start)
    finally:
        for live in driver.live:
            driver.release(live)
        torch.cuda.synchronize(runner.device)
        if host_kv_leases:
            driver.finish_host_kv_leases()
        if driver.available() != capacity:
            raise RuntimeError("continuous FIFO leaked SGLang request or KV slots")

    if finite:
        expected = {f"fifo-{i:04d}-task-{prompts[i % len(prompts)][0]:03d}" for i in range(request_count)}
        if finite_completed != expected or driver.live:
            raise RuntimeError("fixed FIFO completed a different request roster")
        tokens = sum(r["committed"] for r in rounds)
        m2t = sum(r["M2T"] for r in rounds)
        return rounds, dict(
            status="complete", n_target=n, request_count=request_count, decoder_F=len(rounds),
            wall_ms=window_ms, requests_per_s=request_count/(window_ms/1000),
            committed=tokens, committed_tps=tokens/(window_ms/1000),
            M2T=m2t, tpf=m2t/len(rounds), actual_Q=sum(r["actual_Q"] for r in rounds),
            prefill_F=sum(r["prefill_F"] for r in rounds),
            prompt_Q=sum(r["prefill_Q"] for r in rounds), stop_reasons=dict(finite_stops),
            output_sha256=fingerprint(measured_outputs),
            output_per_request={rid: fingerprint(x) for rid, x in measured_outputs.items()},
            forward_cuda_ms=sum(r["forward_cuda_ms"] for r in rounds),
            prefill_ms=sum(r["prefill_ms"] for r in rounds), initial_ms=initial_ms,
            active_hist=dict(Counter(r["n_actual"] for r in rounds)),
            occupancy_when_work_remains=dict(Counter(r["n_actual"] for r in rounds if r["remaining_at_start"] >= n)),
            fallback_waves=sum(r["fallback"] is not None for r in rounds), allocator_restored=True)

    trace_unpack_ms = 0.
    if prompt_scratch is not None:
        if prompt_scratch.calls == 0 or (prompt_scratch_mode == "2" and not prompt_scratch.packed_copies):
            raise RuntimeError("prompt Q/K scratch was never used")
        report["prompt_qk_scratch"].update(eligible_groups=prompt_scratch.eligible_groups,
                                            norm_calls=prompt_scratch.calls, packed_copies=prompt_scratch.packed_copies)
    if packed_trace is not None:
        tick = perf_counter_ns()
        rounds, warmup, sample_steps, initial_decoder_receipts, completed = marshal.loads(packed_trace)
        trace_unpack_ms = elapsed(tick)
    committed = sum(r["committed"] for r in rounds)
    decoder_metadata_hash = fingerprint(initial_decoder_receipts) if initial_decoder_receipts is not None else None
    if driver.packed_prompt_metadata and not driver.packed_prompt_groups:
        raise RuntimeError("packed prompt metadata was not exercised")
    if driver.audit_read_ownership and (
            len(steady) != 2 or any(w.get("ownership_expanded_waves", 0) + w.get("ownership_compact_waves", 0)
                                    != MEASURED for w in steady)):
        raise RuntimeError("ownership A/B has incomplete measured comparison coverage")
    if slot_prefix_ab and (len(steady) != 2 or any(w.get("slot_prefix_waves") != MEASURED for w in steady)):
        raise RuntimeError("slot prefix A/B has incomplete measured coverage")
    if paid_keys_ab and any(w.get("paid_key_waves") != MEASURED for w in steady):
        raise RuntimeError("paid-key A/B has incomplete measured coverage")
    if set(cpu_profiles) != set(cpu_waves):
        raise RuntimeError("decoder CPU probe did not capture every requested wave")
    return rounds, dict(status="complete", n_target=n, decoder_F=len(rounds), wall_ms=window_ms,
                        committed=committed, committed_tps=committed/(window_ms/1000),
                        M2T=sum(r["M2T"] for r in rounds), actual_Q=sum(r["actual_Q"] for r in rounds),
                        forward_cuda_ms=sum(r["forward_cuda_ms"] for r in rounds),
                        preview_ms=sum(r["preview_ms"] for r in rounds), solver_ms=sum(r["solver_ms"] for r in rounds),
                        planner_ms=sum(r["planner_ms"] for r in rounds),
                        **({"quote_audit": dict(audited_quotes)} if audit_quotes else {}),
                        **({"quote_ms": sum(r["quote_ms"] for r in rounds)}
                           if audit_quotes and all("quote_ms" in r for r in rounds) else {}),
                        active_hist=dict(Counter(r["n_actual"] for r in rounds)),
                        timing_status=dict(Counter(r["predicted_iter"]["status"] if r["predicted_iter"]
                                                  else "fallback" if r["fallback_reason"]
                                                  else "not_applicable" for r in rounds)),
                        prefill_F=sum(r["prefill_F"] for r in rounds), prefill_Q=sum(r["prefill_Q"] for r in rounds),
                        warmup=warmup, initial_prefill=dict(admitted=initial, wall_ms=initial_ms,
                                                           group_q=initial_prefill_q, peak_allocated_bytes=initial_peak_bytes,
                                                           **({"profile": initial_prefill_profile} if profile_prefill else {})),
                        window_peak_allocated_bytes=window_peak_bytes,
                        inventory_before=before, inventory_after=after, completed=completed,
                        sample_steps_sha256=fingerprint(sample_steps) if audit_samples else None,
                        warmup_sample_steps_sha256=fingerprint(sample_steps[:WARMUP]) if audit_samples else None,
                        **({"decoder_metadata_sha256": decoder_metadata_hash}
                           if audit_request_metadata else {}),
                        **({"tail_delivery": tail_receipt, "tail_audit_ms": tail_audit_ms}
                           if tail_receipt is not None else {}),
                        **({"steady_windows": steady,
                            "trace_retention": dict(mode=trace_retention, pack_ms=trace_pack_ms,
                                                    unpack_ms=trace_unpack_ms, packed_bytes=len(packed_trace or b""))}
                           if steady_windows > 1 else {}),
                        **({"prompt_trace": prompt_trace.collect(steady_rounds)}
                           if prompt_trace is not None else {}),
                        **({"prompt_small_pool_prime": prime_receipt} if prime_receipt is not None else {}),
                        **({"prompt_ready_probe": ready_probe.samples} if ready_probe is not None else {}),
                        **({"decoder_cpu_profile": cpu_profiles} if cpu_waves else {}),
                        **({"joint_prelaunch_checks": driver.joint_prelaunch_waves}
                           if driver.joint_prelaunch_checks else {}),
                        **({"async_joint_prelaunch_checks": driver.async_joint_prelaunch_waves}
                           if driver.async_joint_prelaunch else {}),
                        **({"packed_prompt_groups": driver.packed_prompt_groups}
                           if driver.packed_prompt_metadata else {}),
                        **({"joint_prelaunch_ab": True} if joint_prelaunch_ab else {}),
                        **({"fa2_workspace_reuse": dict(waves=fa2_reuse.generation, setup_ms=fa2_setup_ms)}
                           if fa2_reuse is not None else {}),
                        **({"prompt_qk_scratch": report["prompt_qk_scratch"]}
                           if prompt_scratch is not None else {}),
                        **({"quality": dict(requests=list(quality_results.values()), followup=dict(followup),
                                             **({"fifo_admissions": quality_admissions} if quality_admissions else {}),
                                             followup_ms=followup_ms, remaining_at_window_end=quality_remaining,
                                             quality_completed_at_wave=quality_completed_at,
                                             quality_completed_ms_after_first_window=quality_completed_ms)}
                           if complete_first_cycle else {}),
                        **({"defer_all_prompt_checks": True} if defer_all_prompt_checks else {}),
                        allocator_restored=True, phase_support="timed prospectively; retirements observed after forward")


def dump(path, data):
    with path.open("x") as output:
        json.dump(data, output, ensure_ascii=False, allow_nan=False)
        output.write("\n")


def main():
    from tools import mixedq_llada_runner as srt

    parser = ArgumentParser(description=__doc__)
    for flag in ("checkpoint", "checkout", "corpus", "atlas", "timedb", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--atlas-index-sha256", default=ATLAS_SHA,
                        help="sha256 of the 180-question index that produced --atlas")
    parser.add_argument("--count", type=int, choices=COUNTS, required=True)
    parser.add_argument("--llada-profile", choices=("llada20", "llada21"), default="llada21")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--cohort", choices=("frozen90", "extension90"), default="frozen90")
    parser.add_argument("--phase-replay", type=Path,
                        help="reproduce a sealed FIFO run and time isolated waves; excludes any probe time from output")
    parser.add_argument("--phase-probe-manifest", type=Path,
                        help="profile only registered closing anchors from the sealed FIFO")
    parser.add_argument("--probe-rounds", nargs="+", type=int, default=(),
                        help="run detailed timing on up to four waves without building a TimeDB")
    parser.add_argument("--probe-other-h800", action="store_true",
                        help="allow a detailed replay or a controlled row sweep using the source H800 TimeDB")
    parser.add_argument("--defer-probe-gen2", action="store_true",
                        help="collect generation 2 between candidate sweeps, outside replay timing")
    parser.add_argument("--closing-timedb", type=Path,
                        help="use a separate validated candidate table for closing actions in this pilot")
    parser.add_argument("--prior-closing-timedb", type=Path,
                        help="compare this prior closing table to --closing-timedb from the same warmup states")
    parser.add_argument("--paired-closing", action="store_true",
                        help="run base/candidate/candidate/base in one loaded model process")
    parser.add_argument("--closing-prefix-cost", type=Path,
                        help="bounded prefix correction calibrated for the closing TimeDB")
    parser.add_argument("--profile-host", action="store_true",
                        help="sample main-thread CPU time and garbage-collection intervals")
    parser.add_argument("--paired-gc", action="store_true",
                        help="compare normal GC against deferring generation-2 GC to the window boundary")
    parser.add_argument("--paired-fixed-block", action="store_true",
                        help="alternate fixed B and dynamic budgets with the same runner and GC boundaries")
    parser.add_argument("--paired-preview", action="store_true",
                        help="compare full candidate projections against deferred materialization")
    parser.add_argument("--paired-light-fixed", action="store_true",
                        help="compare fixed B and dynamic budgets using row-only previews in both arms")
    parser.add_argument("--paired-sampling", action="store_true",
                        help="compare request-local vs batched frozen sampling with identical dynamic budgets")
    parser.add_argument("--paired-solver", action="store_true",
                        help="compare exact DP over full-width vs bounded row coordinates")
    parser.add_argument("--paired-resident-metadata", action="store_true",
                        help="compare rebuilding vs reusing clean committed KV descriptors")
    parser.add_argument("--paired-committed-prefix", action="store_true",
                        help="compare reuse of slot objects vs a validated contiguous prefix")
    parser.add_argument("--paired-logit-check", action="store_true",
                        help="compare elementwise vs extrema finiteness checks with the same decoder budget policy")
    parser.add_argument("--paired-head-close", action="store_true",
                        help="compare raw M2T to a one-token soft reward for definite head settlement")
    parser.add_argument("--use-logit-extrema", action="store_true",
                        help="check the full decoder logits tensor via the verified fused extrema reduction")
    parser.add_argument("--audit-tail-delivery", action="store_true",
                        help="track whether real successor-block M2T positions are delivered")
    parser.add_argument("--paired-prefill-kv", action="store_true",
                        help="compare prompt prefill with full logits against the same KV path without logits")
    parser.add_argument("--paired-prefill-width", nargs="*", type=int, choices=PREFILL_WIDTHS,
                        help="compare two KV-only prompt prefill request caps (default pair: 16 and 32)")
    parser.add_argument("--profile-prefill", action="store_true",
                        help="record prefill model CUDA event time plus slot, binding and accounting stages")
    parser.add_argument("--paired-prefill-attention", choices=("sgl_fa3", "flashinfer_fa2"),
                        help="compare KV-only Triton prefill against the selected backend with unchanged FA2 decode")
    parser.add_argument("--mixed-prefill-probe-rounds", nargs="+", type=int,
                        help="replay fixed prompt and old decoder groups from selected live FIFO waves")
    parser.add_argument("--trace-mixed-layers", type=int, choices=range(1, 7),
                        help="compare native model boundaries in the first N layers of mixed-prefill probes")
    parser.add_argument("--paired-live-prefill", action="store_true",
                        help="compare separate and mixed forwards with next-wave decode for new arrivals")
    parser.add_argument("--complete-first-cycle", action="store_true",
                        help="complete the first registered cycle after 32 rounds for the width or single-target Q comparison")
    parser.add_argument("--paired-request-metadata", action="store_true",
                        help="compare ordered KV, group indexing, and joint-read reuse independently")
    parser.add_argument("--paired-host-edits", action="store_true",
                        help="compare CPU tensor and scalar edit selection with the same batched scores")
    parser.add_argument("--paired-read-ownership", action="store_true",
                        help="compare shared and separately built decoder read ownership operands")
    parser.add_argument("--paired-quote-menu", action="store_true",
                        help="compare separate frozen quotes against one revision-local shared menu")
    parser.add_argument("--paired-quote-usage", action="store_true",
                        help="compare materialized and count-only quotes with the same price scheduler")
    parser.add_argument("--paired-menu-reuse", action="store_true",
                        help="compare recomputing and reusing ordinary count-only menus")
    parser.add_argument("--paired-projection-prefix", action="store_true",
                        help="measure selected-row projection with full or prefix-reused visibility")
    parser.add_argument("--paired-projection-rows", action="store_true",
                        help="compare controller preview with direct ordinary selected-row calculation")
    parser.add_argument("--paired-paid-prefix", action="store_true",
                        help="reuse validated prefix visibility during paid controller settlement")
    parser.add_argument("--paired-direct-transport", action="store_true",
                        help="compare native handoffs with the inline decoder ForwardBatch")
    parser.add_argument("--paired-read-prefix", action="store_true",
                        help="compare full and suffix-only read map checks with an identical validated prefix")
    parser.add_argument("--paired-batch-planner", action="store_true",
                        help="compare choice latency with reused retirement state and batched price inputs")
    parser.add_argument("--paired-native-planner", type=Path, metavar="LIBRARY",
                        help="compare NumPy with native price search on the same live request states")
    parser.add_argument("--paired-counted-menu", type=Path, metavar="LIBRARY",
                        help="compare ordinary and count-state menu reuse with the same native price search")
    parser.add_argument("--paired-gain-table", type=Path, metavar="TABLE",
                        help="compare online and materialized M2T gains using native price and counted menus")
    parser.add_argument("--paired-ordered-budget", action="store_true",
                        help="isolate roster-order budget checks with the frozen M2T gain table")
    parser.add_argument("--paired-compact-state", action="store_true",
                        help="isolate compact menu inputs with ordered budgeting")
    parser.add_argument("--paired-slot-entries", action="store_true",
                        help="isolate immutable KV descriptor reuse on the direct decoder")
    parser.add_argument("--paired-combined-plan", action="store_true",
                        help="test compact state and KV descriptor reuse together")
    parser.add_argument("--paired-sampled-logits", action="store_true",
                        help="compare vocabulary projection on all physical rows or sampled rows only")
    parser.add_argument("--sampled-vocab-rows", action="store_true",
                        help="project and sample only the rows required by the decoder")
    parser.add_argument("--paired-private-layout", action="store_true",
                        help="compare general receipts with a shared compiled frozen decoder layout")
    parser.add_argument("--paired-batch-uploads", action="store_true",
                        help="compare individual and batched GPU transfers of decoder batch columns")
    parser.add_argument("--paired-prewrite-head", action="store_true",
                        help="reuse the current frozen head only before its paid projection")
    parser.add_argument("--paired-prefix-ledger", action="store_true",
                        help="compare full token-ledger scans with a bounded suffix scan")
    parser.add_argument("--paired-device-ownership", action="store_true",
                        help="combine GPU layout checks and validate each private read slot once")
    parser.add_argument("--paired-grouped-price", action="store_true",
                        help="compare per-request and shared evaluation of identical price menus")
    parser.add_argument("--paired-native-quotes", type=Path, metavar="EXTENSION",
                        help="read revision-local ordinary cache hits in one native call")
    parser.add_argument("--native-live-quotes", type=Path, metavar="EXTENSION",
                        help="extend native cache hits to ordinary live-only and closing heads")
    parser.add_argument("--native-numeric-menus", type=Path, metavar="EXTENSION",
                        help="quote ordinary requests directly into native price records")
    parser.add_argument("--numeric-menu-columns", action="store_true",
                        help="reuse state columns and emit only the winning budget fields")
    parser.add_argument("--profile-numeric-quotes", action="store_true",
                        help="split native and controller quote timing by fallback cause")
    parser.add_argument("--profile-numeric-price", action="store_true",
                        help="split the numeric price solver's search, aggregation and ranking time")
    parser.add_argument("--numeric-joint-menu", action="store_true",
                        help="reuse native counts when the frozen controller supplies a joint quote")
    parser.add_argument("--numeric-eos-menu", action="store_true",
                        help="fill mandatory EOS payment offers in the numeric batch")
    parser.add_argument("--batched-quote", action="store_true",
                        help="quote successor eligibility in the native batch and reuse price workspace")
    parser.add_argument("--bracket-price", action="store_true",
                        help="profile a smaller price grid with the same cap bisection and repair")
    parser.add_argument("--native-budget-validator", action="store_true",
                        help="validate the frozen request roster and winning grants in one native call")
    parser.add_argument("--packed-paid-head", action="store_true",
                        help="build and reuse the native row-state snapshot during paid head settlement")
    parser.add_argument("--paired-ordinary-choice", action="store_true",
                        help="reuse the ordinary selected rows at payment, keeping frozen EOS and settlement")
    parser.add_argument("--paired-terminal-debt-counts", action="store_true",
                        help="quote the mandatory EOS payment from dirty counts")
    parser.add_argument("--paired-joint-choice", action="store_true",
                        help="reuse the dense-joint choice in both blocks, keeping paid one-shot resampling")
    parser.add_argument("--paired-unique-price-vectors", action="store_true",
                        help="measure deduplication of identical native price-search candidates")
    parser.add_argument("--paired-decoder-moe-config", type=Path,
                        help="compare default experts with an explicit decoder-only tiling table")
    parser.add_argument("--steady-windows", type=int, default=1,
                        help="measure consecutive 32-wave blocks with normal GC in the MoE quality comparison")
    parser.add_argument("--fixed-request-count", type=int,
                        help="warm the model separately, then measure a finite FIFO through completion")
    parser.add_argument("--fixed-warmup-requests", type=int,
                        help="warmup requests before a fixed FIFO (default max(256, 2*BS))")
    parser.add_argument("--reverse-quality-order", action="store_true",
                        help="run the tuned arm before the default arm in the MoE quality comparison")
    parser.add_argument("--decoder-moe-arm", choices=DECODER_MOE_ORDER[:2],
                        help="run an isolated single arm of the sustained MoE comparison")
    parser.add_argument("--freeze-startup-gc", action="store_true",
                        help="freeze preexisting process objects before an isolated single-arm benchmark")
    parser.add_argument("--trace-retention", choices=("full", "events", "packed"), default="full",
                        help="bound paid history or also compact the first-window trace in an isolated steady run")
    parser.add_argument("--compact-decoder-audit", action="store_true",
                        help="index traced groups and emit compact paid receipts after the first window")
    parser.add_argument("--batch-kv-reclaims", action="store_true",
                        help="group finished decoder KV frees without batching allocation")
    parser.add_argument("--unique-prompt-ownership", action="store_true",
                        help="check standalone full-prompt slots once instead of per attention group")
    parser.add_argument("--tune-prefill-moe", action="store_true",
                        help="use the registered row-count MoE tuning table in standalone KV-only prefill")
    parser.add_argument("--use-shared-quote-menu", action="store_true",
                        help="use revision-local rows-only menus for normal dynamic budget selection")
    parser.add_argument("--paired-price-solver", action="store_true",
                        help="compare fast price search and exact DP on the same FIFO and startup states")
    parser.add_argument("--price-row-target", type=int,
                        help="use a common physical row target in a paired price or priced runtime comparison")
    parser.add_argument("--stage-bias", choices=STAGE_ARMS,
                        help="compare phase preferences inside the same decoder Q envelope")
    parser.add_argument("--numeric-solver", choices=("price", "greedy", "dp"),
                        help="compare solvers with the same native candidate quotes")
    parser.add_argument("--same-state-probe", action="store_true",
                        help="compare shadow solvers on the first measured price window (diagnostic time only)")
    parser.add_argument("--same-state-replay-rounds", type=int, choices=range(MEASURED), nargs="+", default=(),
                        help="also execute price and DP from the same state for selected diagnostic rounds")
    parser.add_argument("--use-price-solver", action="store_true",
                        help="use resource-price search with exact DP fallback for dynamic budgets")
    parser.add_argument("--paired-kv-leases", action="store_true",
                        help="compare per-request and wave-batched native KV allocation and reclamation")
    parser.add_argument("--paired-transport-checks", action="store_true",
                        help="compare individual and batched decoder transport field checks")
    parser.add_argument("--paired-slot-checks", action="store_true",
                        help="compare full slot-map validation and setwise validation of private decoder receipts")
    parser.add_argument("--use-read-ownership", action="store_true",
                        help="reuse checked read ownership operands in every arm")
    parser.add_argument("--use-host-edits", action="store_true",
                        help="use scalar edit selection with batched scores in every arm")
    parser.add_argument("--paired-early-spawn", action="store_true",
                        help="defer an optional first Q64 offer when the current head still has more than B/4 MASKs")
    parser.add_argument("--early-spawn-row-target", type=int,
                        help="apply the same decoder row target to both early-spawn comparison arms")
    parser.add_argument("--use-prefill-kv-only", action="store_true",
                        help="use the validated prompt prefill that writes KV without vocabulary projection")
    parser.add_argument("--batch-frozen-sampling", action="store_true",
                        help="use the batched frozen sampler throughout a window or phase replay")
    parser.add_argument("--use-committed-prefix", action="store_true",
                        help="use validated contiguous KV metadata throughout a window or phase replay")
    parser.add_argument("--use-setwise-slot-checks", action="store_true",
                        help="use setwise decoder slot validation in every arm")
    parser.add_argument("--row-cap-sweep", nargs="+", type=int,
                        help="measure soft actual-Q targets against two uncapped windows with identical warmup")
    args = parser.parse_args()
    projection_comparison = args.paired_projection_prefix or args.paired_projection_rows
    price_library = args.paired_native_planner or args.paired_counted_menu
    if args.paired_gain_table and not args.paired_counted_menu:
        parser.error("gain-table comparison requires --paired-counted-menu LIBRARY")
    stable_gain_table = (args.paired_ordered_budget or args.paired_compact_state or args.paired_slot_entries
                         or args.paired_combined_plan or args.paired_sampled_logits or args.paired_private_layout
                         or args.paired_batch_uploads or args.paired_prewrite_head or args.paired_prefix_ledger
                         or args.paired_device_ownership or args.paired_grouped_price or args.paired_native_quotes
                         or args.paired_ordinary_choice or args.paired_terminal_debt_counts or args.paired_joint_choice
                         or args.paired_unique_price_vectors or args.paired_decoder_moe_config is not None)
    if stable_gain_table and not args.paired_gain_table:
        parser.error("the selected planner comparison requires --paired-gain-table TABLE")
    plan_comparison = args.paired_read_prefix or args.paired_batch_planner or bool(price_library)
    settlement_comparison = args.paired_paid_prefix or args.paired_direct_transport or plan_comparison
    if args.trace_mixed_layers and not args.mixed_prefill_probe_rounds:
        parser.error("mixed layer tracing requires the fixed-state probe")
    width_order = ()
    if args.paired_prefill_width is not None:
        widths = tuple(args.paired_prefill_width or (16, 32))
        if widths not in PREFILL_WIDTH_ORDERS:
            parser.error("prefill widths must be two distinct supported request caps in increasing order")
        width_order = PREFILL_WIDTH_ORDERS[widths]
    if args.phase_replay and (args.profile_prefill or args.use_setwise_slot_checks):
        parser.error("use the recorded path for phase replay")
    if args.paired_slot_checks and args.use_setwise_slot_checks:
        parser.error("select the slot check separately in the paired slot comparison")
    if args.use_logit_extrema and (args.paired_logit_check or args.phase_replay):
        parser.error("select the logit check separately for each comparison arm or historical replay")
    if args.audit_tail_delivery and args.phase_replay:
        parser.error("tail delivery auditing requires continuous request execution")
    if args.fixed_request_count is not None and (
            args.fixed_request_count < 2*args.count or args.steady_windows != 2
            or args.decoder_moe_arm != "tuned_decoder_moe" or args.trace_retention != "events"
            or args.complete_first_cycle or args.audit_tail_delivery or args.row_cap_sweep
            or args.profile_host or args.mixed_prefill_probe_rounds or args.same_state_replay_rounds):
        parser.error("fixed request throughput requires the isolated tuned arm and compact FIFO traces")
    if args.fixed_warmup_requests is not None and (
            args.fixed_request_count is None or args.fixed_warmup_requests < 0):
        parser.error("fixed warmup requires a finite FIFO and a nonnegative request count")
    if args.early_spawn_row_target is not None and (not args.paired_early_spawn or args.early_spawn_row_target < 1):
        parser.error("a positive shared target requires the early-spawn comparison")
    priced_runtime_pair = args.use_price_solver and (
        args.paired_kv_leases or args.paired_prefill_attention or args.paired_transport_checks
        or args.paired_slot_checks or width_order or args.mixed_prefill_probe_rounds
        or args.paired_live_prefill or args.paired_quote_usage or args.paired_menu_reuse
        or projection_comparison or settlement_comparison)
    if (args.paired_quote_usage or args.paired_menu_reuse or projection_comparison or settlement_comparison) and not (
            args.use_price_solver and args.use_shared_quote_menu and args.use_prefill_kv_only):
        parser.error("quote comparisons require shared menus, price scheduling and KV-only prefill")
    if settlement_comparison and not (args.batch_frozen_sampling and args.use_host_edits):
        parser.error("settlement comparisons require batched scores and host edit selection")
    if plan_comparison and not (args.use_committed_prefix and args.use_setwise_slot_checks):
        parser.error("decoder plan comparisons require both committed prefix and setwise slot checks")
    if args.price_row_target is not None and (args.price_row_target < 1 or not (
            args.paired_price_solver or priced_runtime_pair)):
        parser.error("a positive price target requires a paired price or priced runtime comparison")
    if args.stage_bias is not None and not (
            args.price_row_target and args.native_numeric_menus and args.decoder_moe_arm == "tuned_decoder_moe"):
        parser.error("stage bias requires a shared row target and the isolated tuned numeric price path")
    if args.numeric_solver is not None and (args.stage_bias is not None or not (
            args.price_row_target and args.native_numeric_menus and args.decoder_moe_arm == "tuned_decoder_moe")):
        parser.error("the solver comparison requires the tuned numeric path, a shared row target and no stage bias")
    if args.same_state_probe and (args.numeric_solver != "price" or not args.numeric_menu_columns):
        parser.error("same-state probe requires the column-based numeric price arm")
    if args.same_state_replay_rounds and not args.same_state_probe:
        parser.error("same-state replay requires the numeric shadow probe")
    if args.paired_price_solver and args.use_price_solver:
        parser.error("the price comparison selects its solver separately per arm")
    if args.use_prefill_kv_only and (args.phase_replay or args.paired_prefill_kv):
        parser.error("select the prefill route separately for each comparison arm or historical replay")
    if (width_order or args.paired_prefill_attention) and not args.use_prefill_kv_only:
        parser.error("the prefill width and backend comparisons require the KV-only route")
    if args.complete_first_cycle and (
            args.cohort != "extension90"
            or not (width_order or args.paired_price_solver or args.paired_live_prefill
                    or args.paired_decoder_moe_config is not None
                    or len(args.row_cap_sweep or ()) == 1)):
        parser.error("complete-first-cycle requires extension90 and a supported quality comparison")
    if args.steady_windows < 1 or (args.steady_windows > 1 and args.paired_decoder_moe_config is None):
        parser.error("steady windows require the decoder MoE comparison")
    if args.reverse_quality_order and not (args.complete_first_cycle
            and args.paired_decoder_moe_config is not None and args.decoder_moe_arm is None):
        parser.error("reversed order requires the full MoE quality comparison")
    if args.decoder_moe_arm is not None and (args.paired_decoder_moe_config is None
            or args.steady_windows < 2):
        parser.error("a single MoE arm requires steady timing")
    if args.freeze_startup_gc and args.decoder_moe_arm is None:
        parser.error("startup GC freezing requires an isolated single-arm process")
    if args.trace_retention != "full" and args.decoder_moe_arm is None:
        parser.error("trace retention requires an isolated single-arm process")
    if args.compact_decoder_audit and args.decoder_moe_arm != "tuned_decoder_moe":
        parser.error("compact decoder audit requires an isolated tuned steady run")
    if args.unique_prompt_ownership and args.decoder_moe_arm != "tuned_decoder_moe":
        parser.error("the prompt ownership comparison requires an isolated tuned steady run")
    if args.tune_prefill_moe and (args.decoder_moe_arm != "tuned_decoder_moe" or not args.use_prefill_kv_only):
        parser.error("prompt MoE tuning requires isolated KV-only prefill with a fixed decoder MoE route")
    if args.native_live_quotes and (args.decoder_moe_arm != "tuned_decoder_moe" or args.paired_native_quotes):
        parser.error("native live-head quotes require an isolated tuned decoder comparison")
    if args.native_numeric_menus and (args.decoder_moe_arm != "tuned_decoder_moe"
            or args.paired_native_quotes or args.native_live_quotes or not args.paired_gain_table
            or args.closing_prefix_cost):
        parser.error("numeric menus require an isolated tuned decoder comparison and the frozen gain table")
    if args.numeric_menu_columns and not args.native_numeric_menus:
        parser.error("numeric state columns require native numeric menus")
    if args.profile_numeric_quotes and not args.numeric_menu_columns:
        parser.error("quote profiling requires numeric state columns")
    if args.profile_numeric_price and not args.native_numeric_menus:
        parser.error("numeric price profiling requires native numeric menus")
    if (args.numeric_joint_menu or args.numeric_eos_menu) and not args.numeric_menu_columns:
        parser.error("batching joint or EOS menus requires numeric state columns")
    if args.batched_quote and not (args.numeric_joint_menu and args.numeric_eos_menu):
        parser.error("the batched quote workspace requires both joint and EOS menus")
    if args.bracket_price and not args.batched_quote:
        parser.error("bracket pricing requires the batched native planner")
    if args.native_budget_validator and not args.batched_quote:
        parser.error("the native validator requires the batched native planner")
    if args.packed_paid_head and not args.batched_quote:
        parser.error("packed paid heads require the batched native planner")
    if args.paired_live_prefill and (
            not args.use_prefill_kv_only or not args.use_price_solver or args.use_read_ownership
            or args.profile_prefill or args.audit_tail_delivery or args.count < 8):
        parser.error("live prefill requires price scheduling, KV-only prompt, and at least 8 slots on the common direct binder")
    if args.phase_replay and args.closing_timedb:
        parser.error("do not change the lookup table during historical replay")
    if args.defer_probe_gen2 and not args.phase_replay:
        parser.error("probe GC controls require historical replay")
    if args.phase_probe_manifest and (not args.phase_replay or args.probe_rounds):
        parser.error("the boundary probe manifest requires a sealed replay without detailed diagnostic rounds")
    if args.paired_sampling and args.batch_frozen_sampling:
        parser.error("the sampling comparison chooses the sampler separately for each arm")
    if (args.paired_host_edits or args.use_host_edits) and not args.batch_frozen_sampling:
        parser.error("host edit selection requires batched frozen sampling")
    if args.paired_host_edits and args.use_host_edits:
        parser.error("the host edit comparison selects its implementation separately per arm")
    if args.paired_read_ownership and args.use_read_ownership:
        parser.error("the read ownership comparison selects its implementation separately per arm")
    if args.use_shared_quote_menu and (args.paired_quote_menu or args.paired_preview or args.paired_light_fixed
                                       or args.phase_replay):
        parser.error("shared quote menus require a live comparison without a separately chosen preview mode")
    if args.use_committed_prefix and (args.paired_resident_metadata or args.paired_committed_prefix):
        parser.error("the KV metadata comparison chooses the prefix implementation separately for each arm")
    if args.paired_closing and args.closing_timedb is None:
        parser.error("paired closing measurements need the candidate table")
    if args.prior_closing_timedb and (args.closing_timedb is None or args.closing_prefix_cost):
        parser.error("the prior/updated table comparison needs both tables and no residual correction")
    if args.closing_prefix_cost and args.closing_timedb is None:
        parser.error("a prefix correction needs the matched closing TimeDB")
    if args.paired_gc and (not args.profile_host or args.paired_closing or args.phase_replay):
        parser.error("the GC comparison needs host timing and runs separately from other ablations")
    comparisons = [order for enable, order in ((args.paired_fixed_block, FIXED_ORDER),
                   (args.paired_preview, PREVIEW_ORDER), (args.paired_light_fixed, LIGHT_FIXED_ORDER),
                   (args.paired_sampling, SAMPLE_ORDER), (args.paired_solver, SOLVER_ORDER),
                   (args.paired_resident_metadata, RESIDENT_ORDER), (args.paired_committed_prefix, PREFIX_ORDER),
                   (args.prior_closing_timedb, TIME_ORDER), (args.paired_logit_check, LOGIT_ORDER),
                   (args.paired_head_close, HEAD_CLOSE_ORDER), (args.paired_prefill_kv, PREFILL_ORDER),
                   (args.paired_early_spawn, SPAWN_ORDER), (width_order, width_order),
                   (args.paired_prefill_attention, PREFILL_ATTN_ORDER),
                   (args.paired_request_metadata, REQUEST_METADATA_ORDER), (args.paired_host_edits, HOST_EDIT_ORDER),
                   (args.paired_read_ownership, READ_OWNERSHIP_ORDER), (args.paired_quote_menu, QUOTE_MENU_ORDER),
                   (args.paired_quote_usage, QUOTE_USAGE_ORDER),
                   (args.paired_menu_reuse, MENU_REUSE_ORDER),
                   (args.paired_projection_prefix, PROJECTION_ORDER),
                   (args.paired_projection_rows, PROJECTION_ROWS_ORDER),
                   (args.paired_paid_prefix, PAID_PREFIX_ORDER),
                   (args.paired_direct_transport, DIRECT_TRANSPORT_ORDER),
                   (args.paired_read_prefix, READ_PREFIX_ORDER),
                   (args.paired_batch_planner, BATCH_PLANNER_ORDER),
                   (args.paired_native_planner, NATIVE_PLANNER_ORDER),
                   (args.paired_counted_menu and not args.paired_gain_table, COUNTED_MENU_ORDER),
                   (args.paired_gain_table and not stable_gain_table, GAIN_TABLE_ORDER),
                   (args.paired_ordered_budget, ORDERED_BUDGET_ORDER),
                   (args.paired_compact_state, COMPACT_STATE_ORDER),
                   (args.paired_slot_entries, SLOT_ENTRY_ORDER),
                   (args.paired_combined_plan, COMBINED_PLAN_ORDER),
                   (args.paired_sampled_logits, SAMPLED_LOGIT_ORDER),
                   (args.paired_private_layout, PRIVATE_LAYOUT_ORDER),
                   (args.paired_batch_uploads, BATCH_UPLOAD_ORDER),
                   (args.paired_prewrite_head, PREWRITE_HEAD_ORDER),
                   (args.paired_prefix_ledger, LEDGER_PREFIX_ORDER),
                   (args.paired_device_ownership, DEVICE_OWNERSHIP_ORDER),
                   (args.paired_grouped_price, GROUPED_PRICE_ORDER),
                   (args.paired_native_quotes, NATIVE_QUOTE_ORDER),
                   (args.paired_ordinary_choice, ORDINARY_CHOICE_ORDER),
                   (args.paired_terminal_debt_counts, TERMINAL_QUOTE_ORDER),
                   (args.paired_joint_choice, JOINT_CHOICE_ORDER),
                   (args.paired_unique_price_vectors, UNIQUE_PRICE_ORDER),
                   (args.paired_decoder_moe_config is not None, DECODER_MOE_ORDER),
                   (args.paired_price_solver, PRICE_ORDER), (args.paired_kv_leases, KV_LEASE_ORDER),
                   (args.paired_transport_checks, TRANSPORT_CHECK_ORDER), (args.paired_slot_checks, SLOT_CHECK_ORDER),
                   (args.paired_live_prefill, LIVE_PREFILL_ORDER))
                   if enable]
    # A tensor parallel run prices drain waves on its own TP2 main TimeDB when the closing
    # table has not been sampled on that geometry; the price lookup already falls back.
    closing_optional = os.environ.get("LLADA_TP2_NO_CLOSING") == "1"
    if comparisons and (len(comparisons) != 1 or args.paired_gc or args.paired_closing
                        or args.phase_replay
                        or (args.closing_timedb is None and not closing_optional)):
        parser.error("the scheduler comparison needs the candidate table and a separate run")
    if args.mixed_prefill_probe_rounds and (
            comparisons or args.phase_replay or args.paired_gc or args.paired_closing or args.row_cap_sweep
            or not args.use_prefill_kv_only or not args.use_price_solver or args.closing_timedb is None
            or len(set(args.mixed_prefill_probe_rounds)) != len(args.mixed_prefill_probe_rounds)
            or not all(0 <= r < MEASURED for r in args.mixed_prefill_probe_rounds)):
        parser.error("select distinct measured waves in a dedicated live price run with KV-only prefill")
    if args.row_cap_sweep and (comparisons or args.phase_replay or args.paired_gc or args.paired_closing
                               or args.closing_timedb is None
                               or len(set(args.row_cap_sweep)) != len(args.row_cap_sweep)
                               or min(args.row_cap_sweep) <= 0):
        parser.error("row targets must be distinct positive integers in a separate drift-checked run with a closing table")
    if args.probe_rounds and not args.phase_replay:
        parser.error("detailed probes require an archived replay")
    if args.probe_other_h800 and not (args.probe_rounds or args.row_cap_sweep or args.paired_price_solver
                                     or priced_runtime_pair):
        parser.error("cross-card TimeDB use requires detailed replay, a controlled row sweep, or paired validation")
    args.benchmark = False
    atlas_bytes, db_bytes = args.atlas.read_bytes(), args.timedb.read_bytes()
    atlas = MUDResponse(
        json.loads(atlas_bytes),
        model=args.llada_profile,
        index_sha256=args.atlas_index_sha256,
    )
    gain_table = (GainTable(args.paired_gain_table, atlas_sha256=sha256(atlas_bytes).hexdigest(),
                            block_size=B, offers=OFFERS, model=args.llada_profile)
                  if args.paired_gain_table else None)
    db = TimeDB(json.loads(db_bytes))
    if args.row_cap_sweep and max(args.row_cap_sweep) >= db.config["runtime_row_limit"]:
        parser.error("sweep targets must be below the runtime physical row limit")
    if args.early_spawn_row_target is not None and args.early_spawn_row_target >= db.config["runtime_row_limit"]:
        parser.error("the shared target must be below the runtime physical row limit")
    if args.price_row_target is not None and args.price_row_target >= db.config["runtime_row_limit"]:
        parser.error("the price target must be below the runtime physical row limit")
    def read_closing(path):
        if path is None:
            return None, None
        raw = path.read_bytes()
        table = TimeDB(json.loads(raw))
        if (table.config.get("calibration") != "live_fifo_phase_replay"
                or table.config.get("phase_key") != "predecision"
                or any(table.config.get(k) != value for k, value in db.config.items())):
            raise ValueError("closing table does not match the configured LLaDA runtime")
        if table.config.get("frozen_sampling") == "batched" and not args.batch_frozen_sampling:
            raise ValueError("the selected closing table requires batched frozen sampling")
        if table.config.get("committed_prefix") and not args.use_committed_prefix:
            raise ValueError("the selected closing table requires the committed-prefix implementation")
        return table, sha256(raw).hexdigest()

    closing_db, closing_sha = read_closing(args.closing_timedb)
    prior_closing, prior_sha = read_closing(args.prior_closing_timedb)
    if prior_closing is not None and prior_sha == closing_sha:
        raise ValueError("the prior and updated closing tables are identical")
    prefix_cost = None
    if args.closing_prefix_cost:
        prefix_bytes = args.closing_prefix_cost.read_bytes()
        prefix_cost = ClosingPrefixCost(json.loads(prefix_bytes), timedb_sha256=closing_sha)
        if prefix_cost.n != args.count:
            raise ValueError("prefix correction has a different calibrated concurrency")
    checkpoint_config = fingerprint(json.loads((args.checkpoint/"config.json").read_text()))
    import torch

    from bdlm_serving.runtime import mixedq_tp as _mixedq_tp

    _group = _mixedq_tp.from_env()
    _tp = _group.size if _group is not None else 1
    expected_db = dict(model="llada21", cap=CAP, prompt_length=32, decoder_attention="flashinfer_fa2",
                       experts="sglang_FusedMoE", dtype="bf16", tp=_tp, eager=True, upstream=srt.PIN,
                       checkpoint_config=checkpoint_config, cuda=torch.version.cuda, torch=str(torch.__version__),
                       flashinfer=version("flashinfer-python"), transformers=version("transformers"),
                       allocator=os.environ.get("PYTORCH_ALLOC_CONF"))
    from bdlm_serving.runtime.mixedq_timing import check_allocator_timedb

    allocator_ab = os.environ.get("SCHEDULER_ALLOCATOR_TIMEDB_DIAGNOSTIC") == "1"
    if allocator_ab and (
        not args.price_row_target or args.price_row_target <= 0 or not args.use_prefill_kv_only
        or not args.use_price_solver or args.closing_timedb is None
        or args.phase_replay or args.row_cap_sweep or getattr(args, "stage_bias", None) is not None
        or any(os.environ.get(flag) != "1" for flag in (
            "SCHEDULER_HOST_KV_LEASES", "SCHEDULER_PROMPT_TRACE", "SCHEDULER_PROMPT_ALLOC_STATS"
        ))
        or os.environ.get("PYTORCH_CUDA_ALLOC_CONF") not in (None, expected_db["allocator"])
        or os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING") not in (None, "0")
    ):
        parser.error("allocator diagnostic requires a fixed-target Host KV run with prompt allocation traces")
    allocator_probe = check_allocator_timedb(db.config, expected_db, diagnostic=allocator_ab)
    prompts, special = workload(args.corpus, args.checkpoint, args.seed, args.cohort)
    config, _ = srt.check_checkpoint(
        args.checkpoint,
        srt.ROOT / "benchmarks/checkpoints" / f"{args.llada_profile}.json",
    )
    props = torch.cuda.get_device_properties(0)
    if db.config["GPU"] != str(props.uuid) and (not args.probe_other_h800 or "H800" not in props.name):
        raise ValueError("this pilot uses TimeDB from the same physical H800")
    env = dict(method="ours_v0", seed=args.seed, cohort=args.cohort, cap=CAP, warmup_decoder_F=WARMUP, decoder_F=MEASURED,
               fifo="cyclic registered90 with unique ids", arrival="replenish FIFO before the next wave",
               accounting="synchronous SGLang ModelRunner; no HTTP or outside-window drain",
               atlas_index_sha256=args.atlas_index_sha256, atlas_export_sha256=sha256(atlas_bytes).hexdigest(),
               corpus_sha256=sha256(args.corpus.read_bytes()).hexdigest(), checkpoint_config_sha256=checkpoint_config,
               timedb_config_hash=db.config_hash, timedb_sha256=sha256(db_bytes).hexdigest(),
               timedb_source_gpu=db.config["GPU"],
               timing_scope="experimental transfer from fixed P32 to registered variable-length contexts",
               prompt_order=[[i, len(p)] for i, p in prompts], queue_sha256=fingerprint(prompts))
    if allocator_probe is not None:
        env["allocator_timedb_diagnostic"] = allocator_probe
    sampling = "batched" if args.batch_frozen_sampling else "per_request"
    if closing_db is not None:
        env.update(closing_timedb_sha256=closing_sha,
                   closing_timedb_config_hash=closing_db.config_hash)
    if prefix_cost is not None:
        env.update(closing_prefix_cost_sha256=sha256(prefix_bytes).hexdigest())
    audit_addresses = (args.paired_request_metadata or args.paired_host_edits
                       or args.paired_read_ownership or args.paired_quote_menu or args.paired_price_solver
                       or args.paired_quote_usage or args.paired_menu_reuse or projection_comparison
                       or settlement_comparison
                       or args.paired_kv_leases or args.paired_prefill_attention or args.paired_transport_checks
                       or args.paired_slot_checks or width_order or args.paired_live_prefill)
    if args.profile_host:
        env.update(host_timing="thread CPU time and Python GC event phase")
    decoder_moe_configs = None
    if args.paired_decoder_moe_config is not None:
        raw = args.paired_decoder_moe_config.read_bytes()
        decoder_moe_configs = {int(q): config for q, config in json.loads(raw).items()}
        if not decoder_moe_configs or min(decoder_moe_configs) < 1 or not all(decoder_moe_configs.values()):
            raise ValueError("expected a nonempty SGLang MoE configuration map keyed by actual decoder Q")
        env["decoder_moe_table_sha256"] = sha256(raw).hexdigest()

    def measure(runner, cfg, report, bind):
        if os.environ.get("SCHEDULER_PREFILL_WIDTH_PROBE") == "1":
            from tools.mixedq_llada_timedb_replay import standalone_prefill_width_probe

            if not (args.tune_prefill_moe and decoder_moe_configs and args.use_prefill_kv_only
                    and args.unique_prompt_ownership and args.count >= 64):
                raise ValueError("prefill geometry probe requires the tuned standalone KV-only path")
            forward = _configured_moe_forward(runner.forward, decoder_moe_configs)
            cases = standalone_prefill_width_probe(runner, cfg, bind, prompts, forward)
            args.out.mkdir()
            dump(args.out/"summary.json", dict(status="complete", scope="isolated prefill KV width probe",
                                               gpu_uuid=report["gpu_uuid"], queue_sha256=env["queue_sha256"],
                                               cases=cases))
            return
        if args.paired_logit_check:
            from bdlm_serving.runtime.mixedq_request_srt import _all_finite_logits

            # Check CUDA bf16 reduction semantics outside the timed windows.
            probe = torch.ones((3, 4097), dtype=torch.bfloat16, device=runner.device)[:, ::2]
            if not _all_finite_logits(probe, reduce_extrema=True):
                raise RuntimeError("Extrema reduction rejected finite logits")
            for invalid in (float("nan"), float("inf"), -float("inf")):
                probe[-1, -1] = invalid
                if _all_finite_logits(probe, reduce_extrema=True):
                    raise RuntimeError("Extrema reduction failed to detect nonfinite logits")
            env["cuda_bf16_logit_check"] = "finite_and_nan_and_both_infinities"
        if args.phase_replay:
            from tools.mixedq_llada_timedb_replay import LivePhaseReplay

            replay = LivePhaseReplay(args.phase_replay, db, detail_rounds=args.probe_rounds,
                                     defer_gen2=args.defer_probe_gen2,
                                     boundary_manifest=(json.loads(args.phase_probe_manifest.read_text())
                                                        if args.phase_probe_manifest else None))
            for key in ("seed", "queue_sha256", "timedb_sha256", "atlas_export_sha256"):
                if replay.environment[key] != env[key]:
                    raise ValueError(f"phase replay source has a different {key}")
            rounds, summary = run_window(runner, cfg, bind, prompts, special, args.count, replay,
                                         inspect_wave=replay.measure, batch_frozen_sampling=args.batch_frozen_sampling,
                                         use_committed_prefix=args.use_committed_prefix)
            args.out.mkdir()
            with (args.out/"phase-probes.jsonl").open("x") as output:
                for record in replay.cases:
                    print(json.dumps(record, allow_nan=False), file=output)
            replay.verify(summary["warmup"], rounds)
            dump(args.out/"summary.json", dict(status="complete", replay_equal=True, n_target=args.count,
                 probes=len(replay.cases), states=len(replay.probes), detail_rounds=args.probe_rounds,
                 boundary_targets=replay.boundary_targets,
                 measured_gpu=str(props.uuid), frozen_sampling=sampling,
                 committed_prefix=args.use_committed_prefix,
                 replay_gc="between_sweeps" if args.defer_probe_gen2 else "automatic",
                 source_trace_sha256=replay.trace_sha256, time_scope="isolated decoder through KV and sampling ledger",
                 excludes=["prefill", "admission", "request release", "DP", "KV checkpoint restore"]))
            dump(args.out/"environment.json", dict(env, frozen_sampling=sampling,
                                                   committed_prefix=args.use_committed_prefix))
            return
        budget_validator = (load_native_budget_validator(args.native_numeric_menus)
                            if args.native_budget_validator else None)
        paid_block_factory = load_native_paid_block(args.native_numeric_menus) if args.packed_paid_head else None

        def window(path, candidate, correction=None, *, gc_mode=None, fixed_block=False, rows_only=False,
                   batch_frozen_sampling=args.batch_frozen_sampling, bound_rows=True, row_target=None,
                   reuse_committed_residents=False, use_committed_prefix=args.use_committed_prefix,
                   reduce_logit_extrema=args.use_logit_extrema, head_close_bonus=0.,
                   prefill_kv_only=args.use_prefill_kv_only,
                   delay_early_spawn=False, prefill_width=16, reuse_ordered_visibility=False,
                   index_trace_groups=False, share_joint_reads=False, host_edit_selection=False,
                   reuse_read_ownership=False, shared_quote_menu=False, price_search=False, batch_kv_leases=False,
                   prefill_backend="sglang_triton", batch_transport_checks=False, setwise_slot_checks=False,
                   mixed_probe=None, mixed_prefill=False, quote_usage=False, reuse_menu=False,
                   reuse_projection_prefix=False, direct_projection_rows=False, reuse_paid_prefix=False,
                   direct_transport=False, reuse_read_prefix=False, batch_planner=False, native_price=False,
                   counted_menu=False, use_gain_table=False, ordered_budget=False, compact_state=False,
                   reuse_slot_entries=False, sampled_vocab_rows=False, use_private_layout=False, batch_uploads=False,
                   reuse_prewrite_head=False, prefix_ledger=False, private_device_validation=False,
                   grouped_price=False, native_quotes=False, reuse_ordinary_choice=False, terminal_debt_counts=False,
                   reuse_joint_choice=False, unique_price_vectors=False, tuned_decoder_moe=False):
            runtime_prefill_width = os.environ.get("SCHEDULER_RUNTIME_PREFILL_WIDTH")
            if runtime_prefill_width is not None:
                if (runtime_prefill_width not in ("32", "64") or prefill_width != 32
                        or not (tuned_decoder_moe and prefill_kv_only and use_private_layout)
                        or mixed_probe is not None or mixed_prefill):
                    raise ValueError("prefill width override requires the tuned standalone private path")
                prefill_width = int(runtime_prefill_width)
            host_edit_selection = args.use_host_edits or host_edit_selection
            if args.sampled_vocab_rows and not comparisons and not args.row_cap_sweep:
                sampled_vocab_rows = True
            runtime_prefill_attention = os.environ.get("SCHEDULER_RUNTIME_PREFILL_ATTENTION")
            if runtime_prefill_attention is not None:
                if (runtime_prefill_attention not in ("sglang_triton", "sgl_fa3", "flashinfer_fa2")
                        or args.paired_prefill_attention or args.profile_prefill or prefill_width != 32
                        or not (tuned_decoder_moe and prefill_kv_only and use_private_layout)
                        or mixed_probe is not None or mixed_prefill):
                    raise ValueError("prefill attention override requires tuned standalone private KV-only prefill")
                prefill_backend = runtime_prefill_attention
            reuse_read_ownership = args.use_read_ownership or reuse_read_ownership
            shared_quote_menu = shared_quote_menu or (args.use_shared_quote_menu and not fixed_block)
            rows_only = rows_only or shared_quote_menu
            price_search = price_search or (args.use_price_solver and not fixed_block)
            trace_alternatives = not (comparisons or args.row_cap_sweep)
            policy = (FixedBlockPolicy(db, rows_only=rows_only) if fixed_block
                      else BudgetPolicy(atlas, db, candidate, correction, trace_alternatives=trace_alternatives,
                                        rows_only=rows_only, bound_rows=bound_rows, row_target=row_target,
                                        head_close_bonus=head_close_bonus, delay_early_spawn=delay_early_spawn,
                                        shared_quote_menu=shared_quote_menu,
                                        profile_quotes=any((args.paired_quote_menu, args.paired_quote_usage,
                                                            args.paired_menu_reuse, args.paired_batch_planner,
                                                            price_library)),
                                        price_search=price_search, quote_usage=quote_usage, reuse_menu=reuse_menu,
                                        batch_planner=batch_planner,
                                        native_price=NativePricePlanner(price_library, group_equivalent=grouped_price,
                                                                        bracket_only=args.bracket_price,
                                                                        unique_candidates=unique_price_vectors,
                                                                        profile=(args.paired_unique_price_vectors
                                                                                 or args.profile_numeric_price))
                                        if native_price else None,
                                        counted_menu=counted_menu, gain_table=gain_table if use_gain_table else None,
                                        compact_state=compact_state,
                                        native_quote_state=(load_native_quote_state(args.native_live_quotes, live_head=True)
                                                            if args.native_live_quotes else
                                                            load_native_quote_state(args.paired_native_quotes)
                                                            if native_quotes else None),
                                        terminal_counts=terminal_debt_counts,
                                        numeric_menus=(load_native_quote_state(args.native_numeric_menus, numeric_menus=True,
                                                                               numeric_columns=args.numeric_menu_columns,
                                                                               numeric_joint=args.numeric_joint_menu,
                                                                               numeric_eos=args.numeric_eos_menu,
                                                                               batched_quote=args.batched_quote,
                                                                               packed_paid_head=args.packed_paid_head)
                                                       if args.native_numeric_menus else None),
                                        numeric_menu_columns=args.numeric_menu_columns,
                                        profile_numeric_quotes=args.profile_numeric_quotes,
                                        numeric_joint_menu=args.numeric_joint_menu,
                                        numeric_eos_menu=args.numeric_eos_menu,
                                        batched_quote=args.batched_quote, packed_paid_head=args.packed_paid_head,
                                        stage_mode=args.stage_bias, numeric_solver=args.numeric_solver))
            profile_closing = os.environ.get("SCHEDULER_PROFILE_CLOSING_COORDINATE", "0")
            if profile_closing not in ("0", "1"):
                raise ValueError("invalid closing coordinate profiling switch")
            if profile_closing == "1":
                if (args.count not in (8, 32) or not args.native_budget_validator or not policy.batched_quote
                        or not args.numeric_menu_columns or not row_target or args.stage_bias or args.numeric_solver
                        or args.same_state_probe or not tuned_decoder_moe):
                    raise ValueError("closing coordinate profiling requires a dedicated light-load numeric sweep")
                policy.profile_closing_coordinate = True
            if args.same_state_probe:
                policy.same_state_probe = True
            warmup_policy = None
            if args.stage_bias is not None or args.numeric_solver is not None:
                warmup_policy = copy(policy)
                if args.stage_bias is not None:
                    warmup_policy.stage_mode = "off"
                else:
                    warmup_policy.numeric_solver = "price"
            elif args.paired_price_solver or priced_runtime_pair:
                warmup_policy = BudgetPolicy(atlas, db, candidate, correction, trace_alternatives=False,
                                             rows_only=rows_only, bound_rows=bound_rows,
                                             shared_quote_menu=shared_quote_menu,
                                             gain_table=gain_table if use_gain_table else None)
                warmup_policy.costs = policy.costs
            elif args.row_cap_sweep or row_target is not None:
                warmup_policy = BudgetPolicy(atlas, db, candidate, correction, trace_alternatives=False,
                                             rows_only=rows_only, bound_rows=bound_rows)
                warmup_policy.costs = policy.costs
            elif prior_closing is not None:
                warmup_policy = BudgetPolicy(atlas, db, prior_closing, trace_alternatives=False,
                                             rows_only=rows_only, bound_rows=bound_rows)
                if candidate is prior_closing:
                    warmup_policy.costs = policy.costs
            elif head_close_bonus or delay_early_spawn:
                warmup_policy = BudgetPolicy(atlas, db, candidate, correction, trace_alternatives=False,
                                             rows_only=rows_only, bound_rows=bound_rows)
                warmup_policy.costs = policy.costs
            if audit_addresses:
                # These windows own the runner. Reset allocation order only
                # when no request or KV lease survives the previous window.
                requests = runner.req_to_token_pool
                slots = runner.token_to_kv_pool_allocator
                if (requests.available_size() != requests.size or slots.available_size() != slots.size
                        or requests._bdlm_mixedq_leases):
                    raise RuntimeError("metadata comparison requires both pools to be fully returned")
                requests.clear()
                slots.clear()
            from bdlm_serving.runtime.mixedq_srt import selective_decoder_logits

            projection = (
                selective_decoder_logits(runner, sampled_rows=sampled_vocab_rows)
                if (
                    args.paired_live_prefill
                    or sampled_vocab_rows
                    or os.environ.get("SCHEDULER_MIXEDQ_FUSED_KV", "1") == "1"
                )
                else nullcontext()
            )
            with observe_gc(args.profile_host) as events, projection:
                run_options = dict(inspect_wave=mixed_probe.measure if mixed_probe is not None else None,
                                             replay_rounds=args.same_state_replay_rounds,
                                             gc_events=events, batch_frozen_sampling=batch_frozen_sampling,
                                             audit_samples=(args.paired_sampling or args.paired_solver
                                                            or args.paired_resident_metadata or args.paired_committed_prefix
                                                            or args.paired_logit_check
                                                            or args.paired_head_close
                                                            or args.paired_prefill_kv
                                                            or width_order
                                                            or audit_addresses
                                                            or args.paired_early_spawn
                                                            or args.row_cap_sweep or args.paired_quote_usage
                                                            or args.paired_menu_reuse
                                                            or prior_closing is not None),
                                             warmup_policy=warmup_policy,
                                             reuse_committed_residents=reuse_committed_residents,
                                             use_committed_prefix=use_committed_prefix,
                                             reduce_logit_extrema=reduce_logit_extrema,
                                             audit_tail_delivery=args.audit_tail_delivery, prefill_kv_only=prefill_kv_only,
                                             prefill_width=prefill_width, complete_first_cycle=args.complete_first_cycle,
                                             steady_windows=args.steady_windows, trace_retention=args.trace_retention,
                                             reuse_ordered_visibility=reuse_ordered_visibility,
                                             index_trace_groups=index_trace_groups,
                                             audit_request_metadata=audit_addresses, share_joint_reads=share_joint_reads,
                                             host_edit_selection=host_edit_selection,
                                             reuse_read_ownership=reuse_read_ownership,
                                             audit_quotes=any((args.paired_quote_menu, args.paired_quote_usage,
                                                               args.paired_menu_reuse, args.paired_batch_planner,
                                                               price_library)),
                                             audit_price=args.paired_price_solver,
                                             compare_menu_reuse=(args.paired_menu_reuse or projection_comparison
                                                                 or settlement_comparison),
                                             profile_projection=projection_comparison,
                                             reuse_projection_prefix=reuse_projection_prefix,
                                             direct_projection_rows=direct_projection_rows,
                                             profile_settlement=settlement_comparison,
                                             reuse_paid_prefix=reuse_paid_prefix, direct_transport=direct_transport,
                                             reuse_read_prefix=reuse_read_prefix,
                                             profile_decoder_plan=plan_comparison,
                                             ordered_budget=ordered_budget,
                                             reuse_slot_entries=reuse_slot_entries,
                                             sampled_vocab_rows=sampled_vocab_rows,
                                             profile_vocab_rows=sampled_vocab_rows or args.paired_sampled_logits,
                                             use_private_layout=use_private_layout,
                                             batch_uploads=batch_uploads,
                                             reuse_prewrite_head=reuse_prewrite_head,
                                             reuse_ordinary_choice=reuse_ordinary_choice,
                                             reuse_joint_choice=reuse_joint_choice,
                                             decoder_moe_configs=decoder_moe_configs if tuned_decoder_moe else None,
                                             prefix_ledger=prefix_ledger,
                                             private_device_validation=private_device_validation,
                                             batch_kv_leases=batch_kv_leases, prefill_backend=prefill_backend,
                                             batch_kv_reclaims=args.batch_kv_reclaims,
                                             batch_transport_checks=batch_transport_checks,
                                             time_transport_checks=args.paired_transport_checks,
                                             setwise_slot_checks=args.use_setwise_slot_checks or setwise_slot_checks,
                                             profile_prefill=args.profile_prefill, delayed_prefill=args.paired_live_prefill,
                                             mixed_prefill=mixed_prefill, budget_validator=budget_validator,
                                             paid_block_factory=paid_block_factory,
                                             compact_decoder_audit=args.compact_decoder_audit,
                                             unique_prompt_ownership=args.unique_prompt_ownership,
                                             tune_prefill_moe=args.tune_prefill_moe)
                if args.fixed_request_count is not None:
                    run_options["warmup_policy"] = None
                    warm_count = (max(256, 2*args.count) if args.fixed_warmup_requests is None
                                  else args.fixed_warmup_requests)
                    warm_seconds = 0.0
                    if warm_count:
                        _, warm = run_window(runner, cfg, bind, prompts, special, args.count,
                                             policy, request_count=warm_count, **run_options)
                        warm_seconds = warm["wall_ms"] / 1000
                    print(f"fixed-request warmup done: {warm_count} requests in {warm_seconds:.2f}s",
                          flush=True)
                    rounds, summary = run_window(runner, cfg, bind, prompts, special, args.count,
                                                 policy, request_count=args.fixed_request_count, **run_options)
                    summary.update(warmup_requests=warm_count, warmup_seconds=warm_seconds,
                                   queue_sha256=env["queue_sha256"], seed=args.seed, cohort=args.cohort,
                                   model=f"{args.llada_profile}-mini", method="Mixed-Q",
                                   soft_row_cap_enabled=not policy.disable_soft_row_cap,
                                   time_headroom=policy.time_headroom,
                                   physical_row_limit=policy.db.config["runtime_row_limit"])
                else:
                    rounds, summary = run_window(runner, cfg, bind, prompts, special, args.count,
                                                 policy, **run_options)
            path.mkdir()
            if mixed_probe is not None:
                if {r["round"] for r in mixed_probe.cases} != mixed_probe.rounds:
                    raise RuntimeError("mixed prefill probe coverage is incomplete")
                # The baseline FIFO was used to provide states. Its wall clock contains probes.
                dump(path/"mixed-prefill-probes.json", dict(status="complete", gpu_uuid=str(props.uuid),
                     seed=args.seed, n=summary["n_target"], cohort=args.cohort, row_target=row_target,
                     queue_sha256=env["queue_sha256"], closing_timedb_sha256=closing_sha,
                     allocator_restored=summary["allocator_restored"], prefill_width=prefill_width,
                     scope="same-state preparation and model forward without admission, scoring or KV restore",
                     cases=mixed_probe.cases))
                return
            if args.complete_first_cycle:
                dump(path/"quality.json", summary.pop("quality"))
            with (path/"rounds.jsonl").open("x") as file:
                for row in rounds:
                    print(json.dumps(row, allow_nan=False), file=file)
            metadata = {**env, **report}
            if profile_closing == "1":
                metadata["diagnostic"] = "closing_coordinate_profile"
            if fixed_block:
                metadata.update(method="fixed_block_sglang")
            if comparisons:
                metadata.update(candidate_preview="rows_only" if rows_only else "full_projection")
            metadata["frozen_sampling"] = "batched" if batch_frozen_sampling else "per_request"
            metadata["bounded_dp_rows"] = bound_rows if not fixed_block else None
            metadata["reuse_committed_residents"] = reuse_committed_residents
            metadata["committed_prefix"] = use_committed_prefix
            metadata["reduce_logit_extrema"] = reduce_logit_extrema
            metadata["audit_tail_delivery"] = args.audit_tail_delivery
            metadata["prefill_kv_only"] = prefill_kv_only
            metadata["prefill_width"] = prefill_width
            if os.environ.get("SCHEDULER_DEFER_LAST_PROMPT_CHECK") == "1":
                metadata["defer_last_prompt_check"] = True
            if os.environ.get("SCHEDULER_HOST_FA2_METADATA") == "1":
                metadata["host_fa2_metadata"] = True
            if os.environ.get("SCHEDULER_PACKED_DECODER_READBACK") == "1":
                metadata["packed_decoder_readback"] = True
            if os.environ.get("SCHEDULER_HOST_KV_LEASES") == "1":
                metadata["host_kv_leases"] = True
            if args.paired_prefill_attention or runtime_prefill_attention is not None:
                metadata.update(prefill_attention=prefill_backend, decoder_attention="flashinfer_fa2")
            if args.paired_live_prefill:
                metadata.update(next_wave_admission=True, mixed_prefill=mixed_prefill,
                                decoder_transport="direct", warmup_prefill="split")
            metadata["reuse_ordered_visibility"] = reuse_ordered_visibility
            metadata["index_trace_groups"] = index_trace_groups
            metadata["share_joint_reads"] = share_joint_reads
            metadata["host_edit_selection"] = host_edit_selection
            metadata["reuse_read_ownership"] = reuse_read_ownership
            metadata["shared_quote_menu"] = shared_quote_menu
            if args.paired_quote_usage or args.paired_menu_reuse:
                metadata["quote_usage"] = quote_usage
            if args.paired_menu_reuse:
                metadata["reuse_request_menu"] = reuse_menu
            if projection_comparison:
                metadata.update(quote_usage=quote_usage, reuse_request_menu=reuse_menu,
                                reuse_projection_prefix=reuse_projection_prefix,
                                direct_projection_rows=direct_projection_rows)
            if settlement_comparison:
                metadata.update(quote_usage=quote_usage, reuse_request_menu=reuse_menu,
                                reuse_projection_prefix=reuse_projection_prefix,
                                direct_projection_rows=direct_projection_rows,
                                reuse_paid_prefix=reuse_paid_prefix, direct_transport=direct_transport)
            if plan_comparison:
                metadata.update(reuse_read_prefix=reuse_read_prefix, batch_planner=batch_planner)
            if price_library:
                metadata["native_price"] = native_price
            if args.paired_counted_menu:
                metadata["counted_menu"] = counted_menu
            if gain_table is not None:
                metadata["gain_table"] = use_gain_table
            if args.paired_ordered_budget:
                metadata["ordered_budget"] = ordered_budget
            if args.paired_compact_state or args.paired_combined_plan or args.paired_sampled_logits:
                metadata["compact_state"] = compact_state
            if args.paired_slot_entries or args.paired_combined_plan or args.paired_sampled_logits:
                metadata["reuse_slot_entries"] = reuse_slot_entries
            if args.paired_sampled_logits:
                metadata["sampled_vocab_rows"] = sampled_vocab_rows
            if args.sampled_vocab_rows:
                metadata["sampled_vocab_rows"] = sampled_vocab_rows
            if (args.paired_private_layout or args.paired_batch_uploads or args.paired_prewrite_head
                    or args.paired_prefix_ledger or args.paired_device_ownership or args.paired_grouped_price
                    or args.paired_native_quotes or args.paired_ordinary_choice or args.paired_terminal_debt_counts
                    or args.paired_joint_choice or args.paired_unique_price_vectors
                    or args.paired_decoder_moe_config is not None):
                metadata.update(use_private_layout=use_private_layout, sampled_vocab_rows=sampled_vocab_rows,
                                compact_state=compact_state, reuse_slot_entries=reuse_slot_entries)
            if args.paired_batch_uploads:
                metadata["batch_uploads"] = batch_uploads
            if (args.paired_prewrite_head or args.paired_prefix_ledger or args.paired_device_ownership
                    or args.paired_grouped_price or args.paired_native_quotes or args.paired_ordinary_choice
                    or args.paired_terminal_debt_counts or args.paired_joint_choice or args.paired_unique_price_vectors
                    or args.paired_decoder_moe_config is not None):
                metadata["reuse_prewrite_head"] = reuse_prewrite_head
            if args.paired_prefix_ledger:
                metadata["prefix_ledger"] = prefix_ledger
            if args.paired_device_ownership:
                metadata["private_device_validation"] = private_device_validation
            if args.paired_grouped_price:
                metadata["grouped_price"] = grouped_price
            if args.paired_native_quotes:
                metadata["native_quotes"] = native_quotes
            if args.paired_ordinary_choice:
                metadata["reuse_ordinary_choice"] = reuse_ordinary_choice
            if args.paired_terminal_debt_counts:
                metadata["terminal_debt_counts"] = terminal_debt_counts
            if args.paired_joint_choice or args.paired_unique_price_vectors or args.paired_decoder_moe_config is not None:
                metadata["reuse_ordinary_choice"] = reuse_ordinary_choice
                metadata["reuse_joint_choice"] = reuse_joint_choice
                metadata["terminal_debt_counts"] = terminal_debt_counts
            if args.paired_unique_price_vectors:
                metadata["unique_price_vectors"] = unique_price_vectors
            if args.paired_decoder_moe_config is not None:
                metadata["tuned_decoder_moe"] = tuned_decoder_moe
                metadata["freeze_startup_gc"] = args.freeze_startup_gc
                metadata["trace_retention"] = args.trace_retention
                if args.compact_decoder_audit:
                    metadata["compact_decoder_audit"] = True
                if args.unique_prompt_ownership:
                    metadata["unique_prompt_ownership"] = True
                if args.tune_prefill_moe:
                    metadata["tuned_prefill_moe"] = True
                if args.native_live_quotes:
                    metadata["native_live_quotes"] = True
                if args.native_numeric_menus:
                    metadata["native_numeric_menus"] = True
                    metadata["numeric_menu_columns"] = args.numeric_menu_columns
                    metadata["numeric_joint_menu"] = args.numeric_joint_menu
                    metadata["numeric_eos_menu"] = args.numeric_eos_menu
                    metadata["batched_quote"] = args.batched_quote
                    if args.bracket_price:
                        metadata["bracket_price"] = True
                    if args.native_budget_validator:
                        metadata["native_budget_validator"] = True
                    if args.packed_paid_head:
                        metadata["packed_paid_head"] = True
                    metadata["profile_numeric_price"] = args.profile_numeric_price
            if args.paired_kv_leases:
                metadata["batch_kv_leases"] = batch_kv_leases
            if args.batch_kv_reclaims:
                metadata["batch_kv_reclaims"] = True
            if args.paired_transport_checks:
                metadata["batch_transport_checks"] = batch_transport_checks
            if args.paired_slot_checks or args.use_setwise_slot_checks:
                metadata["setwise_slot_checks"] = args.use_setwise_slot_checks or setwise_slot_checks
            if args.profile_prefill:
                metadata["profile_prefill"] = True
            metadata["budget_solver"] = "price" if price_search else "dp" if not fixed_block else "fixed"
            metadata["max_prefill_q"] = runner.server_args.max_prefill_tokens
            metadata["delay_early_spawn"] = delay_early_spawn
            metadata["head_close_bonus"] = head_close_bonus
            if args.row_cap_sweep or row_target is not None:
                metadata.update(row_target=row_target, warmup_row_target=None, candidate_preview="rows_only")
            if args.stage_bias is not None:
                metadata.update(stage_bias=args.stage_bias, warmup_row_target=row_target, strict_decoder_q_cap=True)
            if args.numeric_solver is not None:
                metadata.update(budget_solver=args.numeric_solver, warmup_row_target=row_target)
            if args.same_state_probe:
                metadata["same_state_probe"] = True
            if args.same_state_replay_rounds:
                metadata["same_state_replay_rounds"] = sorted(set(args.same_state_replay_rounds))
            if candidate is None:
                metadata.pop("closing_timedb_sha256", None)
                metadata.pop("closing_timedb_config_hash", None)
            elif prior_closing is not None:
                metadata.update(closing_timedb_sha256=prior_sha if candidate is prior_closing else closing_sha,
                                closing_timedb_config_hash=candidate.config_hash,
                                warmup_closing_timedb_sha256=prior_sha, warmup_primes_alternate_table=True)
            if correction is None:
                metadata.pop("closing_prefix_cost_sha256", None)
            if gc_mode is not None:
                metadata.update(gc_mode=gc_mode)
            dump(path/"environment.json", metadata)
            dump(path/"summary.json", summary)

        if args.mixed_prefill_probe_rounds:
            from tools.mixedq_llada_timedb_replay import MixedPrefillProbe

            with compare_gc(True):
                window(args.out, closing_db, prefix_cost, rows_only=True, row_target=args.price_row_target,
                       prefill_width=32, mixed_probe=MixedPrefillProbe(args.mixed_prefill_probe_rounds,
                                                                     trace_layers=args.trace_mixed_layers or 0))
        elif args.row_cap_sweep:
            args.out.mkdir()
            order = [None, *args.row_cap_sweep, None]
            if args.complete_first_cycle:
                order.pop()
            for i, target in enumerate(order, 1):
                path = args.out/f"{i}-q{target if target is not None else 'uncapped'}"
                print(f"row-target sweep {i}/{len(order)}: {target}", flush=True)
                with compare_gc(True) as boundary:
                    window(path, closing_db, prefix_cost, gc_mode="defer", rows_only=True, row_target=target)
                dump(path/"gc_boundary.json", boundary)
            dump(args.out/"summary.json", dict(status="complete", row_targets=order, n_target=args.count,
                                               complete_first_cycle=args.complete_first_cycle))
        elif comparisons:
            args.out.mkdir()
            arms, = comparisons
            if args.decoder_moe_arm is not None:
                arms = (args.decoder_moe_arm,)
            elif args.complete_first_cycle:
                arms = arms[:2]
                if args.reverse_quality_order:
                    arms = arms[::-1]
            for i, label in enumerate(arms, 1):
                if gain_table is not None:
                    atlas.estimate.cache_clear()
                print(f"paired scheduler {i}/{len(arms)} {label}", flush=True)
                path = args.out/f"{i}-{label}"
                fixed = label in {"fixed", "fixed_rows"}
                rows_only = label in {"rows_preview", "fixed_rows", "dynamic_rows",
                                      *SAMPLE_ORDER, *SOLVER_ORDER, *RESIDENT_ORDER, *PREFIX_ORDER, *TIME_ORDER,
                                      *LOGIT_ORDER, *HEAD_CLOSE_ORDER, *PREFILL_ORDER, *width_order, *SPAWN_ORDER,
                                      *REQUEST_METADATA_ORDER, *HOST_EDIT_ORDER, *READ_OWNERSHIP_ORDER,
                                      *QUOTE_MENU_ORDER, *PRICE_ORDER, *KV_LEASE_ORDER, *PREFILL_ATTN_ORDER,
                                      *TRANSPORT_CHECK_ORDER, *SLOT_CHECK_ORDER, *LIVE_PREFILL_ORDER}
                candidate = prior_closing if label == "prior_time" else closing_db
                defer_gc = args.steady_windows == 1
                with compare_gc(defer_gc, freeze_startup=args.freeze_startup_gc) as boundary:
                    window(path, None if fixed else candidate, None if fixed else prefix_cost,
                           gc_mode="defer" if defer_gc else "normal", fixed_block=fixed, rows_only=rows_only,
                           batch_frozen_sampling=args.batch_frozen_sampling or label == "batch_sampling",
                           bound_rows=label != "full_rows_dp", reuse_committed_residents=label == "reuse_residents",
                           use_committed_prefix=args.use_committed_prefix or label == "committed_prefix",
                           reduce_logit_extrema=args.use_logit_extrema or label == "extrema_logits",
                           head_close_bonus=1. if label == "reward_head_close" else 0.,
                           prefill_kv_only=args.use_prefill_kv_only or label == "prefill_kv_only",
                           prefill_backend=args.paired_prefill_attention if label == "prefill_alternate" else "sglang_triton",
                           prefill_width=(32 if label in (*LIVE_PREFILL_ORDER, *QUOTE_USAGE_ORDER, *MENU_REUSE_ORDER,
                                                         *PROJECTION_ORDER, *PROJECTION_ROWS_ORDER,
                                                         *PAID_PREFIX_ORDER, *DIRECT_TRANSPORT_ORDER,
                                                         *READ_PREFIX_ORDER, *BATCH_PLANNER_ORDER,
                                                         *NATIVE_PLANNER_ORDER, *NATIVE_MENU_MODES) else
                                          int(label.rsplit("_", 1)[1]) if label in width_order else 16),
                           row_target=(args.price_row_target if args.paired_price_solver or priced_runtime_pair
                                       else args.early_spawn_row_target),
                           delay_early_spawn=label == "delay_early_spawn",
                           reuse_ordered_visibility=label == "ordered_visibility",
                           index_trace_groups=label == "indexed_group_trace" or args.compact_decoder_audit,
                           share_joint_reads=label == "shared_joint_reads",
                           host_edit_selection=label == "host_scalar_edits",
                           reuse_read_ownership=label == "shared_read_ownership",
                           shared_quote_menu=label == "shared_menu" or args.paired_price_solver,
                           price_search=label == "resource_price", batch_kv_leases=label == "batched_kv_leases",
                           batch_transport_checks=label == "batched_transport",
                           setwise_slot_checks=label == "setwise_slot_checks",
                           mixed_prefill=label == "delayed_mixed",
                           quote_usage=(label == "row_counts" or args.paired_menu_reuse or projection_comparison
                                        or settlement_comparison),
                           reuse_menu=label == "reuse_menu" or projection_comparison or settlement_comparison,
                           reuse_projection_prefix=(label == "prefix_visibility" or args.paired_projection_rows
                                                    or settlement_comparison),
                           direct_projection_rows=label == "direct_rows" or settlement_comparison,
                           reuse_paid_prefix=(label == "paid_prefix_visibility" or args.paired_direct_transport
                                              or plan_comparison),
                           direct_transport=label == "direct_transport" or plan_comparison,
                           reuse_read_prefix=label == "validate_read_suffix" or args.paired_batch_planner
                           or bool(price_library),
                           batch_planner=label == "batch_planner" or label in (
                               *NATIVE_PLANNER_ORDER, *NATIVE_MENU_MODES),
                           native_price=label == "native_price" or label in NATIVE_MENU_MODES,
                           counted_menu=label in NATIVE_MENU_MODES and label != "ordinary_menu",
                           use_gain_table=label in READY_GAIN_MODES,
                           ordered_budget=label in ORDERED_EXECUTION,
                           compact_state=label in ("compact_state", "combined_plan", *SAMPLED_LOGIT_ORDER,
                                                   *PRIVATE_LAYOUT_ORDER, *BATCH_UPLOAD_ORDER, *PREWRITE_HEAD_ORDER,
                                                   *POST_PREWRITE_MODES),
                           reuse_slot_entries=label in ("reused_slot_entries", "combined_plan", *SAMPLED_LOGIT_ORDER,
                                                        *PRIVATE_LAYOUT_ORDER, *BATCH_UPLOAD_ORDER, *PREWRITE_HEAD_ORDER,
                                                        *POST_PREWRITE_MODES),
                           sampled_vocab_rows=label in ("sampled_vocab_rows", *PRIVATE_LAYOUT_ORDER,
                                                        *BATCH_UPLOAD_ORDER, *PREWRITE_HEAD_ORDER,
                                                        *POST_PREWRITE_MODES),
                           use_private_layout=label in ("compiled_layout", *BATCH_UPLOAD_ORDER, *PREWRITE_HEAD_ORDER,
                                                        *POST_PREWRITE_MODES),
                           batch_uploads=label == "batched_uploads",
                           reuse_prewrite_head=label in ("cached_prewrite_head", *POST_PREWRITE_MODES),
                           prefix_ledger=label == "prefix_ledger",
                           private_device_validation=label == "fused_device_checks",
                           grouped_price=label == "grouped_price",
                           native_quotes=label == "native_quotes",
                           reuse_ordinary_choice=label in ("reused_choice", *JOINT_CHOICE_ORDER, *REUSED_PAYMENT_MODES),
                           terminal_debt_counts=label in ("terminal_debt_counts", *JOINT_CHOICE_ORDER, *REUSED_PAYMENT_MODES),
                           reuse_joint_choice=label in ("reused_joint_choice", *REUSED_PAYMENT_MODES),
                           unique_price_vectors=label == "unique_price_vectors",
                           tuned_decoder_moe=label == "tuned_decoder_moe")
                dump(path/"gc_boundary.json", boundary)
            dump(args.out/"summary.json", dict(status="complete", order=arms, n_target=args.count,
                                               complete_first_cycle=args.complete_first_cycle,
                                               steady_windows=args.steady_windows, decoder_moe_arm=args.decoder_moe_arm))
        elif args.paired_gc:
            args.out.mkdir()
            arms = ("normal", "defer", "defer", "normal")
            for i, label in enumerate(arms, 1):
                print(f"paired GC {i}/4 {label}", flush=True)
                path = args.out/f"{i}-{label}"
                with compare_gc(label == "defer") as boundary:
                    window(path, closing_db, prefix_cost, gc_mode=label)
                dump(path/"gc_boundary.json", boundary)
            dump(args.out/"summary.json", dict(status="complete", order=arms, n_target=args.count))
        elif args.paired_closing:
            args.out.mkdir()
            arms = ("base", "candidate", "candidate", "base")
            for i, label in enumerate(arms, 1):
                print(f"paired closing {i}/4 {label}", flush=True)
                if prefix_cost is not None:
                    window(args.out/f"{i}-{label}", closing_db, prefix_cost if label == "candidate" else None)
                else:
                    window(args.out/f"{i}-{label}", closing_db if label == "candidate" else None)
            dump(args.out/"summary.json", dict(status="complete", order=arms, n_target=args.count))
        else:
            window(args.out, closing_db, prefix_cost)

    srt.run(args, config, {}, srt.check_checkout(args.checkout, require_transport=True), exercise_loaded=measure,
            max_requests=args.count, max_tokens=args.count*(max(len(p) for _, p in prompts)+CAP)+B)


if __name__ == "__main__":
    main()
