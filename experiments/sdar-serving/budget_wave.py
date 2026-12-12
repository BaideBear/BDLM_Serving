"""Translate frozen SDAR controller states to the archived Mixed-Q allocator."""
import atexit
import json
from dataclasses import dataclass, field
from functools import partial
from importlib import import_module
from math import isfinite
from os import environ

from bdlm_serving.runtime.mixedq_budget_solver import Action
from tools.mixedq_timedb_spread import DRAIN, TAIL

B = 32
QUOTE_CHECK = environ.get("SDAR_QUOTE_CHECK") == "1"
QUOTE_LAZY = environ.get("SDAR_LAZY_QUOTE") == "1"

_MENU_TRACE = environ.get("SDAR_WAVE_TIMING")
_MENU_PROBE: dict[str, float] = {}


def _dump_menu_probe():
    if not _MENU_TRACE or not _MENU_PROBE:
        return
    with open(f"{_MENU_TRACE}.menu.json", "w", encoding="utf-8") as handle:
        json.dump(_MENU_PROBE, handle)


atexit.register(_dump_menu_probe)


@dataclass(frozen=True)
class Quote:
    _build: object
    n_rows: int
    flags: int
    _value: list = field(default_factory=list, compare=False, repr=False)

    def _materialize(self):
        if not self._value:
            self._value.append(self._build())
        return self._value[0]

    @property
    def rows(self):
        return self._materialize()[0]

    @property
    def sampled(self):
        return self._materialize()[1]


def menu_for(state, gains):
    probe = _MENU_TRACE is not None
    if probe:
        from time import perf_counter_ns
        m0 = perf_counter_ns()
    ctrl = state.controller
    if ctrl is None or ctrl.done or not ctrl.frozen_mixedq:
        raise ValueError("expected a live, prefilled frozen SDAR controller")
    head = set(ctrl.span())
    masks = ctrl.masks(head)
    cold = head - ctrl.backend.bank.initialized
    debt = ctrl.dirty & head
    mud = len(masks), len(cold), len(debt)
    if probe:
        m1 = perf_counter_ns()
    quotes = {}
    stats = {}
    default_q = B if B in ctrl.menu() else 2 * B
    menu = ctrl.menu()
    tiers = []
    for q in menu:
        # With sampled positions present the menu is not mandatory, and an
        # offer whose (M,U,D,q) cell has no prediction is dropped below. Skip
        # quoting it: the ordinary call is the expensive part of the menu.
        if masks and q != default_q and gains.get(*mud, q) is None:
            continue
        tiers.append(q)
    batched = None
    if QUOTE_LAZY and not QUOTE_CHECK and hasattr(ctrl, "quote_stats_many"):
        batched = ctrl.quote_stats_many(tiers)
    for q in tiers:
        if not QUOTE_LAZY and not QUOTE_CHECK:
            rows, sampled = ctrl._call_plan(q)
            required = ctrl.dirty if ctrl.eos_stop is not None else cold | debt
            closes = not sampled and (ctrl.eos_stop is not None or not masks) and required.issubset(rows)
            quotes[q] = Quote(lambda rows=rows, sampled=sampled: (rows, sampled), len(rows),
                              (TAIL if rows[-1] >= ctrl.head+B else 0) | (DRAIN if closes else 0))
            stats[q] = (len(rows), rows[-1], required.issubset(rows), bool(sampled))
            continue
        if batched is not None:
            n_rows, last_row, required_ok, has_sample = batched[q]
        else:
            stats_fn = ctrl._quote_stats if QUOTE_LAZY else ctrl._call_stats
            n_rows, last_row, required_ok, has_sample = stats_fn(q)
        closes = not has_sample and (ctrl.eos_stop is not None or not masks) and required_ok
        quotes[q] = Quote(partial(ctrl._call_plan, q), n_rows,
                          (TAIL if last_row >= ctrl.head+B else 0) | (DRAIN if closes else 0))
        stats[q] = (n_rows, last_row, required_ok, has_sample)
    if probe:
        m2 = perf_counter_ns()
    if QUOTE_CHECK:
        for q, quote in quotes.items():
            rows, sampled = ctrl._call_plan(q)
            required = ctrl.dirty if ctrl.eos_stop is not None else cold | debt
            closes = not sampled and (ctrl.eos_stop is not None or not masks) and required.issubset(rows)
            flags = (TAIL if rows[-1] >= ctrl.head+B else 0) | (DRAIN if closes else 0)
            if (len(rows), flags) != (quote.n_rows, quote.flags):
                raise RuntimeError(
                    f"lazy quote disagrees for Q{q}: stats={(quote.n_rows, quote.flags)} "
                    f"call={(len(rows), flags)} rows={rows} sampled={sampled} "
                    f"head={ctrl.head} masks={sorted(masks)} debt={sorted(debt)} cold={sorted(cold)}")
    default = quotes[default_q]
    mandatory = ctrl.eos_stop is not None or all(not stats[q][3] for q in quotes)
    actions = []
    for q, item in quotes.items():
        if mandatory and q != default_q:
            continue
        gain = gains.get(*mud, q) if stats[q][3] else 0.
        if gain is not None:
            if not isfinite(gain) or gain < 0:
                raise ValueError("invalid M2T prediction")
            actions.append(Action(q, item.n_rows, gain, item.flags))
    if not actions:
        raise ValueError("SDAR gain table has no prediction for this menu")
    if probe:
        m3 = perf_counter_ns()
        _MENU_PROBE["sets_ms"] = _MENU_PROBE.get("sets_ms", 0.0) + (m1 - m0) / 1e6
        _MENU_PROBE["stats_ms"] = _MENU_PROBE.get("stats_ms", 0.0) + (m2 - m1) / 1e6
        _MENU_PROBE["actions_ms"] = _MENU_PROBE.get("actions_ms", 0.0) + (m3 - m2) / 1e6
        _MENU_PROBE["calls"] = _MENU_PROBE.get("calls", 0) + 1
    return actions, Action(default_q, default.n_rows, 0., default.flags), quotes


def make_policy(timedb, batch, *, margin_percent=10, row_target=None):
    if margin_percent not in (0, 10, 20, 30):
        raise ValueError("unregistered time margin")
    edge = import_module("experiments.gemma-serving.mixedq_policy")
    return edge.EdgeR2Policy(timedb, batch, model_block_rows=B, physical_block_scale=1,
                             arm="include_zero" if margin_percent else "control",
                             latency_margin=margin_percent / 100., row_target=row_target)


def advance(driver, policy, gains, *, reserve=False):
    wave = import_module("experiments.sdar-serving.srt_wave")
    probe = environ.get("SDAR_WAVE_TIMING") is not None
    if probe:
        from time import perf_counter_ns
        tick0 = perf_counter_ns()
    menus, defaults, quotes = zip(*(menu_for(live.state, gains) for live in driver.live))
    if probe:
        tick1 = perf_counter_ns()
    ids = [live.state.spec.request_id for live in driver.live]
    decision = policy.plan_menus(menus, quoted_defaults=defaults, rids=ids)
    if probe:
        tick2 = perf_counter_ns()
    actions = decision["actions"]
    picked = []
    offers = [{a.offer for a in (*menu, safe)} for menu, safe in zip(menus, defaults, strict=True)]
    for rid, action, choices, allowed in zip(ids, actions, quotes, offers, strict=True):
        offer = action["offer"]
        quote = choices[offer]
        if (action["rid"] != rid or offer not in allowed
                or (action["quoted_rows"], action["flags"]) != (len(quote.rows), quote.flags)):
            raise RuntimeError("allocator action does not match live SDAR quote")
        picked.append(quote)
    if sum(len(x.rows) for x in picked) != decision["actual_q"]:
        raise RuntimeError("allocator total does not match physical quotes")
    if probe:
        tick3 = perf_counter_ns()
        driver.budget_wave_marks = (
            (tick1 - tick0) / 1e6, (tick2 - tick1) / 1e6, (tick3 - tick2) / 1e6,
            int(decision["actual_q"]))
    selected, events, plan = wave.execute(driver, [a["offer"] for a in actions], reserve=reserve,
                                           quotes=picked)
    for quote, (_, call, _), event in zip(picked, selected, events, strict=True):
        if ((call.rows, call.sampled) != (quote.rows, quote.sampled)
                or event["Q"] != len(quote.rows) or event["T2T"] != 0):
            raise RuntimeError("executed SDAR wave differs from quoted physical positions")
    return decision, selected, events, plan
