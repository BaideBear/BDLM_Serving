"""Translate frozen SDAR controller states to the archived Mixed-Q allocator."""
from dataclasses import dataclass
from importlib import import_module
from math import isfinite

from bdlm_serving.runtime.mixedq_budget_solver import Action
from tools.mixedq_timedb_spread import DRAIN, TAIL

B = 32


@dataclass(frozen=True)
class Quote:
    rows: tuple
    sampled: tuple
    flags: int


def menu_for(state, gains):
    ctrl = state.controller
    if ctrl is None or ctrl.done or not ctrl.frozen_mixedq:
        raise ValueError("expected a live, prefilled frozen SDAR controller")
    head = set(ctrl.span())
    masks = ctrl.masks(head)
    cold = head - ctrl.backend.bank.initialized
    debt = ctrl.dirty & head
    mud = len(masks), len(cold), len(debt)
    quotes = {}
    default_q = B if B in ctrl.menu() else 2 * B
    for q in ctrl.menu():
        # With sampled positions present the menu is not mandatory, and an
        # offer whose (M,U,D,q) cell has no prediction is dropped below. Skip
        # quoting it: the ordinary call is the expensive part of the menu.
        if masks and q != default_q and gains.get(*mud, q) is None:
            continue
        rows, sampled = ctrl._call_plan(q)
        required = ctrl.dirty if ctrl.eos_stop is not None else cold | debt
        closes = not sampled and (ctrl.eos_stop is not None or not masks) and required.issubset(rows)
        quotes[q] = Quote(rows, sampled, (TAIL if rows[-1] >= ctrl.head+B else 0) | (DRAIN if closes else 0))
    default = quotes[default_q]
    mandatory = ctrl.eos_stop is not None or all(not item.sampled for item in quotes.values())
    actions = []
    for q, item in quotes.items():
        if mandatory and q != default_q:
            continue
        gain = gains.get(*mud, q) if item.sampled else 0.
        if gain is not None:
            if not isfinite(gain) or gain < 0:
                raise ValueError("invalid M2T prediction")
            actions.append(Action(q, len(item.rows), gain, item.flags))
    if not actions:
        raise ValueError("SDAR gain table has no prediction for this menu")
    return actions, Action(default_q, len(default.rows), 0., default.flags), quotes


def make_policy(timedb, batch, *, margin_percent=10):
    if margin_percent not in (0, 10, 20, 30):
        raise ValueError("unregistered time margin")
    edge = import_module("experiments.gemma-serving.mixedq_policy")
    return edge.EdgeR2Policy(timedb, batch, model_block_rows=B, physical_block_scale=1,
                             arm="include_zero" if margin_percent else "control",
                             latency_margin=margin_percent / 100.)


def advance(driver, policy, gains, *, reserve=False):
    wave = import_module("experiments.sdar-serving.srt_wave")
    menus, defaults, quotes = zip(*(menu_for(live.state, gains) for live in driver.live))
    ids = [live.state.spec.request_id for live in driver.live]
    decision = policy.plan_menus(menus, quoted_defaults=defaults, rids=ids)
    actions = decision["actions"]
    picked = []
    for rid, action, choices, menu, safe in zip(ids, actions, quotes, menus, defaults, strict=True):
        offer = action["offer"]
        quote = choices[offer]
        if (action["rid"] != rid or offer not in {a.offer for a in (*menu, safe)}
                or (action["quoted_rows"], action["flags"]) != (len(quote.rows), quote.flags)):
            raise RuntimeError("allocator action does not match live SDAR quote")
        picked.append(quote)
    if sum(len(x.rows) for x in picked) != decision["actual_q"]:
        raise RuntimeError("allocator total does not match physical quotes")
    selected, events, plan = wave.execute(driver, [a["offer"] for a in actions], reserve=reserve,
                                           quotes=picked)
    for quote, (_, call, _), event in zip(picked, selected, events, strict=True):
        if ((call.rows, call.sampled) != (quote.rows, quote.sampled)
                or event["Q"] != len(quote.rows) or event["T2T"] != 0):
            raise RuntimeError("executed SDAR wave differs from quoted physical positions")
    return decision, selected, events, plan
