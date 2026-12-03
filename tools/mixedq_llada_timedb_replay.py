"""Measure isolated decoder waves on recorded LLaDA FIFO states."""

from copy import copy, deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median

from bdlm_serving.runtime.mixedq_timedb import fingerprint


def read_rows(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def probe_rounds(rounds):
    """Spread a few seeds through the forced-close and old-table-hit populations."""
    groups = ([r["round"] for r in rounds if r["fallback_reason"]],
              [r["round"] for r in rounds if not r["fallback_reason"]])
    selected = {}
    for group, size in zip(groups, (5, 3)):
        for j in range(min(size, len(group))):
            i = j*(len(group)-1)//(min(size, len(group))-1) if min(size, len(group)) > 1 else 0
            selected[group[i]] = "holdout" if j % 2 else "train"
    return selected


def vectors(requests):
    """Keep the actual offer vector and add evenly spaced per-request row choices."""
    menus = [sorted(r["alternatives"], key=lambda a: (a[1], a[0])) for r in requests]
    actual = tuple(r["offer"] for r in requests)
    shapes = {"recorded": actual}
    for i, tag in enumerate(("small", "low_mid", "middle", "high_mid", "large")):
        offers = tuple(m[(len(m)-1)*i//4][0] for m in menus)
        if offers not in shapes.values():
            shapes[tag] = offers
    return shapes


class LivePhaseReplay:
    def __init__(self, reference: Path, db, *, repeats=10, warmup=3):
        self.history = read_rows(reference/"rounds.jsonl")
        self.environment = json.loads((reference/"environment.json").read_text())
        self.summary = json.loads((reference/"summary.json").read_text())
        self.waves = self.summary["warmup"]+self.history
        self.db = db
        self.probes = probe_rounds(self.history)
        self.repeats, self.warmup = repeats, warmup
        self.trace_sha256 = sha256((reference/"rounds.jsonl").read_bytes()).hexdigest()
        self.index = 0
        self.cases = []
        self.n = self.summary["n_target"]
        if self.summary["status"] != "complete" or len(self.history) != 32 or len(self.waves) != 40:
            raise ValueError("phase replay requires a sealed 32-round FIFO trace")

    def choose(self, ready):
        saved = self.waves[self.index]
        self.index += 1
        if len(ready) != self.n:
            raise ValueError("replay batch size differs from its registered trace")
        for live, row in zip(ready, saved["requests"], strict=True):
            state = live.state
            head = state.ctrl.block(state.head)
            actual = state.spec.request_id, state.ctrl.version, len(head.masks), head.size-len(head.resident), len(head.dirty)
            if actual != tuple(row[k] for k in ("rid", "revision", "M", "U", "D")):
                raise ValueError(f"replay state differs from the recorded input at round {saved['round']}")
        return deepcopy(saved["requests"]), {}

    def verify(self, warmup, rounds):
        for a, b in zip(warmup+rounds, self.waves, strict=True):
            if any(a[k] != b[k] for k in ("round", "n_actual", "actual_Q", "M2T", "committed", "admitted", "observed_phase")):
                raise RuntimeError(f"replay changed the recorded FIFO path at round {b['round']}")
            for c, d in zip(a["requests"], b["requests"], strict=True):
                keys = ("actual_rows", "m2t", "committed", "paid_phase", "retired", "tail_q", "visible_k")
                if any(c[k] != d[k] for k in keys):
                    raise RuntimeError(f"replay altered a recorded request at round {b['round']}")

    def measure(self, driver, ready, chosen, round_id, timer):
        if round_id not in self.probes:
            return
        import torch

        from tools.mixedq_scheduler32 import B, CLOSING, TAIL, phase, settles_head
        from tools.mixedq_timedb_profile import classify

        shapes = vectors(chosen)
        offers_by_request = tuple({q[i] for q in shapes.values()} for i in range(self.n))
        plans = [{q: live.state.select(q) for q in offers}
                 for live, offers in zip(ready, offers_by_request, strict=True)]
        write_slots = []
        for live, options in zip(ready, plans, strict=True):
            driver.reserve(live, max(c.end for c in options.values()))
            write_slots.extend(live.slots[pos] for pos in {p for c in options.values() for p in c.rows})
        slots = torch.tensor(sorted(write_slots), dtype=torch.long, device=driver.runner.device)
        buffers = [kv for layer in range(driver.layers)
                   for kv in driver.runner.token_to_kv_pool.get_kv_buffer(layer)]
        snapshots = [kv.index_select(0, slots) for kv in buffers]

        def restore():
            for kv, snapshot in zip(buffers, snapshots, strict=True):
                kv.index_copy_(0, slots, snapshot)
            timer.stream.synchronize()

        for tag, offers in shapes.items():
            calls = [options[q] for options, q in zip(plans, offers, strict=True)]
            flags = 0
            for live, call in zip(ready, calls, strict=True):
                state = live.state
                if any(p >= state.head+B for p in call.rows):
                    flags |= TAIL
                if settles_head(state, state.ctrl.block(state.head), call):
                    flags |= CLOSING
            self.cases.append(dict(case_id=f"r{round_id:02d}-{tag}", round=round_id,
                                   split=self.probes[round_id], n=self.n, prospective_phase=phase(flags),
                                   actual_q=[len(call.rows) for call in calls], offers=offers,
                                   observed_phase=None, transition_sha256=None, observations=[]))

        order = list(zip(shapes, self.cases[-len(shapes):], strict=True))
        generator = Random(20261203+round_id)
        driver.decoder_timing = timer
        try:
            for attempt in range(self.warmup+self.repeats):
                generator.shuffle(order)
                for tag, record in order:
                    restore()
                    peers = [copy(live) for live in ready]
                    for peer in peers:
                        peer.state = deepcopy(peer.state)
                        peer.srt_req = copy(peer.srt_req)
                        peer.kv_ids = peer.kv_ids.copy()
                    timer.begin()
                    quotes = [p.state.select(q) for p, q in zip(peers, shapes[tag], strict=True)]
                    selected = [(p, call, call.end) for p, call in zip(peers, quotes, strict=True)]
                    jobs = [(p, call.rows, end, end-len(call.rows)) for p, call, end in selected]
                    logits, plan = driver.forward(jobs, selected=selected)
                    lengths = [len(call.rows) for _, call, _ in selected]
                    if lengths != record["actual_q"] or logits.shape[0] != sum(lengths):
                        raise RuntimeError("probe executed a different set of physical Q rows")
                    events = []
                    for (p, call, _), left, right in zip(selected, plan.request_qo_indptr[:-1],
                                                         plan.request_qo_indptr[1:], strict=True):
                        state = p.state
                        state.finish(call, logits[left:right])
                        if {pos for pos in state.ctrl.initialized if p.kv_ids[pos] != state.ids[pos]} != state.dirty:
                            raise RuntimeError("probe left inconsistent resident token versions")
                        events.append(state.last_event)
                    clock = timer.finish()
                    del logits
                    observed = classify({c.phase for _, c, _ in selected}, 0,
                                        any(p.state.done or p.state.last_event["retired"] for p in peers),
                                        any(r.tail_q for r in plan.requests))
                    decision = fingerprint(events)
                    if attempt and (record["observed_phase"], record["transition_sha256"]) != (observed, decision):
                        raise RuntimeError("probe did not repeat the same decoder transition")
                    record.update(observed_phase=observed, transition_sha256=decision)
                    record["observations"].append(dict(warmup=attempt < self.warmup,
                        iteration_wall_ms=clock["iteration_wall_ms"], forward_cuda_ms=clock["forward_cuda_ms"]))
        finally:
            restore()
        for _, record in order:
            measured = [r for r in record["observations"] if not r["warmup"]]
            record.update(S=sum(record["actual_q"]),
                          iter_p50_ms=median(r["iteration_wall_ms"] for r in measured),
                          fwd_p50_ms=median(r["forward_cuda_ms"] for r in measured))
        print(f"phase replay n={self.n} wave={round_id} shapes={len(shapes)}", flush=True)
