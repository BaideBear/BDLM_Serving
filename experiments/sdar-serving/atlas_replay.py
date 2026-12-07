"""Audit one GPU atlas question by replaying token writes, without rerunning the model.

FrozenAtlasRequest-v1 rows are clipped to the real output window, so a ragged
last block can project fewer than 32 rows and a Q64 branch can project fewer
than 64. Paid-EOS drains project only the first `offer` dirty rows and never
sample. Those rules apply only when the trace carries the v1 marker; native
W2 and legacy AtlasRequest rows keep the original strict physical window.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .atlas_export import (
    compact, ENTRIES_SHA, FROZEN_V1, LEGACY, PATHS, event_policy, file_policy,
    request_policy, require,
)

B = 32


def digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def records(file):
    with file.open() as stream:
        for line in stream:
            yield json.loads(line)


def _eos_stop(ids, head, origin, end, mask, eos):
    """Mirror FrozenAtlasRequest._retire's contiguous-head EOS scan."""
    for pos in range(max(head, origin), min(head + B, end)):
        if ids[pos] == mask:
            return None
        if ids[pos] in eos:
            return pos + 1
    return None


def _frozen_plan(ids, *, head, origin, end, mask_id, dirty, initialized, offer):
    """Recompute the exact FrozenAtlasRequest v1 row and sample plan."""
    from bdlm_serving.methods.t2t.budget_family import Law
    from bdlm_serving.methods.t2t.unified_rows import Block
    from experiments.t2t.serving_slots.ordered_p.llada_open32 import ordinary
    rows, sampled = [], []
    for start in ((head, head + B) if offer == 64 else (head,)):
        span = tuple(range(max(start, origin), min(start + B, end)))
        if not span:
            continue
        block = Block(
            span[0], len(span), frozenset(i for i in span if ids[i] == mask_id),
            set(dirty) & set(span), set(initialized) & set(span),
        )
        call = ordinary(min(B, offer), block, Law(1, 8))
        rows.extend(span if offer == 64 else call.rows)
        sampled.extend(p for p in call.sampled if p in block.masks)
    return tuple(rows), tuple(sampled)


def audit_rows(event, *, policy, ids, head, origin, end, mask_id, eos_ids,
               dirty=(), initialized=(), menu=()):
    """Validate the actual physical rows a projection claims, not just Q."""
    rows, offer = list(event["rows"]), event["offer"]
    sampled = set(event["sampled_rows"])
    require(len(rows) == event["Q"], "physical Q mismatch")
    require(rows == sorted(set(rows)), "physical rows must be unique and sorted")
    if policy != FROZEN_V1:
        width = 64 if offer == 64 else B
        require(all(head <= i < min(head + width, len(ids)) for i in rows)
                and (offer < B or rows == list(range(head, head + width))),
                "probe outside physical budget window")
        return

    debt = sorted(set(dirty))
    paid = bool(debt) and _eos_stop(ids, head, origin, end, mask_id, eos_ids) is not None
    if paid:
        require(offer != 64 and 64 not in menu, "paid EOS cannot offer Q64")
        require(rows == debt[:offer], "paid EOS rows must be the first debt rows")
        require(not sampled and not event["updates"] and event["M2T"] == 0,
                "paid EOS cannot sample or write")
        return

    require(sampled <= set(rows), "sampled row outside projection")
    require(offer in (4, 8, 16, B, 64), "unknown frozen budget")
    require(offer != 64 or 64 in menu, "Q64 is not legal in this state")
    require(offer != 64 or head + 2 * B <= end, "Q64 has no second block")
    expected_rows, expected_sampled = _frozen_plan(
        ids, head=head, origin=origin, end=end, mask_id=mask_id,
        dirty=dirty, initialized=initialized, offer=offer,
    )
    require(rows == list(expected_rows),
            "frozen rows do not match the v1 plan")
    if not any(ids[r] == mask_id for r in expected_sampled):
        expected_sampled = ()
    require(tuple(event["sampled_rows"]) == expected_sampled,
            "frozen sampled rows do not match the v1 plan")


def replay(file, path, entry, prompt, mask, eos, *, policy=LEGACY):
    compacted, raw_sha = compact(file, entry, path, eos, policy=policy)
    origin = len(prompt)
    end = origin + 512
    ids = list(prompt) + [mask] * (((end + 31) // 32) * 32 - origin)
    head = origin // 32 * 32
    totals = Counter()

    def apply(event, stock=False, request_policy=LEGACY, state=None,
              head_override=None):
        offer, rows = event["offer"], event["rows"]
        event_head = head if head_override is None else head_override
        require(event["head_before"] == event_head and len(rows) == event["Q"]
                and event["F"] == 1 and event["lm_head_rows"] == len(rows)
                and event["layer_query_rows"] == event["layer_kv_writes"]
                and set(event["layer_query_rows"]) == {len(rows)}, "physical projection mismatch")
        if stock:
            # Stock W2 projects virtual tail slots with clamped position IDs.
            require(rows == [min(head+i, len(ids)-1) for i in range(64)]
                    and event["write_rows"] == list(range(head, head+64)), "stock row mapping")
        else:
            audit_rows(event, policy=request_policy, ids=ids, head=event_head,
                       origin=origin, end=end, mask_id=mask, eos_ids=eos,
                       dirty=(state or {}).get("dirty", ()),
                       initialized=(state or {}).get("initialized", ()),
                       menu=(state or {}).get("menu", ()))
        out = ids.copy()
        sampled = set(event["sampled_rows"])
        updates = event["updates"]
        for row, old, new in updates:
            require(row in rows and row in sampled and origin <= row < len(ids)
                    and old == out[row] == mask and new != mask, "invalid MASK write")
            out[row] = new
        in_cap = sum(row < end for row, _, _ in updates)
        require(len(updates) == event["M2T"] and event["T2T"] == 0
                and in_cap == event["M2T_in_cap"]
                and len(updates)-in_cap == event["padding_M2T"], "position tally mismatch")
        if stock:
            for row, old, new in event["control_updates"]:
                require(event["done"] and origin <= row < len(out) and old == out[row]
                        and new in eos, "unexplained control write")
                out[row] = new
        return out

    require(digest(prompt) == entry["input_sha256"], "wrong prompt")
    default_policy = policy
    for r in records(file):
        if r["kind"] == "start":
            default_policy = request_policy(r, default_policy)
        if r["kind"] == "source":
            require(ids == r["initial_ids"], "wrong source canvas")
        if r["kind"] == "summary":
            output = ids[origin:end]
            stop = next((i+1 for i, tid in enumerate(output) if tid in eos), len(output))
            require(output[:stop] == r["output_ids"] and mask not in output[:stop],
                    "replayed output mismatch")
        if "mother" not in r:
            continue
        mother = r["mother"]
        stock = path == "flow2"
        state = r["state"]
        probe_policy = (LEGACY if stock
                        else event_policy(r, "probe", default_policy))
        mother_policy = (LEGACY if stock
                         else event_policy(r, "mother", default_policy))
        after = apply(mother, stock=stock, request_policy=mother_policy, state=state)
        if stock:
            require(digest(after) == mother["tokens_sha256"], "stock result mismatch")
            ids, head = after, mother["head_after"]
        s = state
        probe_state = r.get("normalized_probe_state") or s
        if s is not None:
            eligible = set(range(max(origin, head), min(head+32, end)))
            masks = [i for i in range(head, head+32) if ids[i] == mask]
            initialized, dirty = set(s["initialized"]), set(s["dirty"])
            require(s["head"] == head and digest(ids) == s["ids_sha256"]
                    and s["mask_rows"] == masks and s["valid"] == len(eligible)
                    and s["M"] == len(eligible.intersection(masks))
                    and s["U"] == len(eligible - initialized)
                    and s["D"] == len(eligible & dirty), "incorrect decision state")
        if probe_state is not None and probe_state is not s:
            require(digest(ids) == probe_state["ids_sha256"]
                    and probe_state["head"] % B == 0
                    and probe_state["head"] >= s["head"],
                    "normalized probe state is not on the real token canvas")
        if r["scan"]:
            require(probe_state is not None and "head" in probe_state,
                    "probe arms have no real head state")
        for arm in r["scan"]:
            require(digest(apply(arm, request_policy=probe_policy, state=probe_state,
                                 head_override=(probe_state or {}).get("head")))
                    == arm["after_ids_sha256"], "probe result mismatch")
            totals["probe_F"] += 1
            totals["probe_M2T"] += arm["M2T"]
        if not stock:
            ids, head = after, mother["head_after"]
        totals["mother_F"] += 1
        totals["mother_M2T"] += mother["M2T"]
    return dict(raw_sha256=raw_sha, stop=compacted[4], **totals)


def audit(shard, index, *, prompt=None):
    m = json.loads((shard / "manifest.json").read_text())
    entries = m["inputs"]["entries"]
    completed = {tuple(p) for p in m["completed_trajectories"]}
    present = [p for p in PATHS if (index, p) in completed]
    require(m["status"] == "complete" and m["gpu_executed"] is True
            and m["cap"] == 512 and 0 <= index < len(entries)
            and bool(present)
            and sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
                       ).hexdigest() == ENTRIES_SHA, "incomplete or non-frozen GPU input")
    if "flow2" in present:
        require(m["stock_w2_source_verified"] is True and m["flow2_variant"] == "stock",
                "unverified W2 source")
    if m.get("full_atlas_coverage") is True:
        require(set(present) == set(PATHS), "full flag on a partial atlas")
    entry = entries[index]
    file = lambda p: shard / f"{index:03d}-{p}.jsonl"
    if prompt is None:
        source = next((r for p in (("flow2", "native", "uniform") if "flow2" in present
                                   else tuple(present))
                       for r in records(file(p)) if r["kind"] == "source"), None)
        require(source is not None, "source prompt IDs are required for replay")
        prompt = source["initial_ids"][:entry["length"]]
    prompt = list(prompt)
    return dict(index=index, scope="raw token/row replay; not logit or KV numerical parity",
                full_atlas_coverage=set(present) == set(PATHS),
                paths={p: dict(
                    replay(file(p), p, entry, prompt, m["protocol"]["mask_id"],
                           m["protocol"]["eos_ids"],
                           policy=(FROZEN_V1 if m.get("backend") == "SGLang ModelRunner"
                                   and p == "uniform" else LEGACY)),
                    request_policy=file_policy(
                        file(p),
                        default=(FROZEN_V1 if m.get("backend") == "SGLang ModelRunner"
                                 and p == "uniform" else LEGACY)),
                ) for p in present})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(audit(args.shard, args.index), sort_keys=True))
