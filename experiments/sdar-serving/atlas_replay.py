"""Audit one GPU atlas question by replaying token writes, without rerunning the model."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .atlas_export import compact, ENTRIES_SHA, PATHS, require


def digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def records(file):
    with file.open() as stream:
        for line in stream:
            yield json.loads(line)


def replay(file, path, entry, prompt, mask, eos):
    compacted, raw_sha = compact(file, entry, path, eos)
    origin = len(prompt)
    end = origin + 512
    ids = list(prompt) + [mask] * (((end + 31) // 32) * 32 - origin)
    head = origin // 32 * 32
    totals = Counter()

    def apply(event, stock=False):
        offer, rows = event["offer"], event["rows"]
        width = 64 if offer == 64 else 32
        require(event["head_before"] == head and len(rows) == event["Q"]
                and event["F"] == 1 and event["lm_head_rows"] == len(rows)
                and event["layer_query_rows"] == event["layer_kv_writes"]
                and set(event["layer_query_rows"]) == {len(rows)}, "physical projection mismatch")
        if stock:
            # Stock W2 projects virtual tail slots with clamped position IDs.
            require(rows == [min(head+i, len(ids)-1) for i in range(64)]
                    and event["write_rows"] == list(range(head, head+64)), "stock row mapping")
        else:
            require(rows == sorted(set(rows)) and all(head <= i < min(head+width, len(ids))
                    for i in rows) and (offer < 32 or rows == list(range(head, head+width))),
                    "probe outside physical budget window")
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
    for r in records(file):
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
        after = apply(mother, stock=stock)
        if stock:
            require(digest(after) == mother["tokens_sha256"], "stock result mismatch")
            ids, head = after, mother["head_after"]
        s = r["state"]
        if s is not None:
            eligible = set(range(max(origin, head), min(head+32, end)))
            masks = [i for i in range(head, head+32) if ids[i] == mask]
            initialized, dirty = set(s["initialized"]), set(s["dirty"])
            require(s["head"] == head and digest(ids) == s["ids_sha256"]
                    and s["mask_rows"] == masks and s["valid"] == len(eligible)
                    and s["M"] == len(eligible.intersection(masks))
                    and s["U"] == len(eligible - initialized)
                    and s["D"] == len(eligible & dirty), "incorrect decision state")
        for arm in r["scan"]:
            require(digest(apply(arm)) == arm["after_ids_sha256"], "probe result mismatch")
            totals["probe_F"] += 1
            totals["probe_M2T"] += arm["M2T"]
        if not stock:
            ids, head = after, mother["head_after"]
        totals["mother_F"] += 1
        totals["mother_M2T"] += mother["M2T"]
    return dict(raw_sha256=raw_sha, stop=compacted[4], **totals)


def audit(shard, index):
    m = json.loads((shard / "manifest.json").read_text())
    entries = m["inputs"]["entries"]
    require(m["status"] == "complete" and m["gpu_executed"] is True
            and m["stock_w2_source_verified"] is True and m["flow2_variant"] == "stock"
            and m["cap"] == 512 and 0 <= index < len(entries)
            and all([index, p] in m["completed_trajectories"] for p in PATHS)
            and sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
                       ).hexdigest() == ENTRIES_SHA, "incomplete or non-frozen GPU input")
    entry = entries[index]
    file = lambda p: shard / f"{index:03d}-{p}.jsonl"
    source = next(r for r in records(file("flow2")) if r["kind"] == "source")
    prompt = source["initial_ids"][:entry["length"]]
    return dict(index=index, scope="raw token/row replay; not logit or KV numerical parity",
                paths={p: replay(file(p), p, entry, prompt, m["protocol"]["mask_id"],
                                 m["protocol"]["eos_ids"]) for p in PATHS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(audit(args.shard, args.index), sort_keys=True))
