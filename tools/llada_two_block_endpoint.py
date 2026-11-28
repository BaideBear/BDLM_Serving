"""Check physical geometry, not just the nominal 2B offer or total Q."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path


def require(test, msg):
    if not test:
        raise ValueError(msg)


def geometry(row):
    meta = row["upstream_sources"]
    require((meta["block_size"], meta["window"]) == (32, 2), "requires physical B32 and two slots")
    calls, events, ticks = row["calls"], row["events"], row["ticks"]
    require(len(calls) == len(events) == len(ticks) + 1 and ticks, "missing prefill or ticks")
    widths = [e["q_tokens"] for e in events]
    require(len(row["layers"]) == 20 and all(w == widths for w in row["layers"]), "projection widths")
    counts = Counter()
    signature = sha256()
    for tick, call, event in zip(ticks, calls[1:], events[1:]):
        head, active = tick["head"], tick["right"] - tick["commit"]
        require(head >= 0 and head % 32 == 0 and active in (1, 2) and
                active == tick["open"] == len(tick["slots"]), "physical slot intervals")
        width = active * 32
        require(all(len(s["ids"]) == len(s["new"]) == 32 for s in tick["slots"]), "slot size")
        require(event["physical_forwards"] == call["batch"] == 1 and
                event["physical_layer_attention_calls"] == 20 and
                event["q_tokens"] == call["physical_rows"] == tick["physical_width"] == width,
                "compact two-block projection bill")
        require(event["absolute_positions"] == list(range(head, head + width)), "absolute query positions")
        signature.update(f"{head}:{active};".encode("ascii"))
        counts[active] += 1
    return dict(single_F=counts[1], dual_F=counts[2], generation_F=len(ticks), decoder_Q=sum(widths[1:]),
                geometry_sha256=signature.hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("records", type=Path, nargs="+", help="Raw, compact-W2-shaped GPU receipts")
    args = ap.parse_args()
    result = {}
    for path in args.records:
        raw = path.read_bytes()
        row = json.loads(raw)
        key = row["index"]
        require(key not in result, "duplicate case")
        result[key] = dict(**geometry(row), raw_sha256=sha256(raw).hexdigest())
    require(sum(v["dual_F"] for v in result.values()) > 0, "zero two-block exposure")
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
