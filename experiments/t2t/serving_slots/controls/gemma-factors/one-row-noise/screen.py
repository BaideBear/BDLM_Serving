"""Score-blind registration from the six sealed A0 Q32 stock tapes."""
from hashlib import sha256
import json
from pathlib import Path
import sys

PANEL = (7, 13, 25, 33, 55, 71)
SOURCE = "24c09f2bd2fcaa31d5a651ee0fe1b7c107f67afad7d79d91308875902a3d0097"
PARENT = "b806e034f6aa4d5a331c35c01d4cb1d7ba8ba4fcfea499bad0ffd185726f6804"


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def rejected_changes(part, before, after):
    return (set(part["input_changed"]) & set(part["sampled"])) - before - after - (
        set(part["admitted"]) | set(part["edited"]) | set(part["revoked"]))


def scan(raw):
    accepted, previous, seen = set(), set(), set()
    head, hits = -1, []
    for e in raw["events"]:
        p, = e["parts"]
        if e["ordinal"] != head:
            need(e["ordinal"] == head+1, "Unexpected block change")
            head, accepted, previous, seen = e["ordinal"], set(), set(), set()
        need(e["head_initialized_before"] == len(seen) and e["head_mask_before"] == 256-len(accepted),
             "Parent state cannot be replayed")
        rows, due = set(p["rows"]), set(p["dirty_before"])
        targets = previous & due
        if (e["route"] == "drain" and not p["sampled"] and len(due) == len(rows) == 32
                and due == rows and len(seen) < 256 and targets):
            hits.append(dict(tick=e["tick"], head=head, delay=min(targets),
                             cold=min(set(range(256))-seen), eligible=len(targets)))
        after = (accepted | set(p["admitted"])) - set(p["revoked"])
        previous = rejected_changes(p, accepted, after)
        accepted = after
        seen |= rows
    return hits


def prefix(raw, tick):
    return digest({k: raw[k][:tick] for k in ("events", "decoder", "argmax")})


def main(parent, runner_sha):
    seal = (parent/"complete.json").read_bytes()
    need(sha256(seal).hexdigest() == PARENT and (parent/"pipeline.exit").read_text().split() == ["0", "0"],
         "Wrong sealed stock archive")
    complete = json.loads(seal)
    summaries = {p["index"]:p["strict"] for p in complete["pairs"]}
    panel = []
    for i in PANEL:
        key = f"strict-{i:02}"
        blob = (parent/"raw"/(key+".json")).read_bytes()
        need(blob.endswith(b"\n") and sha256(blob[:-1]).hexdigest() == complete["tape_sha"][key],
             "Stock raw receipt drift")
        raw = json.loads(blob)["raw"]
        need(raw["identity"]["index"] == i and raw["error"] is None
             and raw["provenance"]["source_sha256"] == SOURCE, "Wrong stock source")
        hits = scan(raw)
        need(bool(hits), "No physical stock exposure")
        first = hits[0]
        e = raw["events"][first["tick"]]
        pos, ids = raw["decoder"][first["tick"]]
        absolute = len(raw["prompt"])+256*first["head"]+first["delay"]
        panel.append(dict(raw["identity"], prompt_sha256=raw["prompt_sha256"],
                          first=first, count=len(hits), stock_raw_sha=complete["tape_sha"][key],
                          pre_fork_sha=prefix(raw, first["tick"]), due=e["dirty_before_absolute"],
                          delayed_id=ids[pos.index(absolute)], strict=summaries[i]))
    print(json.dumps(dict(panel=panel, offer=32, deadline=1, qualify=7, treatment_only=True, no_90=True,
                          source_sha=SOURCE, runner_sha=runner_sha, parent_path=str(parent),
                          parent_seal=PARENT, score_fields_used_for_choice=[]),
                     sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
