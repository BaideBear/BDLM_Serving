"""Verify raw receipts on n164; write only aggregate metrics and provenance."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from independent import read, receipts
from screen import digest, need

FULL_LAYERS = frozenset({5, 11, 17, 23, 29})  # Pinned Gemma checkpoint's decoder layout.
SLIDING_WINDOW = 1024


def audit(payload):
    raw = payload["raw"]
    assert raw["error"] is None and not payload["outstanding"]
    assert type(raw["score"]["correct"]) is bool and raw["layer_count"] == 30
    events, dec, enc = (raw[k] for k in ("events", "decoder", "encoder"))
    origin = len(raw["prompt"])
    assert enc[0] == [list(range(origin)), raw["prompt"]]
    marks = {m["tick"]: m for m in payload["marks"]}
    assert len(marks) == len(payload["marks"]) and set(marks) <= set(range(len(events)))
    widths = [len(p) for p, _ in dec]
    expected_projectors = {f"{l}:{q}" for l in range(30) for q in ("q_proj", "k_proj")}
    assert expected_projectors <= raw["layers"].keys()
    assert all(v == widths for v in raw["layers"].values())
    assert raw["positions"] == [p for p, _ in dec]
    assert len(events) == len(dec) == len(raw["argmax"]) and 0 < min(widths) <= max(widths) <= 32
    debt, accepted, seen, prev = set(), set(), set(), set()
    verified, output, work = [], [], [["encoder", origin]]
    head, enc_index, age = 0, 1, 0
    for tick, (e, (pos, values)) in enumerate(zip(events, dec)):
        p, = e["parts"]
        base = origin + 256*head
        local = set(p["rows"])
        assert tick == e["tick"] and e["ordinal"] == p["ordinal"] == head
        assert e["offer"] == 32 and not e.get("full_admission") and not e.get("discarded")
        assert pos == e["positions"] == sorted(base+r for r in local)
        assert e["q"] == e["decoder_Q"] == e["history_Q"] == len(pos) == len(values)
        assert e["decoder_F"] == 1 and local <= set(range(256))
        assert e["head_initialized_before"] == len(seen) and e["head_mask_before"] == 256-len(accepted)
        assert debt == set(p["dirty_before"])
        assert e["dirty_before_absolute"] == sorted(base+r for r in debt)
        sampled = set(p["sampled"])
        writes = set(p["admitted"]) | set(p["revoked"]) | set(p["input_changed"])
        assert writes <= sampled <= local
        assert age == p["age_before"] and p["age_after"] == age+bool(sampled)
        assert e["sampled_absolute"] == sorted(base+r for r in sampled)
        assert e["written_absolute"] == sorted(base+r for r in writes)
        m = marks.get(tick)
        if m:
            delay, cold = m["delay"], m["cold"]
            assert p["phase"] == "sample" and tick-1 not in marks and tick+1 not in marks
            assert m["head"] == head and m["pending_before"] == e["dirty_before_absolute"]
            assert len(debt) == 32 and delay == min(prev & debt) and delay not in accepted
            assert cold == min(set(range(256))-seen)
            assert local == (debt-{delay}) | {cold} and sampled == {cold}
            assert m["cold_id"] == values[pos.index(base+cold)]
            bank = sorted(seen | local)
            assert len(m["hidden_layers"]) == 30
            assert sorted(x[0] for x in m["hidden_layers"]) == list(range(30))
            for layer, prefix, column, width in m["hidden_layers"]:
                expected = base if layer in FULL_LAYERS else min(base, SLIDING_WINDOW-1)
                assert prefix == expected
                assert column == prefix + bank.index(delay) and width == prefix+len(bank)-1
            paid_pos, paid_ids = dec[tick+1]
            assert m["repaid_tick"] == tick+1 and events[tick+1]["ordinal"] == head
            assert base+delay in paid_pos and paid_ids[paid_pos.index(base+delay)] == m["delayed_id"]
            assert m["repaid_layers"] == list(range(30))
        else:
            assert debt <= local
        debt = (debt-local) | writes
        assert debt == set(p["dirty_after"]) and e["dirty_after_absolute"] == sorted(base+r for r in debt)
        new = (accepted | set(p["admitted"])) - set(p["revoked"])
        prev = (set(p["input_changed"]) & sampled) - accepted - new - (
            set(p["admitted"]) | set(p["revoked"]) | set(p["edited"]))
        accepted, age = new, p["age_after"]
        seen |= local
        work.append(["decoder", len(pos)])
        if p["phase"] == "verify":
            assert not sampled and pos == list(range(base+len(verified), base+len(verified)+len(pos)))
            top = raw["argmax"][tick]
            assert len(top) == len(pos)
            verified.extend(top)
        else:
            assert not verified
        ef = e["encoder_F"]
        assert ef in (0, 1) and bool(ef) == bool(e["encoded"]) and e["encoder_Q"] == 256*ef
        if ef:
            assert len(verified) == 256 and not debt and not (set(verified) & set(raw["eos"]))
            assert enc[enc_index] == [list(range(base, base+256)), verified]
            work.append(["encoder", 256])
            output.extend(verified)
            verified, head, enc_index, age = [], head+1, enc_index+1, 0
            accepted, seen, prev = set(), set(), set()
    stop = next((i+1 for i,t in enumerate(verified) if t in raw["eos"]), None)
    assert not debt and verified and enc_index == len(enc) and work == raw["work"]
    assert output + verified[:stop] == raw["output"] and 0 < len(raw["output"]) <= 2048
    assert stop is not None or len(raw["output"]) == 2048
    return dict(correct=raw["score"]["correct"], N=sum(t not in raw["special"] for t in raw["output"]),
                F=len(dec)+enc_index-1, decoder_F=len(dec), decoder_Q=sum(widths),
                encoder_F=enc_index-1, encoder_Q=256*(enc_index-1), peak_Q=max(widths),
                terminal="eos" if stop is not None else "cap", output_sha256=digest(raw["output"]))


def pair(stock, treatment, row):
    a, b = stock["raw"], treatment["raw"]
    assert a["identity"] == b["identity"] and a["prompt"] == b["prompt"]
    assert a["prompt_sha256"] == b["prompt_sha256"] == digest(a["prompt"])
    assert not stock["marks"] and row["applied"] == len(treatment["marks"])
    actual = audit(stock), audit(treatment)
    for key, counts in zip(("strict","treatment"), actual):
        assert all(row[key][k] == v for k,v in counts.items())
    if treatment["marks"]:
        m = treatment["marks"][0]
        i = m["tick"]
        assert all(a[k][:i] == b[k][:i] for k in ("events", "decoder", "argmax"))
        e = a["events"][i]
        pos, ids = a["decoder"][i]
        delayed = len(a["prompt"])+256*m["head"]+m["delay"]
        assert e["ordinal"] == m["head"] and e["route"] == "drain" and not e["sampled_absolute"]
        assert e["q"] == len(m["pending_before"]) == 32 and m["pending_before"] == pos
        assert ids[pos.index(delayed)] == m["delayed_id"]
    else:
        assert all(a[k] == b[k] for k in a if k not in ("score", "provenance"))
    return actual


def pilot(reg):
    folder = Path(reg["reuse_path"])
    b = (folder/"complete.json").read_bytes()
    assert sha256(b).hexdigest() == reg["reused_seal"]
    assert sha256((folder/"one-tick-registration.json").read_bytes()).hexdigest() == reg["old_registration_sha"]
    assert receipts(folder) == reg["independent"]
    ticket = json.loads((folder/"one-tick-registration.json").read_bytes())
    parent = Path(ticket["parent_path"])
    info = {c["index"]: c for c in ticket["panel"]}
    seal = json.loads(b)
    rows = {}
    for row in seal["pairs"]:
        i = row["index"]
        stock = json.loads(read(parent/"raw"/f"strict-{i:02}.json", info[i]["stock_raw_sha"]))
        # Legacy strict tapes predate the intervention metadata.
        stock = {**stock, "marks": [], "outstanding": []}
        tr = json.loads(read(folder/"raw"/f"treatment-{i:02}.json", seal["treatment_sha"][str(i)]))
        pair(stock, tr, row)
        rows[i] = row
    assert set(rows) == set(reg["reused"])
    return rows


def shard(reg, reg_sha, path, card, partial=False):
    assert path.parent.name == card
    if partial:
        events = (path/"progress.ndjson").read_bytes().rsplit(b"\n",1)[0].splitlines()
        worker, *events = (json.loads(e) for e in events)
        seal = {"worker":worker, "pairs":[e for e in events if e["kind"] == "pair"]}
    else:
        assert (path/"pipeline.exit").read_text().split() == ["0", "0"]
        seal = json.loads((path/"complete.json").read_bytes())
        assert seal["count"] == len(reg["shards"][card])
    worker = seal["worker"]
    assert worker["card"] == card and worker["registration_sha256"] == reg_sha
    assert worker["offer"] == 32 and worker["cap"] == 2048
    assert worker["source_sha256"] == reg["source_sha"] and worker["factor_sha256"] == reg["factor_sha"]
    assert worker["torch"] == "2.6.0+cu124" and worker["transformers"] == "5.12.0"
    uuids = {"A0":"GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1", "A3":"GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c"}
    assert worker["uuid"] == uuids[card]
    rows = {}
    for row in seal["pairs"]:
        i = row["index"]
        assert i not in rows and i in reg["shards"][card]
        arms = [json.loads(read(path/"raw"/f"{arm}-{i:02}.json", row["tape_sha"][arm]))
                for arm in ("strict", "treatment")]
        for p in arms:
            raw = p["raw"]
            assert raw["identity"] == reg["identity"][str(i)]
            assert all(raw["provenance"][k] == worker[k] for k in raw["provenance"])
        pair(*arms, row)
        rows[i] = row
    if not partial:
        assert set(rows) == set(reg["shards"][card])
    return rows


def summary(rows):
    n = len(rows)
    arms = {}
    for arm in ("strict", "treatment"):
        x = [r[arm] for r in rows]
        out = {k:sum(t[k] for t in x) for k in ("correct","N","F","decoder_Q","encoder_F","encoder_Q")}
        arms[arm] = dict(out, n=n, TPF=sum(t["N"]/t["F"] for t in x)/n,
                         TE=out["N"]/out["decoder_Q"], peak_Q=max(t["peak_Q"] for t in x))
    return dict(arms, rescued=sum(not r["strict"]["correct"] and r["treatment"]["correct"] for r in rows),
                lost=sum(r["strict"]["correct"] and not r["treatment"]["correct"] for r in rows),
                exposed=sum(r["applied"]>0 for r in rows), deferrals=sum(r["applied"] for r in rows))


def main():
    from argparse import ArgumentParser
    p = ArgumentParser()
    p.add_argument("registration", type=Path)
    p.add_argument("attempts", type=Path, nargs="*")
    p.add_argument("--partial", action="store_true", help="Validate received pairs; do not publish metrics")
    args = p.parse_args()
    raw = args.registration.read_bytes()
    reg, seal = json.loads(raw), sha256(raw).hexdigest()
    rows = pilot(reg)
    counts = {"reused_A0": len(rows)}
    for path in args.attempts:
        card = path.parent.name
        assert card not in counts
        more = shard(reg, seal, path, card, args.partial)
        assert not rows.keys() & more.keys()
        rows.update(more)
        counts[card] = len(more)
    result = dict(registration_sha=seal, independent_pairs=counts)
    if not args.partial:
        need(set(rows) == set(range(90)), "Not a complete 90")
        result["cohorts"] = {k:dict(summary([rows[i] for i in subset]), IBS=reg["ibs_decoder_reference"][k])
                             for k, subset in [("original-0-29",range(30)), ("added-30-89",range(30,90)),
                                               ("all-0-89",range(90))]}
        result["cohorts"]["added-minus-six-screen"] = summary(
            [rows[i] for i in range(30,90) if i not in reg["reused"]])
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
