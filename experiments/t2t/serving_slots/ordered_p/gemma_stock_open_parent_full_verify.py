"""n164 streaming audit of complete paired Q32 traces. No model or CUDA imports."""
from collections import Counter, defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys

from gemma_q32_mother import BILLS, EOS, check_tapes, need, signature

QUAL = [0,13,14,20,76]
GPU = "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5"


def pair(s, l, ref):
    a, t = s["trace"], l["trace"]
    old, out = s["out"], l["out"]
    need(s["arm"] == "S" and l["arm"] == "L" and s["q"] == l["q"] == 32 and
         s["p"] == l["p"] == [1,4] and s["gpu"] == l["gpu"] == GPU and
         s["identity"] == l["identity"] == ref["identity"] and
         old["input_sha256"] == out["input_sha256"] == ref["input_sha256"], "pair identity")
    check_tapes(old,a)
    need(signature(a) == ref["trace"] and signature(old) == ref["out"], "historical S trajectory mismatch")
    n, steps = l["prefix_ticks"], t["steps"]
    need(0 < n <= len(a["steps"]) and n <= len(steps), "prefix length")
    for k in ("steps","positions","physical_argmax"):
        need(t[k][:n] == a[k][:n] and len(t[k]) == len(steps), "pre-OPEN tape: "+k)
    k = sum(e["encoded"] for e in steps[:n])
    need(t["physical"][:1+k+n] == a["physical"][:1+k+n] and t["encoder"][:1+k] == a["encoder"][:1+k]
         and t["notes"] == [v for v in a["notes"] if v["tick"] < n] and t["n_projection_sites"] == 85,
         "pre-OPEN state")
    need(bool(l["exposed"]) == (n<len(steps)), "exposure")
    if not l["exposed"]:
        need(out == old and t == a, "unexposed L != same-card S")
    else:
        need(steps[n]["route"] == "open32", "first intervention")
    origin = len(t["encoder"][0][0])
    expected_enc = [t["encoder"][0]]
    physical = [["encoder",origin]]
    generated, sealed = [], []
    head, tail = 0, None
    init, debt, accepted, age = (defaultdict(set),defaultdict(set),defaultdict(set),Counter())
    counts = Counter()
    rebuild = set()
    for j,(e,pos,top) in enumerate(zip(steps,t["positions"],t["physical_argmax"])):
        route, parts = e["route"], e["parts"]
        base = origin+head*256
        q = len(pos)
        need(e["tick"] == j and e["ordinal"] == head and 0 < q == len(top) == e["q"] == e["decoder_Q"] <= 32
             and e["offer"] == 32 and e["decoder_F"] == 1 and e["positions"] == pos == sorted(set(pos))
             and pos == [origin+256*p["ordinal"]+i for p in parts for i in p["rows"]], "physical tick")
        counts[route] += 1
        physical.append(["decoder",q])
        if j >= n:
            need(e["mask_layers"] == 30, "mask layers")
        if route == "open32":
            sig = e["signal"]
            need(not rebuild and tail is None and head+1 < 8 and j and sig["tick"] == j-1 and
                 sig["ordinal"] == head == steps[j-1]["ordinal"] and bool(steps[j-1]["parts"][0]["sampled"])
                 and 0 < sig["unresolved"] == 256-len(accepted[head]) <= 64 and sig["no_accepted_eos"] and
                 e["head_unchanged"] and len(parts)==1 and parts[0]["ordinal"] == e["opened"] == head+1 and
                 not init[head+1] and parts[0]["rows"] == parts[0]["sampled"] == list(range(32)), "OPEN32")
            tail = head+1
        else:
            need(parts[0]["ordinal"] == head and (len(parts)==1 or
                 (len(parts)==2 and parts[1]["ordinal"] == tail and route in ("drain","sparse"))), "head plan")
            if j >= n:
                need(e["head_plan"] == [base+i for i in parts[0]["rows"]]
                     and e["head_sample_plan"] == [base+i for i in parts[0]["sampled"]], "head reservation")
            if len(parts)==2:
                need(e["split_layers"] == 30 and len(parts[1]["rows"]) <= 32-len(e["head_plan"]), "mixed budget")
                counts["mixed"] += 1
        if rebuild:
            need(route=="rebuild", "used old epoch before KV rebuild")
        if route=="rebuild":
            rows = parts[0]["rows"]
            need(rebuild and set(rows) <= rebuild and set(sorted(debt[head])[:32]) <= set(rows) and
                 not parts[0]["sampled"], "unpaid rebuild")
            rebuild.difference_update(rows)
        for p in parts:
            b = p["ordinal"]
            rows, sample = set(p["rows"]), set(p["sampled"])
            need(rows and rows <= set(range(256)) and sample <= rows and set(p["dirty_before"]) == debt[b]
                 and p["age_before"] == age[b] and p["age_after"] == age[b]+bool(sample) <= 48, "clock/debt in")
            written = set(p["admitted"])|set(p["revoked"])|set(p["input_changed"])
            need(written <= sample and not(set(p["admitted"]) & accepted[b]) and set(p["revoked"]) <= accepted[b],
                 "invalid write or acceptance transition")
            debt[b] = (debt[b]-rows)|written
            init[b].update(rows)
            accepted[b] = (accepted[b]-set(p["revoked"]))|set(p["admitted"])
            age[b] += bool(sample)
            need(set(p["dirty_after"]) == debt[b], "debt out")
        old_len = len(generated)
        if route in ("verify","verify_paid"):
            need(not debt[head] and len(init[head])==256 and len(parts)==1 and not parts[0]["sampled"] and
                 pos==list(range(base+len(sealed),base+len(sealed)+32)), "unsealed/undercovered verify")
            sealed.extend(top)
            stop = next((k+1 for k,x in enumerate(sealed) if x in EOS),None)
            if stop or len(sealed)==256:
                generated.extend(sealed[:stop])
                ending = stop is not None or len(generated) == 2048
                need(bool(e["encoded"]) == (not ending) and ending == (j==len(steps)-1), "terminal ownership")
                if stop and len(sealed)<256:
                    need(e["verified_eos_end"]==stop, "early EOS index")
                    counts["early_eos"] += 1
                if e["encoded"]:
                    need(len(sealed)==256 and e["promoted"]==tail, "promotion without full paid block")
                    physical.append(["encoder",256])
                    expected_enc.append([sealed,list(range(base,base+256))])
                    head += 1
                    if tail is not None:
                        rebuild = set(init[head])
                        counts["promoted"] += 1
                    tail = None
                elif tail is not None:
                    need(e["discarded"] == [tail], "unaccounted tentative canvas")
                    counts["discarded"] += 1
                    tail = None
                sealed = []
        else:
            need(not e["encoded"] and "verified_eos_end" not in e, "invalid close")
        if j>=n:
            need(e["published"] == len(generated)-old_len and e["resident_dirty_after"] ==
                 ({str(b):sorted(debt[b]) for b in [head]+([] if tail is None else [tail])}
                  if j+1<len(steps) else {}), "publication/debt ledger")
        need(e["encoder_F"]==int(e["encoded"]) and e["encoder_Q"]==256*e["encoder_F"], "encoder bill")
    need(not sealed and not rebuild and tail is None and generated==out["output_ids"] and
         (generated[-1] in EOS or len(generated)==2048) and
         t["encoder"]==expected_enc and t["physical"]==physical and
         out["decoder_Q"]==sum(map(len,t["positions"])) and out["decoder_F"]==len(steps)
         and out["encoder_F"]==len(expected_enc)-1 and out["encoder_Q"]==256*out["encoder_F"]
         and out["F"]==out["encoder_F"]+out["decoder_F"], "end-to-end ledger")
    return dict(index=s["identity"]["index"], exposed=l["exposed"], counts=dict(counts),
                S={k:old[k] for k in BILLS}, L={k:out[k] for k in BILLS})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase",choices=["full-qual","full90"])
    ap.add_argument("--tee",type=Path,help="write the raw stream while auditing stdin on n164")
    ap.add_argument("--manifest",type=Path, required=True)
    args=ap.parse_args()
    phase=args.phase
    indices=QUAL if phase=="full-qual" else list(range(90))
    goldpath=Path("sealed-controls.json")
    need(sha256(goldpath.read_bytes()).hexdigest()=="dbd6daa0489a10548ce88daceb1e6649fe2a27a2ecc7b528b9dd97259665b239","mother seal")
    gold=json.loads(goldpath.read_bytes())
    rows=[]
    s=None
    loaded=done=False
    raw=sha256()
    sink=args.tee.open("xb") if args.tee else None
    with Path(phase+"-progress.jsonl").open("x") as progress:
        for line in sys.stdin.buffer:
            if sink:
                sink.write(line)
                sink.flush()
            raw.update(line)
            if not line.startswith(b'{"kind":'):
                continue
            o=json.loads(line)
            need(o["mode"]==phase and not done,"unexpected stream")
            if o["kind"]=="loaded":
                need(not loaded and o["uuid"]==GPU,"GPU header")
                loaded=True
            elif o["kind"]=="complete":
                need(loaded and o["indices"]==indices and len(rows)==len(indices) and s is None,"incomplete run")
                done=True
            else:
                i=indices[len(rows)]
                need(o["kind"]=="arm" and loaded and o["index"]==i,"unexpected case")
                if s is None:
                    need(o["arm"]=="S","expected S")
                    s=o["receipt"]
                else:
                    need(o["arm"]=="L","expected L")
                    row=pair(s,o["receipt"],gold[str(i)])
                    rows.append(row)
                    progress.write(json.dumps(row,separators=(",",":"))+"\n")
                    progress.flush()
                    s=None
    need(done,"missing completion")
    if sink:
        sink.close()
    routes=sum((Counter(r["counts"]) for r in rows), Counter())
    need(all(routes[k] for k in ("open32","mixed","promoted","rebuild","early_eos","drain","verify"))
         and all(sum(r["counts"].get(k,0) for r in rows)==routes[k] for k in routes), "coverage")
    result=dict(valid=True,phase=phase,indices=indices,manifest=sha256(args.manifest.read_bytes()).hexdigest(),
                raw_sha256=raw.hexdigest(), counts=dict(routes),exposed=sum(r["exposed"] for r in rows),
                totals={arm:{k:sum(r[arm][k] for r in rows) for k in BILLS} for arm in ("S","L")})
    with Path(phase+"-verify.json").open("x") as f:
        json.dump(result,f,indent=2)


if __name__=="__main__":
    main()
