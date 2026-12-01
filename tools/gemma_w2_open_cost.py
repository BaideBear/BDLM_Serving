"""Check the exact 6+84 Gemma Q512 receipts and export only scores, counts and hashes."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean


def load(p):
    return json.loads(p.read_bytes())


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def export(root, manifest):
    pilot, formal = [root / f"gemma-q512-active-w2-eos-open-h0-{s}-v1" for s in ("six", "quality84")]
    audit = load(formal / "compact-verified.json")
    reg = load(formal / "registration.json")
    proof = load(formal / "loaded.json")
    screen = set(map(int, reg["reuse"]))
    check(reg["panel"] == manifest["samples"] and reg["samples_sha"] == manifest["samples_sha256"]
          and sorted(reg["fresh"] + list(screen)) == list(range(90)) and len(screen) == 6, "panel changed")
    out = []
    for i, case in enumerate(audit["cases"]):
        check(case["index"] == i and case["identity"] == reg["panel"][i]
              and not case["failures"] and not case["fork_error"], "missing or invalid case")
        d = pilot if i in screen else formal
        arms, ids = {}, {}
        for arm in ("stock", "veto"):
            data = (d / f"{i:02d}-{arm}.json").read_bytes()
            h = sha256(data).hexdigest()
            check(h == case["receipts"][arm] and (i not in screen or h == reg["reuse"][str(i)][arm]), "receipt drift")
            raw = json.loads(data)
            a = case["arms"][arm]
            m = raw["metrics"]
            pre, *events = raw["bill"]
            dec = [v for k, v in events if k == "decoder"]
            enc = [v for k, v in events if k == "encoder"]
            check(pre[0] == "encoder" and len(events) == m["F"] == len(dec)+len(enc)
                  and set(dec) <= {256,512} and all(x == 256 for x in enc)
                  and sum(dec) == m["D_Q"] and raw["projection_modules"] == 85
                  and len(dec) == m["D"] and len(enc) == m["E"] and m["dual"] == dec.count(512)
                  and len(dec) == len(raw["positions"]) and list(map(len, raw["positions"])) == dec,
                  "invalid physical ledger")
            ids[arm] = raw["ids"]
            check(sum(t not in proof["special_ids"] for t in ids[arm]) == m["N"]
                  and all(m[k] == a[k] for k in m), "score/bill mismatch")
            arms[arm] = dict(sha256=h, **{k:a[k] for k in ("correct","N","F","D_Q","E","dual","opens","delivered","discarded")})
        check((ids["stock"] == ids["veto"]) == case["ids_equal"], "output comparison")
        out.append(dict(index=i, equal_ids=case["ids_equal"], **arms))
    check(len(out) == 90 and audit["clean_control"] is True, "incomplete confirmation")
    cohorts = {}
    lookup = {"full":"descriptive90", "original30":"original30", "new60":"additional60", "external84":"blind84"}
    for key, inds in (("full", range(90)), ("original30", range(30)), ("new60", range(30,90)),
                      ("external84", sorted(set(range(90))-screen))):
        cohort = {}
        for arm in ("stock", "veto"):
            rows = [out[i][arm] for i in inds]
            totals = {k:sum(r[k] for r in rows) for k in rows[0] if k != "sha256"}
            tpf, te = mean(r["N"]/r["F"] for r in rows), totals["N"]/totals["D_Q"]
            old = audit["cohorts"][lookup[key]]["arms"][arm]
            check(all(v == (old[k] if k in old else old["tail"][k]) for k,v in totals.items())
                  and abs(tpf-old["macro_TPF"])<1e-10 and abs(te-old["pooled_TE"])<1e-10, "cohort mismatch")
            cohort[arm] = dict(requests=len(rows),macro_TPF=tpf,pooled_TE=te,**totals)
        native = audit["cohorts"][lookup[key]]["native_q256"]
        cohort["native"] = dict(requests=native["n"], **{k:native[k] for k in ("correct","macro_TPF","pooled_TE","N","F","D_Q")})
        cohorts[key] = cohort
    return dict(cases=out, cohorts=cohorts, exploratory=sorted(screen), source=proof["registration"],
                audit_sha256=sha256((formal/"compact-verified.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("manifest", type=Path)
    a = p.parse_args()
    print(json.dumps(export(a.root, load(a.manifest)), separators=(",",":"), sort_keys=True))
