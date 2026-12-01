"""Seal a complete same-device 90-pair run; never turn partial rows into a point."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


def require(check, why):
    if not check:
        raise ValueError(why)


def summary(rows):
    def arm(key):
        cases = [r[key]["case"] for r in rows]
        n, f, q = (sum(c[k] for c in cases) for k in ("N", "F", "Q"))
        return dict(correct=sum(c["correct"] for c in cases),
                    macro_TPF=mean(c["N"]/c["F"] for c in cases), decoder_TE=n/q,
                    N=n, F=f, Q=q, algorithm_failures=sum(bool(c["failure"]) for c in cases),
                    secondary_fallback_opportunities=sum(e["proposal"] is not None
                        for r in rows for e in r[key]["observe"]))
    def won(r, a, b):
        return r[a]["case"]["correct"] and not r[b]["case"]["correct"]
    return dict(n=len(rows), treated_cases=sum(r["first_fork"] is not None for r in rows),
                stock=arm("stock"), single=arm("single"),
                stock_only=sum(won(r,"stock","single") for r in rows),
                single_only=sum(won(r,"single","stock") for r in rows))


def collect(root):
    rows, registrations = {}, {}
    first_protocol = None
    for offset, lane in enumerate(("H0","H4")):
        base = root/lane
        require((base/"exit").read_text().strip()=="0", "Incomplete or failed worker")
        raw = (base/"registration.json").read_bytes()
        reg = json.loads(raw)
        require(reg["protocol"]=="q64-secondary-fallback-v1" and reg["gate"]["status"]=="pass"
                and reg["indices"]==list(range(offset,90,2)), "Unregistered configuration or shard")
        common = [reg["sources"], reg["samples"], {k:v for k,v in reg["stack"].items() if k!="gpu"}]
        require(first_protocol is None or common==first_protocol, "Shard protocols differ")
        first_protocol = common
        registrations[lane] = sha256(raw).hexdigest()
        files = json.loads((base/"complete.json").read_bytes())["files"]
        require(set(files)=={f"{i:02d}.json" for i in reg["indices"]}, "Wrong case set")
        for i in reg["indices"]:
            name=f"{i:02d}.json"
            raw=(base/name).read_bytes()
            require(sha256(raw).hexdigest()==files[name], "Case hash changed")
            r=json.loads(raw)
            a,b=(r[k]["case"] for k in ("stock","single"))
            require(r["index"]==a["index"]==b["index"]==i and i not in rows
                    and all(a[k]==b[k] for k in ("dataset","task_id","seed","input_sha256")),
                    "Mismatched pair")
            rows[i]=r
    ordered=[rows[i] for i in range(90)]
    return dict(protocol="q64-secondary-fallback-v1", samples_sha256=first_protocol[1],
                source_sha256=first_protocol[0], q=64, p=[1,8], thresholds=[.85,.50],
                registration_sha256=registrations, full90=summary(ordered),
                original30=summary(ordered[:30]), new60=summary(ordered[30:]),
                cases=[dict(index=i, task_id=r["stock"]["case"]["task_id"],
                            seed=r["stock"]["case"]["seed"], dataset=r["stock"]["case"]["dataset"],
                            first_fork=r["first_fork"],
                            **{arm:{k:r[arm]["case"][k] for k in ("correct","N","F","Q","failure")}
                               for arm in ("stock","single")}) for i,r in enumerate(ordered)])


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    print(json.dumps(collect(ap.parse_args().run),indent=2,allow_nan=False))
