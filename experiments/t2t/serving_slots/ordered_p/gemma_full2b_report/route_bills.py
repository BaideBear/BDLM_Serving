"""Decompose observed historical direct Q512 minus Flow W2 macro TPF, without inference."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


ARCHIVES = {
    "q512": "10526e4a83cd5eea52d3482e605710b17b3590ab7ee91da2e150e354962ac235",
    "w2": "cbf117abab137ca09135078298dcb0d5516954ef13b92e6aac5192243d330ab7",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def split_tpf(a, b):
    """Symmetric product difference for N*(1/F); signed components sum to delta."""
    na, da, ea = a
    nb, db, eb = b
    fa, fb = da + ea, db + eb
    multiplier = (na + nb) / (2 * fa * fb)
    return {
        "N": (na - nb) * (1 / fa + 1 / fb) / 2,
        "decoder_F": (db - da) * multiplier,
        "encoder_F": (eb - ea) * multiplier,
    }


def extract(lane, flow):
    digests = {key: sha256() for key in ARCHIVES}
    rows = []
    for i in range(90):
        blob = (lane / f"{i:02}.json.gz").read_bytes()
        digests["q512"].update(sha256(blob).digest())
        d = json.loads(gzip.decompress(blob))
        blob = (flow / f"{i:02}-flow_w2.json").read_bytes()
        digests["w2"].update(sha256(blob).digest())
        w = json.loads(blob)
        check(d["index"] == w["index"] == i and w["policy"] == "flow_w2" and
              all(d[k] == w[k] for k in ("task_id", "dataset", "seed")), f"pair {i}")
        direct = Counter(s["route"] for s in d["trace"])
        active = Counter(str(s["active"]) for s in w["trace"])
        de = sum(int(s["encoded"]) for s in d["trace"])
        we = sum(kind == "encoder" for kind, _ in w["events"][1:])
        dd, wd = sum(direct.values()), sum(active.values())
        check(w["events"][0][0] == "encoder" and wd + we == w["generation_forwards"] and
              dd == d["decoder_F"] and de == d["encoder_F"] and dd + de == d["F"], f"bill {i}")
        a, b = (d["N"], dd, de), (w["output_tokens"], wd, we)
        delta = a[0] / (dd + de) - b[0] / (wd + we)
        parts = split_tpf(a, b)
        check(isclose(sum(parts.values()), delta, abs_tol=1e-12), f"closure {i}")
        rows.append((direct, active, a, b, delta, parts))
    check({k: v.hexdigest() for k, v in digests.items()} == ARCHIVES, "raw archive digest")
    return rows


def cohort(rows):
    return {
        "requests": len(rows),
        "q512_decoder_F_by_route": dict(sum((r[0] for r in rows), Counter())),
        "w2_decoder_F_by_active_block_count": dict(sum((r[1] for r in rows), Counter())),
        "q512_minus_w2_totals": {k: sum(r[2][j] - r[3][j] for r in rows)
                                  for j, k in enumerate(("N", "decoder_F", "encoder_F"))},
        "macro_TPF_q512_minus_w2": mean(r[4] for r in rows),
        "macro_TPF_accounting_terms": {k: mean(r[5][k] for r in rows) for k in rows[0][5]},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("direct", type=Path)
    cli.add_argument("flow_w2", type=Path)
    paths = cli.parse_args()
    data = extract(paths.direct, paths.flow_w2)
    print(json.dumps({"archive_sha256": ARCHIVES, "original30": cohort(data[:30]),
                      "new60": cohort(data[30:]), "frozen90": cohort(data)}, indent=2, sort_keys=True))
