"""Verify sealed single-block Q32 evidence and return paired, compact measurements."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


SOURCES = {
    "zero": ("gemma-fixed-zero-a1a3-frozen90-v1/summary.json",
             "a989107462935636ca6cc114aa7631ddfa6b64ed77dc31d6c0579a692bb16f4b"),
    "three8": ("gemma-fixed-three8-a1a3-frozen90-v1/summary.json",
               "c291ee3b48245bb7d35c38c34d309a8ce05df12b2e8e5951e37c333080dc356a"),
    "grid": ("gemma-live-q32-close-off-prefix-dose-grid90-v1/verified90-grid.json",
             "fd62a2421093ff8aca3a7d95e3b0ccf2153c1457262d9c5346eb1bdcb2c72f5e"),
}


def check(truth, reason):
    if not truth:
        raise ValueError(reason)


def metrics(obj):
    d, e, dq = ((obj["D"], obj["E"], obj["D_Q"]) if "D" in obj else
                (obj["decoder_F"], obj["encoder_F"], obj["decoder_Q"]))
    n, f = obj["N"], obj["F"]
    check(type(obj["correct"]) is bool and all(type(v) is int for v in (d, e, dq, n, f))
          and 0 < d <= f == d+e and d <= dq <= d*32 and n >= 0, "Q32 accounting mismatch")
    return dict(N=n, F=f, decoder_Q=dq, correct=obj["correct"])


def read(results):
    records = {}
    for key, (rel, digest) in SOURCES.items():
        data = (results / rel).read_bytes()
        check(sha256(data).hexdigest() == digest, f"Changed {rel}")
        records[key] = json.loads(data)
        check(records[key]["physical_verified"] is True, f"Unverified {rel}")
    grid = records["grid"]
    check(grid["q"] == 32 and grid["closing_enabled"] is False and len(grid["rows"]) == 90
          and not grid["groups"]["all90"]["anchor_mismatches"], "Invalid Q32 grid")
    rows = {}
    for i in range(90):
        z, t = (records[k]["pairs"][f"{i}/32"] for k in ("zero", "three8"))
        g = grid["rows"][str(i)]
        ident = z["identity"]
        check(i == z["index"] == t["index"] == g["index"] == ident["index"]
              and ident == t["identity"] == g["identity"] == g["native"]["identity"]
              and z["input_sha256"] == t["input_sha256"] == g["native"]["input_sha256"]
              and g["anchor_exact"] is True and not g["anchor_diff"], f"Identity/anchor mismatch: {i}")
        anchor = metrics(g["metrics"]["1/8"])
        check(anchor == metrics(z["parent"]) == metrics(t["parent"]), f"Anchor bill mismatch: {i}")
        check(z["q"] == t["q"] == 32 and z["candidate"]["optional_prefix_Q"] == 0,
              f"Wrong share: {i}")
        rows[i] = dict(**ident, input_sha256=z["input_sha256"],
                       S={"0": metrics(z["candidate"]), "1/8": anchor,
                          "1/4": metrics(g["metrics"]["1/4"]), "3/8": metrics(t["candidate"])})
    return rows


def summary(rows):
    result = {}
    for arm in ("0", "1/8", "1/4", "3/8"):
        vals = [r["S"][arm] for r in rows.values()]
        n = sum(v["N"] for v in vals)
        q = sum(v["decoder_Q"] for v in vals)
        result[arm] = dict(n_cases=len(vals), correct=sum(v["correct"] for v in vals),
                           N=n, decoder_Q=q, pooled_TE=n/q,
                           macro_TPF=sum(v["N"]/v["F"] for v in vals)/len(vals))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, help="optional new n164 evidence file, never overwritten")
    args = parser.parse_args()
    rows = read(args.results)
    stats = summary(rows)
    if args.out:
        with args.out.open("x") as f:
            json.dump(dict(sources=SOURCES, model="gemma", q=32, selection_arms=["S"],
                           reused=True, rows=rows, summary=stats), f, sort_keys=True, allow_nan=False)
            f.write("\n")
    print(json.dumps(stats, sort_keys=True))
