"""Offline verifier for a finished Gemma-combined case run.

Reads only JSON receipts; never loads a model and never rewrites exit/00.json.
"""
import argparse
import json
from hashlib import sha256
from pathlib import Path


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(raw):
    return sha256(raw).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--q", type=int, required=True)
    ap.add_argument("--indices", default="")
    a = ap.parse_args()
    root = a.run.resolve()
    rows = []
    names = sorted(p.name for p in root.glob("[0-9][0-9].json"))
    want = {int(x) for x in a.indices.split(",")} if a.indices else set(range(len(names)))
    for name in names:
        rec = json.loads((root / name).read_bytes())
        i = rec["index"]
        if i not in want:
            continue
        cmp = rec["compare"]
        checks = dict(compare_ok=bool(cmp.get("ok")))
        if "parent" in rec and "combined" in rec:
            p, c = rec["parent"], rec["combined"]
            checks.update(
                identity=all(p[k] == c[k] for k in ("index", "seed", "input_sha256")),
                output_sha=p["output_ids_sha256"] == c["output_ids_sha256"],
                quality=p["correct"] == c["correct"],
                N=p["N"] == c["N"],
                bills=all(p[k] == c[k] for k in ("F", "decoder_F", "decoder_Q", "encoder_F",
                                                  "encoder_Q", "Q_decoder", "Q_encoder",
                                                  "Q_total")),
                derived=all(abs(p[k] - c[k]) < 1e-12 for k in ("macro_TPF", "decoder_TE")),
            )
            checks["encoder_inputs_match"] = cmp.get("encoder_inputs_match")
            checks["rng_sc_match"] = cmp.get("rng_sc_match")
        else:
            checks["legacy_compact"] = True
        rows.append(dict(index=i, pair_sha256=rec.get("pair_sha256"),
                         verified=all(v is True for k, v in checks.items()
                                      if k not in ("encoder_inputs_match", "rng_sc_match")),
                         checks=checks, parent=rec.get("parent"), combined=rec.get("combined"),
                         compare={k: cmp.get(k) for k in ("ok", "steps", "F", "Q_decoder",
                                                          "Q_encoder", "Q_total", "output_ids_sha",
                                                          "encoder_inputs_match", "rng_sc_match")}))
    need(rows, "no requested case")
    stack = None
    log = root / "worker.jsonl"
    if log.is_file():
        for line in log.read_text().splitlines():
            if line.startswith("{") and '"kind":"preflight"' in line:
                stack = json.loads(line)["stack"]
    summary = dict(schema="gemma-combined-h4-report-verified-v1", run=str(root), q=a.q,
                   indices=sorted(r["index"] for r in rows), requested_only=len(rows) < 90,
                   formal=False, stack=stack,
                   cases=rows, all_verified=all(r["verified"] for r in rows),
                   untouched=["exit", "worker.jsonl", "worker.stderr"] + [f"{r['index']:02d}.json" for r in rows])
    (root / "report-verified.json").write_text(json.dumps(summary, sort_keys=True, indent=1) + "\n")
    (root / "qualification.json").write_text(json.dumps(
        dict(schema="gemma-combined-h4-qualification-v1", q=a.q,
             indices=summary["indices"], requested_only=summary["requested_only"],
             formal=False, stack=stack, cases=[r["pair_sha256"] for r in rows],
             cohorts=None, all_verified=summary["all_verified"]),
        sort_keys=True, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("q", "indices", "all_verified")}, sort_keys=True))
    for r in rows:
        print(json.dumps(dict(index=r["index"], checks=r["checks"], compare=r["compare"]),
                         sort_keys=True))


if __name__ == "__main__":
    main()
