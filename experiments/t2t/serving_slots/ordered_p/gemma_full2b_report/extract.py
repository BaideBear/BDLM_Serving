"""CPU only. Export a bounded CSV; never emit model outputs, prompts or traces."""
import argparse
import csv
import gzip
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import sys

from bdlm_serving.evaluation import frozen90, scoring
from tools.w2_decoder_bills import bill

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
COMPLETE_SHA = "7db2fc662bc993390094a31901f9ab7b8a7267e28040f92b0d6c039f8b8760d0"
W2_SHA = "cbf117abab137ca09135078298dcb0d5516954ef13b92e6aac5192243d330ab7"
IDS = ("index", "dataset", "task_id", "seed")
BILL = ("N", "F", "decoder_Q", "encoder_Q", "decoder_F", "encoder_F")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def w2_bill(raw, ref, task):
    check(raw["policy"] == "flow_w2" and raw == ref, "not the replicated packed flow_w2")
    check(all(raw[k] == task[k] for k in IDS), "W2 case identity mismatch")
    return dict(zip(BILL, bill(raw, task["index"], "flow_w2")))


def rows(lane, prefix):
    check(__debug__, "tools.w2_decoder_bills requires assertions, do not use -O")
    check(version("math-verify") == "0.8.0", "wrong frozen scorer")
    data = (lane / "complete.json.gz").read_bytes()
    check(sha(data) == COMPLETE_SHA, "not the verified Q512 archive")
    complete = json.loads(gzip.decompress(data))
    run = (lane / "run.json.gz").read_bytes()
    check(sha(run) == complete["run_sha256"], "wrong Q512 registration")
    source = (lane / "source.sha256").read_bytes()
    check(sha(source) == json.loads(gzip.decompress(run))["stage_sha256"], "source digest")
    sources = {k: v for v, k in (s.split(maxsplit=1) for s in source.decode().splitlines())}
    check(sha(Path(scoring.__file__).read_bytes()) == sources["./bdlm_serving/evaluation/scoring.py"],
          "W2 scoring code differs from Q512's frozen scorer")
    tasks = frozen90.load_tasks(prefix / "samples.json")
    samples_sha = sha((prefix / "samples.json").read_bytes())
    check(json.loads(gzip.decompress(run))["samples_sha256"] == samples_sha, "wrong Q512 suite")
    folder, ref = prefix / "gemma-fixed512-active-w2", prefix / "gemma-wave-reference90"
    for location in (folder, ref):
        check(json.loads((location / "complete-flow_w2.json").read_bytes()) ==
              dict(policy="flow_w2", requests=90), "missing formal W2 completion")
        meta = json.loads((location / "run.json").read_bytes())
        check(meta["samples_sha256"] == samples_sha, "unpaired suite")
    with (ROOT / "archive/diffusiongemma-wave/requests.csv").open() as f:
        originals = {int(r["index"]): r for r in csv.DictReader(f) if r["policy"] == "flow_w2"}
    check(set(originals) == set(range(30)), "original W2 public scores incomplete")
    out, seals = [], hashlib.sha256()
    for i, task in enumerate(tasks):
        name = f"{i:02d}"
        gz = (lane / (name + ".json.gz")).read_bytes()
        digest = sha(gz)
        check(digest == complete["receipts"][name], f"raw Q512 digest {name}")
        decoded = gzip.decompress(gz)
        q = json.loads(decoded)
        check(all(q[k] == task[k] for k in IDS) and q["model"] == "gemma" and
              q["offer"] == q["max_decoder_Q"] == 512 and q["attention_mask_verified"] and
              q["probe"]["ok"] and q["probe"]["gate_witness"] > 0, f"Q512 identity/probe {name}")
        trace = q["trace"]
        check(q["decoder_F"] == len(trace) and q["encoder_F"] == sum(bool(e["encoded"]) for e in trace)
              and q["decoder_Q"] == sum(len(e["positions"]) for e in trace)
              and q["encoder_Q"] == sum(len(e["encoder_positions"]) for e in trace)
              and q["F"] == q["decoder_F"] + q["encoder_F"] and q["Q"] == q["decoder_Q"] + q["encoder_Q"],
              f"Q512 physical bill {name}")
        wname = name + "-flow_w2.json"
        wbytes, peer = (folder / wname).read_bytes(), (ref / wname).read_bytes()
        raw = json.loads(wbytes)
        w = w2_bill(raw, json.loads(peer), task)
        wsha = sha(wbytes)
        seals.update(bytes.fromhex(wsha))
        correct = scoring.score(raw["output_text"], task)["correct"]
        check(type(correct) is bool and type(q["correct"]) is bool and
              q["score"]["correct"] is q["correct"], f"invalid correctness {name}")
        if i < 30:
            old = originals[i]
            check((old["task_id"], old["dataset"], int(old["seed"]), int(old["correct"]),
                   int(old["output_tokens"]), int(old["generation_forwards"]), int(old["decoder_forwards"]),
                   int(old["generation_physical_padded_rows"])) ==
                  (task["task_id"], task["dataset"], task["seed"], correct, w["N"], w["F"],
                   w["decoder_F"], w["decoder_Q"] + w["encoder_Q"]), f"published original30 mismatch: {i}")
        row = {k: task[k] for k in IDS}
        row["quality_outcome"] = ("win" if q["correct"] else "loss") if q["correct"] != correct else "tie"
        for arm, stats, ok in (("q512", q, q["correct"]), ("w2", w, correct)):
            row[arm + "_correct"] = int(ok)
            row.update({arm + "_" + k: stats[k] for k in BILL})
        row.update(q512_gzip_sha256=digest, q512_json_sha256=sha(decoded), w2_json_sha256=wsha,
                   w2_reference_json_sha256=sha(peer))
        out.append(row)
    check(seals.hexdigest() == W2_SHA, "flow_w2 ordered raw digest disagrees with registered bills")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lane", type=Path)
    ap.add_argument("prefix90", type=Path)
    args = ap.parse_args()
    result = rows(args.lane, args.prefix90)
    writer = csv.DictWriter(sys.stdout, list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
