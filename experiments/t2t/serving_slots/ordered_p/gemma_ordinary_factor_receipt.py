"""Export only the verified aggregate/provenance from an n164 H0 diagnostic."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess


PROTOCOL = "q64-ordered-payment-next-observation-v1"
GPU = "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb"
ANCHORS = [0, 10, 20, 30, 50, 70]
FIELDS = ("correct", "N", "F", "decoder_F", "decoder_Q", "encoder_F", "encoder_Q")
H0_STAGE = Path("/data1/project_data/gx-erqw-20261123/results/gemma_q32_closing_h.orderedpay64.AgX5oNlc")
H0_TERMINAL_PINS = {
    "source.sha256": "3aa81bd1f7f1efcfa6270b64f6fa9c9c114124de5ca0fc3a6340af1e6aa1acd8",
    "launcher.stderr": "a8120c3465f09618c161c4e355f601ed7e0418cfb76c28410dbb1b3f8879bc09",
    "H0/preflight.ndjson": "cd165cafc5344ae809f65cb16924988ee719093b5df0a0e0b1400737bc9a9594",
    "H0/stdout.ndjson": "b0781b56a45b95ef03b62b752afce6f4c44a85d1c7e9cc2bce4ce1db592eaf06",
    "H0/panel-compact.json": "d87d913f34318d461aa0911267c29165a1321cce59a7b36d60a381474ed5e6c2",
    "H0/holder-start.json": "16ea2184c0d40d3620689a3fafcda51110ae34e51c9bf05ca5ed5ace955cd4fd",
    "H0/holder-verified.json": "66eb4bce9ab3ce938f0bddf304c65ba60c58251d2bad41f43c869b40f687562d",
    "H0/worker.exit": "9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa",
    "H0/launcher.exit": "6442bc26a7c562f5afe6467dab36365c709909f6a81afcecfc0c25cff0f1bab0",
    "H0/verified.ndjson": hashlib.sha256(b"").hexdigest(),
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def verify_h0_exception(root, reg, exits, holder):
    need(root == H0_STAGE and exits == {"worker": 0, "launcher": 70}
         and holder == dict(gpu_uuid=GPU, before_pid=2217168, after_pid=2434423,
                            sole_compute_pid=2434423), "not the exact H0 terminal exception")
    for name, expected in H0_TERMINAL_PINS.items():
        need(digest((root/name).read_bytes()) == expected, f"terminal evidence drift: {name}")
    physical = root.parents[1]/"runtime/gemma-q32-debt-rank-h0-six-v1"
    parent = root.parent/"gemma-live-q32q64-close-prefix-confirm84-v1/verified90-both.json"
    need(digest((physical/"source.sha256").read_bytes()) == reg["physical_manifest"] ==
         "4d25a379e827a5bb292f917a231326daf72508f806f5354afcdba752c264f806"
         and digest(parent.read_bytes()) == reg["historical_fused_parent"] ==
         "0926efdde6945a8556494f5d1aaf9a841350a53ebc1cb88c1e235dc82f0f03b9",
         "historical parent or physical code drift")
    subprocess.run(["sha256sum", "--quiet", "--strict", "-c", "source.sha256"],
                   cwd=physical, check=True)
    return dict(analysis="90 pairs independently read-only verified",
                launcher="failed: legacy verify-lane adapter unsupported; holder readiness timed out",
                original_acceptance=False, holder_receipt="transient observation, not durable restoration",
                source_pins=H0_TERMINAL_PINS)


def compact(rows):
    counts = Counter()
    for row in rows:
        bill, c = row["bill"], row["counts"]
        need(row["identical"] and row["gpu"] == GPU, "not a parity-certified H0 row")
        phases = {k.rsplit("/", 1)[0] for k in c if k.count("/") == 2}
        need(sum(c[p + "/F"] for p in phases) == bill["decoder_F"]
             and sum(c[p + "/Q"] for p in phases) == bill["decoder_Q"]
             and bill["F"] == bill["encoder_F"] + bill["decoder_F"], "phase/bill mismatch")
        for k, n in c.items():
            if len(k.split("/")) == 5 and "/paid/" in k and k.endswith("/Q"):
                label = k[:-2]
                follow = sum(v for t,v in c.items() if t.startswith(label + "/next/") and t.endswith("/Q"))
                need(follow + c.get(label + "/no_later_projection", 0) == n, "next projection ledger")
        counts.update(c)
    bills = [r["bill"] for r in rows]
    sums = {k: sum(v[k] for v in bills) for k in FIELDS}
    return dict(cases=len(rows), identical=len(rows),
                bill=dict(sums, TPF=mean(v["N"]/v["F"] for v in bills),
                          TE=sums["N"]/sums["decoder_Q"],
                          terminal=dict(Counter(v["terminal"] for v in bills))),
                counts=dict(counts))


def read(root, mode):
    path = root/"H0"
    manifest_raw = (root/"source.sha256").read_bytes()
    sources = {}
    for line in manifest_raw.decode().splitlines():
        sha, name = line.split("  ", 1)
        need(Path(name).name == name and digest((root/"source"/name).read_bytes()) == sha,
             "source manifest verification")
        sources[name] = sha
    need(sources["gemma_ordinary_factor_audit_base.py"] ==
         "0f26e26146407f46eee225ebe0452f2917e7aa8291c87d3cdf53dd14124a55ee"
         and sources["gemma_q32_closing_run.py"] == sources["gemma_ordinary_factor_run.py"],
         "source alias mismatch")

    raw = (path/"stdout.ndjson").read_bytes()
    line_data = raw.split(b"\n")
    records = [json.loads(line) for line in line_data[:-1]]
    start = records[0]
    registered = (path/"preflight.ndjson").read_bytes()
    reg = json.loads(registered)
    need(reg["kind"] == "registration" and start["kind"] == "start"
         and reg["protocol"] == start["protocol"] == PROTOCOL
         and reg["lane"] == start["lane"] == "H0" and reg["gpu"] == start["gpu"] == GPU
         and reg["q"] == 64 and reg["p"] == [1,4] and reg["opens"] is False
         and reg["modified_algorithm"] is False and reg["source_manifest"] == digest(manifest_raw)
         and start["registration"] == digest(registered), "registration or device mismatch")
    order = [c["index"] for c in reg["cases"]]
    need(order[:6] == ANCHORS and set(order) == set(range(90)) and len(order) == 90, "wrong panel")
    need(len(records) >= 8, "anchors not yet qualified")
    qual = records[7]
    need(all(r["kind"] == "pair" for r in records[1:7])
         and [r["index"] for r in records[1:7]] == ANCHORS
         and qual["kind"] == "qualified" and qual["anchors"] == ANCHORS
         and qual["identical"] == 6 and qual["untouched_close_control"]
         and qual["extra_forwards_in_observer"] == 0, "anchors not qualified")
    answer = dict(protocol=PROTOCOL, status=mode, scope="passive observation; no new algorithm result",
                  host="n164", remote_stage=str(root), lane="H0", gpu=GPU, pid=start["pid"],
                  registration_sha256=digest(registered), source_manifest_sha256=digest(manifest_raw),
                  sources=sources, physical_manifest_sha256=reg["physical_manifest"],
                  historical_fused_parent_sha256=reg["historical_fused_parent"],
                  samples_sha256=reg["samples"], checkpoint_manifest_sha256=reg["checkpoint"],
                  qualification=dict(indices=ANCHORS, prefix_sha256=digest(b"\n".join(line_data[:8])+b"\n"),
                                     **compact(records[1:7])))
    if mode == "qualification":
        return answer

    rows = [r for r in records if r["kind"] == "pair"]
    done = records[-1]
    need(not line_data[-1] and [r["index"] for r in rows] == order and len(records) == 93
         and done["kind"] == "complete" and done["cases"] == 90, "incomplete 90-pair stream")
    stored = (path/"panel-compact.json").read_bytes()
    report = json.loads(stored)
    need(digest(stored) == done["receipt_sha256"] and report["protocol"] == PROTOCOL
         and report["registration"] == {k:v for k,v in reg.items() if k != "kind"}
         and report["rows"] == sorted(({k:v for k,v in r.items() if k != "kind"} for r in rows),
                                      key=lambda r:r["index"]), "panel receipt differs from live pairs")
    cohorts = {"frozen90": compact(rows),
               "original30": compact([r for r in rows if r["index"] < 30]),
               "new60": compact([r for r in rows if r["index"] >= 30])}
    need(cohorts == done["cohorts"] == report["cohorts"], "independent cohort totals disagree")
    if mode == "verify-lane":
        # Called before the EXIT trap: neither launcher.exit nor a holder receipt is due yet.
        need((path/"worker.exit").read_text().strip()=="0", "worker not complete")
        return dict(protocol=PROTOCOL, status="worker_verified_before_handoff", cases=len(rows),
                    registration_sha256=digest(registered), panel_receipt_sha256=digest(stored))
    exits = {name: int((path/f"{name}.exit").read_text()) for name in ("worker", "launcher")}
    holder_raw = (path/"holder-verified.json").read_bytes()
    holder = json.loads(holder_raw)
    if mode == "final":
        need(exits == {"worker": 0, "launcher": 0} and holder["gpu_uuid"] == GPU
             and holder["before_pid"] != holder["after_pid"] == holder["sole_compute_pid"], "exit/holder gate")
    else:
        need(mode == "h0-worker-complete", "unknown terminal mode")
        answer["outcome"] = verify_h0_exception(root, reg, exits, holder)
    return dict(answer, exits=exits, holder=holder, holder_receipt_sha256=digest(holder_raw),
                stdout_sha256=digest(raw), panel_receipt_sha256=digest(stored), cohorts=cohorts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("mode", choices=("qualification", "verify-lane", "final", "h0-worker-complete"))
    args = parser.parse_args()
    print(json.dumps(read(args.stage, args.mode), indent=2, sort_keys=True, allow_nan=False))
