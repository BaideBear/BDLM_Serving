"""n164 continuation: wait for the S-only seal, then run paired H0/H4 shards."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import FunctionType

BASE = Path("/data1/project_data/gx-erqw-20261123")
RT = BASE / "runtime"
TAG = "ordered-mask-right-prefix-1130-v1"
PARENT = BASE / "results" / TAG
SOURCE = Path(__file__).resolve().parents[4]
OUT = BASE / "results" / SOURCE.name
sys.path.insert(0, str(RT / TAG))
import llada_h as previous


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def environment(uuid):
    env = previous.p.env(uuid)
    env["PYTHONPATH"] = str(SOURCE) + ":" + env["PYTHONPATH"]
    return env


def ready(lane):
    path = PARENT / lane
    if not all(p.is_file() for p in (path/"guard-complete.json",
                                     PARENT/"llada21-frozen-p.json")):
        return None
    guard = read(path/"guard-complete.json")
    if not guard["physical_gpu_seen"] or guard["rc"] != 0 or any(
            digest(path/k) != v for k,v in guard["evidence"].items()):
        raise ValueError("Invalid S-only predecessor handoff")
    config = read(path/"registration.json")
    with (path/"handoff.ndjson").open() as f:
        history = [json.loads(s) for s in f]
    holder = history[-1]
    if holder["phase"] != "returned" or holder["gpu_uuid"] != config["gpu"]:
        raise ValueError("S-only guard did not restore the registered GPU")
    p = read(PARENT/"llada21-frozen-p.json")
    if p["p_only_evidence_sha256"] != digest(PARENT/"llada21-S-evidence.json"):
        raise ValueError("Changed p-only evidence")
    return dict(lane=lane, gpu=config["gpu"], index=config["index"], lock=config["lock"],
                inode=config["inode"], holder=holder, p=p["p"],
                manifest_sha256=digest(PARENT/"llada21-frozen-p.json"),
                source_sha256=digest(SOURCE/"source.sha256"), indices=config["indices"],
                offers=[8, 4, 16], arms=["S", "L", "D"])


def check_source():
    subprocess.run(["sha256sum", "--quiet", "-c", "source.sha256"], check=True, cwd=SOURCE)


def preflight(lane):
    check_source()
    if ready(lane) != read(OUT/lane/"registration.json"):
        raise ValueError("Registration no longer matches predecessor")
    subprocess.run([previous.p.hand.guard.PY, "-B", __file__, "check", OUT/lane],
                   cwd=SOURCE, env=environment(""), check=True)


def guard(lane, r):
    ix, gpu = r["index"], r["gpu"]
    h = r["holder"]
    boards = {lane:(ix,gpu,r["lock"],r["inode"],h["pid"],h["start_ticks"],r["indices"])}
    p = previous.p
    ns = dict(vars(p), OUT=OUT, BASE=SOURCE, BOARDS=boards, env=environment,
              preflight=preflight, __file__=__file__)
    FunctionType(p.guard_run.__code__, ns)(lane)


def paired(out):
    from experiments.t2t.serving_slots import shared_llada_worker as w
    from experiments.t2t.serving_slots.ordered_p.llada_open32_run import main as run
    r = read(out/"registration.json")
    if r != ready(out.name) or os.environ["CUDA_VISIBLE_DEVICES"] != r["gpu"]:
        raise ValueError("Worker registration mismatch")
    handle = w.load(previous.p.CKPT)
    previous.p.save(out/"loaded.json", dict(pid=os.getpid(), gpu=r["gpu"],
                                            fingerprint=handle["fingerprint"]))
    completed = {}
    for q in r["offers"]:
        probe = out/f"q{q}-probe.json"
        case_dir = out/f"q{q}"
        common = ["--q", str(q), "--checkpoint", str(previous.p.CKPT)]
        run(["probe", *common, "--p", "%s/%s" % tuple(r["p"]), "--out", str(probe)], handle)
        run(["formal", *common, "--frozen-p", str(PARENT/"llada21-frozen-p.json"),
             "--frozen-p-sha256", r["manifest_sha256"], "--samples", str(previous.p.SAMPLES),
             "--reference", os.environ["BDLM_LLADA_REFERENCE"], "--qualification", str(probe),
             "--parent-root", str(PARENT), "--indices", *map(str,r["indices"]),
             "--with-d", "--out", str(case_dir)], handle)
        completed[q] = dict(probe=digest(probe), complete=digest(case_dir/"complete.json"))
    previous.p.save(out/"complete.json", dict(offers=completed, indices=r["indices"]))


def watch(lane):
    if lane not in ("H0", "H4"):
        raise ValueError("Not an authorized H800")
    out = OUT/lane
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out/"coordinator.lock").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out/"registration.json").exists():
            raise ValueError("Already launched; inspect existing receipts")
        while True:
            r = ready(lane)
            if r is not None:
                break
            time.sleep(20)
        previous.p.save(out/"registration.json", r)
        guard(lane, r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("watch", "check", "run"))
    parser.add_argument("target")
    args = parser.parse_args()
    if args.mode == "watch":
        watch(args.target)
    elif args.mode == "run":
        paired(Path(args.target))
    else:
        check_source()
        from experiments.t2t.serving_slots.ordered_p import llada_open32_run
        for name in llada_open32_run.REQUIRED_SOURCE:
            if not (SOURCE/name).is_file():
                raise FileNotFoundError(name)
