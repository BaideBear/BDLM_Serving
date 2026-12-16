"""Compile sealed SDAR profiling runs for the offline finite-FIFO experiment."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from statistics import median

from bdlm_serving.runtime.mixedq_timedb import fingerprint


HEAD = "sdar-post-Q32-KV-and-request-RNG-v1"
JOINT = "sdar-first-observed-open-joint-only-v1"
STAGGERED = "sdar-staggered-open-joint-only-v1"
OFFERS = (4, 8, 16, 32, 64)
POLICY = "llada-frozen-rows-p1of8-sdar-mask-only-v1"
INPUT_SHA = "cca1d4bf7e0305f91bcac4936d2b003d7b2d0bb291b25698967e34f2f66ee2ef"


def check_row(row, shape, config_hash, snapshot):
    n, actual, offered = row["n_active"], row["actual_q"], row["q_offers"]
    tail = "tail" in row["group_kinds"]
    if not (row["model_id"] == "sdar" and row["config_hash"] == config_hash
            and row["context"] == "prompt32" and row["physical_f"] == 1
            and row["semantic_check"] == "pass" and row["split"] == shape["split"]
            and n == row["n_executed"] == shape["target_n"] == len(actual) == len(offered)
            and offered == shape["q_offers"] and actual == shape["quoted_q"]
            and sum(actual) == row["S_phys"] == shape["quoted_S"] and actual == row["quoted_q"]
            and all(q in OFFERS and 0 < a <= q for a, q in zip(actual, offered, strict=True))
            and tail == row["quoted_tail"] == shape["quoted_tail"]
            and not row["encoder_calls"] and not row["admission_count"]
            and isfinite(row["T_iter_ms"]) and 0 < row["T_fwd_ms"] <= row["T_iter_ms"]):
        raise ValueError("inconsistent SDAR physical measurement")
    if snapshot in (JOINT, STAGGERED):
        witness = row["open_anchor"]
        eligible, gates = witness["eligible_requests"], witness["gate_evidence"]
        if not (tail and 64 in offered and witness["preparation_steps"] > 0
                and len(set(eligible)) == len(eligible) == len(gates)
                and all(0 <= i < n for i in eligible)
                and all(g["complete"] and g["fired"] and g["den"] > 0
                        and 5*g["num"] >= 4*g["den"] for g in gates)
                and all(i in eligible for i, q in enumerate(offered) if q == 64)):
            raise ValueError("Q64 measurement lacks a matching open witness")
        if snapshot == STAGGERED:
            steps = witness["lane_q32_steps"]
            if not (len(steps) == n and all(type(s) is int and 0 <= s <= 258 for s in steps)
                    and max(steps) == witness["preparation_steps"] and all(steps[i] for i in eligible)
                    and len({s.partition(":")[0] for s in row["state_ids"]}) == n):
                raise ValueError("invalid staggered preparation or repeated prompt")
    elif snapshot != HEAD or tail or 64 in offered:
        raise ValueError("unregistered SDAR head anchor")
    return n, sum(actual), row["phase"], tail


def read_profile(path):
    env = json.loads((path/"environment.json").read_bytes())
    cfg = env["config"]
    digest = fingerprint(cfg)
    if not (json.loads((path/"terminal.json").read_bytes()) == dict(status="complete", config_hash=digest)
            and env["config_hash"] == digest and cfg["model"] == "sdar"
            and cfg["request_policy"] == POLICY and cfg["snapshot"] in (HEAD, JOINT, STAGGERED)
            and cfg["prompt_length"] == 32 and cfg["cap"] == 512
            and env["warmup"] == 3 and env["repeats"] == 10 and env["seed"] == 20261203):
        raise ValueError("expected a sealed SDAR B32 profile")
    shapes = {}
    for line in (path/"shape_manifest.jsonl").read_bytes().splitlines():
        shape = json.loads(line)
        if shape["case_id"] in shapes:
            raise ValueError("duplicate registration")
        shapes[shape["case_id"]] = shape
    prompts = defaultdict(set)
    prompt_bytes = (path/"input_manifest.jsonl").read_bytes()
    if sha256(prompt_bytes).hexdigest() != INPUT_SHA:
        raise ValueError("wrong SDAR tokenizer fixture")
    for line in prompt_bytes.splitlines():
        p = json.loads(line)
        if len(p["token_ids"]) != 32 or fingerprint(p["token_ids"]) != p["prompt_sha256"]:
            raise ValueError("invalid registered SDAR input")
        prompts[p["split"]].add(p["prompt_sha256"])
    if prompts["train"] & prompts["holdout"]:
        raise ValueError("shared profiling train and holdout inputs")
    raw_sha = sha256()
    seen, signatures, failures, phases = defaultdict(dict), {}, {}, {}
    blocked = set()
    with (path/"raw_iterations.jsonl").open("rb") as f:
        for line in f:
            raw_sha.update(line)
            r = json.loads(line)
            case = r["case_id"]
            shape = shapes[case]
            if r["config_hash"] != digest or r["split"] != shape["split"]:
                raise ValueError("measurement provenance mismatch")
            if r["status"] != "measured":
                failures[case] = r["status"]
                if r["split"] == "train" and r["status"] in ("oom", "discontinuity", "boundary_skip",
                                                             "precheck_capacity"):
                    blocked.add((shape["target_n"], shape["quoted_S"]))
                continue
            key = check_row(r, shape, digest, cfg["snapshot"])
            trial = r["repeat_id"]
            ids = r["state_ids"]
            sig = fingerprint([key, ids, r["transition_sha256"], r.get("open_anchor")])
            if (len(ids) != key[0] or len(set(ids)) != len(ids)
                    or any(s.split(":", 1)[0] not in prompts[r["split"]] for s in ids)
                    or signatures.setdefault(case, sig) != sig or trial in seen[case]
                    or not 0 <= trial < 13 or r["warmup"] != (trial < 3)):
                raise ValueError("state, transition, or repeat mismatch")
            phases[case] = key[2]
            seen[case][trial] = r["T_iter_ms"]
    samples = []
    for case, shape in shapes.items():
        if case in failures:
            continue
        if set(seen[case]) != set(range(13)):
            raise ValueError("missing iterations in sealed case")
        if shape["split"] == "train":
            samples.append(dict(concurrency=shape["target_n"], total_q=shape["quoted_S"],
                                phase=phases[case], context="prompt32",
                                p50_ms=median(seen[case][i] for i in range(3, 13))))
    return cfg, samples, blocked, dict(raw_sha256=raw_sha.hexdigest(), config_hash=digest,
        snapshot=cfg["snapshot"], input_sha256=INPUT_SHA, training_points=len(samples),
        failures=dict(Counter(failures.values())))


def assemble(paths, required_batches, *, allow_head_only=False):
    samples, blocked, sources, seen = [], set(), [], set()
    identity = None
    coverage = defaultdict(set)
    for path in paths:
        cfg, values, rejected, source = read_profile(path)
        # Snapshot and source digests remain in the receipts; same hardware,
        # checkpoint, runtime libraries, attention path and precision are required.
        current = {k: v for k, v in cfg.items() if k not in ("snapshot", "project_sources")}
        if identity is not None and current != identity:
            raise ValueError("incompatible profiling runtimes")
        identity = current
        for v in values:
            key = cfg["snapshot"], v["concurrency"], v["total_q"], v["phase"]
            if key in seen:
                raise ValueError("duplicate timing coordinate within an anchor")
            seen.add(key)
            coverage[v["concurrency"]].add(JOINT if cfg["snapshot"] == STAGGERED else cfg["snapshot"])
        samples.extend(values)
        sources.append(source)
        blocked.update(rejected)
    if not required_batches:
        raise ValueError("missing head or legal Q64 timing for a required batch")
    if allow_head_only:
        # A model whose Q64 gate never fires on the registered cohort has no joint timing;
        # single-block serving only ever quotes the head budgets and closing waves are priced
        # on the same ordinary phase.
        missing = [n for n in required_batches if HEAD not in coverage[n]]
        if missing:
            raise ValueError(f"missing head timing for batches {missing}")
    elif any(coverage[n] != {HEAD, JOINT} for n in required_batches):
        raise ValueError("missing head or legal Q64 timing for a required batch")
    measured = {(v["concurrency"], v["total_q"]) for v in samples}
    return dict(schema="sdar-fifo-time-input-v1", model="sdar", clock="T_iter_ms",
                service_validated=False, runtime=identity, sources=sources, samples=samples,
                blocked=sorted(blocked - measured), required_batches=sorted(required_batches))


def load_policy_time(path, expected_sha):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha:
        raise ValueError("timing input digest mismatch")
    table = json.loads(data)
    if (table["schema"], table["model"], table["clock"]) != ("sdar-fifo-time-input-v1", "sdar", "T_iter_ms"):
        raise ValueError("wrong model or clock in policy timing input")
    cls = import_module("experiments.gemma-serving.mixedq_policy").StaticTimeDB
    return cls(table["samples"], runtime_row_limit=table["runtime"]["runtime_row_limit"],
               blocked=table["blocked"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--head-only", action="store_true",
                        help="single-block SDAR model without a legal Q64 gate: require HEAD timing only")
    a = parser.parse_args()
    blob = json.dumps(assemble(a.profiles, a.batches, allow_head_only=a.head_only),
                      separators=(",", ":"), allow_nan=False).encode()
    with a.out.open("xb") as f:
        f.write(blob)
    print(sha256(blob).hexdigest())
