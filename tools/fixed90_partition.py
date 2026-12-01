"""Distribute independent, fixed-offer requests; keep the qualified per-case loop."""
import argparse
import ast
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import zlib


CASE_DRIVER = "4ece0e2598be8eb705a438eb696376599d89b00e70e771c3137335996f323feb"
EXECUTOR = "7c584c5426d77fad3eec4aa397c1f58a86b7ea093ccded2574ee8b76fa44c993"
SAMPLES = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
CKPT = "d4b48682fb49b315db221a96e288fb01ea20499f6aa4e4ef705ec9a2b328a918"
SCREEN_SIX = (7, 13, 25, 33, 55, 71)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(blob):
    return sha256(blob).hexdigest()


def partition(n, rank, count):
    require(0 <= rank < count <= n, "invalid partition")
    return list(range(rank, n, count))


def weighted_plan(costs, count):
    """Freeze balanced ranks before launching; never consult a treatment outcome."""
    n = len(costs)
    require(0 < count <= n and all(type(c) is int and c > 0 for c in costs), "invalid prior F")
    sizes = [n//count + int(r < n % count) for r in range(count)]
    loads, ranks = [0]*count, [[] for _ in range(count)]
    for i in sorted(range(n), key=lambda j: (-costs[j], j)):
        rank = min((j for j in range(count) if len(ranks[j]) < sizes[j]), key=lambda j: (loads[j], j))
        ranks[rank].append(i)
        loads[rank] += costs[i]
    return ranks, loads


def registered_partition(reg, rank):
    count = len(reg["uuids"])
    require("complement_indices" not in reg, "an 84-case complement is not a full90 registration")
    if "rank_indices" not in reg:
        return partition(90, rank, count)
    ranks = reg["rank_indices"]
    require(type(ranks) is list and len(ranks) == count and 0 <= rank < count
            and all(type(row) is list and row for row in ranks), "invalid rank lists")
    all_ids = [i for row in ranks for i in row]
    require(all(type(i) is int for i in all_ids) and sorted(all_ids) == list(range(90)),
            "rank lists must cover frozen90 exactly once")
    return ranks[rank]


def plan_from_prior(path, count):
    blob = path.read_bytes()
    prior = json.loads(blob)["cases"]
    require(set(prior) == {str(i) for i in range(90)}, "incomplete compact prior")
    ranks, loads = weighted_plan([prior[str(i)]["F"] for i in range(90)], count)
    return dict(rank_indices=ranks, prior_sha256=digest(blob), prior_F_loads=loads)


def complement_from_prior(path, count, manifest):
    """For a new continuation only: fixed, disjoint tail after the canonical six."""
    blob, spec = path.read_bytes(), manifest.read_bytes()
    cases, items = json.loads(blob)["cases"], json.loads(spec)["samples"]
    require([s["index"] for s in items] == list(range(90)) and
            set(cases) == {str(i) for i in range(90)}, "incomplete frozen population")
    for i, s in enumerate(items):
        row = cases[str(i)]
        require((row["task_id"], row["seed"]) == (s["task_id"], s["seed"]),
                "prior identity mismatch at index %d" % i)
    pending = [i for i in range(90) if i not in SCREEN_SIX]
    ranks, loads = weighted_plan([cases[str(i)]["F"] for i in pending], count)
    return dict(reserved_six=list(SCREEN_SIX), complement_indices=[[pending[j] for j in r] for r in ranks],
                prior_F_loads=loads, prior_sha256=digest(blob), manifest_sha256=digest(spec))


def bind_case(module, offer):
    """Bind only the per-case nameplate, step argument and non-admission guard."""
    blob = module.read_bytes()
    require(digest(blob) == CASE_DRIVER, "unknown qualified case driver")
    case = next(x for x in ast.parse(blob).body if isinstance(x, ast.FunctionDef) and x.name == "case")
    refs = [x for x in case.body if isinstance(x, ast.Try)]
    anchor, = [x for x in refs[0].body if isinstance(x, ast.If) and ast.unparse(x.test) == "ix == 7"]
    # That post-run comparison is an H4-only Q16 replay, not an A800 reference.
    require("llada-response-admission-h4-gate-v2/complete.json" in ast.unparse(anchor), "anchor changed")
    refs[0].body.remove(anchor)
    sites = [x for x in ast.walk(case) if isinstance(x, ast.Constant) and type(x.value) is int and x.value == 16]
    require(len(sites) == 3, "unexpected Q16 binding sites")
    for x in sites:
        x.value = offer
    return compile(ast.Module([case], []), str(module), "exec")


def send(kind, **data):
    print(json.dumps(dict(kind=kind, **data), separators=(",", ":")), flush=True)


def encode(data):
    return base64.b64encode(zlib.compress(data, 1)).decode("ascii")


def decode(text):
    return zlib.decompress(base64.b64decode(text, validate=True))


def write_new(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def run(root, rank):
    import runpy

    reg = json.loads((root/"registration.json").read_bytes())
    indices = registered_partition(reg, rank)
    q, uuid = reg["offer"], reg["uuids"][rank]
    require(reg["mode"] == "full_block" and reg["cap"] == 2048 and q in (4,8,16,32,64), "bad campaign")
    require(os.environ["CUDA_VISIBLE_DEVICES"] == uuid, "GPU binding")
    sys.path[:0] = [str(root/"src"), str(root/"helpers")]
    import torch
    import forks
    require(torch.cuda.device_count() == 1 and str(torch.cuda.get_device_properties(0).uuid).lower()
            .removeprefix("gpu-") == uuid[4:], "GPU identity")
    require(digest((root/"samples.json").read_bytes()) == SAMPLES and
            digest(Path(forks.candidate.__file__).read_bytes()) == EXECUTOR and
            Path(forks.candidate.__file__).resolve().is_relative_to(root/"src"), "source or tasks drift")
    forks.REG = dict(forks.REG, cutoff=reg["cutoff"])
    forks.CKPT = Path("/gs/models/LLaDA2.1-mini")
    forks.DATA = root
    forks.meter.emit = send
    path = root/"fixed90.py"
    code = bind_case(path, q)
    g = runpy.run_path(str(path), run_name="pinned_driver")
    g["reg"] = dict(reg, uuid=uuid)
    exec(code, g)
    source = digest((root/"source.sha256").read_bytes())
    tasks = forks.load_tasks(root/"samples.json")
    require([t["index"] for t in tasks] == list(range(90)), "wrong frozen panel")
    attempt = root/f"part-{rank}"
    attempt.mkdir()
    (root/"cases").mkdir()
    start_ticks = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
    send("worker", pid=os.getpid(), start_ticks=start_ticks, uuid=uuid, source=source,
         indices=indices, time=time.time())
    model = forks.worker.load(forks.CKPT)
    require(model["fingerprint"] == CKPT, "unexpected weight fingerprint")
    with torch.inference_mode():
        for i in indices:
            raw = attempt/f"case-{i:02}.ndjson"
            try:
                g["case"](model, tasks[i], attempt, source)
            except Exception:
                if raw.exists():
                    send("partial", index=i, payload=encode(raw.read_bytes()))
                raise
            seal = (root/"cases"/f"{i:02}.json").read_bytes()
            send("pair", index=i, seal=encode(seal), payload=encode(raw.read_bytes()), seal_sha=digest(seal))
            raw.unlink()
    send("finished", rank=rank, indices=indices)


def receive(root, rank):
    reg = json.loads((root/"registration.json").read_bytes())
    expected = registered_partition(reg, rank)
    dest = root/f"part-{rank}"
    source = digest((root/"source.sha256").read_bytes())
    got, finished = [], False
    with (dest/"worker.ndjson").open("x", buffering=1) as ledger:
        for line in sys.stdin:
            e = json.loads(line)
            kind = e["kind"]
            require(not finished, "unexpected event after worker exit")
            if kind in ("pair","partial"):
                i = e["index"]
                require(len(got) < len(expected) and expected[len(got)] == i, "overlapping or misordered indices")
                raw = decode(e.pop("payload"))
                if kind == "partial":
                    write_new(dest/f"case-{i:02}.partial.ndjson", raw)
                else:
                    seal = decode(e.pop("seal"))
                    r = json.loads(seal)
                    require(digest(raw) == r["raw_sha256"] and digest(seal) == e["seal_sha"] and
                            r["index"] == i and r["raw"] == f"part-{rank}/case-{i:02}.ndjson" and
                            r["uuid"] == reg["uuids"][rank] and r["source_sha256"] == source
                            and r["offer"] == reg["offer"] and r["status"] == "complete", "bad case receipt")
                    write_new(dest/f"case-{i:02}.ndjson", raw)
                    write_new(root/"cases"/f"{i:02}.json", seal)
                    got.append(i)
            if kind == "finished":
                require(e["rank"] == rank and got == expected == e["indices"], "missing cases")
                finished = True
            ledger.write(json.dumps(e, separators=(",", ":"))+"\n")
    require(finished, "worker disconnected before all assigned cases were sealed")
    write_new(dest/"complete.json", json.dumps({"indices":got, "source_sha256":source}).encode())


def close(root):
    reg = json.loads((root/"registration.json").read_bytes())
    source = digest((root/"source.sha256").read_bytes())
    keys = {}
    for rank, uuid in enumerate(reg["uuids"]):
        p = root/f"part-{rank}"
        d = json.loads((p/"complete.json").read_bytes())
        require(d == {"indices": registered_partition(reg,rank), "source_sha256":source}, "bad shard")
        for i in d["indices"]:
            path = root/"cases"/f"{i:02}.json"
            blob = path.read_bytes()
            r = json.loads(blob)
            require(r["uuid"] == uuid and r["raw"] == f"part-{rank}/case-{i:02}.ndjson" and
                    digest((root/r["raw"]).read_bytes()) == r["raw_sha256"], "bad artifact")
            keys[path.name] = digest(blob)
    require(set(keys) == {f"{i:02}.json" for i in range(90)}, "incomplete")
    write_new(root/"complete.json", json.dumps(dict(completed=90,source_sha256=source,
                                                    case_sha256=keys), sort_keys=True).encode())


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action",choices=("run","receive","close","plan","plan84"))
    a.add_argument("root",type=Path)
    a.add_argument("--rank",type=int)
    a.add_argument("--workers",type=int,help="plan only: number of equal-capacity lanes")
    a.add_argument("--manifest",type=Path,help="plan84 only: frozen90 task and seed manifest")
    args = a.parse_args()
    root = args.root.resolve()
    if args.action == "plan":
        require(args.workers is not None, "plan needs --workers")
        print(json.dumps(plan_from_prior(root, args.workers), indent=2))
    elif args.action == "plan84":
        require(args.workers is not None and args.manifest is not None, "plan84 needs --workers and --manifest")
        print(json.dumps(complement_from_prior(root, args.workers, args.manifest), indent=2))
    elif args.action == "close":
        close(root)
    else:
        {"run":run,"receive":receive}[args.action](root,args.rank)
