"""Compare the same-card A0/A3 Q64 parent and full opening on their original frozen inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


def check(value, message):
    if not value:
        raise ValueError(message)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def records(root, arm):
    rows = {}
    for line in (root/"progress.ndjson").read_bytes().splitlines():
        r = json.loads(line)
        if r["kind"] == "case" and r["arm"] == arm:
            i = r["summary"]["index"]
            check(i not in rows, f"Duplicate {arm} case {i}")
            rows[i] = r
    return rows


def unpack(raw):
    if "decoder" in raw:
        dec = [p for p, _ in raw["decoder"]]
        enc = raw["encoder"]
        ids = raw["output"]
        special = raw["special"]
        layers = raw["layers"]
        check(raw["positions"] == dec, "Position disagreement")
    else:
        dec = raw["decoder_positions"]
        enc = [(r["positions"], r["input_ids"]) for r in raw["encoder"]]
        ids = raw["output_ids"]
        special = raw["special_ids"]
        layers = raw["projection_widths"]
        check(raw["top_level_positions"] == dec, "Position disagreement")
    check(len(layers) == 85 and all(width == list(map(len, dec)) for width in layers.values()), "Layer widths")
    check(raw["error"] is None and len(raw["events"]) == len(dec) and
          all(e["positions"] == p and e["offer"] == 64 for e,p in zip(raw["events"], dec)), "Invalid request")
    p = len(enc[0][0])
    check(enc[0][0] == list(range(p)) and digest(enc[0][1]) == raw["prompt_sha256"], "Prefill")
    return dict(**raw["identity"], N=sum(t not in special for t in ids), F=len(dec)+len(enc)-1,
                Q=sum(map(len, dec)), peak=max(map(len, dec)), correct=raw["score"]["correct"],
                output=digest(ids), prompt=digest(enc[0][1]), admit=sum(bool(e.get("full_admission")) for e in raw["events"]))


def summary(group):
    return dict(n=len(group), correct=sum(r["correct"] for r in group), macro_TPF=mean(r["N"]/r["F"] for r in group),
                TE=sum(r["N"] for r in group)/sum(r["Q"] for r in group),
                N=sum(r["N"] for r in group), F=sum(r["F"] for r in group), Q=sum(r["Q"] for r in group))


def main(root):
    merge = read(root/"gemma-full-admission-q64-frozen90-6175e24-a3-a0/gemma-full-admission-q64-frozen90.json")
    full = merge["cases"]
    check([r["index"] for r in full] == list(range(90)), "Missing full case")
    left = root/"gemma-full-admission-q64-a3-23e6e81-0-44"
    right = root/"gemma-full-admission-q64-a0-6175e24-45-89"
    manifests = {}
    for lane in (0,3):
        src = root/f"gemma-q64-width-control-a{lane}-1129-v1"
        t = read(src/"ticket.json")
        done = read(src/"complete.json")
        checked = records(src, "strict")
        check((src/"pipeline.exit").read_text().split() == ["0","0"] and done["assigned_indices"] == t["indices"]
              and done["uuid"] == t["uuid"] and set(checked) == set(t["indices"]), "Incomplete shard")
        manifests[lane] = (src, checked)
    prior_0 = records(right, "strict")
    prior_3 = {line.split()[1].lstrip("*").removeprefix("./"):line.split()[0]
               for line in (left/"package.sha256").read_text().splitlines()}
    pairs = []
    for i, c in enumerate(full):
        lane = 3 if i < 45 else 0
        src, checked = manifests[lane]
        if i in checked:
            path = src/"raw"/f"strict-{i:02}.json"
            want = checked[i]["tape_sha"]
        elif i in {0,7,13}:
            path = left/"qualification-r8"/f"strict-{i:02}.json"
            want = prior_3[str(path.relative_to(left))]
        else:
            check(i in {50,51}, "Missing predeclared control")
            path = right/"raw"/f"strict-{i:02}.json"
            want = prior_0[i]["tape_sha"]
        data = path.read_bytes()
        check(sha256(data).hexdigest() == want, f"Strict tape checksum {i}")
        raw = json.loads(data)
        ref = unpack(raw)
        fullpath = left/f"case-{i:02}.json" if lane == 3 else right/"raw"/f"full-{i:02}.json"
        data = fullpath.read_bytes()
        check(sha256(data).hexdigest() == c["raw_sha256"], "Full tape checksum")
        fr = json.loads(data)
        arm = unpack(fr)
        check(all(ref[k] == arm[k] == c[k] for k in ("index","task_id","dataset","seed")), "Identity")
        check(ref["peak"] <= 64 and ref["admit"] == 0 and arm["admit"] == c["admission_F"] and
              ref["prompt"] == arm["prompt"] == c["prompt_ids_sha256"] and
              all(arm[k] == c[k] for k in ("F","N","correct")) and arm["Q"] == c["decoder_Q"]
              and arm["output"] == c["output_ids_sha256"], "Worker mismatch")
        first = next((j for j,e in enumerate(fr["events"]) if e.get("full_admission")), None)
        if first is None:
            check(ref == arm, f"Unexposed difference {i}")
        else:
            check(fr["events"][:first] == raw["events"][:first], f"Pre-admission divergence {i}")
            event = fr["events"][first]
            e0 = raw["events"][first]
            check(e0["q"] == 64 and event["q"] == 256 and set(e0["positions"]) < set(event["positions"]),
                  f"Wrong fork at {i}")
        pairs.append((ref, arm))
    def group(rr):
        return dict(parent=summary([r for r,_ in rr]), full=summary([r for _,r in rr]),
                    gains=[r["index"] for p,r in rr if r["correct"] and not p["correct"]],
                    losses=[r["index"] for p,r in rr if not r["correct"] and p["correct"]],
                    exposed=sum(bool(r["admit"]) for _,r in rr))
    return {k:group(rr) for k,rr in (("original30",pairs[:30]),("new60",pairs[30:]),("frozen90",pairs))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    print(json.dumps(main(p.parse_args().results), indent=2, allow_nan=False))
