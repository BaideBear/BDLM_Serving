"""CPU archive check: run in the n164 lane directory with the frozen manifest as argv[1]."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(manifest):
    if not __debug__:
        raise RuntimeError("run without -O")
    names = [f"{i:02d}" for i in range(90)]
    entries = [json.loads(line) for line in Path("acks.jsonl").read_text().splitlines()]
    assert [e["name"] for e in entries] == ["run", "qualification", *names, "complete"]
    ack = {e["name"]: e for e in entries}
    assert Path("exit").read_text().split() == ["0", "0"]
    assert not list(Path(".").glob("*.partial"))

    def load(name):
        data = Path(name + ".json.gz").read_bytes()
        assert sha(data) == ack[name]["sha256"] and len(data) == ack[name]["bytes"], name
        return json.loads(gzip.decompress(data))

    run, qual, end = map(load, ("run", "qualification", "complete"))
    assert end["status"] == "complete" and set(end["receipts"]) == set(names)
    assert qual["run_sha256"] == end["run_sha256"] == ack["run"]["sha256"]
    assert end["qualification_sha256"] == ack["qualification"]["sha256"]
    sources = Path("source.sha256").read_bytes()
    assert run["stage_sha256"] == sha(sources)
    checksums = {k: v for v, k in (s.split(maxsplit=1) for s in sources.decode().splitlines())}
    assert sha(manifest) == checksums["./benchmarks/frozen90/manifest.json"]
    tasks = json.loads(manifest)
    assert tasks["samples_sha256"] == run["samples_sha256"] and run["indices"] == list(range(90))
    assert len(tasks["samples"]) == 90

    def first(trace):
        return next(e for e in trace if e["route"] == "dense_joint")

    arm, half = first(qual["trace"]), first(qual["gate_control"]["trace"])
    c0 = qual["gate_control"]["trace"][0]
    assert (c0["route"], c0["opened"], c0["q"], c0["head_mask_before"]) == ("dense_single", None, 256, 256)
    assert arm["tick"] == qual["gate_control"]["arm_first"] == 0 and arm["head_mask_before"] == 256
    assert half["tick"] == qual["gate_control"]["control_first"] > 0
    assert half["head_initialized_before"] == 256 and half["head_mask_before"] <= 128
    assert arm["q"] == half["q"] == 512 and arm["opened"] == half["opened"] == 1
    groups = [Counter(), Counter()]
    probes = Counter()
    for i, name in enumerate(names):
        r = load(name)
        assert r["run_sha256"] == end["run_sha256"] and r["qualification_sha256"] == end["qualification_sha256"]
        assert end["receipts"][name] == ack[name]["sha256"]
        identity = ("index", "seed", "task_id", "dataset")
        assert r["index"] == i and all(r[k] == tasks["samples"][i][k] for k in identity)
        assert sha(json.dumps(r["output_ids"], separators=(",", ":")).encode()) == r["output_ids_sha256"]
        if i == 0:
            for k in (*identity, "output_ids_sha256", "trace", "probe", "N", "F", "Q", "correct"):
                assert qual[k] == r[k], k
        trace, p = r["trace"], r["probe"]
        w = p["wave_mask"]
        assert r["model"] == "gemma" and r["offer"] == r["max_decoder_Q"] == 512
        assert (trace[0]["route"], trace[0]["q"], trace[0]["opened"], trace[0]["head_mask_before"]) == (
            "dense_joint", 512, 1, 256)
        assert r["decoder_Q"] == sum(len(e["positions"]) for e in trace)
        assert r["encoder_Q"] == sum(len(e["encoder_positions"]) for e in trace)
        assert r["decoder_F"] == len(trace) and r["encoder_F"] == sum(bool(e["encoded"]) for e in trace)
        assert (r["Q"], r["F"]) == (r["decoder_Q"] + r["encoder_Q"], r["decoder_F"] + r["encoder_F"])
        assert r["attention_mask_verified"] and p["ok"] and not p["violations"] and w["ok"] and not w["violations"]
        assert w["complete_layers"] and w["layers"] == list(range(30)) and w["checks"] == 30 * len(trace)
        assert p["dual_events"] == p["full_ab_events"] > 0 and p["gate_witness"] > 0
        assert not r["logits_equality"]["checked"]
        probes.update(mask_checks=w["checks"], full_ab_events=p["full_ab_events"], gate_witness=p["gate_witness"])
        groups[int(i >= 30)].update({k: int(r[k]) for k in ("N", "F", "Q", "decoder_Q", "correct")})
    for name, totals in zip(("original30", "new60", "full90"), (*groups, groups[0] + groups[1])):
        assert all(end["summary"][name][k] == v for k, v in totals.items())
    return dict(status="verified", verified_cases=len(names), first_formal_sha256=ack["00"]["sha256"],
                qualification_sha256=ack["qualification"]["sha256"], complete_sha256=ack["complete"]["sha256"],
                manifest_sha256=sha(manifest), probe_counts=probes, counts=groups[0] + groups[1],
                control=dict(index=qual["index"], seed=qual["seed"], arm_first=arm["tick"], half_first=half["tick"],
                             half_open_masks=half["head_mask_before"], formal_replay_matches_qualification=True),
                logits_equality_checked=False, process_exit=[0, 0])


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]).read_bytes()), indent=2, sort_keys=True))
