"""Seal the A0 Q64 input stream on n164, then stream paired GPU results."""
from collections import Counter
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys


FROZEN_SHA = "bb7afbbc0d4ebcf22a17434704428d0cbf5b7a3cbe15feedd451a4b428f54ed9"
MOTHER_SHA = "1dddc0ab0d6fa9a231ae034054fd34a29e39aa5260dc4ae503295ac7742dbcf6"


def read(path, digest):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == digest, path
    return json.loads(raw)


def progress(path):
    for line in path.read_bytes().splitlines(keepends=True):
        if line.endswith(b"\n"):
            yield line, json.loads(line)


def prepare(root, receipt_dir):
    archive = receipt_dir.parent
    frozen = read(archive / "inputs/gemma-frozen-p.json", FROZEN_SHA)
    mother = read(archive / "inputs/gemma-S-mother-q64.json", MOTHER_SHA)
    evidence = read(root / "gemma-S-evidence.json", frozen["p_only_evidence_sha256"])
    assert frozen["p"] == mother["p"] == [1, 4] and mother["q"] == 64
    assert frozen["selection_arms"] == evidence["selection_arms"] == mother["selection_arms"] == ["S"]
    parity = json.loads((receipt_dir / "stock-0-parity.json").read_bytes())
    assert parity["status"] == "pass" and all(parity["checks"].values()) and parity["case"] == 0
    stock_receipt = receipt_dir / "open-full-r4.stream"
    lines = stock_receipt.read_text().splitlines()
    receipt, rebuild = (json.loads(l) for l in lines if l.startswith('{"kind":"qualification",'))
    done, = (json.loads(l) for l in lines if l.startswith('{"kind":"qualification_done",'))
    assert done["status"] == "pass" and done["cases"] == [0, 5] and lines[-1] == "A0_REMOTE_EXIT=0"
    assert receipt["status"] == "pass" and receipt["index"] == 0
    assert receipt["witness"]["isolated"]["pass_causal"] and receipt["post_open_sampled_Q"] > 0
    assert receipt["promoted"] and receipt["opened"] == sorted(
        receipt["promoted"] + receipt["discarded"])
    assert rebuild["index"] == 5 and rebuild["status"] == "pass"
    assert rebuild["build"] == receipt["build"] and rebuild["rebuild_priority_reorders"] > 0
    refs = {}
    for attempt in ("gemma", "gemma-r2"):
        for lane in ("A1", "A3"):
            for line, r in progress(root / attempt / lane / "progress.jsonl"):
                if r.get("q") != 64 or r.get("p") != [1, 4]:
                    continue
                i = r["i"]
                assert r["kind"] == "case" and r["close"] is False and i not in refs
                assert sha256(line).hexdigest() == evidence["source_rows"][f"{i}:64:1/4"]
                refs[i] = r
    assert sorted(refs) == sorted(r["i"] for r in mother["rows"]) == list(range(90))
    for r in mother["rows"]:
        assert all(refs[r["i"]][k] == r[k] for k in r if k != "Q")
        assert r["Q"] == r["decoder_Q"] + 256 * r["encoder_F"]
    print(json.dumps(dict(frozen=frozen, mother_sha=MOTHER_SHA, frozen_sha=FROZEN_SHA,
                          qualification_sha=sha256(stock_receipt.read_bytes()).hexdigest(),
                          qualification_build=receipt["build"], sampler_sha=mother["sampler_sha256"],
                          cases=[refs[i] for i in range(90)]), separators=(",", ":"), allow_nan=False))


def metrics(o):
    return dict(**{k: o[k] for k in ("correct", "N", "F", "decoder_F", "decoder_Q", "encoder_F", "encoder_Q")},
                Q=o["decoder_Q"] + o["encoder_Q"])


def run(stream, *, drain=False):
    import q64_parent as parent
    from q64_parent_open import build, treatment

    assert __debug__
    assert stream["frozen_sha"] == FROZEN_SHA and stream["mother_sha"] == MOTHER_SHA
    assert stream["frozen"]["status"] == "frozen" and stream["frozen"]["p"] == [1, 4]
    assert stream["qualification_build"] == build()
    assert drain == (stream.get("opening_policy") == "sparse-plus-eligible-drain")
    assert [r["i"] for r in stream["cases"]] == list(range(90))
    model, proc, tasks = parent.load()
    for mod, digest in stream["sampler_sha"].items():
        assert sha256(Path(import_module(mod).__file__).read_bytes()).hexdigest() == digest, mod
    parent.emit("formal_start", cases=90, q=64, p=[1, 4], build=build(),
                driver_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                frozen_sha=FROZEN_SHA, mother_sha=MOTHER_SHA,
                qualification_sha=stream["qualification_sha"],
                opening_policy="sparse-plus-eligible-drain" if drain else "sparse-only")
    totals = {"S": Counter(), "L": Counter()}
    paired = Counter()
    for r in stream["cases"]:
        parent.assert_own()
        task = tasks[r["i"]]
        assert task["index"] == r["i"] and r["seed"] == task["seed"]
        data = parent.inputs(model, proc, task)
        s, trace, optional = parent.stock(model, data, task, proc)
        checks = {k: s[k] == r[k] for k in
                  ("F", "decoder_F", "encoder_F", "decoder_Q", "N", "correct", "input_sha256", "tape")}
        checks.update(ids=s["output_ids"] == r["ids"], projections=trace["positions"] == r["projections"],
                      optional_prefix_Q=optional == r["optional_prefix_Q"])
        if not all(checks.values()):
            parent.emit("stock_parity_fail", index=r["i"], checks=checks, out=s, trace=trace)
            raise RuntimeError(f"Frozen stock mismatch on index {r['i']}")
        parent.assert_own()
        l = treatment(model, data, task, proc, trace, drain=drain)
        assert l["out"]["input_sha256"] == s["input_sha256"]
        assert not l["witness"] and not l.get("drain_witness")
        if not l["opened"]:
            assert l["out"] == s
        a, b = metrics(s), metrics(l["out"])
        pairs = dict(open_F=len(l["opened"]), OPEN_Q=32 * len(l["opened"]),
                     promoted=len(l["promoted"]), discarded=len(l["discarded"]),
                     post_open_sampled_Q=l["post_open_sampled_Q"],
                     isolated_expert_calls=l["isolated_expert_calls"],
                     rebuild_priority_reorders=l.get("rebuild_priority_reorders", 0))
        for arm, m in (("S", a), ("L", b)):
            totals[arm].update(m)
        paired.update(pairs)
        paired.update(rescued=int(not a["correct"] and b["correct"]),
                      regressed=int(a["correct"] and not b["correct"]),
                      changed_ids=int(s["output_ids"] != l["out"]["output_ids"]),
                      exposed_tasks=int(bool(l["opened"])),
                      sampled_after_open_tasks=int(l["post_open_sampled_Q"] > 0))
        parent.emit("case_metrics", index=r["i"], S=a, L=b, **pairs)
        parent.emit("case", index=r["i"], seed=r["seed"], S=s, L=l,
                    S_projections=trace["positions"], S_mother_checks=checks,
                    S_optional_prefix_Q=optional)
    aggregates = {arm: dict(m, TPF=m["N"] / m["F"], TE=m["N"] / m["Q"])
                  for arm, m in totals.items()}
    parent.emit("done", cases=90, status="complete", paired=dict(paired), **aggregates)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run(json.load(sys.stdin))
    elif len(sys.argv) == 4 and sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit("Expected: run or prepare ROOT RECEIPT_DIR")
