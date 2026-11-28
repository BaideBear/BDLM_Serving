"""Build the gate-schema Q64 cohort from sealed A3/A0 raw tapes on n164 (CPU)."""
import argparse
import json
import os
from pathlib import Path

from tools import gemma_fixed90_cohort as shared
from tools import gemma_fixed_physical_rows as physical


CHECK = physical.check
A0 = "gemma-full-admission-q64-a0-6175e24-45-89"
A3 = "gemma-full-admission-q64-a3-23e6e81-0-44"
I0, I3 = list(range(45, 90)), list(range(45))
P0, P3 = [50, 51], [0, 7, 13]
UUID0, UUID3 = "GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1", "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c"
PROFILE = "dense_stop_joint_verified_eos"
RUNTIME = dict(torch="2.6.0+cu124", transformers="5.12.0", dtype="bf16", attention="sdpa", experts="grouped_mm")
PINS0 = {
    "package.sha256": "e66194917dbb5f3c76f00ecb47ca06020e786061dd82d456f2623f423a464e45",
    "runtime-source.sha256": "2c2120d40ccd67a0714edba177d7a8f859873f58982b87473032a93ce21405eb",
    "progress.ndjson": "ce73fedee35ab62d7aa72138e553bcc215b8dbc26f83d9c4374c976c8d9dbc70",
    "complete.json": "fbb323f7cec78f91f8e34c6ba5caae5fa33e6a6621a78851b2e092e285b28bcf",
    "verified.sha256": "032bd0194ce0a54d090ce24125762c43df94b4cffe80b150b85984bb453dd7dd",
}
PINS3 = {
    "package.sha256": "d03b0b400b947500cb0e09a7cace9d20f6504e723cf2a4a202fa30c62f9a37eb",
    "registration.json": "02fcf70f25e2133623d99ac5b13baac01902ff7accd83eb1843a333ccbfbd6e6",
    "qualification.json": "15560a56913f9eb0c73b8643fc159d1d4976f13fe240167e1a434cf3b6c8a4f6",
    "complete.json": "f72634ee5a7b6839161f5f707dfd63513d96f029360bd3f38818b0a1f52e380b",
}
A3_RUNNER = "461f81a9df4d97e7176302e6e9de826a8f9e7d35543563698d6f3cf4181921c2"
A3_COMMIT = "23e6e812a09523738e51c535fae5ce6595e470d1"
EXEC = dict(executor_sha256=shared.EXECUTOR, offer=64)


def listing(blob):
    entries = {}
    for line in blob.decode().splitlines():
        sha, name = line.split("  ", 1)
        path = Path(name.removeprefix("./"))
        CHECK(physical.is_sha(sha) and not path.is_absolute() and ".." not in path.parts
              and path.as_posix() not in entries and path.parts, "Invalid or duplicate manifest path")
        entries[path.as_posix()] = sha
    return entries


def a0_evidence(root):
    e = shared.Evidence(root)
    package = listing(e.read("package.sha256", PINS0["package.sha256"]))
    for path in ("runner.py", "launch.sh", "receive.py", "native-inputs.json", "runtime-source.sha256", "frozen30.json"):
        e.read(path, package[path])
    source = listing(e.read("runtime-source.sha256", PINS0["runtime-source.sha256"]))
    verified = listing(e.read("verified.sha256", PINS0["verified.sha256"]))
    CHECK(e.read("pipeline.exit", verified["pipeline.exit"]).split() == [b"0", b"0"], "A0 pipeline failure")
    full = e.ledger("progress.ndjson", PINS0["progress.ndjson"])
    board = {k: v for k, v in shared.only([r for r in full if r["kind"] == "registered"]).items() if k != "kind"}
    shared.matches(board, dict(EXEC, uuid=UUID0, commit=shared.COMMIT, assigned_indices=I0, panel=P0,
                              runner_sha256=package["runner.py"], native_inputs_sha256=package["native-inputs.json"],
                              samples_sha256=shared.SAMPLES, checkpoint_manifest=shared.CHECKPOINT, cap=physical.CAP,
                              profile=PROFILE, scorer_sha256=physical.SCORER_SHA, attn=RUNTIME["attention"],
                              **{k: v for k,v in RUNTIME.items() if k != "attention"}), "A0 producer drift")
    qual = e.doc("qualification.json", verified["qualification.json"])
    start = shared.only([r for r in full if r["kind"] == "formal_start"])
    done = e.doc("complete.json", PINS0["complete.json"])
    CHECK(qual == dict(board, kind="qualification", status="qualified") and qual in full
          and start == dict(board, kind="formal_start", indices=I0, reuse=P0)
          and done == dict(board, kind="formal_complete", count=45) and done == full[-1]
          and full.index(qual) < full.index(start), "A0 completion or qualification drift")
    ordered = [(arm, i) for i in P0 for arm in ("strict", "full")] + [("full", i) for i in I0 if i not in P0]
    ledger = [r for r in full if r["kind"] == "case"]
    CHECK([(r["arm"], r["summary"]["index"]) for r in ledger] == ordered
          == [(r["arm"], r["index"]) for r in full if r["kind"] == "case_start"], "A0 case coverage")
    CHECK({p.name for p in (root/"raw").glob("*.json")} == {f"{a}-{i:02}.json" for a,i in ordered},
          "A0 raw tape coverage")
    pairs = [r for r in full if r["kind"] == "paired"]
    shared.coverage(pairs, P0)
    pin = dict(indices=[45, 89], uuid=UUID0, commit=board["commit"], runner_sha256=package["runner.py"],
               receiver_sha256=package["receive.py"], launcher_sha256=package["launch.sh"],
               source_manifest_sha256=PINS0["runtime-source.sha256"], package_sha256=PINS0["package.sha256"])
    return e, board, source, pin, ledger, pairs


def a3_evidence(root, formal_runner):
    e = shared.Evidence(root)
    package = listing(e.read("package.sha256", PINS3["package.sha256"]))
    for name, sha in package.items():
        e.read(name, sha)
    reg = e.doc("registration.json", PINS3["registration.json"])
    done = e.doc("complete.json", PINS3["complete.json"])
    qual = e.doc("qualification.json", PINS3["qualification.json"])
    CHECK(e.doc("qualification-r8/qualification.json", PINS3["qualification.json"]) == qual, "A3 qualification copies")
    shared.blob(formal_runner, A3_RUNNER)
    source = qual["source_files"]
    closure = physical.digest(source)
    shared.matches(reg, dict(EXEC, registered=I3, runtime=RUNTIME, gpu=UUID3, commit=A3_COMMIT,
                             formal_runner_sha256=A3_RUNNER, qualification_sha256=PINS3["qualification.json"],
                             qualification_source_sha256=closure), "A3 registration drift")
    shared.matches(qual, dict(EXEC, cap=physical.CAP, runtime=RUNTIME, samples_sha256=shared.SAMPLES,
                              scorer_sha256=physical.SCORER_SHA, checkpoint_manifest_sha256=shared.CHECKPOINT,
                              status="qualified", reviewed=True, parent_profile=PROFILE,
                              qualification_source_sha256=closure), "A3 qualification drift")
    shared.matches(qual["device"], dict(gpu_uuid=UUID3, lane="A3", physical_index=3, visible_index=0, host=reg["host"]),
                   "A3 qualification hardware drift")
    shared.matches(qual["qualification_origin"], {k: qual[k] for k in
                   ("device", "qualification_commit", "qualification_source_sha256", "executor_sha256")}, "A3 origin")
    shared.matches(done, dict(registered=I3, received=45, offer=64, failures=[], schema=reg["schema"]), "A3 completion")
    shared.coverage(qual["cases"], P3)
    CHECK(all({p.name for p in root.glob(f"{prefix}-*.json")} == {f"{prefix}-{i:02}.json" for i in I3}
              for prefix in ("case", "receipt")), "A3 case coverage")
    pin = dict(indices=[0, 44], uuid=UUID3, commit=reg["commit"], runner_sha256=A3_RUNNER,
               qualification_commit=qual["qualification_commit"], qualification_sha256=PINS3["qualification.json"],
               qualification_source_sha256=closure, package_sha256=PINS3["package.sha256"])
    return e, done, qual, source, pin, package


def composite_pin(a0, a3, source0, source3):
    CHECK(a0["indices"] == [45, 89] and a3["indices"] == [0, 44] and a0["uuid"] != a3["uuid"],
          "Wrong shard partition")
    expected = {shared.CORE: shared.EXECUTOR, shared.SCORING: physical.SCORER_SHA}
    for source in (source0, source3):
        shared.matches(source, expected, "Executor/scorer drift between shards")
    critical = sorted(p for p in source0 if p.startswith("bdlm_serving/"))
    CHECK(critical and all(source3.get(p) == source0[p] for p in critical), "Serving dependency drift between shards")
    return dict(schema="gemma-q64-two-shard-producers-v1", offer=64, executor_sha256=shared.EXECUTOR,
                runtime=RUNTIME, shared_serving_sha256=physical.digest({p: source0[p] for p in critical}),
                shards={"A0": a0, "A3": a3})


def rebuild(raw, i, lane, arm, tasks, native, tokenizer):
    return physical.rebuild_case(raw, q=64, task=tasks[i], arm=arm, q64_source=lane,
                                 native_prompt_ids=native[i].ids, tokenizer=tokenizer)


def audit(base, formal_runner, tasks, native, tokenizer):
    e0, board, s0, p0, ledger, pairs = a0_evidence(base/"results"/A0)
    e3, done, qual, s3, p3, package = a3_evidence(base/"results"/A3, formal_runner)
    pin = composite_pin(p0, p3, s0, s3)
    cases, panel = {}, {}
    native0 = e0.doc("native-inputs.json", board["native_inputs_sha256"])
    CHECK(set(native0) == {str(i) for i in I0}, "A0 registered native inputs coverage")
    for receipt in ledger:
        i, arm, raw_sha = receipt["summary"]["index"], receipt["arm"], receipt["tape_sha"]
        path = f"raw/{arm}-{i:02}.json"
        raw = shared.parse(shared.blob(e0.root/path, raw_sha)[0])
        b = native[i]
        shared.identity(native0[str(i)], tasks[i])
        shared.matches(native0[str(i)], dict(input_sha=b.input_sha, raw_sha=b.pair_sha), "A0 native ledger drift")
        shared.matches(raw, dict(provenance=board, native_input_sha256=b.input_sha, native_raw_sha256=b.pair_sha),
                       "A0 raw producer/native binding")
        row = rebuild(raw, i, "A0", "candidate" if arm == "full" else "parent", tasks, native, tokenizer)
        shared.a1_summary(row, receipt["summary"])
        if i in P0:
            panel[arm,i] = (raw, row, receipt)
        if arm == "full":
            cases[i] = shared.seal_row(row, receipt, raw_sha, b, producer_shard="A0", producer_path=path,
                                       execution_source="qualification" if i in P0 else "formal")
    forks = {}
    for pair in pairs:
        i = pair["index"]
        c, row, cr = panel["full",i]
        p, parent, pr = panel["strict",i]
        t = shared.first_expansion(row)
        fork = shared.first_fork(shared.a1_as_common(c), shared.a1_as_common(p), t)
        CHECK(t is not None and fork["strict_q"] == 64 and fork["candidate_q"] == 256 and
              pair["parent"] == pr["summary"] and pair["candidate"] == cr["summary"] and
              pair["first"] == dict(tick=t, ordinal=fork["ordinal"], parent_Q=64, full_Q=256),
              "A0 qualification pair drift")
        forks[str(i)] = dict(fork, parent_raw_sha256=pr["tape_sha"])

    reused = {r["index"]: r["sha256"] for r in qual["cases"]}
    for i in I3:
        path, rp = f"case-{i:02}.json", f"receipt-{i:02}.json"
        raw, receipt = e3.doc(path, package[path]), e3.doc(rp, package[rp])
        sha = package[path]
        shared.matches(receipt, dict(raw_sha256=sha, source="qualification" if i in reused else "formal"),
                       "A3 receipt generation source")
        CHECK(raw["qualification_origin"] == qual["qualification_origin"] and
              (i not in reused or sha == reused[i] == package[f"qualification-r8/{path}"]), "A3 raw origin drift")
        row = rebuild(raw, i, "A3", "candidate", tasks, native, tokenizer)
        shared.common_summary(row, receipt)
        CHECK(i not in cases, "Overlapping Q64 shard")
        cases[i] = shared.seal_row(row, receipt, sha, native[i], producer_shard="A3", producer_path=path,
                                   receipt_file_sha256=package[rp], execution_source=receipt["source"])
    for indices in (I0, I3):
        CHECK([cases[i]["index"] for i in indices] == indices, "Incomplete Q64 shard")
    totals = shared.summarize([cases[i] for i in I3])
    shared.matches(done, dict(correct=totals["correct"], peak_decoder_q=totals["peak"],
                              **{k: totals["counts"][k] for k in ("N", "F", "Q")}), "A3 final rollup drift")
    return cases, dict(producer_pin=pin, shards={"A0": dict(root=str(e0.root), files=e0.files, forks=forks),
                                                "A3": dict(root=str(e3.root), files=e3.files)})


def main():
    CHECK(not os.environ.get("CUDA_VISIBLE_DEVICES", ""), "Hide all CUDA devices for this CPU audit")
    from bdlm_serving.evaluation.frozen90 import MANIFEST, load_tasks
    from experiments.t2t.serving_slots import fixed90_gate, mask_pair_gemma
    from transformers import AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--a3-runner-source", required=True, type=Path,
                        help="Formal runner source bytes from git 23e6e81")
    args = parser.parse_args()
    CHECK(not args.out.exists(), "Refusing to overwrite an audit")
    base = args.root.resolve()
    manifest = shared.parse(shared.blob(MANIFEST, shared.MANIFEST_SHA)[0])
    shared.blob(Path(mask_pair_gemma.__file__), shared.INPUT_DIGEST)
    tasks = load_tasks(base/"runtime/t2t-native-1125/prefix90/samples.json")
    checkpoint = base/"models/diffusiongemma-cd40195"
    tokenizer = physical.load_tokenizer(checkpoint)
    shared.blob(checkpoint/"processor_config.json", shared.PROCESSOR)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    native, proof = shared.native_bindings(base/"results/gemma-native-argmax-h0-v4", tasks, processor,
                                           mask_pair_gemma.input_digest)
    proof.update(processor_config_sha256=shared.PROCESSOR, tokenizer_files_sha256=physical.TOKENIZER_FILES)
    print("Verified all 90 Native tensor inputs", flush=True)
    rows, evidence = audit(base, args.a3_runner_source, tasks, native, tokenizer)
    impl = {p.name: shared.blob(p)[1] for p in (Path(__file__), Path(shared.__file__), Path(physical.__file__))}
    doc = shared.document(64, rows, evidence, proof, impl, producer_pin=evidence["producer_pin"])
    lock = (shared.EXECUTOR, doc["runner_sources_sha256"], shared.CHECKPOINT, physical.SCORER_SHA)
    fixed90_gate.audited(doc, manifest["samples"], {("gemma", 64): lock})
    with args.out.open("xb") as stream:
        stream.write((json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode())
    print(f"Audited Q64: {len(rows)} official rescores; producer pin {lock[1]}")
    print(f"{shared.blob(args.out)[1]}  {args.out}")


if __name__ == "__main__":
    main()
