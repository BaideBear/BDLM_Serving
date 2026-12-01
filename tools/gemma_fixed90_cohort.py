"""Produce fixed90_gate documents for three sealed n164 Gemma cohorts (CPU only).

The allowlist is specific to these completed runs. Native hashes are checked
against the raw pair and its receipt before processor replay; only then may
the replayed IDs be used as the expected physical encoder input.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean

from tools import gemma_fixed_physical_rows as physical
from tools.fixed_admission_rows import FAMILY, MANIFEST_SHA, SAMPLES


COMMIT = "6175e24b37d81d55361b0565ef107ad1e04f3cb6"
EXECUTOR = "5681908c23b5549b8fbf26b75aea0bb3fc15947337bd672aff8e0b149adc8530"
CHECKPOINT = "ceb951734eb354728d7ba984093739119addbeda981b554af46d5dc105071f53"
PROCESSOR = "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c"
INPUT_DIGEST = "68747ff8c4d7c46ebc2df48dd2b99f2acca13c752ef1ee4c7db166fc600ec2a7"
H0_PARENT_SHA = "d325ff5d8cb5a0d4b982f8bbaeb43db027ba054bf6f109da0bb79c546614cc9b"
CORE = "experiments/t2t/serving_slots/gemma_full_admission.py"
SCORING = "bdlm_serving/evaluation/scoring.py"
IDS = list(range(90))
SOURCE = {
    32: "24c09f2bd2fcaa31d5a651ee0fe1b7c107f67afad7d79d91308875902a3d0097",
    128: "90b5623b4bb85661396792fed3ee4096ab90b1d0e50588c2640a1164fa88c0e4",
    256: "140d195970cc1d89667e7b4dd85c6fe5bda183743b7407ab7949d387f51433f8",
}
ROOTS = {
    32: "gemma-full-admission-q32-a1-6175e24/attempt-20261128T174600Z.qJ5PpQyI",
    128: "gemma-full-admission-q128-fixed90-h0-v1-6175e24",
    256: "gemma-q256-admission-h4-6175e24-v1",
}
UUID = {32: "GPU-861c9b5d-1e73-2550-f832-b73988bc64ff",
        128: "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb",
        256: "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"}
COMPLETE = {
    32: "757d15c1c4065951b7157f1d2c951bfe0f36ca4068e5603e1abc1d1cb752fd34",
    128: "6ea05d6a42e23c80b0e1f37c44da775c374077654f150db97c07bb4c1c465ae2",
    256: "44f8d3a2b75222dd1515460d2fb2211821fd25e52b4ea595b931e15c911238d6",
}
CHECK = physical.check


def blob(path, expected=None):
    data = path.read_bytes()
    found = sha256(data).hexdigest()
    CHECK(expected is None or found == expected, f"Digest mismatch: {path}")
    return data, found


def parse(data):
    return json.loads(data, object_pairs_hook=physical.unique_object, parse_constant=physical.invalid_constant)


class Evidence:
    def __init__(self, root):
        self.root = root
        self.files = {}

    def read(self, path, expected=None):
        data, found = blob(self.root / path, expected)
        CHECK(self.files.get(path, found) == found, f"Evidence changed while reading: {path}")
        self.files[path] = found
        return data

    def doc(self, path, expected=None):
        return parse(self.read(path, expected))

    def ledger(self, path, expected):
        data = self.read(path, expected)
        CHECK(data.endswith(b"\n"), f"Truncated ledger: {path}")
        return [parse(line) for line in data.splitlines()]


def identity(row, task):
    CHECK(all(type(row[k]) is type(task[k]) and row[k] == task[k] for k in physical.IDENTITY),
          f"Frozen identity mismatch: {task['index']}")


def coverage(rows, order):
    seen = [r["index"] for r in rows]
    CHECK(all(type(i) is int for i in seen) and seen == order and len(set(seen)) == len(seen),
          "Wrong ordered case coverage")


def matches(row, expected, note):
    CHECK(all(k in row and type(row[k]) is type(v) and row[k] == v for k, v in expected.items()), note)


@dataclass(frozen=True)
class NativeInput:
    input_sha: str
    pair_sha: str
    receipt_sha: str
    ids: list


def replay_input(processor, input_digest, task, expected_sha):
    data = processor.apply_chat_template([{"role": "user", "content": task["prompt"]}],
        tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    CHECK(all(t.device.type == "cpu" for t in data.values() if t is not None),
          "Expected CPU processor tensors")
    CHECK(input_digest(data) == expected_sha, f"Native input tensor digest drift: {task['index']}")
    ids = data["input_ids"]
    CHECK(ids.ndim == 2 and ids.shape[0] == 1, "Native input batch is not one")
    return physical.tokens(ids[0].tolist())


def native_bindings(root, tasks, processor, input_digest):
    native = Evidence(root)
    complete = native.doc("complete.json", "146a0c7b2ceb5b998786c99e9f5ad32168234da6c0258c3657eefe8e8659f72c")
    reg = native.doc("registration.json", "9abf5dec592f978b4b8c9ad82ab19d9d4956c61d8e5f5ac6e259bb6714538d0e")
    qual = native.doc("qualified-six.json", "e85836e5e4099fed151e65ba1450aacc9c81a76b8f5edb6d32f6539a0f340afe")
    rec = native.ledger("receipts.ndjson", "b95a7a3aec58ac20e2abe98b7ef5f4932e0a643674c6ac9469bc26096a1bdb02")
    proof = physical.digest(reg)
    CHECK(sorted(reg["order"]) == IDS and set(reg["arms"]) == {"native", "step", "paid"},
          "Native registration coverage")
    matches(reg, dict(samples=SAMPLES, scorer=physical.SCORER_SHA, gpu=UUID[128],
                      transformers="5.12.0"), "Native registration identity")
    matches(complete, dict(reg=proof, indices=reg["order"], pairs=90, endpoint_exact=90,
                           matching_paid_prefix=90), "Native completion is not exact frozen90")
    matches(qual, dict(reg=proof, indices=reg["panel"], pairs=6, endpoint_exact=6,
                       matching_paid_prefix=6), "Native qualification mismatch")
    CHECK(qual["multiblock"] >= 2 and reg["order"][:6] == reg["panel"], "Native qualification exposure")
    coverage(rec, reg["order"])
    CHECK({p.name for p in (root/"pairs").glob("*.json")} == {f"{i:02}.json" for i in IDS},
          "Native raw pair coverage")
    result = {}
    for r in rec:
        i = r["index"]
        f = f"pairs/{i:02}.json"
        raw = native.doc(f, r["raw_sha"])
        identity(raw, tasks[i])
        identity(r, tasks[i])
        matches(raw, {k: v for k, v in r.items() if k not in ("arms", "raw_sha", "ids_sha", "encoder_sha")},
                f"Native raw/receipt mismatch: {i}")
        CHECK(raw["reg"] == proof and raw["paid_prefix"] is True and len(raw["matches"]) == 5
              and all(v is True for v in raw["matches"].values()) and physical.is_sha(raw["input_sha"]),
              f"Unqualified native pair: {i}")
        for arm in reg["arms"]:
            a = raw["arms"][arm]
            CHECK(a["metrics"] == r["arms"][arm] and physical.digest(a["ids"]) == r["ids_sha"][arm]
                  and physical.digest(a["encoder"]) == r["encoder_sha"][arm], f"Native arm seal drift: {i}")
        ids = replay_input(processor, input_digest, tasks[i], raw["input_sha"])
        CHECK(len(ids) == r["arms"]["native"]["prefill_Q"], f"Native prefill width drift: {i}")
        result[i] = NativeInput(raw["input_sha"], r["raw_sha"], physical.digest(r), ids)
        del native.files[f]  # Per-case native raw digests go in the output rows.
    return result, dict(root=str(root), files=native.files, registration_digest=proof,
                        input_digest_source_sha256=INPUT_DIGEST)


class Cohort:
    def __init__(self, base, q, tasks, native, tokenizer):
        self.base, self.q, self.tasks, self.native, self.tokenizer = base, q, tasks, native, tokenizer
        self.e = Evidence(base/"results"/ROOTS[q])
        self.complete = self.e.doc("complete.json", COMPLETE[q])

    def case(self, path, i, sha, arm="candidate"):
        data, _ = blob(path, sha)
        raw = parse(gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data)
        b = self.native[i]
        row = physical.rebuild_case(raw, q=self.q, task=self.tasks[i], arm=arm,
                                    native_prompt_ids=b.ids, tokenizer=self.tokenizer)
        CHECK(row["official_rescore_verified"] and row["native_prompt_verified"], "Unverified case")
        return raw, row

    def source(self, evidence, prefix=""):
        data = evidence.read("source.sha256", SOURCE[self.q])
        entries = {}
        for line in data.decode().splitlines():
            sha, path = line.split(maxsplit=1)
            path = path.removeprefix("./")
            CHECK(physical.is_sha(sha) and path not in entries and
                  not Path(path).is_absolute() and ".." not in Path(path).parts, "Invalid source manifest")
            entries[path] = sha
        matches(entries, {prefix+CORE: EXECUTOR, prefix+SCORING: physical.SCORER_SHA},
                "Executor/scorer missing from source seal")
        return entries

    def a1(self):
        e = self.e
        reg = e.ledger("progress.ndjson", "1294c69aea40cde42aef8ecf471870f727be73ed02fb5fd207b5d919716ce879")
        qual = e.doc("qualification.json", "63c5d14283e6d3f069332b6705aa599fa910e40b641878a4c628ff9e21e65201")
        CHECK(e.read("pipeline.exit").split() == [b"0", b"0"], "A1 transport did not finish")
        source = self.source(e)
        e.read("runner.py", source["gemma-q32-a1.py"])
        e.read("receive.py", "13307cb836826cf45e3139b0827a231873fde1d48fed9dccadc90f1412f12553")
        board = dict(reg[0])
        CHECK(board.pop("kind") == "registered", "A1 missing registration")
        matches(board, dict(offer=32, cap=physical.CAP, uuid=UUID[32], commit=COMMIT, panel=[13, 2],
                           source_sha256=SOURCE[32], executor_sha256=EXECUTOR, checkpoint_manifest=CHECKPOINT,
                           samples_sha256=SAMPLES, scorer_sha256=physical.SCORER_SHA), "A1 registration")
        one = lambda k: only([r for r in reg if r["kind"] == k])
        CHECK(qual == one("qualification") == dict(board, kind="qualification", status="qualified")
              and self.complete == reg[-1] == one("formal_complete") == dict(board, kind="formal_complete", count=90)
              and one("checkpoint_verified")["manifest"] == CHECKPOINT, "A1 completion/qualification drift")
        start = one("formal_start")
        CHECK(start == dict(board, kind="formal_start", indices=IDS, reuse=board["panel"])
              and reg.index(qual) < reg.index(start), "A1 formal phase missing")
        registered_cases = [r for r in reg if r["kind"] == "case"]
        panel = board["panel"]
        CHECK([(r["arm"], r["summary"]["index"]) for r in registered_cases] ==
              [(a, i) for i in panel for a in ("strict", "full")] +
              [("full", i) for i in IDS if i not in panel], "A1 case coverage/order")
        pairs = [r for r in reg if r["kind"] == "paired"]
        coverage(pairs, panel)
        CHECK(all(reg.index(r) < reg.index(qual) for r in pairs)
              and all((reg.index(r) < reg.index(start)) == (r["summary"]["index"] in panel)
                      for r in registered_cases), "A1 phase boundaries")
        by_key = {(r["arm"], r["summary"]["index"]): r for r in registered_cases}
        qualification = {}
        for p in pairs:
            i = p["index"]
            s, c = by_key["strict", i], by_key["full", i]
            parent, r = self.case(e.root/f"raw/strict-{i:02}.json", i, s["tape_sha"], "parent")
            trial, v = self.case(e.root/f"raw/full-{i:02}.json", i, c["tape_sha"])
            a1_summary(r, s["summary"])
            a1_summary(v, c["summary"])
            t = v["first_projections"][1]["tick"]
            CHECK(r["first_projections"][1]["tick"] == t and v["over"] > 0 and r["over"] == 0
                  and parent["provenance"] == trial["provenance"] == board
                  and parent["decoder"][:t] == trial["decoder"][:t]
                  and parent["entry"][str(t)] == trial["entry"][str(t)], "A1 qualification input drift")
            fork = first_fork(a1_as_common(trial), a1_as_common(parent), t)
            CHECK(p["parent"] == s["summary"] and p["candidate"] == c["summary"]
                  and p["first"] == dict(tick=t, ordinal=fork["ordinal"], parent_Q=fork["strict_q"],
                                         full_Q=fork["candidate_q"]), "A1 qualification fork mismatch")
            qualification[str(i)] = dict(fork=fork, parent_sha256=s["tape_sha"], candidate_sha256=c["tape_sha"])
        rows = {}
        for i in IDS:
            r = by_key["full", i]
            raw, row = self.case(e.root/f"raw/full-{i:02}.json", i, r["tape_sha"])
            CHECK(raw["provenance"] == board, "A1 case provenance drift")
            a1_summary(row, r["summary"])
            rows[i] = self.seal_row(row, r, r["tape_sha"], reused_qualification=i in panel)
        rollup = e.doc("frozen90-rollup.json", "d4f1dbd8be89be0ded486a33667ec2fc5436660ffa824f99a62bbfde44f19770")
        matches(rollup, dict(count=90, qualified=True, formal_started=True, status="complete",
                             exit_codes=["0", "0"], pid=board["pid"]), "A1 sealed rollup identity")
        check_rollups(rows, rollup["cohorts"], 32)
        return rows, dict(registration=board, qualification=qualification, reused_indices=panel)

    def h0(self):
        e, done = self.e, self.complete
        reg = e.doc("registration.json")
        CHECK(reg == done["registration"] and not (e.root/"audit-rejected.json").exists(), "H0 registration/rejection")
        matches(reg, dict(q=128, cap=physical.CAP, gpu=UUID[128], registered=IDS, source_sha256=SOURCE[128],
                          executor_sha256=EXECUTOR, parent_sha256=H0_PARENT_SHA), "H0 registration identity")
        source_e = Evidence(self.base/"runtime"/ROOTS[128])
        source = self.source(source_e)
        for path in (CORE, SCORING, "experiments/t2t/serving_slots/gemma_full_admission_fixed90_h0.py"):
            source_e.read(path, source[path])
        qs = "qualification/seal.json"
        CHECK(Path(reg["qualification_path"]).resolve() == (e.root/qs).resolve(), "H0 qualification path")
        qual = e.doc(qs, reg["qualification_sha256"])
        matches(qual, dict(status="qualified", reviewed=True, offer=128, cap=physical.CAP, mode="full_admission",
                          admission_boundary="first_projection_of_later_head", executor_sha256=EXECUTOR,
                          qualification_commit=COMMIT, checkpoint_manifest_sha256=CHECKPOINT,
                          scorer_sha256=physical.SCORER_SHA, samples_sha256=SAMPLES,
                          parent_ticket_sha256=H0_PARENT_SHA, runtime=reg["runtime"]), "H0 qualification identity")
        origin = reg["qualification_origin"]
        matches(qual, origin, "H0 qualification origin drift")
        CHECK(qual["device"]["gpu_uuid"] == UUID[128] and qual["device"]["lane"] == "H0"
              and qual["source_files"] == source
              and physical.digest(source) == qual["qualification_source_sha256"], "H0 qualified source drift")
        verdict = e.doc("qualification/verdict.json", "be9c190871fa98dd59ef0f9426d3bfee9714d3e40568f3182a05405fc849fce2")
        CHECK(verdict["status"] == "qualified", "H0 rejected qualification")
        panel = reg["qualification_exposed"]
        coverage(qual["cases"], panel)
        coverage(verdict["tickets"], panel)
        CHECK(len(panel) >= 2, "Insufficient H0 qualification exposure")
        qualified = {}
        for a, t in zip(qual["cases"], verdict["tickets"], strict=True):
            i = a["index"]
            ticket = e.doc(f"qualification/ticket-{i:02}.json")
            CHECK(ticket == t and t["status"] == "qualified" and t["strict_exact"] is True
                  and t["runtime_error"] is None, "H0 qualification ticket mismatch")
            raw, row = self.case(e.root/f"qualification/case-{i:02}.json", i, a["sha256"])
            strict = e.doc(f"qualification/strict-{i:02}.json", a["strict_sha256"])
            common_summary(row, t["candidate"])
            fork = first_fork(raw, strict, first_expansion(row))
            CHECK(fork is not None and fork == t["candidate"]["first_fork"], "H0 qualification lacks exposure")
            qualified[str(i)] = dict(fork=fork, parent_sha256=a["strict_sha256"], candidate_sha256=a["sha256"])
        p = Evidence(self.base/"results/gemma-live-q128-frozen90-h0-torch29-v1-r2")
        pc = p.doc("complete.json", H0_PARENT_SHA)
        refs = p.ledger("receipts.ndjson", pc["receipts_sha256"])
        coverage(refs, IDS)
        anchors = e.doc("parent-anchors.json", done["anchors_sha256"])
        coverage(anchors, reg["parent_anchors"])
        for a in anchors:
            i = a["index"]
            CHECK(a["exact"] is True and a["parent_raw_sha256"] == refs[i]["raw_sha256"]
                  and e.doc(f"parent-anchor-{i:02}.json") == p.doc(f"case-{i:02}.json", a["parent_raw_sha256"]),
                  "H0 strict replay anchor mismatch")
        rec = e.ledger("receipts.ndjson", done["receipts_sha256"])
        coverage(rec, IDS)
        rows = {}
        for i, r in enumerate(rec):
            raw, row = self.case(e.root/f"case-{i:02}.json", i, r["raw_sha256"])
            f = f"case-{i:02}.json"
            strict = p.doc(f, refs[i]["raw_sha256"])
            del p.files[f]
            identity(strict["summary"], self.tasks[i])
            CHECK(strict["error"] is None and strict["encoder"][0]["input_ids"] == self.native[i].ids,
                  "H0 strict parent prompt or terminal failure")
            common_summary(row, r)
            CHECK(first_fork(raw, strict, first_expansion(row)) == r["first_fork"], "H0 formal fork drift")
            rows[i] = self.seal_row(row, r, r["raw_sha256"], parent_raw_sha256=refs[i]["raw_sha256"])
        check_rollups(rows, done["cohorts"], 128)
        return rows, dict(registration=reg, qualification=qualified, parent_source=p.files,
                          source_files=source_e.files)

    def h4(self):
        e, done = self.e, self.complete
        reg = e.doc("registration.json", done["registration_sha256"])
        qual = e.doc("qualified.json", done["qualified_sha256"])
        source = self.source(e, "src/")
        for path in ("src/"+CORE, "src/"+SCORING, "panel.py"):
            e.read(path, source[path])
        matches(reg, dict(source=COMMIT, source_manifest_sha256=SOURCE[256], uuid=UUID[256], q=256,
                          cap=physical.CAP, checkpoint_manifest_sha256=CHECKPOINT, samples_sha256=SAMPLES),
                "H4 registration identity")
        coverage(reg["cases"], IDS)
        for i in IDS:
            identity(reg["cases"][i], self.tasks[i])
        matches(done, dict(source=COMMIT, uuid=UUID[256]), "H4 complete identity")
        matches(qual, dict(source=COMMIT), "H4 qualification source")
        CHECK(e.read("checkpoint.verified").split() == [CHECKPOINT.encode(), b"19"], "H4 checkpoint receipt")
        matches(e.doc("loaded.json"), dict(source=COMMIT, uuid=UUID[256], layers=30, pid=qual["pid"]),
                "H4 loaded layer/qualification identity")
        qrows = e.ledger("qualification/pairs.ndjson", qual["pairs_sha256"])
        coverage(qrows, qual["checked"])
        CHECK(qual["checked"] == reg["qualification_order"][:len(qrows)]
              and qual["exposed"] == [r["index"] for r in qrows if r["later_first_full_F"]]
              and len(qual["exposed"]) >= 2, "H4 qualification exposure")
        qualified = {str(r["index"]): self.h4_pair("qualification", r) for r in qrows}
        rec = e.ledger("formal/pairs.ndjson", done["pairs_sha256"])
        coverage(rec, IDS)
        rows = {i: self.h4_pair("formal", r) for i, r in enumerate(rec)}
        check_rollups(rows, done["cohorts"], 256)
        return rows, dict(registration=reg, qualification={i: {k: r[k] for k in (
            "raw_sha256", "parent_raw_sha256", "later_first_full_F", "receipt_sha256")}
            for i, r in qualified.items()})

    def h4_pair(self, phase, r):
        i = r["index"]
        raw = {}
        for arm in ("parent", "candidate"):
            raw[arm], row = self.case(self.e.root/f"{phase}/{i:02}-{arm}.json.gz", i, r["raw_sha256"][arm], arm)
            common_summary(row, r, saturating=True)
            raw[arm]["score"].pop("stderr", None)
        CHECK(r["pair_exact"] is True and raw["parent"] == raw["candidate"], "H4 parent/candidate raw divergence")
        return self.seal_row(row, r, r["raw_sha256"]["candidate"], parent_raw_sha256=r["raw_sha256"]["parent"])

    def seal_row(self, row, receipt, raw_sha, **extra):
        return seal_row(row, receipt, raw_sha, self.native[row["index"]], **extra)


def seal_row(row, receipt, raw_sha, native, **extra):
    keys = ("index", "task_id", "seed", "dataset", "correct", "terminal", "N", "F", "Q", "peak",
            "over", "build_Q", "decoder_F", "encoder_F", "encoder_Q", "prefill_Q", "rolling_Q",
            "extra_full_admission_F", "later_first_full_F", "later_first_full_Q", "prompt_sha256",
            "output_ids_sha256", "decoder_input_evidence", "official_rescore_verified", "native_prompt_verified")
    result = {k: row[k] for k in keys}
    result["first_projections"] = [[t["tick"], t["ordinal"], t["q"]] for t in row["first_projections"]]
    return dict(result, **extra, raw_sha256=raw_sha, receipt_sha256=physical.digest(receipt),
                native_input_sha256=native.input_sha, native_raw_sha256=native.pair_sha,
                native_receipt_sha256=native.receipt_sha)


def only(items):
    CHECK(len(items) == 1, "Expected exactly one ledger marker")
    return items[0]


def first_expansion(row):
    return next((p["tick"] for p in row["first_projections"] if p["over"]), None)


def a1_as_common(raw):
    return dict(events=raw["events"], decoder_positions=raw["positions"], output_ids=raw["output"],
                score=raw["score"], encoder=[dict(positions=p, input_ids=t) for p, t in raw["encoder"]])


def first_fork(candidate, parent, tick):
    a, b = candidate["events"], parent["events"]
    n = len(a) if tick is None else tick
    fields = ("positions", "ordinal", "sampled_absolute", "written_absolute", "dirty_before_absolute",
              "dirty_after_absolute", "encoder_F", "encoder_Q", "encoded", "parts")
    CHECK(len(b) >= n and all(all(x[k] == y[k] for k in fields)
          for x, y in zip(a[:n], b[:n], strict=True)), "First-fork prefix drift")
    if tick is None:
        CHECK(len(a) == len(b) and all(candidate[k] == parent[k] for k in
              ("decoder_positions", "encoder", "output_ids")) and
              candidate["score"]["correct"] is parent["score"]["correct"], "Unexposed trajectory drift")
        return None
    CHECK(n < len(b), "Fork after strict terminal")
    x, y = a[n], b[n]
    h = x["ordinal"]
    cert = x["full_admission"]
    base = x["positions"][0]
    CHECK(h == y["ordinal"] > 0 and candidate["encoder"][:h+1] == parent["encoder"][:h+1]
          and not x["dirty_before_absolute"] and not y["dirty_before_absolute"]
          and y["sampled_absolute"] == y["positions"] == [base+j for j in cert["parent_rows"]],
          "First projection does not match strict paid subset")
    return dict(tick=tick, ordinal=h, strict_q=len(y["positions"]), candidate_q=len(x["positions"]))


def a1_summary(row, record):
    identity(record, row)
    pairs = dict(N="N", F="F", Q="decoder_Q", decoder_F="decoder_F", encoder_F="encoder_F",
                 encoder_Q="encoder_Q", peak="peak_Q", prefill_Q="prefill_Q", over="over_offer_Q",
                 extra_full_admission_F="admission_F", terminal="terminal", correct="correct",
                 output_ids_sha256="output_sha256")
    matches(record, {v: row[k] for k, v in pairs.items()}, "A1 measured bill differs from receipt")


def common_summary(row, r, *, saturating=False):
    identity(r, row)
    pairs = dict(N="N", F="F", Q="Q", decoder_F="D", encoder_F="E", peak="peak_decoder_q",
                 prefill_Q="prefill_Q", encoder_Q="encoder_Q", over="over_offer_Q", correct="correct",
                 prompt_sha256="prompt_sha256", output_ids_sha256="output_ids_sha256")
    extra = dict(state="length_cap" if row["terminal"] == "cap" else "eos", failure=None, pending_at_end=0,
                 unreceipted_F=0, unreceipted_Q=0, unreceipted_encoder_F=0)
    if saturating:
        extra.update(extra_Q=0, extra_full_admission_F=0, rolling_Q=row["Q"]-row["later_first_full_Q"],
                     later_first_full_Q=row["later_first_full_Q"], later_first_full_F=row["later_first_full_F"],
                     first_admission_tick=(row["first_projections"][1]["tick"]
                                           if row["later_first_full_F"] else None))
    else:
        extra.update(admission_F=row["extra_full_admission_F"], admission_Q=row["build_Q"],
                     rolling_Q=row["rolling_Q"], first_admission_tick=first_expansion(row))
    matches(r, {**{v: row[k] for k, v in pairs.items()}, **extra}, "Measured bill differs from receipt")


def summarize(rows):
    keys = ("N", "F", "Q", "decoder_F", "encoder_F", "encoder_Q", "prefill_Q", "over", "build_Q",
            "later_first_full_F", "later_first_full_Q", "extra_full_admission_F", "rolling_Q")
    sums = {k: sum(r[k] for r in rows) for k in keys}
    return dict(n=len(rows), counts=sums, correct=sum(r["correct"] for r in rows),
                peak=max(r["peak"] for r in rows), terminals=dict(Counter(r["terminal"] for r in rows)),
                TPF=mean(r["N"]/r["F"] for r in rows), TE=sums["N"]/sums["Q"])


GROUPS = (("original30", IDS[:30]), ("new60", IDS[30:]), ("frozen90", IDS))


def check_rollups(rows, sealed, q):
    for name, ii in GROUPS:
        group = [rows[i] for i in ii]
        result = summarize(group)
        sums = result["counts"]
        exposed = [r["index"] for r in group if r["later_first_full_F"]]
        basic = {k: sums[k] for k in ("N", "F", "encoder_Q")}
        basic["correct"] = result["correct"]
        if q == 32:
            r = sealed["added60" if name == "new60" else name]
            matches(r, dict(basic, count=len(ii), decoder_Q=sums["Q"], decoder_F=sums["decoder_F"],
                            encoder_F=sums["encoder_F"], prefill_Q=sums["prefill_Q"], exposed=len(exposed),
                            admission_F=sums["extra_full_admission_F"], over_offer_Q=sums["over"],
                            terminal=result["terminals"]), "A1 sealed rollup mismatch")
            tpf, te = r["tpf"], r["te_decoder"]
        else:
            r = sealed[name]["candidate" if q == 128 else "both_arms"]
            matches(r, dict(basic, n=len(ii), D=sums["decoder_F"], E=sums["encoder_F"], Q=sums["Q"],
                            failures=[], unscored=[]), "Sealed rollup mismatch")
            if q == 128:
                matches(r, dict(admission_F=sums["extra_full_admission_F"], admission_Q=sums["build_Q"],
                                over_offer_Q=sums["over"], rolling_Q=sums["rolling_Q"],
                                peak_decoder_q=result["peak"]), "H0 sealed admissions mismatch")
                CHECK(sealed[name]["exposed"] == exposed, "H0 sealed exposure mismatch")
            else:
                matches(sealed[name], dict(exact_pairs=len(ii), extra_F=0, extra_Q=0,
                                            later_first_full_F=sums["later_first_full_F"],
                                            requests_with_later_head=len(exposed)), "H4 sealed exposure mismatch")
            tpf, te = r["macro_TPF"], r["pooled_TE"]
        CHECK(isclose(result["TPF"], tpf) and isclose(result["TE"], te), "Sealed TPF/TE mismatch")


def document(q, rows, evidence, native, implementation, *, producer_pin=None):
    CHECK(sorted(rows) == IDS, "Incomplete cohort cannot be sealed")
    cases = {str(i): rows[i] for i in IDS}
    CHECK(all(type(r["index"]) is int and r["index"] == i
              and r["official_rescore_verified"] is True and r["native_prompt_verified"] is True
              and all(physical.is_sha(r[k]) for k in ("native_input_sha256", "native_receipt_sha256",
                      "native_raw_sha256", "receipt_sha256", "raw_sha256"))
              for i, r in rows.items()), "Unverified case cannot be sealed")
    source = SOURCE[q] if producer_pin is None else physical.digest(producer_pin)
    if producer_pin is not None:
        CHECK(q == 64 and evidence["producer_pin"] == producer_pin, "Wrong composite producer evidence")
    header = dict(schema="gemma-fixed90-physical-v1", family=FAMILY, model="gemma", q=q, cohort="frozen90",
                  manifest_sha256=MANIFEST_SHA, samples_sha256=SAMPLES, executor_sha256=EXECUTOR,
                  runner_sources_sha256=source, checkpoint=CHECKPOINT, scorer=physical.SCORER_SHA,
                  native_evidence=native, formal_evidence=evidence, audit_implementation=implementation)
    context = physical.digest(header)
    seals = {k: physical.digest([context, v]) for k, v in cases.items()}
    groups = {k: summarize([rows[i] for i in ii]) for k, ii in GROUPS}
    full = groups["frozen90"]
    return dict(header, complete=True, native_prompts_verified=True, verified=90, missing=[],
                sealed_failures=[], N=full["counts"]["N"], correct=full["correct"], TPF=full["TPF"], TE=full["TE"],
                counts=full["counts"], cohorts=groups, cases=cases, seal_digests=seals, seal_context_sha256=context)


def main():
    from bdlm_serving.evaluation.frozen90 import MANIFEST, load_tasks
    from experiments.t2t.serving_slots import fixed90_gate, mask_pair_gemma
    from transformers import AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="n164 project root")
    parser.add_argument("--out", required=True, type=Path, help="New output directory under analyst ownership")
    args = parser.parse_args()
    base = args.root.resolve()
    CHECK(not args.out.exists(), "Refusing to replace output directory")
    blob(MANIFEST, MANIFEST_SHA)
    blob(Path(mask_pair_gemma.__file__), INPUT_DIGEST)
    tasks = load_tasks(base/"runtime/t2t-native-1125/prefix90/samples.json")
    checkpoint = base/"models/diffusiongemma-cd40195"
    tokenizer = physical.load_tokenizer(checkpoint)
    blob(checkpoint/"processor_config.json", PROCESSOR)
    proc = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    native, proof = native_bindings(base/"results/gemma-native-argmax-h0-v4", tasks, proc, mask_pair_gemma.input_digest)
    proof["processor_config_sha256"] = PROCESSOR
    proof["tokenizer_files_sha256"] = physical.TOKENIZER_FILES
    print("Verified 90 sealed native tensor inputs", flush=True)
    impl = {p.name: blob(p)[1] for p in (Path(__file__), Path(physical.__file__))}
    docs = {}
    for q, fn in ((32, "a1"), (128, "h0"), (256, "h4")):
        run = Cohort(base, q, tasks, native, tokenizer)
        rows, evidence = getattr(run, fn)()
        doc = document(q, rows, dict(evidence, root=str(run.e.root), files=run.e.files), proof, impl)
        # This tests the schema, not the user's independent admission/lock decision.
        fixed90_gate.audited(doc, parse(MANIFEST.read_bytes())["samples"],
                             {("gemma", q): (EXECUTOR, SOURCE[q], CHECKPOINT, physical.SCORER_SHA)})
        docs[q] = doc
        print(f"Audited Q{q}: {len(rows)} cases", flush=True)
    args.out.mkdir(mode=0o700)
    for q, doc in docs.items():
        path = args.out/f"gemma-full-admission-q{q}-frozen90.json"
        with path.open("xb") as stream:
            stream.write((json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode())
        print(f"{blob(path)[1]}  {path}", flush=True)


if __name__ == "__main__":
    main()
