#!/usr/bin/env python3
"""Stage-only audit of LLaDA 2.1 Q4 strict 6+84 fixed90 tapes.

Reads the two existing strict sources on n164:

  six         llada21-live-strict-fixed90-q4-a3-v1-six/attempt-...-a3
  complement  llada21-live-strict-fixed90-q4-a3-v1-comp/attempt-...-a3

Derived from the sealed Q8 auditor. The only deltas are: offer/width 4, the A3
board UUID, per-arm runner and bundle manifests, no bridge `pair.json` (the Q4
arms carry a receiver `pipeline.exit` instead), and the native reference is
read from the pinned bundle rather than from a `bundle/` link inside the
attempt directory.

It does not load a model, does not rerun inference, and does not copy raw
tapes. It verifies the registered 6+84 split, producer seals, per-tick
writeback/billing, all 20 layer Q slots, output token IDs, N, official score,
task seed and native prompt.

The staging result is deliberately conservative:

  * original30 is emitted only when all 30 original cases are sealed/audited.
  * new60 is emitted only when all 60 new cases are sealed/audited.
  * frozen90 is emitted only when both sources are complete, released and all
    90 cases pass. A partial source never returns a successful 90.

No three-arm, full-block, admission or Gibbs half-acceptance comparison is
performed here.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean


B = 32
Q = 4
LAYERS = 20
CAP = 2048
SIX_IDS = (7, 13, 25, 33, 55, 71)
COMPLEMENT_IDS = tuple(i for i in range(90) if i not in SIX_IDS)
OFFER = 4
# Per-arm pins. Each arm differs from the sealed Q4 full-block bundle in exactly
# fixed90.py and transport.py; every other manifest line is identical.
SOURCE_SIX = "8beff49dea94fdeae11b86f90e548bbb76cfc3e3f126678fefe0be6798bcb831"
SOURCE_COMP = "57594f9589fe6155fd0f3aa0e565ab8cecc06b58333f919745e506250638c85e"
RUNNER_SIX = "77f400074e9e67656c1b45a0edc0a30b378b9605fd9f5a1a80511b08851c1d95"
RUNNER_COMP = "e17757e9ec9280a9eec72e264eb4bfcd53ef1398f2d3d72936b42684cd2467d8"
SOURCE = SOURCE_SIX
RUNNER = RUNNER_SIX
CHECKPOINT = "d4b48682fb49b315db221a96e288fb01ea20499f6aa4e4ef705ec9a2b328a918"
SCORER = "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692"
SAMPLES = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
UUID = "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c"

DEFAULT_SIX = Path(
    "/data1/project_data/gx-erqw-20261123/results/"
    "llada21-live-strict-fixed90-q4-a3-v1-six/"
    "attempt-20261128T195005Z-a3"
)
DEFAULT_COMPLEMENT = Path(
    "/data1/project_data/gx-erqw-20261123/results/"
    "llada21-live-strict-fixed90-q4-a3-v1-comp/"
    "attempt-20261128T195302Z-a3"
)
DEFAULT_CHECKPOINT = Path("/data0/ysy/models/LLaDA2.1-mini")

IDENTITY = ("index", "task_id", "dataset", "seed", "offer", "prompt_sha256",
            "ref_sha256", "checkpoint", "scorer", "samples_sha256", "uuid",
            "prefill", "source_sha256")


def check(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def digest(value) -> str:
    return sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()


def file_sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def read_ndjson(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # A staging read may catch the final in-progress line.
            continue
    return rows


def source_state(root: Path, expected_ids: tuple[int, ...], bundle: Path) -> dict:
    worker_path = root / "worker.ndjson"
    check(worker_path.is_file(), f"missing worker ledger: {root}")
    worker = read_ndjson(worker_path)
    registered = [r for r in worker if r.get("transport") == "registered"]
    check(len(registered) == 1, f"multiple/no registrations: {root}")
    reg = registered[0]
    check(tuple(reg["indices"]) == tuple(expected_ids),
          f"registered index set differs: {root}")
    check(reg.get("offer") == OFFER and reg.get("mode") == "run"
          and reg.get("arm") == "strict", f"wrong strict registration: {root}")
    check(reg.get("runner_sha256") == RUNNER, f"wrong runner: {root}")
    check(reg.get("bundle_sha256") == SOURCE, f"wrong bundle: {root}")

    workers = [r for r in worker if r.get("kind") == "worker"]
    if workers:
        check(workers[0].get("uuid") == UUID, f"wrong worker board: {root}")
    ckpt = [r for r in worker if r.get("transport") == "checkpoint_verified"]
    check(len(ckpt) == 1 and ckpt[0].get("fingerprint") == CHECKPOINT
          and ckpt[0].get("scorer") == SCORER,
          f"checkpoint/scorer drift: {root}")

    sealed = [r for r in worker if r.get("kind") == "sealed"]
    sealed_ids = [r["index"] for r in sealed]
    check(len(sealed_ids) == len(set(sealed_ids)), f"duplicate sealed cases: {root}")
    check(set(sealed_ids) <= set(expected_ids), f"sealed outside scope: {root}")
    errors = [r for r in worker if r.get("kind") == "case_error"]
    check(not errors, f"case errors in {root}: {errors[:2]}")
    transport_sealed = {
        r["name"] for r in worker
        if r.get("kind") == "transport_sealed" and r.get("name", "").startswith("cases/")
    }
    check(transport_sealed == {f"cases/{i:02}.json" for i in sealed_ids},
          f"transport seal set differs: {root}")

    # The Q4 arms stream through the pinned receiver and carry an explicit
    # pipeline.exit; there is no bridge pair.json. Honour it when a source does
    # have one, otherwise require the released exit instead.
    pair_path = root / "pair.json"
    pair = read_json(pair_path) if pair_path.is_file() else None
    if pair is not None:
        check(set(pair) == {str(i) for i in expected_ids},
              f"pair.json registered set differs: {root}")

    complete_path = root / "complete.json"
    complete = read_json(complete_path) if complete_path.is_file() else None
    if complete is not None:
        expected_names = {f"{i:02}.json" for i in expected_ids}
        check(complete.get("completed") == len(expected_ids)
              and set(complete.get("case_sha256", {})) == expected_names
              and complete.get("source_sha256") == SOURCE,
              f"invalid complete seal: {root}")

    exit_path = root / "pipeline.exit"
    pipeline = exit_path.read_text().split() if exit_path.is_file() else None
    if pipeline is not None:
        check(len(pipeline) >= 2 and all(x == "0" for x in pipeline),
              f"non-zero launcher exit: {root}")
    last = worker[-1] if worker else None
    worker_complete = (last == dict(kind="complete", count=len(expected_ids)))
    release = ("launcher_exit" if pipeline is not None else
               "worker_complete" if worker_complete else "unreleased")
    return dict(
        root=str(root),
        registered_indices=list(expected_ids),
        registered_exact=True,
        sealed_indices=sorted(sealed_ids),
        sealed_set_complete=set(sealed_ids) == set(expected_ids),
        complete=complete is not None and complete.get("completed") == len(expected_ids),
        complete_sha256=(file_sha(complete_path) if complete is not None else None),
        complete_case_sha256=(complete or {}).get("case_sha256", {}),
        pair=pair,
        pair_count=len(pair) if pair is not None else 0,
        release=release,
        launcher_exit_missing=pipeline is None,
        pipeline_exit=pipeline,
        worker_complete=worker_complete,
        worker_sha256=file_sha(worker_path),
        runner_sha256=reg.get("runner_sha256"),
        bundle_sha256=reg.get("bundle_sha256"),
        source_sha256=SOURCE,
        checkpoint=ckpt[0]["fingerprint"],
        scorer=ckpt[0]["scorer"],
        samples_sha256=SAMPLES,
        uuid=UUID,
        errors=[],
    )


def canonical_prompt(tok, task: dict, reference_ids: list[int]) -> list[int]:
    text = tok.apply_chat_template(
        [{"role": "user", "content": task["prompt"]}],
        tokenize=False, add_generation_prompt=True,
    )
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0].tolist()
    check(ids == list(reference_ids), f"native prompt drift: {task['index']}")
    return ids


def audit_case(root: Path, ix: int, task: dict, pair_row: dict, state: dict,
               tok, mask: int, eos: int, special: set[int], score,
               bundle: Path) -> dict:
    case_path = root / "cases" / f"{ix:02}.json"
    raw_path = root / f"case-{ix:02}.ndjson"
    check(case_path.is_file() and raw_path.is_file(), f"missing case/raw: {ix}")
    case_sha = file_sha(case_path)
    row = read_json(case_path)
    name = f"{ix:02}.json"
    if state["complete"]:
        check(state["complete_case_sha256"].get(name) == case_sha,
              f"case seal differs from complete: {ix}")
    sealed = next((r for r in read_ndjson(root / "worker.ndjson")
                   if r.get("kind") == "sealed" and r.get("index") == ix), None)
    check(sealed is not None, f"no sealed worker event: {ix}")
    check((sealed["N"], sealed["F"], sealed["Q"], sealed["correct"])
          == (row["N"], row["F"], row["Q"], row["correct"]),
          f"worker sealed summary differs: {ix}")
    transport_name = f"cases/{name}"
    check(any(r.get("kind") == "transport_sealed" and r.get("name") == transport_name
              for r in read_ndjson(root / "worker.ndjson")),
          f"no transport seal: {ix}")

    for key, expected in (
        ("index", ix), ("task_id", task["task_id"]), ("dataset", task["dataset"]),
        ("seed", task["seed"]), ("offer", OFFER), ("mode", "strict"),
        ("status", "complete"), ("source_sha256", SOURCE),
        ("samples_sha256", SAMPLES), ("checkpoint", CHECKPOINT),
        ("scorer", SCORER), ("uuid", UUID),
    ):
        check(row.get(key) == expected, f"case {ix} {key} mismatch")
    check(row.get("end_reason") in ("eos", "cap"), f"case {ix} terminal")
    check(row["F"] == row["decoder_F"] and row["Q"] == row["decoder_Q"],
          f"case {ix} decoder bill")
    check(row["bills"]["F"] == row["F"] and row["bills"]["Q"] == row["Q"]
          and row["bills"]["encoder_F"] == 0 and row["bills"]["encoder_Q"] == 0,
          f"case {ix} bills")
    check(row["prefill"]["decoder_f"] == 1
          and row["prefill"]["encoder_f"] == row["prefill"]["encoder_q"] == 0,
          f"case {ix} prefill bill")
    if pair_row is not None:
        for key in IDENTITY:
            check(pair_row[key] == row[key], f"case {ix} pair {key} mismatch")

    ref_path = bundle / "reference" / f"{ix:02}-native32.json"
    check(ref_path.is_file(), f"missing native reference: {ix}")
    ref = read_json(ref_path)
    check(row["ref_sha256"] == file_sha(ref_path), f"native ref digest: {ix}")
    for key, expected in (
        ("index", ix), ("task_id", task["task_id"]), ("dataset", task["dataset"]),
        ("seed", task["seed"]), ("generation_cap", CAP), ("status", "success"),
    ):
        check(ref.get(key) == expected, f"native {ix} {key} mismatch")
    prompt = canonical_prompt(tok, task, ref["prompt_ids"])
    check(row["prompt_sha256"] == digest(prompt), f"prompt digest: {ix}")
    check(row["prefill"]["decoder_q"] == len(prompt), f"prefill width: {ix}")

    raw = raw_path.read_bytes()
    check(row["raw_sha256"] == sha256(raw).hexdigest(), f"raw digest: {ix}")
    tape = [json.loads(line) for line in raw.splitlines() if line.strip()]
    debt, written, totals, widths, phases = set(), {}, Counter(), Counter(), Counter()
    peak = 0
    for tick, rec in enumerate(tape):
        e = rec["event"]
        rows = set(e["rows"])
        new = set(e.get("admission_rows") or [])
        writes = {int(p): v for p, v in rec["written"].items()}
        q = len(rows)
        check(e["tick"] == tick and e["response_mode"] == "strict",
              f"case {ix} tick/mode {tick}")
        check(e["rows"] == sorted(rows) and q == e["physical_q"] == e["decoder_Q"]
              == e["history_Q"], f"case {ix} physical width {tick}")
        check(e["layer_physical_q"] == [q] * LAYERS,
              f"case {ix} layer Q {tick}")
        check(e["decoder_F"] == 1 and e["encoder_F"] == e["encoder_Q"] == 0,
              f"case {ix} encoder bill {tick}")
        check(e["nominal_offer"] == e["offer"] == OFFER and q <= OFFER,
              f"case {ix} offer/width {tick}")
        check(not new and e.get("admission_start") is None
              and e.get("over_offer_Q") == 0,
              f"case {ix} admission in strict {tick}")
        check(e.get("generation_F", 1) == 1
              and e.get("physical_generation_Q", q) == q,
              f"case {ix} generation bill {tick}")
        check(set(e["dirty_before"]) == debt,
              f"case {ix} dirty-before {tick}")
        check(set(e["dirty"]) == rows & debt,
              f"case {ix} paid writeback {tick}")
        sampled = set(e["sampled"])
        check(sampled <= rows, f"case {ix} sample subset {tick}")
        if e["phase"] == "drain":
            check(not sampled, f"case {ix} drain sampled {tick}")
        else:
            check(e["phase"] == "sample" and sampled,
                  f"case {ix} sample phase {tick}")
        check(not (debt - rows and sampled),
              f"case {ix} sampled with unpaid debt {tick}")
        check(writes.keys() == set(e["written_absolute"]) <= sampled,
              f"case {ix} written set {tick}")
        if e.get("proposals"):
            check(len(e["proposals"]) == len(e["sampled"]),
                  f"case {ix} proposal width {tick}")
            by_pos = dict(zip(e["sampled"], e["proposals"], strict=True))
            for pos, token in writes.items():
                check(by_pos[pos][1] == token,
                      f"case {ix} written token {tick}/{pos}")
        debt = (debt - rows) | set(writes)
        check(set(e["dirty_after"]) == debt,
              f"case {ix} dirty-after {tick}")
        written.update(writes)
        totals.update(F=1, Q=q, encoder_F=0, encoder_Q=0,
                      paid_rows=len(e["dirty"]), written_rows=len(writes))
        widths[str(q)] += 1
        phases[e["phase"]] += 1
        peak = max(peak, q)
    check(not debt, f"case {ix} terminal debt")
    check(totals == row["bills"] and widths == row["widths"] and phases == row["phases"],
          f"case {ix} bill/width/phase mismatch")
    start = row["prefill"]["decoder_q"]
    output = [written[p] for p in range(start, start + row["output_ids"])]
    check(len(output) == row["output_ids"]
          and digest(output) == row["ids_sha"], f"case {ix} output IDs")
    check(mask not in output, f"case {ix} delivered MASK")
    check(eos not in output[:-1], f"case {ix} early EOS")
    if row["end_reason"] == "eos":
        check(output[-1] == eos, f"case {ix} EOS terminal")
    else:
        check(len(output) == CAP, f"case {ix} cap terminal")
    n = sum(t not in special for t in output)
    check(n == row["N"], f"case {ix} N")
    official = score(tok.decode(output, skip_special_tokens=True), task)
    check(official["correct"] is row["correct"], f"case {ix} official score")
    official = {k: v for k, v in official.items() if k != "stderr"}
    return dict(
        index=ix, task_id=task["task_id"], dataset=task["dataset"],
        seed=task["seed"], offer=OFFER, mode="strict",
        N=row["N"], F=row["F"], Q=row["Q"], decoder_F=row["decoder_F"],
        decoder_Q=row["decoder_Q"], correct=row["correct"],
        terminal=row["end_reason"], output_ids=row["output_ids"],
        peak=peak,
        TPF=row["N"] / row["F"] if row["F"] else None,
        prompt_sha256=row["prompt_sha256"], ref_sha256=row["ref_sha256"],
        ids_sha=row["ids_sha"], raw_sha256=row["raw_sha256"],
        case_sha256=case_sha, source_sha256=SOURCE,
        checkpoint=CHECKPOINT, scorer=SCORER, samples_sha256=SAMPLES, uuid=UUID,
        bills=row["bills"], widths=row["widths"], phases=row["phases"],
        official=official, official_rescore_verified=True,
        native_prompt_verified=True,
        worker_sealed=True,
        global_complete=state["complete"],
        producer_seal="case+raw+worker" if state["complete"] else "worker",
    )


def aggregate(rows: list[dict]) -> dict:
    n = sum(r["N"] for r in rows)
    q = sum(r["Q"] for r in rows)
    return dict(
        n=len(rows), correct=sum(bool(r["correct"]) for r in rows),
        N=n, F=sum(r["F"] for r in rows), Q=q,
        decoder_F=sum(r["decoder_F"] for r in rows),
        decoder_Q=sum(r["decoder_Q"] for r in rows),
        encoder_F=0, encoder_Q=0,
        macro_TPF=mean(r["N"] / r["F"] for r in rows),
        token_efficiency=n / q if q else None,
        peak=max(r["peak"] for r in rows) if rows else 0,
        terminals=dict(Counter(r["terminal"] for r in rows)),
    )


def prepare_runtime(bundle: Path, checkpoint: Path):
    sys.path.insert(0, str(bundle / "src"))
    sys.path.insert(0, str(bundle / "helpers"))
    from transformers import AutoTokenizer
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from bdlm_serving.evaluation.scoring import score

    tasks = load_tasks(bundle / "samples.json")
    check([t["index"] for t in tasks] == list(range(90)), "task order")
    tok = AutoTokenizer.from_pretrained(
        str(checkpoint), trust_remote_code=True, local_files_only=True)
    mask = tok.convert_tokens_to_ids("<|mask|>")
    eos = tok.eos_token_id
    check(type(mask) is int and mask >= 0 and type(eos) is int and eos >= 0,
          "tokenizer mask/eos")
    special = set(tok.all_special_ids) | {mask, eos}
    return tasks, tok, mask, eos, special, score


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--six-root", type=Path, default=DEFAULT_SIX)
    parser.add_argument("--complement-root", type=Path, default=DEFAULT_COMPLEMENT)
    parser.add_argument("--six-bundle", type=Path,
                        default=Path("/data1/project_data/gx-erqw-20261123/results/"
                                     "llada21-live-strict-fixed90-q4-a3-v1-six/"
                                     "stage/bundle_six"))
    parser.add_argument("--comp-bundle", type=Path,
                        default=Path("/data1/project_data/gx-erqw-20261123/results/"
                                     "llada21-live-strict-fixed90-q4-a3-v1-comp/"
                                     "stage/bundle_comp"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    global SOURCE, RUNNER
    bundles = dict(six=args.six_bundle.resolve(), complement=args.comp_bundle.resolve())
    pins = dict(six=(SOURCE_SIX, RUNNER_SIX), complement=(SOURCE_COMP, RUNNER_COMP))
    for name, bundle in bundles.items():
        check((bundle / "bundle.sha256").is_file(), f"missing bundle.sha256: {name}")
        check((bundle / "samples.json").is_file(), f"missing samples.json: {name}")
        check((bundle / "reference").is_dir(), f"missing native reference dir: {name}")
        check(file_sha(bundle / "bundle.sha256") == pins[name][0],
              f"bundle manifest drift: {name}")
        check(file_sha(bundle / "fixed90.py") == pins[name][1],
              f"runner drift: {name}")
    # Both arms carry the same src/helpers/samples/reference; audit against the
    # six bundle for the shared runtime and use each arm's own bundle for refs.
    tasks, tok, mask, eos, special, score = prepare_runtime(
        bundles["six"], args.checkpoint)

    SOURCE, RUNNER = pins["six"]
    six = source_state(args.six_root, SIX_IDS, bundles["six"])
    SOURCE, RUNNER = pins["complement"]
    comp = source_state(args.complement_root, COMPLEMENT_IDS, bundles["complement"])
    union = set(six["registered_indices"]) | set(comp["registered_indices"])
    exact = (set(six["registered_indices"]).isdisjoint(comp["registered_indices"])
             and union == set(range(90)))
    check(exact, "registered 6+84 split is not exact")

    audited: dict[int, dict] = {}
    errors: list[dict] = []
    for name, root, state, ids in (
        ("six", args.six_root, six, SIX_IDS),
        ("complement", args.complement_root, comp, COMPLEMENT_IDS),
    ):
        SOURCE, RUNNER = pins[name]
        for ix in state["sealed_indices"]:
            try:
                audited[ix] = audit_case(
                    root, ix, tasks[ix],
                    (state["pair"] or {}).get(str(ix)), state,
                    tok, mask, eos, special, score, bundles[name],
                )
            except ValueError as exc:
                errors.append(dict(source=name, index=ix, error=str(exc)))
    check(not errors, f"sealed case audit failed: {errors[:3]}")

    have30 = all(i in audited for i in range(30))
    have60 = all(i in audited for i in range(30, 90))
    have90 = have30 and have60
    complete30 = have30 and six["complete"] and six["release"] != "unreleased"
    six_release = six["release"] != "unreleased"
    comp_release = comp["release"] != "unreleased"
    complete90 = (have90 and six["complete"] and comp["complete"]
                  and six_release and comp_release)

    if complete90:
        status = "complete90"
        cases = {str(i): audited[i] for i in range(90)}
    elif complete30:
        status = "partial30"
        cases = {str(i): audited[i] for i in range(30)}
    else:
        status = "incomplete"
        cases = {}

    aggregates = {}
    if complete30 or complete90:
        aggregates["original30"] = aggregate([audited[i] for i in range(30)])
    else:
        aggregates["original30"] = None
    if complete90:
        aggregates["new60"] = aggregate([audited[i] for i in range(30, 90)])
    else:
        aggregates["new60"] = None
    if complete90:
        aggregates["frozen90"] = aggregate([audited[i] for i in range(90)])
    else:
        aggregates["frozen90"] = None

    available = {}
    for label, ids in (("original30", range(0, 30)),
                       ("new60", range(30, 90)), ("frozen90", range(90))):
        rows = [audited[i] for i in ids if i in audited]
        available[label] = dict(
            audited=len(rows), expected=len(list(ids)),
            N=sum(r["N"] for r in rows), F=sum(r["F"] for r in rows),
            Q=sum(r["Q"] for r in rows), correct=sum(bool(r["correct"]) for r in rows),
            complete=(len(rows) == len(list(ids))),
        )

    result = dict(
        schema="llada-strict-fixed90-stage-v1",
        status=status,
        complete30=complete30,
        complete90=complete90,
        registered=dict(
            exact=exact, six=list(SIX_IDS), complement=list(COMPLEMENT_IDS),
            union=sorted(union), six_count=len(SIX_IDS),
            complement_count=len(COMPLEMENT_IDS),
        ),
        sources=dict(
            six={k: v for k, v in six.items() if k != "pair"},
            complement={k: v for k, v in comp.items() if k != "pair"},
            bundle=dict(
                path={k: str(v) for k, v in bundles.items()},
                manifest_sha256=dict(six=SOURCE_SIX, complement=SOURCE_COMP),
                runner_sha256=dict(six=RUNNER_SIX, complement=RUNNER_COMP),
                checkpoint=CHECKPOINT,
                scorer=SCORER,
                samples_sha256=SAMPLES,
                uuid=UUID,
                reference_dir=str(bundles["six"] / "reference"),
            ),
        ),
        audited_available=sorted(audited),
        errors=errors,
        cases=cases,
        aggregates=aggregates,
        available=available,
        missing=dict(
            original30=[i for i in range(30) if i not in audited],
            new60=[i for i in range(30, 90) if i not in audited],
            frozen90=[i for i in range(90) if i not in audited],
        ),
        notes=[
            "Strict-only audit; no full-block/admission/half-acceptance comparison.",
            "Per-tick layer_physical_q must equal [q]*20; encoder_F/encoder_Q are zero.",
            "Native prompt is independently checked against reference/<i>-native32.json.",
            "A partial source never emits a successful frozen90 aggregate.",
            "Launcher exit may be absent; final worker complete + case seals are accepted and marked.",
        ],
    )
    text = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
