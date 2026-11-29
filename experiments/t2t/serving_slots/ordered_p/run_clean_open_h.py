"""H0/H4 deployment for the frozen-Q8 clean-open candidate. No algorithm here.

This runner only:
* verifies the sealed same-card H Q8 L stock (case hash, registration hash,
  stack, panel, prompt, seed);
* calls ``llada_clean_open.run_case(..., arm="C")`` and
  ``llada_clean_open.audit_pair(stock, candidate, q)``;
* writes per-case candidate/audit receipts and a final ``complete.json``.

It never chooses rows, changes sampling/stopping, retries a failed sample, or
edits ``llada_clean_open.py``.

Two deployment gates exist for the formal panel:

``--stop-after-prepay``
    Halt after the first case whose candidate actually prepaid an early tail
    (``prepay_F > 0``), writing ``qualify-NN.json`` for the operator.  The
    panel is not sealed by this run.

``--resume``
    Reuse an existing output directory: every existing ``NN.json`` is
    re-verified against the sealed stock/source/registration bindings and
    skipped, so an interrupted panel continues without re-running a case.
"""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace


BASE = Path("/data1/project_data/gx-erqw-20261123")
H = BASE / "results/ordered-open32-paired-h-v1"
SAMPLES = BASE / "runtime/t2t-native-1125/prefix90/samples.json"
Q_DEFAULT = 8
CAP = 2048
# Identity of the exact orchestration source that produced a receipt.  Case rows
# written by the first runner build have no such field and are accepted as that
# build; every later row must carry the current digest.
RUNNER_SHA256 = sha256(Path(__file__).read_bytes()).hexdigest()


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def signed(path, expected=None):
    raw = Path(path).read_bytes()
    digest = sha256(raw).hexdigest()
    need(expected is None or digest == expected, f"Receipt digest mismatch: {path}")
    return json.loads(raw), digest


def jsonable(value):
    """Convert an API return value to JSON without interpreting its algorithm."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "__dict__"):
        return jsonable(vars(value))
    return repr(value)


def cost(row):
    """Accountability fields only; the algorithm stays in the user module."""
    keys = ("arm", "F", "Q", "decoder_F", "decoder_Q", "ordinary_F", "ordinary_Q",
            "OPEN_F", "OPEN_Q", "prepay_F", "prepay_Q", "prefill_F", "prefill_Q",
            "correct", "failure", "N", "max_decoder_Q", "early_OPEN_F",
            "boundary_OPEN_F", "discarded", "discarded_tail_Q", "promoted")
    return ({k: row.get(k) for k in keys}
            | {"output_len": len(row.get("output_ids") or []), "score": row.get("score")})


def qualify(index, row, stock, block, q, suite):
    """Full qualification of the real first prepay case.  No model call."""
    c, a, trace = row["candidate"], row["audit"], row["candidate"]["trace"]
    prepay = [i for i, e in enumerate(trace) if e["phase"] == "prepay"]
    first = prepay[0]
    opened = next(i for i in range(first + 1, len(trace))
                  if trace[i].get("open", {}).get("kind") == "tail")
    checks = {
        "identity_and_controls": all(c[k] == stock[k] for k in (
            "index", "seed", "dataset", "task_id", "input_sha256", "prefill_Q")),
        "stock_arm_L": stock["arm"] == "L",
        "candidate_arm_C": c["arm"] == "C",
        "prepay_observed": a["prepay_F"] > 0 and a["prepay_Q"] > 0,
        "prepay_matches_trace": (a["prepay_F"], a["prepay_Q"]) == (c["prepay_F"], c["prepay_Q"]),
        "first_prepay_is_pure_writeback": (
            bool(trace[first]["dirty_before"]) and trace[first]["dirty_paid"]
            == trace[first]["dirty_before"][:q] and not trace[first]["sampled"]
            and not trace[first]["updates"] and not trace[first]["retired"]),
        "tail_open_after_payment_is_clean": (
            trace[opened]["dirty_before"] == [] and trace[opened]["q"] == block
            and trace[opened]["rows"] == trace[opened]["sampled"] == trace[opened]["cold"]),
        "step_bill": all(e["q"] == e["lm_head_q"] == len(set(e["rows"]))
                         and e["layer_physical_q"] == e["layer_kv_writes"] == [e["q"]] * 20
                         and e["F"] == 1 and e["F_index"] == i + 1 and e["offer"] == q
                         for i, e in enumerate(trace)),
        "charged_total": (c["Q"] == sum(e["q"] for e in trace) == c["decoder_Q"]
                          and c["F"] == len(trace) == c["decoder_F"]
                          == c["prepay_F"] + c["ordinary_F"] + c["OPEN_F"]),
        "no_early_successor_discard": not c["discarded"] and not c["discarded_tail_Q"],
    }
    need(all(checks.values()), f"Qualification failed: {checks}")
    return dict(schema=f"{suite}-qualify", q=q, index=index, checks=checks,
                first_prepay_F=first + 1, first_tail_open_F=opened + 1,
                prepay_rows_paid=trace[first]["dirty_paid"],
                prepay_remaining=trace[first]["dirty_after"],
                signal_F=trace[first]["signal_F"],
                candidate=cost(c), stock=cost(stock),
                delta_Q=c["Q"] - stock["Q"], delta_F=c["F"] - stock["F"],
                audit=a, output_ids_sha256=sha256(
                    json.dumps(c["output_ids"]).encode()).hexdigest(),
                stock_output_match=c["output_ids"] == stock["output_ids"])


def verify_existing(row, i, lane, source_hash, stock_hash, reg_hash, task, q, suite):
    """A stored case is reusable only if it belongs to this module and runner."""
    need(row.get("schema") == suite and row.get("lane") == lane
         and row.get("q") == q and row.get("index") == i
         and row.get("source_sha256") == source_hash
         and row.get("runner_sha256", RUNNER_SHA256) == RUNNER_SHA256
         and row.get("stock_sha256") == stock_hash
         and row.get("stock_registration_sha256") == reg_hash
         and row.get("seed") == task["seed"] and "audit" in row
         and row.get("candidate", {}).get("arm") == "C"
         and row.get("prompt_sha256") == row.get("candidate", {}).get("input_sha256"),
         f"Existing receipt does not belong to this run: {i}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--lane", choices=("H0", "H4"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--q", type=int, default=Q_DEFAULT, choices=(4, 8, 16))
    parser.add_argument("--expect-source-sha256", required=True)
    parser.add_argument("--stop-after-prepay", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    from bdlm_serving.methods.t2t.budget_family import Law
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from experiments.t2t.serving_slots import shared_llada_worker as worker
    from experiments.t2t.serving_slots.llada_fixed_family_eval import CAP as FRAME_CAP
    from experiments.t2t.serving_slots.ordered_p import llada_clean_open as clean
    from experiments.t2t.serving_slots.ordered_p.llada_open32 import B
    from experiments.t2t.serving_slots.ordered_p.llada_open32_run import (
        SAMPLES_SHA, stack_identity, write,
    )

    law = Law(1, 8)
    q, suite = args.q, f"llada-clean-open-q{args.q}-v1"
    need(FRAME_CAP == CAP, "Frozen cap mismatch")
    source_hash = sha256(Path(clean.__file__).read_bytes()).hexdigest()
    need(source_hash == args.expect_source_sha256,
         f"Unexpected clean-open module: {source_hash}")
    tasks = load_tasks(SAMPLES)
    need(len(tasks) == 90 and all(t["index"] == i for i, t in enumerate(tasks)),
         "Invalid frozen90 order")
    _, samples_hash = signed(SAMPLES, SAMPLES_SHA)

    root = H / args.lane / f"q{q}"
    seal, seal_hash = signed(root / "complete.json")
    reg, reg_hash = signed(root / "registration.json", seal["registration_sha256"])
    need(reg["stack"]["gpu"] == os.environ.get("CUDA_VISIBLE_DEVICES")
         and reg["stack"]["q"] == q and reg["stack"]["p"] == [law.num, law.den]
         and reg["cap"] == CAP and reg["samples_sha256"] == samples_hash,
         "Sealed H Q8 registration/stack mismatch")
    need(reg["indices"] == list(range(0 if args.lane == "H0" else 1, 90, 2)),
         "Sealed H panel mismatch")

    # Idempotent restart is decided before any model/GPU work: a sealed panel
    # exits without loading 30 GiB of weights just to print its case count.
    if args.out.exists():
        need(args.resume, "Output directory exists; pass --resume to continue it")
    else:
        need(not args.resume, "Nothing to resume")
        args.out.mkdir(parents=True)
    if (args.out / "complete.json").exists():
        done, _ = signed(args.out / "complete.json")
        need(done.get("source_sha256") == source_hash, "Complete seal has another source")
        print(json.dumps(dict(already_complete=True, cases=len(done["cases"]))), flush=True)
        return

    handle = worker.load(args.checkpoint)
    need(stack_identity(handle, SimpleNamespace(q=q), law) == reg["stack"],
         "Current stack is not the sealed same-card stack")

    receipts = {}
    for i in reg["indices"]:
        name = f"{i:02d}-L.json"
        stock, stock_hash = signed(root / name, seal["cases"][name])
        task = tasks[i]
        need(stock["registration_sha256"] == reg_hash and stock["arm"] == "L"
             and all(stock[k] == task[k] for k in ("index", "seed", "task_id", "dataset")),
             f"Stock L identity/registration mismatch: {i}")

        dst = args.out / f"{i:02d}.json"
        if dst.exists():
            row = json.loads(dst.read_bytes())
            verify_existing(row, i, args.lane, source_hash, stock_hash, reg_hash, task, q, suite)
            receipts[dst.name] = sha256(dst.read_bytes()).hexdigest()
            print(json.dumps(dict(index=i, skipped=True)), flush=True)
            continue

        native = json.loads((worker.reference_root() / f"{i:02d}-native32.json").read_bytes())
        prompt, how = worker.canonical_prompt(handle["tok"], task, native["prompt_ids"])
        need(sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
             == stock["input_sha256"], f"Stock L prompt mismatch: {i}")

        candidate = jsonable(clean.run_case(handle, task, prompt, CAP, q, law, arm="C"))
        audit = jsonable(clean.audit_pair(stock, candidate, q))
        need(audit is not False and not (isinstance(audit, dict) and audit.get("ok") is False),
             f"Clean-open audit failed: {i}: {audit}")
        row = dict(schema=suite, source_sha256=source_hash, runner_sha256=RUNNER_SHA256,
                   lane=args.lane, q=q,
                   index=i, stock_sha256=stock_hash, stock_registration_sha256=reg_hash,
                   prompt_sha256=stock["input_sha256"], seed=task["seed"],
                   prompt_source=how, candidate=candidate, audit=audit)
        write(dst, row)
        receipts[dst.name] = sha256(dst.read_bytes()).hexdigest()
        print(json.dumps(dict(index=i, written=True, prepay_F=candidate["prepay_F"],
                              prepay_Q=candidate["prepay_Q"], F=candidate["F"],
                              Q=candidate["Q"], correct=candidate["correct"])), flush=True)

        if args.stop_after_prepay and candidate["prepay_F"] > 0:
            record = qualify(i, row, stock, B, q, suite) | dict(case=dst.name,
                                                   case_sha256=receipts[dst.name],
                                                   source_sha256=source_hash,
                                                   stock_sha256=stock_hash,
                                                   stock_registration_sha256=reg_hash,
                                                   done=sorted(receipts))
            gate = args.out / f"qualify-{i:02d}.json"
            write(gate, record)
            print(json.dumps(dict(index=i, qualified=True,
                                  qualify_sha256=sha256(gate.read_bytes()).hexdigest())),
                  flush=True)
            return

    need(len(receipts) == len(reg["indices"]),
         f"Panel incomplete: {len(receipts)}/{len(reg['indices'])}")
    write(args.out / "complete.json", dict(
        schema=suite, lane=args.lane, q=q, source_sha256=source_hash,
        runner_sha256=RUNNER_SHA256,
        sample_sha256=samples_hash, stock_registration_sha256=reg_hash,
        stock_seal_sha256=seal_hash, cases=receipts,
    ))
    print(json.dumps(dict(complete=True, cases=len(receipts))), flush=True)


if __name__ == "__main__":
    main()
