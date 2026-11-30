"""A800 A0-A3 real paid-EOS Q4 gate: same-card S vs paid_eos, full generation.

S arm:      ``llada_fixed_request.open_request(model, prompt, offer, cap, mask, eos)``
treatment:  ``llada_fixed_eos.open_eos_request(model, prompt, offer, cap, mask, eos)``

Both arms run the real model on the same pinned card for the same frozen90
index and seed.  This module never holds a GPU: the launcher checks idleness and
the per-card locks, runs the probe, and releases.  Large traces are emitted as
JSONL to the n164 archive by the relay; nothing large is written locally.

Gate checks per case:
  * real projections/samplings/updates are identical before the early-stop
    signal, and the signal forward's physical projection/sampling match;
  * settlement forwards are phase ``paid_eos``, sample nothing and write only
    KV rows (``sampled == []``, ``updates == []``);
  * physical layer rows equal the paid width on every forward;
  * final Q is the real settled q, and ``F == eos_signal_F + eos_settle_F``;
  * output ends at the first EOS; ``eos_stop`` matches an absolute or relative
    end convention;
  * deterministic replay of the same A800 S trace through
    ``llada_eos_frontier.opportunity`` predicts the treatment bill exactly.
"""
from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

B, CAP = 32, 2048
MASK, EOS = 156895, 156892
P = [1, 8]
OFFER = 4
GATE_INDICES = (0, 1, 30, 31)
PROTOCOL = "llada-paid-eos-a-q4-gate-v1"
PAID_PHASE = "paid_eos"
LAYERS = 20
FIXED_EOS_SHA = "ba7565fc03eeb96090ddd5ebc61d87ea40d2adee5dca65cdf54cc893191ff08e"
FRONTIER_SHA = "3b6ca8f67db6c4cefd6b7b34014d30063b47e27770c04d8b1086fc2151d6c966"

PHYS = ("F_index", "q", "rows", "sampled", "updates", "layer_physical_q",
        "layer_kv_writes", "lm_head_q", "visible_kv", "masked_kv", "cold",
        "head_rows", "tail_rows", "prefix", "head_start")
DECISION = PHYS + ("phase", "dirty_before", "dirty_paid", "dirty_after",
                   "retired", "promoted", "discarded_debt")
EOS_REPORT_KEYS = ("trace", "output_ids", "F", "Q", "eos_signal_F",
                   "eos_settle_F", "eos_settle_Q", "eos_stop")


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def sha256_file(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _canon(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sig(event, fields):
    return _canon({k: event.get(k) for k in fields})


def _load_frontier():
    try:
        from . import llada_eos_frontier as frontier
        return frontier
    except Exception:
        pass
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "experiments").is_dir():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            break
    import importlib
    return importlib.import_module(
        "experiments.t2t.serving_slots.ordered_p.llada_eos_frontier")


def paid_phase(event):
    """Return the field that marks a settlement forward as paid_eos, or None."""
    for key in ("phase", "stage", "eos_stage"):
        if event.get(key) == PAID_PHASE:
            return key
    return None


def _bill(trace):
    return len(trace), sum(event["q"] for event in trace)


def check_pair(s_report, e_report, *, origin, offer, cap=CAP, eos=EOS, mask=MASK,
               frontier=None):
    """Fail-closed cross-check of one same-card S/paid_EOS pair."""
    require(isinstance(s_report, dict) and isinstance(e_report, dict), "reports must be dicts")
    missing = [k for k in EOS_REPORT_KEYS if k not in e_report]
    require(not missing, "paid_eos report missing keys: %r" % (missing,))
    st, et = s_report["trace"], e_report["trace"]
    sf, sq = _bill(st)
    ef, eq = _bill(et)
    require(s_report["F"] == sf and s_report["Q"] == sq, "S report bill != trace")
    require(e_report["F"] == ef and e_report["Q"] == eq, "paid_eos report bill != trace")

    signal = e_report["eos_signal_F"]
    require(signal is not None,
            "paid_eos reported no early-stop opportunity (eos_signal_F is None)")
    require(type(signal) is int and 1 <= signal <= sf and signal <= ef,
            "eos_signal_F out of range: %r" % (signal,))

    # Strictly before the signal both arms must be the same real forward.
    for i in range(signal - 1):
        require(_sig(st[i], DECISION) == _sig(et[i], DECISION),
                "pre-signal decision drift at F=%d" % (i + 1))
    # The signal forward itself must project/sample/update identically.
    require(_sig(st[signal - 1], PHYS) == _sig(et[signal - 1], PHYS),
            "signal-forward projection/sampling/update drift at F=%d" % signal)

    settle = [event for event in et if event["F_index"] > signal]
    phases = {}
    for j, event in enumerate(settle):
        require(event["F_index"] == signal + 1 + j, "non-sequential settlement F")
        where = paid_phase(event)
        require(where is not None,
                "settlement F=%d is not phase paid_eos (phase=%r)"
                % (event["F_index"], event.get("phase")))
        phases[where] = phases.get(where, 0) + 1
        require(event.get("sampled") == [], "sampling during settlement F=%d" % event["F_index"])
        require(event.get("updates") == [], "token update during settlement F=%d" % event["F_index"])
        q = event["q"]
        require(q == len(event["rows"]) and q > 0,
                "settlement width != rows at F=%d" % event["F_index"])
        require(event.get("layer_physical_q") == [q] * LAYERS
                and event.get("layer_kv_writes") == [q] * LAYERS,
                "settlement physical layer rows != paid width at F=%d" % event["F_index"])

    require(e_report["eos_settle_F"] == len(settle),
            "eos_settle_F %r != settlement forwards %d"
            % (e_report["eos_settle_F"], len(settle)))
    require(e_report["eos_settle_Q"] == sum(event["q"] for event in settle),
            "eos_settle_Q %r != settlement q %d"
            % (e_report["eos_settle_Q"], sum(event["q"] for event in settle)))
    require(ef == signal + len(settle),
            "F %d != eos_signal_F %d + eos_settle_F %d" % (ef, signal, len(settle)))
    if "ordinary_Q" in e_report:
        require(e_report["Q"] == e_report["ordinary_Q"] + e_report.get("joint_Q", 0)
                + e_report["eos_settle_Q"], "Q != ordinary_Q + joint_Q + eos_settle_Q")
    if "ordinary_F" in e_report:
        require(e_report["F"] == e_report["ordinary_F"] + e_report.get("joint_F", 0)
                + e_report["eos_settle_F"], "F != ordinary_F + joint_F + eos_settle_F")

    out = e_report["output_ids"]
    require(bool(out) and out[-1] == eos and eos not in out[:-1],
            "paid_eos output must include exactly one trailing EOS")
    require(out == s_report["output_ids"], "paid_eos output differs from the same-card S output")

    stop = e_report["eos_stop"]
    if stop == origin + len(out):
        convention = "absolute"
        absolute = stop
    elif stop == len(out):
        convention = "relative"
        absolute = origin + stop
    else:
        raise RuntimeError("eos_stop %r matches neither origin+len(out)=%r nor len(out)=%r"
                           % (stop, origin + len(out), len(out)))

    front = frontier or _load_frontier()
    c = {
        "index": s_report.get("index"), "task_id": s_report.get("task_id"),
        "seed": s_report.get("seed"), "origin": origin,
        "output_ids": s_report["output_ids"], "trace": st,
        "F": s_report["F"], "Q": s_report["Q"], "N": s_report.get("N"),
        "correct": s_report.get("correct"), "failure": s_report.get("failure"),
        "cap": cap,
    }
    replay = front.opportunity(c, eos=eos, mask=mask, offer=offer)
    require(replay["triggered"], "deterministic replay did not trigger on the S trace")
    require(replay["signal_F"] == signal,
            "replay signal_F %r != treatment eos_signal_F %r"
            % (replay["signal_F"], signal))
    require(replay["pay_F"] == e_report["eos_settle_F"],
            "replay pay_F %r != eos_settle_F %r"
            % (replay["pay_F"], e_report["eos_settle_F"]))
    require(replay["pay_Q"] == e_report["eos_settle_Q"],
            "replay pay_Q %r != eos_settle_Q %r"
            % (replay["pay_Q"], e_report["eos_settle_Q"]))
    require(replay["stop"] == absolute,
            "replay stop %r != eos_stop %r" % (replay["stop"], absolute))
    require(replay["F"] == e_report["F"] and replay["Q"] == e_report["Q"],
            "replay bill %r/%r != paid_eos bill %r/%r"
            % (replay["F"], replay["Q"], e_report["F"], e_report["Q"]))
    require(replay["ids"] == out, "replay ids != paid_eos output_ids")

    return {
        "prefix_forwards": signal - 1,
        "signal_F": signal,
        "settle_F": len(settle),
        "settle_Q": sum(event["q"] for event in settle),
        "paid_phase_fields": phases,
        "eos_stop_convention": convention,
        "output_sha256": digest(out),
        "s_trace_sha256": digest(st),
        "eos_trace_sha256": digest(et),
        "replay": {"F": replay["F"], "Q": replay["Q"], "signal_F": replay["signal_F"],
                   "pay_F": replay["pay_F"], "pay_Q": replay["pay_Q"],
                   "stop": replay["stop"]},
    }


def registration_for(root, offer=OFFER, indices=GATE_INDICES, lane=None):
    """Source/registration hashes, computed without touching CUDA."""
    sub = "experiments/t2t/serving_slots/ordered_p"
    need = (sub + "/llada_paid_eos_probe.py",
            sub + "/llada_fixed_request.py",
            sub + "/llada_fixed_eos.py",
            sub + "/llada_eos_frontier.py",
            sub + "/llada_v5_2b.py")
    files = {}
    for rel in need:
        path = Path(root) / rel
        require(path.is_file(), "missing source: %s" % rel)
        files[rel] = sha256_file(path)
    require(files[sub + "/llada_fixed_eos.py"] == FIXED_EOS_SHA,
            "llada_fixed_eos.py SHA drift vs model-ready")
    require(files[sub + "/llada_eos_frontier.py"] == FRONTIER_SHA,
            "llada_eos_frontier.py SHA drift vs model-ready")
    return {
        "protocol": PROTOCOL, "lane": lane, "offer": offer, "indices": list(indices),
        "gate_indices": list(GATE_INDICES), "cap": CAP, "block": B,
        "p": list(P), "mask": MASK, "eos": EOS, "layers": LAYERS,
        "arms": ["S:llada_fixed_request", "paid_eos:llada_fixed_eos"],
        "files": files, "source": digest(files),
    }


def emit(kind, **data):
    print(json.dumps(dict(kind=kind, **data), separators=(",", ":"), allow_nan=False),
          flush=True)


def _load_inputs(samples, reference, indices):
    from bdlm_serving.evaluation import frozen90
    tasks = frozen90.load_tasks(samples)
    require([task["index"] for task in tasks] == list(range(90)), "frozen90 order")
    refs = {}
    for i in indices:
        ref = json.loads((Path(reference) / ("%02d-native32.json" % i)).read_bytes())
        require(ref["index"] == i and ref["generation_cap"] == CAP and ref["prompt_ids"],
                "bad native reference #%d" % i)
        refs[i] = ref["prompt_ids"]
    return tasks, refs


def _run_one(handle, task, prompt, offer, seed):
    import torch
    mask, eos = handle["mask_id"], handle["eos_id"]
    from .llada_v5_2b import NONCONVERGENT, audit
    from .llada_fixed_request import open_request
    from . import llada_fixed_eos

    def drive(make):
        with torch.inference_mode(), torch.random.fork_rng(devices=[handle["model"].device.index]):
            torch.manual_seed(seed)
            req = make()
            failure = None
            while not req.done:
                try:
                    req.step()
                except RuntimeError as exc:
                    if str(exc) != NONCONVERGENT:
                        raise
                    failure = NONCONVERGENT
                    break
            report = req.report()
        report["failure"] = failure
        return report

    s = drive(lambda: open_request(handle["model"], prompt, offer, CAP, mask, [eos]))
    audit(s, len(prompt), CAP, mask, eos, offer=offer)
    e = drive(lambda: llada_fixed_eos.open_eos_request(
        handle["model"], prompt, offer, CAP, mask, [eos]))
    return s, e


def _case_row(handle, task, prompt, s, e, checks):
    from bdlm_serving.evaluation.scoring import score
    tok, mask, eos = handle["tok"], handle["mask_id"], handle["eos_id"]
    special = set(tok.all_special_ids) | {mask, eos}
    out = e["output_ids"]
    n = sum(t not in special for t in out)
    scoring = (dict(correct=False, reason="generation_failed") if e.get("failure") else
               score(tok.decode(out, skip_special_tokens=True), task))
    return {
        "index": task["index"], "dataset": task["dataset"],
        "task_id": task["task_id"], "seed": task["seed"],
        "origin": len(prompt), "input_sha256": digest(prompt),
        "offer": OFFER, "N": n, "correct": bool(scoring["correct"]), "score": scoring,
        "S": {"F": s["F"], "Q": s["Q"], "N": s.get("N"),
              "output_ids_sha256": digest(s["output_ids"])},
        "paid_eos": {"F": e["F"], "Q": e["Q"],
                     "eos_signal_F": e["eos_signal_F"],
                     "eos_settle_F": e["eos_settle_F"],
                     "eos_settle_Q": e["eos_settle_Q"],
                     "eos_stop": e["eos_stop"]},
        "saves_F": s["F"] - e["F"], "saves_Q": s["Q"] - e["Q"],
        "checks": checks,
        "trace": {"S": s["trace"], "paid_eos": e["trace"]},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("preflight", "run"))
    ap.add_argument("--lane", required=True, choices=("A0", "A1", "A2", "A3"))
    ap.add_argument("--indices", default=",".join(map(str, GATE_INDICES)))
    ap.add_argument("--offer", type=int, default=OFFER)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--frozen-p", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[4])
    args = ap.parse_args(argv)
    indices = tuple(int(x) for x in args.indices.split(",") if x.strip())
    require(indices and all(0 <= i < 90 for i in indices), "indices out of frozen90")
    require(args.offer == OFFER, "this gate is fixed at Q4")

    registration = registration_for(args.root, args.offer, indices, args.lane)
    tasks, refs = _load_inputs(args.samples, args.reference, indices)

    # Importing the model-side module is part of the gate; it must exist and be
    # import-safe on CPU before any card is touched.
    from . import llada_fixed_eos  # noqa: F401
    from .llada_fixed_request import open_request  # noqa: F401
    reg = dict(registration, samples_sha256=sha256_file(args.samples),
               frozen_p_sha256=sha256_file(args.frozen_p),
               reference_count=len(refs), tasks=len(tasks))
    emit("preflight", lane=args.lane, registration=reg)
    if args.command == "preflight":
        return 0

    require(args.checkpoint is not None, "--checkpoint is required for run")
    import torch
    from experiments.t2t.serving_slots import shared_llada_worker as worker
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "exactly one visible GPU is required")
    handle = worker.load(args.checkpoint)
    require(handle["mask_id"] == MASK and handle["eos_id"] == EOS,
            "tokenizer identity drifted from the LLaDA mask/EOS")
    prompts = {i: worker.canonical_prompt(handle["tok"], tasks[i], refs[i])[0]
               for i in indices}
    emit("start", lane=args.lane, gpu=str(torch.cuda.get_device_properties(0).uuid),
         offer=args.offer, indices=list(indices), source=registration["source"])

    hashes = []
    failures = []
    for i in indices:
        try:
            s, e = _run_one(handle, tasks[i], prompts[i], args.offer, tasks[i]["seed"])
            checks = check_pair(s, e, origin=len(prompts[i]), offer=args.offer,
                                eos=handle["eos_id"], mask=handle["mask_id"])
            row = _case_row(handle, tasks[i], prompts[i], s, e, checks)
            hashes.append(digest(row))
            emit("case", lane=args.lane, case_sha256=hashes[-1], **row)
        except Exception as exc:
            import traceback
            failures.append(i)
            emit("case_error", lane=args.lane, index=i, error=repr(exc),
                 traceback=traceback.format_exc().splitlines()[-8:])
    passed = not failures and len(hashes) == len(indices)
    emit("gate", lane=args.lane, indices=list(indices), cases=len(hashes),
         passed=passed, failures=failures)
    emit("complete", lane=args.lane, cases=hashes, failures=failures)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
