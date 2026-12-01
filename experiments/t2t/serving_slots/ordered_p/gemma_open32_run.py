"""Formal S/L (optional D) run path for DiffusionGemma OPEN32.

The caller owns the GPU.  This module never sets ``CUDA_VISIBLE_DEVICES``,
never acquires, releases or replaces a GPU holder, and never pushes.

``probe`` is protocol-only: it uses a synthetic prompt and never opens a
frozen-90 dataset.  ``formal`` requires a frozen-p registration whose
``selection_arms`` is exactly ``["S"]`` (the p search never opened a block), a
passing qualification for the same p/q, and the exact frozen-90 samples digest.
S and L always run; D is an optional extra boundary-attribution arm and is
never a substitute for S.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import socket
import sys

from bdlm_serving.evaluation.frozen90 import load_tasks
from bdlm_serving.runtime.diffusiongemma import observe
try:  # worktree package layout
    from .gemma_open32 import B, OFFERS, P, SHARES, audit_pair, audit_report, request_class
    from .gemma_open32_cuda import qualification, _data, load_stack
except ImportError:  # flat A800 stage layout
    from gemma_open32 import B, OFFERS, P, SHARES, audit_pair, audit_report, request_class
    from gemma_open32_cuda import qualification, _data, load_stack


SAMPLES_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
PROTOCOL = "gemma-tail-open32-v1"
P_SCHEMA = "gemma-ordered-mask-right-prefix-frozen-v1"
REQUIRED_MODULES = (
    "bdlm_serving.methods.t2t.budget_family",
    "bdlm_serving.methods.t2t.unified_rows",
    "bdlm_serving.runtime.diffusiongemma",
    "experiments.t2t.serving_slots.gemma_fixed_dual",
    "experiments.t2t.serving_slots.gemma_strict_request",
    "experiments.t2t.serving_slots.gemma_strict_rows",
    "experiments.t2t.serving_slots.gemma_strict_sampler",
    "experiments.t2t.serving_slots.gemma_wave_kv",
    "experiments.t2t.serving_slots.gemma_unified_audit",
)


def freeze(path, expected):
    """Read the S-only p-search registration and return the frozen P."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Frozen-p registration SHA256 mismatch")
    record = json.loads(raw)
    p = record.get("p")
    evidence = record.get("p_only_evidence_sha256")
    if (record.get("schema") != P_SCHEMA or record.get("status") != "frozen"
            or record.get("selection_arms") != ["S"]
            or record.get("samples_sha256") != SAMPLES_SHA
            or not isinstance(p, list) or tuple(p) not in SHARES
            or not all(type(x) is int for x in p)
            or not isinstance(evidence, str) or len(evidence) != 64
            or not all(c in "0123456789abcdef" for c in evidence)):
        raise ValueError("Expected a frozen model-wide p chosen from the registered S-only search")
    return P(*p)


def arm_order(index, include_d):
    """Rotate arm order to avoid a fixed order effect; S and L always both run."""
    arms = ("S", "L", "D") if include_d else ("S", "L")
    offset = index % len(arms)
    return arms[offset:] + arms[:offset]


SAMPLER_KEYS = (
    "experiments.t2t.serving_slots.gemma_fixed_dual",
    "experiments.t2t.serving_slots.gemma_strict_request",
    "experiments.t2t.serving_slots.gemma_strict_rows",
    "experiments.t2t.serving_slots.gemma_strict_sampler",
)


def load_mother(path):
    """Read the sealed S-only mother ledger (JSON with rows, or JSONL cases)."""
    text = path.read_text()
    lines = [line for line in text.splitlines() if line.strip()]
    rows = {}
    for line in lines:
        row = json.loads(line)
        if isinstance(row, dict) and "rows" in row:
            for item in row["rows"]:
                rows[(item["i"], item["q"], tuple(item["p"]))] = item
            return rows, row
        if isinstance(row, dict) and row.get("kind") == "case":
            rows[(row["i"], row["q"], tuple(row["p"]))] = row
    return rows, {}


def mother_parity(mother, row, *, prefix=32):
    """Per-question output/F/Q/input parity against the sealed S mother."""
    key = (row["index"], row["q"], tuple(row["p"]))
    m = mother.get(key)
    if m is None:
        return dict(status="missing", key=key, checks={})
    mother_q = m.get("Q")
    if mother_q is None:
        mother_q = m.get("decoder_Q", 0) + 256 * m.get("encoder_F", 0)
    mother_ids = m.get("ids", [])
    row_ids = row.get("output_ids", [])
    k = min(prefix, len(mother_ids))
    checks = dict(
        input_equal=(m.get("input_sha256") == row.get("input_sha256")),
        ids_equal=(mother_ids == row_ids),
        prefix_equal=(mother_ids[:k] == row_ids[:k]),
        F_equal=(m.get("F") == row.get("F")),
        Q_equal=(mother_q == row.get("Q")),
        decoder_F_equal=(m.get("decoder_F") == row.get("decoder_F")),
        encoder_F_equal=(m.get("encoder_F") == row.get("encoder_F")),
        correct_equal=(m.get("correct") == row.get("correct")),
    )
    ok = (checks["input_equal"] and (checks["ids_equal"] or checks["prefix_equal"])
          and checks["F_equal"] and checks["Q_equal"]
          and checks["decoder_F_equal"] and checks["encoder_F_equal"]
          and checks["correct_equal"])
    return dict(status="pass" if ok else "fail", key=key, checks=checks)


def sampler_identity(stack):
    return {key: stack.get("files", {}).get(key) for key in SAMPLER_KEYS}


def check_sampler(mother_doc, stack):
    """Fail closed unless the sealed S mother records the same sampler bytes."""
    actual = sampler_identity(stack)
    expected = (mother_doc or {}).get("sampler_sha256")
    if not expected:
        return dict(status="unverified", expected=None, actual=actual)
    ok = all(expected.get(key) == value for key, value in actual.items() if value is not None)
    return dict(status="pass" if ok else "fail", expected=expected, actual=actual)


def write(path, result):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def stack_identity(handle, args, law):
    import torch
    import transformers

    files = {}
    for name in REQUIRED_MODULES:
        module = importlib.import_module(name)
        files[name] = sha256(Path(module.__file__).read_bytes()).hexdigest()
    for name in ("gemma_open32", "gemma_open32_cuda", "gemma_open32_run"):
        module = sys.modules.get(name)
        if module is not None and getattr(module, "__file__", None):
            files[name] = sha256(Path(module.__file__).read_bytes()).hexdigest()
    return dict(protocol=PROTOCOL, host=socket.gethostname(),
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                gpu_name=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                torch=torch.__version__, transformers=transformers.__version__,
                checkpoint_config_sha256=sha256(
                    handle.model.config.to_json_string().encode()).hexdigest(),
                files=files,
                q=args.q, p=[law.num, law.den], batch=1)


def _coverage_expired(req, error):
    """The one valid algorithm failure: the 48-step clock expired before coverage."""
    rows, sampler = req.rows, req.sampler
    return (type(error) is RuntimeError
            and str(error) == "Gemma clock closed before complete sampler coverage"
            and req.status == "failed" and req.cursor == 0
            and rows.status == "incomplete"
            and rows.age == sampler.age == rows.max_steps == 48
            and not rows.dirty and (req.tail is None or not req.tail.rows.dirty)
            and frozenset(sampler.sc) == rows.initialized and len(rows.initialized) < B)


def run_case(handle, task, q, law, arm):
    """Run one arm on one frozen-90 task and score it with the frozen judge."""
    from bdlm_serving.evaluation import scoring

    cls = request_class()
    data = _data(handle, task)
    req = cls(handle.model, data, arm=arm, p=law, q=q, seed=task["seed"],
              max_new_tokens=2048)
    reason = None
    with observe(handle.model) as events:
        while req.status == "ready":
            try:
                req.step(q)
            except RuntimeError as error:
                if not _coverage_expired(req, error):
                    raise
                reason = "gemma_clock_exhausted_before_full_head_coverage"
                break
    report = req.report()
    failures = audit_report(report, arm=arm, p=law)
    if failures:
        raise RuntimeError(f"OPEN32 audit failed for {arm}: {failures}")
    if reason is None and report["status"] != "done":
        raise RuntimeError(f"OPEN32 request did not complete: {report['status']}")
    enc = [rows for phase, rows in events if phase == "encoder"]
    enc_f, enc_q = len(enc), sum(enc)
    f, qq = report["F"] + enc_f, report["Q"] + enc_q
    input_sha = sha256(json.dumps(data["input_ids"][0].tolist(),
                                  separators=(",", ":")).encode()).hexdigest()
    if reason is None:
        n = sum(i not in handle.special_ids for i in req.tokens)
        text = handle.processor.tokenizer.decode(req.tokens, skip_special_tokens=True)
        score = scoring.score(text, task)
        correct, metric = score["correct"], score["metric"]
        output_sha = sha256(
            json.dumps(req.tokens, separators=(",", ":")).encode()).hexdigest()
        output_ids = list(req.tokens)
    else:
        n, correct, metric, output_sha, output_ids = 0, False, None, None, []
    return dict(index=task["index"], arm=arm, seed=task["seed"],
                task_id=task["task_id"], dataset=task["dataset"],
                status="valid_algorithm_failure" if reason else "complete",
                failure_reason=reason,
                correct=correct, metric=metric, N=n, F=f, Q=qq,
                decoder_F=report["F"], decoder_Q=report["Q"],
                encoder_F=enc_f, encoder_Q=enc_q,
                OPEN_F=report["open_F"], OPEN_Q=report["open_Q"],
                max_decoder_Q=report["max_decoder_Q"], opened=report["opened"],
                promoted=report["promoted"], discarded=report["discarded"],
                q=q, p=[law.num, law.den], input_sha256=input_sha,
                output_ids=output_ids,
                output_ids_sha256=output_sha,
                report=report)


def s_parity(handle, tasks, indices, q, law, mother, out):
    """Independent S parity on the sealed mother; no causal or treatment gate."""
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    rows = {}
    for i in indices:
        row = run_case(handle, tasks[i], q, law, "S")
        parity = mother_parity(mother, row)
        rows[i] = parity
        write(out / f"{i:02d}-S.json", dict(**row, parity=parity))
        print(json.dumps(dict(index=i, status=parity["status"],
                              checks=parity["checks"])), flush=True)
    ok = all(r["status"] == "pass" for r in rows.values())
    write(out / "summary.json", dict(
        status="pass" if ok else "fail", q=q, p=[law.num, law.den],
        indices=list(indices), rows={str(i): r for i, r in rows.items()}))
    return ok


def exposure_case(handle, task, q, law):
    """Real L policy: record every ordinary call after a true OPEN."""
    cls = request_class()
    data = _data(handle, task)
    req = cls(handle.model, data, arm="L", p=law, q=q, seed=task["seed"],
              max_new_tokens=2048)
    opens, current, calls = [], None, 0
    while req.status == "ready":
        event = req.step(q)
        calls += 1
        if event.get("route") == "open32":
            current = dict(open_kind=event.get("open_kind"), open_F=1,
                           open_Q=event["q"],
                           open_positions=list(event.get("positions", [])), after=[])
            opens.append(current)
        elif current is not None:
            head_part = next((p for p in event["parts"]
                              if p["ordinal"] == req.ordinal), None)
            tail_part = next((p for p in event["parts"]
                              if p["ordinal"] == req.ordinal + 1), None)
            current["after"].append(dict(
                route=event.get("route"), q=event["q"],
                head_width=len(head_part["rows"]) if head_part else 0,
                tail_width=len(tail_part["rows"]) if tail_part else 0,
                positions=list(event.get("positions", [])),
                sampled=list(event.get("sampled_absolute", [])),
                encoded=bool(event.get("encoded")), promoted=event.get("promoted")))
        if event.get("encoded") or event.get("promoted") is not None or req.status == "done":
            current = None
    return dict(index=task["index"], calls=calls, opens=opens, status=req.status)


def exposure_summary(cases):
    by_kind = {}
    for case in cases:
        for op in case["opens"]:
            kind = op["open_kind"]
            after = op["after"]
            tail_calls = [a for a in after if a["tail_width"] > 0]
            s = by_kind.setdefault(kind, dict(
                opens=0, with_tail=0, tail_calls=0, tail_rows=0, max_tail=0, max_head=0))
            s["opens"] += 1
            if tail_calls:
                s["with_tail"] += 1
            s["tail_calls"] += len(tail_calls)
            s["tail_rows"] += sum(a["tail_width"] for a in tail_calls)
            s["max_tail"] = max(s["max_tail"], max((a["tail_width"] for a in tail_calls), default=0))
            s["max_head"] = max(s["max_head"], max((a["head_width"] for a in after), default=0))
    return by_kind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    probe = sub.add_parser("probe", help="protocol only; never opens a frozen-90 dataset")
    formal = sub.add_parser("formal", help="paired S/L (optional D) on explicit frozen-90 indices")
    for p in (probe, formal):
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--q", type=int, choices=OFFERS, required=True)
        p.add_argument("--out", type=Path, required=True)
    probe.add_argument("--p", choices=tuple(f"{n}/{d}" for n, d in SHARES), required=True,
                       help="qualification parameter only; does not select or freeze p")
    formal.add_argument("--frozen-p", type=Path, required=True)
    formal.add_argument("--frozen-p-sha256", required=True)
    formal.add_argument("--qualification", type=Path, required=True)
    formal.add_argument("--s-mother", type=Path, required=True,
                        help="sealed S-only mother ledger for the same p/q")
    formal.add_argument("--causal-receipt", type=Path, required=True,
                        help="passing changing-C-does-not-change-A receipt")
    formal.add_argument("--samples", type=Path, required=True)
    formal.add_argument("--indices", nargs="+", type=int, required=True)
    formal.add_argument("--with-d", action="store_true",
                        help="extra boundary attribution; S and L still run")
    s_par = sub.add_parser("s-parity", help="independent S parity on the frozen mother")
    exp = sub.add_parser("exposure", help="all ordinary calls after a true OPEN")
    for p in (s_par, exp):
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--q", type=int, choices=OFFERS, required=True)
        p.add_argument("--frozen-p", type=Path, required=True)
        p.add_argument("--frozen-p-sha256", required=True)
        p.add_argument("--samples", type=Path, required=True)
        p.add_argument("--indices", nargs="+", type=int, required=True)
        p.add_argument("--out", type=Path, required=True)
    s_par.add_argument("--s-mother", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must not exist")
    receipt = None
    mother, mother_doc, causal, causal_bytes = {}, {}, None, b""
    if args.mode in ("s-parity", "exposure"):
        law = freeze(args.frozen_p, args.frozen_p_sha256)
        if (any(not 0 <= i < 90 for i in args.indices)
                or len(set(args.indices)) != len(args.indices)):
            parser.error("--indices must be unique and in [0,89]")
        if sha256(args.samples.read_bytes()).hexdigest() != SAMPLES_SHA:
            raise ValueError("Incorrect frozen-90 samples digest")
        if args.mode == "s-parity":
            mother, _ = load_mother(args.s_mother)
            if not mother:
                raise ValueError("Empty sealed S mother ledger")
        handle = load_stack(args.checkpoint)
        tasks = load_tasks(args.samples)
        if len(tasks) != 90 or any(t["index"] != i for i, t in enumerate(tasks)):
            raise ValueError("Invalid frozen-90 task order")
        args.out.mkdir(mode=0o700)
        if args.mode == "s-parity":
            ok = s_parity(handle, tasks, args.indices, args.q, law, mother, args.out)
            return 0 if ok else 1
        cases = []
        for i in args.indices:
            case = exposure_case(handle, tasks[i], args.q, law)
            cases.append(case)
            write(args.out / f"{i:02d}.json", case)
            print(json.dumps(dict(
                index=i, calls=case["calls"], opens=len(case["opens"]),
                tail_opens=sum(1 for o in case["opens"] if o["open_kind"] == "tail"),
                boundary_opens=sum(1 for o in case["opens"] if o["open_kind"] == "boundary"))), flush=True)
        write(args.out / "summary.json", dict(
            q=args.q, p=[law.num, law.den], indices=list(args.indices),
            by_kind=exposure_summary(cases)))
        return 0
    if args.mode == "formal":
        law = freeze(args.frozen_p, args.frozen_p_sha256)
        if (any(not 0 <= i < 90 for i in args.indices)
                or len(set(args.indices)) != len(args.indices)):
            parser.error("--indices must be unique and in [0,89]")
        if sha256(args.samples.read_bytes()).hexdigest() != SAMPLES_SHA:
            raise ValueError("Incorrect frozen-90 samples digest")
        probe_bytes = args.qualification.read_bytes()
        receipt = json.loads(probe_bytes)
        if (receipt.get("qualification", {}).get("status") != "pass"
                or receipt.get("stack", {}).get("p") != [law.num, law.den]
                or receipt.get("stack", {}).get("q") != args.q):
            raise ValueError("Need a passing qualification for the same fixed p and q")
        mother, mother_doc = load_mother(args.s_mother)
        if not mother:
            raise ValueError("Empty sealed S mother ledger")
        causal_bytes = args.causal_receipt.read_bytes()
        causal = json.loads(causal_bytes)
        if (causal.get("status") != "pass"
                or causal.get("stack", {}).get("p") != [law.num, law.den]
                or causal.get("stack", {}).get("q") != args.q):
            raise ValueError("Need a passing causal receipt for the same fixed p and q")
    else:
        law = P.parse(args.p)
    handle = load_stack(args.checkpoint)
    stack = stack_identity(handle, args, law)
    sampler_check = check_sampler(mother_doc, stack)
    if args.mode == "probe":
        result = qualification(handle, args.q, law)
        write(args.out, dict(stack=stack, qualification=result))
        print(json.dumps(result, default=str), flush=True)
        return 0 if result.get("status") == "pass" else 1
    if receipt["stack"] != stack:
        raise RuntimeError("Qualification was not produced by this GPU/stack/source/profile")
    if sampler_check["status"] != "pass":
        raise RuntimeError("S sampler identity is not verified; refusing formal")
    if causal.get("stack") != stack:
        raise RuntimeError("Causal receipt was not produced by this GPU/stack/source/profile")
    tasks = load_tasks(args.samples)
    if len(tasks) != 90 or any(t["index"] != i for i, t in enumerate(tasks)):
        raise ValueError("Invalid frozen-90 task order")
    args.out.mkdir(mode=0o700)
    arms = ["S", "L", "D"] if args.with_d else ["S", "L"]
    registration = args.out / "registration.json"
    write(registration, dict(
        stack=stack, primary=["S", "L"], arms=arms, indices=args.indices,
        samples_sha256=SAMPLES_SHA, cap=2048,
        qualification_sha256=sha256(probe_bytes).hexdigest(),
        frozen_p_sha256=args.frozen_p_sha256,
        s_mother_sha256=sha256(args.s_mother.read_bytes()).hexdigest(),
        causal_sha256=sha256(causal_bytes).hexdigest(),
        sampler_sha256=sampler_identity(stack)))
    reg_sha = sha256(registration.read_bytes()).hexdigest()
    cases = {}
    pairs = args.out / "pairs"
    pairs.mkdir()
    for i in args.indices:
        rows = {}
        for arm in arm_order(i, args.with_d):
            row = run_case(handle, tasks[i], args.q, law, arm)
            rows[arm] = row
            dst = args.out / f"{i:02d}-{arm}.json"
            write(dst, dict(registration_sha256=reg_sha, **row))
            cases[dst.name] = sha256(dst.read_bytes()).hexdigest()
            print(json.dumps({k: row[k] for k in (
                "index", "arm", "correct", "N", "F", "Q", "OPEN_F")}), flush=True)
        pair_failures, exposed = audit_pair(rows["S"]["report"], rows["L"]["report"], p=law)
        parity = mother_parity(mother, rows["S"])
        if pair_failures:
            raise RuntimeError(f"S/L pair audit failed at {i}: {pair_failures}")
        if parity["status"] != "pass":
            raise RuntimeError(f"Sealed S mother parity failed at {i}: {parity}")
        write(pairs / f"{i:02d}.json", dict(
            index=i, pair_failures=pair_failures, exposed=exposed,
            s_parity=parity, sampler=sampler_check))
    write(args.out / "complete.json", dict(registration_sha256=reg_sha, cases=cases))


if __name__ == "__main__":
    main()
