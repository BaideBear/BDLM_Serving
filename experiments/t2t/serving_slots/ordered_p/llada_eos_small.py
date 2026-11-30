"""Independent thin adapter: EOS-prefix settlement on sealed LLaDA S Q4/8/16/32.

This module does not define the opportunity rule.  It reuses the public
``llada_eos_frontier.opportunity(c, eos, mask, offer)`` interface (plus
``compact`` and ``summarize``) on the H800 (Q4/8/16) and A800 (Q32) S traces and
measures the decoder-forward (F) difference between two bills:

* ``full``  - the sealed parent bill, which retires the whole EOS block; and
* ``early`` - stop at the forward whose current block already has every
  position up to the leftmost EOS assigned, then pay the outstanding dirty
  rows as ``ceil(len(debt) / offer)`` extra forwards.

CPU only: no GPU, no torch, no tokenizer, no scorer.  ``N`` is the count of
delivered non-special tokens (``not in {EOS, MASK}``), matching the parent
receipts.  The early prefix must reproduce the parent ``output_ids``
(``same_ids``); when it does, proposed quality equals parent quality exactly.
A differing output is recorded as ``unmatched`` and is never scored here, so
no quality claim is made without a real scorer.

Data provenance (verified at run time, nothing inferred):

* Q4/Q8/Q16: ``ordered-open32-paired-h-v1/H{0,4}/qN/NN-S.json`` sealed S
  receipts (``arm == "S"``), 45 + 45 = 90 per budget, ``p == [1, 8]``.
* Q32: ``ordered-mask-right-prefix-1130-v1/llada-v5-b32-A1-r3.rGG52I`` -- the
  sealed ``formal-v5-b32-frozen90.json`` supplies per-case ``case_sha256`` and
  cohort totals; the full S traces live in ``run.log`` lines with
  ``kind == "case"`` and are matched to those hashes.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib
import json
import statistics
import sys
from pathlib import Path

EOS, MASK, B = 156892, 156895, 32
CAP = 2048
NCASES = 90

DEFAULT_RESULTS = "/data1/project_data/gx-erqw-20261123/results"
PAIRED_DIR = "ordered-open32-paired-h-v1"
Q32_RUN = "ordered-mask-right-prefix-1130-v1/llada-v5-b32-A1-r3.rGG52I"
Q32_SEAL = "bfa2bd0138b404d17ba4d9be8400c7ba26c97c166ac772a36adda6c745ebc657"
S_DIGESTS = {4: "e37b88b3393af7990f1235c684792651aac8b3d81810b3796b5e60d631e5e388",
             8: "a1f63440ca7bd8aa329cd185e3b71a1940db78f1106308d31f8c97aac9d78e92",
             16: "26cd104615016f2c1784b0f123c39a1842def8157b29edc011770983eb47c635"}


def _load_frontier():
    """Import the public frontier module, supporting both -m and script use."""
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
    return importlib.import_module(
        "experiments.t2t.serving_slots.ordered_p.llada_eos_frontier"
    )


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def digest_shas(shas):
    """Deterministic digest of an ``index -> sha256`` mapping."""
    def norm(key):
        text = str(key)
        return int(text) if text.lstrip("-").isdigit() else text

    pairs = sorted((norm(k), v) for k, v in shas.items())
    stream = "\n".join("%s:%s" % (k, v) for k, v in pairs)
    return sha256_bytes(stream.encode())


def _check_bill(c):
    trace = c["trace"]
    if not isinstance(trace, list) or not trace:
        raise ValueError("empty trace at index %r" % (c.get("index"),))
    if c["F"] != len(trace):
        raise ValueError("F != len(trace) at index %r" % (c["index"],))
    total_q = 0
    for i, event in enumerate(trace, 1):
        if event.get("F_index") != i or event.get("F") != 1:
            raise ValueError("nonsequential generation bill at index %r F=%d"
                             % (c["index"], i))
        total_q += event["q"]
        for update in event.get("updates") or []:
            if not (isinstance(update, list) and len(update) == 3):
                raise ValueError("bad update at index %r F=%d" % (c["index"], i))
    if c["Q"] != total_q:
        raise ValueError("Q != sum(q) at index %r" % (c["index"],))


def case_from_receipt(receipt, cap=CAP):
    """Build the frontier ``c`` from one sealed S receipt (Q4/Q8/Q16)."""
    if receipt.get("arm") != "S":
        raise ValueError("not an S receipt at index %r" % (receipt.get("index"),))
    origin = receipt["prefill_Q"]
    if origin <= 0 or receipt.get("prefill_F") != 1:
        raise ValueError("bad prefill bill at index %r" % (receipt["index"],))
    c = {
        "index": receipt["index"],
        "task_id": receipt["task_id"],
        "seed": receipt["seed"],
        "origin": origin,
        "output_ids": receipt["output_ids"],
        "trace": receipt["trace"],
        "F": receipt["F"],
        "Q": receipt["Q"],
        "N": receipt["N"],
        "correct": receipt["correct"],
        "failure": receipt.get("failure"),
        "cap": cap,
    }
    _check_bill(c)
    return c


def case_from_q32(case, cap=CAP):
    """Build ``c`` from a ``kind == "case"`` run.log record (Q32)."""
    s = case["arms"]["S"]
    origin = case["origin"]
    if origin <= 0 or s.get("prefill_F") != 1 or origin != s.get("prefill_Q"):
        raise ValueError("bad Q32 origin/prefill at index %r" % (case["index"],))
    c = {
        "index": case["index"],
        "task_id": case["task_id"],
        "seed": case["seed"],
        "origin": origin,
        "output_ids": s["output_ids"],
        "trace": s["trace"],
        "F": s["F"],
        "Q": s["Q"],
        "N": s["N"],
        "correct": s["correct"],
        "failure": s.get("failure"),
        "cap": cap,
    }
    _check_bill(c)
    return c


def discover_paired(root, budget, cap=CAP):
    """Load Q4/Q8/Q16 sealed S receipts. Returns (cases, shas, missing_reason)."""
    base = Path(root)
    files = sorted(
        glob.glob(str(base / "H0" / ("q%d" % budget) / "*-S.json"))
        + glob.glob(str(base / "H4" / ("q%d" % budget) / "*-S.json"))
    )
    if not files:
        return None, {}, "no S receipts under %s/H{0,4}/q%d" % (base, budget)
    cases, shas = {}, {}
    for path in files:
        raw = Path(path).read_bytes()
        receipt = json.loads(raw)
        index = receipt["index"]
        if index in cases:
            raise ValueError("duplicate index %d in q%d" % (index, budget))
        cases[index] = case_from_receipt(receipt, cap)
        shas[index] = sha256_bytes(raw)
    if sorted(cases) != list(range(NCASES)):
        return None, shas, "q%d coverage is not 0..%d" % (budget, NCASES - 1)
    return cases, shas, None


def discover_q32(run_root, cap=CAP, expect_seal=None):
    """Load Q32 S cases from run.log, verified against the formal seal."""
    run = Path(run_root)
    seal_path = run / "formal-v5-b32-frozen90.json"
    log_path = run / "run.log"
    if not seal_path.exists() or not log_path.exists():
        return None, {}, "missing run.log or formal seal under %s" % run
    seal_raw = seal_path.read_bytes()
    seal_sha = sha256_bytes(seal_raw)
    if expect_seal is not None and seal_sha != expect_seal:
        raise ValueError("Q32 formal seal drift: %s != %s" % (seal_sha, expect_seal))
    seal = json.loads(seal_raw)
    if (seal.get("status") != "complete" or seal.get("verified_count") != NCASES
            or seal.get("missing") != []):
        return None, {}, "Q32 seal is not a complete 90-case run"
    case_hash = {str(k): v for k, v in seal["case_hashes"].items()}
    cases, shas = {}, {}
    log_digest = hashlib.sha256()
    with log_path.open("rb") as stream:
        for line in stream:
            log_digest.update(line)
            if not line.startswith(b"{"):
                continue
            try:
                case = json.loads(line)
            except ValueError:
                continue
            if case.get("kind") != "case":
                continue
            index = case["index"]
            if index in cases or case_hash.get(str(index)) != case["case_sha256"]:
                raise ValueError("Q32 case hash mismatch at index %d" % index)
            cases[index] = case_from_q32(case, cap)
            shas[index] = case["case_sha256"]
    if expect_seal and log_digest.hexdigest() != seal["archive_sha256"]:
        raise ValueError("Raw Q32 run.log drift")
    if sorted(cases) != list(range(NCASES)):
        return None, shas, "Q32 coverage is not 0..%d" % (NCASES - 1)
    totals = seal["cohorts"]["all90"]["S"]
    for key in ("F", "Q", "N", "correct"):
        got = sum(c[key] for c in cases.values())
        if got != totals[key]:
            raise ValueError("Q32 seal/cohort %s drift: %r != %r"
                             % (key, got, totals[key]))
    meta = {"seal_sha256": seal_sha, "protocol": seal.get("protocol"),
            "case_hashes_sha256": digest_shas(case_hash)}
    return cases, shas, meta


def _must_score(ids):
    raise RuntimeError("an unmatched output needs a real scorer; none is loaded")


def measure(cases, offer, frontier=None):
    """Run one budget through the public frontier and collect the audit block."""
    f = frontier or _load_frontier()
    tuples, compact_rows, unmatched = [], [], []
    f_full = f_early = q_full = q_early = 0
    deltas, qdeltas = [], []
    triggered = same_ids = pay_f = pay_q = 0
    for index in sorted(cases):
        c = cases[index]
        result = f.opportunity(c, eos=EOS, mask=MASK, offer=offer)
        f_full += c["F"]
        f_early += result["F"]
        q_full += c["Q"]
        q_early += result["Q"]
        deltas.append(c["F"] - result["F"])
        qdeltas.append(c["Q"] - result["Q"])
        triggered += bool(result["triggered"])
        same_ids += bool(result["same_ids"])
        pay_f += result["pay_F"]
        pay_q += result["pay_Q"]
        if not result["same_ids"]:
            unmatched.append({"index": index, "signal_F": result["signal_F"],
                              "F": result["F"],
                              "reason": "output_ids differ from replayed EOS prefix"})
            continue
        row = f.compact(c, result, {EOS, MASK}, _must_score)
        compact_rows.append(row)
        tuples.append([row["index"], int(row["original"]["correct"]),
                       row["original"]["F"], row["proposed"]["F"],
                       int(row["triggered"]), int(row["same_ids"]),
                       row["signal_F"], row["pay_F"], row["pay_Q"]])
    summary = f.summarize(compact_rows) if compact_rows else None
    return {
        "offer": offer,
        "requested": len(cases),
        "matched": len(compact_rows),
        "unmatched": unmatched,
        "triggered": triggered,
        "same_ids": same_ids,
        "pay_F": pay_f,
        "pay_Q": pay_q,
        "f": {
            "full": f_full,
            "early": f_early,
            "delta": f_full - f_early,
            "delta_macro": statistics.mean(deltas) if deltas else 0.0,
            "delta_median": statistics.median(deltas) if deltas else 0.0,
            "delta_min": min(deltas) if deltas else 0,
            "delta_max": max(deltas) if deltas else 0,
            "saving_cases": sum(d > 0 for d in deltas),
        },
        "q": {
            "full": q_full,
            "early": q_early,
            "delta": q_full - q_early,
            "pay_q": pay_q,
        },
        "frontier_summarize": summary,
        "cohorts": {name: f.summarize(part) for name, part in
                    (("original30", [r for r in compact_rows if r["index"] < 30]),
                     ("new60", [r for r in compact_rows if r["index"] >= 30])) if part},
        "rows": tuples,
    }


def build_audit(budget_blocks, sources, missing, code, host):
    cross = []
    for budget in sorted(budget_blocks, key=int):
        block = budget_blocks[budget]
        cross.append({
            "budget": int(budget),
            "offer": block["offer"],
            "f_delta": block["f"]["delta"],
            "f_delta_per_case": (block["f"]["delta"] / block["matched"]
                                 if block["matched"] else None),
            "triggered": block["triggered"],
            "same_ids": block["same_ids"],
            "matched": block["matched"],
        })
    return {
        "schema": "llada-eos-small-v1",
        "host": host,
        "method": ("independent thin adapter over public "
                   "llada_eos_frontier.opportunity; CPU trace-prefix replay; no GPU"),
        "eos": EOS,
        "mask": MASK,
        "block": B,
        "cap": CAP,
        "code": code,
        "sources": sources,
        "budgets": budget_blocks,
        "cross_budget": cross,
        "missing": missing,
        "notes": [
            "N counts delivered non-special tokens (not EOS/MASK); same_ids "
            "implies identical output IDs and therefore identical quality.",
            "f.delta = full parent F - early-stop F; early F = signal_F + "
            "ceil(len(debt)/offer) settlement forwards.",
            "No output was scored by this adapter; unmatched cases would need "
            "a real scorer and are listed, not guessed.",
            "Q4/Q8/Q16 traces are sealed per-case S receipts; Q32 traces are "
            "run.log kind=case records matched to the formal case_hashes.",
        ],
    }


def _parse_budgets(text):
    return [int(x) for x in text.split(",") if x.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=DEFAULT_RESULTS)
    ap.add_argument("--paired", default=None,
                    help="paired-h-v1 root (default: <results>/" + PAIRED_DIR + ")")
    ap.add_argument("--q32-run", default=None,
                    help="Q32 run root (default: <results>/" + Q32_RUN + ")")
    ap.add_argument("--budgets", default="4,8,16,32")
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--expect-q32-seal", default=Q32_SEAL)
    ap.add_argument("--host", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--shas-out", default=None,
                    help="optional per-index source SHA map (compact audit keeps digests)")
    a = ap.parse_args(argv)

    frontier = _load_frontier()
    paired_root = Path(a.paired) if a.paired else Path(a.results) / PAIRED_DIR
    q32_root = Path(a.q32_run) if a.q32_run else Path(a.results) / Q32_RUN
    import socket
    host = a.host or socket.gethostname()

    blocks, sources, missing, shas_by_budget = {}, {}, [], {}
    for budget in _parse_budgets(a.budgets):
        if budget == 32:
            cases, shas, meta = discover_q32(q32_root, a.cap, a.expect_q32_seal)
            if cases is None:
                missing.append({"budget": 32, "reason": meta})
                continue
            sources["32"] = {"kind": "v5-b32-run-log", "run": str(q32_root),
                             "cases": len(cases), "seal_sha256": meta["seal_sha256"],
                             "protocol": meta["protocol"],
                             "case_hashes_sha256": digest_shas(shas)}
            shas_by_budget["32"] = {int(k): v for k, v in shas.items()}
        else:
            cases, shas, reason = discover_paired(paired_root, budget, a.cap)
            if cases is None:
                missing.append({"budget": budget, "reason": reason})
                continue
            if digest_shas(shas) != S_DIGESTS[budget]:
                raise ValueError("S receipt byte hashes differ from frozen index map")
            sources[str(budget)] = {"kind": "paired-h-v1-receipts",
                                    "root": str(paired_root), "cases": len(cases),
                                    "per_index_sha256_digest": digest_shas(shas)}
            shas_by_budget[str(budget)] = {int(k): v for k, v in shas.items()}
        blocks[str(budget)] = measure(cases, budget, frontier)

    code = {"adapter_sha256": sha256_file(__file__),
            "frontier_sha256": sha256_file(frontier.__file__),
            "frontier_path": frontier.__file__}
    audit = build_audit(blocks, sources, missing, code, host)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, indent=2, sort_keys=False) + "\n")
    if a.shas_out:
        sha_map = {"schema": "llada-eos-small-source-shas-v1",
                   "budgets": {b: {str(i): s for i, s in sorted(m.items())}
                               for b, m in sorted(shas_by_budget.items(), key=lambda kv: int(kv[0]))}}
        Path(a.shas_out).write_text(json.dumps(sha_map, indent=2) + "\n")
    if a.manifest:
        manifest = {
            "schema": "llada-eos-small-manifest-v1",
            "host": host,
            "argv": sys.argv,
            "results": str(a.results),
            "audit": str(out),
            "audit_sha256": sha256_file(out),
            "source_shas": a.shas_out,
            "source_shas_sha256": (sha256_file(a.shas_out) if a.shas_out else None),
            "code": code,
            "sources": sources,
            "budgets": sorted(blocks, key=int),
            "missing": missing,
        }
        Path(a.manifest).write_text(json.dumps(manifest, indent=2) + "\n")

    for budget in sorted(blocks, key=int):
        b = blocks[budget]
        print("Q%s offer=%d trigger=%d same=%d/%d F %d->%d dF=%d"
              % (budget, b["offer"], b["triggered"], b["same_ids"], b["requested"],
                 b["f"]["full"], b["f"]["early"], b["f"]["delta"]))
    if missing:
        print("MISSING:", json.dumps(missing))
    print("AUDIT", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
