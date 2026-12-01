"""Independent, CPU-only audit of a sealed clean-open Q8 panel.

It reads only receipts: the sealed same-card stock L cases, the registration,
and the candidate rows written by ``run_clean_open_h.py``.  For every case it
re-derives the identity, the physical bill, the charged totals and the
stock/candidate split, and re-runs the user module's ``audit_pair``.  A per-case
failure is recorded, never skipped, and never re-run on a GPU.

Usage (n164, no GPU, no model):

    python -B -m experiments.t2t.serving_slots.ordered_p.run_clean_open_audit \
        --root  .../results/ordered-open32-clean-open-v5 \
        --stock .../results/ordered-open32-paired-h-v1 \
        --source-sha256 <module sha> --out .../AUDIT-Q8-PANEL.json
"""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

CAP = 2048


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def audit_case(row, stock, lane, index, module, q, suite):
    """Everything that can be re-derived from the two receipts."""
    c = row["candidate"]
    trace = c["trace"]
    problems = []

    def want(ok, why):
        if not ok:
            problems.append(why)

    want(row["schema"] == suite, "schema")
    want(row["lane"] == lane and row["q"] == q and row["index"] == index, "case identity")
    want(row["source_sha256"] == sha256(Path(module.__file__).read_bytes()).hexdigest(),
         "module digest")
    want(all(c[k] == stock[k] for k in
             ("index", "seed", "dataset", "task_id", "input_sha256", "prefill_Q")),
         "stock/candidate controls")
    want(stock["arm"] == "L" and c["arm"] == "C", "arm labels")
    want(row["prompt_sha256"] == stock["input_sha256"], "prompt digest")

    want(all(e["q"] == e["lm_head_q"] == len(set(e["rows"]))
             and e["layer_physical_q"] == e["layer_kv_writes"] == [e["q"]] * 20
             and e["F"] == 1 and e["F_index"] == i + 1 and e["offer"] == q
             for i, e in enumerate(trace)), "per-step physical bill")
    want(c["Q"] == c["decoder_Q"] == sum(e["q"] for e in trace) == c["Q"], "charged Q")
    want(c["F"] == c["decoder_F"] == len(trace), "charged F")
    want(c["F"] == c["prepay_F"] + c["ordinary_F"] + c["OPEN_F"], "F split")
    want(c["Q"] == c["prepay_Q"] + c["ordinary_Q"] + c["OPEN_Q"], "Q split")
    want(c["max_decoder_Q"] <= 32 and c["prefill_Q"] == stock["prefill_Q"], "caps")
    # Later blocks may still be discarded by ordinary v5 dynamics, and the
    # sealed stock does this too, so this is an efficiency observation rather
    # than a legality failure: which prepaid parents had the block they opened
    # dropped later anyway.
    wasted = sorted({e["head_start"] for e in trace if e["phase"] == "prepay"}
                    & (set(c["discarded"]) | {b - 32 for b in c["discarded"]}))
    want(c["failure"] in (None, ""), "algorithm failure")
    # EOS identity is not re-derivable from receipts without the tokenizer; only
    # the delivered length and the cap are asserted here.
    want(0 < len(c["output_ids"]) <= CAP, "output length")

    # The candidate is a continuation of the same stock prefix up to its first
    # intervention; verify that control split directly from the two traces.
    first = next((i for i, e in enumerate(trace) if e["phase"] == "prepay"), len(trace))
    want(len(stock["trace"]) >= first, "prefix longer than stock")
    if len(stock["trace"]) >= first:
        want(all(json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
                 for a, b in zip(stock["trace"][:first], trace[:first], strict=True)),
             "prefix differs before intervention")

    # Every prepayment must be a pure capped writeback inside one admission and
    # the following tail OPEN must start from an empty dirty set.
    outstanding = None
    for i, e in enumerate(trace):
        if e["phase"] == "prepay":
            want(0 < e["q"] <= q, "prepay width")
            want(e["rows"] == e["head_rows"] == e["dirty_paid"] == e["dirty_before"][:q],
                 "prepay rows")
            want(not (e["sampled"] or e["updates"] or e["tail_rows"] or e["retired"]),
                 "prepay wrote a token")
            want(e["dirty_after"] == e["dirty_before"][e["q"]:], "prepay dirty delta")
            if outstanding is None:
                # First payment of a new admission: it must carry the original
                # tail signal raised after the preceding ordinary call.
                outstanding = e["signal_F"]
                want(trace[i - 1]["phase"] == "ordinary", "payment after a non-ordinary step")
                want(any(s["event"] == "signal" and s["kind"] == "tail"
                         and s["after_F"] == i and s["parent_start"] == e["head_start"]
                         and 0 < 4 * s["unresolved"] <= s["valid"] for s in c["signals"]),
                     "prepay lacks its tail signal")
            want(outstanding == e["signal_F"], "two signals in one admission")
        elif e.get("open", {}).get("kind") == "tail":
            want(not e["dirty_before"], "early OPEN with unpaid debt")
            outstanding = None

    want(all(e["q"] == 32 for e in trace
             if e.get("open", {}).get("kind") == "tail"), "tail OPEN width")
    want(outstanding is None, "unclosed admission")

    try:
        again = module.audit_pair(stock, c, q)
        want(again == row["audit"], f"audit_pair rerun {again} != {row['audit']}")
    except Exception as exc:                      # a failing audit is evidence
        problems.append(f"audit_pair raised {type(exc).__name__}: {exc}")

    return dict(lane=lane, index=index, ok=not problems, problems=problems,
                prepay_F=c["prepay_F"], prepay_Q=c["prepay_Q"],
                F=c["F"], Q=c["Q"], stock_F=stock["F"], stock_Q=stock["Q"],
                correct=c["correct"], stock_correct=stock["correct"],
                failure=c["failure"], output_len=len(c["output_ids"]),
                cap_hit=len(c["output_ids"]) == CAP,
                discarded=c["discarded"], discarded_tail_Q=c["discarded_tail_Q"],
                stock_discarded=stock["discarded"], wasted_prepaid_blocks=wasted,
                first_intervention_F=first + 1 if first < len(trace) else None)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--q", type=int, default=8, choices=(4, 8, 16))
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from experiments.t2t.serving_slots.ordered_p import llada_clean_open as module

    module_sha = digest(module.__file__)
    assert module_sha == args.source_sha256, f"module {module_sha} != expected"
    q, suite = args.q, f"llada-clean-open-q{args.q}-v1"

    report = dict(schema=f"llada-clean-open-q{q}-audit-v1", q=q,
                  source_sha256=module_sha, root=str(args.root), stock=str(args.stock), lanes={})
    bad = 0
    for lane in ("H0", "H4"):
        seal = load(args.stock / lane / f"q{q}/complete.json")
        reg = load(args.stock / lane / f"q{q}/registration.json")
        panel = load(args.root / lane / "complete.json")
        assert panel["source_sha256"] == module_sha, "panel written by another module"
        assert panel["stock_registration_sha256"] == \
            digest(args.stock / lane / f"q{q}/registration.json")
        assert panel["stock_seal_sha256"] == digest(args.stock / lane / f"q{q}/complete.json")
        assert panel["sample_sha256"] == reg["samples_sha256"]

        cases = {}
        for index in reg["indices"]:
            name = f"{index:02d}.json"
            path = args.root / lane / name
            assert digest(path) == panel["cases"][name], f"case digest changed: {lane}/{name}"
            row = load(path)
            stock = load(args.stock / lane / f"q{q}/{index:02d}-L.json")
            assert digest(args.stock / lane / f"q{q}/{index:02d}-L.json") == \
                seal["cases"][f"{index:02d}-L.json"], f"stock digest changed: {lane}/{index}"
            try:
                cases[index] = audit_case(row, stock, lane, index, module, q, suite)
            except Exception as exc:              # one broken case never stops the panel
                cases[index] = dict(lane=lane, index=index, ok=False,
                                    problems=[f"audit crashed: {type(exc).__name__}: {exc}"],
                                    prepay_F=0, prepay_Q=0, F=0, Q=0, stock_F=0, stock_Q=0,
                                    correct=False, stock_correct=False, failure=str(exc),
                                    output_len=0, cap_hit=False, first_intervention_F=None)
            bad += not cases[index]["ok"]
        assert len(cases) == 45, f"{lane}: {len(cases)} cases, expected 45"
        assert sorted(cases) == reg["indices"], f"{lane}: panel indices differ"
        report["lanes"][lane] = dict(
            cases=len(cases), failed=[i for i, c in cases.items() if not c["ok"]],
            prepay_F=sum(c["prepay_F"] for c in cases.values()),
            prepay_Q=sum(c["prepay_Q"] for c in cases.values()),
            correct=sum(c["correct"] for c in cases.values()),
            cap_hits=sum(c["cap_hit"] for c in cases.values()),
            delta_F=sum(c["F"] - c["stock_F"] for c in cases.values()),
            delta_Q=sum(c["Q"] - c["stock_Q"] for c in cases.values()),
            per_case=cases)
    report["failed_cases"] = bad
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    tmp.replace(args.out)
    print(json.dumps({lane: {k: v for k, v in d.items() if k != "per_case"}
                      for lane, d in report["lanes"].items()}, sort_keys=True))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
