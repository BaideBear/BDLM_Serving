"""Fourth, ungated arm for the immutable stock-EOS paired screen on A800.

Place beside its pinned `floor_six.py`, `stock_agreement.py`, `paid_eval_parent.py`
and registered `native_span.py`. All heavy artifacts remain on the evidence host.
"""
import hashlib
import json
import sys
from pathlib import Path

import floor_six as base


def main():
    unmodified = base.build

    def build(board, q, floor):
        if floor != .5:
            raise ValueError("Only the preregistered .5 rule is tested")
        base.parent.EDITS += (
            ("*, agreement_type=Agreement):", "*, agreement_type=GateAgreement):"),
            ("first = match(arms)", "first = match(arms)\n"
             "        ref = run_arm(rt, torch, model, data, proc, controls, unmask, task, "
             "'apply', scoring, special, agreement_type=Agreement)\n"
             "        unrestricted = compare_gate(ref, arms['apply'], stable)"),
            ("index=index, task_id=task", "ungated=unrestricted, index=index, task_id=task"),
        )
        return unmodified(board, q, floor)

    def fixture(on_board):
        saved_fixture(on_board)
        from bdlm_serving.methods.t2t import paid_agreement
        from experiments.t2t.serving_slots.gemma_paid_agreement import Agreement
        import importlib.util

        name = "bdlm_serving.methods.t2t.native_span"
        source = Path(__file__).resolve().with_name("native_span.py")
        spec = importlib.util.spec_from_file_location(name, source)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert issubclass(mod.NativeSpanLedger, paid_agreement.EvidenceLedger)

        class GateAgreement(Agreement):
            def __init__(self, *, apply, excluded_ids, floor):
                super().__init__(apply=apply, excluded_ids=excluded_ids, floor=floor)
                self.ledger = mod.NativeSpanLedger(floor=floor)

        def compare_gate(ref, apply, stable):
            decisions = ref["agreement"]["observations"]
            first_cut = next((e for e in decisions if tuple(e["extra"]) !=
                              mod.inside_native_span(e["extra"], e["positions"], e["native"])), None)
            if first_cut is None:
                if stable(ref) != stable(apply):
                    raise RuntimeError("Unexposed restricted arm diverged from unrestricted arm")
            else:
                t = first_cut["tick"]
                actual = next(e for e in apply["agreement"]["observations"] if e["tick"] == t)
                kept = mod.inside_native_span(first_cut["extra"], first_cut["positions"], first_cut["native"])
                if (ref["trace"][:t] != apply["trace"][:t] or ref["decoder"][:t] != apply["decoder"][:t]
                        or any(actual[k] != first_cut[k] for k in ("block", "positions", "native", "proposals", "probabilities"))
                        or tuple(actual["extra"]) != kept
                        or set(ref["trace"][t]["admitted"]) - set(apply["trace"][t]["admitted"])
                        != set(first_cut["extra"]) - set(kept)
                        or not set(apply["trace"][t]["admitted"]) <= set(ref["trace"][t]["admitted"])):
                    raise RuntimeError("First restricted/unrestricted fork not explained by position gate")
            return dict(N=ref["N"], correct=ref["correct"], bill=ref["bill"],
                        output_sha256=hashlib.sha256(json.dumps(ref["ids"]).encode()).hexdigest(),
                        fork_tick=None if first_cut is None else first_cut["tick"])

        # The original harness builds an isolated namespace for its pinned worker.
        # Extend only that invocation; don't replace process-global builtins.
        def execute_worker(code, ns):
            ns.update(GateAgreement=GateAgreement, compare_gate=compare_gate)
            exec(code, ns)
        base.exec = execute_worker

    saved_fixture = base.parent.fixture
    base.build, base.parent.fixture = build, fixture
    base.main()


if __name__ == "__main__":
    main()
