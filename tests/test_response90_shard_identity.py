import json

from experiments.t2t.serving_slots.response90 import gemma_audit as audit


def test_wrong_worker_or_wrong_question_cannot_count_as_finished(tmp_path):
    path = tmp_path / "task-003-flow_w2.jsonl"
    task = dict(index=3, dataset="test", task_id="003", seed=17003)
    identity = dict(pid=42, backend_sha256="r3")
    header = dict(kind="header", mask_id=0, task=task, path="flow_w2", cap=1024, identity=identity)
    bill = dict.fromkeys(audit.COUNTERS, 0)
    terminal = dict(kind="terminal", decisions=0, reason="eos", mother_bill=bill,
                    output_ids=[1], output_ids_sha256=audit.digest([1]), final_non_special=0, score=False)
    path.write_text("\n".join(map(json.dumps, [header, terminal])) + "\n")
    for ident, question, expected_error in [
            (identity, task, None),
            (dict(identity, pid=41), task, "header identity"),
            (dict(identity, backend_sha256="r2"), task, "header identity"),
            (identity, dict(task, seed=83), "task identity")]:
        errors = []
        result = audit.audit_path(path, 3, "flow_w2", errors, manifest_identity=ident, manifest_task=question)
        if expected_error is None:
            assert result and not errors
        else:
            assert result is None and len(errors) == 1 and expected_error in errors[0]
