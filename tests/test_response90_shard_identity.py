import json

import pytest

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


def test_replacement_uses_only_assigned_questions_from_matching_code(tmp_path):
    base = tmp_path/"main"
    patch = tmp_path/"replacement"
    (base/"paths").mkdir(parents=True)
    patch.mkdir()
    ident = dict(source_sha256="src", backend_sha256="r3", checkpoint_manifest_sha256="ckpt",
                 samples_sha256="data", model="gemma", torch="torch", cap=1024, paths=["flow_w2"], pid=1)
    tasks = [dict(index=i, task_id=f"t{i}", dataset="test", seed=17000+i) for i in (0, 1)]
    original = dict(identity=ident, tasks=tasks, paths=["flow_w2"], cap=1024)
    seen = {(t["index"], "flow_w2"): (base/"paths"/f"{t['index']}.jsonl", ident, t) for t in tasks}
    replacement = dict(original, identity=dict(ident, pid=2, gpu=0), tasks=tasks[:1])

    def write(m):
        (patch/"manifest.json").write_text(json.dumps(m))

    write(replacement)
    audit.bind_replacement(seen.copy(), original, patch, {0})
    for manifest, ids, error in (
        (dict(replacement, identity=dict(ident, backend_sha256="r2")), {0}, "code identity"),
        (dict(replacement, tasks=[dict(tasks[0], seed=5)]), {0}, "question/seed"),
        (replacement, {0, 1}, "task assignment"),
        (dict(replacement, tasks=[tasks[0], tasks[0]]), {0}, "task assignment"),
    ):
        write(manifest)
        with pytest.raises(ValueError, match=error):
            audit.bind_replacement(seen.copy(), original, patch, ids)
    write(replacement)
    orig = seen[0, "flow_w2"][0]
    orig.touch()
    with pytest.raises(ValueError, match="still contains"):
        audit.bind_replacement(seen, original, patch, {0})
    orig.unlink()
    audit.bind_replacement(seen, original, patch, {0})
    assert seen[0, "flow_w2"] == (patch/"paths"/orig.name, replacement["identity"], tasks[0])
    assert seen[1, "flow_w2"][0].parent == base/"paths"
