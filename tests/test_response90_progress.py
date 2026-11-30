import json

from tools.response90_path_progress import coverage


def test_live_checks_identity_and_never_counts_unfinished_output(tmp_path):
    panel = [dict(index=0, task_id="x", seed=42)]
    d = tmp_path / "paths"
    d.mkdir()
    f = d / "task-000-native.jsonl"
    h = dict(kind="header", task=panel[0], cap=1024, path="native")
    f.write_text(json.dumps(h) + "\n")
    assert coverage("gemma", [tmp_path], panel)["pending_files"] == 1
    with f.open("a") as stream:
        stream.write(json.dumps(dict(kind="terminal", terminal=True, reason="eos", large="x"*20000)) + "\n")
    assert coverage("gemma", [tmp_path], panel)["per_path"] == {"native": 1}
    h["cap"] = 768
    (d / "task-000-wrong.jsonl").write_text(json.dumps(h) + "\n")
    s = coverage("gemma", [tmp_path], panel)
    assert s["terminal_files"] == 1 and len(s["errors"]) == 1
