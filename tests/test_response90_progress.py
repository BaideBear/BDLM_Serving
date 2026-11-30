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
    (tmp_path/"INVALIDATED.json").write_text("{}")
    excluded = coverage("gemma", [tmp_path], panel)
    assert excluded["terminal_files"] == 0 and excluded["excluded_paths"] == [str(tmp_path)]


def test_llada_only_excludes_invalidated_path(tmp_path):
    panel = [dict(index=0, task_id="x", seed=42)]
    for path in ("native", "uniform"):
        d = tmp_path/path
        d.mkdir()
        rows = [dict(kind="start", cap=512, path=path, **panel[0]), dict(kind="end", done=True)]
        (d/"00.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
    (tmp_path/"native/INVALIDATED.json").write_text("{}")
    assert coverage("llada21", [tmp_path], panel)["per_path"] == {"uniform": 1}
