"""Local, non-executing adapter tests. Candidate strings are always inert data."""

import ast
from copy import deepcopy
import gzip
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from release.other_scoring import adapters as a
from release.other_scoring import sources as s
from release.other_scoring.__main__ import main


def seal(manifest):
    manifest["samples_sha256"] = s.sha256(s.json_bytes(manifest["samples"]))
    manifest["task_ids_sha256"] = s.sha256(
        s.json_bytes([sample["task_id"] for sample in manifest["samples"]])
    )
    return manifest


@pytest.fixture(params=list(a.TASKS))
def workload(request):
    task = request.param
    samples = []
    for i in range(a.TASKS[task]["count"]):
        if task == "humaneval":
            source_id = task_id = f"HumanEval/{i}"
            prompt = f"def example_{i}():\n"
            ref = {"task_id": task_id, "prompt": prompt, "entry_point": f"example_{i}",
                   "canonical_solution": "    return 1\n", "test": "def check(fn): pass"}
        elif task == "mbpp":
            source_id = i + 11
            task_id, prompt = f"mbpp/{source_id}", f"MBPP fixture {source_id}\n[BEGIN]\n"
            ref = {"task_id": source_id, "text": f"fixture {source_id}",
                   "code": "def example(): return 1",
                   "test_list": ["assert example() == 1"] * 3, "test_setup_code": ""}
        else:
            source_id = 1000 + i
            task_id, prompt = f"ifeval/{source_id}", f"  IFEval fixture {i}\n\n"
            ref = {"key": source_id, "prompt": prompt,
                   "instruction_id_list": ["fixture:instruction"], "kwargs": [{}]}
        samples.append({"index": i, "source_id": source_id, "task_id": task_id,
                        "prompt": prompt, "prompt_sha256": s.sha256(prompt.encode()),
                        "reference": ref, "seed": 17000 + i,
                        "fewshot_ids": [2, 3, 4] if task == "mbpp" else []})
    return seal({"schema": a.SCHEMA, "task": task, **a.TASKS[task],
                 "source_lock_sha256": s.LOCK_SHA256, "samples": samples,
                 "generation_limit": 512, "reference_usage": "offline scoring only"})


def outputs(manifest, completion=""):
    return [{"task_id": sample["task_id"], "completion": completion}
            for sample in manifest["samples"]]


def test_complete_unique_requests_have_no_scoring_references(workload):
    a.validate_manifest(workload)
    requests = a.requests(workload)
    assert len(requests) == a.TASKS[workload["task"]]["count"]
    assert len({r["task_id"] for r in requests}) == len(requests)
    assert all(set(r) == {"task_id", "prompt", "prompt_sha256", "seed"} for r in requests)


@pytest.mark.parametrize("case", [
    "missing", "duplicate", "unknown", "null", "not-object", "wrong-prompt", "repeat-index",
])
def test_reject_invalid_first_pass(workload, case):
    rows = outputs(workload)
    if case == "missing":
        rows.pop()
    elif case == "duplicate":
        rows.append(rows[0])
    elif case == "unknown":
        rows[0]["task_id"] = "unknown/task"
    elif case == "null":
        rows[0]["completion"] = None
    elif case == "not-object":
        rows[0] = "invalid"
    elif case == "wrong-prompt":
        rows[0]["prompt_sha256"] = "0" * 64
    else:
        rows[0]["request_index"] = workload["count"]
    with pytest.raises(ValueError):
        a.align_outputs(workload, rows)


def test_empty_failure_and_raw_whitespace_are_preserved(workload):
    rows = outputs(workload)
    rows[0]["completion"] = "\r\n  ```python\nnot repaired\n```\n\n"
    aligned = a.align_outputs(workload, list(reversed(rows)))
    assert aligned[0] == rows[0]["completion"]
    assert aligned[1:] == [""] * (workload["count"] - 1)
    payload = a.scoring_payload(workload["task"], workload, list(reversed(rows)))
    if workload["task"] == "humaneval":
        assert payload["samples"][0] == {"task_id": "HumanEval/0", "completion": aligned[0]}
        assert workload["samples"][0]["prompt"] not in payload["samples"][0]["completion"]
    elif workload["task"] == "mbpp":
        assert payload["predictions"] == [[c] for c in aligned]
        assert payload["references"] == [
            "\n".join(sample["reference"]["test_list"]) for sample in workload["samples"]
        ]
    else:
        assert payload["responses"][0] == {
            "prompt": workload["samples"][0]["prompt"], "response": aligned[0],
        }


@pytest.mark.parametrize("case", ["short", "reorder", "seed", "hash", "reference", "fewshot", "lock"])
def test_manifest_validation(workload, case):
    manifest = deepcopy(workload)
    if case == "short":
        manifest["samples"].pop()
    elif case == "reorder":
        manifest["samples"].reverse()
    elif case == "seed":
        manifest["samples"][0]["seed"] = True
    elif case == "hash":
        manifest["samples"][0]["prompt_sha256"] = "0" * 64
    elif case == "reference":
        manifest["samples"][0]["reference"] = "not original object"
    elif case == "fewshot":
        manifest["samples"][0]["fewshot_ids"] = [999]
    else:
        manifest["source_lock_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        a.validate_manifest(manifest)


def test_ifeval_duplicate_prompt_is_rejected():
    # Its official reader builds a dict keyed by prompt; duplicates would lose data.
    task = "ifeval"
    manifest = {"schema": a.SCHEMA, "task": task, **a.TASKS[task],
                "source_lock_sha256": s.LOCK_SHA256, "generation_limit": 512,
                "reference_usage": "offline scoring only", "samples": []}
    for i in range(541):
        ref = {"key": i, "prompt": "same prompt", "instruction_id_list": ["x"], "kwargs": [{}]}
        manifest["samples"].append({
            "index": i, "task_id": f"ifeval/{i}", "source_id": i,
            "prompt": ref["prompt"], "prompt_sha256": s.sha256(ref["prompt"].encode()),
            "reference": ref, "seed": 17000 + i, "fewshot_ids": [],
        })
    seal(manifest)
    with pytest.raises(ValueError, match="duplicate IFEval prompt"):
        a.validate_manifest(manifest)


def test_literal_fewshots_never_execute_module_or_dynamic_return(tmp_path):
    sentinel = tmp_path / "must-not-exist"
    literals = [{"task_id": i} for i in (2, 3, 4)]
    raw = (f"raise RuntimeError('must never import this module')\n"
           f"def list_fewshot_samples():\n    return {literals!r}\n").encode()
    assert a.fewshot_literals(raw) == literals
    raw = (f"def list_fewshot_samples():\n"
           f"    return __import__('pathlib').Path({str(sentinel)!r}).touch()\n").encode()
    with pytest.raises(ValueError):
        a.fewshot_literals(raw)
    assert not sentinel.exists()


@pytest.mark.parametrize("raw", [
    b'{"x": 1, "x": 2}', b'{"x": NaN}', b'{"x": Infinity}', b'not json',
])
def test_reject_ambiguous_or_nonfinite_json(raw):
    with pytest.raises(ValueError):
        s.parse_json(raw)


@pytest.mark.parametrize("name", ["../x", "/abs", "x/../y", "x//y", "x\\y", "x/./y"])
def test_reject_asset_path_escape(name):
    with pytest.raises(ValueError):
        s.relative_path(name)


def test_source_lock_pins_all_upstreams():
    lock = s.load_lock()
    assert s.sha256(s.LOCK_PATH.read_bytes()) == s.LOCK_SHA256
    assert len(lock["assets"]) == 28
    assert lock["repositories"]["lm_eval"] == {
        "revision": "ad3f4d0cad1cfcdb815f1e795f7947e49ed9f2e9", "tag": "v0.4.9.2",
    }
    for name, pin in lock["assets"].items():
        assert lock["repositories"][pin["repository"]]["revision"] in pin["url"]
        assert len(pin["sha256"]) == 64
        assert pin["bytes"] >= 0  # Upstream human_eval/__init__.py is an empty file.


def test_fetch_is_explicit_hash_checked_and_never_imports(tmp_path, monkeypatch):
    raw = b"raise RuntimeError('this source must never execute')\n"
    name = "repository/dangerous.py"
    lock = {"schema": "other-scoring-sources/v1", "assets": {
        name: {"url": "https://example.invalid/source", "sha256": s.sha256(raw), "bytes": len(raw)}
    }}
    monkeypatch.setattr(s, "load_lock", lambda: lock)
    monkeypatch.setattr(s, "urlopen", lambda *args, **kwargs: io.BytesIO(raw))
    root = tmp_path / "sources"
    assert s.fetch_sources(root)["verified_assets"] == 1
    assert (root / name).read_bytes() == raw
    with pytest.raises(FileExistsError):
        s.fetch_sources(root)
    (root / name).write_bytes(raw + b"# corruption")
    with pytest.raises(ValueError, match="SHA-256"):
        s.VerifiedSources(root)


def test_package_import_needs_no_model_or_upstream_modules():
    repo = Path(__file__).resolve().parents[2]
    code = (
        "import sys; import release.other_scoring; "
        "assert not any(m in sys.modules for m in "
        "('torch', 'human_eval', 'lm_eval', 'evaluate', 'instruction_following_eval'))"
    )
    subprocess.run([sys.executable, "-c", code], cwd=repo, check=True)


def test_cli_has_no_execution_command():
    with pytest.raises(SystemExit) as error:
        main(["score"])
    assert error.value.code == 2


@pytest.fixture(scope="module")
def real_sources():
    root = os.environ.get("OTHER_SCORING_SOURCE_DIR")
    if not root:
        pytest.skip("set OTHER_SCORING_SOURCE_DIR for pinned real-source contract tests")
    return Path(root).resolve()


@pytest.fixture(params=list(a.TASKS))
def real_workload(real_sources, request):
    return real_sources, a.build_manifest(request.param, real_sources)


def test_real_sources_prompt_and_split_contract(real_workload):
    root, manifest = real_workload
    store = s.VerifiedSources(root)
    task = manifest["task"]
    assert a.build_manifest(task, root) == manifest
    if task == "humaneval":
        docs = store.records(a.HUMAN_DATA)
        assert [row["task_id"] for row in manifest["samples"]] == [
            f"HumanEval/{i}" for i in range(164)
        ]
        assert [row["prompt"] for row in manifest["samples"]] == [d["prompt"] for d in docs]
    elif task == "mbpp":
        assert [row["source_id"] for row in manifest["samples"]] == list(range(11, 511))
        examples = a.fewshot_literals(store.raw(a.MBPP_UTILS))
        assert [e["task_id"] for e in examples] == [2, 3, 4]
        prompt = manifest["samples"][0]["prompt"]
        assert prompt.count("[BEGIN]\n") == 4
        assert prompt.count("[DONE]") == 3
        for example in examples:
            assert example["code"] in prompt  # Retain upstream CRLF and trailing spaces.
    else:
        assert manifest["split"] == "train" and manifest["count"] == 541
        docs = store.records(a.IFEVAL_DATA)
        assert [r["prompt"] for r in manifest["samples"]] == [d["prompt"] for d in docs]
        assert [r["reference"] for r in manifest["samples"]] == docs


def test_pinned_official_entrypoint_signatures_without_importing(real_sources):
    store = s.VerifiedSources(real_sources)

    def function(path, name):
        tree = ast.parse(store.raw(path))
        return next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == name)

    human = function("human_eval/human_eval/evaluation.py", "evaluate_functional_correctness")
    assert [arg.arg for arg in human.args.args] == [
        "sample_file", "k", "n_workers", "timeout", "problem_file",
    ]
    mbpp = function(a.MBPP_UTILS, "pass_at_1")
    assert [arg.arg for arg in mbpp.args.args] == ["references", "predictions"]
    # Verify that the selected upstream function passes k=[1]; do not execute it.
    calls = [node for node in ast.walk(mbpp) if isinstance(node, ast.Call)]
    assert any(keyword.arg == "k" and ast.literal_eval(keyword.value) == [1]
               for call in calls for keyword in call.keywords if keyword.arg == "k")
    reader = function(
        "google_research/instruction_following_eval/evaluation_lib.py",
        "read_prompt_to_response_dict",
    )
    fields = [node.slice.value for node in ast.walk(reader)
              if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)]
    assert "prompt" in fields and "response" in fields


def test_real_bundle_cli_roundtrip_without_executing_candidates(real_workload, tmp_path, capsys):
    root, manifest = real_workload
    task = manifest["task"]
    manifest_path = tmp_path / "manifest.json"
    main(["freeze", "--task", task, "--source-dir", str(root), "--output", str(manifest_path)])
    frozen = json.loads(capsys.readouterr().out)
    assert a.load_manifest(manifest_path, root, frozen["manifest_sha256"]) == manifest
    sentinel = tmp_path / "candidate-was-executed"
    candidate = f"__import__('pathlib').Path({str(sentinel)!r}).touch()\n"
    rows = outputs(manifest, candidate)
    rows[-1]["completion"] = ""
    output_path = tmp_path / "first-pass.jsonl"
    output_path.write_bytes(a._jsonl_bytes(list(reversed(rows))))
    bundle_dir = tmp_path / "bundle"
    main(["prepare", "--manifest", str(manifest_path), "--source-dir", str(root),
          "--sha256", frozen["manifest_sha256"], "--outputs", str(output_path),
          "--destination", str(bundle_dir)])
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "prepared_not_scored"
    assert receipt["count"] == a.TASKS[task]["count"]
    assert receipt["first_pass_sha256"] == s.sha256(output_path.read_bytes())
    assert "accuracy" not in receipt and "pass@1" not in receipt
    for name, pin in receipt["files"].items():
        raw = (bundle_dir / name).read_bytes()
        assert (len(raw), s.sha256(raw)) == (pin["bytes"], pin["sha256"])
    if task == "humaneval":
        prepared = s.jsonl((bundle_dir / "samples.jsonl").read_bytes())
        assert prepared[0]["completion"] == candidate and prepared[-1]["completion"] == ""
        assert receipt["invocation"]["kwargs"]["k"] == [1]
        assert (bundle_dir / "problems.jsonl.gz").read_bytes() == (root / a.HUMAN_DATA).read_bytes()
        assert len(s.jsonl(gzip.decompress((bundle_dir / "problems.jsonl.gz").read_bytes()))) == 164
    elif task == "mbpp":
        prepared = s.parse_json((bundle_dir / "code_eval_inputs.json").read_bytes())
        assert prepared["predictions"] == [[r["completion"]] for r in rows]
        assert prepared["references"] == [
            "\n".join(sample["reference"]["test_list"]) for sample in manifest["samples"]
        ]
    else:
        prepared = s.jsonl((bundle_dir / "responses.jsonl").read_bytes())
        assert prepared[0] == {"prompt": manifest["samples"][0]["prompt"], "response": candidate}
        assert (bundle_dir / "input_data.jsonl").read_bytes() == (root / a.IFEVAL_DATA).read_bytes()
        assert len(receipt["invocation"]["metrics"]) == 4
    assert not sentinel.exists()
    with pytest.raises(FileExistsError):
        a.prepare_bundle(manifest_path, root, output_path, bundle_dir)


def test_resealed_manifest_cannot_replace_official_inputs(real_workload, tmp_path):
    root, manifest = real_workload
    manifest["samples"][0]["reference"]["extra"] = "replacement reference"
    seal(manifest)
    path = tmp_path / "manifest.json"
    s.write_new(path, manifest)
    with pytest.raises(ValueError, match="pinned upstream"):
        a.load_manifest(path, root)


def test_source_tampering_rejected_before_any_scorer_import(real_sources, tmp_path):
    copy = tmp_path / "sources"
    shutil.copytree(real_sources, copy)
    source = copy / "hf_code_eval/code_eval.py"
    source.write_bytes(source.read_bytes() + b"\n# altered\n")
    with pytest.raises(ValueError, match="source SHA-256"):
        a.build_manifest("mbpp", copy)
