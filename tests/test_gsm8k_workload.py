"""CPU contracts; the optional real-input test uses the pinned official scorer."""

import copy
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import pytest

from release import gsm8k_workload as gsm


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    # Synthetic source tests retain the real split sizes. Only source byte pins
    # are replaced; production downloads and official scorer are never mocked
    # as evidence of upstream agreement.
    pins = {}
    for split, count in (("train", gsm.TRAIN_COUNT), ("test", gsm.TEST_COUNT)):
        rows = [{"question": f"{split} question {i}?",
                 "answer": f"{split} reasoning {i}.\n#### {i}"} for i in range(count)]
        raw = b"".join(gsm._json_bytes(row) + b"\n" for row in rows)
        (tmp_path / f"{split}.jsonl").write_bytes(raw)
        pins[f"{split}.jsonl"] = gsm.sha256_bytes(raw)
    monkeypatch.setattr(gsm, "SOURCE_SHA256", pins)
    return tmp_path, gsm.build_manifest(tmp_path)


def reseal(manifest):
    manifest["samples_sha256"] = gsm.sha256_bytes(gsm._json_bytes(manifest["samples"]))
    manifest["task_ids_sha256"] = gsm.sha256_bytes(
        gsm._json_bytes([s["task_id"] for s in manifest["samples"]])
    )


def test_all_unique_ordered_reproducible(frozen):
    root, manifest = frozen
    assert manifest == gsm.build_manifest(root)
    rows = manifest["samples"]
    assert len(rows) == len({r["task_id"] for r in rows}) == 1319
    assert [r["index"] for r in rows] == list(range(1319))
    assert (rows[0]["task_id"], rows[-1]["task_id"]) == (
        "gsm8k/test/0000", "gsm8k/test/1318"
    )
    assert [r["seed"] for r in rows] == list(range(17000, 18319))
    rng = random.Random(1234)
    for row in rows:
        indices = rng.sample(range(7473), 5)
        assert row["fewshot_ids"] == [f"gsm8k/train/{i:04d}" for i in indices]
        assert row["prompt"].count("Question:") == 6
        assert row["reference"] not in row["prompt"]
    assert manifest["generation"]["max_new_tokens"] == 512
    assert not any("measurement" in k or "queue" in k for k in manifest)


def test_render_exact_text_and_no_query_answer():
    shots = [{"question": f"q{i}", "answer": f"work{i}\n#### {i}"} for i in range(5)]
    expected = "\n\n".join(
        f"Question: q{i}\nAnswer: work{i}\n#### {i}" for i in range(5)
    ) + "\n\nQuestion: query\nAnswer: " + gsm.ANSWER_INSTRUCTION
    assert gsm.render_prompt("query", shots) == expected
    assert gsm.render_prompt("é 中文", shots).endswith(
        "Question: é 中文\nAnswer: " + gsm.ANSWER_INSTRUCTION
    )


@pytest.mark.parametrize("question,shots", [
    ("", []), ("q", []), ("q", [{}] * 4), ("q", [{}] * 6),
    ("q", [{"question": "q", "answer": ""}] * 5),
    ("\x00", [{"question": "q", "answer": "#### 1"}] * 5),
])
def test_render_rejects_bad_inputs(question, shots):
    with pytest.raises(ValueError):
        gsm.render_prompt(question, shots)


@pytest.mark.parametrize("mutation", [
    lambda m: m["samples"].pop(),
    lambda m: m["samples"].append(m["samples"][0]),
    lambda m: m["samples"].reverse(),
    lambda m: m["samples"][1].update(task_id=m["samples"][0]["task_id"]),
    lambda m: m["samples"][0].update(seed=True),
    lambda m: m["samples"][0].update(index=False),
    lambda m: m["samples"][0].update(seed=17001),
    lambda m: m["samples"][0].update(prompt="tampered"),
    lambda m: m["samples"][0].update(prompt_sha256="0" * 64),
    lambda m: m["samples"][0].update(reference=None),
    lambda m: m["samples"][0].update(reference=""),
    lambda m: m["samples"][0].update(fewshot_ids=["gsm8k/test/0000"] * 5),
    lambda m: m.update(unique_count=1319.0),
    lambda m: m["generation"].update(max_new_tokens=256),
    lambda m: m["sources"]["train.jsonl"].update(sha256="0" * 64),
    lambda m: m["scorer"].update(sha256="0" * 64),
    lambda m: m.update(samples_sha256="0" * 64),
    lambda m: m.update(task_ids_sha256="0" * 64),
])
def test_manifest_rejects_corruption(frozen, mutation):
    _, original = frozen
    manifest = copy.deepcopy(original)
    mutation(manifest)
    with pytest.raises(ValueError):
        gsm.validate_manifest(manifest)


def test_source_hash_and_split_validation(frozen):
    root, _ = frozen
    with pytest.raises(ValueError, match="split"):
        gsm.read_split(root / "test.jsonl", "validation")
    with (root / "test.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        gsm.build_manifest(root)


def test_returned_metadata_cannot_mutate_protocol_constants(frozen):
    root, manifest = frozen
    manifest["generation"]["until"].append("injected stop")
    assert "injected stop" not in gsm.GENERATION["until"]
    with pytest.raises(ValueError, match="generation"):
        gsm.validate_manifest(manifest)
    assert gsm.build_manifest(root)["generation"] == gsm.GENERATION


def test_source_count_and_fields(frozen, monkeypatch):
    root, _ = frozen
    path = root / "train.jsonl"
    raw = path.read_bytes().splitlines()
    for rows, message in (
        (raw[:-1], "documents"),
        ([b'{"question": 7, "answer": "a"}'] + raw[1:], "question"),
        ([b'{"question": "q", "answer": "a", "extra": 1}'] + raw[1:], "expected"),
    ):
        data = b"\n".join(rows) + b"\n"
        path.write_bytes(data)
        monkeypatch.setitem(gsm.SOURCE_SHA256, "train.jsonl", gsm.sha256_bytes(data))
        with pytest.raises(ValueError, match=message):
            gsm.read_split(path, "train")


def test_load_verifies_file_and_reconstructs_sources(frozen):
    root, manifest = frozen
    path = root / "manifest.json"
    digest = gsm._write_new(path, manifest)
    assert gsm.load_manifest(path, digest) == manifest
    with pytest.raises(FileExistsError):
        gsm._write_new(path, manifest)
    with pytest.raises(ValueError, match="file SHA-256"):
        gsm.load_manifest(path, "0" * 64)
    # Even a re-sealed manifest cannot replace a reference or rendered text.
    manifest["samples"][0]["reference"] = "modified answer\n#### 9"
    reseal(manifest)
    path.write_bytes(gsm._json_bytes(manifest))
    with pytest.raises(ValueError, match="source rendering"):
        gsm.load_manifest(path)
    manifest["samples"][0]["prompt"] = "altered\nAnswer: " + gsm.ANSWER_INSTRUCTION
    manifest["samples"][0]["prompt_sha256"] = gsm.sha256_bytes(
        manifest["samples"][0]["prompt"].encode()
    )
    reseal(manifest)
    path.write_bytes(gsm._json_bytes(manifest))
    with pytest.raises(ValueError, match="source rendering"):
        gsm.load_manifest(path)


def test_requests_never_load_scorer_or_include_reference(frozen, monkeypatch):
    root, manifest = frozen
    def forbidden(*args, **kwargs):
        raise AssertionError("scorer imported on the input/inference path")
    monkeypatch.setattr(gsm, "load_official_scorer", forbidden)
    path = root / "manifest.json"
    gsm._write_new(path, manifest)
    requests = list(gsm.iter_requests(gsm.load_manifest(path)))
    assert len(requests) == 1319
    assert set(requests[0]) == {"task_id", "prompt", "seed", "prompt_sha256"}
    assert not (root / "dataset.py").exists()


@pytest.mark.parametrize("raw", [
    b'{"a": 1, "a": 2}', b'{"a": NaN}', b'{"a": Infinity}',
    b'{"a": -Infinity}', b'not-json',
])
def test_invalid_json(raw):
    with pytest.raises(ValueError):
        gsm._read_json(raw)


def test_scorer_hash_checked_before_execution(tmp_path):
    path = tmp_path / "dataset.py"
    path.write_text("raise AssertionError('unverified code was executed')\n")
    with pytest.raises(ValueError, match="official dataset.py SHA-256"):
        gsm.load_official_scorer(path)


@pytest.mark.parametrize("case", ["missing", "duplicate", "unknown", "null", "not-object"])
def test_offline_rejects_bad_coverage_before_import(frozen, monkeypatch, case):
    _, manifest = frozen
    outputs = [{"task_id": s["task_id"], "completion": ""} for s in manifest["samples"]]
    if case == "missing":
        outputs.pop()
    elif case == "duplicate":
        outputs.append(outputs[0])
    elif case == "unknown":
        outputs[0]["task_id"] = "gsm8k/test/9999"
    elif case == "null":
        outputs[0]["completion"] = None
    else:
        outputs[0] = "not an object"
    def forbidden(*args):
        raise AssertionError("must validate coverage before importing scorer")
    monkeypatch.setattr(gsm, "load_official_scorer", forbidden)
    with pytest.raises(ValueError):
        gsm.score_offline(manifest, outputs, "unused.py")


def test_offline_glue_calls_official_entrypoint_for_every_id(frozen, monkeypatch):
    _, manifest = frozen
    calls = []
    def upstream_spy(completion, example):
        calls.append((completion, example))
        return len(calls) == 1
    monkeypatch.setattr(gsm, "load_official_scorer", lambda path: upstream_spy)
    outputs = [{"task_id": s["task_id"], "completion": ""} for s in manifest["samples"]]
    report = gsm.score_offline(manifest, reversed(outputs), "unused.py")
    assert len(calls) == 1319
    assert calls == [("", {"answer": s["reference"]}) for s in manifest["samples"]]
    assert report["count"] == 1319
    assert report["correct"] == 1
    assert report["accuracy"] == 1 / 1319
    assert [r["task_id"] for r in report["results"]] == [
        s["task_id"] for s in manifest["samples"]
    ]


def test_import_has_no_torch_or_scorer_dependency():
    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; from release import gsm8k_workload; "
        "assert 'torch' not in sys.modules; "
        "assert '_gsm8k_official_dataset' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True)


@pytest.mark.skipif(not os.environ.get("GSM8K_INPUT_DIR"), reason="pinned real sources not supplied")
def test_real_inputs_and_official_offline_scoring(tmp_path, capsys):
    root = Path(os.environ["GSM8K_INPUT_DIR"])
    manifest = gsm.load_manifest(root / "manifest.json")
    official = gsm.load_official_scorer(root / "dataset.py")
    # Exercise upstream behavior directly; no local extraction/normalization.
    cases = [
        ("#### 1,234", "#### 1234", True),
        ("#### 42", "#### 42", True),
        ("answer: 42", "#### 42", False),
        ("#### 42.0", "#### 42", False),
        ("#### 42.", "#### 42", False),
        ("#### 1 then #### 42", "#### 42", False),
        ("", "#### 42", False),
        ("#### -3", "#### -3", True),
    ]
    for completion, reference, expected in cases:
        assert official(completion, {"answer": reference}) is expected
    outputs = [{"task_id": s["task_id"], "completion": s["reference"]}
               for s in manifest["samples"]]
    assert gsm.score_offline(manifest, outputs, root / "dataset.py")["correct"] == 1319
    outputs[0]["completion"] = ""
    report = gsm.score_offline(manifest, outputs, root / "dataset.py")
    assert (report["count"], report["correct"]) == (1319, 1318)
    output_path = tmp_path / "first-pass.jsonl"
    output_path.write_bytes(b"".join(gsm._json_bytes(row) + b"\n" for row in outputs))
    score_path = tmp_path / "score.json"
    gsm.main(["score", "--manifest", str(root / "manifest.json"),
              "--outputs", str(output_path), "--scorer", str(root / "dataset.py"),
              "--output", str(score_path)])
    saved = json.loads(score_path.read_text())
    assert (saved["count"], saved["correct"]) == (1319, 1318)
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["command"] == "score"
