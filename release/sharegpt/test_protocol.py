from hashlib import sha256
import json
from pathlib import Path

import pytest

from release import eval_manifest, sharegpt_workload
from release.sharegpt import report
from release.verify_sharegpt_pair import verify_phases


def test_selection_is_distinct_reproducible_and_checks_both_templates():
    def row(prompt):
        return {"conversations": [{"from": "human", "value": prompt},
                                  {"from": "gpt", "value": "reply"}]}

    rows = [row("repeat"), row("repeat"), row("second"), row("long"), row("[MASK]")]
    lengths = lambda s: (20, 900 if s == "long" else 24)
    a = sharegpt_workload.sample(rows, lengths, count=2, seed=5)
    assert sharegpt_workload.sample(rows, lengths, count=2, seed=5) == a
    assert {item["prompt"] for item in a[0]} == {"repeat", "second"}
    assert len(set(a[1])) == 2


def test_manifest_requires_byte_exact_pin(tmp_path, monkeypatch):
    rows = [{"task_id": f"sharegpt/{i}", "prompt": str(i),
             "seed": i, "reference": {"scoring": "not_applicable"}} for i in range(1024)]
    manifest = dict(schema=sharegpt_workload.SCHEMA, task="sharegpt", count=1024,
                    max_new_tokens=512, samples=rows, samples_sha256=sha256(
                        sharegpt_workload.canonical(rows)).hexdigest())
    file = tmp_path / "manifest.json"
    blob = sharegpt_workload.canonical(manifest)
    file.write_bytes(blob)
    monkeypatch.setenv("BDLM_SHAREGPT_MANIFEST_SHA256", sha256(blob).hexdigest())
    assert eval_manifest.checked(file, manifest)
    file.write_bytes(blob + b"\n")
    with pytest.raises(ValueError, match="same pinned manifest"):
        eval_manifest.checked(file, manifest)


def test_phase_accounting_for_mixed_only():
    zero = dict(forwards=0, cuda_ms=0., prompt_q=0, decode_q=0)
    mixed = dict(forwards=2, cuda_ms=12., prompt_q=3, decode_q=64)
    payload = {"schema": "sharegpt-forward-cuda/v1",
               "phases": {"prefill": zero.copy(), "decode": zero.copy(), "mixed": mixed}}
    assert verify_phases(payload)["mixed"] == mixed
    payload["phases"]["prefill"] = dict(forwards=1, cuda_ms=1., prompt_q=0, decode_q=32)
    with pytest.raises(ValueError, match="leaked rows"):
        verify_phases(payload)


def test_report_wont_publish_missing_pairs(tmp_path):
    with pytest.raises(ValueError, match="10 unverified pairs"):
        report.collect(tmp_path)
    partial = report.collect(tmp_path, allow_incomplete=True)
    assert "0/10" in report.markdown(partial)
    selection = json.loads(Path(__file__).with_name("selection.json").read_bytes())
    assert selection["count"] == len(set(selection["source_indexes"])) == 1024
