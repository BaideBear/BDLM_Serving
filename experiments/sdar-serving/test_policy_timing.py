from hashlib import sha256
from importlib import import_module
import json

import pytest


t = import_module("experiments.sdar-serving.policy_timing")


@pytest.fixture(autouse=True)
def fixture_identity(monkeypatch):
    ids = [7]*32
    raw = json.dumps(dict(split="train", token_ids=ids, prompt_sha256=t.fingerprint(ids)))+"\n"
    monkeypatch.setattr(t, "INPUT_SHA", sha256(raw.encode()).hexdigest())


def profile(path, *, joint=False, model="sdar", eligible=True, drop=False):
    path.mkdir()
    cfg = dict(model=model, request_policy=t.POLICY, snapshot=t.JOINT if joint else t.HEAD,
               prompt_length=32, cap=512, runtime_row_limit=8192)
    digest = t.fingerprint(cfg)
    ids = [7]*32
    prompt = t.fingerprint(ids)
    def write(file, data):
        (path/file).write_text(json.dumps(data)+"\n")
    write("environment.json", dict(config=cfg, config_hash=digest, warmup=3, repeats=10, seed=20261203))
    write("terminal.json", dict(status="complete", config_hash=digest))
    write("input_manifest.jsonl", dict(split="train", token_ids=ids, prompt_sha256=prompt))
    q = 64 if joint else 32
    shape = dict(case_id="S-000", target_n=1, split="train", target_phase="joint" if joint else "head",
                 q_offers=[q], quoted_q=[q], quoted_S=q, quoted_tail=joint)
    write("shape_manifest.jsonl", shape)
    with (path/"raw_iterations.jsonl").open("w") as f:
        for i in range(12 if drop else 13):
            r = dict(shape, model_id=model, config_hash=digest, n_active=1, n_executed=1,
                     context="prompt32", physical_f=1, semantic_check="pass", actual_q=[q],
                     S_phys=q, admission_count=0, encoder_calls=0, T_fwd_ms=1.,
                     T_iter_ms=1000 if i < 3 else 10+i, phase=shape["target_phase"],
                     group_kinds=["head","tail"] if joint else ["head"], state_ids=[prompt+":anchor"],
                     transition_sha256="event", repeat_id=i, warmup=i < 3, status="measured")
            if joint:
                r["open_anchor"] = dict(preparation_steps=5, eligible_requests=[0],
                    gate_evidence=[dict(complete=True, fired=eligible, num=4, den=5)])
            print(json.dumps(r), file=f)
    return path


def test_cost_is_median_wall_over_ten_nonwarmup_repeats(tmp_path):
    h, j = profile(tmp_path/"h"), profile(tmp_path/"j", joint=True)
    doc = t.assemble([h, j], {1})
    assert [s["p50_ms"] for s in doc["samples"]] == [17.5,17.5]
    assert doc["service_validated"] is False and doc["blocked"] == []
    out = tmp_path/"table"
    out.write_text(json.dumps(doc))
    loaded = t.load_policy_time(out, sha256(out.read_bytes()).hexdigest())
    assert loaded.slice_for(1).keys == (32,64)
    with pytest.raises(ValueError, match="digest"):
        t.load_policy_time(out, "wrong")
    with pytest.raises(ValueError, match="missing head or legal"):
        t.assemble([h], {1})
    with pytest.raises(ValueError, match="duplicate timing"):
        t.assemble([h, j, j], {1})


@pytest.mark.parametrize("kwargs,reason", [
    (dict(joint=True, eligible=False), "open witness"),
    (dict(drop=True), "missing iterations"),
    (dict(model="llada21"), "sealed SDAR"),
])
def test_reject_foreign_or_incomplete_source(tmp_path, kwargs, reason):
    with pytest.raises(ValueError, match=reason):
        t.read_profile(profile(tmp_path/"bad", **kwargs))
