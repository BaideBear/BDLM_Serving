import copy
from hashlib import sha256
from importlib import import_module
import json

import pytest

exporter = import_module("experiments.sdar-serving.atlas_export")
ENTRY = dict(index=0, cohort="frozen90", dataset="gsm8k", task_id="a",
             input_sha256="ids", seed=1)


def records(path):
    stock = path == "flow2"
    menu = [4, 8, 16, 32, 64] if stock else [4, 8, 16, 32]
    state = dict(head=32, valid=32, M=9, U=3, D=5, menu=menu)
    probes = [dict(F=1, Q=q, offer=q, M2T=1, M2T_in_cap=1, padding_M2T=0,
                   updates=[[35, 7, 8]], dN=0, T2T=0) for q in menu]
    m = dict(F=1, Q=64 if stock else 32, M2T=2, M2T_in_cap=1, padding_M2T=1,
             done=False, head_before=0, head_after=32)
    second = dict(m, done=True, head_before=32, head_after=64)
    start = dict(ENTRY, kind="start", path=path)
    summary = dict(kind="summary", path=path, status="complete", F=2, Q=2*m["Q"],
                   M2T=4, M2T_in_cap=2, padding_M2T=2, probe_F=len(menu),
                   probe_Q=sum(menu), output_ids=[3, 9])
    if stock:
        return [start, dict(kind="source"),
                dict(kind="decision", path=path, variant="stock_w2_sdar", state=state,
                     scan=probes, mother=m, terminal=False),
                dict(kind="decision", path=path, variant="stock_w2_sdar", state=None,
                     scan=[], mother=second, terminal=True), summary]
    return [start, dict(kind="bootstrap_mother", path=path, state=dict(state, head=0),
                        scan=[], mother=m),
            dict(kind="decision", path=path, state=state, scan=probes, mother=second), summary]


def parse(tmp_path, rows):
    f = tmp_path / "raw.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return exporter.compact(f, ENTRY, rows[0]["path"], [9])[0]


@pytest.mark.parametrize("path,count", [("flow2", 5), ("native", 4), ("uniform", 4)])
def test_counts_only_same_state_probes(tmp_path, path, count):
    out = parse(tmp_path, records(path))
    assert out[4] == "eos"
    state, = out[-1]
    assert state[1:3] == [32, [32, 9, 3, 5]]
    assert len(state[7]) == count
    assert all(arm[0:3] == [1, 1, 0] for arm in state[7])


def test_incomplete_or_misaligned_rows_are_rejected(tmp_path):
    rows = records("flow2")
    for change in ("missing64", "head", "bill", "receipt"):
        src = copy.deepcopy(rows)
        if change == "missing64":
            src[2]["scan"].pop()
        elif change == "head":
            src[2]["state"]["head"] = 0
        elif change == "bill":
            src[-1]["probe_F"] += 2
        else:
            src.pop()
        with pytest.raises(ValueError):
            parse(tmp_path, src)


def test_no_partial_atlas_published(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="540"):
        exporter.export([], out)
    assert not out.exists()


def test_merge_shards_and_read_as_estimator(tmp_path, monkeypatch):
    from bdlm_serving.methods.t2t.mud_response import MUDResponse
    entries = [dict(ENTRY, index=i, seed=i, task_id=str(i),
                    cohort="frozen90" if i < 90 else "extension90") for i in range(180)]
    canonical = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    monkeypatch.setattr(exporter, "ENTRIES_SHA", sha256(canonical).hexdigest())
    shards = []
    for parity in range(2):
        folder = tmp_path / str(parity)
        folder.mkdir()
        shards.append(folder)
        pairs = []
        for entry in entries[parity::2]:
            i = entry["index"]
            for path in exporter.PATHS:
                rows = records(path)
                rows[0].update(entry)
                (folder / f"{i:03d}-{path}.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows))
                pairs.append([i, path])
        manifest = dict(schema="sdar-atlas-sampler-v1", status="complete", gpu_executed=True,
                        cap=512, menu=[4, 8, 16, 32], conditional_budget=64,
                        flow2_variant="stock", stock_w2_source_verified=True,
                        inputs=dict(entries=entries, ordered_ids_sha256=exporter.INPUT_SHA,
                                    config_sha256=exporter.CONFIG_SHA), protocol=dict(eos_ids=[9]),
                        code_sha256={"example": "hash"}, requested_indices=list(range(parity, 180, 2)),
                        paths=exporter.PATHS, completed_trajectories=pairs)
        (folder / "manifest.json").write_text(json.dumps(manifest))
    out = tmp_path / "atlas.json"
    identity = exporter.export(shards, out)
    data = json.loads(out.read_bytes())
    assert len(data["paths"]) == len(data["sources"]) == 540
    model = MUDResponse(data, model="sdar", index_sha256=identity)
    assert model.estimate(9, 3, 5, 64)["pool_questions"] == 90
    assert model.estimate(9, 3, 5, 4)["m2t"] == pytest.approx(1)
    with pytest.raises(ValueError, match="duplicate"):
        exporter.export([*shards, shards[0]], tmp_path / "invalid.json")
