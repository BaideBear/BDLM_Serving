import io
import json
import sys

import pytest

from tools import fixed90_partition as p


def setup_run(root):
    (root/"source.sha256").write_bytes(b"test inventory")
    reg = {"uuids": ["gpu-a", "gpu-b", "gpu-c"], "offer": 32}
    (root/"registration.json").write_text(json.dumps(reg))
    (root/"cases").mkdir()
    for rank in range(3):
        (root/f"part-{rank}").mkdir()
    return reg, p.digest(b"test inventory")


def events(rank, reg, source):
    indices = p.partition(90, rank, 3)
    for i in indices:
        raw = f"tick for {i}\n".encode()
        seal = json.dumps(dict(index=i, raw=f"part-{rank}/case-{i:02}.ndjson",
                               raw_sha256=p.digest(raw), uuid=reg["uuids"][rank],
                               offer=reg["offer"], source_sha256=source, status="complete")).encode()
        yield dict(kind="pair", index=i, payload=p.encode(raw), seal=p.encode(seal),
                   seal_sha=p.digest(seal))
    yield dict(kind="finished", indices=indices, rank=rank)


def receive(root, rank, rows, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("".join(json.dumps(e)+"\n" for e in rows)))
    p.receive(root, rank)


def test_three_partitions_close_exactly_once(tmp_path, monkeypatch):
    reg, source = setup_run(tmp_path)
    for rank in (2, 0, 1):
        receive(tmp_path, rank, events(rank, reg, source), monkeypatch)
    p.close(tmp_path)
    blob = json.loads((tmp_path/"complete.json").read_bytes())
    assert blob["completed"] == len(blob["case_sha256"]) == 90
    with pytest.raises(FileExistsError):
        p.close(tmp_path)


def test_weighted_plan_is_deterministic_complete_and_uses_only_costs():
    costs = [i+1 for i in range(90)]
    reg = {"uuids": ["a", "b", "c", "d"]}
    reg["rank_indices"], loads = p.weighted_plan(costs, 4)
    assert p.weighted_plan(costs, 4) == (reg["rank_indices"], loads)
    assert [len(p.registered_partition(reg, i)) for i in range(4)] == [23,23,22,22]
    assert loads == [sum(costs[i] for i in row) for row in reg["rank_indices"]]
    reg["rank_indices"][1][0] = reg["rank_indices"][0][0]
    with pytest.raises(ValueError, match="exactly once"):
        p.registered_partition(reg, 0)


def test_receiver_honors_registered_permutation(tmp_path, monkeypatch):
    reg, source = setup_run(tmp_path)
    reg["rank_indices"] = [p.partition(90, rank, 3)[::-1] for rank in range(3)]
    (tmp_path/"registration.json").write_text(json.dumps(reg))
    for rank in range(3):
        rows = list(events(rank, reg, source))
        rows[-1]["indices"] = reg["rank_indices"][rank]
        receive(tmp_path, rank, rows[:-1][::-1]+rows[-1:], monkeypatch)
    p.close(tmp_path)
    assert json.loads((tmp_path/"complete.json").read_bytes())["completed"] == 90


def test_plan84_preserves_individual_cases_and_never_passes_as_full90(tmp_path):
    prior, manifest = tmp_path/"prior.json", tmp_path/"manifest.json"
    items = [dict(index=i, task_id=str(i), seed=1000+i) for i in range(90)]
    rows = {str(i): dict(item, F=i+1) for i,item in enumerate(items)}
    manifest.write_text(json.dumps(dict(samples=items)))
    prior.write_text(json.dumps(dict(cases=rows)))
    plan = p.complement_from_prior(prior, 3, manifest)
    ranks = plan["complement_indices"]
    assert [len(r) for r in ranks] == [28]*3
    assert sorted([*plan["reserved_six"], *(i for r in ranks for i in r)]) == list(range(90))
    assert plan["prior_F_loads"] == [sum(i+1 for i in r) for r in ranks]
    with pytest.raises(ValueError, match="not a full90"):
        p.registered_partition(dict(plan, uuids=["a","b","c"]), 0)
    rows["7"]["seed"] += 1
    prior.write_text(json.dumps(dict(cases=rows)))
    with pytest.raises(ValueError, match="prior identity mismatch"):
        p.complement_from_prior(prior, 3, manifest)


@pytest.mark.parametrize("fault", ["overlap", "gap", "digest", "disconnect"])
def test_bad_pipeline_never_closes(tmp_path, monkeypatch, fault):
    reg, source = setup_run(tmp_path)
    data = list(events(1, reg, source))
    if fault == "overlap":
        data.insert(1, data[0])
    elif fault == "gap":
        del data[-2]
    elif fault == "digest":
        data[0]["payload"] = p.encode(b"corrupt")
    else:
        data = data[:-1]
    with pytest.raises(ValueError):
        receive(tmp_path, 1, data, monkeypatch)
    assert not (tmp_path/"part-1"/"complete.json").exists()
    assert not (tmp_path/"complete.json").exists()
