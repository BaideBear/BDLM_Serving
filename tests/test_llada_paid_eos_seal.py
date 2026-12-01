import json

import pytest

from experiments.t2t.serving_slots.ordered_p import llada_paid_eos_seal as sealer


def stream(tmp_path, lane, rows):
    keys = [r["index"] for r in rows]
    f = {"source": "example"}
    reg = dict(kind="registration", protocol=sealer.PROTOCOL, lane=lane, indices=keys, offer=4,
               p=[1,8], thresholds=[.85,.50], cap=2048, samples_sha256=sealer.SAMPLES_SHA,
               sources=f, source_sha256=sealer.digest(f))
    runtime = dict(kind="start", lane=lane, gpu=sealer.DEVICES[sealer.LANES[lane]],
                   scorer=sealer.SCORER_SHA, weights=sealer.weight_manifest())
    entries, hashes = [reg,runtime], []
    for r in rows:
        arm = dict(correct=True,N=3,F=2,Q=7,failure=None,ids_sha256="test",trace_sha256="test")
        row = {k:r[k] for k in ("index","task_id","dataset","seed")}
        row.update(checks=dict(same_ids=True,triggered=False,pay_Q=0,pay_F=0,signal_F=None),
                   S=arm,paid=arm)
        h = sealer.digest(row)
        hashes.append(h)
        entries.append(dict(kind="case",hash=h,**row))
    entries.append(dict(kind="complete",lane=lane,indices=keys,cases=hashes))
    directory = tmp_path/lane
    directory.mkdir()
    path = directory/"stdout.ndjson"
    if lane.startswith("H"):
        for name in ("worker.exit","launcher.exit"):
            (directory/name).write_text("0\n")
        (directory/"holder-verified.json").write_text(json.dumps(dict(
            gpu_uuid=runtime["gpu"],before_pid=1,after_pid=2,sole_compute_pid=2)))
    else:
        (directory/"exit").write_text("0 0\n")
    path.write_text("".join(json.dumps(r)+"\n" for r in entries))
    return path


def test_formal_requires_six_complete_matching_shards(tmp_path, monkeypatch):
    monkeypatch.setattr(sealer, "FORMAL_SOURCE_SHA", sealer.digest({"source": "example"}))
    shards = sealer.split(json.loads(sealer.MANIFEST.read_bytes())["samples"])
    paths = {lane:stream(tmp_path,lane,shards[board]) for lane,board in sealer.LANES.items()}
    result = sealer.seal(paths)
    assert result["all90"]["same_ids"] == 90
    assert result["original30"]["cases"] == 30 and result["new60"]["cases"] == 60
    assert result["all90"]["paid"]["macro_TPF"] == 1.5
    assert result["all90"]["tpf_tied"] == 90
    assert result["all90"]["paid"]["decoder_TE"] == 3/7
    with pytest.raises(RuntimeError):
        sealer.seal(dict(paths,A0=paths["A2"]))
    with monkeypatch.context() as m:
        m.setattr(sealer, "FORMAL_SOURCE_SHA", "0"*64)
        with pytest.raises(RuntimeError, match="Unregistered"):
            sealer.seal(paths)
    path = paths["H4"]
    path.write_text("\n".join(path.read_text().splitlines()[:-1])+"\n")
    with pytest.raises(RuntimeError):
        sealer.seal(paths)
