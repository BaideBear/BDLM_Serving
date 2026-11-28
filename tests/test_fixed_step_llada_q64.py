import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.fixed_step_endpoints import LLADA_Q64_LAYERS, LLADA_Q64_SIX, collect_llada_q64


SIX = sorted(LLADA_Q64_SIX)
STOCK5 = (13, 25, 33, 55, 71)
GEN = (32, 64, 64)


def _write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")


def _registration(root, name, samples, indices):
    _write(root/name/"registration.json", {
        "id": name, "board": "n164:H4", "card": 4,
        "uuid": "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e", "offer": 64,
        "physical_B": 32, "phase1_window_size": 2, "cap": 2048,
        "samples": samples, "indices": indices,
    })


def _fixture(tmp_path: Path):
    root = tmp_path/"results"
    names = ("llada-two-block-step-h4-v1", "llada-two-block-step-h4-comp84-v1",
             "llada-two-block-stock6-h4-v1", "llada-q64-stock5-ledger-schema-h4-v1",
             "llada-flow-active-w2-h4-v1")
    for name in names:
        (root/name).mkdir(parents=True)
    samples = tmp_path/"samples.json"
    samples.write_bytes(b"frozen90")
    sample_digest = "1ee14456d0c42e4733a1300c5bca9aeda9ffde2dc94de6a9f01994b96f480360"

    comp_indices = [i for i in range(90) if i not in SIX]
    _registration(root, names[0], sample_digest, SIX)
    (root/names[0]/"registration.json").write_text(json.dumps({
        **json.loads((root/names[0]/"registration.json").read_text()),
        "archive_index": "07-active_w2.json",
    }, sort_keys=True, separators=(",", ":")) + "\n")
    _registration(root, names[1], sample_digest, comp_indices)
    _registration(root, names[2], sample_digest, SIX)
    (root/names[2]/"registration.json").write_text(json.dumps({
        **json.loads((root/names[2]/"registration.json").read_text()),
        "reuses_step": "results/"+names[0],
    }, sort_keys=True, separators=(",", ":")) + "\n")
    _registration(root, names[3], sample_digest, SIX)
    (root/names[3]/"registration.json").write_text(json.dumps({
        **json.loads((root/names[3]/"registration.json").read_text()),
        "fresh": list(STOCK5), "reuses_step": "results/"+names[0],
    }, sort_keys=True, separators=(",", ":")) + "\n")

    tasks = [{"task_id": f"task/{i}", "seed": 17000+i, "index": i} for i in range(90)]
    rows = []
    for i in range(90):
        calls = [32, *GEN]
        output = [1000+i, 1001+i, 156892]
        archive = {
            "index": i, "task_id": tasks[i]["task_id"], "seed": tasks[i]["seed"],
            "calls": [{"physical_rows": q} for q in calls], "layers": [calls]*LLADA_Q64_LAYERS,
            "prompt_ids": [7, 8], "output_ids": output, "N": 2,
        }
        _write(root/names[4]/f"{i:02d}-active_w2.json", archive)
        if i in SIX:
            receipt = {
                "index": i, "task_id": tasks[i]["task_id"], "seed": tasks[i]["seed"],
                "ids_equal_archive": True, "widths_equal_archive": True, "layers_ok": True,
                "prompt_ids": [7, 8], "output_ids": output, "F": len(GEN),
                "Q": sum(GEN), "single_block_F": GEN.count(32),
                "double_block_F": GEN.count(64), "N": 2,
            }
            if i == 7:
                receipt.update(calls_widths=calls, steps_n=len(GEN), prefill_width=32,
                               ledger_matches_steps=True)
            else:
                receipt.update(calls=calls, gate_ok=True)
            _write(root/names[0]/f"case-{i:02d}.json", receipt)
        else:
            rec = {
                "index": i, "task_id": tasks[i]["task_id"], "seed": tasks[i]["seed"],
                "ids_equal": True, "archive_ids_equal": True, "widths_equal": True,
                "stock_F": len(GEN), "step_F": len(GEN), "stock_Q": sum(GEN),
                "step_Q": sum(GEN), "single_block_F": GEN.count(32),
                "double_block_F": GEN.count(64), "N": 2, "widths": [32, *GEN],
            }
            _write(root/names[1]/f"case-{i:02d}.json", rec)
        rows.append({"F": len(GEN), "Q": sum(GEN), "N": 2})
        if i in STOCK5:
            raw = {
                "index": i, "task_id": tasks[i]["task_id"], "seed": tasks[i]["seed"],
                "arm": "active_w2", "cap": 2048, "eos": True, "remaining_masks": 0,
                "prompt_ids": [7, 8], "output_ids": output, "N": 2,
                "calls": [{"physical_rows": q} for q in calls], "layers": [calls]*LLADA_Q64_LAYERS,
            }
            compact = {
                "index": i, "ids_equal": True, "layers_equal": True, "widths_equal": True,
                "F": len(GEN), "Q": sum(GEN), "widths": calls,
            }
            _write(root/names[3]/f"stock-{i:02d}.raw.json", raw)
            _write(root/names[3]/f"stock-{i:02d}.json", compact)

    _write(root/names[1]/"complete.json", {
        "finished": 84, "indices": comp_indices,
        "F": sum(r["F"] for i, r in enumerate(rows) if i not in SIX),
        "Q": sum(r["Q"] for i, r in enumerate(rows) if i not in SIX),
    })
    _write(root/names[3]/"complete-stock.json", {"fresh": list(STOCK5), "pairs_matched": 5,
                                                  "reused_7": "reuse7"})
    _write(root/names[3]/"ledger-preflight.json", {
        "reuse7": "reuse7", "sources": {str(i): "s" for i in SIX},
    })
    _write(root/names[2]/"stock-07.json", {
        "index": 7, "pair_equal": True, "ids_equal": True, "stock_F": len(GEN),
        "stock_Q": sum(GEN), "stock_single": GEN.count(32), "stock_double": GEN.count(64),
        "widths": [32, *GEN],
    })
    return SimpleNamespace(root=root, samples=samples, tokenizer=None), tasks


def test_llada_q64_reducer_scores_and_bills_90(tmp_path):
    args, tasks = _fixture(tmp_path)
    score = lambda ids, task: ids[0] % 2 == 0
    out = collect_llada_q64(args, tasks=tasks, score=score)
    assert len(out["per_case"]) == 90
    assert out["llada_q64"]["all90"]["cases"] == 90
    assert out["llada_q64"]["all90"]["correct"] == 45
    assert out["llada_q64"]["all90"]["F"] == 90*len(GEN)
    assert out["llada_q64"]["all90"]["decoder_Q"] == 90*sum(GEN)
    assert {r["source"] for r in out["per_case"] if r["index"] in SIX} == {"step-six"}
    assert {r["source"] for r in out["per_case"] if r["index"] not in SIX} == {"comp84"}


def test_llada_q64_reducer_rejects_layer_mismatch(tmp_path):
    args, tasks = _fixture(tmp_path)
    p = args.root/"llada-flow-active-w2-h4-v1/00-active_w2.json"
    value = json.loads(p.read_text())
    value["layers"][0][1] = 128
    p.write_text(json.dumps(value))
    with pytest.raises(AssertionError):
        collect_llada_q64(args, tasks=tasks, score=lambda ids, task: True)


def test_llada_q64_reducer_rejects_foreign_samples(tmp_path):
    args, tasks = _fixture(tmp_path)
    args.samples.write_bytes(b"other")
    with pytest.raises(AssertionError):
        collect_llada_q64(args, tasks=tasks, score=lambda ids, task: True)
