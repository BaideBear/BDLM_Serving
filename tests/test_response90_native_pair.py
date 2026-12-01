import json

from experiments.t2t.serving_slots.response90.block_tape import BlockTape
from tools.response90_native_pair import check


def receipt(token=17, probe=64):
    tape = BlockTape(99).capture(0, [99, token])
    rows = [dict(kind="start", task_id="x", dataset="t", seed=7, cap=512,
                 prompt_rows=1, input_sha256="h", mask_id=99, link_test=False),
            dict(kind="decision", decision=0, mother=dict(F=1, Q=32, phase="denoise", post_steps=0),
                 state=dict(head=0, M=1), action="ordinary", post_steps=0,
                 block_tape=dict(head=tape), menu=[probe], gate={"fired": probe == 64}),
            dict(kind="decision", decision=1, terminal=True, mother=dict(F=2, Q=64, phase="terminal")),
            dict(kind="end", decisions=2, F=3, Q=96, done=True, link_test=False, eos=True,
                 output_sha256="x", N=1, tokens=2, gen_len=2, score={"correct": True})]
    return [dict(index=0, path="native", **r) for r in rows]


def write(folder, rows):
    folder.mkdir(exist_ok=True)
    (folder/"00.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_only_mother_is_paired_and_missing_is_explicit(tmp_path):
    a, b = tmp_path/"old", tmp_path/"new"
    write(a, receipt())
    write(b, receipt(probe=32))
    result = check(a, b, 2)
    assert result["matched"] == result["matched_anchors"] == 1
    assert result["missing"] == {"reference": [1], "repair": [1]} and not result["issues"]
    write(b, receipt(token=23))
    assert check(a, b, 1)["issues"][0]["differing_records"] == {"tape": 1}


def test_balanced_ledger_drift_and_missing_terminal(tmp_path):
    a, b = tmp_path/"old", tmp_path/"new"
    write(a, receipt())
    new = receipt()
    new[1]["mother"]["Q"] += 1
    new[2]["mother"]["Q"] -= 1
    write(b, new)
    assert check(a, b, 1)["issues"][0]["differing_records"] == {"bill": 2}
    write(b, new[:-2] + [new[-1]])
    assert "footer" in check(a, b, 1)["issues"][0]["error"]


def test_uniform_excludes_gate_and_timing_but_not_mother_selection(tmp_path):
    a, b = tmp_path/"old", tmp_path/"new"
    rows = receipt()
    for r in rows:
        r["path"] = "uniform"
        if r["kind"] != "decision":
            continue
        r["offer"] = 8
        r["mother"].update(offer=8, selected_rows=[2], sampled=1, updates=[], roles={},
                           dN=0, m2t=0, t2t=0, dirty_after=0, retired=False, promoted=False, done=False)
    write(a, rows)
    rows[1]["state"]["gate"] = {"source": "shadow"}
    rows[1]["mother"]["wall_ms"] = 42
    write(b, rows)
    assert check(a, b, 1, "uniform")["matched"] == 1
    rows[1]["mother"]["selected_rows"] = [3]
    write(b, rows)
    assert check(a, b, 1, "uniform")["issues"][0]["differing_records"] == {"mother_action": 1}
