from hashlib import sha256
import json

import pytest

from tools import response90_boundary_demand as d


def test_real_eos_not_canvas_or_non_special_count():
    def gemma(ids, reason):
        return dict(output_ids=ids, eos_token_ids=[1, 50, 106], reason=reason,
                    output_ids_sha256=d.summary.gemma_audit.digest(ids))

    assert d.physical_length("gemma", gemma([3, 0, 7, 106, 0], "eos"), 5) == 3
    assert d.physical_length("gemma", gemma([3, 0, 7], "cap"), 3) == 3
    with pytest.raises(ValueError):
        d.physical_length("gemma", gemma([3, 106, 7], "eos"), 5)
    with pytest.raises(ValueError):
        d.physical_length("llada21", dict(tokens=13, gen_len=13, eos=False), 512)


@pytest.mark.parametrize("n,eos,y,slots", [(6, True, 0, 0), (7, True, 0, 0),
                                            (8, True, 1, 1), (512, False, 1, 32)])
def test_first_observation_separate_for_each_mode(tmp_path, n, eos, y, slots):
    # The prompt occupies positions [0,58), leaving six output positions in head 32.
    task = dict(index=0, dataset="ds", task_id="x", seed=0)
    ident = d.summary.task_key(task)
    rows = [dict(kind="start", cap=512, path="uniform", prompt_rows=58, task=task)]
    for j, (tail, m) in enumerate(((None, 5), (None, 0), (64, 0))):
        block = dict(start=32, M=m, U=0, D=0, size=6)
        succ = dict(start=64, M=32, U=32, D=0, size=32) if tail else None
        rows.append(dict(kind="decision", decision=j, state=dict(head=block, successor=succ),
                         menu=[4, 8, 16, 32, 64]))
    rows.append(dict(kind="end", decisions=3, tokens=n, gen_len=n, eos=eos))
    blob = b"".join((json.dumps(r)+"\n").encode() for r in rows)
    name = tmp_path/"trace"
    name.write_bytes(blob)
    _, actual = d.trajectory("llada21", name, sha256(blob).hexdigest(), {0: ident}, {ident})
    assert [(r["mode"], r["phase"], r["block"], r["y"], r["slots"]) for r in actual] == [
        ("can_open", "tail", "first", y, slots), ("resident", "no_masks", "first", y, slots)]


def test_no_sibling_question_in_train_and_fallback():
    def row(i, y, block):
        return dict(i=i, original=not i, block=block, phase="rolling", y=y)

    rows = [row(0, 0, "later"), row(0, 0, "later"), row(1, 1, "first")]
    result = d.evaluate(rows)
    assert result["original30"]["block"]["static_fallback"] == 2
    assert result["full90"]["static"]["brier"] == result["full90"]["block"]["brier"] == 1
    assert d.evaluate(rows[:2]) == {}
