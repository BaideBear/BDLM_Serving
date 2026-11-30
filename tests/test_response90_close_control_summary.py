"""Synthetic receipts only: no torch, checkpoint, raw answers or GPU."""

from copy import deepcopy
import hashlib
import json

import pytest

from tools import response90_close_control as reducer


B, EOS = 256, 1
BLOCK = [7] * B
OTHER_BLOCK = [8] * B
END = [8, EOS]
LATE_END = [8, 9, EOS]


def sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def write(path, obj):
    data = (json.dumps(obj, sort_keys=True) + "\n").encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def step(ordinal, *, route="dense_single", close=None, delivery=None, encode=False, **extra):
    return dict(dict(
        q=B, M=B, ordinal=ordinal, mode="head", route=route, tail_q=0, tail_sample=0,
        encoded=encode, promoted=None, discarded=[], epoch_refresh=route == "dense_single",
        dN=sum(x != EOS for x in delivery or []), decoder_f=1, decoder_q=B,
        encoder_f=int(encode), encoder_q=B*int(encode), m2t=0, t2t=0,
        close=close, delivery_sha=sha(delivery) if delivery else None,
        encoder_input_sha=sha(delivery) if encode else None), **extra)


def close(draft, dirty, reason):
    return dict(draft_sha=sha(draft + [3]*(B-len(draft))), reason=reason, dirty=dirty,
                post_canvas_sha=sha([25]), accepted_sha=sha([37]), rng_sha=sha([39]), draft_len=len(draft),
                draft_eos=EOS in draft, draft_delivery_sha=sha(draft))


def arm(name, drafts, deliveries=None, *, score=True):
    deliveries = drafts if deliveries is None else deliveries
    out, steps = [], []
    assert len(drafts) == len(deliveries)
    for i, (draft, delivered) in enumerate(zip(drafts, deliveries)):
        reason, dirty = (("native_hit", 5), ("full_accept", 0), ("clock", B))[i % 3]
        record = close(draft, dirty, reason)
        encode = i + 1 < len(deliveries)
        # Retain an ordinary step so the reducer must check the whole pre-close prefix.
        steps.append(step(i))
        if name == "verify_close":
            steps.extend((step(i, close=record, epoch_refresh=False),
                          step(i, route="verify_paid" if dirty else "verify",
                               delivery=delivered, encode=encode)))
        else:
            steps.append(step(i, close=record, delivery=delivered, encode=encode, epoch_refresh=False))
        out.extend(delivered)
    return dict(path=name, terminal=True, reason="eos" if EOS in out else "cap",
                final_non_special=sum(x != EOS for x in out), output_ids_sha256=sha(out),
                score=score, output_ids=out, eos_token_ids=[EOS], initial=sha([6]), steps=steps,
                mother_bill={k: sum(s[k] for s in steps) for k in reducer.COUNTERS})


def pair(i, gpu):
    if i == 0:
        # Verification introduces EOS, while the draft policy encodes and continues.
        verify = arm("verify_close", [BLOCK], [END], score=False)
        draft = arm("draft_close", [BLOCK, END])
    elif i == 1:
        # Verification removes EOS and encodes a full block.
        verify = arm("verify_close", [END, END], [BLOCK, END])
        draft = arm("draft_close", [END], score=False)
    elif i == 30:
        # A changed nonterminal encoder input, then both EOS at different lengths.
        verify = arm("verify_close", [BLOCK, END], [OTHER_BLOCK, LATE_END])
        draft = arm("draft_close", [BLOCK, END])
    else:
        verify = arm("verify_close", [END])
        draft = arm("draft_close", [END])
    identity = dict(index=i, dataset="synthetic", task_id=f"task-{i}", seed=500+i,
                    gpu=gpu, prompt_ids_sha256=sha([99, i]))
    head = deepcopy(verify)
    head["path"] = "head_only"
    head["steps"] = [dict(reducer.without(s, reducer.ADDED), opened=False, tail_m2t=0)
                     for s in head["steps"]]
    stock = dict(reducer.without(draft, {"steps", "initial"}), path="stock")
    stock["mother_bill"] = {k: stock["mother_bill"][k] for k in reducer.PHYSICAL}
    old = dict(identity, order=["stock", "head_only", "cap_m0"], common_steps=0,
               arms=dict(stock=stock, head_only=head, cap_m0={}))
    new = dict(identity, order=["draft_close", "verify_close"], common_steps=1,
               arms=dict(verify_close=verify, draft_close=draft))
    return old, new


@pytest.fixture
def panel(tmp_path):
    parents, roots, hashes = [], [], {}
    for gpu, tasks in ((0, list(range(0, 90, 2))), (4, list(range(1, 90, 2)))):
        parent, root = tmp_path/f"parent-{gpu}", tmp_path/f"new-{gpu}"
        parents.append(parent)
        roots.append(root)
        for path, schema, source in ((parent, "gemma-head-triple-v1", "a"*64),
                                     (root, "gemma-close-pair-v1", "b"*64)):
            path.mkdir()
            write(path/"manifest.json", dict(schema=schema, complete=True, cap=1024, gpu=gpu,
                                            uuid=f"GPU-{gpu}", tasks=tasks, checkpoint="/synthetic",
                                            samples_sha256="c"*64, source_manifest_sha256=source))
        for i in tasks:
            old, new = pair(i, gpu)
            hashes[str(i)] = write(parent/f"pair-{i:02d}.json", old)
            write(root/f"pair-{i:02d}.json", new)
    summary = tmp_path/"gemma-head-control-routes-90-v1.json"
    write(summary, dict(schema="gemma-head-control-summary-v1", receipts=hashes, source="a"*64))
    return roots, parents, summary


def test_complete_panel_and_cli(panel, capsys):
    roots, parents, summary = panel
    reducer.main([*(v for p in roots[::-1] for v in ("--root", str(p))),
                  *(v for p in parents for v in ("--parent-root", str(p))),
                  "--parent-summary", str(summary)])
    out = json.loads(capsys.readouterr().out)
    assert out["schema"] == "gemma-close-control-summary-v1"
    assert len(out["receipts"]) == len(out["parent_receipts"]) == len(out["cases"]) == 90
    full, old, new = (out["sections"][k] for k in ("full90", "orig30", "new60"))
    assert [g["arms"]["stock"]["questions"] for g in (full, old, new)] == [90, 30, 60]
    assert full["arms"]["verify_close"]["macro_TPF"] == pytest.approx(
        (88/3 + 257/7 + 258/7)/90)
    assert full["arms"]["verify_close"]["TE"] == pytest.approx(
        (88+257+258)/(92*3*B))
    assert all(v["decoder_Q_per_F"] == B for v in full["arms"].values())
    assert full["comparisons"]["verify_close_to_draft_close"] == dict(
        gained=[0], lost=[1], net_correct=0, same_output_ids=87, unchanged_score=88)
    assert full["closes"]["verify_close"]["native_hit"] == dict(
        blocks=90, dirty_rows=450, dirty_histogram={"5": 90})
    assert full["first_close"]["both_eos_different_length"] == 0
    contrast = full["same_state_draft_vs_verify"]
    assert contrast["blocks"] == 92
    assert contrast["different_delivery"] == 4
    assert sum(group["different_delivery"] for group in full["same_state_by_reason"].values()) == 4
    assert full["first_close_by_reason"]["native_hit"] == full["first_close"]
    assert contrast["draft_only_eos"] == contrast["verify_only_eos"] == 1
    assert contrast["both_eos_different_length"] == contrast["both_encode_different_input"] == 1
    assert contrast["draft_only_encode"] == contrast["verify_only_encode"] == 1
    assert out["cases"][0]["first_close"]["draft_encoder_input_sha"] == sha(BLOCK)
    assert out["cases"][0]["first_close"]["verify_encoder_input_sha"] is None
    assert out["cases"][0]["common_steps"] == 1
    assert out["cases"][1]["arms"]["draft_close"]["output_len"] == len(END)
    assert out["cases"][30]["quality_deltas"]["verify_close_to_draft_close"] == 0
    assert '"output_ids":' not in json.dumps(out)


@pytest.mark.parametrize(("mutate", "error"), [
    (lambda v, d: v["steps"][2].update(M=31), "parent head_only step"),
    (lambda v, d: v.update(score=True), "parent head_only terminal"),
    (lambda v, d: d["steps"][0].update(M=31), "unequal pre-close path"),
    (lambda v, d: d["steps"][1]["close"].update(post_canvas_sha=sha([99])), "unequal paired close state"),
    (lambda v, d: d["steps"][1]["close"].update(accepted_sha=sha([99])), "unequal paired close state"),
    (lambda v, d: d["steps"][1]["close"].update(rng_sha=sha([99])), "unequal paired close state"),
    (lambda v, d: [a["steps"][1]["close"].pop("rng_sha") for a in (v, d)], "malformed close receipt"),
    (lambda v, d: v["steps"][1]["close"].update(dirty=True), "invalid close receipt"),
    (lambda v, d: v["steps"][1]["close"].update(dirty=0), "wrong next-step verification route"),
    (lambda v, d: v["steps"][1].update(close=None), "without preceding close"),
    (lambda v, d: v["steps"][1].update(delivery_sha=sha(END)), "before commit"),
    (lambda v, d: v["steps"][2].update(delivery_sha=sha(BLOCK)), "incorrect actual delivery"),
    (lambda v, d: d["steps"][1].update(encoder_input_sha=sha(END)), "encoder input does not match"),
    (lambda v, d: v["steps"][2].update(encoder_input_sha=sha(END)), "encoder input does not match"),
    (lambda v, d: d["steps"][1]["close"].update(draft_delivery_sha=sha(END),
                                               draft_sha=sha(END)), "differs from truncated draft"),
    (lambda v, d: d["steps"][1]["close"].update(draft_sha=sha(END)), "inconsistent full and truncated"),
    (lambda v, d: d["steps"][1]["close"].update(draft_eos=True), "different EOS/length metadata"),
    (lambda v, d: d["steps"][1].update(decoder_q=B-1), "inconsistent step bill"),
    (lambda v, d: d["mother_bill"].update(encoder_f=2, encoder_q=2*B), "totals do not reconcile"),
    (lambda v, d: d["steps"][1].update(dN=0), "totals do not reconcile"),
])
def test_corrupt_step_rejected(panel, mutate, error):
    roots, parents, summary = panel
    path = roots[0]/"pair-00.json"
    row = json.loads(path.read_text())
    mutate(row["arms"]["verify_close"], row["arms"]["draft_close"])
    write(path, row)
    with pytest.raises(ValueError, match=error):
        reducer.run(roots, parents, summary)


def test_parent_hash_bound_to_bytes(panel):
    roots, parents, summary = panel
    parent = parents[0]/"pair-00.json"
    parent.write_bytes(parent.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="wrong parent receipt"):
        reducer.run(roots, parents, summary)


@pytest.mark.parametrize(("file", "change", "error"), [
    ("manifest.json", {"uuid": "GPU-9"}, "mismatched parent or run conditions"),
    ("manifest.json", {"complete": False}, "wrong shard identity"),
    ("manifest.json", {"cap": 2048}, "wrong shard identity"),
    ("manifest.json", {"source_manifest_sha256": "e"*64}, "inconsistent source_manifest"),
    ("pair-00.json", {"seed": 9999}, "wrong same-card pair identity"),
    ("pair-00.json", {"prompt_ids_sha256": "d"*64}, "wrong same-card pair identity"),
    ("pair-00.json", {"common_steps": 2}, "common_steps does not match"),
])
def test_wrong_experiment_conditions(panel, file, change, error):
    roots, parents, summary = panel
    target = roots[0]/file
    write(target, dict(json.loads(target.read_text()), **change))
    with pytest.raises(ValueError, match=error):
        reducer.run(roots, parents, summary)


def test_cap_is_terminal_even_without_eos():
    result = arm("verify_close", [BLOCK] * 4)
    closes = reducer.audit_arm(result, "verify_close", 8)
    assert [x["actual_encoded"] for x in closes] == [True, True, True, False]
    assert [x["draft_would_encode"] for x in closes] == [True, True, True, False]
    result["steps"][-1]["encoder_input_sha"] = sha(BLOCK)
    with pytest.raises(ValueError, match="encoder input does not match"):
        reducer.audit_arm(result, "verify_close", 8)
