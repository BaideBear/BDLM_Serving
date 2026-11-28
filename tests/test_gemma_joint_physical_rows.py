import copy

import pytest

from tools import gemma_fixed_physical_rows as physical
from tools import gemma_joint_physical_rows as joint


PROMPT = [2, 105, 2364, 107, 198975, 563, 10911, 618,
          2255, 618, 83459, 236761, 799, 236743, 236778, 1518]
ORIGIN = len(PROMPT)
TASK = dict(index=0, dataset="gsm8k", task_id="gsm8k/167", seed=17000,
            prompt="synthetic prompt")


def _positions(ordinal, count=256):
    base = ORIGIN + physical.B * ordinal
    return list(range(base, base + count))


def _part(ordinal, phase, rows, sampled, age_before, age_after,
          admitted=(), revoked=(), input_changed=(), edited=()):
    return dict(
        ordinal=ordinal,
        phase=phase,
        rows=list(rows),
        sampled=list(sampled),
        admitted=list(admitted),
        revoked=list(revoked),
        input_changed=list(input_changed),
        edited=list(edited),
        dirty_before=[],
        dirty_after=[],
        age_before=age_before,
        age_after=age_after,
        prefix=[],
    )


def valid_raw():
    head0 = [1000 + i for i in range(256)]
    head1 = [3000 + i for i in range(256)]
    head1[3] = 106  # EOS
    tail = [4000 + i for i in range(256)]
    positions0 = _positions(0)
    positions1 = _positions(1)
    both = positions0 + positions1
    events = [
        dict(
            tick=0, ordinal=0, offer=512, q=256, decoder_F=1, decoder_Q=256,
            history_Q=256, encoded=False, encoder_F=0, encoder_Q=0,
            generation_F=1, physical_generation_Q=256,
            route="dense_single", opened=None, promoted=None, discarded=[],
            head_initialized_before=0, head_mask_before=256,
            positions=positions0, sampled_absolute=positions0,
            written_absolute=[], dirty_before_absolute=[],
            dirty_after_absolute=[],
            parts=[_part(0, "sample", range(256), range(256), 0, 1)],
        ),
        dict(
            tick=1, ordinal=0, offer=512, q=512, decoder_F=1, decoder_Q=512,
            history_Q=512, encoded=False, encoder_F=0, encoder_Q=0,
            generation_F=1, physical_generation_Q=512,
            route="dense_joint", opened=1, promoted=None, discarded=[],
            head_initialized_before=256, head_mask_before=0,
            positions=both, sampled_absolute=both,
            written_absolute=[], dirty_before_absolute=[],
            dirty_after_absolute=[],
            parts=[
                _part(0, "sample", range(256), range(256), 1, 2),
                _part(1, "sample", range(256), range(256), 0, 1),
            ],
        ),
        dict(
            tick=2, ordinal=0, offer=512, q=512, decoder_F=1, decoder_Q=512,
            history_Q=512, encoded=True, encoder_F=1, encoder_Q=256,
            generation_F=2, physical_generation_Q=768,
            route="verify_joint_paid", opened=None, promoted=1, discarded=[],
            head_initialized_before=256, head_mask_before=0,
            positions=both, sampled_absolute=[], written_absolute=[],
            dirty_before_absolute=[], dirty_after_absolute=[],
            parts=[
                _part(0, "verify", range(256), range(0), 2, 2),
                _part(1, "drain", range(256), range(0), 1, 1),
            ],
        ),
        dict(
            tick=3, ordinal=1, offer=512, q=256, decoder_F=1, decoder_Q=256,
            history_Q=256, encoded=False, encoder_F=0, encoder_Q=0,
            generation_F=1, physical_generation_Q=256,
            route="rebuild_sample", opened=None, promoted=None, discarded=[],
            head_initialized_before=256, head_mask_before=256,
            positions=positions1, sampled_absolute=positions1,
            written_absolute=[], dirty_before_absolute=[],
            dirty_after_absolute=[],
            parts=[_part(1, "sample", range(256), range(256), 1, 2)],
        ),
        dict(
            tick=4, ordinal=1, offer=512, q=256, decoder_F=1, decoder_Q=256,
            history_Q=256, encoded=False, encoder_F=0, encoder_Q=0,
            generation_F=1, physical_generation_Q=256,
            route="verify_paid", opened=None, promoted=None, discarded=[],
            head_initialized_before=256, head_mask_before=0,
            positions=positions1, sampled_absolute=[], written_absolute=[],
            dirty_before_absolute=[], dirty_after_absolute=[],
            parts=[_part(1, "verify", range(256), range(0), 2, 2)],
            verified_eos_end=4,
        ),
    ]
    widths = [256, 512, 512, 256, 256]
    layers = {name: list(widths) for name in physical.PROJECTIONS}
    decoder = [[p, [5000 + i for i in range(len(p))]] for p in
               (positions0, both, both, positions1, positions1)]
    argmax = [
        list(head0),
        list(head0) + list(tail),
        list(head0) + list(tail),
        list(head1),
        list(head1),
    ]
    output = list(head0) + list(head1[:4])
    return dict(
        error=None,
        identity={k: TASK[k] for k in physical.IDENTITY},
        provenance=dict(
            commit=joint.COMMIT, offer=512, cap=2048,
            profile=joint.PROFILE, executor_sha256=joint.EXECUTOR,
            source_sha256=joint.SOURCE, checkpoint_manifest=joint.CHECKPOINT,
            samples_sha256=joint.SAMPLES_SHA, scorer_sha256=joint.SCORER,
            uuid=joint.UUID, dtype="bf16", attn="sdpa", experts="grouped_mm",
            host="n1", panel=[0, 2],
        ),
        prompt=list(PROMPT),
        prompt_sha256=physical.digest(PROMPT),
        eos=sorted(physical.EOS),
        special=sorted(physical.SPECIAL),
        decoder=decoder,
        positions=[positions0, both, both, positions1, positions1],
        encoder=[
            [list(range(ORIGIN)), list(PROMPT)],
            [positions0, list(head0)],
        ],
        work=[
            ["encoder", ORIGIN], ["decoder", 256], ["decoder", 512],
            ["decoder", 512], ["encoder", 256], ["decoder", 256],
            ["decoder", 256],
        ],
        argmax=argmax,
        layers=layers,
        layer_count=30,
        events=events,
        output=output,
        score=dict(correct=True, metric="numeric_exact_match",
                   extracted="16", reference="16"),
        entry={},
    )


def test_valid_q512_two_block_rebuild():
    row = joint.rebuild_case(valid_raw(), task=TASK)
    assert row["N"] == 259
    assert row["F"] == 6
    assert row["Q"] == 1792
    assert row["decoder_F"] == 5
    assert row["encoder_F"] == 1
    assert row["encoder_Q"] == 256
    assert row["peak"] == 512
    assert row["terminal"] == "eos"
    assert row["correct"] is True
    assert row["extra_full_admission_F"] == 0
    assert row["build_Q"] == 0
    assert row["successor_first_tick"] == 1
    assert row["later_first_full_F"] == 1
    assert row["later_first_full_Q"] == 256
    assert row["output_ids_sha256"] == physical.digest(valid_raw()["output"])


def test_wrong_projection_module_set():
    raw = copy.deepcopy(valid_raw())
    raw["layers"].pop(next(iter(raw["layers"])))
    with pytest.raises(ValueError, match="projections"):
        joint.rebuild_case(raw, task=TASK)


def test_projection_width_drift():
    raw = copy.deepcopy(valid_raw())
    name = next(iter(raw["layers"]))
    raw["layers"][name][1] = 255
    with pytest.raises(ValueError, match="Projection width"):
        joint.rebuild_case(raw, task=TASK)


def test_sampled_rows_not_in_paid_positions():
    raw = copy.deepcopy(valid_raw())
    raw["events"][0]["sampled_absolute"] = raw["events"][0]["sampled_absolute"][:-1]
    with pytest.raises(ValueError, match="Sampled-absolute"):
        joint.rebuild_case(raw, task=TASK)


def test_q512_half_gate_violation():
    raw = copy.deepcopy(valid_raw())
    raw["events"][1]["head_mask_before"] = 200
    with pytest.raises(ValueError, match="half gate"):
        joint.rebuild_case(raw, task=TASK)


def test_tail_open_without_opened_field():
    raw = copy.deepcopy(valid_raw())
    raw["events"][1]["opened"] = None
    with pytest.raises(ValueError, match="resident tail"):
        joint.rebuild_case(raw, task=TASK)


def test_encoder_argmax_mismatch():
    raw = copy.deepcopy(valid_raw())
    raw["argmax"][2][0] = 1001
    with pytest.raises(ValueError, match="Encoder did not consume"):
        joint.rebuild_case(raw, task=TASK)


def test_terminal_eos_removed():
    raw = copy.deepcopy(valid_raw())
    raw["argmax"][4][3] = 3003
    raw["events"][4].pop("verified_eos_end", None)
    with pytest.raises(ValueError, match="Returned IDs"):
        joint.rebuild_case(raw, task=TASK)


def test_returned_ids_mismatch():
    raw = copy.deepcopy(valid_raw())
    raw["output"][-1] = 999
    with pytest.raises(ValueError, match="Returned IDs"):
        joint.rebuild_case(raw, task=TASK)


def test_dirty_recurrence_mismatch():
    raw = copy.deepcopy(valid_raw())
    raw["events"][0]["dirty_after_absolute"] = [ORIGIN]
    with pytest.raises(ValueError, match="Dirty-after global"):
        joint.rebuild_case(raw, task=TASK)


def test_work_ledger_mismatch():
    raw = copy.deepcopy(valid_raw())
    raw["work"][1] = ["decoder", 255]
    with pytest.raises(ValueError, match="Work ledger"):
        joint.rebuild_case(raw, task=TASK)


def test_discard_without_open_tail():
    raw = copy.deepcopy(valid_raw())
    raw["events"][2]["discarded"] = [1]
    with pytest.raises(ValueError):
        joint.rebuild_case(raw, task=TASK)


def test_full_admission_on_verify_is_rejected():
    raw = copy.deepcopy(valid_raw())
    raw["events"][2]["full_admission"] = dict(
        ordinal=0, nominal_q=512, physical_q=256, valid_rows=256,
        eligible_rows=256, rows=list(range(256)), parent_rows=[0],
        over_parent_rows=list(range(1, 256)), accepted_at_entry=[],
        explainable=True,
    )
    with pytest.raises(ValueError, match="Admission is not a later full-head sample"):
        joint.rebuild_case(raw, task=TASK)
