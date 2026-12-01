from copy import deepcopy

import pytest

from experiments.t2t.serving_slots.ordered_p import gemma_combined_sparse as run
from experiments.t2t.serving_slots.ordered_p import gemma_combined_sparse_receipt as receipt


def eos_fixture():
    q, origin = 32, 17
    rows = list(range(q))
    pos = [origin+i for i in rows]
    top = [9, 3, 106] + [9] * (q-3)
    part = dict(rows=rows, sampled=[], dirty_before=[], dirty_after=[], age_before=3,
                age_after=3, admitted=[], edited=[], revoked=[], input_changed=[])
    step = dict(tick=0, ordinal=0, offer=q, decoder_F=1, decoder_Q=q, positions=pos,
                parts=[part], route="verify", verify_range=[0, q], verified_eos_end=3, encoded=False)
    tape = dict(positions=[pos], decoder=[{"ids": [2]*q, "sc": "digest"}], tops=[top],
                writes={0: [(i, tuple(pos)) for i in range(30)]}, rng_sc={},
                widths={i: [q] for i in range(85)}, events=[("encoder", origin), ("decoder", q)],
                enc=[([2]*origin, list(range(origin)))])
    return q, origin, [step], tape, top[:3]


def test_eos_is_verified_against_physical_rows_and_full_output():
    frames, eos, dq, ef = run.canonical(*eos_fixture())
    assert dq == 32 and ef == 0
    assert eos == dict(tick=0, head=0, sealed_prefix=[0, 32], eos_local_end=3, eos_id=106,
                       physical_decoder_width=32, output_length=3)
    assert frames[0]["verify"] == [0, 32]


def test_rejects_unverified_or_truncated_output():
    q, origin, steps, tape, ids = eos_fixture()
    with pytest.raises(RuntimeError, match="incomplete physical output"):
        run.canonical(q, origin, steps, tape, ids[:-1])
    steps[0]["verified_eos_end"] = 4
    with pytest.raises(RuntimeError, match="EOS was not honored"):
        run.canonical(q, origin, steps, tape, ids)


def test_rejects_missing_kv_write():
    q, origin, steps, tape, ids = eos_fixture()
    tape["writes"][0].pop()
    with pytest.raises(RuntimeError, match="physical ledger"):
        run.canonical(q, origin, steps, tape, ids)


def test_compare_locates_first_sc_divergence():
    frames, *_ = run.canonical(*eos_fixture())
    changed = deepcopy(frames)
    changed[0]["input"]["sc"] = "different"
    assert run.first_diff(frames, frames) is None
    assert run.first_diff(frames, changed)["key"] == "input"
    assert run.first_diff(frames, changed)["tick"] == 0


def test_partial_exit_is_neither_running_nor_formal_complete(tmp_path):
    out = tmp_path / "H0"
    out.mkdir()
    (out / "Q64").mkdir()
    manifest = tmp_path / "source.sha256"
    manifest.write_text("test\n")
    run.store(out / "registration.json",
              dict(protocol="gemma-combined-sparse-h0-v1", gpu=run.GPU,
                   offers=list(run.ORDER), cap=2048, p=[1, 4], sources=receipt.sha(manifest),
                   cases=[dict(index=i) for i in range(90)]))
    (out / "worker.exit").write_text("1\n")
    status = receipt.status(tmp_path)
    assert status["tiers"][0]["state"] == "stopped_incomplete"
    assert status["tiers"][1]["state"] == "not_started"
    assert status["holder"] is None


def test_standalone_q128_checks_real_width_and_does_not_claim_pairs(tmp_path):
    out = tmp_path / "H0"
    tier = out / "Q128"
    tier.mkdir(parents=True)
    manifest = tmp_path / "source.sha256"
    manifest.write_text("test\n")
    sources = receipt.sha(manifest)
    cases = [dict(index=i, task_id=f"task/{i}", seed=i, input_sha256="a"*64) for i in range(90)]
    witness = dict(candidate_called=False)
    run.store(out / "first-blocked.json", witness)
    run.store(out / "registration.json",
              dict(protocol="gemma-combined-sparse-q128-h0-standalone-v1", gpu=run.GPU,
                   q=128, p=[1, 4], cap=2048, fixed=True, opens=False, sources=sources,
                   cases=cases, witness=witness))
    eos = dict(sealed_prefix=[124, 252], eos_local_end=4, physical_decoder_width=128,
               tick=1, head=0, eos_id=106, output_length=4)
    for i in run.ANCHORS:
        run.store(tier / f"{i:02d}.json", dict(cases[i], q=128, N=3, F=2, decoder_F=2,
                  decoder_Q=256, encoder_F=0, encoder_Q=0, max_decoder_width=128, correct=True,
                  eos=eos, output_length=4, output_sha256="b"*64, physical_trace_sha256="c"*64))
    run.store(tier / "qualification.json",
              dict(protocol="gemma-combined-sparse-q128-h0-standalone-v1", gpu=run.GPU,
                   q=128, cases=list(run.ANCHORS), physical_eos=[dict(index=i, **eos) for i in run.ANCHORS],
                   sources=sources, equality_to_parent="not tested"))
    result = receipt.standalone_q128(tmp_path)
    assert (result["state"], result["measured_cases"], result["pairs"]) == ("formal_running", 3, 0)
    path = tier / "01.json"
    bad = dict(receipt.read(path), decoder_Q=257)
    path.unlink()
    run.store(path, bad)
    with pytest.raises(RuntimeError, match="bad standalone Q128 bill"):
        receipt.standalone_q128(tmp_path)
