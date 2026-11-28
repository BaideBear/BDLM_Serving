from copy import deepcopy

import pytest

from experiments.t2t.serving_slots import fixed90_gate
from tools import gemma_fixed90_q64 as q64
from tools.gemma_fixed_physical_rows import digest


def producers():
    a0 = dict(indices=[45, 89], uuid=q64.UUID0, runner_sha256="1"*64)
    a3 = dict(indices=[0, 44], uuid=q64.UUID3, runner_sha256="2"*64)
    source = {q64.shared.CORE: q64.shared.EXECUTOR, q64.shared.SCORING: q64.physical.SCORER_SHA}
    return a0, a3, source, source.copy()


def test_composite_binds_both_runners_and_rejects_shard_or_runtime_drift():
    args = producers()
    pin = q64.composite_pin(*args)
    for lane in (0, 1):
        changed = deepcopy(args)
        changed[lane]["runner_sha256"] = "3"*64
        assert digest(q64.composite_pin(*changed)) != digest(pin)
    args[0]["indices"] = [44, 89]
    with pytest.raises(ValueError, match="partition"):
        q64.composite_pin(*args)
    a0, a3, s0, s3 = producers()
    s3[q64.shared.CORE] = "0"*64
    with pytest.raises(ValueError, match="Executor/scorer"):
        q64.composite_pin(a0, a3, s0, s3)
    s3[q64.shared.CORE] = s0[q64.shared.CORE]
    s0["bdlm_serving/methods/t2t/serving_profiles.py"] = "0"*64
    with pytest.raises(ValueError, match="Serving dependency"):
        q64.composite_pin(a0, a3, s0, s3)


@pytest.mark.parametrize("paths", [["./x", "x"], ["../x"], ["/x"]])
def test_manifest_rejects_duplicate_or_unowned_paths(paths):
    with pytest.raises(ValueError, match="manifest path"):
        q64.listing("".join(f"{'a'*64}  {p}\n" for p in paths).encode())


def test_q64_composite_gate_contract_and_rescore_required():
    samples = [dict(index=i, task_id=f"test/{i}", dataset="gsm8k", seed=17000+i) for i in range(90)]
    fields = ("native_input_sha256", "native_raw_sha256", "native_receipt_sha256", "receipt_sha256", "raw_sha256")
    rows = {s["index"]: dict(s, N=10, F=2, Q=64, peak=64, decoder_F=1, encoder_F=1, encoder_Q=256,
                            prefill_Q=3, over=0, build_Q=0, rolling_Q=64, later_first_full_F=0,
                            later_first_full_Q=0, extra_full_admission_F=0, terminal="eos", correct=True,
                            official_rescore_verified=True, native_prompt_verified=True,
                            **{k:digest([s,k]) for k in fields}) for s in samples}
    pin = q64.composite_pin(*producers())
    source = digest(pin)
    evidence = dict(producer_pin=pin)
    doc = q64.shared.document(64, rows, evidence, {}, {}, producer_pin=pin)
    lock = {(doc["model"], 64): (doc["executor_sha256"], source, doc["checkpoint"], doc["scorer"])}
    key, groups = fixed90_gate.audited(doc, samples, lock)
    assert key == ("gemma", 64)
    assert groups["frozen90"]["history_Q"] == 90*64
    assert doc["cases"]["89"]["native_prompt_verified"] is True
    with pytest.raises(ValueError, match="composite producer"):
        q64.shared.document(64, rows, evidence, {}, {}, producer_pin=dict(pin, offer=32))
    rows[89]["official_rescore_verified"] = False
    with pytest.raises(ValueError, match="Unverified case"):
        q64.shared.document(64, rows, evidence, {}, {}, producer_pin=pin)
