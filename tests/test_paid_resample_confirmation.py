from copy import deepcopy
from hashlib import sha256
import pytest
from tools.paid_resample_confirmation import physical


def example():
    reg = dict(index=5, task_id="task/5", dataset="d", seed=7, prompt_sha256="example")
    case = dict(reg, model="gemma", offer=32, decoder_F=1, decoder_Q=2, encoder_F=0,
                max_decoder_Q=2, output_ids_sha256=sha256(b"[5]").hexdigest(), status="complete")
    call = dict(event=dict(physical_decoder_positions=[7, 9], decoder_F=1, decoder_Q=2),
                measured=[[7, 9]], widths={str(i): [2] for i in range(85)})
    return dict(ids=[5], result=case, calls=[call], encoder=[dict(prefill=True)]), reg


def test_audit_checks_measured_q_and_delivered_tokens():
    raw, reg = example()
    assert physical(raw, reg, 32) == raw["result"]
    wrong_width = deepcopy(raw)
    wrong_width["calls"][0]["widths"]["3"] = [32]
    with pytest.raises(ValueError, match="wrong physical projection"):
        physical(wrong_width, reg, 32)
    raw["ids"] = [6]
    with pytest.raises(ValueError, match="delivered token IDs"):
        physical(raw, reg, 32)
