import json
import os
from pathlib import Path

import pytest

from experiments.t2t.serving_slots.ordered_p.gemma_next_boundary import (
    LANES, FORBIDDEN, load_mother, main,
)
from experiments.t2t.serving_slots.ordered_p.gemma_next_boundary_common import (
    B, OPEN, Auth, finalize_boundaries,
)


def event(i, encoded=False):
    return dict(tick=i, ordinal=i, encoded=bool(encoded), encoder_F=int(encoded), encoder_Q=B*encoded,
                q=OPEN, decoder_F=1, decoder_Q=OPEN,
                positions=[B*i+j for j in range(OPEN)],
                parts=[dict(ordinal=i, phase="sample", rows=list(range(OPEN)),
                            sampled=list(range(OPEN)))])


def trace(out_f=3):
    steps = [event(0, encoded=True)] + [event(1)]
    positions = [[1+B*i+j for j in range(OPEN)] for i in range(2)]
    return dict(steps=steps, positions=positions,
                encoder=[[[0], list(range(1))],
                         [[1]*B, list(range(B, B+B))]]), dict(decoder_F=2, encoder_F=1)


def test_finalize_attaches_exact_ledger_for_pair():
    tr, out = trace()
    ledger = [dict(tick=1, ordinal=1, decoder_F=1, decoder_Q=OPEN)]
    assert finalize_boundaries(out, tr, ledger) == [1]
    assert tr["boundaries"] is ledger


def test_finalize_rejects_mismatch_before_pair_reads_field():
    tr, out = trace()
    with pytest.raises(RuntimeError, match="missed/extra boundary"):
        finalize_boundaries(out, tr, [])
    assert "boundaries" not in tr


def test_a1_is_physical_index_one_and_not_a3():
    assert LANES["A0"]["q"] == 64 and LANES["A0"]["index"] == 0
    assert LANES["A1"]["q"] == 128 and LANES["A1"]["index"] == 1
    assert LANES["A1"]["gpu"] == "GPU-861c9b5d-1e73-2550-f832-b73988bc64ff"
    assert LANES["A1"]["gpu"] not in FORBIDDEN.values()
    assert FORBIDDEN[3] == "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c"


def test_control_envelope_is_unwrapped_to_exactly_ninety_rows(tmp_path):
    rows = {str(i): {"i": i} for i in range(90)}
    doc = {"schema": "gemma-next-frozen-S-mother-v1", "q": 128, "p": [1, 4],
           "rows": rows}
    path = tmp_path / "controls.json"
    path.write_text(json.dumps(doc))
    assert set(map(int, load_mother(path, 128))) == set(range(90))
    with pytest.raises(RuntimeError, match="unexpected S-mother envelope"):
        load_mother(path, 64)
    bad = dict(doc, rows={str(i): {} for i in range(89)})
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad))
    with pytest.raises(RuntimeError, match="incomplete sealed S mother"):
        load_mother(bad_path, 128)


def test_qualified_receipt_is_exclusive_and_valid_json(tmp_path):
    path = tmp_path / "qualified.json"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump({"ok": True}, stream)
    assert path.read_text() == '{"ok": true}'
    with pytest.raises(FileExistsError):
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
