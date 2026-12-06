"""SDAR and LLaDA have identical menus but incompatible response corpora."""
import json
from hashlib import sha256

import numpy as np
import pytest

from bdlm_serving.methods.t2t.mud_response import MUDResponse
from bdlm_serving.runtime.mixedq_gain_table import GainTable, build_gain_table


OFFERS = (4, 8, 16, 32, 64)


def path(question, cohort, outcomes):
    state = [0, 0, [32, 12, 8, 4], None, None, None, None,
             [[y, 1, 0, q, 0] for q, y in zip(OFFERS, outcomes)]]
    return [question, "native", "math", cohort, "eos", [state]]


def corpus():
    return dict(model="sdar", B=32, index_sha256="index", paths=[
        path(0, "frozen90", [0, 2, 3, 10]),
        path(90, "extension90", [4, 8, 16, 32, 64]),
    ])


def test_sdar_table_roundtrip(tmp_path):
    source, output = tmp_path / "atlas.json", tmp_path / "table.npz"
    raw = json.dumps(corpus()).encode()
    source.write_bytes(raw)
    args = dict(atlas_sha256=sha256(raw).hexdigest(), block_size=32, offers=OFFERS)
    with pytest.raises(ValueError, match="identity mismatch"):
        build_gain_table(source, output, index_sha256="index")
    build_gain_table(source, output, index_sha256="index", model="sdar")
    with pytest.raises(ValueError, match="does not match"):
        GainTable(output, **args)
    table = GainTable(output, model="sdar", **args)
    assert [table.get(12, 8, 4, q) for q in OFFERS[:-1]] == pytest.approx([0, 2, 3, 10])
    assert table.get(12, 8, 4, 64) is None


def test_sdar_conditional_offer_uses_only_measured_pairs():
    data = corpus()
    data["paths"].append(path(1, "frozen90", [1, 2, 3, 4, 7]))
    model = MUDResponse(data, model="sdar", index_sha256="index")
    assert model.estimate(12, 8, 4, 32)["pool_questions"] == 2
    q64 = model.estimate(12, 8, 4, 64)
    assert q64["pool_questions"] == 1
    assert q64["m2t"] == pytest.approx(7)


def test_legacy_tables_are_llada_only(tmp_path):
    output = tmp_path / "legacy.npz"
    np.savez_compressed(output, gains=np.zeros((33, 33, 33, 5)),
                        offers=OFFERS, atlas_sha256="digest")
    args = dict(atlas_sha256="digest", block_size=32, offers=OFFERS)
    assert GainTable(output, **args).get(0, 0, 0, 64) == 0
    with pytest.raises(ValueError, match="does not match"):
        GainTable(output, model="sdar", **args)
