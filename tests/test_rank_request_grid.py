import json
from pathlib import Path

import pytest

from tools.rank_request_grid import rank


MANIFEST = json.loads((Path(__file__).resolve().parents[1] /
                       "benchmarks/frozen90/manifest.json").read_text())


def rows():
    return [dict(t, arm=a, model="gemma", q=64, verified=True, device=str(t["index"] % 2),
                 input_sha256=t["prompt_sha256"], executor_sha256="f" * 64, N=8,
                 F=2, decoder_F=1, encoder_F=1, decoder_Q=16, peak_q=16, correct=True)
            for t in MANIFEST["samples"] for a in ("lo", "mid", "hi")]


def check(records):
    return rank(records, MANIFEST, model="gemma", q=64, arms=["lo", "mid", "hi"], anchor="mid")


def test_rank_quality_first_and_exact_tie():
    r = rows()
    assert check(r)["order"] == ["mid", "lo", "hi"]
    r[0].update(correct=False, N=1000)
    r[2].update(N=9)
    v = check(r)
    assert v["order"] == ["hi", "mid", "lo"]
    assert v["cohorts"]["original30"]["lo"]["losses"] == [0]
    assert v["cohorts"]["new60"]["lo"]["correct"] == 60


@pytest.mark.parametrize("mutate", [
    lambda r: r.pop(), lambda r: r.append(r[0]), lambda r: r[2].update(peak_q=65),
    lambda r: r[2].update(device="other"), lambda r: r[2].update(seed=-1),
    lambda r: r[2].update(executor_sha256="another"), lambda r: r[0].update(F=3),
    lambda r: r[1].update(verified=False), lambda r: r[1].update(decoder_Q=20)])
def test_reject_unpaired_or_incomplete(mutate):
    r = rows()
    mutate(r)
    with pytest.raises(ValueError):
        check(r)
