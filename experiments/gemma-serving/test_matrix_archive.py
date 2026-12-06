"""Evidence separation for the four-arm Gemma comparison plot."""
from importlib import import_module

import pytest

assemble = import_module("experiments.gemma-serving.plot_speed").assemble


def receipt(method="mixedq", **kwargs):
    return dict(schema="gemma-serving-audit-v1", method=method, run="fixture",
                batch_size=4, status="oom", failure_sha256="f" * 64, **kwargs)


def test_all_margins_at_one_bs_are_distinct():
    cells = assemble([receipt(headroom_percent=p) for p in (10, 0, 20, 30)], partial=True)
    assert len(cells) == 4 and ("mixedq-0", 4) in cells
    with pytest.raises(ValueError, match="duplicate"):
        assemble([receipt(headroom_percent=10)] * 2, partial=True)


@pytest.mark.parametrize("bad", [
    receipt(), receipt(headroom_percent=False), receipt(method="mixedq-10"),
    receipt(headroom_percent=10, diagnostic_only=True),
    receipt(method="native", headroom_percent=10),
])
def test_unidentified_or_mislabeled_receipts_cannot_enter_plot(bad):
    with pytest.raises(ValueError):
        assemble([bad], partial=True)


def test_headroom_counts_use_request_participations_not_served_requests():
    counts = import_module("experiments.gemma-serving.plot_speed").upgrade_counts
    r = dict(batch_size=2, headroom_percent=10, decoder_F=3, participations=5,
             physical_Q=24, planning=dict(waves=3, fallback_waves=0, upgraded_waves=1,
             upgraded_requests=2, zero_gain_upgrades=1, base_rows=20, additional_rows=4))
    row = counts(r)
    assert (row["upgraded_wave_fraction"], row["upgraded_participation_fraction"],
            row["extra_q_per_participation"]) == (1/3, 2/5, 4/5)
    with pytest.raises(ValueError, match="headroom"):
        counts(dict(r, headroom_percent=0))
