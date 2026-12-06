from types import SimpleNamespace

import pytest


def test_ragged_joint_edges():
    t = pytest.importorskip("torch")
    from bdlm_serving.runtime.mixedq_llada_v1 import _HostScores, _device_wave_edits, _select_host_edits

    # Tied weak MASK in head, strong MASK in successor, exact T2T cutoff,
    # empty sampler, all-dirty writeback, and strong-token == previous-token.
    pos = [(32, 33, 35, 64, 65), (), (97, 99, 101), (160,)]
    old = [[19, 19, 6, 19, 19], [], [2, 19, 3], [19]]
    tokens = [[5, 6, 7, 8, 9], [], [3, 19, 4], [1]]
    conf = [[.85, .85, .5, .99, .7], [], [.501, .99, .49], [.01]]
    calls = [SimpleNamespace(sampled=p) for p in pos]
    states = [SimpleNamespace(mask_id=19, ctrl=SimpleNamespace(ids=dict(zip(p, os))))
              for p, os in zip(pos, old)]
    score = t.tensor(sum(conf, []), dtype=t.float32)
    out = _device_wave_edits(t.tensor(sum(tokens, [])), score, calls, states)
    for i, (p, packet) in enumerate(zip(pos, out)):
        if not p:
            assert packet is None
            continue
        fp32 = t.tensor(conf[i], dtype=t.float32).tolist()
        assert packet.scores.confidence == fp32
        assert packet.olds == old[i]
        assert packet.edits == _select_host_edits(p, old[i], _HostScores(tokens[i], fp32), 19)
