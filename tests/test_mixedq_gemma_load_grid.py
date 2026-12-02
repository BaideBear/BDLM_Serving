import pytest

from tools.mixedq_gemma_load_grid import layout, paired_shapes, visible_work


def test_private_slabs_and_block_causal_ranges():
    q, reads, end = layout((32, 512, 256), 1023)
    assert q == [32, 256, 256, 256]
    assert [(r.start, r.stop) for r in reads] == [
        (0, 1279), (1280, 2559), (1280, 2815), (2816, 4095)
    ]
    assert end == 4096
    assert sum(n * len(r) for n, r in zip(q, reads)) == 800 * 1279 + 256 * 256


@pytest.mark.parametrize("qs,prefix", [([16], 512), ([32], -1), ([384], 0)])
def test_invalid_tier_or_prefix(qs, prefix):
    with pytest.raises(ValueError):
        layout(qs, prefix)


def test_paired_shapes_preserve_work_only_without_2b():
    cases = list(paired_shapes())
    assert any(len(u) >= 96 and 512 in m for _, u, m in cases)
    for _, uniform, mixed in cases:
        assert len(uniform) == len(mixed)
        assert sum(uniform) == sum(mixed)
        u_groups, u_reads, _ = layout(uniform, 512, reserve_for=mixed)
        m_groups, m_reads, _ = layout(mixed, 512)
        u_work = visible_work(u_groups, u_reads, 16, 2, 512)
        m_work = visible_work(m_groups, m_reads, 16, 2, 512)
        n_open = mixed.count(512)
        assert m_work["pairs"] - u_work["pairs"] == n_open * 256 * 256 * 16
        assert m_work["unique_kv_bytes"] - u_work["unique_kv_bytes"] == n_open * 256 * 2 * 512 * 4
        assert (u_reads == m_reads) == (n_open == 0)
