import pytest

from bdlm_serving.runtime.mixedq_host_kv import HostKVLeases


@pytest.mark.parametrize("need_sort", (False, True))
def test_lease_order_and_return(need_sort):
    pool = HostKVLeases(range(1, 9), (), need_sort=need_sort)
    a, b = pool.alloc(4), pool.alloc(2)
    assert a == (1, 2, 3, 4)
    assert b == (5, 6)
    pool.release(a)
    assert pool.alloc(7) is None
    c = pool.alloc(3)
    assert c == ((1, 2, 3) if need_sort else (7, 8, 1))
    with pytest.raises(RuntimeError, match="live"):
        pool.finish()
    pool.release(b)
    pool.release(c)
    assert pool.finish() == (
        ([4, 7, 8], [5, 6, 1, 2, 3]) if need_sort
        else ([2, 3, 4, 5, 6, 7, 8, 1], [])
    )
    with pytest.raises(RuntimeError, match="already freed"):
        pool.release(c)


@pytest.mark.parametrize("free,released", (([0, 1], []), ([1, 1], []), ([1], [1])))
def test_reject_invalid_native_pool(free, released):
    with pytest.raises(ValueError, match="exclusively"):
        HostKVLeases(free, released, need_sort=True)


def test_batched_retirement_keeps_order_and_clears_before_reuse(monkeypatch):
    from types import SimpleNamespace

    import torch

    from bdlm_serving.runtime import mixedq_host_kv
    from bdlm_serving.runtime.mixedq_request_srt import _Driver, _Live

    table = torch.full((4, 7), 42, dtype=torch.int32)
    host = HostKVLeases(range(1, 21), (), need_sort=False)
    first, second = host.alloc(3), host.alloc(5)
    returned, clears = [], []

    def free(row):
        length = {3: 3, 0: 5}[row]
        assert table[row, :length].tolist() == [0]*length
        returned.append(row)

    def clear(target, rows):
        rows = list(rows)
        clears.append(rows)
        for row, length in rows:
            target[row, :length] = 0
        return bool(rows)

    driver = object.__new__(_Driver)
    driver.host_kv_leases = host
    driver.batch_host_kv_clear = True
    driver.requests = SimpleNamespace(req_to_token=table, free=free, available_size=lambda: len(returned))
    a, b = _Live(None, 3, slots=list(first), allocations=[first]), _Live(None, 0, slots=list(second), allocations=[second])
    monkeypatch.setattr(mixedq_host_kv, "clear_request_rows", clear)
    driver.release_wave([a, b])
    assert clears == [[(3, 3), (0, 5)]] and returned == [3, 0]
    assert a.released and b.released
    assert host.finish()[0] == list(range(9, 21)) + list(first) + list(second)
    assert driver.decoder_reclaim_clear == (2, 8, 1)
    assert table[3, 3:].tolist() == [42]*4 and table[1].tolist() == [42]*7
