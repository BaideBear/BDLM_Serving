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
