import pytest

from release.benchmark_queue import measurement_count, measurement_rows


@pytest.mark.parametrize("unique,expected", [
    (1319, [1328, 1344, 1344, 1408, 1536]),
    (164, [176, 192, 256, 512, 1024]),
    (500, [512, 512, 512, 512, 1024]),
    (541, [544, 544, 576, 640, 1024]),
])
def test_complete_split_and_cyclic_padding(unique, expected):
    for batch, count in zip((16, 32, 64, 128, 256), expected):
        rows = list(measurement_rows(unique, batch))
        assert len(rows) == measurement_count(unique, batch) == count
        assert [i for _, i, score in rows if score] == list(range(unique))
        assert all(i == n % unique for n, i, _ in rows)
        assert count % batch == 0
