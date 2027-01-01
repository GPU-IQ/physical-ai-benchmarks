import pytest
from check_delay import ticks, validate


def test_resolution():
    assert [ticks(ms) for ms in (0, 5, 10, 20, 40, 80, 150, 250)] == [0, 1, 1, 1, 1, 2, 3, 5]
    with pytest.raises(ValueError):
        ticks(-1)


def test_frozen_clock():
    r = dict(
        elapsed=0.05,
        waited=1,
        actions=[[0] * 7] * 8,
        normalized=[[0] * 7] * 8,
        sent=0,
        start=1,
        end=2,
        received=3,
    )
    validate(r)
    r["elapsed"] = 0
    with pytest.raises(ValueError):
        validate(r)
