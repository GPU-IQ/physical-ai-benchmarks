import csv
import hashlib
import json
import pytest
from reproduce import BASE, check, JOBS
from rescore import score


def test_integrity(tmp_path):
    p = tmp_path / "fixture"
    pins = {p.name: hashlib.sha256(b"ab").hexdigest()}
    p.write_bytes(b"ab")
    check(tmp_path, pins)
    p.write_bytes(b"ac")
    with pytest.raises(ValueError):
        check(tmp_path, pins)
    p.unlink()
    with pytest.raises(ValueError):
        check(tmp_path, pins)


def test_boundary_and_drops():
    r = dict(planned=3, received=2, drops=[1], batches=[([[0, 0, 1], [0, 0, 0]], 1, 150000001, [])])
    assert score(r, 150) == (1, 1, 1)
    assert score(r, 151) == (2, 0, 1)
    r["drops"] = []
    with pytest.raises(ValueError):
        score(r, 150)


def test_tables():
    assert json.loads((BASE / "evidence.json").read_text()).keys() == JOBS.keys()
    for name, total, count in [("queue", 11880, 12), ("fleet", 19440, 30)]:
        rows = list(csv.DictReader((BASE / "tables" / f"{name}.csv").read_text().splitlines()))
        assert len(rows) == count
        assert sum(int(r["planned"]) for r in rows) == total
        for r in rows:
            assert int(r.get("good", r.get("ontime"))) + int(r["late"]) + int(r["dropped"]) == int(
                r["planned"]
            )
    assert len((BASE / "tables/deadline.csv").read_text().splitlines()) == 1681
    assert len((BASE / "tables/windows.csv").read_text().splitlines()) == 33
