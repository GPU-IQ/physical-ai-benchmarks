import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from click.testing import CliRunner

from gpuiq_bench.cli.main import cli
from gpuiq_bench.core.bundle import smoke, verify
from gpuiq_bench.core.manifest import validate_manifest
from gpuiq_bench.core.storage import reserve


def test_collision(tmp_path):
    def attempt(_):
        try:
            reserve(tmp_path, "same")
            return True
        except FileExistsError:
            return False

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(attempt, range(20))) == 1
    for bad in ["../bad", "a/b", ".", ""]:
        with pytest.raises(ValueError):
            reserve(tmp_path, bad)
    (tmp_path / ".git").mkdir()
    with pytest.raises(ValueError):
        reserve(tmp_path, "x")


def test_interrupt(tmp_path):
    def stop():
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        smoke(tmp_path, "bad", telemetry=stop)
    assert (tmp_path / "bad/FAILED").exists()
    with pytest.raises(ValueError):
        verify(tmp_path / "bad")
    with pytest.raises(FileExistsError):
        smoke(tmp_path, "bad")


def test_cli_bundle(tmp_path):
    runner = CliRunner()
    args = ["smoke", "--root", str(tmp_path), "--run-id", "demo"]
    assert runner.invoke(cli, args).exit_code == 0
    assert runner.invoke(cli, args).exit_code != 0
    path = tmp_path / "demo"
    assert runner.invoke(cli, ["verify-bundle", str(path)]).exit_code == 0
    m = json.loads((path / "manifest.json").read_bytes())
    for change in [dict(schema_version="0.3"), dict(synthetic=False), dict(execution={})]:
        assert validate_manifest(m | change)
    (path / "requests.jsonl").write_text("")
    with pytest.raises(ValueError):
        verify(path)
    (path / "requests.jsonl").unlink()
    with pytest.raises(ValueError):
        verify(path)


def test_fake_clock(tmp_path):
    path = smoke(tmp_path, "ticks", iter(range(100)).__next__, lambda: {"watts": 0})
    verify(path)
    assert json.loads((path / "telemetry.jsonl").read_bytes())["watts"] == 0


def test_link(tmp_path):
    link = tmp_path / "link"
    try:
        link.symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("requires Windows symlink permission")
    with pytest.raises(ValueError):
        reserve(link, "unsafe")


def test_unavailable(tmp_path, monkeypatch):
    from gpuiq_bench.cli import doctor

    monkeypatch.setattr(doctor, "_run", lambda cmd: (False, "unavailable"))
    checks = list(doctor.preflight("vllm", None, tmp_path))
    assert not any(c.ok for c in checks if c.name != "disk")
