from __future__ import annotations

from click.testing import CliRunner

from gpuiq_bench.cli.main import cli


def test_list_tracks_runs_and_lists_all_sixteen():
    runner = CliRunner()
    result = runner.invoke(cli, ["list-tracks"])
    assert result.exit_code == 0
    for track_id in "ABCDEFGHIJKLMNOP":
        assert track_id in result.output


def test_list_models_runs_and_lists_registered_configs():
    # Use a wide terminal so rich doesn't truncate the ID column — a bare
    # substring check against truncated output would be a false negative,
    # not evidence the registry is broken.
    runner = CliRunner(env={"COLUMNS": "200"})
    result = runner.invoke(cli, ["list-models"])
    assert result.exit_code == 0
    assert "openvla-oft-hf-reference" in result.output


def test_unimplemented_command_exits_nonzero_not_silent():
    runner = CliRunner()
    result = runner.invoke(cli, ["run", "--track", "A"])
    assert result.exit_code == 2
    assert "not yet implemented" in result.output


def test_validate_rejects_invalid_manifest(tmp_path):
    bad = tmp_path / "manifest.json"
    bad.write_text("{}")
    runner = CliRunner()
    result = runner.invoke(cli, ["validate", "--manifest", str(bad)])
    assert result.exit_code == 1
