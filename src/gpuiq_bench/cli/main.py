"""GPU IQ Physical AI Benchmark Lab CLI.

Commands marked NOT YET IMPLEMENTED below are registered so the full
intended CLI surface (spec §11) is discoverable via --help, but they exit
non-zero rather than silently doing nothing or faking output. Do not remove
a stub without implementing it for real; do not implement a command
without first reading the relevant spec track section and docs/methodology.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from gpuiq_bench.cli.doctor import run_checks
from gpuiq_bench.cli.models_registry import list_models as _list_models
from gpuiq_bench.cli.tracks import TRACKS
from gpuiq_bench.core import bundle
from gpuiq_bench.core.manifest import validate_manifest

console = Console()


def _not_implemented(command: str, track_hint: str = "") -> None:
    hint = f" (part of {track_hint})" if track_hint else ""
    console.print(
        f"[yellow]'{command}' is not yet implemented in this v0.1 scaffold{hint}.[/yellow]\n"
        f"See the architecture review / development roadmap for sequencing. "
        f"This command exists in --help so the intended CLI surface (spec §11) is discoverable."
    )
    sys.exit(2)


@click.group()
@click.version_option(package_name="gpuiq-bench")
def cli() -> None:
    """GPU IQ Physical AI Benchmark Lab."""


@cli.command()
@click.option("--backend", type=click.Choice(["hf","vllm"]))
@click.option("--checkpoint",type=click.Path(path_type=Path))
@click.option("--disk",type=click.Path(path_type=Path),default=".")
def doctor(backend,checkpoint,disk) -> None:
    """Validate the local environment (GPU, Docker, Nsight, Python deps)."""
    results = run_checks()
    if backend:
        from .doctor import preflight
        results = [results[0], *preflight(backend,checkpoint,disk)]
    table = Table(title="Environment Check")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail")
    any_failed = False
    for r in results:
        status = "[green]OK[/green]" if r.ok else "[red]FAIL[/red]"
        if not r.ok:
            any_failed = True
        table.add_row(r.name, status, r.detail)
    console.print(table)
    if any_failed:
        console.print("[yellow]One or more checks failed - see docker/README.md.[/yellow]")
        sys.exit(1)


@cli.command(name="list-models")
def list_models_cmd() -> None:
    """List registered model/serving-combination configs (configs/models/*.yaml)."""
    entries = _list_models()
    table = Table(title="Registered Models")
    table.add_column("ID")
    table.add_column("Serving Engine")
    table.add_column("Reference Checkpoint?")
    table.add_column("Status")
    for e in entries:
        table.add_row(
            e.id,
            e.serving_engine,
            "yes" if e.is_reference_checkpoint else "no",
            e.status,
        )
    console.print(table)


@cli.command(name="list-tracks")
def list_tracks_cmd() -> None:
    """List benchmark tracks A-P with priority and implementation status."""
    table = Table(title="Benchmark Tracks")
    table.add_column("ID")
    table.add_column("Name")
    table.add_column("Priority")
    table.add_column("Implemented?")
    for t in TRACKS:
        table.add_row(t.id, t.name, t.priority, "yes" if t.implemented else "no")
    console.print(table)


@cli.command()
@click.option("--manifest", "manifest_path", type=click.Path(exists=True), required=True,
              help="Path to a manifest.json to validate against the experiment-manifest schema.")
def validate(manifest_path: str) -> None:
    """Validate a manifest.json against results/schemas/experiment-manifest.schema.json."""
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    errors = validate_manifest(manifest)
    if errors:
        console.print(f"[red]{len(errors)} validation error(s):[/red]")
        for e in errors:
            console.print(f"  - {e}")
        sys.exit(1)
    console.print("[green]Manifest is valid.[/green]")


@cli.command()
@click.option("--track", required=True)
@click.option("--config", "config_path", type=click.Path(), default=None)
def run(track: str, config_path: str | None) -> None:
    """Run a benchmark track. NOT YET IMPLEMENTED — Tracks A-D are the v0.1 target."""
    _not_implemented("run", f"Track {track}")


@cli.command()
@click.option("--track", required=True)
def profile(track: str) -> None:
    """Run a Nsight-instrumented profiling pass. NOT YET IMPLEMENTED (Track F)."""
    _not_implemented("profile", "Track F")


@cli.command()
@click.option("--robots", type=int, required=True)
@click.option("--action-hz", type=float, required=True)
def fleet(robots: int, action_hz: float) -> None:
    """Run the robot fleet simulator. NOT YET IMPLEMENTED (Track J)."""
    _not_implemented("fleet", "Track J")


@cli.command()
@click.option("--rtt-ms", type=float, required=True)
@click.option("--jitter-ms", type=float, default=0.0)
def network(rtt_ms: float, jitter_ms: float) -> None:
    """Run network-impairment benchmarks. NOT YET IMPLEMENTED (Track K)."""
    _not_implemented("network", "Track K")


@cli.command()
@click.option("--run-id", "run_ids", multiple=True, required=True)
def compare(run_ids: tuple[str, ...]) -> None:
    """Compare two or more completed runs. NOT YET IMPLEMENTED."""
    _not_implemented("compare")


@cli.command()
@click.option("--run-id", required=True)
def report(run_id: str) -> None:
    """Generate a human-readable report for a run. NOT YET IMPLEMENTED."""
    _not_implemented("report")


@cli.command()
@click.option("--run-id", required=True)
def verify(run_id: str) -> None:
    """Independently re-verify a run's statistical calculations. NOT YET IMPLEMENTED."""
    _not_implemented("verify")


@cli.command()
def dashboard() -> None:
    """Launch the local read-only results dashboard. NOT YET IMPLEMENTED."""
    _not_implemented("dashboard")


@cli.command()
@click.option("--root",required=True,type=click.Path(path_type=Path))
@click.option("--run-id",required=True)
@click.option("--dry-run",is_flag=True)
def smoke(root,run_id,dry_run):
    """Reserve and write a SYNTHETIC CPU fixture."""
    try:
        click.echo(f"SYNTHETIC {bundle.smoke(root,run_id,dry=dry_run)}")
    except (ValueError,OSError) as exc:
        raise click.ClickException(str(exc)) from exc


@cli.command()
@click.argument("path",type=click.Path(path_type=Path))
def verify_bundle(path):
    """Verify synthetic artifacts and event accounting."""
    try:
        bundle.verify(path)
    except Exception as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("SYNTHETIC bundle verified")


if __name__ == "__main__":
    cli()
