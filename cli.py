"""
cli.py — Command-line interface for the MIR mastering pipeline.

Commands:
    master          Master a single track
    add-reference   Add a mastered track to the reference library
    batch           Batch master a folder of tracks
    list            List mastered tracks in the database
    analyze         Print MIR analysis of a track (no mastering)
"""

import json
import sys
from pathlib import Path

import click


@click.group()
def cli():
    """Smart Mastering Pipeline — powered by MIR + CLAP + pedalboard"""
    pass


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("-o", "--output", default=None, help="Output WAV path")
@click.option(
    "-t", "--target",
    default="streaming",
    type=click.Choice(["streaming", "club", "cinematic"]),
    show_default=True,
    help="Loudness target preset",
)
@click.option("--no-clap", is_flag=True, default=False, help="Skip CLAP embedding (faster)")
@click.option("--no-store", is_flag=True, default=False, help="Do not save to database")
def master(input_path, output, target, no_clap, no_store):
    """Master a single audio track."""
    import pipeline
    result = pipeline.run(
        input_path=input_path,
        output_path=output,
        target=target,
        use_clap=not no_clap,
        store=not no_store,
        verbose=True,
    )
    click.echo(f"\nOutput:    {result['output_path']}")
    click.echo(f"LUFS:      {result['lufs']:.1f}")
    click.echo(f"Target:    {result['params'].target_lufs} LUFS ({target})")
    click.echo(f"Source:    {result['params'].source}")
    if result.get("track_id"):
        click.echo(f"DB ID:     {result['track_id']}")


@cli.command("add-reference")
@click.argument("mastered_path", type=click.Path(exists=True))
@click.option("--no-clap", is_flag=True, default=False)
@click.option("--params", default=None, help="JSON string of known mastering params")
def add_reference(mastered_path, no_clap, params):
    """Add a mastered track to the reference library for future matching."""
    import pipeline
    try:
        params_dict = json.loads(params) if params else None
    except json.JSONDecodeError as e:
        raise click.BadParameter(f"Invalid JSON: {e}", param_hint="--params")
    entry_id = pipeline.add_reference(
        mastered_path=mastered_path,
        params_override=params_dict,
        use_clap=not no_clap,
        verbose=True,
    )
    click.echo(f"Reference added at index {entry_id}.")


@cli.command()
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("output_dir")
@click.option(
    "-t", "--target",
    default="streaming",
    type=click.Choice(["streaming", "club", "cinematic"]),
    show_default=True,
)
@click.option("--no-clap", is_flag=True, default=False)
def batch(input_dir, output_dir, target, no_clap):
    """Batch master all audio files in INPUT_DIR → OUTPUT_DIR."""
    import pipeline
    results = pipeline.batch(
        input_dir=input_dir,
        output_dir=output_dir,
        target=target,
        use_clap=not no_clap,
    )
    ok = [r for r in results if "error" not in r]
    fail = [r for r in results if "error" in r]
    click.echo(f"\nCompleted: {len(ok)}/{len(results)}  Failed: {len(fail)}")
    for r in fail:
        click.echo(f"  FAILED: {r.get('input', '?')} — {r.get('error')}")


@cli.command("list")
@click.option("-n", "--limit", default=20, show_default=True, help="Max rows to show")
def list_tracks(limit):
    """List mastered tracks stored in the database."""
    import db
    rows = db.list_all(limit=limit)
    if not rows:
        click.echo("No tracks in database yet.")
        return
    for r in rows:
        lufs = f"{r['lufs']:.1f}" if r.get("lufs") else "n/a"
        click.echo(
            f"{r['id'][:8]}  {lufs:>7} LUFS  {r['target']:12}  {Path(r['input_path']).name}"
        )


@cli.command()
@click.argument("input_path", type=click.Path(exists=True))
def analyze(input_path):
    """Print MIR feature analysis for a track (no mastering applied)."""
    import ingest
    import analyze as analyze_mod

    audio = ingest.load(input_path)
    features = analyze_mod.extract(audio["mono"], audio["sr_analysis"])

    # Pretty-print, skip mfcc list
    display = {k: v for k, v in features.items() if k != "mfcc"}
    click.echo(json.dumps(display, indent=2))


@cli.command()
@click.option("--import-refs", is_flag=True, default=False, help="Pull references from Stitch into local index")
@click.option("--no-clap", is_flag=True, default=False)
def stitch(import_refs, no_clap):
    """Google Stitch cloud sync — check connection and optionally import references."""
    import stitch as stitch_mod

    client = stitch_mod.StitchClient()

    # Health check
    try:
        tools = client.tools()
        click.echo(f"Stitch connected. Available tools: {len(tools)}")
        for t in tools:
            name = t.get("name", t) if isinstance(t, dict) else t
            click.echo(f"  - {name}")
    except Exception as e:
        click.echo(f"Stitch connection failed: {e}", err=True)
        return

    if import_refs:
        import search as search_mod
        import embed as embed_mod
        # Use fallback embedding dim (64) for safety
        index = search_mod.ReferenceIndex(dim=64)
        added = stitch_mod.import_references_from_stitch(index)
        click.echo(f"Imported {added} references from Stitch.")


if __name__ == "__main__":
    cli()
