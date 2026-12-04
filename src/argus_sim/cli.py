"""Command-line interface for ArgusSim."""

import click

from . import __version__


@click.group()
def main() -> None:
    """ArgusSim command line (``asim``)."""


@click.command("defaults", short_help="Write ArgusSim config with default settings to CWD")
def defaults() -> None:
    """Write the default configuration to ``<run_name>.toml`` (``argussim.toml``) in the current working directory.

    Examples
    --------
    $ asim defaults

    """
    from . import config

    defaults_conf = config.Config(sim_version=__version__)
    out_path = config.write_config(defaults_conf)
    click.echo(f"Default config written to: {out_path}")


main.add_command(defaults)


@click.command(
    "survey",
    short_help="Run a Survey over a span and summarise every night",
    context_settings={"ignore_unknown_options": True, "help_option_names": []},
    add_help_option=False,
)
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def survey(args) -> None:
    """Run a Survey over a span (``--start`` with ``--end`` or ``--n-nights``); see ``asim survey --help``.

    Arguments are handled by :func:`argus_sim.survey_driver.build_parser`.
    """
    from .survey_driver import run

    run(list(args))


main.add_command(survey)


@click.command(
    "survey-merge",
    short_help="Merge the shards of a sharded survey run and summarise it",
    context_settings={"ignore_unknown_options": True, "help_option_names": []},
    add_help_option=False,
)
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def survey_merge(args) -> None:
    """Merge ``asim survey --shard K/N`` outputs; see ``asim survey-merge --help``.

    Arguments are handled by :func:`argus_sim.survey_driver.build_merge_parser`.
    """
    from .survey_driver import merge

    merge(list(args))


main.add_command(survey_merge)


@click.command(
    "psf-tables",
    short_help="Assign per-OTA PSF tables to a layout, or build a run's per-OTA sharpness cache",
    context_settings={"ignore_unknown_options": True, "help_option_names": []},
    add_help_option=False,
)
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def psf_tables(args) -> None:
    """``asim psf-tables make ...`` or ``asim psf-tables build``; see ``asim psf-tables --help``.

    Arguments are handled by :func:`argus_sim.psf_assignment.main`.
    """
    from .psf_assignment import main as run

    run(list(args))


main.add_command(psf_tables)


@click.command(
    "data",
    short_help="Download, verify or pack the published data products (visit store, PSF tables)",
    context_settings={"ignore_unknown_options": True, "help_option_names": []},
    add_help_option=False,
)
@click.argument("args", nargs=-1, type=click.UNPROCESSED)
def data(args) -> None:
    """``asim data list|path|fetch|verify|pack ...``; see ``asim data --help``.

    Arguments are handled by :func:`argus_sim.datasets.main`.
    """
    from .datasets import main as run

    run(list(args))


main.add_command(data)
