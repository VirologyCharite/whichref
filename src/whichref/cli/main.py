from __future__ import annotations

import argparse

from whichref import __version__
from whichref.cli.align import add_align_subcommand
from whichref.cli.cluster import add_cluster_subcommand
from whichref.cli.index import add_index_subcommand
from whichref.cli.merge_align import add_merge_align_subcommand


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whichref",
        description="Compare sequencing reads against a set of references.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_index_subcommand(subparsers)
    add_align_subcommand(subparsers)
    add_merge_align_subcommand(subparsers)
    add_cluster_subcommand(subparsers)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
