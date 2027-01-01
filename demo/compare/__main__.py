# SPDX-License-Identifier: LGPL-3.0-or-later
# This file is part of CubicalRipser. See LICENSE and COPYING for details.
"""Run the batch comparison or the detailed GUDHI benchmark."""

import argparse
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="python -m demo.compare", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("software", help="compare programs and write a Markdown report")
    commands.add_parser("gudhi", help="run detailed Python/CLI/GUDHI correctness and regression checks")
    # Each benchmark parses its own options, including its subcommand help.
    mode = parser.parse_args(argv[:1]).command
    if mode == "software":
        from .batch import main as run
    else:
        from .detailed import main as run
    return run(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
