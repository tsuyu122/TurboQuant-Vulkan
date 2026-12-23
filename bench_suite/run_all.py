"""End-to-end entry point: run the full bench, then render the report."""

from __future__ import annotations

import argparse
import sys

from bench_suite import runner, report


def main() -> int:
    # The runner takes the whole command line; the report only needs --out.
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--out", default="bench_suite/results/raw.json")
    raw = shared.parse_known_args()[0].out
    rc = runner.main()
    if rc != 0:
        return rc
    return report.main(["--raw", raw])


if __name__ == "__main__":
    sys.exit(main())
