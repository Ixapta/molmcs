"""Run the packaged reproduction benchmark."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

from molmcs.release_verify import (
    ReproMode, RegressionStatus, run_repro_benchmark, render_repro_markdown,
)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=ReproMode, choices=tuple(ReproMode),
                        default=ReproMode.OFFLINE_SMOKE)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--library-path", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    report = run_repro_benchmark(args.mode, threads=args.threads, library_path=args.library_path)
    payload = json.dumps(asdict(report), indent=2, allow_nan=False)
    if args.json_out is not None:
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    print(render_repro_markdown(report), end="")
    return 0 if report.status is RegressionStatus.PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
