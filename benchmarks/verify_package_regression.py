"""Run the packaged regression gate."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

from molmcs.release_verify import (
    RegressionMode, RegressionStatus, verify_package_regression,
)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=RegressionMode, choices=tuple(RegressionMode),
                        default=RegressionMode.OFFLINE_TIER1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--library-path", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    report = verify_package_regression(args.mode, threads=args.threads, library_path=args.library_path)
    payload = json.dumps(asdict(report), indent=2, allow_nan=False)
    if args.json_out is not None:
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if report.status is RegressionStatus.PASS else 1


if __name__ == "__main__":
    raise SystemExit(main())
