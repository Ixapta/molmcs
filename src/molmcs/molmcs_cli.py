"""Command-line access to the v5 molecule adapters."""

import argparse
from dataclasses import asdict
from importlib import util
import json
from pathlib import Path
import sys

from .fep_mapper import (
    FepMappingPolicy, FepScoringMetric, MatrixObjective, compute_similarity_matrix, map_fep_pair,
)
from .rdkit_dropin import FindMCS, FindMCES, McesConnectivity
from .v5_engine import RingPolicy, ValencePolicy, load_v5_engine


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pair, fep, matrix, info = (commands.add_parser(name) for name in ("pair", "fep", "matrix", "info"))
    for command in (pair, fep, matrix, info):
        command.add_argument("--library-path", type=Path)
        command.add_argument("--json-out", type=Path)
    for command in (pair, fep):
        command.add_argument("--left", required=True)
        command.add_argument("--right", required=True)
    for command in (pair, matrix):
        command.add_argument("--mode", type=MatrixObjective, choices=tuple(MatrixObjective),
                             default=MatrixObjective.FMCS_CONNECTED)
        command.add_argument("--ring-policy", type=RingPolicy, choices=tuple(RingPolicy),
                             default=RingPolicy.RELAXED)
    pair.add_argument("--valence-policy", type=ValencePolicy, choices=tuple(ValencePolicy),
                      default=ValencePolicy.RELAXED)
    fep.add_argument("--policy", type=FepMappingPolicy, choices=tuple(FepMappingPolicy),
                     default=FepMappingPolicy.RING_PRESERVING)
    matrix.add_argument("--smiles-file", type=Path, required=True,
                        help="One SMILES per line, optionally followed by a label")
    matrix.add_argument("--threads", type=int, default=1)
    matrix.add_argument("--metric", type=FepScoringMetric, choices=tuple(FepScoringMetric),
                        default=FepScoringMetric.JOHNSON_SIMILARITY)
    return parser


def _matrix(args):
    molecules, labels = [], []
    for line in args.smiles_file.read_text(encoding="utf-8").splitlines():
        fields = line.split(maxsplit=1)
        if fields and not fields[0].startswith("#"):
            molecules.append(fields[0])
            labels.append(fields[1] if len(fields) == 2 else str(len(labels)))
    if not molecules:
        raise ValueError("SMILES file contains no molecules")
    result = compute_similarity_matrix(
        molecules, labels=labels, objective=args.mode, ring_policy=args.ring_policy,
        metric=args.metric, threads=args.threads, library_path=args.library_path,
    )
    return {
        "labels": result.labels, "objective": result.objective, "metric": result.metric,
        "threads": result.threads, "wall_ns": result.wall_ns,
        "bond_counts": result.bond_counts.tolist(), "atom_counts": result.atom_counts.tolist(),
        "similarity": result.similarity.tolist(),
    }


def _pair(args):
    kwargs = dict(ring_policy=args.ring_policy, library_path=args.library_path)
    if args.mode is MatrixObjective.FMCS_CONNECTED:
        return asdict(FindMCS((args.left, args.right), valence_policy=args.valence_policy, **kwargs))
    connectivity = McesConnectivity.CONNECTED if args.mode is MatrixObjective.MCES_CONNECTED else (
        McesConnectivity.DISCONNECTED
    )
    result, = FindMCES(args.left, args.right, connectivity=connectivity,
                       matchValences=args.valence_policy is ValencePolicy.STRICT, **kwargs)
    payload = asdict(result)
    payload["bondMap"] = payload.pop("_bond_matches")
    payload["atomMap"] = payload.pop("_atom_matches")
    return payload


def _info(args):
    from . import __version__

    return {
        "version": __version__,
        "engine": load_v5_engine(args.library_path).name,
        "optional_ecosystems": {
            name: util.find_spec(name) is not None for name in ("rdkit", "openfe", "kartograf", "lomap")
        },
    }


def run_molmcs_cli(argv=None) -> int:
    """Execute a subcommand and return its process exit status."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return exc.code
    try:
        if args.command == "fep":
            payload = asdict(map_fep_pair(args.left, args.right, policy=args.policy,
                                          library_path=args.library_path))
        else:
            payload = {"pair": _pair, "matrix": _matrix, "info": _info}[args.command](args)
        output = json.dumps(payload, sort_keys=True, allow_nan=False) + "\n"
        if args.json_out is None:
            sys.stdout.write(output)
        else:
            args.json_out.write_text(output, encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"molmcs: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    return run_molmcs_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
