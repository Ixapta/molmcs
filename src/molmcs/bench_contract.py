"""Comparator adapters whose records claim only what ran on this host.

RDKit comparators run in a worker. The McSplit family runs through a caller-supplied executable,
pinned by SHA-256, that reads the same JSON job (graphs as encode_graph hex) and prints the same
result line as the worker.
"""

import hashlib
import hmac
import importlib.util
import json
import os
import re
import resource
import secrets
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from molmcs.bijection_oracle import ReferenceResult, SolveStatus, _pair_digest
from molmcs.chem_graph import (
    BondCompare, BondOrder, McsConfig, MolGraph, ObjectiveMode, RuleMode,
    decode_graph, encode_graph, normalize_config,
)

_SESSION_KEY = secrets.token_bytes(32)


class Comparator(StrEnum):
    RDFMCS = "rdFMCS"
    RDRASCAL = "rdRascalMCES"
    MCSPLIT_DAL = "McSplitDAL"
    RRSPLIT = "RRSplit"
    MCSPLIT_DAL_PR = "McSplitDAL+PR"


Availability = StrEnum("Availability", "INSTALLED ABSENT IDENTITY_MISMATCH")
Origin = StrEnum("Origin", "MEASURED MODELED NOT_EXECUTED")
Outcome = StrEnum(
    "Outcome", "COMPLETED CANCELLED TIMEOUT MEMORY_LIMIT FAILED COMPARATOR_ABSENT UNSUPPORTED"
)
ParityVerdict = StrEnum("ParityVerdict", "MATCH MISMATCH INELIGIBLE")

_RDKIT = (Comparator.RDFMCS, Comparator.RDRASCAL)


@dataclass(frozen=True)
class ExternalSolver:
    path: Path
    sha256: str


@dataclass(frozen=True)
class ComparatorRecord:
    """One run. Only MEASURED bears a seal, issued by run_comparator."""

    comparator: Comparator
    origin: Origin
    outcome: Outcome
    config: McsConfig
    pair_digest: str
    value: tuple[int, ...]
    elapsed_ns: int
    implementation: str
    seal: str = ""

    def __post_init__(self) -> None:
        seal = _seal([*vars(self).values()][:-1]) if self.origin is Origin.MEASURED else ""
        if not hmac.compare_digest(self.seal, seal):
            raise ValueError("origin and execution seal disagree")


@dataclass(frozen=True)
class TimingCell:
    comparator: Comparator
    config: McsConfig
    measured_ns: tuple[int, ...]
    censored_ns: tuple[int, ...]  # lower bounds, never completed timings
    modeled_ns: tuple[int, ...]
    unavailable: int


@dataclass(frozen=True)
class ParityReport:
    verdict: ParityVerdict
    reasons: tuple[str, ...]


_RESULT = re.compile(r"molmcs-result ([01]) ([0-9]{1,18}) (\S{1,80}) ([0-9]{1,6}(?: [0-9]{1,6})?)")


def _seal(body):
    return hmac.new(_SESSION_KEY, repr(body).encode(), hashlib.sha256).hexdigest()


def detect_comparators(
    solvers: Mapping[Comparator, ExternalSolver] | None = None,
) -> dict[Comparator, Availability]:
    """Availability without importing or executing anything."""
    states = dict.fromkeys(Comparator, Availability.ABSENT)
    if importlib.util.find_spec("rdkit"):
        states |= dict.fromkeys(_RDKIT, Availability.INSTALLED)
    for comparator, solver in (solvers or {}).items():
        if comparator not in _RDKIT and solver.path.is_file():
            same = hashlib.sha256(solver.path.read_bytes()).hexdigest() == solver.sha256
            states[comparator] = Availability["INSTALLED" if same else "IDENTITY_MISMATCH"]
    return states


def _supports(comparator, config):
    """RDKit chirality is asymmetric, Rascal rings are bond-only, McSplit needs equality labels."""
    objective, fixed = {
        Comparator.RDFMCS: (ObjectiveMode.BONDS_THEN_ATOMS, ["connected"]),
        Comparator.RDRASCAL: (
            ObjectiveMode.EDGE_SUBGRAPH, ["atomCompare", "matchValences", "ringMatchesRingOnly"]),
    }.get(comparator, (ObjectiveMode.INDUCED_ATOMS, ["completeRingsOnly"]))
    if comparator is not Comparator.RDFMCS and config.bondCompare is BondCompare.ORDER:
        return False
    same = [getattr(config, f) is getattr(McsConfig, f) for f in ("matchChiralTag", *fixed)]
    return config.mces is objective and all(same)


def run_comparator(
    comparator: Comparator, left: MolGraph, right: MolGraph, config: McsConfig,
    solvers: Mapping[Comparator, ExternalSolver] | None = None,
    wall_seconds: int = 10, memory_bytes: int = 4 << 30,
) -> ComparatorRecord:
    """Run a comparator in a limited subprocess, or report why nothing was executed."""
    config = normalize_config(config)
    digest = _pair_digest(left, right)
    absent = detect_comparators(solvers)[comparator] is not Availability.INSTALLED
    if absent or not _supports(comparator, config):
        outcome = Outcome.COMPARATOR_ABSENT if absent else Outcome.UNSUPPORTED
        return ComparatorRecord(comparator, Origin.NOT_EXECUTED, outcome, config, digest, (), 0, "")
    program, implementation = [], ""
    if comparator not in _RDKIT:
        solver = solvers[comparator]
        program, implementation = [str(solver.path.resolve())], "sha256:" + solver.sha256
    pair = [encode_graph(graph).hex() for graph in (left, right)]
    job = {"kind": comparator, "seconds": wall_seconds, "config": asdict(config), "pair": pair}
    value, outcome, start = (), Outcome.FAILED, time.perf_counter_ns()
    try:
        done = subprocess.run(
            [sys.executable, "-P", "-B", __file__, str(memory_bytes), *program],
            input=json.dumps(job), capture_output=True, text=True, errors="replace",
            timeout=wall_seconds + 1, env={"PYTHONPATH": str(Path(__file__).parents[1])},
        )
    except subprocess.TimeoutExpired:
        outcome, elapsed = Outcome.TIMEOUT, time.perf_counter_ns() - start
    else:
        elapsed = time.perf_counter_ns() - start
        match = _RESULT.fullmatch(done.stdout.strip())
        if done.returncode == 0 and match:
            outcome = Outcome.CANCELLED if match[1] == "1" else Outcome.COMPLETED
            elapsed, implementation = int(match[2]), implementation or match[3]
            value = tuple(map(int, match[4].split()))
        elif re.search("MemoryError|bad_alloc|Cannot allocate", done.stderr):
            outcome = Outcome.MEMORY_LIMIT
    body = [comparator, Origin.MEASURED, outcome, config, digest, value, elapsed, implementation]
    return ComparatorRecord(*body, _seal(body))


def record_timing_cell(records: Sequence[ComparatorRecord]) -> TimingCell:
    """Group runs of one problem class, keeping kinds of evidence apart."""
    keys = {(record.comparator, record.config) for record in records}
    if len(keys) != 1:
        raise ValueError("a timing cell needs one comparator and configuration")
    limits = (Outcome.CANCELLED, Outcome.TIMEOUT, Outcome.MEMORY_LIMIT)
    measured, modeled = Origin.MEASURED, Origin.MODELED
    kinds = (measured, [Outcome.COMPLETED]), (measured, limits), (modeled, Outcome)
    groups = [tuple(r.elapsed_ns for r in records if r.origin is origin and r.outcome in outcomes)
              for origin, outcomes in kinds]
    return TimingCell(*keys.pop(), *groups, len(records) - sum(map(len, groups)))


def check_parity(reference: ReferenceResult, record: ComparatorRecord) -> ParityReport:
    """Compare optima only for a proven reference and a completed run of the same problem."""
    checks = {
        "reference_not_optimal": reference.status is not SolveStatus.OPTIMAL,
        f"outcome_{record.outcome.value}": record.outcome is not Outcome.COMPLETED,
        f"origin_{record.origin.value}": record.origin is not Origin.MEASURED,
        "configuration_mismatch": reference.config != normalize_config(record.config),
        "pair_mismatch": reference.pair_digest != record.pair_digest,
    }
    reasons = tuple(reason for reason, failed in checks.items() if failed)
    verdict = ParityVerdict.MATCH if reference.value == record.value else ParityVerdict.MISMATCH
    return ParityReport(ParityVerdict.INELIGIBLE if reasons else verdict, reasons)


def _rdkit_name(value):
    return "Compare" + value.title().replace("_", "").replace("Heavy", "HeavyAtom")


def _molecule(chem, graph):
    mol = chem.RWMol()
    for index, spec in enumerate(graph.atoms):
        atom = chem.Atom(spec.element)
        atom.SetIsotope(spec.isotope)
        atom.SetFormalCharge(spec.charge)
        atom.SetNumExplicitHs(spec.hydrogens)
        atom.SetNoImplicit(True)
        atom.SetIsAromatic(bool(graph.aromatic_mask >> index & 1))
        mol.AddAtom(atom)
    for pair, order in zip(graph.bonds, graph.orders, strict=True):
        mol.AddBond(*pair, chem.BondType.values[int(order)])
        mol.GetBondBetweenAtoms(*pair).SetIsAromatic(order is BondOrder.AROMATIC)
    mol.UpdatePropertyCache(False)
    chem.GetSymmSSSR(mol)
    return mol.GetMol()


def _worker(limit, program):
    """Cap the address space, then become the external solver or call RDKit."""
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    if program:
        os.execv(program[0], program)
    import rdkit
    from rdkit import Chem
    from rdkit.Chem import rdFMCS, rdRascalMCES

    job = json.load(sys.stdin)
    config, seconds = job["config"], job["seconds"]
    pair = [_molecule(Chem, decode_graph(bytes.fromhex(data))) for data in job["pair"]]
    if job["kind"] == Comparator.RDFMCS:
        keys = ("matchValences", "ringMatchesRingOnly", "completeRingsOnly")
        rules = {key: config[key] == RuleMode.STRICT for key in keys} | {"timeout": seconds}
        rules["atomCompare"] = getattr(rdFMCS.AtomCompare, _rdkit_name(config["atomCompare"]))
        rules["bondCompare"] = getattr(rdFMCS.BondCompare, _rdkit_name(config["bondCompare"]))
        start = time.perf_counter_ns()
        found = rdFMCS.FindMCS(pair, **rules)
        elapsed = time.perf_counter_ns() - start
        cancelled, value = found.canceled, (found.numBonds, found.numAtoms)
    else:
        options = rdRascalMCES.RascalOptions()
        settings = {"similarityThreshold": 0.0, "returnEmptyMCES": True, "timeout": seconds,
                    "completeAromaticRings": False, "maxBondMatchPairs": 1 << 24,
                    "ignoreBondOrders": config["bondCompare"] == BondCompare.ANY}
        for name, value in settings.items():
            setattr(options, name, value)
        start = time.perf_counter_ns()
        found = rdRascalMCES.FindMCES(*pair, options)
        elapsed = time.perf_counter_ns() - start
        cancelled = not found or found[0].timedOut
        value = (len(found[0].bondMatches()) if found else 0,)
    print("molmcs-result", int(cancelled), elapsed, "rdkit-" + rdkit.__version__, *value)


if __name__ == "__main__":
    _worker(int(sys.argv[1]), sys.argv[2:])
