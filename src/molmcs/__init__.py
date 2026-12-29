import molmcs.benchmark_suite as benchmark_suite
import molmcs.bijection_oracle as bijection_oracle
import molmcs.chem_graph as chem_graph
import molmcs.bench_contract as bench_contract
from molmcs.benchmark_suite import (
    build_chembl_mmp_suite, build_fep_suite, build_symmetry_stress_suite, load_external_corpus,
    suite_digest,
)
from molmcs.bijection_oracle import (
    solve_reference_mces, solve_reference_mcs, verify_chemical_bijection,
)
from molmcs.chem_graph import (
    AtomSpec, McsConfig, atoms_compatible, bonds_compatible, build_mol_graph, decode_graph,
    encode_graph, normalize_config, parse_smiles_subset, perceive_rings, permute_graph,
)
from molmcs.bench_contract import (
    check_parity, detect_comparators, record_timing_cell, run_comparator,
)
import molmcs.build_gate as build_gate
import molmcs.simd_engine as simd_engine
from molmcs.build_gate import (
    build_artifacts, compose_compile_command, detect_toolchain, run_planted_bug_probe,
    run_sanitizer_workload,
)
from molmcs.simd_engine import (
    RascalMCES, coerce_molecule, detect_isa, load_engine, pack_workload, solve_batch,
    solve_mces, solve_mcs, sweep_upper_bound,
)
import molmcs.v5_engine as v5_engine
from molmcs.v5_engine import (
    PackedMolV5, RingPolicy, V5AtomCompare, V5BondCompare, V5BuildSystem, V5Config, V5Engine,
    V5Objective, V5Result, ValencePolicy, build_v5_library, load_v5_engine, solve_v5_batch,
    solve_v5_pair,
)

__version__ = "0.1.0"
import molmcs.rdkit_dropin as rdkit_dropin
import molmcs.fep_mapper as fep_mapper
import molmcs.molmcs_cli as molmcs_cli
from molmcs.rdkit_dropin import (
    AtomCompare, BondCompare, DropInMCSResult, DropInMCESResult, FindMCES, FindMCESBatch,
    FindMCS, FindMCSBatch, McesConnectivity, RascalBondOrderMode,
)
from molmcs.fep_mapper import (
    FepAtomMapping, FepMappingPolicy, FepNetworkEdge, FepPerturbationNetwork, FepScoringMetric,
    MatrixObjective, SimilarityMatrixResult, build_fep_perturbation_network,
    compute_similarity_matrix, map_fep_pair,
)
from molmcs.molmcs_cli import main, run_molmcs_cli
import molmcs.release_verify as release_verify
from molmcs.release_verify import (
    RECORDED_BASELINES, ComparatorProvenance, RegressionMode, RegressionReport,
    RegressionStatus, ReproMode, ReproReport, render_repro_markdown, run_repro_benchmark,
    verify_package_regression,
)

__all__ = ["__version__", *(name for name in dir() if not name.startswith("_"))]
