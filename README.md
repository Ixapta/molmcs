<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ixapta-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/ixapta-logo-light.svg">
    <img alt="Ixapta" src="assets/ixapta-logo-light.svg" width="96">
  </picture>
</p>

# molmcs

An **Ixapta** open-source library for exact chemical maximum common substructure (MCS) and maximum common edge subgraph (MCES) search for ligand pairs and all-pairs batches. The v5 core is a bit-parallel C++20 engine for AVX2/BMI2 CPUs. It combines endpoint-split AVX2 256-bit line-graph McSplit-DAL, bidirectional Aut(G1)+Aut(G2) stabilizer symmetry breaking, and Tarjan complete-ring closure.

The Python API requires Python 3.12+ and NumPy. RDKit is optional and can supply molecule inputs or act as a live benchmark comparator. The standalone C++ library and Python code are MIT licensed.

## Switch from RDKit

Replace `rdFMCS.FindMCS` and `rdRascalMCES.FindMCES` with `molmcs.FindMCS` and `FindMCES` in pairwise calls.

```python
from molmcs import FindMCS, FindMCES

left, right = "Cc1ccccc1", "Oc1ccccc1"
mcs = FindMCS([left, right], completeRingsOnly=True)
mces = FindMCES(left, right)[0]
print(mcs.numBonds, mcs.atomMap)
print(mces.bondMatches())
```

Run the Python examples with `PYTHONPATH=src` from a source checkout. Inputs can be RDKit molecules, supported SMILES strings, or package graphs.

## OpenFE and FEP workflows

The Lomap-style adapter returns an atom index map from component A to component B. With RDKit molecules from your OpenFE components, use the map as the `componentA_to_componentB` argument to OpenFE's `LigandAtomMapping`. The network helper builds a spanning tree scored by the package's Lomap-style mapping score.

```python
from molmcs import (
    build_fep_perturbation_network,
    compute_similarity_matrix,
    map_fep_pair,
)

ligands = ["Cc1ccccc1", "Oc1ccccc1", "Fc1ccccc1"]
mapping = map_fep_pair(*ligands[:2])
atom_map = mapping.componentA_to_componentB
network = build_fep_perturbation_network(ligands, threads=4)
matrix = compute_similarity_matrix(ligands, labels=["methyl", "hydroxy", "fluoro"], threads=4)
print(matrix.similarity)
```

## CLI and standalone build

```sh
PYTHONPATH=src python -m molmcs.molmcs_cli pair --left CCO --right CCN
cmake -S native/v5 -B build && cmake --build build
```

The standalone build produces `libmolmcs_v5.so`. Include `native/v5/molmcs_api.h` in native clients, or pass the shared library path to the Python API as `library_path`. Source checkouts require a C++20 compiler until binary wheels ship.

## Recorded SOTA benchmarks on 80 FDA and clinical drug molecules

These verified **v5** reference measurements used an **AMD EPYC Zen 3, 8 cores**, **GCC 12.2**, and upstream **RDKit 2026.09.3**. Speedups in the first table use RDKit 1T as the denominator. Elapsed times are totals across each suite.

| Suite | Pairs | RDKit 1T ms (timeouts) | molmcs 1T ms | molmcs 8T ms | Speedup 1T / 8T |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · FMCS default | 60 | 41,218.34 (6) | 109.88 | 42.98 | 375.13x / 959.02x |
| A · Ring matching and complete rings | 60 | 27,562.28 (3) | 20.32 | — | 1,356.29x / — |
| A · Match valences | 60 | 41,163.28 (6) | 108.78 | — | 378.42x / — |
| C-1 · Disconnected MCES vs rdRascalMCES | 40 | 6,784.27 (0) | 114.65 | 79.75 | 59.2x / 85.1x |
| C-2 · Connected MCES vs rdFMCS CompareOrderExact | 40 | 5,986.30 (1) | 12.58 | 6.83 | 476x / 877x |

molmcs completed every Suite A pair that hit RDKit's 5-second limit. For the clinical PROTAC pair **ARV110 vs ARV471**, complete-ring matching found an exact 28-bond, 25-atom result in 0.9 ms. RDKit returned 18 bonds and 17 atoms at its 5,107.3 ms timeout. molmcs recovered 10 more bonds in 1/5,675 of the elapsed time. Azithromycin vs Roxithromycin took 0.2 ms with molmcs and reached RDKit's timeout at 5,091 ms. Both Suite C workloads recorded 40/40 exact matches.

| Suite B · 40 × 40 all-pairs (780 unique pairs) | Total ms | Pairs/s |
| --- | ---: | ---: |
| RDKit 1T | 37,994.01 | 20.5 |
| RDKit 8 processes | 6,102.66 | 127.8 |
| molmcs 1T | 1,319.66 | 591.1 |
| molmcs 8T | 170.54 | **4,574** |

molmcs delivered **4,574 pairs/s** at 8T, 222.8x faster than RDKit 1T and 35.8x faster than RDKit with 8 processes. The 1T comparison was 28.79x.

The recorded validation found zero bijection or parity errors across 1,200+ evaluations, with 420/420 mappings accepted by the reference oracle. ASan and UBSan were clean. The 1T and 8T mappings were bit-exact across 920 pairs. Peak RSS was 241.0 MB for molmcs and 683.5 MB for RDKit.

## Connected MCES semantics and limits

Upstream `rdRascalMCES(singleLargestFrag=True)` solves disconnected MCES first and returns only its largest connected fragment. That fragment can be smaller than an optimal connected common edge subgraph. In the 80-drug benchmark, Bosutinib vs Lapatinib yielded 9 bonds by fragment extraction and 17 by connected search. Pazopanib vs Imatinib yielded 8 and 14 bonds, respectively. `V5Objective.MCES_CONNECTED` optimizes the connected subgraph directly and recorded 40/40 exact parity with `rdFMCS` using `CompareOrderExact`.

The fast path caps each molecule at 128 heavy atoms and 192 bonds. This covers an estimated >99.9% of small-molecule drugs and accommodates many PROTACs and macrocycles, including Cyclosporine A with 85 heavy atoms. The v5 engine supports pairwise and N × N batch search. Multi-molecule consensus MCS for k > 2, Rascal's `completeAromaticRings=True`, and v5 native tetrahedral `matchChiralTag` are future work. The reference oracle and baseline engine already support `matchChiralTag`.

## Reproduce and verify

```sh
PYTHONPATH=src python benchmarks/repro_vs_rdkit.py
PYTHONPATH=src python benchmarks/verify_package_regression.py
```

The default benchmark measures local throughput on offline FEP, symmetry-stress, and congeneric all-pairs fixtures. The regression command checks the reference oracle, exact reference optima, full embeddings, Delta-Y, the public adapters, and bit-exact 1T versus 4T mappings. These commands use bundled smoke fixtures. The 80-drug benchmark results above are historical measurements on a separate corpus.

Both commands accept `--threads`, `--library-path`, and `--json-out`. Add `--mode live_rdkit` to measure an installed RDKit comparator. Live mode exits with an unavailable status when RDKit is missing. The JSON replay digest covers non-timing evidence so it can be compared across runs despite timing variation.
