import re
import subprocess
import tempfile
from operator import attrgetter
from pathlib import Path

from pytest import mark, raises

from molmcs import (
    RingPolicy, V5BondCompare, V5Config, V5Objective, build_fep_suite,
    build_symmetry_stress_suite, build_v5_library, load_v5_engine, parse_smiles_subset,
    solve_v5_batch, solve_v5_pair, v5_engine,
)
from molmcs.build_gate import BuildError, detect_toolchain

NATIVE = Path(__file__).resolve().parents[1] / "native/v5"
HEADERS = "v5_core_common.hpp", "v5_connected_core.hpp"
SEARCH_HEADERS = "v5_connected.hpp", "v5_connected_search.hpp"
LINESPLIT_HEADERS = "v5_linesplit_mces.hpp", "v5_linesplit_solve.hpp"
NAPHTHALENE, NORBORNANE = "c1ccc2ccccc2c1", "C1CC2CCC1C2"
ISA = "-march=native -mavx2 -mbmi -mbmi2 -mpopcnt".split()
answer = attrgetter("num_bonds", "num_atoms", "timed_out", "atom_pairs", "bond_pairs")

# Exit code 0, else the number of the first check that fails.
DRIVER = r"""
#include "v5_connected.hpp"
#include <memory>
using namespace molmcs_v5::w5;

// Carbon rings of the given sizes in a row, each fused to the last by a bond if ``fused``.
struct Rings {
  int n = 0, m = 0, zero[MAX_N]{}, six[MAX_N], u[MAX_E], v[MAX_E], one[MAX_E];
  uint8_t ring[MAX_E];
  Rings(std::initializer_list<int> sizes, bool fused) {
    std::fill_n(six, MAX_N, 6); std::fill_n(one, MAX_E, 1); std::fill_n(ring, MAX_E, uint8_t(1));
    for (int size : sizes) {
      int first = fused && n ? n - 2 : n, last = first + size - 1;
      for (int i = fused && n ? n - 1 : first; i < last; ++i) { u[m] = i; v[m++] = i + 1; }
      u[m] = last; v[m++] = first; n = last + 1;
    }
  }
  MolGraphC view() const { return {n, m, six, zero, zero, ring, ring, u, v, one, ring}; }
};

int main() {
  Bitset256 a, b;
  for (int i : {0, 70, 255}) a.set(i);
  b.set(70);
  if (a.count() != 3 || (a & b).first() != 70 || a.andnot(b).count() != 2 || !(~a).test(1)) return 1;

  Rings five({5}, false), six({6}, false), fused({6, 5}, true), pair({6, 5}, false);
  MolGraphC g5 = five.view(), g6 = six.view(), gf = fused.view(), gp = pair.view();
  BccRingInfo info = analyze_bcc_rings(gf);
  if (gf.num_atoms != 9 || info.isolated_len[0] != 0 || info.bcc_size[0] != 9) return 2;
  info = analyze_bcc_rings(gp);
  if (info.isolated_len[0] != 6 || info.isolated_len[6] != 5 || info.bcc_size[6] != 5) return 3;

  // Without complete rings any bond matches; with them 5 fits 5 and the fused block, not 6.
  auto images = [solver = std::make_unique<ConnectedSolverV5>()](auto& l, auto& r, uint8_t complete) {
    solver->init(&l, &r, {0, 0, 0, 0, complete, 0, 0, 0});
    if (solver->e1_start[1] != solver->m1 || solver->e2_start[1] != solver->m2) return -1;
    // Atom 0 has a neighbour of degree 3 in the fused block, which shows after two hops.
    if (solver->aut1.orbits[solver->n1 - 1] != 0 || solver->wl_sim[0][0] != (r.num_atoms == 9 ? 2 : 4)) return -2;
    int count = 0;
    for (auto& set : solver->adj2_by_bkey[solver->bond1_bkey[0]]) count += set.count();
    return count / 2;
  };
  if (images(g6, g5, 0) != 6 || images(g6, g5, 1) != 0) return 4;
  if (images(g5, gp, 1) != 5 || images(g6, gp, 1) != 6 || images(g5, gf, 1) != 10) return 5;

  // The seeder accepts a root of the worst similarity, -1, and stops when no root has an image.
  Rings atom({1}, false), bond({2}, false);
  atom.m = 0; bond.m = 1;
  MolGraphC ga = atom.view(), gb = bond.view();
  auto solver = std::make_unique<ConnectedSolverV5>();
  for (int has_image : {1, 0}) {
    solver->init(&ga, &gb, {});
    solver->wl_sim[0][0] = solver->wl_sim[0][1] = 0;
    if (!has_image) solver->dom[0] = {};
    solver->run_primal_seeder();
    if (solver->best_atoms != has_image) return 6;
  }
  return 0;
}
"""


def test_headers_define_the_v5_core():
    common, core = ((NATIVE / name).read_text() for name in HEADERS)
    assert "std::map" not in common + core
    for name in "struct Bitset128", "struct alignas(32) Bitset256", "analyze_bcc_rings(", \
            "compute_automorphisms(", "STEP_LIMIT = 3000":
        assert name in common
    assert "void ConnectedSolverV5::init(" in core
    assert re.search(r"il1 > 0 && \(\(il2 > 0 && il1 != il2\) \|\| bs2 < il1\)", core)
    assert "il2 > 0 && bs1 < il2" in core and "isolated_len" in core and "bcc_size" in core


def test_search_headers_never_allocate_and_keep_their_bounds():
    support, search = ((NATIVE / name).read_text() for name in SEARCH_HEADERS)
    for word in "std::map", "std::vector", "new ", "malloc", "make_unique":
        assert not re.search(rf"^(?!\s*//).*\b{word}", support + search, re.M), word
    for name in "bool ConnectedSolverV5::all_ring_bonds_closed(", "(nodes & 1023ULL) == 0", \
            "bool ConnectedSolverV5::can_close_all_mapped_ring_bonds(", "low[u] > disc[parent]":
        assert name in support
    assert (support + search).count("Clock::now()") == 2  # the periodic check and the final time
    assert "int_deg_cap = degree_sequence_bound(" in search and "leaf_twin_safe" in search
    assert {*SEARCH_HEADERS} < {*v5_engine._REQUIRED_V5_HEADERS}


def test_linesplit_headers_use_one_flat_arena():
    search, setup = ((NATIVE / name).read_text() for name in LINESPLIT_HEADERS)
    for word in "std::map", "vector<Move>", "Cells", "push_back", "malloc", "make_unique":
        assert word not in search + setup, word
    assert re.findall(r"std::vector.*", search + setup) == ["std::vector<Bidomain> bd_pool;"]
    assert ".resize(" not in search and "(nodes & 1023ULL) == 0" in search
    assert "v5_common.hpp" not in (NATIVE / "v5_engine.cpp").read_text()
    assert {*LINESPLIT_HEADERS} < {*v5_engine._REQUIRED_V5_HEADERS}


@mark.parametrize("flags", [[], ISA], ids=["scalar", "avx2"])
def test_core_compiles_without_warnings_and_filters_rings(flags, tmp_path):
    cxx, unit, program = str(detect_toolchain().compiler), tmp_path / "unit.cpp", tmp_path / "unit"
    host = v5_engine._run(cxx, "-march=native", "-dM", "-E", "-xc++", "-").split()
    isa = flags if "__AVX2__" in host else []
    unit.write_text(DRIVER)
    assert v5_engine._run(cxx, "-std=c++20", f"-O{1}", "-Wall", "-Wextra", "-Wno-psabi", *isa,
                          f"-I{NATIVE}", str(unit), "-o", str(program)) == ""
    assert v5_engine._run(cxx, "-std=c++20", f"-O{2}", "-Wall", "-Wextra", "-Wno-psabi", *isa,
                          "-c", str(NATIVE / "v5_engine.cpp"), "-o", str(tmp_path / "v5.o")) == ""
    assert subprocess.run([str(program)]).returncode == 0


def test_direct_build_is_native_and_needs_every_header(tmp_path, monkeypatch):
    commands, run = [], v5_engine._run
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(v5_engine, "_run", lambda *c: commands.append(c) or run(*c))
    build_v5_library(opt_level=0)
    probe, build = commands
    assert ("-march=native" in build) == ("__AVX2__" in run(*probe).split())
    assert "-flto" not in build
    for name in v5_engine._REQUIRED_V5_HEADERS:
        partial = tmp_path / name
        partial.mkdir()
        for other in {*v5_engine._REQUIRED_V5_HEADERS} - {name}:
            (partial / other).touch()
        with raises(BuildError, match=f"lacks {name}"):
            build_v5_library(native_dir=partial)


def test_solves_are_deterministic_and_ignore_the_environment(monkeypatch):
    monkeypatch.setenv("IXAPTA_MOLMCS_V5_LIB", "missing.so")
    assert load_v5_engine() is load_v5_engine(build_v5_library())
    pairs = [tuple(map(parse_smiles_subset, pair)) for pair in (
        ("Cc1ccccc1", "CCc1ccccc1"), ("C1CC1C", "CC(C)C"), ("c1ccncc1", "c1ccccc1"))]
    first, again = (solve_v5_batch(pairs, threads=n) for n in (1, 2))
    singles = [solve_v5_pair(*pair, V5Config()) for pair in pairs]
    assert [*map(answer, first)] == [*map(answer, again)] == [*map(answer, singles)]
    assert [r.num_bonds for r in first] == [7, 3, 4]


@mark.parametrize("left, right, compare, size", [
    (NAPHTHALENE, "C1CCCCCCCCC1", V5BondCompare.ANY, 10),
    (NORBORNANE, "C1CCCCC1", V5BondCompare.ORDER_RDKIT, 6),
    (NAPHTHALENE, "c1ccccc1", V5BondCompare.ORDER_RDKIT, 6),
])
def test_complete_rings_may_use_any_cycle_of_a_ring_block(left, right, compare, size):
    config = V5Config(bond_compare=compare, ring_policy=RingPolicy.COMPLETE_RINGS)
    for pair in (left, right), (right, left):
        a, b = map(parse_smiles_subset, pair)
        found = solve_v5_pair(a, b, config)
        assert answer(found)[:3] == (size, size, False)
        image = dict(found.atom_pairs)
        assert len(image) == len({*image.values()}) == size
        kept = [a.bonds[i] for i, _ in found.bond_pairs]
        assert [{image[u], image[v]} for u, v in kept] == [
            {*b.bonds[j]} for _, j in found.bond_pairs]
        # As many bonds as atoms and two at each atom: with connectivity, one closed ring.
        assert all(sum(atom in bond for bond in kept) == 2 for atom in image)


@mark.parametrize("suite, policy, ceiling, bonds", [
    (build_symmetry_stress_suite, RingPolicy.RELAXED, 32, 288),
    (build_fep_suite, RingPolicy.RELAXED, 2500, 1024),
    (build_fep_suite, RingPolicy.COMPLETE_RINGS, 1200, 999),
])
def test_search_stays_within_its_node_budget(suite, policy, ceiling, bonds):
    pairs = [(record.left, record.right) for record in suite()]
    config = V5Config(ring_policy=policy)
    one, four = (solve_v5_batch(pairs, config, threads=n) for n in (1, 4))
    assert [(*answer(r), r.nodes_visited) for r in one] == [
        (*answer(r), r.nodes_visited) for r in four]
    assert not any(r.timed_out for r in one)
    assert sum(r.num_bonds for r in one) == bonds
    assert sum(r.nodes_visited for r in one) <= ceiling


def test_no_objective_exchanges_a_triangle_for_a_star():
    pair = [*map(parse_smiles_subset, ("C1CC1", "CC(C)C"))]
    for objective in V5Objective:
        for left, right in pair, pair[::-1]:
            assert solve_v5_pair(left, right, V5Config(objective=objective)).num_bonds == 2


def test_greedy_maps_that_reach_the_bound_need_no_search():
    config = V5Config(objective=V5Objective.MCES_DISCONNECTED, bond_compare=V5BondCompare.ANY,
                      ring_policy=RingPolicy.COMPLETE_RINGS)
    pair = [*map(parse_smiles_subset, (NAPHTHALENE, "C1CCCCCCCCC1"))]
    for left, right in pair, pair[::-1]:
        found = solve_v5_pair(left, right, config)
        assert (*answer(found)[:3], found.nodes_visited) == (10, 10, False, 0)


@mark.parametrize("suite, bonds", [(build_symmetry_stress_suite, 288), (build_fep_suite, 1008)])
def test_disconnected_mces_embeds_fully_and_ignores_threads(suite, bonds):
    records = suite()
    pairs = [(record.left, record.right) for record in records]
    config = V5Config(objective=V5Objective.MCES_DISCONNECTED, bond_compare=V5BondCompare.ORDER_EXACT)
    one, four = (solve_v5_batch(pairs, config, threads=n) for n in (1, 4))
    assert [(*answer(r), r.nodes_visited) for r in one] == [
        (*answer(r), r.nodes_visited) for r in four]
    assert not any(r.timed_out for r in one)
    assert sum(r.num_bonds for r in one) == bonds
    assert all(r.num_bonds == len(record.left.bonds)
               for record, r in zip(records, one) if record.embedding)
