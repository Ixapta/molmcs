// Ring closure, symmetry, the clock and the greedy seeder of the v5 connected solver.
#pragma once
#include "v5_connected_core.hpp"

namespace molmcs_v5::w5 {

// Whether bond e of side 1 joins an atom mapped to v with a mapped atom over a matching bond.
inline bool is_mapped_bond(const ConnectedSolverV5& s, const EdgeInc& e, int v) {
  return s.mapped1.test(e.to) && s.adj2_by_bkey[s.bond1_bkey[e.bond_idx]][v].test(s.map12[e.to]);
}

// A ring bond closes when it lies on a cycle, so when it is no bridge (Tarjan). The graph has the
// mapped atoms with their mapped bonds, and the atoms of ``extra`` with all their bonds. False if
// a mapped ring bond is a bridge.
inline bool mapped_ring_bonds_close(const ConnectedSolverV5& s, const Bitset128& extra) {
  const Bitset128 atoms = s.mapped1 | extra;
  int16_t disc[MAX_N]{}, low[MAX_N], path[MAX_N];
  uint8_t next[MAX_N]{};
  EdgeInc via[MAX_N];  // the bond that discovered an atom, seen from that atom
  for (Bitset128 roots = s.mapped1; roots.any();) {
    const int root = roots.pop_lsb();
    if (disc[root]) continue;
    int clock = 0, depth = 0;
    path[depth++] = int16_t(root);
    disc[root] = low[root] = int16_t(++clock);
    via[root] = {-1, -1, 0, 0, 0, 0};
    while (depth) {
      const int u = path[depth - 1];
      if (next[u] < s.deg1[u]) {
        const EdgeInc& e = s.inc1[u][next[u]++];
        const int w = e.to;
        if (e.bond_idx == via[u].bond_idx || !atoms.test(w)) continue;
        if (s.mapped1.test(u) && s.mapped1.test(w) && !is_mapped_bond(s, e, s.map12[u])) continue;
        if (disc[w]) {
          low[u] = std::min(low[u], disc[w]);
          continue;
        }
        disc[w] = low[w] = int16_t(++clock);
        via[w] = e;
        via[w].to = int16_t(u);
        path[depth++] = int16_t(w);
        continue;
      }
      if (--depth == 0) break;
      const int parent = via[u].to;
      low[parent] = std::min(low[parent], low[u]);
      const bool bridge = low[u] > disc[parent];
      if (bridge && via[u].in_ring && s.mapped1.test(u) && s.mapped1.test(parent)) return false;
    }
  }
  return true;
}

inline bool ConnectedSolverV5::all_ring_bonds_closed() const {
  return mapped_ring_bonds_close(*this, {});
}

// Whether the atoms that can still be reached might close every mapped ring bond. dfs() keeps
// rem1 equal to those atoms.
inline bool ConnectedSolverV5::can_close_all_mapped_ring_bonds() const {
  return mapped_ring_bonds_close(*this, rem1);
}

// Reads the clock before the first node and then every 1024 nodes.
inline bool ConnectedSolverV5::check_timeout() {
  if ((nodes & 1023ULL) == 0 && has_deadline && Clock::now() >= deadline) timed_out = true;
  return timed_out;
}

// The orbit of an atom under the stored automorphisms that fix every atom of ``fixed``.
inline Bitset128 stabilizer_orbit(const AutomorphismData& aut, int u, const Bitset128& fixed) {
  Bitset128 orbit = Bitset128::single(u), todo = orbit;
  while (todo.any()) {
    const int x = todo.pop_lsb();
    for (int k = 0; k < aut.num_auts; ++k) {
      const int y = aut.perm[k][x];
      if (orbit.test(y) || (aut.support[k] & fixed).any()) continue;
      orbit.set(y);
      todo.set(y);
    }
  }
  return orbit;
}

// One image per orbit of the stabilizer of the mapped atoms of side 2.
inline Bitset128 ConnectedSolverV5::filter_stabilizer_orbits_g2(Bitset128 images) const {
  Bitset128 kept;
  while (images.any()) {
    const int v = images.first();
    kept.set(v);
    images = images.andnot(stabilizer_orbit(aut2, v, mapped2));
  }
  return kept;
}

inline Bitset128 ConnectedSolverV5::stabilizer_orbit_g1(int u) const {
  return stabilizer_orbit(aut1, u, mapped1);
}

// Map u -> v and return the number of bonds this maps.
inline int map_atom(ConnectedSolverV5& s, int u, int v) {
  int gain = 0;
  for (int i = 0; i < s.deg1[u]; ++i) {
    const EdgeInc& e = s.inc1[u][i];
    const int w = e.to;
    if (s.mapped1.test(w)) {
      gain += is_mapped_bond(s, e, v);
      continue;
    }
    const Bitset128 images = s.adj2_by_bkey[s.bond1_bkey[e.bond_idx]][v] & s.atom_compat[w];
    if (images.none()) continue;
    s.trail[s.trail_size++] = {int16_t(w), s.F1[w], s.F2[w], s.F3[w]};
    s.F3[w] |= s.F2[w] & images;
    s.F2[w] |= s.F1[w] & images;
    s.F1[w] |= images;
  }
  s.map12[u] = int16_t(v);
  s.map21[v] = int16_t(u);
  s.mapped1.set(u);
  s.mapped2.set(v);
  s.rem1.reset(u);
  s.rem2.reset(v);
  return gain;
}

// Undoes every map_atom() since its construction.
struct Checkpoint {
  Bitset128 mapped1, mapped2, rem1, rem2;
  int trail_size;

  explicit Checkpoint(const ConnectedSolverV5& s)
      : mapped1(s.mapped1), mapped2(s.mapped2), rem1(s.rem1), rem2(s.rem2), trail_size(s.trail_size) {}

  void restore(ConnectedSolverV5& s) const {
    for (Bitset128 undo = s.mapped1.andnot(mapped1); undo.any();) {
      const int u = undo.pop_lsb();
      s.map21[s.map12[u]] = -1;
      s.map12[u] = -1;
    }
    while (s.trail_size > trail_size) {
      const TrailEntry& t = s.trail[--s.trail_size];
      s.F1[t.u] = t.f1;
      s.F2[t.u] = t.f2;
      s.F3[t.u] = t.f3;
    }
    s.mapped1 = mapped1;
    s.mapped2 = mapped2;
    s.rem1 = rem1;
    s.rem2 = rem2;
  }
};

// Keep the current map if it beats the incumbent and leaves no ring open.
inline void record_map(ConnectedSolverV5& s, int bonds, int atoms) {
  if (bonds < s.best_bonds || (bonds == s.best_bonds && atoms <= s.best_atoms)) return;
  if (s.complete_rings && !s.all_ring_bonds_closed()) return;
  s.best_bonds = bonds;
  s.best_atoms = atoms;
  std::copy_n(s.map12, MAX_N, s.best_map12);
  // Connected atoms that carry every bond of a graph cannot be extended.
  s.full_embed_found = bonds == std::min(s.m1, s.m2);
}

// Grow a map greedily from one atom of each of the first orbits: most mapped bonds first, then
// the most similar surroundings, then the highest degree.
inline void ConnectedSolverV5::run_primal_seeder() {
  constexpr int MAX_SEEDS = 12;
  auto similarity = [this](int u, int v) {
    return wl_sim[u][v] * 64 + std::min(deg1[u], deg2[v]) * 2 - (deg1[u] != deg2[v]);
  };
  Bitset128 roots;
  for (Bitset128 atoms = rem1; atoms.any();) {
    const int u = atoms.pop_lsb();
    if (aut1.orbits[u] == u) roots.set(u);
  }
  const Checkpoint start(*this);
  for (int seed = 0; seed < MAX_SEEDS && roots.any() && !full_embed_found; ++seed) {
    int best = -1, u = -1, v = -1;
    for (Bitset128 atoms = roots; atoms.any();) {
      const int x = atoms.pop_lsb();
      for (Bitset128 images = dom[x]; images.any();) {
        const int y = images.pop_lsb(), score = similarity(x, y);
        if (u < 0 || score > best) { best = score; u = x; v = y; }
      }
    }
    if (u < 0) break;  // no root has an image
    roots.reset(u);
    int bonds = 0, atoms = 0;
    while (u >= 0) {
      bonds += map_atom(*this, u, v);
      record_map(*this, bonds, ++atoms);
      best = u = -1;
      for (Bitset128 rest = rem1; rest.any();) {
        const int x = rest.pop_lsb();
        const Bitset128 images = F1[x] & rem2;
        for (Bitset128 todo = images; todo.any();) {
          const int y = todo.pop_lsb();
          const int level = 1 + F2[x].test(y) + F3[x].test(y);
          const int score = level * 1024 + similarity(x, y);
          if (score > best) { best = score; u = x; v = y; }
        }
      }
    }
    start.restore(*this);
  }
}

}  // namespace molmcs_v5::w5

#include "v5_connected_search.hpp"
