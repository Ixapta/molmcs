// Branch and bound of the v5 connected solver.
//
// Symmetry and dominance only drop a solution that an automorphism fixing the mapped atoms, or an
// exchange of two leaves, turns into one at least as good on an earlier branch. As a solution
// moves to strictly earlier branches that way, some optimum always survives.
#pragma once
#include "v5_connected.hpp"

namespace molmcs_v5::w5 {

// What an extension of the current map may still add.
struct GrowthBound { int bonds, atoms; };

// Atoms of ``allowed`` that are joined to ``seed`` within it.
inline Bitset128 flood(const Bitset128* adj, const Bitset128& seed, const Bitset128& allowed) {
  Bitset128 seen = seed & allowed, front = seen;
  while (front.any()) {
    Bitset128 next;
    while (front.any()) next |= adj[front.pop_lsb()];
    front = (next & allowed).andnot(seen);
    seen |= front;
  }
  return seen;
}

inline int count_inside(const SimpleEdge* flat, int first, int last, const Bitset128& atoms) {
  int count = 0;
  for (int i = first; i < last; ++i) count += atoms.test(flat[i].u) && atoms.test(flat[i].v);
  return count;
}

// Bonds within ``reach1`` that find a partner of their class within ``reach2``.
inline int edge_class_bound(const ConnectedSolverV5& s, const Bitset128& reach1, const Bitset128& reach2) {
  int int_ub = 0;
  for (int c = 0; c < s.num_ecls; ++c) {
    const int in1 = count_inside(s.e1_flat, s.e1_start[c], s.e1_start[c + 1], reach1);
    if (in1) int_ub += std::min(in1, count_inside(s.e2_flat, s.e2_start[c], s.e2_start[c + 1], reach2));
  }
  return int_ub;
}

inline int atom_class_bound(const ConnectedSolverV5& s, const Bitset128& reach1, const Bitset128& reach2) {
  int add_atoms_ub = 0;
  for (int c = 0; c < s.num_acls; ++c)
    add_atoms_ub += std::min((s.acls1[c] & reach1).count(), (s.acls2[c] & reach2).count());
  return add_atoms_ub;
}

// Pair the K highest degrees of each atom class, K being the smaller number of atoms. A bond to a
// mapped atom counts twice and one between two new atoms once at each end, so half of the sum
// bounds the new bonds.
inline int degree_sequence_bound(const ConnectedSolverV5& s, const Bitset128& reach1, const Bitset128& reach2) {
  constexpr int MAX_WEIGHT = 2 * MAX_DEG;
  auto weigh = [&](const Bitset128* adj, Bitset128 atoms, const Bitset128& mapped, const Bitset128& reach, int* count) {
    while (atoms.any()) {
      const Bitset128& near = adj[atoms.pop_lsb()];
      ++count[std::min(2 * (near & mapped).count() + (near & reach).count(), MAX_WEIGHT)];
    }
  };
  int deg_sum_ub = 0;
  for (int c = 0; c < s.num_acls; ++c) {
    const Bitset128 atoms1 = s.acls1[c] & reach1, atoms2 = s.acls2[c] & reach2;
    if (atoms1.none() || atoms2.none()) continue;
    int count1[MAX_WEIGHT + 1]{}, count2[MAX_WEIGHT + 1]{};
    weigh(s.adj1, atoms1, s.mapped1, reach1, count1);
    weigh(s.adj2, atoms2, s.mapped2, reach2, count2);
    // The sum of minima of two descending sequences: pairs in which both reach each weight.
    for (int w = MAX_WEIGHT, above1 = 0, above2 = 0; w > 0; --w) {
      above1 += count1[w];
      above2 += count2[w];
      deg_sum_ub += std::min(above1, above2);
    }
  }
  return deg_sum_ub;
}

inline bool may_improve(const ConnectedSolverV5& s, int bonds, int atoms) {
  return bonds > s.best_bonds || (bonds == s.best_bonds && atoms > s.best_atoms);
}

// Map u -> v and give each leaf of u the first free leaf of v that it matches. Returns the bonds.
inline int place_atom(ConnectedSolverV5& s, int u, int v) {
  int gain = map_atom(s, u, v);
  if (!s.leaf_twin_safe) return gain;
  for (int i = 0; i < s.deg1[u]; ++i) {
    const EdgeInc& e = s.inc1[u][i];
    if (s.deg1[e.to] != 1 || !s.rem1.test(e.to)) continue;
    Bitset128 images = s.adj2_by_bkey[s.bond1_bkey[e.bond_idx]][v] & s.dom[e.to] & s.rem2;
    while (images.any()) {
      const int x = images.pop_lsb();
      if (s.deg2[x] != 1) continue;
      gain += map_atom(s, e.to, x);
      break;
    }
  }
  return gain;
}

// Narrow rem1 and rem2 to the atoms that an extension can reach, and bound what it adds.
inline GrowthBound narrow_to_reach(ConnectedSolverV5& s, Bitset128& seed1) {
  Bitset128 seed2;
  seed1 = {};
  for (Bitset128 rest = s.rem1; rest.any();) {
    const int u = rest.pop_lsb();
    const Bitset128 images = s.dom[u] & s.F1[u] & s.rem2;
    if (images.none()) continue;
    seed1.set(u);
    seed2 |= images;
  }
  for (Bitset128 before1, before2; !(before1 == s.rem1 && before2 == s.rem2);) {
    before1 = s.rem1;
    before2 = s.rem2;
    s.rem2 = flood(s.adj2, seed2, s.rem2);
    Bitset128 alive, images;
    for (Bitset128 rest = s.rem1; rest.any();) {
      const int u = rest.pop_lsb();
      const Bitset128 left = s.dom[u] & s.rem2;
      if (left.none()) continue;
      alive.set(u);
      images |= left;
    }
    s.rem1 = flood(s.adj1, seed1, alive);
    s.rem2 &= images;
  }
  seed1 &= s.rem1;

  int cross_ub1 = 0, cross_ub2 = 0;
  for (Bitset128 rest = seed1; rest.any();) {
    const int u = rest.pop_lsb();
    const Bitset128 images = s.dom[u] & s.rem2;
    cross_ub1 += (images & s.F3[u]).any() ? (s.adj1[u] & s.mapped1).count() : (images & s.F2[u]).any() ? 2 : 1;
  }
  for (Bitset128 rest = seed2 & s.rem2; rest.any();) cross_ub2 += (s.adj2[rest.pop_lsb()] & s.mapped2).count();
  return {std::min(cross_ub1, cross_ub2) + edge_class_bound(s, s.rem1, s.rem2), atom_class_bound(s, s.rem1, s.rem2)};
}

inline void ConnectedSolverV5::dfs(int cur_bonds, int cur_atoms) {
  if (check_timeout()) return;
  ++nodes;
  record_map(*this, cur_bonds, cur_atoms);
  if (full_embed_found) return;

  const Checkpoint entry(*this);
  Bitset128 seed1;
  const GrowthBound growth = narrow_to_reach(*this, seed1);
  int ub_bonds = cur_bonds + growth.bonds;
  const int ub_atoms = cur_atoms + growth.atoms;
  bool open = seed1.any() && may_improve(*this, ub_bonds, ub_atoms);
  if (open && ub_bonds <= best_bonds + 12) {
    const int int_deg_cap = degree_sequence_bound(*this, rem1, rem2) / 2;
    ub_bonds = std::min(ub_bonds, cur_bonds + int_deg_cap);
    open = may_improve(*this, ub_bonds, ub_atoms);
  }
  if (!open || (complete_rings && !can_close_all_mapped_ring_bonds())) {
    entry.restore(*this);
    return;
  }

  // Branch on the atom with the fewest images, then the most fruitless branchings, then degree.
  int u = -1, top = -1;
  for (Bitset128 rest = seed1; rest.any();) {
    const int x = rest.pop_lsb(), count = (dom[x] & F1[x] & rem2).count();
    const int score = (MAX_N - count) << 20 | std::min(dal_score[x], 4095) << 8 | deg1[x];
    if (score > top) { top = score; u = x; }
  }
  const Bitset128 images = dom[u] & F1[u] & rem2;

  int16_t cand[MAX_N];
  int cand_score[MAX_N], num_cands = 0;
  for (Bitset128 rest = filter_stabilizer_orbits_g2(images); rest.any();) {
    const int v = rest.pop_lsb(), level = 1 + F2[u].test(v) + F3[u].test(v);
    const int score = level * 256 + wl_sim[u][v] * 32 - std::abs(deg1[u] - deg2[v]);
    int i = num_cands++;
    for (; i > 0 && cand_score[i - 1] < score; --i) {
      cand[i] = cand[i - 1];
      cand_score[i] = cand_score[i - 1];
    }
    cand[i] = int16_t(v);
    cand_score[i] = score;
  }

  const Checkpoint here(*this);
  const int bonds_before = best_bonds, atoms_before = best_atoms;
  for (int i = 0; i < num_cands && !timed_out && !full_embed_found; ++i) {
    const int gain = place_atom(*this, u, cand[i]);
    dfs(cur_bonds + gain, mapped1.count());
    here.restore(*this);
  }
  if (!timed_out && !full_embed_found) {
    dal_score[u] += best_bonds == bonds_before && best_atoms == atoms_before;
    // NULL branch: these images are done for u and, by symmetry, for its orbit.
    constexpr int MAX_SAVED = 16;
    Bitset128 saved_dom[MAX_SAVED], orbit = stabilizer_orbit_g1(u) & rem1;
    int16_t members[MAX_SAVED]{int16_t(u)};
    int num_members = 1;
    orbit.reset(u);
    while (orbit.any() && num_members < MAX_SAVED) members[num_members++] = int16_t(orbit.pop_lsb());
    for (int i = 0; i < num_members; ++i) {
      saved_dom[i] = dom[members[i]];
      dom[members[i]] = saved_dom[i].andnot(images);
    }
    dfs(cur_bonds, cur_atoms);
    for (int i = 0; i < num_members; ++i) dom[members[i]] = saved_dom[i];
  }
  entry.restore(*this);
}

// Every solution contains a first root in the order of the loop: branch on its image, then remove
// its whole orbit.
inline void ConnectedSolverV5::solve() {
  for (int u = 0; u < n1 && best_atoms == 0; ++u) {
    if (atom_compat[u].none()) continue;
    best_map12[u] = int16_t(atom_compat[u].first());
    best_atoms = 1;
  }
  if (check_timeout()) return;
  run_primal_seeder();

  Bitset128 g2_orbit_reps;
  for (int v = 0; v < n2; ++v)
    if (aut2.orbits[v] == v) g2_orbit_reps.set(v);

  const Bitset128 all2 = rem2;
  while (!timed_out && !full_embed_found) {
    // Drop the components that cannot beat the incumbent. In the others prefer the root that
    // leaves the smallest bound once it is removed, then few images.
    Bitset128 live;
    for (Bitset128 rest = rem1; rest.any();) {
      const Bitset128 part = flood(adj1, Bitset128::single(rest.first()), rest);
      rest = rest.andnot(part);
      if (may_improve(*this, edge_class_bound(*this, part, all2), atom_class_bound(*this, part, all2))) live |= part;
    }
    root_removed1 |= rem1.andnot(live);
    rem1 = live;
    if (live.none()) break;
    int u = -1, least = 0;
    for (Bitset128 rest = live; rest.any();) {
      const int x = rest.pop_lsb();
      if (aut1.orbits[x] != x && live.test(aut1.orbits[x])) continue;
      int worst = 0;
      Bitset128 left = live.andnot(stabilizer_orbit_g1(x));
      while (left.any()) {
        const Bitset128 part = flood(adj1, Bitset128::single(left.first()), left);
        left = left.andnot(part);
        worst = std::max(worst, edge_class_bound(*this, part, all2));
      }
      const int cost = std::max(worst, best_bonds) * 256 + (dom[x] & g2_orbit_reps).count();
      if (u < 0 || cost < least) { least = cost; u = x; }
    }
    const Checkpoint root(*this);
    for (Bitset128 images = dom[u] & g2_orbit_reps; images.any() && !timed_out && !full_embed_found;) {
      const int gain = place_atom(*this, u, images.pop_lsb());
      dfs(gain, mapped1.count());
      root.restore(*this);
    }
    const Bitset128 orbit = stabilizer_orbit_g1(u);
    root_removed1 |= orbit;
    rem1 = rem1.andnot(orbit);
  }
}

// Solve and write the best map with the left graph first. Output buffers may be null.
inline void solve_connected(ConnectedSolverV5& s, MolMcsResultC* out, ConnectedSolverV5::Clock::time_point t0) {
  s.solve();
  auto put = [&](int32_t* left, int32_t* right, int at, int x1, int x2) {
    if (left) left[at] = s.swapped ? x2 : x1;
    if (right) right[at] = s.swapped ? x1 : x2;
  };
  int atoms = 0, bonds = 0;
  for (int u = 0; u < s.n1; ++u)
    if (s.best_map12[u] >= 0) put(out->out_atom_left, out->out_atom_right, atoms++, u, s.best_map12[u]);
  for (int b = 0; b < s.m1; ++b) {
    const int v = s.best_map12[s.g1->bond_u[b]], w = s.best_map12[s.g1->bond_v[b]];
    if (std::min(v, w) < 0 || !s.adj2_by_bkey[s.bond1_bkey[b]][v].test(w)) continue;
    put(out->out_bond_left, out->out_bond_right, bonds++, b, s.bond2_mat[v][w]);
  }
  out->num_atoms = atoms;
  out->num_bonds = bonds;
  out->timed_out = s.timed_out;
  out->nodes_visited = s.nodes;
  out->elapsed_ns = std::chrono::nanoseconds(ConnectedSolverV5::Clock::now() - t0).count();
}

}  // namespace molmcs_v5::w5
