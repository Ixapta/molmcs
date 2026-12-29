// Set-up, greedy seeder and results of the v5 disconnected MCES solver.
#pragma once
#include "v5_linesplit_mces.hpp"

namespace molmcs_v5::w5 {

inline void LineSplitMcesSolverV5::init_graph(const MolGraphC& g, Bitset256* inc_bonds, uint64_t* akey,
                                              int16_t* bdeg) {
  int degree[MAX_N]{};
  std::fill_n(inc_bonds, MAX_N, Bitset256{});
  for (int u = 0; u < g.num_atoms; ++u) akey[u] = atom_class_key(g, u, cfg);
  for (int b = 0; b < g.num_bonds; ++b) {
    const int u = g.bond_u[b], v = g.bond_v[b];
    if (u == v || inc_bonds[u].intersects(inc_bonds[v])) throw std::domain_error("loop or parallel bond");
    inc_bonds[u].set(b);
    inc_bonds[v].set(b);
    ++degree[u];
    ++degree[v];
  }
  for (int b = 0; b < g.num_bonds; ++b) bdeg[b] = int16_t(degree[g.bond_u[b]] + degree[g.bond_v[b]]);
}

// Rate each orientation of two bonds by the leading colours that agree at its endpoints: the
// smaller number, 1..4, in the high half, then the sum of both.
inline void LineSplitMcesSolverV5::init_similarity() {
  uint8_t hops[MAX_N][MAX_N];
  for (int u = 0; u < n1; ++u) {
    for (int v = 0; v < n2; ++v) {
      int k = 0;
      if (akey1[u] == akey2[v])
        for (k = 1; k < 4 && aut1.wl[k][u] == aut2.wl[k][v];) ++k;
      hops[u][v] = uint8_t(k);
    }
  }
  for (int b1 = 0; b1 < m1; ++b1) {
    const uint8_t *at_u = hops[g1->bond_u[b1]], *at_w = hops[g1->bond_v[b1]];
    for (int b2 = 0; b2 < m2; ++b2) {
      auto rate = [](int p, int q) { return uint8_t(p && q ? std::min(p, q) << 4 | (p + q) : 0); };
      const int u2 = g2->bond_u[b2], w2 = g2->bond_v[b2];
      bond_wl_sim[b1][b2][0] = rate(at_u[u2], at_w[w2]);
      bond_wl_sim[b1][b2][1] = rate(at_u[w2], at_w[u2]);
    }
  }
}

// Write one domain per bond class that both sides have and return their end. Rings are part of
// the class if they must match, as a chain bond may join two ring atoms.
inline int LineSplitMcesSolverV5::init_bidomains() {
  struct BondClass {
    uint64_t lo, hi;
    int kind;
    bool operator==(const BondClass&) const = default;
  } classes[MAX_E];
  auto classify = [&](const MolGraphC& g, const uint64_t* akey, int b) {
    const uint64_t p = akey[g.bond_u[b]], q = akey[g.bond_v[b]];
    const int ring = rings_must_match(cfg) && g.bond_in_ring[b];
    return BondClass{std::min(p, q), std::max(p, q), bond_ub_class(g.bond_order[b], cfg) * 2 + ring};
  };
  const int init_lo = MAX_E;
  int count = 0;
  for (int b = 0; b < m1; ++b) {
    const BondClass key = classify(*g1, akey1, b);
    const int k = int(std::find(classes, classes + count, key) - classes);
    if (k == count) {
      classes[count++] = key;
      bd_pool[init_lo + k] = {};
    }
    bd_pool[init_lo + k].g.set(b);
  }
  for (int b = 0; b < m2; ++b) {
    const int k = int(std::find(classes, classes + count, classify(*g2, akey2, b)) - classes);
    if (k < count) bd_pool[init_lo + k].h.set(b);
  }
  auto* first = &bd_pool[init_lo];
  return int(std::remove_if(first, first + count, [](const Bidomain& d) { return d.h.none(); }) - bd_pool.data());
}

// Grow a map greedily from each of the bonds whose best images are the most similar, one per
// orbit of side 1, by the choices of search().
inline void LineSplitMcesSolverV5::run_greedy_seeder(int init_lo, int init_hi) {
  constexpr int MAX_SEEDS = 12;
  BondImage images[2 * MAX_E], seeds[MAX_SEEDS + 1];
  int seed_bonds[MAX_SEEDS + 1], num_seeds = 0;
  for (int bd = init_lo; bd < init_hi; ++bd) {
    const Bitset256 reps = filter_stabilizer_bonds_g2(bd_pool[bd].h, {});
    for (Bitset256 g = bd_pool[bd].g; g.any();) {
      const int b1 = g.pop_lsb();
      bool first = true;
      for (int k = 0; k < aut1.num_auts; ++k) first &= aut1.bond_perm[k][b1] >= b1;
      if (!first || !collect_images(b1, reps, {}, images)) continue;
      int i = num_seeds;
      for (; i > 0 && seeds[i - 1].score < images[0].score; --i) {
        seeds[i] = seeds[i - 1];
        seed_bonds[i] = seed_bonds[i - 1];
      }
      seeds[i] = images[0];
      seed_bonds[i] = b1;
      num_seeds = std::min(num_seeds + 1, MAX_SEEDS);
    }
  }

  for (int seed = 0; seed < num_seeds && best_bonds < ub_global; ++seed) {
    int depth = 0, bd_lo = init_lo, bd_hi = init_hi, b1 = seed_bonds[seed], count = 1;
    Bitset128 touched_a2;
    images[0] = seeds[seed];
    while (count) {
      const int end = apply_move(b1, images[0], bd_lo, bd_hi, depth, touched_a2);
      bd_lo = bd_hi;
      bd_hi = end;
      record(depth);
      if (complete_rings && !drop_open_ring_bonds(depth, bd_lo, bd_hi)) break;
      for (count = 0; count == 0;) {
        int gain;
        const int bd = choose_bidomain(bd_lo, bd_hi, gain);
        if (depth + gain <= best_bonds || gain == 0) break;
        b1 = choose_bond(bd_pool[bd].g);
        count = collect_images(b1, bd_pool[bd].h, touched_a2, images);
        if (count == 0) drop_bond(bd, b1, bd_hi);
      }
    }
    std::fill_n(amap12, MAX_N, int16_t(-1));
    std::fill_n(amap21, MAX_N, int16_t(-1));
  }
}

inline void LineSplitMcesSolverV5::solve(const MolGraphC* left, const MolGraphC* right, const MolMcsConfigC& c,
                                         MolMcsResultC* out, Clock::time_point t0) {
  const std::chrono::nanoseconds timeout(c.timeout_ns);
  has_deadline = c.timeout_ns > 0 && timeout < Clock::time_point::max() - t0;
  deadline = has_deadline ? t0 + timeout : Clock::time_point::max();

  cfg = c;
  complete_rings = cfg.complete_rings_only != 0;
  if (complete_rings) cfg.ring_matches_ring_only = 1;
  swapped = left->num_bonds > right->num_bonds;
  g1 = swapped ? right : left;
  g2 = swapped ? left : right;
  n1 = g1->num_atoms; m1 = g1->num_bonds;
  n2 = g2->num_atoms; m2 = g2->num_bonds;
  if (std::max(n1, n2) > MAX_N || std::max(m1, m2) > MAX_E) throw std::domain_error("graph size");

  init_graph(*g1, inc_bonds1, akey1, bdeg1);
  init_graph(*g2, inc_bonds2, akey2, bdeg2);
  ring_bonds1 = {};
  for (int b = 0; b < m1; ++b)
    if (g1->bond_in_ring[b]) ring_bonds1.set(b);
  compute_automorphisms(*g1, cfg, aut1);
  compute_automorphisms(*g2, cfg, aut2);
  init_similarity();
  for (int16_t* map : {amap12, amap21, best_amap12}) std::fill_n(map, MAX_N, int16_t(-1));
  std::fill_n(dal_score, MAX_E, 0);
  best_bonds = 0;
  nodes = 0;
  timed_out = false;

  // Behind the scratch space, a node at depth d has at most m1 - d domains with disjoint bonds,
  // and as many again while its child is written; one more slot lets empty ranges start at the
  // end. Only more than 178 bonds can exceed POOL_CAP.
  // Unused slots stay untouched, as clearing the whole arena takes longer than most searches.
  bd_pool.reserve(POOL_CAP);
  bd_pool.resize(size_t(MAX_E + m1 * (m1 + 3) / 2 + 1));
  const int init_lo = MAX_E, init_hi = init_bidomains();
  choose_bidomain(init_lo, init_hi, ub_global);
  if (!check_timeout()) run_greedy_seeder(init_lo, init_hi);
  if (!timed_out && best_bonds < ub_global) search(0, init_lo, init_hi, {});
  emit(out);
  out->elapsed_ns = std::chrono::nanoseconds(Clock::now() - t0).count();
}

// Write the best map with the left graph first. Output buffers may be null.
inline void LineSplitMcesSolverV5::emit(MolMcsResultC* out) const {
  auto put = [&](int32_t* to_left, int32_t* to_right, int at, int x1, int x2) {
    if (to_left) to_left[at] = swapped ? x2 : x1;
    if (to_right) to_right[at] = swapped ? x1 : x2;
  };
  int atoms = 0, bonds = 0;
  for (int u = 0; u < n1; ++u)
    if (best_amap12[u] >= 0) put(out->out_atom_left, out->out_atom_right, atoms++, u, best_amap12[u]);
  int image[MAX_E];
  std::fill_n(image, MAX_E, -1);
  for (int i = 0; i < best_bonds; ++i) image[best_b1[i]] = best_b2[i];
  for (int b = 0; b < m1; ++b)
    if (image[b] >= 0) put(out->out_bond_left, out->out_bond_right, bonds++, b, image[b]);
  out->num_bonds = bonds;
  out->num_atoms = atoms;
  out->timed_out = timed_out;
  out->nodes_visited = nodes;
}

}  // namespace molmcs_v5::w5
