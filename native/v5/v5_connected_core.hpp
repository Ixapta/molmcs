// State and set-up of the v5 connected solver. The search itself is defined elsewhere.
#pragma once
#include "v5_core_common.hpp"

#include <stdexcept>

namespace molmcs_v5::w5 {

constexpr int MAX_DEG = 12;  // neighbours of an atom of the smaller graph

struct TrailEntry { int16_t u; Bitset128 f1, f2, f3; };  // former F1[u], F2[u], F3[u]
struct SimpleEdge { int16_t u, v; };

// Side 1 is the graph with fewer atoms. The object takes about half a megabyte and never
// allocates; init() may be called again to reuse it.
struct ConnectedSolverV5 {
  using Clock = std::chrono::steady_clock;

  // The problem.
  const MolGraphC *g1 = nullptr, *g2 = nullptr;
  MolMcsConfigC cfg{};
  bool swapped = false;  // side 1 is the right graph
  bool complete_rings = false, ring_matches_ring_only = false;
  bool leaf_twin_safe = false;  // a leaf may greedily take any matching leaf
  int n1 = 0, n2 = 0, m1 = 0, m2 = 0;

  // Graphs and compatibility.
  Bitset128 adj1[MAX_N], adj2[MAX_N];
  EdgeInc inc1[MAX_N][MAX_DEG];
  uint8_t deg1[MAX_N], deg2[MAX_N];
  int16_t bond2_mat[MAX_N][MAX_N];  // bond of side 2 or -1
  BccRingInfo rings1, rings2;       // only set for complete rings
  Bitset128 atom_compat[MAX_N];     // atoms of side 2 that match an atom of side 1
  int num_bkeys = 0;
  uint8_t bond1_bkey[MAX_E];
  Bitset128 adj2_by_bkey[MAX_BKEY][MAX_N];  // neighbours in side 2 over bonds that match the key

  // Classes for the bounds. Edges i of class c are e_flat[e_start[c]..e_start[c + 1]].
  int num_acls = 0, num_ecls = 0;
  int16_t atom1_acls[MAX_N], atom2_acls[MAX_N];  // -1: matches no atom of side 1
  Bitset128 acls1[MAX_N], acls2[MAX_N];
  SimpleEdge e1_flat[MAX_E], e2_flat[MAX_E];
  int16_t e1_start[MAX_ECLS + 1], e2_start[MAX_ECLS + 1];

  // Symmetry and branching heuristics.
  AutomorphismData aut1, aut2;
  uint8_t wl_sim[MAX_N][MAX_N];  // 0..4 leading colours that agree
  int dal_score[MAX_N];          // fruitless branchings

  // Search state. F1, F2, F3: images joined to at least 1, 2, 3 images of mapped neighbours.
  Bitset128 mapped1, mapped2, rem1, rem2, excluded1, excluded2, root_removed1;
  Bitset128 dom[MAX_N], F1[MAX_N], F2[MAX_N], F3[MAX_N];
  int16_t map12[MAX_N], map21[MAX_N];
  TrailEntry trail[MAX_N * 16];  // a mapped atom adds at most MAX_DEG entries
  int trail_size = 0;

  // Results.
  int16_t best_map12[MAX_N];
  int best_bonds = 0, best_atoms = 0;
  bool full_embed_found = false, timed_out = false, has_deadline = false;
  uint64_t nodes = 0;
  Clock::time_point start_time, deadline;

  // Throws std::domain_error for a graph beyond the limits or with loops or parallel bonds.
  void init(const MolGraphC* left, const MolGraphC* right, const MolMcsConfigC& c);

  bool all_ring_bonds_closed() const;
  bool can_close_all_mapped_ring_bonds() const;
  void run_primal_seeder();
  bool check_timeout();
  Bitset128 filter_stabilizer_orbits_g2(Bitset128 images) const;
  Bitset128 stabilizer_orbit_g1(int u) const;
  void dfs(int cur_bonds, int cur_atoms);
  void solve();

 private:
  void init_graphs();
  bool init_bond_keys(bool ring_blocks);
  void init_atom_classes();
  void init_edge_classes();
  void init_search_state();
};

inline void ConnectedSolverV5::init(const MolGraphC* left, const MolGraphC* right, const MolMcsConfigC& c) {
  start_time = Clock::now();
  const std::chrono::nanoseconds timeout(c.timeout_ns);
  has_deadline = c.timeout_ns > 0 && timeout < Clock::time_point::max() - start_time;
  deadline = has_deadline ? start_time + timeout : Clock::time_point::max();

  cfg = c;
  complete_rings = c.complete_rings_only != 0;
  ring_matches_ring_only = rings_must_match(c);
  cfg.ring_matches_ring_only = ring_matches_ring_only;
  // Exchanging two leaves needs a transitive bond relation.
  leaf_twin_safe = c.bond_compare != BOND_COMPARE_ORDER_COMPAT;

  swapped = left->num_atoms > right->num_atoms;
  g1 = swapped ? right : left;
  g2 = swapped ? left : right;
  n1 = g1->num_atoms; m1 = g1->num_bonds;
  n2 = g2->num_atoms; m2 = g2->num_bonds;
  if (std::max(n1, n2) > MAX_N || std::max(m1, m2) > MAX_E) throw std::domain_error("graph size");

  rings1 = complete_rings ? analyze_bcc_rings(*g1) : BccRingInfo{};
  rings2 = complete_rings ? analyze_bcc_rings(*g2) : BccRingInfo{};
  init_graphs();
  // The ring blocks only prune, so many distinct ones may be ignored; bond orders may not.
  if (!init_bond_keys(true) && !init_bond_keys(false)) throw std::domain_error("bond keys");
  init_atom_classes();
  init_edge_classes();

  compute_automorphisms(*g1, cfg, aut1);
  compute_automorphisms(*g2, cfg, aut2);
  for (int u = 0; u < n1; ++u) {
    for (int v = 0; v < n2; ++v) {
      int hops = 0;
      while (hops < 4 && aut1.wl[hops][u] == aut2.wl[hops][v]) ++hops;
      wl_sim[u][v] = uint8_t(hops);
    }
  }
  init_search_state();
}

inline void ConnectedSolverV5::init_graphs() {
  std::fill_n(adj1, MAX_N, Bitset128{});
  std::fill_n(adj2, MAX_N, Bitset128{});
  std::fill_n(deg1, MAX_N, uint8_t(0));
  std::fill_n(deg2, MAX_N, uint8_t(0));
  std::fill_n(bond2_mat[0], MAX_N * MAX_N, int16_t(-1));
  auto add = [](Bitset128* adj, int u, int v) {
    if (u == v || adj[u].test(v)) throw std::domain_error("loop or parallel bond");
    adj[u].set(v);
    adj[v].set(u);
  };
  for (int b = 0; b < m1; ++b) {
    const int u = g1->bond_u[b], v = g1->bond_v[b], order = g1->bond_order[b];
    add(adj1, u, v);
    if (std::max(deg1[u], deg1[v]) >= MAX_DEG) throw std::domain_error("atom degree");
    EdgeInc e{int16_t(v), int16_t(b), uint8_t(order), uint8_t(bond_ub_class(order, cfg)),
              uint8_t(g1->bond_in_ring[b] != 0), rings1.isolated_len[b]};
    inc1[u][deg1[u]++] = e;
    e.to = int16_t(u);
    inc1[v][deg1[v]++] = e;
  }
  for (int b = 0; b < m2; ++b) {
    const int u = g2->bond_u[b], v = g2->bond_v[b];
    add(adj2, u, v);
    ++deg2[u];
    ++deg2[v];
    bond2_mat[u][v] = bond2_mat[v][u] = int16_t(b);
  }
}

// One key per order bucket, ring flag and, if ``ring_blocks``, ring block of a side-1 bond.
// False if there are too many.
inline bool ConnectedSolverV5::init_bond_keys(bool ring_blocks) {
  uint32_t keys[MAX_BKEY];
  num_bkeys = 0;
  for (int b = 0; b < m1; ++b) {
    const int order1 = g1->bond_order[b];
    const bool ring1 = g1->bond_in_ring[b] != 0;
    const int il1 = ring_blocks ? rings1.isolated_len[b] : 0;
    const int bs1 = ring_blocks ? rings1.bcc_size[b] : 0;
    const uint32_t key = uint32_t(bond_order_bucket(order1, cfg)) << 17 |
                         uint32_t(ring_matches_ring_only && ring1) << 16 | uint32_t(il1 << 8 | bs1);
    const int k = int(std::find(keys, keys + num_bkeys, key) - keys);
    if (k == MAX_BKEY) return false;
    bond1_bkey[b] = uint8_t(k);
    if (k < num_bkeys) continue;
    keys[num_bkeys++] = key;
    std::fill_n(adj2_by_bkey[k], MAX_N, Bitset128{});
    for (int j = 0; j < m2; ++j) {
      if (!bonds_match(order1, ring1, g2->bond_order[j], g2->bond_in_ring[j] != 0, cfg)) continue;
      if (ring_blocks && complete_rings) {
        // A bond of an isolated ring is kept with that whole ring, whose image is a ring of the
        // same length: an isolated one must be equal, a larger block must have room for it.
        const int il2 = rings2.isolated_len[j], bs2 = rings2.bcc_size[j];
        if (il1 > 0 && ((il2 > 0 && il1 != il2) || bs2 < il1)) continue;
        if (il2 > 0 && bs1 < il2) continue;
      }
      const int u = g2->bond_u[j], v = g2->bond_v[j];
      adj2_by_bkey[k][u].set(v);
      adj2_by_bkey[k][v].set(u);
    }
  }
  return true;
}

inline void ConnectedSolverV5::init_atom_classes() {
  uint64_t keys[MAX_N];
  num_acls = 0;
  std::fill_n(acls1, MAX_N, Bitset128{});
  std::fill_n(acls2, MAX_N, Bitset128{});
  for (int u = 0; u < n1; ++u) {
    const uint64_t key = atom_class_key(*g1, u, cfg);
    const int k = int(std::find(keys, keys + num_acls, key) - keys);
    if (k == num_acls) keys[num_acls++] = key;
    atom1_acls[u] = int16_t(k);
    acls1[k].set(u);
  }
  for (int v = 0; v < n2; ++v) {
    const int k = int(std::find(keys, keys + num_acls, atom_class_key(*g2, v, cfg)) - keys);
    atom2_acls[v] = int16_t(k < num_acls ? k : -1);
    if (k < num_acls) acls2[k].set(v);
  }
  for (int u = 0; u < n1; ++u) atom_compat[u] = acls2[atom1_acls[u]];
}

// Matching edges share a class. Edges whose class is absent from the other side are left out.
inline void ConnectedSolverV5::init_edge_classes() {
  int32_t key1[MAX_E], key2[MAX_E], shared[MAX_E];
  auto edge_key = [&](const MolGraphC& g, const int16_t* acls, int b) {
    const int p = acls[g.bond_u[b]], q = acls[g.bond_v[b]];
    if (std::min(p, q) < 0) return -1;
    const int ring = ring_matches_ring_only && g.bond_in_ring[b];
    return ((std::min(p, q) << 7 | std::max(p, q)) << 8 | bond_ub_class(g.bond_order[b], cfg)) << 1 | ring;
  };
  for (int b = 0; b < m1; ++b) key1[b] = edge_key(*g1, atom1_acls, b);
  for (int b = 0; b < m2; ++b) key2[b] = edge_key(*g2, atom2_acls, b);
  int num_shared = 0;
  for (int b = 0; b < m1; ++b)
    if (std::find(key2, key2 + m2, key1[b]) != key2 + m2 &&
        std::find(shared, shared + num_shared, key1[b]) == shared + num_shared)
      shared[num_shared++] = key1[b];
  // Surplus classes are merged into the last one, which can only raise a sum of minima.
  num_ecls = std::min(num_shared, MAX_ECLS);

  auto fill = [&](const MolGraphC& g, const int32_t* key, SimpleEdge* flat, int16_t* start) {
    int16_t cls[MAX_E], next[MAX_ECLS + 1]{};  // a counting sort
    for (int b = 0; b < g.num_bonds; ++b) {
      const int k = int(std::find(shared, shared + num_shared, key[b]) - shared);
      cls[b] = int16_t(k < num_shared ? std::min(k, MAX_ECLS - 1) : -1);
      if (cls[b] >= 0) ++next[cls[b] + 1];
    }
    for (int k = 0; k < MAX_ECLS; ++k) next[k + 1] = int16_t(next[k + 1] + next[k]);
    std::copy_n(next, MAX_ECLS + 1, start);
    for (int b = 0; b < g.num_bonds; ++b)
      if (cls[b] >= 0) flat[next[cls[b]]++] = {int16_t(g.bond_u[b]), int16_t(g.bond_v[b])};
  };
  fill(*g1, key1, e1_flat, e1_start);
  fill(*g2, key2, e2_flat, e2_start);
}

inline void ConnectedSolverV5::init_search_state() {
  mapped1 = mapped2 = rem1 = rem2 = excluded1 = excluded2 = root_removed1 = {};
  for (int u = 0; u < n1; ++u) {  // atoms without a counterpart never take part
    if (atom_compat[u].any()) rem1.set(u);
    rem2 |= atom_compat[u];
  }
  std::fill_n(dom, MAX_N, Bitset128{});
  std::copy_n(atom_compat, n1, dom);
  for (Bitset128* f : {F1, F2, F3}) std::fill_n(f, MAX_N, Bitset128{});
  for (int16_t* map : {map12, map21, best_map12}) std::fill_n(map, MAX_N, int16_t(-1));
  std::fill_n(dal_score, MAX_N, 0);
  trail_size = best_bonds = best_atoms = 0;
  full_embed_found = timed_out = false;
  nodes = 0;
}

}  // namespace molmcs_v5::w5
