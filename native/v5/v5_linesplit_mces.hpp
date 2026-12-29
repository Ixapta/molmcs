// Disconnected MCES of v5: McSplit on the line graphs, with bond bidomains split at every
// mapped atom. Mapping both endpoints of each bond rules out delta-Y exchanges.
#pragma once
#include "v5_core_common.hpp"

#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace molmcs_v5::w5 {

// Bonds g of side 1 and h of side 2 that agree in class and in their mapped endpoints.
struct alignas(32) Bidomain {
  Bitset256 g, h;
  uint8_t pinned = 0;  // mapped endpoints; 1 also for a ring bond that search() must decide on
};

// A bond of side 2 as an image. If flipped, its second atom is the image of the first.
struct BondImage { int score; int16_t b2; bool flip; };

// Side 1 is the graph with fewer bonds. All domains live in one arena: a node owns the range
// [bd_lo, bd_hi), its children write behind it, and the first MAX_E slots are scratch space.
struct LineSplitMcesSolverV5 {
  using Clock = std::chrono::steady_clock;
  static constexpr int POOL_CAP = 16384;

  // The problem.
  const MolGraphC *g1 = nullptr, *g2 = nullptr;
  MolMcsConfigC cfg{};
  bool swapped = false;  // side 1 is the right graph
  bool complete_rings = false;
  int n1 = 0, n2 = 0, m1 = 0, m2 = 0;

  // Graphs, symmetry and branching heuristics.
  Bitset256 inc_bonds1[MAX_N], inc_bonds2[MAX_N], ring_bonds1;
  uint64_t akey1[MAX_N], akey2[MAX_N];
  int16_t bdeg1[MAX_E], bdeg2[MAX_E];  // sum of the degrees of both endpoints
  AutomorphismData aut1, aut2;
  uint8_t bond_wl_sim[MAX_E][MAX_E][2];  // by orientation; 0: the endpoints do not match
  int dal_score[MAX_E];                  // fruitless branchings

  // Search state.
  std::vector<Bidomain> bd_pool;
  int16_t amap12[MAX_N], amap21[MAX_N];
  int16_t cur_b1[MAX_E], cur_b2[MAX_E];
  Bitset256 dfs_rest[MAX_N];  // open_ring_bonds(): bonds still to follow

  // Results.
  int16_t best_b1[MAX_E], best_b2[MAX_E], best_amap12[MAX_N];
  int best_bonds = 0, ub_global = 0;
  bool timed_out = false, has_deadline = false;
  uint64_t nodes = 0;
  Clock::time_point deadline;

  // Throws std::domain_error for a graph beyond the limits or with loops or parallel bonds.
  void solve(const MolGraphC* left, const MolGraphC* right, const MolMcsConfigC& c, MolMcsResultC* out,
             Clock::time_point t0);
  void init_graph(const MolGraphC& g, Bitset256* inc_bonds, uint64_t* akey, int16_t* bdeg);
  void init_similarity();
  int init_bidomains();
  void run_greedy_seeder(int init_lo, int init_hi);
  void emit(MolMcsResultC* out) const;

  // Reads the clock before the first node and then every 1024 nodes.
  bool check_timeout() {
    if ((nodes & 1023ULL) == 0 && has_deadline && Clock::now() >= deadline) timed_out = true;
    return timed_out;
  }

  // Bonds of one bidomain match, except by ORDER_COMPAT: 1 ~ 12 ~ 2 share a class, but not 1 ~ 2.
  bool bond_pair_ok(int b1, int b2) const {
    if (cfg.bond_compare != BOND_COMPARE_ORDER_COMPAT) return true;
    return bonds_match(g1->bond_order[b1], g1->bond_in_ring[b1] != 0, g2->bond_order[b2],
                       g2->bond_in_ring[b2] != 0, cfg);
  }

  // The ring bonds of ``alive`` on no cycle of it, so the bridges among them (Tarjan), as chain
  // bonds are on no cycle. Removing bridges makes no new ones, so one pass finds them all.
  Bitset256 open_ring_bonds(Bitset256 alive) {
    Bitset256 open;
    alive = alive & ring_bonds1;
    int16_t disc[MAX_N]{}, low[MAX_N], via[MAX_N], path[MAX_N];
    int clock = 0, size = 0;
    auto enter = [&](int u, int bond) {
      disc[u] = low[u] = int16_t(++clock);
      via[u] = int16_t(bond);
      dfs_rest[u] = inc_bonds1[u] & alive;
      if (bond >= 0) dfs_rest[u].reset(bond);
      path[size++] = int16_t(u);
    };
    for (Bitset256 todo = alive; todo.any();) {
      const int root = g1->bond_u[todo.pop_lsb()];
      if (disc[root]) continue;
      enter(root, -1);
      while (size) {
        const int u = path[size - 1];
        if (dfs_rest[u].any()) {
          const int b = dfs_rest[u].pop_lsb(), w = g1->bond_u[b] ^ g1->bond_v[b] ^ u;
          if (disc[w]) low[u] = std::min(low[u], disc[w]);
          else enter(w, b);
          continue;
        }
        if (--size == 0) break;
        const int parent = path[size - 1];
        low[parent] = std::min(low[parent], low[u]);
        if (low[u] > disc[parent]) open.set(via[u]);
      }
    }
    return open;
  }

  Bitset256 mapped_bonds(int depth) const {
    Bitset256 kept;
    for (int i = 0; i < depth; ++i) kept.set(cur_b1[i]);
    return kept;
  }

  bool all_ring_bonds_closed_mces(int depth) { return open_ring_bonds(mapped_bonds(depth)).none(); }

  // Drop the bonds that the mapped bonds and the domains cannot close. False if one is mapped.
  bool drop_open_ring_bonds(int depth, int bd_lo, int& bd_hi) {
    const Bitset256 kept = mapped_bonds(depth);
    Bitset256 alive = kept;
    for (int i = bd_lo; i < bd_hi; ++i) alive |= bd_pool[i].g;
    const Bitset256 open = open_ring_bonds(alive);
    if (open.intersects(kept)) return false;
    if (open.none()) return true;
    for (int i = bd_hi; i-- > bd_lo;) {
      bd_pool[i].g = bd_pool[i].g.andnot(open);
      if (bd_pool[i].g.none()) std::swap(bd_pool[i], bd_pool[--bd_hi]);
    }
    return true;
  }

  // Keep the current map if it beats the incumbent and leaves no ring open.
  void record(int depth) {
    if (depth <= best_bonds || (complete_rings && !all_ring_bonds_closed_mces(depth))) return;
    best_bonds = depth;
    std::copy_n(cur_b1, depth, best_b1);
    std::copy_n(cur_b2, depth, best_b2);
    std::copy_n(amap12, MAX_N, best_amap12);
  }

  // Split the domains by incidence to a1 and a2 and return the end of the parts. Bonds at only
  // one of the two atoms can no longer match.
  int split_by_atom(int src_lo, int src_hi, int dst_lo, int a1, int a2) {
    const Bitset256 at1 = inc_bonds1[a1], at2 = inc_bonds2[a2];
    Bidomain* dst = &bd_pool[dst_lo];
    for (const Bidomain *d = &bd_pool[src_lo], *end = d + (src_hi - src_lo); d != end; ++d) {
      const Bitset256 g_in = d->g & at1, h_in = d->h & at2;
      if (g_in.any() && h_in.any()) *dst++ = {g_in, h_in, uint8_t(d->pinned + 1)};
      const Bitset256 g_out = d->g.andnot(at1), h_out = d->h.andnot(at2);
      if (g_out.any() && h_out.any()) *dst++ = {g_out, h_out, d->pinned};
    }
    return int(dst - bd_pool.data());
  }

  // Map b1 to its image, then every bond whose endpoints both became mapped. Writes the domains
  // of the child to bd_hi and returns their end.
  int apply_move(int b1, const BondImage& image, int bd_lo, int bd_hi, int& depth, Bitset128& touched_a2) {
    const int b2 = image.b2, u1 = g1->bond_u[b1], w1 = g1->bond_v[b1];
    int u2 = g2->bond_u[b2], w2 = g2->bond_v[b2], end;
    if (image.flip) std::swap(u2, w2);
    const bool new_u = amap12[u1] < 0, new_w = amap12[w1] < 0;
    if (new_u && new_w) {
      end = split_by_atom(0, split_by_atom(bd_lo, bd_hi, 0, u1, u2), bd_hi, w1, w2);
    } else if (new_u || new_w) {
      end = split_by_atom(bd_lo, bd_hi, bd_hi, new_u ? u1 : w1, new_u ? u2 : w2);
    } else {
      end = int(std::copy(&bd_pool[bd_lo], &bd_pool[bd_hi], &bd_pool[bd_hi]) - bd_pool.data());
    }
    amap12[u1] = int16_t(u2);
    amap12[w1] = int16_t(w2);
    amap21[u2] = int16_t(u1);
    amap21[w2] = int16_t(w1);
    touched_a2.set(u2);
    touched_a2.set(w2);
    cur_b1[depth] = int16_t(b1);
    cur_b2[depth++] = int16_t(b2);

    int kept = bd_hi;
    for (int i = bd_hi; i < end; ++i) {
      Bidomain& d = bd_pool[i];
      if (d.g.test(b1)) continue;  // now {b1} and {b2}
      if (d.pinned >= 2) {
        const int fb1 = d.g.first(), fb2 = d.h.first();
        if (!bond_pair_ok(fb1, fb2)) continue;
        if (!complete_rings || !g1->bond_in_ring[fb1]) {
          cur_b1[depth] = int16_t(fb1);
          cur_b2[depth++] = int16_t(fb2);
          continue;
        }
        d.pinned = 1;  // the bond may stay open, so its NULL branch counts too
      }
      if (kept != i) bd_pool[kept] = d;
      ++kept;
    }
    return kept;
  }

  // Unmap the atoms of b1 whose images were not yet touched before its move.
  void undo_move(int b1, const Bitset128& touched_before) {
    for (int a : {g1->bond_u[b1], g1->bond_v[b1]}) {
      if (touched_before.test(amap12[a])) continue;
      amap21[amap12[a]] = -1;
      amap12[a] = -1;
    }
  }

  // One bond per orbit of the stored automorphisms of side 2 that fix every touched atom.
  Bitset256 filter_stabilizer_bonds_g2(Bitset256 h_mask, const Bitset128& touched_a2) const {
    int16_t active[MAX_AUTS];
    int num_active = 0;
    for (int k = 0; k < aut2.num_auts; ++k)
      if ((aut2.support[k] & touched_a2).none()) active[num_active++] = int16_t(k);
    if (num_active == 0) return h_mask;
    Bitset256 reps;
    while (h_mask.any()) {
      const int rep = h_mask.first();
      Bitset256 orbit, todo;
      orbit.set(rep);
      todo.set(rep);
      while (todo.any()) {
        const int b = todo.pop_lsb();
        for (int i = 0; i < num_active; ++i) {
          const int image = aut2.bond_perm[active[i]][b];
          if (orbit.test(image)) continue;
          orbit.set(image);
          todo.set(image);
        }
      }
      reps.set(rep);
      h_mask = h_mask.andnot(orbit);
    }
    return reps;
  }

  // Whether such an automorphism exchanges the endpoints of b2.
  bool bond2_self_symmetric(int b2, const Bitset128& touched_a2) const {
    const int u = g2->bond_u[b2], w = g2->bond_v[b2];
    for (int k = 0; k < aut2.num_auts; ++k)
      if (aut2.perm[k][u] == w && aut2.perm[k][w] == u && (aut2.support[k] & touched_a2).none()) return true;
    return false;
  }

  // Write the images of b1 among h2, best first, and return their number. The most similar
  // surroundings of the worse endpoint come first, then a small difference in line degree.
  int collect_images(int b1, Bitset256 h2, const Bitset128& touched_a2, BondImage* images) const {
    const int u1 = g1->bond_u[b1], w1 = g1->bond_v[b1];
    auto fits = [&](int a, int x) { return amap12[a] == x || (amap12[a] < 0 && amap21[x] < 0); };
    int count = 0;
    while (h2.any()) {
      const int b2 = h2.pop_lsb(), u2 = g2->bond_u[b2], w2 = g2->bond_v[b2];
      if (!bond_pair_ok(b1, b2)) continue;
      const uint8_t* sim = bond_wl_sim[b1][b2];
      const int gap = std::abs(bdeg1[b1] - bdeg2[b2]);
      const bool forward = sim[0] && fits(u1, u2) && fits(w1, w2);
      const bool reverse = sim[1] && fits(u1, w2) && fits(w1, u2) &&
                           !(forward && bond2_self_symmetric(b2, touched_a2));
      for (int flip = 0; flip < 2; ++flip) {
        if (!(flip ? reverse : forward)) continue;
        const int score = (sim[flip] >> 4) * 1024 + (sim[flip] & 15) - 16 * gap;
        int i = count++;
        for (; i > 0 && images[i - 1].score < score; --i) images[i] = images[i - 1];
        images[i] = {score, int16_t(b2), flip != 0};
      }
    }
    return count;
  }

  // The domain to branch on, or -1: most pinned first, then the smallest. Sets ``gain`` to the
  // McSplit bound on the bonds that the domains can add.
  int choose_bidomain(int bd_lo, int bd_hi, int& gain) const {
    int choice = -1, top = 0;
    gain = 0;
    for (int i = bd_lo; i < bd_hi; ++i) {
      const int g = bd_pool[i].g.count(), h = bd_pool[i].h.count();
      const int score = (bd_pool[i].pinned + 1) * 1024 - std::max(g, h);
      gain += std::min(g, h);
      if (score > top) { top = score; choice = i; }
    }
    return choice;
  }

  // The bond with the most fruitless branchings, then the highest line degree.
  int choose_bond(Bitset256 g) const {
    int choice = -1, top = -1;
    while (g.any()) {
      const int b = g.pop_lsb(), score = dal_score[b] * 64 + bdeg1[b];
      if (score > top) { top = score; choice = b; }
    }
    return choice;
  }

  // NULL branch: leave b1 unmapped. The node owns its domains, so nothing is copied or restored.
  void drop_bond(int bd, int b1, int& bd_hi) {
    bd_pool[bd].g.reset(b1);
    if (bd_pool[bd].g.none()) std::swap(bd_pool[bd], bd_pool[--bd_hi]);
  }

  // Exact: the domains are invariant under the automorphisms of side 2 that fix the touched
  // atoms, so one image per orbit suffices, and leaving b1 out covers all other solutions.
  void search(int depth, int bd_lo, int bd_hi, const Bitset128& touched_a2) {
    record(depth);
    while (!check_timeout()) {  // one round per NULL branch
      ++nodes;
      int gain, bd = choose_bidomain(bd_lo, bd_hi, gain);
      if (depth + gain <= best_bonds) return;
      if (complete_rings) {
        if (!drop_open_ring_bonds(depth, bd_lo, bd_hi)) return;
        bd = choose_bidomain(bd_lo, bd_hi, gain);
        if (depth + gain <= best_bonds) return;
      }
      const int before = best_bonds;
      const int b1 = choose_bond(bd_pool[bd].g);
      BondImage images[2 * MAX_E];
      const int count = collect_images(b1, filter_stabilizer_bonds_g2(bd_pool[bd].h, touched_a2),
                                       touched_a2, images);
      for (int i = 0; i < count; ++i) {
        int child_depth = depth;
        Bitset128 child_touched = touched_a2;
        const int end = apply_move(b1, images[i], bd_lo, bd_hi, child_depth, child_touched);
        search(child_depth, bd_hi, end, child_touched);
        undo_move(b1, touched_a2);
        if (timed_out || depth + gain <= best_bonds) return;
      }
      dal_score[b1] += best_bonds == before;
      drop_bond(bd, b1, bd_hi);
    }
  }
};

}  // namespace molmcs_v5::w5

#include "v5_linesplit_solve.hpp"
