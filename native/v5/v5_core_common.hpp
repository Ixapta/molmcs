// Allocation-free parts shared by the v5 solvers: bitsets, chemical predicates, ring blocks
// and automorphisms.
#pragma once
#include "molmcs_api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace molmcs_v5::w5 {

constexpr int MAX_N = 128;     // atoms
constexpr int MAX_E = 192;     // bonds
constexpr int MAX_AUTS = 64;   // stored automorphisms
constexpr int MAX_BKEY = 64;   // distinct bond keys of the smaller graph
constexpr int MAX_ECLS = 128;  // edge classes of the bounds

// ---------------------------------------------------------------------------------------------
// Bitsets. first() and pop_lsb() need a nonempty set; a.andnot(b) is a without b.

struct Bitset128 {
  uint64_t lo = 0, hi = 0;

  static Bitset128 single(int i) { Bitset128 r; r.set(i); return r; }
  static Bitset128 first_n(int n) {
    Bitset128 r;
    r.lo = n >= 64 ? ~0ULL : (1ULL << n) - 1;
    r.hi = n >= 128 ? ~0ULL : n > 64 ? (1ULL << (n - 64)) - 1 : 0;
    return r;
  }

  void set(int i) { (i < 64 ? lo : hi) |= 1ULL << (i & 63); }
  void reset(int i) { (i < 64 ? lo : hi) &= ~(1ULL << (i & 63)); }
  bool test(int i) const { return ((i < 64 ? lo : hi) >> (i & 63)) & 1; }
  bool any() const { return (lo | hi) != 0; }
  bool none() const { return (lo | hi) == 0; }
  int count() const { return __builtin_popcountll(lo) + __builtin_popcountll(hi); }
  int first() const { return lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll(hi); }
  int pop_lsb() {
    uint64_t& word = lo ? lo : hi;
    const int i = (lo ? 0 : 64) + __builtin_ctzll(word);
    word &= word - 1;
    return i;
  }

  Bitset128 andnot(const Bitset128& o) const { return {lo & ~o.lo, hi & ~o.hi}; }
  Bitset128 operator&(const Bitset128& o) const { return {lo & o.lo, hi & o.hi}; }
  Bitset128 operator|(const Bitset128& o) const { return {lo | o.lo, hi | o.hi}; }
  Bitset128 operator~() const { return {~lo, ~hi}; }
  Bitset128& operator&=(const Bitset128& o) { lo &= o.lo; hi &= o.hi; return *this; }
  Bitset128& operator|=(const Bitset128& o) { lo |= o.lo; hi |= o.hi; return *this; }
  bool operator==(const Bitset128& o) const { return lo == o.lo && hi == o.hi; }
};

struct alignas(32) Bitset256 {
#if defined(__AVX2__)
  union {
    __m256i v;
    uint64_t w[4];
  };

  Bitset256() : v(_mm256_setzero_si256()) {}
  explicit Bitset256(__m256i x) : v(x) {}

  bool none() const { return _mm256_testz_si256(v, v) != 0; }
  bool intersects(const Bitset256& o) const { return _mm256_testz_si256(v, o.v) == 0; }
  Bitset256 andnot(const Bitset256& o) const { return Bitset256(_mm256_andnot_si256(o.v, v)); }
  Bitset256 operator&(const Bitset256& o) const { return Bitset256(_mm256_and_si256(v, o.v)); }
  Bitset256 operator|(const Bitset256& o) const { return Bitset256(_mm256_or_si256(v, o.v)); }
  Bitset256 operator~() const { return Bitset256(_mm256_andnot_si256(v, _mm256_set1_epi64x(-1))); }
  bool operator==(const Bitset256& o) const {
    const __m256i x = _mm256_xor_si256(v, o.v);
    return _mm256_testz_si256(x, x) != 0;
  }
#else
  uint64_t w[4];

  Bitset256() : w{0, 0, 0, 0} {}
  Bitset256(uint64_t a, uint64_t b, uint64_t c, uint64_t d) : w{a, b, c, d} {}

  bool none() const { return (w[0] | w[1] | w[2] | w[3]) == 0; }
  bool intersects(const Bitset256& o) const { return !(*this & o).none(); }
  Bitset256 andnot(const Bitset256& o) const {
    return {w[0] & ~o.w[0], w[1] & ~o.w[1], w[2] & ~o.w[2], w[3] & ~o.w[3]};
  }
  Bitset256 operator&(const Bitset256& o) const {
    return {w[0] & o.w[0], w[1] & o.w[1], w[2] & o.w[2], w[3] & o.w[3]};
  }
  Bitset256 operator|(const Bitset256& o) const {
    return {w[0] | o.w[0], w[1] | o.w[1], w[2] | o.w[2], w[3] | o.w[3]};
  }
  Bitset256 operator~() const { return {~w[0], ~w[1], ~w[2], ~w[3]}; }
  bool operator==(const Bitset256& o) const {
    return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
  }
#endif

  Bitset256& operator&=(const Bitset256& o) { return *this = *this & o; }
  Bitset256& operator|=(const Bitset256& o) { return *this = *this | o; }
  bool any() const { return !none(); }
  void set(int i) { w[i >> 6] |= 1ULL << (i & 63); }
  void reset(int i) { w[i >> 6] &= ~(1ULL << (i & 63)); }
  bool test(int i) const { return (w[i >> 6] >> (i & 63)) & 1; }
  int count() const {
    return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]) +
           __builtin_popcountll(w[2]) + __builtin_popcountll(w[3]);
  }
  int first() const {
    int k = 0;
    while (!w[k]) ++k;
    return k * 64 + __builtin_ctzll(w[k]);
  }
  int pop_lsb() {
    int k = 0;
    while (!w[k]) ++k;
    const int i = k * 64 + __builtin_ctzll(w[k]);
    w[k] &= w[k] - 1;
    return i;
  }
};

// ---------------------------------------------------------------------------------------------
// Chemical predicates. Bond orders lie in 0..255, and 12 is aromatic.

struct EdgeInc {
  int16_t to, bond_idx;
  uint8_t btype, ub_class, in_ring, ring_cycle_len;  // ring_cycle_len: see BccRingInfo::isolated_len
};

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Complete rings imply that ring bonds match ring bonds only.
inline bool rings_must_match(const MolMcsConfigC& c) {
  return c.ring_matches_ring_only || c.complete_rings_only;
}

// Orders in one bucket match exactly the same orders, so an automorphism may exchange them.
// ORDER_COMPAT is not transitive (1 ~ 12 ~ 2, but not 1 ~ 2): each order is its own bucket.
inline int bond_order_bucket(int order, const MolMcsConfigC& c) {
  if (c.bond_compare == BOND_COMPARE_ANY) return 0;
  if (c.bond_compare == BOND_COMPARE_ORDER_RDKIT && order == 12) return 1;
  return order;
}

// Matching orders share this class. The converse fails for ORDER_COMPAT, so it only serves bounds.
inline int bond_ub_class(int order, const MolMcsConfigC& c) {
  if (c.bond_compare == BOND_COMPARE_ORDER_COMPAT && (order == 2 || order == 12)) return 1;
  return bond_order_bucket(order, c);
}

inline bool bonds_match(int order1, bool ring1, int order2, bool ring2, const MolMcsConfigC& c) {
  if (rings_must_match(c) && ring1 != ring2) return false;
  if (c.bond_compare == BOND_COMPARE_ORDER_COMPAT)
    return order1 == order2 || (order1 == 12 && (order2 == 1 || order2 == 2)) ||
           (order2 == 12 && (order1 == 1 || order1 == 2));
  return bond_order_bucket(order1, c) == bond_order_bucket(order2, c);
}

// Two atoms match exactly when their keys agree.
inline uint64_t atom_class_key(const MolGraphC& g, int u, const MolMcsConfigC& c) {
  uint32_t kind = 0;
  if (c.atom_compare == ATOM_COMPARE_ELEMENTS) kind = uint32_t(g.atom_element[u]);
  if (c.atom_compare == ATOM_COMPARE_ISOTOPES) kind = uint32_t(g.atom_isotope[u]);
  if (c.atom_compare == ATOM_COMPARE_ANY_HEAVY) kind = g.atom_element[u] == 1;
  const uint64_t ring = rings_must_match(c) && g.atom_in_ring[u];
  const uint64_t valence = c.match_valences ? uint32_t(g.atom_valence[u]) & 0xffffff : 0;
  return uint64_t(kind) << 25 | ring << 24 | valence;
}

inline bool atoms_match(const MolGraphC& g1, int u, const MolGraphC& g2, int v, const MolMcsConfigC& c) {
  return atom_class_key(g1, u, c) == atom_class_key(g2, v, c);
}

// ---------------------------------------------------------------------------------------------
// Ring blocks: Tarjan's biconnected components over the bonds flagged as ring bonds.

struct BccRingInfo {
  uint8_t isolated_len[MAX_E]{};  // length of the ring if the block is one simple ring, else 0
  uint8_t bcc_size[MAX_E]{};      // atoms of the block; 2 for a bond outside rings
};

inline BccRingInfo analyze_bcc_rings(const MolGraphC& g) {
  BccRingInfo info;
  const int n = g.num_atoms, m = g.num_bonds;

  // Incidence lists: bonds of atom u at start[u]..start[u + 1].
  int16_t start[MAX_N + 1]{}, next[MAX_N], incident[2 * MAX_E];
  for (int b = 0; b < m; ++b) {
    if (!g.bond_in_ring[b]) { info.bcc_size[b] = 2; continue; }
    ++start[g.bond_u[b] + 1];
    ++start[g.bond_v[b] + 1];
  }
  for (int u = 0; u < n; ++u) {
    start[u + 1] = int16_t(start[u + 1] + start[u]);
    next[u] = start[u];
  }
  for (int b = 0; b < m; ++b) {
    if (!g.bond_in_ring[b]) continue;
    incident[next[g.bond_u[b]]++] = int16_t(b);
    incident[next[g.bond_v[b]]++] = int16_t(b);
  }
  std::copy_n(start, n, next);

  int16_t disc[MAX_N]{}, low[MAX_N], via[MAX_N];  // via: the bond that discovered an atom
  int16_t path[MAX_N], open[MAX_E];               // DFS path; bonds of unfinished blocks
  int clock = 0, depth = 0, num_open = 0;
  auto enter = [&](int u, int bond) {
    disc[u] = low[u] = int16_t(++clock);
    via[u] = int16_t(bond);
    path[depth++] = int16_t(u);
  };

  // Pop the block that ends with bond ``last``.
  auto close_block = [&](int last) {
    Bitset128 atoms;
    int first = num_open, b;
    do {
      b = open[--first];
      atoms.set(g.bond_u[b]);
      atoms.set(g.bond_v[b]);
    } while (b != last);
    const int ne = num_open - first, nv = atoms.count();
    const int iso_l = (ne >= 3 && nv == ne) ? nv : 0;
    for (int k = first; k < num_open; ++k) {
      info.isolated_len[open[k]] = uint8_t(iso_l);
      info.bcc_size[open[k]] = uint8_t(nv);
    }
    num_open = first;
  };

  for (int root = 0; root < n; ++root) {
    if (disc[root]) continue;
    enter(root, -1);
    while (depth) {
      const int u = path[depth - 1];
      if (next[u] < start[u + 1]) {
        const int b = incident[next[u]++], v = g.bond_u[b] ^ g.bond_v[b] ^ u;
        if (b == via[u]) continue;
        if (!disc[v]) {
          open[num_open++] = int16_t(b);
          enter(v, b);
        } else if (disc[v] < disc[u]) {
          open[num_open++] = int16_t(b);
          low[u] = std::min(low[u], disc[v]);
        }
        continue;
      }
      if (--depth == 0) break;
      const int parent = path[depth - 1];
      low[parent] = std::min(low[parent], low[u]);
      if (low[u] >= disc[parent]) close_block(via[u]);
    }
  }
  return info;
}

// ---------------------------------------------------------------------------------------------
// Automorphisms that preserve atom keys and bond classes, preferably moving few atoms, so that
// many of them survive in the stabilizer of a partial map.

struct AutomorphismData {
  int num_auts = 0;
  int16_t perm[MAX_AUTS][MAX_N];
  int16_t bond_perm[MAX_AUTS][MAX_E];
  Bitset128 support[MAX_AUTS];  // atoms that are moved
  int16_t orbits[MAX_N];        // smallest atom of the orbit under all stored automorphisms
  uint64_t wl[4][MAX_N];        // Weisfeiler-Leman colours after 0..3 hops, comparable across graphs
};

// Backtracking search for one automorphism that maps a -> b.
struct AutomorphismSearch {
  int n;
  int16_t bond_at[MAX_N][MAX_N];  // bond or -1
  int bond_class[MAX_E];
  Bitset128 adj[MAX_N], alike[MAX_N];  // alike: atoms of equal key and colour
  int16_t image[MAX_N], preimage[MAX_N];

  bool run(int a, int b, int step_limit, int& steps) {
    // The order depends on a alone: grow from a, then take the other components.
    int16_t order[MAX_N];
    Bitset128 prior[MAX_N], cand[MAX_N], todo = Bitset128::first_n(n), reach, used;
    for (int d = 0, u = a; d < n; ++d) {
      order[d] = int16_t(u);
      prior[d] = adj[u].andnot(todo);
      todo.reset(u);
      reach |= adj[u];
      const Bitset128 near = todo & reach;
      if (todo.any()) u = near.any() ? near.first() : todo.first();
    }
    std::fill_n(image, n, int16_t(-1));
    std::fill_n(preimage, n, int16_t(-1));
    cand[0] = Bitset128::single(b);
    for (int d = 0; d >= 0;) {
      const int u = order[d];
      if (image[u] >= 0) {  // back from a failed subtree
        used.reset(image[u]);
        preimage[image[u]] = -1;
        image[u] = -1;
      }
      if (cand[d].none()) { --d; continue; }
      if (++steps > step_limit) return false;
      // Close a transposition if one is open, else fix the atom: this keeps the support local.
      int x = preimage[u];
      if (x < 0 || !cand[d].test(x)) x = cand[d].test(u) ? u : cand[d].first();
      cand[d].reset(x);
      if (!preserves_bonds(u, x, prior[d])) continue;
      image[u] = int16_t(x);
      preimage[x] = int16_t(u);
      used.set(x);
      if (++d == n) return true;
      cand[d] = alike[order[d]].andnot(used);
      for (Bitset128 rest = prior[d]; rest.any();) cand[d] &= adj[image[rest.pop_lsb()]];
    }
    return false;
  }

  // Bonds of u to mapped atoms must have images of their class. As all bonds map injectively to
  // bonds, a complete map is an automorphism.
  bool preserves_bonds(int u, int x, Bitset128 mapped) const {
    while (mapped.any()) {
      const int y = mapped.pop_lsb(), b = bond_at[x][image[y]];
      if (b < 0 || bond_class[b] != bond_class[bond_at[u][y]]) return false;
    }
    return true;
  }
};

// The graph must be simple. A missed automorphism merely loses pruning, so both the search for
// one pair and all searches together are cut off by deterministic step counts.
inline void compute_automorphisms(const MolGraphC& g, const MolMcsConfigC& cfg, AutomorphismData& ad) {
  constexpr int STEP_LIMIT = 3000, TOTAL_LIMIT = STEP_LIMIT * MAX_AUTS;
  const int n = g.num_atoms, m = g.num_bonds;
  AutomorphismSearch search;
  search.n = n;
  std::fill_n(search.bond_at[0], MAX_N * MAX_N, int16_t(-1));
  for (int b = 0; b < m; ++b) {
    const int u = g.bond_u[b], v = g.bond_v[b];
    search.bond_at[u][v] = search.bond_at[v][u] = int16_t(b);
    search.adj[u].set(v);
    search.adj[v].set(u);
    search.bond_class[b] =
        bond_order_bucket(g.bond_order[b], cfg) * 2 + (rings_must_match(cfg) && g.bond_in_ring[b]);
  }

  uint64_t key[MAX_N];
  for (int u = 0; u < n; ++u) {
    key[u] = atom_class_key(g, u, cfg);
    ad.wl[0][u] = splitmix64(key[u]);
  }
  for (int hop = 1; hop < 4; ++hop) {
    for (int u = 0; u < n; ++u) {
      uint64_t sum = 0;  // independent of the neighbour order
      for (Bitset128 rest = search.adj[u]; rest.any();) {
        const int v = rest.pop_lsb();
        const uint64_t bond = uint64_t(search.bond_class[search.bond_at[u][v]]);
        sum += splitmix64(ad.wl[hop - 1][v] ^ splitmix64(bond));
      }
      ad.wl[hop][u] = splitmix64(ad.wl[hop - 1][u] ^ splitmix64(sum));
    }
  }
  for (int u = 0; u < n; ++u)
    for (int v = 0; v < n; ++v)
      if (key[u] == key[v] && ad.wl[3][u] == ad.wl[3][v]) search.alike[u].set(v);

  // Union-find whose roots are the smallest members.
  for (int u = 0; u < n; ++u) ad.orbits[u] = int16_t(u);
  auto find = [&](int u) {
    while (ad.orbits[u] != u) u = ad.orbits[u] = ad.orbits[ad.orbits[u]];
    return u;
  };

  ad.num_auts = 0;
  int total = 0;
  for (int a = 0; a < n; ++a) {
    for (int b = a + 1; b < n && ad.num_auts < MAX_AUTS && total < TOTAL_LIMIT; ++b) {
      if (!search.alike[a].test(b)) continue;
      // One orbit needs no further generator, but exchanges of close atoms are worth having all.
      if (find(a) == find(b) && (search.adj[a] & search.adj[b]).none()) continue;
      int steps = 0;
      const bool found = search.run(a, b, STEP_LIMIT, steps);
      total += steps;
      if (!found) continue;
      const int k = ad.num_auts++;
      ad.support[k] = {};
      for (int u = 0; u < n; ++u) {
        const int x = search.image[u];
        ad.perm[k][u] = int16_t(x);
        if (x == u) continue;
        ad.support[k].set(u);
        const int p = find(u), q = find(x);
        ad.orbits[std::max(p, q)] = int16_t(std::min(p, q));
      }
      for (int i = 0; i < m; ++i)
        ad.bond_perm[k][i] = search.bond_at[search.image[g.bond_u[i]]][search.image[g.bond_v[i]]];
    }
  }
  for (int u = 0; u < n; ++u) ad.orbits[u] = int16_t(find(u));
}

}  // namespace molmcs_v5::w5
