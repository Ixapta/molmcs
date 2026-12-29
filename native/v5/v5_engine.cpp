// C ABI of the v5 engine.
#include <atomic>
#include <memory>
#include <numeric>
#include <system_error>
#include <thread>

#include "v5_connected.hpp"
#include "v5_linesplit_mces.hpp"

using molmcs_v5::w5::MAX_E, molmcs_v5::w5::MAX_N;

static bool below(int32_t x, int limit) { return uint32_t(x) < uint32_t(limit); }

static int32_t graph_error(const MolGraphC& g) {
  if (!below(g.num_atoms, MAX_N + 1) || !below(g.num_bonds, MAX_E + 1)) return -2;
  if (g.num_atoms && !(g.atom_element && g.atom_valence && g.atom_isotope && g.atom_in_ring)) return -1;
  if (g.num_bonds && !(g.bond_u && g.bond_v && g.bond_order && g.bond_in_ring)) return -1;
  for (int b = 0; b < g.num_bonds; ++b)
    if (!below(g.bond_order[b], 256) || !below(g.bond_u[b], g.num_atoms) || !below(g.bond_v[b], g.num_atoms)) return -3;
  return 0;
}

// The output buffers are optional.
int32_t molmcs_solve_pair(const MolGraphC* left, const MolGraphC* right, const MolMcsConfigC* cfg, MolMcsResultC* out) {
  if (!left || !right || !cfg || !out) return -1;
  if (!below(cfg->atom_compare, 4) || !below(cfg->bond_compare, 4) || !below(cfg->objective, 3) || cfg->timeout_ns < 0) return -3;
  for (auto* g : {left, right}) if (int32_t code = graph_error(*g)) return code;
  try {
    const auto t0 = std::chrono::steady_clock::now();
    if (cfg->objective == OBJ_MCES_DISCONNECTED) {
      auto solver = std::make_unique<molmcs_v5::w5::LineSplitMcesSolverV5>();
      solver->solve(left, right, *cfg, out, t0);
    } else {
      auto solver = std::make_unique<molmcs_v5::w5::ConnectedSolverV5>();
      solver->init(left, right, *cfg);
      solve_connected(*solver, out, t0);
    }
    return 0;
  } catch (...) {
    return -4;
  }
}

// Workers steal the largest remaining pair; no result depends on another.
int32_t molmcs_solve_batch(int32_t num_pairs, const MolGraphC* lefts, const MolGraphC* rights,
                           const MolMcsConfigC* cfg, MolMcsResultC* outs, int32_t num_threads) {
  if (num_pairs < 0 || num_threads < 1) return -2;
  if (num_pairs == 0) return 0;
  if (!lefts || !rights || !cfg || !outs) return -1;
  try {
    std::vector<int32_t> order(num_pairs), codes(num_pairs);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      const int64_t size_a = int64_t(lefts[a].num_atoms) * rights[a].num_atoms;
      const int64_t size_b = int64_t(lefts[b].num_atoms) * rights[b].num_atoms;
      return size_a != size_b ? size_a > size_b : a < b;
    });
    std::atomic<int32_t> next_pos{0};
    auto work = [&] {
      for (int32_t pos; (pos = next_pos.fetch_add(1, std::memory_order_relaxed)) < num_pairs;) {
        const int32_t i = order[pos];
        codes[i] = molmcs_solve_pair(lefts + i, rights + i, cfg, outs + i);
      }
    };
    const int num_helpers = std::min(num_threads, num_pairs) - 1;
    std::vector<std::thread> threads;
    threads.reserve(num_helpers);
    try {
      while (int(threads.size()) < num_helpers) threads.emplace_back(work);
    } catch (const std::system_error&) {
      // The threads that did start, and this one, do all the work.
    }
    work();
    for (std::thread& thread : threads) thread.join();
    return *std::min_element(codes.begin(), codes.end());
  } catch (...) {
    return -4;
  }
}

const char* molmcs_engine_name(void) { return "v5_linesplit_champion"; }
