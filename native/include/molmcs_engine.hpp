// Workload format, parameters and C ABI of the exact MCS/MCES engine.
//
// pack_workload in simd_engine.py writes int32 words: Params, pair count, then per pair the
// objective, 1 if maps must be connected, kKinds compatibility masks and two graphs: atom, bond and
// ring counts, then the records. Only rings that have to stay complete are given.
#pragma once

#include <memory>
#include <stdexcept>
#include <utility>

#include "molmcs_bitset.hpp"

namespace molmcs {

inline constexpr int kMaxVertices = 128, kKinds = 8;

enum class Status { Optimal = 1, BudgetExhausted, UnsupportedSize, UnsupportedIsa };
enum class Objective { BondsThenAtoms = 1, EdgeSubgraph, InducedAtoms };
enum class Layout { Adaptive = 1, Narrow, Wide };
enum class Strategy { MinMax = 1, MinProduct, MinLeft };
enum class Policy { Dal = 1, RrSplit, DalPr };
enum class RingOrder { Ascending = 1, Descending };

struct Params {
	Layout layout;
	int lane_bits, unroll;
	Strategy strategy;
	int orbit_depth;
	Policy policy;
	int decay_permille, restart_threshold;
	RingOrder ring_order;
	int node_budget, threads;
};
struct Atom {
	i32 label, tag, stereo[4];  // equal labels: compatible atoms; tag 0: untagged
};
struct Bond {
	i32 a, b, kind;  // index of a mask; from 4 on a ring bond under the strict ring rule
};
struct RingMask {
	u32 w[4];  // bonds of a relevant cycle, or its atoms for the induced objective
};

struct GraphView {
	int atoms, bonds, rings;
	const Atom* atom;
	const Bond* bond;
	const RingMask* ring;

	int size() const { return atoms + bonds; }
};
struct Problem {
	Objective objective;
	int connected;
	const i32* compatible;  // kinds matching each kind
	GraphView left, right;
	i32* images{};

	bool line() const { return objective != Objective::InducedAtoms; }
	int vertices(const GraphView& g) const { return line() ? g.bonds : g.atoms; }
};
struct Outcome {
	Status status{};
	int bonds = 0, atoms = 0;
	i64 nodes = 0, sweeps = 0, orbit_prunes = 0, peak_arena_bytes = 0;
};

// Bound of the search arena, given the larger active representation and all atoms and bonds.
constexpr i64 arena_limit(i64 vertices, i64 items) {
	return 16384 + 34 * (vertices + 1) * (vertices + 1) + 512 * vertices + 128 * items;
}

class Arena {
 public:
	explicit Arena(i64 bytes) : bytes_(bytes) {}
	template <class T>
	T* take(i64 count, T fill = T{}) {
		i64 align = alignof(T), at = (used_ + align - 1) / align * align;
		used_ = at + count * i64{sizeof(T)};
		if (used_ > std::ssize(bytes_)) throw std::length_error("arena_limit is too small");
		T* out = reinterpret_cast<T*>(bytes_.data() + at);
		std::uninitialized_fill_n(out, count, fill);
		return out;
	}
	i64 used() const { return used_; }

 private:
	std::vector<u8> bytes_;
	i64 used_ = 0;
};

// Whether a map of stereo neighbours keeps the handedness, or two or more are unmapped (-2).
template <class F>
bool parity_agrees(const Atom& l, const Atom& r, F image) {
	int slot[4], sum = 0, missing = 0, swaps = 0;
	for (int i = 0; i < 4; ++i) {
		const auto* hit = std::find(r.stereo, r.stereo + 4, image(l.stereo[i]));
		slot[i] = hit == r.stereo + 4 ? -1 : int(hit - r.stereo);
		missing += slot[i] < 0;
		sum += std::max(slot[i], 0);
	}
	if (missing > 1) return true;
	for (int& s : slot) s = s < 0 ? 6 - sum : s;
	for (int i = 0; i < 4; ++i)
		for (int j = i + 1; j < 4; ++j) swaps += slot[i] > slot[j];
	return (swaps % 2 == 0) == (l.tag == r.tag);
}

struct Reader {
	const i32* at;

	template <class T>
	const T* take(int count) {
		return reinterpret_cast<const T*>(std::exchange(at, at + count * (sizeof(T) / 4)));
	}
	int number() { return *take<i32>(1); }
	GraphView graph() {
		int a = number(), b = number(), r = number();
		return {a, b, r, take<Atom>(a), take<Bond>(b), take<RingMask>(r)};
	}
	Problem problem() {
		return {Objective{number()}, number(), take<i32>(kKinds), graph(), graph()};
	}
};

extern "C" {
// `images` receives, per pair, the images of the left atoms, then of the left bonds, or -1.
void molmcs_solve(const i32* words, Outcome* outcomes, i32* images);
int molmcs_isa_state(int lane_bits);
int molmcs_sweep(const u64* words, int count, int set_words, int lane_bits, int unroll);
}

}
