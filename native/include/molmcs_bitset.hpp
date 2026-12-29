// Fixed 64/128-bit sets and sweeps returning sum(min(|L|, |R|)) over contiguous bidomains.
#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <vector>

namespace molmcs {

using u8 = std::uint8_t;
using i32 = std::int32_t;
using u32 = std::uint32_t;
using i64 = std::int64_t;
using u64 = std::uint64_t;

template <int Words>
struct BitSet {
	using Word = std::conditional_t<Words == 1, u64, unsigned __int128>;
	Word w = 0;

	void set(int i) { w |= Word{1} << i; }
	void reset(int i) { w &= ~(Word{1} << i); }
	bool test(int i) const { return w >> i & 1; }
	bool any() const { return w != 0; }
	u64 high() const { return u64(w >> 64 * (Words - 1)); }
	int count() const {
		return std::popcount(u64(w)) + (Words == 2 ? std::popcount(high()) : 0);
	}
	int pop() {  // removes and returns the first member of a nonempty set
		u64 low = u64(w);
		int i = low ? std::countr_zero(low) : 64 + std::countr_zero(high());
		w &= w - 1;
		return i;
	}
	BitSet operator|(BitSet b) const { return {w | b.w}; }
	BitSet operator&(BitSet b) const { return {w & b.w}; }
	BitSet operator-(BitSet b) const { return {w & ~b.w}; }
	bool operator==(const BitSet&) const = default;

	struct Cursor {  // for range loops only
		BitSet rest;
		int operator*() { return rest.pop(); }
		void operator++() {}
		bool operator!=(const Cursor&) const { return rest.any(); }
	};
	Cursor begin() const { return {*this}; }
	Cursor end() const { return {}; }
};

template <class S>
struct Bidomain {
	S left{}, right{};
	Bidomain operator|(const Bidomain& b) const { return {left | b.left, right | b.right}; }
	Bidomain operator&(const Bidomain& b) const { return {left & b.left, right & b.right}; }
	Bidomain operator-(const Bidomain& b) const { return {left - b.left, right - b.right}; }
	int gain() const { return std::min(left.count(), right.count()); }
};

template <class S>
using Sweep = int (*)(const Bidomain<S>*, int);

template <class S, int Unroll>
int sweep_scalar(const Bidomain<S>* d, int n) {
	int lane[Unroll]{}, total = 0, i = 0;
	for (; i + Unroll <= n; i += Unroll)
		for (int k = 0; k < Unroll; ++k) lane[k] += d[i + k].gain();
	for (; i < n; ++i) total += d[i].gain();
	for (int part : lane) total += part;
	return total;
}

// SWAR popcounts in 64-bit lanes, then a minimum with the other side. A macro, as the attribute has
// to be on the vector code.
#define MOLMCS_SWEEP(NAME, BITS, ATTRIBUTE) \
	template <class S, int Unroll> \
	ATTRIBUTE int NAME(const Bidomain<S>* d, int n) { \
		typedef u64 Reg __attribute__((vector_size(BITS / 8))); \
		constexpr int kPer = sizeof(Reg) / sizeof(Bidomain<S>); \
		Reg lane[Unroll]{}, across{}, over{}; \
		for (int j = 0; j < BITS / 64; ++j) across[j] = j ^ 1, over[j] = j ^ 2; \
		int i = 0; \
		for (; i + kPer * Unroll <= n; i += kPer * Unroll) \
			for (int k = 0; k < Unroll; ++k) { \
				Reg x; \
				std::memcpy(&x, d + i + kPer * k, sizeof x); \
				x -= x >> 1 & 0x5555555555555555u; \
				x = (x & 0x3333333333333333u) + (x >> 2 & 0x3333333333333333u); \
				x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fu; \
				for (int shift : {8, 16, 32}) x += x >> shift; \
				x &= 255; \
				Reg y = __builtin_shuffle(x, across); \
				if (sizeof(S) == 16) x += y, y = __builtin_shuffle(x, over); \
				lane[k] += x < y ? x : y; \
			} \
		u64 total = 0; \
		for (int j = 0; j < Unroll * BITS / 64; ++j) total += lane[j * 64 / BITS][j % (BITS / 64)]; \
		return int(total * 4 / sizeof(S)) + sweep_scalar<S, 1>(d + i, n - i); \
	}
#if defined(__x86_64__)
MOLMCS_SWEEP(sweep_avx2, 256, __attribute__((target("avx2"))))
MOLMCS_SWEEP(sweep_avx512, 512, __attribute__((target("avx512f"))))
#elif defined(__aarch64__)
MOLMCS_SWEEP(sweep_neon, 256, )  // pairs of 128-bit registers
#endif
#undef MOLMCS_SWEEP

template <class S, int Unroll>
Sweep<S> sweep_for(int lane_bits) {  // null when not compiled
	if (lane_bits == 64) return sweep_scalar<S, Unroll>;
#if defined(__x86_64__)
	if (lane_bits == 256) return sweep_avx2<S, Unroll>;
	if (lane_bits == 512) return sweep_avx512<S, Unroll>;
#elif defined(__aarch64__)
	if (lane_bits == 128) return sweep_neon<S, Unroll>;
#endif
	return nullptr;
}

enum IsaState { kNotCompiled = 1, kNotSupported, kSupported };

inline IsaState isa_state(int lane_bits) {
	if (!sweep_for<BitSet<1>, 1>(lane_bits)) return kNotCompiled;
#if defined(__x86_64__)
	if ((lane_bits == 256 && !__builtin_cpu_supports("avx2")) ||
			(lane_bits == 512 && !__builtin_cpu_supports("avx512f")))
		return kNotSupported;
#endif
	return kSupported;
}

// Null for an unsupported width or unroll. Width 1 picks a path; AVX-512 has to be requested.
template <class S>
Sweep<S> select_sweep(int lane_bits, int unroll) {
	for (int width : {128, 256, 64})
		if (lane_bits == 1 && isa_state(width) == kSupported) lane_bits = width;
	if (isa_state(lane_bits) != kSupported) return nullptr;
	if (unroll == 1) return sweep_for<S, 1>(lane_bits);
	if (unroll == 2) return sweep_for<S, 2>(lane_bits);
	return unroll == 4 ? sweep_for<S, 4>(lane_bits) : nullptr;
}

// The same over raw words; -1 for an unsupported path or a negative count.
template <int Words>
int sweep_words(const u64* words, int count, int lane_bits, int unroll) {
	auto sweep = select_sweep<BitSet<Words>>(lane_bits, unroll);
	if (!sweep || count < 0) return -1;
	std::vector<Bidomain<BitSet<Words>>> domains(count);
	if (count > 0)  // else the pointers may be null
		std::memcpy(static_cast<void*>(domains.data()), words, count * sizeof domains[0]);
	return sweep(domains.data(), count);
}

}
