// Exact MCS/MCES search: bidomain branch and bound with an explicit stack.
//
// Vertices are bonds, or atoms for the induced objective. Once atom x is mapped to y, bonds at x
// may only go to bonds at y, so delta-Y exchanges are unreachable.
//
// Symmetry reductions, as equalities between optima of states S:
//   target orbits  opt(S + u->v) = opt(S + u->g(v)) for automorphisms g fixing all mapped atoms;
//   pattern twins  once u stays unmatched, so do its twins, as exchanging them would use u.
#include "molmcs_engine.hpp"

#include <array>
#include <atomic>
#include <span>
#include <thread>

namespace molmcs {
namespace {

constexpr int kRounds = 6, kGenerators = 64, kScale = 4096;

u32 mix(u32 x) {
	x = (x ^ x >> 16) * 0x45d9f3bu;
	x = (x ^ x >> 16) * 0x45d9f3bu;
	return x ^ x >> 16;
}

using KindMap = std::array<int, kKinds>;
struct Arc {
	int atom, bond;
};

template <class S, bool kLine>
class Search {
	using Domain = Bidomain<S>;
	struct Side : GraphView {
		int n;
		int* start;
		Arc* arc;
		S *adj, *at;  // vertex adjacency; bonds at an atom (kLine) or its ring neighbours
		u32* hue;     // kRounds refinement colours per atom
		S in_ring{};

		std::span<const Arc> arcs(int x) const { return {arc + start[x], arc + start[x + 1]}; }
		int bond_between(int x, int y) const {
			for (const Arc& a : arcs(x))
				if (a.atom == y) return a.bond;
			return -1;
		}
		S cycle(int k) const {
			S out;
			std::memcpy(&out.w, ring + k, sizeof out);
			return out;
		}
	};
	struct Frame {
		Domain* d{};
		u8* touch{};  // mapped endpoints (kLine) or adjacency per bidomain
		u64 generators = 0;  // automorphisms fixing every mapped right atom
		S pending[2]{};  // right candidates per orientation
		int count = 0, bound = -1, left = -1, added[2] = {-1, -1};

		void emit(const Domain& part, int touched) {
			if (part.left.any() && part.right.any()) d[count] = part, touch[count++] = u8(touched);
		}
		void restrict_to(const Domain& kept) {
			int size = std::exchange(count, 0);
			for (int i = 0; i < size; ++i) emit(d[i] & kept, touch[i]);
		}
		Domain live(int least_touch) const {
			Domain all;
			for (int i = 0; i < count; ++i)
				if (touch[i] >= least_touch) all = all | d[i];
			return all;
		}
	};

	const Problem& p_;
	const Params& q_;
	Arena arena_;
	Sweep<S> sweep_;
	bool connected_ = p_.connected, closing_ = p_.left.rings > 0;
	const KindMap closure_ = close_kinds();
	const Side l_ = make_side(p_.left), r_ = make_side(p_.right);
	int width_ = std::min(l_.n, r_.n), depth_ = 0, atoms_ = 0, best_ = 0;
	Frame* frame_ = arena_.take<Frame>(width_ + 1);
	Domain* domain_ = arena_.take<Domain>((width_ + 1) * width_);  // width_ per depth
	u8* touch_ = arena_.take<u8>((width_ + 1) * width_);
	int* image_ = arena_.take<int>(l_.atoms, -1);
	int* mate_ = arena_.take<int>(l_.n, -1);
	i32* const best_image_ = p_.images;  // the incumbent
	i32* const best_bond_ = p_.images + p_.left.atoms;
	i32* const best_mate_ = kLine ? best_bond_ : best_image_;
	double *gain_l_ = arena_.take<double>(l_.n), *gain_r_ = arena_.take<double>(r_.n);
	Domain used_;
	S* twin_ = arena_.take<S>(l_.n);
	u8* perm_ = arena_.take<u8>(kGenerators * r_.n);  // right vertex images
	S* flip_ = arena_.take<S>(kGenerators);  // bonds a generator turns round
	u64* fixing_ = arena_.take<u64>(r_.atoms);  // generators fixing an atom
	int generators_ = 0;
	Outcome out_;

	// Kinds linked by a chain of compatible kinds share a closed class.
	KindMap close_kinds() const {
		int present = 0;
		for (const GraphView* g : {&p_.left, &p_.right})
			for (int e = 0; e < g->bonds; ++e) present |= 1 << g->bond[e].kind;
		KindMap closure;
		for (int k = 0; k < kKinds; ++k) {
			int members = 1 << k;
			for (int step = 0; step < 2 * kKinds; ++step)
				if (members >> step % kKinds & 1) members |= p_.compatible[step % kKinds] & present;
			closure[k] = std::countr_zero(unsigned(members));
		}
		return closure;
	}

	Side make_side(const GraphView& g) {
		int n = p_.vertices(g);
		Side s{g, n, arena_.take<int>(g.atoms + 2), arena_.take<Arc>(2 * g.bonds), arena_.take<S>(n),
					 arena_.take<S>(g.atoms), arena_.take<u32>(g.atoms * kRounds)};
		for (int e = 0; e < g.bonds; ++e) ++s.start[g.bond[e].a + 2], ++s.start[g.bond[e].b + 2];
		for (int x = 2; x < g.atoms + 2; ++x) s.start[x] += s.start[x - 1];
		for (int e = 0; e < g.bonds; ++e) {
			const Bond& b = g.bond[e];
			for (auto [x, y] : {std::pair{b.a, b.b}, std::pair{b.b, b.a}}) {
				s.arc[s.start[x + 1]++] = {y, e};
				if (!kLine) s.adj[x].set(y);
				if (kLine || b.kind >= 4) s.at[x].set(kLine ? e : y);
			}
		}
		for (int e = 0; kLine && e < n; ++e) {
			s.adj[e] = s.at[g.bond[e].a] | s.at[g.bond[e].b];
			s.adj[e].reset(e);
		}
		for (int k = 0; k < g.rings; ++k) s.in_ring = s.in_ring | s.cycle(k);
		for (int round = 0; round < kRounds; ++round)
			for (int x = 0; x < g.atoms; ++x) {
				u32 h = mix(g.atom[x].label + 1);
				for (const Arc& a : s.arcs(x))
					if (round) h += mix(s.hue[a.atom * kRounds + round - 1] + closure_[g.bond[a.bond].kind]);
				s.hue[x * kRounds + round] = mix(h);
			}
		return s;
	}

	static int same_hue(const Side& s, int x, const Side& t, int y) {
		int rounds = 0;
		for (int i = 0; i < kRounds; ++i) rounds += s.hue[x * kRounds + i] == t.hue[y * kRounds + i];
		return rounds;
	}

	// Interchangeable leaves away from any handedness.
	void find_twins() {
		auto plain_leaf = [&](int x) { return l_.arcs(x).size() == 1 && !l_.atom[x].tag; };
		for (int c = 0; c < l_.atoms; ++c)
			for (auto [x, e] : l_.arcs(c))
				for (auto [y, f] : l_.arcs(c))
					if (x != y && !l_.atom[c].tag && plain_leaf(x) && plain_leaf(y) &&
							l_.atom[x].label == l_.atom[y].label && l_.bond[e].kind == l_.bond[f].kind)
						twin_[kLine ? e : x].set(kLine ? f : y);
	}

	// Extends a -> b over the neighbourhoods, then certifies labels, bond kinds and handedness.
	bool extend(int a, int b, int* perm) const {
		int n = r_.atoms, size = 0, *inverse = perm + n, *queue = inverse + n;
		std::fill_n(perm, 2 * n, -1);
		auto assign = [&](int x, int y) { perm[x] = y, inverse[y] = x, queue[size++] = x; };
		assign(a, b);
		for (int head = 0; head < size; ++head)
			for (auto [w, bond] : r_.arcs(queue[head])) {
				if (perm[w] >= 0) continue;
				int pick = -1, merit = -1;
				for (auto [z, other] : r_.arcs(perm[queue[head]])) {
					int m = z == w ? 2 : perm[z] == w;
					bool fits = inverse[z] < 0 && m > merit && same_hue(r_, w, r_, z) == kRounds;
					for (const Arc& next : r_.arcs(w))
						fits = fits && (perm[next.atom] < 0 || r_.bond_between(perm[next.atom], z) >= 0);
					if (fits) pick = z, merit = m;
				}
				if (pick < 0) return false;
				assign(w, pick);
			}
		for (int x = 0; x < n; ++x)
			if (perm[x] < 0) perm[x] = inverse[x] < 0 ? x : inverse[x];
		for (int x = 0; x < n; ++x) {
			const Atom &from = r_.atom[x], &to = r_.atom[perm[x]];
			auto image = [&](int y) { return y < 0 ? y : perm[y]; };
			if (from.label != to.label || (from.tag && !parity_agrees(from, to, image))) return false;
		}
		for (int e = 0; e < r_.bonds; ++e) {
			auto [a, b, kind] = r_.bond[e];
			int f = r_.bond_between(perm[a], perm[b]);
			if (f < 0 || r_.bond[f].kind != kind) return false;
		}
		return true;
	}

	void find_generators(int* perm) {
		int n = r_.atoms;
		for (int pair = 0; pair < n * n && generators_ < kGenerators; ++pair) {
			int a = pair / n, b = pair % n;
			if (a >= b || same_hue(r_, a, r_, b) < kRounds || !extend(a, b, perm)) continue;
			for (int v = 0; v < r_.n; ++v) {
				int image = kLine ? 0 : perm[v];
				if constexpr (kLine) {
					const Bond& e = r_.bond[v];
					image = r_.bond_between(perm[e.a], perm[e.b]);
					if (r_.bond[image].a != perm[e.a]) flip_[generators_].set(v);
				}
				perm_[generators_ * r_.n + v] = u8(image);
			}
			for (int x = 0; x < n; ++x) fixing_[x] |= u64{perm[x] == x} << generators_;
			++generators_;
		}
	}

	Frame& fresh_frame(int depth, u64 generators) {
		return frame_[depth] = Frame{domain_ + depth * width_, touch_ + depth * width_, generators};
	}

	void open_root() {
		Frame& f = fresh_frame(0, generators_ == 64 ? ~0ull : (1ull << generators_) - 1);
		auto key = [&](const Side& s, int v) {
			if (!kLine) return std::array{s.atom[v].label, 0, 0};
			const Bond& e = s.bond[v];
			auto [low, high] = std::minmax(s.atom[e.a].label, s.atom[e.b].label);
			return std::array{low, high, closure_[e.kind]};
		};
		S seen;
		for (int u = 0; u < l_.n; ++u) {
			Domain d;
			for (int w = 0; w < l_.n; ++w)
				if (key(l_, w) == key(l_, u)) d.left.set(w);
			for (int v = 0; v < r_.n; ++v)
				if (key(r_, v) == key(l_, u)) d.right.set(v);
			f.emit({d.left - seen, d.right}, 0);
			seen = seen | d.left;
		}
	}

	static S grow(const S* adj, S seed, const S& all) {
		for (S todo = seed; todo.any();) {
			S fresh = (adj[todo.pop()] & all) - seed;
			seed = seed | fresh, todo = todo | fresh;
		}
		return seed;
	}

	// Left ring t can still be mapped onto a right ring using live vertices only.
	bool viable(const S& t, const Domain& live) const {
		if ((t - live.left).any()) return false;
		S image;
		for (int u : t & used_.left) image.set(mate_[u]);
		for (int k = 0; k < r_.rings; ++k) {
			S r = r_.cycle(k);
			if ((r & used_.right) == image && !(r - live.right).any() && r.count() == t.count())
				return true;
		}
		return false;
	}

	// Members of `todo` that are (kLine) or have a ring bond outside all viable rings.
	S unclosed(S todo, const Domain& live) const {
		S open;
		for (todo = todo & l_.in_ring; todo.any();) {
			int u = todo.pop();
			S owed = l_.at[kLine ? 0 : u] & used_.left;
			if (kLine) owed = S{}, owed.set(u);
			for (int i = 0; i < l_.rings && owed.any(); ++i) {
				S t = l_.cycle(q_.ring_order == RingOrder::Ascending ? i : l_.rings - 1 - i);
				if (!t.test(u) || !(t & owed).any() || !viable(t, live)) continue;
				owed = owed - t;
				if (kLine) todo = todo - t;
			}
			if (owed.any()) open.set(u);
		}
		return open;
	}

	// Drops bonds that no complete ring can hold; false when a mapped one is affected.
	bool close_rings(Frame& f) const {
		for (;;) {
			Domain live = f.live(0) | used_;
			S open = unclosed(kLine ? live.left : used_.left, live);
			if ((open & used_.left).any()) return false;
			if (!open.any()) return true;
			f.restrict_to({live.left - open, live.right});
		}
	}

	int score(int vertices, int atoms) const {
		return vertices * kScale + (p_.objective == Objective::BondsThenAtoms ? atoms : 0);
	}

	int atom_bound(const Frame& f) const {
		int fresh = connected_ && depth_ == 0 && f.count > 0;
		for (int i = 0; i < f.count; ++i)
			fresh += std::min(2 - f.touch[i], connected_ ? 1 : 2) * f.d[i].gain();
		return std::min({atoms_ + fresh, l_.atoms, r_.atoms});
	}

	// Picks the next branching vertex; false when the node is closed.
	bool open(Frame& f) {
		if (closing_ && !close_rings(f)) return false;
		if (connected_ && depth_ > 0) {  // keep what live vertices link to the mapped part
			Domain all = f.live(0), near = f.live(1);
			f.restrict_to({grow(l_.adj, near.left, all.left), grow(r_.adj, near.right, all.right)});
		}
		++out_.sweeps;
		bool fresh = std::exchange(f.bound, depth_ + sweep_(f.d, f.count)) < 0;
		if (fresh && depth_ > 0) {
			const Frame& up = frame_[depth_ - 1];
			for (double* reward : {gain_l_ + up.left, gain_r_ + mate_[up.left]})
				*reward = *reward * q_.decay_permille / 1000 + up.bound - f.bound;
		}
		if (score(f.bound, atom_bound(f)) <= best_) return false;
		int pick = -1;
		u64 least = ~0ull;
		for (int i = 0; i < f.count; ++i) {
			if (connected_ && depth_ > 0 && !f.touch[i]) continue;
			u64 a = f.d[i].left.count(), b = f.d[i].right.count();
			u64 cost = q_.strategy == Strategy::MinMax ? std::max(a, b) : a;
			if (q_.strategy == Strategy::MinProduct) cost = a * b;
			cost = cost * 4 - f.touch[i] + (f.touch[i] ? 0 : 1 << 20);  // grow the mapped part first
			if (cost < least) least = cost, pick = i;
		}
		if (pick < 0) return false;
		double top = -1;
		for (int u : f.d[pick].left) {
			double rank = l_.adj[u].count() + (q_.policy == Policy::RrSplit ? 0 : 16 * gain_l_[u]);
			if (rank > top) top = rank, f.left = u;
		}
		list_candidates(f, f.d[pick].right);
		return true;
	}

	bool matches(int k, int other) const { return p_.compatible[k] >> other & 1; }

	void list_candidates(Frame& f, S right) const {
		if constexpr (kLine) {
			const Bond& e = l_.bond[f.left];
			auto fits = [&](int x, int y) {
				return image_[x] < 0 ? l_.atom[x].label == r_.atom[y].label : image_[x] == y;
			};
			for (int v : right) {
				const Bond& h = r_.bond[v];
				if (!matches(e.kind, h.kind)) continue;
				if (fits(e.a, h.a) && fits(e.b, h.b)) f.pending[0].set(v);
				if (fits(e.a, h.b) && fits(e.b, h.a)) f.pending[1].set(v);
			}
		} else {
			for (auto [x, bond] : l_.arcs(f.left)) {
				if (image_[x] < 0) continue;
				S match;
				for (auto [y, other] : r_.arcs(image_[x]))
					if (matches(l_.bond[bond].kind, r_.bond[other].kind)) match.set(y);
				right = right & match;
			}
			f.pending[0] = right;
		}
	}

	// Takes the best candidate and drops its orbit under the current stabilizer.
	int next_candidate(Frame& f, int& flip) {
		double top = -1;
		int pick = -1;
		for (int way : {0, 1})
			for (int v : f.pending[way]) {
				double rank = q_.policy == Policy::RrSplit ? 0 : gain_r_[v] / 64;
				if constexpr (kLine) {
					const Bond &e = l_.bond[f.left], &h = r_.bond[v];
					rank += same_hue(l_, e.a, r_, way ? h.b : h.a) + same_hue(l_, e.b, r_, way ? h.a : h.b);
				} else {
					rank += same_hue(l_, f.left, r_, v);
				}
				if (q_.policy == Policy::DalPr && best_mate_[f.left] == v) rank += kScale;
				if (rank > top) top = rank, pick = v, flip = way;
			}
		if (pick < 0) return -1;
		S seen[2]{};
		seen[flip].set(pick);
		S todo[2]{seen[0], seen[1]};
		while (depth_ < q_.orbit_depth && (todo[0].any() || todo[1].any())) {
			int way = !todo[0].any(), v = todo[way].pop();
			for (u64 rest = f.generators; rest; rest &= rest - 1) {
				int g = std::countr_zero(rest), w = perm_[g * r_.n + v];
				int turned = way ^ int(flip_[g].test(v));
				if (!seen[turned].test(w)) todo[turned].set(w);
				seen[turned].set(w);
			}
		}
		--out_.orbit_prunes;
		for (int way : {0, 1}) {
			out_.orbit_prunes += (f.pending[way] & seen[way]).count();
			f.pending[way] = f.pending[way] - seen[way];
		}
		return pick;
	}

	bool parity_holds(int x) const {
		const Atom& a = l_.atom[x];
		return a.tag == 0 || parity_agrees(a, r_.atom[image_[x]], [&](int y) {
			bool known = y >= 0 && (!kLine || used_.left.test(l_.bond_between(x, y)));
			return known && image_[y] >= 0 ? image_[y] : -2;
		});
	}

	// Maps the branching vertex to v; false, without a change, if that inverts a stereocentre.
	bool push(int v, int flip) {
		const Frame& f = frame_[depth_];
		Frame& c = fresh_frame(depth_ + 1, f.generators);
		int u = f.left;
		Domain cut[kKinds];
		int cuts = 0, added = 0;
		auto map = [&](int x, int y) {
			image_[x] = y;
			c.added[added++] = x;
			c.generators &= fixing_[y];
			++atoms_;
		};
		bool sound;
		mate_[u] = v;
		used_.left.set(u), used_.right.set(v);
		if constexpr (kLine) {
			const Bond &e = l_.bond[u], &h = r_.bond[v];
			for (auto [x, y] : {std::pair{e.a, flip ? h.b : h.a}, std::pair{e.b, flip ? h.a : h.b}})
				if (image_[x] < 0) {
					map(x, y);
					cut[cuts++] = {l_.at[x], r_.at[y]};
				}
			sound = parity_holds(e.a) && parity_holds(e.b);
		} else {
			map(u, v);
			cuts = kKinds;
			for (const Arc& a : l_.arcs(u)) cut[closure_[l_.bond[a.bond].kind]].left.set(a.atom);
			for (const Arc& a : r_.arcs(v)) cut[closure_[r_.bond[a.bond].kind]].right.set(a.atom);
			sound = parity_holds(u);
			for (int x : l_.adj[u] & used_.left) sound = sound && parity_holds(x);
		}
		++depth_;
		if (!sound) return pop(), false;
		for (int i = 0; i < f.count; ++i) {
			Domain d = f.d[i] - used_, far = d;
			for (int k = 0; k < cuts; ++k) {
				c.emit(d & cut[k], std::min(f.touch[i] + 1, 2));
				far = far - cut[k];
			}
			c.emit(far, f.touch[i]);
		}
		int size = score(depth_, atoms_);
		if (size > best_ && !(closing_ && unclosed(used_.left, used_).any())) {
			best_ = size;
			out_.bonds = kLine ? depth_ : 0;
			out_.atoms = atoms_;
			std::copy_n(image_, l_.atoms, best_image_);
			for (int w = 0; kLine && w < l_.n; ++w) best_mate_[w] = used_.left.test(w) ? mate_[w] : -1;
		}
		return true;
	}

	void pop() {
		for (int x : frame_[depth_--].added)
			if (x >= 0) image_[x] = -1, --atoms_;
		int u = frame_[depth_].left;
		used_.left.reset(u), used_.right.reset(mate_[u]);
	}

	// Leaves the branching vertex and its remaining twins unmatched.
	void discard(Frame& f) {
		Domain live = f.live(0);
		S gone = depth_ < q_.orbit_depth ? twin_[f.left] & live.left : S{};
		out_.orbit_prunes += gone.count();
		gone.set(f.left);
		f.restrict_to({live.left - gone, live.right});
	}

 public:
	Search(const Problem& p, const Params& q, Sweep<S> sweep, int n)
			: p_(p), q_(q), arena_(arena_limit(n, p.left.size() + p.right.size())), sweep_(sweep) {
		if (q.orbit_depth == 0) return;
		find_twins();
		find_generators(arena_.take<int>(3 * r_.atoms));
	}

	Outcome solve() {
		if (p_.objective == Objective::BondsThenAtoms)  // a single atom is the fallback optimum
			for (int x = 0; x < l_.atoms; ++x)
				for (int y = 0; y < r_.atoms && best_ == 0; ++y)
					if (l_.atom[x].label == r_.atom[y].label)
						best_ = out_.atoms = 1, best_image_[x] = y;
		i64 slice = q_.policy == Policy::RrSplit ? q_.node_budget : q_.restart_threshold, limit = slice;
		out_.status = Status::BudgetExhausted;
		open_root();
		while (out_.nodes < q_.node_budget) {
			if (out_.nodes == limit) {  // restart, keeping the rewards
				while (depth_ > 0) pop();
				open_root();
				limit += slice *= 2;
			}
			++out_.nodes;
			if (!open(frame_[depth_])) {
				if (depth_ == 0) { out_.status = Status::Optimal; break; }
				pop();
			}
			for (int v = 0, flip = 0; v >= 0;) {  // enter a child or drop the vertex
				Frame& f = frame_[depth_];
				v = next_candidate(f, flip);
				if (v < 0) discard(f);
				else if (push(v, flip)) break;
			}
		}
		for (int e = 0; !kLine && e < l_.bonds; ++e) {
			int x = best_image_[l_.bond[e].a], y = best_image_[l_.bond[e].b];
			best_bond_[e] = x < 0 || y < 0 ? -1 : r_.bond_between(x, y);
			out_.bonds += best_bond_[e] >= 0;
		}
		out_.peak_arena_bytes = arena_.used();
		return out_;
	}
};

template <class S>
Outcome solve_in(const Problem& p, const Params& q, int n) {
	auto sweep = select_sweep<S>(q.lane_bits, q.unroll);
	if (!sweep) return {Status::UnsupportedIsa};
	if (p.line()) return Search<S, true>(p, q, sweep, n).solve();
	return Search<S, false>(p, q, sweep, n).solve();
}

Outcome solve_pair(const Problem& p, const Params& q) {
	std::fill_n(p.images, p.left.size(), -1);
	int n = std::max(p.vertices(p.left), p.vertices(p.right));
	if (n > kMaxVertices || (n > 64 && q.layout == Layout::Narrow)) return {Status::UnsupportedSize};
	bool wide = n > 64 || q.layout == Layout::Wide;
	return wide ? solve_in<BitSet<2>>(p, q, n) : solve_in<BitSet<1>>(p, q, n);
}

}

void molmcs_solve(const i32* words, Outcome* outcomes, i32* images) {
	Reader in{words};
	const Params& q = *in.take<Params>(1);
	std::vector<Problem> problems(in.number());
	for (Problem& p : problems) {
		p = in.problem();
		p.images = std::exchange(images, images + p.left.size());
	}
	std::atomic<std::size_t> next{0};
	auto work = [&] {
		for (std::size_t i; (i = next++) < problems.size();) outcomes[i] = solve_pair(problems[i], q);
	};
	std::vector<std::jthread> helpers;  // joined on return
	for (int i = 1; i < q.threads; ++i) helpers.emplace_back(work);
	work();
}

int molmcs_isa_state(int lane_bits) { return isa_state(lane_bits); }

int molmcs_sweep(const u64* words, int count, int set_words, int lane_bits, int unroll) {
	return (set_words == 1 ? sweep_words<1> : sweep_words<2>)(words, count, lane_bits, unroll);
}

}

#if defined(MOLMCS_DRIVER)
// Sanitized driver: `driver clean|heap_write|shift < workload`.
#include <iostream>
#include <string_view>

using namespace molmcs;

int planted(std::size_t size, bool shift) {
	std::vector<int> cells(size);
	int* volatile base = cells.data();
	volatile std::size_t amount = 31 + size;
	return shift ? 1 << amount : base[size] = 1;
}

int main(int argc, char** argv) {
	std::vector<char> bytes{std::istreambuf_iterator<char>(std::cin), {}};
	std::vector<int> words(bytes.size() / 4), images(words.size());
	if (argc != 2 || words.size() <= sizeof(Params) / 4) return 64;
	std::string_view mode = argv[1];
	std::memcpy(words.data(), bytes.data(), words.size() * 4);
	if (mode != "clean") return planted(words.size(), mode == "shift");
	for (int i = 0; i < 35 * 24; ++i) {  // every path, set width and unroll at -1 to 33 bidomains
		int count = i / 24 - 1, width = 1 + i % 2;
		std::vector<u64> masks(std::max(count, 0) * 2 * width, ~0ull);
		int bound = molmcs_sweep(masks.data(), count, width, 64 << i / 2 % 4, 1 << i / 8 % 3);
		if (bound != -1 && bound != 64 * width * count) return 65;
	}
	std::vector<Outcome> rows(words[sizeof(Params) / 4]);
	molmcs_solve(words.data(), rows.data(), images.data());
	for (auto& r : rows) std::cout << int(r.status) << ' ' << r.bonds << ' ' << r.atoms << '\n';
}
#endif
