#pragma once
#include <cstdint>

extern "C" {

enum MolMcsAtomCompare : int32_t { ATOM_COMPARE_ELEMENTS, ATOM_COMPARE_ANY, ATOM_COMPARE_ISOTOPES, ATOM_COMPARE_ANY_HEAVY };
enum MolMcsBondCompare : int32_t {
  BOND_COMPARE_ORDER_RDKIT, BOND_COMPARE_ORDER_EXACT, BOND_COMPARE_ANY, BOND_COMPARE_ORDER_COMPAT
};
enum MolMcsObjective : int32_t { OBJ_FMCS_CONNECTED, OBJ_MCES_DISCONNECTED, OBJ_MCES_CONNECTED };

struct MolGraphC {
  int32_t num_atoms, num_bonds;
  const int32_t *atom_element, *atom_valence, *atom_isotope;
  const uint8_t *atom_in_ring, *atom_aromatic;
  const int32_t *bond_u, *bond_v, *bond_order;  // 12 = aromatic
  const uint8_t* bond_in_ring;
};

struct MolMcsConfigC {
  int32_t atom_compare, bond_compare, objective;
  uint8_t ring_matches_ring_only, complete_rings_only, match_valences, pad0;
  int64_t timeout_ns;  // 0 = none
};

struct MolMcsResultC {
  int32_t num_bonds, num_atoms;
  uint8_t timed_out, pad[3];
  uint64_t nodes_visited;
  int64_t elapsed_ns;
  int32_t *out_atom_left, *out_atom_right, *out_bond_left, *out_bond_right;  // room for the smaller molecule
};

// 0, or -1 null pointer, -2 size, -3 field out of range, -4 refused graph or internal failure.
int32_t molmcs_solve_pair(const MolGraphC* left, const MolGraphC* right, const MolMcsConfigC* cfg, MolMcsResultC* out);
int32_t molmcs_solve_batch(int32_t num_pairs, const MolGraphC* lefts, const MolGraphC* rights,
                           const MolMcsConfigC* cfg, MolMcsResultC* outs, int32_t num_threads);
const char* molmcs_engine_name(void);

}
