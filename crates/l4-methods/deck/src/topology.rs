//! Canonical VTK/CGNS node permutation tables between NASTRAN, Abaqus, and `fem_ir::CellType`.
//!
//! Reference ordering is defined by `fem_ir::mesh::CellType::reference_node_coords()`:
//! - `Hex20` VTK: corners `[0..8]`, bottom midsides `[8..12]`, TOP midsides `[12..16]`, VERTICAL midsides `[16..20]`.
//! - `CHEXA` (20-node NASTRAN): corners `[0..8]`, bottom midsides `[8..12]`, VERTICAL midsides `[12..16]`, TOP midsides `[16..20]`.
//! - `C3D20` (20-node Abaqus): corners `[0..8]`, bottom midsides `[8..12]`, TOP midsides `[12..16]`, VERTICAL midsides `[16..20]`.

use fem_ir::{CellType, NodeId};

const IDENTITY_2: [usize; 2] = [0, 1];
const IDENTITY_3: [usize; 3] = [0, 1, 2];
const IDENTITY_4: [usize; 4] = [0, 1, 2, 3];
const IDENTITY_5: [usize; 5] = [0, 1, 2, 3, 4];
const IDENTITY_6: [usize; 6] = [0, 1, 2, 3, 4, 5];
const IDENTITY_8: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
const IDENTITY_10: [usize; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const IDENTITY_15: [usize; 15] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
const IDENTITY_20: [usize; 20] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
];

/// Permutation `vtk[i] = nastran[NASTRAN_TO_VTK_WEDGE15[i]]`.
///
/// Swaps NASTRAN `CPENTA` vertical midside nodes (`9..12`, G10..G12) and top midside nodes
/// (`12..15`, G13..G15) to match canonical VTK `Wedge15` ordering. This permutation is an involution.
pub const NASTRAN_TO_VTK_WEDGE15: [usize; 15] = [
    0, 1, 2, 3, 4, 5, // corners
    6, 7, 8, // bottom triangle midsides (0-1), (1-2), (2-0)
    12, 13, 14, // top triangle midsides (3-4), (4-5), (5-3) <- NASTRAN G13..G15
    9, 10, 11, // vertical edge midsides (0-3), (1-4), (2-5) <- NASTRAN G10..G12
];

/// Inverse permutation `nastran[i] = vtk[VTK_TO_NASTRAN_WEDGE15[i]]`.
pub const VTK_TO_NASTRAN_WEDGE15: [usize; 15] = NASTRAN_TO_VTK_WEDGE15;

/// Permutation `vtk[i] = nastran[NASTRAN_TO_VTK_HEX20[i]]`.
///
/// Swaps NASTRAN's vertical midside nodes (`12..16`) and top midside nodes (`16..20`)
/// to match VTK's `Hex20` ordering. This permutation is an involution.
pub const NASTRAN_TO_VTK_HEX20: [usize; 20] = [
    0, 1, 2, 3, 4, 5, 6, 7, // corners
    8, 9, 10, 11, // bottom edges: (0-1), (1-2), (2-3), (3-0)
    16, 17, 18, 19, // top edges: (4-5), (5-6), (6-7), (7-4) <- NASTRAN G17..G20
    12, 13, 14, 15, // vertical edges: (0-4), (1-5), (2-6), (3-7) <- NASTRAN G13..G16
];

/// Inverse permutation `nastran[i] = vtk[VTK_TO_NASTRAN_HEX20[i]]`.
pub const VTK_TO_NASTRAN_HEX20: [usize; 20] = NASTRAN_TO_VTK_HEX20;

/// Returns permutation `perm` such that `vtk_nodes[i] = nastran_nodes[perm[i]]`.
pub fn nastran_to_vtk_perm(cell_type: CellType) -> &'static [usize] {
    match cell_type {
        CellType::Line2 => &IDENTITY_2,
        CellType::Tri3 => &IDENTITY_3,
        CellType::Tri6 | CellType::Wedge6 => &IDENTITY_6,
        CellType::Quad4 | CellType::Tet4 => &IDENTITY_4,
        CellType::Pyramid5 => &IDENTITY_5,
        CellType::Quad8 | CellType::Hex8 => &IDENTITY_8,
        CellType::Tet10 => &IDENTITY_10,
        CellType::Wedge15 => &NASTRAN_TO_VTK_WEDGE15,
        CellType::Hex20 => &NASTRAN_TO_VTK_HEX20,
    }
}

/// Returns permutation `perm` such that `nastran_nodes[i] = vtk_nodes[perm[i]]`.
pub fn vtk_to_nastran_perm(cell_type: CellType) -> &'static [usize] {
    match cell_type {
        CellType::Line2 => &IDENTITY_2,
        CellType::Tri3 => &IDENTITY_3,
        CellType::Tri6 | CellType::Wedge6 => &IDENTITY_6,
        CellType::Quad4 | CellType::Tet4 => &IDENTITY_4,
        CellType::Pyramid5 => &IDENTITY_5,
        CellType::Quad8 | CellType::Hex8 => &IDENTITY_8,
        CellType::Tet10 => &IDENTITY_10,
        CellType::Wedge15 => &VTK_TO_NASTRAN_WEDGE15,
        CellType::Hex20 => &VTK_TO_NASTRAN_HEX20,
    }
}

/// Returns permutation `perm` such that `vtk_nodes[i] = abaqus_nodes[perm[i]]`.
///
/// For all supported element types, Abaqus node ordering matches VTK directly.
pub fn abaqus_to_vtk_perm(cell_type: CellType) -> &'static [usize] {
    match cell_type {
        CellType::Line2 => &IDENTITY_2,
        CellType::Tri3 => &IDENTITY_3,
        CellType::Tri6 | CellType::Wedge6 => &IDENTITY_6,
        CellType::Quad4 | CellType::Tet4 => &IDENTITY_4,
        CellType::Pyramid5 => &IDENTITY_5,
        CellType::Quad8 | CellType::Hex8 => &IDENTITY_8,
        CellType::Tet10 => &IDENTITY_10,
        CellType::Wedge15 => &IDENTITY_15,
        CellType::Hex20 => &IDENTITY_20,
    }
}

/// Returns permutation `perm` such that `abaqus_nodes[i] = vtk_nodes[perm[i]]`.
pub fn vtk_to_abaqus_perm(cell_type: CellType) -> &'static [usize] {
    abaqus_to_vtk_perm(cell_type)
}

/// Permutes a node slice according to `out[i] = nodes[perm[i]]`.
pub fn apply_permutation(nodes: &[NodeId], perm: &[usize]) -> Vec<NodeId> {
    debug_assert_eq!(nodes.len(), perm.len());
    perm.iter().map(|&idx| nodes[idx]).collect()
}

/// Permutes an external ID slice according to `out[i] = ids[perm[i]]`.
pub fn apply_permutation_i64(ids: &[i64], perm: &[usize]) -> Vec<i64> {
    debug_assert_eq!(ids.len(), perm.len());
    perm.iter().map(|&idx| ids[idx]).collect()
}
