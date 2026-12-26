//! Lightweight structured and patch mesh generators for M1+ tests with zero dependency
//! on external card converters (`crates/deck`).

use std::collections::BTreeMap;

use kernel::telemetry::KernelResult;

use crate::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use crate::variational::mesh::{
    CellType, ElemId, ElementBlock, ExternalIdMap, FrameId, GroupId, LocalFrame, MeshIR, NodeId,
    PhysicalGroup, PropertyId,
};

/// Generates a structured 2D `Quad4` grid on `[0, lx] x [0, ly]` with `nx * ny` elements
/// in canonical counter-clockwise VTK ordering `[n00, n10, n11, n01]`.
pub fn generate_quad4_grid(
    lx: f64,
    ly: f64,
    nx: usize,
    ny: usize,
    property_id: PropertyId,
) -> KernelResult<MeshIR> {
    if lx <= 0.0 || ly <= 0.0 || !lx.is_finite() || !ly.is_finite() || nx == 0 || ny == 0 {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidTopology,
            "Quad4 grid requires finite lx > 0, ly > 0, nx >= 1, ny >= 1",
        ));
    }

    let n_nodes_x = nx + 1;
    let n_nodes_y = ny + 1;
    let mut coords = Vec::with_capacity(n_nodes_x * n_nodes_y);

    let mut left_nodes = Vec::new();
    let mut right_nodes = Vec::new();
    let mut bottom_nodes = Vec::new();
    let mut top_nodes = Vec::new();
    let mut boundary_nodes = Vec::new();
    let mut interior_nodes = Vec::new();

    for j in 0..n_nodes_y {
        let y = ly * (j as f64) / (ny as f64);
        for i in 0..n_nodes_x {
            let x = lx * (i as f64) / (nx as f64);
            let nid = NodeId(coords.len());
            coords.push([x, y, 0.0]);
            if i == 0 {
                left_nodes.push(nid);
            }
            if i == nx {
                right_nodes.push(nid);
            }
            if j == 0 {
                bottom_nodes.push(nid);
            }
            if j == ny {
                top_nodes.push(nid);
            }
            if i == 0 || i == nx || j == 0 || j == ny {
                boundary_nodes.push(nid);
            } else {
                interior_nodes.push(nid);
            }
        }
    }

    let mut block = ElementBlock::new(CellType::Quad4, property_id);
    let mut all_elems = Vec::with_capacity(nx * ny);
    let mut eid = 0usize;
    for j in 0..ny {
        for i in 0..nx {
            let n00 = NodeId(j * n_nodes_x + i);
            let n10 = NodeId(j * n_nodes_x + (i + 1));
            let n11 = NodeId((j + 1) * n_nodes_x + (i + 1));
            let n01 = NodeId((j + 1) * n_nodes_x + i);
            let elem = ElemId(eid);
            block.push_element(elem, &[n00, n10, n11, n01])?;
            all_elems.push(elem);
            eid += 1;
        }
    }

    let groups = vec![
        PhysicalGroup {
            id: GroupId(1),
            name: "left".to_string(),
            aliases: vec![],
            nodes: left_nodes,
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(2),
            name: "right".to_string(),
            aliases: vec![],
            nodes: right_nodes,
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(3),
            name: "bottom".to_string(),
            aliases: vec![],
            nodes: bottom_nodes,
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(4),
            name: "top".to_string(),
            aliases: vec![],
            nodes: top_nodes,
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(5),
            name: "bottom_left".to_string(),
            aliases: vec![],
            nodes: vec![NodeId(0)],
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(6),
            name: "boundary".to_string(),
            aliases: vec![],
            nodes: boundary_nodes,
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(7),
            name: "interior".to_string(),
            aliases: vec![],
            nodes: interior_nodes,
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(8),
            name: "all_elements".to_string(),
            aliases: vec![],
            nodes: vec![],
            elements: all_elems,
        },
    ];

    let mut frames = BTreeMap::new();
    frames.insert(FrameId(0), LocalFrame::global());

    let external_ids = ExternalIdMap::one_based(coords.len(), block.num_elems());
    let mesh = MeshIR {
        coords,
        blocks: vec![block],
        groups,
        frames,
        node_frames: BTreeMap::new(),
        external_ids,
        units_tag: None,
    };
    mesh.validate()?;
    Ok(mesh)
}

/// Generates the §7.2 distorted `2x2` `Quad4` patch test mesh on `[0, length] x [0, length]`
/// with the interior center node shifted by `center_shift = [dx, dy]` (e.g. `[0.1*L, -0.05*L]`).
pub fn generate_distorted_quad4_patch_2x2(
    length: f64,
    center_shift: [f64; 2],
    property_id: PropertyId,
) -> KernelResult<MeshIR> {
    let mut mesh = generate_quad4_grid(length, length, 2, 2, property_id)?;
    // Center node of a 3x3 node grid is index 4 (i=1, j=1).
    let center = &mut mesh.coords[4];
    center[0] += center_shift[0];
    center[1] += center_shift[1];
    if center[0] <= 0.0 || center[0] >= length || center[1] <= 0.0 || center[1] >= length {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NegativeJacobian,
            "Center node shift moves interior node outside patch domain",
        ));
    }
    mesh.validate()?;
    Ok(mesh)
}

/// Generates a structured 3D `Hex8` grid on `[0, lx] x [0, ly] x [0, lz]` in canonical
/// VTK `Hex8` ordering `[n000, n100, n110, n010, n001, n101, n111, n011]`.
pub fn generate_hex8_grid(
    lx: f64,
    ly: f64,
    lz: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    property_id: PropertyId,
) -> KernelResult<MeshIR> {
    if lx <= 0.0
        || ly <= 0.0
        || lz <= 0.0
        || !lx.is_finite()
        || !ly.is_finite()
        || !lz.is_finite()
        || nx == 0
        || ny == 0
        || nz == 0
    {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidTopology,
            "Hex8 grid requires finite positive dimensions and >= 1 subdivisions per axis",
        ));
    }

    let n_x = nx + 1;
    let n_y = ny + 1;
    let n_z = nz + 1;
    let node_idx = |i: usize, j: usize, k: usize| NodeId((k * n_y + j) * n_x + i);

    let mut coords = Vec::with_capacity(n_x * n_y * n_z);
    let mut x_min = Vec::new();
    let mut x_max = Vec::new();
    let mut y_min = Vec::new();
    let mut y_max = Vec::new();
    let mut z_min = Vec::new();
    let mut z_max = Vec::new();

    for k in 0..n_z {
        let z = lz * (k as f64) / (nz as f64);
        for j in 0..n_y {
            let y = ly * (j as f64) / (ny as f64);
            for i in 0..n_x {
                let x = lx * (i as f64) / (nx as f64);
                let nid = NodeId(coords.len());
                coords.push([x, y, z]);
                if i == 0 {
                    x_min.push(nid);
                }
                if i == nx {
                    x_max.push(nid);
                }
                if j == 0 {
                    y_min.push(nid);
                }
                if j == ny {
                    y_max.push(nid);
                }
                if k == 0 {
                    z_min.push(nid);
                }
                if k == nz {
                    z_max.push(nid);
                }
            }
        }
    }

    let mut block = ElementBlock::new(CellType::Hex8, property_id);
    let mut eid = 0usize;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let nodes = [
                    node_idx(i, j, k),
                    node_idx(i + 1, j, k),
                    node_idx(i + 1, j + 1, k),
                    node_idx(i, j + 1, k),
                    node_idx(i, j, k + 1),
                    node_idx(i + 1, j, k + 1),
                    node_idx(i + 1, j + 1, k + 1),
                    node_idx(i, j + 1, k + 1),
                ];
                block.push_element(ElemId(eid), &nodes)?;
                eid += 1;
            }
        }
    }

    let groups = vec![
        PhysicalGroup {
            id: GroupId(1),
            name: "x_min".to_string(),
            aliases: vec![],
            nodes: x_min,
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(2),
            name: "x_max".to_string(),
            aliases: vec![],
            nodes: x_max,
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(3),
            name: "y_min".to_string(),
            aliases: vec![],
            nodes: y_min,
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(4),
            name: "y_max".to_string(),
            aliases: vec![],
            nodes: y_max,
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(5),
            name: "z_min".to_string(),
            aliases: vec![],
            nodes: z_min,
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(6),
            name: "z_max".to_string(),
            aliases: vec![],
            nodes: z_max,
            elements: vec![],
        },
    ];

    let mut frames = BTreeMap::new();
    frames.insert(FrameId(0), LocalFrame::global());
    let external_ids = ExternalIdMap::one_based(coords.len(), block.num_elems());
    let mesh = MeshIR {
        coords,
        blocks: vec![block],
        groups,
        frames,
        node_frames: BTreeMap::new(),
        external_ids,
        units_tag: None,
    };
    mesh.validate()?;
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_quad4_patch_and_hex8_grids_are_valid() {
        let patch = generate_distorted_quad4_patch_2x2(1.0, [0.1, -0.05], PropertyId(1)).unwrap();
        assert_eq!(patch.num_nodes(), 9);
        assert_eq!(patch.num_elements(), 4);
        assert_eq!(patch.coords[4], [0.6, 0.45, 0.0]);
        assert_eq!(patch.group_by_name("interior").unwrap().nodes, vec![NodeId(4)]);
        assert_eq!(patch.group_by_name("boundary").unwrap().nodes.len(), 8);

        let hex = generate_hex8_grid(2.0, 1.0, 1.0, 2, 1, 1, PropertyId(1)).unwrap();
        assert_eq!(hex.num_nodes(), 12);
        assert_eq!(hex.num_elements(), 2);
        assert_eq!(hex.blocks[0].nodes_of(0).len(), 8);
    }
}
