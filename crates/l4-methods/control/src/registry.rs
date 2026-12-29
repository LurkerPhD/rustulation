//! Named entity addressing (`EntityRegistry`) and compact low-token `ModelCatalog` (§6.2).
//!
//! Auto-ingests `$ HMNAME` and `$ ANSA_NAME` semantic labels carried by `CaseIR` entities
//! and `CaseIR.metadata`, supports dynamic alias/tag registration (e.g. `"边界条件A"`),
//! and produces concise JSON summaries with bounding boxes, counts, parameters, and
//! load resultants so external agents never have to scan raw mesh coordinates.

use std::collections::{BTreeMap, BTreeSet};

use kernel::telemetry::KernelResult;
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, DofKind, ElemId, MaterialId, MeshIR, NodeId, PropertyId,
    SectionSpec,
};
use serde::{Deserialize, Serialize};

use crate::error::{ambiguous_entity, control_error, control_error_code, entity_not_found};

/// Category of a named CAE entity managed by `EntityRegistry`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityKind {
    Material,
    Property,
    Region,
    ConstraintSet,
    LoadSet,
    Subcase,
}

impl EntityKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Material => "material",
            Self::Property => "property",
            Self::Region => "region",
            Self::ConstraintSet => "constraint_set",
            Self::LoadSet => "load_set",
            Self::Subcase => "subcase",
        }
    }
}

/// Strong-typed selector for addressing CAE entities by canonical name/alias, external ID, or internal ID.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "by", content = "value", rename_all = "snake_case")]
pub enum EntitySelector {
    Name(String),
    ExternalId(i64),
    InternalId(u64),
}

impl EntitySelector {
    pub fn name(name: impl Into<String>) -> Self {
        Self::Name(name.into())
    }

    pub fn external_id(id: i64) -> Self {
        Self::ExternalId(id)
    }

    pub fn internal_id(id: u64) -> Self {
        Self::InternalId(id)
    }

    pub fn describe(&self) -> String {
        match self {
            Self::Name(n) => format!("name/alias '{n}'"),
            Self::ExternalId(id) => format!("external_id {id}"),
            Self::InternalId(id) => format!("internal_id {id}"),
        }
    }
}

/// Unified metadata record `(internal_id, external_id, name, aliases, tags)` for a CAE entity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityRecord {
    pub kind: EntityKind,
    pub internal_id: u64,
    pub external_id: Option<i64>,
    pub name: String,
    pub aliases: Vec<String>,
    pub tags: BTreeSet<String>,
}

impl EntityRecord {
    pub fn matches_name(&self, query: &str) -> bool {
        self.name == query || self.aliases.iter().any(|a| a == query)
    }

    pub fn add_alias(&mut self, alias: String) {
        if !alias.is_empty() && alias != self.name && !self.aliases.iter().any(|a| a == &alias) {
            self.aliases.push(alias);
        }
    }
}

/// Registry mapping `(internal_id, external_id, name, aliases, tags)` for all model entities.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityRegistry {
    records: BTreeMap<(EntityKind, u64), EntityRecord>,
}

impl EntityRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds an `EntityRegistry` from a `CaseIR`, automatically ingesting `$ HMNAME` and
    /// `$ ANSA_NAME` semantic labels stored on IR entities and `CaseIR.metadata`.
    pub fn from_case(case: &CaseIR) -> Self {
        let mut reg = Self::new();

        // 1. Materials
        for (&mid, mspec) in &case.materials {
            let ext_id = case
                .mesh
                .external_ids
                .mat_int_to_ext
                .get(&mid)
                .copied()
                .or(Some(i64::from(mid.0)));
            let mut tags = BTreeSet::new();
            tags.insert(mspec.model_plugin_id.clone());
            reg.insert_record(EntityRecord {
                kind: EntityKind::Material,
                internal_id: u64::from(mid.0),
                external_id: ext_id,
                name: mspec.name.clone(),
                aliases: mspec.aliases.clone(),
                tags,
            });
        }

        // 2. Properties
        for (&pid, pspec) in &case.properties {
            let ext_id = case
                .mesh
                .external_ids
                .prop_int_to_ext
                .get(&pid)
                .copied()
                .or(Some(i64::from(pid.0)));
            let mut tags = BTreeSet::new();
            tags.insert(section_tag(&pspec.section).to_string());
            reg.insert_record(EntityRecord {
                kind: EntityKind::Property,
                internal_id: u64::from(pid.0),
                external_id: ext_id,
                name: pspec.name.clone(),
                aliases: pspec.aliases.clone(),
                tags,
            });
        }

        // 3. Regions / PhysicalGroups
        for grp in &case.mesh.groups {
            let mut tags = BTreeSet::new();
            if !grp.nodes.is_empty() {
                tags.insert("node_group".to_string());
            }
            if !grp.elements.is_empty() {
                tags.insert("element_group".to_string());
            }
            reg.insert_record(EntityRecord {
                kind: EntityKind::Region,
                internal_id: u64::from(grp.id.0),
                external_id: Some(i64::from(grp.id.0)),
                name: grp.name.clone(),
                aliases: grp.aliases.clone(),
                tags,
            });
        }

        // 4. ConstraintSets (boundary conditions / MPCs)
        for (&cid, cset) in &case.constraint_sets {
            let mut tags = BTreeSet::new();
            if cset.support_rows().next().is_some() {
                tags.insert("spc".to_string());
            }
            if cset.mpc_rows().next().is_some() {
                tags.insert("mpc".to_string());
            }
            reg.insert_record(EntityRecord {
                kind: EntityKind::ConstraintSet,
                internal_id: u64::from(cid),
                external_id: Some(i64::from(cid)),
                name: cset.name.clone(),
                aliases: Vec::new(),
                tags,
            });
        }

        // 5. LoadSets
        for (&lid, lset) in &case.load_sets {
            let mut tags = BTreeSet::new();
            if !lset.nodal_loads.is_empty() {
                tags.insert("nodal_load".to_string());
            }
            if !lset.tractions.is_empty() || !lset.varying_tractions.is_empty() {
                tags.insert("traction".to_string());
            }
            if !lset.body_forces.is_empty() {
                tags.insert("body_force".to_string());
            }
            reg.insert_record(EntityRecord {
                kind: EntityKind::LoadSet,
                internal_id: u64::from(lid),
                external_id: Some(i64::from(lid)),
                name: lset.name.clone(),
                aliases: Vec::new(),
                tags,
            });
        }

        // 6. Subcases / SequentialSteps
        match &case.analysis {
            AnalysisSequence::IndependentCases(cases) => {
                for lc in cases {
                    let mut tags = BTreeSet::new();
                    tags.insert("independent_load_case".to_string());
                    reg.insert_record(EntityRecord {
                        kind: EntityKind::Subcase,
                        internal_id: u64::from(lc.id),
                        external_id: Some(i64::from(lc.id)),
                        name: lc.name.clone(),
                        aliases: Vec::new(),
                        tags,
                    });
                }
            }
            AnalysisSequence::SequentialSteps(steps) => {
                for step in steps {
                    let mut tags = BTreeSet::new();
                    tags.insert("sequential_step".to_string());
                    reg.insert_record(EntityRecord {
                        kind: EntityKind::Subcase,
                        internal_id: u64::from(step.id),
                        external_id: Some(i64::from(step.id)),
                        name: step.name.clone(),
                        aliases: Vec::new(),
                        tags,
                    });
                }
            }
        }

        // 7. Auto-ingest `$ HMNAME` and `$ ANSA_NAME` semantic comments from CaseIR.metadata
        //    Format emitted by `crates/deck`: `semantic.<source_tag>.<entity_kind>.<external_id>`
        for (key, sem_name) in &case.metadata {
            if let Some(rest) = key.strip_prefix("semantic.") {
                let mut parts = rest.splitn(3, '.');
                let (Some(source_tag), Some(raw_kind), Some(raw_ext_id)) =
                    (parts.next(), parts.next(), parts.next())
                else {
                    continue;
                };
                let Ok(ext_id) = raw_ext_id.parse::<i64>() else {
                    continue;
                };
                let target_kinds: &[EntityKind] = match raw_kind {
                    "mat" | "mat1" | "material" => &[EntityKind::Material],
                    "comp" | "prop" | "psolid" | "pshell" | "property" => {
                        &[EntityKind::Property, EntityKind::Region]
                    }
                    "loadcol" | "load" | "force" | "pload4" => {
                        &[EntityKind::LoadSet, EntityKind::ConstraintSet]
                    }
                    "spc" | "spc1" | "mpc" => &[EntityKind::ConstraintSet],
                    _ => &[EntityKind::Region],
                };
                let tag_str = format!("source:{source_tag}");
                for &ek in target_kinds {
                    if let Some(rec) = reg.find_by_external_id_mut(ek, ext_id) {
                        rec.add_alias(sem_name.clone());
                        rec.tags.insert(tag_str.clone());
                    }
                }
            }
        }

        reg
    }

    /// Re-synchronizes registry entries from an updated `CaseIR` while preserving user-registered
    /// aliases and custom tags for still-existing entities.
    pub fn sync_from_case(&mut self, case: &CaseIR) {
        let mut fresh = Self::from_case(case);
        for (key, old_rec) in &self.records {
            if let Some(new_rec) = fresh.records.get_mut(key) {
                for alias in &old_rec.aliases {
                    new_rec.add_alias(alias.clone());
                }
                for tag in &old_rec.tags {
                    new_rec.tags.insert(tag.clone());
                }
            }
        }
        *self = fresh;
    }

    pub fn insert_record(&mut self, record: EntityRecord) {
        self.records
            .insert((record.kind, record.internal_id), record);
    }

    /// Registers a dynamic business alias (e.g. `"边界条件A"`) on an existing entity.
    pub fn register_alias(
        &mut self,
        kind: EntityKind,
        selector: &EntitySelector,
        alias: impl Into<String>,
    ) -> KernelResult<()> {
        let alias = alias.into();
        if alias.trim().is_empty() {
            return Err(control_error(
                control_error_code::INVALID_MUTATION,
                "Entity alias must not be empty or whitespace",
            ));
        }
        let target_id = self.resolve(kind, selector)?.internal_id;
        if let Some(rec) = self.records.get_mut(&(kind, target_id)) {
            rec.add_alias(alias);
        }
        Ok(())
    }

    /// Adds a searchable tag to an existing entity.
    pub fn add_tag(
        &mut self,
        kind: EntityKind,
        selector: &EntitySelector,
        tag: impl Into<String>,
    ) -> KernelResult<()> {
        let tag = tag.into();
        if tag.trim().is_empty() {
            return Err(control_error(
                control_error_code::INVALID_MUTATION,
                "Entity tag must not be empty",
            ));
        }
        let target_id = self.resolve(kind, selector)?.internal_id;
        if let Some(rec) = self.records.get_mut(&(kind, target_id)) {
            rec.tags.insert(tag);
        }
        Ok(())
    }

    /// Resolves an entity uniquely by canonical name/alias, external ID, or internal ID.
    pub fn resolve(
        &self,
        kind: EntityKind,
        selector: &EntitySelector,
    ) -> KernelResult<&EntityRecord> {
        let matches: Vec<&EntityRecord> = self
            .records
            .values()
            .filter(|r| {
                if r.kind != kind {
                    return false;
                }
                match selector {
                    EntitySelector::Name(name) => r.matches_name(name),
                    EntitySelector::ExternalId(ext) => r.external_id == Some(*ext),
                    EntitySelector::InternalId(id) => r.internal_id == *id,
                }
            })
            .collect();

        match matches.as_slice() {
            [single] => Ok(*single),
            [] => {
                let available: Vec<String> = self
                    .by_kind(kind)
                    .map(|r| {
                        if r.aliases.is_empty() {
                            format!("{} (id={})", r.name, r.internal_id)
                        } else {
                            format!(
                                "{} [aliases: {}] (id={})",
                                r.name,
                                r.aliases.join(", "),
                                r.internal_id
                            )
                        }
                    })
                    .collect();
                Err(entity_not_found(
                    kind.as_str(),
                    &selector.describe(),
                    &available,
                ))
            }
            many => {
                let names: Vec<String> = many
                    .iter()
                    .map(|r| format!("{} (internal_id={})", r.name, r.internal_id))
                    .collect();
                Err(ambiguous_entity(
                    kind.as_str(),
                    &selector.describe(),
                    &names,
                ))
            }
        }
    }

    pub fn get(&self, kind: EntityKind, internal_id: u64) -> Option<&EntityRecord> {
        self.records.get(&(kind, internal_id))
    }

    pub fn by_kind(&self, kind: EntityKind) -> impl Iterator<Item = &EntityRecord> {
        self.records.values().filter(move |r| r.kind == kind)
    }

    pub fn by_tag<'a>(&'a self, tag: &'a str) -> impl Iterator<Item = &'a EntityRecord> {
        self.records.values().filter(move |r| r.tags.contains(tag))
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    fn find_by_external_id_mut(
        &mut self,
        kind: EntityKind,
        ext_id: i64,
    ) -> Option<&mut EntityRecord> {
        self.records
            .values_mut()
            .find(|r| r.kind == kind && r.external_id == Some(ext_id))
    }
}

/// Axis-aligned 3D spatial bounding box `[min, max]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundingBox {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl BoundingBox {
    pub fn from_nodes<'a>(mesh: &MeshIR, nodes: impl IntoIterator<Item = &'a NodeId>) -> Option<Self> {
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        let mut any = false;
        for &nid in nodes {
            if let Some(&c) = mesh.coords.get(nid.0) {
                any = true;
                for k in 0..3 {
                    min[k] = min[k].min(c[k]);
                    max[k] = max[k].max(c[k]);
                }
            }
        }
        if any {
            Some(Self { min, max })
        } else {
            None
        }
    }

    pub fn from_mesh(mesh: &MeshIR) -> Option<Self> {
        if mesh.coords.is_empty() {
            return None;
        }
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for &c in &mesh.coords {
            for k in 0..3 {
                min[k] = min[k].min(c[k]);
                max[k] = max[k].max(c[k]);
            }
        }
        Some(Self { min, max })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialCatalogEntry {
    pub internal_id: u32,
    pub external_id: Option<i64>,
    pub name: String,
    pub aliases: Vec<String>,
    pub tags: BTreeSet<String>,
    pub model_plugin_id: String,
    pub params: BTreeMap<String, f64>,
    pub element_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropertyCatalogEntry {
    pub internal_id: u32,
    pub external_id: Option<i64>,
    pub name: String,
    pub aliases: Vec<String>,
    pub material_id: u32,
    pub section: SectionSpec,
    pub element_count: usize,
    pub bbox: Option<BoundingBox>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegionCatalogEntry {
    pub internal_id: u32,
    pub name: String,
    pub aliases: Vec<String>,
    pub tags: BTreeSet<String>,
    pub node_count: usize,
    pub element_count: usize,
    pub bbox: Option<BoundingBox>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundaryCatalogEntry {
    pub internal_id: u32,
    pub name: String,
    pub aliases: Vec<String>,
    pub tags: BTreeSet<String>,
    pub support_row_count: usize,
    pub mpc_row_count: usize,
    pub affected_node_count: usize,
    pub constrained_dofs: Vec<DofKind>,
    pub bbox: Option<BoundingBox>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadCatalogEntry {
    pub internal_id: u32,
    pub name: String,
    pub aliases: Vec<String>,
    pub tags: BTreeSet<String>,
    pub nodal_load_count: usize,
    pub traction_count: usize,
    pub body_force_count: usize,
    pub affected_node_count: usize,
    pub resultant_force: [f64; 3],
    pub resultant_magnitude: f64,
    pub resultant_direction: Option<[f64; 3]>,
    pub bbox: Option<BoundingBox>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubcaseCatalogEntry {
    pub id: u32,
    pub name: String,
    pub aliases: Vec<String>,
    pub kind: String,
    pub load_set_id: Option<u32>,
    pub constraint_set_id: Option<u32>,
}

/// Compact, low-token JSON model summary for external agents, optimizers, and CLI inspection (§6.2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelCatalog {
    pub model_name: String,
    pub units_tag: Option<String>,
    pub num_nodes: usize,
    pub num_elements: usize,
    pub element_counts_by_type: BTreeMap<String, usize>,
    pub global_bbox: Option<BoundingBox>,
    pub materials: Vec<MaterialCatalogEntry>,
    pub properties: Vec<PropertyCatalogEntry>,
    pub regions: Vec<RegionCatalogEntry>,
    pub boundary_conditions: Vec<BoundaryCatalogEntry>,
    pub loads: Vec<LoadCatalogEntry>,
    pub subcases: Vec<SubcaseCatalogEntry>,
}

impl ModelCatalog {
    /// Builds a compact structured `ModelCatalog` from `case` and `registry`.
    pub fn from_case(case: &CaseIR, registry: &EntityRegistry) -> Self {
        let mut element_counts_by_type: BTreeMap<String, usize> = BTreeMap::new();
        let mut prop_elem_counts: BTreeMap<PropertyId, usize> = BTreeMap::new();
        let mut prop_nodes: BTreeMap<PropertyId, BTreeSet<NodeId>> = BTreeMap::new();
        let mut elem_to_nodes: BTreeMap<ElemId, Vec<NodeId>> = BTreeMap::new();
        let mut elem_to_block: BTreeMap<ElemId, (usize, usize)> = BTreeMap::new();

        for (b_idx, block) in case.mesh.blocks.iter().enumerate() {
            *element_counts_by_type
                .entry(format!("{:?}", block.cell_type))
                .or_insert(0) += block.num_elems();
            *prop_elem_counts.entry(block.property_id).or_insert(0) += block.num_elems();
            let pset = prop_nodes.entry(block.property_id).or_default();
            for (local_idx, &eid) in block.elem_ids.iter().enumerate() {
                let nodes = block.nodes_of(local_idx);
                for &nid in nodes {
                    pset.insert(nid);
                }
                elem_to_nodes.insert(eid, nodes.to_vec());
                elem_to_block.insert(eid, (b_idx, local_idx));
            }
        }

        let mut mat_elem_counts: BTreeMap<MaterialId, usize> = BTreeMap::new();
        for (&pid, pspec) in &case.properties {
            let cnt = prop_elem_counts.get(&pid).copied().unwrap_or(0);
            *mat_elem_counts.entry(pspec.material_id).or_insert(0) += cnt;
        }

        let materials: Vec<MaterialCatalogEntry> = case
            .materials
            .iter()
            .map(|(&mid, mspec)| {
                let rec = registry.get(EntityKind::Material, u64::from(mid.0));
                MaterialCatalogEntry {
                    internal_id: mid.0,
                    external_id: rec.and_then(|r| r.external_id),
                    name: rec.map(|r| r.name.clone()).unwrap_or_else(|| mspec.name.clone()),
                    aliases: rec
                        .map(|r| r.aliases.clone())
                        .unwrap_or_else(|| mspec.aliases.clone()),
                    tags: rec.map(|r| r.tags.clone()).unwrap_or_default(),
                    model_plugin_id: mspec.model_plugin_id.clone(),
                    params: mspec.params.clone(),
                    element_count: mat_elem_counts.get(&mid).copied().unwrap_or(0),
                }
            })
            .collect();

        let properties: Vec<PropertyCatalogEntry> = case
            .properties
            .iter()
            .map(|(&pid, pspec)| {
                let rec = registry.get(EntityKind::Property, u64::from(pid.0));
                let bbox = prop_nodes
                    .get(&pid)
                    .and_then(|nodes| BoundingBox::from_nodes(&case.mesh, nodes.iter()));
                PropertyCatalogEntry {
                    internal_id: pid.0,
                    external_id: rec.and_then(|r| r.external_id),
                    name: rec.map(|r| r.name.clone()).unwrap_or_else(|| pspec.name.clone()),
                    aliases: rec
                        .map(|r| r.aliases.clone())
                        .unwrap_or_else(|| pspec.aliases.clone()),
                    material_id: pspec.material_id.0,
                    section: pspec.section.clone(),
                    element_count: prop_elem_counts.get(&pid).copied().unwrap_or(0),
                    bbox,
                }
            })
            .collect();

        let regions: Vec<RegionCatalogEntry> = case
            .mesh
            .groups
            .iter()
            .map(|grp| {
                let rec = registry.get(EntityKind::Region, u64::from(grp.id.0));
                let mut node_set: BTreeSet<NodeId> = grp.nodes.iter().copied().collect();
                for &eid in &grp.elements {
                    if let Some(enodes) = elem_to_nodes.get(&eid) {
                        node_set.extend(enodes.iter().copied());
                    }
                }
                let bbox = BoundingBox::from_nodes(&case.mesh, node_set.iter());
                RegionCatalogEntry {
                    internal_id: grp.id.0,
                    name: rec.map(|r| r.name.clone()).unwrap_or_else(|| grp.name.clone()),
                    aliases: rec
                        .map(|r| r.aliases.clone())
                        .unwrap_or_else(|| grp.aliases.clone()),
                    tags: rec.map(|r| r.tags.clone()).unwrap_or_default(),
                    node_count: grp.nodes.len(),
                    element_count: grp.elements.len(),
                    bbox,
                }
            })
            .collect();

        let boundary_conditions: Vec<BoundaryCatalogEntry> = case
            .constraint_sets
            .iter()
            .map(|(&cid, cset)| {
                let rec = registry.get(EntityKind::ConstraintSet, u64::from(cid));
                let mut nodes = BTreeSet::new();
                let mut dofs = BTreeSet::new();
                for row in &cset.rows {
                    for t in &row.terms {
                        nodes.insert(t.node);
                        dofs.insert(t.dof);
                    }
                }
                BoundaryCatalogEntry {
                    internal_id: cid,
                    name: rec.map(|r| r.name.clone()).unwrap_or_else(|| cset.name.clone()),
                    aliases: rec.map(|r| r.aliases.clone()).unwrap_or_default(),
                    tags: rec.map(|r| r.tags.clone()).unwrap_or_default(),
                    support_row_count: cset.support_rows().count(),
                    mpc_row_count: cset.mpc_rows().count(),
                    affected_node_count: nodes.len(),
                    constrained_dofs: dofs.into_iter().collect(),
                    bbox: BoundingBox::from_nodes(&case.mesh, nodes.iter()),
                }
            })
            .collect();

        let loads: Vec<LoadCatalogEntry> = case
            .load_sets
            .iter()
            .map(|(&lid, lset)| {
                let rec = registry.get(EntityKind::LoadSet, u64::from(lid));
                let mut nodes = BTreeSet::new();
                let mut resultant = [0.0_f64; 3];

                for nl in &lset.nodal_loads {
                    nodes.insert(nl.node);
                    match nl.dof {
                        DofKind::Tx => resultant[0] += nl.value,
                        DofKind::Ty => resultant[1] += nl.value,
                        DofKind::Tz => resultant[2] += nl.value,
                        _ => {}
                    }
                }

                for tr in &lset.tractions {
                    if let Some(&(b_idx, local_idx)) = elem_to_block.get(&tr.elem) {
                        let block = &case.mesh.blocks[b_idx];
                        let enodes = block.nodes_of(local_idx);
                        let faces = block.cell_type.canonical_faces();
                        if let Some(face) = faces.get(tr.face_idx) {
                            let face_nodes: Vec<NodeId> = face.iter().map(|&k| enodes[k]).collect();
                            for &nid in &face_nodes {
                                nodes.insert(nid);
                            }
                            let measure = face_measure(
                                &case.mesh,
                                block.cell_type,
                                &face_nodes,
                                case.properties.get(&block.property_id).map(|p| &p.section),
                            );
                            for k in 0..3 {
                                resultant[k] += tr.traction[k] * measure;
                            }
                        }
                    }
                }

                for vtr in &lset.varying_tractions {
                    if let Some(&(b_idx, local_idx)) = elem_to_block.get(&vtr.elem) {
                        let block = &case.mesh.blocks[b_idx];
                        let enodes = block.nodes_of(local_idx);
                        let faces = block.cell_type.canonical_faces();
                        if let Some(face) = faces.get(vtr.face_idx) {
                            let face_nodes: Vec<NodeId> = face.iter().map(|&k| enodes[k]).collect();
                            for &nid in &face_nodes {
                                nodes.insert(nid);
                            }
                            let measure = face_measure(
                                &case.mesh,
                                block.cell_type,
                                &face_nodes,
                                case.properties.get(&block.property_id).map(|p| &p.section),
                            );
                            let n = vtr.corner_tractions.len().max(1) as f64;
                            let mut avg = [0.0; 3];
                            for t in &vtr.corner_tractions {
                                avg[0] += t[0] / n;
                                avg[1] += t[1] / n;
                                avg[2] += t[2] / n;
                            }
                            for k in 0..3 {
                                resultant[k] += avg[k] * measure;
                            }
                        }
                    }
                }

                for bf in &lset.body_forces {
                    for block in &case.mesh.blocks {
                        if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                            continue;
                        }
                        let section = case.properties.get(&block.property_id).map(|p| &p.section);
                        for e in 0..block.num_elems() {
                            let enodes = block.nodes_of(e);
                            for &nid in enodes {
                                nodes.insert(nid);
                            }
                            let vol = element_measure(&case.mesh, block.cell_type, enodes, section);
                            for k in 0..3 {
                                resultant[k] += bf.force_per_vol[k] * vol;
                            }
                        }
                    }
                }

                let mag = (resultant[0] * resultant[0]
                    + resultant[1] * resultant[1]
                    + resultant[2] * resultant[2])
                    .sqrt();
                let dir = if mag > 1e-15 {
                    Some([resultant[0] / mag, resultant[1] / mag, resultant[2] / mag])
                } else {
                    None
                };

                LoadCatalogEntry {
                    internal_id: lid,
                    name: rec.map(|r| r.name.clone()).unwrap_or_else(|| lset.name.clone()),
                    aliases: rec.map(|r| r.aliases.clone()).unwrap_or_default(),
                    tags: rec.map(|r| r.tags.clone()).unwrap_or_default(),
                    nodal_load_count: lset.nodal_loads.len(),
                    traction_count: lset.tractions.len() + lset.varying_tractions.len(),
                    body_force_count: lset.body_forces.len(),
                    affected_node_count: nodes.len(),
                    resultant_force: resultant,
                    resultant_magnitude: mag,
                    resultant_direction: dir,
                    bbox: BoundingBox::from_nodes(&case.mesh, nodes.iter()),
                }
            })
            .collect();

        let subcases: Vec<SubcaseCatalogEntry> = match &case.analysis {
            AnalysisSequence::IndependentCases(cases) => cases
                .iter()
                .map(|lc| {
                    let rec = registry.get(EntityKind::Subcase, u64::from(lc.id));
                    SubcaseCatalogEntry {
                        id: lc.id,
                        name: rec.map(|r| r.name.clone()).unwrap_or_else(|| lc.name.clone()),
                        aliases: rec.map(|r| r.aliases.clone()).unwrap_or_default(),
                        kind: "independent_load_case".to_string(),
                        load_set_id: lc.load_set_id,
                        constraint_set_id: lc.constraint_set_id,
                    }
                })
                .collect(),
            AnalysisSequence::SequentialSteps(steps) => steps
                .iter()
                .map(|step| {
                    let rec = registry.get(EntityKind::Subcase, u64::from(step.id));
                    SubcaseCatalogEntry {
                        id: step.id,
                        name: rec.map(|r| r.name.clone()).unwrap_or_else(|| step.name.clone()),
                        aliases: rec.map(|r| r.aliases.clone()).unwrap_or_default(),
                        kind: "sequential_step".to_string(),
                        load_set_id: step.load_set_id,
                        constraint_set_id: step.constraint_set_id,
                    }
                })
                .collect(),
        };

        Self {
            model_name: case.name.clone(),
            units_tag: case.mesh.units_tag.clone(),
            num_nodes: case.mesh.num_nodes(),
            num_elements: case.mesh.num_elements(),
            element_counts_by_type,
            global_bbox: BoundingBox::from_mesh(&case.mesh),
            materials,
            properties,
            regions,
            boundary_conditions,
            loads,
            subcases,
        }
    }

    /// Serializes the catalog to compact low-token JSON.
    pub fn to_compact_json(&self) -> KernelResult<String> {
        serde_json::to_string(self).map_err(|e| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Failed to serialize ModelCatalog: {e}"),
            )
        })
    }

    /// Serializes the catalog to pretty-printed JSON for CLI / human inspection.
    pub fn to_pretty_json(&self) -> KernelResult<String> {
        serde_json::to_string_pretty(self).map_err(|e| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Failed to serialize ModelCatalog: {e}"),
            )
        })
    }
}

fn section_tag(section: &SectionSpec) -> &'static str {
    match section {
        SectionSpec::Solid2DPlaneStress { .. } => "plane_stress",
        SectionSpec::Solid2DPlaneStrain | SectionSpec::Solid2DPlaneStrainThick { .. } => {
            "plane_strain"
        }
        SectionSpec::Solid3D => "solid_3d",
        SectionSpec::Shell { .. } => "shell",
        SectionSpec::CompositeShell { .. } => "composite_shell",
        SectionSpec::Rod { .. } => "rod",
        SectionSpec::Beam { .. } => "beam",
    }
}

fn thickness_for_2d(section: Option<&SectionSpec>) -> f64 {
    section.and_then(SectionSpec::solid2d_thickness).unwrap_or(1.0)
}

fn face_measure(
    mesh: &MeshIR,
    cell_type: CellType,
    face_nodes: &[NodeId],
    section: Option<&SectionSpec>,
) -> f64 {
    match cell_type.dimension() {
        2 => {
            if face_nodes.len() < 2 {
                return 0.0;
            }
            let p0 = mesh.coord(face_nodes[0]);
            let p1 = mesh.coord(face_nodes[1]);
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let len = (dx * dx + dy * dy).sqrt();
            len * thickness_for_2d(section)
        }
        3 => {
            if face_nodes.len() == 3 {
                tri_area_3d(
                    mesh.coord(face_nodes[0]),
                    mesh.coord(face_nodes[1]),
                    mesh.coord(face_nodes[2]),
                )
            } else if face_nodes.len() >= 4 {
                let p0 = mesh.coord(face_nodes[0]);
                let p1 = mesh.coord(face_nodes[1]);
                let p2 = mesh.coord(face_nodes[2]);
                let p3 = mesh.coord(face_nodes[3]);
                tri_area_3d(p0, p1, p2) + tri_area_3d(p0, p2, p3)
            } else {
                0.0
            }
        }
        _ => 0.0,
    }
}

fn element_measure(
    mesh: &MeshIR,
    cell_type: CellType,
    nodes: &[NodeId],
    section: Option<&SectionSpec>,
) -> f64 {
    match cell_type {
        CellType::Line2 => {
            let p0 = mesh.coord(nodes[0]);
            let p1 = mesh.coord(nodes[1]);
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let dz = p1[2] - p0[2];
            let len = (dx * dx + dy * dy + dz * dz).sqrt();
            match section {
                Some(SectionSpec::Rod { area, .. }) | Some(SectionSpec::Beam { area, .. })
                    if *area > 0.0 =>
                {
                    len * area
                }
                _ => len,
            }
        }
        CellType::Tri3 | CellType::Tri6 => {
            let p0 = mesh.coord(nodes[0]);
            let p1 = mesh.coord(nodes[1]);
            let p2 = mesh.coord(nodes[2]);
            let area = 0.5
                * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])).abs();
            area * thickness_for_2d(section)
        }
        CellType::Quad4 | CellType::Quad8 => {
            let p0 = mesh.coord(nodes[0]);
            let p1 = mesh.coord(nodes[1]);
            let p2 = mesh.coord(nodes[2]);
            let p3 = mesh.coord(nodes[3]);
            let a1 = 0.5
                * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])).abs();
            let a2 = 0.5
                * ((p2[0] - p0[0]) * (p3[1] - p0[1]) - (p2[1] - p0[1]) * (p3[0] - p0[0])).abs();
            (a1 + a2) * thickness_for_2d(section)
        }
        CellType::Tet4 | CellType::Tet10 => tet_volume(
            mesh.coord(nodes[0]),
            mesh.coord(nodes[1]),
            mesh.coord(nodes[2]),
            mesh.coord(nodes[3]),
        ),
        CellType::Hex8 | CellType::Hex20 => {
            let c: Vec<[f64; 3]> = nodes[..8].iter().map(|&n| mesh.coord(n)).collect();
            // Decompose Hex8 into 5 tetrahedra for an accurate volume estimate.
            tet_volume(c[0], c[1], c[3], c[4])
                + tet_volume(c[1], c[2], c[3], c[6])
                + tet_volume(c[1], c[4], c[5], c[6])
                + tet_volume(c[3], c[4], c[6], c[7])
                + tet_volume(c[1], c[3], c[4], c[6])
        }
        CellType::Wedge6 | CellType::Wedge15 => {
            let c: Vec<[f64; 3]> = nodes[..6].iter().map(|&n| mesh.coord(n)).collect();
            // Decompose triangular prism into 3 tetrahedra.
            tet_volume(c[0], c[1], c[2], c[3])
                + tet_volume(c[1], c[2], c[3], c[4])
                + tet_volume(c[2], c[3], c[4], c[5])
        }
        CellType::Pyramid5 => {
            let c: Vec<[f64; 3]> = nodes[..5].iter().map(|&n| mesh.coord(n)).collect();
            // Decompose quad-base pyramid into 2 tetrahedra.
            tet_volume(c[0], c[1], c[2], c[4]) + tet_volume(c[0], c[2], c[3], c[4])
        }
    }
}

fn tri_area_3d(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cr = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt()
}

fn tet_volume(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let w = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
    let det = u[0] * (v[1] * w[2] - v[2] * w[1])
        - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0]);
    det.abs() / 6.0
}
