//! What one export run is: which patients, studies and series go out, under
//! which names and UIDs, in which format, and how the references between the
//! objects survive the trip.
//!
//! The writer lives in [`crate::dicom_export`]; this module decides what it
//! is asked to write. The two are separate because the hard part of an export
//! is not producing bytes, it is keeping a study *a study*: a structure set
//! that no longer names the series it was drawn on is not a smaller export,
//! it is a broken one.
//!
//! ## The plan
//!
//! [`ExportPlan`] is the tree the dialog shows and the runner walks:
//!
//! ```text
//! workspace A
//!   patient  STAR_Rambam_2            PatientName / PatientID
//!     study  CCT  20250728            StudyInstanceUID / description / ID / date
//!       4D group  4DCT (10 phases)    ticking it takes every phase
//!         series  CT 0%               SeriesInstanceUID / FrameOfReferenceUID / …
//!         series  CT 10%
//!       series  CT16                  318 files
//!       RTSTRUCT  CCT RTSTRUCT        RTSTRUCT | SEG
//!       RTDOSE, RTPLAN
//! ```
//!
//! Every identifier in it is editable and every one of them is shown, because
//! an export whose UIDs you cannot see is an export you cannot file.
//!
//! ## Keeping the links
//!
//! The run is two passes. The image pass writes (or copies) the slices and
//! records, per source series, the UID each slice ended up with and where it
//! sits along the slice axis. The object pass then writes the RT objects
//! through the same [`UidMap`], so:
//!
//! * an RTSTRUCT names its study, its image series and every slice, and each
//!   contour names the image it lies on;
//! * a SEG names the image series and the slices its frames belong to;
//! * a plan names its structure set and a dose names its plan;
//! * everything shares one Frame of Reference UID per frame of reference.
//!
//! When a structure set is exported without its images, that is not silently
//! degraded: the object still goes out, and the run reports it. With the
//! UIDs kept the export is the same study, so the references are read from
//! the image series' source headers instead (nothing is copied) and point
//! at the images as the archive already has them; the run still says the
//! images were left out. With new UIDs, or when the source files are gone,
//! the object carries only its frame of reference.
//!
//! ## Images are copied, not re-encoded
//!
//! A series that still has its source files is copied file by file with only
//! the identifying attributes patched. Nothing else is touched - not the
//! private tags, not the padding value, not the transfer syntax, not one bit
//! of pixel data - which is what keeps 4D acquisitions, dual-energy series
//! and vendor extensions intact through a round trip. Only a series the
//! application invented (a simulation, a resampled volume) is rendered from
//! its voxels.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use dicom_core::Tag;
use dicom_dictionary_std::tags;
use rayon::prelude::*;

use crate::dicom_export::{self, ExportParams, ImageRef};
use crate::dicomseg::{self, SegSeries};
use crate::fourd::Role;
use crate::loader::{LoadedStudy, SeriesInfo};
use crate::progress::Progress;
use crate::rtstruct::StructureSet;
use crate::segmentation::{self, Segmentation};
use crate::volume::Volume;

// ---------------------------------------------------------------------------
// Run-wide options
// ---------------------------------------------------------------------------

/// Where the identifiers of an export come from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UidMode {
    /// Write the UIDs the data already has. The export *is* the same study;
    /// re-importing it into the archive it came from updates it rather than
    /// duplicating it, and references from objects outside the export still
    /// resolve. The images keep theirs (they are copied, not re-encoded);
    /// an RT object never does, see [`ExportPlan::sync_format_uids`].
    Keep,
    /// Mint a new UID for every study, series, frame of reference and
    /// instance. The export is a new study that happens to look like the old
    /// one - what you want when the edited copy has to live beside its
    /// source.
    New,
}

/// How the output folder is arranged.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Layout {
    /// `PatientID / Study / Series / files`.
    Tree,
    /// One folder per study, its series and objects flat inside it.
    StudyFolders,
    /// Everything in the output folder.
    Flat,
}

/// The format a set of structures is written in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StructFormat {
    /// RT Structure Set: contours, the native form of an RTSTRUCT.
    RtStruct,
    /// Segmentation Storage: one binary mask per structure.
    Seg,
}

impl StructFormat {
    pub fn label(self) -> &'static str {
        match self {
            StructFormat::RtStruct => "RTSTRUCT",
            StructFormat::Seg => "SEG",
        }
    }
}

// ---------------------------------------------------------------------------
// Editable fields
// ---------------------------------------------------------------------------

/// One editable cell of the plan: what will be written, what the data said,
/// and - for identifiers - the freshly minted alternative, kept so that
/// flipping [`UidMode`] back and forth is stable rather than minting a new
/// UID every time the radio is clicked.
#[derive(Clone)]
pub struct Field {
    pub value: String,
    pub original: String,
    pub fresh: Option<String>,
}

impl Field {
    pub fn text(v: impl Into<String>) -> Self {
        let v = v.into();
        Field {
            original: v.clone(),
            value: v,
            fresh: None,
        }
    }

    /// A UID field: an original (possibly empty) and a replacement.
    pub fn uid(v: impl Into<String>) -> Self {
        let v = v.into();
        let fresh = dicom_export::new_uid();
        Field {
            // A missing UID has no "keep" to offer, so the fresh one stands
            // in from the start.
            value: if v.is_empty() {
                fresh.clone()
            } else {
                v.clone()
            },
            original: v,
            fresh: Some(fresh),
        }
    }

    /// A UID field whose value starts as the fresh one: an RT object, which
    /// an export writes anew (see [`ExportPlan::sync_format_uids`]).
    pub fn new_uid(v: impl Into<String>) -> Self {
        let mut f = Field::uid(v);
        if let Some(fresh) = &f.fresh {
            f.value = fresh.clone();
        }
        f
    }

    /// Fall back to `alt` when the field came out empty, for a tag that is
    /// Type 2 and has to be written with something in it.
    pub fn or_default(mut self, alt: &str) -> Self {
        if self.value.is_empty() {
            self.value = alt.to_string();
        }
        self
    }

    /// Re-fill from the mode, unless the user typed something of their own.
    pub fn apply_mode(&mut self, mode: UidMode) {
        let Some(fresh) = &self.fresh else { return };
        if self.value != self.original && self.value != *fresh {
            return; // hand-written, left alone
        }
        self.value = match mode {
            UidMode::Keep if !self.original.is_empty() => self.original.clone(),
            _ => fresh.clone(),
        };
    }

    pub fn is_new(&self) -> bool {
        self.fresh.as_deref() == Some(self.value.as_str()) && self.value != self.original
    }

    pub fn trimmed(&self) -> &str {
        self.value.trim()
    }
}

// ---------------------------------------------------------------------------
// The tree
// ---------------------------------------------------------------------------

/// What an object node is.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ObjKind {
    /// An RT Structure Set as loaded (contours).
    Structures,
    /// A segmentation series as loaded or drawn (masks).
    Segmentation,
    Dose,
    Plan,
    /// A planar image (radiograph, RT image, DRR): its file copied with the
    /// plan's identifiers, or, made here, written as an RT Image.
    Planar,
    /// A planar structure set, written as a Grayscale Softcopy
    /// Presentation State referencing the planar images as they go out.
    PlanarStructures,
}

impl ObjKind {
    pub fn glyph(self) -> &'static str {
        match self {
            // The same square the data tree marks a structure set with, a
            // shaded one for a mask, a grid for a dose grid and the radiation
            // sign for a plan. All four are in `app::glyphs::ALLOWED`.
            ObjKind::Structures => "▣",
            ObjKind::Segmentation => "◍",
            ObjKind::Dose => "⊞",
            ObjKind::Plan => "☢",
            ObjKind::Planar => "⬚",
            ObjKind::PlanarStructures => "◌",
        }
    }
    /// Whether the RTSTRUCT / SEG radio applies.
    pub fn is_structures(self) -> bool {
        matches!(self, ObjKind::Structures | ObjKind::Segmentation)
    }
}

/// One image series.
#[derive(Clone)]
pub struct SeriesNode {
    pub slot: usize,
    /// Index into `LoadedStudy::series`.
    pub index: usize,
    pub selected: bool,
    pub modality: String,
    pub n_files: usize,
    /// Series Instance UID as loaded - the key every reference uses.
    pub source_uid: String,
    pub uid: Field,
    pub for_uid: Field,
    pub description: Field,
    pub number: Field,
    /// Index of the 4D group in [`StudyNode::groups`] and the member label.
    pub fourd: Option<(usize, String)>,
}

/// One RT object.
#[derive(Clone)]
pub struct ObjNode {
    pub slot: usize,
    pub kind: ObjKind,
    /// Index into the study's `structure_sets` / `seg_series` / `doses` /
    /// `plans`.
    pub index: usize,
    pub selected: bool,
    /// What the tree calls it.
    pub label: String,
    /// Extra line under the label (ROI count, grid size, beams).
    pub detail: String,
    /// SOP Instance UID as loaded.
    pub source_uid: String,
    pub sop_uid: Field,
    pub series_uid: Field,
    pub description: Field,
    pub number: Field,
    /// The format this one is written in (structures only).
    pub format: StructFormat,
    /// Image series it belongs to, as loaded.
    pub referenced_series_uid: String,
}

/// A 4D acquisition inside a study. Its members are listed under it so that
/// one tick takes all the phases, which is the only way an exported 4D study
/// is still a 4D study.
#[derive(Clone)]
pub struct GroupNode {
    pub name: String,
    /// Indices into [`StudyNode::series`], in member order.
    pub members: Vec<usize>,
    /// How many of them are phases (the rest are AVG / MIP reconstructions).
    pub phases: usize,
}

#[derive(Clone)]
pub struct StudyNode {
    pub slot: usize,
    pub source_uid: String,
    pub uid: Field,
    pub description: Field,
    pub id: Field,
    pub date: Field,
    pub series: Vec<SeriesNode>,
    pub objects: Vec<ObjNode>,
    pub groups: Vec<GroupNode>,
}

#[derive(Clone)]
pub struct PatientNode {
    pub slot: usize,
    pub key: String,
    pub name: Field,
    pub id: Field,
    pub studies: Vec<StudyNode>,
}

#[derive(Clone)]
pub struct WorkspaceNode {
    pub slot: usize,
    /// "A" / "B".
    pub label: &'static str,
    pub patients: Vec<PatientNode>,
}

/// Everything one export run is told to do.
#[derive(Clone)]
pub struct ExportPlan {
    pub workspaces: Vec<WorkspaceNode>,
    pub uid_mode: UidMode,
    pub layout: Layout,
    /// Patient / equipment attributes written into every object. The tree's
    /// own fields win over these for the tags they cover.
    pub params: ExportParams,
    /// Write the images from the loaded voxels instead of copying the source
    /// files. Off by default: copying is lossless and much faster.
    pub rerender_images: bool,
    /// Beside every planar image that goes out with 2D contours on it (of a
    /// planar structure set ticked in the plan), a copy with them burned
    /// into its pixels, as a Secondary Capture ([`crate::burn_in`]) - what
    /// a viewer that draws no presentation state shows. Off in a plan
    /// [`ExportPlan::build`] makes; the export window turns it on.
    pub burn_in_contours: bool,
    /// The window (centre, width) each planar image is shown with, by
    /// `(workspace, index in its planar_images)`: what a presentation
    /// state's VOI and a burned-in copy's grey are taken from. Filled when
    /// the run starts, from what the panes show then. An image not in it
    /// has its own.
    pub planar_windows: HashMap<(usize, usize), (f32, f32)>,
}

/// One thing of the plan to export on its own ([`ExportPlan::select_only`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pick {
    /// Every series and object of a study.
    Study { slot: usize, uid: String },
    /// An image series, by its index in `LoadedStudy::series`.
    Series { slot: usize, index: usize },
    /// Several image series of one workspace at once (a 4D group's).
    SeriesList { slot: usize, series: Vec<usize> },
    /// An RT object, by its kind and its index in the study's list of that
    /// kind (the [`ObjNode::index`]).
    Object {
        slot: usize,
        kind: ObjKind,
        index: usize,
    },
}

// ---------------------------------------------------------------------------
// Building the plan from what is loaded
// ---------------------------------------------------------------------------

/// The tags the tree owns. The common-tag table hides them, and
/// [`ExportParams`] values for them are overridden per node.
pub const PER_NODE_TAGS: [Tag; 7] = [
    tags::PATIENT_NAME,
    tags::PATIENT_ID,
    tags::STUDY_ID,
    tags::STUDY_DESCRIPTION,
    tags::STUDY_DATE,
    tags::SERIES_DESCRIPTION,
    tags::SERIES_NUMBER,
];

impl ExportPlan {
    /// Build the plan from the loaded workspaces. Everything starts selected -
    /// the common case is "write out what I have", and unticking is easier
    /// than hunting.
    pub fn build(
        studies: [Option<&LoadedStudy>; crate::settings::MAX_WORKSPACES],
        params: ExportParams,
    ) -> Self {
        let mut workspaces = Vec::new();
        for (slot, study) in studies.into_iter().enumerate() {
            let Some(study) = study else { continue };
            let patients = build_patients(slot, study);
            if patients.is_empty() {
                continue;
            }
            workspaces.push(WorkspaceNode {
                slot,
                label: if slot == 0 { "A" } else { "B" },
                patients,
            });
        }
        ExportPlan {
            workspaces,
            uid_mode: UidMode::Keep,
            layout: Layout::Tree,
            params,
            rerender_images: false,
            burn_in_contours: false,
            planar_windows: HashMap::new(),
        }
    }

    /// What the plan lists, in order: each image series (`None`) and each
    /// object (its kind) of each workspace, by index and source UID - what
    /// a plan built from the same studies lists again.
    fn shape(&self) -> Vec<(usize, Option<ObjKind>, usize, String)> {
        let mut out = Vec::new();
        for st in self.studies() {
            for s in &st.series {
                out.push((s.slot, None, s.index, s.source_uid.clone()));
            }
            for o in &st.objects {
                out.push((o.slot, Some(o.kind), o.index, o.source_uid.clone()));
            }
        }
        out
    }

    /// Whether the plan still lists what `studies` hold: the same image
    /// series and objects, at the same places, under the same source UIDs.
    /// Not once a structure set was added or removed, a study replaced.
    pub fn matches(
        &self,
        studies: [Option<&LoadedStudy>; crate::settings::MAX_WORKSPACES],
    ) -> bool {
        Self::build(studies, self.params.clone()).shape() == self.shape()
    }

    /// `fresh` (a plan just built) with what was chosen in this one carried
    /// over where it still applies: the identifier mode, the layout, the two
    /// run-wide switches, the common tags, and every field and tick of a
    /// patient, study, series or object both list (by workspace and source
    /// UID; a made-here object, which has none, by its kind and index).
    pub fn carried_into(&self, mut fresh: ExportPlan) -> ExportPlan {
        if fresh.uid_mode != self.uid_mode {
            fresh.set_uid_mode(self.uid_mode);
        }
        fresh.layout = self.layout;
        fresh.params = self.params.clone();
        fresh.rerender_images = self.rerender_images;
        fresh.burn_in_contours = self.burn_in_contours;
        let obj_key = |o: &ObjNode| {
            if o.source_uid.is_empty() {
                (o.slot, o.kind, o.index.to_string())
            } else {
                (o.slot, o.kind, o.source_uid.clone())
            }
        };
        let old_patients: HashMap<(usize, &str), &PatientNode> = self
            .workspaces
            .iter()
            .flat_map(|d| d.patients.iter())
            .map(|p| ((p.slot, p.key.as_str()), p))
            .collect();
        let old_studies: HashMap<(usize, &str), &StudyNode> = self
            .studies()
            .map(|s| ((s.slot, s.source_uid.as_str()), s))
            .collect();
        let old_series: HashMap<(usize, &str), &SeriesNode> = self
            .studies()
            .flat_map(|s| s.series.iter())
            .map(|s| ((s.slot, s.source_uid.as_str()), s))
            .collect();
        let old_objects: HashMap<(usize, ObjKind, String), &ObjNode> = self
            .studies()
            .flat_map(|s| s.objects.iter())
            .map(|o| (obj_key(o), o))
            .collect();
        for d in &mut fresh.workspaces {
            for p in &mut d.patients {
                if let Some(old) = old_patients.get(&(p.slot, p.key.as_str())) {
                    p.name = old.name.clone();
                    p.id = old.id.clone();
                }
                for st in &mut p.studies {
                    if let Some(old) = old_studies.get(&(st.slot, st.source_uid.as_str())) {
                        st.uid = old.uid.clone();
                        st.description = old.description.clone();
                        st.id = old.id.clone();
                        st.date = old.date.clone();
                    }
                    for se in &mut st.series {
                        if let Some(old) = old_series.get(&(se.slot, se.source_uid.as_str())) {
                            se.selected = old.selected;
                            se.uid = old.uid.clone();
                            se.for_uid = old.for_uid.clone();
                            se.description = old.description.clone();
                            se.number = old.number.clone();
                        }
                    }
                    for ob in &mut st.objects {
                        if let Some(old) = old_objects.get(&obj_key(ob)) {
                            ob.selected = old.selected;
                            ob.sop_uid = old.sop_uid.clone();
                            ob.series_uid = old.series_uid.clone();
                            ob.description = old.description.clone();
                            ob.number = old.number.clone();
                            ob.format = old.format;
                        }
                    }
                }
            }
        }
        fresh.sync_format_uids();
        fresh
    }

    /// Tick `pick` alone: everything else of the plan is unticked. What it
    /// takes along: a planar image takes the planar structure sets that have
    /// contours on it, and a planar structure set the images it is drawn on,
    /// so the presentation state and its images go out together. Returns
    /// whether `pick` is in the plan at all; when it is not, nothing changes.
    pub fn select_only(&mut self, pick: &Pick, studies: &[Option<&LoadedStudy>]) -> bool {
        let found = self.studies().any(|st| match pick {
            Pick::Study { slot, uid } => st.slot == *slot && st.source_uid == *uid,
            Pick::Series { slot, index } => st
                .series
                .iter()
                .any(|s| s.slot == *slot && s.index == *index),
            Pick::SeriesList { slot, series } => st
                .series
                .iter()
                .any(|s| s.slot == *slot && series.contains(&s.index)),
            Pick::Object { slot, kind, index } => st
                .objects
                .iter()
                .any(|o| o.slot == *slot && o.kind == *kind && o.index == *index),
        });
        if !found {
            return false;
        }
        // The planar companions of the pick, as (kind, index) in its slot.
        let mut also: Vec<(ObjKind, usize)> = Vec::new();
        if let Pick::Object { slot, kind, index } = pick {
            if let Some(study) = studies.get(*slot).copied().flatten() {
                match kind {
                    ObjKind::Planar => {
                        if let Some(img) = study.planar_images.get(*index) {
                            let uid = img.sop_instance_uid.as_str();
                            for (k, set) in study.planar_structs.iter().enumerate() {
                                let on = !uid.is_empty()
                                    && set.structures.iter().any(|s| {
                                        s.contour(uid).is_some_and(|c| !c.region.is_empty())
                                            || s.points.iter().any(|(u, _)| u == uid)
                                    });
                                if on {
                                    also.push((ObjKind::PlanarStructures, k));
                                }
                            }
                        }
                    }
                    ObjKind::PlanarStructures => {
                        if let Some(set) = study.planar_structs.get(*index) {
                            for u in &set.images {
                                if let Some(i) = study.planar_by_uid(u) {
                                    also.push((ObjKind::Planar, i));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for st in self.studies_mut() {
            let whole = matches!(pick, Pick::Study { slot, uid } if st.slot == *slot && st.source_uid == *uid);
            for s in &mut st.series {
                s.selected = whole
                    || match pick {
                        Pick::Series { slot, index } => (*slot, *index) == (s.slot, s.index),
                        Pick::SeriesList { slot, series } => {
                            *slot == s.slot && series.contains(&s.index)
                        }
                        _ => false,
                    };
            }
            for o in &mut st.objects {
                let me = Pick::Object {
                    slot: o.slot,
                    kind: o.kind,
                    index: o.index,
                };
                let companion = matches!(pick, Pick::Object { slot, .. } if *slot == o.slot)
                    && also.contains(&(o.kind, o.index));
                o.selected = whole || *pick == me || companion;
            }
        }
        true
    }

    /// Re-fill every identifier from the mode.
    pub fn set_uid_mode(&mut self, mode: UidMode) {
        self.uid_mode = mode;
        for d in &mut self.workspaces {
            for p in &mut d.patients {
                for st in &mut p.studies {
                    st.uid.apply_mode(mode);
                    for se in &mut st.series {
                        se.uid.apply_mode(mode);
                        se.for_uid.apply_mode(mode);
                    }
                    for ob in st.objects.iter_mut().filter(|o| o.kind == ObjKind::Planar) {
                        ob.sop_uid.apply_mode(mode);
                        ob.series_uid.apply_mode(mode);
                    }
                }
            }
        }
        self.sync_format_uids();
    }

    /// Set every structure node's format at once.
    pub fn set_all_formats(&mut self, format: StructFormat) {
        for st in self.studies_mut() {
            for ob in st.objects.iter_mut().filter(|o| o.kind.is_structures()) {
                ob.format = format;
            }
        }
        self.sync_format_uids();
    }

    /// Give every RT object a new SOP Instance UID and Series Instance UID,
    /// whatever [`UidMode`] says.
    ///
    /// An image series is copied file by file, so with the UIDs kept it is
    /// the same instance. An RT object is not: a structure set, a dose, a
    /// plan or a segmentation is written anew from what the station read
    /// and changed (a subset of the ROIs, edited contours, the elements the
    /// reader knows), and a changed object under its source's UID is two
    /// different objects an archive takes for one - the 1-ROI set filed
    /// over the 92-ROI set it came from. Contours written as a segmentation
    /// are a different SOP class besides. So every object gets fresh UIDs,
    /// and names its source in Source Instance Sequence; references between
    /// the objects of the export follow it. A UID typed by hand is never
    /// touched.
    pub fn sync_format_uids(&mut self) {
        for st in self.studies_mut() {
            // A planar image is copied as its series are, and follows the
            // UID mode as they do ([`Self::set_uid_mode`]).
            for ob in st.objects.iter_mut().filter(|o| o.kind != ObjKind::Planar) {
                for f in [&mut ob.sop_uid, &mut ob.series_uid] {
                    let Some(fresh) = f.fresh.clone() else {
                        continue;
                    };
                    if f.value != f.original && f.value != fresh {
                        continue;
                    }
                    f.value = fresh;
                }
            }
        }
    }

    pub fn studies_mut(&mut self) -> impl Iterator<Item = &mut StudyNode> {
        self.workspaces
            .iter_mut()
            .flat_map(|d| d.patients.iter_mut())
            .flat_map(|p| p.studies.iter_mut())
    }

    pub fn studies(&self) -> impl Iterator<Item = &StudyNode> {
        self.workspaces
            .iter()
            .flat_map(|d| d.patients.iter())
            .flat_map(|p| p.studies.iter())
    }

    /// (image series, RT objects) currently ticked.
    pub fn counts(&self) -> (usize, usize) {
        let mut series = 0;
        let mut objects = 0;
        for st in self.studies() {
            series += st.series.iter().filter(|s| s.selected).count();
            objects += st.objects.iter().filter(|o| o.selected).count();
        }
        (series, objects)
    }

    pub fn is_empty(&self) -> bool {
        self.counts() == (0, 0)
    }
}

impl StudyNode {
    /// Tick or untick everything in this study.
    pub fn set_all(&mut self, on: bool) {
        for s in &mut self.series {
            s.selected = on;
        }
        for o in &mut self.objects {
            o.selected = on;
        }
    }
    /// None when the study is partly selected.
    pub fn all_selected(&self) -> Option<bool> {
        let mut any = false;
        let mut all = true;
        for on in self
            .series
            .iter()
            .map(|s| s.selected)
            .chain(self.objects.iter().map(|o| o.selected))
        {
            any |= on;
            all &= on;
        }
        match (any, all) {
            (false, _) => Some(false),
            (true, true) => Some(true),
            _ => None,
        }
    }
}

impl PatientNode {
    pub fn set_all(&mut self, on: bool) {
        for s in &mut self.studies {
            s.set_all(on);
        }
    }
    pub fn all_selected(&self) -> Option<bool> {
        merge_tri(self.studies.iter().map(|s| s.all_selected()))
    }
}

impl WorkspaceNode {
    pub fn set_all(&mut self, on: bool) {
        for p in &mut self.patients {
            p.set_all(on);
        }
    }
    pub fn all_selected(&self) -> Option<bool> {
        merge_tri(self.patients.iter().map(|p| p.all_selected()))
    }
}

fn merge_tri(it: impl Iterator<Item = Option<bool>>) -> Option<bool> {
    let mut any = false;
    let mut all = true;
    let mut empty = true;
    for t in it {
        empty = false;
        match t {
            Some(true) => any = true,
            Some(false) => all = false,
            None => {
                any = true;
                all = false;
            }
        }
    }
    if empty {
        return Some(false);
    }
    match (any, all) {
        (false, _) => Some(false),
        (true, true) => Some(true),
        _ => None,
    }
}

/// The study a loose object belongs to: what it says itself, else the study
/// of the image series it references.
fn study_of(study: &LoadedStudy, own: &str, referenced: &str) -> String {
    if !own.is_empty() {
        return own.to_string();
    }
    study
        .series
        .iter()
        .find(|s| s.uid == referenced)
        .map(|s| s.study_uid.clone())
        .unwrap_or_default()
}

fn build_patients(slot: usize, study: &LoadedStudy) -> Vec<PatientNode> {
    // patient key -> study uids, in first-seen order.
    let mut order: Vec<(String, Vec<String>)> = Vec::new();
    let mut patient_of_study: HashMap<String, String> = HashMap::new();
    for s in &study.series {
        let pk = s.patient_key().to_string();
        patient_of_study
            .entry(s.study_uid.clone())
            .or_insert_with(|| pk.clone());
        let slot_i = match order.iter().position(|(k, _)| *k == pk) {
            Some(i) => i,
            None => {
                order.push((pk.clone(), Vec::new()));
                order.len() - 1
            }
        };
        if !order[slot_i].1.contains(&s.study_uid) {
            order[slot_i].1.push(s.study_uid.clone());
        }
    }

    // Objects whose study has no image series in this workspace still have to
    // land somewhere: they get their own study under the workspace's patient.
    let mut loose: Vec<String> = Vec::new();
    let note = |uid: &str, loose: &mut Vec<String>| {
        if !uid.is_empty()
            && !patient_of_study.contains_key(uid)
            && !loose.contains(&uid.to_string())
        {
            loose.push(uid.to_string());
        }
    };
    for ss in &study.structure_sets {
        note(
            &study_of(study, &ss.study_uid, &ss.referenced_series_uid),
            &mut loose,
        );
    }
    for sg in &study.seg_series {
        note(
            &study_of(study, &sg.study_uid, &sg.referenced_series_uid),
            &mut loose,
        );
    }
    for p in &study.plans {
        note(&p.study_uid, &mut loose);
    }
    if !loose.is_empty() || order.is_empty() {
        let pk = if study.meta.patient_id.is_empty() {
            study.meta.patient_name.clone()
        } else {
            study.meta.patient_id.clone()
        };
        let pk = if pk.is_empty() { "?".to_string() } else { pk };
        let i = match order.iter().position(|(k, _)| *k == pk) {
            Some(i) => i,
            None => {
                order.push((pk.clone(), Vec::new()));
                order.len() - 1
            }
        };
        for uid in loose {
            patient_of_study.insert(uid.clone(), pk.clone());
            order[i].1.push(uid);
        }
        if order[i].1.is_empty() {
            order[i].1.push(String::new());
        }
    }

    order
        .into_iter()
        .map(|(key, study_uids)| {
            let first = study.series.iter().find(|s| s.patient_key() == key);
            let (pname, pid) = match first {
                Some(s) => (s.patient_name.clone(), s.patient_id.clone()),
                None => (
                    study.meta.patient_name.clone(),
                    study.meta.patient_id.clone(),
                ),
            };
            PatientNode {
                slot,
                key: key.clone(),
                name: Field::text(pname),
                id: Field::text(pid),
                studies: study_uids
                    .into_iter()
                    .map(|uid| build_study(slot, study, &uid))
                    .collect(),
            }
        })
        .collect()
}

fn build_study(slot: usize, study: &LoadedStudy, study_uid: &str) -> StudyNode {
    let members: Vec<(usize, &SeriesInfo)> = study
        .series
        .iter()
        .enumerate()
        .filter(|(_, s)| s.study_uid == study_uid)
        .collect();
    let first = members.first().map(|(_, s)| *s);

    // 4D groups of this study, and the member each series belongs to.
    let mut groups: Vec<GroupNode> = Vec::new();
    let mut group_of: HashMap<String, (usize, String)> = HashMap::new();
    for g in study
        .fourd_groups
        .iter()
        .filter(|g| g.study_uid == study_uid && !g.dissolved)
    {
        let gi = groups.len();
        let mut phases = 0usize;
        for m in &g.members {
            if m.role == Role::Phase {
                phases += 1;
            }
            let tag = m.role.tag();
            let label = if tag.is_empty() {
                m.label.clone()
            } else {
                format!("{} {tag}", m.label)
            };
            group_of.insert(m.series_uid.clone(), (gi, label));
        }
        groups.push(GroupNode {
            name: g.name.clone(),
            members: Vec::new(),
            phases,
        });
    }

    let mut series = Vec::new();
    for (index, s) in &members {
        let fourd = group_of.get(&s.uid).cloned();
        if let Some((gi, _)) = &fourd {
            groups[*gi].members.push(series.len());
        }
        series.push(SeriesNode {
            slot,
            index: *index,
            selected: true,
            modality: s.modality.clone(),
            n_files: s.files.len(),
            source_uid: s.uid.clone(),
            uid: Field::uid(s.uid.clone()),
            for_uid: Field::uid(frame_of_reference_of(study, s)),
            description: Field::text(s.description.clone()),
            number: Field::text(
                s.series_number
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| (series.len() + 1).to_string()),
            ),
            fourd,
        });
    }
    // Members of a group come out in member order, not file order.
    for g in &mut groups {
        g.members
            .sort_by_key(|i| series[*i].fourd.as_ref().map(|f| f.1.clone()));
    }

    let mut objects = Vec::new();
    for (i, ss) in study.structure_sets.iter().enumerate() {
        if study_of(study, &ss.study_uid, &ss.referenced_series_uid) != study_uid {
            continue;
        }
        objects.push(ObjNode {
            slot,
            kind: ObjKind::Structures,
            index: i,
            selected: true,
            label: ss.label.clone(),
            detail: format!("{} ROI(s)", ss.rois.len()),
            source_uid: ss.sop_instance_uid.clone(),
            sop_uid: Field::new_uid(ss.sop_instance_uid.clone()),
            series_uid: Field::new_uid(ss.series_instance_uid.clone()),
            description: Field::text(ss.label.clone()),
            number: Field::text((300 + i).to_string()),
            format: StructFormat::RtStruct,
            referenced_series_uid: ss.referenced_series_uid.clone(),
        });
    }
    for (i, sg) in study.seg_series.iter().enumerate() {
        if study_of(study, &sg.study_uid, &sg.referenced_series_uid) != study_uid {
            continue;
        }
        objects.push(ObjNode {
            slot,
            kind: ObjKind::Segmentation,
            index: i,
            selected: true,
            label: sg.label.clone(),
            detail: format!("{} segment(s)", sg.segs.len()),
            source_uid: sg.sop_instance_uid.clone(),
            sop_uid: Field::new_uid(sg.sop_instance_uid.clone()),
            series_uid: Field::new_uid(sg.series_instance_uid.clone()),
            description: Field::text(sg.label.clone()),
            number: Field::text((400 + i).to_string()),
            format: StructFormat::Seg,
            referenced_series_uid: sg.referenced_series_uid.clone(),
        });
    }
    for (i, d) in study.doses.iter().enumerate() {
        // A dose belongs to the study of the plan it was computed for; with
        // no plan it follows the only study there is.
        if members.is_empty() && study.doses.len() > 1 {
            continue;
        }
        objects.push(ObjNode {
            slot,
            kind: ObjKind::Dose,
            index: i,
            selected: true,
            label: if d.summation_type.is_empty() {
                "Dose".into()
            } else {
                d.summation_type.clone()
            },
            detail: format!("{:?}, max {:.2} {}", d.dims, d.max_dose, d.units),
            source_uid: d.sop_instance_uid.clone(),
            sop_uid: Field::new_uid(d.sop_instance_uid.clone()),
            series_uid: Field::new_uid(d.series_instance_uid.clone()),
            description: Field::text("Dose".to_string()),
            number: Field::text((500 + i).to_string()),
            format: StructFormat::RtStruct,
            referenced_series_uid: String::new(),
        });
    }
    for (i, p) in study.plans.iter().enumerate() {
        if !p.study_uid.is_empty() && p.study_uid != study_uid {
            continue;
        }
        objects.push(ObjNode {
            slot,
            kind: ObjKind::Plan,
            index: i,
            selected: true,
            label: if p.label.is_empty() {
                "Plan".into()
            } else {
                p.label.clone()
            },
            detail: format!("{} beam(s)", p.beams.len()),
            source_uid: p.sop_instance_uid.clone(),
            sop_uid: Field::new_uid(p.sop_instance_uid.clone()),
            series_uid: Field::new_uid(p.series_instance_uid.clone()),
            description: Field::text(p.name.clone()),
            number: Field::text((600 + i).to_string()),
            format: StructFormat::RtStruct,
            referenced_series_uid: String::new(),
        });
    }

    // Planar images (the projections; additional objects stay as they are)
    // and the planar structure sets, of this study or of no study at all
    // when it is the only one.
    let lone = study
        .series
        .iter()
        .map(|s| s.study_uid.as_str())
        .collect::<std::collections::HashSet<_>>()
        .len()
        <= 1;
    let ours = |uid: &str| uid == study_uid || (uid.is_empty() && lone);
    for (i, img) in study.planar_images.iter().enumerate() {
        if img.kind != crate::extras::PlanarKind::Projection
            || !ours(&img.study_uid)
            || img.data.is_empty()
        {
            continue;
        }
        objects.push(ObjNode {
            slot,
            kind: ObjKind::Planar,
            index: i,
            selected: true,
            label: img.label.clone(),
            detail: format!(
                "{} · {} × {} px{}",
                img.modality,
                img.cols,
                img.rows,
                if img.source_path.is_some() {
                    ""
                } else {
                    " · made here"
                }
            ),
            source_uid: img.sop_instance_uid.clone(),
            sop_uid: Field::uid(img.sop_instance_uid.clone()),
            series_uid: Field::uid(img.series_instance_uid.clone()),
            description: Field::text(img.label.clone()),
            number: Field::text((700 + i).to_string()),
            format: StructFormat::RtStruct,
            referenced_series_uid: String::new(),
        });
    }
    for (i, set) in study.planar_structs.iter().enumerate() {
        let on_ours = set.images.iter().any(|u| {
            study
                .planar_by_uid(u)
                .is_some_and(|k| ours(&study.planar_images[k].study_uid))
        });
        if !(on_ours || (set.images.is_empty() && ours(&set.study_uid))) {
            continue;
        }
        objects.push(ObjNode {
            slot,
            kind: ObjKind::PlanarStructures,
            index: i,
            selected: true,
            label: set.label.clone(),
            detail: format!("{} structure(s)", set.structures.len()),
            source_uid: set.sop_instance_uid.clone(),
            sop_uid: Field::new_uid(set.sop_instance_uid.clone()),
            series_uid: Field::new_uid(set.series_instance_uid.clone()),
            description: Field::text(set.label.clone()),
            number: Field::text((800 + i).to_string()),
            format: StructFormat::RtStruct,
            referenced_series_uid: String::new(),
        });
    }

    StudyNode {
        slot,
        source_uid: study_uid.to_string(),
        uid: Field::uid(study_uid.to_string()),
        description: Field::text(
            first
                .map(|s| s.study_description.clone())
                .unwrap_or_else(|| study.meta.study_description.clone()),
        ),
        // The department's own StudyID, when the source carried one; "1"
        // only when it did not, because the tag is Type 2 and must be there.
        id: Field::text(
            first
                .map(|s| s.study_id.clone())
                .unwrap_or_else(|| study.meta.study_id.clone()),
        )
        .or_default("1"),
        date: Field::text(
            first
                .map(|s| s.study_date.clone())
                .unwrap_or_else(|| study.meta.study_date.clone()),
        ),
        series,
        objects,
        groups,
    }
}

/// Frame of Reference of a series. The scan itself is the authority; the
/// loaded volume only speaks for the series it was reconstructed from.
fn frame_of_reference_of(study: &LoadedStudy, s: &SeriesInfo) -> String {
    if study
        .series
        .get(study.active_series)
        .is_some_and(|a| a.uid == s.uid)
    {
        return study.volume.frame_of_reference_uid.clone();
    }
    // Otherwise take it from the structure set or segmentation that names
    // this series, and fall back to the volume's.
    study
        .structure_sets
        .iter()
        .find(|ss| ss.referenced_series_uid == s.uid && !ss.frame_of_reference_uid.is_empty())
        .map(|ss| ss.frame_of_reference_uid.clone())
        .or_else(|| {
            study
                .seg_series
                .iter()
                .find(|sg| {
                    sg.referenced_series_uid == s.uid && !sg.grid.frame_of_reference_uid.is_empty()
                })
                .map(|sg| sg.grid.frame_of_reference_uid.clone())
        })
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Running the plan
// ---------------------------------------------------------------------------

/// What one exported image series turned into: the identifiers it was written
/// with, and where each of its slices ended up. This is the memory that makes
/// the RT objects resolvable - see the module docs.
#[derive(Clone, Default)]
struct Written {
    series_uid: String,
    study_uid: String,
    for_uid: String,
    sop_class: String,
    /// (SOP Instance UID, position along `normal`) per slice.
    slices: Vec<(String, f64)>,
    normal: crate::geometry::Vec3,
    spacing: f64,
}

impl Written {
    fn image_ref(&self) -> ImageRef {
        ImageRef {
            series_uid: self.series_uid.clone(),
            study_uid: self.study_uid.clone(),
            sop_class: self.sop_class.clone(),
            slices: self.slices.clone(),
            normal: self.normal,
            spacing: self.spacing,
        }
    }
}

/// The outcome of a run.
pub struct ExportSummary {
    pub files: usize,
    pub root: PathBuf,
    /// Everything the run could not do exactly as asked. An export that
    /// quietly drops a reference is worse than one that says it did.
    pub warnings: Vec<String>,
}

impl ExportSummary {
    pub fn message(&self) -> String {
        let n = self.warnings.len();
        let head = format!(
            "✔ {} DICOM file(s) written to {}",
            self.files,
            self.root.display()
        );
        match n {
            0 => head,
            1 => format!("{head}  (1 note)"),
            _ => format!("{head}  ({n} notes)"),
        }
    }
}

/// File- and folder-name-safe form of a label.
fn safe(s: &str, fallback: &str) -> String {
    let out: String = s
        .trim()
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '_' | '.' | '+') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let out = out.trim_matches('_').to_string();
    if out.is_empty() {
        fallback.to_string()
    } else {
        out.chars().take(64).collect()
    }
}

/// Run the plan. Nothing is written until the whole tree has been walked for
/// the folders it needs, so a failure part way through leaves a partial
/// export rather than a confusing one.
/// One study in workspace A and nothing in the others - the shape the
/// headless paths (the MCP tools, `dicom_export`, the tests) export in.
pub fn one_study(study: &LoadedStudy) -> [Option<&LoadedStudy>; crate::settings::MAX_WORKSPACES] {
    let mut out = [None; crate::settings::MAX_WORKSPACES];
    out[0] = Some(study);
    out
}

pub fn run(
    plan: &ExportPlan,
    studies: [Option<&LoadedStudy>; crate::settings::MAX_WORKSPACES],
    root: &Path,
    progress: &Progress,
) -> Result<ExportSummary> {
    if plan.is_empty() {
        bail!("Nothing is selected for export");
    }
    std::fs::create_dir_all(root)
        .with_context(|| format!("create directory {}", root.display()))?;

    // The run-wide tags, minus the ones the tree owns.
    let params = plan.params.without(&PER_NODE_TAGS);
    let (today_date, today_time) = dicom_export::today();
    let mut files = 0usize;
    let mut warnings: Vec<String> = Vec::new();

    for workspace in &plan.workspaces {
        let Some(study) = studies[workspace.slot] else {
            continue;
        };
        for patient in &workspace.patients {
            let pdir = match plan.layout {
                Layout::Tree => root.join(safe(
                    if patient.id.trimmed().is_empty() {
                        patient.name.trimmed()
                    } else {
                        patient.id.trimmed()
                    },
                    "patient",
                )),
                _ => root.to_path_buf(),
            };
            for st in &patient.studies {
                if st.all_selected() == Some(false) {
                    continue;
                }
                let sdir = match plan.layout {
                    Layout::Flat => root.to_path_buf(),
                    _ => pdir.join(safe(
                        &format!("{}_{}", st.date.trimmed(), st.description.trimmed()),
                        "study",
                    )),
                };
                export_one_study(
                    plan,
                    study,
                    patient,
                    st,
                    &params,
                    (&today_date, &today_time),
                    &sdir,
                    progress,
                    &mut files,
                    &mut warnings,
                )?;
            }
        }
    }

    // Paths over 259 characters were refused as they were written; the
    // ones near it are said.
    warnings.extend(crate::pathlen::notes_under(root));
    progress.set("done");
    Ok(ExportSummary {
        files,
        root: root.to_path_buf(),
        warnings,
    })
}

/// The identity patches every object of one study carries.
fn identity_patches(patient: &PatientNode, st: &StudyNode) -> Vec<(Tag, dicom_core::VR, String)> {
    use dicom_core::VR;
    vec![
        (
            tags::PATIENT_NAME,
            VR::PN,
            patient.name.trimmed().to_string(),
        ),
        (tags::PATIENT_ID, VR::LO, patient.id.trimmed().to_string()),
        (
            tags::STUDY_INSTANCE_UID,
            VR::UI,
            st.uid.trimmed().to_string(),
        ),
        (tags::STUDY_ID, VR::SH, st.id.trimmed().to_string()),
        (
            tags::STUDY_DESCRIPTION,
            VR::LO,
            st.description.trimmed().to_string(),
        ),
        (tags::STUDY_DATE, VR::DA, st.date.trimmed().to_string()),
    ]
}

#[allow(clippy::too_many_arguments)]
fn export_one_study(
    plan: &ExportPlan,
    study: &LoadedStudy,
    patient: &PatientNode,
    st: &StudyNode,
    params: &ExportParams,
    now: (&str, &str),
    dir: &Path,
    progress: &Progress,
    files: &mut usize,
    warnings: &mut Vec<String>,
) -> Result<()> {
    // Source series UID -> what it became.
    let mut written: HashMap<String, Written> = HashMap::new();

    // ---- image series -----------------------------------------------------
    let selected: Vec<&SeriesNode> = st.series.iter().filter(|s| s.selected).collect();
    for (n, node) in selected.iter().enumerate() {
        let Some(src) = study.series.get(node.index) else {
            continue;
        };
        progress.set(format!(
            "Series {}/{}: {} {}",
            n + 1,
            selected.len(),
            src.modality,
            node.description.trimmed()
        ));
        let sdir = match plan.layout {
            Layout::Tree => dir.join(safe(
                &format!(
                    "{}_{}_{}",
                    node.number.trimmed(),
                    src.modality,
                    node.description.trimmed()
                ),
                "series",
            )),
            _ => dir.to_path_buf(),
        };
        std::fs::create_dir_all(&sdir)
            .with_context(|| format!("create directory {}", sdir.display()))?;

        let w = if plan.rerender_images || src.files.is_empty() {
            render_series(study, patient, st, node, src, params, now, &sdir, files)?
        } else {
            copy_series(plan, patient, st, node, src, params, &sdir, progress, files)?
        };
        match w {
            Some(w) => {
                written.insert(node.source_uid.clone(), w);
            }
            None => warnings.push(format!(
                "series “{}” has neither source files nor loaded voxels and was skipped",
                node.description.trimmed()
            )),
        }
    }

    // ---- warn about a 4D group that is going out in pieces ----------------
    for g in &st.groups {
        let picked = g.members.iter().filter(|i| st.series[**i].selected).count();
        if picked > 0 && picked < g.members.len() {
            warnings.push(format!(
                "4D group “{}”: {} of {} series selected - the export is not a complete \
                 4D acquisition and will not regroup as one",
                g.name,
                picked,
                g.members.len()
            ));
        }
    }

    // ---- RT objects -------------------------------------------------------
    // The study folder exists once a series has been written into it; a study
    // whose objects go out on their own still needs one.
    if st.objects.iter().any(|o| o.selected) {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("create directory {}", dir.display()))?;
    }
    // Every object's written SOP Instance UID, by the UID it had when loaded,
    // so plan ▶ structure set and dose ▶ plan still resolve.
    let sop_map: HashMap<&str, &str> = st
        .objects
        .iter()
        .filter(|o| !o.source_uid.is_empty())
        .map(|o| (o.source_uid.as_str(), o.sop_uid.trimmed()))
        .collect();
    // The planar images as they go out (new UIDs, the study's identity):
    // what a presentation state written with them references. An image not
    // selected is referenced as it was.
    let planar_out: HashMap<&str, crate::extras::PlanarImage> = st
        .objects
        .iter()
        .filter(|o| o.kind == ObjKind::Planar && o.selected)
        .filter_map(|o| {
            let img = study.planar_images.get(o.index)?;
            let mut out = img.clone();
            out.sop_instance_uid = o.sop_uid.trimmed().to_string();
            out.series_instance_uid = o.series_uid.trimmed().to_string();
            out.study_uid = st.uid.trimmed().to_string();
            out.label = o.description.trimmed().to_string();
            out.frame_of_reference_uid = planar_frame(&img.frame_of_reference_uid, st);
            if img.source_path.is_none() {
                out.sop_class_uid = crate::sop::SOP_RTIMAGE.to_string();
            }
            Some((img.sop_instance_uid.as_str(), out))
        })
        .collect();
    // The burned-in copies of the study's planar images, one series for all.
    let burned_series = dicom_export::new_uid();

    for (n, node) in st.objects.iter().filter(|o| o.selected).enumerate() {
        progress.set(format!("Writing {} {}", node.kind.glyph(), node.label));
        let for_uid = object_frame_of_reference(study, node, st, &written);
        let ctx = dicom_export::Ctx {
            study_uid: st.uid.trimmed().to_string(),
            for_uid,
            date: if st.date.trimmed().is_empty() {
                now.0.to_string()
            } else {
                st.date.trimmed().to_string()
            },
            time: now.1.to_string(),
            params,
        };
        let ident = identity_patches(patient, st);
        let series_number: i64 = node.number.trimmed().parse().unwrap_or(300 + n as i64);

        match node.kind {
            ObjKind::Structures | ObjKind::Segmentation => write_structures(
                study,
                node,
                &ctx,
                &ident,
                series_number,
                &written,
                plan.uid_mode == UidMode::Keep,
                dir,
                files,
                warnings,
            )?,
            ObjKind::Dose => {
                let Some(d) = study.doses.get(node.index) else {
                    continue;
                };
                let plan_ref = study
                    .plans
                    .iter()
                    .find(|p| p.sop_instance_uid == d.referenced_plan_uid)
                    .map(|p| {
                        (
                            dicom_export::plan_sop_class(p),
                            sop_map
                                .get(p.sop_instance_uid.as_str())
                                .copied()
                                .unwrap_or(p.sop_instance_uid.as_str()),
                        )
                    });
                let mut o = dicom_export::build_dose(
                    d,
                    &ctx,
                    node.sop_uid.trimmed(),
                    node.series_uid.trimmed(),
                    series_number,
                    plan_ref,
                );
                dicom_export::apply(&mut o, &ident);
                name_source(&mut o, study, node);
                let path = dir.join(format!("RD_{}.dcm", safe(&node.label, &format!("{n}"))));
                dicom_export::write_object(o, dicom_export::SOP_RTDOSE, &path)?;
                *files += 1;
            }
            ObjKind::Plan => {
                let Some(p) = study.plans.get(node.index) else {
                    continue;
                };
                let struct_ref = sop_map
                    .get(p.referenced_structset_uid.as_str())
                    .copied()
                    .or(if p.referenced_structset_uid.is_empty() {
                        None
                    } else {
                        Some(p.referenced_structset_uid.as_str())
                    });
                let mut o = dicom_export::build_plan(
                    p,
                    &ctx,
                    node.sop_uid.trimmed(),
                    node.series_uid.trimmed(),
                    series_number,
                    struct_ref,
                );
                dicom_export::apply(&mut o, &ident);
                name_source(&mut o, study, node);
                let path = dir.join(format!("RP_{}.dcm", safe(&node.label, &format!("{n}"))));
                dicom_export::write_object(o, dicom_export::plan_sop_class(p), &path)?;
                *files += 1;
            }
            ObjKind::Planar => {
                let (Some(img), Some(out)) = (
                    study.planar_images.get(node.index),
                    planar_out.get(node.source_uid.as_str()),
                ) else {
                    continue;
                };
                let path = dir.join(format!("RI_{}.dcm", 700 + node.index));
                match &img.source_path {
                    // A file of its own: copied, only the identity patched.
                    Some(src) if src.is_file() => {
                        use dicom_core::VR;
                        let mut set = ident.clone();
                        set.extend([
                            (tags::SOP_INSTANCE_UID, VR::UI, out.sop_instance_uid.clone()),
                            (
                                tags::SERIES_INSTANCE_UID,
                                VR::UI,
                                out.series_instance_uid.clone(),
                            ),
                            (
                                tags::SERIES_NUMBER,
                                VR::IS,
                                node.number.trimmed().to_string(),
                            ),
                        ]);
                        if !out.frame_of_reference_uid.is_empty() {
                            set.push((
                                tags::FRAME_OF_REFERENCE_UID,
                                VR::UI,
                                out.frame_of_reference_uid.clone(),
                            ));
                        }
                        dicom_export::copy_patched(src, &path, &set)?;
                    }
                    _ => {
                        let meta = dicom_export::ObjectMeta {
                            patient_name: patient.name.trimmed().to_string(),
                            patient_id: patient.id.trimmed().to_string(),
                            study_uid: st.uid.trimmed().to_string(),
                            label: "IMAGE".into(),
                            description: out.label.clone(),
                        };
                        dicom_export::write_rt_image(&path, out, &meta)?;
                    }
                }
                *files += 1;
                if plan.burn_in_contours {
                    // The contours of the planar sets that go out with it.
                    let sets = st
                        .objects
                        .iter()
                        .filter(|o| o.kind == ObjKind::PlanarStructures && o.selected)
                        .filter_map(|o| study.planar_structs.get(o.index));
                    let lines = crate::burn_in::overlays(sets, &img.sop_instance_uid, &|_, _| true);
                    if !lines.is_empty() {
                        let wl = plan
                            .planar_windows
                            .get(&(node.slot, node.index))
                            .copied()
                            .unwrap_or(img.window);
                        let rgb = crate::burn_in::render(img, wl, &lines);
                        let meta = dicom_export::ObjectMeta {
                            patient_name: patient.name.trimmed().to_string(),
                            patient_id: patient.id.trimmed().to_string(),
                            study_uid: st.uid.trimmed().to_string(),
                            label: "CONTOURS".into(),
                            description: format!("{} with contours", out.label),
                        };
                        let path = dir.join(format!("SC_{}.dcm", 700 + node.index));
                        crate::burn_in::write_secondary_capture(
                            &path,
                            out,
                            &rgb,
                            &meta,
                            &burned_series,
                            900,
                        )?;
                        *files += 1;
                    }
                }
            }
            ObjKind::PlanarStructures => {
                let Some(set) = study.planar_structs.get(node.index) else {
                    continue;
                };
                // The set as it goes out: its images under their new UIDs.
                let mut out = set.clone();
                out.label = node.description.trimmed().to_string();
                out.series_instance_uid = node.series_uid.trimmed().to_string();
                out.study_uid = st.uid.trimmed().to_string();
                let new_uid = |u: &str| -> String {
                    planar_out
                        .get(u)
                        .map(|i| i.sop_instance_uid.clone())
                        .unwrap_or_else(|| u.to_string())
                };
                for s in &mut out.structures {
                    for c in &mut s.contours {
                        c.image_uid = new_uid(&c.image_uid);
                    }
                    for p in &mut s.points {
                        p.0 = new_uid(&p.0);
                    }
                }
                out.images = out.images.iter().map(|u| new_uid(u)).collect();
                let images: Vec<(crate::extras::PlanarImage, (f32, f32))> = set
                    .images
                    .iter()
                    .filter_map(|u| {
                        let i = study.planar_by_uid(u)?;
                        let img = planar_out
                            .get(u.as_str())
                            .cloned()
                            .unwrap_or_else(|| study.planar_images[i].clone());
                        let wl = plan
                            .planar_windows
                            .get(&(node.slot, i))
                            .copied()
                            .unwrap_or(img.window);
                        Some((img, wl))
                    })
                    .collect();
                let missing = set.missing_images(study).len();
                if missing > 0 {
                    warnings.push(format!(
                        "planar structures “{}”: {missing} referenced image(s) not loaded; \
                         their contours are not written",
                        node.label
                    ));
                    for s in &mut out.structures {
                        s.contours.retain(|c| {
                            images
                                .iter()
                                .any(|(i, _)| i.sop_instance_uid == c.image_uid)
                        });
                        s.points
                            .retain(|p| images.iter().any(|(i, _)| i.sop_instance_uid == p.0));
                    }
                }
                let refs: Vec<(&crate::extras::PlanarImage, (f32, f32))> =
                    images.iter().map(|(i, w)| (i, *w)).collect();
                let meta = dicom_export::ObjectMeta {
                    patient_name: patient.name.trimmed().to_string(),
                    patient_id: patient.id.trimmed().to_string(),
                    study_uid: st.uid.trimmed().to_string(),
                    label: out.label.clone(),
                    description: out.label.clone(),
                };
                let path = dir.join(format!("PR_{}.dcm", 800 + node.index));
                match crate::gsps::write_as(&path, &out, &refs, &meta, node.sop_uid.trimmed()) {
                    Ok(_) => *files += 1,
                    Err(e) => warnings.push(format!(
                        "planar structures “{}” were not written: {e:#}",
                        node.label
                    )),
                }
            }
        }
    }
    Ok(())
}

/// The frame of reference a planar image goes out under: the one an
/// exported series renamed its frame to, else its own.
fn planar_frame(own: &str, st: &StudyNode) -> String {
    if own.is_empty() {
        return String::new();
    }
    st.series
        .iter()
        .find(|s| s.selected && s.for_uid.original == own)
        .map(|s| s.for_uid.trimmed().to_string())
        .unwrap_or_else(|| own.to_string())
}

/// Frame of Reference an RT object is written with: the one its image series
/// went out under, else what the object itself carried.
fn object_frame_of_reference(
    study: &LoadedStudy,
    node: &ObjNode,
    st: &StudyNode,
    written: &HashMap<String, Written>,
) -> String {
    if let Some(w) = written.get(&node.referenced_series_uid) {
        if !w.for_uid.is_empty() {
            return w.for_uid.clone();
        }
    }
    let own = match node.kind {
        ObjKind::Structures => study
            .structure_sets
            .get(node.index)
            .map(|s| s.frame_of_reference_uid.clone()),
        ObjKind::Segmentation => study
            .seg_series
            .get(node.index)
            .map(|s| s.grid.frame_of_reference_uid.clone()),
        _ => None,
    }
    .unwrap_or_default();
    if !own.is_empty() {
        // Keep it only if no exported series renamed that frame.
        for se in &st.series {
            if se.for_uid.original == own && se.selected {
                return se.for_uid.trimmed().to_string();
            }
        }
        return own;
    }
    st.series
        .iter()
        .find(|s| s.selected)
        .map(|s| s.for_uid.trimmed().to_string())
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Image series
// ---------------------------------------------------------------------------

/// Copy a series file by file, patching only what the plan changed.
#[allow(clippy::too_many_arguments)]
fn copy_series(
    plan: &ExportPlan,
    patient: &PatientNode,
    st: &StudyNode,
    node: &SeriesNode,
    src: &SeriesInfo,
    params: &ExportParams,
    dir: &Path,
    progress: &Progress,
    files: &mut usize,
) -> Result<Option<Written>> {
    use dicom_core::VR;
    let mut base = identity_patches(patient, st);
    base.extend([
        (
            tags::SERIES_INSTANCE_UID,
            VR::UI,
            node.uid.trimmed().to_string(),
        ),
        (
            tags::SERIES_NUMBER,
            VR::IS,
            node.number.trimmed().to_string(),
        ),
        (
            tags::SERIES_DESCRIPTION,
            VR::LO,
            node.description.trimmed().to_string(),
        ),
        (
            tags::FRAME_OF_REFERENCE_UID,
            VR::UI,
            node.for_uid.trimmed().to_string(),
        ),
    ]);
    // On a copy only the rows the user actually edited are applied: the
    // defaults of the common table name *this application* as the equipment,
    // and stamping that over a scanner's own tags would be a lie about where
    // the images came from.
    for f in params
        .fields
        .iter()
        .filter(|f| f.enabled && f.value != f.suggested)
    {
        base.push((f.tag, f.vr, f.value.trim().to_string()));
    }

    let mut out = Written {
        series_uid: node.uid.trimmed().to_string(),
        study_uid: st.uid.trimmed().to_string(),
        for_uid: node.for_uid.trimmed().to_string(),
        spacing: 1.0,
        ..Written::default()
    };
    // Every file is read, patched, re-encoded and written on its own, and
    // that is most of an export's time, so the files go in parallel. The
    // names depend only on the index and the results are collected in index
    // order, so the folder and the slice list are what a serial loop wrote.
    let total = src.files.len();
    let label = format!("{} {}", src.modality, node.description.trimmed());
    let prefix = safe(&src.modality, "IM");
    let copied_count = AtomicUsize::new(0);
    progress.set(format!("{label}: copying 1/{total}"));
    let copied: Vec<dicom_export::CopiedSlice> = src
        .files
        .par_iter()
        .enumerate()
        .map(|(i, file)| {
            let mut set = base.clone();
            if plan.uid_mode == UidMode::New {
                set.push((tags::SOP_INSTANCE_UID, VR::UI, dicom_export::new_uid()));
            }
            let dst = dir.join(format!("{prefix}_{i:04}.dcm"));
            let done = dicom_export::copy_patched(file, &dst, &set)?;
            let n = copied_count.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_multiple_of(25) {
                progress.set(format!("{label}: copying {n}/{total}"));
            }
            Ok(done)
        })
        .collect::<Result<_>>()?;
    for d in &copied {
        if out.sop_class.is_empty() {
            out.sop_class = d.sop_class.clone();
            out.normal = d.normal;
        }
    }
    *files += copied.len();
    out.slices = copied.into_iter().map(|d| (d.sop_uid, d.axis)).collect();
    finish(&mut out);
    Ok(Some(out))
}

/// Render a series from its voxels - the path for a volume the application
/// made rather than read.
#[allow(clippy::too_many_arguments)]
fn render_series(
    study: &LoadedStudy,
    patient: &PatientNode,
    st: &StudyNode,
    node: &SeriesNode,
    src: &SeriesInfo,
    params: &ExportParams,
    now: (&str, &str),
    dir: &Path,
    files: &mut usize,
) -> Result<Option<Written>> {
    let Some(vol) = series_volume(study, node.index, src) else {
        return Ok(None);
    };
    let ctx = dicom_export::Ctx {
        study_uid: st.uid.trimmed().to_string(),
        for_uid: node.for_uid.trimmed().to_string(),
        date: if st.date.trimmed().is_empty() {
            now.0.to_string()
        } else {
            st.date.trimmed().to_string()
        },
        time: now.1.to_string(),
        params,
    };
    let ident = identity_patches(patient, st);
    let modality = if src.modality.is_empty() {
        "CT"
    } else {
        &src.modality
    };
    let series_number: i64 = node.number.trimmed().parse().unwrap_or(1);
    let desc = node.description.trimmed().to_string();
    let mut out = Written {
        series_uid: node.uid.trimmed().to_string(),
        study_uid: st.uid.trimmed().to_string(),
        for_uid: node.for_uid.trimmed().to_string(),
        sop_class: dicom_export::SOP_CT.to_string(),
        normal: vol.normal,
        spacing: vol.spacing[2],
        slices: Vec::new(),
    };
    // The plan's own UIDs are per series; the slices need one each. In Keep
    // mode the volume no longer knows which file each slice came from, so
    // they are minted either way and the slice-level identity is the one
    // thing a rendered series cannot preserve.
    //
    // Slices are independent, so they are built and written in parallel and
    // collected in slice order, as the copy path above does.
    let prefix = safe(modality, "IM");
    let slices: Vec<(String, f64)> = (0..vol.dims[2])
        .into_par_iter()
        .map(|k| {
            let sop_uid = dicom_export::new_uid();
            let mut o = dicom_export::build_image_slice(
                &vol,
                k,
                &ctx,
                modality,
                &sop_uid,
                node.uid.trimmed(),
                series_number,
                if desc.is_empty() { None } else { Some(&desc) },
                study.default_window,
            );
            dicom_export::apply(&mut o, &ident);
            if let Some(unit) = dicom_export::unit_of_written(&vol, src) {
                dicom_export::put_str(&mut o, tags::RESCALE_TYPE, dicom_core::VR::LO, unit);
            }
            // 4D: the phase a series belongs to is an attribute of its images.
            if let Some(t) = src.temporal_id {
                dicom_export::put_is(&mut o, tags::TEMPORAL_POSITION_IDENTIFIER, t);
            }
            let path = dir.join(format!("{prefix}_{k:04}.dcm"));
            dicom_export::write_object(o, dicom_export::SOP_CT, &path)?;
            let pos = vol.voxel_to_patient(0.0, 0.0, k as f64).dot(vol.normal);
            Ok((sop_uid, pos))
        })
        .collect::<Result<_>>()?;
    *files += slices.len();
    out.slices = slices;
    finish(&mut out);
    Ok(Some(out))
}

/// Order the slices along the axis and take the spacing from them, so a
/// contour can be matched to the image it lies on.
fn finish(w: &mut Written) {
    w.slices.sort_by(|a, b| a.1.total_cmp(&b.1));
    if w.slices.len() > 1 {
        let steps: Vec<f64> = w
            .slices
            .windows(2)
            .map(|p| (p[1].1 - p[0].1).abs())
            .filter(|d| *d > 1e-6)
            .collect();
        if !steps.is_empty() {
            w.spacing = steps.iter().sum::<f64>() / steps.len() as f64;
        }
    }
    if w.spacing <= 0.0 {
        w.spacing = 1.0;
    }
}

/// The voxels of a series: the displayed volume when it is the active one
/// (shared, not copied), otherwise a fresh read of its files.
fn series_volume(study: &LoadedStudy, index: usize, src: &SeriesInfo) -> Option<Arc<Volume>> {
    if index == study.active_series && !study.volume.is_empty() {
        return Some(Arc::clone(&study.volume));
    }
    if src.files.is_empty() {
        return None;
    }
    crate::loader::load_series_volume(src, &Progress::default())
        .ok()
        .map(|(v, _, _)| Arc::new(v))
}

// ---------------------------------------------------------------------------
// Structures, in either format
// ---------------------------------------------------------------------------

/// The references to a series that is not in the export, read from its
/// source files' headers: what the export would have written for it with
/// the UIDs kept, without writing it. `None` when the files are gone, or
/// when they belong to another study or frame than the object being
/// written (a reference across either would point nowhere).
fn source_image_ref(src: &SeriesInfo, study_uid: &str, for_uid: &str) -> Option<ImageRef> {
    if src.files.is_empty() || src.study_uid != study_uid {
        return None;
    }
    let heads: Vec<(String, String, String, crate::geometry::Vec3, f64)> = src
        .files
        .par_iter()
        .filter_map(|f| {
            let obj = crate::dicomfile::open_scan(f).ok()?;
            let class = crate::loader::str_of(&obj, tags::SOP_CLASS_UID).unwrap_or_default();
            let uid = crate::loader::str_of(&obj, tags::SOP_INSTANCE_UID)?;
            let frame =
                crate::loader::str_of(&obj, tags::FRAME_OF_REFERENCE_UID).unwrap_or_default();
            let iop = crate::loader::f64s_of(&obj, tags::IMAGE_ORIENTATION_PATIENT)
                .filter(|v| v.len() >= 6)
                .unwrap_or_else(|| vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
            // The same normal and projection `copy_patched` works out, so
            // the references are those a copy of the series would get.
            let normal = crate::geometry::Vec3::from_slice(&iop[0..3])
                .normalized()
                .cross(crate::geometry::Vec3::from_slice(&iop[3..6]).normalized())
                .normalized();
            let axis = crate::loader::f64s_of(&obj, tags::IMAGE_POSITION_PATIENT)
                .filter(|v| v.len() >= 3)
                .map(|v| crate::geometry::Vec3::from_slice(&v).dot(normal))
                .unwrap_or(0.0);
            Some((class, uid, frame, normal, axis))
        })
        .collect();
    let first = heads.first()?;
    if !for_uid.is_empty() && heads.iter().any(|h| h.2 != for_uid) {
        return None;
    }
    let mut w = Written {
        series_uid: src.uid.clone(),
        study_uid: study_uid.to_string(),
        for_uid: first.2.clone(),
        sop_class: first.0.clone(),
        slices: heads.iter().map(|h| (h.1.clone(), h.4)).collect(),
        normal: first.3,
        spacing: 1.0,
    };
    finish(&mut w);
    Some(w.image_ref())
}

#[allow(clippy::too_many_arguments)]
fn write_structures(
    study: &LoadedStudy,
    node: &ObjNode,
    ctx: &dicom_export::Ctx,
    ident: &[(Tag, dicom_core::VR, String)],
    series_number: i64,
    written: &HashMap<String, Written>,
    keep_uids: bool,
    dir: &Path,
    files: &mut usize,
    warnings: &mut Vec<String>,
) -> Result<()> {
    // The image series this belongs to, as it was written.
    let image = match written.get(&node.referenced_series_uid) {
        Some(w) => w.image_ref(),
        None => {
            // Fall back to any exported series in the same frame of
            // reference: contours that sit on a scan still belong to it even
            // when the object named a series that is not in this export.
            let same_for = written
                .values()
                .find(|w| !w.for_uid.is_empty() && w.for_uid == ctx.for_uid);
            // Else, with the UIDs kept, the images as they are: the export
            // is the same study, so the series the object was drawn on
            // still has the UIDs its source files carry, and a system that
            // has those files shows the object on them.
            let on_disk = || {
                if !keep_uids {
                    return None;
                }
                study
                    .series
                    .iter()
                    .find(|s| s.uid == node.referenced_series_uid)
                    .and_then(|s| source_image_ref(s, &ctx.study_uid, &ctx.for_uid))
            };
            match same_for {
                Some(w) => w.image_ref(),
                None => match on_disk() {
                    Some(r) => {
                        warnings.push(format!(
                            "“{}” was exported without its image series; it references the \
                             images as its source files have them (the UIDs are kept), so a \
                             system shows it on the scan once it has those images",
                            node.label
                        ));
                        r
                    }
                    None => {
                        warnings.push(format!(
                            "“{}” was exported without its image series - it carries a frame \
                             of reference but no reference to the images, so a planning \
                             system will not show it on a scan until they are exported too",
                            node.label
                        ));
                        ImageRef::default()
                    }
                },
            }
        }
    };

    let name = unique_object_name(study, node);
    match (node.kind, node.format) {
        // Native: contours as RTSTRUCT.
        (ObjKind::Structures, StructFormat::RtStruct) => {
            let Some(ss) = study.structure_sets.get(node.index) else {
                return Ok(());
            };
            let mut relabelled = ss.clone();
            relabelled.label = node.description.trimmed().to_string();
            let mut o = dicom_export::build_rtstruct(
                &relabelled,
                ctx,
                series_number,
                node.sop_uid.trimmed(),
                &image,
            );
            dicom_export::apply(&mut o, ident);
            name_source(&mut o, study, node);
            dicom_export::put_str(
                &mut o,
                tags::SERIES_INSTANCE_UID,
                dicom_core::VR::UI,
                node.series_uid.trimmed(),
            );
            dicom_export::write_object(
                o,
                dicom_export::SOP_RTSTRUCT,
                &dir.join(format!("RS_{name}.dcm")),
            )?;
            *files += 1;
        }
        // Contours rasterised onto the image lattice and written as SEG.
        (ObjKind::Structures, StructFormat::Seg) => {
            let Some(ss) = study.structure_sets.get(node.index) else {
                return Ok(());
            };
            let Some(grid) = structure_grid(study, ss) else {
                warnings.push(format!(
                    "“{}” could not be written as SEG: a segmentation needs the voxel lattice \
                     of its image series, and that series is not loaded. It was written as \
                     RTSTRUCT instead",
                    node.label
                ));
                let mut o = dicom_export::build_rtstruct(
                    ss,
                    ctx,
                    series_number,
                    node.sop_uid.trimmed(),
                    &image,
                );
                dicom_export::apply(&mut o, ident);
                name_source(&mut o, study, node);
                dicom_export::write_object(
                    o,
                    dicom_export::SOP_RTSTRUCT,
                    &dir.join(format!("RS_{name}.dcm")),
                )?;
                *files += 1;
                return Ok(());
            };
            let mut ser = SegSeries::new(
                node.description.trimmed().to_string(),
                grid.clone(),
                image.series_uid.clone(),
                ctx.study_uid.clone(),
            );
            let mut empty = Vec::new();
            // The ROIs are rasterised in parallel, then filed in their order.
            let masks: Vec<Option<Vec<u8>>> = ss
                .rois
                .par_iter()
                .map(|roi| segmentation::rasterize_roi(&grid, roi))
                .collect();
            for (roi, mask) in ss.rois.iter().zip(masks) {
                match mask {
                    Some(mask) => ser.segs.push(Segmentation::from_mask(
                        roi.name.clone(),
                        roi.color,
                        grid.dims,
                        mask,
                    )),
                    None => empty.push(roi.name.clone()),
                }
            }
            if !empty.is_empty() {
                warnings.push(format!(
                    "“{}” as SEG: {} ROI(s) had no contour inside the image volume and were \
                     left out ({})",
                    node.label,
                    empty.len(),
                    empty.join(", ")
                ));
            }
            write_seg(
                study,
                &ser,
                ctx,
                ident,
                series_number,
                node,
                &image,
                dir,
                files,
                &name,
            )?;
        }
        // Native: masks as SEG.
        (ObjKind::Segmentation, StructFormat::Seg) => {
            let Some(sg) = study.seg_series.get(node.index) else {
                return Ok(());
            };
            let mut ser = sg.clone();
            ser.label = node.description.trimmed().to_string();
            write_seg(
                study,
                &ser,
                ctx,
                ident,
                series_number,
                node,
                &image,
                dir,
                files,
                &name,
            )?;
        }
        // Masks contoured and written as RTSTRUCT.
        (ObjKind::Segmentation, StructFormat::RtStruct) => {
            let Some(sg) = study.seg_series.get(node.index) else {
                return Ok(());
            };
            let mut ss = StructureSet {
                label: node.description.trimmed().to_string(),
                frame_of_reference_uid: ctx.for_uid.clone(),
                sop_instance_uid: node.sop_uid.trimmed().to_string(),
                series_instance_uid: node.series_uid.trimmed().to_string(),
                study_uid: ctx.study_uid.clone(),
                referenced_series_uid: image.series_uid.clone(),
                file_name: String::new(),
                locked: false,
                rois: Vec::new(),
            };
            for (i, seg) in sg.segs.iter().enumerate() {
                if seg.count == 0 {
                    continue;
                }
                ss.rois
                    .push(segmentation::mask_to_roi(seg, &sg.grid, i as i32 + 1));
            }
            if ss.rois.is_empty() {
                warnings.push(format!("“{}” is empty and was not written", node.label));
                return Ok(());
            }
            let mut o = dicom_export::build_rtstruct(
                &ss,
                ctx,
                series_number,
                node.sop_uid.trimmed(),
                &image,
            );
            dicom_export::apply(&mut o, ident);
            name_source(&mut o, study, node);
            dicom_export::put_str(
                &mut o,
                tags::SERIES_INSTANCE_UID,
                dicom_core::VR::UI,
                node.series_uid.trimmed(),
            );
            dicom_export::write_object(
                o,
                dicom_export::SOP_RTSTRUCT,
                &dir.join(format!("RS_{name}.dcm")),
            )?;
            *files += 1;
        }
        _ => {}
    }
    Ok(())
}

/// The file-name stem of a structure set or segmentation series: its label,
/// made safe - with its position added when another set or series of the
/// study carries the same label, since the objects are written side by side
/// and the second would silently replace the first (every phase of a 4D
/// group given a new set with one label, say).
fn unique_object_name(study: &LoadedStudy, node: &ObjNode) -> String {
    let base = safe(&node.label, "structures");
    let own = match node.kind {
        ObjKind::Segmentation => study.seg_series.get(node.index).map(|s| s.label.as_str()),
        _ => study
            .structure_sets
            .get(node.index)
            .map(|s| s.label.as_str()),
    };
    let Some(own) = own else {
        return base;
    };
    let key = safe(own, "structures");
    let same = study
        .structure_sets
        .iter()
        .map(|s| s.label.as_str())
        .chain(study.seg_series.iter().map(|s| s.label.as_str()))
        .filter(|l| safe(l, "structures") == key)
        .count();
    if same <= 1 {
        return base;
    }
    match node.kind {
        ObjKind::Segmentation => format!("{base}_seg{}", node.index + 1),
        _ => format!("{base}_{}", node.index + 1),
    }
}

/// Name what an RT object was read from ([`dicom_export::put_source`]):
/// a loaded object's own instance, when it was read from a file (a set
/// made in the viewer has a UID no file carries) and the export does not
/// write it under that same UID by hand.
fn name_source(o: &mut dicom_object::InMemDicomObject, study: &LoadedStudy, node: &ObjNode) {
    let uid = node.source_uid.trim();
    if uid.is_empty() || uid == node.sop_uid.trimmed() {
        return;
    }
    let class = match node.kind {
        ObjKind::Structures => match study.structure_sets.get(node.index) {
            Some(ss) if ss.read_from_file() => crate::sop::SOP_RTSTRUCT,
            _ => return,
        },
        ObjKind::Segmentation => match study.seg_series.get(node.index) {
            Some(sg) if !sg.file_name.is_empty() => crate::sop::SOP_SEG,
            _ => return,
        },
        ObjKind::Dose => crate::sop::SOP_RTDOSE,
        ObjKind::Plan => match study.plans.get(node.index) {
            Some(p) => dicom_export::plan_sop_class(p),
            None => return,
        },
        ObjKind::Planar | ObjKind::PlanarStructures => return,
    };
    dicom_export::put_source(o, class, uid);
}

#[allow(clippy::too_many_arguments)]
fn write_seg(
    study: &LoadedStudy,
    ser: &SegSeries,
    ctx: &dicom_export::Ctx,
    ident: &[(Tag, dicom_core::VR, String)],
    series_number: i64,
    node: &ObjNode,
    image: &ImageRef,
    dir: &Path,
    files: &mut usize,
    name: &str,
) -> Result<()> {
    if ser.segs.iter().all(|s| s.count == 0) {
        return Ok(());
    }
    let sop_uids: Vec<String> = image.slices.iter().map(|(u, _)| u.clone()).collect();
    let seg_ctx = dicomseg::SegWriteCtx {
        study_uid: &ctx.study_uid,
        for_uid: &ctx.for_uid,
        date: &ctx.date,
        time: &ctx.time,
        series_number,
        image_series_uid: &image.series_uid,
        image_sop_uids: &sop_uids,
        params: ctx.params,
        series_uid: "",
        series_description: "",
    };
    let mut o = dicomseg::build(ser, &seg_ctx);
    dicom_export::apply(&mut o, ident);
    name_source(&mut o, study, node);
    dicom_export::put_str(
        &mut o,
        tags::SOP_INSTANCE_UID,
        dicom_core::VR::UI,
        node.sop_uid.trimmed(),
    );
    dicom_export::put_str(
        &mut o,
        tags::SERIES_INSTANCE_UID,
        dicom_core::VR::UI,
        node.series_uid.trimmed(),
    );
    dicom_export::write_object(o, dicomseg::SOP_SEG, &dir.join(format!("SEG_{name}.dcm")))?;
    *files += 1;
    Ok(())
}

/// The lattice a structure set's contours are rasterised onto.
fn structure_grid(study: &LoadedStudy, ss: &StructureSet) -> Option<crate::volume::Grid> {
    if let Some(i) = study
        .series
        .iter()
        .position(|s| s.uid == ss.referenced_series_uid)
    {
        // The displayed volume is in memory; any other series is read for
        // its lattice from the slice headers alone.
        if i == study.active_series && !study.volume.is_empty() {
            return Some(study.volume.grid());
        }
        let se = &study.series[i];
        if !se.files.is_empty() {
            if let Ok(g) = crate::loader::series_grid(se) {
                return Some(g);
            }
        }
    }
    if !study.volume.is_empty() {
        return Some(study.volume.grid());
    }
    None
}

impl ExportPlan {
    /// Take the patient and study identity from [`ExportParams`] instead of
    /// from the data. Used by the whole-study convenience export, whose
    /// caller has only the params to say it with.
    pub fn adopt_params_identity(&mut self) {
        let get = |tag| self.params.value(tag).map(|s| s.to_string());
        let (pname, pid) = (get(tags::PATIENT_NAME), get(tags::PATIENT_ID));
        let (sid, sdesc, sdate) = (
            get(tags::STUDY_ID),
            get(tags::STUDY_DESCRIPTION),
            get(tags::STUDY_DATE),
        );
        let sdesc_off = self.params.value(tags::STUDY_DESCRIPTION).is_none();
        let series_desc = get(tags::SERIES_DESCRIPTION);
        for d in &mut self.workspaces {
            for p in &mut d.patients {
                if let Some(v) = &pname {
                    p.name.value = v.clone();
                }
                if let Some(v) = &pid {
                    p.id.value = v.clone();
                }
                for st in &mut p.studies {
                    if let Some(v) = &sid {
                        st.id.value = v.clone();
                    }
                    if let Some(v) = &sdesc {
                        st.description.value = v.clone();
                    }
                    if sdesc_off {
                        st.description.value = String::new();
                    }
                    if let Some(v) = &sdate {
                        st.date.value = v.clone();
                    }
                    for se in &mut st.series {
                        if let Some(v) = &series_desc {
                            se.description.value = v.clone();
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(label: &str) -> crate::rtstruct::StructureSet {
        crate::rtstruct::StructureSet {
            label: label.into(),
            frame_of_reference_uid: String::new(),
            sop_instance_uid: String::new(),
            series_instance_uid: String::new(),
            study_uid: "1.2.826.0.5.1".into(),
            referenced_series_uid: String::new(),
            file_name: "drawn-contours".into(),
            locked: false,
            rois: vec![crate::rtstruct::Roi {
                number: 1,
                name: "PTV".into(),
                color: [255, 0, 0],
                roi_type: String::new(),
                description: String::new(),
                contours: Vec::new(),
            }],
        }
    }

    /// A plan kept open across a tree's *Save as DICOM* still fits the
    /// studies until what they hold changes, and a rebuild keeps what was
    /// typed into it.
    #[test]
    fn a_plan_knows_when_the_studies_moved_on_and_keeps_what_was_typed() {
        let mut study = LoadedStudy::default();
        study.structure_sets.push(set("First"));
        let mut plan = ExportPlan::build(one_study(&study), ExportParams::for_study(&study));
        assert!(plan.matches(one_study(&study)), "its own studies");
        plan.workspaces[0].patients[0].name.value = "Typed^Name".into();
        plan.layout = Layout::Flat;
        plan.studies_mut().next().unwrap().objects[0]
            .description
            .value = "Renamed".into();

        study.structure_sets.push(set("Second"));
        assert!(!plan.matches(one_study(&study)), "a structure set more");
        let fresh = ExportPlan::build(one_study(&study), plan.params.clone());
        let kept = plan.carried_into(fresh);
        assert!(kept.matches(one_study(&study)));
        assert_eq!(kept.workspaces[0].patients[0].name.value, "Typed^Name");
        assert_eq!(kept.layout, Layout::Flat);
        let objects = &kept.studies().next().unwrap().objects;
        assert_eq!(objects.len(), 2);
        assert_eq!(
            objects[0].description.value, "Renamed",
            "the old set's field"
        );
        assert_ne!(objects[1].description.value, "Renamed");
    }
}
