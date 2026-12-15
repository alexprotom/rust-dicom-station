//! An MR in the posture model: as the first state of a prediction, and as
//! the image carried to the other position with its soft tissue laid on
//! that position's contours.
//!
//! **An MR as the first state** (plan row *supine MR only*). A posture
//! template ([`crate::posture::template`]) moves the bones it knows by
//! name, and a cohort of CTs names them its own way (`VB_L5`,
//! `Bone_Pelvic_L`); an MR's bones come from TotalSegmentator MR
//! (`total_mr`: `sacrum`, `hip_left`, `femur_left`; the levels from
//! `vertebrae_mr`), or from TotalSegmentator CT on a TotalSynth synthetic
//! CT of it (`sct`, written on the MR's grid in its frame, so its structure
//! set lies on the MR). [`predict_named`] reads the scan's names as the
//! template's ([`crate::posture::names`]) and runs
//! [`super::posture::predict`] on the scan as it is: the image the
//! prediction moves is the MR's own, and its second state is the MR in the
//! other position. Nothing else about the MR is special - patient only
//! clears outside its BODY to its lowest value, not to -1000; its tables'
//! mean values are in the scanner's numbers; a WEPL column on it reads
//! nothing that means a stopping power.
//!
//! **The soft tissue after the bones** (plan row *prostate / bladder*). The
//! model moves the bladder, the rectum and the prostate with the bones and
//! the residual, which keeps little of them (`docs/posture-model.md`, *What
//! it cannot represent*). When the state an image is carried to has them
//! contoured (the upright CT), [`refine_soft_tissue`] lays the carried
//! image's own contours of them onto that state's by a registration by
//! structures ([`crate::registration::shape`], as `register_structures`
//! with `refine` and a `start` runs it): each carried structure (its mask
//! carried to the state the way the image is) against the state's, by name
//! ([`crate::posture::names::canonical`]: `urinary_bladder` is `Bladder`),
//! no rigid stage - the bones placed them already - and a B-spline on their
//! distance maps, one structure at a time, each within its margin, the rest
//! of the image untouched. The result is a transform of the state's patient
//! coordinates that [`super::posture::carry_to_state_through`] takes before
//! the model, so each voxel of the carried image is still one interpolation
//! of the original. What it does not do: the grey values inside a bladder
//! that filled are the carried ones, stretched; and only structures
//! contoured on both the carried image and the state move.

use std::sync::Arc;

use anyhow::{bail, Context, Result};

use super::posture::{
    carry_to_state, predict, structure_set, PostureOutcome, PostureRequest, StateInput,
};
use crate::loader::LoadedStudy;
use crate::posture::names::{self, NameTable};
use crate::posture::template::Template;
use crate::posture::PostureModel;
use crate::progress::Progress;
use crate::registration::shape::{self, ShapeLine, ShapePair, ShapeRequest};
use crate::registration::{RegMethod, RegParams, RigidTransform, Transform3};
use crate::rtstruct::Roi;
use crate::segmentation;
use crate::volume::{Rescale, Volume};

// ---------------------------------------------------------------------------
// An MR (or any scan named its own way) as the first state of a prediction
// ---------------------------------------------------------------------------

/// The structure set of `study` that a state built on it reads
/// (`structure_set`: `None` for the one on the displayed series, else the
/// first), with its names read as the template's: renamed in place, and the
/// table saying what was. `None` when the study has no structure set.
pub fn rename_onto_template(
    study: &mut LoadedStudy,
    structure_set: Option<usize>,
    tmpl: &Template,
) -> Option<NameTable> {
    let si = set_of(study, structure_set)?;
    let ss = &mut study.structure_sets[si];
    let scan: Vec<String> = ss.rois.iter().map(|r| r.name.clone()).collect();
    let table = names::to_template(&scan, &names::of_template(tmpl));
    for roi in &mut ss.rois {
        let to = table.name_of(&roi.name).to_string();
        roi.name = to;
    }
    Some(table)
}

/// [`predict`] on a scan whose structures are named another way than the
/// template's: a copy of the study with its names read as the template's
/// ([`rename_onto_template`]; the image shared, not copied), predicted. The
/// renames are the first line of the model's provenance, and what could not
/// be read is among its warnings.
pub fn predict_named(
    state: &StateInput,
    tmpl: &Template,
    req: &PostureRequest,
    organs: bool,
    p: &Progress,
) -> Result<(PostureOutcome, NameTable)> {
    let mut study = state.study.clone();
    let table = rename_onto_template(&mut study, state.structure_set, tmpl)
        .context("a prediction needs the scan's structure set, with its bones contoured")?;
    let named = StateInput {
        label: state.label.clone(),
        study: &study,
        structure_set: state.structure_set,
        posture: state.posture,
    };
    // On failure, say what the names could not be read as: the usual reason
    // no bone is known is a spine contoured whole.
    let mut out = predict(&named, tmpl, req, organs, p)
        .map_err(|e| table.notes.iter().fold(e, |e, n| e.context(n.clone())))?;
    if !table.renames.is_empty() {
        out.model.provenance.insert(
            0,
            format!("structures read as the template's: {}", table.line()),
        );
    }
    out.warnings.extend(table.notes.iter().cloned());
    Ok((out, table))
}

fn set_of(study: &LoadedStudy, which: Option<usize>) -> Option<usize> {
    structure_set(&StateInput {
        label: String::new(),
        study,
        structure_set: which,
        posture: None,
    })
}

// ---------------------------------------------------------------------------
// The soft tissue of a carried image, onto the state's contours
// ---------------------------------------------------------------------------

/// The structures [`SoftTissue::default`] refines: the pelvis's organs that
/// fill, empty and slide, which the bones do not carry.
pub const SOFT_TISSUE: [&str; 3] = ["Bladder", "Rectum", "Prostate"];

/// What [`refine_soft_tissue`] lays onto the state's contours, and how.
#[derive(Clone)]
pub struct SoftTissue {
    /// The structures, by any spelling ([`names::canonical`]); each is
    /// refined when both the carried image and the state have it.
    pub structures: Vec<String>,
    /// The deformable stage of [`shape::register`]: a B-spline method and
    /// its effort.
    pub refine: RegParams,
    /// How far around each structure its correction reaches, mm.
    pub margin_mm: f64,
}

impl Default for SoftTissue {
    fn default() -> Self {
        // The workflow step's and the MCP tool's defaults for a refinement
        // by structures.
        let effort = super::params::ShapeRegParams::default().effort;
        SoftTissue {
            structures: SOFT_TISSUE.iter().map(|s| s.to_string()).collect(),
            refine: effort.params(RegMethod::ElastixBSpline),
            margin_mm: 10.0,
        }
    }
}

/// What [`refine_soft_tissue`] found.
pub struct SoftTissueFit {
    /// State `k`'s patient coordinates to where the carried image is read
    /// there: [`super::posture::carry_to_state_through`]'s `pre`.
    pub transform: Arc<Transform3>,
    /// Per structure: the carried image's name and the state's.
    pub pairs: Vec<(String, String)>,
    /// One line per structure ([`ShapeLine::line`]): the surface distance
    /// and the Dice after the bones and after the refinement.
    pub lines: Vec<ShapeLine>,
    /// Asked for, and not contoured on both.
    pub missing: Vec<String>,
}

impl SoftTissueFit {
    /// `soft tissue onto the state's contours: Bladder: 6.1 ▶ 0.8 mm, ...`.
    pub fn line(&self) -> String {
        format!(
            "soft tissue onto the state's contours: {}",
            self.lines
                .iter()
                .map(|l| l.line())
                .collect::<Vec<_>>()
                .join("; ")
        )
    }
}

/// The structure of `rois` that is `want` by name ([`names::canonical`]),
/// with contours.
fn find<'a>(rois: &'a [Roi], want: &str) -> Option<&'a Roi> {
    let key = names::canonical(want);
    rois.iter()
        .find(|r| !r.contours.is_empty() && names::canonical(&r.name) == key)
}

/// A mask on `vol`'s grid as an image of 0 and 1000, to be carried as the
/// image is.
fn mask_image(vol: &Volume, mask: &[u8]) -> Volume {
    Volume {
        data: mask
            .iter()
            .map(|&m| if m != 0 { 1000 } else { 0 })
            .collect(),
        rescale: Rescale::IDENTITY,
        dims: vol.dims,
        spacing: vol.spacing,
        origin: vol.origin,
        row_dir: vol.row_dir,
        col_dir: vol.col_dir,
        normal: vol.normal,
        frame_of_reference_uid: vol.frame_of_reference_uid.clone(),
        min_value: 0,
        max_value: 1000,
    }
}

/// The soft tissue of an image carried to state `k` ([`carry_to_state`]
/// with `to_other`) laid onto that state's own contours of it, after the
/// bones: see the module doc. `other` is the carried image's study with
/// the structure set `other_set` (`None`: the one on its displayed series,
/// else the first), `target` state `k`'s study with `target_set`.
#[allow(clippy::too_many_arguments)]
pub fn refine_soft_tissue(
    model: &PostureModel,
    other: &LoadedStudy,
    other_set: Option<usize>,
    to_other: &Transform3,
    k: usize,
    target: &LoadedStudy,
    target_set: Option<usize>,
    opts: &SoftTissue,
    p: &Progress,
) -> Result<SoftTissueFit> {
    if !matches!(
        opts.refine.method,
        RegMethod::ElastixBSpline | RegMethod::PlastimatchBSpline
    ) {
        bail!("the soft tissue is refined by a B-spline method");
    }
    let os = set_of(other, other_set)
        .map(|i| &other.structure_sets[i])
        .context("the carried image has no structure set: nothing of its soft tissue to lay")?;
    let ts = set_of(target, target_set)
        .map(|i| &target.structure_sets[i])
        .context("the state carried to has no structure set to lay the soft tissue onto")?;
    let mut found: Vec<(&Roi, &Roi)> = Vec::new();
    let mut missing = Vec::new();
    for want in &opts.structures {
        match (find(&os.rois, want), find(&ts.rois, want)) {
            (Some(a), Some(b)) if !found.iter().any(|(x, _)| x.name == a.name) => {
                found.push((a, b))
            }
            (Some(_), Some(_)) => {}
            _ => missing.push(want.clone()),
        }
    }
    if found.is_empty() {
        bail!(
            "none of {} is contoured on both the carried image and the state carried to",
            opts.structures.join(", ")
        );
    }
    let for_uid = target.volume.frame_of_reference_uid.clone();
    p.set("Carrying the image and its soft tissue");
    let moving = carry_to_state(model, &other.volume, to_other, k, &for_uid)?;
    let (ogrid, tgrid) = (other.volume.grid(), target.volume.grid());
    let mut pairs = Vec::with_capacity(found.len());
    for (a, b) in &found {
        if p.cancelled() {
            bail!("soft tissue {}", crate::progress::CANCELLED);
        }
        let m = segmentation::rasterize_roi(&ogrid, a)
            .with_context(|| format!("'{}' is empty on the carried image", a.name))?;
        let carried = carry_to_state(model, &mask_image(&other.volume, &m), to_other, k, &for_uid)?;
        let fixed = segmentation::rasterize_roi(&tgrid, b)
            .with_context(|| format!("'{}' is empty on the state", b.name))?;
        pairs.push(ShapePair {
            name: if a.name.trim().eq_ignore_ascii_case(b.name.trim()) {
                b.name.clone()
            } else {
                format!("{} / {}", b.name, a.name)
            },
            color: b.color,
            weight: 1.0,
            fixed,
            moving: carried.data.iter().map(|&v| u8::from(v >= 500)).collect(),
        });
    }
    let req = ShapeRequest {
        pairs,
        // The bones placed them: no rigid stage, a local correction each.
        start: Some(Arc::new(Transform3::rigid_only(RigidTransform::identity(
            crate::geometry::Vec3::ZERO,
        )))),
        refine: Some(opts.refine.clone()),
        margin_mm: opts.margin_mm.clamp(0.0, 60.0),
        ..ShapeRequest::default()
    };
    let out = shape::register(&target.volume, &moving, &req, p)
        .context("laying the soft tissue onto the state's contours")?;
    Ok(SoftTissueFit {
        transform: out.result.transform,
        pairs: found
            .iter()
            .map(|(a, b)| (a.name.clone(), b.name.clone()))
            .collect(),
        lines: out.report.lines,
        missing,
    })
}
