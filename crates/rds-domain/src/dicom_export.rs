//! Export a loaded (or simulated) study as a set of DICOM files:
//! one CT Image Storage file per slice plus RTSTRUCT / RTDOSE / RTPLAN
//! objects, written with `dicom-rs` (Explicit VR Little Endian).
//!
//! The exported objects carry everything this application models (geometry,
//! HU values, contours with colors and types, dose grids with scaling, plan
//! prescription/beams/isocenters). They round-trip through this viewer and
//! standard tooling such as pydicom; they are QA/research exports, not
//! guaranteed-complete clinical IODs.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use dicom_core::value::{PrimitiveValue, Value, C};
use dicom_core::{DataElement, Length, Tag, VR};
use dicom_dictionary_std::tags;
use dicom_object::meta::FileMetaTableBuilder;
use dicom_object::InMemDicomObject;

use crate::dicomseg;
use crate::geometry::Vec3;
use crate::loader::LoadedStudy;
use crate::progress::Progress;

pub use crate::sop::{
    SOP_CT, SOP_DEFORMABLE_REG, SOP_DETACHED_STUDY, SOP_MR, SOP_RTDOSE, SOP_RTIMAGE, SOP_RTIONPLAN,
    SOP_RTPLAN, SOP_RTSTRUCT, SOP_SPATIAL_REG,
};
const EXPLICIT_VR_LE: &str = "1.2.840.10008.1.2.1";

static UID_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Generate a unique UID under the UUID-derived `2.25.` root.
pub fn new_uid() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let n = UID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("2.25.{}{:04}", nanos, n % 10000)
}

// ---------------------------------------------------------------------------
// Small element helpers (shared with `gen_test_data`)
// ---------------------------------------------------------------------------

pub(crate) fn put_str(o: &mut InMemDicomObject, tag: Tag, vr: VR, v: impl Into<String>) {
    o.put(DataElement::new(tag, vr, PrimitiveValue::Str(v.into())));
}

pub(crate) fn put_strs(o: &mut InMemDicomObject, tag: Tag, vr: VR, vals: &[String]) {
    o.put(DataElement::new(
        tag,
        vr,
        PrimitiveValue::Strs(C::from_vec(vals.to_vec())),
    ));
}

pub(crate) fn put_us(o: &mut InMemDicomObject, tag: Tag, v: u16) {
    o.put(DataElement::new(tag, VR::US, PrimitiveValue::from(v)));
}

pub(crate) fn put_ds(o: &mut InMemDicomObject, tag: Tag, vals: &[f64]) {
    let s: Vec<String> = vals.iter().map(|v| fmt_ds(*v)).collect();
    put_strs(o, tag, VR::DS, &s);
}

pub(crate) fn put_is(o: &mut InMemDicomObject, tag: Tag, v: i64) {
    put_str(o, tag, VR::IS, v.to_string());
}

pub(crate) fn put_seq(o: &mut InMemDicomObject, tag: Tag, items: Vec<InMemDicomObject>) {
    o.put(DataElement::new(
        tag,
        VR::SQ,
        Value::new_sequence(items, Length::UNDEFINED),
    ));
}

/// DICOM DS: max 16 bytes; use a compact fixed-point representation.
pub(crate) fn fmt_ds(v: f64) -> String {
    let s = format!("{v:.6}");
    let s = s.trim_end_matches('0').trim_end_matches('.').to_string();
    if s.is_empty() || s == "-" {
        "0".into()
    } else {
        s
    }
}

/// DICOM DS with as many significant digits as its 16 bytes hold: what a
/// rescale slope, a matrix entry or a geometry attribute needs to read back
/// as written.
pub(crate) fn fmt_ds_exact(v: f64) -> String {
    if !v.is_finite() {
        return "0".into();
    }
    let plain = format!("{v}");
    if plain.len() <= 16 {
        return plain;
    }
    for prec in (1..=15).rev() {
        let s = format!("{v:.prec$e}");
        if s.len() <= 16 {
            return s;
        }
    }
    fmt_ds(v)
}

pub(crate) fn put_ds_exact(o: &mut InMemDicomObject, tag: Tag, vals: &[f64]) {
    let s: Vec<String> = vals.iter().map(|v| fmt_ds_exact(*v)).collect();
    put_strs(o, tag, VR::DS, &s);
}

pub fn today() -> (String, String) {
    // Days since epoch → Y/M/D (proleptic Gregorian, civil algorithm).
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86400) as i64;
    let rem = secs % 86400;
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (
        format!("{:04}{:02}{:02}", y, m, d),
        format!("{:02}{:02}{:02}", rem / 3600, (rem % 3600) / 60, rem % 60),
    )
}

// ---------------------------------------------------------------------------
// Export parameters (the editable DICOM attributes of *File ▶ Export*)
// ---------------------------------------------------------------------------

/// One patient / study / equipment attribute written into every exported
/// object. Values are pre-filled from the loaded study and can be edited in
/// the export dialog before the files are written.
#[derive(Clone)]
pub struct ExportField {
    pub tag: Tag,
    pub name: &'static str,
    pub vr: VR,
    /// The value that will be written (empty ⇒ zero-length element).
    pub value: String,
    /// What the study itself carried - the dialog's “↺” restores it.
    pub suggested: String,
    /// Unchecked rows are skipped entirely (the tag is not written).
    pub enabled: bool,
}

/// Everything the export dialog can influence.
#[derive(Clone)]
pub struct ExportParams {
    pub fields: Vec<ExportField>,
    /// Keep the study's Frame of Reference UID, so the export stays spatially
    /// linked to its source; otherwise a fresh one is generated.
    pub keep_frame_of_reference: bool,
}

impl ExportParams {
    /// Defaults for `study`: identity and description tags taken from the
    /// study itself, dates/times from the current clock where the study has
    /// none, equipment tags naming this application.
    pub fn for_study(study: &LoadedStudy) -> Self {
        let (date, time) = today();
        let f = |tag, name, vr, value: String| ExportField {
            tag,
            name,
            vr,
            suggested: value.clone(),
            value,
            enabled: true,
        };
        let series_desc = study
            .series
            .get(study.active_series)
            .map(|s| s.description.clone())
            .unwrap_or_default();
        let study_date = if study.meta.study_date.trim().is_empty() {
            date
        } else {
            study.meta.study_date.trim().to_string()
        };
        ExportParams {
            fields: vec![
                f(
                    tags::PATIENT_NAME,
                    "PatientName",
                    VR::PN,
                    study.meta.patient_name.clone(),
                ),
                f(
                    tags::PATIENT_ID,
                    "PatientID",
                    VR::LO,
                    study.meta.patient_id.clone(),
                ),
                f(
                    tags::PATIENT_BIRTH_DATE,
                    "PatientBirthDate",
                    VR::DA,
                    String::new(),
                ),
                f(tags::PATIENT_SEX, "PatientSex", VR::CS, "O".into()),
                f(tags::STUDY_ID, "StudyID", VR::SH, "1".into()),
                f(
                    tags::STUDY_DESCRIPTION,
                    "StudyDescription",
                    VR::LO,
                    study.meta.study_description.clone(),
                ),
                f(tags::STUDY_DATE, "StudyDate", VR::DA, study_date),
                f(tags::STUDY_TIME, "StudyTime", VR::TM, time),
                f(
                    tags::ACCESSION_NUMBER,
                    "AccessionNumber",
                    VR::SH,
                    String::new(),
                ),
                f(
                    tags::REFERRING_PHYSICIAN_NAME,
                    "ReferringPhysicianName",
                    VR::PN,
                    String::new(),
                ),
                f(
                    tags::SERIES_DESCRIPTION,
                    "SeriesDescription",
                    VR::LO,
                    series_desc,
                ),
                f(
                    tags::INSTITUTION_NAME,
                    "InstitutionName",
                    VR::LO,
                    String::new(),
                ),
                f(tags::STATION_NAME, "StationName", VR::SH, String::new()),
                f(
                    tags::MANUFACTURER,
                    "Manufacturer",
                    VR::LO,
                    "rust-dicom-station".into(),
                ),
                f(
                    tags::MANUFACTURER_MODEL_NAME,
                    "ManufacturerModelName",
                    VR::LO,
                    "DICOM export".into(),
                ),
            ],
            keep_frame_of_reference: true,
        }
    }

    /// The value that will be written for `tag` (`None` when the row is off).
    pub fn value(&self, tag: Tag) -> Option<&str> {
        self.fields
            .iter()
            .find(|f| f.tag == tag && f.enabled)
            .map(|f| f.value.trim())
    }

    /// A copy with `tags` switched off.
    ///
    /// The selective exporter writes patient name, study description and the
    /// rest per node, where they belong; this is how it stops the run-wide
    /// table from writing them a second time.
    pub fn without(&self, tags: &[Tag]) -> ExportParams {
        let mut out = self.clone();
        for f in &mut out.fields {
            if tags.contains(&f.tag) {
                f.enabled = false;
            }
        }
        out
    }

    /// Write every enabled field except SeriesDescription, which is a
    /// per-series attribute and only belongs on the image series.
    pub(crate) fn write_common(&self, o: &mut InMemDicomObject) {
        for f in self.fields.iter().filter(|f| f.enabled) {
            if f.tag == tags::SERIES_DESCRIPTION {
                continue;
            }
            put_str(o, f.tag, f.vr, f.value.trim());
        }
    }
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

pub(crate) struct Ctx<'a> {
    pub study_uid: String,
    pub for_uid: String,
    /// Date / time stamped on the RT objects - the StudyDate / StudyTime
    /// fields of `params` when set, today otherwise.
    pub date: String,
    pub time: String,
    pub params: &'a ExportParams,
}

// ---------------------------------------------------------------------------
// The link between an RT object and the images it was drawn on
// ---------------------------------------------------------------------------

/// The image series an RT object is filed against.
///
/// A structure set that names nothing but a Frame of Reference is what
/// "losing the link to the CT" looks like: a TPS follows
/// *ReferencedFrameOfReference ▶ RTReferencedStudy ▶ RTReferencedSeries*, and
/// the *ContourImage* of each contour, to decide which scan a set of contours
/// belongs on. Frame of reference alone is a hint, not a reference, and most
/// systems will not draw on it.
///
/// This carries everything needed to write that chain: the identifiers of the
/// image series **as they are being written**, and one entry per slice so a
/// contour can name the image it lies on.
#[derive(Clone, Default)]
pub struct ImageRef {
    /// Series Instance UID of the image series, as written.
    pub series_uid: String,
    /// Study Instance UID of that series, as written.
    pub study_uid: String,
    /// SOP Class UID of the slices (CT Image Storage, MR Image Storage, ...).
    pub sop_class: String,
    /// One entry per slice: SOP Instance UID and position along `normal`, mm.
    pub slices: Vec<(String, f64)>,
    /// Unit normal of the image plane, to project a contour onto the slice
    /// axis.
    pub normal: Vec3,
    /// Slice spacing (mm). Half of it is the contour-to-slice tolerance.
    pub spacing: f64,
}

impl ImageRef {
    /// Whether an image series is known at all. When it is not, the RT object
    /// still gets its Frame of Reference, and the caller is expected to say
    /// so in a warning.
    pub fn is_known(&self) -> bool {
        !self.series_uid.is_empty()
    }

    /// Position of `p` along the slice axis.
    fn axis(&self, p: Vec3) -> f64 {
        p.dot(self.normal)
    }

    /// The slice a contour at `z` (already projected) lies on.
    fn slice_at(&self, z: f64) -> Option<&str> {
        let tol = (self.spacing.abs() * 0.5).max(0.05);
        self.slices
            .iter()
            .map(|(uid, pos)| (uid, (pos - z).abs()))
            .filter(|(_, d)| *d <= tol)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(uid, _)| uid.as_str())
    }

    /// One item of a Contour Image Sequence.
    fn image_item(&self, sop_uid: &str) -> InMemDicomObject {
        let mut o = InMemDicomObject::new_empty();
        put_str(
            &mut o,
            tags::REFERENCED_SOP_CLASS_UID,
            VR::UI,
            if self.sop_class.is_empty() {
                SOP_CT
            } else {
                &self.sop_class
            },
        );
        put_str(&mut o, tags::REFERENCED_SOP_INSTANCE_UID, VR::UI, sop_uid);
        o
    }

    /// `RTReferencedStudySequence`, the middle link of the chain. Empty when
    /// no image series is known.
    fn rt_referenced_study(&self, fallback_study: &str) -> Option<InMemDicomObject> {
        if !self.is_known() {
            return None;
        }
        let mut series = InMemDicomObject::new_empty();
        put_str(
            &mut series,
            tags::SERIES_INSTANCE_UID,
            VR::UI,
            self.series_uid.clone(),
        );
        if !self.slices.is_empty() {
            put_seq(
                &mut series,
                tags::CONTOUR_IMAGE_SEQUENCE,
                self.slices
                    .iter()
                    .map(|(uid, _)| self.image_item(uid))
                    .collect(),
            );
        }
        let mut study = InMemDicomObject::new_empty();
        put_str(
            &mut study,
            tags::REFERENCED_SOP_CLASS_UID,
            VR::UI,
            SOP_DETACHED_STUDY,
        );
        put_str(
            &mut study,
            tags::REFERENCED_SOP_INSTANCE_UID,
            VR::UI,
            if self.study_uid.is_empty() {
                fallback_study
            } else {
                &self.study_uid
            },
        );
        put_seq(
            &mut study,
            tags::RT_REFERENCED_SERIES_SEQUENCE,
            vec![series],
        );
        Some(study)
    }
}

fn common_elements(o: &mut InMemDicomObject, ctx: &Ctx, modality: &str) {
    put_str(o, tags::SPECIFIC_CHARACTER_SET, VR::CS, "ISO_IR 100");
    ctx.params.write_common(o);
    put_str(o, tags::STUDY_INSTANCE_UID, VR::UI, ctx.study_uid.clone());
    put_str(o, tags::MODALITY, VR::CS, modality);
}

/// Overwrite a handful of attributes on a freshly built object.
///
/// The identity of a study - who the patient is, which study this is - is a
/// property of the export as a whole and is decided by the plan, not by the
/// builder of any one object. An empty value removes the tag.
pub(crate) fn apply(o: &mut InMemDicomObject, set: &[(Tag, VR, String)]) {
    for (tag, vr, value) in set {
        if value.is_empty() {
            o.remove_element(*tag);
        } else {
            put_str(o, *tag, *vr, value.clone());
        }
    }
}

/// Name the object an RT object was written from: Source Instance Sequence
/// (0042,0013) with its class and instance, and a Derivation Description.
/// An object the station writes anew carries UIDs of its own, and this is
/// how it still says where it came from.
pub(crate) fn put_source(o: &mut InMemDicomObject, class: &str, uid: &str) {
    let mut item = InMemDicomObject::new_empty();
    put_str(&mut item, tags::REFERENCED_SOP_CLASS_UID, VR::UI, class);
    put_str(&mut item, tags::REFERENCED_SOP_INSTANCE_UID, VR::UI, uid);
    put_seq(o, tags::SOURCE_INSTANCE_SEQUENCE, vec![item]);
    put_str(
        o,
        tags::DERIVATION_DESCRIPTION,
        VR::ST,
        format!(
            "Written by Rust DICOM Station {} from {uid}",
            env!("CARGO_PKG_VERSION")
        ),
    );
}

pub(crate) fn write_object(obj: InMemDicomObject, sop_class: &str, path: &Path) -> Result<()> {
    crate::pathlen::check(path)?;
    let file_obj = obj
        .with_meta(
            FileMetaTableBuilder::new()
                .transfer_syntax(EXPLICIT_VR_LE)
                .media_storage_sop_class_uid(sop_class),
        )
        .context("build file meta")?;
    file_obj
        .write_to_file(path)
        .with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

/// Build the RTSTRUCT object for one structure set.
///
/// Split out of [`export_study`] so the archive can write the same object
/// against the study it already belongs to (`export_derived`) instead of the
/// fresh one a full export invents.
pub(crate) fn build_rtstruct(
    ss: &crate::rtstruct::StructureSet,
    ctx: &Ctx,
    series_number: i64,
    sop_uid: &str,
    image: &ImageRef,
) -> InMemDicomObject {
    let series = SeriesIdent {
        series_uid: new_uid(),
        series_number,
        description: String::new(),
    };
    build_rtstruct_in(ss, ctx, &series, sop_uid, image)
}

/// [`build_rtstruct`] into a series decided by the caller: its Series
/// Instance UID (empty: a new one), number and Series Description (written
/// when not empty).
pub(crate) fn build_rtstruct_in(
    ss: &crate::rtstruct::StructureSet,
    ctx: &Ctx,
    series: &SeriesIdent,
    sop_uid: &str,
    image: &ImageRef,
) -> InMemDicomObject {
    let mut o = InMemDicomObject::new_empty();
    common_elements(&mut o, ctx, "RTSTRUCT");
    put_str(&mut o, tags::SOP_CLASS_UID, VR::UI, SOP_RTSTRUCT);
    put_str(&mut o, tags::SOP_INSTANCE_UID, VR::UI, sop_uid.to_string());
    put_str(
        &mut o,
        tags::SERIES_INSTANCE_UID,
        VR::UI,
        if series.series_uid.is_empty() {
            new_uid()
        } else {
            series.series_uid.clone()
        },
    );
    put_is(&mut o, tags::SERIES_NUMBER, series.series_number);
    if !series.description.trim().is_empty() {
        put_str(
            &mut o,
            tags::SERIES_DESCRIPTION,
            VR::LO,
            truncate(series.description.trim(), 64),
        );
    }
    put_str(
        &mut o,
        tags::STRUCTURE_SET_LABEL,
        VR::SH,
        truncate(&ss.label, 16),
    );
    put_str(&mut o, tags::STRUCTURE_SET_DATE, VR::DA, ctx.date.clone());
    put_str(&mut o, tags::STRUCTURE_SET_TIME, VR::TM, ctx.time.clone());
    // A locked set is an approved one: the flag is the standard's own, so a
    // set locked here opens read-only in the next system too.
    put_str(
        &mut o,
        tags::APPROVAL_STATUS,
        VR::CS,
        if ss.locked { "APPROVED" } else { "UNAPPROVED" }.to_string(),
    );

    // Referenced frame of reference, and through it the study and the image
    // series the contours were drawn on. Without the two inner sequences a
    // TPS has no way to bind this set to a scan (see [`ImageRef`]).
    let mut rfr = InMemDicomObject::new_empty();
    put_str(
        &mut rfr,
        tags::FRAME_OF_REFERENCE_UID,
        VR::UI,
        ctx.for_uid.clone(),
    );
    if let Some(study) = image.rt_referenced_study(&ctx.study_uid) {
        put_seq(&mut rfr, tags::RT_REFERENCED_STUDY_SEQUENCE, vec![study]);
    }
    put_seq(
        &mut o,
        tags::REFERENCED_FRAME_OF_REFERENCE_SEQUENCE,
        vec![rfr],
    );

    let mut ssr = Vec::new();
    let mut rcs = Vec::new();
    let mut obs = Vec::new();
    for roi in &ss.rois {
        let mut s = InMemDicomObject::new_empty();
        put_is(&mut s, tags::ROI_NUMBER, roi.number as i64);
        put_str(
            &mut s,
            tags::REFERENCED_FRAME_OF_REFERENCE_UID,
            VR::UI,
            ctx.for_uid.clone(),
        );
        put_str(&mut s, tags::ROI_NAME, VR::LO, roi.name.clone());
        // A derived structure keeps its recipe here, which is what lets it
        // still be derived after a round trip through another system.
        if !roi.description.is_empty() {
            put_str(
                &mut s,
                tags::ROI_DESCRIPTION,
                VR::ST,
                roi.description.clone(),
            );
        }
        put_str(&mut s, tags::ROI_GENERATION_ALGORITHM, VR::CS, "AUTOMATIC");
        ssr.push(s);

        let mut rc = InMemDicomObject::new_empty();
        put_is(&mut rc, tags::REFERENCED_ROI_NUMBER, roi.number as i64);
        put_strs(
            &mut rc,
            tags::ROI_DISPLAY_COLOR,
            VR::IS,
            &[
                roi.color[0].to_string(),
                roi.color[1].to_string(),
                roi.color[2].to_string(),
            ],
        );
        let mut contours = Vec::with_capacity(roi.contours.len());
        for c in &roi.contours {
            let mut co = InMemDicomObject::new_empty();
            // The image this contour was drawn on. A planar contour lies in
            // one slice, so its mean position along the slice axis picks it.
            if !c.points.is_empty() {
                let z =
                    c.points.iter().map(|p| image.axis(*p)).sum::<f64>() / c.points.len() as f64;
                if let Some(uid) = image.slice_at(z) {
                    let item = image.image_item(uid);
                    put_seq(&mut co, tags::CONTOUR_IMAGE_SEQUENCE, vec![item]);
                }
            }
            put_str(
                &mut co,
                tags::CONTOUR_GEOMETRIC_TYPE,
                VR::CS,
                c.geometric_type.clone(),
            );
            put_is(
                &mut co,
                tags::NUMBER_OF_CONTOUR_POINTS,
                c.points.len() as i64,
            );
            let data: Vec<String> = c
                .points
                .iter()
                .flat_map(|p| [fmt_ds(p.x), fmt_ds(p.y), fmt_ds(p.z)])
                .collect();
            put_strs(&mut co, tags::CONTOUR_DATA, VR::DS, &data);
            contours.push(co);
        }
        put_seq(&mut rc, tags::CONTOUR_SEQUENCE, contours);
        rcs.push(rc);

        let mut ob = InMemDicomObject::new_empty();
        put_is(&mut ob, tags::OBSERVATION_NUMBER, roi.number as i64);
        put_is(&mut ob, tags::REFERENCED_ROI_NUMBER, roi.number as i64);
        put_str(
            &mut ob,
            tags::RTROI_INTERPRETED_TYPE,
            VR::CS,
            roi.roi_type.clone(),
        );
        put_str(&mut ob, tags::ROI_INTERPRETER, VR::PN, "");
        obs.push(ob);
    }
    put_seq(&mut o, tags::STRUCTURE_SET_ROI_SEQUENCE, ssr);
    put_seq(&mut o, tags::ROI_CONTOUR_SEQUENCE, rcs);
    put_seq(&mut o, tags::RTROI_OBSERVATIONS_SEQUENCE, obs);

    o
}

// ---------------------------------------------------------------------------
// Object builders
//
// One builder per object kind, so the whole-study export below and the
// selective runner in `crate::export` write byte-identical objects and there
// is only one place where a cross-reference can be got wrong.
// ---------------------------------------------------------------------------

/// One CT / MR slice rendered from the reconstructed voxels.
///
/// Used for a series the application invented (a simulation, a resampled
/// volume). A series that still has its source files is copied instead, by
/// [`copy_patched`], which keeps everything this rendering cannot.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_image_slice(
    vol: &crate::volume::Volume,
    k: usize,
    ctx: &Ctx,
    modality: &str,
    sop_uid: &str,
    series_uid: &str,
    series_number: i64,
    series_desc: Option<&str>,
    window: (f32, f32),
) -> InMemDicomObject {
    let [nx, ny, _] = vol.dims;
    let mut o = InMemDicomObject::new_empty();
    common_elements(&mut o, ctx, modality);
    put_str(&mut o, tags::SOP_CLASS_UID, VR::UI, SOP_CT);
    put_str(&mut o, tags::SOP_INSTANCE_UID, VR::UI, sop_uid);
    put_str(&mut o, tags::SERIES_INSTANCE_UID, VR::UI, series_uid);
    put_is(&mut o, tags::SERIES_NUMBER, series_number);
    if let Some(d) = series_desc {
        put_str(&mut o, tags::SERIES_DESCRIPTION, VR::LO, d);
    }
    put_is(&mut o, tags::INSTANCE_NUMBER, k as i64 + 1);
    put_str(
        &mut o,
        tags::FRAME_OF_REFERENCE_UID,
        VR::UI,
        ctx.for_uid.clone(),
    );
    put_str(&mut o, tags::POSITION_REFERENCE_INDICATOR, VR::LO, "");
    let ipp = vol.voxel_to_patient(0.0, 0.0, k as f64);
    put_ds(&mut o, tags::IMAGE_POSITION_PATIENT, &[ipp.x, ipp.y, ipp.z]);
    put_ds(
        &mut o,
        tags::IMAGE_ORIENTATION_PATIENT,
        &[
            vol.row_dir.x,
            vol.row_dir.y,
            vol.row_dir.z,
            vol.col_dir.x,
            vol.col_dir.y,
            vol.col_dir.z,
        ],
    );
    // PixelSpacing = [between rows, between columns].
    put_ds(
        &mut o,
        tags::PIXEL_SPACING,
        &[vol.spacing[1], vol.spacing[0]],
    );
    put_ds(&mut o, tags::SLICE_THICKNESS, &[vol.spacing[2]]);
    put_us(&mut o, tags::ROWS, ny as u16);
    put_us(&mut o, tags::COLUMNS, nx as u16);
    put_us(&mut o, tags::BITS_ALLOCATED, 16);
    put_us(&mut o, tags::BITS_STORED, 16);
    put_us(&mut o, tags::HIGH_BIT, 15);
    put_us(&mut o, tags::PIXEL_REPRESENTATION, 1); // signed: the stored i16 as they are
    put_us(&mut o, tags::SAMPLES_PER_PIXEL, 1);
    put_str(
        &mut o,
        tags::PHOTOMETRIC_INTERPRETATION,
        VR::CS,
        "MONOCHROME2",
    );
    // The volume's own map: slope 1 / intercept 0 for whole units (HU), the
    // file's finer steps where the loader kept them (a proton CT's RSP),
    // so what is written reads back exactly. Such a volume's unit is not
    // known here: `US` (unspecified) until the caller names it
    // ([`unit_of_written`]).
    put_ds_exact(&mut o, tags::RESCALE_INTERCEPT, &[vol.rescale.intercept]);
    put_ds_exact(&mut o, tags::RESCALE_SLOPE, &[vol.rescale.slope]);
    let unit = if vol.rescale.is_identity() {
        "HU"
    } else {
        "US"
    };
    put_str(&mut o, tags::RESCALE_TYPE, VR::LO, unit);
    put_ds(&mut o, tags::WINDOW_CENTER, &[window.0 as f64]);
    put_ds(&mut o, tags::WINDOW_WIDTH, &[window.1 as f64]);

    let base = k * nx * ny;
    let words: Vec<u16> = vol.data[base..base + nx * ny]
        .iter()
        .map(|&v| v as u16)
        .collect();
    o.put(DataElement::new(
        tags::PIXEL_DATA,
        VR::OW,
        PrimitiveValue::U16(C::from_vec(words)),
    ));
    o
}

/// The Rescale Type to write over [`build_image_slice`]'s for a volume made
/// from (or rendered of) `source`: the source's own where the volume is in
/// its stored units (not whole units) and the source names one (`RSP`).
/// `None`: keep what the builder wrote.
pub(crate) fn unit_of_written(
    vol: &crate::volume::Volume,
    source: &crate::loader::SeriesInfo,
) -> Option<String> {
    let t = source.rescale_type.trim();
    (!vol.rescale.is_identity() && !t.is_empty()).then(|| t.to_string())
}

/// An RT Dose object. `plan_ref` is the SOP Instance UID of the plan as it is
/// being written, so the dose still points at *this* export's plan.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_dose(
    d: &crate::rtdose::DoseGrid,
    ctx: &Ctx,
    sop_uid: &str,
    series_uid: &str,
    series_number: i64,
    plan_ref: Option<(&str, &str)>,
) -> InMemDicomObject {
    let [dnx, dny, dnf] = d.dims;
    let scaling = (d.max_dose as f64 / 60000.0).max(1e-9);
    let mut o = InMemDicomObject::new_empty();
    common_elements(&mut o, ctx, "RTDOSE");
    put_str(&mut o, tags::SOP_CLASS_UID, VR::UI, SOP_RTDOSE);
    put_str(&mut o, tags::SOP_INSTANCE_UID, VR::UI, sop_uid);
    put_str(&mut o, tags::SERIES_INSTANCE_UID, VR::UI, series_uid);
    put_is(&mut o, tags::SERIES_NUMBER, series_number);
    put_str(
        &mut o,
        tags::FRAME_OF_REFERENCE_UID,
        VR::UI,
        ctx.for_uid.clone(),
    );
    put_str(&mut o, tags::POSITION_REFERENCE_INDICATOR, VR::LO, "");
    put_ds(
        &mut o,
        tags::IMAGE_POSITION_PATIENT,
        &[d.origin.x, d.origin.y, d.origin.z],
    );
    put_ds(
        &mut o,
        tags::IMAGE_ORIENTATION_PATIENT,
        &[
            d.row_dir.x,
            d.row_dir.y,
            d.row_dir.z,
            d.col_dir.x,
            d.col_dir.y,
            d.col_dir.z,
        ],
    );
    put_ds(&mut o, tags::PIXEL_SPACING, &[d.spacing[1], d.spacing[0]]);
    put_us(&mut o, tags::ROWS, dny as u16);
    put_us(&mut o, tags::COLUMNS, dnx as u16);
    put_is(&mut o, tags::NUMBER_OF_FRAMES, dnf as i64);
    o.put(DataElement::new(
        tags::FRAME_INCREMENT_POINTER,
        VR::AT,
        PrimitiveValue::from(tags::GRID_FRAME_OFFSET_VECTOR),
    ));
    put_ds(&mut o, tags::GRID_FRAME_OFFSET_VECTOR, &d.offsets);
    put_us(&mut o, tags::BITS_ALLOCATED, 16);
    put_us(&mut o, tags::BITS_STORED, 16);
    put_us(&mut o, tags::HIGH_BIT, 15);
    put_us(&mut o, tags::PIXEL_REPRESENTATION, 0);
    put_us(&mut o, tags::SAMPLES_PER_PIXEL, 1);
    put_str(
        &mut o,
        tags::PHOTOMETRIC_INTERPRETATION,
        VR::CS,
        "MONOCHROME2",
    );
    put_str(&mut o, tags::DOSE_UNITS, VR::CS, d.units.clone());
    put_str(
        &mut o,
        tags::DOSE_TYPE,
        VR::CS,
        if d.dose_type.is_empty() {
            "PHYSICAL"
        } else {
            &d.dose_type
        },
    );
    put_str(
        &mut o,
        tags::DOSE_SUMMATION_TYPE,
        VR::CS,
        if d.summation_type.is_empty() {
            "PLAN"
        } else {
            &d.summation_type
        },
    );
    put_ds(&mut o, tags::DOSE_GRID_SCALING, &[scaling]);
    if let Some((sop_class, uid)) = plan_ref {
        let mut rp = InMemDicomObject::new_empty();
        put_str(&mut rp, tags::REFERENCED_SOP_CLASS_UID, VR::UI, sop_class);
        put_str(&mut rp, tags::REFERENCED_SOP_INSTANCE_UID, VR::UI, uid);
        put_seq(&mut o, tags::REFERENCED_RT_PLAN_SEQUENCE, vec![rp]);
    }
    let words: Vec<u16> = d
        .data
        .iter()
        .map(|&v| ((v as f64 / scaling).round().clamp(0.0, 65535.0)) as u16)
        .collect();
    o.put(DataElement::new(
        tags::PIXEL_DATA,
        VR::OW,
        PrimitiveValue::U16(C::from_vec(words)),
    ));
    o
}

/// Whether a plan is an ion plan, which decides its SOP class and the tags
/// its beams and control points live under.
pub(crate) fn plan_is_ion(plan: &crate::rtplan::PlanInfo) -> bool {
    plan.plan_kind == "Ion"
        || plan
            .beams
            .iter()
            .any(|b| b.radiation_type == "PROTON" || b.radiation_type == "ION")
}

/// The SOP Class UID a plan will be written under.
pub(crate) fn plan_sop_class(plan: &crate::rtplan::PlanInfo) -> &'static str {
    if plan_is_ion(plan) {
        SOP_RTIONPLAN
    } else {
        SOP_RTPLAN
    }
}

/// An RT (Ion) Plan. `struct_ref` is the SOP Instance UID of the structure
/// set as it is being written.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_plan(
    plan: &crate::rtplan::PlanInfo,
    ctx: &Ctx,
    sop_uid: &str,
    series_uid: &str,
    series_number: i64,
    struct_ref: Option<&str>,
) -> InMemDicomObject {
    let ion = plan_is_ion(plan);
    let mut o = InMemDicomObject::new_empty();
    common_elements(&mut o, ctx, "RTPLAN");
    put_str(&mut o, tags::SOP_CLASS_UID, VR::UI, plan_sop_class(plan));
    put_str(&mut o, tags::SOP_INSTANCE_UID, VR::UI, sop_uid);
    put_str(&mut o, tags::SERIES_INSTANCE_UID, VR::UI, series_uid);
    put_is(&mut o, tags::SERIES_NUMBER, series_number);
    put_str(
        &mut o,
        tags::FRAME_OF_REFERENCE_UID,
        VR::UI,
        ctx.for_uid.clone(),
    );
    put_str(
        &mut o,
        tags::RT_PLAN_LABEL,
        VR::SH,
        truncate(&plan.label, 16),
    );
    put_str(&mut o, tags::RT_PLAN_NAME, VR::LO, plan.name.clone());
    put_str(&mut o, tags::RT_PLAN_DATE, VR::DA, ctx.date.clone());
    put_str(&mut o, tags::RT_PLAN_TIME, VR::TM, ctx.time.clone());
    put_str(&mut o, tags::RT_PLAN_GEOMETRY, VR::CS, "PATIENT");
    if let Some(uid) = struct_ref {
        let mut rs = InMemDicomObject::new_empty();
        put_str(
            &mut rs,
            tags::REFERENCED_SOP_CLASS_UID,
            VR::UI,
            SOP_RTSTRUCT,
        );
        put_str(&mut rs, tags::REFERENCED_SOP_INSTANCE_UID, VR::UI, uid);
        put_seq(&mut o, tags::REFERENCED_STRUCTURE_SET_SEQUENCE, vec![rs]);
    }

    if let Some(rx) = plan.target_prescription_dose {
        let mut dr = InMemDicomObject::new_empty();
        put_is(&mut dr, tags::DOSE_REFERENCE_NUMBER, 1);
        put_str(&mut dr, tags::DOSE_REFERENCE_STRUCTURE_TYPE, VR::CS, "SITE");
        put_str(&mut dr, tags::DOSE_REFERENCE_TYPE, VR::CS, "TARGET");
        put_ds(&mut dr, tags::TARGET_PRESCRIPTION_DOSE, &[rx]);
        put_seq(&mut o, tags::DOSE_REFERENCE_SEQUENCE, vec![dr]);
    }

    let mut fg = InMemDicomObject::new_empty();
    put_is(&mut fg, tags::FRACTION_GROUP_NUMBER, 1);
    put_is(
        &mut fg,
        tags::NUMBER_OF_FRACTIONS_PLANNED,
        plan.n_fractions.unwrap_or(1) as i64,
    );
    put_is(&mut fg, tags::NUMBER_OF_BEAMS, plan.beams.len() as i64);
    put_is(&mut fg, tags::NUMBER_OF_BRACHY_APPLICATION_SETUPS, 0);
    let mut rbs = Vec::new();
    for b in &plan.beams {
        let mut rb = InMemDicomObject::new_empty();
        put_is(&mut rb, tags::REFERENCED_BEAM_NUMBER, b.number as i64);
        if let Some(m) = b.meterset {
            put_ds(&mut rb, tags::BEAM_METERSET, &[m]);
        }
        if let Some(bd) = b.beam_dose {
            put_ds(&mut rb, tags::BEAM_DOSE, &[bd]);
        }
        rbs.push(rb);
    }
    put_seq(&mut fg, tags::REFERENCED_BEAM_SEQUENCE, rbs);
    put_seq(&mut o, tags::FRACTION_GROUP_SEQUENCE, vec![fg]);

    let mut beams = Vec::new();
    for b in &plan.beams {
        let mut bo = InMemDicomObject::new_empty();
        put_is(&mut bo, tags::BEAM_NUMBER, b.number as i64);
        put_str(&mut bo, tags::BEAM_NAME, VR::LO, b.name.clone());
        put_str(&mut bo, tags::BEAM_TYPE, VR::CS, "STATIC");
        put_str(
            &mut bo,
            tags::RADIATION_TYPE,
            VR::CS,
            if b.radiation_type.is_empty() {
                "PHOTON"
            } else {
                &b.radiation_type
            },
        );
        if ion && !b.scan_mode.is_empty() {
            put_str(&mut bo, tags::SCAN_MODE, VR::CS, b.scan_mode.clone());
        }
        put_str(
            &mut bo,
            tags::TREATMENT_DELIVERY_TYPE,
            VR::CS,
            if b.delivery_type.is_empty() {
                "TREATMENT"
            } else {
                &b.delivery_type
            },
        );
        put_str(&mut bo, tags::TREATMENT_MACHINE_NAME, VR::SH, "EXPORT");
        put_is(&mut bo, tags::NUMBER_OF_WEDGES, 0);
        put_is(&mut bo, tags::NUMBER_OF_COMPENSATORS, 0);
        put_is(&mut bo, tags::NUMBER_OF_BOLI, 0);
        put_is(&mut bo, tags::NUMBER_OF_BLOCKS, 0);
        put_ds(&mut bo, tags::FINAL_CUMULATIVE_METERSET_WEIGHT, &[1.0]);
        put_is(&mut bo, tags::NUMBER_OF_CONTROL_POINTS, 1);

        let mut cp = InMemDicomObject::new_empty();
        put_is(&mut cp, tags::CONTROL_POINT_INDEX, 0);
        if let Some(e) = b.energy_max.or(b.energy_min) {
            put_ds(&mut cp, tags::NOMINAL_BEAM_ENERGY, &[e]);
        }
        put_ds(&mut cp, tags::CUMULATIVE_METERSET_WEIGHT, &[0.0]);
        if let Some(g) = b.gantry_angle {
            put_ds(&mut cp, tags::GANTRY_ANGLE, &[g]);
            put_str(&mut cp, tags::GANTRY_ROTATION_DIRECTION, VR::CS, "NONE");
        }
        if let Some(c) = b.couch_angle {
            put_ds(&mut cp, tags::PATIENT_SUPPORT_ANGLE, &[c]);
            put_str(
                &mut cp,
                tags::PATIENT_SUPPORT_ROTATION_DIRECTION,
                VR::CS,
                "NONE",
            );
        }
        if let Some(iso) = b.isocenter {
            put_ds(&mut cp, tags::ISOCENTER_POSITION, &[iso.x, iso.y, iso.z]);
        }
        if !ion {
            if let Some(c) = b.collimator_angle {
                put_ds(&mut cp, tags::BEAM_LIMITING_DEVICE_ANGLE, &[c]);
                put_str(
                    &mut cp,
                    tags::BEAM_LIMITING_DEVICE_ROTATION_DIRECTION,
                    VR::CS,
                    "NONE",
                );
            }
            if let Some(ap) = &b.aperture {
                // The device (and its leaf boundaries) on the beam, its
                // positions on the control point.
                let device = |ty: &str, pairs: usize, bounds: Option<&[f64]>| {
                    let mut d = InMemDicomObject::new_empty();
                    put_str(&mut d, tags::RT_BEAM_LIMITING_DEVICE_TYPE, VR::CS, ty);
                    put_is(&mut d, tags::NUMBER_OF_LEAF_JAW_PAIRS, pairs as i64);
                    if let Some(b) = bounds {
                        put_ds(&mut d, tags::LEAF_POSITION_BOUNDARIES, b);
                    }
                    d
                };
                let position = |ty: &str, v: &[f64]| {
                    let mut d = InMemDicomObject::new_empty();
                    put_str(&mut d, tags::RT_BEAM_LIMITING_DEVICE_TYPE, VR::CS, ty);
                    put_ds(&mut d, tags::LEAF_JAW_POSITIONS, v);
                    d
                };
                let (mut devices, mut positions) = (Vec::new(), Vec::new());
                if let Some(j) = ap.jaw_x {
                    devices.push(device("ASYMX", 1, None));
                    positions.push(position("ASYMX", &j));
                }
                if let Some(j) = ap.jaw_y {
                    devices.push(device("ASYMY", 1, None));
                    positions.push(position("ASYMY", &j));
                }
                if let Some(m) = &ap.mlc {
                    let ty = if m.along_x { "MLCX" } else { "MLCY" };
                    devices.push(device(ty, m.pairs.len(), Some(&m.boundaries)));
                    let v: Vec<f64> = m
                        .pairs
                        .iter()
                        .map(|p| p[0])
                        .chain(m.pairs.iter().map(|p| p[1]))
                        .collect();
                    positions.push(position(ty, &v));
                }
                put_seq(&mut bo, tags::BEAM_LIMITING_DEVICE_SEQUENCE, devices);
                put_seq(
                    &mut cp,
                    tags::BEAM_LIMITING_DEVICE_POSITION_SEQUENCE,
                    positions,
                );
            }
        }
        let cp_tag = if ion {
            tags::ION_CONTROL_POINT_SEQUENCE
        } else {
            tags::CONTROL_POINT_SEQUENCE
        };
        put_seq(&mut bo, cp_tag, vec![cp]);
        beams.push(bo);
    }
    let beam_tag = if ion {
        tags::ION_BEAM_SEQUENCE
    } else {
        tags::BEAM_SEQUENCE
    };
    put_seq(&mut o, beam_tag, beams);
    o
}

// ---------------------------------------------------------------------------
// Copying an existing file
// ---------------------------------------------------------------------------

/// What a copied slice turned out to be, for the reference chain.
pub struct CopiedSlice {
    pub sop_uid: String,
    pub sop_class: String,
    /// Position along the image plane normal, mm.
    pub axis: f64,
    /// Unit normal of the image plane.
    pub normal: crate::geometry::Vec3,
}

/// Copy one DICOM file, patching only the attributes in `set`.
///
/// This is how an image series that still has its files leaves the
/// application. Every other attribute - the private tags, the padding value,
/// the acquisition parameters, the transfer syntax, every bit of the pixel
/// data - is passed through untouched, which is the difference between
/// exporting a study and re-rendering something that resembles it. An empty
/// value removes the tag rather than writing an empty one.
pub fn copy_patched(src: &Path, dst: &Path, set: &[(Tag, VR, String)]) -> Result<CopiedSlice> {
    let obj = crate::dicomfile::open_full(src)
        .with_context(|| format!("read {} for export", src.display()))?;
    let ts = obj
        .meta()
        .transfer_syntax()
        .trim_end_matches('\0')
        .to_string();
    let sop_class = crate::loader::str_of(&obj, tags::SOP_CLASS_UID).unwrap_or_default();
    let mut inner = obj.into_inner();
    for (tag, vr, value) in set {
        if value.is_empty() {
            inner.remove_element(*tag);
        } else {
            put_str(&mut inner, *tag, *vr, value.clone());
        }
    }
    let sop_uid = crate::loader::str_of(&inner, tags::SOP_INSTANCE_UID).unwrap_or_default();

    // Where this slice sits, for the contour-to-image references.
    let iop = crate::loader::f64s_of(&inner, tags::IMAGE_ORIENTATION_PATIENT)
        .filter(|v| v.len() >= 6)
        .unwrap_or_else(|| vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let normal = crate::geometry::Vec3::from_slice(&iop[0..3])
        .normalized()
        .cross(crate::geometry::Vec3::from_slice(&iop[3..6]).normalized())
        .normalized();
    let axis = crate::loader::f64s_of(&inner, tags::IMAGE_POSITION_PATIENT)
        .filter(|v| v.len() >= 3)
        .map(|v| crate::geometry::Vec3::from_slice(&v).dot(normal))
        .unwrap_or(0.0);

    let out = inner
        .with_meta(
            FileMetaTableBuilder::new()
                .transfer_syntax(&ts)
                .media_storage_sop_class_uid(&sop_class)
                .media_storage_sop_instance_uid(&sop_uid),
        )
        .with_context(|| format!("rebuild the file meta of {}", src.display()))?;
    crate::pathlen::check(dst)?;
    out.write_to_file(dst)
        .with_context(|| format!("write {}", dst.display()))?;

    Ok(CopiedSlice {
        sop_uid,
        sop_class,
        axis,
        normal,
    })
}

/// Export the whole of `study` into `dir`, everything selected, flat.
///
/// The convenience form of [`crate::export::run`] - the same code path, with
/// a plan that says "all of it". `params` also supplies the patient and study
/// identity, which the plan otherwise takes from the data.
pub fn export_study(
    study: &LoadedStudy,
    dir: &Path,
    params: &ExportParams,
    progress: &Progress,
) -> Result<usize> {
    let mut plan =
        crate::export::ExportPlan::build(crate::export::one_study(study), params.clone());
    plan.layout = crate::export::Layout::Flat;
    plan.adopt_params_identity();
    Ok(crate::export::run(&plan, crate::export::one_study(study), dir, progress)?.files)
}

fn truncate(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

// ---------------------------------------------------------------------------
// Deformable Spatial Registration
// ---------------------------------------------------------------------------

// The IOD's own tags. Written by number rather than by dictionary name so
// the file does not depend on which release of the data dictionary is
// linked - these five have not moved since Supplement 73.
const TAG_DEFORMABLE_REGISTRATION_SEQ: Tag = Tag(0x0064, 0x0002);
const TAG_SOURCE_FRAME_OF_REFERENCE_UID: Tag = Tag(0x0064, 0x0003);
const TAG_DEFORMABLE_REGISTRATION_GRID_SEQ: Tag = Tag(0x0064, 0x0005);
const TAG_GRID_DIMENSIONS: Tag = Tag(0x0064, 0x0007);
const TAG_GRID_RESOLUTION: Tag = Tag(0x0064, 0x0008);
const TAG_VECTOR_GRID_DATA: Tag = Tag(0x0064, 0x0009);
const TAG_PRE_DEFORMATION_MATRIX_SEQ: Tag = Tag(0x0064, 0x000F);
const TAG_POST_DEFORMATION_MATRIX_SEQ: Tag = Tag(0x0064, 0x0010);
const TAG_MATRIX_SEQ: Tag = Tag(0x0070, 0x030A);
const TAG_MATRIX_TYPE: Tag = Tag(0x0070, 0x030C);

fn put_ul(o: &mut InMemDicomObject, tag: Tag, vals: &[u32]) {
    o.put(DataElement::new(
        tag,
        VR::UL,
        PrimitiveValue::U32(C::from_vec(vals.to_vec())),
    ));
}

fn put_fd(o: &mut InMemDicomObject, tag: Tag, vals: &[f64]) {
    o.put(DataElement::new(
        tag,
        VR::FD,
        PrimitiveValue::F64(C::from_vec(vals.to_vec())),
    ));
}

fn put_of(o: &mut InMemDicomObject, tag: Tag, vals: Vec<f32>) {
    o.put(DataElement::new(
        tag,
        VR::OF,
        PrimitiveValue::F32(C::from_vec(vals)),
    ));
}

/// An identity 4 × 4 matrix registration item - the pre- and post-
/// deformation slots of the IOD, which this writer never uses because the
/// grid it writes already carries the *total* displacement.
fn identity_matrix_item() -> InMemDicomObject {
    let mut m = InMemDicomObject::new_empty();
    put_str(&mut m, TAG_MATRIX_TYPE, VR::CS, "RIGID");
    put_ds(
        &mut m,
        tags::FRAME_OF_REFERENCE_TRANSFORMATION_MATRIX,
        &[
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ],
    );
    let mut item = InMemDicomObject::new_empty();
    put_seq(&mut item, TAG_MATRIX_SEQ, vec![m]);
    item
}

/// Everything a Deformable Spatial Registration needs besides the field.
pub struct DvfExport<'a> {
    /// Frame of Reference the field's own lattice lives in - the *fixed*
    /// workspace, since that is the domain a recovered transform is
    /// parameterized on.
    pub source_for_uid: &'a str,
    /// Frame of Reference the displacements point into - the *moving*
    /// workspace.
    pub target_for_uid: &'a str,
    pub study_uid: &'a str,
    pub patient_name: &'a str,
    pub patient_id: &'a str,
    /// Content label, e.g. the method that produced it.
    pub label: &'a str,
    pub description: &'a str,
}

/// Write a recovered deformation as a DICOM Deformable Spatial Registration.
///
/// The IOD applies its grid *after* a pre-deformation matrix and *before* a
/// post-deformation one; both are written as the identity here and the grid
/// carries the whole mapping, `T(p) − p`, exactly as
/// [`crate::registration::VectorField`] holds it. That is the least
/// surprising thing to hand another system: the file says what the transform
/// does with no composition rule to get wrong.
pub fn write_deformable_registration(
    path: &Path,
    field: &crate::registration::VectorField,
    meta: &DvfExport,
) -> Result<()> {
    if field.is_empty() {
        anyhow::bail!("the vector field is empty");
    }
    let mut grid = InMemDicomObject::new_empty();
    put_ds(
        &mut grid,
        tags::IMAGE_POSITION_PATIENT,
        &[field.origin.x, field.origin.y, field.origin.z],
    );
    put_ds(
        &mut grid,
        tags::IMAGE_ORIENTATION_PATIENT,
        &[
            field.axes[0].x,
            field.axes[0].y,
            field.axes[0].z,
            field.axes[1].x,
            field.axes[1].y,
            field.axes[1].z,
        ],
    );
    put_ul(
        &mut grid,
        TAG_GRID_DIMENSIONS,
        &[
            field.dims[0] as u32,
            field.dims[1] as u32,
            field.dims[2] as u32,
        ],
    );
    put_fd(&mut grid, TAG_GRID_RESOLUTION, &field.spacing);
    // Column-fastest, then rows, then planes - the order the lattice is
    // already stored in, and the one the standard prescribes.
    let mut data = Vec::with_capacity(field.data.len() * 3);
    for v in &field.data {
        data.push(v.x as f32);
        data.push(v.y as f32);
        data.push(v.z as f32);
    }
    put_of(&mut grid, TAG_VECTOR_GRID_DATA, data);

    let mut reg = InMemDicomObject::new_empty();
    put_str(
        &mut reg,
        TAG_SOURCE_FRAME_OF_REFERENCE_UID,
        VR::UI,
        meta.source_for_uid,
    );
    put_seq(
        &mut reg,
        TAG_PRE_DEFORMATION_MATRIX_SEQ,
        vec![identity_matrix_item()],
    );
    put_seq(
        &mut reg,
        TAG_POST_DEFORMATION_MATRIX_SEQ,
        vec![identity_matrix_item()],
    );
    put_seq(&mut reg, TAG_DEFORMABLE_REGISTRATION_GRID_SEQ, vec![grid]);

    let mut o = InMemDicomObject::new_empty();
    put_str(&mut o, tags::SPECIFIC_CHARACTER_SET, VR::CS, "ISO_IR 100");
    put_str(&mut o, tags::SOP_CLASS_UID, VR::UI, SOP_DEFORMABLE_REG);
    put_str(&mut o, tags::SOP_INSTANCE_UID, VR::UI, new_uid());
    put_str(&mut o, tags::MODALITY, VR::CS, "REG");
    put_str(&mut o, tags::PATIENT_NAME, VR::PN, meta.patient_name);
    put_str(&mut o, tags::PATIENT_ID, VR::LO, meta.patient_id);
    put_str(&mut o, tags::STUDY_INSTANCE_UID, VR::UI, meta.study_uid);
    put_str(&mut o, tags::SERIES_INSTANCE_UID, VR::UI, new_uid());
    put_is(&mut o, tags::SERIES_NUMBER, 1);
    put_is(&mut o, tags::INSTANCE_NUMBER, 1);
    // The Frame of Reference of the *instance* is where the displacements
    // point: the moving workspace.
    put_str(
        &mut o,
        tags::FRAME_OF_REFERENCE_UID,
        VR::UI,
        meta.target_for_uid,
    );
    put_str(&mut o, tags::CONTENT_LABEL, VR::CS, sanitize_cs(meta.label));
    put_str(&mut o, tags::CONTENT_DESCRIPTION, VR::LO, meta.description);
    put_str(&mut o, tags::SERIES_DESCRIPTION, VR::LO, meta.description);
    let (date, time) = today();
    put_str(&mut o, tags::CONTENT_DATE, VR::DA, date.clone());
    put_str(&mut o, tags::CONTENT_TIME, VR::TM, time.clone());
    put_str(&mut o, tags::SERIES_DATE, VR::DA, date);
    put_str(&mut o, tags::SERIES_TIME, VR::TM, time);
    put_seq(&mut o, TAG_DEFORMABLE_REGISTRATION_SEQ, vec![reg]);

    write_object(o, SOP_DEFORMABLE_REG, path)
}

/// A Content Label is CS: uppercase, 16 characters, a restricted alphabet.
pub(crate) fn sanitize_cs(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect();
    out.truncate(16);
    if out.is_empty() {
        out.push_str("REGISTRATION");
    }
    out
}

/// Write only the objects this application produces - RT structure sets and
/// DICOM Segmentation series - into `dir`, keeping the study and frame of
/// reference each already belongs to.
///
/// This is the other half of [`export_study`], and the difference is the
/// whole point: a full export invents a new study so the result stands on
/// its own, whereas contours and segments drawn on a study that already
/// exists must attach *to that study*. Fresh SOP Instance UIDs, original
/// Study Instance UID and Frame of Reference UID - which is exactly what
/// sending derived objects back to an archive means.
///
/// Returns the number of files written.
pub fn export_derived(
    study: &LoadedStudy,
    dir: &Path,
    params: &ExportParams,
    progress: &Progress,
) -> Result<usize> {
    export_derived_some(study, dir, params, progress, &|_, _| true).map(|v| v.len())
}

/// Which of a study's derived objects: a structure set or a segmentation
/// series, by its place in `study.structure_sets` / `study.seg_series`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DerivedKind {
    StructureSet,
    Segmentation,
}

/// One file [`export_derived_some`] wrote, and the object it holds.
#[derive(Clone, Debug)]
pub struct DerivedFile {
    pub kind: DerivedKind,
    pub index: usize,
    pub path: PathBuf,
}

/// The study a derived object belongs to: its own Study Instance UID where
/// it says so, else that of the image series it references, else that of
/// the workspace's first series.
pub fn derived_study_uid(study: &LoadedStudy, own: &str, referenced: &str) -> String {
    if !own.is_empty() {
        return own.to_string();
    }
    study
        .series
        .iter()
        .find(|se| se.uid == referenced)
        .map(|se| se.study_uid.clone())
        .or_else(|| study.series.first().map(|se| se.study_uid.clone()))
        .unwrap_or_default()
}

/// [`export_derived`] for the objects `keep` names, empty ones left out
/// all the same; returns the files written, each with its object.
pub fn export_derived_some(
    study: &LoadedStudy,
    dir: &Path,
    params: &ExportParams,
    progress: &Progress,
    keep: &dyn Fn(DerivedKind, usize) -> bool,
) -> Result<Vec<DerivedFile>> {
    export_derived_as(study, dir, params, progress, &|kind, i| {
        keep(kind, i).then(|| SeriesIdent {
            series_uid: new_uid(),
            series_number: match kind {
                DerivedKind::StructureSet => 2 + i as i64,
                DerivedKind::Segmentation => 20 + i as i64,
            },
            description: String::new(),
        })
    })
}

/// The series a derived object is written into: its Series Instance UID,
/// Series Number and Series Description (empty: none for a structure set,
/// the label for a segmentation series).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SeriesIdent {
    pub series_uid: String,
    pub series_number: i64,
    pub description: String,
}

/// [`export_derived_some`] with the series of each object decided by
/// `series`: `None` leaves the object out. Every object written gets a
/// fresh SOP Instance UID, whatever its series: a changed object is a new
/// instance, also when it goes back into the series it came from.
pub fn export_derived_as(
    study: &LoadedStudy,
    dir: &Path,
    params: &ExportParams,
    progress: &Progress,
    series: &dyn Fn(DerivedKind, usize) -> Option<SeriesIdent>,
) -> Result<Vec<DerivedFile>> {
    std::fs::create_dir_all(dir).with_context(|| format!("create directory {}", dir.display()))?;
    let (today_date, today_time) = today();
    let vol_for = study.volume.frame_of_reference_uid.clone();
    let study_of = |own: &str, referenced: &str| derived_study_uid(study, own, referenced);
    let mut written = Vec::new();

    for (si, ss) in study.structure_sets.iter().enumerate() {
        if ss.rois.is_empty() {
            continue;
        }
        let Some(into) = series(DerivedKind::StructureSet, si) else {
            continue;
        };
        progress.set(format!(
            "Writing RTSTRUCT {}/{}",
            si + 1,
            study.structure_sets.len()
        ));
        let ctx = Ctx {
            study_uid: study_of(&ss.study_uid, &ss.referenced_series_uid),
            for_uid: if ss.frame_of_reference_uid.is_empty() {
                vol_for.clone()
            } else {
                ss.frame_of_reference_uid.clone()
            },
            date: today_date.clone(),
            time: today_time.clone(),
            params,
        };
        // The image series is already in the archive, so naming it is a real
        // reference even though its slices are not being written here.
        let image = ImageRef {
            series_uid: ss.referenced_series_uid.clone(),
            study_uid: ctx.study_uid.clone(),
            ..ImageRef::default()
        };
        let o = build_rtstruct_in(ss, &ctx, &into, &new_uid(), &image);
        let path = dir.join(format!("RS_derived_{si}.dcm"));
        write_object(o, SOP_RTSTRUCT, &path)?;
        written.push(DerivedFile {
            kind: DerivedKind::StructureSet,
            index: si,
            path,
        });
    }

    for (gi, ser) in study.seg_series.iter().enumerate() {
        if ser.segs.iter().all(|s| s.count == 0) {
            continue;
        }
        let Some(into) = series(DerivedKind::Segmentation, gi) else {
            continue;
        };
        progress.set(format!("Writing SEG {}/{}", gi + 1, study.seg_series.len()));
        let study_uid = study_of(&ser.study_uid, &ser.referenced_series_uid);
        let for_uid = if ser.grid.frame_of_reference_uid.is_empty() {
            vol_for.clone()
        } else {
            ser.grid.frame_of_reference_uid.clone()
        };
        let seg_ctx = dicomseg::SegWriteCtx {
            study_uid: &study_uid,
            for_uid: &for_uid,
            date: &today_date,
            time: &today_time,
            series_number: into.series_number,
            // The image series it was drawn on is already in the archive, so
            // naming it is a real cross-reference rather than a claim about
            // files written beside it.
            image_series_uid: &ser.referenced_series_uid,
            image_sop_uids: &[],
            params,
            series_uid: &into.series_uid,
            series_description: &into.description,
        };
        let path = dir.join(format!("SEG_derived_{gi}.dcm"));
        dicomseg::write(ser, &seg_ctx, &path)?;
        written.push(DerivedFile {
            kind: DerivedKind::Segmentation,
            index: gi,
            path,
        });
    }
    Ok(written)
}

// ---------------------------------------------------------------------------
// Derived image series (a synthetic CT, its uncertainty, a difference)
// ---------------------------------------------------------------------------

/// What a derived image series says about itself.
pub struct DerivedImage<'a> {
    /// Series Instance UID of the new series ([`new_uid`]).
    pub series_uid: &'a str,
    /// SeriesDescription.
    pub description: &'a str,
    /// DerivationDescription (0008,2111): how the images were made.
    pub derivation: &'a str,
    pub series_number: i64,
    /// Window centre and width the series comes up with.
    pub window: (f32, f32),
    /// ManufacturerModelName: what made it ("Synthetic CT").
    pub made_by: &'a str,
}

/// The series' own identity as written.
pub struct DerivedSeries {
    pub series_uid: String,
    pub files: Vec<std::path::PathBuf>,
}

/// The patient, study and equipment attributes a derived series carries:
/// its source's, read from the source's first file (the series in memory
/// when it has none), the equipment naming this application.
fn derived_params(
    source: &crate::loader::SeriesInfo,
    made_by: &str,
) -> (ExportParams, Option<InMemDicomObject>) {
    let header = source
        .files
        .first()
        .and_then(|f| crate::dicomfile::open_header(f).ok())
        .map(|o| o.into_inner());
    let get = |tag: Tag, fallback: &str| -> String {
        header
            .as_ref()
            .and_then(|h| crate::loader::str_of(h, tag))
            .unwrap_or_else(|| fallback.to_string())
    };
    let f = |tag, name, vr, value: String| ExportField {
        tag,
        name,
        vr,
        suggested: value.clone(),
        value,
        enabled: true,
    };
    // The study's date and time as the source has them, empty where it
    // has none: one made up here would make the series another study's.
    let params = ExportParams {
        fields: vec![
            f(
                tags::PATIENT_NAME,
                "PatientName",
                VR::PN,
                get(tags::PATIENT_NAME, &source.patient_name),
            ),
            f(
                tags::PATIENT_ID,
                "PatientID",
                VR::LO,
                get(tags::PATIENT_ID, &source.patient_id),
            ),
            f(
                tags::PATIENT_BIRTH_DATE,
                "PatientBirthDate",
                VR::DA,
                get(tags::PATIENT_BIRTH_DATE, ""),
            ),
            f(
                tags::PATIENT_SEX,
                "PatientSex",
                VR::CS,
                get(tags::PATIENT_SEX, ""),
            ),
            f(
                tags::STUDY_ID,
                "StudyID",
                VR::SH,
                get(tags::STUDY_ID, &source.study_id),
            ),
            f(
                tags::STUDY_DESCRIPTION,
                "StudyDescription",
                VR::LO,
                get(tags::STUDY_DESCRIPTION, &source.study_description),
            ),
            f(
                tags::STUDY_DATE,
                "StudyDate",
                VR::DA,
                get(tags::STUDY_DATE, &source.study_date),
            ),
            f(
                tags::STUDY_TIME,
                "StudyTime",
                VR::TM,
                get(tags::STUDY_TIME, ""),
            ),
            f(
                tags::ACCESSION_NUMBER,
                "AccessionNumber",
                VR::SH,
                get(tags::ACCESSION_NUMBER, ""),
            ),
            f(
                tags::REFERRING_PHYSICIAN_NAME,
                "ReferringPhysicianName",
                VR::PN,
                get(tags::REFERRING_PHYSICIAN_NAME, ""),
            ),
            f(
                tags::INSTITUTION_NAME,
                "InstitutionName",
                VR::LO,
                get(tags::INSTITUTION_NAME, ""),
            ),
            f(
                tags::MANUFACTURER,
                "Manufacturer",
                VR::LO,
                "rust-dicom-station".into(),
            ),
            f(
                tags::MANUFACTURER_MODEL_NAME,
                "ManufacturerModelName",
                VR::LO,
                made_by.to_string(),
            ),
        ],
        keep_frame_of_reference: true,
    };
    (params, header)
}

/// The source image each slice of `vol` lies on: SOP Class and Instance
/// UIDs of the source file at that position, by slice (`None` where no
/// file is there, as for a series the application made).
fn source_slices(
    vol: &crate::volume::Volume,
    files: &[std::path::PathBuf],
) -> Vec<Option<(String, String)>> {
    use rayon::prelude::*;
    let nz = vol.dims[2];
    let mut out = vec![None; nz];
    let found: Vec<Option<(f64, String, String, bool)>> = files
        .par_iter()
        .map(|f| {
            let o = crate::dicomfile::open_header(f).ok()?;
            let class = crate::loader::str_of(&o, tags::SOP_CLASS_UID)?;
            let uid = crate::loader::str_of(&o, tags::SOP_INSTANCE_UID)?;
            let frames = crate::loader::i32_of(&o, tags::NUMBER_OF_FRAMES).unwrap_or(1) > 1;
            let k = match crate::loader::f64s_of(&o, tags::IMAGE_POSITION_PATIENT) {
                Some(p) if p.len() == 3 => vol.patient_to_voxel(Vec3::new(p[0], p[1], p[2]))[2],
                _ => f64::NAN,
            };
            Some((k, class, uid, frames))
        })
        .collect();
    for (k, class, uid, multiframe) in found.into_iter().flatten() {
        if multiframe {
            // One file holds every slice: it is the source of all of them.
            for s in out.iter_mut().filter(|s| s.is_none()) {
                *s = Some((class.clone(), uid.clone()));
            }
            continue;
        }
        let r = k.round();
        if k.is_finite() && (k - r).abs() < 0.25 && r >= 0.0 && (r as usize) < nz {
            out[r as usize] = Some((class, uid));
        }
    }
    out
}

/// Write `vol` as a new CT image series of `source`'s study: the same
/// patient, study and Frame of Reference, a new Series Instance UID, Image
/// Type `DERIVED\SECONDARY`, a DerivationDescription, and a Source Image
/// Sequence naming the source slice each image lies on. One file per slice
/// in `dir` (created). `vol` must be on `source`'s grid for the source
/// references to mean anything; they are matched by slice position.
pub fn write_derived_image_series(
    vol: &crate::volume::Volume,
    source: &crate::loader::SeriesInfo,
    dir: &Path,
    d: &DerivedImage,
    progress: &Progress,
) -> Result<DerivedSeries> {
    write_derived_image_series_as(vol, source, None, dir, d, progress)
}

/// The attributes of an MR acquisition that still describe an image made
/// from it by moving its voxels (MR Image module, PS3.3 C.8.3.1): what the
/// sequence was, its timing and the field.
const MR_ACQUISITION: [(Tag, VR); 16] = [
    (tags::SCANNING_SEQUENCE, VR::CS),
    (tags::SEQUENCE_VARIANT, VR::CS),
    (tags::SCAN_OPTIONS, VR::CS),
    (tags::MR_ACQUISITION_TYPE, VR::CS),
    (tags::SEQUENCE_NAME, VR::SH),
    (tags::REPETITION_TIME, VR::DS),
    (tags::ECHO_TIME, VR::DS),
    (tags::ECHO_TRAIN_LENGTH, VR::IS),
    (tags::INVERSION_TIME, VR::DS),
    (tags::FLIP_ANGLE, VR::DS),
    (tags::NUMBER_OF_AVERAGES, VR::DS),
    (tags::IMAGING_FREQUENCY, VR::DS),
    (tags::IMAGED_NUCLEUS, VR::SH),
    (tags::MAGNETIC_FIELD_STRENGTH, VR::DS),
    (tags::RECEIVE_COIL_NAME, VR::SH),
    (tags::PROTOCOL_NAME, VR::LO),
];

/// The MR Image module's type 1 and 2 attributes, written empty where the
/// source says nothing.
const MR_REQUIRED: [(Tag, VR); 6] = [
    (tags::SCANNING_SEQUENCE, VR::CS),
    (tags::SEQUENCE_VARIANT, VR::CS),
    (tags::SCAN_OPTIONS, VR::CS),
    (tags::MR_ACQUISITION_TYPE, VR::CS),
    (tags::ECHO_TIME, VR::DS),
    (tags::ECHO_TRAIN_LENGTH, VR::IS),
];

/// [`write_derived_image_series`] with the modality of another series:
/// `vol` written into `source`'s patient, study and Frame of Reference (or
/// `vol`'s own, when it has one) as an image of `acquisition`'s modality
/// (CT or MR) with that acquisition's attributes (an MR's sequence, timing
/// and field): an MR moved into a CT's frame stays an MR. `None` writes a
/// CT, as [`write_derived_image_series`] does.
pub fn write_derived_image_series_as(
    vol: &crate::volume::Volume,
    source: &crate::loader::SeriesInfo,
    acquisition: Option<&crate::loader::SeriesInfo>,
    dir: &Path,
    d: &DerivedImage,
    progress: &Progress,
) -> Result<DerivedSeries> {
    use crate::progress::ProgressSink;
    use rayon::prelude::*;
    let acq_header = acquisition
        .and_then(|a| a.files.first())
        .and_then(|f| crate::dicomfile::open_header(f).ok())
        .map(|o| o.into_inner());
    let modality = match acquisition {
        None => "CT".to_string(),
        Some(a) => acq_header
            .as_ref()
            .and_then(|h| crate::loader::str_of(h, tags::MODALITY))
            .unwrap_or_else(|| a.modality.clone()),
    };
    let modality = modality.trim().to_string();
    let sop_class = match modality.as_str() {
        "CT" => SOP_CT,
        "MR" => SOP_MR,
        m => bail!("a derived {m} series is not written here: CT and MR only"),
    };
    std::fs::create_dir_all(dir).with_context(|| format!("create directory {}", dir.display()))?;
    progress.set("Writing the series");
    let (params, header) = derived_params(source, d.made_by);
    let (date, time) = today();
    let study_uid = header
        .as_ref()
        .and_then(|h| crate::loader::str_of(h, tags::STUDY_INSTANCE_UID))
        .unwrap_or_else(|| source.study_uid.clone());
    let for_uid = if vol.frame_of_reference_uid.is_empty() {
        header
            .as_ref()
            .and_then(|h| crate::loader::str_of(h, tags::FRAME_OF_REFERENCE_UID))
            .unwrap_or_else(new_uid)
    } else {
        vol.frame_of_reference_uid.clone()
    };
    // Attributes of the acquisition that still describe the image.
    let copied: Vec<(Tag, VR, String)> = [
        (tags::PATIENT_POSITION, VR::CS),
        (tags::BODY_PART_EXAMINED, VR::CS),
        (tags::PATIENT_AGE, VR::AS),
    ]
    .iter()
    .filter_map(|&(tag, vr)| {
        header
            .as_ref()
            .and_then(|h| crate::loader::str_of(h, tag))
            .map(|v| (tag, vr, v))
    })
    .collect();
    // An MR keeps its own acquisition, read from its header.
    let copied: Vec<(Tag, VR, String)> = if sop_class == SOP_MR {
        let from_acq = |tag: Tag| {
            acq_header
                .as_ref()
                .and_then(|h| crate::loader::str_of(h, tag))
        };
        let mut all: Vec<(Tag, VR, String)> = copied
            .into_iter()
            .filter(|(t, _, _)| *t != tags::BODY_PART_EXAMINED)
            .collect();
        all.extend(
            MR_ACQUISITION
                .iter()
                .filter_map(|&(tag, vr)| from_acq(tag).map(|v| (tag, vr, v))),
        );
        for (tag, vr) in MR_REQUIRED {
            if !all.iter().any(|(t, _, _)| *t == tag) {
                all.push((tag, vr, String::new()));
            }
        }
        if let Some(b) = from_acq(tags::BODY_PART_EXAMINED) {
            all.push((tags::BODY_PART_EXAMINED, VR::CS, b));
        }
        all
    } else {
        copied
    };
    let ctx = Ctx {
        study_uid,
        for_uid,
        date: date.clone(),
        time: time.clone(),
        params: &params,
    };
    let series_uid = d.series_uid.to_string();
    let sources = source_slices(vol, &source.files);
    let nz = vol.dims[2];
    let files: Vec<std::path::PathBuf> = (0..nz)
        .map(|k| dir.join(format!("{modality}_{:04}.dcm", k + 1)))
        .collect();
    let done = std::sync::atomic::AtomicUsize::new(0);
    (0..nz).into_par_iter().try_for_each(|k| -> Result<()> {
        let mut o = build_image_slice(
            vol,
            k,
            &ctx,
            &modality,
            &new_uid(),
            &series_uid,
            d.series_number,
            Some(d.description),
            d.window,
        );
        if sop_class == SOP_MR {
            // The scanner's units, not Hounsfield's.
            put_str(&mut o, tags::SOP_CLASS_UID, VR::UI, SOP_MR);
            put_str(&mut o, tags::RESCALE_TYPE, VR::LO, "US");
        }
        if let Some(unit) = unit_of_written(vol, source) {
            put_str(&mut o, tags::RESCALE_TYPE, VR::LO, unit);
        }
        put_strs(
            &mut o,
            tags::IMAGE_TYPE,
            VR::CS,
            &["DERIVED".to_string(), "SECONDARY".to_string()],
        );
        put_str(
            &mut o,
            tags::DERIVATION_DESCRIPTION,
            VR::ST,
            truncate(d.derivation, 1024),
        );
        put_str(&mut o, tags::SERIES_DATE, VR::DA, date.clone());
        put_str(&mut o, tags::SERIES_TIME, VR::TM, time.clone());
        put_str(&mut o, tags::CONTENT_DATE, VR::DA, date.clone());
        put_str(&mut o, tags::CONTENT_TIME, VR::TM, time.clone());
        apply(&mut o, &copied);
        if let Some((class, uid)) = &sources[k] {
            let mut item = InMemDicomObject::new_empty();
            put_str(
                &mut item,
                tags::REFERENCED_SOP_CLASS_UID,
                VR::UI,
                class.clone(),
            );
            put_str(
                &mut item,
                tags::REFERENCED_SOP_INSTANCE_UID,
                VR::UI,
                uid.clone(),
            );
            put_seq(&mut o, tags::SOURCE_IMAGE_SEQUENCE, vec![item]);
        }
        write_object(o, sop_class, &files[k])?;
        let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        progress.report(
            n as f32 / nz as f32,
            &format!("Writing the series: slice {n}/{nz}"),
        );
        Ok(())
    })?;
    Ok(DerivedSeries { series_uid, files })
}

// ---------------------------------------------------------------------------
// Rigid Spatial Registration and RT Image
// ---------------------------------------------------------------------------

/// The identity of the patient and study an object is written into.
#[derive(Clone, Debug, Default)]
pub struct ObjectMeta {
    pub patient_name: String,
    pub patient_id: String,
    pub study_uid: String,
    /// Content Label (CS, sanitised on the way out).
    pub label: String,
    pub description: String,
}

impl ObjectMeta {
    /// The patient and study of `study`.
    pub fn of_study(study: &LoadedStudy, label: &str, description: &str) -> Self {
        ObjectMeta {
            patient_name: study.meta.patient_name.clone(),
            patient_id: study.meta.patient_id.clone(),
            study_uid: study
                .series
                .get(study.active_series)
                .or(study.series.first())
                .map(|s| s.study_uid.clone())
                .unwrap_or_default(),
            label: label.into(),
            description: description.into(),
        }
    }

    fn write(&self, o: &mut InMemDicomObject, sop_class: &str, modality: &str) {
        self.write_as(o, sop_class, modality, None, None);
    }

    /// [`Self::write`] with the SOP Instance and Series Instance UIDs given
    /// (an object that already has its identity: a DRR named by 2D
    /// contours before it was written); a fresh one for each `None` or
    /// empty one. Returns the two UIDs written, SOP first.
    pub fn write_as(
        &self,
        o: &mut InMemDicomObject,
        sop_class: &str,
        modality: &str,
        sop_uid: Option<&str>,
        series_uid: Option<&str>,
    ) -> (String, String) {
        let given = |u: Option<&str>| u.filter(|u| !u.is_empty()).map(str::to_string);
        let sop = given(sop_uid).unwrap_or_else(new_uid);
        let series = given(series_uid).unwrap_or_else(new_uid);
        put_str(o, tags::SPECIFIC_CHARACTER_SET, VR::CS, "ISO_IR 100");
        put_str(o, tags::SOP_CLASS_UID, VR::UI, sop_class);
        put_str(o, tags::SOP_INSTANCE_UID, VR::UI, sop.as_str());
        put_str(o, tags::MODALITY, VR::CS, modality);
        put_str(o, tags::PATIENT_NAME, VR::PN, self.patient_name.as_str());
        put_str(o, tags::PATIENT_ID, VR::LO, self.patient_id.as_str());
        let study = if self.study_uid.is_empty() {
            new_uid()
        } else {
            self.study_uid.clone()
        };
        put_str(o, tags::STUDY_INSTANCE_UID, VR::UI, study);
        put_str(o, tags::SERIES_INSTANCE_UID, VR::UI, series.as_str());
        put_is(o, tags::SERIES_NUMBER, 1);
        put_is(o, tags::INSTANCE_NUMBER, 1);
        put_str(o, tags::CONTENT_LABEL, VR::CS, sanitize_cs(&self.label));
        put_str(
            o,
            tags::CONTENT_DESCRIPTION,
            VR::LO,
            self.description.as_str(),
        );
        put_str(
            o,
            tags::SERIES_DESCRIPTION,
            VR::LO,
            self.description.as_str(),
        );
        let (date, time) = today();
        put_str(o, tags::CONTENT_DATE, VR::DA, date.clone());
        put_str(o, tags::CONTENT_TIME, VR::TM, time.clone());
        put_str(o, tags::SERIES_DATE, VR::DA, date);
        put_str(o, tags::SERIES_TIME, VR::TM, time);
        (sop, series)
    }
}

fn matrix_item(for_uid: &str, m: &[f64; 16]) -> InMemDicomObject {
    let mut mat = InMemDicomObject::new_empty();
    put_str(
        &mut mat,
        tags::FRAME_OF_REFERENCE_TRANSFORMATION_MATRIX_TYPE,
        VR::CS,
        "RIGID",
    );
    put_ds_exact(&mut mat, tags::FRAME_OF_REFERENCE_TRANSFORMATION_MATRIX, m);
    let mut mreg = InMemDicomObject::new_empty();
    put_seq(&mut mreg, tags::MATRIX_SEQUENCE, vec![mat]);
    let mut item = InMemDicomObject::new_empty();
    put_str(&mut item, tags::FRAME_OF_REFERENCE_UID, VR::UI, for_uid);
    put_seq(&mut item, tags::MATRIX_REGISTRATION_SEQUENCE, vec![mreg]);
    item
}

/// Write a rigid transform as a Spatial Registration.
///
/// The object is in `target_for_uid` (the frame the transform maps into: a
/// registration's moving image, the planning CT of a 2D/3D registration)
/// and carries two items: the identity for that frame, and `matrix`
/// (row-major, `p' = M p`) for `source_for_uid`.
pub fn write_rigid_registration(
    path: &Path,
    matrix: &[f64; 16],
    source_for_uid: &str,
    target_for_uid: &str,
    meta: &ObjectMeta,
) -> Result<()> {
    let identity = [
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    let mut o = InMemDicomObject::new_empty();
    meta.write(&mut o, SOP_SPATIAL_REG, "REG");
    put_str(&mut o, tags::FRAME_OF_REFERENCE_UID, VR::UI, target_for_uid);
    put_seq(
        &mut o,
        tags::REGISTRATION_SEQUENCE,
        vec![
            matrix_item(target_for_uid, &identity),
            matrix_item(source_for_uid, matrix),
        ],
    );
    write_object(o, SOP_SPATIAL_REG, path)
}

/// Write a planar image as an RT Image: the pixels as 16-bit values with
/// the rescale that gives them back, and, when the image has its IEC
/// geometry, every attribute [`crate::extras::rt_image_geometry`] reads
/// it from. The image's own SOP Instance and Series Instance UIDs are
/// written when it has them (what 2D contours and a presentation state
/// reference it by), fresh ones otherwise; the SOP Instance UID written is
/// returned.
pub fn write_rt_image(
    path: &Path,
    img: &crate::extras::PlanarImage,
    meta: &ObjectMeta,
) -> Result<String> {
    if img.data.len() != img.rows * img.cols || img.data.is_empty() {
        anyhow::bail!("the image has no pixels");
    }
    let mut o = InMemDicomObject::new_empty();
    let (sop_uid, _) = meta.write_as(
        &mut o,
        SOP_RTIMAGE,
        "RTIMAGE",
        Some(&img.sop_instance_uid),
        Some(&img.series_instance_uid),
    );
    if !img.frame_of_reference_uid.is_empty() {
        put_str(
            &mut o,
            tags::FRAME_OF_REFERENCE_UID,
            VR::UI,
            img.frame_of_reference_uid.as_str(),
        );
    }
    put_str(
        &mut o,
        tags::RT_IMAGE_LABEL,
        VR::SH,
        truncate(&img.label, 16),
    );
    put_str(
        &mut o,
        tags::RT_IMAGE_DESCRIPTION,
        VR::ST,
        img.label.as_str(),
    );
    put_strs(
        &mut o,
        tags::IMAGE_TYPE,
        VR::CS,
        &["DERIVED".into(), "SECONDARY".into(), "DRR".into()],
    );
    put_str(&mut o, tags::CONVERSION_TYPE, VR::CS, "WSD");
    put_str(&mut o, tags::RT_IMAGE_PLANE, VR::CS, "NORMAL");
    // Image Plane Pixel Spacing is [between rows, between columns].
    put_ds_exact(
        &mut o,
        tags::IMAGE_PLANE_PIXEL_SPACING,
        &[img.spacing[1], img.spacing[0]],
    );
    if let Some(g) = &img.iec {
        put_ds_exact(&mut o, tags::RADIATION_MACHINE_SAD, &[g.sad]);
        put_ds_exact(&mut o, tags::RT_IMAGE_SID, &[g.sid]);
        put_ds_exact(&mut o, tags::GANTRY_ANGLE, &[g.gantry_deg]);
        put_ds_exact(&mut o, tags::PATIENT_SUPPORT_ANGLE, &[g.couch_deg]);
        put_ds_exact(&mut o, tags::TABLE_TOP_PITCH_ANGLE, &[g.pitch_deg]);
        put_ds_exact(&mut o, tags::TABLE_TOP_ROLL_ANGLE, &[g.roll_deg]);
        put_ds_exact(
            &mut o,
            tags::BEAM_LIMITING_DEVICE_ANGLE,
            &[g.collimator_deg],
        );
        put_ds_exact(
            &mut o,
            tags::X_RAY_IMAGE_RECEPTOR_ANGLE,
            &[g.receptor_angle_deg],
        );
        if let Some(r) = g.receptor {
            put_ds_exact(
                &mut o,
                tags::X_RAY_IMAGE_RECEPTOR_TRANSLATION,
                &[r.x, r.y, r.z],
            );
        }
        put_ds_exact(
            &mut o,
            tags::ISOCENTER_POSITION,
            &[g.isocenter.x, g.isocenter.y, g.isocenter.z],
        );
        if let crate::iec::PatientFrame::Position(p) = g.patient {
            put_str(&mut o, tags::PATIENT_POSITION, VR::CS, p.code());
        }
        // The first pixel's centre in the receptor plane, rows along +Xr
        // and columns along -Yr about the image centre.
        let (sx, sy) = (img.spacing[0], img.spacing[1]);
        put_ds_exact(
            &mut o,
            tags::RT_IMAGE_POSITION,
            &[
                g.image_center[0] - (img.cols as f64 - 1.0) * 0.5 * sx,
                g.image_center[1] + (img.rows as f64 - 1.0) * 0.5 * sy,
            ],
        );
    }
    if img.megavoltage {
        put_str(&mut o, tags::PRIMARY_DOSIMETER_UNIT, VR::CS, "MU");
    }
    let (lo, hi) = img
        .data
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    let span = (hi - lo) as f64;
    let slope = if span > 0.0 { span / 65535.0 } else { 1.0 };
    put_us(&mut o, tags::ROWS, img.rows as u16);
    put_us(&mut o, tags::COLUMNS, img.cols as u16);
    put_us(&mut o, tags::BITS_ALLOCATED, 16);
    put_us(&mut o, tags::BITS_STORED, 16);
    put_us(&mut o, tags::HIGH_BIT, 15);
    put_us(&mut o, tags::PIXEL_REPRESENTATION, 0);
    put_us(&mut o, tags::SAMPLES_PER_PIXEL, 1);
    put_str(
        &mut o,
        tags::PHOTOMETRIC_INTERPRETATION,
        VR::CS,
        "MONOCHROME2",
    );
    put_ds_exact(&mut o, tags::RESCALE_INTERCEPT, &[lo as f64]);
    put_ds_exact(&mut o, tags::RESCALE_SLOPE, &[slope]);
    put_ds_exact(&mut o, tags::WINDOW_CENTER, &[img.window.0 as f64]);
    put_ds_exact(&mut o, tags::WINDOW_WIDTH, &[img.window.1 as f64]);
    let words: Vec<u16> = img
        .data
        .iter()
        .map(|&v| (((v - lo) as f64) / slope).round().clamp(0.0, 65535.0) as u16)
        .collect();
    o.put(DataElement::new(
        tags::PIXEL_DATA,
        VR::OW,
        PrimitiveValue::U16(C::from_vec(words)),
    ));
    write_object(o, SOP_RTIMAGE, path)?;
    Ok(sop_uid)
}
