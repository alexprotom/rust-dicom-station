//! Directory scanning, DICOM classification and volume reconstruction.
//!
//! The loader makes two passes: a fast header-only scan (stops before Pixel
//! Data) to classify every file, then a parallel full read of the selected
//! image series. RT objects (RTSTRUCT / RTDOSE / RTPLAN) are parsed by their
//! dedicated modules.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use dicom_dictionary_std::tags;
use dicom_object::InMemDicomObject;
use dicom_pixeldata::{ConvertOptions, ModalityLutOption, PixelDecoder};
use rayon::prelude::*;

use crate::dicomseg::{self, SegSeries};
use crate::extras::{self, PlanarImage, SpatialReg, TreatRecord};
use crate::geometry::Vec3;
use crate::progress::Progress;
use crate::rtdose::{self, DoseGrid};
use crate::rtplan::{self, PlanInfo};
use crate::rtstruct::{self, StructureSet};
// SOP Class UID fallbacks for RT objects (when Modality is absent).
use crate::sop::{SOP_RTDOSE, SOP_RTIONPLAN, SOP_RTPLAN, SOP_RTSTRUCT};
use crate::volume::{Rescale, Volume};

// ---------------------------------------------------------------------------
// Safe element extraction helpers (missing/malformed tags never panic).
// ---------------------------------------------------------------------------

pub fn str_of(obj: &InMemDicomObject, tag: dicom_core::Tag) -> Option<String> {
    obj.element(tag)
        .ok()
        .and_then(|e| e.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn f64_of(obj: &InMemDicomObject, tag: dicom_core::Tag) -> Option<f64> {
    obj.element(tag).ok().and_then(|e| e.to_float64().ok())
}

pub fn f64s_of(obj: &InMemDicomObject, tag: dicom_core::Tag) -> Option<Vec<f64>> {
    obj.element(tag)
        .ok()
        .and_then(|e| e.to_multi_float64().ok())
}

pub fn i32_of(obj: &InMemDicomObject, tag: dicom_core::Tag) -> Option<i32> {
    obj.element(tag).ok().and_then(|e| e.to_int::<i32>().ok())
}

/// A date and a time as one sortable `YYYYMMDDHHMMSS` stamp, the
/// fractions of the second left out. `None` without a usable date; a
/// missing or malformed time reads as midnight. The sessions of a course
/// ([`crate::sessions`]) are put together from these.
pub fn datetime_of(
    obj: &InMemDicomObject,
    date: dicom_core::Tag,
    time: dicom_core::Tag,
) -> Option<String> {
    let d: String = str_of(obj, date)?
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect();
    if d.len() != 8 {
        return None;
    }
    let t: String = str_of(obj, time)
        .unwrap_or_default()
        .split('.')
        .next()
        .unwrap_or_default()
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect();
    // A TM may stop at the hour or the minute; what is not there is zero.
    let t = if t.len() >= 6 {
        t[..6].to_string()
    } else if t.len().is_multiple_of(2) {
        format!("{t:0<6}")
    } else {
        "000000".to_string()
    };
    Some(d + &t)
}

/// The first of several (date, time) pairs that gives a stamp
/// ([`datetime_of`]); empty when none does.
pub fn first_datetime(
    obj: &InMemDicomObject,
    pairs: &[(dicom_core::Tag, dicom_core::Tag)],
) -> String {
    pairs
        .iter()
        .find_map(|&(d, t)| datetime_of(obj, d, t))
        .unwrap_or_default()
}

/// Short file name for warning messages.
fn fname(p: &Path) -> std::borrow::Cow<'_, str> {
    p.file_name().unwrap_or_default().to_string_lossy()
}

/// Parse a group of same-kind files in parallel, keeping the successes in
/// order and turning each failure into a warning.
fn parse_group<T: Send>(
    files: &[PathBuf],
    kind: &str,
    busy: &str,
    progress: &Progress,
    warnings: &mut Vec<String>,
    load: impl Fn(&Path) -> Result<T> + Sync,
) -> Vec<T> {
    if files.is_empty() {
        return Vec::new();
    }
    progress.set(busy);
    let results: Vec<Result<T>> = files.par_iter().map(|f| load(f)).collect();
    let mut out = Vec::with_capacity(files.len());
    for (f, r) in files.iter().zip(results) {
        match r {
            Ok(v) => out.push(v),
            Err(e) => warnings.push(format!("{kind} {} load failed: {e:#}", fname(f))),
        }
    }
    out
}

pub fn items_of(obj: &InMemDicomObject, tag: dicom_core::Tag) -> Option<&[InMemDicomObject]> {
    obj.element(tag).ok().and_then(|e| e.items())
}

// ---------------------------------------------------------------------------
// PET: standardized uptake value
// ---------------------------------------------------------------------------

/// Seconds since midnight of a DICOM `TM` value (`HHMMSS.FFFFFF`).
fn tm_seconds(tm: &str) -> Option<f64> {
    let t: String = tm
        .chars()
        .filter(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    if t.len() < 6 {
        return None;
    }
    let h: f64 = t.get(0..2)?.parse().ok()?;
    let m: f64 = t.get(2..4)?.parse().ok()?;
    let s: f64 = t.get(4..)?.parse().ok()?;
    Some(h * 3600.0 + m * 60.0 + s)
}

/// The factor that turns a PET voxel in Bq/mL into a body-weight SUV.
///
/// `SUV = C · weight / A(t)` with `A(t) = A₀ · 2^(−Δt / T½)`: the injected
/// activity decayed to the moment the images were acquired, and the weight
/// in grams because an SUV is g/mL. A delay that comes out negative means
/// the acquisition is filed after midnight, so a day is added rather than
/// the number being thrown away.
///
/// `None` when any of it is missing or nonsensical - an SUV computed from
/// a guessed weight is worse than no SUV at all.
pub fn suv_bw_factor(weight_kg: f64, dose_bq: f64, half_life_s: f64, delay_s: f64) -> Option<f64> {
    if weight_kg <= 0.0 || dose_bq <= 0.0 || half_life_s <= 0.0 {
        return None;
    }
    let delay = if delay_s < 0.0 {
        delay_s + 24.0 * 3600.0
    } else {
        delay_s
    };
    // A day of decay of an 18F tracer is 2^-13: nothing measurable is left,
    // and the number is far more likely to be a broken header.
    if !(0.0..=6.0 * 3600.0).contains(&delay) {
        return None;
    }
    let decayed = dose_bq * 2f64.powf(-delay / half_life_s);
    (decayed > 0.0).then_some(weight_kg * 1000.0 / decayed)
}

/// Read that factor out of one PET image's header, or `None` when the
/// series does not carry what it takes: the pixels must be in Bq/mL
/// (Units, 0054,1001), and the patient weight, the injected activity, the
/// half-life and both times must all be there.
fn suv_factor_of(obj: &InMemDicomObject) -> Option<f64> {
    if str_of(obj, tags::UNITS).unwrap_or_default() != "BQML" {
        return None;
    }
    let weight = f64_of(obj, tags::PATIENT_WEIGHT)?;
    let item = items_of(obj, tags::RADIOPHARMACEUTICAL_INFORMATION_SEQUENCE)?.first()?;
    let dose = f64_of(item, tags::RADIONUCLIDE_TOTAL_DOSE)?;
    let half_life = f64_of(item, tags::RADIONUCLIDE_HALF_LIFE)?;
    let injected = str_of(item, tags::RADIOPHARMACEUTICAL_START_TIME)
        .as_deref()
        .and_then(tm_seconds)?;
    // The series time is what the decay correction is referred to on the
    // scanners that write `DECY START`, which is nearly all of them.
    let scanned = str_of(obj, tags::SERIES_TIME)
        .or_else(|| str_of(obj, tags::ACQUISITION_TIME))
        .as_deref()
        .and_then(tm_seconds)?;
    suv_bw_factor(weight, dose, half_life, scanned - injected)
}

// ---------------------------------------------------------------------------
// Scan results
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
pub struct SeriesInfo {
    pub uid: String,
    pub modality: String,
    pub description: String,
    /// Patient this series belongs to (for the patient ▶ study ▶ series tree).
    pub patient_id: String,
    pub patient_name: String,
    /// Study this series belongs to (for the study/series tree).
    pub study_uid: String,
    pub study_date: String,
    pub study_description: String,
    /// StudyID (0020,0010): the department's own number for the study, short
    /// and human-written, unlike the Study Instance UID. Often empty.
    pub study_id: String,
    /// SeriesNumber (0020,0011), when present.
    pub series_number: Option<i64>,
    /// TemporalPositionIdentifier (0020,0100) of the first slice - enhanced
    /// 4D exports carry the phase here rather than in the description.
    pub temporal_id: Option<i64>,
    /// PET only: what a stored value has to be multiplied by to become a
    /// body-weight SUV. `None` unless the header carries everything it
    /// takes ([`suv_bw_factor`]).
    pub suv_bw: Option<f64>,
    /// Rescale Type (0028,1054) of the first slice, as written: `HU`,
    /// `RSP`, `US`..., empty when absent. A CT says what its values are
    /// here when they are not Hounsfield units ([`SeriesInfo::hounsfield`]);
    /// what the status bar names them by ([`SeriesInfo::unit`]).
    pub rescale_type: String,
    /// Frame of Reference UID (0020,0052) of the first slice: what the RT
    /// objects drawn on this series must share. Every series has its own,
    /// so it is asked of the series a structure set references, never of
    /// the volume on display ([`for_warnings`]).
    pub frame_of_reference_uid: String,
    /// When the series was made, as `YYYYMMDDHHMMSS` ([`datetime_of`]):
    /// SeriesDate/Time, else the AcquisitionDate/Time of its first file.
    /// Empty when the header says neither. A daily CT is filed in its
    /// treatment session by it ([`crate::sessions`]).
    pub series_datetime: String,
    pub files: Vec<PathBuf>,
    /// CT only: what the 4D header rules read of the first file
    /// ([`crate::fourd::scan`]); `None` for other series and where the
    /// series was not read by the loader.
    pub fourd_head: Option<Box<crate::fourd::scan::SeriesHead>>,
    /// CT only: the slice positions of its files, as the 4D rules compare
    /// them.
    pub z_range: Option<crate::fourd::scan::Z>,
}

impl LoadedStudy {
    /// The Study Instance UID of the series on display: what an object
    /// made from it here (a DRR) is filed under. Empty with no series.
    pub fn displayed_study_uid(&self) -> String {
        self.series
            .get(self.active_series)
            .map(|se| se.study_uid.clone())
            .unwrap_or_default()
    }

    /// Re-detect the 4D groups after the series list changed, keeping
    /// custom groups (see [`crate::fourd::refresh`]).
    pub fn refresh_fourd(&mut self) {
        self.fourd_groups = crate::fourd::refresh(&self.fourd_groups, &self.series);
    }
}

/// How the patient lay for a series: the *Patient Position* of its first
/// file, read when asked (the DRR and the 2D/3D registration need it once,
/// not every series of every folder).
pub fn series_patient_position(series: &SeriesInfo) -> Option<crate::iec::PatientPosition> {
    let first = series.files.first()?;
    let obj = crate::dicomfile::open_scan(first).ok()?;
    str_of(&obj, tags::PATIENT_POSITION).and_then(|s| crate::iec::PatientPosition::from_code(&s))
}

impl SeriesInfo {
    /// Grouping key for the patient level of the data tree.
    pub fn patient_key(&self) -> &str {
        if !self.patient_id.is_empty() {
            &self.patient_id
        } else if !self.patient_name.is_empty() {
            &self.patient_name
        } else {
            "?"
        }
    }

    /// Hounsfield units: what the CT window presets, the HU readout and
    /// every HU threshold are for ([`hounsfield`]).
    pub fn hounsfield(&self) -> bool {
        hounsfield(&self.modality, &self.rescale_type)
    }

    /// What a value of this series is named by: its Rescale Type where that
    /// names one (`US` is "unspecified"), `HU` for any other CT, nothing
    /// for the rest (an MR's numbers are the scanner's own).
    pub fn unit(&self) -> &str {
        let t = self.rescale_type.trim();
        if !t.is_empty() && !t.eq_ignore_ascii_case("US") {
            t
        } else if self.modality.trim().eq_ignore_ascii_case("CT") {
            "HU"
        } else {
            ""
        }
    }

    /// What decides which window a series shares with another on screen
    /// and which presets it takes: its modality, with its unit when that is
    /// not Hounsfield (`CT`, `CT RSP`, `MR`, `PT`). A proton CT in RSP and
    /// an x-ray CT in HU are both Modality CT, and one window for both would
    /// be meaningless on one of them.
    pub fn window_kind(&self) -> String {
        let m = self.modality.trim().to_uppercase();
        let unit = self.unit();
        if self.hounsfield() || unit.is_empty() {
            m
        } else {
            format!("{m} {}", unit.to_uppercase())
        }
    }

    /// The series as the 4D detection reads it.
    pub fn fourd_input(&self) -> crate::fourd::scan::Input<'_> {
        crate::fourd::scan::Input {
            uid: &self.uid,
            study: &self.study_uid,
            modality: &self.modality,
            number: self.series_number,
            description: &self.description,
            head: self.fourd_head.as_deref(),
            temporal: self.temporal_id,
            z: self.z_range,
            image: true,
        }
    }
}

#[derive(Default, Clone)]
pub struct PatientMeta {
    pub patient_name: String,
    pub patient_id: String,
    pub study_date: String,
    pub study_description: String,
    /// StudyID (0020,0010), see [`SeriesInfo::study_id`].
    pub study_id: String,
}

/// Everything found in a directory, with the primary series volume loaded.
#[derive(Clone)]
pub struct LoadedStudy {
    pub meta: PatientMeta,
    pub series: Vec<SeriesInfo>,
    pub active_series: usize,
    /// The displayed volume. Shared, not copied: every background job (a
    /// registration, a segmentation engine, an export) works on the same
    /// allocation the views draw from, and a series switch replaces it.
    pub volume: Arc<Volume>,
    /// All RT Structure Sets found in the folder (e.g. one per 4DCT phase).
    /// The application selects the active one per study slot.
    pub structure_sets: Vec<StructureSet>,
    /// DICOM Segmentation series - imported SEG objects and everything the
    /// interactive tools paint. Each keeps the voxel lattice it was made on
    /// and names the image series it belongs to.
    pub seg_series: Vec<SegSeries>,
    pub doses: Vec<DoseGrid>,
    pub plans: Vec<PlanInfo>,
    /// The 2D images: DX / CR radiographs and RTIMAGE (DRR / portal)
    /// projections, and the additional objects (secondary captures, a
    /// scanner's protocol pages) told apart by [`PlanarImage::kind`].
    pub planar_images: Vec<PlanarImage>,
    /// REG spatial registration objects found in the folder.
    pub registrations: Vec<SpatialReg>,
    /// RT (Ion) Beams Treatment Records.
    pub treat_records: Vec<TreatRecord>,
    /// Structured Reports and a scanner's report pages: dose reports, the
    /// patient protocol, read as tables ([`crate::report`]).
    pub reports: Vec<crate::report::Report>,
    /// Patient setups found from radiographs: the 2D/3D registrations made
    /// here (not read from files).
    pub setups: Vec<crate::setup::SetupResult>,
    /// 2D contours on the planar images ([`crate::planar_structs`]): drawn,
    /// projected from the structures, carried by a 2D/2D registration, or
    /// read from presentation states.
    pub planar_structs: Vec<crate::planar_structs::PlanarStructureSet>,
    /// 2D/2D registrations made here ([`crate::registration::planar`]).
    pub planar_regs: Vec<crate::registration::planar::PlanarReg>,
    /// 4D sub-studies recognised among (or built by hand from) `series`.
    pub fourd_groups: Vec<crate::fourd::FourDGroup>,
    /// Respiratory traces kept out of `planar_images` (placeholder captures
    /// naming the 4D series they belong to, [`crate::fourd::RespTrace`]).
    pub resp_traces: Vec<crate::fourd::RespTrace>,
    pub warnings: Vec<String>,
    pub default_window: (f32, f32),
}

impl Default for LoadedStudy {
    /// Nothing loaded: no series, no volume, nothing else.
    fn default() -> Self {
        LoadedStudy {
            meta: PatientMeta::default(),
            series: Vec::new(),
            active_series: 0,
            volume: Arc::new(Volume::empty()),
            structure_sets: Vec::new(),
            seg_series: Vec::new(),
            doses: Vec::new(),
            plans: Vec::new(),
            planar_images: Vec::new(),
            registrations: Vec::new(),
            treat_records: Vec::new(),
            reports: Vec::new(),
            setups: Vec::new(),
            planar_structs: Vec::new(),
            planar_regs: Vec::new(),
            fourd_groups: Vec::new(),
            resp_traces: Vec::new(),
            warnings: Vec::new(),
            default_window: (40.0, 400.0),
        }
    }
}

impl LoadedStudy {
    /// Whether this workspace holds a reconstructed image volume.
    ///
    /// A study with none is not an error: a folder or a handful of files can
    /// hold nothing but RT images, a structure set or a plan. Everything that
    /// needs voxels asks this first; see [`Volume::empty`].
    pub fn has_volume(&self) -> bool {
        !self.volume.is_empty()
    }

    /// The planar image of SOP Instance UID `uid`.
    pub fn planar_by_uid(&self, uid: &str) -> Option<usize> {
        if uid.is_empty() {
            return None;
        }
        self.planar_images
            .iter()
            .position(|p| p.sop_instance_uid == uid)
    }

    /// Whether any planar image is a projection (a radiograph, an RT
    /// image, a DRR) rather than an additional object; the 2D/3D
    /// registration and the setup tools ask this.
    pub fn has_radiographs(&self) -> bool {
        self.radiographs().next().is_some()
    }

    /// The projection images among `planar_images`, with their indices:
    /// what the radiograph pickers offer.
    pub fn radiographs(&self) -> impl Iterator<Item = (usize, &PlanarImage)> {
        self.planar_images
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == extras::PlanarKind::Projection)
    }
}

pub const IMAGE_MODALITIES: &[&str] = &["CT", "MR", "PT", "NM", "US", "OT"];
/// The modalities whose images come as a stack of slices: a series of them
/// without positions is one that was meant to be a volume. Ultrasound and
/// `OT` are left out - unpositioned frames are what they normally are.
const TOMOGRAPHIC: &[&str] = &["CT", "MR", "PT", "NM"];
/// Modalities treated as 2D projection images (no volume reconstruction).
const PLANAR_MODALITIES: &[&str] = extras::PROJECTION_MODALITIES;

/// What the loader makes of one DICOM file, from its header alone: the
/// decision [`load_files`] takes per file, also asked by the PACS tools so
/// a listing says what each series would become.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileClass {
    /// A slice of an image volume (CT, MR, PT, ...).
    Volume,
    /// A projection image: a radiograph, an RT image, a DRR.
    Projection,
    /// An additional object: a secondary capture, a report page, any image
    /// without a position in a series that has none. A page whose text
    /// can be read back becomes a report when it is loaded.
    Additional,
    /// A Structured Report: a dose report, a measurement report, any SR.
    Report,
    Structures,
    Segmentation,
    Dose,
    Plan,
    Registration,
    Record,
    /// A grayscale or colour softcopy presentation state: its graphic
    /// annotations are read as a planar structure set ([`crate::gsps`]).
    Presentation,
    /// Readable as DICOM, but nothing here reads it: an object without an
    /// image ([`crate::sop::is_non_image`]: a PDF, a presentation state, a
    /// key object selection), or an image that fits nowhere.
    Other,
}

impl FileClass {
    pub fn label(self) -> &'static str {
        match self {
            FileClass::Volume => "image volume",
            FileClass::Projection => "planar image",
            FileClass::Additional => "additional object",
            FileClass::Report => "report",
            FileClass::Structures => "structure set",
            FileClass::Segmentation => "segmentation",
            FileClass::Dose => "dose",
            FileClass::Plan => "plan",
            FileClass::Registration => "registration",
            FileClass::Record => "treatment record",
            FileClass::Presentation => "presentation state",
            FileClass::Other => "other",
        }
    }
}

/// Classify one file by its Modality, its SOP class, whether it carries an
/// Image Position (Patient) and whether any file of its series does.
pub fn classify(
    modality: &str,
    sop_class: &str,
    has_geometry: bool,
    series_positioned: bool,
) -> FileClass {
    if modality == "RTSTRUCT" || sop_class == SOP_RTSTRUCT {
        FileClass::Structures
    } else if modality == "SEG" || sop_class == dicomseg::SOP_SEG {
        FileClass::Segmentation
    } else if modality == "RTDOSE" || sop_class == SOP_RTDOSE {
        FileClass::Dose
    } else if modality == "RTPLAN"
        || modality == "RTIONPLAN"
        || sop_class == SOP_RTPLAN
        || sop_class == SOP_RTIONPLAN
    {
        FileClass::Plan
    } else if modality == "REG" || extras::is_reg_sop(sop_class) {
        FileClass::Registration
    } else if modality == "RTRECORD" || extras::is_record_sop(sop_class) {
        FileClass::Record
    } else if sop_class == crate::sop::SOP_ENCAPSULATED_PDF {
        // A PDF filed with the study (a findings report): read as a report,
        // shown as its pages. Asked before the single-image checks below,
        // which would take it (`OT`, unpositioned) for an additional object
        // and look for pixels it does not have.
        FileClass::Report
    } else if sop_class == crate::sop::SOP_GSPS || sop_class == crate::sop::SOP_COLOR_SOFTCOPY_PS {
        // A softcopy presentation state: its graphics are 2D contours.
        // Asked before the non-image check, which claims the other
        // presentation states.
        FileClass::Presentation
    } else if extras::is_non_image_sop(sop_class) {
        // Another document, a presentation state, a selection of keys: no
        // pixels to decode, whatever the Modality and however alone in its
        // series it is. Asked before the SR check, since a key object
        // selection is encoded as an SR.
        FileClass::Other
    } else if modality == "SR" || crate::report::is_sr_sop(sop_class) {
        FileClass::Report
    } else if extras::is_secondary_capture_sop(sop_class) {
        // A secondary capture is never a slice, whatever its Modality says:
        // a scanner's protocol page comes as `CT`.
        FileClass::Additional
    } else if extras::is_projection(modality, sop_class) && !has_geometry {
        FileClass::Projection
    } else if !series_positioned {
        // An image whose series carries no position anywhere: readable on
        // its own, but not part of any volume. A projection modality is a
        // radiograph; anything else is an additional object.
        if extras::is_projection(modality, sop_class) {
            FileClass::Projection
        } else {
            FileClass::Additional
        }
    } else if has_geometry
        && (IMAGE_MODALITIES.contains(&modality)
            || PLANAR_MODALITIES.contains(&modality)
            || modality.is_empty())
    {
        FileClass::Volume
    } else {
        FileClass::Other
    }
}

pub fn load_directory(dir: &Path, progress: &Progress) -> Result<LoadedStudy> {
    load_directory_with(dir, progress, true)
}

/// [`load_directory`] without reconstructing a volume - see
/// [`load_files_to_merge`].
pub fn load_directory_to_merge(dir: &Path, progress: &Progress) -> Result<LoadedStudy> {
    load_directory_with(dir, progress, false)
}

fn load_directory_with(dir: &Path, progress: &Progress, with_volume: bool) -> Result<LoadedStudy> {
    progress.set("Scanning directory");

    let files = walk_files(dir);
    if files.is_empty() {
        bail!("No files found in {}", dir.display());
    }
    load_files_with(&files, &dir.display().to_string(), progress, with_volume)
}

/// Every file under `dir`, links followed, in the order the walk meets them
/// (the load sorts them).
fn walk_files(dir: &Path) -> Vec<PathBuf> {
    walkdir::WalkDir::new(dir)
        .follow_links(true)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .collect()
}

/// The files a list of sources stands for, each once: a folder is every
/// file under it (walked as [`load_directory`] walks it), a file is itself.
///
/// The sources are what a workspace was loaded from, as the session keeps
/// them, and they overlap: a folder opened and then a folder inside it
/// added, a study folder of the PACS beside the folder of one of its series
/// (the station files what it saves *beside* a study's series, so a study
/// folder holds files of its own and a series folder too), a file and the
/// folder it lies in. Each is made absolute first (a source that no longer
/// resolves is taken as written), so the same file reached two ways is the
/// same path, and kept the first time it is met.
pub fn source_files(sources: &[PathBuf]) -> Vec<PathBuf> {
    let mut seen: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
    let mut out = Vec::new();
    for src in sources {
        let src = src.canonicalize().unwrap_or_else(|_| src.clone());
        let files = if src.is_dir() {
            walk_files(&src)
        } else {
            vec![src]
        };
        for f in files {
            if seen.insert(f.clone()) {
                out.push(f);
            }
        }
    }
    out
}

/// Load what a list of sources holds (folders and files, overlapping or
/// not) as one study: [`source_files`], read once, in one pass. What
/// *Restore last session* reloads a workspace with.
///
/// One load rather than one per source and a merge of each into the last:
/// a merge of sources that overlap finds the series of the overlap twice
/// and says so (*N series were already present*), though nobody added
/// anything twice; and a workspace whose session lists every radiograph as
/// a file of its own (a selection of the PACS that took part of a folder)
/// would otherwise be that many loads in a row, each waiting for the next
/// frame to land and start the next.
pub fn load_sources(sources: &[PathBuf], origin: &str, progress: &Progress) -> Result<LoadedStudy> {
    load_sources_with(sources, origin, progress, true)
}

/// [`load_sources`] for merging into a workspace that is open: everything
/// but the volume, as [`load_files_to_merge`].
pub fn load_sources_to_merge(
    sources: &[PathBuf],
    origin: &str,
    progress: &Progress,
) -> Result<LoadedStudy> {
    load_sources_with(sources, origin, progress, false)
}

fn load_sources_with(
    sources: &[PathBuf],
    origin: &str,
    progress: &Progress,
    with_volume: bool,
) -> Result<LoadedStudy> {
    progress.set("Scanning the sources");
    let files = source_files(sources);
    if files.is_empty() {
        bail!("No files found in {origin}");
    }
    load_files_with(&files, origin, progress, with_volume)
}

/// Load an explicit list of DICOM files (*File ▶ Add DICOM file(s)*).
///
/// The same code path as [`load_directory`] - the only difference is where
/// the list of files came from. Opening three RT images, one structure set or
/// a single slice is therefore not a special mode with its own rules; it is
/// an ordinary study that happens to be small, and it merges into a workspace
/// exactly like a folder does.
///
/// `origin` names what is being opened, for error messages only.
pub fn load_files(files: &[PathBuf], origin: &str, progress: &Progress) -> Result<LoadedStudy> {
    load_files_with(files, origin, progress, true)
}

/// [`load_files`] for merging into a workspace (*File ▶ Add DICOM folder*
/// on one that is open): everything but the volume.
///
/// A merge keeps the workspace's own volume and only adds series and RT
/// objects to its tree, so the primary series the load would reconstruct -
/// every slice decoded, the most expensive part of a load by far - was
/// thrown away. The study comes back with an empty volume and its series
/// listed, `active_series` pointing at the one that would have been shown.
pub fn load_files_to_merge(
    files: &[PathBuf],
    origin: &str,
    progress: &Progress,
) -> Result<LoadedStudy> {
    load_files_with(files, origin, progress, false)
}

fn load_files_with(
    files: &[PathBuf],
    origin: &str,
    progress: &Progress,
    with_volume: bool,
) -> Result<LoadedStudy> {
    if files.is_empty() {
        bail!("No files to open");
    }
    progress.set(format!("Reading headers of {} files", files.len()));

    // Everything below keeps the order files arrive in - which series is
    // met first, which structure set, which dose. A folder's listing comes
    // in whatever order the file system keeps (on ext4 that is a hash of
    // the name, seeded per disk), so the same folder could load its series
    // in a different order on another machine. Sorted, it cannot.
    let mut files = files.to_vec();
    files.sort();
    let files = &files[..];

    // Parallel header-only scan.
    struct Scanned {
        path: PathBuf,
        modality: String,
        sop_class: String,
        series_uid: String,
        series_desc: String,
        study_uid: String,
        series_number: Option<i64>,
        temporal_id: Option<i64>,
        suv_bw: Option<f64>,
        rescale_type: String,
        for_uid: String,
        datetime: String,
        has_geometry: bool,
        meta: PatientMeta,
        /// CT only (see [`SeriesInfo::fourd_head`]).
        fourd_head: Option<Box<crate::fourd::scan::SeriesHead>>,
        z: Option<i64>,
    }

    let scanned: Vec<Scanned> = files
        .par_iter()
        .filter_map(|path| {
            let obj = crate::dicomfile::open_scan(path).ok()?;
            let modality = str_of(&obj, tags::MODALITY).unwrap_or_default();
            let sop_class = str_of(&obj, tags::SOP_CLASS_UID).unwrap_or_default();
            let series_uid = str_of(&obj, tags::SERIES_INSTANCE_UID).unwrap_or_default();
            let series_desc = str_of(&obj, tags::SERIES_DESCRIPTION).unwrap_or_default();
            let study_uid = str_of(&obj, tags::STUDY_INSTANCE_UID).unwrap_or_default();
            let series_number = i32_of(&obj, tags::SERIES_NUMBER).map(i64::from);
            let temporal_id = i32_of(&obj, tags::TEMPORAL_POSITION_IDENTIFIER).map(i64::from);
            let suv_bw = (modality == "PT").then(|| suv_factor_of(&obj)).flatten();
            let rescale_type = str_of(&obj, tags::RESCALE_TYPE).unwrap_or_default();
            let for_uid = str_of(&obj, tags::FRAME_OF_REFERENCE_UID).unwrap_or_default();
            let datetime = first_datetime(
                &obj,
                &[
                    (tags::SERIES_DATE, tags::SERIES_TIME),
                    (tags::ACQUISITION_DATE, tags::ACQUISITION_TIME),
                ],
            );
            let has_geometry = obj.element(tags::IMAGE_POSITION_PATIENT).is_ok()
                && obj.element(tags::ROWS).is_ok();
            let meta = PatientMeta {
                patient_name: str_of(&obj, tags::PATIENT_NAME).unwrap_or_default(),
                patient_id: str_of(&obj, tags::PATIENT_ID).unwrap_or_default(),
                study_date: str_of(&obj, tags::STUDY_DATE).unwrap_or_default(),
                study_description: str_of(&obj, tags::STUDY_DESCRIPTION).unwrap_or_default(),
                study_id: str_of(&obj, tags::STUDY_ID).unwrap_or_default(),
            };
            let ct = modality == "CT";
            Some(Scanned {
                fourd_head: ct.then(|| Box::new(crate::fourd::scan::SeriesHead::read(&obj))),
                z: if ct {
                    crate::fourd::scan::z_of(&obj)
                } else {
                    None
                },
                path: path.clone(),
                modality,
                sop_class,
                series_uid,
                series_desc,
                study_uid,
                series_number,
                temporal_id,
                suv_bw,
                rescale_type,
                for_uid,
                datetime,
                has_geometry,
                meta,
            })
        })
        .collect();

    let mut warnings = Vec::new();
    let unreadable = files.len() - scanned.len();
    if unreadable > 0 {
        warnings.push(format!(
            "{unreadable} file(s) were not readable as DICOM and were skipped"
        ));
    }
    if scanned.is_empty() {
        bail!("No DICOM files found in {origin}");
    }

    // Classify.
    let mut image_series: Vec<SeriesInfo> = Vec::new();
    let mut rtstruct_files = Vec::new();
    let mut seg_files = Vec::new();
    let mut rtdose_files = Vec::new();
    let mut rtplan_files = Vec::new();
    let mut planar_files = Vec::new();
    let mut reg_files = Vec::new();
    let mut record_files = Vec::new();
    let mut report_files = Vec::new();
    let mut pr_files = Vec::new();
    // What is left out, by the name of its SOP class: said once, in one
    // line, rather than once a file.
    let mut not_shown: std::collections::BTreeMap<String, usize> = Default::default();
    let mut meta = PatientMeta::default();

    // Series are looked up by UID rather than scanned linearly: with many
    // series in one folder the linear form is quadratic in the file count.
    let mut series_index: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();

    // An image file without Image Position Patient cannot be placed in a
    // volume. Judged file by file that would break a series in which one
    // slice happens to lack the tag, so the question is asked of the series:
    // if *nothing* in it is positioned, none of it can be reconstructed and
    // its files are opened as single images instead of being dropped. This
    // is what makes "open this one file" work for an RT image, a scanned
    // document, a secondary capture or a stray unpositioned slice.
    let positioned: std::collections::HashSet<&str> = scanned
        .iter()
        .filter(|s| s.has_geometry)
        .map(|s| s.series_uid.as_str())
        .collect();
    // The series that look like a stack of slices - several images of a
    // tomographic modality, no secondary capture - but carry no position
    // anywhere, so they went to the single images: the one case where "no
    // volume" is news. In the order they are met, with their image count.
    let mut unpositioned: Vec<(&Scanned, usize)> = Vec::new();

    for s in &scanned {
        if meta.patient_id.is_empty() && !s.meta.patient_id.is_empty() {
            meta = s.meta.clone();
        }
        let class = classify(
            &s.modality,
            &s.sop_class,
            s.has_geometry,
            positioned.contains(s.series_uid.as_str()),
        );
        match class {
            FileClass::Structures => rtstruct_files.push(s.path.clone()),
            FileClass::Segmentation => seg_files.push(s.path.clone()),
            FileClass::Dose => rtdose_files.push(s.path.clone()),
            FileClass::Plan => rtplan_files.push(s.path.clone()),
            FileClass::Registration => reg_files.push(s.path.clone()),
            FileClass::Record => record_files.push(s.path.clone()),
            FileClass::Report => report_files.push(s.path.clone()),
            FileClass::Presentation => pr_files.push(s.path.clone()),
            // Both kinds of single image: `load_planar` tells them apart.
            FileClass::Projection | FileClass::Additional => {
                if TOMOGRAPHIC.contains(&s.modality.as_str())
                    && !positioned.contains(s.series_uid.as_str())
                    && !extras::is_secondary_capture_sop(&s.sop_class)
                {
                    match unpositioned
                        .iter_mut()
                        .find(|(u, _)| u.series_uid == s.series_uid)
                    {
                        Some((_, n)) => *n += 1,
                        None => unpositioned.push((s, 1)),
                    }
                }
                planar_files.push(s.path.clone())
            }
            FileClass::Other => {
                *not_shown
                    .entry(crate::sop::name_or_uid(&s.sop_class))
                    .or_default() += 1;
            }
            FileClass::Volume => match series_index.get(s.series_uid.as_str()) {
                Some(&i) => image_series[i].files.push(s.path.clone()),
                None => {
                    series_index.insert(s.series_uid.as_str(), image_series.len());
                    image_series.push(SeriesInfo {
                        uid: s.series_uid.clone(),
                        modality: s.modality.clone(),
                        description: s.series_desc.clone(),
                        patient_id: s.meta.patient_id.clone(),
                        patient_name: s.meta.patient_name.clone(),
                        study_uid: s.study_uid.clone(),
                        study_date: s.meta.study_date.clone(),
                        study_description: s.meta.study_description.clone(),
                        study_id: s.meta.study_id.clone(),
                        series_number: s.series_number,
                        temporal_id: s.temporal_id,
                        suv_bw: s.suv_bw,
                        rescale_type: s.rescale_type.clone(),
                        frame_of_reference_uid: s.for_uid.clone(),
                        series_datetime: s.datetime.clone(),
                        files: vec![s.path.clone()],
                        fourd_head: s.fourd_head.clone(),
                        z_range: None,
                    });
                }
            },
        }
    }

    if !not_shown.is_empty() {
        let total: usize = not_shown.values().sum();
        let kinds: Vec<String> = not_shown
            .iter()
            .map(|(name, n)| {
                let name = if name.is_empty() {
                    "unknown SOP class"
                } else {
                    name
                };
                if *n > 1 {
                    format!("{name} ({n})")
                } else {
                    name.to_string()
                }
            })
            .collect();
        warnings.push(format!(
            "{total} object(s) not displayed: {}",
            kinds.join(", ")
        ));
    }

    // A single unpositioned image (a scanner's dose screen written as a CT
    // image) is no series that failed; two or more are slices without a
    // place. Said whether or not another series made the volume, and in a
    // merge too: it is about these files, not about what is on display.
    unpositioned.retain(|(_, n)| *n > 1);
    if !unpositioned.is_empty() {
        let named: Vec<String> = unpositioned
            .iter()
            .take(3)
            .map(|(s, n)| {
                let name = if !s.series_desc.trim().is_empty() {
                    format!("\"{}\"", s.series_desc.trim())
                } else if let Some(no) = s.series_number {
                    format!("number {no}")
                } else {
                    "without a description".into()
                };
                format!("{} series {name} ({n} images)", s.modality)
            })
            .collect();
        let more = unpositioned.len().saturating_sub(named.len());
        let more = if more > 0 {
            format!(" and {more} more")
        } else {
            String::new()
        };
        let (has, them) = if unpositioned.len() == 1 {
            ("has", "it")
        } else {
            ("have", "them")
        };
        warnings.push(format!(
            "{}{more} {has} no slice positions (Image Position Patient) in any file, so no \
             volume can be made from {them}; the images are listed one by one under Additional",
            named.join(", ")
        ));
    }

    // The slice positions of each CT, for the 4D rules.
    {
        let mut zs: std::collections::HashMap<&str, Vec<i64>> = std::collections::HashMap::new();
        for s in &scanned {
            if let Some(z) = s.z {
                zs.entry(s.series_uid.as_str()).or_default().push(z);
            }
        }
        for se in image_series.iter_mut() {
            if se.fourd_head.is_some() {
                se.z_range = zs
                    .get(se.uid.as_str())
                    .and_then(|v| crate::fourd::scan::Z::of(v.iter().copied()));
            }
        }
    }

    // Default to the series with the most slices (typically the planning CT).
    // Series of equal length - the phases of a 4DCT, say - go by series
    // number, as the scanner numbered them, then by UID, so the order never
    // depends on which file happened to be read first.
    image_series.sort_by(|a, b| {
        b.files
            .len()
            .cmp(&a.files.len())
            .then_with(|| {
                a.series_number
                    .unwrap_or(i64::MAX)
                    .cmp(&b.series_number.unwrap_or(i64::MAX))
            })
            .then_with(|| a.uid.cmp(&b.uid))
    });
    let active_series = 0;

    // No image series is not an error. RT images, a structure set, a plan or
    // a dose grid are perfectly ordinary things to open on their own, and a
    // workspace holding only those is loaded with an empty volume rather than
    // refused; see [`Volume::empty`].
    let (volume, default_window) = match image_series.first() {
        Some(_) if !with_volume => (Volume::empty(), (40.0, 400.0)),
        Some(series) => {
            let (v, w, mut vol_warnings) = load_series_volume(series, progress)?;
            warnings.append(&mut vol_warnings);
            (v, w)
        }
        // What to say about it is decided once the single images are read
        // (below): it depends on what they turned out to be.
        //
        // Keep a usable window rather than the (0, 1) an empty volume would
        // suggest, so the other workspace's display is untouched.
        None => (Volume::empty(), (40.0, 400.0)),
    };
    let no_volume_note_at = warnings.len();

    // RT objects - every structure set is loaded (e.g. one per 4DCT phase);
    // the application chooses which one is active. Each group is parsed in
    // parallel; the files are independent.
    let read_sets = parse_group(
        &rtstruct_files,
        "RTSTRUCT",
        "Parsing RT Structure Sets",
        progress,
        &mut warnings,
        rtstruct::load_noted,
    );
    // What a set lacked and was given here, one line per file; a frame of
    // reference written in the wrong tag is taken only when it is that of
    // the series the set references.
    let mut structure_sets = Vec::with_capacity(read_sets.len());
    for mut read in read_sets {
        let series_for = image_series
            .iter()
            .find(|se| se.uid == read.set.referenced_series_uid)
            .map(|se| se.frame_of_reference_uid.as_str());
        read.settle(series_for);
        if !read.notes.is_empty() {
            warnings.push(format!(
                "RTSTRUCT {} {}",
                read.set.file_name,
                read.notes.join("; ")
            ));
        }
        structure_sets.push(read.set);
    }
    let seg_series = parse_group(
        &seg_files,
        "SEG",
        "Parsing segmentations (SEG)",
        progress,
        &mut warnings,
        dicomseg::load,
    );
    let doses = parse_group(
        &rtdose_files,
        "RTDOSE",
        "Parsing RT Dose",
        progress,
        &mut warnings,
        rtdose::load,
    );
    let plans = parse_group(
        &rtplan_files,
        "RTPLAN",
        "Parsing RT Plan",
        progress,
        &mut warnings,
        rtplan::load,
    );
    // Single images, and among the secondary captures the scanner's pages
    // whose text reads back as a report.
    let mut planar_images = Vec::new();
    let mut reports = Vec::new();
    for obj in parse_group(
        &planar_files,
        "planar image",
        "Loading planar images (DX/RTIMAGE)",
        progress,
        &mut warnings,
        crate::report::load_page,
    ) {
        match obj {
            crate::report::PageObject::Image(img) => planar_images.push(img),
            crate::report::PageObject::Report(r) => reports.push(r),
        }
    }
    // A respiratory trace is no image to look at: kept for its 4D group.
    let mut resp_traces = Vec::new();
    planar_images.retain(
        |img: &PlanarImage| match crate::fourd::RespTrace::of_image(img) {
            Some(t) => {
                resp_traces.push(t);
                false
            }
            None => true,
        },
    );
    if let Some(note) = no_volume_note(
        with_volume && image_series.is_empty() && unpositioned.is_empty(),
        &planar_images,
    ) {
        warnings.insert(no_volume_note_at, note);
    }
    reports.extend(parse_group(
        &report_files,
        "report",
        "Reading reports and documents",
        progress,
        &mut warnings,
        crate::report::load_report,
    ));
    let registrations = parse_group(
        &reg_files,
        "REG",
        "Parsing spatial registrations (REG)",
        progress,
        &mut warnings,
        extras::load_reg,
    );
    for r in registrations.iter().filter(|r| r.deformable) {
        warnings.push(format!(
            "REG {} is a deformable registration - only its rigid matrices are read",
            r.label
        ));
    }
    // Registrations between frames of reference no loaded series has (a
    // setup system's room frames exist in no image): opened as they are,
    // and said once - with how many still name loaded images through their
    // referenced series and instances, which is how they can be applied.
    if !image_series.is_empty() {
        let frames: std::collections::HashSet<&str> = image_series
            .iter()
            .map(|s| s.frame_of_reference_uid.as_str())
            .filter(|f| !f.is_empty())
            .collect();
        let series: std::collections::HashSet<&str> =
            image_series.iter().map(|s| s.uid.as_str()).collect();
        let lost: Vec<&SpatialReg> = registrations
            .iter()
            .filter(|r| {
                let mut fors = r
                    .items
                    .iter()
                    .map(|i| i.for_uid.as_str())
                    .chain([
                        r.frame_of_reference_uid.as_str(),
                        r.grid_source_for_uid.as_str(),
                    ])
                    .filter(|f| !f.is_empty())
                    .peekable();
                fors.peek().is_some() && fors.all(|f| !frames.contains(f))
            })
            .collect();
        if let Some(first) = lost.first() {
            let by_images = lost
                .iter()
                .filter(|r| r.references.iter().any(|u| series.contains(u.as_str())))
                .count();
            warnings.push(format!(
                "{} registration(s) map between frames of reference no loaded series has \
                 (the first: {}); opened as they are{}",
                lost.len(),
                first.label,
                if by_images > 0 {
                    format!(", {by_images} of them naming loaded series through their references")
                } else {
                    String::new()
                }
            ));
        }
    }
    // Presentation states: planar structure sets, their images matched by
    // SOP Instance UID; a set whose images are not all here is kept, and
    // attaches when they arrive.
    let mut planar_structs = Vec::new();
    for (set, notes) in parse_group(
        &pr_files,
        "presentation state",
        "Reading presentation states",
        progress,
        &mut warnings,
        crate::gsps::load,
    ) {
        for n in notes {
            warnings.push(format!("presentation state {}: {n}", set.label));
        }
        let missing = set
            .images
            .iter()
            .filter(|u| !planar_images.iter().any(|p| p.sop_instance_uid == **u))
            .count();
        if missing > 0 {
            warnings.push(format!(
                "presentation state {} references {missing} image(s) not in this load; \
                 its contours attach when they are loaded",
                set.label
            ));
        }
        planar_structs.push(set);
    }
    let treat_records = parse_group(
        &record_files,
        "RTRECORD",
        "Parsing treatment records",
        progress,
        &mut warnings,
        extras::load_record,
    );

    // Frame-of-reference sanity checks, each object against the series it
    // belongs to. A load to be merged into a workspace may reference a
    // series already there, so it only reports what contradicts itself.
    warnings.extend(for_warnings(
        &image_series,
        &structure_sets,
        &seg_series,
        &doses,
        with_volume,
    ));

    let fourd_groups = crate::fourd::detect(&image_series);

    Ok(LoadedStudy {
        meta,
        series: image_series,
        active_series,
        volume: Arc::new(volume),
        structure_sets,
        seg_series,
        doses,
        plans,
        planar_images,
        resp_traces,
        registrations,
        treat_records,
        reports,
        setups: Vec::new(),
        planar_structs,
        planar_regs: Vec::new(),
        fourd_groups,
        warnings,
        default_window,
    })
}

/// The line a load with no image series gets, if any.
///
/// `standalone` is a load that will be a workspace of its own and has no
/// image series to put on display (nor one without slice positions, which
/// says so itself). A load merged into a workspace keeps that workspace's
/// volume, so it has nothing to report here; and a selection that held no
/// image at all - RT objects, reports, records - has none to report either,
/// since nothing in it was meant to be a volume. What is left is a
/// selection of single images, opened in empty views: the note says where
/// they went, naming only the tree sections that actually got some.
fn no_volume_note(standalone: bool, planar: &[PlanarImage]) -> Option<String> {
    if !standalone || planar.is_empty() {
        return None;
    }
    let projections = planar
        .iter()
        .filter(|p| p.kind == crate::extras::PlanarKind::Projection)
        .count();
    let additional = planar.len() - projections;
    let count = |n: usize, what: &str| {
        if n == 1 {
            format!("1 {what} is")
        } else {
            format!("{n} {what}s are")
        }
    };
    let place = match (projections, additional) {
        (p, 0) => format!("{} under Planar images", count(p, "image")),
        (0, a) => format!("{} under Additional", count(a, "object")),
        (p, a) => format!(
            "{} under Planar images, {} under Additional",
            count(p, "image"),
            count(a, "object")
        ),
    };
    Some(format!(
        "No image series in the selection, so there is no volume to scroll; {place}"
    ))
}

/// The frame-of-reference warnings of a load, one line per kind of object
/// and kind of trouble, naming the first few files.
///
/// Every series has a frame of reference of its own (the phases of a 4DCT
/// may each have one, on identical grids), so an object is held to the
/// series it says it was drawn on, never to the volume on display:
///
/// * a structure set or a SEG whose referenced series is loaded is wrong
///   only when its frame of reference differs from that series' - the
///   files contradict each other;
/// * one whose series is not loaded, and a dose (which names no series),
///   is reported only when no loaded series shares its frame of reference
///   at all. `standalone` false (a load to be merged into a workspace,
///   whose series it may reference) skips that question, and so does a
///   load with no image series: nothing is misaligned with nothing.
///
/// None of this changes what a transfer between frames of reference needs
/// (a registration, see [`crate::propagate`]); it only decides what to say.
fn for_warnings(
    series: &[SeriesInfo],
    sets: &[StructureSet],
    segs: &[SegSeries],
    doses: &[DoseGrid],
    standalone: bool,
) -> Vec<String> {
    #[derive(PartialEq)]
    enum Trouble {
        Mismatched,
        Unbound,
    }
    let shared = |f: &str| series.iter().any(|se| se.frame_of_reference_uid == f);
    let check_unbound = standalone && !series.is_empty();
    // An object's own frame of reference and the series it references.
    let judge = |own: &str, referenced: &str| -> Option<Trouble> {
        if own.is_empty() {
            return None;
        }
        let series_of = series
            .iter()
            .find(|se| !referenced.is_empty() && se.uid == referenced);
        match series_of {
            Some(se) => (!se.frame_of_reference_uid.is_empty() && se.frame_of_reference_uid != own)
                .then_some(Trouble::Mismatched),
            None => (check_unbound && !shared(own)).then_some(Trouble::Unbound),
        }
    };
    let mut out = Vec::new();
    let mut report = |kind: &str, names: &[&str], what: &str| {
        const SHOWN: usize = 3;
        if names.is_empty() {
            return;
        }
        let mut list = names[..names.len().min(SHOWN)].join(", ");
        if names.len() > SHOWN {
            list.push_str(&format!(" and {} more", names.len() - SHOWN));
        }
        out.push(format!("{kind} {list}: {what}"));
    };
    fn of<'a>(judged: &[(Option<Trouble>, &'a str)], t: Trouble) -> Vec<&'a str> {
        judged
            .iter()
            .filter(|(j, _)| j.as_ref() == Some(&t))
            .map(|(_, n)| *n)
            .collect()
    }

    let judged: Vec<(Option<Trouble>, &str)> = sets
        .iter()
        .map(|ss| {
            let j = judge(&ss.frame_of_reference_uid, &ss.referenced_series_uid);
            (j, ss.file_name.as_str())
        })
        .collect();
    report(
        "RTSTRUCT",
        &of(&judged, Trouble::Mismatched),
        "frame of reference differs from that of the image series referenced - \
         contours may be misaligned",
    );
    report(
        "RTSTRUCT",
        &of(&judged, Trouble::Unbound),
        "references a series which is not loaded, and no loaded series shares its \
         frame of reference - contours may be misaligned",
    );

    let judged: Vec<(Option<Trouble>, &str)> = segs
        .iter()
        .map(|sr| {
            let j = judge(&sr.grid.frame_of_reference_uid, &sr.referenced_series_uid);
            (j, sr.file_name.as_str())
        })
        .collect();
    report(
        "SEG",
        &of(&judged, Trouble::Mismatched),
        "frame of reference differs from that of the image series referenced - \
         the segments may be misaligned",
    );
    report(
        "SEG",
        &of(&judged, Trouble::Unbound),
        "references a series which is not loaded, and no loaded series shares its \
         frame of reference - the segments may be misaligned",
    );

    let unbound: Vec<&str> = doses
        .iter()
        .filter(|d| check_unbound && !d.frame_of_reference_uid.is_empty())
        .filter(|d| !shared(&d.frame_of_reference_uid))
        .map(|d| d.label.as_str())
        .collect();
    report(
        "RTDOSE",
        &unbound,
        "no loaded image series shares its frame of reference - the overlay may be misaligned",
    );
    out
}

/// Hounsfield units: a CT whose Rescale Type (0028,1054) is absent or
/// `HU`. The CT Image module asks for the type exactly when the values are
/// something else, so a CT that says `RSP` (a proton CT's relative stopping
/// power) or `ED` is not Hounsfield, whatever its Modality.
pub fn hounsfield(modality: &str, rescale_type: &str) -> bool {
    let t = rescale_type.trim();
    modality.trim().eq_ignore_ascii_case("CT") && (t.is_empty() || t.eq_ignore_ascii_case("HU"))
}

/// Whether a series keeps its files' stored integers and their Rescale
/// (see [`crate::volume::Rescale`]) when its values are finer than one
/// unit, instead of rounding them to whole units. Everything but a
/// Hounsfield CT, whose readers all take `data` as whole HU, and an MR,
/// whose numbers the engines read as they are (TotalSynth clips them at
/// fixed values) and whose slopes below 1 lose nothing that matters.
fn keeps_stored_values(modality: &str, rescale_type: &str) -> bool {
    !hounsfield(modality, rescale_type) && !modality.trim().eq_ignore_ascii_case("MR")
}

/// The Rescale under which this image's stored integers go into the volume
/// as they are, and the shift that makes them fit an `i16`: `Some` when the
/// slope is between 0 and 1 (whole units would merge stored values) and the
/// same for every frame. Unsigned 16-bit values are moved down by 32768,
/// the intercept up by as much.
fn stored_rescale(decoded: &dicom_pixeldata::DecodedPixelData<'_>) -> Option<(Rescale, i32)> {
    let rescales = decoded.rescale().ok()?;
    let r = rescales.first()?;
    if rescales
        .iter()
        .any(|o| o.slope != r.slope || o.intercept != r.intercept)
        || !(r.slope > 0.0 && r.slope < 1.0)
        || !r.intercept.is_finite()
    {
        return None;
    }
    let unsigned = decoded.pixel_representation() == dicom_pixeldata::PixelRepresentation::Unsigned;
    let shift = if unsigned && decoded.bits_stored() > 15 {
        32768
    } else {
        0
    };
    Some((
        Rescale {
            slope: r.slope,
            intercept: r.intercept + f64::from(shift) * r.slope,
        },
        shift,
    ))
}

/// Fully load one image series into a `Volume` (parallel decode).
/// Does the modality LUT of this image map every stored value onto an
/// integer that fits an `i16`? Then the pixels can be converted straight
/// into the volume's type; otherwise they go through `f32` and a rounding.
fn integral_rescale(decoded: &dicom_pixeldata::DecodedPixelData<'_>) -> bool {
    let Ok(rescales) = decoded.rescale() else {
        return false;
    };
    let bits = u32::from(decoded.bits_stored().clamp(1, 16));
    let signed = decoded.pixel_representation() == dicom_pixeldata::PixelRepresentation::Signed;
    let (lo, hi) = if signed {
        (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
    } else {
        (0i64, (1i64 << bits) - 1)
    };
    rescales.iter().all(|r| {
        r.slope == 1.0
            && r.intercept.fract() == 0.0
            && (lo as f64 + r.intercept) >= f64::from(i16::MIN)
            && (hi as f64 + r.intercept) <= f64::from(i16::MAX)
    })
}

/// Where one slice of a series sits, from its header alone.
struct SliceGeom {
    pos: Vec3,
    proj: f64,
    rows: usize,
    cols: usize,
    row_dir: Vec3,
    col_dir: Vec3,
    /// [along i (columns), along j (rows)].
    spacing: [f64; 2],
    for_uid: String,
    window: Option<(f32, f32)>,
    thickness: Option<f64>,
}

impl SliceGeom {
    /// Read from a slice's header. What makes a slice unusable as part of a
    /// volume - no position, several frames - is an error here, so the full
    /// load and [`series_grid`] drop the same files.
    fn of(obj: &InMemDicomObject, path: &Path) -> Result<SliceGeom> {
        let ipp = f64s_of(obj, tags::IMAGE_POSITION_PATIENT)
            .filter(|v| v.len() >= 3)
            .with_context(|| format!("missing ImagePositionPatient in {}", path.display()))?;
        let iop = f64s_of(obj, tags::IMAGE_ORIENTATION_PATIENT)
            .filter(|v| v.len() >= 6)
            .unwrap_or_else(|| vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let ps = f64s_of(obj, tags::PIXEL_SPACING)
            .filter(|v| v.len() >= 2)
            .unwrap_or_else(|| vec![1.0, 1.0]);

        let row_dir = Vec3::from_slice(&iop[0..3]).normalized();
        let col_dir = Vec3::from_slice(&iop[3..6]).normalized();
        let normal = row_dir.cross(col_dir).normalized();
        let pos = Vec3::from_slice(&ipp);

        let window = match (
            f64s_of(obj, tags::WINDOW_CENTER).and_then(|v| v.first().copied()),
            f64s_of(obj, tags::WINDOW_WIDTH).and_then(|v| v.first().copied()),
        ) {
            (Some(c), Some(w)) if w > 1.0 => Some((c as f32, w as f32)),
            _ => None,
        };
        // What the pixel decoder reads its geometry from, read the same way.
        let rows = i32_of(obj, tags::ROWS).unwrap_or(0).max(0) as usize;
        let cols = i32_of(obj, tags::COLUMNS).unwrap_or(0).max(0) as usize;
        if i32_of(obj, tags::NUMBER_OF_FRAMES).unwrap_or(1) > 1 {
            bail!(
                "multi-frame image {} not supported as part of a series",
                path.display()
            );
        }
        Ok(SliceGeom {
            pos,
            proj: pos.dot(normal),
            rows,
            cols,
            row_dir,
            col_dir,
            spacing: [ps[1], ps[0]],
            for_uid: str_of(obj, tags::FRAME_OF_REFERENCE_UID).unwrap_or_default(),
            window,
            thickness: f64_of(obj, tags::SLICE_THICKNESS),
        })
    }
}

/// Put a series' slices in stack order - one in-plane size, sorted along the
/// slice normal, duplicates dropped - and return the spacing between them.
/// `geom` reads each slice's [`SliceGeom`].
fn stack_slices<T>(
    slices: &mut Vec<T>,
    geom: impl Fn(&T) -> &SliceGeom,
    warnings: &mut Vec<String>,
) -> f64 {
    // Consistent in-plane dimensions.
    let (rows, cols) = (geom(&slices[0]).rows, geom(&slices[0]).cols);
    let before = slices.len();
    slices.retain(|s| geom(s).rows == rows && geom(s).cols == cols);
    if slices.len() != before {
        warnings.push(format!(
            "{} slice(s) with mismatched dimensions were dropped",
            before - slices.len()
        ));
    }

    // Sort along the slice normal and drop duplicates.
    slices.sort_by(|a, b| {
        geom(a)
            .proj
            .partial_cmp(&geom(b).proj)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    slices.dedup_by(|a, b| (geom(a).proj - geom(b).proj).abs() < 0.01);

    let nz = slices.len();
    if nz > 1 {
        let mut diffs: Vec<f64> = slices
            .windows(2)
            .map(|w| geom(&w[1]).proj - geom(&w[0]).proj)
            .collect();
        diffs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = diffs[diffs.len() / 2];
        let max_dev = diffs
            .iter()
            .map(|d| (d - median).abs())
            .fold(0.0_f64, f64::max);
        if median > 1e-6 && max_dev / median > 0.01 {
            warnings.push(format!(
                "Non-uniform slice spacing (median {:.3} mm, max deviation {:.3} mm) - using median",
                median, max_dev
            ));
        }
        median.max(1e-6)
    } else {
        geom(&slices[0]).thickness.unwrap_or(1.0).max(1e-6)
    }
}

/// The lattice [`load_series_volume`] would build for `series`, from the
/// slice headers alone.
///
/// Rasterizing structures onto a series - for an export, for a copy onto
/// every phase of a 4D group - needs the series' geometry and nothing of its
/// pixels, and decoding them is nearly all of what a load costs. A slice
/// whose header is fine but whose pixels would not decode is part of this
/// lattice and would be left out of the loaded volume; that is the one way
/// the two can differ.
pub fn series_grid(series: &SeriesInfo) -> Result<crate::volume::Grid> {
    let results: Vec<Result<SliceGeom>> = series
        .files
        .par_iter()
        .map(|path| {
            let obj = crate::dicomfile::open_scan(path)?;
            SliceGeom::of(&obj, path)
        })
        .collect();
    let mut slices: Vec<SliceGeom> = results.into_iter().filter_map(Result::ok).collect();
    if slices.is_empty() {
        bail!("No slices of the series could be read");
    }
    let mut warnings = Vec::new();
    let slice_spacing = stack_slices(&mut slices, |g| g, &mut warnings);
    let first = &slices[0];
    Ok(crate::volume::Grid {
        dims: [first.cols, first.rows, slices.len()],
        spacing: [first.spacing[0], first.spacing[1], slice_spacing],
        origin: first.pos,
        row_dir: first.row_dir,
        col_dir: first.col_dir,
        normal: first.row_dir.cross(first.col_dir).normalized(),
        frame_of_reference_uid: first.for_uid.clone(),
    })
}

pub fn load_series_volume(
    series: &SeriesInfo,
    progress: &Progress,
) -> Result<(Volume, (f32, f32), Vec<String>)> {
    progress.set(format!(
        "Loading {} slice(s) of series {}",
        series.files.len(),
        if series.description.is_empty() {
            &series.modality
        } else {
            &series.description
        }
    ));

    struct SliceRec {
        geom: SliceGeom,
        data: Vec<i16>,
        /// Value range of this slice, accumulated while the pixels are still
        /// hot in cache instead of by a second serial pass over the volume.
        min: i16,
        max: i16,
        /// What `data` stands for: the identity for whole units, the file's
        /// own map where its stored integers were kept.
        rescale: Rescale,
    }

    let opts = ConvertOptions::new().with_modality_lut(ModalityLutOption::Default);
    let raw_opts = ConvertOptions::new().with_modality_lut(ModalityLutOption::None);
    let keep_stored = keeps_stored_values(&series.modality, &series.rescale_type);

    let results: Vec<Result<SliceRec>> = series
        .files
        .par_iter()
        .map(|path| -> Result<SliceRec> {
            let obj = crate::dicomfile::open_full(path)?;
            let mut geom = SliceGeom::of(&obj, path)?;

            let decoded = obj
                .decode_pixel_data()
                .with_context(|| format!("decode pixel data of {}", path.display()))?;
            let rows = decoded.rows() as usize;
            let cols = decoded.columns() as usize;
            (geom.rows, geom.cols) = (rows, cols);
            if decoded.number_of_frames() > 1 {
                bail!(
                    "multi-frame image {} not supported as part of a series",
                    path.display()
                );
            }
            let stored = if keep_stored {
                stored_rescale(&decoded)
            } else {
                None
            };
            let mut rescale = Rescale::IDENTITY;
            let mut data: Vec<i16> = if let Some((r, shift)) = stored {
                // Values finer than one unit that are not HU - a proton
                // CT's RSP at a slope of 0.001: the stored integers go in as
                // they are, exact, and the map with them.
                rescale = r;
                let raw: Vec<i32> = decoded
                    .to_vec_with_options(&raw_opts)
                    .with_context(|| format!("convert pixels of {}", path.display()))?;
                raw.iter()
                    .map(|&v| (v - shift).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16)
                    .collect()
            } else if integral_rescale(&decoded) {
                // The common case - a CT with slope 1 and an integer
                // intercept, or no rescale at all: the modality LUT lands
                // exactly on integers, so the pixels go straight into the
                // volume's own type instead of through a slice-sized f32
                // buffer and a rounding pass.
                decoded
                    .to_vec_with_options(&opts)
                    .with_context(|| format!("convert pixels of {}", path.display()))?
            } else {
                let f: Vec<f32> = decoded
                    .to_vec_with_options(&opts)
                    .with_context(|| format!("convert pixels of {}", path.display()))?;
                f.iter()
                    .map(|&v| v.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16)
                    .collect()
            };
            if data.len() < rows * cols {
                bail!(
                    "pixel buffer smaller than Rows×Columns in {}",
                    path.display()
                );
            }
            data.truncate(rows * cols);

            let (mut min, mut max) = (i16::MAX, i16::MIN);
            for &v in &data {
                min = min.min(v);
                max = max.max(v);
            }
            Ok(SliceRec {
                geom,
                data,
                min,
                max,
                rescale,
            })
        })
        .collect();

    let mut warnings = Vec::new();
    let mut slices: Vec<SliceRec> = Vec::with_capacity(results.len());
    for r in results {
        match r {
            Ok(s) => slices.push(s),
            Err(e) => warnings.push(format!("slice skipped: {e:#}")),
        }
    }
    if slices.is_empty() {
        bail!("No slices of the series could be decoded");
    }

    let slice_spacing = stack_slices(&mut slices, |s| &s.geom, &mut warnings);
    let nz = slices.len();

    // One volume, one map. Slices may each carry their own Rescale; where
    // they do not all agree on the first one's, the kept slices are put into
    // whole units after all - what every slice would have been without
    // keeping (`round(raw * slope + intercept)`).
    let rescale = slices[0].rescale;
    if slices.iter().any(|s| s.rescale != rescale) {
        for s in slices.iter_mut().filter(|s| !s.rescale.is_identity()) {
            let r = s.rescale;
            for v in &mut s.data {
                *v = r
                    .value(f64::from(*v))
                    .round()
                    .clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16;
            }
            (s.min, s.max) = s
                .data
                .iter()
                .fold((i16::MAX, i16::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            s.rescale = Rescale::IDENTITY;
        }
    }
    let rescale = slices[0].rescale;

    // The slices go into the volume by value, each pixel buffer freed as
    // soon as it has been copied, so the decoded slices and the contiguous
    // volume are never both whole at once (at 512 × 512 × 300 that would be
    // two 150 MiB copies). Of the slices only the first one's header
    // outlives the loop: the grid and the window are read from it.
    let mut slices = slices.into_iter();
    let Some(SliceRec {
        geom: first,
        data: first_data,
        min: mut min_v,
        max: mut max_v,
        rescale: _,
    }) = slices.next()
    else {
        bail!("No slices of the series could be decoded");
    };
    let (nx, ny) = (first.cols, first.rows);
    let mut data = Vec::with_capacity(nx * ny * nz);
    data.extend_from_slice(&first_data);
    drop(first_data);
    for s in slices {
        min_v = min_v.min(s.min);
        max_v = max_v.max(s.max);
        data.extend_from_slice(&s.data);
        // `s` ends here, and its pixels with it.
    }

    let volume = Volume {
        data,
        rescale,
        dims: [nx, ny, nz],
        spacing: [first.spacing[0], first.spacing[1], slice_spacing],
        origin: first.pos,
        row_dir: first.row_dir,
        col_dir: first.col_dir,
        normal: first.row_dir.cross(first.col_dir).normalized(),
        frame_of_reference_uid: first.for_uid,
        min_value: min_v,
        max_value: max_v,
    };

    let default_window = first
        .window
        .unwrap_or_else(|| default_window_for(series.hounsfield(), &volume));

    Ok((volume, default_window, warnings))
}

/// Merge `src` into `dest` (used by *File ▶ Add folder* and the tree
/// copy/move actions). Series and RT objects already present in `dest`
/// (same UID) are skipped; the displayed volume and all active selections
/// of `dest` are left untouched. Returns human-readable notes about
/// anything that was skipped.
pub fn merge_study(dest: &mut LoadedStudy, src: LoadedStudy) -> Vec<String> {
    let mut notes = Vec::new();

    // Series are the one collection that grows into the hundreds (every
    // phase of a 4DCT is one), so their UIDs are looked up in a set.
    let mut known: std::collections::HashSet<String> =
        dest.series.iter().map(|d| d.uid.clone()).collect();
    let mut skipped = 0usize;
    for s in src.series {
        if !known.insert(s.uid.clone()) {
            skipped += 1;
        } else {
            dest.series.push(s);
        }
    }
    if skipped > 0 {
        notes.push(format!(
            "{skipped} series were already present and were not added again"
        ));
    }

    for ss in src.structure_sets {
        let dup = dest.structure_sets.iter().any(|d| {
            (!ss.sop_instance_uid.is_empty() && d.sop_instance_uid == ss.sop_instance_uid)
                || (ss.sop_instance_uid.is_empty()
                    && !ss.file_name.is_empty()
                    && d.file_name == ss.file_name)
        });
        if !dup {
            dest.structure_sets.push(ss);
        }
    }
    for sr in src.seg_series {
        let dup = dest.seg_series.iter().any(|d| {
            (!sr.sop_instance_uid.is_empty() && d.sop_instance_uid == sr.sop_instance_uid)
                || (sr.sop_instance_uid.is_empty()
                    && !sr.file_name.is_empty()
                    && d.file_name == sr.file_name)
        });
        if !dup {
            dest.seg_series.push(sr);
        }
    }
    for p in src.plans {
        let dup = !p.sop_instance_uid.is_empty()
            && dest
                .plans
                .iter()
                .any(|d| d.sop_instance_uid == p.sop_instance_uid);
        if !dup {
            dest.plans.push(p);
        }
    }
    for d in src.doses {
        let dup = dest.doses.iter().any(|e| {
            e.dims == d.dims
                && e.referenced_plan_uid == d.referenced_plan_uid
                && e.study_uid == d.study_uid
                && e.label == d.label
                && e.max_dose == d.max_dose
        });
        if !dup {
            dest.doses.push(d);
        }
    }
    for t in src.resp_traces {
        if !dest.resp_traces.contains(&t) {
            dest.resp_traces.push(t);
        }
    }
    for img in src.planar_images {
        let dup = dest
            .planar_images
            .iter()
            .any(|e| e.label == img.label && e.rows == img.rows && e.cols == img.cols);
        if !dup {
            dest.planar_images.push(img);
        }
    }
    for r in src.registrations {
        if !dest.registrations.iter().any(|e| e.label == r.label) {
            dest.registrations.push(r);
        }
    }
    for r in src.treat_records {
        if !dest
            .treat_records
            .iter()
            .any(|e| e.label == r.label && e.date == r.date)
        {
            dest.treat_records.push(r);
        }
    }
    for r in src.reports {
        if !dest
            .reports
            .iter()
            .any(|e| e.label == r.label && e.date == r.date && e.file_name == r.file_name)
        {
            dest.reports.push(r);
        }
    }
    // Planar structure sets: one of the same SOP Instance UID (the same
    // presentation state read twice, or a set copied back) takes the
    // other's structures by name; any other is added.
    for ps in src.planar_structs {
        let same = dest.planar_structs.iter_mut().find(|d| {
            (!ps.sop_instance_uid.is_empty() && d.sop_instance_uid == ps.sop_instance_uid)
                || (ps.sop_instance_uid.is_empty()
                    && d.label == ps.label
                    && d.file_name == ps.file_name)
        });
        match same {
            Some(d) => d.merge(ps),
            None => dest.planar_structs.push(ps),
        }
    }
    // 4D groups: carry over custom groups that don't collide with an
    // existing one, then re-detect around them for the merged series list.
    for g in src.fourd_groups {
        let dup = dest.fourd_groups.iter().any(|d| {
            d.members
                .iter()
                .any(|m| g.members.iter().any(|n| n.series_uid == m.series_uid))
        });
        if g.custom && !dup {
            dest.fourd_groups.push(g);
        }
    }
    dest.refresh_fourd();

    dest.warnings.extend(src.warnings);
    notes
}

/// The window a series comes up with when its files name none: the soft
/// tissue window for a Hounsfield CT (a fixed scale), and for anything else
/// (MR, PET, a CT in RSP) the 1st to the 99th percentile of its values,
/// which leaves out the odd bright voxel that would otherwise darken the
/// whole image.
fn default_window_for(hounsfield: bool, volume: &Volume) -> (f32, f32) {
    if hounsfield {
        (40.0, 400.0)
    } else {
        volume
            .rescale
            .window_from_raw(percentile_windows(&volume.data, &[(1.0, 99.0)])[0])
    }
}

/// Windows (centre, width) spanning the `lo`-th to the `hi`-th percentile
/// of a volume's values, one per pair. The volume's minimum is left out
/// when anything else is there: it is the padding outside the field of
/// view (or the empty air of an MR), and counting it would make every low
/// percentile that value.
pub fn percentile_windows(data: &[i16], pairs: &[(f32, f32)]) -> Vec<(f32, f32)> {
    if data.is_empty() {
        return vec![(0.0, 1.0); pairs.len()];
    }
    let mut hist = vec![0u64; 1 << 16];
    let mut min = i16::MAX;
    for &v in data {
        hist[(v as i32 + 32768) as usize] += 1;
        min = min.min(v);
    }
    let pad = (min as i32 + 32768) as usize;
    let mut total = data.len() as u64;
    if total > hist[pad] {
        total -= hist[pad];
        hist[pad] = 0;
    }
    // The value at percentile p: the first whose running count reaches it.
    let value_at = |p: f32| -> f32 {
        let target = ((p.clamp(0.0, 100.0) as f64 / 100.0) * total as f64)
            .ceil()
            .max(1.0) as u64;
        let mut acc = 0u64;
        for (i, &c) in hist.iter().enumerate() {
            acc += c;
            if acc >= target {
                return i as f32 - 32768.0;
            }
        }
        32767.0
    };
    pairs
        .iter()
        .map(|&(lo, hi)| {
            let a = value_at(lo);
            let b = value_at(hi).max(a + 1.0);
            ((a + b) * 0.5, b - a)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_windows_leave_the_padding_and_the_outliers_out() {
        // 1000 voxels of padding at the minimum, 1000 of tissue from 100 to
        // 1099, one outlier.
        let mut data: Vec<i16> = vec![-2000; 1000];
        data.extend((0..1000).map(|i| 100 + i as i16));
        data.push(30000);
        let w = percentile_windows(&data, &[(1.0, 99.0), (0.0, 100.0)]);
        let (c, width) = w[0];
        assert!((c - 600.0).abs() < 15.0, "centred on the tissue: {c}");
        assert!((width - 980.0).abs() < 15.0, "1 to 99 %: {width}");
        assert_eq!(w[1].0 + w[1].1 / 2.0, 30000.0, "100 % is the outlier");
        let mut vol = Volume::empty();
        vol.data = data.clone();
        assert_eq!(default_window_for(true, &vol), (40.0, 400.0));
        assert_eq!(default_window_for(false, &vol), w[0]);
        assert_eq!(percentile_windows(&[], &[(1.0, 99.0)]), vec![(0.0, 1.0)]);
    }

    #[test]
    fn a_file_is_classified_by_its_header_alone() {
        const CT: &str = "1.2.840.10008.5.1.4.1.1.2";
        // A positioned CT slice of a positioned series is a volume slice.
        assert_eq!(classify("CT", CT, true, true), FileClass::Volume);
        // A radiograph has no position; neither has a DRR or a portal image.
        assert_eq!(
            classify("DX", extras::SOP_DX_PRESENTATION, false, false),
            FileClass::Projection
        );
        assert_eq!(
            classify("RTIMAGE", extras::SOP_RTIMAGE, false, false),
            FileClass::Projection
        );
        // A scanner's protocol page is a secondary capture that calls itself
        // CT: an additional object, never a slice nor a radiograph.
        assert_eq!(
            classify("CT", extras::SOP_SECONDARY_CAPTURE, false, false),
            FileClass::Additional
        );
        assert_eq!(
            classify("OT", "1.2.840.10008.5.1.4.1.1.7.4", false, false),
            FileClass::Additional
        );
        // An unpositioned image of a series with no position anywhere is an
        // additional object unless its modality is a projection's.
        assert_eq!(
            classify("MR", "1.2.840.10008.5.1.4.1.1.4", false, false),
            FileClass::Additional
        );
        assert_eq!(
            classify("CR", "1.2.840.10008.5.1.4.1.1.1", false, false),
            FileClass::Projection
        );
        // The RT objects go by Modality or SOP class.
        assert_eq!(
            classify("RTSTRUCT", "", false, false),
            FileClass::Structures
        );
        assert_eq!(classify("", SOP_RTDOSE, false, false), FileClass::Dose);
        assert_eq!(classify("RTIONPLAN", "", false, false), FileClass::Plan);
        // A Structured Report, by its Modality or its SOP class.
        assert_eq!(
            classify("SR", "1.2.840.10008.5.1.4.1.1.88.11", false, true),
            FileClass::Report
        );
        assert_eq!(
            classify("", "1.2.840.10008.5.1.4.1.1.88.67", false, false),
            FileClass::Report
        );
        // Something readable as DICOM that nothing here reads.
        // A grayscale softcopy presentation state: read as 2D contours.
        assert_eq!(
            classify("PR", "1.2.840.10008.5.1.4.1.1.11.1", false, true),
            FileClass::Presentation
        );
        // Another presentation state (a blending one): left out.
        assert_eq!(
            classify("PR", "1.2.840.10008.5.1.4.1.1.11.4", false, true),
            FileClass::Other
        );
        // An encapsulated PDF, alone and unpositioned in its series, is no
        // additional object whatever its Modality: it has no pixels, and is
        // read as a report. Another encapsulated document is left out.
        const PDF: &str = crate::sop::SOP_ENCAPSULATED_PDF;
        assert_eq!(classify("OT", PDF, false, false), FileClass::Report);
        assert_eq!(classify("DOC", PDF, false, false), FileClass::Report);
        assert_eq!(
            classify("DOC", "1.2.840.10008.5.1.4.1.1.104.2", false, false),
            FileClass::Other
        );
        assert_eq!(
            classify("PR", "1.2.840.10008.5.1.4.1.1.11.1", false, false),
            FileClass::Presentation
        );
        // A key object selection is encoded as an SR but is not a report.
        assert_eq!(
            classify("KO", crate::sop::SOP_KEY_OBJECT_SELECTION, false, false),
            FileClass::Other
        );
    }

    #[test]
    fn a_dicom_time_is_seconds_since_midnight() {
        assert_eq!(tm_seconds("000000"), Some(0.0));
        assert_eq!(tm_seconds("120000.000000"), Some(12.0 * 3600.0));
        assert_eq!(
            tm_seconds("13:45:30"),
            Some(13.0 * 3600.0 + 45.0 * 60.0 + 30.0)
        );
        assert_eq!(tm_seconds("1345"), None);
    }

    #[test]
    fn the_suv_factor_is_weight_over_the_decayed_activity() {
        // 70 kg, 370 MBq of an 18F tracer (half-life 6586 s), imaged one
        // half-life later: half the activity is left, so the factor is
        // twice what it would be at the moment of injection.
        let hl = 6586.0;
        let at_once = suv_bw_factor(70.0, 370e6, hl, 0.0).expect("all present");
        let later = suv_bw_factor(70.0, 370e6, hl, hl).expect("all present");
        assert!((at_once - 70_000.0 / 370e6).abs() < 1e-12);
        assert!((later / at_once - 2.0).abs() < 1e-9);
        // A voxel of 5000 Bq/mL an hour after 370 MBq into 70 kg is an SUV
        // of about 1.4: the arithmetic every PET reader knows.
        let f = suv_bw_factor(70.0, 370e6, hl, 3600.0).expect("all present");
        let suv = 5000.0 * f;
        assert!((1.3..1.5).contains(&suv), "SUV {suv}");

        // Nonsense in, nothing out - never a guessed number.
        assert!(suv_bw_factor(0.0, 370e6, hl, 0.0).is_none());
        assert!(suv_bw_factor(70.0, 0.0, hl, 0.0).is_none());
        assert!(suv_bw_factor(70.0, 370e6, 0.0, 0.0).is_none());
        // A scan filed after midnight: the delay wraps instead of going
        // negative.
        assert!(suv_bw_factor(70.0, 370e6, hl, -3600.0).is_none());
        // ... but only within the day: 23 h of delay is a broken header.
        assert!(suv_bw_factor(70.0, 370e6, hl, 23.0 * 3600.0).is_none());
    }
}
