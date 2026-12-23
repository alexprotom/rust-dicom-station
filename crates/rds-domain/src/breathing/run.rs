//! From one CT to a 4D set: the lobes, the fit, the phases written as CT
//! series and the structures carried onto each (*Modules ▶ Image generation
//! ▶ Breathing motion*, the MCP `predict_breathing` tool, the
//! `PredictBreathing` workflow step and `breathing_cli --out` all come
//! here).
//!
//! As a synthetic CT ([`crate::sct`]) the phases are files first and read
//! back through the loader, under `<out>/<study UID>/<series UID>/`, with
//! the source's patient, study and Frame of Reference. Each says in its
//! description which phase it is and that it is predicted, and in its
//! DerivationDescription how it was made; the percent in the description is
//! what makes any program that groups by it (this one after a reload among
//! them) see a 4DCT.

use std::path::Path;

use anyhow::{bail, Context, Result};

use super::fit::Lobes;
use super::{eval, lobes_of_masks, segment_lobes, warp, Breath, Choices, LobeModel, PHASES};
use crate::dicom_export::{self, DerivedImage};
use crate::fourd::{self, FourDGroup};
use crate::geometry::Vec3;
use crate::loader::{self, LoadedStudy, SeriesInfo};
use crate::lungmotion::{self, LungMotion, LOBES};
use crate::nn::device::DevicePref;
use crate::posture::apply::carry_mask_by;
use crate::progress::{Progress, ProgressSink, CANCELLED};
use crate::propagate::{BoxedMask, Propagated};
use crate::sct::series_dir;
use crate::volume::{Grid, Volume};
use crate::workflow::params::{OutputKind, SetChoice};
use crate::workflow::select;
use crate::workflow::session::{file_items, Filing};

/// What every series and structure set made here is called by.
pub const WHAT: &str = "predicted (MONAI-Physio lung surrogate), not acquired";

/// The lobes' colours when they are filed as structures.
const LOBE_COLORS: [[u8; 3]; 5] = [
    [90, 170, 255],
    [40, 100, 220],
    [120, 220, 160],
    [240, 200, 90],
    [40, 160, 100],
];

/// A structure of the CT to carry onto every phase.
#[derive(Clone)]
pub struct Carry {
    pub name: String,
    pub color: [u8; 3],
    /// RT ROI Interpreted Type, empty when unknown.
    pub roi_type: String,
    /// On the CT's grid.
    pub mask: BoxedMask,
    /// It moves as the lung around it does although the lobes leave it out:
    /// a tumour, which the segmentation takes for something else.
    pub with_lungs: bool,
}

/// One prediction to make.
#[derive(Clone)]
pub struct Request {
    pub lobes: LobeModel,
    /// The lobes of [`LobeModel::Drawn`] ([`drawn_lobes`]).
    pub given: Option<Lobes>,
    pub choices: Choices,
    pub device: DevicePref,
    /// The phases to write, percent.
    pub phases: Vec<u32>,
    pub structures: Vec<Carry>,
    /// File the five lobes as structures of each phase too, but for those
    /// that are among `structures` already, by either name.
    pub file_lobes: bool,
    /// Series Number of the first phase; the others follow.
    pub series_number: i64,
}

impl Request {
    /// All ten phases by the default choices.
    pub fn new(series_number: i64) -> Request {
        Request {
            lobes: LobeModel::default(),
            given: None,
            choices: Choices::default(),
            device: DevicePref::Auto,
            phases: PHASES.to_vec(),
            structures: Vec::new(),
            file_lobes: true,
            series_number,
        }
    }
}

/// A phase that was written.
#[derive(Clone, Debug)]
pub struct MadePhase {
    pub percent: u32,
    pub series_uid: String,
    /// The lungs in it, cm3.
    pub lungs_cm3: f64,
    /// How far the lungs' surface moves from the CT: the mean and the
    /// largest of the model's vertices, mm.
    pub moved_mean: f64,
    pub moved_max: f64,
}

/// How far a carried structure travels over the phases.
#[derive(Clone, Debug)]
pub struct Excursion {
    pub name: String,
    /// Peak to peak of its centroid, mm.
    pub mm: f64,
}

/// A prediction, written and read back.
pub struct Outcome {
    /// The phases' series, their structure sets and the 4D group, to merge
    /// into the source's workspace ([`loader::merge_study`]); no volume.
    pub study: LoadedStudy,
    pub group: String,
    pub phases: Vec<MadePhase>,
    pub excursions: Vec<Excursion>,
    pub fit: FitReport,
    /// What the reader should know before trusting it.
    pub cautions: Vec<String>,
    pub device: String,
    pub elapsed_secs: f64,
}

/// The fit's numbers.
#[derive(Clone, Copy, Debug)]
pub struct FitReport {
    pub coefficients: [f64; lungmotion::MODES],
    /// The lung surface against the patient's lobes, mm.
    pub mean: f64,
    pub p95: f64,
}

/// Bytes a first run downloads into `root`.
pub fn download_needed(lobes: LobeModel, root: &Path) -> u64 {
    lungmotion::download_needed(root) + lobes.download_needed(root)
}

/// What a series must be for this: a CT in Hounsfield units.
pub fn accepts(series: &SeriesInfo) -> Result<()> {
    if !series.hounsfield() {
        bail!("breathing motion is predicted from a CT in Hounsfield units");
    }
    Ok(())
}

/// `Predicted breathing 30% from <source>`, at most 64 characters.
pub fn description(percent: u32, source: &str) -> String {
    let base = format!("Predicted breathing {percent}%");
    let s = source.trim();
    let whole = if s.is_empty() {
        base
    } else {
        format!("{base} from {s}")
    };
    whole.chars().take(64).collect()
}

/// What makes the result less than usual, in words.
fn cautions(breath: &Breath) -> Vec<String> {
    let mut out = Vec::new();
    if breath.lobes.cut_off() {
        out.push(
            "The lungs run out of the scan: the model fills in what is not shown, and the \
             motion near the scan's end is a guess."
                .to_string(),
        );
    }
    let fit = &breath.fit;
    let list = |v: &[usize]| {
        v.iter()
            .map(|m| (m + 1).to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let bound = fit.at_bound();
    if !bound.is_empty() {
        out.push(format!(
            "The lungs' shape is past what the shape model covers (mode {} at its limit).",
            list(&bound)
        ));
    }
    let far: Vec<usize> = breath
        .model
        .unusual(&fit.coefficients)
        .iter()
        .enumerate()
        .filter(|(m, v)| v.abs() > 3.0 && !bound.contains(m))
        .map(|(m, _)| m)
        .collect();
    if !far.is_empty() {
        out.push(format!(
            "The lungs' shape is unlike the eleven training patients' (mode {} more than 3 of \
             their standard deviations away): the motion is extrapolated.",
            list(&far)
        ));
    }
    let apart = fit.apart();
    if apart.p95 > 10.0 {
        out.push(format!(
            "The lung model follows the lobes poorly ({:.1} mm mean, {:.1} mm at the 95th \
             percentile).",
            apart.mean, apart.p95
        ));
    }
    out
}

fn stop(sink: &dyn ProgressSink) -> Result<()> {
    if sink.cancelled() {
        bail!(CANCELLED);
    }
    Ok(())
}

/// Predict the phases of `volume` (the series `source`) and write them as
/// CT series of the source's study under `out_root`. Blocking; observe and
/// cancel through `progress`. `root` is the model folder.
pub fn predict(
    volume: &Volume,
    source: &SeriesInfo,
    req: &Request,
    root: &Path,
    out_root: &Path,
    progress: &Progress,
) -> Result<Outcome> {
    accepts(source)?;
    if volume.data.is_empty() {
        bail!("no image to predict from");
    }
    let start = std::time::Instant::now();
    let lobes = match &req.given {
        Some(l) => l.clone(),
        None => {
            progress.set_outer(0.0, 0.45);
            progress.set("Finding the lung lobes");
            segment_lobes(volume, req.lobes, req.device, root, progress)?
        }
    };
    let mut o = predict_from_lobes(volume, source, lobes, req, root, out_root, progress)?;
    o.elapsed_secs = start.elapsed().as_secs_f64();
    Ok(o)
}

/// What is drawn on one series, as a study of its own: the structure sets
/// and segmentations that name the series, or that name none and share its
/// frame of reference. [`carries`] and [`drawn_lobes`] look nowhere else: in
/// a 4DCT the other phases have structures of the same names, a breath away.
pub fn drawn_on(study: &LoadedStudy, series: &SeriesInfo, frame: &str) -> LoadedStudy {
    let on = |uid: &str, f: &str| {
        if uid.is_empty() {
            !f.is_empty() && f == frame
        } else {
            uid == series.uid
        }
    };
    LoadedStudy {
        structure_sets: study
            .structure_sets
            .iter()
            .filter(|s| on(&s.referenced_series_uid, &s.frame_of_reference_uid))
            .cloned()
            .collect(),
        seg_series: study
            .seg_series
            .iter()
            .filter(|s| on(&s.referenced_series_uid, &s.grid.frame_of_reference_uid))
            .cloned()
            .collect(),
        ..LoadedStudy::default()
    }
}

/// What a lobe is called: TotalSegmentator's name, TG-263's, and the one of
/// VISTA-3D and NV-Segment-CTMR (`left lung upper lobe`), whose lobes the
/// shape model was made from.
fn lobe_names(name: &str) -> [String; 3] {
    let tg = crate::zoo::tg263_name(name).unwrap_or_else(|| name.to_string());
    let vista = match name.split('_').collect::<Vec<_>>()[..] {
        [lung, part, lobe, side] => format!("{side} {lung} {part} {lobe}"),
        _ => name.to_string(),
    };
    [name.to_string(), tg, vista]
}

/// The five lobes among the structures of a CT, by TotalSegmentator's names,
/// TG-263's or VISTA-3D's.
pub fn drawn_lobes(study: &LoadedStudy, series: &SeriesInfo, volume: &Volume) -> Result<Lobes> {
    let grid = volume.grid();
    let study = &drawn_on(study, series, &grid.frame_of_reference_uid);
    let mut masks: [Vec<u8>; 5] = Default::default();
    let mut missing = Vec::new();
    for (l, name) in LOBES.iter().enumerate() {
        let names = lobe_names(name);
        let found = names.iter().find_map(|n| {
            select::find_on_series(study, n, &series.uid, &grid.frame_of_reference_uid)
        });
        match found {
            Some(s) => masks[l] = s.mask_on(&grid)?,
            None => missing.push(format!("{} ({})", names[0], names[1])),
        }
    }
    if !missing.is_empty() {
        bail!(
            "no structure on the CT for the lobes {}",
            missing.join(", ")
        );
    }
    lobes_of_masks(volume, &masks)
}

/// [`predict`] with the lobes given.
pub fn predict_from_lobes(
    volume: &Volume,
    source: &SeriesInfo,
    lobes: Lobes,
    req: &Request,
    root: &Path,
    out_root: &Path,
    progress: &Progress,
) -> Result<Outcome> {
    let start = std::time::Instant::now();
    accepts(source)?;
    if req.phases.is_empty() || req.phases.iter().any(|&p| p > 100) {
        bail!("the phases to predict are percentages from 0 to 100");
    }
    if !(0.0..=100.0).contains(&req.choices.source_phase) {
        bail!("the phase of the CT is a percentage from 0 to 100");
    }
    let dims = volume.dims;
    if lobes.grid.dims != dims || req.structures.iter().any(|s| s.mask.dims() != dims) {
        bail!("the lobes and the structures must be on the CT's grid");
    }
    lobes.check()?;
    stop(progress)?;

    progress.set_outer(0.45, 0.1);
    progress.set("Reading the lung motion model");
    let model = LungMotion::load(root, progress)?;
    progress.set("Fitting the lung model");
    let mut carried: Vec<Carry> = req.structures.clone();
    if req.file_lobes {
        for (l, name) in LOBES.iter().enumerate() {
            let names = lobe_names(name);
            if carried
                .iter()
                .any(|c| names.iter().any(|n| n.eq_ignore_ascii_case(&c.name)))
            {
                continue;
            }
            let mask: Vec<u8> = lobes
                .labels
                .iter()
                .map(|&v| (v as usize == l + 1) as u8)
                .collect();
            carried.push(Carry {
                name: name.to_string(),
                color: LOBE_COLORS[l],
                roi_type: String::new(),
                mask: BoxedMask::pack(&mask, dims),
                with_lungs: true,
            });
        }
    }
    let with: Vec<&BoxedMask> = carried
        .iter()
        .filter(|c| c.with_lungs)
        .map(|c| &c.mask)
        .collect();
    let breath = Breath::new(model, lobes, &with, req.choices, progress)?;
    let cautions = cautions(&breath);
    let grid = volume.grid();
    let centres: Vec<Option<Vec3>> = carried.iter().map(|c| centroid(&c.mask, &grid)).collect();
    let source_cm3: Vec<f64> = carried
        .iter()
        .map(|c| c.mask.count() as f64 * grid.voxel_cm3())
        .collect();

    let study_uid = if source.study_uid.is_empty() {
        "unknown"
    } else {
        &source.study_uid
    };
    let n = req.phases.len();
    let mut tracks: Vec<Vec<Vec3>> = vec![Vec::with_capacity(n); carried.len()];
    let mut phases = Vec::with_capacity(n);
    let mut files = Vec::new();
    // A phase's structures wait as boxes until its series is read back.
    let mut moved: Vec<Vec<BoxedMask>> = Vec::with_capacity(n);
    for (i, &percent) in req.phases.iter().enumerate() {
        progress.set_outer(0.55 + 0.4 * i as f32 / n as f32, 0.4 / n as f32);
        progress.set(format!("Phase {percent}% ({} of {n})", i + 1));
        let motion = breath.motion(percent as f64, progress)?;
        let (pull, push) = (breath.pull(&motion), breath.push(&motion));
        stop(progress)?;
        let made = warp(volume, &pull);
        let there: Vec<BoxedMask> = carried
            .iter()
            .map(|c| {
                carry_mask_by(
                    &c.mask,
                    &grid,
                    |p| p + push.sample_patient(p),
                    |p| p + pull.sample_patient(p),
                )
            })
            .collect();
        for (t, c) in tracks.iter_mut().zip(&centres) {
            if let Some(c) = *c {
                t.push(c + push.sample_patient(c));
            }
        }
        let series_uid = dicom_export::new_uid();
        let written = dicom_export::write_derived_image_series(
            &made,
            source,
            &series_dir(out_root, study_uid, &series_uid),
            &DerivedImage {
                series_uid: &series_uid,
                description: &description(percent, &source.description),
                derivation: &derivation(percent, source, req),
                series_number: req.series_number + i as i64,
                window: (-500.0, 1500.0),
                made_by: "Predicted breathing",
            },
            progress,
        )?;
        files.extend(written.files);
        let lengths: Vec<f64> = motion.iter().map(|v| v.length()).collect();
        phases.push(MadePhase {
            percent,
            series_uid,
            lungs_cm3: breath.lungs_cm3(&pull),
            moved_mean: lengths.iter().sum::<f64>() / lengths.len().max(1) as f64,
            moved_max: lengths.iter().fold(0.0, |a, &b| a.max(b)),
        });
        moved.push(there);
    }

    progress.set_outer(0.95, 0.05);
    progress.set("Reading the phases back");
    let mut study = loader::load_files_to_merge(&files, &out_root.display().to_string(), progress)
        .context("read the predicted phases back")?;
    let index_of = |study: &LoadedStudy, uid: &str| {
        study
            .series
            .iter()
            .position(|s| s.uid == uid)
            .context("a predicted phase was not read back")
    };
    let mut picked = Vec::with_capacity(n);
    for p in &phases {
        picked.push(index_of(&study, &p.series_uid)?);
    }
    let types: Vec<String> = carried.iter().map(|c| c.roi_type.clone()).collect();
    for ((p, masks), &at) in phases.iter().zip(moved).zip(&picked) {
        if carried.is_empty() {
            break;
        }
        stop(progress)?;
        progress.set(format!("Structures of phase {}%", p.percent));
        let items: Vec<Propagated> = carried
            .iter()
            .zip(&masks)
            .zip(&source_cm3)
            .map(|((c, m), &cm3)| {
                let voxels = m.count();
                let now = voxels as f64 * grid.voxel_cm3();
                Propagated {
                    name: c.name.clone(),
                    color: c.color,
                    mask: m.mask(),
                    voxels,
                    source_cm3: cm3,
                    result_cm3: now,
                    mapped_cm3: now,
                    source_surface_cm3: None,
                    rigid_residual_mm: None,
                }
            })
            .collect();
        let series = study.series[at].clone();
        file_items(
            &mut study,
            &series,
            &grid,
            &items,
            &types,
            &Filing {
                kind: OutputKind::Structures,
                set: SetChoice::New,
                set_label: &format!("Predicted {}%", p.percent),
                clash: None,
                taken: None,
            },
        )?;
    }
    let group = group(&mut study, &picked)?;
    progress.set_outer(0.0, 1.0);
    let excursions = carried
        .iter()
        .zip(&tracks)
        .filter(|(_, t)| !t.is_empty())
        .map(|(c, t)| Excursion {
            name: c.name.clone(),
            mm: eval::peak_to_peak(t),
        })
        .collect();
    let apart = breath.fit.apart();
    Ok(Outcome {
        study,
        group,
        phases,
        excursions,
        fit: FitReport {
            coefficients: breath.fit.coefficients,
            mean: apart.mean,
            p95: apart.p95,
        },
        cautions,
        device: progress.device(),
        elapsed_secs: start.elapsed().as_secs_f64(),
    })
}

/// The phases as the study's only 4D group, made by hand so that nothing
/// regroups them with a real 4DCT of the same patient.
fn group(study: &mut LoadedStudy, picked: &[usize]) -> Result<String> {
    let mut g: FourDGroup =
        fourd::group_from(&study.series, picked).context("no phase to group")?;
    g.name = format!("Predicted breathing ({} phases)", picked.len());
    let name = g.name.clone();
    study.fourd_groups = vec![g];
    Ok(name)
}

fn derivation(percent: u32, source: &SeriesInfo, req: &Request) -> String {
    let c = &req.choices;
    format!(
        "Breathing phase {percent}% {WHAT}: CT series {}{} taken as the {:.0}% phase, lung lobes \
         from {}, lung model fitted{}, motion by MONAI-Physio's respiratory MeshGraphNet (weights \
         2026.07.1) spread by a 10 mm Gaussian, {}, in rust-dicom-station {}. The average \
         breathing of other patients, not a measurement of this one. Research use; not for \
         clinical decisions.",
        source
            .series_number
            .map(|n| n.to_string())
            .unwrap_or_else(|| "(unnumbered)".into()),
        if source.description.trim().is_empty() {
            String::new()
        } else {
            format!(" '{}'", source.description.trim())
        },
        c.source_phase,
        req.lobes.label(),
        if c.snap {
            " and drawn onto the lobes"
        } else {
            ""
        },
        if c.slip.is_some() {
            "sliding along the chest wall"
        } else {
            "the chest wall moving along"
        },
        env!("CARGO_PKG_VERSION"),
    )
}

/// The centroid of a mask in the patient, mm.
fn centroid(mask: &BoxedMask, grid: &Grid) -> Option<Vec3> {
    let (lo, hi) = mask.bbox()?;
    let (mut sum, mut n) = ([0f64; 3], 0f64);
    for k in lo[2]..=hi[2] {
        for j in lo[1]..=hi[1] {
            for i in lo[0]..=hi[0] {
                if mask.get(i, j, k) {
                    sum[0] += i as f64;
                    sum[1] += j as f64;
                    sum[2] += k as f64;
                    n += 1.0;
                }
            }
        }
    }
    (n > 0.0).then(|| grid.voxel_to_patient(sum[0] / n, sum[1] / n, sum[2] / n))
}

/// The structures drawn on a series, to carry onto its phases: every closed
/// one of its structure sets, or those `wanted` names (contours or
/// segments); `with_lungs` names those that move as the lung around them
/// does, which are carried in any case. A name that is nowhere is an error.
pub fn carries(
    study: &LoadedStudy,
    series: &SeriesInfo,
    grid: &Grid,
    wanted: Option<&[String]>,
    with_lungs: &[String],
) -> Result<Vec<Carry>> {
    let study = &drawn_on(study, series, &grid.frame_of_reference_uid);
    let mut names: Vec<String> = Vec::new();
    let mut add = |n: &str| {
        let n = n.trim();
        if !n.is_empty() && !names.iter().any(|x| x.eq_ignore_ascii_case(n)) {
            names.push(n.to_string());
        }
    };
    match wanted {
        Some(w) => w.iter().for_each(|n| add(n)),
        None => study
            .structure_sets
            .iter()
            .flat_map(|s| &s.rois)
            .filter(|r| !r.is_poi() && !r.contours.is_empty())
            .for_each(|r| add(&r.name)),
    }
    with_lungs.iter().for_each(|n| add(n));
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let s = select::find_on_series(study, &name, &series.uid, &grid.frame_of_reference_uid)
            .with_context(|| format!("no structure '{name}' on the CT"))?;
        let asked = wanted.is_some() || with_lungs.iter().any(|w| w.eq_ignore_ascii_case(&name));
        let mask = match s.mask_on(grid) {
            Ok(m) => BoxedMask::pack(&m, grid.dims),
            Err(e) if asked => return Err(e),
            Err(_) => continue,
        };
        if mask.bbox().is_none() {
            if asked {
                bail!("'{name}' is empty on the CT");
            }
            continue;
        }
        let roi_type = match &s.source {
            select::Source::Contours(r) => r.roi_type.clone(),
            select::Source::Mask { .. } => String::new(),
        };
        out.push(Carry {
            with_lungs: with_lungs
                .iter()
                .any(|w| w.trim().eq_ignore_ascii_case(&name)),
            name: s.name.clone(),
            color: s.color,
            roi_type,
            mask,
        });
    }
    Ok(out)
}

/// A one-line account of an outcome, for status lines and the MCP reply.
pub fn summary(o: &Outcome) -> String {
    let most = o.phases.iter().fold(0f64, |a, p| a.max(p.moved_max));
    format!(
        "{}: the lungs' surface moves by up to {most:.1} mm, {WHAT}; {:.0} s on {}",
        o.group,
        o.elapsed_secs,
        if o.device.is_empty() {
            "CPU"
        } else {
            &o.device
        },
    )
}
