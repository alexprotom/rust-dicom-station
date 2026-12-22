//! Segmentation *tasks*: one question, asked of one or more nnU-Net
//! networks, with everything TotalSegmentator does around them.
//!
//! A task is data ([`NnTask`]): its class table, the networks that answer
//! it ([`Part`]: a [`ModelSpec`] and the look-up table that turns the
//! network's own labels into the task's), how many folds to ensemble, the
//! sliding-window step, the region to run on ([`Crop`]) and the
//! post-processing ([`Post`]). One runner ([`run_task_labels`]) serves them
//! all - the 117-class `total`, the MR models, MRSegmentator, the body
//! outline and every open task of TotalSegmentator's catalogue - so a new
//! nnU-Net model is a new row, not new code.
//!
//! The crop cascade is upstream's: a coarse model runs on the whole scan,
//! the bounding box of the classes the task names (widened by `addon_mm` on
//! every side, rounded down to voxels of the scan) is cut out of the scan,
//! the task's own networks run on that box only, and their labels are
//! pasted back into an empty volume. If the coarse model finds none of
//! those classes the task's answer is empty, as upstream's is.

use anyhow::{bail, Context, Result};
use std::borrow::Cow;
use std::path::Path;
use std::sync::Mutex;

use super::kept::{self, NetKey, Nets, PartNets};
use super::timing::{self, Stage};
use super::weights::{self, ModelSpec};
use super::{cpu, export, infer, net, post, preprocess};
use crate::nn::device::DevicePref;
use crate::progress::{Progress, ProgressSink, CANCELLED};
use crate::volume::{paste_labels, Volume};
pub use crate::zoo::{Licence, Modality};
use std::time::Instant;

/// One network of a task.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub spec: ModelSpec,
    /// The network's label `l` is the task's label `lut[l]`; 0, or an index
    /// past the end, drops it (upstream's auxiliary classes).
    pub lut: &'static [u8],
}

/// The coarse model a crop is taken from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CropBy {
    /// `total` v2 at 6 mm (TotalSegmentator's default crop model).
    Total6mm,
    /// `total` v2 at 3 mm (its `robust_crop`).
    Total3mm,
    /// `total_mr` at 3 mm (every MR task).
    TotalMr3mm,
    /// The 6 mm body model (tasks cropped to the trunk).
    Body6mm,
    /// Another task of the catalogue, by key.
    Task(&'static str),
}

impl CropBy {
    /// The task that runs to find the crop.
    pub fn task(self) -> Option<&'static NnTask> {
        match self {
            CropBy::Total6mm => Some(&super::total::TOTAL_FASTEST),
            CropBy::Total3mm => Some(&super::total::TOTAL_FAST),
            CropBy::TotalMr3mm => Some(&super::total::TOTAL_MR_FAST),
            CropBy::Body6mm => Some(&super::total::BODY_FAST),
            CropBy::Task(key) => task_by_key(key),
        }
    }
}

/// Where a task runs: the bounding box of `classes` as `by` finds them,
/// widened by `addon_mm`.
#[derive(Clone, Copy, Debug)]
pub struct Crop {
    pub by: CropBy,
    pub classes: &'static [&'static str],
    pub addon_mm: f64,
}

/// Post-processing: on the model grid before the labels go back to the
/// scan, or on the scan's own grid after.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Post {
    None,
    /// [`post::vertebrae_pp`].
    VertebraePp,
    /// [`post::body`].
    Body,
    /// The nnU-Net v1 training's own `postprocessing.json`, on the scan
    /// grid ([`super::v1::apply_post`]).
    NnUnetV1,
    /// Upstream's `remove_outside`: labels outside the crop model's
    /// `classes`, dilated by `dilation_mm`, are cleared (on the scan grid,
    /// the dilation in whole voxels of its mean spacing, 6-connected, as
    /// TotalSegmentator's `remove_outside_of_mask`).
    RemoveOutside {
        classes: &'static [&'static str],
        dilation_mm: f64,
    },
    /// `vertebrae_pp_refined`: [`Post::VertebraePp`], then the task `body`
    /// runs on the whole scan and the vertebrae are grown by `dilation_mm`
    /// and cut to its class 1 on the scan's grid ([`post::refine_vertebrae`]).
    VertebraePpRefined {
        body: &'static str,
        dilation_mm: f64,
    },
}

/// What TotalSegmentator's command line adds to a run of a task beyond the
/// model (`python_api.totalsegmentator`, 2.18). The default changes
/// nothing; a crop model runs with the default whatever the task's.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TaskOptions {
    /// `--roi_subset`: only these classes of a `total` task (its class
    /// names). The scan is first cut to their bounding box, widened by
    /// 20 mm, as the 6 mm `total` model finds them (3 mm with
    /// [`TaskOptions::robust_crop`], and always for MR); only the sub-models
    /// that predict one of them run; the other labels are cleared. Empty:
    /// every class.
    pub roi_subset: Vec<String>,
    /// `--robust_crop` (with a ROI subset, `--roi_subset_robust`): a crop is
    /// found by the 3 mm `total` model instead of the 6 mm one.
    pub robust_crop: bool,
    /// `--body_seg`: a task with no crop of its own runs on the bounding box
    /// of the body (widened by 3 mm) as the 6 mm body model finds it; a
    /// speed-up for scans with much air around the patient. Ignored for MR
    /// tasks, as upstream ignores it.
    pub body_seg: bool,
    /// `--remove_small_blobs`: pieces of a class (six-connected) of at most
    /// this many mm³ are removed (upstream's default 200 mm³).
    pub remove_small_blobs_mm3: Option<f64>,
    /// `--no_derived_masks`: the `body` task's `body` and `skin` are not
    /// made.
    pub no_derived_masks: bool,
}

/// What a run's networks see of the scan: the bounding box of `ids` in the
/// labels of `by`, run on the whole scan, widened by `addon_mm`.
#[derive(Clone, Debug)]
pub struct Region {
    pub by: &'static NnTask,
    /// Labels of `by`'s table.
    pub ids: Vec<u8>,
    /// Their names, for a note when none is found.
    pub names: Vec<String>,
    pub addon_mm: f64,
    pub why: RegionWhy,
}

/// Why a run is cropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionWhy {
    /// The task's own crop rule.
    Task,
    /// `--roi_subset`.
    Roi,
    /// `--body_seg`.
    Body,
}

/// Whether `task` is one of the `total` tasks `--roi_subset` applies to
/// (upstream: a task name starting with `total`).
pub fn takes_roi_subset(task: &NnTask) -> bool {
    task.key.starts_with("total")
}

/// The task labels of `names` in `task`'s table, or an error naming the
/// unknown ones, each with the closest class name when there is one
/// (`validate_roi_subset`, before anything is downloaded or run).
pub fn roi_labels(task: &NnTask, names: &[String]) -> Result<Vec<u8>> {
    let mut ids = Vec::new();
    let mut unknown = Vec::new();
    for n in names {
        match task.label_of(n) {
            Some(l) => {
                if !ids.contains(&l) {
                    ids.push(l)
                }
            }
            None => match closest_class(task.classes, n) {
                Some(c) => unknown.push(format!("'{}' (did you mean '{c}'?)", n.trim())),
                None => unknown.push(format!("'{}'", n.trim())),
            },
        }
    }
    if !unknown.is_empty() {
        bail!(
            "the ROI subset names classes that are not part of '{}': {}",
            task.key,
            unknown.join(", ")
        );
    }
    Ok(ids)
}

/// The class name most like `name`, if one is like it at all: Python's
/// `difflib.get_close_matches(name, classes, n=1)` with its 0.6 cutoff,
/// on the ratio of matching characters (twice the longest common
/// subsequence over the two lengths, which bounds difflib's own ratio).
pub fn closest_class(classes: &[&'static str], name: &str) -> Option<&'static str> {
    let a: Vec<char> = name.trim().to_lowercase().chars().collect();
    let mut best: Option<(&'static str, f64)> = None;
    for &c in classes {
        let b: Vec<char> = c.to_lowercase().chars().collect();
        let mut prev = vec![0usize; b.len() + 1];
        for &x in &a {
            let mut cur = vec![0usize; b.len() + 1];
            for (j, &y) in b.iter().enumerate() {
                cur[j + 1] = if x == y {
                    prev[j] + 1
                } else {
                    prev[j + 1].max(cur[j])
                };
            }
            prev = cur;
        }
        let ratio = 2.0 * prev[b.len()] as f64 / (a.len() + b.len()).max(1) as f64;
        if ratio >= 0.6 && best.is_none_or(|(_, r)| ratio > r) {
            best = Some((c, ratio));
        }
    }
    best.map(|(c, _)| c)
}

/// The coarse model a `--roi_subset` crop of `task` is found with: the
/// 3 mm `total_mr` model for MR, else the 6 mm `total` of the task's
/// generation (3 mm when `robust`).
fn roi_crop_model(task: &NnTask, robust: bool) -> &'static NnTask {
    use super::total;
    if task.modality == Modality::Mr {
        &total::TOTAL_MR_FAST
    } else if task.key.starts_with("total_v3") {
        if robust {
            &total::TOTAL_V3_FAST
        } else {
            &total::TOTAL_V3_FASTEST
        }
    } else if robust {
        &total::TOTAL_FAST
    } else {
        &total::TOTAL_FASTEST
    }
}

/// Where `task` runs under `opts`, as upstream decides it: the task's own
/// crop (its coarse model the 3 mm `total` under `robust_crop`); else the
/// ROI subset's; else the body's under `body_seg`; else the whole scan
/// (`None`).
pub fn region_of(task: &NnTask, opts: &TaskOptions) -> Result<Option<Region>> {
    if !opts.roi_subset.is_empty() && !takes_roi_subset(task) {
        bail!(
            "a ROI subset works only with the TotalSegmentator `total` tasks, not '{}'",
            task.key
        );
    }
    if let Some(crop) = task.crop {
        let by = match crop.by {
            CropBy::Total6mm if opts.robust_crop => CropBy::Total3mm,
            b => b,
        };
        let by = by
            .task()
            .with_context(|| format!("task '{}': unknown crop model", task.key))?;
        let mut ids = Vec::with_capacity(crop.classes.len());
        for c in crop.classes {
            ids.push(
                by.label_of(c)
                    .with_context(|| format!("crop class '{c}' is not one of '{}'", by.key))?,
            );
        }
        return Ok(Some(Region {
            by,
            ids,
            names: crop.classes.iter().map(|c| c.to_string()).collect(),
            addon_mm: crop.addon_mm,
            why: RegionWhy::Task,
        }));
    }
    if !opts.roi_subset.is_empty() {
        roi_labels(task, &opts.roi_subset)?;
        let by = roi_crop_model(task, opts.robust_crop);
        let mut ids = Vec::new();
        let mut names = Vec::new();
        for n in &opts.roi_subset {
            let name = task.class_name(task.label_of(n).unwrap_or(0));
            let l = by
                .label_of(name)
                .with_context(|| format!("'{name}' is not one of '{}'", by.key))?;
            if !ids.contains(&l) {
                ids.push(l);
                names.push(name.to_string());
            }
        }
        return Ok(Some(Region {
            by,
            ids,
            names,
            addon_mm: 20.0,
            why: RegionWhy::Roi,
        }));
    }
    if opts.body_seg && task.modality != Modality::Mr {
        let by = &super::total::BODY_FAST;
        return Ok(Some(Region {
            by,
            ids: (1..=by.classes.len() as u8).collect(),
            names: vec!["body".into()],
            addon_mm: 3.0,
            why: RegionWhy::Body,
        }));
    }
    Ok(None)
}

/// The parts of `task` a run under `opts` uses: those `mask` selects (all
/// when `None`), and with a ROI subset only those that predict one of its
/// classes (upstream computes "only the parts containing the roi subset").
pub fn parts_for(task: &NnTask, mask: Option<&[bool]>, opts: &TaskOptions) -> Result<Vec<bool>> {
    let roi = if opts.roi_subset.is_empty() || task.parts.len() < 2 {
        None
    } else {
        Some(roi_labels(task, &opts.roi_subset)?)
    };
    Ok(task
        .parts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            mask.is_none_or(|m| m.get(i).copied().unwrap_or(true))
                && roi
                    .as_ref()
                    .is_none_or(|ids| p.lut.iter().any(|t| *t != 0 && ids.contains(t)))
        })
        .collect())
}

/// Which of a model's cross-validation folds a task runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoldUse {
    /// Every fold the model has, logits summed (nnU-Net's ensemble).
    All,
    /// Only `fold_0`.
    First,
}

/// One automatic segmentation task.
#[derive(Debug)]
pub struct NnTask {
    /// Stable identity (TotalSegmentator's task name where there is one).
    pub key: &'static str,
    pub label: &'static str,
    /// Heading the interface lists it under.
    pub group: &'static str,
    pub detail: &'static str,
    pub modality: Modality,
    pub licence: Licence,
    /// Task label `l` (1-based) is `classes[l - 1]`.
    pub classes: &'static [&'static str],
    /// The networks, merged in order (a later part's labels win).
    pub parts: &'static [Part],
    pub folds: FoldUse,
    /// Sliding-window step as a fraction of the patch (upstream: 0.8 for
    /// the `total` family, 0.5 otherwise).
    pub step: f64,
    pub crop: Option<Crop>,
    pub post: Post,
}

impl NnTask {
    /// Name of task label `l`; empty for 0 or out of range.
    pub fn class_name(&self, l: u8) -> &'static str {
        if l == 0 {
            ""
        } else {
            self.classes.get(l as usize - 1).copied().unwrap_or("")
        }
    }

    /// The task label of a class name.
    pub fn label_of(&self, name: &str) -> Option<u8> {
        self.classes
            .iter()
            .position(|c| c.eq_ignore_ascii_case(name.trim()))
            .map(|i| i as u8 + 1)
    }

    /// The specs a run downloads: its parts (the ones `parts` selects) and,
    /// recursively, its crop model's.
    pub fn specs(&self, parts: Option<&[bool]>) -> Vec<ModelSpec> {
        self.specs_with(parts, &TaskOptions::default())
    }

    /// [`NnTask::specs`] for a run under `opts`: its region's coarse model
    /// in place of the task's own (a ROI subset, a robust crop, a body
    /// crop), only the parts a ROI subset needs, and the model a
    /// refinement runs.
    pub fn specs_with(&self, parts: Option<&[bool]>, opts: &TaskOptions) -> Vec<ModelSpec> {
        let mask = parts_for(self, parts, opts).unwrap_or_else(|_| vec![true; self.parts.len()]);
        let mut out: Vec<ModelSpec> = self
            .parts
            .iter()
            .zip(&mask)
            .filter(|(_, on)| **on)
            .map(|(p, _)| p.spec)
            .collect();
        let mut add = |t: &NnTask| {
            for s in t.specs(None) {
                if !out.iter().any(|o| o.key == s.key) {
                    out.push(s);
                }
            }
        };
        match region_of(self, opts) {
            Ok(Some(r)) => add(r.by),
            Ok(None) => {}
            // A ROI subset that names no class runs nothing; what the task
            // alone would need is still the best answer to "what is missing".
            Err(_) => {
                if let Some(t) = self.crop.and_then(|c| c.by.task()) {
                    add(t);
                }
            }
        }
        if let Post::VertebraePpRefined { body, .. } = self.post {
            if let Some(t) = task_by_key(body) {
                add(t);
            }
        }
        out
    }
}

/// `[0, 1, 2, ..., 255]`: the look-up table of a network that predicts the
/// task's labels directly.
pub const IDENTITY_LUT: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = i as u8;
        i += 1;
    }
    t
};

/// `[0, off + 1, off + 2, ...]`: a part whose labels are a contiguous slice
/// of the task's table.
pub const fn shifted<const N: usize>(off: u8) -> [u8; N] {
    let mut t = [0u8; N];
    let mut i = 1;
    while i < N {
        t[i] = off + i as u8;
        i += 1;
    }
    t
}

/// Every task, in the order the interface lists them: the `total` family,
/// the MR models, the body outline, the catalogue, the licensed tasks, the
/// nnU-Net v1 models, then the model folders the user added.
pub fn all_tasks() -> Vec<&'static NnTask> {
    let mut v = builtin_tasks();
    v.extend(super::custom::tasks());
    v
}

/// [`all_tasks`] but the user's model folders.
pub fn builtin_tasks() -> Vec<&'static NnTask> {
    let mut v: Vec<&'static NnTask> = super::total::TASKS.to_vec();
    v.extend(super::tasks::TASKS.iter());
    v.extend(super::tasks::LICENSED_TASKS.iter());
    v.extend(super::v1::TASKS.iter());
    v
}

/// The task with this key.
pub fn task_by_key(key: &str) -> Option<&'static NnTask> {
    all_tasks().into_iter().find(|t| t.key == key)
}

/// How to run a task.
#[derive(Clone, Debug, Default)]
pub struct NnOptions {
    pub device: DevicePref,
    /// For a task of several parts, which ones to run (`None`: all).
    pub parts: Option<Vec<bool>>,
    /// How the labels reach the scan's grid.
    pub export: Export,
    /// TotalSegmentator's run options (ROI subset, crops, small pieces).
    pub task: TaskOptions,
}

/// How a task's labels reach the scan's own grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Export {
    /// The class scores interpolated onto the scan's grid and the argmax
    /// taken there ([`super::export`]): nnU-Net's own predictor, and
    /// TotalSegmentator's from its streaming release on. The labelling
    /// rules of a task (`body`, the vertebrae's) run on the scan's grid.
    #[default]
    Exact,
    /// The argmax on the model grid, each scan voxel given the label of the
    /// nearest model voxel: TotalSegmentator up to 2.18. The labelling rules
    /// run on the model grid.
    Nearest,
}

impl Export {
    /// The word the command line and the settings use.
    pub fn key(self) -> &'static str {
        match self {
            Export::Exact => "exact",
            Export::Nearest => "nearest",
        }
    }

    pub fn from_key(key: &str) -> Option<Export> {
        [Export::Exact, Export::Nearest]
            .into_iter()
            .find(|e| e.key() == key)
    }
}

/// A task's answer on the scan's own grid.
pub struct TaskLabels {
    /// Task labels per voxel, `Volume::data` order.
    pub labels: Vec<u8>,
    /// The device the networks ran on.
    pub device: String,
    /// What the caller should be told (a crop that found nothing).
    pub notes: Vec<String>,
}

/// Bytes still to download before `task` runs offline.
pub fn download_needed(task: &NnTask, parts: Option<&[bool]>, root: &Path) -> u64 {
    download_needed_with(task, parts, &TaskOptions::default(), root)
}

/// [`download_needed`] for a run under `opts` ([`NnTask::specs_with`]).
pub fn download_needed_with(
    task: &NnTask,
    parts: Option<&[bool]>,
    opts: &TaskOptions,
    root: &Path,
) -> u64 {
    let mut urls: Vec<&str> = Vec::new();
    let mut bytes = 0;
    for s in task.specs_with(parts, opts) {
        let dir = root.join(s.home.subdir());
        // Two trainings of one release zip are one download.
        let shared = s.source == weights::Source::Release && urls.contains(&s.url);
        if weights::is_cached(&s, &dir) || shared {
            continue;
        }
        urls.push(s.url);
        bytes += s.download_bytes();
    }
    bytes
}

/// The voxel box `[lo, hi)` around every voxel whose label is in `ids`,
/// widened by `addon_mm` per side (rounded down to whole voxels of the
/// scan's own spacing, as upstream's `crop_to_mask` does), clamped to the
/// scan. `None` when no voxel carries one of the labels.
pub fn crop_box(
    labels: &[u8],
    dims: [usize; 3],
    spacing: [f64; 3],
    ids: &[u8],
    addon_mm: f64,
) -> Option<([usize; 3], [usize; 3])> {
    let mut want = [false; 256];
    for &i in ids {
        want[i as usize] = true;
    }
    let [nx, ny, _] = dims;
    let mut lo = [usize::MAX; 3];
    let mut hi = [0usize; 3];
    for (v, &l) in labels.iter().enumerate() {
        if !want[l as usize] {
            continue;
        }
        let c = [v % nx, (v / nx) % ny, v / (nx * ny)];
        for a in 0..3 {
            lo[a] = lo[a].min(c[a]);
            hi[a] = hi[a].max(c[a] + 1);
        }
    }
    if lo[0] == usize::MAX {
        return None;
    }
    let add: [usize; 3] = std::array::from_fn(|a| (addon_mm / spacing[a]).max(0.0) as usize);
    Some((
        std::array::from_fn(|a| lo[a].saturating_sub(add[a])),
        std::array::from_fn(|a| (hi[a] + add[a]).min(dims[a])),
    ))
}

/// Run a task over a volume and return its labels **on the volume's own
/// grid**. Blocking; observe and cancel through `progress`.
///
/// `root` is the model folder (the engines' folders are below it), and
/// `window` the slice of the overall progress bar this run owns,
/// `(0.0, 1.0)` for all of it: [`Progress::set_phase`] is absolute, so a
/// caller with work of its own afterwards says so here.
pub fn run_task_labels(
    volume: &Volume,
    task: &NnTask,
    opts: &NnOptions,
    root: &Path,
    window: (f32, f32),
    progress: &Progress,
) -> Result<TaskLabels> {
    let region = region_of(task, &opts.task)?;
    let mask = parts_for(task, opts.parts.as_deref(), &opts.task)?;
    let parts: Vec<Part> = task
        .parts
        .iter()
        .zip(&mask)
        .filter(|(_, on)| **on)
        .map(|(p, _)| *p)
        .collect();
    if parts.is_empty() {
        if opts.task.roi_subset.is_empty() {
            bail!("no sub-models selected");
        }
        bail!(
            "none of the sub-models selected predicts {}",
            opts.task.roi_subset.join(", ")
        );
    }
    let roi = if opts.task.roi_subset.is_empty() {
        None
    } else {
        Some(roi_labels(task, &opts.task.roi_subset)?)
    };
    let (base, span) = window;
    // A refinement runs a second task on the whole scan after this one.
    let refine = match task.post {
        Post::VertebraePpRefined { body, dilation_mm } => Some((
            task_by_key(body)
                .with_context(|| format!("task '{}': unknown task '{body}'", task.key))?,
            dilation_mm,
        )),
        _ => None,
    };
    let own_span = if refine.is_some() { 0.6 * span } else { span };
    let mut notes = Vec::new();
    let (mut labels, device) = match region {
        None => run_parts(volume, task, &parts, opts, root, (base, own_span), progress)?,
        Some(region) => {
            let by = region.by;
            let coarse_span = 0.3 * own_span;
            // The coarse model runs with nothing of the caller's options
            // but the device and the export.
            let coarse = run_task_labels(
                volume,
                by,
                &NnOptions {
                    device: opts.device,
                    parts: None,
                    export: opts.export,
                    task: TaskOptions::default(),
                },
                root,
                (base, coarse_span),
                progress,
            )
            .with_context(|| format!("crop model for '{}'", task.label))?;
            let Some((lo, hi)) = crop_box(
                &coarse.labels,
                volume.dims,
                volume.spacing,
                &region.ids,
                region.addon_mm,
            ) else {
                return Ok(TaskLabels {
                    labels: vec![0; volume.data.len()],
                    device: coarse.device,
                    notes: vec![format!(
                        "{} found none of {}, so there was nothing to segment",
                        by.label,
                        region.names.join(", ")
                    )],
                });
            };
            if region.why != RegionWhy::Task {
                notes.push(format!(
                    "cropped to {} as {} finds {} ({} of {} voxels)",
                    match region.why {
                        RegionWhy::Roi => "the region of the structures asked for",
                        _ => "the body",
                    },
                    by.label,
                    if region.why == RegionWhy::Roi {
                        "them"
                    } else {
                        "it"
                    },
                    (0..3).map(|a| hi[a] - lo[a]).product::<usize>(),
                    volume.data.len()
                ));
            }
            let (sub, lo, hi) = volume.crop(lo, hi);
            let (part_labels, device) = run_parts(
                &sub,
                task,
                &parts,
                opts,
                root,
                (base + coarse_span, own_span - coarse_span),
                progress,
            )?;
            let mut labels = paste_labels(volume.dims, lo, hi, &part_labels);
            if let (
                Post::RemoveOutside {
                    classes,
                    dilation_mm,
                },
                RegionWhy::Task,
            ) = (task.post, region.why)
            {
                let keep: Vec<u8> = classes.iter().filter_map(|c| by.label_of(c)).collect();
                let mean = volume.spacing.iter().sum::<f64>() / 3.0;
                let iterations = (dilation_mm / mean) as usize;
                remove_outside(&mut labels, &coarse.labels, volume.dims, &keep, iterations);
            }
            (labels, device)
        }
    };
    if let Some((body_task, dilation_mm)) = refine {
        let body = run_task_labels(
            volume,
            body_task,
            &NnOptions {
                device: opts.device,
                parts: None,
                export: opts.export,
                task: TaskOptions::default(),
            },
            root,
            (base + own_span, span - own_span),
            progress,
        )
        .with_context(|| format!("{} for '{}'", body_task.label, task.label))?;
        progress.report(1.0, "Refining the vertebrae with the vertebral bodies");
        refine_on_scan(
            volume,
            &mut labels,
            &body.labels,
            dilation_mm,
            task.classes.len(),
        );
    }
    if let Some(ids) = roi {
        let mut keep = [false; 256];
        for l in ids {
            keep[l as usize] = true;
        }
        for l in labels.iter_mut() {
            if !keep[*l as usize] {
                *l = 0;
            }
        }
    }
    Ok(TaskLabels {
        labels,
        device,
        notes,
    })
}

/// [`post::refine_vertebrae`] on a scan's grid (`Volume::data` order), in
/// the orientation TotalSegmentator 2.18 refines in: the LAS array
/// `dicom2nifti` makes of a DICOM series ([`post::las_flips`]).
fn refine_on_scan(
    volume: &Volume,
    labels: &mut [u8],
    body: &[u8],
    dilation_mm: f64,
    classes: usize,
) {
    let [nx, ny, nz] = volume.dims;
    let [sx, sy, sz] = volume.spacing;
    let dims = [nz, ny, nx];
    let flips = post::las_flips(volume);
    let mut l = post::flip_axes(labels, dims, flips);
    let b = post::flip_axes(body, dims, flips);
    post::refine_vertebrae(&mut l, &b, dims, [sz, sy, sx], dilation_mm, classes);
    labels.copy_from_slice(&post::flip_axes(&l, dims, flips));
}

/// Clear `labels` outside the voxels of `mask` carrying one of `ids`,
/// dilated `iterations` times with the 6-neighbourhood (scipy's
/// `binary_dilation` with its default structure).
///
/// `k` dilations with the 6-neighbourhood reach exactly the voxels within
/// `k` steps of a seed along the grid's axes (city-block distance), so the
/// region is found by one breadth-first walk out from every seed at once,
/// stopped at `k` steps, rather than by `k` passes over the whole grid.
pub fn remove_outside(
    labels: &mut [u8],
    mask: &[u8],
    dims: [usize; 3],
    ids: &[u8],
    iterations: usize,
) {
    let [nx, ny, nz] = dims;
    let mut want = [false; 256];
    for &i in ids {
        want[i as usize] = true;
    }
    // Steps from the nearest seed, `u16::MAX` for unreached.
    let far = u16::MAX;
    let limit = iterations.min(far as usize - 1) as u16;
    let mut dist: Vec<u16> = mask
        .iter()
        .map(|&l| if want[l as usize] { 0 } else { far })
        .collect();
    // The walk starts from the seeds' edge only: a seed whose six
    // neighbours are seeds too reaches nothing the others do not. Indices
    // as u32, the frontier being the one list as long as a surface.
    assert!(
        dist.len() <= u32::MAX as usize,
        "a grid of more than 2^32 voxels"
    );
    let plane = nx * ny;
    let is_seed = |u: usize| dist[u] == 0;
    let edge = |v: usize| {
        let (x, y, z) = (v % nx, (v / nx) % ny, v / plane);
        (x > 0 && !is_seed(v - 1))
            || (x + 1 < nx && !is_seed(v + 1))
            || (y > 0 && !is_seed(v - nx))
            || (y + 1 < ny && !is_seed(v + nx))
            || (z > 0 && !is_seed(v - plane))
            || (z + 1 < nz && !is_seed(v + plane))
    };
    let mut front: Vec<u32> = (0..dist.len())
        .filter(|&v| dist[v] == 0 && edge(v))
        .map(|v| v as u32)
        .collect();
    let mut next: Vec<u32> = Vec::new();
    for step in 1..=limit {
        if front.is_empty() {
            break;
        }
        for &v in &front {
            let v = v as usize;
            let (x, y, z) = (v % nx, (v / nx) % ny, v / plane);
            let mut visit = |u: usize| {
                if dist[u] == far {
                    dist[u] = step;
                    next.push(u as u32);
                }
            };
            if x > 0 {
                visit(v - 1);
            }
            if x + 1 < nx {
                visit(v + 1);
            }
            if y > 0 {
                visit(v - nx);
            }
            if y + 1 < ny {
                visit(v + nx);
            }
            if z > 0 {
                visit(v - nx * ny);
            }
            if z + 1 < nz {
                visit(v + nx * ny);
            }
        }
        std::mem::swap(&mut front, &mut next);
        next.clear();
    }
    for (l, &d) in labels.iter_mut().zip(&dist) {
        if d == far {
            *l = 0;
        }
    }
}

/// The sliding window's view of one part: its networks (the folds, summed)
/// and the progress row.
struct Hooks<'a> {
    nets: &'a PartNets,
    patch: [usize; 3],
    /// Activation buffers reused from patch to patch (CPU); the forward
    /// pass runs on one thread at a time, so the lock is never contended.
    arena: Mutex<cpu::Arena>,
    progress: &'a Progress,
    /// (model index, model count) for progress text.
    model: (usize, usize),
    label: &'a str,
}

impl Hooks<'_> {
    /// The folds' logits summed into `sum` (`[classes, p0, p1, p2]`), fold 0
    /// first and each later fold added in turn, as an ensemble of the CPU
    /// networks always summed them.
    fn cpu_sum(&self, nets: &[net::UNet], patch: &[f32], arena: &mut cpu::Arena) -> Vec<f32> {
        let [p0, p1, p2] = self.patch;
        let mut x = arena.act(1, p0, p1, p2);
        x.data.copy_from_slice(patch);
        let mut sum = nets[0].forward_cpu_in(&x, arena).data;
        for n in &nets[1..] {
            let more = n.forward_cpu_in(&x, arena);
            sum.iter_mut().zip(&more.data).for_each(|(a, b)| *a += b);
            arena.give(more.data);
        }
        arena.give(x.data);
        sum
    }

    /// The features each fold's head reads, fold after fold: the channels
    /// of `head` (see [`ring_head`]).
    fn forward_features(
        &self,
        head: &infer::LinearHead,
        patch: &[f32],
        sink: &mut infer::ClassSink<'_>,
    ) -> Result<()> {
        let folds = match &self.nets.nets {
            Nets::Cpu(n) => n.len(),
            #[cfg(feature = "gpu")]
            Nets::Gpu(g) => g.len(),
        };
        let f = head.channels / folds.max(1);
        match &self.nets.nets {
            Nets::Cpu(nets) => {
                let [p0, p1, p2] = self.patch;
                let mut arena = self.arena.lock().unwrap_or_else(|p| p.into_inner());
                let mut x = arena.act(1, p0, p1, p2);
                x.data.copy_from_slice(patch);
                for (k, n) in nets.iter().enumerate() {
                    let feat = n.features_cpu_in(&x, &mut arena);
                    let res = sink(k * f, Cow::Borrowed(&feat.data));
                    arena.give(feat.data);
                    if let Err(e) = res {
                        arena.give(x.data);
                        return Err(e);
                    }
                }
                arena.give(x.data);
                Ok(())
            }
            #[cfg(feature = "gpu")]
            Nets::Gpu(gnets) => {
                for (k, g) in gnets.iter().enumerate() {
                    g.forward_features(patch, self.patch, &mut |c0, piece| {
                        sink(k * f + c0, Cow::Owned(piece))
                    })?;
                }
                Ok(())
            }
        }
    }
}

/// The head of `infer`'s feature ring for these folds, when summing their
/// features costs less than summing the classes: `folds x features <
/// classes`, a 117-class network at 32 features but not a part of `total`
/// with 24 classes (as nnU-Net 2.9.0's streaming predictor decides).
/// `RDS_LOGIT_RING` set keeps the logits whatever the sizes (nnU-Net's
/// `--logit_ring`), for comparing.
fn ring_head(nets: &[net::UNet]) -> Option<infer::LinearHead> {
    let first = &nets.first()?.head;
    let (classes, features) = (first.classes, first.cin);
    if std::env::var_os("RDS_LOGIT_RING").is_some()
        || nets.len() * features >= classes
        || nets
            .iter()
            .any(|n| n.head.classes != classes || n.head.cin != features)
    {
        return None;
    }
    let heads: Vec<(&[f32], &[f32])> = nets
        .iter()
        .map(|n| (n.head.w.as_slice(), n.head.b.as_slice()))
        .collect();
    Some(infer::LinearHead::of_folds(&heads, classes, features))
}

impl infer::InferHooks for Hooks<'_> {
    fn forward(&self, patch: &[f32]) -> Result<Vec<f32>> {
        let mut out = None;
        self.forward_classes(patch, &mut |_, piece| {
            out = Some(piece.into_owned());
            Ok(())
        })?;
        out.context("the network returned nothing")
    }

    fn forward_classes(&self, patch: &[f32], sink: &mut infer::ClassSink<'_>) -> Result<()> {
        if let Some(head) = &self.nets.head {
            return self.forward_features(head, patch, sink);
        }
        match &self.nets.nets {
            Nets::Cpu(nets) => {
                let mut arena = self.arena.lock().unwrap_or_else(|p| p.into_inner());
                let sum = self.cpu_sum(nets, patch, &mut arena);
                let res = sink(0, Cow::Borrowed(&sum));
                // The logits go back to the arena for the next patch.
                arena.give(sum);
                res
            }
            #[cfg(feature = "gpu")]
            Nets::Gpu(gnets) => {
                let p = self.patch;
                if let [g] = gnets.as_slice() {
                    // One network: each piece of classes goes straight on.
                    return g
                        .forward_classes(patch, p, &mut |c0, piece| sink(c0, Cow::Owned(piece)));
                }
                // Folds: summed here, piece by piece, fold 0 first, as the
                // whole logits were.
                let n = p[0] * p[1] * p[2];
                let mut sum = vec![0f32; self.nets.classes * n];
                for (fi, g) in gnets.iter().enumerate() {
                    g.forward_classes(patch, p, &mut |c0, piece| {
                        let dst = &mut sum[c0 * n..c0 * n + piece.len()];
                        if fi == 0 {
                            dst.copy_from_slice(&piece);
                        } else {
                            dst.iter_mut().zip(&piece).for_each(|(a, b)| *a += b);
                        }
                        Ok(())
                    })?;
                }
                sink(0, Cow::Owned(sum))
            }
        }
    }

    /// One network on the GPU, or the features of several: they go on in
    /// pieces, so a tile computed ahead costs a piece of memory. The logits
    /// of folds are summed into whole logits first, and a tile ahead would
    /// hold several of those.
    fn overlaps(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            matches!(&self.nets.nets, Nets::Gpu(g) if g.len() == 1 || self.nets.head.is_some())
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    fn head(&self) -> Option<&infer::LinearHead> {
        self.nets.head.as_ref()
    }

    fn tile_done(&self, done: usize, total: usize) -> bool {
        let (mi, mn) = self.model;
        let text = if mn > 1 {
            format!(
                "Segmenting ({}), model {}/{}: tile {done}/{total}",
                self.label,
                mi + 1,
                mn
            )
        } else {
            format!("Segmenting ({}): tile {done}/{total}", self.label)
        };
        self.progress.report(done as f32 / total as f32, &text);
        !self.progress.cancelled()
    }
}

/// The networks of one part on the chosen device, built from the folds in
/// the cache (or the ones kept from an earlier run, see [`kept`]).
fn part_nets(
    part: &Part,
    dir: &Path,
    max_folds: u8,
    config: &super::config::ModelConfig,
    gpu: Option<&crate::nn::device::GpuContext>,
    device_desc: &str,
    progress: &Progress,
) -> Result<std::sync::Arc<PartNets>> {
    let key = NetKey {
        spec: part.spec.key,
        dir: dir.to_path_buf(),
        folds: weights::folds_loaded(&part.spec, max_folds),
        device: device_desc.to_string(),
    };
    kept::get_or_build(&key, || {
        let folds = weights::load_folds(&part.spec, dir, max_folds, progress)?;
        if progress.cancelled() {
            bail!(CANCELLED);
        }
        let bytes = folds
            .iter()
            .flat_map(|f| f.values())
            .map(|t| t.data.len() * std::mem::size_of::<f32>())
            .sum();
        // Each fold's tensors move into its network: nothing is copied, and
        // the map is gone once the network stands.
        let nets: Vec<net::UNet> = folds
            .into_iter()
            .map(|t| net::UNet::build_owned(config.clone(), t))
            .collect::<Result<_>>()
            .with_context(|| format!("assemble network ({})", part.spec.label))?;
        let classes = nets[0].num_classes();
        let head = ring_head(&nets);
        let nets = match gpu {
            None => Nets::Cpu(nets),
            #[cfg(feature = "gpu")]
            Some(ctx) => {
                // Uploaded one at a time, each host copy dropped as soon as
                // its network is on the device.
                let mut g = Vec::with_capacity(nets.len());
                for n in nets {
                    g.push(super::gpu::GpuNet::new(ctx, &n)?);
                }
                Nets::Gpu(g)
            }
            #[cfg(not(feature = "gpu"))]
            Some(ctx) => ctx.unreachable(),
        };
        Ok(PartNets {
            classes,
            nets,
            head,
            bytes,
        })
    })
}

/// The networks of a task, merged, on the volume's own grid.
///
/// Every part is downloaded and converted first, so a missing file stops
/// the run before any window has run; then each part's weights are loaded
/// just before its windows and dropped after them (unless they are being
/// kept, see [`kept`]), so a model in parts holds one part at a time.
fn run_parts(
    volume: &Volume,
    task: &NnTask,
    parts: &[Part],
    opts: &NnOptions,
    root: &Path,
    window: (f32, f32),
    progress: &Progress,
) -> Result<(Vec<u8>, String)> {
    let t_run = Instant::now();
    let (device, export) = (opts.device, opts.export);
    let n_models = parts.len();
    let (base, span) = window;
    let phase = |p: &Progress, at: f32, len: f32| p.set_phase(base + span * at, span * len);

    // Progress budget: 15% download/convert, 5% preprocess, 75% loading
    // and inference, 5% postprocess.
    let dl_span = 0.15 / n_models as f32;
    let max_folds = match task.folds {
        FoldUse::All => u8::MAX,
        FoldUse::First => 1,
    };
    let t = Instant::now();
    let mut configs = Vec::with_capacity(n_models);
    for (i, part) in parts.iter().enumerate() {
        phase(progress, i as f32 * dl_span, dl_span);
        let dir = root.join(part.spec.home.subdir());
        let config = weights::prepare_model(&part.spec, &dir, progress)?;
        if progress.cancelled() {
            bail!(CANCELLED);
        }
        configs.push(config);
    }
    timing::add(Stage::Prepare, t);
    let spacing = configs[0].spacing;
    let axes = parts[0].spec.axes;
    for (c, part) in configs.iter().zip(parts) {
        if c.spacing != spacing || part.spec.axes != axes {
            bail!("the sub-models of '{}' disagree on their grid", task.label);
        }
    }

    progress.set("Choosing the compute device");
    let t = Instant::now();
    let mut gpu = device.resolve()?;
    timing::add(Stage::Device, t);
    let mut device_desc = gpu
        .as_ref()
        .map(|ctx| ctx.describe())
        .unwrap_or_else(crate::nn::device::describe_cpu);
    progress.set_device(&device_desc);
    // What the user reads as the device: `device_desc`, unless the GPU ran
    // out of memory and the run went on on the CPU.
    let mut shown_desc = device_desc.clone();

    phase(progress, 0.15, 0.05);
    progress.report(
        0.0,
        &format!(
            "Resampling volume to {} mm",
            if spacing[0] == spacing[1] && spacing[1] == spacing[2] {
                format!("{}", spacing[0])
            } else {
                format!("{:.3} × {:.3} × {:.3}", spacing[0], spacing[1], spacing[2])
            }
        ),
    );
    let t = Instant::now();
    let map = preprocess::SarMap::with_axes(volume, spacing, axes);
    let vol_model = preprocess::resample_to_model(volume, &map);
    timing::add(Stage::Resample, t);
    if progress.cancelled() {
        bail!(CANCELLED);
    }

    // The labels the parts are merged into: on the scan's grid when they
    // are exported exactly, on the model grid for the nearest map.
    let exact = export == Export::Exact;
    let mut global = vec![
        0u8;
        if exact {
            volume.data.len()
        } else {
            vol_model.len()
        }
    ];
    let infer_span = 0.75 / n_models as f32;
    for (mi, (config, part)) in configs.iter().zip(parts).enumerate() {
        phase(progress, 0.2 + mi as f32 * infer_span, infer_span);
        let dir = root.join(part.spec.home.subdir());
        // One part on one device; its networks and tensors are gone when
        // this returns, whatever it returns.
        let run_part =
            |gpu: Option<&crate::nn::device::GpuContext>, device_desc: &str| -> Result<Vec<u8>> {
                let t = Instant::now();
                let nets = part_nets(part, &dir, max_folds, config, gpu, device_desc, progress)?;
                timing::add(Stage::Weights, t);
                // A z-score model normalizes against this image, so its constants
                // are only knowable now, with the resampled volume in hand; the
                // networks themselves do not depend on them.
                let mut cfg = config.clone();
                cfg.apply_image_norm(&vol_model);
                let hooks = Hooks {
                    nets: &nets,
                    patch: cfg.patch_size,
                    arena: Mutex::new(cpu::Arena::default()),
                    progress,
                    model: (mi, n_models),
                    label: task.label,
                };
                let plan = infer::nnunet_plan(map.model_dims, cfg.patch_size, task.step);
                let run = if exact {
                    let mut out = export::ScanExport::new(&map, volume.dims, nets.classes, &plan);
                    infer::predict_into(
                        &vol_model,
                        map.model_dims,
                        nets.classes,
                        &cfg,
                        &plan,
                        &hooks,
                        &mut out,
                    )
                    .map(|()| out.labels())
                } else {
                    let mut out = infer::ArgmaxOut::new(map.model_dims, nets.classes);
                    infer::predict_into(
                        &vol_model,
                        map.model_dims,
                        nets.classes,
                        &cfg,
                        &plan,
                        &hooks,
                        &mut out,
                    )
                    .map(|()| out.labels)
                };
                run.with_context(|| format!("inference ({})", part.spec.label))
            };
        let local = match run_part(gpu.as_ref(), &device_desc) {
            // The GPU had not the room: under `Auto` the part, and the rest
            // of the run, go on on the CPU rather than end the run. What the
            // failed attempt held goes back first (see `memory`).
            Err(e)
                if gpu.is_some()
                    && device == DevicePref::Auto
                    && crate::nn::device::is_out_of_memory(&e) =>
            {
                eprintln!("{}: {e:#}; going on on the CPU", task.label);
                crate::nn::device::memory::release_all();
                gpu = None;
                device_desc = crate::nn::device::describe_cpu();
                shown_desc = format!("{device_desc}; the GPU ran out of memory");
                progress.set_device(&shown_desc);
                run_part(None, &device_desc)?
            }
            r => r?,
        };
        // The part's windows ran on a thread of their own, now ended, and
        // its networks are dropped: their memory goes back before the next
        // part, whose windows and weights have other sizes.
        if gpu.is_some() {
            crate::nn::device::memory::release_all();
        }
        // Merge: the network's labels through its table; later parts win.
        let t = Instant::now();
        for (g, l) in global.iter_mut().zip(local.iter()) {
            if *l != 0 {
                if let Some(&t) = part.lut.get(*l as usize) {
                    if t != 0 {
                        *g = t;
                    }
                }
            }
        }
        timing::add(Stage::Merge, t);
    }

    phase(progress, 0.95, 0.05);
    let t = Instant::now();
    // The grid the labelling rules run on: the scan's (C order
    // `[nz, ny, nx]`) or the model's, and which of its axes runs toward the
    // head, in which direction.
    let model_s = axes.targets().iter().position(|t| t.z > 0.5).unwrap_or(0);
    let (dims, grid_spacing, s_axis, toward_head) = if exact {
        let [nx, ny, nz] = volume.dims;
        let [sx, sy, sz] = volume.spacing;
        (
            [nz, ny, nx],
            [sz, sy, sx],
            2 - map.perm[model_s],
            !map.flip[model_s],
        )
    } else {
        (map.model_dims, spacing, model_s, true)
    };
    match task.post {
        Post::None | Post::NnUnetV1 | Post::RemoveOutside { .. } => {}
        Post::Body => {
            progress.report(0.0, "Cleaning up the outline");
            post::body(&mut global, dims, grid_spacing, task.classes);
        }
        Post::VertebraePp | Post::VertebraePpRefined { .. } => {
            progress.report(0.0, "Numbering the vertebrae");
            post::vertebrae_pp(
                &mut global,
                dims,
                grid_spacing,
                s_axis,
                toward_head,
                task.classes,
            );
        }
    }
    // `--remove_small_blobs`, after the task's own rules and on the same
    // grid, as upstream runs it.
    if let Some(mm3) = opts.task.remove_small_blobs_mm3 {
        progress.report(0.0, "Removing small pieces");
        post::remove_small_blobs(&mut global, dims, mm3 / post::voxel_mm3_f32(grid_spacing));
    }
    timing::add(Stage::Post, t);
    let mut labels = if exact {
        global
    } else {
        progress.report(0.0, "Mapping labels back to the scan grid");
        let t = Instant::now();
        let labels = preprocess::labels_to_volume_grid(&global, &map, volume);
        timing::add(Stage::BackMap, t);
        labels
    };
    let t = Instant::now();
    if task.post == Post::NnUnetV1 {
        let dir = weights::spec_dir(root, &parts[0].spec);
        let rules = super::v1::load_post(&dir)?;
        if !rules.is_empty() {
            progress.report(0.0, "Keeping the largest connected pieces");
            super::v1::apply_post(&mut labels, volume.dims, volume.spacing, &rules);
        }
    }
    timing::add(Stage::Post, t);
    timing::report(task.key, t_run);
    Ok((labels, shown_desc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_is_well_formed() {
        let tasks = all_tasks();
        let mut keys: Vec<&str> = tasks.iter().map(|t| t.key).collect();
        keys.sort();
        let n = keys.len();
        keys.dedup();
        assert_eq!(keys.len(), n, "duplicate task key");
        for t in &tasks {
            assert!(!t.parts.is_empty(), "{}", t.key);
            assert!(!t.classes.is_empty() && t.classes.len() < 256, "{}", t.key);
            assert!(t.step > 0.0 && t.step <= 1.0, "{}", t.key);
            // Every label a part can produce is one of the task's classes.
            for p in t.parts {
                for &l in p.lut {
                    assert!(
                        (l as usize) <= t.classes.len() || p.lut.len() == 256,
                        "{}",
                        t.key
                    );
                }
            }
            // A crop names classes its crop model has.
            if let Some(c) = t.crop {
                let by =
                    c.by.task()
                        .unwrap_or_else(|| panic!("{}: crop model", t.key));
                assert!(
                    by.crop.is_none() || by.key == "craniofacial_structures",
                    "{}",
                    t.key
                );
                for name in c.classes {
                    assert!(
                        by.label_of(name).is_some(),
                        "{}: {name} not in {}",
                        t.key,
                        by.key
                    );
                }
            }
            // The parts of one task share a grid and an axis order.
            assert!(t.parts.iter().all(|p| p.spec.axes == t.parts[0].spec.axes));
        }
        assert!(task_by_key("lung_vessels").is_some());
        assert!(task_by_key("nope").is_none());
    }

    fn roi(names: &[&str]) -> TaskOptions {
        TaskOptions {
            roi_subset: names.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn a_roi_subset_crops_with_the_coarse_model_upstream_uses() {
        use super::super::total;
        // v2 at 1.5 mm: the 6 mm model, 20 mm, the classes' own labels there.
        let r = region_of(&total::TOTAL, &roi(&["liver", "spleen"]))
            .unwrap()
            .unwrap();
        assert_eq!(
            (r.by.key, r.why, r.addon_mm),
            (total::TOTAL_FASTEST.key, RegionWhy::Roi, 20.0)
        );
        assert_eq!(r.ids, [5, 1]);
        // Robust: the 3 mm model; v3 crops with its own generation's.
        let robust = TaskOptions {
            robust_crop: true,
            ..roi(&["liver"])
        };
        assert_eq!(
            region_of(&total::TOTAL, &robust).unwrap().unwrap().by.key,
            total::TOTAL_FAST.key
        );
        assert_eq!(
            region_of(&total::TOTAL_V3, &roi(&["vertebrae_L6"]))
                .unwrap()
                .unwrap()
                .by
                .key,
            total::TOTAL_V3_FASTEST.key
        );
        // MR: always the 3 mm MR model.
        let mr = region_of(&total::TOTAL_MR, &roi(&["liver"]))
            .unwrap()
            .unwrap();
        assert_eq!(mr.by.key, total::TOTAL_MR_FAST.key);
        // Not a `total` task: refused; an unknown name: refused with the
        // closest one.
        let lv = task_by_key("lung_vessels").unwrap();
        assert!(region_of(lv, &roi(&["liver"])).is_err());
        let e = region_of(&total::TOTAL, &roi(&["livr"])).unwrap_err();
        assert!(format!("{e}").contains("did you mean 'liver'"), "{e}");
    }

    #[test]
    fn the_robust_and_body_crops_change_only_what_they_apply_to() {
        use super::super::total;
        let lv = task_by_key("lung_nodules").unwrap();
        let plain = region_of(lv, &TaskOptions::default()).unwrap().unwrap();
        assert_eq!(
            (plain.by.key, plain.why),
            (total::TOTAL_FASTEST.key, RegionWhy::Task)
        );
        let robust = TaskOptions {
            robust_crop: true,
            ..Default::default()
        };
        assert_eq!(
            region_of(lv, &robust).unwrap().unwrap().by.key,
            total::TOTAL_FAST.key
        );
        // A task cropped by another task keeps its crop model.
        let teeth = task_by_key("teeth").unwrap();
        assert_eq!(
            region_of(teeth, &robust).unwrap().unwrap().by.key,
            "craniofacial_structures"
        );
        let body = TaskOptions {
            body_seg: true,
            ..Default::default()
        };
        let b = region_of(&total::TOTAL, &body).unwrap().unwrap();
        assert_eq!(
            (b.by.key, b.why, b.addon_mm, b.ids.as_slice()),
            (total::BODY_FAST.key, RegionWhy::Body, 3.0, &[1u8, 2][..])
        );
        // A task's own crop comes before the body; MR ignores the body.
        assert_eq!(region_of(lv, &body).unwrap().unwrap().why, RegionWhy::Task);
        assert!(region_of(&total::TOTAL_MR, &body).unwrap().is_none());
        assert!(region_of(&total::TOTAL, &TaskOptions::default())
            .unwrap()
            .is_none());
    }

    #[test]
    fn a_roi_subset_runs_only_the_parts_that_predict_it() {
        use super::super::total;
        // Liver (organs) and heart (cardiac) of the five 1.5 mm parts.
        let m = parts_for(&total::TOTAL, None, &roi(&["liver", "heart"])).unwrap();
        assert_eq!(m, [true, false, true, false, false]);
        // With a mask of the caller's too.
        let m = parts_for(
            &total::TOTAL,
            Some(&[false, true, true, true, true]),
            &roi(&["liver", "heart"]),
        )
        .unwrap();
        assert_eq!(m, [false, false, true, false, false]);
        // One network: always it.
        assert_eq!(
            parts_for(&total::TOTAL_FAST, None, &roi(&["liver"])).unwrap(),
            [true]
        );
        // The download a ROI subset needs: its parts and the 6 mm model.
        let keys: Vec<&str> = total::TOTAL
            .specs_with(None, &roi(&["liver"]))
            .iter()
            .map(|s| s.key)
            .collect();
        assert_eq!(keys, ["total_part1_organs", "total_6mm"]);
        // The refinement's second model is part of its download.
        let refined = task_by_key("vertebrae_pp_refined").unwrap();
        let keys: Vec<&str> = refined.specs(None).iter().map(|s| s.key).collect();
        assert_eq!(keys, ["vertebrae_pp", "vertebrae_body"]);
    }

    #[test]
    fn names_close_to_a_class_are_suggested() {
        let c = ["liver", "spleen", "kidney_left", "kidney_right"];
        assert_eq!(closest_class(&c, "Kidney_Lft"), Some("kidney_left"));
        assert_eq!(closest_class(&c, "splen"), Some("spleen"));
        assert_eq!(closest_class(&c, "brain"), None);
    }

    #[test]
    fn the_crop_box_is_widened_in_whole_voxels_and_clamped() {
        // 10 x 10 x 10 voxels of 2 x 2 x 5 mm; label 3 at (4..6, 5, 2).
        let dims = [10, 10, 10];
        let mut l = vec![0u8; 1000];
        for i in 4..6 {
            l[2 * 100 + 5 * 10 + i] = 3;
        }
        l[999] = 7;
        // 9 mm: 4 voxels in x and y, 1 in z.
        let (lo, hi) = crop_box(&l, dims, [2.0, 2.0, 5.0], &[3], 9.0).unwrap();
        assert_eq!((lo, hi), ([0, 1, 1], [10, 10, 4]));
        assert!(crop_box(&l, dims, [2.0, 2.0, 5.0], &[4], 9.0).is_none());
        let (lo, hi) = crop_box(&l, dims, [1.0; 3], &[3, 7], 0.0).unwrap();
        assert_eq!((lo, hi), ([4, 5, 2], [10, 10, 10]));
    }

    #[test]
    fn labels_outside_the_dilated_mask_are_cleared() {
        // 5 x 1 x 1: the mask has class 2 at x = 2; one dilation keeps 1..=3.
        let mut l = vec![7u8; 5];
        remove_outside(&mut l, &[0, 0, 2, 0, 9], [5, 1, 1], &[2], 1);
        assert_eq!(l, [0, 7, 7, 7, 0]);
        let mut l = vec![7u8; 5];
        remove_outside(&mut l, &[0, 0, 2, 0, 9], [5, 1, 1], &[2], 0);
        assert_eq!(l, [0, 0, 7, 0, 0]);
        // Diagonals are two steps away.
        let mut l = vec![1u8; 9];
        let mut m = vec![0u8; 9];
        m[4] = 1;
        remove_outside(&mut l, &m, [3, 3, 1], &[1], 1);
        assert_eq!(l, [0, 1, 0, 1, 1, 1, 0, 1, 0]);
    }

    /// The pass-by-pass dilation `remove_outside` used to run.
    fn remove_outside_by_passes(
        labels: &mut [u8],
        mask: &[u8],
        dims: [usize; 3],
        ids: &[u8],
        iterations: usize,
    ) {
        let [nx, ny, nz] = dims;
        let mut inside: Vec<bool> = mask.iter().map(|l| ids.contains(l)).collect();
        let mut next = inside.clone();
        for _ in 0..iterations {
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let v = x + nx * (y + ny * z);
                        if inside[v] {
                            continue;
                        }
                        next[v] = (x > 0 && inside[v - 1])
                            || (x + 1 < nx && inside[v + 1])
                            || (y > 0 && inside[v - nx])
                            || (y + 1 < ny && inside[v + nx])
                            || (z > 0 && inside[v - nx * ny])
                            || (z + 1 < nz && inside[v + nx * ny]);
                    }
                }
            }
            std::mem::swap(&mut inside, &mut next);
            next.copy_from_slice(&inside);
        }
        for (l, &keep) in labels.iter_mut().zip(&inside) {
            if !keep {
                *l = 0;
            }
        }
    }

    #[test]
    fn the_breadth_first_walk_keeps_what_the_passes_kept() {
        let dims = [13, 9, 7];
        let n = dims[0] * dims[1] * dims[2];
        let mut seed = 0x9E37_79B9u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for trial in 0..6 {
            // Sparse seeds of two kinds and other labels around them.
            let mask: Vec<u8> = (0..n)
                .map(|_| match next() % 97 {
                    0 => 3,
                    1 => 5,
                    2..=5 => 7,
                    _ => 0,
                })
                .collect();
            let labels: Vec<u8> = (0..n).map(|_| (next() % 4) as u8 + 1).collect();
            for iterations in [0, 1, 2, 5, 40] {
                let mut a = labels.clone();
                let mut b = labels.clone();
                remove_outside(&mut a, &mask, dims, &[3, 5], iterations);
                remove_outside_by_passes(&mut b, &mask, dims, &[3, 5], iterations);
                assert_eq!(a, b, "trial {trial}, {iterations} iterations");
            }
        }
    }

    #[test]
    fn shifted_tables_place_a_part_in_the_task() {
        let t: [u8; 4] = shifted(24);
        assert_eq!(t, [0, 25, 26, 27]);
        assert_eq!(IDENTITY_LUT[117], 117);
    }
}
