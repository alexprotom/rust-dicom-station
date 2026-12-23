//! A 4DCT from one CT: the breathing motion of the lungs, predicted.
//!
//! The five lobes of a single chest CT are segmented (TotalSegmentator), a
//! statistical lung model is fitted to them ([`fit`]), a small graph network
//! gives the motion of the model's surface over a breath
//! ([`crate::lungmotion`], MONAI-Physio's respiratory model), the motion is
//! spread into the volume ([`field`]) and the CT is warped into ten phases.
//! The phases are written as CT series of the source's study and grouped as
//! a 4D set, so everything that works on a 4DCT works on them.
//!
//! **What it is not.** The network has learned the average breathing of
//! eleven patients given the shape of their lungs. It knows nothing about
//! *this* patient's breathing: not how deep, not how regular, not whether
//! a tumour is fixed to the chest wall. Every series says that it is
//! predicted, not acquired; [`eval`] measures the prediction where a real
//! 4DCT exists, and docs/breathing-motion.md has what it found.
//!
//! **Phases.** The prediction starts from the 70 % phase ("reference",
//! near the end of exhale). A CT of another phase works too: the motion
//! between its phase and each stage is the difference of the two stages'
//! displacements. A free-breathing CT is some mixture; 70 % is the nearest
//! thing to where a patient spends most of the time.

pub mod eval;
pub mod field;
pub mod fit;
pub mod nearest;
pub mod run;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::path::Path;

use crate::autoseg::{self, task};
use crate::geometry::Vec3;
use crate::lungmotion::{LungMotion, LOBES, REFERENCE_STAGE};
use crate::morphology;
use crate::nn::device::DevicePref;
use crate::posture::apply::sample;
use crate::progress::{Progress, ProgressSink};
use crate::propagate::BoxedMask;
use crate::registration::dvf::VectorField;
use crate::volume::{Grid, Rescale, Volume};
use field::Slip;
use fit::{Fit, Lobes};

/// The stages the network was trained at, as phases in percent.
pub const PHASES: [u32; 10] = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90];

/// Outside the scan.
const AIR: f32 = -1000.0;

/// Where the lobes come from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LobeModel {
    /// TotalSegmentator's full-resolution `total`, restricted to the lobes.
    #[default]
    Total,
    /// Its 3 mm model: quicker, the fissures coarser.
    Fast,
    /// The five lobes drawn or segmented on the CT already, by
    /// TotalSegmentator's names, TG-263's or VISTA-3D's (which
    /// NV-Segment-CTMR shares): nothing is run, and a lobe
    /// corrected by hand is used as it was corrected
    /// ([`run::drawn_lobes`]).
    Drawn,
}

impl LobeModel {
    pub const ALL: [LobeModel; 3] = [LobeModel::Total, LobeModel::Fast, LobeModel::Drawn];

    pub fn key(self) -> &'static str {
        match self {
            LobeModel::Total => "total",
            LobeModel::Fast => "fast",
            LobeModel::Drawn => "structures",
        }
    }

    pub fn from_key(key: &str) -> Option<LobeModel> {
        LobeModel::ALL.into_iter().find(|m| m.key() == key.trim())
    }

    pub fn label(self) -> &'static str {
        match self {
            LobeModel::Total => "TotalSegmentator (1.5 mm)",
            LobeModel::Fast => "TotalSegmentator (3 mm)",
            LobeModel::Drawn => "the CT's own lobe structures",
        }
    }

    fn task(self) -> Option<&'static autoseg::NnTask> {
        match self {
            LobeModel::Total => Some(&autoseg::total::TOTAL_V3),
            LobeModel::Fast => Some(&autoseg::total::TOTAL_FAST),
            LobeModel::Drawn => None,
        }
    }

    fn options() -> task::TaskOptions {
        task::TaskOptions {
            roi_subset: LOBES.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        }
    }

    /// Bytes its first run downloads into `root`.
    pub fn download_needed(self, root: &Path) -> u64 {
        self.task().map_or(0, |t| {
            task::download_needed_with(t, None, &Self::options(), root)
        })
    }
}

/// Segment the five lobes of a CT.
pub fn segment_lobes(
    volume: &Volume,
    model: LobeModel,
    device: DevicePref,
    root: &Path,
    progress: &Progress,
) -> Result<Lobes> {
    let opts = task::NnOptions {
        device,
        task: LobeModel::options(),
        ..Default::default()
    };
    let Some(task) = model.task() else {
        bail!("the lobes were to come from structures, and none were given");
    };
    let r = autoseg::run(volume, task, &opts, root, progress).context("lung lobes")?;
    let mut to = [0u8; 256];
    for (i, name) in r.classes.iter().enumerate() {
        if let Some(l) = LOBES.iter().position(|n| n == name) {
            to[i + 1] = l as u8 + 1;
        }
    }
    Ok(Lobes {
        labels: r.labels.par_iter().map(|&l| to[l as usize]).collect(),
        grid: volume.grid(),
    })
}

/// The lobes out of masks of the scan's grid, in the order of [`LOBES`].
pub fn lobes_of_masks(volume: &Volume, masks: &[Vec<u8>; 5]) -> Result<Lobes> {
    let mut labels = vec![0u8; volume.data.len()];
    for (l, m) in masks.iter().enumerate() {
        if m.len() != labels.len() {
            bail!("{} is not on the scan's grid", LOBES[l]);
        }
        for (o, &v) in labels.iter_mut().zip(m) {
            if v != 0 {
                *o = l as u8 + 1;
            }
        }
    }
    Ok(Lobes {
        labels,
        grid: volume.grid(),
    })
}

/// How a prediction is made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Choices {
    /// The phase the CT was taken in, percent.
    pub source_phase: f64,
    /// Draw the model onto the patient's lobes after the shape fit.
    pub snap: bool,
    /// Let the lungs slide along the chest wall; `None` drags it along.
    pub slip: Option<Slip>,
}

impl Default for Choices {
    fn default() -> Self {
        Choices {
            source_phase: REFERENCE_STAGE * 100.0,
            snap: true,
            slip: Some(Slip::default()),
        }
    }
}

/// The lung model fitted to a CT, ready to be moved through a breath.
pub struct Breath {
    pub model: LungMotion,
    pub lobes: Lobes,
    pub fit: Fit,
    pub choices: Choices,
    /// What moves as the lungs do, 1 a voxel: the lobes, what they enclose
    /// (a tumour the segmentation left out) and what the caller named.
    moving: Vec<u8>,
    /// The displacement of the CT's own phase from the reference.
    here: Vec<[f32; 3]>,
}

impl Breath {
    /// Fit the lung model to a scan's lobes. `with` is what moves with the
    /// lungs beside them, on the scan's grid.
    pub fn new(
        model: LungMotion,
        lobes: Lobes,
        with: &[&BoxedMask],
        choices: Choices,
        sink: &dyn ProgressSink,
    ) -> Result<Breath> {
        let fit = fit::fit(&model.template, &lobes, choices.snap, sink)?;
        let here = model.predict(&fit.coefficients, choices.source_phase / 100.0, sink)?;
        let dims = lobes.grid.dims;
        let mut moving: Vec<u8> = lobes.labels.iter().map(|&l| (l != 0) as u8).collect();
        for m in with {
            let Some((lo, hi)) = m.bbox() else {
                continue;
            };
            for k in lo[2]..=hi[2] {
                for j in lo[1]..=hi[1] {
                    for i in lo[0]..=hi[0] {
                        if m.get(i, j, k) {
                            moving[i + dims[0] * (j + dims[1] * k)] = 1;
                        }
                    }
                }
            }
        }
        morphology::fill_holes_3d(&mut moving, dims);
        Ok(Breath {
            model,
            lobes,
            fit,
            choices,
            moving,
            here,
        })
    }

    /// How every vertex of the model moves from the CT to `phase`, mm.
    pub fn motion(&self, phase: f64, sink: &dyn ProgressSink) -> Result<Vec<Vec3>> {
        let there = self
            .model
            .predict(&self.fit.coefficients, phase / 100.0, sink)?;
        Ok(there
            .iter()
            .zip(&self.here)
            .map(|(a, b)| {
                Vec3::new(
                    (a[0] - b[0]) as f64,
                    (a[1] - b[1]) as f64,
                    (a[2] - b[2]) as f64,
                )
            })
            .collect())
    }

    fn in_lungs(&self, p: Vec3) -> bool {
        let g = &self.lobes.grid;
        let c = g.patient_to_voxel(p);
        let mut at = [0usize; 3];
        for a in 0..3 {
            let u = c[a].round();
            if u < 0.0 || u >= g.dims[a] as f64 {
                return false;
            }
            at[a] = u as usize;
        }
        self.moving[at[0] + g.dims[0] * (at[1] + g.dims[1] * at[2])] != 0
    }

    /// The lungs' volume in the phase `pull` makes, cm3.
    pub fn lungs_cm3(&self, pull: &VectorField) -> f64 {
        let g = &self.lobes.grid;
        let labels = warp_labels(g, &self.lobes.labels, pull);
        labels.par_iter().filter(|&&l| l != 0).count() as f64 * g.voxel_cm3()
    }

    /// The lattice a sliding field is computed on: the scan's own, but not
    /// finer than 2 mm.
    fn slip_spacing(&self) -> [f64; 3] {
        self.lobes.grid.spacing.map(|s| s.max(2.0))
    }

    /// Where a phase's image takes its values from in the CT:
    /// `source = p + field(p)`.
    pub fn pull(&self, motion: &[Vec3]) -> VectorField {
        let axes = field::axes_of(&self.lobes.grid);
        let f = field::pull(&self.fit.surface, motion, axes);
        match self.choices.slip {
            Some(s) => s.apply(&f, self.slip_spacing(), |p| {
                self.in_lungs(p + f.sample_patient(p))
            }),
            None => f,
        }
    }

    /// Where the CT's points go in a phase.
    pub fn push(&self, motion: &[Vec3]) -> VectorField {
        let axes = field::axes_of(&self.lobes.grid);
        let f = field::push(&self.fit.surface, motion, axes);
        match self.choices.slip {
            Some(s) => s.apply(&f, self.slip_spacing(), |p| self.in_lungs(p)),
            None => f,
        }
    }
}

/// The CT as it would look with its values taken from `p + pull(p)`.
/// Voxels nothing moves are copied.
pub fn warp(volume: &Volume, pull: &VectorField) -> Volume {
    let [nx, ny, _] = volume.dims;
    let mut data = volume.data.clone();
    data.par_chunks_mut((nx * ny).max(1))
        .enumerate()
        .for_each(|(k, plane)| {
            for j in 0..ny {
                for i in 0..nx {
                    let p = volume.voxel_to_patient(i as f64, j as f64, k as f64);
                    let d = pull.sample_patient(p);
                    if d.dot(d) < 1e-8 {
                        continue;
                    }
                    let air = volume.rescale.raw(AIR as f64) as f32;
                    let v = sample(volume, p + d).unwrap_or(air);
                    plane[j * nx + i] = v.round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
                }
            }
        });
    let (lo, hi) = data
        .par_iter()
        .fold(|| (i16::MAX, i16::MIN), |(a, b), &v| (a.min(v), b.max(v)))
        .reduce(|| (i16::MAX, i16::MIN), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    Volume {
        data,
        rescale: Rescale { ..volume.rescale },
        min_value: lo.min(hi),
        max_value: hi.max(lo),
        dims: volume.dims,
        spacing: volume.spacing,
        origin: volume.origin,
        row_dir: volume.row_dir,
        col_dir: volume.col_dir,
        normal: volume.normal,
        frame_of_reference_uid: volume.frame_of_reference_uid.clone(),
    }
}

/// Labels of the CT's grid as they lie in a phase, nearest neighbour.
pub fn warp_labels(grid: &Grid, labels: &[u8], pull: &VectorField) -> Vec<u8> {
    let [nx, ny, nz] = grid.dims;
    let dims = [nx, ny, nz];
    let mut out = vec![0u8; labels.len()];
    out.par_chunks_mut((nx * ny).max(1))
        .enumerate()
        .for_each(|(k, plane)| {
            for j in 0..ny {
                for i in 0..nx {
                    let p = grid.voxel_to_patient(i as f64, j as f64, k as f64);
                    let c = grid.patient_to_voxel(p + pull.sample_patient(p));
                    let u = c.map(f64::round);
                    if (0..3).all(|a| u[a] >= 0.0 && u[a] < dims[a] as f64) {
                        let at = u.map(|v| v as usize);
                        plane[j * nx + i] = labels[at[0] + nx * (at[1] + ny * at[2])];
                    }
                }
            }
        });
    out
}
