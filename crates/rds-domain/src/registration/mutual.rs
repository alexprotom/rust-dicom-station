//! Rigid registration by mutual information: one 3D image laid onto
//! another of a different modality - an MR onto a CT of the same patient
//! in the same position - where the grey values have no common scale and
//! mean squares (the elastix engine's metric, [`super::elastix`]) has
//! nothing to minimise.
//!
//! **The measure** is the normalised mutual information of Studholme et
//! al. (1999), `NMI = (H(F) + H(M)) / H(F, M)`, between 1 (independent)
//! and 2 (one a function of the other): unlike the plain mutual
//! information it does not reward a pose for overlapping less of the
//! background. The joint histogram is Mattes et al.'s (2003): the fixed
//! value binned hard, the moving value through the cubic B-spline Parzen
//! window ([`super::parzen::beta3`]), which makes the measure a smooth
//! function of the pose; both ranges are the 0.5th to 99.5th percentiles
//! of the values seen, so a few bright vessels or metal do not squeeze the
//! anatomy into one bin.
//!
//! **The samples** are the voxels inside the body of the image whose body
//! is the smaller of the two (an MR of the pelvis inside a CT of the
//! abdomen and the pelvis), on a grid coarsened to each level's spacing,
//! every one up to [`MiParams::max_samples`] (a fixed stride beyond): the
//! same samples at every evaluation, so the cost is deterministic; the
//! other image is looked up at the sample's place through the pose (or its
//! exact inverse). The body is what lies above a threshold: -500 for an
//! image that has values that low (a CT), else a tenth of the way from its
//! 0.5th to its 99.5th percentile (an MR's background). A sample the pose
//! takes outside the other image does not count, and the measure is
//! `1 + (NMI - 1) * overlap`, the fraction of samples that do count: a
//! sliver of the edge, whose few samples can be told apart by chance, does
//! not outbid the anatomy. Each level works on both images blurred to half
//! its spacing (Gaussian), the looked-up one interpolated trilinearly.
//!
//! **The search.** Two scanners' patient coordinates can be centimetres
//! apart for the same anatomy, and mutual information has false optima far
//! from the right one. At the coarsest level Powell's method
//! ([`super::optim::powell`]) starts from a grid of translations around the
//! identity (every [`MiParams::search_mm`] / 2 up to `search_mm` along
//! each axis: 125 starts) and from the two bodies' centroids laid on each
//! other; the four best go on to a longer search, and the best of them to
//! the finer levels. Rotations start at zero: the patient lies the same way
//! in both (a head-first and a feet-first scan of a supine patient share
//! their patient axes), so only the scanners' small differences are left.
//! Deterministic throughout: fixed samples, fixed starts, a serial sum.

use std::time::Instant;

use anyhow::{bail, Result};
use rayon::prelude::*;

use super::optim::{powell, Bounds, Limits};
use super::parzen::beta3;
use super::{RigidTransform, Transform3};
use crate::geometry::Vec3;
use crate::progress::{Progress, ProgressSink};
use crate::volume::{Grid, Volume};

/// The least fraction of the samples a pose must lay inside the moving
/// image.
pub const MIN_OVERLAP: f64 = 0.15;

/// What [`register_rigid_mi`] does.
#[derive(Clone, Debug)]
pub struct MiParams {
    /// The levels' sample spacing, coarse to fine, mm.
    pub levels_mm: Vec<f64>,
    /// Histogram bins per image.
    pub bins: usize,
    /// Samples per level, at most.
    pub max_samples: usize,
    /// How far the coarse search reaches from the identity, mm.
    pub search_mm: f64,
}

impl Default for MiParams {
    fn default() -> Self {
        MiParams {
            levels_mm: vec![8.0, 4.0, 2.5],
            bins: 32,
            max_samples: 30_000,
            search_mm: 80.0,
        }
    }
}

/// What it found.
#[derive(Clone)]
pub struct MiResult {
    /// Fixed patient coordinates to moving ones, as every registration of
    /// the station maps.
    pub transform: Transform3,
    /// NMI at the identity and at the result, on the finest level.
    pub nmi_identity: f64,
    pub nmi: f64,
    /// Fraction of the finest level's samples the result lays inside the
    /// other image.
    pub overlap: f64,
    /// The samples were the moving image's (its body the smaller).
    pub sampled_moving: bool,
    pub starts: usize,
    pub evaluations: usize,
    pub elapsed_secs: f64,
}

impl MiResult {
    /// One line: the measure, where it moved, how long it took.
    pub fn line(&self) -> String {
        let p = self.transform.rigid.params();
        format!(
            "NMI {:.4} -> {:.4} (overlap {:.0} % of the {} image's body), shift ({:.1}, {:.1}, {:.1}) mm, turn ({:.1}, {:.1}, {:.1}) deg; {} starts, {} evaluations, {:.1} s",
            self.nmi_identity,
            self.nmi,
            100.0 * self.overlap,
            if self.sampled_moving { "moving" } else { "fixed" },
            p[3],
            p[4],
            p[5],
            p[0].to_degrees(),
            p[1].to_degrees(),
            p[2].to_degrees(),
            self.starts,
            self.evaluations,
            self.elapsed_secs
        )
    }
}

/// An image as the measure reads it: `f32` values on a grid.
struct Field3 {
    data: Vec<f32>,
    grid: Grid,
}

/// `g` over the same extent with at least `s` mm between samples along each
/// axis (an axis already coarser keeps its own).
fn coarse(g: &Grid, s: f64) -> Grid {
    let mut out = g.clone();
    for a in 0..3 {
        if g.spacing[a] >= s || g.dims[a] <= 1 {
            continue;
        }
        let extent = g.spacing[a] * (g.dims[a] - 1) as f64;
        let n = (extent / s).floor() as usize + 1;
        out.dims[a] = n.max(2);
        out.spacing[a] = extent / (out.dims[a] - 1) as f64;
    }
    out
}

impl Field3 {
    /// `v` sampled onto `onto` (trilinear) and blurred by `sigma_mm`.
    fn of(v: &Volume, onto: &Grid, sigma_mm: f64) -> Field3 {
        let [nx, ny, nz] = onto.dims;
        let fill = v.min_value as f32;
        let data: Vec<f32> = (0..nx * ny * nz)
            .into_par_iter()
            .map(|n| {
                let q = onto.voxel_to_patient(
                    (n % nx) as f64,
                    ((n / nx) % ny) as f64,
                    (n / (nx * ny)) as f64,
                );
                v.sample_patient(q).unwrap_or(fill)
            })
            .collect();
        let data = crate::morphology::blur_mm(&data, onto.dims, onto.spacing, sigma_mm);
        Field3 {
            data,
            grid: onto.clone(),
        }
    }

    /// Trilinear at a patient point; `None` outside.
    #[inline]
    fn sample(&self, q: Vec3) -> Option<f32> {
        let c = self.grid.patient_to_voxel(q);
        let [nx, ny, nz] = self.grid.dims;
        let lim = |x: f64, n: usize| x >= 0.0 && x <= (n - 1) as f64;
        if !(lim(c[0], nx) && lim(c[1], ny) && lim(c[2], nz)) {
            return None;
        }
        let (i, j, k) = (
            (c[0].floor() as usize).min(nx.saturating_sub(2)),
            (c[1].floor() as usize).min(ny.saturating_sub(2)),
            (c[2].floor() as usize).min(nz.saturating_sub(2)),
        );
        let (fx, fy, fz) = (
            (c[0] - i as f64) as f32,
            (c[1] - j as f64) as f32,
            (c[2] - k as f64) as f32,
        );
        let at = |a: usize, b: usize, cc: usize| {
            let (a, b, cc) = (a.min(nx - 1), b.min(ny - 1), cc.min(nz - 1));
            self.data[(cc * ny + b) * nx + a]
        };
        let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let c00 = l(at(i, j, k), at(i + 1, j, k), fx);
        let c10 = l(at(i, j + 1, k), at(i + 1, j + 1, k), fx);
        let c01 = l(at(i, j, k + 1), at(i + 1, j, k + 1), fx);
        let c11 = l(at(i, j + 1, k + 1), at(i + 1, j + 1, k + 1), fx);
        Some(l(l(c00, c10, fy), l(c01, c11, fy), fz))
    }
}

/// The 0.5th and 99.5th percentiles of `v`.
fn range(v: impl Iterator<Item = f32>) -> (f32, f32) {
    let mut s: Vec<f32> = v.filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return (0.0, 1.0);
    }
    s.sort_by(f32::total_cmp);
    let q = |f: f64| s[((s.len() - 1) as f64 * f).round() as usize];
    let (lo, hi) = (q(0.005), q(0.995));
    if hi > lo {
        (lo, hi)
    } else {
        (lo, lo + 1.0)
    }
}

/// Where an image's body begins: -500 for one with values that low (a
/// CT), else a tenth of the way up its range (an MR's background below).
fn body_threshold(data: &[f32]) -> f32 {
    let (lo, hi) = range(data.iter().copied());
    if lo < -500.0 {
        -500.0
    } else {
        lo + 0.1 * (hi - lo)
    }
}

/// One image at one level, blurred, with its body threshold.
struct Side {
    field: Field3,
    threshold: f32,
}

impl Side {
    fn new(v: &Volume, spacing: f64) -> Side {
        let g = coarse(&v.grid(), spacing);
        let field = Field3::of(v, &g, 0.5 * spacing);
        let threshold = body_threshold(&field.data);
        Side { field, threshold }
    }

    /// The body's voxels, as indices.
    fn body(&self) -> Vec<usize> {
        (0..self.field.data.len())
            .filter(|&n| self.field.data[n] > self.threshold)
            .collect()
    }

    fn body_cm3(&self) -> f64 {
        self.body().len() as f64 * self.field.grid.voxel_cm3()
    }

    fn position(&self, n: usize) -> Vec3 {
        let [nx, ny, _] = self.field.grid.dims;
        self.field.grid.voxel_to_patient(
            (n % nx) as f64,
            ((n / nx) % ny) as f64,
            (n / (nx * ny)) as f64,
        )
    }

    fn centroid(&self) -> Vec3 {
        let b = self.body();
        let n = b.len().max(1) as f64;
        b.iter().fold(Vec3::ZERO, |a, &i| a + self.position(i)) * (1.0 / n)
    }
}

/// One level: the samples of one image and the other image to look up.
struct Level {
    points: Vec<Vec3>,
    point_bin: Vec<u16>,
    other: Field3,
    olo: f32,
    oscale: f32,
    bins: usize,
    /// The samples are the moving image's: the fixed one is looked up
    /// through the pose's inverse.
    sampled_moving: bool,
    fixed_centroid: Vec3,
    moving_centroid: Vec3,
}

impl Level {
    fn new(fixed: &Volume, moving: &Volume, spacing: f64, params: &MiParams) -> Level {
        let f = Side::new(fixed, spacing);
        let m = Side::new(moving, spacing);
        let (fixed_centroid, moving_centroid) = (f.centroid(), m.centroid());
        let sampled_moving = m.body_cm3() < f.body_cm3();
        let (sampled, other) = if sampled_moving { (m, f) } else { (f, m) };
        let inside = sampled.body();
        let stride = inside.len().div_ceil(params.max_samples.max(1)).max(1);
        let picked: Vec<usize> = inside.iter().step_by(stride).copied().collect();
        let points: Vec<Vec3> = picked.iter().map(|&n| sampled.position(n)).collect();
        let (slo, shi) = range(picked.iter().map(|&n| sampled.field.data[n]));
        let b = params.bins as f32;
        let point_bin = picked
            .iter()
            .map(|&n| {
                (((sampled.field.data[n] - slo) / (shi - slo)) * (b - 1.0)).clamp(0.0, b - 1.0)
                    as u16
            })
            .collect();
        let (olo, ohi) = range(other.field.data.iter().copied());
        Level {
            points,
            point_bin,
            other: other.field,
            olo,
            oscale: (b - 1.0) / (ohi - olo),
            bins: params.bins,
            sampled_moving,
            fixed_centroid,
            moving_centroid,
        }
    }

    /// NMI of the pose and the fraction of samples inside the other image.
    fn nmi(&self, t: &RigidTransform) -> (f64, f64) {
        let nb = self.bins;
        let mut joint = vec![0.0f64; nb * nb];
        let mut n = 0usize;
        for (p, &sb) in self.points.iter().zip(&self.point_bin) {
            let q = if self.sampled_moving {
                t.unmap(*p)
            } else {
                t.map(*p)
            };
            let Some(v) = self.other.sample(q) else {
                continue;
            };
            n += 1;
            let x = ((v - self.olo) * self.oscale).clamp(0.0, (nb - 1) as f32) as f64;
            let c = x.floor() as i64;
            let row = sb as usize * nb;
            for j in (c - 1)..=(c + 2) {
                if j < 0 || j >= nb as i64 {
                    continue;
                }
                let w = beta3(x - j as f64);
                if w > 0.0 {
                    joint[row + j as usize] += w;
                }
            }
        }
        let overlap = n as f64 / self.points.len().max(1) as f64;
        let total: f64 = joint.iter().sum();
        if total <= 0.0 {
            return (1.0, overlap);
        }
        let mut ps = vec![0.0f64; nb];
        let mut po = vec![0.0f64; nb];
        let mut hj = 0.0;
        for a in 0..nb {
            for b in 0..nb {
                let v = joint[a * nb + b] / total;
                if v > 0.0 {
                    hj -= v * v.ln();
                    ps[a] += v;
                    po[b] += v;
                }
            }
        }
        let h = |q: &[f64]| {
            -q.iter()
                .filter(|&&v| v > 0.0)
                .map(|v| v * v.ln())
                .sum::<f64>()
        };
        let nmi = if hj > 0.0 {
            (h(&ps) + h(&po)) / hj
        } else {
            1.0
        };
        (nmi, overlap)
    }

    /// What the search minimises.
    fn cost(&self, t: &RigidTransform) -> f64 {
        let (nmi, overlap) = self.nmi(t);
        if overlap < MIN_OVERLAP {
            0.0
        } else {
            -(1.0 + (nmi - 1.0) * overlap)
        }
    }
}

/// Parameters of the search: `[tx, ty, tz]` mm and `[rx, ry, rz]` scaled
/// so a unit turns a point 100 mm out by about a millimetre.
const TURN: f64 = 0.01;

fn pose(x: &[f64], center: Vec3) -> RigidTransform {
    RigidTransform::new(
        [x[3] * TURN, x[4] * TURN, x[5] * TURN, x[0], x[1], x[2]],
        center,
    )
}

/// Lay `moving` onto `fixed` by normalised mutual information: see the
/// module doc. The transform maps fixed patient coordinates to moving
/// ones.
pub fn register_rigid_mi(
    fixed: &Volume,
    moving: &Volume,
    params: &MiParams,
    p: &Progress,
) -> Result<MiResult> {
    let start = Instant::now();
    if fixed.is_empty() || moving.is_empty() {
        bail!("both images need voxels");
    }
    if params.levels_mm.is_empty() {
        bail!("no level to register at");
    }
    let levels = params.levels_mm.len();
    let mut evaluations = 0usize;
    let mut best: Vec<f64> = vec![0.0; 6];
    let mut center = Vec3::ZERO;
    let mut starts = 0usize;
    let mut finest: Option<Level> = None;
    for (li, &spacing) in params.levels_mm.iter().enumerate() {
        p.report(
            li as f32 / levels as f32,
            &format!("Mutual information at {spacing} mm"),
        );
        if p.cancelled() {
            bail!("registration {}", crate::progress::CANCELLED);
        }
        let level = Level::new(fixed, moving, spacing, params);
        if level.points.len() < 100 {
            bail!(
                "the image sampled has {} voxels in its body at {spacing} mm: nothing to register",
                level.points.len()
            );
        }
        if li == 0 {
            // The turns are about the fixed body's centroid.
            center = level.fixed_centroid;
        }
        let mut cost = |x: &[f64]| level.cost(&pose(x, center));
        let r = params.search_mm;
        let bounds: Bounds = vec![
            (-4.0 * r, 4.0 * r),
            (-4.0 * r, 4.0 * r),
            (-4.0 * r, 4.0 * r),
            (-50.0, 50.0),
            (-50.0, 50.0),
            (-50.0, 50.0),
        ];
        if li == 0 {
            // Starts: the two bodies' centroids on each other, and a grid
            // of shifts around the identity.
            let d = level.moving_centroid - level.fixed_centroid;
            let mut seeds: Vec<Vec<f64>> = vec![vec![d.x, d.y, d.z, 0.0, 0.0, 0.0]];
            let steps = [-r, -r / 2.0, 0.0, r / 2.0, r];
            for &a in &steps {
                for &b in &steps {
                    for &c in &steps {
                        seeds.push(vec![a, b, c, 0.0, 0.0, 0.0]);
                    }
                }
            }
            // Each seed a short local search; the best few searched on.
            let quick = Limits {
                max_evaluations: 150,
                ftol: 1e-4,
                xtol: 0.5,
                initial_step: spacing,
            };
            let mut found: Vec<(f64, Vec<f64>)> = Vec::with_capacity(seeds.len());
            for (si, s) in seeds.iter().enumerate() {
                if si % 16 == 0 {
                    p.report(
                        0.6 * si as f32 / seeds.len() as f32 / levels as f32,
                        &format!("Mutual information: start {}/{}", si + 1, seeds.len()),
                    );
                    if p.cancelled() {
                        bail!("registration {}", crate::progress::CANCELLED);
                    }
                }
                let o = powell(&mut cost, s, &bounds, quick);
                evaluations += o.evaluations;
                found.push((o.value, o.x));
            }
            starts = seeds.len();
            found.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut top: Option<(f64, Vec<f64>)> = None;
            for (_, x) in found.into_iter().take(4) {
                let o = powell(
                    &mut cost,
                    &x,
                    &bounds,
                    Limits {
                        max_evaluations: 800,
                        ftol: 1e-6,
                        xtol: 0.1,
                        initial_step: spacing / 2.0,
                    },
                );
                evaluations += o.evaluations;
                if top.as_ref().is_none_or(|t| o.value < t.0) {
                    top = Some((o.value, o.x));
                }
            }
            best = top.map(|t| t.1).unwrap_or(best);
        } else {
            let o = powell(
                &mut cost,
                &best,
                &bounds,
                Limits {
                    max_evaluations: 1000,
                    ftol: 1e-6,
                    xtol: 0.05,
                    initial_step: spacing / 2.0,
                },
            );
            evaluations += o.evaluations;
            best = o.x;
        }
        if li + 1 == levels {
            finest = Some(level);
        }
    }
    let level = finest.expect("one level at least");
    let rigid = pose(&best, center);
    let (nmi, overlap) = level.nmi(&rigid);
    let (nmi_identity, _) = level.nmi(&RigidTransform::identity(center));
    if overlap < MIN_OVERLAP || nmi <= 1.0 {
        bail!(
            "no pose lays the moving image on the fixed one (overlap {:.0} %)",
            100.0 * overlap
        );
    }
    p.report(1.0, "Mutual information: done");
    Ok(MiResult {
        transform: Transform3::rigid_only(rigid),
        nmi_identity,
        nmi,
        overlap,
        sampled_moving: level.sampled_moving,
        starts,
        evaluations,
        elapsed_secs: start.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A phantom of three materials and its "MR": the same anatomy with
    /// the grey values remapped non-monotonically (bone dark, fat bright),
    /// shifted 25 mm and turned 4 degrees. Mean squares cannot see that
    /// the two are one; mutual information finds the shift and the turn.
    #[test]
    fn a_remapped_image_is_found_by_mutual_information() {
        let dims = [64usize, 64, 48];
        let sp = 3.0;
        let grid = |o: Vec3| Grid {
            dims,
            spacing: [sp; 3],
            origin: o,
            row_dir: Vec3::new(1.0, 0.0, 0.0),
            col_dir: Vec3::new(0.0, 1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            frame_of_reference_uid: String::new(),
        };
        // Patient-space anatomy: a body ellipsoid, two "bones", a "fat" layer.
        let anatomy = |x: Vec3| -> u8 {
            let e = (x.x / 70.0).powi(2) + (x.y / 50.0).powi(2) + (x.z / 60.0).powi(2);
            if e > 1.0 {
                return 0;
            }
            if ((x.x - 25.0).powi(2) + (x.y + 5.0).powi(2)).sqrt() < 9.0 && x.z.abs() < 40.0 {
                return 2;
            }
            if (x.x + 20.0).abs() < 6.0 && (x.y - 10.0).abs() < 15.0 && (x.z - 10.0).abs() < 25.0 {
                return 2;
            }
            if e > 0.75 {
                return 3;
            }
            1
        };
        let fixed_grid = grid(Vec3::new(-95.0, -95.0, -70.0));
        let ct = |m: u8| [-1000i16, 40, 900, -100][m as usize];
        let mr = |m: u8| [0i16, 300, 60, 900][m as usize];
        let make = |g: &Grid, f: &dyn Fn(Vec3) -> i16| {
            let mut data = Vec::with_capacity(dims.iter().product());
            for k in 0..dims[2] {
                for j in 0..dims[1] {
                    for i in 0..dims[0] {
                        data.push(f(g.voxel_to_patient(i as f64, j as f64, k as f64)));
                    }
                }
            }
            let (lo, hi) = (
                *data.iter().min().unwrap_or(&0),
                *data.iter().max().unwrap_or(&0),
            );
            Volume {
                rescale: crate::volume::Rescale::IDENTITY,
                data,
                dims: g.dims,
                spacing: g.spacing,
                origin: g.origin,
                row_dir: g.row_dir,
                col_dir: g.col_dir,
                normal: g.normal,
                frame_of_reference_uid: String::new(),
                min_value: lo,
                max_value: hi,
            }
        };
        // The truth: moving coordinates of a fixed point.
        let truth = RigidTransform::new(
            [0.0, 0.0, 4.0f64.to_radians(), 25.0, -10.0, 8.0],
            Vec3::ZERO,
        );
        let fixed = make(&fixed_grid, &|x| ct(anatomy(x)));
        let moving_grid = grid(Vec3::new(-70.0, -105.0, -62.0));
        let moving = make(&moving_grid, &|q| mr(anatomy(truth.unmap(q))));
        let r = register_rigid_mi(&fixed, &moving, &MiParams::default(), &Progress::default())
            .expect("it registers");
        // Where three points of the body go, against the truth.
        let mut worst: f64 = 0.0;
        for x in [
            Vec3::new(25.0, -5.0, 0.0),
            Vec3::new(-20.0, 10.0, 10.0),
            Vec3::new(0.0, 30.0, -30.0),
        ] {
            worst = worst.max((r.transform.map(x) - truth.map(x)).length());
        }
        assert!(worst < 2.5, "{} mm off: {}", worst, r.line());
        assert!(r.nmi > r.nmi_identity, "{}", r.line());
    }
}
