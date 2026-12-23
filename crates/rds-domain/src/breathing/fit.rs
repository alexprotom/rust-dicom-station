//! Fitting the lung shape model to a patient's lobes.
//!
//! The reference (MONAI-Physio, `workflow_fit_statistical_model_to_patient`)
//! in three steps, here in the same order:
//!
//! 1. **Affine** ([`align`]): the bounding boxes' centres and diagonals
//!    matched, then iterative closest points, first for a similarity and
//!    then for an affine map. The reference lets ITK descend on the
//!    distance of the model's points to the patient's; here each step is
//!    the least-squares solution for the pairs, and the pairs are taken
//!    both ways (the patient's nearest model points too): one way only,
//!    exact solutions pull the model together inside the lungs.
//! 2. **Shape** ([`shape`]): the six coefficients of the statistical model,
//!    within 3.5 standard deviations, by L-BFGS on half the mean distance of
//!    the model's points to the lobes (nothing inside them) and half the
//!    mean distance of the patient's surface to the model, each cut off at
//!    10 mm. These coefficients are what the motion network is told about
//!    the patient.
//! 3. **Snap** ([`snap`]): six modes cannot describe a lung, and the
//!    reference says of the surface so far that it is not a substitute for
//!    the last step, a deformable registration of distance maps by
//!    uniGradICON. Its weights are not used here; instead each vertex is
//!    drawn to the patient's surface of the lobe it belongs to, the
//!    corrections smoothed over the surface, less and less from round to
//!    round. The coefficients stay those of step 2.

use rayon::prelude::*;

use crate::geometry::Vec3;
use crate::lungmotion::{Template, COEFFICIENT_BOUND, LOBES, MODES};
use crate::morphology;
use crate::par::ordered_fold;
use crate::posture::se3::{self, M3};
use crate::progress::{ProgressSink, CANCELLED};
use crate::registration::shape::{signed_distance, surface_points};
use crate::registration::{optim, Mat4};
use crate::volume::Grid;
use anyhow::{bail, Result};

use super::field;
use super::nearest::PointTree;

/// Distances are cut off here, mm, and divided by [`SCALE`], as the
/// reference's are.
const CLIP_MM: f64 = 10.0;
const SCALE: f64 = 5.0;
/// Every this many of the model's vertices, and of the patient's surface
/// points, is used in the shape fit.
const STRIDE: usize = 4;
/// Points of each side in the affine step.
const ICP_POINTS: usize = 6000;
/// How far the snap looks for a lobe's surface.
const SNAP_REACH_MM: f64 = 25.0;
/// The Gaussian over the corrections of each round, mm.
const SNAP_SIGMAS: [f64; 10] = [20.0, 16.0, 13.0, 10.0, 8.0, 6.0, 5.0, 5.0, 4.0, 4.0];

/// The five lobes of a scan: 1 to 5 in the order of [`LOBES`], 0 elsewhere.
#[derive(Clone)]
pub struct Lobes {
    pub labels: Vec<u8>,
    pub grid: Grid,
}

impl Lobes {
    pub fn volumes_cm3(&self) -> [f64; 5] {
        let mut n = [0usize; 6];
        for &l in &self.labels {
            n[(l as usize).min(5)] += (l <= 5) as usize;
        }
        std::array::from_fn(|l| n[l + 1] as f64 * self.grid.voxel_cm3())
    }

    /// What stands in the way of a fit: a lobe that is missing.
    pub fn check(&self) -> Result<()> {
        let v = self.volumes_cm3();
        let gone: Vec<&str> = (0..5).filter(|&l| v[l] < 10.0).map(|l| LOBES[l]).collect();
        if !gone.is_empty() {
            bail!(
                "the scan does not show all five lobes (missing: {}); the lung model needs \
                 them all",
                gone.join(", ")
            );
        }
        Ok(())
    }

    /// Whether the lungs run out of the scan at its first or last slice.
    pub fn cut_off(&self) -> bool {
        let n = self.grid.dims[0] * self.grid.dims[1];
        let any = |s: &[u8]| s.iter().filter(|&&l| l != 0).count() > 25;
        self.labels.len() >= n
            && (any(&self.labels[..n]) || any(&self.labels[self.labels.len() - n..]))
    }

    /// Their part of the scan and `margin` mm around.
    fn cropped(&self, margin: f64) -> Option<Lobes> {
        let (lo, hi) = morphology::mask_bbox(&self.labels, self.grid.dims)?;
        let g = &self.grid;
        let pad = |a: usize| (margin / g.spacing[a]).ceil() as usize;
        let lo: [usize; 3] = std::array::from_fn(|a| lo[a].saturating_sub(pad(a)));
        let hi: [usize; 3] = std::array::from_fn(|a| (hi[a] + pad(a)).min(g.dims[a] - 1));
        let dims: [usize; 3] = std::array::from_fn(|a| hi[a] - lo[a] + 1);
        let mut labels = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
        for k in lo[2]..=hi[2] {
            for j in lo[1]..=hi[1] {
                let row = g.dims[0] * (j + g.dims[1] * k);
                labels.extend_from_slice(&self.labels[row + lo[0]..=row + hi[0]]);
            }
        }
        Some(Lobes {
            labels,
            grid: Grid {
                dims,
                origin: g.voxel_to_patient(lo[0] as f64, lo[1] as f64, lo[2] as f64),
                ..g.clone()
            },
        })
    }

    /// The surface of every lobe, one list a lobe (fissures in both).
    pub fn surfaces(&self) -> [Vec<Vec3>; 5] {
        std::array::from_fn(|l| {
            let mask: Vec<u8> = self
                .labels
                .par_iter()
                .map(|&v| (v as usize == l + 1) as u8)
                .collect();
            surface_points(&mask, &self.grid)
        })
    }
}

/// `n` of `points` at even places.
pub(super) fn thin(points: &[Vec3], n: usize) -> Vec<Vec3> {
    if points.len() <= n {
        return points.to_vec();
    }
    (0..n).map(|i| points[i * points.len() / n]).collect()
}

fn stop(sink: &dyn ProgressSink) -> Result<()> {
    if sink.cancelled() {
        bail!(CANCELLED);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. Affine
// ---------------------------------------------------------------------------

fn bounds(points: &[Vec3]) -> (Vec3, Vec3) {
    let mut lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut hi = lo * -1.0;
    for p in points {
        lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
        hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
    }
    (lo, hi)
}

fn mat4(l: &M3, t: Vec3) -> Mat4 {
    Mat4([
        [l[0][0], l[0][1], l[0][2], t.x],
        [l[1][0], l[1][1], l[1][2], t.y],
        [l[2][0], l[2][1], l[2][2], t.z],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

fn times(l: &M3, v: Vec3) -> Vec3 {
    Vec3::new(
        l[0][0] * v.x + l[0][1] * v.y + l[0][2] * v.z,
        l[1][0] * v.x + l[1][1] * v.y + l[1][2] * v.z,
        l[2][0] * v.x + l[2][1] * v.y + l[2][2] * v.z,
    )
}

/// The similarity or affine map that best takes `from` onto `to`, pair by
/// pair.
fn solve(from: &[Vec3], to: &[Vec3], affine: bool) -> Option<Mat4> {
    let n = from.len() as f64;
    let mean = |v: &[Vec3]| v.iter().fold(Vec3::ZERO, |s, &p| s + p) * (1.0 / n);
    let (a, b) = (mean(from), mean(to));
    // Covariances `sum q p^T` and `sum p p^T` about the means.
    let (mut qp, mut pp): (M3, M3) = ([[0.0; 3]; 3], [[0.0; 3]; 3]);
    for (&p, &q) in from.iter().zip(to) {
        let (p, q) = (p - a, q - b);
        let (p, q) = ([p.x, p.y, p.z], [q.x, q.y, q.z]);
        for i in 0..3 {
            for j in 0..3 {
                qp[i][j] += q[i] * p[j];
                pp[i][j] += p[i] * p[j];
            }
        }
    }
    let l = if affine {
        let inverse = mat4(&pp, Vec3::ZERO).invert()?.0;
        let inverse: M3 = std::array::from_fn(|i| std::array::from_fn(|j| inverse[i][j]));
        se3::mat_mul(&qp, &inverse)
    } else {
        let r = se3::nearest_rotation(&qp)?;
        let along: f64 = (0..3)
            .map(|i| (0..3).map(|j| r[i][j] * qp[i][j]).sum::<f64>())
            .sum();
        let scale = along / (pp[0][0] + pp[1][1] + pp[2][2]);
        r.map(|row| row.map(|v| v * scale))
    };
    Some(mat4(&l, b - times(&l, a)))
}

/// The affine map that lays the points `model` on the points `patient`.
pub fn align(model: &[Vec3], patient: &[Vec3], sink: &dyn ProgressSink) -> Result<Mat4> {
    let (m, p) = (thin(model, ICP_POINTS), thin(patient, ICP_POINTS));
    if m.len() < 10 || p.len() < 10 {
        bail!("too few surface points to align the lung model with");
    }
    let ((mlo, mhi), (plo, phi)) = (bounds(model), bounds(patient));
    let s = (phi - plo).length() / (mhi - mlo).length().max(1e-6);
    let mut map = mat4(
        &[[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]],
        (plo + phi) * 0.5 - (mlo + mhi) * (0.5 * s),
    );
    let tree = PointTree::new(&p);
    for affine in [false, true] {
        let mut last = f64::INFINITY;
        for _ in 0..80 {
            stop(sink)?;
            let moved: Vec<Vec3> = m.iter().map(|&v| map.map(v)).collect();
            let there = tree.nearest_all(&moved);
            let back = PointTree::new(&moved).nearest_all(&p);
            let mean = there.iter().chain(&back).map(|h| h.1).sum::<f64>()
                / (there.len() + back.len()) as f64;
            if last - mean < 1e-4 {
                break;
            }
            last = mean;
            let from: Vec<Vec3> = m
                .iter()
                .copied()
                .chain(back.iter().map(|h| m[h.0 as usize]))
                .collect();
            let to: Vec<Vec3> = there
                .iter()
                .map(|h| p[h.0 as usize])
                .chain(p.iter().copied())
                .collect();
            match solve(&from, &to, affine) {
                Some(next) => map = next,
                None => break,
            }
        }
    }
    Ok(map)
}

// ---------------------------------------------------------------------------
// 2. Shape
// ---------------------------------------------------------------------------

/// A scalar on a lattice, read with its gradient.
struct Map<'a> {
    values: &'a [f32],
    grid: &'a Grid,
}

impl Map<'_> {
    /// The trilinear value and its exact slope within the cell. Outside the
    /// lattice, the edge's value and the way back to it.
    fn at(&self, p: Vec3) -> (f64, Vec3) {
        let (g, d) = (self.grid, self.grid.dims);
        let c = g.patient_to_voxel(p);
        let (mut i, mut f, mut out) = ([0usize; 3], [0f64; 3], [0f64; 3]);
        for a in 0..3 {
            let u = c[a].clamp(0.0, (d[a] - 1) as f64);
            out[a] = (c[a] - u) * g.spacing[a];
            i[a] = (u as usize).min(d[a].saturating_sub(2));
            f[a] = u - i[a] as f64;
        }
        let step = [1, d[0], d[0] * d[1]];
        let base = i[0] + d[0] * (i[1] + d[1] * i[2]);
        let v = |c: usize| -> f64 {
            let at = (0..3).fold(base, |at, a| {
                at + if (c >> a) & 1 == 1 && d[a] > 1 {
                    step[a]
                } else {
                    0
                }
            });
            self.values[at] as f64
        };
        let w = |c: usize, a: usize| if (c >> a) & 1 == 1 { f[a] } else { 1.0 - f[a] };
        let mut value = 0.0;
        let mut slope = [0f64; 3];
        for c in 0..8 {
            let x = v(c);
            value += x * w(c, 0) * w(c, 1) * w(c, 2);
            for (a, s) in slope.iter_mut().enumerate() {
                let sign = if (c >> a) & 1 == 1 { 1.0 } else { -1.0 };
                *s += sign * x * w(c, (a + 1) % 3) * w(c, (a + 2) % 3);
            }
        }
        let axes = field::axes_of(g);
        let mut way = Vec3::ZERO;
        let mut grad = Vec3::ZERO;
        for a in 0..3 {
            way = way + axes[a] * out[a];
            if out[a] == 0.0 {
                grad = grad + axes[a] * (slope[a] / g.spacing[a]);
            }
        }
        let far = way.length();
        if far > 0.0 {
            value += far;
            grad = grad + way * (1.0 / far);
        }
        (value, grad)
    }
}

/// The coefficients that bring the aligned model closest to the lobes, and
/// the objective there.
fn shape(
    template: &Template,
    map: &Mat4,
    lobes: &Lobes,
    patient: &[Vec3],
    sink: &dyn ProgressSink,
) -> Result<([f64; MODES], f64)> {
    let mask: Vec<u8> = lobes.labels.par_iter().map(|&l| (l != 0) as u8).collect();
    let outside: Vec<f32> =
        morphology::dist2_to_foreground(&mask, lobes.grid.dims, lobes.grid.spacing)
            .into_par_iter()
            .map(|d2| ((d2.max(0.0) as f64).sqrt().min(CLIP_MM) / SCALE) as f32)
            .collect();
    let distance = Map {
        values: &outside,
        grid: &lobes.grid,
    };
    let linear: M3 = std::array::from_fn(|i| std::array::from_fn(|j| map.0[i][j]));
    // Each used vertex: where it is, and how each mode moves it.
    let rows: Vec<(Vec3, [Vec3; MODES])> = (0..template.points.len())
        .step_by(STRIDE)
        .collect::<Vec<_>>()
        .par_iter()
        .map(|&v| {
            let p = template.points[v].map(f64::from);
            (
                map.map(Vec3::new(p[0], p[1], p[2])),
                std::array::from_fn(|m| {
                    let d = template.mode(m, v);
                    times(&linear, Vec3::new(d[0], d[1], d[2]))
                }),
            )
        })
        .collect();
    let place = |c: &[f64], r: &(Vec3, [Vec3; MODES])| {
        c.iter().zip(&r.1).fold(r.0, |p, (&c, &d)| p + d * c)
    };
    let zero = || (0.0f64, [0.0f64; MODES]);
    let add = |mut a: (f64, [f64; MODES]), b: (f64, [f64; MODES])| {
        a.0 += b.0;
        for m in 0..MODES {
            a.1[m] += b.1[m];
        }
        a
    };
    let objective = |c: &[f64], g: &mut [f64]| -> f64 {
        let (ahead, ahead_g) = ordered_fold(
            &rows,
            |piece, _| {
                piece.iter().fold(zero(), |mut s, r| {
                    let (d, grad) = distance.at(place(c, r));
                    s.0 += d;
                    for m in 0..MODES {
                        s.1[m] += grad.dot(r.1[m]);
                    }
                    s
                })
            },
            add,
            zero(),
        );
        let points: Vec<Vec3> = rows.par_iter().map(|r| place(c, r)).collect();
        let hits = PointTree::new(&points).nearest_all(patient);
        let (back, back_g) = ordered_fold(
            &hits,
            |piece, from| {
                piece
                    .iter()
                    .enumerate()
                    .fold(zero(), |mut s, (i, &(v, d))| {
                        s.0 += d.min(CLIP_MM) / SCALE;
                        if d > 0.0 && d < CLIP_MM {
                            let v = v as usize;
                            let pull = (points[v] - patient[from + i]) * (1.0 / (d * SCALE));
                            for m in 0..MODES {
                                s.1[m] += pull.dot(rows[v].1[m]);
                            }
                        }
                        s
                    })
            },
            add,
            zero(),
        );
        let (a, b) = (0.5 / rows.len() as f64, 0.5 / patient.len() as f64);
        for m in 0..MODES {
            g[m] = a * ahead_g[m] + b * back_g[m];
        }
        a * ahead + b * back
    };
    // Cancelled: the optimizer is told nothing improves, and ends.
    let guarded = |c: &[f64], g: &mut [f64]| {
        if sink.cancelled() {
            g.fill(0.0);
            return f64::INFINITY;
        }
        objective(c, g)
    };
    let limits = vec![(-COEFFICIENT_BOUND, COEFFICIENT_BOUND); MODES];
    // The nearest points change from step to step, which can end a run a
    // little early; it is taken up again until that gains nothing.
    let mut best = optim::lbfgs(guarded, &[0.0; MODES], &limits, 100, 0.5);
    for _ in 0..8 {
        stop(sink)?;
        let next = optim::lbfgs(guarded, &best.x, &limits, 100, 0.1);
        let gain = best.value - next.value;
        if gain > 0.0 {
            best = next;
        }
        if gain < 1e-6 {
            break;
        }
    }
    stop(sink)?;
    Ok((std::array::from_fn(|m| best.x[m]), best.value))
}

// ---------------------------------------------------------------------------
// 3. Snap
// ---------------------------------------------------------------------------

/// Draw each vertex to the patient's surface of the lobes it belongs to.
fn snap(
    template: &Template,
    surface: &mut [Vec3],
    lobes: &Lobes,
    sink: &dyn ProgressSink,
) -> Result<()> {
    let maps: Vec<Vec<f32>> = (1..=5u8)
        .map(|l| {
            let mask: Vec<u8> = lobes.labels.par_iter().map(|&v| (v == l) as u8).collect();
            signed_distance(&mask, lobes.grid.dims, lobes.grid.spacing, SNAP_REACH_MM)
        })
        .collect();
    let mut member = vec![0u8; surface.len()];
    for (t, &l) in template.triangles.iter().zip(&template.lobe) {
        for &v in t {
            member[v as usize] |= 1 << l;
        }
    }
    let axes = field::axes_of(&lobes.grid);
    for sigma in SNAP_SIGMAS {
        stop(sink)?;
        let wanted: Vec<Vec3> = surface
            .par_iter()
            .zip(&member)
            .map(|(&p, &of)| {
                let (mut sum, mut n) = (Vec3::ZERO, 0.0);
                for (l, values) in maps.iter().enumerate() {
                    if of >> l & 1 == 0 {
                        continue;
                    }
                    let (d, g) = Map {
                        values,
                        grid: &lobes.grid,
                    }
                    .at(p);
                    let len = g.length();
                    // Flat where the map is cut off: no way to tell.
                    if len > 0.2 {
                        sum = sum + g * (-d / len);
                    }
                    n += 1.0;
                }
                if n > 0.0 {
                    sum * (1.0 / n)
                } else {
                    sum
                }
            })
            .collect();
        let f = field::spread(surface, &wanted, axes, sigma);
        surface
            .par_iter_mut()
            .for_each(|p| *p = *p + f.sample_patient(*p));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The whole fit
// ---------------------------------------------------------------------------

/// How far two surfaces are from each other, both ways, mm.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Apart {
    pub mean: f64,
    pub p95: f64,
}

impl Apart {
    pub fn between(a: &[Vec3], b: &[Vec3]) -> Apart {
        if a.is_empty() || b.is_empty() {
            return Apart {
                mean: f64::NAN,
                p95: f64::NAN,
            };
        }
        let (a, b) = (thin(a, 40_000), thin(b, 40_000));
        let mut d: Vec<f64> = PointTree::new(&b)
            .nearest_all(&a)
            .into_iter()
            .chain(PointTree::new(&a).nearest_all(&b))
            .map(|h| h.1)
            .collect();
        d.sort_by(f64::total_cmp);
        Apart {
            mean: d.iter().sum::<f64>() / d.len() as f64,
            p95: d[(d.len() - 1) * 95 / 100],
        }
    }
}

/// The lung model on a patient.
#[derive(Clone)]
pub struct Fit {
    /// Template space to the patient.
    pub affine: Mat4,
    /// Standard deviations of the shape model's modes.
    pub coefficients: [f64; MODES],
    /// Every template vertex on the patient at the scan's phase, mm.
    pub surface: Vec<Vec3>,
    /// The surface against the patient's lobes after the shape fit, and
    /// after the snap when there was one.
    pub shape: Apart,
    pub snapped: Option<Apart>,
}

impl Fit {
    /// Modes whose coefficient stopped at the bound: the shape model does
    /// not reach this patient there.
    pub fn at_bound(&self) -> Vec<usize> {
        (0..MODES)
            .filter(|&m| self.coefficients[m].abs() > COEFFICIENT_BOUND - 1e-3)
            .collect()
    }

    pub fn apart(&self) -> Apart {
        self.snapped.unwrap_or(self.shape)
    }
}

/// Fit the model to a scan's lobes.
pub fn fit(
    template: &Template,
    lobes: &Lobes,
    with_snap: bool,
    sink: &dyn ProgressSink,
) -> Result<Fit> {
    lobes.check()?;
    sink.report(0.0, "Aligning the lung model");
    let Some(near) = lobes.cropped(SNAP_REACH_MM) else {
        bail!("no lungs on this scan");
    };
    let patient: Vec<Vec3> = near.surfaces().concat();
    let model: Vec<Vec3> = template
        .points
        .iter()
        .map(|p| Vec3::new(p[0] as f64, p[1] as f64, p[2] as f64))
        .collect();
    let affine = align(&model, &patient, sink)?;
    sink.report(0.3, "Fitting the lung shape");
    let some: Vec<Vec3> = patient.iter().copied().step_by(STRIDE).collect();
    let (coefficients, _) = shape(template, &affine, &near, &some, sink)?;
    let mut surface: Vec<Vec3> = template
        .shaped(&coefficients)
        .into_par_iter()
        .map(|p| affine.map(Vec3::new(p[0], p[1], p[2])))
        .collect();
    let shape = Apart::between(&surface, &patient);
    let snapped = if with_snap {
        sink.report(0.7, "Drawing the model onto the lobes");
        snap(template, &mut surface, &near, sink)?;
        Some(Apart::between(&surface, &patient))
    } else {
        None
    };
    sink.report(1.0, "Lung model fitted");
    Ok(Fit {
        affine,
        coefficients,
        surface,
        shape,
        snapped,
    })
}
