//! The residual fitted as a velocity: what the bones leave - organs that
//! sag, the abdominal wall, the outline on a seat - recovered as a
//! stationary velocity field directly, by log-domain demons, rather than
//! as the logarithm of a B-spline registration's displacement.
//!
//! **Why.** A B-spline registration between a lying and a seated scan
//! returns a displacement field whose gradient is large where the content
//! changed (a bladder filling, gas); the logarithm of such a field misses
//! by many millimetres and folds, and the whole residual then had to be
//! scaled down to an eighth or a sixteenth so the path stays invertible -
//! which loses what it was fitted for. Here the velocity is the unknown: its
//! exponential is in the cost, every update is a velocity added to it, and
//! where its flow would fold it is held back *locally*, over a lattice node
//! or two, rather than everywhere.
//!
//! **The algorithm** (Vercauteren, Pennec, Perchant, Ayache, *Symmetric
//! log-domain diffeomorphic registration: a demons-based approach*, MICCAI
//! 2008, in its one-sided form, on the posture model's lattice). With `B`
//! the bones' blend (start to end), `u` the velocity on the lattice and
//! `phi = exp(u)` ([`super::svf::Svf::exp`]), the start image `F` is
//! compared with the end image pulled back through both, `M(B(phi(x)))`,
//! on a work grid of about two thirds of a lattice step. Each iteration:
//!
//! 1. **Forces, per voxel.** The image's demons force, with the symmetric
//!    (ESM) gradient `J = (grad F + grad Mw) / 2`,
//!    `d = (F - Mw) J / (|J|^2 + (F - Mw)^2 / K)`, `K` the voxel's squared
//!    spacing (so no step is longer than half a voxel), where the image
//!    drives: where both scans have tissue (the residual's region) and not
//!    inside an organ whose content changes; it counts by the strength of
//!    the edge, `|J|^2 / (|J|^2 + g^2)` ([`EDGE_HU_PER_MM`]), since a force
//!    of zero in uniform tissue is no evidence that the tissue stayed. And per **organ** contoured on
//!    both states (the structure-guided residual), the same on their signed
//!    distance maps ([`crate::registration::shape`]'s), the fixed organ's
//!    against the moving organ pulled back through the bones and `phi`,
//!    `d = (D_F - D_M) J / |J|^2` (a distance map has a unit gradient, so
//!    this is the step to the other surface), within 12 mm of either
//!    surface, capped at half a lattice step - and inside the start organ
//!    the whole organ's step, from the mean of where `phi` takes its voxels
//!    to the centroid of the end organ (an organ moves as a whole: a
//!    distance map pulls normal to the surface, so an organ sliding along
//!    its long axis would be drawn by its two ends alone), weighted by the organ's
//!    reliability. The **outline** (the EXTERNAL structure) is one more such
//!    term, with its own weight.
//! 2. **Onto the lattice**, each node gathering the weighted forces of the
//!    voxels about it (trilinear hat weights), then the *fluid* smoothing
//!    (coarse to fine: three times its width at the start, its own width
//!    from two thirds of the iterations on, so a shift of centimetres is
//!    first taken by a wide field that need not fold)
//!    as a normalised convolution whose denominator never falls below what
//!    a node surrounded by forces of weight one would hold: an update is the
//!    local mean of the forces where there are forces, and fades with their
//!    support where there are few, rather than spreading one organ's pull
//!    over the whole patient.
//! 3. **In the log domain**: `u <- u + update` (the first-order
//!    Baker-Campbell-Hausdorff composition `exp(u) o exp(d)`), then the
//!    *diffusion* smoothing of `u`. Each update is faded by the share of
//!    the residual's region about its node (two lattice steps), and the
//!    field that acts is `u` read with the bones' nodes (grown by a node, so
//!    every cell a bone's voxel lies in keeps still and the bone stays
//!    rigid) at zero, free two nodes beyond - a mask applied when the field is read, never
//!    compounded into `u`, so a node beside a bone or near the region's
//!    edge is not worn down iteration by iteration.
//! 4. **The local fold guard.** The flow `exp(u)` is computed on the
//!    lattice and the bones' blend composed after it (the path's end, and
//!    half way);
//!    where a node's Jacobian falls under the floor, or rises past its
//!    inverse (a swelling as hard to invert as a squeeze), and further than
//!    the blend's own there - a fold of the bones' blend alone is not the
//!    residual's to mend - the velocity about it (a Gaussian of one node)
//!    is halved, and again, until none does: the rest of the field keeps
//!    all of itself.
//!
//! **Sliding** (an option): the voxels inside the viscera (the union of the
//! organs that are in the abdominal or thoracic cavity, closed by a
//! centimetre) and those outside them feed two velocity fields of their own,
//! each smoothed on its own, mixed node by node by the visceral share blurred
//! over half a node - so the viscera can slide along the body wall instead
//! of dragging it (the log-Euclidean mix the bodies' blend uses).
//!
//! Everything is per voxel or per node with sequential sums in fixed order
//! (gathers, separable convolutions along lines); nothing a rayon
//! reduction decides, so a run reproduces itself on any thread count.

use anyhow::{bail, Result};
use rayon::prelude::*;

use super::svf::{Field, Lattice, Svf};
use crate::geometry::Vec3;
use crate::progress::{self, Progress, ProgressSink};
use crate::propagate::BoxedMask;
use crate::registration::shape::{DistMap, DISTANCE_REACH_MM};
use crate::volume::{Grid, Volume};

/// Image values are read clamped to this range, HU: bone (rigid anyway)
/// and metal do not outweigh the soft tissue's edges.
const I_LO: f32 = -1000.0;
const I_HI: f32 = 600.0;

/// The image's force counts by the strength of the edge it reads: half at
/// this gradient, HU per mm (CT noise on the work grid is a few, a fat to
/// muscle edge tens).
pub const EDGE_HU_PER_MM: f64 = 5.0;

/// An organ's force acts within this distance of either surface, mm.
pub const ORGAN_BAND_MM: f64 = 12.0;

/// How many times the fold guard halves the velocity about a node.
const GUARD_ROUNDS: usize = 12;

/// The residual's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct VelocityParams {
    /// Demons iterations.
    pub iterations: usize,
    /// Weight of the image's force (0: the organs and the outline alone).
    pub image_weight: f64,
    /// Weight of each organ's force, times its reliability (0: the organs
    /// only follow).
    pub organ_weight: f64,
    /// Weight of the outline's force (0: off).
    pub outline_weight: f64,
    /// Sigma of the update's smoothing (the fluid regulariser), lattice
    /// steps.
    pub fluid_steps: f64,
    /// Sigma of the velocity's smoothing each iteration (the diffusion
    /// regulariser), lattice steps.
    pub diffusion_steps: f64,
    /// Two fields, viscera and body wall, mixed across a thin layer.
    pub sliding: bool,
    /// The flow keeps its Jacobian at least this.
    pub min_jacobian: f64,
}

impl Default for VelocityParams {
    fn default() -> Self {
        VelocityParams {
            iterations: 80,
            image_weight: 1.0,
            organ_weight: 1.0,
            outline_weight: 0.0,
            fluid_steps: 1.5,
            diffusion_steps: 1.0,
            sliding: false,
            min_jacobian: super::fit::MIN_RESIDUAL_JACOBIAN,
        }
    }
}

/// One structure contoured on both states, as the residual uses it.
#[derive(Clone)]
pub struct Organ {
    pub name: String,
    /// On the segment's grid, at the start state.
    pub fixed: BoxedMask,
    /// On the same grid, at the end state (anchor frame).
    pub moving: BoxedMask,
    /// How much its surfaces pull (0: it follows and does not drive).
    pub weight: f64,
    /// Its content changes between scans (a bladder, gas in the bowel):
    /// the image does not drive inside it.
    pub content: bool,
    /// It lies in the abdominal or thoracic cavity (for sliding).
    pub visceral: bool,
}

/// What [`fit`] works on.
pub struct Inputs<'a> {
    /// The segment's grid (the analysis grid in the anchor frame).
    pub grid: &'a Grid,
    /// The start image and the end image, both on `grid`.
    pub fixed: &'a Volume,
    pub moving: &'a Volume,
    /// The bones' blend, start to end: `exp(v)`.
    pub blend: &'a Field,
    /// The same half way, `exp(v / 2)`: the fold guard checks the path
    /// there too.
    pub blend_half: Option<&'a Field>,
    /// Where both scans have tissue, on `grid` (`None`: everywhere).
    pub region: Option<&'a [u8]>,
    pub organs: &'a [Organ],
    /// The outline (EXTERNAL) as an organ, if the states have one.
    pub outline: Option<&'a Organ>,
    /// Per lattice node: 1 holds it still (a bone), 0 leaves it free.
    pub still: &'a [f32],
    /// Per lattice node: the share of the residual's region about it.
    pub keep: Option<&'a [f64]>,
}

/// What [`fit`] reports besides the field.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub iterations: usize,
    /// RMS of `F - Mw` where the image drives, HU (clamped values).
    pub image_rms: Option<(f64, f64)>,
    /// Mean distance from the start organs' surfaces to the moved end
    /// organs', mm, over the organs that drive.
    pub organ_mm: Option<(f64, f64)>,
    pub organs_driving: usize,
    /// Nodes the fold guard held back, and the smallest Jacobian left.
    pub held_nodes: usize,
    pub min_jacobian: f64,
    /// With sliding: the share of the lattice's nodes in the viscera.
    pub visceral_share: Option<f64>,
}

impl Report {
    /// `image 85 -> 52 HU, organs (12) 6.1 -> 1.4 mm, 30 iterations, 4 nodes held`.
    pub fn line(&self) -> String {
        let mut parts = Vec::new();
        if let Some((a, b)) = self.image_rms {
            parts.push(format!("image RMS {a:.0} -> {b:.0} HU"));
        }
        if let Some((a, b)) = self.organ_mm {
            parts.push(format!(
                "organs ({}) {a:.1} -> {b:.1} mm",
                self.organs_driving
            ));
        }
        parts.push(format!("{} iterations", self.iterations));
        if self.held_nodes > 0 {
            parts.push(format!(
                "held back at {} node(s) so it does not fold",
                self.held_nodes
            ));
        }
        if let Some(s) = self.visceral_share {
            parts.push(format!(
                "sliding, viscera {:.0} % of the lattice",
                100.0 * s
            ));
        }
        parts.join(", ")
    }
}

// ---------------------------------------------------------------------------
// The work grid and what lives on it
// ---------------------------------------------------------------------------

/// A scalar field on a grid, with its gradient by central differences
/// (one-sided at the faces) in patient axes.
fn gradient(v: &[f32], g: &Grid) -> Vec<Vec3> {
    let [nx, ny, _] = g.dims;
    let axes = [g.row_dir, g.col_dir, g.normal];
    let mut out = vec![Vec3::ZERO; v.len()];
    out.par_chunks_mut((nx * ny).max(1))
        .enumerate()
        .for_each(|(k, plane)| {
            for j in 0..ny {
                for i in 0..nx {
                    let ijk = [i, j, k];
                    let mut gr = Vec3::ZERO;
                    for a in 0..3 {
                        let n = g.dims[a];
                        if n < 2 {
                            continue;
                        }
                        let mut lo = ijk;
                        let mut hi = ijk;
                        if ijk[a] > 0 {
                            lo[a] -= 1;
                        }
                        if ijk[a] + 1 < n {
                            hi[a] += 1;
                        }
                        let at = |q: [usize; 3]| v[(q[2] * ny + q[1]) * nx + q[0]] as f64;
                        let steps = (hi[a] - lo[a]) as f64 * g.spacing[a];
                        gr = gr + axes[a] * ((at(hi) - at(lo)) / steps);
                    }
                    plane[j * nx + i] = gr;
                }
            }
        });
    out
}

/// A boxed mask of `grid` read at the work grid's voxels (nearest voxel).
fn mask_on(m: &BoxedMask, grid: &Grid, work: &Grid) -> Vec<u8> {
    let [nx, ny, nz] = work.dims;
    (0..nx * ny * nz)
        .into_par_iter()
        .map(|n| {
            let p = work.voxel_to_patient(
                (n % nx) as f64,
                ((n / nx) % ny) as f64,
                (n / (nx * ny)) as f64,
            );
            u8::from(at_nearest(grid, p).is_some_and(|[i, j, k]| m.get(i, j, k)))
        })
        .collect()
}

/// The voxel of `grid` nearest `p`, if it is inside.
#[inline]
fn at_nearest(grid: &Grid, p: Vec3) -> Option<[usize; 3]> {
    let v = grid.patient_to_voxel(p);
    let mut out = [0usize; 3];
    for a in 0..3 {
        let r = v[a].round();
        if r < 0.0 || r as usize >= grid.dims[a] {
            return None;
        }
        out[a] = r as usize;
    }
    Some(out)
}

/// A byte mask of `grid` read at the work grid's voxels.
fn bytes_on(m: &[u8], grid: &Grid, work: &Grid) -> Vec<u8> {
    let [nx, ny, nz] = work.dims;
    let [gx, gy, _] = grid.dims;
    (0..nx * ny * nz)
        .into_par_iter()
        .map(|n| {
            let p = work.voxel_to_patient(
                (n % nx) as f64,
                ((n / nx) % ny) as f64,
                (n / (nx * ny)) as f64,
            );
            u8::from(at_nearest(grid, p).is_some_and(|[i, j, k]| m[(k * gy + j) * gx + i] != 0))
        })
        .collect()
}

/// An image's value at `p`, clamped to the range the forces read.
#[inline]
fn value(vol: &Volume, p: Vec3) -> f32 {
    super::apply::sample(vol, p)
        .map(|raw| (vol.rescale.value(raw as f64) as f32).clamp(I_LO, I_HI))
        .unwrap_or(I_LO)
}

/// One slice of an organ's box in the first pass: per voxel (its index in
/// the slice) its own force, or `None` inside the organ (the whole organ's
/// step); and the sum and count of the surface distances for the report.
type SliceForces = (Vec<(usize, Option<Vec3>)>, f64, usize);

/// One organ's two distance maps and the work voxels its force can reach.
struct OrganMaps {
    fixed: DistMap,
    moving: DistMap,
    lo: [usize; 3],
    hi: [usize; 3],
    weight: f64,
    /// Counted in the report's organ distances (the outline is not).
    counted: bool,
    /// The start organ's voxels, and the centroid of the end organ pulled
    /// back through the bones: the organ moves as a whole by the
    /// difference between that and where `phi` takes its voxels (empty for
    /// the outline, which is no whole).
    points: Vec<Vec3>,
    target: Vec3,
}

fn organ_maps(
    o: &Organ,
    weight: f64,
    grid: &Grid,
    work: &Grid,
    blend: &Field,
) -> Option<OrganMaps> {
    let f = mask_on(&o.fixed, grid, work);
    // The end organ pulled back through the bones: what `phi` then moves.
    let [nx, ny, nz] = work.dims;
    let m: Vec<u8> = (0..nx * ny * nz)
        .into_par_iter()
        .map(|n| {
            let p = work.voxel_to_patient(
                (n % nx) as f64,
                ((n / nx) % ny) as f64,
                (n / (nx * ny)) as f64,
            );
            u8::from(at_nearest(grid, blend.map(p)).is_some_and(|[i, j, k]| o.moving.get(i, j, k)))
        })
        .collect();
    let fixed = DistMap::of(&f, work, DISTANCE_REACH_MM)?;
    let moving = DistMap::of(&m, work, DISTANCE_REACH_MM)?;
    // Both surfaces and a band about them.
    let (flo, fhi) = crate::morphology::mask_bbox(&f, work.dims)?;
    let (mlo, mhi) = crate::morphology::mask_bbox(&m, work.dims)?;
    let mut lo = [0usize; 3];
    let mut hi = [0usize; 3];
    for a in 0..3 {
        let r = (ORGAN_BAND_MM / work.spacing[a]).ceil() as usize + 1;
        lo[a] = flo[a].min(mlo[a]).saturating_sub(r);
        hi[a] = (fhi[a].max(mhi[a]) + r).min(work.dims[a] - 1);
    }
    let at = |n: usize| {
        work.voxel_to_patient(
            (n % nx) as f64,
            ((n / nx) % ny) as f64,
            (n / (nx * ny)) as f64,
        )
    };
    let points: Vec<Vec3> = (0..f.len()).filter(|&n| f[n] != 0).map(at).collect();
    let inside: Vec<Vec3> = (0..m.len()).filter(|&n| m[n] != 0).map(at).collect();
    let target = inside.iter().fold(Vec3::ZERO, |a, &b| a + b) * (1.0 / inside.len().max(1) as f64);
    Some(OrganMaps {
        fixed,
        moving,
        lo,
        hi,
        weight,
        counted: true,
        points,
        target,
    })
}

// ---------------------------------------------------------------------------
// The lattice: gathering, smoothing
// ---------------------------------------------------------------------------

/// A separable Gaussian of `sigma` nodes over a scalar field on the
/// lattice, edges clamped; each output a sum in kernel order.
fn gauss(v: &[f64], dims: [usize; 3], sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 {
        return v.to_vec();
    }
    let r = (3.0 * sigma).ceil() as isize;
    let kernel: Vec<f64> = {
        let k: Vec<f64> = (-r..=r)
            .map(|d| (-(d * d) as f64 / (2.0 * sigma * sigma)).exp())
            .collect();
        let s: f64 = k.iter().sum();
        k.into_iter().map(|x| x / s).collect()
    };
    let mut cur = v.to_vec();
    let [nx, ny, _] = dims;
    for axis in 0..3 {
        let n = dims[axis];
        if n < 2 {
            continue;
        }
        let stride = [1, nx, nx * ny][axis];
        let src = cur.clone();
        cur.par_iter_mut().enumerate().for_each(|(idx, out)| {
            let pos = [idx % nx, (idx / nx) % ny, idx / (nx * ny)][axis] as isize;
            let base = idx as isize - pos * stride as isize;
            let mut acc = 0.0;
            for (t, w) in kernel.iter().enumerate() {
                let q = (pos + t as isize - r).clamp(0, n as isize - 1);
                acc += w * src[(base + q * stride as isize) as usize];
            }
            *out = acc;
        });
    }
    cur
}

/// [`gauss`] of a vector field, component by component.
fn gauss3(v: &[Vec3], dims: [usize; 3], sigma: f64) -> Vec<Vec3> {
    if sigma <= 0.0 {
        return v.to_vec();
    }
    let c: [Vec<f64>; 3] = std::array::from_fn(|a| {
        let s: Vec<f64> = v.iter().map(|x| [x.x, x.y, x.z][a]).collect();
        gauss(&s, dims, sigma)
    });
    (0..v.len())
        .map(|n| Vec3::new(c[0][n], c[1][n], c[2][n]))
        .collect()
}

/// Per node, the hat-weighted sums of the work voxels' weights and
/// weighted forces about it.
fn gather(lattice: &Lattice, work: &Grid, w: &[f32], d: &[Vec3]) -> (Vec<f64>, Vec<Vec3>) {
    let [nx, ny, _] = work.dims;
    let h = lattice.spacing;
    (0..lattice.len())
        .into_par_iter()
        .map(|n| {
            let c = work.patient_to_voxel(lattice.node(n));
            // The voxels within a lattice step along each axis.
            let mut lo = [0usize; 3];
            let mut hi = [0usize; 3];
            for a in 0..3 {
                let r = h[a] / work.spacing[a];
                let l = (c[a] - r).ceil().max(0.0);
                let u = (c[a] + r).floor().min(work.dims[a] as f64 - 1.0);
                if u < l {
                    return (0.0, Vec3::ZERO);
                }
                lo[a] = l as usize;
                hi[a] = u as usize;
            }
            let hat = |a: usize, q: usize| {
                (1.0 - ((q as f64 - c[a]) * work.spacing[a]).abs() / h[a]).max(0.0)
            };
            let (mut sw, mut sd) = (0.0f64, Vec3::ZERO);
            for k in lo[2]..=hi[2] {
                let tk = hat(2, k);
                for j in lo[1]..=hi[1] {
                    let tj = tk * hat(1, j);
                    for i in lo[0]..=hi[0] {
                        let x = (k * ny + j) * nx + i;
                        let wx = w[x] as f64;
                        let t = tj * hat(0, i);
                        if wx == 0.0 || t == 0.0 {
                            continue;
                        }
                        sw += t * wx;
                        sd = sd + d[x] * (t * wx);
                    }
                }
            }
            (sw, sd)
        })
        .unzip()
}

/// The fluid step: the forces' local weighted mean, faded where their
/// support is less than a node surrounded by forces of weight one holds.
fn update(sw: &[f64], sd: &[Vec3], dims: [usize; 3], sigma: f64, full: f64, cap: f64) -> Vec<Vec3> {
    let bw = gauss(sw, dims, sigma);
    let bd = gauss3(sd, dims, sigma);
    bd.iter()
        .zip(&bw)
        .map(|(d, &w)| {
            let u = *d * (1.0 / w.max(full));
            let l = u.length();
            if l > cap {
                u * (cap / l)
            } else {
                u
            }
        })
        .collect()
}

/// The two fields of sliding, or one, as accumulated, and the constraint
/// every node's velocity is read through.
struct Velocity {
    parts: Vec<Vec<Vec3>>,
    /// Per node, the first part's share (sliding only).
    share: Option<Vec<f64>>,
    /// Per node, the share of its velocity that acts: 0 on the bones, the
    /// residual's region about it. Applied when the field is read, never
    /// compounded into the accumulated velocity.
    weight: Vec<f64>,
}

impl Velocity {
    fn combined(&self) -> Vec<Vec3> {
        let w = &self.weight;
        match &self.share {
            None => self.parts[0].iter().zip(w).map(|(a, &k)| *a * k).collect(),
            Some(s) => self.parts[0]
                .iter()
                .zip(&self.parts[1])
                .zip(s)
                .zip(w)
                .map(|(((a, b), &f), &k)| (*a * f + *b * (1.0 - f)) * k)
                .collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// The fit
// ---------------------------------------------------------------------------

/// Fit the residual velocity (see the module doc).
pub fn fit(
    inp: &Inputs,
    lattice: &Lattice,
    prm: &VelocityParams,
    p: &Progress,
) -> Result<(Svf, Report)> {
    let grid = inp.grid;
    if inp.still.len() != lattice.len() || inp.keep.is_some_and(|k| k.len() != lattice.len()) {
        bail!("the residual's node weights are not on the lattice");
    }
    let h = lattice.min_spacing();
    let work = super::coarsen(grid, h * 2.0 / 3.0);
    let [wx, wy, wz] = work.dims;
    let nw = wx * wy * wz;
    let point = |n: usize| {
        work.voxel_to_patient(
            (n % wx) as f64,
            ((n / wx) % wy) as f64,
            (n / (wx * wy)) as f64,
        )
    };

    // ---- what the image compares ----
    let fixed: Vec<f32> = (0..nw)
        .into_par_iter()
        .map(|n| value(inp.fixed, point(n)))
        .collect();
    let grad_f = gradient(&fixed, &work);
    let region: Vec<u8> = match inp.region {
        Some(r) => bytes_on(r, grid, &work),
        None => vec![1; nw],
    };
    // The image drives where both scans see and no organ's content changes.
    let mut quiet = vec![0u8; nw];
    let mut visceral = vec![0u8; nw];
    for o in inp.organs {
        if !o.content && !(prm.sliding && o.visceral) {
            continue;
        }
        let m = mask_on(&o.fixed, grid, &work);
        if o.content {
            quiet.par_iter_mut().zip(&m).for_each(|(q, &v)| *q |= v);
        }
        if prm.sliding && o.visceral {
            visceral.par_iter_mut().zip(&m).for_each(|(q, &v)| *q |= v);
        }
    }
    let quiet = crate::morphology::dilate_mm(
        &quiet,
        work.dims,
        work.spacing,
        work.spacing[0].max(work.spacing[1]),
    );
    let image_w: Vec<f32> = (0..nw)
        .map(|n| {
            if region[n] != 0 && quiet[n] == 0 {
                prm.image_weight as f32
            } else {
                0.0
            }
        })
        .collect();
    let k_norm = work.spacing.iter().map(|s| s * s).fold(0.0, f64::max);

    // ---- the organs ----
    let mut organs: Vec<OrganMaps> = Vec::new();
    if prm.organ_weight > 0.0 {
        for o in inp.organs.iter().filter(|o| o.weight > 0.0) {
            if p.cancelled() {
                bail!("posture model {}", progress::CANCELLED);
            }
            if let Some(m) = organ_maps(o, o.weight * prm.organ_weight, grid, &work, inp.blend) {
                organs.push(m);
            }
        }
    }
    let organs_driving = organs.len();
    if prm.outline_weight > 0.0 {
        if let Some(o) = inp.outline {
            if let Some(m) = organ_maps(o, prm.outline_weight, grid, &work, inp.blend) {
                organs.push(OrganMaps {
                    counted: false,
                    ..m
                });
            }
        }
    }

    // ---- sliding: which voxels feed which field ----
    let (visc_share, part_of): (Option<Vec<f64>>, Vec<u8>) = if prm.sliding {
        let closed = crate::morphology::close_mm(&visceral, work.dims, work.spacing, 10.0);
        let mut filled = closed;
        crate::morphology::fill_holes_3d(&mut filled, work.dims);
        // The share per node: the visceral voxels' hat-weighted mean.
        let ones: Vec<f32> = vec![1.0; nw];
        let zeros = vec![Vec3::ZERO; nw];
        let fv: Vec<f32> = filled.iter().map(|&v| f32::from(v.min(1))).collect();
        let (all, _) = gather(lattice, &work, &ones, &zeros);
        let (vis, _) = gather(lattice, &work, &fv, &zeros);
        let raw: Vec<f64> = vis
            .iter()
            .zip(&all)
            .map(|(v, a)| if *a > 0.0 { v / a } else { 0.0 })
            .collect();
        // A thin layer: half a node.
        let s = gauss(&raw, lattice.dims, 0.5);
        (Some(s), filled)
    } else {
        (None, vec![0u8; nw])
    };
    let n_parts = if prm.sliding { 2 } else { 1 };
    let mut vel = Velocity {
        parts: vec![vec![Vec3::ZERO; lattice.len()]; n_parts],
        share: visc_share,
        weight: inp
            .still
            .iter()
            .map(|&s| (1.0 - s as f64).clamp(0.0, 1.0))
            .collect(),
    };

    // A node surrounded by forces of weight one gathers this much weight.
    let full: f64 = (0..3)
        .map(|a| lattice.spacing[a] / work.spacing[a])
        .product();
    let cap = 0.5 * h;

    let mut report = Report {
        organs_driving,
        min_jacobian: 1.0,
        visceral_share: vel
            .share
            .as_ref()
            .map(|s| s.iter().filter(|&&x| x >= 0.5).count() as f64 / s.len().max(1) as f64),
        ..Report::default()
    };
    let mut held = vec![false; lattice.len()];
    let blend_j = inp.blend.jacobians();
    let half_j = inp.blend_half.map(Field::jacobians);
    let mut blends: Vec<(f64, &Field, &[f64])> = vec![(1.0, inp.blend, &blend_j)];
    if let (Some(h), Some(jh)) = (inp.blend_half, half_j.as_deref()) {
        blends.push((0.5, h, jh));
    }
    let mut phi = Field::zero(lattice);
    let mut first_stats: Option<(Option<f64>, Option<f64>)> = None;
    let mut last_stats = (None, None);
    for it in 0..prm.iterations.max(1) {
        if p.cancelled() {
            bail!("posture model {}", progress::CANCELLED);
        }
        p.report(
            it as f32 / prm.iterations.max(1) as f32,
            &format!("Residual velocity: iteration {}", it + 1),
        );
        // Coarse to fine: the update smoothed three times wider at the
        // start, down to its own width two thirds of the way, so a large
        // shift is taken by a wide, gentle field first.
        let fluid =
            prm.fluid_steps * (3.0 - 3.0 * it as f64 / prm.iterations.max(1) as f64).max(1.0);
        // ---- the forces ----
        let warped: Vec<f32> = (0..nw)
            .into_par_iter()
            .map(|n| {
                if prm.image_weight <= 0.0 {
                    return I_LO;
                }
                value(inp.moving, inp.blend.map(phi.map(point(n))))
            })
            .collect();
        let grad_m = gradient(&warped, &work);
        let mut fw = vec![0f32; nw];
        let mut fd = vec![Vec3::ZERO; nw];
        // The image: per slice, its squared differences kept per slice and
        // added in slice order.
        let sq: Vec<(f64, usize)> = fw
            .par_chunks_mut(wx * wy)
            .zip(fd.par_chunks_mut(wx * wy))
            .enumerate()
            .map(|(k, (w_sl, d_sl))| {
                let (mut s, mut c) = (0.0f64, 0usize);
                for o in 0..wx * wy {
                    let n = k * wx * wy + o;
                    let wi = image_w[n];
                    if wi == 0.0 || prm.image_weight <= 0.0 {
                        continue;
                    }
                    let diff = (fixed[n] - warped[n]) as f64;
                    s += diff * diff;
                    c += 1;
                    let j = (grad_f[n] + grad_m[n]) * 0.5;
                    let j2 = j.dot(j);
                    let den = j2 + diff * diff / k_norm;
                    if den <= 1e-12 {
                        continue;
                    }
                    // Only an edge says where tissue went: a force of zero
                    // in uniform tissue is no evidence that it stayed, and
                    // must not outvote an organ's pull in the mean.
                    w_sl[o] = wi * (j2 / (j2 + EDGE_HU_PER_MM * EDGE_HU_PER_MM)) as f32;
                    d_sl[o] = j * (diff / den);
                }
                (s, c)
            })
            .collect();
        let (s, c) = sq.iter().fold((0.0, 0usize), |a, b| (a.0 + b.0, a.1 + b.1));
        let image_rms = (c > 0).then(|| (s / c as f64).sqrt());
        // The organs, one after the other; each voxel's sums in organ order.
        let mut surf = (0.0f64, 0usize);
        // The organ's outer layer of voxels: a map to voxel centres reads
        // them a voxel deep.
        let layer = 1.01 * work.spacing.iter().cloned().fold(f64::INFINITY, f64::min);
        for om in &organs {
            let (lo, hi) = (om.lo, om.hi);
            // Pass 1, reading: each voxel's own force within the band of
            // either surface; the inside of the organ is marked, and takes
            // the whole organ's step (an organ moves as a whole: a distance
            // map's force is normal to the surface, so an organ that slides
            // along its long axis is pulled by its two ends alone, and deep
            // inside it points at whichever surface is nearest).
            let slices: Vec<SliceForces> = (lo[2]..=hi[2])
                .into_par_iter()
                .map(|k| {
                    let mut out = Vec::new();
                    let (mut s, mut c) = (0.0f64, 0usize);
                    for j in lo[1]..=hi[1] {
                        for i in lo[0]..=hi[0] {
                            let n = (k * wy + j) * wx + i;
                            if region[n] == 0 {
                                continue;
                            }
                            let x = point(n);
                            let (df, gf) = om.fixed.sample(x);
                            // (The outline is no whole: inside it, its
                            // band as outside.)
                            if df < -layer && !om.points.is_empty() {
                                out.push((j * wx + i, None));
                                continue;
                            }
                            let (dm, gm) = om.moving.sample(phi.map(x));
                            if om.counted && df < 0.0 && -df <= layer {
                                s += dm.abs();
                                c += 1;
                            }
                            if df.abs() >= ORGAN_BAND_MM && dm.abs() >= ORGAN_BAND_MM {
                                continue;
                            }
                            let jj = (gf + gm) * 0.5;
                            let n2 = jj.dot(jj);
                            if n2 < 0.25 {
                                continue;
                            }
                            let mut d = jj * ((df - dm) / n2);
                            let l = d.length();
                            if l > cap {
                                d = d * (cap / l);
                            }
                            out.push((j * wx + i, Some(d)));
                        }
                    }
                    (out, s, c)
                })
                .collect();
            for (_, s, c) in &slices {
                surf.0 += s;
                surf.1 += c;
            }
            // The whole organ's step: from where `phi` has taken its
            // voxels (their mean, summed in order) to the end organ's
            // centroid.
            let inner = if om.points.is_empty() {
                None
            } else {
                let moved: Vec<Vec3> = om.points.par_iter().map(|&q| phi.map(q)).collect();
                let c = moved.iter().fold(Vec3::ZERO, |a, &b| a + b) * (1.0 / moved.len() as f64);
                let mut d = om.target - c;
                let l = d.length();
                if l > cap {
                    d = d * (cap / l);
                }
                Some(d)
            };
            // Pass 2, writing: where the image drives too, the two estimates
            // are averaged by their weights.
            let w = om.weight as f32;
            fw.par_chunks_mut(wx * wy)
                .zip(fd.par_chunks_mut(wx * wy))
                .enumerate()
                .filter(|(k, _)| *k >= lo[2] && *k <= hi[2])
                .for_each(|(k, (w_sl, d_sl))| {
                    for &(o, d) in &slices[k - lo[2]].0 {
                        let Some(d) = d.or(inner) else {
                            continue;
                        };
                        d_sl[o] = (d_sl[o] * w_sl[o] as f64 + d * om.weight)
                            * (1.0 / (w_sl[o] + w) as f64);
                        w_sl[o] += w;
                    }
                });
        }
        let organ_mm = (surf.1 > 0).then(|| surf.0 / surf.1 as f64);
        if first_stats.is_none() {
            first_stats = Some((image_rms, organ_mm));
        }
        last_stats = (image_rms, organ_mm);
        // The forces as weighted sums (the per-voxel value is a mean).
        let wd: Vec<Vec3> = fd
            .par_iter()
            .zip(&fw)
            .map(|(d, &w)| *d * w as f64)
            .collect();

        // ---- onto the lattice, into the velocity ----
        let mut biggest = 0.0f64;
        for (part, u) in vel.parts.iter_mut().enumerate() {
            let (w_p, d_p): (Vec<f32>, Vec<Vec3>) = if n_parts == 1 {
                (fw.clone(), wd.clone())
            } else {
                let want = u8::from(part == 0);
                (0..nw)
                    .map(|n| {
                        if part_of[n] == want {
                            (fw[n], wd[n])
                        } else {
                            (0.0, Vec3::ZERO)
                        }
                    })
                    .unzip()
            };
            let (sw, sd) = gather(lattice, &work, &w_p, &d_p);
            let mut up = update(&sw, &sd, lattice.dims, fluid, full, cap);
            // Each update faded outside the residual's region: what is
            // added there is what the region's edge pushes, no more.
            if let Some(k) = inp.keep {
                for (v, &k) in up.iter_mut().zip(k) {
                    *v = *v * k;
                }
            }
            biggest = up.iter().map(|v| v.length()).fold(biggest, f64::max);
            for (a, b) in u.iter_mut().zip(&up) {
                *a = *a + *b;
            }
            *u = gauss3(u, lattice.dims, prm.diffusion_steps);
        }

        // ---- the local fold guard ----
        let (field, nheld) = guard(&mut vel, lattice, prm.min_jacobian, &blends, &mut held);
        phi = field;
        report.held_nodes = nheld;
        report.iterations = it + 1;
        if biggest < 0.01 {
            break;
        }
    }
    report.min_jacobian = phi.jacobians().into_iter().fold(f64::INFINITY, f64::min);
    if let Some((a, b)) = first_stats {
        report.image_rms = a.zip(last_stats.0);
        report.organ_mm = b.zip(last_stats.1);
    }
    Ok((Svf::from_vectors(lattice, vel.combined()), report))
}

/// Hold the velocity back about every node whose flow would fold (Jacobian
/// under `floor`): a Gaussian of one node about each such node, the
/// velocity halved under it, until none does. Returns the flow and how many
/// nodes have been held so far.
fn guard(
    vel: &mut Velocity,
    lattice: &Lattice,
    floor: f64,
    blends: &[(f64, &Field, &[f64])],
    held: &mut [bool],
) -> (Field, usize) {
    // What the Gaussian leaves of one node at that node: an isolated node
    // that folds is halved, its neighbours by less.
    let one = {
        let mut d = vec![0.0; 7 * 7 * 7];
        d[(3 * 7 + 3) * 7 + 3] = 1.0;
        gauss(&d, [7, 7, 7], 1.0)[(3 * 7 + 3) * 7 + 3]
    };
    let mut phi = Svf::from_vectors(lattice, vel.combined()).exp(1.0);
    for _ in 0..GUARD_ROUNDS {
        // The path at each time given, the bones' blend after the residual:
        // a node folds when the two together go under the floor - unless
        // the blend alone already does and the residual makes it no worse.
        let mut bad = vec![0.0f64; lattice.len()];
        let mark = |bad: &mut [f64], j: &[f64], jb: Option<&[f64]>| {
            for (n, &x) in j.iter().enumerate() {
                let b = jb.map_or(1.0, |jb| jb[n]);
                // Squeezed under the floor, or swollen past its inverse:
                // either way more than the blend alone does.
                let squeezed = x < floor && x < b - 0.01;
                let swollen = x > 1.0 / floor && x > b + 0.5;
                if squeezed || swollen {
                    bad[n] = 1.0;
                }
            }
        };
        if blends.is_empty() {
            mark(&mut bad, &phi.jacobians(), None);
        }
        for &(t, b, jb) in blends {
            let at = if t == 1.0 {
                phi.clone()
            } else {
                Svf::from_vectors(lattice, vel.combined()).exp(t)
            };
            mark(&mut bad, &Field::compose(b, &at).jacobians(), Some(jb));
        }
        if bad.iter().all(|&b| b == 0.0) {
            break;
        }
        let spread = gauss(&bad, lattice.dims, 1.0);
        let hold: Vec<f64> = spread.iter().map(|&s| (s / one).clamp(0.0, 1.0)).collect();
        for (n, &h) in hold.iter().enumerate() {
            if h > 0.05 {
                held[n] = true;
            }
        }
        for part in vel.parts.iter_mut() {
            part.par_iter_mut()
                .zip(&hold)
                .for_each(|(v, &h)| *v = *v * (1.0 - 0.5 * h));
        }
        phi = Svf::from_vectors(lattice, vel.combined()).exp(1.0);
    }
    (phi, held.iter().filter(|&&h| h).count())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lattice(n: usize, h: f64) -> Lattice {
        Lattice {
            dims: [n, n, n],
            spacing: [h; 3],
            origin: Vec3::new(
                -(n as f64 - 1.0) * h * 0.5,
                -(n as f64 - 1.0) * h * 0.5,
                -(n as f64 - 1.0) * h * 0.5,
            ),
            axes: [
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ],
        }
    }

    #[test]
    fn the_lattice_gaussian_keeps_a_constant_and_its_mass() {
        let dims = [15, 13, 11];
        let c = vec![2.5; 15 * 13 * 11];
        assert!(gauss(&c, dims, 1.0)
            .iter()
            .all(|&x| (x - 2.5).abs() < 1e-12));
        // An impulse away from the edges keeps its mass and its peak.
        let mut d = vec![0.0; 15 * 13 * 11];
        let at = (5 * 13 + 6) * 15 + 7;
        d[at] = 1.0;
        let s = gauss(&d, dims, 0.7);
        let total: f64 = s.iter().sum();
        assert!((total - 1.0).abs() < 1e-9, "{total}");
        assert!(s[at] > s[at + 1] && s[at + 1] > s[at + 2]);
    }

    #[test]
    fn a_uniform_force_gathers_to_its_own_value() {
        let lat = lattice(9, 6.0);
        let g = lat.grid();
        let work = super::super::coarsen(
            &Grid {
                dims: [25, 25, 25],
                spacing: [2.0; 3],
                origin: Vec3::new(-24.0, -24.0, -24.0),
                ..g.clone()
            },
            4.0,
        );
        let nw = work.dims.iter().product();
        let w = vec![1.0f32; nw];
        let d = vec![Vec3::new(1.0, -2.0, 0.5); nw];
        let (sw, sd) = gather(&lat, &work, &w, &d);
        let full: f64 = (0..3).map(|a| lat.spacing[a] / work.spacing[a]).product();
        // A node well inside the work grid.
        let n = lat.index(4, 4, 4);
        assert!(
            (sw[n] - full).abs() / full < 0.2,
            "{} against {full}",
            sw[n]
        );
        let u = sd[n] * (1.0 / sw[n]);
        assert!((u - Vec3::new(1.0, -2.0, 0.5)).length() < 1e-9);
        let up = update(&sw, &sd, lat.dims, 1.0, full, 100.0);
        assert!(
            (up[n] - Vec3::new(1.0, -2.0, 0.5)).length() < 0.2,
            "{:?}",
            up[n]
        );
    }

    #[test]
    fn the_guard_holds_back_only_about_a_fold() {
        let lat = lattice(21, 5.0);
        // The bones' blend squeezes everything to 0.3 of its length along
        // x; a residual that squeezes further about one place would take the
        // path under the floor there, and only there is it held back.
        let blend = Field::from_map(&lat, |p| Vec3::new(0.3 * p.x, p.y, p.z));
        let jb = blend.jacobians();
        let x0 = Vec3::new(10.0, 0.0, 0.0);
        let u: Vec<Vec3> = (0..lat.len())
            .map(|n| {
                let p = lat.node(n);
                let r2 = (p - x0).dot(p - x0);
                Vec3::new(
                    -0.6 * (p.x - x0.x) * (-r2 / (2.0 * 12.0 * 12.0)).exp(),
                    0.0,
                    0.0,
                )
            })
            .collect();
        let before = u.clone();
        let mut vel = Velocity {
            parts: vec![u],
            share: None,
            weight: vec![1.0; lat.len()],
        };
        let mut held = vec![false; lat.len()];
        let (phi, n) = guard(&mut vel, &lat, 0.2, &[(1.0, &blend, &jb)], &mut held);
        let comp = Field::compose(&blend, &phi).jacobians();
        let inside = |m: usize| {
            let [i, j, k] = lat.ijk(m);
            (2..19).contains(&i) && (2..19).contains(&j) && (2..19).contains(&k)
        };
        let jmin = (0..lat.len())
            .filter(|&m| inside(m))
            .map(|m| comp[m])
            .fold(f64::INFINITY, f64::min);
        assert!(jmin >= 0.2 - 1e-9, "{jmin}");
        assert!(n > 0 && n < lat.len() / 4, "{n} held");
        // Far from it the velocity is all there.
        let far = lat.index(2, 10, 10);
        assert_eq!(vel.parts[0][far], before[far]);
    }
}
