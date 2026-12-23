//! From the motion of a surface's vertices to a displacement everywhere.
//!
//! The reference (MONAI-Physio, `process_transforms.py`) puts each vertex's
//! displacement into the voxel it lies in and spreads them by a normalised
//! convolution: `G(sum of displacements) / (G(count) + 0.001 max G(count))`
//! with a Gaussian of 10 mm. Near the surface that is the local average;
//! far from it (about 35 mm) the small constant wins and the field dies
//! away. Here the lattice is the image's axes at [`STEP_MM`] rather than the
//! image's voxels - the field varies over centimetres - and a vertex is
//! shared among its eight nodes; both change the result by hundredths of a
//! millimetre and make it independent of the scan's own resolution.
//!
//! **Which way.** A field here is read at a point of the image being made
//! and says where its value comes from: `source = p + d(p)`. So for a phase
//! in which the vertices are at `x + u`, `-u` is spread from `x + u`
//! ([`pull`]). For points of the source (contours, a centroid) `u` is
//! spread from `x` ([`push`]).
//!
//! **Sliding** ([`Slip`]). The Gaussian drags the chest wall, the ribs and
//! the spine along with the lung next to them. The reference's remedy
//! (`restrict_deformation_field_to_normal_falloff_outside_mask`) keeps of
//! the displacement at the lung's edge only the part along the surface
//! normal, the push, and fades it out over a distance of its own size; what
//! runs along the surface fades within two voxels, as at the pleura.

use rayon::prelude::*;

use crate::geometry::Vec3;
use crate::morphology;
use crate::registration::dvf::VectorField;
use crate::volume::Grid;

/// The reference's Gaussian.
pub const SIGMA_MM: f64 = 10.0;
/// Node spacing of the lattice a field is computed on.
pub const STEP_MM: f64 = 2.5;
/// Standard deviations the kernel reaches (scipy's `truncate`).
const REACH: f64 = 4.0;
/// Of the largest smoothed count: what is added to every one.
const FLOOR: f32 = 1e-3;

/// Spread `values` from `points`: the normalised Gaussian average, on a
/// lattice along `axes` that covers them and the kernel's reach.
pub fn spread(points: &[Vec3], values: &[Vec3], axes: [Vec3; 3], sigma: f64) -> VectorField {
    assert_eq!(points.len(), values.len());
    let step = STEP_MM.min(sigma / 2.0);
    let reach = (REACH * sigma / step).ceil();
    let along = |p: Vec3| -> [f64; 3] { std::array::from_fn(|a| p.dot(axes[a]) / step) };
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for &p in points {
        let u = along(p);
        for a in 0..3 {
            lo[a] = lo[a].min(u[a]);
            hi[a] = hi[a].max(u[a]);
        }
    }
    if points.is_empty() {
        (lo, hi) = ([0.0; 3], [0.0; 3]);
    }
    let first: [f64; 3] = std::array::from_fn(|a| lo[a].floor() - reach);
    let dims: [usize; 3] = std::array::from_fn(|a| (hi[a].floor() - first[a] + reach) as usize + 2);
    let mut sums = vec![[0f32; 4]; dims[0] * dims[1] * dims[2]];
    for (&p, v) in points.iter().zip(values) {
        let u = along(p);
        let i: [usize; 3] = std::array::from_fn(|a| (u[a] - first[a]) as usize);
        let f: [f64; 3] = std::array::from_fn(|a| u[a] - first[a] - i[a] as f64);
        for c in 0..8usize {
            let on = |a: usize| (c >> a) & 1;
            let w = (0..3).fold(1.0, |w, a| w * if on(a) == 1 { f[a] } else { 1.0 - f[a] }) as f32;
            let at = (i[0] + on(0)) + dims[0] * ((i[1] + on(1)) + dims[1] * (i[2] + on(2)));
            let s = &mut sums[at];
            s[0] += v.x as f32 * w;
            s[1] += v.y as f32 * w;
            s[2] += v.z as f32 * w;
            s[3] += w;
        }
    }
    gaussian(&mut sums, dims, sigma / step);
    let floor = sums.iter().fold(0f32, |m, s| m.max(s[3])) * FLOOR;
    let data: Vec<Vec3> = sums
        .par_iter()
        .map(|s| {
            let w = s[3] + floor;
            if w <= 0.0 {
                return Vec3::ZERO;
            }
            Vec3::new((s[0] / w) as f64, (s[1] / w) as f64, (s[2] / w) as f64)
        })
        .collect();
    field(
        dims,
        [step; 3],
        (0..3).fold(Vec3::ZERO, |o, a| o + axes[a] * (first[a] * step)),
        axes,
        data,
    )
}

fn field(
    dims: [usize; 3],
    spacing: [f64; 3],
    origin: Vec3,
    axes: [Vec3; 3],
    data: Vec<Vec3>,
) -> VectorField {
    let max_mag = data.iter().map(|v| v.length()).fold(0.0, f64::max);
    VectorField {
        dims,
        spacing,
        origin,
        axes,
        data,
        max_mag,
        region: None,
    }
}

/// Blur the lattice by a Gaussian of `sigma` nodes along each axis; nothing
/// comes in from outside.
fn gaussian(v: &mut Vec<[f32; 4]>, dims: [usize; 3], sigma: f64) {
    let r = (REACH * sigma).ceil() as usize;
    let mut kernel: Vec<f32> = (0..=2 * r)
        .map(|i| (-0.5 * ((i as f64 - r as f64) / sigma).powi(2)).exp() as f32)
        .collect();
    let total: f32 = kernel.iter().sum();
    kernel.iter_mut().for_each(|k| *k /= total);
    let [nx, ny, nz] = dims;
    let mut out = vec![[0f32; 4]; v.len()];
    // The taps of position `i` on an axis of `n`: kernel weights and places.
    let taps = |i: usize, n: usize| {
        let from = i.saturating_sub(r);
        (from..(i + r + 1).min(n)).map(move |j| (j + r - i, j))
    };
    let add = |o: &mut [f32; 4], s: &[f32; 4], w: f32| {
        for c in 0..4 {
            o[c] += s[c] * w;
        }
    };
    out.par_chunks_mut(nx)
        .zip(v.par_chunks(nx))
        .for_each(|(o, s)| {
            for (i, o) in o.iter_mut().enumerate() {
                for (t, j) in taps(i, nx) {
                    add(o, &s[j], kernel[t]);
                }
            }
        });
    v.par_iter_mut().for_each(|s| *s = [0.0; 4]);
    v.par_chunks_mut(nx * ny)
        .zip(out.par_chunks(nx * ny))
        .for_each(|(o, s)| {
            for (y, row) in o.chunks_exact_mut(nx).enumerate() {
                for (t, j) in taps(y, ny) {
                    for (o, s) in row.iter_mut().zip(&s[j * nx..(j + 1) * nx]) {
                        add(o, s, kernel[t]);
                    }
                }
            }
        });
    out.par_chunks_mut(nx * ny).enumerate().for_each(|(z, o)| {
        o.iter_mut().for_each(|s| *s = [0.0; 4]);
        for (t, j) in taps(z, nz) {
            for (o, s) in o.iter_mut().zip(&v[j * nx * ny..(j + 1) * nx * ny]) {
                add(o, s, kernel[t]);
            }
        }
    });
    *v = out;
}

/// An image's axes.
pub fn axes_of(grid: &Grid) -> [Vec3; 3] {
    [grid.row_dir, grid.col_dir, grid.normal]
}

/// Where the image of a phase takes its values from, for vertices at `at` in
/// the source that move by `motion`.
pub fn pull(at: &[Vec3], motion: &[Vec3], axes: [Vec3; 3]) -> VectorField {
    let there: Vec<Vec3> = at.iter().zip(motion).map(|(&x, &u)| x + u).collect();
    let back: Vec<Vec3> = motion.iter().map(|&u| u * -1.0).collect();
    spread(&there, &back, axes, SIGMA_MM)
}

/// Where points of the source go.
pub fn push(at: &[Vec3], motion: &[Vec3], axes: [Vec3; 3]) -> VectorField {
    spread(at, motion, axes, SIGMA_MM)
}

/// The treatment of what surrounds the lungs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slip {
    /// How far from the surface motion along it fades out, mm (at least two
    /// nodes).
    pub layer_mm: f64,
    /// The push fades over this many times its own size.
    pub fade: f64,
}

impl Default for Slip {
    fn default() -> Self {
        Slip {
            layer_mm: 2.0,
            fade: 2.0,
        }
    }
}

fn smoothstep(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Slip {
    /// `f` inside the lungs as it is and outside them the push of the
    /// nearest place on their edge, on a lattice fine enough for the layer.
    /// `inside(p)`: whether `p` is in the lungs of the image the field is
    /// read on (the phase's for [`pull`], the source's for [`push`]).
    pub fn apply(
        self,
        f: &VectorField,
        spacing: [f64; 3],
        inside: impl Fn(Vec3) -> bool + Sync,
    ) -> VectorField {
        let span = |a: usize| (f.dims[a] - 1) as f64 * f.spacing[a];
        let dims: [usize; 3] = std::array::from_fn(|a| (span(a) / spacing[a]).floor() as usize + 1);
        let place = |i: usize, j: usize, k: usize| {
            f.origin
                + f.axes[0] * (i as f64 * spacing[0])
                + f.axes[1] * (j as f64 * spacing[1])
                + f.axes[2] * (k as f64 * spacing[2])
        };
        let (nx, ny) = (dims[0], dims[1]);
        let at = |v: usize| (v % nx, v / nx % ny, v / (nx * ny));
        let n = nx * ny * dims[2];
        let mask: Vec<u8> = (0..n)
            .into_par_iter()
            .map(|v| {
                let (i, j, k) = at(v);
                inside(place(i, j, k)) as u8
            })
            .collect();
        // Millimetres outside the lungs, negative inside, a voxel's blur off
        // the staircase; its gradient is the surface's normal.
        let reach = self
            .layer_mm
            .max(2.0 * spacing.iter().fold(0.0, |m: f64, &s| m.max(s)))
            + self.fade * f.max_mag;
        let distance = crate::registration::shape::signed_distance(&mask, dims, spacing, 1e4);
        let smooth =
            morphology::blur_mm(&distance, dims, spacing, spacing.iter().sum::<f64>() / 3.0);
        let slope = |v: usize| -> [f64; 3] {
            let (i, j, k) = at(v);
            let step = [1, nx, nx * ny];
            std::array::from_fn(|a| {
                let c = [i, j, k][a];
                let up = if c + 1 < dims[a] { v + step[a] } else { v };
                let down = if c > 0 { v - step[a] } else { v };
                let d = ((up - down) / step[a]) as f64 * spacing[a];
                if d > 0.0 {
                    (smooth[up] - smooth[down]) as f64 / d
                } else {
                    0.0
                }
            })
        };
        let data: Vec<Vec3> = (0..n)
            .into_par_iter()
            .map(|v| {
                let (i, j, k) = at(v);
                let p = place(i, j, k);
                let d = distance[v] as f64;
                if mask[v] != 0 {
                    return f.sample_patient(p);
                }
                if d > reach {
                    return Vec3::ZERO;
                }
                // Down the slope to the edge: the nearest place on it.
                let g = slope(v);
                let len = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
                if len < 1e-6 {
                    return Vec3::ZERO;
                }
                let normal = (0..3).fold(Vec3::ZERO, |s, a| s + f.axes[a] * (g[a] / len));
                let edge = f.sample_patient(p + normal * -d);
                let push = normal * edge.dot(normal);
                let along = edge - push;
                // The step that crosses one node along the normal.
                let across = (0..3)
                    .map(|a| (g[a] / len / spacing[a]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let layer = self.layer_mm.max(2.0 / across);
                let fade = (self.fade * push.length())
                    .max(spacing.iter().fold(f64::INFINITY, |m, &s| m.min(s)));
                (push + along * (1.0 - smoothstep(d / layer)))
                    * (1.0 - smoothstep((d - layer).max(0.0) / fade))
            })
            .collect();
        field(dims, spacing, f.origin, f.axes, data)
    }
}

/// The share of nodes near the surface where the map `p + d(p)` folds
/// (Jacobian determinant at or below zero), and the smallest determinant.
pub fn folding(f: &VectorField) -> (usize, f64) {
    let [nx, ny, nz] = f.dims;
    if nx < 2 || ny < 2 || nz < 2 {
        return (0, 1.0);
    }
    (0..nz - 1)
        .into_par_iter()
        .map(|k| {
            let (mut folded, mut least) = (0usize, 1f64);
            for j in 0..ny - 1 {
                for i in 0..nx - 1 {
                    let o = f.at(i, j, k);
                    let d = [f.at(i + 1, j, k), f.at(i, j + 1, k), f.at(i, j, k + 1)];
                    // The derivative along each axis, in the axes' frame.
                    let m: [[f64; 3]; 3] = std::array::from_fn(|a| {
                        std::array::from_fn(|b| {
                            (d[a] - o).dot(f.axes[b]) / f.spacing[a] + (a == b) as u8 as f64
                        })
                    });
                    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
                    folded += (det <= 0.0) as usize;
                    least = least.min(det);
                }
            }
            (folded, least)
        })
        .reduce(|| (0, 1.0), |a, b| (a.0 + b.0, a.1.min(b.1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const AXES: [Vec3; 3] = [
        Vec3 {
            x: 1.0,
            y: 0.0,
            z: 0.0,
        },
        Vec3 {
            x: 0.0,
            y: 1.0,
            z: 0.0,
        },
        Vec3 {
            x: 0.0,
            y: 0.0,
            z: 1.0,
        },
    ];

    /// The kernel written out: every node against every point.
    #[test]
    fn a_spread_is_the_weighted_average() {
        let points = [
            Vec3::new(3.0, -8.0, 100.0),
            Vec3::new(20.0, 5.0, 92.0),
            Vec3::new(-14.0, 9.0, 121.0),
        ];
        let values = [
            Vec3::new(1.0, 0.0, -10.0),
            Vec3::new(0.0, 2.0, 4.0),
            Vec3::new(-3.0, 0.0, 0.0),
        ];
        let f = spread(&points, &values, AXES, SIGMA_MM);
        let g = |d: f64| (-0.5 * (d / SIGMA_MM).powi(2)).exp();
        // The largest smoothed count, near one of the points.
        let count = |p: Vec3| points.iter().map(|&q| g((p - q).length())).sum::<f64>();
        let mut top = 0f64;
        for i in -40..40 {
            for j in -40..40 {
                for k in 60..150 {
                    top = top.max(count(Vec3::new(i as f64, j as f64, k as f64)));
                }
            }
        }
        for p in [
            Vec3::new(3.0, -8.0, 100.0),
            Vec3::new(8.0, 0.0, 98.0),
            Vec3::new(-10.0, 12.0, 110.0),
            Vec3::new(30.0, 5.0, 90.0),
        ] {
            let mut want = Vec3::ZERO;
            for (&q, &v) in points.iter().zip(&values) {
                want = want + v * g((p - q).length());
            }
            want = want * (1.0 / (count(p) + 1e-3 * top));
            let got = f.sample_patient(p);
            // The lattice adds a little width to the kernel.
            assert!((got - want).length() < 0.15, "{p:?}: {got:?} {want:?}");
        }
        // Past the kernel's reach nothing moves.
        assert_eq!(f.sample_patient(Vec3::new(0.0, 0.0, 400.0)), Vec3::ZERO);
    }

    /// A sheet of points that all move alike.
    fn sheet(motion: Vec3) -> (Vec<Vec3>, Vec<Vec3>) {
        let at: Vec<Vec3> = (-20..=20)
            .flat_map(|i| (-20..=20).map(move |j| Vec3::new(i as f64 * 3.0, j as f64 * 3.0, 0.0)))
            .collect();
        let n = at.len();
        (at, vec![motion; n])
    }

    #[test]
    fn a_pull_undoes_the_motion() {
        let u = Vec3::new(0.0, 1.0, -9.0);
        let (at, motion) = sheet(u);
        let (back, forth) = (pull(&at, &motion, AXES), push(&at, &motion, AXES));
        let p = Vec3::new(4.0, -7.0, 0.0);
        let moved = p + forth.sample_patient(p);
        assert!((moved - (p + u)).length() < 0.05);
        assert!((moved + back.sample_patient(moved) - p).length() < 0.05);
        assert_eq!(folding(&back).0, 0);
    }

    #[test]
    fn outside_the_lungs_only_the_push_is_left() {
        // The lung fills z > 0 and moves along its surface and into the
        // tissue below it.
        let (at, motion) = sheet(Vec3::new(6.0, 0.0, -4.0));
        let f = push(&at, &motion, AXES);
        let s = Slip::default().apply(&f, [1.0; 3], |p| p.z > 0.0);
        let near = |z: f64| s.sample_patient(Vec3::new(0.0, 0.0, z));
        // Inside: as it was.
        assert!((near(3.0) - f.sample_patient(Vec3::new(0.0, 0.0, 3.0))).length() < 0.05);
        // Just past the layer: the push and nothing along the surface.
        let v = near(-3.5);
        assert!(v.x.abs() < 0.1 && v.z < -2.5, "{v:?}");
        // Past the layer and twice the push: still.
        assert!(near(-13.0).length() < 1e-6, "{:?}", near(-13.0));
        // Without it the tissue there goes along.
        assert!(f.sample_patient(Vec3::new(0.0, 0.0, -13.0)).x > 3.0);
        assert_eq!(folding(&s).0, 0);
    }
}
