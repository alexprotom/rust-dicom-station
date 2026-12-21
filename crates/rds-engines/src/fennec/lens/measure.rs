//! FennecLens's measurements (`fennecseg/estimate.py`: `resample_15`,
//! `measure`, `body_measures`), the same code that made its training data.
//!
//! * **The grid.** The CT in nibabel's closest canonical orientation
//!   (`[R][A][S]`), at 1.5 mm: used as it is when every axis is within 1%
//!   of 1.5 mm (`np.allclose`, `rtol=0.01`), resampled otherwise to
//!   `round(n · s / 1.5)` voxels per axis by PyTorch's trilinear
//!   interpolation (`align_corners=False`), then cast to `int16`, which
//!   truncates toward zero. Every measurement and every segmentation of the
//!   estimator is on this grid ([`Ct15`]).
//! * **Per structure** (`<model>:<name>_...`): the volume in ml (`_ml`, 0
//!   when the structure is absent, and then nothing else), the mean, the
//!   spread and the mean of the eroded core (`_hu`, `_hu_sd`, `_hu_core`,
//!   the core only when it keeps more than 20 voxels), the extent along the
//!   body axis (`_z_mm`), whether its box touches the grid's edge
//!   (`_edge`), and for the long bones (femur, humerus, tibia, fibula,
//!   radius, ulna, clavicula) the length along the main axis of its voxels
//!   (`_len_mm`: the first right singular vector of the centred voxel
//!   coordinates, every `n / 20000`-th one, and the extent of all of them
//!   along it, plus one voxel).
//! * **The body**: the largest six-connected piece above -500 HU with its
//!   holes filled, its volume (`body_ml`), its fat (-190 to -30 HU,
//!   `fat_ml`) and soft tissue (above -30 to 150 HU, `soft_ml`), the
//!   scan's length (`scan_len_mm`) and the body's greatest left-right width
//!   (`body_width_mm`).
//!
//! Values are rounded as the reference rounds them (NumPy's `round`, half
//! to even at the decimal). Sums are formed in `f64`, plane by plane and
//! the planes added in order, so a run gives the same features on any
//! number of threads; the reference's `bincount` sums in one sequence, and
//! the two differ far below the rounding.

use rayon::prelude::*;
use std::collections::BTreeMap;

use super::ndimage;
use crate::fennec::pipeline::{header_spacing, volume_value, RasMap};
use crate::nninteractive::ops::trilinear_region;
use crate::volume::Volume;

/// The estimator's grid spacing (mm).
pub const SP: f64 = 1.5;

/// The structures whose main-axis length is measured.
pub const LONG_BONES: [&str; 7] = [
    "femur",
    "humerus",
    "tibia",
    "fibula",
    "radius",
    "ulna",
    "clavicula",
];

/// The measurements of one scan, by name, as the fusion models read them;
/// a measurement not taken is absent (missing, not zero).
pub type Features = BTreeMap<String, f64>;

/// A CT on the estimator's 1.5 mm canonical grid: `[R][A][S]`, C order,
/// in whole HU.
#[derive(Clone, Debug)]
pub struct Ct15 {
    pub dims: [usize; 3],
    pub data: Vec<i16>,
}

impl Ct15 {
    /// `resample_15` of a volume.
    pub fn from_volume(vol: &Volume) -> Ct15 {
        let map = RasMap::of_volume(vol);
        let n = map.dims();
        let sp: [f64; 3] = std::array::from_fn(|a| header_spacing(vol.spacing[map.perm[a]]));
        let at = |r: usize, a: usize, s: usize| volume_value(vol, &map, [r, a, s]);
        // np.allclose(sp, 1.5, rtol=0.01): |sp - 1.5| <= 1e-8 + 0.01 * 1.5.
        let close = sp.iter().all(|&s| (s - SP).abs() <= 1e-8 + 0.01 * SP);
        let dims: [usize; 3] = if close {
            n
        } else {
            std::array::from_fn(|a| ((n[a] as f64 * sp[a] / SP).round_ties_even() as usize).max(1))
        };
        let mut data = vec![0i16; dims[0] * dims[1] * dims[2]];
        if close {
            data.par_chunks_mut(dims[1] * dims[2])
                .enumerate()
                .for_each(|(r, plane)| {
                    for a in 0..dims[1] {
                        for s in 0..dims[2] {
                            plane[a * dims[2] + s] = at(r, a, s) as i16;
                        }
                    }
                });
        } else {
            // A few planes at a time, so the float copy is never whole.
            const PIECE: usize = 16;
            for r0 in (0..dims[0]).step_by(PIECE) {
                let r1 = (r0 + PIECE).min(dims[0]);
                let v = trilinear_region(&at, n, dims, [[r0, r1], [0, dims[1]], [0, dims[2]]]);
                data[r0 * dims[1] * dims[2]..r1 * dims[1] * dims[2]]
                    .par_iter_mut()
                    .zip(v.par_iter())
                    .for_each(|(d, &x)| *d = x as i16);
            }
        }
        Ct15 { dims, data }
    }

    /// The value at canonical voxel `(r, a, s)`.
    #[inline]
    pub fn at(&self, r: usize, a: usize, s: usize) -> f32 {
        self.data[(r * self.dims[1] + a) * self.dims[2] + s] as f32
    }
}

/// NumPy's `round(x, d)`: scaled, rounded half to even, scaled back.
pub fn round_to(x: f64, d: i32) -> f64 {
    let p = 10f64.powi(d);
    (x * p).round_ties_even() / p
}

/// The volume of one 1.5 mm voxel in ml.
fn vml() -> f64 {
    SP * SP * SP / 1000.0
}

/// Per label: voxel count, value sum and square sum, and bounding box.
#[derive(Clone)]
struct Stats {
    cnt: Vec<u64>,
    s1: Vec<f64>,
    s2: Vec<f64>,
    lo: Vec<[usize; 3]>,
    hi: Vec<[usize; 3]>,
}

impl Stats {
    fn new(n: usize) -> Stats {
        Stats {
            cnt: vec![0; n],
            s1: vec![0.0; n],
            s2: vec![0.0; n],
            lo: vec![[usize::MAX; 3]; n],
            hi: vec![[0; 3]; n],
        }
    }

    fn add(&mut self, o: &Stats) {
        for i in 0..self.cnt.len() {
            self.cnt[i] += o.cnt[i];
            self.s1[i] += o.s1[i];
            self.s2[i] += o.s2[i];
            for a in 0..3 {
                self.lo[i][a] = self.lo[i][a].min(o.lo[i][a]);
                self.hi[i][a] = self.hi[i][a].max(o.hi[i][a]);
            }
        }
    }
}

/// The length of a bone along the main axis of its voxels (`_main_axis_len`).
fn main_axis_len(coords: &[[f64; 3]]) -> f64 {
    if coords.len() < 10 {
        return f64::NAN;
    }
    let n = coords.len() as f64;
    let mut mean = [0.0f64; 3];
    for c in coords {
        for a in 0..3 {
            mean[a] += c[a];
        }
    }
    mean.iter_mut().for_each(|m| *m /= n);
    let step = (coords.len() / 20000).max(1);
    let mut m = [[0.0f64; 3]; 3];
    for c in coords.iter().step_by(step) {
        let d = [c[0] - mean[0], c[1] - mean[1], c[2] - mean[2]];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += d[i] * d[j];
            }
        }
    }
    let v = top_eigenvector(m);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for c in coords {
        let p = (c[0] - mean[0]) * v[0] + (c[1] - mean[1]) * v[1] + (c[2] - mean[2]) * v[2];
        lo = lo.min(p);
        hi = hi.max(p);
    }
    (hi - lo + 1.0) * SP
}

/// The eigenvector of the largest eigenvalue of a symmetric 3×3 matrix
/// (the first right singular vector of the points it sums), by Jacobi
/// rotations.
pub fn top_eigenvector(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..64 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off < 1e-30 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in a.iter_mut() {
                let (akp, akq) = (row[p], row[q]);
                row[p] = c * akp - s * akq;
                row[q] = s * akp + c * akq;
            }
            let (row_p, row_q) = (a[p], a[q]);
            for (k, (&apk, &aqk)) in row_p.iter().zip(&row_q).enumerate() {
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for row in v.iter_mut() {
                let (vp, vq) = (row[p], row[q]);
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }
    let k = (0..3)
        .max_by(|&i, &j| a[i][i].total_cmp(&a[j][j]))
        .unwrap_or(0);
    [v[0][k], v[1][k], v[2][k]]
}

/// `measure`: the measurements of the structures `names` (label `l` is
/// `names[l - 1]`) of one segmentation, under `prefix` (`thorax7:`).
pub fn measure(ct: &Ct15, lab: &[u8], names: &[&str], prefix: &str, out: &mut Features) {
    let [d0, d1, d2] = ct.dims;
    let n = names.len() + 1;
    // Plane by plane in parallel, the planes added in order.
    let planes: Vec<Stats> = (0..d0)
        .into_par_iter()
        .map(|r| {
            let mut s = Stats::new(n);
            for a in 0..d1 {
                for z in 0..d2 {
                    let v = (r * d1 + a) * d2 + z;
                    let l = lab[v] as usize;
                    if l == 0 || l >= n {
                        continue;
                    }
                    let x = ct.data[v] as f64;
                    s.cnt[l] += 1;
                    s.s1[l] += x;
                    s.s2[l] += x * x;
                    let p = [r, a, z];
                    for ((lo, hi), &c) in s.lo[l].iter_mut().zip(s.hi[l].iter_mut()).zip(&p) {
                        *lo = (*lo).min(c);
                        *hi = (*hi).max(c + 1);
                    }
                }
            }
            s
        })
        .collect();
    let mut st = Stats::new(n);
    for p in &planes {
        st.add(p);
    }
    drop(planes);
    for (i, name) in names.iter().enumerate() {
        let i = i + 1;
        let k = format!("{prefix}{name}");
        if st.cnt[i] == 0 {
            out.insert(format!("{k}_ml"), 0.0);
            continue;
        }
        let (lo, hi) = (st.lo[i], st.hi[i]);
        let bd: [usize; 3] = std::array::from_fn(|a| hi[a] - lo[a]);
        let cnt = st.cnt[i] as f64;
        let mean = st.s1[i] / cnt;
        out.insert(format!("{k}_ml"), round_to(cnt * vml(), 2));
        out.insert(format!("{k}_hu"), round_to(mean, 1));
        out.insert(
            format!("{k}_hu_sd"),
            round_to((st.s2[i] / cnt - mean * mean).max(0.0).sqrt(), 1),
        );
        // The structure within its box, then its core.
        let mut m = vec![false; bd[0] * bd[1] * bd[2]];
        m.par_chunks_mut(bd[1] * bd[2])
            .enumerate()
            .for_each(|(r, plane)| {
                for a in 0..bd[1] {
                    for z in 0..bd[2] {
                        let v = ((lo[0] + r) * d1 + lo[1] + a) * d2 + lo[2] + z;
                        plane[a * bd[2] + z] = lab[v] as usize == i;
                    }
                }
            });
        let core = ndimage::erode(&m, bd);
        let mut core_n = 0u64;
        let mut core_s = 0f64;
        for (v, &c) in core.iter().enumerate() {
            if c {
                let (r, a, z) = (v / (bd[1] * bd[2]), (v / bd[2]) % bd[1], v % bd[2]);
                core_n += 1;
                core_s += ct.data[((lo[0] + r) * d1 + lo[1] + a) * d2 + lo[2] + z] as f64;
            }
        }
        if core_n > 20 {
            out.insert(format!("{k}_hu_core"), round_to(core_s / core_n as f64, 1));
        }
        out.insert(format!("{k}_z_mm"), round_to(bd[2] as f64 * SP, 1));
        let edge = (0..3).any(|a| lo[a] == 0 || hi[a] == ct.dims[a]);
        out.insert(format!("{k}_edge"), if edge { 1.0 } else { 0.0 });
        let stem = name.rsplit_once('_').map_or(*name, |(s, _)| s);
        if LONG_BONES.contains(&stem) {
            let coords: Vec<[f64; 3]> = m
                .iter()
                .enumerate()
                .filter(|(_, &b)| b)
                .map(|(v, _)| {
                    [
                        (lo[0] + v / (bd[1] * bd[2])) as f64,
                        (lo[1] + (v / bd[2]) % bd[1]) as f64,
                        (lo[2] + v % bd[2]) as f64,
                    ]
                })
                .collect();
            out.insert(format!("{k}_len_mm"), round_to(main_axis_len(&coords), 1));
        }
    }
}

/// `body_measures`: the body's volume, fat, soft tissue, the scan's length
/// and the body's width. Nothing when no voxel is above -500 HU.
pub fn body_measures(ct: &Ct15, out: &mut Features) {
    let dims = ct.dims;
    let above: Vec<bool> = ct.data.par_iter().map(|&v| v > -500).collect();
    let Some(mut body) = ndimage::largest_component(&above, dims) else {
        return;
    };
    drop(above);
    ndimage::fill_holes(&mut body, dims);
    let [d0, d1, d2] = dims;
    let (mut n_body, mut n_fat, mut n_soft) = (0u64, 0u64, 0u64);
    for (b, &v) in body.iter().zip(&ct.data) {
        if *b {
            n_body += 1;
            if (-190..=-30).contains(&v) {
                n_fat += 1;
            } else if v > -30 && v <= 150 {
                n_soft += 1;
            }
        }
    }
    // body.any(axis=1).sum(axis=0): per slice along S, the columns along R
    // holding body anywhere along A.
    let mut width = 0usize;
    for z in 0..d2 {
        let w = (0..d0)
            .filter(|&r| (0..d1).any(|a| body[(r * d1 + a) * d2 + z]))
            .count();
        width = width.max(w);
    }
    let vml = vml();
    out.insert("body_ml".into(), round_to(n_body as f64 * vml, 1));
    out.insert("fat_ml".into(), round_to(n_fat as f64 * vml, 1));
    out.insert("soft_ml".into(), round_to(n_soft as f64 * vml, 1));
    out.insert("scan_len_mm".into(), round_to(d2 as f64 * SP, 1));
    out.insert("body_width_mm".into(), round_to(width as f64 * SP, 1));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_main_axis_of_a_rod_is_its_length() {
        let a = [[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 1.0]];
        let v = top_eigenvector(a);
        // Eigenvalues (7 ± √5) / 2; the top one's vector is (0.851, 0.526, 0).
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        assert!((n - 1.0).abs() < 1e-12);
        assert!((v[0].abs() - 0.850_650_808).abs() < 1e-6 && v[2].abs() < 1e-12);
        // A rod of 30 voxels along S, three thick.
        let mut coords = Vec::new();
        for s in 0..30 {
            for r in 0..3 {
                coords.push([r as f64, 0.0, s as f64]);
            }
        }
        assert!((main_axis_len(&coords) - 30.0 * SP).abs() < 1e-9);
        assert!(main_axis_len(&coords[..9]).is_nan());
        assert_eq!(round_to(2.25, 1), 2.2);
        assert_eq!(round_to(2.35, 1), 2.4);
    }
}
