//! The exact export of a segmentation: the class scores interpolated onto
//! the scan's own grid and the argmax taken there, row by row as the
//! sliding window finishes them, so the scores of the whole volume never
//! exist at once.
//!
//! This is the export of Isensee et al., *Segment Everything, Materialize
//! Nothing: Exact Streaming Inference for Many-Class 3D Segmentation*
//! (arXiv:2611.27630), which nnU-Net 2.9.0 runs as
//! `nnUNetv2_predict_streaming` and TotalSegmentator runs for every task
//! from its streaming release on. The older path, which this replaces as
//! the default ([`super::task::Export::Nearest`]), takes the argmax on the
//! model grid and gives each scan voxel the label of the nearest model voxel,
//! as TotalSegmentator up to 2.18 did; the paper measures that it loses
//! 0.5 to 0.9 Dice points on public test sets, most of it on small and thin
//! structures, whose borders the nearest label moves by up to half a model
//! voxel (0.75 mm at 1.5 mm, 1.5 mm at 3 mm).
//!
//! **What is interpolated.** The score of class `c` at a model voxel is the
//! Gaussian-weighted mean of the windows' logits there, `A_c / W` (the sum
//! the ring holds over the sum of the weights, [`weight_sums`]). Each scan
//! voxel's centre sits at a model coordinate on every axis (the inverse of
//! the map [`super::preprocess::resample_to_model`] resampled the image
//! with: the endpoint-aligned convention of `scipy.ndimage.zoom`, first and
//! last voxel centres together, flips included); its score is the trilinear
//! interpolation of the eight model voxels around it and its label the
//! class with the largest, the first on a tie. Linear interpolation, the
//! sum over windows and the 1×1×1 head commute (the paper's Proposition 1),
//! so this is the argmax of the scores resampled as a whole volume, which
//! is what nnU-Net's own predictor does with probabilities (as `order 1`),
//! computed in one pass in constant memory.
//!
//! **Streaming.** Model axis 0 is the one the ring finishes rows along. A
//! scan plane whose model coordinate on that axis lies between rows `r - 1`
//! and `r` is exported as soon as row `r` is finished, from the two rows
//! alone ([`RowOut::row`] hands both over); on axis 1, a strip holds one row
//! past its own ([`RowOut::halo`]), so the scan voxels whose lower model row
//! is the strip's last still find the one above.
//!
//! **Fast path.** Most scan voxels lie inside an organ or in the background,
//! where all eight model voxels around them agree with a margin: when they
//! share their best class `a` and the smallest of their best scores exceeds
//! the largest of their second-best ones, every convex combination of them
//! has `a` on top too, and the label is `a` without the classes being
//! interpolated one by one. The rest, near borders, go through every
//! class. In exact arithmetic the two give the same label; in floating
//! point they can differ only at a tie closer than the rounding.

use anyhow::Result;
use rayon::prelude::*;
use std::time::Instant;

use super::infer::{weight_sums, RowOut, WindowPlan};
use super::preprocess::SarMap;
use super::timing::{self, Stage};

/// Where a scan index falls on one model axis: between model indices `lo`
/// and `hi` (`lo + 1`, or `lo` itself at the last index), `f` of the way
/// from `lo` to `hi`; or nowhere ([`Lin::OUTSIDE`]: a scan voxel the
/// model's grid does not cover keeps label 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lin {
    pub lo: u32,
    pub hi: u32,
    pub f: f32,
}

impl Lin {
    /// A scan index outside the part of the model grid that was run (a
    /// crop's outside, `crate::fennec::pipeline`).
    pub const OUTSIDE: Lin = Lin {
        lo: u32::MAX,
        hi: u32::MAX,
        f: 0.0,
    };

    fn inside(&self) -> bool {
        self.lo != u32::MAX
    }
}

/// The model coordinates of the scan indices along model axis `a`'s scan
/// axis (`map.perm[a]`): the inverse of `resample_to_model`'s map,
/// `model = scan * (model_n - 1) / (scan_n - 1)` on the axis flipped as
/// the map flips it.
fn axis_lin(map: &SarMap, a: usize) -> Vec<Lin> {
    let (n, m) = (map.orig_dims[a], map.model_dims[a]);
    let inv = if n > 1 {
        (m - 1) as f64 / (n - 1) as f64
    } else {
        0.0
    };
    (0..n)
        .map(|t| {
            let i = if map.flip[a] { n - 1 - t } else { t };
            let c = (i as f64 * inv).clamp(0.0, (m - 1) as f64);
            let lo = (c.floor() as usize).min(m - 1);
            let hi = (lo + 1).min(m - 1);
            let f = if hi == lo {
                0.0
            } else {
                (c - lo as f64) as f32
            };
            Lin {
                lo: lo as u32,
                hi: hi as u32,
                f,
            }
        })
        .collect()
}

/// Per voxel of one finished row: its best class, its best and second-best
/// scores (divided by the weight sum), and the reciprocal of the weight
/// sum.
#[derive(Default)]
struct Stats {
    best: Vec<u8>,
    top: Vec<f32>,
    second: Vec<f32>,
    inv: Vec<f32>,
}

impl Stats {
    fn resize(&mut self, plane: usize) {
        self.best.resize(plane, 0);
        self.top.resize(plane, 0.0);
        self.second.resize(plane, 0.0);
        self.inv.resize(plane, 0.0);
    }
}

/// The labels of one strip's scan voxels, filled plane by plane.
pub struct ScanExport {
    classes: usize,
    model_dims: [usize; 3],
    /// Per model axis, per scan index along its scan axis.
    lin: [Vec<Lin>; 3],
    /// Per model axis, the volume stride of its scan axis.
    stride: [usize; 3],
    /// Per model axis, `1 / weight sum` per model index.
    inv_w: [Vec<f32>; 3],
    /// For each model row of axis 0, the scan indices whose lower row it is.
    by_row: Vec<Vec<u32>>,
    /// The current strip: `(lo, hi, held)` along model axis 1.
    strip: (usize, usize, usize),
    /// The scan indices along axis 1's scan axis the strip owns.
    cols: Vec<u32>,
    prev: Stats,
    cur: Stats,
    labels: Vec<u8>,
}

impl ScanExport {
    /// An export onto the grid of the volume `map` was made from
    /// (`vol_dims` its `[nx, ny, nz]`), of `classes` classes, for windows
    /// laid out by `plan` over the model grid.
    pub fn new(
        map: &SarMap,
        vol_dims: [usize; 3],
        classes: usize,
        plan: &WindowPlan,
    ) -> ScanExport {
        let lin: [Vec<Lin>; 3] = std::array::from_fn(|a| axis_lin(map, a));
        Self::from_lins(lin, map.perm, map.model_dims, vol_dims, classes, plan)
    }

    /// An export whose map from the scan onto the model grid the caller
    /// worked out: `lin[a][t]` is where scan index `t` of volume axis
    /// `perm[a]` falls on model axis `a` (of `model_dims`, the grid the
    /// windows of `plan` cover), [`Lin::OUTSIDE`] for a scan voxel that
    /// keeps label 0. FennecSeg's half-pixel map and body crop
    /// (`crate::fennec::pipeline`) come in this way.
    pub fn from_lins(
        lin: [Vec<Lin>; 3],
        perm: [usize; 3],
        model_dims: [usize; 3],
        vol_dims: [usize; 3],
        classes: usize,
        plan: &WindowPlan,
    ) -> ScanExport {
        let vol_stride = [1, vol_dims[0], vol_dims[0] * vol_dims[1]];
        let sums = weight_sums(plan, model_dims);
        let inv_w = sums.map(|s| s.iter().map(|&w| 1.0 / w).collect());
        let mut by_row = vec![Vec::new(); model_dims[0]];
        for (t, l) in lin[0].iter().enumerate() {
            if l.inside() {
                by_row[l.lo as usize].push(t as u32);
            }
        }
        ScanExport {
            classes,
            model_dims,
            stride: std::array::from_fn(|a| vol_stride[perm[a]]),
            lin,
            inv_w,
            by_row,
            strip: (0, 0, 0),
            cols: Vec::new(),
            prev: Stats::default(),
            cur: Stats::default(),
            labels: vec![0u8; vol_dims[0] * vol_dims[1] * vol_dims[2]],
        }
    }

    /// The labels, in `Volume::data` order.
    pub fn labels(self) -> Vec<u8> {
        self.labels
    }

    /// Best and second-best scores of every voxel of row `r` (`row` its
    /// sums, `[classes][plane]`), into `self.cur`.
    fn stats(&mut self, r: usize, row: &[f32]) {
        let (lo, _, held) = self.strip;
        let d2 = self.model_dims[2];
        let plane = (held - lo) * d2;
        let classes = self.classes;
        let s = &mut self.cur;
        s.resize(plane);
        let w0 = self.inv_w[0][r];
        let (w1, w2) = (&self.inv_w[1], &self.inv_w[2]);
        const PIECE: usize = 4096;
        s.best
            .par_chunks_mut(PIECE)
            .zip(s.top.par_chunks_mut(PIECE))
            .zip(s.second.par_chunks_mut(PIECE))
            .zip(s.inv.par_chunks_mut(PIECE))
            .enumerate()
            .for_each(|(i, (((best, top), second), inv))| {
                let v0 = i * PIECE;
                best.fill(0);
                top.fill(f32::NEG_INFINITY);
                second.fill(f32::NEG_INFINITY);
                for c in 0..classes {
                    let vals = &row[c * plane + v0..][..best.len()];
                    for (((b, t), s2), &a) in best
                        .iter_mut()
                        .zip(top.iter_mut())
                        .zip(second.iter_mut())
                        .zip(vals)
                    {
                        if a > *t {
                            *s2 = *t;
                            *t = a;
                            *b = c as u8;
                        } else if a > *s2 {
                            *s2 = a;
                        }
                    }
                }
                for (k, ((t, s2), w)) in top
                    .iter_mut()
                    .zip(second.iter_mut())
                    .zip(inv.iter_mut())
                    .enumerate()
                {
                    let v = v0 + k;
                    let (y, x) = (lo + v / d2, v % d2);
                    *w = w0 * w1[y] * w2[x];
                    *t *= *w;
                    *s2 *= *w;
                }
            });
    }

    /// The scan planes whose lower model row on axis 0 is `row`, from the
    /// sums and statistics of that row (`lower`) and the one above it
    /// (`upper`; the same row at the last one).
    fn export(&mut self, row: usize, lower: (&[f32], &Stats), upper: (&[f32], &Stats)) {
        let t = Instant::now();
        let (lo, _, held) = self.strip;
        let d2 = self.model_dims[2];
        let plane = (held - lo) * d2;
        let classes = self.classes;
        let out = SendPtr(self.labels.as_mut_ptr());
        let (lin0, lin1, lin2) = (&self.lin[0], &self.lin[1], &self.lin[2]);
        let [st0, st1, st2] = self.stride;
        let rows = [lower, upper];
        for &t0 in &self.by_row[row] {
            let f0 = lin0[t0 as usize].f;
            let wz = [1.0 - f0, f0];
            self.cols.par_iter().for_each(|&t1| {
                let l1 = lin1[t1 as usize];
                let ys = [l1.lo as usize - lo, l1.hi as usize - lo];
                let wy = [1.0 - l1.f, l1.f];
                let base = t0 as usize * st0 + t1 as usize * st1;
                for (t2, l2) in lin2.iter().enumerate() {
                    if !l2.inside() {
                        continue;
                    }
                    let xs = [l2.lo as usize, l2.hi as usize];
                    let wx = [1.0 - l2.f, l2.f];
                    // The eight corners with a weight, in a fixed order.
                    let mut corners = [(0usize, 0usize, 0f32); 8];
                    let mut n = 0;
                    for (zi, &z) in wz.iter().enumerate() {
                        for (yi, &y) in wy.iter().enumerate() {
                            for (xi, &x) in wx.iter().enumerate() {
                                let w = z * y * x;
                                if w > 0.0 {
                                    corners[n] = (zi, ys[yi] * d2 + xs[xi], w);
                                    n += 1;
                                }
                            }
                        }
                    }
                    let corners = &corners[..n];
                    let label = agreed(corners, &rows).unwrap_or_else(|| {
                        let mut best = 0u8;
                        let mut best_v = f32::NEG_INFINITY;
                        for c in 0..classes {
                            let mut v = 0f32;
                            for &(zi, at, w) in corners {
                                let (data, s) = rows[zi];
                                v += w * s.inv[at] * data[c * plane + at];
                            }
                            if v > best_v {
                                best_v = v;
                                best = c as u8;
                            }
                        }
                        best
                    });
                    // SAFETY: every (t0, t1, t2) is one voxel of the volume,
                    // and the threads own distinct t1.
                    unsafe { *out.get().add(base + t2 * st2) = label };
                }
            });
        }
        timing::add(Stage::Export, t);
    }
}

/// The label of a scan voxel when the corners around it settle it without
/// interpolating every class (the fast path of the module notes): they
/// agree on their best class, by a margin no weighting can overturn.
fn agreed(corners: &[(usize, usize, f32)], rows: &[(&[f32], &Stats); 2]) -> Option<u8> {
    let (&(z, at, _), rest) = corners.split_first()?;
    let s = rows[z].1;
    let best = s.best[at];
    let mut min_top = s.top[at];
    let mut max_second = s.second[at];
    for &(z, at, _) in rest {
        let s = rows[z].1;
        if s.best[at] != best {
            return None;
        }
        min_top = min_top.min(s.top[at]);
        max_second = max_second.max(s.second[at]);
    }
    (min_top > max_second).then_some(best)
}

impl RowOut for ScanExport {
    fn halo(&self) -> usize {
        1
    }

    fn start_strip(&mut self, lo: usize, hi: usize, held: usize) -> Result<()> {
        self.strip = (lo, hi, held);
        self.cols = self.lin[1]
            .iter()
            .enumerate()
            .filter(|(_, l)| l.inside() && (lo..hi).contains(&(l.lo as usize)))
            .map(|(t, _)| t as u32)
            .collect();
        Ok(())
    }

    fn row(&mut self, r: usize, cur: &[f32], prev: Option<&[f32]>) -> Result<()> {
        let t = Instant::now();
        self.stats(r, cur);
        timing::add(Stage::Export, t);
        let cur_stats = std::mem::take(&mut self.cur);
        let prev_stats = std::mem::take(&mut self.prev);
        if let (Some(p), true) = (prev, r > 0) {
            self.export(r - 1, (p, &prev_stats), (cur, &cur_stats));
        }
        if r + 1 == self.model_dims[0] {
            self.export(r, (cur, &cur_stats), (cur, &cur_stats));
        }
        // This row's statistics are the next one's previous; the old
        // previous ones' buffers are reused for the next row.
        self.prev = cur_stats;
        self.cur = prev_stats;
        Ok(())
    }
}

/// A raw pointer the export's threads write disjoint voxels through.
struct SendPtr(*mut u8);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    fn get(&self) -> *mut u8 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::super::infer::{
        nnunet_plan, predict_plan, predict_plan_into, ArgmaxOut, ClassSink, InferHooks, LinearHead,
        ACC_BUDGET,
    };
    use super::super::preprocess::{labels_to_volume_grid, resample_to_model};
    use super::*;
    use crate::geometry::Vec3;
    use crate::volume::Volume;
    use std::borrow::Cow;

    fn volume(dims: [usize; 3], spacing: [f64; 3]) -> Volume {
        let n = dims[0] * dims[1] * dims[2];
        Volume {
            rescale: crate::volume::Rescale::IDENTITY,
            // A smooth pattern with structure on every axis.
            data: (0..n)
                .map(|v| {
                    let (x, y, z) = (
                        v % dims[0],
                        (v / dims[0]) % dims[1],
                        v / (dims[0] * dims[1]),
                    );
                    let s =
                        (x as f64 * 0.7).sin() + (y as f64 * 0.45).cos() + (z as f64 * 0.9).sin();
                    (s * 100.0) as i16
                })
                .collect(),
            dims,
            spacing,
            origin: Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            row_dir: Vec3 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            col_dir: Vec3 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
            normal: Vec3 {
                x: 0.0,
                y: 0.0,
                z: 1.0,
            },
            frame_of_reference_uid: String::new(),
            min_value: 0,
            max_value: 0,
        }
    }

    /// A fake network of `C` classes whose logits are smooth functions of
    /// the image and the position in the patch, so that labels change
    /// between voxels and windows disagree a little.
    struct Smooth<const C: usize>;
    impl<const C: usize> Smooth<C> {
        fn logit(c: usize, v: f32, i: usize) -> f32 {
            (v * 0.013 * (c as f32 + 1.0) + c as f32 * 0.7).sin() + (i % 5) as f32 * 0.002
        }
    }
    impl<const C: usize> InferHooks for Smooth<C> {
        fn forward(&self, patch: &[f32]) -> anyhow::Result<Vec<f32>> {
            let n = patch.len();
            let mut out = vec![0f32; C * n];
            for (i, &v) in patch.iter().enumerate() {
                for c in 0..C {
                    out[c * n + i] = Self::logit(c, v, i);
                }
            }
            Ok(out)
        }
        fn tile_done(&self, _d: usize, _t: usize) -> bool {
            true
        }
    }

    /// Every row's sums, kept.
    struct Dense {
        dims: [usize; 3],
        classes: usize,
        sums: Vec<f32>,
    }
    impl RowOut for Dense {
        fn start_strip(&mut self, lo: usize, hi: usize, held: usize) -> Result<()> {
            assert_eq!((lo, hi, held), (0, self.dims[1], self.dims[1]));
            Ok(())
        }
        fn row(&mut self, r: usize, cur: &[f32], _prev: Option<&[f32]>) -> Result<()> {
            let plane = self.dims[1] * self.dims[2];
            for c in 0..self.classes {
                let dst = (c * self.dims[0] + r) * plane;
                self.sums[dst..dst + plane].copy_from_slice(&cur[c * plane..(c + 1) * plane]);
            }
            Ok(())
        }
    }

    #[test]
    fn on_the_model_grid_itself_the_export_is_the_model_argmax() {
        // The scan's spacing is the model's: the map only reorients, every
        // scan voxel is a model voxel, and the export must be the argmax.
        let vol = volume([14, 11, 9], [2.0; 3]);
        let map = SarMap::new(&vol, [2.0; 3]);
        assert_eq!(map.model_dims, [9, 11, 14]);
        let grid = resample_to_model(&vol, &map);
        let plan = nnunet_plan(map.model_dims, [6, 6, 6], 0.5);
        let argmax =
            predict_plan(&grid, map.model_dims, 4, &plan, ACC_BUDGET, &Smooth::<4>).unwrap();
        let mut exp = ScanExport::new(&map, vol.dims, 4, &plan);
        predict_plan_into(
            &grid,
            map.model_dims,
            4,
            &plan,
            ACC_BUDGET,
            &Smooth::<4>,
            &mut exp,
        )
        .unwrap();
        assert_eq!(exp.labels(), labels_to_volume_grid(&argmax, &map, &vol));
    }

    /// The export, voxel by voxel, against the scores of the whole volume
    /// interpolated without streaming, every class at every voxel.
    #[test]
    fn the_export_is_the_argmax_of_the_interpolated_scores() {
        // Fine in-plane and coarse slices against an isotropic model grid,
        // with the flips a standard axial series takes.
        let vol = volume([23, 19, 7], [0.8, 0.9, 3.0]);
        let target = [1.6; 3];
        let map = SarMap::new(&vol, target);
        assert_eq!(map.flip, [false, true, true]);
        let grid = resample_to_model(&vol, &map);
        let md = map.model_dims;
        let plan = nnunet_plan(md, [6, 6, 6], 0.5);
        const C: usize = 5;
        let mut dense = Dense {
            dims: md,
            classes: C,
            sums: vec![0.0; C * md[0] * md[1] * md[2]],
        };
        predict_plan_into(&grid, md, C, &plan, ACC_BUDGET, &Smooth::<C>, &mut dense).unwrap();
        let w = weight_sums(&plan, md);
        let lin: [Vec<Lin>; 3] = std::array::from_fn(|a| axis_lin(&map, a));
        let [nx, ny, nz] = vol.dims;
        let mut want = vec![0u8; nx * ny * nz];
        let plane = md[1] * md[2];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let t = [i, j, k];
                    let l: [Lin; 3] = std::array::from_fn(|a| lin[a][t[map.perm[a]]]);
                    let mut best = (0u8, f32::NEG_INFINITY);
                    for c in 0..C {
                        let mut v = 0f32;
                        for (z, wz) in [(l[0].lo, 1.0 - l[0].f), (l[0].hi, l[0].f)] {
                            for (y, wy) in [(l[1].lo, 1.0 - l[1].f), (l[1].hi, l[1].f)] {
                                for (x, wx) in [(l[2].lo, 1.0 - l[2].f), (l[2].hi, l[2].f)] {
                                    let wt = wz * wy * wx;
                                    if wt > 0.0 {
                                        let (z, y, x) = (z as usize, y as usize, x as usize);
                                        let inv = 1.0 / w[0][z] * (1.0 / w[1][y]) * (1.0 / w[2][x]);
                                        v += wt
                                            * inv
                                            * dense.sums[(c * md[0] + z) * plane + y * md[2] + x];
                                    }
                                }
                            }
                        }
                        if v > best.1 {
                            best = (c as u8, v);
                        }
                    }
                    want[(k * ny + j) * nx + i] = best.0;
                }
            }
        }
        // Several labels, and borders between them, or the test says little.
        let mut seen = [false; C];
        want.iter().for_each(|&l| seen[l as usize] = true);
        assert!(seen.iter().filter(|s| **s).count() >= 3, "{seen:?}");
        // One strip, and strips of two rows each (the halo crossing them).
        let row_bytes = C * (6 + 1) * md[2] * 4;
        for budget in [ACC_BUDGET, 3 * row_bytes] {
            let mut exp = ScanExport::new(&map, vol.dims, C, &plan);
            predict_plan_into(&grid, md, C, &plan, budget, &Smooth::<C>, &mut exp).unwrap();
            let got = exp.labels();
            let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(differ, 0, "budget {budget}: {differ} voxels differ");
        }
    }

    #[test]
    fn scan_indices_map_onto_the_model_axis_end_to_end() {
        let vol = volume([10, 7, 4], [1.0, 1.0, 3.0]);
        let map = SarMap::new(&vol, [2.0; 3]);
        for a in 0..3 {
            let l = axis_lin(&map, a);
            let (first, last) = (l[0], l[l.len() - 1]);
            let end = (map.model_dims[a] - 1) as u32;
            if map.flip[a] {
                assert_eq!((first.lo, first.f), (end, 0.0), "axis {a}");
                assert_eq!((last.lo, last.f), (0, 0.0), "axis {a}");
            } else {
                assert_eq!((first.lo, first.f), (0, 0.0), "axis {a}");
                assert_eq!((last.lo, last.f), (end, 0.0), "axis {a}");
            }
            assert!(l
                .iter()
                .all(|x| x.hi == (x.lo + 1).min(end) && (0.0..1.0).contains(&x.f)));
        }
    }

    /// A network of `F` features and a head of `C` classes, handing over its
    /// features (`ring`) or its logits.
    struct Featured {
        ring: bool,
        head: LinearHead,
    }
    const F: usize = 3;
    impl Featured {
        fn features(patch: &[f32]) -> Vec<f32> {
            let n = patch.len();
            let mut out = vec![0f32; F * n];
            for (i, &v) in patch.iter().enumerate() {
                for k in 0..F {
                    out[k * n + i] =
                        (v * 0.011 * (k as f32 + 1.0) + k as f32).cos() + (i % 3) as f32 * 0.003;
                }
            }
            out
        }
    }
    impl InferHooks for Featured {
        fn forward(&self, patch: &[f32]) -> anyhow::Result<Vec<f32>> {
            let f = Self::features(patch);
            if self.ring {
                return Ok(f);
            }
            let (n, h) = (patch.len(), &self.head);
            let mut out = vec![0f32; h.classes * n];
            for c in 0..h.classes {
                for i in 0..n {
                    let mut s = h.b[c];
                    for k in 0..F {
                        s += h.w[c * F + k] * f[k * n + i];
                    }
                    out[c * n + i] = s;
                }
            }
            Ok(out)
        }
        fn forward_classes(&self, patch: &[f32], sink: &mut ClassSink<'_>) -> anyhow::Result<()> {
            let all = self.forward(patch)?;
            if self.ring {
                // The features in two pieces, as the GPU hands them over.
                let n = patch.len();
                sink(0, Cow::Borrowed(&all[..2 * n]))?;
                return sink(2, Cow::Borrowed(&all[2 * n..]));
            }
            sink(0, Cow::Owned(all))
        }
        fn tile_done(&self, _d: usize, _t: usize) -> bool {
            true
        }
        fn head(&self) -> Option<&LinearHead> {
            self.ring.then_some(&self.head)
        }
    }

    #[test]
    fn a_ring_of_features_labels_as_a_ring_of_logits() {
        const C: usize = 6;
        let w: Vec<f32> = (0..C * F)
            .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.3)
            .collect();
        let b: Vec<f32> = (0..C).map(|c| c as f32 * 0.05 - 0.1).collect();
        // Two folds of three features each: the head over both.
        let half: Vec<f32> = w.iter().map(|v| v * 0.5).collect();
        let folded = LinearHead::of_folds(&[(&half, &b), (&half, &b)], C, F);
        assert_eq!((folded.channels, folded.b[1]), (2 * F, 2.0 * b[1]));
        let head = LinearHead {
            w,
            b,
            classes: C,
            channels: F,
        };
        let vol = volume([17, 13, 8], [1.0, 1.0, 2.5]);
        let map = SarMap::new(&vol, [2.0; 3]);
        let grid = resample_to_model(&vol, &map);
        let md = map.model_dims;
        let plan = nnunet_plan(md, [6, 6, 6], 0.5);
        let n = vol.data.len();
        for budget in [ACC_BUDGET, 3 * C * 7 * md[2] * 4] {
            let mut labels = Vec::new();
            let mut model = Vec::new();
            for ring in [false, true] {
                let hooks = Featured {
                    ring,
                    head: head.clone(),
                };
                let mut exp = ScanExport::new(&map, vol.dims, C, &plan);
                predict_plan_into(&grid, md, C, &plan, budget, &hooks, &mut exp).unwrap();
                labels.push(exp.labels());
                let mut am = ArgmaxOut::new(md, C);
                predict_plan_into(&grid, md, C, &plan, budget, &hooks, &mut am).unwrap();
                model.push(am.labels);
            }
            // The same sums in another order: equal but for a voxel or two
            // at a tie closer than the rounding.
            let differ = labels[0]
                .iter()
                .zip(&labels[1])
                .filter(|(a, b)| a != b)
                .count();
            assert!(
                differ * 1000 <= n,
                "budget {budget}: {differ} of {n} differ"
            );
            let differ = model[0]
                .iter()
                .zip(&model[1])
                .filter(|(a, b)| a != b)
                .count();
            assert!(
                differ * 1000 <= model[0].len(),
                "budget {budget}: {differ} differ"
            );
            let mut seen = [false; C];
            labels[0].iter().for_each(|&l| seen[l as usize] = true);
            assert!(seen.iter().filter(|s| **s).count() >= 2, "{seen:?}");
        }
    }
}
