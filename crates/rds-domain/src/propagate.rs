//! Carrying structures across a registration.
//!
//! Once two workspaces are aligned, the alignment is only half the answer: the
//! contours drawn on one of them have to arrive on the other. That is what
//! this module does - an RTSTRUCT ROI or a painted segmentation of one
//! workspace becomes an editable voxel mask on the other, mapped through
//! whatever [`crate::registration`] recovered, rigid or deformable, global
//! or local.
//!
//! ## Pull, never push
//!
//! Every voxel of the *destination* is asked where it comes from, rather
//! than every voxel of the source being asked where it goes. Pushing a
//! deformed mask forward leaves holes wherever the deformation expands and
//! double-writes wherever it compresses; pulling asks one question per
//! destination voxel and answers it exactly.
//!
//! ## Occupancy, and the volume kept
//!
//! A destination voxel is not a point. Asking only at its centre works when
//! the destination lattice is at least as fine as the structure - and fails
//! silently when it is not: a target made of 1 mm cubes (an ablation map
//! exported voxel by voxel) landing on 2 mm slices loses four fifths of its
//! volume, because most cubes contain no voxel centre. So each destination
//! voxel is sampled at several sub-points (the number per axis follows the
//! spacing ratio, up to four) and gets an *occupancy*, the fraction of it
//! that comes from inside the structure. The sum of the occupancies is the
//! volume of the structure as the deformation maps it, and that is the
//! volume the result keeps: the mask is filled with the most-occupied voxels
//! until it holds exactly that volume. For a structure larger than the
//! voxels this is the ½ threshold as before; for one smaller, every piece
//! lands in the voxel that holds most of it instead of vanishing.
//!
//! ## Keeping a structure's shape
//!
//! A deformable transform is only as good inside an organ as what it was
//! fitted to there. Matched on an outline (the heart's contours, say), it
//! knows where the surface goes and interpolates everything inside, and a
//! small target a few millimetres under that surface is squeezed or
//! stretched by whatever the interpolation does at that spot - a third of
//! its volume, when two differently shaped hearts are matched. With
//! [`Subject::keep_shape`] the structure is carried instead by the rigid
//! body that best fits the transform over the structure itself: it goes
//! where the transform takes it and turns as the tissue around it turns,
//! and keeps its shape and volume. How much deformation that leaves out is
//! reported, as the RMS distance between the fit and the transform over the
//! structure.
//!
//! ## The mapping cache
//!
//! The inverse of a deformable transform is a fixed-point iteration -
//! twelve evaluations of a B-spline lattice per point. Asked once per voxel
//! of a 512³ study that is billions of operations for a mapping that is
//! smooth to well under a millimetre over any few voxels. So the mapping is
//! evaluated on a lattice of a few millimetres across the destination
//! bounding box and interpolated in between: exact for a rigid transform
//! (the map is affine, and so is the interpolation) and far below the
//! contour's own accuracy for a deformable one.

use rayon::prelude::*;

use crate::geometry::Vec3;
use crate::progress::{ProgressSink, CANCELLED};
use crate::registration::Transform3;
use crate::volume::{Grid, Volume};

use anyhow::{bail, Result};

/// One structure to carry across: its identity and its mask on the source
/// volume's grid.
pub struct Subject {
    pub name: String,
    pub color: [u8; 3],
    /// One byte per source voxel, 1 inside.
    pub mask: Vec<u8>,
    /// The structure's surface-based volume, cm³ - the volume enclosed by
    /// the closed surface reconstructed from its contours (see
    /// [`crate::rt_surface`]) - when it was drawn as contours; `None` for a
    /// segment, which has no contours to build a surface from. Carried
    /// through untouched so the report can set it beside the surface volume
    /// of what lands.
    pub surface_cm3: Option<f64>,
    /// Carry it as a rigid body - the transform's best rigid fit over the
    /// structure's own voxels - rather than through the transform itself:
    /// shape and volume kept, place and orientation followed. See the
    /// module notes.
    pub keep_shape: bool,
}

/// What arrived on the other side.
pub struct Propagated {
    pub name: String,
    pub color: [u8; 3],
    /// One byte per *destination* voxel.
    pub mask: Vec<u8>,
    pub voxels: usize,
    /// Volume of the source structure, cm³.
    pub source_cm3: f64,
    /// Volume of the propagated structure, cm³ - the two differ by exactly
    /// what the deformation compressed or expanded, which is the first thing
    /// worth checking about a propagated contour.
    pub result_cm3: f64,
    /// Volume of the structure as the transform maps it, cm³, before it was
    /// filed on the destination lattice: the sum of the occupancies. The
    /// mask holds this to within one voxel.
    pub mapped_cm3: f64,
    /// The source structure's surface-based volume, cm³, when it was
    /// contours (see [`Subject::surface_cm3`]).
    pub source_surface_cm3: Option<f64>,
    /// When it was carried rigidly ([`Subject::keep_shape`]): the RMS
    /// distance between that rigid body and the transform over the
    /// structure, mm - the deformation that was left out.
    pub rigid_residual_mm: Option<f64>,
}

/// A mask on a lattice of `dims`, kept as the box of its set voxels.
///
/// At one byte a voxel a whole-volume mask is the CT's size again, for a
/// structure that fills a few per cent of it; the box is all of it that is
/// not zero. Whatever is computed from the set voxels (count, centroid,
/// grey levels, overlap) can be computed from the box alone, with the same
/// integers, and [`BoxedMask::mask`] gives the whole-volume mask back when
/// something needs one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoxedMask {
    /// The lattice's dimensions.
    dims: [usize; 3],
    /// The box's first voxel and its size; an empty box for an empty mask.
    lo: [usize; 3],
    size: [usize; 3],
    /// The voxels inside the box, `[k][j][i]`.
    boxed: Vec<u8>,
    /// Set voxels.
    count: usize,
}

impl BoxedMask {
    /// The box of `mask` (whole-volume, on a lattice of `dims`). A mask of
    /// the wrong length keeps nothing.
    pub fn pack(mask: &[u8], dims: [usize; 3]) -> BoxedMask {
        match crate::morphology::mask_bbox(mask, dims) {
            Some((lo, hi)) if mask.len() == dims[0] * dims[1] * dims[2] => {
                let size = [0, 1, 2].map(|a| hi[a] - lo[a] + 1);
                let mut boxed = Vec::with_capacity(size[0] * size[1] * size[2]);
                for k in lo[2]..=hi[2] {
                    for j in lo[1]..=hi[1] {
                        let at = (k * dims[1] + j) * dims[0] + lo[0];
                        boxed.extend_from_slice(&mask[at..at + size[0]]);
                    }
                }
                let count = crate::morphology::count_set(&boxed);
                BoxedMask {
                    dims,
                    lo,
                    size,
                    boxed,
                    count,
                }
            }
            _ => BoxedMask::empty(dims),
        }
    }

    /// [`BoxedMask::pack`] of a mask whose set voxels all lie in the
    /// inclusive box `lo..=hi` (a segment's recorded extent, which may be
    /// larger than what is set now): only that box is read, and the result
    /// is the same.
    pub fn pack_within(mask: &[u8], dims: [usize; 3], lo: [usize; 3], hi: [usize; 3]) -> BoxedMask {
        let [nx, ny, nz] = dims;
        if mask.len() != nx * ny * nz || (0..3).any(|a| lo[a] > hi[a] || hi[a] >= dims[a]) {
            return BoxedMask::pack(mask, dims);
        }
        let (mut tlo, mut thi) = ([usize::MAX; 3], [0usize; 3]);
        for k in lo[2]..=hi[2] {
            for j in lo[1]..=hi[1] {
                let at = (k * ny + j) * nx;
                let row = &mask[at + lo[0]..=at + hi[0]];
                let Some(first) = row.iter().position(|&v| v != 0) else {
                    continue;
                };
                let last = row.iter().rposition(|&v| v != 0).unwrap_or(first);
                for (a, (l, h)) in [(lo[0] + first, lo[0] + last), (j, j), (k, k)]
                    .into_iter()
                    .enumerate()
                {
                    tlo[a] = tlo[a].min(l);
                    thi[a] = thi[a].max(h);
                }
            }
        }
        if tlo[0] == usize::MAX {
            return BoxedMask::empty(dims);
        }
        let size = [0, 1, 2].map(|a| thi[a] - tlo[a] + 1);
        let mut boxed = Vec::with_capacity(size[0] * size[1] * size[2]);
        for k in tlo[2]..=thi[2] {
            for j in tlo[1]..=thi[1] {
                let at = (k * ny + j) * nx + tlo[0];
                boxed.extend_from_slice(&mask[at..at + size[0]]);
            }
        }
        let count = crate::morphology::count_set(&boxed);
        BoxedMask {
            dims,
            lo: tlo,
            size,
            boxed,
            count,
        }
    }

    /// Nothing set, on a lattice of `dims`.
    pub fn empty(dims: [usize; 3]) -> BoxedMask {
        BoxedMask {
            dims,
            lo: [0; 3],
            size: [0; 3],
            boxed: Vec::new(),
            count: 0,
        }
    }

    /// The voxels `cells` (whole-volume indices, each once) set, on a
    /// lattice of `dims`: the same as packing the whole-volume mask they
    /// make, without ever making it.
    pub fn from_cells(cells: &[u32], dims: [usize; 3]) -> BoxedMask {
        if cells.is_empty() {
            return BoxedMask::empty(dims);
        }
        let [nx, ny, _] = dims;
        let (mut lo, mut hi) = ([usize::MAX; 3], [0usize; 3]);
        for &c in cells {
            let c = c as usize;
            let v = [c % nx, (c / nx) % ny, c / (nx * ny)];
            for a in 0..3 {
                lo[a] = lo[a].min(v[a]);
                hi[a] = hi[a].max(v[a]);
            }
        }
        let size = [0, 1, 2].map(|a| hi[a] - lo[a] + 1);
        let mut boxed = vec![0u8; size[0] * size[1] * size[2]];
        for &c in cells {
            let c = c as usize;
            let v = [c % nx, (c / nx) % ny, c / (nx * ny)];
            boxed[((v[2] - lo[2]) * size[1] + v[1] - lo[1]) * size[0] + v[0] - lo[0]] = 1;
        }
        let count = crate::morphology::count_set(&boxed);
        BoxedMask {
            dims,
            lo,
            size,
            boxed,
            count,
        }
    }

    /// The lattice's dimensions.
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Set voxels.
    pub fn count(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The inclusive voxel box of the set voxels; `None` when there are
    /// none.
    pub fn bbox(&self) -> Option<([usize; 3], [usize; 3])> {
        (self.count > 0).then(|| (self.lo, [0, 1, 2].map(|a| self.lo[a] + self.size[a] - 1)))
    }

    /// Is voxel `(i, j, k)` of the lattice set?
    #[inline]
    pub fn get(&self, i: usize, j: usize, k: usize) -> bool {
        let [lx, ly, lz] = self.lo;
        let [sx, sy, sz] = self.size;
        i >= lx
            && j >= ly
            && k >= lz
            && i - lx < sx
            && j - ly < sy
            && k - lz < sz
            && self.boxed[((k - lz) * sy + j - ly) * sx + i - lx] != 0
    }

    /// Every set voxel's `(i, j, k)` in index order (`k`, then `j`, then
    /// `i`), as a walk over the whole-volume mask meets them.
    pub fn for_each_set(&self, mut f: impl FnMut(usize, usize, usize)) {
        let [sx, sy, sz] = self.size;
        for k in 0..sz {
            for j in 0..sy {
                let row = &self.boxed[(k * sy + j) * sx..(k * sy + j + 1) * sx];
                for (i, &v) in row.iter().enumerate() {
                    if v != 0 {
                        f(self.lo[0] + i, self.lo[1] + j, self.lo[2] + k);
                    }
                }
            }
        }
    }

    /// The rows of the box: for each `(j, k)` of the box, the whole-volume
    /// index of its first voxel and its bytes.
    pub fn rows(&self) -> impl Iterator<Item = (usize, &[u8])> + '_ {
        let [nx, ny, _] = self.dims;
        let [sx, sy, sz] = self.size;
        (0..sz).flat_map(move |k| {
            (0..sy).map(move |j| {
                let at = ((self.lo[2] + k) * ny + self.lo[1] + j) * nx + self.lo[0];
                let from = (k * sy + j) * sx;
                (at, &self.boxed[from..from + sx])
            })
        })
    }

    /// The whole-volume mask.
    pub fn mask(&self) -> Vec<u8> {
        let [nx, ny, nz] = self.dims;
        let mut mask = vec![0u8; nx * ny * nz];
        for (at, row) in self.rows() {
            mask[at..at + row.len()].copy_from_slice(row);
        }
        mask
    }
}

/// A [`Propagated`] kept with its mask cut down to the box it landed in.
///
/// A run over a 4D group holds every structure on every phase until it is
/// filed at the end, and at one byte a voxel that is the whole CT per
/// structure per phase: 30 structures on 10 phases of a 512² study are
/// 12 GB, for masks that fill a few per cent of their volume. Packed, each
/// holds its box; [`Self::unpack`] gives the whole-volume result back, one
/// structure at a time, when it is filed. The numbers are fields, as on
/// [`Propagated`]; the mask is only reachable through `unpack`, so nothing
/// can read a packed one as if it were whole. [`propagate_packed`] makes
/// them without the whole-volume mask ever existing.
#[derive(Clone)]
pub struct PackedItem {
    pub name: String,
    pub color: [u8; 3],
    pub voxels: usize,
    pub source_cm3: f64,
    pub result_cm3: f64,
    pub mapped_cm3: f64,
    pub source_surface_cm3: Option<f64>,
    pub rigid_residual_mm: Option<f64>,
    boxed: BoxedMask,
}

impl PackedItem {
    /// Keep `item`, whose mask is on a lattice of `dims`, as its box.
    pub fn pack(item: Propagated, dims: [usize; 3]) -> PackedItem {
        let boxed = BoxedMask::pack(&item.mask, dims);
        PackedItem::with_box(item, boxed)
    }

    /// `item`'s numbers with `boxed` as its mask (whatever `item.mask`
    /// holds is dropped).
    pub fn with_box(item: Propagated, boxed: BoxedMask) -> PackedItem {
        PackedItem {
            name: item.name,
            color: item.color,
            voxels: item.voxels,
            source_cm3: item.source_cm3,
            result_cm3: item.result_cm3,
            mapped_cm3: item.mapped_cm3,
            source_surface_cm3: item.source_surface_cm3,
            rigid_residual_mm: item.rigid_residual_mm,
            boxed,
        }
    }

    /// The mask as its box.
    pub fn boxed(&self) -> &BoxedMask {
        &self.boxed
    }

    /// The mask as its box, the numbers let go.
    pub fn into_boxed(self) -> BoxedMask {
        self.boxed
    }

    /// The whole-volume mask.
    pub fn mask(&self) -> Vec<u8> {
        self.boxed.mask()
    }

    /// The result as it came out of [`propagate`].
    pub fn unpack(&self) -> Propagated {
        Propagated {
            name: self.name.clone(),
            color: self.color,
            mask: self.mask(),
            voxels: self.voxels,
            source_cm3: self.source_cm3,
            result_cm3: self.result_cm3,
            mapped_cm3: self.mapped_cm3,
            source_surface_cm3: self.source_surface_cm3,
            rigid_residual_mm: self.rigid_residual_mm,
        }
    }

    /// Unpacked, finished as `finish` asks on `grid`, packed again: one
    /// whole-volume mask at a time.
    pub fn finish(&mut self, finish: &Finish, grid: &Grid, sink: &dyn ProgressSink) {
        if finish.is_none() || self.voxels == 0 {
            return;
        }
        let mut item = self.unpack();
        finish.apply(&mut item, grid, sink);
        *self = PackedItem::pack(item, grid.dims);
    }
}

impl Propagated {
    /// `liver: 1642.318 cm³ ▶ 1701.052 cm³ (+3.576 %)`.
    pub fn summary(&self) -> String {
        let change = if self.source_cm3 > 1e-9 {
            100.0 * (self.result_cm3 - self.source_cm3) / self.source_cm3
        } else {
            0.0
        };
        let rigid = match self.rigid_residual_mm {
            Some(r) => format!(", carried rigidly, {r:.1} mm of deformation left out"),
            None => String::new(),
        };
        format!(
            "{}: {:.2} cm³ ▶ {:.2} cm³ ({:+.2} %){rigid}",
            self.name, self.source_cm3, self.result_cm3, change
        )
    }
}

/// The destination → source mapping, sampled on a lattice in destination
/// voxel coordinates and interpolated in between.
struct MapCache {
    /// First destination voxel the lattice covers.
    lo: [usize; 3],
    /// Node spacing in destination voxels.
    step: [usize; 3],
    dims: [usize; 3],
    /// Source patient position of each node.
    nodes: Vec<Vec3>,
}

impl MapCache {
    /// Node spacing in destination voxels for nodes about `node_mm` apart.
    fn step(dst: &Volume, node_mm: f64) -> [usize; 3] {
        [0, 1, 2].map(|a| ((node_mm / dst.spacing[a]).round() as usize).max(1))
    }

    /// The lattice box that brackets every point within half a voxel of the
    /// destination voxel box `lo..=hi`: its first node (a multiple of the
    /// step) and its node counts.
    ///
    /// The nodes sit on one lattice anchored at voxel 0, whatever the box.
    /// So a point is interpolated between the same eight nodes, holding the
    /// same values, in any cache whose box brackets it - which is what lets
    /// several structures share one cache without a voxel of any of them
    /// landing differently than with a cache of its own.
    fn lattice(step: [usize; 3], lo: [usize; 3], hi: [usize; 3]) -> ([usize; 3], [usize; 3]) {
        let mut first = [0usize; 3];
        let mut dims = [2usize; 3];
        for a in 0..3 {
            // A node at or below `lo - 1`: the sub-points of the first voxel
            // reach half a voxel below it.
            first[a] = lo[a].saturating_sub(1) / step[a] * step[a];
            // +2: one node past the far edge, so every voxel is bracketed.
            dims[a] = (hi[a] - first[a]) / step[a] + 2;
        }
        (first, dims)
    }

    /// How many nodes [`Self::build`] evaluates for the box `lo..=hi`.
    fn nodes_for(step: [usize; 3], lo: [usize; 3], hi: [usize; 3]) -> usize {
        let (_, dims) = Self::lattice(step, lo, hi);
        dims.iter().product()
    }

    /// Build the cache over the destination voxel box `lo..=hi`.
    fn build(
        dst: &Volume,
        lo: [usize; 3],
        hi: [usize; 3],
        map: &(dyn Fn(Vec3) -> Vec3 + Sync),
        node_mm: f64,
    ) -> MapCache {
        let step = Self::step(dst, node_mm);
        let (lo, dims) = Self::lattice(step, lo, hi);
        let [nx, ny, nz] = dims;
        let nodes: Vec<Vec3> = (0..nz)
            .into_par_iter()
            .flat_map(|k| {
                let mut plane = Vec::with_capacity(nx * ny);
                for j in 0..ny {
                    for i in 0..nx {
                        let p = dst.voxel_to_patient(
                            (lo[0] + i * step[0]) as f64,
                            (lo[1] + j * step[1]) as f64,
                            (lo[2] + k * step[2]) as f64,
                        );
                        plane.push(map(p));
                    }
                }
                plane
            })
            .collect();
        MapCache {
            lo,
            step,
            dims,
            nodes,
        }
    }

    /// Source patient position of a destination point, in (fractional)
    /// destination voxel indices.
    #[inline]
    fn at(&self, i: f64, j: f64, k: f64) -> Vec3 {
        let u = [
            ((i - self.lo[0] as f64) / self.step[0] as f64).max(0.0),
            ((j - self.lo[1] as f64) / self.step[1] as f64).max(0.0),
            ((k - self.lo[2] as f64) / self.step[2] as f64).max(0.0),
        ];
        let i0 = (u[0] as usize).min(self.dims[0] - 2);
        let j0 = (u[1] as usize).min(self.dims[1] - 2);
        let k0 = (u[2] as usize).min(self.dims[2] - 2);
        let (fu, fv, fw) = (u[0] - i0 as f64, u[1] - j0 as f64, u[2] - k0 as f64);
        let idx =
            |i: usize, j: usize, k: usize| self.nodes[i + self.dims[0] * (j + self.dims[1] * k)];
        let lerp = |a: Vec3, b: Vec3, t: f64| a * (1.0 - t) + b * t;
        let c00 = lerp(idx(i0, j0, k0), idx(i0 + 1, j0, k0), fu);
        let c10 = lerp(idx(i0, j0 + 1, k0), idx(i0 + 1, j0 + 1, k0), fu);
        let c01 = lerp(idx(i0, j0, k0 + 1), idx(i0 + 1, j0, k0 + 1), fu);
        let c11 = lerp(idx(i0, j0 + 1, k0 + 1), idx(i0 + 1, j0 + 1, k0 + 1), fu);
        lerp(lerp(c00, c10, fv), lerp(c01, c11, fv), fw)
    }
}

/// Trilinear sample of a binary mask at fractional source voxel indices.
#[inline]
fn sample_mask(mask: &[u8], dims: [usize; 3], v: [f64; 3]) -> f32 {
    let [nx, ny, nz] = dims;
    if v[0] < 0.0 || v[1] < 0.0 || v[2] < 0.0 {
        return 0.0;
    }
    let (i0, j0, k0) = (v[0] as usize, v[1] as usize, v[2] as usize);
    if i0 + 1 >= nx || j0 + 1 >= ny || k0 + 1 >= nz {
        return 0.0;
    }
    let (fu, fv, fw) = (
        (v[0] - i0 as f64) as f32,
        (v[1] - j0 as f64) as f32,
        (v[2] - k0 as f64) as f32,
    );
    let at = |i: usize, j: usize, k: usize| mask[k * nx * ny + j * nx + i] as f32;
    let c00 = at(i0, j0, k0) + (at(i0 + 1, j0, k0) - at(i0, j0, k0)) * fu;
    let c10 = at(i0, j0 + 1, k0) + (at(i0 + 1, j0 + 1, k0) - at(i0, j0 + 1, k0)) * fu;
    let c01 = at(i0, j0, k0 + 1) + (at(i0 + 1, j0, k0 + 1) - at(i0, j0, k0 + 1)) * fu;
    let c11 = at(i0, j0 + 1, k0 + 1) + (at(i0 + 1, j0 + 1, k0 + 1) - at(i0, j0 + 1, k0 + 1)) * fu;
    let c0 = c00 + (c10 - c00) * fv;
    let c1 = c01 + (c11 - c01) * fv;
    c0 + (c1 - c0) * fw
}

/// Points of a structure the rigid fit is made on, at most.
const RIGID_FIT_POINTS: usize = 4000;

/// The rigid body that best explains `to_dst` over the structure `mask` on
/// `src` (orthogonal Procrustes on its voxel centres), as a destination →
/// source mapping, with the RMS distance between the two over the
/// structure, mm. `None` for an empty mask.
fn rigid_fit_over(
    src: &Volume,
    mask: &[u8],
    to_dst: &(dyn Fn(Vec3) -> Vec3 + Sync),
) -> Option<(crate::registration::RigidTransform, f64)> {
    let n = crate::morphology::count_set(mask);
    if n == 0 {
        return None;
    }
    let stride = n.div_ceil(RIGID_FIT_POINTS);
    let [nx, ny, _] = src.dims;
    let at: Vec<Vec3> = mask
        .iter()
        .enumerate()
        .filter(|(_, &m)| m != 0)
        .step_by(stride)
        .map(|(i, _)| {
            src.voxel_to_patient(
                (i % nx) as f64,
                ((i / nx) % ny) as f64,
                (i / (nx * ny)) as f64,
            )
        })
        .collect();
    let lands: Vec<Vec3> = at.par_iter().map(|&q| to_dst(q)).collect();
    // Fitted destination → source: from where each point lands, back to
    // where it is.
    let fit = crate::registration::analysis::fit_rigid(&lands, &at);
    let centre = lands.iter().fold(Vec3::ZERO, |a, b| a + *b) * (1.0 / lands.len() as f64);
    let r = fit.rotation_deg.map(f64::to_radians);
    let t = fit.translation;
    Some((
        crate::registration::RigidTransform::new([r[0], r[1], r[2], t.x, t.y, t.z], centre),
        fit.residual_mm,
    ))
}

/// Spacing of the mapping cache's nodes, mm.
const NODE_MM: f64 = 3.0;

/// One structure of a [`propagate`] run, once its mapping is settled.
struct Plan<'a> {
    subject: &'a Subject,
    source_voxels: usize,
    /// The rigid body it is carried by instead of the transform
    /// ([`Subject::keep_shape`]), with the deformation that leaves out.
    fitted: Option<(crate::registration::RigidTransform, f64)>,
    /// The destination voxel box it can land in; `None` when it maps
    /// entirely outside the destination volume.
    landing: Option<([usize; 3], [usize; 3])>,
}

/// Where a structure whose source box is `slo..=shi` can land in the
/// destination, as a voxel box, or `None` when it maps entirely outside.
///
/// The eight corners of its box are mapped across, then a generous margin
/// kept: for a deformable transform the image of a box is not a box, and a
/// clipped structure is a silent error nobody would notice. The margin
/// covers what a deformable map does inside the box that its corners do not
/// show: a quarter of the box plus 20 mm. It is deliberately not the distance
/// the corners travelled - between two frames of reference that is the whole
/// patient, and the box would become the volume.
fn landing_box(
    src: &Volume,
    dst: &Volume,
    slo: [usize; 3],
    shi: [usize; 3],
    to_dst: &dyn Fn(Vec3) -> Vec3,
) -> Option<([usize; 3], [usize; 3])> {
    let (mut dlo, mut dhi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for ci in 0..8 {
        let c = src.voxel_to_patient(
            if ci & 1 == 0 { slo[0] } else { shi[0] } as f64,
            if ci & 2 == 0 { slo[1] } else { shi[1] } as f64,
            if ci & 4 == 0 { slo[2] } else { shi[2] } as f64,
        );
        let v = dst.patient_to_voxel(to_dst(c));
        for a in 0..3 {
            dlo[a] = dlo[a].min(v[a]);
            dhi[a] = dhi[a].max(v[a]);
        }
    }
    let mut lo = [0usize; 3];
    let mut hi = [0usize; 3];
    for a in 0..3 {
        let margin = 20.0 / dst.spacing[a] + 0.25 * (dhi[a] - dlo[a]) + 4.0;
        lo[a] = (dlo[a] - margin).max(0.0) as usize;
        hi[a] = ((dhi[a] + margin) as i64).clamp(0, dst.dims[a] as i64 - 1) as usize;
        if lo[a] > hi[a] {
            lo[a] = hi[a];
        }
    }
    if hi.iter().zip(&lo).any(|(h, l)| h <= l) {
        return None;
    }
    Some((lo, hi))
}

/// The smallest box holding all of `boxes`.
fn union_box(boxes: &[([usize; 3], [usize; 3])]) -> Option<([usize; 3], [usize; 3])> {
    let (first, rest) = boxes.split_first()?;
    Some(rest.iter().fold(*first, |(lo, hi), (l, h)| {
        (
            [0, 1, 2].map(|a| lo[a].min(l[a])),
            [0, 1, 2].map(|a| hi[a].max(h[a])),
        )
    }))
}

/// Carry `subjects` from `src` onto `dst` through `t`.
///
/// `use_inverse` says which way the transform runs relative to the two
/// volumes: the transform always maps *fixed* patient coordinates to
/// *moving* ones, so propagating onto the moving workspace needs its inverse
/// and propagating onto the fixed one does not.
pub fn propagate(
    src: &Volume,
    dst: &Volume,
    t: &Transform3,
    use_inverse: bool,
    subjects: &[Subject],
    sink: &dyn ProgressSink,
) -> Result<Vec<Propagated>> {
    let mut out = Vec::with_capacity(subjects.len());
    propagate_into(src, dst, t, use_inverse, subjects, sink, &mut |it| {
        out.push(it.unpack())
    })?;
    Ok(out)
}

/// [`propagate`], each result kept as its box from the start: no structure
/// is ever held as a whole-volume mask, which is what a run over a 4D
/// group (every structure on every phase) can afford. Unpacked, the items
/// are exactly what [`propagate`] gives.
pub fn propagate_packed(
    src: &Volume,
    dst: &Volume,
    t: &Transform3,
    use_inverse: bool,
    subjects: &[Subject],
    sink: &dyn ProgressSink,
) -> Result<Vec<PackedItem>> {
    let mut out = Vec::with_capacity(subjects.len());
    propagate_into(src, dst, t, use_inverse, subjects, sink, &mut |it| {
        out.push(it)
    })?;
    Ok(out)
}

/// The work of [`propagate`]: every structure handed to `emit` as it is
/// done, in the order of `subjects`.
fn propagate_into(
    src: &Volume,
    dst: &Volume,
    t: &Transform3,
    use_inverse: bool,
    subjects: &[Subject],
    sink: &dyn ProgressSink,
    emit: &mut dyn FnMut(PackedItem),
) -> Result<()> {
    if subjects.is_empty() {
        bail!("nothing selected to propagate");
    }
    // The landed voxels are kept as 32-bit indices.
    if dst.dims[0] * dst.dims[1] * dst.dims[2] > u32::MAX as usize {
        bail!("the destination volume is too large to propagate onto");
    }
    let src_vox_cm3 = src.voxel_cm3();
    let dst_vox_cm3 = dst.voxel_cm3();
    // Destination → source, and its opposite (used only to find the box).
    let to_src = move |p: Vec3| if use_inverse { t.unmap(p) } else { t.map(p) };
    let to_dst = move |p: Vec3| if use_inverse { t.map(p) } else { t.unmap(p) };

    // First, per structure: the mapping it is pulled along (the transform,
    // or its rigid fit over the structure) and where it lands.
    let mut plans: Vec<Plan> = Vec::with_capacity(subjects.len());
    for s in subjects {
        if sink.cancelled() {
            bail!(CANCELLED);
        }
        if s.mask.len() != src.dims[0] * src.dims[1] * src.dims[2] {
            continue;
        }
        let Some((slo, shi)) = crate::morphology::mask_bbox(&s.mask, src.dims) else {
            continue;
        };
        let fitted = if s.keep_shape {
            rigid_fit_over(src, &s.mask, &to_dst)
        } else {
            None
        };
        let landing = match &fitted {
            Some((r, _)) => landing_box(src, dst, slo, shi, &|p| r.unmap(p)),
            None => landing_box(src, dst, slo, shi, &to_dst),
        };
        plans.push(Plan {
            subject: s,
            source_voxels: crate::morphology::count_set(&s.mask),
            fitted,
            landing,
        });
    }

    // The structures pulled along the transform itself share one mapping
    // cache over all their boxes when that evaluates fewer nodes than a
    // cache each - forty organs of one abdomen overlap almost entirely, two
    // small targets at opposite ends of the scan do not. Every point maps
    // the same either way ([`MapCache::lattice`]).
    let step = MapCache::step(dst, NODE_MM);
    let shared_boxes: Vec<([usize; 3], [usize; 3])> = plans
        .iter()
        .filter(|p| p.fitted.is_none())
        .filter_map(|p| p.landing)
        .collect();
    let shared = union_box(&shared_boxes).filter(|&(lo, hi)| {
        let apart: usize = shared_boxes
            .iter()
            .map(|&(l, h)| MapCache::nodes_for(step, l, h))
            .sum();
        shared_boxes.len() > 1 && MapCache::nodes_for(step, lo, hi) < apart
    });
    let shared = match shared {
        Some((lo, hi)) => {
            sink.report(0.0, "Mapping the transform");
            Some(MapCache::build(dst, lo, hi, &to_src, NODE_MM))
        }
        None => None,
    };

    let n = plans.len();
    for (si, plan) in plans.iter().enumerate() {
        let s = plan.subject;
        if sink.cancelled() {
            bail!(CANCELLED);
        }
        sink.report(
            si as f32 / n as f32,
            &format!("Propagating {} ({}/{n})", s.name, si + 1),
        );
        let source_voxels = plan.source_voxels;
        let rigid_residual_mm = plan.fitted.as_ref().map(|(_, res)| *res);
        let Some((lo, hi)) = plan.landing else {
            // The structure maps entirely outside the destination volume.
            emit(PackedItem::with_box(
                Propagated {
                    name: s.name.clone(),
                    color: s.color,
                    mask: Vec::new(),
                    voxels: 0,
                    source_cm3: source_voxels as f64 * src_vox_cm3,
                    result_cm3: 0.0,
                    mapped_cm3: 0.0,
                    source_surface_cm3: s.surface_cm3,
                    rigid_residual_mm,
                },
                BoxedMask::empty(dst.dims),
            ));
            continue;
        };

        let own;
        let cache = match (&plan.fitted, &shared) {
            (None, Some(shared)) => shared,
            (Some((r, _)), _) => {
                own = MapCache::build(dst, lo, hi, &|p| r.map(p), NODE_MM);
                &own
            }
            (None, None) => {
                own = MapCache::build(dst, lo, hi, &to_src, NODE_MM);
                &own
            }
        };
        let [dnx, dny, _] = dst.dims;
        let src_dims = src.dims;
        let src_mask = &s.mask;
        // Sub-points per axis: enough that a source voxel is not skipped
        // over, capped so a 512³ box stays affordable.
        let sub = [0, 1, 2]
            .map(|a| ((dst.spacing[a] / src.spacing[a]).round() as usize).clamp(1, MAX_SUBSAMPLES));
        let offsets = subpoint_offsets(sub);
        let weight = 1.0 / offsets.len() as f32;
        // Occupancy of every destination voxel in the box, as (voxel, o).
        let rows: Vec<Vec<(u32, f32)>> = (lo[2]..=hi[2])
            .into_par_iter()
            .map(|k| {
                let mut plane = Vec::new();
                for j in lo[1]..=hi[1] {
                    for i in lo[0]..=hi[0] {
                        let mut o = 0.0f32;
                        for d in &offsets {
                            let p = cache.at(i as f64 + d[0], j as f64 + d[1], k as f64 + d[2]);
                            let v = src.patient_to_voxel(p);
                            o += sample_mask(src_mask, src_dims, v);
                        }
                        let o = o * weight;
                        if o > 0.0 {
                            plane.push(((k * dnx * dny + j * dnx + i) as u32, o));
                        }
                    }
                }
                plane
            })
            .collect();
        let mut cells: Vec<(u32, f32)> = rows.into_iter().flatten().collect();
        let mapped_voxels: f64 = cells.iter().map(|(_, o)| *o as f64).sum();
        // Fill with the most-occupied voxels until the mapped volume is held.
        // Only which cells are kept matters, not their order among
        // themselves, so a selection does it in linear time instead of a
        // sort (a body outline is millions of cells). The order is total
        // (the voxel index breaks ties), so the kept set is exactly the
        // first `keep` of the sorted list.
        let keep = (mapped_voxels.round() as usize).min(cells.len());
        let by_occupancy = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if keep > 0 && keep < cells.len() {
            cells.select_nth_unstable_by(keep - 1, by_occupancy);
        }
        // Every cell is a different voxel, so the kept ones are the count.
        let kept: Vec<u32> = cells[..keep].iter().map(|&(idx, _)| idx).collect();
        drop(cells);
        let voxels = kept.len();
        emit(PackedItem::with_box(
            Propagated {
                name: s.name.clone(),
                color: s.color,
                mask: Vec::new(),
                voxels,
                source_cm3: source_voxels as f64 * src_vox_cm3,
                result_cm3: voxels as f64 * dst_vox_cm3,
                mapped_cm3: mapped_voxels * dst_vox_cm3,
                source_surface_cm3: s.surface_cm3,
                rigid_residual_mm,
            },
            BoxedMask::from_cells(&kept, dst.dims),
        ));
    }
    sink.report(1.0, "done");
    Ok(())
}

/// Carry a mask from one lattice to another through a transform, taking
/// each destination voxel's value from the nearest source voxel.
///
/// What *Transfer by relationship* places a target with (a shift from one
/// reference structure to another) and what a typed matrix does to it.
///
/// The bounding box is mapped forward to find the destination box worth
/// filling; every voxel of that box is then mapped *back* and takes the
/// value it lands on, which is what keeps the result free of holes whatever
/// the two spacings are. A pure shift and a hand-typed matrix are the same
/// operation here, and go through the same code.
pub fn carry_mask(mask: &[u8], from: &Grid, to: &Grid, t: &Transform3) -> Vec<u8> {
    let [nx, ny, nz] = to.dims;
    let mut out = vec![0u8; nx * ny * nz];
    // Bounding box of the source mask, in source voxels.
    let [sx, sy, sz] = from.dims;
    let (mut lo, mut hi) = ([usize::MAX; 3], [0usize; 3]);
    for k in 0..sz {
        for j in 0..sy {
            for i in 0..sx {
                if mask[k * sx * sy + j * sx + i] != 0 {
                    let v = [i, j, k];
                    for a in 0..3 {
                        lo[a] = lo[a].min(v[a]);
                        hi[a] = hi[a].max(v[a]);
                    }
                }
            }
        }
    }
    if lo[0] == usize::MAX {
        return out;
    }
    // The eight translated corners, in destination voxels, give the
    // destination box to fill (padded a voxel for rounding).
    let (mut dlo, mut dhi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for &ci in &[lo[0], hi[0]] {
        for &cj in &[lo[1], hi[1]] {
            for &ck in &[lo[2], hi[2]] {
                let p = t.map(from.voxel_to_patient(ci as f64, cj as f64, ck as f64));
                let v = to.patient_to_voxel(p);
                for a in 0..3 {
                    dlo[a] = dlo[a].min(v[a]);
                    dhi[a] = dhi[a].max(v[a]);
                }
            }
        }
    }
    let clamp = |v: f64, n: usize| (v.max(0.0) as usize).min(n.saturating_sub(1));
    let (blo, bhi) = (
        [
            clamp(dlo[0].floor() - 1.0, nx),
            clamp(dlo[1].floor() - 1.0, ny),
            clamp(dlo[2].floor() - 1.0, nz),
        ],
        [
            clamp(dhi[0].ceil() + 1.0, nx),
            clamp(dhi[1].ceil() + 1.0, ny),
            clamp(dhi[2].ceil() + 1.0, nz),
        ],
    );
    for k in blo[2]..=bhi[2] {
        for j in blo[1]..=bhi[1] {
            for i in blo[0]..=bhi[0] {
                let p = t.unmap(to.voxel_to_patient(i as f64, j as f64, k as f64));
                let v = from.patient_to_voxel(p);
                let (si, sj, sk) = (v[0].round(), v[1].round(), v[2].round());
                if si < 0.0 || sj < 0.0 || sk < 0.0 {
                    continue;
                }
                let (si, sj, sk) = (si as usize, sj as usize, sk as usize);
                if si >= sx || sj >= sy || sk >= sz {
                    continue;
                }
                if mask[sk * sx * sy + sj * sx + si] != 0 {
                    out[k * nx * ny + j * nx + i] = 1;
                }
            }
        }
    }
    out
}

/// What is done to a propagated mask after it lands: a structure that
/// arrives as a cloud of pieces (an ablation map exported voxel by voxel, a
/// contour carried onto a coarser lattice) can be closed into one surface
/// and, if wanted, filled into one solid.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Finish {
    /// Morphological closing radius, mm: gaps narrower than twice this are
    /// bridged. 0 leaves the mask as it landed.
    pub close_mm: f64,
    /// Fill the interior afterwards (slice by slice, so a shell becomes a
    /// solid and a solid stays one).
    pub fill: bool,
    /// Carry the structures rigidly ([`Subject::keep_shape`]) - not
    /// something done after landing, but chosen beside it, so it travels
    /// with the rest of how a run lands its structures. The workflows set
    /// it on their subjects; an anchor that is the run's own check follows
    /// the transform regardless.
    pub keep_shape: bool,
}

impl Finish {
    /// Is nothing done to the masks once they have landed? (Keeping the
    /// shape is how they land, not something done afterwards.)
    pub fn is_none(&self) -> bool {
        self.close_mm <= 0.0 && !self.fill
    }

    /// `closed 2 mm, filled`, `shape kept`.
    pub fn describe(&self) -> String {
        let mut parts = Vec::new();
        if self.keep_shape {
            parts.push("shape kept".to_string());
        }
        if self.close_mm > 0.0 {
            parts.push(format!("closed {:.0} mm", self.close_mm));
        }
        if self.fill {
            parts.push("filled".into());
        }
        if parts.is_empty() {
            "as landed".into()
        } else {
            parts.join(", ")
        }
    }

    /// Mark `subjects` to be carried as this asks.
    pub fn carry(&self, subjects: &mut [Subject]) {
        for s in subjects {
            s.keep_shape |= self.keep_shape;
        }
    }

    /// Apply to a landed structure on `grid`, updating its voxel count and
    /// filed volume; the mapped volume stays what the transform made of it.
    ///
    /// Closing a *cloud* is not the textbook closing: dilation then erosion
    /// by the same ball gives two nearby points back as two points, since
    /// the ball never fits between them. So the pieces are dilated by the
    /// radius (which joins everything closer than twice it) and eroded by
    /// half of it, leaving one surface about a radius thicker than the
    /// cloud was. With `fill` the interior is filled between the two, and
    /// the erosion is the full radius: the solid's surface comes back to
    /// where the cloud was.
    pub fn apply(&self, item: &mut Propagated, grid: &Grid, sink: &dyn ProgressSink) {
        use crate::morphology as morph;
        if self.is_none() || item.voxels == 0 {
            return;
        }
        let (dims, spacing) = (grid.dims, grid.spacing);
        let axis = grid.canonical_axes().0[0];
        if self.close_mm > 0.0 {
            sink.report(0.0, "Closing gaps");
            let r = self.close_mm;
            let mut m = morph::dilate_mm(&item.mask, dims, spacing, r);
            if self.fill {
                sink.report(0.4, "Filling");
                morph::fill_holes_2d(&mut m, dims, axis);
            }
            let back = if self.fill { r } else { 0.5 * r };
            let eroded = morph::erode_mm(&m, dims, spacing, back);
            // The erosion must not lose what landed: the cloud itself stays.
            let original = std::mem::take(&mut item.mask);
            item.mask = eroded
                .iter()
                .zip(&original)
                .map(|(&e, &o)| u8::from(e != 0 || o != 0))
                .collect();
        } else if self.fill {
            sink.report(0.0, "Filling");
            morph::fill_holes_2d(&mut item.mask, dims, axis);
        }
        item.voxels = crate::morphology::count_set(&item.mask);
        item.result_cm3 = item.voxels as f64 * grid.voxel_cm3();
    }

    /// Apply to every landed structure.
    pub fn apply_all(&self, items: &mut [Propagated], grid: &Grid, sink: &dyn ProgressSink) {
        for it in items {
            self.apply(it, grid, sink);
        }
    }
}

/// Sub-points per axis a destination voxel is sampled at, at most.
const MAX_SUBSAMPLES: usize = 4;

/// The offsets (in destination voxel units, about the centre) of a voxel's
/// sub-points: `sub[a]` evenly spaced along axis `a`, centred, so one point
/// per axis is the voxel centre and the pattern never touches the faces.
fn subpoint_offsets(sub: [usize; 3]) -> Vec<[f64; 3]> {
    let axis =
        |n: usize| -> Vec<f64> { (0..n).map(|i| (i as f64 + 0.5) / n as f64 - 0.5).collect() };
    let (xs, ys, zs) = (axis(sub[0]), axis(sub[1]), axis(sub[2]));
    let mut out = Vec::with_capacity(sub[0] * sub[1] * sub[2]);
    for &z in &zs {
        for &y in &ys {
            for &x in &xs {
                out.push([x, y, z]);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::Quiet;
    use crate::registration::RigidTransform;

    fn vol(dims: [usize; 3], spacing: f64, origin: Vec3) -> Volume {
        Volume {
            rescale: crate::volume::Rescale::IDENTITY,
            data: vec![0i16; dims[0] * dims[1] * dims[2]],
            dims,
            spacing: [spacing; 3],
            origin,
            row_dir: Vec3::new(1.0, 0.0, 0.0),
            col_dir: Vec3::new(0.0, 1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            frame_of_reference_uid: String::new(),
            min_value: 0,
            max_value: 1,
        }
    }

    /// A solid ball of radius `r` mm about `c`, on `v`'s grid.
    fn ball(v: &Volume, c: Vec3, r: f64) -> Vec<u8> {
        let [nx, ny, nz] = v.dims;
        let mut m = vec![0u8; nx * ny * nz];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let p = v.voxel_to_patient(i as f64, j as f64, k as f64);
                    if (p - c).length() <= r {
                        m[k * nx * ny + j * nx + i] = 1;
                    }
                }
            }
        }
        m
    }

    /// A structure carried with its shape kept goes where the transform
    /// takes it and keeps its volume, where the transform itself would
    /// have shrunk it to half; the report says how much deformation was
    /// left out.
    #[test]
    fn a_structure_carried_with_its_shape_kept_keeps_its_volume() {
        use crate::registration::Mat4;
        let src = vol([48, 48, 48], 1.0, Vec3::ZERO);
        let dst = vol([48, 48, 48], 1.0, Vec3::ZERO);
        let c = Vec3::new(20.0, 22.0, 24.0);
        let mask = ball(&src, c, 8.0);
        // Destination -> source: a scale by 1.25 about (24, 24, 24) and a
        // shift, so the ball lands 0.8 times the size (half the volume).
        let (o, k) = (24.0, 1.25);
        let m = Mat4([
            [k, 0.0, 0.0, o * (1.0 - k) + 1.0],
            [0.0, k, 0.0, o * (1.0 - k) - 2.0],
            [0.0, 0.0, k, o * (1.0 - k)],
            [0.0, 0.0, 0.0, 1.0],
        ]);
        let t = Transform3::from_matrix(m, Vec3::ZERO);
        let run = |keep_shape: bool| {
            propagate(
                &src,
                &dst,
                &t,
                false,
                &[Subject {
                    name: "ball".into(),
                    color: [255, 0, 0],
                    mask: mask.clone(),
                    surface_cm3: None,
                    keep_shape,
                }],
                &Quiet,
            )
            .unwrap()
            .pop()
            .unwrap()
        };
        let grid = dst.grid();
        let centroid = |m: &[u8]| crate::motion::centroid_mm(m, &grid).unwrap();
        let deformed = run(false);
        let kept = run(true);
        let ratio = |it: &Propagated| it.result_cm3 / it.source_cm3;
        assert!(
            (ratio(&deformed) - 0.512).abs() < 0.05,
            "{}",
            ratio(&deformed)
        );
        assert!((ratio(&kept) - 1.0).abs() < 0.03, "{}", ratio(&kept));
        assert!(deformed.rigid_residual_mm.is_none());
        // The rigid body leaves out the scale: points 4 mm from the centre
        // on average, a fifth of that each.
        let res = kept.rigid_residual_mm.expect("reported");
        assert!(res > 0.5 && res < 1.5, "{res}");
        // Where the transform took it, within a voxel.
        let d = centroid(&kept.mask) - centroid(&deformed.mask);
        assert!(d.length() < 1.0, "{d:?}");
        assert!(kept.summary().contains("carried rigidly"));
    }

    #[test]
    fn a_translation_carries_a_structure_by_exactly_that_much() {
        let dims = [40, 40, 40];
        let src = vol(dims, 2.0, Vec3::new(-40.0, -40.0, -40.0));
        let dst = vol(dims, 2.0, Vec3::new(-40.0, -40.0, -40.0));
        let centre = Vec3::new(0.0, 0.0, 0.0);
        let mask = ball(&src, centre, 12.0);
        let shift = Vec3::new(6.0, -4.0, 2.0);
        // fixed → moving is a shift; src is the fixed workspace, dst the moving
        // one, so the propagation runs through the inverse.
        let t = Transform3::rigid_only(RigidTransform::new(
            [0.0, 0.0, 0.0, shift.x, shift.y, shift.z],
            Vec3::ZERO,
        ));
        let out = propagate(
            &src,
            &dst,
            &t,
            true,
            &[Subject {
                name: "ball".into(),
                color: [255, 0, 0],
                mask,
                surface_cm3: None,
                keep_shape: false,
            }],
            &Quiet,
        )
        .unwrap();
        assert_eq!(out.len(), 1);
        let p = &out[0];
        assert!(p.voxels > 0);
        // A rigid transform preserves volume, so the two must agree closely.
        assert!(
            (p.result_cm3 - p.source_cm3).abs() < 0.06 * p.source_cm3,
            "{}",
            p.summary()
        );
        // The propagated ball must be centred on the shifted centre.
        let [nx, ny, _] = dst.dims;
        let mut sum = Vec3::ZERO;
        let mut n = 0.0;
        for (o, &v) in p.mask.iter().enumerate() {
            if v == 0 {
                continue;
            }
            let k = o / (nx * ny);
            let rem = o - k * nx * ny;
            sum = sum + dst.voxel_to_patient((rem % nx) as f64, (rem / nx) as f64, k as f64);
            n += 1.0;
        }
        let got = sum * (1.0 / n);
        assert!(
            (got - (centre + shift)).length() < 0.5,
            "centre {got:?} vs {:?}",
            centre + shift
        );
    }

    #[test]
    fn a_cloud_of_millimetre_cubes_keeps_its_volume_on_a_coarse_lattice() {
        // The STAR case: an ablation map exported as 1 mm cubes on a 0.5 mm
        // cardiac CT, carried onto a 4DCT at 1.2 x 1.2 x 2 mm. Centre
        // sampling lost four fifths of it; the occupancy fill must not.
        let src = Volume {
            spacing: [0.5; 3],
            ..vol([80, 80, 80], 0.5, Vec3::new(-20.0, -20.0, -20.0))
        };
        let mut dst = vol([40, 40, 24], 1.2, Vec3::new(-24.0, -24.0, -24.0));
        dst.spacing = [1.2, 1.2, 2.0];
        let [nx, ny, nz] = src.dims;
        let mut mask = vec![0u8; nx * ny * nz];
        // A pseudo-random cloud of 1 mm cubes (2 x 2 x 2 source voxels) at
        // integer-millimetre positions, none touching.
        let mut seed = 12345u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut cubes = 0;
        while cubes < 150 {
            let cx = 2 * (4 + (next() % 32) as usize);
            let cy = 2 * (4 + (next() % 32) as usize);
            let cz = 2 * (4 + (next() % 32) as usize);
            let free = (0..3).all(|dz| {
                (0..3).all(|dy| {
                    (0..3).all(|dx| mask[(cz + dz) * nx * ny + (cy + dy) * nx + cx + dx] == 0)
                })
            });
            if !free {
                continue;
            }
            for dz in 0..2 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        mask[(cz + dz) * nx * ny + (cy + dy) * nx + cx + dx] = 1;
                    }
                }
            }
            cubes += 1;
        }
        let t = Transform3::rigid_only(RigidTransform::identity(Vec3::ZERO));
        let out = propagate(
            &src,
            &dst,
            &t,
            false,
            &[Subject {
                name: "cloud".into(),
                color: [255, 0, 0],
                mask,
                surface_cm3: None,
                keep_shape: false,
            }],
            &Quiet,
        )
        .unwrap();
        let p = &out[0];
        eprintln!("{}  (mapped {:.3} cm³)", p.summary(), p.mapped_cm3);
        assert!(
            (p.mapped_cm3 - p.source_cm3).abs() < 0.1 * p.source_cm3,
            "the occupancies sum to the source volume: {} vs {}",
            p.mapped_cm3,
            p.source_cm3
        );
        assert!(
            (p.result_cm3 - p.source_cm3).abs() < 0.15 * p.source_cm3,
            "the filed mask keeps the volume: {}",
            p.summary()
        );
    }

    #[test]
    fn a_landed_cloud_can_be_closed_into_one_surface_and_filled() {
        // A spherical shell sampled as separate dots on a coarse lattice:
        // closing joins the dots into one surface, filling makes a solid.
        let dst = vol([40, 40, 40], 1.5, Vec3::new(-30.0, -30.0, -30.0));
        let [nx, ny, nz] = dst.dims;
        let mut mask = vec![0u8; nx * ny * nz];
        let mut dots = 0;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let p = dst.voxel_to_patient(i as f64, j as f64, k as f64);
                    let r = p.length();
                    // The shell, every other voxel of it: a cloud.
                    if (r - 15.0).abs() < 0.8 && (i + j + k) % 2 == 0 {
                        mask[k * nx * ny + j * nx + i] = 1;
                        dots += 1;
                    }
                }
            }
        }
        let grid = dst.grid();
        let mut item = Propagated {
            name: "shell".into(),
            color: [255, 0, 0],
            mask,
            voxels: dots,
            source_cm3: 0.0,
            result_cm3: 0.0,
            mapped_cm3: 0.0,
            source_surface_cm3: None,
            rigid_residual_mm: None,
        };
        let pieces = crate::morphology::components(&item.mask, dst.dims).len();
        assert!(pieces > 50, "a cloud to begin with: {pieces} pieces");
        // Dots 2.1 mm apart on 1.5 mm voxels: a 3 mm radius joins them.
        let mut surface = Propagated {
            name: item.name.clone(),
            color: item.color,
            mask: item.mask.clone(),
            voxels: item.voxels,
            source_cm3: 0.0,
            result_cm3: 0.0,
            mapped_cm3: 0.0,
            source_surface_cm3: None,
            rigid_residual_mm: None,
        };
        Finish {
            close_mm: 3.0,
            fill: false,
            ..Finish::default()
        }
        .apply(&mut surface, &grid, &Quiet);
        let closed = crate::morphology::components(&surface.mask, dst.dims).len();
        assert_eq!(closed, 1, "closing joins the dots into one surface");
        assert!(
            surface.voxels > dots && surface.voxels < 6 * dots,
            "a surface a few millimetres thick, not a ball: {} from {dots} dots",
            surface.voxels
        );
        // Closed and filled in one go: a solid whose surface is where the
        // cloud was, so its volume is the ball's.
        Finish {
            close_mm: 3.0,
            fill: true,
            ..Finish::default()
        }
        .apply(&mut item, &grid, &Quiet);
        let ball = 4.0 / 3.0 * std::f64::consts::PI * 15.0f64.powi(3) / 1000.0;
        assert_eq!(crate::morphology::components(&item.mask, dst.dims).len(), 1);
        assert!(
            (item.result_cm3 - ball).abs() < 0.2 * ball,
            "filled to a solid ball: {:.1} cm³ vs {ball:.1}",
            item.result_cm3
        );
    }

    /// A packed result gives back exactly the mask it was packed from, and
    /// keeps only its box.
    #[test]
    fn a_packed_result_unpacks_to_the_same_mask() {
        let v = vol([30, 20, 12], 1.0, Vec3::ZERO);
        let mut mask = ball(&v, Vec3::new(9.0, 7.0, 5.0), 3.5);
        mask[(11 * 20 + 19) * 30 + 29] = 1; // the far corner as well
        let item = |mask: Vec<u8>| Propagated {
            name: "x".into(),
            color: [1, 2, 3],
            voxels: crate::morphology::count_set(&mask),
            mask,
            source_cm3: 1.0,
            result_cm3: 2.0,
            mapped_cm3: 3.0,
            source_surface_cm3: Some(4.0),
            rigid_residual_mm: None,
        };
        let packed = PackedItem::pack(item(mask.clone()), v.dims);
        assert!(packed.mask() == mask);
        let back = packed.unpack();
        assert!(back.mask == mask);
        assert_eq!((back.voxels, back.mapped_cm3), (packed.voxels, 3.0));

        let small = ball(&v, Vec3::new(9.0, 7.0, 5.0), 3.5);
        let packed = PackedItem::pack(item(small.clone()), v.dims);
        assert!(
            packed.boxed.boxed.len() < small.len() / 10,
            "only the box is kept"
        );
        assert!(packed.mask() == small);

        let empty = PackedItem::pack(item(vec![0; small.len()]), v.dims);
        assert!(empty.boxed.boxed.is_empty() && empty.boxed.is_empty());
        assert_eq!(empty.mask(), vec![0; small.len()]);
    }

    /// A box made from the set voxels' indices is the box of the mask they
    /// make; its walks, its lookups and its count agree with that mask.
    #[test]
    fn a_box_from_cells_is_the_box_of_their_mask() {
        let dims = [23, 17, 11];
        let n = dims[0] * dims[1] * dims[2];
        for seed in 0..6u64 {
            let mut mask = vec![0u8; n];
            let mut cells = Vec::new();
            let mut x = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            for _ in 0..(seed as usize * 40 + 1) {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let c = (x >> 33) as usize % n;
                if mask[c] == 0 {
                    mask[c] = 1;
                    cells.push(c as u32);
                }
            }
            let packed = BoxedMask::pack(&mask, dims);
            let made = BoxedMask::from_cells(&cells, dims);
            assert_eq!(packed, made, "seed {seed}");
            assert_eq!(made.mask(), mask);
            assert_eq!(made.count(), cells.len());
            let mut walked = Vec::new();
            made.for_each_set(|i, j, k| walked.push(((k * dims[1] + j) * dims[0] + i) as u32));
            let mut sorted = cells.clone();
            sorted.sort_unstable();
            assert_eq!(walked, sorted);
            for k in 0..dims[2] {
                for j in 0..dims[1] {
                    for i in 0..dims[0] {
                        let o = (k * dims[1] + j) * dims[0] + i;
                        assert_eq!(made.get(i, j, k), mask[o] != 0);
                    }
                }
            }
            assert_eq!(made.bbox(), crate::morphology::mask_bbox(&mask, dims));
            // Read inside a box larger than the set voxels': the same.
            if let Some((lo, hi)) = made.bbox() {
                let wider_lo = lo.map(|v| v.saturating_sub(2));
                let wider_hi = [0, 1, 2].map(|a| (hi[a] + 3).min(dims[a] - 1));
                assert_eq!(
                    BoxedMask::pack_within(&mask, dims, wider_lo, wider_hi),
                    made
                );
                assert_eq!(BoxedMask::pack_within(&mask, dims, lo, hi), made);
            }
        }
        assert!(BoxedMask::from_cells(&[], dims).is_empty());
    }

    /// Packed from the start, a run's results unpack to exactly what the
    /// whole-volume run gives.
    #[test]
    fn packed_propagation_is_the_whole_volume_one_in_boxes() {
        let src = vol([40, 36, 24], 1.0, Vec3::ZERO);
        let dst = vol([44, 30, 20], 1.3, Vec3::new(-2.0, 1.5, 0.7));
        let t = Transform3 {
            rigid: RigidTransform::new(
                [0.05, -0.02, 0.04, 2.0, -1.0, 0.5],
                Vec3::new(20.0, 18.0, 12.0),
            ),
            warp: crate::registration::Warp::None,
            manual: None,
        };
        let subjects = vec![
            Subject {
                name: "a".into(),
                color: [1, 2, 3],
                mask: ball(&src, Vec3::new(15.0, 14.0, 10.0), 5.0),
                surface_cm3: None,
                keep_shape: false,
            },
            Subject {
                name: "far".into(),
                color: [4, 5, 6],
                mask: ball(&src, Vec3::new(2.0, 2.0, 2.0), 1.5),
                surface_cm3: Some(1.0),
                keep_shape: true,
            },
        ];
        let whole = propagate(&src, &dst, &t, false, &subjects, &Quiet).unwrap();
        let packed = propagate_packed(&src, &dst, &t, false, &subjects, &Quiet).unwrap();
        assert_eq!(whole.len(), packed.len());
        for (w, p) in whole.iter().zip(&packed) {
            assert!(w.mask == p.mask(), "{}", w.name);
            assert_eq!(w.voxels, p.voxels);
            assert_eq!(p.boxed().count(), p.voxels);
            assert_eq!(w.mapped_cm3.to_bits(), p.mapped_cm3.to_bits());
            assert_eq!(w.result_cm3.to_bits(), p.result_cm3.to_bits());
        }
    }

    /// Structures pulled along the transform share one mapping cache when
    /// that is cheaper; a structure lands exactly where it lands on its own,
    /// voxel for voxel, because the cache's nodes sit on one lattice
    /// whatever box it covers.
    #[test]
    fn structures_sharing_a_mapping_cache_land_exactly_as_alone() {
        use crate::registration::{BSplineTransform, Warp};
        // Large enough that the structures' boxes do not all reach the
        // volume's edges, so each has a lattice of its own to compare with.
        let src = vol([90, 90, 50], 1.0, Vec3::ZERO);
        let dst = vol([90, 90, 50], 1.0, Vec3::new(0.3, -0.2, 0.1));
        // A smooth, clearly non-affine warp: every control point pushed by
        // a different amount.
        let mut b = BSplineTransform::new(&dst, 12.0);
        for (i, c) in b.coeffs.iter_mut().enumerate() {
            *c = ((i * 7919 % 13) as f64 - 6.0) * 0.45;
        }
        let t = Transform3 {
            rigid: RigidTransform::new(
                [0.02, -0.01, 0.03, 1.5, -0.5, 0.8],
                Vec3::new(45.0, 45.0, 25.0),
            ),
            warp: Warp::BSpline(b),
            manual: None,
        };
        let subject = |name: &str, c: Vec3, r: f64| Subject {
            name: name.into(),
            color: [1, 2, 3],
            mask: ball(&src, c, r),
            surface_cm3: None,
            keep_shape: false,
        };
        let subjects = vec![
            subject("a", Vec3::new(30.0, 30.0, 20.0), 6.0),
            subject("b", Vec3::new(45.0, 40.0, 25.0), 7.5),
            subject("c", Vec3::new(38.0, 52.0, 22.0), 4.0),
        ];
        // The case under test: one cache for the three is the cheaper.
        let step = MapCache::step(&dst, NODE_MM);
        let boxes: Vec<_> = subjects
            .iter()
            .map(|s| {
                let (lo, hi) = crate::morphology::mask_bbox(&s.mask, src.dims).unwrap();
                landing_box(&src, &dst, lo, hi, &|p| t.unmap(p)).unwrap()
            })
            .collect();
        let (ulo, uhi) = union_box(&boxes).unwrap();
        let apart: usize = boxes
            .iter()
            .map(|&(l, h)| MapCache::nodes_for(step, l, h))
            .sum();
        assert!(MapCache::nodes_for(step, ulo, uhi) < apart, "shared");
        assert!(
            boxes.iter().any(|(l, _)| l[0] > 0 && l[1] > 0),
            "boxes off the edges"
        );
        let together = propagate(&src, &dst, &t, false, &subjects, &Quiet).unwrap();
        assert_eq!(together.len(), 3);
        for (s, t_all) in subjects.iter().zip(&together) {
            let alone = propagate(&src, &dst, &t, false, std::slice::from_ref(s), &Quiet)
                .unwrap()
                .remove(0);
            assert!(alone.voxels > 0, "{} landed", s.name);
            assert_eq!(alone.voxels, t_all.voxels, "{}", s.name);
            assert!(alone.mask == t_all.mask, "{}: the same voxels", s.name);
            assert_eq!(
                alone.mapped_cm3.to_bits(),
                t_all.mapped_cm3.to_bits(),
                "{}",
                s.name
            );
        }
    }

    #[test]
    fn the_direction_flag_decides_which_way_the_structure_travels() {
        let dims = [32, 32, 32];
        let src = vol(dims, 2.0, Vec3::new(-32.0, -32.0, -32.0));
        let dst = vol(dims, 2.0, Vec3::new(-32.0, -32.0, -32.0));
        let mask = ball(&src, Vec3::ZERO, 10.0);
        let shift = Vec3::new(8.0, 0.0, 0.0);
        let t = Transform3::rigid_only(RigidTransform::new(
            [0.0, 0.0, 0.0, shift.x, 0.0, 0.0],
            Vec3::ZERO,
        ));
        let subject = || {
            vec![Subject {
                name: "ball".into(),
                color: [0, 255, 0],
                mask: mask.clone(),
                surface_cm3: None,
                keep_shape: false,
            }]
        };
        let centroid = |m: &[u8]| {
            let [nx, ny, _] = dst.dims;
            let mut sum = Vec3::ZERO;
            let mut n = 0.0f64;
            for (o, &v) in m.iter().enumerate() {
                if v == 0 {
                    continue;
                }
                let k = o / (nx * ny);
                let rem = o - k * nx * ny;
                sum = sum + dst.voxel_to_patient((rem % nx) as f64, (rem / nx) as f64, k as f64);
                n += 1.0;
            }
            sum * (1.0 / n.max(1.0))
        };
        let fwd = propagate(&src, &dst, &t, true, &subject(), &Quiet).unwrap();
        let bwd = propagate(&src, &dst, &t, false, &subject(), &Quiet).unwrap();
        assert!((centroid(&fwd[0].mask).x - 8.0).abs() < 0.5);
        assert!((centroid(&bwd[0].mask).x + 8.0).abs() < 0.5);
    }

    #[test]
    fn a_structure_that_leaves_the_volume_comes_back_empty_not_wrong() {
        let dims = [24, 24, 24];
        let src = vol(dims, 2.0, Vec3::new(-24.0, -24.0, -24.0));
        let dst = vol(dims, 2.0, Vec3::new(-24.0, -24.0, -24.0));
        let mask = ball(&src, Vec3::ZERO, 8.0);
        // Half a metre away: nothing of it can land inside.
        let t = Transform3::rigid_only(RigidTransform::new(
            [0.0, 0.0, 0.0, 500.0, 0.0, 0.0],
            Vec3::ZERO,
        ));
        let out = propagate(
            &src,
            &dst,
            &t,
            true,
            &[Subject {
                name: "gone".into(),
                color: [1, 2, 3],
                mask,
                surface_cm3: None,
                keep_shape: false,
            }],
            &Quiet,
        )
        .unwrap();
        assert_eq!(out[0].voxels, 0);
        assert_eq!(out[0].result_cm3, 0.0);
        assert!(out[0].source_cm3 > 0.0);
        assert!(out[0].summary().contains("gone"));
        assert!(propagate(&src, &dst, &t, true, &[], &Quiet).is_err());
    }

    #[test]
    fn structures_cross_between_grids_of_different_spacing() {
        // The destination has its own geometry - a propagated contour has to
        // land on *its* voxels, not on a copy of the source lattice.
        let src = vol([40, 40, 40], 2.0, Vec3::new(-40.0, -40.0, -40.0));
        let dst = vol([27, 27, 27], 3.0, Vec3::new(-39.0, -39.0, -39.0));
        let mask = ball(&src, Vec3::new(4.0, -2.0, 6.0), 14.0);
        let t = Transform3::rigid_only(RigidTransform::identity(Vec3::ZERO));
        let out = propagate(
            &src,
            &dst,
            &t,
            true,
            &[Subject {
                name: "ball".into(),
                color: [9, 9, 9],
                mask,
                surface_cm3: None,
                keep_shape: false,
            }],
            &Quiet,
        )
        .unwrap();
        let p = &out[0];
        assert_eq!(p.mask.len(), 27 * 27 * 27);
        assert!(p.voxels > 0);
        assert!(
            (p.result_cm3 - p.source_cm3).abs() < 0.1 * p.source_cm3,
            "{}",
            p.summary()
        );
    }
}
