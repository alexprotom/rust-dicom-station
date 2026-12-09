//! Pure-Rust 3-D image registration.
//!
//! Two independent intensity-based engines and one geometric one, all
//! re-implemented natively so the application keeps a single-language,
//! dependency-light build:
//!
//! * [`elastix`] - the [elastix](https://elastix.dev) framework: multi-
//!   resolution Gaussian pyramids, *random coordinate* sampling, a mean-
//!   squared-difference metric, an Euler rigid transform and a cubic
//!   B-spline free-form deformation, all driven by the Adaptive Stochastic
//!   Gradient Descent optimizer of Klein et al. (IJCV 2009) - elastix's
//!   default. Stochastic, fast, tolerant of a poor starting point.
//! * [`plastimatch`] - the [plastimatch](https://plastimatch.org) B-spline
//!   registration of Shackleford et al.: centre-of-gravity alignment, then a
//!   *dense* cost over every eligible fixed voxel with the exact analytic
//!   gradient scattered onto the control lattice, a bending-energy
//!   regularizer, mean-squared error **or** Mattes mutual information, and a
//!   quasi-Newton (L-BFGS) optimizer with a line search. Deterministic,
//!   smoother, and the multi-modal option.
//! * [`landmark`] - plastimatch's `landmark_warp`: a radial-basis
//!   deformation interpolating paired points, with the thin-plate spline,
//!   Gaussian and Wendland kernels.
//! * [`shape`] - registration by structures: the surfaces of structures
//!   contoured on both images laid onto each other's signed distance maps
//!   (a rigid stage of its own, then optionally the B-spline engines on the
//!   maps). The voxel values take no part, so it aligns what the contours
//!   say whatever the two images measure.
//!
//! elastix and plastimatch are C++ / ITK toolboxes; nothing of either is
//! linked here. Parameter names mirror their vocabularies
//! (`NumberOfResolutions`, `MaximumNumberOfIterations`,
//! `NumberOfSpatialSamples`, `FinalGridSpacingInPhysicalUnits`;
//! `grid_spacing`, `young_modulus`, `max_its`) so a parameter file from
//! either toolbox reads across.
//!
//! Any of them can be restricted to a [`RegionMask`] - a structure or a
//! segmentation with a margin - which is what "register this tumour, not
//! the whole patient" means; see [`analysis`] for what comes back and
//! [`dvf`] for the vector field.
//!
//! Convention: the recovered transform maps **fixed-image patient
//! coordinates → moving-image patient coordinates** (the resampling
//! convention used by elastix, ITK and plastimatch alike).

pub mod analysis;
pub mod dvf;
pub mod elastix;
pub mod landmark;
pub mod markers;
pub mod metric2d;
pub mod mutual;
pub mod optim;
pub(crate) mod parzen;
pub mod planar;
pub mod plastimatch;
pub mod projective;
pub mod shape;

use std::sync::Arc;

use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::geometry::Vec3;
use crate::progress::Progress;
use crate::volume::Volume;

pub use analysis::{RegAnalysis, VectorStats};
pub use dvf::{FieldStyle, VectorField};
pub use landmark::{LandmarkKernel, LandmarkPair, LandmarkParams, RbfWarp};
pub use shape::{ShapeDof, ShapeLine, ShapeOutcome, ShapePair, ShapeReport, ShapeRequest};

// ---------------------------------------------------------------------------
// Methods, metrics and parameters
// ---------------------------------------------------------------------------

/// Which algorithm recovers the transform.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RegMethod {
    /// elastix Euler 6-DOF rigid, ASGD over stochastic samples.
    ElastixRigid,
    /// elastix rigid pre-alignment + cubic B-spline FFD, ASGD.
    ElastixBSpline,
    /// plastimatch B-spline: dense analytic gradient, bending-energy
    /// regularization, L-BFGS.
    PlastimatchBSpline,
    /// plastimatch `landmark_warp`: a radial-basis warp through paired
    /// points - no image intensities involved.
    PlastimatchLandmark,
    /// Typed in, or read from a file: a matrix given rather than recovered.
    /// Nothing was optimized, so the metric numbers of a result carrying
    /// this method mean nothing and are not shown.
    Given,
    /// Registration by structures ([`shape`]): a rigid fit of the surfaces
    /// of structures contoured on both images. Not in [`RegMethod::ALL`]:
    /// it is run from its own section, with structures rather than images.
    ShapeRigid,
    /// The same, then a local B-spline refinement per structure on the
    /// distance maps.
    ShapeDeformable,
    /// The rigid pose of a CT whose projections match radiographs
    /// ([`projective`]). Not in [`RegMethod::ALL`]: it has radiographs, not
    /// a second volume.
    Projective,
}

impl RegMethod {
    /// The methods offered as something to *run*. `Given` is not among
    /// them: it is what a matrix that was handed over is filed as, not a
    /// registration anyone asks the program to perform.
    pub const ALL: [RegMethod; 4] = [
        RegMethod::ElastixRigid,
        RegMethod::ElastixBSpline,
        RegMethod::PlastimatchBSpline,
        RegMethod::PlastimatchLandmark,
    ];

    /// Full name, as the result panel writes it.
    pub fn label(self) -> &'static str {
        match self {
            RegMethod::ElastixRigid => "Rigid - Euler 6-DOF (elastix, ASGD)",
            RegMethod::ElastixBSpline => "Deformable - rigid + B-spline FFD (elastix, ASGD)",
            RegMethod::PlastimatchBSpline => "Deformable - B-spline (plastimatch, L-BFGS)",
            RegMethod::PlastimatchLandmark => "Deformable - landmark warp (plastimatch, RBF)",
            RegMethod::Given => "Given - a transform matrix, not a recovered one",
            RegMethod::ShapeRigid => "Rigid - by structures (surface distance)",
            RegMethod::ShapeDeformable => "Deformable - by structures + local B-spline",
            RegMethod::Projective => "Rigid - 2D/3D to radiographs",
        }
    }

    /// Name for a button or a menu entry.
    pub fn short(self) -> &'static str {
        match self {
            RegMethod::ElastixRigid => "Rigid (elastix)",
            RegMethod::ElastixBSpline => "B-spline (elastix)",
            RegMethod::PlastimatchBSpline => "B-spline (plastimatch)",
            RegMethod::PlastimatchLandmark => "Landmarks (plastimatch)",
            RegMethod::Given => "Given",
            RegMethod::ShapeRigid => "Rigid (structures)",
            RegMethod::ShapeDeformable => "B-spline (structures)",
            RegMethod::Projective => "2D/3D",
        }
    }

    /// The tooltip that explains when to reach for it.
    pub fn hint(self) -> &'static str {
        match self {
            RegMethod::ElastixRigid => {
                "6-DOF Euler transform about the fixed-image centre. Stochastic \
                 sampling and the ASGD optimizer - seconds, and tolerant of a poor \
                 starting alignment."
            }
            RegMethod::ElastixBSpline => {
                "Rigid pre-alignment, then a cubic B-spline free-form deformation, \
                 both optimized by ASGD on random samples. Fast; the displacement \
                 inside uniform regions is interpolated from the lattice."
            }
            RegMethod::PlastimatchBSpline => {
                "Centre-of-gravity alignment, then a B-spline deformation optimized \
                 over every eligible voxel with the exact analytic gradient and a \
                 bending-energy penalty (L-BFGS). Deterministic and smoother than the \
                 stochastic engine, and the only one with mutual information - so also \
                 the CT-MR option. Slower."
            }
            RegMethod::PlastimatchLandmark => {
                "A deformation interpolating the landmark pairs you place - thin-plate \
                 spline, Gaussian or Wendland kernel. Image intensities are not used at \
                 all, so it works across modalities and where an intensity metric has \
                 nothing to lock onto."
            }
            RegMethod::Given => {
                "A matrix given rather than recovered: typed into the transform editor, \
                 or read from a REG object. Nothing was optimized, so there is no \
                 metric to report - only what the matrix does."
            }
            RegMethod::ShapeRigid => {
                "Lays the surfaces of structures contoured on both images onto each \
                 other: each fixed surface point onto the moving structure's distance \
                 map and back. The voxel values are not used, so it works across \
                 contrast, modality and scanner wherever the contours agree."
            }
            RegMethod::ShapeDeformable => {
                "The rigid fit of the structures' surfaces, then a local B-spline \
                 refinement on each structure's distance maps: every structure laid \
                 onto its partner, the rest of the patient left on the rigid result."
            }
            RegMethod::Projective => {
                "The pose of the CT whose DRRs match radiographs of the patient at \
                 treatment."
            }
        }
    }

    /// Which toolbox the algorithm comes from.
    pub fn family(self) -> &'static str {
        match self {
            RegMethod::ElastixRigid | RegMethod::ElastixBSpline => "elastix",
            RegMethod::PlastimatchBSpline | RegMethod::PlastimatchLandmark => "plastimatch",
            RegMethod::Given => "given",
            RegMethod::ShapeRigid | RegMethod::ShapeDeformable => "structures",
            RegMethod::Projective => "2D/3D",
        }
    }

    /// True when the result carries a deformation, not just a rigid body.
    pub fn is_deformable(self) -> bool {
        !matches!(
            self,
            RegMethod::ElastixRigid
                | RegMethod::Given
                | RegMethod::ShapeRigid
                | RegMethod::Projective
        )
    }

    /// True when image intensities drive the result.
    pub fn is_intensity_based(self) -> bool {
        !matches!(
            self,
            RegMethod::PlastimatchLandmark
                | RegMethod::Given
                | RegMethod::ShapeRigid
                | RegMethod::ShapeDeformable
        )
    }
}

/// What the plastimatch engine minimizes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Metric {
    /// Mean squared intensity difference - mono-modal (CT-CT).
    MeanSquares,
    /// Mattes mutual information - multi-modal (CT-MR, CT-CBCT).
    MutualInformation,
    /// RMS signed distance between the surfaces of paired structures, mm:
    /// what a registration by structures ([`shape`]) minimizes. Not in
    /// [`Metric::ALL`]: no image engine can be asked for it.
    SurfaceDistance,
    /// A similarity of radiographs and DRRs ([`projective`]); larger is
    /// better, unlike the others.
    Projective(metric2d::Metric2d),
}

impl Metric {
    pub const ALL: [Metric; 2] = [Metric::MeanSquares, Metric::MutualInformation];

    pub fn label(self) -> &'static str {
        match self {
            Metric::MeanSquares => "Mean squares",
            Metric::MutualInformation => "Mutual information",
            Metric::SurfaceDistance => "Surface distance",
            Metric::Projective(m) => m.label(),
        }
    }

    /// Short name used in the metric readout ("MSD 9700 ▶ 1800").
    pub fn tag(self) -> &'static str {
        match self {
            Metric::MeanSquares => "MSD",
            Metric::MutualInformation => "−MI",
            Metric::SurfaceDistance => "RMS mm",
            Metric::Projective(m) => m.tag(),
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Metric::MeanSquares => {
                "Mean squared HU difference. Right when the two images measure the same \
                 thing (CT-CT); meaningless when they do not."
            }
            Metric::MutualInformation => {
                "Mattes mutual information over a 32 × 32 joint histogram with cubic \
                 B-spline Parzen windows. Needs no intensity correspondence, so it is \
                 what CT-MR and CT-CBCT need. Slower and less sharply peaked."
            }
            Metric::SurfaceDistance => {
                "RMS distance, mm, from each structure's surface to its partner's on \
                 the other image, both ways. Says how well the contours agree; the \
                 images are not looked at."
            }
            Metric::Projective(_) => "Similarity of the radiographs and the DRRs.",
        }
    }
}

/// Everything a run needs beyond the two volumes.
#[derive(Clone)]
pub struct RegParams {
    pub method: RegMethod,
    /// elastix: NumberOfResolutions / plastimatch: number of stages.
    pub levels: usize,
    /// elastix: MaximumNumberOfIterations (per resolution level).
    pub iterations: usize,
    /// elastix: NumberOfSpatialSamples (new samples every iteration).
    /// Unused by the plastimatch engine, which is dense.
    pub samples: usize,
    /// elastix: FinalGridSpacingInPhysicalUnits / plastimatch: grid_spacing
    /// (B-spline control lattice, mm).
    pub grid_spacing_mm: f64,
    /// Sample only fixed-image voxels above this value (crude body mask; use
    /// a very low value to disable). Comparable to a fixed-image mask.
    pub fixed_threshold: f32,
    /// plastimatch: `young_modulus`, the weight of the bending-energy
    /// penalty on the control lattice (0 = off).
    pub regularization: f64,
    /// plastimatch: which metric to minimize.
    pub metric: Metric,
    /// plastimatch: keep every `stride`-th eligible voxel (1 = all of them).
    /// The cost is dense either way; this bounds it on large volumes.
    pub stride: usize,
    /// Kernel and stiffness of the landmark warp.
    pub landmark: LandmarkParams,
    /// The paired points the landmark method interpolates.
    pub landmarks: Vec<LandmarkPair>,
    /// Restrict the fixed-image samples and the control lattice to a region -
    /// what makes a registration *local*.
    pub region: Option<Arc<RegionMask>>,
    /// Where a run without a `start` begins: see [`Init`].
    pub init: Init,
    /// An alignment to start from and refine rather than replace.
    ///
    /// A deformable run with a start recovers a *correction*: the moving
    /// image is sampled through `start` plus the new deformation, and the
    /// result is the two composed. That is what makes a local refinement
    /// behave the way a physicist expects - the structure is realigned while
    /// the rest of the patient keeps the global result, because a lattice
    /// covering only the structure is exactly zero outside it.
    pub start: Option<Arc<Transform3>>,
}

impl Default for RegParams {
    fn default() -> Self {
        RegParams {
            method: RegMethod::ElastixRigid,
            levels: 3,
            iterations: 300,
            samples: 3000,
            grid_spacing_mm: 32.0,
            fixed_threshold: -500.0,
            regularization: 0.02,
            metric: Metric::MeanSquares,
            stride: 2,
            landmark: LandmarkParams::default(),
            landmarks: Vec::new(),
            region: None,
            init: Init::Auto,
            start: None,
        }
    }
}

/// How a registration is initialised when there is no `start` to refine.
///
/// The engines search locally: a rigid step is a few millimetres, so two
/// images that do not overlap at the identity (a cardiac CT and a 4DCT of
/// the same patient acquired in different frames of reference sit hundreds
/// of millimetres apart in patient coordinates) would never find each other.
/// The initialisation is the translation that brings them together before
/// the search starts.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum Init {
    /// The identity for images that already overlap; otherwise the centres
    /// of gravity are matched. A local run (a region) always starts from
    /// the identity, since matching one structure's centre against the
    /// whole moving image would undo the alignment it refines. This is what
    /// the plastimatch engine always did for a global run (`align_center`).
    #[default]
    Auto,
    /// The identity, whatever the overlap.
    Identity,
    /// Translate so the centres of gravity coincide (elastix's
    /// `AutomaticTransformInitialization` with `CenterOfGravity`); the
    /// identity for a local run.
    CenterOfGravity,
    /// Translate so the point `fixed` (fixed patient coordinates) lands on
    /// `moving` (moving patient coordinates): the centroids of one structure
    /// contoured on both images, for instance.
    Points { fixed: Vec3, moving: Vec3 },
}

// ---------------------------------------------------------------------------
// Region of interest (local registration)
// ---------------------------------------------------------------------------

/// The part of the fixed image a registration is restricted to.
///
/// Local registration - "align this tumour, not the whole patient" - needs
/// two things from a structure: the samples must come from inside it, and
/// the B-spline lattice must cover it rather than the entire volume. Both
/// come from this mask, which is the structure's own voxel mask dilated by a
/// margin, so the deformation is driven by the structure *and the tissue
/// immediately around it* - without that margin nothing constrains the
/// boundary.
pub struct RegionMask {
    /// What the region is, for the result summary.
    pub name: String,
    /// One byte per fixed-volume voxel, 1 inside.
    mask: Vec<u8>,
    dims: [usize; 3],
    spacing: [f64; 3],
    origin: Vec3,
    axes: [Vec3; 3],
    /// Inclusive voxel bounding box of the dilated mask.
    lo: [usize; 3],
    hi: [usize; 3],
    /// Voxels inside.
    count: usize,
}

impl RegionMask {
    /// Build a region from a voxel mask on the fixed volume's own grid,
    /// dilated by `margin_mm`. Returns `None` when the mask is empty or does
    /// not match the volume.
    pub fn from_mask(vol: &Volume, mask: &[u8], name: String, margin_mm: f64) -> Option<Self> {
        let dims = vol.dims;
        if mask.len() != dims[0] * dims[1] * dims[2] || mask.is_empty() {
            return None;
        }
        // Separable box dilation: one pass per axis, radius from that axis'
        // own spacing so a millimetre margin is a millimetre on every axis.
        let radius: [usize; 3] =
            std::array::from_fn(|a| (margin_mm / vol.spacing[a]).round() as usize);
        // Worked out in the structure's box grown by the radii: no pass can
        // set a voxel outside it, and every window a voxel inside it reads
        // holds nothing outside it, so the region is the whole volume's.
        let (blo, bhi) = crate::morphology::mask_bbox(mask, dims)?;
        let clo: [usize; 3] = std::array::from_fn(|a| blo[a].saturating_sub(radius[a]));
        let chi: [usize; 3] = std::array::from_fn(|a| (bhi[a] + radius[a]).min(dims[a] - 1));
        let cd: [usize; 3] = std::array::from_fn(|a| chi[a] - clo[a] + 1);
        let [nx, ny, _] = dims;
        let mut part = vec![0u8; cd[0] * cd[1] * cd[2]];
        for k in 0..cd[2] {
            for j in 0..cd[1] {
                let at = ((clo[2] + k) * ny + clo[1] + j) * nx + clo[0];
                let to = (k * cd[1] + j) * cd[0];
                part[to..to + cd[0]].copy_from_slice(&mask[at..at + cd[0]]);
            }
        }
        for (axis, &r) in radius.iter().enumerate() {
            if r > 0 {
                dilate_axis(&mut part, cd, axis, r);
            }
        }
        let mut m = vec![0u8; mask.len()];
        let mut lo = [usize::MAX; 3];
        let mut hi = [0usize; 3];
        let mut count = 0usize;
        for k in 0..cd[2] {
            for j in 0..cd[1] {
                let at = ((clo[2] + k) * ny + clo[1] + j) * nx + clo[0];
                let from = (k * cd[1] + j) * cd[0];
                let row = &part[from..from + cd[0]];
                m[at..at + cd[0]].copy_from_slice(row);
                for (i, &v) in row.iter().enumerate() {
                    if v == 0 {
                        continue;
                    }
                    count += 1;
                    for (a, c) in [clo[0] + i, clo[1] + j, clo[2] + k].into_iter().enumerate() {
                        lo[a] = lo[a].min(c);
                        hi[a] = hi[a].max(c);
                    }
                }
            }
        }
        if count == 0 {
            return None;
        }
        Some(RegionMask {
            name,
            mask: m,
            dims,
            spacing: vol.spacing,
            origin: vol.origin,
            axes: [vol.row_dir, vol.col_dir, vol.normal],
            lo,
            hi,
            count,
        })
    }

    /// Voxels inside the dilated region.
    pub fn voxels(&self) -> usize {
        self.count
    }

    /// Volume of the region in cm³.
    pub fn cm3(&self) -> f64 {
        self.count as f64 * crate::volume::voxel_cm3(self.spacing)
    }

    /// Is this patient-space point inside (nearest-neighbour lookup)?
    #[inline]
    pub fn contains(&self, p: Vec3) -> bool {
        let d = p - self.origin;
        let mut idx = [0usize; 3];
        for (a, slot) in idx.iter_mut().enumerate() {
            let u = (d.dot(self.axes[a]) / self.spacing[a]).round();
            if u < 0.0 || u >= self.dims[a] as f64 {
                return false;
            }
            *slot = u as usize;
        }
        self.mask[idx[2] * self.dims[0] * self.dims[1] + idx[1] * self.dims[0] + idx[0]] != 0
    }

    /// The (dilated) mask, one byte per fixed-volume voxel.
    pub fn mask(&self) -> &[u8] {
        &self.mask
    }

    /// Inclusive voxel bounding box of the dilated region.
    pub fn bbox(&self) -> ([usize; 3], [usize; 3]) {
        (self.lo, self.hi)
    }
}

/// In-place box dilation of a 0/1 mask along one axis.
fn dilate_axis(mask: &mut [u8], dims: [usize; 3], axis: usize, radius: usize) {
    let [nx, ny, nz] = dims;
    let (n, stride) = match axis {
        0 => (nx, 1usize),
        1 => (ny, nx),
        _ => (nz, nx * ny),
    };
    if n == 0 {
        return;
    }
    // Start index of every line along `axis`.
    let lines: Vec<usize> = match axis {
        0 => (0..ny * nz).map(|l| l * nx).collect(),
        1 => (0..nx * nz)
            .map(|l| (l / nx) * nx * ny + (l % nx))
            .collect(),
        _ => (0..nx * ny).collect(),
    };
    let src = mask.to_vec();
    // Each line is an independent 1-D dilation over a running count of set
    // voxels in the window, so the whole pass is O(voxels) whatever radius.
    let done: Vec<(usize, Vec<u8>)> = lines
        .par_iter()
        .map(|&base| {
            let mut line = vec![0u8; n];
            let mut acc = 0usize;
            for u in 0..=radius.min(n - 1) {
                acc += (src[base + u * stride] != 0) as usize;
            }
            for (t, slot) in line.iter_mut().enumerate() {
                if t > 0 {
                    if t + radius < n {
                        acc += (src[base + (t + radius) * stride] != 0) as usize;
                    }
                    if t > radius {
                        acc -= (src[base + (t - radius - 1) * stride] != 0) as usize;
                    }
                }
                *slot = (acc > 0) as u8;
            }
            (base, line)
        })
        .collect();
    for (base, line) in done {
        for (t, v) in line.into_iter().enumerate() {
            mask[base + t * stride] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Transforms
// ---------------------------------------------------------------------------

/// 3×3 rotation matrix (row-major).
#[derive(Clone, Copy)]
pub(crate) struct Mat3(pub(crate) [f64; 9]);

impl Mat3 {
    pub(crate) fn mul_vec(&self, v: Vec3) -> Vec3 {
        let m = &self.0;
        Vec3::new(
            m[0] * v.x + m[1] * v.y + m[2] * v.z,
            m[3] * v.x + m[4] * v.y + m[5] * v.z,
            m[6] * v.x + m[7] * v.y + m[8] * v.z,
        )
    }
    fn mul(&self, o: &Mat3) -> Mat3 {
        let a = &self.0;
        let b = &o.0;
        let mut r = [0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
            }
        }
        Mat3(r)
    }
    fn transpose(&self) -> Mat3 {
        let m = &self.0;
        Mat3([m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]])
    }
}

fn rot_x(a: f64) -> Mat3 {
    let (s, c) = a.sin_cos();
    Mat3([1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c])
}
fn rot_y(a: f64) -> Mat3 {
    let (s, c) = a.sin_cos();
    Mat3([c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c])
}
fn rot_z(a: f64) -> Mat3 {
    let (s, c) = a.sin_cos();
    Mat3([c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0])
}
fn drot_x(a: f64) -> Mat3 {
    let (s, c) = a.sin_cos();
    Mat3([0.0, 0.0, 0.0, 0.0, -s, -c, 0.0, c, -s])
}
fn drot_y(a: f64) -> Mat3 {
    let (s, c) = a.sin_cos();
    Mat3([-s, 0.0, c, 0.0, 0.0, 0.0, -c, 0.0, -s])
}
fn drot_z(a: f64) -> Mat3 {
    let (s, c) = a.sin_cos();
    Mat3([-s, -c, 0.0, c, -s, 0.0, 0.0, 0.0, 0.0])
}

/// Euler rigid transform (elastix EulerTransform):
/// `T(x) = R_z R_y R_x (x - c) + c + t`, parameters `[rx, ry, rz, tx, ty, tz]`.
///
/// The rotation matrix, its transpose and the three rotation derivatives are
/// computed once in [`RigidTransform::new`] and cached. `map`, `unmap` and
/// `jacobian` run on millions of points per registration and per fusion
/// frame, so none of them may touch trigonometry. The parameters are private
/// precisely so the cache cannot go stale - build a new transform to change
/// them.
#[derive(Clone)]
pub struct RigidTransform {
    params: [f64; 6],
    center: Vec3,
    /// `R_z R_y R_x`.
    rot: Mat3,
    /// `rot` transposed = the exact inverse rotation.
    rot_t: Mat3,
    /// `∂R/∂rx`, `∂R/∂ry`, `∂R/∂rz`.
    drot: [Mat3; 3],
    /// Translation part `[tx, ty, tz]`.
    t: Vec3,
}

impl std::fmt::Debug for RigidTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RigidTransform")
            .field("params", &self.params)
            .field("center", &self.center)
            .finish()
    }
}

impl RigidTransform {
    pub fn new(params: [f64; 6], center: Vec3) -> Self {
        let (rx, ry, rz) = (params[0], params[1], params[2]);
        let rot = rot_z(rz).mul(&rot_y(ry)).mul(&rot_x(rx));
        RigidTransform {
            params,
            center,
            rot,
            rot_t: rot.transpose(),
            drot: [
                rot_z(rz).mul(&rot_y(ry)).mul(&drot_x(rx)),
                rot_z(rz).mul(&drot_y(ry)).mul(&rot_x(rx)),
                drot_z(rz).mul(&rot_y(ry)).mul(&rot_x(rx)),
            ],
            t: Vec3::new(params[3], params[4], params[5]),
        }
    }

    pub fn identity(center: Vec3) -> Self {
        Self::new([0.0; 6], center)
    }

    /// `[rx, ry, rz, tx, ty, tz]` (radians / mm).
    pub fn params(&self) -> [f64; 6] {
        self.params
    }

    /// The rotation matrix, row-major.
    pub fn matrix(&self) -> [f64; 9] {
        self.rot.0
    }

    #[inline]
    pub fn map(&self, p: Vec3) -> Vec3 {
        self.rot.mul_vec(p - self.center) + self.center + self.t
    }

    /// Exact inverse (rotation transposed).
    #[inline]
    pub fn unmap(&self, q: Vec3) -> Vec3 {
        self.rot_t.mul_vec(q - self.center - self.t) + self.center
    }

    /// The same mapping, expressed about a different centre of rotation.
    ///
    /// `R(p − c₁) + c₁ + t₁ ≡ R(p − c₂) + c₂ + t₂` with
    /// `t₂ = R(c₂ − c₁) + c₁ + t₁ − c₂`, so a transform recovered globally
    /// can seed a local run about the structure's own centre without moving
    /// a single voxel.
    pub fn recentered(&self, center: Vec3) -> RigidTransform {
        let t2 = self.rot.mul_vec(center - self.center) + self.center + self.t - center;
        RigidTransform::new(
            [
                self.params[0],
                self.params[1],
                self.params[2],
                t2.x,
                t2.y,
                t2.z,
            ],
            center,
        )
    }

    /// The inverse mapping as a transform of its own, about the same
    /// centre: `T⁻¹(q) = Rᵀ(q − c) + c − Rᵀ t`.
    pub fn inverse(&self) -> RigidTransform {
        let m = self.rot_t.0;
        // Rᵀ = Rz(c) Ry(b) Rx(a), read back.
        let b = -m[6].clamp(-1.0, 1.0).asin();
        let a = m[7].atan2(m[8]);
        let c = m[3].atan2(m[0]);
        let t = self.rot_t.mul_vec(self.t) * -1.0;
        RigidTransform::new([a, b, c, t.x, t.y, t.z], self.center)
    }

    /// `∂T⁻¹(q)/∂param_i` at a moving point `q`: how the point a moving
    /// point comes from moves with each parameter.
    pub fn unmap_jacobian(&self, q: Vec3) -> [Vec3; 6] {
        let v = q - self.center - self.t;
        let back = |m: &Mat3| m.transpose().mul_vec(v);
        let neg = |e: Vec3| self.rot_t.mul_vec(e) * -1.0;
        [
            back(&self.drot[0]),
            back(&self.drot[1]),
            back(&self.drot[2]),
            neg(Vec3::new(1.0, 0.0, 0.0)),
            neg(Vec3::new(0.0, 1.0, 0.0)),
            neg(Vec3::new(0.0, 0.0, 1.0)),
        ]
    }

    /// ∂T/∂param_i evaluated at fixed point `p` (3-vectors per parameter).
    #[inline]
    fn jacobian(&self, p: Vec3) -> [Vec3; 6] {
        let v = p - self.center;
        [
            self.drot[0].mul_vec(v),
            self.drot[1].mul_vec(v),
            self.drot[2].mul_vec(v),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ]
    }
}

/// Cubic B-spline free-form deformation on a regular control-point grid
/// aligned with the fixed image axes. Displacements are patient-space
/// vectors; the grid covers the fixed image domain (or the region) plus a
/// one-cell margin.
#[derive(Clone)]
pub struct BSplineTransform {
    /// Control-point displacement coefficients, `[3 * (ix + nx*(iy + ny*iz))]`.
    pub coeffs: Vec<f64>,
    pub grid_dims: [usize; 3],
    pub grid_origin: Vec3,
    pub spacing: f64,
    /// Fixed-image axes the grid is aligned with.
    pub axes: [Vec3; 3],
}

#[inline]
fn bspline_weights(f: f64) -> [f64; 4] {
    let f2 = f * f;
    let f3 = f2 * f;
    [
        (1.0 - f).powi(3) / 6.0,
        (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0,
        (-3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0) / 6.0,
        f3 / 6.0,
    ]
}

impl BSplineTransform {
    /// Create an identity (zero displacement) grid covering the fixed volume.
    pub fn new(fixed: &Volume, spacing_mm: f64) -> Self {
        let extent = [
            fixed.dims[0] as f64 * fixed.spacing[0],
            fixed.dims[1] as f64 * fixed.spacing[1],
            fixed.dims[2] as f64 * fixed.spacing[2],
        ];
        let mut grid_dims = [0usize; 3];
        for a in 0..3 {
            // +3 support points for the cubic kernel, +2 margin cells.
            grid_dims[a] = (extent[a] / spacing_mm).ceil() as usize + 4;
        }
        let axes = [fixed.row_dir, fixed.col_dir, fixed.normal];
        // One cell + half a voxel before the first voxel center.
        let grid_origin = fixed.origin
            - axes[0] * (1.5 * spacing_mm)
            - axes[1] * (1.5 * spacing_mm)
            - axes[2] * (1.5 * spacing_mm);
        BSplineTransform {
            coeffs: vec![0.0; 3 * grid_dims[0] * grid_dims[1] * grid_dims[2]],
            grid_dims,
            grid_origin,
            spacing: spacing_mm,
            axes,
        }
    }

    /// The lattice a run should use: the whole volume, or just the region's
    /// bounding box when the registration is local. A local lattice is what
    /// makes a small structure affordable at a fine spacing - it covers the
    /// structure, not the patient.
    pub fn for_region(fixed: &Volume, region: Option<&RegionMask>, spacing_mm: f64) -> Self {
        let Some(r) = region else {
            return Self::new(fixed, spacing_mm);
        };
        let (lo, hi) = r.bbox();
        let axes = [fixed.row_dir, fixed.col_dir, fixed.normal];
        let corner = fixed.voxel_to_patient(lo[0] as f64, lo[1] as f64, lo[2] as f64);
        let mut grid_dims = [0usize; 3];
        for a in 0..3 {
            let extent = (hi[a] - lo[a]) as f64 * fixed.spacing[a];
            grid_dims[a] = (extent / spacing_mm).ceil() as usize + 4;
        }
        let grid_origin = corner
            - axes[0] * (1.5 * spacing_mm)
            - axes[1] * (1.5 * spacing_mm)
            - axes[2] * (1.5 * spacing_mm);
        BSplineTransform {
            coeffs: vec![0.0; 3 * grid_dims[0] * grid_dims[1] * grid_dims[2]],
            grid_dims,
            grid_origin,
            spacing: spacing_mm,
            axes,
        }
    }

    /// Control points on the lattice.
    pub fn control_points(&self) -> usize {
        self.grid_dims[0] * self.grid_dims[1] * self.grid_dims[2]
    }

    /// A copy carrying only the grid geometry, with no coefficients.
    fn geometry(&self) -> BSplineTransform {
        BSplineTransform {
            coeffs: Vec::new(),
            ..self.clone()
        }
    }

    /// Grid support of a point: base indices, per-axis weights, and validity.
    #[inline]
    fn support(&self, p: Vec3) -> Option<([i64; 3], [[f64; 4]; 3])> {
        let d = p - self.grid_origin;
        let mut base = [0i64; 3];
        let mut w = [[0.0; 4]; 3];
        for a in 0..3 {
            let u = d.dot(self.axes[a]) / self.spacing;
            let iu = u.floor();
            base[a] = iu as i64 - 1;
            if base[a] < 0 || base[a] + 3 >= self.grid_dims[a] as i64 {
                return None;
            }
            w[a] = bspline_weights(u - iu);
        }
        Some((base, w))
    }

    /// Displacement at a fixed-image point.
    pub fn displacement(&self, p: Vec3) -> Vec3 {
        let Some((base, w)) = self.support(p) else {
            return Vec3::ZERO;
        };
        let [nx, ny, _] = self.grid_dims;
        let mut disp = Vec3::ZERO;
        for kz in 0..4 {
            let iz = (base[2] + kz as i64) as usize;
            for ky in 0..4 {
                let iy = (base[1] + ky as i64) as usize;
                let wyz = w[1][ky] * w[2][kz];
                let row = 3 * (base[0] as usize + nx * (iy + ny * iz));
                for (kx, wx) in w[0].iter().enumerate() {
                    let wt = wx * wyz;
                    let o = row + 3 * kx;
                    disp.x += wt * self.coeffs[o];
                    disp.y += wt * self.coeffs[o + 1];
                    disp.z += wt * self.coeffs[o + 2];
                }
            }
        }
        disp
    }
}

/// The deformable part of a recovered mapping.
#[derive(Clone)]
pub enum Warp {
    /// Rigid body only.
    None,
    /// Cubic B-spline free-form deformation on a regular lattice.
    BSpline(BSplineTransform),
    /// Radial-basis warp through paired landmarks.
    Rbf(RbfWarp),
    /// A displacement field on a regular lattice, trilinearly interpolated -
    /// what a DICOM Deformable Spatial Registration carries, and what a
    /// result read back from one becomes.
    Field(Arc<VectorField>),
    /// Several warps added together - what a refinement produces: the
    /// deformation that was already there, plus the correction just
    /// recovered on top of it.
    Composite(Vec<Warp>),
}

impl Warp {
    /// Displacement at a fixed-image point (zero when there is no warp).
    #[inline]
    pub fn displacement(&self, p: Vec3) -> Vec3 {
        match self {
            Warp::None => Vec3::ZERO,
            Warp::BSpline(b) => b.displacement(p),
            Warp::Rbf(r) => r.displacement(p),
            Warp::Field(f) => f.sample_patient(p),
            Warp::Composite(parts) => parts.iter().fold(Vec3::ZERO, |a, w| a + w.displacement(p)),
        }
    }

    pub fn is_none(&self) -> bool {
        match self {
            Warp::None => true,
            Warp::Composite(parts) => parts.iter().all(Warp::is_none),
            _ => false,
        }
    }

    /// `a` then `b`, flattened so a chain of refinements stays one list.
    pub fn combined(a: Warp, b: Warp) -> Warp {
        let mut parts = Vec::new();
        for w in [a, b] {
            match w {
                Warp::None => {}
                Warp::Composite(inner) => parts.extend(inner),
                other => parts.push(other),
            }
        }
        match parts.len() {
            0 => Warp::None,
            1 => parts.pop().unwrap(),
            _ => Warp::Composite(parts),
        }
    }

    /// One line describing the deformation model, for the result panel.
    pub fn describe(&self) -> String {
        match self {
            Warp::None => "rigid body only".to_string(),
            Warp::BSpline(b) => format!(
                "B-spline lattice {}×{}×{} at {:.0} mm ({} control points)",
                b.grid_dims[0],
                b.grid_dims[1],
                b.grid_dims[2],
                b.spacing,
                b.control_points()
            ),
            Warp::Rbf(r) => r.describe(),
            Warp::Field(f) => format!("displacement field - {}", f.describe()),
            Warp::Composite(parts) => parts
                .iter()
                .map(Warp::describe)
                .collect::<Vec<_>>()
                .join(" + "),
        }
    }
}

/// A 4 x 4 homogeneous matrix in patient millimetres, row-major, the way a
/// planning system or 3D Slicer writes one.
///
/// This is how a transform is shown to be read and edited by hand: the top
/// three rows are the mapping, the last is `0 0 0 1`. It carries more than a
/// [`RigidTransform`] can - a hand-typed matrix may scale or shear, and
/// nothing here objects - which is exactly why a hand-edited one replaces the
/// recovered mapping wholesale rather than being decomposed back into six
/// parameters it might not fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4(pub [[f64; 4]; 4]);

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Mat4 = Mat4([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);

    /// A pure shift.
    pub fn translation(d: Vec3) -> Self {
        let mut m = Mat4::IDENTITY;
        m.0[0][3] = d.x;
        m.0[1][3] = d.y;
        m.0[2][3] = d.z;
        m
    }

    /// The same mapping a rigid transform performs.
    ///
    /// A rigid transform turns about its own centre, `q = R(p - c) + c + t`;
    /// a matrix has no centre, so the centre is folded into the translation
    /// column as `c - Rc + t`.
    pub fn from_rigid(r: &RigidTransform) -> Self {
        let m = r.matrix();
        let c = r.center;
        let t = Vec3::new(r.params[3], r.params[4], r.params[5]);
        let rc = Vec3::new(
            m[0] * c.x + m[1] * c.y + m[2] * c.z,
            m[3] * c.x + m[4] * c.y + m[5] * c.z,
            m[6] * c.x + m[7] * c.y + m[8] * c.z,
        );
        let off = c - rc + t;
        Mat4([
            [m[0], m[1], m[2], off.x],
            [m[3], m[4], m[5], off.y],
            [m[6], m[7], m[8], off.z],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    #[inline]
    pub fn map(&self, p: Vec3) -> Vec3 {
        let m = &self.0;
        Vec3::new(
            m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3],
            m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
            m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3],
        )
    }

    /// Is this near enough the identity to be no transform at all?
    pub fn is_identity(&self) -> bool {
        self.0
            .iter()
            .zip(Mat4::IDENTITY.0.iter())
            .all(|(a, b)| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9))
    }

    /// The inverse, or `None` for a matrix that maps space flat.
    ///
    /// Only the upper-left 3 x 3 and the translation column are inverted:
    /// the bottom row of a transform matrix is `0 0 0 1` by construction and
    /// a perspective row would not be a spatial transform at all.
    pub fn invert(&self) -> Option<Mat4> {
        let m = &self.0;
        let (a, b, c) = (m[0][0], m[0][1], m[0][2]);
        let (d, e, f) = (m[1][0], m[1][1], m[1][2]);
        let (g, h, i) = (m[2][0], m[2][1], m[2][2]);
        let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
        if det.abs() < 1e-12 {
            return None;
        }
        let inv = [
            [
                (e * i - f * h) / det,
                (c * h - b * i) / det,
                (b * f - c * e) / det,
            ],
            [
                (f * g - d * i) / det,
                (a * i - c * g) / det,
                (c * d - a * f) / det,
            ],
            [
                (d * h - e * g) / det,
                (b * g - a * h) / det,
                (a * e - b * d) / det,
            ],
        ];
        let t = [m[0][3], m[1][3], m[2][3]];
        let ti = [
            -(inv[0][0] * t[0] + inv[0][1] * t[1] + inv[0][2] * t[2]),
            -(inv[1][0] * t[0] + inv[1][1] * t[1] + inv[1][2] * t[2]),
            -(inv[2][0] * t[0] + inv[2][1] * t[1] + inv[2][2] * t[2]),
        ];
        Some(Mat4([
            [inv[0][0], inv[0][1], inv[0][2], ti[0]],
            [inv[1][0], inv[1][1], inv[1][2], ti[1]],
            [inv[2][0], inv[2][1], inv[2][2], ti[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]))
    }

    /// The sixteen numbers, whitespace separated, row by row - what Slicer
    /// puts on the clipboard and what it reads back.
    pub fn to_text(&self) -> String {
        self.0
            .iter()
            .map(|row| {
                row.iter()
                    .map(|v| format!("{v:.6}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Read sixteen numbers back, whatever separates them.
    pub fn from_text(text: &str) -> Option<Mat4> {
        let v: Vec<f64> = text
            .split(|c: char| !(c.is_ascii_digit() || "+-.eE".contains(c)))
            .filter(|t| !t.is_empty())
            .filter_map(|t| t.parse::<f64>().ok())
            .collect();
        if v.len() != 16 {
            return None;
        }
        let mut m = [[0.0; 4]; 4];
        for (r, row) in m.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = v[r * 4 + c];
            }
        }
        Some(Mat4(m))
    }
}

/// The full recovered mapping: fixed patient point → moving patient point.
/// Deformable results compose as `T(p) = T_rigid(p) + d_warp(p)`
/// (displacement parameterized on the fixed domain, elastix "compose" style).
#[derive(Clone)]
pub struct Transform3 {
    pub rigid: RigidTransform,
    pub warp: Warp,
    /// A hand-edited matrix standing in for the whole recovered mapping.
    ///
    /// When it is set, `map` and `unmap` are that matrix and nothing else -
    /// not the rigid part, not the warp. A transform typed in by hand is a
    /// statement about where things go, and composing it with a result it
    /// was meant to replace would make it a correction to something the user
    /// has already said they do not want.
    pub manual: Option<Mat4>,
}

impl Transform3 {
    /// The deformation alone: the warp on top of an identity, so
    /// `displacement` is what the B-spline adds to the rigid alignment. A
    /// registration between two frames of reference moves every point by
    /// the same hundreds of millimetres, and drawn whole its field shows
    /// that shift and nothing of the deformation. `None` for a transform
    /// with no warp, or one a hand-typed matrix stands in for.
    pub fn warp_only(&self) -> Option<Transform3> {
        if self.manual.is_some() || self.warp.is_none() {
            return None;
        }
        Some(Transform3 {
            rigid: RigidTransform::identity(Vec3::ZERO),
            warp: self.warp.clone(),
            manual: None,
        })
    }

    /// A rigid-body-only mapping.
    pub fn rigid_only(rigid: RigidTransform) -> Self {
        Transform3 {
            rigid,
            warp: Warp::None,
            manual: None,
        }
    }

    /// A mapping that is nothing but a hand-edited matrix.
    pub fn from_matrix(m: Mat4, center: Vec3) -> Self {
        Transform3 {
            rigid: RigidTransform::identity(center),
            warp: Warp::None,
            manual: Some(m),
        }
    }

    /// This mapping as a matrix, for showing and for editing.
    ///
    /// A deformable result has no single matrix; what comes back is its
    /// rigid part, which is what a hand edit would start from.
    pub fn as_matrix(&self) -> Mat4 {
        self.manual.unwrap_or_else(|| Mat4::from_rigid(&self.rigid))
    }

    #[inline]
    pub fn map(&self, p: Vec3) -> Vec3 {
        if let Some(m) = &self.manual {
            return m.map(p);
        }
        let q = self.rigid.map(p);
        match &self.warp {
            Warp::None => q,
            w => q + w.displacement(p),
        }
    }

    /// Displacement `T(p) − p` at a fixed-image point: what the vector field
    /// draws and what the analytics measure.
    #[inline]
    pub fn displacement(&self, p: Vec3) -> Vec3 {
        self.map(p) - p
    }

    /// Inverse mapping (moving → fixed). Exact for rigid; fixed-point
    /// iteration for the deformable part (adequate for the smooth, moderate
    /// deformations these models produce).
    pub fn unmap(&self, q: Vec3) -> Vec3 {
        if let Some(m) = &self.manual {
            // A singular hand-typed matrix has no inverse; the point it came
            // from is the best answer left.
            return m.invert().map(|i| i.map(q)).unwrap_or(q);
        }
        match &self.warp {
            Warp::None => self.rigid.unmap(q),
            _ => {
                let mut x = self.rigid.unmap(q);
                for _ in 0..12 {
                    let err = q - self.map(x);
                    if err.length() < 1e-3 {
                        break;
                    }
                    // Newton-like step through the (near-rigid) linear part.
                    let corr = self.rigid.unmap(self.rigid.map(x) + err) - x;
                    x = x + corr;
                }
                x
            }
        }
    }
}

/// Registration output with quality statistics.
pub struct RegistrationResult {
    pub transform: Arc<Transform3>,
    pub method: RegMethod,
    /// Which metric the numbers below are in.
    pub metric: Metric,
    pub initial_metric: f64,
    pub final_metric: f64,
    pub iterations_run: usize,
    pub elapsed_secs: f64,
    /// Name of the region a *local* registration was restricted to.
    pub region: Option<String>,
    /// Displacement, rotation and Jacobian statistics of the result.
    pub analysis: RegAnalysis,
}

/// What a registration cost and what it achieved, as numbers.
///
/// [`RegistrationResult::metric_line`] is this written out; a table wants
/// the values themselves, so both exist and say the same thing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RunMetrics {
    /// Name of the metric these numbers are of (`MSD`, `MI`).
    pub tag: &'static str,
    pub initial: f64,
    pub final_value: f64,
    pub iterations: usize,
    pub secs: f64,
}

impl RunMetrics {
    /// How much of the starting metric the run removed, as a fraction. A
    /// run that halved it returns 0.5; one that made it worse, a negative.
    pub fn improvement(&self) -> f64 {
        if self.initial.abs() < 1e-12 {
            return 0.0;
        }
        (self.initial - self.final_value) / self.initial
    }
}

impl RegistrationResult {
    /// The same numbers [`Self::metric_line`] prints, for a table.
    pub fn metrics(&self) -> RunMetrics {
        RunMetrics {
            tag: self.metric.tag(),
            initial: self.initial_metric,
            final_value: self.final_metric,
            iterations: self.iterations_run,
            secs: self.elapsed_secs,
        }
    }

    /// `MSD 9700 ▶ 1800  (900 iters, 20.1 s)`.
    pub fn metric_line(&self) -> String {
        format!(
            "{} {:.1} ▶ {:.1}  ({} iters, {:.1} s)",
            self.metric.tag(),
            self.initial_metric,
            self.final_metric,
            self.iterations_run,
            self.elapsed_secs
        )
    }
}

// ---------------------------------------------------------------------------
// Registration image (f32 + geometry) and Gaussian pyramid
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct RegImage {
    /// Shared: a pyramid kept in a [`PyramidCache`] is handed to the next
    /// registration as a copy of the geometry and a reference to the voxels.
    data: Arc<Vec<f32>>,
    dims: [usize; 3],
    spacing: [f64; 3],
    origin: Vec3,
    axes: [Vec3; 3],
    /// Flat indices of voxels eligible for sampling (value above the
    /// fixed-image threshold and, when the run is local, inside the region),
    /// built once per pyramid level by [`RegImage::prepare_sampling`].
    /// Random sampling draws from this list instead of rejecting random
    /// draws, which keeps every draw a hit; the dense engine walks it.
    eligible: Arc<Vec<u32>>,
    /// The list of the last preparation without a region, with its
    /// threshold's bits: shared by the copies of a pyramid a
    /// [`PyramidCache`] hands out, so a workflow that registers the same
    /// reference to every phase walks the reference once.
    sampled: SampledMemo,
}

/// [`RegImage::sampled`]: a threshold's bits and the list made for it.
type SampledMemo = Arc<std::sync::Mutex<Option<(u32, Arc<Vec<u32>>)>>>;

impl RegImage {
    pub fn from_volume(v: &Volume) -> Self {
        RegImage {
            // Two of these per registration, and a workflow registers the
            // same reference many times: the conversion runs on every core.
            data: Arc::new(v.data.par_iter().map(|&x| x as f32).collect()),
            dims: v.dims,
            spacing: v.spacing,
            origin: v.origin,
            axes: [v.row_dir, v.col_dir, v.normal],
            eligible: Arc::default(),
            sampled: Arc::default(),
        }
    }

    /// Build the eligible-voxel list. Voxels on the far boundary are
    /// excluded so a jittered sample always has a full interpolation
    /// neighbourhood.
    ///
    /// With a region only the voxels of this level that can round into the
    /// region's box are walked (the box mapped onto the level, and a voxel
    /// more), in the same order as the whole level, so the list is the one
    /// the whole walk gives. Without one, the list of the same threshold is
    /// taken from an earlier preparation of the same pyramid.
    fn prepare_sampling(&mut self, threshold: f32, region: Option<&RegionMask>) {
        let [nx, ny, nz] = self.dims;
        if nx < 2 || ny < 2 || nz < 2 {
            self.eligible = Arc::default();
            return;
        }
        if region.is_none() {
            if let Ok(memo) = self.sampled.lock() {
                if let Some((bits, list)) = &*memo {
                    if *bits == threshold.to_bits() {
                        self.eligible = list.clone();
                        return;
                    }
                }
            }
        }
        let (lo, hi) = match region {
            None => ([0; 3], [nx - 2, ny - 2, nz - 2]),
            Some(r) => match self.region_box(r) {
                Some(b) => b,
                None => {
                    self.eligible = Arc::default();
                    return;
                }
            },
        };
        let list: Vec<u32> = (lo[2]..=hi[2])
            .into_par_iter()
            .flat_map_iter(|k| {
                let plane = k * nx * ny;
                (lo[1]..=hi[1]).flat_map(move |j| {
                    let row = plane + j * nx;
                    (lo[0]..=hi[0]).map(move |i| (row + i) as u32)
                })
            })
            .filter(|&o| self.data[o as usize] >= threshold)
            .filter(|&o| match region {
                None => true,
                Some(r) => {
                    let o = o as usize;
                    let k = o / (nx * ny);
                    let rem = o - k * nx * ny;
                    r.contains(self.index_to_patient(
                        (rem % nx) as f64,
                        (rem / nx) as f64,
                        k as f64,
                    ))
                }
            })
            .collect();
        let list = Arc::new(list);
        if region.is_none() {
            if let Ok(mut memo) = self.sampled.lock() {
                *memo = Some((threshold.to_bits(), list.clone()));
            }
        }
        self.eligible = list;
    }

    /// The voxels of this level (inside `[0, n − 2]`, the ones sampling
    /// may use) whose points can round into `r`'s box: the box, half a
    /// voxel wider every way, mapped onto this level's indices, and a voxel
    /// more for rounding. `None` when that misses the level.
    fn region_box(&self, r: &RegionMask) -> Option<([usize; 3], [usize; 3])> {
        let (rlo, rhi) = r.bbox();
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for c in 0..8 {
            let at = |a: usize| {
                if c & (1 << a) == 0 {
                    rlo[a] as f64 - 0.5
                } else {
                    rhi[a] as f64 + 0.5
                }
            };
            let p = r.origin
                + r.axes[0] * (at(0) * r.spacing[0])
                + r.axes[1] * (at(1) * r.spacing[1])
                + r.axes[2] * (at(2) * r.spacing[2]);
            let q = self.patient_to_index(p);
            for a in 0..3 {
                lo[a] = lo[a].min(q[a]);
                hi[a] = hi[a].max(q[a]);
            }
        }
        let mut blo = [0usize; 3];
        let mut bhi = [0usize; 3];
        for a in 0..3 {
            let top = (self.dims[a] - 2) as f64;
            let l = (lo[a].floor() - 1.0).max(0.0);
            let h = (hi[a].ceil() + 1.0).min(top);
            if l.is_nan() || h.is_nan() || l > h {
                return None;
            }
            blo[a] = l as usize;
            bhi[a] = h as usize;
        }
        Some((blo, bhi))
    }

    /// Fixed-image points of every eligible voxel, thinned by `stride`, with
    /// the image value there - the sample set the dense (plastimatch) engine
    /// works on. Deterministic: the same volume always yields the same set.
    fn dense_samples(&self, stride: usize) -> Vec<(Vec3, f32)> {
        let stride = stride.max(1);
        let [nx, ny, _] = self.dims;
        self.eligible
            .par_iter()
            .step_by(stride)
            .map(|&o| {
                let o = o as usize;
                let k = o / (nx * ny);
                let rem = o - k * nx * ny;
                (
                    self.index_to_patient((rem % nx) as f64, (rem / nx) as f64, k as f64),
                    self.data[o],
                )
            })
            .collect()
    }

    #[inline]
    fn at(&self, i: usize, j: usize, k: usize) -> f32 {
        self.data[k * self.dims[0] * self.dims[1] + j * self.dims[0] + i]
    }

    /// The largest voxel dimension of this level, mm.
    fn max_spacing(&self) -> f64 {
        self.spacing.iter().cloned().fold(0.0f64, f64::max)
    }

    /// [1 2 1]/4 smoothing + factor-2 decimation along axes with ≥ 8 voxels.
    fn downsample(&self) -> RegImage {
        let f = |n: usize| if n >= 8 { n / 2 } else { n };
        let (nx, ny, nz) = (self.dims[0], self.dims[1], self.dims[2]);
        let (mx, my, mz) = (f(nx), f(ny), f(nz));
        let (dx, dy, dz) = (nx / mx.max(1), ny / my.max(1), nz / mz.max(1));
        let mut out = vec![0.0f32; mx * my * mz];
        let smooth = |c: i64, n: usize, half: bool| -> [usize; 3] {
            let c = if half { c * 2 } else { c };
            let cl = (c - 1).clamp(0, n as i64 - 1) as usize;
            let cc = c.clamp(0, n as i64 - 1) as usize;
            let cr = (c + 1).clamp(0, n as i64 - 1) as usize;
            [cl, cc, cr]
        };
        out.par_chunks_mut(mx * my)
            .enumerate()
            .for_each(|(k, plane)| {
                let ks = smooth(k as i64, nz, dz == 2);
                for j in 0..my {
                    let js = smooth(j as i64, ny, dy == 2);
                    for i in 0..mx {
                        let is = smooth(i as i64, nx, dx == 2);
                        let mut acc = 0.0f32;
                        let wz = [0.25f32, 0.5, 0.25];
                        let wy = [0.25f32, 0.5, 0.25];
                        let wx = [0.25f32, 0.5, 0.25];
                        for (kz, &kk) in ks.iter().enumerate() {
                            for (jy, &jj) in js.iter().enumerate() {
                                for (ix, &ii) in is.iter().enumerate() {
                                    acc += wz[kz] * wy[jy] * wx[ix] * self.at(ii, jj, kk);
                                }
                            }
                        }
                        plane[j * mx + i] = acc;
                    }
                }
            });
        RegImage {
            data: Arc::new(out),
            dims: [mx, my, mz],
            spacing: [
                self.spacing[0] * dx as f64,
                self.spacing[1] * dy as f64,
                self.spacing[2] * dz as f64,
            ],
            origin: self.origin
                + self.axes[0] * (0.5 * self.spacing[0] * (dx as f64 - 1.0))
                + self.axes[1] * (0.5 * self.spacing[1] * (dy as f64 - 1.0))
                + self.axes[2] * (0.5 * self.spacing[2] * (dz as f64 - 1.0)),
            axes: self.axes,
            eligible: Arc::default(),
            sampled: Arc::default(),
        }
    }

    fn patient_to_index(&self, p: Vec3) -> [f64; 3] {
        let d = p - self.origin;
        [
            d.dot(self.axes[0]) / self.spacing[0],
            d.dot(self.axes[1]) / self.spacing[1],
            d.dot(self.axes[2]) / self.spacing[2],
        ]
    }

    fn index_to_patient(&self, i: f64, j: f64, k: f64) -> Vec3 {
        self.origin
            + self.axes[0] * (i * self.spacing[0])
            + self.axes[1] * (j * self.spacing[1])
            + self.axes[2] * (k * self.spacing[2])
    }

    /// Trilinear sample at fractional voxel indices that the caller has
    /// already constrained to `[0, dim - 1)`. No gradient, no bounds check -
    /// this is the sampler used when drawing fixed-image samples, which is
    /// the hottest loop of the whole registration.
    #[inline]
    fn value_at_index(&self, u: f64, v: f64, w: f64) -> f32 {
        let [nx, ny, _] = self.dims;
        let i0 = u as usize;
        let j0 = v as usize;
        let k0 = w as usize;
        let fu = (u - i0 as f64) as f32;
        let fv = (v - j0 as f64) as f32;
        let fw = (w - k0 as f64) as f32;
        let o = k0 * nx * ny + j0 * nx + i0;
        let d = &self.data;
        let c00 = d[o] + (d[o + 1] - d[o]) * fu;
        let c10 = d[o + nx] + (d[o + nx + 1] - d[o + nx]) * fu;
        let p = o + nx * ny;
        let c01 = d[p] + (d[p + 1] - d[p]) * fu;
        let c11 = d[p + nx] + (d[p + nx + 1] - d[p + nx]) * fu;
        let c0 = c00 + (c10 - c00) * fv;
        let c1 = c01 + (c11 - c01) * fv;
        c0 + (c1 - c0) * fw
    }

    /// Trilinear sample + analytic gradient of the interpolant, in patient
    /// coordinates. `None` outside the volume.
    fn sample_grad(&self, p: Vec3) -> Option<(f32, Vec3)> {
        let [u, v, w] = self.patient_to_index(p);
        let [nx, ny, nz] = self.dims;
        if u < 0.0 || v < 0.0 || w < 0.0 {
            return None;
        }
        let i0 = u.floor() as usize;
        let j0 = v.floor() as usize;
        let k0 = w.floor() as usize;
        if i0 + 1 >= nx || j0 + 1 >= ny || k0 + 1 >= nz {
            return None;
        }
        let fu = (u - i0 as f64) as f32;
        let fv = (v - j0 as f64) as f32;
        let fw = (w - k0 as f64) as f32;

        let c000 = self.at(i0, j0, k0);
        let c100 = self.at(i0 + 1, j0, k0);
        let c010 = self.at(i0, j0 + 1, k0);
        let c110 = self.at(i0 + 1, j0 + 1, k0);
        let c001 = self.at(i0, j0, k0 + 1);
        let c101 = self.at(i0 + 1, j0, k0 + 1);
        let c011 = self.at(i0, j0 + 1, k0 + 1);
        let c111 = self.at(i0 + 1, j0 + 1, k0 + 1);

        let c00 = c000 + (c100 - c000) * fu;
        let c10 = c010 + (c110 - c010) * fu;
        let c01 = c001 + (c101 - c001) * fu;
        let c11 = c011 + (c111 - c011) * fu;
        let c0 = c00 + (c10 - c00) * fv;
        let c1 = c01 + (c11 - c01) * fv;
        let val = c0 + (c1 - c0) * fw;

        // Analytic derivatives of the trilinear interpolant (index space).
        let du = ((c100 - c000) * (1.0 - fv) + (c110 - c010) * fv) * (1.0 - fw)
            + ((c101 - c001) * (1.0 - fv) + (c111 - c011) * fv) * fw;
        let dv = ((c010 - c000) * (1.0 - fu) + (c110 - c100) * fu) * (1.0 - fw)
            + ((c011 - c001) * (1.0 - fu) + (c111 - c101) * fu) * fw;
        let dw = (c001 - c000) * (1.0 - fu) * (1.0 - fv)
            + (c101 - c100) * fu * (1.0 - fv)
            + (c011 - c010) * (1.0 - fu) * fv
            + (c111 - c110) * fu * fv;

        let grad = self.axes[0] * (du as f64 / self.spacing[0])
            + self.axes[1] * (dv as f64 / self.spacing[1])
            + self.axes[2] * (dw as f64 / self.spacing[2]);
        Some((val, grad))
    }

    /// Intensity range over the eligible voxels - what the mutual-
    /// information histogram is binned over.
    fn eligible_range(&self) -> (f32, f32) {
        if self.eligible.is_empty() {
            return (0.0, 1.0);
        }
        self.eligible
            .par_iter()
            .map(|&o| {
                let v = self.data[o as usize];
                (v, v)
            })
            .reduce(|| (f32::MAX, f32::MIN), |a, b| (a.0.min(b.0), a.1.max(b.1)))
    }
}

// ---------------------------------------------------------------------------
// Random coordinate sampler (xorshift; deterministic per level for
// reproducibility, fresh samples every iteration - elastix RandomCoordinate
// with NewSamplesEveryIteration=true)
// ---------------------------------------------------------------------------

pub(crate) struct XorShift(u64);

impl XorShift {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Deterministic per-sample stream derived from a base seed, so the parallel
/// draw below produces the same sample set as a serial one would.
#[inline]
fn stream(seed: u64, i: usize) -> XorShift {
    let mut x = seed ^ (i as u64).wrapping_mul(0x9E3779B97F4A7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58476D1CE4E5B9);
    x ^= x >> 27;
    XorShift(x | 1)
}

/// One iteration's sample set: fixed-space points with fixed image values.
///
/// Draws uniformly from the pre-built eligible-voxel list (see
/// [`RegImage::prepare_sampling`]) and jitters within the cell, which keeps
/// elastix's *RandomCoordinate* continuous sampling while removing the
/// rejection loop entirely - every draw is a hit, so the work is exactly `n`
/// interpolations and can run in parallel.
fn draw_samples(fixed: &RegImage, n: usize, rng: &mut XorShift) -> Vec<(Vec3, f32)> {
    let m = fixed.eligible.len();
    if m == 0 || n == 0 {
        return Vec::new();
    }
    let [nx, ny, _] = fixed.dims;
    let seed = rng.next_u64();
    (0..n)
        .into_par_iter()
        .map(|s| {
            let mut r = stream(seed, s);
            let o = fixed.eligible[(r.next_u64() % m as u64) as usize] as usize;
            let k = o / (nx * ny);
            let rem = o - k * nx * ny;
            let (j, i) = (rem / nx, rem % nx);
            // Sub-voxel jitter inside the cell (indices stay in range because
            // `prepare_sampling` excluded the far boundary).
            let u = i as f64 + r.next_f64();
            let v = j as f64 + r.next_f64();
            let w = k as f64 + r.next_f64();
            (
                fixed.index_to_patient(u, v, w),
                fixed.value_at_index(u, v, w),
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Metric evaluation (mean squared difference, elastix AdvancedMeanSquares)
// ---------------------------------------------------------------------------

/// MSD metric only (no gradient) - used for reporting.
fn msd_value(fixed: &RegImage, moving: &RegImage, t: &Transform3, n: usize) -> f64 {
    let mut rng = XorShift(0xD1B54A32D192ED03);
    let samples = draw_samples(fixed, n, &mut rng);
    let (sum, cnt) = crate::par::ordered_fold(
        &samples,
        |part, _| {
            let (mut sum, mut cnt) = (0.0f64, 0usize);
            for &(p, f) in part {
                if let Some((m, _)) = moving.sample_grad(t.map(p)) {
                    sum += (m - f) as f64 * (m - f) as f64;
                    cnt += 1;
                }
            }
            (sum, cnt)
        },
        |a, b| (a.0 + b.0, a.1 + b.1),
        (0.0, 0),
    );
    if cnt == 0 {
        f64::MAX
    } else {
        sum / cnt as f64
    }
}

/// Centre of gravity of the voxels at or above `threshold`.
///
/// It sets the initial translation, so it is summed in a fixed order
/// (`crate::par`): the same images give the same starting point every run.
pub(crate) fn center_of_gravity(img: &RegImage, threshold: f32) -> Option<Vec3> {
    let [nx, ny, _] = img.dims;
    let (sum, n) = crate::par::ordered_fold(
        &img.data,
        |part, off| {
            let mut acc = (Vec3::ZERO, 0usize);
            for (i, &v) in part.iter().enumerate() {
                if v < threshold {
                    continue;
                }
                let o = off + i;
                let k = o / (nx * ny);
                let rem = o - k * nx * ny;
                acc.0 =
                    acc.0 + img.index_to_patient((rem % nx) as f64, (rem / nx) as f64, k as f64);
                acc.1 += 1;
            }
            acc
        },
        |a, b| (a.0 + b.0, a.1 + b.1),
        (Vec3::ZERO, 0),
    );
    (n > 0).then(|| sum * (1.0 / n as f64))
}

/// Centre of gravity of the eligible voxels of a prepared fixed image.
pub(crate) fn eligible_center_of_gravity(img: &RegImage) -> Option<Vec3> {
    let [nx, ny, _] = img.dims;
    let (sum, n) = crate::par::ordered_fold(
        &img.eligible,
        |part, _| {
            let mut acc = (Vec3::ZERO, 0usize);
            for &o in part {
                let o = o as usize;
                let k = o / (nx * ny);
                let rem = o - k * nx * ny;
                acc.0 =
                    acc.0 + img.index_to_patient((rem % nx) as f64, (rem / nx) as f64, k as f64);
                acc.1 += 1;
            }
            acc
        },
        |a, b| (a.0 + b.0, a.1 + b.1),
        (Vec3::ZERO, 0),
    );
    (n > 0).then(|| sum * (1.0 / n as f64))
}

// ---------------------------------------------------------------------------
// Top-level: build the pyramids and dispatch to an engine
// ---------------------------------------------------------------------------

fn build_pyramid(img: RegImage, levels: usize) -> Vec<RegImage> {
    // pyramid[0] = coarsest … pyramid[levels-1] = full resolution.
    let mut pyr = vec![img];
    for _ in 1..levels {
        let next = pyr.last().unwrap().downsample();
        pyr.push(next);
    }
    pyr.reverse();
    pyr
}

/// Image pyramids kept from one registration to the next.
///
/// A workflow registers the same volumes again and again - the reference
/// phase against every other phase, and each phase once globally, once per
/// structure and once more deformably - and every registration used to
/// convert both volumes to floating point and smooth them down the pyramid
/// afresh: about half a second a volume on a small machine, most of a
/// minute over a ten-phase motion analysis. Handed a cache,
/// [`register_cached`] builds each volume's pyramid once and shares its
/// voxels with every later run, and the fixed pyramid's sampling list of a
/// run without a region with every later run of the same threshold; a
/// local run walks only its region's box. The results are the same to the
/// bit - the voxels and the lists are.
///
/// It holds the pyramids of the two volumes used last, and a weak reference
/// to each volume: a volume that is gone cannot be mistaken for a new one
/// allocated where it was.
#[derive(Default)]
pub struct PyramidCache {
    /// Most recently used last.
    entries: Vec<(std::sync::Weak<Volume>, usize, Vec<RegImage>)>,
}

impl PyramidCache {
    /// How many volumes' pyramids are kept: a registration's two.
    const KEEP: usize = 2;

    /// The pyramid of `vol` with `levels` levels, built if it is not kept.
    fn pyramid(&mut self, vol: &Arc<Volume>, levels: usize) -> Vec<RegImage> {
        // A volume nobody holds any more (a cache let it go) takes its
        // pyramid with it rather than leaving it pinned here.
        self.entries.retain(|(w, _, _)| w.strong_count() > 0);
        let at = self
            .entries
            .iter()
            .position(|(w, l, _)| *l == levels && std::ptr::eq(w.as_ptr(), Arc::as_ptr(vol)));
        let entry = match at {
            Some(i) => self.entries.remove(i),
            None => {
                let pyr = build_pyramid(RegImage::from_volume(vol), levels);
                (Arc::downgrade(vol), levels, pyr)
            }
        };
        let pyr = entry.2.clone();
        self.entries.push(entry);
        if self.entries.len() > Self::KEEP {
            self.entries.remove(0);
        }
        pyr
    }
}

/// Everything an engine gets: the two pyramids, the rotation centre, the
/// fixed volume and the run's parameters.
pub(crate) struct RegSetup<'a> {
    pub fixed: Vec<RegImage>,
    pub moving: Vec<RegImage>,
    /// Fixed-image (or region) centre - the point rotations are taken about
    /// and the anchor of the parameter scaling.
    pub center: Vec3,
    /// The alignment a run without a `start` begins from (about `center`).
    pub init: RigidTransform,
    pub fixed_vol: &'a Volume,
    pub params: &'a RegParams,
}

impl RegSetup<'_> {
    /// Index of the full-resolution level.
    fn finest(&self) -> usize {
        self.fixed.len() - 1
    }
}

/// What an engine hands back before the analytics are computed.
pub(crate) struct EngineOutput {
    pub transform: Transform3,
    pub iterations: usize,
    /// The engine's own final cost, in whatever units it minimizes.
    pub final_metric: f64,
}

/// The fraction of fixed-image samples that land inside the moving image
/// at the identity: 1 for two volumes of one frame, 0 for two that do not
/// overlap at all.
fn overlap_at_identity(fixed: &RegImage, moving: &RegImage) -> f64 {
    let mut rng = XorShift(0x2545F4914F6CDD1D);
    let samples = draw_samples(fixed, 2000, &mut rng);
    if samples.is_empty() {
        return 0.0;
    }
    let inside = samples
        .iter()
        .filter(|&&(p, _)| moving.sample_grad(p).is_some())
        .count();
    inside as f64 / samples.len() as f64
}

/// The rigid transform a run without a `start` begins from, per
/// [`Init`]. The pyramids are coarsest-first; the centres of gravity come
/// from the coarsest level, which is what plastimatch's `align_center` used
/// and is plenty for a starting translation.
fn resolve_init(
    params: &RegParams,
    fixed: &[RegImage],
    moving: &[RegImage],
    center: Vec3,
    progress: &Progress,
) -> RigidTransform {
    let translation = |t: Vec3| RigidTransform::new([0.0, 0.0, 0.0, t.x, t.y, t.z], center);
    let by_gravity = || {
        progress.set("Initialising: matching the centres of gravity");
        let cf = eligible_center_of_gravity(&fixed[0]);
        let cm = center_of_gravity(&moving[0], params.fixed_threshold);
        match (cf, cm) {
            (Some(cf), Some(cm)) => translation(cm - cf),
            _ => RigidTransform::identity(center),
        }
    };
    let local = params.region.is_some();
    match params.init {
        Init::Identity => RigidTransform::identity(center),
        Init::Points { fixed, moving } => translation(moving - fixed),
        Init::CenterOfGravity if local => RigidTransform::identity(center),
        Init::CenterOfGravity => by_gravity(),
        Init::Auto if local => RigidTransform::identity(center),
        // plastimatch always matched the centres of gravity of a global run;
        // elastix starts from the identity when the images overlap, which
        // is every same-frame pair, and only reaches for the centres when
        // they do not.
        Init::Auto if params.method == RegMethod::PlastimatchBSpline => by_gravity(),
        Init::Auto => {
            let finest = fixed.len() - 1;
            if overlap_at_identity(&fixed[finest], &moving[finest]) >= 0.5 {
                RigidTransform::identity(center)
            } else {
                by_gravity()
            }
        }
    }
}

/// Register `moving` onto `fixed`. Returns the transform mapping fixed
/// patient coordinates to moving patient coordinates.
pub fn register(
    fixed_vol: &Volume,
    moving_vol: &Volume,
    params: &RegParams,
    progress: &Progress,
) -> Result<RegistrationResult> {
    register_with(
        fixed_vol,
        moving_vol,
        params,
        progress,
        &mut |vol, levels| build_pyramid(RegImage::from_volume(vol), levels),
    )
}

/// [`register`], taking the image pyramids from `cache` when it holds them
/// and leaving them there for the next run.
pub fn register_cached(
    fixed_vol: &Arc<Volume>,
    moving_vol: &Arc<Volume>,
    params: &RegParams,
    cache: &mut PyramidCache,
    progress: &Progress,
) -> Result<RegistrationResult> {
    register_with(
        fixed_vol,
        moving_vol,
        params,
        progress,
        &mut |vol, levels| {
            // The two volumes are the only ones asked for, so which one is meant
            // follows from the address.
            let vol = if std::ptr::eq(vol, &**fixed_vol) {
                fixed_vol
            } else {
                moving_vol
            };
            cache.pyramid(vol, levels)
        },
    )
}

/// A volume's pyramid: coarsest level first.
type PyramidFn<'a> = dyn FnMut(&Volume, usize) -> Vec<RegImage> + 'a;

fn register_with(
    fixed_vol: &Volume,
    moving_vol: &Volume,
    params: &RegParams,
    progress: &Progress,
    pyramid: &mut PyramidFn,
) -> Result<RegistrationResult> {
    let t_start = std::time::Instant::now();
    if params.metric == Metric::SurfaceDistance {
        bail!("the surface distance is the metric of registration::shape, not of an image engine");
    }

    // The landmark warp never looks at a voxel, so it skips the pyramids
    // entirely - building them for a geometric interpolation would be
    // several seconds of pure waste on a 512³ study.
    if params.method == RegMethod::PlastimatchLandmark {
        progress.set("Solving the landmark system");
        let out = landmark::run(params)?;
        let transform = Arc::new(out.transform);
        progress.set("Measuring the deformation");
        let mut analysis = analysis::analyse(fixed_vol, &transform, params.region.as_deref());
        analysis.overlap =
            analysis::overlap(fixed_vol, moving_vol, &transform, params.region.as_deref());
        progress.set("done");
        return Ok(RegistrationResult {
            transform,
            method: params.method,
            metric: params.metric,
            initial_metric: out.final_metric,
            final_metric: out.final_metric,
            iterations_run: out.iterations,
            elapsed_secs: t_start.elapsed().as_secs_f64(),
            region: params.region.as_ref().map(|r| r.name.clone()),
            analysis,
        });
    }

    progress.set("Building image pyramids");
    let mut fixed_pyr = pyramid(fixed_vol, params.levels);
    let moving_pyr = pyramid(moving_vol, params.levels);
    let fixed_full = fixed_pyr.last().expect("a pyramid has a level");

    // Centre of rotation: the fixed image's geometric centre, or the
    // region's when the run is local - rotating a tumour about the patient's
    // centre would put the whole recovered angle into the translation.
    let center = match params.region.as_deref() {
        None => fixed_full.index_to_patient(
            (fixed_full.dims[0] as f64 - 1.0) * 0.5,
            (fixed_full.dims[1] as f64 - 1.0) * 0.5,
            (fixed_full.dims[2] as f64 - 1.0) * 0.5,
        ),
        Some(r) => {
            let (lo, hi) = r.bbox();
            fixed_vol.voxel_to_patient(
                (lo[0] + hi[0]) as f64 * 0.5,
                (lo[1] + hi[1]) as f64 * 0.5,
                (lo[2] + hi[2]) as f64 * 0.5,
            )
        }
    };

    // Eligible-voxel lists (the fixed-image mask, intersected with the region
    // when the run is local) are built once per level instead of being
    // re-derived by rejection on every iteration.
    for img in &mut fixed_pyr {
        img.prepare_sampling(params.fixed_threshold, params.region.as_deref());
    }
    if fixed_pyr.iter().all(|i| i.eligible.is_empty()) {
        match &params.region {
            Some(r) => bail!(
                "no fixed-image voxels inside '{}' above the sampling threshold - \
                 lower the threshold or widen the margin",
                r.name
            ),
            None => {
                bail!("no fixed-image voxels above the sampling threshold - lower it and retry")
            }
        }
    }

    let init = resolve_init(params, &fixed_pyr, &moving_pyr, center, progress);
    let setup = RegSetup {
        fixed: fixed_pyr,
        moving: moving_pyr,
        center,
        init,
        fixed_vol,
        params,
    };

    // The "before" of the report is what the engine starts from - the
    // initialisation, or the alignment being refined.
    let initial = match &params.start {
        Some(s) => (**s).clone(),
        None => Transform3::rigid_only(setup.init.clone()),
    };
    let finest = setup.finest();
    let initial_msd = msd_value(
        &setup.fixed[finest],
        &setup.moving[finest],
        &initial,
        params.samples.max(2000),
    );

    let out = match params.method {
        RegMethod::ElastixRigid | RegMethod::ElastixBSpline => elastix::run(&setup, progress)?,
        RegMethod::PlastimatchBSpline => plastimatch::run(&setup, progress)?,
        RegMethod::PlastimatchLandmark => unreachable!("handled above"),
        // Not something anyone asks to run: a given matrix is installed
        // directly, never optimized towards.
        RegMethod::Given => bail!("a given transform matrix is not a registration to run"),
        RegMethod::ShapeRigid | RegMethod::ShapeDeformable => {
            bail!("a registration by structures runs through registration::shape::register")
        }
        RegMethod::Projective => {
            bail!("a 2D/3D registration runs through registration::projective::register_2d3d")
        }
    };

    // Whatever the engine minimized, the reported before/after pair is in
    // the same units - otherwise the two numbers cannot be compared.
    let (initial_metric, final_metric) = match params.metric {
        Metric::MeanSquares => (
            initial_msd,
            msd_value(
                &setup.fixed[finest],
                &setup.moving[finest],
                &out.transform,
                params.samples.max(2000),
            ),
        ),
        Metric::MutualInformation => (
            plastimatch::mi_value(&setup, &initial),
            plastimatch::mi_value(&setup, &out.transform),
        ),
        Metric::SurfaceDistance => {
            bail!(
                "the surface distance is the metric of registration::shape, not of an image engine"
            )
        }
        Metric::Projective(_) => {
            bail!("a 2D/3D measure is the metric of registration::projective, not of a 3D engine")
        }
    };

    let transform = Arc::new(out.transform);
    progress.set("Measuring the deformation");
    let mut analysis = analysis::analyse(fixed_vol, &transform, params.region.as_deref());
    // Both images are in hand exactly here and nowhere later, so the overlap
    // is measured now and travels with the result to whatever displays it.
    progress.set("Measuring the overlap");
    analysis.overlap =
        analysis::overlap(fixed_vol, moving_vol, &transform, params.region.as_deref());

    progress.set("done");
    Ok(RegistrationResult {
        transform,
        method: params.method,
        metric: params.metric,
        initial_metric,
        final_metric,
        iterations_run: out.iterations,
        elapsed_secs: t_start.elapsed().as_secs_f64(),
        region: params.region.as_ref().map(|r| r.name.clone()),
        analysis,
    })
}

/// Which way a [`Transform3`] is followed from the grid being filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// The grid is the fixed image's: sample the moving image at `map(p)`.
    FixedToMoving,
    /// The grid is the moving image's: sample the fixed image at `unmap(p)`.
    MovingToFixed,
}

/// Trilinear value of `vol` at patient point `p`, the outermost voxel
/// centres included (where [`Volume::sample_patient`] stops one short);
/// `None` outside.
fn sample_closed(vol: &Volume, p: Vec3) -> Option<f32> {
    let c = vol.patient_to_voxel(p);
    let mut i0 = [0usize; 3];
    let mut f = [0f32; 3];
    for a in 0..3 {
        let n = vol.dims[a];
        let u = c[a];
        if n == 0 || u < -1e-4 || u > (n - 1) as f64 + 1e-4 {
            return None;
        }
        let u = u.clamp(0.0, (n - 1) as f64);
        let lo = (u.floor() as usize).min(n.saturating_sub(2));
        i0[a] = lo;
        f[a] = if n == 1 { 0.0 } else { (u - lo as f64) as f32 };
    }
    let at = |di: usize, dj: usize, dk: usize| -> f32 {
        let i = (i0[0] + di).min(vol.dims[0] - 1);
        let j = (i0[1] + dj).min(vol.dims[1] - 1);
        let k = (i0[2] + dk).min(vol.dims[2] - 1);
        vol.index(i, j, k) as f32
    };
    let x00 = at(0, 0, 0) + (at(1, 0, 0) - at(0, 0, 0)) * f[0];
    let x10 = at(0, 1, 0) + (at(1, 1, 0) - at(0, 1, 0)) * f[0];
    let x01 = at(0, 0, 1) + (at(1, 0, 1) - at(0, 0, 1)) * f[0];
    let x11 = at(0, 1, 1) + (at(1, 1, 1) - at(0, 1, 1)) * f[0];
    let y0 = x00 + (x10 - x00) * f[1];
    let y1 = x01 + (x11 - x01) * f[1];
    Some(y0 + (y1 - y0) * f[2])
}

/// `vol` resampled (trilinear) onto `grid` through a registration: every
/// voxel of `grid` is a patient point of the image on that grid, carried by
/// `t` into `vol`'s frame (`None`: the two share a frame). `NaN` where the
/// point falls outside `vol`. `Volume::data` order of `grid`.
///
/// What comparing two images voxel by voxel needs - a synthetic CT against
/// the planning CT it stands in for, on the synthetic CT's own lattice.
pub fn resample_through(
    vol: &Volume,
    grid: &crate::volume::Grid,
    t: Option<(&Transform3, Direction)>,
) -> Vec<f32> {
    let [nx, ny, nz] = grid.dims;
    let mut out = vec![f32::NAN; nx * ny * nz];
    let du = grid.row_dir * grid.spacing[0];
    let dv = grid.col_dir * grid.spacing[1];
    let dw = grid.normal * grid.spacing[2];
    out.par_chunks_mut((nx * ny).max(1))
        .enumerate()
        .for_each(|(k, plane)| {
            let p0 = grid.origin + dw * k as f64;
            for (j, row) in plane.chunks_exact_mut(nx.max(1)).enumerate() {
                let mut p = p0 + dv * j as f64;
                for o in row.iter_mut() {
                    let q = match t {
                        None => p,
                        Some((t, Direction::FixedToMoving)) => t.map(p),
                        Some((t, Direction::MovingToFixed)) => t.unmap(p),
                    };
                    if let Some(v) = sample_closed(vol, q) {
                        *o = v;
                    }
                    p = p + du;
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(dims: [usize; 3]) -> Volume {
        Volume {
            rescale: crate::volume::Rescale::IDENTITY,
            data: vec![0i16; dims[0] * dims[1] * dims[2]],
            dims,
            spacing: [2.0, 2.0, 2.0],
            origin: Vec3::ZERO,
            row_dir: Vec3::new(1.0, 0.0, 0.0),
            col_dir: Vec3::new(0.0, 1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            frame_of_reference_uid: String::new(),
            min_value: 0,
            max_value: 1,
        }
    }

    #[test]
    fn resampling_through_a_shift_reads_the_shifted_voxels() {
        let mut vol = cube([6, 5, 4]);
        for (n, v) in vol.data.iter_mut().enumerate() {
            *v = n as i16;
        }
        let grid = vol.grid();
        // Same frame: every voxel, the edges included, comes back as it is.
        let same = resample_through(&vol, &grid, None);
        assert!(same.iter().zip(&vol.data).all(|(a, &b)| *a == b as f32));
        // Fixed point p is moving point p + 2 mm in x: one voxel along i.
        let t = Transform3::rigid_only(RigidTransform::new(
            [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            Vec3::ZERO,
        ));
        let r = resample_through(&vol, &grid, Some((&t, Direction::FixedToMoving)));
        assert_eq!(r[0], vol.index(1, 0, 0) as f32);
        assert!(r[5].is_nan(), "past the last column");
        let back = resample_through(&vol, &grid, Some((&t, Direction::MovingToFixed)));
        assert!(back[0].is_nan());
        assert_eq!(back[1], vol.index(0, 0, 0) as f32);
    }

    #[test]
    fn a_region_dilates_by_the_requested_margin() {
        let dims = [20, 20, 20];
        let vol = cube(dims);
        let mut mask = vec![0u8; dims[0] * dims[1] * dims[2]];
        mask[10 * dims[0] * dims[1] + 10 * dims[0] + 10] = 1;
        let bare = RegionMask::from_mask(&vol, &mask, "seed".into(), 0.0).unwrap();
        assert_eq!(bare.voxels(), 1);
        assert_eq!(bare.bbox(), ([10, 10, 10], [10, 10, 10]));
        assert!(bare.contains(vol.voxel_to_patient(10.0, 10.0, 10.0)));
        assert!(!bare.contains(vol.voxel_to_patient(11.0, 10.0, 10.0)));

        // 4 mm at 2 mm voxels = two voxels each way: a 5×5×5 block.
        let grown = RegionMask::from_mask(&vol, &mask, "grown".into(), 4.0).unwrap();
        assert_eq!(grown.voxels(), 125);
        assert_eq!(grown.bbox(), ([8, 8, 8], [12, 12, 12]));
        assert!(grown.contains(vol.voxel_to_patient(12.0, 10.0, 10.0)));
        assert!(!grown.contains(vol.voxel_to_patient(13.0, 10.0, 10.0)));
        assert!((grown.cm3() - 125.0 * 8.0 / 1000.0).abs() < 1e-9);
    }

    /// A region worked out in the structure's box is the one the
    /// whole-volume passes give, inside and against the volume's faces.
    #[test]
    fn a_region_built_in_its_box_matches_the_whole_volume() {
        let dims = [37, 29, 23];
        let mut vol = cube(dims);
        vol.spacing = [0.9, 1.3, 2.5];
        let cases: [&[(usize, usize, usize)]; 3] = [
            &[(18, 14, 11)],
            &[(0, 3, 5), (2, 4, 6)],
            &[(36, 28, 22), (30, 20, 2)],
        ];
        for cells in cases {
            let mut mask = vec![0u8; dims[0] * dims[1] * dims[2]];
            for &(i, j, k) in cells {
                mask[(k * dims[1] + j) * dims[0] + i] = 1;
            }
            for margin in [0.0, 2.0, 4.7, 30.0] {
                let r = RegionMask::from_mask(&vol, &mask, "r".into(), margin).unwrap();
                let mut whole = mask.clone();
                for (axis, &spacing) in vol.spacing.iter().enumerate() {
                    let rr = (margin / spacing).round() as usize;
                    if rr > 0 {
                        dilate_axis(&mut whole, dims, axis, rr);
                    }
                }
                assert!(r.mask == whole, "{cells:?} {margin}");
                assert_eq!(r.voxels(), crate::morphology::count_set(&whole));
                assert_eq!(Some(r.bbox()), crate::morphology::mask_bbox(&whole, dims));
            }
        }
    }

    /// The eligible list of a local run, walked over the region's box only,
    /// is the list the walk over the whole level gives, at every level of
    /// a pyramid on an oblique, anisotropic lattice; a run without a region
    /// takes the list of an earlier one of the same threshold.
    #[test]
    fn sampling_a_region_walks_its_box_and_finds_the_same_voxels() {
        let dims = [40, 34, 26];
        let mut vol = cube(dims);
        vol.spacing = [0.8, 1.1, 2.4];
        let a = 0.35f64;
        vol.row_dir = Vec3::new(a.cos(), a.sin(), 0.0);
        vol.col_dir = Vec3::new(-a.sin(), a.cos(), 0.0);
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        for v in vol.data.iter_mut() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *v = (x % 2000) as i16 - 1000;
        }
        let mut mask = vec![0u8; vol.data.len()];
        for k in 8..15 {
            for j in 10..19 {
                for i in 14..27 {
                    mask[(k * dims[1] + j) * dims[0] + i] = 1;
                }
            }
        }
        let region = RegionMask::from_mask(&vol, &mask, "r".into(), 3.0).unwrap();
        let whole_walk = |img: &RegImage, thr: f32, region: Option<&RegionMask>| -> Vec<u32> {
            let [nx, ny, nz] = img.dims;
            let mut out = Vec::new();
            for k in 0..nz - 1 {
                for j in 0..ny - 1 {
                    for i in 0..nx - 1 {
                        let o = (k * ny + j) * nx + i;
                        if img.data[o] < thr {
                            continue;
                        }
                        let p = img.index_to_patient(i as f64, j as f64, k as f64);
                        if region.is_none_or(|r| r.contains(p)) {
                            out.push(o as u32);
                        }
                    }
                }
            }
            out
        };
        let pyramid = build_pyramid(RegImage::from_volume(&vol), 3);
        for img in &pyramid {
            let mut local = img.clone();
            local.prepare_sampling(-200.0, Some(&region));
            let want = whole_walk(img, -200.0, Some(&region));
            assert!(!want.is_empty());
            assert_eq!(*local.eligible, want, "level {:?}", img.dims);
            let mut first = img.clone();
            first.prepare_sampling(-200.0, None);
            assert_eq!(*first.eligible, whole_walk(img, -200.0, None));
            let mut again = img.clone();
            again.prepare_sampling(-200.0, None);
            assert!(Arc::ptr_eq(&first.eligible, &again.eligible), "kept");
            let mut other = img.clone();
            other.prepare_sampling(100.0, None);
            assert_eq!(*other.eligible, whole_walk(img, 100.0, None));
        }
    }

    #[test]
    fn an_empty_or_mismatched_mask_is_not_a_region() {
        let vol = cube([8, 8, 8]);
        assert!(RegionMask::from_mask(&vol, &vec![0u8; 8 * 8 * 8], "empty".into(), 5.0).is_none());
        assert!(RegionMask::from_mask(&vol, &[1u8; 4], "wrong size".into(), 0.0).is_none());
    }

    #[test]
    fn a_local_control_lattice_covers_the_region_not_the_volume() {
        let dims = [64, 64, 64];
        let vol = cube(dims);
        let mut mask = vec![0u8; dims[0] * dims[1] * dims[2]];
        for k in 30..34 {
            for j in 30..34 {
                for i in 30..34 {
                    mask[k * dims[0] * dims[1] + j * dims[0] + i] = 1;
                }
            }
        }
        let region = RegionMask::from_mask(&vol, &mask, "roi".into(), 0.0).unwrap();
        let global = BSplineTransform::for_region(&vol, None, 8.0);
        let local = BSplineTransform::for_region(&vol, Some(&region), 8.0);
        assert!(
            local.control_points() < global.control_points() / 8,
            "{} vs {}",
            local.control_points(),
            global.control_points()
        );
        // The lattice must still support every point of the region.
        for (i, j, k) in [(30, 30, 30), (33, 33, 33), (31, 32, 33)] {
            let p = vol.voxel_to_patient(i as f64, j as f64, k as f64);
            assert!(local.support(p).is_some(), "{i},{j},{k} unsupported");
        }
    }

    #[test]
    fn methods_are_labelled_and_grouped_by_toolbox() {
        assert_eq!(RegMethod::ALL.len(), 4);
        for m in RegMethod::ALL {
            assert!(!m.label().is_empty() && !m.short().is_empty() && !m.hint().is_empty());
            assert!(matches!(m.family(), "elastix" | "plastimatch"));
        }
        assert!(!RegMethod::ElastixRigid.is_deformable());
        assert!(RegMethod::PlastimatchBSpline.is_deformable());
        assert!(!RegMethod::PlastimatchLandmark.is_intensity_based());
        assert_eq!(Metric::MeanSquares.tag(), "MSD");
    }

    #[test]
    fn a_rigid_transform_round_trips_and_reports_its_displacement() {
        let c = Vec3::new(10.0, 20.0, 30.0);
        let t = Transform3::rigid_only(RigidTransform::new([0.1, -0.05, 0.2, 3.0, -2.0, 1.0], c));
        let p = Vec3::new(15.0, 25.0, 35.0);
        let q = t.map(p);
        assert!((t.unmap(q) - p).length() < 1e-9);
        assert!((t.displacement(p) - (q - p)).length() < 1e-12);
        assert!(t.warp.is_none());
        assert_eq!(t.warp.describe(), "rigid body only");
    }
}
