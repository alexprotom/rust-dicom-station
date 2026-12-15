//! The three-layer fit of one segment: the rigid bodies, their poly-rigid
//! blend, and the residual deformation.
//!
//! Both images of a segment are already in the anchor frame, on one grid
//! ([`crate::workflow::posture`] puts them there), so every transform here
//! maps the anchor frame to itself: a point of the start state to where it
//! is on the end state.
//!
//! **1. Rigid bodies.** Each body is registered on its own, surface to
//! surface, by [`crate::registration::shape::register`] with that one
//! structure (signed distance maps, Gauss-Newton, no grey values). The
//! search is local and starts from the centroids; a bone that turned
//! through sixty degrees between lying and sitting is out of its reach. So
//! when the fit from the centroids leaves the surfaces further apart than
//! [`GOOD_FIT_MM`], it is run again from each of the four proper rotations
//! that lay the body's principal axes (the eigenvectors of its voxels'
//! covariance) onto its partner's, and the best of the five is kept - a
//! principal-axes start only when it leaves the surfaces clearly closer
//! ([`SEED_GAIN`]) than the local fit. A body whose best fit is still poor
//! ([`POOR_FIT_MM`], [`POOR_FIT_DICE`]) is left out of the bodies. A body
//! that is the anchor stands still by definition and is not fitted.
//!
//! **2. Blend.** The motions as twists, mixed by [`super::polyrigid`] on
//! the lattice.
//!
//! **3. Residual** (optional): the end image pulled back through the blend,
//! `M(x) = B(exp(v)(x))`, registered onto the start image by a B-spline
//! engine of [`crate::registration`] from the identity; its displacement on
//! the lattice is faded to nothing inside the bodies (`1 - rho`) and turned
//! into a velocity field by [`super::svf::log`]. The path is then
//! `exp(t v) o exp(t u)`.
//!
//! Two scans of two positions rarely cover the same part of the patient,
//! and what lies outside the end scan is filled with its lowest value: a
//! registration left to itself drags the tissue at the edge of one scan
//! onto the empty space beyond the other's, folds it, and the logarithm of
//! a folded field is no velocity at all. So the residual is fitted and kept
//! only where it has two images to compare ([`residual_region`]): the
//! start state's voxels whose blended position the end scan covers, inside
//! the patient grown by [`BODY_MARGIN_MM`] when the states have an EXTERNAL
//! structure, the edge shrunk by a lattice step; its displacement is faded
//! to nothing outside that region over a lattice step. Should its flow still
//! fold, it is halved until its Jacobian stays above
//! [`MIN_RESIDUAL_JACOBIAN`], and the note says by how much.
//!
//! The residual can instead be fitted as a velocity directly
//! ([`ResidualFit::Velocity`], [`super::residual`]): the image and the
//! organs contoured on both states drive it ([`OrganInput`]; organs whose
//! content changes follow, [`content_changes`]), and it is held back only
//! about the nodes where the path would fold - nothing is scaled as a whole.
//!
//! **Cut faces** ([`FitOptions::cut_faces`]): the body fits are given where
//! each scan has data, so the flat face a field of view cuts a bone with is
//! no surface and the part one scan does not show is not fitted
//! ([`crate::registration::shape`]'s covers). **Hinges**
//! ([`BodyInput::hinge`]): a body that cannot be fitted on its own (a rib
//! the scans cut) takes the motion of the body it hangs on (its vertebra)
//! plus the small turn a fit seeded there finds.
//!
//! **Linear mode** walks a given end-to-end transform (`d = T(x) - x` on
//! the lattice) or, with none given, the diffeomorphic model's own `Phi_1`,
//! so the two modes share their end points and differ only in the path.

use std::sync::Arc;

use anyhow::{bail, Context, Result};

use super::polyrigid::{self, BodyOnLattice};
use super::se3::{self, Rigid, Twist};
use super::svf::{self, Field, Lattice, Svf};
use super::{Mode, Segment};
use crate::geometry::Vec3;
use crate::progress::{self, Progress, ProgressSink};
use crate::propagate::BoxedMask;
use crate::registration::{self, shape, RegParams};
use crate::volume::{Grid, Volume};

/// A body fit whose mean surface distance is below this needs no second
/// start, mm.
pub const GOOD_FIT_MM: f64 = 1.5;

/// A principal-axes start replaces the local fit only when its RMS surface
/// distance is below this fraction of the local fit's.
pub const SEED_GAIN: f64 = 0.8;

/// A body whose best fit leaves the surfaces further apart than this, mm,
/// is no rigid body of this pair of scans - a rib cut differently by the
/// two fields of view, a bone the segmentation drew differently - and is
/// left out of the blend (the tissue there follows its neighbours), with a
/// note, rather than driving the field with a motion it does not have.
pub const POOR_FIT_MM: f64 = 3.0;

/// The same for the overlap of the moved body with its partner: a thin
/// curved bone (a rib) laid on itself backwards still lies within a couple
/// of millimetres of its own surface, but no longer overlaps it.
pub const POOR_FIT_DICE: f64 = 0.6;

/// The residual's region: the patient grown by this, mm, so the skin's
/// own change of shape is in it.
pub const BODY_MARGIN_MM: f64 = 15.0;

/// The residual's flow keeps its Jacobian at least this; a residual that
/// would compress tissue further is halved until it does not.
pub const MIN_RESIDUAL_JACOBIAN: f64 = 0.2;

/// The structures taken for bones when nothing else is said: the names
/// TotalSegmentator gives the skeleton, and any name with *bone*, *femur*,
/// *pelvis*, *vertebra* or a spine level in it - also as clinical naming
/// schemes write them (`VB_L5`, `Rib09_L`, `Bone_Pelvic_L`).
pub fn is_bone(name: &str) -> bool {
    let n = name.trim().to_ascii_lowercase();
    const WORDS: [&str; 21] = [
        "bone",
        "femur",
        "pelvis",
        "vertebra",
        "sacrum",
        "coccyx",
        "hip_",
        "rib_",
        "humerus",
        "scapula",
        "clavicula",
        "clavicle",
        "sternum",
        "skull",
        "tibia",
        "fibula",
        "patella",
        "radius",
        "ulna",
        "mandible",
        "spine",
    ];
    if WORDS.iter().any(|w| n.contains(w)) {
        return true;
    }
    // VB_L5, Rib09_L: a vertebral body by level, a rib by number.
    if n.starts_with("vb_") {
        return true;
    }
    if let Some(rest) = n.strip_prefix("rib") {
        if rest.starts_with(|c: char| c.is_ascii_digit()) {
            return true;
        }
    }
    // C1..C7, T1..T12, L1..L5, S1 as names of their own.
    let b = n.as_bytes();
    b.len() >= 2
        && b.len() <= 3
        && matches!(b[0], b'c' | b't' | b'l' | b's')
        && n[1..].parse::<u32>().is_ok()
}

/// What the words of [`content_changes`] are: organs whose content
/// changes between two scans - filling, gas, contrast - so that their
/// outline is no correspondence of the same tissue.
pub const CONTENT_WORDS: [&str; 9] = [
    "bladder", "stomach", "bowel", "colon", "duoden", "rectum", "esophag", "oesophag", "sigmoid",
];

/// Organs whose content changes between scans (a bladder filling, gas in
/// the bowel, a stomach's meal): in the residual they follow the tissue
/// about them and do not drive it, and the image does not drive inside
/// them either.
pub fn content_changes(name: &str) -> bool {
    let n = name.trim().to_ascii_lowercase();
    CONTENT_WORDS.iter().any(|w| n.contains(w))
}

/// Organs of the abdominal or thoracic cavity (the viscera), which slide
/// along the body wall: what the residual's sliding option splits off.
pub fn is_visceral(name: &str) -> bool {
    const WORDS: [&str; 14] = [
        "lung",
        "liver",
        "spleen",
        "kidney",
        "pancrea",
        "gallbladder",
        "heart",
        "adrenal",
        "prostate",
        "uterus",
        "stomach",
        "bowel",
        "colon",
        "duoden",
    ];
    let n = name.trim().to_ascii_lowercase();
    WORDS.iter().any(|w| n.contains(w)) || content_changes(&n)
}

/// The rib's number in TotalSegmentator's names (`rib_left_5`) and a
/// clinical scheme's (`Rib05_L`); `None` for anything else.
pub fn rib_number(name: &str) -> Option<u32> {
    let n = name.trim().to_ascii_lowercase();
    let rest = n.strip_prefix("rib")?;
    let digits: String = rest
        .trim_start_matches(|c: char| !c.is_ascii_digit())
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    let k: u32 = digits.parse().ok()?;
    (1..=12).contains(&k).then_some(k)
}

/// A hinged body (a rib on its vertebra) whose own fit turns further than
/// this from its parent's motion, degrees, takes the parent's motion.
pub const HINGE_MAX_DEG: f64 = 12.0;

/// The same for how far its joint end moves from where the parent's
/// motion puts it, mm.
pub const HINGE_MAX_MM: f64 = 4.0;

/// One rigid body as both images of a segment have it.
#[derive(Clone)]
pub struct BodyInput {
    pub name: String,
    pub color: [u8; 3],
    /// On the segment's grid, at the start state.
    pub fixed: BoxedMask,
    /// On the same grid, at the end state.
    pub moving: BoxedMask,
    /// The body it hangs on (a rib's vertebra): when its own fit is poor,
    /// or it is `hinge_only`, it takes that body's motion plus the small
    /// turn a fit seeded there finds ([`HINGE_MAX_DEG`]), rather than being
    /// left out.
    pub hinge: Option<String>,
    /// Not fitted on its own at all (the scans saw different parts of it):
    /// only hinged.
    pub hinge_only: bool,
}

/// A structure contoured on both states that is no rigid body: what the
/// velocity residual's organ term reads ([`super::residual`]).
#[derive(Clone)]
pub struct OrganInput {
    pub name: String,
    /// On the segment's grid, at the start state and at the end state.
    pub fixed: BoxedMask,
    pub moving: BoxedMask,
    /// Asked to follow only (besides [`content_changes`]).
    pub follow: bool,
}

/// How the residual layer is fitted.
#[derive(Clone, Debug, PartialEq)]
pub enum ResidualFit {
    /// A B-spline registration of the images (the request's `RegParams`),
    /// its displacement turned into a velocity by the logarithm and scaled
    /// as a whole until it does not fold.
    BSpline,
    /// The velocity fitted directly, by the image and the organs, held
    /// back only where it would fold ([`super::residual`]).
    Velocity(super::residual::VelocityParams),
}

/// An organ smaller than this, cm3, does not drive the residual.
pub const MIN_ORGAN_CM3: f64 = 2.0;

/// An organ whose two contoured volumes differ by more than this share of
/// the larger does not drive the residual: either its content changed or
/// the two segmentations disagree.
pub const MAX_ORGAN_VOLUME_CHANGE: f64 = 0.3;

/// One body's motion and how well it fitted.
#[derive(Clone, Debug)]
pub struct FittedBody {
    pub name: String,
    pub color: [u8; 3],
    /// A point of the start state to where it is on the end state.
    pub motion: Rigid,
    pub xi: Twist,
    /// Centroid at the start state.
    pub centroid: Vec3,
    /// Mean surface distance before and after the fit, mm.
    pub mean_before_mm: f64,
    pub mean_after_mm: f64,
    /// RMS of the surface distances after, mm.
    pub rms_after_mm: f64,
    pub dice_after: Option<f64>,
    /// The principal-axes start won.
    pub seeded: bool,
    /// The body is the anchor: still, not fitted.
    pub anchor: bool,
}

/// The segment's settings.
#[derive(Clone)]
pub struct FitOptions {
    pub mode: Mode,
    /// Reach of a body's influence in the blend, mm.
    pub reach_mm: f64,
    /// The residual registration (a B-spline method); `None` for none.
    pub residual: Option<RegParams>,
    /// The linear mode's end-to-end displacement on the lattice (anchor
    /// frame to anchor frame); `None` to walk the diffeomorphic model's
    /// `Phi_1`.
    pub linear: Option<Field>,
    /// Surface points per side of a body fit.
    pub points_per_structure: usize,
    /// Keep the blend's weights, so a chain can put the bodies on curves
    /// through its states ([`super::chain`]).
    pub keep_weights: bool,
    /// Where the end state's scan has an image, on the segment's grid (the
    /// anchor frame): the residual is fitted and kept only there. `None`:
    /// everywhere.
    pub cover: Option<BoxedMask>,
    /// The patient at the start state on the segment's grid (its EXTERNAL
    /// structure): the residual is fitted inside it, grown by
    /// [`BODY_MARGIN_MM`]. `None`: wherever the scans overlap.
    pub body: Option<BoxedMask>,
    /// The patient at the end state, for the outline term of the velocity
    /// residual.
    pub body_end: Option<BoxedMask>,
    /// Where the start state's scan has an image, on the segment's grid.
    pub cover_start: Option<BoxedMask>,
    /// The body fits leave out the faces the scans' fields of view cut and
    /// the points either scan does not see ([`shape`]'s covers; needs
    /// `cover` and `cover_start`).
    pub cut_faces: bool,
    /// How the residual is fitted.
    pub residual_fit: ResidualFit,
    /// The structures contoured on both states that are no bodies.
    pub organs: Vec<OrganInput>,
}

impl Default for FitOptions {
    fn default() -> Self {
        FitOptions {
            mode: Mode::Diffeomorphic,
            reach_mm: 40.0,
            residual: None,
            linear: None,
            points_per_structure: shape::POINTS_PER_STRUCTURE,
            keep_weights: false,
            cover: None,
            body: None,
            body_end: None,
            cover_start: None,
            cut_faces: false,
            residual_fit: ResidualFit::BSpline,
            organs: Vec::new(),
        }
    }
}

/// Where the residual has two images to compare, on the segment's `grid`:
/// the voxels whose position under the blend `blend` the end scan covers
/// (`cover`), inside `body` grown by [`BODY_MARGIN_MM`], the whole shrunk
/// by `shrink_mm`. `None` when neither is known (the whole grid).
pub fn residual_region(
    grid: &Grid,
    blend: &Field,
    cover: Option<&BoxedMask>,
    body: Option<&BoxedMask>,
    shrink_mm: f64,
) -> Option<Vec<u8>> {
    use rayon::prelude::*;
    if cover.is_none() && body.is_none() {
        return None;
    }
    let [nx, ny, nz] = grid.dims;
    let body = body
        .map(|b| crate::morphology::dilate_mm(&b.mask(), grid.dims, grid.spacing, BODY_MARGIN_MM));
    let mask: Vec<u8> = (0..nx * ny * nz)
        .into_par_iter()
        .map(|n| {
            if body.as_ref().is_some_and(|b| b[n] == 0) {
                return 0;
            }
            let Some(c) = cover else {
                return 1;
            };
            let (i, j, k) = (n % nx, (n / nx) % ny, n / (nx * ny));
            let q = blend.map(grid.voxel_to_patient(i as f64, j as f64, k as f64));
            let v = grid.patient_to_voxel(q);
            let idx: Option<[usize; 3]> = (0..3)
                .map(|a| {
                    let r = v[a].round();
                    (r >= 0.0 && (r as usize) < grid.dims[a]).then_some(r as usize)
                })
                .collect::<Option<Vec<usize>>>()
                .map(|x| [x[0], x[1], x[2]]);
            u8::from(idx.is_some_and(|[a, b, cc]| c.get(a, b, cc)))
        })
        .collect();
    let shrunk = crate::morphology::erode_mm(&mask, grid.dims, grid.spacing, shrink_mm);
    (crate::morphology::count_set(&shrunk) > 0).then_some(shrunk)
}

/// Fade the displacement `d` to nothing outside `region` (on `grid`) over
/// `width_mm`: each lattice node keeps the share of the region a Gaussian
/// of that width about it holds.
fn fade_outside(d: &mut Field, grid: &Grid, region: &[u8], width_mm: f64) {
    use rayon::prelude::*;
    let k = region_share(&d.lattice, grid, region, width_mm);
    d.d.par_iter_mut()
        .zip(k.par_iter())
        .for_each(|(v, &k)| *v = *v * k);
}

/// Per lattice node, the share of `region` (on `grid`) a Gaussian of
/// `width_mm` about it holds, in `[0, 1]`; 0 off the grid.
pub fn region_share(lattice: &Lattice, grid: &Grid, region: &[u8], width_mm: f64) -> Vec<f64> {
    use rayon::prelude::*;
    let f: Vec<f32> = region.iter().map(|&v| f32::from(v.min(1))).collect();
    let w = crate::morphology::blur_mm(&f, grid.dims, grid.spacing, width_mm);
    let [nx, ny, _] = grid.dims;
    (0..lattice.len())
        .into_par_iter()
        .map(|n| {
            let c = grid.patient_to_voxel(lattice.node(n));
            let inside = (0..3).all(|a| c[a] >= -0.5 && c[a] <= grid.dims[a] as f64 - 0.5);
            if !inside {
                return 0.0;
            }
            let [i, j, kk] =
                [0, 1, 2].map(|a| (c[a].round().max(0.0) as usize).min(grid.dims[a] - 1));
            (w[(kk * ny + j) * nx + i] as f64).clamp(0.0, 1.0)
        })
        .collect()
}

/// Does a set voxel of `mask` have a face neighbour off the grid or
/// outside `cover`? (A structure cut by a scan's field of view.)
pub fn touches_uncovered(mask: &BoxedMask, cover: Option<&BoxedMask>, dims: [usize; 3]) -> bool {
    let mut cut = false;
    mask.for_each_set(|i, j, k| {
        if cut {
            return;
        }
        let ijk = [i, j, k];
        for a in 0..3 {
            for s in [-1i64, 1] {
                let q = ijk[a] as i64 + s;
                if q < 0 || q >= dims[a] as i64 {
                    cut = true;
                    return;
                }
                let mut nb = ijk;
                nb[a] = q as usize;
                if cover.is_some_and(|c| !c.get(nb[0], nb[1], nb[2])) {
                    cut = true;
                    return;
                }
            }
        }
    });
    cut
}

/// Centroid and covariance of a mask's voxels, patient mm, in scan order.
pub(crate) fn moments(mask: &BoxedMask, grid: &Grid) -> Option<(Vec3, se3::M3)> {
    let n = mask.count();
    if n == 0 {
        return None;
    }
    let mut s = Vec3::ZERO;
    mask.for_each_set(|i, j, k| s = s + grid.voxel_to_patient(i as f64, j as f64, k as f64));
    let c = s * (1.0 / n as f64);
    let mut m = [[0.0; 3]; 3];
    mask.for_each_set(|i, j, k| {
        let d = grid.voxel_to_patient(i as f64, j as f64, k as f64) - c;
        let v = [d.x, d.y, d.z];
        for a in 0..3 {
            for b in 0..3 {
                m[a][b] += v[a] * v[b];
            }
        }
    });
    for row in m.iter_mut() {
        for v in row.iter_mut() {
            *v /= n as f64;
        }
    }
    Some((c, m))
}

/// The four proper rotations that lay `a`'s principal axes on `b`'s, as
/// motions taking `a`'s centroid to `b`'s (each mask on its own grid).
fn axis_seeds(a: &BoxedMask, ga: &Grid, b: &BoxedMask, gb: &Grid) -> Vec<Rigid> {
    let (Some((ca, ma)), Some((cb, mb))) = (moments(a, ga), moments(b, gb)) else {
        return Vec::new();
    };
    let (_, mut ea) = se3::sym_eigen(&ma);
    let (_, mut eb) = se3::sym_eigen(&mb);
    // Right-handed bases, so every candidate is a rotation.
    for e in [&mut ea, &mut eb] {
        if se3::det(e) < 0.0 {
            for row in e.iter_mut() {
                row[2] = -row[2];
            }
        }
    }
    let signs = [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ];
    signs
        .iter()
        .map(|sg| {
            // R = E_b S E_a^T.
            let mut r = [[0.0; 3]; 3];
            for (i, row) in r.iter_mut().enumerate() {
                for (j, cell) in row.iter_mut().enumerate() {
                    *cell = (0..3).map(|k| eb[i][k] * sg[k] * ea[j][k]).sum();
                }
            }
            Rigid {
                r,
                t: cb - se3::mat_vec(&r, ca),
            }
        })
        .collect()
}

/// Register one body between the two images (see the module doc).
pub fn fit_body(
    fixed: &Volume,
    moving: &Volume,
    body: &BodyInput,
    opts: &FitOptions,
    p: &Progress,
) -> Result<FittedBody> {
    fit_pair_in(
        fixed,
        moving,
        body,
        opts.points_per_structure,
        &covers_of(opts),
        None,
        p,
    )
}

/// The two scans' covers as the body fits take them, when asked to leave
/// the cut faces out.
pub type Covers = Option<[Arc<Vec<u8>>; 2]>;

fn covers_of(opts: &FitOptions) -> Covers {
    if !opts.cut_faces {
        return None;
    }
    let (Some(a), Some(b)) = (&opts.cover_start, &opts.cover) else {
        return None;
    };
    Some([Arc::new(a.mask()), Arc::new(b.mask())])
}

/// [`fit_body`] with the two masks each on its own image's grid: what the
/// anchor's fit between two states in two frames is.
pub fn fit_pair(
    fixed: &Volume,
    moving: &Volume,
    body: &BodyInput,
    points_per_structure: usize,
    p: &Progress,
) -> Result<FittedBody> {
    fit_pair_in(fixed, moving, body, points_per_structure, &None, None, p)
}

/// [`fit_pair`] with the scans' covers (each on its image's grid: the
/// faces they cut are no surface), and with a start (`seed`) in place of
/// the centroids and the principal axes: a rib's fit from its vertebra's
/// motion.
pub fn fit_pair_in(
    fixed: &Volume,
    moving: &Volume,
    body: &BodyInput,
    points_per_structure: usize,
    covers: &Covers,
    seed: Option<Rigid>,
    p: &Progress,
) -> Result<FittedBody> {
    let grid = fixed.grid();
    let mgrid = moving.grid();
    let pair = shape::ShapePair {
        name: body.name.clone(),
        color: body.color,
        weight: 1.0,
        fixed: body.fixed.mask(),
        moving: body.moving.mask(),
    };
    let base = shape::ShapeRequest {
        pairs: vec![pair],
        points_per_structure,
        fixed_cover: covers.as_ref().map(|c| c[0].clone()),
        moving_cover: covers.as_ref().map(|c| c[1].clone()),
        ..shape::ShapeRequest::default()
    };
    let quiet = Progress::default();
    let run = |seed: Option<Rigid>| -> Result<shape::ShapeOutcome> {
        if p.cancelled() {
            bail!("posture model {}", progress::CANCELLED);
        }
        let mut req = base.clone();
        req.seed = seed.map(|g| g.to_transform(Vec3::ZERO));
        shape::register(fixed, moving, &req, &quiet)
    };
    let mut best = run(seed).with_context(|| format!("fitting '{}'", body.name))?;
    let mut seeded = false;
    let score = |o: &shape::ShapeOutcome| {
        o.report
            .lines
            .first()
            .map_or(f64::INFINITY, |l| l.rms_after_mm)
    };
    if seed.is_none()
        && best
            .report
            .lines
            .first()
            .is_none_or(|l| l.mean_after_mm.is_nan() || l.mean_after_mm > GOOD_FIT_MM)
    {
        // A start from the principal axes must beat the local fit clearly:
        // on a nearly symmetric body (a rib, a short piece of a long bone
        // cut by the scan) a flipped placement can lie a hair closer to the
        // surface by noise, and win a turn the anatomy never made.
        let local = score(&best);
        for seed in axis_seeds(&body.fixed, &grid, &body.moving, &mgrid) {
            if let Ok(o) = run(Some(seed)) {
                if score(&o) < SEED_GAIN * local && score(&o) < score(&best) - 1e-6 {
                    best = o;
                    seeded = true;
                }
            }
        }
    }
    let line = best.report.lines.first().cloned();
    let motion = Rigid::from_transform(&best.result.transform.rigid);
    let centroid = moments(&body.fixed, &grid).map(|m| m.0).unwrap_or_default();
    Ok(FittedBody {
        name: body.name.clone(),
        color: body.color,
        xi: se3::log(&motion),
        motion,
        centroid,
        mean_before_mm: line.as_ref().map_or(f64::NAN, |l| l.mean_before_mm),
        mean_after_mm: line.as_ref().map_or(f64::NAN, |l| l.mean_after_mm),
        rms_after_mm: line.as_ref().map_or(f64::NAN, |l| l.rms_after_mm),
        dice_after: line.and_then(|l| l.dice_after),
        seeded,
        anchor: false,
    })
}

/// The anchor as a body: still, by definition of the frame.
pub fn anchor_body(body: &BodyInput, grid: &Grid) -> FittedBody {
    FittedBody {
        name: body.name.clone(),
        color: body.color,
        motion: Rigid::IDENTITY,
        xi: Twist::ZERO,
        centroid: moments(&body.fixed, grid).map(|m| m.0).unwrap_or_default(),
        mean_before_mm: 0.0,
        mean_after_mm: 0.0,
        rms_after_mm: 0.0,
        dice_after: None,
        seeded: false,
        anchor: true,
    }
}

/// A body hung on `parent` (a rib on its vertebra; see
/// [`BodyInput::hinge`]): fitted from the parent's motion with the cut
/// faces left out, and kept when it turns at most [`HINGE_MAX_DEG`] from
/// the parent and moves its joint end - its voxel nearest the parent's
/// centroid - at most [`HINGE_MAX_MM`], fitting as a rigid body does; else
/// the parent's motion exactly. The flag says which.
fn hinge_body(
    fixed: &Volume,
    moving: &Volume,
    b: &BodyInput,
    parent: &FittedBody,
    opts: &FitOptions,
    p: &Progress,
) -> Result<(FittedBody, bool)> {
    let grid = fixed.grid();
    let covers = covers_of(&FitOptions {
        cut_faces: true,
        organs: Vec::new(),
        ..opts.clone()
    });
    let f = fit_pair_in(
        fixed,
        moving,
        b,
        opts.points_per_structure,
        &covers,
        Some(parent.motion),
        p,
    )
    .with_context(|| format!("fitting '{}' on '{}'", b.name, parent.name))?;
    let (mut head, mut near) = (None, f64::INFINITY);
    b.fixed.for_each_set(|i, j, k| {
        let x = grid.voxel_to_patient(i as f64, j as f64, k as f64);
        let d = (x - parent.centroid).length();
        if d < near {
            near = d;
            head = Some(x);
        }
    });
    let rel = f.motion.then(&parent.motion.inverse());
    let drift = head.map_or(f64::INFINITY, |h| (rel.map(h) - h).length());
    let poor = f.mean_after_mm.is_nan()
        || f.mean_after_mm > POOR_FIT_MM
        || f.dice_after.is_some_and(|d| d < POOR_FIT_DICE);
    if !poor && rel.angle_deg() <= HINGE_MAX_DEG && drift <= HINGE_MAX_MM {
        return Ok((f, true));
    }
    // The distances before the fit are those at the parent's motion.
    Ok((
        FittedBody {
            motion: parent.motion,
            xi: parent.xi,
            mean_after_mm: f.mean_before_mm,
            rms_after_mm: f.mean_before_mm,
            dice_after: None,
            seeded: false,
            ..f
        },
        false,
    ))
}

/// Fit the segment from `fixed` (the start state) to `moving` (the end
/// state), both on one grid in the anchor frame.
#[allow(clippy::too_many_arguments)]
pub fn fit_segment(
    fixed: &Arc<Volume>,
    moving: &Arc<Volume>,
    bodies: &[BodyInput],
    anchor: Option<&str>,
    lattice: &Lattice,
    opts: &FitOptions,
    p: &Progress,
) -> Result<Segment> {
    let grid = fixed.grid();
    if !moving.grid().matches(&grid) {
        bail!("the two states are not on one grid");
    }
    let mut notes = Vec::new();

    // ---- layer 1: the bodies ----
    let mut fitted = Vec::with_capacity(bodies.len());
    let mut hinged: Vec<&BodyInput> = Vec::new();
    let n_b = bodies.len().max(1);
    for (i, b) in bodies.iter().enumerate() {
        p.report(
            0.6 * i as f32 / n_b as f32,
            &format!("Rigid fit of {} ({}/{})", b.name, i + 1, bodies.len()),
        );
        if b.fixed.is_empty() || b.moving.is_empty() {
            notes.push(format!("{}: empty on one state, left out", b.name));
            continue;
        }
        if b.hinge_only && b.hinge.is_some() {
            hinged.push(b);
            continue;
        }
        let f = if anchor.is_some_and(|a| a.eq_ignore_ascii_case(&b.name)) {
            anchor_body(b, &grid)
        } else {
            fit_body(fixed, moving, b, opts, p)?
        };
        let poor_dice = f.dice_after.is_some_and(|d| d < POOR_FIT_DICE);
        // A fit with no number (NaN) is no better than a poor one.
        let poor_fit = f.mean_after_mm.is_nan() || f.mean_after_mm > POOR_FIT_MM;
        if !f.anchor && (poor_fit || poor_dice) && b.hinge.is_some() {
            hinged.push(b);
            continue;
        }
        if !f.anchor && (poor_fit || poor_dice) {
            notes.push(format!(
                "{}: left out of the rigid bodies - its best fit leaves the surfaces {:.1} mm \
                 apart with a Dice of {} (a rigid body fits within {POOR_FIT_MM} mm and a Dice \
                 of {POOR_FIT_DICE}: not one rigid body on these two scans)",
                f.name,
                f.mean_after_mm,
                f.dice_after.map_or("-".to_string(), |d| format!("{d:.2}"))
            ));
            continue;
        }
        if !f.anchor {
            notes.push(format!(
                "{}: {:.1} deg, surfaces {:.2} -> {:.2} mm{}",
                f.name,
                f.motion.angle_deg(),
                f.mean_before_mm,
                f.mean_after_mm,
                if f.seeded {
                    " (principal-axes start)"
                } else {
                    ""
                }
            ));
        }
        fitted.push(f);
    }
    // Hinged bodies: a rib the scans cut, on its vertebra.
    for b in hinged {
        let Some(parent) = b
            .hinge
            .as_ref()
            .and_then(|h| fitted.iter().find(|f| f.name.eq_ignore_ascii_case(h)))
            .cloned()
        else {
            notes.push(format!(
                "{}: left out of the rigid bodies - not one rigid body on these two scans, and \
                 the body it hangs on is not fitted",
                b.name
            ));
            continue;
        };
        if p.cancelled() {
            bail!("posture model {}", progress::CANCELLED);
        }
        let (f, own) = hinge_body(fixed, moving, b, &parent, opts, p)?;
        notes.push(format!(
            "{}: hinged on {}{}",
            f.name,
            parent.name,
            if own {
                format!(
                    " plus a turn of {:.1} deg (surfaces {:.2} mm)",
                    f.motion.then(&parent.motion.inverse()).angle_deg(),
                    f.mean_after_mm
                )
            } else {
                " (its motion exactly: its own fit turned or moved more than a hinge does)"
                    .to_string()
            }
        ));
        fitted.push(f);
    }

    // ---- layer 2: the blend ----
    p.report(0.62, "Blending the bodies");
    let mut on_lattice: Vec<BodyOnLattice> = fitted
        .iter()
        .map(|f| {
            let b = bodies
                .iter()
                .find(|b| b.name == f.name)
                .expect("a fitted body was given");
            let occ = polyrigid::occupancy(&b.fixed.mask(), &grid, lattice);
            BodyOnLattice::new(f.name.clone(), f.xi, &occ, lattice)
        })
        .collect();
    polyrigid::separate(&mut on_lattice, lattice);
    let velocity = polyrigid::blend(lattice, &on_lattice, opts.reach_mm);
    let curves = (opts.keep_weights && opts.mode == Mode::Diffeomorphic).then(|| {
        let xis: Vec<Twist> = fitted.iter().map(|f| f.xi).collect();
        Arc::new(super::chain::SegmentCurves::stationary(
            &xis,
            super::chain::SparseWeights::of(lattice, &on_lattice, opts.reach_mm),
        ))
    });
    if p.cancelled() {
        bail!("posture model {}", progress::CANCELLED);
    }

    // ---- layer 3: the residual ----
    let mut residual = None;
    if let (Some(_), ResidualFit::Velocity(vp)) = (&opts.residual, &opts.residual_fit) {
        p.report(0.7, "Residual velocity");
        let blend_fwd = velocity.exp(1.0);
        let step = lattice.min_spacing();
        let region = residual_region(
            &grid,
            &blend_fwd,
            opts.cover.as_ref(),
            opts.body.as_ref(),
            step,
        );
        {
            p.set_phase(0.7, 0.25);
            let (u, line) = velocity_residual(
                fixed,
                moving,
                &blend_fwd,
                &velocity.exp(0.5),
                region.as_deref(),
                &on_lattice,
                lattice,
                opts,
                vp,
                p,
            )?;
            p.set_phase(0.0, 1.0);
            notes.push(format!(
                "residual: velocity by log-domain demons{}, {line}",
                if region.is_some() {
                    ", within the part both scans cover"
                } else {
                    ""
                },
            ));
            residual = (!u.is_zero()).then_some(u);
        }
    }
    if let (Some(params), ResidualFit::BSpline) = (&opts.residual, &opts.residual_fit) {
        p.report(0.7, "Residual deformation");
        let blend_fwd = velocity.exp(1.0);
        let pulled = super::apply::resample(moving, &grid, |x| blend_fwd.map(x));
        let step = lattice.min_spacing();
        let region = residual_region(
            &grid,
            &blend_fwd,
            opts.cover.as_ref(),
            opts.body.as_ref(),
            step,
        );
        let mut rp = params.clone();
        rp.init = registration::Init::Identity;
        rp.start = None;
        rp.region = region.as_ref().and_then(|m| {
            registration::RegionMask::from_mask(fixed, m, "the part both scans cover".into(), 0.0)
                .map(Arc::new)
        });
        p.set_phase(0.7, 0.25);
        let res =
            registration::register(fixed, &pulled, &rp, p).context("the residual registration")?;
        p.set_phase(0.0, 1.0);
        let t = res.transform.clone();
        let mut d = Field::from_map(lattice, |x| t.map(x));
        if let Some(m) = &region {
            fade_outside(&mut d, &grid, m, step);
        }
        let rho = polyrigid::rigidity(lattice, &on_lattice);
        polyrigid::fade(&mut d.d, &rho);
        let (mut u, fit) = svf::log(&d, 12);
        // A residual that folds is no velocity of tissue: halve it until
        // its flow keeps every node's volume above the floor.
        let mut scale = 1.0;
        for _ in 0..6 {
            let jmin = u
                .exp(1.0)
                .jacobians()
                .into_iter()
                .fold(f64::INFINITY, f64::min);
            // No node (NaN) or none too compressed: nothing to halve.
            if jmin.is_nan() || jmin >= MIN_RESIDUAL_JACOBIAN {
                break;
            }
            u = u.scaled(0.5);
            scale *= 0.5;
        }
        notes.push(format!(
            "residual: {} ({}){}, logarithm {} rounds, {:.3} mm{}",
            rp.method.label(),
            res.metric_line(),
            if region.is_some() {
                ", within the part both scans cover"
            } else {
                ""
            },
            fit.rounds,
            fit.residual_mm,
            if scale < 1.0 {
                format!(", scaled by {scale} so it does not fold")
            } else {
                String::new()
            }
        ));
        residual = (!u.is_zero()).then_some(u);
    }

    // ---- the linear mode's end point ----
    let linear = match opts.mode {
        Mode::Diffeomorphic => None,
        Mode::Linear => Some(match &opts.linear {
            Some(d) => {
                notes.push("linear: the given transform, walked in a straight line".into());
                d.clone()
            }
            None => {
                notes.push("linear: the diffeomorphic end point, walked in a straight line".into());
                let seg = Segment {
                    mode: Mode::Diffeomorphic,
                    velocity: velocity.clone(),
                    residual: residual.clone(),
                    linear: None,
                    bodies: Vec::new(),
                    curves: None,
                    notes: Vec::new(),
                };
                seg.forward(1.0)
            }
        }),
    };
    p.report(1.0, "Segment fitted");
    Ok(Segment {
        mode: opts.mode,
        velocity: velocity_or_zero(velocity, lattice),
        residual,
        linear,
        bodies: fitted,
        curves,
        notes,
    })
}

/// The velocity residual of a segment ([`super::residual`]): the bones held
/// still on their nodes grown by one, free two nodes further; the region's
/// share about each node; the organs with their weights - an organ drives
/// when its content does not change ([`content_changes`]), it is not asked
/// to follow, neither scan cuts it, it is [`MIN_ORGAN_CM3`] or more and its
/// two volumes agree within [`MAX_ORGAN_VOLUME_CHANGE`], weighted by the
/// square of their ratio (its contour's reliability); the outline when both
/// states have one.
#[allow(clippy::too_many_arguments)]
fn velocity_residual(
    fixed: &Volume,
    moving: &Volume,
    blend: &Field,
    half: &Field,
    region: Option<&[u8]>,
    on_lattice: &[BodyOnLattice],
    lattice: &Lattice,
    opts: &FitOptions,
    vp: &super::residual::VelocityParams,
    p: &Progress,
) -> Result<(Svf, String)> {
    use super::residual;
    let grid = fixed.grid();
    let step = lattice.min_spacing();
    let mut own = vec![0u8; lattice.len()];
    for b in on_lattice {
        for (o, &v) in own.iter_mut().zip(&b.own) {
            *o |= v;
        }
    }
    // Held on the bones' own nodes, free two nodes beyond (a smoothstep):
    // a velocity that fell to nothing across one cell would shear the
    // tissue beside every bone and invert badly there.
    let still: Vec<f32> = polyrigid::distances(&own, lattice)
        .iter()
        .map(|&d| {
            let x = (1.0 - d as f64 / (2.0 * step)).clamp(0.0, 1.0);
            (x * x * (3.0 - 2.0 * x)) as f32
        })
        .collect();
    let keep = region.map(|m| region_share(lattice, &grid, m, 2.0 * step));
    let voxel = grid.voxel_cm3();
    let organs: Vec<residual::Organ> = opts
        .organs
        .iter()
        .filter_map(|o| {
            let (vf, vm) = (
                o.fixed.count() as f64 * voxel,
                o.moving.count() as f64 * voxel,
            );
            if vf <= 0.0 || vm <= 0.0 {
                return None;
            }
            let content = content_changes(&o.name);
            let cut = touches_uncovered(&o.fixed, opts.cover_start.as_ref(), grid.dims)
                || touches_uncovered(&o.moving, opts.cover.as_ref(), grid.dims);
            let ratio = vf.min(vm) / vf.max(vm);
            let drives = !content
                && !o.follow
                && !cut
                && vf.min(vm) >= MIN_ORGAN_CM3
                && 1.0 - ratio <= MAX_ORGAN_VOLUME_CHANGE;
            Some(residual::Organ {
                name: o.name.clone(),
                fixed: o.fixed.clone(),
                moving: o.moving.clone(),
                weight: if drives { ratio * ratio } else { 0.0 },
                content,
                visceral: is_visceral(&o.name),
            })
        })
        .collect();
    let outline = match (&opts.body, &opts.body_end) {
        (Some(a), Some(b)) if !a.is_empty() && !b.is_empty() => Some(residual::Organ {
            name: "outline".into(),
            fixed: a.clone(),
            moving: b.clone(),
            weight: 1.0,
            content: false,
            visceral: false,
        }),
        _ => None,
    };
    let inp = residual::Inputs {
        grid: &grid,
        fixed,
        moving,
        blend,
        blend_half: Some(half),
        region,
        organs: &organs,
        outline: outline.as_ref(),
        still: &still,
        keep: keep.as_deref(),
    };
    let (u, rep) = residual::fit(&inp, lattice, vp, p)?;
    Ok((u, rep.line()))
}

fn velocity_or_zero(v: Svf, lattice: &Lattice) -> Svf {
    if v.lattice == *lattice {
        v
    } else {
        Svf::zero(lattice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bones_are_told_from_organs_by_name() {
        for b in [
            "femur_left",
            "hip_right",
            "vertebrae_L4",
            "sacrum",
            "BONE_UPPER",
            "L5",
            "T12",
            "rib_left_3",
            "VB_L5",
            "Rib09_L",
            "Bone_Pelvic_R",
            "Femur_L",
        ] {
            assert!(is_bone(b), "{b}");
        }
        for o in [
            "bladder",
            "liver",
            "PTV",
            "BODY",
            "CTV_70",
            "lung_left",
            "Lung",
            "Ribbon",
            "Bowel_Small",
            "costal_cartilages",
        ] {
            assert!(!is_bone(o), "{o}");
        }
    }
}
