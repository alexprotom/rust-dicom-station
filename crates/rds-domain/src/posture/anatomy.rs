//! Anatomical posture parameters: a frame per bone found on its contour,
//! and the numbers a clinician reads a posture by - pelvic tilt, sacral
//! slope, lumbar lordosis, thoracic kyphosis, the hips' flexion, abduction
//! and rotation - per state and along the path.
//!
//! The model's own numbers ([`super::measure`]) are in the anchor frame's
//! patient axes: a joint's turn about RL, AP and SI of the first scan. A
//! sacrum tilted forty degrees, or a femur that is flexed at the start,
//! turns about axes of its own that those split into all three. Here each
//! bone gets a frame of its own, found on its mask, its columns `x` towards
//! the patient's left, `y` posterior, `z` superior (LPS, right-handed) as
//! the bone itself has them:
//!
//! - **pelvis** (the two hip bones, `hip_left` / `Bone_Pelvic_L` and the
//!   right one, or one mask of both split at its middle): the *anterior
//!   pelvic plane* through the two anterior superior iliac spines (ASIS)
//!   and the pubic symphysis. Each is the most anterior point of its part -
//!   the ASIS of each ilium (the hip bone above its centroid), the pubis of
//!   each lower half nearer the midline than its centroid, the symphysis
//!   the middle of the two - along the plane's normal, which is then the
//!   plane's through the three, until it no longer changes: the plane that
//!   touches the pelvis from the front (Lewinnek's). `x` from the right
//!   ASIS to the left, `z` in the plane towards the ASIS, `y` its normal
//!   pointing back.
//! - **vertebra** (`vertebrae_L1`, `VB_T06`, `L1`; [`super::template::spine_level`]):
//!   the body is the part of the vertebra in front of its centroid and
//!   within 1.2 standard deviations of its middle from side to side (the
//!   pedicles, laminae, transverse and spinous processes left behind); its
//!   superior and inferior endplates are the top and bottom of the body
//!   column by column along the current normal, each fitted by a plane
//!   (smallest principal axis, trimmed at three median deviations), three
//!   times with the normal it gave. `z` is the mean of the two normals, `y`
//!   from the body to the vertebra's centroid.
//! - **sacrum**: its superior plate (the S1 endplate), the same top surface
//!   fitted on the 35 mm of the sacrum nearest its top, within 18 mm of its
//!   midline and in front of that part's centroid (the S1 body, not the
//!   articular processes or the alae).
//! - **femur** (`femur_left`, `Femur_L`; never `Femur_Head_L`, which is the
//!   head alone): the shaft axis, the longest principal axis of the bone
//!   more than 70 mm below its proximal end (below the lesser trochanter),
//!   or of the whole bone when less than 30 mm of shaft is in the scan;
//!   pointing proximally, the end nearer the pelvis (else the wider). The
//!   neck: the part within 60 mm of the proximal end on the medial side of
//!   the shaft, its offset from the shaft's axis. `z` the shaft, `x`
//!   towards the patient's left.
//! - any other bone: its principal axes, each laid on the patient axis it
//!   is nearest and signed along it ([`Kind::Principal`]). For a bone whose
//!   two largest moments are close (a vertebra seen whole, a round bone)
//!   the two axes are not defined by the shape: only a frame to read a
//!   turn in, not an anatomical one.
//!
//! **The parameters** are read in a scanner's patient axes, each in the
//! sagittal plane (the angle of a direction from superior towards
//! anterior, `atan2(-y, z)`, [`sagittal_deg`]): a supine scan's against the
//! table, an upright one's against gravity.
//!
//! - *Pelvic tilt*: the anterior pelvic plane's superior direction; positive
//!   with the ASIS in front of the symphysis (anterior tilt).
//! - *Sacral slope*: the S1 plate's normal, so the plate's angle from the
//!   scanner's axial plane; positive facing forward.
//! - *Lumbar lordosis* (L1-S1): the S1 plate's angle less L1's superior
//!   endplate's, positive for a lordosis.
//! - *Thoracic kyphosis* (T4-T12): T4's superior endplate's angle less
//!   T12's inferior endplate's, positive for a kyphosis.
//! - *Hip flexion, abduction, rotation*, each side: the femur in the pelvis's
//!   frame. Flexion is the shaft's angle in the pelvis's sagittal plane
//!   (positive with the knee forward: 90 seated), abduction its angle out
//!   of it (positive with the knee away from the midline), and rotation
//!   the neck's angle about the shaft once flexion and abduction are taken
//!   back: minus its angle in front of the pelvis's medial direction, so a
//!   neck with the usual anteversion reads about -15 and a change is the
//!   internal rotation (positive inwards; the ISB's signs).
//!
//! **Per state and along the path.** Per state, every bone's frame is found
//! on that state's own contour and read in that state's own scanner axes
//! (the anchor frame through `to_state`): measured, as a radiograph would
//! be, and the same whatever the anchor. Along the path, the first state's
//! frames are moved by each bone's motion (its screw, or for a bone that is
//! not a body the rigid fit of its points as the path carries them) and
//! read in scanner axes turned from one state's to the next's at a constant
//! rate: at the last state this is the model's version of the measurement,
//! and the gap between the two is the fit. Joints are read in their first
//! bone's frame at the first state ([`joint_angles`]).
//!
//! What this is not: the frames are as good as the contours (an automatic
//! model's hip bone or a vertebra fused with its neighbour moves them), and
//! the sagittal angles are radiographic, read in the scanner's sagittal
//! plane, not in the patient's own when the patient lies turned.

use std::collections::BTreeMap;

use super::se3::{self, Rigid, Twist, M3};
use super::template::spine_level;
use crate::geometry::Vec3;
use crate::propagate::BoxedMask;
use crate::volume::Grid;

/// Points a vertebra must have to be read (on the analysis grid).
const MIN_POINTS: usize = 40;
/// An endplate tilts at most this far from the scanner's axial plane,
/// degrees: a vertebra's, and the S1 plate's (a sacral slope).
const VERTEBRA_TILT_DEG: f64 = 50.0;
const SACRUM_TILT_DEG: f64 = 65.0;
/// The sacrum's top part the S1 plate is fitted in, mm from its top.
const SACRUM_TOP_MM: f64 = 35.0;
/// Half the width of the S1 body, mm.
const SACRUM_HALF_WIDTH_MM: f64 = 18.0;
/// The femur below its lesser trochanter: this far from its proximal end, mm.
const SHAFT_FROM_MM: f64 = 70.0;
/// The shaft must have this much length in the scan to give the axis, mm.
const MIN_SHAFT_MM: f64 = 30.0;
/// The head and neck: within this of the proximal end, mm.
const NECK_MM: f64 = 60.0;
/// A femur shorter than this along its axis is not read (a head alone).
const MIN_FEMUR_MM: f64 = 60.0;

fn ex() -> Vec3 {
    Vec3::new(1.0, 0.0, 0.0)
}
fn ey() -> Vec3 {
    Vec3::new(0.0, 1.0, 0.0)
}
fn ez() -> Vec3 {
    Vec3::new(0.0, 0.0, 1.0)
}

/// A side of the body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    /// +1 for the left (+x in LPS), -1 for the right.
    pub fn sign(self) -> f64 {
        match self {
            Side::Left => 1.0,
            Side::Right => -1.0,
        }
    }

    pub fn letter(self) -> &'static str {
        match self {
            Side::Left => "L",
            Side::Right => "R",
        }
    }
}

/// A side named in a structure's name: `left` / `right` anywhere, or a
/// final `_l` / `_r` (` l`, `_lt`, ...).
pub fn side_of(name: &str) -> Option<Side> {
    let n = name.trim().to_ascii_lowercase();
    if n.contains("left") {
        return Some(Side::Left);
    }
    if n.contains("right") {
        return Some(Side::Right);
    }
    let last = n.rsplit(['_', ' ', '-']).next().unwrap_or("");
    match last {
        "l" | "lt" => Some(Side::Left),
        "r" | "rt" => Some(Side::Right),
        _ => None,
    }
}

/// What a bone is, by its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// One hip bone (os coxae).
    Hip(Side),
    /// Both hip bones in one structure.
    Pelvis,
    Sacrum,
    /// A vertebra by level from the top (C1 = 1, T1 = 8, L1 = 20).
    Vertebra(u32),
    Femur(Side),
    Other,
}

/// The role of a bone by its name ([`Role`]).
pub fn role(name: &str) -> Role {
    let n = name.trim().to_ascii_lowercase();
    if n.contains("sacrum") {
        return Role::Sacrum;
    }
    if let Some(l) = spine_level(name) {
        return Role::Vertebra(l);
    }
    if n.contains("femur") {
        // The head alone (`Femur_Head_L`) has no shaft.
        if n.contains("head") || n.contains("neck") {
            return Role::Other;
        }
        if let Some(s) = side_of(name) {
            return Role::Femur(s);
        }
        return Role::Other;
    }
    let hip = n.contains("hip") || n.contains("pelvi") || n.contains("coxa") || n == "ilium";
    if hip && !n.contains("femur") {
        return match side_of(name) {
            Some(s) => Role::Hip(s),
            None => Role::Pelvis,
        };
    }
    Role::Other
}

/// How a frame was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The anterior pelvic plane.
    Pelvis,
    /// The S1 plate.
    Sacrum,
    /// The endplates of the vertebral body.
    Vertebra,
    /// The shaft and the neck.
    Femur(Side),
    /// The principal axes, laid on the nearest patient axes.
    Principal,
}

impl Kind {
    pub fn method(self) -> &'static str {
        match self {
            Kind::Pelvis => "anterior pelvic plane (ASIS, pubic symphysis)",
            Kind::Sacrum => "S1 plate",
            Kind::Vertebra => "vertebral body endplates",
            Kind::Femur(_) => "shaft axis and neck",
            Kind::Principal => "principal axes",
        }
    }
}

/// A bone's frame (see the module doc), in the coordinates its points were
/// given in.
#[derive(Clone, Debug)]
pub struct BoneFrame {
    pub name: String,
    pub kind: Kind,
    pub origin: Vec3,
    /// Columns `x` (towards the left), `y` (posterior), `z` (superior).
    pub axes: M3,
    /// A vertebra's superior endplate normal, the sacrum's S1 plate normal;
    /// pointing superior.
    pub superior: Option<Vec3>,
    /// A vertebra's inferior endplate normal, pointing superior.
    pub inferior: Option<Vec3>,
    /// A femur's medial direction (towards its head), perpendicular to the
    /// shaft.
    pub medial: Option<Vec3>,
    /// Named points: the ASIS and the symphysis, a body's centre.
    pub landmarks: Vec<(&'static str, Vec3)>,
    /// Something to know about how it was found (a whole femur's axis for
    /// want of shaft).
    pub note: Option<&'static str>,
}

impl BoneFrame {
    /// Column `k` of the axes.
    pub fn axis(&self, k: usize) -> Vec3 {
        Vec3::new(self.axes[0][k], self.axes[1][k], self.axes[2][k])
    }

    /// The frame moved by `g` (points mapped, directions turned).
    pub fn moved(&self, g: &Rigid) -> BoneFrame {
        let rot = |v: Vec3| se3::mat_vec(&g.r, v);
        BoneFrame {
            name: self.name.clone(),
            kind: self.kind,
            origin: g.map(self.origin),
            axes: se3::mat_mul(&g.r, &self.axes),
            superior: self.superior.map(rot),
            inferior: self.inferior.map(rot),
            medial: self.medial.map(rot),
            landmarks: self
                .landmarks
                .iter()
                .map(|(n, p)| (*n, g.map(*p)))
                .collect(),
            note: self.note,
        }
    }
}

/// The angle of a direction in the sagittal plane, degrees: from superior
/// towards anterior (`atan2(-y, z)` in LPS).
pub fn sagittal_deg(v: Vec3) -> f64 {
    (-v.y).atan2(v.z).to_degrees()
}

/// Columns `x`, `y`, `z` as a matrix.
fn cols(x: Vec3, y: Vec3, z: Vec3) -> M3 {
    [[x.x, y.x, z.x], [x.y, y.y, z.y], [x.z, y.z, z.z]]
}

/// `v` without its part along unit `n`.
fn orth(v: Vec3, n: Vec3) -> Vec3 {
    v - n * v.dot(n)
}

/// A right-handed frame with `z` exactly and `x` as near `x_hint` as it can
/// be: `x` (left), `y = z x x` (posterior), `z` (superior).
fn frame_zx(z: Vec3, x_hint: Vec3) -> Option<M3> {
    let z = z.normalized();
    let mut x = orth(x_hint, z);
    if x.length() < 1e-6 {
        x = orth(ex(), z);
        if x.length() < 1e-6 {
            x = orth(ey(), z);
        }
    }
    let x = x.normalized();
    let y = z.cross(x);
    Some(cols(x, y, z))
}

fn mean(points: &[Vec3]) -> Option<Vec3> {
    if points.is_empty() {
        return None;
    }
    let mut s = Vec3::ZERO;
    for p in points {
        s = s + *p;
    }
    Some(s * (1.0 / points.len() as f64))
}

/// Centroid, eigenvalues (ascending) and unit eigenvectors of the points'
/// covariance; sums in order.
fn pca(points: &[Vec3]) -> Option<(Vec3, [f64; 3], [Vec3; 3])> {
    if points.len() < 3 {
        return None;
    }
    let c = mean(points)?;
    let mut m = [[0.0; 3]; 3];
    for p in points {
        let d = *p - c;
        let v = [d.x, d.y, d.z];
        for a in 0..3 {
            for b in 0..3 {
                m[a][b] += v[a] * v[b];
            }
        }
    }
    for row in m.iter_mut() {
        for v in row.iter_mut() {
            *v /= points.len() as f64;
        }
    }
    let (vals, e) = se3::sym_eigen(&m);
    let vec = |k: usize| Vec3::new(e[0][k], e[1][k], e[2][k]);
    Some((c, vals, [vec(0), vec(1), vec(2)]))
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The normal of the plane through `points`, signed along `hint`: the
/// smallest principal axis, refitted twice without the points more than
/// three median deviations (and at least `tol` mm) off it.
fn plane_normal(points: &[Vec3], hint: Vec3, tol: f64) -> Option<Vec3> {
    let mut pts = points.to_vec();
    let mut normal = None;
    for _ in 0..3 {
        if pts.len() < 6 {
            break;
        }
        let (c, _, v) = pca(&pts)?;
        let n = if v[0].dot(hint) < 0.0 {
            v[0] * -1.0
        } else {
            v[0]
        };
        normal = Some(n);
        let r: Vec<f64> = pts.iter().map(|p| (*p - c).dot(n).abs()).collect();
        let cut = (3.0 * median(r.clone())).max(tol);
        let keep: Vec<Vec3> = pts
            .iter()
            .zip(&r)
            .filter(|(_, &d)| d <= cut)
            .map(|(p, _)| *p)
            .collect();
        if keep.len() == pts.len() {
            break;
        }
        pts = keep;
    }
    normal
}

/// Two unit vectors perpendicular to `s` and to each other.
fn basis(s: Vec3) -> (Vec3, Vec3) {
    let a = if s.x.abs() <= s.y.abs() && s.x.abs() <= s.z.abs() {
        ex()
    } else if s.y.abs() <= s.z.abs() {
        ey()
    } else {
        ez()
    };
    let e1 = a.cross(s).normalized();
    (e1, s.cross(e1))
}

/// The top (or bottom) of `points` along `s`, column by column: in each
/// `bin`-wide column parallel to `s`, the point furthest along it.
fn surface(points: &[Vec3], s: Vec3, bin: f64, top: bool) -> Vec<Vec3> {
    let (e1, e2) = basis(s);
    let sign = if top { 1.0 } else { -1.0 };
    let mut best: BTreeMap<(i64, i64), (f64, Vec3)> = BTreeMap::new();
    for p in points {
        let k = (
            (p.dot(e1) / bin).round() as i64,
            (p.dot(e2) / bin).round() as i64,
        );
        let h = sign * p.dot(s);
        let e = best.entry(k).or_insert((f64::NEG_INFINITY, *p));
        if h > e.0 {
            *e = (h, *p);
        }
    }
    best.into_values().map(|(_, p)| p).collect()
}

/// An endplate's normal (pointing along `s0`'s sense): the surface fitted
/// by a plane, three times along the normal it gave, from five starts -
/// `s0` and `s0` tilted 15 and 30 degrees forward and back - keeping the
/// one whose surface lies flattest on its plane. Along a start far from
/// the plate's normal, the columns beside the plate end on the body's
/// side wall; along one near it, they end on the plate. A normal more than
/// `max_deg` from `s0` is a wall (the flat face where the body was cut
/// from the arch), not a plate.
///
/// The surface is the whole bone's (`all`), its points then kept where
/// `keep` says (the body): a surface of the body alone would have the
/// faces it was cut along for edges.
fn endplate(
    all: &[Vec3],
    keep: &dyn Fn(Vec3) -> bool,
    s0: Vec3,
    bin: f64,
    top: bool,
    max_deg: f64,
) -> Option<Vec3> {
    let s0 = s0.normalized();
    let axis = orth(ex(), s0);
    let axis = if axis.length() < 1e-6 {
        ey()
    } else {
        axis.normalized()
    };
    let mut best: Option<(f64, Vec3)> = None;
    for deg in [0.0f64, 15.0, -15.0, 30.0, -30.0] {
        let start = se3::mat_vec(
            &se3::exp(&Twist {
                w: axis * deg.to_radians(),
                v: Vec3::ZERO,
            })
            .r,
            s0,
        );
        let Some((n, spread)) = endplate_from(all, keep, start, bin, top) else {
            continue;
        };
        if n.dot(s0) < max_deg.to_radians().cos() {
            continue;
        }
        if best.is_none_or(|(b, _)| spread < b - 1e-9) {
            best = Some((spread, n));
        }
    }
    best.map(|(_, n)| n)
}

/// [`endplate`] from one start: the normal, and the median distance of the
/// last surface's points from their plane.
fn endplate_from(
    all: &[Vec3],
    keep: &dyn Fn(Vec3) -> bool,
    start: Vec3,
    bin: f64,
    top: bool,
) -> Option<(Vec3, f64)> {
    let plate = |s: Vec3| -> Vec<Vec3> {
        surface(all, s, bin, top)
            .into_iter()
            .filter(|p| keep(*p))
            .collect()
    };
    let mut s = start;
    for _ in 0..3 {
        let pts = plate(s);
        if pts.len() < 6 {
            return None;
        }
        s = plane_normal(&pts, s, bin)?;
    }
    let pts = plate(s);
    let c = mean(&pts)?;
    let spread = median(pts.iter().map(|p| (*p - c).dot(s).abs()).collect());
    Some((s, spread))
}

/// The rotation closest to the identity among the principal axes laid on
/// the patient axes (see [`Kind::Principal`]).
fn principal(name: &str, points: &[Vec3]) -> Option<BoneFrame> {
    let (c, _, v) = pca(points)?;
    let axes = [ex(), ey(), ez()];
    const PERMS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let score = |p: &[usize; 3]| (0..3).map(|k| v[p[k]].dot(axes[k]).abs()).sum::<f64>();
    let best = PERMS
        .iter()
        .max_by(|a, b| score(a).total_cmp(&score(b)))
        .copied()
        .unwrap_or([0, 1, 2]);
    let mut c3: Vec<Vec3> = (0..3)
        .map(|k| {
            let e = v[best[k]];
            if e.dot(axes[k]) < 0.0 {
                e * -1.0
            } else {
                e
            }
        })
        .collect();
    let m = cols(c3[0], c3[1], c3[2]);
    if se3::det(&m) < 0.0 {
        // Flip the axis least certain of its sign.
        let k = (0..3)
            .min_by(|&a, &b| {
                c3[a]
                    .dot(axes[a])
                    .abs()
                    .total_cmp(&c3[b].dot(axes[b]).abs())
            })
            .unwrap_or(0);
        c3[k] = c3[k] * -1.0;
    }
    Some(BoneFrame {
        name: name.to_string(),
        kind: Kind::Principal,
        origin: c,
        axes: cols(c3[0], c3[1], c3[2]),
        superior: None,
        inferior: None,
        medial: None,
        landmarks: Vec::new(),
        note: None,
    })
}

/// A vertebra's frame from its endplates (see the module doc).
fn vertebra(name: &str, points: &[Vec3], bin: f64) -> Option<BoneFrame> {
    if points.len() < MIN_POINTS {
        return None;
    }
    let c = mean(points)?;
    let s0 = ez();
    let a0 = ey() * -1.0;
    let lat = ex();
    let front: Vec<Vec3> = points
        .iter()
        .filter(|p| (**p - c).dot(a0) > 0.0)
        .copied()
        .collect();
    if front.len() < MIN_POINTS / 2 {
        return None;
    }
    let mid = mean(&front)?.dot(lat);
    let var = front
        .iter()
        .map(|p| (p.dot(lat) - mid).powi(2))
        .sum::<f64>()
        / front.len() as f64;
    let half = 1.2 * var.sqrt() + 0.5 * bin;
    let body: Vec<Vec3> = front
        .into_iter()
        .filter(|p| (p.dot(lat) - mid).abs() <= half)
        .collect();
    if body.len() < MIN_POINTS / 2 {
        return None;
    }
    let cb = mean(&body)?;
    let in_body = |p: Vec3| (p - c).dot(a0) > 0.0 && (p.dot(lat) - mid).abs() <= half;
    let sup = endplate(points, &in_body, s0, bin, true, VERTEBRA_TILT_DEG)?;
    let inf = endplate(points, &in_body, s0, bin, false, VERTEBRA_TILT_DEG)?;
    let z = (sup + inf).normalized();
    let mut back = orth(c - cb, z);
    if back.length() < 1e-3 {
        back = orth(ey(), z);
    }
    let y = back.normalized();
    let x = y.cross(z);
    Some(BoneFrame {
        name: name.to_string(),
        kind: Kind::Vertebra,
        origin: cb,
        axes: cols(x, y, z),
        superior: Some(sup),
        inferior: Some(inf),
        medial: None,
        landmarks: vec![("body centre", cb)],
        note: None,
    })
}

/// The sacrum's frame from its S1 plate (see the module doc).
fn sacrum(name: &str, points: &[Vec3], bin: f64) -> Option<BoneFrame> {
    if points.len() < MIN_POINTS {
        return None;
    }
    let c = mean(points)?;
    let s0 = ez();
    let a0 = ey() * -1.0;
    let top = points
        .iter()
        .map(|p| p.dot(s0))
        .fold(f64::NEG_INFINITY, f64::max);
    let upper: Vec<Vec3> = points
        .iter()
        .filter(|p| top - p.dot(s0) <= SACRUM_TOP_MM && (p.x - c.x).abs() <= SACRUM_HALF_WIDTH_MM)
        .copied()
        .collect();
    let cu = mean(&upper)?;
    let region: Vec<Vec3> = upper
        .into_iter()
        .filter(|p| (*p - cu).dot(a0) >= -5.0)
        .collect();
    if region.len() < MIN_POINTS / 2 {
        return None;
    }
    let in_s1 = |p: Vec3| {
        top - p.dot(s0) <= SACRUM_TOP_MM
            && (p.x - c.x).abs() <= SACRUM_HALF_WIDTH_MM
            && (p - cu).dot(a0) >= -5.0
    };
    let plate = endplate(points, &in_s1, s0, bin, true, SACRUM_TILT_DEG)?;
    let m = frame_zx(plate, ex())?;
    let cr = mean(&region)?;
    Some(BoneFrame {
        name: name.to_string(),
        kind: Kind::Sacrum,
        origin: cr,
        axes: m,
        superior: Some(plate),
        inferior: None,
        medial: None,
        landmarks: vec![("S1 body", cr)],
        note: None,
    })
}

/// The anterior pelvic plane on the two hip bones (see the module doc).
fn pelvis(name: &str, left: &[Vec3], right: &[Vec3]) -> Option<BoneFrame> {
    if left.len() < MIN_POINTS || right.len() < MIN_POINTS {
        return None;
    }
    let (cl, cr) = (mean(left)?, mean(right)?);
    let mid = (cl + cr) * 0.5;
    let parts = |pts: &[Vec3], c: Vec3| -> (Vec<Vec3>, Vec<Vec3>) {
        let reach = (c - mid).dot(ex()).abs();
        let upper = pts.iter().filter(|p| p.z > c.z).copied().collect();
        let lower = pts
            .iter()
            .filter(|p| p.z < c.z && (**p - mid).dot(ex()).abs() < reach)
            .copied()
            .collect();
        (upper, lower)
    };
    let (ul, ll) = parts(left, cl);
    let (ur, lr) = parts(right, cr);
    if ul.is_empty() || ll.is_empty() || ur.is_empty() || lr.is_empty() {
        return None;
    }
    let front = |pts: &[Vec3], n: Vec3| -> Vec3 {
        let mut best = pts[0];
        for p in pts {
            if p.dot(n) > best.dot(n) {
                best = *p;
            }
        }
        best
    };
    let mut n = ey() * -1.0;
    let mut pts = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
    for _ in 0..30 {
        let (al, ar) = (front(&ul, n), front(&ur, n));
        let sym = (front(&ll, n) + front(&lr, n)) * 0.5;
        pts = (al, ar, sym);
        let mut m = (al - ar).cross(sym - ar);
        if m.length() < 1e-9 {
            return None;
        }
        m = m.normalized();
        if m.dot(n) < 0.0 {
            m = m * -1.0;
        }
        let done = (m - n).length() < 1e-9;
        n = m;
        if done {
            break;
        }
    }
    let (al, ar, sym) = pts;
    let x = (al - ar).normalized();
    let y = orth(n * -1.0, x).normalized();
    let z = x.cross(y);
    // A pelvis the scan cuts (the pubis below its field of view, an ilium
    // beside it) gives points that are no spines and no symphysis: an
    // adult's ASIS are 12 to 36 cm apart, the two pubic points within 6 cm
    // of each other and of the midline, the symphysis 4 to 20 cm below the
    // spines.
    let (pl, pr) = (front(&ll, n), front(&lr, n));
    let mid = (al + ar) * 0.5;
    let width = (al - ar).length();
    let drop = (mid - sym).dot(z);
    if !(120.0..=360.0).contains(&width)
        || (pl - pr).length() > 60.0
        || (sym - mid).dot(x).abs() > 25.0
        || !(40.0..=200.0).contains(&drop)
    {
        return None;
    }
    Some(BoneFrame {
        name: name.to_string(),
        kind: Kind::Pelvis,
        origin: (al + ar) * 0.5,
        axes: cols(x, y, z),
        superior: None,
        inferior: None,
        medial: None,
        landmarks: vec![
            ("ASIS left", al),
            ("ASIS right", ar),
            ("pubic symphysis", sym),
        ],
        note: None,
    })
}

/// A femur's frame from its shaft and neck (see the module doc); `toward`
/// is a point of the pelvis, when there is one.
fn femur(name: &str, side: Side, points: &[Vec3], toward: Option<Vec3>) -> Option<BoneFrame> {
    if points.len() < MIN_POINTS {
        return None;
    }
    let (c, _, v) = pca(points)?;
    let mut u = v[2];
    let h: Vec<f64> = points.iter().map(|p| (*p - c).dot(u)).collect();
    let (lo, hi) = h
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    if hi - lo < MIN_FEMUR_MM {
        return None;
    }
    // Which end is proximal: the one nearer the pelvis, else the wider
    // (head, neck and trochanters against the shaft).
    let flip = match toward {
        Some(t) => (t - c).dot(u) < 0.0,
        None => {
            let spread = |near_top: bool| {
                let sel: Vec<Vec3> = points
                    .iter()
                    .zip(&h)
                    .filter(|(_, &x)| {
                        if near_top {
                            x > hi - 0.2 * (hi - lo)
                        } else {
                            x < lo + 0.2 * (hi - lo)
                        }
                    })
                    .map(|(p, _)| orth(*p - c, u))
                    .collect();
                let m = mean(&sel).unwrap_or_default();
                sel.iter().map(|d| (*d - m).length()).sum::<f64>() / sel.len().max(1) as f64
            };
            spread(false) > spread(true)
        }
    };
    if flip {
        u = u * -1.0;
    }
    let top = points
        .iter()
        .map(|p| (*p - c).dot(u))
        .fold(f64::NEG_INFINITY, f64::max);
    let shaft: Vec<Vec3> = points
        .iter()
        .filter(|p| (**p - c).dot(u) < top - SHAFT_FROM_MM)
        .copied()
        .collect();
    let shaft_len = shaft
        .iter()
        .map(|p| (*p - c).dot(u))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
            (a.min(x), b.max(x))
        });
    let (axis, line, note) =
        if shaft.len() >= MIN_POINTS / 2 && shaft_len.1 - shaft_len.0 >= MIN_SHAFT_MM {
            let (cs, _, vs) = pca(&shaft)?;
            let a = if vs[2].dot(u) < 0.0 {
                vs[2] * -1.0
            } else {
                vs[2]
            };
            (a, cs, None)
        } else {
            (
                u,
                c,
                Some("the whole femur's axis: under 30 mm of shaft in the scan"),
            )
        };
    // The neck: the proximal part on the medial side of the shaft's line.
    let m0 = ex() * -side.sign();
    let top_a = points
        .iter()
        .map(|p| (*p - line).dot(axis))
        .fold(f64::NEG_INFINITY, f64::max);
    let offs: Vec<Vec3> = points
        .iter()
        .filter(|p| (**p - line).dot(axis) > top_a - NECK_MM)
        .map(|p| orth(*p - line, axis))
        .filter(|d| d.dot(m0) > 0.0)
        .collect();
    let medial = match mean(&offs) {
        Some(d) if d.length() > 3.0 => orth(d, axis).normalized(),
        _ => orth(m0, axis).normalized(),
    };
    let m = frame_zx(axis, medial * -side.sign())?;
    Some(BoneFrame {
        name: name.to_string(),
        kind: Kind::Femur(side),
        origin: line,
        axes: m,
        superior: None,
        inferior: None,
        medial: Some(medial),
        landmarks: vec![("proximal end", line + axis * top_a)],
        note,
    })
}

/// Every bone's frame among `names` (each with its mask on `grid`), the
/// points mapped by `to` first (the anchor frame into a state's own
/// coordinates; the identity to stay in the grid's). Bones are told by
/// [`super::fit::is_bone`]; both hip bones share the pelvis's frame. In the
/// order of `names`; a bone whose anatomical frame cannot be found gets its
/// principal axes.
pub fn frames(names: &[String], masks: &[&BoxedMask], grid: &Grid, to: &Rigid) -> Vec<BoneFrame> {
    frames_with(names, masks, grid, to, &[])
}

/// [`frames`], with the bones a scan cuts (`cut`, by index of `names`;
/// missing, not cut): a vertebra or a sacrum that reaches the edge of what
/// its scan covers has the cut for an endplate, so it gets its principal
/// axes, noted, and no parameter reads it. A femur is always cut somewhere
/// down its shaft and is read all the same; a pelvis the scan cuts is told
/// by its landmarks.
pub fn frames_with(
    names: &[String],
    masks: &[&BoxedMask],
    grid: &Grid,
    to: &Rigid,
    cut: &[bool],
) -> Vec<BoneFrame> {
    use rayon::prelude::*;
    let bin = grid.spacing.iter().copied().fold(0.0, f64::max).max(0.5);
    let n = names.len().min(masks.len());
    let points: Vec<Option<Vec<Vec3>>> = (0..n)
        .into_par_iter()
        .map(|i| {
            if !super::fit::is_bone(&names[i]) && role(&names[i]) == Role::Other {
                return None;
            }
            let mut v = Vec::with_capacity(masks[i].count());
            masks[i].for_each_set(|a, b, c| {
                v.push(to.map(grid.voxel_to_patient(a as f64, b as f64, c as f64)))
            });
            (!v.is_empty()).then_some(v)
        })
        .collect();
    let roles: Vec<Role> = names.iter().take(n).map(|s| role(s)).collect();
    // The pelvis: two hip bones, or one of both split at its middle.
    let hip = |s: Side| roles.iter().position(|r| *r == Role::Hip(s));
    let pelvis_frame = match (hip(Side::Left), hip(Side::Right)) {
        (Some(l), Some(r)) => match (&points[l], &points[r]) {
            (Some(a), Some(b)) => pelvis("pelvis", a, b),
            _ => None,
        },
        _ => roles
            .iter()
            .position(|r| *r == Role::Pelvis)
            .and_then(|i| points[i].as_ref())
            .and_then(|p| {
                let cx = mean(p)?.x;
                let (l, r): (Vec<Vec3>, Vec<Vec3>) = p.iter().partition(|q| q.x > cx);
                pelvis("pelvis", &l, &r)
            }),
    };
    let pelvis_point = pelvis_frame.as_ref().map(|f| f.origin).or_else(|| {
        roles
            .iter()
            .position(|r| matches!(r, Role::Hip(_) | Role::Pelvis | Role::Sacrum))
            .and_then(|i| points[i].as_deref().and_then(mean))
    });
    (0..n)
        .into_par_iter()
        .map(|i| {
            let pts = points[i].as_ref()?;
            let name = &names[i];
            let is_cut = cut.get(i).copied().unwrap_or(false);
            if is_cut && matches!(roles[i], Role::Sacrum | Role::Vertebra(_)) {
                return principal(name, pts).map(|mut f| {
                    f.note = Some("cut by the scan: its principal axes");
                    f
                });
            }
            let found = match roles[i] {
                Role::Hip(_) | Role::Pelvis => pelvis_frame.clone().map(|mut f| {
                    f.name = name.clone();
                    f
                }),
                Role::Sacrum => sacrum(name, pts, bin),
                Role::Vertebra(_) => vertebra(name, pts, bin),
                Role::Femur(s) => femur(name, s, pts, pelvis_point),
                Role::Other => None,
            };
            found.or_else(|| principal(name, pts))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .flatten()
        .collect()
}

/// A posture parameter (see the module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Param {
    PelvicTilt,
    SacralSlope,
    LumbarLordosis,
    ThoracicKyphosis,
    HipFlexion(Side),
    HipAbduction(Side),
    HipRotation(Side),
}

impl Param {
    pub const ALL: [Param; 10] = [
        Param::PelvicTilt,
        Param::SacralSlope,
        Param::LumbarLordosis,
        Param::ThoracicKyphosis,
        Param::HipFlexion(Side::Left),
        Param::HipFlexion(Side::Right),
        Param::HipAbduction(Side::Left),
        Param::HipAbduction(Side::Right),
        Param::HipRotation(Side::Left),
        Param::HipRotation(Side::Right),
    ];

    pub fn label(self) -> String {
        match self {
            Param::PelvicTilt => "Pelvic tilt".into(),
            Param::SacralSlope => "Sacral slope".into(),
            Param::LumbarLordosis => "Lumbar lordosis L1-S1".into(),
            Param::ThoracicKyphosis => "Thoracic kyphosis T4-T12".into(),
            Param::HipFlexion(s) => format!("Hip flexion {}", s.letter()),
            Param::HipAbduction(s) => format!("Hip abduction {}", s.letter()),
            Param::HipRotation(s) => format!("Hip rotation {}", s.letter()),
        }
    }

    /// `pelvic_tilt`, `hip_flexion_l`: how files and the MCP name it.
    pub fn key(self) -> String {
        let side = |s: Side| s.letter().to_ascii_lowercase();
        match self {
            Param::PelvicTilt => "pelvic_tilt".into(),
            Param::SacralSlope => "sacral_slope".into(),
            Param::LumbarLordosis => "lumbar_lordosis".into(),
            Param::ThoracicKyphosis => "thoracic_kyphosis".into(),
            Param::HipFlexion(s) => format!("hip_flexion_{}", side(s)),
            Param::HipAbduction(s) => format!("hip_abduction_{}", side(s)),
            Param::HipRotation(s) => format!("hip_rotation_{}", side(s)),
        }
    }

    pub fn from_key(k: &str) -> Option<Param> {
        let k = k.trim().to_ascii_lowercase();
        Param::ALL.into_iter().find(|p| p.key() == k)
    }

    /// What it is, in a sentence.
    pub fn hint(self) -> &'static str {
        match self {
            Param::PelvicTilt => {
                "The anterior pelvic plane (both ASIS, the pubic symphysis) against the scanner's \
                 coronal plane, in the sagittal plane; positive with the ASIS in front (anterior tilt)."
            }
            Param::SacralSlope => {
                "The S1 plate against the scanner's axial plane, in the sagittal plane; positive \
                 facing forward."
            }
            Param::LumbarLordosis => {
                "The S1 plate's sagittal angle less L1's superior endplate's (Cobb); positive for a \
                 lordosis."
            }
            Param::ThoracicKyphosis => {
                "T4's superior endplate's sagittal angle less T12's inferior endplate's (Cobb); \
                 positive for a kyphosis."
            }
            Param::HipFlexion(_) => {
                "The femoral shaft in the pelvis's sagittal plane; positive with the knee forward."
            }
            Param::HipAbduction(_) => {
                "The femoral shaft out of the pelvis's sagittal plane; positive with the knee away \
                 from the midline."
            }
            Param::HipRotation(_) => {
                "Minus the femoral neck's angle in front of the pelvis's medial direction, about \
                 the shaft once flexion and abduction are undone (about -15 with the usual \
                 anteversion); its change is the internal rotation."
            }
        }
    }
}

/// The rotation taking unit `a` onto unit `b` by the shortest turn.
fn shortest(a: Vec3, b: Vec3) -> M3 {
    let w = a.cross(b);
    let s = w.length();
    let c = a.dot(b);
    if s < 1e-12 {
        return se3::I3;
    }
    let angle = s.atan2(c);
    se3::exp(&Twist {
        w: w * (angle / s),
        v: Vec3::ZERO,
    })
    .r
}

/// The hip's flexion, abduction and rotation, degrees, of the femur's
/// frame `f` in the pelvis's `p` (both in one coordinate system).
pub fn hip_angles(p: &BoneFrame, f: &BoneFrame, side: Side) -> [f64; 3] {
    let pt = se3::transpose(&p.axes);
    let z = se3::mat_vec(&pt, f.axis(2));
    let flexion = z.y.atan2(z.z).to_degrees();
    let abduction = (-side.sign() * z.x).clamp(-1.0, 1.0).asin().to_degrees();
    let medial = f.medial.unwrap_or_else(|| f.axis(0) * -side.sign());
    let back = shortest(z, ez());
    let m = se3::mat_vec(&back, se3::mat_vec(&pt, medial));
    let version = (-m.y).atan2(-side.sign() * m.x).to_degrees();
    [flexion, abduction, -version]
}

/// The parameters of a set of frames, all in one scanner's patient axes
/// (see the module doc); `None` where the bones are not there.
pub fn parameters(frames: &[BoneFrame]) -> Vec<(Param, Option<f64>)> {
    let kind = |k: Kind| frames.iter().find(|f| f.kind == k);
    let level = |l: u32| {
        frames
            .iter()
            .find(|f| f.kind == Kind::Vertebra && spine_level(&f.name) == Some(l))
    };
    let pelvis = kind(Kind::Pelvis);
    let sacrum = kind(Kind::Sacrum).and_then(|f| f.superior);
    let l1 = level(20).and_then(|f| f.superior);
    let t4 = level(11).and_then(|f| f.superior);
    let t12 = level(19).and_then(|f| f.inferior);
    let hip = |s: Side| -> Option<[f64; 3]> { Some(hip_angles(pelvis?, kind(Kind::Femur(s))?, s)) };
    let (hl, hr) = (hip(Side::Left), hip(Side::Right));
    let of_side = |s: Side, k: usize| match s {
        Side::Left => hl.map(|h| h[k]),
        Side::Right => hr.map(|h| h[k]),
    };
    Param::ALL
        .into_iter()
        .map(|p| {
            let v = match p {
                Param::PelvicTilt => pelvis.map(|f| sagittal_deg(f.axis(2))),
                Param::SacralSlope => sacrum.map(sagittal_deg),
                Param::LumbarLordosis => sacrum
                    .zip(l1)
                    .map(|(a, b)| sagittal_deg(a) - sagittal_deg(b)),
                Param::ThoracicKyphosis => {
                    t4.zip(t12).map(|(a, b)| sagittal_deg(a) - sagittal_deg(b))
                }
                Param::HipFlexion(s) => of_side(s, 0),
                Param::HipAbduction(s) => of_side(s, 1),
                Param::HipRotation(s) => of_side(s, 2),
            };
            (p, v)
        })
        .collect()
}

/// A joint's turn read in its first bone's frame `fa` (columns, the first
/// state): `rel` (the second bone's motion relative to the first's, in the
/// first state's patient axes) as `Rz Ry Rx` about the frame's own `x`
/// (flexion-extension for a frame whose `x` runs left), `y` and `z`,
/// degrees.
pub fn joint_angles(fa: &M3, rel: &M3) -> [f64; 3] {
    let r = se3::mat_mul(&se3::transpose(fa), &se3::mat_mul(rel, fa));
    se3::patient_axis_angles(&r)
}

/// One posture parameter through the states and along the path.
#[derive(Clone, Debug)]
pub struct ParamRow {
    pub param: Param,
    /// Per state: from its own contours, in its own scanner's axes.
    pub per_state: Vec<Option<f64>>,
    /// Per time sample: the first state's frames moved along the path, in
    /// the scanner's axes turned between the states; NaN without the bones.
    pub at: Vec<f64>,
}

impl ParamRow {
    /// From the first state to state `k`, as contoured.
    pub fn change(&self, k: usize) -> Option<f64> {
        Some((*self.per_state.get(k)?)? - (*self.per_state.first()?)?)
    }

    /// From the first state to the last, as contoured.
    pub fn whole_change(&self) -> Option<f64> {
        self.change(self.per_state.len().checked_sub(1)?)
    }

    /// Along the path, at time `t` (the sampled values interpolated).
    pub fn at_time(&self, times: &[f64], t: f64) -> f64 {
        super::measure::lerp_at(times, &self.at, t)
    }
}

/// A bone's frame as the tables list it.
#[derive(Clone, Debug)]
pub struct FrameRow {
    pub name: String,
    pub method: &'static str,
    pub note: Option<&'static str>,
}

/// The anatomical block of the tables.
#[derive(Clone, Debug, Default)]
pub struct AnatomyTable {
    /// The bones of the first state with their frames.
    pub frames: Vec<FrameRow>,
    /// The parameters some state has.
    pub rows: Vec<ParamRow>,
}

impl AnatomyTable {
    pub fn row(&self, p: Param) -> Option<&ParamRow> {
        self.rows.iter().find(|r| r.param == p)
    }
}

/// The scanner's rotation at time `t`: the anchor frame into the axes of
/// the state before, turned at a constant rate into the next's.
pub fn scanner_at(model: &super::PostureModel, t: f64) -> M3 {
    let (i, s) = model.locate(t);
    let a = model.to_state[i].r;
    let Some(b) = model.to_state.get(i + 1).map(|g| g.r) else {
        return a;
    };
    let d = se3::mat_mul(&se3::transpose(&a), &b);
    let w = se3::log_rotation(&d);
    let step = se3::exp(&Twist {
        w: w * s,
        v: Vec3::ZERO,
    })
    .r;
    se3::mat_mul(&a, &step)
}

/// The anatomical block (see the module doc): `structures` the tables'
/// (masks per state on `grid`, the anchor frame), `times` the sampled
/// times and `poses` per sample a bone's motion from the first state, by
/// name, where the tables have it (the bodies); any other bone's pose is the
/// rigid fit of its points carried by `fields` (the forward field at each
/// sample). `first` are the first state's [`frames`] in the anchor frame,
/// `cuts` per state the structures its scan cuts ([`frames_with`]).
#[allow(clippy::too_many_arguments)]
pub fn table(
    model: &super::PostureModel,
    grid: &Grid,
    structures: &[super::measure::StructureInput],
    times: &[f64],
    fields: &[super::svf::Field],
    poses: &[(String, Vec<Rigid>)],
    first: &[BoneFrame],
    cuts: &[Vec<bool>],
) -> AnatomyTable {
    let names: Vec<String> = structures.iter().map(|s| s.name.clone()).collect();
    let n_states = model.states.len();
    // Per state, on its own contours and in its own scanner's axes.
    let per_state: Vec<Vec<(Param, Option<f64>)>> = (0..n_states)
        .map(|k| {
            let masks: Vec<&BoxedMask> = structures.iter().map(|s| &s.masks[k]).collect();
            let to = model.to_state.get(k).copied().unwrap_or(Rigid::IDENTITY);
            let cut = cuts.get(k).map_or(&[][..], |c| c.as_slice());
            parameters(&frames_with(&names, &masks, grid, &to, cut))
        })
        .collect();
    // The first state's frames (`first`, the anchor frame), moved along the
    // path.
    let wanted = |f: &BoneFrame| f.kind != Kind::Principal;
    let moved_poses: Vec<(String, Vec<Rigid>)> = first
        .iter()
        .filter(|f| wanted(f))
        .filter_map(|f| {
            if let Some((_, p)) = poses.iter().find(|(n, _)| *n == f.name) {
                return Some((f.name.clone(), p.clone()));
            }
            let s = structures.iter().find(|s| s.name == f.name)?;
            let pts = super::measure::mask_points(&s.masks[0], grid, 600);
            let p = fields
                .iter()
                .map(|fld| {
                    let moved: Vec<Vec3> = pts.iter().map(|&q| fld.map(q)).collect();
                    super::measure::procrustes(&pts, &moved)
                })
                .collect();
            Some((f.name.clone(), p))
        })
        .collect();
    let along: Vec<Vec<(Param, Option<f64>)>> = times
        .iter()
        .enumerate()
        .map(|(m, &t)| {
            let r = scanner_at(model, t);
            let moved: Vec<BoneFrame> = first
                .iter()
                .filter(|f| wanted(f))
                .filter_map(|f| {
                    let g = moved_poses.iter().find(|(n, _)| *n == f.name)?.1.get(m)?;
                    let into = Rigid {
                        r: se3::mat_mul(&r, &g.r),
                        t: se3::mat_vec(&r, g.t),
                    };
                    Some(f.moved(&into))
                })
                .collect();
            parameters(&moved)
        })
        .collect();
    let rows = Param::ALL
        .into_iter()
        .enumerate()
        .filter_map(|(pi, p)| {
            let ps: Vec<Option<f64>> = per_state.iter().map(|v| v[pi].1).collect();
            let at: Vec<f64> = along.iter().map(|v| v[pi].1.unwrap_or(f64::NAN)).collect();
            (ps.iter().any(Option::is_some) || at.iter().any(|x| x.is_finite())).then_some(
                ParamRow {
                    param: p,
                    per_state: ps,
                    at,
                },
            )
        })
        .collect();
    AnatomyTable {
        frames: first
            .iter()
            .map(|f| FrameRow {
                name: f.name.clone(),
                method: f.kind.method(),
                note: f.note,
            })
            .collect(),
        rows,
    }
}

/// What the posture window's angles fold shows: a header and one row per
/// parameter (label, each state's value, the change first to last, the
/// value at time `t` along the path), then one per joint (its turn at `t`
/// read in its first bone's frame, about that frame's x, y and z), as text
/// with one decimal. Empty when the tables have no anatomical block.
pub fn fold_rows(tables: &super::measure::Tables, t: f64) -> (Vec<String>, Vec<Vec<String>>) {
    let Some(a) = &tables.anatomy else {
        return (Vec::new(), Vec::new());
    };
    let f = |v: Option<f64>| {
        v.filter(|x| x.is_finite())
            .map_or(String::new(), |x| format!("{x:.1}"))
    };
    let mut head = vec!["Parameter (deg)".to_string()];
    head.extend(tables.states.iter().map(|s| s.label.clone()));
    head.push("Change".into());
    head.push(format!("At t = {t:.2}"));
    let mut rows: Vec<Vec<String>> = a
        .rows
        .iter()
        .map(|r| {
            let mut v = vec![r.param.label()];
            v.extend(r.per_state.iter().map(|x| f(*x)));
            v.push(f(r.whole_change()));
            v.push(f(Some(r.at_time(&tables.times, t))));
            v
        })
        .collect();
    for j in &tables.joints {
        if j.at_anatomical.is_empty() {
            continue;
        }
        let k = tables.nearest(t);
        let Some(v) = j.at_anatomical.get(k) else {
            continue;
        };
        let mut row = vec![format!("{} in {}'s frame (x, y, z)", j.name, j.first)];
        row.extend(std::iter::repeat_n(String::new(), tables.states.len()));
        row.push(String::new());
        row.push(format!("{:.1}, {:.1}, {:.1}", v[0], v[1], v[2]));
        rows.push(row);
    }
    (head, rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The points of `inside` on a lattice of `step` mm, `n` steps each
    /// way from the origin.
    fn shape(n: i64, step: f64, inside: impl Fn(Vec3) -> bool) -> Vec<Vec3> {
        let mut v = Vec::new();
        for k in -n..=n {
            for j in -n..=n {
                for i in -n..=n {
                    let p = Vec3::new(i as f64, j as f64, k as f64) * step;
                    if inside(p) {
                        v.push(p);
                    }
                }
            }
        }
        v
    }

    /// A rotation about the patient's left-right axis by `deg` (positive
    /// turns superior towards anterior: +z towards -y).
    fn about_x(deg: f64) -> M3 {
        se3::exp(&Twist {
            w: Vec3::new(deg.to_radians(), 0.0, 0.0),
            v: Vec3::ZERO,
        })
        .r
    }

    #[test]
    fn names_tell_the_bones() {
        assert_eq!(role("hip_left"), Role::Hip(Side::Left));
        assert_eq!(role("Bone_Pelvic_R"), Role::Hip(Side::Right));
        assert_eq!(role("femur_right"), Role::Femur(Side::Right));
        assert_eq!(role("Femur_L"), Role::Femur(Side::Left));
        assert_eq!(role("Femur_Head_L"), Role::Other);
        assert_eq!(role("VB_T06"), Role::Vertebra(13));
        assert_eq!(role("vertebrae_L1"), Role::Vertebra(20));
        assert_eq!(role("Sacrum"), Role::Sacrum);
        assert_eq!(role("rib_left_3"), Role::Other);
    }

    #[test]
    fn the_sagittal_angle_reads_forward_tilt_as_positive() {
        let up = ez();
        assert!(sagittal_deg(up).abs() < 1e-12);
        let fwd = se3::mat_vec(&about_x(30.0), up);
        assert!(fwd.y < 0.0, "{fwd:?}");
        assert!((sagittal_deg(fwd) - 30.0).abs() < 1e-9);
    }

    /// A vertebral body (a cylinder along `axis`, its endplates flat)
    /// with a spinous process behind it: the endplates' normals are the
    /// axis.
    fn vertebra_points(tilt_deg: f64) -> Vec<Vec3> {
        let r = about_x(tilt_deg);
        let rt = se3::transpose(&r);
        shape(40, 1.0, |p| {
            let q = se3::mat_vec(&rt, p);
            let body = (q.x * q.x + (q.y + 12.0).powi(2)) <= 15.0 * 15.0 && q.z.abs() <= 12.0;
            let process = q.x.abs() <= 3.0 && q.y >= 3.0 && q.y <= 30.0 && q.z.abs() <= 6.0;
            // The arch: pedicles and laminae round the canal, and the
            // transverse processes.
            let r = (q.x * q.x + (q.y - 8.0).powi(2)).sqrt();
            let arch = (7.0..=13.0).contains(&r) && q.y >= 0.0 && q.z.abs() <= 7.0;
            let transverse = q.x.abs() <= 35.0 && (2.0..=8.0).contains(&q.y) && q.z.abs() <= 4.0;
            body || process || arch || transverse
        })
    }

    #[test]
    fn a_vertebra_reads_its_endplates() {
        for tilt in [0.0, 20.0, -25.0] {
            let pts = vertebra_points(tilt);
            let f = vertebra("vertebrae_L3", &pts, 1.0).expect("a frame");
            let axis = se3::mat_vec(&about_x(tilt), ez());
            for n in [f.superior.unwrap(), f.inferior.unwrap()] {
                let off = n.dot(axis).clamp(-1.0, 1.0).acos().to_degrees();
                assert!(off < 1.5, "tilt {tilt}: endplate {off:.2} deg off");
            }
            assert!((sagittal_deg(f.superior.unwrap()) - tilt).abs() < 1.5);
            // y runs from the body to the process: posterior.
            assert!(f.axis(1).dot(se3::mat_vec(&about_x(tilt), ey())) > 0.95);
        }
    }

    /// A pelvis of two hip bones whose ASIS and pubis are knobs in front,
    /// tilted by `deg` about the left-right axis through the origin.
    fn hips(deg: f64) -> (Vec<Vec3>, Vec<Vec3>) {
        let r = about_x(deg);
        let rt = se3::transpose(&r);
        let side = |s: f64| {
            shape(45, 2.0, move |p| {
                let q = se3::mat_vec(&rt, p);
                let x = s * q.x;
                // The ilium: a plate behind the plane, a knob reaching it.
                let ilium = (25.0..=70.0).contains(&x)
                    && (0.0..=50.0).contains(&q.z)
                    && (5.0..=40.0).contains(&q.y);
                let asis = (q - Vec3::new(s * 65.0, 0.0, 45.0)).length() <= 6.0;
                // The pubis: a bar towards the midline, its front at the plane.
                let pubis = (4.0..=40.0).contains(&x)
                    && (-60.0..=-45.0).contains(&q.z)
                    && (0.0..=15.0).contains(&q.y);
                let tubercle = (q - Vec3::new(s * 10.0, -2.0, -52.0)).length() <= 4.0;
                let ischium = (30.0..=50.0).contains(&x)
                    && (-70.0..=0.0).contains(&q.z)
                    && (15.0..=40.0).contains(&q.y);
                ilium || asis || pubis || tubercle || ischium
            })
        };
        (side(1.0), side(-1.0))
    }

    #[test]
    fn the_pelvic_plane_touches_the_spines_and_the_symphysis() {
        for deg in [0.0, 12.0, -25.0] {
            let (l, r) = hips(deg);
            let f = pelvis("pelvis", &l, &r).expect("a pelvis");
            let tilt = sagittal_deg(f.axis(2));
            assert!((tilt - deg).abs() < 2.0, "tilt {tilt:.2}, want {deg}");
            assert!(f.axis(0).x > 0.99, "{:?}", f.axis(0));
            let asis = f.landmarks[0].1;
            let want = se3::mat_vec(&about_x(deg), Vec3::new(65.0, -6.0, 45.0));
            // The tip of a knob on a 2 mm lattice, along a normal a degree
            // or two off: within a few voxels.
            assert!((asis - want).length() < 6.0, "{asis:?} vs {want:?}");
        }
    }

    /// A femur: a shaft along `-z` from a head offset medially, turned by
    /// `flex` about the left-right axis through the head (the knee goes
    /// forward for a positive flexion).
    fn femur_points(side: Side, flex: f64) -> Vec<Vec3> {
        let r = about_x(-flex);
        let rt = se3::transpose(&r);
        let s = side.sign();
        let head = Vec3::new(s * 80.0, 0.0, 0.0);
        let shaft_top = Vec3::new(s * 115.0, 0.0, -30.0);
        shape(60, 3.0, move |p| {
            let q = se3::mat_vec(&rt, p - head) + head;
            let ball = (q - head).length() <= 22.0;
            let d = q - shaft_top;
            let shaft = d.x * d.x + d.y * d.y <= 13.0 * 13.0 && q.z <= -30.0 && q.z >= -150.0;
            // The neck: from the head to the top of the shaft.
            let a = (shaft_top - head).normalized();
            let t = (q - head).dot(a).clamp(0.0, (shaft_top - head).length());
            let neck = (q - (head + a * t)).length() <= 12.0;
            ball || shaft || neck
        })
    }

    #[test]
    fn the_hips_read_their_flexion() {
        let (l, r) = hips(0.0);
        let p = pelvis("pelvis", &l, &r).unwrap();
        for flex in [0.0, 45.0, 90.0] {
            for side in [Side::Left, Side::Right] {
                let pts = femur_points(side, flex);
                let f = femur("femur", side, &pts, Some(p.origin)).expect("a femur");
                let [fl, ab, _] = hip_angles(&p, &f, side);
                assert!(
                    (fl - flex).abs() < 2.0,
                    "{side:?} flexion {fl:.2}, want {flex}"
                );
                assert!(ab.abs() < 2.0, "{side:?} abduction {ab:.2}");
            }
        }
    }

    #[test]
    fn parameters_do_not_depend_on_where_the_scanner_put_the_bones() {
        // The same pelvis and femurs read through two placements that
        // differ by a turn about the vertical axis and a shift: every
        // reading the same; and a pelvis turned back by 20 degrees reads 20
        // less of tilt.
        let (l, r) = hips(5.0);
        let fl = femur_points(Side::Left, 30.0);
        let fr = femur_points(Side::Right, 10.0);
        let read = |g: &Rigid| {
            let m = |v: &[Vec3]| v.iter().map(|p| g.map(*p)).collect::<Vec<_>>();
            let p = pelvis("pelvis", &m(&l), &m(&r)).unwrap();
            let a = femur("femur_left", Side::Left, &m(&fl), Some(p.origin)).unwrap();
            let b = femur("femur_right", Side::Right, &m(&fr), Some(p.origin)).unwrap();
            parameters(&[p, a, b])
        };
        let id = read(&Rigid::IDENTITY);
        let turned = read(&Rigid {
            r: se3::exp(&Twist {
                w: Vec3::new(0.0, 0.0, 0.3),
                v: Vec3::ZERO,
            })
            .r,
            t: Vec3::new(12.0, -7.0, 30.0),
        });
        for ((p, a), (_, b)) in id.iter().zip(&turned) {
            match (a, b) {
                (Some(a), Some(b)) => assert!((a - b).abs() < 2.0, "{p:?}: {a:.2} vs {b:.2}"),
                (None, None) => {}
                _ => panic!("{p:?}: {a:?} vs {b:?}"),
            }
        }
        let get =
            |v: &[(Param, Option<f64>)], p: Param| v.iter().find(|x| x.0 == p).unwrap().1.unwrap();
        assert!((get(&id, Param::PelvicTilt) - 5.0).abs() < 2.0);
        // The pelvis tilted forward flexes the hip: 30 + 5.
        assert!(
            (get(&id, Param::HipFlexion(Side::Left)) - 35.0).abs() < 3.0,
            "{id:?}"
        );
        let back = read(&Rigid {
            r: about_x(-20.0),
            t: Vec3::ZERO,
        });
        assert!(
            (get(&back, Param::PelvicTilt) - (5.0 - 20.0)).abs() < 2.0,
            "{back:?}"
        );
        // The hips are the femur against the pelvis: turning both changes
        // neither.
        assert!(
            (get(&back, Param::HipFlexion(Side::Left)) - get(&id, Param::HipFlexion(Side::Left)))
                .abs()
                < 2.0
        );
    }

    #[test]
    fn a_joint_reads_its_turn_about_its_own_axes() {
        // A parent frame turned 40 degrees about AP; the child flexes 25
        // degrees about the parent's own x. In patient axes that is split
        // between RL and SI; in the parent's frame it is x alone.
        let fa = se3::exp(&Twist {
            w: Vec3::new(0.0, 40f64.to_radians(), 0.0),
            v: Vec3::ZERO,
        })
        .r;
        let ax = Vec3::new(fa[0][0], fa[1][0], fa[2][0]);
        let rel = se3::exp(&Twist {
            w: ax * 25f64.to_radians(),
            v: Vec3::ZERO,
        })
        .r;
        let patient = se3::patient_axis_angles(&rel);
        assert!(patient[2].abs() > 5.0, "{patient:?}");
        let own = joint_angles(&fa, &rel);
        assert!((own[0] - 25.0).abs() < 1e-9 && own[1].abs() < 1e-9 && own[2].abs() < 1e-9);
    }

    #[test]
    fn the_sacral_plate_is_its_top() {
        for tilt in [35.0, 50.0] {
            // The S1 body: a cylinder whose top face is the plate, tilted
            // forward by `tilt`, the rest of the sacrum below and behind.
            let r = about_x(tilt);
            let rt = se3::transpose(&r);
            let pts = shape(50, 2.0, |p| {
                let q = se3::mat_vec(&rt, p);
                let body = q.x * q.x + q.y * q.y <= 20.0 * 20.0 && (-25.0..=0.0).contains(&q.z);
                let below = q.x.abs() <= 45.0
                    && (-90.0..=-25.0).contains(&q.z)
                    && (-15.0..=15.0).contains(&q.y);
                body || below
            });
            let f = sacrum("sacrum", &pts, 2.0).expect("a plate");
            let slope = sagittal_deg(f.superior.unwrap());
            assert!((slope - tilt).abs() < 3.0, "slope {slope:.2}, want {tilt}");
        }
    }
}
