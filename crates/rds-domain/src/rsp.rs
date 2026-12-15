//! Relative stopping power (RSP) from either kind of CT, and the values of
//! an image inside a structure in the image's own unit.
//!
//! A proton CT measures RSP: its files say so in their Rescale Type
//! (`RSP`) and keep it to a thousandth (Rescale Slope 0.001), and the
//! volume holds the stored integers with that map ([`Volume::rescale`],
//! `docs/architecture.md`, *Geometry conventions*). An x-ray CT measures
//! Hounsfield units, which a table turns into RSP - [`Hlut`], the same
//! table the posture model's WEPL and the synthetic CT's WET read
//! (`posture::measure`, `sct::eval`): a generic curve unless the
//! department's own is given, so an RSP read off an x-ray CT is only as
//! good as that table, which is exactly what [`difference`] shows.
//!
//! [`difference`]: the RSP of one image minus the RSP of another of the
//! same patient, on the first's grid, as a volume of its own (stored to
//! [`RSP_STEP`], Rescale Slope 0.001, written as a derived series of the
//! first it reads back in RSP), and its mean, mean absolute and 95th
//! percentile over the voxels both images see. The second is sampled
//! trilinearly at each voxel centre of the first through a transform the
//! caller holds (a registration, or the identity of one frame of
//! reference); the sums are sequential, in voxel order.
//!
//! [`values_in`]: the minimum, mean and maximum of an image inside a mask,
//! through its Rescale - what *Structure details* shows, and for a proton
//! CT the mean RSP of each structure.

use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::registration::Transform3;
use crate::sct::eval::Hlut;
use crate::volume::{Rescale, Volume};

/// The step a difference volume is stored to: one thousandth, a proton
/// CT's own.
pub const RSP_STEP: f64 = 0.001;

/// Whether a series' unit (`SeriesInfo::unit`) is RSP.
pub fn is_rsp(unit: &str) -> bool {
    unit.trim().eq_ignore_ascii_case("RSP")
}

/// How a volume's values become RSP.
#[derive(Clone, Copy, Debug)]
pub enum RspOf<'a> {
    /// They are RSP (a proton CT).
    Values,
    /// They are HU, through this table (an x-ray CT).
    Table(&'a Hlut),
}

impl<'a> RspOf<'a> {
    /// For a series of this unit: RSP as it is, HU through `hlut`; `None`
    /// for any other unit (an MR's numbers, a PET's SUV).
    pub fn of(unit: &str, hlut: &'a Hlut) -> Option<RspOf<'a>> {
        if is_rsp(unit) {
            Some(RspOf::Values)
        } else if unit.trim().eq_ignore_ascii_case("HU") {
            Some(RspOf::Table(hlut))
        } else {
            None
        }
    }

    /// The RSP of one value.
    pub fn rsp(self, value: f64) -> f64 {
        match self {
            RspOf::Values => value,
            RspOf::Table(h) => h.rsp(value),
        }
    }
}

/// One image's RSP minus another's ([`difference`]).
pub struct RspDifference {
    /// On the first image's grid, stored to [`RSP_STEP`] (its Rescale says
    /// so); 0 where the second does not reach.
    pub volume: Volume,
    /// Voxels both images see.
    pub covered: usize,
    /// Over those: the mean difference, the mean absolute difference and
    /// the 95th percentile of the absolute difference, RSP.
    pub mean: f64,
    pub mean_abs: f64,
    pub p95_abs: f64,
}

impl RspDifference {
    /// `RSP difference over 12345 voxels: mean +0.012, mean |d| 0.034, p95
    /// |d| 0.090`.
    pub fn line(&self) -> String {
        format!(
            "RSP difference over {} voxels: mean {:+.3}, mean |d| {:.3}, p95 |d| {:.3}",
            self.covered, self.mean, self.mean_abs, self.p95_abs
        )
    }
}

/// The RSP of `a` (unit `a_unit`) minus that of `b` (unit `b_unit`), on
/// `a`'s grid; `to_b` takes `a`'s patient coordinates to `b`'s (`None`: one
/// frame of reference). Each image is read through [`RspOf::of`] with
/// `hlut` for the one in HU: a proton CT against an x-ray CT's table is the
/// common case, two proton CTs or two x-ray CTs work the same way.
pub fn difference(
    a: &Volume,
    a_unit: &str,
    b: &Volume,
    b_unit: &str,
    to_b: Option<&Transform3>,
    hlut: &Hlut,
) -> Result<RspDifference> {
    let (Some(ra), Some(rb)) = (RspOf::of(a_unit, hlut), RspOf::of(b_unit, hlut)) else {
        bail!("an RSP difference takes two CTs, in RSP or in HU (not '{a_unit}' and '{b_unit}')");
    };
    if a.is_empty() || b.is_empty() {
        bail!("both images need voxels");
    }
    let grid = a.grid();
    let [nx, ny, _] = a.dims;
    // Per voxel, in parallel: the difference, or nothing outside `b`.
    let d: Vec<Option<f64>> = (0..a.data.len())
        .into_par_iter()
        .map(|n| {
            let (i, j, k) = (n % nx, (n / nx) % ny, n / (nx * ny));
            let p = grid.voxel_to_patient(i as f64, j as f64, k as f64);
            let q = to_b.map_or(p, |t| t.map(p));
            let raw_b = crate::posture::apply::sample(b, q)?;
            let va = ra.rsp(a.rescale.value(f64::from(a.data[n])));
            let vb = rb.rsp(b.rescale.value(f64::from(raw_b)));
            Some(va - vb)
        })
        .collect();
    // The sums in voxel order: the same numbers on any thread count.
    let (mut sum, mut sum_abs) = (0.0f64, 0.0f64);
    let mut abs: Vec<f64> = Vec::new();
    for v in d.iter().flatten() {
        sum += v;
        sum_abs += v.abs();
        abs.push(v.abs());
    }
    let covered = abs.len();
    abs.sort_by(f64::total_cmp);
    let p95_abs = if covered == 0 {
        f64::NAN
    } else {
        abs[((covered as f64 * 0.95).ceil() as usize).clamp(1, covered) - 1]
    };
    let rescale = Rescale {
        slope: RSP_STEP,
        intercept: 0.0,
    };
    let data: Vec<i16> = d
        .iter()
        .map(|v| {
            v.map_or(0, |x| {
                rescale.raw(x).round().clamp(-32768.0, 32767.0) as i16
            })
        })
        .collect();
    let (lo, hi) = data
        .iter()
        .fold((i16::MAX, i16::MIN), |(l, h), &x| (l.min(x), h.max(x)));
    let volume = Volume {
        data,
        rescale,
        dims: a.dims,
        spacing: a.spacing,
        origin: a.origin,
        row_dir: a.row_dir,
        col_dir: a.col_dir,
        normal: a.normal,
        frame_of_reference_uid: a.frame_of_reference_uid.clone(),
        min_value: lo,
        max_value: hi,
    };
    let n = covered.max(1) as f64;
    Ok(RspDifference {
        volume,
        covered,
        mean: if covered == 0 { f64::NAN } else { sum / n },
        mean_abs: if covered == 0 { f64::NAN } else { sum_abs / n },
        p95_abs,
    })
}

/// An image's values inside a mask ([`values_in`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValueStats {
    pub voxels: usize,
    pub min: f64,
    pub mean: f64,
    pub max: f64,
}

/// The voxels of `mask` (on `vol`'s grid, one byte a voxel) and the
/// minimum, mean and maximum of `vol` there in its own unit, through its
/// Rescale (exact: the mean of stored integers, mapped once). `None` when
/// the mask is not on `vol`'s grid or is empty.
pub fn values_in(mask: &[u8], vol: &Volume) -> Option<ValueStats> {
    if mask.len() != vol.data.len() {
        return None;
    }
    let (mut n, mut lo, mut hi, mut sum) = (0usize, i16::MAX, i16::MIN, 0i64);
    for (&m, &v) in mask.iter().zip(&vol.data) {
        if m != 0 {
            n += 1;
            lo = lo.min(v);
            hi = hi.max(v);
            sum += i64::from(v);
        }
    }
    if n == 0 {
        return None;
    }
    let r = vol.rescale;
    // A negative slope would turn the order over; the loader makes none,
    // but a map is a map.
    let (a, b) = (r.value(f64::from(lo)), r.value(f64::from(hi)));
    Some(ValueStats {
        voxels: n,
        min: a.min(b),
        mean: r.value(sum as f64 / n as f64),
        max: a.max(b),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Vec3;

    fn vol(data: Vec<i16>, rescale: Rescale) -> Volume {
        let (lo, hi) = (*data.iter().min().unwrap(), *data.iter().max().unwrap());
        Volume {
            data,
            rescale,
            dims: [4, 3, 2],
            spacing: [2.0, 2.0, 3.0],
            origin: Vec3::new(-3.0, -2.0, 0.0),
            row_dir: Vec3::new(1.0, 0.0, 0.0),
            col_dir: Vec3::new(0.0, 1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            frame_of_reference_uid: "1.2.3".into(),
            min_value: lo,
            max_value: hi,
        }
    }

    const PCT: Rescale = Rescale {
        slope: 0.001,
        intercept: 0.0,
    };

    #[test]
    fn a_proton_ct_against_an_x_ray_ct_s_table() {
        // RSP 1.000 + n/1000 against water (0 HU, RSP 1 on the table).
        let a = vol((0..24).map(|n| 1000 + n as i16).collect(), PCT);
        let b = vol(vec![0; 24], Rescale::IDENTITY);
        let h = Hlut::default();
        let d = difference(&a, "RSP", &b, "HU", None, &h).unwrap();
        assert_eq!(d.covered, 24);
        assert_eq!(d.volume.rescale, PCT);
        let want: Vec<i16> = (0..24).collect();
        assert_eq!(d.volume.data, want);
        assert!((d.mean - 0.0115).abs() < 1e-9, "{}", d.mean);
        assert!((d.mean_abs - 0.0115).abs() < 1e-9);
        assert!((d.p95_abs - 0.022).abs() < 1e-9, "{}", d.p95_abs);
        assert!(d.line().contains("24 voxels"), "{}", d.line());
        // Read 3 mm along x, the second image covers half of the first.
        let t = Transform3::rigid_only(crate::registration::RigidTransform::new(
            [0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
            Vec3::ZERO,
        ));
        let d = difference(&a, "RSP", &b, "HU", Some(&t), &h).unwrap();
        assert_eq!(d.covered, 12);
        // An MR has no RSP.
        assert!(difference(&a, "RSP", &b, "", None, &h).is_err());
        assert!(RspOf::of("rsp", &h).is_some() && RspOf::of("US", &h).is_none());
    }

    #[test]
    fn values_inside_a_mask_go_through_the_rescale() {
        let a = vol((0..24).map(|n| 1000 + 10 * n as i16).collect(), PCT);
        let mut mask = vec![0u8; 24];
        for m in mask.iter_mut().skip(4).take(3) {
            *m = 1;
        }
        let s = values_in(&mask, &a).unwrap();
        assert_eq!(s.voxels, 3);
        assert!((s.min - 1.04).abs() < 1e-12 && (s.max - 1.06).abs() < 1e-12);
        assert!((s.mean - 1.05).abs() < 1e-12, "{}", s.mean);
        assert!(values_in(&[0u8; 24], &a).is_none());
        assert!(values_in(&[1u8; 3], &a).is_none());
        // Whole HU stay as they were.
        let b = vol((0..24).map(|n| n as i16 - 12).collect(), Rescale::IDENTITY);
        let s = values_in(&[1u8; 24], &b).unwrap();
        assert_eq!((s.min, s.mean, s.max), (-12.0, -0.5, 11.0));
    }
}
