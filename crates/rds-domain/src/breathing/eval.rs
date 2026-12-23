//! A predicted phase beside the one a scanner acquired.
//!
//! Every number is given twice, for the prediction and for *no motion at
//! all* (the starting CT as it stands): a prediction is worth something
//! only where it beats that.
//!
//! * **Lobes**: the surface distance between the lobes moved by the
//!   prediction and the lobes segmented on the acquired phase.
//! * **Image**: mean absolute difference and normalised cross-correlation
//!   over the lungs of the acquired phase.
//! * **Points**: how far a structure's centroid (a tumour, a marker) lands
//!   from where it is in the acquired phase.
//! * **Field**: the predicted displacement against that of a deformable
//!   registration of the acquired phase, over the lungs of the CT.

use rayon::prelude::*;

use super::fit::{Apart, Lobes};
use crate::geometry::Vec3;
use crate::par::ordered_fold;
use crate::registration::dvf::VectorField;
use crate::registration::Transform3;
use crate::volume::Volume;

/// A measure of the prediction and of no motion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pair<T> {
    pub predicted: T,
    pub still: T,
}

/// Mean absolute difference (HU) and correlation over a mask.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Likeness {
    pub mae: f64,
    pub ncc: f64,
}

/// `a` against `b` where `mask` is set; all three on one grid.
pub fn likeness(a: &Volume, b: &Volume, mask: &[u8]) -> Likeness {
    let at: Vec<u32> = (0..mask.len() as u32)
        .filter(|&i| mask[i as usize] != 0)
        .collect();
    if at.is_empty() {
        return Likeness {
            mae: f64::NAN,
            ncc: f64::NAN,
        };
    }
    let s = ordered_fold(
        &at,
        |piece, _| {
            piece.iter().fold([0f64; 6], |mut s, &i| {
                let (x, y) = (a.data[i as usize] as f64, b.data[i as usize] as f64);
                for (s, v) in s.iter_mut().zip([(x - y).abs(), x, y, x * x, y * y, x * y]) {
                    *s += v;
                }
                s
            })
        },
        |mut a, b| {
            for (a, b) in a.iter_mut().zip(b) {
                *a += b;
            }
            a
        },
        [0f64; 6],
    );
    let n = at.len() as f64;
    let (mx, my) = (s[1] / n, s[2] / n);
    let (vx, vy) = (s[3] / n - mx * mx, s[4] / n - my * my);
    Likeness {
        mae: s[0] / n,
        ncc: (s[5] / n - mx * my) / (vx * vy).sqrt().max(1e-12),
    }
}

/// Distances of vectors: median and 95th percentile, mm.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spread {
    pub median: f64,
    pub p95: f64,
}

impl Spread {
    pub fn of(mut v: Vec<f64>) -> Spread {
        if v.is_empty() {
            return Spread {
                median: f64::NAN,
                p95: f64::NAN,
            };
        }
        v.sort_by(f64::total_cmp);
        Spread {
            median: v[v.len() / 2],
            p95: v[(v.len() - 1) * 95 / 100],
        }
    }
}

/// The predicted displacement of the CT's lungs against a registration's.
pub fn field_error(push: &VectorField, truth: &Transform3, lobes: &Lobes) -> Pair<Spread> {
    let g = &lobes.grid;
    let [nx, ny, _] = g.dims;
    // Every fourth voxel in the plane: 100,000 or so.
    let points: Vec<Vec3> = (0..lobes.labels.len())
        .filter(|&v| lobes.labels[v] != 0 && v % nx % 4 == 0 && v / nx % ny % 4 == 0)
        .map(|v| {
            g.voxel_to_patient(
                (v % nx) as f64,
                (v / nx % ny) as f64,
                (v / (nx * ny)) as f64,
            )
        })
        .collect();
    let of = |d: &(dyn Fn(Vec3) -> Vec3 + Sync)| {
        Spread::of(
            points
                .par_iter()
                .map(|&p| (d(p) - truth.displacement(p)).length())
                .collect(),
        )
    };
    Pair {
        predicted: of(&|p| push.sample_patient(p)),
        still: of(&|_| Vec3::ZERO),
    }
}

/// The lobes' surfaces, all five together, against another scan's.
pub fn lobe_distance(a: &Lobes, b: &Lobes) -> Apart {
    Apart::between(&a.surfaces().concat(), &b.surfaces().concat())
}

/// Largest distance between any two places of a track, mm: a motion's
/// peak-to-peak extent.
pub fn peak_to_peak(track: &[Vec3]) -> f64 {
    let mut most = 0f64;
    for (i, &a) in track.iter().enumerate() {
        for &b in &track[i + 1..] {
            most = most.max((a - b).length());
        }
    }
    most
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn likeness_of_known_images() {
        let v = |data: Vec<i16>| Volume {
            dims: [data.len(), 1, 1],
            data,
            ..Volume::empty()
        };
        let a = v(vec![0, 10, 20, 30, 500]);
        let b = v(vec![5, 15, 25, 35, -500]);
        let mask = [1, 1, 1, 1, 0];
        let l = likeness(&a, &b, &mask);
        assert!((l.mae - 5.0).abs() < 1e-12 && (l.ncc - 1.0).abs() < 1e-12);
        assert!(likeness(&a, &b, &[0; 5]).mae.is_nan());
    }

    #[test]
    fn a_track_and_its_extent() {
        let t = [0.0, 3.0, -4.0, 1.0].map(|z| Vec3::new(1.0, 0.0, z));
        assert_eq!(peak_to_peak(&t), 7.0);
        let s = Spread::of(vec![3.0, 1.0, 2.0]);
        assert_eq!(s.median, 2.0);
    }
}
