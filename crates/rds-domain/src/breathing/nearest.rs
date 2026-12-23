//! The nearest of a set of points: a k-d tree over positions, for the
//! correspondences of the surface fit ([`super::fit`]) and the surface
//! distances of the comparison ([`super::eval`]).

use rayon::prelude::*;

use crate::geometry::Vec3;

/// Points of a leaf, searched one after another.
const LEAF: usize = 12;

/// A balanced k-d tree. The node over `lo..hi` splits at the middle of the
/// range along its axis; ranges of at most [`LEAF`] points are leaves.
pub struct PointTree {
    points: Vec<[f64; 3]>,
    /// Where each stored point stood in the input.
    index: Vec<u32>,
    /// Split axis of the node whose middle is at this position.
    axis: Vec<u8>,
}

impl PointTree {
    pub fn new(points: &[Vec3]) -> PointTree {
        let mut items: Vec<([f64; 3], u32)> = points
            .iter()
            .enumerate()
            .map(|(i, p)| ([p.x, p.y, p.z], i as u32))
            .collect();
        let mut axis = vec![0u8; items.len()];
        split(&mut items, &mut axis);
        PointTree {
            points: items.iter().map(|i| i.0).collect(),
            index: items.iter().map(|i| i.1).collect(),
            axis,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// The nearest point's place in the input and its distance; `None` for
    /// an empty tree.
    pub fn nearest(&self, p: Vec3) -> Option<(usize, f64)> {
        if self.is_empty() {
            return None;
        }
        let q = [p.x, p.y, p.z];
        let mut best = (f64::INFINITY, u32::MAX);
        self.search(&q, 0, self.points.len(), &mut best);
        Some((best.1 as usize, best.0.sqrt()))
    }

    /// [`PointTree::nearest`] of many points, in their order.
    pub fn nearest_all(&self, points: &[Vec3]) -> Vec<(u32, f64)> {
        points
            .par_iter()
            .map(|&p| self.nearest(p).map_or((0, 0.0), |(i, d)| (i as u32, d)))
            .collect()
    }

    fn try_point(&self, q: &[f64; 3], at: usize, best: &mut (f64, u32)) {
        let p = &self.points[at];
        let d = (0..3).map(|a| (p[a] - q[a]) * (p[a] - q[a])).sum::<f64>();
        // Of points equally far the first of the input, whatever the tree.
        if d < best.0 || (d == best.0 && self.index[at] < best.1) {
            *best = (d, self.index[at]);
        }
    }

    fn search(&self, q: &[f64; 3], lo: usize, hi: usize, best: &mut (f64, u32)) {
        if hi - lo <= LEAF {
            for at in lo..hi {
                self.try_point(q, at, best);
            }
            return;
        }
        let mid = lo + (hi - lo) / 2;
        self.try_point(q, mid, best);
        let a = self.axis[mid] as usize;
        let off = q[a] - self.points[mid][a];
        let (near, far) = if off < 0.0 {
            ((lo, mid), (mid + 1, hi))
        } else {
            ((mid + 1, hi), (lo, mid))
        };
        self.search(q, near.0, near.1, best);
        if off * off <= best.0 {
            self.search(q, far.0, far.1, best);
        }
    }
}

fn split(items: &mut [([f64; 3], u32)], axis: &mut [u8]) {
    let n = items.len();
    if n <= LEAF {
        return;
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for (p, _) in items.iter() {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    let a = (1..3).fold(0, |b, a| if hi[a] - lo[a] > hi[b] - lo[b] { a } else { b });
    let mid = n / 2;
    items.select_nth_unstable_by(mid, |x, y| x.0[a].total_cmp(&y.0[a]).then(x.1.cmp(&y.1)));
    axis[mid] = a as u8;
    let (left, right) = items.split_at_mut(mid);
    let (left_axis, right_axis) = axis.split_at_mut(mid);
    rayon::join(
        || split(left, left_axis),
        || split(&mut right[1..], &mut right_axis[1..]),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_what_looking_at_every_point_finds() {
        // A cheap generator; a third of the points twice, for the ties.
        let mut s = 1u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 40) as f64 / (1u64 << 24) as f64
        };
        let mut pts: Vec<Vec3> = (0..700)
            .map(|_| Vec3::new(next() * 100.0, next() * 20.0, next() * 300.0))
            .collect();
        pts.extend_from_within(..200);
        let tree = PointTree::new(&pts);
        for _ in 0..300 {
            let q = Vec3::new(next() * 140.0 - 20.0, next() * 30.0, next() * 300.0);
            let (mut best, mut d) = (0, f64::INFINITY);
            for (i, p) in pts.iter().enumerate() {
                let e = (*p - q).length();
                if e < d {
                    (best, d) = (i, e);
                }
            }
            let (i, e) = tree.nearest(q).unwrap();
            assert_eq!(i, best);
            assert!((e - d).abs() < 1e-9);
        }
        assert!(PointTree::new(&[]).nearest(Vec3::ZERO).is_none());
    }
}
