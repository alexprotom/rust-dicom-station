//! The few `scipy.ndimage` operations FennecLens runs, with scipy's own
//! conventions, on C-order boolean grids (`dims = [d0, d1, d2]`, the last
//! fastest):
//!
//! * the default structure of every call is the cross (face neighbours:
//!   six in 3-D, four in 2-D), `generate_binary_structure(rank, 1)`;
//! * `label` numbers components in raster order, and the largest one is
//!   `np.argmax` of the sizes, the first on a tie;
//! * `binary_erosion` and `binary_dilation` treat the outside as unset
//!   (`border_value=0`): erosion clears every voxel on the grid's border,
//!   so `binary_closing` (a dilation, then an erosion) clears it too;
//! * `binary_fill_holes` sets every unset voxel the outside cannot reach
//!   through unset face neighbours.

use crate::autoseg::post::components;

/// The largest six-connected component of `mask` (the first in raster
/// order on a tie); `None` when nothing is set.
pub fn largest_component(mask: &[bool], dims: [usize; 3]) -> Option<Vec<bool>> {
    let (id, sizes) = components(mask, dims);
    if sizes.len() <= 1 {
        return None;
    }
    let mut best = 1;
    for c in 2..sizes.len() {
        if sizes[c] > sizes[best] {
            best = c;
        }
    }
    Some(id.iter().map(|&c| c as usize == best).collect())
}

/// The face neighbours of voxel `v` inside the grid, and whether it has
/// all six (a voxel on the border has fewer).
fn neighbours(v: usize, dims: [usize; 3]) -> ([usize; 6], usize) {
    let [d0, d1, d2] = dims;
    let (a, b, c) = (v / (d1 * d2), (v / d2) % d1, v % d2);
    let mut out = [0usize; 6];
    let mut n = 0;
    if a > 0 {
        out[n] = v - d1 * d2;
        n += 1;
    }
    if a + 1 < d0 {
        out[n] = v + d1 * d2;
        n += 1;
    }
    if b > 0 {
        out[n] = v - d2;
        n += 1;
    }
    if b + 1 < d1 {
        out[n] = v + d2;
        n += 1;
    }
    if c > 0 {
        out[n] = v - 1;
        n += 1;
    }
    if c + 1 < d2 {
        out[n] = v + 1;
        n += 1;
    }
    (out, n)
}

/// `binary_dilation` with the cross, one iteration.
pub fn dilate(mask: &[bool], dims: [usize; 3]) -> Vec<bool> {
    use rayon::prelude::*;
    (0..mask.len())
        .into_par_iter()
        .map(|v| {
            mask[v] || {
                let (nb, n) = neighbours(v, dims);
                nb[..n].iter().any(|&w| mask[w])
            }
        })
        .collect()
}

/// `binary_erosion` with the cross, one iteration, the outside unset.
pub fn erode(mask: &[bool], dims: [usize; 3]) -> Vec<bool> {
    use rayon::prelude::*;
    (0..mask.len())
        .into_par_iter()
        .map(|v| {
            mask[v] && {
                let (nb, n) = neighbours(v, dims);
                n == 6 && nb.iter().all(|&w| mask[w])
            }
        })
        .collect()
}

/// `binary_closing` with the cross, one iteration.
pub fn close(mask: &[bool], dims: [usize; 3]) -> Vec<bool> {
    erode(&dilate(mask, dims), dims)
}

/// `binary_fill_holes` of a 3-D mask. The outside is walked breadth
/// first from every unset border voxel at once, so the queue holds a front,
/// not the whole of the air around a body.
pub fn fill_holes(mask: &mut [bool], dims: [usize; 3]) {
    let [d0, d1, d2] = dims;
    let mut outside = vec![false; mask.len()];
    let mut queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    for v in 0..mask.len() {
        let (a, b, c) = (v / (d1 * d2), (v / d2) % d1, v % d2);
        let border = a == 0 || b == 0 || c == 0 || a + 1 == d0 || b + 1 == d1 || c + 1 == d2;
        if border && !mask[v] {
            outside[v] = true;
            queue.push_back(v);
        }
    }
    while let Some(u) = queue.pop_front() {
        let (nb, n) = neighbours(u, dims);
        for &w in &nb[..n] {
            if !mask[w] && !outside[w] {
                outside[w] = true;
                queue.push_back(w);
            }
        }
    }
    for (m, o) in mask.iter_mut().zip(&outside) {
        *m = !o;
    }
}

/// `binary_fill_holes` of every 2-D section `m[:, :, k]` of a 3-D mask (the
/// sections across its last axis, each with the 2-D cross).
pub fn fill_holes_sections(mask: &mut [bool], dims: [usize; 3]) {
    let [d0, d1, d2] = dims;
    let mut outside = vec![false; d0 * d1];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for k in 0..d2 {
        let at = |a: usize, b: usize| (a * d1 + b) * d2 + k;
        outside.fill(false);
        for a in 0..d0 {
            for b in 0..d1 {
                let border = a == 0 || b == 0 || a + 1 == d0 || b + 1 == d1;
                if !border || mask[at(a, b)] || outside[a * d1 + b] {
                    continue;
                }
                outside[a * d1 + b] = true;
                stack.push((a, b));
                while let Some((x, y)) = stack.pop() {
                    let mut visit = |x: usize, y: usize| {
                        if !mask[at(x, y)] && !outside[x * d1 + y] {
                            outside[x * d1 + y] = true;
                            stack.push((x, y));
                        }
                    };
                    if x > 0 {
                        visit(x - 1, y);
                    }
                    if x + 1 < d0 {
                        visit(x + 1, y);
                    }
                    if y > 0 {
                        visit(x, y - 1);
                    }
                    if y + 1 < d1 {
                        visit(x, y + 1);
                    }
                }
            }
        }
        for a in 0..d0 {
            for b in 0..d1 {
                mask[at(a, b)] = !outside[a * d1 + b];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(dims: [usize; 3], set: &[[usize; 3]]) -> Vec<bool> {
        let mut m = vec![false; dims.iter().product()];
        for p in set {
            m[(p[0] * dims[1] + p[1]) * dims[2] + p[2]] = true;
        }
        m
    }

    #[test]
    fn erosion_clears_the_border_and_closing_with_it() {
        let dims = [3, 3, 3];
        let full = vec![true; 27];
        let e = erode(&full, dims);
        assert_eq!(
            e.iter().filter(|&&b| b).count(),
            1,
            "only the centre survives"
        );
        assert!(e[13]);
        // A closing of a full grid is its erosion: the border goes.
        assert_eq!(close(&full, dims), e);
        let one = grid(dims, &[[1, 1, 1]]);
        assert_eq!(dilate(&one, dims).iter().filter(|&&b| b).count(), 7);
    }

    #[test]
    fn holes_are_what_the_outside_cannot_reach() {
        // A 5^3 shell with a hollow centre: the centre is a hole.
        let dims = [5, 5, 5];
        let mut set = Vec::new();
        for a in 1..4 {
            for b in 1..4 {
                for c in 1..4 {
                    if [a, b, c] != [2, 2, 2] {
                        set.push([a, b, c]);
                    }
                }
            }
        }
        let mut m = grid(dims, &set);
        fill_holes(&mut m, dims);
        assert!(m[(2 * 5 + 2) * 5 + 2]);
        assert_eq!(m.iter().filter(|&&b| b).count(), 27);
        // The sections of that shell: the middle section's ring encloses a
        // hole; the end sections are solid squares already.
        let mut s = grid(dims, &set);
        fill_holes_sections(&mut s, dims);
        assert!(s[(2 * 5 + 2) * 5 + 2]);
        // The largest component of two blobs, the first on a tie.
        let two = grid(dims, &[[0, 0, 0], [4, 4, 4]]);
        let l = largest_component(&two, dims).unwrap();
        assert!(l[0] && !l[124]);
    }
}
