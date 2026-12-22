//! The label post-processing TotalSegmentator applies to some tasks
//! (`totalsegmentator/postprocessing.py`): on the scan's own grid after an
//! exact export, as its streaming release runs them, or on the model grid
//! before the nearest map back, as TotalSegmentator up to 2.18 did.
//!
//! * `body`: the trunk keeps its largest connected piece, and pieces of the
//!   extremities smaller than 50 cm³ are dropped.
//! * `vertebrae_pp`: the vertebral-body model labels each body by level; where
//!   two different levels touch, the labelling leaked, so the bodies are
//!   split into connected pieces again and numbered anatomically from the
//!   bottom up (from the top down on a head scan that shows C1 but not L5).
//!   Each label is then grown by 3 mm into the background, undoing the
//!   erosion the training labels were made with.
//!
//! * `vertebrae_pp_refined` ([`refine_vertebrae`]): those labels grown by
//!   2 mm more on the scan's own grid and cut to the vertebral bodies the
//!   `vertebrae_body` model finds (`refine_vertebrae_pp_with_body_mask`).
//! * `--remove_small_blobs` ([`remove_small_blobs`]): pieces of any class
//!   no larger than a volume (200 mm³ unless told) are removed
//!   (`remove_small_blobs_multilabel` over every class).
//! * The `body` task's derived masks ([`skin`]): the skin, a shell of the
//!   body three voxels deep within -200..250 HU (`extract_skin`).
//!
//! Connectivity is scipy's `ndimage.label` default, the six face
//! neighbours, and components are numbered in raster order as scipy numbers
//! them, so ties resolve the way upstream's do. The functions take any grid
//! in C order (`dims[2]` fastest); `tests/data/totalseg-ops.json` holds
//! upstream's own functions' answers on small grids, which the tests below
//! are held to voxel for voxel.

/// Six-connected components of `mask` on a C-order grid of `dims`.
/// Returns the component id per voxel (0 = background, ids from 1 in raster
/// order) and the voxel count per id (index 0 unused).
pub fn components(mask: &[bool], dims: [usize; 3]) -> (Vec<u32>, Vec<u64>) {
    let [d0, d1, d2] = dims;
    let n = d0 * d1 * d2;
    debug_assert_eq!(mask.len(), n);
    let mut id = vec![0u32; n];
    let mut sizes = vec![0u64];
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..n {
        if !mask[start] || id[start] != 0 {
            continue;
        }
        let c = sizes.len() as u32;
        sizes.push(0);
        id[start] = c;
        stack.push(start);
        while let Some(v) = stack.pop() {
            sizes[c as usize] += 1;
            let a = v / (d1 * d2);
            let b = (v / d2) % d1;
            let e = v % d2;
            let mut visit = |w: usize| {
                if mask[w] && id[w] == 0 {
                    id[w] = c;
                    stack.push(w);
                }
            };
            if a > 0 {
                visit(v - d1 * d2);
            }
            if a + 1 < d0 {
                visit(v + d1 * d2);
            }
            if b > 0 {
                visit(v - d2);
            }
            if b + 1 < d1 {
                visit(v + d2);
            }
            if e > 0 {
                visit(v - 1);
            }
            if e + 1 < d2 {
                visit(v + 1);
            }
        }
    }
    (id, sizes)
}

/// Keep only the largest connected piece of `label` (the first of equal
/// size, as `np.argmax` picks).
pub fn keep_largest(data: &mut [u8], dims: [usize; 3], label: u8) {
    let mask: Vec<bool> = data.iter().map(|&l| l == label).collect();
    let (id, sizes) = components(&mask, dims);
    if sizes.len() <= 1 {
        return;
    }
    let mut best = 1;
    for c in 2..sizes.len() {
        if sizes[c] > sizes[best] {
            best = c;
        }
    }
    for (l, &c) in data.iter_mut().zip(&id) {
        if c != 0 && c as usize != best {
            *l = 0;
        }
    }
}

/// Drop the connected pieces of `label` with `min_voxels` voxels or fewer
/// (upstream's interval test is `count <= lower`).
pub fn remove_small(data: &mut [u8], dims: [usize; 3], label: u8, min_voxels: f64) {
    let mask: Vec<bool> = data.iter().map(|&l| l == label).collect();
    let (id, sizes) = components(&mask, dims);
    for (l, &c) in data.iter_mut().zip(&id) {
        if c != 0 && sizes[c as usize] as f64 <= min_voxels {
            *l = 0;
        }
    }
}

/// The `body` task's post-processing. `spacing` is the model grid's, in
/// mm; `classes` the task's class table.
pub fn body(data: &mut [u8], dims: [usize; 3], spacing: [f64; 3], classes: &[&str]) {
    let label = |name: &str| classes.iter().position(|c| *c == name).map(|i| i as u8 + 1);
    if let Some(trunk) = label("body_trunc") {
        keep_largest(data, dims, trunk);
    }
    if let Some(ext) = label("body_extremities") {
        let voxel_mm3 = spacing[0] * spacing[1] * spacing[2];
        remove_small(data, dims, ext, 50_000.0 / voxel_mm3);
    }
}

/// The volume of one voxel in mm³ as numpy computes it from a NIfTI
/// header's zooms: each spacing as a `float32`, multiplied in `float32`.
pub fn voxel_mm3_f32(spacing: [f64; 3]) -> f64 {
    let [a, b, c] = spacing.map(|s| s as f32);
    f64::from(a * b * c)
}

/// Six-connected pieces of equal non-zero label: `ndimage.label` run on
/// each class's mask in turn, in one walk. Returns the piece per voxel
/// (0 = background) and the voxel count per piece (index 0 unused).
pub fn label_components(data: &[u8], dims: [usize; 3]) -> (Vec<u32>, Vec<u64>) {
    let [d0, d1, d2] = dims;
    let n = d0 * d1 * d2;
    debug_assert_eq!(data.len(), n);
    let mut id = vec![0u32; n];
    let mut sizes = vec![0u64];
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..n {
        let l = data[start];
        if l == 0 || id[start] != 0 {
            continue;
        }
        let c = sizes.len() as u32;
        sizes.push(0);
        id[start] = c;
        stack.push(start);
        while let Some(v) = stack.pop() {
            sizes[c as usize] += 1;
            let a = v / (d1 * d2);
            let b = (v / d2) % d1;
            let e = v % d2;
            let mut visit = |w: usize| {
                if data[w] == l && id[w] == 0 {
                    id[w] = c;
                    stack.push(w);
                }
            };
            if a > 0 {
                visit(v - d1 * d2);
            }
            if a + 1 < d0 {
                visit(v + d1 * d2);
            }
            if b > 0 {
                visit(v - d2);
            }
            if b + 1 < d1 {
                visit(v + d2);
            }
            if e > 0 {
                visit(v - 1);
            }
            if e + 1 < d2 {
                visit(v + 1);
            }
        }
    }
    (id, sizes)
}

/// TotalSegmentator's `--remove_small_blobs`: every six-connected piece of
/// any class with `max_voxels` voxels or fewer is removed (upstream's
/// `interval=[thr / voxel_volume, 1e10]`, whose test is `count <= lower`).
/// Returns how many voxels were cleared.
pub fn remove_small_blobs(data: &mut [u8], dims: [usize; 3], max_voxels: f64) -> u64 {
    let (id, sizes) = label_components(data, dims);
    let mut cleared = 0;
    for (l, &c) in data.iter_mut().zip(&id) {
        if c != 0 && sizes[c as usize] as f64 <= max_voxels {
            *l = 0;
            cleared += 1;
        }
    }
    cleared
}

/// One binary dilation with the six-neighbourhood (scipy's
/// `binary_dilation` with its default structure; nothing comes in from
/// outside the grid).
pub fn dilate6(mask: &[bool], dims: [usize; 3]) -> Vec<bool> {
    let [d0, d1, d2] = dims;
    let mut out = mask.to_vec();
    for v in 0..mask.len() {
        if mask[v] {
            continue;
        }
        let a = v / (d1 * d2);
        let b = (v / d2) % d1;
        let e = v % d2;
        out[v] = (a > 0 && mask[v - d1 * d2])
            || (a + 1 < d0 && mask[v + d1 * d2])
            || (b > 0 && mask[v - d2])
            || (b + 1 < d1 && mask[v + d2])
            || (e > 0 && mask[v - 1])
            || (e + 1 < d2 && mask[v + 1]);
    }
    out
}

/// `iterations` binary erosions with the six-neighbourhood (scipy's
/// `binary_erosion`, `border_value=0`: a voxel on the grid's edge has
/// background beyond it).
pub fn erode6(mask: &[bool], dims: [usize; 3], iterations: usize) -> Vec<bool> {
    let [d0, d1, d2] = dims;
    let mut cur = mask.to_vec();
    let mut next = cur.clone();
    for _ in 0..iterations {
        for v in 0..cur.len() {
            if !cur[v] {
                next[v] = false;
                continue;
            }
            let a = v / (d1 * d2);
            let b = (v / d2) % d1;
            let e = v % d2;
            next[v] = a > 0
                && cur[v - d1 * d2]
                && a + 1 < d0
                && cur[v + d1 * d2]
                && b > 0
                && cur[v - d2]
                && b + 1 < d1
                && cur[v + d2]
                && e > 0
                && cur[v - 1]
                && e + 1 < d2
                && cur[v + 1];
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// The skin of the `body` task (`extract_skin`): the body grown by one
/// voxel, less the same grown body eroded three times, kept where the image
/// is between -200 and 250 HU (exclusive), without the pieces of five
/// voxels or fewer. `value(v)` is voxel `v`'s value; `body` the union of
/// the task's two classes.
pub fn skin(value: impl Fn(usize) -> f64, body: &[bool], dims: [usize; 3]) -> Vec<bool> {
    let grown = dilate6(body, dims);
    let inner = erode6(&grown, dims, 3);
    let mut shell: Vec<u8> = grown
        .iter()
        .zip(&inner)
        .enumerate()
        .map(|(v, (&g, &i))| {
            let x = value(v);
            u8::from(g && !i && x > -200.0 && x < 250.0)
        })
        .collect();
    remove_small_blobs(&mut shell, dims, 5.0);
    shell.into_iter().map(|s| s != 0).collect()
}

/// `vertebrae_pp_refined` (`refine_vertebrae_pp_with_body_mask`): every
/// vertebra of `labels` (the `vertebrae_pp` task's, 1..=`classes`) grown by
/// `dilation_mm` into the background through upstream's ellipsoid, then
/// cleared wherever `body` (the `vertebrae_body` task's labels) is not its
/// class 1, the vertebral body.
///
/// The ellipsoid is not symmetric when the radius is not a whole number of
/// voxels (`np.ogrid[-r:r+1]` starts at `-r`), so the result depends on the
/// direction of the grid's axes: the caller hands the grid the way upstream
/// sees it (see [`las_flips`]).
pub fn refine_vertebrae(
    labels: &mut [u8],
    body: &[u8],
    dims: [usize; 3],
    spacing: [f64; 3],
    dilation_mm: f64,
    classes: usize,
) {
    let all: Vec<u8> = (1..=classes.min(255) as u8).collect();
    let grown = dilate_labels(labels, dims, spacing, dilation_mm, &all);
    for ((l, g), &b) in labels.iter_mut().zip(grown).zip(body) {
        *l = if b == 1 { g } else { 0 };
    }
}

/// Which axes of a scan's grid in C order (`[k, j, i]`: slices, rows,
/// columns) run against the NIfTI image TotalSegmentator reads a DICOM
/// series as: `dicom2nifti` with `reorient_nifti=True`, whose array axes
/// increase toward the patient's left, anterior and superior (LAS).
pub fn las_flips(volume: &crate::volume::Volume) -> [bool; 3] {
    use rds_core::geometry::Vec3;
    let (perm, flip) = volume.grid().axes_toward([
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ]);
    // flip_ijk[v]: volume axis v (0 = i, 1 = j, 2 = k) runs against its target.
    let mut flip_ijk = [false; 3];
    for a in 0..3 {
        flip_ijk[perm[a]] = flip[a];
    }
    [flip_ijk[2], flip_ijk[1], flip_ijk[0]]
}

/// `data` (C order, `dims`) with the axes `flips` names reversed; its own
/// inverse.
pub fn flip_axes<T: Copy>(data: &[T], dims: [usize; 3], flips: [bool; 3]) -> Vec<T> {
    if flips == [false; 3] {
        return data.to_vec();
    }
    let [d0, d1, d2] = dims;
    let mut out = Vec::with_capacity(data.len());
    for a in 0..d0 {
        let sa = if flips[0] { d0 - 1 - a } else { a };
        for b in 0..d1 {
            let sb = if flips[1] { d1 - 1 - b } else { b };
            let row = (sa * d1 + sb) * d2;
            if flips[2] {
                out.extend(data[row..row + d2].iter().rev());
            } else {
                out.extend_from_slice(&data[row..row + d2]);
            }
        }
    }
    out
}

/// True when two different non-zero labels share a face anywhere.
fn labels_touch(data: &[u8], dims: [usize; 3]) -> bool {
    let [_, d1, d2] = dims;
    let strides = [d1 * d2, d2, 1];
    for (axis, &st) in strides.iter().enumerate() {
        for v in 0..data.len() {
            let coord = match axis {
                0 => v / (d1 * d2),
                1 => (v / d2) % d1,
                _ => v % d2,
            };
            if coord + 1 >= dims[axis] {
                continue;
            }
            let (a, b) = (data[v], data[v + st]);
            if a != 0 && b != 0 && a != b {
                return true;
            }
        }
    }
    false
}

/// Grow every label of `labels` (in ascending order) by `radius_mm` into the
/// background, through an ellipsoid of that radius in millimetres. Labels
/// already placed are never overwritten, and each label grows from where it
/// stood before any growing (`dilate_vertebrae_labels`).
///
/// Upstream grows one label after the other, so a background voxel two
/// labels reach takes the one earlier in `labels`. That is computed here in
/// one walk over the grid rather than one per label: every labelled voxel
/// marks the voxels its ellipsoid covers with its label's rank, keeping the
/// smallest, and the background then takes the label of the rank it got.
fn dilate_labels(
    data: &[u8],
    dims: [usize; 3],
    spacing: [f64; 3],
    radius_mm: f64,
    labels: &[u8],
) -> Vec<u8> {
    let mut out = data.to_vec();
    if radius_mm <= 0.0 {
        return out;
    }
    // The structuring element exactly as numpy builds it:
    // `np.ogrid[-r:r+1]` per axis, kept where the sum of `(v * v) / (r * r)`
    // is at most 1 (that expression, so a voxel on the boundary rounds as
    // there), centred on index n // 2 as scipy centres it: an element of
    // even length reaches one voxel further toward lower indices.
    let radii: [f64; 3] = std::array::from_fn(|a| radius_mm / spacing[a]);
    let vals: [Vec<f64>; 3] = std::array::from_fn(|a| {
        let r = radii[a];
        let n = (2.0 * r + 1.0).ceil() as usize;
        (0..n).map(|e| -r + e as f64).collect()
    });
    let term = |v: f64, r: f64| (v * v) / (r * r);
    let mut offsets: Vec<[isize; 3]> = Vec::new();
    for (e0, v0) in vals[0].iter().enumerate() {
        for (e1, v1) in vals[1].iter().enumerate() {
            for (e2, v2) in vals[2].iter().enumerate() {
                let s = term(*v0, radii[0]) + term(*v1, radii[1]) + term(*v2, radii[2]);
                if s <= 1.0 {
                    offsets.push([
                        e0 as isize - (vals[0].len() / 2) as isize,
                        e1 as isize - (vals[1].len() / 2) as isize,
                        e2 as isize - (vals[2].len() / 2) as isize,
                    ]);
                }
            }
        }
    }
    let [d0, d1, d2] = dims;
    let idx = |a: usize, b: usize, c: usize| (a * d1 + b) * d2 + c;
    // A label's rank: its first place in `labels`; NONE for the rest.
    const NONE: u8 = u8::MAX;
    let mut rank = [NONE; 256];
    for (r, &l) in labels.iter().enumerate().rev() {
        rank[l as usize] = r.min(NONE as usize - 1) as u8;
    }
    let mut reach = vec![NONE; data.len()];
    for a in 0..d0 {
        for b in 0..d1 {
            for c in 0..d2 {
                let r = rank[data[idx(a, b, c)] as usize];
                if r == NONE {
                    continue;
                }
                for o in &offsets {
                    let (x, y, z) = (a as isize + o[0], b as isize + o[1], c as isize + o[2]);
                    if x < 0
                        || y < 0
                        || z < 0
                        || x >= d0 as isize
                        || y >= d1 as isize
                        || z >= d2 as isize
                    {
                        continue;
                    }
                    let v = &mut reach[idx(x as usize, y as usize, z as usize)];
                    *v = (*v).min(r);
                }
            }
        }
    }
    for (o, &r) in out.iter_mut().zip(&reach) {
        if *o == 0 && r != NONE {
            *o = labels[r as usize];
        }
    }
    out
}

/// The `vertebrae_pp` post-processing (`postprocess_vertebrae_pp`).
///
/// `s_axis` is the grid axis that runs head to foot, toward the head as its
/// index grows when `toward_head` (the model grid), the other way when not
/// (a scan whose slices run from the head down); `classes` the task's
/// table (`vertebrae_C1` .. `vertebrae_L5`).
pub fn vertebrae_pp(
    data: &mut [u8],
    dims: [usize; 3],
    spacing: [f64; 3],
    s_axis: usize,
    toward_head: bool,
    classes: &[&str],
) {
    const MIN_SIZE_MM3: f64 = 100.0;
    const DILATION_MM: f64 = 3.0;
    let all: Vec<u8> = (1..=classes.len() as u8).collect();
    if !labels_touch(data, dims) {
        let out = dilate_labels(data, dims, spacing, DILATION_MM, &all);
        data.copy_from_slice(&out);
        return;
    }
    let voxel_mm3 = spacing[0] * spacing[1] * spacing[2];
    let mask: Vec<bool> = data.iter().map(|&l| l != 0).collect();
    let (id, sizes) = components(&mask, dims);
    let keep: Vec<bool> = sizes
        .iter()
        .enumerate()
        .map(|(c, &n)| c != 0 && n as f64 * voxel_mm3 >= MIN_SIZE_MM3)
        .collect();
    let mut present = [false; 256];
    for (l, &c) in data.iter().zip(&id) {
        if c != 0 && keep[c as usize] && (*l as usize) <= classes.len() && *l != 0 {
            present[*l as usize] = true;
        }
    }
    let present: Vec<u8> = (1..=255u8).filter(|l| present[*l as usize]).collect();
    if present.is_empty() {
        data.fill(0);
        return;
    }
    let label_of = |name: &str| classes.iter().position(|c| *c == name).map(|i| i as u8 + 1);
    let c1 = label_of("vertebrae_C1").unwrap_or(1);
    let l5 = label_of("vertebrae_L5").unwrap_or(classes.len() as u8);
    let l5_in_image = present.contains(&l5);
    let from_top = !l5_in_image && present.contains(&c1);
    // Centre of every kept component along the head-foot axis.
    let [_, d1, d2] = dims;
    let mut sum = vec![0f64; sizes.len()];
    for (v, &c) in id.iter().enumerate() {
        if c != 0 && keep[c as usize] {
            let coord = match s_axis {
                0 => v / (d1 * d2),
                1 => (v / d2) % d1,
                _ => v % d2,
            };
            let coord = if toward_head {
                coord
            } else {
                dims[s_axis] - 1 - coord
            };
            sum[c as usize] += coord as f64;
        }
    }
    let mut centres: Vec<(usize, f64)> = (1..sizes.len())
        .filter(|c| keep[*c])
        .map(|c| (c, sum[c] / sizes[c] as f64))
        .collect();
    let labels: Vec<u8> = if from_top {
        // Stable, so equal centres keep component order as Python's does.
        centres.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        (c1..=classes.len() as u8).collect()
    } else {
        centres.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        let top = *present.last().expect("non-empty");
        (1..=top).rev().collect()
    };
    let mut assign = vec![0u8; sizes.len()];
    for ((c, _), l) in centres.iter().zip(labels) {
        assign[*c] = l;
    }
    let relabelled: Vec<u8> = id.iter().map(|&c| assign[c as usize]).collect();
    let out = dilate_labels(&relabelled, dims, spacing, DILATION_MM, &all);
    data.copy_from_slice(&out);
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn components_are_six_connected_and_numbered_in_raster_order() {
        // Two voxels touching only on an edge are two components.
        let dims = [1, 3, 3];
        let mut m = vec![false; 9];
        m[0] = true; // (0,0,0)
        m[4] = true; // (0,1,1)
        m[5] = true; // (0,1,2)
        let (id, sizes) = components(&m, dims);
        assert_eq!(sizes, vec![0, 1, 2]);
        assert_eq!((id[0], id[4], id[5], id[1]), (1, 2, 2, 0));
    }

    #[test]
    fn the_largest_trunk_piece_survives_and_small_limbs_go() {
        let dims = [1, 1, 10];
        let classes = ["body_trunc", "body_extremities"];
        let mut d = vec![1, 1, 1, 0, 1, 0, 2, 0, 2, 2];
        body(&mut d, dims, [10.0, 10.0, 10.0], &classes);
        // Trunk: the three-voxel piece stays, the single voxel goes. Limbs:
        // 50 cm3 is 50 voxels of 1 cm3, so both pieces go.
        assert_eq!(d, vec![1, 1, 1, 0, 0, 0, 0, 0, 0, 0]);
        let mut d = vec![2; 10];
        body(&mut d, dims, [40.0, 40.0, 40.0], &classes);
        assert_eq!(d, vec![2; 10]);
    }

    #[test]
    fn touching_vertebrae_are_renumbered_from_the_bottom_up() {
        // A column of three bodies along axis 0 (axis 0 = superior), two
        // voxels apart, the middle one wrongly labelled with two levels.
        let classes: Vec<&str> = [
            "vertebrae_C1",
            "vertebrae_C2",
            "vertebrae_C3",
            "vertebrae_C4",
            "vertebrae_C5",
            "vertebrae_C6",
            "vertebrae_C7",
            "vertebrae_T1",
            "vertebrae_T2",
            "vertebrae_T3",
            "vertebrae_T4",
            "vertebrae_T5",
            "vertebrae_T6",
            "vertebrae_T7",
            "vertebrae_T8",
            "vertebrae_T9",
            "vertebrae_T10",
            "vertebrae_T11",
            "vertebrae_T12",
            "vertebrae_L1",
            "vertebrae_L2",
            "vertebrae_L3",
            "vertebrae_L4",
            "vertebrae_L5",
        ]
        .to_vec();
        let dims = [12, 1, 1];
        let mut d = vec![0u8; 12];
        // rows 0-1: L5 (24); rows 4-5: 23 and 22 touching; rows 8-9: 21
        d[0] = 24;
        d[1] = 24;
        d[4] = 23;
        d[5] = 22;
        d[8] = 21;
        d[9] = 21;
        // 10 mm voxels: every piece is >= 100 mm3; the 3 mm growth is less
        // than a voxel, so nothing grows.
        let mut flipped: Vec<u8> = d.iter().rev().copied().collect();
        vertebrae_pp(&mut d, dims, [10.0, 10.0, 10.0], 0, true, &classes);
        assert_eq!(d, vec![24, 24, 0, 0, 23, 23, 0, 0, 22, 22, 0, 0]);
        // The same spine on a grid whose index runs from the head down (a
        // scan's slices after an exact export): the same numbering.
        vertebrae_pp(&mut flipped, dims, [10.0, 10.0, 10.0], 0, false, &classes);
        let back: Vec<u8> = flipped.iter().rev().copied().collect();
        assert_eq!(back, d);
    }

    /// The label-by-label growth `dilate_labels` used to run, over the
    /// same structuring element.
    fn dilate_label_by_label(
        data: &[u8],
        dims: [usize; 3],
        offsets: &[[isize; 3]],
        labels: &[u8],
    ) -> Vec<u8> {
        let [d0, d1, d2] = dims;
        let idx = |a: usize, b: usize, c: usize| (a * d1 + b) * d2 + c;
        let mut out = data.to_vec();
        for &label in labels {
            let mut grow = Vec::new();
            for a in 0..d0 {
                for b in 0..d1 {
                    for c in 0..d2 {
                        if data[idx(a, b, c)] != label {
                            continue;
                        }
                        for o in offsets {
                            let (x, y, z) =
                                (a as isize + o[0], b as isize + o[1], c as isize + o[2]);
                            if (0..d0 as isize).contains(&x)
                                && (0..d1 as isize).contains(&y)
                                && (0..d2 as isize).contains(&z)
                            {
                                grow.push(idx(x as usize, y as usize, z as usize));
                            }
                        }
                    }
                }
            }
            for v in grow {
                if out[v] == 0 {
                    out[v] = label;
                }
            }
        }
        out
    }

    #[test]
    fn one_walk_grows_what_one_walk_per_label_grew() {
        let dims = [9, 11, 10];
        let n = dims[0] * dims[1] * dims[2];
        let mut seed = 0x51ED_2701u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // The element the function builds for 3 mm at 1.5 x 1.5 x 2 mm.
        let (spacing, radius) = ([1.5, 1.5, 2.0], 3.0);
        let mut offsets = Vec::new();
        let radii: [f64; 3] = std::array::from_fn(|a| radius / spacing[a]);
        let vals: [Vec<f64>; 3] = std::array::from_fn(|a| {
            let r = radii[a];
            (0..(2.0 * r + 1.0).ceil() as usize)
                .map(|e| -r + e as f64)
                .collect()
        });
        for (e0, v0) in vals[0].iter().enumerate() {
            for (e1, v1) in vals[1].iter().enumerate() {
                for (e2, v2) in vals[2].iter().enumerate() {
                    if (v0 / radii[0]).powi(2) + (v1 / radii[1]).powi(2) + (v2 / radii[2]).powi(2)
                        <= 1.0
                    {
                        offsets.push([
                            e0 as isize - (vals[0].len() / 2) as isize,
                            e1 as isize - (vals[1].len() / 2) as isize,
                            e2 as isize - (vals[2].len() / 2) as isize,
                        ]);
                    }
                }
            }
        }
        for _ in 0..5 {
            let data: Vec<u8> = (0..n)
                .map(|_| match next() % 60 {
                    k @ 0..=5 => k as u8 + 1,
                    _ => 0,
                })
                .collect();
            // Out of order, a repeat, and labels 6 left out (never grown).
            let labels = [4u8, 1, 5, 2, 4, 3];
            let want = dilate_label_by_label(&data, dims, &offsets, &labels);
            assert_eq!(dilate_labels(&data, dims, spacing, radius, &labels), want);
        }
    }

    /// `tests/data/totalseg-ops.json`: TotalSegmentator's own functions'
    /// answers on small grids (written by a script that runs them verbatim
    /// out of upstream's sources; see its `upstream_commit`).
    pub(crate) fn ops_fixture() -> serde_json::Value {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/totalseg-ops.json"
        );
        serde_json::from_str(&std::fs::read_to_string(path).expect("totalseg-ops.json"))
            .expect("fixture JSON")
    }

    pub(crate) fn u8s(v: &serde_json::Value) -> Vec<u8> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u8)
            .collect()
    }

    pub(crate) fn dims_of(v: &serde_json::Value) -> [usize; 3] {
        let a = v.as_array().unwrap();
        std::array::from_fn(|i| a[i].as_u64().unwrap() as usize)
    }

    fn spacing_of(v: &serde_json::Value) -> [f64; 3] {
        let a = v.as_array().unwrap();
        std::array::from_fn(|i| a[i].as_f64().unwrap())
    }

    #[test]
    fn small_blobs_go_as_upstream_removes_them() {
        let f = &ops_fixture()["blobs"];
        let dims = dims_of(&f["shape"]);
        let mut d = u8s(&f["input"]);
        let thr = f["thr_mm3"].as_f64().unwrap() / voxel_mm3_f32(spacing_of(&f["spacing"]));
        remove_small_blobs(&mut d, dims, thr);
        assert_eq!(d, u8s(&f["output"]));
    }

    #[test]
    fn the_refined_vertebrae_are_upstreams() {
        let f = &ops_fixture()["refine"];
        let dims = dims_of(&f["shape"]);
        let mut l = u8s(&f["labels"]);
        refine_vertebrae(
            &mut l,
            &u8s(&f["body"]),
            dims,
            spacing_of(&f["spacing"]),
            f["dilation_mm"].as_f64().unwrap(),
            24,
        );
        assert_eq!(l, u8s(&f["output"]));
    }

    #[test]
    fn the_skin_is_upstreams() {
        let f = &ops_fixture()["skin"];
        let dims = dims_of(&f["shape"]);
        let ct: Vec<f64> = f["ct"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let body: Vec<bool> = u8s(&f["body"]).iter().map(|&b| b != 0).collect();
        let s: Vec<u8> = skin(|v| ct[v], &body, dims)
            .into_iter()
            .map(u8::from)
            .collect();
        assert_eq!(s, u8s(&f["output"]));
    }

    #[test]
    fn flipping_axes_is_its_own_inverse_and_reverses_them() {
        let dims = [2, 3, 4];
        let d: Vec<u8> = (0..24).collect();
        let f = flip_axes(&d, dims, [true, false, true]);
        assert_eq!(f[0], d[15]);
        assert_eq!(flip_axes(&f, dims, [true, false, true]), d);
        assert_eq!(flip_axes(&d, dims, [false; 3]), d);
        // Axis 2 reversed: the first row reads backwards.
        assert_eq!(
            &flip_axes(&d, dims, [false, false, true])[..4],
            &[3, 2, 1, 0]
        );
    }

    #[test]
    fn an_axial_scan_from_head_to_foot_flips_rows_and_slices_for_las() {
        use rds_core::geometry::Vec3;
        let mut v = crate::volume::Volume::empty();
        v.row_dir = Vec3::new(1.0, 0.0, 0.0);
        v.col_dir = Vec3::new(0.0, 1.0, 0.0);
        // Slices from the head down.
        v.normal = Vec3::new(0.0, 0.0, -1.0);
        // C order [k, j, i]: slices run against superior, rows against
        // anterior (LPS y grows posterior), columns with left.
        assert_eq!(las_flips(&v), [true, true, false]);
        v.normal = Vec3::new(0.0, 0.0, 1.0);
        assert_eq!(las_flips(&v), [false, true, false]);
    }

    #[test]
    fn labels_grow_into_the_background_only() {
        let dims = [1, 1, 7];
        let d = vec![0, 0, 1, 0, 0, 2, 0];
        // 1.5 mm voxels, 3 mm: two voxels each way along the line.
        let out = dilate_labels(&d, dims, [1.5, 1.5, 1.5], 3.0, &[1, 2]);
        assert_eq!(out, vec![1, 1, 1, 1, 1, 2, 2]);
    }
}
