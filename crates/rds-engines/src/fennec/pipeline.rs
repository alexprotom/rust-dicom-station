//! FennecSeg's whole-scan inference (`fennecseg/inference.py`, `predict`),
//! step for step, on the CPU or the GPU.
//!
//! 1. **Orientation.** nibabel's `as_closest_canonical`: the scan's axes
//!    permuted and flipped, never resampled, so that the array's axes run
//!    toward the patient's right, anterior and superior (`[R][A][S]`, the
//!    last fastest). A 3-D convolution is not symmetric under a change of
//!    axes; the networks were trained on this order. [`RasMap`] is the
//!    permutation between that array and an output array (the volume's own
//!    order, or a `[R][A][S]` array of the caller's).
//! 2. **Spacing.** The spacing is read as the NIfTI header stores it, in
//!    `float32` (the reference reads the header's zooms); when every axis is
//!    within 1% of the model's, the scan is used as it is (the benchmarked
//!    path, and FennecLens's, whose 1.5 mm grid is the model's). Otherwise it
//!    is resampled to `round(n · s / t)` voxels per axis by PyTorch's
//!    trilinear interpolation with `align_corners=False`
//!    ([`crate::nninteractive::ops::trilinear_region`], PyTorch's CPU kernel
//!    to the bit).
//! 3. **Body crop.** The bounding box of the voxels above the manifest's
//!    threshold (-500 HU) with 8 voxels of margin, the whole grid when none
//!    is; outside it the labels are 0.
//! 4. **Normalisation**: `(clamp(x, p00_5, p99_5) - mean) / std` in
//!    `float32`; a crop shorter than the patch is padded at its *end* with
//!    the crop's smallest normalised value.
//! 5. **Windows.** Cubes of `patch` voxels, `n = ceil((size - patch) /
//!    (patch · step)) + 1` per axis at `round(i · (size - patch) / (n - 1))`
//!    (Python's `round`, half to even); each window's softmax over the
//!    classes (in `float32`) is added under a Gaussian per axis, centred at
//!    `(p - 1) / 2` with sigma `p / 8`. The reference divides the weight by
//!    its maximum, a common factor that cancels in both outputs below and is
//!    left out. The accumulation is [`crate::autoseg::infer`]'s ring, in the
//!    reference's window order.
//! 6. **Back to the scan.** At the model's spacing, the label is the argmax
//!    of the summed probabilities (the first class on a tie). Resampled, the
//!    mean probabilities (sum over weight sum) are sampled at every scan
//!    voxel's place on the model grid, `(j + 0.5) · L / N - 0.5` minus the
//!    crop's start, clamped to the crop (`grid_sample`, bilinear,
//!    `align_corners=False`, border padding), and the argmax taken there:
//!    [`crate::autoseg::export::ScanExport`] fed this map, row by row, so the
//!    probabilities of the whole scan never exist at once. Scan voxels
//!    outside `[floor(a · N / L), ceil(b · N / L))` of the crop `[a, b)` keep
//!    label 0, as in the reference.
//! 7. **Post-processing**, on the output grid: the largest piece of the
//!    listed structures when the manifest asks for it (six-connected, as
//!    `scipy.ndimage.label` by default), then the removal of 26-connected
//!    pieces smaller than `round(min_mm3 / voxel volume)` voxels, for every
//!    structure or the ones named (none when that count is 1 or less).
//!
//! The reference runs the network in `float16` under CUDA autocast and in
//! `float32` on the CPU; this follows the CPU path (and the GPU path of
//! [`crate::autoseg::gpu`], `float32` too).

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use super::manifest::{self, Manifest};
use super::FennecModel;
use crate::autoseg::export::{Lin, ScanExport};
use crate::autoseg::infer::{self, ArgmaxOut, ClassSink, Fill, InferHooks, WindowPlan};
use crate::autoseg::kept::{self, NetKey, Nets, PartNets};
use crate::autoseg::{cpu, net::UNet, post, DevicePref};
use crate::nn::cache::WTensor;
use crate::nn::device::GpuContext;
use crate::nninteractive::ops::trilinear_region;
use crate::progress::{Progress, ProgressSink, CANCELLED};
use crate::volume::{AxisOrder, Volume};

/// Where the canonical `[R][A][S]` array sits in an output array of
/// `Volume::data` order (`out_dims = [n0, n1, n2]`, axis 0 fastest):
/// canonical axis `a` runs along output axis `perm[a]`, reversed when
/// `flip[a]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasMap {
    pub perm: [usize; 3],
    pub flip: [bool; 3],
    pub out_dims: [usize; 3],
}

impl RasMap {
    /// The canonical orientation of a volume (nibabel's closest canonical).
    pub fn of_volume(vol: &Volume) -> RasMap {
        let (perm, flip) = vol.axes_toward(AxisOrder::Ras);
        RasMap {
            perm,
            flip,
            out_dims: vol.dims,
        }
    }

    /// The output is itself a canonical array, `[R][A][S]` in C order of
    /// `dims` (`[nR, nA, nS]`): its fastest axis is S.
    pub fn c_order(dims: [usize; 3]) -> RasMap {
        RasMap {
            perm: [2, 1, 0],
            flip: [false; 3],
            out_dims: [dims[2], dims[1], dims[0]],
        }
    }

    /// The canonical array's dimensions, `[nR, nA, nS]`.
    pub fn dims(&self) -> [usize; 3] {
        std::array::from_fn(|a| self.out_dims[self.perm[a]])
    }

    /// The index along output axis `perm[a]` of canonical index `c` on
    /// axis `a`.
    #[inline]
    fn out_coord(&self, a: usize, c: usize) -> usize {
        if self.flip[a] {
            self.out_dims[self.perm[a]] - 1 - c
        } else {
            c
        }
    }

    /// The output array's index of canonical voxel `c`.
    #[inline]
    pub fn out_index(&self, c: [usize; 3]) -> usize {
        let mut o = [0usize; 3];
        for a in 0..3 {
            o[self.perm[a]] = self.out_coord(a, c[a]);
        }
        o[0] + self.out_dims[0] * (o[1] + self.out_dims[1] * o[2])
    }

    /// The length of the output array.
    pub fn len(&self) -> usize {
        self.out_dims.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A CT as the pipeline reads it: its canonical voxels through `at(r, a,
/// s)`, the spacing along the canonical axes, and where the labels go.
pub struct Canonical<'a> {
    pub map: RasMap,
    /// Spacing (mm) along `[R, A, S]`.
    pub spacing: [f64; 3],
    pub at: &'a (dyn Fn(usize, usize, usize) -> f32 + Sync),
}

/// The value of a volume's canonical voxel `c`.
pub fn volume_value(vol: &Volume, map: &RasMap, c: [usize; 3]) -> f32 {
    let raw = vol.data[map.out_index(c)];
    if vol.rescale.is_identity() {
        raw as f32
    } else {
        vol.rescale.value(f64::from(raw)) as f32
    }
}

/// The spacing as the reference holds it: the NIfTI header's zooms are
/// `float32`.
pub fn header_spacing(s: f64) -> f64 {
    s as f32 as f64
}

/// One model ready to run: its manifest and its network on a device.
pub struct Loaded {
    /// The model's family name (`thorax7`), for progress text.
    pub family: String,
    /// The model's name as the interface shows it.
    pub label: String,
    pub manifest: Manifest,
    nets: Arc<PartNets>,
}

/// The network of `manifest` from its checkpoint tensors (the reference's
/// names), on `gpu` or the CPU.
fn build_nets(
    manifest: &Manifest,
    tensors: HashMap<String, WTensor>,
    gpu: Option<&GpuContext>,
    label: &str,
) -> Result<PartNets> {
    let tensors: HashMap<String, WTensor> = tensors
        .into_iter()
        .map(|(k, t)| (manifest::network_name(&k), t))
        .collect();
    let bytes = tensors
        .values()
        .map(|t| t.data.len() * std::mem::size_of::<f32>())
        .sum();
    let net = UNet::build_owned(manifest.config(), tensors)
        .with_context(|| format!("assemble network ({label})"))?;
    let classes = net.num_classes();
    if classes != manifest.num_classes {
        bail!(
            "{label}: the network has {classes} outputs, the manifest says {}",
            manifest.num_classes
        );
    }
    let nets = match gpu {
        None => Nets::Cpu(vec![net]),
        #[cfg(feature = "gpu")]
        Some(ctx) => Nets::Gpu(vec![crate::autoseg::gpu::GpuNet::new(ctx, &net)?]),
        #[cfg(not(feature = "gpu"))]
        Some(ctx) => ctx.unreachable(),
    };
    Ok(PartNets {
        classes,
        nets,
        head: None,
        bytes,
    })
}

impl Loaded {
    /// Read the package in `dir` (downloaded already) and put its network
    /// on `gpu`, or on the CPU. Networks are kept between runs while a
    /// [`crate::autoseg::KeepNetworks`] is alive.
    pub fn load(
        model: FennecModel,
        dir: &Path,
        gpu: Option<&GpuContext>,
        device_desc: &str,
    ) -> Result<Loaded> {
        let manifest = Manifest::read(dir)?;
        manifest.check_labels(model.classes())?;
        let key = NetKey {
            spec: model.key(),
            dir: dir.to_path_buf(),
            folds: 1,
            device: device_desc.to_string(),
        };
        let nets = kept::get_or_build(&key, || {
            let raw = crate::nn::cache::load_safetensors(&dir.join("weights.safetensors"))?;
            build_nets(&manifest, raw, gpu, model.label())
        })?;
        Ok(Loaded {
            family: model.family().to_string(),
            label: model.label().to_string(),
            manifest,
            nets,
        })
    }

    /// A model from its manifest and checkpoint tensors (the names
    /// `save_model` wrote), on the CPU and not kept: a package that is not
    /// one of the registry's, and the tests.
    pub fn from_tensors(
        family: &str,
        manifest: Manifest,
        tensors: HashMap<String, WTensor>,
    ) -> Result<Loaded> {
        let nets = Arc::new(build_nets(&manifest, tensors, None, family)?);
        Ok(Loaded {
            family: family.to_string(),
            label: family.to_string(),
            manifest,
            nets,
        })
    }
}

/// `_starts`: window starts along an axis of `size` (at least `patch`).
pub fn starts(size: usize, patch: usize, step: f64) -> Vec<usize> {
    if size <= patch {
        return vec![0];
    }
    let n = ((size - patch) as f64 / (patch as f64 * step)).ceil() as usize + 1;
    (0..n)
        .map(|i| ((i * (size - patch)) as f64 / (n - 1) as f64).round_ties_even() as usize)
        .collect()
}

/// `gaussian_map`'s profile along one axis, in `float32` as PyTorch forms
/// it (the division by the map's maximum left out: see the module notes).
pub fn gaussian(patch: usize) -> Vec<f32> {
    let centre = (patch as f32 - 1.0) / 2.0;
    let sigma = patch as f32 * 0.125;
    (0..patch)
        .map(|i| {
            let t = (i as f32 - centre) / sigma;
            (-0.5 * (t * t)).exp()
        })
        .collect()
}

/// The windows over a (padded) crop of `dims`, every axis at least `patch`.
pub fn plan(dims: [usize; 3], patch: usize, step: f64) -> WindowPlan {
    WindowPlan {
        patch: [patch; 3],
        off: [0; 3],
        starts: std::array::from_fn(|a| starts(dims[a], patch, step)),
        profiles: std::array::from_fn(|_| gaussian(patch)),
        floor: 0.0,
        // Never read: the crop is padded to the patch before the windows run.
        fill: Fill::Zero,
    }
}

/// Softmax over the classes of `[classes][n]` logits, voxel by voxel, in
/// `float32`: the maximum subtracted, the exponentials summed in class
/// order, each divided by the sum.
pub fn softmax_classes(x: &mut [f32], classes: usize, n: usize) {
    debug_assert_eq!(x.len(), classes * n);
    if classes == 0 || n == 0 {
        return;
    }
    let mut mx = x[..n].to_vec();
    for c in 1..classes {
        mx.par_iter_mut()
            .zip(x[c * n..(c + 1) * n].par_iter())
            .for_each(|(m, &v)| *m = m.max(v));
    }
    x.par_chunks_mut(n).for_each(|row| {
        for (v, &m) in row.iter_mut().zip(&mx) {
            *v = (*v - m).exp();
        }
    });
    let mut sum = vec![0f32; n];
    for c in 0..classes {
        sum.par_iter_mut()
            .zip(x[c * n..(c + 1) * n].par_iter())
            .for_each(|(s, &v)| *s += v);
    }
    x.par_chunks_mut(n).for_each(|row| {
        for (v, &s) in row.iter_mut().zip(&sum) {
            *v /= s;
        }
    });
}

/// The sliding window's view of one network: its softmax per patch.
struct Hooks<'a> {
    nets: &'a PartNets,
    patch: [usize; 3],
    arena: Mutex<cpu::Arena>,
    progress: &'a Progress,
    label: &'a str,
}

impl InferHooks for Hooks<'_> {
    fn forward(&self, patch: &[f32]) -> Result<Vec<f32>> {
        let [p0, p1, p2] = self.patch;
        let n = p0 * p1 * p2;
        let classes = self.nets.classes;
        let mut logits = match &self.nets.nets {
            Nets::Cpu(nets) => {
                let mut arena = self.arena.lock().unwrap_or_else(|p| p.into_inner());
                let mut x = arena.act(1, p0, p1, p2);
                x.data.copy_from_slice(patch);
                let out = nets[0].forward_cpu_in(&x, &mut arena);
                arena.give(x.data);
                out.data
            }
            #[cfg(feature = "gpu")]
            Nets::Gpu(g) => {
                let mut all = vec![0f32; classes * n];
                g[0].forward_classes(patch, self.patch, &mut |c0, piece| {
                    all[c0 * n..c0 * n + piece.len()].copy_from_slice(&piece);
                    Ok(())
                })?;
                all
            }
        };
        if logits.len() != classes * n {
            bail!(
                "the network returned {} values, expected {}",
                logits.len(),
                classes * n
            );
        }
        softmax_classes(&mut logits, classes, n);
        Ok(logits)
    }

    fn forward_classes(&self, patch: &[f32], sink: &mut ClassSink<'_>) -> Result<()> {
        sink(0, Cow::Owned(self.forward(patch)?))
    }

    fn overlaps(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            matches!(&self.nets.nets, Nets::Gpu(_))
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    fn tile_done(&self, done: usize, total: usize) -> bool {
        self.progress.report(
            done as f32 / total.max(1) as f32,
            &format!("Segmenting ({}): window {done}/{total}", self.label),
        );
        !self.progress.cancelled()
    }
}

/// The body box on the grid of `l` voxels: per axis `[lo, hi)`, or `None`
/// when no voxel is above `thr`. `row(r)` hands over the values of row `r`
/// of axis 0 (`l[1] · l[2]` of them); rows are read in parallel pieces.
fn body_box(
    l: [usize; 3],
    thr: f32,
    rows: &(dyn Fn(usize, usize) -> Vec<f32> + Sync),
) -> Option<([usize; 3], [usize; 3])> {
    const PIECE: usize = 16;
    let [l0, l1, l2] = l;
    let mut any0 = vec![false; l0];
    let mut any1 = vec![false; l1];
    let mut any2 = vec![false; l2];
    for r0 in (0..l0).step_by(PIECE) {
        let r1 = (r0 + PIECE).min(l0);
        let vals = rows(r0, r1);
        for (k, plane) in vals.chunks(l1 * l2).enumerate() {
            for (j, row) in plane.chunks(l2).enumerate() {
                for (i, &v) in row.iter().enumerate() {
                    if v > thr {
                        any0[r0 + k] = true;
                        any1[j] = true;
                        any2[i] = true;
                    }
                }
            }
        }
    }
    let span = |any: &[bool]| -> Option<(usize, usize)> {
        let first = any.iter().position(|&b| b)?;
        let last = any.iter().rposition(|&b| b)?;
        Some((first, last))
    };
    let s = [span(&any0)?, span(&any1)?, span(&any2)?];
    const MARGIN: usize = 8;
    Some((
        std::array::from_fn(|a| s[a].0.saturating_sub(MARGIN)),
        std::array::from_fn(|a| (s[a].1 + MARGIN + 1).min(l[a])),
    ))
}

/// Where the scan's voxels along one canonical axis fall on the crop
/// `[a, b)` of a model axis of `l` voxels (`n` scan voxels): the `Lin` of
/// each output index along the axis (reversed when `flip`), or
/// [`Lin::OUTSIDE`]. The coordinate is formed in `float32` as the reference
/// forms it, through `grid_sample`'s normalised coordinates.
pub fn axis_lins(n: usize, l: usize, a: usize, b: usize, flip: bool) -> Vec<Lin> {
    let size = b - a;
    let j0 = ((a as f64 * n as f64 / l as f64).floor() as usize).min(n);
    let j1 = ((b as f64 * n as f64 / l as f64).ceil() as usize).min(n);
    (0..n)
        .map(|t| {
            let j = if flip { n - 1 - t } else { t };
            if j < j0 || j >= j1 {
                return Lin::OUTSIDE;
            }
            let s = (j as f32 + 0.5) * l as f32 / n as f32 - 0.5 - a as f32;
            let g = (2.0 * s + 1.0) / size as f32 - 1.0;
            let x = (((g + 1.0) * size as f32 - 1.0) / 2.0).clamp(0.0, (size - 1) as f32);
            let lo = (x.floor() as usize).min(size - 1);
            let hi = (lo + 1).min(size - 1);
            let f = if hi == lo { 0.0 } else { x - lo as f32 };
            Lin {
                lo: lo as u32,
                hi: hi as u32,
                f,
            }
        })
        .collect()
}

/// Segment one CT with one model: labels (1-based, in the model's order) in
/// `img.map`'s output order.
pub fn segment(img: &Canonical, m: &Loaded, progress: &Progress) -> Result<Vec<u8>> {
    let man = &m.manifest;
    let n = img.map.dims();
    if n.contains(&0) {
        bail!("the image is empty");
    }
    let sp: [f64; 3] = std::array::from_fn(|a| header_spacing(img.spacing[a]));
    let target = man.spacing;
    let resample = (0..3).any(|a| (sp[a] - target[a]).abs() > 0.01 * target[a]);
    let l: [usize; 3] = if resample {
        std::array::from_fn(|a| {
            ((n[a] as f64 * sp[a] / target[a]).round_ties_even() as usize).max(1)
        })
    } else {
        n
    };
    let label = m.family.as_str();
    progress.report(
        0.0,
        &if resample {
            format!("Resampling to {} mm ({label})", target[0])
        } else {
            format!("Preparing ({label})")
        },
    );
    // The values of rows r0..r1 of axis 0 of the model grid.
    let region = |r: [[usize; 2]; 3]| -> Vec<f32> {
        if resample {
            trilinear_region(img.at, n, l, r)
        } else {
            let d = [r[0][1] - r[0][0], r[1][1] - r[1][0], r[2][1] - r[2][0]];
            let mut out = vec![0f32; d[0] * d[1] * d[2]];
            out.par_chunks_mut((d[1] * d[2]).max(1))
                .enumerate()
                .for_each(|(i, plane)| {
                    for j in 0..d[1] {
                        for k in 0..d[2] {
                            plane[j * d[2] + k] = (img.at)(r[0][0] + i, r[1][0] + j, r[2][0] + k);
                        }
                    }
                });
            out
        }
    };
    let rows = |r0: usize, r1: usize| region([[r0, r1], [0, l[1]], [0, l[2]]]);
    let (lo, hi) = body_box(l, man.body_threshold, &rows).unwrap_or(([0; 3], l));
    if progress.cancelled() {
        bail!(CANCELLED);
    }
    let crop: [usize; 3] = std::array::from_fn(|a| hi[a] - lo[a]);
    let mut x = region([[lo[0], hi[0]], [lo[1], hi[1]], [lo[2], hi[2]]]);
    x.par_iter_mut()
        .for_each(|v| *v = (v.clamp(man.p00_5, man.p99_5) - man.mean) / man.std);
    // Padded at the end to the patch, with the crop's smallest value.
    let p = man.patch;
    let s: [usize; 3] = std::array::from_fn(|a| crop[a].max(p));
    let x = if s == crop {
        x
    } else {
        let fill = x.iter().copied().fold(f32::INFINITY, f32::min);
        let mut padded = vec![fill; s[0] * s[1] * s[2]];
        padded
            .par_chunks_mut(s[1] * s[2])
            .take(crop[0])
            .enumerate()
            .for_each(|(i, plane)| {
                for j in 0..crop[1] {
                    let src = &x[(i * crop[1] + j) * crop[2]..][..crop[2]];
                    plane[j * s[2]..j * s[2] + crop[2]].copy_from_slice(src);
                }
            });
        padded
    };
    let plan = plan(s, p, man.step);
    let classes = m.nets.classes;
    let hooks = Hooks {
        nets: &m.nets,
        patch: [p; 3],
        arena: Mutex::new(cpu::Arena::default()),
        progress,
        label,
    };
    let budget = infer::acc_budget();
    let mut labels = if resample {
        let lins: [Vec<Lin>; 3] =
            std::array::from_fn(|a| axis_lins(n[a], l[a], lo[a], hi[a], img.map.flip[a]));
        let mut out =
            ScanExport::from_lins(lins, img.map.perm, s, img.map.out_dims, classes, &plan);
        infer::predict_plan_into(&x, s, classes, &plan, budget, &hooks, &mut out)
            .with_context(|| format!("inference ({})", m.label))?;
        out.labels()
    } else {
        let mut out = ArgmaxOut::new(s, classes);
        infer::predict_plan_into(&x, s, classes, &plan, budget, &hooks, &mut out)
            .with_context(|| format!("inference ({})", m.label))?;
        let mut labels = vec![0u8; img.map.len()];
        for i in 0..crop[0] {
            for j in 0..crop[1] {
                for k in 0..crop[2] {
                    let v = out.labels[(i * s[1] + j) * s[2] + k];
                    if v != 0 {
                        labels[img.map.out_index([lo[0] + i, lo[1] + j, lo[2] + k])] = v;
                    }
                }
            }
        }
        labels
    };
    drop(x);
    progress.report(1.0, &format!("Cleaning up ({label})"));
    let voxel_mm3 = sp[0] * sp[1] * sp[2];
    postprocess(&mut labels, img.map.out_dims, man, voxel_mm3);
    Ok(labels)
}

/// The manifest's post-processing on labels of `Volume::data` order and
/// `dims` (module notes, step 7).
pub fn postprocess(labels: &mut [u8], dims: [usize; 3], man: &Manifest, voxel_mm3: f64) {
    let c_dims = [dims[2], dims[1], dims[0]];
    if man.lcc {
        for name in &man.largest_component {
            if let Some(i) = man.labels.iter().position(|l| l == name) {
                post::keep_largest(labels, c_dims, i as u8 + 1);
            }
        }
    }
    let count = |mm3: f64| (mm3 / voxel_mm3).round_ties_even() as usize;
    let mut min = vec![0usize; man.labels.len() + 1];
    let all = count(man.min_component_mm3);
    if all > 1 {
        min[1..].fill(all);
    }
    for (name, mm3) in &man.min_component_mm3_by {
        if let Some(i) = man.labels.iter().position(|l| l == name) {
            let c = count(*mm3);
            if c > 1 {
                min[i + 1] = min[i + 1].max(c);
            }
        }
    }
    if min.iter().any(|&c| c > 1) {
        remove_small_26(labels, c_dims, &min);
    }
}

/// Remove every 26-connected piece of label `l` with fewer than `min[l]`
/// voxels (`fennecseg`'s `remove_small`, `scipy.ndimage.label` with a full
/// 3×3×3 structure). `dims` is the C-order shape of `labels`.
pub fn remove_small_26(labels: &mut [u8], dims: [usize; 3], min: &[usize]) {
    let [d0, d1, d2] = dims;
    let mut seen = vec![false; labels.len()];
    let mut stack: Vec<usize> = Vec::new();
    let mut piece: Vec<usize> = Vec::new();
    for start in 0..labels.len() {
        let l = labels[start];
        if l == 0 || seen[start] || min.get(l as usize).copied().unwrap_or(0) <= 1 {
            continue;
        }
        piece.clear();
        seen[start] = true;
        stack.push(start);
        while let Some(v) = stack.pop() {
            piece.push(v);
            let (a, b, c) = (v / (d1 * d2), (v / d2) % d1, v % d2);
            for da in a.saturating_sub(1)..=(a + 1).min(d0 - 1) {
                for db in b.saturating_sub(1)..=(b + 1).min(d1 - 1) {
                    for dc in c.saturating_sub(1)..=(c + 1).min(d2 - 1) {
                        let w = (da * d1 + db) * d2 + dc;
                        if !seen[w] && labels[w] == l {
                            seen[w] = true;
                            stack.push(w);
                        }
                    }
                }
            }
        }
        if piece.len() < min[l as usize] {
            for &v in &piece {
                labels[v] = 0;
            }
        }
    }
}

/// Labels of one run and the device it ran on.
pub struct RunOut {
    pub labels: Vec<u8>,
    pub device: String,
}

/// Run `f` on the device `pref` resolves to; under [`DevicePref::Auto`], a
/// GPU that runs out of memory hands the work to the CPU rather than end
/// the run. `f` gets the GPU (or `None`) and the device's description.
pub fn on_device<T>(
    pref: DevicePref,
    progress: &Progress,
    mut f: impl FnMut(Option<&GpuContext>, &str) -> Result<T>,
) -> Result<(T, String)> {
    progress.set("Choosing the compute device");
    let gpu = pref.resolve()?;
    let desc = gpu
        .as_ref()
        .map(|g| g.describe())
        .unwrap_or_else(crate::nn::device::describe_cpu);
    progress.set_device(&desc);
    match f(gpu.as_ref(), &desc) {
        Err(e)
            if gpu.is_some()
                && pref == DevicePref::Auto
                && crate::nn::device::is_out_of_memory(&e) =>
        {
            eprintln!("FennecSeg: {e:#}; going on on the CPU");
            drop(gpu);
            crate::nn::device::memory::release_all();
            let cpu = crate::nn::device::describe_cpu();
            let shown = format!("{cpu}; the GPU ran out of memory");
            progress.set_device(&shown);
            Ok((f(None, &cpu)?, shown))
        }
        Err(e) => Err(e),
        Ok(v) => {
            if gpu.is_some() {
                crate::nn::device::memory::release_all();
            }
            Ok((v, desc))
        }
    }
}

/// Download (if need be) and run one model on a volume; the labels on the
/// volume's grid.
pub fn run_on_volume(
    volume: &Volume,
    model: FennecModel,
    device: DevicePref,
    root: &Path,
    progress: &Progress,
) -> Result<RunOut> {
    if volume.is_empty() {
        bail!("no image to segment");
    }
    progress.set_phase(0.0, 0.1);
    let dir = super::ensure(model, root, progress)?;
    if progress.cancelled() {
        bail!(CANCELLED);
    }
    let map = RasMap::of_volume(volume);
    let at = |r: usize, a: usize, s: usize| volume_value(volume, &map, [r, a, s]);
    let spacing: [f64; 3] = std::array::from_fn(|a| volume.spacing[map.perm[a]]);
    let img = Canonical {
        map,
        spacing,
        at: &at,
    };
    let (labels, device) = on_device(device, progress, |gpu, desc| {
        progress.set_phase(0.1, 0.9);
        let m = Loaded::load(model, &dir, gpu, desc)?;
        segment(&img, &m, progress)
    })?;
    Ok(RunOut { labels, device })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_starts_follow_pythons_rounding() {
        // 333 voxels, patch 160, step 0.8: two steps of 128 do not reach
        // the end, so three windows, spread evenly.
        assert_eq!(starts(333, 160, 0.8), [0, 86, 173]);
        assert_eq!(starts(160, 160, 0.8), [0]);
        assert_eq!(starts(100, 160, 0.8), [0]);
        // 0.5 rounds to even: 1 * 5 / 2 = 2.5 -> 2.
        assert_eq!(starts(15, 10, 0.4), [0, 2, 5]);
        let g = gaussian(160);
        assert_eq!(g.len(), 160);
        assert_eq!(g[79], g[80], "symmetric about (p - 1) / 2");
        assert!((g[0] - (-0.5f32 * (79.5f32 / 20.0).powi(2)).exp()).abs() < 1e-9);
    }

    #[test]
    fn softmax_runs_over_the_classes_of_each_voxel() {
        let mut x = vec![0.0, 1.0, 2.0, 0.0, 1.0, 5.0];
        softmax_classes(&mut x, 2, 3);
        for v in 0..3 {
            assert!((x[v] + x[3 + v] - 1.0).abs() < 1e-6);
        }
        assert!((x[0] - 0.5).abs() < 1e-6);
        assert!((x[5] - 1.0 / (1.0 + (-3f32).exp())).abs() < 1e-6);
    }

    #[test]
    fn a_c_order_map_is_the_identity_layout() {
        let m = RasMap::c_order([4, 3, 2]);
        assert_eq!(m.dims(), [4, 3, 2]);
        assert_eq!(m.out_index([1, 2, 1]), (3 + 2) * 2 + 1);
        assert_eq!(m.len(), 24);
    }

    #[test]
    fn scan_voxels_map_onto_the_crop_with_half_pixel_centres() {
        // 10 scan voxels onto 5 model voxels, the crop [1, 4).
        let l = axis_lins(10, 5, 1, 4, false);
        // j in [floor(1 * 10 / 5), ceil(4 * 10 / 5)) = [2, 8).
        assert!(l[..2].iter().chain(&l[8..]).all(|x| *x == Lin::OUTSIDE));
        // j = 2: (2.5) * 0.5 - 0.5 - 1 = -0.25 -> clamped to 0.
        assert_eq!((l[2].lo, l[2].f), (0, 0.0));
        // j = 4: 4.5 * 0.5 - 1.5 = 0.75.
        assert_eq!((l[4].lo, l[4].hi), (0, 1));
        assert!((l[4].f - 0.75).abs() < 1e-6);
        // j = 7: 7.5 * 0.5 - 1.5 = 2.25 -> clamped to the last voxel, 2.
        assert_eq!((l[7].lo, l[7].hi, l[7].f), (2, 2, 0.0));
        // Reversed axis: output index t is canonical 9 - t.
        let r = axis_lins(10, 5, 1, 4, true);
        assert_eq!(r[9 - 4], l[4]);
    }

    #[test]
    fn small_pieces_go_by_26_connectivity() {
        // 5 x 5 x 5; label 1: a pair touching by a corner (one 26-piece of
        // two) and a lone voxel; label 2: three in a row.
        let at = |a: usize, b: usize, c: usize| (a * 5 + b) * 5 + c;
        let mut lab = vec![0u8; 125];
        lab[at(0, 0, 0)] = 1;
        lab[at(1, 1, 1)] = 1;
        lab[at(4, 4, 4)] = 1;
        for c in 0..3 {
            lab[at(4, 0, c)] = 2;
        }
        remove_small_26(&mut lab, [5, 5, 5], &[0, 2, 4]);
        assert_eq!(
            (lab[at(0, 0, 0)], lab[at(1, 1, 1)], lab[at(4, 4, 4)]),
            (1, 1, 0)
        );
        assert!((0..3).all(|c| lab[at(4, 0, c)] == 0), "3 voxels < 4");
    }
}
