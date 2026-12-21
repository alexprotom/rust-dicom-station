//! Sliding-window inference with importance weighting, for every 3-D model
//! family: nnU-Net's predictor and MONAI's `SlidingWindowInferer` are the
//! same loop with different constants, and both are a [`WindowPlan`] here.
//!
//! * nnU-Net (`nnunetv2.inference`, as TotalSegmentator invokes it): tile
//!   step = `step_frac` x patch, Gaussian weight (sigma = patch/8, centre
//!   at patch/2), the volume zero-padded (in normalized space) to at least
//!   the patch, centred - [`nnunet_plan`].
//! * MONAI: interval `int(patch * (1 - overlap))`, windows from
//!   `dense_patch_slices`, Gaussian centred at (patch-1)/2 with
//!   sigma = 0.125 x patch and a floor of `max(min, 1e-3)`, padding
//!   constant or edge-replicated - [`monai_plan`].
//!
//! The argmax of the weighted logit sum is the answer (normalizing by the
//! weight sum, as both upstreams do, does not change it). The accumulator
//! is a ring buffer over the leading spatial axis - rows are finalized as
//! soon as no later window can touch them - and, when even that would
//! exceed the memory budget (a hundred classes at native resolution), the
//! volume is processed in strips along the second axis, each strip re-running
//! the windows that cross it. Peak memory stays near
//! `classes x (patch0 + 1) x strip x D2` floats whatever the scan's size.
//!
//! What becomes of a finished row is the caller's ([`RowOut`]): its argmax
//! on the model grid ([`predict_plan`]), or the exact export of
//! `autoseg::export`, which interpolates the scores of two consecutive rows
//! onto the scan's own grid and takes the argmax there (Isensee et al.,
//! *Segment Everything, Materialize Nothing: Exact Streaming Inference for
//! Many-Class 3D Segmentation*, arXiv:2611.27630; nnU-Net 2.9.0's
//! `nnUNetPredictorStreaming`). The ring has one slot more than the patch
//! is tall, so a finished row stays readable until the next one is: the
//! paper's ring of 193 slices for a 192-voxel patch.
//!
//! **Feature ring.** Everything between the network's last layer, a 1×1×1
//! convolution, and the argmax is linear (the Gaussian weights, the sum over
//! windows and folds, linear interpolation), so the ring may hold that
//! layer's *input*, the decoder's last features, instead of one channel per
//! class, and the layer runs once per finished row ([`LinearHead`],
//! [`InferHooks::head`]). With 32 features and 117 classes the ring and the
//! network's readback are 3.7 times smaller, and the sums are the same up to
//! rounding (they run in another order): the paper's Proposition 1.

use std::borrow::Cow;

use anyhow::{anyhow, bail, Result};
use rayon::prelude::*;

use super::config::ModelConfig;
use super::timing::{self, Stage};
use std::time::Instant;

/// nnU-Net `compute_steps_for_sliding_window`.
pub fn compute_steps(image_size: usize, tile_size: usize, step_frac: f64) -> Vec<usize> {
    debug_assert!(image_size >= tile_size);
    let target = tile_size as f64 * step_frac;
    let num = if image_size > tile_size {
        ((image_size - tile_size) as f64 / target).ceil() as usize + 1
    } else {
        1
    };
    if num == 1 {
        return vec![0];
    }
    let max_step = (image_size - tile_size) as f64 / (num - 1) as f64;
    (0..num)
        .map(|i| (max_step * i as f64).round() as usize)
        .collect()
}

/// 1-D Gaussian importance profile for one patch axis (sigma = len/8,
/// centre at len/2 - nnU-Net's `compute_gaussian`; the x10 scaling and
/// per-axis kernel normalizations cancel in the argmax and are omitted).
pub fn gauss_profile(len: usize) -> Vec<f32> {
    let sigma = len as f64 / 8.0;
    let center = (len / 2) as f64;
    (0..len)
        .map(|i| {
            let t = (i as f64 - center) / sigma;
            (-0.5 * t * t).exp() as f32
        })
        .collect()
}

/// MONAI `_get_scan_interval` + `dense_patch_slices` for one axis of a
/// (padded) image at least as long as the patch.
pub fn monai_starts(image: usize, patch: usize, overlap: f64) -> Vec<usize> {
    let interval = if patch == image {
        patch
    } else {
        ((patch as f64 * (1.0 - overlap)) as usize).max(1)
    };
    let num = image.div_ceil(interval);
    let scan = (0..num)
        .find(|d| d * interval + patch >= image)
        .map_or(1, |d| d + 1);
    (0..scan)
        .map(|i| {
            let s = i * interval;
            s - (s + patch).saturating_sub(image)
        })
        .collect()
}

/// MONAI's 1-D Gaussian (`compute_importance_map`, mode `gaussian`): centred
/// at (len-1)/2, sigma = `sigma_scale` x len.
pub fn monai_profile(len: usize, sigma_scale: f64) -> Vec<f32> {
    let sigma = sigma_scale * len as f64;
    (0..len)
        .map(|i| {
            // torch.arange in f32, then exp in f32.
            let x = (-(len as f32 - 1.0) / 2.0) + i as f32;
            (x * x / (-2.0 * (sigma as f32) * (sigma as f32))).exp()
        })
        .collect()
}

/// What a patch sees outside the volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    /// Zeros (nnU-Net's padding, MONAI's `constant`).
    Zero,
    /// The nearest edge voxel (MONAI's `replicate`).
    Replicate,
}

/// The windows, weights and padding of one sliding-window pass.
#[derive(Clone, Debug)]
pub struct WindowPlan {
    pub patch: [usize; 3],
    /// Front padding per axis: the volume starts at this index of the
    /// padded grid the window starts refer to.
    pub off: [usize; 3],
    /// Window start positions per axis, on the padded grid.
    pub starts: [Vec<usize>; 3],
    /// Weight per patch position, per axis; the weight of a voxel is the
    /// product, raised to at least `floor`.
    pub profiles: [Vec<f32>; 3],
    pub floor: f32,
    pub fill: Fill,
}

/// nnU-Net's plan: pad centred to the patch, steps of `step_frac`.
pub fn nnunet_plan(dims: [usize; 3], patch: [usize; 3], step_frac: f64) -> WindowPlan {
    let padded: [usize; 3] = std::array::from_fn(|a| dims[a].max(patch[a]));
    WindowPlan {
        patch,
        off: std::array::from_fn(|a| (padded[a] - dims[a]) / 2),
        starts: std::array::from_fn(|a| compute_steps(padded[a], patch[a], step_frac)),
        profiles: std::array::from_fn(|a| gauss_profile(patch[a])),
        floor: 0.0,
        fill: Fill::Zero,
    }
}

/// MONAI's `SlidingWindowInferer` plan (gaussian mode, sigma 0.125).
pub fn monai_plan(dims: [usize; 3], patch: [usize; 3], overlap: f64, fill: Fill) -> WindowPlan {
    let padded: [usize; 3] = std::array::from_fn(|a| dims[a].max(patch[a]));
    let profiles: [Vec<f32>; 3] = std::array::from_fn(|a| monai_profile(patch[a], 0.125));
    // The 3-D map's minimum is the product of the 1-D minima; MONAI clamps
    // the map to at least that or 1e-3, whichever is larger.
    let min: f32 = profiles
        .iter()
        .map(|p| p.iter().copied().fold(f32::INFINITY, f32::min))
        .product();
    WindowPlan {
        patch,
        off: std::array::from_fn(|a| (padded[a] - dims[a]) / 2),
        starts: std::array::from_fn(|a| monai_starts(padded[a], patch[a], overlap)),
        profiles,
        floor: min.max(1e-3),
        fill,
    }
}

/// Where [`InferHooks::forward_classes`] delivers a patch's logits: the
/// first class of a piece and the logits of its classes
/// `[n, p0, p1, p2]` (flattened, C-order), borrowed or handed over.
pub type ClassSink<'s> = dyn FnMut(usize, Cow<'_, [f32]>) -> Result<()> + 's;

/// Callbacks the sliding window needs from the caller.
pub trait InferHooks: Sync {
    /// Forward one patch `[1, p0, p1, p2]` (flattened, C-order) → logits
    /// `[classes, p0, p1, p2]` (flattened, C-order).
    fn forward(&self, patch: &[f32]) -> Result<Vec<f32>>;

    /// [`forward`](Self::forward), the logits handed to `sink` in pieces of
    /// consecutive classes, in class order, together every class once. A
    /// network whose classes are many can then compute and hand over a few
    /// at a time and never hold them all; the default hands over the whole.
    fn forward_classes(&self, patch: &[f32], sink: &mut ClassSink<'_>) -> Result<()> {
        sink(0, Cow::Owned(self.forward(patch)?))
    }

    /// True when the network runs on another device, so that computing the
    /// next patch while this thread adds up the last one is worth a thread
    /// (and a piece of logits in flight); see [`predict_plan`].
    fn overlaps(&self) -> bool {
        false
    }

    /// Called after each tile: `done` of `total`. Return false to cancel.
    fn tile_done(&self, done: usize, total: usize) -> bool;

    /// The network's last layer, when [`forward_classes`](Self::forward_classes)
    /// hands over that layer's input (`head.channels` channels: the
    /// decoder's features, one block per fold) rather than the logits: the
    /// feature ring of the module notes. `None`, the default: logits.
    fn head(&self) -> Option<&LinearHead> {
        None
    }
}

/// A 1×1×1 convolution applied to the summed features of a finished row:
/// `logits[c] = Σ_k w[c][k] · features[k] + b[c]`. A fold ensemble is one
/// head over the folds' features side by side, its weights the folds'
/// heads side by side and its bias their biases summed, which is the sum of
/// the folds' logits.
#[derive(Clone, Debug)]
pub struct LinearHead {
    /// `[classes][channels]`, row-major.
    pub w: Vec<f32>,
    /// `[classes]`.
    pub b: Vec<f32>,
    pub classes: usize,
    pub channels: usize,
}

impl LinearHead {
    /// The folds' heads `(w [classes][features], b [classes])` as one head
    /// over their features side by side.
    pub fn of_folds(heads: &[(&[f32], &[f32])], classes: usize, features: usize) -> LinearHead {
        let channels = heads.len() * features;
        let mut w = vec![0f32; classes * channels];
        let mut b = vec![0f32; classes];
        for (k, (hw, hb)) in heads.iter().enumerate() {
            for c in 0..classes {
                w[c * channels + k * features..c * channels + (k + 1) * features]
                    .copy_from_slice(&hw[c * features..(c + 1) * features]);
                b[c] += hb[c];
            }
        }
        LinearHead {
            w,
            b,
            classes,
            channels,
        }
    }
}

/// What becomes of the rows of the weighted sums as they are finished.
///
/// The volume is run strip by strip along axis 1 (one strip when memory
/// allows); within a strip, rows along axis 0 are handed over in order,
/// each once, as the weighted sums of the logits, `[classes][held][d2]`,
/// `held` the rows of axis 1 the strip holds (not divided by the sum of the
/// weights: see [`weight_sums`]).
pub trait RowOut {
    /// Rows of axis 1 a strip must hold past its own upper edge: 1 for an
    /// output that interpolates between neighbouring voxels, 0 otherwise.
    fn halo(&self) -> usize {
        0
    }

    /// A strip starts: it owns axis-1 rows `lo..hi` and holds `lo..held`
    /// (`held` is `hi` plus the halo, within the volume).
    fn start_strip(&mut self, lo: usize, hi: usize, held: usize) -> Result<()>;

    /// Row `r` of the strip is finished. `prev` is row `r - 1` of the same
    /// strip (`None` for row 0), still readable.
    fn row(&mut self, r: usize, cur: &[f32], prev: Option<&[f32]>) -> Result<()>;
}

/// The argmax of every row, on the model grid: what [`predict_plan`] returns.
pub struct ArgmaxOut {
    pub labels: Vec<u8>,
    dims: [usize; 3],
    classes: usize,
    strip: (usize, usize, usize),
}

impl ArgmaxOut {
    pub fn new(dims: [usize; 3], classes: usize) -> ArgmaxOut {
        ArgmaxOut {
            labels: vec![0u8; dims[0] * dims[1] * dims[2]],
            dims,
            classes,
            strip: (0, dims[1], dims[1]),
        }
    }
}

impl RowOut for ArgmaxOut {
    fn start_strip(&mut self, lo: usize, hi: usize, held: usize) -> Result<()> {
        self.strip = (lo, hi, held);
        Ok(())
    }

    fn row(&mut self, r: usize, cur: &[f32], _prev: Option<&[f32]>) -> Result<()> {
        let t = Instant::now();
        let [_, d1, d2] = self.dims;
        let (lo, hi, held) = self.strip;
        let plane = (held - lo) * d2;
        let own = (hi - lo) * d2;
        let dst = &mut self.labels[(r * d1 + lo) * d2..][..own];
        argmax_into(cur, self.classes, plane, dst);
        timing::add(Stage::Argmax, t);
        Ok(())
    }
}

/// The sum of the window weights at every index of each axis of the volume
/// (`dims`), under `plan`: the voxel at `(a, b, c)` weighs
/// `sums[0][a] · sums[1][b] · sums[2][c]`, because the windows form a grid
/// and the weight is a product of one profile per axis. Only true without a
/// floor (nnU-Net's plan; MONAI's clamps the product).
pub fn weight_sums(plan: &WindowPlan, dims: [usize; 3]) -> [Vec<f32>; 3] {
    debug_assert!(plan.floor == 0.0, "weight sums need a plan without a floor");
    std::array::from_fn(|a| {
        (0..dims[a])
            .map(|v| {
                let g = v + plan.off[a];
                plan.starts[a]
                    .iter()
                    .filter(|&&s| g >= s && g < s + plan.patch[a])
                    .map(|&s| plan.profiles[a][g - s] as f64)
                    .sum::<f64>() as f32
            })
            .collect()
    })
}

/// Memory the logit accumulator may take before the volume is split into
/// strips (bytes), on a machine with memory to spare.
pub const ACC_BUDGET: usize = 3 << 30;

/// The least the accumulator is given however short memory is: below this
/// the strips grow so many that the time, not the memory, decides.
const ACC_MIN_BUDGET: usize = 256 << 20;

/// The accumulator's budget for this run: [`ACC_BUDGET`], or a quarter of
/// the memory the system has free when that is less. A phone or tablet
/// with a few GB free (Android ends a program that takes too much, without
/// a word) gets strips where a workstation keeps one ring; a strip costs
/// time - the windows across a strip edge run once per strip - and never
/// changes the answer: every voxel sums the same windows in the same order.
pub fn acc_budget() -> usize {
    budget_for(available_memory())
}

fn budget_for(free: Option<u64>) -> usize {
    match free {
        Some(f) => usize::try_from(f / 4)
            .unwrap_or(usize::MAX)
            .clamp(ACC_MIN_BUDGET, ACC_BUDGET),
        None => ACC_BUDGET,
    }
}

/// Bytes the system could give this process now (`MemAvailable` on Linux
/// and Android, `ullAvailPhys` of `GlobalMemoryStatusEx` on Windows);
/// `None` where it does not say.
pub fn available_memory() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        mem_available(&std::fs::read_to_string("/proc/meminfo").ok()?)
    }
    #[cfg(windows)]
    {
        windows_available_phys()
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
    {
        None
    }
}

/// Physical memory free now on Windows, from kernel32's
/// `GlobalMemoryStatusEx`: declared here rather than through a bindings
/// crate, for the one call. The struct is `MEMORYSTATUSEX` as the SDK
/// lays it out; `dwLength` must hold its size before the call.
#[cfg(windows)]
fn windows_available_phys() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut m = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    // SAFETY: `m` is a live, correctly sized MEMORYSTATUSEX with its length
    // set, which is all the call reads; it writes only into `m`.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) };
    (ok != 0 && m.avail_phys > 0).then_some(m.avail_phys)
}

/// `MemAvailable` of a `/proc/meminfo` text, in bytes. Only Linux and
/// Android have the file; the parser is tested everywhere.
#[cfg(any(target_os = "linux", target_os = "android", test))]
fn mem_available(meminfo: &str) -> Option<u64> {
    meminfo
        .lines()
        .find(|l| l.starts_with("MemAvailable:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|kb| kb.parse::<u64>().ok())
        .map(|kb| kb * 1024)
}

/// Run nnU-Net sliding-window inference over a resampled volume.
///
/// * `vol` - raw values on the model grid, layout `[d0][d1][d2]`, normalized
///   here with `cfg`'s constants.
/// * returns per-voxel argmax labels (local class indices) on the same grid.
pub fn predict(
    vol: &[f32],
    dims: [usize; 3],
    classes: usize,
    cfg: &ModelConfig,
    step_frac: f64,
    hooks: &dyn InferHooks,
) -> Result<Vec<u8>> {
    let mut out = ArgmaxOut::new(dims, classes);
    let plan = nnunet_plan(dims, cfg.patch_size, step_frac);
    predict_into(vol, dims, classes, cfg, &plan, hooks, &mut out)?;
    Ok(out.labels)
}

/// [`predict`] under `plan` (nnU-Net's, [`nnunet_plan`]), the finished rows
/// handed to `out` rather than reduced to their argmax.
pub fn predict_into(
    vol: &[f32],
    dims: [usize; 3],
    classes: usize,
    cfg: &ModelConfig,
    plan: &WindowPlan,
    hooks: &dyn InferHooks,
    out: &mut dyn RowOut,
) -> Result<()> {
    let t = Instant::now();
    let normalized = normalize(vol, cfg);
    timing::add(Stage::Normalize, t);
    predict_plan_into(&normalized, dims, classes, plan, acc_budget(), hooks, out)
}

/// The volume clipped and normalized with `cfg`'s constants.
pub fn normalize(vol: &[f32], cfg: &ModelConfig) -> Vec<f32> {
    let inv_std = 1.0 / cfg.std.max(1e-8);
    vol.par_iter()
        .map(|&v| (v.clamp(cfg.clip_lo, cfg.clip_hi) - cfg.mean) * inv_std)
        .collect()
}

/// Run a sliding-window pass described by `plan` over an already
/// normalized volume; per-voxel argmax labels on the same grid.
pub fn predict_plan(
    vol: &[f32],
    dims: [usize; 3],
    classes: usize,
    plan: &WindowPlan,
    budget: usize,
    hooks: &dyn InferHooks,
) -> Result<Vec<u8>> {
    let mut out = ArgmaxOut::new(dims, classes);
    predict_plan_into(vol, dims, classes, plan, budget, hooks, &mut out)?;
    Ok(out.labels)
}

/// [`predict_plan`], the finished rows handed to `out`.
pub fn predict_plan_into(
    vol: &[f32],
    dims: [usize; 3],
    classes: usize,
    plan: &WindowPlan,
    budget: usize,
    hooks: &dyn InferHooks,
    out: &mut dyn RowOut,
) -> Result<()> {
    let [_, d1, d2] = dims;
    let [p0, p1, p2] = plan.patch;
    if classes > u8::MAX as usize + 1 {
        bail!("too many classes for u8 labels");
    }
    // What the ring holds per voxel: the classes, or the features the head
    // reads.
    let head = hooks.head();
    let channels = match head {
        Some(h) => {
            if h.classes != classes || h.w.len() != h.classes * h.channels {
                bail!(
                    "the head maps {} channels to {} classes, expected {classes}",
                    h.channels,
                    h.classes
                );
            }
            if plan.floor != 0.0 {
                bail!("a feature ring needs window weights without a floor");
            }
            h.channels
        }
        None => classes,
    };
    let halo = out.halo();
    // Strip height along axis 1 that keeps the ring within the budget.
    let per_row = channels * (p0 + 1) * d2 * std::mem::size_of::<f32>();
    let strip = (budget / per_row.max(1))
        .saturating_sub(halo)
        .clamp(1, d1.max(1));
    // Each strip: the rows it owns and the rows it holds (with the halo).
    let strips: Vec<(usize, usize, usize)> = (0..d1)
        .step_by(strip)
        .map(|lo| {
            let hi = (lo + strip).min(d1);
            (lo, hi, (hi + halo).min(d1))
        })
        .collect();
    // Which windows cross each strip's held rows (by their axis-1 start).
    let crosses = |s1: usize, (lo, _, held): (usize, usize, usize)| -> bool {
        let v_lo = s1.saturating_sub(plan.off[1]);
        let v_hi = (s1 + p1).saturating_sub(plan.off[1]).min(d1);
        v_lo < held && v_hi > lo
    };

    // Every tile, in the order the windows run: by strip, then along the
    // three axes. The accumulation below follows this order, so every
    // voxel adds its windows in the same order however they are computed.
    let order: Vec<(usize, [usize; 3])> = strips
        .iter()
        .enumerate()
        .flat_map(|(si, &st)| {
            let s1s: Vec<usize> = plan.starts[1]
                .iter()
                .copied()
                .filter(|&s1| crosses(s1, st))
                .collect();
            plan.starts[0].iter().flat_map(move |&s0| {
                let s1s = s1s.clone();
                s1s.into_iter()
                    .flat_map(move |s1| plan.starts[2].iter().map(move |&s2| (si, [s0, s1, s2])))
            })
        })
        .collect();
    let sums = head.map(|_| weight_sums(plan, dims));
    let ring = Ring {
        strips: &strips,
        dims,
        channels,
        plan,
        hooks,
        head: head.zip(sums.as_ref()),
    };
    if hooks.overlaps() && order.len() > 1 {
        // The network runs elsewhere: a second thread extracts and forwards
        // the windows in order and sends their logits over, at most two
        // pieces ahead, while this one adds up the last.
        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<(usize, Vec<f32>)>>(2);
            let order_ref = &order;
            scope.spawn(move || {
                let mut patch = vec![0f32; p0 * p1 * p2];
                for &(_, origin) in order_ref {
                    let t = Instant::now();
                    extract_patch(vol, dims, plan, origin, &mut patch);
                    timing::add(Stage::Extract, t);
                    let t = Instant::now();
                    let mut in_sink = 0u64;
                    let sent = hooks.forward_classes(&patch, &mut |c0, piece| {
                        let ts = Instant::now();
                        let r = tx
                            .send(Ok((c0, piece.into_owned())))
                            .map_err(|_| anyhow!("the run stopped"));
                        in_sink += ts.elapsed().as_nanos() as u64;
                        r
                    });
                    timing::add_ns(
                        Stage::Forward,
                        (t.elapsed().as_nanos() as u64).saturating_sub(in_sink),
                    );
                    if let Err(e) = sent {
                        // The receiver gone means the run was stopped there;
                        // anything else is the network's error to report.
                        let _ = tx.send(Err(e));
                        return;
                    }
                }
            });
            let next = || -> Result<(usize, Vec<f32>)> {
                let t = Instant::now();
                let r = rx
                    .recv()
                    .map_err(|_| anyhow!("the inference thread stopped"))?;
                timing::add(Stage::Wait, t);
                r
            };
            ring.run(&order, out, &mut |_, _, take| {
                let mut seen = 0;
                while seen < channels {
                    let (c0, piece) = next()?;
                    let n = piece.len() / (p0 * p1 * p2).max(1);
                    take(c0, Cow::Owned(piece))?;
                    seen += n.max(1);
                }
                Ok(())
            })
        })?;
    } else {
        let mut patch = vec![0f32; p0 * p1 * p2];
        ring.run(&order, out, &mut |origin, _, take| {
            let t = Instant::now();
            extract_patch(vol, dims, plan, origin, &mut patch);
            timing::add(Stage::Extract, t);
            let t = Instant::now();
            let mut in_sink = 0u64;
            let r = hooks.forward_classes(&patch, &mut |c0, piece| {
                let ts = Instant::now();
                let r = take(c0, piece);
                in_sink += ts.elapsed().as_nanos() as u64;
                r
            });
            timing::add_ns(
                Stage::Forward,
                (t.elapsed().as_nanos() as u64).saturating_sub(in_sink),
            );
            r
        })?;
    }
    Ok(())
}

/// Where the logits of tile `origin` (of strip index `strip`) come from:
/// handed, piece by piece, to `take`.
type TileSource<'a> = dyn FnMut([usize; 3], usize, &mut dyn FnMut(usize, Cow<'_, [f32]>) -> Result<()>) -> Result<()>
    + 'a;

/// The accumulation over the tiles: a ring per strip, rows handed to a
/// [`RowOut`] as soon as no later window reaches them.
struct Ring<'a> {
    /// `(lo, hi, held)` per strip (see [`RowOut::start_strip`]).
    strips: &'a [(usize, usize, usize)],
    dims: [usize; 3],
    /// Values per voxel in the ring: the classes, or the head's channels.
    channels: usize,
    plan: &'a WindowPlan,
    hooks: &'a dyn InferHooks,
    /// The feature ring's head and the weight sums of the volume's axes.
    head: Option<(&'a LinearHead, &'a [Vec<f32>; 3])>,
}

impl Ring<'_> {
    fn run(
        &self,
        order: &[(usize, [usize; 3])],
        out: &mut dyn RowOut,
        source: &mut TileSource<'_>,
    ) -> Result<()> {
        let [d0, _, d2] = self.dims;
        let [p0, p1, p2] = self.plan.patch;
        let plan = self.plan;
        let channels = self.channels;
        let ppp = p0 * p1 * p2;
        let total_tiles = order.len();
        let mut done_tiles = 0usize;
        let mut tiles = order.iter().peekable();
        // One slot more than the patch is tall: the last finished row stays
        // put until the next one is finished (see the module notes).
        let win = p0 + 1;
        for (si, &(lo, hi, held)) in self.strips.iter().enumerate() {
            let plane = (held - lo) * d2;
            let slot_len = channels * plane;
            let mut acc = vec![0f32; win * slot_len];
            // The feature ring's logits of the last two rows, in turn.
            let classes = self.head.map_or(0, |(h, _)| h.classes);
            let mut logits = [vec![0f32; classes * plane], vec![0f32; classes * plane]];
            out.start_strip(lo, hi, held)?;
            let mut finalized = 0usize;
            let mut finalize = |acc: &mut [f32], to: usize, finalized: &mut usize| -> Result<()> {
                while *finalized < to {
                    let r = *finalized;
                    let slot = |r: usize| (r % win) * slot_len;
                    match self.head {
                        None => {
                            let (a, b) = (slot(r), r.checked_sub(1).map(slot));
                            let cur = &acc[a..a + slot_len];
                            let prev = b.map(|b| &acc[b..b + slot_len]);
                            out.row(r, cur, prev)?;
                        }
                        Some((head, sums)) => {
                            let t = Instant::now();
                            let [even, odd] = &mut logits;
                            let (cur, prev) = if r.is_multiple_of(2) {
                                (even, odd)
                            } else {
                                (odd, even)
                            };
                            let a = slot(r);
                            apply_head(
                                head,
                                &acc[a..a + slot_len],
                                plane,
                                sums,
                                r,
                                (lo, held),
                                cur,
                            );
                            timing::add(Stage::RingHead, t);
                            out.row(r, &cur[..], (r > 0).then_some(&prev[..]))?;
                        }
                    }
                    // Row r-1 is read for the last time: its slot is zeroed
                    // for the row that comes into it.
                    if let Some(b) = r.checked_sub(1).map(slot) {
                        acc[b..b + slot_len]
                            .par_chunks_mut(1 << 16)
                            .for_each(|c| c.fill(0.0));
                    }
                    *finalized += 1;
                }
                Ok(())
            };
            while let Some(&&(tsi, origin)) = tiles.peek() {
                if tsi != si {
                    break;
                }
                tiles.next();
                let [s0, s1, s2] = origin;
                // Rows strictly below this tile row's start receive no more writes.
                let tile_lo = s0.saturating_sub(plan.off[0]).min(d0);
                finalize(&mut acc, tile_lo, &mut finalized)?;
                let tile = Tile {
                    origin: [s0, s1, s2],
                    off: plan.off,
                    dims: self.dims,
                    patch: plan.patch,
                    classes: channels,
                    rows: (lo, held),
                };
                let mut seen = 0usize;
                let acc_ptr = SendPtr(acc.as_mut_ptr());
                source(origin, si, &mut |c0, piece| {
                    if piece.len() % ppp.max(1) != 0 || c0 != seen {
                        bail!(
                            "model returned logits for classes from {c0} ({} values), expected from {seen}",
                            piece.len()
                        );
                    }
                    let n = piece.len() / ppp.max(1);
                    if c0 + n > channels {
                        bail!("model returned {} classes, expected {channels}", c0 + n);
                    }
                    let t = Instant::now();
                    (0..p0).into_par_iter().for_each(|pz| {
                        let z = s0 + pz;
                        if z < plan.off[0] || z >= plan.off[0] + d0 {
                            return;
                        }
                        let slot = (z - plan.off[0]) % win;
                        // SAFETY: each pz maps to its own ring slot (the
                        // patch is at most `win - 1` rows tall), so the
                        // slices written in parallel are disjoint.
                        let acc = unsafe {
                            std::slice::from_raw_parts_mut(
                                acc_ptr.get().add(slot * slot_len),
                                slot_len,
                            )
                        };
                        tile.accumulate_row(
                            acc,
                            &piece,
                            c0..c0 + n,
                            pz,
                            plan.profiles[0][pz],
                            &plan.profiles[1],
                            &plan.profiles[2],
                            plan.floor,
                        );
                    });
                    timing::add(Stage::Accumulate, t);
                    seen += n;
                    Ok(())
                })?;
                timing::tile();
                if seen != channels {
                    bail!("model returned {seen} classes, expected {channels}");
                }
                done_tiles += 1;
                if !self.hooks.tile_done(done_tiles, total_tiles) {
                    bail!("cancelled");
                }
            }
            finalize(&mut acc, d0, &mut finalized)?;
        }
        Ok(())
    }
}

/// The logit sums of one finished row of a feature ring:
/// `logits[c][v] = Σ_k w[c][k] · features[k][v] + b[c] · W(v)`, `W(v)` the
/// sum of the window weights at voxel `v`, so the row is the one a ring of
/// logits would have held (the bias was added once per window, with the
/// window's weight). `features` is `[channels][plane]`, `plane` the held
/// rows `rows` of axis 1 times `d2`, at row `r` of axis 0.
#[allow(clippy::too_many_arguments)]
fn apply_head(
    head: &LinearHead,
    features: &[f32],
    plane: usize,
    sums: &[Vec<f32>; 3],
    r: usize,
    rows: (usize, usize),
    logits: &mut [f32],
) {
    let (m, k, n) = (head.classes, head.channels, plane);
    debug_assert_eq!(features.len(), k * n);
    debug_assert_eq!(logits.len(), m * n);
    // SAFETY: the three buffers are row-major `[m][k]`, `[k][n]` and
    // `[m][n]`, as long as the strides say, and `logits` is not aliased.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            logits.as_mut_ptr(),
            1,
            n as isize,
            false,
            head.w.as_ptr(),
            1,
            k as isize,
            features.as_ptr(),
            1,
            n as isize,
            0.0f32,
            1.0f32,
            false,
            false,
            false,
            crate::nn::linalg::parallelism(),
        );
    }
    let w0 = sums[0][r];
    let (lo, held) = rows;
    // The weight sum of each voxel of the plane, once for every class.
    let wsum: Vec<f32> = (lo..held)
        .flat_map(|y| {
            let wy = w0 * sums[1][y];
            sums[2].iter().map(move |&wx| wy * wx)
        })
        .collect();
    debug_assert_eq!(wsum.len(), n);
    logits
        .par_chunks_mut(n)
        .zip(head.b.par_iter())
        .for_each(|(row, &b)| {
            for (l, &w) in row.iter_mut().zip(&wsum) {
                *l += b * w;
            }
        });
}

/// The class with the largest sum at each voxel of one accumulator row
/// (`[classes][plane]`), for the first `out.len()` voxels; the first such
/// class on a tie, as a scan in class order that replaces only on `>`
/// gives. The running best is kept per voxel and the classes are read one
/// after another, each a contiguous stretch, rather than all the classes
/// of one voxel at a stride of a plane; pieces of the row run in parallel.
fn argmax_into(acc: &[f32], classes: usize, plane: usize, out: &mut [u8]) {
    const PIECE: usize = 4096;
    out.par_chunks_mut(PIECE).enumerate().for_each(|(i, best)| {
        let v0 = i * PIECE;
        let mut best_v = vec![f32::NEG_INFINITY; best.len()];
        best.fill(0);
        for c in 0..classes {
            let row = &acc[c * plane + v0..][..best.len()];
            for ((b, bv), &a) in best.iter_mut().zip(best_v.iter_mut()).zip(row) {
                if a > *bv {
                    *bv = a;
                    *b = c as u8;
                }
            }
        }
    });
}

#[cfg(test)]
fn argmax_row(acc: &[f32], classes: usize, plane: usize) -> Vec<u8> {
    let mut out = vec![0u8; plane];
    argmax_into(acc, classes, plane, &mut out);
    out
}

/// Copy the patch at padded-grid `origin` out of the volume, filling
/// what lies outside it as the plan says.
fn extract_patch(
    vol: &[f32],
    dims: [usize; 3],
    plan: &WindowPlan,
    origin: [usize; 3],
    patch: &mut [f32],
) {
    let [d0, d1, d2] = dims;
    let [_, p1, p2] = plan.patch;
    let off = plan.off;
    let plane = d1 * d2;
    let at = |idx: usize, a: usize, n: usize| -> Option<usize> {
        let v = idx as isize - off[a] as isize;
        if v >= 0 && (v as usize) < n {
            Some(v as usize)
        } else {
            match plan.fill {
                Fill::Zero => None,
                Fill::Replicate => Some(v.clamp(0, n as isize - 1) as usize),
            }
        }
    };
    patch
        .par_chunks_mut(p1 * p2)
        .enumerate()
        .for_each(|(pz, prow)| {
            let Some(z) = at(origin[0] + pz, 0, d0) else {
                prow.fill(0.0);
                return;
            };
            for py in 0..p1 {
                let dst = &mut prow[py * p2..(py + 1) * p2];
                let Some(y) = at(origin[1] + py, 1, d1) else {
                    dst.fill(0.0);
                    continue;
                };
                let row = z * plane + y * d2;
                for (px, d) in dst.iter_mut().enumerate() {
                    *d = match at(origin[2] + px, 2, d2) {
                        Some(x) => vol[row + x],
                        None => 0.0,
                    };
                }
            }
        });
}

/// Where one tile sits: its corner on the padded grid, the padding, the
/// volume, the patch, and the rows of axis 1 the current strip keeps.
struct Tile {
    origin: [usize; 3],
    off: [usize; 3],
    dims: [usize; 3],
    patch: [usize; 3],
    classes: usize,
    rows: (usize, usize),
}

impl Tile {
    /// The patch indices along `axis` that land inside the volume (and,
    /// on axis 1, inside the strip).
    fn inside(&self, axis: usize) -> std::ops::Range<usize> {
        let (vol_lo, vol_hi) = if axis == 1 {
            self.rows
        } else {
            (0, self.dims[axis])
        };
        let lo = (self.off[axis] + vol_lo).saturating_sub(self.origin[axis]);
        let hi = (self.off[axis] + vol_hi)
            .saturating_sub(self.origin[axis])
            .min(self.patch[axis]);
        lo..hi.max(lo)
    }

    /// Add patch row `pz` of the tile's logits, weighted, into its
    /// accumulator row `acc` (`[classes][strip rows * d2]`).
    ///
    /// The part of each patch row inside the volume is worked out once, not
    /// tested voxel by voxel, which leaves the inner loop a plain
    /// multiply-add over three slices that the compiler vectorizes. With no
    /// floor every voxel gets exactly `acc += logit * (w0 * g1) * g2`, in
    /// that order, so the sums are the ones the per-voxel loop made to the
    /// bit; with one, the weight `max(w0 * g1 * g2, floor)` is formed first.
    ///
    /// `logits` holds the classes `classes` only (`[n][p0][p1][p2]`); `acc`
    /// holds every class.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_row(
        &self,
        acc: &mut [f32],
        logits: &[f32],
        classes: std::ops::Range<usize>,
        pz: usize,
        w0: f32,
        g1: &[f32],
        g2: &[f32],
        floor: f32,
    ) {
        let [p0, p1, p2] = self.patch;
        let [_, _, d2] = self.dims;
        debug_assert!(classes.end <= self.classes);
        let strip_lo = self.rows.0;
        let plane = (self.rows.1 - self.rows.0) * d2;
        let (ys, xs) = (self.inside(1), self.inside(2));
        if xs.is_empty() {
            return;
        }
        let g2 = &g2[xs.clone()];
        // The first volume column the patch row covers.
        let x0 = self.origin[2] + xs.start - self.off[2];
        let mut w = vec![0f32; xs.len()];
        for c in classes.clone() {
            let lbase = (((c - classes.start) * p0) + pz) * p1 * p2;
            let abase = c * plane;
            for py in ys.clone() {
                let wy = w0 * g1[py];
                let y = self.origin[1] + py - self.off[1] - strip_lo;
                let arow = &mut acc[abase + y * d2 + x0..][..xs.len()];
                let lrow = &logits[lbase + py * p2 + xs.start..][..xs.len()];
                if floor > 0.0 {
                    for (wv, &g) in w.iter_mut().zip(g2) {
                        *wv = (wy * g).max(floor);
                    }
                    for ((a, &l), &wv) in arow.iter_mut().zip(lrow).zip(&w) {
                        *a += l * wv;
                    }
                } else {
                    for ((a, &l), &g) in arow.iter_mut().zip(lrow).zip(g2) {
                        *a += l * wy * g;
                    }
                }
            }
        }
    }
}

/// Wrapper making a raw pointer Sync for the disjoint-row parallel loop.
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    /// Method (not field) access, so closures capture the whole wrapper.
    fn get(&self) -> *mut f32 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_match_nnunet() {
        // Reference values computed with nnunetv2's
        // compute_steps_for_sliding_window.
        assert_eq!(compute_steps(112, 112, 0.8), vec![0]);
        assert_eq!(compute_steps(167, 112, 0.8), vec![0, 55]);
        assert_eq!(compute_steps(300, 112, 0.8), vec![0, 63, 125, 188]);
        assert_eq!(compute_steps(128, 128, 0.5), vec![0]);
        assert_eq!(compute_steps(200, 128, 0.5), vec![0, 36, 72]);
    }

    #[test]
    fn starts_match_monai() {
        // monai.data.utils.dense_patch_slices with _get_scan_interval.
        assert_eq!(monai_starts(96, 96, 0.25), vec![0]);
        assert_eq!(monai_starts(200, 96, 0.25), vec![0, 72, 104]);
        assert_eq!(monai_starts(133, 96, 0.625), vec![0, 36, 37]);
        assert_eq!(
            monai_starts(512, 160, 0.625),
            vec![0, 60, 120, 180, 240, 300, 352]
        );
        let g = monai_profile(4, 0.125);
        assert!((g[0] - g[3]).abs() < 1e-7 && (g[1] - g[2]).abs() < 1e-7 && g[1] > g[0]);
    }

    /// The accumulate loop as it was: every voxel of the patch tested
    /// against the volume on its own.
    #[allow(clippy::too_many_arguments)]
    fn accumulate_row_per_voxel(
        acc: &mut [f32],
        logits: &[f32],
        t: &Tile,
        pz: usize,
        w0: f32,
        g1: &[f32],
        g2: &[f32],
    ) {
        let [_, s1, s2] = t.origin;
        let [p0, p1, p2] = t.patch;
        let [_, d1, d2] = t.dims;
        let off = t.off;
        let plane = d1 * d2;
        for c in 0..t.classes {
            let lbase = ((c * p0) + pz) * p1 * p2;
            let abase = c * plane;
            for (py, g1v) in g1.iter().enumerate() {
                let y = s1 + py;
                if y < off[1] || y >= off[1] + d1 {
                    continue;
                }
                let wy = w0 * g1v;
                let arow = abase + (y - off[1]) * d2;
                let lrow = lbase + py * p2;
                for px in 0..p2 {
                    let x = s2 + px;
                    if x < off[2] || x >= off[2] + d2 {
                        continue;
                    }
                    acc[arow + (x - off[2])] += logits[lrow + px] * wy * g2[px];
                }
            }
        }
    }

    #[test]
    fn the_accumulate_row_adds_what_the_per_voxel_loop_added() {
        // A patch wider than the volume on one axis (padding on both sides)
        // and narrower on the other, at several tile positions.
        let classes = 3;
        let patch = [4, 7, 9];
        let g0 = gauss_profile(patch[0]);
        let g1 = gauss_profile(patch[1]);
        let g2 = gauss_profile(patch[2]);
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let logits: Vec<f32> = (0..classes * patch[0] * patch[1] * patch[2])
            .map(|_| rand())
            .collect();
        for (dims, off, origin) in [
            ([4, 12, 5], [0, 0, 2], [0, 0, 0]),
            ([4, 12, 5], [0, 0, 2], [0, 5, 0]),
            ([4, 20, 30], [0, 0, 0], [0, 13, 21]),
            ([4, 5, 30], [0, 1, 0], [0, 0, 11]),
        ] {
            let t = Tile {
                origin,
                off,
                dims,
                patch,
                classes,
                rows: (0, dims[1]),
            };
            let plane = dims[1] * dims[2];
            let start: Vec<f32> = (0..classes * plane).map(|_| rand()).collect();
            for (pz, &w0) in g0.iter().enumerate() {
                let mut a = start.clone();
                let mut b = start.clone();
                t.accumulate_row(&mut a, &logits, 0..classes, pz, w0, &g1, &g2, 0.0);
                accumulate_row_per_voxel(&mut b, &logits, &t, pz, w0, &g1, &g2);
                let (a, b): (Vec<u32>, Vec<u32>) = (
                    a.iter().map(|v| v.to_bits()).collect(),
                    b.iter().map(|v| v.to_bits()).collect(),
                );
                assert_eq!(a, b, "dims {dims:?} origin {origin:?} row {pz}");
            }
        }
    }

    #[test]
    fn gaussian_profile_shape() {
        let g = gauss_profile(112);
        assert!((g[56] - 1.0).abs() < 1e-6); // center at len/2
        assert!(g[0] < g[28] && g[28] < g[56]);
        assert!(g[111] < g[56]);
    }

    /// A fake model: class 1 wherever the patch value > 0.5.
    struct Threshold;
    impl InferHooks for Threshold {
        fn forward(&self, patch: &[f32]) -> Result<Vec<f32>> {
            let mut out = vec![0f32; 2 * patch.len()];
            for (i, v) in patch.iter().enumerate() {
                out[i] = 1.0 - v; // class 0 logit
                out[patch.len() + i] = *v; // class 1 logit
            }
            Ok(out)
        }
        fn tile_done(&self, _d: usize, _t: usize) -> bool {
            true
        }
    }

    fn block_volume() -> (Vec<f32>, [usize; 3]) {
        // bigger than the patch in axis 0, smaller in axis 2 (padding)
        let dims = [20, 8, 6];
        let mut vol = vec![0f32; 20 * 8 * 6];
        for z in 5..15 {
            for y in 2..6 {
                for x in 1..5 {
                    vol[(z * 8 + y) * 6 + x] = 1.0;
                }
            }
        }
        (vol, dims)
    }

    fn expect_block(labels: &[u8]) {
        for z in 0..20 {
            for y in 0..8 {
                for x in 0..6 {
                    let expect =
                        ((5..15).contains(&z) && (2..6).contains(&y) && (1..5).contains(&x)) as u8;
                    assert_eq!(labels[(z * 8 + y) * 6 + x], expect, "at {z},{y},{x}");
                }
            }
        }
    }

    /// The sliding window covers every voxel and the argmax label lands
    /// where the "model" put it - under nnU-Net's plan, MONAI's, and with
    /// the volume cut into strips.
    #[test]
    fn the_budget_follows_free_memory_within_its_bounds() {
        assert_eq!(budget_for(None), ACC_BUDGET);
        assert_eq!(budget_for(Some(64 << 30)), ACC_BUDGET, "a workstation");
        assert_eq!(budget_for(Some(3 << 30)), 768 << 20, "a tablet");
        assert_eq!(
            budget_for(Some(100 << 20)),
            ACC_MIN_BUDGET,
            "nearly nothing"
        );
        let meminfo = "MemTotal:        7660000 kB\nMemFree:          812344 kB\n\
                       MemAvailable:    3145728 kB\nBuffers:            1024 kB\n";
        assert_eq!(mem_available(meminfo), Some(3 << 30));
        assert_eq!(mem_available("MemTotal: 1 kB\n"), None);
    }

    /// Windows says how much memory is free: something, and no more than
    /// a machine could have.
    #[cfg(windows)]
    #[test]
    fn windows_reports_free_memory() {
        let free = available_memory().expect("GlobalMemoryStatusEx");
        assert!(free > 16 << 20 && free < 1 << 50, "{free}");
    }

    /// A fake model with four classes whose logits depend on position and
    /// value, handed over in pieces of `piece` classes, on this thread or
    /// (`overlap`) from the look-ahead one.
    struct Pieces {
        piece: usize,
        overlap: bool,
    }
    impl InferHooks for Pieces {
        fn forward(&self, patch: &[f32]) -> Result<Vec<f32>> {
            let n = patch.len();
            let mut out = vec![0f32; 4 * n];
            for (i, v) in patch.iter().enumerate() {
                for c in 0..4 {
                    out[c * n + i] =
                        (v * (c as f32 + 0.5) + (i % 7) as f32 * 0.01 * c as f32).sin();
                }
            }
            Ok(out)
        }
        fn forward_classes(&self, patch: &[f32], sink: &mut ClassSink<'_>) -> Result<()> {
            let all = self.forward(patch)?;
            let n = patch.len();
            let mut c0 = 0;
            while c0 < 4 {
                let k = self.piece.min(4 - c0);
                sink(c0, Cow::Borrowed(&all[c0 * n..(c0 + k) * n]))?;
                c0 += k;
            }
            Ok(())
        }
        fn overlaps(&self) -> bool {
            self.overlap
        }
        fn tile_done(&self, _d: usize, _t: usize) -> bool {
            true
        }
    }

    #[test]
    fn pieces_of_classes_and_the_look_ahead_thread_change_nothing() {
        let dims = [11, 9, 13];
        let vol: Vec<f32> = (0..dims[0] * dims[1] * dims[2])
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let plan = nnunet_plan(dims, [6, 6, 6], 0.5);
        let whole = predict_plan(&vol, dims, 4, &plan, ACC_BUDGET, &Threshold4).unwrap();
        for (piece, overlap) in [(4, false), (1, false), (3, false), (2, true), (4, true)] {
            for budget in [ACC_BUDGET, 4 * 6 * dims[2] * 4 * 2] {
                let got =
                    predict_plan(&vol, dims, 4, &plan, budget, &Pieces { piece, overlap }).unwrap();
                assert_eq!(
                    got, whole,
                    "pieces of {piece}, overlap {overlap}, budget {budget}"
                );
            }
        }
        // A model that hands over the wrong number of classes is an error,
        // on either thread.
        for overlap in [false, true] {
            assert!(predict_plan(
                &vol,
                dims,
                5,
                &plan,
                ACC_BUDGET,
                &Pieces { piece: 2, overlap }
            )
            .is_err());
        }
    }

    /// [`Pieces`] as one whole forward pass.
    struct Threshold4;
    impl InferHooks for Threshold4 {
        fn forward(&self, patch: &[f32]) -> Result<Vec<f32>> {
            Pieces {
                piece: 4,
                overlap: false,
            }
            .forward(patch)
        }
        fn tile_done(&self, _d: usize, _t: usize) -> bool {
            true
        }
    }

    #[test]
    fn the_streamed_argmax_is_the_per_voxel_one() {
        let (classes, plane) = (5usize, 37usize);
        let mut acc: Vec<f32> = (0..classes * plane)
            .map(|i| ((i * 13) % 7) as f32 - 3.0)
            .collect();
        // Ties, a NaN and infinities.
        acc[2] = f32::NAN;
        acc[plane + 3] = f32::INFINITY;
        acc[4 * plane + 3] = f32::INFINITY;
        acc[2 * plane + 5] = f32::NEG_INFINITY;
        let got = argmax_row(&acc, classes, plane);
        for (v, &g) in got.iter().enumerate() {
            let mut best = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for c in 0..classes {
                let a = acc[c * plane + v];
                if a > best_v {
                    best_v = a;
                    best = c;
                }
            }
            assert_eq!(g as usize, best, "voxel {v}");
        }
    }

    #[test]
    fn sliding_window_covers_and_labels() {
        let cfg = ModelConfig {
            arch: crate::autoseg::config::Arch::PlainConv,
            conv_bias: true,
            norm: crate::autoseg::config::Norm::Ct,
            patch_size: [8, 8, 8],
            spacing: [3.0, 3.0, 3.0],
            features: vec![],
            kernels: vec![],
            strides: vec![],
            n_conv_per_stage: vec![],
            n_conv_per_stage_decoder: vec![],
            decoder_kernels: vec![],
            clip_lo: -1.0,
            clip_hi: 1.0,
            mean: 0.0,
            std: 1.0,
        };
        let (vol, dims) = block_volume();
        expect_block(&predict(&vol, dims, 2, &cfg, 0.5, &Threshold).unwrap());
        let plan = monai_plan(dims, [8, 8, 8], 0.25, Fill::Replicate);
        expect_block(&predict_plan(&vol, dims, 2, &plan, ACC_BUDGET, &Threshold).unwrap());
        // A budget of one row of axis 1 per strip: eight strips.
        let tiny = 2 * 8 * dims[2] * 4;
        let plan = nnunet_plan(dims, [8, 8, 8], 0.5);
        expect_block(&predict_plan(&vol, dims, 2, &plan, tiny, &Threshold).unwrap());
    }
}
