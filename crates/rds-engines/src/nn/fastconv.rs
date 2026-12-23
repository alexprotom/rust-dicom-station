//! Convolutions for the networks written against `burn`, with the CPU
//! backend routed through the im2col + SIMD GEMM kernels of
//! [`crate::autoseg::cpu`].
//!
//! burn's pure-Rust `ndarray` backend convolves an order of magnitude more
//! slowly than those kernels (lungmask's 2-D U-Net ran at about 1.5
//! GFLOP/s through it, minutes per slice stack instead of seconds). The
//! networks stay generic over the backend; only these calls look at which
//! one they were given, and on the CPU backend move the tensors' data
//! through the GEMM kernels and back. On the GPU the 3-D convolutions are
//! im2col and burn's matmul ([`conv3d_gemm`], which the nnU-Net family's
//! `autoseg/gpu.rs` runs on too), a multiple faster than burn's own direct
//! kernels; the 2-D and 1 x 1 x 1 ones are burn's.
//!
//! The weights are a [`Kernel`]: on the CPU backend the plain values the
//! kernels read, so that no call copies them out of a burn tensor (on
//! CT-FM that was 350 MB per window), on another backend the device
//! tensor. A batch of one, the case of every 3-D network here, goes into
//! and out of the kernels without a copy of its activations either.

use std::any::TypeId;
use std::borrow::Cow;

use burn::tensor::backend::Backend;
use burn::tensor::module::{conv2d as burn_conv2d, conv3d as burn_conv3d, conv_transpose3d};
use burn::tensor::ops::{ConvOptions, ConvTransposeOptions, PadMode};
use burn::tensor::{Int, Slice, Tensor, TensorData};

use crate::autoseg::cpu::{self, conv3d_padded, Act};

/// Is `B` the CPU backend the engines use?
pub(crate) fn is_cpu<B: Backend>() -> bool {
    TypeId::of::<B>() == TypeId::of::<crate::medsam2::engine::Cpu>()
}

/// A convolution's weights (or biases): the values themselves on the CPU
/// backend, a tensor on any other.
pub enum Kernel<B: Backend, const D: usize> {
    Host { data: Vec<f32>, shape: [usize; D] },
    Device(Tensor<B, D>),
}

impl<B: Backend, const D: usize> Kernel<B, D> {
    /// `data` shaped `shape`, held as the backend `dev` belongs to wants it.
    pub fn new(data: &[f32], shape: [usize; D], dev: &B::Device) -> Self {
        debug_assert_eq!(data.len(), shape.iter().product::<usize>());
        if is_cpu::<B>() {
            Kernel::Host {
                data: data.to_vec(),
                shape,
            }
        } else {
            Kernel::Device(tensor(data.to_vec(), shape, dev))
        }
    }

    pub fn dims(&self) -> [usize; D] {
        match self {
            Kernel::Host { shape, .. } => *shape,
            Kernel::Device(t) => t.dims(),
        }
    }

    /// The values, borrowed when they are held here.
    pub fn host(&self) -> Cow<'_, [f32]> {
        match self {
            Kernel::Host { data, .. } => Cow::Borrowed(data),
            Kernel::Device(t) => Cow::Owned(data(t.clone())),
        }
    }

    /// The tensor on `dev`, uploaded when the values are held here.
    pub fn tensor(&self, dev: &B::Device) -> Tensor<B, D> {
        match self {
            Kernel::Host { data, shape } => tensor(data.clone(), *shape, dev),
            Kernel::Device(t) => t.clone(),
        }
    }
}

pub(crate) fn data<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .into_vec::<f32>()
        .expect("float tensor")
}

pub(crate) fn tensor<B: Backend, const D: usize>(
    v: Vec<f32>,
    shape: [usize; D],
    dev: &B::Device,
) -> Tensor<B, D> {
    Tensor::from_data(TensorData::new(v, shape), dev)
}

/// `Conv2d(kernel k, stride, padding)` on `[n, c, h, w]`.
pub fn conv2d<B: Backend>(
    x: Tensor<B, 4>,
    w: &Kernel<B, 4>,
    b: Option<&Kernel<B, 1>>,
    stride: usize,
    padding: usize,
) -> Tensor<B, 4> {
    let dev = x.device();
    if !is_cpu::<B>() {
        return burn_conv2d(
            x,
            w.tensor(&dev),
            b.map(|b| b.tensor(&dev)),
            ConvOptions::new([stride, stride], [padding, padding], [1, 1], 1),
        );
    }
    let [n, c, h, wd] = x.dims();
    let [cout, _, kh, kw] = w.dims();
    let oh = (h + 2 * padding - kh) / stride + 1;
    let ow = (wd + 2 * padding - kw) / stride + 1;
    let xs = data(x);
    let ws = w.host();
    let bs = b.map_or_else(|| Cow::Owned(vec![0.0; cout]), |b| b.host());
    // The batch becomes the depth axis of a 3-D convolution with a kernel
    // one deep, so every slice is convolved on its own in one call. A batch
    // of one is that layout already.
    let plane = h * wd;
    let act = if n == 1 {
        Act {
            c,
            d: 1,
            h,
            w: wd,
            data: xs,
        }
    } else {
        let mut act = Act::zeros(c, n, h, wd);
        for s in 0..n {
            for ch in 0..c {
                act.data[(ch * n + s) * plane..(ch * n + s + 1) * plane]
                    .copy_from_slice(&xs[(s * c + ch) * plane..(s * c + ch + 1) * plane]);
            }
        }
        act
    };
    let y = conv3d_padded(
        &act,
        &ws,
        &bs,
        cout,
        [1, kh, kw],
        [1, stride, stride],
        [0, padding, padding],
        [n, oh, ow],
    );
    if n == 1 {
        return tensor(y.data, [n, cout, oh, ow], &dev);
    }
    let oplane = oh * ow;
    let mut out = vec![0f32; n * cout * oplane];
    for s in 0..n {
        for ch in 0..cout {
            out[(s * cout + ch) * oplane..(s * cout + ch + 1) * oplane]
                .copy_from_slice(&y.data[(ch * n + s) * oplane..(ch * n + s + 1) * oplane]);
        }
    }
    tensor(out, [n, cout, oh, ow], &dev)
}

/// Whether the GPU's 3-D convolutions go through [`conv3d_gemm`] (the
/// default) rather than burn's own kernels, which `RDS_GPU_CONV=direct`
/// asks for: on the WGSL compiler burn has only its direct convolution (the
/// implicit-GEMM kernels need cooperative-matrix instructions WGSL does not
/// have), and that runs at under a tenth of what the matmul does on the
/// same card. Both sum the same products in another order, so the values
/// differ in the last bits; kept for comparing the two.
pub fn gemm_conv() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RDS_GPU_CONV").map_or(true, |v| v != "direct"))
}

/// Floats of im2col one chunk of output slices builds at most (256 MB;
/// the taps cut out for it and the matmul's output come on top, so a few
/// hundred megabytes in all): a few slices of a full-resolution layer at a
/// time, so the memory a window needs on the device grows by a bounded
/// amount, not by the layer's whole `taps x` copy of its input.
const GEMM_COL_FLOATS: usize = 64 << 20;

/// Floats of input up to which [`conv3d_gemm`] holds copies beside it
/// (640 MB): the input padded in one piece, the pieces of the output joined
/// at the end. A larger input is padded a chunk at a time and its output
/// written in place. The copies are the faster, by a few percent of
/// TotalSegmentator's time at 1.5 mm, whose widest input is 64 channels of a
/// 128-cubed patch, 537 MB; over NV-Segment-CTMR's 192 x 192 x 128 window of
/// 48 channels, 906 MB, both take the same time, and the copies are
/// gigabytes at the peak.
const COPY_FLOATS: usize = 160 << 20;

/// A convolution of one item, `[1, cin, d, h, w]`, zero-padded by `pad`
/// (before, after) on each axis, with any stride, as im2col and a matmul.
/// For a few output slices at a time the taps of the input they read, padded,
/// are cut out (stepped by the stride) and stacked into the columns
/// `[voxels, cin * taps]`, in the order of the weights' own flattening
/// (`[cout, cin, kd, kh, kw]` is `[cout, cin * taps]`), and multiplied by
/// the weights transposed, `wt` = `[cin * taps, cout]`; the products,
/// `[voxels, cout]`, are turned back to channels first and joined along the
/// depth. Voxels as rows is the orientation burn's tiled matmul runs fastest
/// in here (a tenth faster than `[cout, voxels]`). Above [`COPY_FLOATS`]
/// neither a padded copy of the input nor the pieces of the output are held
/// beside the whole.
pub fn conv3d_gemm<B: Backend>(
    x: Tensor<B, 5>,
    wt: &Tensor<B, 2>,
    b: Option<&Tensor<B, 1>>,
    kernel: [usize; 3],
    stride: [usize; 3],
    pad: [(usize, usize); 3],
) -> Tensor<B, 5> {
    let copies = x.dims().iter().product::<usize>() <= COPY_FLOATS;
    conv3d_gemm_by(x, wt, b, kernel, stride, pad, (GEMM_COL_FLOATS, copies))
}

/// [`conv3d_gemm`] with at most `floats` floats of im2col at a time, with or
/// without the `copies` of [`COPY_FLOATS`].
fn conv3d_gemm_by<B: Backend>(
    x: Tensor<B, 5>,
    wt: &Tensor<B, 2>,
    b: Option<&Tensor<B, 1>>,
    kernel: [usize; 3],
    stride: [usize; 3],
    pad: [(usize, usize); 3],
    (floats, copies): (usize, bool),
) -> Tensor<B, 5> {
    let dev = x.device();
    let [_, cin, d, h, w] = x.dims();
    let [k, cout] = wt.dims();
    let out_len = |len: usize, a: usize| (len + pad[a].0 + pad[a].1 - kernel[a]) / stride[a] + 1;
    let (od, oh, ow) = (out_len(d, 0), out_len(h, 1), out_len(w, 2));
    let bias: Option<Tensor<B, 2>> = b.map(|b| b.clone().reshape([1, cout]));
    // The input, or in its place the padded copy.
    let mut x: Tensor<B, 4> = x.reshape([cin, d, h, w]);
    if copies {
        x = x.pad(pad, PadMode::Constant(0.0));
    }
    let plane = oh * ow;
    let cz = (floats / (k * plane).max(1)).clamp(1, od);
    // `n` positions from `start`, `step` apart.
    let span = |start: usize, n: usize, step: usize| {
        Slice::new(
            start as isize,
            Some((start + (n - 1) * step + 1) as isize),
            step as isize,
        )
    };
    let mut outs: Vec<Tensor<B, 4>> = Vec::new();
    for z0 in (0..od).step_by(cz) {
        let n = cz.min(od - z0);
        // The padded slices these output slices read, `lo..hi`, and where
        // they start in `xp`.
        let lo = z0 * stride[0];
        let hi = lo + (n - 1) * stride[0] + kernel[0];
        let (xp, base) = if copies {
            (x.clone(), lo)
        } else {
            // The part of them that is the input's.
            let first = lo.saturating_sub(pad[0].0).min(d);
            let last = hi.saturating_sub(pad[0].0).clamp(first, d);
            let before = pad[0].0.saturating_sub(lo);
            let after = hi - lo - before - (last - first);
            let slab = x.clone().narrow(1, first, last - first);
            let ends = [(before, after), pad[1], pad[2]];
            (slab.pad(ends, PadMode::Constant(0.0)), 0)
        };
        let mut taps: Vec<Tensor<B, 2>> = Vec::with_capacity(kernel.iter().product());
        for kz in 0..kernel[0] {
            for ky in 0..kernel[1] {
                for kx in 0..kernel[2] {
                    taps.push(
                        xp.clone()
                            .slice([
                                Slice::new(0, Some(cin as isize), 1),
                                span(base + kz, n, stride[0]),
                                span(ky, oh, stride[1]),
                                span(kx, ow, stride[2]),
                            ])
                            .reshape([cin, n * plane]),
                    );
                }
            }
        }
        // [cin, taps, voxels] → [cin * taps, voxels] → [voxels, cin * taps]
        let col: Tensor<B, 3> = Tensor::stack(taps, 1);
        let col = col.reshape([k, n * plane]).transpose();
        let mut y = col.matmul(wt.clone());
        if let Some(bias) = &bias {
            y = y + bias.clone();
        }
        let y: Tensor<B, 4> = y.transpose().reshape([cout, n, oh, ow]);
        if copies || n == od {
            outs.push(y);
        } else {
            let all = outs
                .pop()
                .unwrap_or_else(|| Tensor::empty([cout, od, oh, ow], &dev));
            outs.push(all.slice_assign([0..cout, z0..z0 + n, 0..oh, 0..ow], y));
        }
    }
    // One piece needs no joining, which would copy it.
    let out = match outs.len() {
        1 => outs.remove(0),
        _ => Tensor::cat(outs, 1),
    };
    out.reshape([1, cout, od, oh, ow])
}

/// `ConvTranspose3d(kernel 3, stride 2, padding 1, output_padding 1)` of
/// one item as a single [`conv3d_gemm`]. Along an axis an even output `2m`
/// takes tap 1 of input `m`, an odd one `2m + 1` taps 2 and 0 of inputs `m`
/// and `m + 1` (as [`cpu::conv_transpose3d_k3s2`]), so the eight outputs
/// that grow from an input voxel are a convolution over the 2 x 2 x 2
/// inputs from it on, with eight times the channels and zeros for the
/// taps a parity does not read; a permutation then interleaves them.
fn conv_transpose3d_k3s2_gemm<B: Backend>(
    x: Tensor<B, 5>,
    w: Tensor<B, 5>,
    b: Option<&Tensor<B, 1>>,
    by: (usize, bool),
) -> Tensor<B, 5> {
    let dev = x.device();
    let [_, _, d, h, wd] = x.dims();
    let [cin, cout, ..] = w.dims();
    // Along an axis, the tap that takes input `m + offset` to output
    // `2m + parity`: `TAP[parity][offset]`, 3 where there is none.
    const TAP: [[i32; 2]; 2] = [[1, 3], [2, 0]];
    let mut index = Vec::with_capacity(64);
    for offset in 0..8 {
        for parity in 0..8 {
            let t = [2, 1, 0].map(|a| TAP[parity >> a & 1][offset >> a & 1]);
            // Past the 27 taps, the zero padded on.
            index.push(if t.contains(&3) {
                27
            } else {
                t[0] * 9 + t[1] * 3 + t[2]
            });
        }
    }
    let index = Tensor::<B, 1, Int>::from_data(TensorData::new(index, [64]), &dev);
    let wt: Tensor<B, 2> = w
        .reshape([cin * cout, 27])
        .pad([(0, 0), (0, 1)], PadMode::Constant(0.0))
        .select(1, index)
        .reshape([cin, cout, 8, 8])
        .permute([0, 2, 1, 3])
        .reshape([cin * 8, cout * 8]);
    let y = conv3d_gemm_by(x, &wt, None, [2; 3], [1; 3], [(0, 1); 3], by);
    // [cout, pz, py, px, d, h, w], the parities in between their axes: py
    // after h, then pz after d and px after w (the CPU backend, which tests
    // this, has six dimensions at most).
    let y: Tensor<B, 6> = y.reshape([cout, 2, 2, 2 * d, h, wd]);
    let y: Tensor<B, 6> = y
        .permute([0, 1, 3, 4, 2, 5])
        .reshape([cout, 2, 2, d, 2 * h, wd]);
    let y: Tensor<B, 5> = y
        .permute([0, 3, 1, 4, 5, 2])
        .reshape([1, cout, 2 * d, 2 * h, 2 * wd]);
    match b {
        Some(b) => y + b.clone().reshape([1, cout, 1, 1, 1]),
        None => y,
    }
}

/// Multiply-adds from which a GPU convolution ends its submission: 32
/// smaller ones, the most a submission holds, take under a second (burn's
/// direct kernel does 170 to 450 billion a second on an RTX 4070).
const OWN_SUBMISSION: u64 = 1 << 32;

/// Multiply-adds of the convolution with weights `w` that gave `y`: every
/// output voxel reads the whole kernel of every input channel (at most, for
/// a transposed one).
fn macs<B: Backend>(y: &Tensor<B, 5>, w: &Kernel<B, 5>) -> u64 {
    let [n, _, d, h, wd] = y.dims();
    [n, d, h, wd]
        .iter()
        .chain(&w.dims())
        .map(|&v| v as u64)
        .product()
}

/// Have the GPU finish what is queued, up to and with a convolution of
/// `macs` multiply-adds, when that is a large one. cubecl puts up to 32
/// kernels into one submission, and Windows resets a graphics card that
/// one submission keeps busy for two seconds ("Parent device is lost"):
/// the seven convolutions that end a 192 x 192 x 128 window of
/// NV-Segment-CTMR did, at 0.6 s each through burn's direct kernel. (The
/// matmuls of [`conv3d_gemm`] are milliseconds each.)
fn submit_large<B: Backend>(macs: u64, dev: &B::Device) {
    if macs >= OWN_SUBMISSION {
        if let Err(e) = B::sync(dev) {
            panic!("{e:?}");
        }
    }
}

/// `Conv3d(kernel k, stride, padding)` on `[n, c, d, h, w]`.
pub fn conv3d<B: Backend>(
    x: Tensor<B, 5>,
    w: &Kernel<B, 5>,
    b: Option<&Kernel<B, 1>>,
    stride: usize,
    padding: usize,
) -> Tensor<B, 5> {
    let dev = x.device();
    if !is_cpu::<B>() {
        let [cout, cin, kd, kh, kw] = w.dims();
        let taps = kd * kh * kw;
        if gemm_conv() && taps > 1 && x.dims()[0] == 1 {
            let wt = w.tensor(&dev).reshape([cout, cin * taps]).transpose();
            let b = b.map(|b| b.tensor(&dev));
            let pad = [(padding, padding); 3];
            return conv3d_gemm(x, &wt, b.as_ref(), [kd, kh, kw], [stride; 3], pad);
        }
        let y = burn_conv3d(
            x,
            w.tensor(&dev),
            b.map(|b| b.tensor(&dev)),
            ConvOptions::new([stride; 3], [padding; 3], [1, 1, 1], 1),
        );
        submit_large::<B>(macs(&y, w), &dev);
        return y;
    }
    let [n, c, d, h, wd] = x.dims();
    let [cout, _, kd, kh, kw] = w.dims();
    let o = |len: usize, k: usize| (len + 2 * padding - k) / stride + 1;
    let od = [o(d, kd), o(h, kh), o(wd, kw)];
    let xs = data(x);
    let ws = w.host();
    let bs = b.map_or_else(|| Cow::Owned(vec![0.0; cout]), |b| b.host());
    let run = |act: &Act| {
        conv3d_padded(
            act,
            &ws,
            &bs,
            cout,
            [kd, kh, kw],
            [stride; 3],
            [padding; 3],
            od,
        )
    };
    let shape = [n, cout, od[0], od[1], od[2]];
    if n == 1 {
        let y = run(&Act {
            c,
            d,
            h,
            w: wd,
            data: xs,
        });
        return tensor(y.data, shape, &dev);
    }
    let vol = c * d * h * wd;
    let mut out = Vec::with_capacity(n * cout * od[0] * od[1] * od[2]);
    for s in 0..n {
        let y = run(&Act {
            c,
            d,
            h,
            w: wd,
            data: xs[s * vol..(s + 1) * vol].to_vec(),
        });
        out.extend_from_slice(&y.data);
    }
    tensor(out, shape, &dev)
}

/// `ConvTranspose3d(kernel 3, stride 2, padding 1, output_padding 1)` on
/// `[n, c, d, h, w]`; `w` is `[cin, cout, 3, 3, 3]`.
pub fn conv_transpose3d_k3s2<B: Backend>(
    x: Tensor<B, 5>,
    w: &Kernel<B, 5>,
    b: Option<&Kernel<B, 1>>,
) -> Tensor<B, 5> {
    let dev = x.device();
    if !is_cpu::<B>() {
        if gemm_conv() && x.dims()[0] == 1 {
            let b = b.map(|b| b.tensor(&dev));
            let copies = x.dims().iter().product::<usize>() <= COPY_FLOATS;
            return conv_transpose3d_k3s2_gemm(
                x,
                w.tensor(&dev),
                b.as_ref(),
                (GEMM_COL_FLOATS, copies),
            );
        }
        let y = conv_transpose3d(
            x,
            w.tensor(&dev),
            b.map(|b| b.tensor(&dev)),
            ConvTransposeOptions::new([2; 3], [1; 3], [1; 3], [1; 3], 1),
        );
        submit_large::<B>(macs(&y, w), &dev);
        return y;
    }
    let [n, c, d, h, wd] = x.dims();
    let [_, cout, _, _, _] = w.dims();
    let xs = data(x);
    let ws = w.host();
    let bs = b.map_or_else(|| Cow::Owned(vec![0.0; cout]), |b| b.host());
    let shape = [n, cout, 2 * d, 2 * h, 2 * wd];
    if n == 1 {
        let act = Act {
            c,
            d,
            h,
            w: wd,
            data: xs,
        };
        let y = cpu::conv_transpose3d_k3s2(&act, &ws, &bs, cout);
        return tensor(y.data, shape, &dev);
    }
    let vol = c * d * h * wd;
    let mut out = Vec::with_capacity(n * cout * 8 * d * h * wd);
    for s in 0..n {
        let act = Act {
            c,
            d,
            h,
            w: wd,
            data: xs[s * vol..(s + 1) * vol].to_vec(),
        };
        out.extend_from_slice(&cpu::conv_transpose3d_k3s2(&act, &ws, &bs, cout).data);
    }
    tensor(out, shape, &dev)
}

/// What follows a normalization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Activation {
    None,
    Relu,
    LeakyRelu(f32),
}

impl Activation {
    #[inline]
    fn apply(self, v: f32) -> f32 {
        match self {
            Activation::None => v,
            Activation::Relu => v.max(0.0),
            Activation::LeakyRelu(s) => {
                if v < 0.0 {
                    v * s
                } else {
                    v
                }
            }
        }
    }

    fn burn<B: Backend>(self, x: Tensor<B, 5>) -> Tensor<B, 5> {
        match self {
            Activation::None => x,
            Activation::Relu => burn::tensor::activation::relu(x),
            Activation::LeakyRelu(s) => burn::tensor::activation::leaky_relu(x, s as f64),
        }
    }
}

/// `GroupNorm(groups)` on `[n, c, d, h, w]` (`InstanceNorm` is `groups =
/// c`), each channel then scaled by `gamma` and shifted by `beta` (the
/// identity when `None`), then the activation.
///
/// On the CPU backend this is two passes over the data instead of the
/// dozen burn's elementwise operations make: the statistics of each group
/// (in `f64`, mean first, then the centred variance, as PyTorch), then one
/// pass applying normalization, affine map and activation together. The
/// whole-body SegResNet spent most of its time in them.
pub fn group_norm_act<B: Backend>(
    x: Tensor<B, 5>,
    groups: usize,
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    eps: f64,
    act: Activation,
) -> Tensor<B, 5> {
    let [n, c, d, h, w] = x.dims();
    if !is_cpu::<B>() {
        let dev = x.device();
        let g = x.reshape([n, groups, (c / groups) * d * h * w]);
        let mean = g.clone().mean_dim(2);
        let centred = g - mean;
        let var = centred.clone().powf_scalar(2.0).mean_dim(2);
        let mut y = (centred / (var + eps).sqrt()).reshape([n, c, d, h, w]);
        if let Some(gm) = gamma {
            y = y * tensor::<B, 5>(gm.to_vec(), [1, c, 1, 1, 1], &dev);
        }
        if let Some(bt) = beta {
            y = y + tensor::<B, 5>(bt.to_vec(), [1, c, 1, 1, 1], &dev);
        }
        return act.burn(y);
    }
    use rayon::prelude::*;
    let dev = x.device();
    let plane = d * h * w;
    let cg = c / groups;
    let mut v = data(x);
    v.par_chunks_mut(cg * plane)
        .enumerate()
        .for_each(|(gi, chunk)| {
            let g = gi % groups;
            let len = chunk.len() as f64;
            let mean = chunk.iter().map(|&x| x as f64).sum::<f64>() / len;
            let var = chunk
                .iter()
                .map(|&x| {
                    let t = x as f64 - mean;
                    t * t
                })
                .sum::<f64>()
                / len;
            let inv = 1.0 / (var + eps).sqrt();
            for (ci, ch) in chunk.chunks_mut(plane).enumerate() {
                let idx = g * cg + ci;
                let a = gamma.map_or(1.0, |gm| gm[idx] as f64) * inv;
                let b = beta.map_or(0.0, |bt| bt[idx] as f64) - mean * a;
                let (a, b) = (a as f32, b as f32);
                for x in ch.iter_mut() {
                    *x = act.apply(*x * a + b);
                }
            }
        });
    tensor(v, [n, c, d, h, w], &dev)
}

/// A per-channel affine map (`BatchNorm` in eval mode, folded) and the
/// activation, in one pass on the CPU backend.
pub fn affine_act<B: Backend>(
    x: Tensor<B, 5>,
    scale: &[f32],
    shift: &[f32],
    act: Activation,
) -> Tensor<B, 5> {
    let [n, c, d, h, w] = x.dims();
    let dev = x.device();
    if !is_cpu::<B>() {
        let y = x * tensor::<B, 5>(scale.to_vec(), [1, c, 1, 1, 1], &dev)
            + tensor::<B, 5>(shift.to_vec(), [1, c, 1, 1, 1], &dev);
        return act.burn(y);
    }
    use rayon::prelude::*;
    let plane = d * h * w;
    let mut v = data(x);
    v.par_chunks_mut(plane).enumerate().for_each(|(i, ch)| {
        let (a, b) = (scale[i % c], shift[i % c]);
        for x in ch.iter_mut() {
            *x = act.apply(*x * a + b);
        }
    });
    tensor(v, [n, c, d, h, w], &dev)
}

/// Linear (trilinear) x2 upsampling with `align_corners=False` on the CPU
/// backend: along each axis the new samples sit a quarter and three
/// quarters of the way between neighbours, the ends clamped (PyTorch's
/// `interpolate`). `None` on another backend.
pub fn upsample_linear_2x_cpu<B: Backend>(x: &Tensor<B, 5>) -> Option<Tensor<B, 5>> {
    if !is_cpu::<B>() {
        return None;
    }
    use rayon::prelude::*;
    let [n, c, d, h, w] = x.dims();
    let dev = x.device();
    let src = data(x.clone());
    let (od, oh, ow) = (2 * d, 2 * h, 2 * w);
    let mut out = vec![0.0f32; n * c * od * oh * ow];
    out.par_chunks_mut(od * oh * ow)
        .zip(src.par_chunks(d * h * w))
        .for_each(|(dst, s)| {
            // Along w, then h, then d.
            let mut a = vec![0.0f32; d * h * ow];
            for (row, out_row) in s.chunks(w).zip(a.chunks_mut(ow)) {
                up_line(row, out_row, 1);
            }
            let mut b = vec![0.0f32; d * oh * ow];
            for z in 0..d {
                let src_plane = &a[z * h * ow..(z + 1) * h * ow];
                let dst_plane = &mut b[z * oh * ow..(z + 1) * oh * ow];
                for col in 0..ow {
                    up_strided(src_plane, dst_plane, col, ow, h);
                }
            }
            for i in 0..oh * ow {
                up_strided(&b, dst, i, oh * ow, d);
            }
        });
    Some(tensor(out, [n, c, od, oh, ow], &dev))
}

/// One contiguous line of `n` samples doubled into `out`.
fn up_line(src: &[f32], out: &mut [f32], _stride: usize) {
    let n = src.len();
    for i in 0..n {
        let prev = src[i.saturating_sub(1)];
        let next = src[(i + 1).min(n - 1)];
        out[2 * i] = 0.75 * src[i] + 0.25 * prev;
        out[2 * i + 1] = 0.75 * src[i] + 0.25 * next;
    }
}

/// The line of `n` samples at `start`, `start + stride`, ... of `src`,
/// doubled into the same positions of `dst` (whose lines are twice as
/// long).
fn up_strided(src: &[f32], dst: &mut [f32], start: usize, stride: usize, n: usize) {
    let at = |i: usize| src[start + i * stride];
    for i in 0..n {
        let prev = at(i.saturating_sub(1));
        let next = at((i + 1).min(n - 1));
        let cur = at(i);
        dst[start + 2 * i * stride] = 0.75 * cur + 0.25 * prev;
        dst[start + (2 * i + 1) * stride] = 0.75 * cur + 0.25 * next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::medsam2::engine::Cpu;

    /// The CPU paths of the norms and the upsampling against burn's own
    /// operations on the same backend's data (the GPU path is those).
    #[test]
    fn fused_norms_and_upsampling_match_the_plain_operations() {
        type B = Cpu;
        let dev = Default::default();
        let (n, c, d, h, w) = (1usize, 4usize, 3usize, 5usize, 6usize);
        let len = n * c * d * h * w;
        let vals: Vec<f32> = (0..len)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 13.0)
            .collect();
        let x = || tensor::<B, 5>(vals.clone(), [n, c, d, h, w], &dev);
        let gamma = [1.5f32, -0.5, 0.25, 2.0];
        let beta = [0.1f32, 0.2, -0.3, 0.0];
        for (groups, act) in [
            (2, Activation::Relu),
            (4, Activation::LeakyRelu(0.01)),
            (1, Activation::None),
        ] {
            let got = data(group_norm_act(
                x(),
                groups,
                Some(&gamma),
                Some(&beta),
                1e-5,
                act,
            ));
            // The plain operations, written out.
            let cg = c / groups;
            let plane = d * h * w;
            let mut want = vals.clone();
            for g in 0..groups {
                let chunk = &vals[g * cg * plane..(g + 1) * cg * plane];
                let m = chunk.iter().map(|&v| v as f64).sum::<f64>() / chunk.len() as f64;
                let var =
                    chunk.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / chunk.len() as f64;
                for (i, o) in want[g * cg * plane..(g + 1) * cg * plane]
                    .iter_mut()
                    .enumerate()
                {
                    let ch = g * cg + i / plane;
                    let y = ((*o as f64 - m) / (var + 1e-5).sqrt()) as f32 * gamma[ch] + beta[ch];
                    *o = act.apply(y);
                }
            }
            let worst = got
                .iter()
                .zip(&want)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(worst < 1e-5, "groups {groups}: {worst}");
        }
        let got = data(affine_act(x(), &gamma, &beta, Activation::Relu));
        for (i, (g, v)) in got.iter().zip(&vals).enumerate() {
            let ch = (i / (d * h * w)) % c;
            assert!((g - (v * gamma[ch] + beta[ch]).max(0.0)).abs() < 1e-6);
        }
        // The upsampling against burn's narrow / cat / stack version.
        let fast = data(upsample_linear_2x_cpu(&x()).unwrap());
        let slow = data(crate::segresnet::net::upsample_linear_2x_burn(x()));
        assert_eq!(fast.len(), 8 * len);
        let worst = fast
            .iter()
            .zip(&slow)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 1e-5, "upsampling: {worst}");
    }

    /// The reference: a direct loop over the definition.
    fn naive_conv3d(
        x: &[f32],
        [c, d, h, w]: [usize; 4],
        wt: &[f32],
        cout: usize,
        k: usize,
        stride: usize,
        pad: usize,
    ) -> (Vec<f32>, [usize; 3]) {
        let o = |len: usize| (len + 2 * pad - k) / stride + 1;
        let od = [o(d), o(h), o(w)];
        let mut out = vec![0f32; cout * od[0] * od[1] * od[2]];
        for co in 0..cout {
            for z in 0..od[0] {
                for y in 0..od[1] {
                    for xx in 0..od[2] {
                        let mut s = 0f64;
                        for ci in 0..c {
                            for kz in 0..k {
                                for ky in 0..k {
                                    for kx in 0..k {
                                        let iz = (z * stride + kz) as isize - pad as isize;
                                        let iy = (y * stride + ky) as isize - pad as isize;
                                        let ix = (xx * stride + kx) as isize - pad as isize;
                                        if iz < 0
                                            || iy < 0
                                            || ix < 0
                                            || iz >= d as isize
                                            || iy >= h as isize
                                            || ix >= w as isize
                                        {
                                            continue;
                                        }
                                        let xv = x[((ci * d + iz as usize) * h + iy as usize) * w
                                            + ix as usize];
                                        let wv = wt[(((co * c + ci) * k + kz) * k + ky) * k + kx];
                                        s += f64::from(xv) * f64::from(wv);
                                    }
                                }
                            }
                        }
                        out[((co * od[0] + z) * od[1] + y) * od[2] + xx] = s as f32;
                    }
                }
            }
        }
        (out, od)
    }

    fn values(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed);
                (v % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn the_cpu_path_matches_the_definition() {
        let dev = Default::default();
        for (stride, pad, k) in [(1, 1, 3), (2, 1, 3), (1, 0, 1)] {
            let dims = [3usize, 5, 6, 7];
            let x = values(dims.iter().product(), 1);
            let w = values(4 * 3 * k * k * k, 7);
            let (want, od) = naive_conv3d(&x, dims, &w, 4, k, stride, pad);
            let xt = tensor::<Cpu, 5>(x.clone(), [1, 3, 5, 6, 7], &dev);
            let wk = Kernel::<Cpu, 5>::new(&w, [4, 3, k, k, k], &dev);
            assert!(matches!(wk, Kernel::Host { .. }));
            let got = conv3d(xt, &wk, None, stride, pad);
            assert_eq!(got.dims(), [1, 4, od[0], od[1], od[2]]);
            let got = data(got);
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-4, "{a} vs {b}");
            }
            // A batch of two goes the other way through the kernels; each
            // item comes out as it did alone, to the bit, whichever way the
            // weights are held.
            let mut two = x.clone();
            two.extend(x.iter().map(|v| -v));
            let wd = Kernel::<Cpu, 5>::Device(tensor(w.clone(), [4, 3, k, k, k], &dev));
            let both = data(conv3d(
                tensor::<Cpu, 5>(two, [2, 3, 5, 6, 7], &dev),
                &wd,
                None,
                stride,
                pad,
            ));
            assert_eq!(&both[..got.len()], &got[..]);
        }
    }

    /// The GPU's convolutions, run on the CPU backend: against the
    /// definition and the CPU's own, in one piece and in chunks of one and
    /// two output slices, with and without the copies.
    #[test]
    fn the_matmul_convolutions_match_the_definition() {
        let dev = Default::default();
        let dims = [3usize, 5, 6, 7];
        let x = values(dims.iter().product(), 1);
        let xt = tensor::<Cpu, 5>(x.clone(), [1, 3, 5, 6, 7], &dev);
        let close = |got: Tensor<Cpu, 5>, want: &[f32]| {
            let got = data(got);
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(want) {
                assert!((a - b).abs() < 1e-4, "{a} vs {b}");
            }
        };
        let ways = |two: usize| {
            [1, two, usize::MAX]
                .into_iter()
                .flat_map(|floats| [(floats, true), (floats, false)])
        };
        let w = values(4 * 3 * 27, 7);
        let bias = [0.5f32, -0.25, 0.0, 1.0];
        let bt = tensor::<Cpu, 1>(bias.to_vec(), [4], &dev);
        let wt = tensor::<Cpu, 2>(w.clone(), [4, 81], &dev).transpose();
        for stride in [1, 2] {
            let (mut want, od) = naive_conv3d(&x, dims, &w, 4, 3, stride, 1);
            let n = od[0] * od[1] * od[2];
            for (i, v) in want.iter_mut().enumerate() {
                *v += bias[i / n];
            }
            let slice = 81 * od[1] * od[2];
            for by in ways(2 * slice) {
                let (k, s, p) = ([3; 3], [stride; 3], [(1, 1); 3]);
                let got = conv3d_gemm_by(xt.clone(), &wt, Some(&bt), k, s, p, by);
                assert_eq!(got.dims(), [1, 4, od[0], od[1], od[2]]);
                close(got, &want);
            }
        }
        let w = values(3 * 2 * 27, 11);
        let b = [0.1f32, -0.2];
        let wk = Kernel::<Cpu, 5>::new(&w, [3, 2, 3, 3, 3], &dev);
        let bk = Kernel::<Cpu, 1>::new(&b, [2], &dev);
        let want = data(conv_transpose3d_k3s2(xt.clone(), &wk, Some(&bk)));
        let bt = bk.tensor(&dev);
        for by in ways(2 * 24 * 42) {
            let got = conv_transpose3d_k3s2_gemm(xt.clone(), wk.tensor(&dev), Some(&bt), by);
            assert_eq!(got.dims(), [1, 2, 10, 12, 14]);
            close(got, &want);
        }
    }

    #[test]
    fn two_d_slices_are_convolved_separately() {
        let dev = Default::default();
        let x = values(2 * 3 * 6 * 5, 3);
        let w = values(4 * 3 * 9, 9);
        let b = vec![0.5f32, -0.25, 0.0, 1.0];
        let xt = tensor::<Cpu, 4>(x.clone(), [2, 3, 6, 5], &dev);
        let wt = tensor::<Cpu, 4>(w.clone(), [4, 3, 3, 3], &dev);
        let bt = tensor::<Cpu, 1>(b.clone(), [4], &dev);
        let (wk, bk) = (
            Kernel::<Cpu, 4>::new(&w, [4, 3, 3, 3], &dev),
            Kernel::<Cpu, 1>::new(&b, [4], &dev),
        );
        let fast = data(conv2d(xt.clone(), &wk, Some(&bk), 1, 1));
        // One slice alone takes the batch-of-one way.
        let one = data(conv2d(
            tensor::<Cpu, 4>(x[..3 * 6 * 5].to_vec(), [1, 3, 6, 5], &dev),
            &wk,
            Some(&bk),
            1,
            1,
        ));
        assert_eq!(&fast[..one.len()], &one[..]);
        let slow = data(burn_conv2d(
            xt,
            wt,
            Some(bt),
            ConvOptions::new([1, 1], [1, 1], [1, 1], 1),
        ));
        for (a, b) in fast.iter().zip(&slow) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn the_transposed_convolution_matches_burns() {
        let dev = Default::default();
        let x = values(3 * 3 * 4 * 5, 5);
        let w = values(3 * 2 * 27, 11);
        let b = vec![0.1f32, -0.2];
        let xt = tensor::<Cpu, 5>(x, [1, 3, 3, 4, 5], &dev);
        let wt = tensor::<Cpu, 5>(w, [3, 2, 3, 3, 3], &dev);
        let bt = tensor::<Cpu, 1>(b, [2], &dev);
        let fast = conv_transpose3d_k3s2(
            xt.clone(),
            &Kernel::new(&data(wt.clone()), [3, 2, 3, 3, 3], &dev),
            Some(&Kernel::Device(bt.clone())),
        );
        assert_eq!(fast.dims(), [1, 2, 6, 8, 10]);
        let slow = conv_transpose3d(
            xt,
            wt,
            Some(bt),
            ConvTransposeOptions::new([2; 3], [1; 3], [1; 3], [1; 3], 1),
        );
        for (a, b) in data(fast).iter().zip(&data(slow)) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use crate::medsam2::engine::Cpu;
    use burn::tensor::activation::relu;

    /// The convolutions of a SegResNet window (96 cubed) at the widths of
    /// its first three levels, with the GFLOP/s each reaches:
    /// `cargo test -p rds-engines --release -- --ignored bench_segresnet`.
    #[test]
    #[ignore]
    fn bench_segresnet_shapes() {
        let dev = Default::default();
        for (c, n) in [(32usize, 96usize), (64, 48), (128, 24)] {
            let x = tensor::<Cpu, 5>(
                (0..c * n * n * n).map(|i| (i % 7) as f32 * 0.1).collect(),
                [1, c, n, n, n],
                &dev,
            );
            let w = Kernel::<Cpu, 5>::new(&vec![0.01; c * c * 27], [c, c, 3, 3, 3], &dev);
            let _ = conv3d(x.clone(), &w, None, 1, 1);
            let t0 = std::time::Instant::now();
            let reps = 3;
            for _ in 0..reps {
                let _ = conv3d(x.clone(), &w, None, 1, 1);
            }
            let t = t0.elapsed().as_secs_f64() / reps as f64;
            let flop = 2.0 * (c * c * 27) as f64 * (n * n * n) as f64;
            eprintln!(
                "{c} channels at {n}^3: {t:.3} s, {:.1} GFLOP/s",
                flop / t / 1e9
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_lungmask_shapes() {
        let dev = Default::default();
        let x = tensor::<Cpu, 4>(vec![0.5; 2 * 64 * 256 * 256], [2, 64, 256, 256], &dev);
        let w = Kernel::<Cpu, 4>::new(&[0.01; 64 * 64 * 9], [64, 64, 3, 3], &dev);
        let b = Kernel::<Cpu, 1>::new(&[0.0; 64], [64], &dev);
        let s = tensor::<Cpu, 4>(vec![1.0; 64], [1, 64, 1, 1], &dev);
        let t0 = std::time::Instant::now();
        let y = conv2d(x.clone(), &w, Some(&b), 1, 1);
        let t1 = t0.elapsed().as_secs_f64();
        let y2 = relu(y.clone());
        let t2 = t0.elapsed().as_secs_f64();
        let y3 = y2 * s.clone() + s.clone();
        let _ = data(y3.clone());
        let t3 = t0.elapsed().as_secs_f64();
        let p = burn::tensor::module::avg_pool2d(y3.clone(), [2, 2], [2, 2], [0, 0], true, false);
        let _ = data(p.clone());
        let t4 = t0.elapsed().as_secs_f64();
        let u = crate::medsam2::ops::resize_bilinear(p, [256, 256]);
        let _ = data(u);
        let t5 = t0.elapsed().as_secs_f64();
        eprintln!(
            "conv {t1:.3}s ({:.1} GFLOP/s) relu {:.3} affine {:.3} pool {:.3} bilinear {:.3}",
            2.0 * 2.0 * 65536.0 * 64.0 * 64.0 * 9.0 / t1 / 1e9,
            t2 - t1,
            t3 - t2,
            t4 - t3,
            t5 - t4
        );
    }
}
