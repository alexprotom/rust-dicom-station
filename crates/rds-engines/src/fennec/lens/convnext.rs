//! ConvNeXt (Liu et al., *A ConvNet for the 2020s*, CVPR 2022) as timm's
//! `convnext_tiny` lays it out and FennecLens writes it out in plain
//! PyTorch (`lensimage._convnext_tiny`): a 4×4 stride-4 stem and a
//! channel LayerNorm, four stages (the last three entered by a channel
//! LayerNorm and a 2×2 stride-2 convolution), each a run of blocks
//! `x + gamma · fc2(GELU(fc1(LN(dwconv7x7(x)))))`, then the global mean,
//! a LayerNorm and a linear head. Every LayerNorm has eps 1e-6; GELU is
//! the exact (erf) one.
//!
//! On the CPU, channels last (`[h][w][c]`), so every LayerNorm and every
//! linear layer runs over contiguous rows ([`crate::nn::linalg`]); the
//! strided convolutions are matrix products over their patches (taken in
//! the weight's `[out][in][kh][kw]` order) and the depthwise one a direct
//! loop over its 49 taps. ConvNeXt-Tiny is dims 96, 192, 384, 768 and
//! depths 3, 3, 9, 3; [`ConvNext::new`] takes any, which is how the tests
//! check a small one against PyTorch.

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::collections::HashMap;

use crate::nn::cache::WTensor;
use crate::nn::linalg::{gelu, layer_norm, linear};
use crate::nn::tensor::Mat;

const EPS: f32 = 1e-6;

struct Block {
    dw_w: Vec<f32>,
    dw_b: Vec<f32>,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
    gamma: Vec<f32>,
}

/// A stage's entry: a channel LayerNorm and a 2×2 stride-2 convolution
/// (`[out][in][2][2]`).
struct Down {
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
}

struct Stage {
    /// From the second stage on.
    down: Option<Down>,
    blocks: Vec<Block>,
}

/// The network with its weights.
pub struct ConvNext {
    in_chans: usize,
    dims: Vec<usize>,
    stem_w: Vec<f32>,
    stem_b: Vec<f32>,
    stem_nw: Vec<f32>,
    stem_nb: Vec<f32>,
    stages: Vec<Stage>,
    head_nw: Vec<f32>,
    head_nb: Vec<f32>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
    outputs: usize,
}

struct Take(HashMap<String, WTensor>);

impl Take {
    fn get(&mut self, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = self
            .0
            .remove(key)
            .with_context(|| format!("image model: tensor {key} missing"))?;
        if t.shape != shape {
            bail!("image model: {key} is {:?}, expected {shape:?}", t.shape);
        }
        Ok(t.data)
    }
}

/// `[h][w][c]` activations.
struct Act {
    h: usize,
    w: usize,
    c: usize,
    data: Vec<f32>,
}

impl ConvNext {
    /// ConvNeXt-Tiny (`timm` names, under `backbone.` and `head.`).
    pub fn tiny(in_chans: usize, outputs: usize, t: HashMap<String, WTensor>) -> Result<ConvNext> {
        Self::new(in_chans, outputs, &[96, 192, 384, 768], &[3, 3, 9, 3], t)
    }

    pub fn new(
        in_chans: usize,
        outputs: usize,
        dims: &[usize],
        depths: &[usize],
        t: HashMap<String, WTensor>,
    ) -> Result<ConvNext> {
        if dims.is_empty() || dims.len() != depths.len() {
            bail!(
                "image model: {} stages of {} depths",
                dims.len(),
                depths.len()
            );
        }
        let mut t = Take(t);
        let d0 = dims[0];
        let stem_w = t.get("backbone.stem.0.weight", &[d0, in_chans, 4, 4])?;
        let stem_b = t.get("backbone.stem.0.bias", &[d0])?;
        let stem_nw = t.get("backbone.stem.1.weight", &[d0])?;
        let stem_nb = t.get("backbone.stem.1.bias", &[d0])?;
        let mut stages = Vec::with_capacity(dims.len());
        for (i, (&d, &depth)) in dims.iter().zip(depths).enumerate() {
            let p = format!("backbone.stages.{i}");
            let down = if i > 0 {
                let din = dims[i - 1];
                Some(Down {
                    norm_w: t.get(&format!("{p}.downsample.0.weight"), &[din])?,
                    norm_b: t.get(&format!("{p}.downsample.0.bias"), &[din])?,
                    conv_w: t.get(&format!("{p}.downsample.1.weight"), &[d, din, 2, 2])?,
                    conv_b: t.get(&format!("{p}.downsample.1.bias"), &[d])?,
                })
            } else {
                None
            };
            let blocks = (0..depth)
                .map(|b| {
                    let q = format!("{p}.blocks.{b}");
                    Ok(Block {
                        dw_w: t.get(&format!("{q}.conv_dw.weight"), &[d, 1, 7, 7])?,
                        dw_b: t.get(&format!("{q}.conv_dw.bias"), &[d])?,
                        norm_w: t.get(&format!("{q}.norm.weight"), &[d])?,
                        norm_b: t.get(&format!("{q}.norm.bias"), &[d])?,
                        fc1_w: t.get(&format!("{q}.mlp.fc1.weight"), &[4 * d, d])?,
                        fc1_b: t.get(&format!("{q}.mlp.fc1.bias"), &[4 * d])?,
                        fc2_w: t.get(&format!("{q}.mlp.fc2.weight"), &[d, 4 * d])?,
                        fc2_b: t.get(&format!("{q}.mlp.fc2.bias"), &[d])?,
                        gamma: t.get(&format!("{q}.gamma"), &[d])?,
                    })
                })
                .collect::<Result<_>>()?;
            stages.push(Stage { down, blocks });
        }
        let dl = *dims.last().unwrap_or(&d0);
        Ok(ConvNext {
            in_chans,
            dims: dims.to_vec(),
            stem_w,
            stem_b,
            stem_nw,
            stem_nb,
            stages,
            head_nw: t.get("backbone.head.norm.weight", &[dl])?,
            head_nb: t.get("backbone.head.norm.bias", &[dl])?,
            head_w: t.get("head.weight", &[outputs, dl])?,
            head_b: t.get("head.bias", &[outputs])?,
            outputs,
        })
    }

    /// The outputs for one input `[in_chans][h][w]` (`h` and `w` multiples
    /// of 32 for the full network).
    pub fn forward(&self, x: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        if x.len() != self.in_chans * h * w {
            bail!(
                "image model: {} values for {}x{h}x{w}",
                x.len(),
                self.in_chans
            );
        }
        let f = 4usize << (self.dims.len() - 1);
        if !h.is_multiple_of(f) || !w.is_multiple_of(f) {
            bail!("image model: a {h}x{w} input is not a multiple of {f}");
        }
        // Stem: 4x4 patches of [c][h][w] input, [c][kh][kw] order.
        let (oh, ow) = (h / 4, w / 4);
        let k = self.in_chans * 16;
        let mut patches = vec![0f32; oh * ow * k];
        patches
            .par_chunks_mut(ow * k)
            .enumerate()
            .for_each(|(y, rows)| {
                for xo in 0..ow {
                    let row = &mut rows[xo * k..(xo + 1) * k];
                    for c in 0..self.in_chans {
                        for kh in 0..4 {
                            for kw in 0..4 {
                                row[(c * 4 + kh) * 4 + kw] =
                                    x[(c * h + 4 * y + kh) * w + 4 * xo + kw];
                            }
                        }
                    }
                }
            });
        let d0 = self.dims[0];
        let mut a = Act {
            h: oh,
            w: ow,
            c: d0,
            data: linear(
                &Mat::from_vec(oh * ow, k, patches),
                &self.stem_w,
                d0,
                Some(&self.stem_b),
            )
            .data,
        };
        layer_norm(&mut a.data, d0, &self.stem_nw, &self.stem_nb, EPS);
        for (i, stage) in self.stages.iter().enumerate() {
            if let Some(d) = &stage.down {
                layer_norm(&mut a.data, a.c, &d.norm_w, &d.norm_b, EPS);
                a = downsample(&a, &d.conv_w, &d.conv_b, self.dims[i]);
            }
            for b in &stage.blocks {
                block(&mut a, b);
            }
        }
        // The global mean per channel, a LayerNorm, the head.
        let n = a.h * a.w;
        let mut pooled = vec![0f32; a.c];
        for p in a.data.chunks(a.c) {
            for (s, v) in pooled.iter_mut().zip(p) {
                *s += v;
            }
        }
        pooled.iter_mut().for_each(|v| *v /= n as f32);
        layer_norm(&mut pooled, a.c, &self.head_nw, &self.head_nb, EPS);
        let out = linear(
            &Mat::from_vec(1, a.c, pooled),
            &self.head_w,
            self.outputs,
            Some(&self.head_b),
        );
        Ok(out.data)
    }
}

/// The 2×2 stride-2 convolution (`[out][in][2][2]`) of a stage's entry.
fn downsample(a: &Act, w: &[f32], b: &[f32], cout: usize) -> Act {
    let (oh, ow, cin) = (a.h / 2, a.w / 2, a.c);
    let k = cin * 4;
    let mut patches = vec![0f32; oh * ow * k];
    patches
        .par_chunks_mut(ow * k)
        .enumerate()
        .for_each(|(y, rows)| {
            for x in 0..ow {
                let row = &mut rows[x * k..(x + 1) * k];
                for kh in 0..2 {
                    for kw in 0..2 {
                        let src = &a.data[((2 * y + kh) * a.w + 2 * x + kw) * cin..][..cin];
                        for (c, &v) in src.iter().enumerate() {
                            row[(c * 2 + kh) * 2 + kw] = v;
                        }
                    }
                }
            }
        });
    Act {
        h: oh,
        w: ow,
        c: cout,
        data: linear(&Mat::from_vec(oh * ow, k, patches), w, cout, Some(b)).data,
    }
}

/// One ConvNeXt block, in place.
fn block(a: &mut Act, b: &Block) {
    let (h, w, c) = (a.h, a.w, a.c);
    // Depthwise 7x7, zero padding 3, with its bias.
    let mut y = vec![0f32; h * w * c];
    y.par_chunks_mut(w * c).enumerate().for_each(|(oy, line)| {
        for ox in 0..w {
            let out = &mut line[ox * c..(ox + 1) * c];
            out.copy_from_slice(&b.dw_b);
            for kh in 0..7 {
                let iy = oy as isize + kh as isize - 3;
                if iy < 0 || iy >= h as isize {
                    continue;
                }
                for kw in 0..7 {
                    let ix = ox as isize + kw as isize - 3;
                    if ix < 0 || ix >= w as isize {
                        continue;
                    }
                    let src = &a.data[((iy as usize) * w + ix as usize) * c..][..c];
                    let tap = kh * 7 + kw;
                    for ch in 0..c {
                        out[ch] += b.dw_w[ch * 49 + tap] * src[ch];
                    }
                }
            }
        }
    });
    layer_norm(&mut y, c, &b.norm_w, &b.norm_b, EPS);
    let mut hid = linear(&Mat::from_vec(h * w, c, y), &b.fc1_w, 4 * c, Some(&b.fc1_b));
    gelu(&mut hid.data);
    let out = linear(&hid, &b.fc2_w, c, Some(&b.fc2_b));
    drop(hid);
    a.data
        .par_chunks_mut(c)
        .zip(out.data.par_chunks(c))
        .for_each(|(x, o)| {
            for ((xv, ov), g) in x.iter_mut().zip(o).zip(&b.gamma) {
                *xv += ov * g;
            }
        });
}
