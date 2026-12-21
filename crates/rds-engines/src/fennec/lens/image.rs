//! FennecLens's image member (`fennecseg/lensimage.py`): two X-ray-like
//! projections of the CT, front and side, read by a ConvNeXt-Tiny
//! ([`super::convnext`]).
//!
//! * **Attenuation** from the Hounsfield definition: `mu = 0.019 / mm ·
//!   (1 + HU / 1000)`, the HU clipped to [-1024, 3071] and `mu` to at least
//!   0, in `float32`.
//! * **The patient only.** Every voxel outside the patient is set to 0, so
//!   the scanner table plays no part: on a grid of every second voxel (3 mm),
//!   the largest six-connected piece above -500 HU, closed (one
//!   dilation, one erosion, the outside unset, [`super::ndimage`]), its holes
//!   filled section by section across the body axis, dilated once, and
//!   brought back to the full grid by repeating each voxel twice per axis.
//! * **Parallel ray sums** on the 1.5 mm canonical grid: the front view sums
//!   along the anterior axis, the side view along the right-left one, each
//!   in `float32` in the array's order; rows run from head to feet, and the
//!   sums are multiplied by 1.5 mm and stored as training stored them,
//!   rounded to 1/2000 (half to even) within `uint16`.
//! * **The canvas.** Both views brought to 2.5 mm per pixel (PyTorch's
//!   `area` interpolation, `adaptive_avg_pool2d`, when shrinking, bilinear
//!   when enlarging, to `round(n · 0.6)` pixels), each centred on half of a
//!   768 × 512 canvas (front | side, the Python floor division deciding the
//!   offset, cropped when larger), channel 1 the projections divided by 8,
//!   channel 2 the pixels inside the scanned volume (1) against the padding
//!   (0).
//! * **The outputs**: the standardised age, weight and height brought back
//!   with the training means and spreads of `image.json`, and P(male) the
//!   logistic of the fourth, in `float32` as NumPy 2 computes them from the
//!   network's `float32` outputs.

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde_json::Value;
use std::path::Path;

use super::convnext::ConvNext;
use super::fusion::ImageEstimate;
use super::measure::{Ct15, SP};
use super::ndimage;

/// The water attenuation coefficient the projections assume (1/mm).
pub const MU_WATER: f32 = 0.019;
/// The projections' storage step: 1/2000.
pub const QUANT: f32 = 2000.0;

/// `_patient_mask`: the patient on the full grid (C order, `ct.dims`).
pub fn patient_mask(ct: &Ct15) -> Vec<bool> {
    let [d0, d1, d2] = ct.dims;
    let c = [d0.div_ceil(2), d1.div_ceil(2), d2.div_ceil(2)];
    let mut coarse = vec![false; c[0] * c[1] * c[2]];
    coarse
        .par_chunks_mut(c[1] * c[2])
        .enumerate()
        .for_each(|(i, plane)| {
            for j in 0..c[1] {
                for k in 0..c[2] {
                    plane[j * c[2] + k] = ct.data[((2 * i) * d1 + 2 * j) * d2 + 2 * k] > -500;
                }
            }
        });
    let Some(big) = ndimage::largest_component(&coarse, c) else {
        return vec![true; ct.data.len()];
    };
    let mut m = ndimage::close(&big, c);
    ndimage::fill_holes_sections(&mut m, c);
    let m = ndimage::dilate(&m, c);
    let mut full = vec![false; ct.data.len()];
    full.par_chunks_mut(d1 * d2)
        .enumerate()
        .for_each(|(i, plane)| {
            for j in 0..d1 {
                for k in 0..d2 {
                    plane[j * d2 + k] = m[((i / 2) * c[1] + j / 2) * c[2] + k / 2];
                }
            }
        });
    full
}

/// A 2-D `float32` image, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Image2 {
    pub h: usize,
    pub w: usize,
    pub data: Vec<f32>,
}

impl Image2 {
    fn zeros(h: usize, w: usize) -> Image2 {
        Image2 {
            h,
            w,
            data: vec![0.0; h * w],
        }
    }

    #[inline]
    pub fn at(&self, y: usize, x: usize) -> f32 {
        self.data[y * self.w + x]
    }
}

/// `projections`: the front view `(S, R)` and the side view `(S, A)`, rows
/// from head to feet.
pub fn projections(ct: &Ct15) -> (Image2, Image2) {
    let [d0, d1, d2] = ct.dims;
    let mask = patient_mask(ct);
    let mu = |v: usize| -> f32 {
        if !mask[v] {
            return 0.0;
        }
        let hu = (ct.data[v] as f32).clamp(-1024.0, 3071.0);
        (MU_WATER * (1.0 + hu / 1000.0)).max(0.0)
    };
    let q = |a: f32| -> f32 {
        let r = (a * QUANT).round_ties_even().clamp(0.0, 65535.0);
        r / QUANT
    };
    // Front: for each (r, s), the sum over a in order.
    let mut front = Image2::zeros(d2, d0);
    front
        .data
        .par_chunks_mut(d0)
        .enumerate()
        .for_each(|(row, line)| {
            let s = d2 - 1 - row;
            for (r, out) in line.iter_mut().enumerate() {
                let mut sum = 0f32;
                for a in 0..d1 {
                    sum += mu((r * d1 + a) * d2 + s);
                }
                *out = q(sum * SP as f32);
            }
        });
    // Side: for each (a, s), the sum over r in order.
    let mut side = Image2::zeros(d2, d1);
    side.data
        .par_chunks_mut(d1)
        .enumerate()
        .for_each(|(row, line)| {
            let s = d2 - 1 - row;
            for (a, out) in line.iter_mut().enumerate() {
                let mut sum = 0f32;
                for r in 0..d0 {
                    sum += mu((r * d1 + a) * d2 + s);
                }
                *out = q(sum * SP as f32);
            }
        });
    (front, side)
}

/// `F.interpolate(img, size, mode="area")`: `adaptive_avg_pool2d`, the
/// window summed in `float32` row by row, divided by its height, then its
/// width.
fn area(img: &Image2, h: usize, w: usize) -> Image2 {
    let win = |o: usize, n_in: usize, n_out: usize| -> (usize, usize) {
        ((o * n_in) / n_out, ((o + 1) * n_in).div_ceil(n_out))
    };
    let mut out = Image2::zeros(h, w);
    out.data
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(oy, line)| {
            let (y0, y1) = win(oy, img.h, h);
            for (ox, v) in line.iter_mut().enumerate() {
                let (x0, x1) = win(ox, img.w, w);
                let mut sum = 0f32;
                for y in y0..y1 {
                    for x in x0..x1 {
                        sum += img.at(y, x);
                    }
                }
                *v = sum / (y1 - y0) as f32 / (x1 - x0) as f32;
            }
        });
    out
}

/// `F.interpolate(img, size, mode="bilinear")` with `align_corners=False`.
fn bilinear(img: &Image2, h: usize, w: usize) -> Image2 {
    let axis = |n_in: usize, n_out: usize| -> Vec<(usize, usize, f32)> {
        let scale = n_in as f32 / n_out as f32;
        (0..n_out)
            .map(|o| {
                let src = (scale * (o as f32 + 0.5) - 0.5).max(0.0);
                let i0 = (src.floor() as usize).min(n_in - 1);
                let i1 = (i0 + 1).min(n_in - 1);
                (i0, i1, src - i0 as f32)
            })
            .collect()
    };
    let (ys, xs) = (axis(img.h, h), axis(img.w, w));
    let mut out = Image2::zeros(h, w);
    out.data
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(oy, line)| {
            let (y0, y1, fy) = ys[oy];
            for (ox, v) in line.iter_mut().enumerate() {
                let (x0, x1, fx) = xs[ox];
                let top = img.at(y0, x0) * (1.0 - fx) + img.at(y0, x1) * fx;
                let bottom = img.at(y1, x0) * (1.0 - fx) + img.at(y1, x1) * fx;
                *v = top * (1.0 - fy) + bottom * fy;
            }
        });
    out
}

/// `_rescale`: by `f` (unchanged within 1e-6 of 1).
fn rescale(img: &Image2, f: f64) -> Image2 {
    if (f - 1.0).abs() < 1e-6 {
        return img.clone();
    }
    let h = ((img.h as f64 * f).round_ties_even() as usize).max(1);
    let w = ((img.w as f64 * f).round_ties_even() as usize).max(1);
    if f < 1.0 {
        area(img, h, w)
    } else {
        bilinear(img, h, w)
    }
}

/// `_place`: `img` centred on an `h` × `w` field (cropped when larger),
/// and the field's coverage.
fn place(img: &Image2, h: usize, w: usize) -> (Image2, Image2) {
    let mut out = Image2::zeros(h, w);
    let mut cov = Image2::zeros(h, w);
    let oy = (h as i64 - img.h as i64).div_euclid(2);
    let ox = (w as i64 - img.w as i64).div_euclid(2);
    let (y0, x0) = (oy.max(0), ox.max(0));
    let (y1, x1) = (
        (oy + img.h as i64).min(h as i64),
        (ox + img.w as i64).min(w as i64),
    );
    for y in y0..y1 {
        for x in x0..x1 {
            let (yy, xx) = (y as usize, x as usize);
            out.data[yy * w + xx] = img.at((y - oy) as usize, (x - ox) as usize);
            cov.data[yy * w + xx] = 1.0;
        }
    }
    (out, cov)
}

/// `canvas`: the network's input, `[2][h][w]` (projections / 8, coverage).
pub fn canvas(front: &Image2, side: &Image2, h: usize, w: usize, mm_per_px: f64) -> Vec<f32> {
    let f = SP / mm_per_px;
    let half = w / 2;
    let (a, ca) = place(&rescale(front, f), h, half);
    let (b, cb) = place(&rescale(side, f), h, w - half);
    let mut out = vec![0f32; 2 * h * w];
    let (img, cov) = out.split_at_mut(h * w);
    for y in 0..h {
        for x in 0..w {
            let (v, c) = if x < half {
                (a.at(y, x), ca.at(y, x))
            } else {
                (b.at(y, x - half), cb.at(y, x - half))
            };
            img[y * w + x] = v / 8.0;
            cov[y * w + x] = c;
        }
    }
    out
}

/// `image.json` and `image.safetensors` of a lens package.
pub struct ImageMember {
    net: ConvNext,
    canvas: [usize; 2],
    mm_per_px: f64,
    /// (mean, spread) of age, weight and height.
    stats: [(f64, f64); 3],
}

impl ImageMember {
    pub fn load(dir: &Path) -> Result<ImageMember> {
        let p = dir.join("image.json");
        let text = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let cfg: Value = serde_json::from_str(&text).context("image.json is not JSON")?;
        let in_chans = cfg.get("in_chans").and_then(Value::as_u64).unwrap_or(2) as usize;
        let canvas = cfg
            .get("canvas")
            .and_then(Value::as_array)
            .and_then(|a| Some([a.first()?.as_u64()? as usize, a.get(1)?.as_u64()? as usize]))
            .context("image.json: canvas")?;
        if canvas.contains(&0) {
            bail!("image.json: an empty canvas");
        }
        let mm_per_px = cfg
            .get("mm_per_px")
            .and_then(Value::as_f64)
            .context("image.json: mm_per_px")?;
        let stat = |k: &str| -> Result<(f64, f64)> {
            let a = cfg
                .pointer(&format!("/stats/{k}"))
                .and_then(Value::as_array)
                .with_context(|| format!("image.json: stats.{k}"))?;
            Ok((
                a.first()
                    .and_then(Value::as_f64)
                    .context("image.json: stats")?,
                a.get(1)
                    .and_then(Value::as_f64)
                    .context("image.json: stats")?,
            ))
        };
        let stats = [stat("age")?, stat("weight_kg")?, stat("height_m")?];
        let tensors = crate::nn::cache::load_safetensors(&dir.join("image.safetensors"))?;
        let net = ConvNext::tiny(in_chans, 4, tensors)?;
        Ok(ImageMember {
            net,
            canvas,
            mm_per_px,
            stats,
        })
    }

    /// The canvas a CT makes.
    pub fn canvas_of(&self, ct: &Ct15) -> Vec<f32> {
        let (front, side) = projections(ct);
        canvas(
            &front,
            &side,
            self.canvas[0],
            self.canvas[1],
            self.mm_per_px,
        )
    }

    /// The image model's estimates from a canvas (`predict_canvas`).
    pub fn predict_canvas(&self, x: &[f32]) -> Result<ImageEstimate> {
        let o = self.net.forward(x, self.canvas[0], self.canvas[1])?;
        Ok(outputs(&o, &self.stats))
    }

    pub fn predict(&self, ct: &Ct15) -> Result<ImageEstimate> {
        self.predict_canvas(&self.canvas_of(ct))
    }
}

/// The network's four outputs in the targets' units.
pub fn outputs(o: &[f32], stats: &[(f64, f64); 3]) -> ImageEstimate {
    let un = |v: f32, (m, s): (f64, f64)| (v * s as f32 + m as f32) as f64;
    ImageEstimate {
        age: un(o[0], stats[0]),
        weight_kg: un(o[1], stats[1]),
        height_cm: un(o[2], stats[2]),
        p_male: (1.0 / (1.0 + (-o[3]).exp())) as f64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn area_and_bilinear_follow_pytorch() {
        // 4 x 4 to 2 x 2 by area: each output the mean of a 2 x 2 block.
        let img = Image2 {
            h: 4,
            w: 4,
            data: (0..16).map(|v| v as f32).collect(),
        };
        let a = area(&img, 2, 2);
        assert_eq!(a.data, [2.5, 4.5, 10.5, 12.5]);
        // 5 to 3: windows [0, 2), [1, 4), [3, 5) (floor and ceil).
        let row = Image2 {
            h: 1,
            w: 5,
            data: vec![0.0, 1.0, 2.0, 3.0, 4.0],
        };
        assert_eq!(area(&row, 1, 3).data, [0.5, 2.0, 3.5]);
        // 2 to 4 bilinear, align_corners=False: 0, .25, .75, 1 of the way.
        let two = Image2 {
            h: 1,
            w: 2,
            data: vec![0.0, 4.0],
        };
        assert_eq!(bilinear(&two, 1, 4).data, [0.0, 1.0, 3.0, 4.0]);
    }

    #[test]
    fn placing_centres_with_floor_division_and_crops() {
        let img = Image2 {
            h: 3,
            w: 1,
            data: vec![1.0, 2.0, 3.0],
        };
        let (out, cov) = place(&img, 2, 2);
        // oy = (2 - 3) // 2 = -1: rows 1 and 2 of the image; ox = 0.
        assert_eq!(out.data, [2.0, 0.0, 3.0, 0.0]);
        assert_eq!(cov.data, [1.0, 0.0, 1.0, 0.0]);
    }
}
