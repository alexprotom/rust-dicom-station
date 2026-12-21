//! A FennecSeg model package: `model.json` (format 1) and
//! `weights.safetensors`, as `fennecseg/model.py` reads them.
//!
//! The manifest carries everything inference needs, so the code never names
//! an organ: the architecture (always `ResidualEncoderUNet` so far: kernel 3,
//! stride 1 then 2 per stage, convolutions with a bias, affine instance norm
//! with eps 1e-5, LeakyReLU of slope 0.01, no deep supervision), the input
//! spacing and intensity window (`p00_5`, `p99_5`, `mean`, `std`), the voxel
//! value below which the body crop does not reach (`body_threshold_hu`), the
//! window (`patch`, `step`), the label table and the post-processing
//! (`min_component_mm3` for every structure, `min_component_mm3_by_structure`
//! for some; `largest_component`, a list of structures, applied only when
//! `inference.largest_component` is true, which no released model sets).
//!
//! The weights were written by `safetensors.torch.save_model`, which keeps
//! one name for tensors a module holds twice: the encoder under the
//! decoder's name (`decoder.encoder.*`, the decoder keeps a reference to the
//! encoder) and each convolution and norm under their place in the block's
//! `all_modules` sequence rather than as `conv` / `norm`. [`network_name`]
//! puts them back under the names [`crate::autoseg::net`] reads, which are
//! the ones nnU-Net's own checkpoints carry.

use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::path::Path;

use crate::autoseg::config::{Arch, ModelConfig, Norm};

/// What a model package says about itself, read from `model.json`.
#[derive(Clone, Debug)]
pub struct Manifest {
    /// `fennecseg-<family>`.
    pub name: String,
    pub version: String,
    /// Feature channels per stage.
    pub features: Vec<usize>,
    /// Residual blocks per encoder stage.
    pub blocks: Vec<usize>,
    /// Convolutions per decoder stage.
    pub decoder_convs: usize,
    /// Output channels, the background included.
    pub num_classes: usize,
    /// Input spacing (mm) along the canonical axes (right, anterior,
    /// superior).
    pub spacing: [f64; 3],
    pub p00_5: f32,
    pub p99_5: f32,
    pub mean: f32,
    pub std: f32,
    /// The body crop takes the voxels above this value.
    pub body_threshold: f32,
    /// Cubic window edge, in voxels.
    pub patch: usize,
    /// Window step as a fraction of the patch.
    pub step: f64,
    /// `inference.largest_component`: keep the largest piece of the
    /// structures in [`Manifest::largest_component`].
    pub lcc: bool,
    pub largest_component: Vec<String>,
    /// Pieces of any structure smaller than this (mm³) are removed; 0: off.
    pub min_component_mm3: f64,
    /// Per structure, the same for that structure alone.
    pub min_component_mm3_by: Vec<(String, f64)>,
    /// Structure names by label, `labels[l - 1]` for label `l`.
    pub labels: Vec<String>,
}

fn num(v: &Value, path: &str) -> Result<f64> {
    v.pointer(path)
        .and_then(Value::as_f64)
        .with_context(|| format!("model.json: {path} missing or not a number"))
}

fn usizes(v: &Value, path: &str) -> Result<Vec<usize>> {
    v.pointer(path)
        .and_then(Value::as_array)
        .with_context(|| format!("model.json: {path} missing"))?
        .iter()
        .map(|x| {
            x.as_u64()
                .map(|n| n as usize)
                .with_context(|| format!("model.json: {path} holds a non-integer"))
        })
        .collect()
}

impl Manifest {
    /// Parse a `model.json` text.
    pub fn parse(text: &str) -> Result<Manifest> {
        let v: Value = serde_json::from_str(text).context("model.json is not JSON")?;
        let format = v.get("format").and_then(Value::as_u64);
        if format != Some(1) {
            bail!("model.json: format {format:?} is not supported (expected 1)");
        }
        let kind = v.pointer("/architecture/type").and_then(Value::as_str);
        if kind != Some("ResidualEncoderUNet") {
            bail!("model.json: unknown architecture {kind:?}");
        }
        let features = usizes(&v, "/architecture/features")?;
        let blocks = usizes(&v, "/architecture/blocks")?;
        if features.len() < 2 || blocks.len() != features.len() || blocks.contains(&0) {
            bail!("model.json: the stages disagree ({features:?}, {blocks:?})");
        }
        let spacing: Vec<f64> = v
            .pointer("/input/spacing_mm")
            .and_then(Value::as_array)
            .context("model.json: input.spacing_mm missing")?
            .iter()
            .filter_map(Value::as_f64)
            .collect();
        let spacing = <[f64; 3]>::try_from(spacing.as_slice())
            .ok()
            .filter(|s| s.iter().all(|&x| x > 0.0))
            .context("model.json: input.spacing_mm is not three positive numbers")?;
        let mut labels: Vec<(usize, String)> = v
            .get("labels")
            .and_then(Value::as_object)
            .context("model.json: labels missing")?
            .iter()
            .map(|(k, n)| {
                let id: usize = k
                    .parse()
                    .with_context(|| format!("model.json: label id {k:?}"))?;
                let name = n.as_str().context("model.json: a label name is not text")?;
                Ok((id, name.to_string()))
            })
            .collect::<Result<_>>()?;
        labels.sort_by_key(|(id, _)| *id);
        if labels.iter().enumerate().any(|(i, (id, _))| *id != i + 1) {
            bail!("model.json: label ids are not 1..n");
        }
        let num_classes = num(&v, "/architecture/num_classes")? as usize;
        if num_classes != labels.len() + 1 {
            bail!(
                "model.json: {num_classes} output channels for {} labels",
                labels.len()
            );
        }
        let post = v.get("postprocess");
        let names = |key: &str| -> Vec<String> {
            post.and_then(|p| p.get(key))
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default()
        };
        let by = post
            .and_then(|p| p.get("min_component_mm3_by_structure"))
            .and_then(Value::as_object)
            .map(|o| {
                o.iter()
                    .filter_map(|(k, v)| v.as_f64().map(|x| (k.clone(), x)))
                    .collect()
            })
            .unwrap_or_default();
        let patch = num(&v, "/inference/patch")? as usize;
        let step = num(&v, "/inference/step")?;
        if patch == 0 || !(step > 0.0 && step <= 1.0) {
            bail!("model.json: window {patch} at step {step}");
        }
        let std = num(&v, "/input/intensity/std")? as f32;
        if std <= 0.0 {
            bail!("model.json: intensity std {std}");
        }
        Ok(Manifest {
            name: v
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            version: v
                .get("version")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            features,
            blocks,
            decoder_convs: num(&v, "/architecture/decoder_convs")? as usize,
            num_classes,
            spacing,
            p00_5: num(&v, "/input/intensity/p00_5")? as f32,
            p99_5: num(&v, "/input/intensity/p99_5")? as f32,
            mean: num(&v, "/input/intensity/mean")? as f32,
            std,
            body_threshold: v
                .pointer("/input/body_threshold_hu")
                .and_then(Value::as_f64)
                .unwrap_or(-500.0) as f32,
            patch,
            step,
            lcc: v
                .pointer("/inference/largest_component")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            largest_component: names("largest_component"),
            min_component_mm3: post
                .and_then(|p| p.get("min_component_mm3"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
            min_component_mm3_by: by,
            labels: labels.into_iter().map(|(_, n)| n).collect(),
        })
    }

    /// Read `model.json` from a package folder.
    pub fn read(dir: &Path) -> Result<Manifest> {
        let p = dir.join("model.json");
        let text = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        Self::parse(&text).with_context(|| format!("{}", p.display()))
    }

    /// The label table must be the one the registry lists: a package of
    /// another release, or another model under this one's name, is refused
    /// rather than run under the wrong names.
    pub fn check_labels(&self, classes: &[&str]) -> Result<()> {
        if self.labels.len() != classes.len()
            || self.labels.iter().zip(classes).any(|(a, b)| a != b)
        {
            bail!(
                "{} {}: its labels are not the ones expected ({} instead of {})",
                self.name,
                self.version,
                self.labels.join(", "),
                classes.join(", ")
            );
        }
        Ok(())
    }

    /// The network's configuration in [`crate::autoseg`]'s terms.
    pub fn config(&self) -> ModelConfig {
        let n = self.features.len();
        ModelConfig {
            arch: Arch::ResidualEncoder {
                blocks_per_stage: self.blocks.clone(),
            },
            norm: Norm::Ct,
            patch_size: [self.patch; 3],
            spacing: self.spacing,
            features: self.features.clone(),
            kernels: vec![[3, 3, 3]; n],
            strides: (0..n)
                .map(|s| if s == 0 { [1, 1, 1] } else { [2, 2, 2] })
                .collect(),
            n_conv_per_stage: Vec::new(),
            n_conv_per_stage_decoder: vec![self.decoder_convs; n - 1],
            decoder_kernels: Vec::new(),
            conv_bias: true,
            clip_lo: self.p00_5,
            clip_hi: self.p99_5,
            mean: self.mean,
            std: self.std,
        }
    }
}

/// The name [`crate::autoseg::net`] reads for a tensor of a FennecSeg
/// checkpoint (see the module notes): `decoder.encoder.` becomes
/// `encoder.`, `all_modules.0` the block's `conv` and `all_modules.1` its
/// `norm`.
pub fn network_name(key: &str) -> String {
    let k = key
        .strip_prefix("decoder.encoder.")
        .map_or_else(|| key.to_string(), |rest| format!("encoder.{rest}"));
    k.replace(".all_modules.0.", ".conv.")
        .replace(".all_modules.1.", ".norm.")
}

#[cfg(test)]
mod tests {
    use super::*;

    const THORAX7: &str = r#"{
     "format": 1, "name": "fennecseg-thorax7", "version": "0.1.0",
     "architecture": {"type": "ResidualEncoderUNet", "features": [24, 48, 96, 192, 320],
       "blocks": [1, 2, 2, 2, 2], "decoder_convs": 1, "num_classes": 8},
     "input": {"modality": "CT", "spacing_mm": [1.5, 1.5, 1.5],
       "intensity": {"p00_5": -1024.0, "p99_5": 454.0, "mean": -606.9508666992188,
                     "std": 365.881591796875, "n": 2945624},
       "body_threshold_hu": -500.0},
     "inference": {"patch": 160, "step": 0.8, "largest_component": false},
     "labels": {"1": "lung_upper_lobe_left", "2": "lung_lower_lobe_left",
       "3": "lung_upper_lobe_right", "4": "lung_middle_lobe_right",
       "5": "lung_lower_lobe_right", "6": "trachea", "7": "heart"},
     "postprocess": {"largest_component": ["trachea", "heart"],
       "min_component_mm3_by_structure": {"heart": 100.0}}
    }"#;

    #[test]
    fn a_manifest_reads_into_the_residual_network_and_its_window() {
        let m = Manifest::parse(THORAX7).unwrap();
        assert_eq!(m.num_classes, 8);
        assert_eq!(m.labels[6], "heart");
        assert_eq!((m.patch, m.step, m.lcc), (160, 0.8, false));
        assert_eq!(m.largest_component, ["trachea", "heart"]);
        assert_eq!(m.min_component_mm3, 0.0);
        assert_eq!(m.min_component_mm3_by, [("heart".to_string(), 100.0)]);
        assert_eq!(m.body_threshold, -500.0);
        m.check_labels(crate::fennec::FennecModel::Thorax7.classes())
            .unwrap();
        assert!(m
            .check_labels(crate::fennec::FennecModel::Abdomen14.classes())
            .is_err());
        let c = m.config();
        assert_eq!(c.patch_size, [160; 3]);
        assert_eq!(c.strides[0], [1, 1, 1]);
        assert_eq!(c.strides[4], [2, 2, 2]);
        assert_eq!(c.n_conv_per_stage_decoder, [1, 1, 1, 1]);
        assert!(
            matches!(c.arch, Arch::ResidualEncoder { ref blocks_per_stage } if blocks_per_stage == &[1, 2, 2, 2, 2])
        );
        // Another format or architecture is refused.
        assert!(Manifest::parse(&THORAX7.replace("\"format\": 1", "\"format\": 2")).is_err());
        assert!(Manifest::parse(&THORAX7.replace("ResidualEncoderUNet", "PlainConvUNet")).is_err());
        assert!(
            Manifest::parse(&THORAX7.replace("\"num_classes\": 8", "\"num_classes\": 9")).is_err()
        );
    }

    #[test]
    fn checkpoint_names_become_the_networks() {
        assert_eq!(
            network_name("decoder.encoder.stem.convs.0.all_modules.0.weight"),
            "encoder.stem.convs.0.conv.weight"
        );
        assert_eq!(
            network_name("decoder.encoder.stages.2.blocks.0.skip.1.all_modules.1.bias"),
            "encoder.stages.2.blocks.0.skip.1.norm.bias"
        );
        assert_eq!(
            network_name("decoder.stages.0.convs.0.all_modules.1.weight"),
            "decoder.stages.0.convs.0.norm.weight"
        );
        assert_eq!(
            network_name("decoder.seg_layers.3.bias"),
            "decoder.seg_layers.3.bias"
        );
        assert_eq!(
            network_name("decoder.transpconvs.1.weight"),
            "decoder.transpconvs.1.weight"
        );
    }
}
