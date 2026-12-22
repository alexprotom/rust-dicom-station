//! Is an image a CT or an MR? TotalSegmentator's `totalseg_get_modality`
//! (`totalsegmentator/bin/totalseg_get_modality.py`, 2.18), natively.
//!
//! Five gradient-boosted classifiers (XGBoost, `binary:logistic`, 100 trees
//! each, one per cross-validation fold) vote; the answer is `ct` when fewer
//! than half say MR, and its probability the share that agree.
//!
//! * By the image values (the default): four features of the whole image,
//!   its mean, standard deviation (population), minimum and maximum. Fast,
//!   and right as long as the values are the scanner's (Hounsfield units
//!   for a CT).
//! * By the structures (`-n`, for images whose values were rescaled): the
//!   MR `total` model at 3 mm segments the image, and the features are the
//!   medians of the image scaled to 0..1 inside 16 structures (brain,
//!   oesophagus, colon, spinal cord, scapulae, femurs, hips, glutei maximi,
//!   autochthons, iliopsoas), border-touching structures included. Upstream
//!   takes those medians on the 3 mm grid the model ran on; here they are
//!   taken on the image's own grid ([`super::stats`]).
//!
//! The classifiers are files of TotalSegmentator's package (Apache-2.0),
//! saved by XGBoost as UBJSON ([`crate::nn::ubjson`]); they are downloaded
//! once from the repository at a fixed commit into
//! `<models>/totalsegmentator/modality_classifiers/`. A tree goes left when
//! the feature, as a `float32`, is below its split (XGBoost's `<`), the
//! leaves are summed in `float32` in tree order onto the base margin
//! (`logit(base_score)`), and a fold says MR when the sigmoid of that sum
//! is above 0.5, as `XGBClassifier.predict` decides. Fold 0 of each set is
//! committed as a fixture (`tests/data/totalseg-modality-*.ubj`) and held
//! to an independent evaluation of the same file (`totalseg-ops.json`).

use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::path::{Path, PathBuf};

use crate::nn::cache;
use crate::nn::device::DevicePref;
use crate::progress::{Progress, CANCELLED};
use crate::volume::Volume;

/// TotalSegmentator's commit the classifier files are taken from.
pub const UPSTREAM_COMMIT: &str = "88060518cc3d556fbcf1894d05f1d1e65de52277";

/// The structures whose medians the normalized classifiers read, in their
/// feature order (`get_modality_from_rois`).
pub const NORMALIZED_ROIS: [&str; 16] = [
    "brain",
    "esophagus",
    "colon",
    "spinal_cord",
    "scapula_left",
    "scapula_right",
    "femur_left",
    "femur_right",
    "hip_left",
    "hip_right",
    "gluteus_maximus_left",
    "gluteus_maximus_right",
    "autochthon_left",
    "autochthon_right",
    "iliopsoas_left",
    "iliopsoas_right",
];

/// Which classifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// The image's mean, standard deviation, minimum and maximum.
    Values,
    /// Medians of the normalized image in [`NORMALIZED_ROIS`].
    Structures,
}

impl Method {
    fn stem(self) -> &'static str {
        match self {
            Method::Values => "modality_classifiers_2025_02_24.json",
            Method::Structures => "modality_classifiers_normalized_2025_02_24.json",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Method::Values => "values",
            Method::Structures => "structures",
        }
    }

    pub fn from_key(key: &str) -> Option<Method> {
        match key.trim().to_ascii_lowercase().as_str() {
            "values" | "image" => Some(Method::Values),
            "structures" | "normalized" | "rois" => Some(Method::Structures),
            _ => None,
        }
    }
}

/// One fold's classifier.
#[derive(Clone, Debug)]
pub struct Booster {
    /// `logit(base_score)`, the margin before any tree.
    pub base_margin: f32,
    pub features: usize,
    trees: Vec<Tree>,
}

#[derive(Clone, Debug)]
struct Tree {
    left: Vec<i32>,
    right: Vec<i32>,
    feature: Vec<u32>,
    /// The split value of an inner node, the leaf value of a leaf.
    cond: Vec<f32>,
    default_left: Vec<bool>,
}

fn ints(v: &Value, what: &str) -> Result<Vec<i64>> {
    v.as_array()
        .with_context(|| format!("{what}: not an array"))?
        .iter()
        .map(|x| {
            x.as_i64()
                .with_context(|| format!("{what}: not an integer"))
        })
        .collect()
}

impl Booster {
    /// A classifier from XGBoost's model document (UBJSON or JSON, parsed).
    pub fn from_value(doc: &Value) -> Result<Booster> {
        let l = &doc["learner"];
        let objective = l["objective"]["name"].as_str().unwrap_or("");
        if objective != "binary:logistic" {
            bail!("classifier objective '{objective}', expected binary:logistic");
        }
        let p = &l["learner_model_param"];
        let base: f32 = p["base_score"]
            .as_str()
            .context("base_score")?
            .trim_matches(|c| c == '[' || c == ']')
            .parse()
            .context("base_score")?;
        let features: usize = p["num_feature"]
            .as_str()
            .and_then(|s| s.parse().ok())
            .context("num_feature")?;
        // XGBoost's ProbToMargin for the logistic objective, in float.
        let base_margin = -((1.0f32 / base) - 1.0).ln();
        let mut trees = Vec::new();
        for t in l["gradient_booster"]["model"]["trees"]
            .as_array()
            .context("trees")?
        {
            let left = ints(&t["left_children"], "left_children")?;
            let right = ints(&t["right_children"], "right_children")?;
            let feature = ints(&t["split_indices"], "split_indices")?;
            let default_left = ints(&t["default_left"], "default_left")?;
            let cond: Vec<f32> = t["split_conditions"]
                .as_array()
                .context("split_conditions")?
                .iter()
                .map(|x| x.as_f64().map(|f| f as f32).context("split_conditions"))
                .collect::<Result<_>>()?;
            let n = left.len();
            if n == 0
                || [right.len(), feature.len(), default_left.len(), cond.len()]
                    .iter()
                    .any(|&m| m != n)
            {
                bail!("a tree's arrays disagree in length");
            }
            if t["split_type"]
                .as_array()
                .is_some_and(|s| s.iter().any(|x| x.as_i64() != Some(0)))
            {
                bail!("categorical splits are not supported");
            }
            for i in 0..n {
                let (a, b) = (left[i], right[i]);
                let inner_bad = a != -1 && (a < 0 || b < 0 || a as usize >= n || b as usize >= n);
                let feature_bad = feature[i] < 0 || feature[i] as usize >= features.max(1);
                if inner_bad || feature_bad {
                    bail!("a tree refers outside itself");
                }
            }
            trees.push(Tree {
                left: left.iter().map(|&x| x as i32).collect(),
                right: right.iter().map(|&x| x as i32).collect(),
                feature: feature.iter().map(|&x| x as u32).collect(),
                cond,
                default_left: default_left.iter().map(|&x| x != 0).collect(),
            });
        }
        // A model saved after early stopping predicts with its best
        // iteration's trees only, as XGBClassifier.predict does.
        if let Some(best) = l["attributes"]["best_iteration"]
            .as_str()
            .and_then(|s| s.parse::<usize>().ok())
        {
            trees.truncate(best + 1);
        }
        Ok(Booster {
            base_margin,
            features,
            trees,
        })
    }

    /// The margin (log-odds of MR) for `x`, as `float32`s.
    pub fn margin(&self, x: &[f32]) -> f32 {
        let mut acc = 0f32;
        for t in &self.trees {
            let mut i = 0usize;
            while t.left[i] != -1 {
                let f = x.get(t.feature[i] as usize).copied().unwrap_or(f32::NAN);
                let left = if f.is_nan() {
                    t.default_left[i]
                } else {
                    f < t.cond[i]
                };
                i = if left { t.left[i] } else { t.right[i] } as usize;
            }
            acc += t.cond[i];
        }
        acc + self.base_margin
    }

    /// 1 (MR) when the probability is above 0.5, else 0 (CT).
    pub fn predict_class(&self, x: &[f32]) -> u8 {
        let p = 1.0f32 / (1.0 + (-self.margin(x)).exp());
        u8::from(p > 0.5)
    }
}

/// What the classifiers say.
#[derive(Clone, Debug, PartialEq)]
pub struct ModalityEstimate {
    /// `"ct"` or `"mr"`.
    pub modality: &'static str,
    /// The share of the folds that say so.
    pub probability: f64,
    pub method: Method,
    /// The features the classifiers read.
    pub features: Vec<f64>,
}

impl ModalityEstimate {
    /// The DICOM Modality it names (`CT`, `MR`).
    pub fn dicom(&self) -> &'static str {
        if self.modality == "mr" {
            "MR"
        } else {
            "CT"
        }
    }
}

/// The vote of `folds` on `features` (`float64`, cast to `float32` as
/// XGBoost reads them).
pub fn vote(folds: &[Booster], features: &[f64], method: Method) -> ModalityEstimate {
    let x: Vec<f32> = features.iter().map(|&f| f as f32).collect();
    let n = folds.len().max(1) as f64;
    let mean = folds
        .iter()
        .map(|b| f64::from(b.predict_class(&x)))
        .sum::<f64>()
        / n;
    let (modality, probability) = if mean < 0.5 {
        ("ct", 1.0 - mean)
    } else {
        ("mr", mean)
    };
    ModalityEstimate {
        modality,
        probability,
        method,
        features: features.to_vec(),
    }
}

/// The four image features: mean, standard deviation (population),
/// minimum, maximum of every value of the volume, in `float64`.
pub fn image_features(volume: &Volume) -> [f64; 4] {
    let n = volume.data.len().max(1) as f64;
    let value = |r: i16| volume.rescale.value(f64::from(r));
    let mut sum = 0f64;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &r in &volume.data {
        let v = value(r);
        sum += v;
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let mean = sum / n;
    let var = volume
        .data
        .iter()
        .map(|&r| {
            let d = value(r) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    [mean, var.sqrt(), lo, hi]
}

/// The folder the classifier files are kept in.
pub fn classifier_dir(root: &Path) -> PathBuf {
    root.join(super::weights::Home::TotalSegmentator.subdir())
        .join("modality_classifiers")
}

/// Bytes still to download for `method` (five files of about 77 and
/// 104 KB).
pub fn download_needed(root: &Path, method: Method) -> u64 {
    let dir = classifier_dir(root);
    let each = match method {
        Method::Values => 76_696,
        Method::Structures => 104_500,
    };
    (0..5)
        .filter(|k| !dir.join(format!("{}.{k}", method.stem())).is_file())
        .count() as u64
        * each
}

/// The five classifiers of `method`, downloaded on first use.
pub fn load(root: &Path, method: Method, progress: &Progress) -> Result<Vec<Booster>> {
    let dir = classifier_dir(root);
    std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let mut out = Vec::with_capacity(5);
    for k in 0..5 {
        let name = format!("{}.{k}", method.stem());
        let path = dir.join(&name);
        if !path.is_file() {
            let url = format!(
                "https://raw.githubusercontent.com/wasserth/TotalSegmentator/\
                 {UPSTREAM_COMMIT}/totalsegmentator/resources/{name}"
            );
            let part = dir.join(format!("{name}.part"));
            cache::download_to_file(&url, &part, 100_000, "the modality classifiers", progress)?;
            std::fs::rename(&part, &path)
                .with_context(|| format!("move {} into place", path.display()))?;
        }
        if progress.cancelled() {
            bail!(CANCELLED);
        }
        let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let doc = crate::nn::ubjson::parse(&bytes)
            .with_context(|| format!("read the classifier {}", path.display()))?;
        out.push(Booster::from_value(&doc).with_context(|| format!("classifier {name}"))?);
    }
    Ok(out)
}

/// `totalseg_get_modality` on a volume, by its values.
pub fn estimate_by_values(
    volume: &Volume,
    root: &Path,
    progress: &Progress,
) -> Result<ModalityEstimate> {
    progress.set("Reading the modality classifiers");
    let folds = load(root, Method::Values, progress)?;
    progress.set("Measuring the image");
    let f = image_features(volume);
    Ok(vote(&folds, &f, Method::Values))
}

/// `totalseg_get_modality -n`: the MR `total` model at 3 mm, then the
/// normalized medians of [`NORMALIZED_ROIS`].
pub fn estimate_by_structures(
    volume: &Volume,
    root: &Path,
    device: DevicePref,
    progress: &Progress,
) -> Result<ModalityEstimate> {
    let folds = load(root, Method::Structures, progress)?;
    let task = &super::total::TOTAL_MR_FAST;
    let out = super::run_task_labels(
        volume,
        task,
        &super::NnOptions {
            device,
            ..Default::default()
        },
        root,
        (0.0, 0.95),
        progress,
    )?;
    progress.set("Measuring the structures");
    let classes: Vec<(u8, &str)> = NORMALIZED_ROIS
        .iter()
        .map(|n| {
            task.label_of(n)
                .map(|l| (l, *n))
                .with_context(|| format!("'{n}' is not a class of {}", task.key))
        })
        .collect::<Result<_>>()?;
    let stats = super::stats::basic_statistics(
        &out.labels,
        volume,
        &classes,
        &super::stats::StatsOptions {
            aggregation: super::stats::Aggregation::Median,
            exclude_at_border: false,
            normalized: true,
            extra: false,
        },
    );
    let f: Vec<f64> = stats.iter().map(|s| s.intensity).collect();
    Ok(vote(&folds, &f, Method::Structures))
}

#[cfg(test)]
mod tests {
    use super::super::post::tests::ops_fixture;
    use super::*;

    /// Fold 0 of each classifier set, as TotalSegmentator ships it
    /// (`tests/data/totalseg-modality-*.ubj`, Apache-2.0, from its
    /// repository at [`UPSTREAM_COMMIT`]): read by the UBJSON reader and run
    /// on the fixture's features, its margins are those an independent
    /// evaluation of the same file gave (`totalseg-ops.json`).
    #[test]
    fn fold_zero_gives_the_margins_of_an_independent_evaluation() {
        let f = &ops_fixture()["modality"];
        for (file, key, n) in [
            ("totalseg-modality-0.ubj", "plain", 4),
            ("totalseg-modality-normalized-0.ubj", "normalized", 16),
        ] {
            let path = format!("{}/../../tests/data/{file}", env!("CARGO_MANIFEST_DIR"));
            let bytes = std::fs::read(&path).expect("classifier fixture");
            let b = Booster::from_value(&crate::nn::ubjson::parse(&bytes).unwrap()).unwrap();
            assert_eq!(b.features, n);
            for case in f[key].as_array().unwrap() {
                let x: Vec<f32> = case["features"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect();
                let want = case["margins"][0].as_f64().unwrap() as f32;
                assert_eq!(b.margin(&x), want, "{key}: {x:?}");
            }
        }
    }

    /// A two-leaf tree built by hand: the split, the default direction for
    /// a missing value, the base margin and the vote.
    #[test]
    fn a_hand_made_forest_votes_as_xgboost_would() {
        let doc = serde_json::json!({
            "learner": {
                "objective": {"name": "binary:logistic"},
                "learner_model_param": {"base_score": "5E-1", "num_feature": "4"},
                "attributes": {},
                "gradient_booster": {"model": {"trees": [{
                    "left_children": [1, -1, -1],
                    "right_children": [2, -1, -1],
                    "split_indices": [2, 0, 0],
                    "split_conditions": [0.0, -0.75, 0.5],
                    "default_left": [1, 0, 0],
                    "split_type": [0, 0, 0]
                }]}}
            }
        });
        let b = Booster::from_value(&doc).unwrap();
        assert_eq!(b.base_margin, 0.0);
        // min < 0 (a CT's air): left, CT.
        assert_eq!(b.margin(&[0.0, 0.0, -1024.0, 0.0]), -0.75);
        assert_eq!(b.predict_class(&[0.0, 0.0, -1024.0, 0.0]), 0);
        // min = 0 is not below the split: right, MR.
        assert_eq!(b.predict_class(&[0.0, 0.0, 0.0, 0.0]), 1);
        // Missing: the default (left).
        assert_eq!(b.predict_class(&[0.0, 0.0, f32::NAN, 0.0]), 0);
        let folds = vec![b.clone(), b.clone(), b];
        let e = vote(&folds, &[0.0, 0.0, 5.0, 0.0], Method::Values);
        assert_eq!((e.modality, e.probability, e.dicom()), ("mr", 1.0, "MR"));
        assert_eq!(Method::from_key("normalized"), Some(Method::Structures));
    }

    #[test]
    fn image_features_are_the_mean_spread_and_range() {
        let mut v = Volume::empty();
        v.dims = [4, 1, 1];
        v.data = vec![-1000, 0, 0, 1000];
        let f = image_features(&v);
        assert_eq!(f, [0.0, (500_000.0f64).sqrt(), -1000.0, 1000.0]);
    }
}
