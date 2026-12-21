//! FennecLens: the age, sex, weight and height of the adult in a CT,
//! estimated from the scan itself.
//!
//! Reference: Mokhtari & Mokhtari, *FennecLens: Open Estimation of Age,
//! Sex, Height and Weight from CT*, arXiv:2612.31303; `fennecseg estimate`
//! of the `fennecseg` library 0.4.0 (`estimate.py`, `lensfusion.py`,
//! `lensimage.py`), package `lens` 0.3.0 on the hub (Apache-2.0). Trained
//! on 7,646 adult scans of 12 open datasets; scored once on 1,991 PET/CT
//! scans it never saw: weight within 4.4 kg, height 4.0 cm, age 5.3 years on
//! average, sex 99.2% right. For adults (18 and over), for research and
//! population studies: not a medical device, not for one patient's care.
//! Age is pulled toward the middle (people under 40 come out about 10 years
//! too old, over 80 about 7 too young), weight about 10 kg too low above
//! 100 kg.
//!
//! How (each step in its module):
//!
//! 1. The CT on a 1.5 mm grid in the canonical orientation, in whole HU
//!    ([`measure::Ct15`]).
//! 2. Six FennecSeg models segment it on that grid (abdomen14 0.3.0,
//!    thorax7, spine26, skeleton11, muscles10, limbs28 0.1.0; limbs28 only
//!    tells whether the legs are in the scan), and about 400 measurements
//!    are taken from their masks and from the body ([`measure`]).
//! 3. The image model: front and side projections of the CT read by a
//!    ConvNeXt-Tiny ([`image`], [`convnext`]).
//! 4. The measurement models, stacked and released with the image model's
//!    estimates, and the "unknown" flags ([`fusion`]): weight is the mean of
//!    the hybrid measurement model and the image model, height of the
//!    measurement stack and the image model, age the measurement stack, sex
//!    the stack of the measurement models and the image model on logits.
//!
//! The package lives beside the segmentation models, in
//! `<models>/fennecseg/fennecseg-lens-v0.3.0/` (`model.json`, `fusion.json`,
//! `image.json`, `image.safetensors`; 71 MB).

pub mod convnext;
pub mod fusion;
pub mod image;
pub mod measure;
pub mod ndimage;

use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::pipeline::{self, Canonical, Loaded, RasMap};
use super::{FennecModel, DIR};
use crate::autoseg::DevicePref;
use crate::nn::cache::RemoteFile;
use crate::progress::{Progress, ProgressSink, CANCELLED};
use crate::volume::Volume;
pub use fusion::{Coverage, ImageEstimate, TargetEstimate};
pub use measure::{Ct15, Features};

/// The release run here.
pub const VERSION: &str = "0.3.0";

/// The segmentation models the measurements come from, at the releases
/// the package names (checked against its `model.json`).
pub const SEGMENTATION: [FennecModel; 6] = [
    FennecModel::Abdomen14,
    FennecModel::Thorax7,
    FennecModel::Spine26,
    FennecModel::Skeleton11,
    FennecModel::Muscles10,
    FennecModel::Limbs28,
];

macro_rules! lens_file {
    ($name:literal, $bytes:literal) => {
        RemoteFile {
            name: $name,
            url: concat!(
                "https://huggingface.co/amine0110/fennecseg/resolve/lens-v0.3.0/lens/",
                $name
            ),
            bytes: $bytes,
        }
    };
}

/// The package's files at hub tag `lens-v0.3.0`.
pub static FILES: [RemoteFile; 4] = [
    lens_file!("model.json", 2946),
    lens_file!("fusion.json", 15_494_644),
    lens_file!("image.json", 437),
    lens_file!("image.safetensors", 55_662_544),
];

/// The package folder's name, beside the segmentation models'.
pub const FOLDER: &str = "fennecseg-lens-v0.3.0";

/// The package folder under the model root.
pub fn dir(root: &Path) -> PathBuf {
    root.join(DIR).join(FOLDER)
}

/// Bytes of the package alone.
pub fn package_bytes() -> u64 {
    FILES.iter().map(|f| f.bytes).sum()
}

/// Bytes still to download before an estimate runs offline: the package
/// and the six segmentation models.
pub fn download_needed(root: &Path) -> u64 {
    crate::nn::cache::download_needed(&FILES, &dir(root))
        + SEGMENTATION
            .iter()
            .map(|m| super::download_needed(*m, root))
            .sum::<u64>()
}

/// Fetch whatever of the package and its six models is missing.
pub fn ensure(root: &Path, sink: &dyn ProgressSink) -> Result<PathBuf> {
    let d = dir(root);
    for f in &FILES {
        f.ensure(&d, sink)?;
    }
    for m in SEGMENTATION {
        super::ensure(m, root, sink)?;
    }
    Ok(d)
}

/// A loaded package: its fusion models and its image model.
pub struct Lens {
    pub fusion: fusion::Fusion,
    pub image: image::ImageMember,
}

impl Lens {
    pub fn load(dir: &Path) -> Result<Lens> {
        let p = dir.join("model.json");
        let text = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let m: Value = serde_json::from_str(&text).context("lens model.json is not JSON")?;
        if m.get("kind").and_then(Value::as_str) != Some("estimator") {
            bail!("{} is not an estimator package", dir.display());
        }
        let seg = m
            .get("segmentation")
            .and_then(Value::as_object)
            .context("lens model.json: segmentation missing")?;
        for (fam, ver) in seg {
            let model = FennecModel::from_family(fam)
                .with_context(|| format!("the lens needs an unknown model {fam}"))?;
            if !SEGMENTATION.contains(&model) || ver.as_str() != Some(model.version()) {
                bail!("the lens needs {fam} {ver}, which this version does not run");
            }
        }
        if seg.len() != SEGMENTATION.len() {
            bail!("the lens names {} segmentation models, not six", seg.len());
        }
        if !dir.join("fusion.json").is_file() {
            bail!("lens packages before 0.3 (trees.json) are not supported");
        }
        let fp = dir.join("fusion.json");
        let ftext =
            std::fs::read_to_string(&fp).with_context(|| format!("read {}", fp.display()))?;
        Ok(Lens {
            fusion: fusion::Fusion::parse(&ftext)?,
            image: image::ImageMember::load(dir)?,
        })
    }
}

/// One answer: the estimate, whether to trust it, and why not.
#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    pub value: f64,
    /// False is the reference's "unknown": the scan does not show the body
    /// regions the estimate needs, or the confidence is below the cut-off.
    pub answered: bool,
    /// The reason when not answered.
    pub why: String,
    pub confidence: f64,
    /// Half-width of the predicted interval (weight, height, age).
    pub interval: Option<f64>,
}

impl Answer {
    fn of(t: &TargetEstimate) -> Answer {
        Answer {
            value: t.estimate,
            answered: t.answered,
            why: t.why.clone(),
            confidence: t.confidence,
            interval: t.interval,
        }
    }
}

/// The estimates of one scan.
#[derive(Clone, Debug)]
pub struct Estimate {
    pub weight_kg: Answer,
    pub height_cm: Answer,
    pub age: Answer,
    /// `value` is P(male).
    pub sex: Answer,
    /// The body regions the scan covers.
    pub region: &'static str,
    pub coverage: Coverage,
    /// The image model's own estimates.
    pub image: ImageEstimate,
    /// Every measurement, by name.
    pub features: Features,
    pub device: String,
    pub elapsed_secs: f64,
}

impl Estimate {
    /// `M` when P(male) is at least 0.5, `F` otherwise.
    pub fn sex_letter(&self) -> char {
        if self.sex.value >= 0.5 {
            'M'
        } else {
            'F'
        }
    }

    /// The reference's output as one JSON object (`Estimator.run`): the
    /// values rounded as it rounds them, an `_answered` flag and, when not,
    /// a `_why` per estimate.
    pub fn to_json(&self) -> Value {
        let r1 = |v: f64| measure::round_to(v, 1);
        let mut o = serde_json::Map::new();
        o.insert("weight_kg".into(), r1(self.weight_kg.value).into());
        o.insert("height_cm".into(), r1(self.height_cm.value).into());
        o.insert("age".into(), r1(self.age.value).into());
        o.insert("sex".into(), self.sex_letter().to_string().into());
        o.insert("p_male".into(), measure::round_to(self.sex.value, 3).into());
        for (k, a) in [
            ("weight_kg", &self.weight_kg),
            ("height_cm", &self.height_cm),
            ("age", &self.age),
            ("sex", &self.sex),
        ] {
            o.insert(format!("{k}_answered"), a.answered.into());
            if !a.why.is_empty() {
                o.insert(format!("{k}_why"), a.why.clone().into());
            }
        }
        Value::Object(o)
    }
}

/// The measurements and the image model's estimates of a CT on the 1.5 mm
/// grid, the segmentations run on `gpu` (or the CPU).
pub fn features(
    ct: &Ct15,
    lens: &Lens,
    root: &Path,
    gpu: Option<&crate::nn::device::GpuContext>,
    device_desc: &str,
    progress: &Progress,
) -> Result<(Features, ImageEstimate)> {
    let mut f = Features::new();
    progress.set_phase(0.15, 0.03);
    progress.report(0.0, "Measuring the body");
    measure::body_measures(ct, &mut f);
    let at = |r: usize, a: usize, s: usize| ct.at(r, a, s);
    let img = Canonical {
        map: RasMap::c_order(ct.dims),
        spacing: [measure::SP; 3],
        at: &at,
    };
    let n = SEGMENTATION.len() as f32;
    for (i, m) in SEGMENTATION.into_iter().enumerate() {
        if progress.cancelled() {
            bail!(CANCELLED);
        }
        progress.set_phase(0.18 + 0.7 * i as f32 / n, 0.7 / n);
        let loaded = Loaded::load(m, &m.dir(root), gpu, device_desc)?;
        let labels = pipeline::segment(&img, &loaded, progress)?;
        drop(loaded);
        measure::measure(
            ct,
            &labels,
            m.classes(),
            &format!("{}:", m.family()),
            &mut f,
        );
    }
    progress.set_phase(0.88, 0.12);
    progress.report(0.0, "Reading the projections");
    let est = lens.image.predict(ct)?;
    Ok((f, est))
}

/// Estimate age, sex, weight and height from a CT volume, downloading the
/// package and its models first if need be (about 500 MB). Blocking;
/// observe and cancel through `progress`.
pub fn estimate(
    volume: &Volume,
    device: DevicePref,
    root: &Path,
    progress: &Progress,
) -> Result<Estimate> {
    if volume.is_empty() {
        bail!("no image to estimate from");
    }
    let t = Instant::now();
    progress.set_phase(0.0, 0.1);
    let d = ensure(root, progress)?;
    if progress.cancelled() {
        bail!(CANCELLED);
    }
    let lens = Lens::load(&d)?;
    progress.set_phase(0.1, 0.05);
    progress.report(0.0, "Resampling to 1.5 mm");
    let ct = Ct15::from_volume(volume);
    let ((f, img), device) = pipeline::on_device(device, progress, |gpu, desc| {
        features(&ct, &lens, root, gpu, desc, progress)
    })?;
    from_features(&lens, f, img, device, t.elapsed().as_secs_f64())
}

/// The estimate from measurements already taken.
pub fn from_features(
    lens: &Lens,
    features: Features,
    image: ImageEstimate,
    device: String,
    elapsed_secs: f64,
) -> Result<Estimate> {
    let out = lens.fusion.predict(&features, Some(&image))?;
    let get = |name: &str| -> Result<Answer> {
        out.iter()
            .find(|t| t.target == name)
            .map(Answer::of)
            .with_context(|| format!("fusion.json has no target {name}"))
    };
    Ok(Estimate {
        weight_kg: get("weight_kg")?,
        height_cm: get("height_m")?,
        age: get("age")?,
        sex: get("sex")?,
        region: fusion::region(&features),
        coverage: fusion::coverage(&features),
        image,
        features,
        device,
        elapsed_secs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_package_and_its_models_are_listed_once() {
        let total: u64 = SEGMENTATION.iter().map(|m| m.bytes()).sum::<u64>() + package_bytes();
        let root = Path::new("no-such-root-for-the-test");
        assert_eq!(download_needed(root), total);
        assert!((500_000_000..520_000_000).contains(&total), "{total}");
        for f in &FILES {
            assert!(f.url.ends_with(f.name) && f.url.contains("/resolve/lens-v0.3.0/lens/"));
        }
        assert!(dir(root).ends_with("fennecseg/fennecseg-lens-v0.3.0"));
        assert_eq!(FOLDER, format!("fennecseg-lens-v{VERSION}"));
    }
}
