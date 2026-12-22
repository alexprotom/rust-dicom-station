//! FennecSeg: nine compact CT segmentation models, one small network per
//! group of structures, and FennecLens, the estimate of a patient's age, sex,
//! weight and height from the CT that six of them feed ([`lens`]).
//!
//! Reference: the `fennecseg` library of PYCAD (Mokhtari & Mokhtari,
//! *FennecSeg: Compact CT Segmentation Models that Match TotalSegmentator at
//! a Fraction of the Compute*, arXiv:2611.38223; code
//! <https://github.com/pycadd/FennecSeg>, library 0.4.0; weights
//! <https://huggingface.co/amine0110/fennecseg>, one immutable hub tag
//! `<family>-v<x.y.z>` per release). Code and weights are Apache-2.0; the
//! models are trained on the TotalSegmentator dataset (CC BY 4.0, Wasserthal
//! et al. 2023), `limbs28` also on ENHANCE.PET 1.6k (CC BY 4.0). Research use
//! only: not a medical device.
//!
//! **The networks** are nnU-Net's residual-encoder U-Net
//! (`dynamic_network_architectures` 0.4.4 `ResidualEncoderUNet`), the one
//! [`crate::autoseg::net`] already runs on the CPU and the GPU: five stages
//! of 24, 48, 96, 192 and 320 features, 1, 2, 2, 2, 2 residual blocks, one
//! convolution per decoder stage, a 1.5 mm grid and a 160-voxel patch for
//! every model; only the class count differs. A model package is a folder
//! with `model.json` (architecture, label table, spacing, intensity window,
//! post-processing) and `weights.safetensors`, read by [`manifest`]; the
//! label tables are also compiled in here, so the registry can list a model
//! before it is downloaded, and a downloaded manifest that disagrees with
//! them is refused.
//!
//! **The pipeline** is FennecSeg's own, not nnU-Net's ([`pipeline`]): the
//! scan in nibabel's closest canonical orientation (RAS, the array's first
//! axis toward the patient's right), PyTorch trilinear resampling with
//! `align_corners=False` to the model's spacing unless the scan is within 1%
//! of it, a crop to the voxels above -500 HU with an 8-voxel margin, the
//! intensity window and z-score of the manifest, windows of 160 voxels at a
//! step of 0.8 patch whose *softmax* probabilities (not logits) are summed
//! under a Gaussian weight, the mean probabilities interpolated back onto the
//! scan's grid (grid sampling, `align_corners=False`, border padding) and the
//! argmax taken there, then the model's removal of small pieces.
//!
//! **Where the files live**: `<models>/fennecseg/fennecseg-<family>-v<version>/`,
//! the folder name the reference library itself uses for a local model
//! directory (`Estimator.models(models_dir=...)`), so a folder made by one is
//! read by the other.

pub mod lens;
pub mod manifest;
pub mod pipeline;
#[cfg(test)]
mod reference;

use anyhow::Result;
use std::path::{Path, PathBuf};

use crate::autoseg::{organ_hits, AutosegResult, DevicePref};
use crate::nn::cache::RemoteFile;
use crate::progress::{Progress, ProgressSink};
use crate::volume::Volume;

/// The engine's folder under the model root.
pub const DIR: &str = "fennecseg";

/// One FennecSeg model: a group of structures, at the release the registry
/// runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FennecModel {
    Abdomen14,
    Thorax7,
    Spine26,
    Ribs26,
    Skeleton11,
    Muscles10,
    Vessels14,
    Organs9,
    Limbs28,
}

/// Every release file of one model: its manifest and its weights, at their
/// hub tag.
macro_rules! release {
    ($fam:literal, $ver:literal, $json:literal, $weights:literal) => {
        [
            RemoteFile {
                name: "model.json",
                url: concat!(
                    "https://huggingface.co/amine0110/fennecseg/resolve/",
                    $fam,
                    "-v",
                    $ver,
                    "/",
                    $fam,
                    "/model.json"
                ),
                bytes: $json,
            },
            RemoteFile {
                name: "weights.safetensors",
                url: concat!(
                    "https://huggingface.co/amine0110/fennecseg/resolve/",
                    $fam,
                    "-v",
                    $ver,
                    "/",
                    $fam,
                    "/weights.safetensors"
                ),
                bytes: $weights,
            },
        ]
    };
}

static ABDOMEN14: [&str; 14] = [
    "spleen",
    "kidney_right",
    "kidney_left",
    "gallbladder",
    "liver",
    "stomach",
    "pancreas",
    "adrenal_gland_right",
    "adrenal_gland_left",
    "esophagus",
    "duodenum",
    "aorta",
    "inferior_vena_cava",
    "portal_vein_and_splenic_vein",
];
static THORAX7: [&str; 7] = [
    "lung_upper_lobe_left",
    "lung_lower_lobe_left",
    "lung_upper_lobe_right",
    "lung_middle_lobe_right",
    "lung_lower_lobe_right",
    "trachea",
    "heart",
];
static SPINE26: [&str; 26] = [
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
    "vertebrae_L6",
    "sacrum",
];
static RIBS26: [&str; 26] = [
    "rib_left_1",
    "rib_left_2",
    "rib_left_3",
    "rib_left_4",
    "rib_left_5",
    "rib_left_6",
    "rib_left_7",
    "rib_left_8",
    "rib_left_9",
    "rib_left_10",
    "rib_left_11",
    "rib_left_12",
    "rib_right_1",
    "rib_right_2",
    "rib_right_3",
    "rib_right_4",
    "rib_right_5",
    "rib_right_6",
    "rib_right_7",
    "rib_right_8",
    "rib_right_9",
    "rib_right_10",
    "rib_right_11",
    "rib_right_12",
    "sternum",
    "costal_cartilages",
];
static SKELETON11: [&str; 11] = [
    "skull",
    "humerus_left",
    "humerus_right",
    "scapula_left",
    "scapula_right",
    "clavicula_left",
    "clavicula_right",
    "femur_left",
    "femur_right",
    "hip_left",
    "hip_right",
];
static MUSCLES10: [&str; 10] = [
    "gluteus_maximus_left",
    "gluteus_maximus_right",
    "gluteus_medius_left",
    "gluteus_medius_right",
    "gluteus_minimus_left",
    "gluteus_minimus_right",
    "autochthon_left",
    "autochthon_right",
    "iliopsoas_left",
    "iliopsoas_right",
];
static VESSELS14: [&str; 14] = [
    "pulmonary_vein",
    "brachiocephalic_trunk",
    "subclavian_artery_right",
    "subclavian_artery_left",
    "common_carotid_artery_right",
    "common_carotid_artery_left",
    "brachiocephalic_vein_left",
    "brachiocephalic_vein_right",
    "atrial_appendage_left",
    "superior_vena_cava",
    "iliac_artery_left",
    "iliac_artery_right",
    "iliac_vena_left",
    "iliac_vena_right",
];
static ORGANS9: [&str; 9] = [
    "brain",
    "spinal_cord",
    "thyroid_gland",
    "small_bowel",
    "colon",
    "urinary_bladder",
    "prostate",
    "kidney_cyst_left",
    "kidney_cyst_right",
];
static LIMBS28: [&str; 28] = [
    "humerus_left",
    "humerus_right",
    "scapula_left",
    "scapula_right",
    "femur_left",
    "femur_right",
    "radius_left",
    "radius_right",
    "ulna_left",
    "ulna_right",
    "carpal_left",
    "carpal_right",
    "metacarpal_left",
    "metacarpal_right",
    "fingers_left",
    "fingers_right",
    "patella_left",
    "patella_right",
    "tibia_left",
    "tibia_right",
    "fibula_left",
    "fibula_right",
    "tarsal_left",
    "tarsal_right",
    "metatarsal_left",
    "metatarsal_right",
    "toes_left",
    "toes_right",
];

static FILES_ABDOMEN14: [RemoteFile; 2] = release!("abdomen14", "0.3.0", 2524, 71_998_088);
static FILES_THORAX7: [RemoteFile; 2] = release!("thorax7", "0.1.0", 2007, 71_987_888);
static FILES_SPINE26: [RemoteFile; 2] = release!("spine26", "0.1.0", 2773, 72_015_560);
static FILES_RIBS26: [RemoteFile; 2] = release!("ribs26", "0.1.0", 2619, 72_015_560);
static FILES_SKELETON11: [RemoteFile; 2] = release!("skeleton11", "0.1.0", 1981, 71_993_720);
static FILES_MUSCLES10: [RemoteFile; 2] = release!("muscles10", "0.1.0", 2080, 71_992_264);
static FILES_VESSELS14: [RemoteFile; 2] = release!("vessels14", "0.1.0", 2548, 71_998_088);
static FILES_ORGANS9: [RemoteFile; 2] = release!("organs9", "0.1.0", 2222, 71_990_808);
static FILES_LIMBS28: [RemoteFile; 2] = release!("limbs28", "0.1.0", 2091, 72_018_472);

impl FennecModel {
    pub const ALL: [FennecModel; 9] = [
        FennecModel::Abdomen14,
        FennecModel::Thorax7,
        FennecModel::Spine26,
        FennecModel::Ribs26,
        FennecModel::Skeleton11,
        FennecModel::Muscles10,
        FennecModel::Vessels14,
        FennecModel::Organs9,
        FennecModel::Limbs28,
    ];

    /// The model's family name in the library and on the hub (`abdomen14`).
    pub fn family(self) -> &'static str {
        match self {
            FennecModel::Abdomen14 => "abdomen14",
            FennecModel::Thorax7 => "thorax7",
            FennecModel::Spine26 => "spine26",
            FennecModel::Ribs26 => "ribs26",
            FennecModel::Skeleton11 => "skeleton11",
            FennecModel::Muscles10 => "muscles10",
            FennecModel::Vessels14 => "vessels14",
            FennecModel::Organs9 => "organs9",
            FennecModel::Limbs28 => "limbs28",
        }
    }

    /// The release run here: the one FennecLens 0.3.0 was trained on for
    /// the six it reads, the only one published for the rest.
    pub fn version(self) -> &'static str {
        match self {
            FennecModel::Abdomen14 => "0.3.0",
            _ => "0.1.0",
        }
    }

    /// The model a family name (`thorax7`, `fennec_thorax7`) names.
    pub fn from_family(name: &str) -> Option<FennecModel> {
        let n = name.trim();
        let n = n.strip_prefix("fennec_").unwrap_or(n);
        Self::ALL
            .into_iter()
            .find(|m| m.family().eq_ignore_ascii_case(n))
    }

    /// Registry key (`zoo::AutoModel::key`).
    pub fn key(self) -> &'static str {
        match self {
            FennecModel::Abdomen14 => "fennec_abdomen14",
            FennecModel::Thorax7 => "fennec_thorax7",
            FennecModel::Spine26 => "fennec_spine26",
            FennecModel::Ribs26 => "fennec_ribs26",
            FennecModel::Skeleton11 => "fennec_skeleton11",
            FennecModel::Muscles10 => "fennec_muscles10",
            FennecModel::Vessels14 => "fennec_vessels14",
            FennecModel::Organs9 => "fennec_organs9",
            FennecModel::Limbs28 => "fennec_limbs28",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            FennecModel::Abdomen14 => "FennecSeg abdomen (14)",
            FennecModel::Thorax7 => "FennecSeg thorax (7)",
            FennecModel::Spine26 => "FennecSeg spine (26)",
            FennecModel::Ribs26 => "FennecSeg ribs (26)",
            FennecModel::Skeleton11 => "FennecSeg skeleton (11)",
            FennecModel::Muscles10 => "FennecSeg muscles (10)",
            FennecModel::Vessels14 => "FennecSeg vessels (14)",
            FennecModel::Organs9 => "FennecSeg organs (9)",
            FennecModel::Limbs28 => "FennecSeg limbs (28)",
        }
    }

    pub fn detail(self) -> &'static str {
        match self {
            FennecModel::Abdomen14 => {
                "Spleen, kidneys, gallbladder, liver, stomach, pancreas, adrenal glands, \
                 oesophagus, duodenum, aorta, inferior vena cava, portal and splenic veins \
                 (1.5 mm, one small network; Dice 0.884 on TotalSegmentator's test split)."
            }
            FennecModel::Thorax7 => {
                "The five lung lobes, trachea and heart (1.5 mm; Dice 0.917 on \
                 TotalSegmentator's test split)."
            }
            FennecModel::Spine26 => {
                "Vertebrae C1 to L6 and the sacrum (1.5 mm; Dice 0.894 on \
                 TotalSegmentator's test split)."
            }
            FennecModel::Ribs26 => {
                "The 24 ribs, sternum and costal cartilages (1.5 mm; Dice 0.893 on \
                 TotalSegmentator's test split)."
            }
            FennecModel::Skeleton11 => {
                "Skull, humeri, scapulae, clavicles, femurs and hip bones (1.5 mm; Dice \
                 0.888 on TotalSegmentator's test split)."
            }
            FennecModel::Muscles10 => {
                "Gluteus maximus, medius and minimus, deep back muscles, iliopsoas (1.5 mm; \
                 Dice 0.946 on TotalSegmentator's test split)."
            }
            FennecModel::Vessels14 => {
                "Pulmonary vein, brachiocephalic trunk, subclavian and common carotid \
                 arteries, brachiocephalic veins, left atrial appendage, superior vena \
                 cava, iliac arteries and veins (1.5 mm; Dice 0.860)."
            }
            FennecModel::Organs9 => {
                "Brain, spinal cord, thyroid, small bowel, colon, urinary bladder, \
                 prostate, kidney cysts (1.5 mm; Dice 0.724 on TotalSegmentator's test \
                 split)."
            }
            FennecModel::Limbs28 => {
                "Arm, hand, leg and foot bones: humeri, scapulae, femurs, radii, ulnae, \
                 carpals, metacarpals, fingers, patellae, tibiae, fibulae, tarsals, \
                 metatarsals, toes (1.5 mm; Dice 0.922 on held-out ENHANCE.PET scans)."
            }
        }
    }

    /// Label `l` of the output is `classes()[l - 1]`, as in `model.json`.
    pub fn classes(self) -> &'static [&'static str] {
        match self {
            FennecModel::Abdomen14 => &ABDOMEN14,
            FennecModel::Thorax7 => &THORAX7,
            FennecModel::Spine26 => &SPINE26,
            FennecModel::Ribs26 => &RIBS26,
            FennecModel::Skeleton11 => &SKELETON11,
            FennecModel::Muscles10 => &MUSCLES10,
            FennecModel::Vessels14 => &VESSELS14,
            FennecModel::Organs9 => &ORGANS9,
            FennecModel::Limbs28 => &LIMBS28,
        }
    }

    /// The release's two files.
    pub fn files(self) -> &'static [RemoteFile; 2] {
        match self {
            FennecModel::Abdomen14 => &FILES_ABDOMEN14,
            FennecModel::Thorax7 => &FILES_THORAX7,
            FennecModel::Spine26 => &FILES_SPINE26,
            FennecModel::Ribs26 => &FILES_RIBS26,
            FennecModel::Skeleton11 => &FILES_SKELETON11,
            FennecModel::Muscles10 => &FILES_MUSCLES10,
            FennecModel::Vessels14 => &FILES_VESSELS14,
            FennecModel::Organs9 => &FILES_ORGANS9,
            FennecModel::Limbs28 => &FILES_LIMBS28,
        }
    }

    /// The package folder's name: `fennecseg-<family>-v<version>`.
    pub fn folder(self) -> &'static str {
        match self {
            FennecModel::Abdomen14 => "fennecseg-abdomen14-v0.3.0",
            FennecModel::Thorax7 => "fennecseg-thorax7-v0.1.0",
            FennecModel::Spine26 => "fennecseg-spine26-v0.1.0",
            FennecModel::Ribs26 => "fennecseg-ribs26-v0.1.0",
            FennecModel::Skeleton11 => "fennecseg-skeleton11-v0.1.0",
            FennecModel::Muscles10 => "fennecseg-muscles10-v0.1.0",
            FennecModel::Vessels14 => "fennecseg-vessels14-v0.1.0",
            FennecModel::Organs9 => "fennecseg-organs9-v0.1.0",
            FennecModel::Limbs28 => "fennecseg-limbs28-v0.1.0",
        }
    }

    /// The package folder under the model root.
    pub fn dir(self, root: &Path) -> PathBuf {
        root.join(DIR).join(self.folder())
    }

    /// Published bytes of the release.
    pub fn bytes(self) -> u64 {
        self.files().iter().map(|f| f.bytes).sum()
    }
}

/// Bytes still to download before `model` runs offline.
pub fn download_needed(model: FennecModel, root: &Path) -> u64 {
    crate::nn::cache::download_needed(model.files(), &model.dir(root))
}

/// The model's package folder, its files fetched first if they are not
/// there yet.
pub fn ensure(model: FennecModel, root: &Path, sink: &dyn ProgressSink) -> Result<PathBuf> {
    let dir = model.dir(root);
    for f in model.files() {
        f.ensure(&dir, sink)?;
    }
    Ok(dir)
}

/// Segment `volume` with `model` (downloaded first if need be), the labels
/// on the volume's own grid. Blocking; observe and cancel through
/// `progress`.
pub fn run(
    volume: &Volume,
    model: FennecModel,
    device: DevicePref,
    root: &Path,
    progress: &Progress,
) -> Result<AutosegResult> {
    let t = std::time::Instant::now();
    let out = pipeline::run_on_volume(volume, model, device, root, progress)?;
    let organs = organ_hits(&out.labels, volume.spacing, model.classes());
    progress.report(1.0, "Auto-segmentation finished");
    Ok(AutosegResult {
        labels: out.labels,
        dims: volume.dims,
        organs,
        extra: Vec::new(),
        statistics: Vec::new(),
        roi_subset: Vec::new(),
        model: model.key().to_string(),
        model_label: model.label().to_string(),
        classes: model.classes(),
        device: out.device,
        elapsed_secs: t.elapsed().as_secs_f64(),
        frame_of_reference_uid: volume.frame_of_reference_uid.clone(),
        volume_dims: volume.dims,
        notes: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_have_distinct_keys_folders_and_hub_tags() {
        let mut keys: Vec<&str> = FennecModel::ALL.iter().map(|m| m.key()).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), FennecModel::ALL.len());
        for m in FennecModel::ALL {
            assert_eq!(FennecModel::from_family(m.family()), Some(m));
            assert_eq!(FennecModel::from_family(m.key()), Some(m));
            let n: usize = m
                .family()
                .trim_start_matches(char::is_alphabetic)
                .parse()
                .unwrap();
            assert_eq!(m.classes().len(), n, "{m:?}");
            for f in m.files() {
                let tag = format!("/resolve/{}-v{}/{}/", m.family(), m.version(), m.family());
                assert!(f.url.contains(&tag), "{}", f.url);
                assert!(f.url.ends_with(f.name));
            }
            assert!(m.bytes() > 70_000_000);
            assert_eq!(
                m.folder(),
                format!("fennecseg-{}-v{}", m.family(), m.version())
            );
        }
        assert_eq!(
            FennecModel::Thorax7.dir(Path::new("m")),
            Path::new("m")
                .join("fennecseg")
                .join("fennecseg-thorax7-v0.1.0")
        );
    }
}
