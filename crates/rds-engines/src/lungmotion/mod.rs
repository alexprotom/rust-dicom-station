//! The motion of the lungs' surface over one breath, predicted from one CT.
//!
//! Reference: MONAI-Physio (<https://github.com/Project-MONAI/monai-physio>,
//! code Apache-2.0, read at commit `506e41b`), its respiratory motion model:
//! a statistical shape model of the five lobes and a MeshGraphNet
//! ([`mgn`]) that takes a patient's shape coefficients and a stage of the
//! breath and gives a displacement for every vertex of the template surface.
//! Both were made from eleven patients of TCIA's 4D-Lung collection (103 to
//! 117, CC BY 3.0). The weights are the release asset
//! `physicsnemo_mgn_lung_motion.zip`, for which **no licence is stated**:
//! they are fetched when the user asks and never redistributed.
//!
//! **Stage.** The phase of the 4DCT divided by 100: 0.0 is the 0 % phase
//! (full inhale in that collection), 0.5 about full exhale, 0.9 the last.
//! Displacements are measured from the **70 % phase**, the one the shape
//! model was built on, so the CT a prediction starts from stands for a lung
//! near the end of exhale and the displacement at stage 0.7 is about zero.
//!
//! **Node features** are `[(template - mean) / scale, (coefficients - mean)
//! / scale, stage]`, the output times one scale is millimetres in patient
//! space (LPS). The shape coefficients are in standard deviations of the
//! shape model's modes; [`Template::shaped`] is the surface they describe.
//! Fitting them to a patient is not done here (the domain crate's
//! `breathing::fit`).
//!
//! **Files.** Four members of the archive are read by HTTP range, so the
//! fifteen training snapshots in it are not downloaded, and converted into
//! one `lung_motion.safetensors`.

pub mod mgn;
pub mod vtp;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::nn::cache::{self, StoreDtype, WTensor};
use crate::nn::params::Params;
use crate::nn::pickle::PthReader;
use crate::nn::remote_zip::{self, Member};
use crate::progress::{ProgressSink, CANCELLED};
use mgn::{Graph, MeshGraphNet, Shape};

/// The engine's folder under the model root.
pub const DIR: &str = "monai_physio";
/// The converted model, everything a run needs.
pub const CACHE_NAME: &str = "lung_motion.safetensors";
pub const LABEL: &str = "Lung motion (MONAI-Physio)";

const URL: &str = "https://github.com/Project-MONAI/monai-physio/releases/download/2026.07.1/\
                   physicsnemo_mgn_lung_motion.zip";
/// The whole archive, and the four members read from it.
const ZIP_BYTES: u64 = 97_270_332;
pub const DOWNLOAD_BYTES: u64 = 52_900_000;
const MEMBERS: [&str; 4] = [
    "mgn_stage_model.pt",
    "mgn_stage_model_metadata.json",
    "pca_model.json",
    "pca_mean_template.vtp",
];

/// The stage the shape model and the displacements are defined at.
pub const REFERENCE_STAGE: f64 = 0.7;
/// Modes of the shape model the network is conditioned on.
pub const MODES: usize = 6;
/// The coefficients' bound in the reference's fit, in standard deviations.
pub const COEFFICIENT_BOUND: f64 = 3.5;

/// The five lobes in the order of the template's labels (28 to 32 of
/// NV-Segment-CTMR), by the names TotalSegmentator gives them.
pub const LOBES: [&str; 5] = [
    "lung_upper_lobe_left",
    "lung_lower_lobe_left",
    "lung_upper_lobe_right",
    "lung_middle_lobe_right",
    "lung_lower_lobe_right",
];
const FIRST_LABEL: i32 = 28;

/// The shape model: a closed surface per lobe and how it varies.
pub struct Template {
    /// Patient space (LPS), mm, about the lungs' centre.
    pub points: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// Which of [`LOBES`] each triangle belongs to. Lobes that touch share
    /// their vertices there.
    pub lobe: Vec<u8>,
    /// Unit modes, `[mode][vertex][axis]` flat.
    modes: Vec<f32>,
    /// Standard deviation of each mode's coefficient, mm.
    pub deviations: [f64; MODES],
}

impl Template {
    /// One mode's displacement of a vertex for one standard deviation, mm.
    #[inline]
    pub fn mode(&self, m: usize, vertex: usize) -> [f64; 3] {
        let at = (m * self.points.len() + vertex) * 3;
        let s = self.deviations[m];
        [
            self.modes[at] as f64 * s,
            self.modes[at + 1] as f64 * s,
            self.modes[at + 2] as f64 * s,
        ]
    }

    /// One vertex of the surface with these coefficients.
    #[inline]
    pub fn vertex(&self, coefficients: &[f64; MODES], vertex: usize) -> [f64; 3] {
        let mut p = self.points[vertex].map(f64::from);
        for (m, &c) in coefficients.iter().enumerate() {
            let d = self.mode(m, vertex);
            for a in 0..3 {
                p[a] += c * d[a];
            }
        }
        p
    }

    /// The surface with these coefficients, in the template's own frame.
    pub fn shaped(&self, coefficients: &[f64; MODES]) -> Vec<[f64; 3]> {
        (0..self.points.len())
            .into_par_iter()
            .map(|v| self.vertex(coefficients, v))
            .collect()
    }
}

/// The normalisation constants stored with the checkpoint.
#[derive(Clone, Debug, PartialEq)]
struct Norm {
    coordinate: [(f32, f32); 3],
    coefficient: [(f32, f32); MODES],
    target: f32,
}

/// The model, ready to predict.
pub struct LungMotion {
    pub template: Template,
    norm: Norm,
    net: MeshGraphNet,
    graph: Graph,
}

/// The engine's folder under the model root `root`.
pub fn dir(root: &Path) -> PathBuf {
    root.join(DIR)
}

/// True when the model runs with no network access.
pub fn is_ready(root: &Path) -> bool {
    dir(root).join(CACHE_NAME).is_file()
}

/// Bytes the first run downloads (0 when the model is there).
pub fn download_needed(root: &Path) -> u64 {
    if is_ready(root) {
        0
    } else {
        DOWNLOAD_BYTES
    }
}

/// The network's sizes: those of the one published checkpoint, which
/// [`convert`] checks against its metadata.
const SHAPE: Shape = Shape {
    node_inputs: 3 + MODES + 1,
    edge_inputs: 4,
    outputs: 3,
    steps: 3,
    hidden: 128,
    layers: 2,
};

/// Fetch and convert the model where it is not on disk yet.
pub fn ensure(root: &Path, sink: &dyn ProgressSink) -> Result<PathBuf> {
    let dir = dir(root);
    let cache = dir.join(CACHE_NAME);
    if cache.is_file() {
        return Ok(cache);
    }
    std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let part = |name: &str| dir.join(format!("{name}.member"));
    let pick = |names: &[String]| -> Result<Vec<Member>> {
        MEMBERS
            .iter()
            .map(|m| {
                let name = names
                    .iter()
                    .find(|n| n.rsplit('/').next() == Some(m))
                    .with_context(|| format!("the archive has no {m}"))?;
                Ok(Member {
                    name: name.clone(),
                    dest: part(m),
                })
            })
            .collect()
    };
    remote_zip::fetch_members(
        URL,
        ZIP_BYTES,
        &dir.join("download.part"),
        LABEL,
        &pick,
        sink,
    )?;
    sink.report(0.95, "Converting the lung motion model");
    let tensors = convert(&MEMBERS.map(part))?;
    cache::save_tensor_map(&cache, &tensors, StoreDtype::F32)?;
    for m in MEMBERS {
        let _ = std::fs::remove_file(part(m));
    }
    Ok(cache)
}

/// `pca_model.json`: the modes and their variances.
fn read_modes(path: &Path) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let v: serde_json::Value = serde_json::from_reader(std::io::BufReader::new(f))?;
    let list = |v: &serde_json::Value| -> Result<Vec<f64>> {
        v.as_array()
            .context("pca_model.json: not a list")?
            .iter()
            .map(|x| x.as_f64().context("pca_model.json: not a number"))
            .collect()
    };
    let values = list(&v["eigenvalues"])?;
    let modes = v["components"]
        .as_array()
        .context("pca_model.json: no components")?
        .iter()
        .map(list)
        .collect::<Result<Vec<_>>>()?;
    Ok((values, modes))
}

/// The four files as the tensors of the cache. Vertex indices and lobe
/// numbers are kept as `f32`, which holds every integer below 2^24.
fn convert(files: &[PathBuf; 4]) -> Result<HashMap<String, WTensor>> {
    let [checkpoint, meta, modes, template] = files;
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(meta)?)
        .context("the checkpoint's metadata")?;
    let size = |k: &str| meta[k].as_u64().unwrap_or(0) as usize;
    let shape = Shape {
        node_inputs: size("in_features"),
        edge_inputs: size("input_dim_edges"),
        outputs: size("n_target"),
        steps: size("processor_size"),
        hidden: size("hidden_dim"),
        layers: size("num_layers"),
    };
    if shape != SHAPE {
        bail!("the published network has changed: {shape:?}, not {SHAPE:?}");
    }
    let list = |k: &str, n: usize| -> Result<Vec<f32>> {
        let v: Vec<f32> = meta[k]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|x| x.as_f64().map(|x| x as f32))
            .collect();
        if v.len() != n {
            bail!("the checkpoint's {k} has {} values, not {n}", v.len());
        }
        Ok(v)
    };

    let text = std::fs::read_to_string(template)?;
    let s = vtp::parse(&text, "SegmentationLabelIds").context("the template surface")?;
    let n = s.points.len();
    if n != size("n_mesh_points") || n >= 1 << 24 {
        bail!("a template of {n} vertices");
    }
    let lobes = FIRST_LABEL..FIRST_LABEL + LOBES.len() as i32;
    if s.labels.len() != s.triangles.len() || s.labels.iter().any(|l| !lobes.contains(l)) {
        bail!("the template's triangles are not labelled with the five lobes");
    }
    let (values, modes) = read_modes(modes)?;
    if values.len() != MODES || modes.len() != MODES || modes.iter().any(|m| m.len() != 3 * n) {
        bail!("a shape model of another size than the template's");
    }

    let mut out = HashMap::new();
    let mut put = |name: &str, shape: Vec<usize>, data: Vec<f32>| {
        out.insert(name.to_string(), WTensor { shape, data });
    };
    let mut pth = PthReader::open(checkpoint, "model_state_dict")?;
    for (name, meta) in pth.tensors.clone() {
        // Weights saved from a compiled model carry its wrapper's prefix.
        let key = name.strip_prefix("_orig_mod.").unwrap_or(&name);
        put(
            &format!("net.{key}"),
            meta.shape.clone(),
            pth.read_f32(&meta)?,
        );
    }
    put(
        "template.points",
        vec![n, 3],
        s.points.iter().flatten().map(|&v| v as f32).collect(),
    );
    put(
        "template.triangles",
        vec![s.triangles.len(), 3],
        s.triangles.iter().flatten().map(|&v| v as f32).collect(),
    );
    put(
        "template.lobe",
        vec![s.labels.len()],
        s.labels.iter().map(|&l| (l - FIRST_LABEL) as f32).collect(),
    );
    put(
        "template.modes",
        vec![MODES, n, 3],
        modes.iter().flatten().map(|&v| v as f32).collect(),
    );
    put(
        "template.deviations",
        vec![MODES],
        values.iter().map(|&v| v.max(0.0).sqrt() as f32).collect(),
    );
    for (name, key, len) in [
        ("norm.coordinate_mean", "coordinate_mean", 3),
        ("norm.coordinate_scale", "coordinate_scale", 3),
        ("norm.coefficient_mean", "pca_mean", MODES),
        ("norm.coefficient_scale", "pca_scale", MODES),
    ] {
        put(name, vec![len], list(key, len)?);
    }
    let target = meta["target_scale"].as_f64().context("no target_scale")? as f32;
    put("norm.target_scale", vec![1], vec![target]);
    Ok(out)
}

impl LungMotion {
    /// Load the model from `root`, fetching it on first use.
    pub fn load(root: &Path, sink: &dyn ProgressSink) -> Result<LungMotion> {
        let cache = ensure(root, sink)?;
        sink.report(0.98, "Loading the lung motion model");
        Self::from_tensors(cache::load_safetensors(&cache)?)
    }

    fn from_tensors(mut t: HashMap<String, WTensor>) -> Result<LungMotion> {
        let mut take = |name: &str| -> Result<Vec<f32>> {
            t.remove(name)
                .map(|t| t.data)
                .with_context(|| format!("the lung motion model has no {name}"))
        };
        let points: Vec<[f32; 3]> = take("template.points")?.as_chunks::<3>().0.to_vec();
        let triangles: Vec<[u32; 3]> = take("template.triangles")?
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| c.map(|v| v as u32))
            .collect();
        let lobe: Vec<u8> = take("template.lobe")?.iter().map(|&v| v as u8).collect();
        let modes = take("template.modes")?;
        let deviations = take("template.deviations")?;
        if modes.len() != MODES * points.len() * 3
            || deviations.len() != MODES
            || lobe.len() != triangles.len()
            || triangles
                .iter()
                .flatten()
                .any(|&v| v as usize >= points.len())
        {
            bail!("the lung motion model on disk is damaged; remove it and run again");
        }
        let mut pairs = |a: &str, b: &str| -> Result<Vec<(f32, f32)>> {
            Ok(take(a)?.into_iter().zip(take(b)?).collect())
        };
        let coordinate = pairs("norm.coordinate_mean", "norm.coordinate_scale")?;
        let coefficient = pairs("norm.coefficient_mean", "norm.coefficient_scale")?;
        let target = *take("norm.target_scale")?.first().context("no scale")?;
        let norm = Norm {
            coordinate: coordinate.try_into().ok().context("coordinate scales")?,
            coefficient: coefficient.try_into().ok().context("coefficient scales")?,
            target,
        };
        let net: HashMap<String, WTensor> = t
            .into_iter()
            .filter_map(|(k, v)| Some((k.strip_prefix("net.")?.to_string(), v)))
            .collect();
        let net = MeshGraphNet::load(&Params::new(net), &SHAPE)?;
        let graph = Graph::from_triangles(&points, &triangles);
        Ok(LungMotion {
            template: Template {
                points,
                triangles,
                lobe,
                modes,
                deviations: std::array::from_fn(|m| deviations[m] as f64),
            },
            norm,
            net,
            graph,
        })
    }

    /// The network's input for a patient's coefficients at a stage.
    fn features(&self, coefficients: &[f64; MODES], stage: f64) -> Vec<f32> {
        let shape: [f32; MODES] = std::array::from_fn(|m| {
            let (mean, scale) = self.norm.coefficient[m];
            (coefficients[m] as f32 - mean) / scale
        });
        self.template
            .points
            .par_iter()
            .flat_map_iter(|p| {
                let mut row = [0f32; SHAPE.node_inputs];
                for a in 0..3 {
                    let (mean, scale) = self.norm.coordinate[a];
                    row[a] = (p[a] - mean) / scale;
                }
                row[3..3 + MODES].copy_from_slice(&shape);
                row[3 + MODES] = stage as f32;
                row
            })
            .collect()
    }

    /// The displacement of every template vertex from the reference stage to
    /// `stage`, mm in patient space, for a patient of these coefficients.
    pub fn predict(
        &self,
        coefficients: &[f64; MODES],
        stage: f64,
        sink: &dyn ProgressSink,
    ) -> Result<Vec<[f32; 3]>> {
        let x = self.features(coefficients, stage);
        let Some(y) = self.net.forward(&self.graph, &x, &|| sink.cancelled()) else {
            bail!(CANCELLED);
        };
        let s = self.norm.target;
        Ok(y.as_chunks::<3>()
            .0
            .iter()
            .map(|c| c.map(|v| v * s))
            .collect())
    }

    /// How far each coefficient lies from the training patients', in their
    /// own standard deviations: past about 2, the network is guessing.
    pub fn unusual(&self, coefficients: &[f64; MODES]) -> [f64; MODES] {
        std::array::from_fn(|m| {
            let (mean, scale) = self.norm.coefficient[m];
            (coefficients[m] - mean as f64) / scale as f64
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::progress::Quiet;

    /// The published weights, against PyTorch on the same checkpoint: 2,000
    /// vertices at two stages of one made-up patient. `RDS_LUNGMOTION_MODELS`
    /// is a model root with the model in it (or to download it to).
    #[test]
    #[ignore = "needs the published weights"]
    fn the_published_model_follows_pytorch() {
        let root = std::env::var("RDS_LUNGMOTION_MODELS").expect("RDS_LUNGMOTION_MODELS");
        let model = LungMotion::load(Path::new(&root), &Quiet).unwrap();
        let t = cache::load_safetensors(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/data/lungmotion-mgn-real.safetensors"
        )))
        .unwrap();
        let c: Vec<f64> = t["coefficients"].data.iter().map(|&v| v as f64).collect();
        let c: [f64; MODES] = c.try_into().unwrap();
        for (k, stage) in t["stages"].data.iter().enumerate() {
            let start = std::time::Instant::now();
            let got = model.predict(&c, *stage as f64, &Quiet).unwrap();
            eprintln!("stage {stage}: {:.2} s", start.elapsed().as_secs_f64());
            let want = &t[&format!("displacement_{k}")].data;
            let mut worst = 0f32;
            for (v, w) in t["vertices"].data.iter().zip(want.as_chunks::<3>().0) {
                for a in 0..3 {
                    worst = worst.max((got[*v as usize][a] - w[a]).abs());
                }
            }
            assert!(worst < 1e-3, "stage {stage}: off by {worst} mm");
        }
    }
}
