//! A chest whose breathing is known: two ellipsoid lungs, cut into their five
//! lobes by flat fissures, drawn on the synthetic phantom, and a stand-in for the lung motion model that moves
//! them by a set distance.
//!
//! The stand-in is a `lung_motion.safetensors` like the one the engine
//! converts from the published archive: the same tensors and layer sizes, a
//! template made of the same five lobes, and weights chosen by hand
//! instead of trained. One feature carries the stage of the breath through
//! the network and everything else is zero, so every vertex goes `STROKE` mm
//! towards the head per unit of stage and the answers are known.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use rust_dicom_station::dicom_export::{self, DerivedKind, ExportParams};
use rust_dicom_station::gen_test_data::{self, GenParams};
use rust_dicom_station::geometry::Vec3;
use rust_dicom_station::loader;
use rust_dicom_station::nn::cache::{save_tensor_map, StoreDtype, WTensor};
use rust_dicom_station::progress::Progress;
use rust_dicom_station::propagate::Propagated;
use rust_dicom_station::volume::Volume;
use rust_dicom_station::workflow::params::{OutputKind, SetChoice};
use rust_dicom_station::workflow::session::{file_items, Filing};

/// How far the lungs go from stage 0 to stage 1, mm towards the head.
pub const STROKE: f64 = -20.0;

/// Radii of either lung, mm.
const LUNG: [f64; 3] = [17.0, 24.0, 22.0];

/// The lobes as TG-263 calls them, in the engine's order: their lung's
/// middle and what they have of its height, mm, about the phantom's middle
/// (the body is a cylinder of radius 70 about the axis).
pub const LOBES: [(&str, [f64; 2], [f64; 2]); 5] = [
    ("Lung_LUL", [33.0, -8.0], [0.0, 22.0]),
    ("Lung_LLL", [33.0, -8.0], [-22.0, 0.0]),
    ("Lung_RUL", [-33.0, -8.0], [6.0, 22.0]),
    ("Lung_RML", [-33.0, -8.0], [-6.0, 6.0]),
    ("Lung_RLL", [-33.0, -8.0], [-22.0, -6.0]),
];

/// The phantom with its lobes drawn, on disk: the CT, its own structure set
/// (TARGET, BODY, CORD) and a second set with the five lobes. `names` calls
/// them; a lobe with an empty name is left out.
pub fn chest_folder(out: &Path, names: [&str; 5]) -> PathBuf {
    let params = GenParams {
        extras: false,
        ..GenParams::default()
    };
    let quiet = Progress::default();
    gen_test_data::generate(out, &params, &quiet).expect("phantom generated");
    let mut study = loader::load_directory(out, &quiet).expect("phantom loads");
    let grid = study.volume.grid();
    let series = study.series[study.active_series].clone();
    let items: Vec<Propagated> = lobe_masks(&study.volume)
        .into_iter()
        .zip(names)
        .filter(|(_, n)| !n.is_empty())
        .map(|(mask, name)| {
            let voxels = mask.iter().filter(|&&v| v != 0).count();
            let cm3 = voxels as f64 * grid.voxel_cm3();
            Propagated {
                name: name.to_string(),
                color: [90, 170, 255],
                mask,
                voxels,
                source_cm3: cm3,
                result_cm3: cm3,
                mapped_cm3: cm3,
                source_surface_cm3: None,
                rigid_residual_mm: None,
            }
        })
        .collect();
    let types = vec![String::new(); items.len()];
    file_items(
        &mut study,
        &series,
        &grid,
        &items,
        &types,
        &Filing {
            kind: OutputKind::Structures,
            set: SetChoice::New,
            set_label: "Lobes",
            clash: None,
            taken: None,
        },
    )
    .expect("the lobes are filed");
    let last = study.structure_sets.len() - 1;
    dicom_export::export_derived_some(
        &study,
        &out.join("lobes"),
        &ExportParams::for_study(&study),
        &quiet,
        &|kind, i| kind == DerivedKind::StructureSet && i == last,
    )
    .expect("the lobes are written");
    out.to_path_buf()
}

/// The five lobes on a phantom's grid, 1 a voxel.
pub fn lobe_masks(volume: &Volume) -> [Vec<u8>; 5] {
    let grid = volume.grid();
    let centre = middle(volume);
    let [nx, ny, nz] = grid.dims;
    LOBES.map(|(_, c, z)| {
        (0..nx * ny * nz)
            .map(|v| {
                let at = [v % nx, v / nx % ny, v / nx / ny].map(|i| i as f64);
                let p = grid.voxel_to_patient(at[0], at[1], at[2]) - centre;
                let q = [p.x - c[0], p.y - c[1], p.z];
                let d: f64 = (0..3).map(|a| (q[a] / LUNG[a]).powi(2)).sum();
                (d <= 1.0 && p.z >= z[0] && p.z < z[1]) as u8
            })
            .collect()
    })
}

/// The middle of a volume, where the phantom's axis runs.
pub fn middle(v: &Volume) -> Vec3 {
    let half = v.dims.map(|n| (n as f64 - 1.0) / 2.0);
    v.voxel_to_patient(half[0], half[1], half[2])
}

/// The closed surface of the slice `z` of an ellipsoid about the origin:
/// `rings` x `around` vertices evenly along its outline, and the two poles.
fn slice_of_lung(z: [f64; 2], rings: usize, around: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
    use std::f64::consts::PI;
    // Half the outline, top to bottom, as (share of the radius, height):
    // along the upper fissure, down the side, back along the lower one.
    let at = |h: f64| (1.0 - (h / LUNG[2]).powi(2)).max(0.0).sqrt();
    let turn = |h: f64| (h / LUNG[2]).clamp(-1.0, 1.0).acos();
    let (from, to) = (turn(z[1]), turn(z[0]));
    let mut outline = vec![[0.0, z[1]]];
    outline.extend((0..=400).map(|i| {
        let h = LUNG[2] * (from + (to - from) * i as f64 / 400.0).cos();
        [at(h), h]
    }));
    outline.push([0.0, z[0]]);
    let step = |a: [f64; 2], b: [f64; 2]| {
        (((b[0] - a[0]) * LUNG[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
    };
    let whole: f64 = outline.windows(2).map(|w| step(w[0], w[1])).sum();
    let along = |mut left: f64| {
        for w in outline.windows(2) {
            let l = step(w[0], w[1]);
            if left <= l && l > 0.0 {
                let t = left / l;
                return [0, 1].map(|a| w[0][a] + t * (w[1][a] - w[0][a]));
            }
            left -= l;
        }
        outline[outline.len() - 1]
    };
    let mut p = vec![[0.0, 0.0, z[1]]];
    for r in 1..=rings {
        let [share, h] = along(whole * r as f64 / (rings + 1) as f64);
        for a in 0..around {
            let f = 2.0 * PI * a as f64 / around as f64;
            p.push([share * LUNG[0] * f.cos(), share * LUNG[1] * f.sin(), h]);
        }
    }
    p.push([0.0, 0.0, z[0]]);
    let at = |r: usize, a: usize| (1 + r * around + a % around) as u32;
    let south = (p.len() - 1) as u32;
    let mut t = Vec::new();
    for a in 0..around {
        t.push([0, at(0, a), at(0, a + 1)]);
        t.push([south, at(rings - 1, a + 1), at(rings - 1, a)]);
        for r in 0..rings - 1 {
            t.push([at(r, a), at(r + 1, a), at(r + 1, a + 1)]);
            t.push([at(r, a), at(r + 1, a + 1), at(r, a + 1)]);
        }
    }
    (p, t)
}

/// Sets what is not zero in a layer's weight and bias.
type Fill<'a> = &'a dyn Fn(usize, &mut [f32], &mut [f32]);

/// Write the stand-in model where the engine looks for the real one under
/// the model folder `root`.
pub fn toy_model(root: &Path) {
    const HIDDEN: usize = 128;
    const NODE: usize = 10;
    const EDGE: usize = 4;
    const MODES: usize = 6;
    // Vertices some 2 mm apart: the fit measures distances to the nearest.
    const RINGS: usize = 31;
    const AROUND: usize = 48;
    let per = RINGS * AROUND + 2;
    let mut points = Vec::new();
    // From the middle of its lobe through each vertex, unit length.
    let mut outward: Vec<[f64; 3]> = Vec::new();
    let mut triangles: Vec<f32> = Vec::new();
    let mut lobe = Vec::new();
    for (l, (_, c, z)) in LOBES.iter().enumerate() {
        let first = (l * per) as u32;
        let (surface, faces) = slice_of_lung(*z, RINGS, AROUND);
        for [x, y, h] in surface {
            points.extend([x + c[0], y + c[1], h].map(|v| v as f32));
            let q = [x, y, h - (z[0] + z[1]) / 2.0];
            let len = q.iter().map(|v| v * v).sum::<f64>().sqrt();
            outward.push(q.map(|v| v / len));
        }
        for f in &faces {
            triangles.extend(f.map(|v| (v + first) as f32));
            lobe.push(l as f32);
        }
    }
    let n = points.len() / 3;
    // Mode m swells lobe m (the last mode all of them), about 1 mm a
    // vertex for one standard deviation.
    let mut modes = vec![0f32; MODES * n * 3];
    for m in 0..MODES {
        let of = |v: usize| m == MODES - 1 || v / per == m;
        let norm = ((0..n).filter(|&v| of(v)).count() as f32).sqrt();
        for v in (0..n).filter(|&v| of(v)) {
            for a in 0..3 {
                modes[(m * n + v) * 3 + a] = outward[v][a] as f32 / norm;
            }
        }
    }
    let deviations: Vec<f32> = (0..MODES)
        .map(|m| (if m == MODES - 1 { n } else { per } as f32).sqrt())
        .collect();

    let mut t: HashMap<String, WTensor> = HashMap::new();
    let mut put = |name: String, shape: Vec<usize>, data: Vec<f32>| {
        assert_eq!(shape.iter().product::<usize>(), data.len(), "{name}");
        t.insert(name, WTensor { shape, data });
    };
    put("template.points".into(), vec![n, 3], points);
    put("template.triangles".into(), vec![lobe.len(), 3], triangles);
    put("template.lobe".into(), vec![lobe.len()], lobe);
    put("template.modes".into(), vec![MODES, n, 3], modes);
    put("template.deviations".into(), vec![MODES], deviations);
    for (name, len, v) in [
        ("norm.coordinate_mean", 3, 0.0),
        ("norm.coordinate_scale", 3, 40.0),
        ("norm.coefficient_mean", MODES, 0.0),
        ("norm.coefficient_scale", MODES, 1.0),
        ("norm.target_scale", 1, 1.0),
    ] {
        put(name.into(), vec![len], vec![v; len]);
    }

    // Three linear layers an MLP and a LayerNorm, all zero but for what
    // carries the stage (the last node input). The encoder makes
    // [s e, -s e, 1, -1, 0, ...] of it, whose LayerNorm is close to
    // [8 s e, ...] for a small e; the decoder takes the first and scales it.
    let small = 0.01f32;
    let mlp = |put: &mut dyn FnMut(String, Vec<usize>, Vec<f32>),
               name: &str,
               dims: [usize; 4],
               norm: bool,
               set: Fill| {
        for k in 0..3 {
            let (i, o) = (dims[k], dims[k + 1]);
            let (mut w, mut b) = (vec![0f32; o * i], vec![0f32; o]);
            set(k, &mut w, &mut b);
            put(format!("net.{name}.model.{}.weight", 2 * k), vec![o, i], w);
            put(format!("net.{name}.model.{}.bias", 2 * k), vec![o], b);
        }
        if norm {
            let on = if name == "node_encoder" { 1.0 } else { 0.0 };
            put(
                format!("net.{name}.model.5.weight"),
                vec![dims[3]],
                vec![on; dims[3]],
            );
            put(
                format!("net.{name}.model.5.bias"),
                vec![dims[3]],
                vec![0.0; dims[3]],
            );
        }
    };
    let h = HIDDEN;
    mlp(
        &mut put,
        "node_encoder",
        [NODE, h, h, h],
        true,
        &|k, w, b| {
            let i = if k == 0 { NODE } else { h };
            match k {
                0 => w[NODE - 1] = 1.0, // feature 0 = stage
                1 => w[0] = 1.0,
                _ => {
                    w[0] = small;
                    w[i] = -small;
                    (b[2], b[3]) = (1.0, -1.0);
                }
            }
        },
    );
    mlp(
        &mut put,
        "edge_encoder",
        [EDGE, h, h, h],
        true,
        &|_, _, _| {},
    );
    // Six blocks: MeshGraphNet's three message passing steps, an edge and a
    // node block each.
    for k in 0..6 {
        let (what, inp) = if k % 2 == 0 {
            ("edge_mlp", 3 * h)
        } else {
            ("node_mlp", 2 * h)
        };
        let name = format!("processor.processor_layers.{k}.{what}");
        mlp(&mut put, &name, [inp, h, h, h], true, &|_, _, _| {});
    }
    // LayerNorm of the four values: s e / sqrt((2 s^2 e^2 + 2) / 128).
    let gain = STROKE as f32 / (small * 8.0);
    mlp(&mut put, "node_decoder", [h, h, h, 3], false, &|k, w, _| {
        if k < 2 {
            w[0] = 1.0;
        } else {
            w[2 * h] = gain; // z, towards the head
        }
    });

    let dir = root.join("monai_physio");
    std::fs::create_dir_all(&dir).unwrap();
    save_tensor_map(&dir.join("lung_motion.safetensors"), &t, StoreDtype::F32).unwrap();
}
