//! FennecSeg's pipeline and FennecLens's steps against the reference
//! library's own outputs.
//!
//! `tests/data/fennec-ops.safetensors` and `fennec-ops.json` were written by
//! `fennecseg` 0.4.0 (commit d3c768e of github.com/pycadd/FennecSeg) under
//! PyTorch 2.16 on the CPU, from synthetic CTs (air, a body cylinder with a
//! fat rim, a dense blob, a table, Gaussian noise; whole HU):
//!
//! * `tiny.*`: a `ResidualEncoderUNet` of three stages (4, 8, 16 features;
//!   1, 2, 1 blocks; 4 classes) with random weights, as `save_model` wrote
//!   it, and its manifest (`tiny_manifest`: patch 16, step 0.8, removal of
//!   pieces under 20 mm³, under 40 mm³ for class 3); `native.*` and
//!   `resampled.*`: two LPS-oriented CTs (`ct` in `Volume::data` order,
//!   `spacing`), at 1.5 mm and at 1.75 × 1.2 × 2.5 mm, and the labels
//!   `predict` gave on their own grids;
//! * `resample.*`: a 2 × 1.75 × 2.5 mm CT and its `resample_15`;
//! * `measure.*`: a 1.5 mm canonical CT and labels of five structures (a
//!   long bone, a structure too small for a core, one at the grid's edge,
//!   one absent), `measure_features` the reference's `body_measures` and
//!   `measure` of them; `proj.*`: `projections` of that CT and `canvas` of
//!   them on a 64 × 96 canvas at 2.5 mm (area) and 1.2 mm (bilinear) per
//!   pixel;
//! * `convnext.*`: the image member's network code at dims 8, 16, 24, 32
//!   and depths 1, 1, 2, 1, with random `float16` weights, an input and its
//!   outputs;
//! * `fusion_spec` and `fusion_cases`: a small `fusion.json` with every
//!   member, stacker and rule kind, four measurement sets (one with missing
//!   values, one exactly at a `float32` threshold) and `Lens.predict`'s
//!   answers.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use super::lens::{convnext::ConvNext, fusion, image, measure, Ct15, Features, ImageEstimate};
use super::manifest::Manifest;
use super::pipeline::{segment, Canonical, Loaded, RasMap};
use crate::geometry::Vec3;
use crate::nn::cache::{load_safetensors, WTensor};
use crate::progress::Progress;
use crate::volume::{Rescale, Volume};

fn tensors() -> HashMap<String, WTensor> {
    load_safetensors(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/data/fennec-ops.safetensors"
    )))
    .expect("tests/data/fennec-ops.safetensors")
}

fn json() -> Value {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/data/fennec-ops.json"
    ))
    .expect("tests/data/fennec-ops.json");
    // Written by Python's json, as fusion.json is: Infinity among the numbers.
    fusion::python_json(&text).unwrap()
}

/// The tensors under `prefix.`, the prefix dropped.
fn under(t: &HashMap<String, WTensor>, prefix: &str) -> HashMap<String, WTensor> {
    let p = format!("{prefix}.");
    t.iter()
        .filter_map(|(k, v)| k.strip_prefix(&p).map(|k| (k.to_string(), v.clone())))
        .collect()
}

/// An LPS axis-aligned volume of a `[nz][ny][nx]` array.
fn volume(ct: &WTensor, spacing: &WTensor) -> Volume {
    let [nz, ny, nx] = <[usize; 3]>::try_from(ct.shape.as_slice()).unwrap();
    let data: Vec<i16> = ct.data.iter().map(|&v| v as i16).collect();
    Volume {
        min_value: *data.iter().min().unwrap(),
        max_value: *data.iter().max().unwrap(),
        data,
        rescale: Rescale::IDENTITY,
        dims: [nx, ny, nz],
        spacing: [
            spacing.data[0] as f64,
            spacing.data[1] as f64,
            spacing.data[2] as f64,
        ],
        origin: Vec3::new(-10.0, 20.0, 5.0),
        row_dir: Vec3::new(1.0, 0.0, 0.0),
        col_dir: Vec3::new(0.0, 1.0, 0.0),
        normal: Vec3::new(0.0, 0.0, 1.0),
        frame_of_reference_uid: String::new(),
    }
}

fn ct15(t: &WTensor) -> Ct15 {
    Ct15 {
        dims: <[usize; 3]>::try_from(t.shape.as_slice()).unwrap(),
        data: t.data.iter().map(|&v| v as i16).collect(),
    }
}

#[test]
fn the_pipeline_labels_as_the_reference_does() {
    let t = tensors();
    let j = json();
    for case in ["native", "resampled"] {
        let manifest = Manifest::parse(&j["tiny_manifest"].to_string()).unwrap();
        let m = Loaded::from_tensors("tiny", manifest, under(&t, "tiny")).unwrap();
        let vol = volume(&t[&format!("{case}.ct")], &t[&format!("{case}.spacing")]);
        let map = RasMap::of_volume(&vol);
        assert_eq!((map.perm, map.flip), ([0, 1, 2], [true, true, false]));
        let at =
            |r: usize, a: usize, s: usize| super::pipeline::volume_value(&vol, &map, [r, a, s]);
        let img = Canonical {
            map,
            spacing: std::array::from_fn(|a| vol.spacing[map.perm[a]]),
            at: &at,
        };
        let got = segment(&img, &m, &Progress::default()).unwrap();
        let want = &t[&format!("{case}.labels")].data;
        let differ = got
            .iter()
            .zip(want)
            .filter(|(g, w)| **g as f32 != **w)
            .count();
        let mut counts = [0usize; 4];
        got.iter().for_each(|&l| counts[l as usize] += 1);
        eprintln!(
            "{case}: {differ} of {} voxels differ; {counts:?}",
            got.len()
        );
        // The same windows, weights and sums in another order: a voxel may
        // flip where two classes tie to the rounding, nowhere else.
        assert!(differ * 1000 <= got.len(), "{case}: {differ} voxels differ");
    }
}

#[test]
fn the_estimators_grid_is_the_references() {
    let t = tensors();
    let vol = volume(&t["resample.ct"], &t["resample.spacing"]);
    let got = Ct15::from_volume(&vol);
    let want = ct15(&t["resample.ct15"]);
    assert_eq!(got.dims, want.dims);
    // PyTorch's own trilinear result depends on its build: the Linux (GCC)
    // build fuses each `a * wa + b * wb` into a multiply-add, which the
    // kernel here reproduces to the bit, the Windows (MSVC) build that wrote
    // this fixture does not. The last bit differs, and the cast to int16
    // makes that one HU where a value lies within an ulp of a whole number.
    let differ: Vec<i32> = got
        .data
        .iter()
        .zip(&want.data)
        .map(|(a, b)| *a as i32 - *b as i32)
        .filter(|d| *d != 0)
        .collect();
    assert!(differ.iter().all(|d| d.abs() == 1), "{differ:?}");
    assert!(
        differ.len() * 1000 <= got.data.len(),
        "{} voxels differ",
        differ.len()
    );
}

#[test]
fn the_measurements_are_the_references() {
    let t = tensors();
    let j = json();
    let ct = ct15(&t["measure.ct"]);
    let lab: Vec<u8> = t["measure.labels"].data.iter().map(|&v| v as u8).collect();
    let names: Vec<String> = serde_json::from_value(j["measure_names"].clone()).unwrap();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut f = Features::new();
    measure::body_measures(&ct, &mut f);
    measure::measure(&ct, &lab, &names, "m:", &mut f);
    let want: HashMap<String, f64> = serde_json::from_value(j["measure_features"].clone()).unwrap();
    let mut keys: Vec<&String> = want.keys().collect();
    keys.sort();
    let got_keys: Vec<&String> = f.keys().collect();
    assert_eq!(got_keys, keys, "the same measurements are taken");
    for (k, w) in &want {
        let g = f[k];
        assert!(
            (g - w).abs() <= 1e-9 * w.abs().max(1.0),
            "{k}: {g} against {w}"
        );
    }
    assert!(
        want.contains_key("m:femur_left_len_mm") && !want.contains_key("m:kidney_right_hu_core")
    );
    assert_eq!(want["m:absent_ml"], 0.0);
}

#[test]
fn the_projections_and_canvas_are_the_references() {
    let t = tensors();
    let ct = ct15(&t["measure.ct"]);
    let (front, side) = image::projections(&ct);
    for (got, key) in [(&front, "proj.front"), (&side, "proj.side")] {
        let want = &t[key];
        assert_eq!([got.h, got.w], [want.shape[0], want.shape[1]], "{key}");
        assert_eq!(got.data, want.data, "{key}");
    }
    for (mm, key) in [(2.5, "proj.canvas"), (1.2, "proj.canvas_bilinear")] {
        let got = image::canvas(&front, &side, 64, 96, mm);
        let want = &t[key].data;
        let worst = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-6, "{key}: {worst}");
    }
}

#[test]
fn the_convnext_is_the_references() {
    let t = tensors();
    let net = ConvNext::new(2, 4, &[8, 16, 24, 32], &[1, 1, 2, 1], under(&t, "convnext")).unwrap();
    let x = &t["convnext.input"];
    let got = net.forward(&x.data, 64, 64).unwrap();
    let want = &t["convnext.output"].data;
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-4 * (1.0 + w.abs()),
            "{got:?} against {want:?}"
        );
    }
    let est = image::outputs(&got, &[(60.0, 10.0), (75.0, 15.0), (170.0, 9.0)]);
    assert!((est.p_male - 1.0 / (1.0 + (-(want[3] as f64)).exp())).abs() < 1e-5);
}

#[test]
fn the_fusion_answers_as_the_reference_does() {
    let j = json();
    let fusion = fusion::Fusion::parse(&j["fusion_spec"].to_string()).unwrap();
    let cases = j["fusion_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 4);
    for (i, c) in cases.iter().enumerate() {
        let f: Features = serde_json::from_value(c["features"].clone()).unwrap();
        let im = &c["image"];
        let image = ImageEstimate {
            age: im["age"].as_f64().unwrap(),
            weight_kg: im["weight_kg"].as_f64().unwrap(),
            height_cm: im["height_cm"].as_f64().unwrap(),
            p_male: im["p_male"].as_f64().unwrap(),
        };
        assert_eq!(
            fusion::region(&f),
            c["region"].as_str().unwrap(),
            "case {i}"
        );
        let cov = fusion::coverage(&f);
        assert_eq!(
            [cov.pelvis, cov.chest, cov.abdomen],
            [
                c["coverage"]["pelvis"].as_bool().unwrap(),
                c["coverage"]["chest"].as_bool().unwrap(),
                c["coverage"]["abdomen"].as_bool().unwrap()
            ],
            "case {i}"
        );
        let got = fusion.predict(&f, Some(&image)).unwrap();
        for (target, w) in c["expected"].as_object().unwrap() {
            let g = got.iter().find(|g| &g.target == target).unwrap();
            let we = w["estimate"].as_f64().unwrap();
            assert!(
                (g.estimate - we).abs() <= 1e-9 * we.abs().max(1.0),
                "case {i} {target}: {} against {we}",
                g.estimate
            );
            let wc = w["confidence"].as_f64().unwrap();
            assert!(
                (g.confidence - wc).abs() <= 1e-9 * wc.abs().max(1.0),
                "case {i} {target}"
            );
            assert_eq!(
                g.answered,
                w["answered"].as_bool().unwrap(),
                "case {i} {target}"
            );
            assert_eq!(g.why, w["why"].as_str().unwrap(), "case {i} {target}");
        }
    }
}
