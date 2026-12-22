//! Per-structure statistics of a segmentation, as TotalSegmentator's
//! `--statistics` writes them to `statistics.json`
//! (`totalsegmentator/statistics.py`, `get_basic_statistics`, 2.18).
//!
//! For every class of the task (or of its `--roi_subset`), in the task's
//! order:
//!
//! * `volume`: voxels × the voxel volume, in mm³, the voxel volume being the
//!   product of the spacings as `float32` (a NIfTI header's zooms);
//! * `intensity`: the mean of the image values inside the class (as
//!   `float32`, summed in `float64`), or their median (`--stats_aggregation
//!   median`: the mean of the two middle values in `float32` for an even
//!   count), rounded to five decimals;
//! * with `--statistics_extra`: `n_voxels`, `intensity_std` (population),
//!   `intensity_min`, `intensity_max`, `centroid_vox` (the mean voxel index,
//!   two decimals) and `bbox_vox` (inclusive index ranges).
//!
//! A class that reaches within three voxels of any face of the grid is taken
//! as incomplete and gets zeros, unless `--stats_include_incomplete`; a
//! class not found gets zeros too. `statistics_normalized_intensities`
//! scales the whole image to 0..1 by its minimum and maximum first.
//!
//! Two things differ, both documented: the statistics are computed on the
//! scan's own grid whatever the model's resolution (TotalSegmentator 2.18
//! computes them on the resampled image for `--fast`, its streaming
//! release on the input's grid as here), and `centroid_vox` / `bbox_vox`
//! are indices of the series' own grid, `[i, j, k]` (column, row, slice),
//! where TotalSegmentator gives those of the NIfTI image it read (for a
//! DICOM series, `dicom2nifti`'s LAS-reoriented array). Their values are
//! held to upstream's own function's in `tests/data/totalseg-ops.json`.

use serde_json::{json, Value};

use crate::volume::Volume;

/// `--stats_aggregation`: how a class's intensity is summarised.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Aggregation {
    #[default]
    Mean,
    Median,
}

impl Aggregation {
    pub fn key(self) -> &'static str {
        match self {
            Aggregation::Mean => "mean",
            Aggregation::Median => "median",
        }
    }

    pub fn from_key(key: &str) -> Option<Aggregation> {
        match key.trim().to_ascii_lowercase().as_str() {
            "mean" => Some(Aggregation::Mean),
            "median" => Some(Aggregation::Median),
            _ => None,
        }
    }
}

/// What `--statistics` computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatsOptions {
    pub aggregation: Aggregation,
    /// Zeros for a class within three voxels of the grid's faces (upstream's
    /// default; `--stats_include_incomplete` turns it off).
    pub exclude_at_border: bool,
    /// The image scaled to 0..1 by its own minimum and maximum first.
    pub normalized: bool,
    /// `--statistics_extra`.
    pub extra: bool,
}

impl Default for StatsOptions {
    fn default() -> Self {
        StatsOptions {
            aggregation: Aggregation::Mean,
            exclude_at_border: true,
            normalized: false,
            extra: false,
        }
    }
}

/// `--statistics_extra`'s figures of one class.
#[derive(Clone, Debug, PartialEq)]
pub struct Extra {
    pub n_voxels: u64,
    pub intensity_std: f64,
    pub intensity_min: f64,
    pub intensity_max: f64,
    /// Mean voxel index `[i, j, k]`; `None` for an empty class.
    pub centroid_vox: Option<[f64; 3]>,
    /// Inclusive `[min, max]` per axis `[i, j, k]`.
    pub bbox_vox: Option<[[usize; 2]; 3]>,
}

impl Extra {
    fn empty() -> Extra {
        Extra {
            n_voxels: 0,
            intensity_std: 0.0,
            intensity_min: 0.0,
            intensity_max: 0.0,
            centroid_vox: None,
            bbox_vox: None,
        }
    }
}

/// One class's entry.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassStats {
    pub name: String,
    /// mm³; 0 for a class not found or at the border.
    pub volume: f64,
    pub intensity: f64,
    /// Whether the class reaches within three voxels of a face of the grid
    /// (possibly incomplete); its figures are zeros when
    /// [`StatsOptions::exclude_at_border`] says so.
    pub touches_border: bool,
    pub extra: Option<Extra>,
}

/// numpy's `round(x, decimals)`: scaled, rounded half to even, scaled back.
pub fn np_round(x: f64, decimals: i32) -> f64 {
    let f = 10f64.powi(decimals);
    (x * f).round_ties_even() / f
}

/// Python's `round(x, decimals)`: the decimal nearest the exact binary
/// value (as Rust's own formatting rounds it).
pub fn py_round(x: f64, decimals: usize) -> f64 {
    format!("{x:.decimals$}").parse().unwrap_or(x)
}

/// Statistics of `labels` (the scan's grid, `Volume::data` order) over the
/// values of `volume`, for `classes` (label, name), in that order.
pub fn basic_statistics(
    labels: &[u8],
    volume: &Volume,
    classes: &[(u8, &str)],
    opts: &StatsOptions,
) -> Vec<ClassStats> {
    let [nx, ny, nz] = volume.dims;
    assert_eq!(
        labels.len(),
        nx * ny * nz,
        "labels and volume differ in size"
    );
    // The image as float32 values, as `get_fdata(dtype=np.float32)` reads it.
    let mut values: Vec<f32> = volume
        .data
        .iter()
        .map(|&r| volume.rescale.value(f64::from(r)) as f32)
        .collect();
    if opts.normalized && !values.is_empty() {
        let lo = values.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let range = hi - lo;
        for v in &mut values {
            *v = (*v - lo) / range;
        }
    }
    let voxel = super::post::voxel_mm3_f32(volume.spacing);
    // One pass gathers every class's voxels: their count, box, and which
    // touch the three-voxel band along the faces.
    let mut want = [usize::MAX; 256];
    for (k, &(l, _)) in classes.iter().enumerate() {
        if want[l as usize] == usize::MAX {
            want[l as usize] = k;
        }
    }
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); classes.len()];
    let band = |c: usize, n: usize| c < 3 || c + 3 >= n;
    let mut border = vec![false; classes.len()];
    for (v, &l) in labels.iter().enumerate() {
        let k = want[l as usize];
        if l == 0 || k == usize::MAX {
            continue;
        }
        members[k].push(v as u32);
        if !border[k] {
            let (i, j, s) = (v % nx, (v / nx) % ny, v / (nx * ny));
            border[k] = band(i, nx) || band(j, ny) || band(s, nz);
        }
    }
    classes
        .iter()
        .zip(members)
        .zip(border)
        .map(|((&(_, name), idx), touches_border)| {
            if (touches_border && opts.exclude_at_border) || idx.is_empty() {
                return ClassStats {
                    name: name.to_string(),
                    volume: 0.0,
                    intensity: 0.0,
                    touches_border,
                    extra: opts.extra.then(Extra::empty),
                };
            }
            let vals: Vec<f32> = idx.iter().map(|&v| values[v as usize]).collect();
            let n = vals.len();
            let mean = vals.iter().map(|&x| f64::from(x)).sum::<f64>() / n as f64;
            let intensity = match opts.aggregation {
                Aggregation::Mean => np_round(mean, 5),
                Aggregation::Median => py_round(f64::from(median_f32(&vals)), 5),
            };
            let extra = opts.extra.then(|| {
                let var = vals
                    .iter()
                    .map(|&x| {
                        let d = f64::from(x) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / n as f64;
                let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = [0f64; 3];
                let mut bbox = [[usize::MAX, 0usize]; 3];
                for &v in &idx {
                    let v = v as usize;
                    let c = [v % nx, (v / nx) % ny, v / (nx * ny)];
                    for a in 0..3 {
                        sum[a] += c[a] as f64;
                        bbox[a][0] = bbox[a][0].min(c[a]);
                        bbox[a][1] = bbox[a][1].max(c[a]);
                    }
                }
                Extra {
                    n_voxels: n as u64,
                    intensity_std: np_round(var.sqrt(), 5),
                    intensity_min: py_round(f64::from(lo), 5),
                    intensity_max: py_round(f64::from(hi), 5),
                    centroid_vox: Some(sum.map(|s| py_round(s / n as f64, 2))),
                    bbox_vox: Some(bbox),
                }
            });
            ClassStats {
                name: name.to_string(),
                volume: n as f64 * voxel,
                intensity,
                touches_border,
                extra,
            }
        })
        .collect()
}

/// [`basic_statistics`] of a run's result: every class of its label map in
/// its table's order (the derived masks a run carries beside the map are
/// not among upstream's statistics), only those of its ROI subset when it
/// was run with one ([`super::AutosegResult::roi_subset`]).
pub fn of_result(
    result: &super::AutosegResult,
    volume: &Volume,
    opts: &StatsOptions,
) -> Vec<ClassStats> {
    let roi = &result.roi_subset;
    let classes: Vec<(u8, &str)> = result
        .classes
        .iter()
        .enumerate()
        .map(|(i, &n)| (i as u8 + 1, n))
        .filter(|(l, n)| {
            result.extra_mask(*l).is_none()
                && (roi.is_empty() || roi.iter().any(|r| r.trim().eq_ignore_ascii_case(n)))
        })
        .collect();
    basic_statistics(&result.labels, volume, &classes, opts)
}

/// `np.median` of `float32` values: the middle value, or the mean of the
/// two middle ones computed in `float32`.
fn median_f32(vals: &[f32]) -> f32 {
    let mut v = vals.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// One class's entry as `statistics.json` holds it.
pub fn class_json(s: &ClassStats) -> Value {
    let mut o = json!({ "volume": s.volume, "intensity": s.intensity });
    if let Some(e) = &s.extra {
        let m = o.as_object_mut().expect("an object");
        m.insert("n_voxels".into(), json!(e.n_voxels));
        m.insert("intensity_std".into(), json!(e.intensity_std));
        m.insert("intensity_min".into(), json!(e.intensity_min));
        m.insert("intensity_max".into(), json!(e.intensity_max));
        m.insert("centroid_vox".into(), json!(e.centroid_vox));
        m.insert(
            "bbox_vox".into(),
            json!(e.bbox_vox.map(|b| b.map(|r| [r[0], r[1]]))),
        );
    }
    o
}

/// The text of `statistics.json`: one entry per class, in the classes'
/// order, indented by four spaces as Python's `json.dump(indent=4)` writes
/// it (the field order of each entry is upstream's).
pub fn statistics_json(stats: &[ClassStats]) -> String {
    let mut out = String::from("{\n");
    for (i, s) in stats.iter().enumerate() {
        let body = serde_json::to_string(&s.name).unwrap_or_default();
        out.push_str(&format!("    {body}: {{\n"));
        let fields = field_list(s);
        for (j, (k, v)) in fields.iter().enumerate() {
            let sep = if j + 1 < fields.len() { "," } else { "" };
            out.push_str(&format!("        \"{k}\": {v}{sep}\n"));
        }
        let sep = if i + 1 < stats.len() { "," } else { "" };
        out.push_str(&format!("    }}{sep}\n"));
    }
    out.push('}');
    out
}

/// The fields of one entry in upstream's order, each value as JSON text.
fn field_list(s: &ClassStats) -> Vec<(&'static str, String)> {
    let num = |x: f64| -> String {
        // Python writes a float with a decimal point (`0.0`, `1500.0`).
        if x.fract() == 0.0 && x.abs() < 1e16 {
            format!("{x:.1}")
        } else {
            format!("{x}")
        }
    };
    let mut f = vec![("volume", num(s.volume)), ("intensity", num(s.intensity))];
    if let Some(e) = &s.extra {
        f.push(("n_voxels", e.n_voxels.to_string()));
        f.push(("intensity_std", num(e.intensity_std)));
        f.push(("intensity_min", num(e.intensity_min)));
        f.push(("intensity_max", num(e.intensity_max)));
        f.push((
            "centroid_vox",
            match e.centroid_vox {
                Some(c) => format!("[{}, {}, {}]", num(c[0]), num(c[1]), num(c[2])),
                None => "null".into(),
            },
        ));
        f.push((
            "bbox_vox",
            match e.bbox_vox {
                Some(b) => format!(
                    "[[{}, {}], [{}, {}], [{}, {}]]",
                    b[0][0], b[0][1], b[1][0], b[1][1], b[2][0], b[2][1]
                ),
                None => "null".into(),
            },
        ));
    }
    f
}

#[cfg(test)]
mod tests {
    use super::super::post::tests::{dims_of, ops_fixture, u8s};
    use super::*;

    /// The fixture's grid (NIfTI axes `(i, j, k)`, `k` fastest) as a volume
    /// and labels in `Volume::data` order.
    fn fixture_volume() -> (Volume, Vec<u8>, Vec<(u8, String)>) {
        let f = &ops_fixture()["stats"];
        let [ni, nj, nk] = dims_of(&f["shape"]);
        let ct: Vec<i16> = f["ct"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap() as i16)
            .collect();
        let seg = u8s(&f["seg"]);
        let mut data = vec![0i16; ct.len()];
        let mut labels = vec![0u8; ct.len()];
        for i in 0..ni {
            for j in 0..nj {
                for k in 0..nk {
                    let src = (i * nj + j) * nk + k;
                    let dst = (k * nj + j) * ni + i;
                    data[dst] = ct[src];
                    labels[dst] = seg[src];
                }
            }
        }
        let zooms = f["zooms"].as_array().unwrap();
        let mut v = Volume::empty();
        v.dims = [ni, nj, nk];
        v.spacing = std::array::from_fn(|a| zooms[a].as_f64().unwrap());
        v.data = data;
        let classes = f["classes"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, n)| (k.parse::<u8>().unwrap(), n.as_str().unwrap().to_string()))
            .collect();
        (v, labels, classes)
    }

    fn close(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Number(x), Value::Number(y)) => {
                let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
                (x - y).abs() <= 1e-9 * x.abs().max(1.0)
            }
            (Value::Array(x), Value::Array(y)) => {
                x.len() == y.len() && x.iter().zip(y).all(|(a, b)| close(a, b))
            }
            (Value::Object(x), Value::Object(y)) => {
                x.len() == y.len() && x.iter().all(|(k, a)| y.get(k).is_some_and(|b| close(a, b)))
            }
            _ => a == b,
        }
    }

    #[test]
    fn every_variant_matches_upstreams_function() {
        let (vol, labels, mut classes) = fixture_volume();
        classes.sort_by_key(|c| c.0);
        let f = &ops_fixture()["stats"]["results"];
        let cases: [(&str, StatsOptions, Option<&[&str]>); 6] = [
            ("mean", StatsOptions::default(), None),
            (
                "median",
                StatsOptions {
                    aggregation: Aggregation::Median,
                    ..Default::default()
                },
                None,
            ),
            (
                "incomplete",
                StatsOptions {
                    exclude_at_border: false,
                    ..Default::default()
                },
                None,
            ),
            (
                "normalized",
                StatsOptions {
                    normalized: true,
                    aggregation: Aggregation::Median,
                    ..Default::default()
                },
                None,
            ),
            (
                "extra",
                StatsOptions {
                    extra: true,
                    ..Default::default()
                },
                None,
            ),
            (
                "roi",
                StatsOptions::default(),
                Some(&["kidney_left", "liver"]),
            ),
        ];
        for (name, opts, roi) in cases {
            let wanted: Vec<(u8, &str)> = classes
                .iter()
                .filter(|(_, n)| roi.is_none_or(|r| r.contains(&n.as_str())))
                .map(|(l, n)| (*l, n.as_str()))
                .collect();
            let got = basic_statistics(&labels, &vol, &wanted, &opts);
            let want = f[name].as_object().unwrap();
            assert_eq!(got.len(), want.len(), "{name}");
            for s in &got {
                let w = &want[&s.name];
                assert!(
                    close(&class_json(s), w),
                    "{name} / {}: {} vs {w}",
                    s.name,
                    class_json(s)
                );
            }
            // The file text parses back to the same values.
            let text: Value = serde_json::from_str(&statistics_json(&got)).unwrap();
            for s in &got {
                assert!(close(&text[&s.name], &f[name][&s.name]), "{name} text");
            }
        }
    }

    /// A run's statistics are of the classes it was asked for, which its
    /// result carries: a run with a ROI subset gives those and no others.
    #[test]
    fn a_results_statistics_follow_the_subset_it_was_run_with() {
        static CLASSES: [&str; 4] = ["liver", "spleen", "kidney_left", "pancreas"];
        let (vol, labels, _) = fixture_volume();
        let mut result = super::super::AutosegResult {
            labels,
            dims: vol.dims,
            organs: Vec::new(),
            extra: Vec::new(),
            statistics: Vec::new(),
            roi_subset: Vec::new(),
            model: "total".into(),
            model_label: String::new(),
            classes: &CLASSES,
            device: String::new(),
            elapsed_secs: 0.0,
            frame_of_reference_uid: String::new(),
            volume_dims: vol.dims,
            notes: Vec::new(),
        };
        let f = &ops_fixture()["stats"]["results"];
        for (name, subset, want) in [
            ("mean", vec![], &CLASSES[..]),
            (
                "roi",
                vec!["Kidney_Left", "liver"],
                &["liver", "kidney_left"][..],
            ),
        ] {
            result.roi_subset = subset.into_iter().map(String::from).collect();
            let got = of_result(&result, &vol, &StatsOptions::default());
            let names: Vec<&str> = got.iter().map(|s| s.name.as_str()).collect();
            assert_eq!(names, want, "{name}");
            for s in &got {
                assert!(
                    close(&class_json(s), &f[name][&s.name]),
                    "{name} / {}",
                    s.name
                );
            }
        }
    }

    #[test]
    fn rounding_is_numpys() {
        assert_eq!(np_round(2.5, 0), 2.0);
        assert_eq!(np_round(-49.541_666, 5), -49.54167);
        assert_eq!(Aggregation::from_key("Median"), Some(Aggregation::Median));
        assert_eq!(median_f32(&[1.0, 4.0, 2.0, 3.0]), 2.5);
    }
}
