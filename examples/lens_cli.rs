//! Headless FennecLens: the age, sex, weight and height of the adult in a
//! CT, estimated from the scan (`fennec::lens`; Mokhtari & Mokhtari,
//! arXiv:2612.31303). Research use only, not for one patient's care.
//!
//! ```text
//! cargo run --release --example lens_cli -- <DICOM_DIR>... \
//!     [--models DIR] [--device auto|gpu|cpu] [--out FILE.csv] [--measurements] \
//!     [--dump DIR]
//! ```
//!
//! One row per scan on standard output (and in `--out` as CSV, the columns
//! of the reference's `fennecseg estimate -o estimates.csv`):
//! the estimates, rounded as the reference rounds them, and for each one
//! `_answered` (false is the reference's "unknown") with the reason.
//! `--measurements` adds every measurement as a column, as the reference's
//! option of that name does.
//!
//! `--dump DIR` (one scan) writes what the steps made, for comparing with
//! the reference library on the same scan: `ct15.npy` (the 1.5 mm
//! canonical grid, `int16`, `[R][A][S]`), `lab_<model>.npy` (each model's
//! labels on it, `uint8`), `front.npy` and `side.npy` (the projections),
//! `canvas.npy` (the image model's input), `features.json` and
//! `result.json`. The `.npy` files are NumPy's format 1.0, C order.
//!
//! The first run downloads the package and its six segmentation models
//! (about 500 MB) into `--models` (the viewer's model folder by default).

use std::io::Write;
use std::path::{Path, PathBuf};

use rust_dicom_station::fennec::lens::{self, Ct15, Lens};
use rust_dicom_station::fennec::pipeline::{self, Canonical, Loaded, RasMap};
use rust_dicom_station::loader;
use rust_dicom_station::models;
use rust_dicom_station::nn::device::DevicePref;
use rust_dicom_station::progress::{Progress, ProgressSink};

/// Write a C-order array as NumPy's `.npy` (format 1.0).
fn write_npy(path: &Path, descr: &str, shape: &[usize], bytes: &[u8]) -> anyhow::Result<()> {
    let dims = shape
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let shape = if shape.len() == 1 {
        format!("({dims},)")
    } else {
        format!("({dims})")
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    // Magic (6) + version (2) + length (2) + header, a multiple of 64.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    f.write_all(bytes)?;
    Ok(())
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The steps of `lens::estimate`, one by one, their outputs written to
/// `dir`.
fn dump(
    vol: &rust_dicom_station::volume::Volume,
    lens_pkg: &Lens,
    root: &Path,
    device: DevicePref,
    dir: &Path,
    progress: &Progress,
) -> anyhow::Result<lens::Estimate> {
    std::fs::create_dir_all(dir)?;
    let t = std::time::Instant::now();
    let ct = Ct15::from_volume(vol);
    let ct_bytes: Vec<u8> = ct.data.iter().flat_map(|x| x.to_le_bytes()).collect();
    write_npy(&dir.join("ct15.npy"), "<i2", &ct.dims, &ct_bytes)?;
    let mut f = lens::Features::new();
    lens::measure::body_measures(&ct, &mut f);
    let at = |r: usize, a: usize, s: usize| ct.at(r, a, s);
    let img = Canonical {
        map: RasMap::c_order(ct.dims),
        spacing: [lens::measure::SP; 3],
        at: &at,
    };
    let ((), dev) = pipeline::on_device(device, progress, |gpu, desc| {
        for m in lens::SEGMENTATION {
            let tm = std::time::Instant::now();
            let loaded = Loaded::load(m, &m.dir(root), gpu, desc)?;
            let labels = pipeline::segment(&img, &loaded, progress)?;
            eprintln!("{} {:.1} s", m.family(), tm.elapsed().as_secs_f64());
            write_npy(
                &dir.join(format!("lab_{}.npy", m.family())),
                "|u1",
                &ct.dims,
                &labels,
            )?;
            lens::measure::measure(
                &ct,
                &labels,
                m.classes(),
                &format!("{}:", m.family()),
                &mut f,
            );
        }
        Ok(())
    })?;
    let (front, side) = lens::image::projections(&ct);
    write_npy(
        &dir.join("front.npy"),
        "<f4",
        &[front.h, front.w],
        &f32_bytes(&front.data),
    )?;
    write_npy(
        &dir.join("side.npy"),
        "<f4",
        &[side.h, side.w],
        &f32_bytes(&side.data),
    )?;
    let canvas = lens_pkg.image.canvas_of(&ct);
    let (h, w) = (canvas.len() / 2 / 512, 512);
    write_npy(
        &dir.join("canvas.npy"),
        "<f4",
        &[2, h, w],
        &f32_bytes(&canvas),
    )?;
    let image = lens_pkg.image.predict_canvas(&canvas)?;
    let est = lens::from_features(lens_pkg, f, image, dev, t.elapsed().as_secs_f64())?;
    std::fs::write(
        dir.join("features.json"),
        serde_json::to_string_pretty(&est.features)?,
    )?;
    let raw = serde_json::json!({
        "estimates": est.to_json(),
        "image": {"age": image.age, "weight_kg": image.weight_kg,
                  "height_cm": image.height_cm, "p_male": image.p_male},
        "raw": {"weight_kg": est.weight_kg.value, "height_cm": est.height_cm.value,
                "age": est.age.value, "p_male": est.sex.value,
                "conf": [est.weight_kg.confidence, est.height_cm.confidence,
                         est.age.confidence, est.sex.confidence]},
    });
    std::fs::write(dir.join("result.json"), serde_json::to_string_pretty(&raw)?)?;
    Ok(est)
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut scans: Vec<PathBuf> = Vec::new();
    let mut models_dir: Option<PathBuf> = None;
    let mut device = DevicePref::Auto;
    let mut out: Option<PathBuf> = None;
    let mut with_measurements = false;
    let mut dump_dir: Option<PathBuf> = None;
    while let Some(a) = args.next() {
        let mut next = || args.next().expect("missing value");
        match a.as_str() {
            "--models" => models_dir = Some(PathBuf::from(next())),
            "--device" => device = DevicePref::from_key(&next()).expect("auto, gpu or cpu"),
            "--out" => out = Some(PathBuf::from(next())),
            "--measurements" => with_measurements = true,
            "--dump" => dump_dir = Some(PathBuf::from(next())),
            other if other.starts_with("--") => panic!("unknown option {other:?}"),
            other => scans.push(PathBuf::from(other)),
        }
    }
    if scans.is_empty() {
        anyhow::bail!("usage: lens_cli <DICOM_DIR>... [options]");
    }
    if dump_dir.is_some() && scans.len() != 1 {
        anyhow::bail!("--dump takes one scan");
    }
    let root = models_dir.unwrap_or_else(models::default_root);
    let needed = lens::download_needed(&root);
    if needed > 0 {
        eprintln!(
            "downloading {:.0} MB of models into {}",
            needed as f64 / 1e6,
            root.display()
        );
    }
    let progress = Progress::default();
    let pkg_dir = lens::ensure(&root, &rust_dicom_station::progress::Stderr)?;
    let pkg = Lens::load(&pkg_dir)?;
    let mut rows: Vec<(String, lens::Estimate)> = Vec::new();
    for scan in &scans {
        let study = loader::load_directory(scan, &progress)?;
        let v = &study.volume;
        eprintln!(
            "{}: {} x {} x {} at {:.3} x {:.3} x {:.3} mm",
            scan.display(),
            v.dims[0],
            v.dims[1],
            v.dims[2],
            v.spacing[0],
            v.spacing[1],
            v.spacing[2]
        );
        let est = match &dump_dir {
            Some(d) => dump(v, &pkg, &root, device, d, &progress)?,
            None => {
                let p = Progress::default();
                let r = lens::estimate(v, device, &root, &p);
                p.report(1.0, "");
                r?
            }
        };
        println!(
            "{}\t{}\t{:.1}s on {}",
            scan.display(),
            est.to_json(),
            est.elapsed_secs,
            est.device
        );
        rows.push((scan.display().to_string(), est));
    }
    if let Some(path) = out {
        let mut cols: Vec<String> = [
            "weight_kg",
            "height_cm",
            "age",
            "sex",
            "p_male",
            "weight_kg_answered",
            "height_cm_answered",
            "age_answered",
            "sex_answered",
            "weight_kg_why",
            "height_cm_why",
            "age_why",
            "sex_why",
        ]
        .map(String::from)
        .to_vec();
        if with_measurements {
            let mut names: Vec<String> = rows
                .iter()
                .flat_map(|(_, e)| e.features.keys().cloned())
                .collect();
            names.sort();
            names.dedup();
            cols.extend(names);
        }
        let mut w = std::io::BufWriter::new(std::fs::File::create(&path)?);
        writeln!(w, "scan,{}", cols.join(","))?;
        for (scan, e) in &rows {
            let j = e.to_json();
            let cells: Vec<String> = cols
                .iter()
                .map(|c| match j.get(c) {
                    Some(serde_json::Value::String(s)) => format!("\"{s}\""),
                    Some(v) => v.to_string(),
                    None => e.features.get(c).map(|v| v.to_string()).unwrap_or_default(),
                })
                .collect();
            writeln!(w, "\"{scan}\",{}", cells.join(","))?;
        }
        eprintln!("wrote {}", path.display());
    }
    Ok(())
}
