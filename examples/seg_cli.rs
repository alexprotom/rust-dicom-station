//! Headless automatic segmentation with any model of the registry
//! (development / validation tool), with TotalSegmentator's own options.
//!
//! ```text
//! cargo run --release --example seg_cli -- --list [--models ROOT]
//! cargo run --release --example seg_cli -- --classes KEY        # totalseg_info --classes
//! cargo run --release --example seg_cli -- --find NAME[,NAME]   # the models that segment it
//! cargo run --release --example seg_cli -- --modality <dicom_dir> [--normalized]
//!     [--models ROOT] [--device auto|gpu|cpu]                   # totalseg_get_modality
//! cargo run --release --example seg_cli -- <dicom_dir> <out_prefix>
//!     [--model KEY] [--models ROOT] [--device auto|gpu|cpu] [--parts a,b,...]
//!     [--nnunet-folder DIR]... [--repeat N] [--export exact|nearest]
//!     [--roi-subset a,b,...] [--roi-subset-robust a,b,...] [--robust-crop] [--body-seg]
//!     [--remove-small-blobs [MM3]] [--no-derived-masks]
//!     [--statistics FILE] [--stats-aggregation mean|median] [--stats-include-incomplete]
//!     [--statistics-extra] [--stats-normalized] [--report FILE]
//! ```
//!
//! `--model` is a registry key (`--list` prints them: `total_fast`,
//! `total_v3`, `total_mr`, `mrsegmentator`, `lung_vessels`,
//! `lungmask_lobes`, ...); the older `total` variant names (`fast3`,
//! `highres-v3`, ...) are accepted too. `--models` is the model folder, the
//! viewer's by default (`~/.local/share/RustDICOMStation/models` on Linux,
//! `%LOCALAPPDATA%\RustDICOMStation\models` on Windows). The viewer's
//! settings apply as they do in the viewer: the TotalSegmentator licence
//! number the licensed models download with, and the nnU-Net model folders
//! added in its model manager; `--nnunet-folder` adds one more for this run.
//!
//! `--export` says how an nnU-Net model's labels reach the scan's grid:
//! `exact` (the default) interpolates the class scores onto it and takes the
//! argmax there, as nnU-Net 2.9.0's streaming predictor does; `nearest`
//! takes the argmax on the model grid and gives each scan voxel the nearest
//! model voxel's label, as TotalSegmentator up to 2.18 did.
//!
//! TotalSegmentator's options mean what its command line's do
//! (`docs/auto-segmentation.md`, *TotalSegmentator's options*):
//! `--roi-subset` (a `total` model only: the scan cut to the structures'
//! region as the 6 mm model finds it, only their sub-models run, the other
//! labels cleared; `--roi-subset-robust` finds the region with the 3 mm
//! model), `--robust-crop`, `--body-seg`, `--remove-small-blobs` (200 mm³
//! without a number), `--no-derived-masks` (the CT body models' `body` and
//! `skin`). Structures are named by the model's class names or their
//! TG-263 names. `--statistics FILE` writes `statistics.json` as
//! TotalSegmentator does (volume in mm³ and mean value per class; with
//! `--stats-aggregation median` the median; a class within three voxels of
//! the image's edge gets zeros unless `--stats-include-incomplete`;
//! `--statistics-extra` adds the voxel count, spread, range, centroid and
//! box). `--report FILE` writes a run manifest: versions, model, options,
//! device, classes, time, files written.
//!
//! `--repeat N` runs the model N times in this one process, each run on a
//! thread of its own as the viewer runs it, and after each prints what the
//! GPU's memory pools still hold (and what they hold once the memory of the
//! threads that ended is given back, `nn::device::memory`); a later run
//! whose labels differ from the first's is an error. It is how a second run
//! running out of GPU memory, as it once did, shows itself without a window.
//!
//! Writes `<out_prefix>.bin` (u8 labels, `Volume::data` order) and
//! `<out_prefix>.json` (dims, spacing, origin, the model, its class table
//! and the structures found) so external tools - a comparison against the
//! reference implementation, say - can read the result. The derived masks
//! of the body models, which overlap the label map, go to
//! `<out_prefix>_<name>.bin` (u8, 0 or 1).

use std::io::Write;
use std::path::PathBuf;

use rust_dicom_station::autoseg::stats::{Aggregation, StatsOptions};
use rust_dicom_station::autoseg::{modality, TaskOptions};
use rust_dicom_station::loader;
use rust_dicom_station::models;
use rust_dicom_station::nn::device::DevicePref;
use rust_dicom_station::progress::Progress;
use rust_dicom_station::workflow::totalseg;
use rust_dicom_station::zoo::{AutoModel, RunOptions};

#[allow(dead_code)]
fn main() {
    if let Err(e) = run(std::env::args().skip(1).collect()) {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

/// A comma-separated list as names.
fn names(v: &str) -> Vec<String> {
    v.split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// The tool, on its arguments (without the program name).
pub fn run(argv: Vec<String>) -> anyhow::Result<()> {
    let mut args = argv.into_iter().peekable();
    let mut positional: Vec<String> = Vec::new();
    let mut model_key: Option<String> = None;
    let mut folders: Vec<PathBuf> = Vec::new();
    let mut root = models::default_root();
    let mut device = DevicePref::Auto;
    let mut parts: Option<Vec<String>> = None;
    let mut list = false;
    let mut classes_of: Option<String> = None;
    let mut find: Option<String> = None;
    let mut modality_of = false;
    let mut normalized = false;
    let mut repeat = 1usize;
    let mut export = rust_dicom_station::autoseg::Export::default();
    let mut roi: Vec<String> = Vec::new();
    let mut task = TaskOptions::default();
    let mut statistics: Option<PathBuf> = None;
    let mut stats = StatsOptions::default();
    let mut report: Option<PathBuf> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--list" => list = true,
            "--classes" => classes_of = Some(args.next().ok_or_else(usage)?),
            "--find" => find = Some(args.next().ok_or_else(usage)?),
            "--modality" => modality_of = true,
            "--normalized" => normalized = true,
            "--model" | "--variant" => model_key = Some(args.next().ok_or_else(usage)?),
            "--nnunet-folder" => folders.push(PathBuf::from(args.next().ok_or_else(usage)?)),
            "--models" | "--models-dir" => root = PathBuf::from(args.next().ok_or_else(usage)?),
            "--device" => {
                let v = args.next().unwrap_or_default();
                device = DevicePref::from_key(&v)
                    .ok_or_else(|| anyhow::anyhow!("unknown device {v:?}"))?;
            }
            "--export" => {
                let v = args.next().unwrap_or_default();
                export = rust_dicom_station::autoseg::Export::from_key(&v)
                    .ok_or_else(|| anyhow::anyhow!("--export takes exact or nearest, not {v:?}"))?;
            }
            "--repeat" => {
                let v = args.next().ok_or_else(usage)?;
                repeat =
                    v.parse::<usize>().ok().filter(|&n| n >= 1).ok_or_else(|| {
                        anyhow::anyhow!("--repeat takes a count of runs, not {v:?}")
                    })?;
            }
            "--parts" => parts = Some(names(&args.next().ok_or_else(usage)?)),
            "--roi-subset" | "--roi_subset" => roi = names(&args.next().ok_or_else(usage)?),
            "--roi-subset-robust" | "--roi_subset_robust" => {
                roi = names(&args.next().ok_or_else(usage)?);
                task.robust_crop = true;
            }
            "--robust-crop" | "--robust_crop" => task.robust_crop = true,
            "--body-seg" | "--body_seg" => task.body_seg = true,
            "--remove-small-blobs" | "--remove_small_blobs" => {
                // An optional volume, as upstream's `nargs="?"`.
                let mm3 = match args.peek().and_then(|v| v.parse::<f64>().ok()) {
                    Some(v) => {
                        args.next();
                        v
                    }
                    None => 200.0,
                };
                if mm3.is_nan() || mm3 < 0.0 {
                    anyhow::bail!("--remove-small-blobs takes a volume of 0 mm3 or more");
                }
                task.remove_small_blobs_mm3 = Some(mm3);
            }
            "--no-derived-masks" | "--no_derived_masks" => task.no_derived_masks = true,
            "--statistics" => statistics = Some(PathBuf::from(args.next().ok_or_else(usage)?)),
            "--stats-aggregation" | "--stats_aggregation" => {
                let v = args.next().unwrap_or_default();
                stats.aggregation = Aggregation::from_key(&v).ok_or_else(|| {
                    anyhow::anyhow!("--stats-aggregation takes mean or median, not {v:?}")
                })?;
            }
            "--stats-include-incomplete" | "--stats_include_incomplete" => {
                stats.exclude_at_border = false
            }
            "--statistics-extra" | "--statistics_extra" => stats.extra = true,
            "--stats-normalized" => stats.normalized = true,
            "--report" => report = Some(PathBuf::from(args.next().ok_or_else(usage)?)),
            other if !other.starts_with("--") => positional.push(other.to_string()),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let mut prefs = rust_dicom_station::settings::load();
    prefs.nnunet_folders.extend(folders);
    for (dir, why) in models::apply_settings(&prefs) {
        eprintln!("nnU-Net folder {} not used: {why}", dir.display());
    }
    // A folder that is one engine's folder (what the older tool took) means
    // the model folder above it.
    if root
        .file_name()
        .is_some_and(|n| models::Engine::ALL.iter().any(|e| n == e.subdir()))
    {
        if let Some(parent) = root.parent() {
            root = parent.to_path_buf();
        }
    }
    if let Some(key) = classes_of {
        let m = AutoModel::from_key(&key)
            .ok_or_else(|| anyhow::anyhow!("unknown model {key:?}; --list prints the models"))?;
        println!("{} ({}): {} classes", m.key(), m.label(), m.classes().len());
        for c in totalseg::class_table(&m) {
            println!(
                "{:4}  {:42} {:14} {}",
                c["label"],
                c["name"].as_str().unwrap_or(""),
                c["tg263"].as_str().unwrap_or(""),
                c["part"].as_str().unwrap_or("")
            );
        }
        return Ok(());
    }
    if let Some(list) = find {
        for n in names(&list) {
            let hits = totalseg::models_with(&n);
            println!("{n}: {} model(s)", hits.len());
            for (m, l, c) in hits {
                println!(
                    "  {:28} label {:3} {:30} {} {}",
                    m.key(),
                    l,
                    c,
                    m.modality().label(),
                    m.licence().name()
                );
            }
        }
        return Ok(());
    }
    if list {
        println!(
            "{:28} {:8} {:9} {:26} {:>8}  label",
            "key", "modality", "classes", "licence", "download"
        );
        for m in AutoModel::all() {
            let need = m.download_needed(None, &root);
            println!(
                "{:28} {:8} {:9} {:26} {:>8}  {}",
                m.key(),
                m.modality().label(),
                m.classes().len(),
                m.licence().name(),
                if need == 0 {
                    "ready".to_string()
                } else {
                    models::human_bytes(need)
                },
                m.label()
            );
        }
        return Ok(());
    }
    if modality_of {
        let [dir] = positional.as_slice() else {
            return Err(usage());
        };
        let progress = Progress::default();
        let study = loader::load_directory(&PathBuf::from(dir), &progress)?;
        let method = if normalized {
            modality::Method::Structures
        } else {
            modality::Method::Values
        };
        let t = std::time::Instant::now();
        let e = totalseg::estimate_modality(&study.volume, method, device, &root, &progress)?;
        let header = study
            .series
            .get(study.active_series)
            .map(|s| s.modality.clone())
            .unwrap_or_default();
        let mut v = totalseg::modality_json(&e, &header);
        v["seconds"] = serde_json::json!((t.elapsed().as_secs_f64() * 100.0).round() / 100.0);
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(());
    }
    let model = match &model_key {
        Some(k) => AutoModel::from_key(k)
            .ok_or_else(|| anyhow::anyhow!("unknown model {k:?}; --list prints the models"))?,
        None => AutoModel::default_for("CT"),
    };
    if positional.len() != 2 {
        return Err(usage());
    }
    if !roi.is_empty() {
        if !model.takes_roi_subset() {
            anyhow::bail!(
                "--roi-subset works with the TotalSegmentator `total` models only, not {}",
                model.key()
            );
        }
        task.roi_subset = totalseg::resolve_classes(&model, &roi)?;
    }
    let dir = PathBuf::from(&positional[0]);
    let out_prefix = positional[1].clone();
    let names = model.part_names();
    let parts = match parts {
        None => None,
        Some(want) => {
            let mut on = vec![false; names.len()];
            for p in &want {
                let i = names
                    .iter()
                    .position(|n| n.eq_ignore_ascii_case(p))
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "unknown part {p}; {} has {}",
                            model.key(),
                            names.join(", ")
                        )
                    })?;
                on[i] = true;
            }
            Some(on)
        }
    };

    let progress = Progress::default();
    eprintln!("loading {} ...", dir.display());
    let t_load = std::time::Instant::now();
    let study = loader::load_directory(&dir, &progress)?;
    let vol = &study.volume;
    eprintln!(
        "volume {}x{}x{} @ {:.3}/{:.3}/{:.3} mm, loaded in {:.2} s; model {} ({})",
        vol.dims[0],
        vol.dims[1],
        vol.dims[2],
        vol.spacing[0],
        vol.spacing[1],
        vol.spacing[2],
        t_load.elapsed().as_secs_f64(),
        model.key(),
        model.label()
    );

    let opts = RunOptions {
        device,
        parts: parts.clone(),
        export,
        task: task.clone(),
    };
    let t_all = std::time::Instant::now();
    let mut first: Option<Vec<u8>> = None;
    let mut result = None;
    for round in 1..=repeat {
        if repeat > 1 {
            eprintln!("run {round} of {repeat}");
        }
        let ap = Progress::default();
        let t = std::time::Instant::now();
        let done = std::sync::atomic::AtomicBool::new(false);
        let r = std::thread::scope(|s| {
            let (done_ref, ap_ref) = (&done, &ap);
            let printer = s.spawn(move || {
                let mut last = String::new();
                while !done_ref.load(std::sync::atomic::Ordering::Relaxed) {
                    let msg = ap_ref.get();
                    if msg != last {
                        eprintln!(
                            "[{:6.1}s] {:5.1}% {}",
                            t.elapsed().as_secs_f64(),
                            ap_ref.frac() * 100.0,
                            msg
                        );
                        last = msg;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(500));
                }
            });
            // On a thread that ends with the run, as a job of the viewer.
            let r = s
                .spawn(|| model.run(vol, &opts, &root, &ap))
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("the run panicked")));
            done.store(true, std::sync::atomic::Ordering::Relaxed);
            let _ = printer.join();
            r
        })
        .map_err(|e| e.context(format!("run {round} of {repeat}")))?;
        eprintln!(
            "finished in {:.1}s on {} ({} structures found)",
            t.elapsed().as_secs_f64(),
            r.device,
            r.organs.len()
        );
        if repeat > 1 {
            report_gpu_memory(round);
        }
        match &first {
            None => first = Some(r.labels.clone()),
            Some(f) if *f != r.labels => {
                let differ = f.iter().zip(&r.labels).filter(|(a, b)| a != b).count();
                anyhow::bail!("run {round} labelled {differ} voxels otherwise than run 1");
            }
            Some(_) => {}
        }
        result = Some(r);
    }
    let result = result.expect("at least one run");
    for n in &result.notes {
        eprintln!("note: {n}");
    }
    // What the viewer does with the labels once the person has chosen the
    // structures: one mask per class, in one pass over the label map (here
    // every class found), timed as the last stage of a run.
    let t_masks = std::time::Instant::now();
    let classes: Vec<(u8, String, [u8; 3])> = result
        .organs
        .iter()
        .map(|o| (o.label, o.name.to_string(), o.color))
        .collect();
    let masks = rust_dicom_station::segmentation::Segmentation::from_autoseg(&result, &classes);
    eprintln!(
        "{} masks built in {:.2} s",
        masks.len(),
        t_masks.elapsed().as_secs_f64()
    );
    drop(masks);

    let mut written: Vec<String> = Vec::new();
    std::fs::write(format!("{out_prefix}.bin"), &result.labels)?;
    written.push(format!("{out_prefix}.bin"));
    for e in &result.extra {
        let path = format!("{out_prefix}_{}.bin", result.class_name(e.label));
        std::fs::write(&path, &e.mask)?;
        written.push(path);
    }
    let mut j = std::fs::File::create(format!("{out_prefix}.json"))?;
    written.push(format!("{out_prefix}.json"));
    writeln!(j, "{{")?;
    writeln!(j, "  \"model\": \"{}\",", result.model)?;
    writeln!(
        j,
        "  \"dims\": [{}, {}, {}],",
        vol.dims[0], vol.dims[1], vol.dims[2]
    )?;
    writeln!(
        j,
        "  \"spacing\": [{}, {}, {}],",
        vol.spacing[0], vol.spacing[1], vol.spacing[2]
    )?;
    writeln!(
        j,
        "  \"origin\": [{}, {}, {}],",
        vol.origin.x, vol.origin.y, vol.origin.z
    )?;
    writeln!(j, "  \"elapsed_secs\": {},", result.elapsed_secs)?;
    writeln!(j, "  \"device\": \"{}\",", result.device)?;
    let classes: Vec<String> = result.classes.iter().map(|c| format!("\"{c}\"")).collect();
    writeln!(j, "  \"classes\": [{}],", classes.join(", "))?;
    writeln!(j, "  \"organs\": [")?;
    for (i, o) in result.organs.iter().enumerate() {
        writeln!(
            j,
            "    {{\"label\": {}, \"name\": \"{}\", \"voxels\": {}, \"cm3\": {:.2}}}{}",
            o.label,
            o.name,
            o.voxels,
            o.cm3,
            if i + 1 < result.organs.len() { "," } else { "" }
        )?;
    }
    writeln!(j, "  ]")?;
    writeln!(j, "}}")?;
    for o in result.organs.iter().take(25) {
        eprintln!("  {:3}  {:32} {:9.1} cm3", o.label, o.name, o.cm3);
    }
    if let Some(path) = &statistics {
        let t = std::time::Instant::now();
        let s = totalseg::statistics(&result, vol, &task.roi_subset, &stats);
        std::fs::write(path, rds_stats_text(&s))?;
        written.push(path.display().to_string());
        eprintln!(
            "statistics of {} classes written to {} in {:.2} s",
            s.len(),
            path.display(),
            t.elapsed().as_secs_f64()
        );
    }
    if let Some(path) = &report {
        let shown: Vec<(usize, &str)> = result
            .classes
            .iter()
            .enumerate()
            .filter(|(_, c)| task.roi_subset.is_empty() || task.roi_subset.iter().any(|r| r == *c))
            .map(|(i, c)| (i + 1, *c))
            .collect();
        // The sub-models that ran: those asked for, and of them, with a ROI
        // subset, only those that predict one of its structures.
        let on: Vec<bool> = match model {
            AutoModel::Nn(t) => {
                rust_dicom_station::autoseg::task::parts_for(t, parts.as_deref(), &task)?
            }
            _ => parts.clone().unwrap_or_else(|| vec![true; names.len()]),
        };
        let ran: Vec<String> = names
            .iter()
            .zip(&on)
            .filter(|(_, o)| **o)
            .map(|(n, _)| n.clone())
            .collect();
        let manifest = serde_json::json!({
            "rust_dicom_station_version": env!("CARGO_PKG_VERSION"),
            "model": model.key(),
            "model_label": model.label(),
            "family": model.family().label(),
            "modality": model.modality().label(),
            "licence": model.licence().name(),
            "license_required": model.licence().needs_licence_number(),
            "device": result.device,
            "export": export.key(),
            "parts": ran,
            "roi_subset": task.roi_subset,
            "robust_crop": task.robust_crop,
            "body_seg": task.body_seg,
            "remove_small_blobs_mm3": task.remove_small_blobs_mm3,
            "derived_masks": !task.no_derived_masks,
            "statistics": statistics.as_ref().map(|_| serde_json::json!({
                "aggregation": stats.aggregation.key(),
                "include_incomplete": !stats.exclude_at_border,
                "extra": stats.extra,
                "normalized": stats.normalized,
            })),
            "input": dir.display().to_string(),
            "num_classes": shown.len(),
            "classes": shown
                .iter()
                .map(|(l, c)| (l.to_string(), serde_json::json!(c)))
                .collect::<serde_json::Map<_, _>>(),
            "found": result.organs.len(),
            "notes": result.notes,
            "runtime_seconds": (t_all.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            "output_files": written,
        });
        std::fs::write(path, serde_json::to_string_pretty(&manifest)?)?;
        eprintln!("run report written to {}", path.display());
    }
    Ok(())
}

/// `statistics.json`'s text.
fn rds_stats_text(s: &[rust_dicom_station::autoseg::stats::ClassStats]) -> String {
    rust_dicom_station::autoseg::stats::statistics_json(s)
}

/// What the GPU's memory pools hold after a run, as the thread it ran on
/// left them, then once the memory of the threads that ended is given back.
#[cfg(feature = "gpu")]
fn report_gpu_memory(round: usize) {
    use rust_dicom_station::nn::device::memory;
    let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
    let Some((held, streams)) = memory::held() else {
        return;
    };
    memory::release_all();
    let (after, left) = memory::held().unwrap_or((0, 0));
    eprintln!(
        "GPU memory after run {round}: {:.0} MB in {streams} stream(s); {:.0} MB in {left} once \
         the ended threads' memory is given back",
        mb(held),
        mb(after)
    );
}

#[cfg(not(feature = "gpu"))]
fn report_gpu_memory(_round: usize) {}

fn usage() -> anyhow::Error {
    anyhow::anyhow!(
        "usage: seg_cli --list [--models ROOT] | seg_cli --classes KEY | seg_cli --find NAME,... \
         | seg_cli --modality <dicom_dir> [--normalized] | seg_cli <dicom_dir> <out_prefix> \
         [--model KEY] [--models ROOT] [--device auto|gpu|cpu] [--parts a,b,...] \
         [--nnunet-folder DIR]... [--repeat N] [--export exact|nearest] [--roi-subset a,b,...] \
         [--roi-subset-robust a,b,...] [--robust-crop] [--body-seg] [--remove-small-blobs [MM3]] \
         [--no-derived-masks] [--statistics FILE] [--stats-aggregation mean|median] \
         [--stats-include-incomplete] [--statistics-extra] [--stats-normalized] [--report FILE]"
    )
}
