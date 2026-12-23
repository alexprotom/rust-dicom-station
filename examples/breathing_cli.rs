//! Headless breathing motion from one CT (development / validation tool).
//!
//! ```text
//! cargo run --release --example breathing_cli -- <dicom_dir> [--series N]
//!     [--phase P] [--lobes total|fast|structures] [--fit-lobes MODEL] [--no-snap]
//!     [--no-slip] [--moves NAME[,NAME...]] [--device auto|gpu|cpu] [--models ROOT]
//!     [--work DIR]
//!     (--out DIR | --validate [--register] [--csv FILE])
//! ```
//!
//! Predicts the ten phases of a breath from one chest CT
//! ([`rust_dicom_station::breathing`]). `--phase` is the phase the CT was
//! taken in (70 unless said, or what its description says when it belongs to
//! a 4D set); `--no-snap` leaves the lung model as its shape fit gives it;
//! `--no-slip` drags the chest wall along with the lungs; `--moves` names
//! structures that move with the lungs although the lobes leave them out
//! (a tumour). `--fit-lobes` predicts from the lobes of any model of the
//! registry that draws the five (`nv_ctmr_ct`, which the reference uses,
//! `vista3d`, ...), and `--validate` still scores inside those of `--lobes`:
//! two models' lobes compared by the motion they give.
//!
//! `--out` writes the phases as CT series, and under `structures` a
//! structure set per phase with what is drawn on the CT carried onto it.
//! `--validate` is for a folder that holds a real 4DCT: the CT of phase
//! `--phase` is the only input, and each acquired phase is compared with the
//! prediction and with the CT as it stands ("still"): the lobes
//! TotalSegmentator finds there, the image inside the lungs, the centroids of
//! the structures drawn on every phase (names that differ by the phase only,
//! `Tumor_c00`, `Tumor_c10`...), and with `--register` the displacement field
//! of a deformable registration. `--work DIR` keeps the lobes between runs.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rust_dicom_station::breathing::{self, eval, fit::Lobes, run, Breath, Choices, LobeModel};
use rust_dicom_station::dicom_export;
use rust_dicom_station::geometry::Vec3;
use rust_dicom_station::loader;
use rust_dicom_station::lungmotion::{LungMotion, LOBES};
use rust_dicom_station::models;
use rust_dicom_station::nn::device::DevicePref;
use rust_dicom_station::progress::Progress;
use rust_dicom_station::registration::{self, RegMethod, RegParams, RegionMask};
use rust_dicom_station::segmentation::rasterize_roi;
use rust_dicom_station::volume::Volume;
use rust_dicom_station::zoo::{tg263_name, AutoModel, RunOptions};

fn main() {
    if let Err(e) = run(std::env::args().skip(1).collect()) {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn usage() -> anyhow::Error {
    anyhow::anyhow!(
        "usage: breathing_cli <dicom_dir> [--series N] [--phase P] [--lobes total|fast|structures] \
         [--fit-lobes MODEL] [--no-snap] [--no-slip] [--moves NAME[,NAME...]] [--device auto|gpu|cpu] \
         [--models ROOT] [--work DIR] \
         (--out DIR | --validate [--register] [--csv FILE])"
    )
}

/// The lobes of a scan, from `work` when a run before left them there.
fn lobes_of(
    volume: &Volume,
    name: &str,
    model: LobeModel,
    device: DevicePref,
    root: &Path,
    work: Option<&Path>,
) -> anyhow::Result<Lobes> {
    let kept = work.map(|w| w.join(format!("lobes-{}-{name}.raw", model.key())));
    if let Some(labels) = kept.as_ref().and_then(|f| std::fs::read(f).ok()) {
        if labels.len() == volume.data.len() {
            return Ok(Lobes {
                labels,
                grid: volume.grid(),
            });
        }
    }
    let t = std::time::Instant::now();
    let l = breathing::segment_lobes(volume, model, device, root, &Progress::default())?;
    eprintln!("lobes of {name}: {:.1} s", t.elapsed().as_secs_f64());
    if let Some(f) = kept {
        std::fs::write(f, &l.labels)?;
    }
    Ok(l)
}

/// The five lobes by any model of the registry, told by the TG-263 names of
/// its classes.
fn lobes_by(
    volume: &Volume,
    name: &str,
    model: &AutoModel,
    device: DevicePref,
    root: &Path,
    work: Option<&Path>,
) -> anyhow::Result<Lobes> {
    let grid = volume.grid();
    let kept = work.map(|w| w.join(format!("lobes-{}-{name}.raw", model.key())));
    if let Some(labels) = kept.as_ref().and_then(|f| std::fs::read(f).ok()) {
        if labels.len() == volume.data.len() {
            return Ok(Lobes { labels, grid });
        }
    }
    let opts = RunOptions {
        device,
        ..RunOptions::default()
    };
    let t = std::time::Instant::now();
    let r = model.run(volume, &opts, root, &Progress::default())?;
    eprintln!(
        "{} on {name}: {:.1} s",
        model.key(),
        t.elapsed().as_secs_f64()
    );
    let lobes = LOBES.map(tg263_name);
    let mut to = [0u8; 256];
    let mut found = 0;
    for (i, class) in r.classes.iter().enumerate() {
        let tg = tg263_name(class);
        if let Some(l) = lobes.iter().position(|n| n.is_some() && *n == tg) {
            to[i + 1] = l as u8 + 1;
            found += 1;
        }
    }
    if found != LOBES.len() {
        anyhow::bail!("{} does not draw the five lobes", model.key());
    }
    let labels: Vec<u8> = r.labels.iter().map(|&l| to[l as usize]).collect();
    if let Some(f) = kept {
        std::fs::write(f, &labels)?;
    }
    Ok(Lobes { labels, grid })
}

/// `Tumor_c00` as `Tumor`: the name without a phase at its end.
fn stem(name: &str) -> &str {
    let t = name.trim_end_matches(|c: char| c.is_ascii_digit());
    if t.len() == name.len() {
        return name;
    }
    t.strip_suffix("_c")
        .unwrap_or(t)
        .trim_end_matches(['_', ' '])
}

/// The centroid of every structure drawn on a series.
fn centroids(study: &loader::LoadedStudy, uid: &str, volume: &Volume) -> BTreeMap<String, Vec3> {
    let mut out = BTreeMap::new();
    let grid = volume.grid();
    for set in &study.structure_sets {
        if set.referenced_series_uid != uid {
            continue;
        }
        for roi in &set.rois {
            let Some(mask) = rasterize_roi(&grid, roi) else {
                continue;
            };
            let (mut sum, mut n) = (Vec3::ZERO, 0.0);
            let [nx, ny, _] = grid.dims;
            for (v, _) in mask.iter().enumerate().filter(|(_, &m)| m != 0) {
                sum = sum
                    + Vec3::new(
                        (v % nx) as f64,
                        (v / nx % ny) as f64,
                        (v / (nx * ny)) as f64,
                    );
                n += 1.0;
            }
            if n > 0.0 {
                let c = sum * (1.0 / n);
                out.insert(
                    stem(&roi.name).to_string(),
                    grid.voxel_to_patient(c.x, c.y, c.z),
                );
            }
        }
    }
    out
}

fn run(argv: Vec<String>) -> anyhow::Result<()> {
    let mut args = argv.into_iter();
    let mut dir: Option<PathBuf> = None;
    let mut root = models::default_root();
    let (mut series, mut phase): (Option<usize>, Option<f64>) = (None, None);
    let mut lobes = LobeModel::default();
    let mut fit_lobes: Option<AutoModel> = None;
    let mut choices = Choices::default();
    let mut device = DevicePref::Auto;
    let (mut work, mut out): (Option<PathBuf>, Option<PathBuf>) = (None, None);
    let (mut validate, mut register) = (false, false);
    let mut csv: Option<PathBuf> = None;
    let mut moves: Vec<String> = Vec::new();
    while let Some(a) = args.next() {
        let mut next = || args.next().ok_or_else(usage);
        match a.as_str() {
            "--series" => series = Some(next()?.parse()?),
            "--phase" => phase = Some(next()?.parse()?),
            "--lobes" => {
                let k = next()?;
                lobes = LobeModel::from_key(&k)
                    .ok_or_else(|| anyhow::anyhow!("unknown lobe model {k:?}"))?;
            }
            "--fit-lobes" => {
                let k = next()?;
                fit_lobes = Some(
                    AutoModel::from_key(&k)
                        .ok_or_else(|| anyhow::anyhow!("unknown model {k:?}"))?,
                );
            }
            "--no-snap" => choices.snap = false,
            "--no-slip" => choices.slip = None,
            "--moves" => moves = next()?.split(',').map(|s| s.trim().to_string()).collect(),
            "--device" => {
                let k = next()?;
                device = DevicePref::from_key(&k)
                    .ok_or_else(|| anyhow::anyhow!("unknown device {k:?}"))?;
            }
            "--models" => root = PathBuf::from(next()?),
            "--work" => work = Some(PathBuf::from(next()?)),
            "--out" => out = Some(PathBuf::from(next()?)),
            "--validate" => validate = true,
            "--register" => register = true,
            "--csv" => csv = Some(PathBuf::from(next()?)),
            other if !other.starts_with("--") && dir.is_none() => dir = Some(other.into()),
            other => anyhow::bail!("unknown argument {other}"),
        }
    }
    let dir = dir.ok_or_else(usage)?;
    if validate == out.is_some() {
        return Err(usage());
    }
    if let Some(w) = &work {
        std::fs::create_dir_all(w)?;
    }
    let progress = Progress::default();
    let study = loader::load_directory(&dir, &progress)?;
    // Which phase each CT series is, where a 4D set says.
    let phases: Vec<(usize, f64)> = study
        .fourd_groups
        .iter()
        .flat_map(|g| g.resolve(&study.series).into_iter().zip(&g.members))
        .filter_map(|(i, m)| Some((i?, m.percent? as f64)))
        .collect();
    let wanted = phase.unwrap_or(choices.source_phase);
    let source = match series {
        Some(n) => n
            .checked_sub(1)
            .filter(|&i| i < study.series.len())
            .ok_or_else(|| anyhow::anyhow!("the folder has {} series", study.series.len()))?,
        None => phases
            .iter()
            .find(|p| (p.1 - wanted).abs() < 0.5)
            .map_or(study.active_series, |p| p.0),
    };
    choices.source_phase = phase
        .or(phases.iter().find(|p| p.0 == source).map(|p| p.1))
        .unwrap_or(choices.source_phase);
    let volume_of = |i: usize| -> anyhow::Result<Arc<Volume>> {
        if i == study.active_series {
            return Ok(study.volume.clone());
        }
        Ok(Arc::new(
            loader::load_series_volume(&study.series[i], &progress)?.0,
        ))
    };
    let ct = volume_of(source)?;
    eprintln!(
        "CT: series {} ({}), taken as the {:.0} % phase",
        source + 1,
        study.series[source].description,
        choices.source_phase
    );
    let name = |i: usize| format!("{:02}", i + 1);
    // What is scored, and what the prediction is made from.
    let scored = match lobes {
        LobeModel::Drawn => run::drawn_lobes(&study, &study.series[source], &ct)?,
        _ => lobes_of(&ct, &name(source), lobes, device, &root, work.as_deref())?,
    };
    let volumes = |what: &str, l: &Lobes| {
        let v = l.volumes_cm3();
        eprintln!(
            "{what}, cm3: {v:.0?}, together {:.0}",
            v.iter().sum::<f64>()
        );
    };
    volumes("lobes", &scored);
    let found = match &fit_lobes {
        Some(m) => {
            let l = lobes_by(&ct, &name(source), m, device, &root, work.as_deref())?;
            volumes(&format!("lobes of {}", m.key()), &l);
            let apart = eval::lobe_distance(&l, &scored);
            println!(
                "the two models' lobes: {:.2} mm apart, {:.2} p95",
                apart.mean, apart.p95
            );
            l
        }
        None => scored.clone(),
    };
    let carried = run::carries(&study, &study.series[source], &ct.grid(), None, &moves)?;
    if let Some(out) = out {
        let req = run::Request {
            lobes,
            choices,
            device,
            structures: carried,
            ..run::Request::new(rust_dicom_station::sct::next_series_number(&study))
        };
        let series = &study.series[source];
        let o = run::predict_from_lobes(&ct, series, found, &req, &root, &out, &progress)?;
        // The structure sets beside the series, one a phase.
        dicom_export::export_derived(
            &o.study,
            &out.join("structures"),
            &dicom_export::ExportParams::for_study(&study),
            &progress,
        )?;
        println!("{}", run::summary(&o));
        println!(
            "fit {:.2} mm mean, {:.2} p95; coefficients {:.2?}",
            o.fit.mean, o.fit.p95, o.fit.coefficients
        );
        for p in &o.phases {
            println!(
                "{:3} %: lungs {:.0} cm3, surface moved {:.1} mm mean, {:.1} most",
                p.percent, p.lungs_cm3, p.moved_mean, p.moved_max
            );
        }
        for e in &o.excursions {
            println!("{:28} {:5.1} mm peak to peak", e.name, e.mm);
        }
        for c in &o.cautions {
            println!("caution: {c}");
        }
        return Ok(());
    }
    let with: Vec<_> = carried
        .iter()
        .filter(|c| c.with_lungs)
        .map(|c| &c.mask)
        .collect();
    let t = std::time::Instant::now();
    let model = LungMotion::load(&root, &progress)?;
    eprintln!("model loaded: {:.1} s", t.elapsed().as_secs_f64());
    let t = std::time::Instant::now();
    let breath = Breath::new(model, found, &with, choices, &progress)?;
    let f = &breath.fit;
    eprintln!("fitted: {:.1} s", t.elapsed().as_secs_f64());
    println!(
        "coefficients {:.2?} (training patients' own spread: {:.2?}){}",
        f.coefficients,
        breath.model.unusual(&f.coefficients),
        if f.at_bound().is_empty() {
            ""
        } else {
            "; some at the bound"
        }
    );
    println!("affine {:.4?}", &f.affine.0[..3]);
    println!(
        "model to lobes: shape fit {:.2} mm mean, {:.2} p95{}",
        f.shape.mean,
        f.shape.p95,
        f.snapped.map_or(String::new(), |s| format!(
            "; drawn onto the lobes {:.2}, {:.2}",
            s.mean, s.p95
        ))
    );
    let mut phases = phases;
    phases.sort_by(|a, b| a.1.total_cmp(&b.1));
    let start = centroids(&study, &study.series[source].uid, &ct);
    let mut table = String::from(
        "phase,lobe_mean,lobe_mean_still,lobe_p95,lobe_p95_still,mae,mae_still,ncc,ncc_still,\
         field_median,field_median_still,field_p95,field_p95_still,volume_pred,volume,\
         volume_still\n",
    );
    // Structure -> its track: phase, acquired, predicted, registered.
    let mut tracks: BTreeMap<String, Vec<[Vec3; 3]>> = BTreeMap::new();
    for &(i, p) in &phases {
        let real = volume_of(i)?;
        if !real.grid().matches(&ct.grid()) {
            anyhow::bail!("series {} is on another grid than the CT", i + 1);
        }
        let real_lobes = lobes_of(&real, &name(i), lobes, device, &root, work.as_deref())?;
        let t = std::time::Instant::now();
        let motion = breath.motion(p, &progress)?;
        let t_net = t.elapsed().as_secs_f64();
        let (pull, push) = (breath.pull(&motion), breath.push(&motion));
        let t_field = t.elapsed().as_secs_f64() - t_net;
        let made = breathing::warp(&ct, &pull);
        let t_warp = t.elapsed().as_secs_f64() - t_net - t_field;
        let moved = Lobes {
            labels: breathing::warp_labels(&ct.grid(), &scored.labels, &pull),
            grid: ct.grid(),
        };
        let lungs: Vec<u8> = real_lobes.labels.iter().map(|&l| (l != 0) as u8).collect();
        let near = eval::lobe_distance(&moved, &real_lobes);
        let near_still = eval::lobe_distance(&scored, &real_lobes);
        let like = eval::likeness(&made, &real, &lungs);
        let like_still = eval::likeness(&ct, &real, &lungs);
        let truth = if register && i != source {
            let mask: Vec<u8> = scored.labels.iter().map(|&l| (l != 0) as u8).collect();
            let params = RegParams {
                method: RegMethod::PlastimatchBSpline,
                grid_spacing_mm: 20.0,
                levels: 3,
                iterations: 60,
                region: RegionMask::from_mask(&ct, &mask, "lungs".into(), 10.0).map(Arc::new),
                init: registration::Init::Identity,
                ..RegParams::default()
            };
            Some(registration::register(&ct, &real, &params, &progress)?.transform)
        } else {
            None
        };
        let field = truth.as_ref().map(|t| eval::field_error(&push, t, &scored));
        let (folded, least) = breathing::field::folding(&pull);
        let sum = |l: &Lobes| l.volumes_cm3().iter().sum::<f64>();
        println!(
            "{p:3.0} %: lobes {:.2} mm (still {:.2}), p95 {:.2} ({:.2}); lungs {:.0} cm3 \
             (acquired {:.0}, still {:.0}); MAE {:.1} HU ({:.1}), NCC {:.4} ({:.4}){}; \
             least Jacobian {least:.2}, {folded} folded; net {t_net:.1} s, fields {t_field:.1} s, \
             warp {t_warp:.1} s",
            near.mean,
            near_still.mean,
            near.p95,
            near_still.p95,
            sum(&moved),
            sum(&real_lobes),
            sum(&scored),
            like.mae,
            like_still.mae,
            like.ncc,
            like_still.ncc,
            field.map_or(String::new(), |f| format!(
                "; field off by {:.2} median ({:.2}), {:.2} p95 ({:.2})",
                f.predicted.median, f.still.median, f.predicted.p95, f.still.p95
            )),
        );
        let nan = eval::Spread {
            median: f64::NAN,
            p95: f64::NAN,
        };
        let f = field.unwrap_or(eval::Pair {
            predicted: nan,
            still: nan,
        });
        table += &format!(
            "{p:.0},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{:.5},{:.5},{:.3},{:.3},{:.3},{:.3},\
             {:.0},{:.0},{:.0}\n",
            near.mean,
            near_still.mean,
            near.p95,
            near_still.p95,
            like.mae,
            like_still.mae,
            like.ncc,
            like_still.ncc,
            f.predicted.median,
            f.still.median,
            f.predicted.p95,
            f.still.p95,
            sum(&moved),
            sum(&real_lobes),
            sum(&scored),
        );
        let now = centroids(&study, &study.series[i].uid, &real);
        for (s, &from) in &start {
            if let Some(&there) = now.get(s) {
                let reg = truth.as_ref().map_or(from, |t| from + t.displacement(from));
                tracks.entry(s.clone()).or_default().push([
                    there,
                    from + push.sample_patient(from),
                    reg,
                ]);
            }
        }
    }
    println!(
        "\n{:12} {:>9} {:>9} {:>10} {:>10} {:>10}",
        "structure", "p2p real", "p2p pred", "mean error", "max error", "still mean"
    );
    table += "\nstructure,p2p_acquired,p2p_predicted,error_mean,error_max,still_mean,registered\n";
    for (s, t) in &tracks {
        let real: Vec<Vec3> = t.iter().map(|p| p[0]).collect();
        let pred: Vec<Vec3> = t.iter().map(|p| p[1]).collect();
        let off: Vec<f64> = t.iter().map(|p| (p[0] - p[1]).length()).collect();
        let still: Vec<f64> = real.iter().map(|&p| (p - start[s]).length()).collect();
        let reg: Vec<f64> = t.iter().map(|p| (p[0] - p[2]).length()).collect();
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let row = [
            eval::peak_to_peak(&real),
            eval::peak_to_peak(&pred),
            mean(&off),
            off.iter().fold(0f64, |a, &b| a.max(b)),
            mean(&still),
        ];
        println!(
            "{s:12} {:9.2} {:9.2} {:10.2} {:10.2} {:10.2}{}",
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            if register {
                format!("   registration {:.2}", mean(&reg))
            } else {
                String::new()
            }
        );
        table += &format!(
            "{s},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}\n",
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            if register { mean(&reg) } else { f64::NAN }
        );
    }
    if let Some(f) = csv {
        std::fs::write(f, table)?;
    }
    Ok(())
}
