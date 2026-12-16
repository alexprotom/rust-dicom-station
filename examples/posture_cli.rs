//! The posture model, headless ([`rust_dicom_station::workflow::posture`]):
//! two or more studies in, the tables and the key frames out.
//!
//! ```text
//! cargo run --release --example posture_cli -- <STATE_A> <STATE_B> [<STATE_C> ...] [options]
//! cargo run --release --example posture_cli -- --phantom [--angle DEG] [options]
//! cargo run --release --example posture_cli -- <CT_FOLDER> --simulate tx,ty,tz,rx,ry,rz [options]
//! ```
//!
//! Each state is a folder the viewer would open (its displayed series and
//! the structure set drawn on it), or `SERIES_DIR::STRUCTURE_SET_FILE` - one
//! series' folder and one structure set beside it, as an archive files
//! them, read where they are. `--phantom` builds the articulated
//! phantom of the tests (`gen_test_data::articulated_pair`: two bones on a
//! hinge turned by `--angle`, default 40) and prints its ground truth
//! beside the model's answer. `--simulate` is the self-test on any CT: the
//! second state is the first moved by the simulator's known rigid motion
//! (mm, degrees), so every body should read that motion back.
//!
//! Options:
//!
//! * `--anchor NAME|auto|image|scanner` - what is held still (default: the
//!   phantom's `BONE_UPPER`, otherwise `auto`: the sacrum when every scan
//!   sees all of it, else the middle vertebra every scan sees whole, else
//!   the largest such bone, else the whole image);
//! * `--whole-scan` - fit and draw the scans as they are; by default each
//!   state is its patient only, outside its EXTERNAL structure set to air
//!   (the couch, the chair), when it has one;
//! * `--bodies bones|none|A,B,C` - the rigid bodies (default `bones`);
//! * `--mode diffeomorphic|linear`;
//! * `--lattice MM` (6), `--analysis MM` (2), `--reach MM` (40);
//! * `--residual` - add the B-spline residual layer; `--residual-grid MM`
//!   (its control lattice), `--residual-reg X` (its bending penalty),
//!   `--residual-metric msd|mi` override the defaults
//!   (`workflow::posture::default_residual`);
//! * `--residual-fit bspline|velocity` - how the residual is fitted
//!   (`posture::residual`: the velocity directly, by the image and the
//!   organs, held back only where it would fold); `--velocity-iterations
//!   N`, `--image-weight X`, `--organ-weight X`, `--outline-weight X`,
//!   `--fluid STEPS`, `--diffusion STEPS`, `--sliding` tune it (any of them
//!   picks the velocity), `--follow A,B` names structures that follow and
//!   do not drive;
//! * `--cut-faces on|off` - the body fits leave out the faces a field of
//!   view cuts; `--rib-hinges on|off` - a rib that cannot be fitted on its
//!   own hangs on its vertebra;
//! * `--score` - one line for sweeps: the smallest Jacobian, the folded
//!   share, the inverse consistency (95th percentile), the bones', organs'
//!   and viscera's check Dice, and the first image carried to the end
//!   against the end scan (MAE, all and soft tissue, beside no motion);
//! * `--posture P1,P2,...` - a posture parameter per state;
//! * `--joint NAME:FIRST:SECOND` - a joint to report (repeatable);
//! * `--out DIR` - write `tables.csv`, `model.rdsposture`, the deformation
//!   as `posture_reg.dcm`, and with `--frames N` (default 0) N key frames
//!   as PNGs of the three planes through the centre (`frames/`);
//! * `--show forward|backward|crossfade|difference|jacobian` - what the key
//!   frames and the GIF show;
//! * `--gif FILE` - the path as an animated GIF (`posture::film`, on the
//!   CPU): `--gif-view all|axial|sagittal|coronal|3d` (default `all`: the
//!   three planes through the centre side by side and the 3D scene of the
//!   first state's structures under them, its camera as a fresh 3D pane
//!   has it), `--gif-width PX` (800), `--gif-frames N` (21), `--fps F`
//!   (6), `--bounce` (there and back), `--wash` (the Jacobian wash),
//!   `--gif-field arrows|grid` (the displacement over the planes, as the
//!   window's overlay) with `--arrow-spacing MM` (12) and `--arrow-scale X`
//!   (3); the structures of the first state outlined;
//! * `--export T` - the image and structures at time `T` as DICOM
//!   (`frame_T/`);
//! * `--carry SPEC` - another image of the first state's position (an MR:
//!   a folder or `DIR::FILE` like a state) carried along the path instead
//!   of the first state's own: the key frames and the GIF show it (with
//!   `--show forward`, the default), in its own window;
//!   `--carry-align rigid|scanner` (default `rigid`: mutual information)
//!   lays it onto the first state. `--carry-export DIR` writes it at the
//!   last state as DICOM of its own modality (an MR stays an MR) into the
//!   last state's study and frame, on its own grid turned with the anchor
//!   (`workflow::posture::carry_to_state`), with PNGs of its central
//!   planes; `--carry-into SPEC` names another series of the same
//!   geometry as the last state's (the scan the cohort copy was made from)
//!   whose patient, study and frame it is written into instead;
//!   `--soft-tissue NAMES|default` lays the carried image's own contours
//!   of these structures (`default`: bladder, rectum, prostate; any
//!   spelling, `urinary_bladder` is `Bladder`) onto the last scan's after
//!   the bones, by a registration by structures with a B-spline stage
//!   (`workflow::posture_mr::refine_soft_tissue`), before it is written:
//!   the carried image's structure set comes with it (`--carry DIR::RS`);
//! * `--wepl GANTRY[,COUCH]` - the WEPL to each structure's centroid along
//!   a beam at these IEC 61217 angles (degrees, in the first state's
//!   patient position): first, last and its change;
//! * `--no-smooth` - a chain without curves through its states (a constant
//!   turn per pair);
//! * `--folds` - where the path at its end folds or nearly folds (Jacobian
//!   under 0.1 on the lattice): each such node with the two bodies nearest
//!   it, grouped;
//! * `--bench-slices N` - N live steps of the three central planes, on the
//!   CPU and (with a GPU) on the GPU: the time per step and how far the two
//!   answers are apart.
//!
//! A cohort (`posture::template`):
//!
//! * with `--out` and two states, `sample.json` is written beside the
//!   model: what a posture template keeps of it, labelled `--label TEXT`
//!   (a pseudonymised name; nothing is read from the files);
//! * `--make-template OUT FILE...` - the samples (or templates) given as
//!   the positional arguments into one template, its summary and its
//!   leave-one-out printed; nothing is built; `--from NAME --to NAME` name
//!   its two postures (`supine`, `upright`: the predicted state is called
//!   `upright (predicted)`);
//! * `--loo TEMPLATE` - the summary and the leave-one-out of a template:
//!   each patient's bones predicted from the others' joints against its own
//!   fitted motions, and its organs with the others' offsets, and its root's
//!   orientation in the second scanner; `--frames` with no number after
//!   it reads the relations in the bones' anatomical frames instead of the
//!   first state's patient axes (to compare; `--frames N`, a whole number,
//!   is always the count of key frames above), `--scale KEY=VALUE` scales them by a
//!   posture parameter (`hip_flexion_l=60`, `posture=45`);
//! * `--template FILE` with one state - the second state predicted from the
//!   template instead of fitted to a scan (`workflow::posture::predict`);
//!   `--no-organs` leaves the organs' offsets out. The scan's structures
//!   are read as the template's names first
//!   (`workflow::posture_mr::predict_named`: `hip_left` is `Bone_Pelvic_L`,
//!   `vertebrae_L5` is `VB_L5`), so the state can be an MR with the bones
//!   TotalSegmentator MR (`total_mr` and `vertebrae_mr`) found on it, or
//!   `MR_DIR::RS` with the structure set TotalSegmentator made on its
//!   synthetic CT (same grid and frame); the image predicted is then the
//!   MR's own. The tables, `--gif`,
//!   `--frames` and `--export 1` (the predicted image as DICOM) work as for
//!   a pair. `--leave-out LABEL` drops that patient's sample first;
//!   `--scanner-frame` lays the predicted state in the second scanner (the
//!   root turned as the cohort's stands there), `--scale KEY=VALUE` scales
//!   the template by a posture parameter, `--frames` as above (these
//!   three read the scan's names as they are);
//! * `--template FILE` with two states - the second predicted from the
//!   first and checked against the real second scan, laid on the first by
//!   the root bone (`workflow::posture::check_prediction`): per structure
//!   the Dice and centroid error of the prediction beside no motion at all,
//!   and the image (MAE, ME, RMSE by HU class, SSIM) the same way; `--out`
//!   adds `check.csv`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use rust_dicom_station::gen_test_data::{self, ArticulatedParams};
use rust_dicom_station::loader::LoadedStudy;
use rust_dicom_station::mesh3d;
use rust_dicom_station::posture::{apply, file, film, template, Anchor, Mode};
use rust_dicom_station::progress::Progress;
use rust_dicom_station::registration::dvf::{self, FieldStyle};
use rust_dicom_station::simulate::{generate_transformed_study, SimParams};
use rust_dicom_station::volume::{ViewPlane, Volume};
use rust_dicom_station::workflow::posture::{self as wp, Bodies, PostureRequest, StateInput};
use rust_dicom_station::workflow::posture_mr as wp_mr;

/// Live steps of the three central planes, timed on the CPU and on the
/// GPU, and the largest difference between the two.
fn bench_slices(
    model: &rust_dicom_station::posture::PostureModel,
    studies: &[LoadedStudy],
    n: usize,
) -> Result<()> {
    use rust_dicom_station::posture::gpu::{render_planes_with, GpuSlicer};
    let images: Vec<Arc<Volume>> = studies.iter().map(|s| s.volume.clone()).collect();
    let g = &model.grid;
    let planes: Vec<apply::Plane> = (0..3)
        .map(|axis| apply::Plane {
            axis,
            index: g.dims[axis] / 2,
        })
        .collect();
    let slicer = match rust_dicom_station::nn::device::DevicePref::Auto.resolve()? {
        Some(ctx) => match GpuSlicer::new(&ctx, &images) {
            Ok(s) => {
                println!("slicer: {}", s.describe());
                Some(s)
            }
            Err(e) => {
                println!("no GPU slicer: {e:#}");
                None
            }
        },
        None => {
            println!("no GPU: the CPU only");
            None
        }
    };
    let mut worst: f32 = 0.0;
    let (mut t_frame, mut t_cpu, mut t_gpu) = (0.0, 0.0, 0.0);
    for k in 0..n {
        let t = model.span() * (k as f64 + 0.5) / n as f64;
        let a = std::time::Instant::now();
        let frame = model.frame(t);
        t_frame += a.elapsed().as_secs_f64();
        let a = std::time::Instant::now();
        let (cpu, _, _) = render_planes_with(
            None,
            model,
            &images,
            &frame,
            apply::Show::CrossFade,
            g,
            &planes,
        )?;
        t_cpu += a.elapsed().as_secs_f64();
        if let Some(s) = &slicer {
            let a = std::time::Instant::now();
            let gpu = s.render_planes(model, &frame, apply::Show::CrossFade, g, &planes)?;
            t_gpu += a.elapsed().as_secs_f64();
            for (x, y) in cpu.iter().zip(&gpu) {
                for (p, q) in x.iter().zip(y) {
                    worst = worst.max((p - q).abs());
                }
            }
        }
    }
    let ms = |s: f64| 1000.0 * s / n as f64;
    println!(
        "per step: the path {:.1} ms, three planes on the CPU {:.1} ms{}",
        ms(t_frame),
        ms(t_cpu),
        if slicer.is_some() {
            format!(
                ", on the GPU {:.1} ms; largest difference {worst:.3}",
                ms(t_gpu)
            )
        } else {
            String::new()
        }
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    const VALUED: [&str; 49] = [
        "--fluid",
        "--diffusion",
        "--scale",
        "--residual-fit",
        "--velocity-iterations",
        "--image-weight",
        "--organ-weight",
        "--outline-weight",
        "--follow",
        "--cut-faces",
        "--rib-hinges",
        "--label",
        "--from",
        "--to",
        "--leave-out",
        "--carry-export",
        "--carry-into",
        "--make-template",
        "--loo",
        "--template",
        "--residual-grid",
        "--residual-reg",
        "--residual-metric",
        "--carry",
        "--carry-align",
        "--soft-tissue",
        "--wepl",
        "--gif",
        "--gif-view",
        "--gif-field",
        "--arrow-spacing",
        "--arrow-scale",
        "--gif-width",
        "--gif-frames",
        "--fps",
        "--bench-slices",
        "--anchor",
        "--bodies",
        "--mode",
        "--lattice",
        "--analysis",
        "--reach",
        "--posture",
        "--joint",
        "--out",
        "--show",
        "--export",
        "--angle",
        "--simulate",
    ];
    let opt = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let opts_all = |name: &str| -> Vec<String> {
        args.iter()
            .enumerate()
            .filter(|(_, a)| *a == name)
            .filter_map(|(i, _)| args.get(i + 1).cloned())
            .collect()
    };
    let has = |name: &str| args.iter().any(|a| a == name);
    let num = |name: &str, d: f64| -> Result<f64> {
        opt(name)
            .map(|v| v.parse::<f64>().map_err(|e| anyhow!("{name} {v}: {e}")))
            .transpose()
            .map(|v| v.unwrap_or(d))
    };
    // `--frames` is two options told apart by what follows it: a whole
    // number is the count of key frames to write (`--frames 5`), anything
    // else (a folder, another option, nothing) leaves it a switch, the
    // bones' anatomical frames of a template. Taking the next word as its
    // value either way swallowed the first sample of a `--make-template`.
    let key_frames: Option<usize> = opt("--frames").and_then(|v| v.parse::<usize>().ok());
    let bone_frames = has("--frames") && key_frames.is_none();
    let mut folders = Vec::new();
    let mut k = 0;
    while k < args.len() {
        if VALUED.contains(&args[k].as_str()) {
            k += 2;
            continue;
        }
        if args[k] == "--frames" {
            k += if key_frames.is_some() { 2 } else { 1 };
            continue;
        }
        if !args[k].starts_with("--") {
            folders.push(PathBuf::from(&args[k]));
        }
        k += 1;
    }

    let scale = opt("--scale")
        .map(|v| -> Result<(String, f64)> {
            let (k, x) = v
                .split_once('=')
                .ok_or_else(|| anyhow!("--scale KEY=VALUE (got {v})"))?;
            Ok((k.trim().to_string(), x.trim().parse::<f64>()?))
        })
        .transpose()?;
    let stats = template::StatsOptions {
        frames: bone_frames,
        scale: scale.clone(),
    };
    // ---- a cohort: templates from samples, and their leave-one-out ----
    if let Some(out) = opt("--make-template") {
        let mut samples = Vec::new();
        for f in &folders {
            samples.extend(template::read_samples(f)?);
        }
        if samples.is_empty() {
            bail!("--make-template OUT SAMPLE...: no sample given");
        }
        let t = template::Template::new(samples).with_postures(
            &opt("--from").unwrap_or_default(),
            &opt("--to").unwrap_or_default(),
        );
        t.write(Path::new(&out))?;
        println!("template of {} patients written to {out}", t.samples.len());
        print_template(&t, &stats);
        return Ok(());
    }
    if let Some(f) = opt("--loo") {
        print_template(&template::Template::read(Path::new(&f))?, &stats);
        return Ok(());
    }
    let mut tmpl = opt("--template")
        .map(|f| template::Template::read(Path::new(&f)))
        .transpose()?;
    if let (Some(t), Some(l)) = (&tmpl, opt("--leave-out")) {
        let kept = t
            .without(&l)
            .ok_or_else(|| anyhow!("--leave-out {l}: no sample of the template has that label"))?;
        eprintln!(
            "left out {l}: {} of {} patients",
            kept.samples.len(),
            t.samples.len()
        );
        tmpl = Some(kept);
    }

    // ---- the states ----
    let phantom = has("--phantom");
    let truth = ArticulatedParams {
        angle_deg: num("--angle", 40.0)?,
        ..ArticulatedParams::default()
    };
    let studies: Vec<LoadedStudy> = if phantom {
        gen_test_data::articulated_pair(&truth).to_vec()
    } else if let Some(sim) = opt("--simulate") {
        let v: Vec<f64> = sim
            .split(',')
            .map(|x| x.trim().parse::<f64>())
            .collect::<std::result::Result<_, _>>()
            .map_err(|e| anyhow!("--simulate {sim}: {e}"))?;
        if v.len() != 6 {
            bail!("--simulate takes tx,ty,tz,rx,ry,rz");
        }
        let first = folders.first().context("--simulate needs a CT folder")?;
        let a = load(first)?;
        let params = SimParams {
            translation: [v[0], v[1], v[2]],
            rotation_deg: [v[3], v[4], v[5]],
            ..SimParams::default()
        };
        let b = generate_transformed_study(&a, &params, &Progress::default());
        eprintln!("simulated: {}", params.describe());
        vec![a, b]
    } else {
        if folders.len() < 2 && !(tmpl.is_some() && folders.len() == 1)
            || tmpl.is_some() && folders.len() > 2
        {
            bail!(
                "usage: posture_cli <STATE_A> <STATE_B> [...] | --phantom | <CT> --simulate tx,ty,tz,rx,ry,rz"
            );
        }
        folders.iter().map(|f| load(f)).collect::<Result<_>>()?
    };
    let postures: Vec<Option<f64>> = match opt("--posture") {
        Some(s) => s.split(',').map(|x| x.trim().parse::<f64>().ok()).collect(),
        None => Vec::new(),
    };
    let states: Vec<StateInput> = studies
        .iter()
        .enumerate()
        .map(|(i, s)| StateInput {
            label: ((b'A' + i as u8) as char).to_string(),
            study: s,
            structure_set: None,
            posture: postures.get(i).copied().flatten(),
        })
        .collect();

    // ---- the request ----
    let anchor = match opt("--anchor") {
        Some(a) => Anchor::parse(&a),
        None if phantom => Anchor::Structure("BONE_UPPER".into()),
        None if opt("--simulate").is_some() => Anchor::Scanner,
        None => Anchor::Auto,
    };
    let bodies = match opt("--bodies").as_deref() {
        None | Some("bones") => Bodies::Bones,
        Some("none") => Bodies::None,
        Some(list) => Bodies::Named(list.split(',').map(|s| s.trim().to_string()).collect()),
    };
    let mode = match opt("--mode") {
        Some(m) => {
            Mode::from_key(&m).ok_or_else(|| anyhow!("--mode {m}: diffeomorphic or linear"))?
        }
        None => Mode::Diffeomorphic,
    };
    let joints = opts_all("--joint")
        .iter()
        .map(|j| {
            let p: Vec<&str> = j.split(':').collect();
            match p.as_slice() {
                [n, a, b] => Ok((n.to_string(), a.to_string(), b.to_string())),
                _ => Err(anyhow!("--joint {j}: NAME:FIRST:SECOND")),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let req = PostureRequest {
        anchor,
        bodies,
        mode,
        lattice_mm: num("--lattice", 6.0)?,
        analysis_mm: num("--analysis", if phantom { 3.0 } else { 2.0 })?,
        reach_mm: num("--reach", 40.0)?,
        residual: if has("--residual") {
            let mut r = wp::default_residual();
            r.grid_spacing_mm = num("--residual-grid", r.grid_spacing_mm)?;
            r.regularization = num("--residual-reg", r.regularization)?;
            r.metric = match opt("--residual-metric").as_deref() {
                None => r.metric,
                Some("msd") => rust_dicom_station::registration::Metric::MeanSquares,
                Some("mi") => rust_dicom_station::registration::Metric::MutualInformation,
                Some(m) => bail!("--residual-metric {m}: msd or mi"),
            };
            Some(r)
        } else {
            None
        },
        joints,
        wepl: match opt("--wepl") {
            Some(w) => {
                let v: Vec<f64> = w
                    .split(',')
                    .map(|x| x.trim().parse::<f64>())
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|e| anyhow!("--wepl {w}: {e}"))?;
                Some(wp::WeplBeam {
                    gantry_deg: v.first().copied().unwrap_or(0.0),
                    couch_deg: v.get(1).copied().unwrap_or(0.0),
                    hlut: None,
                })
            }
            None => None,
        },
        smooth_chain: !has("--no-smooth"),
        patient_only: !has("--whole-scan"),
        sample: opt("--out").is_some() && studies.len() == 2,
        ..PostureRequest::default()
    };
    let req = fit_options(req, &opt, &has)?;

    // ---- the build, with its progress on standard error ----
    let p = Arc::new(Progress::default());
    let watch = {
        let p = p.clone();
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let d2 = done.clone();
        let h = std::thread::spawn(move || {
            let mut last = String::new();
            while !d2.load(std::sync::atomic::Ordering::Relaxed) {
                let m = p.get();
                if m != last {
                    eprintln!("[{:5.1}%] {m}", p.frac() * 100.0);
                    last = m;
                }
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
        });
        (done, h)
    };
    let t0 = std::time::Instant::now();
    let built = match &tmpl {
        // One scan, its structures named its own way (an MR's from
        // TotalSegmentator MR or from TotalSegmentator on its synthetic CT):
        // read as the template's names first.
        Some(t) if has("--scanner-frame") || scale.is_some() || bone_frames => {
            let opts = wp::PredictOptions {
                organs: !has("--no-organs"),
                frames: bone_frames,
                scale: scale.clone(),
                scanner_frame: has("--scanner-frame"),
            };
            wp::predict_with(&states[0], t, &req, &opts, &p)
        }
        Some(t) if states.len() == 1 => {
            wp_mr::predict_named(&states[0], t, &req, !has("--no-organs"), &p).map(|(o, names)| {
                if !names.renames.is_empty() {
                    println!("read as the template's: {}", names.line());
                }
                o
            })
        }
        Some(t) => wp::predict(&states[0], t, &req, !has("--no-organs"), &p),
        None => wp::build(&states, &req, &p),
    };
    watch.0.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = watch.1.join();
    let o = built?;
    eprintln!("built in {:.1} s", t0.elapsed().as_secs_f64());
    for w in &o.warnings {
        eprintln!("warning: {w}");
    }

    // ---- what it found ----
    let t = &o.tables;
    println!("mode {}, anchor {}", t.model.mode.label(), t.model.anchor);
    println!(
        "{:<20} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7}",
        "body", "angle", "axis RL", "axis AP", "axis SI", "fit mm", "stretch", "p95"
    );
    for b in &t.bodies {
        println!(
            "{:<20} {:>8.2}d {:>8.3} {:>8.3} {:>8.3} {:>8.2} {:>8.4} {:>7.4}{}",
            b.name,
            b.screw.angle_deg,
            b.screw.axis.x,
            b.screw.axis.y,
            b.screw.axis.z,
            b.fit_mean_mm,
            b.max_stretch,
            b.stretch_p95,
            if b.seeded {
                " (principal-axes start)"
            } else {
                ""
            }
        );
    }
    for j in &t.joints {
        let e = j.at.last().copied().unwrap_or_default();
        print!(
            "joint {}: RL {:.2}  AP {:.2}  SI {:.2} deg",
            j.name, e[0], e[1], e[2]
        );
        match j.at_anatomical.last() {
            Some(a) => println!(
                "; in {}'s frame x {:.2}  y {:.2}  z {:.2}",
                j.first, a[0], a[1], a[2]
            ),
            None => println!(),
        }
    }
    if let Some(a) = &t.anatomy {
        println!("anatomy (deg, each state in its own scanner's axes; path at the end):");
        for r in &a.rows {
            let cells: Vec<String> = r
                .per_state
                .iter()
                .map(|v| v.map_or("-".into(), |x| format!("{x:7.1}")))
                .collect();
            println!(
                "  {:<26} {}   change {}   path {}",
                r.param.label(),
                cells.join(" "),
                r.whole_change().map_or("-".into(), |x| format!("{x:+.1}")),
                r.at.last()
                    .filter(|x| x.is_finite())
                    .map_or("-".into(), |x| format!("{x:.1}"))
            );
        }
    }
    println!(
        "{:<20} {:>10} {:>10} {:>9} {:>9}",
        "structure", "dV cm3", "shift mm", "Dice", "HD95 mm"
    );
    for s in &t.structures {
        let (dv, _) = s.volume_change();
        println!(
            "{:<20} {:>10.2} {:>10.2} {:>9.3} {:>9.2}",
            s.name,
            dv,
            s.contoured_shift().map_or(f64::NAN, |v| v.length()),
            s.check.map_or(f64::NAN, |c| c.dice),
            s.check.map_or(f64::NAN, |c| c.hd95_mm)
        );
    }
    if let Some(beam) = &t.model.beam {
        println!("WEPL along the beam at {beam}:");
        for s in &t.structures {
            println!(
                "  {:<20} {:>8.1} -> {:>8.1} mm ({:+.1})",
                s.name,
                s.wepl_mm.first().copied().unwrap_or(f64::NAN),
                s.wepl_mm.last().copied().unwrap_or(f64::NAN),
                s.wepl_change(s.wepl_mm.len().saturating_sub(1))
                    .unwrap_or(f64::NAN)
            );
        }
    }
    let m = &t.model;
    println!(
        "Jacobian min {:.3}, folded {:.4}; inverse consistency at the end: max {:.3} mm, p95 {:.3} mm",
        m.jacobian_min, m.folded_fraction, m.inverse_mm[1][0], m.inverse_mm[1][1]
    );
    println!(
        "check Dice: bones {}, organs {}",
        m.check_used_dice.map_or("-".into(), |d| format!("{d:.3}")),
        m.check_unused_dice
            .map_or("-".into(), |d| format!("{d:.3}"))
    );
    let v = t.verdict();
    println!("verdict: {}", v.level.label());
    for (level, line) in &v.lines {
        println!("  [{}] {line}", level.label());
    }
    for line in &o.model.provenance {
        println!("provenance: {line}");
    }
    if has("--folds") {
        print_folds(&o);
    }
    if has("--score") {
        print_score(&o);
    }
    // ---- a prediction against the scan it stands for ----
    let checked = match (&tmpl, states.len()) {
        (Some(_), 2) => {
            let c = wp::check_prediction(&o, &states[0], &states[1], &req, &Progress::default())?;
            print_check(&c);
            Some(c)
        }
        _ => None,
    };
    if let Some(n) = opt("--bench-slices") {
        let n: usize = n.parse().map_err(|e| anyhow!("--bench-slices {n}: {e}"))?;
        bench_slices(&o.model, &studies, n.max(1))?;
    }
    if phantom {
        let w = truth.organ_cm3();
        println!(
            "truth: hinge {:.1} deg about RL; organ {:.2} -> {:.2} cm3 ({:+.2})",
            truth.angle_deg,
            w[0],
            w[1],
            w[1] - w[0]
        );
    }

    // ---- the images the model draws: each state's patient, or the
    // carried image in place of the first ----
    let show = match opt("--show") {
        Some(s) => apply::Show::from_key(&s).ok_or_else(|| anyhow!("--show {s}"))?,
        None => apply::Show::StartForward,
    };
    let mut images: Vec<Arc<Volume>> = o.images.clone();
    let mut window = show.window().unwrap_or(studies[0].default_window);
    let carried = match opt("--carry") {
        Some(spec) => {
            let other = wp::load_state(&spec, &Progress::default())?;
            let align = match opt("--carry-align").as_deref() {
                None | Some("rigid") => wp::CarryAlign::Rigid,
                Some("scanner") => wp::CarryAlign::Scanner,
                Some(a) => bail!("--carry-align {a}: rigid or scanner"),
            };
            let (to_other, line) = wp::carry_alignment(
                &studies[0].volume,
                &other.volume,
                &align,
                req.analysis_mm,
                &Progress::default(),
            )?;
            println!("carried image: {line}");
            let mut v = apply::resample(&other.volume, &studies[0].volume.grid(), |x| {
                to_other.map(x)
            });
            v.frame_of_reference_uid = studies[0].volume.frame_of_reference_uid.clone();
            images[0] = Arc::new(v);
            if show.window().is_none() {
                window = other.default_window;
            }
            Some((other, to_other))
        }
        None => None,
    };
    if let Some(gif) = opt("--gif") {
        let mut fp = film::FilmParams::centred(&o.model.grid, show, window);
        fp.views = match opt("--gif-view") {
            None => film::FilmViews::All,
            Some(v) => film::FilmViews::from_key(&v)
                .ok_or_else(|| anyhow!("--gif-view {v}: all, axial, sagittal, coronal or 3d"))?,
        };
        fp.field = match opt("--gif-field").as_deref() {
            None => None,
            Some(s) => Some(film::FieldOverlay {
                style: match s {
                    "arrows" => FieldStyle::Arrows,
                    "grid" => FieldStyle::Grid,
                    _ => bail!("--gif-field {s}: arrows or grid"),
                },
                spacing_mm: num("--arrow-spacing", dvf::DEFAULT_ARROW_SPACING_MM)?,
                scale: num("--arrow-scale", 3.0)? as f32,
                colored: true,
            }),
        };
        // The 3D scene: the first state's structures, meshed.
        let scene = studies[0]
            .structure_sets
            .first()
            .filter(|_| fp.views.wants_scene())
            .map(|ss| {
                film::FilmScene::new(Arc::new(mesh3d::build_meshes(ss, &Progress::default())))
            });
        fp.width = num("--gif-width", 800.0)? as usize;
        fp.frames = num("--gif-frames", 21.0)? as usize;
        fp.fps = num("--fps", 6.0)? as f32;
        fp.bounce = has("--bounce");
        fp.wash = has("--wash");
        let t0 = std::time::Instant::now();
        let s = film::write_gif(
            Path::new(&gif),
            &o.model,
            &images,
            None,
            studies[0].structure_sets.first(),
            scene.as_ref(),
            &fp,
            &Progress::default(),
        )?;
        println!(
            "GIF: {} frames, {} x {} px, {} KB in {:.1} s{}: {gif}",
            s.frames,
            s.width,
            s.height,
            s.bytes.div_ceil(1024),
            t0.elapsed().as_secs_f64(),
            if s.scene { ", with the 3D scene" } else { "" }
        );
    }

    // ---- what it writes ----
    if let Some(out) = opt("--out") {
        let out = PathBuf::from(out);
        std::fs::create_dir_all(&out).with_context(|| format!("create {}", out.display()))?;
        std::fs::write(
            out.join("tables.csv"),
            rust_dicom_station::motion::csv_file_bytes(&t.csv()),
        )?;
        file::write(
            &out.join(format!("model.{}", file::EXTENSION)),
            &o.model,
            &o.occupancy,
        )?;
        if let Some(s) = &o.sample {
            let mut s = s.clone();
            s.label = opt("--label").unwrap_or_default();
            s.write(&out.join(template::SAMPLE_FILE))?;
            println!(
                "sample: {} bones, {} joints, {} organs",
                s.bodies.len(),
                s.joints.len(),
                s.organs.len()
            );
        }
        // A prediction stays in the first scan's frame.
        let last = if tmpl.is_some() {
            &studies[0]
        } else {
            studies.last().unwrap()
        };
        wp::export_registration(
            &o.model,
            &studies[0],
            &last.volume.frame_of_reference_uid,
            &out.join("posture_reg.dcm"),
        )?;
        if let Some(c) = &checked {
            std::fs::write(out.join("check.csv"), check_csv(c))?;
        }
        let frames = key_frames.unwrap_or(0);
        if frames > 0 {
            let dir = out.join("frames");
            std::fs::create_dir_all(&dir)?;
            let kf = apply::key_frames(
                &o.model,
                &images,
                frames,
                show,
                &o.model.grid,
                &apply::Extras::default(),
                &Progress::default(),
            )?;
            for (i, f) in kf.iter().enumerate() {
                for (plane, tag) in [
                    (ViewPlane::Axial, "axial"),
                    (ViewPlane::Sagittal, "sagittal"),
                    (ViewPlane::Coronal, "coronal"),
                ] {
                    png(
                        &f.volume,
                        plane,
                        window,
                        &dir.join(format!("frame_{i:03}_{tag}.png")),
                    )?;
                }
            }
            println!("{} key frames in {}", kf.len(), dir.display());
        }
        if let Some(at) = opt("--export").filter(|_| {
            if carried.is_some() {
                println!("--export: the carried image is written by --carry-export");
            }
            carried.is_none()
        }) {
            let at: f64 = at.parse().map_err(|e| anyhow!("--export {at}: {e}"))?;
            let dir = out.join(format!("frame_{at:.2}"));
            let e = wp::export_frame(
                &o.model,
                &images,
                &studies[0],
                None,
                at,
                show,
                &dir,
                &Progress::default(),
            )?;
            println!(
                "t = {at:.2}: {} images, {} structure set(s) in {}",
                e.image_files.len(),
                e.structure_files.len(),
                dir.display()
            );
        }
        println!("written to {}", out.display());
    }

    // ---- the carried image at the last state, as DICOM ----
    if let (Some((other, to_other)), Some(dir)) = (&carried, opt("--carry-export")) {
        let dir = PathBuf::from(dir);
        let k = o.model.states.len() - 1;
        // The study it goes into: the last scan's (a prediction's: the
        // first's, whose frame it stays in), or one of the same geometry.
        let own = if tmpl.is_some() {
            &studies[0]
        } else {
            &studies[k]
        };
        let into = opt("--carry-into")
            .map(|f| load(Path::new(&f)))
            .transpose()?;
        let target = match &into {
            Some(t) => {
                let (a, b) = (t.volume.grid(), own.volume.grid());
                let same = a.dims == b.dims
                    && (a.origin - b.origin).length() < 0.05
                    && (0..3).all(|i| (a.spacing[i] - b.spacing[i]).abs() < 1e-3)
                    && (a.row_dir - b.row_dir).length() < 1e-4
                    && (a.col_dir - b.col_dir).length() < 1e-4;
                if !same {
                    bail!("--carry-into: its series does not have the last state's geometry");
                }
                t
            }
            None => own,
        };
        let label = &o.model.states[k].label;
        // After the bones, the carried image's soft tissue onto the last
        // scan's contours of it.
        let soft = match opt("--soft-tissue") {
            Some(_) if wp::is_predicted(&o.model) => {
                println!("--soft-tissue: a predicted state has no contours to lay it onto");
                None
            }
            Some(list) => {
                let mut st = wp_mr::SoftTissue::default();
                if list != "default" {
                    st.structures = list.split(',').map(|s| s.trim().to_string()).collect();
                }
                let fit = wp_mr::refine_soft_tissue(
                    &o.model,
                    other,
                    None,
                    to_other,
                    k,
                    own,
                    None,
                    &st,
                    &Progress::default(),
                )?;
                println!("{}", fit.line());
                if !fit.missing.is_empty() {
                    println!("  not contoured on both: {}", fit.missing.join(", "));
                }
                Some(fit.transform)
            }
            None => None,
        };
        let vol = wp::carry_to_state_through(
            &o.model,
            &other.volume,
            to_other,
            k,
            &target.volume.frame_of_reference_uid,
            soft.as_deref(),
        )?;
        let modality = other
            .series
            .get(other.active_series)
            .map(|s| s.modality.clone())
            .unwrap_or_default();
        let caveat = if wp::is_predicted(&o.model) {
            wp::PREDICTION_CAVEAT
        } else {
            wp::CAVEAT
        };
        let e = wp::export_carried(
            &vol,
            target,
            other,
            &format!("Posture model: {modality} at {label}"),
            &format!(
                "{modality} of the first position carried along the posture model to {label}; {}",
                caveat
            ),
            &dir,
            &Progress::default(),
        )?;
        for (plane, tag) in [
            (ViewPlane::Axial, "axial"),
            (ViewPlane::Sagittal, "sagittal"),
            (ViewPlane::Coronal, "coronal"),
        ] {
            png(
                &vol,
                plane,
                other.default_window,
                &dir.join(format!("{tag}.png")),
            )?;
        }
        println!(
            "carried {modality} at {label}: {} images ({}x{}x{} at {:.2}x{:.2}x{:.2} mm) in {}",
            e.image_files.len(),
            vol.dims[0],
            vol.dims[1],
            vol.dims[2],
            vol.spacing[0],
            vol.spacing[1],
            vol.spacing[2],
            dir.display()
        );
    }
    Ok(())
}

/// A prediction against its scan: per structure and for the image, the
/// prediction beside no motion at all.
fn print_check(c: &wp::PredictionCheck) {
    println!();
    println!(
        "check against the real scan, laid by {} (fit {}):",
        c.root,
        c.root_fit_mm
            .map_or("-".into(), |v| format!("{v:.2} mm rms"))
    );
    println!(
        "{:<26} {:>6} {:>9} {:>9} {:>11} {:>11}",
        "structure", "body", "Dice", "still", "centroid", "still"
    );
    for (r, still) in c.tables.structures.iter().zip(&c.still) {
        let (Some(a), Some(b)) = (r.check, still) else {
            continue;
        };
        println!(
            "{:<26} {:>6} {:>9.3} {:>9.3} {:>9.1}mm {:>9.1}mm{}",
            r.name,
            if r.used { "yes" } else { "" },
            a.dice,
            b.dice,
            a.centroid_mm,
            b.centroid_mm,
            if r.is_cut() { "  (cut)" } else { "" }
        );
    }
    for (g, name) in c
        .groups()
        .iter()
        .zip(["bones (the bodies)", "the other structures, not cut"])
    {
        if g.structures == 0 {
            continue;
        }
        println!(
            "  {name}: {} - Dice {:.3} (still {:.3}), centroid {:.1} mm (still {:.1} mm)",
            g.structures, g.dice, g.dice_still, g.centroid_mm, g.centroid_still_mm
        );
    }
    let line = |what: &str, e: &Option<rust_dicom_station::sct::eval::EvalResult>| {
        if let Some(e) = e {
            let classes: Vec<String> = e
                .classes
                .iter()
                .map(|c| format!("{} {:.0}", c.name, c.m.mae))
                .collect();
            println!(
                "  image {what}: MAE {:.1} HU, ME {:+.1} HU, RMSE {:.1} HU over {} voxels ({}), SSIM {:.3}",
                e.overall.mae,
                e.overall.me,
                e.overall.rmse,
                e.overall.voxels,
                classes.join(", "),
                e.ssim
            );
        }
    };
    line("predicted", &c.image);
    line("still    ", &c.image_still);
}

/// [`print_check`] as CSV: a row per structure, then the images.
fn check_csv(c: &wp::PredictionCheck) -> Vec<u8> {
    let mut out = String::from(
        "structure,body,cut,dice,dice_still,centroid_mm,centroid_still_mm,hd95_mm,hd95_still_mm\n",
    );
    for (r, still) in c.tables.structures.iter().zip(&c.still) {
        let (Some(a), Some(b)) = (r.check, still) else {
            continue;
        };
        out.push_str(&format!(
            "{},{},{},{:.4},{:.4},{:.2},{:.2},{:.2},{:.2}\n",
            r.name.replace(',', " "),
            u8::from(r.used),
            u8::from(r.is_cut()),
            a.dice,
            b.dice,
            a.centroid_mm,
            b.centroid_mm,
            a.hd95_mm,
            b.hd95_mm
        ));
    }
    for (what, e) in [("predicted", &c.image), ("still", &c.image_still)] {
        if let Some(e) = e {
            out.push_str(&format!(
                "image {what},,,mae {:.2},me {:.2},rmse {:.2},ssim {:.4},,\n",
                e.overall.mae, e.overall.me, e.overall.rmse, e.ssim
            ));
        }
    }
    rust_dicom_station::motion::csv_file_bytes(&out)
}

/// Where the path's end folds or nearly folds, by the two bodies nearest.
fn print_folds(o: &wp::PostureOutcome) {
    let m = &o.model;
    let lat = &m.lattice;
    let end = m.frame(m.span()).forward;
    let jac = end.jacobians();
    let names = m.body_names();
    let occ = o.occupancy.first().cloned().unwrap_or_default();
    let nodes: Vec<Vec<rust_dicom_station::geometry::Vec3>> = occ
        .iter()
        .map(|v| {
            v.iter()
                .enumerate()
                .filter(|(_, &x)| x != 0)
                .map(|(n, _)| lat.node(n))
                .collect()
        })
        .collect();
    let mut groups: std::collections::BTreeMap<String, (usize, f64)> = Default::default();
    let mut total = 0;
    for (n, &j) in jac.iter().enumerate() {
        if j >= 0.1 {
            continue;
        }
        total += 1;
        let p = lat.node(n);
        let mut d: Vec<(f64, &str)> = nodes
            .iter()
            .zip(&names)
            .map(|(v, name)| {
                (
                    v.iter()
                        .map(|q| (*q - p).length())
                        .fold(f64::INFINITY, f64::min),
                    name.as_str(),
                )
            })
            .collect();
        d.sort_by(|a, b| a.0.total_cmp(&b.0));
        let key = match d.as_slice() {
            [a, b, ..] => format!("{} ({:.0} mm) / {} ({:.0} mm)", a.1, a.0, b.1, b.0),
            [a] => format!("{} ({:.0} mm)", a.1, a.0),
            [] => "no body".into(),
        };
        let e = groups.entry(key).or_insert((0, f64::INFINITY));
        e.0 += 1;
        e.1 = e.1.min(j);
    }
    println!("folds: {total} lattice node(s) with a Jacobian under 0.1 at the end");
    let mut v: Vec<_> = groups.into_iter().collect();
    v.sort_by_key(|a| std::cmp::Reverse(a.1 .0));
    for (k, (n, j)) in v.iter().take(15) {
        println!("  {n:>4} node(s), down to {j:.2}: nearest {k}");
    }
}

/// A template's summary and its leave-one-out, as tables.
fn print_template(t: &template::Template, stats: &template::StatsOptions) {
    for l in t.summary() {
        println!("{l}");
    }
    let framed = t
        .edges_with(None, stats)
        .values()
        .filter(|e| e.in_frame)
        .count();
    println!(
        "relations read in the bones' anatomical frames: {framed}{}",
        stats
            .scale
            .as_ref()
            .map(|(k, v)| format!("; scaled to {k} = {v}"))
            .unwrap_or_default()
    );
    let loo = template::leave_one_out_with(t, stats);
    let groups = template::GROUPS;
    println!();
    println!(
        "leave one out: mean error at each bone's seven points, mm (no motion at all in brackets)"
    );
    print!("{:<12} {:<14}", "patient", "root");
    for g in groups {
        print!(" {g:>15}");
    }
    println!(" {:>9}", "unreached");
    for p in &loo {
        print!("{:<12} {:<14}", p.label, p.root);
        for g in groups {
            let v: Vec<&template::LooBody> = p
                .bodies
                .iter()
                .filter(|b| b.group == g && b.error_mm.is_some())
                .collect();
            if v.is_empty() {
                print!(" {:>15}", "-");
                continue;
            }
            let e = v.iter().filter_map(|b| b.error_mm).sum::<f64>() / v.len() as f64;
            let s = v.iter().map(|b| b.still_mm).sum::<f64>() / v.len() as f64;
            print!(" {:>15}", format!("{e:.1} ({s:.1})"));
        }
        println!(
            " {:>9}{}",
            p.bodies.iter().filter(|b| b.error_mm.is_none()).count(),
            match (p.scanner_deg, p.scanner_still_deg) {
                (Some(a), Some(b)) => format!("  root in 2nd scanner {a:.1} deg off ({b:.1})"),
                _ => String::new(),
            }
        );
    }
    println!();
    println!("over every bone of every patient left out: mean / median / 90th percentile, mm");
    for g in template::loo_groups(&loo) {
        let (e, x) = (g.template, g.still);
        println!(
            "  {:<9} {:>4} bones  template {:5.1} / {:5.1} / {:5.1}    no motion {:5.1} / {:5.1} / {:5.1}",
            g.group, g.n, e.mean, e.median, e.p90, x.mean, x.median, x.p90
        );
    }
    let organs = template::loo_organs(&loo);
    if !organs.is_empty() {
        println!();
        println!(
            "organs, centroid from where it was contoured on the second state, mean mm: \
             still / own fitted bones / bones + template offset"
        );
        for o in organs {
            println!(
                "  {:<28} n {:>2}   {:6.1} {:6.1} {:6.1}",
                o.name, o.n, o.still_mm, o.bones_mm, o.template_mm
            );
        }
    }
}

fn load(dir: &Path) -> Result<LoadedStudy> {
    wp::load_state(&dir.to_string_lossy(), &Progress::default())
}

/// The plane through the centre of `vol`, windowed, as an 8-bit PNG.
fn png(vol: &Volume, plane: ViewPlane, window: (f32, f32), path: &Path) -> Result<()> {
    let n = vol.plane_slice_count(plane);
    let [w, h] = vol.plane_dims(plane);
    let mut buf = Vec::new();
    vol.extract_slice(plane, n / 2, &mut buf);
    let (c, wd) = (window.0, window.1.max(1.0));
    let px: Vec<u8> = buf
        .iter()
        .map(|&v| (((v as f32 - (c - wd / 2.0)) / wd).clamp(0.0, 1.0) * 255.0) as u8)
        .collect();
    let img = image::GrayImage::from_raw(w as u32, h as u32, px).context("slice to image")?;
    img.save(path)
        .with_context(|| format!("write {}", path.display()))
}

/// The fit's accuracy options on top of the request: `--residual-fit
/// bspline|velocity`, `--velocity-iterations N`, `--image-weight X`,
/// `--organ-weight X`, `--outline-weight X`, `--fluid STEPS`, `--diffusion
/// STEPS`, `--sliding`, `--follow
/// A,B,...`, `--cut-faces on|off`, `--rib-hinges on|off`.
fn fit_options(
    mut req: PostureRequest,
    opt: &dyn Fn(&str) -> Option<String>,
    has: &dyn Fn(&str) -> bool,
) -> Result<PostureRequest> {
    use rust_dicom_station::posture::fit::ResidualFit;
    use rust_dicom_station::posture::residual::VelocityParams;
    let num = |name: &str| -> Result<Option<f64>> {
        opt(name)
            .map(|v| v.parse::<f64>().map_err(|e| anyhow!("{name} {v}: {e}")))
            .transpose()
    };
    let on_off = |name: &str, d: bool| -> Result<bool> {
        match opt(name).as_deref() {
            None => Ok(d),
            Some("on") => Ok(true),
            Some("off") => Ok(false),
            Some(v) => bail!("{name} {v}: on or off"),
        }
    };
    let base = match &req.residual_fit {
        ResidualFit::Velocity(v) => v.clone(),
        ResidualFit::BSpline => VelocityParams::default(),
    };
    let tuned = [
        "--velocity-iterations",
        "--image-weight",
        "--organ-weight",
        "--outline-weight",
        "--fluid",
        "--diffusion",
    ]
    .iter()
    .any(|n| opt(n).is_some())
        || has("--sliding");
    req.residual_fit = match opt("--residual-fit").as_deref() {
        Some("bspline") => ResidualFit::BSpline,
        Some("velocity") => ResidualFit::Velocity(base),
        Some(v) => bail!("--residual-fit {v}: bspline or velocity"),
        None if tuned => ResidualFit::Velocity(base),
        None => req.residual_fit,
    };
    if let ResidualFit::Velocity(v) = &mut req.residual_fit {
        if let Some(x) = num("--velocity-iterations")? {
            v.iterations = x.max(1.0) as usize;
        }
        if let Some(x) = num("--image-weight")? {
            v.image_weight = x;
        }
        if let Some(x) = num("--organ-weight")? {
            v.organ_weight = x;
        }
        if let Some(x) = num("--outline-weight")? {
            v.outline_weight = x;
        }
        if let Some(x) = num("--fluid")? {
            v.fluid_steps = x;
        }
        if let Some(x) = num("--diffusion")? {
            v.diffusion_steps = x;
        }
        if has("--sliding") {
            v.sliding = true;
        }
    }
    if let Some(list) = opt("--follow") {
        req.follow_only = list.split(',').map(|s| s.trim().to_string()).collect();
    }
    req.cut_faces = on_off("--cut-faces", req.cut_faces)?;
    req.rib_hinges = on_off("--rib-hinges", req.rib_hinges)?;
    Ok(req)
}

/// `--score`: one line of the model's accuracy, for sweeps - the smallest
/// Jacobian, the folded fraction, the inverse consistency at the end (95th
/// percentile), the bones' and the organs' check Dice (organs: not a bone,
/// not the outline, cut by neither scan, 5 cm3 or more), the viscera's
/// (liver, kidneys, spleen), and the first image carried to the end against
/// the end scan in the anchor frame (MAE inside either body where both
/// scans see, all and soft tissue -200 to 200 HU, beside the image not
/// moved at all).
fn print_score(o: &wp::PostureOutcome) {
    use rust_dicom_station::posture::fit::is_bone;
    let t = &o.tables;
    let m = &t.model;
    let outline = |n: &str| {
        matches!(
            n.trim().to_ascii_lowercase().as_str(),
            "body" | "external" | "skin" | "outline"
        )
    };
    let mean = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
    let organs: Vec<(&str, f64)> = t
        .structures
        .iter()
        .filter(|s| {
            !s.used
                && !is_bone(&s.name)
                && !outline(&s.name)
                && !s.cut.iter().any(|&c| c)
                && s.volume_cm3.iter().cloned().fold(f64::INFINITY, f64::min) >= 5.0
        })
        .filter_map(|s| s.check.map(|c| (s.name.as_str(), c.dice)))
        .collect();
    let viscera: Vec<f64> = organs
        .iter()
        .filter(|(n, _)| {
            let n = n.to_ascii_lowercase();
            n.contains("liver") || n.contains("kidney") || n.contains("spleen")
        })
        .map(|x| x.1)
        .collect();
    let all: Vec<f64> = organs.iter().map(|x| x.1).collect();
    let f = |x: Option<f64>| x.map_or("-".to_string(), |d| format!("{d:.3}"));
    // The images in the anchor frame, on the analysis grid.
    let model = &o.model;
    let mut image = String::from("mae - / - (still - / -)");
    if model.states.len() == 2 && o.images.len() == 2 {
        let g = &model.analysis;
        let end = model.frame(model.span());
        let moved = apply::resample(&o.images[0], g, |y| end.to_first.map(y));
        let still = apply::resample(&o.images[0], g, |y| y);
        let to1 = model.to_state[1];
        let real = apply::resample(&o.images[1], g, |y| to1.map(y));
        let im1 = &o.images[1];
        let hu = |v: &Volume, i: usize| v.rescale.value(v.data[i] as f64);
        let [nx, ny, nz] = g.dims;
        let (mut a, mut b, mut sa, mut st, mut n, mut ns) = (0.0, 0.0, 0.0, 0.0, 0usize, 0usize);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let y = g.voxel_to_patient(i as f64, j as f64, k as f64);
                    let c = im1.patient_to_voxel(to1.map(y));
                    if !(0..3).all(|q| c[q] >= -0.5 && c[q] <= im1.dims[q] as f64 - 0.5) {
                        continue;
                    }
                    let x = (k * ny + j) * nx + i;
                    let (r, mv, sv) = (hu(&real, x), hu(&moved, x), hu(&still, x));
                    if r <= -400.0 && mv <= -400.0 && sv <= -400.0 {
                        continue;
                    }
                    a += (mv - r).abs();
                    b += (sv - r).abs();
                    n += 1;
                    if (-200.0..=200.0).contains(&r) {
                        sa += (mv - r).abs();
                        st += (sv - r).abs();
                        ns += 1;
                    }
                }
            }
        }
        let d = |x: f64, c: usize| if c > 0 { x / c as f64 } else { f64::NAN };
        image = format!(
            "mae {:.1} / {:.1} (still {:.1} / {:.1})",
            d(a, n),
            d(sa, ns),
            d(b, n),
            d(st, ns)
        );
    }
    println!(
        "score: jmin {:.3} folded {:.5} inv95 {:.3} bones {} organs {} ({}) viscera {} ({}) {image}",
        m.jacobian_min,
        m.folded_fraction,
        m.inverse_mm[1][1],
        f(m.check_used_dice),
        f(mean(&all)),
        all.len(),
        f(mean(&viscera)),
        viscera.len(),
    );
    for (name, d) in &organs {
        println!("score-organ: {name} {d:.3}");
    }
}
