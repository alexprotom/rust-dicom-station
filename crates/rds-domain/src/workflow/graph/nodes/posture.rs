//! The posture steps: *Posture model* (two or three image series of one
//! patient in different positions as the states of
//! [`crate::workflow::posture::build`], its tables as the step's report),
//! *Predict posture* (one scan moved as a posture template's cohort moved,
//! [`crate::workflow::posture::predict`], optionally checked against the
//! same patient scanned in that posture and written as DICOM) and *Posture
//! sample* (a pair's model kept for a template, `sample.json`; on a batch of
//! pairs, one per case).
//!
//! Each input is an image series of a study the run holds; the state is
//! that series with the structure set drawn on it (else the study's first).
//! The steps change no study: what they make is the report - bodies and
//! their screws, joints, structures with their volume change, shift and
//! model check, and the model's own checks - which *Save report* writes
//! like any other, and the files the last two write into the run folder.
//!
//! An empty anchor is *auto*, as in the posture window, the CLI and the MCP
//! tool (it was *image* before 0.12.15): the sacrum when every scan sees
//! all of it, else the middle vertebra every scan sees whole, else the
//! largest such bone, else the image.

use std::path::PathBuf;

use anyhow::{anyhow, bail, Result};

use super::super::catalog as cat;
use super::super::exec::{Ctx, Done, Report, Table, Value};
use super::super::Node;
use super::{done, image_of, r1, r2};
use crate::loader::LoadedStudy;
use crate::posture::template::{self, Template};
use crate::posture::{apply, measure::Tables, Anchor, Mode};
use crate::progress::Progress;
use crate::workflow::posture::{self as wp, Bodies, PostureOutcome, PostureRequest, StateInput};

/// The request a step's parameters make.
pub(in super::super) fn request(prm: &cat::Posture) -> Result<PostureRequest> {
    let mode = Mode::from_key(&prm.mode)
        .ok_or_else(|| anyhow!("mode must be diffeomorphic or linear (got '{}')", prm.mode))?;
    let names: Vec<String> = prm
        .bodies
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let residual = if prm.residual {
        let metric = cat::residual_metric(&prm.residual_metric).ok_or_else(|| {
            anyhow!(
                "the residual's measure is mi or msd (got '{}')",
                prm.residual_metric
            )
        })?;
        Some(crate::registration::RegParams {
            grid_spacing_mm: prm.residual_grid_mm.clamp(5.0, 200.0),
            regularization: prm.residual_reg.max(0.0),
            metric,
            ..wp::default_residual()
        })
    } else {
        None
    };
    Ok(PostureRequest {
        // Empty is auto, as everywhere else the model is built.
        anchor: Anchor::parse(&prm.anchor),
        bodies: match names.as_slice() {
            [] => Bodies::Bones,
            [one] if one.eq_ignore_ascii_case("none") => Bodies::None,
            _ => Bodies::Named(names),
        },
        mode,
        lattice_mm: prm.lattice_mm.clamp(2.0, 30.0),
        reach_mm: prm.reach_mm.clamp(5.0, 200.0),
        residual,
        wepl: prm.wepl.then_some(wp::WeplBeam {
            gantry_deg: prm.gantry_deg,
            couch_deg: prm.couch_deg,
            hlut: None,
        }),
        smooth_chain: prm.smooth_chain,
        patient_only: !prm.whole_scan,
        ..PostureRequest::default()
    })
}

/// A lean study per state: the series wired in, its volume, its set; with
/// the label the tables name it by and the dataset's own title.
fn lean(ctx: &mut Ctx, v: &Value, p: &Progress) -> Result<(String, String, LoadedStudy)> {
    let (ds, uid) = image_of(v)?;
    let vol = ctx.volume(ds, &uid, p)?;
    let d = ctx.ds(ds)?;
    let series = d
        .study
        .series
        .iter()
        .find(|s| s.uid == uid)
        .cloned()
        .ok_or_else(|| anyhow!("internal: no series {uid}"))?;
    let set = d
        .study
        .structure_sets
        .iter()
        .find(|ss| ss.referenced_series_uid == uid)
        .or_else(|| d.study.structure_sets.first())
        .cloned();
    let label = format!("{} {}", d.label, series.description)
        .trim()
        .to_string();
    Ok((
        label,
        d.label.clone(),
        LoadedStudy {
            meta: d.study.meta.clone(),
            series: vec![series],
            active_series: 0,
            volume: vol,
            structure_sets: set.into_iter().collect(),
            default_window: d.study.default_window,
            ..LoadedStudy::default()
        },
    ))
}

fn state<'a>(label: &str, study: &'a LoadedStudy) -> StateInput<'a> {
    StateInput {
        label: label.to_string(),
        study,
        structure_set: None,
        posture: None,
    }
}

/// The model's four tables as the report's.
fn tables(t: &Tables) -> Vec<Table> {
    let mut bodies = Table::new(
        "Bones",
        &[
            "Body",
            "Angle (deg)",
            "Axis RL",
            "Axis AP",
            "Axis SI",
            "Travel (mm)",
            "Fit (mm)",
            "Stretch",
        ],
    );
    for b in &t.bodies {
        bodies.row(vec![
            b.name.clone(),
            r2(b.screw.angle_deg),
            r2(b.screw.axis.x),
            r2(b.screw.axis.y),
            r2(b.screw.axis.z),
            r2(b.screw.travel_mm),
            if b.anchor {
                "anchor".into()
            } else {
                r2(b.fit_mean_mm)
            },
            format!("{:.4}", b.max_stretch),
        ]);
    }
    let mut joints = Table::new("Joints", &["Joint", "RL (deg)", "AP (deg)", "SI (deg)"]);
    for j in &t.joints {
        let e = j.at.last().copied().unwrap_or_default();
        joints.row(vec![j.name.clone(), r1(e[0]), r1(e[1]), r1(e[2])]);
    }
    let mut structures = Table::new(
        "Structures",
        &[
            "Structure",
            "Used in the fit",
            "Volume change (cm3)",
            "Contoured shift (mm)",
            "Model shift (mm)",
            "Rotation (deg)",
            "Check Dice",
            "Check HD95 (mm)",
            "WEPL first (mm)",
            "WEPL change (mm)",
        ],
    );
    for s in &t.structures {
        let (dv, _) = s.volume_change();
        let end = s.at.last().copied().unwrap_or_default();
        structures.row(vec![
            s.name.clone(),
            if s.used { "yes" } else { "no" }.into(),
            r2(dv),
            s.contoured_shift()
                .map_or_else(String::new, |v| r2(v.length())),
            s.model_shift(s.at.len().saturating_sub(1))
                .map_or_else(String::new, |v| r2(v.length())),
            r2(end.rotation_deg),
            s.check
                .map_or_else(String::new, |c| format!("{:.3}", c.dice)),
            s.check.map_or_else(String::new, |c| r2(c.hd95_mm)),
            s.wepl_mm.first().map_or_else(String::new, |v| r1(*v)),
            s.wepl_change(s.wepl_mm.len().saturating_sub(1))
                .map_or_else(String::new, r1),
        ]);
    }
    let m = &t.model;
    let mut model = Table::new("Model", &["", ""]);
    for (k, v) in [
        ("Mode", m.mode.label().to_string()),
        ("Anchor", m.anchor.clone()),
        ("Lattice (mm)", r1(m.lattice_mm)),
        (
            "Inverse consistency at the end, p95 (mm)",
            r2(m.inverse_mm[1][1]),
        ),
        ("Smallest Jacobian", format!("{:.3}", m.jacobian_min)),
        ("Folded fraction", format!("{:.5}", m.folded_fraction)),
    ] {
        model.row(vec![k.to_string(), v]);
    }
    vec![bodies, joints, structures, model]
}

/// The canvas lines of a model: each turned bone, the structures and the
/// Jacobian.
fn lines(t: &Tables) -> Vec<String> {
    let mut lines = Vec::new();
    for b in t.bodies.iter().filter(|b| !b.anchor) {
        lines.push(format!("{}: {:.1} deg", b.name, b.screw.angle_deg));
    }
    lines.push(format!(
        "{} structures, Jacobian min {:.2}",
        t.structures.len(),
        t.model.jacobian_min
    ));
    lines
}

/// The notes every posture report opens with: the path, the caveat, the
/// warnings and how the model was made.
fn notes(o: &PostureOutcome, path: &[&str], caveat: &str) -> Vec<String> {
    let mut notes = vec![
        format!("The path from {}.", path.join(" to ")),
        caveat.to_string(),
    ];
    notes.extend(o.warnings.iter().cloned());
    notes.extend(o.tables.model.provenance.iter().cloned());
    notes
}

pub(in super::super) fn posture(
    ctx: &mut Ctx,
    node: &Node,
    images: &[&Value],
    prm: &cat::Posture,
    p: &Progress,
) -> Result<Done> {
    let req = request(prm)?;
    let mut studies: Vec<(String, LoadedStudy)> = Vec::new();
    for v in images {
        let (label, _, study) = lean(ctx, v, p)?;
        studies.push((label, study));
    }
    if studies.len() < 2 {
        bail!("the step needs at least two images");
    }
    let states: Vec<StateInput> = studies.iter().map(|(l, s)| state(l, s)).collect();
    let o = wp::build(&states, &req, p)?;
    let path: Vec<&str> = states.iter().map(|s| s.label.as_str()).collect();
    let report = ctx.add_report(Report {
        node: node.id,
        title: format!("Posture model: {}", node.label()),
        notes: notes(&o, &path, wp::CAVEAT),
        tables: tables(&o.tables),
        motion: None,
    });
    let mut d = done(vec![Value::Report(report)], lines(&o.tables));
    d.report = Some(report);
    Ok(d)
}

/// A template by name (the station's posture templates folder, the file's
/// stem, case ignored) or by path.
pub(in super::super) fn template_file(given: &str) -> Result<PathBuf> {
    let g = given.trim();
    if g.is_empty() {
        bail!("no template is given");
    }
    let listed = template::list(&template::templates_dir());
    if let Some(f) = listed.iter().find(|f| {
        f.file_stem()
            .is_some_and(|s| s.to_string_lossy().eq_ignore_ascii_case(g))
    }) {
        return Ok(f.clone());
    }
    let path = PathBuf::from(g);
    if path.is_file() {
        return Ok(path);
    }
    let names: Vec<String> = listed
        .iter()
        .filter_map(|f| f.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .collect();
    bail!(
        "no posture template '{g}' among the station's ({}) and no such file",
        if names.is_empty() {
            "none".to_string()
        } else {
            names.join(", ")
        }
    )
}

pub(in super::super) fn predict(
    ctx: &mut Ctx,
    node: &Node,
    scan: &Value,
    truth: Option<&Value>,
    prm: &cat::PredictPosture,
    p: &Progress,
) -> Result<Done> {
    let tmpl = Template::read(&template_file(&prm.template)?)?;
    let req = PostureRequest {
        lattice_mm: prm.lattice_mm.clamp(2.0, 30.0),
        reach_mm: prm.reach_mm.clamp(5.0, 200.0),
        patient_only: !prm.whole_scan,
        ..PostureRequest::default()
    };
    let (label, title, study) = lean(ctx, scan, p)?;
    let first = state(&label, &study);
    let o = wp::predict(&first, &tmpl, &req, prm.organs, p)?;
    let predicted = wp::predicted_label(&tmpl);
    let mut tabs = tables(&o.tables);
    let mut notes = notes(&o, &[&label, &predicted], wp::PREDICTION_CAVEAT);
    notes.insert(
        1,
        format!(
            "Predicted from a template of {} patients{}.",
            tmpl.samples.len(),
            if tmpl.from.is_empty() && tmpl.to.is_empty() {
                String::new()
            } else {
                format!(" ({} to {})", tmpl.from, tmpl.to)
            }
        ),
    );
    let mut lines = lines(&o.tables);
    if let Some(tv) = truth {
        let (tl, _, ts) = lean(ctx, tv, p)?;
        let real = state(&tl, &ts);
        let c = wp::check_prediction(&o, &first, &real, &req, p)?;
        let mut check = Table::new(
            "Check against the scan",
            &[
                "Group",
                "Structures",
                "Dice",
                "Dice, no motion",
                "Centroid (mm)",
                "Centroid, no motion (mm)",
            ],
        );
        for (name, g) in ["Bones", "Other structures"].iter().zip(c.groups()) {
            let some = |v: f64| {
                if g.structures > 0 {
                    format!("{v:.3}")
                } else {
                    String::new()
                }
            };
            check.row(vec![
                name.to_string(),
                g.structures.to_string(),
                some(g.dice),
                some(g.dice_still),
                some(g.centroid_mm),
                some(g.centroid_still_mm),
            ]);
        }
        let image = |e: &Option<crate::sct::eval::EvalResult>| {
            e.as_ref()
                .map_or_else(String::new, |e| format!("{:.1}", e.overall.mae))
        };
        check.row(vec![
            "Image MAE (HU)".into(),
            String::new(),
            image(&c.image),
            image(&c.image_still),
            String::new(),
            String::new(),
        ]);
        notes.push(format!(
            "Checked against {tl}, laid on the prediction by {}.",
            c.root
        ));
        let g = c.groups();
        lines.push(format!(
            "bones Dice {:.2} (no motion {:.2})",
            g[0].dice, g[0].dice_still
        ));
        tabs.push(check);
    }
    if !prm.folder.trim().is_empty() {
        let dir = ctx.out_path(&prm.folder, &title);
        let e = wp::export_frame(
            &o.model,
            &o.images,
            &study,
            None,
            o.model.span(),
            apply::Show::StartForward,
            &dir,
            p,
        )?;
        notes.push(format!(
            "The predicted image ({} files) and {} structure set(s) written to {}.",
            e.image_files.len(),
            e.structure_files.len(),
            dir.display()
        ));
        lines.push("predicted image written".into());
    }
    let report = ctx.add_report(Report {
        node: node.id,
        title: format!("Predict posture: {}", node.label()),
        notes,
        tables: tabs,
        motion: None,
    });
    let mut d = done(vec![Value::Report(report)], lines);
    d.report = Some(report);
    Ok(d)
}

pub(in super::super) fn sample(
    ctx: &mut Ctx,
    node: &Node,
    start: &Value,
    next: &Value,
    prm: &cat::PostureSample,
    p: &Progress,
) -> Result<Done> {
    let mut req = request(&prm.model)?;
    req.sample = true;
    let (la, title, a) = lean(ctx, start, p)?;
    let (lb, _, b) = lean(ctx, next, p)?;
    let states = [state(&la, &a), state(&lb, &b)];
    let o = wp::build(&states, &req, p)?;
    let mut s = o
        .sample
        .clone()
        .ok_or_else(|| anyhow!("the model left no sample"))?;
    s.label = match prm.label.trim() {
        "" => title.clone(),
        l => l.replace("{input}", &title),
    };
    let dir = ctx.out_path(&prm.folder, &title);
    std::fs::create_dir_all(&dir)?;
    let file = dir.join(template::SAMPLE_FILE);
    s.write(&file)?;
    let mut tabs = tables(&o.tables);
    let mut held = Table::new("Sample", &["", ""]);
    for (k, v) in [
        ("Label", s.label.clone()),
        ("Bones", s.bodies.len().to_string()),
        ("Joints", s.joints.len().to_string()),
        ("Organs", s.organs.len().to_string()),
        ("File", file.display().to_string()),
    ] {
        held.row(vec![k.to_string(), v]);
    }
    tabs.insert(0, held);
    let mut notes = notes(&o, &[&la, &lb], wp::CAVEAT);
    notes.insert(
        0,
        format!(
            "The sample '{}' for a posture template, in {}: posture_cli --make-template or \
             the MCP's build_posture_template gather the cases' samples into a template.",
            s.label,
            file.display()
        ),
    );
    let report = ctx.add_report(Report {
        node: node.id,
        title: format!("Posture sample: {}", node.label()),
        notes,
        tables: tabs,
        motion: None,
    });
    let mut lines = vec![format!(
        "sample '{}': {} bones, {} joints, {} organs",
        s.label,
        s.bodies.len(),
        s.joints.len(),
        s.organs.len()
    )];
    lines.extend(self::lines(&o.tables).into_iter().take(2));
    let mut d = done(vec![Value::Report(report)], lines);
    d.report = Some(report);
    Ok(d)
}
