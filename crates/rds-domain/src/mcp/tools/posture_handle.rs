//! A posture model kept as a handle (`posture1`): what `build_posture_model`
//! and `predict_posture` leave behind, so a client can look along the path
//! without building it again.
//!
//! * `posture_frame` - the model at a time `t`: the posture parameter, each
//!   bone's pose since the first state, each structure's first centroid
//!   where the path has it, the Jacobian's range; with `write`, the image
//!   and a structure set of the first dataset at that time as DICOM.
//! * `posture_sample` - points of the first state carried to `t`, or points
//!   at `t` carried back to the first state, with the displacement and the
//!   local volume change.
//! * `posture_carry` - another image of the first state's position (an MR
//!   of the supine patient) laid on the first state - by mutual
//!   information, by a `register` handle with the first state fixed, or in
//!   the scanner's frame - and carried along the path
//!   ([`crate::workflow::posture::carry_alignment`]); `render_view` shows it
//!   (`show: "carried"`), `write` puts it at `t` as DICOM of its own
//!   modality (at a state, in that state's study and frame on its own grid:
//!   [`crate::workflow::posture::carry_to_state`]).
//! * `posture_tables` - the tables again, all or only some structures, as
//!   a summary or in full.
//! * `close_posture` - let it go.
//!
//! The handle holds the model, its tables and the states' images (the
//! patient-only copies it was fitted on), and the first state's structure
//! set and image; a write that needs a state's study (its UIDs, its
//! series) reads it from the dataset, which must still be open. At most
//! [`MAX_POSTURES`](super::super::session::MAX_POSTURES) are kept; the
//! oldest goes first. Everything that leaves passes the redactor; names
//! come from the files through [`clean_text`].

use std::path::PathBuf;

use anyhow::{anyhow, bail, Result};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use super::super::phi::clean_text;
use super::super::session::{CarriedImage, PostureHandle};
use super::super::Core;
use super::posture::{full_detail, report};
use super::session::{round2, round3, vec3};
use crate::geometry::Vec3;
use crate::loader::LoadedStudy;
use crate::posture::{apply, PostureModel};
use crate::progress::Progress;
use crate::rtstruct::StructureSet;
use crate::workflow::graph::catalog::name_matches;
use crate::workflow::posture::{self as wp, CarryAlign, PostureOutcome};

/// Most points one `posture_sample` call carries.
pub const MAX_POINTS: usize = 10_000;

/// The structure set of a study a state stands for: the one drawn on its
/// displayed series, else its first (as [`wp::build`] picks it).
pub fn state_set(study: &LoadedStudy) -> Option<usize> {
    let uid = study
        .series
        .get(study.active_series)
        .map(|s| s.uid.as_str());
    study
        .structure_sets
        .iter()
        .position(|ss| uid.is_some_and(|u| ss.referenced_series_uid == u))
        .or_else(|| (!study.structure_sets.is_empty()).then_some(0))
}

/// Keep a built model under a new handle. Returns the handle and the one let
/// go to make room, if any.
pub fn keep(
    core: &mut Core,
    datasets: &[String],
    outcome: PostureOutcome,
    analysis_mm: f64,
    carried: Option<CarriedImage>,
) -> Result<(String, Option<String>)> {
    let first = core.session.dataset(&datasets[0])?;
    let st = &first.study;
    let first_set = state_set(st)
        .and_then(|i| st.structure_sets.get(i))
        .cloned();
    let first_volume = st.volume.clone();
    let window = st.default_window;
    let unit = st
        .series
        .get(st.active_series)
        .map(|s| s.unit().to_string())
        .unwrap_or_default();
    let datasets = datasets.to_vec();
    Ok(core.session.add_posture(|id| PostureHandle {
        id,
        datasets,
        outcome,
        first_set,
        first_volume,
        window,
        unit,
        analysis_mm,
        carried,
    }))
}

/// The states whose displayed series is not in Hounsfield units (a proton
/// CT in RSP, an MR), named by handle, modality and unit.
pub fn not_hounsfield(core: &Core, datasets: &[String]) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for id in datasets {
        let ds = core.session.dataset(id)?;
        if let Some(s) = ds.study.series.get(ds.study.active_series) {
            if !s.hounsfield() {
                out.push(format!("{id} ({} {})", s.modality.trim(), s.unit()).replace(" )", ")"));
            }
        }
    }
    Ok(out)
}

/// The end of a call that built a model: the rows asked for, what is not
/// in HU said, the carried image named, and the model kept as a handle.
#[allow(clippy::too_many_arguments)]
pub fn finish(
    core: &mut Core,
    out: &mut Value,
    datasets: &[String],
    outcome: PostureOutcome,
    analysis_mm: f64,
    carried: Option<CarriedImage>,
    structures: &[String],
    not_hu: Vec<String>,
) -> Result<()> {
    keep_rows(out, &outcome, structures);
    if !not_hu.is_empty() {
        let line = format!(
            "not in Hounsfield units: {}. The mean HU reads these values as they are; the WEPL \
             integrates an RSP image directly and reads any other unit through the HU to \
             stopping-power table; patient-only sets the outside to -1000 or the image's lowest \
             value",
            not_hu.join(", ")
        );
        match out.get_mut("warnings").and_then(Value::as_array_mut) {
            Some(w) => w.push(json!(line)),
            None => out["warnings"] = json!([line]),
        }
    }
    if let Some(c) = &carried {
        out["carried"] = carried_json(c);
    }
    let (id, dropped) = keep(core, datasets, outcome, analysis_mm, carried)?;
    out["posture"] = json!(id);
    if let Some(d) = dropped {
        out["released"] = json!(format!(
            "{d} was let go: at most {} posture models are kept",
            super::super::session::MAX_POSTURES
        ));
    }
    Ok(())
}

/// Only the rows of the structures (and bodies, and joints between them)
/// the patterns name; nothing when no pattern is given.
pub fn keep_rows(out: &mut Value, outcome: &PostureOutcome, patterns: &[String]) {
    if patterns.is_empty() {
        return;
    }
    let hit = |n: &str| patterns.iter().any(|p| name_matches(p, n));
    let t = &outcome.tables;
    let names: Vec<String> = t
        .structures
        .iter()
        .map(|s| &s.name)
        .chain(t.bodies.iter().map(|b| &b.name))
        .filter(|n| hit(n))
        .map(|n| clean_text(n))
        .collect();
    let joints: Vec<String> = t
        .joints
        .iter()
        .filter(|j| hit(&j.name) || hit(&j.first) || hit(&j.second))
        .map(|j| clean_text(&j.name))
        .collect();
    for (key, field, keep) in [
        ("structures", "structure", &names),
        ("bodies", "body", &names),
        ("joints", "joint", &joints),
    ] {
        if let Some(rows) = out.get_mut(key).and_then(Value::as_array_mut) {
            rows.retain(|r| {
                r.get(field)
                    .and_then(Value::as_str)
                    .is_some_and(|n| keep.iter().any(|k| k == n))
            });
        }
    }
    out["rows_for"] = json!(patterns.iter().map(|p| clean_text(p)).collect::<Vec<_>>());
}

/// Lay another image of the first state's position onto the first state
/// (dataset `first`): by a registration handle whose fixed side is the
/// first state's displayed series and whose moving side is the image, by
/// `align` (`rigid`: mutual information, the default; `scanner`: the two
/// share a frame), and keep what the path needs to carry it.
#[allow(clippy::too_many_arguments)]
pub fn lay_carried(
    core: &mut Core,
    first: &str,
    dataset: &str,
    series: Option<u32>,
    registration: Option<&str>,
    align: Option<&str>,
    analysis_mm: f64,
    p: &Progress,
) -> Result<CarriedImage> {
    let (first_vol, first_series) = {
        let f = core.session.dataset(first)?;
        (f.study.volume.clone(), f.study.active_series)
    };
    let ds = core.session.dataset(dataset)?;
    let si = core.session.series_index(ds, series)?;
    let info = ds.study.series[si].clone();
    let window = if si == ds.study.active_series {
        ds.study.default_window
    } else {
        (0.0, 0.0)
    };
    let how = match (registration, align.map(|s| s.trim().to_ascii_lowercase())) {
        (Some(r), Some(_)) => {
            bail!("give carry_registration or carry_align, not both (the registration lays {r})")
        }
        (Some(r), None) => {
            let reg = core.session.registration(r)?;
            let (fixed, moving) = (&reg.fixed, &reg.moving);
            if fixed.0 == dataset && moving.0 == first {
                bail!(
                    "{r} has the image to carry fixed: register with the first state fixed \
                     ({first}) and the image moving ({dataset})"
                );
            }
            if fixed.0 != first || fixed.1 != first_series {
                bail!(
                    "{r} is not fixed on the first state's displayed series ({first}, series {})",
                    first_series + 1
                );
            }
            if moving.0 != dataset || moving.1 != si {
                bail!(
                    "{r} does not move {dataset}, series {}: it moves {}, series {}",
                    si + 1,
                    moving.0,
                    moving.1 + 1
                );
            }
            CarryAlign::Given(reg.result.transform.clone())
        }
        (None, None) => CarryAlign::Rigid,
        (None, Some(a)) if a == "rigid" => CarryAlign::Rigid,
        (None, Some(a)) if a == "scanner" => CarryAlign::Scanner,
        (None, Some(a)) => bail!("carry_align must be rigid or scanner (got '{a}')"),
    };
    let image = core.session.volume(dataset, si, p)?;
    let (to_other, laid) = wp::carry_alignment(&first_vol, &image, &how, analysis_mm, p)?;
    let window = if window.1 > 0.0 {
        window
    } else {
        let (lo, hi) = image.value_range();
        (
            ((lo + hi) * 0.5) as f32,
            ((hi - lo) as f32).max(image.rescale.min_width()),
        )
    };
    Ok(CarriedImage {
        dataset: dataset.to_string(),
        series: si,
        unit: info.unit().to_string(),
        modality: info.modality.clone(),
        image,
        to_other,
        laid,
        window,
    })
}

/// What a carried image is, for an answer.
pub fn carried_json(c: &CarriedImage) -> Value {
    json!({
        "dataset": c.dataset,
        "series": c.series + 1,
        "modality": clean_text(&c.modality),
        "laid": clean_text(&c.laid),
    })
}

/// The carried image at `t` as DICOM of its own modality into `dir`: at a
/// later state, on its own grid in that state's study and frame
/// ([`wp::carry_to_state`]; a prediction's stays in the first scan's);
/// anywhere else on the first state's grid in the first study's frame.
/// `datasets` are the model's states' datasets, which must be open.
pub fn export_carried_at(
    core: &Core,
    datasets: &[String],
    model: &PostureModel,
    c: &CarriedImage,
    t: f64,
    dir: &std::path::Path,
    p: &Progress,
) -> Result<Value> {
    let span = model.span();
    if !(0.0..=span).contains(&t) {
        bail!("t must be within 0 to {span}");
    }
    let predicted = wp::is_predicted(model);
    let state = ((t - t.round()).abs() < 1e-9 && t.round() >= 1.0).then(|| t.round() as usize);
    let open = |i: usize| -> Result<&LoadedStudy> {
        let id = datasets.get(i).or(datasets.first()).expect("a state");
        Ok(&core
            .session
            .dataset(id)
            .map_err(|_| anyhow!("{id}, a state of the model, was closed: open it again to write"))?
            .study)
    };
    let (vol, target, label) = match state {
        Some(k) => {
            let target = if predicted { open(0)? } else { open(k)? };
            let vol = wp::carry_to_state(
                model,
                &c.image,
                &c.to_other,
                k,
                &target.volume.frame_of_reference_uid,
            )?;
            (vol, target, model.states[k].label.clone())
        }
        None => {
            let target = open(0)?;
            let frame = model.frame(t);
            let mut vol = apply::resample(&c.image, &model.grid, |y| {
                c.to_other.map(frame.to_first.map(y))
            });
            vol.frame_of_reference_uid = model.grid.frame_of_reference_uid.clone();
            (vol, target, format!("t = {t:.2}"))
        }
    };
    let source = core.session.dataset(&c.dataset)?;
    let acquisition = LoadedStudy {
        meta: source.study.meta.clone(),
        series: vec![source.study.series[c.series].clone()],
        active_series: 0,
        volume: c.image.clone(),
        default_window: c.window,
        ..LoadedStudy::default()
    };
    let caveat = if predicted {
        wp::PREDICTION_CAVEAT
    } else {
        wp::CAVEAT
    };
    let modality = c.modality.trim();
    let e = wp::export_carried(
        &vol,
        target,
        &acquisition,
        &format!("Posture model: {modality} at {label}"),
        &format!(
            "{modality} of the first position carried along the posture model to {label}; {caveat}"
        ),
        dir,
        p,
    )?;
    Ok(json!({
        "t": t,
        "images": e.image_files.len(),
        "modality": clean_text(modality),
        "grid": vol.dims,
        "spacing_mm": vol.spacing.map(round3),
        "into": if state.is_some() && !predicted { "the state's own study and frame, on the image's own grid" } else { "the first state's study and frame, on its grid" },
        "series_description_says": "carried by the posture model, not a scan",
    }))
}

// ---- the tools ------------------------------------------------------------

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HandleArgs {
    /// A posture model handle (`posture1`).
    pub posture: String,
}

pub fn close_posture(core: &mut Core, a: HandleArgs, _p: &Progress) -> Result<Value> {
    core.session.posture(&a.posture)?;
    core.session.postures.retain(|m| m.id != a.posture);
    Ok(json!({
        "closed": a.posture,
        "open": core.session.postures.iter().map(|m| m.id.clone()).collect::<Vec<_>>(),
    }))
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TablesArgs {
    /// A posture model handle (`posture1`).
    pub posture: String,
    /// Only these structures' rows (and the bodies and joints among them):
    /// names or patterns with `*` and `?`, case ignored. Empty: every row.
    #[serde(default)]
    pub structures: Vec<String>,
    /// `summary` (the default) or `full`, as build_posture_model.
    #[serde(default)]
    pub detail: Option<String>,
}

pub fn posture_tables(core: &mut Core, a: TablesArgs, _p: &Progress) -> Result<Value> {
    let full = full_detail(a.detail.as_deref())?;
    let h = core.session.posture(&a.posture)?;
    let mut out = report(&h.outcome, full);
    keep_rows(&mut out, &h.outcome, &a.structures);
    out["posture"] = json!(h.id);
    out["datasets"] = json!(h.datasets);
    if let Some(c) = &h.carried {
        out["carried"] = carried_json(c);
    }
    Ok(out)
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FrameArgs {
    /// A posture model handle (`posture1`).
    pub posture: String,
    /// The time: 0 (the first state) to the number of states less one.
    pub t: f64,
    /// Only these structures (names or patterns with `*` and `?`); empty:
    /// all.
    #[serde(default)]
    pub structures: Vec<String>,
    /// Also write the image at `t` (a derived CT series of the first
    /// state's study) and a structure set of the first dataset carried to
    /// it, into a folder of the output folder.
    #[serde(default)]
    pub write: bool,
    /// With `write`: the structure set to carry, by its label (default the
    /// one drawn on the first state's displayed series).
    #[serde(default)]
    pub structure_set: Option<String>,
    /// With `write`: what the image shows (`forward`, the default;
    /// `backward`, `crossfade`, `difference`, `jacobian`).
    #[serde(default)]
    pub show: Option<String>,
    /// With `write`: the folder under the session's output folder.
    #[serde(default)]
    pub folder: Option<String>,
}

pub fn posture_frame(core: &mut Core, a: FrameArgs, p: &Progress) -> Result<Value> {
    let (mut out, write_with) = {
        let h = core.session.posture(&a.posture)?;
        let model = &h.outcome.model;
        let span = model.span();
        if !(0.0..=span).contains(&a.t) {
            bail!("t must be within 0 to {span}");
        }
        let hit =
            |n: &str| a.structures.is_empty() || a.structures.iter().any(|q| name_matches(q, n));
        let frame = model.frame(a.t);
        let tables = &h.outcome.tables;
        let first_centroid = |name: &str| -> Option<Vec3> {
            tables
                .structures
                .iter()
                .find(|s| s.name == name)
                .and_then(|s| *s.centroid.first()?)
        };
        let bodies: Vec<Value> = model
            .body_names()
            .iter()
            .filter(|n| hit(n))
            .filter_map(|n| {
                let g = model.body_pose(n, a.t)?;
                let c0 = first_centroid(n);
                Some(json!({
                    "body": clean_text(n),
                    "angle_deg": round2(g.angle_deg()),
                    "centroid_shift_mm": c0.map(|c| vec3(g.map(c) - c)),
                }))
            })
            .collect();
        let structures: Vec<Value> = tables
            .structures
            .iter()
            .filter(|s| hit(&s.name))
            .filter_map(|s| {
                let c0 = (*s.centroid.first()?)?;
                let c = frame.forward.map(c0);
                Some(json!({
                    "structure": clean_text(&s.name),
                    "first_centroid_at_t_mm": vec3(c),
                    "shift_mm": vec3(c - c0),
                }))
            })
            .collect();
        let jac = frame.forward.jacobians();
        let (lo, hi) = jac
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &j| {
                (a.min(j), b.max(j))
            });
        let folded = jac.iter().filter(|&&j| j <= 0.0).count();
        let mut out = json!({
            "posture": h.id,
            "t": a.t,
            "segment": frame.segment + 1,
            "fraction_of_segment": round3(frame.s),
            "between": [
                model.states.get(frame.segment).map(|s| s.label.clone()),
                model.states.get(frame.segment + 1).map(|s| s.label.clone()),
            ],
            "bodies": bodies,
            "structures": structures,
            "jacobian": {
                "min": round3(lo),
                "max": round3(hi),
                "folded_nodes": folded,
                "nodes": jac.len(),
            },
            "frame": "the anchor frame: the first state's patient coordinates (LPS, mm)",
            "how": "a body's pose is its own motion since the first state; a structure's is its first-state centroid carried by the path",
        });
        if let Some(x) = model.param_at(a.t) {
            out["posture_parameter"] = json!(round2(x));
        }
        (out, a.write.then(|| h.datasets[0].clone()))
    };
    if let Some(first) = write_with {
        let show = match a.show.as_deref() {
            None => apply::Show::StartForward,
            Some(s) => apply::Show::from_key(s).ok_or_else(|| {
                anyhow!(
                    "show must be forward, backward, crossfade, difference or jacobian (got '{s}')"
                )
            })?,
        };
        let name = a
            .folder
            .clone()
            .unwrap_or_else(|| format!("{}-t{:.2}", a.posture, a.t).replace('.', "_"));
        let dir = core.session.fresh_out_subdir(&name)?;
        std::fs::create_dir_all(&dir)?;
        let h = core.session.posture(&a.posture)?;
        let study = &core
            .session
            .dataset(&first)
            .map_err(|_| {
                anyhow!("{first}, the model's first state, was closed: open it again to write")
            })?
            .study;
        let set = match &a.structure_set {
            None => state_set(study),
            Some(l) => Some(
                study
                    .structure_sets
                    .iter()
                    .position(|ss| ss.label.trim().eq_ignore_ascii_case(l.trim()))
                    .ok_or_else(|| anyhow!("{first} has no structure set '{l}'"))?,
            ),
        };
        let e = wp::export_frame(
            &h.outcome.model,
            &h.outcome.images,
            study,
            set,
            a.t,
            show,
            &dir,
            p,
        )?;
        out["written"] = json!({
            "folder": dir.to_string_lossy(),
            "images": e.image_files.len(),
            "structure_sets": e.structure_files.len(),
            "show": show.key(),
            "series_description_says": "interpolated by the posture model, not a scan",
        });
    }
    Ok(out)
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SampleArgs {
    /// A posture model handle (`posture1`).
    pub posture: String,
    /// Points, LPS mm: of the first state (its patient coordinates, the
    /// anchor frame), or with `inverse` points at time `t`.
    pub points: Vec<[f64; 3]>,
    /// The time (default: the last state).
    #[serde(default)]
    pub t: Option<f64>,
    /// The points are at `t`; give where each was on the first state.
    #[serde(default)]
    pub inverse: bool,
    /// At a state (`t` a whole number), points at `t` are in that state's
    /// own patient coordinates (its scanner's), given and returned, rather
    /// than the anchor frame.
    #[serde(default)]
    pub state_coordinates: bool,
}

pub fn posture_sample(core: &mut Core, a: SampleArgs, _p: &Progress) -> Result<Value> {
    let h = core.session.posture(&a.posture)?;
    let model = &h.outcome.model;
    let span = model.span();
    let t = a.t.unwrap_or(span);
    if !(0.0..=span).contains(&t) {
        bail!("t must be within 0 to {span}");
    }
    if a.points.is_empty() {
        bail!("points: give at least one [x, y, z] in mm");
    }
    if a.points.len() > MAX_POINTS {
        bail!("at most {MAX_POINTS} points a call");
    }
    let state = ((t - t.round()).abs() < 1e-9).then(|| t.round() as usize);
    if a.state_coordinates && state.is_none() {
        bail!("state_coordinates needs t at a state (a whole number)");
    }
    let frame = model.frame(t);
    let jac = frame.forward.jacobians();
    let lattice = &frame.forward.lattice;
    let into_state = |q: Vec3| match (a.state_coordinates, state) {
        (true, Some(k)) => model.to_state[k].map(q),
        _ => q,
    };
    let points: Vec<Value> = a
        .points
        .iter()
        .map(|&[x, y, z]| {
            let given = Vec3::new(x, y, z);
            let (first, at_t) = if a.inverse {
                let y = match (a.state_coordinates, state) {
                    (true, Some(k)) => model.into_anchor(k, given),
                    _ => given,
                };
                (frame.to_first.map(y), given)
            } else {
                let q = frame.forward.map(given);
                (given, into_state(q))
            };
            let moved = frame.forward.map(first);
            json!({
                "first_state_mm": vec3(first),
                "at_t_mm": vec3(at_t),
                "displacement_mm": vec3(moved - first),
                "jacobian": round3(apply::node_scalar(lattice, &jac, first)),
            })
        })
        .collect();
    Ok(json!({
        "posture": h.id,
        "t": t,
        "direction": if a.inverse { "points at t carried back to the first state" } else { "points of the first state carried to t" },
        "at_t_in": if a.state_coordinates { "the state's own patient coordinates" } else { "the anchor frame (the first state's patient coordinates)" },
        "points": points,
        "jacobian_is": "the local volume change since the first state at the point (1: none)",
    }))
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CarryArgs {
    /// A posture model handle (`posture1`).
    pub posture: String,
    /// The dataset holding another image of the first state's position (an
    /// MR of the supine patient, say).
    pub dataset: String,
    /// Its series number (default: the displayed one).
    #[serde(default)]
    pub series: Option<u32>,
    /// A registration handle (from register or register_structures) with
    /// the first state's displayed series fixed and this image moving: how
    /// it is laid on the first state. Omitted: `align`.
    #[serde(default)]
    pub registration: Option<String>,
    /// Without a registration: `rigid` (mutual information, the default: an
    /// MR onto a CT) or `scanner` (the two share a frame of reference).
    #[serde(default)]
    pub align: Option<String>,
    /// Also write the image carried to this time (default: the last state)
    /// as DICOM of its own modality: at a state, into that state's study
    /// and frame on the image's own grid.
    #[serde(default)]
    pub write: bool,
    /// With `write`: the time (default: the last state).
    #[serde(default)]
    pub t: Option<f64>,
    /// With `write`: the folder under the session's output folder.
    #[serde(default)]
    pub folder: Option<String>,
}

pub fn posture_carry(core: &mut Core, a: CarryArgs, p: &Progress) -> Result<Value> {
    if a.t.is_some() && !a.write {
        bail!("t is when the carried image is written: ask for write too");
    }
    let (first, analysis_mm) = {
        let h = core.session.posture(&a.posture)?;
        (h.datasets[0].clone(), h.analysis_mm)
    };
    let c = lay_carried(
        core,
        &first,
        &a.dataset,
        a.series,
        a.registration.as_deref(),
        a.align.as_deref(),
        analysis_mm,
        p,
    )?;
    let mut out = json!({
        "posture": a.posture,
        "carried": carried_json(&c),
        "shown_by": "render_view with show: carried",
        "caveat": "only the geometry is carried: what the other position does to the image's values is not modelled",
    });
    if a.write {
        let name = a
            .folder
            .clone()
            .unwrap_or_else(|| format!("{}-carried-{}", a.posture, a.dataset));
        let dir: PathBuf = core.session.fresh_out_subdir(&name)?;
        std::fs::create_dir_all(&dir)?;
        let h = core.session.posture(&a.posture)?;
        let t = a.t.unwrap_or(h.outcome.model.span());
        let mut w = export_carried_at(core, &h.datasets, &h.outcome.model, &c, t, &dir, p)?;
        w["folder"] = json!(dir.to_string_lossy());
        out["written"] = w;
    }
    core.session.posture_mut(&a.posture)?.carried = Some(c);
    Ok(out)
}

/// The first state's structure set of a handle, for a caller that wants
/// its names.
pub fn first_set_names(set: Option<&StructureSet>) -> Vec<String> {
    set.map(|s| s.rois.iter().map(|r| clean_text(&r.name)).collect())
        .unwrap_or_default()
}

/// A kept model in a line or two: for describe_session.
pub fn describe(h: &PostureHandle) -> Value {
    json!({
        "posture": h.id,
        "datasets": h.datasets,
        "states": h.outcome.model.states.len(),
        "predicted": wp::is_predicted(&h.outcome.model),
        "anchor": clean_text(&h.outcome.model.anchor.label()),
        "carried": h.carried.as_ref().map(carried_json),
        "first_state_structures": first_set_names(h.first_set.as_ref()).len(),
    })
}
