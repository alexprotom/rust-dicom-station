//! Breathing motion predicted from one CT: ten phases as a 4D group.

use anyhow::{anyhow, bail, Result};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use super::super::phi::clean_text;
use super::super::Core;
use super::segment::{models_root, refuse_download};
use super::session::round2;
use crate::breathing::{field::Slip, run, Choices, LobeModel, PHASES};
use crate::loader;
use crate::progress::Progress;
use crate::sct;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BreathingArgs {
    /// Dataset handle.
    pub dataset: String,
    /// Series number (from describe_dataset) of the chest CT; the displayed
    /// series when omitted.
    #[serde(default)]
    pub series: Option<u32>,
    /// The breathing phase the CT was taken in, percent (0 full inhale, 50
    /// about full exhale). 70, near the end of exhale, is what the model
    /// starts from and the best guess for a free-breathing CT.
    #[serde(default = "default_phase")]
    pub source_phase: f64,
    /// The phases to write, percent. Empty: 0, 10, ... 90.
    #[serde(default)]
    pub phases: Vec<u32>,
    /// Where the lung lobes come from: `total` (TotalSegmentator, 1.5 mm),
    /// `fast` (3 mm), or `structures`: the five lobes already on the CT, by
    /// TotalSegmentator's names (lung_upper_lobe_left ...), TG-263's
    /// (Lung_LUL ...) or VISTA-3D's (left lung upper lobe ...).
    #[serde(default = "default_lobes")]
    pub lobes: String,
    /// Structures to carry onto every phase; omitted, every contoured
    /// structure of the CT.
    #[serde(default)]
    pub structures: Option<Vec<String>>,
    /// Structures that move with the lungs although the lobes leave them
    /// out: a tumour. Without this, one that lies against the chest wall or
    /// the mediastinum is taken for part of it and stands still.
    #[serde(default)]
    pub moves_with_lungs: Vec<String>,
    /// Also file the five lobes as structures of every phase.
    #[serde(default = "yes")]
    pub file_lobes: bool,
    /// Let the lungs slide along the chest wall; false drags the ribs and
    /// the spine along with them.
    #[serde(default = "yes")]
    pub sliding: bool,
}

fn default_phase() -> f64 {
    70.0
}

fn default_lobes() -> String {
    LobeModel::default().key().into()
}

fn yes() -> bool {
    true
}

pub fn predict_breathing(core: &mut Core, a: BreathingArgs, p: &Progress) -> Result<Value> {
    let (series, source, next_number) = {
        let ds = core.session.dataset(&a.dataset)?;
        let series = core.session.series_index(ds, a.series)?;
        (
            series,
            ds.study.series[series].clone(),
            sct::next_series_number(&ds.study),
        )
    };
    run::accepts(&source)?;
    let lobes = LobeModel::from_key(&a.lobes).ok_or_else(|| {
        anyhow!(
            "unknown source of the lobes '{}'; it is total, fast or structures",
            clean_text(&a.lobes)
        )
    })?;
    if !(0.0..=100.0).contains(&a.source_phase) || a.phases.iter().any(|&p| p > 100) {
        bail!("phases are percentages from 0 to 100");
    }
    let root = models_root(core);
    refuse_download(
        core,
        run::download_needed(lobes, &root),
        "lung motion and lobe",
    )?;
    let volume = core.session.volume(&a.dataset, series, p)?;
    let study = &core.session.dataset(&a.dataset)?.study;
    let given = match lobes {
        LobeModel::Drawn => Some(run::drawn_lobes(study, &source, &volume)?),
        _ => None,
    };
    let structures = run::carries(
        study,
        &source,
        &volume.grid(),
        a.structures.as_deref(),
        &a.moves_with_lungs,
    )?;
    let mut phases = if a.phases.is_empty() {
        PHASES.to_vec()
    } else {
        a.phases.clone()
    };
    phases.sort_unstable();
    phases.dedup();
    let req = run::Request {
        lobes,
        given,
        choices: Choices {
            source_phase: a.source_phase,
            slip: a.sliding.then(Slip::default),
            ..Choices::default()
        },
        device: core.session.config.device_pref(),
        phases,
        structures,
        file_lobes: a.file_lobes,
        series_number: next_number,
    };
    let out_root = core.session.out_dir()?.join("derived");
    let o = run::predict(&volume, &source, &req, &root, &out_root, p)?;
    let summary = run::summary(&o);
    let ds = core.session.dataset_mut(&a.dataset)?;
    let notes = loader::merge_study(&mut ds.study, o.study.clone());
    let made: Vec<Value> = o
        .phases
        .iter()
        .map(|m| {
            json!({
                "phase": m.percent,
                "series": ds.study.series.iter().position(|s| s.uid == m.series_uid)
                    .map(|i| i + 1),
                "lungs_cm3": m.lungs_cm3.round(),
                "surface_moved_mean_mm": round2(m.moved_mean),
                "surface_moved_max_mm": round2(m.moved_max),
            })
        })
        .collect();
    let group = ds.study.fourd_groups.iter().position(|g| {
        g.members
            .iter()
            .any(|m| Some(&m.series_uid) == o.phases.first().map(|p| &p.series_uid))
    });
    Ok(json!({
        "dataset": a.dataset,
        "source_series": series + 1,
        "group": group.map(|i| i + 1),
        "group_name": clean_text(&o.group),
        "predicted_not_acquired": true,
        "phases": made,
        "excursions_mm": o.excursions.iter()
            .map(|e| json!({"structure": clean_text(&e.name), "peak_to_peak": round2(e.mm)}))
            .collect::<Vec<_>>(),
        "fit": {
            "shape_coefficients": o.fit.coefficients.map(round2),
            "mean_mm": round2(o.fit.mean),
            "p95_mm": round2(o.fit.p95),
        },
        "cautions": o.cautions,
        "device": o.device,
        "elapsed_s": (o.elapsed_secs * 10.0).round() / 10.0,
        // Our own words, whole: cut short, it would lose "not acquired".
        "summary": summary,
        "notes": notes,
    }))
}
