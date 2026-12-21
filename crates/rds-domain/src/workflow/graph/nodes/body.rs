//! The *Body estimates* step: FennecLens's age, sex, weight and height of
//! the adult in a CT ([`crate::workflow::body`]), as a report.
//!
//! Nothing is filed in the study. The report holds the estimates and their
//! flags, never the header's own values, and an age of 90 or over as such
//! (a run's reports may leave through the MCP server's `run_workflow`).

use anyhow::{bail, Result};

use super::super::catalog as cat;
use super::super::exec::{Ctx, Done, Report, Table, Value};
use super::super::Node;
use super::{done, image_of};
use crate::models;
use crate::progress::Progress;
use crate::workflow::body;

pub(in super::super) fn body_estimate(
    ctx: &mut Ctx,
    node: &Node,
    image: &Value,
    prm: &cat::BodyEstimate,
    p: &Progress,
) -> Result<Done> {
    let (ds, uid) = image_of(image)?;
    let modality = ctx
        .ds(ds)?
        .study
        .series
        .iter()
        .find(|s| s.uid == uid)
        .map(|s| s.modality.clone())
        .unwrap_or_default();
    body::check_modality(&modality)?;
    let root = ctx.opts.models_dir.clone();
    let need = crate::fennec::lens::download_needed(&root);
    if need > 0 && !ctx.opts.allow_download {
        bail!(
            "the FennecLens weights are not present ({} to download) and downloads are off \
             for this run",
            models::human_bytes(need)
        );
    }
    let vol = ctx.volume(ds, &uid, p)?;
    let e = body::estimate(&vol, &modality, prm.device.pref(), &root, p)?;
    let mut t = Table::new("Estimates", &["", "Estimate", "Answered", "Why not"]);
    for r in body::rows(&e, None) {
        let estimate = if r.what == "Age" && e.age.value >= 90.0 {
            "90 or over".to_string()
        } else {
            r.estimate
        };
        t.row(vec![
            r.what.to_string(),
            estimate,
            if r.answered { "yes" } else { "unknown" }.to_string(),
            r.why,
        ]);
    }
    let report = ctx.add_report(Report {
        node: node.id,
        title: format!("Body estimates: {}", node.label()),
        notes: vec![
            format!(
                "FennecLens {} (arXiv:2612.31303) on {}; the scan covers: {}.",
                crate::fennec::lens::VERSION,
                e.device,
                e.region
            ),
            "Statistical estimates for adults, for research and groups of patients: not \
             for diagnosis or one patient's care."
                .to_string(),
        ],
        tables: vec![t],
        motion: None,
    });
    let lines = vec![format!(
        "{:.1} kg, {:.1} cm, {}, {}",
        e.weight_kg.value,
        e.height_cm.value,
        if e.age.value >= 90.0 {
            "90 or over".to_string()
        } else {
            format!("{:.0} years", e.age.value)
        },
        e.sex_letter()
    )];
    let mut d = done(vec![Value::Report(report)], lines);
    d.report = Some(report);
    Ok(d)
}
