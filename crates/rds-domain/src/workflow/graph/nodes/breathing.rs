//! The *Predicted breathing* step: ten phases of a breath from one chest CT
//! ([`crate::breathing`]), as a 4D group of the study.
//!
//! The phases are image series like *Synthetic CT*'s (`Dataset::
//! touched_series` records them, so *Export DICOM* writes them with what
//! the run made); the group it puts out is what *Motion analysis* and
//! *Propagate to the phases* take. The report says that it is predicted.

use anyhow::{anyhow, bail, Result};

use super::super::catalog as cat;
use super::super::exec::{Ctx, Done, Report, Table, Value};
use super::super::Node;
use super::{count, done, image_of, r1};
use crate::breathing::{field::Slip, run, Choices, LobeModel};
use crate::loader;
use crate::models;
use crate::progress::Progress;
use crate::sct;

pub(in super::super) fn predict_breathing(
    ctx: &mut Ctx,
    node: &Node,
    v: &Value,
    prm: &cat::PredictBreathing,
    p: &Progress,
) -> Result<Done> {
    let (ds, uid) = image_of(v)?;
    let source = ctx
        .ds(ds)?
        .study
        .series
        .iter()
        .find(|s| s.uid == uid)
        .cloned()
        .ok_or_else(|| anyhow!("the image series is no longer in the study"))?;
    run::accepts(&source)?;
    let lobes = LobeModel::from_key(&prm.lobes).ok_or_else(|| {
        anyhow!(
            "'{}' is no source of the lobes (total, fast, structures)",
            prm.lobes.trim()
        )
    })?;
    let root = ctx.opts.models_dir.clone();
    let need = run::download_needed(lobes, &root);
    if need > 0 && !ctx.opts.allow_download {
        bail!(
            "the lung motion and lobe weights are not present ({} to download) and downloads \
             are off for this run",
            models::human_bytes(need)
        );
    }
    let volume = ctx.volume(ds, &uid, p)?;
    let study = &ctx.ds(ds)?.study;
    let given = match lobes {
        LobeModel::Drawn => Some(run::drawn_lobes(study, &source, &volume)?),
        _ => None,
    };
    let none: &[String] = &[];
    let req = run::Request {
        lobes,
        given,
        choices: Choices {
            source_phase: prm.source_phase,
            slip: prm.sliding.then(Slip::default),
            ..Choices::default()
        },
        device: prm.device.pref(),
        structures: run::carries(
            study,
            &source,
            &volume.grid(),
            (!prm.carry).then_some(none),
            &cat::split_names(&prm.moves_with_lungs),
        )?,
        file_lobes: prm.file_lobes,
        ..run::Request::new(sct::next_series_number(study))
    };
    let label = ctx.ds(ds)?.label.clone();
    let out_root = ctx.out_path(&prm.folder, &label);
    let o = run::predict(&volume, &source, &req, &root, &out_root, p)?;
    let first = o.phases[0].series_uid.clone();
    let d = ctx.ds_mut(ds)?;
    let notes = loader::merge_study(&mut d.study, o.study.clone());
    d.touched_series
        .extend(o.phases.iter().map(|p| p.series_uid.clone()));
    let group = d
        .study
        .fourd_groups
        .iter()
        .position(|g| g.members.iter().any(|m| m.series_uid == first))
        .ok_or_else(|| anyhow!("the predicted phases did not become a 4D group"))?;
    if !notes.is_empty() {
        ctx.channel.log(notes.join("; "));
    }

    let mut phases = Table::new(
        "Predicted phases",
        &[
            "Phase (%)",
            "Lungs (cm3)",
            "Surface moved, mean (mm)",
            "most (mm)",
        ],
    );
    for m in &o.phases {
        phases.row(vec![
            m.percent.to_string(),
            format!("{:.0}", m.lungs_cm3),
            r1(m.moved_mean),
            r1(m.moved_max),
        ]);
    }
    let mut tables = vec![phases];
    if !o.excursions.is_empty() {
        let mut t = Table::new("Predicted motion", &["Structure", "Peak to peak (mm)"]);
        for e in &o.excursions {
            t.row(vec![e.name.clone(), r1(e.mm)]);
        }
        tables.push(t);
    }
    let mut notes = vec![
        "Predicted from one CT, not acquired: the average breathing of other patients given \
         this one's lung shape (MONAI-Physio). Not a measurement of this patient; not for \
         margins."
            .to_string(),
        format!(
            "The lung model lies {} mm from the lobes on average, {} mm at the 95th percentile. \
             Written to {}.",
            r1(o.fit.mean),
            r1(o.fit.p95),
            out_root.display()
        ),
    ];
    notes.extend(o.cautions.iter().cloned());
    let report = ctx.add_report(Report {
        node: node.id,
        title: format!("Predicted breathing: {}", node.label()),
        notes,
        tables,
        motion: None,
    });
    let mut lines = vec![format!("'{}' in {} s", o.group, r1(o.elapsed_secs))];
    if !o.cautions.is_empty() {
        lines.push(count(o.cautions.len(), "caution", "cautions") + ", see the report");
    }
    let mut d = done(
        vec![Value::Group { ds, group }, Value::Report(report)],
        lines,
    );
    d.touched.push((ds, Some(first)));
    d.report = Some(report);
    Ok(d)
}
