//! TotalSegmentator's tools beyond the segmentation itself, for every
//! front end: the viewer's *Auto-segmentation* section and *Image
//! information* module, the MCP tools `segment_organs`, `model_classes` and
//! `estimate_modality`, the workflow step *Auto segmentation*, and
//! `seg_cli`.
//!
//! * Structure names as the person writes them - a model's class name or
//!   its AAPM TG-263 name, any case - resolved to the model's class names
//!   ([`resolve_classes`]), for `--roi_subset`, with the closest class
//!   named when one is misspelt.
//! * `--statistics` of a run ([`statistics`], [`crate::autoseg::stats`]):
//!   `statistics.json` as upstream writes it, and the same as JSON values.
//! * `totalseg_info`'s class tables and its reverse, the models that
//!   segment a structure ([`class_table`], [`models_with`]).
//! * `totalseg_get_modality` ([`estimate_modality`]).

use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::path::Path;

use crate::autoseg::modality::{self, Method, ModalityEstimate};
use crate::autoseg::stats::{self, ClassStats, StatsOptions};
use crate::autoseg::{AutosegResult, DevicePref};
use crate::progress::Progress;
use crate::volume::Volume;
use crate::zoo::{self, AutoModel};

/// `names` as `model`'s class names: each a class name or the TG-263 name
/// of one (any case). An error names the unknown ones and the closest class
/// of each.
pub fn resolve_classes(model: &AutoModel, names: &[String]) -> Result<Vec<String>> {
    let classes = model.classes();
    let mut out = Vec::new();
    let mut unknown = Vec::new();
    for n in names {
        let n = n.trim();
        if n.is_empty() {
            continue;
        }
        let hit = classes
            .iter()
            .find(|c| c.eq_ignore_ascii_case(n))
            .or_else(|| {
                classes
                    .iter()
                    .find(|c| zoo::tg263_name(c).is_some_and(|t| t.eq_ignore_ascii_case(n)))
            });
        match hit {
            Some(c) => {
                if !out.iter().any(|o: &String| o == c) {
                    out.push(c.to_string());
                }
            }
            None => match crate::autoseg::task::closest_class(classes, n) {
                Some(c) => unknown.push(format!("'{n}' (did you mean '{c}'?)")),
                None => unknown.push(format!("'{n}'")),
            },
        }
    }
    if !unknown.is_empty() {
        bail!(
            "not classes of {}: {}; model_classes (MCP) or seg_cli --classes lists them",
            model.key(),
            unknown.join(", ")
        );
    }
    Ok(out)
}

/// `--statistics` of a run on `volume`, for the classes of `roi` (all when
/// empty).
pub fn statistics(
    result: &AutosegResult,
    volume: &Volume,
    roi: &[String],
    opts: &StatsOptions,
) -> Vec<ClassStats> {
    stats::of_result(result, volume, roi, opts)
}

/// Statistics as JSON values, one object per class in the table's order
/// (`name` first), for the MCP server.
pub fn statistics_values(stats: &[ClassStats]) -> Vec<Value> {
    stats
        .iter()
        .map(|s| {
            let mut v = stats::class_json(s);
            v["name"] = json!(s.name);
            v["incomplete"] = json!(s.touches_border);
            v
        })
        .collect()
}

/// `totalseg_info --classes`: label, class name and TG-263 name of every
/// class of `model`, and the sub-model each comes from where it has them.
pub fn class_table(model: &AutoModel) -> Vec<Value> {
    let parts = model.part_names();
    model
        .classes()
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let l = i as u8 + 1;
            let mut v = json!({ "label": l, "name": c, "tg263": zoo::tg263_name(c) });
            if !parts.is_empty() {
                let on = model.parts_holding(&[l]).unwrap_or_default();
                if let Some(p) = on.iter().position(|&b| b) {
                    v["part"] = json!(parts[p]);
                }
            }
            v
        })
        .collect()
}

/// The models that segment a structure (`get_class_options`): every
/// model with a class of that name or TG-263 name, with its label there.
pub fn models_with(name: &str) -> Vec<(AutoModel, u8, &'static str)> {
    let n = name.trim();
    AutoModel::all()
        .into_iter()
        .filter_map(|m| {
            m.classes()
                .iter()
                .position(|c| {
                    c.eq_ignore_ascii_case(n)
                        || zoo::tg263_name(c).is_some_and(|t| t.eq_ignore_ascii_case(n))
                })
                .map(|i| (m, i as u8 + 1, m.classes()[i]))
        })
        .collect()
}

/// Bytes `estimate_modality` still has to download (the classifiers; by
/// structures also the MR `total` model at 3 mm).
pub fn modality_download_needed(root: &Path, method: Method) -> u64 {
    let mut n = modality::download_needed(root, method);
    if method == Method::Structures {
        n += crate::autoseg::download_needed(&crate::autoseg::total::TOTAL_MR_FAST, None, root);
    }
    n
}

/// `totalseg_get_modality` on a volume.
pub fn estimate_modality(
    volume: &Volume,
    method: Method,
    device: DevicePref,
    root: &Path,
    progress: &Progress,
) -> Result<ModalityEstimate> {
    if volume.data.is_empty() {
        bail!("there is no image volume to look at");
    }
    match method {
        Method::Values => modality::estimate_by_values(volume, root, progress),
        Method::Structures => modality::estimate_by_structures(volume, root, device, progress),
    }
}

/// One line for the viewer: what the classifiers say, and whether the
/// header agrees.
pub fn modality_line(e: &ModalityEstimate, header: &str) -> String {
    let agree = header.trim().eq_ignore_ascii_case(e.dicom());
    format!(
        "{} ({:.0} % of the classifiers){}",
        e.dicom(),
        e.probability * 100.0,
        if header.trim().is_empty() {
            String::new()
        } else if agree {
            format!("; the header says {} too", header.trim())
        } else {
            format!("; the header says {}", header.trim())
        }
    )
}

/// What `estimate_modality` returns: the classifiers' answer, the
/// header's Modality and whether the two agree.
pub fn modality_json(e: &ModalityEstimate, header: &str) -> Value {
    json!({
        "modality": e.dicom(),
        "probability": e.probability,
        "method": e.method.key(),
        "features": e.features,
        "header_modality": header.trim(),
        "agrees_with_header": header.trim().eq_ignore_ascii_case(e.dicom()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_resolve_by_class_or_tg263_and_misspellings_are_named() {
        let total = AutoModel::from_key("total_fast").unwrap();
        let r = resolve_classes(
            &total,
            &[
                "Liver".into(),
                "Kidney_L".into(),
                "liver".into(),
                " ".into(),
            ],
        )
        .unwrap();
        assert_eq!(r, ["liver", "kidney_left"]);
        let e = resolve_classes(&total, &["spleeen".into()]).unwrap_err();
        assert!(format!("{e}").contains("did you mean 'spleen'"), "{e}");
    }

    #[test]
    fn the_tables_and_the_reverse_lookup_agree() {
        let total = AutoModel::from_key("total").unwrap();
        let t = class_table(&total);
        assert_eq!(t.len(), 117);
        assert_eq!(t[4]["name"], "liver");
        assert_eq!(t[4]["part"], "organs");
        assert_eq!(t[50]["part"], "cardiac");
        let hits = models_with("Liver");
        assert!(hits
            .iter()
            .any(|(m, l, _)| m.key() == "total_fast" && *l == 5));
        assert!(hits.iter().all(|(_, _, c)| c.eq_ignore_ascii_case("liver")
            || zoo::tg263_name(c).is_some_and(|t| t.eq_ignore_ascii_case("liver"))));
        // The body tasks' derived masks are classes of their output.
        let body = AutoModel::from_key("body_fast").unwrap();
        assert_eq!(
            body.classes(),
            ["body_trunc", "body_extremities", "body", "skin"]
        );
        assert!(models_with("skin")
            .iter()
            .any(|(m, l, _)| m.key() == "body" && *l == 4));
    }
}
