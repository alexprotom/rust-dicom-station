//! Structure names across nomenclatures: what lets a scan contoured one way
//! be read by a posture template made from scans contoured another.
//!
//! A template ([`super::template`]) knows its bones and organs by the names
//! its cohort's structure sets gave them - TG-263 in the supine and upright cohort
//! (`VB_T06`, `Rib05_L`, `Bone_Pelvic_L`, `Femur_L`, `Bladder`). A scan to be
//! predicted from it carries the names of whatever contoured it:
//!
//! - TotalSegmentator MR (`total_mr`): `sacrum`, `hip_left`, `femur_left`,
//!   `urinary_bladder`, `prostate` - and the whole spine as one structure,
//!   `vertebrae`, whose levels come from its `vertebrae_mr` task
//!   (`vertebrae_L5` ... `vertebrae_C1`);
//! - TotalSegmentator CT on a TotalSynth synthetic CT of the MR (`sct`, on
//!   the MR's grid and frame): `vertebrae_L5`, `rib_left_3`, v3's
//!   `vertebrae_L6` for v2's `vertebrae_S1`;
//! - MRSegmentator: `left_hip`, `left_femur`, `spine`;
//! - a planning system: `Bladder`, `Rectum`, `Prostate`, `L5`, `VB_T6`.
//!
//! [`canonical`] reduces a name to one key: lower case, spaces and hyphens
//! as `_`; a vertebra by its level in any of the spellings above (`vb_t06`,
//! TG-263's padding of the thoracic levels); otherwise through the TG-263
//! table of the models' classes ([`crate::zoo::tg263_name`]) where it has
//! an entry; otherwise the name itself. Two names are one structure when
//! their keys are equal. Nothing is matched by likeness: a name either has
//! an entry or stands for itself, so `Femur_Head_L` (the head alone) is
//! never taken for `femur_left` (the whole bone).
//!
//! [`to_template`] is the table for one scan against one template: each of
//! the scan's names whose key is the key of one of the template's, and not
//! already spelt that way, renamed to the template's spelling; the rest
//! kept; and notes on what cannot be read - a spine contoured as one
//! structure, two of the scan's structures that are one of the template's.

use super::template::Template;

/// A whole spine contoured as one structure: no level to move on its own.
const WHOLE_SPINE: [&str; 4] = ["vertebrae", "spine", "vertebral_column", "vertebra"];

/// Lower case, spaces and hyphens as `_`, trimmed.
fn plain(name: &str) -> String {
    name.trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c == ' ' || c == '-' { '_' } else { c })
        .collect()
}

/// A vertebra's level in any of the spellings of the module doc, as
/// TG-263 writes it in lower case (`vb_c1`, `vb_t06`, `vb_l5`, `vb_s1`);
/// `None` for anything that is not one.
fn vertebra(plain: &str) -> Option<String> {
    let level = plain
        .strip_prefix("vertebrae_")
        .or_else(|| plain.strip_prefix("vertebra_"))
        .or_else(|| plain.strip_prefix("vb_"))
        .unwrap_or(plain);
    let mut chars = level.chars();
    let region = chars.next()?;
    let n: u32 = chars.as_str().parse().ok()?;
    match region {
        'c' if (1..=7).contains(&n) => Some(format!("vb_c{n}")),
        't' if (1..=12).contains(&n) => Some(format!("vb_t{n:02}")),
        'l' if (1..=5).contains(&n) => Some(format!("vb_l{n}")),
        's' if (1..=5).contains(&n) => Some(format!("vb_s{n}")),
        _ => None,
    }
}

/// The key two spellings of one structure share (see the module doc).
pub fn canonical(name: &str) -> String {
    let p = plain(name);
    if let Some(v) = vertebra(&p) {
        return v;
    }
    match crate::zoo::tg263_name(&p) {
        Some(t) => plain(&t),
        None => p,
    }
}

/// Whether `name` is a whole spine as one structure.
pub fn is_whole_spine(name: &str) -> bool {
    WHOLE_SPINE.contains(&plain(name).as_str())
}

/// Every structure a template names - its bones and its organs, as the
/// cohort spelt them - once each (case and surrounding spaces ignored), in
/// the order first met.
pub fn of_template(t: &Template) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut add = |n: &str| {
        if !out.iter().any(|o| o.trim().eq_ignore_ascii_case(n.trim())) {
            out.push(n.to_string());
        }
    };
    for s in &t.samples {
        for b in &s.bodies {
            add(&b.name);
        }
        for o in &s.organs {
            add(&o.name);
        }
    }
    out
}

/// One scan's names against a template's ([`to_template`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NameTable {
    /// (the scan's name, the template's spelling), in the scan's order.
    pub renames: Vec<(String, String)>,
    /// The scan's names the template spells the same already.
    pub same: Vec<String>,
    /// The scan's names no template name shares a key with.
    pub unknown: Vec<String>,
    /// What cannot be read, in words.
    pub notes: Vec<String>,
}

impl NameTable {
    /// What the scan's `name` is called under the template: its rename, or
    /// itself.
    pub fn name_of<'a>(&'a self, name: &'a str) -> &'a str {
        self.renames
            .iter()
            .find(|(a, _)| a == name)
            .map_or(name, |(_, b)| b.as_str())
    }

    /// `hip_left -> Bone_Pelvic_L, femur_left -> Femur_L`.
    pub fn line(&self) -> String {
        self.renames
            .iter()
            .map(|(a, b)| format!("{a} -> {b}"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// The scan's names (`scan`) read as the template's (`template`): see the
/// module doc. A template name is taken by at most one of the scan's: by
/// the one already spelt that way, else by the first.
pub fn to_template(scan: &[String], template: &[String]) -> NameTable {
    let same = |a: &str, b: &str| a.trim().eq_ignore_ascii_case(b.trim());
    let keys: Vec<String> = template.iter().map(|t| canonical(t)).collect();
    let mut out = NameTable::default();
    // Template names a scan name already has: nothing else is renamed onto
    // them.
    let mut taken: Vec<usize> = (0..template.len())
        .filter(|&i| scan.iter().any(|s| same(s, &template[i])))
        .collect();
    for s in scan {
        if template.iter().any(|t| same(s, t)) {
            out.same.push(s.clone());
            continue;
        }
        let k = canonical(s);
        match keys.iter().position(|t| *t == k) {
            Some(i) if taken.contains(&i) => out.notes.push(format!(
                "'{s}' is the template's '{}', which another structure of the scan already is: kept \
                 as it is",
                template[i]
            )),
            Some(i) => {
                taken.push(i);
                out.renames.push((s.clone(), template[i].clone()));
            }
            None => out.unknown.push(s.clone()),
        }
    }
    let has_levels = |names: &[String]| names.iter().any(|n| vertebra(&plain(n)).is_some());
    if has_levels(template) && !has_levels(scan) {
        if let Some(s) = scan.iter().find(|s| is_whole_spine(s)) {
            out.notes.push(format!(
                "'{s}' is the whole spine as one structure, and the template moves each vertebra \
                 on its own: contour the levels (TotalSegmentator's 'Vertebrae and discs (MR)', \
                 vertebrae_mr, on an MR; TotalSegmentator on its synthetic CT)"
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_models_spellings_meet_the_cohort_s() {
        // TotalSegmentator MR, vertebrae_mr and TotalSegmentator CT on a
        // synthetic CT, against a TG-263 template.
        assert_eq!(canonical("hip_left"), canonical("Bone_Pelvic_L"));
        assert_eq!(canonical("femur_right"), canonical("Femur_R"));
        assert_eq!(canonical("left_femur"), canonical("Femur_L"));
        assert_eq!(canonical("urinary_bladder"), canonical("Bladder"));
        assert_eq!(canonical("sacrum"), canonical("Sacrum"));
        assert_eq!(canonical("vertebrae_L5"), canonical("VB_L5"));
        assert_eq!(canonical("vertebrae_T6"), "vb_t06");
        assert_eq!(canonical("VB_T6"), "vb_t06");
        assert_eq!(canonical("T6"), "vb_t06");
        assert_eq!(canonical("L5"), canonical("VB_L5"));
        assert_eq!(canonical("rib_left_3"), canonical("Rib03_L"));
        assert_eq!(canonical("clavicula_left"), canonical("Clavicle_L"));
        // Not one structure: the head of the femur is not the femur, v3's
        // L6 is no TG-263 level, a lung lobe is not the lung.
        assert_ne!(canonical("Femur_Head_L"), canonical("femur_left"));
        assert_eq!(canonical("vertebrae_L6"), "vertebrae_l6");
        assert_ne!(canonical("lung_left"), canonical("Lung_LUL"));
        assert_eq!(canonical("  Rectum "), "rectum");
    }

    #[test]
    fn a_scan_is_renamed_to_the_template_s_spelling() {
        let template = v(&[
            "Bone_Pelvic_L",
            "Femur_L",
            "Sacrum",
            "VB_L5",
            "VB_L4",
            "Bladder",
            "Prostate",
        ]);
        let scan = v(&[
            "hip_left",
            "femur_left",
            "sacrum",
            "vertebrae_L5",
            "urinary_bladder",
            "Prostate",
            "gluteus_maximus_left",
            "BODY",
        ]);
        let t = to_template(&scan, &template);
        assert_eq!(
            t.renames,
            vec![
                ("hip_left".into(), "Bone_Pelvic_L".into()),
                ("femur_left".into(), "Femur_L".into()),
                ("vertebrae_L5".into(), "VB_L5".into()),
                ("urinary_bladder".into(), "Bladder".into()),
            ]
        );
        // A case apart is the same name: the model matches names so.
        assert_eq!(t.same, v(&["sacrum", "Prostate"]));
        assert_eq!(t.unknown, v(&["gluteus_maximus_left", "BODY"]));
        assert!(t.notes.is_empty(), "{:?}", t.notes);
        assert_eq!(t.name_of("hip_left"), "Bone_Pelvic_L");
        assert_eq!(t.name_of("BODY"), "BODY");
        assert!(t.line().starts_with("hip_left -> Bone_Pelvic_L, "));
    }

    #[test]
    fn one_template_name_is_taken_once_and_a_whole_spine_is_said() {
        let template = v(&["Bladder", "VB_L5", "Sacrum"]);
        // A contoured bladder and the model's: the one spelt as the
        // template's keeps it, the other stays.
        let t = to_template(&v(&["urinary_bladder", "Bladder"]), &template);
        assert!(t.renames.is_empty(), "{:?}", t.renames);
        assert_eq!(t.same, v(&["Bladder"]));
        assert_eq!(t.notes.len(), 1, "{:?}", t.notes);
        // Two of the scan's for one of the template's: the first.
        let t = to_template(&v(&["L5", "vertebrae_L5"]), &template);
        assert_eq!(t.renames, vec![("L5".into(), "VB_L5".into())]);
        assert_eq!(t.notes.len(), 1);
        // total_mr's spine as one structure, with no level beside it.
        let t = to_template(&v(&["vertebrae", "sacrum"]), &template);
        assert_eq!(t.unknown, v(&["vertebrae"]));
        assert!(
            t.notes.iter().any(|n| n.contains("vertebrae_mr")),
            "{:?}",
            t.notes
        );
        assert!(is_whole_spine("Spine") && !is_whole_spine("vertebrae_L1"));
    }
}
