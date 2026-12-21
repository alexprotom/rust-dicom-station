//! Body estimates: the age, sex, weight and height of the adult in a CT,
//! estimated from the scan itself (FennecLens, [`crate::fennec::lens`]),
//! beside what the series' header says.
//!
//! One entry for every caller: the *Image information* module's *Body
//! estimates* fold, the MCP tool `estimate_body`, the workflow step of that
//! name and `lens_cli`. The estimator is for adult CT (18 and over); an MR
//! or a PET is refused here rather than given numbers from a model that
//! never saw one, and an answer the estimator flags as unknown keeps its
//! value with the reason (FennecLens's `<target>_answered = False`).
//!
//! What a series' header says about the person (PatientAge, PatientSex,
//! PatientWeight, PatientSize) is read for the viewer only, to set the
//! estimates beside: the MCP server never returns those values, and the
//! age it returns is capped the way HIPAA's safe-harbour rule caps ages
//! ([`mcp_json`]).

use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::path::Path;

use crate::autoseg::DevicePref;
use crate::fennec::lens::{self, measure::round_to};
pub use crate::fennec::lens::{Answer, Estimate};
use crate::progress::Progress;
use crate::volume::Volume;
use crate::zoo::Modality;

/// Run the estimator on a CT volume (`modality` is its DICOM Modality),
/// downloading the package and its six models first if need be.
pub fn estimate(
    volume: &Volume,
    modality: &str,
    device: DevicePref,
    root: &Path,
    progress: &Progress,
) -> Result<Estimate> {
    check_modality(modality)?;
    lens::estimate(volume, device, root, progress)
}

/// The estimator reads CT in HU; an MR or a PET is refused.
pub fn check_modality(modality: &str) -> Result<()> {
    if !Modality::Ct.accepts(modality) {
        bail!(
            "body estimates need a CT; this series is {}",
            if modality.trim().is_empty() {
                "of no modality"
            } else {
                modality.trim()
            }
        );
    }
    Ok(())
}

/// What a series' header says about the person, each `None` when the tag
/// is absent, empty or unreadable.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HeaderBody {
    /// PatientAge (0010,1010), in years.
    pub age_years: Option<f64>,
    /// PatientSex (0010,0040): `M`, `F` or `O`.
    pub sex: Option<char>,
    /// PatientWeight (0010,1030), kg.
    pub weight_kg: Option<f64>,
    /// PatientSize (0010,1020), given in metres, here in cm.
    pub height_cm: Option<f64>,
}

impl HeaderBody {
    pub fn is_empty(&self) -> bool {
        *self == HeaderBody::default()
    }
}

/// An Age String (`nnnD`, `nnnW`, `nnnM`, `nnnY`) in years.
pub fn parse_age(s: &str) -> Option<f64> {
    let s = s.trim();
    let (n, unit) = s.split_at(s.len().checked_sub(1)?);
    let n: f64 = n.trim().parse().ok()?;
    let years = match unit.to_ascii_uppercase().as_str() {
        "Y" => n,
        "M" => n / 12.0,
        "W" => n * 7.0 / 365.25,
        "D" => n / 365.25,
        _ => return None,
    };
    years.is_finite().then_some(years)
}

/// The header of `file` (the first file of the series): its four tags.
pub fn header_of(file: &Path) -> HeaderBody {
    use dicom_dictionary_std::tags;
    let Ok(obj) = crate::dicomfile::open_header(file) else {
        return HeaderBody::default();
    };
    let text = |tag| crate::loader::str_of(&obj, tag).filter(|s| !s.trim().is_empty());
    let positive = |v: f64| (v.is_finite() && v > 0.0).then_some(v);
    HeaderBody {
        age_years: text(tags::PATIENT_AGE).and_then(|s| parse_age(&s)),
        sex: text(tags::PATIENT_SEX)
            .and_then(|s| s.trim().chars().next())
            .map(|c| c.to_ascii_uppercase())
            .filter(|c| matches!(c, 'M' | 'F' | 'O')),
        weight_kg: crate::loader::f64_of(&obj, tags::PATIENT_WEIGHT).and_then(positive),
        // PatientSize is in metres.
        height_cm: crate::loader::f64_of(&obj, tags::PATIENT_SIZE)
            .and_then(positive)
            .map(|m| m * 100.0),
    }
}

/// One line of the estimates as a table shows them.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub what: &'static str,
    /// The estimate with its unit (and its interval, where it has one).
    pub estimate: String,
    /// What the header says, empty when it says nothing (or was not read).
    pub header: String,
    pub answered: bool,
    /// Why the estimator would rather not answer.
    pub why: String,
}

/// The four estimates as rows, the header's values beside them.
pub fn rows(e: &Estimate, header: Option<&HeaderBody>) -> Vec<Row> {
    let h = header.cloned().unwrap_or_default();
    let with_interval = |v: f64, a: &Answer, unit: &str| match a.interval {
        Some(w) if w.is_finite() => format!("{v:.1} {unit} (± {w:.1})"),
        _ => format!("{v:.1} {unit}"),
    };
    vec![
        Row {
            what: "Weight",
            estimate: with_interval(e.weight_kg.value, &e.weight_kg, "kg"),
            header: h.weight_kg.map_or(String::new(), |v| format!("{v:.1} kg")),
            answered: e.weight_kg.answered,
            why: e.weight_kg.why.clone(),
        },
        Row {
            what: "Height",
            estimate: with_interval(e.height_cm.value, &e.height_cm, "cm"),
            header: h.height_cm.map_or(String::new(), |v| format!("{v:.1} cm")),
            answered: e.height_cm.answered,
            why: e.height_cm.why.clone(),
        },
        Row {
            what: "Age",
            estimate: with_interval(e.age.value, &e.age, "years"),
            header: h
                .age_years
                .map_or(String::new(), |v| format!("{v:.0} years")),
            answered: e.age.answered,
            why: e.age.why.clone(),
        },
        Row {
            what: "Sex",
            estimate: format!("{} (P(male) {:.3})", e.sex_letter(), e.sex.value),
            header: h.sex.map_or(String::new(), |c| c.to_string()),
            answered: e.sex.answered,
            why: e.sex.why.clone(),
        },
    ]
}

/// The estimates as text, one line each (for a report or the clipboard).
pub fn text(e: &Estimate, header: Option<&HeaderBody>) -> String {
    let mut out = String::new();
    for r in rows(e, header) {
        out.push_str(&format!("{}: {}", r.what, r.estimate));
        if !r.header.is_empty() {
            out.push_str(&format!(" (header: {})", r.header));
        }
        if !r.answered {
            out.push_str(&format!(" - unknown: {}", r.why));
        }
        out.push('\n');
    }
    out.push_str(&format!("Body region: {}\n", e.region));
    out
}

/// The estimates as the MCP server returns them: rounded as the reference
/// rounds them, each with its flag and reason, the age above 89 as `"90
/// or over"`; never the header's values.
pub fn mcp_json(e: &Estimate) -> Value {
    let age = if e.age.value >= 90.0 {
        json!("90 or over")
    } else {
        json!(round_to(e.age.value, 1))
    };
    let answer = |v: Value, a: &Answer| {
        json!({
            "value": v,
            "answered": a.answered,
            "why": if a.answered { Value::Null } else { json!(a.why) },
            "interval_halfwidth": a.interval.filter(|w| w.is_finite()).map(|w| round_to(w, 1)),
        })
    };
    json!({
        "weight_kg": answer(json!(round_to(e.weight_kg.value, 1)), &e.weight_kg),
        "height_cm": answer(json!(round_to(e.height_cm.value, 1)), &e.height_cm),
        "age_years": answer(age, &e.age),
        "sex": answer(json!(e.sex_letter().to_string()), &e.sex),
        "p_male": round_to(e.sex.value, 3),
        "body_region": e.region,
        "device": e.device,
        "seconds": round_to(e.elapsed_secs, 1),
        "model": format!("FennecLens {} (arXiv:2612.31303)", lens::VERSION),
        "note": "statistical estimates for adults (18+), for research and population \
                 studies; not for diagnosis or one patient's care; 'answered': false is \
                 the estimator's 'unknown'",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ages_read_in_every_unit_and_modalities_are_checked() {
        assert_eq!(parse_age("065Y"), Some(65.0));
        assert_eq!(parse_age("006M"), Some(0.5));
        assert!((parse_age("052W").unwrap() - 52.0 * 7.0 / 365.25).abs() < 1e-12);
        assert_eq!(parse_age(""), None);
        assert_eq!(parse_age("65"), None);
        assert_eq!(parse_age("0x5Y"), None);
        assert!(check_modality("CT").is_ok());
        assert!(check_modality("MR").is_err() && check_modality("PT").is_err());
    }

    fn answer(value: f64, answered: bool) -> Answer {
        Answer {
            value,
            answered,
            why: if answered {
                String::new()
            } else {
                "low confidence".into()
            },
            confidence: 0.0,
            interval: Some(4.0),
        }
    }

    #[test]
    fn rows_and_the_mcp_answer_say_what_they_should() {
        let e = Estimate {
            weight_kg: answer(68.94, true),
            height_cm: answer(175.04, true),
            age: answer(93.2, false),
            sex: answer(0.9991, true),
            region: "chest+abdomen",
            coverage: lens::Coverage {
                pelvis: false,
                chest: true,
                abdomen: true,
            },
            image: lens::ImageEstimate::default(),
            features: Default::default(),
            device: "CPU".into(),
            elapsed_secs: 12.34,
        };
        let h = HeaderBody {
            weight_kg: Some(70.0),
            sex: Some('M'),
            ..Default::default()
        };
        let r = rows(&e, Some(&h));
        assert_eq!(r[0].estimate, "68.9 kg (± 4.0)");
        assert_eq!(r[0].header, "70.0 kg");
        assert_eq!(r[2].header, "");
        assert!(!r[2].answered && r[2].why == "low confidence");
        assert_eq!(r[3].estimate, "M (P(male) 0.999)");
        assert!(text(&e, Some(&h)).contains("unknown: low confidence"));
        let j = mcp_json(&e);
        assert_eq!(j["age_years"]["value"], "90 or over");
        assert_eq!(j["weight_kg"]["value"], 68.9);
        assert_eq!(j["sex"]["value"], "M");
        assert!(j["weight_kg"]["why"].is_null());
        assert!(!j.to_string().contains("70.0"), "no header values");
    }
}
