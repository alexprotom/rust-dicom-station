//! FennecLens 0.3's estimate from the measurements and the image model
//! (`fennecseg/lensfusion.py`, `fusion.json` format 2): plain numbers in a
//! JSON file, no pickle and no learning library.
//!
//! Per target (weight in kg, height in cm, age in years, sex as P(male)):
//!
//! * **Members**, each a function of the measurements: `tree` (gradient-
//!   boosted trees as arrays: a numeric split `x <= threshold` goes left, a
//!   missing value where the training said, `missing_left`; the leaf values
//!   added to a baseline, through a logistic link for a probability, `exp`
//!   for a log target; the features cast to `float32` first, as in training),
//!   `ridge` (missing values replaced by the training medians, missing-value
//!   flags appended, standardised, clipped to ±5, a dot product; logistic
//!   for a classifier, `exp` for a log target), `phys` (a robust linear model
//!   of log weight on the body's cross-section, fat, width, the liver and
//!   heart volumes when their boxes are inside the scan, and the body
//!   region), `hybrid` (a linear base plus trees on its residual).
//! * **The stacker** combines the members and the image model: `avg` (fixed
//!   weights, on logits for sex), `nnls` (non-negative weights and an
//!   offset), `logit_lr`; a member that is missing has its weight shared out
//!   among the others.
//! * **The release rule** (`release`): the estimate is the mean of the
//!   parts listed, the stack, the image model or one member (`m:<name>`).
//! * **"Unknown"** (`rules`): a target is answered only when the scan
//!   covers the body regions the rule needs (`chest_and_abdomen`: both
//!   upper lung lobes at least 400 ml, the liver at least 500 ml and a
//!   kidney over 50 ml; `chest_or_pelvis`: the lungs, or both hip bones at
//!   least 150 ml and the sacrum at least 80 ml) and, where set, its
//!   confidence is at least the cut-off fixed on the training scans
//!   (`cut80`: 80% of them answered). The confidence is `|calibrated P -
//!   0.5|` for sex and minus twice the predicted interval's half-width
//!   (`q` times a tree model of the difficulty) for the rest. The estimate
//!   is given either way, with the reason.
//!
//! The file is written by Python's `json`, which spells infinite and
//! missing numbers as bare `Infinity`, `-Infinity` and `NaN` (a tree's
//! split at infinity sends every value left); [`python_json`] reads them as
//! the numbers they are.

use anyhow::{bail, Context, Result};
use serde_json::Value;

use super::measure::Features;

/// JSON as Python's `json` writes it: the bare tokens `NaN`, `Infinity`
/// and `-Infinity` (outside strings) quoted, so a strict parser takes them
/// and [`num_of`] reads them back as numbers.
pub fn python_json(text: &str) -> Result<Value> {
    let mut out = String::with_capacity(text.len() + 64);
    let mut in_str = false;
    let mut escaped = false;
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if in_str {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_str = false;
            }
            rest = &rest[c.len_utf8()..];
            continue;
        }
        if c == '"' {
            in_str = true;
        } else if let Some(tok) = ["-Infinity", "Infinity", "NaN"]
            .into_iter()
            .find(|t| rest.starts_with(t))
        {
            out.push('"');
            out.push_str(tok);
            out.push('"');
            rest = &rest[tok.len()..];
            continue;
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    serde_json::from_str(&out).context("not JSON")
}

/// A number of such a file, the quoted Python tokens included.
pub fn num_of(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => match s.as_str() {
            "NaN" => Some(f64::NAN),
            "Infinity" => Some(f64::INFINITY),
            "-Infinity" => Some(f64::NEG_INFINITY),
            _ => None,
        },
        _ => None,
    }
}

/// The two regions the weight model has a term for.
const REGIONS: [&str; 2] = ["chest+abdomen", "chest+abdomen+pelvis"];

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `_logit`: the probability clipped to [1e-4, 1 - 1e-4] first (a missing
/// one stays missing).
fn logit(p: f64) -> f64 {
    if p.is_nan() {
        return f64::NAN;
    }
    let p = p.clamp(1e-4, 1.0 - 1e-4);
    (p / (1.0 - p)).ln()
}

/// A measurement, `NaN` when it was not taken.
fn num(f: &Features, k: &str) -> f64 {
    f.get(k).copied().unwrap_or(f64::NAN)
}

/// Python's `max(a, b)`: `a` unless `b` is larger (a `NaN` first argument
/// stays).
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// The body regions a scan covers (`region`): `whole body`,
/// `chest+abdomen+pelvis`, `chest+abdomen`, `abdomen+pelvis`, `chest only`,
/// `abdomen only` or `other`.
pub fn region(f: &Features) -> &'static str {
    let has = |keep: &dyn Fn(&str) -> bool| f.iter().any(|(k, &v)| keep(k) && v > 1.0);
    let chest = has(&|k| k.starts_with("thorax7:lung") && k.ends_with("_ml"));
    let abd = [
        "abdomen14:liver_ml",
        "abdomen14:kidney_left_ml",
        "abdomen14:kidney_right_ml",
    ]
    .iter()
    .any(|k| num(f, k) > 1.0);
    let pelvis = ["skeleton11:hip_left_ml", "skeleton11:hip_right_ml"]
        .iter()
        .any(|k| num(f, k) > 1.0);
    let legs = has(&|k| {
        k.starts_with("limbs28:")
            && (k.contains("tibia") || k.contains("fibula"))
            && k.ends_with("_ml")
    });
    let head = num(f, "skeleton11:skull_ml") > 1.0;
    if head && chest && abd && pelvis && legs {
        "whole body"
    } else if chest && abd && pelvis {
        "chest+abdomen+pelvis"
    } else if chest && abd {
        "chest+abdomen"
    } else if abd && pelvis {
        "abdomen+pelvis"
    } else if chest {
        "chest only"
    } else if abd {
        "abdomen only"
    } else {
        "other"
    }
}

/// What the scan shows enough of (`coverage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coverage {
    pub pelvis: bool,
    pub chest: bool,
    pub abdomen: bool,
}

pub fn coverage(f: &Features) -> Coverage {
    let g = |k: &str| {
        let v = num(f, k);
        if v.is_nan() {
            0.0
        } else {
            v
        }
    };
    Coverage {
        pelvis: g("skeleton11:hip_left_ml") >= 150.0
            && g("skeleton11:hip_right_ml") >= 150.0
            && g("spine26:sacrum_ml") >= 80.0,
        chest: g("thorax7:lung_upper_lobe_left_ml") >= 400.0
            && g("thorax7:lung_upper_lobe_right_ml") >= 400.0,
        abdomen: g("abdomen14:liver_ml") >= 500.0
            && (g("abdomen14:kidney_left_ml") > 50.0 || g("abdomen14:kidney_right_ml") > 50.0),
    }
}

/// The physical inputs of the weight model (`_lin_weight`).
fn lin_weight(f: &Features) -> Vec<(String, f64)> {
    let l = py_max(num(f, "scan_len_mm"), 50.0);
    let (body, fat, soft) = (num(f, "body_ml"), num(f, "fat_ml"), num(f, "soft_ml"));
    let mut out = vec![
        ("log_area".to_string(), (body / l).ln()),
        ("log_fat_area".to_string(), (fat / l).ln_1p()),
        ("log_soft_area".to_string(), (soft / l).ln_1p()),
        ("log_width".to_string(), num(f, "body_width_mm").ln()),
        ("fat_frac".to_string(), fat / body),
    ];
    for c in ["abdomen14:liver_ml", "thorax7:heart_ml"] {
        let e = num(f, &c.replace("_ml", "_edge"));
        let ok = (if e.is_nan() { 1.0 } else { e }) == 0.0;
        let v = num(f, c);
        let name = c.split_once(':').map_or(c, |(_, n)| n);
        out.push((
            format!("log_{name}"),
            if ok && v > 1.0 { v.ln() } else { f64::NAN },
        ));
    }
    let r = region(f);
    for k in REGIONS {
        out.push((format!("reg_{k}"), if r == k { 1.0 } else { 0.0 }));
    }
    out.into_iter()
        .map(|(k, v)| (k, if v.is_infinite() { f64::NAN } else { v }))
        .collect()
}

/// One regression tree as arrays.
#[derive(Clone, Debug)]
struct Tree {
    feature: Vec<usize>,
    threshold: Vec<f64>,
    missing_left: Vec<bool>,
    left: Vec<usize>,
    right: Vec<usize>,
    leaf: Vec<bool>,
    value: Vec<f64>,
}

/// Gradient-boosted trees over named features.
#[derive(Clone, Debug)]
struct Trees {
    features: Vec<String>,
    logit_link: bool,
    log_target: bool,
    baseline: f64,
    trees: Vec<Tree>,
}

fn arr<'a>(v: &'a Value, key: &str) -> Result<&'a Vec<Value>> {
    v.get(key)
        .and_then(Value::as_array)
        .with_context(|| format!("fusion.json: `{key}` missing"))
}

fn f64s(v: &Value, key: &str) -> Result<Vec<f64>> {
    arr(v, key)?
        .iter()
        .map(|x| num_of(x).with_context(|| format!("fusion.json: `{key}` holds a non-number")))
        .collect()
}

fn idx(v: &Value, key: &str) -> Result<Vec<usize>> {
    arr(v, key)?
        .iter()
        .map(|x| {
            x.as_u64()
                .map(|n| n as usize)
                .or_else(|| x.as_bool().map(usize::from))
                .with_context(|| format!("fusion.json: `{key}` holds a non-index"))
        })
        .collect()
}

fn strings(v: &Value, key: &str) -> Result<Vec<String>> {
    arr(v, key)?
        .iter()
        .map(|x| {
            x.as_str()
                .map(str::to_string)
                .with_context(|| format!("fusion.json: `{key}` holds a non-string"))
        })
        .collect()
}

fn number(v: &Value, key: &str) -> Result<f64> {
    v.get(key)
        .and_then(num_of)
        .with_context(|| format!("fusion.json: `{key}` missing"))
}

impl Trees {
    fn parse(v: &Value) -> Result<Trees> {
        let features = strings(v, "features")?;
        let trees = arr(v, "trees")?
            .iter()
            .map(|t| {
                let tree = Tree {
                    feature: idx(t, "feature")?,
                    threshold: f64s(t, "threshold")?,
                    missing_left: idx(t, "missing_left")?.iter().map(|&b| b != 0).collect(),
                    left: idx(t, "left")?,
                    right: idx(t, "right")?,
                    leaf: idx(t, "leaf")?.iter().map(|&b| b != 0).collect(),
                    value: f64s(t, "value")?,
                };
                let n = tree.value.len();
                if n == 0
                    || [
                        tree.feature.len(),
                        tree.threshold.len(),
                        tree.missing_left.len(),
                        tree.left.len(),
                        tree.right.len(),
                        tree.leaf.len(),
                    ]
                    .iter()
                    .any(|&m| m != n)
                {
                    bail!("fusion.json: a tree's arrays disagree in length");
                }
                for i in 0..n {
                    if !tree.leaf[i]
                        && (tree.left[i] >= n
                            || tree.right[i] >= n
                            || tree.feature[i] >= features.len())
                    {
                        bail!("fusion.json: a tree points outside itself");
                    }
                }
                Ok(tree)
            })
            .collect::<Result<_>>()?;
        Ok(Trees {
            logit_link: v.get("link").and_then(Value::as_str) == Some("logit"),
            log_target: v.get("log_target").and_then(Value::as_bool) == Some(true),
            baseline: number(v, "baseline")?,
            features,
            trees,
        })
    }

    /// The model's value for one scan (`Lens._tree`: the features through
    /// `float32`).
    fn predict(&self, f: &Features) -> f64 {
        let x: Vec<f64> = self
            .features
            .iter()
            .map(|c| num(f, c) as f32 as f64)
            .collect();
        let mut raw = self.baseline;
        for t in &self.trees {
            let mut node = 0usize;
            // A tree's depth is bounded by its size; a cycle would be a
            // broken file, and stops there.
            for _ in 0..t.value.len() {
                if t.leaf[node] {
                    break;
                }
                let v = x[t.feature[node]];
                let left = if v.is_nan() {
                    t.missing_left[node]
                } else {
                    v <= t.threshold[node]
                };
                node = if left { t.left[node] } else { t.right[node] };
            }
            raw += t.value[node];
        }
        let p = if self.logit_link { sigmoid(raw) } else { raw };
        if self.log_target {
            p.exp()
        } else {
            p
        }
    }
}

/// A standardised linear or logistic model (`ridge`).
#[derive(Clone, Debug)]
struct Ridge {
    columns: Vec<String>,
    median: Vec<f64>,
    flags: Vec<String>,
    mean: Vec<f64>,
    sd: Vec<f64>,
    coef: Vec<f64>,
    intercept: f64,
    log: bool,
    clf: bool,
}

impl Ridge {
    fn parse(v: &Value) -> Result<Ridge> {
        let r = Ridge {
            columns: strings(v, "columns")?,
            median: f64s(v, "median")?,
            flags: strings(v, "flags")?,
            mean: f64s(v, "mean")?,
            sd: f64s(v, "sd")?,
            coef: f64s(v, "coef")?,
            intercept: number(v, "intercept")?,
            log: v.get("log").and_then(Value::as_bool) == Some(true),
            clf: v.get("clf").and_then(Value::as_bool) == Some(true),
        };
        let n = r.columns.len() + r.flags.len();
        if r.median.len() != r.columns.len() || [r.mean.len(), r.sd.len(), r.coef.len()] != [n; 3] {
            bail!("fusion.json: a ridge model's arrays disagree in length");
        }
        Ok(r)
    }

    fn predict(&self, f: &Features) -> f64 {
        let x = self
            .columns
            .iter()
            .zip(&self.median)
            .map(|(c, &m)| {
                let v = num(f, c);
                if v.is_nan() {
                    m
                } else {
                    v
                }
            })
            .chain(
                self.flags
                    .iter()
                    .map(|c| if num(f, c).is_nan() { 1.0 } else { 0.0 }),
            );
        let mut r = 0.0;
        for (((v, m), s), c) in x.zip(&self.mean).zip(&self.sd).zip(&self.coef) {
            r += ((v - m) / s).clamp(-5.0, 5.0) * c;
        }
        r += self.intercept;
        if self.clf {
            sigmoid(r)
        } else if self.log {
            r.exp()
        } else {
            r
        }
    }
}

/// The physical weight model (`phys`).
#[derive(Clone, Debug)]
struct Phys {
    columns: Vec<String>,
    median: Vec<(String, f64)>,
    missing_flags: Vec<String>,
    /// `(name, mean, sd, coef)`, in the file's order.
    terms: Vec<(String, f64, f64, f64)>,
    intercept: f64,
}

fn object<'a>(v: &'a Value, key: &str) -> Result<&'a serde_json::Map<String, Value>> {
    v.get(key)
        .and_then(Value::as_object)
        .with_context(|| format!("fusion.json: `{key}` missing"))
}

impl Phys {
    fn parse(v: &Value) -> Result<Phys> {
        let (mean, sd, coef) = (object(v, "mean")?, object(v, "sd")?, object(v, "coef")?);
        let terms = mean
            .iter()
            .map(|(k, m)| {
                let get = |o: &serde_json::Map<String, Value>| {
                    o.get(k)
                        .and_then(num_of)
                        .with_context(|| format!("fusion.json: phys term `{k}`"))
                };
                Ok((
                    k.clone(),
                    num_of(m).context("fusion.json: phys mean")?,
                    get(sd)?,
                    get(coef)?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Phys {
            columns: strings(v, "columns")?,
            median: object(v, "median")?
                .iter()
                .filter_map(|(k, x)| num_of(x).map(|x| (k.clone(), x)))
                .collect(),
            missing_flags: strings(v, "missing_flags")?,
            terms,
            intercept: number(v, "intercept")?,
        })
    }

    fn predict(&self, f: &Features) -> f64 {
        let lin = lin_weight(f);
        let get = |c: &str| {
            lin.iter()
                .find(|(k, _)| k == c)
                .map_or(f64::NAN, |(_, v)| *v)
        };
        let mut vals: Vec<(String, f64)> = self
            .columns
            .iter()
            .map(|c| {
                let v = get(c);
                let v = if v.is_nan() {
                    self.median
                        .iter()
                        .find(|(k, _)| k == c)
                        .map_or(f64::NAN, |(_, m)| *m)
                } else {
                    v
                };
                (c.clone(), v)
            })
            .collect();
        for c in &self.missing_flags {
            vals.push((
                format!("{c}_missing"),
                if get(c).is_nan() { 1.0 } else { 0.0 },
            ));
        }
        let val = |n: &str| {
            vals.iter()
                .find(|(k, _)| k == n)
                .map_or(f64::NAN, |(_, v)| *v)
        };
        let mut s = 0.0;
        for (n, m, sd, c) in &self.terms {
            s += (val(n) - m) / sd * c;
        }
        (s + self.intercept).exp()
    }
}

/// One measurement model.
#[derive(Clone, Debug)]
enum Member {
    Tree(Trees),
    Ridge(Ridge),
    Phys(Phys),
    Hybrid(Box<Member>, Trees),
}

impl Member {
    fn parse(v: &Value) -> Result<Member> {
        match v.get("kind").and_then(Value::as_str) {
            Some("tree") => Ok(Member::Tree(Trees::parse(v)?)),
            Some("ridge") => Ok(Member::Ridge(Ridge::parse(v)?)),
            Some("phys") => Ok(Member::Phys(Phys::parse(v)?)),
            Some("hybrid") => Ok(Member::Hybrid(
                Box::new(Member::parse(
                    v.get("base").context("fusion.json: hybrid base")?,
                )?),
                Trees::parse(v.get("tree").context("fusion.json: hybrid tree")?)?,
            )),
            k => bail!("fusion.json: unknown member kind {k:?}"),
        }
    }

    fn predict(&self, f: &Features) -> f64 {
        match self {
            Member::Tree(t) => t.predict(f),
            Member::Ridge(r) => r.predict(f),
            Member::Phys(p) => p.predict(f),
            Member::Hybrid(base, t) => base.predict(f) + t.predict(f),
        }
    }
}

#[derive(Clone, Debug)]
enum StackKind {
    Avg { on_logit: bool },
    Nnls { b: f64 },
    LogitLr { b: f64 },
}

#[derive(Clone, Debug)]
struct Stacker {
    kind: StackKind,
    members: Vec<String>,
    w: Vec<f64>,
}

/// `_weighted`: the weighted sum of the parts present, scaled up by the
/// weight the missing ones would have had.
fn weighted(x: &[f64], w: &[f64], b: f64) -> f64 {
    let tot: f64 = x
        .iter()
        .zip(w)
        .map(|(v, w)| if v.is_nan() { 0.0 } else { *w })
        .sum();
    if tot > 0.0 {
        let s: f64 = x
            .iter()
            .zip(w)
            .map(|(v, w)| if v.is_nan() { 0.0 } else { v * w })
            .sum();
        s * (w.iter().sum::<f64>() / tot) + b
    } else {
        f64::NAN
    }
}

impl Stacker {
    fn parse(v: &Value) -> Result<Stacker> {
        let kind = match v.get("kind").and_then(Value::as_str) {
            Some("avg") => StackKind::Avg {
                on_logit: v.get("on_logit").and_then(Value::as_bool) == Some(true),
            },
            Some("nnls") => StackKind::Nnls { b: number(v, "b")? },
            Some("logit_lr") => StackKind::LogitLr { b: number(v, "b")? },
            k => bail!("fusion.json: unknown stacker {k:?}"),
        };
        let s = Stacker {
            kind,
            members: strings(v, "members")?,
            w: f64s(v, "w")?,
        };
        if s.members.len() != s.w.len() {
            bail!("fusion.json: a stacker's members and weights disagree");
        }
        Ok(s)
    }

    fn combine(&self, parts: &[(String, f64)]) -> f64 {
        let x: Vec<f64> = self
            .members
            .iter()
            .map(|m| {
                parts
                    .iter()
                    .find(|(k, _)| k == m)
                    .map_or(f64::NAN, |(_, v)| *v)
            })
            .collect();
        match self.kind {
            StackKind::Avg { on_logit: true } => {
                let l: Vec<f64> = x.iter().map(|&p| logit(p)).collect();
                sigmoid(weighted(&l, &self.w, 0.0))
            }
            StackKind::Avg { on_logit: false } => weighted(&x, &self.w, 0.0),
            StackKind::Nnls { b } => weighted(&x, &self.w, b),
            StackKind::LogitLr { b } => {
                let l: Vec<f64> = x.iter().map(|&p| logit(p)).collect();
                let present: Vec<f64> = l.iter().copied().filter(|v| !v.is_nan()).collect();
                let fill = if present.is_empty() {
                    f64::NAN
                } else {
                    present.iter().sum::<f64>() / present.len() as f64
                };
                let s: f64 = l
                    .iter()
                    .zip(&self.w)
                    .map(|(&v, w)| if v.is_nan() { fill } else { v } * w)
                    .sum();
                sigmoid(s + b)
            }
        }
    }
}

/// How a target's confidence is measured.
#[derive(Clone, Debug)]
enum Confidence {
    /// `|sigmoid(a · logit(stack) + b) - 0.5|`.
    Calibration { a: f64, b: f64 },
    /// `-2 q · difficulty`, `q · difficulty` the interval's half-width.
    Interval { q: f64, difficulty: Trees },
}

#[derive(Clone, Debug)]
struct Target {
    name: String,
    members: Vec<(String, Member)>,
    stacker: Stacker,
    confidence: Confidence,
    cuts: Vec<(String, Option<f64>)>,
    mean_of: Vec<String>,
    coverage: Option<String>,
    min_conf: Option<String>,
}

/// A loaded `fusion.json`.
#[derive(Clone, Debug)]
pub struct Fusion {
    targets: Vec<Target>,
}

/// What the image model says, in the units of the targets.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImageEstimate {
    pub age: f64,
    pub weight_kg: f64,
    pub height_cm: f64,
    pub p_male: f64,
}

/// One target's answer.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetEstimate {
    /// `weight_kg`, `height_m` (in cm, as the reference names it), `age`,
    /// `sex` (P(male)).
    pub target: String,
    pub estimate: f64,
    pub answered: bool,
    /// Why not answered; empty when it is.
    pub why: String,
    pub confidence: f64,
    /// The half-width of the predicted interval, for the targets that have
    /// one.
    pub interval: Option<f64>,
}

impl Fusion {
    /// Parse `fusion.json` (format 2).
    pub fn parse(text: &str) -> Result<Fusion> {
        let v = python_json(text).context("fusion.json")?;
        if v.get("format").and_then(Value::as_u64) != Some(2)
            || v.get("kind").and_then(Value::as_str) != Some("fusion")
        {
            bail!("fusion.json: not a format 2 fusion file");
        }
        let release = object(&v, "release")?;
        let rules = object(&v, "rules")?;
        let targets = object(&v, "targets")?
            .iter()
            .map(|(name, t)| {
                let members = object(t, "members")?
                    .iter()
                    .map(|(k, m)| Ok((k.clone(), Member::parse(m)?)))
                    .collect::<Result<_>>()?;
                let confidence = match t.get("calibration") {
                    Some(c) => Confidence::Calibration {
                        a: number(c, "a")?,
                        b: number(c, "b")?,
                    },
                    None => {
                        let i = t.get("interval").context("fusion.json: interval")?;
                        Confidence::Interval {
                            q: number(i, "q")?,
                            difficulty: Trees::parse(
                                i.get("difficulty")
                                    .context("fusion.json: interval difficulty")?,
                            )?,
                        }
                    }
                };
                let rule = rules.get(name);
                let text = |k: &str| {
                    rule.and_then(|r| r.get(k))
                        .and_then(Value::as_str)
                        .map(str::to_string)
                };
                Ok(Target {
                    name: name.clone(),
                    members,
                    stacker: Stacker::parse(t.get("stacker").context("fusion.json: stacker")?)?,
                    confidence,
                    cuts: object(t, "cuts")?
                        .iter()
                        .map(|(k, c)| (k.clone(), num_of(c)))
                        .collect(),
                    mean_of: release
                        .get(name)
                        .map(|r| strings(r, "mean_of"))
                        .transpose()?
                        .with_context(|| format!("fusion.json: no release rule for {name}"))?,
                    coverage: text("coverage"),
                    min_conf: text("min_conf"),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Fusion { targets })
    }

    /// The four answers for one scan's measurements and the image model's
    /// estimates (`Lens.predict`).
    pub fn predict(
        &self,
        f: &Features,
        image: Option<&ImageEstimate>,
    ) -> Result<Vec<TargetEstimate>> {
        let cov = coverage(f);
        let mut out = Vec::with_capacity(self.targets.len());
        for t in &self.targets {
            let mut parts: Vec<(String, f64)> = t
                .members
                .iter()
                .map(|(k, m)| (k.clone(), m.predict(f)))
                .collect();
            if let Some(i) = image {
                let v = match t.name.as_str() {
                    "age" => Some(i.age),
                    "weight_kg" => Some(i.weight_kg),
                    "height_m" => Some(i.height_cm),
                    "sex" => Some(i.p_male),
                    _ => None,
                };
                if let Some(v) = v {
                    parts.push(("image".to_string(), v));
                }
            }
            let st = t.stacker.combine(&parts);
            let mut mean = 0.0;
            for k in &t.mean_of {
                let v = match k.as_str() {
                    "stack" => st,
                    "image" => parts
                        .iter()
                        .find(|(n, _)| n == "image")
                        .map(|(_, v)| *v)
                        .context("the release rule needs the image model")?,
                    m => {
                        let name = m.get(2..).unwrap_or_default();
                        parts
                            .iter()
                            .find(|(n, _)| n == name)
                            .map(|(_, v)| *v)
                            .with_context(|| format!("fusion.json: no member {name}"))?
                    }
                };
                mean += v;
            }
            let estimate = mean / t.mean_of.len().max(1) as f64;
            let (confidence, interval) = match &t.confidence {
                Confidence::Calibration { a, b } => {
                    ((sigmoid(a * logit(st) + b) - 0.5).abs(), None)
                }
                Confidence::Interval { q, difficulty } => {
                    let w = q * difficulty.predict(f);
                    (-2.0 * w, Some(w))
                }
            };
            let mut why = Vec::new();
            match t.coverage.as_deref() {
                Some("chest_and_abdomen") if !(cov.chest && cov.abdomen) => {
                    why.push("scan does not cover both chest and abdomen")
                }
                Some("chest_or_pelvis") if !(cov.chest || cov.pelvis) => {
                    why.push("scan covers neither chest nor pelvis")
                }
                _ => {}
            }
            if let Some(cut) = &t.min_conf {
                let c = t.cuts.iter().find(|(k, _)| k == cut).and_then(|(_, c)| *c);
                if let Some(c) = c {
                    if confidence < c {
                        why.push("low confidence");
                    }
                }
            }
            out.push(TargetEstimate {
                target: t.name.clone(),
                estimate,
                answered: why.is_empty(),
                why: why.join("; "),
                confidence,
                interval,
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feats(kv: &[(&str, f64)]) -> Features {
        kv.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    #[test]
    fn regions_and_coverage_follow_the_reference_rules() {
        let chest = feats(&[
            ("thorax7:lung_upper_lobe_left_ml", 900.0),
            ("thorax7:lung_upper_lobe_right_ml", 950.0),
        ]);
        assert_eq!(region(&chest), "chest only");
        let c = coverage(&chest);
        assert!(c.chest && !c.abdomen && !c.pelvis);
        let mut cap = chest.clone();
        cap.insert("abdomen14:liver_ml".into(), 1500.0);
        cap.insert("abdomen14:kidney_right_ml".into(), 160.0);
        cap.insert("skeleton11:hip_left_ml".into(), 300.0);
        assert_eq!(region(&cap), "chest+abdomen+pelvis");
        assert!(coverage(&cap).abdomen && !coverage(&cap).pelvis);
        assert_eq!(region(&Features::new()), "other");
        assert!(py_max(f64::NAN, 50.0).is_nan() && py_max(10.0, 50.0) == 50.0);
        assert!((logit(0.0) - (1e-4f64 / (1.0 - 1e-4)).ln()).abs() < 1e-12);
        // A missing part's weight is shared out among the rest.
        assert!((weighted(&[2.0, f64::NAN], &[1.0, 3.0], 0.5) - 8.5).abs() < 1e-12);
        assert!(weighted(&[f64::NAN], &[1.0], 0.0).is_nan());
        // Python's spellings of infinity and NaN, outside strings only.
        let v = python_json(r#"{"a": [Infinity, -Infinity, NaN, 1.5], "b": "NaN \" Infinity"}"#)
            .unwrap();
        let a: Vec<f64> = v["a"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(num_of)
            .collect();
        assert_eq!(a[..2], [f64::INFINITY, f64::NEG_INFINITY]);
        assert!(a[2].is_nan() && a[3] == 1.5);
        assert_eq!(v["b"], "NaN \" Infinity");
    }
}
