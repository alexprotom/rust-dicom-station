//! What the server holds between calls: the open datasets, the transforms,
//! the reports, and the handles the client uses to name them.
//!
//! This is the headless counterpart of the viewer's two study slots, with
//! two differences: there can be more than two datasets (a heart case has
//! three: the cardiac CT, the planning CT and the 4DCT), and every entity
//! gets a stable handle (`ds1`, `reg2`, `greg1`, `run1`) minted here, which
//! is the only way a tool call may refer to it.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use anyhow::{anyhow, bail, Context, Result};

use crate::dicomseg::SegSeries;
use crate::loader::{self, LoadedStudy};
use crate::motion::MotionReport;
use crate::progress::Progress;
use crate::registration::{RegistrationResult, Transform3};
use crate::segmentation::Segmentation;
use crate::volume::{Grid, Volume};
use crate::workflow::select;
use crate::workflow::session::Volumes;

use super::config::Config;
use super::phi::{Public, Redactor};

/// The redactor, shared with the protocol layer so progress messages and
/// job listings can be scrubbed while a call holds the session.
pub type SharedRedactor = Arc<RwLock<Redactor>>;

/// One open dataset.
pub struct Dataset {
    pub id: String,
    pub study: LoadedStudy,
    /// Where it was opened from, resolved. Reported only through the
    /// redactor (relative to its root).
    pub origin: PathBuf,
    /// `rootN`, the label of the root it is under.
    pub root_label: String,
    /// Identity tags that held values when it was opened (names only).
    pub phi_tags: Vec<String>,
}

/// A registration between two series, kept for propagation.
pub struct Registration {
    pub id: String,
    /// Dataset and series index of the fixed image.
    pub fixed: (String, usize),
    /// Dataset and series index of the moving image.
    pub moving: (String, usize),
    pub result: RegistrationResult,
}

/// One phase of a registered 4D group.
pub struct PhaseReg {
    pub label: String,
    pub series_uid: String,
    /// Phase → the moving image (the destination → source direction a
    /// propagation pulls along).
    pub transform: Arc<Transform3>,
    pub metric_line: String,
}

/// The per-phase transforms of one 4D group against one moving volume.
pub struct GroupRegistration {
    pub id: String,
    pub dataset: String,
    pub group: usize,
    pub group_name: String,
    /// Dataset and series index of the moving image.
    pub moving: (String, usize),
    pub phases: Vec<PhaseReg>,
}

/// A patient setup found from radiographs (`register_2d3d`).
pub struct Setup {
    pub id: String,
    pub dataset: String,
    /// The CT series it registered.
    pub series: usize,
    pub result: crate::setup::SetupResult,
}

/// Another image of a posture model's first position (an MR of the
/// supine patient), laid on the first state, carried along the path
/// wherever the model is drawn or written.
pub struct CarriedImage {
    /// The dataset and series it came from.
    pub dataset: String,
    pub series: usize,
    pub image: Arc<Volume>,
    /// The first state's patient coordinates to the image's.
    pub to_other: Arc<Transform3>,
    /// How it was laid (mutual information, a registration, the scanner).
    pub laid: String,
    pub modality: String,
    /// What its values are in (`HU`, `RSP`; empty for an MR's own numbers).
    pub unit: String,
    /// Its own window, in its values.
    pub window: (f32, f32),
}

/// A posture model kept between calls (`build_posture_model`,
/// `predict_posture`), for the frames, points, pictures and carries of the
/// `posture_*` tools and `render_view`.
pub struct PostureHandle {
    pub id: String,
    /// The datasets of its states, in order; a prediction has one (its
    /// second state is the first moved).
    pub datasets: Vec<String>,
    pub outcome: crate::workflow::posture::PostureOutcome,
    /// The first state's structure set (the one drawn on its displayed
    /// series, else its first), for outlines and for carrying.
    pub first_set: Option<crate::rtstruct::StructureSet>,
    /// The first state's displayed image as scanned: the geometry the
    /// outlines are tested in, and what another image is laid onto.
    pub first_volume: Arc<Volume>,
    /// The first state's window, in its values, and what they are in.
    pub window: (f32, f32),
    pub unit: String,
    pub analysis_mm: f64,
    pub carried: Option<CarriedImage>,
}

/// Posture models kept at once; past it the oldest is let go (each holds
/// the states' images).
pub const MAX_POSTURES: usize = 4;

/// A finished motion analysis.
pub struct Run {
    pub id: String,
    pub dataset: String,
    pub report: MotionReport,
}

/// Everything the server knows.
pub struct Session {
    pub config: Config,
    pub redactor: SharedRedactor,
    pub datasets: Vec<Dataset>,
    pub registrations: Vec<Registration>,
    pub group_registrations: Vec<GroupRegistration>,
    pub setups: Vec<Setup>,
    pub runs: Vec<Run>,
    pub postures: Vec<PostureHandle>,
    /// Volumes read so far - of every dataset, the 4D pipelines' phases
    /// included - under the configured budget (`volume_cache_mb`). The
    /// same cache a workflow run keeps (`workflow::session`).
    pub volumes: Volumes,
    /// The image pyramids of the last registration's two volumes, so a
    /// client registering one reference to phase after phase builds the
    /// reference's once (`registration::register_cached`). They hold their
    /// voxels until the next registration replaces them.
    pub pyramids: crate::registration::PyramidCache,
    counters: HashMap<&'static str, usize>,
    /// The per-session output folder, created on first use.
    out_dir: Option<PathBuf>,
}

impl Session {
    pub fn new(config: Config) -> Session {
        let mut redactor = Redactor::new();
        for (i, root) in config.roots.iter().enumerate() {
            redactor.add_root(root, &format!("root{}", i + 1));
        }
        if let Some(out) = &config.output_dir {
            redactor.add_root(out, "output");
        }
        // The archive's folders are readable too (`Config::readable`), so a
        // path under them is reported as `archive/...` from the start.
        for root in config.archive_roots() {
            if !root.as_os_str().is_empty() {
                redactor.add_root(&root, "archive");
            }
        }
        for (folder, label) in config.pacs.folders() {
            redactor.add_root(&folder, &label);
        }
        let volumes = Volumes::with_budget_mb(config.volume_cache_mb);
        Session {
            config,
            volumes,
            redactor: Arc::new(RwLock::new(redactor)),
            datasets: Vec::new(),
            registrations: Vec::new(),
            group_registrations: Vec::new(),
            setups: Vec::new(),
            runs: Vec::new(),
            postures: Vec::new(),
            pyramids: Default::default(),
            counters: HashMap::new(),
            out_dir: None,
        }
    }

    /// The next handle of a kind: `ds1`, `ds2`, `reg1`.
    pub fn mint(&mut self, prefix: &'static str) -> String {
        let n = self.counters.entry(prefix).or_insert(0);
        *n += 1;
        format!("{prefix}{n}")
    }

    // ---- datasets ---------------------------------------------------------

    pub fn add_dataset(
        &mut self,
        study: LoadedStudy,
        origin: PathBuf,
        root_label: String,
        phi_tags: Vec<String>,
    ) -> Result<&Dataset> {
        if self.datasets.len() >= self.config.max_open_datasets {
            bail!(
                "{} datasets are open, the configured maximum; close one first",
                self.datasets.len()
            );
        }
        let id = self.mint("ds");
        self.datasets.push(Dataset {
            id,
            study,
            origin,
            root_label,
            phi_tags,
        });
        Ok(self.datasets.last().expect("just pushed"))
    }

    pub fn dataset(&self, id: &str) -> Result<&Dataset> {
        self.datasets
            .iter()
            .find(|d| d.id == id)
            .ok_or_else(|| anyhow!("no open dataset '{id}'"))
    }

    pub fn dataset_mut(&mut self, id: &str) -> Result<&mut Dataset> {
        self.datasets
            .iter_mut()
            .find(|d| d.id == id)
            .ok_or_else(|| anyhow!("no open dataset '{id}'"))
    }

    pub fn close_dataset(&mut self, id: &str) -> Result<()> {
        let n = self.datasets.len();
        self.datasets.retain(|d| d.id != id);
        if self.datasets.len() == n {
            bail!("no open dataset '{id}'");
        }
        self.registrations
            .retain(|r| r.fixed.0 != id && r.moving.0 != id);
        self.group_registrations
            .retain(|g| g.dataset != id && g.moving.0 != id);
        self.setups.retain(|s| s.dataset != id);
        Ok(())
    }

    /// The series index a call means: the given 1-based number, or the
    /// displayed series when none was given.
    pub fn series_index(&self, ds: &Dataset, series: Option<u32>) -> Result<usize> {
        match series {
            None => {
                if ds.study.series.is_empty() {
                    bail!("dataset {} holds no image series", ds.id);
                }
                Ok(ds.study.active_series)
            }
            Some(n) => {
                let i = (n as usize)
                    .checked_sub(1)
                    .context("series numbers start at 1")?;
                if i >= ds.study.series.len() {
                    bail!(
                        "dataset {} has {} series; there is no series {n}",
                        ds.id,
                        ds.study.series.len()
                    );
                }
                Ok(i)
            }
        }
    }

    /// The volume of one series of a dataset, loading it if it is not the
    /// displayed one. What is read is kept under the configured budget
    /// ([`Session::volumes`]); beyond it the oldest goes, since a 4D study
    /// would otherwise pin gigabytes.
    pub fn volume(&mut self, id: &str, series: usize, p: &Progress) -> Result<Arc<Volume>> {
        let ds = self.dataset(id)?;
        if series == ds.study.active_series && ds.study.has_volume() {
            return Ok(ds.study.volume.clone());
        }
        let info = ds
            .study
            .series
            .get(series)
            .cloned()
            .ok_or_else(|| anyhow!("no series {} in {}", series + 1, id))?;
        self.volumes.load(&info, p)
    }

    /// The grid a series' masks live on, without loading its pixels: the
    /// displayed volume's, a kept volume's, or the slice headers'.
    pub fn grid(&mut self, id: &str, series: usize, p: &Progress) -> Result<Grid> {
        let ds = self.dataset(id)?;
        if series == ds.study.active_series && ds.study.has_volume() {
            return Ok(ds.study.volume.grid());
        }
        let info = ds
            .study
            .series
            .get(series)
            .cloned()
            .ok_or_else(|| anyhow!("no series {} in {}", series + 1, id))?;
        if let Some(v) = self.volumes.get(&info) {
            return Ok(v.grid());
        }
        match loader::series_grid(&info) {
            Ok(g) => Ok(g),
            // A series whose headers do not make a lattice on their own is
            // read in full, which says why when it cannot be.
            Err(_) => Ok(self.volume(id, series, p)?.grid()),
        }
    }

    // ---- structures -------------------------------------------------------

    /// A structure by name, optionally within one structure set or
    /// segmentation series.
    pub fn structure(&self, id: &str, name: &str, set: Option<&str>) -> Result<select::Structure> {
        let ds = self.dataset(id)?;
        select::find(&ds.study, name, set).ok_or_else(|| {
            let known: Vec<String> = select::list(&ds.study)
                .into_iter()
                .map(|e| e.name)
                .take(12)
                .collect();
            anyhow!(
                "no structure '{name}' in {id}{}; known: {}",
                set.map(|s| format!(" (set '{s}')")).unwrap_or_default(),
                known.join(", ")
            )
        })
    }

    /// File masks as segments of a segmentation series bound to `series`:
    /// an existing series on that lattice is extended, otherwise one is
    /// created, the way the viewer's `ensure_seg_series` does it. Returns
    /// the series label the segments landed in.
    pub fn land_masks(
        &mut self,
        id: &str,
        series: usize,
        grid: &Grid,
        masks: Vec<(String, [u8; 3], Vec<u8>)>,
    ) -> Result<String> {
        let ds = self.dataset_mut(id)?;
        let info = ds
            .study
            .series
            .get(series)
            .ok_or_else(|| anyhow!("no series {} in {id}", series + 1))?;
        let (uid, study_uid) = (info.uid.clone(), info.study_uid.clone());
        let idx = match ds
            .study
            .seg_series
            .iter()
            .position(|s| s.referenced_series_uid == uid && s.grid.matches(grid))
        {
            Some(i) => i,
            None => {
                let label = format!("Segmentations {}", ds.study.seg_series.len() + 1);
                ds.study
                    .seg_series
                    .push(SegSeries::new(label, grid.clone(), uid, study_uid));
                ds.study.seg_series.len() - 1
            }
        };
        let ser = &mut ds.study.seg_series[idx];
        for (name, color, mask) in masks {
            ser.segs.push(Segmentation::from_label_map(
                name, color, grid.dims, &mask, 1,
            ));
        }
        Ok(ser.label.clone())
    }

    // ---- registrations ----------------------------------------------------

    pub fn registration(&self, id: &str) -> Result<&Registration> {
        self.registrations
            .iter()
            .find(|r| r.id == id)
            .ok_or_else(|| anyhow!("no registration '{id}'"))
    }

    pub fn group_registration(&self, id: &str) -> Result<&GroupRegistration> {
        self.group_registrations
            .iter()
            .find(|r| r.id == id)
            .ok_or_else(|| anyhow!("no group registration '{id}'"))
    }

    pub fn setup(&self, id: &str) -> Result<&Setup> {
        self.setups
            .iter()
            .find(|s| s.id == id)
            .ok_or_else(|| anyhow!("no setup '{id}'"))
    }

    pub fn posture(&self, id: &str) -> Result<&PostureHandle> {
        self.postures.iter().find(|m| m.id == id).ok_or_else(|| {
            let open: Vec<&str> = self.postures.iter().map(|m| m.id.as_str()).collect();
            anyhow!(
                "no posture model '{id}' (open: {})",
                if open.is_empty() {
                    "none".to_string()
                } else {
                    open.join(", ")
                }
            )
        })
    }

    pub fn posture_mut(&mut self, id: &str) -> Result<&mut PostureHandle> {
        let known = self.postures.iter().any(|m| m.id == id);
        if !known {
            self.posture(id)?;
        }
        Ok(self
            .postures
            .iter_mut()
            .find(|m| m.id == id)
            .expect("just checked"))
    }

    /// Keep a posture model under a new handle (`posture1`); past
    /// [`MAX_POSTURES`] the oldest is let go. Returns the handle and the one
    /// let go, if any.
    pub fn add_posture(
        &mut self,
        make: impl FnOnce(String) -> PostureHandle,
    ) -> (String, Option<String>) {
        let id = self.mint("posture");
        let dropped = (self.postures.len() >= MAX_POSTURES).then(|| self.postures.remove(0).id);
        self.postures.push(make(id.clone()));
        (id, dropped)
    }

    pub fn run(&self, id: &str) -> Result<&Run> {
        self.runs
            .iter()
            .find(|r| r.id == id)
            .ok_or_else(|| anyhow!("no motion run '{id}'"))
    }

    // ---- the door ---------------------------------------------------------

    /// Scrub one string.
    pub fn text(&self, s: &str) -> Public {
        self.redactor.read().expect("redactor lock").text(s)
    }

    /// Scrub a JSON value.
    pub fn json(&self, v: serde_json::Value) -> serde_json::Value {
        self.redactor.read().expect("redactor lock").json(v)
    }

    /// Remember identifying values.
    pub fn add_values(&self, values: Vec<String>) {
        self.redactor
            .write()
            .expect("redactor lock")
            .add_values(values);
    }

    /// Register a folder whose path must not appear.
    pub fn add_root(&self, path: &std::path::Path, label: &str) {
        self.redactor
            .write()
            .expect("redactor lock")
            .add_root(path, label);
    }

    // ---- paths ------------------------------------------------------------

    /// Resolve a path the client sent, accepting the labels the redactor
    /// reports folders under.
    ///
    /// Every path that leaves the server has its root replaced by a label:
    /// `root1/...`, `output/...`, `output/session/...`, `archive/...`. A
    /// client only ever sees those, so it must be able to send them back -
    /// the folder `anonymize` reports is exactly what `open_dataset` is
    /// given next, and a series `describe_archive_study` names can be
    /// opened by its path. A label prefix is mapped to its folder here, then
    /// the result goes through the configured-roots check like any literal
    /// path, so a `..` cannot climb out of it.
    pub fn resolve_input(&self, given: &std::path::Path) -> Result<(PathBuf, String)> {
        let text = given.to_string_lossy().replace('\\', "/");
        let text = text.trim_start_matches("./");
        let mut candidates: Vec<(String, PathBuf)> = Vec::new();
        if let Some(d) = &self.out_dir {
            candidates.push(("output/session".to_string(), d.clone()));
        }
        if let Some(o) = &self.config.output_dir {
            candidates.push(("output".to_string(), o.clone()));
        }
        for (i, r) in self.config.roots.iter().enumerate() {
            candidates.push((format!("root{}", i + 1), r.clone()));
        }
        // The archive's storage folders all report as `archive`.
        for r in self.config.archive_roots() {
            candidates.push(("archive".to_string(), r));
        }
        for (folder, label) in self.config.pacs.folders() {
            candidates.push((label, folder));
        }
        // The path behind the label, if `text` starts with it.
        let behind = |label: &str, folder: &std::path::Path| -> Option<PathBuf> {
            let rest = match text.strip_prefix(label) {
                Some("") => "",
                Some(r) if r.starts_with('/') => r.trim_start_matches('/'),
                _ => return None,
            };
            let mut p = folder.to_path_buf();
            if !rest.is_empty() {
                p.push(rest);
            }
            Some(p)
        };
        // The longest label that matches, so `output/session` wins over
        // `output`; of several folders under it (the archive's), the first
        // that holds the path, else the first.
        let longest = candidates
            .iter()
            .filter(|(l, f)| behind(l, f).is_some())
            .map(|(l, _)| l.len())
            .max();
        let mapped: Vec<PathBuf> = candidates
            .iter()
            .filter(|(l, _)| Some(l.len()) == longest)
            .filter_map(|(l, f)| behind(l, f))
            .collect();
        match mapped.iter().find(|p| p.exists()).or(mapped.first()) {
            Some(p) => self.config.resolve_input(p),
            None => self.config.resolve_input(given),
        }
    }

    // ---- output -----------------------------------------------------------

    /// The session's output folder, `output_dir/rds-mcp-YYYYMMDD-HHMMSS`,
    /// created on first use. Every file the server writes goes under it.
    pub fn out_dir(&mut self) -> Result<PathBuf> {
        if let Some(d) = &self.out_dir {
            return Ok(d.clone());
        }
        let root = self.config.output_dir()?.to_path_buf();
        let (date, time) = crate::dicom_export::today();
        let mut dir = root.join(format!("rds-mcp-{date}-{time}"));
        let mut n = 1;
        while dir.exists() {
            n += 1;
            dir = root.join(format!("rds-mcp-{date}-{time}-{n}"));
        }
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("create {}", self.text(&dir.to_string_lossy()).as_str()))?;
        self.redactor
            .write()
            .expect("redactor lock")
            .add_root(&dir, "output/session");
        self.out_dir = Some(dir.clone());
        Ok(dir)
    }

    /// A folder under the output folder that does not exist yet.
    pub fn fresh_out_subdir(&mut self, stem: &str) -> Result<PathBuf> {
        let base = self.out_dir()?;
        let safe: String = stem
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let mut dir = base.join(&safe);
        let mut n = 1;
        while dir.exists() {
            n += 1;
            dir = base.join(format!("{safe}-{n}"));
        }
        Ok(dir)
    }
}
