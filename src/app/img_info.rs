//! The *Image information* module: what the displayed series actually is.
//!
//! Voxel spacing, slice thickness and the gap between slices, how many
//! slices there are, the frame of reference, the acquisition settings - the
//! things a physicist checks before registering two studies, contouring on
//! them or computing a DVH, and which otherwise take a DICOM tag browser to
//! find. The rows that deserve a second look carry the reason with them.
//!
//! Its *Body estimates* fold asks the image what the header may not say: the
//! age, sex, weight and height of the adult in a CT, estimated by FennecLens
//! ([`crate::workflow::body`]), each beside the header's own value and with
//! the estimator's "unknown" and its reason. Its *Modality by the image*
//! fold asks whether the values look like a CT's or an MR's
//! (TotalSegmentator's `totalseg_get_modality`,
//! [`crate::workflow::totalseg::estimate_modality`]), beside what the
//! header says.

use super::seg_engines::{device_row, licence_line, models_dir_row, progress_row, weights_licence};
use super::*;
use crate::autoseg::DevicePref;
use crate::imginfo::{describe, ImageInfo, Row};
use crate::workflow::body::{self, Estimate, HeaderBody};

/// State of the module: which workspace it reads, and the last report of each.
#[derive(Default)]
pub(super) struct InfoState {
    pub(super) slot: usize,
    /// One cached report per workspace, with the series UID and the volume
    /// it describes, so switching between A and B does not read every header
    /// again - and a volume that replaced another under the same series is
    /// described afresh rather than reported with the last one's lattice.
    cache: [Option<(String, usize, ImageInfo)>; MAX_WORKSPACES],
    /// Show what this workspace and another disagree about.
    compare: bool,
    /// Which workspace to hold it against. None means "the next open one",
    /// which is the answer whenever there are only two.
    against: Option<usize>,
    /// The body estimates' run, the device it asks for, and the last answer
    /// of each workspace.
    pub(super) body_job: Option<Job<(usize, anyhow::Result<BodyDone>)>>,
    body_device: DevicePref,
    pub(super) body: [Option<BodyDone>; MAX_WORKSPACES],
    /// The modality estimate's run, and the last answer of each workspace.
    pub(super) modality_job: Option<Job<(usize, anyhow::Result<ModalityDone>)>>,
    pub(super) modality: [Option<ModalityDone>; MAX_WORKSPACES],
    /// By the structures (`totalseg_get_modality -n`) rather than the values.
    modality_by_structures: bool,
}

/// A finished modality estimate, with the series and volume it was of.
pub(super) struct ModalityDone {
    uid: String,
    vol: usize,
    est: crate::autoseg::modality::ModalityEstimate,
}

/// A finished body estimate, with what it was made of: the series and the
/// volume, so a workspace that shows something else since does not show it
/// as its own.
pub(super) struct BodyDone {
    uid: String,
    vol: usize,
    est: Estimate,
    header: HeaderBody,
}

/// The rows worth putting side by side when two workspaces are compared: the
/// ones that decide whether they can be registered and measured together.
const COMPARED: [&str; 10] = [
    "Modality",
    "Patient position",
    "Dimensions",
    "Voxel spacing",
    "Field of view",
    "Slices",
    "Slice thickness",
    "Slice gap",
    "Row direction",
    "Frame of reference",
];

impl ViewerApp {
    pub(super) fn image_info_section(&mut self, ui: &mut egui::Ui) {
        let id = ui.make_persistent_id("Image information");
        let state =
            egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, false);
        let header = state.show_header(ui, |ui| {
            ui.label(egui::RichText::new("Image information").strong());
        });
        let open = header.is_open();
        let (arrow, _, _) = header.body(|ui| self.image_info_body(ui));
        name_fold_arrow(&arrow, open, "Image information");
        ui.separator();
    }

    /// The cached report of `slot`, read again when the workspace now shows a
    /// different series.
    fn info_report(&mut self, slot: usize) -> Option<&ImageInfo> {
        let uid = self.slots[slot].displayed_uid()?.to_string();
        let study = self.slots[slot].study.as_ref()?;
        let vol = Arc::as_ptr(&study.volume) as usize;
        let stale = !matches!(&self.info.cache[slot], Some((u, v, _)) if *u == uid && *v == vol);
        if stale {
            let series = study.series.get(study.active_series)?;
            let mut report = describe(series, &study.volume);
            report.sections.push(crate::imginfo::study_section(study));
            self.info.cache[slot] = Some((uid, vol, report));
        }
        self.info.cache[slot].as_ref().map(|(_, _, r)| r)
    }

    fn image_info_body(&mut self, ui: &mut egui::Ui) {
        if !self.any_volume() {
            ui.weak("Load a workspace with an image volume");
            return;
        }
        if !self.slots[self.info.slot].has_volume() {
            self.info.slot = self.first_volume_slot();
        }
        if let Some(s) = seg_engines::workspace_row(ui, self.info.slot, self.volume_slots(), true) {
            self.info.slot = s;
        }
        let slot = self.info.slot;
        let others: Vec<usize> = self
            .volume_slot_list()
            .into_iter()
            .filter(|s| *s != slot)
            .collect();
        let both = !others.is_empty();

        let mut refresh = false;
        let mut copy = false;
        ui.horizontal(|ui| {
            if small_tip_button(ui, "Read again", "Read the headers again") {
                refresh = true;
            }
            if small_tip_button(ui, "Copy", "Copy the report") {
                copy = true;
            }
            if both {
                ui.checkbox(&mut self.info.compare, "Compare")
                    .on_hover_text("Show differences with another workspace");
                // Which one to hold it against. With one other workspace
                // there is nothing to choose and the row stays quiet.
                if self.info.compare && others.len() > 1 {
                    let current = self
                        .info
                        .against
                        .filter(|s| others.contains(s))
                        .unwrap_or(others[0]);
                    ui.label("against");
                    for o in &others {
                        if ui
                            .add(egui::Button::selectable(current == *o, SLOT_NAMES[*o]).small())
                            .clicked()
                        {
                            self.info.against = Some(*o);
                        }
                    }
                }
            }
        });
        if refresh {
            self.info.cache[slot] = None;
        }

        let Some(report) = self.info_report(slot).cloned() else {
            ui.weak("This workspace shows no image series");
            return;
        };
        if copy {
            ui.ctx().copy_text(report.text());
        }
        ui.label(egui::RichText::new(&report.title).strong());
        if report.failed > 0 {
            ui.colored_label(
                theme::warn_color(ui.visuals()),
                format!(
                    "{} of {} files could not be read",
                    report.failed,
                    report.failed + report.read
                ),
            );
        }

        // Everything that wants attention, before the detail that explains
        // it: this is the reason to open the module at all.
        let warnings = report.warnings();
        if warnings.is_empty() {
            ui.colored_label(theme::good_color(ui.visuals()), "Nothing unusual");
        } else {
            for w in &warnings {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.colored_label(theme::warn_color(ui.visuals()), "⚠");
                    ui.label(format!("{}: {}", w.label, w.value));
                })
                .response
                .on_hover_text(w.note.clone().unwrap_or_default());
                if let Some(n) = &w.note {
                    ui.horizontal_wrapped(|ui| {
                        ui.add_space(14.0);
                        ui.weak(n);
                    });
                }
            }
        }
        ui.add_space(4.0);

        for (name, rows) in &report.sections {
            egui::CollapsingHeader::new(name)
                .id_salt(("img_info", name))
                .default_open(name == "Sampling")
                .show(ui, |ui| info_table(ui, name, rows));
        }
        egui::CollapsingHeader::new("Body estimates (FennecLens)")
            .id_salt("img_info_body")
            .default_open(false)
            .show(ui, |ui| self.body_estimates_ui(ui, slot));
        egui::CollapsingHeader::new("Modality by the image (TotalSegmentator)")
            .id_salt("img_info_modality")
            .default_open(false)
            .show(ui, |ui| self.modality_ui(ui, slot));

        if both && self.info.compare {
            let other = self
                .info
                .against
                .filter(|s| others.contains(s))
                .unwrap_or(others[0]);
            let Some(theirs) = self.info_report(other).cloned() else {
                return;
            };
            egui::CollapsingHeader::new(format!(
                "{} against {}",
                SLOT_NAMES[slot], SLOT_NAMES[other]
            ))
            .id_salt("img_info_cmp")
            .default_open(true)
            .show(ui, |ui| {
                let mine = flatten(&report);
                let yours = flatten(&theirs);
                // Only what differs: the rows they agree on are the ones
                // nobody opened the comparison for.
                let differ: Vec<(&str, &str, &str)> = COMPARED
                    .iter()
                    .filter_map(|label| {
                        let (a, b) = (find(&mine, label)?, find(&yours, label)?);
                        (a != b).then_some((*label, a, b))
                    })
                    .collect();
                if differ.is_empty() {
                    ui.colored_label(
                        theme::good_color(ui.visuals()),
                        "The two workspaces agree on all of it",
                    );
                } else {
                    let room = value_room(
                        ui,
                        differ
                            .iter()
                            .map(|d| d.0)
                            .chain(std::iter::once("Property")),
                        2,
                    );
                    egui::ScrollArea::horizontal()
                        .id_salt("img_info_cmp_scroll")
                        .show(ui, |ui| {
                            egui::Grid::new("img_info_cmp_grid")
                                .num_columns(3)
                                .striped(true)
                                .spacing([10.0, 2.0])
                                .show(ui, |ui| {
                                    run_report::head(ui, "Property");
                                    run_report::head(ui, SLOT_NAMES[slot]);
                                    run_report::head(ui, SLOT_NAMES[other]);
                                    ui.end_row();
                                    for (label, a, b) in &differ {
                                        ui.label(*label);
                                        value_cell(ui, a, None, room).on_hover_text(*a);
                                        value_cell(ui, b, None, room).on_hover_text(*b);
                                        ui.end_row();
                                    }
                                });
                        });
                    if find(&mine, "Frame of reference") != find(&yours, "Frame of reference") {
                        ui.add_space(2.0);
                        ui.weak(
                            "Different frames of reference: nothing but a registration relates \
                             the two, and a structure set of one does not belong to the other.",
                        );
                    }
                }
            });
        }
    }
}

impl ViewerApp {
    /// Start the body estimates of `slot`'s displayed CT.
    fn start_body_estimate(&mut self, slot: usize) {
        if self.info.body_job.is_some() {
            return;
        }
        let Some(uid) = self.slots[slot].displayed_uid().map(str::to_string) else {
            return;
        };
        let Some(study) = self.slots[slot].study.as_ref() else {
            return;
        };
        let Some(series) = study.series.get(study.active_series) else {
            return;
        };
        let volume = study.volume.clone();
        let vol = Arc::as_ptr(&volume) as usize;
        let modality = series.modality.clone();
        let first = series.files.first().cloned();
        let root = self.models_root();
        let device = self.info.body_device;
        let progress = Arc::new(Progress::default());
        progress.set("Preparing");
        self.info.body_job = Some(Job::spawn(progress, move |p| {
            let r = body::estimate(&volume, &modality, device, &root, p).map(|est| BodyDone {
                uid,
                vol,
                est,
                header: first.as_deref().map(body::header_of).unwrap_or_default(),
            });
            (slot, r)
        }));
    }

    /// The *Body estimates* fold of the section, for workspace `slot`.
    fn body_estimates_ui(&mut self, ui: &mut egui::Ui, slot: usize) {
        ui.label(
            egui::RichText::new(
                "Age, sex, weight and height of the adult in this CT, estimated from the image \
                 itself (FennecLens 0.3.0). For research and groups of patients: not for one \
                 patient's care.",
            )
            .small(),
        );
        let uid = self.slots[slot].displayed_uid().map(str::to_string);
        let vol = self.slots[slot]
            .study
            .as_ref()
            .map(|s| Arc::as_ptr(&s.volume) as usize);
        let mut copy: Option<String> = None;
        match &self.info.body[slot] {
            Some(d) if Some(&d.uid) == uid.as_ref() && Some(d.vol) == vol => {
                body_table(ui, &d.est, &d.header);
                ui.horizontal_wrapped(|ui| {
                    ui.weak(format!(
                        "Body region: {}; {:.0} s on {}",
                        d.est.region, d.est.elapsed_secs, d.est.device
                    ));
                    if small_tip_button(ui, "Copy", "Copy the estimates") {
                        copy = Some(body::text(&d.est, Some(&d.header)));
                    }
                });
            }
            Some(_) => {
                ui.weak("The last estimate was of another series: run it again for this one");
            }
            None => {}
        }
        if let Some(t) = copy {
            ui.ctx().copy_text(t);
        }
        let modality = self.slot_modality(slot);
        if body::check_modality(&modality).is_err() {
            ui.weak("Body estimates need a CT");
            return;
        }
        let root = self.models_root();
        let bytes = crate::fennec::lens::download_needed(&root);
        ui.weak(if bytes > 0 {
            format!(
                "Six segmentation models and the estimator, {} to download once. About two \
                 minutes for a chest CT, more for a whole body.",
                models::human_bytes(bytes)
            )
        } else {
            "Weights cached ✔ (about two minutes for a chest CT, more for a whole body)".to_string()
        });
        let mut browse = false;
        ui.collapsing("Options", |ui| {
            device_row(ui, &mut self.info.body_device);
            browse |= models_dir_row(ui, &mut self.models_dir, models::Engine::FennecSeg);
        });
        let (note, warn) = weights_licence(models::Engine::FennecSeg);
        licence_line(ui, note, warn);
        let mut run = false;
        let mut cancel = false;
        match &self.info.body_job {
            Some(job) => cancel = progress_row(ui, &job.progress),
            None => {
                run = tip_button(
                    ui,
                    "▶ Estimate",
                    "Estimate age, sex, weight and height from this CT",
                );
            }
        }
        if browse {
            self.ask_folder("Model folder", |app, dir| {
                app.models_dir = dir.display().to_string();
            });
        }
        jobs::cancel_if(cancel, &self.info.body_job);
        if run {
            self.start_body_estimate(slot);
        }
    }
}

impl ViewerApp {
    /// Start the modality estimate of `slot`'s displayed series.
    fn start_modality_estimate(&mut self, slot: usize) {
        if self.info.modality_job.is_some() {
            return;
        }
        let Some(uid) = self.slots[slot].displayed_uid().map(str::to_string) else {
            return;
        };
        let Some(study) = self.slots[slot].study.as_ref() else {
            return;
        };
        let volume = study.volume.clone();
        let vol = Arc::as_ptr(&volume) as usize;
        let root = self.models_root();
        let device = self.info.body_device;
        let method = if self.info.modality_by_structures {
            crate::autoseg::modality::Method::Structures
        } else {
            crate::autoseg::modality::Method::Values
        };
        let progress = Arc::new(Progress::default());
        progress.set("Preparing");
        self.info.modality_job = Some(Job::spawn(progress, move |p| {
            let r = crate::workflow::totalseg::estimate_modality(&volume, method, device, &root, p)
                .map(|est| ModalityDone { uid, vol, est });
            (slot, r)
        }));
    }

    /// The *Modality by the image* fold, for workspace `slot`.
    fn modality_ui(&mut self, ui: &mut egui::Ui, slot: usize) {
        ui.label(
            egui::RichText::new(
                "Whether the image's values look like a CT's or an MR's, by \
                 TotalSegmentator's five classifiers: a check of the header's Modality, or of a \
                 series whose header says nothing.",
            )
            .small(),
        );
        let uid = self.slots[slot].displayed_uid().map(str::to_string);
        let vol = self.slots[slot]
            .study
            .as_ref()
            .map(|s| Arc::as_ptr(&s.volume) as usize);
        let header = self.slot_modality(slot);
        match &self.info.modality[slot] {
            Some(d) if Some(&d.uid) == uid.as_ref() && Some(d.vol) == vol => {
                let line = crate::workflow::totalseg::modality_line(&d.est, &header);
                if header.trim().is_empty() || header.trim().eq_ignore_ascii_case(d.est.dicom()) {
                    ui.label(line);
                } else {
                    ui.colored_label(theme::warn_color(ui.visuals()), format!("⚠ {line}"));
                }
            }
            Some(_) => {
                ui.weak("The last answer was of another series: ask again for this one");
            }
            None => {}
        }
        ui.checkbox(&mut self.info.modality_by_structures, "By the structures")
            .on_hover_text(
                "For an image whose values were rescaled: the MR total model segments it and the \
                 classifiers read normalised values inside 16 structures (slower; 126 MB of \
                 weights).",
            );
        let root = self.models_root();
        let method = if self.info.modality_by_structures {
            crate::autoseg::modality::Method::Structures
        } else {
            crate::autoseg::modality::Method::Values
        };
        let bytes = crate::workflow::totalseg::modality_download_needed(&root, method);
        if bytes > 0 {
            ui.weak(format!(
                "{} to download once (TotalSegmentator, Apache-2.0)",
                models::human_bytes(bytes)
            ));
        }
        let mut run = false;
        let mut cancel = false;
        match &self.info.modality_job {
            Some(job) => cancel = progress_row(ui, &job.progress),
            None => {
                run = tip_button(
                    ui,
                    "▶ Ask the image",
                    "Estimate the modality from the image values",
                );
            }
        }
        jobs::cancel_if(cancel, &self.info.modality_job);
        if run {
            self.start_modality_estimate(slot);
        }
    }
}

/// The four estimates, each beside the header's value; an answer the
/// estimator would rather not give in the warning colour, with its reason.
fn body_table(ui: &mut egui::Ui, est: &Estimate, header: &HeaderBody) {
    let warn = theme::warn_color(ui.visuals());
    egui::Grid::new("img_info_body_grid")
        .num_columns(3)
        .striped(true)
        .spacing([10.0, 2.0])
        .show(ui, |ui| {
            run_report::head(ui, "");
            run_report::head(ui, "Estimate");
            run_report::head(ui, "Header");
            ui.end_row();
            for r in body::rows(est, Some(header)) {
                ui.label(r.what);
                if r.answered {
                    ui.monospace(&r.estimate);
                } else {
                    ui.label(
                        egui::RichText::new(format!("{} ⚠", r.estimate))
                            .monospace()
                            .color(warn),
                    )
                    .on_hover_text(format!("Unknown: {}", r.why));
                }
                if r.header.is_empty() {
                    ui.weak("-");
                } else {
                    ui.monospace(&r.header);
                }
                ui.end_row();
            }
        });
}

/// One section of the report as a two-column table of property and value,
/// the way every other module lays out a list of facts. A value to look
/// twice at is in the warning colour, with the reason on its tooltip.
fn info_table(ui: &mut egui::Ui, section: &str, rows: &[Row]) {
    let room = value_room(ui, rows.iter().map(|r| r.label.as_str()), 1);
    let warn = theme::warn_color(ui.visuals());
    egui::ScrollArea::horizontal()
        .id_salt(("img_info_scroll", section))
        .show(ui, |ui| {
            egui::Grid::new(("img_info_grid", section))
                .num_columns(2)
                .striped(true)
                .spacing([10.0, 2.0])
                .show(ui, |ui| {
                    for r in rows {
                        ui.label(&r.label);
                        let color = r.note.as_ref().map(|_| warn);
                        value_cell(ui, &r.value, color, room).on_hover_text(match &r.note {
                            Some(n) => format!("{}\n\n{}", r.value, n),
                            None => r.value.clone(),
                        });
                        ui.end_row();
                    }
                });
        });
}

/// How much width a value has, in points, to fit the panel beside its
/// property's name, with `columns` values to a row sharing what is left. A
/// table wider than the panel would hide its values' ends behind a scroll
/// bar.
fn value_room<'a>(ui: &egui::Ui, labels: impl Iterator<Item = &'a str>, columns: usize) -> f32 {
    let color = ui.visuals().text_color();
    let body = egui::TextStyle::Body.resolve(ui.style());
    let painter = ui.painter();
    let label_w = labels
        .map(|l| {
            painter
                .layout_no_wrap(l.to_string(), body.clone(), color)
                .size()
                .x
        })
        .fold(0.0f32, f32::max);
    // The grid's spacing between columns, and a little for the stripe's
    // own margin and the scroll area's.
    let gaps = 10.0 * columns as f32 + 24.0;
    ((ui.available_width() - label_w - gaps) / columns.max(1) as f32).max(40.0)
}

/// One value of a table, in `room` points: a value of several words (a
/// vector, a size with its unit) wraps onto a second line rather than lose
/// a component; a single long token (a UID) is cut from the front instead,
/// keeping the tail it is told apart by. The whole value belongs on the
/// caller's tooltip either way.
fn value_cell(
    ui: &mut egui::Ui,
    value: &str,
    color: Option<egui::Color32>,
    room: f32,
) -> egui::Response {
    let mono = egui::TextStyle::Monospace.resolve(ui.style());
    let char_w = ui
        .painter()
        .layout_no_wrap("0".into(), mono, ui.visuals().text_color())
        .size()
        .x
        .max(1.0);
    let text = if value.contains(char::is_whitespace) {
        value.to_string()
    } else {
        short_to(value, ((room / char_w).floor() as usize).max(6))
    };
    let mut text = egui::RichText::new(text).monospace();
    if let Some(c) = color {
        text = text.color(c);
    }
    // A vertical scope of bounded width is what lets a label wrap inside a
    // grid cell without spilling into the next row.
    ui.vertical(|ui| {
        ui.set_max_width(room);
        ui.add(egui::Label::new(text).wrap())
    })
    .inner
}

/// A long value (a UID, a path) shortened to `max` characters for the
/// panel, from the front; the hover text always carries the whole thing.
fn short_to(v: &str, max: usize) -> String {
    let n = v.chars().count();
    if n <= max {
        return v.to_string();
    }
    let tail: String = v.chars().skip(n - (max - 1)).collect();
    format!("\u{2026}{tail}")
}

fn flatten(r: &ImageInfo) -> Vec<(&str, &str)> {
    r.sections
        .iter()
        .flat_map(|(_, rows)| rows.iter())
        .map(|row| (row.label.as_str(), row.value.as_str()))
        .collect()
}

fn find<'a>(rows: &[(&'a str, &'a str)], label: &str) -> Option<&'a str> {
    rows.iter().find(|(l, _)| *l == label).map(|(_, v)| *v)
}

#[cfg(test)]
mod tests {
    use super::short_to;

    #[test]
    fn a_long_value_is_shortened_from_the_front() {
        // A UID is only ever recognised by its tail; the head is the same
        // organisation root on every one of them.
        let uid = "1.2.826.0.1.3680043.8.498.12345678901234567890123456789012";
        for max in [12, 22, 34] {
            let s = short_to(uid, max);
            assert_eq!(s.chars().count(), max, "{s}");
            assert!(s.starts_with('\u{2026}'));
            assert!(uid.ends_with(s.trim_start_matches('\u{2026}')));
        }
        // Anything that fits is left exactly as it is.
        assert_eq!(short_to("2 x 2 x 2 mm", 12), "2 x 2 x 2 mm");
        assert_eq!(short_to("", 12), "");
    }
}
