//! *Modules ▶ Image generation ▶ Breathing motion*: a 4DCT predicted from
//! the displayed chest CT ([`crate::breathing`], MONAI-Physio's lung motion
//! model), landed as ten CT series of the study in a 4D group, with the
//! CT's structures on every phase.
//!
//! The section has the bones of *Image synthesis* (`synth_win.rs`). What it
//! adds is what the reader has to know: that the result is the average
//! breathing of other patients and not a measurement of this one, said
//! above the button and again beside the numbers, and the cautions of the
//! run in the warning colour. The group lands like any 4DCT, so the phase
//! player, the motion module, propagation and the animated surfaces of
//! *Save ▶ Structures as surfaces* work on it as they are.

use std::collections::BTreeSet;

use crate::breathing::{field::Slip, run, Choices, LobeModel};
use crate::models::Engine as ModelsEngine;
use crate::nn::device::DevicePref;
use crate::sct;

use super::*;

/// The section's glyph and name.
pub(super) const BREATHING: ToolInfo = ToolInfo {
    glyph: "🎞",
    name: "Breathing motion",
};

/// The section's state.
pub(super) struct BreathState {
    pub slot: usize,
    pub lobes: LobeModel,
    /// The phase the CT was taken in, percent.
    pub source_phase: f64,
    /// The series the phase was last read off: another one re-seeds it.
    seeded_for: String,
    pub carry: bool,
    pub file_lobes: bool,
    /// Structures of the active set that move with the lungs.
    pub moves: BTreeSet<String>,
    pub sliding: bool,
    pub device: DevicePref,
    pub result: Option<BreathView>,
}

impl Default for BreathState {
    fn default() -> Self {
        BreathState {
            slot: 0,
            lobes: LobeModel::default(),
            source_phase: Choices::default().source_phase,
            seeded_for: String::new(),
            carry: true,
            file_lobes: true,
            moves: BTreeSet::new(),
            sliding: true,
            device: DevicePref::Auto,
            result: None,
        }
    }
}

/// A finished prediction's numbers as the section shows them.
pub(super) struct BreathView {
    pub slot: usize,
    pub status: String,
    /// Where the files are (shown on hover: a path does not wrap).
    pub dir: String,
    pub cautions: Vec<String>,
    pub excursions: Vec<run::Excursion>,
}

/// What a finished run hands to the interface thread.
pub(super) struct BreathDone {
    outcome: run::Outcome,
    source_uid: String,
    dir: String,
}

/// What the section's buttons asked for this frame.
#[derive(Default)]
struct Asked {
    run: bool,
    cancel: bool,
    browse: bool,
}

impl ViewerApp {
    /// The phase the displayed series is of its 4D group, percent.
    fn displayed_phase(&self, slot: usize) -> Option<f64> {
        let uid = self.slots[slot].displayed_uid()?;
        let st = self.slots[slot].study.as_ref()?;
        st.fourd_groups
            .iter()
            .filter(|g| !g.dissolved)
            .flat_map(|g| &g.members)
            .find(|m| m.series_uid == uid && m.role == fourd::Role::Phase)
            .and_then(|m| m.percent)
            .map(f64::from)
    }

    /// Snapshot the section and run the prediction on a worker thread.
    pub(super) fn start_breathing(&mut self) {
        if self.breath_job.is_some() {
            return;
        }
        let slot = self.breath.slot;
        let Some(study) = self.slots[slot].study.as_ref() else {
            return;
        };
        let Some(source) = study.series.get(study.active_series).cloned() else {
            return;
        };
        let volume = study.volume.clone();
        let moves: Vec<String> = self.breath.moves.iter().cloned().collect();
        let mut req = run::Request {
            lobes: self.breath.lobes,
            choices: Choices {
                source_phase: self.breath.source_phase,
                slip: self.breath.sliding.then(Slip::default),
                ..Choices::default()
            },
            device: self.breath.device,
            file_lobes: self.breath.file_lobes,
            ..run::Request::new(sct::next_series_number(study))
        };
        // The worker makes the masks, from a copy of the CT's own structures.
        let carry = self.breath.carry;
        let drawn = run::drawn_on(study, &source, &volume.frame_of_reference_uid);
        let root = self.models_root();
        let out_root = sct::default_out_root();
        self.persist_settings();
        self.breath.result = None;
        let progress = Arc::new(Progress::default());
        progress.set("Preparing");
        self.breath_job = Some(Job::spawn(progress, move |p| {
            let mut go = || {
                let none: &[String] = &[];
                let wanted = (!carry).then_some(none);
                req.structures = run::carries(&drawn, &source, &volume.grid(), wanted, &moves)?;
                if req.lobes == LobeModel::Drawn {
                    req.given = Some(run::drawn_lobes(&drawn, &source, &volume)?);
                }
                let outcome = run::predict(&volume, &source, &req, &root, &out_root, p)?;
                Ok(BreathDone {
                    outcome,
                    dir: out_root.join(&source.study_uid).display().to_string(),
                    source_uid: source.uid.clone(),
                })
            };
            (slot, go())
        }));
    }

    /// A run finished: the phases, their structure sets and the 4D group
    /// join the source's study. The displayed series stays.
    pub(super) fn on_breathing_done(&mut self, slot: usize, done: BreathDone) {
        let BreathDone {
            outcome,
            source_uid,
            dir,
        } = done;
        let summary = run::summary(&outcome);
        let Some(dest) = self.slots[slot]
            .study
            .as_mut()
            .filter(|st| st.series.iter().any(|s| s.uid == source_uid))
        else {
            // The workspace moved on; the files are written all the same.
            self.notice = Some(format!(
                "The predicted phases were written to {dir}, but their workspace no longer \
                 holds the CT: add the folder with File ▶ Add DICOM folder."
            ));
            return;
        };
        let had_sets = !dest.structure_sets.is_empty();
        let notes = loader::merge_study(dest, outcome.study);
        dest.warnings.extend(notes);
        if !had_sets {
            let n = dest.structure_sets.first().map_or(0, |ss| ss.rois.len());
            self.slots[slot].active_structs = 0;
            self.slots[slot].roi_visible = vec![true; n];
        }
        self.settings_gen += 1;
        self.breath.result = Some(BreathView {
            slot,
            status: format!("✔ {summary}"),
            dir,
            cautions: outcome.cautions,
            excursions: outcome.excursions,
        });
    }

    /// The *Breathing motion* section of the Image generation module, on
    /// the module's workspace.
    pub(super) fn breathing_tool(&mut self, ui: &mut egui::Ui) {
        let mut asked = Asked::default();
        self.breathing_body(ui, &mut asked);
        if asked.browse {
            self.ask_folder("Model folder", |app, dir| {
                app.models_dir = dir.display().to_string();
            });
        }
        cancel_if(asked.cancel, &self.breath_job);
        if asked.run {
            self.start_breathing();
        }
    }

    fn breathing_body(&mut self, ui: &mut egui::Ui, asked: &mut Asked) {
        let slot = self.breath.slot;
        let shown = self.slots[slot].displayed_uid().unwrap_or("").to_string();
        let phase = self.displayed_phase(slot);
        let rois = self.active_roi_names(slot);
        let fits = self.slots[slot]
            .study
            .as_ref()
            .and_then(|st| st.series.get(st.active_series))
            .is_some_and(|s| run::accepts(s).is_ok());
        let root = self.models_root();
        let s = &mut self.breath;
        ui.label(
            "Ten breathing phases from one chest CT: a lung model fitted to the five lobes, \
             moved as MONAI-Physio's network learned from eleven patients.",
        );
        ui.label(
            egui::RichText::new(
                "Predicted, not acquired: the average breathing of other patients. It does not \
                 replace a 4DCT and is not for margins.",
            )
            .small()
            .color(warn_color(ui.visuals())),
        );
        if !fits {
            ui.weak("Show a chest CT in Hounsfield units first.");
            return;
        }
        // ---- the CT ------------------------------------------------------
        if s.seeded_for != shown {
            s.source_phase = phase.unwrap_or(Choices::default().source_phase);
            s.seeded_for = shown;
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("Phase of this CT:");
            ui.add(
                egui::DragValue::new(&mut s.source_phase)
                    .range(0.0..=100.0)
                    .speed(1.0)
                    .suffix(" %"),
            )
            .tip("Phase the CT was taken in. 0 is full inhale, 50 full exhale");
            if phase.is_none() {
                ui.weak("70 % suits a free-breathing CT");
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label("Lobes from:");
            egui::ComboBox::from_id_salt("breath_lobes")
                .selected_text(s.lobes.label())
                .width(200.0)
                .show_ui(ui, |ui| {
                    for m in LobeModel::ALL {
                        ui.selectable_value(&mut s.lobes, m, m.label());
                    }
                });
        });
        // ---- structures --------------------------------------------------
        ui.checkbox(&mut s.carry, "Carry the CT's structures onto every phase");
        ui.checkbox(&mut s.file_lobes, "The lobes as structures of every phase");
        s.moves.retain(|n| rois.contains(n));
        if !rois.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.label("Moves with the lungs:");
                let text = match s.moves.len() {
                    0 => "the lobes only".to_string(),
                    _ => s.moves.iter().cloned().collect::<Vec<_>>().join(", "),
                };
                egui::ComboBox::from_id_salt("breath_moves")
                    .selected_text(text)
                    .width(200.0)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show_ui(ui, |ui| {
                        for r in &rois {
                            let mut on = s.moves.contains(r);
                            if ui.checkbox(&mut on, r).changed() {
                                if on {
                                    s.moves.insert(r.clone());
                                } else {
                                    s.moves.remove(r);
                                }
                            }
                        }
                    })
                    .response
                    .on_hover_text("Tick a lung tumour, or it may stand still");
            });
        }
        ui.checkbox(&mut s.sliding, "The lungs slide along the chest wall")
            .on_hover_text("Off, ribs and spine move along with the lungs");
        // ---- cost --------------------------------------------------------
        let bytes = run::download_needed(s.lobes, &root);
        ui.weak(format!(
            "A minute or two; ten CT series are written.{}",
            if bytes > 0 {
                format!(" {} to download once.", models::human_bytes(bytes))
            } else {
                " Weights cached ✔".to_string()
            }
        ));
        ui.separator();
        ui.collapsing("Options", |ui| {
            device_row(ui, &mut s.device);
            asked.browse |= models_dir_row(ui, &mut self.models_dir, ModelsEngine::LungMotion);
        });
        ui.separator();
        let (note, warn) = weights_licence(ModelsEngine::LungMotion);
        licence_line(ui, note, warn);
        ui.separator();
        match &self.breath_job {
            Some(job) => asked.cancel |= progress_row(ui, &job.progress),
            None => {
                asked.run |= tip_button(ui, "▶ Predict breathing", "Make the ten phases");
            }
        }
        if let Some(v) = self.breath.result.as_ref().filter(|v| v.slot == slot) {
            ui.weak(&v.status)
                .on_hover_text(format!("Written to {}", v.dir));
            for c in &v.cautions {
                ui.label(
                    egui::RichText::new(c)
                        .small()
                        .color(warn_color(ui.visuals())),
                );
            }
            if !v.excursions.is_empty() {
                egui::CollapsingHeader::new("Predicted motion, peak to peak")
                    .default_open(true)
                    .show(ui, |ui| {
                        egui::Grid::new("breath_excursions")
                            .num_columns(2)
                            .striped(true)
                            .show(ui, |ui| {
                                for e in &v.excursions {
                                    ui.label(&e.name);
                                    ui.label(format!("{:.1} mm", e.mm));
                                    ui.end_row();
                                }
                            });
                        if v.excursions.iter().any(|e| e.mm < 0.05) {
                            ui.weak(
                                "0.0 mm: outside the lobes, so it stands still. If it should \
                                 move, a tumour say, tick it under Moves with the lungs and \
                                 predict again.",
                            );
                        }
                    });
            }
        }
    }
}
