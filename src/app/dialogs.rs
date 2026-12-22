//! Modal and floating dialogs: auto-segmentation setup and results, the
//! synthetic study generator, the folder anonymizer and the DICOM exporter.

use super::*;

impl ViewerApp {
    // -- Auto-segmentation (every automatic model of the `zoo` registry) ---
    /// Open the tool window for auto-segmenting the given slot.
    pub(super) fn open_autoseg_dialog(&mut self, slot: usize) {
        if !self.slots[slot].has_volume() {
            return;
        }
        match &mut self.autoseg_dialog {
            // Re-target an open window unless it is busy with the other slot.
            Some(d) if self.autoseg_job.is_none() => d.slot = slot,
            Some(_) => {}
            None => {
                let model = zoo::AutoModel::default_for(&self.slot_modality(slot));
                self.autoseg_dialog = Some(AutosegDialog {
                    slot,
                    model,
                    total: autoseg::Variant::Fast3mm,
                    device: autoseg::DevicePref::Auto,
                    parts: vec![true; model.part_names().len()],
                    output: ToolOutput {
                        set: self.default_set_target(slot),
                        ..ToolOutput::default()
                    },
                    ts: TsChoices::default(),
                });
            }
        }
    }

    // -- Modals -----------------------------------------------------------
    pub(super) fn modals(&mut self, ctx: &egui::Context) {
        self.pass_raise_requests(ctx);
        self.generator_window(ctx);
        self.testdata_window(ctx);
        self.posture_window(ctx);
        self.save_image_window(ctx);
        self.anonymize_window(ctx);
        self.models_window(ctx);
        self.pacs_window(ctx);
        self.pacs_save_window(ctx);
        self.export_window(ctx);
        self.rename_window(ctx);
        self.project_window(ctx);
        self.workflow_editor_window(ctx);
        self.picker_window(ctx);
        if let Some(msg) = self.notice.clone() {
            egui::Window::new("Done")
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label(&msg);
                    ui.add_space(8.0);
                    if ui.button("OK").clicked() {
                        self.notice = None;
                    }
                });
        }
        if let Some(err) = self.error.clone() {
            egui::Window::new("Error")
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.label(&err);
                    ui.add_space(8.0);
                    if ui.button("OK").clicked() {
                        self.error = None;
                    }
                });
        }
    }

    /// The *Auto-segmentation* section of the Structure auto tools module:
    /// the model, its options, compute device and model folder, then the
    /// run - whose progress replaces the button.
    pub(super) fn autoseg_section(&mut self, ui: &mut egui::Ui) {
        self.open_autoseg_dialog(self.auto.slot);
        let group = self.displayed_group(self.auto.slot);
        let modality = self
            .autoseg_dialog
            .as_ref()
            .map(|d| self.slot_modality(d.slot))
            .unwrap_or_default();
        let root = self.models_root();
        let Some(d) = &mut self.autoseg_dialog else {
            return;
        };
        let running = self
            .autoseg_job
            .as_ref()
            .filter(|_| self.autoseg_slot == d.slot);
        let idle = running.is_none();
        let mut run = false;
        let mut browse = false;
        let mut cancel = false;
        let all = zoo::AutoModel::all();
        ui.label(format!(
            "Segments the scan with one of {} automatic models - TotalSegmentator's CT, \
             MR, task and licensed models, MRSegmentator, the nnU-Net v1 tumour models, \
             lungmask, MONAI's whole-body SegResNet, CT-FM, VISTA-3D, NV-Segment-CTMR and \
             your own nnU-Net models - re-implemented natively in Rust.",
            all.len()
        ));
        ui.separator();
        // The `total` CT family is one entry with its own three choices
        // below; every other model is an entry of its own, under its group.
        let total_ct = d.model.total_variant().is_some();
        ui.horizontal(|ui| {
            ui.label("Model:");
            let shown = if total_ct {
                "TotalSegmentator CT, 117 structures".to_string()
            } else {
                format!(
                    "{} ({})",
                    d.model.label(),
                    structures(d.model.classes().len())
                )
            };
            ui.add_enabled_ui(idle, |ui| {
                egui::ComboBox::from_id_salt("autoseg_model")
                    .selected_text(shown)
                    .height(480.0)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(total_ct, "TotalSegmentator CT, 117 structures")
                            .clicked()
                        {
                            d.model = zoo::AutoModel::Nn(d.total.task());
                        }
                        let mut heading = "";
                        for m in &all {
                            if m.total_variant().is_some() {
                                continue;
                            }
                            if m.group() != heading {
                                heading = m.group();
                                ui.label(egui::RichText::new(heading).weak().small());
                            }
                            let text = format!(
                                "{} ({}, {})",
                                m.label(),
                                m.modality().label(),
                                structures(m.classes().len())
                            );
                            if ui
                                .selectable_label(*m == d.model, text)
                                .on_hover_text(m.detail())
                                .clicked()
                            {
                                d.model = *m;
                            }
                        }
                    });
            });
        });
        // The choice just made in the list decides what follows; the value
        // read before it would put the `total` task back over another pick.
        let total_ct = d.model.total_variant().is_some();
        if total_ct {
            // The variant is one value, shown as three choices: the
            // weights' generation, the resolution, and (v3 only) the
            // network size.
            let (mut gen, mut res, mut small) = split_variant(d.total);
            ui.horizontal_wrapped(|ui| {
                ui.label("Weights:");
                for (g, name, hint) in [
                    (
                        autoseg::Generation::V2,
                        "v2",
                        "TotalSegmentator 'total' (2023, default)",
                    ),
                    (
                        autoseg::Generation::V3,
                        "v3",
                        "TotalSegmentator 'total_v3' (retrained)",
                    ),
                ] {
                    if ui
                        .add_enabled(idle, egui::RadioButton::new(gen == g, name))
                        .on_hover_text(hint)
                        .clicked()
                    {
                        gen = g;
                    }
                }
            });
            for (r, name, hint) in [
                (Res::Fast3, "3 mm - fast", "One model, good on any CPU"),
                (
                    Res::High15,
                    "1.5 mm - high quality",
                    "Best quality, slow without a GPU",
                ),
                (Res::Preview6, "6 mm - preview", "Coarse, very fast"),
            ] {
                let variant = join_variant(gen, r, small);
                let need = zoo::AutoModel::Nn(variant.task()).download_needed_with(
                    None,
                    &d.ts
                        .task_options(&zoo::AutoModel::Nn(variant.task()))
                        .unwrap_or_default(),
                    &root,
                );
                if ui
                    .add_enabled(
                        idle,
                        egui::RadioButton::new(
                            res == r,
                            format!("{name}  ({})", download_note(need)),
                        ),
                    )
                    .on_hover_text(hint)
                    .clicked()
                {
                    res = r;
                }
            }
            if gen == autoseg::Generation::V3 {
                ui.add_enabled(
                    idle && res != Res::Preview6,
                    egui::Checkbox::new(&mut small, "small network (residual encoder)"),
                )
                .on_hover_text("Smaller, faster network");
            }
            d.total = join_variant(gen, res, small);
            d.model = zoo::AutoModel::Nn(d.total.task());
        } else {
            ui.weak(d.model.detail());
            let need = d.model.download_needed_with(
                Some(&d.parts),
                &d.ts.task_options(&d.model).unwrap_or_default(),
                &root,
            );
            ui.weak(format!(
                "{} · {} · {}",
                d.model.family().label(),
                d.model.licence().name(),
                download_note(need)
            ));
        }
        let names = d.model.part_names();
        if d.parts.len() != names.len() {
            d.parts = vec![true; names.len()];
        }
        if !names.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.label("Sub-models:");
                for (on, name) in d.parts.iter_mut().zip(&names) {
                    ui.add_enabled(idle, egui::Checkbox::new(on, name.as_str()));
                }
            });
        }
        if !modality.is_empty() && !d.model.modality().accepts(&modality) {
            ui.colored_label(
                warn_color(ui.visuals()),
                format!(
                    "⚠ This model was trained on {}; the displayed series is {modality}.",
                    d.model.modality().label()
                ),
            );
        }
        if d.model.licence().needs_licence_number() {
            ui.colored_label(
                warn_color(ui.visuals()),
                "⚠ Licensed weights: free with a TotalSegmentator licence number for \
                 non-commercial use; commercial use needs a paid licence.",
            );
        } else if d.model.licence().research_only() {
            ui.colored_label(
                warn_color(ui.visuals()),
                format!(
                    "⚠ Weights under {}: non-commercial use only.",
                    d.model.licence().name()
                ),
            );
        }
        // What the result becomes is asked in the results window, with the
        // organs; how far the run reaches has to be known now.
        scope_row(ui, &mut d.output.phases, group.as_ref());
        ui.separator();
        let ts_ok = egui::CollapsingHeader::new("TotalSegmentator options")
            .id_salt("autoseg_ts_options")
            .show(ui, |ui| ts_rows(ui, &mut d.ts, &d.model, idle))
            .body_returned
            .unwrap_or_else(|| d.ts.task_options(&d.model).is_ok());
        ui.collapsing("Options", |ui| {
            device_row(ui, &mut d.device);
            browse = models_root_row(ui, &mut self.models_dir);
        });
        ui.separator();
        licence_line(
            ui,
            &format!(
                "Weights: {} ({}), {}.",
                d.model.label(),
                d.model.licence().name(),
                d.model.weights_origin()
            ),
            !d.model.licence().open(),
        );
        ui.separator();
        match running {
            Some(job) => cancel = progress_row(ui, &job.progress),
            None => {
                ui.horizontal_wrapped(|ui| {
                    let can_run = (d.parts.is_empty() || d.parts.iter().any(|p| *p)) && ts_ok;
                    if enabled_tip_button(
                        ui,
                        can_run,
                        "▶ Segment",
                        if d.output.phases {
                            "Run on every phase"
                        } else {
                            "Run on the whole volume"
                        },
                    ) {
                        run = true;
                    }
                });
            }
        }
        if browse {
            self.ask_folder("Model folder", |app, dir| {
                app.models_dir = dir.display().to_string();
            });
        }
        cancel_if(cancel, &self.autoseg_job);
        if run {
            self.start_autoseg();
        }
        // *Add* of the last result, its structures still being made on a
        // worker: the same progress row, whose Cancel files nothing.
        if let Some(job) = self
            .autoseg_apply_job
            .as_ref()
            .filter(|_| self.autoseg_apply_slot == self.auto.slot)
        {
            ui.separator();
            let cancel = progress_row(ui, &job.progress);
            cancel_if(cancel, &self.autoseg_apply_job);
        }
        // A finished run waits here for its structures to be picked. It
        // unfolds when the run lands, and goes once they are added.
        if self.autoseg_pending.is_some() {
            ui.separator();
            let reveal = std::mem::take(&mut self.auto.reveal_results);
            egui::CollapsingHeader::new(egui::RichText::new("Results").strong())
                .id_salt("autoseg_results")
                .default_open(true)
                .open(reveal.then_some(true))
                .show(ui, |ui| self.autoseg_results_fold(ui));
        }
    }

    /// The *Results* fold at the end of the automatic-segmentation section,
    /// there while a finished run waits: which of the structures it found to
    /// keep, and what they become. *Add* or *Discard* folds it away.
    fn autoseg_results_fold(&mut self, ui: &mut egui::Ui) {
        let Some(slot) = self.autoseg_pending.as_ref().map(|p| p.slot) else {
            return;
        };
        let sets = self.structure_set_labels(slot);
        // One *Add* at a time: the previous result is still being filed.
        let adding = self.autoseg_apply_job.is_some();
        // The unit in the column's head, so the cells stay narrow.
        let mean_head = if self.slot_modality(slot).trim().eq_ignore_ascii_case("CT") {
            "Mean, HU"
        } else {
            "Mean"
        };
        let mut save_stats = false;
        let Some(p) = &mut self.autoseg_pending else {
            return;
        };
        let mut close_clicked = false;
        let mut apply_clicked = false;
        let n_phases = p.phases.len();
        let vol_bytes = p
            .phases
            .first()
            .map(|(info, _)| info.grid.dims.iter().product::<usize>())
            .unwrap_or(0);
        let (device, elapsed) = p
            .phases
            .first()
            .map(|(_, r)| {
                (
                    r.device.clone(),
                    p.phases.iter().map(|(_, r)| r.elapsed_secs).sum(),
                )
            })
            .unwrap_or((String::new(), 0.0));
        let group = p.phases.first().and_then(|(info, _)| info.group.clone());
        // What the run was, as a table like every other block that
        // reports one.
        let mut facts = vec![("Workspace", SLOT_NAMES[p.slot].to_string())];
        if let Some(g) = &group {
            facts.push(("Phases", format!("{n_phases} of {g}")));
        }
        facts.extend([
            ("Structures", p.organs.len().to_string()),
            ("Device", device.clone()),
            ("t, s", format!("{elapsed:.0}")),
        ]);
        run_report::facts(ui, "autoseg_facts", &facts);
        for note in p.phases.iter().flat_map(|(_, r)| r.notes.iter()) {
            ui.colored_label(warn_color(ui.visuals()), format!("⚠ {note}"));
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui.small_button("All").clicked() {
                p.selected.iter_mut().for_each(|s| *s = true);
            }
            if ui.small_button("None").clicked() {
                p.selected.iter_mut().for_each(|s| *s = false);
            }
            let n_sel = p.selected.iter().filter(|s| **s).count();
            ui.weak(format!(
                "{} selected · ≈ {} MB of masks{}",
                n_sel,
                n_sel * vol_bytes * n_phases / 1_000_000,
                if n_phases > 1 { " over all phases" } else { "" }
            ));
        });
        egui::ScrollArea::vertical()
            .max_height(320.0)
            .show(ui, |ui| {
                // A grid, so the volumes line up in a column and the
                // large and the suspiciously small are found by
                // scanning rather than by reading.
                egui::Grid::new("autoseg_organs")
                    .num_columns(5)
                    .striped(true)
                    .spacing([8.0, 2.0])
                    .show(ui, |ui| {
                        run_report::head(ui, "");
                        run_report::head(ui, "");
                        run_report::head(ui, "Structure");
                        run_report::head(
                            ui,
                            if n_phases > 1 {
                                "Volume (mean)"
                            } else {
                                "Volume"
                            },
                        );
                        run_report::head(ui, mean_head);
                        ui.end_row();
                        for (organ, sel) in p.organs.iter().zip(p.selected.iter_mut()) {
                            ui.checkbox(sel, "")
                                .named_with(|| format!("Keep {}", organ.name));
                            let (rect, _) =
                                ui.allocate_exact_size(egui::vec2(12.0, 12.0), Sense::hover());
                            ui.painter().rect_filled(
                                rect,
                                2.0,
                                Color32::from_rgb(organ.color[0], organ.color[1], organ.color[2]),
                            );
                            let tg = zoo::tg263_name(organ.name);
                            match (&tg, p.tg263) {
                                (Some(t), true) => {
                                    ui.label(t).on_hover_text(organ.name);
                                }
                                _ => {
                                    ui.label(organ.name);
                                }
                            }
                            ui.monospace(format!("{:.2} cm³", organ.cm3));
                            // The mean value inside, over the phases that
                            // have the structure; marked where it reaches
                            // the image's edge.
                            let (mut sum, mut n, mut edge) = (0.0, 0usize, false);
                            for (_, r) in &p.phases {
                                if let Some(s) = r
                                    .statistics
                                    .iter()
                                    .find(|s| s.name == organ.name && s.volume > 0.0)
                                {
                                    sum += s.intensity;
                                    n += 1;
                                    edge |= s.touches_border;
                                }
                            }
                            if n == 0 {
                                ui.weak("-");
                            } else {
                                let text = format!(
                                    "{:.0}{}",
                                    sum / n as f64,
                                    if edge { " *" } else { "" }
                                );
                                let l = ui.monospace(text);
                                if edge {
                                    l.on_hover_text(
                                        "Reaches within three voxels of the image's edge: \
                                         possibly cut off. TotalSegmentator's statistics give \
                                         such a structure zeros unless asked to include it.",
                                    );
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.label("Statistics:");
            egui::ComboBox::from_id_salt("autoseg_stats_agg")
                .selected_text(p.stats.aggregation.key())
                .width(70.0)
                .show_ui(ui, |ui| {
                    for a in [
                        autoseg::stats::Aggregation::Mean,
                        autoseg::stats::Aggregation::Median,
                    ] {
                        ui.selectable_value(&mut p.stats.aggregation, a, a.key());
                    }
                })
                .response
                .tip("The value given per structure: TotalSegmentator's --stats_aggregation.");
            let mut incomplete = !p.stats.exclude_at_border;
            if ui
                .checkbox(&mut incomplete, "edge structures too")
                .on_hover_text(
                    "--stats_include_incomplete: figures for structures that reach the \
                     image's edge, which otherwise get zeros",
                )
                .changed()
            {
                p.stats.exclude_at_border = !incomplete;
            }
            ui.checkbox(&mut p.stats.extra, "extra figures")
                .on_hover_text(
                    "--statistics_extra: voxel count, standard deviation, minimum, maximum, \
                 centroid and bounding box (voxel indices of the series)",
                );
            ui.checkbox(&mut p.stats.normalized, "values scaled to 0-1")
                .on_hover_text(
                    "statistics_normalized_intensities: the whole image scaled to 0-1 by its own \
                     minimum and maximum first, for images whose values have no fixed scale, \
                     such as MR",
                );
            if ui
                .add_enabled(n_phases == 1, egui::Button::new("💾 Save statistics.json"))
                .on_hover_text(
                    "Every structure of the model, its volume (mm³) and value, as \
                     TotalSegmentator's statistics.json",
                )
                .on_disabled_hover_text("For a run on one series")
                .clicked()
            {
                save_stats = true;
            }
        });
        ui.checkbox(&mut p.tg263, "Name structures by AAPM TG-263")
            .on_hover_text("Use standard names (Kidney_L, Lung_RUL, ...)");
        output_rows(
            ui,
            &mut p.output,
            &sets,
            group.is_some(),
            "Auto-segmentation",
        );
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let n_sel = p.selected.iter().filter(|s| **s).count();
            let verb = match p.output.kind {
                OutputKind::Segments => format!("Add {n_sel} segment(s)"),
                OutputKind::Structures => format!("Add {n_sel} structure(s)"),
                OutputKind::Both => format!("Add {n_sel} segment(s) and structure(s)"),
            };
            if ui
                .add_enabled(n_sel > 0 && !adding, egui::Button::new(verb))
                .clicked()
            {
                apply_clicked = true;
            }
            if ui.button("Discard").clicked() {
                close_clicked = true;
            }
        });
        if let Some(p) = &self.autoseg_pending {
            self.autoseg_pending_tg263 = p.tg263;
        }
        if save_stats {
            self.save_autoseg_statistics();
        }
        if apply_clicked && !close_clicked {
            self.apply_autoseg_selection();
        } else if close_clicked {
            self.autoseg_pending = None;
        }
    }

    /// Built-in synthetic test-data generator: pick an output folder, tweak
    /// the phantom parameters and write a complete RT study.
    pub(super) fn generator_window(&mut self, ctx: &egui::Context) {
        if !self.gen_open {
            return;
        }
        let running = self.gen_job.is_some();
        let mut open = true;
        let mut do_generate = false;
        let mut browse = false;
        let mut reset_dir = false;
        let mut reset_params = false;

        detach::tool_window(
            ctx,
            "generator",
            "📐 Generate synthetic RT test study",
            &mut open,
            detach::WinOpts::default(),
            |ui| {
                ui.set_max_width(560.0);
                ui.label(
                    "Writes a self-contained test study: 40-slice CT water phantom with a \
                     spherical target and a cord, matching RTSTRUCT contours, a Gaussian \
                     RTDOSE and a two-beam proton RTPLAN.",
                );
                ui.add_space(6.0);

                ui.label(egui::RichText::new("Output folder").strong());
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.gen_dir)
                            .desired_width(360.0)
                            .hint_text("folder to write the DICOM files into"),
                    );
                    if ui.button("📂 Browse").clicked() {
                        browse = true;
                    }
                    if tip_button(ui, "↺", "Reset the folder") {
                        reset_dir = true;
                    }
                });
                ui.weak(format!(
                    "Files: {}",
                    gen_test_data::output_summary(&self.gen_params)
                ));

                ui.add_space(6.0);
                ui.label(egui::RichText::new("Phantom").strong());
                egui::Grid::new("gen_params_grid")
                    .num_columns(2)
                    .spacing([8.0, 4.0])
                    .show(ui, |ui| {
                        ui.label("Dose peak (Gy)")
                            .on_hover_text("Also the prescription dose");
                        ui.add(
                            egui::DragValue::new(&mut self.gen_params.peak)
                                .speed(0.5)
                                .range(0.1..=200.0),
                        );
                        ui.end_row();

                        ui.label("Target Y shift (mm)")
                            .on_hover_text("Moves the target and dose peak");
                        ui.add(
                            egui::DragValue::new(&mut self.gen_params.target_shift_y)
                                .speed(0.5)
                                .range(-60.0..=60.0),
                        );
                        ui.end_row();

                        ui.label("Phantom shift X / Y (mm)")
                            .on_hover_text("Shifts the whole phantom");
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::DragValue::new(&mut self.gen_params.shift_x)
                                    .speed(0.5)
                                    .range(-60.0..=60.0),
                            );
                            ui.add(
                                egui::DragValue::new(&mut self.gen_params.shift_y)
                                    .speed(0.5)
                                    .range(-60.0..=60.0),
                            );
                        });
                        ui.end_row();

                        ui.label("Plan label");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.gen_params.plan_label)
                                .desired_width(160.0)
                                .char_limit(16),
                        );
                        ui.end_row();

                        ui.label("REG translation (mm)")
                            .on_hover_text("Translation in the REG object");
                        ui.horizontal(|ui| {
                            for v in &mut self.gen_params.reg_shift {
                                ui.add(egui::DragValue::new(v).speed(0.5).range(-100.0..=100.0));
                            }
                        });
                        ui.end_row();
                    });
                ui.checkbox(
                    &mut self.gen_params.extras,
                    "Also write DX, RTIMAGE, REG and RTRECORD objects",
                );
                ui.checkbox(
                    &mut self.gen_load_after,
                    "Load the study into workspace A when done",
                );

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if running {
                        ui.spinner();
                        if let Some(job) = &self.gen_job {
                            ui.label(job.progress.get());
                        }
                    } else {
                        if ui
                            .add(egui::Button::new("⚙ Generate"))
                            .on_hover_text("Overwrites files of the same name")
                            .clicked()
                        {
                            do_generate = true;
                        }
                        if ui.button("Defaults").clicked() {
                            reset_params = true;
                        }
                    }
                });
                if let Some(msg) = &self.gen_result {
                    ui.add_space(4.0);
                    ui.label(msg);
                }
            },
        );

        self.gen_open = open;
        if browse {
            self.ask_folder("Select an output folder for the test data", |app, dir| {
                app.gen_dir = dir.display().to_string();
            });
        }
        if reset_dir {
            self.gen_dir = gen_test_data::default_output_dir().display().to_string();
        }
        if reset_params {
            self.gen_params = GenParams::default();
        }
        if do_generate {
            self.start_generate();
        }
    }

    /// The anonymizer tool window: pick a folder, scan it, review every
    /// identifying tag (current values, proposed replacement - editable),
    /// then rewrite the files.
    pub(super) fn anonymize_window(&mut self, ctx: &egui::Context) {
        if !self.anon_open {
            return;
        }
        // Poll background jobs.
        match poll_job(&mut self.anon_scan_job, ctx, "Scan", &mut self.error) {
            Some(Ok(mut scan)) => {
                if self.anon_out.trim().is_empty() {
                    self.anon_out = format!("{}_anon", scan.root.display());
                }
                scan.warnings.truncate(8);
                self.anon_scan = Some(scan);
            }
            Some(Err(e)) => self.error = Some(format!("{e:#}")),
            None => {}
        }
        match poll_job(&mut self.anon_apply_job, ctx, "Anonymize", &mut self.error) {
            Some(Ok(n)) => {
                let dest = if self.anon_in_place {
                    "in place".to_string()
                } else {
                    format!("into {}", self.anon_out.trim())
                };
                self.anon_result = Some(format!("✔ {n} file(s) anonymized {dest}"));
            }
            Some(Err(e)) => self.error = Some(format!("{e:#}")),
            None => {}
        }

        let busy = self.anon_scan_job.is_some() || self.anon_apply_job.is_some();
        let mut open = true;
        let mut browse_in = false;
        let mut browse_out = false;
        let mut do_scan = false;
        let mut do_apply = false;

        detach::tool_window(
            ctx,
            "anonymize",
            "🔏 Anonymize DICOM folder",
            &mut open,
            detach::WinOpts::size(780.0, 560.0),
            |ui| {
                ui.label(
                    "Scans a folder, shows every identifying tag with its current values \
                     and a proposed replacement (editable), then rewrites the files. \
                     UIDs are regenerated consistently across all files, so series, \
                     structure-set, plan and dose references stay linked.",
                );
                ui.add_space(6.0);

                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("DICOM folder").strong());
                    ui.add(
                        egui::TextEdit::singleline(&mut self.anon_dir)
                            .desired_width(420.0)
                            .hint_text("folder to scan (recursively)"),
                    );
                    if ui.button("📂 Browse").clicked() {
                        browse_in = true;
                    }
                    if ui
                        .add_enabled(!busy, egui::Button::new("🔍 Scan"))
                        .clicked()
                    {
                        do_scan = true;
                    }
                });

                if let Some(job) = &self.anon_scan_job {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(job.progress.get());
                    });
                }

                if let Some(scan) = &mut self.anon_scan {
                    let mods = scan
                        .modalities
                        .iter()
                        .map(|(m, n)| format!("{m} {n}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    ui.weak(format!(
                        "{} DICOM file(s) ({mods}) - {} unique UID(s), {} private element(s)",
                        scan.files.len(),
                        scan.uid_count,
                        scan.private_count
                    ));
                    for w in &scan.warnings {
                        ui.colored_label(warn_color(ui.visuals()), format!("⚠ {w}"));
                    }
                    ui.add_space(4.0);

                    // ---- findings table ----
                    egui::ScrollArea::vertical()
                        .max_height(detach::room_height(ui) - 130.0)
                        .show(ui, |ui| {
                            egui::Grid::new("anon_grid")
                                .num_columns(3)
                                .striped(true)
                                .spacing([10.0, 3.0])
                                .show(ui, |ui| {
                                    ui.label(egui::RichText::new("Tag").strong());
                                    ui.label(egui::RichText::new("Current value(s)").strong());
                                    ui.label(egui::RichText::new("New value").strong());
                                    ui.end_row();
                                    for f in &mut scan.findings {
                                        let label = format!(
                                            "({:04X},{:04X}) {}",
                                            f.tag.group(),
                                            f.tag.element(),
                                            f.name
                                        );
                                        ui.checkbox(&mut f.enabled, label)
                                            .on_hover_text(format!("In {} file(s)", f.n_files));
                                        let shown = f
                                            .values
                                            .iter()
                                            .map(|v| {
                                                if v.is_empty() {
                                                    "«empty»"
                                                } else {
                                                    v.as_str()
                                                }
                                            })
                                            .collect::<Vec<_>>()
                                            .join("  |  ");
                                        let extra = f.n_values.saturating_sub(f.values.len());
                                        let txt = if extra > 0 {
                                            format!("{shown}  (+{extra} more)")
                                        } else {
                                            shown
                                        };
                                        ui.add(
                                            egui::Label::new(egui::RichText::new(txt).weak())
                                                .truncate(),
                                        )
                                        .on_hover_text(f.values.join("\n"));
                                        ui.horizontal(|ui| {
                                            ui.add_enabled(
                                                f.enabled,
                                                egui::TextEdit::singleline(&mut f.replacement)
                                                    .desired_width(170.0)
                                                    .hint_text("(clear)"),
                                            );
                                            if f.replacement != f.suggested
                                                && ui
                                                    .small_button("↺")
                                                    .tip(format!(
                                                        "Reset to “{}”",
                                                        if f.suggested.is_empty() {
                                                            "(clear)"
                                                        } else {
                                                            &f.suggested
                                                        }
                                                    ))
                                                    .clicked()
                                            {
                                                f.replacement = f.suggested.clone();
                                            }
                                        });
                                        ui.end_row();
                                    }
                                });
                        });

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.checkbox(
                            &mut self.anon_remap_uids,
                            format!("Regenerate {} UID(s)", scan.uid_count),
                        )
                        .on_hover_text("Replace every UID, keeping references");
                        ui.checkbox(
                            &mut self.anon_remove_private,
                            format!("Remove {} private element(s)", scan.private_count),
                        )
                        .on_hover_text("Drop vendor private elements");
                        ui.checkbox(&mut self.anon_mark, "Mark as de-identified")
                            .on_hover_text("Sets PatientIdentityRemoved=YES");
                    });

                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Write to").strong());
                        ui.add_enabled(
                            !self.anon_in_place,
                            egui::TextEdit::singleline(&mut self.anon_out)
                                .desired_width(380.0)
                                .hint_text("output folder (files keep their relative paths)"),
                        );
                        if ui
                            .add_enabled(!self.anon_in_place, egui::Button::new("📂 Browse"))
                            .clicked()
                        {
                            browse_out = true;
                        }
                        ui.checkbox(&mut self.anon_in_place, "overwrite in place")
                            .on_hover_text("Rewrites the originals, no copy kept");
                    });

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if let Some(job) = &self.anon_apply_job {
                            ui.spinner();
                            ui.label(job.progress.get());
                        } else if enabled_tip_button(
                            ui,
                            !busy,
                            "🔏 Anonymize",
                            "Apply the checked replacements",
                        ) {
                            do_apply = true;
                        }
                        if let Some(msg) = &self.anon_result {
                            ui.label(msg);
                        }
                    });
                }
            },
        );

        if !open {
            // Closing the window forgets everything that was scanned - the
            // findings (they contain patient identity!), any running scan,
            // the result line and the derived output path. Only the folder
            // field is kept for convenience.
            self.anon_scan = None;
            self.anon_scan_job = None;
            self.anon_result = None;
            self.anon_out.clear();
            self.anon_in_place = false;
            // A running rewrite is not aborted - the background thread
            // finishes writing; only its completion message is dropped.
            self.anon_apply_job = None;
        }
        self.anon_open = open;
        if browse_in {
            self.ask_folder("Select a DICOM folder to anonymize", |app, dir| {
                app.anon_dir = dir.display().to_string();
            });
        }
        if browse_out {
            self.ask_folder("Select the output folder", |app, dir| {
                app.anon_out = dir.display().to_string();
            });
        }
        if do_scan {
            self.anon_start_scan();
        }
        if do_apply {
            self.anon_start_apply();
        }
    }
}

/// What a model still costs to download, as the section shows it.
/// TotalSegmentator's own options as the section offers them.
#[derive(Clone, Debug)]
pub(super) struct TsChoices {
    /// `--roi_subset` on, and its structures as typed (class or TG-263
    /// names, separated by commas or spaces).
    pub roi_on: bool,
    pub roi_text: String,
    pub robust_crop: bool,
    pub body_seg: bool,
    /// `--remove_small_blobs`, and its volume.
    pub blobs_on: bool,
    pub blobs_mm3: f64,
    /// The body tasks' derived `body` and `skin`.
    pub derived: bool,
}

impl Default for TsChoices {
    fn default() -> Self {
        TsChoices {
            roi_on: false,
            roi_text: String::new(),
            robust_crop: false,
            body_seg: false,
            blobs_on: false,
            blobs_mm3: 200.0,
            derived: true,
        }
    }
}

impl TsChoices {
    /// The structures typed, one name each.
    fn roi_names(&self) -> Vec<String> {
        self.roi_text
            .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// The run options for `model`; an error for a ROI subset that names
    /// nothing or something `model` does not segment.
    pub fn task_options(&self, model: &zoo::AutoModel) -> anyhow::Result<autoseg::TaskOptions> {
        let roi_subset = if self.roi_on && model.takes_roi_subset() {
            let names = self.roi_names();
            if names.is_empty() {
                anyhow::bail!("name the structures to segment");
            }
            workflow::totalseg::resolve_classes(model, &names)?
        } else {
            Vec::new()
        };
        Ok(autoseg::TaskOptions {
            roi_subset,
            robust_crop: self.robust_crop && model.takes_robust_crop(),
            body_seg: self.body_seg && model.takes_body_seg(),
            remove_small_blobs_mm3: self.blobs_on.then_some(self.blobs_mm3.max(0.0)),
            no_derived_masks: !self.derived,
        })
    }
}

/// The rows of TotalSegmentator's options that apply to `model`; true when
/// they make a run.
fn ts_rows(ui: &mut egui::Ui, ts: &mut TsChoices, model: &zoo::AutoModel, idle: bool) -> bool {
    ui.add_enabled_ui(idle, |ui| {
        if model.takes_roi_subset() {
            ui.checkbox(&mut ts.roi_on, "Only these structures")
                .on_hover_text(
                    "TotalSegmentator's --roi_subset: a coarse model finds them first, the scan \
                     is cut to their region (plus 20 mm) and only the sub-models that predict \
                     them run. Much faster at 1.5 mm; borders can differ slightly from a run on \
                     the whole scan.",
                );
            if ts.roi_on {
                ui.add(
                    egui::TextEdit::singleline(&mut ts.roi_text)
                        .hint_text("liver, spleen, Kidney_L")
                        .desired_width(f32::INFINITY),
                )
                .tip("Class names of the model or their TG-263 names, separated by commas.");
            }
        }
        if model.takes_robust_crop() {
            ui.checkbox(&mut ts.robust_crop, "Robust crop (3 mm model)")
                .on_hover_text(
                    "--robust_crop: the region a crop is cut to is found by the 3 mm model \
                     instead of the 6 mm one: slower, fewer structures cut off at its edge.",
                );
        }
        if model.takes_body_seg() {
            ui.checkbox(&mut ts.body_seg, "Run on the body's region only")
                .on_hover_text(
                    "--body_seg: the 6 mm body model finds the patient and the model runs on \
                     that box only (plus 3 mm); faster for a scan with much air around.",
                );
        }
        ui.horizontal(|ui| {
            ui.checkbox(&mut ts.blobs_on, "Remove pieces up to")
                .on_hover_text(
                    "--remove_small_blobs: every piece of a structure no larger than this is \
                     removed.",
                );
            ui.add_enabled(
                ts.blobs_on,
                egui::DragValue::new(&mut ts.blobs_mm3)
                    .range(0.0..=1_000_000.0)
                    .speed(10.0)
                    .suffix(" mm³"),
            )
            .tip("Largest piece removed. TotalSegmentator's default is 200 mm³.");
        });
        if matches!(model, zoo::AutoModel::Nn(t) if t.post == autoseg::task::Post::Body) {
            ui.checkbox(&mut ts.derived, "Add the body and skin masks")
                .on_hover_text(
                    "TotalSegmentator's derived masks of the body task: body (trunk and \
                     extremities together) and skin (a shell three voxels deep, -200 to 250 HU).",
                );
        }
    });
    match ts.task_options(model) {
        Ok(t) => {
            if !t.roi_subset.is_empty() {
                ui.weak(format!(
                    "{} structure(s): {}",
                    t.roi_subset.len(),
                    t.roi_subset.join(", ")
                ));
            }
            true
        }
        Err(e) => {
            ui.colored_label(warn_color(ui.visuals()), format!("⚠ {e}"));
            false
        }
    }
}

/// The file filter of `statistics.json`.
const JSON_FILES: pick::Filter = pick::Filter {
    name: "JSON",
    exts: &["json"],
};

impl ViewerApp {
    /// *Save statistics.json* of the waiting result: upstream's statistics
    /// of every class of the model (or of the ROI subset the run had,
    /// whatever the section offers now) on the series it ran on, which must
    /// still be on screen.
    fn save_autoseg_statistics(&mut self) {
        let Some(p) = &self.autoseg_pending else {
            return;
        };
        let Some((info, result)) = p.phases.first() else {
            return;
        };
        if !self.slot_still_shows_image(p.slot, info) {
            self.error = Some(stale_result(&AUTOSEG));
            return;
        }
        let Some(study) = self.slots[p.slot].study.as_ref() else {
            return;
        };
        let stats = workflow::totalseg::statistics(result, &study.volume, &p.stats);
        let text = autoseg::stats::statistics_json(&stats);
        self.ask_save(
            "Save the statistics",
            "statistics.json",
            None,
            Some(JSON_FILES),
            move |app, path| {
                if let Err(e) = std::fs::write(&path, &text) {
                    app.error = Some(format!("Could not write {}: {e}", path.display()));
                }
            },
        );
    }
}

fn download_note(need: u64) -> String {
    if need == 0 {
        "weights cached ✔".to_string()
    } else {
        format!("downloads {} once", models::human_bytes(need))
    }
}

/// A model's class count as the model list shows it.
fn structures(n: usize) -> String {
    if n == 1 {
        "1 structure".to_string()
    } else {
        format!("{n} structures")
    }
}

/// The resolution half of an auto-segmentation [`autoseg::Variant`], for
/// the section's radio buttons.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Res {
    Fast3,
    High15,
    Preview6,
}

/// A variant as the three choices the section shows: generation,
/// resolution, and whether it is the v3 `small` network.
fn split_variant(v: autoseg::Variant) -> (autoseg::Generation, Res, bool) {
    use autoseg::{Generation, Variant};
    match v {
        Variant::Fast3mm => (Generation::V2, Res::Fast3, false),
        Variant::HighRes15mm => (Generation::V2, Res::High15, false),
        Variant::Preview6mm => (Generation::V2, Res::Preview6, false),
        Variant::V3Fast3mm => (Generation::V3, Res::Fast3, false),
        Variant::V3HighRes15mm => (Generation::V3, Res::High15, false),
        Variant::V3Preview6mm => (Generation::V3, Res::Preview6, false),
        Variant::V3Small3mm => (Generation::V3, Res::Fast3, true),
        Variant::V3Small15mm => (Generation::V3, Res::High15, true),
    }
}

/// The variant the three choices add up to. `small` only exists for v3 at
/// 3 mm and 1.5 mm; elsewhere it is ignored.
fn join_variant(gen: autoseg::Generation, res: Res, small: bool) -> autoseg::Variant {
    use autoseg::{Generation, Variant};
    match (gen, res, small) {
        (Generation::V2, Res::Fast3, _) => Variant::Fast3mm,
        (Generation::V2, Res::High15, _) => Variant::HighRes15mm,
        (Generation::V2, Res::Preview6, _) => Variant::Preview6mm,
        (Generation::V3, Res::Fast3, false) => Variant::V3Fast3mm,
        (Generation::V3, Res::High15, false) => Variant::V3HighRes15mm,
        (Generation::V3, Res::Preview6, _) => Variant::V3Preview6mm,
        (Generation::V3, Res::Fast3, true) => Variant::V3Small3mm,
        (Generation::V3, Res::High15, true) => Variant::V3Small15mm,
    }
}

#[cfg(test)]
mod variant_choice_tests {
    use super::*;

    #[test]
    fn the_three_choices_round_trip_every_variant() {
        for v in autoseg::Variant::ALL {
            let (g, r, s) = split_variant(v);
            assert_eq!(join_variant(g, r, s), v, "{v:?}");
        }
        // 'small' has no 6 mm model and no v2 model: the tick is ignored.
        assert_eq!(
            join_variant(autoseg::Generation::V3, Res::Preview6, true),
            autoseg::Variant::V3Preview6mm
        );
        assert_eq!(
            join_variant(autoseg::Generation::V2, Res::Fast3, true),
            autoseg::Variant::Fast3mm
        );
    }
}
