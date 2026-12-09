//! The central MPR viewports: layout, interaction, and the texture caches.
//!
//! Rendering is cache-driven -- each view keeps keyed textures for the
//! grayscale slice, dose colorwash, contour polylines, segmentation overlay
//! and fusion blend, rebuilt only when their inputs change. The `*_hash`
//! helpers are those cache keys.

use super::*;

/// Where one viewport's image lies on screen: its plane, the slice's raster
/// and spacing, the zoom and the rectangle the image fills.
#[derive(Clone, Copy)]
struct ViewFrame {
    plane: ViewPlane,
    rect: Rect,
    w_px: usize,
    h_px: usize,
    sx: f64,
    sy: f64,
    vol_spacing: [f64; 3],
    fit_zoom: f32,
    zoom: f32,
    img_rect: Rect,
}

impl ViewerApp {
    /// Combined hash of everything that affects dose overlays of a slot.
    pub(super) fn dose_settings_hash(&self, slot: usize) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x100000001b3);
        };
        mix(slot as u64 + 1);
        mix(self.slots[slot].active_dose as u64);
        mix(self.dose_mode as u64);
        mix(self.slots[slot].dose_shown as u64);
        mix(self.dose_opacity.to_bits() as u64);
        mix(self.dose_threshold_pct.to_bits() as u64);
        mix(self.slots[slot].dose_reference.to_bits() as u64);
        // The colour scale: every choice of it changes the wash (the
        // isodose map takes the levels' colours too), so all of it keys.
        let dc = &self.dose_colors;
        mix(dc.map as u64);
        mix(dc.in_gy as u64 | ((dc.stepped as u64) << 1) | ((dc.steps as u64) << 8));
        mix(dc.lo.to_bits() as u64);
        mix(dc.hi.to_bits() as u64);
        for l in &dc.levels {
            let [r, g, b] = l.color;
            mix(l.pct.to_bits() as u64
                | ((l.on as u64) << 32)
                | ((r as u64) << 40)
                | ((g as u64) << 48)
                | ((b as u64) << 56));
        }
        // The dose itself, by identity rather than by `settings_gen`: that
        // moves on every structure action, set lock or POI step, and each
        // re-sampled the dose planes of every view. A dose that is replaced
        // or removed changes its UID, its buffer or its maximum; a new image
        // under it resets the views' keys where it is installed.
        if let Some(d) = self.slots[slot]
            .study
            .as_ref()
            .and_then(|st| st.doses.get(self.slots[slot].active_dose))
        {
            for b in d.sop_instance_uid.bytes() {
                mix(b as u64);
            }
            mix(d.data.as_ptr() as u64);
            mix(d.data.len() as u64);
            mix(d.max_dose.to_bits() as u64);
        }
        h
    }

    pub(super) fn contour_settings_hash(&self, slot: usize) -> u64 {
        let mut h: u64 = 0x9e3779b97f4a7c15 ^ (slot as u64).wrapping_mul(0xff51afd7ed558ccd);
        h = h.rotate_left(11) ^ (self.slots[slot].active_structs as u64 + 1);
        if self.slots[slot].structs_shown {
            h = h.rotate_left(3) ^ 0xA5A5;
        }
        for (i, v) in self.slots[slot].roi_visible.iter().enumerate() {
            if *v {
                h = h.rotate_left(7) ^ (i as u64 + 1);
            }
        }
        h ^ self.structures_gen(slot).wrapping_mul(0x2545F4914F6CDD1D)
    }

    // -- Central: one row per workspace, each of up to four panes -----------
    pub(super) fn central_views(&mut self, ui: &mut egui::Ui) {
        let backdrop = backdrop_color(ui.visuals());
        egui::CentralPanel::default_margins()
            .frame(egui::Frame::NONE.fill(backdrop))
            .show(ui, |ui| {
                // Last pass's rectangles say nothing about this one: a row
                // that is no longer drawn must not be saved from memory.
                self.row_rects = [None; MAX_WORKSPACES];
                if !self.slots.iter().any(|s| s.study.is_some()) {
                    self.empty_state(ui);
                    return;
                }
                // Maximized single-pane layout: one pane fills the window.
                if let Some((mslot, kind)) = self.maximized {
                    if self.is_open(mslot)
                        && self.slots[mslot].study.is_some()
                        && self.pane_available(mslot, kind)
                        && !self.is_detached(mslot, kind)
                    {
                        let full = ui.available_rect_before_wrap();
                        self.note_row_rect(mslot, full);
                        self.pane(ui, mslot, kind, full, true);
                        return;
                    }
                    self.maximized = None;
                }
                let full = ui.available_rect_before_wrap();
                // One row per open workspace, sharing the height equally.
                // The panes tile the central area edge to edge: every pixel
                // spent on a gap is a pixel of image not shown, and each pane
                // names itself in its own corner.
                let rows = self.open_slots();
                let row_h = full.height() / rows.len() as f32;

                for (i, slot) in rows.into_iter().enumerate() {
                    let y0 = full.top() + i as f32 * row_h;
                    let row_rect = Rect::from_min_size(
                        Pos2::new(full.left(), y0),
                        Vec2::new(full.width(), row_h),
                    );
                    // Where it landed, for File ▸ Save image.
                    self.note_row_rect(slot, row_rect);
                    if self.slots[slot].study.is_some() {
                        self.study_row(ui, slot, row_rect);
                    } else {
                        self.empty_row(ui, slot, row_rect);
                    }
                }
            });
    }

    /// What the row is set to show, left to right: the user's layout, which
    /// *Settings ▸ View layout* edits. A row left empty is the three planes
    /// rather than a blank strip of window.
    pub(super) fn row_layout(&self, slot: usize) -> Vec<PaneKind> {
        let mut panes = self.view_rows[slot.min(MAX_WORKSPACES - 1)].clone();
        panes.truncate(crate::settings::MAX_PANES);
        if panes.is_empty() {
            panes = crate::settings::default_view_row();
        }
        panes
    }

    /// What a row shows, left to right: its layout, less the panes there is
    /// nothing to put in today. A planar pane needs a planar image, and a
    /// workspace with none - every plain CT - shows its planes as if the
    /// pane were not in the layout at all.
    pub(super) fn row_panes(&self, slot: usize) -> Vec<PaneKind> {
        let mut panes = self.row_layout(slot);
        panes.retain(|k| self.pane_available(slot, *k));
        if panes.is_empty() {
            panes = crate::settings::default_view_row();
        }
        panes
    }

    /// Can `kind` be drawn for `slot` now? A planar pane needs an image of
    /// its own to show ([`Self::planar_drawn`]).
    pub(super) fn pane_available(&self, slot: usize, kind: PaneKind) -> bool {
        match kind {
            PaneKind::Planar(k) => self.planar_drawn(slot, k as usize),
            PaneKind::Additional => self.planar_drawn(slot, super::planar::ADDITIONAL_PANE),
            PaneKind::Chart => self.chart_source(slot).is_some(),
            _ => true,
        }
    }

    /// Does this row show the surface scene? The toolbar's *3D* button for
    /// that workspace steps aside when it does.
    pub(super) fn row_shows_scene(&self, slot: usize) -> bool {
        // The posture window draws its workspace's scene itself.
        self.posture_owns(slot)
            || (self.is_open(slot) && self.row_panes(slot).contains(&PaneKind::Scene3d))
    }

    pub(super) fn study_row(&mut self, ui: &mut egui::Ui, slot: usize, row_rect: Rect) {
        // A pane in a window of its own leaves the row, which closes up.
        let panes: Vec<PaneKind> = self
            .row_panes(slot)
            .into_iter()
            .filter(|k| !self.is_detached(slot, *k))
            .collect();
        if panes.is_empty() {
            let painter = ui.painter_at(row_rect);
            painter.rect_filled(row_rect, 0.0, empty_row_color(ui.visuals()));
            painter.text(
                row_rect.center(),
                Align2::CENTER_CENTER,
                format!(
                    "Every view of workspace {} is in a window of its own",
                    SLOT_NAMES[slot]
                ),
                FontId::proportional(14.0),
                ui.visuals().text_color(),
            );
            return;
        }
        // An equal share each: two panes are two large images, not two and
        // an empty third.
        let col_w = row_rect.width() / panes.len() as f32;
        for (i, kind) in panes.into_iter().enumerate() {
            let col = Rect::from_min_size(
                Pos2::new(row_rect.left() + i as f32 * col_w, row_rect.top()),
                Vec2::new(col_w, row_rect.height()),
            );
            self.pane(ui, slot, kind, col, i == 0);
        }
    }

    /// One pane of a row (or of its own window): a plane of the volume,
    /// the surface scene, a planar image, a report, a chart.
    pub(super) fn pane(
        &mut self,
        ui: &mut egui::Ui,
        slot: usize,
        kind: PaneKind,
        rect: Rect,
        first: bool,
    ) {
        // Where it landed, for a recording started later - which films the
        // main window, so not a pane that is in a window of its own.
        if !self.is_detached(slot, kind) {
            self.note_pane_rect(slot, kind, rect);
        }
        match kind {
            PaneKind::Plane(p) => self.view_cell(ui, slot, super::plane_index(p), rect, first),
            PaneKind::Scene3d => self.scene_pane(ui, slot, rect),
            PaneKind::Planar(k) => self.planar_pane(ui, slot, k as usize, rect),
            PaneKind::Additional => {
                self.planar_pane(ui, slot, super::planar::ADDITIONAL_PANE, rect)
            }
            PaneKind::Chart => self.chart_pane(ui, slot, rect),
        }
    }

    /// Carry a view's zoom or pan onto the other workspace's view of the same
    /// plane, while *Sync* is on.
    ///
    /// The crosshair and the slice already travel through
    /// [`Self::set_cursor`]; these two are what was left of "show me the
    /// same thing". Both are in units that mean the same on either image -
    /// zoom is screen pixels per millimetre, pan is millimetres off the
    /// image centre - so copying the number really does put the two rows at
    /// the same scale, whatever the matrices are.
    fn carry_view(&mut self, slot: usize, idx: usize, zoom: Option<f32>, pan: Option<Vec2>) {
        if !self.link_studies || !self.both_volumes() {
            return;
        }
        for other in self.open_slots() {
            if other == slot {
                continue;
            }
            let Some(v) = self.slots[other].views.get_mut(idx) else {
                continue;
            };
            if let Some(z) = zoom {
                v.zoom = z;
            }
            if let Some(p) = pan {
                v.pan = p;
            }
        }
    }

    /// Carry a scrolled slice onto the other workspace's view of the same
    /// plane, while *Sync* is on.
    ///
    /// The wheel moves a view through its own stack, so "the same slice"
    /// only means something in patient space: the new slice position is
    /// turned into millimetres, put through the active registration when
    /// there is one, and turned back into whatever slice of the other
    /// volume lies there. The two crosshairs are left where they are - the
    /// wheel never moved them in the first place.
    pub(super) fn carry_slice(&mut self, slot: usize, idx: usize, slice: usize) {
        if !self.link_studies || !self.both_volumes() {
            return;
        }
        let Some(view) = self.slots[slot].views.get(idx) else {
            return;
        };
        let plane = view.plane;
        // The scrolled axis takes the new slice; the other two stay where
        // the crosshair is, which is the only in-plane position we have.
        let mut v = self.slots[slot].cursor;
        match plane {
            ViewPlane::Axial => v[2] = slice as f64,
            ViewPlane::Sagittal => v[0] = slice as f64,
            ViewPlane::Coronal => v[1] = slice as f64,
        }
        let Some(study) = &self.slots[slot].study else {
            return;
        };
        let patient = study.volume.voxel_to_patient(v[0], v[1], v[2]);
        let target = match &self.registration {
            Some(reg) if reg.shows_fixed(slot, &self.slots) => reg.result.transform.map(patient),
            Some(reg) if reg.shows_moving(slot, &self.slots) => reg.result.transform.unmap(patient),
            _ => patient,
        };
        // Every other open workspace lands on whatever slice of its own
        // holds that patient point.
        for other in self.open_slots() {
            if other == slot {
                continue;
            }
            let new_slice = {
                let Some(ostudy) = &self.slots[other].study else {
                    continue;
                };
                if !ostudy.has_volume() {
                    continue;
                }
                let Some(oview) = self.slots[other].views.get(idx) else {
                    continue;
                };
                let opl = oview.plane;
                let oc = ostudy.volume.patient_to_voxel(target);
                let sc = match opl {
                    ViewPlane::Axial => oc[2],
                    ViewPlane::Sagittal => oc[0],
                    ViewPlane::Coronal => oc[1],
                };
                let max = ostudy.volume.plane_slice_count(opl).saturating_sub(1);
                (sc.round().max(0.0) as usize).min(max)
            };
            self.slots[other].views[idx].slice = new_slice;
        }
    }

    /// The *Settings ▸ View layout* tick boxes: what each row shows.
    ///
    /// A row holds up to [`crate::settings::MAX_PANES`] panes and the last
    /// one on a row cannot be taken off - an empty row would be a strip of
    /// backdrop with nothing to say for itself. Returns whether anything
    /// changed, so the caller can write the settings out.
    pub(super) fn view_layout_menu(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;
        // One click can only do one thing, so the list is drawn from a
        // snapshot and whatever was clicked is applied after it.
        let mut toggle: Option<(usize, PaneKind, bool)> = None;
        let mut shift: Option<(usize, usize, bool)> = None;
        let mut reset: Option<usize> = None;
        let standard = crate::settings::default_view_row();
        // A row per open workspace: the layout of a workspace that is not on
        // screen is remembered, not configured here.
        for slot in self.open_slots() {
            let name = SLOT_NAMES[slot];
            let row = self.row_layout(slot);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(format!("Row {name}")).strong());
                // Back to the three planes in the usual order, in one click:
                // a row that has been rearranged is quicker to reset than to
                // put right a tick and an arrow at a time.
                if ui
                    .add_enabled(row != standard, egui::Button::new("⟲ Reset").small())
                    .on_hover_text("Back to axial, sagittal, coronal")
                    .clicked()
                {
                    reset = Some(slot);
                }
            });
            // The ticked panes first, in the order the row shows them, so
            // the list reads left to right the way the row does and the
            // arrows move what they appear to move. The rest follow.
            let listed: Vec<(PaneKind, Option<usize>)> = row
                .iter()
                .enumerate()
                .map(|(i, k)| (*k, Some(i)))
                .chain(
                    PaneKind::ALL
                        .into_iter()
                        .filter(|k| !row.contains(k))
                        .map(|k| (k, None)),
                )
                .collect();
            for (kind, at) in listed {
                let mut on = at.is_some();
                // Off and the row is full, or on and it is the only one:
                // either way the tick cannot move.
                let full = !on && row.len() >= crate::settings::MAX_PANES;
                let last = on && row.len() == 1;
                ui.horizontal(|ui| {
                    let resp =
                        ui.add_enabled(!full && !last, egui::Checkbox::new(&mut on, kind.label()));
                    if resp.changed() {
                        toggle = Some((slot, kind, on));
                    }
                    if full {
                        resp.on_hover_text(format!(
                            "A row shows at most {} panes",
                            crate::settings::MAX_PANES
                        ));
                    } else if last {
                        resp.on_hover_text("A row has to show something");
                    } else if kind == PaneKind::Scene3d {
                        resp.on_hover_text("Structure and segmentation surfaces in 3D");
                    } else if kind == PaneKind::Chart {
                        resp.on_hover_text("A module's chart: DVH or motion curves");
                    } else if matches!(kind, PaneKind::Planar(_)) {
                        resp.on_hover_text("A planar image: radiograph, RT image or DRR");
                    } else if kind == PaneKind::Additional {
                        resp.on_hover_text("Reports, secondary captures, documents");
                    }
                    // Where in the row it sits. A pane that is not in the row
                    // has nowhere to go, and the ends have nowhere further.
                    let i = at.unwrap_or(0);
                    let can_left = at.is_some() && i > 0;
                    let can_right = at.is_some() && i + 1 < row.len();
                    if ui
                        .add_enabled(can_left, egui::Button::new("◀").small())
                        .tip("Move left")
                        .clicked()
                    {
                        shift = Some((slot, i, false));
                    }
                    if ui
                        .add_enabled(can_right, egui::Button::new("▶").small())
                        .tip("Move right")
                        .clicked()
                    {
                        shift = Some((slot, i, true));
                    }
                });
            }
            if slot == 0 {
                ui.separator();
            }
        }
        if let Some((slot, kind, on)) = toggle {
            let row = self.row_layout(slot);
            let panes = &mut self.view_rows[slot];
            // A row that was still the default has to become a real list
            // before anything can be added to or taken out of it.
            if panes.is_empty() {
                *panes = row;
            }
            if on {
                // Appended, not sorted back into the tick boxes' order: the
                // arrows below are the order now, and a new tick joining the
                // row at the right is the one place it cannot disturb.
                panes.push(kind);
            } else {
                panes.retain(|k| *k != kind);
            }
            // A planar pane ticked on by hand is one asked for: it comes up
            // with an image of its own (its number, or the last there is)
            // rather than waiting for the tree to give it one; ticked off,
            // it forgets its stack.
            if let Some(k) = super::planar::pane_index(kind) {
                let images = self.planar_images_of(slot, super::planar::kind_of_pane(k));
                let v = &mut self.slots[slot].planar[k];
                v.layers.clear();
                v.blend = 0.0;
                if on && !images.is_empty() {
                    let pick = images[k.min(images.len() - 1)];
                    v.layers.push(PlanarLayer::new(pick));
                }
            }
            changed = true;
        }
        if let Some(slot) = reset {
            self.view_rows[slot] = crate::settings::default_view_row();
            changed = true;
        }
        if let Some((slot, i, right)) = shift {
            let row = self.row_layout(slot);
            let panes = &mut self.view_rows[slot];
            if panes.is_empty() {
                *panes = row;
            }
            let j = if right { i + 1 } else { i.wrapping_sub(1) };
            if i < panes.len() && j < panes.len() {
                panes.swap(i, j);
                changed = true;
            }
        }
        if changed {
            // A pane that has just gone from the layout must not leave a
            // maximized pane pointing at nothing.
            if let Some((slot, kind)) = self.maximized {
                if !self.row_panes(slot.min(MAX_WORKSPACES - 1)).contains(&kind) {
                    self.maximized = None;
                }
            }
        }
        changed
    }

    /// The slice slider lies *inside* the viewport, along its bottom edge -
    /// a scrubber over the image rather than a strip of window furniture
    /// under it. Returns the rectangle it occupies so the viewport can hand
    /// pointer activity there over to it.
    fn slider_strip(cell: Rect) -> Rect {
        Rect::from_min_max(
            Pos2::new(cell.left() + 10.0, cell.bottom() - 18.0),
            Pos2::new(cell.right() - 10.0, cell.bottom() - 5.0),
        )
    }

    /// One viewport filling `cell`, with its slice slider drawn on top of it
    /// (used both by the three-in-a-row layout and by the maximized
    /// single-view layout).
    pub(super) fn view_cell(
        &mut self,
        ui: &mut egui::Ui,
        slot: usize,
        idx: usize,
        cell: Rect,
        first: bool,
    ) {
        let max_slice = self.slots[slot]
            .study
            .as_ref()
            .map(|s| {
                s.volume
                    .plane_slice_count(self.slots[slot].views[idx].plane)
                    .saturating_sub(1)
            })
            .unwrap_or(0);
        let slider_rect = Self::slider_strip(cell);
        self.one_view(ui, slot, idx, cell, max_slice > 0, first);
        if max_slice > 0 {
            // A dark band under the slider keeps it readable over bright
            // anatomy without hiding much of it.
            ui.painter().rect_filled(
                Rect::from_min_max(
                    Pos2::new(cell.left(), slider_rect.top() - 4.0),
                    Pos2::new(cell.right(), cell.bottom()),
                ),
                0.0,
                Color32::from_black_alpha(90),
            );
            let mut slice = self.slots[slot].views[idx].slice.min(max_slice);
            // A scrubber spans what it scrubs: the slider's own default width
            // would leave it a stub in the corner of a wide view.
            let saved = ui.spacing().slider_width;
            ui.spacing_mut().slider_width = slider_rect.width();
            let resp = ui
                .put(
                    slider_rect,
                    egui::Slider::new(&mut slice, 0..=max_slice).show_value(false),
                )
                .named_with(|| {
                    let plane = self.slots[slot].views[idx].plane;
                    format!("{} slice", plane.title())
                });
            ui.spacing_mut().slider_width = saved;
            if resp.changed() {
                self.slots[slot].views[idx].slice = slice;
                self.carry_slice(slot, idx, slice);
            }
        }
    }

    pub(super) fn empty_row(&mut self, ui: &mut egui::Ui, slot: usize, rect: Rect) {
        // `text_color`, not `weak_text_color`: the dimmed variant drops below a
        // readable contrast on the dark row fill (see `theme_tests`).
        let (fill, hint, strong) = {
            let v = ui.visuals();
            (empty_row_color(v), v.text_color(), v.strong_text_color())
        };
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, fill);
        painter.text(
            rect.center() - Vec2::new(0.0, 24.0),
            Align2::CENTER_CENTER,
            format!("No workspace {}", SLOT_NAMES[slot]),
            FontId::proportional(15.0),
            hint,
        );
        let btn_rect =
            Rect::from_center_size(rect.center() + Vec2::new(0.0, 10.0), Vec2::new(220.0, 28.0));
        if ui
            .put(btn_rect, egui::Button::new("📂 Add DICOM folder"))
            .clicked()
        {
            self.ask_folder(
                &format!(
                    "Select DICOM folder to add to workspace {}",
                    SLOT_NAMES[slot]
                ),
                move |app, dir| app.start_load(slot, dir),
            );
        }
        // An empty row past the first was opened on purpose and can be
        // closed the same way, without going to the menu for it.
        if slot > 0 {
            let close_rect = Rect::from_center_size(
                rect.center() + Vec2::new(0.0, 44.0),
                Vec2::new(220.0, 24.0),
            );
            if ui
                .put(
                    close_rect,
                    egui::Button::new("Close this workspace").small(),
                )
                .on_hover_text("Close this row")
                .clicked()
            {
                self.close_workspace(slot);
                return;
            }
        }
        if self.loading.is_some() {
            if let Some(job) = &self.loading {
                painter.text(
                    rect.center() + Vec2::new(0.0, 44.0),
                    Align2::CENTER_CENTER,
                    format!("⏳ {}", job.progress.get()),
                    FontId::proportional(13.0),
                    strong,
                );
            }
        }
    }

    /// The pane shown for a loaded workspace that carries no image volume.
    ///
    /// Modelled on [`Self::empty_row`], but it says something different: the
    /// workspace is *there*, it simply has nothing to reformat. Only the first
    /// pane of the row carries the text, so the message is stated once
    /// rather than once per pane.
    fn no_volume_row(&mut self, ui: &mut egui::Ui, slot: usize, rect: Rect, first: bool) {
        let (fill, hint, strong) = {
            let v = ui.visuals();
            (empty_row_color(v), v.text_color(), v.strong_text_color())
        };
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, fill);
        if !first {
            return;
        }
        let counts = self.slots[slot]
            .study
            .as_ref()
            .map(|st| {
                let mut parts: Vec<String> = Vec::new();
                let mut add = |n: usize, one: &str, many: &str| {
                    if n > 0 {
                        parts.push(format!("{n} {}", if n == 1 { one } else { many }));
                    }
                };
                let radiographs = st.radiographs().count();
                add(radiographs, "planar image", "planar images");
                add(
                    st.planar_images.len() - radiographs,
                    "additional object",
                    "additional objects",
                );
                add(st.reports.len(), "report", "reports");
                add(st.structure_sets.len(), "structure set", "structure sets");
                add(
                    st.seg_series.len(),
                    "segmentation series",
                    "segmentation series",
                );
                add(st.doses.len(), "dose grid", "dose grids");
                add(st.plans.len(), "plan", "plans");
                add(st.registrations.len(), "registration", "registrations");
                add(
                    st.treat_records.len(),
                    "treatment record",
                    "treatment records",
                );
                parts.join(" · ")
            })
            .unwrap_or_default();

        painter.text(
            rect.center() - Vec2::new(0.0, 40.0),
            Align2::CENTER_CENTER,
            format!("Workspace {} has no image volume", SLOT_NAMES[slot]),
            FontId::proportional(15.0),
            strong,
        );
        painter.text(
            rect.center() - Vec2::new(0.0, 18.0),
            Align2::CENTER_CENTER,
            if counts.is_empty() {
                "Nothing in it can be reconstructed into slices.".to_string()
            } else {
                format!("{counts} - click an image on the left to show it in this row.")
            },
            FontId::proportional(13.0),
            hint,
        );
        let btn_rect =
            Rect::from_center_size(rect.center() + Vec2::new(0.0, 14.0), Vec2::new(240.0, 28.0));
        if ui
            .put(btn_rect, egui::Button::new("📂 Add DICOM folder"))
            .on_hover_text("Add an image series")
            .clicked()
        {
            self.ask_folder(
                &format!(
                    "Select DICOM folder to add to workspace {}",
                    SLOT_NAMES[slot]
                ),
                move |app, dir| app.start_load(slot, dir),
            );
        }
    }

    // -- One viewport -----------------------------------------------------
    pub(super) fn one_view(
        &mut self,
        ui: &mut egui::Ui,
        slot: usize,
        idx: usize,
        rect: Rect,
        has_slider: bool,
        // The leftmost pane of its row: the one that carries the messages a
        // row states once rather than in every pane.
        first: bool,
    ) {
        let ctx = ui.ctx().clone();

        // ---- cache refresh (image, dose, contours) ----
        self.refresh_view_caches(&ctx, slot, idx);

        // A workspace with no image series has nothing to reformat. It is a
        // legitimate workspace all the same - RT images, a structure set, a
        // plan - so the pane says so and offers the folder that would give
        // it a volume, instead of three black rectangles.
        if self.slots[slot].study.is_some() && !self.slots[slot].has_volume() {
            self.no_volume_row(ui, slot, rect, first);
            return;
        }

        let Some(frame) = self.view_frame(slot, idx, rect) else {
            return;
        };
        self.view_overlays(ui, slot, idx, &frame, first, has_slider);
        self.view_pointer(ui, slot, idx, &frame, has_slider);
    }

    /// Where one viewport's image lies on screen, which the drawing and the
    /// pointer both measure by; `None` when the workspace holds no study.
    fn view_frame(&self, slot: usize, idx: usize, rect: Rect) -> Option<ViewFrame> {
        let slot_state = &self.slots[slot];
        let study = slot_state.study.as_ref()?;
        let vol = &study.volume;
        let view = &slot_state.views[idx];
        let plane = view.plane;
        let [w_px, h_px] = vol.plane_dims(plane);
        let [sx, sy] = vol.plane_spacing(plane);
        let vol_spacing = vol.spacing;
        let w_mm = (w_px as f64 * sx) as f32;
        let h_mm = (h_px as f64 * sy) as f32;

        let fit_zoom = ((rect.width() / w_mm).min(rect.height() / h_mm) * 0.97).max(0.01);
        let zoom = if view.zoom > 0.0 { view.zoom } else { fit_zoom };
        let center = rect.center() + view.pan * zoom;
        let img_rect = Rect::from_center_size(center, Vec2::new(w_mm * zoom, h_mm * zoom));
        Some(ViewFrame {
            plane,
            rect,
            w_px,
            h_px,
            sx,
            sy,
            vol_spacing,
            fit_zoom,
            zoom,
            img_rect,
        })
    }

    /// One viewport's picture: the image (or the fusion), the dose wash and
    /// the segmentations, then everything drawn over them - isodoses,
    /// contours, the vector field, isocentres, the prompts of the engines,
    /// the editor's axis, the 2D/3D clip box, the crosshair, the brush and
    /// the previews, the annotations.
    fn view_overlays(
        &self,
        ui: &mut egui::Ui,
        slot: usize,
        idx: usize,
        frame: &ViewFrame,
        first: bool,
        has_slider: bool,
    ) {
        let ViewFrame {
            plane,
            rect,
            sx,
            sy,
            zoom,
            img_rect,
            ..
        } = *frame;
        let slot_state = &self.slots[slot];
        let Some(study) = &slot_state.study else {
            return;
        };
        let vol = &study.volume;
        let view = &slot_state.views[idx];
        // The MedSAM2 box is drawn in whichever view the network's slices run
        // along.
        let medsam2_show = self.medsam2_showing_in(slot, plane);
        // Interactive segmentation prompts in every view of its workspace.
        let nni_show = self.nni_showing_in(slot);

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::BLACK);

        let px_to_screen = |p: [f32; 2]| -> Pos2 {
            Pos2::new(
                img_rect.left() + (p[0] + 0.5) * sx as f32 * zoom,
                img_rect.top() + (p[1] + 0.5) * sy as f32 * zoom,
            )
        };
        let screen_to_px = |s: Pos2| -> [f32; 2] {
            [
                (s.x - img_rect.left()) / (sx as f32 * zoom) - 0.5,
                (s.y - img_rect.top()) / (sy as f32 * zoom) - 0.5,
            ]
        };

        let fusion_active = self.fusion_on
            && self
                .registration
                .as_ref()
                .is_some_and(|r| r.fusion_on_slot(slot, self.fusion_side, &self.slots))
            && view.fusion_tex.is_some();
        if fusion_active {
            if let Some(tex) = &view.fusion_tex {
                painter.image(
                    tex.id(),
                    img_rect,
                    Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
        } else if let Some(tex) = &view.tex {
            painter.image(
                tex.id(),
                img_rect,
                Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        if self.dose_mode.wash() && self.slots[slot].dose_shown {
            if let Some(tex) = &view.dose_tex {
                painter.image(
                    tex.id(),
                    img_rect,
                    Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
        }

        // Painted segmentations (and the live region-growing preview).
        if let Some(tex) = &view.seg_tex {
            painter.image(
                tex.id(),
                img_rect,
                Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }

        // Isodose lines.
        if self.dose_mode.iso() && self.slots[slot].dose_shown {
            for (li, seg) in &view.iso_segs {
                if let Some(level) = self.dose_colors.levels.get(*li) {
                    let [r, g, b] = level.color;
                    painter.line_segment(
                        [px_to_screen(seg.0), px_to_screen(seg.1)],
                        Stroke::new(1.6, Color32::from_rgb(r, g, b)),
                    );
                }
            }
        }

        // Contours. `structs_shown` is the tick box on the series row; the
        // cached geometry stays, it simply is not painted.
        if self.show_contours && slot_state.structs_shown {
            if let Some(ss) = slot_state.active_structures() {
                // The structure the contour tools edit, and whatever the
                // unfolded module sections are about, drawn thicker.
                let focused = self.focused_rois(slot);
                let stroke_of = |ri: usize| -> Option<Stroke> {
                    let roi = ss.rois.get(ri)?;
                    let width = if focused.contains(&ri) { 3.0 } else { 1.8 };
                    Some(Stroke::new(width, theme::rgb(roi.color)))
                };
                // The crossing strokes of a sagittal or coronal view, as one
                // mesh kept for as long as nothing they are drawn from moves:
                // exactly the triangles the painter would make of them, made
                // by the same tessellator with the same options.
                if view.contours.iter().any(|(_, g)| !g.segments.is_empty()) {
                    let ppp = ui.ctx().pixels_per_point();
                    let options = ui.ctx().tessellation_options(|o| *o);
                    let clip = painter.clip_rect();
                    let (kx, ky) = (sx as f32 * zoom, sy as f32 * zoom);
                    let mut key = mix(0x5EED_C0DE, view.contour_key.unwrap_or(0));
                    for v in [img_rect.left(), img_rect.top(), kx, ky, ppp] {
                        key = mix(key, v.to_bits() as u64);
                    }
                    for v in [clip.min.x, clip.min.y, clip.max.x, clip.max.y] {
                        key = mix(key, v.to_bits() as u64);
                    }
                    key = mix(key, options.feathering as u64);
                    key = mix(key, options.feathering_size_in_pixels.to_bits() as u64);
                    key = mix(key, options.round_line_segments_to_pixels as u64);
                    key = mix(key, options.coarse_tessellation_culling as u64);
                    for (ri, gfx) in &view.contours {
                        if let (false, Some(st)) = (gfx.segments.is_empty(), stroke_of(*ri)) {
                            key = mix(key, *ri as u64);
                            key = mix(key, st.width.to_bits() as u64);
                            let c = st.color.to_array();
                            key = mix(key, u32::from_le_bytes(c) as u64);
                        }
                    }
                    let mut cache = view.contour_mesh.lock().unwrap_or_else(|e| e.into_inner());
                    let mesh = match cache.as_ref() {
                        Some((k, m)) if *k == key => m.clone(),
                        _ => {
                            let mut t =
                                egui::epaint::Tessellator::new(ppp, options, [1, 1], Vec::new());
                            t.set_clip_rect(clip);
                            let mut mesh = egui::epaint::Mesh::default();
                            for (ri, gfx) in &view.contours {
                                let Some(st) = stroke_of(*ri) else {
                                    continue;
                                };
                                for (a, b) in &gfx.segments {
                                    t.tessellate_line_segment(
                                        [px_to_screen(*a), px_to_screen(*b)],
                                        st,
                                        &mut mesh,
                                    );
                                }
                            }
                            let mesh = Arc::new(mesh);
                            *cache = Some((key, mesh.clone()));
                            mesh
                        }
                    };
                    painter.add(egui::Shape::Mesh(mesh));
                }
                for (ri, gfx) in &view.contours {
                    let Some(stroke) = stroke_of(*ri) else {
                        continue;
                    };
                    for pl in &gfx.polylines {
                        let pts: Vec<Pos2> = pl.iter().map(|p| px_to_screen(*p)).collect();
                        painter.add(egui::Shape::closed_line(pts, stroke));
                    }
                    for p in &gfx.points {
                        let c = px_to_screen(*p);
                        painter.line_segment(
                            [c + Vec2::new(-4.0, 0.0), c + Vec2::new(4.0, 0.0)],
                            stroke,
                        );
                        painter.line_segment(
                            [c + Vec2::new(0.0, -4.0), c + Vec2::new(0.0, 4.0)],
                            stroke,
                        );
                    }
                }
            }
        }

        // Deformation vector field: the registration's, or the posture
        // model's displacement in its window's workspace.
        let posture_max = self.posture_field(slot).map(|(f, _, _)| f.max_mag as f32);
        if posture_max.is_some()
            || (self.field_on
                && self
                    .registration
                    .as_ref()
                    .is_some_and(|r| r.shows_fixed(slot, &self.slots)))
        {
            let max = posture_max
                .or_else(|| self.registration.as_ref().map(|r| r.field.max_mag as f32))
                .unwrap_or(1.0)
                .max(1e-6);
            // The length follows the spacing (`dvf::arrow_length_factor`):
            // closer arrows are drawn shorter in proportion.
            let scale = dvf::arrow_length_factor(self.field_scale, self.field_spacing(slot));
            let colored = self.field_color;
            let color_of = |mag: f32| -> Color32 {
                let c = dvf::arrow_rgba(mag, max, colored);
                Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3])
            };
            for g in &view.field_arrows {
                let a = px_to_screen(g.from);
                let tip = px_to_screen([
                    g.from[0] + (g.to[0] - g.from[0]) * scale,
                    g.from[1] + (g.to[1] - g.from[1]) * scale,
                ]);
                let col = color_of(g.magnitude);
                let d = tip - a;
                let len = d.length();
                if len < dvf::ARROW_MIN_LEN {
                    // Almost all of this displacement leaves the plane, and a
                    // 2-D arrow cannot say so: draw a disc whose size is the
                    // out-of-plane component instead of a stub nobody can read.
                    let r = dvf::arrow_disc_radius(g.out_of_plane, max);
                    painter.circle_filled(a, r, col);
                } else {
                    let stroke = Stroke::new(1.3, col);
                    painter.line_segment([a, tip], stroke);
                    let n = d / len;
                    let perp = Vec2::new(-n.y, n.x);
                    let head = (len * dvf::ARROW_HEAD).min(dvf::ARROW_HEAD_MAX);
                    let wide = head * dvf::ARROW_HEAD_WIDTH;
                    painter.line_segment([tip, tip - n * head + perp * wide], stroke);
                    painter.line_segment([tip, tip - n * head - perp * wide], stroke);
                }
            }
            if !view.field_lines.is_empty() {
                let col = {
                    let c = dvf::grid_rgba(colored);
                    Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3])
                };
                let stroke = Stroke::new(1.0, col);
                for line in &view.field_lines {
                    let pts: Vec<Pos2> = line.iter().map(|p| px_to_screen(*p)).collect();
                    painter.add(egui::Shape::line(pts, stroke));
                }
            }
        }

        // Isocenter markers.
        if self.show_isocenters {
            let mut seen: Vec<[i64; 3]> = Vec::new();
            // The active plan's isocenters, and only while its row is on:
            // one plan is drawn at a time, the way one structure set and one
            // segmentation series are.
            let active_plan = slot_state.active_plan;
            for (pi, plan) in study.plans.iter().enumerate() {
                if !slot_state.plans_shown || pi != active_plan {
                    continue;
                }
                for b in &plan.beams {
                    let Some(iso) = b.isocenter else { continue };
                    let key = [
                        (iso.x * 10.0) as i64,
                        (iso.y * 10.0) as i64,
                        (iso.z * 10.0) as i64,
                    ];
                    if seen.contains(&key) {
                        continue;
                    }
                    seen.push(key);
                    let (pp, dz) = render::patient_to_plane_pixel(vol, plane, view.slice, iso);
                    let on_plane = dz.abs() <= 1.0;
                    let alpha = if on_plane { 255 } else { 80 };
                    let col = Color32::from_rgba_unmultiplied(255, 230, 40, alpha);
                    let c = px_to_screen(pp);
                    if rect.expand(20.0).contains(c) {
                        let s = Stroke::new(1.5, col);
                        painter.circle_stroke(c, 6.0, s);
                        painter
                            .line_segment([c + Vec2::new(-9.0, 0.0), c + Vec2::new(9.0, 0.0)], s);
                        painter
                            .line_segment([c + Vec2::new(0.0, -9.0), c + Vec2::new(0.0, 9.0)], s);
                    }
                }
            }
        }

        // The shown plan's beams, cut by this view's plane.
        {
            let beams = super::overlays::shown_beams(self, slot);
            if !beams.is_empty() {
                super::overlays::draw_beams_2d(
                    &painter,
                    &beams,
                    vol,
                    plane,
                    view.slice,
                    &px_to_screen,
                );
            }
        }

        // The MedSAM2 prompt: the box belongs to the tool, not to the
        // crosshair, so it stays visible with ⌖ off - which is exactly how
        // it is drawn, with left-click navigation out of the way.
        if medsam2_show {
            if let Some(b) = &self.medsam2.prompt {
                if b.plane == plane {
                    let here = b.slice == view.slice;
                    let base = Color32::from_rgb(255, 205, 60);
                    let col = if here {
                        base
                    } else {
                        // On other slices the box is a reminder of where it
                        // is, not something to grab.
                        Color32::from_rgba_unmultiplied(255, 205, 60, 70)
                    };
                    let (lo, hi) = b.rect();
                    let r = Rect::from_two_pos(px_to_screen(lo), px_to_screen(hi));
                    painter.rect_stroke(
                        r,
                        0.0,
                        Stroke::new(if here { 2.0 } else { 1.0 }, col),
                        egui::StrokeKind::Middle,
                    );
                    if here {
                        for c in b.corners() {
                            painter.rect_filled(
                                Rect::from_center_size(px_to_screen(c), Vec2::splat(7.0)),
                                1.0,
                                col,
                            );
                        }
                        for (p, include) in &b.points {
                            let at = px_to_screen(*p);
                            let c = if *include {
                                Color32::from_rgb(90, 220, 130)
                            } else {
                                Color32::from_rgb(240, 95, 95)
                            };
                            painter.circle_filled(at, 4.5, c);
                            painter.circle_stroke(at, 4.5, Stroke::new(1.0, Color32::BLACK));
                        }
                    }
                }
            }
        }

        // The interactive segmentation prompts on this slice, bright, and
        // the ones on other slices of this view, faint.
        if nni_show {
            let marks = self
                .nni
                .marks
                .iter()
                .chain(self.nni.queue.iter())
                .chain(self.nni.drawing.iter());
            for m in marks.filter(|m| m.plane == plane) {
                let here = m.slice == view.slice;
                let base = if m.include {
                    Color32::from_rgb(90, 220, 130)
                } else {
                    Color32::from_rgb(240, 95, 95)
                };
                let col = if here { base } else { base.gamma_multiply(0.3) };
                let pts: Vec<Pos2> = m.pts.iter().map(|p| px_to_screen(*p)).collect();
                let stroke = Stroke::new(if here { 2.0 } else { 1.0 }, col);
                match m.tool {
                    interactive_seg::NniTool::Point => {
                        if here {
                            painter.circle_filled(pts[0], 4.5, col);
                            painter.circle_stroke(pts[0], 4.5, Stroke::new(1.0, Color32::BLACK));
                        } else {
                            painter.circle_stroke(pts[0], 3.0, stroke);
                        }
                    }
                    interactive_seg::NniTool::Box if pts.len() == 2 => {
                        painter.rect_stroke(
                            Rect::from_two_pos(pts[0], pts[1]),
                            0.0,
                            stroke,
                            egui::StrokeKind::Middle,
                        );
                    }
                    interactive_seg::NniTool::Scribble => {
                        painter.add(egui::Shape::line(pts, stroke));
                    }
                    interactive_seg::NniTool::Lasso => {
                        painter.add(egui::Shape::closed_line(pts, stroke));
                    }
                    _ => {}
                }
            }
        }

        // The Structure editor's drawn axis: a white line one slice thick,
        // in every view of its workspace. It is the same 3-D line
        // everywhere, so the other views show where it runs.
        if self.module_on(Module::StructureEditor) && struct_tools::axis_live(&self.tools) {
            if let Some(ax) = self.tools.axis.filter(|a| a.slot == slot) {
                let pa = vol.voxel_to_plane_pixel(plane, ax.a);
                let pb = vol.voxel_to_plane_pixel(plane, ax.b);
                let a = px_to_screen([pa[0] as f32, pa[1] as f32]);
                let b = px_to_screen([pb[0] as f32, pb[1] as f32]);
                let thick = vol.spacing[crate::contours::axis_of_plane(plane)] as f32 * zoom;
                painter.line_segment([a, b], Stroke::new(thick.max(1.5), Color32::WHITE));
                if self.tools.hand_axis {
                    for p in [a, b] {
                        painter.circle_stroke(p, 6.0, Stroke::new(1.0, Color32::WHITE));
                    }
                }
            }
        }

        // The 2D/3D registration's clip box, on the slices that cut it.
        if let Some(b) = self.reg2d3d_clip_shown(slot) {
            let (lo, hi) = b.corners();
            let corners: Vec<[f64; 3]> = (0..8)
                .map(|c| {
                    let p = crate::geometry::Vec3::new(
                        if c & 1 == 0 { lo.x } else { hi.x },
                        if c & 2 == 0 { lo.y } else { hi.y },
                        if c & 4 == 0 { lo.z } else { hi.z },
                    );
                    vol.voxel_to_plane_pixel(plane, vol.patient_to_voxel(p))
                })
                .collect();
            let depth = corners
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), c| {
                    (a.min(c[2]), b.max(c[2]))
                });
            let here = view.slice as f64;
            if here >= depth.0 - 0.5 && here <= depth.1 + 0.5 {
                let pts: Vec<Pos2> = corners
                    .iter()
                    .map(|c| px_to_screen([c[0] as f32, c[1] as f32]))
                    .collect();
                painter.rect_stroke(
                    Rect::from_points(&pts),
                    0.0,
                    Stroke::new(1.2, Color32::from_rgb(255, 210, 0)),
                    egui::StrokeKind::Middle,
                );
            }
        }

        // Crosshair.
        if self.show_crosshair {
            let cp = vol.voxel_to_plane_pixel(plane, slot_state.cursor);
            let c = px_to_screen([cp[0] as f32, cp[1] as f32]);
            let col = Color32::from_rgba_unmultiplied(120, 255, 120, 110);
            let s = Stroke::new(1.0, col);
            if rect.contains(Pos2::new(c.x, rect.center().y)) {
                painter.line_segment(
                    [Pos2::new(c.x, rect.top()), Pos2::new(c.x, rect.bottom())],
                    s,
                );
            }
            if rect.contains(Pos2::new(rect.center().x, c.y)) {
                painter.line_segment(
                    [Pos2::new(rect.left(), c.y), Pos2::new(rect.right(), c.y)],
                    s,
                );
            }
        }

        // Brush cursor and region-growing readout.
        if self.seg_tool != SegTool::None {
            let hover = ui
                .input(|i| i.pointer.hover_pos())
                .filter(|p| rect.contains(*p));
            // In the colour of what the tool acts on - the structure or the
            // segment - and red while the brush cuts.
            let subject_c = self.subject_color(slot);
            match self.seg_tool {
                SegTool::Brush | SegTool::Erase | SegTool::Nudge => {
                    if let Some(mp) = hover {
                        let erase = self.seg_tool != SegTool::Nudge
                            && ((self.seg_tool == SegTool::Erase) != ui.input(|i| i.modifiers.alt));
                        let col = if erase {
                            Color32::from_rgba_unmultiplied(255, 90, 90, 200)
                        } else {
                            let c = subject_c;
                            Color32::from_rgba_unmultiplied(c[0], c[1], c[2], 220)
                        };
                        painter.circle_stroke(
                            mp,
                            self.brush_radius_mm * zoom,
                            Stroke::new(1.5, col),
                        );
                    }
                }
                SegTool::Grow => {
                    if let Some(mp) = hover {
                        let s = Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 220, 0, 220));
                        painter
                            .line_segment([mp + Vec2::new(-6.0, 0.0), mp + Vec2::new(6.0, 0.0)], s);
                        painter
                            .line_segment([mp + Vec2::new(0.0, -6.0), mp + Vec2::new(0.0, 6.0)], s);
                    }
                    if let Some(g) = self.grow.as_ref().filter(|g| g.slot == slot) {
                        let vv = vol.spacing[0] * vol.spacing[1] * vol.spacing[2] / 1000.0;
                        painter.text(
                            rect.left_bottom() + Vec2::new(6.0, -22.0),
                            Align2::LEFT_BOTTOM,
                            format!(
                                "grow {:.1} cm³ · reach ×{:.2}{}",
                                self.grow_state.voxels.len() as f64 * vv,
                                g.level,
                                if g.capped { " · CAPPED" } else { "" }
                            ),
                            FontId::proportional(13.0),
                            Color32::from_rgb(255, 220, 0),
                        );
                    }
                }
                SegTool::Polygon | SegTool::Spline | SegTool::Freehand | SegTool::LiveWire => {
                    if let Some(mp) = hover {
                        let c = subject_c;
                        let s = Stroke::new(
                            1.5,
                            Color32::from_rgba_unmultiplied(c[0], c[1], c[2], 220),
                        );
                        painter
                            .line_segment([mp + Vec2::new(-7.0, 0.0), mp + Vec2::new(7.0, 0.0)], s);
                        painter
                            .line_segment([mp + Vec2::new(0.0, -7.0), mp + Vec2::new(0.0, 7.0)], s);
                    }
                }
                SegTool::None => {}
            }
        }

        // The interpolated slices, dashed: a preview of contours that do not
        // exist yet, and will not until they are accepted.
        if let Some((rings, c)) = self.interp_preview_at(slot, plane, view.slice) {
            let stroke = Stroke::new(1.6, Color32::from_rgba_unmultiplied(c[0], c[1], c[2], 190));
            for ring in &rings {
                let pts: Vec<Pos2> = ring.iter().map(|p| px_to_screen(*p)).collect();
                let n = pts.len();
                if n < 2 {
                    continue;
                }
                // Dashes by arc length, so the pattern does not change with
                // the density of the contour's points.
                let mut run = 0.0f32;
                for i in 0..n {
                    let a = pts[i];
                    let b = pts[(i + 1) % n];
                    let len = (b - a).length();
                    if (run / 7.0) as i32 % 2 == 0 {
                        painter.line_segment([a, b], stroke);
                    }
                    run += len.max(0.01);
                }
            }
        }

        // The contour under construction: the chain drawn so far, a rubber
        // band to the pointer and, dimmer, the edge that will close it.
        if let Some(pts) = self.draw_preview(slot, plane, view.slice) {
            let scr: Vec<Pos2> = pts
                .iter()
                .map(|v| {
                    let pp = vol.voxel_to_plane_pixel(plane, *v);
                    px_to_screen([pp[0] as f32, pp[1] as f32])
                })
                .collect();
            let c = self.subject_color(slot);
            let col = theme::rgb(c);
            if scr.len() >= 2 {
                painter.add(egui::Shape::line(scr.clone(), Stroke::new(1.8, col)));
            }
            if self.seg_tool != SegTool::Freehand {
                for p in &scr {
                    painter.circle_filled(*p, 2.5, col);
                }
            }
            let hover = ui
                .input(|i| i.pointer.hover_pos())
                .filter(|p| rect.contains(*p));
            if let (Some(mp), Some(first), Some(last)) = (hover, scr.first(), scr.last()) {
                // The live-wire's rubber band is the path along the edge,
                // not the straight line the other tools stretch.
                let wire = (self.seg_tool == SegTool::LiveWire)
                    .then(|| {
                        let px = screen_to_px(mp);
                        let v =
                            vol.plane_pixel_to_voxel(plane, view.slice, px[0] as f64, px[1] as f64);
                        self.livewire_preview(slot, plane, view.slice, v)
                    })
                    .flatten();
                match wire {
                    Some(path) => {
                        let band: Vec<Pos2> = path
                            .iter()
                            .map(|v| {
                                let pp = vol.voxel_to_plane_pixel(plane, *v);
                                px_to_screen([pp[0] as f32, pp[1] as f32])
                            })
                            .collect();
                        painter.add(egui::Shape::line(band, Stroke::new(1.8, col)));
                    }

                    None => {
                        painter.line_segment([*last, mp], Stroke::new(1.4, col));
                    }
                }
                painter.line_segment(
                    [mp, *first],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(c[0], c[1], c[2], 110)),
                );
            }
        }

        // Annotations.
        if self.show_labels {
            let n_slices = vol.plane_slice_count(plane);
            let both = self.comparing();
            let title = if both {
                format!("{} · {}", plane.title(), SLOT_NAMES[slot])
            } else {
                plane.title().to_string()
            };
            painter.text(
                rect.left_top() + Vec2::new(6.0, 4.0),
                Align2::LEFT_TOP,
                title,
                FontId::proportional(14.0),
                // Both workspaces read the same: the title says which one this
                // is, so it needs no colour code of its own.
                Color32::WHITE,
            );
            painter.text(
                rect.right_top() + Vec2::new(-6.0, 4.0),
                Align2::RIGHT_TOP,
                format!("{}/{}", view.slice + 1, n_slices),
                FontId::proportional(12.0),
                Color32::LIGHT_GRAY,
            );
            // Anatomical edge labels.
            let (dx, dy) = vol.plane_screen_dirs(plane);
            let lbl = |v| crate::geometry::direction_label(v);
            let f = FontId::proportional(12.0);
            let lc = Color32::from_rgb(120, 200, 255);
            painter.text(
                Pos2::new(rect.right() - 8.0, rect.center().y),
                Align2::RIGHT_CENTER,
                lbl(dx),
                f.clone(),
                lc,
            );
            painter.text(
                Pos2::new(rect.left() + 8.0, rect.center().y),
                Align2::LEFT_CENTER,
                lbl(dx * -1.0),
                f.clone(),
                lc,
            );
            painter.text(
                Pos2::new(
                    rect.center().x,
                    rect.bottom()
                        - if has_slider { 26.0 } else { 6.0 }
                        - if self.overlays.ruler[super::overlays::view_index(plane)] {
                            22.0
                        } else {
                            0.0
                        },
                ),
                Align2::CENTER_BOTTOM,
                lbl(dy),
                f.clone(),
                lc,
            );
            painter.text(
                Pos2::new(rect.center().x, rect.top() + 4.0),
                Align2::CENTER_TOP,
                lbl(dy * -1.0),
                f,
                lc,
            );
        }

        // What Settings > Viewer adds, and the dose legend: the scale along
        // the bottom, the cube in the lower left corner, the legend on the
        // right below the pane's buttons.
        let bottom = rect.bottom() - if has_slider { 26.0 } else { 6.0 };
        let vi = super::overlays::view_index(plane);
        if self.overlays.ruler[vi] {
            super::overlays::draw_ruler(&painter, rect, zoom, bottom - 14.0);
        }
        if self.overlays.orientation_cube[vi] {
            // The cube holds this view's slice where it lies in the volume.
            let (dx, dy) = vol.plane_screen_dirs(plane);
            super::overlays::draw_cube_2d(
                &painter,
                Pos2::new(rect.left() + 32.0, bottom - 24.0),
                dx,
                dy,
                super::overlays::cube_plane(vol, plane, view.slice as f64),
            );
        }
        if self
            .dose_legend
            .shows(dose_display::legend_view(Some(plane)))
        {
            // The bar's buttons, and the legend's own switch.
            let n = if self.pane_buttons_hidden { 3 } else { 9 };
            let below = super::pane_windows::bar_cells(rect, rect.top() + 22.0, &vec![24.0; n])
                .iter()
                .map(|c| c.bottom())
                .fold(rect.top() + 42.0, f32::max);
            self.draw_dose_legend(&painter, slot, Pos2::new(rect.right() - 6.0, below + 6.0));
        }

        // Loading overlay.
        if self.loading.is_some() {
            painter.rect_filled(rect, 0.0, Color32::from_rgba_unmultiplied(0, 0, 0, 140));
            if first && slot == 0 {
                if let Some(job) = &self.loading {
                    painter.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        format!("⏳ {}", job.progress.get()),
                        FontId::proportional(15.0),
                        Color32::WHITE,
                    );
                }
            }
        }
    }

    /// One viewport's controls and pointer: the corner buttons, then what a
    /// click, a drag, the wheel or a key over the image does, worked out
    /// while the view is borrowed and applied after.
    fn view_pointer(
        &mut self,
        ui: &mut egui::Ui,
        slot: usize,
        idx: usize,
        frame: &ViewFrame,
        has_slider: bool,
    ) {
        let ViewFrame {
            plane,
            rect,
            w_px,
            h_px,
            sx,
            sy,
            vol_spacing,
            fit_zoom,
            zoom,
            img_rect,
            ..
        } = *frame;
        let Some(study) = &self.slots[slot].study else {
            return;
        };
        let vol = &study.volume;
        let view = &self.slots[slot].views[idx];
        // While the MedSAM2 box is live the left button belongs to it.
        let medsam2_box = self.medsam2_drawing_in(slot, plane);
        // The interactive prompts take the left button unless a brush is
        // picked.
        let nni_live = self.nni_drawing_in(slot) && self.seg_tool == SegTool::None;
        let screen_to_px = |s: Pos2| -> [f32; 2] {
            [
                (s.x - img_rect.left()) / (sx as f32 * zoom) - 0.5,
                (s.y - img_rect.top()) / (sy as f32 * zoom) - 0.5,
            ]
        };

        // ---- corner buttons: play, reset view & maximize / restore layout ----
        // Their rectangles are needed here (the viewport handlers below ignore
        // any pointer activity over them), but the buttons themselves are
        // registered *after* the viewport interaction: the last widget at a
        // position is the topmost one, so they get the hover - and show their
        // tooltips - instead of the full-viewport rectangle underneath.
        let is_max = self.pane_is_max(ui, slot, PaneKind::Plane(plane));
        let by = rect.top() + 22.0; // below the slice counter
                                    // The fold: everything to the left of it goes away with it, leaving
                                    // the pane with a maximize, a close and an arrow over the image.
        let folded = self.pane_buttons_hidden;
        // Playing through the slices of this view, and through the phases of
        // the 4D group the workspace is showing. Each button exists only where
        // there is something to play: a single-slice series has no stack to
        // run, and a series that belongs to no 4D group has no phases.
        let slices_here = has_slider;
        let phases_here = self.fourd_phases(slot).is_some();
        // Right to left: maximize, close, the fold, out of the row into a
        // window of its own, reset, then the camera's own three (the same
        // three, in the same place, as a 3D pane's bar) and the play
        // buttons - wider than the glyph buttons beside them: these carry
        // `3D` / `4D` as well, and that is what tells the two apart. A pane
        // too narrow for one line has them in lines of equal length.
        let mut widths = vec![24.0; 8];
        if slices_here {
            widths.push(38.0);
        }
        if phases_here {
            widths.push(38.0);
        }
        // The dose legend's switch for this view, while this workspace
        // draws a dose: the legend can be put on a view and taken off it
        // where it is seen, as well as in the module. A folded bar keeps
        // it, beside its arrow: it is about what is over the image.
        let legend_here = self.dose_mode != DoseMode::Off
            && self.slots[slot].dose_shown
            && self.slots[slot]
                .study
                .as_ref()
                .is_some_and(|st| !st.doses.is_empty());
        if legend_here {
            widths.push(24.0);
        }
        let cells = super::pane_windows::bar_cells(rect, by, &widths);
        let legend_rect = if legend_here && folded {
            cells[2]
        } else if legend_here {
            cells[widths.len() - 1]
        } else {
            Rect::NOTHING
        };
        // Folded, the bar is two buttons: maximize and the arrow that
        // brings the rest back; the close goes with the others.
        let (max_rect, close_rect, fold_rect) = if folded {
            (cells[0], Rect::NOTHING, cells[1])
        } else {
            (cells[0], cells[1], cells[2])
        };
        let (detach_rect, fit_rect) = (cells[3], cells[4]);
        let (hand_rect, zout_rect, zin_rect) = (cells[5], cells[6], cells[7]);
        let play3_rect = if slices_here { cells[8] } else { Rect::NOTHING };
        let play4_rect = if phases_here {
            cells[if slices_here { 9 } else { 8 }]
        } else {
            Rect::NOTHING
        };
        let (pointer_pos, any_click) =
            ui.input(|i| (i.pointer.interact_pos(), i.pointer.any_click()));
        // The slice scrubber along the bottom edge belongs to the same
        // family: the pointer is over a control, not over the image.
        let slider_rect = if has_slider {
            Self::slider_strip(rect).expand2(egui::vec2(0.0, 5.0))
        } else {
            Rect::NOTHING
        };
        let over_buttons = pointer_pos
            .map(|p| {
                max_rect.contains(p)
                    || close_rect.contains(p)
                    || fold_rect.contains(p)
                    || (!folded
                        && (detach_rect.contains(p)
                            || fit_rect.contains(p)
                            || hand_rect.contains(p)
                            || zout_rect.contains(p)
                            || zin_rect.contains(p)
                            || (slices_here && play3_rect.contains(p))
                            || (phases_here && play4_rect.contains(p))))
                    || (legend_here && legend_rect.contains(p))
                    || slider_rect.contains(p)
            })
            .unwrap_or(false);

        // ---- interaction ----
        let resp = ui.interact(
            rect,
            egui::Id::new(("viewport", slot, idx)),
            Sense::click_and_drag(),
        );

        let max_resp = ui
            .put(
                max_rect,
                egui::Button::new(if is_max { "⊞" } else { "⛶" }).small(),
            )
            .tip(if is_max {
                "Restore the row"
            } else {
                "Maximize this view"
            })
            // Three panes carry this button: which one is in the name.
            .named_with(|| {
                let what = if is_max {
                    "Restore the row from"
                } else {
                    "Maximize"
                };
                format!("{what} {}", plane.title())
            });
        let close_resp = (!folded).then(|| {
            Self::close_button(ui, close_rect).named_with(|| format!("Close {}", plane.title()))
        });
        let fold_resp = ui
            .put(
                fold_rect,
                egui::Button::new(if folded { "◀" } else { "▶" }).small(),
            )
            .tip(if folded {
                "Show the pane buttons"
            } else {
                "Hide the pane buttons"
            });
        // Folded, the rest of the bar is not drawn at all - not drawn dim,
        // not drawn small. A viewport with nothing over the anatomy is the
        // point of folding it.
        let mut fit_resp = None;
        let mut hand_resp = None;
        let mut zout_resp = None;
        let mut zin_resp = None;
        let mut clicked_detach = false;
        if !folded {
            clicked_detach = self.detach_button(ui, detach_rect, slot, PaneKind::Plane(plane));
            fit_resp = Some(
                ui.put(fit_rect, egui::Button::new("⟲").small())
                    .tip("Reset the view"),
            );
            hand_resp = Some(
                ui.put(
                    hand_rect,
                    egui::Button::selectable(self.hand_pan, "✋")
                        .frame_when_inactive(true)
                        .small(),
                )
                .tip("Pan: drag to move the image"),
            );
            zout_resp = Some(
                ui.put(zout_rect, egui::Button::new("➖").small())
                    .tip("Zoom out"),
            );
            zin_resp = Some(
                ui.put(zin_rect, egui::Button::new("➕").small())
                    .tip("Zoom in"),
            );
        }
        let slice_target = play::PlayTarget::Slices { slot, view: idx };
        let phase_target = play::PlayTarget::Phases { slot };
        let mut clicked_play3 = false;
        if slices_here && !folded {
            let on = self.is_playing(slice_target);
            let resp = ui
                .put(
                    play3_rect,
                    egui::Button::new(if on { "⏸3D" } else { "▶3D" }).small(),
                )
                .on_hover_text(if on { "Stop" } else { "Play the slices" });
            clicked_play3 = resp.clicked()
                || (any_click && pointer_pos.map(|p| play3_rect.contains(p)).unwrap_or(false));
        }
        let mut clicked_play4 = false;
        if phases_here && !folded {
            let on = self.is_playing(phase_target);
            let resp = ui
                .put(
                    play4_rect,
                    egui::Button::new(if on { "⏸4D" } else { "▶4D" }).small(),
                )
                .on_hover_text(if on { "Stop" } else { "Play the 4D phases" });
            clicked_play4 = resp.clicked()
                || (any_click && pointer_pos.map(|p| play4_rect.contains(p)).unwrap_or(false));
        }
        if legend_here {
            let vi = dose_display::legend_view(Some(plane));
            let on = self.dose_legend.views[vi];
            let resp = ui
                .put(
                    legend_rect,
                    egui::Button::selectable(on, "🎨")
                        .frame_when_inactive(true)
                        .small(),
                )
                .tip(if on {
                    "Hide the dose legend on this view"
                } else {
                    "Show the dose legend on this view"
                })
                .named_with(|| format!("Dose legend on {}", plane.title()));
            if resp.clicked() || (any_click && pointer_pos.is_some_and(|p| legend_rect.contains(p)))
            {
                // Written by `persist_dose_display` at the end of the frame.
                self.dose_legend.views[vi] = !on;
            }
        }
        let clicked_max = max_resp.clicked()
            || (any_click && pointer_pos.map(|p| max_rect.contains(p)).unwrap_or(false));
        let clicked_fold = fold_resp.clicked()
            || (any_click && pointer_pos.map(|p| fold_rect.contains(p)).unwrap_or(false));
        let clicked_close = close_resp.as_ref().is_some_and(|r| r.clicked())
            || (any_click && pointer_pos.map(|p| close_rect.contains(p)).unwrap_or(false));
        // A folded bar has no buttons under the pointer, so a click in the
        // space where one used to be belongs to the image.
        let hit = |r: Rect, resp: &Option<egui::Response>| {
            resp.as_ref().is_some_and(|x| x.clicked())
                || (!folded && any_click && pointer_pos.map(|p| r.contains(p)).unwrap_or(false))
        };
        let clicked_detach = clicked_detach
            || (!folded && any_click && pointer_pos.is_some_and(|p| detach_rect.contains(p)));
        let clicked_fit = hit(fit_rect, &fit_resp);
        let clicked_hand = hit(hand_rect, &hand_resp);
        let clicked_zout = hit(zout_rect, &zout_resp);
        let clicked_zin = hit(zin_rect, &zin_resp);
        // (applied below, in the mutable phase)
        let n_slices = vol.plane_slice_count(plane);
        let seg_active = self.seg_tool != SegTool::None;
        let cur_slice = view.slice;

        let mut new_slice = None;
        // A step of the wheel's own size, about the middle of the view: the
        // pan is left alone, so what is in the centre stays in the centre.
        let mut new_zoom = (clicked_zin || clicked_zout).then(|| {
            let step = if clicked_zin { 1.25 } else { 1.0 / 1.25 };
            (zoom * step).clamp(fit_zoom * 0.2, fit_zoom * 40.0)
        });
        let mut new_pan = None;
        let mut new_cursor = None;
        let mut wl_delta = None;
        let mut reset_view = false;
        let mut new_accum = None;
        let mut new_brush = None;

        if resp.hovered() {
            let (wheel_lines, brush_lines, zoom_delta, pointer) = ui.input(|i| {
                let mut lines = 0.0f32;
                let mut brush = 0.0f32;
                for e in &i.events {
                    if let egui::Event::MouseWheel {
                        unit,
                        delta,
                        modifiers,
                        ..
                    } = e
                    {
                        let scale = match unit {
                            egui::MouseWheelUnit::Line => 1.0,
                            egui::MouseWheelUnit::Point => 1.0 / 40.0,
                            egui::MouseWheelUnit::Page => 10.0,
                        };
                        if modifiers.shift && seg_active {
                            // Some platforms report shift+wheel horizontally.
                            brush += (delta.y + delta.x) * scale;
                        } else if !(modifiers.ctrl || modifiers.command) {
                            lines += delta.y * scale;
                        }
                    }
                }
                (lines, brush, i.zoom_delta(), i.pointer.hover_pos())
            });
            if brush_lines.abs() > 0.0 {
                new_brush =
                    Some((self.brush_radius_mm * (brush_lines * 0.12).exp()).clamp(0.5, 80.0));
            }
            if (zoom_delta - 1.0).abs() > 1e-4 {
                // Keep the point under the cursor fixed while zooming.
                let z0 = zoom;
                let z1 = (z0 * zoom_delta).clamp(fit_zoom * 0.2, fit_zoom * 40.0);
                if let Some(mp) = pointer {
                    let rel = (mp - rect.center()) / z0 - view.pan;
                    let pan1 = (mp - rect.center()) / z1 - rel;
                    new_pan = Some(pan1);
                }
                new_zoom = Some(z1);
            }
            if wheel_lines.abs() > 0.0 {
                let acc = view.scroll_accum + wheel_lines;
                let steps = acc.trunc() as i64;
                new_accum = Some(acc - steps as f32);
                if steps != 0 && n_slices > 0 {
                    let s = (view.slice as i64 - steps).clamp(0, n_slices as i64 - 1) as usize;
                    new_slice = Some(s);
                }
            }
        }

        // Left-click crosshair navigation only while the crosshair is shown
        // and no segmentation tool holds the left button; with ⌖ off, slices
        // change only by scrolling the hovered view.
        // While the editor's *Draw axis* is on, a left drag in this workspace
        // draws the axis instead.
        // The editor's hands and axis follow the module, not the panel: a
        // hidden right panel must not drop them.
        let editor_here = self.module_on(Module::StructureEditor)
            && self.tools.slot == slot
            && !seg_active
            && !medsam2_box
            && !nni_live;
        let hand_struct = editor_here && self.tools.hand_struct;
        let hand_axis = editor_here
            && struct_tools::axis_live(&self.tools)
            && self.tools.hand_axis
            && self.tools.axis.is_some_and(|a| a.slot == slot);
        // A kept axis is finished: the left button belongs to the crosshair
        // again, and only the ✋ hand still moves the line.
        let axis_draw = editor_here
            && self.tools.axis_draw
            && !self.tools.axis_keep
            && !hand_axis
            && !hand_struct;
        // The two hands: the drag's motion as a difference of voxel
        // positions, so a flipped view axis comes out right.
        let mut hand_move: Option<([f64; 3], bool)> = None;
        let mut hand_done = false;
        if (hand_struct || hand_axis) && !over_buttons {
            hand_done = hand_struct && resp.drag_stopped_by(egui::PointerButton::Primary);
            let start = resp.drag_started_by(egui::PointerButton::Primary);
            if start || resp.dragged_by(egui::PointerButton::Primary) {
                if let Some(mp) = resp.interact_pointer_pos() {
                    let d = resp.drag_delta();
                    let now = screen_to_px(mp);
                    let before = screen_to_px(mp - d);
                    let a =
                        vol.plane_pixel_to_voxel(plane, view.slice, now[0] as f64, now[1] as f64);
                    let b = vol.plane_pixel_to_voxel(
                        plane,
                        view.slice,
                        before[0] as f64,
                        before[1] as f64,
                    );
                    hand_move = Some(([a[0] - b[0], a[1] - b[1], a[2] - b[2]], start));
                }
            }
        }
        let mut axis_to: Option<([f64; 3], bool)> = None;
        if axis_draw && !over_buttons {
            let start = resp.drag_started_by(egui::PointerButton::Primary);
            if start || resp.dragged_by(egui::PointerButton::Primary) {
                if let Some(mp) = resp.interact_pointer_pos() {
                    let px = screen_to_px(mp);
                    let vxl =
                        vol.plane_pixel_to_voxel(plane, view.slice, px[0] as f64, px[1] as f64);
                    axis_to = Some((vxl, start));
                }
            }
        }
        if self.show_crosshair
            && !seg_active
            && !medsam2_box
            && !nni_live
            && !axis_draw
            && !hand_struct
            && !hand_axis
            && !self.hand_pan
            && (resp.dragged_by(egui::PointerButton::Primary) || resp.clicked())
            && !over_buttons
        {
            if let Some(mp) = resp.interact_pointer_pos() {
                let px = screen_to_px(mp);
                let vxl = vol.plane_pixel_to_voxel(plane, view.slice, px[0] as f64, px[1] as f64);
                new_cursor = Some(vxl);
            }
        }

        // Segmentation tools on the left button.
        let mut paint_to: Option<([f64; 3], bool)> = None;
        let mut paint_done = false;
        let mut grow_start: Option<([f64; 3], f32)> = None;
        let mut grow_move: Option<f32> = None;
        let mut grow_done = false;
        let mut draw_click: Option<[f64; 3]> = None;
        let mut draw_drag: Option<[f64; 3]> = None;
        let mut draw_close = false;
        let mut nudge_to: Option<[f64; 3]> = None;
        let mut nudge_done = false;
        let mut cbrush_to: Option<([f64; 3], bool)> = None;
        let mut cbrush_done = false;
        let mut pick_at: Option<[f64; 3]> = None;
        // What the tools act on here: the same gesture lands in a
        // structure's contours or in a segment's voxels.
        let on_structure = self.edit_subject(slot) == super::seg_edit::EditSubject::Structure;
        if seg_active && !over_buttons {
            let to_voxel = |mp: Pos2| {
                let px = screen_to_px(mp);
                vol.plane_pixel_to_voxel(plane, cur_slice, px[0] as f64, px[1] as f64)
            };
            match self.seg_tool {
                // Paint and Erase, Alt reversing either: the contour brush
                // on a structure, the voxel brush on a segment.
                SegTool::Brush | SegTool::Erase => {
                    let erase = (self.seg_tool == SegTool::Erase) != ui.input(|i| i.modifiers.alt);
                    if resp.dragged_by(egui::PointerButton::Primary) || resp.clicked() {
                        if let Some(mp) = resp.interact_pointer_pos() {
                            if on_structure {
                                cbrush_to = Some((to_voxel(mp), erase));
                            } else {
                                paint_to = Some((to_voxel(mp), erase));
                            }
                        }
                    }
                    if resp.drag_stopped_by(egui::PointerButton::Primary) || resp.clicked() {
                        if on_structure {
                            cbrush_done = true;
                        } else {
                            paint_done = true;
                        }
                    }
                }
                SegTool::Grow => {
                    if resp.drag_started_by(egui::PointerButton::Primary)
                        || (resp.clicked() && self.grow.is_none())
                    {
                        if let Some(mp) = resp.interact_pointer_pos() {
                            grow_start = Some((to_voxel(mp), mp.y));
                        }
                    } else if resp.dragged_by(egui::PointerButton::Primary) {
                        if let Some(mp) = resp.interact_pointer_pos() {
                            grow_move = Some(mp.y);
                        }
                    }
                    if resp.drag_stopped_by(egui::PointerButton::Primary) || resp.clicked() {
                        grow_done = true;
                    }
                }
                // Click by click, closed with the right button, Enter or a
                // double click; Ctrl-click picks the structure under the
                // pointer instead, the way a pick tool does.
                SegTool::Polygon | SegTool::Spline | SegTool::LiveWire => {
                    let ctrl = ui.input(|i| i.modifiers.command || i.modifiers.ctrl);
                    if resp.clicked() {
                        if let Some(mp) = resp.interact_pointer_pos() {
                            if ctrl {
                                pick_at = Some(to_voxel(mp));
                            } else {
                                draw_click = Some(to_voxel(mp));
                            }
                        }
                    }
                    if resp.clicked_by(egui::PointerButton::Secondary) || resp.double_clicked() {
                        draw_close = true;
                    }
                }
                // One drag, one contour.
                SegTool::Freehand => {
                    let ctrl = ui.input(|i| i.modifiers.command || i.modifiers.ctrl);
                    if ctrl && resp.clicked() {
                        if let Some(mp) = resp.interact_pointer_pos() {
                            pick_at = Some(to_voxel(mp));
                        }
                    } else if resp.drag_started_by(egui::PointerButton::Primary) {
                        if let Some(mp) = resp.interact_pointer_pos() {
                            draw_click = Some(to_voxel(mp));
                        }
                    } else if resp.dragged_by(egui::PointerButton::Primary) {
                        if let Some(mp) = resp.interact_pointer_pos() {
                            draw_drag = Some(to_voxel(mp));
                        }
                    }
                    if resp.drag_stopped_by(egui::PointerButton::Primary) {
                        draw_close = true;
                    }
                }
                // Push the outline around: every sample of the drag moves the
                // vertices within the tool radius.
                SegTool::Nudge => {
                    if resp.dragged_by(egui::PointerButton::Primary) {
                        if let Some(mp) = resp.interact_pointer_pos() {
                            nudge_to = Some(to_voxel(mp));
                        }
                    }
                    if resp.drag_stopped_by(egui::PointerButton::Primary) || resp.clicked() {
                        nudge_done = true;
                    }
                }
                SegTool::None => {}
            }
        }
        // The MedSAM2 box: press to start, grab a corner or move it; drag to
        // size it; release to commit. Include / exclude clicks go through the
        // same press.
        let mut box_press: Option<([f32; 2], f32)> = None;
        let mut box_drag: Option<[f32; 2]> = None;
        let mut box_release = false;
        if medsam2_box && !over_buttons {
            if resp.drag_started_by(egui::PointerButton::Primary) || resp.clicked() {
                if let Some(mp) = resp.interact_pointer_pos() {
                    // The grab tolerance is a screen distance, so it has to be
                    // converted into the pixel units the box is kept in.
                    let tol = box_seg::HANDLE_GRAB / (sx as f32 * zoom).max(1e-3);
                    box_press = Some((screen_to_px(mp), tol));
                }
            } else if resp.dragged_by(egui::PointerButton::Primary) {
                if let Some(mp) = resp.interact_pointer_pos() {
                    box_drag = Some(screen_to_px(mp));
                }
            }
            if resp.drag_stopped_by(egui::PointerButton::Primary) || resp.clicked() {
                box_release = true;
            }
        }
        // Interactive segmentation: press, drag and release make a point,
        // a box, a stroke or an outline on this slice.
        let mut nni_press: Option<[f32; 2]> = None;
        let mut nni_drag: Option<[f32; 2]> = None;
        let mut nni_release = false;
        if nni_live && !over_buttons {
            if resp.drag_started_by(egui::PointerButton::Primary) || resp.clicked() {
                if let Some(mp) = resp.interact_pointer_pos() {
                    nni_press = Some(screen_to_px(mp));
                }
            } else if resp.dragged_by(egui::PointerButton::Primary) {
                if let Some(mp) = resp.interact_pointer_pos() {
                    nni_drag = Some(screen_to_px(mp));
                }
            }
            if resp.drag_stopped_by(egui::PointerButton::Primary) || resp.clicked() {
                nni_release = true;
            }
        }
        if resp.dragged_by(egui::PointerButton::Secondary) {
            let d = resp.drag_delta();
            wl_delta = Some((d.x, d.y));
        }
        if resp.dragged_by(egui::PointerButton::Middle) {
            let d = resp.drag_delta();
            new_pan = Some(view.pan + d / zoom);
        }
        // The hand: the left button moves the image, as the middle one
        // always does, and the tools that own the left button keep it.
        if self.hand_pan
            && !over_buttons
            && !seg_active
            && !medsam2_box
            && !nni_live
            && !axis_draw
            && !hand_struct
            && !hand_axis
            && resp.dragged_by(egui::PointerButton::Primary)
        {
            new_pan = Some(view.pan + resp.drag_delta() / zoom);
        }
        let hovered = resp.hovered();

        // Apply interactions (mutable phase).
        if clicked_fold {
            self.pane_buttons_hidden = !self.pane_buttons_hidden;
            // Straight to disk: this is a preference, and the one thing
            // worse than a fold that is not remembered is one that is
            // remembered only if the program is closed the right way.
            self.persist_settings();
        }
        if clicked_hand {
            self.hand_pan = !self.hand_pan;
        }
        if clicked_max {
            self.toggle_pane_max(ui, slot, PaneKind::Plane(plane));
        }
        if clicked_detach {
            self.toggle_detached(slot, PaneKind::Plane(plane));
        }
        if clicked_close {
            self.remove_from_row(slot, PaneKind::Plane(plane));
        }
        if clicked_fit {
            reset_view = true;
        }
        if clicked_play3 || clicked_play4 {
            let now = ui.input(|i| i.time);
            let target = if clicked_play3 {
                slice_target
            } else {
                phase_target
            };
            // Which pane the run belongs to, for a recording of it.
            self.play.from_pane = Some((slot, PaneKind::Plane(plane)));
            self.toggle_play(target, now);
        }
        if hovered {
            self.hovered_slot = slot;
        }
        if let Some(a) = new_accum {
            self.slots[slot].views[idx].scroll_accum = a;
        }
        if let Some(s) = new_slice {
            self.slots[slot].views[idx].slice = s;
            self.carry_slice(slot, idx, s);
        }
        if let Some(z) = new_zoom {
            self.slots[slot].views[idx].zoom = z;
            self.carry_view(slot, idx, Some(z), None);
        }
        if let Some(p) = new_pan {
            self.slots[slot].views[idx].pan = p;
            self.carry_view(slot, idx, None, Some(p));
        }
        if reset_view {
            self.slots[slot].views[idx].zoom = 0.0;
            self.slots[slot].views[idx].pan = Vec2::ZERO;
            // Also put the crosshair back at the volume center, which returns
            // this slot's three views to their default (central) slices.
            self.center_cursor(slot);
            self.carry_view(slot, idx, Some(0.0), Some(Vec2::ZERO));
        }
        if let Some((dx, dy)) = wl_delta {
            let (c, w) = self.window_of(slot);
            let w = (w * (1.0 + dx * 0.005)).clamp(self.min_window_width(slot), 30000.0);
            self.set_window(slot, c + dy * w * 0.002, w);
            self.forget_preset(slot);
        }
        if let Some(c) = new_cursor {
            self.set_cursor(slot, c, idx);
        }
        if let Some(r) = new_brush {
            self.brush_radius_mm = r;
        }
        if let Some((d_vox, start)) = hand_move {
            if hand_axis {
                let grab_at = resp.interact_pointer_pos().map(screen_to_px);
                self.drag_axis(slot, plane, d_vox, start, grab_at, sx as f32 * zoom);
            } else {
                let sp = vol_spacing;
                let shift = [d_vox[0] * sp[0], d_vox[1] * sp[1], d_vox[2] * sp[2]];
                self.drag_structure(slot, shift, start);
            }
        }
        if hand_done {
            // One finished drag is one move for the dynamic dose log.
            self.tools.move_seq += 1;
            self.end_contour_stroke();
        }
        if let Some((vxl, start)) = axis_to {
            let t = &mut self.tools;
            match (&mut t.axis, start) {
                (Some(ax), false) if ax.slot == slot => ax.b = vxl,
                _ => {
                    t.axis = Some(struct_tools::DrawnAxis {
                        slot,
                        a: vxl,
                        b: vxl,
                    })
                }
            }
        }
        if let Some((p, tol)) = box_press {
            self.medsam2_press(plane, cur_slice, p, tol);
        }
        if let Some(p) = box_drag {
            self.medsam2_drag(p);
        }
        if box_release {
            self.medsam2_release([w_px, h_px]);
        }
        if let Some(p) = nni_press {
            self.nni_press(plane, cur_slice, p);
        }
        if let Some(p) = nni_drag {
            self.nni_drag(p);
        }
        if nni_release {
            self.nni_release();
        }
        if let Some((vxl, erase)) = paint_to {
            self.apply_brush(slot, plane, cur_slice, vxl, erase);
        }
        if paint_done {
            self.end_paint_stroke(slot);
        }
        if let Some((seed, y)) = grow_start {
            self.begin_grow(slot, seed, y);
        }
        if let Some(y) = grow_move {
            self.update_grow(y);
        }
        if grow_done {
            self.commit_grow();
        }
        // A stroke in an MPR view makes the volume the tools' target again
        // (a planar pane made itself the target with its last stroke).
        if draw_click.is_some()
            || draw_drag.is_some()
            || cbrush_to.is_some()
            || nudge_to.is_some()
            || pick_at.is_some()
            || paint_to.is_some()
        {
            self.planar2d.target = None;
        }
        if let Some(v) = pick_at {
            self.pick_subject_at(slot, plane, v);
        }
        if let Some(v) = draw_click {
            if self.seg_tool == SegTool::LiveWire {
                self.livewire_click(slot, plane, cur_slice, v);
            } else {
                self.draw_point(slot, plane, cur_slice, v);
            }
        }
        if let Some(v) = draw_drag {
            self.draw_point(slot, plane, cur_slice, v);
        }
        if draw_close {
            self.commit_draw();
        }
        if let Some(to) = nudge_to {
            let first = !matches!(self.paint_last, Some((s, _)) if s == slot);
            let from = match self.paint_last {
                Some((s, p)) if s == slot => p,
                _ => to,
            };
            let radius = self.brush_radius_mm as f64;
            if on_structure {
                self.nudge_contour(slot, plane, cur_slice, from, to, radius, first);
            } else {
                self.seg_nudge(slot, plane, cur_slice, from, to, radius);
            }
            self.paint_last = Some((slot, to));
        }
        if nudge_done {
            self.paint_last = None;
            self.end_contour_stroke();
            self.end_seg_nudge();
        }
        if let Some((v, erase)) = cbrush_to {
            let first = !matches!(self.paint_last, Some((s, _)) if s == slot);
            let from = match self.paint_last {
                Some((s, p)) if s == slot => p,
                _ => v,
            };
            let radius = self.brush_radius_mm as f64;
            self.contour_brush(
                slot,
                plane,
                cur_slice,
                from,
                v,
                radius,
                erase,
                first,
                cbrush_done,
            );
            self.paint_last = Some((slot, v));
        }
        if cbrush_done {
            self.paint_last = None;
            self.end_contour_stroke();
        }
    }

    /// Set the crosshair of `slot` (voxel coords), sync its other two views,
    /// and - when study linking is on - propagate the same patient-space
    /// point to the other study.
    pub(super) fn set_cursor(&mut self, slot: usize, c: [f64; 3], source_view: usize) {
        let Some(study) = &self.slots[slot].study else {
            return;
        };
        if !study.has_volume() {
            return;
        }
        let dims = study.volume.dims;
        // `saturating_sub`, not `- 1`: a zero dimension would make the upper
        // bound negative and `clamp` panics on min > max.
        let clamped = [
            c[0].clamp(0.0, dims[0].saturating_sub(1) as f64),
            c[1].clamp(0.0, dims[1].saturating_sub(1) as f64),
            c[2].clamp(0.0, dims[2].saturating_sub(1) as f64),
        ];
        let patient = study
            .volume
            .voxel_to_patient(clamped[0], clamped[1], clamped[2]);
        self.slots[slot].cursor = clamped;
        self.sync_views_to_cursor(slot, Some(source_view));

        if !self.link_studies {
            return;
        }
        // Every other open workspace follows, each through its own answer
        // to "where is this point on your image".
        for other in self.open_slots() {
            if other == slot {
                continue;
            }
            let Some(ostudy) = &self.slots[other].study else {
                continue;
            };
            // Map through the registration transform when one exists.
            // The transform maps fixed-slot patient coordinates into the
            // moving slot; clicks on the moving study use the inverse.
            let target = match &self.registration {
                Some(reg) if reg.shows_fixed(slot, &self.slots) => {
                    reg.result.transform.map(patient)
                }
                Some(reg) if reg.shows_moving(slot, &self.slots) => {
                    reg.result.transform.unmap(patient)
                }
                _ => patient,
            };
            if !ostudy.has_volume() {
                continue;
            }
            let odims = ostudy.volume.dims;
            let oc = ostudy.volume.patient_to_voxel(target);
            self.slots[other].cursor = [
                oc[0].clamp(0.0, odims[0].saturating_sub(1) as f64),
                oc[1].clamp(0.0, odims[1].saturating_sub(1) as f64),
                oc[2].clamp(0.0, odims[2].saturating_sub(1) as f64),
            ];
            self.sync_views_to_cursor(other, None);
        }
    }

    /// Update slice indices of a slot's views to follow its cursor
    /// (skipping the view the user is interacting with, if any).
    pub(super) fn sync_views_to_cursor(&mut self, slot: usize, skip_view: Option<usize>) {
        let Some(study) = &self.slots[slot].study else {
            return;
        };
        let cursor = self.slots[slot].cursor;
        let mut new_slices = [None; 3];
        for (i, out) in new_slices.iter_mut().enumerate() {
            if skip_view == Some(i) {
                continue;
            }
            let pl = self.slots[slot].views[i].plane;
            let sc = match pl {
                ViewPlane::Axial => cursor[2],
                ViewPlane::Sagittal => cursor[0],
                ViewPlane::Coronal => cursor[1],
            };
            let max = study.volume.plane_slice_count(pl).saturating_sub(1);
            *out = Some((sc.round().max(0.0) as usize).min(max));
        }
        for (view, s) in self.slots[slot].views.iter_mut().zip(new_slices) {
            if let Some(s) = s {
                view.slice = s;
            }
        }
    }

    /// Rebuild per-view textures & cached geometry when their inputs changed.
    pub(super) fn refresh_view_caches(&mut self, ctx: &egui::Context, slot: usize, idx: usize) {
        // No voxels, no textures: a 0 × 0 image is not a valid wgpu texture,
        // and every reformat below would be reading an empty buffer.
        if !self.slots[slot].has_volume() {
            return;
        }
        // Pre-compute hashes that need `&self` before borrowing mutably.
        let dose_hash = self.dose_settings_hash(slot);
        let contour_hash = self.contour_settings_hash(slot);
        let settings_gen = self.settings_gen;
        let seg_hash = self.seg_overlay_hash(slot);
        // Segments the unfolded sections are about, drawn at twice the
        // opacity; part of the overlay's key, since the focus moves with the
        // pointer and not with any generation counter.
        let focused_segs = self.focused_segs(slot);
        let seg_hash = focused_segs
            .iter()
            .fold(seg_hash, |h, &i| mix(h, 0xF0C5 + i as u64));
        // The tick box on the segmentation series row. `seg_series_idx` still
        // reports the active series to the editing tools; only the overlay
        // below is held back.
        let seg_idx = self.slots[slot]
            .segs_shown
            .then(|| self.slots[slot].seg_series_idx())
            .flatten();
        let grow_here = self.grow.as_ref().is_some_and(|g| g.slot == slot);
        // The classes ticked in a waiting auto-segmentation run.
        let preview = self.autoseg_preview(slot);
        let seg_hash = preview.as_ref().map_or(seg_hash, |p| mix(seg_hash, p.key));
        // The posture window's Jacobian wash, under the segments.
        let wash = self.posture_wash(slot);
        let seg_hash = wash.as_ref().map_or(seg_hash, |(_, _, gen, scan)| {
            mix(seg_hash, 0x3A5C_0000 ^ *gen ^ ((*scan as u64) << 40))
        });
        let (wc, ww) = self.window_of(slot);
        let dose_on = self.dose_mode != DoseMode::Off && self.slots[slot].dose_shown;
        let contours_on = self.show_contours && self.slots[slot].structs_shown;

        let StudySlot {
            study,
            views,
            roi_visible,
            active_structs,
            active_dose,
            dose_reference,
            roi_prep,
            roi_edits,
            ..
        } = &mut self.slots[slot];
        let study = study.as_ref().unwrap();
        let vol = &study.volume;
        // Segments of the active segmentation series, when they live on this
        // volume's lattice - see `StudySlot::segs`.
        let segs: &[Segmentation] = seg_idx
            .map(|i| &study.seg_series[i])
            .filter(|sr| sr.grid.dims == vol.dims)
            .map(|sr| sr.segs.as_slice())
            .unwrap_or(&[]);
        let plane = views[idx].plane;
        let n_slices = vol.plane_slice_count(plane);
        if views[idx].slice >= n_slices {
            views[idx].slice = n_slices.saturating_sub(1);
        }
        let slice = views[idx].slice;
        let [w, h] = vol.plane_dims(plane);

        // Grayscale image.
        let img_key = (slice, wc.to_bits(), ww.to_bits());
        if views[idx].img_key != Some(img_key) {
            let view = &mut views[idx];
            let mut slice_buf = std::mem::take(&mut view.slice_buf);
            let mut gray = Vec::new();
            let slice_key = (Arc::as_ptr(vol) as usize, plane, slice);
            if view.slice_key != Some(slice_key) || slice_buf.len() != w * h {
                vol.extract_slice(plane, slice, &mut slice_buf);
                view.slice_key = Some(slice_key);
            }
            // The window is in values; the slice in stored units, which
            // differ where the volume kept a file's finer steps (RSP).
            let (rc, rw) = vol.rescale.window_to_raw((wc, ww));
            render::slice_to_gray(&slice_buf, rc, rw, w, &mut gray);
            // Moved straight into the texture: keeping a second copy around
            // as a scratch buffer only bought an extra full-image memcpy.
            let img = ColorImage::new([w, h], gray);
            match &mut view.tex {
                Some(t) => t.set(img, TextureOptions::LINEAR),
                None => {
                    view.tex = Some(ctx.load_texture(
                        format!("img{slot}_{idx}"),
                        img,
                        TextureOptions::LINEAR,
                    ))
                }
            }
            view.slice_buf = slice_buf;
            view.img_key = Some(img_key);
        }

        // Dose overlay + isodose segments.
        if dose_on && !study.doses.is_empty() {
            let dose_key = dose_hash.wrapping_add((slice as u64).wrapping_mul(0x9E3779B97F4A7C15));
            if views[idx].dose_key != Some(dose_key) {
                let dose = &study.doses[(*active_dose).min(study.doses.len() - 1)];
                let reference = *dose_reference;
                let view = &mut views[idx];
                let mut dose_plane = std::mem::take(&mut view.dose_plane);
                let mut dose_rgba = Vec::new();
                render::sample_dose_plane(vol, dose, plane, slice, &mut dose_plane);
                let scale =
                    dose_display::wash_scale(&self.dose_colors, reference, self.dose_threshold_pct);
                render::dose_colorwash(&dose_plane, &scale, self.dose_opacity, &mut dose_rgba);
                let img = ColorImage::new([w, h], dose_rgba);
                match &mut view.dose_tex {
                    Some(t) => t.set(img, TextureOptions::LINEAR),
                    None => {
                        view.dose_tex = Some(ctx.load_texture(
                            format!("dose{slot}_{idx}"),
                            img,
                            TextureOptions::LINEAR,
                        ))
                    }
                }
                // Isodose segments - one marching-squares pass per enabled
                // level, and the levels are independent.
                let levels: Vec<(usize, f32)> = self
                    .dose_colors
                    .levels
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| l.on)
                    .map(|(li, l)| (li, l.pct / 100.0 * reference))
                    .filter(|&(_, abs)| abs > 0.0)
                    .collect();
                let per_level: Vec<Vec<(usize, render::Segment)>> = levels
                    .par_iter()
                    .map(|&(li, abs)| {
                        render::marching_squares(&dose_plane, w, h, abs)
                            .into_iter()
                            .map(|seg| (li, seg))
                            .collect()
                    })
                    .collect();
                view.iso_segs.clear();
                view.iso_segs.extend(per_level.into_iter().flatten());
                view.dose_plane = dose_plane;
                view.dose_key = Some(dose_key);
            }
        }

        // Contours.
        if contours_on {
            if let Some(ss) = study.structure_sets.get(*active_structs) {
                let ckey =
                    contour_hash.wrapping_add((slice as u64).wrapping_mul(0x517CC1B727220A95));
                if views[idx].contour_key != Some(ckey) {
                    let visible: Vec<usize> = (0..ss.rois.len())
                        .filter(|&ri| roi_visible.get(ri).copied().unwrap_or(false))
                        .collect();
                    // Map the visible ROIs not mapped yet, or written by a
                    // contour edit since they were, all at once: a brush
                    // sample maps the one structure it changed.
                    let prep = roi_prep.prepared(
                        *active_structs,
                        settings_gen,
                        vol,
                        ss,
                        roi_edits,
                        &visible,
                    );
                    let rois = &prep.rois;
                    views[idx].contours = visible
                        .par_iter()
                        .filter_map(|&ri| {
                            let gfx = rois[ri].as_ref()?.1.on_plane(vol, plane, slice);
                            let drawn = !gfx.polylines.is_empty()
                                || !gfx.segments.is_empty()
                                || !gfx.points.is_empty();
                            drawn.then_some((ri, gfx))
                        })
                        .collect();
                    views[idx].contour_key = Some(ckey);
                }
            }
        }

        // Segmentation overlay: all visible masks plus the live
        // region-growing preview, blended into one RGBA texture. NEAREST
        // filtering keeps the voxel raster crisp while editing.
        if !segs.is_empty() || grow_here || preview.is_some() || wash.is_some() {
            let skey = seg_hash.wrapping_add((slice as u64).wrapping_mul(0x2545F4914F6CDD1D));
            if views[idx].seg_key != Some(skey) {
                let mut rgba = vec![Color32::TRANSPARENT; w * h];
                if let Some((lattice, values, _, scan)) = &wash {
                    let px = crate::posture::apply::wash_plane(
                        lattice,
                        values,
                        &vol.grid(),
                        plane,
                        slice,
                        scan.then_some(&**vol),
                    );
                    if px.len() == rgba.len() {
                        for (o, c) in rgba.iter_mut().zip(px) {
                            *o = Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3]);
                        }
                    }
                }
                for (si, seg) in segs.iter().enumerate().filter(|(_, s)| s.visible) {
                    let alpha = if focused_segs.contains(&si) { 180 } else { 90 };
                    segmentation::overlay_slice_within(
                        &seg.mask, vol.dims, seg.bbox, plane, slice, seg.color, alpha, &mut rgba,
                    );
                }
                // Over the segments: it is what the run would add.
                if let (Some(pv), Some(pending)) = (&preview, &self.autoseg_pending) {
                    if let Some((_, r)) = pending.phases.get(pv.phase) {
                        segmentation::overlay_labels_slice(
                            &r.labels, r.dims, plane, slice, &pv.colors, &mut rgba,
                        );
                    }
                }
                let n = vol.dims[0] * vol.dims[1] * vol.dims[2];
                if grow_here && self.grow_preview.len() == n {
                    segmentation::overlay_slice(
                        &self.grow_preview,
                        vol.dims,
                        plane,
                        slice,
                        [255, 220, 0],
                        150,
                        &mut rgba,
                    );
                }
                let img = ColorImage::new([w, h], rgba);
                let view = &mut views[idx];
                match &mut view.seg_tex {
                    Some(t) => t.set(img, TextureOptions::NEAREST),
                    None => {
                        view.seg_tex = Some(ctx.load_texture(
                            format!("seg{slot}_{idx}"),
                            img,
                            TextureOptions::NEAREST,
                        ))
                    }
                }
                view.seg_key = Some(skey);
            }
        } else if views[idx].seg_tex.is_some() {
            views[idx].seg_tex = None;
            views[idx].seg_key = None;
        }

        self.refresh_field_cache(slot, idx);
        self.refresh_fusion_cache(ctx, slot, idx);
    }

    /// The main viewer's arrow spacing, mm: *Settings ▸ Viewer* and the
    /// registration's *Vector field* fold, kept in the settings file. A
    /// registration's field is also sampled on a lattice of this step.
    pub(super) fn arrow_spacing_mm(&self) -> f64 {
        self.overlays.arrow_spacing_mm as f64
    }

    /// The arrow spacing over a workspace's views: the posture window's own
    /// for its model workspace, the main viewer's everywhere else.
    pub(super) fn field_spacing(&self, slot: usize) -> f64 {
        if self.posture_owns(slot) {
            self.posture.arrow_mm
        } else {
            self.arrow_spacing_mm()
        }
    }

    /// Rebuild the vector-field geometry of one view.
    ///
    /// The field is a lattice of displacements; what a view needs is arrows
    /// (or a deformed lattice) in *its* display-pixel space, which changes
    /// only when the slice, the style or the field itself does - not on
    /// every repaint, and certainly not on every pan.
    pub(super) fn refresh_field_cache(&mut self, slot: usize, idx: usize) {
        // The posture window's workspace draws its own displacement.
        let posture = self.posture_field(slot);
        let showing = posture.is_some()
            || (self.field_on
                && self.field_style != FieldStyle::None
                && self
                    .registration
                    .as_ref()
                    .is_some_and(|r| r.shows_fixed(slot, &self.slots)));
        if !showing {
            let view = &mut self.slots[slot].views[idx];
            if view.field_key.is_some() {
                view.field_arrows = Vec::new();
                view.field_lines = Vec::new();
                view.field_key = None;
            }
            return;
        }
        let (field, style, gen) = match posture {
            Some(p) => p,
            None => match self.registration.as_ref() {
                Some(r) => (r.field.clone(), self.field_style, self.reg_gen),
                None => return,
            },
        };
        let Some(vol) = self.slots[slot].study.as_ref().map(|s| s.volume.clone()) else {
            return;
        };
        let step = self.field_spacing(slot);
        let view = &mut self.slots[slot].views[idx];
        let plane = view.plane;
        let slice = view.slice;
        let mut key: u64 = 0xA5A5_5A5A_A5A5_5A5A;
        for v in [
            gen,
            slice as u64,
            style as u64,
            step.to_bits(),
            Arc::as_ptr(&field) as u64,
        ] {
            key = (key ^ v).wrapping_mul(0x100000001b3);
        }
        if view.field_key == Some(key) {
            return;
        }
        view.field_arrows = Vec::new();
        view.field_lines = Vec::new();
        match style {
            FieldStyle::Arrows => {
                view.field_arrows = dvf::glyphs_on_plane(&field, &vol, plane, slice, step);
            }
            FieldStyle::Grid => {
                view.field_lines = dvf::deformed_grid_on_plane(&field, &vol, plane, slice, step);
            }
            FieldStyle::None => {}
        }
        view.field_key = Some(key);
    }

    /// Rebuild the magenta/green fusion texture of a fixed-study view: the
    /// fixed image stays gray in R/B, the transformed moving image is blended
    /// into the green channel. Aligned anatomy therefore reads gray,
    /// mismatches magenta/green. Drawn on whichever slot was the fixed image
    /// of the active registration.
    pub(super) fn refresh_fusion_cache(&mut self, ctx: &egui::Context, slot: usize, idx: usize) {
        if !self.fusion_on {
            return;
        }
        let Some(reg) = &self.registration else {
            return;
        };
        // On the fixed image the moving one is warped onto it through the
        // transform; on the moving image the fixed one comes back through
        // the inverse. Either way the other volume is the registration's
        // own copy, whatever the other slot displays.
        let side = self.fusion_side;
        if !reg.fusion_on_slot(slot, side, &self.slots) {
            return;
        }
        let transform: Arc<Transform3> = reg.result.transform.clone();
        let inverse = side == FusionSide::Moving;
        let bvol: Arc<Volume> = if inverse {
            reg.fixed_vol.clone()
        } else {
            reg.moving_vol.clone()
        };
        let fixed_slot = reg.fixed_slot;
        let (wc, ww) = self.window_of(slot);
        let weight = self.fusion_weight.clamp(0.0, 1.0);

        let a = &mut self.slots[slot];
        let avol = a.study.as_ref().unwrap().volume.clone();
        let avol = &avol;
        let bvol = &bvol;
        let view = &mut a.views[idx];
        let plane = view.plane;
        let slice = view.slice;
        let [w, h] = avol.plane_dims(plane);

        let mix = |mut key: u64, vals: &[u64]| {
            for &v in vals {
                key ^= v;
                key = key.wrapping_mul(0x100000001b3);
            }
            key
        };
        // Where the other image is sampled depends on the registration, the
        // slice and the two volumes; its colour on the window and the blend.
        // Not on `settings_gen`: every registration installed or cleared
        // moves `reg_gen`, and a new image on this workspace resets the
        // view's keys where it is installed, so the B-spline per pixel is
        // no longer redone for a lock toggle or a POI step.
        let geom = mix(
            0x243F6A8885A308D3 ^ self.reg_gen.wrapping_mul(0x9E3779B97F4A7C15),
            &[
                inverse as u64,
                plane as u64,
                slice as u64,
                Arc::as_ptr(avol) as u64,
                Arc::as_ptr(bvol) as u64,
            ],
        );
        let key = mix(
            geom,
            &[
                wc.to_bits() as u64,
                ww.to_bits() as u64,
                weight.to_bits() as u64,
            ],
        );
        if view.fusion_key == Some(key) {
            return;
        }

        // Ensure the A slice buffer matches the current slice.
        if view.slice_buf.len() != w * h {
            avol.extract_slice(plane, slice, &mut view.slice_buf);
        }

        // The expensive half - a transform (for a deformable one, a B-spline
        // per pixel, or a fixed-point inversion) and a trilinear sample - is
        // done once per slice and kept, so dragging the window or the blend
        // slider only recolours.
        if view.fusion_geom != Some(geom) || view.fusion_samples.len() != w * h {
            let mut samples = std::mem::take(&mut view.fusion_samples);
            samples.clear();
            samples.resize(w * h, None);
            samples.par_chunks_mut(w).enumerate().for_each(|(py, row)| {
                for (px, out) in row.iter_mut().enumerate() {
                    let vxl = avol.plane_pixel_to_voxel(plane, slice, px as f64, py as f64);
                    let p = avol.voxel_to_patient(vxl[0], vxl[1], vxl[2]);
                    let q = if inverse {
                        transform.unmap(p)
                    } else {
                        transform.map(p)
                    };
                    *out = bvol.sample_patient(q);
                }
            });
            view.fusion_samples = samples;
            view.fusion_geom = Some(geom);
        }
        let slice_buf = &view.slice_buf;
        let samples = &view.fusion_samples;

        // The window is in values, the two images in their own stored
        // units: each goes through its own map first.
        let ww = ww.max(avol.rescale.min_width());
        let lo = wc - ww * 0.5;
        let scale = 255.0 / ww;
        let wl = |v: f32| -> f32 { ((v - lo) * scale).clamp(0.0, 255.0) };
        let (ra, rb) = (avol.rescale, bvol.rescale);

        let mut pixels = vec![Color32::BLACK; w * h];
        pixels.par_chunks_mut(w).enumerate().for_each(|(py, row)| {
            for (px, out) in row.iter_mut().enumerate() {
                let a_gray = wl(ra.value(f64::from(slice_buf[py * w + px])) as f32);
                let b_gray = samples[py * w + px]
                    .map(|v| wl(rb.value(f64::from(v)) as f32))
                    .unwrap_or(0.0);
                let g = a_gray + (b_gray - a_gray) * weight;
                *out = Color32::from_rgb(a_gray as u8, g as u8, a_gray as u8);
            }
        });

        let img = ColorImage::new([w, h], pixels);
        match &mut view.fusion_tex {
            Some(t) => t.set(img, TextureOptions::LINEAR),
            None => {
                view.fusion_tex = Some(ctx.load_texture(
                    format!("fusion{fixed_slot}_{idx}"),
                    img,
                    TextureOptions::LINEAR,
                ))
            }
        }
        view.fusion_key = Some(key);
    }
}
