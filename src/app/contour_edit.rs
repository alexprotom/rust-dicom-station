//! The contour tools: drawing and editing RT structures as contours.
//!
//! The drawing strip's tools act on an RT structure or on a segment,
//! whichever is the subject (`struct_tools.rs`); when it is a structure,
//! they land here and edit the polygons an RTSTRUCT actually stores,
//! through [`crate::contours`]. The difference from a mask is what a
//! planner sees on a 3 mm CT: a drawn curve that stays the curve it was
//! drawn as, instead of the outline of the voxels it happened to cover.
//! Paint and Erase are the contour brush ([`ViewerApp::contour_brush`]: the
//! stroke's capsule added to or cut from the slice's contours, or with *3D*
//! a ball cut into every slice it reaches, [`BallStroke`]), and Grow
//! merges the grown voxels' outline into the contours
//! ([`ViewerApp::grow_into_structure`]).
//!
//! One ROI at a time is "the ROI the tools edit" (`StudySlot::active_roi`),
//! picked in the structure list, by Ctrl-clicking a contour with a drawing
//! tool held, or created on the spot by drawing when there is none.

use super::*;
use crate::contours::{self, Poly, Stack};
use crate::rtstruct::{Roi, StructureSet};
use crate::volume::ViewPlane;

/// How much contour undo is kept, per the same reasoning as the brush's
/// stroke journal: enough to rescue a mistake, not enough to notice.
const ROI_UNDO_DEPTH: usize = 32;

/// What the smart brush is allowed to paint into.
///
/// The brush stamps a capsule; with one of these set, the stamp is cut back
/// to the pixels whose value falls in the band, so the stroke stops where
/// the tissue does. *Bone* and *Air* are the CT numbers themselves, which
/// mean the same thing on every scanner; *Bright* and *Dark* are relative
/// to the display window, so they mean something on MR and PET too.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) enum EdgeBand {
    /// Paint the whole capsule: the plain contour brush.
    #[default]
    None,
    Bone,
    Air,
    Bright,
    Dark,
}

impl EdgeBand {
    pub(super) const ALL: [EdgeBand; 5] = [
        EdgeBand::None,
        EdgeBand::Bone,
        EdgeBand::Air,
        EdgeBand::Bright,
        EdgeBand::Dark,
    ];

    pub(super) fn label(self) -> &'static str {
        match self {
            EdgeBand::None => "any",
            EdgeBand::Bone => "bone",
            EdgeBand::Air => "air",
            EdgeBand::Bright => "bright",
            EdgeBand::Dark => "dark",
        }
    }

    pub(super) fn hint(self) -> &'static str {
        match self {
            EdgeBand::None => "Paint everything",
            EdgeBand::Bone => "Bone only (above 200 HU)",
            EdgeBand::Air => "Air only (below -400 HU)",
            EdgeBand::Bright => "Bright values only",
            EdgeBand::Dark => "Dark values only",
        }
    }

    /// The values the brush may paint, given the display window and the
    /// sensitivity (0 = the bare threshold, 1 = a whole window past it).
    pub(super) fn limits(self, level: f32, width: f32, sensitivity: f32) -> (f32, f32) {
        let slack = width.abs().max(1.0) * sensitivity.clamp(0.0, 1.0);
        match self {
            EdgeBand::None => (f32::MIN, f32::MAX),
            EdgeBand::Bone => (200.0 - slack, f32::MAX),
            EdgeBand::Air => (f32::MIN, -400.0 + slack),
            EdgeBand::Bright => (level - slack, f32::MAX),
            EdgeBand::Dark => (f32::MIN, level + slack),
        }
    }
}

/// Keep one connected piece of a small binary image: the one `seed` sits
/// in, or the largest when there is no seed. 4-connected, which is what
/// matches the even-odd filling the contours use.
pub(super) fn keep_one_piece(mask: &mut [u8], w: usize, h: usize, seed: Option<(usize, usize)>) {
    if w == 0 || h == 0 || mask.iter().all(|&m| m == 0) {
        return;
    }
    let mut label = vec![0u32; w * h];
    let mut sizes: Vec<usize> = vec![0];
    let mut stack: Vec<usize> = Vec::new();
    let mut next = 1u32;
    for start in 0..w * h {
        if mask[start] == 0 || label[start] != 0 {
            continue;
        }
        let mut size = 0usize;
        label[start] = next;
        stack.push(start);
        while let Some(i) = stack.pop() {
            size += 1;
            let (x, y) = (i % w, i / w);
            let push = |j: usize, stack: &mut Vec<usize>, label: &mut Vec<u32>| {
                if mask[j] != 0 && label[j] == 0 {
                    label[j] = next;
                    stack.push(j);
                }
            };
            if x > 0 {
                push(i - 1, &mut stack, &mut label);
            }
            if x + 1 < w {
                push(i + 1, &mut stack, &mut label);
            }
            if y > 0 {
                push(i - w, &mut stack, &mut label);
            }
            if y + 1 < h {
                push(i + w, &mut stack, &mut label);
            }
        }
        sizes.push(size);
        next += 1;
    }
    let keep = match seed {
        Some((x, y)) if label[y * w + x] != 0 => label[y * w + x],
        _ => (1..sizes.len())
            .max_by_key(|&l| sizes[l])
            .map(|l| l as u32)
            .unwrap_or(0),
    };
    for (m, &l) in mask.iter_mut().zip(label.iter()) {
        if l != keep {
            *m = 0;
        }
    }
}

/// The working geometry of the ROI under the contour tools.
///
/// It exists for one reason: a structure is *stored* as axial contours, so
/// drawing in a sagittal or coronal view would otherwise convert the whole
/// geometry there and back on every stroke, and each round trip through the
/// lattice would cost a little more of the shape. With the working stack
/// cached, the conversion happens once on the way in, and every commit
/// converts the same source afresh - the axial slices the edit reached, that
/// is, the others keeping the contours they had.
pub(super) struct EditStack {
    pub slot: usize,
    pub set: usize,
    pub roi: usize,
    pub stack: Stack,
    /// `settings_gen` when the cache was filled: anything else that touches
    /// structures bumps it, which is exactly when this must be re-read.
    pub gen: u64,
    /// Changed since it was last written into the ROI: a stroke on a
    /// sagittal or coronal stack writes back at most every
    /// [`OFF_AXIS_FLUSH`], and on release ([`ViewerApp::end_contour_stroke`]).
    pub pending: bool,
    /// The ROI's name and a fingerprint of its contours as this stack last
    /// read or wrote them (sagittal and coronal stacks only, the only ones
    /// that leave samples pending): a write still waiting may go in after
    /// `gen` moved, as long as nothing else has changed this structure.
    pub name: String,
    pub synced: u64,
    /// A 3-D brush stroke in progress on this stack, if any.
    pub ball: Option<BallStroke>,
    /// Sagittal and coronal stacks: the stack as it was last read or
    /// written, so a write re-cuts only the axial slices what changed since
    /// reaches ([`recut_levels`], [`Stack::apply_levels_to_roi`]).
    pub written: Stack,
}

/// The copy of a working stack [`EditStack::written`] keeps: the stack for
/// a sagittal or coronal one, nothing for an axial one, which is written
/// whole (it costs nothing to).
fn off_axis_copy(st: &Stack) -> Stack {
    if st.axis == 2 {
        Stack::empty(2)
    } else {
        st.clone()
    }
}

/// How far along the axial axis (the in-plane `v` of a sagittal or coronal
/// slice) what differs between two states of a stack reaches: the vertices
/// one has and the other has not, with their neighbours along the ring (an
/// edge that changed runs between them). The edits keep every vertex they
/// do not reach (the windowed booleans splice, a nudge moves the ones in its
/// radius), so this is where they went. `None` when nothing differs.
fn changed_span(old: &Stack, new: &Stack) -> Option<[f64; 2]> {
    use std::collections::{BTreeMap, HashSet};
    let mut span = [f64::MAX, f64::MIN];
    let mut widen = |p: &contours::Pt| span = [span[0].min(p[1]), span[1].max(p[1])];
    let key = |p: &contours::Pt| (p[0].to_bits(), p[1].to_bits());
    // The vertices of `a` that `b` does not have, and their neighbours.
    let mut gone = |a: &contours::Region, b: &contours::Region| {
        let have: HashSet<(u64, u64)> =
            b.rings.iter().flat_map(|r| r.pts.iter().map(key)).collect();
        for r in &a.rings {
            let n = r.pts.len();
            for i in 0..n {
                if !have.contains(&key(&r.pts[i])) {
                    widen(&r.pts[(i + n - 1) % n]);
                    widen(&r.pts[i]);
                    widen(&r.pts[(i + 1) % n]);
                }
            }
        }
    };
    let empty = contours::Region::new();
    let mut levels: BTreeMap<usize, (&contours::Region, &contours::Region)> = BTreeMap::new();
    for s in &old.slices {
        levels.insert(s.level, (&s.region, &empty));
    }
    for s in &new.slices {
        levels.entry(s.level).or_insert((&empty, &empty)).1 = &s.region;
    }
    for (a, b) in levels.values() {
        if a != b {
            gone(a, b);
            gone(b, a);
        }
    }
    (span[0] <= span[1]).then_some(span)
}

/// Which axial slices a write of an off-axis stack has to re-cut, from the
/// stack as last written (`old`) and as it is (`new`): `Some(None)` for
/// none, `Some(Some(range))` for a slab, `None` for all of them (more than
/// half the stack moved).
fn recut_levels(old: &Stack, new: &Stack, nz: usize) -> Option<Option<[usize; 2]>> {
    if nz == 0 || old.axis != new.axis {
        return None;
    }
    let Some(span) = changed_span(old, new) else {
        return Some(None);
    };
    // A slice holds the voxels whose centre its contours enclose: one more
    // either way covers the rounding.
    let k0 = (span[0].floor() - 1.0).max(0.0) as usize;
    let k1 = ((span[1].ceil() + 1.0).max(0.0) as usize).min(nz - 1);
    if k0 > k1 {
        return Some(None);
    }
    (2 * (k1 - k0 + 1) <= nz).then_some(Some([k0, k1]))
}

/// One stroke of the 3-D contour brush: what the ball has covered so far
/// ([`contours::BallFootprint`], a raster of the slab it reached) and the
/// slices it reached as they were before the stroke.
///
/// Every sample only marks cells; the drawing slice is merged into the
/// contours at once, so the stroke under the pointer shows as it goes, and
/// the other slices the ball reaches every [`BALL_SPREAD`] samples and on
/// release.
///
/// A merge covers only the cells marked since the last one on that slice,
/// in a window around them: inside it the answer is made from the slice as
/// the stroke found it (`base`) and the stroke's cells, so however often it
/// runs nothing compounds; outside it the outline is what the earlier merges
/// left, vertex for vertex ([`contours::BallFootprint::merge`]). A stack of
/// contour booleans per reached slice per mouse sample was too slow to
/// follow the hand, and so was one merge of the whole slice from `base` per
/// sample: on a lung that was 80 to 580 ms every 100 ms of stroke.
pub(super) struct BallStroke {
    foot: contours::BallFootprint,
    /// Erase rather than paint, fixed when the stroke starts.
    erase: bool,
    base: std::collections::BTreeMap<usize, contours::Region>,
    /// Samples of the stroke so far.
    samples: usize,
}

/// Every how many samples a 3-D stroke merges each slice off the one being
/// drawn on: a slice whose level is `n` modulo this on the `n`-th sample, so
/// a share of them goes with every sample (at 60 Hz each slice ten times a
/// second).
const BALL_SPREAD: usize = 6;

/// How often a stroke on a sagittal or coronal working stack writes back
/// into the structure while it goes on. Writing back means re-slicing the
/// stack onto axial contours through the lattice; on every mouse sample
/// that was a full-volume rasterisation and trace each time for a body
/// outline. A write re-cuts only the axial slices the edits since the last
/// one reach ([`recut_levels`]): a 20 mm ball's 15 slices of a body outline
/// are 21 ms, the whole of it 130 ms (dev build). Axial strokes write back on
/// every sample, which costs nothing of the kind.
const OFF_AXIS_FLUSH: std::time::Duration = std::time::Duration::from_millis(150);

/// The in-plane coordinates of a voxel point, for a stack sliced on `axis`.
fn uv(axis: usize, v: [f64; 3]) -> [f64; 2] {
    let [a, b] = contours::plane_axes(axis);
    [v[a], v[b]]
}

/// A closed centripetal Catmull-Rom spline through the given points - the
/// curve the spline tool draws ([`contours::spline_points`], shared with the
/// planar panes).
fn spline_ring(pts: &[[f64; 2]], per_segment: usize) -> Vec<[f64; 2]> {
    contours::spline_points(pts, per_segment)
}

impl ViewerApp {
    // -- the ROI under the tools -----------------------------------------

    /// The (set, ROI) the contour tools edit right now, if the choice is
    /// still valid.
    pub(super) fn edit_target(&self, slot: usize) -> Option<(usize, usize)> {
        let s = &self.slots[slot];
        let ss = s.active_structures()?;
        (s.active_roi < ss.rois.len()).then_some((s.active_structs, s.active_roi))
    }

    /// The name of the ROI being edited, for the toolbar.
    pub(super) fn edit_roi_name(&self, slot: usize) -> Option<(&str, [u8; 3])> {
        let (_, roi) = self.edit_target(slot)?;
        let r = self.slots[slot].active_structures()?.rois.get(roi)?;
        Some((&r.name, r.color))
    }

    /// The (set, ROI) to draw into, creating one if nothing is chosen -
    /// drawing on a study with no structures at all should just work.
    ///
    /// It creates rather than adopts on purpose. Picking the set's first
    /// structure would be convenient exactly once and wrong every time
    /// after: a stroke must never land in a structure the user did not
    /// point at, and there is no undo for surprise.
    pub(super) fn ensure_edit_roi(&mut self, slot: usize) -> Option<(usize, usize)> {
        if self.set_locked(slot, self.slots[slot].active_structs) {
            self.locked_notice(slot);
            return None;
        }
        if let Some(t) = self.edit_target(slot) {
            return Some(t);
        }
        let roi = self.new_roi(slot, None, "ORGAN")?;
        Some((self.slots[slot].active_structs, roi))
    }

    /// Append an ROI to the slot's active structure set, creating an
    /// in-memory set when the study has none, and make it the one the tools
    /// edit. Returns its index.
    /// Whether a structure set is read-only.
    pub(super) fn set_locked(&self, slot: usize, set: usize) -> bool {
        self.slots[slot]
            .study
            .as_ref()
            .and_then(|st| st.structure_sets.get(set))
            .map(|ss| ss.locked)
            .unwrap_or(false)
    }

    /// Say why nothing happened, once, in the words of the thing that
    /// stopped it.
    pub(super) fn locked_notice(&mut self, slot: usize) {
        let name = self.slots[slot]
            .active_structures()
            .map(|ss| ss.label.clone())
            .unwrap_or_default();
        self.notice = Some(format!(
            "'{name}' is locked. Unlock it in the RT structures list to change it."
        ));
    }

    pub(super) fn new_roi(
        &mut self,
        slot: usize,
        name: Option<String>,
        roi_type: &str,
    ) -> Option<usize> {
        if self.set_locked(slot, self.slots[slot].active_structs) {
            self.locked_notice(slot);
            return None;
        }
        let vol = self.slots[slot].study.as_ref().map(|s| s.volume.clone())?;
        self.roi_counter += 1;
        let name = name.unwrap_or_else(|| format!("ROI {}", self.roi_counter));
        let color = crate::segmentation::SEG_PALETTE
            [(self.roi_counter - 1) % crate::segmentation::SEG_PALETTE.len()];
        let number = self.slots[slot]
            .active_structures()
            .map(|ss| ss.rois.iter().map(|r| r.number).max().unwrap_or(0) + 1)
            .unwrap_or(1);
        let roi = Roi {
            number,
            name,
            color,
            roi_type: roi_type.to_string(),
            description: String::new(),
            contours: Vec::new(),
        };
        let StudySlot {
            study,
            active_structs,
            roi_visible,
            active_roi,
            ..
        } = &mut self.slots[slot];
        let study = study.as_mut()?;
        let idx = if let Some(ss) = study.structure_sets.get_mut(*active_structs) {
            ss.rois.push(roi);
            roi_visible.resize(ss.rois.len(), true);
            ss.rois.len() - 1
        } else {
            let active_series = study.series.get(study.active_series);
            study.structure_sets.push(StructureSet {
                label: "Contours".into(),
                frame_of_reference_uid: vol.frame_of_reference_uid.clone(),
                sop_instance_uid: crate::dicom_export::new_uid(),
                series_instance_uid: crate::dicom_export::new_uid(),
                study_uid: active_series
                    .map(|s| s.study_uid.clone())
                    .unwrap_or_default(),
                referenced_series_uid: active_series.map(|s| s.uid.clone()).unwrap_or_default(),
                file_name: crate::rtstruct::StructureSet::MADE_HERE[0].into(),
                locked: false,
                rois: vec![roi],
            });
            *active_structs = study.structure_sets.len() - 1;
            *roi_visible = vec![true];
            0
        };
        *active_roi = idx;
        self.slots[slot].structs_shown = true;
        self.settings_gen += 1;
        self.drop_edit();
        Some(idx)
    }

    /// Make the ROI whose contour the point falls on (or in) the one the
    /// tools edit. Returns whether anything was picked.
    pub(super) fn pick_roi_at(&mut self, slot: usize, plane: ViewPlane, v: [f64; 3]) -> bool {
        let axis = contours::axis_of_plane(plane);
        let level = v[axis].round();
        let Some(study) = self.slots[slot].study.as_ref() else {
            return false;
        };
        let grid = study.volume.grid();
        if level < 0.0 || level >= grid.dims[axis] as f64 {
            return false;
        }
        let Some(ss) = self.slots[slot].active_structures() else {
            return false;
        };
        let p = uv(axis, v);
        let hit = ss
            .rois
            .iter()
            .enumerate()
            .filter(|(i, _)| {
                self.slots[slot]
                    .roi_visible
                    .get(*i)
                    .copied()
                    .unwrap_or(true)
            })
            .filter_map(|(i, roi)| {
                let st = Stack::from_roi(roi, &grid);
                let st = if st.axis == axis {
                    st
                } else {
                    st.to_axis(grid.dims, axis)
                };
                let r = st.region_at(level as usize)?;
                r.contains(p).then_some((i, r.area()))
            })
            // The smallest structure under the pointer is the one meant.
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i);
        if let Some(i) = hit {
            self.slots[slot].active_roi = i;
            self.drop_edit();
            return true;
        }
        false
    }

    // -- undo -------------------------------------------------------------

    pub(super) fn push_roi_undo(&mut self, slot: usize, set: usize, roi: usize) {
        let Some(contours) = self.slots[slot].roi(set, roi).map(|r| r.contours.clone()) else {
            return;
        };
        self.roi_undo.push(RoiSnapshot {
            slot,
            set,
            roi,
            contours,
        });
        if self.roi_undo.len() > ROI_UNDO_DEPTH {
            self.roi_undo.remove(0);
        }
    }

    /// Undo the last contour edit of this slot.
    pub(super) fn undo_roi_edit(&mut self, slot: usize) {
        let Some(pos) = self.roi_undo.iter().rposition(|s| s.slot == slot) else {
            return;
        };
        let snap = self.roi_undo.remove(pos);
        if let Some(roi) = self.slots[snap.slot].roi_mut(snap.set, snap.roi) {
            roi.contours = snap.contours;
        }
        self.drop_edit();
        self.settings_gen += 1;
    }

    // -- the working stack ------------------------------------------------

    /// The ROI's geometry sliced along `axis`, read once and kept until
    /// something else touches structures.
    fn working_stack(&mut self, slot: usize, set: usize, roi: usize, axis: usize) -> Option<()> {
        let fresh = match &self.edit {
            Some(e) => {
                e.slot != slot
                    || e.set != set
                    || e.roi != roi
                    || e.stack.axis != axis
                    || e.gen != self.structures_gen(slot)
            }
            None => true,
        };
        if !fresh {
            return Some(());
        }
        // A stroke still waiting to be written goes into its own structure
        // before another stack takes its place.
        self.finish_ball();
        if self.pending_edit_applies() {
            self.flush_edit();
        }
        let study = self.slots[slot].study.as_ref()?;
        let grid = study.volume.grid();
        let r = study.structure_sets.get(set)?.rois.get(roi)?;
        let st = Stack::from_roi(r, &grid);
        let src_axis = st.axis;
        let converted = src_axis != axis && !st.is_empty();
        let name = r.name.clone();
        let stack = if src_axis == axis {
            st
        } else {
            st.to_axis(grid.dims, axis)
        };
        let synced = if axis == 2 { 0 } else { super::d3::roi_hash(r) };
        let written = off_axis_copy(&stack);
        if converted {
            self.notice = Some(format!(
                "'{name}' was drawn on {} slices. Editing it here re-cuts the geometry \
                 {}, which is what a planning system does when you change drawing \
                 plane - the shape is preserved to the lattice, its exact vertices \
                 are not.",
                contours::axis_name(src_axis),
                contours::axis_name(axis),
            ));
        }
        self.edit = Some(EditStack {
            slot,
            set,
            roi,
            stack,
            gen: self.structures_gen(slot),
            pending: false,
            name,
            synced,
            ball: None,
            written,
        });
        Some(())
    }

    /// What a cache of this workspace's structures has to be invalidated by:
    /// `settings_gen` (studies, sets, settings - anything) and the contour
    /// edits made in this workspace. Exact, not a hash: neither counter
    /// comes near 2^32.
    pub(super) fn structures_gen(&self, slot: usize) -> u64 {
        (self.struct_gen[slot] << 32) | (self.settings_gen & 0xFFFF_FFFF)
    }

    /// The same for caches that span the workspaces (the DVH, the
    /// statistics): it moves whenever any workspace's does.
    pub(super) fn all_structures_gen(&self) -> u64 {
        let edits = self.struct_gen.iter().fold(0u64, |a, g| a.wrapping_add(*g));
        (edits << 32) | (self.settings_gen & 0xFFFF_FFFF)
    }

    /// Write the working stack back into the ROI (as axial contours) and
    /// keep the cache valid.
    ///
    /// Called on every sample of a brush stroke or a drag, so it bumps only
    /// this workspace's contour counter (see `struct_gen`), not
    /// `settings_gen`: the dose wash, the fusion and the other workspace have
    /// no reason to be rebuilt sixty times a second.
    fn flush_edit(&mut self) {
        let Some(e) = self.edit.take() else { return };
        let Some(grid) = self.slots[e.slot].study.as_ref().map(|st| st.volume.grid()) else {
            return;
        };
        let mut synced = e.synced;
        if let Some(roi) = self.slots[e.slot].roi_mut(e.set, e.roi) {
            if e.stack.axis == 2 {
                e.stack.apply_to_roi(roi, &grid);
            } else {
                // Only the axial slices the edits since the last write reach
                // are re-cut.
                match recut_levels(&e.written, &e.stack, grid.dims[2]) {
                    Some(None) => {}
                    Some(Some(levels)) => e.stack.apply_levels_to_roi(roi, &grid, levels),
                    None => e.stack.apply_to_roi(roi, &grid),
                }
                synced = super::d3::roi_hash(roi);
            }
        }
        self.struct_gen[e.slot] += 1;
        // Which structure this sample wrote, for the caches kept per ROI.
        let stamp = self.struct_gen[e.slot];
        self.slots[e.slot].roi_edits.insert((e.set, e.roi), stamp);
        // A derived structure edited by hand is no longer what its recipe
        // produced, and has to say so.
        self.mark_overridden(e.slot, e.set, e.roi);
        self.edit = Some(EditStack {
            gen: self.structures_gen(e.slot),
            pending: false,
            synced,
            written: off_axis_copy(&e.stack),
            ..e
        });
        self.edit_flushed = Some(std::time::Instant::now());
    }

    /// Write a sample of a stroke back into the structure: at once on an
    /// axial stack or on the stroke's last sample, otherwise when the last
    /// write is [`OFF_AXIS_FLUSH`] old, so a sagittal or coronal stroke
    /// still shows as it goes without re-slicing the structure per sample.
    /// What is written in the end is the same either way: every write
    /// re-cuts, from the working stack (which the writes leave alone), the
    /// axial slices that what changed since the last one reaches.
    fn flush_edit_sample(&mut self, last: bool) {
        let axial = self.edit.as_ref().is_some_and(|e| e.stack.axis == 2);
        let due = self
            .edit_flushed
            .is_none_or(|t| t.elapsed() >= OFF_AXIS_FLUSH);
        if axial || last || due {
            self.flush_edit();
        } else if let Some(e) = self.edit.as_mut() {
            e.pending = true;
        }
    }

    /// The pointer let go of a contour stroke (brush, nudge or hand drag):
    /// write back what the last samples left waiting.
    pub(super) fn end_contour_stroke(&mut self) {
        self.finish_ball();
        if self.pending_edit_applies() {
            self.flush_edit();
        }
    }

    /// Is there a stroke waiting to be written, and may it still go into its
    /// structure? Yes while nothing touched the structures since (`gen`), and
    /// also when something else moved `gen` (a job landing, a lock toggled)
    /// but the structure is still there, under its name, exactly as this
    /// stack last left it. An undo or a tool that changed it in between wins
    /// over the samples still waiting.
    fn pending_edit_applies(&self) -> bool {
        let Some(e) = self.edit.as_ref().filter(|e| e.pending) else {
            return false;
        };
        if e.gen == self.structures_gen(e.slot) {
            return true;
        }
        self.slots[e.slot]
            .study
            .as_ref()
            .and_then(|st| st.structure_sets.get(e.set))
            .and_then(|ss| ss.rois.get(e.roi))
            .is_some_and(|r| r.name == e.name && super::d3::roi_hash(r) == e.synced)
    }

    /// Let go of the working stack (the structures changed, or another one
    /// is being edited), writing first what a stroke left waiting if it
    /// still applies.
    pub(super) fn drop_edit(&mut self) {
        self.finish_ball();
        if self.pending_edit_applies() {
            self.flush_edit();
        }
        self.edit = None;
    }

    // -- drawing ----------------------------------------------------------

    /// Start, or continue, a drawing on this slice of this view.
    pub(super) fn draw_point(&mut self, slot: usize, plane: ViewPlane, slice: usize, v: [f64; 3]) {
        match &mut self.draw {
            Some(d) if d.slot == slot && d.plane == plane && d.slice == slice => {
                // A click on top of the last point is a request to close, not
                // a zero-length edge.
                if let Some(last) = d.pts.last() {
                    // All three coordinates: on a sagittal view the first
                    // is the slice, and the plane's pair is the other two.
                    let d2 = (last[0] - v[0]).powi(2)
                        + (last[1] - v[1]).powi(2)
                        + (last[2] - v[2]).powi(2);
                    if d2 < 1e-6 {
                        return;
                    }
                }
                d.pts.push(v);
            }
            _ => {
                self.draw = Some(DrawState {
                    slot,
                    plane,
                    slice,
                    pts: vec![v],
                });
            }
        }
    }

    /// Close the contour under construction and apply it.
    pub(super) fn commit_draw(&mut self) {
        // Whatever happens to the points, the next curve starts from a
        // fresh anchor.
        self.livewire_reset();
        let Some(d) = self.draw.take() else { return };
        if d.pts.len() < 3 {
            return;
        }
        let axis = contours::axis_of_plane(d.plane);
        let uvs: Vec<[f64; 2]> = d.pts.iter().map(|p| uv(axis, *p)).collect();
        let ring = match self.seg_tool {
            SegTool::Spline => Poly::new(spline_ring(&uvs, 12)),
            // A freehand drag arrives with a point per mouse event; thinning
            // it costs nothing visible and keeps the stored contour sane.
            SegTool::Freehand => Poly::new(uvs).simplify(0.08),
            // The live-wire lands a point per pixel of the path; thinning it
            // to a tenth of a voxel keeps the curve and drops the staircase.
            SegTool::LiveWire => Poly::new(uvs).simplify(0.1),
            _ => Poly::new(uvs),
        };
        // The same curve, onto whichever kind the tools act on.
        match self.edit_subject(d.slot) {
            super::seg_edit::EditSubject::Structure => {
                self.apply_ring(d.slot, d.plane, d.slice, ring)
            }
            super::seg_edit::EditSubject::Segmentation => {
                self.seg_apply_ring(d.slot, d.plane, d.slice, ring)
            }
        }
    }

    /// Apply one closed ring to the ROI being edited, in the current mode.
    pub(super) fn apply_ring(&mut self, slot: usize, plane: ViewPlane, level: usize, ring: Poly) {
        if ring.is_empty() {
            return;
        }
        let Some((set, roi)) = self.ensure_edit_roi(slot) else {
            return;
        };
        let axis = contours::axis_of_plane(plane);
        if self.working_stack(slot, set, roi, axis).is_none() {
            return;
        }
        self.push_roi_undo(slot, set, roi);
        let mode = self.draw_mode;
        let Some(e) = self.edit.as_mut() else { return };
        let region = e.stack.region_mut(level);
        let cut = match mode {
            DrawMode::Extend => false,
            DrawMode::Subtract => true,
            // The auto rule: a drawing that crosses an existing contour and
            // starts outside it cuts; anything else adds.
            DrawMode::Auto => contours::auto_cuts(region, &ring),
        };
        if cut {
            region.subtract_ring(&ring);
        } else {
            region.add_ring(&ring);
        }
        e.stack.prune();
        self.flush_edit();
    }

    /// The stamp the smart brush really applies: the capsule, cut back to
    /// the tissue the edge setting allows.
    ///
    /// A brush that stops at the boundary is the difference between
    /// painting a rib and painting the rib plus the lung behind it. The
    /// rule is deliberately simple and visible: of the pixels the capsule
    /// covers, keep those whose value falls in the band, then keep only the
    /// piece of that which the stroke is actually standing on - so a brush
    /// that overlaps a second organ across a gap does not fill it.
    ///
    /// `None` when the setting is off or there is nothing to test against,
    /// in which case the plain capsule is applied. An *empty* list is a
    /// different answer: the band allowed nothing under the stroke, so
    /// nothing is painted - "bone" is an instruction, and a brush that
    /// quietly paints lung instead would be worse than one that waits.
    fn smart_stamp(
        &self,
        slot: usize,
        axis: usize,
        level: usize,
        ring: &Poly,
        at: [f64; 2],
    ) -> Option<Vec<Poly>> {
        let band = self.brush_band;
        if band == EdgeBand::None {
            return None;
        }
        let vol = &self.slots[slot].study.as_ref()?.volume;
        if vol.is_empty() || level >= vol.dims[axis] {
            return None;
        }
        let [ua, va] = contours::plane_axes(axis);
        let (nu, nv) = (vol.dims[ua], vol.dims[va]);
        // The capsule's box on the lattice, with a pixel of slack.
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        for p in &ring.pts {
            for a in 0..2 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let u0 = (lo[0].floor() as isize - 1).max(0) as usize;
        let v0 = (lo[1].floor() as isize - 1).max(0) as usize;
        let u1 = ((hi[0].ceil() as isize + 1).max(0) as usize).min(nu.saturating_sub(1));
        let v1 = ((hi[1].ceil() as isize + 1).max(0) as usize).min(nv.saturating_sub(1));
        if u0 >= u1 || v0 >= v1 {
            return None;
        }
        let (bw, bh) = (u1 - u0 + 1, v1 - v0 + 1);
        let (wc, ww) = self.window_raw_of(slot);
        let (lo_v, hi_v) = band.limits(wc, ww, self.brush_sensitivity);
        let value = |u: usize, v: usize| -> f32 {
            let mut idx = [0usize; 3];
            idx[ua] = u;
            idx[va] = v;
            idx[axis] = level;
            vol.index(idx[0], idx[1], idx[2]) as f32
        };
        let mut mask = vec![0u8; bw * bh];
        for v in v0..=v1 {
            for u in u0..=u1 {
                let c = [u as f64, v as f64];
                if !ring.contains(c) {
                    continue;
                }
                let g = value(u, v);
                if g >= lo_v && g <= hi_v {
                    mask[(v - v0) * bw + (u - u0)] = 1;
                }
            }
        }
        // Keep the piece the stroke is standing on. When the pointer itself
        // is on tissue the band excludes, the largest piece is the honest
        // fallback - the user is painting *towards* something.
        let seed = {
            let (su, sv) = (
                at[0].round() as isize - u0 as isize,
                at[1].round() as isize - v0 as isize,
            );
            (su >= 0 && sv >= 0 && (su as usize) < bw && (sv as usize) < bh)
                .then_some((su as usize, sv as usize))
                .filter(|&(u, v)| mask[v * bw + u] != 0)
        };
        keep_one_piece(&mut mask, bw, bh, seed);
        if mask.iter().all(|&m| m == 0) {
            return Some(Vec::new());
        }
        // Trace the little mask and put it back where it came from.
        let st = contours::Stack::from_mask(&mask, [bw, bh, 1], 2);
        let rings: Vec<Poly> = st
            .slices
            .into_iter()
            .flat_map(|s| s.region.rings)
            .map(|r| {
                Poly::new(
                    r.pts
                        .into_iter()
                        .map(|p| [p[0] + u0 as f64, p[1] + v0 as f64])
                        .collect(),
                )
            })
            .filter(|r| !r.is_empty())
            .collect();
        Some(rings)
    }

    /// One sample of a contour brush stroke - Paint, or Erase (`erase`) -
    /// on a structure: the capsule swept from `from` to `to` is added to (or
    /// cut out of) the edited structure. Paint adds and Erase cuts whatever
    /// the curves' drawing mode, as the voxel brush does on a segment: the
    /// brush says what it does by which of the two is in hand, and Alt
    /// reverses it.
    ///
    /// `first` opens one undo step for the whole stroke rather than one per
    /// sample. `last` matters only on a stack that is not axial: writing the
    /// structure back then re-cuts the whole geometry, which is too much to
    /// do per mouse sample, so an off-axis stroke lands when the button is
    /// released.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn contour_brush(
        &mut self,
        slot: usize,
        plane: ViewPlane,
        level: usize,
        from: [f64; 3],
        to: [f64; 3],
        radius_mm: f64,
        erase: bool,
        first: bool,
        last: bool,
    ) {
        let Some((set, roi)) = self.ensure_edit_roi(slot) else {
            return;
        };
        let axis = contours::axis_of_plane(plane);
        let Some(spacing) = self.slots[slot].study.as_ref().map(|s| s.volume.spacing) else {
            return;
        };
        if self.working_stack(slot, set, roi, axis).is_none() {
            return;
        }
        if first {
            self.push_roi_undo(slot, set, roi);
        }
        if self.contour_brush_3d {
            self.contour_ball(slot, level, from, to, radius_mm, erase, first, last);
            return;
        }
        let [ua, va] = contours::plane_axes(axis);
        let mm = [spacing[ua], spacing[va]];
        let (a, b) = (uv(axis, from), uv(axis, to));
        let cut = erase;
        let ring = Poly::capsule_mm(a, b, radius_mm, mm, 32);
        // The smart brush cuts the stamp back to the tissue it is allowed to
        // paint; with the setting off, or nothing left after the cut, the
        // stamp is the capsule itself.
        let stamps = self
            .smart_stamp(slot, axis, level, &ring, b)
            .unwrap_or_else(|| vec![ring]);
        let Some(e) = self.edit.as_mut() else { return };
        let region = e.stack.region_mut(level);
        for ring in &stamps {
            if cut {
                region.subtract_ring(ring);
            } else {
                region.add_ring(ring);
            }
        }
        e.stack.prune();
        self.flush_edit_sample(last);
    }

    /// One sample of a 3-D contour brush stroke: the ball swept from `from`
    /// to `to` (voxel coordinates) is marked on every slice of the working
    /// stack it reaches ([`BallStroke`]), the edge band asked of each voxel
    /// under it as the segment brush does (there is no one piece to keep in
    /// a sphere). The drawing slice `level` is merged at once, the others
    /// every [`BALL_SPREAD`] samples and on the last; the stack is then written
    /// back as every contour brush sample is. The undo step was taken by
    /// the caller on the first sample.
    #[allow(clippy::too_many_arguments)]
    fn contour_ball(
        &mut self,
        slot: usize,
        level: usize,
        from: [f64; 3],
        to: [f64; 3],
        radius_mm: f64,
        erase: bool,
        first: bool,
        last: bool,
    ) {
        if first {
            // A stroke whose release was never seen still lands whole.
            self.finish_ball();
        }
        let band = (self.brush_band != EdgeBand::None).then(|| {
            let (wc, ww) = self.window_raw_of(slot);
            self.brush_band.limits(wc, ww, self.brush_sensitivity)
        });
        let Some(vol) = self.slots[slot].study.as_ref().map(|s| &s.volume) else {
            return;
        };
        let Some(e) = self.edit.as_mut().filter(|e| e.slot == slot) else {
            return;
        };
        let axis = e.stack.axis;
        let ball = e.ball.get_or_insert_with(|| BallStroke {
            foot: contours::BallFootprint::new(&vol.grid(), axis, radius_mm),
            erase,
            base: Default::default(),
            samples: 0,
        });
        let changed = ball
            .foot
            .sweep(from, to, radius_mm, |[i, j, k]| match band {
                None => true,
                Some((lo, hi)) => {
                    let g = vol.index(i, j, k) as f32;
                    g >= lo && g <= hi
                }
            });
        // The drawing slice now; every other one every BALL_SPREAD samples,
        // a share of them on each sample so that no sample carries them all;
        // everything on the last. Counted in samples, not in time, so the
        // same stroke lands the same however fast the frames came.
        ball.samples += 1;
        let turn = ball.samples % BALL_SPREAD;
        let levels: Vec<(usize, [usize; 4])> = if last {
            ball.foot.take_dirty_boxes()
        } else {
            let mut due: Vec<usize> = ball
                .foot
                .levels()
                .into_iter()
                .filter(|&l| l != level && l % BALL_SPREAD == turn)
                .collect();
            if changed {
                due.push(level);
            }
            due.into_iter()
                .filter_map(|l| ball.foot.take_dirty_box_at(l).map(|b| (l, b)))
                .collect()
        };
        if Self::merge_ball(e, &levels) {
            self.flush_edit_sample(last);
        }
    }

    /// Merge what the stack's 3-D stroke marked on the given levels since
    /// they were last merged (each with the box of those cells) into its
    /// contours: over a window around the box only, from the slice as the
    /// stroke found it and the stroke's cells, into what the earlier merges
    /// left ([`contours::BallFootprint::merge`]). The levels are
    /// independent, so they are merged side by side. Returns whether
    /// anything was merged.
    fn merge_ball(e: &mut EditStack, levels: &[(usize, [usize; 4])]) -> bool {
        let EditStack { ball, stack, .. } = e;
        let Some(ball) = ball.as_mut() else {
            return false;
        };
        if levels.is_empty() {
            return false;
        }
        for &(level, _) in levels {
            ball.base
                .entry(level)
                .or_insert_with(|| stack.region_at(level).cloned().unwrap_or_default());
        }
        let empty = contours::Region::new();
        let (foot, base, erase) = (&ball.foot, &ball.base, ball.erase);
        let stack_ref = &*stack;
        let merged: Vec<(usize, contours::Region)> = levels
            .par_iter()
            .map(|&(level, b)| {
                let current = stack_ref.region_at(level).unwrap_or(&empty);
                (level, foot.merge(level, b, &base[&level], current, erase))
            })
            .collect();
        for (level, region) in merged {
            *stack.region_mut(level) = region;
        }
        stack.prune();
        true
    }

    /// Land a 3-D stroke whole: every slice it reached and has not merged
    /// yet goes into the contours, and the stack is left waiting to be
    /// written (by [`Self::end_contour_stroke`], or the next flush).
    fn finish_ball(&mut self) {
        let Some(e) = self.edit.as_mut() else { return };
        let Some(levels) = e.ball.as_mut().map(|b| b.foot.take_dirty_boxes()) else {
            return;
        };
        if Self::merge_ball(e, &levels) {
            e.pending = true;
        }
        e.ball = None;
    }

    /// Merge a grown region (linear voxel indices) into the structure the
    /// tools edit: its outline on every axial slice it reached, traced the
    /// way the generators trace a mask ([`Stack::from_voxels`]), united with
    /// the contours already on that slice. The limiting structure was
    /// honoured by the grow itself. One undo step; a workspace with no
    /// structure to edit gets a new one, as a first stroke does.
    pub(super) fn grow_into_structure(&mut self, slot: usize, voxels: &[u32]) {
        let Some(dims) = self.slots[slot].study.as_ref().map(|s| s.volume.dims) else {
            return;
        };
        let grown = Stack::from_voxels(voxels, dims, 2);
        if grown.is_empty() {
            return;
        }
        let Some((set, roi)) = self.ensure_edit_roi(slot) else {
            return;
        };
        if self.working_stack(slot, set, roi, 2).is_none() {
            return;
        }
        self.push_roi_undo(slot, set, roi);
        let Some(e) = self.edit.as_mut() else { return };
        for s in grown.slices {
            let region = e.stack.region_mut(s.level);
            *region = if region.is_empty() {
                s.region
            } else {
                region.boolean(&s.region, crate::structops::BoolOp::Union)
            };
        }
        e.stack.prune();
        self.flush_edit();
        self.interp = None;
    }

    /// Delete the one contour the crosshair sits inside, on the current
    /// slice - the delete-contour tool, with the crosshair standing in for
    /// the pointer this window does not have.
    pub(super) fn delete_contour_at_cursor(&mut self, slot: usize) -> bool {
        let axis = self.edit_axis(slot);
        let [ua, va] = contours::plane_axes(axis);
        let c = self.slots[slot].cursor;
        let p = [c[ua], c[va]];
        let level = self.edit_level(slot);
        let mut hit = false;
        let ok = self.with_edit_stack(slot, |st, _| {
            if let Some(region) = st
                .slices
                .iter_mut()
                .find(|s| s.level == level)
                .map(|s| &mut s.region)
            {
                if let Some(i) = region.ring_at(p) {
                    region.rings.remove(i);
                    region.normalize();
                    hit = true;
                }
            }
        });
        if ok && !hit {
            self.notice = Some(
                "The crosshair is not inside a contour of this structure on this slice.".into(),
            );
        }
        ok
    }

    /// Push the contour under the pointer: every vertex within `radius_mm`
    /// moves with the drag, by a cosine falloff, so the outline deforms
    /// smoothly instead of developing a corner.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nudge_contour(
        &mut self,
        slot: usize,
        plane: ViewPlane,
        level: usize,
        from: [f64; 3],
        to: [f64; 3],
        radius_mm: f64,
        first: bool,
    ) {
        let Some((set, roi)) = self.edit_target(slot) else {
            return;
        };
        let axis = contours::axis_of_plane(plane);
        let Some(spacing) = self.slots[slot].study.as_ref().map(|s| s.volume.spacing) else {
            return;
        };
        if self.working_stack(slot, set, roi, axis).is_none() {
            return;
        }
        let [ua, va] = contours::plane_axes(axis);
        // The radius is a distance in millimetres; the ring lives on the
        // lattice, so the geometry is told how long a unit of each axis is.
        let mm = [spacing[ua], spacing[va]];
        let (a, b) = (uv(axis, from), uv(axis, to));
        // One undo step per stroke, taken before its first sample, as the
        // contour brush does: a snapshot of the whole ROI per mouse sample
        // cost a copy of every contour each frame and filled the undo stack
        // in half a second, so Ctrl+Z took back one sample of the drag.
        if first {
            self.push_roi_undo(slot, set, roi);
        }
        let Some(e) = self.edit.as_mut() else { return };
        let Some(region) = e
            .stack
            .slices
            .iter_mut()
            .find(|s| s.level == level)
            .map(|s| &mut s.region)
        else {
            return;
        };
        if !region.nudge(a, b, radius_mm, mm) {
            return;
        }
        self.flush_edit_sample(false);
    }

    // -- what the views draw ----------------------------------------------

    /// The contour under construction, in the in-plane voxel coordinates of
    /// `plane`, plus whether it is a spline (drawn as its curve, not as the
    /// clicked chain).
    pub(super) fn draw_preview(
        &self,
        slot: usize,
        plane: ViewPlane,
        slice: usize,
    ) -> Option<Vec<[f64; 3]>> {
        let d = self.draw.as_ref()?;
        if d.slot != slot || d.plane != plane || d.slice != slice {
            return None;
        }
        if self.seg_tool == SegTool::Spline && d.pts.len() >= 3 {
            let axis = contours::axis_of_plane(plane);
            let [ua, va] = contours::plane_axes(axis);
            let uvs: Vec<[f64; 2]> = d.pts.iter().map(|p| uv(axis, *p)).collect();
            return Some(
                spline_ring(&uvs, 12)
                    .into_iter()
                    .map(|p| {
                        let mut v = [0.0f64; 3];
                        v[ua] = p[0];
                        v[va] = p[1];
                        v[axis] = slice as f64;
                        v
                    })
                    .collect(),
            );
        }
        Some(d.pts.clone())
    }
}

/// The rings of one interpolated slice in a view's pixel coordinates, and
/// the colour to draw them in.
pub(super) type InterpRings = (Vec<Vec<[f32; 2]>>, [u8; 3]);

/// The interpolated slices of the edited structure, kept while the contour
/// window shows them: they are a *preview*, and are only written into the
/// structure when accepted - which is why the preview is not simply added
/// to the stack.
pub(super) struct InterpPreview {
    pub slot: usize,
    pub set: usize,
    pub roi: usize,
    pub axis: usize,
    pub stack: Stack,
    pub gen: u64,
}

impl ViewerApp {
    /// The lattice axis the contour tools currently work along: whatever the
    /// working stack was cut on, and the axial stack when there is none.
    pub(super) fn edit_axis(&self, slot: usize) -> usize {
        self.edit
            .as_ref()
            .filter(|e| e.slot == slot)
            .map(|e| e.stack.axis)
            .unwrap_or(2)
    }

    /// "The current slice" for every per-slice operation: the slice *shown*
    /// in the view that looks along the drawing axis, which is the one the
    /// strokes land on. The crosshair is the fallback - the wheel moves a
    /// view's slice without moving it.
    pub(super) fn edit_level(&self, slot: usize) -> usize {
        let axis = self.edit_axis(slot);
        let n = self.slots[slot]
            .study
            .as_ref()
            .map(|s| s.volume.dims[axis])
            .unwrap_or(1);
        let shown = self.slots[slot]
            .views
            .iter()
            .find(|v| contours::axis_of_plane(v.plane) == axis)
            .map(|v| v.slice);
        let level = match shown {
            Some(s) => s,
            None => self.slots[slot].cursor[axis].round().max(0.0) as usize,
        };
        level.min(n.saturating_sub(1))
    }

    /// Run `f` on the working stack of the edited ROI and write the result
    /// back, with one undo step. Returns false when there is nothing to edit.
    pub(super) fn with_edit_stack(
        &mut self,
        slot: usize,
        f: impl FnOnce(&mut Stack, [usize; 3]),
    ) -> bool {
        let Some((set, roi)) = self.edit_target(slot) else {
            return false;
        };
        if self.set_locked(slot, set) {
            self.locked_notice(slot);
            return false;
        }
        let axis = self.edit_axis(slot);
        if self.working_stack(slot, set, roi, axis).is_none() {
            return false;
        }
        let Some(dims) = self.slots[slot].study.as_ref().map(|s| s.volume.dims) else {
            return false;
        };
        self.push_roi_undo(slot, set, roi);
        if let Some(e) = self.edit.as_mut() {
            f(&mut e.stack, dims);
            e.stack.prune();
        }
        self.flush_edit();
        self.interp = None;
        true
    }

    /// [`Self::with_edit_stack`] on the stacking axis in use, with the undo
    /// step optional: a drag pushes one at its first sample only.
    pub(super) fn edit_stack_step(
        &mut self,
        slot: usize,
        push_undo: bool,
        f: impl FnOnce(&mut Stack, [usize; 3]),
    ) -> bool {
        let Some((set, roi)) = self.edit_target(slot) else {
            return false;
        };
        if self.set_locked(slot, set) {
            self.locked_notice(slot);
            return false;
        }
        let axis = self.edit_axis(slot);
        if self.working_stack(slot, set, roi, axis).is_none() {
            return false;
        }
        let Some(dims) = self.slots[slot].study.as_ref().map(|s| s.volume.dims) else {
            return false;
        };
        if push_undo {
            self.push_roi_undo(slot, set, roi);
        }
        if let Some(e) = self.edit.as_mut() {
            f(&mut e.stack, dims);
            e.stack.prune();
        }
        self.flush_edit_sample(false);
        self.interp = None;
        true
    }

    /// What the contour window reports about the structure being edited.
    pub(super) fn edit_summary(
        &mut self,
        slot: usize,
    ) -> Option<(String, String, f64, usize, usize)> {
        let (set, roi) = self.edit_target(slot)?;
        let study = self.slots[slot].study.as_ref()?;
        let r = study.structure_sets.get(set)?.rois.get(roi)?;
        let points: usize = r.contours.iter().map(|c| c.points.len()).sum();
        // The name, type and point count are read fresh; the volume needs
        // the whole slice stack, so it is kept until the structure changes
        // (every edit moves `structures_gen`; the counts and the volume's
        // identity are in the key as well, in case something else did not).
        let key = (
            slot,
            set,
            roi,
            self.structures_gen(slot),
            Arc::as_ptr(&study.volume) as usize,
            r.contours.len(),
            points,
        );
        // The working stack of this very structure, on the axial stack the
        // structure is written as, is what it is right now (more so while a
        // stroke waits to be written): no need to read the contours back
        // into a stack, which on every brush sample cost the structure's
        // whole conversion again.
        let working = self
            .edit
            .as_ref()
            .filter(|e| {
                e.slot == slot
                    && e.set == set
                    && e.roi == roi
                    && e.stack.axis == 2
                    && e.gen == self.structures_gen(slot)
            })
            .map(|e| (e.stack.volume_cm3(study.volume.spacing), e.stack.occupied()));
        if let Some((cm3, occupied)) = working {
            let (name, roi_type) = (r.name.clone(), r.roi_type.clone());
            return Some((name, roi_type, cm3, occupied, points));
        }
        let (cm3, occupied) = match self.edit_summary_cache {
            Some((k, v)) if k == key => v,
            _ => {
                let grid = study.volume.grid();
                let st = Stack::from_roi(r, &grid);
                (st.volume_cm3(grid.spacing), st.occupied())
            }
        };
        let (name, roi_type) = (r.name.clone(), r.roi_type.clone());
        self.edit_summary_cache = Some((key, (cm3, occupied)));
        Some((name, roi_type, cm3, occupied, points))
    }

    /// Set the RT ROI Interpreted Type of the edited structure - the tag a
    /// planning system branches on.
    pub(super) fn set_edit_roi_type(&mut self, slot: usize, roi_type: &str) {
        let Some((set, roi)) = self.edit_target(slot) else {
            return;
        };
        if let Some(r) = self.slots[slot].roi_mut(set, roi) {
            r.roi_type = roi_type.to_string();
        }
        self.settings_gen += 1;
    }

    // -- per-slice operations ---------------------------------------------

    /// Copy this slice's contours to the clipboard.
    pub(super) fn copy_slice_contours(&mut self, slot: usize) -> bool {
        let Some((set, roi)) = self.edit_target(slot) else {
            return false;
        };
        let axis = self.edit_axis(slot);
        let level = self.edit_level(slot);
        if self.working_stack(slot, set, roi, axis).is_none() {
            return false;
        }
        let region = self
            .edit
            .as_ref()
            .and_then(|e| e.stack.region_at(level))
            .cloned();
        match region {
            Some(r) if !r.is_empty() => {
                self.contour_clip = Some((axis, r));
                true
            }
            _ => false,
        }
    }

    /// Paste the clipboard onto the current slice, in the current draw mode.
    pub(super) fn paste_slice_contours(&mut self, slot: usize) -> bool {
        let Some((axis, region)) = self.contour_clip.clone() else {
            return false;
        };
        if axis != self.edit_axis(slot) {
            self.notice = Some(
                "The copied contours were taken on another plane; switch back to it to \
                 paste them."
                    .into(),
            );
            return false;
        }
        let level = self.edit_level(slot);
        let mode = self.draw_mode;
        self.with_edit_stack(slot, |st, _| {
            let dst = st.region_mut(level);
            for ring in &region.rings {
                if mode == DrawMode::Subtract {
                    dst.subtract_ring(ring);
                } else {
                    dst.add_ring(ring);
                }
            }
        })
    }

    /// Delete every contour of the current slice.
    pub(super) fn clear_slice_contours(&mut self, slot: usize) -> bool {
        let level = self.edit_level(slot);
        self.with_edit_stack(slot, |st, _| st.remove_level(level))
    }

    /// Thin the structure out: keep one slice in `keep`, drop the rest,
    /// between `from` and `to` inclusive. The "delete multiple
    /// contours", which exists because interpolation can put them back.
    pub(super) fn thin_slices(&mut self, slot: usize, keep: usize, from: usize, to: usize) -> bool {
        let keep = keep.max(2);
        self.with_edit_stack(slot, |st, _| {
            st.slices.retain(|s| {
                s.level < from || s.level > to || (s.level - from).is_multiple_of(keep)
            });
        })
    }

    /// Keep, or delete, the connected piece the crosshair sits in - the
    /// "keep component" and "delete component" of a planning system, picked
    /// with the crosshair instead of a click because that is the pointer
    /// this window has.
    pub(super) fn component_at_cursor(&mut self, slot: usize, keep: bool) -> bool {
        let Some(dims) = self.slots[slot].study.as_ref().map(|s| s.volume.dims) else {
            return false;
        };
        let c = self.slots[slot].cursor;
        let v = [
            (c[0].round().max(0.0) as usize).min(dims[0].saturating_sub(1)),
            (c[1].round().max(0.0) as usize).min(dims[1].saturating_sub(1)),
            (c[2].round().max(0.0) as usize).min(dims[2].saturating_sub(1)),
        ];
        let mut hit = false;
        let ok = self.with_edit_stack(slot, |st, dims| {
            let axis = st.axis;
            let [ua, va] = contours::plane_axes(axis);
            hit = st
                .region_at(v[axis])
                .is_some_and(|r| r.contains([v[ua] as f64, v[va] as f64]));
            if hit {
                let out = st.component_at(dims, v, keep);
                *st = out;
            }
        });
        if ok && !hit {
            self.notice = Some(
                "The crosshair is not inside this structure - put it in the piece to \
                 keep or delete first."
                    .into(),
            );
        }
        ok
    }

    /// Move the whole structure so that its centroid lands under the
    /// crosshair, in the plane it is drawn on.
    pub(super) fn move_to_crosshair(&mut self, slot: usize) -> bool {
        let axis = self.edit_axis(slot);
        let [ua, va] = contours::plane_axes(axis);
        let c = self.slots[slot].cursor;
        let target = [c[ua], c[va]];
        let level = c[axis];
        self.with_edit_stack(slot, |st, dims| {
            let cur = st.centroid();
            st.translate([target[0] - cur[0], target[1] - cur[1]]);
            // Along the stacking axis the slices are relabelled by a whole
            // number of levels, so nothing is resampled.
            let d = (level - st.centroid3()[axis]).round() as i64;
            st.shift_levels(d, dims);
        })
    }

    // -- interpolation -----------------------------------------------------

    /// Recompute the interpolation preview if it is stale.
    pub(super) fn refresh_interp(&mut self, slot: usize) {
        let Some((set, roi)) = self.edit_target(slot) else {
            self.interp = None;
            return;
        };
        let axis = self.edit_axis(slot);
        let fresh = self.interp.as_ref().is_some_and(|p| {
            p.slot == slot
                && p.set == set
                && p.roi == roi
                && p.axis == axis
                && p.gen == self.structures_gen(slot)
        });
        if fresh {
            return;
        }
        if self.working_stack(slot, set, roi, axis).is_none() {
            self.interp = None;
            return;
        }
        let Some(dims) = self.slots[slot].study.as_ref().map(|s| s.volume.dims) else {
            return;
        };
        let Some(e) = self.edit.as_ref() else { return };
        let mut stack = e.stack.interpolated(dims);
        if self.interp_snap {
            self.snap_stack_to_edges(slot, axis, &mut stack);
        }
        self.interp = Some(InterpPreview {
            slot,
            set,
            roi,
            axis,
            stack,
            gen: self.structures_gen(slot),
        });
    }

    /// Pull every interpolated ring onto the edge the image shows there:
    /// smart interpolation.
    ///
    /// Interpolation says where the boundary *should* run between two drawn
    /// slices; the picture says where it does. The correction is per slice
    /// and local - a crop around the slice's own contours, its gradient,
    /// and every vertex moved along the curve's normal to the ridge nearest
    /// it ([`crate::livewire::Edges`]) - so a hundred interpolated slices
    /// cost a hundred small Sobels rather than a hundred whole ones.
    fn snap_stack_to_edges(&self, slot: usize, axis: usize, stack: &mut Stack) {
        const REACH_PX: f64 = 3.0;
        let Some(study) = self.slots[slot].study.as_ref() else {
            return;
        };
        let vol = &study.volume;
        if vol.is_empty() {
            return;
        }
        let [ua, va] = contours::plane_axes(axis);
        let (nu, nv) = (vol.dims[ua], vol.dims[va]);
        let window = self.window_raw_of(slot);
        let margin = REACH_PX.ceil() as usize + 2;
        for s in stack.slices.iter_mut() {
            if s.region.is_empty() || s.level >= vol.dims[axis] {
                continue;
            }
            let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
            for ring in &s.region.rings {
                for p in &ring.pts {
                    for a in 0..2 {
                        lo[a] = lo[a].min(p[a]);
                        hi[a] = hi[a].max(p[a]);
                    }
                }
            }
            if lo[0] > hi[0] {
                continue;
            }
            let u0 = (lo[0].floor() as isize - margin as isize).max(0) as usize;
            let v0 = (lo[1].floor() as isize - margin as isize).max(0) as usize;
            let u1 = (((hi[0].ceil() as isize) + margin as isize).max(0) as usize)
                .min(nu.saturating_sub(1));
            let v1 = (((hi[1].ceil() as isize) + margin as isize).max(0) as usize)
                .min(nv.saturating_sub(1));
            if u0 + 2 >= u1 || v0 + 2 >= v1 {
                continue;
            }
            let (bw, bh) = (u1 - u0 + 1, v1 - v0 + 1);
            let mut crop = vec![0.0f32; bw * bh];
            for v in v0..=v1 {
                for u in u0..=u1 {
                    let mut idx = [0usize; 3];
                    idx[ua] = u;
                    idx[va] = v;
                    idx[axis] = s.level;
                    crop[(v - v0) * bw + (u - u0)] = vol.index(idx[0], idx[1], idx[2]) as f32;
                }
            }
            let edges = crate::livewire::Edges::new(&crop, bw, bh, [u0 as f64, v0 as f64], window);
            for ring in s.region.rings.iter_mut() {
                *ring = Poly::new(edges.snap(&ring.pts, REACH_PX));
            }
        }
    }

    /// How many slices the preview holds.
    pub(super) fn interp_count(&self, slot: usize) -> usize {
        self.interp
            .as_ref()
            .filter(|p| p.slot == slot)
            .map(|p| p.stack.occupied())
            .unwrap_or(0)
    }

    /// Accept the interpolated contours: one slice (the current one) or all.
    pub(super) fn accept_interp(&mut self, slot: usize, all: bool) -> bool {
        let level = self.edit_level(slot);
        let Some(p) = self.interp.as_ref().filter(|p| p.slot == slot) else {
            return false;
        };
        let take: Vec<(usize, crate::contours::Region)> = p
            .stack
            .slices
            .iter()
            .filter(|s| all || s.level == level)
            .map(|s| (s.level, s.region.clone()))
            .collect();
        if take.is_empty() {
            return false;
        }
        self.with_edit_stack(slot, |st, _| {
            for (level, region) in take {
                *st.region_mut(level) = region;
            }
        })
    }

    /// The interpolated rings to draw on one view, in that view's pixel
    /// coordinates. Only the plane the interpolation runs along can show
    /// them: on the other two the preview is a cross-section of contours
    /// that do not exist yet.
    pub(super) fn interp_preview_at(
        &self,
        slot: usize,
        plane: ViewPlane,
        level: usize,
    ) -> Option<InterpRings> {
        let p = self.interp.as_ref()?;
        if p.slot != slot || p.axis != contours::axis_of_plane(plane) {
            return None;
        }
        let region = p.stack.region_at(level)?;
        let study = self.slots[slot].study.as_ref()?;
        let color = study.structure_sets.get(p.set)?.rois.get(p.roi)?.color;
        let [ua, va] = contours::plane_axes(p.axis);
        let rings = region
            .rings
            .iter()
            .map(|r| {
                r.pts
                    .iter()
                    .map(|q| {
                        let mut v = [0.0f64; 3];
                        v[ua] = q[0];
                        v[va] = q[1];
                        v[p.axis] = level as f64;
                        let pp = study.volume.voxel_to_plane_pixel(plane, v);
                        [pp[0] as f32, pp[1] as f32]
                    })
                    .collect()
            })
            .collect();
        Some((rings, color))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_edge_bands_say_what_they_mean() {
        // Window: level 40, width 400 - an ordinary soft-tissue window.
        let (l, w) = (40.0, 400.0);
        let (lo, hi) = EdgeBand::None.limits(l, w, 0.5);
        assert!(lo < -3000.0 && hi > 3000.0, "anything goes");

        // Bone starts at 200 HU, and the reach lowers that threshold by a
        // fraction of the window rather than by a fixed number, so it means
        // the same on a lung window as on a bone one.
        let (lo, hi) = EdgeBand::Bone.limits(l, w, 0.0);
        assert_eq!((lo, hi), (200.0, f32::MAX));
        let (lo, _) = EdgeBand::Bone.limits(l, w, 0.25);
        assert_eq!(lo, 100.0);

        // Air is the other end, and its reach goes the other way.
        let (lo, hi) = EdgeBand::Air.limits(l, w, 0.0);
        assert_eq!((lo, hi), (f32::MIN, -400.0));
        assert_eq!(EdgeBand::Air.limits(l, w, 0.25).1, -300.0);

        // Bright and dark are the window's own halves.
        assert_eq!(EdgeBand::Bright.limits(l, w, 0.0).0, 40.0);
        assert_eq!(EdgeBand::Dark.limits(l, w, 0.0).1, 40.0);
    }

    #[test]
    fn one_piece_is_kept_and_it_is_the_one_the_stroke_stands_on() {
        // Two blobs, four columns apart, in a 9 x 3 image.
        let (w, h) = (9usize, 3usize);
        let mut m = vec![0u8; w * h];
        for y in 0..h {
            for x in [0usize, 1, 7, 8] {
                m[y * w + x] = 1;
            }
        }
        let mut a = m.clone();
        keep_one_piece(&mut a, w, h, Some((0, 1)));
        assert_eq!(a.iter().filter(|&&v| v != 0).count(), 6);
        assert_eq!(a[w + 8], 0, "the far blob is gone");

        // A seed on the other blob keeps that one instead.
        let mut b = m.clone();
        keep_one_piece(&mut b, w, h, Some((8, 1)));
        assert_eq!(b[w + 8], 1);
        assert_eq!(b[w], 0);

        // With no seed the larger piece wins; with equal pieces, one of
        // them, and never both.
        let mut c = m.clone();
        c[0] = 0;
        keep_one_piece(&mut c, w, h, None);
        assert_eq!(c.iter().filter(|&&v| v != 0).count(), 6);

        // Nothing in, nothing out - and no panic.
        let mut empty = vec![0u8; w * h];
        keep_one_piece(&mut empty, w, h, Some((3, 1)));
        assert!(empty.iter().all(|&v| v == 0));
    }

    /// A write of a sagittal stack re-cuts the axial slices the vertices it
    /// changed reach (with their neighbours, a voxel more either way);
    /// nothing when nothing changed; everything when most of the stack did.
    #[test]
    fn an_off_axis_write_re_cuts_the_slab_the_edit_reached() {
        let ring = |k0: f64, k1: f64| Poly::new(vec![[2.0, k0], [9.0, k0], [9.0, k1], [2.0, k1]]);
        let mut st = Stack::empty(0);
        st.region_mut(4).rings.push(ring(10.0, 20.0));
        st.region_mut(5).rings.push(ring(30.0, 40.0));
        // A tall ring with a vertex every voxel along one side.
        let mut tall = vec![[2.0, 10.0]];
        tall.extend((10..=90).map(|k| [9.0, k as f64]));
        tall.push([2.0, 90.0]);
        st.region_mut(6).rings.push(Poly::new(tall));
        assert_eq!(recut_levels(&st, &st, 100), Some(None));
        // Slice 5's top moves from 40 to 44: the moved vertices and their
        // neighbours, down to 30.
        let mut grown = st.clone();
        grown.region_mut(5).rings[0] = ring(30.0, 44.0);
        assert_eq!(recut_levels(&st, &grown, 100), Some(Some([29, 45])));
        // One vertex of the tall ring pushed out: only where it was.
        let mut pushed = st.clone();
        let p = pushed.region_mut(6).rings[0]
            .pts
            .iter_mut()
            .find(|p| p[1] == 50.0)
            .unwrap();
        p[0] = 9.5;
        assert_eq!(recut_levels(&st, &pushed, 100), Some(Some([48, 52])));
        // A slice emptied counts with what it had.
        let mut gone = st.clone();
        gone.remove_level(4);
        assert_eq!(recut_levels(&st, &gone, 100), Some(Some([9, 21])));
        // More than half of the axial slices: all of them; and another
        // stacking axis compares with nothing.
        let mut moved = st.clone();
        moved.region_mut(6).rings[0].translate([0.5, 0.0]);
        assert_eq!(recut_levels(&st, &moved, 100), None);
        assert_eq!(recut_levels(&st, &Stack::empty(2), 100), None);
    }
}
