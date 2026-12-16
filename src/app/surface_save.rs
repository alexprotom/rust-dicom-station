//! *Save ▸ Structures as surfaces*: a workspace's structures and segments
//! written for other programs - binary STL (one file per structure, for a
//! 3D printer or a mesh editor), OBJ with its colours, or an OpenUSD text
//! layer (for Omniverse and the USD tools) - and a 4D group's phases as one
//! animated OpenUSD layer, a time sample per phase. The files and their
//! conventions (patient LPS millimetres, the `SPACE=LPS` tag 3D Slicer
//! reads, outward winding) are [`crate::surface_export`]'s.
//!
//! What is written is what the scene would show: the structures ticked in
//! the data tree, of the workspace's active structure set, and its visible
//! segments with something in them. The phases of a group carry the same
//! structures, by name, from each phase's own set. Meshing runs on a worker
//! ([`ViewerApp::surface_job`]); the files written are reported when it
//! lands.

use super::save_menu::SaveRequest;
use super::*;
use crate::surface_export::{self, Format, Surface};

/// A whole breath in four seconds: how fast an animated layer plays its
/// phases, whatever their number.
const BREATH_SECONDS: f64 = 4.0;

/// What a workspace has to give as surfaces.
pub(super) struct SurfaceSource {
    /// Structures ticked in the tree, of the active set.
    pub structures: usize,
    /// Visible segments with something in them.
    pub segments: usize,
    /// The 4D group's name and the number of its phases that have a
    /// structure set, when there are two or more.
    pub phases: Option<(String, usize)>,
}

impl ViewerApp {
    /// What `slot` can write as surfaces.
    pub(super) fn surface_source(&self, slot: usize) -> SurfaceSource {
        let s = &self.slots[slot];
        let structures = s
            .active_structures()
            .map(|ss| {
                ss.rois
                    .iter()
                    .enumerate()
                    .filter(|(i, r)| s.roi_visible.get(*i).copied().unwrap_or(true) && !r.is_poi())
                    .count()
            })
            .unwrap_or(0);
        let segments = s.segs().iter().filter(|g| g.visible && g.count > 0).count();
        let phases = self.fourd_phases(slot).and_then(|(name, idxs, _)| {
            let study = s.study.as_ref()?;
            let n = idxs
                .iter()
                .filter(|&&i| {
                    study.series.get(i).is_some_and(|se| {
                        study
                            .structure_sets
                            .iter()
                            .any(|ss| ss.referenced_series_uid == se.uid)
                    })
                })
                .count();
            (n >= 2).then_some((name, n))
        });
        SurfaceSource {
            structures,
            segments,
            phases,
        }
    }

    /// The *Save* menu's submenu: one entry per format for each workspace
    /// with something to write, and the animated layer for a 4D group.
    pub(super) fn surfaces_menu(&self, ui: &mut egui::Ui, loaded: &[usize]) -> Option<SaveRequest> {
        let sources: Vec<(usize, SurfaceSource)> = loaded
            .iter()
            .map(|&slot| (slot, self.surface_source(slot)))
            .filter(|(_, s)| s.structures + s.segments > 0)
            .collect();
        let busy = self.surface_job.is_some();
        let mut req = None;
        ui.add_enabled_ui(!sources.is_empty() && !busy, |ui| {
            ui.menu_button("◎ Structures as surfaces", |ui| {
                let many = sources.len() > 1;
                for (slot, src) in &sources {
                    if many {
                        ui.separator();
                        ui.weak(format!(
                            "Workspace {} · {}",
                            SLOT_NAMES[*slot],
                            self.workspace_summary(*slot)
                        ));
                    }
                    ui.weak(format!(
                        "{} structure(s), {} segment(s) - those on show",
                        src.structures, src.segments
                    ));
                    for format in Format::ALL {
                        let tip = match format {
                            Format::Stl => {
                                "Binary STL, one file per structure, into a folder \
                                 (patient coordinates, LPS mm, tagged for 3D Slicer)"
                            }
                            Format::Obj => "One OBJ with every structure and its colour (.mtl)",
                            Format::Usd => {
                                "An OpenUSD text layer, one mesh per structure \
                                 (millimetres, Z up), for Omniverse and the USD tools"
                            }
                        };
                        if ui.button(format.label()).on_hover_text(tip).clicked() {
                            req = Some(SaveRequest::Surfaces {
                                slot: *slot,
                                format,
                                phases: false,
                            });
                            ui.close();
                        }
                    }
                    if let Some((group, n)) = &src.phases {
                        if ui
                            .button(format!("OpenUSD, the {n} phases of {group}, animated"))
                            .on_hover_text(
                                "One OpenUSD layer, the structures of every phase as \
                                 time samples: the breathing anatomy, played in any USD viewer",
                            )
                            .clicked()
                        {
                            req = Some(SaveRequest::Surfaces {
                                slot: *slot,
                                format: Format::Usd,
                                phases: true,
                            });
                            ui.close();
                        }
                    }
                }
            });
        });
        req
    }

    /// Ask where, then write on a worker.
    pub(super) fn save_surfaces(&mut self, slot: usize, format: Format, phases: bool) {
        let stem = file_stem_of(&self.workspace_summary(slot));
        if format.writes_folder() {
            self.ask_folder("Save the structures as STL files into", move |app, dir| {
                app.start_surface_job(slot, format, phases, dir);
            });
        } else {
            let name = if phases {
                format!("{stem}_4D.{}", format.extension())
            } else {
                format!("{stem}.{}", format.extension())
            };
            let filter = pick::Filter {
                name: if format == Format::Obj {
                    "OBJ"
                } else {
                    "OpenUSD"
                },
                exts: if format == Format::Obj {
                    &["obj"]
                } else {
                    &["usda"]
                },
            };
            self.ask_save(
                "Save the structures as surfaces",
                name,
                None,
                Some(filter),
                move |app, path| app.start_surface_job(slot, format, phases, path),
            );
        }
    }

    /// Snapshot what is to be written and hand it to a worker.
    pub(super) fn start_surface_job(
        &mut self,
        slot: usize,
        format: Format,
        phases: bool,
        target: PathBuf,
    ) {
        if self.surface_job.is_some() {
            return;
        }
        let s = &self.slots[slot];
        let Some(study) = s.study.as_ref() else {
            return;
        };
        // The structures on show, by index and by name.
        let shown: Vec<usize> = s
            .active_structures()
            .map(|ss| {
                (0..ss.rois.len())
                    .filter(|i| s.roi_visible.get(*i).copied().unwrap_or(true))
                    .collect()
            })
            .unwrap_or_default();
        let set = s.active_structures().cloned();
        let names: Vec<String> = set
            .as_ref()
            .map(|ss| shown.iter().map(|&i| ss.rois[i].name.clone()).collect())
            .unwrap_or_default();
        let progress = Arc::new(Progress::default());
        if phases {
            // Every phase's own set, the structures of the same names.
            let Some((_, idxs, labels)) = self.fourd_phases(slot) else {
                return;
            };
            let sets: Vec<(String, crate::rtstruct::StructureSet)> = idxs
                .iter()
                .zip(labels)
                .filter_map(|(&i, label)| {
                    let uid = &study.series.get(i)?.uid;
                    let ss = study
                        .structure_sets
                        .iter()
                        .find(|ss| &ss.referenced_series_uid == uid)?;
                    Some((label, ss.clone()))
                })
                .collect();
            let fps = sets.len() as f64 / BREATH_SECONDS;
            progress.set("Meshing the phases");
            self.surface_job = Some(Job::spawn(progress, move |p| {
                let mut frames = Vec::new();
                for (k, (label, ss)) in sets.iter().enumerate() {
                    p.set(format!("Meshing phase {} of {}", k + 1, sets.len()));
                    if p.cancelled() {
                        anyhow::bail!(crate::progress::CANCELLED);
                    }
                    let surfaces = surface_export::of_structures(ss, &|_, r| {
                        names.iter().any(|n| n == &r.name)
                    });
                    frames.push((label.clone(), surfaces));
                }
                let path = target.with_extension("usda");
                surface_export::write_usd_frames(&frames, &path, fps)?;
                Ok(vec![path])
            }));
        } else {
            let segs: Vec<Segmentation> = s
                .segs()
                .iter()
                .filter(|g| g.visible && g.count > 0)
                .cloned()
                .collect();
            let volume = study.volume.clone();
            progress.set("Meshing the structures");
            self.surface_job = Some(Job::spawn(progress, move |p| {
                let mut surfaces: Vec<Surface> = match &set {
                    Some(ss) => surface_export::of_structures(ss, &|i, _| shown.contains(&i)),
                    None => Vec::new(),
                };
                if p.cancelled() {
                    anyhow::bail!(crate::progress::CANCELLED);
                }
                let refs: Vec<&Segmentation> = segs.iter().collect();
                surfaces.extend(surface_export::of_segments(&refs, &volume));
                p.set("Writing");
                surface_export::write(format, &surfaces, &target)
            }));
        }
    }

    /// A finished write: what was written, or why not.
    pub(super) fn poll_surface_job(&mut self, ctx: &egui::Context) {
        match poll_job(&mut self.surface_job, ctx, "Surfaces", &mut self.error) {
            Some(Ok(files)) => {
                let where_ = files
                    .first()
                    .and_then(|f| f.parent())
                    .map(|d| d.display().to_string())
                    .unwrap_or_default();
                self.notice = Some(format!("{} file(s) written to {where_}", files.len()));
            }
            Some(Err(e)) => self.error = Some(format!("{e:#}")),
            None => {}
        }
    }
}

/// A name for the proposed file: letters, digits, `-` and `_`.
fn file_stem_of(s: &str) -> String {
    let stem: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect::<String>()
        .split('_')
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("_");
    if stem.is_empty() {
        "structures".to_string()
    } else {
        stem
    }
}
