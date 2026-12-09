//! Synthetic study transformation for registration QA.
//!
//! Applies a user-defined, exactly-known transform (rigid motion about the
//! volume center plus an optional local Gaussian deformation "bump") to a
//! loaded study and produces a new in-memory study: the CT volume is
//! resampled through the inverse transform, structure contours, dose grids
//! and plan isocenters are carried along. The applied parameters are the
//! ground truth against which the built-in registration can be tested.

use rayon::prelude::*;

use crate::geometry::Vec3;
use std::sync::Arc;

use crate::loader::{LoadedStudy, SeriesInfo};
use crate::progress::Progress;
use crate::registration::RigidTransform;
use crate::rtdose::DoseGrid;
use crate::rtstruct::{Contour, Roi, StructureSet};
use crate::volume::Volume;

/// User-specified simulation parameters (all in patient coordinates).
#[derive(Clone, Copy)]
pub struct SimParams {
    /// Translation in mm.
    pub translation: [f64; 3],
    /// Euler rotation about the volume center, degrees (Rz·Ry·Rx).
    pub rotation_deg: [f64; 3],
    /// Peak displacement vector of the Gaussian bump, mm (0 ⇒ no bump).
    pub bump_amp: [f64; 3],
    /// Bump center in patient coordinates (typically the crosshair).
    pub bump_center: [f64; 3],
    /// Bump standard deviation, mm.
    pub bump_sigma: f64,
}

impl Default for SimParams {
    fn default() -> Self {
        SimParams {
            translation: [10.0, -8.0, 5.0],
            rotation_deg: [0.0, 0.0, 2.0],
            bump_amp: [0.0, 0.0, 0.0],
            bump_center: [0.0, 0.0, 0.0],
            bump_sigma: 25.0,
        }
    }
}

impl SimParams {
    /// ASCII-only description (this string is also written into exported
    /// DICOM StudyDescription, so it must stay default-repertoire safe).
    pub fn describe(&self) -> String {
        let mut s = format!(
            "t=({:.1},{:.1},{:.1})mm r=({:.1},{:.1},{:.1})deg",
            self.translation[0],
            self.translation[1],
            self.translation[2],
            self.rotation_deg[0],
            self.rotation_deg[1],
            self.rotation_deg[2]
        );
        if self.has_bump() {
            s += &format!(
                " bump=({:.1},{:.1},{:.1})mm sigma={:.0} at ({:.0},{:.0},{:.0})",
                self.bump_amp[0],
                self.bump_amp[1],
                self.bump_amp[2],
                self.bump_sigma,
                self.bump_center[0],
                self.bump_center[1],
                self.bump_center[2]
            );
        }
        s
    }

    pub fn has_bump(&self) -> bool {
        self.bump_amp.iter().any(|a| a.abs() > 1e-9) && self.bump_sigma > 1e-6
    }
}

/// The exact forward transform: original point → transformed ("moved
/// patient") point. `T(p) = R(p − c) + c + t + A·exp(−|p − p₀|²/2σ²)`.
pub struct SimTransform {
    rigid: RigidTransform,
    amp: Vec3,
    center: Vec3,
    sigma2: f64,
    has_bump: bool,
}

impl SimTransform {
    pub fn new(params: &SimParams, volume_center: Vec3) -> Self {
        SimTransform {
            rigid: RigidTransform::new(
                [
                    params.rotation_deg[0].to_radians(),
                    params.rotation_deg[1].to_radians(),
                    params.rotation_deg[2].to_radians(),
                    params.translation[0],
                    params.translation[1],
                    params.translation[2],
                ],
                volume_center,
            ),
            amp: Vec3::from_slice(&params.bump_amp),
            center: Vec3::from_slice(&params.bump_center),
            sigma2: params.bump_sigma * params.bump_sigma,
            has_bump: params.has_bump(),
        }
    }

    #[inline]
    fn bump(&self, p: Vec3) -> Vec3 {
        if !self.has_bump {
            return Vec3::ZERO;
        }
        let d = p - self.center;
        self.amp * (-d.dot(d) / (2.0 * self.sigma2)).exp()
    }

    #[inline]
    pub fn map(&self, p: Vec3) -> Vec3 {
        self.rigid.map(p) + self.bump(p)
    }

    /// Inverse via fixed-point iteration on the bump term (exact for pure
    /// rigid). Converges for |∇bump| < 1, i.e. amplitude ≲ 1.5 σ.
    pub fn unmap(&self, q: Vec3) -> Vec3 {
        if !self.has_bump {
            return self.rigid.unmap(q);
        }
        let mut x = self.rigid.unmap(q);
        for _ in 0..15 {
            let x_new = self.rigid.unmap(q - self.bump(x));
            if (x_new - x).length() < 1e-4 {
                return x_new;
            }
            x = x_new;
        }
        x
    }
}

/// Generate the transformed study. Everything is carried along:
/// volume (resampled), structures (points mapped), dose grids (resampled on
/// their own geometry) and plan isocenters (mapped).
pub fn generate_transformed_study(
    src: &LoadedStudy,
    params: &SimParams,
    progress: &Progress,
) -> LoadedStudy {
    let vol = &src.volume;
    let center = vol.voxel_to_patient(
        (vol.dims[0] as f64 - 1.0) * 0.5,
        (vol.dims[1] as f64 - 1.0) * 0.5,
        (vol.dims[2] as f64 - 1.0) * 0.5,
    );
    let t = SimTransform::new(params, center);

    // ---- Volume: V_new(x) = V_old(T⁻¹(x)) ------------------------------
    progress.set("Resampling volume");
    let [nx, ny, nz] = vol.dims;
    let fill = vol.min_value as f32;
    let mut data = vec![0i16; nx * ny * nz];
    // The voxel lattice maps affinely into patient space, so each row walks
    // by a constant step instead of re-deriving the position per voxel; the
    // value range comes out of the same pass rather than a second serial
    // sweep over the whole volume.
    let du = vol.row_dir * vol.spacing[0];
    let dv = vol.col_dir * vol.spacing[1];
    let (min_v, max_v) = data
        .par_chunks_mut(nx * ny)
        .enumerate()
        .map(|(k, plane)| {
            let p0 = vol.voxel_to_patient(0.0, 0.0, k as f64);
            let (mut lo, mut hi) = (i16::MAX, i16::MIN);
            for (j, row) in plane.chunks_exact_mut(nx).enumerate() {
                let mut x = p0 + dv * j as f64;
                for o in row.iter_mut() {
                    let v = vol
                        .sample_patient(t.unmap(x))
                        .unwrap_or(fill)
                        .round()
                        .clamp(i16::MIN as f32, i16::MAX as f32) as i16;
                    *o = v;
                    lo = lo.min(v);
                    hi = hi.max(v);
                    x = x + du;
                }
            }
            (lo, hi)
        })
        .reduce(|| (i16::MAX, i16::MIN), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    let volume = Volume {
        data,
        // Sampled in the source's stored units: the same map.
        rescale: vol.rescale,
        dims: vol.dims,
        spacing: vol.spacing,
        origin: vol.origin,
        row_dir: vol.row_dir,
        col_dir: vol.col_dir,
        normal: vol.normal,
        frame_of_reference_uid: vol.frame_of_reference_uid.clone(),
        min_value: min_v,
        max_value: max_v,
    };

    // ---- Structures: contour points mapped forward (every set) ---------
    progress.set("Transforming structures");
    let structure_sets = src
        .structure_sets
        .iter()
        .map(|ss| StructureSet {
            label: format!("{} (sim)", ss.label),
            frame_of_reference_uid: ss.frame_of_reference_uid.clone(),
            sop_instance_uid: ss.sop_instance_uid.clone(),
            series_instance_uid: ss.series_instance_uid.clone(),
            study_uid: ss.study_uid.clone(),
            referenced_series_uid: ss.referenced_series_uid.clone(),
            file_name: ss.file_name.clone(),
            locked: false,
            rois: ss
                .rois
                .iter()
                .map(|roi| Roi {
                    number: roi.number,
                    name: roi.name.clone(),
                    color: roi.color,
                    roi_type: roi.roi_type.clone(),
                    description: String::new(),
                    contours: roi
                        .contours
                        .iter()
                        .map(|c| Contour {
                            points: c.points.iter().map(|&p| t.map(p)).collect(),
                            geometric_type: c.geometric_type.clone(),
                        })
                        .collect(),
                })
                .collect(),
        })
        .collect();

    // ---- Dose grids: resampled on their own geometry -------------------
    let mut doses = Vec::with_capacity(src.doses.len());
    for (di, d) in src.doses.iter().enumerate() {
        progress.set(format!("Resampling dose {}/{}", di + 1, src.doses.len()));
        let [dnx, dny, dnf] = d.dims;
        let mut ddata = vec![0.0f32; dnx * dny * dnf];
        let ddu = d.row_dir * d.spacing[0];
        let ddv = d.col_dir * d.spacing[1];
        let max_dose = ddata
            .par_chunks_mut(dnx * dny)
            .enumerate()
            .map(|(f, plane)| {
                let base = d.origin + d.normal * d.offsets[f];
                let mut hi = 0.0f32;
                for (j, row) in plane.chunks_exact_mut(dnx).enumerate() {
                    let mut x = base + ddv * j as f64;
                    for o in row.iter_mut() {
                        *o = d.sample(t.unmap(x)).unwrap_or(0.0);
                        hi = hi.max(*o);
                        x = x + ddu;
                    }
                }
                hi
            })
            .reduce(|| 0.0f32, f32::max);
        doses.push(DoseGrid {
            data: ddata,
            dims: d.dims,
            spacing: d.spacing,
            origin: d.origin,
            row_dir: d.row_dir,
            col_dir: d.col_dir,
            normal: d.normal,
            offsets: d.offsets.clone(),
            units: d.units.clone(),
            summation_type: d.summation_type.clone(),
            dose_type: d.dose_type.clone(),
            max_dose,
            frame_of_reference_uid: d.frame_of_reference_uid.clone(),
            sop_instance_uid: d.sop_instance_uid.clone(),
            series_instance_uid: d.series_instance_uid.clone(),
            study_uid: d.study_uid.clone(),
            referenced_plan_uid: d.referenced_plan_uid.clone(),
            label: format!("{} (sim)", d.label),
        });
    }

    // ---- Plans: isocenters mapped ---------------------------------------
    let plans = src
        .plans
        .iter()
        .map(|p| {
            let mut p = p.clone();
            p.label = format!("{} (sim)", p.label);
            for b in &mut p.beams {
                if let Some(iso) = b.isocenter {
                    b.isocenter = Some(t.map(iso));
                }
            }
            p
        })
        .collect();

    let mut meta = src.meta.clone();
    meta.study_description = format!(
        "{} [simulated: {}]",
        if meta.study_description.is_empty() {
            "Study"
        } else {
            &meta.study_description
        },
        params.describe()
    );

    progress.set("done");
    LoadedStudy {
        meta,
        series: vec![SeriesInfo {
            uid: format!(
                "sim.{}",
                src.series.first().map(|s| s.uid.as_str()).unwrap_or("0")
            ),
            modality: src
                .series
                .first()
                .map(|s| s.modality.clone())
                .unwrap_or_else(|| "CT".into()),
            description: format!("Simulated [{}]", params.describe()),
            patient_id: src.meta.patient_id.clone(),
            patient_name: src.meta.patient_name.clone(),
            study_uid: src
                .series
                .first()
                .map(|s| s.study_uid.clone())
                .unwrap_or_default(),
            study_date: src
                .series
                .first()
                .map(|s| s.study_date.clone())
                .unwrap_or_default(),
            study_description: "Simulated".into(),
            study_id: String::new(),
            series_number: None,
            temporal_id: None,
            suv_bw: None,
            rescale_type: src
                .series
                .first()
                .map(|s| s.rescale_type.clone())
                .unwrap_or_default(),
            frame_of_reference_uid: volume.frame_of_reference_uid.clone(),
            series_datetime: String::new(),
            files: Vec::new(),
            fourd_head: None,
            z_range: None,
        }],
        active_series: 0,
        volume: Arc::new(volume),
        structure_sets,
        // Segmentations are voxel masks on the *source* lattice; the
        // simulator only warps geometry it can express analytically, so the
        // generated study starts without them.
        seg_series: Vec::new(),
        doses,
        plans,
        // Planar images / registrations / records are carried over unchanged
        // (2D projections and metadata objects are not resampled).
        planar_images: src.planar_images.clone(),
        resp_traces: src.resp_traces.clone(),
        registrations: src.registrations.clone(),
        treat_records: src.treat_records.clone(),
        reports: src.reports.clone(),
        // A setup belongs to the CT it was found against, not to a copy.
        setups: Vec::new(),
        planar_structs: Vec::new(),
        planar_regs: Vec::new(),
        fourd_groups: Vec::new(),
        warnings: vec![format!(
            "Simulated workspace - ground truth: {}",
            params.describe()
        )],
        default_window: src.default_window,
    }
}
