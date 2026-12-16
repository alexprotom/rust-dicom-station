//! Segmentation tool tests: brush geometry, undo, region growing, slice
//! overlay display conventions, RTSTRUCT conversion and surface meshing.

use rust_dicom_station::geometry::Vec3;
use rust_dicom_station::mesh3d::{self, GridGeom};
use rust_dicom_station::segmentation::{self, GrowState, Segmentation};
use rust_dicom_station::volume::{ViewPlane, Volume};

/// A synthetic volume with anisotropic spacing (1 x 1 x 2 mm) - the brush
/// and meshing math must honor per-axis spacing.
fn test_volume(dims: [usize; 3], fill: i16) -> Volume {
    Volume {
        rescale: rust_dicom_station::volume::Rescale::IDENTITY,
        data: vec![fill; dims[0] * dims[1] * dims[2]],
        dims,
        spacing: [1.0, 1.0, 2.0],
        origin: Vec3::new(0.0, 0.0, 0.0),
        row_dir: Vec3::new(1.0, 0.0, 0.0),
        col_dir: Vec3::new(0.0, 1.0, 0.0),
        normal: Vec3::new(0.0, 0.0, 1.0),
        frame_of_reference_uid: "1.2.3".into(),
        min_value: fill.min(0),
        max_value: fill.max(1000),
    }
}

#[test]
fn brush_paints_a_spacing_aware_sphere_and_undo_restores() {
    let vol = test_volume([40, 40, 24], 0);
    let mut seg = Segmentation::new("s".into(), [255, 0, 0], vol.dims);
    let c = [20.0, 20.0, 12.0];
    seg.paint_capsule(&vol, c, c, 5.0, false, None);
    // Ellipsoid of voxel radii (5, 5, 2.5): (4/3)π·5·5·2.5 ≈ 262 voxels.
    assert!(
        (180..350).contains(&seg.count),
        "unexpected sphere voxel count {}",
        seg.count
    );
    // Every set voxel lies within the radius (in mm).
    let [nx, ny, _] = vol.dims;
    for (idx, &m) in seg.mask.iter().enumerate() {
        if m == 0 {
            continue;
        }
        let k = idx / (nx * ny);
        let j = (idx % (nx * ny)) / nx;
        let i = idx % nx;
        let d = [
            (i as f64 - c[0]) * vol.spacing[0],
            (j as f64 - c[1]) * vol.spacing[1],
            (k as f64 - c[2]) * vol.spacing[2],
        ];
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        assert!(r <= 5.0 + 1e-9, "voxel at {r:.2} mm outside the brush");
    }
    seg.end_stroke();
    assert!(seg.can_undo());
    assert!(seg.undo_last());
    assert_eq!(seg.count, 0);
    assert!(seg.mask.iter().all(|&m| m == 0));
}

#[test]
fn brush_2d_stays_on_its_slice_and_erase_subtracts() {
    let vol = test_volume([40, 40, 24], 0);
    let mut seg = Segmentation::new("s".into(), [255, 0, 0], vol.dims);
    let c = [20.0, 20.0, 10.0];
    seg.paint_capsule(&vol, c, c, 6.0, false, Some((ViewPlane::Axial, 10)));
    assert!(seg.count > 0);
    let [nx, ny, _] = vol.dims;
    for (idx, &m) in seg.mask.iter().enumerate() {
        if m != 0 {
            assert_eq!(idx / (nx * ny), 10, "2D brush left its slice");
        }
    }
    seg.end_stroke();
    let painted = seg.count;
    seg.paint_capsule(&vol, c, c, 3.0, true, Some((ViewPlane::Axial, 10)));
    seg.end_stroke();
    assert!(seg.count < painted, "erasing did not remove voxels");
}

#[test]
fn geodesic_grow_suggests_the_organ_and_respects_its_boundary() {
    let mut vol = test_volume([30, 30, 20], 0);
    // A 5×5×5 "organ" of 1000 HU in a 0 HU background.
    for k in 5..10 {
        for j in 5..10 {
            for i in 5..10 {
                vol.data[k * 30 * 30 + j * 30 + i] = 1000;
            }
        }
    }
    let mut grow = GrowState::default();
    grow.seed(&vol, [7, 7, 7]);
    // At the default reach the whole organ - and only the organ - is
    // suggested: the intensity jump at its boundary is a geodesic barrier.
    assert_eq!(grow.voxels.len(), 125);
    assert!(!grow.capped);
    // Dragging down shrinks the selection to an inner subset…
    grow.set_level(&vol, 0.15);
    assert!(!grow.voxels.is_empty() && grow.voxels.len() < 125);
    // …dragging back up re-extends it instantly (incremental front)…
    grow.set_level(&vol, 1.0);
    assert_eq!(grow.voxels.len(), 125);
    // …and even a 20× reach does not cross the strong boundary.
    grow.set_level(&vol, 20.0);
    assert_eq!(grow.voxels.len(), 125);
    grow.release();
    assert!(grow.voxels.is_empty());
}

#[test]
fn slicewise_hole_filling_closes_enclosed_gaps() {
    let dims = [10, 10, 3];
    let (nx, ny) = (dims[0], dims[1]);
    let sl = nx * ny;
    // A square ring on slice k=1: border of 3..=6 × 3..=6, hollow inside.
    let mut voxels: Vec<u32> = Vec::new();
    for j in 3..=6 {
        for i in 3..=6 {
            if i == 3 || i == 6 || j == 3 || j == 6 {
                voxels.push((sl + j * nx + i) as u32);
            }
        }
    }
    assert_eq!(voxels.len(), 12);
    segmentation::fill_holes_slicewise(&mut voxels, dims);
    // The 2×2 enclosed hole is filled; the outer background is not.
    assert_eq!(voxels.len(), 16);
    for j in 4..=5 {
        for i in 4..=5 {
            assert!(voxels.contains(&((sl + j * nx + i) as u32)));
        }
    }
}

#[test]
fn overlay_matches_extract_slice_conventions() {
    let dims = [7, 6, 5];
    let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
    let mut mask = vec![0u8; nx * ny * nz];
    let (i, j, k) = (3usize, 4usize, 2usize);
    mask[k * nx * ny + j * nx + i] = 1;
    let clear = egui::Color32::TRANSPARENT;
    let hit = |out: &[egui::Color32]| {
        out.iter()
            .enumerate()
            .filter(|(_, c)| **c != clear)
            .map(|(p, _)| p)
            .collect::<Vec<_>>()
    };

    let mut out = vec![clear; nx * ny];
    segmentation::overlay_slice(&mask, dims, ViewPlane::Axial, k, [255, 0, 0], 90, &mut out);
    assert_eq!(hit(&out), vec![j * nx + i]);

    // Sagittal: horizontal = j, vertical = k flipped (row = nz-1-k).
    let mut out = vec![clear; ny * nz];
    segmentation::overlay_slice(
        &mask,
        dims,
        ViewPlane::Sagittal,
        i,
        [255, 0, 0],
        90,
        &mut out,
    );
    assert_eq!(hit(&out), vec![(nz - 1 - k) * ny + j]);

    // Coronal: horizontal = i, vertical = k flipped.
    let mut out = vec![clear; nx * nz];
    segmentation::overlay_slice(
        &mask,
        dims,
        ViewPlane::Coronal,
        j,
        [255, 0, 0],
        90,
        &mut out,
    );
    assert_eq!(hit(&out), vec![(nz - 1 - k) * nx + i]);
}

#[test]
fn mask_converts_to_closed_rtstruct_contours() {
    let vol = test_volume([40, 40, 24], 0);
    let mut seg = Segmentation::new("disk".into(), [0, 255, 0], vol.dims);
    let c = [20.0, 20.0, 5.0];
    seg.paint_capsule(&vol, c, c, 5.0, false, Some((ViewPlane::Axial, 5)));
    let roi = segmentation::mask_to_roi(&seg, &vol.grid(), 7);
    assert_eq!(roi.number, 7);
    assert_eq!(roi.contours.len(), 1, "one disk → one closed contour");
    let contour = &roi.contours[0];
    assert_eq!(contour.geometric_type, "CLOSED_PLANAR");
    assert!(contour.points.len() >= 8);
    for p in &contour.points {
        // On the slice plane (k=5, 2 mm spacing → z = 10 mm)…
        assert!((p.z - 10.0).abs() < 1e-6);
        // …and on the rim of the 5 mm disk (within half a voxel).
        let r = ((p.x - 20.0).powi(2) + (p.y - 20.0).powi(2)).sqrt();
        assert!((4.0..=6.0).contains(&r), "contour point at radius {r:.2}");
    }
}

#[test]
fn mask_meshes_into_a_sphere_surface() {
    let vol = test_volume([40, 40, 24], 0);
    let mut seg = Segmentation::new("ball".into(), [0, 0, 255], vol.dims);
    let c = [20.0, 20.0, 12.0];
    seg.paint_capsule(&vol, c, c, 6.0, false, None);
    let (grid, gdims, lo, stride) = seg.mesh_grid().expect("non-empty mask meshes");
    assert_eq!(stride, 1, "small mask should mesh at native resolution");
    let (verts, normals, tris) =
        mesh3d::mesh_from_mask(&grid, gdims, lo, stride, &GridGeom::of(&vol))
            .expect("sphere produces a surface");
    assert!(!verts.is_empty() && !tris.is_empty());
    assert_eq!(verts.len(), normals.len());
    // Vertices sit near the 6 mm sphere around the patient-space center
    // (voxel (20, 20, 12) → (20, 20, 24) mm), within a cell of the surface.
    for v in &verts {
        let r = ((v[0] - 20.0).powi(2) + (v[1] - 20.0).powi(2) + (v[2] - 24.0).powi(2)).sqrt();
        assert!((3.0..=9.0).contains(&r), "vertex at {r:.2} mm from center");
    }
    for n in &normals {
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((l - 1.0).abs() < 1e-3, "normal not unit length: {l}");
    }
    // Triangle indices are in range.
    for t in &tris {
        assert!(t.iter().all(|&i| (i as usize) < verts.len()));
    }
    // Every triangle is wound counter-clockwise seen from outside: its
    // normal points away from the centre (the grid is not mirrored).
    let inward = tris
        .iter()
        .filter(|t| {
            let [a, b, c] = t.map(|i| verts[i as usize]);
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [
                u[1] * w[2] - u[2] * w[1],
                u[2] * w[0] - u[0] * w[2],
                u[0] * w[1] - u[1] * w[0],
            ];
            let d = [a[0] - 20.0, a[1] - 20.0, a[2] - 24.0];
            n[0] * d[0] + n[1] * d[1] + n[2] * d[2] <= 0.0
        })
        .count();
    assert_eq!(
        inward,
        0,
        "{inward} of {} triangles face inward",
        tris.len()
    );
}

#[test]
fn a_label_map_splits_into_per_class_segmentations_in_one_pass() {
    // A 5 x 4 x 3 label map with three classes scattered through it.
    let dims = [5, 4, 3];
    let mut labels = vec![0u8; 60];
    labels[0] = 7; // (0,0,0)
    labels[3 * 5 + 4] = 7; // (4,3,0)
    labels[20 + 2 * 5 + 1] = 2; // (1,2,1)
    labels[40 + 5 + 2] = 2; // (2,1,2)
    labels[40 + 3 * 5 + 3] = 9; // (3,3,2)
    let classes = vec![
        (7u8, "seven".to_string(), [1u8, 2, 3]),
        (2, "two".to_string(), [4, 5, 6]),
        (9, "nine".to_string(), [7, 8, 9]),
        (5, "absent".to_string(), [0, 0, 0]),
    ];
    let many = Segmentation::from_label_map_many(dims, &labels, &classes);
    assert_eq!(many.len(), 4);
    for (seg, (label, name, color)) in many.iter().zip(&classes) {
        let one = Segmentation::from_label_map(name.clone(), *color, dims, &labels, *label);
        assert_eq!(seg.name, one.name);
        assert_eq!(seg.color, one.color);
        assert_eq!(seg.mask, one.mask, "{name}");
        assert_eq!(seg.count, one.count, "{name}");
        assert_eq!(seg.bbox, one.bbox, "{name}");
    }
    assert_eq!(many[0].count, 2);
    assert_eq!(many[0].bbox, Some(([0, 0, 0], [4, 3, 0])));
    assert_eq!(many[1].bbox, Some(([1, 1, 1], [2, 2, 2])));
    assert_eq!(many[2].bbox, Some(([3, 3, 2], [3, 3, 2])));
    assert_eq!(many[3].count, 0);
    assert_eq!(many[3].bbox, None);
}

#[test]
fn replacing_the_whole_mask_keeps_the_count_the_box_and_one_undo_step() {
    // What the Structure editor's segmentation section does: a margin, a
    // tidy pass, an emptying - each one a new mask handed over whole. The
    // bookkeeping painting maintains voxel by voxel has to be redone, or
    // the volume readout and the 3D surface describe the mask before it.
    let vol = test_volume([20, 20, 10], 0);
    let mut seg = Segmentation::new("s".into(), [0, 255, 0], vol.dims);
    let c = [10.0, 10.0, 5.0];
    seg.paint_capsule(&vol, c, c, 3.0, false, None);
    seg.end_stroke();
    let painted = seg.count;
    let painted_mask = seg.mask.clone();
    let gen_before = seg.gen;
    assert!(painted > 0, "the brush put something there");

    // A bigger mask: everything set.
    let n = vol.dims[0] * vol.dims[1] * vol.dims[2];
    seg.replace_mask(vec![1u8; n]);
    assert_eq!(
        seg.count, n,
        "the count is the new mask's, not the old one's"
    );
    assert_eq!(
        seg.bbox,
        Some(([0, 0, 0], [19, 19, 9])),
        "the box is the new mask's"
    );
    assert!(seg.gen > gen_before, "the overlays and meshes rebuild");
    assert!(
        (seg.volume_cm3(vol.spacing) - n as f64 * 0.002).abs() < 1e-9,
        "the volume follows the count: {} cm³",
        seg.volume_cm3(vol.spacing)
    );

    // And it is one undo step, so the operation can be taken back.
    assert!(seg.undo_last(), "the replacement is undoable");
    assert_eq!(seg.count, painted, "undo restores the painted count");
    assert_eq!(seg.mask, painted_mask, "undo restores the painted mask");

    // Replacing a mask with itself is not an edit at all: nothing is
    // recorded, so the step below it is still the brush stroke.
    let gen_now = seg.gen;
    seg.replace_mask(painted_mask.clone());
    assert_eq!(seg.gen, gen_now, "nothing differs, so nothing is recorded");
    assert!(seg.undo_last(), "the stroke underneath is still there");
    assert_eq!(seg.count, 0, "and taking it back leaves nothing painted");

    // Emptying a mask: the count goes to zero and the box with it.
    seg.paint_capsule(&vol, c, c, 3.0, false, None);
    seg.end_stroke();
    assert!(seg.count > 0 && seg.bbox.is_some(), "painted again");
    seg.replace_mask(vec![0u8; n]);
    assert_eq!(seg.count, 0, "an emptied mask holds nothing");
    assert_eq!(seg.bbox, None, "and has no extent");
}

#[test]
fn a_generation_names_one_state_of_one_mask() {
    // The 3D window keeps a mesh per segment by generation and re-meshes
    // only the segments whose generation it has not seen. So two
    // segmentations may share a generation only while they hold the same
    // mask: a copy does until either is edited, and a copy edited once
    // must not look like its source edited once.
    let vol = test_volume([20, 20, 10], 0);
    let a = Segmentation::new("a".into(), [0, 255, 0], vol.dims);
    let b = Segmentation::new("b".into(), [0, 255, 0], vol.dims);
    assert_ne!(a.gen, b.gen, "two new segmentations");

    let mut a2 = a.clone();
    let mut b2 = a.clone();
    assert_eq!(a2.gen, a.gen, "a copy is the same mask until edited");
    a2.paint_capsule(&vol, [5.0, 5.0, 5.0], [5.0, 5.0, 5.0], 2.0, false, None);
    b2.paint_capsule(&vol, [14.0, 14.0, 5.0], [14.0, 14.0, 5.0], 2.0, false, None);
    assert_ne!(a2.mask, b2.mask);
    assert_ne!(a2.gen, b2.gen, "copies edited apart are told apart");
    assert_ne!(a2.gen, a.gen);
    assert_ne!(b2.gen, a.gen);
}

/// Signed volume (mm³) of the binary STL at `path`, and its vertices.
fn stl_volume(path: &std::path::Path) -> (f64, Vec<[f64; 3]>) {
    let b = std::fs::read(path).unwrap();
    assert_eq!(&b[..9], b"SPACE=LPS", "the file says it is in LPS");
    let n = u32::from_le_bytes(b[80..84].try_into().unwrap()) as usize;
    assert_eq!(b.len(), 84 + 50 * n);
    let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as f64;
    let mut six = 0.0;
    let mut verts = Vec::new();
    for t in 0..n {
        let o = 84 + 50 * t + 12;
        let p: Vec<[f64; 3]> = (0..3)
            .map(|k| [f(o + 12 * k), f(o + 12 * k + 4), f(o + 12 * k + 8)])
            .collect();
        let (a, b, c) = (p[0], p[1], p[2]);
        six += a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        verts.extend(p);
    }
    (six / 6.0, verts)
}

/// Structures and segments leave as surfaces in patient millimetres: a
/// painted ball written as STL encloses what its voxels cover (less what
/// three smoothing passes take off a 12 mm ball), centred where it was
/// painted (voxel (24, 24, 12) at 1 x 1 x 2 mm: (24, 24, 24) mm), turned
/// outward; the same mask traced into an RT structure gives the same
/// surface; OBJ and USD carry it too.
#[test]
fn surfaces_leave_as_stl_obj_and_usd_in_patient_millimetres() {
    use rust_dicom_station::rtstruct::StructureSet;
    use rust_dicom_station::surface_export::{self, Format};
    let vol = test_volume([48, 48, 24], 0);
    let mut seg = Segmentation::new("ball".into(), [0, 200, 0], vol.dims);
    let c = [24.0, 24.0, 12.0];
    seg.paint_capsule(&vol, c, c, 12.0, false, None);
    let voxels_mm3 = seg.volume_cm3(vol.spacing) * 1000.0;
    let dir = std::env::temp_dir().join(format!("rds-surfaces-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let from_seg = surface_export::of_segments(&[&seg], &vol);
    assert_eq!(from_seg.len(), 1);
    let files = surface_export::write(Format::Stl, &from_seg, &dir.join("seg")).unwrap();
    let (mm3, verts) = stl_volume(&files[0]);
    assert!(
        (0.85..1.02).contains(&(mm3 / voxels_mm3)),
        "the surface encloses {mm3:.0} mm³, the voxels {voxels_mm3:.0}"
    );
    let n = verts.len() as f64;
    let centre: Vec<f64> = (0..3)
        .map(|a| verts.iter().map(|v| v[a]).sum::<f64>() / n)
        .collect();
    for (a, want) in [24.0, 24.0, 24.0].iter().enumerate() {
        assert!((centre[a] - want).abs() < 0.5, "centred at {centre:?}");
    }

    // Traced into contours and meshed from them: the same ball.
    let mut roi = segmentation::mask_to_roi(&seg, &vol.grid(), 1);
    roi.name = "BALL".into();
    let ss = StructureSet {
        label: "test".into(),
        frame_of_reference_uid: "1.2.3".into(),
        sop_instance_uid: String::new(),
        series_instance_uid: String::new(),
        study_uid: String::new(),
        referenced_series_uid: String::new(),
        file_name: String::new(),
        locked: false,
        rois: vec![roi],
    };
    let from_roi = surface_export::of_structures(&ss, &|_, _| true);
    assert_eq!(from_roi.len(), 1);
    let files = surface_export::write(Format::Stl, &from_roi, &dir.join("roi")).unwrap();
    assert!(files[0].ends_with("BALL.stl"));
    let (roi_mm3, _) = stl_volume(&files[0]);
    assert!(
        (0.85..1.15).contains(&(roi_mm3 / voxels_mm3)),
        "from contours {roi_mm3:.0} mm³, the voxels {voxels_mm3:.0}"
    );

    let both: Vec<_> = from_seg.into_iter().chain(from_roi).collect();
    let obj = surface_export::write(Format::Obj, &both, &dir.join("scene")).unwrap();
    let text = std::fs::read_to_string(&obj[0]).unwrap();
    assert!(text.contains("o ball") && text.contains("o BALL_2") || text.contains("o BALL"));
    let usd = surface_export::write(Format::Usd, &both, &dir.join("scene")).unwrap();
    let text = std::fs::read_to_string(&usd[0]).unwrap();
    assert!(text.contains("def Mesh \"ball\"") && text.contains("string dicomName = \"BALL\""));
    let _ = std::fs::remove_dir_all(&dir);
}
