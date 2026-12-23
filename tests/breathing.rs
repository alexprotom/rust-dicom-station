//! Breathing motion predicted from one CT, end to end without the real
//! weights: a phantom chest with five drawn lobes and a stand-in model that
//! moves them `lungs::STROKE` mm along the body per breath
//! (`tests/common/lungs.rs`), so where everything must end up is known.
//! What the real model is worth on a real patient is measured by
//! `examples/breathing_cli.rs --validate` (docs/breathing-motion.md).

mod common;

use std::path::Path;

use common::lungs::{self, STROKE};
use dicom_dictionary_std::tags;
use rust_dicom_station::breathing::{lobes_of_masks, run, Choices, LobeModel};
use rust_dicom_station::fourd::FourDGroup;
use rust_dicom_station::loader::{self, LoadedStudy};
use rust_dicom_station::nn::device::DevicePref;
use rust_dicom_station::progress::Progress;
use rust_dicom_station::segmentation::rasterize_roi;
use rust_dicom_station::volume::Volume;

const NAMES: [&str; 5] = ["Lung_LUL", "Lung_LLL", "Lung_RUL", "Lung_RML", "Lung_RLL"];

fn load(dir: &Path) -> LoadedStudy {
    loader::load_directory(dir, &Progress::default()).expect("the folder loads")
}

/// How far the lungs are from their place in the CT at a phase, mm along z.
fn way(phase: u32, source: f64) -> f64 {
    STROKE * (phase as f64 - source) / 100.0
}

/// The z of a structure's centroid on a series, mm.
fn z_of(study: &LoadedStudy, series: &str, name: &str) -> f64 {
    let set = study
        .structure_sets
        .iter()
        .find(|s| s.referenced_series_uid == series && s.rois.iter().any(|r| r.name == name))
        .unwrap_or_else(|| panic!("no {name} on {series}"));
    let roi = set.rois.iter().find(|r| r.name == name).unwrap();
    let grid = study.volume.grid();
    let mask = rasterize_roi(&grid, roi).expect("closed contours");
    let [nx, ny, _] = grid.dims;
    let (mut sum, mut n) = (0.0, 0.0);
    for (v, _) in mask.iter().enumerate().filter(|(_, &m)| m != 0) {
        sum += grid.voxel_to_patient(0.0, 0.0, (v / (nx * ny)) as f64).z;
        n += 1.0;
    }
    sum / n
}

fn volume_of(study: &LoadedStudy, uid: &str) -> Volume {
    let s = study.series.iter().find(|s| s.uid == uid).unwrap();
    loader::load_series_volume(s, &Progress::default())
        .unwrap()
        .0
}

/// The phases of a group: percent and series.
fn phases_of(g: &FourDGroup) -> Vec<(Option<f32>, &str)> {
    g.phase_members()
        .into_iter()
        .map(|i| (g.members[i].percent, g.members[i].series_uid.as_str()))
        .collect()
}

#[test]
fn one_ct_becomes_the_phases_of_a_breath() {
    let base = common::target_dir("breathing_study");
    let data = lungs::chest_folder(&base.join("chest"), NAMES);
    let models = base.join("models");
    lungs::toy_model(&models);
    let mut study = load(&data);
    let source = study.series[study.active_series].clone();
    let volume = study.volume.clone();

    // The lobes are the CT's own structures: nothing to download.
    assert_eq!(run::download_needed(LobeModel::Drawn, &models), 0);
    let given = run::drawn_lobes(&study, &source, &volume).unwrap();
    let req = run::Request {
        lobes: LobeModel::Drawn,
        given: Some(given),
        device: DevicePref::Cpu,
        phases: vec![0, 50, 70],
        structures: run::carries(&study, &source, &volume.grid(), None, &["target".into()])
            .unwrap(),
        // They are among the structures already: not filed twice.
        file_lobes: true,
        ..run::Request::new(40)
    };
    // Everything contoured on the CT is taken along; the target by name.
    let names: Vec<&str> = req.structures.iter().map(|c| c.name.as_str()).collect();
    for n in ["TARGET", "BODY", "CORD", "Lung_LUL", "Lung_RLL"] {
        assert!(names.contains(&n), "{n} is not in {names:?}");
    }
    assert_eq!(req.structures.iter().filter(|c| c.with_lungs).count(), 1);

    let out = base.join("derived");
    let o = run::predict(&volume, &source, &req, &models, &out, &Progress::default()).unwrap();

    // The model was made of the same lobes: it lies on them.
    assert!(o.fit.mean < 1.0, "{:?}", o.fit);
    assert!(o.cautions.is_empty(), "{:?}", o.cautions);
    assert_eq!(o.phases.len(), 3);
    for p in &o.phases {
        let want = way(p.percent, 70.0).abs();
        assert!((p.moved_max - want).abs() < 0.05, "{p:?} against {want}");
        assert!((p.moved_mean - want).abs() < 0.05, "{p:?} against {want}");
        // They are shifted, not squeezed.
        let lungs = o.phases[2].lungs_cm3;
        assert!((p.lungs_cm3 / lungs - 1.0).abs() < 0.03, "{p:?}, {lungs}");
    }

    // Three CT series of the source's study that say what they are.
    let phase = |k: usize| o.phases[k].series_uid.as_str();
    assert_eq!(o.study.series.len(), 3);
    for (k, percent) in [0u32, 50, 70].into_iter().enumerate() {
        let s = o.study.series.iter().find(|s| s.uid == phase(k)).unwrap();
        assert_eq!(s.modality, "CT");
        assert_eq!(s.study_uid, source.study_uid);
        assert_eq!(s.patient_id, source.patient_id);
        assert_eq!(s.series_number, Some(40 + k as i64));
        assert!(
            s.description
                .starts_with(&format!("Predicted breathing {percent}%")),
            "{}",
            s.description
        );
        assert!(s.files[0].starts_with(out.join(&source.study_uid)));
        let f = rust_dicom_station::dicomfile::open_header(&s.files[0]).unwrap();
        let text = |t| f.element(t).unwrap().to_str().unwrap().to_string();
        assert_eq!(text(tags::IMAGE_TYPE), "DERIVED\\SECONDARY");
        let d = text(tags::DERIVATION_DESCRIPTION);
        assert!(d.contains("not acquired"), "{d}");
        assert!(d.contains("not a measurement"), "{d}");
        assert_eq!(
            text(tags::FRAME_OF_REFERENCE_UID),
            volume.frame_of_reference_uid
        );
    }

    // The CT's own phase is the CT, to the voxel.
    let same = volume_of(&o.study, phase(2));
    assert_eq!(same.data, volume.data);
    // At 50 % the lungs are 4 mm, two slices, nearer the head: what is on a
    // slice inside a lobe was two slices below it in the CT.
    let there = volume_of(&o.study, phase(1));
    let shift = (way(50, 70.0) / volume.spacing[2]).round() as isize;
    assert_eq!(shift, 2);
    let up = if volume.normal.z > 0.0 { 1 } else { -1 };
    let centre = lungs::middle(&volume);
    let mut checked = 0;
    for (_, c, z) in lungs::LOBES {
        let at = volume.patient_to_voxel(
            centre + rust_dicom_station::geometry::Vec3::new(c[0], c[1], (z[0] + z[1]) / 2.0),
        );
        let [i, j, k] = at.map(|v| v.round() as isize);
        for (di, dj) in [(0, 0), (3, 0), (-3, 0), (0, 5), (0, -5)] {
            let (i, j) = ((i + di) as usize, (j + dj) as usize);
            let was = volume.index(i, j, (k - up * shift) as usize) as i32;
            let is = there.index(i, j, k as usize) as i32;
            assert!((was - is).abs() <= 2, "{i} {j} {k}: {is}, was {was}");
            checked += 1;
        }
    }
    assert_eq!(checked, 25);

    // One group of the three phases, in order, made by hand.
    assert_eq!(o.study.fourd_groups.len(), 1);
    let g = &o.study.fourd_groups[0];
    assert!(g.custom);
    assert_eq!(g.name, "Predicted breathing (3 phases)");
    assert_eq!(
        phases_of(g),
        [
            (Some(0.0), phase(0)),
            (Some(50.0), phase(1)),
            (Some(70.0), phase(2))
        ]
    );

    assert!(o.study.structure_sets.iter().all(|s| s.rois.len() == 8));

    // A set of structures per phase: the lobes and the target went along,
    // the cord did not.
    let notes = loader::merge_study(&mut study, o.study);
    assert!(notes.is_empty(), "{notes:?}");
    let base_z = |n: &str| z_of(&study, &source.uid, n);
    for (p, percent) in o.phases.iter().zip([0u32, 50, 70]) {
        for n in ["Lung_LUL", "Lung_RML", "TARGET"] {
            let moved = z_of(&study, &p.series_uid, n) - base_z(n);
            let want = way(percent, 70.0);
            assert!(
                (moved - want).abs() < 1.0,
                "{n} at {percent} %: {moved:.2} mm for {want:.2}"
            );
        }
        let cord = z_of(&study, &p.series_uid, "CORD") - base_z("CORD");
        assert!(cord.abs() < 0.5, "the cord moves {cord:.2} mm");
    }
    let mm = |n: &str| o.excursions.iter().find(|e| e.name == n).unwrap().mm;
    assert!((mm("Lung_LUL") - 14.0).abs() < 0.3, "{}", mm("Lung_LUL"));
    assert!((mm("TARGET") - 14.0).abs() < 0.3, "{}", mm("TARGET"));
    assert!(mm("CORD") < 0.5, "{}", mm("CORD"));

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn a_real_4dct_beside_it_keeps_its_own_phases() {
    let base = common::target_dir("breathing_fourd");
    let folder = common::fourd_folder(&base, [0.0, 6.0, 3.0]);
    let models = base.join("models");
    lungs::toy_model(&models);
    let mut study = load(&folder);
    assert_eq!(study.fourd_groups.len(), 1);
    let real: Vec<String> = study.fourd_groups[0]
        .members
        .iter()
        .map(|m| m.series_uid.clone())
        .collect();
    // What is drawn is drawn on its 0 % phase, and not taken for the others'.
    let at = |k: usize| {
        let d = common::PHASES[k];
        study.series.iter().find(|s| s.description == d).unwrap()
    };
    let grid = study.volume.grid();
    let names = |k: usize| run::carries(&study, at(k), &grid, None, &[]).unwrap().len();
    assert_eq!((names(0), names(1)), (3, 0));
    let e = run::carries(&study, at(1), &grid, Some(&["TARGET".into()]), &[])
        .err()
        .unwrap();
    assert!(e.to_string().contains("no structure 'TARGET'"), "{e:#}");
    // From its 50 % phase.
    let source = study
        .series
        .iter()
        .find(|s| s.description == common::PHASES[1])
        .unwrap()
        .clone();
    let (volume, _, _) = loader::load_series_volume(&source, &Progress::default()).unwrap();
    let lobes = lobes_of_masks(&volume, &lungs::lobe_masks(&volume)).unwrap();
    let req = run::Request {
        choices: Choices {
            source_phase: 50.0,
            slip: None,
            ..Choices::default()
        },
        phases: vec![0, 50, 90],
        ..run::Request::new(100)
    };
    let o = run::predict_from_lobes(
        &volume,
        &source,
        lobes,
        &req,
        &models,
        &folder.join("predicted"),
        &Progress::default(),
    )
    .unwrap();
    // The lobes were asked for as structures, by TotalSegmentator's names.
    assert!(o
        .study
        .structure_sets
        .iter()
        .all(|s| s.rois.len() == 5 && s.rois[0].name == "lung_upper_lobe_left"));
    assert!((o.phases[2].moved_max - way(90, 50.0).abs()).abs() < 0.05);
    let made: Vec<String> = o.phases.iter().map(|p| p.series_uid.clone()).collect();
    loader::merge_study(&mut study, o.study);

    // Beside each other in the workspace, and again from the files alone.
    for (what, study) in [("merged", study), ("reloaded", load(&folder))] {
        assert_eq!(study.series.len(), 6, "{what}");
        assert_eq!(study.fourd_groups.len(), 2, "{what}");
        for want in [&real, &made] {
            let g = study
                .fourd_groups
                .iter()
                .find(|g| g.members.iter().any(|m| m.series_uid == want[0]))
                .unwrap();
            let mut got: Vec<&String> = g.members.iter().map(|m| &m.series_uid).collect();
            let mut want: Vec<&String> = want.iter().collect();
            got.sort();
            want.sort();
            assert_eq!(got, want, "{what}: {}", g.name);
        }
    }
    let _ = std::fs::remove_dir_all(&base);
}

/// The lobes the reference's own segmenter would draw are found by its
/// class names, as TotalSegmentator's are.
#[test]
fn lobes_are_known_by_the_names_of_each_segmenter() {
    use rust_dicom_station::{lungmotion::LOBES, vista3d::CTMR_CLASSES};
    let vista = [
        "left lung upper lobe",
        "left lung lower lobe",
        "right lung upper lobe",
        "right lung middle lobe",
        "right lung lower lobe",
    ];
    assert!(vista.iter().all(|n| CTMR_CLASSES.contains(n)));
    let base = common::target_dir("breathing_names");
    let found = |k: usize, names: [&str; 5]| {
        let study = load(&lungs::chest_folder(&base.join(k.to_string()), names));
        let source = study.series[study.active_series].clone();
        run::drawn_lobes(&study, &source, &study.volume)
            .unwrap()
            .labels
    };
    let tg = found(0, NAMES);
    assert!((1..=5).all(|l| tg.contains(&l)));
    assert!(found(1, vista) == tg, "VISTA-3D's names");
    assert!(found(2, LOBES) == tg, "TotalSegmentator's names");
}

#[test]
fn what_cannot_be_predicted_from_is_refused_in_words() {
    let base = common::target_dir("breathing_refused");
    // The left lower lobe is missing.
    let mut names = NAMES;
    names[1] = "";
    let data = lungs::chest_folder(&base.join("chest"), names);
    let models = base.join("models");
    lungs::toy_model(&models);
    let study = load(&data);
    let source = study.series[study.active_series].clone();
    let volume = study.volume.clone();
    let grid = volume.grid();
    let text = |e: anyhow::Error| format!("{e:#}");

    let e = text(run::drawn_lobes(&study, &source, &volume).err().unwrap());
    assert!(
        e.contains("lung_lower_lobe_left (Lung_LLL)") && !e.contains("Lung_LUL"),
        "{e}"
    );
    let mut masks = lungs::lobe_masks(&volume);
    let whole = lobes_of_masks(&volume, &masks).unwrap();
    masks[1].fill(0);
    let short = lobes_of_masks(&volume, &masks).unwrap();
    let go = |lobes, req: &run::Request, progress: &Progress| {
        run::predict_from_lobes(
            &volume,
            &source,
            lobes,
            req,
            &models,
            &base.join("out"),
            progress,
        )
        .err()
        .map(text)
        .expect("refused")
    };
    let req = run::Request::new(1);
    let e = go(short, &req, &Progress::default());
    assert!(
        e.contains("all five lobes") && e.contains("lung_lower_lobe_left"),
        "{e}"
    );
    let odd = run::Request {
        phases: vec![0, 120],
        ..req.clone()
    };
    assert!(go(whole.clone(), &odd, &Progress::default()).contains("percentages"));
    let stopped = Progress::default();
    stopped.cancel();
    let e = go(whole, &req, &stopped);
    assert!(e.contains(rust_dicom_station::progress::CANCELLED), "{e}");
    assert!(!base.join("out").exists(), "nothing was written");

    // Names that are not there, a name that is, and none at all.
    let e = text(
        run::carries(&study, &source, &grid, Some(&["LIVER".into()]), &[])
            .err()
            .unwrap(),
    );
    assert!(e.contains("LIVER"), "{e}");
    let one = run::carries(&study, &source, &grid, Some(&["cord".into()]), &[]).unwrap();
    assert_eq!((one.len(), one[0].name.as_str()), (1, "CORD"));
    assert!(run::carries(&study, &source, &grid, Some(&[]), &[])
        .unwrap()
        .is_empty());

    // Only Hounsfield units.
    let mut mr = source.clone();
    mr.modality = "MR".into();
    assert!(run::accepts(&source).is_ok());
    assert!(text(run::accepts(&mr).err().unwrap()).contains("Hounsfield"));
    let _ = std::fs::remove_dir_all(&base);
}
