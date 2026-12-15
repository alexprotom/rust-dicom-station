//! Round-trip test for the study transform simulator and the DICOM export:
//! load synthetic study → apply known transform → verify in-memory result →
//! export as DICOM → reload with the normal loader → verify again.

mod common;

use rust_dicom_station::dicom_export;
use rust_dicom_station::gen_test_data::{self, GenParams};
use rust_dicom_station::geometry::Vec3;
use rust_dicom_station::loader;
use rust_dicom_station::progress::Progress;
use rust_dicom_station::simulate::{generate_transformed_study, SimParams, SimTransform};

/// Source study for this test, written by the built-in generator.
fn test_data_dir() -> std::path::PathBuf {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test_data_sim");
    let _ = std::fs::remove_dir_all(&dir);
    gen_test_data::generate(&dir, &GenParams::default(), &Progress::default())
        .expect("test data generation succeeds");
    dir
}

#[test]
fn simulate_and_export_roundtrip() {
    let dir = test_data_dir();
    let progress = Progress::default();
    let src = loader::load_directory(&dir, &progress).expect("source study loads");

    let params = SimParams {
        translation: [10.0, -6.0, 4.0],
        rotation_deg: [0.0, 0.0, 3.0],
        bump_amp: [0.0, 5.0, 0.0],
        bump_center: [0.0, 0.0, 0.0],
        bump_sigma: 30.0,
    };
    let center = src.volume.voxel_to_patient(
        (src.volume.dims[0] as f64 - 1.0) * 0.5,
        (src.volume.dims[1] as f64 - 1.0) * 0.5,
        (src.volume.dims[2] as f64 - 1.0) * 0.5,
    );
    let t = SimTransform::new(&params, center);

    // Transform inverse must round-trip.
    for p in [
        Vec3::ZERO,
        Vec3::new(30.0, -20.0, 15.0),
        Vec3::new(-50.0, 40.0, -25.0),
    ] {
        let rt = (t.unmap(t.map(p)) - p).length();
        assert!(rt < 1e-3, "sim transform inverse round-trip {rt}");
    }

    let sim = generate_transformed_study(&src, &params, &progress);

    // ---- In-memory checks ------------------------------------------------
    // The target center (HU 100 at patient origin in the source) must now be
    // at T(0): sample the simulated volume there.
    let target_new = t.map(Vec3::ZERO);
    let hu = sim
        .volume
        .sample_patient(target_new)
        .expect("inside volume");
    assert!((hu - 100.0).abs() < 2.0, "HU at mapped target center: {hu}");

    // Contours were mapped exactly.
    let ss_src = src.structure_sets.first().unwrap();
    let ss_sim = sim.structure_sets.first().unwrap();
    assert_eq!(ss_src.rois.len(), ss_sim.rois.len());
    let p_src = ss_src.rois[0].contours[0].points[0];
    let p_sim = ss_sim.rois[0].contours[0].points[0];
    assert!(
        (p_sim - t.map(p_src)).length() < 1e-9,
        "contour point mapping"
    );

    // Dose peak moved with the anatomy: D_new(T(0)) ≈ D_old(0) = 60 Gy.
    // (±2 Gy: the peak lands between 4 mm dose-grid points, and the value
    // passes through two trilinear interpolations.)
    let d_new = sim.doses[0].sample(target_new).expect("dose sample");
    assert!((d_new - 60.0).abs() < 2.0, "dose at mapped peak: {d_new}");

    // Isocenter mapped.
    let iso_src = src.plans[0].beams[0].isocenter.unwrap();
    let iso_sim = sim.plans[0].beams[0].isocenter.unwrap();
    assert!(
        (iso_sim - t.map(iso_src)).length() < 1e-9,
        "isocenter mapping"
    );

    // ---- Export → reload ---------------------------------------------------
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/sim_export_test");
    let _ = std::fs::remove_dir_all(&out);
    // Export with edited DICOM attributes, as the export dialog would hand
    // them over: two overridden values and one row switched off.
    let mut params = dicom_export::ExportParams::for_study(&sim);
    fn field<'a>(
        params: &'a mut dicom_export::ExportParams,
        name: &str,
    ) -> &'a mut dicom_export::ExportField {
        params
            .fields
            .iter_mut()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("export field {name} missing"))
    }
    field(&mut params, "PatientID").value = "ANON_EXPORT_1".into();
    field(&mut params, "PatientName").value = "Anon^Export".into();
    field(&mut params, "StudyDescription").enabled = false;
    let n = dicom_export::export_study(&sim, &out, &params, &progress).expect("export succeeds");
    assert!(
        n >= sim.volume.dims[2] + 3,
        "expected CT slices + RS + RD + RP, got {n}"
    );

    let re = loader::load_directory(&out, &progress).expect("exported study reloads");
    assert_eq!(re.volume.dims, sim.volume.dims, "reloaded dims");
    assert!((re.volume.spacing[2] - sim.volume.spacing[2]).abs() < 1e-3);

    // Same HU at the mapped target center after the DICOM round trip.
    let hu_re = re
        .volume
        .sample_patient(target_new)
        .expect("inside reloaded volume");
    assert!(
        (hu_re - 100.0).abs() < 2.0,
        "reloaded HU at mapped target: {hu_re}"
    );

    // Structures round-trip: same count, contour points within DS precision.
    let ss_re = re.structure_sets.first().expect("RTSTRUCT reloads");
    assert_eq!(ss_re.rois.len(), ss_sim.rois.len());
    let target_roi_sim = ss_sim.rois.iter().find(|r| r.name == "TARGET").unwrap();
    let target_roi_re = ss_re.rois.iter().find(|r| r.name == "TARGET").unwrap();
    assert_eq!(target_roi_re.contours.len(), target_roi_sim.contours.len());
    let a = target_roi_sim.contours[0].points[0];
    let b = target_roi_re.contours[0].points[0];
    assert!(
        (a - b).length() < 1e-3,
        "contour DS round-trip error {}",
        (a - b).length()
    );
    assert_eq!(target_roi_re.roi_type, "PTV");

    // Dose round-trip (16-bit quantization ⇒ ~1e-3 relative tolerance).
    assert_eq!(re.doses.len(), 1);
    let d_re = re.doses[0]
        .sample(target_new)
        .expect("reloaded dose sample");
    assert!(
        (d_re - d_new).abs() < 0.05,
        "dose round-trip {d_re} vs {d_new}"
    );

    // Plan round-trip.
    assert_eq!(re.plans.len(), 1);
    let plan = &re.plans[0];
    assert_eq!(plan.plan_kind, "Ion");
    assert_eq!(plan.beams.len(), 2);
    assert!((plan.target_prescription_dose.unwrap() - 60.0).abs() < 1e-6);
    let iso_re = plan.beams[0].isocenter.unwrap();
    assert!((iso_re - iso_sim).length() < 1e-3, "isocenter round-trip");

    // The edited tags landed in the files, and the disabled row was skipped.
    assert_eq!(re.meta.patient_id, "ANON_EXPORT_1", "PatientID override");
    assert_eq!(re.meta.patient_name, "Anon^Export", "PatientName override");
    assert!(
        re.meta.study_description.is_empty(),
        "disabled StudyDescription must not be written, got {:?}",
        re.meta.study_description
    );

    // Frame of reference preserved so the pair stays comparable.
    assert_eq!(
        re.volume.frame_of_reference_uid,
        sim.volume.frame_of_reference_uid
    );

    eprintln!("round-trip OK: {n} files, HU {hu_re:.1}, dose {d_re:.2} Gy at mapped target");
    let _ = std::fs::remove_dir_all(&out);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// Values finer than one unit: a proton CT in RSP
// ---------------------------------------------------------------------------

/// Every DICOM file of a folder, patched through `f`.
fn patch_all(dir: &std::path::Path, f: impl Fn(&mut dicom_object::DefaultDicomObject)) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x == "dcm") {
            let mut o = dicom_object::open_file(&p).expect("readable");
            f(&mut o);
            o.write_to_file(&p).expect("rewritten");
        }
    }
}

#[test]
fn a_proton_ct_in_rsp_reads_back_exactly_and_in_its_own_unit() {
    let vol = common::rsp_volume();
    let dir = common::derived_series(&common::target_dir("test_data_rsp"), &vol, "RSP");

    // What was written: the volume's own map and the source's unit.
    let first = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "dcm"))
        .unwrap();
    let o = dicom_object::open_file(&first).unwrap();
    let text = |t| o.element(t).unwrap().to_str().unwrap().trim().to_string();
    use dicom_dictionary_std::tags;
    assert_eq!(text(tags::RESCALE_SLOPE), "0.001");
    assert_eq!(text(tags::RESCALE_INTERCEPT), "0");
    assert_eq!(text(tags::RESCALE_TYPE), "RSP");

    // Read back: the stored integers as they were, the map with them -
    // not the RSP rounded to 0, 1 and 2.
    let st = loader::load_directory(&dir, &Progress::default()).expect("loads");
    let re = &st.volume;
    assert_eq!(re.rescale, vol.rescale);
    assert_eq!(re.dims, vol.dims);
    assert_eq!(re.data, vol.data, "every stored value kept");
    let v = re.value_at(4, 3, 2).unwrap();
    assert!((v - f64::from(vol.index(4, 3, 2)) * 0.001).abs() < 1e-12);
    let (lo, hi) = re.value_range();
    assert!(lo >= 0.0 && hi > 2.4 && hi < 2.475, "{lo} .. {hi}");
    let s = &st.series[st.active_series];
    assert_eq!((s.unit(), s.hounsfield()), ("RSP", false));
    assert_eq!(s.window_kind(), "CT RSP");
    assert_eq!(st.default_window, (1.0, 2.0), "the file's own window");
    assert_eq!(re.rescale.decimals(), 3);
    assert!((re.rescale.min_width() - 0.01).abs() < 1e-6);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_hounsfield_ct_or_an_mr_at_slope_one_half_stays_in_whole_units() {
    use dicom_core::{DataElement, PrimitiveValue, VR};
    use dicom_dictionary_std::tags;
    for (modality, rescale_type) in [("CT", Some("HU")), ("CT", None), ("MR", None)] {
        let vol = common::rsp_volume();
        let dir = common::derived_series(&common::target_dir("test_data_half"), &vol, "RSP");
        patch_all(&dir, |o| {
            o.put(DataElement::new(
                tags::MODALITY,
                VR::CS,
                PrimitiveValue::from(modality),
            ));
            o.put(DataElement::new(
                tags::RESCALE_SLOPE,
                VR::DS,
                PrimitiveValue::from("0.5"),
            ));
            o.put(DataElement::new(
                tags::RESCALE_INTERCEPT,
                VR::DS,
                PrimitiveValue::from("-1024"),
            ));
            if let Some(t) = rescale_type {
                o.put(DataElement::new(
                    tags::RESCALE_TYPE,
                    VR::LO,
                    PrimitiveValue::from(t),
                ));
            } else {
                o.remove_element(tags::RESCALE_TYPE);
            }
        });
        let st = loader::load_directory(&dir, &Progress::default()).expect("loads");
        let re = &st.volume;
        assert!(
            re.rescale.is_identity(),
            "{modality} {rescale_type:?}: whole units, as every reader of HU expects"
        );
        for (got, raw) in re.data.iter().zip(&vol.data) {
            assert_eq!(f64::from(*got), (f64::from(*raw) * 0.5 - 1024.0).round());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn an_unsigned_pet_past_32767_keeps_its_stored_values() {
    use dicom_core::{DataElement, PrimitiveValue, VR};
    use dicom_dictionary_std::tags;
    let vol = common::rsp_volume();
    let dir = common::derived_series(&common::target_dir("test_data_pet_u16"), &vol, "RSP");
    let n = vol.dims[0] * vol.dims[1];
    // Stored 30000 + 14 x the RSP integers: up to 64636, past i16.
    let words = |k: usize| -> Vec<u16> {
        vol.data[k * n..(k + 1) * n]
            .iter()
            .map(|&v| 30000 + 14 * v as u16)
            .collect()
    };
    for e in std::fs::read_dir(&dir).unwrap().flatten() {
        let p = e.path();
        if !p.extension().is_some_and(|x| x == "dcm") {
            continue;
        }
        let mut o = dicom_object::open_file(&p).unwrap();
        let z: f64 = o
            .element(tags::IMAGE_POSITION_PATIENT)
            .unwrap()
            .to_multi_float64()
            .unwrap()[2];
        let k = ((z - 10.0) / 2.5).round() as usize;
        o.put(DataElement::new(
            tags::MODALITY,
            VR::CS,
            PrimitiveValue::from("PT"),
        ));
        o.remove_element(tags::RESCALE_TYPE);
        o.put(DataElement::new(
            tags::RESCALE_SLOPE,
            VR::DS,
            PrimitiveValue::from("0.5"),
        ));
        o.put(DataElement::new(
            tags::RESCALE_INTERCEPT,
            VR::DS,
            PrimitiveValue::from("0"),
        ));
        o.put(DataElement::new(
            tags::PIXEL_REPRESENTATION,
            VR::US,
            PrimitiveValue::from(0u16),
        ));
        o.put(DataElement::new(
            tags::PIXEL_DATA,
            VR::OW,
            PrimitiveValue::U16(dicom_core::value::C::from_vec(words(k))),
        ));
        o.write_to_file(&p).unwrap();
    }
    let st = loader::load_directory(&dir, &Progress::default()).expect("loads");
    let re = &st.volume;
    assert_eq!(
        re.rescale,
        rust_dicom_station::volume::Rescale {
            slope: 0.5,
            intercept: 16384.0
        },
        "moved down by 32768 stored steps, the intercept up by as much"
    );
    for k in 0..vol.dims[2] {
        for (i, w) in words(k).iter().enumerate() {
            let got = re.rescale.value(f64::from(re.data[k * n + i]));
            assert_eq!(got, f64::from(*w) * 0.5, "slice {k} voxel {i}");
        }
    }
    let s = &st.series[st.active_series];
    assert_eq!((s.unit(), s.window_kind().as_str()), ("", "PT"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A proton CT's RSP against an x-ray CT's read through the HU to RSP table
/// (`rsp::difference`), written as a derived series of the proton CT: it
/// reads back in RSP, every voxel the difference to the stored thousandth,
/// its mean through the table's own numbers.
#[test]
fn an_rsp_difference_is_written_and_read_back_in_rsp() {
    use rust_dicom_station::rsp;
    use rust_dicom_station::sct::eval::Hlut;
    use rust_dicom_station::volume::Rescale;
    let pct = common::rsp_volume();
    // An x-ray CT of the same patient on the same grid: water, fat and bone.
    let mut ct = pct.clone();
    ct.rescale = Rescale::IDENTITY;
    ct.data = (0..pct.data.len())
        .map(|n| [0i16, -120, 1000][n % 3])
        .collect();
    ct.min_value = -120;
    ct.max_value = 1000;
    let h = Hlut::default();
    let d = rsp::difference(&pct, "RSP", &ct, "HU", None, &h).expect("two CTs");
    assert_eq!(d.covered, pct.data.len());
    let mut sum = 0.0;
    let triples = pct.data.iter().zip(&ct.data).zip(&d.volume.data);
    for (n, ((&p, &c), &stored)) in triples.enumerate() {
        let want = f64::from(p) * 0.001 - h.rsp(f64::from(c));
        sum += want;
        let got = d.volume.rescale.value(f64::from(stored));
        assert!(
            (got - want).abs() <= 0.0005 + 1e-12,
            "voxel {n}: {got} for {want}"
        );
    }
    assert!((d.mean - sum / pct.data.len() as f64).abs() < 1e-9);

    let dir = common::derived_series(&common::target_dir("test_data_rsp_diff"), &d.volume, "RSP");
    let st = loader::load_directory(&dir, &Progress::default()).expect("loads");
    let s = &st.series[st.active_series];
    assert_eq!(s.unit(), "RSP");
    assert_eq!(st.volume.rescale, d.volume.rescale);
    assert_eq!(st.volume.data, d.volume.data, "every stored value kept");
    let (lo, hi) = st.volume.value_range();
    assert!(lo < -1.0 && hi > 1.0, "{lo} .. {hi}");
    let _ = std::fs::remove_dir_all(&dir);
}
