//! The tools do what they say, end to end on the phantom: the sequence of
//! the `heart_target_propagation` prompt, minus the network-bound organ
//! segmentation, run through `Core` exactly as the protocol layer runs it.
//!
//! The phantom's target moves 0 / 6 / 3 mm between the phases of the 4D
//! group, so `analyse_motion` has numbers to be right about; the rest of the
//! chain (register, propagate, propagate_to_group, compare, DVH, export,
//! re-open) is checked for consistency of handles and volumes.

mod common;

use std::path::Path;

use rust_dicom_station::mcp::config::PhiPolicy;
use rust_dicom_station::mcp::{tool_specs, Config, Core};
use rust_dicom_station::progress::Progress;
use serde_json::{json, Value};

fn call(core: &mut Core, tool: &str, args: Value) -> Value {
    match core.call_public(tool, args, &Progress::default()) {
        Ok(v) => v,
        Err(e) => panic!("{tool} failed: {}", e.as_str()),
    }
}

fn fail(core: &mut Core, tool: &str, args: Value) -> String {
    match core.call_public(tool, args, &Progress::default()) {
        Ok(v) => panic!("{tool} should have failed, got {v}"),
        Err(e) => e.into_string(),
    }
}

fn core_for(dir: &Path) -> Core {
    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    Core::new(Config {
        roots: vec![dir.to_path_buf()],
        output_dir: Some(out),
        // The phantom carries a name; redact it so the run can proceed.
        phi_policy: PhiPolicy::Redact,
        device: "cpu".into(),
        audit_log: false,
        ..Config::default()
    })
}

#[test]
fn every_tool_has_a_schema_and_a_description() {
    let specs = tool_specs();
    assert!(specs.len() >= 20);
    for s in &specs {
        assert!(s.schema.is_object(), "{}: schema is an object", s.name);
        assert!(s.description.len() > 40, "{}: describes itself", s.name);
        assert!(
            s.name
                .chars()
                .all(|c| c.is_ascii_lowercase() || c == '_' || c.is_ascii_digit()),
            "{}: snake_case",
            s.name
        );
    }
    let names: Vec<&str> = specs.iter().map(|s| s.name).collect();
    for must in [
        "open_dataset",
        "segment_organs",
        "register",
        "register_structures",
        "propagate",
        "propagate_to_group",
        "analyse_motion",
        "compute_dvh",
        "export",
        "export_surfaces",
        "anonymize",
        "list_workflows",
        "run_workflow",
        "synthesize_ct",
        "evaluate_sct",
        "predict_breathing",
        "estimate_body",
        "model_classes",
        "estimate_modality",
    ] {
        assert!(names.contains(&must), "{must} is a tool");
    }
}

#[test]
fn the_configuration_rules_are_enforced() {
    let dir = common::target_dir("test_mcp_tools_cfg");
    let folder = common::fourd_folder(&dir, [0.0, 6.0, 3.0]);
    // No roots at all.
    let mut none = Core::new(Config {
        device: "cpu".into(),
        audit_log: false,
        ..Config::default()
    });
    let e = fail(&mut none, "open_dataset", json!({"path": folder}));
    assert!(e.contains("no roots"), "{e}");
    // A root that does not contain the folder.
    let elsewhere = dir.join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    let mut other = Core::new(Config {
        roots: vec![elsewhere],
        device: "cpu".into(),
        audit_log: false,
        ..Config::default()
    });
    let e = fail(&mut other, "open_dataset", json!({"path": folder}));
    assert!(e.contains("outside"), "{e}");
    // Too many datasets. An empty model folder of its own, so the refused
    // download below does not depend on what this machine has downloaded.
    let no_models = dir.join("no-models");
    std::fs::create_dir_all(&no_models).unwrap();
    let mut one = Core::new(Config {
        roots: vec![dir.clone()],
        max_open_datasets: 1,
        phi_policy: PhiPolicy::Redact,
        device: "cpu".into(),
        audit_log: false,
        models_dir: Some(no_models),
        ..Config::default()
    });
    call(&mut one, "open_dataset", json!({"path": folder}));
    let e = fail(&mut one, "open_dataset", json!({"path": folder}));
    assert!(e.contains("maximum"), "{e}");
    // No output folder: nothing can be written.
    let e = fail(&mut one, "export", json!({"dataset": "ds1"}));
    assert!(e.contains("output_dir"), "{e}");
    // Unknown arguments are refused rather than ignored.
    let e = fail(
        &mut one,
        "describe_dataset",
        json!({"dataset": "ds1", "verbose": true}),
    );
    assert!(e.contains("arguments"), "{e}");
    // Model downloads are off: segment_organs says so instead of fetching.
    let e = fail(
        &mut one,
        "segment_organs",
        json!({"dataset": "ds1", "variant": "fast"}),
    );
    assert!(
        e.contains("allow_model_download") || e.contains("weights"),
        "{e}"
    );
    // So does estimate_body, for FennecLens's six models and its package.
    let e = fail(&mut one, "estimate_body", json!({"dataset": "ds1"}));
    assert!(
        e.contains("FennecLens") && e.contains("allow_model_download"),
        "{e}"
    );
    // And estimate_modality, for TotalSegmentator's classifiers.
    let e = fail(&mut one, "estimate_modality", json!({"dataset": "ds1"}));
    assert!(
        e.contains("modality") && e.contains("allow_model_download"),
        "{e}"
    );
    // A misspelt ROI subset is named, with the class meant, before anything
    // is downloaded; a ROI subset on a model that takes none is refused.
    let e = fail(
        &mut one,
        "segment_organs",
        json!({"dataset": "ds1", "model": "total", "roi_subset": ["livr", "Kidney_L"]}),
    );
    assert!(e.contains("did you mean 'liver'"), "{e}");
    let e = fail(
        &mut one,
        "segment_organs",
        json!({"dataset": "ds1", "model": "lung_vessels", "roi_subset": ["liver"]}),
    );
    assert!(e.contains("roi_subset"), "{e}");
    // A valid one reaches the download check, which counts the parts it
    // needs and the crop model.
    let e = fail(
        &mut one,
        "segment_organs",
        json!({"dataset": "ds1", "model": "total", "roi_subset": ["liver"], "statistics": true,
               "stats_normalized": true}),
    );
    assert!(e.contains("allow_model_download"), "{e}");
    // The class tables need nothing on disk.
    let v = call(
        &mut one,
        "model_classes",
        json!({"models": ["total"], "structures": ["Kidney_L", "skin"]}),
    );
    let classes = v["models"][0]["classes"].as_array().unwrap();
    assert_eq!(classes.len(), 117);
    assert_eq!(classes[4]["name"], "liver");
    assert_eq!(classes[4]["part"], "organs");
    assert_eq!(v["models"][0]["takes_roi_subset"], true);
    let kidney = v["structures"][0]["models"].as_array().unwrap();
    assert!(kidney
        .iter()
        .any(|m| m["model"] == "total_fast" && m["class"] == "kidney_left"));
    let skin = v["structures"][1]["models"].as_array().unwrap();
    assert!(skin.iter().any(|m| m["model"] == "body" && m["label"] == 4));
    assert!(fail(&mut one, "model_classes", json!({})).contains("name models"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_heart_sequence_runs_on_the_phantom() {
    let dir = common::target_dir("test_mcp_tools_heart");
    let folder = common::fourd_folder(&dir, [0.0, 6.0, 3.0]);
    let mut core = core_for(&dir);
    let c = &mut core;

    // 1. Open. The same folder plays the planning CT (ds1) and the 4DCT
    // (ds2), the way a planning CT and its 4D acquisition arrive together.
    let d1 = call(c, "open_dataset", json!({"path": folder}));
    assert_eq!(d1["dataset"], "ds1");
    assert_eq!(d1["doses"].as_array().unwrap().len(), 1);
    assert_eq!(d1["plans"].as_array().unwrap().len(), 1);
    let groups = call(c, "list_4d_groups", json!({"dataset": "ds1"}));
    assert_eq!(groups["groups"][0]["members"].as_array().unwrap().len(), 3);
    let d2 = call(c, "open_dataset", json!({"path": folder}));
    assert_eq!(d2["dataset"], "ds2");

    // The posture model between the two (the same scan twice: the path is
    // the identity, every structure lands on itself), its files written and
    // the image at the end exported; every column asked for.
    let pm = call(
        c,
        "build_posture_model",
        json!({"datasets": ["ds1", "ds2"], "anchor": "BODY", "lattice_mm": 12.0,
               "analysis_mm": 4.0, "write": true, "export_t": 1.0, "detail": "full"}),
    );
    assert!(pm["verdict"]["level"].is_string(), "{pm}");
    assert!(pm["frame"]["images"].as_u64().unwrap() > 0, "{pm}");
    let target = pm["structures"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["structure"] == "TARGET")
        .unwrap_or_else(|| panic!("{pm}"));
    assert!(
        target["model_check"]["dice"].as_f64().unwrap() > 0.9,
        "{pm}"
    );
    assert_eq!(pm["model"]["mode"], "diffeomorphic");
    assert_eq!(pm["bodies"][0]["body"], "BODY");
    assert_eq!(pm["files"].as_array().unwrap().len(), 4, "{pm}");
    // The summary, by default: the verdict, the anchor Auto chose (no bone
    // here: the image) and a line per structure.
    let sm = call(
        c,
        "build_posture_model",
        json!({"datasets": ["ds1", "ds2"], "lattice_mm": 12.0, "analysis_mm": 4.0}),
    );
    assert!(sm["verdict"]["findings"].is_array(), "{sm}");
    assert!(
        sm["model"]["anchor"].as_str().unwrap().contains("image"),
        "{sm}"
    );
    let target = sm["structures"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["structure"] == "TARGET")
        .unwrap_or_else(|| panic!("{sm}"));
    assert!(target["check_dice"].as_f64().unwrap() > 0.9, "{sm}");
    assert!(target.get("mean_hu").is_none(), "{sm}");
    let e = fail(c, "build_posture_model", json!({"datasets": ["ds1"]}));
    assert!(e.contains("at least two"), "{e}");
    let e = fail(
        c,
        "build_posture_model",
        json!({"datasets": ["ds1", "ds2"], "export_t": 1.0}),
    );
    assert!(e.contains("write"), "{e}");

    // 2. The "heart" stands in for by the body outline here.
    let body = call(
        c,
        "segment_body",
        json!({"dataset": "ds1", "name": "HEART"}),
    );
    assert!(body["volume_cm3"].as_f64().unwrap() > 100.0);
    let ls = call(c, "list_structures", json!({"dataset": "ds1"}));
    assert!(ls["structures"]
        .as_array()
        .unwrap()
        .iter()
        .any(|s| s["name"] == "HEART" && s["kind"] == "segment"));

    // 3. Rigid, then a local deformable refinement inside the region.
    let rigid = call(
        c,
        "register",
        json!({"fixed": {"dataset": "ds1"}, "moving": {"dataset": "ds2", "series": 2},
               "method": "elastix_rigid", "levels": 2, "iterations": 80, "samples": 1500}),
    );
    assert_eq!(rigid["reg"], "reg1");
    assert!(rigid["analysis"]["final_metric"].as_f64().is_some());
    let def = call(
        c,
        "register",
        json!({"fixed": {"dataset": "ds1"}, "moving": {"dataset": "ds2", "series": 2},
               "method": "elastix_bspline", "start": "reg1", "levels": 2, "iterations": 80,
               "samples": 1500, "grid_spacing_mm": 16.0,
               "region": {"structure": "TARGET", "margin_mm": 15.0}}),
    );
    assert_eq!(def["reg"], "reg2");
    assert_eq!(def["analysis"]["region"], "TARGET");
    // A refinement on another pair is refused.
    let e = fail(
        c,
        "register",
        json!({"fixed": {"dataset": "ds2"}, "moving": {"dataset": "ds1"},
               "method": "elastix_bspline", "start": "reg1"}),
    );
    assert!(e.contains("same pair"), "{e}");

    // 4. Propagate ds1's target onto the moving phase (target at y = 6 mm
    // there): it has to land about 6 mm away from where it started.
    let pr = call(
        c,
        "propagate",
        json!({"reg": "reg2", "structures": [{"structure": "TARGET"}], "to": "moving"}),
    );
    let item = &pr["structures"][0];
    assert!(item["voxels"].as_u64().unwrap() > 0, "{pr}");
    let src = item["source_cm3"].as_f64().unwrap();
    let dst = item["result_cm3"].as_f64().unwrap();
    assert!(
        (dst - src).abs() / src < 0.3,
        "volume roughly preserved: {src} -> {dst}"
    );
    let landed = item["landed_as"].as_str().unwrap().to_string();
    assert_eq!(landed, "TARGET (from ds1)");
    let cmp = call(
        c,
        "compare_structures",
        json!({"a": {"dataset": "ds2", "series": 2, "structure": landed},
               "b": {"dataset": "ds1", "structure": "TARGET"}}),
    );
    let shift = cmp["centroid_shift_norm_mm"].as_f64().unwrap();
    assert!(
        (shift - 6.0).abs() < 2.0,
        "the target moved about 6 mm: {cmp}"
    );
    assert_eq!(cmp["same_frame_of_reference"], true);

    // 5. The 4D pipeline on ds1's group, target and "heart".
    let run = call(
        c,
        "analyse_motion",
        json!({"dataset": "ds1", "group": "1", "targets": [{"structure": "TARGET", "set": "SynthStructs"}],
               "reference_structure": {"structure": "HEART"},
               "levels": 2, "iterations": 150, "samples": 2000, "grid_spacing_mm": 16.0}),
    );
    assert_eq!(run["run"], "run1");
    let tracks = run["report"]["tracks"].as_array().unwrap();
    let deformable = tracks
        .iter()
        .find(|t| t["model"] == "deformable")
        .expect("a deformable track");
    let p2p = deformable["peak_to_peak_mm"].as_f64().unwrap();
    assert!(
        (p2p - 6.0).abs() < 1.5,
        "peak-to-peak {p2p} mm, expected about 6"
    );
    assert!(!run["report"]["itvs"].as_array().unwrap().is_empty());
    // Two non-reference phases, each with the global rigid fit, a local
    // rigid fit per structure (the target and the reference structure) and
    // the deformable fit.
    let qa = run["report"]["qa"].as_array().unwrap();
    assert_eq!(qa.len(), 8, "{qa:?}");
    assert!(
        qa.iter().any(|q| q["registration"]
            .as_str()
            .unwrap_or("")
            .starts_with("TARGET:")),
        "the local rigid fit of the target is reported: {qa:?}"
    );
    let rep = call(c, "motion_report", json!({"run": "run1"}));
    assert!(rep["csv"].as_str().unwrap().contains("Per-phase values"));
    assert!(
        !rep.to_string().contains("PHANTOM"),
        "the header carries the handle, not the name"
    );

    // One structure onto every phase, then again with cached transforms.
    let g1 = call(
        c,
        "propagate_to_group",
        json!({"dataset": "ds1", "group": "1", "structures": [{"structure": "HEART"}],
               "method": "plastimatch_bspline", "levels": 2, "iterations": 40, "grid_spacing_mm": 16.0}),
    );
    assert_eq!(g1["greg"], "greg1");
    assert_eq!(g1["transforms_reused"], 0);
    assert_eq!(g1["phases"].as_array().unwrap().len(), 3);
    let g2 = call(
        c,
        "propagate_to_group",
        json!({"dataset": "ds1", "group": "1", "structures": [{"structure": "CORD"}]}),
    );
    assert_eq!(g2["transforms_reused"], 3, "{g2}");
    assert_eq!(g2["greg"], "greg2");

    // 6. Dose.
    let itv_name = run["report"]["itvs"][0]["structure"]
        .as_str()
        .unwrap()
        .to_string();
    let dvh = call(
        c,
        "compute_dvh",
        json!({"dataset": "ds1", "structures": [{"structure": "TARGET", "set": "SynthStructs"}, {"structure": itv_name}],
               "metrics": ["D95%", "Dmean", "V20Gy"], "protocol": "TARGET D95% >= 50\nITV* Dmean >= 1\nCORD Dmax < 5",
               "include_curves": true}),
    );
    assert_eq!(dvh["structures"].as_array().unwrap().len(), 2);
    assert_eq!(dvh["protocol"]["constraints"], 3);
    assert!(dvh["curves_csv"].as_str().unwrap().lines().count() > 10);

    // 7. Export, re-open the export, and the session's bookkeeping.
    let ex = call(
        c,
        "export",
        json!({"dataset": "ds1", "format": "seg", "include_images": true, "folder": "planning"}),
    );
    assert!(ex["files"].as_u64().unwrap() > 120, "{ex}");
    // The structures as surfaces: an STL per structure asked for (matched
    // in any case, the file named as the structure is), then the first
    // set whole as one OpenUSD layer; a format there is not, refused.
    let su = call(
        c,
        "export_surfaces",
        json!({"dataset": "ds1", "structures": ["target", "CORD"], "folder": "surfaces"}),
    );
    assert_eq!(su["files"], json!(["TARGET.stl", "CORD.stl"]), "{su}");
    assert_eq!(su["format"], "stl");
    let usd = call(
        c,
        "export_surfaces",
        json!({"dataset": "ds1", "format": "usd"}),
    );
    assert_eq!(usd["files"], json!(["structures.usda"]), "{usd}");
    assert!(usd["structures"].as_array().unwrap().len() >= 3, "{usd}");
    let e = fail(
        c,
        "export_surfaces",
        json!({"dataset": "ds1", "format": "ply"}),
    );
    assert!(e.contains("stl, obj or usd"), "{e}");
    let real_out = dir.join("out");
    let session_dir = std::fs::read_dir(&real_out)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let re = call(
        c,
        "open_dataset",
        json!({"path": session_dir.join("planning")}),
    );
    assert_eq!(re["dataset"], "ds3");
    assert!(
        re["segmentation_series"].as_array().unwrap().len() >= 3,
        "the SEG objects came back: {re}"
    );
    call(
        c,
        "export_registration",
        json!({"reg": "reg2", "step_mm": 8.0}),
    );
    let s = call(c, "describe_session", json!({}));
    assert_eq!(s["datasets"].as_array().unwrap().len(), 3);
    assert_eq!(s["registrations"].as_array().unwrap().len(), 2);
    // The second group run replaced the first's transforms (same group, same
    // moving series): one entry, the newest handle.
    assert_eq!(s["group_registrations"].as_array().unwrap().len(), 1);
    assert_eq!(s["group_registrations"][0]["greg"], "greg2");
    call(c, "close_dataset", json!({"dataset": "ds2"}));
    let s = call(c, "describe_session", json!({}));
    assert_eq!(
        s["registrations"].as_array().unwrap().len(),
        0,
        "regs involving ds2 went with it"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn structures_register_the_target_without_the_images() {
    let dir = common::target_dir("test_mcp_tools_structures");
    let folder = common::fourd_folder(&dir, [0.0, 6.0, 3.0]);
    let mut core = core_for(&dir);
    let c = &mut core;
    call(c, "open_dataset", json!({"path": folder}));
    call(c, "open_dataset", json!({"path": folder}));

    // The target of ds1 carried onto ds2's 50% phase (where the phantom's
    // target sits 6 mm away) by an intensity registration, the way the
    // heart sequence carries it: that gives the moving side a contour of
    // its own.
    call(
        c,
        "register",
        json!({"fixed": {"dataset": "ds1"}, "moving": {"dataset": "ds2", "series": 2},
               "method": "elastix_rigid", "levels": 2, "iterations": 80, "samples": 1500}),
    );
    call(
        c,
        "register",
        json!({"fixed": {"dataset": "ds1"}, "moving": {"dataset": "ds2", "series": 2},
               "method": "elastix_bspline", "start": "reg1", "levels": 2, "iterations": 80,
               "samples": 1500, "grid_spacing_mm": 16.0,
               "region": {"structure": "TARGET", "margin_mm": 15.0}}),
    );
    let pr = call(
        c,
        "propagate",
        json!({"reg": "reg2", "structures": [{"structure": "TARGET"}], "to": "moving"}),
    );
    let landed = pr["structures"][0]["landed_as"]
        .as_str()
        .unwrap()
        .to_string();

    // Now the two targets alone, as a translation: about the 6 mm.
    let sr = call(
        c,
        "register_structures",
        json!({"fixed": {"dataset": "ds1"}, "moving": {"dataset": "ds2", "series": 2},
               "structures": [{"fixed": "TARGET", "moving": landed}],
               "dof": "translation"}),
    );
    eprintln!("{sr}");
    assert_eq!(sr["reg"], "reg3");
    let t = sr["analysis"]["translation_mm"].as_array().unwrap();
    let t: Vec<f64> = t.iter().map(|v| v.as_f64().unwrap()).collect();
    let norm = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    assert!((norm - 6.0).abs() < 2.0, "about the target's 6 mm: {t:?}");
    assert_eq!(sr["analysis"]["metric"], "RMS mm");
    let row = &sr["structures"][0];
    // The centroids already put the two targets together; the fit is what
    // least squares makes of the rest.
    assert!(
        row["rms_distance_mm"]["after"].as_f64().unwrap()
            <= row["rms_distance_mm"]["before"].as_f64().unwrap(),
        "{row}"
    );
    assert!(
        row["mean_distance_mm"]["after"].as_f64().unwrap() < 1.0,
        "{row}"
    );
    assert!(row["dice"]["after"].as_f64().unwrap() > 0.7, "{row}");

    // The handle is an ordinary registration: describe it, carry the cord.
    let d = call(c, "describe_registration", json!({"reg": "reg3"}));
    assert_eq!(d["analysis"]["metric"], "RMS mm");
    let pr = call(
        c,
        "propagate",
        json!({"reg": "reg3", "structures": [{"structure": "CORD"}], "to": "moving"}),
    );
    assert!(pr["structures"][0]["voxels"].as_u64().unwrap() > 0, "{pr}");

    // A local refinement of it on the same pair, and what is refused.
    let refined = call(
        c,
        "register_structures",
        json!({"fixed": {"dataset": "ds1"}, "moving": {"dataset": "ds2", "series": 2},
               "structures": [{"fixed": "TARGET", "moving": landed}],
               "refine": "elastix_bspline", "start": "reg3", "levels": 1,
               "iterations": 60, "samples": 1500, "grid_spacing_mm": 12.0}),
    );
    assert_eq!(refined["reg"], "reg4");
    assert_eq!(refined["rigid_iterations"], 0);
    assert!(
        refined["structures"][0]["refinement"].is_string(),
        "{refined}"
    );
    let e = fail(
        c,
        "register_structures",
        json!({"fixed": {"dataset": "ds1"}, "moving": {"dataset": "ds2", "series": 2},
               "structures": [{"fixed": "TARGET"}], "start": "reg3"}),
    );
    assert!(e.contains("refine"), "{e}");
    let e = fail(
        c,
        "register_structures",
        json!({"fixed": {"dataset": "ds1"}, "moving": {"dataset": "ds2"},
               "structures": [{"fixed": "NO_SUCH"}]}),
    );
    assert!(e.contains("NO_SUCH"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_archive_opens_by_path_and_by_its_label() {
    let dir = common::target_dir("test_mcp_tools_archive_paths");
    let folder = common::fourd_folder(&dir, [0.0, 6.0, 3.0]);
    let elsewhere = dir.join("elsewhere");
    std::fs::create_dir_all(&elsewhere).unwrap();
    // The archive is `dir`; the one root is not.
    let mut core = Core::new(Config {
        roots: vec![elsewhere],
        archive: dir.display().to_string(),
        phi_policy: PhiPolicy::Redact,
        device: "cpu".into(),
        audit_log: false,
        ..Config::default()
    });
    let c = &mut core;
    // Under the archive, by the path itself ...
    let d = call(c, "open_dataset", json!({"path": folder}));
    assert_eq!(d["dataset"], "ds1");
    call(c, "close_dataset", json!({"dataset": "ds1"}));
    // ... and by the label the redactor reports it under.
    let d = call(c, "open_dataset", json!({"path": "archive/4dct"}));
    assert_eq!(d["dataset"], "ds2");
    let shown = serde_json::to_string(&d).unwrap();
    assert!(
        !shown.contains(&dir.display().to_string()),
        "the archive's folder is never shown: {shown}"
    );
    // A `..` does not climb out of it.
    let e = fail(c, "open_dataset", json!({"path": "archive/4dct/../.."}));
    assert!(e.contains("outside"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn paths_may_be_given_the_way_the_server_reports_them() {
    let dir = common::target_dir("test_mcp_tools_labels");
    let folder = common::fourd_folder(&dir, [0.0, 6.0, 3.0]);
    let mut core = core_for(&dir);
    let c = &mut core;
    // The root by its label, with either separator.
    let d = call(c, "open_dataset", json!({"path": "root1/4dct"}));
    assert_eq!(d["dataset"], "ds1");
    let d = call(c, "open_dataset", json!({"path": "root1\\4dct"}));
    assert_eq!(d["dataset"], "ds2");
    call(c, "close_dataset", json!({"dataset": "ds2"}));
    // What anonymize answers is what open_dataset takes next.
    let an = call(c, "anonymize", json!({"path": folder, "folder": "copy"}));
    let reported = an["folder"].as_str().unwrap().to_string();
    assert!(
        reported.starts_with("output/session"),
        "the folder is reported under its label: {reported}"
    );
    let d = call(c, "open_dataset", json!({"path": reported}));
    assert_eq!(d["dataset"], "ds3", "handles are never reused");
    assert_eq!(d["phi"]["status"], "anonymized");
    // The series descriptions survive the anonymizer *and* the redactor:
    // "4DCT" is a word, not a name.
    let desc: Vec<String> = d["series"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["description"].as_str().unwrap_or("").to_string())
        .collect();
    assert!(
        desc.iter().any(|s| s.contains("4DCT")),
        "descriptions are not redacted: {desc:?}"
    );
    // A label that is not a folder is refused, as is a stranger's label.
    let e = fail(c, "open_dataset", json!({"path": "root2/4dct"}));
    assert!(e.contains("does not exist") || e.contains("outside"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_anchored_group_run_reports_the_check() {
    let dir = common::target_dir("test_mcp_tools_anchor");
    let folder = common::fourd_folder(&dir, [0.0, 6.0, 3.0]);
    let mut core = core_for(&dir);
    let c = &mut core;
    call(c, "open_dataset", json!({"path": folder}));

    // register accepts a structure as its start.
    let r = call(
        c,
        "register",
        json!({"fixed": {"dataset": "ds1", "series": 2}, "moving": {"dataset": "ds1", "series": 1},
               "method": "elastix_rigid", "levels": 2, "iterations": 40, "samples": 1500,
               "init": "BODY"}),
    );
    assert_eq!(r["reg"], "reg1");
    let e = fail(
        c,
        "register",
        json!({"fixed": {"dataset": "ds1", "series": 2}, "moving": {"dataset": "ds1", "series": 1},
               "init": "LIVER"}),
    );
    assert!(e.contains("LIVER"), "{e}");

    // The anchored run: phase-0's volume onto every phase, anchored on the
    // body, carrying the target.
    let g = call(
        c,
        "propagate_to_group",
        json!({"dataset": "ds1", "group": "1", "source_series": 1,
               "structures": [{"structure": "TARGET"}], "anchor": {"structure": "BODY"},
               "anchor_margin_mm": 10.0, "levels": 2, "iterations": 100, "samples": 2000,
               "grid_spacing_mm": 16.0}),
    );
    assert_eq!(g["greg"], "greg1");
    assert_eq!(g["anchor"], "BODY");
    assert_eq!(g["stages"], "centroids, rigid, deformable");
    let phases = g["phases"].as_array().unwrap();
    assert_eq!(phases.len(), 3);
    for ph in phases {
        let check = &ph["anchor_check"];
        assert_eq!(check["anchor"], "BODY");
        assert!(check["dice"].as_f64().unwrap() > 0.9, "{ph}");
        assert_eq!(check["verdict"], "good");
        assert!(check["rigid"].as_str().unwrap().contains("MSD"));
        assert!(check["deformable"].is_string());
        let items = ph["structures"].as_array().unwrap();
        assert_eq!(items.len(), 2, "the target and the anchor travelled");
        assert!(items.iter().all(|it| it["voxels"].as_u64().unwrap() > 0));
    }
    assert!(g["worst_anchor_dice"].as_f64().unwrap() > 0.9);
    // Rigid only stops after the rigid stage; the results may go into each
    // phase's own structure set instead of a segmentation series.
    let g = call(
        c,
        "propagate_to_group",
        json!({"dataset": "ds1", "group": "1", "source_series": 1,
               "anchor": {"structure": "BODY"}, "rigid_only": true, "anchor_by": "contours",
               "structures": [{"structure": "TARGET"}], "land": "structure_set",
               "levels": 2, "iterations": 40, "samples": 1500}),
    );
    assert_eq!(g["stages"], "centroids, rigid");
    assert_eq!(g["anchor_by"], "contours");
    assert!(g["phases"][0]["anchor_check"]["deformable"].is_null());
    assert_eq!(g["phases"][1]["landed_as"], "structure set");
    let ls = call(c, "list_structures", json!({"dataset": "ds1"}));
    let rois: Vec<&Value> = ls["structures"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["kind"] == "roi" && s["name"].as_str().unwrap().starts_with("TARGET"))
        .collect();
    assert!(
        rois.len() >= 4,
        "the original plus one per phase as contours: {rois:?}"
    );
    // An anchor no phase carries is refused by name.
    let e = fail(
        c,
        "propagate_to_group",
        json!({"dataset": "ds1", "group": "1", "anchor": {"structure": "LIVER"}}),
    );
    assert!(e.contains("LIVER"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A saved workflow, run by an assistant: listed with its inputs (never the
/// folders its file names), refused on data that still carries a name, run
/// on the anonymized copy with its reports passed back, and run as a batch
/// over the cases its pattern matches.
#[test]
fn saved_workflows_are_listed_and_run() {
    use rust_dicom_station::workflow::graph::catalog::*;
    use rust_dicom_station::workflow::graph::{store, Workflow};

    let dir = common::target_dir("test_mcp_tools_workflows");
    let folder = common::fourd_folder(&dir, [0.0, 6.0, 3.0]);
    let flows = dir.join("workflows");
    std::fs::create_dir_all(&flows).unwrap();
    let mut wf = Workflow::new("Grow the target");
    wf.description = "TARGET plus 5 mm, and its dose".into();
    let l = wf.add(
        Op::LoadFolder(LoadFolder {
            // The author's own folder: never told, never read.
            path: "/home/someone/PHANTOM^RT".into(),
            workspace: Workspace::Auto,
        }),
        "Plan",
        [0.0, 0.0],
    );
    let img = wf.add(
        Op::SelectImage(SelectImage {
            description: "0%".into(),
            ..SelectImage::default()
        }),
        "",
        [250.0, 0.0],
    );
    let t = wf.add(
        Op::SelectStructures(SelectStructures {
            names: "TARGET".into(),
            first_only: true,
            required: true,
        }),
        "",
        [500.0, 0.0],
    );
    let c = wf.add(Op::Combine(Combine::default()), "", [750.0, 0.0]);
    let d = wf.add(Op::DoseMetrics(DoseMetrics::default()), "", [1000.0, 0.0]);
    let r = wf.add(Op::SaveReport(SaveReport::default()), "", [1250.0, 0.0]);
    wf.link(l, 0, img, 0);
    wf.link(img, 0, t, 0);
    wf.link(t, 0, c, 0);
    wf.link(c, 0, d, 0);
    wf.link(d, 0, r, 0);
    store::save(&wf, &flows.join("grow")).unwrap();

    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    let mut core = Core::new(Config {
        roots: vec![dir.to_path_buf()],
        output_dir: Some(out),
        phi_policy: PhiPolicy::Redact,
        device: "cpu".into(),
        audit_log: false,
        workflows_dir: Some(flows.clone()),
        ..Config::default()
    });
    let c = &mut core;

    let list = call(c, "list_workflows", json!({}));
    let text = list.to_string();
    assert!(
        !text.contains("someone"),
        "the file's folder is not told: {text}"
    );
    let mine = list["workflows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|w| w["name"] == "Grow the target")
        .expect("the saved workflow is offered");
    assert_eq!(mine["source"], "file");
    assert_eq!(mine["inputs"][0]["input"], "Plan");
    assert!(list["workflows"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w["source"] == "example"));

    // Named data, under a policy that is not Allow: refused before a step.
    let e = fail(
        c,
        "run_workflow",
        json!({"workflow": "grow", "inputs": {"Plan": folder}}),
    );
    assert!(e.contains("anonymized first"), "{e}");
    // An input the workflow does not have is named.
    let e = fail(
        c,
        "run_workflow",
        json!({"workflow": "grow", "inputs": {"CT": folder}}),
    );
    assert!(e.contains("'Plan'"), "{e}");

    let an = call(c, "anonymize", json!({"path": folder, "folder": "case_A"}));
    let copy = an["folder"].as_str().unwrap().to_string();
    let run = call(
        c,
        "run_workflow",
        json!({"workflow": "Grow the target", "inputs": {"Plan": copy}, "open_results": true}),
    );
    assert_eq!(run["ok"], true, "{run}");
    assert!(run["steps"]
        .as_array()
        .unwrap()
        .iter()
        .all(|s| s["status"] == "done"));
    let table = &run["reports"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["title"].as_str().unwrap().starts_with("Dose estimation"))
        .expect("the dose report")["tables"][0];
    assert_eq!(table["rows"][0][0], "PTV");
    assert_eq!(run["datasets"].as_array().unwrap().len(), 1);
    let ds = run["datasets"][0]["dataset"].as_str().unwrap().to_string();
    let ls = call(c, "list_structures", json!({"dataset": ds}));
    assert!(ls.to_string().contains("\"PTV\""), "{ls}");
    assert!(!run.to_string().contains("PHANTOM"), "{run}");

    // A batch over the anonymized cases: the gate reads the ones the
    // pattern takes.
    call(c, "anonymize", json!({"path": folder, "folder": "case_B"}));
    let session = Path::new(&copy).parent().unwrap().display().to_string();
    let mut batch = wf.clone();
    batch.name = "Grow every case".into();
    batch.node_mut(l).unwrap().op = Op::LoadFolders(LoadFolders {
        path: String::new(),
        pattern: "case*".into(),
        workspace: Workspace::Auto,
    });
    store::save(&batch, &flows.join("batch")).unwrap();
    let run = call(
        c,
        "run_workflow",
        json!({"workflow": "Grow every case", "inputs": {"Plan": session}}),
    );
    assert_eq!(run["ok"], true, "{run}");
    let cases = run["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2, "{run}");
    assert!(cases.iter().all(|k| k["result"] == "every step ran"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_breath_is_predicted_and_measured() {
    let dir = common::target_dir("test_mcp_tools_breathing");
    let folder = common::lungs::chest_folder(
        &dir.join("chest"),
        ["Lung_LUL", "Lung_LLL", "Lung_RUL", "Lung_RML", "Lung_RLL"],
    );
    let mut core = Core::new(Config {
        roots: vec![dir.clone()],
        output_dir: Some(dir.join("out")),
        models_dir: Some(dir.join("models")),
        phi_policy: PhiPolicy::Redact,
        device: "cpu".into(),
        audit_log: false,
        ..Config::default()
    });
    let c = &mut core;
    call(c, "open_dataset", json!({"path": folder}));
    let by = json!({"dataset": "ds1", "lobes": "structures"});
    // No weights, and downloads are off.
    let e = fail(c, "predict_breathing", by.clone());
    assert!(e.contains("weights are not present"), "{e}");
    common::lungs::toy_model(&dir.join("models"));
    let e = fail(c, "predict_breathing", json!({"dataset": "ds1"}));
    assert!(e.contains("weights are not present"), "the lobe model: {e}");
    for (args, why) in [
        (json!({"lobes": "nope"}), "unknown source of the lobes"),
        (json!({"source_phase": 170}), "percentages"),
        (json!({"phases": [0, 101]}), "percentages"),
        (json!({"structures": ["LIVER"]}), "no structure"),
        (json!({"moves_with_lungs": ["GTV"]}), "no structure"),
    ] {
        let mut a = by.clone();
        for (k, v) in args.as_object().unwrap() {
            a[k] = v.clone();
        }
        let e = fail(c, "predict_breathing", a);
        assert!(e.contains(why), "{args}: {e}");
    }

    let r = call(
        c,
        "predict_breathing",
        json!({
            "dataset": "ds1", "lobes": "structures", "phases": [50, 0],
            "moves_with_lungs": ["TARGET"], "file_lobes": false,
        }),
    );
    assert_eq!(r["predicted_not_acquired"], true, "{r}");
    assert!(r["summary"].as_str().unwrap().contains("not acquired"));
    let phases = r["phases"].as_array().unwrap();
    assert_eq!(phases.len(), 2);
    assert_eq!(
        (&phases[0]["phase"], &phases[1]["phase"]),
        (&json!(0), &json!(50))
    );
    assert_eq!(
        (&phases[0]["series"], &phases[1]["series"]),
        (&json!(2), &json!(3))
    );
    let near = |v: &Value, want: f64| (v.as_f64().unwrap() - want).abs() < 0.3;
    assert!(near(&phases[0]["surface_moved_max_mm"], 14.0), "{r}");
    let mm = |name: &str| {
        r["excursions_mm"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["structure"] == name)
            .unwrap()["peak_to_peak"]
            .clone()
    };
    assert!(near(&mm("TARGET"), 10.0), "{r}");
    assert!(near(&mm("CORD"), 0.0), "{r}");

    // The group is one the motion pipeline takes, with contours per phase.
    let g = call(c, "list_4d_groups", json!({"dataset": "ds1"}));
    assert!(g.to_string().contains("Predicted breathing"), "{g}");
    let m = call(
        c,
        "analyse_motion",
        json!({
            "dataset": "ds1", "group": r["group"].to_string(),
            "targets": [{"structure": "TARGET"}], "rigid": false, "deformable": false,
        }),
    );
    let tracks = m["report"]["tracks"].as_array().unwrap();
    let mm = tracks[0]["peak_to_peak_mm"].as_f64().unwrap();
    assert!((mm - 10.0).abs() < 1.0, "{m}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_synthetic_ct_is_made_and_evaluated() {
    let dir = common::target_dir("test_mcp_tools_sct");
    let folder = common::fourd_folder(&dir, [0.0, 6.0, 3.0]);
    // The user's checkpoints: the miniature TotalSynth of the engine's
    // parity tests, as a folder added in the model manager.
    let cps = dir.join("checkpoints");
    std::fs::create_dir_all(&cps).unwrap();
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    std::fs::copy(data.join("synth-unetpp-cv0.pt"), cps.join("CV_0.pt")).unwrap();
    let reg = rust_dicom_station::synth::custom::register(std::slice::from_ref(&cps));
    let key = (*reg[0].1.as_ref().unwrap()).to_string();
    let mut core = core_for(&dir);
    let c = &mut core;
    call(c, "open_dataset", json!({"path": folder}));
    let before = call(c, "describe_dataset", json!({"dataset": "ds1"}))["series"]
        .as_array()
        .unwrap()
        .len();
    // An MR app refuses a CT; an unknown app is named.
    let e = fail(
        c,
        "synthesize_ct",
        json!({"dataset": "ds1", "app": "sct_mr"}),
    );
    assert!(e.contains("turns MR into a CT"), "{e}");
    let e = fail(c, "synthesize_ct", json!({"dataset": "ds1", "app": "nope"}));
    assert!(e.contains("unknown app"), "{e}");
    let r = call(
        c,
        "synthesize_ct",
        json!({"dataset": "ds1", "app": key, "tta": 1, "uncertainty": true, "mask": "classical"}),
    );
    assert_eq!(r["members"], 2, "{r}");
    let n = r["series"].as_u64().unwrap();
    assert_eq!(n as usize, before + 1);
    assert_eq!(r["uncertainty_series"].as_u64().unwrap(), n + 1);
    assert!(r["description"].as_str().unwrap().starts_with("sCT ("));
    let d = call(c, "describe_dataset", json!({"dataset": "ds1"}));
    assert_eq!(d["series"].as_array().unwrap().len(), before + 2);
    // Against the CT it came from, same frame of reference.
    let ev = call(
        c,
        "evaluate_sct",
        json!({"dataset": "ds1", "sct": n, "reference": 1, "wet": true}),
    );
    assert!(ev["overall"]["voxels"].as_u64().unwrap() > 1000, "{ev}");
    assert!(ev["overall"]["mae_hu"].as_f64().unwrap() > 0.0);
    assert_eq!(ev["wet"].as_array().unwrap().len(), 3);
    assert!(ev["csv"].as_str().unwrap().contains("psnr_db"));
    let e = fail(
        c,
        "evaluate_sct",
        json!({"dataset": "ds1", "sct": n, "reference": n}),
    );
    assert!(e.contains("same series"), "{e}");
    rust_dicom_station::synth::custom::register(&[]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn radiographs_register_to_the_ct_and_export() {
    let dir = common::target_dir("mcp_2d3d");
    let folder = common::fourd_folder(&dir, [0.0, 6.0, 3.0]);
    common::radiographs_into(&folder, [3.0, 0.0, -4.0], "kV");
    let mut core = core_for(&dir);
    let c = &mut core;
    let d = call(c, "open_dataset", json!({"path": folder}));
    let planar = d["planar_images"].as_array().unwrap();
    assert_eq!(planar.len(), 2, "{d}");
    assert_eq!(planar[0]["geometry"], "rt_image");
    let _ = fail(c, "register_2d3d", json!({"dataset": "ds1", "images": []}));
    let _ = fail(
        c,
        "register_2d3d",
        json!({"dataset": "ds1", "images": [{"image": "9"}]}),
    );
    let r = call(
        c,
        "register_2d3d",
        json!({"dataset": "ds1", "series": 1, "images": [{"image": "1"}, {"image": "kV LAT"}],
               "metric": "ncc", "pixels": 96, "dof": "translations", "file_drrs": true}),
    );
    assert_eq!(r["setup"], "setup1");
    let t = &r["result"]["correction_lps"]["translation_mm"];
    let got = [
        t[0].as_f64().unwrap(),
        t[1].as_f64().unwrap(),
        t[2].as_f64().unwrap(),
    ];
    for (g, want) in got.iter().zip([-3.0, 0.0, 4.0]) {
        assert!((g - want).abs() < 1.0, "{r}");
    }
    assert_eq!(
        r["drrs_filed_as_planar_images"].as_array().unwrap().len(),
        2
    );
    let again = call(c, "describe_setup", json!({"setup": "setup1"}));
    assert_eq!(
        again["result"]["correction_lps"],
        r["result"]["correction_lps"]
    );
    let ex = call(c, "export_setup", json!({"setup": "setup1"}));
    let files: Vec<&str> = ex["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.as_str().unwrap())
        .collect();
    assert!(
        files.contains(&"setup_reg.dcm") && files.contains(&"setup_report.json"),
        "{ex}"
    );
    assert_eq!(
        files.iter().filter(|f| f.starts_with("setup_drr_")).count(),
        2
    );
    let s = call(c, "describe_session", json!({}));
    assert_eq!(s["setups"][0]["setup"], "setup1");

    // The target projected onto both radiographs at the plan, then at the
    // setup's pose; each radiograph matched in 2D against its DRR at the
    // answer (images 3 and 4), the two matches read as a setup.
    let pr = call(
        c,
        "project_structures",
        json!({"dataset": "ds1", "series": 1, "structures": ["TARGET"], "images": ["1", "2"]}),
    );
    let st = &pr["structures"][0];
    assert_eq!(st["name"], "TARGET", "{pr}");
    assert_eq!(st["contours"].as_array().unwrap().len(), 2, "{pr}");
    assert!(
        st["contours"][0]["area_mm2"].as_f64().unwrap() > 100.0,
        "{pr}"
    );
    let at = call(
        c,
        "project_structures",
        json!({"dataset": "ds1", "series": 1, "structures": ["TARGET"], "images": ["1"],
               "pose": "setup1"}),
    );
    assert_eq!(at["number"], 2, "a set of its own: {at}");
    let dr = call(
        c,
        "draw_planar_structure",
        json!({"dataset": "ds1", "image": "1", "set": "1", "name": "MARK",
               "polygons": [[[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]]]}),
    );
    assert_eq!(dr["structures"].as_array().unwrap().len(), 2, "{dr}");
    for (f, m) in [("1", "3"), ("2", "4")] {
        let r = call(
            c,
            "register_planar",
            json!({"dataset": "ds1", "fixed": f, "moving": m, "metric": "ncc", "pixels": 96,
                   "dof": "shift", "levels": 2}),
        );
        assert!(
            r["after"].as_f64().unwrap() >= r["before"].as_f64().unwrap() - 1e-9,
            "{r}"
        );
        assert!(r["moved_copy_image"].as_u64().is_some(), "{r}");
    }
    let _ = fail(
        c,
        "carry_planar_structures",
        json!({"dataset": "ds1", "registration": "9"}),
    );
    let su = call(
        c,
        "setup_from_planar",
        json!({"dataset": "ds1", "series": 1, "registrations": ["1", "2"]}),
    );
    assert_eq!(su["setup"], "setup2", "{su}");
    assert_eq!(su["result"]["method"], "planar", "{su}");
    let ls = call(c, "list_planar_structures", json!({"dataset": "ds1"}));
    assert_eq!(ls["registrations"].as_array().unwrap().len(), 2);
    let sv = call(
        c,
        "save_planar_structures",
        json!({"dataset": "ds1", "set": "1"}),
    );
    let files: Vec<&str> = sv["files"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.as_str().unwrap())
        .collect();
    assert!(files.iter().any(|f| f.starts_with("gsps_")), "{sv}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A cohort of four articulated phantoms, hinged 30, 40, 40 and 50 degrees:
/// each pair's model leaves its sample in the output folder, the template
/// gathers them from there and predicts each phantom from the other three
/// to within a few millimetres (where no motion at all is off by more), and
/// the first scan of one more phantom is moved as the cohort moved - its
/// lower bone turned by their median 40 degrees about the hinge - and
/// written out with the image at the end, by the template's path and by its
/// name in the templates folder.
#[test]
fn a_posture_template_gathers_samples_and_predicts_one_scan() {
    use rust_dicom_station::gen_test_data::{self, ArticulatedParams};
    use rust_dicom_station::posture::template;

    let dir = common::target_dir("test_mcp_tools_posture_template");
    let out = dir.join("out");
    let templates = dir.join("templates");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::create_dir_all(&templates).unwrap();
    let mut core = Core::new(Config {
        roots: vec![dir.clone()],
        output_dir: Some(out.clone()),
        phi_policy: PhiPolicy::Redact,
        device: "cpu".into(),
        audit_log: false,
        posture_templates_dir: Some(templates.clone()),
        ..Config::default()
    });
    let c = &mut core;
    // The phantom's patient is PHANTOM^POSTURE, words the redactor would
    // take out of every path reported; a code that is in none.
    let phantom = |name: &str, angle: f64| {
        let folders = gen_test_data::generate_articulated(
            &dir.join(name),
            &ArticulatedParams {
                angle_deg: angle,
                ..ArticulatedParams::default()
            },
            &Progress::default(),
        )
        .unwrap();
        for f in &folders {
            common::name_the_patient(f, "ZQX^KWV", "ZQX001", "");
        }
        folders
    };
    let handle = |v: &Value| v["dataset"].as_str().unwrap().to_string();
    for (i, angle) in [30.0, 40.0, 40.0, 50.0].into_iter().enumerate() {
        let [a, b] = phantom(&format!("p{i}"), angle);
        let ha = handle(&call(c, "open_dataset", json!({"path": a})));
        let hb = handle(&call(c, "open_dataset", json!({"path": b})));
        let pm = call(
            c,
            "build_posture_model",
            json!({"datasets": [ha, hb], "anchor": "BONE_UPPER", "lattice_mm": 10.0,
                   "analysis_mm": 3.0, "sample": true, "label": format!("p{i}")}),
        );
        assert_eq!(pm["sample"]["bones"], 2, "{pm}");
        assert_eq!(pm["sample"]["label"], format!("p{i}"), "{pm}");
        assert!(
            pm["files"]
                .as_array()
                .unwrap()
                .iter()
                .any(|f| f == template::SAMPLE_FILE),
            "{pm}"
        );
        call(c, "close_dataset", json!({"dataset": ha}));
        call(c, "close_dataset", json!({"dataset": hb}));
    }
    let e = fail(
        c,
        "build_posture_model",
        json!({"datasets": ["ds1", "ds2", "ds3"], "sample": true}),
    );
    assert!(e.contains("pair"), "{e}");

    // The four samples, from the session's output folder.
    let tp = call(
        c,
        "build_posture_template",
        json!({"samples": ["output/session"], "name": "phantoms"}),
    );
    assert_eq!(tp["patients"], 4, "{tp}");
    assert_eq!(tp["relations"]["direct"], 1, "{tp}");
    let groups = tp["leave_one_out"]["groups"].as_array().unwrap();
    let other = groups
        .iter()
        .find(|g| g["group"] == "other")
        .unwrap_or_else(|| panic!("{tp}"));
    // A 40 predicted from 30, 40 and 50 is right; a 30 from 40, 40 and 50
    // is ten degrees off, still far nearer than no motion at all.
    let (err, still) = (
        other["template_mm"]["mean"].as_f64().unwrap(),
        other["no_motion_mm"]["mean"].as_f64().unwrap(),
    );
    assert!(still > 4.0 * err, "{tp}");
    let p1 = tp["leave_one_out"]["patients"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["label"] == "p1")
        .unwrap_or_else(|| panic!("{tp}"));
    assert!(p1["error_mm"].as_f64().unwrap() < 1.5, "{tp}");
    let file = tp["file"].as_str().unwrap().to_string();
    assert!(file.starts_with("output/session"), "{file}");
    // Without a name: the report alone.
    let again = call(c, "build_posture_template", json!({"samples": [file]}));
    assert_eq!(again["patients"], 4, "{again}");
    assert!(again.get("file").is_none(), "{again}");

    // One more scan, predicted by the template's path.
    let [a, b] = phantom("new", 40.0);
    let h = handle(&call(c, "open_dataset", json!({"path": a})));
    let hb = handle(&call(c, "open_dataset", json!({"path": b})));
    let pr = call(
        c,
        "predict_posture",
        json!({"dataset": h, "template": file, "lattice_mm": 10.0, "analysis_mm": 3.0,
               "write": true, "export_t": 1.0, "truth": hb}),
    );
    assert_eq!(pr["template"]["patients"], 4, "{pr}");
    // Checked against that phantom's own second scan: the turned bone is
    // nearer it than no motion leaves it, and so is the image.
    let check = &pr["check"];
    let (dice, still) = (
        check["bones"]["dice"].as_f64().unwrap(),
        check["bones"]["dice_no_motion"].as_f64().unwrap(),
    );
    assert!(dice > still, "{check}");
    assert!(
        check["image"]["mae_hu"].as_f64().unwrap()
            < check["image_no_motion"]["mae_hu"].as_f64().unwrap(),
        "{check}"
    );
    let turned = pr["bodies"]
        .as_array()
        .unwrap()
        .first()
        .unwrap_or_else(|| panic!("{pr}"));
    let angle = turned["angle_deg"].as_f64().unwrap();
    assert!((angle - 40.0).abs() < 3.0, "{angle} deg: {pr}");
    let findings = pr["verdict"]["findings"].to_string();
    assert!(findings.contains("template"), "{findings}");
    assert!(pr["frame"]["images"].as_u64().unwrap() > 0, "{pr}");
    assert_eq!(pr["files"].as_array().unwrap().len(), 4, "{pr}");

    // By its name, once it is in the templates folder.
    let written = template::find_samples(&out)
        .into_iter()
        .find(|f| template::is_template(f))
        .unwrap();
    std::fs::copy(&written, templates.join("phantoms.rdsposture-template")).unwrap();
    let listed = call(c, "list_posture_templates", json!({}));
    assert_eq!(listed["templates"][0]["name"], "phantoms", "{listed}");
    assert_eq!(listed["templates"][0]["patients"], 4, "{listed}");
    let by_name = call(
        c,
        "predict_posture",
        json!({"dataset": h, "template": "Phantoms", "organs": false,
               "lattice_mm": 10.0, "analysis_mm": 3.0}),
    );
    assert_eq!(by_name["template"]["name"], "phantoms", "{by_name}");
    // In the second scanner's frame: the phantoms' second scans placed the
    // upper bone turned 6 degrees, and the predicted state stands so; and
    // scaled by a parameter no sample carries, refused.
    let laid = call(
        c,
        "predict_posture",
        json!({"dataset": h, "template": "phantoms", "organs": false, "scanner_frame": true,
               "lattice_mm": 10.0, "analysis_mm": 3.0}),
    );
    let rot: f64 = laid["states"][1]["into_anchor"]["rotation_deg"]
        .as_array()
        .unwrap_or_else(|| panic!("{laid}"))
        .iter()
        .map(|v| v.as_f64().unwrap().abs())
        .sum();
    assert!(rot > 3.0, "{laid}");
    let e = fail(
        c,
        "predict_posture",
        json!({"dataset": h, "template": "phantoms", "scale": ["hip_flexion_l", 60.0]}),
    );
    assert!(e.contains("hip_flexion_l"), "{e}");
    // The anatomical angles: the phantom has no pelvis, spine or femur.
    let ang = call(
        c,
        "measure_posture_angles",
        json!({"datasets": [h, hb], "detail": "full"}),
    );
    assert_eq!(ang["states"].as_array().unwrap().len(), 2, "{ang}");
    assert!(ang["parameters"].as_array().unwrap().is_empty(), "{ang}");
    let e = fail(c, "measure_posture_angles", json!({"datasets": []}));
    assert!(e.contains("at least one"), "{e}");
    let e = fail(
        c,
        "predict_posture",
        json!({"dataset": h, "template": "nowhere"}),
    );
    assert!(e.contains("phantoms"), "the error lists the templates: {e}");
}

/// Width and height of a PNG from its IHDR chunk.
fn png_size(bytes: &[u8]) -> (u32, u32) {
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "a PNG");
    let be = |i: usize| u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    (be(16), be(20))
}

/// The posture tools on the articulated phantom (its lower bone hinged 40
/// degrees): the model kept as a handle, its rows filtered, a frame half
/// way, points carried there and back, pictures of a dataset and of the
/// model, another image of the first position carried along by a
/// registration and in the scanner's frame, and the handle let go.
#[test]
fn a_posture_model_is_kept_drawn_sampled_and_carries_an_image() {
    use rust_dicom_station::gen_test_data::{self, ArticulatedParams};
    let dir = common::target_dir("test_mcp_tools_posture_handles");
    let [a, b] = gen_test_data::generate_articulated(
        &dir.join("pair"),
        &ArticulatedParams::default(),
        &Progress::default(),
    )
    .unwrap();
    // The phantom's patient name holds words of this test's answers
    // ("posture1"); a code that is in none.
    for f in [&a, &b] {
        common::name_the_patient(f, "ZQX^KWV", "ZQX001", "");
    }
    let mut core = core_for(&dir);
    let c = &mut core;
    call(c, "open_dataset", json!({"path": a}));
    call(c, "open_dataset", json!({"path": b}));
    // The first position again: the image to carry.
    call(c, "open_dataset", json!({"path": a}));

    // A dataset says what its values are.
    let d = call(c, "describe_dataset", json!({"dataset": "ds1"}));
    let s0 = &d["series"][0];
    assert_eq!(s0["unit"], "HU", "{d}");
    assert_eq!(s0["hounsfield"], true, "{d}");
    let range = s0["value_range"].as_array().unwrap();
    assert!(
        range[0].as_f64().unwrap() < range[1].as_f64().unwrap(),
        "{d}"
    );

    // A picture of a dataset: square millimetres, directions named, the
    // bones outlined, written when asked.
    let v = call(
        c,
        "render_view",
        json!({"dataset": "ds1", "plane": "coronal", "contours": ["BONE_*"], "size": 256,
               "save": true}),
    );
    let png = v["png_base64"].as_str().unwrap();
    assert!(png.starts_with("iVBORw0KGgo"), "base64 of a PNG");
    assert_eq!(
        v["width"]
            .as_u64()
            .unwrap()
            .max(v["height"].as_u64().unwrap()),
        256,
        "{v}"
    );
    assert_eq!(v["down"], "I", "coronal rows run superior to inferior: {v}");
    let outlined = v["outlined"].as_array().unwrap();
    assert_eq!(outlined.len(), 2, "{v}");
    assert!(outlined.iter().any(|o| o["on_this_plane"] == true), "{v}");
    assert!(
        v["file"].as_str().unwrap().starts_with("output/session"),
        "{v}"
    );
    let written: Vec<_> = walkdir::WalkDir::new(dir.join("out"))
        .into_iter()
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "png"))
        .collect();
    assert_eq!(written.len(), 1);
    let (w, h) = png_size(&std::fs::read(written[0].path()).unwrap());
    assert_eq!(
        (w as u64, h as u64),
        (v["width"].as_u64().unwrap(), v["height"].as_u64().unwrap())
    );
    let e = fail(c, "render_view", json!({"plane": "axial"}));
    assert!(e.contains("dataset"), "{e}");
    let e = fail(c, "render_view", json!({"dataset": "ds1", "slice": 100000}));
    assert!(e.contains("slice"), "{e}");

    // A registration with the first state fixed lays the other image on
    // it; the model carries it, and writes it at the end.
    call(
        c,
        "register",
        json!({"fixed": {"dataset": "ds1"}, "moving": {"dataset": "ds3"},
               "method": "elastix_rigid", "levels": 1, "iterations": 20, "samples": 500}),
    );
    let pm = call(
        c,
        "build_posture_model",
        json!({"datasets": ["ds1", "ds2"], "anchor": "BONE_UPPER", "lattice_mm": 10.0,
               "analysis_mm": 3.0, "structures": ["bone_lower"], "carry": "ds3",
               "carry_registration": "reg1", "write": true, "export_t": 1.0}),
    );
    assert_eq!(pm["posture"], "posture1", "{pm}");
    let rows = pm["structures"].as_array().unwrap();
    assert_eq!(rows.len(), 1, "only the row asked: {pm}");
    assert_eq!(rows[0]["structure"], "BONE_LOWER");
    assert!(
        pm["carried"]["laid"]
            .as_str()
            .unwrap()
            .contains("registration"),
        "{pm}"
    );
    assert!(pm["carried_frame"]["images"].as_u64().unwrap() > 0, "{pm}");
    assert!(
        pm["files"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f == "carried/"),
        "{pm}"
    );

    // The tables again, every bone, in full.
    let t = call(
        c,
        "posture_tables",
        json!({"posture": "posture1", "structures": ["BONE_*"], "detail": "full"}),
    );
    let lower = t["bodies"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["body"] == "BONE_LOWER")
        .unwrap_or_else(|| panic!("{t}"));
    let full_angle = lower["angle_deg"].as_f64().unwrap();
    assert!((full_angle - 40.0).abs() < 3.0, "{t}");

    // Half way, the bone has turned half as far.
    let f = call(
        c,
        "posture_frame",
        json!({"posture": "posture1", "t": 0.5, "write": true}),
    );
    let half = f["bodies"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["body"] == "BONE_LOWER")
        .unwrap_or_else(|| panic!("{f}"));
    assert!(
        (half["angle_deg"].as_f64().unwrap() - full_angle / 2.0).abs() < 0.5,
        "{f}"
    );
    assert!(f["written"]["images"].as_u64().unwrap() > 0, "{f}");
    let e = fail(c, "posture_frame", json!({"posture": "posture1", "t": 3.0}));
    assert!(e.contains("within"), "{e}");

    // The bones' first centroids carried to the end and back again.
    let f0 = call(c, "posture_frame", json!({"posture": "posture1", "t": 0.0}));
    let centroids: Vec<Value> = f0["structures"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["structure"].as_str().unwrap().starts_with("BONE_"))
        .map(|s| s["first_centroid_at_t_mm"].clone())
        .collect();
    assert_eq!(centroids.len(), 2, "{f0}");
    let there = call(
        c,
        "posture_sample",
        json!({"posture": "posture1", "points": centroids, "t": 1.0}),
    );
    let at_t: Vec<Value> = there["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|q| q["at_t_mm"].clone())
        .collect();
    let back = call(
        c,
        "posture_sample",
        json!({"posture": "posture1", "points": at_t, "t": 1.0, "inverse": true}),
    );
    for (q, c0) in back["points"].as_array().unwrap().iter().zip(&centroids) {
        let d: f64 = (0..3)
            .map(|i| (q["first_state_mm"][i].as_f64().unwrap() - c0[i].as_f64().unwrap()).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(d < 1.0, "there and back: {d} mm, {back}");
    }
    let e = fail(
        c,
        "posture_sample",
        json!({"posture": "posture1", "points": [[0.0, 0.0, 0.0]], "t": 0.5,
               "state_coordinates": true}),
    );
    assert!(e.contains("state"), "{e}");

    // Pictures of the model: half way with the outlines, the Jacobian, and
    // the carried image; a picture of nothing carried is refused below.
    let m = call(
        c,
        "render_view",
        json!({"posture": "posture1", "t": 0.5, "plane": "sagittal",
               "centre_on": "BONE_LOWER", "contours": ["*"], "size": 200}),
    );
    assert_eq!(m["t"], 0.5, "{m}");
    assert!(
        m["outlined"]
            .as_array()
            .unwrap()
            .iter()
            .any(|o| o["structure"] == "BONE_LOWER" && o["on_this_plane"] == true),
        "{m}"
    );
    call(
        c,
        "render_view",
        json!({"posture": "posture1", "show": "jacobian", "size": 128}),
    );
    let cv = call(
        c,
        "render_view",
        json!({"posture": "posture1", "show": "carried", "size": 128}),
    );
    assert_eq!(cv["show"], "carried", "{cv}");

    // The image the other way round is refused; in the scanner's frame it
    // is laid as it is, and written at the last state.
    call(
        c,
        "register",
        json!({"fixed": {"dataset": "ds3"}, "moving": {"dataset": "ds1"},
               "method": "elastix_rigid", "levels": 1, "iterations": 20, "samples": 500}),
    );
    let e = fail(
        c,
        "posture_carry",
        json!({"posture": "posture1", "dataset": "ds3", "registration": "reg2"}),
    );
    assert!(e.contains("fixed"), "{e}");
    let pc = call(
        c,
        "posture_carry",
        json!({"posture": "posture1", "dataset": "ds3", "align": "scanner", "write": true}),
    );
    assert!(
        pc["carried"]["laid"].as_str().unwrap().contains("scanner"),
        "{pc}"
    );
    assert!(pc["written"]["images"].as_u64().unwrap() > 0, "{pc}");

    let s = call(c, "describe_session", json!({}));
    assert_eq!(s["postures"][0]["posture"], "posture1", "{s}");
    call(c, "close_posture", json!({"posture": "posture1"}));
    let e = fail(c, "posture_tables", json!({"posture": "posture1"}));
    assert!(e.contains("no posture model"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every file under `from`, copied to the same place under `to`.
fn copy_tree(from: &Path, to: &Path) {
    for e in walkdir::WalkDir::new(from).into_iter().flatten() {
        let rel = e.path().strip_prefix(from).unwrap();
        let dst = to.join(rel);
        if e.file_type().is_dir() {
            std::fs::create_dir_all(&dst).unwrap();
        } else {
            std::fs::copy(e.path(), &dst).unwrap();
        }
    }
}

/// A tree's files and their bytes.
fn snapshot(root: &Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let mut v: Vec<_> = walkdir::WalkDir::new(root)
        .into_iter()
        .flatten()
        .filter(|e| e.file_type().is_file())
        .map(|e| {
            (
                e.path().strip_prefix(root).unwrap().to_path_buf(),
                std::fs::read(e.path()).unwrap(),
            )
        })
        .collect();
    v.sort();
    v
}

/// The curation tools on a small archive: an audit that finds nothing
/// broken, an import that is a copy of an archived study found as such and
/// quarantined, a pseudonymization of its patient tags, each applied from
/// its manifest and undone back to the byte.
#[test]
fn the_curation_tools_plan_apply_and_undo() {
    let dir = common::target_dir("test_mcp_curation");
    let gen = dir.join("gen");
    let folder = common::fourd_folder(&gen, [0.0, 6.0, 3.0]);
    let (pacs, import) = (dir.join("pacs"), dir.join("import"));
    copy_tree(&folder, &pacs.join("Trial/P01-001/4dct"));
    copy_tree(&folder, &import.join("batch/4dct"));
    let (quarantine, records) = (dir.join("quarantine"), dir.join("records"));
    std::fs::create_dir_all(&quarantine).unwrap();
    let out = dir.join("out");
    std::fs::create_dir_all(&out).unwrap();
    let mut core = Core::new(Config {
        output_dir: Some(out),
        archive: pacs.display().to_string(),
        phi_policy: PhiPolicy::Redact,
        device: "cpu".into(),
        audit_log: false,
        pacs: rust_dicom_station::mcp::config::PacsConfig {
            roots: vec![pacs.clone(), import.clone()],
            quarantine: Some(quarantine.clone()),
            records: Some(records.clone()),
            patient_codes: vec![r"^P01-\d{3}$".into()],
        },
        ..Config::default()
    });

    let audit = call(
        &mut core,
        "audit_folder",
        json!({"path": pacs.join("Trial")}),
    );
    assert!(audit["files"].as_u64().unwrap() > 10, "{audit}");
    assert_eq!(audit["broken"], json!(0), "{audit}");
    // Paths come back under the folders' labels.
    assert!(
        audit["folder"].as_str().unwrap().starts_with("pacs1"),
        "{audit}"
    );

    // The listing: counts per cohort, then a page at a time.
    let summary = call(&mut core, "list_archive", json!({"summary": true}));
    assert_eq!(summary["cohorts"][0]["cohort"], json!("Trial"), "{summary}");
    assert_eq!(summary["cohorts"][0]["patients"], json!(1), "{summary}");
    let page = call(
        &mut core,
        "list_archive",
        json!({"cohort": "Trial", "limit": 1}),
    );
    assert_eq!(
        (page["patients"].clone(), page["listed"].clone()),
        (json!(1), json!(1)),
        "{page}"
    );
    assert!(page.get("next_offset").is_none(), "{page}");

    let before = snapshot(&import);
    let dupes = call(
        &mut core,
        "find_duplicates",
        json!({"source": import, "against": pacs, "quarantine_copies": true, "reason": "test"}),
    );
    assert_eq!(dupes["new"], json!(0), "{dupes}");
    assert!(dupes["identical"].as_u64().unwrap() >= 3, "{dupes}");
    let id = dupes["manifest"]["manifest"].as_str().unwrap().to_string();
    // Planning moved nothing.
    assert_eq!(snapshot(&import), before);
    let applied = call(&mut core, "apply_manifest", json!({"manifest": id}));
    assert_eq!(applied["failed"], json!([]), "{applied}");
    assert!(snapshot(&import).is_empty(), "every copy left the import");
    assert!(
        quarantine.join("batch/4dct").is_dir(),
        "kept below the root's path"
    );
    let undone = call(&mut core, "undo_journal", json!({"manifest": id}));
    assert_eq!(undone["skipped"], json!([]), "{undone}");
    assert_eq!(snapshot(&import), before, "every file back, byte for byte");

    // A manifest is only ever read from the records folder.
    assert!(
        fail(&mut core, "apply_manifest", json!({"manifest": "../x"}))
            .contains("not a manifest id")
    );
    // Nothing outside the [pacs] folders is touched.
    assert!(fail(&mut core, "audit_folder", json!({"path": gen})).contains("outside"));

    let plan = call(
        &mut core,
        "set_patient_identity",
        json!({"paths": [import], "name": "P01-009", "id": "P01-009", "reason": "pseudonymize"}),
    );
    let id = plan["manifest"].as_str().unwrap().to_string();
    assert!(plan["operations"].as_u64().unwrap() > 10, "{plan}");
    let applied = call(&mut core, "apply_manifest", json!({"manifest": id}));
    assert_eq!(applied["failed"], json!([]), "{applied}");
    let any = walkdir::WalkDir::new(&import)
        .into_iter()
        .flatten()
        .find(|e| e.file_type().is_file())
        .unwrap();
    let f = rust_dicom_station::curation::raw::RawFile::read(any.path()).unwrap();
    assert_eq!(
        f.text(dicom_dictionary_std::tags::PATIENT_ID).as_deref(),
        Some("P01-009")
    );
    // Planning the same again finds nothing to do.
    let again = call(
        &mut core,
        "set_patient_identity",
        json!({"paths": [import], "name": "P01-009", "id": "P01-009", "reason": "again"}),
    );
    assert_eq!(again["operations"], json!(0), "{again}");
    call(&mut core, "undo_journal", json!({"manifest": id}));
    assert_eq!(snapshot(&import), before, "the rewrite undone to the byte");
}
