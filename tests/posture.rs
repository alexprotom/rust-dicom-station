//! The posture model against analytic ground truth.
//!
//! The articulated phantom (`gen_test_data::articulated_pair`) is two rigid
//! "bones" joined at a hinge in soft tissue with an organ that grows, and a
//! second state made by a known hinge angle and placed elsewhere in its
//! scanner. Everything a table reports about it is known exactly: the
//! anchor's placement, the lower bone's screw, the joint angle, the organ's
//! volume change. These tests build the model the way the window, the CLI
//! and the MCP tool do (`workflow::posture::build`) and hold it to that.
//!
//! The mathematics on its own (exp / log of SE(3), the flow of a velocity
//! field, the poly-rigid blend) is tested to machine precision in the unit
//! tests of `crates/rds-domain/src/posture/`.
//!
//! Three tests are `#[ignore]`d: the model fitted back onto a known
//! transform of the bundled 4DCT phase (`data-test/`, or `RDS_POSTURE_DATA`
//! naming a CT folder with a structure set); a real pair of one patient in
//! two positions (`RDS_POSTURE_PAIR`, two states separated by `;`, each a
//! folder or `SERIES_DIR::STRUCTURE_SET_FILE` as `posture_cli` takes them,
//! and `RDS_POSTURE_ANCHOR`, a structure on both, else the whole image),
//! held to what any real pair must give - no folding, a consistent inverse,
//! bones rigid away from their joints, bodies that fit; and the live slices
//! on the GPU against the CPU's, with
//!
//! ```text
//! cargo test --release --test posture -- --ignored real
//! RDS_GPU_TESTS=1 cargo test --release --test posture -- --ignored gpu
//! ```
//!
//! No real data is in the repository: the paths come from the environment.

mod common;

use std::sync::Arc;

use rust_dicom_station::gen_test_data::{self, ArticulatedParams};
use rust_dicom_station::loader::{self, LoadedStudy};
use rust_dicom_station::posture::{self, apply, file, Anchor, Mode};
use rust_dicom_station::progress::Progress;
use rust_dicom_station::workflow::posture::{
    build, Bodies, PostureOutcome, PostureRequest, StateInput, WeplBeam,
};

fn states<'a>(pair: &'a [LoadedStudy]) -> Vec<StateInput<'a>> {
    pair.iter()
        .enumerate()
        .map(|(i, s)| StateInput {
            label: ["A", "B", "C"][i].to_string(),
            study: s,
            structure_set: None,
            posture: None,
        })
        .collect()
}

fn request(mode: Mode) -> PostureRequest {
    PostureRequest {
        anchor: Anchor::Structure("BONE_UPPER".into()),
        bodies: Bodies::Bones,
        mode,
        lattice_mm: 6.0,
        analysis_mm: 2.0,
        ..PostureRequest::default()
    }
}

fn run(pair: &[LoadedStudy], mode: Mode) -> PostureOutcome {
    build(&states(pair), &request(mode), &Progress::default()).expect("the model builds")
}

fn body<'a>(o: &'a PostureOutcome, name: &str) -> &'a posture::measure::BodyRow {
    o.tables
        .bodies
        .iter()
        .find(|b| b.name == name)
        .unwrap_or_else(|| panic!("no body {name}"))
}

#[test]
fn the_articulated_phantom_is_recovered() {
    let params = ArticulatedParams::default();
    let pair = gen_test_data::articulated_pair(&params);
    let o = run(&pair, Mode::Diffeomorphic);
    let t = &o.tables;

    // The anchor laid B's upper bone onto A's: the placement, read back.
    // Its centroid's shift is pinned by the whole surface; the placement's
    // turn is about the bone's own long axis, which a box of 12 x 7 voxels
    // pins only to a couple of degrees (a 6 degree roll moves its corners
    // by under a voxel), so that is held loosely.
    let into = &t.states[1].to_anchor;
    let upper_c = rust_dicom_station::geometry::Vec3::new(0.0, 0.0, 52.0);
    let want = params.placement().map(upper_c) - upper_c;
    assert!(
        (into.translation - want).length() < 1.5,
        "anchor shift {:?}, want {want:?}",
        into.translation
    );
    assert!(
        (into.rotation_deg[2] - params.placement_deg[2]).abs() < 3.0
            && into.rotation_deg[0].abs() < 1.0
            && into.rotation_deg[1].abs() < 1.0,
        "anchor rotation {:?}",
        into.rotation_deg
    );
    // Both bodies, the anchor still.
    assert_eq!(o.model.body_names().len(), 2, "{:?}", o.model.body_names());
    let upper = body(&o, "BONE_UPPER");
    assert!(upper.anchor);
    assert!(upper.screw.angle_deg < 0.5, "{}", upper.screw.angle_deg);

    // The lower bone turned on the hinge: angle, axis, no travel.
    let lower = body(&o, "BONE_LOWER");
    assert!(
        (lower.screw.angle_deg - params.angle_deg).abs() < 2.0,
        "lower bone {} deg",
        lower.screw.angle_deg
    );
    assert!(
        lower.screw.axis.x.abs() > 0.99,
        "axis {:?}",
        lower.screw.axis
    );
    assert!(
        lower.screw.travel_mm.abs() < 2.0,
        "travel {}",
        lower.screw.travel_mm
    );
    // The pivot is the hinge (the axis through the origin, along x).
    let pivot = lower.screw.point;
    assert!(pivot.y.hypot(pivot.z) < 4.0, "pivot {pivot:?}");
    // Halfway along, halfway round: the path is a screw.
    let mid = t.nearest(0.5);
    assert!(
        (lower.at[mid].angle_deg - params.angle_deg * t.times[mid]).abs() < 1.5,
        "at t = {}: {} deg",
        t.times[mid],
        lower.at[mid].angle_deg
    );

    // The joint, about RL.
    let joint = t.joints.first().expect("the two bones make a joint");
    let end = joint.at.last().unwrap();
    assert!(
        (end[0].abs() - params.angle_deg).abs() < 2.0,
        "joint {end:?}"
    );
    assert!(end[1].abs() < 2.0 && end[2].abs() < 2.0, "joint {end:?}");

    // Bones keep their shape at every time, and nothing folds.
    assert!(
        lower.max_stretch < 0.02,
        "lower bone stretches {}",
        lower.max_stretch
    );
    assert!(
        t.model.jacobian_min > 0.0,
        "Jacobian {}",
        t.model.jacobian_min
    );
    assert_eq!(t.model.folded_fraction, 0.0);
    // The way back undoes the way there.
    assert!(
        t.model.inverse_mm[1][1] < 0.5,
        "inverse {:?}",
        t.model.inverse_mm
    );

    // The organ grew as it was told to (contoured volumes), and the model
    // carries the lower bone onto its contour on B.
    let organ = t.structures.iter().find(|s| s.name == "ORGAN").unwrap();
    let want = params.organ_cm3();
    let (dv, _) = organ.volume_change();
    assert!(
        (dv - (want[1] - want[0])).abs() < 0.35 * (want[1] - want[0]),
        "organ change {dv} cm3, want {}",
        want[1] - want[0]
    );
    assert!(!organ.used);
    // The bones keep their volume as contoured: the phantom's own check.
    for name in ["BONE_UPPER", "BONE_LOWER"] {
        let b = t.structures.iter().find(|s| s.name == name).unwrap();
        let (_, pct) = b.volume_change();
        assert!(pct.abs() < 5.0, "{name} changes by {pct} %");
    }
    // The anchor bone does not move or stretch.
    assert!(
        upper.max_stretch < 0.02,
        "upper bone stretches {}",
        upper.max_stretch
    );
    let lb = t
        .structures
        .iter()
        .find(|s| s.name == "BONE_LOWER")
        .unwrap();
    let check = lb.check.expect("a model check");
    assert!(check.dice > 0.8, "lower bone carried: Dice {}", check.dice);
    assert!(lb.used);

    // The CSV names every table.
    let csv = t.csv();
    for part in [
        "States",
        "Structures",
        "Bones and joints",
        "Model",
        "BONE_LOWER",
    ] {
        assert!(csv.contains(part), "no {part} in the CSV");
    }
}

#[test]
fn the_linear_path_shares_the_end_points_and_shrinks_the_turning_bone() {
    let params = ArticulatedParams::default();
    let pair = gen_test_data::articulated_pair(&params);
    let diffeo = run(&pair, Mode::Diffeomorphic);
    let linear = run(&pair, Mode::Linear);
    // The same end point.
    let p = rust_dicom_station::geometry::Vec3::new(0.0, 0.0, -60.0);
    let a = diffeo.model.frame(1.0).forward.map(p);
    let b = linear.model.frame(1.0).forward.map(p);
    assert!((a - b).length() < 0.5, "{a:?} vs {b:?}");
    // On the way, the chord: the bone shrinks, which the screw never does.
    let dl = body(&diffeo, "BONE_LOWER").max_stretch;
    let ll = body(&linear, "BONE_LOWER").max_stretch;
    assert!(
        ll > 0.04 && ll > 2.0 * dl,
        "linear {ll}, diffeomorphic {dl}"
    );
    assert_eq!(linear.tables.model.mode, Mode::Linear);
}

#[test]
fn a_model_file_reads_back_the_same_path() {
    let pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    let o = run(&pair, Mode::Diffeomorphic);
    let dir = common::target_dir("posture-file");
    let path = dir.join(format!("model.{}", file::EXTENSION));
    file::write(&path, &o.model, &o.occupancy).unwrap();
    let back = file::read(&path).unwrap();
    assert_eq!(back.states.len(), 2);
    assert_eq!(back.anchor, o.model.anchor);
    assert_eq!(back.body_names(), o.model.body_names());
    let f0 = o.model.frame(0.6).forward;
    let f1 = back.frame(0.6).forward;
    let worst =
        f0.d.iter()
            .zip(&f1.d)
            .map(|(x, y)| (*x - *y).length())
            .fold(0.0, f64::max);
    assert!(worst < 1e-6, "{worst} mm apart");
    // Reopened onto the same states, the tables come back without a fit.
    let again = rust_dicom_station::workflow::posture::reopen(
        back,
        &states(&pair),
        &request(Mode::Diffeomorphic),
        &Progress::default(),
    )
    .unwrap();
    let a = body(&o, "BONE_LOWER").screw.angle_deg;
    let b = body(&again, "BONE_LOWER").screw.angle_deg;
    assert!((a - b).abs() < 0.05, "{a} vs {b} deg");
    assert_eq!(again.tables.structures.len(), o.tables.structures.len());
}

#[test]
fn the_cross_fade_lands_on_each_scan_and_key_frames_fit_the_budget() {
    let pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    let o = run(&pair, Mode::Diffeomorphic);
    let imgs: Vec<Arc<_>> = pair.iter().map(|s| s.volume.clone()).collect();
    let grid = o.model.grid.clone();
    let at0 = apply::render(
        &o.model,
        &imgs,
        &o.model.frame(0.0),
        apply::Show::CrossFade,
        &grid,
    )
    .unwrap();
    // At t = 0 the cross-fade is A itself.
    let differ = at0
        .data
        .iter()
        .zip(&pair[0].volume.data)
        .filter(|(a, b)| (**a - **b).abs() > 2)
        .count();
    assert!(
        differ * 1000 < at0.data.len(),
        "{differ} voxels differ at t = 0"
    );
    // At t = 1 the lower bone of B moved back... is where B's is in the
    // anchor frame: compare with B resampled through the anchor alone.
    let at1 = apply::render(
        &o.model,
        &imgs,
        &o.model.frame(1.0),
        apply::Show::CrossFade,
        &grid,
    )
    .unwrap();
    let g = o.model.to_state[1];
    let b_in_a = apply::resample(&pair[1].volume, &grid, |y| g.map(y));
    let bone = |v: &rust_dicom_station::volume::Volume| v.data.iter().filter(|&&x| x > 400).count();
    let both = at1
        .data
        .iter()
        .zip(&b_in_a.data)
        .filter(|(a, b)| **a > 400 && **b > 400)
        .count();
    let dice = 2.0 * both as f64 / (bone(&at1) + bone(&b_in_a)) as f64;
    assert!(dice > 0.8, "bone at t = 1 against B: Dice {dice}");
    // Key frames on a working grid within the budget.
    let budget = 4 << 20;
    let wg = apply::working_grid(&grid, 9, budget);
    assert!(wg.dims.iter().product::<usize>() * 2 * 9 <= budget);
    let kf = apply::key_frames(
        &o.model,
        &imgs,
        9,
        apply::Show::StartForward,
        &wg,
        &apply::Extras {
            dose: None,
            jacobian: true,
        },
        &Progress::default(),
    )
    .unwrap();
    assert!(kf[4].extras.jacobian.is_some());
    assert_eq!(kf.len(), 9);
    assert!((kf[8].t - 1.0).abs() < 1e-12);
    // The structures follow: the lower bone's contour carried to the end.
    let ss = &pair[0].structure_sets[0];
    let carried = apply::carry_structure_set(ss, &kf[8].forward, "t = 1".into());
    assert_eq!(carried.rois.len(), ss.rois.len());
}

#[test]
fn the_phantom_survives_a_dicom_round_trip() {
    let dir = common::target_dir("posture-dicom");
    let params = ArticulatedParams::default();
    let folders = gen_test_data::generate_articulated(&dir, &params, &Progress::default()).unwrap();
    let pair: Vec<LoadedStudy> = folders
        .iter()
        .map(|f| loader::load_directory(f, &Progress::default()).expect("the state loads"))
        .collect();
    for s in &pair {
        assert!(s.has_volume());
        let names: Vec<&str> = s.structure_sets[0]
            .rois
            .iter()
            .map(|r| r.name.as_str())
            .collect();
        for n in ["BODY", "BONE_UPPER", "BONE_LOWER", "ORGAN"] {
            assert!(names.contains(&n), "{n} missing: {names:?}");
        }
    }
    let o = run(&pair, Mode::Diffeomorphic);
    let lower = body(&o, "BONE_LOWER");
    assert!(
        (lower.screw.angle_deg - params.angle_deg).abs() < 2.0,
        "{} deg after the round trip",
        lower.screw.angle_deg
    );
}

#[test]
fn a_chain_of_three_states_runs_over_two_units_of_time() {
    let a = ArticulatedParams {
        angle_deg: 20.0,
        ..ArticulatedParams::default()
    };
    let b = ArticulatedParams::default();
    let first = gen_test_data::articulated_pair(&a);
    let second = gen_test_data::articulated_pair(&b);
    let chain = [first[0].clone(), first[1].clone(), second[1].clone()];
    let mut st = states(&chain);
    for (s, p) in st.iter_mut().zip([0.0, 20.0, 40.0]) {
        s.posture = Some(p);
    }
    let o = build(&st, &request(Mode::Diffeomorphic), &Progress::default()).unwrap();
    assert_eq!(o.model.segments.len(), 2);
    assert_eq!(o.model.span(), 2.0);
    assert_eq!(o.model.param_at(1.5), Some(30.0));
    assert_eq!(o.model.time_of_param(10.0), Some(0.5));
    let lower = body(&o, "BONE_LOWER");
    assert!(
        (lower.screw.angle_deg - 40.0).abs() < 2.5,
        "{}",
        lower.screw.angle_deg
    );
    let at1 = lower.at[o.tables.nearest(1.0)].angle_deg;
    assert!((at1 - 20.0).abs() < 2.0, "at the middle state: {at1}");
}

/// The three planes on screen are the volume's planes, to the bit: the
/// live slices and the exact frame never disagree.
#[test]
fn the_live_planes_are_the_rendered_volume_s_planes() {
    let pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    let o = run(&pair, Mode::Diffeomorphic);
    let imgs: Vec<Arc<_>> = pair.iter().map(|s| s.volume.clone()).collect();
    let grid = o.model.grid.clone();
    let frame = o.model.frame(0.37);
    let planes = [
        apply::Plane {
            axis: 2,
            index: grid.dims[2] / 2,
        },
        apply::Plane {
            axis: 0,
            index: grid.dims[0] / 3,
        },
        apply::Plane {
            axis: 1,
            index: grid.dims[1] / 2 + 3,
        },
    ];
    for show in apply::Show::ALL {
        let full = apply::render(&o.model, &imgs, &frame, show, &grid).unwrap();
        let vals = apply::render_planes(&o.model, &imgs, &frame, show, &grid, &planes).unwrap();
        // Written into a blank volume on the grid, the planes are the
        // full volume's.
        let mut canvas = (*pair[0].volume).clone();
        canvas.data.iter_mut().for_each(|v| *v = i16::MIN);
        apply::write_planes(&mut canvas, &planes, &vals);
        let [nx, ny, _] = grid.dims;
        for pl in &planes {
            let [nu, nv] = pl.size(&grid);
            for v in 0..nv {
                for u in 0..nu {
                    let [i, j, k] = pl.voxel(u, v);
                    let at = k * nx * ny + j * nx + i;
                    assert_eq!(
                        canvas.data[at], full.data[at],
                        "{show:?} plane {pl:?} at ({i}, {j}, {k})"
                    );
                }
            }
        }
    }
}

/// The device, when `RDS_GPU_TESTS` asks for the GPU tests.
#[cfg(feature = "gpu")]
fn gpu() -> Option<rust_dicom_station::nn::device::GpuContext> {
    std::env::var_os("RDS_GPU_TESTS")?;
    Some(
        rust_dicom_station::nn::device::GpuContext::try_new()
            .expect("RDS_GPU_TESTS is set but no GPU opens"),
    )
}

/// The live slices on the GPU against the CPU's: the same pixels to a
/// fraction of a grey level, but for the odd pixel where a pull-back lands
/// within single-precision rounding of a scan's edge.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "needs a GPU and RDS_GPU_TESTS"]
fn gpu_slices_agree_with_the_cpu() {
    use rust_dicom_station::posture::gpu::GpuSlicer;
    let Some(ctx) = gpu() else { return };
    let pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    let o = run(&pair, Mode::Diffeomorphic);
    let imgs: Vec<Arc<_>> = pair.iter().map(|s| s.volume.clone()).collect();
    let slicer = GpuSlicer::new(&ctx, &imgs).unwrap();
    let grid = o.model.grid.clone();
    let planes: Vec<apply::Plane> = (0..3)
        .map(|axis| apply::Plane {
            axis,
            index: grid.dims[axis] / 2 + axis,
        })
        .collect();
    for t in [0.0, 0.37, 1.0] {
        let frame = o.model.frame(t);
        for show in apply::Show::ALL {
            let cpu = apply::render_planes(&o.model, &imgs, &frame, show, &grid, &planes).unwrap();
            let got = slicer
                .render_planes(&o.model, &frame, show, &grid, &planes)
                .unwrap();
            assert_eq!(got.len(), cpu.len());
            let (mut n, mut off, mut sum) = (0usize, 0usize, 0.0f64);
            for (a, b) in cpu.iter().zip(&got) {
                assert_eq!(a.len(), b.len());
                for (x, y) in a.iter().zip(b) {
                    let d = (x - y).abs() as f64;
                    n += 1;
                    sum += d;
                    if d > 1.0 {
                        off += 1;
                    }
                }
            }
            assert!(
                off * 500 < n && sum / (n as f64) < 0.1,
                "t {t} {show:?}: {off} of {n} pixels more than one grey level apart, mean {}",
                sum / n as f64
            );
        }
    }
}

/// A chain whose two steps turn at different rates: on curves, the lower
/// bone's angular speed is the same either side of the middle state; as
/// two screws it jumps from one rate to the other. The states are where
/// they were either way, and the bone stays rigid on its curve.
#[test]
fn a_chain_turns_smoothly_through_its_middle_state() {
    let ten = ArticulatedParams {
        angle_deg: 10.0,
        ..ArticulatedParams::default()
    };
    let forty = ArticulatedParams::default();
    let first = gen_test_data::articulated_pair(&ten);
    let second = gen_test_data::articulated_pair(&forty);
    let chain = [first[0].clone(), first[1].clone(), second[1].clone()];
    let smooth = build(
        &states(&chain),
        &request(Mode::Diffeomorphic),
        &Progress::default(),
    )
    .expect("the smooth chain builds");
    let mut req = request(Mode::Diffeomorphic);
    req.smooth_chain = false;
    let plain = build(&states(&chain), &req, &Progress::default()).expect("the plain chain builds");
    assert!(smooth.model.segments.iter().all(|s| s.curves.is_some()));
    assert!(plain.model.segments.iter().all(|s| s.curves.is_none()));
    let speed = |m: &posture::PostureModel, a: f64, b: f64| -> f64 {
        let ga = m.body_pose("BONE_LOWER", a).unwrap();
        let gb = m.body_pose("BONE_LOWER", b).unwrap();
        ga.inverse().then(&gb).angle_deg() / (b - a)
    };
    let h = 0.02;
    let (before, after) = (
        speed(&smooth.model, 1.0 - h, 1.0),
        speed(&smooth.model, 1.0, 1.0 + h),
    );
    assert!(
        (before - after).abs() < 0.1 * before.max(after),
        "smooth: {before:.2} then {after:.2} deg per unit of time"
    );
    let (pb, pa) = (
        speed(&plain.model, 1.0 - h, 1.0),
        speed(&plain.model, 1.0, 1.0 + h),
    );
    assert!(
        pa > 2.0 * pb,
        "two screws: {pb:.2} then {pa:.2} deg per unit"
    );
    // The same poses at the states.
    let p = rust_dicom_station::geometry::Vec3::new(0.0, 0.0, -60.0);
    for t in [1.0, 2.0] {
        let a = smooth.model.body_pose("BONE_LOWER", t).unwrap().map(p);
        let b = plain.model.body_pose("BONE_LOWER", t).unwrap().map(p);
        assert!((a - b).length() < 1e-6, "t {t}: {a:?} vs {b:?}");
        let f = smooth.model.frame(t).forward.map(p);
        assert!((f - a).length() < 0.05, "t {t}: field {f:?}, pose {a:?}");
    }
    // Inside the bone the field moves it as its curve says, between the
    // states too, and the bone keeps its shape.
    for t in [0.5, 1.5] {
        let want = smooth.model.body_pose("BONE_LOWER", t).unwrap().map(p);
        let got = smooth.model.frame(t).forward.map(p);
        assert!((got - want).length() < 0.05, "t {t}: {got:?} vs {want:?}");
    }
    assert!(
        body(&smooth, "BONE_LOWER").max_stretch < 0.02,
        "{}",
        body(&smooth, "BONE_LOWER").max_stretch
    );
    assert!(smooth
        .model
        .provenance
        .iter()
        .any(|l| l.contains("cubic curve")));
    // A model file keeps the curves.
    let dir = common::target_dir("posture-chain-file");
    let path = dir.join(format!("chain.{}", file::EXTENSION));
    file::write(&path, &smooth.model, &smooth.occupancy).unwrap();
    let back = file::read(&path).unwrap();
    let a = smooth.model.frame(0.5).forward.map(p);
    let b = back.frame(0.5).forward.map(p);
    assert!((a - b).length() < 1e-6, "read back: {a:?} vs {b:?}");
}

/// The WEPL to the organ along a beam from the front: its depth in the
/// phantom, organ and soft tissue, on each state.
#[test]
fn the_wepl_to_the_organ_is_its_depth_in_water() {
    use rust_dicom_station::sct::eval::Hlut;
    let params = ArticulatedParams::default();
    let pair = gen_test_data::articulated_pair(&params);
    let mut req = request(Mode::Diffeomorphic);
    req.wepl = Some(WeplBeam {
        gantry_deg: 0.0,
        couch_deg: 0.0,
        hlut: None,
    });
    let o = build(&states(&pair), &req, &Progress::default()).unwrap();
    let organ = o
        .tables
        .structures
        .iter()
        .find(|s| s.name == "ORGAN")
        .unwrap();
    assert_eq!(organ.wepl_mm.len(), o.tables.times.len());
    // Gantry 0, head first supine: the beam enters the front. From the
    // organ's centre (27 mm right of the axis) the ray crosses the organ's
    // radius (10 HU) and then soft tissue (40 HU) to the capsule's surface.
    let h = Hlut::default();
    let surface = (gen_test_data::ART_BODY_R.powi(2) - 27f64.powi(2)).sqrt();
    let want = |r: f64| r * h.rsp(10.0) + (surface - r) * h.rsp(40.0);
    let (first, last) = (organ.wepl_mm[0], *organ.wepl_mm.last().unwrap());
    let [ra, rb] = params.organ_r;
    assert!(
        (first - want(ra)).abs() < 1.5,
        "first state {first:.2} mm, want {:.2}",
        want(ra)
    );
    assert!(
        (last - want(rb)).abs() < 1.5,
        "last state {last:.2} mm, want {:.2}",
        want(rb)
    );
    assert!(o
        .tables
        .model
        .beam
        .as_deref()
        .is_some_and(|b| b.contains("gantry 0")));
    assert!(o.tables.csv().contains("WEPL"));
}

/// A CT folder with its structure set: `RDS_POSTURE_DATA`, else the
/// bundled phase folder, else - in the TCIA download's layout, where the
/// structure sets sit beside the phase folders - phase 0 and its set copied
/// into a folder of their own under `target/`.
fn real_data() -> std::path::PathBuf {
    use std::path::PathBuf;
    if let Ok(d) = std::env::var("RDS_POSTURE_DATA") {
        return PathBuf::from(d);
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data-test");
    let old = root.join("lung_p1_4DCT_phase_000");
    if old.exists() {
        return old;
    }
    let tcia = root.join("TCIA_4D-LUNG/P102/4DFBCT+RTS");
    let out = common::target_dir("posture-real");
    let set = tcia.join("RS_RTS__0.0_A.dcm");
    if set.exists() && !out.join("RS_RTS__0.0_A.dcm").exists() {
        for e in std::fs::read_dir(tcia.join("1_CT_4DFBCT__Gated__0.0_A")).unwrap() {
            let e = e.unwrap();
            std::fs::copy(e.path(), out.join(e.file_name())).unwrap();
        }
        std::fs::copy(&set, out.join("RS_RTS__0.0_A.dcm")).unwrap();
    }
    out
}

/// A real pair of one patient in two positions (supine and upright, say):
/// no ground truth, but what any model of it must be - invertible all the
/// way (no fold, the way back undoing the way there), every rigid body
/// fitting its two contours and staying rigid away from its joints, the
/// anchor still. Prints the tables' main lines.
#[test]
#[ignore = "needs RDS_POSTURE_PAIR: two states of one patient"]
fn real_pair_reads_a_plausible_posture() {
    let Ok(pair) = std::env::var("RDS_POSTURE_PAIR") else {
        eprintln!("RDS_POSTURE_PAIR is not set");
        return;
    };
    let specs: Vec<&str> = pair.split(';').filter(|s| !s.trim().is_empty()).collect();
    assert!(
        specs.len() >= 2,
        "RDS_POSTURE_PAIR names two states or more"
    );
    let studies: Vec<LoadedStudy> = specs
        .iter()
        .map(|s| {
            rust_dicom_station::workflow::posture::load_state(s.trim(), &Progress::default())
                .expect("a state loads")
        })
        .collect();
    let anchor = std::env::var("RDS_POSTURE_ANCHOR")
        .map(|a| Anchor::parse(&a))
        .unwrap_or(Anchor::Image);
    let req = PostureRequest {
        anchor: anchor.clone(),
        bodies: Bodies::Bones,
        wepl: Some(WeplBeam {
            gantry_deg: 90.0,
            couch_deg: 0.0,
            hlut: None,
        }),
        ..PostureRequest::default()
    };
    let t0 = std::time::Instant::now();
    let o = build(&states(&studies), &req, &Progress::default()).expect("the model builds");
    let secs = t0.elapsed().as_secs_f64();
    let t = &o.tables;
    eprintln!("built in {secs:.1} s; {} warning(s)", o.warnings.len());
    for b in &t.bodies {
        eprintln!(
            "  {:<20} {:6.2} deg  fit {:.2} mm  stretch max {:.3}, p95 off the joints {:.3}",
            b.name, b.screw.angle_deg, b.fit_mean_mm, b.max_stretch, b.stretch_p95
        );
    }
    for j in &t.joints {
        let e = j.at.last().copied().unwrap_or_default();
        eprintln!(
            "  joint {}: {:.1} {:.1} {:.1} deg",
            j.name, e[0], e[1], e[2]
        );
    }
    let m = &t.model;
    eprintln!(
        "  Jacobian min {:.3}, folded {}, inverse end max {:.2} mm p95 {:.3} mm",
        m.jacobian_min, m.folded_fraction, m.inverse_mm[1][0], m.inverse_mm[1][1]
    );
    assert!(t.bodies.len() >= 2, "{} bodies", t.bodies.len());
    assert!(
        m.jacobian_min > 0.0 && m.folded_fraction == 0.0,
        "the path folds"
    );
    assert!(
        m.inverse_mm[1][1] < 0.5,
        "inverse p95 {}",
        m.inverse_mm[1][1]
    );
    for b in &t.bodies {
        if b.anchor {
            assert!(b.screw.angle_deg < 0.5, "the anchor turned");
            continue;
        }
        assert!(
            b.fit_mean_mm <= posture::fit::POOR_FIT_MM,
            "{}: fit {} mm",
            b.name,
            b.fit_mean_mm
        );
        assert!(
            b.stretch_p95 < 0.15,
            "{}: stretch {} off the joints",
            b.name,
            b.stretch_p95
        );
        let row = t.structures.iter().find(|s| s.name == b.name).unwrap();
        let check = row.check.expect("a model check");
        assert!(check.dice > 0.75, "{}: carried Dice {}", b.name, check.dice);
    }
    // The WEPL column reads a depth for every structure the image holds.
    assert!(t
        .structures
        .iter()
        .any(|s| s.wepl_mm.first().is_some_and(|w| *w > 0.0)));
}

/// The model fitted back onto a known rigid motion of a real CT: the
/// simulator moves the whole study, every structure moves with it, and the
/// model's bodies must each read the motion back.
#[test]
#[ignore = "needs the bundled 4DCT (data-test/) or RDS_POSTURE_DATA"]
fn real_anatomy_reads_back_a_known_transform() {
    use rust_dicom_station::simulate::{generate_transformed_study, SimParams};
    let dir = real_data();
    let a = loader::load_directory(&dir, &Progress::default()).expect("data");
    let params = SimParams {
        translation: [8.0, -6.0, 4.0],
        rotation_deg: [0.0, 0.0, 3.0],
        ..SimParams::default()
    };
    let b = generate_transformed_study(&a, &params, &Progress::default());
    // The three largest structures of ten slices or more: one drawn on a
    // single slice (a carina mark) has no rotation to read back, and a
    // thin tube along the turn's axis (the cord) hides a turn about it.
    let area = |r: &rust_dicom_station::rtstruct::Roi| -> f64 {
        r.contours
            .iter()
            .map(|c| {
                let p = &c.points;
                (0..p.len())
                    .map(|i| {
                        let (a, b) = (p[i], p[(i + 1) % p.len()]);
                        a.x * b.y - b.x * a.y
                    })
                    .sum::<f64>()
                    .abs()
                    * 0.5
            })
            .sum()
    };
    let mut rois: Vec<&rust_dicom_station::rtstruct::Roi> = a.structure_sets[0]
        .rois
        .iter()
        .filter(|r| !r.is_poi() && r.contours.len() >= 10)
        .collect();
    rois.sort_by(|x, y| area(y).total_cmp(&area(x)));
    let names: Vec<String> = rois.iter().take(3).map(|r| r.name.clone()).collect();
    assert_eq!(names.len(), 3, "three structures of ten slices or more");
    let pair = [a, b];
    let req = PostureRequest {
        anchor: Anchor::Scanner,
        bodies: Bodies::Named(names),
        analysis_mm: 3.0,
        lattice_mm: 8.0,
        ..PostureRequest::default()
    };
    let o = build(&states(&pair), &req, &Progress::default()).unwrap();
    for b in &o.tables.bodies {
        assert!(
            (b.screw.angle_deg - 3.0).abs() < 0.7,
            "{}: {} deg",
            b.name,
            b.screw.angle_deg
        );
    }
}

/// *Save GIF* of the posture window, headless (`posture::film`): the
/// phantom's path as an animated GIF, decoded back - one frame per time of
/// the run (there and back too), the size the layout gives (the three
/// planes side by side, or one alone), the delay asked for, structure
/// outlines in colour over the grey, the frames moving with the hinge, and
/// the same file again when written again.
#[test]
fn the_path_is_written_as_a_gif_that_decodes_back() {
    use image::codecs::gif::GifDecoder;
    use image::{AnimationDecoder, ImageDecoder};
    use rust_dicom_station::posture::film::{self, FilmParams, FilmViews};
    use rust_dicom_station::volume::ViewPlane;

    let pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    let o = run(&pair, Mode::Diffeomorphic);
    let imgs: Vec<Arc<_>> = pair.iter().map(|s| s.volume.clone()).collect();
    let dir = common::target_dir("test-posture-gif");
    let grid = &o.model.grid;
    for (views, bounce, frames, width) in [
        (FilmViews::All, false, 5, 300),
        (FilmViews::One(ViewPlane::Sagittal), true, 4, 160),
    ] {
        let mut fp = FilmParams::centred(grid, apply::Show::CrossFade, pair[0].default_window);
        fp.views = views;
        fp.bounce = bounce;
        fp.frames = frames;
        fp.width = width;
        fp.fps = 10.0;
        let path = dir.join(format!("film_{}.gif", views.planes().len()));
        let write = || {
            film::write_gif(
                &path,
                &o.model,
                &imgs,
                None,
                pair[0].structure_sets.first(),
                None,
                &fp,
                &Progress::default(),
            )
            .expect("the GIF is written")
        };
        let s = write();
        let times = film::film_times(o.model.span(), frames, bounce).len();
        assert_eq!(s.frames, times);
        assert_eq!([s.width, s.height], film::film_size(grid, &fp, false));
        assert!(!s.scene, "no scene was given");
        assert_eq!(s.width, width, "the width asked for");
        assert!(!s.gpu, "no slicer was given");

        let file = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
        let dec = GifDecoder::new(file).expect("a GIF");
        assert_eq!(dec.dimensions(), (s.width as u32, s.height as u32));
        let decoded = dec.into_frames().collect_frames().expect("its frames");
        assert_eq!(decoded.len(), times, "{views:?}");
        for f in &decoded {
            assert_eq!(f.buffer().dimensions(), (s.width as u32, s.height as u32));
            let (num, den) = f.delay().numer_denom_ms();
            assert_eq!(num / den.max(1), 100, "10 frames a second");
        }
        let first = decoded[0].buffer();
        let middle = decoded[frames / 2].buffer();
        assert_ne!(first.as_raw(), middle.as_raw(), "the hinge turns");
        assert!(
            first.pixels().any(|p| p[0] != p[1] || p[1] != p[2]),
            "no structure outline in colour"
        );
        assert!(
            first
                .pixels()
                .filter(|p| p[0] == p[1] && p[1] == p[2])
                .count()
                > (s.width * s.height) / 2,
            "the image is grey"
        );
        let bytes = std::fs::read(&path).unwrap();
        write();
        assert_eq!(bytes, std::fs::read(&path).unwrap(), "made twice, the same");
    }
}

/// *Save GIF* with the rest of the window (`posture::film`): all views with
/// the 3D scene under the planes and the displacement arrows over them;
/// the sagittal plane alone with the deformed grid; the 3D scene alone.
/// Each has one frame per time and the size its layout gives; the arrows
/// are drawn in colour where the tissue has moved and nowhere at the first
/// state, where nothing has; the scene shows the surfaces and moves with
/// the hinge; the same film twice is the same file.
#[test]
fn the_gif_carries_the_scene_the_field_and_any_one_view() {
    use image::codecs::gif::GifDecoder;
    use image::{AnimationDecoder, RgbaImage};
    use rust_dicom_station::posture::film::{self, FieldOverlay, FilmParams, FilmScene, FilmViews};
    use rust_dicom_station::registration::dvf::FieldStyle;
    use rust_dicom_station::volume::ViewPlane;

    let pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    let o = run(&pair, Mode::Diffeomorphic);
    let imgs: Vec<Arc<_>> = pair.iter().map(|s| s.volume.clone()).collect();
    let dir = common::target_dir("test-posture-gif-more");
    let grid = &o.model.grid;
    let set = pair[0]
        .structure_sets
        .first()
        .expect("the phantom's structures");
    let meshes = rust_dicom_station::mesh3d::build_meshes(set, &Progress::default());
    assert!(!meshes.is_empty(), "the phantom's structures have surfaces");
    let scene = FilmScene::new(Arc::new(meshes));
    let decode = |path: &std::path::Path| -> Vec<RgbaImage> {
        let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        GifDecoder::new(file)
            .expect("a GIF")
            .into_frames()
            .collect_frames()
            .expect("its frames")
            .into_iter()
            .map(|f| f.into_buffer())
            .collect()
    };
    let write = |name: &str, fp: &FilmParams, with_scene: bool| {
        let path = dir.join(name);
        let s = film::write_gif(
            &path,
            &o.model,
            &imgs,
            None,
            Some(set),
            with_scene.then_some(&scene),
            fp,
            &Progress::default(),
        )
        .expect("the GIF is written");
        (path, s)
    };
    let colored = |p: &image::Rgba<u8>| p[0] != p[1] || p[1] != p[2];

    // All views, the scene under the planes, the arrows over them.
    let mut fp = FilmParams::centred(grid, apply::Show::StartForward, pair[0].default_window);
    fp.frames = 4;
    fp.width = 300;
    fp.cell_aspect = Some(1.2);
    fp.scene_aspect = Some(3.0);
    fp.field = Some(FieldOverlay {
        spacing_mm: 6.0,
        ..FieldOverlay::default()
    });
    let (path, s) = write("all_arrows.gif", &fp, true);
    assert!(s.scene, "the scene is in the film");
    assert_eq!(s.frames, 4);
    assert_eq!([s.width, s.height], film::film_size(grid, &fp, true));
    let planes_h = film::film_size(grid, &fp, false)[1];
    assert_eq!(
        s.height,
        planes_h + 2 + 100,
        "the scene's row: 300 / 3.0 under a gap"
    );
    let with = decode(&path);
    assert_eq!(with.len(), 4);
    assert!(with
        .iter()
        .all(|f| f.dimensions() == (s.width as u32, s.height as u32)));
    // The scene's row has the surfaces, in colour, and they move.
    let scene_px = |f: &RgbaImage| -> Vec<[u8; 4]> {
        (planes_h as u32 + 2..f.height())
            .flat_map(|y| (0..f.width()).map(move |x| (x, y)))
            .map(|(x, y)| f.get_pixel(x, y).0)
            .collect()
    };
    let lit = scene_px(&with[0])
        .iter()
        .filter(|p| p[..3] != [0, 0, 0])
        .count();
    assert!(lit > 200, "{lit} pixels of surface in the scene");
    assert_ne!(
        scene_px(&with[0]),
        scene_px(&with[3]),
        "the hinge turns in 3D"
    );
    // The arrows: the coloured pixels over the planes that the same film
    // without them does not have (the two palettes hold different greys,
    // so the greys are not compared).
    let mut bare = fp.clone();
    bare.field = None;
    let (bare_path, _) = write("all_bare.gif", &bare, true);
    let without = decode(&bare_path);
    let colored_on_planes = |f: &RgbaImage| {
        f.rows()
            .take(planes_h)
            .flatten()
            .filter(|p| colored(p))
            .count()
    };
    assert_eq!(
        colored_on_planes(&with[0]),
        colored_on_planes(&without[0]),
        "no arrow at the first state: nothing has moved"
    );
    let arrows = colored_on_planes(&with[3]) as i64 - colored_on_planes(&without[3]) as i64;
    assert!(arrows > 50, "{arrows} arrow pixels at the end");
    let bytes = std::fs::read(&path).unwrap();
    write("all_arrows.gif", &fp, true);
    assert_eq!(bytes, std::fs::read(&path).unwrap(), "made twice, the same");

    // The sagittal plane alone, the deformed grid over it: the plane's own
    // shape at the width asked for, and no scene even when one is given.
    let mut fp = FilmParams::centred(grid, apply::Show::CrossFade, pair[0].default_window);
    fp.views = FilmViews::One(ViewPlane::Sagittal);
    fp.frames = 3;
    fp.width = 160;
    fp.field = Some(FieldOverlay {
        style: FieldStyle::Grid,
        ..FieldOverlay::default()
    });
    let (path, s) = write("sagittal_grid.gif", &fp, true);
    assert!(!s.scene);
    let tall = (160.0 * grid.dims[2] as f64 * grid.spacing[2]
        / (grid.dims[1] as f64 * grid.spacing[1]))
        .round() as usize;
    assert_eq!([s.width, s.height], [160, tall.clamp(16, 4096)]);
    assert_eq!([s.width, s.height], film::film_size(grid, &fp, true));
    let frames = decode(&path);
    assert_eq!(frames.len(), 3);
    let mut bare = fp.clone();
    bare.field = None;
    let (bare_path, _) = write("sagittal_bare.gif", &bare, true);
    let count = |f: &RgbaImage| f.pixels().filter(|p| colored(p)).count();
    assert!(
        count(&frames[2]) > count(&decode(&bare_path)[2]),
        "the grid's lines in colour"
    );

    // The 3D scene alone.
    let mut fp = FilmParams::centred(grid, apply::Show::StartForward, pair[0].default_window);
    fp.views = FilmViews::Scene;
    fp.frames = 3;
    fp.bounce = true;
    fp.width = 200;
    fp.scene_aspect = Some(2.0);
    let (path, s) = write("scene.gif", &fp, true);
    assert!(s.scene);
    assert_eq!([s.width, s.height], [200, 100]);
    let frames = decode(&path);
    assert_eq!(frames.len(), 4, "there and back: 0, 1/2, 1, 1/2");
    assert_ne!(frames[0].as_raw(), frames[2].as_raw(), "the hinge turns");
    assert_eq!(
        frames[1].as_raw(),
        frames[3].as_raw(),
        "half way, both ways"
    );
    // Without a scene there is nothing to film.
    let none = film::write_gif(
        &dir.join("no_scene.gif"),
        &o.model,
        &imgs,
        None,
        Some(set),
        None,
        &fp,
        &Progress::default(),
    );
    assert!(none.is_err(), "a 3D film with no surfaces");
    assert!(!dir.join("no_scene.gif").exists(), "and no file left");
}

/// *Auto* on the phantom: no sacrum and no vertebra, so one of the two
/// bones every scan sees whole is held still; whichever it is, the joint
/// between the two reads the hinge's angle, and the verdict is not poor.
#[test]
fn the_auto_anchor_holds_a_bone_both_scans_see_whole() {
    let params = ArticulatedParams::default();
    let pair = gen_test_data::articulated_pair(&params);
    let mut req = request(Mode::Diffeomorphic);
    req.anchor = Anchor::Auto;
    let o = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
    match &o.model.anchor {
        Anchor::Structure(s) => assert!(s.starts_with("BONE_"), "anchor {s}"),
        a => panic!("Auto resolved to {a:?}"),
    }
    assert!(
        o.model
            .provenance
            .iter()
            .any(|l| l.starts_with("anchor chosen")),
        "{:?}",
        o.model.provenance
    );
    let joint = o.tables.joints.first().expect("the two bones make a joint");
    let end = joint.at.last().unwrap();
    assert!(
        (end[0].abs() - params.angle_deg).abs() < 2.0,
        "joint {end:?}"
    );
    let v = o.tables.verdict();
    assert_ne!(v.level, posture::measure::Level::Poor, "{v:?}");
}

/// The residual on top of the bones keeps the path a deformation: nothing
/// folds, the way back still finds the way there, the bones stay rigid, and
/// the organ that grows lands on its contour no worse than without it.
#[test]
fn the_residual_does_not_fold_and_keeps_the_bones() {
    let params = ArticulatedParams::default();
    let pair = gen_test_data::articulated_pair(&params);
    let plain = run(&pair, Mode::Diffeomorphic);
    let mut req = request(Mode::Diffeomorphic);
    req.residual = Some(rust_dicom_station::workflow::posture::default_residual());
    let o = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
    let m = &o.tables.model;
    assert!(m.jacobian_min > 0.0, "Jacobian {}", m.jacobian_min);
    assert_eq!(m.folded_fraction, 0.0);
    assert!(m.inverse_mm[1][1] < 1.0, "inverse {:?}", m.inverse_mm);
    assert!(
        m.provenance
            .iter()
            .any(|l| l.contains("within the part both scans cover")),
        "{:?}",
        m.provenance
    );
    let lower = body(&o, "BONE_LOWER");
    assert!(lower.stretch_p95 < 0.05, "stretch {}", lower.stretch_p95);
    let organ = |o: &PostureOutcome| {
        o.tables
            .structures
            .iter()
            .find(|s| s.name == "ORGAN")
            .and_then(|s| s.check)
            .map(|c| c.dice)
            .expect("the organ is checked")
    };
    assert!(
        organ(&o) > organ(&plain) - 0.02,
        "organ {} with the residual, {} without",
        organ(&o),
        organ(&plain)
    );
}

/// *Patient only*: outside each state's EXTERNAL structure is air in the
/// images the model draws, inside it the scan's own values; without an
/// EXTERNAL structure the scan is kept as it is. The model's images are
/// these.
#[test]
fn patient_only_clears_what_lies_outside_the_body() {
    use rust_dicom_station::workflow::posture::{patient_only, state_images};
    let mut pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    // Something that is not the patient: a couch under it.
    let v = Arc::make_mut(&mut pair[0].volume);
    let [nx, ny, nz] = v.dims;
    for k in 0..nz {
        for i in 0..nx {
            v.data[(k * ny + (ny - 2)) * nx + i] = 300;
        }
    }
    let only = patient_only(&pair[0], None).expect("the phantom has a BODY");
    let couch = (0..nx).map(|i| only.data[((nz / 2) * ny + (ny - 2)) * nx + i]);
    assert!(couch.into_iter().all(|x| x <= -1000), "the couch is left");
    let centre = ((nz / 2) * ny + ny / 2) * nx + nx / 2;
    assert_eq!(only.data[centre], pair[0].volume.data[centre]);
    let images = state_images(&states(&pair), true);
    assert!(!Arc::ptr_eq(&images[0], &pair[0].volume));
    let o = run(&pair, Mode::Diffeomorphic);
    assert_eq!(o.images.len(), 2);
    assert!(
        o.model
            .provenance
            .iter()
            .any(|l| l.starts_with("patient only")),
        "{:?}",
        o.model.provenance
    );
    // Without a structure set there is nothing to cut by.
    let mut bare = pair[1].clone();
    bare.structure_sets.clear();
    assert!(patient_only(&bare, None).is_none());
}

/// Another image of the first position carried along the path: laid in
/// the scanner's frame, the first state's own image comes back as it is
/// on its grid, and rendered forward to the end it is the model's own
/// forward image there.
#[test]
fn an_image_of_the_first_position_is_carried_like_its_own() {
    use rust_dicom_station::workflow::posture::{carry_image, CarryAlign};
    let pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    let o = run(&pair, Mode::Diffeomorphic);
    let (v, line) = carry_image(
        &o.images[0],
        &o.images[0],
        &CarryAlign::Scanner,
        2.0,
        &Progress::default(),
    )
    .expect("carried");
    assert!(line.contains("scanner"), "{line}");
    assert_eq!(v.data, o.images[0].data);
    let mut images = o.images.clone();
    images[0] = Arc::new(v);
    let frame = o.model.frame(1.0);
    let a = apply::render(
        &o.model,
        &images,
        &frame,
        apply::Show::StartForward,
        &o.model.grid,
    )
    .unwrap();
    let b = apply::render(
        &o.model,
        &o.images,
        &frame,
        apply::Show::StartForward,
        &o.model.grid,
    )
    .unwrap();
    assert_eq!(a.data, b.data);
    // Two frames of reference cannot be laid in the scanner's.
    let mut other = (*o.images[0]).clone();
    other.frame_of_reference_uid = "1.2.3".into();
    assert!(carry_image(
        &o.images[0],
        &other,
        &CarryAlign::Scanner,
        2.0,
        &Progress::default()
    )
    .is_err());
}

/// A cohort of four phantoms hinged 30, 40, 40 and 50 degrees: each pair's
/// model leaves a sample of its two bones (24 mm apart at the hinge, so no
/// joint by contact: their direct relation, about the middle of their
/// centroids - the hinge itself - carries the turn), the template reads
/// back from its file with the median turn of 40 degrees,
/// leave-one-out predicts a 40-degree phantom from the other three exactly
/// where its own fit put the lower bone, and one scan alone - the first
/// state - is given a second state whose bones turn the cohort's 40
/// degrees, its image the first moved, its verdict saying it was predicted.
#[test]
fn a_template_of_phantoms_predicts_the_hinge_from_one_scan() {
    use rust_dicom_station::posture::template::{self, Template};
    use rust_dicom_station::workflow::posture::predict;
    let mut samples = Vec::new();
    for (i, angle) in [30.0, 40.0, 40.0, 50.0].into_iter().enumerate() {
        let pair = gen_test_data::articulated_pair(&ArticulatedParams {
            angle_deg: angle,
            ..ArticulatedParams::default()
        });
        let req = PostureRequest {
            sample: true,
            ..request(Mode::Diffeomorphic)
        };
        let o = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
        let mut s = o.sample.expect("a pair asked for its sample");
        s.label = format!("p{i}");
        assert_eq!(s.bodies.len(), 2, "{:?}", s.bodies);
        assert!(s.joints.is_empty(), "24 mm apart: {:?}", s.joints);
        // The middle of the two centroids is on the hinge, the RL axis
        // through the origin.
        let c: Vec<f64> = (0..3)
            .map(|a| 0.5 * (s.bodies[0].centroid[a] + s.bodies[1].centroid[a]))
            .collect();
        assert!((c[1].powi(2) + c[2].powi(2)).sqrt() < 4.0, "middle {c:?}");
        samples.push(s);
    }
    let path =
        common::target_dir("posture-template").join(format!("phantoms.{}", template::EXTENSION));
    Template::new(samples).write(&path).unwrap();
    let t = Template::read(&path).unwrap();
    assert_eq!(t.samples.len(), 4);
    let edges = t.edges(None);
    let hinge = edges.values().find(|e| !e.joint).expect("the hinge");
    assert_eq!(hinge.n, 4);
    assert!(
        hinge.tau.length() < 2.0,
        "the hinge turns about the middle: {:?}",
        hinge.tau
    );
    assert!(
        (hinge.angle_deg() - 40.0).abs() < 2.0,
        "{} deg",
        hinge.angle_deg()
    );
    assert!(!t.summary().is_empty());

    let loo = template::leave_one_out(&t);
    let p1 = loo.iter().find(|p| p.label == "p1").unwrap();
    for b in &p1.bodies {
        let err = b.error_mm.expect("the hinge reaches it");
        assert!(
            err < 1.5,
            "{}: {err} mm against {} still",
            b.name,
            b.still_mm
        );
        assert!(b.still_mm > 5.0, "{} turned", b.name);
    }

    // One scan: the first state of a new phantom.
    let pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    let one = &states(&pair)[..1];
    let o = predict(
        &one[0],
        &t,
        &request(Mode::Diffeomorphic),
        true,
        &Progress::default(),
    )
    .expect("the prediction builds");
    assert_eq!(o.model.states.len(), 2);
    assert_eq!(o.images.len(), 2);
    assert!(rust_dicom_station::workflow::posture::is_predicted(
        &o.model
    ));

    // Against the scan it stands for: that phantom's second state, laid on
    // the first by the root bone. The turned bone and the image are far
    // nearer the scan than no motion at all leaves them.
    let st = states(&pair);
    let c = rust_dicom_station::workflow::posture::check_prediction(
        &o,
        &st[0],
        &st[1],
        &request(Mode::Diffeomorphic),
        &Progress::default(),
    )
    .expect("the check runs");
    let turned = if c.root == "BONE_UPPER" {
        "BONE_LOWER"
    } else {
        "BONE_UPPER"
    };
    let i = c
        .tables
        .structures
        .iter()
        .position(|r| r.name == turned)
        .expect("the turned bone has a row");
    let (pred, still) = (
        c.tables.structures[i].check.expect("checked"),
        c.still[i].expect("checked"),
    );
    assert!(
        pred.dice > 0.8 && pred.dice > still.dice + 0.2,
        "{turned}: predicted {pred:?}, still {still:?}"
    );
    assert!(pred.centroid_mm < 3.0, "{pred:?}");
    let (im, im0) = (
        c.image.as_ref().expect("the images compare"),
        c.image_still.as_ref().expect("the images compare"),
    );
    assert!(
        im.overall.mae < 0.6 * im0.overall.mae,
        "MAE {} HU predicted, {} HU still",
        im.overall.mae,
        im0.overall.mae
    );
    let (up, low) = (
        o.model.body_pose("BONE_UPPER", 1.0).expect("upper"),
        o.model.body_pose("BONE_LOWER", 1.0).expect("lower"),
    );
    let rel = low.then(&up.inverse());
    assert!(
        (rel.angle_deg() - 40.0).abs() < 2.0,
        "hinge {} deg",
        rel.angle_deg()
    );
    let v = o.tables.verdict();
    assert!(
        v.lines
            .iter()
            .any(|(_, l)| l.starts_with("Predicted from a posture template")),
        "{v:?}"
    );
    assert!(o.tables.structures.iter().all(|r| r.check.is_none()));
    assert!(
        o.tables.model.folded_fraction == 0.0,
        "{:?}",
        o.tables.model
    );
    // The second image is the first with the lower bone turned.
    let (a, b) = (&o.images[0], &o.images[1]);
    let moved = a
        .data
        .iter()
        .zip(&b.data)
        .filter(|(x, y)| (**x as f32 - **y as f32).abs() > 200.0)
        .count();
    assert!(moved > 100, "{moved} voxels changed");
}

/// An MR of the first position - here the first state's slices relabelled
/// as an MR series, in its frame - carried along the model to the second
/// state: its own grid turned with the anchor, its lower bone where the
/// second scan has it (laid by the anchor alone, it is not), written as an
/// MR of the second state's study and frame of reference and read back as
/// one.
#[test]
fn another_image_is_carried_into_the_second_scan_as_its_own_modality() {
    use dicom_core::VR;
    use dicom_dictionary_std::tags;
    use rust_dicom_station::workflow::posture::{
        carry_alignment, carry_to_state, export_carried, CarryAlign,
    };
    let dir = common::target_dir("posture-carry-mr");
    let params = ArticulatedParams::default();
    let [a, b] = gen_test_data::generate_articulated(&dir, &params, &Progress::default()).unwrap();
    let mr = dir.join("mr");
    std::fs::create_dir_all(&mr).unwrap();
    let series = rust_dicom_station::dicom_export::new_uid();
    for e in std::fs::read_dir(&a).unwrap().flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if !name.starts_with("CT_") {
            continue;
        }
        rust_dicom_station::dicom_export::copy_patched(
            &e.path(),
            &mr.join(name.replace("CT_", "MR_")),
            &[
                (tags::MODALITY, VR::CS, "MR".into()),
                (
                    tags::SOP_CLASS_UID,
                    VR::UI,
                    rust_dicom_station::sop::SOP_MR.into(),
                ),
                (tags::SERIES_INSTANCE_UID, VR::UI, series.clone()),
                (tags::SCANNING_SEQUENCE, VR::CS, "SE".into()),
                (tags::ECHO_TIME, VR::DS, "90".into()),
                (tags::MAGNETIC_FIELD_STRENGTH, VR::DS, "1.5".into()),
            ],
        )
        .unwrap();
    }
    let load = |f: &std::path::Path| loader::load_directory(f, &Progress::default()).unwrap();
    let pair = [load(&a), load(&b)];
    let other = load(&mr);
    assert!(other.has_volume());
    let o = run(&pair, Mode::Diffeomorphic);
    let (t, line) = carry_alignment(
        &pair[0].volume,
        &other.volume,
        &CarryAlign::Scanner,
        3.0,
        &Progress::default(),
    )
    .unwrap();
    assert!(line.contains("scanner"), "{line}");
    let b_for = pair[1].volume.frame_of_reference_uid.clone();
    let vol = carry_to_state(&o.model, &other.volume, &t, 1, &b_for).unwrap();
    assert_eq!(vol.dims, other.volume.dims, "the image keeps its grid");
    assert_eq!(vol.frame_of_reference_uid, b_for);

    // The lower bone of the second scan: bone in the carried MR, and not
    // in the MR laid by the anchor alone.
    let gb = pair[1].volume.grid();
    let lower = pair[1].structure_sets[0]
        .rois
        .iter()
        .find(|r| r.name == "BONE_LOWER")
        .unwrap();
    let mask = rust_dicom_station::segmentation::rasterize_roi(&gb, lower).unwrap();
    let on_b = apply::resample(&vol, &gb, |y| y);
    let into = o.model.to_state[1].inverse();
    let laid = apply::resample(&other.volume, &gb, |y| t.map(into.map(y)));
    let bone = |v: &rust_dicom_station::volume::Volume| {
        let (mut n, mut hit) = (0usize, 0usize);
        for (i, &m) in mask.iter().enumerate() {
            if m != 0 {
                n += 1;
                hit += usize::from(v.data[i] > 400);
            }
        }
        hit as f64 / n.max(1) as f64
    };
    let (carried, still) = (bone(&on_b), bone(&laid));
    assert!(
        carried > 0.8 && still < 0.6,
        "the lower bone is bone in {carried:.2} of its voxels carried, {still:.2} laid by the anchor"
    );

    // An MR of the second scan's study and frame.
    let out = dir.join("out");
    let e = export_carried(
        &vol,
        &pair[1],
        &other,
        "MR at B",
        "carried",
        &out,
        &Progress::default(),
    )
    .unwrap();
    assert_eq!(e.image_files.len(), vol.dims[2]);
    let back = load(&out.join("image"));
    let s = &back.series[back.active_series];
    assert_eq!(s.modality, "MR");
    assert_eq!(back.volume.frame_of_reference_uid, b_for);
    assert_eq!(s.study_uid, pair[1].series[pair[1].active_series].study_uid);
    let h = rust_dicom_station::dicomfile::open_header(&e.image_files[0])
        .unwrap()
        .into_inner();
    let get = |tag| rust_dicom_station::loader::str_of(&h, tag).unwrap_or_default();
    assert_eq!(get(tags::SOP_CLASS_UID), rust_dicom_station::sop::SOP_MR);
    assert_eq!(get(tags::SCANNING_SEQUENCE), "SE");
    assert_eq!(get(tags::ECHO_TIME), "90");
    assert_eq!(get(tags::RESCALE_TYPE), "US");
}

/// Plan 13.4 item 7: the first state's outline (BODY) carried to the end of
/// a large turn near the end of the scan - the phantom's lower segment
/// flexed 40 degrees, cut by the scan's lower edge - drawn on the model's
/// sagittal and coronal planes. Pushed through the path, each contour of
/// the turned segment tilts out of its slice; drawn as if it lay on one,
/// each became a line across the view (a cap at its mean slice, the slices
/// above and below judged by its first point). Drawn linked, a level
/// stroke longer than a few pixels is only where the outline really ends:
/// the top of the scan, which the anchored upper segment keeps level, and
/// on the coronal plane the turned end, cut level by it.
#[test]
fn a_carried_outline_turned_near_the_scan_s_end_draws_no_lines_across() {
    use rust_dicom_station::render::PreparedRoi;
    use rust_dicom_station::volume::ViewPlane;
    let pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    let o = run(&pair, Mode::Diffeomorphic);
    let frame = o.model.frame(o.model.span());
    let set = apply::carry_structure_set(&pair[0].structure_sets[0], &frame.forward, "t".into());
    let body = set.rois.iter().find(|r| r.name == "BODY").unwrap();
    let vol = &o.images[0];
    let prepared = PreparedRoi::new(vol, body);
    assert!(
        prepared.is_linked(),
        "the turned contours leave their slices"
    );
    for (plane, slice) in [
        (ViewPlane::Sagittal, vol.dims[0] / 2),
        (ViewPlane::Coronal, vol.dims[1] / 2),
    ] {
        let g = prepared.on_plane(vol, plane, slice);
        assert!(!g.segments.is_empty(), "{plane:?}: nothing drawn");
        let (top, bottom) = g
            .segments
            .iter()
            .flat_map(|(a, b)| [a[1], b[1]])
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(t, b), y| {
                (t.min(y), b.max(y))
            });
        let across: Vec<_> = g
            .segments
            .iter()
            .filter(|(a, b)| (a[1] - b[1]).abs() < 0.05 && (a[0] - b[0]).abs() > 6.0)
            .filter(|(a, _)| a[1] - top > 1.5 && bottom - a[1] > 1.5)
            .collect();
        assert!(
            across.is_empty(),
            "{plane:?}: {} level lines across between the ends, e.g. {:?}",
            across.len(),
            across.first()
        );
    }
}

/// A carried image between the states lies in the anchor frame on its own
/// grid, at a state exactly where `carry_to_state` puts it there (the first
/// state's frame), and half way it is neither end.
#[test]
fn a_carried_image_between_the_states_is_on_its_way() {
    use rust_dicom_station::workflow::posture::{carry_to_state, carry_to_time};
    let pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    let o = run(&pair, Mode::Diffeomorphic);
    let t = rust_dicom_station::registration::Transform3::rigid_only(
        rust_dicom_station::registration::RigidTransform::identity(
            rust_dicom_station::geometry::Vec3::ZERO,
        ),
    );
    let other = &pair[0].volume;
    let for_a = other.frame_of_reference_uid.clone();
    let at0 = carry_to_time(&o.model, other, &t, 0.0, &for_a).unwrap();
    let s0 = carry_to_state(&o.model, other, &t, 0, &for_a).unwrap();
    assert_eq!(at0.dims, other.dims);
    assert_eq!(at0.data, s0.data, "at the first state: the same image");
    let half = carry_to_time(&o.model, other, &t, 0.5, &for_a).unwrap();
    let end = carry_to_time(&o.model, other, &t, 1.0, &for_a).unwrap();
    let differ = |a: &rust_dicom_station::volume::Volume,
                  b: &rust_dicom_station::volume::Volume| {
        a.data.iter().zip(&b.data).filter(|(x, y)| x != y).count()
    };
    let (d0, d1) = (differ(&half, &at0), differ(&half, &end));
    assert!(
        d0 > 1000 && d1 > 1000,
        "half way differs from both ends: {d0} {d1}"
    );
    // Past the end is the end.
    let past = carry_to_time(&o.model, other, &t, 7.0, &for_a).unwrap();
    assert_eq!(past.data, end.data);
}

/// An MR as the first state of a prediction (plan row *supine MR only*):
/// the template's cohort named its bones as TG-263 does (`Bone_Pelvic_L`,
/// `Femur_L`, `Bladder`), the MR's come from TotalSegmentator MR
/// (`hip_left`, `femur_left`, `urinary_bladder`) and its values are an MR's
/// (bone dark, fluid bright, air 0). Under its own names the template knows
/// none of its bones; read as the template's (`predict_named`), the hinge
/// turns the cohort's 40 degrees and the image predicted is the MR's own,
/// moved.
#[test]
fn an_mr_named_the_model_s_way_is_predicted_from_a_cohort_named_another() {
    use rust_dicom_station::posture::template::{Sample, Template};
    use rust_dicom_station::workflow::posture::predict;
    use rust_dicom_station::workflow::posture_mr::predict_named;
    let cohort = |n: &str| {
        match n {
            "BONE_UPPER" => "Bone_Pelvic_L",
            "BONE_LOWER" => "Femur_L",
            "ORGAN" => "Bladder",
            o => o,
        }
        .to_string()
    };
    let mut samples: Vec<Sample> = Vec::new();
    for (i, angle) in [35.0, 40.0, 45.0].into_iter().enumerate() {
        let pair = gen_test_data::articulated_pair(&ArticulatedParams {
            angle_deg: angle,
            ..ArticulatedParams::default()
        });
        let req = PostureRequest {
            sample: true,
            ..request(Mode::Diffeomorphic)
        };
        let o = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
        let mut s = o.sample.expect("a pair asked for its sample");
        s.label = format!("p{i}");
        s.anchor = cohort(&s.anchor);
        for b in &mut s.bodies {
            b.name = cohort(&b.name);
        }
        for j in &mut s.joints {
            j.a = cohort(&j.a);
            j.b = cohort(&j.b);
        }
        for g in &mut s.organs {
            g.name = cohort(&g.name);
        }
        samples.push(s);
    }
    let t = Template::new(samples);

    // The MR: the first state of a new phantom with an MR's values and the
    // model's names.
    let pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    let mut mr = pair[0].clone();
    for roi in &mut mr.structure_sets[0].rois {
        roi.name = match roi.name.as_str() {
            "BONE_UPPER" => "hip_left",
            "BONE_LOWER" => "femur_left",
            "ORGAN" => "urinary_bladder",
            o => o,
        }
        .to_string();
    }
    let mut v = (*mr.volume).clone();
    for x in &mut v.data {
        *x = match *x {
            -1000 => 0,
            800 => 120,
            10 => 900,
            _ => 450,
        };
    }
    (v.min_value, v.max_value) = (0, 900);
    mr.volume = Arc::new(v);
    mr.series[0].modality = "MR".into();
    let st = StateInput {
        label: "MR".into(),
        study: &mr,
        structure_set: None,
        posture: None,
    };
    let req = request(Mode::Diffeomorphic);
    let err = predict(&st, &t, &req, true, &Progress::default())
        .err()
        .expect("the template knows no bone by the MR's names");
    assert!(format!("{err:#}").contains("knows by name"), "{err:#}");

    let (o, names) =
        predict_named(&st, &t, &req, true, &Progress::default()).expect("the prediction builds");
    assert_eq!(names.name_of("hip_left"), "Bone_Pelvic_L");
    assert_eq!(names.name_of("femur_left"), "Femur_L");
    assert_eq!(names.name_of("urinary_bladder"), "Bladder");
    assert_eq!(names.unknown, vec!["BODY".to_string()]);
    assert!(
        o.model.provenance[0].contains("hip_left -> Bone_Pelvic_L"),
        "{:?}",
        o.model.provenance
    );
    assert_eq!(
        mr.structure_sets[0].rois[1].name, "hip_left",
        "the scan itself keeps its names"
    );
    let (up, low) = (
        o.model.body_pose("Bone_Pelvic_L", 1.0).expect("the hip"),
        o.model.body_pose("Femur_L", 1.0).expect("the femur"),
    );
    let rel = low.then(&up.inverse());
    assert!(
        (rel.angle_deg() - 40.0).abs() < 2.5,
        "hinge {} deg",
        rel.angle_deg()
    );
    // The image predicted is the MR's: its values, the lower bone turned.
    let (a, b) = (&o.images[0], &o.images[1]);
    assert!(a.data.iter().chain(&b.data).all(|x| (0..=900).contains(x)));
    let moved = a
        .data
        .iter()
        .zip(&b.data)
        .filter(|(x, y)| (**x as f32 - **y as f32).abs() > 200.0)
        .count();
    assert!(moved > 100, "{moved} voxels changed");
}

/// After the bones, the soft tissue (plan row *prostate / bladder*): the
/// phantom's organ lies 8 mm further forward in the second scan than its
/// bone carries it (a bladder that filled), so the first state's image
/// carried there by the model has it 8 mm off. Laid onto the second scan's
/// contour of it by its own contour (`refine_soft_tissue`), the carried
/// organ lands on it, and the image away from it is not touched.
#[test]
fn the_carried_soft_tissue_is_laid_onto_the_second_scan_s_contours() {
    use rust_dicom_station::geometry::Vec3;
    use rust_dicom_station::registration::{RigidTransform, Transform3};
    use rust_dicom_station::segmentation::{mask_to_roi, rasterize_roi, Segmentation};
    use rust_dicom_station::volume::{Grid, Volume};
    use rust_dicom_station::workflow::posture::{carry_to_state, carry_to_state_through};
    use rust_dicom_station::workflow::posture_mr::{refine_soft_tissue, SoftTissue};
    let params = ArticulatedParams {
        organ_r: [12.0, 12.0],
        ..ArticulatedParams::default()
    };
    let mut pair = gen_test_data::articulated_pair(&params);
    // The second scan's organ, four rows (8 mm) on.
    let organ_b = {
        let b = &mut pair[1];
        let grid = b.volume.grid();
        let ss = &mut b.structure_sets[0];
        let i = ss.rois.iter().position(|r| r.name == "ORGAN").unwrap();
        let m = rasterize_roi(&grid, &ss.rois[i]).unwrap();
        let [nx, ny, nz] = grid.dims;
        let mut shifted = vec![0u8; m.len()];
        for k in 0..nz {
            for j in 0..ny - 4 {
                for x in 0..nx {
                    shifted[(k * ny + j + 4) * nx + x] = m[(k * ny + j) * nx + x];
                }
            }
        }
        let seg = Segmentation::from_mask("ORGAN".into(), ss.rois[i].color, grid.dims, shifted);
        let mut roi = mask_to_roi(&seg, &grid, ss.rois[i].number);
        roi.roi_type = ss.rois[i].roi_type.clone();
        ss.rois[i] = roi;
        rasterize_roi(&grid, &ss.rois[i]).unwrap()
    };
    let o = run(&pair, Mode::Diffeomorphic);
    let id = Transform3::rigid_only(RigidTransform::identity(Vec3::ZERO));
    let for_b = pair[1].volume.frame_of_reference_uid.clone();
    let opts = SoftTissue {
        structures: vec!["organ".into(), "Rectum".into()],
        ..SoftTissue::default()
    };
    let fit = refine_soft_tissue(
        &o.model,
        &pair[0],
        None,
        &id,
        1,
        &pair[1],
        None,
        &opts,
        &Progress::default(),
    )
    .expect("the soft tissue is laid");
    assert_eq!(fit.pairs, vec![("ORGAN".to_string(), "ORGAN".to_string())]);
    assert_eq!(fit.missing, vec!["Rectum".to_string()]);
    let l = &fit.lines[0];
    eprintln!("{}", fit.line());
    assert!(
        l.mean_before_mm > 3.0 && l.mean_after_mm < 1.0,
        "{}",
        l.line()
    );

    // The first state's organ carried with and without it, against the
    // second scan's.
    let centre = |mask: &[u8], g: &Grid| {
        let (mut s, mut n) = (Vec3::ZERO, 0.0);
        let [nx, ny, _] = g.dims;
        for (idx, &m) in mask.iter().enumerate() {
            if m != 0 {
                let (i, j, k) = (idx % nx, (idx / nx) % ny, idx / (nx * ny));
                s = s + g.voxel_to_patient(i as f64, j as f64, k as f64);
                n += 1.0;
            }
        }
        s * (1.0 / n)
    };
    let truth = centre(&organ_b, &pair[1].volume.grid());
    let ga = pair[0].volume.grid();
    let roi_a = pair[0].structure_sets[0]
        .rois
        .iter()
        .find(|r| r.name == "ORGAN")
        .unwrap();
    let mut img: Volume = (*pair[0].volume).clone();
    img.data = rasterize_roi(&ga, roi_a)
        .unwrap()
        .iter()
        .map(|&m| if m != 0 { 1000 } else { 0 })
        .collect();
    (img.min_value, img.max_value) = (0, 1000);
    let inside = |v: &Volume| -> Vec<u8> { v.data.iter().map(|&x| u8::from(x >= 500)).collect() };
    let before = carry_to_state(&o.model, &img, &id, 1, &for_b).unwrap();
    let after =
        carry_to_state_through(&o.model, &img, &id, 1, &for_b, Some(&fit.transform)).unwrap();
    let (e0, e1) = (
        (centre(&inside(&before), &before.grid()) - truth).length(),
        (centre(&inside(&after), &after.grid()) - truth).length(),
    );
    assert!(
        e0 > 6.0 && e1 < 1.5,
        "organ centroid {e0:.2} mm after the bones, {e1:.2} mm after the soft tissue"
    );

    // The image far from the organ: as the bones carried it.
    let (i0, i1) = (
        carry_to_state(&o.model, &pair[0].volume, &id, 1, &for_b).unwrap(),
        carry_to_state_through(
            &o.model,
            &pair[0].volume,
            &id,
            1,
            &for_b,
            Some(&fit.transform),
        )
        .unwrap(),
    );
    let g = i0.grid();
    let [nx, ny, _] = g.dims;
    let mut far = 0.0f64;
    for (idx, (x, y)) in i0.data.iter().zip(&i1.data).enumerate() {
        if x != y {
            let (i, j, k) = (idx % nx, (idx / nx) % ny, idx / (nx * ny));
            far = far.max((g.voxel_to_patient(i as f64, j as f64, k as f64) - truth).length());
        }
    }
    eprintln!("the image changed up to {far:.1} mm from the organ's centre");
    assert!(far < 70.0, "the image changed {far:.1} mm from the organ");
}

// ---------------------------------------------------------------------------
// Accuracy of the fit (plan v2, phase 2 and 14.4.1): cut faces, the velocity
// residual driven by the organs and the outline, sliding, ribs on hinges.
// ---------------------------------------------------------------------------

/// A state's scan cut below the patient height `z_cut` (mm, its own
/// coordinates): the slices under it removed, so the field of view ends
/// there and every structure is cut with it.
fn crop_below(study: &mut LoadedStudy, z_cut: f64) {
    let v = Arc::make_mut(&mut study.volume);
    let [nx, ny, nz] = v.dims;
    let k0 = (0..nz)
        .find(|&k| v.voxel_to_patient(0.0, 0.0, k as f64).z >= z_cut)
        .expect("the cut is inside the scan");
    v.data.drain(..k0 * nx * ny);
    v.origin = v.voxel_to_patient(0.0, 0.0, k0 as f64);
    v.dims[2] = nz - k0;
}

/// An abdomen of two states in one frame, for the soft tissue: a body of
/// fat (a cylinder 90 mm in radius), a spine behind (a bone that does not
/// move, the anchor) and an organ (an ellipsoid 50 x 40 x 80 mm) beside
/// it, `shift_mm` lower on the second state - the viscera of a patient who
/// sits up. Everything else of the two studies is the articulated phantom's.
fn abdomen_pair(shift_mm: f64, organ: &str) -> [LoadedStudy; 2] {
    use rust_dicom_station::geometry::Vec3;
    use rust_dicom_station::segmentation::{mask_to_roi, Segmentation};
    use rust_dicom_station::volume::Volume;
    let mut pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    let (n, sp) = (80usize, 3.0);
    let origin = Vec3::new(-118.3, -118.6, -118.4);
    for (b, s) in pair.iter_mut().enumerate() {
        let c = Vec3::new(-45.0, -5.0, 30.0 - if b == 1 { shift_mm } else { 0.0 });
        let mut labels = vec![0u8; n * n * n];
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let p = origin + Vec3::new(i as f64 * sp, j as f64 * sp, k as f64 * sp);
                    let d = p - c;
                    labels[(k * n + j) * n + i] = if (d.x / 25.0).powi(2)
                        + (d.y / 20.0).powi(2)
                        + (d.z / 40.0).powi(2)
                        <= 1.0
                    {
                        3
                    } else if p.x.abs() <= 15.0 && (p.y - 50.0).abs() <= 15.0 && p.z.abs() <= 105.0
                    {
                        2
                    } else if p.x * p.x + p.y * p.y <= 90.0 * 90.0 && p.z.abs() <= 105.0 {
                        1
                    } else {
                        0
                    };
                }
            }
        }
        let volume = Volume {
            rescale: rust_dicom_station::volume::Rescale::IDENTITY,
            data: labels
                .iter()
                .map(|&m| [-1000i16, -100, 800, 50][m as usize])
                .collect(),
            dims: [n; 3],
            spacing: [sp; 3],
            origin,
            row_dir: Vec3::new(1.0, 0.0, 0.0),
            col_dir: Vec3::new(0.0, 1.0, 0.0),
            normal: Vec3::new(0.0, 0.0, 1.0),
            frame_of_reference_uid: s.volume.frame_of_reference_uid.clone(),
            min_value: -1000,
            max_value: 800,
        };
        let grid = volume.grid();
        let set = &mut s.structure_sets[0];
        set.rois = [
            ("BODY", 1u8, "EXTERNAL"),
            ("BONE_SPINE", 2, "ORGAN"),
            (organ, 3, "ORGAN"),
        ]
        .iter()
        .enumerate()
        .map(|(r, &(name, m, kind))| {
            let mask: Vec<u8> = labels
                .iter()
                .map(|&l| u8::from(l == m || (m == 1 && l != 0)))
                .collect();
            let seg = Segmentation::from_mask(name.into(), [200, 100, 50], grid.dims, mask);
            let mut roi = mask_to_roi(&seg, &grid, r as i32 + 1);
            roi.roi_type = kind.into();
            roi
        })
        .collect();
        s.volume = Arc::new(volume);
    }
    pair
}

fn row<'a>(o: &'a PostureOutcome, name: &str) -> &'a posture::measure::StructureRow {
    o.tables
        .structures
        .iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("no structure {name}"))
}

/// How far the model's carried centroid ends from the contoured one, mm.
fn centroid_miss(o: &PostureOutcome, name: &str) -> f64 {
    let s = row(o, name);
    let model = s.model_shift(s.at.len() - 1).expect("the model carries it");
    let truth = s.contoured_shift().expect("contoured on both");
    (model - truth).length()
}

/// Phase 2.1: the lower bone of the hinge cut by the second scan's field of
/// view (its far end, a fifth of it, beyond the scan's end: still within
/// the bodies' volume rule). Fitted as it is, the flat face the scan cuts it
/// with is taken for bone; leaving the cut faces out, it is fitted on the
/// part both scans see, closer, and reads the hinge's true turn.
#[test]
fn a_bone_cut_by_one_field_of_view_reads_its_true_turn() {
    let params = ArticulatedParams::default();
    let mut pair = gen_test_data::articulated_pair(&params);
    // The lower bone runs from the hinge down and forward; cut B's scan
    // short of its far end.
    crop_below(&mut pair[1], -48.0);
    let mut req = request(Mode::Diffeomorphic);
    let plain = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
    req.cut_faces = true;
    let o = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
    let lower = body(&o, "BONE_LOWER");
    let without = body(&plain, "BONE_LOWER");
    let err = |b: &posture::measure::BodyRow| (b.screw.angle_deg - params.angle_deg).abs();
    eprintln!(
        "cut faces: {:.2} deg, fit {:.2} mm; without: {:.2} deg, fit {:.2} mm",
        lower.screw.angle_deg, lower.fit_mean_mm, without.screw.angle_deg, without.fit_mean_mm
    );
    assert!(err(lower) < 1.0, "angle {}", lower.screw.angle_deg);
    assert!(err(lower) <= err(without) + 0.1);
    assert!(lower.fit_mean_mm < 1.0, "fit {}", lower.fit_mean_mm);
    assert!(
        lower.fit_mean_mm < without.fit_mean_mm,
        "{} against {}",
        lower.fit_mean_mm,
        without.fit_mean_mm
    );
    let m = &o.tables.model;
    assert!(m.jacobian_min > 0.0, "Jacobian {}", m.jacobian_min);
}

/// Phase 2.2 and 14.4.1: an organ that sags 25 mm when the patient sits up,
/// beside a spine that does not move. The bones carry it nowhere; the
/// velocity residual, driven by its two contours and the image, carries it
/// to within 2 mm of where the second scan has it, without folding and
/// without bending the bone - where the B-spline residual, scaled until it
/// does not fold, leaves it far off.
#[test]
fn an_organ_that_sags_is_carried_by_the_velocity_residual() {
    use rust_dicom_station::posture::fit::ResidualFit;
    use rust_dicom_station::posture::residual::VelocityParams;
    let pair = abdomen_pair(25.0, "ORGAN");
    let mut req = request(Mode::Diffeomorphic);
    req.anchor = Anchor::Structure("BONE_SPINE".into());
    req.residual = Some(rust_dicom_station::workflow::posture::default_residual());
    let old = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
    req.residual_fit = ResidualFit::Velocity(VelocityParams::default());
    let o = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
    let (miss, miss_old) = (centroid_miss(&o, "ORGAN"), centroid_miss(&old, "ORGAN"));
    eprintln!(
        "organ: {miss:.2} mm off with the velocity residual, {miss_old:.2} with the B-spline; \
         Dice {:?} / {:?}; {:?}",
        row(&o, "ORGAN").check.map(|c| c.dice),
        row(&old, "ORGAN").check.map(|c| c.dice),
        o.model
            .provenance
            .iter()
            .filter(|l| l.contains("residual"))
            .collect::<Vec<_>>()
    );
    assert!(miss < 2.0, "the organ ends {miss:.2} mm off");
    assert!(
        miss_old > miss + 10.0,
        "the B-spline residual: {miss_old:.2} mm"
    );
    let m = &o.tables.model;
    assert!(m.jacobian_min > 0.0, "Jacobian {}", m.jacobian_min);
    assert_eq!(m.folded_fraction, 0.0);
    assert!(m.inverse_mm[1][1] < 0.5, "inverse {:?}", m.inverse_mm);
    assert!(body(&o, "BONE_SPINE").stretch_p95 < 0.05);
    assert!(
        m.provenance
            .iter()
            .any(|l| l.contains("velocity") && l.contains("within the part both scans cover")),
        "{:?}",
        m.provenance
    );
    assert!(
        !m.provenance.iter().any(|l| l.contains("scaled by")),
        "{:?}",
        m.provenance
    );
    // Asked to follow only, the organ does not drive: the image alone moves
    // it, and less far.
    req.follow_only = vec!["ORGAN".into()];
    let f = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
    let followed = centroid_miss(&f, "ORGAN");
    eprintln!("organ following only: {followed:.2} mm off");
    assert!(followed > miss + 1.0, "{followed:.2}");
}

/// Phase 2.4: the second scan's outline flattened on one side (the back on
/// a seat). With the image left out, the outline term alone lays the first
/// outline onto it.
#[test]
fn the_outline_term_flattens_the_body_onto_the_seat() {
    use rust_dicom_station::posture::fit::ResidualFit;
    use rust_dicom_station::posture::residual::VelocityParams;
    use rust_dicom_station::segmentation::{mask_to_roi, rasterize_roi, Segmentation};
    let params = ArticulatedParams {
        angle_deg: 0.0,
        placement_deg: [0.0; 3],
        placement_mm: [0.0; 3],
        ..ArticulatedParams::default()
    };
    let mut pair = gen_test_data::articulated_pair(&params);
    // B: everything beyond y = 30 mm (posterior) is air, the outline with it.
    {
        let s = &mut pair[1];
        let v = Arc::make_mut(&mut s.volume);
        let grid = v.grid();
        let set = &mut s.structure_sets[0];
        let roi = set.rois.iter_mut().find(|r| r.name == "BODY").unwrap();
        let mut mask = rasterize_roi(&grid, roi).unwrap();
        let [nx, ny, nz] = grid.dims;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    if grid.voxel_to_patient(i as f64, j as f64, k as f64).y > 30.0 {
                        let n = (k * ny + j) * nx + i;
                        mask[n] = 0;
                        v.data[n] = -1000;
                    }
                }
            }
        }
        let seg = Segmentation::from_mask("BODY".into(), roi.color, grid.dims, mask);
        let mut new = mask_to_roi(&seg, &grid, roi.number);
        new.roi_type = roi.roi_type.clone();
        *roi = new;
    }
    let mut req = request(Mode::Diffeomorphic);
    req.residual = Some(rust_dicom_station::workflow::posture::default_residual());
    let organs_only = VelocityParams {
        image_weight: 0.0,
        ..VelocityParams::default()
    };
    req.residual_fit = ResidualFit::Velocity(organs_only.clone());
    let off = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
    req.residual_fit = ResidualFit::Velocity(VelocityParams {
        outline_weight: 1.0,
        ..organs_only
    });
    let on = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
    let dice = |o: &PostureOutcome| row(o, "BODY").check.map(|c| c.dice).unwrap();
    eprintln!(
        "BODY check Dice {:.3} with the outline, {:.3} without",
        dice(&on),
        dice(&off)
    );
    // The flattened side is a sliver of the body: 0.967 -> 0.977 here.
    assert!(dice(&on) > dice(&off) + 0.005);
    let m = &on.tables.model;
    assert!(m.jacobian_min > 0.0, "Jacobian {}", m.jacobian_min);
}

/// Phase 2.3: sliding keeps the velocity residual a deformation that does
/// not fold and still carries the organ that sags (here in the viscera, by
/// name), while the body wall about it keeps its place.
#[test]
fn sliding_viscera_still_carry_the_organ() {
    use rust_dicom_station::posture::fit::ResidualFit;
    use rust_dicom_station::posture::residual::VelocityParams;
    let pair = abdomen_pair(25.0, "kidney_left");
    let mut req = request(Mode::Diffeomorphic);
    req.anchor = Anchor::Structure("BONE_SPINE".into());
    req.residual = Some(rust_dicom_station::workflow::posture::default_residual());
    req.residual_fit = ResidualFit::Velocity(VelocityParams {
        sliding: true,
        ..VelocityParams::default()
    });
    let o = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
    let miss = centroid_miss(&o, "kidney_left");
    let body = row(&o, "BODY").check.map(|c| c.dice).unwrap();
    eprintln!("sliding: the organ ends {miss:.2} mm off, BODY Dice {body:.3}");
    // Two fields mixed across a node carry the organ a little less far
    // than one (1.9 mm off), but carry it.
    assert!(miss < 4.5, "{miss}");
    assert!(body > 0.97, "{body}");
    let m = &o.tables.model;
    assert!(m.jacobian_min > 0.0, "Jacobian {}", m.jacobian_min);
    assert!(
        m.provenance.iter().any(|l| l.contains("sliding")),
        "{:?}",
        m.provenance
    );
}

/// Phase 2.5: a rib cut by the second scan (its volumes too far apart to be
/// fitted as a body of its own) hangs on its vertebra: with hinges it is a
/// body with its vertebra's motion plus the small turn it made; without, it
/// is left out.
#[test]
fn a_cut_rib_hangs_on_its_vertebra() {
    let params = ArticulatedParams {
        angle_deg: 8.0,
        ..ArticulatedParams::default()
    };
    let mut pair = gen_test_data::articulated_pair(&params);
    for s in pair.iter_mut() {
        for r in s.structure_sets[0].rois.iter_mut() {
            match r.name.as_str() {
                "BONE_UPPER" => r.name = "vertebrae_T5".into(),
                "BONE_LOWER" => r.name = "rib_left_5".into(),
                _ => {}
            }
        }
    }
    crop_below(&mut pair[1], -45.0);
    let mut req = request(Mode::Diffeomorphic);
    req.anchor = Anchor::Structure("vertebrae_T5".into());
    let plain = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
    assert!(
        !plain.tables.bodies.iter().any(|b| b.name == "rib_left_5"),
        "without hinges the cut rib is left out"
    );
    req.rib_hinges = true;
    let o = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
    let rib = body(&o, "rib_left_5");
    eprintln!("rib on its vertebra: {:.2} deg", rib.screw.angle_deg);
    assert!(
        (rib.screw.angle_deg - params.angle_deg).abs() < 1.5,
        "angle {}",
        rib.screw.angle_deg
    );
    assert!(
        o.model
            .provenance
            .iter()
            .any(|l| l.contains("hinged on vertebrae_T5")),
        "{:?}",
        o.model.provenance
    );
}

/// The study with its patient coordinates turned by `g`: its image's grid
/// and its contours, as a scanner that saw the phantom tilted would have
/// them.
fn turned(study: &LoadedStudy, g: &posture::se3::Rigid) -> LoadedStudy {
    use rust_dicom_station::posture::se3;
    let mut s = study.clone();
    let mut v = (*s.volume).clone();
    let rot = |d| se3::mat_vec(&g.r, d);
    v.origin = g.map(v.origin);
    v.row_dir = rot(v.row_dir);
    v.col_dir = rot(v.col_dir);
    v.normal = rot(v.normal);
    s.volume = Arc::new(v);
    for ss in &mut s.structure_sets {
        for r in &mut ss.rois {
            for c in &mut r.contours {
                for p in &mut c.points {
                    *p = g.map(*p);
                }
            }
        }
    }
    s
}

/// The articulated phantom lying tilted 25 degrees about AP in both
/// scanners: its 40-degree hinge about the bones' own left-right axis is
/// split by the patient's axes between RL and SI, and read in the upper
/// bone's own frame it is about x alone; and that reading is the same
/// whichever structure (or the image) holds the model still.
#[test]
fn a_joint_is_read_in_its_bones_frame_whatever_the_anchor() {
    use rust_dicom_station::geometry::Vec3;
    use rust_dicom_station::posture::se3::{self, Rigid, Twist};
    let params = ArticulatedParams::default();
    let tilt = Rigid {
        r: se3::exp(&Twist {
            w: Vec3::new(0.0, 25f64.to_radians(), 0.0),
            v: Vec3::ZERO,
        })
        .r,
        t: Vec3::ZERO,
    };
    let pair: Vec<LoadedStudy> = gen_test_data::articulated_pair(&params)
        .iter()
        .map(|s| turned(s, &tilt))
        .collect();
    let mut readings = Vec::new();
    for anchor in ["BONE_UPPER", "BONE_LOWER", "image"] {
        let mut req = request(Mode::Diffeomorphic);
        req.anchor = Anchor::parse(anchor);
        req.joints = vec![("hinge".into(), "BONE_UPPER".into(), "BONE_LOWER".into())];
        let o = build(&states(&pair), &req, &Progress::default()).expect("the model builds");
        let j = o
            .tables
            .joints
            .iter()
            .find(|j| j.name == "hinge")
            .expect("the hinge is a joint");
        let patient = *j.at.last().unwrap();
        let own = *j.at_anatomical.last().expect("the upper bone has a frame");
        assert!(
            patient[2].abs() > 8.0,
            "{anchor}: in patient axes the hinge leaks into SI: {patient:?}"
        );
        assert!(
            (own[0].abs() - params.angle_deg).abs() < 2.5
                && own[1].abs() < 2.5
                && own[2].abs() < 2.5,
            "{anchor}: in the bone's frame {own:?}"
        );
        assert_eq!(j.frame, "principal axes");
        let a = o.tables.anatomy.as_ref().expect("the bones have frames");
        assert!(a.frames.iter().any(|f| f.name == "BONE_UPPER"));
        // No pelvis, spine or femur here: no parameter.
        assert!(a.rows.is_empty(), "{:?}", a.rows);
        assert!(o.tables.csv().contains("own x"));
        readings.push(own);
    }
    for r in &readings[1..] {
        for k in 0..3 {
            assert!(
                (r[k] - readings[0][k]).abs() < 1.5,
                "the anchor moved the reading: {readings:?}"
            );
        }
    }
}

/// The same phantom with its images in relative stopping power (a proton
/// CT: Rescale Type RSP, stored in thousandths): the WEPL integrates the
/// values as they are and reads what the HU image reads through its table.
#[test]
fn the_wepl_of_an_rsp_image_is_its_values_integrated() {
    use rust_dicom_station::sct::eval::Hlut;
    use rust_dicom_station::volume::Rescale;
    let params = ArticulatedParams::default();
    let pair = gen_test_data::articulated_pair(&params);
    let h = Hlut::default();
    let rsp: Vec<LoadedStudy> = pair
        .iter()
        .map(|s| {
            let mut s = s.clone();
            let mut v = (*s.volume).clone();
            for x in &mut v.data {
                *x = (h.rsp(*x as f64) * 1000.0).round() as i16;
            }
            v.rescale = Rescale {
                slope: 0.001,
                intercept: 0.0,
            };
            v.min_value = *v.data.iter().min().unwrap();
            v.max_value = *v.data.iter().max().unwrap();
            s.volume = Arc::new(v);
            for se in &mut s.series {
                se.modality = "CT".into();
                se.rescale_type = "RSP".into();
            }
            s
        })
        .collect();
    assert!(rust_dicom_station::workflow::posture::is_rsp(&rsp[0]));
    assert!(!rust_dicom_station::workflow::posture::is_rsp(&pair[0]));
    let mut req = request(Mode::Diffeomorphic);
    req.wepl = Some(WeplBeam {
        gantry_deg: 0.0,
        couch_deg: 0.0,
        hlut: None,
    });
    let organ_wepl = |studies: &[LoadedStudy]| {
        let o = build(&states(studies), &req, &Progress::default()).unwrap();
        o.tables
            .structures
            .iter()
            .find(|s| s.name == "ORGAN")
            .unwrap()
            .wepl_mm
            .clone()
    };
    let (hu, rs) = (organ_wepl(&pair), organ_wepl(&rsp));
    assert_eq!(hu.len(), rs.len());
    for (a, b) in [(hu[0], rs[0]), (*hu.last().unwrap(), *rs.last().unwrap())] {
        assert!(a > 20.0, "{a}");
        assert!(
            (a - b).abs() < 0.6,
            "HU through the table {a:.2} mm, RSP as it is {b:.2} mm"
        );
    }
}

/// A cohort of three phantoms whose hinge turned as much as the posture
/// typed for them (30, 40 and 50 degrees): scaled by that parameter to 60,
/// a new scan's lower bone turns 60 where the median turns 40; laid in the
/// second scanner, the predicted state stands turned as the cohort's
/// second scans placed the upper bone (6 degrees about SI), its image on a
/// grid and frame of its own, still checked against the real scan and
/// exported in that frame.
#[test]
fn a_template_scales_by_a_posture_parameter_and_stands_in_the_second_scanner() {
    use rust_dicom_station::posture::template::Template;
    use rust_dicom_station::workflow::posture::{
        check_prediction, export_frame, predict_with, PredictOptions,
    };
    let mut samples = Vec::new();
    for (i, angle) in [30.0, 40.0, 50.0].into_iter().enumerate() {
        let pair = gen_test_data::articulated_pair(&ArticulatedParams {
            angle_deg: angle,
            ..ArticulatedParams::default()
        });
        let mut st = states(&pair);
        st[0].posture = Some(0.0);
        st[1].posture = Some(angle);
        let req = PostureRequest {
            sample: true,
            ..request(Mode::Diffeomorphic)
        };
        let o = build(&st, &req, &Progress::default()).expect("the model builds");
        let mut s = o.sample.expect("a sample");
        s.label = format!("p{i}");
        assert_eq!(s.params.get("posture"), Some(&angle), "{:?}", s.params);
        // The phantom's bones have principal axes only, which a sample
        // does not keep as frames.
        assert!(s.bodies.iter().all(|b| b.frame.is_none()));
        samples.push(s);
    }
    let t = Template::new(samples);
    let pair = gen_test_data::articulated_pair(&ArticulatedParams::default());
    let st = states(&pair);
    let hinge = |o: &PostureOutcome| {
        let (up, low) = (
            o.model.body_pose("BONE_UPPER", 1.0).unwrap(),
            o.model.body_pose("BONE_LOWER", 1.0).unwrap(),
        );
        low.then(&up.inverse()).angle_deg()
    };
    let req = request(Mode::Diffeomorphic);
    let scaled = predict_with(
        &st[0],
        &t,
        &req,
        &PredictOptions {
            scale: Some(("posture".into(), 60.0)),
            ..PredictOptions::default()
        },
        &Progress::default(),
    )
    .expect("the scaled prediction builds");
    assert!(
        (hinge(&scaled) - 60.0).abs() < 3.0,
        "scaled {}",
        hinge(&scaled)
    );
    assert!(scaled.model.provenance.iter().any(|l| l.contains("scaled")));

    let laid = predict_with(
        &st[0],
        &t,
        &req,
        &PredictOptions {
            scanner_frame: true,
            ..PredictOptions::default()
        },
        &Progress::default(),
    )
    .expect("the prediction builds");
    assert!((hinge(&laid) - 40.0).abs() < 3.0, "{}", hinge(&laid));
    let into = laid.model.to_state[1];
    // The cohort's second scanners placed the upper bone turned 6 degrees
    // about SI (the placement); the lower one besides turned the hinge.
    let root = match &laid.model.anchor {
        Anchor::Structure(n) => n.clone(),
        a => panic!("{a:?}"),
    };
    let want = if root == "BONE_UPPER" {
        ArticulatedParams::default().placement_deg[2]
    } else {
        into.angle_deg()
    };
    assert!(
        into.angle_deg() > 3.0 && (into.angle_deg() - want).abs() < 1.5,
        "the second scanner: {} deg about {root}",
        into.angle_deg()
    );
    let own = &laid.images[1];
    assert_ne!(
        own.frame_of_reference_uid,
        pair[0].volume.frame_of_reference_uid
    );
    // Checked against the real second scan as before.
    let c = check_prediction(&laid, &st[0], &st[1], &req, &Progress::default()).unwrap();
    let i = c
        .tables
        .structures
        .iter()
        .position(|r| r.name == "BONE_LOWER")
        .unwrap();
    assert!(c.tables.structures[i].check.unwrap().dice > 0.8);
    // Written at its end in its own frame.
    let dir = common::target_dir("posture-scanner-frame");
    let e = export_frame(
        &laid.model,
        &laid.images,
        &pair[0],
        None,
        1.0,
        apply::Show::StartForward,
        &dir,
        &Progress::default(),
    )
    .expect("the export writes");
    let back = loader::load_directory(&dir.join("image"), &Progress::default())
        .expect("the export reads back");
    assert_eq!(
        back.volume.frame_of_reference_uid,
        own.frame_of_reference_uid
    );
    assert!(!e.structure_files.is_empty());
}
