//! `render_view`: one plane of an open dataset, or of a posture model at a
//! time, as a PNG the client is shown.
//!
//! **What is drawn.** The plane is a whole slice of a grid: a dataset's
//! image series (the displayed one, or another by number), or a posture
//! model's first state's grid, the model's anchor frame. Its values are
//! sampled trilinearly at the centre of every pixel of the picture
//! ([`apply::sample`], or [`apply::Sampler`] for a model, which pulls each
//! point back along the path to the scans exactly as the posture window
//! does), windowed into greys. The picture's pixels are square in
//! millimetres - a sagittal plane of 3 mm slices is stretched to its true
//! height - and its longer side is `size` pixels. Rows run as the viewer
//! draws them ([`crate::volume::Volume::extract_slice`]): sagittal and
//! coronal rows superior to inferior, axial rows along the grid's row
//! direction; the answer names the patient direction the picture runs
//! towards to the right and down (`L`, `P`, `I`, ...), so nothing needs to
//! be assumed.
//!
//! **Outlines.** Structures asked for (names or patterns) are outlined one
//! pixel wide in their own colours where their tissue is: a pixel is inside
//! a structure when its point - on a model, the point it came from on the
//! first state, `to_first(y)`, the same pull the image takes - is inside
//! the structure as the viewer fills it ([`PreparedRoi::contains`]: the
//! contours of the nearest slice, even-odd), or inside a segment's mask. The
//! last structure asked is on top.
//!
//! **Nothing else.** No text, no scale, no annotation is burned in; the
//! numbers (slice, window, directions, pixel size) come back beside the
//! picture as JSON, through the redactor like every answer. Only image
//! volumes are drawn - never a planar image, a secondary capture or a
//! scanner's page, the objects that can carry burned-in text of their own -
//! and only of datasets that are open, so the identity gate of
//! `open_dataset` (and `open_archive_study`) has already passed them. The
//! picture travels as an image block, base64 ([`super::super::IMAGE_KEY`]).

use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use super::super::phi::clean_text;
use super::super::session::CarriedImage;
use super::super::{Core, IMAGE_KEY};
use super::session::round2;
use crate::geometry::Vec3;
use crate::posture::apply::{self, Sampler, Show};
use crate::progress::Progress;
use crate::propagate::BoxedMask;
use crate::render::PreparedRoi;
use crate::rtstruct::StructureSet;
use crate::volume::{Grid, Rescale, Volume};
use crate::workflow::graph::catalog::name_matches;
use crate::workflow::select;

/// Most structures outlined in one picture.
pub const MAX_OUTLINED: usize = 64;
/// The picture's longer side, pixels: default and limits.
pub const DEFAULT_SIZE: usize = 512;
pub const MIN_SIZE: usize = 64;
pub const MAX_SIZE: usize = 2048;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RenderArgs {
    /// A dataset handle: one of its image series is drawn. Give this or
    /// `posture`.
    #[serde(default)]
    pub dataset: Option<String>,
    /// With `dataset`: the series number as describe_dataset lists it
    /// (default: the displayed one).
    #[serde(default)]
    pub series: Option<u32>,
    /// A posture model handle (`posture1`, from build_posture_model or
    /// predict_posture): the model drawn at time `t` on the first state's
    /// grid, in the anchor frame.
    #[serde(default)]
    pub posture: Option<String>,
    /// With `posture`: the time, 0 (the first state) to the number of
    /// states less one (default: the last state).
    #[serde(default)]
    pub t: Option<f64>,
    /// With `posture`: `forward` (the default: the first scan carried
    /// along), `backward` (the next scan carried back), `crossfade`,
    /// `difference`, `jacobian` (x 1000), or `carried` (the image laid on
    /// the first state by `carry` / posture_carry, carried along).
    #[serde(default)]
    pub show: Option<String>,
    /// `axial` (the default), `sagittal` or `coronal`: the grid's own
    /// planes (normal along k, i or j).
    #[serde(default)]
    pub plane: Option<String>,
    /// The slice, counted from 0 along the plane's normal (default: the
    /// middle one).
    #[serde(default)]
    pub slice: Option<usize>,
    /// A patient point (LPS, mm) the plane passes through, instead of
    /// `slice`; for a posture model in the anchor frame at time `t`.
    #[serde(default)]
    pub through: Option<[f64; 3]>,
    /// The plane through this structure's centroid instead (on a posture
    /// model: the first state's structure, where the path has it at `t`).
    #[serde(default)]
    pub centre_on: Option<String>,
    /// Window centre and width in the image's values (HU for a CT, the
    /// series' unit otherwise). Default: the series' own window.
    #[serde(default)]
    pub window: Option<[f64; 2]>,
    /// Structures outlined in their colours: names or patterns with `*`
    /// and `?` (case ignored), `["*"]` for all (at most 64). Default: none.
    #[serde(default)]
    pub contours: Vec<String>,
    /// The picture's longer side, pixels (512; 64 to 2048).
    #[serde(default)]
    pub size: Option<usize>,
    /// Also write the PNG into the session's output folder.
    #[serde(default)]
    pub save: bool,
}

/// Where a structure is, as the outlines test it.
enum Region {
    /// An RT structure's contours, prepared on a volume of `Grid`.
    Roi(PreparedRoi, Grid),
    /// A segment's mask on its own lattice.
    Mask(BoxedMask, Grid),
}

impl Region {
    fn contains(&self, p: Vec3) -> bool {
        match self {
            Region::Roi(r, g) => r.contains(g.patient_to_voxel(p)),
            Region::Mask(m, g) => {
                let v = g.patient_to_voxel(p);
                let mut ix = [0usize; 3];
                for a in 0..3 {
                    let x = v[a].round();
                    if x < 0.0 || x >= g.dims[a] as f64 {
                        return false;
                    }
                    ix[a] = x as usize;
                }
                m.get(ix[0], ix[1], ix[2])
            }
        }
    }
}

/// One structure to outline.
struct Outline {
    name: String,
    color: [u8; 3],
    region: Region,
}

/// The plane's grid axis (0: i, sagittal; 1: j, coronal; 2: k, axial).
fn plane_axis(plane: Option<&str>) -> Result<(usize, &'static str)> {
    match plane.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("axial") | Some("transverse") => Ok((2, "axial")),
        Some("sagittal") => Ok((0, "sagittal")),
        Some("coronal") => Ok((1, "coronal")),
        Some(p) => bail!("plane must be axial, sagittal or coronal (got '{p}')"),
    }
}

/// The patient direction a unit vector points most along: `L`, `R`,
/// `P`, `A`, `S` or `I` (LPS: +x left, +y posterior, +z superior).
fn toward(d: Vec3) -> &'static str {
    let (ax, ay, az) = (d.x.abs(), d.y.abs(), d.z.abs());
    if ax >= ay && ax >= az {
        if d.x >= 0.0 {
            "L"
        } else {
            "R"
        }
    } else if ay >= az {
        if d.y >= 0.0 {
            "P"
        } else {
            "A"
        }
    } else if d.z >= 0.0 {
        "S"
    } else {
        "I"
    }
}

fn axis_dir(g: &Grid, a: usize) -> Vec3 {
    match a {
        0 => g.row_dir,
        1 => g.col_dir,
        _ => g.normal,
    }
}

/// The slice index a point lies on, checked against the grid.
fn slice_through(g: &Grid, axis: usize, p: Vec3) -> Result<usize> {
    let v = g.patient_to_voxel(p)[axis].round();
    if v < 0.0 || v >= g.dims[axis] as f64 {
        bail!(
            "the point lies outside the grid along the plane's normal (slice {v} of 0 to {})",
            g.dims[axis] - 1
        );
    }
    Ok(v as usize)
}

/// What was drawn.
struct Picture {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
    /// Per outline, whether any of its edge reached the picture.
    drawn: Vec<bool>,
    pixel_mm: f64,
    right: &'static str,
    down: &'static str,
}

/// The plane `index` along `axis` of `grid`, `size` pixels on its longer
/// side. `value` gives the stored value at a patient point (`None`
/// outside: black), windowed by `window_raw` (centre, width in stored
/// units); `back` takes a point of the plane to where the outlines are
/// tested.
#[allow(clippy::too_many_arguments)]
fn draw(
    grid: &Grid,
    axis: usize,
    index: usize,
    size: usize,
    value: &(dyn Fn(Vec3) -> Option<f32> + Sync),
    back: &(dyn Fn(Vec3) -> Vec3 + Sync),
    outlines: &[Outline],
    window_raw: (f32, f32),
) -> Picture {
    let (b, c) = match axis {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    // Sagittal and coronal rows run superior to inferior: k reversed.
    let flip = axis != 2;
    let (nb, nc) = (grid.dims[b].max(1), grid.dims[c].max(1));
    let (wmm, hmm) = (nb as f64 * grid.spacing[b], nc as f64 * grid.spacing[c]);
    let scale = size as f64 / wmm.max(hmm).max(1e-9);
    let w = ((wmm * scale).round() as usize).max(1);
    let h = ((hmm * scale).round() as usize).max(1);
    let point = |x: usize, y: usize| -> Vec3 {
        let u = (x as f64 + 0.5) / w as f64 * nb as f64 - 0.5;
        let r = (y as f64 + 0.5) / h as f64 * nc as f64 - 0.5;
        let vc = if flip { (nc as f64 - 1.0) - r } else { r };
        let mut ijk = [0f64; 3];
        ijk[axis] = index as f64;
        ijk[b] = u;
        ijk[c] = vc;
        grid.voxel_to_patient(ijk[0], ijk[1], ijk[2])
    };
    let (centre, width) = (window_raw.0, window_raw.1.max(f32::MIN_POSITIVE));
    let lo = centre - width * 0.5;
    let mut grey = vec![0u8; w * h];
    let mut inside = vec![0u64; if outlines.is_empty() { 0 } else { w * h }];
    grey.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            *o = match value(point(x, y)) {
                Some(v) => (((v - lo) / width).clamp(0.0, 1.0) * 255.0).round() as u8,
                None => 0,
            };
        }
    });
    if !outlines.is_empty() {
        inside.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            for (x, o) in row.iter_mut().enumerate() {
                let q = back(point(x, y));
                *o = outlines.iter().enumerate().fold(0u64, |acc, (r, s)| {
                    if s.region.contains(q) {
                        acc | 1 << r
                    } else {
                        acc
                    }
                });
            }
        });
    }
    let mut rgb = vec![0u8; w * h * 3];
    let mut drawn = vec![false; outlines.len()];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let g = grey[i];
            let mut px = [g, g, g];
            if !inside.is_empty() && inside[i] != 0 {
                let near = |dx: i64, dy: i64| -> u64 {
                    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        return 0;
                    }
                    inside[ny as usize * w + nx as usize]
                };
                let all = near(1, 0) & near(-1, 0) & near(0, 1) & near(0, -1);
                let edge = inside[i] & !all;
                if edge != 0 {
                    let r = 63 - edge.leading_zeros() as usize;
                    px = outlines[r].color;
                    let mut e = edge;
                    while e != 0 {
                        let k = e.trailing_zeros() as usize;
                        drawn[k] = true;
                        e &= e - 1;
                    }
                }
            }
            rgb[i * 3..i * 3 + 3].copy_from_slice(&px);
        }
    }
    let down_dir = if flip {
        axis_dir(grid, c) * -1.0
    } else {
        axis_dir(grid, c)
    };
    Picture {
        w,
        h,
        rgb,
        drawn,
        pixel_mm: 1.0 / scale,
        right: toward(axis_dir(grid, b)),
        down: toward(down_dir),
    }
}

fn png(p: &Picture) -> Result<Vec<u8>> {
    use image::ImageEncoder as _;
    let mut buf = Vec::new();
    image::codecs::png::PngEncoder::new(&mut buf)
        .write_image(
            &p.rgb,
            p.w as u32,
            p.h as u32,
            image::ExtendedColorType::Rgb8,
        )
        .context("encode the PNG")?;
    Ok(buf)
}

/// The structures of a structure set the patterns name, as outlines on
/// `vol` (whose geometry the contours are prepared in).
fn set_outlines(ss: &StructureSet, vol: &Volume, patterns: &[String]) -> Vec<Outline> {
    ss.rois
        .iter()
        .filter(|r| !r.is_poi() && !r.contours.is_empty())
        .filter(|r| patterns.iter().any(|p| name_matches(p, &r.name)))
        .take(MAX_OUTLINED)
        .map(|r| Outline {
            name: r.name.clone(),
            color: r.color,
            region: Region::Roi(PreparedRoi::new(vol, r), vol.grid()),
        })
        .collect()
}

/// The answer's common part.
#[allow(clippy::too_many_arguments)]
fn answer(
    pic: &Picture,
    plane: &str,
    index: usize,
    slices: usize,
    window: (f32, f32),
    unit: &str,
    outlines: &[Outline],
    notes: Vec<String>,
) -> Result<Value> {
    let bytes = png(pic)?;
    let mut v = json!({
        "width": pic.w,
        "height": pic.h,
        "plane": plane,
        "slice": index,
        "slices": slices,
        "pixel_mm": round2(pic.pixel_mm),
        "right": pic.right,
        "down": pic.down,
        "window": [round2(window.0 as f64), round2(window.1 as f64)],
        "unit": unit,
        "outlined": outlines.iter().zip(&pic.drawn).map(|(o, &d)| json!({
            "structure": clean_text(&o.name),
            "color": o.color,
            "on_this_plane": d,
        })).collect::<Vec<_>>(),
        "drawn": "the image and the outlines asked for, no text: the numbers are here",
    });
    if !notes.is_empty() {
        v["notes"] = json!(notes.iter().map(|n| clean_text(n)).collect::<Vec<_>>());
    }
    v[IMAGE_KEY] = json!(base64::engine::general_purpose::STANDARD.encode(&bytes));
    v["png_bytes"] = json!(bytes.len());
    Ok(v)
}

/// Write the picture into the output folder, when asked; its path as
/// reported.
fn save_png(core: &mut Core, v: &mut Value, stem: &str) -> Result<()> {
    let b64 = v[IMAGE_KEY].as_str().unwrap_or_default().to_string();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64)
        .context("the picture")?;
    let dir = core.session.out_dir()?.join("views");
    std::fs::create_dir_all(&dir)?;
    let safe: String = stem
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mut path = dir.join(format!("{safe}.png"));
    let mut n = 1;
    while path.exists() {
        n += 1;
        path = dir.join(format!("{safe}-{n}.png"));
    }
    std::fs::write(&path, bytes)?;
    v["file"] = json!(path.to_string_lossy());
    Ok(())
}

pub fn render_view(core: &mut Core, a: RenderArgs, p: &Progress) -> Result<Value> {
    let size = a.size.unwrap_or(DEFAULT_SIZE).clamp(MIN_SIZE, MAX_SIZE);
    let (axis, plane) = plane_axis(a.plane.as_deref())?;
    let given = [
        a.slice.is_some(),
        a.through.is_some(),
        a.centre_on.is_some(),
    ]
    .iter()
    .filter(|&&x| x)
    .count();
    if given > 1 {
        bail!("give one of slice, through and centre_on");
    }
    if let Some([_, w]) = a.window {
        if w.is_nan() || w <= 0.0 {
            bail!("the window's width must be above zero");
        }
    }
    let (mut v, stem) = match (&a.dataset, &a.posture) {
        (Some(_), Some(_)) => bail!("give a dataset or a posture model, not both"),
        (None, None) => bail!("give a dataset (ds1) or a posture model (posture1)"),
        (Some(id), None) => {
            if a.t.is_some() || a.show.is_some() {
                bail!("t and show are for a posture model");
            }
            let v = dataset_view(core, id, &a, axis, plane, size, p)?;
            (v, format!("{id}-{plane}"))
        }
        (None, Some(id)) => {
            if a.series.is_some() {
                bail!("series is for a dataset; a posture model draws its first state's grid");
            }
            let v = posture_view(core, id, &a, axis, plane, size)?;
            (v, format!("{id}-{plane}"))
        }
    };
    if a.save {
        save_png(core, &mut v, &stem)?;
    }
    Ok(v)
}

fn dataset_view(
    core: &mut Core,
    id: &str,
    a: &RenderArgs,
    axis: usize,
    plane: &str,
    size: usize,
    p: &Progress,
) -> Result<Value> {
    let ds = core.session.dataset(id)?;
    let si = core.session.series_index(ds, a.series)?;
    let info = ds.study.series[si].clone();
    let active = si == ds.study.active_series;
    let own_window = ds.study.default_window;
    let vol = core.session.volume(id, si, p)?;
    if vol.is_empty() {
        bail!("series {} of {id} has no voxels", si + 1);
    }
    let grid = vol.grid();
    let ds = core.session.dataset(id)?;
    let mut notes = Vec::new();
    let index = if let Some(name) = &a.centre_on {
        let s = core.session.structure(id, name, None)?;
        let mask = s.mask_on(&grid)?;
        let c = centroid(&mask, &grid).ok_or_else(|| anyhow!("'{name}' is empty"))?;
        slice_through(&grid, axis, c)?
    } else if let Some(pt) = a.through {
        slice_through(&grid, axis, Vec3::new(pt[0], pt[1], pt[2]))?
    } else {
        a.slice.unwrap_or(grid.dims[axis] / 2)
    };
    if index >= grid.dims[axis] {
        bail!(
            "slice {index}: the {plane} planes of series {} run 0 to {}",
            si + 1,
            grid.dims[axis] - 1
        );
    }
    // The outlines: RT structures on this frame of reference, segments.
    let mut outlines = Vec::new();
    if !a.contours.is_empty() {
        let for_uid = &vol.frame_of_reference_uid;
        let mut matched = 0usize;
        for e in select::list(&ds.study) {
            if !a.contours.iter().any(|pat| name_matches(pat, &e.name)) {
                continue;
            }
            matched += 1;
            if outlines.len() >= MAX_OUTLINED {
                continue;
            }
            match e.kind {
                select::Kind::Roi => {
                    let ss = &ds.study.structure_sets[e.set];
                    if !ss.frame_of_reference_uid.is_empty()
                        && !for_uid.is_empty()
                        && &ss.frame_of_reference_uid != for_uid
                    {
                        notes.push(format!(
                            "'{}' is on another frame of reference than series {}: not drawn",
                            e.name,
                            si + 1
                        ));
                        continue;
                    }
                    let roi = &ss.rois[e.idx];
                    if roi.is_poi() || roi.contours.is_empty() {
                        continue;
                    }
                    outlines.push(Outline {
                        name: e.name.clone(),
                        color: e.color,
                        region: Region::Roi(PreparedRoi::new(&vol, roi), grid.clone()),
                    });
                }
                select::Kind::Segment => {
                    let Some(s) = select::structure(&ds.study, &e) else {
                        continue;
                    };
                    if let select::Source::Mask { mask, grid: g } = s.source {
                        outlines.push(Outline {
                            name: e.name.clone(),
                            color: e.color,
                            region: Region::Mask(mask, g),
                        });
                    }
                }
            }
        }
        if matched == 0 {
            notes.push(format!(
                "no structure of {id} matches {}",
                a.contours.join(", ")
            ));
        } else if matched > MAX_OUTLINED {
            notes.push(format!(
                "{matched} structures match: the first {MAX_OUTLINED} are outlined"
            ));
        }
    }
    let rescale = vol.rescale;
    let window = match a.window {
        Some([c, w]) => (c as f32, w as f32),
        None if active => own_window,
        None => fallback_window(&vol, info.hounsfield()),
    };
    let window_raw = rescale.window_to_raw(window);
    let value = |q: Vec3| apply::sample(&vol, q);
    let pic = draw(
        &grid,
        axis,
        index,
        size,
        &value,
        &|q| q,
        &outlines,
        window_raw,
    );
    let mut v = answer(
        &pic,
        plane,
        index,
        grid.dims[axis],
        window,
        info.unit(),
        &outlines,
        notes,
    )?;
    v["dataset"] = json!(id);
    v["series"] = json!(si + 1);
    v["modality"] = json!(clean_text(&info.modality));
    Ok(v)
}

/// A window for a series that is not the displayed one: the soft-tissue
/// window of a Hounsfield CT, else the values present.
fn fallback_window(vol: &Volume, hounsfield: bool) -> (f32, f32) {
    if hounsfield {
        return (40.0, 400.0);
    }
    let (lo, hi) = vol.value_range();
    (
        ((lo + hi) * 0.5) as f32,
        ((hi - lo) as f32).max(vol.rescale.min_width()),
    )
}

/// The centroid of a mask on `grid`, patient mm. The sum runs in a fixed
/// order (slice by slice), so the answer does not depend on threads.
fn centroid(mask: &[u8], grid: &Grid) -> Option<Vec3> {
    let [nx, ny, _] = grid.dims;
    let (mut s, mut n) = ([0f64; 3], 0u64);
    for (idx, &m) in mask.iter().enumerate() {
        if m == 0 {
            continue;
        }
        let (i, j, k) = (idx % nx, (idx / nx) % ny, idx / (nx * ny));
        s[0] += i as f64;
        s[1] += j as f64;
        s[2] += k as f64;
        n += 1;
    }
    (n > 0).then(|| {
        let n = n as f64;
        grid.voxel_to_patient(s[0] / n, s[1] / n, s[2] / n)
    })
}

fn posture_view(
    core: &mut Core,
    id: &str,
    a: &RenderArgs,
    axis: usize,
    plane: &str,
    size: usize,
) -> Result<Value> {
    let h = core.session.posture(id)?;
    let model = &h.outcome.model;
    let span = model.span();
    let t = a.t.unwrap_or(span);
    if !(0.0..=span).contains(&t) {
        bail!("t must be within 0 to {span}");
    }
    let carried =
        matches!(a.show.as_deref().map(str::trim), Some(s) if s.eq_ignore_ascii_case("carried"));
    let show = if carried {
        Show::StartForward
    } else {
        match a.show.as_deref() {
            None => Show::StartForward,
            Some(s) => Show::from_key(s).ok_or_else(|| {
                anyhow!(
                    "show must be forward, backward, crossfade, difference, jacobian or carried \
                     (got '{s}')"
                )
            })?,
        }
    };
    let c: Option<&CarriedImage> = if carried {
        Some(h.carried.as_ref().ok_or_else(|| {
            anyhow!(
                "{id} carries no other image: lay one on it with posture_carry (or carry on \
                 build_posture_model)"
            )
        })?)
    } else {
        None
    };
    let frame = model.frame(t);
    let grid = model.grid.clone();
    let mut notes = Vec::new();
    let index = if let Some(name) = &a.centre_on {
        let ss = h
            .first_set
            .as_ref()
            .ok_or_else(|| anyhow!("the first state of {id} has no structure set"))?;
        let roi = ss
            .rois
            .iter()
            .find(|r| r.name.trim().eq_ignore_ascii_case(name.trim()) && !r.contours.is_empty())
            .ok_or_else(|| anyhow!("no structure '{name}' on the first state of {id}"))?;
        let g0 = h.first_volume.grid();
        let mask = crate::segmentation::rasterize_roi(&g0, roi)
            .ok_or_else(|| anyhow!("'{name}' has no contour on the first state's grid"))?;
        let c0 = centroid(&mask, &g0).ok_or_else(|| anyhow!("'{name}' is empty"))?;
        slice_through(&grid, axis, frame.forward.map(c0))?
    } else if let Some(pt) = a.through {
        slice_through(&grid, axis, Vec3::new(pt[0], pt[1], pt[2]))?
    } else {
        a.slice.unwrap_or(grid.dims[axis] / 2)
    };
    if index >= grid.dims[axis] {
        bail!(
            "slice {index}: the {plane} planes of {id} run 0 to {}",
            grid.dims[axis] - 1
        );
    }
    let outlines = match (&h.first_set, a.contours.is_empty()) {
        (_, true) => Vec::new(),
        (None, false) => {
            notes.push("the first state has no structure set: nothing outlined".into());
            Vec::new()
        }
        (Some(ss), false) => {
            let o = set_outlines(ss, &h.first_volume, &a.contours);
            if o.is_empty() {
                notes.push(format!(
                    "no structure of the first state matches {}",
                    a.contours.join(", ")
                ));
            }
            o
        }
    };
    let back = |y: Vec3| frame.to_first.map(y);
    let (pic, window, unit) = match c {
        Some(c) => {
            let window = a.window.map_or(c.window, |[x, w]| (x as f32, w as f32));
            let value = |y: Vec3| apply::sample(&c.image, c.to_other.map(frame.to_first.map(y)));
            let pic = draw(
                &grid,
                axis,
                index,
                size,
                &value,
                &back,
                &outlines,
                c.image.rescale.window_to_raw(window),
            );
            (pic, window, c.unit.clone())
        }
        None => {
            let images: &[Arc<Volume>] = &h.outcome.images;
            let sampler = Sampler::new(model, images, &frame, show)?;
            let rescale: Rescale = sampler.rescale();
            let window = match a.window {
                Some([x, w]) => (x as f32, w as f32),
                None => show.window().unwrap_or(h.window),
            };
            let value = |y: Vec3| Some(sampler.value(y));
            let pic = draw(
                &grid,
                axis,
                index,
                size,
                &value,
                &back,
                &outlines,
                rescale.window_to_raw(window),
            );
            let unit = match show {
                Show::Jacobian => "x 1000 (1000: no change)".to_string(),
                _ => h.unit.clone(),
            };
            (pic, window, unit)
        }
    };
    let mut v = answer(
        &pic,
        plane,
        index,
        grid.dims[axis],
        window,
        &unit,
        &outlines,
        notes,
    )?;
    v["posture"] = json!(id);
    v["t"] = json!(t);
    if let Some(x) = model.param_at(t) {
        v["posture_parameter"] = json!(round2(x));
    }
    v["show"] = json!(if carried { "carried" } else { show.key() });
    v["frame"] = json!(
        "the first state's grid, in the anchor frame (the first state's patient coordinates)"
    );
    if crate::workflow::posture::is_predicted(model) {
        v["predicted"] = json!("the second state is a prediction from a template, not a scan");
    }
    Ok(v)
}
