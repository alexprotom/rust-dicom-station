//! Structures as surfaces for other programs: STL, OBJ and OpenUSD.
//!
//! The surfaces are the 3D pane's own ([`crate::mesh3d`]): an RT structure
//! is filled into a mask from its contours and wrapped by surface nets, a
//! segment's voxels are wrapped the same way, both smoothed three times.
//! What is written is what the scene shows, for a 3D printer, a mesh
//! editor, 3D Slicer, or an OpenUSD scene in NVIDIA Omniverse (where
//! MONAI-Physio puts its anatomy too).
//!
//! **Coordinates.** Patient coordinates, DICOM LPS, in millimetres, as
//! everywhere in the program: +x towards the patient's left, +y posterior,
//! +z superior. Each file says so where its format has a place for it:
//!
//! - **STL**: binary, one solid per file and one file per structure. The
//!   80-byte header starts with `SPACE=LPS`, the tag 3D Slicer writes into
//!   its own STL and reads back to place a model; without it Slicer would
//!   take the file as RAS and mirror it front to back and left to right.
//! - **OBJ**: one file, an `o` object and a material per structure, the
//!   colours in the `.mtl` beside it; a `# SPACE=LPS` comment, Slicer's tag
//!   again.
//! - **OpenUSD**: a `.usda` text layer: `upAxis = "Z"` (superior up),
//!   `metersPerUnit = 0.001` (millimetres), one `Mesh` prim per structure
//!   under `/Structures` with its display colour, normals per vertex and its
//!   DICOM name in `customData` (a prim's own name is limited to letters,
//!   digits and `_`). The phases of a 4D group go into one layer with a time
//!   sample per phase ([`write_usd_frames`]): each phase is meshed on its
//!   own, so the topology changes from sample to sample, which USD allows.
//!
//! **Winding.** Each surface is turned outward and counter-clockwise seen
//! from outside - the right-handed orientation the three formats assume -
//! by the sign of its enclosed volume, and its normals are recomputed from
//! the oriented triangles (area-weighted), so a file never depends on the
//! order the mesher happened to emit.
//!
//! **Names.** File and prim names come from the structure names: anything
//! but ASCII letters, digits, `-` and `_` becomes `_` (in a prim name `-`
//! too, and a leading digit is prefixed with `_`); a name used twice gets
//! `_2`, `_3`. Every path written is held to the program's path limit
//! ([`crate::pathlen`]).

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use crate::mesh3d::{self, GridGeom};
use crate::rtstruct::{Roi, StructureSet};
use crate::segmentation::Segmentation;
use crate::volume::{Grid, Volume};

/// One structure's surface, in patient coordinates (mm).
#[derive(Clone, Debug)]
pub struct Surface {
    /// The structure's or segment's name, as DICOM has it.
    pub name: String,
    pub color: [u8; 3],
    pub verts: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
}

/// The formats a set of surfaces can be written in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    /// Binary STL, one file per structure into a folder.
    Stl,
    /// Wavefront OBJ with its `.mtl`, every structure in one file.
    Obj,
    /// OpenUSD, a `.usda` text layer.
    Usd,
}

impl Format {
    pub const ALL: [Format; 3] = [Format::Stl, Format::Obj, Format::Usd];

    /// The word the MCP tool and the command line take.
    pub fn key(self) -> &'static str {
        match self {
            Format::Stl => "stl",
            Format::Obj => "obj",
            Format::Usd => "usd",
        }
    }

    pub fn from_key(s: &str) -> Option<Format> {
        match s.trim().to_ascii_lowercase().as_str() {
            "stl" => Some(Format::Stl),
            "obj" => Some(Format::Obj),
            "usd" | "usda" | "openusd" => Some(Format::Usd),
            _ => None,
        }
    }

    /// What a menu calls it.
    pub fn label(self) -> &'static str {
        match self {
            Format::Stl => "STL, one file per structure",
            Format::Obj => "OBJ with colours",
            Format::Usd => "OpenUSD (.usda)",
        }
    }

    /// The extension of the file written (STL: of each file in the folder).
    pub fn extension(self) -> &'static str {
        match self {
            Format::Stl => "stl",
            Format::Obj => "obj",
            Format::Usd => "usda",
        }
    }

    /// Whether the target is a folder (STL) rather than one file.
    pub fn writes_folder(self) -> bool {
        self == Format::Stl
    }
}

// ------------------------------------------------------------ the surfaces --

fn surface(name: &str, color: [u8; 3], verts: Vec<[f32; 3]>, tris: Vec<[u32; 3]>) -> Surface {
    Surface {
        name: name.to_string(),
        color,
        verts,
        tris,
    }
}

/// The surfaces of the structures of `ss` that `wanted` keeps, in the set's
/// order. A structure with no closed contour (a point of interest) has no
/// surface and is left out.
pub fn of_structures(
    ss: &StructureSet,
    wanted: &(dyn Fn(usize, &Roi) -> bool + Sync),
) -> Vec<Surface> {
    ss.rois
        .par_iter()
        .enumerate()
        .filter(|(i, roi)| wanted(*i, roi))
        .filter_map(|(i, roi)| {
            mesh3d::build_roi_mesh(i, roi).map(|m| surface(&roi.name, roi.color, m.verts, m.tris))
        })
        .collect()
}

/// The surfaces of these segments, on the grid of `vol` (the image they are
/// shown on), in the order given. An empty segment has no surface.
pub fn of_segments(segs: &[&Segmentation], vol: &Volume) -> Vec<Surface> {
    let geom = GridGeom::of(vol);
    segs.par_iter()
        .filter_map(|s| {
            let (grid, gdims, lo, stride) = s.mesh_grid()?;
            let (verts, _, tris) = mesh3d::mesh_from_mask(&grid, gdims, lo, stride, &geom)?;
            Some(surface(&s.name, s.color, verts, tris))
        })
        .collect()
}

/// The surface of a mask on `grid` (one byte per voxel, the voxels of
/// value 1 inside), the way a segment's is made; `None` when it is empty.
pub fn of_mask(name: &str, color: [u8; 3], mask: &[u8], grid: &Grid) -> Option<Surface> {
    let [nx, ny, nz] = grid.dims;
    if mask.len() != nx * ny * nz {
        return None;
    }
    let seg = Segmentation::from_label_map(name.to_string(), color, grid.dims, mask, 1);
    let (cells, gdims, lo, stride) = seg.mesh_grid()?;
    let geom = GridGeom {
        origin: grid.origin,
        row_dir: grid.row_dir,
        col_dir: grid.col_dir,
        normal: grid.normal,
        spacing: grid.spacing,
    };
    let (verts, _, tris) = mesh3d::mesh_from_mask(&cells, gdims, lo, stride, &geom)?;
    Some(surface(name, color, verts, tris))
}

/// Six times the volume a closed surface encloses, signed: positive when
/// its triangles turn counter-clockwise seen from outside. In `f64` and in
/// triangle order, so the sign does not depend on the thread count.
fn signed_volume6(s: &Surface) -> f64 {
    let v = |i: u32| {
        let p = s.verts[i as usize];
        [p[0] as f64, p[1] as f64, p[2] as f64]
    };
    s.tris
        .iter()
        .map(|t| {
            let (a, b, c) = (v(t[0]), v(t[1]), v(t[2]));
            a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0])
        })
        .sum()
}

/// The triangles turned outward (counter-clockwise from outside).
fn outward(s: &Surface) -> Vec<[u32; 3]> {
    if signed_volume6(s) < 0.0 {
        s.tris.iter().map(|t| [t[0], t[2], t[1]]).collect()
    } else {
        s.tris.clone()
    }
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(v: [f32; 3]) -> [f32; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n > 0.0 {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// A triangle's normal, unit length, outward for an oriented triangle.
fn face_normal(verts: &[[f32; 3]], t: [u32; 3]) -> [f32; 3] {
    let (a, b, c) = (
        verts[t[0] as usize],
        verts[t[1] as usize],
        verts[t[2] as usize],
    );
    unit(cross(sub(b, a), sub(c, a)))
}

/// Per-vertex normals of oriented triangles, area-weighted (the cross
/// product's length is twice the area), summed in triangle order.
fn vertex_normals(verts: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut n = vec![[0.0f32; 3]; verts.len()];
    for t in tris {
        let (a, b, c) = (
            verts[t[0] as usize],
            verts[t[1] as usize],
            verts[t[2] as usize],
        );
        let f = cross(sub(b, a), sub(c, a));
        for &i in t {
            let m = &mut n[i as usize];
            m[0] += f[0];
            m[1] += f[1];
            m[2] += f[2];
        }
    }
    n.into_iter().map(unit).collect()
}

// ------------------------------------------------------------------ names --

/// A name for a file: ASCII letters, digits, `-` and `_`, the rest `_`.
fn file_stem(name: &str) -> String {
    let s: String = name
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "structure".to_string()
    } else {
        s
    }
}

/// A name for a USD prim: an identifier, `[A-Za-z_][A-Za-z0-9_]*`.
fn prim_name(name: &str) -> String {
    let s: String = file_stem(name)
        .chars()
        .map(|c| if c == '-' { '_' } else { c })
        .collect();
    if s.starts_with(|c: char| c.is_ascii_digit()) {
        format!("_{s}")
    } else {
        s
    }
}

/// `names` made unique, case-insensitively (two files that differ only in
/// case are one file on Windows and macOS): the second `GTV` is `GTV_2`.
fn unique(names: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for n in names {
        let mut candidate = n.clone();
        let mut k = 1;
        while seen.iter().any(|s| s.eq_ignore_ascii_case(&candidate)) {
            k += 1;
            candidate = format!("{n}_{k}");
        }
        seen.push(candidate.clone());
        out.push(candidate);
    }
    out
}

/// Escape a string for a USD string literal.
fn usd_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn checked(path: &Path) -> Result<()> {
    crate::pathlen::check(path)
}

// ---------------------------------------------------------------- writing --

/// Write `surfaces` in `format`: into the folder `target` for STL (one file
/// per structure, the folder made if it is missing), to the file `target`
/// otherwise (its extension set to the format's). Returns the files
/// written.
pub fn write(format: Format, surfaces: &[Surface], target: &Path) -> Result<Vec<PathBuf>> {
    if surfaces.is_empty() {
        bail!("no surface to write: none of the structures has a closed contour");
    }
    match format {
        Format::Stl => write_stl(surfaces, target),
        Format::Obj => write_obj(surfaces, &target.with_extension("obj")),
        Format::Usd => {
            let path = target.with_extension("usda");
            write_usd_frames(&[(String::new(), surfaces.to_vec())], &path, 1.0)?;
            Ok(vec![path])
        }
    }
}

/// One binary STL per surface into `dir`.
pub fn write_stl(surfaces: &[Surface], dir: &Path) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let stems = unique(surfaces.iter().map(|s| file_stem(&s.name)));
    let mut written = Vec::new();
    for (s, stem) in surfaces.iter().zip(stems) {
        let path = dir.join(format!("{stem}.stl"));
        checked(&path)?;
        let tris = outward(s);
        let mut buf = Vec::with_capacity(84 + 50 * tris.len());
        // The header: Slicer's coordinate tag first, then what it is.
        let mut header = format!("SPACE=LPS rust-dicom-station {}", s.name).into_bytes();
        header.resize(80, b' ');
        buf.extend_from_slice(&header[..80]);
        buf.extend_from_slice(&(tris.len() as u32).to_le_bytes());
        for t in &tris {
            for x in face_normal(&s.verts, *t) {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            for &i in t {
                for x in s.verts[i as usize] {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
            buf.extend_from_slice(&0u16.to_le_bytes());
        }
        std::fs::write(&path, &buf).with_context(|| format!("write {}", path.display()))?;
        written.push(path);
    }
    Ok(written)
}

/// Every surface into one OBJ, with its materials in an `.mtl` beside it.
pub fn write_obj(surfaces: &[Surface], path: &Path) -> Result<Vec<PathBuf>> {
    let mtl = path.with_extension("mtl");
    checked(path)?;
    checked(&mtl)?;
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    }
    let names = unique(surfaces.iter().map(|s| file_stem(&s.name)));
    let mtl_name = mtl
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();

    let mut m = String::from("# Rust DICOM Station: structure colours\n");
    for (s, n) in surfaces.iter().zip(&names) {
        let [r, g, b] = s.color.map(|c| c as f32 / 255.0);
        m.push_str(&format!(
            "\nnewmtl {n}\nKa 0 0 0\nKd {r} {g} {b}\nKs 0 0 0\nd 1\nillum 1\n"
        ));
    }

    let mut o = std::io::BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?,
    );
    writeln!(o, "# Rust DICOM Station: structures as surfaces")?;
    writeln!(o, "# SPACE=LPS")?;
    writeln!(o, "# units: mm, patient coordinates (DICOM LPS)")?;
    writeln!(o, "mtllib {mtl_name}")?;
    // OBJ indices are 1-based and count every vertex written before.
    let mut base = 1usize;
    for (s, n) in surfaces.iter().zip(&names) {
        let tris = outward(s);
        let normals = vertex_normals(&s.verts, &tris);
        writeln!(o, "\no {n}")?;
        writeln!(o, "usemtl {n}")?;
        for v in &s.verts {
            writeln!(o, "v {} {} {}", v[0], v[1], v[2])?;
        }
        for v in &normals {
            writeln!(o, "vn {} {} {}", v[0], v[1], v[2])?;
        }
        for t in &tris {
            let (a, b, c) = (
                t[0] as usize + base,
                t[1] as usize + base,
                t[2] as usize + base,
            );
            writeln!(o, "f {a}//{a} {b}//{b} {c}//{c}")?;
        }
        base += s.verts.len();
    }
    o.flush()?;
    drop(o);
    std::fs::write(&mtl, m).with_context(|| format!("write {}", mtl.display()))?;
    Ok(vec![path.to_path_buf(), mtl])
}

/// One structure in one frame: its surface and its triangles turned outward,
/// or `None` where the frame lacks it.
type InFrame<'a> = Option<(&'a Surface, Vec<[u32; 3]>)>;

/// Write one or more frames of surfaces as an OpenUSD text layer at `path`.
///
/// One frame is a still scene. Several are the phases of a 4D group: each
/// structure is one `Mesh` prim whose points, normals and faces carry a
/// time sample per frame (at time codes 0, 1, 2, ...), played at
/// `frames_per_second`; a structure missing from a frame is hidden there.
/// A frame's label (`"phase 30%"`) is kept in the layer's documentation.
pub fn write_usd_frames(
    frames: &[(String, Vec<Surface>)],
    path: &Path,
    frames_per_second: f64,
) -> Result<()> {
    checked(path)?;
    if frames.is_empty() || frames.iter().all(|(_, s)| s.is_empty()) {
        bail!("no surface to write");
    }
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    }
    // The structures of every frame, by name, in order of first appearance.
    let mut order: Vec<(String, [u8; 3])> = Vec::new();
    for (_, surfaces) in frames {
        for s in surfaces {
            if !order.iter().any(|(n, _)| n == &s.name) {
                order.push((s.name.clone(), s.color));
            }
        }
    }
    let prims = unique(order.iter().map(|(n, _)| prim_name(n)));
    let animated = frames.len() > 1;

    let mut o = std::io::BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?,
    );
    writeln!(o, "#usda 1.0")?;
    writeln!(o, "(")?;
    writeln!(o, "    defaultPrim = \"Structures\"")?;
    let labels: Vec<&str> = frames
        .iter()
        .map(|(l, _)| l.as_str())
        .filter(|l| !l.is_empty())
        .collect();
    let mut doc =
        "Rust DICOM Station: structures in patient coordinates (DICOM LPS, mm)".to_string();
    if animated && !labels.is_empty() {
        doc.push_str(&format!(
            "; time codes 0-{}: {}",
            frames.len() - 1,
            labels.join(", ")
        ));
    }
    writeln!(o, "    doc = {}", usd_string(&doc))?;
    writeln!(o, "    metersPerUnit = 0.001")?;
    writeln!(o, "    upAxis = \"Z\"")?;
    if animated {
        writeln!(o, "    startTimeCode = 0")?;
        writeln!(o, "    endTimeCode = {}", frames.len() - 1)?;
        writeln!(
            o,
            "    timeCodesPerSecond = {}",
            frames_per_second.max(1e-3)
        )?;
    }
    writeln!(o, ")")?;
    writeln!(o)?;
    writeln!(o, "def Xform \"Structures\"")?;
    writeln!(o, "{{")?;
    for ((name, color), prim) in order.iter().zip(&prims) {
        // This structure in every frame (None where a frame lacks it).
        let per_frame: Vec<InFrame<'_>> = frames
            .iter()
            .map(|(_, surfaces)| {
                surfaces
                    .iter()
                    .find(|s| &s.name == name)
                    .map(|s| (s, outward(s)))
            })
            .collect();
        writeln!(o, "    def Mesh \"{prim}\" (")?;
        writeln!(o, "        customData = {{")?;
        writeln!(o, "            string dicomName = {}", usd_string(name))?;
        writeln!(o, "        }}")?;
        writeln!(o, "    )")?;
        writeln!(o, "    {{")?;
        writeln!(o, "        uniform bool doubleSided = 0")?;
        writeln!(o, "        uniform token orientation = \"rightHanded\"")?;
        writeln!(o, "        uniform token subdivisionScheme = \"none\"")?;
        let [r, g, b] = color.map(|c| c as f32 / 255.0);
        writeln!(
            o,
            "        color3f[] primvars:displayColor = [({r}, {g}, {b})] ("
        )?;
        writeln!(o, "            interpolation = \"constant\"")?;
        writeln!(o, "        )")?;
        // Each attribute either as one value or as samples per frame.
        let attribute = |o: &mut dyn Write,
                         decl: &str,
                         value: &dyn Fn(&Surface, &[[u32; 3]]) -> String|
         -> Result<()> {
            if animated {
                writeln!(o, "        {decl}.timeSamples = {{")?;
                for (k, f) in per_frame.iter().enumerate() {
                    let v = match f {
                        Some((s, tris)) => value(s, tris),
                        None => "[]".to_string(),
                    };
                    writeln!(o, "            {k}: {v},")?;
                }
                writeln!(o, "        }}")?;
            } else if let Some(Some((s, tris))) = per_frame.first() {
                writeln!(o, "        {decl} = {}", value(s, tris))?;
            }
            Ok(())
        };
        attribute(&mut o, "int[] faceVertexCounts", &|_, tris| {
            format!("[{}]", vec!["3"; tris.len()].join(", "))
        })?;
        attribute(&mut o, "int[] faceVertexIndices", &|_, tris| {
            let mut s = String::with_capacity(tris.len() * 18 + 2);
            s.push('[');
            for (k, t) in tris.iter().enumerate() {
                if k > 0 {
                    s.push_str(", ");
                }
                s.push_str(&format!("{}, {}, {}", t[0], t[1], t[2]));
            }
            s.push(']');
            s
        })?;
        attribute(&mut o, "point3f[] points", &|s, _| points(&s.verts))?;
        attribute(&mut o, "normal3f[] normals", &|s, tris| {
            points(&vertex_normals(&s.verts, tris))
        })?;
        attribute(&mut o, "float3[] extent", &|s, _| {
            let (lo, hi) = bounds(&s.verts);
            format!(
                "[({}, {}, {}), ({}, {}, {})]",
                lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]
            )
        })?;
        if animated && per_frame.iter().any(|f| f.is_none()) {
            writeln!(o, "        token visibility.timeSamples = {{")?;
            for (k, f) in per_frame.iter().enumerate() {
                let v = if f.is_some() {
                    "inherited"
                } else {
                    "invisible"
                };
                writeln!(o, "            {k}: \"{v}\",")?;
            }
            writeln!(o, "        }}")?;
        }
        writeln!(
            o,
            "        uniform token normals:interpolation = \"vertex\""
        )?;
        writeln!(o, "    }}")?;
    }
    writeln!(o, "}}")?;
    o.flush()?;
    Ok(())
}

/// `[(x, y, z), ...]`.
fn points(v: &[[f32; 3]]) -> String {
    let mut s = String::with_capacity(v.len() * 30 + 2);
    s.push('[');
    for (k, p) in v.iter().enumerate() {
        if k > 0 {
            s.push_str(", ");
        }
        s.push_str(&format!("({}, {}, {})", p[0], p[1], p[2]));
    }
    s.push(']');
    s
}

fn bounds(v: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in v {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    if v.is_empty() {
        ([0.0; 3], [0.0; 3])
    } else {
        (lo, hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An octahedron of radius `r` about `c`, its faces in either winding.
    fn octahedron(name: &str, c: [f32; 3], r: f32, inward: bool) -> Surface {
        let verts = vec![
            [c[0] + r, c[1], c[2]],
            [c[0] - r, c[1], c[2]],
            [c[0], c[1] + r, c[2]],
            [c[0], c[1] - r, c[2]],
            [c[0], c[1], c[2] + r],
            [c[0], c[1], c[2] - r],
        ];
        // Counter-clockwise from outside.
        let mut tris = vec![
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ];
        if inward {
            for t in &mut tris {
                t.swap(1, 2);
            }
        }
        Surface {
            name: name.to_string(),
            color: [255, 0, 0],
            verts,
            tris,
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rds-surface-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_surface_is_turned_outward_whichever_way_it_came() {
        for inward in [false, true] {
            let s = octahedron("x", [10.0, -5.0, 3.0], 2.0, inward);
            let tris = outward(&s);
            let oriented = Surface { tris, ..s.clone() };
            // An octahedron of radius r encloses 4/3 r³: 6V = 8 r³.
            assert!((signed_volume6(&oriented) - 64.0).abs() < 1e-4);
            // Every normal points away from the centre.
            let n = vertex_normals(&oriented.verts, &oriented.tris);
            for (v, n) in oriented.verts.iter().zip(&n) {
                let d = sub(*v, [10.0, -5.0, 3.0]);
                assert!(d[0] * n[0] + d[1] * n[1] + d[2] * n[2] > 0.0);
            }
        }
    }

    #[test]
    fn stl_is_one_binary_solid_per_structure_tagged_lps() {
        let dir = scratch("stl");
        let surfaces = [
            octahedron("GTV 1", [0.0; 3], 1.0, true),
            octahedron("gtv/1", [5.0, 0.0, 0.0], 1.0, false),
        ];
        let files = write(Format::Stl, &surfaces, &dir).unwrap();
        assert_eq!(files.len(), 2);
        // Two names that clash once made safe for a file: numbered.
        assert!(files[0].ends_with("GTV_1.stl"), "{:?}", files[0]);
        assert!(files[1].ends_with("gtv_1_2.stl"), "{:?}", files[1]);
        let b = std::fs::read(&files[0]).unwrap();
        assert_eq!(&b[..9], b"SPACE=LPS");
        let n = u32::from_le_bytes(b[80..84].try_into().unwrap()) as usize;
        assert_eq!(n, 8);
        assert_eq!(b.len(), 84 + 50 * n);
        // The first facet's normal points away from the centre (it came
        // inward and was turned).
        let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let normal = [f(84), f(88), f(92)];
        let a = [f(96), f(100), f(104)];
        assert!(normal[0] * a[0] + normal[1] * a[1] + normal[2] * a[2] > 0.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn obj_holds_every_structure_with_its_material() {
        let dir = scratch("obj");
        let surfaces = [
            octahedron("BODY", [0.0; 3], 3.0, false),
            octahedron("CORD", [0.0; 3], 1.0, false),
        ];
        let files = write(Format::Obj, &surfaces, &dir.join("scene.txt")).unwrap();
        assert!(files[0].ends_with("scene.obj") && files[1].ends_with("scene.mtl"));
        let obj = std::fs::read_to_string(&files[0]).unwrap();
        assert!(obj.contains("# SPACE=LPS") && obj.contains("mtllib scene.mtl"));
        assert_eq!(obj.lines().filter(|l| l.starts_with("v ")).count(), 12);
        assert_eq!(obj.lines().filter(|l| l.starts_with("f ")).count(), 16);
        // The second object's faces index past the first's six vertices.
        let last = obj.lines().rfind(|l| l.starts_with("f ")).unwrap();
        assert!(last.split_whitespace().skip(1).all(|v| {
            let i: usize = v.split("//").next().unwrap().parse().unwrap();
            (7..=12).contains(&i)
        }));
        let mtl = std::fs::read_to_string(&files[1]).unwrap();
        assert!(mtl.contains("newmtl BODY") && mtl.contains("newmtl CORD"));
        assert!(mtl.contains("Kd 1 0 0"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn usd_is_a_text_layer_in_millimetres_with_z_up() {
        let dir = scratch("usd");
        let surfaces = [
            octahedron("1 GTV \"core\"", [0.0; 3], 2.0, false),
            octahedron("CORD", [4.0, 0.0, 0.0], 1.0, false),
        ];
        let files = write(Format::Usd, &surfaces, &dir.join("scene")).unwrap();
        assert!(files[0].ends_with("scene.usda"));
        let usd = std::fs::read_to_string(&files[0]).unwrap();
        assert!(usd.starts_with("#usda 1.0\n"));
        for want in [
            "metersPerUnit = 0.001",
            "upAxis = \"Z\"",
            "def Xform \"Structures\"",
            // A prim name is an identifier; the DICOM name is kept.
            "def Mesh \"_1_GTV__core_\"",
            "string dicomName = \"1 GTV \\\"core\\\"\"",
            "def Mesh \"CORD\"",
            "int[] faceVertexCounts = [3, 3, 3, 3, 3, 3, 3, 3]",
            "point3f[] points = [(2, 0, 0)",
            "float3[] extent = [(-2, -2, -2), (2, 2, 2)]",
        ] {
            assert!(usd.contains(want), "{want} is not in:\n{usd}");
        }
        assert!(!usd.contains("timeSamples"));
        // Braces balance: the layer parses as far as its nesting goes.
        assert_eq!(usd.matches('{').count(), usd.matches('}').count());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn usd_frames_are_time_samples_and_a_missing_structure_is_hidden() {
        let dir = scratch("usd4d");
        let frames = vec![
            (
                "phase 0%".to_string(),
                vec![
                    octahedron("TARGET", [0.0; 3], 1.0, false),
                    octahedron("CORD", [5.0, 0.0, 0.0], 1.0, false),
                ],
            ),
            (
                "phase 50%".to_string(),
                vec![octahedron("TARGET", [0.0, 0.0, 4.0], 1.0, false)],
            ),
        ];
        let path = dir.join("breathing.usda");
        write_usd_frames(&frames, &path, 2.0).unwrap();
        let usd = std::fs::read_to_string(&path).unwrap();
        for want in [
            "startTimeCode = 0",
            "endTimeCode = 1",
            "timeCodesPerSecond = 2",
            "phase 0%, phase 50%",
            "point3f[] points.timeSamples = {",
            "1: [(1, 0, 4)",
            "token visibility.timeSamples = {",
            "1: \"invisible\",",
        ] {
            assert!(usd.contains(want), "{want} is not in:\n{usd}");
        }
        assert_eq!(usd.matches('{').count(), usd.matches('}').count());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nothing_to_write_is_an_error_not_an_empty_file() {
        let dir = scratch("empty");
        assert!(write(Format::Usd, &[], &dir.join("x")).is_err());
        assert!(!dir.join("x.usda").exists());
    }

    #[test]
    fn the_formats_read_their_own_keys() {
        for f in Format::ALL {
            assert_eq!(Format::from_key(f.key()), Some(f));
        }
        assert_eq!(Format::from_key("USDA"), Some(Format::Usd));
        assert_eq!(Format::from_key("ply"), None);
    }
}
