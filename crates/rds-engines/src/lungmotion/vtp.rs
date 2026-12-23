//! The little of VTK's XML PolyData (`.vtp`) that a template surface needs:
//! the points, the triangles and one integer per triangle.
//!
//! VTK writes each array inline as base64: a header of block sizes
//! (`[blocks, block size, last block size, compressed sizes...]`, 32- or
//! 64-bit as `header_type` says), then the zlib blocks. The header and the
//! blocks are encoded separately, each padded on its own. Anything else a
//! `.vtp` may hold (appended data, ASCII arrays, other compressors, strips,
//! polygons that are not triangles) is refused rather than guessed at.

use anyhow::{bail, Context, Result};
use std::io::Read;

/// A triangle surface as the file holds it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Surface {
    pub points: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// The named cell array, one value per triangle; empty when the file has
    /// no such array.
    pub labels: Vec<i32>,
}

/// The value of `name="..."` in a tag's text.
fn attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let mut rest = tag;
    loop {
        let at = rest.find(name)?;
        let before = rest[..at].chars().next_back();
        let after = &rest[at + name.len()..];
        if before.is_none_or(char::is_whitespace) {
            if let Some(v) = after.strip_prefix("=\"") {
                return v.split('"').next();
            }
        }
        rest = after;
    }
}

/// Standard base64, padding included, line breaks not.
fn base64(text: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    if !text.len().is_multiple_of(4) {
        bail!("base64 of {} characters", text.len());
    }
    let digit = |c: u8| -> Result<u32> {
        Ok(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => bail!("not base64"),
        } as u32)
    };
    for q in text.as_chunks::<4>().0 {
        let pad = q.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 {
            bail!("not base64");
        }
        let mut v = 0u32;
        for &c in &q[..4 - pad] {
            v = (v << 6) | digit(c)?;
        }
        v <<= 6 * pad;
        out.extend_from_slice(&v.to_be_bytes()[1..4 - pad]);
    }
    Ok(out)
}

/// The bytes of one inline binary array.
fn decode(text: &str, wide: bool) -> Result<Vec<u8>> {
    let text = text.trim().as_bytes();
    let word = if wide { 8 } else { 4 };
    let encoded = |bytes: usize| bytes.div_ceil(3) * 4;
    let words = |b: &[u8]| -> Vec<u64> {
        b.chunks_exact(word)
            .map(|c| {
                let mut w = [0u8; 8];
                w[..word].copy_from_slice(c);
                u64::from_le_bytes(w)
            })
            .collect()
    };
    let first = text.get(..encoded(word)).context("array cut short")?;
    let blocks = words(&base64(first)?)[0] as usize;
    if blocks == 0 {
        return Ok(Vec::new());
    }
    // Checked before it sizes anything: no more blocks than characters.
    if blocks > text.len() {
        bail!("an array of {blocks} blocks");
    }
    let head_len = encoded((3 + blocks) * word);
    let head = words(&base64(text.get(..head_len).context("array cut short")?)?);
    let (full, last) = (head[1] as usize, head[2] as usize);
    let data = base64(&text[head_len..])?;
    let mut out = Vec::new();
    let mut at = 0usize;
    for (k, &size) in head[3..3 + blocks].iter().enumerate() {
        let block = data
            .get(at..at.saturating_add(size as usize))
            .context("array cut short")?;
        at += size as usize;
        let want = if k + 1 == blocks && last != 0 {
            last
        } else {
            full
        };
        let before = out.len();
        flate2::read::ZlibDecoder::new(block)
            .take(want as u64 + 1)
            .read_to_end(&mut out)
            .context("zlib block")?;
        if out.len() - before != want {
            bail!("a block of {} bytes, not {want}", out.len() - before);
        }
    }
    Ok(out)
}

/// An array's values, whatever number type the file chose.
fn numbers(bytes: &[u8], kind: &str) -> Result<Vec<f64>> {
    macro_rules! read {
        ($t:ty) => {{
            const N: usize = std::mem::size_of::<$t>();
            if !bytes.len().is_multiple_of(N) {
                bail!("{} bytes of {kind}", bytes.len());
            }
            bytes
                .chunks_exact(N)
                .map(|c| <$t>::from_le_bytes(c.try_into().unwrap()) as f64)
                .collect()
        }};
    }
    Ok(match kind {
        "Float32" => read!(f32),
        "Float64" => read!(f64),
        "Int32" => read!(i32),
        "Int64" => read!(i64),
        "UInt32" => read!(u32),
        "UInt64" => read!(u64),
        "UInt8" => read!(u8),
        other => bail!("array of type {other}"),
    })
}

/// Read a surface, with the cell array called `labels` where there is one.
pub fn parse(text: &str, labels: &str) -> Result<Surface> {
    let at = text.find("<VTKFile").context("no VTKFile element")?;
    let head = text[at..].split('>').next().unwrap_or("");
    if attribute(head, "type") != Some("PolyData") {
        bail!("not a PolyData file");
    }
    if attribute(head, "byte_order") != Some("LittleEndian") {
        bail!("not little endian");
    }
    if attribute(head, "compressor") != Some("vtkZLibDataCompressor") {
        bail!("not compressed with zlib");
    }
    let wide = attribute(head, "header_type") == Some("UInt64");
    // An array by its name, within the element it belongs to.
    let array = |section: &str, name: Option<&str>| -> Result<Option<Vec<f64>>> {
        let Some(from) = text.find(&format!("<{section}")) else {
            return Ok(None);
        };
        let body = &text[from..];
        let body = &body[..body.find(&format!("</{section}>")).unwrap_or(body.len())];
        let mut rest = body;
        while let Some(p) = rest.find("<DataArray") {
            let tag_end = p + rest[p..].find('>').context("unfinished DataArray")?;
            let tag = &rest[p..tag_end];
            rest = &rest[tag_end + 1..];
            if name.is_some_and(|n| attribute(tag, "Name") != Some(n)) {
                continue;
            }
            if attribute(tag, "format") != Some("binary") {
                bail!("{section}: an array that is not inline binary");
            }
            let kind = attribute(tag, "type").unwrap_or("");
            let value = rest[..rest.find('<').unwrap_or(rest.len())].trim();
            return numbers(&decode(value, wide)?, kind)
                .with_context(|| format!("{section} {}", name.unwrap_or("")))
                .map(Some);
        }
        Ok(None)
    };
    let points = array("Points", None)?.context("no points")?;
    let conn = array("Polys", Some("connectivity"))?.context("no triangles")?;
    let offsets = array("Polys", Some("offsets"))?.context("no triangle offsets")?;
    if !points.len().is_multiple_of(3) {
        bail!("{} coordinates", points.len());
    }
    if offsets
        .iter()
        .enumerate()
        .any(|(k, &o)| o != 3.0 * (k + 1) as f64)
        || conn.len() != offsets.len() * 3
    {
        bail!("a surface that is not all triangles");
    }
    let n = points.len() / 3;
    if conn.iter().any(|&v| v < 0.0 || v >= n as f64) {
        bail!("a triangle past the last point");
    }
    let labels: Vec<i32> = array("CellData", Some(labels))?
        .unwrap_or_default()
        .iter()
        .map(|&v| v as i32)
        .collect();
    if !labels.is_empty() && labels.len() != offsets.len() {
        bail!("{} labels for {} triangles", labels.len(), offsets.len());
    }
    Ok(Surface {
        points: points.as_chunks::<3>().0.to_vec(),
        triangles: conn
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| c.map(|v| v as u32))
            .collect(),
        labels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tetrahedron as VTK 9 writes it (`vtkXMLPolyDataWriter`'s layout:
    /// inline base64, zlib, 32-bit headers), made with Python's `zlib` and
    /// `base64`.
    const TETRA: &str = include_str!("../../../../tests/data/lungmotion-tetra.vtp");

    #[test]
    fn a_vtk_surface_reads_back() {
        let s = parse(TETRA, "SegmentationLabelIds").unwrap();
        assert_eq!(
            s.points,
            [
                [0.0, 0.0, 0.0],
                [10.5, 0.0, 0.0],
                [0.0, -4.25, 0.0],
                [0.0, 0.0, 7.0]
            ]
        );
        assert_eq!(s.triangles, [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]);
        assert_eq!(s.labels, [28, 28, 32, 32]);
        assert!(parse(TETRA, "NoSuchArray").unwrap().labels.is_empty());
    }

    #[test]
    fn a_file_it_cannot_read_is_an_error() {
        let refused = |t: String, why: &str| {
            let e = format!("{:#}", parse(&t, "x").unwrap_err());
            assert!(e.contains(why), "{e}");
        };
        refused(
            TETRA.replace("vtkZLibDataCompressor", "vtkLZ4DataCompressor"),
            "zlib",
        );
        refused(TETRA.replace("LittleEndian", "BigEndian"), "little endian");
        refused(
            TETRA.replace("format=\"binary\"", "format=\"ascii\""),
            "inline",
        );
        refused("<html></html>".into(), "VTKFile");
        // The points cut short (the file's first array is the labels).
        let at = TETRA.find("</Points>").unwrap();
        let at = TETRA[..at].rfind("</DataArray>").unwrap();
        let cut = format!("{}{}", &TETRA[..at - 24], &TETRA[at..]);
        assert!(parse(&cut, "x").is_err());
    }

    #[test]
    fn base64_with_every_padding() {
        assert_eq!(base64(b"").unwrap(), b"");
        assert_eq!(base64(b"Zg==").unwrap(), b"f");
        assert_eq!(base64(b"Zm8=").unwrap(), b"fo");
        assert_eq!(base64(b"Zm9v").unwrap(), b"foo");
        assert!(base64(b"Zm9").is_err());
        assert!(base64(b"Z===").is_err());
        assert!(base64(b"Zm9*").is_err());
    }
}
