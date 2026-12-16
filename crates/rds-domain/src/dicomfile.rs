//! Opening DICOM files, including the ones written without a file header.
//!
//! A conformant DICOM *file* starts with a 128-byte preamble, the magic word
//! `DICM`, and the File Meta group (0002) whose Transfer Syntax UID says how
//! the rest of the file is encoded. `dicom_object::open_file` insists on all
//! three, and for a file that has them that is exactly right.
//!
//! Plenty of real exports do not have them. What travels over the wire in a
//! DICOM association is the naked data set, and a scanner console or a
//! research export that writes that stream straight to disk produces a file
//! whose very first bytes are already the first element - most often
//! (0008,0005) *Specific Character Set* in implicit VR little endian. Such a
//! file is perfectly readable; it just never says in what encoding, because
//! the association negotiated that instead.
//!
//! `example_data_star/raw/.../CCT_RTSTR` is one of those exports: 318 CT
//! slices and a structure set, none of which the viewer would open, because
//! the scan rejected every file before looking at it and the load then failed
//! with "No DICOM files found".
//!
//! So this module tries the standard reader first and, only for a file with
//! no `DICM` magic at all, sniffs the encoding from the first element headers
//! and reads the naked data set. The file meta table is then synthesised from
//! what the data set says about itself, so the result is an ordinary
//! [`DefaultDicomObject`]: pixel decoding, the RT parsers, the anonymiser and
//! re-export all work on it without knowing where it came from.
//!
//! The standard reader stops at the tag it was asked to stop before, and a
//! header-less file is read no further either: the sniff and the walk to that
//! tag look at the element headers only (a first chunk of the file, and the
//! odd header past it where a large value is skipped by its length), so a
//! folder scan reads the header of a bare slice and not its pixels, and of a
//! large file that is not DICOM at all the first chunk. Only where the
//! offset cannot be established - an undefined-length sequence on the way,
//! or an object with nothing past the tag - is the whole file read, as it
//! is for a request of the whole file.

use std::io::{Cursor, Read};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use dicom_core::Tag;
use dicom_dictionary_std::tags;
use dicom_object::{DefaultDicomObject, FileMetaTableBuilder, InMemDicomObject, OpenFileOptions};
use dicom_transfer_syntax_registry::{TransferSyntaxIndex, TransferSyntaxRegistry};

/// Open a file for classification: everything before *Pixel Data*.
///
/// This is the header-only read the directory scan and the anonymiser's first
/// pass do, where the pixels are never looked at and reading them would be
/// most of the work.
pub fn open_header(path: &Path) -> Result<DefaultDicomObject> {
    open(path, Some(tags::PIXEL_DATA))
}

/// Open a file for sorting it: the identity, series and geometry
/// attributes, everything before group 3000.
///
/// Every attribute the directory scan, an archive's filing and a series'
/// lattice read is in the lower groups. What sits above them in an RT object
/// is the object itself - the ROI contours of a structure set (3006), the
/// beams of a plan (300A), a SEG's per-frame groups (5200) - which
/// [`open_header`] reads in full, only for the load to parse it again. For
/// an image this stops where `open_header` does, at the pixels.
pub fn open_scan(path: &Path) -> Result<DefaultDicomObject> {
    open(path, Some(Tag(0x3000, 0x0000)))
}

/// Open a structure set as far as the series it references: everything
/// before its ROIs (Referenced Frame of Reference Sequence is 3006,0010; the
/// catalog reads which images a structure set was drawn on from it).
pub fn open_references(path: &Path) -> Result<DefaultDicomObject> {
    open(path, Some(Tag(0x3006, 0x0011)))
}

/// Open a file as far as `tag` (not into it): the start of an RT object's
/// own groups when only its first attributes are wanted (an RT Plan's
/// label at 300A,0002, a dose's comment at 3004,0006).
pub fn open_until(path: &Path, tag: Tag) -> Result<DefaultDicomObject> {
    open(path, Some(tag))
}

/// Open a file in full, pixels included.
pub fn open_full(path: &Path) -> Result<DefaultDicomObject> {
    open(path, None)
}

fn open(path: &Path, until: Option<Tag>) -> Result<DefaultDicomObject> {
    let opened = match until {
        Some(tag) => OpenFileOptions::new().read_until(tag).open_file(path),
        None => OpenFileOptions::new().open_file(path),
    };
    let err = match opened {
        Ok(obj) => return Ok(obj),
        Err(e) => e,
    };

    // The file claims a header and the standard reader still could not use
    // it. Guessing an encoding on top of that would replace a precise
    // complaint with a vague one - unless the tolerant parser finds what is
    // wrong (a length past its container, a header naming the wrong VR
    // encoding) and reads past it; otherwise the reader's own error stands.
    if has_file_header(path) {
        return open_repaired(path, until)
            .map_err(|_| anyhow::Error::new(err).context(format!("open {}", path.display())));
    }
    open_bare(path, until)
}

/// Does the file start like a DICOM *file*, as opposed to a bare data set?
///
/// `DICM` sits after the 128-byte preamble. A few writers omit the preamble
/// but keep the magic word, so offset 0 counts as well.
fn has_file_header(path: &Path) -> bool {
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut head = [0u8; 132];
    let mut got = 0usize;
    while got < head.len() {
        match f.read(&mut head[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(_) => return false,
        }
    }
    (got >= 132 && &head[128..132] == b"DICM") || (got >= 4 && &head[0..4] == b"DICM")
}

// ---------------------------------------------------------------------------
// Header-less data sets
// ---------------------------------------------------------------------------

/// The encodings a header-less data set can plausibly be in.
///
/// Implicit VR little endian is the default transfer syntax and by far the
/// most common way to find a naked data set on disk. Implicit VR *big* endian
/// has never existed, so a big-endian data set is necessarily explicit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Enc {
    ImplicitLe,
    ExplicitLe,
    ExplicitBe,
}

impl Enc {
    const ALL: [Enc; 3] = [Enc::ImplicitLe, Enc::ExplicitLe, Enc::ExplicitBe];

    fn uid(self) -> &'static str {
        match self {
            Enc::ImplicitLe => "1.2.840.10008.1.2",
            Enc::ExplicitLe => "1.2.840.10008.1.2.1",
            Enc::ExplicitBe => "1.2.840.10008.1.2.2",
        }
    }

    fn explicit(self) -> bool {
        !matches!(self, Enc::ImplicitLe)
    }

    fn u16(self, b: &[u8]) -> u16 {
        let v = [b[0], b[1]];
        if matches!(self, Enc::ExplicitBe) {
            u16::from_be_bytes(v)
        } else {
            u16::from_le_bytes(v)
        }
    }

    fn u32(self, b: &[u8]) -> u32 {
        let v = [b[0], b[1], b[2], b[3]];
        if matches!(self, Enc::ExplicitBe) {
            u32::from_be_bytes(v)
        } else {
            u32::from_le_bytes(v)
        }
    }
}

/// How far a shallow walk of the top-level element headers got.
struct Walk {
    /// Elements whose header parsed and whose value fitted in the buffer.
    elements: usize,
    /// Byte offset of the element we were asked to stop before, if reached.
    stop_at: Option<usize>,
}

/// VRs encoded with two reserved bytes and a 32-bit length.
const LONG_VRS: [&[u8; 2]; 11] = [
    b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"UC", b"UN", b"UR", b"UT",
];

/// Walk the top-level element headers of `src` without decoding any value.
///
/// Values are skipped by their declared length, so the walk is essentially
/// free - and reads, of a file, only the dozen bytes at the start of each
/// element - and it answers the two questions that matter here. Is `enc` the
/// encoding this data set is actually in - a wrong guess desynchronises
/// within an element or two and the lengths then run off the end of the
/// data set or the tags stop ascending. And where does `stop` begin, so that
/// the pixels can be left unread.
///
/// An undefined length (a sequence, or encapsulated pixel data) ends the
/// walk: following one means parsing items, which is the real parser's job.
fn walk(src: &mut impl Bytes, enc: Enc, stop: Option<Tag>) -> Walk {
    let size = src.size();
    let mut at = 0usize;
    let mut elements = 0usize;
    let mut last: Option<Tag> = None;

    while at + 8 <= size {
        let mut h = [0u8; 8];
        match src.at(at, 8) {
            Some(b) => h.copy_from_slice(b),
            None => break,
        }
        let tag = Tag(enc.u16(&h), enc.u16(&h[2..]));
        // Elements are stored in ascending tag order. Anything else means we
        // are no longer looking at element headers.
        if last.is_some_and(|prev| tag <= prev) {
            break;
        }
        last = Some(tag);
        // The first element at or past `stop`: the tag itself is often
        // absent (an RT object has no pixels; nothing is tagged (3000,0000)).
        if stop.is_some_and(|s| tag >= s) {
            return Walk {
                elements,
                stop_at: Some(at),
            };
        }

        let (header, len) = if enc.explicit() {
            let vr = &h[4..6];
            if LONG_VRS.iter().any(|known| known.as_slice() == vr) {
                if at + 12 > size {
                    break;
                }
                let Some(len) = src.at(at + 8, 4) else {
                    break;
                };
                (12usize, enc.u32(len))
            } else if vr.iter().all(u8::is_ascii_uppercase) {
                (8usize, u32::from(enc.u16(&h[6..])))
            } else {
                break;
            }
        } else {
            (8usize, enc.u32(&h[4..]))
        };

        if len == u32::MAX {
            break; // undefined length
        }
        let Some(next) = at
            .checked_add(header)
            .and_then(|a| a.checked_add(len as usize))
        else {
            break;
        };
        if next > size {
            break;
        }
        at = next;
        elements += 1;
    }

    Walk {
        elements,
        stop_at: None,
    }
}

/// Least number of elements a candidate encoding must walk to be believed.
const MIN_ELEMENTS: usize = 4;

/// Guess the encoding of a header-less data set from its first elements.
///
/// The data set is sorted by tag, so its first element is in one of the
/// identifying groups (0002 for a stray meta group, then 0008, 0010, 0018,
/// 0020). A group number that small has a zero high byte, which pins the byte
/// order to whichever reading yields it; implicit and explicit VR are then
/// told apart by whether bytes 4 and 5 spell a VR. Every candidate is
/// confirmed by [`walk`] rather than by that first guess alone, which is what
/// keeps a file that is not DICOM at all from being read as one.
fn sniff(src: &mut impl Bytes) -> Option<Enc> {
    // Fewer than 8 bytes are not one element header.
    let first: [u8; 2] = src.at(0, 8)?.get(..2)?.try_into().ok()?;
    Enc::ALL
        .into_iter()
        .filter(|enc| {
            let group = enc.u16(&first);
            (0x0002..=0x0020).contains(&group) && group % 2 == 0
        })
        .map(|enc| (enc, walk(src, enc, Some(tags::PIXEL_DATA))))
        .filter(|(_, w)| w.elements >= MIN_ELEMENTS)
        .max_by_key(|(_, w)| w.elements)
        .map(|(enc, _)| enc)
}

/// Random access to the bytes of a header-less data set, for [`walk`].
///
/// [`walk`] looks at a dozen bytes at the start of each element and skips the
/// value by its declared length, so what it needs of a file is its size and
/// those few bytes; it never needs the pixels. A byte slice is one source
/// ([`sniff`] on what is already in memory, the tests); [`FileBytes`] is the
/// other, reading the file only as far as the walk goes.
trait Bytes {
    /// Length of the whole data set, read or not.
    fn size(&self) -> usize;
    /// The `n` bytes at `at`; `None` past the end (or when reading failed).
    fn at(&mut self, at: usize, n: usize) -> Option<&[u8]>;
}

impl Bytes for &[u8] {
    fn size(&self) -> usize {
        self.len()
    }

    fn at(&mut self, at: usize, n: usize) -> Option<&[u8]> {
        self.get(at..at.checked_add(n)?)
    }
}

/// How much of a header-less file is read before anything is looked at:
/// the header of a CT or MR slice is a few kilobytes, one with a scanner's
/// private groups (Siemens' CSA headers) a few tens.
const HEAD_CHUNK: usize = 64 * 1024;

/// A header-less file read only as far as it is looked at.
///
/// The bytes from the start of the file are kept in `head`, which grows (by
/// doubling, reading on from where it stopped) when the walk asks for bytes
/// just past it; an element header far past it - after a large value the
/// walk skipped by its length - is read on its own, without the bytes in
/// between. The walk therefore sees exactly the bytes a read of the whole
/// file would have given it, and decides exactly as it would have; only
/// what it never looks at is never read.
struct FileBytes {
    file: std::fs::File,
    size: usize,
    /// The first bytes of the file, in order.
    head: Vec<u8>,
    /// An element header read past `head`.
    scratch: [u8; 12],
    /// Bytes read from the file so far.
    read: u64,
    /// The first read that failed; the walk sees the end of the file there,
    /// and [`FileBytes::check`] turns it into the open's error.
    error: Option<std::io::Error>,
}

impl FileBytes {
    fn open(path: &Path) -> std::io::Result<FileBytes> {
        let file = std::fs::File::open(path)?;
        let size = usize::try_from(file.metadata()?.len())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::Unsupported, "file too large"))?;
        let mut src = FileBytes {
            file,
            size,
            head: Vec::new(),
            scratch: [0; 12],
            read: 0,
            error: None,
        };
        src.fill_to(HEAD_CHUNK.min(size));
        Ok(src)
    }

    /// Extend `head` to the first `end` bytes of the file.
    fn fill_to(&mut self, end: usize) {
        let end = end.min(self.size);
        if self.error.is_some() || end <= self.head.len() {
            return;
        }
        use std::io::{Seek, SeekFrom};
        let from = self.head.len();
        self.head.resize(end, 0);
        let got = self
            .file
            .seek(SeekFrom::Start(from as u64))
            .and_then(|_| self.file.read_exact(&mut self.head[from..]));
        match got {
            Ok(()) => self.read += (end - from) as u64,
            Err(e) => {
                self.head.truncate(from);
                self.error = Some(e);
            }
        }
    }

    /// The read error met on the way, if any.
    fn check(&mut self) -> std::io::Result<()> {
        self.error.take().map_or(Ok(()), Err)
    }
}

impl Bytes for FileBytes {
    fn size(&self) -> usize {
        self.size
    }

    fn at(&mut self, at: usize, n: usize) -> Option<&[u8]> {
        let end = at.checked_add(n)?;
        if end > self.size || self.error.is_some() {
            return None;
        }
        if end > self.head.len() && end <= 2 * self.head.len() {
            // Just past what is read: read on, the walk is likely to keep
            // going this way.
            self.fill_to(2 * self.head.len());
        }
        if end <= self.head.len() {
            return Some(&self.head[at..end]);
        }
        use std::io::{Seek, SeekFrom};
        let buf = self.scratch.get_mut(..n)?;
        let got = self
            .file
            .seek(SeekFrom::Start(at as u64))
            .and_then(|_| self.file.read_exact(buf));
        match got {
            Ok(()) => {
                self.read += n as u64;
                Some(&self.scratch[..n])
            }
            Err(e) => {
                self.error = Some(e);
                None
            }
        }
    }
}

/// Read a data set that carries no file header of its own.
fn open_bare(path: &Path, until: Option<Tag>) -> Result<DefaultDicomObject> {
    read_bare(path, until).map(|(obj, _)| obj)
}

/// [`open_bare`], and how many bytes of the file it read.
///
/// The sniff and the walk to `until` see the file through [`FileBytes`], so
/// a request that stops before the pixels reads the header and not the
/// pixels - of an image that is not DICOM at all, the first chunk and no
/// more. They decide exactly as they would on the whole file read into
/// memory (which is what this did before), and the parser is handed the
/// same bytes.
fn read_bare(path: &Path, until: Option<Tag>) -> Result<(DefaultDicomObject, u64)> {
    let read = || format!("read {}", path.display());
    let mut src = FileBytes::open(path).with_context(read)?;
    let enc = sniff(&mut src);
    src.check().with_context(read)?;
    let enc = enc.ok_or_else(|| {
        anyhow!(
            "{} has no DICOM file header and does not begin with a readable data set element",
            path.display()
        )
    })?;

    // Stopping before Pixel Data is what keeps the classification pass from
    // reading whole images. When the offset cannot be established (an
    // undefined-length sequence on the way, or no pixels at all, as in an
    // RTSTRUCT) the whole file is read and parsed, which is what the caller
    // asked for anyway, only slower.
    let end = until
        .and_then(|tag| walk(&mut src, enc, Some(tag)).stop_at)
        .unwrap_or(src.size);
    src.fill_to(end);
    src.check().with_context(read)?;

    let ts = TransferSyntaxRegistry
        .get(enc.uid())
        .ok_or_else(|| anyhow!("transfer syntax {} is not in the registry", enc.uid()))?;
    let obj = InMemDicomObject::read_dataset_with_ts(Cursor::new(&src.head[..end]), ts)
        .with_context(|| {
            format!(
                "read {} as a header-less data set ({})",
                path.display(),
                enc.uid()
            )
        })?;

    // `with_meta` fills Media Storage SOP Class / Instance UID from the data
    // set itself, so the synthesised header agrees with its contents.
    let obj = obj
        .with_meta(FileMetaTableBuilder::new().transfer_syntax(enc.uid()))
        .with_context(|| format!("build a file meta table for {}", path.display()))?;
    Ok((obj, src.read))
}

// ---------------------------------------------------------------------------
// Files the standard reader refuses
// ---------------------------------------------------------------------------

/// Read a file with a header that the standard reader refused, through the
/// tolerant parser of [`crate::curation::raw`]: what it says is wrong with
/// such files is what archives hold - a private element whose length runs
/// past its container (Philips' (01F1,1026)), a header that says implicit VR
/// for a data set written in explicit VR. The top-level elements that parse
/// whole are read, in the encoding their bytes are in; an element with a
/// broken length anywhere inside it is left out (it is private, or the file
/// was useless anyway), and so is everything from `until` on.
fn open_repaired(path: &Path, until: Option<Tag>) -> Result<DefaultDicomObject> {
    use crate::curation::raw::{Element, RawFile, TS_EXPLICIT, TS_IMPLICIT};
    let raw = RawFile::read(path)?;
    if raw.elements.is_empty() || raw.problems.is_empty() {
        bail!("nothing to repair");
    }
    fn whole(e: &Element) -> bool {
        !e.truncated
            && e.items
                .iter()
                .flatten()
                .all(|it| it.elements.iter().all(whole))
    }
    let explicit = raw.elements[0].explicit;
    let ts = match (explicit, raw.transfer_syntax.as_str()) {
        (false, _) => TS_IMPLICIT.to_string(),
        (true, TS_IMPLICIT) => TS_EXPLICIT.to_string(),
        (true, other) => other.to_string(),
    };
    let mut data = Vec::with_capacity(raw.bytes.len());
    for e in &raw.elements {
        if until.is_some_and(|t| e.tag >= t) {
            break;
        }
        if whole(e) && e.explicit == explicit {
            data.extend_from_slice(&raw.bytes[e.start..e.end]);
        }
    }
    let syntax = TransferSyntaxRegistry
        .get(&ts)
        .ok_or_else(|| anyhow!("transfer syntax {ts} is not in the registry"))?;
    let obj = InMemDicomObject::read_dataset_with_ts(Cursor::new(&data[..]), syntax)
        .with_context(|| format!("read {} past its broken elements", path.display()))?;
    obj.with_meta(FileMetaTableBuilder::new().transfer_syntax(ts.as_str()))
        .with_context(|| format!("build a file meta table for {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The compressed pixel data the loader decodes: JPEG (baseline,
    /// extended, lossless), RLE, deflate, and - through the pure-Rust port
    /// of OpenJPEG, `dicom-pixeldata`'s `openjp2` feature - JPEG 2000 and
    /// High-Throughput JPEG 2000. JPEG-LS has no decoder short of the C++
    /// CharLS library, which this program does not link: it stays
    /// unsupported, and the README says so.
    #[test]
    fn jpeg_2000_decodes_and_jpeg_ls_does_not() {
        let decodes = |uid: &str| {
            TransferSyntaxRegistry
                .get(uid)
                .unwrap_or_else(|| panic!("{uid} is not in the registry"))
                .can_decode_all()
        };
        for uid in [
            "1.2.840.10008.1.2.4.50",  // JPEG baseline
            "1.2.840.10008.1.2.4.51",  // JPEG extended
            "1.2.840.10008.1.2.4.57",  // JPEG lossless
            "1.2.840.10008.1.2.4.70",  // JPEG lossless, first-order prediction
            "1.2.840.10008.1.2.5",     // RLE lossless
            "1.2.840.10008.1.2.1.99",  // deflated explicit VR little endian
            "1.2.840.10008.1.2.4.90",  // JPEG 2000 lossless
            "1.2.840.10008.1.2.4.91",  // JPEG 2000
            "1.2.840.10008.1.2.4.201", // HTJ2K lossless
            "1.2.840.10008.1.2.4.203", // HTJ2K
        ] {
            assert!(decodes(uid), "{uid} cannot be decoded");
        }
        for uid in ["1.2.840.10008.1.2.4.80", "1.2.840.10008.1.2.4.81"] {
            assert!(!decodes(uid), "{uid}: JPEG-LS decodes after all");
        }
    }

    /// [`sniff`] on bytes already in memory.
    fn sniff_bytes(b: &[u8]) -> Option<Enc> {
        sniff(&mut &b[..])
    }

    /// Implicit VR little endian element with a short text value.
    fn implicit(tag: Tag, value: &str) -> Vec<u8> {
        let mut v = value.as_bytes().to_vec();
        if v.len() % 2 == 1 {
            v.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&tag.0.to_le_bytes());
        out.extend_from_slice(&tag.1.to_le_bytes());
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        out.extend_from_slice(&v);
        out
    }

    /// Explicit VR little endian element with a short text value.
    fn explicit(tag: Tag, vr: &[u8; 2], value: &str) -> Vec<u8> {
        let mut v = value.as_bytes().to_vec();
        if v.len() % 2 == 1 {
            v.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(&tag.0.to_le_bytes());
        out.extend_from_slice(&tag.1.to_le_bytes());
        out.extend_from_slice(vr);
        out.extend_from_slice(&(v.len() as u16).to_le_bytes());
        out.extend_from_slice(&v);
        out
    }

    fn implicit_ct_header() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(implicit(tags::SPECIFIC_CHARACTER_SET, "ISO_IR 100"));
        b.extend(implicit(tags::IMAGE_TYPE, "ORIGINAL\\PRIMARY\\AXIAL"));
        b.extend(implicit(tags::SOP_CLASS_UID, "1.2.840.10008.5.1.4.1.1.2"));
        b.extend(implicit(tags::SOP_INSTANCE_UID, "1.2.3.4.5.6"));
        b.extend(implicit(tags::MODALITY, "CT"));
        b.extend(implicit(tags::PATIENT_NAME, "PHANTOM^RAW"));
        b
    }

    #[test]
    fn an_implicit_vr_data_set_is_recognised() {
        let b = implicit_ct_header();
        assert_eq!(sniff_bytes(&b), Some(Enc::ImplicitLe));
    }

    #[test]
    fn an_explicit_vr_data_set_is_recognised() {
        let mut b = Vec::new();
        b.extend(explicit(tags::SPECIFIC_CHARACTER_SET, b"CS", "ISO_IR 100"));
        b.extend(explicit(tags::IMAGE_TYPE, b"CS", "ORIGINAL\\PRIMARY"));
        b.extend(explicit(
            tags::SOP_CLASS_UID,
            b"UI",
            "1.2.840.10008.5.1.4.1.1.2",
        ));
        b.extend(explicit(tags::SOP_INSTANCE_UID, b"UI", "1.2.3.4.5.6"));
        b.extend(explicit(tags::MODALITY, b"CS", "CT"));
        assert_eq!(sniff_bytes(&b), Some(Enc::ExplicitLe));
    }

    #[test]
    fn the_walk_finds_where_the_pixels_start() {
        let mut b = implicit_ct_header();
        let start = b.len();
        // Pixel Data, 8 bytes of it.
        b.extend(implicit(tags::PIXEL_DATA, "abcdefgh"));
        let w = walk(&mut b.as_slice(), Enc::ImplicitLe, Some(tags::PIXEL_DATA));
        assert_eq!(w.stop_at, Some(start));
        assert!(w.elements >= MIN_ELEMENTS);
    }

    #[test]
    fn data_that_is_not_dicom_is_not_guessed_into_dicom() {
        assert_eq!(sniff_bytes(b"hello"), None);
        assert_eq!(
            sniff_bytes(&[0u8; 4096]),
            None,
            "a run of zeros is not a data set"
        );
        assert_eq!(
            sniff_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x01\x00"),
            None
        );
        // Random-looking bytes that happen to start with a small group.
        let mut junk = vec![0x08, 0x00, 0x05, 0x00];
        junk.extend_from_slice(&[0xAB; 64]);
        assert_eq!(sniff_bytes(&junk), None, "one plausible tag is not enough");
    }

    #[test]
    fn a_header_less_file_opens_and_keeps_its_transfer_syntax() {
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test_headerless");
        std::fs::create_dir_all(&dir).expect("create the folder");
        let path = dir.join("bare.dcm");
        std::fs::write(&path, implicit_ct_header()).expect("write");

        assert!(!has_file_header(&path));
        let obj = open_full(&path).expect("a header-less data set opens");
        assert_eq!(obj.meta().transfer_syntax(), "1.2.840.10008.1.2");
        assert_eq!(
            obj.meta()
                .media_storage_sop_class_uid()
                .trim_end_matches('\0'),
            "1.2.840.10008.5.1.4.1.1.2",
            "the synthesised header agrees with the data set"
        );
        assert_eq!(
            crate::loader::str_of(&obj, tags::MODALITY).as_deref(),
            Some("CT")
        );
    }

    #[test]
    fn a_file_that_is_not_dicom_still_fails() {
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test_headerless");
        std::fs::create_dir_all(&dir).expect("create the folder");
        let path = dir.join("not-dicom.txt");
        std::fs::write(&path, b"hello").expect("write");
        assert!(open_full(&path).is_err());
        assert!(open_header(&path).is_err());
    }

    /// A Part 10 file: preamble, `DICM`, a meta group naming `ts`, `data`.
    fn part10(ts: &str, data: &[u8]) -> Vec<u8> {
        let mut meta = explicit(tags::TRANSFER_SYNTAX_UID, b"UI", ts);
        meta.extend(explicit(
            tags::MEDIA_STORAGE_SOP_CLASS_UID,
            b"UI",
            "1.2.840.10008.5.1.4.1.1.2",
        ));
        let mut out = vec![0u8; 128];
        out.extend_from_slice(b"DICM");
        out.extend_from_slice(&[0x02, 0x00, 0x00, 0x00, b'U', b'L', 4, 0]);
        out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        out.extend(meta);
        out.extend_from_slice(data);
        out
    }

    fn write(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test_malformed");
        std::fs::create_dir_all(&dir).expect("create the folder");
        let path = dir.join(name);
        std::fs::write(&path, bytes).expect("write");
        path
    }

    fn ct_elements() -> Vec<u8> {
        let mut d = explicit(tags::SOP_CLASS_UID, b"UI", "1.2.840.10008.5.1.4.1.1.2");
        d.extend(explicit(tags::SOP_INSTANCE_UID, b"UI", "1.2.3.4"));
        d.extend(explicit(tags::MODALITY, b"CS", "CT"));
        d.extend(explicit(tags::SERIES_INSTANCE_UID, b"UI", "1.2.3"));
        d
    }

    /// Philips' private (01F1,1026) with a length past the end of the file,
    /// and a header that says implicit VR for an explicit data set: the
    /// station reads both, as the tolerant parser does.
    #[test]
    fn malformed_headers_open_past_what_is_broken() {
        let mut bad = ct_elements();
        bad.extend_from_slice(&[0xF1, 0x01, 0x26, 0x10, b'U', b'N', 0, 0]);
        bad.extend_from_slice(&5000u32.to_le_bytes());
        bad.extend_from_slice(&[1, 2, 3, 4]);
        let p = write("bad-private.dcm", &part10("1.2.840.10008.1.2.1", &bad));
        for obj in [
            open_header(&p).expect("opens"),
            open_scan(&p).expect("opens"),
        ] {
            assert_eq!(
                crate::loader::str_of(&obj, tags::MODALITY).as_deref(),
                Some("CT")
            );
        }
        let p = write(
            "says-implicit.dcm",
            &part10("1.2.840.10008.1.2", &ct_elements()),
        );
        let obj = open_header(&p).expect("opens");
        assert_eq!(
            crate::loader::str_of(&obj, tags::SERIES_INSTANCE_UID).as_deref(),
            Some("1.2.3")
        );
        // A retired group length inside a sequence item reads as it is.
        let mut item = explicit(Tag(0x0008, 0x0000), b"UL", "");
        item.truncate(6);
        item.extend_from_slice(&4u16.to_le_bytes());
        item.extend_from_slice(&0u32.to_le_bytes());
        item.extend(explicit(
            tags::REFERENCED_SOP_INSTANCE_UID,
            b"UI",
            "1.2.3.9",
        ));
        let mut seq = ct_elements();
        let mut it = vec![0xFE, 0xFF, 0x00, 0xE0];
        it.extend_from_slice(&(item.len() as u32).to_le_bytes());
        it.extend(item);
        seq.extend_from_slice(&[0x08, 0x00, 0x40, 0x11, b'S', b'Q', 0, 0]);
        seq.extend_from_slice(&(it.len() as u32).to_le_bytes());
        seq.extend(it);
        let p = write(
            "nested-group-length.dcm",
            &part10("1.2.840.10008.1.2.1", &seq),
        );
        assert!(open_full(&p).is_ok());
    }

    /// An implicit VR element with `n` bytes of `fill` as its value.
    fn implicit_blob(tag: Tag, n: usize, fill: u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + n);
        out.extend_from_slice(&tag.0.to_le_bytes());
        out.extend_from_slice(&tag.1.to_le_bytes());
        out.extend_from_slice(&(n as u32).to_le_bytes());
        out.resize(8 + n, fill);
        out
    }

    /// A header-less image with 32 MiB of pixels: asked for its header, the
    /// station reads the first chunk of the file and not the pixels; asked
    /// for all of it, all of it.
    #[test]
    fn a_bare_header_is_read_without_its_pixels() {
        let mut b = implicit_ct_header();
        let pixels = 32 << 20;
        b.extend(implicit_blob(tags::PIXEL_DATA, pixels, 0x5A));
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test_headerless");
        std::fs::create_dir_all(&dir).expect("create the folder");
        let path = dir.join("bare-large.dcm");
        std::fs::write(&path, &b).expect("write");

        for until in [tags::PIXEL_DATA, Tag(0x3000, 0x0000)] {
            let (obj, read) = read_bare(&path, Some(until)).expect("the header opens");
            assert!(read <= HEAD_CHUNK as u64, "{read} bytes read for a header");
            assert_eq!(
                crate::loader::str_of(&obj, tags::MODALITY).as_deref(),
                Some("CT")
            );
            assert!(obj.element(tags::PIXEL_DATA).is_err(), "and no pixels");
            assert_eq!(obj.meta().transfer_syntax(), "1.2.840.10008.1.2");
        }
        let (obj, read) = read_bare(&path, None).expect("the whole file opens");
        assert_eq!(read, b.len() as u64);
        let px = obj.element(tags::PIXEL_DATA).expect("with its pixels");
        assert_eq!(px.to_bytes().expect("bytes").len(), pixels);
    }

    /// The walk over a file sees what it would see over the file in memory,
    /// also where it has to jump past a large value to the next header (the
    /// read past the first chunk) and where a length runs past the end.
    #[test]
    fn the_walk_over_a_file_is_the_walk_over_its_bytes() {
        let mut b = implicit_ct_header();
        b.extend(implicit_blob(Tag(0x0011, 0x1010), 3 * HEAD_CHUNK + 6, 0xAB));
        b.extend(implicit(tags::SERIES_INSTANCE_UID, "1.2.3"));
        b.extend(implicit_blob(Tag(0x0029, 0x1010), 100, 0x01));
        let header = b.len();
        b.extend(implicit_blob(tags::PIXEL_DATA, 4 << 20, 0x00));
        let mut truncated = b.clone();
        truncated.truncate(header + 1000);
        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test_headerless");
        std::fs::create_dir_all(&dir).expect("create the folder");
        for (name, bytes) in [("jump.dcm", &b), ("jump-truncated.dcm", &truncated)] {
            let path = dir.join(name);
            std::fs::write(&path, bytes).expect("write");
            for enc in Enc::ALL {
                for stop in [
                    None,
                    Some(tags::PIXEL_DATA),
                    Some(Tag(0x0020, 0x0000)),
                    Some(Tag(0x3000, 0x0000)),
                ] {
                    let mut file = FileBytes::open(&path).expect("opens");
                    let w = walk(&mut file, enc, stop);
                    let m = walk(&mut bytes.as_slice(), enc, stop);
                    assert_eq!(
                        (w.elements, w.stop_at),
                        (m.elements, m.stop_at),
                        "{name} {enc:?} {stop:?}"
                    );
                    assert!(file.check().is_ok());
                }
            }
            let mut file = FileBytes::open(&path).expect("opens");
            assert_eq!(sniff(&mut file), sniff_bytes(bytes));
            let (obj, read) = read_bare(&path, Some(tags::PIXEL_DATA)).expect("opens");
            // The bytes up to the pixels, which the parser needs, and the
            // few element headers read past the first chunk on the way.
            let read = read as usize;
            assert!(
                (header..header + 256).contains(&read),
                "{name}: {read} bytes read for a header of {header}"
            );
            assert_eq!(
                crate::loader::str_of(&obj, tags::SERIES_INSTANCE_UID).as_deref(),
                Some("1.2.3")
            );
        }
    }
}
