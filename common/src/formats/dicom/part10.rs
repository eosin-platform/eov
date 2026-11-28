//! DICOM Part 10 files (PS3.10) with the data set encodings of PS3.5.
//!
//! - A file is a 128-byte preamble, `DICM`, the file meta information
//!   (group 0002, explicit VR little endian), then the data set in the
//!   encoding its transfer syntax names: explicit VR little endian (the
//!   uncompressed syntax and every compressed one) or implicit VR little
//!   endian. Deflated and big-endian data sets are refused.
//! - The data set is read up to the pixel data, whose position is
//!   recorded: pixel data is read frame by frame later
//!   ([`super::frames`]). The Per-frame Functional Groups Sequence, which
//!   has an item per frame, is not kept: each item is handed to a callback
//!   and dropped, so a file with a million frames does not need a million
//!   items in memory.
//! - Sequences and items may have defined or undefined lengths. An
//!   explicit VR `UN` element of undefined length is a sequence encoded in
//!   implicit VR (PS3.5 6.2.2), and so is a defined-length `UN` element of
//!   a tag the dictionary calls a sequence when its bytes parse as items;
//!   in implicit VR, any element of undefined length is a sequence.
//!
//! Files come from anywhere: every length is checked against the bytes
//! that remain in its file and enclosing value, values larger than
//! [`MAX_VALUE_BYTES`] (or beyond [`MAX_KEPT_BYTES`] in all) are skipped
//! instead of read, nesting is limited to [`MAX_DEPTH`] levels and a file
//! to [`MAX_ELEMENTS`] kept elements and items.

use super::dict;
use crate::ome_tiff::tiff::PositionalFile;
use crate::{Error, Result};

/// A data element tag, `(group << 16) | element`.
pub(crate) type Tag = u32;

pub(crate) const fn tag(group: u16, element: u16) -> Tag {
    ((group as u32) << 16) | element as u32
}

/// `(gggg,eeee)` with its keyword when the dictionary knows it.
pub(crate) fn tag_name(tag: Tag) -> String {
    match dict::keyword(tag) {
        Some(keyword) => format!("{keyword} ({:04X},{:04X})", tag >> 16, tag & 0xFFFF),
        None => format!("({:04X},{:04X})", tag >> 16, tag & 0xFFFF),
    }
}

/// The tags eov reads.
pub(crate) mod tags {
    use super::{Tag, tag};

    pub(crate) const MEDIA_STORAGE_SOP_CLASS_UID: Tag = tag(0x0002, 0x0002);
    pub(crate) const TRANSFER_SYNTAX_UID: Tag = tag(0x0002, 0x0010);
    pub(crate) const IMAGE_TYPE: Tag = tag(0x0008, 0x0008);
    pub(crate) const SOP_CLASS_UID: Tag = tag(0x0008, 0x0016);
    pub(crate) const SOP_INSTANCE_UID: Tag = tag(0x0008, 0x0018);
    pub(crate) const SPACING_BETWEEN_SLICES: Tag = tag(0x0018, 0x0088);
    pub(crate) const SERIES_INSTANCE_UID: Tag = tag(0x0020, 0x000E);
    pub(crate) const INSTANCE_NUMBER: Tag = tag(0x0020, 0x0013);
    pub(crate) const CONCATENATION_UID: Tag = tag(0x0020, 0x9161);
    pub(crate) const IN_CONCATENATION_NUMBER: Tag = tag(0x0020, 0x9162);
    pub(crate) const CONCATENATION_FRAME_OFFSET_NUMBER: Tag = tag(0x0020, 0x9228);
    pub(crate) const DIMENSION_ORGANIZATION_TYPE: Tag = tag(0x0020, 0x9311);
    pub(crate) const SAMPLES_PER_PIXEL: Tag = tag(0x0028, 0x0002);
    pub(crate) const PHOTOMETRIC_INTERPRETATION: Tag = tag(0x0028, 0x0004);
    pub(crate) const PLANAR_CONFIGURATION: Tag = tag(0x0028, 0x0006);
    pub(crate) const NUMBER_OF_FRAMES: Tag = tag(0x0028, 0x0008);
    pub(crate) const ROWS: Tag = tag(0x0028, 0x0010);
    pub(crate) const COLUMNS: Tag = tag(0x0028, 0x0011);
    pub(crate) const PIXEL_SPACING: Tag = tag(0x0028, 0x0030);
    pub(crate) const BITS_ALLOCATED: Tag = tag(0x0028, 0x0100);
    pub(crate) const BITS_STORED: Tag = tag(0x0028, 0x0101);
    pub(crate) const PIXEL_REPRESENTATION: Tag = tag(0x0028, 0x0103);
    pub(crate) const ICC_PROFILE: Tag = tag(0x0028, 0x2000);
    pub(crate) const PIXEL_MEASURES_SEQUENCE: Tag = tag(0x0028, 0x9110);
    pub(crate) const Z_OFFSET_IN_SLIDE_COORDINATE_SYSTEM: Tag = tag(0x0040, 0x074A);
    pub(crate) const TOTAL_PIXEL_MATRIX_COLUMNS: Tag = tag(0x0048, 0x0006);
    pub(crate) const TOTAL_PIXEL_MATRIX_ROWS: Tag = tag(0x0048, 0x0007);
    pub(crate) const OPTICAL_PATH_SEQUENCE: Tag = tag(0x0048, 0x0105);
    pub(crate) const OPTICAL_PATH_IDENTIFIER: Tag = tag(0x0048, 0x0106);
    pub(crate) const OBJECTIVE_LENS_POWER: Tag = tag(0x0048, 0x0112);
    pub(crate) const REFERENCED_IMAGE_NAVIGATION_SEQUENCE: Tag = tag(0x0048, 0x0200);
    pub(crate) const OPTICAL_PATH_IDENTIFICATION_SEQUENCE: Tag = tag(0x0048, 0x0207);
    pub(crate) const PLANE_POSITION_SLIDE_SEQUENCE: Tag = tag(0x0048, 0x021A);
    pub(crate) const COLUMN_POSITION_IN_TOTAL_IMAGE_PIXEL_MATRIX: Tag = tag(0x0048, 0x021E);
    pub(crate) const ROW_POSITION_IN_TOTAL_IMAGE_PIXEL_MATRIX: Tag = tag(0x0048, 0x021F);
    pub(crate) const NUMBER_OF_OPTICAL_PATHS: Tag = tag(0x0048, 0x0302);
    pub(crate) const TOTAL_PIXEL_MATRIX_FOCAL_PLANES: Tag = tag(0x0048, 0x0303);
    pub(crate) const SHARED_FUNCTIONAL_GROUPS_SEQUENCE: Tag = tag(0x5200, 0x9229);
    pub(crate) const PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE: Tag = tag(0x5200, 0x9230);
    pub(crate) const EXTENDED_OFFSET_TABLE: Tag = tag(0x7FE0, 0x0001);
    pub(crate) const EXTENDED_OFFSET_TABLE_LENGTHS: Tag = tag(0x7FE0, 0x0002);
    pub(crate) const FLOAT_PIXEL_DATA: Tag = tag(0x7FE0, 0x0008);
    pub(crate) const DOUBLE_FLOAT_PIXEL_DATA: Tag = tag(0x7FE0, 0x0009);
    pub(crate) const PIXEL_DATA: Tag = tag(0x7FE0, 0x0010);
    pub(crate) const ITEM: Tag = tag(0xFFFE, 0xE000);
    pub(crate) const ITEM_DELIMITATION: Tag = tag(0xFFFE, 0xE00D);
    pub(crate) const SEQUENCE_DELIMITATION: Tag = tag(0xFFFE, 0xE0DD);
}

pub(crate) const IMPLICIT_VR_LITTLE_ENDIAN: &str = "1.2.840.10008.1.2";
pub(crate) const EXPLICIT_VR_LITTLE_ENDIAN: &str = "1.2.840.10008.1.2.1";
pub(crate) const DEFLATED_EXPLICIT_VR_LITTLE_ENDIAN: &str = "1.2.840.10008.1.2.1.99";
pub(crate) const EXPLICIT_VR_BIG_ENDIAN: &str = "1.2.840.10008.1.2.2";
pub(crate) const JPEG_BASELINE: &str = "1.2.840.10008.1.2.4.50";
pub(crate) const JPEG_EXTENDED: &str = "1.2.840.10008.1.2.4.51";
pub(crate) const JPEG_2000_LOSSLESS: &str = "1.2.840.10008.1.2.4.90";
pub(crate) const JPEG_2000: &str = "1.2.840.10008.1.2.4.91";

/// The value length that means "undefined" (delimited).
pub(crate) const UNDEFINED_LENGTH: u32 = 0xFFFF_FFFF;

/// Deepest nesting of sequences and items (a sequence and its item are two
/// levels).
pub(crate) const MAX_DEPTH: usize = 32;

/// Most elements and items kept from one file (per-frame items are not
/// kept and not counted).
pub(crate) const MAX_ELEMENTS: usize = 1 << 20;

/// Largest value read into memory; larger values (none that eov needs)
/// are skipped.
pub(crate) const MAX_VALUE_BYTES: u64 = 16 << 20;

/// Most bytes of values kept from one file (per-frame items are not kept
/// and not counted); further values are skipped.
pub(crate) const MAX_KEPT_BYTES: u64 = 64 << 20;

/// Most frames one file may have.
pub(crate) const MAX_FRAMES: u64 = 1 << 22;

/// Bytes read at once while parsing: few at first (the Series Instance UID
/// that decides whether a file is of interest is near its start), then up
/// to this many.
const CHUNK: usize = 64 * 1024;
const FIRST_CHUNK: usize = 4 * 1024;

/// A value representation: two upper-case letters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Vr(pub [u8; 2]);

impl Vr {
    pub(crate) const SQ: Vr = Vr(*b"SQ");
    pub(crate) const UN: Vr = Vr(*b"UN");
    /// Items and delimiters, which have no VR.
    const NONE: Vr = Vr(*b"--");

    /// Whether this is one of the VRs of PS3.5 6.2.
    pub(crate) fn is_known(self) -> bool {
        matches!(
            &self.0,
            b"AE"
                | b"AS"
                | b"AT"
                | b"CS"
                | b"DA"
                | b"DS"
                | b"DT"
                | b"FD"
                | b"FL"
                | b"IS"
                | b"LO"
                | b"LT"
                | b"OB"
                | b"OD"
                | b"OF"
                | b"OL"
                | b"OV"
                | b"OW"
                | b"PN"
                | b"SH"
                | b"SL"
                | b"SQ"
                | b"SS"
                | b"ST"
                | b"SV"
                | b"TM"
                | b"UC"
                | b"UI"
                | b"UL"
                | b"UN"
                | b"UR"
                | b"US"
                | b"UT"
                | b"UV"
        )
    }

    /// Whether explicit VR encodes the length in 4 bytes after 2 reserved
    /// ones (PS3.5 7.1.2). VRs this reader does not know are taken to, as
    /// new VRs are.
    fn has_long_length(self) -> bool {
        matches!(
            &self.0,
            b"OB"
                | b"OD"
                | b"OF"
                | b"OL"
                | b"OV"
                | b"OW"
                | b"SQ"
                | b"SV"
                | b"UC"
                | b"UN"
                | b"UR"
                | b"UT"
                | b"UV"
        ) || !self.is_known()
    }

    pub(crate) fn as_str(&self) -> &str {
        std::str::from_utf8(&self.0).unwrap_or("??")
    }
}

/// How a data set is encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Syntax {
    ExplicitLittle,
    ImplicitLittle,
}

/// The value of an element.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Value {
    /// The value's bytes, padding included (little endian).
    Bytes(Vec<u8>),
    /// A sequence's items.
    Items(Vec<DataSet>),
    /// A value too large to keep, or not needed (encapsulated pixel data of
    /// an icon).
    Skipped,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Element {
    pub tag: Tag,
    /// The VR the file gives (or the dictionary's, in implicit VR).
    pub vr: Vr,
    pub value: Value,
}

impl Element {
    /// The VR to interpret the value with: the dictionary's when the file
    /// says `UN`.
    pub(crate) fn effective_vr(&self) -> Vr {
        if self.vr == Vr::UN {
            dict::vr(self.tag).unwrap_or(Vr::UN)
        } else {
            self.vr
        }
    }
}

/// Text from DICOM bytes: UTF-8 when the bytes are valid UTF-8 (`ISO_IR
/// 192` and the default repertoire), else ISO 8859-1 (`ISO_IR 100`).
pub(crate) fn decode_text(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(text) => text.to_string(),
        Err(_) => bytes.iter().map(|&b| char::from(b)).collect(),
    }
}

/// `text` without the padding DICOM allows around values.
fn trim_value(text: &str) -> &str {
    text.trim_matches(|c: char| c == ' ' || c == '\0')
}

/// A data set: its elements in file order.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct DataSet {
    pub elements: Vec<Element>,
}

impl DataSet {
    pub(crate) fn get(&self, tag: Tag) -> Option<&Element> {
        self.elements.iter().find(|element| element.tag == tag)
    }

    pub(crate) fn bytes(&self, tag: Tag) -> Option<&[u8]> {
        match &self.get(tag)?.value {
            Value::Bytes(bytes) => Some(bytes),
            _ => None,
        }
    }

    /// The values of a string element, without padding.
    pub(crate) fn strings(&self, tag: Tag) -> Vec<String> {
        self.bytes(tag)
            .map(|bytes| {
                decode_text(bytes)
                    .split('\\')
                    .map(|value| trim_value(value).to_string())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The first value of a string element, without padding; `None` when
    /// the element is absent or empty.
    pub(crate) fn string(&self, tag: Tag) -> Option<String> {
        self.strings(tag)
            .into_iter()
            .next()
            .filter(|value| !value.is_empty())
    }

    /// The numbers of a numeric element (binary, or `DS`/`IS` text).
    pub(crate) fn numbers(&self, tag: Tag) -> Vec<f64> {
        let Some(element) = self.get(tag) else {
            return Vec::new();
        };
        let Value::Bytes(bytes) = &element.value else {
            return Vec::new();
        };
        numbers(element.effective_vr(), bytes)
    }

    /// The first number of a numeric element.
    pub(crate) fn number(&self, tag: Tag) -> Option<f64> {
        self.numbers(tag).into_iter().next()
    }

    /// The first value of an integer element, when it is an integer that
    /// fits.
    pub(crate) fn int(&self, tag: Tag) -> Option<i64> {
        self.number(tag)
            .filter(|value| value.fract() == 0.0 && value.abs() < 9.0e15)
            .map(|value| value as i64)
    }

    /// The first value of a non-negative integer element.
    pub(crate) fn uint(&self, tag: Tag) -> Option<u64> {
        self.int(tag).and_then(|value| u64::try_from(value).ok())
    }

    /// The items of a sequence (none when the element is absent or not a
    /// sequence).
    pub(crate) fn items(&self, tag: Tag) -> &[DataSet] {
        match self.get(tag).map(|element| &element.value) {
            Some(Value::Items(items)) => items,
            _ => &[],
        }
    }

    /// The first item of a sequence.
    pub(crate) fn item(&self, tag: Tag) -> Option<&DataSet> {
        self.items(tag).first()
    }
}

/// The numbers in the value of an element of VR `vr`.
pub(crate) fn numbers(vr: Vr, bytes: &[u8]) -> Vec<f64> {
    macro_rules! binary {
        ($ty:ty) => {
            bytes
                .chunks_exact(std::mem::size_of::<$ty>())
                .map(|b| {
                    let mut raw = [0u8; std::mem::size_of::<$ty>()];
                    raw.copy_from_slice(b);
                    <$ty>::from_le_bytes(raw) as f64
                })
                .collect()
        };
    }
    match &vr.0 {
        b"US" => binary!(u16),
        b"SS" => binary!(i16),
        b"UL" => binary!(u32),
        b"SL" => binary!(i32),
        b"UV" => binary!(u64),
        b"SV" => binary!(i64),
        b"FL" => binary!(f32),
        b"FD" => binary!(f64),
        b"DS" | b"IS" => decode_text(bytes)
            .split('\\')
            .filter_map(|value| trim_value(value).parse::<f64>().ok())
            .filter(|value| value.is_finite())
            .collect(),
        _ => Vec::new(),
    }
}

/// Where a file's pixel data is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PixelData {
    pub tag: Tag,
    /// Absolute offset of the first byte of the value.
    pub offset: u64,
    /// The value's length; `None` when undefined (encapsulated frames).
    pub length: Option<u64>,
}

/// What [`parse`] read.
#[derive(Debug, Clone)]
pub(crate) struct ParsedFile {
    /// The file meta information (group 0002).
    pub meta: DataSet,
    /// The data set up to the pixel data, without the Per-frame Functional
    /// Groups Sequence and the Referenced Image Navigation Sequence.
    pub data: DataSet,
    pub transfer_syntax: String,
    pub pixel_data: Option<PixelData>,
    /// The Extended Offset Table (7FE0,0001), if the file has one.
    pub extended_offsets: Option<Vec<u64>>,
    /// Whether the whole header was read (parsing stops early on request:
    /// another series, or the per-frame callback).
    pub complete: bool,
    /// Bytes of values kept (see [`MAX_KEPT_BYTES`]).
    pub kept_bytes: u64,
}

impl ParsedFile {
    /// The SOP class: the file meta's Media Storage SOP Class UID, else the
    /// data set's SOP Class UID.
    pub(crate) fn sop_class(&self) -> Option<String> {
        self.meta
            .string(tags::MEDIA_STORAGE_SOP_CLASS_UID)
            .or_else(|| self.data.string(tags::SOP_CLASS_UID))
    }
}

/// When [`parse`] stops early.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ParseOptions<'a> {
    /// Stop once the Series Instance UID is read and differs from this.
    pub series: Option<&'a str>,
    /// Stop (incomplete) once this many bytes of the file have been parsed.
    pub max_header_bytes: Option<u64>,
}

/// Positional reads through a buffer, so that parsing small elements does
/// not cost a system call each.
struct Cursor<'f> {
    file: &'f PositionalFile,
    pos: u64,
    end: u64,
    buf: Vec<u8>,
    buf_start: u64,
    /// Bytes read at the next refill.
    chunk: usize,
}

fn truncated(what: &str) -> Error {
    Error::InvalidFormat(format!("the file ends inside {what}"))
}

impl<'f> Cursor<'f> {
    fn new(file: &'f PositionalFile, pos: u64) -> Self {
        Self {
            file,
            pos,
            end: file.len(),
            buf: Vec::new(),
            buf_start: 0,
            chunk: FIRST_CHUNK,
        }
    }

    fn remaining(&self) -> u64 {
        self.end.saturating_sub(self.pos)
    }

    fn at_end(&self) -> bool {
        self.pos >= self.end
    }

    /// The next `n` bytes (`n` ≤ [`CHUNK`]), not consumed.
    fn peek(&mut self, n: usize) -> Result<&[u8]> {
        if n as u64 > self.remaining() {
            return Err(truncated("an element"));
        }
        let buffered_end = self.buf_start + self.buf.len() as u64;
        if self.pos < self.buf_start || self.pos + n as u64 > buffered_end {
            let len = (self.chunk.max(n) as u64).min(self.remaining()) as usize;
            self.chunk = (self.chunk * 2).min(CHUNK);
            // An unreadable file leaves an empty buffer, not a wrong one.
            let mut buf = std::mem::take(&mut self.buf);
            buf.clear();
            buf.resize(len, 0);
            self.file.read_exact_at(&mut buf, self.pos)?;
            self.buf = buf;
            self.buf_start = self.pos;
        }
        let start = (self.pos - self.buf_start) as usize;
        self.buf
            .get(start..start + n)
            .ok_or_else(|| truncated("an element"))
    }

    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.peek(N)?);
        self.pos += N as u64;
        Ok(out)
    }

    fn take_vec(&mut self, len: u64) -> Result<Vec<u8>> {
        if len > self.remaining() {
            return Err(truncated("a value"));
        }
        let bytes = if len as usize <= CHUNK {
            self.peek(len as usize)?.to_vec()
        } else {
            self.file.read_vec_at(self.pos, len)?
        };
        self.pos += len;
        Ok(bytes)
    }

    fn skip(&mut self, len: u64) -> Result<()> {
        if len > self.remaining() {
            return Err(truncated("a value"));
        }
        self.pos += len;
        Ok(())
    }
}

/// An element's header.
#[derive(Debug, Clone, Copy)]
struct Header {
    tag: Tag,
    vr: Vr,
    len: u32,
    /// Read in implicit VR (`vr` is the dictionary's).
    implicit: bool,
}

fn read_header(cur: &mut Cursor<'_>, syntax: Syntax) -> Result<Header> {
    let b: [u8; 8] = cur.take()?;
    let tag = tag(
        u16::from_le_bytes([b[0], b[1]]),
        u16::from_le_bytes([b[2], b[3]]),
    );
    let long = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    if tag >> 16 == 0xFFFE {
        return Ok(Header {
            tag,
            vr: Vr::NONE,
            len: long,
            implicit: true,
        });
    }
    match syntax {
        Syntax::ImplicitLittle => Ok(Header {
            tag,
            vr: dict::vr(tag).unwrap_or(Vr::UN),
            len: long,
            implicit: true,
        }),
        Syntax::ExplicitLittle => {
            let vr = Vr([b[4], b[5]]);
            if !vr.0.iter().all(u8::is_ascii_uppercase) {
                return Err(Error::InvalidFormat(format!(
                    "{} has no valid VR (an implicit VR data set in an explicit VR file?)",
                    tag_name(tag)
                )));
            }
            if vr.has_long_length() {
                let len: [u8; 4] = cur.take()?;
                Ok(Header {
                    tag,
                    vr,
                    len: u32::from_le_bytes(len),
                    implicit: false,
                })
            } else {
                Ok(Header {
                    tag,
                    vr,
                    len: u32::from(u16::from_le_bytes([b[6], b[7]])),
                    implicit: false,
                })
            }
        }
    }
}

/// What a value is.
enum Kind {
    Bytes,
    /// Items in this encoding.
    Sequence(Syntax),
    /// A defined-length `UN` value of a tag the dictionary calls a
    /// sequence: implicit VR items, if its bytes parse as such.
    MaybeSequence,
    /// Encapsulated pixel data (of an icon): fragments, skipped.
    Encapsulated,
}

struct Parser<'f> {
    cur: Cursor<'f>,
    elements: usize,
    kept_bytes: u64,
}

impl<'f> Parser<'f> {
    fn count(&mut self) -> Result<()> {
        self.elements += 1;
        if self.elements > MAX_ELEMENTS {
            return Err(Error::InvalidFormat(format!(
                "the file has more than {MAX_ELEMENTS} elements"
            )));
        }
        Ok(())
    }

    /// The end of a value of length `len` that starts here (`None` when
    /// undefined).
    fn end_of(&self, len: u32, what: Tag) -> Result<Option<u64>> {
        if len == UNDEFINED_LENGTH {
            return Ok(None);
        }
        let end = self.cur.pos + u64::from(len);
        if end > self.cur.end {
            return Err(Error::InvalidFormat(format!(
                "{} ({len} bytes) runs past the end of the file",
                tag_name(what)
            )));
        }
        Ok(Some(end))
    }

    fn kind(header: &Header, syntax: Syntax) -> Kind {
        if header.tag == tags::PIXEL_DATA && header.len == UNDEFINED_LENGTH {
            return Kind::Encapsulated;
        }
        if header.vr == Vr::SQ {
            return Kind::Sequence(syntax);
        }
        if header.implicit {
            return if header.len == UNDEFINED_LENGTH {
                Kind::Sequence(Syntax::ImplicitLittle)
            } else {
                Kind::Bytes
            };
        }
        if header.vr == Vr::UN {
            if header.len == UNDEFINED_LENGTH {
                return Kind::Sequence(Syntax::ImplicitLittle);
            }
            if dict::vr(header.tag) == Some(Vr::SQ) {
                return Kind::MaybeSequence;
            }
        }
        Kind::Bytes
    }

    fn value(&mut self, header: Header, syntax: Syntax, depth: usize) -> Result<Value> {
        match Self::kind(&header, syntax) {
            Kind::Sequence(inner) => Ok(Value::Items(self.sequence(
                header.len,
                header.tag,
                inner,
                depth + 1,
            )?)),
            Kind::MaybeSequence => {
                let (pos, elements, kept) = (self.cur.pos, self.elements, self.kept_bytes);
                match self.sequence(header.len, header.tag, Syntax::ImplicitLittle, depth + 1) {
                    Ok(items) => Ok(Value::Items(items)),
                    Err(_) => {
                        self.cur.pos = pos;
                        self.elements = elements;
                        self.kept_bytes = kept;
                        self.bytes(header)
                    }
                }
            }
            Kind::Encapsulated => {
                self.skip_fragments(header.tag)?;
                Ok(Value::Skipped)
            }
            Kind::Bytes => self.bytes(header),
        }
    }

    fn bytes(&mut self, header: Header) -> Result<Value> {
        if header.len == UNDEFINED_LENGTH {
            return Err(Error::InvalidFormat(format!(
                "{} ({}) has an undefined length",
                tag_name(header.tag),
                header.vr.as_str()
            )));
        }
        let len = u64::from(header.len);
        if len > self.cur.remaining() {
            return Err(Error::InvalidFormat(format!(
                "{} ({len} bytes) runs past the end of the file",
                tag_name(header.tag)
            )));
        }
        let kept = self.kept_bytes.saturating_add(len);
        if len > MAX_VALUE_BYTES || kept > MAX_KEPT_BYTES {
            self.cur.skip(len)?;
            return Ok(Value::Skipped);
        }
        self.kept_bytes = kept;
        Ok(Value::Bytes(self.cur.take_vec(len)?))
    }

    /// Skips the fragments of encapsulated pixel data, up to and with the
    /// sequence delimiter.
    fn skip_fragments(&mut self, what: Tag) -> Result<()> {
        loop {
            let header = read_header(&mut self.cur, Syntax::ImplicitLittle)?;
            match header.tag {
                tags::ITEM if header.len != UNDEFINED_LENGTH => {
                    self.count()?;
                    self.cur.skip(u64::from(header.len))?;
                }
                tags::SEQUENCE_DELIMITATION => return Ok(()),
                other => {
                    return Err(Error::InvalidFormat(format!(
                        "{} holds {} among its fragments",
                        tag_name(what),
                        tag_name(other)
                    )));
                }
            }
        }
    }

    fn sequence(
        &mut self,
        len: u32,
        what: Tag,
        syntax: Syntax,
        depth: usize,
    ) -> Result<Vec<DataSet>> {
        if depth > MAX_DEPTH {
            return Err(Error::InvalidFormat(format!(
                "sequences are nested more than {MAX_DEPTH} levels deep"
            )));
        }
        let end = self.end_of(len, what)?;
        let mut items = Vec::new();
        loop {
            if let Some(end) = end {
                if self.cur.pos == end {
                    break;
                }
                if self.cur.pos > end {
                    return Err(Error::InvalidFormat(format!(
                        "an item of {} runs past the end of the sequence",
                        tag_name(what)
                    )));
                }
            }
            let header = read_header(&mut self.cur, syntax)?;
            match header.tag {
                tags::ITEM => {
                    self.count()?;
                    let item_end = self.end_of(header.len, what)?;
                    if let (Some(item_end), Some(end)) = (item_end, end)
                        && item_end > end
                    {
                        return Err(Error::InvalidFormat(format!(
                            "an item of {} runs past the end of the sequence",
                            tag_name(what)
                        )));
                    }
                    items.push(self.dataset(syntax, item_end, depth + 1)?);
                }
                tags::SEQUENCE_DELIMITATION if end.is_none() => break,
                other => {
                    return Err(Error::InvalidFormat(format!(
                        "{} holds {} where an item belongs",
                        tag_name(what),
                        tag_name(other)
                    )));
                }
            }
        }
        Ok(items)
    }

    /// A data set that ends at `end`, or at an item delimiter when `None`.
    fn dataset(&mut self, syntax: Syntax, end: Option<u64>, depth: usize) -> Result<DataSet> {
        if depth > MAX_DEPTH {
            return Err(Error::InvalidFormat(format!(
                "sequences are nested more than {MAX_DEPTH} levels deep"
            )));
        }
        let mut dataset = DataSet::default();
        loop {
            match end {
                Some(end) => {
                    if self.cur.pos == end {
                        break;
                    }
                    if self.cur.pos > end {
                        return Err(Error::InvalidFormat(
                            "an element runs past the end of its item".into(),
                        ));
                    }
                }
                None if self.cur.at_end() => return Err(truncated("an item")),
                None => {}
            }
            let header = read_header(&mut self.cur, syntax)?;
            match header.tag {
                // A delimiter ends an undefined-length item; one in a
                // defined-length item is out of place but harmless.
                tags::ITEM_DELIMITATION if end.is_none() => break,
                tags::ITEM_DELIMITATION => continue,
                tags::ITEM | tags::SEQUENCE_DELIMITATION => {
                    return Err(Error::InvalidFormat(format!(
                        "{} where a data element belongs",
                        tag_name(header.tag)
                    )));
                }
                _ => {}
            }
            self.count()?;
            let value = self.value(header, syntax, depth)?;
            if let Some(end) = end
                && self.cur.pos > end
            {
                return Err(Error::InvalidFormat(format!(
                    "{} runs past the end of its item",
                    tag_name(header.tag)
                )));
            }
            dataset.elements.push(Element {
                tag: header.tag,
                vr: header.vr,
                value,
            });
        }
        Ok(dataset)
    }

    /// The items of the Per-frame Functional Groups Sequence, each handed
    /// to `per_frame` (with the data set `data` around them) and dropped.
    /// `Ok(false)` when `per_frame` asked to stop.
    fn per_frame(
        &mut self,
        header: Header,
        syntax: Syntax,
        data: &DataSet,
        per_frame: PerFrame<'_>,
    ) -> Result<bool> {
        let syntax = match Self::kind(&header, syntax) {
            Kind::Sequence(inner) => inner,
            Kind::MaybeSequence => Syntax::ImplicitLittle,
            _ => {
                // Not a sequence: no per-frame groups.
                self.bytes(header)?;
                return Ok(true);
            }
        };
        let end = self.end_of(header.len, header.tag)?;
        let mut count = 0u64;
        loop {
            if let Some(end) = end
                && self.cur.pos >= end
            {
                break;
            }
            let item = read_header(&mut self.cur, syntax)?;
            match item.tag {
                tags::ITEM => {
                    count += 1;
                    if count > MAX_FRAMES {
                        return Err(Error::InvalidFormat(format!(
                            "the file has more than {MAX_FRAMES} per-frame functional groups"
                        )));
                    }
                    let item_end = self.end_of(item.len, header.tag)?;
                    if let (Some(item_end), Some(end)) = (item_end, end)
                        && item_end > end
                    {
                        return Err(Error::InvalidFormat(
                            "an item of the per-frame functional groups runs past its end".into(),
                        ));
                    }
                    // The item is not kept, so its elements and bytes are
                    // not counted; its own size is bounded all the same.
                    let (elements, kept) = (self.elements, self.kept_bytes);
                    let dataset = self.dataset(syntax, item_end, 2)?;
                    (self.elements, self.kept_bytes) = (elements, kept);
                    if !per_frame(&dataset, data) {
                        return Ok(false);
                    }
                }
                tags::SEQUENCE_DELIMITATION if end.is_none() => break,
                other => {
                    return Err(Error::InvalidFormat(format!(
                        "the per-frame functional groups hold {} where an item belongs",
                        tag_name(other)
                    )));
                }
            }
        }
        Ok(true)
    }
}

/// Whether `file` starts like a Part 10 file (preamble and `DICM`).
pub(crate) fn is_part10(file: &PositionalFile) -> bool {
    let mut head = [0u8; 132];
    file.len() >= 132 && file.read_exact_at(&mut head, 0).is_ok() && &head[128..] == b"DICM"
}

/// Takes a frame's functional groups and the data set around them, up to
/// the sequence they are in; returns whether to go on.
pub(crate) type PerFrame<'a> = &'a mut dyn FnMut(&DataSet, &DataSet) -> bool;

/// Reads the header of the Part 10 file `file`: the file meta information
/// and the data set up to the pixel data. Each item of the Per-frame
/// Functional Groups Sequence goes to `per_frame` (with the data set read
/// so far), which returns whether to go on.
pub(crate) fn parse(
    file: &PositionalFile,
    options: &ParseOptions<'_>,
    per_frame: PerFrame<'_>,
) -> Result<ParsedFile> {
    if !is_part10(file) {
        return Err(Error::UnsupportedFormat(
            "not a DICOM file (no DICM preamble)".into(),
        ));
    }
    let mut parser = Parser {
        cur: Cursor::new(file, 132),
        elements: 0,
        kept_bytes: 0,
    };

    // File meta information: explicit VR little endian, group 0002.
    let mut meta = DataSet::default();
    while parser.cur.remaining() >= 8 {
        let group = {
            let b = parser.cur.peek(2)?;
            u16::from_le_bytes([b[0], b[1]])
        };
        if group != 0x0002 {
            break;
        }
        let header = read_header(&mut parser.cur, Syntax::ExplicitLittle)?;
        parser.count()?;
        let value = parser.value(header, Syntax::ExplicitLittle, 0)?;
        meta.elements.push(Element {
            tag: header.tag,
            vr: header.vr,
            value,
        });
    }
    let transfer_syntax = meta
        .string(tags::TRANSFER_SYNTAX_UID)
        .ok_or_else(|| Error::InvalidFormat("the file names no transfer syntax".into()))?;
    let syntax = match transfer_syntax.as_str() {
        IMPLICIT_VR_LITTLE_ENDIAN => Syntax::ImplicitLittle,
        DEFLATED_EXPLICIT_VR_LITTLE_ENDIAN => {
            return Err(Error::Unsupported(format!(
                "deflated DICOM data sets (transfer syntax {transfer_syntax})"
            )));
        }
        EXPLICIT_VR_BIG_ENDIAN => {
            return Err(Error::Unsupported(format!(
                "big-endian DICOM (transfer syntax {transfer_syntax})"
            )));
        }
        // Every other transfer syntax encodes the data set in explicit VR
        // little endian.
        _ => Syntax::ExplicitLittle,
    };

    let mut parsed = ParsedFile {
        meta,
        data: DataSet::default(),
        transfer_syntax,
        pixel_data: None,
        extended_offsets: None,
        complete: true,
        kept_bytes: 0,
    };
    loop {
        if parser.cur.at_end() {
            break;
        }
        if options
            .max_header_bytes
            .is_some_and(|max| parser.cur.pos > max)
        {
            parsed.complete = false;
            break;
        }
        let header = read_header(&mut parser.cur, syntax)?;
        match header.tag {
            tags::PIXEL_DATA | tags::FLOAT_PIXEL_DATA | tags::DOUBLE_FLOAT_PIXEL_DATA => {
                let length = (header.len != UNDEFINED_LENGTH).then_some(u64::from(header.len));
                if let Some(length) = length
                    && length > parser.cur.remaining()
                {
                    return Err(Error::InvalidFormat(format!(
                        "the pixel data ({length} bytes) runs past the end of the file"
                    )));
                }
                parsed.pixel_data = Some(PixelData {
                    tag: header.tag,
                    offset: parser.cur.pos,
                    length,
                });
                break;
            }
            tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE => {
                if !parser.per_frame(header, syntax, &parsed.data, per_frame)? {
                    parsed.complete = false;
                    break;
                }
            }
            tags::REFERENCED_IMAGE_NAVIGATION_SEQUENCE => {
                // One item per localizer tile, and nothing eov uses.
                let (elements, kept) = (parser.elements, parser.kept_bytes);
                parser.value(header, syntax, 0)?;
                (parser.elements, parser.kept_bytes) = (elements, kept);
            }
            tags::EXTENDED_OFFSET_TABLE => {
                if header.len == UNDEFINED_LENGTH || u64::from(header.len) > 8 * MAX_FRAMES {
                    return Err(Error::InvalidFormat(format!(
                        "the extended offset table has {} bytes",
                        header.len
                    )));
                }
                let bytes = parser.cur.take_vec(u64::from(header.len))?;
                parsed.extended_offsets = Some(
                    bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|b| u64::from_le_bytes(*b))
                        .collect(),
                );
            }
            tags::EXTENDED_OFFSET_TABLE_LENGTHS => {
                parser.bytes(header)?;
            }
            tags::ITEM | tags::ITEM_DELIMITATION | tags::SEQUENCE_DELIMITATION => {
                return Err(Error::InvalidFormat(format!(
                    "{} outside a sequence",
                    tag_name(header.tag)
                )));
            }
            _ => {
                parser.count()?;
                let value = parser.value(header, syntax, 0)?;
                let element = Element {
                    tag: header.tag,
                    vr: header.vr,
                    value,
                };
                let other_series = header.tag == tags::SERIES_INSTANCE_UID
                    && options.series.is_some_and(|series| {
                        DataSet {
                            elements: vec![element.clone()],
                        }
                        .string(tags::SERIES_INSTANCE_UID)
                        .as_deref()
                            != Some(series)
                    });
                parsed.data.elements.push(element);
                if other_series {
                    parsed.complete = false;
                    break;
                }
            }
        }
    }
    parsed.kept_bytes = parser.kept_bytes;
    Ok(parsed)
}
