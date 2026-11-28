//! The ZISRAW container: segments, the file header, the subblock
//! directory, subblock headers, the metadata segment and attachments.
//!
//! Every segment starts with a 32-byte header: a 16-byte ASCII id
//! (`ZISRAWFILE`, `ZISRAWDIRECTORY`, `ZISRAWSUBBLOCK`, `ZISRAWMETADATA`,
//! `ZISRAWATTDIR`, `ZISRAWATTACH`, `DELETED`) and the allocated and used
//! sizes of the data that follows. Numbers are little-endian. Positions are
//! relative to the start of the file's `ZISRAWFILE` segment, so a CZI
//! embedded in an attachment (a label or a slide preview) reads the same
//! way from its own start: a [`Container`] is a CZI at some place in a
//! file.

use crate::ome_tiff::tiff::PositionalFile;
use crate::{Error, Result};

/// Bytes of a segment header.
pub(super) const SEGMENT_HEADER: u64 = 32;

/// Fixed part of a directory entry (schema `DV`), before its dimensions.
const ENTRY_BYTES: usize = 32;

/// One dimension of a directory entry.
const DIMENSION_BYTES: usize = 20;

/// Most dimensions an entry may have (CZI defines about a dozen).
const MAX_DIMENSIONS: usize = 40;

/// Most subblocks a file may have.
pub(super) const MAX_ENTRIES: usize = 1 << 22;

/// Largest subblock directory read.
const MAX_DIRECTORY_BYTES: u64 = 512 << 20;

/// First and largest part of the directory read to recognise a file.
const FIRST_SCAN_BYTES: u64 = 64 << 10;
const MAX_SCAN_BYTES: u64 = 16 << 20;

/// Largest metadata XML read.
const MAX_XML_BYTES: u64 = 64 << 20;

/// Most attachments a file may list.
const MAX_ATTACHMENTS: usize = 1 << 16;

/// Bytes of an attachment entry (schema `A1`).
const ATTACHMENT_ENTRY_BYTES: usize = 128;

/// Where the data of a metadata or attachment segment starts, after its
/// segment header (the rest of the 256 bytes is its own header).
const SEGMENT_DATA_OFFSET: u64 = 256;

/// A CZI at some place in a file: the whole file, or one embedded in an
/// attachment.
#[derive(Clone, Copy)]
pub(super) struct Container<'a> {
    pub file: &'a PositionalFile,
    /// Where its `ZISRAWFILE` segment starts in the file.
    pub base: u64,
    /// Where its bytes end in the file.
    pub end: u64,
}

impl<'a> Container<'a> {
    /// The CZI that is the whole file.
    pub(super) fn whole(file: &'a PositionalFile) -> Self {
        Self {
            file,
            base: 0,
            end: file.len(),
        }
    }

    /// The position in the file of `len` bytes at `position` of this CZI,
    /// if they lie inside it.
    pub(super) fn absolute(&self, position: u64, len: u64) -> Result<u64> {
        let start = self.base.checked_add(position);
        match start.and_then(|start| start.checked_add(len).map(|end| (start, end))) {
            Some((start, end)) if end <= self.end => Ok(start),
            _ => Err(Error::InvalidFormat(format!(
                "{len} bytes at offset {position} lie past the end of the file"
            ))),
        }
    }

    /// Reads `len` bytes at `position` of this CZI.
    pub(super) fn read(&self, position: u64, len: u64) -> Result<Vec<u8>> {
        let start = self.absolute(position, len)?;
        Ok(self.file.read_vec_at(start, len)?)
    }

    /// The header of the segment at `position`, which must be `id`.
    fn segment(&self, position: u64, id: &str) -> Result<Segment> {
        let header = self.read(position, SEGMENT_HEADER)?;
        let found = segment_id(&header[..16]);
        if found != id {
            return Err(Error::InvalidFormat(format!(
                "expected a {id} segment at offset {position}, found {found:?}"
            )));
        }
        let allocated = le_i64(&header[16..24]);
        let used = le_i64(&header[24..32]);
        if allocated < 0 || used < 0 {
            return Err(Error::InvalidFormat(format!(
                "the {id} segment at offset {position} has a negative size"
            )));
        }
        Ok(Segment {
            position,
            allocated: allocated as u64,
            used: used as u64,
        })
    }
}

/// A segment's header.
#[derive(Debug, Clone, Copy)]
struct Segment {
    /// Position of the segment (its header) in the CZI.
    position: u64,
    allocated: u64,
    used: u64,
}

impl Segment {
    /// Position of the segment's data.
    fn data(&self) -> u64 {
        self.position + SEGMENT_HEADER
    }
}

/// The text of a segment id (up to the first NUL).
fn segment_id(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn le_i32(bytes: &[u8]) -> i32 {
    i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn le_i64(bytes: &[u8]) -> i64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[..8]);
    i64::from_le_bytes(b)
}

/// Text in a fixed-size ASCII field (up to the first NUL, trimmed).
fn fixed_text(bytes: &[u8]) -> String {
    segment_id(bytes).trim().to_string()
}

/// Whether the CZI starts with a `ZISRAWFILE` segment.
pub(super) fn is_czi(container: &Container) -> bool {
    container
        .read(0, SEGMENT_HEADER)
        .is_ok_and(|header| segment_id(&header[..16]) == "ZISRAWFILE")
}

/// What the file header says.
#[derive(Debug, Clone)]
pub(super) struct FileHeader {
    pub major: i32,
    pub minor: i32,
    /// Which part of a CZI split into several files this is (0: the main
    /// file).
    pub file_part: i32,
    /// Position of the subblock directory.
    pub directory: u64,
    /// Position of the metadata segment (0: none).
    pub metadata: u64,
    /// Position of the attachment directory (0: none).
    pub attachments: u64,
    /// The writer did not finish updating the file.
    pub update_pending: bool,
}

/// Reads the file header.
pub(super) fn file_header(container: &Container) -> Result<FileHeader> {
    let segment = container.segment(0, "ZISRAWFILE")?;
    let data = container.read(segment.data(), 80)?;
    let position = |at: usize, what: &str| -> Result<u64> {
        let value = le_i64(&data[at..at + 8]);
        u64::try_from(value)
            .map_err(|_| Error::InvalidFormat(format!("the {what} position is {value}")))
    };
    let header = FileHeader {
        major: le_i32(&data[0..4]),
        minor: le_i32(&data[4..8]),
        file_part: le_i32(&data[48..52]),
        directory: position(52, "subblock directory")?,
        metadata: position(60, "metadata")?,
        attachments: position(72, "attachment directory")?,
        update_pending: le_i32(&data[68..72]) != 0,
    };
    if header.directory == 0 {
        return Err(Error::InvalidFormat(
            "the file has no subblock directory".into(),
        ));
    }
    Ok(header)
}

/// The X or Y dimension of a subblock: where it starts and how far it
/// reaches in pixels of the full-resolution plane, and how many pixels it
/// stores (fewer for a downsampled pyramid subblock).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Span {
    pub start: i64,
    pub size: u32,
    pub stored: u32,
}

/// A subblock's directory entry.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Entry {
    pub pixel_type: i32,
    pub compression: i32,
    /// Position of the subblock segment.
    pub position: u64,
    pub file_part: i32,
    /// `None` when missing or empty.
    pub x: Option<Span>,
    pub y: Option<Span>,
    pub c: i32,
    pub z: i32,
    pub t: i32,
    pub s: i32,
    /// The mosaic tile index (tiles with higher indices lie on top).
    pub m: Option<i32>,
    /// The other dimensions (B, H, I, R, V and unknown ones): name, start.
    pub other: Vec<([u8; 4], i32)>,
}

/// A cursor over little-endian bytes.
struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(len)?;
        let bytes = self.data.get(self.at..end)?;
        self.at = end;
        Some(bytes)
    }

    fn i32(&mut self) -> Option<i32> {
        self.take(4).map(le_i32)
    }

    fn i64(&mut self) -> Option<i64> {
        self.take(8).map(le_i64)
    }
}

/// Why an entry could not be parsed: the data ended, or it is invalid.
enum EntryError {
    Truncated,
    Invalid(String),
}

/// Parses the directory entry at the cursor.
fn parse_entry(cursor: &mut Cursor) -> std::result::Result<Entry, EntryError> {
    use EntryError::{Invalid, Truncated};
    let fixed = cursor.take(ENTRY_BYTES).ok_or(Truncated)?;
    let mut head = Cursor { data: fixed, at: 0 };
    let schema = head.take(2).ok_or(Truncated)?;
    if schema != b"DV" {
        return Err(Invalid(format!(
            "a directory entry has the schema {:?}, not DV",
            String::from_utf8_lossy(schema)
        )));
    }
    let pixel_type = head.i32().ok_or(Truncated)?;
    let position = head.i64().ok_or(Truncated)?;
    let file_part = head.i32().ok_or(Truncated)?;
    let compression = head.i32().ok_or(Truncated)?;
    // The pyramid type (0: none, 1: single, 2: multi-subblock) does not
    // matter: sizes tell.
    head.take(6).ok_or(Truncated)?;
    let dimensions = head.i32().ok_or(Truncated)?;
    let position = u64::try_from(position)
        .map_err(|_| Invalid(format!("a subblock lies at offset {position}")))?;
    let dimensions = usize::try_from(dimensions)
        .ok()
        .filter(|&n| n <= MAX_DIMENSIONS)
        .ok_or_else(|| Invalid(format!("a directory entry has {dimensions} dimensions")))?;
    let mut entry = Entry {
        pixel_type,
        compression,
        position,
        file_part,
        x: None,
        y: None,
        c: 0,
        z: 0,
        t: 0,
        s: 0,
        m: None,
        other: Vec::new(),
    };
    for _ in 0..dimensions {
        let bytes = cursor.take(DIMENSION_BYTES).ok_or(Truncated)?;
        let mut name = [0u8; 4];
        name.copy_from_slice(&bytes[..4]);
        let start = le_i32(&bytes[4..8]);
        let size = le_i32(&bytes[8..12]);
        let stored = le_i32(&bytes[16..20]);
        let span = || {
            // A stored size of 0 means "as large as the logical size".
            let stored = if stored == 0 { size } else { stored };
            (size > 0 && stored > 0).then(|| Span {
                start: i64::from(start),
                size: size as u32,
                stored: stored as u32,
            })
        };
        match dimension_name(&name) {
            Some('X') => entry.x = span(),
            Some('Y') => entry.y = span(),
            Some('C') => entry.c = start,
            Some('Z') => entry.z = start,
            Some('T') => entry.t = start,
            Some('S') => entry.s = start,
            Some('M') => entry.m = Some(start),
            _ => entry.other.push((name, start)),
        }
    }
    Ok(entry)
}

/// The one-letter name of a dimension, if it is one.
fn dimension_name(name: &[u8; 4]) -> Option<char> {
    (name[1..].iter().all(|&b| b == 0) && name[0].is_ascii_alphabetic()).then_some(name[0] as char)
}

/// The printable name of a dimension.
pub(super) fn dimension_label(name: &[u8; 4]) -> String {
    let label = fixed_text(name);
    if label.is_empty() || !label.chars().all(|c| c.is_ascii_graphic()) {
        format!("{name:?}")
    } else {
        label
    }
}

/// The subblock directory segment: where its entries start and how many
/// bytes and entries it holds.
struct DirectoryInfo {
    entries_at: u64,
    bytes: u64,
    count: usize,
}

fn directory_info(container: &Container, header: &FileHeader) -> Result<DirectoryInfo> {
    let segment = container.segment(header.directory, "ZISRAWDIRECTORY")?;
    let head = container.read(segment.data(), 128)?;
    let count = le_i32(&head[0..4]);
    let count = usize::try_from(count)
        .ok()
        .filter(|&n| n <= MAX_ENTRIES)
        .ok_or_else(|| {
            Error::InvalidFormat(format!("the subblock directory lists {count} subblocks"))
        })?;
    let entries_at = segment.data() + 128;
    // The entries end where the segment's used part ends; old writers
    // leave the used size at 0, so fall back to the allocated size and
    // finally to the end of the file.
    let available = container.end.saturating_sub(container.base + entries_at);
    let declared = if segment.used >= 128 {
        segment.used - 128
    } else {
        segment.allocated.saturating_sub(128)
    };
    let bytes = if declared == 0 {
        available
    } else {
        declared.min(available)
    };
    let least = (count as u64) * ENTRY_BYTES as u64;
    if bytes < least {
        return Err(Error::InvalidFormat(format!(
            "the subblock directory lists {count} subblocks in {bytes} bytes"
        )));
    }
    // No entry is longer than this, so more bytes need not be read.
    let most = (count as u64) * (ENTRY_BYTES + MAX_DIMENSIONS * DIMENSION_BYTES) as u64;
    Ok(DirectoryInfo {
        entries_at,
        bytes: bytes.min(most).min(MAX_DIRECTORY_BYTES),
        count,
    })
}

/// Reads every entry of the subblock directory, of which there may be at
/// most `max_entries`.
pub(super) fn directory(
    container: &Container,
    header: &FileHeader,
    max_entries: usize,
) -> Result<Vec<Entry>> {
    let info = directory_info(container, header)?;
    if info.count > max_entries {
        return Err(Error::InvalidFormat(format!(
            "the subblock directory lists {} subblocks (at most {max_entries})",
            info.count
        )));
    }
    let data = container.read(info.entries_at, info.bytes)?;
    let mut cursor = Cursor { data: &data, at: 0 };
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(info.count)
        .map_err(|_| Error::OutOfMemory(info.count * std::mem::size_of::<Entry>()))?;
    for index in 0..info.count {
        match parse_entry(&mut cursor) {
            Ok(entry) => entries.push(entry),
            Err(EntryError::Truncated) => {
                return Err(Error::InvalidFormat(format!(
                    "the subblock directory ends after {index} of {} entries",
                    info.count
                )));
            }
            Err(EntryError::Invalid(message)) => {
                return Err(Error::InvalidFormat(format!(
                    "subblock directory entry {index}: {message}"
                )));
            }
        }
    }
    Ok(entries)
}

/// Calls `f` with the directory entries from the start until it returns
/// `false`, reading the directory in growing pieces (the first 64 KiB, then
/// more, up to [`MAX_SCAN_BYTES`]: a directory longer than that is not read
/// to its end). Returns whether every entry seen was accepted.
pub(super) fn scan_directory(
    container: &Container,
    header: &FileHeader,
    mut f: impl FnMut(&Entry) -> bool,
) -> Result<bool> {
    let info = directory_info(container, header)?;
    let limit = info.bytes.min(MAX_SCAN_BYTES);
    let mut length = limit.min(FIRST_SCAN_BYTES);
    let mut data = container.read(info.entries_at, length)?;
    let mut at = 0usize;
    let mut index = 0usize;
    while index < info.count {
        let mut cursor = Cursor { data: &data, at };
        match parse_entry(&mut cursor) {
            Ok(entry) => {
                at = cursor.at;
                index += 1;
                if !f(&entry) {
                    return Ok(false);
                }
            }
            Err(EntryError::Truncated) if length < limit => {
                length = length.saturating_mul(16).min(limit);
                data = container.read(info.entries_at, length)?;
            }
            // Past what is read of a very long directory.
            Err(EntryError::Truncated) if limit < info.bytes => break,
            Err(EntryError::Truncated) => {
                return Err(Error::InvalidFormat(format!(
                    "the subblock directory ends after {index} of {} entries",
                    info.count
                )));
            }
            Err(EntryError::Invalid(message)) => return Err(Error::InvalidFormat(message)),
        }
    }
    Ok(true)
}

/// Where a subblock's pixel data lies in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SubblockData {
    /// Position in the file (not in the container).
    pub offset: u64,
    pub len: u64,
}

/// Reads the header of the subblock at `position` and returns where its
/// data lies. Checks that the subblock repeats the pixel type and
/// compression of its directory entry.
pub(super) fn subblock_data(
    container: &Container,
    position: u64,
    expected_pixel_type: i32,
    expected_compression: i32,
) -> Result<SubblockData> {
    let segment = container.segment(position, "ZISRAWSUBBLOCK")?;
    let head = container.read(segment.data(), 16 + ENTRY_BYTES as u64)?;
    let metadata = le_i32(&head[0..4]);
    let attachment = le_i32(&head[4..8]);
    let data = le_i64(&head[8..16]);
    let entry_head = &head[16..];
    if &entry_head[..2] != b"DV" {
        return Err(Error::InvalidFormat(format!(
            "the subblock at offset {position} has no directory entry"
        )));
    }
    let pixel_type = le_i32(&entry_head[2..6]);
    let compression = le_i32(&entry_head[18..22]);
    let dimensions = le_i32(&entry_head[28..32]);
    if pixel_type != expected_pixel_type || compression != expected_compression {
        return Err(Error::InvalidFormat(format!(
            "the subblock at offset {position} says pixel type {pixel_type} and compression \
             {compression}, its directory entry {expected_pixel_type} and \
             {expected_compression}"
        )));
    }
    let (Ok(metadata), Ok(_), Ok(data), Some(dimensions)) = (
        u64::try_from(metadata),
        u64::try_from(attachment),
        u64::try_from(data),
        usize::try_from(dimensions)
            .ok()
            .filter(|&n| n <= MAX_DIMENSIONS),
    ) else {
        return Err(Error::InvalidFormat(format!(
            "the subblock at offset {position} has an invalid header"
        )));
    };
    // The header (sizes and directory entry) takes at least 256 bytes.
    let header = (16 + ENTRY_BYTES + dimensions * DIMENSION_BYTES).max(256) as u64;
    let offset = segment.data() + header + metadata;
    let absolute = container.absolute(offset, data).map_err(|_| {
        Error::InvalidFormat(format!(
            "the data of the subblock at offset {position} ({data} bytes) lies past the end \
             of the file"
        ))
    })?;
    Ok(SubblockData {
        offset: absolute,
        len: data,
    })
}

/// Reads the metadata XML (`None` when the file has none).
pub(super) fn metadata_xml(container: &Container, header: &FileHeader) -> Result<Option<String>> {
    if header.metadata == 0 {
        return Ok(None);
    }
    let segment = container.segment(header.metadata, "ZISRAWMETADATA")?;
    let head = container.read(segment.data(), 8)?;
    let size = le_i32(&head[0..4]);
    let size = u64::try_from(size)
        .ok()
        .filter(|&size| size <= MAX_XML_BYTES)
        .ok_or_else(|| Error::InvalidFormat(format!("the metadata XML has {size} bytes")))?;
    let bytes = container.read(segment.data() + SEGMENT_DATA_OFFSET, size)?;
    // Some writers pad the XML with NULs.
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    Ok(Some(String::from_utf8_lossy(&bytes[..end]).into_owned()))
}

/// An attachment: a named blob (an image, a table, an embedded CZI, …).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Attachment {
    /// "Label", "SlidePreview", "Thumbnail", "TimeStamps", …
    pub name: String,
    /// "CZI", "JPG", "PNG", "CZTIMS", "ZIP", …
    pub content_type: String,
    /// Position of its data in the file (not in the container).
    pub offset: u64,
    pub len: u64,
}

/// Reads the attachment directory (empty when the file has none).
pub(super) fn attachments(container: &Container, header: &FileHeader) -> Result<Vec<Attachment>> {
    if header.attachments == 0 {
        return Ok(Vec::new());
    }
    let segment = container.segment(header.attachments, "ZISRAWATTDIR")?;
    let head = container.read(segment.data(), 4)?;
    let count = le_i32(&head[0..4]);
    let count = usize::try_from(count)
        .ok()
        .filter(|&n| n <= MAX_ATTACHMENTS)
        .ok_or_else(|| {
            Error::InvalidFormat(format!(
                "the attachment directory lists {count} attachments"
            ))
        })?;
    let table = container.read(
        segment.data() + SEGMENT_DATA_OFFSET,
        (count * ATTACHMENT_ENTRY_BYTES) as u64,
    )?;
    let mut attachments = Vec::with_capacity(count);
    for entry in table.as_chunks::<ATTACHMENT_ENTRY_BYTES>().0 {
        if &entry[..2] != b"A1" {
            continue;
        }
        let Ok(position) = u64::try_from(le_i64(&entry[12..20])) else {
            continue;
        };
        let name = fixed_text(&entry[48..128]);
        let content_type = fixed_text(&entry[40..48]);
        // Attachments that cannot be located are left out: they are not
        // needed to show the slide.
        if let Ok(attachment) = attachment_data(container, position, name, content_type) {
            attachments.push(attachment);
        }
    }
    Ok(attachments)
}

/// Locates the data of the attachment segment at `position`.
fn attachment_data(
    container: &Container,
    position: u64,
    name: String,
    content_type: String,
) -> Result<Attachment> {
    let segment = container.segment(position, "ZISRAWATTACH")?;
    let head = container.read(segment.data(), 8)?;
    // The size is a 64-bit number in newer writers' headers and a 32-bit
    // one followed by spare bytes in older descriptions; they agree when
    // the spare bytes are 0.
    let wide = le_i64(&head[0..8]);
    let narrow = i64::from(le_i32(&head[0..4]));
    let room = container
        .end
        .saturating_sub(container.base + segment.data() + SEGMENT_DATA_OFFSET);
    let len = [wide, narrow]
        .into_iter()
        .filter_map(|size| u64::try_from(size).ok())
        .find(|&size| size <= room)
        .ok_or_else(|| {
            Error::InvalidFormat(format!(
                "the attachment {name:?} lies past the end of the file"
            ))
        })?;
    let offset = container.absolute(segment.data() + SEGMENT_DATA_OFFSET, len)?;
    Ok(Attachment {
        name,
        content_type,
        offset,
        len,
    })
}
