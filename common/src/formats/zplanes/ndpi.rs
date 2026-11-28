//! Hamamatsu NDPI: a little-endian TIFF whose offsets carry 32 more bits
//! after each directory, holding each pyramid level of each focal plane
//! as one strip that is one JPEG with restart markers.
//!
//! The layout, as OpenSlide reads it:
//!
//! - the header holds the first IFD's offset as 8 bytes (the classic
//!   4-byte offset and its high 32 bits);
//! - after an IFD's entries come the next IFD's offset as 8 bytes and
//!   then, for each entry, the high 32 bits of its value or offset; ASCII
//!   values are never stored in the entry;
//! - pyramid levels are the IFDs whose `NDPI_SOURCELENS` (65421) is
//!   positive (-1 marks the macro image); `NDPI_FOCAL_PLANE` (65424) says
//!   which focal plane they show: OpenSlide reads plane 0 only;
//! - `NDPI_MCU_STARTS` (65426, and its high 32 bits in 65432) records where
//!   each restart interval of the strip starts, relative to the strip;
//! - the JPEG frame header of a large level declares 0 or a wrong size:
//!   the TIFF size is used when it exceeds libjpeg's 65500 pixels; for a
//!   level without restart markers the JPEG's size wins over the TIFF's.

use super::restart::{
    FileRef, HintLoader, Hints, JPEG_MAX_DIMENSION, Layout, MAX_INTERVALS, TiledJpeg,
};
use super::{Grid, Lack, Stack, StackPlane};
use crate::ome_tiff::tiff::PositionalFile;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use tracing::warn;

const NDPI_FORMAT_FLAG: u16 = 65420;
const NDPI_SOURCELENS: u16 = 65421;
const NDPI_FOCAL_PLANE: u16 = 65424;
const NDPI_MCU_STARTS: u16 = 65426;
const NDPI_MCU_STARTS_HIGH: u16 = 65432;

const IMAGE_WIDTH: u16 = 256;
const IMAGE_LENGTH: u16 = 257;
const STRIP_OFFSETS: u16 = 273;
const STRIP_BYTE_COUNTS: u16 = 279;

/// The tags this module reads; the others are not kept.
const TAGS: [u16; 9] = [
    IMAGE_WIDTH,
    IMAGE_LENGTH,
    STRIP_OFFSETS,
    STRIP_BYTE_COUNTS,
    NDPI_FORMAT_FLAG,
    NDPI_SOURCELENS,
    NDPI_FOCAL_PLANE,
    NDPI_MCU_STARTS,
    NDPI_MCU_STARTS_HIGH,
];

/// Most IFDs followed (a deep stack has a few hundred).
const MAX_IFDS: usize = 4096;
/// Most entries in one IFD.
const MAX_ENTRIES: u64 = 1024;

/// Whether `head` (the first bytes of a file) is a little-endian classic
/// TIFF, as NDPI files are.
pub(super) fn is_ndpi_header(head: &[u8]) -> bool {
    head.starts_with(b"II*\0")
}

/// One directory entry, with its NDPI high bits.
#[derive(Debug, Clone, Copy)]
struct Entry {
    ty: u16,
    count: u64,
    /// The 4-byte value field.
    low: [u8; 4],
    /// Its high 32 bits from after the IFD.
    high: u32,
}

impl Entry {
    fn type_size(&self) -> Option<u64> {
        Some(match self.ty {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 | 16 | 17 | 18 => 8,
            _ => return None,
        })
    }

    /// Whether the value is stored in the entry (ASCII never is in NDPI).
    fn inline(&self) -> bool {
        self.ty != 2
            && self
                .type_size()
                .and_then(|size| size.checked_mul(self.count))
                .is_some_and(|len| len <= 4)
    }

    fn offset(&self) -> u64 {
        u64::from(u32::from_le_bytes(self.low)) | u64::from(self.high) << 32
    }
}

/// One IFD: its entries by tag.
#[derive(Debug, Default)]
struct Ifd {
    entries: BTreeMap<u16, Entry>,
}

/// A TIFF number.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Number {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
}

/// An open NDPI file.
struct Ndpi {
    file: Arc<PositionalFile>,
}

impl Ndpi {
    fn read(&self, offset: u64, len: u64) -> Result<Vec<u8>, String> {
        self.file
            .read_vec_at(offset, len)
            .map_err(|error| format!("cannot read {len} bytes at {offset}: {error}"))
    }

    /// The IFDs of the main chain.
    fn ifds(&self) -> Result<Vec<Ifd>, String> {
        let head = self.read(0, 12)?;
        if !is_ndpi_header(&head) {
            return Err("not a little-endian TIFF file".into());
        }
        let mut next = u64::from_le_bytes(head[4..12].try_into().map_err(|_| "header")?);
        let mut seen = HashSet::new();
        let mut ifds = Vec::new();
        while next != 0 {
            if ifds.len() >= MAX_IFDS {
                return Err(format!("more than {MAX_IFDS} IFDs"));
            }
            if !seen.insert(next) {
                return Err(format!("the IFD chain loops at {next}"));
            }
            let (ifd, after) = self.ifd(next)?;
            ifds.push(ifd);
            next = after;
        }
        Ok(ifds)
    }

    /// The IFD at `offset` and the offset of the next.
    fn ifd(&self, offset: u64) -> Result<(Ifd, u64), String> {
        let count = self.read(offset, 2)?;
        let count = u64::from(u16::from_le_bytes([count[0], count[1]]));
        if count == 0 || count > MAX_ENTRIES {
            return Err(format!("the IFD at {offset} has {count} entries"));
        }
        // Entries, the 8-byte next offset, then 4 high bytes per entry.
        let table = self.read(offset + 2, count * 12 + 8 + count * 4)?;
        let (entries, rest) = table.split_at(count as usize * 12);
        let (next, highs) = rest.split_at(8);
        let next = u64::from_le_bytes(next.try_into().map_err(|_| "IFD")?);
        let mut ifd = Ifd::default();
        for (raw, high) in entries
            .as_chunks::<12>()
            .0
            .iter()
            .zip(highs.as_chunks::<4>().0)
        {
            let tag = u16::from_le_bytes([raw[0], raw[1]]);
            let entry = Entry {
                ty: u16::from_le_bytes([raw[2], raw[3]]),
                count: u64::from(u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]])),
                low: [raw[8], raw[9], raw[10], raw[11]],
                high: u32::from_le_bytes([high[0], high[1], high[2], high[3]]),
            };
            if TAGS.contains(&tag) {
                ifd.entries.insert(tag, entry);
            }
        }
        Ok((ifd, next))
    }

    /// The bytes of `entry`'s value, at most `max` bytes.
    fn value_bytes(&self, entry: &Entry, max: u64) -> Result<Vec<u8>, String> {
        let size = entry.type_size().ok_or("an unknown TIFF field type")?;
        let len = size
            .checked_mul(entry.count)
            .filter(|&len| len <= max)
            .ok_or_else(|| format!("a TIFF value of {} items", entry.count))?;
        if entry.inline() {
            let mut bytes = entry.low.to_vec();
            bytes.truncate(len as usize);
            return Ok(bytes);
        }
        self.read(entry.offset(), len)
    }

    /// The first value of `tag` as a number, if the IFD has it.
    fn number(&self, ifd: &Ifd, tag: u16) -> Result<Option<Number>, String> {
        let Some(entry) = ifd.entries.get(&tag) else {
            return Ok(None);
        };
        if entry.count == 0 {
            return Ok(None);
        }
        // A single long whose high bits are set is a 64-bit value.
        if entry.count == 1 && entry.high != 0 && matches!(entry.ty, 4 | 9) {
            let value = entry.offset();
            return Ok(Some(if entry.ty == 4 {
                Number::Unsigned(value)
            } else {
                Number::Signed(value as i64)
            }));
        }
        let size = entry.type_size().ok_or("an unknown TIFF field type")?;
        let bytes = if entry.inline() {
            entry.low[..size.min(4) as usize].to_vec()
        } else {
            self.read(entry.offset(), size)?
        };
        let b = |n: usize| -> Result<&[u8], String> {
            bytes
                .get(..n)
                .ok_or_else(|| format!("tag {tag} is truncated"))
        };
        Ok(Some(match entry.ty {
            1 => Number::Unsigned(u64::from(b(1)?[0])),
            6 => Number::Signed(i64::from(b(1)?[0] as i8)),
            3 => Number::Unsigned(u64::from(u16::from_le_bytes(
                b(2)?.try_into().unwrap_or([0; 2]),
            ))),
            8 => Number::Signed(i64::from(i16::from_le_bytes(
                b(2)?.try_into().unwrap_or([0; 2]),
            ))),
            4 => Number::Unsigned(u64::from(u32::from_le_bytes(
                b(4)?.try_into().unwrap_or([0; 4]),
            ))),
            9 => Number::Signed(i64::from(i32::from_le_bytes(
                b(4)?.try_into().unwrap_or([0; 4]),
            ))),
            16 => Number::Unsigned(u64::from_le_bytes(b(8)?.try_into().unwrap_or([0; 8]))),
            17 => Number::Signed(i64::from_le_bytes(b(8)?.try_into().unwrap_or([0; 8]))),
            11 => Number::Float(f64::from(f32::from_le_bytes(
                b(4)?.try_into().unwrap_or([0; 4]),
            ))),
            12 => Number::Float(f64::from_le_bytes(b(8)?.try_into().unwrap_or([0; 8]))),
            5 | 10 => {
                let raw = b(8)?;
                let num = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                let den = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
                Number::Float(if entry.ty == 10 {
                    f64::from(num as i32) / f64::from(den as i32)
                } else {
                    f64::from(num) / f64::from(den)
                })
            }
            other => return Err(format!("tag {tag} of TIFF type {other}")),
        }))
    }

    /// The first value of an unsigned integer tag.
    fn uint(&self, ifd: &Ifd, tag: u16) -> Result<Option<u64>, String> {
        match self.number(ifd, tag)? {
            None => Ok(None),
            Some(Number::Unsigned(value)) => Ok(Some(value)),
            Some(Number::Signed(value)) if value >= 0 => Ok(Some(value as u64)),
            Some(other) => Err(format!("tag {tag} is {other:?}")),
        }
    }

    /// The first value of a signed integer tag.
    fn sint(&self, ifd: &Ifd, tag: u16) -> Result<Option<i64>, String> {
        match self.number(ifd, tag)? {
            None => Ok(None),
            Some(Number::Signed(value)) => Ok(Some(value)),
            Some(Number::Unsigned(value)) => i64::try_from(value)
                .map(Some)
                .map_err(|_| format!("tag {tag} is {value}")),
            Some(other) => Err(format!("tag {tag} is {other:?}")),
        }
    }

    /// The first value of a numeric tag as a float.
    fn float(&self, ifd: &Ifd, tag: u16) -> Result<Option<f64>, String> {
        Ok(self.number(ifd, tag)?.map(|number| match number {
            Number::Unsigned(value) => value as f64,
            Number::Signed(value) => value as f64,
            Number::Float(value) => value,
        }))
    }

    /// The values of a LONG array tag, if it has `count` of them.
    fn longs(&self, ifd: &Ifd, tag: u16, count: u64) -> Option<Vec<u32>> {
        let entry = ifd.entries.get(&tag)?;
        if entry.ty != 4 || entry.count != count || count > MAX_INTERVALS {
            return None;
        }
        let bytes = self.value_bytes(entry, 4 * count).ok()?;
        Some(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect(),
        )
    }
}

/// A pyramid level of one focal plane.
struct PlaneLevel {
    width: u32,
    height: u32,
    jpeg: TiledJpeg,
}

/// Reads the pyramid level in `ifd`, sized as OpenSlide sizes it.
fn level(ndpi: &Ndpi, ifd: &Ifd) -> Result<PlaneLevel, String> {
    let width = ndpi.uint(ifd, IMAGE_WIDTH)?.ok_or("no image width")?;
    let height = ndpi.uint(ifd, IMAGE_LENGTH)?.ok_or("no image length")?;
    let strips = ifd
        .entries
        .get(&STRIP_OFFSETS)
        .map_or(0, |entry| entry.count);
    if strips != 1 {
        return Err(format!("{strips} strips (NDPI levels have one)"));
    }
    let start = ndpi.uint(ifd, STRIP_OFFSETS)?.ok_or("no strip offset")?;
    let bytes = ndpi
        .uint(ifd, STRIP_BYTE_COUNTS)?
        .ok_or("no strip byte count")?;
    let end = start
        .checked_add(bytes)
        .filter(|&end| end <= ndpi.file.len())
        .ok_or_else(|| format!("a strip of {bytes} bytes at {start} past the end of the file"))?;
    let (width, height) = (
        u32::try_from(width).map_err(|_| format!("a width of {width}"))?,
        u32::try_from(height).map_err(|_| format!("a height of {height}"))?,
    );
    let file = FileRef::Shared(Arc::clone(&ndpi.file));
    let header = TiledJpeg::header_at(&file, start, end)?;
    // The JPEG's size when libjpeg can represent the TIFF's, as OpenSlide
    // takes it.
    let fits = width <= JPEG_MAX_DIMENSION && height <= JPEG_MAX_DIMENSION;
    let (jpeg_width, jpeg_height) = if fits {
        (header.width, header.height)
    } else {
        (width, height)
    };
    let layout = Layout::of(&header, jpeg_width, jpeg_height)?;
    let (width, height) = if (width, height) == (jpeg_width, jpeg_height) {
        (width, height)
    } else if header.restart_interval == 0 {
        // Without restart markers the JPEG's size wins (they disagree at
        // high downsamples).
        (jpeg_width, jpeg_height)
    } else {
        return Err(format!(
            "the TIFF says {width} × {height} pixels, the JPEG {jpeg_width} × {jpeg_height}"
        ));
    };
    let intervals = layout.intervals();
    let hints = (intervals > 1).then(|| {
        // Loaded when the level is first read: large levels have many.
        let low_entry = ifd.entries.get(&NDPI_MCU_STARTS).copied();
        let high_entry = ifd.entries.get(&NDPI_MCU_STARTS_HIGH).copied();
        let file = Arc::clone(&ndpi.file);
        Box::new(move || {
            let ndpi = Ndpi {
                file: Arc::clone(&file),
            };
            let mut tags = Ifd::default();
            tags.entries.insert(NDPI_MCU_STARTS, low_entry?);
            if let Some(high) = high_entry {
                tags.entries.insert(NDPI_MCU_STARTS_HIGH, high);
            }
            let low = ndpi.longs(&tags, NDPI_MCU_STARTS, intervals)?;
            let high = match high_entry {
                Some(_) => Some(ndpi.longs(&tags, NDPI_MCU_STARTS_HIGH, intervals)?),
                None => None,
            };
            Some(Hints::Table {
                base: start,
                low,
                high,
            })
        }) as HintLoader
    });
    let jpeg = TiledJpeg::new(file, start, end, header, layout, hints)?;
    Ok(PlaneLevel {
        width,
        height,
        jpeg,
    })
}

/// The focal planes of the NDPI file at `path`, or `None` when it has
/// fewer than `fewest`.
pub(super) fn stack(path: &Path, fewest: usize) -> Result<Option<Stack>, String> {
    let file = PositionalFile::open(path).map_err(|error| error.to_string())?;
    let ndpi = Ndpi {
        file: Arc::new(file),
    };
    let ifds = ndpi.ifds()?;
    if ifds
        .first()
        .is_none_or(|ifd| !ifd.entries.contains_key(&NDPI_FORMAT_FLAG))
    {
        return Err(format!("no NDPI tag {NDPI_FORMAT_FLAG}"));
    }
    // The pyramid IFDs of each focal plane, in file order.
    let mut planes: BTreeMap<i64, Vec<&Ifd>> = BTreeMap::new();
    for ifd in &ifds {
        let lens = ndpi.float(ifd, NDPI_SOURCELENS)?.unwrap_or(0.0);
        if lens > 0.0 {
            let z = ndpi.sint(ifd, NDPI_FOCAL_PLANE)?.unwrap_or(0);
            planes.entry(z).or_default().push(ifd);
        }
    }
    if planes.len() < fewest {
        return Ok(None);
    }
    if !planes.contains_key(&0) {
        return Err("no pyramid levels of focal plane 0".into());
    }
    let file_name = path.file_name().unwrap_or_default().to_string_lossy();
    let mut stack_planes = Vec::new();
    for (&z, ifds) in &planes {
        let mut levels = Vec::new();
        for ifd in ifds {
            match level(&ndpi, ifd) {
                Ok(level) => levels.push(level),
                // Plane 0 is OpenSlide's, which read it: a level eov
                // cannot use there leaves the geometry unknown.
                Err(error) if z == 0 => {
                    return Err(format!("a level of focal plane 0: {error}"));
                }
                Err(error) => warn!("{file_name}: a level of focal plane {z} is left out: {error}"),
            }
        }
        stack_planes.push((z, levels));
    }
    // Plane 0's levels, as OpenSlide reads them, are the native levels.
    let base: Vec<(u32, u32)> = stack_planes
        .iter()
        .find(|(z, _)| *z == 0)
        .map(|(_, levels)| levels.iter().map(|l| (l.width, l.height)).collect())
        .unwrap_or_default();
    let mut out = Vec::new();
    let mut openslide_plane = 0;
    for (z, levels) in stack_planes {
        if z == 0 {
            openslide_plane = out.len();
        }
        let mut natives: Vec<Option<Grid>> = base.iter().map(|_| None).collect();
        for PlaneLevel {
            width,
            height,
            jpeg,
        } in levels
        {
            match base.iter().position(|&size| size == (width, height)) {
                Some(n) if natives[n].is_none() => natives[n] = Some(Grid::single(jpeg)),
                Some(_) => warn!(
                    "{file_name}: focal plane {z} has two levels of {width} × {height}; the \
                     second is left out"
                ),
                None => warn!(
                    "{file_name}: focal plane {z} has a level of {width} × {height}, which \
                     focal plane 0 does not have; it is left out"
                ),
            }
        }
        out.push(StackPlane {
            z,
            natives,
            lacks_natives: Lack::Unexpected,
        });
    }
    Ok(Some(Stack {
        planes: out,
        openslide_plane,
        z_property: Some("z-offset"),
    }))
}
