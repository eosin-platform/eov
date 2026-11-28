//! The LIF container: a header block that holds the XML description of
//! every image, then memory blocks that hold the images' raw samples.
//!
//! Every block starts with the test value 0x70 (a little-endian 32-bit
//! integer) and a 32-bit length, followed by the marker byte 0x2A.
//!
//! - The header block continues with the number of UTF-16 code units of
//!   the XML and the XML itself (UTF-16LE).
//! - A memory block continues with the size of its data (32 bits in
//!   version 1 files, 64 bits from version 2 on), the marker 0x2A again,
//!   the number of UTF-16 code units of its ID, the ID (`MemBlock_86`, the
//!   `MemoryBlockID` an image's `Memory` element names) and the data.
//!
//! Nothing indexes the memory blocks: they are found by walking from one
//! to the next. The lengths after the test values are not needed (the
//! fields themselves say where each block ends) and are not checked.

use crate::ome_tiff::tiff::PositionalFile;
use crate::{Error, Result};
use std::collections::HashMap;

/// The value that starts every block.
const TEST_VALUE: u32 = 0x70;
/// The marker byte inside blocks.
const MARKER: u8 = 0x2A;
/// Bytes before the XML: test value, length, marker, length of the XML.
pub(super) const HEADER_PREFIX: u64 = 13;
/// Largest XML description read, in UTF-16 code units (files with
/// thousands of images have descriptions of tens of megabytes).
pub(super) const MAX_XML_UNITS: u64 = 64 << 20;
/// UTF-16 code units decoded at once while reading the XML.
const XML_CHUNK_UNITS: u64 = 1 << 19;
/// Longest memory block ID read, in UTF-16 code units.
const MAX_ID_UNITS: u32 = 1024;
/// Most memory blocks walked (a file has about two per image).
pub(super) const MAX_BLOCKS: usize = 1 << 18;

/// Whether `head`, the first bytes of a file, starts like a LIF file: the
/// test value, then the marker.
pub(super) fn starts_like_lif(head: &[u8]) -> bool {
    head.len() >= HEADER_PREFIX as usize
        && head[..4] == TEST_VALUE.to_le_bytes()
        && head[8] == MARKER
}

/// The XML description of a LIF file, and where its memory blocks start.
pub(super) struct Header {
    pub xml: String,
    pub blocks_start: u64,
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    let mut word = [0u8; 4];
    word.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(word)
}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    let mut word = [0u8; 8];
    word.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(word)
}

/// Reads the header block: checks its test value and marker, and decodes
/// the XML (unpaired surrogates become U+FFFD).
pub(super) fn read_header(file: &PositionalFile) -> Result<Header> {
    let mut head = [0u8; HEADER_PREFIX as usize];
    file.read_exact_at(&mut head, 0)
        .map_err(|_| Error::InvalidFormat("the file is too short to be a LIF file".into()))?;
    if !starts_like_lif(&head) {
        return Err(Error::InvalidFormat(
            "the file does not start with a LIF header block".into(),
        ));
    }
    let units = u64::from(read_u32(&head, 9));
    if units == 0 {
        return Err(Error::InvalidFormat(
            "the LIF header holds no description".into(),
        ));
    }
    if units > MAX_XML_UNITS {
        return Err(Error::InvalidFormat(format!(
            "the LIF description is {units} characters long (at most {MAX_XML_UNITS} are read)"
        )));
    }
    let end = HEADER_PREFIX + units * 2;
    if end > file.len() {
        return Err(Error::InvalidFormat(format!(
            "the LIF description ({units} characters) runs past the end of the file"
        )));
    }
    let mut xml = String::new();
    xml.try_reserve(units as usize)
        .map_err(|_| Error::OutOfMemory(units as usize))?;
    let mut pending_high: Option<u16> = None;
    let mut done = 0u64;
    while done < units {
        let count = (units - done).min(XML_CHUNK_UNITS);
        let bytes = file.read_vec_at(HEADER_PREFIX + done * 2, count * 2)?;
        let mut code_units: Vec<u16> = Vec::with_capacity(count as usize + 1);
        code_units.extend(pending_high.take());
        code_units.extend(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair)),
        );
        done += count;
        // A high surrogate at the end of a chunk pairs with the first unit
        // of the next one.
        if done < units
            && let Some(&last) = code_units.last()
            && (0xD800..0xDC00).contains(&last)
        {
            pending_high = code_units.pop();
        }
        xml.extend(
            char::decode_utf16(code_units).map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER)),
        );
    }
    Ok(Header {
        xml,
        blocks_start: end,
    })
}

/// Whether the memory blocks from `start` have 64-bit sizes (version 2 and
/// later), for files whose description gives no version: where the second
/// marker of the first block is says.
pub(super) fn probe_wide_sizes(file: &PositionalFile, start: u64) -> bool {
    let mut head = [0u8; 18];
    if file.read_exact_at(&mut head, start).is_err() {
        return true;
    }
    !(head[13] == MARKER && head[17] != MARKER)
}

/// The data of a memory block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MemoryBlock {
    /// File offset of the first byte of data.
    pub offset: u64,
    /// Bytes of data the file holds (fewer than `declared` when the file
    /// ends inside the block).
    pub size: u64,
    /// Bytes of data the block's header declares.
    pub declared: u64,
}

/// The memory blocks of a file, by ID.
pub(super) struct Blocks {
    pub by_id: HashMap<String, MemoryBlock>,
    /// Why the walk stopped before the end of the file, if it did.
    pub problem: Option<String>,
}

/// Walks the memory blocks from `start` to the end of the file. A damaged
/// block ends the walk; the blocks before it stay usable, and a block that
/// the end of the file cuts short is kept with the bytes that exist.
pub(super) fn scan_blocks(file: &PositionalFile, start: u64, wide_sizes: bool) -> Blocks {
    let size_bytes: usize = if wide_sizes { 8 } else { 4 };
    // Test value, length, marker, size, marker, length of the ID.
    let fixed = 4 + 4 + 1 + size_bytes + 1 + 4;
    let mut by_id = HashMap::new();
    let mut problem = None;
    let mut position = start;
    let len = file.len();
    let mut head = vec![0u8; fixed];
    let mut walked = 0usize;
    while position < len {
        if walked >= MAX_BLOCKS {
            problem = Some(format!("the file has more than {MAX_BLOCKS} memory blocks"));
            break;
        }
        walked += 1;
        if file.read_exact_at(&mut head, position).is_err() {
            problem = Some(format!(
                "the file ends inside the memory block header at offset {position}"
            ));
            break;
        }
        let size_at = 9;
        let second_marker = size_at + size_bytes;
        if read_u32(&head, 0) != TEST_VALUE || head[8] != MARKER || head[second_marker] != MARKER {
            problem = Some(format!("no memory block header at offset {position}"));
            break;
        }
        let declared = if wide_sizes {
            read_u64(&head, size_at)
        } else {
            u64::from(read_u32(&head, size_at))
        };
        let id_units = read_u32(&head, second_marker + 1);
        if id_units > MAX_ID_UNITS {
            problem = Some(format!(
                "the memory block at offset {position} has a {id_units}-character ID"
            ));
            break;
        }
        let id_at = position + fixed as u64;
        let id_bytes = match file.read_vec_at(id_at, u64::from(id_units) * 2) {
            Ok(bytes) => bytes,
            Err(_) => {
                problem = Some(format!(
                    "the file ends inside the memory block header at offset {position}"
                ));
                break;
            }
        };
        let id: String = char::decode_utf16(
            id_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair)),
        )
        .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect();
        let data = id_at + u64::from(id_units) * 2;
        let available = len.saturating_sub(data);
        let block = MemoryBlock {
            offset: data,
            size: declared.min(available),
            declared,
        };
        by_id.entry(id.clone()).or_insert(block);
        match data.checked_add(declared) {
            Some(end) if end <= len => position = end,
            _ => {
                problem = Some(format!(
                    "the file ends inside memory block {id:?} ({} of its {declared} bytes are in the file)",
                    block.size
                ));
                break;
            }
        }
    }
    Blocks { by_id, problem }
}
