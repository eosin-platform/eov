//! Where the frames of a DICOM instance's pixel data lie, and reading them.
//!
//! Native pixel data holds the frames one after another. Encapsulated
//! pixel data (PS3.5 A.4) is a sequence of fragments: the Basic Offset
//! Table (possibly empty), then the frames' fragments, usually one per
//! frame. The frames are found from the Extended Offset Table or the Basic
//! Offset Table when the file has one; otherwise the fragments are walked,
//! and several fragments per frame are told apart by the JPEG start of
//! image each frame begins with.

use super::part10::{MAX_FRAMES, PixelData, tags};
use crate::ome_tiff::tiff::PositionalFile;

/// Largest frame (compressed or not) read from a file.
const MAX_FRAME_BYTES: u64 = 512 << 20;

/// Most fragments walked to find the frames of a file without an offset
/// table.
const MAX_FRAGMENTS: usize = 1 << 24;

/// Where the frames of an instance are.
#[derive(Debug)]
pub(crate) enum FrameIndex {
    /// Frame `i` at `offset + i × frame_bytes`.
    Native {
        offset: u64,
        frame_bytes: u64,
        frames: u64,
    },
    /// Frame `i` is the fragments from `starts[i]` (an item header) up to
    /// the next frame, the last one up to `end` (its sequence delimiter) or
    /// to the delimiter found when reading.
    Encapsulated { starts: Vec<u64>, end: Option<u64> },
}

/// An item header: (is an item, length) at `pos`.
fn item_header(file: &PositionalFile, pos: u64) -> std::result::Result<(u32, u32), String> {
    let mut head = [0u8; 8];
    file.read_exact_at(&mut head, pos)
        .map_err(|error| format!("a fragment at byte {pos}: {error}"))?;
    let tag = (u32::from(u16::from_le_bytes([head[0], head[1]])) << 16)
        | u32::from(u16::from_le_bytes([head[2], head[3]]));
    Ok((
        tag,
        u32::from_le_bytes([head[4], head[5], head[6], head[7]]),
    ))
}

impl FrameIndex {
    /// The index of the pixel data `pixel_data` of `file`, which holds
    /// `frames` frames of `frame_bytes` (native: samples of one frame).
    pub(crate) fn build(
        file: &PositionalFile,
        pixel_data: &PixelData,
        frames: u64,
        frame_bytes: u64,
        extended_offsets: Option<&[u64]>,
    ) -> std::result::Result<Self, String> {
        match pixel_data.length {
            Some(length) => Self::native(pixel_data.offset, length, frames, frame_bytes),
            None => Self::encapsulated(file, pixel_data.offset, frames, extended_offsets),
        }
    }

    fn native(
        offset: u64,
        length: u64,
        frames: u64,
        frame_bytes: u64,
    ) -> std::result::Result<Self, String> {
        if frame_bytes == 0 {
            return Err("frames of 0 bytes".into());
        }
        // A file cut short lacks its last frames.
        Ok(Self::Native {
            offset,
            frame_bytes,
            frames: frames.min(length / frame_bytes),
        })
    }

    fn encapsulated(
        file: &PositionalFile,
        offset: u64,
        frames: u64,
        extended_offsets: Option<&[u64]>,
    ) -> std::result::Result<Self, String> {
        let (tag, bot_bytes) = item_header(file, offset)?;
        if tag != tags::ITEM {
            return Err(format!(
                "the pixel data begins with {} instead of its offset table",
                super::part10::tag_name(tag)
            ));
        }
        if bot_bytes as u64 > 4 * MAX_FRAMES || bot_bytes % 4 != 0 {
            return Err(format!("a basic offset table of {bot_bytes} bytes"));
        }
        let first = offset
            .checked_add(8 + u64::from(bot_bytes))
            .ok_or("the pixel data lies past the end of the file")?;
        if first > file.len() {
            return Err("the basic offset table runs past the end of the file".into());
        }
        if frames == 0 {
            return Ok(Self::Encapsulated {
                starts: Vec::new(),
                end: Some(first),
            });
        }

        // The frames' first fragments, relative to the first fragment.
        let relative: Option<Vec<u64>> = match extended_offsets {
            Some(offsets) if offsets.len() as u64 == frames => Some(offsets.to_vec()),
            _ if u64::from(bot_bytes) == 4 * frames => {
                let table = file
                    .read_vec_at(offset + 8, u64::from(bot_bytes))
                    .map_err(|error| format!("the basic offset table: {error}"))?;
                Some(
                    table
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| u64::from(u32::from_le_bytes(*b)))
                        .collect(),
                )
            }
            _ => None,
        };
        if let Some(relative) = relative {
            let starts: Vec<u64> = relative.iter().map(|o| first.saturating_add(*o)).collect();
            let increasing = starts.windows(2).all(|w| w[0] < w[1]);
            let inside = starts.last().is_some_and(|last| *last + 8 <= file.len());
            if increasing && inside {
                return Ok(Self::Encapsulated { starts, end: None });
            }
            // A damaged table: find the fragments themselves.
        }
        Self::walk(file, first, frames)
    }

    /// Finds the frames by walking the fragments from `first`.
    fn walk(file: &PositionalFile, first: u64, frames: u64) -> std::result::Result<Self, String> {
        let mut fragments: Vec<(u64, u32)> = Vec::new();
        let mut pos = first;
        let end = loop {
            if pos.saturating_add(8) > file.len() {
                // Cut short: the last fragment may be incomplete.
                break pos;
            }
            let (tag, length) = item_header(file, pos)?;
            match tag {
                tags::SEQUENCE_DELIMITATION => break pos,
                tags::ITEM => {}
                other => {
                    return Err(format!(
                        "{} among the fragments of the pixel data",
                        super::part10::tag_name(other)
                    ));
                }
            }
            if fragments.len() >= MAX_FRAGMENTS {
                return Err(format!("more than {MAX_FRAGMENTS} fragments"));
            }
            fragments.push((pos, length));
            pos = pos
                .checked_add(8 + u64::from(length))
                .ok_or("a fragment runs past the end of the file")?;
        };
        let starts = match fragments.len() as u64 {
            n if n == frames => fragments.iter().map(|(pos, _)| *pos).collect(),
            _ if frames == 1 => vec![first],
            n if n > frames => {
                // Several fragments per frame: a frame starts where a JPEG
                // does.
                let mut starts = Vec::new();
                let mut soi = [0u8; 2];
                for (pos, length) in &fragments {
                    if *length >= 2 {
                        file.read_exact_at(&mut soi, pos + 8)
                            .map_err(|error| format!("a fragment at byte {pos}: {error}"))?;
                        if soi == [0xFF, 0xD8] {
                            starts.push(*pos);
                        }
                    }
                }
                if starts.len() as u64 != frames {
                    return Err(format!(
                        "{} fragments for {frames} frames and no usable offset table",
                        fragments.len()
                    ));
                }
                starts
            }
            // Fewer fragments than frames: the last frames are missing.
            _ => fragments.iter().map(|(pos, _)| *pos).collect(),
        };
        Ok(Self::Encapsulated {
            starts,
            end: Some(end),
        })
    }

    /// Number of frames that can be read.
    pub(crate) fn frames(&self) -> u64 {
        match self {
            Self::Native { frames, .. } => *frames,
            Self::Encapsulated { starts, .. } => starts.len() as u64,
        }
    }

    /// The bytes of frame `index`; `None` when the file lacks it.
    pub(crate) fn read(
        &self,
        file: &PositionalFile,
        index: u64,
    ) -> std::result::Result<Option<Vec<u8>>, String> {
        match self {
            Self::Native {
                offset,
                frame_bytes,
                frames,
            } => {
                if index >= *frames {
                    return Ok(None);
                }
                if *frame_bytes > MAX_FRAME_BYTES {
                    return Err(format!("a frame of {frame_bytes} bytes"));
                }
                let start = offset
                    .checked_add(
                        index
                            .checked_mul(*frame_bytes)
                            .ok_or("the frame lies past the end of the file")?,
                    )
                    .ok_or("the frame lies past the end of the file")?;
                file.read_vec_at(start, *frame_bytes)
                    .map(Some)
                    .map_err(|error| error.to_string())
            }
            Self::Encapsulated { starts, end } => {
                let Ok(index) = usize::try_from(index) else {
                    return Ok(None);
                };
                let Some(&start) = starts.get(index) else {
                    return Ok(None);
                };
                match starts.get(index + 1).copied().or(*end) {
                    Some(stop) => Self::read_fragments(file, start, stop).map(Some),
                    None => Self::read_to_delimiter(file, start).map(Some),
                }
            }
        }
    }

    /// The fragments between `start` and `stop`, which are item boundaries.
    fn read_fragments(
        file: &PositionalFile,
        start: u64,
        stop: u64,
    ) -> std::result::Result<Vec<u8>, String> {
        let length = stop
            .checked_sub(start)
            .ok_or("a frame's end lies before its start")?;
        if length > MAX_FRAME_BYTES {
            return Err(format!("a frame of {length} bytes"));
        }
        if length < 8 {
            return Err("a frame has no fragments".into());
        }
        // Most frames are one fragment: one read holds its header and data.
        let mut raw = file
            .read_vec_at(start, length)
            .map_err(|error| error.to_string())?;
        let tag = |raw: &[u8]| {
            (u32::from(u16::from_le_bytes([raw[0], raw[1]])) << 16)
                | u32::from(u16::from_le_bytes([raw[2], raw[3]]))
        };
        let item_length =
            |raw: &[u8]| u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
        if raw.len() >= 8 && tag(&raw) == tags::ITEM && 8 + item_length(&raw) == raw.len() {
            raw.drain(..8);
            return Ok(raw);
        }
        let mut out = Vec::new();
        let mut rest = raw.as_slice();
        while !rest.is_empty() {
            if rest.len() < 8 || tag(rest) != tags::ITEM {
                return Err("a frame is not made of fragments".into());
            }
            let length = item_length(rest);
            let body = &rest[8..];
            let data = body
                .get(..length)
                .ok_or("a fragment runs past the end of its frame")?;
            out.extend_from_slice(data);
            rest = &body[length..];
        }
        Ok(out)
    }

    /// The fragments from `start` up to the sequence delimiter (or the end
    /// of the file).
    fn read_to_delimiter(
        file: &PositionalFile,
        start: u64,
    ) -> std::result::Result<Vec<u8>, String> {
        let mut out = Vec::new();
        let mut pos = start;
        while pos.saturating_add(8) <= file.len() {
            let (tag, length) = item_header(file, pos)?;
            match tag {
                tags::SEQUENCE_DELIMITATION => break,
                tags::ITEM => {}
                other => {
                    return Err(format!(
                        "{} among the fragments of a frame",
                        super::part10::tag_name(other)
                    ));
                }
            }
            if out.len() as u64 + u64::from(length) > MAX_FRAME_BYTES {
                return Err(format!("a frame of more than {MAX_FRAME_BYTES} bytes"));
            }
            let data = file
                .read_vec_at(pos + 8, u64::from(length))
                .map_err(|error| error.to_string())?;
            out.extend_from_slice(&data);
            pos += 8 + u64::from(length);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn item(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0xFE, 0xFF, 0x00, 0xE0];
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
        out
    }

    fn file(bytes: &[u8]) -> (tempfile::TempDir, PositionalFile) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pixels.bin");
        std::fs::File::create(&path)
            .unwrap()
            .write_all(bytes)
            .unwrap();
        let file = PositionalFile::open(&path).unwrap();
        (dir, file)
    }

    fn encapsulated(bot: &[u32], fragments: &[&[u8]]) -> Vec<u8> {
        let mut out = item(
            &bot.iter()
                .flat_map(|o| o.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        for fragment in fragments {
            out.extend(item(fragment));
        }
        out.extend_from_slice(&[0xFE, 0xFF, 0xDD, 0xE0, 0, 0, 0, 0]);
        out
    }

    const PIXELS: PixelData = PixelData {
        tag: tags::PIXEL_DATA,
        offset: 0,
        length: None,
    };

    #[test]
    fn native_frames_lie_one_after_another() {
        let (_dir, f) = file(&[1, 1, 2, 2, 3]);
        let pixels = PixelData {
            length: Some(5),
            ..PIXELS
        };
        let index = FrameIndex::build(&f, &pixels, 3, 2, None).unwrap();
        assert_eq!(index.frames(), 2, "the third frame is cut short");
        assert_eq!(index.read(&f, 1).unwrap(), Some(vec![2, 2]));
        assert_eq!(index.read(&f, 2).unwrap(), None);
        assert!(FrameIndex::build(&f, &pixels, 3, 0, None).is_err());
    }

    #[test]
    fn frames_are_found_with_and_without_offset_tables() {
        // A basic offset table: frame 1 has two fragments.
        let bytes = encapsulated(&[0, 8 + 3 + 8 + 2], &[b"abc", b"de", b"fgh"]);
        let (_dir, f) = file(&bytes);
        let index = FrameIndex::build(&f, &PIXELS, 2, 0, None).unwrap();
        assert_eq!(index.frames(), 2);
        assert_eq!(index.read(&f, 0).unwrap(), Some(b"abcde".to_vec()));
        assert_eq!(index.read(&f, 1).unwrap(), Some(b"fgh".to_vec()));
        assert_eq!(index.read(&f, 2).unwrap(), None);

        // No table, one fragment per frame: walked.
        let bytes = encapsulated(&[], &[b"one", b"two", b"three"]);
        let (_dir, f) = file(&bytes);
        let index = FrameIndex::build(&f, &PIXELS, 3, 0, None).unwrap();
        assert_eq!(index.read(&f, 2).unwrap(), Some(b"three".to_vec()));

        // No table, several fragments per frame: frames start with a JPEG.
        let jpeg = |tail: &[u8]| {
            let mut v = vec![0xFF, 0xD8, 0xFF, 0xE0];
            v.extend_from_slice(tail);
            v
        };
        let (a, b, c) = (jpeg(b"A"), jpeg(b"B"), jpeg(b"C"));
        let bytes = encapsulated(&[], &[&a, b"more", &b, &c]);
        let (_dir, f) = file(&bytes);
        let index = FrameIndex::build(&f, &PIXELS, 3, 0, None).unwrap();
        let mut first = a.clone();
        first.extend_from_slice(b"more");
        assert_eq!(index.read(&f, 0).unwrap(), Some(first));
        assert_eq!(index.read(&f, 2).unwrap(), Some(c));
        assert!(FrameIndex::build(&f, &PIXELS, 2, 0, None).is_err());

        // One frame: all fragments are its.
        let bytes = encapsulated(&[], &[b"ab", b"cd"]);
        let (_dir, f) = file(&bytes);
        let index = FrameIndex::build(&f, &PIXELS, 1, 0, None).unwrap();
        assert_eq!(index.read(&f, 0).unwrap(), Some(b"abcd".to_vec()));

        // An extended offset table (with the basic one empty).
        let bytes = encapsulated(&[], &[b"one", b"two"]);
        let (_dir, f) = file(&bytes);
        let index = FrameIndex::build(&f, &PIXELS, 2, 0, Some(&[0, 11])).unwrap();
        assert_eq!(index.read(&f, 0).unwrap(), Some(b"one".to_vec()));
        assert_eq!(index.read(&f, 1).unwrap(), Some(b"two".to_vec()));

        // A damaged table falls back to walking.
        let bytes = encapsulated(&[0, 1_000_000], &[b"one", b"two"]);
        let (_dir, f) = file(&bytes);
        let index = FrameIndex::build(&f, &PIXELS, 2, 0, None).unwrap();
        assert_eq!(index.read(&f, 1).unwrap(), Some(b"two".to_vec()));
    }

    #[test]
    fn damaged_pixel_data_is_refused_or_read_without_panics() {
        // Not a table.
        let (_dir, f) = file(b"not an item at all....");
        assert!(FrameIndex::build(&f, &PIXELS, 1, 0, None).is_err());
        // A fragment past the end: its frame cannot be read.
        let mut bytes = encapsulated(&[], &[b"one"]);
        let at = 8 + 4;
        bytes[at..at + 4].copy_from_slice(&1000u32.to_le_bytes());
        let (_dir, f) = file(&bytes);
        let index = FrameIndex::build(&f, &PIXELS, 2, 0, None).unwrap();
        assert!(index.read(&f, 0).is_err());
        assert_eq!(index.read(&f, 1).unwrap(), None);
        // Truncated after the first frame: the walk reads what is there.
        let bytes = encapsulated(&[], &[b"one", b"two"]);
        let (_dir, f) = file(&bytes[..8 + 8 + 3 + 4]);
        let index = FrameIndex::build(&f, &PIXELS, 2, 0, None).unwrap();
        assert_eq!(index.frames(), 1);
        assert_eq!(index.read(&f, 0).unwrap(), Some(b"one".to_vec()));
    }
}
