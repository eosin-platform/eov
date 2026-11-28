//! JP2 files (T.800 Annex I): finds the codestream in the boxes, and what
//! they say about its colours.

use super::Result;
use super::codestream::{u16_at, u32_at};
use std::ops::Range;

/// The signature box every JP2 file starts with.
const SIGNATURE: [u8; 12] = [0, 0, 0, 12, b'j', b'P', b' ', b' ', 0x0D, 0x0A, 0x87, 0x0A];

/// SOC and SIZ: how a codestream starts.
#[cfg(test)]
const CODESTREAM: [u8; 4] = [0xFF, 0x4F, 0xFF, 0x51];

/// What the components of an image are, according to the JP2 file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Colour {
    /// A bare codestream, or a file that does not say.
    Unspecified,
    Srgb,
    Grey,
    /// sRGB as luma and chroma (YCbCr).
    Sycc,
    /// Described by an ICC profile.
    Icc,
    /// Another colour space of the standard (its EnumCS).
    Other(u32),
}

/// A codestream, and what its file says about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct File<'a> {
    pub codestream: &'a [u8],
    pub colour: Colour,
    /// The components that hold the three colours, when the file gives
    /// them.
    pub colour_components: Option<[u16; 3]>,
}

/// Whether `data` starts like a JPEG 2000 codestream or a JP2 file.
#[cfg(test)]
pub(super) fn is_jpeg_2000(data: &[u8]) -> bool {
    data.starts_with(&CODESTREAM) || data.starts_with(&SIGNATURE)
}

/// A box: its type, its content, and where the next one starts.
struct Found {
    kind: [u8; 4],
    content: Range<usize>,
    next: usize,
    /// The box ends past the data.
    cut: bool,
}

/// The box at `at`; `None` at the end of `data`.
fn read_box(data: &[u8], at: usize) -> Result<Option<Found>> {
    if at >= data.len() {
        return Ok(None);
    }
    let damaged = || "a damaged JP2 box".to_string();
    let length = u32_at(data, at).ok_or_else(damaged)?;
    let kind: [u8; 4] = data
        .get(at + 4..at + 8)
        .and_then(|kind| kind.try_into().ok())
        .ok_or_else(damaged)?;
    let (start, length) = match length {
        // To the end of the file.
        0 => (at + 8, (data.len() - at) as u64),
        1 => {
            let high = u32_at(data, at + 8).ok_or_else(damaged)?;
            let low = u32_at(data, at + 12).ok_or_else(damaged)?;
            (at + 16, u64::from(high) << 32 | u64::from(low))
        }
        length => (at + 8, u64::from(length)),
    };
    let end = (at as u64).saturating_add(length);
    if end < start as u64 {
        return Err(damaged());
    }
    let cut = end > data.len() as u64;
    let end = if cut { data.len() } else { end as usize };
    Ok(Some(Found {
        kind,
        content: start.min(end)..end,
        next: end,
        cut,
    }))
}

/// Finds the codestream of `data`: a JP2 file or a bare codestream.
pub(super) fn open(data: &[u8]) -> Result<File<'_>> {
    let mut file = File {
        codestream: data,
        colour: Colour::Unspecified,
        colour_components: None,
    };
    if !data.starts_with(&SIGNATURE) {
        return Ok(file);
    }
    let mut at = SIGNATURE.len();
    while let Some(found) = read_box(data, at)? {
        match &found.kind {
            b"jp2c" => {
                // A codestream that is cut short may still be decoded in
                // part.
                file.codestream = &data[found.content];
                return Ok(file);
            }
            _ if found.cut => return Err("a JP2 box ends past the data".to_string()),
            b"jp2h" => read_header(&data[found.content], &mut file)?,
            _ => {}
        }
        at = found.next;
    }
    Err("a JP2 file without a codestream".to_string())
}

/// Reads the JP2 header box (T.800 I.5.3).
fn read_header(data: &[u8], file: &mut File) -> Result<()> {
    let mut at = 0;
    while let Some(found) = read_box(data, at)? {
        if found.cut {
            return Err("a JP2 header box ends past its parent".to_string());
        }
        let content = &data[found.content];
        match &found.kind {
            b"ihdr" => {
                if let Some(compression) = content.get(11).filter(|&&c| c != 7) {
                    return Err(format!("JP2 compression {compression} is not supported"));
                }
            }
            b"pclr" | b"cmap" => return Err("palette images are not supported".to_string()),
            b"colr" if file.colour == Colour::Unspecified => {
                file.colour = match (content.first(), u32_at(content, 3)) {
                    (Some(1), Some(16)) => Colour::Srgb,
                    (Some(1), Some(17)) => Colour::Grey,
                    (Some(1), Some(18)) => Colour::Sycc,
                    (Some(1), Some(other)) => Colour::Other(other),
                    (Some(2 | 3), _) => Colour::Icc,
                    _ => Colour::Unspecified,
                };
            }
            b"cdef" => file.colour_components = channel_definitions(content),
            _ => {}
        }
        at = found.next;
    }
    Ok(())
}

/// The components that hold the first, second and third colour, according
/// to a channel definition box (T.800 I.5.3.6).
fn channel_definitions(content: &[u8]) -> Option<[u16; 3]> {
    let count = usize::from(u16_at(content, 0)?);
    let mut colours = [None; 3];
    for entry in 0..count {
        let at = 2 + 6 * entry;
        let component = u16_at(content, at)?;
        let kind = u16_at(content, at + 2)?;
        let association = usize::from(u16_at(content, at + 4)?);
        // Kind 0: a colour channel.
        if kind == 0 && (1..=3).contains(&association) {
            colours[association - 1] = Some(component);
        }
    }
    Some([colours[0]?, colours[1]?, colours[2]?])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boxed(kind: &[u8; 4], content: &[u8]) -> Vec<u8> {
        let mut out = ((content.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(content);
        out
    }

    fn jp2(boxes: &[Vec<u8>]) -> Vec<u8> {
        let mut out = SIGNATURE.to_vec();
        out.extend(boxed(b"ftyp", b"jp2 \0\0\0\0jp2 "));
        for content in boxes {
            out.extend_from_slice(content);
        }
        out
    }

    fn colr(space: u32) -> Vec<u8> {
        let mut content = vec![1, 0, 0];
        content.extend(space.to_be_bytes());
        boxed(b"colr", &content)
    }

    #[test]
    fn the_codestream_and_the_colours_are_found() {
        let stream = boxed(b"jp2c", b"codestream");
        for (space, colour) in [
            (16, Colour::Srgb),
            (17, Colour::Grey),
            (18, Colour::Sycc),
            (12, Colour::Other(12)),
        ] {
            let header = boxed(b"jp2h", &[colr(space), colr(17)].concat());
            let data = jp2(&[header, boxed(b"xml ", b"<a/>"), stream.clone()]);
            assert!(is_jpeg_2000(&data));
            let file = open(&data).unwrap();
            assert_eq!(file.codestream, b"codestream");
            assert_eq!(file.colour, colour);
            assert_eq!(file.colour_components, None);
        }
        // An ICC profile; channels in another order, with an alpha channel.
        let mut cdef = vec![0, 4];
        for [component, kind, association] in [[0u16, 0, 3], [1, 0, 2], [2, 0, 1], [3, 1, 0]] {
            for value in [component, kind, association] {
                cdef.extend(value.to_be_bytes());
            }
        }
        let header = boxed(
            b"jp2h",
            &[boxed(b"colr", &[2, 0, 0, 1, 2]), boxed(b"cdef", &cdef)].concat(),
        );
        let data = jp2(&[header, stream]);
        let file = open(&data).unwrap();
        assert_eq!(file.colour, Colour::Icc);
        assert_eq!(file.colour_components, Some([2, 1, 0]));
        // A bare codestream, and a codestream box to the end of the file or
        // cut short.
        assert_eq!(open(b"anything").unwrap().codestream, b"anything");
        let mut data = jp2(&[]);
        data.extend([0, 0, 0, 0]);
        data.extend(b"jp2cto the end");
        assert_eq!(open(&data).unwrap().codestream, b"to the end");
        let mut data = jp2(&[]);
        data.extend([0, 0, 1, 0]);
        data.extend(b"jp2ccut");
        assert_eq!(open(&data).unwrap().codestream, b"cut");
        let mut data = jp2(&[]);
        data.extend([0, 0, 0, 1]);
        data.extend(b"jp2c\0\0\0\0\0\0\0\x13abc and more");
        assert_eq!(open(&data).unwrap().codestream, b"abc");
    }

    #[test]
    fn damaged_files_are_errors() {
        let header = boxed(b"jp2h", &colr(16));
        let data = jp2(&[header, boxed(b"jp2c", b"x")]);
        assert!(open(&data).is_ok());
        for len in SIGNATURE.len()..data.len() - 1 {
            // Without the end there is no codestream, or an empty one.
            let cut = open(&data[..len]);
            assert!(
                cut.is_err() || cut.unwrap().codestream.is_empty(),
                "{len} bytes"
            );
        }
        let palette = jp2(&[boxed(b"jp2h", &boxed(b"pclr", &[0; 8]))]);
        assert!(open(&palette).unwrap_err().contains("palette"));
        let mut ihdr = [0u8; 14];
        ihdr[11] = 1;
        let other = jp2(&[boxed(b"jp2h", &boxed(b"ihdr", &ihdr))]);
        assert!(open(&other).unwrap_err().contains("compression 1"));
        // Lengths smaller than the box header, or huge.
        for length in [2u32, 7] {
            let mut bad = SIGNATURE.to_vec();
            bad.extend(length.to_be_bytes());
            bad.extend(b"ftyp");
            assert!(open(&bad).is_err());
        }
        let mut huge = SIGNATURE.to_vec();
        huge.extend([0, 0, 0, 1]);
        huge.extend(b"ftyp");
        huge.extend([0xFF; 8]);
        assert!(open(&huge).is_err());
    }
}
