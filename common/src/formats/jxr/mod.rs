//! JPEG XR decoder (ITU-T T.832 | ISO/IEC 29199-2), written from the
//! standard.
//!
//! It decodes what microscope files hold: grey images of 8 or 16 bits and
//! RGB images of 8 or 16 bits per component, in the tag-based file format
//! of the standard's Annex A. All of the coding is there: lossless and
//! lossy, spatial and frequency mode, soft and hard tiles, one, two or no
//! overlaps, 4:2:0, 4:2:2 and 4:4:4 chroma or none, quantization parameters
//! per image, tile and macroblock, missing bands, trimmed flexbits and
//! windowing. An alpha plane is parsed (or, where it is a codestream of its
//! own, left out) and not decoded.
//!
//! Refused, with an error that names them: other samples (1, 5 or 10 bits,
//! signed, 32 bits, floating point), other colours (CMYK, YUV, RGBE, several
//! channels), and overlapped images of HD Photo, which came before JPEG XR
//! and had other overlap filters.
//!
//! [`container`] finds the codestream in the file, [`header`] reads its
//! headers, [`tile`] reads the coefficients of macroblocks ([`vlc`] has the
//! code tables and [`bits`] the bits), [`image`] turns them into pixels with
//! the operators of [`transform`] and the overlap filters of [`lapped`].
//!
//! In two details of the coefficients the text of the standard and the
//! reference implementation (Microsoft's, which wrote nearly every file
//! there is) disagree; this decoder does as the latter, and the code says
//! where. It does not repeat the mistakes of that implementation's decoder
//! (with hard tiles, and with trimmed flexbits next to an alpha plane).
//!
//! The files come from anywhere. Coefficients may be any numbers (their
//! arithmetic wraps), every index into a table comes from a code table, a
//! counter or a checked number, and sizes are checked before anything is
//! allocated: besides the pixels, a decoder keeps some rows of macroblocks.
//! Every macroblock takes bits, so decoding ends when the data does.
//!
//! An image is decoded on the calling thread alone, also when it has tiles
//! that could be decoded side by side: callers decode many images at once,
//! and some hold the lock of what they load meanwhile
//! ([`TileManager`](crate::tile::TileManager)), so work handed to a thread
//! pool might wait for the thread that waits for it.

mod bits;
mod container;
mod header;
mod image;
mod lapped;
#[cfg(test)]
mod tests;
mod tile;
mod transform;
#[cfg(test)]
pub(crate) mod vectors;
mod vlc;

use self::bits::BitReader;
use self::header::{Headers, Output};

/// Most rows and columns of an image (which its rows of macroblocks, kept
/// while decoding, are in proportion to).
const MAX_SIDE: u32 = 1 << 16;

/// Why an image cannot be decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum JxrError {
    /// It uses what this decoder does not have.
    Unsupported(String),
    /// It is damaged.
    Invalid(String),
}

impl std::fmt::Display for JxrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(what) => write!(f, "JPEG XR: {what} are not supported"),
            Self::Invalid(what) => write!(f, "JPEG XR: {what}"),
        }
    }
}

/// What the headers of an image say about its pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct JxrInfo {
    pub width: u32,
    pub height: u32,
    /// 1 (grey) or 3 (red, green, blue).
    pub components: u16,
    /// 8 or 16.
    pub bits_per_sample: u16,
}

impl JxrInfo {
    fn new(headers: &Headers) -> Self {
        Self {
            width: headers.width,
            height: headers.height,
            components: match headers.output {
                Output::Gray => 1,
                Output::Rgb => 3,
            },
            bits_per_sample: headers.depth as u16,
        }
    }

    /// Bytes of the decoded pixels.
    fn bytes(&self) -> u64 {
        // At most 2^16 × 2^16 × 3 × 2.
        u64::from(self.width)
            * u64::from(self.height)
            * u64::from(self.components)
            * u64::from(self.bits_per_sample / 8)
    }
}

/// A decoded image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JxrImage {
    pub info: JxrInfo,
    /// Interleaved samples (grey, or red, green and blue) of 8 bits, or of
    /// 16 bits in little-endian order.
    pub pixels: Vec<u8>,
}

/// Reads the headers of the JPEG XR file `data`, or of its first bytes.
pub(crate) fn info(data: &[u8]) -> Result<JxrInfo, JxrError> {
    let (codestream, _) = container::codestream(data)?;
    let headers = header::read_headers(&mut BitReader::new(codestream))?;
    Ok(JxrInfo::new(&headers))
}

/// Decodes the JPEG XR file `data`, unless its pixels take more than
/// `max_bytes`.
pub(crate) fn decode(data: &[u8], max_bytes: u64) -> Result<JxrImage, JxrError> {
    let (codestream, complete) = container::codestream(data)?;
    let mut bits = BitReader::new(codestream);
    let headers = header::read_headers(&mut bits)?;
    let info = JxrInfo::new(&headers);
    let bytes = usize::try_from(info.bytes())
        .ok()
        .filter(|_| info.bytes() <= max_bytes)
        .ok_or_else(|| {
            JxrError::Invalid(format!(
                "an image of {} × {} pixels takes more than {max_bytes} bytes",
                info.width, info.height
            ))
        })?;
    let packets = header::read_packets(&mut bits, &headers, codestream, complete)?;
    Ok(JxrImage {
        info,
        pixels: image::decode(&headers, &packets, codestream, bytes)?,
    })
}
