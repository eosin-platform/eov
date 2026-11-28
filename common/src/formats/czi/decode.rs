//! Subblock pixels: pixel types, compressions, decompression, and
//! conversion to the samples eov reads.

use crate::channels::SampleType;
use crate::formats::jpeg::{self, JpegColour};
use crate::formats::jxr::{self, JxrInfo};
use tracing::debug;

/// Largest decoded subblock accepted when it is compressed (bytes). A
/// compressed subblock is decoded whole for every read that is not served
/// from the cache, so a larger one is refused when the file opens.
/// Uncompressed subblocks are read row by row and have no limit.
pub(super) const MAX_DECODED_BYTES: u64 = 128 << 20;

/// The pixel types eov decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum PixelType {
    Gray8,
    Gray16,
    /// Signed 32-bit integers.
    Gray32,
    Gray32Float,
    Gray64,
    Bgr24,
    Bgr48,
    Bgra32,
}

impl PixelType {
    pub(super) fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            0 => Self::Gray8,
            1 => Self::Gray16,
            2 => Self::Gray32Float,
            3 => Self::Bgr24,
            4 => Self::Bgr48,
            9 => Self::Bgra32,
            12 => Self::Gray32,
            13 => Self::Gray64,
            _ => return None,
        })
    }

    /// Its number in a directory entry.
    pub(super) fn code(self) -> i32 {
        match self {
            Self::Gray8 => 0,
            Self::Gray16 => 1,
            Self::Gray32Float => 2,
            Self::Bgr24 => 3,
            Self::Bgr48 => 4,
            Self::Bgra32 => 9,
            Self::Gray32 => 12,
            Self::Gray64 => 13,
        }
    }

    pub(super) fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Gray8 => 1,
            Self::Gray16 => 2,
            Self::Gray32 | Self::Gray32Float | Self::Bgra32 => 4,
            Self::Gray64 => 8,
            Self::Bgr24 => 3,
            Self::Bgr48 => 6,
        }
    }

    /// Colour (BGR or BGRA) rather than grey.
    pub(super) fn is_colour(self) -> bool {
        matches!(self, Self::Bgr24 | Self::Bgr48 | Self::Bgra32)
    }

    /// Components per pixel in the file.
    fn components(self) -> usize {
        match self {
            Self::Bgr24 | Self::Bgr48 => 3,
            Self::Bgra32 => 4,
            _ => 1,
        }
    }

    /// The type of each component.
    pub(super) fn sample_type(self) -> SampleType {
        match self {
            Self::Gray8 | Self::Bgr24 | Self::Bgra32 => SampleType::U8,
            Self::Gray16 | Self::Bgr48 => SampleType::U16,
            Self::Gray32 => SampleType::I32,
            Self::Gray32Float => SampleType::F32,
            Self::Gray64 => SampleType::F64,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Gray8 => "Gray8",
            Self::Gray16 => "Gray16",
            Self::Gray32 => "Gray32",
            Self::Gray32Float => "Gray32Float",
            Self::Gray64 => "Gray64",
            Self::Bgr24 => "Bgr24",
            Self::Bgr48 => "Bgr48",
            Self::Bgra32 => "Bgra32",
        }
    }
}

/// The name of pixel type `code`, for messages.
pub(super) fn pixel_type_name(code: i32) -> String {
    match PixelType::from_code(code) {
        Some(pixel) => pixel.name().to_string(),
        None => match code {
            8 => "Bgr96Float".to_string(),
            10 => "Gray64ComplexFloat".to_string(),
            11 => "Bgr192ComplexFloat".to_string(),
            other => format!("pixel type {other}"),
        },
    }
}

/// The compressions eov decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Compression {
    None,
    /// A JPEG file (8-bit grey or colour).
    Jpeg,
    /// TIFF-style LZW.
    Lzw,
    /// A JPEG XR file (8- or 16-bit grey or colour).
    JpegXr,
    /// A Zstandard stream.
    Zstd0,
    /// A small header (with the HiLo byte packing flag), then a Zstandard
    /// stream.
    Zstd1,
}

impl Compression {
    pub(super) fn from_code(code: i32) -> Option<Self> {
        Some(match code {
            0 => Self::None,
            1 => Self::Jpeg,
            2 => Self::Lzw,
            4 => Self::JpegXr,
            5 => Self::Zstd0,
            6 => Self::Zstd1,
            _ => return None,
        })
    }

    /// Its number in a directory entry.
    pub(super) fn code(self) -> i32 {
        match self {
            Self::None => 0,
            Self::Jpeg => 1,
            Self::Lzw => 2,
            Self::JpegXr => 4,
            Self::Zstd0 => 5,
            Self::Zstd1 => 6,
        }
    }
}

/// The name of compression `code`, for messages and properties.
pub(super) fn compression_name(code: i32) -> String {
    match code {
        0 => "uncompressed".to_string(),
        1 => "JPEG".to_string(),
        2 => "LZW".to_string(),
        3 => "lossless JPEG".to_string(),
        4 => "JPEG XR".to_string(),
        5 => "zstd".to_string(),
        6 => "zstd with header".to_string(),
        7 => "chunked compression".to_string(),
        100..=999 => format!("camera-specific compression {code}"),
        1000.. => format!("system-specific compression {code}"),
        other => format!("compression {other}"),
    }
}

/// A subblock's stored pixels, decompressed: `width × height` pixels in
/// the file's layout (little-endian components, colour in BGR order), or
/// RGB order when a JPEG or JPEG XR decoder produced them.
#[derive(Debug)]
pub(super) struct Stored {
    pub data: Vec<u8>,
    pub rgb_order: bool,
}

/// Decompresses the data of a subblock of `width × height` pixels.
pub(super) fn decompress(
    compression: Compression,
    pixel: PixelType,
    width: u32,
    height: u32,
    data: &[u8],
) -> Result<Stored, String> {
    let expected = expected_bytes(pixel, width, height)?;
    let mut rgb_order = false;
    let data = match compression {
        Compression::None => {
            if data.len() < expected {
                return Err(format!(
                    "uncompressed data is {} of {expected} bytes",
                    data.len()
                ));
            }
            data[..expected].to_vec()
        }
        Compression::Jpeg => {
            rgb_order = true;
            decode_jpeg(pixel, width, height, data)?
        }
        Compression::Lzw => {
            let mut out = allocate(expected)?;
            decode_lzw(data, &mut out)?;
            out
        }
        Compression::JpegXr => {
            rgb_order = true;
            decode_jpeg_xr(pixel, width, height, data)?
        }
        Compression::Zstd0 => {
            let mut out = allocate(expected)?;
            decode_zstd(data, &mut out)?;
            out
        }
        Compression::Zstd1 => {
            let (header, hilo) = zstd1_header(data)?;
            let mut out = allocate(expected)?;
            decode_zstd(&data[header..], &mut out)?;
            if hilo {
                if pixel.sample_type().bytes() != 2 {
                    return Err(format!("HiLo byte packing of {} pixels", pixel.name()));
                }
                out = unpack_hilo(&out);
            }
            out
        }
    };
    Ok(Stored { data, rgb_order })
}

/// Bytes of `width × height` pixels of `pixel` (`None` when the number
/// overflows).
pub(super) fn pixel_bytes(pixel: PixelType, width: u32, height: u32) -> Option<u64> {
    (u64::from(width) * u64::from(height)).checked_mul(pixel.bytes_per_pixel() as u64)
}

/// Bytes of `width × height` pixels of `pixel`, as a buffer length.
pub(super) fn expected_bytes(pixel: PixelType, width: u32, height: u32) -> Result<usize, String> {
    pixel_bytes(pixel, width, height)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| format!("a subblock of {width} × {height} pixels"))
}

fn allocate(len: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| format!("out of memory decoding {len} bytes"))?;
    out.resize(len, 0);
    Ok(out)
}

/// The length of a zstd1 header and whether it asks for HiLo unpacking.
///
/// The header's first byte is its length (itself included); chunks
/// follow, each a type byte and its payload. Chunk type 1 has one byte
/// whose lowest bit says the 16-bit samples are packed low bytes first,
/// high bytes after.
pub(super) fn zstd1_header(data: &[u8]) -> Result<(usize, bool), String> {
    let &length = data
        .first()
        .ok_or_else(|| "zstd data without its header".to_string())?;
    let length = usize::from(length);
    if length == 0 || length > data.len() {
        return Err(format!("a zstd header of {length} bytes"));
    }
    let mut hilo = false;
    let mut at = 1;
    while at < length {
        match data[at] {
            1 if at + 1 < length => {
                hilo = data[at + 1] & 1 == 1;
                at += 2;
            }
            chunk => return Err(format!("zstd header chunk type {chunk}")),
        }
    }
    Ok((length, hilo))
}

/// Interleaves HiLo-packed 16-bit samples (all low bytes, then all high
/// bytes) back into little-endian samples.
fn unpack_hilo(packed: &[u8]) -> Vec<u8> {
    let half = packed.len() / 2;
    let (low, high) = packed.split_at(half);
    let mut out = Vec::with_capacity(packed.len());
    for (&lo, &hi) in low.iter().zip(high) {
        out.push(lo);
        out.push(hi);
    }
    out
}

fn decode_zstd(input: &[u8], out: &mut [u8]) -> Result<(), String> {
    let mut decoder = zstd::stream::read::Decoder::with_buffer(input)
        .map_err(|error| format!("zstd: {error}"))?;
    std::io::Read::read_exact(&mut decoder, out).map_err(|error| format!("zstd: {error}"))
}

fn decode_lzw(input: &[u8], out: &mut [u8]) -> Result<(), String> {
    let mut decoder = weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
    let mut written = 0;
    let mut input = input;
    while written < out.len() {
        let result = decoder.decode_bytes(input, &mut out[written..]);
        written += result.consumed_out;
        input = &input[result.consumed_in..];
        match result.status {
            Ok(weezl::LzwStatus::Ok) if result.consumed_in + result.consumed_out > 0 => {}
            Ok(_) => break,
            Err(error) => return Err(format!("LZW: {error}")),
        }
    }
    if written < out.len() {
        return Err(format!(
            "LZW data ends after {written} of {} bytes",
            out.len()
        ));
    }
    Ok(())
}

fn decode_jpeg(pixel: PixelType, width: u32, height: u32, data: &[u8]) -> Result<Vec<u8>, String> {
    let components = match pixel {
        PixelType::Gray8 => 1,
        PixelType::Bgr24 => 3,
        other => return Err(format!("JPEG-compressed {} pixels", other.name())),
    };
    // Check the size before decoding: a JPEG may declare any size, and may
    // be padded to whole blocks, but not more.
    let (jpeg_width, jpeg_height) = jpeg::dimensions(data)?;
    if jpeg_width < width
        || jpeg_height < height
        || jpeg_width > width.saturating_add(64)
        || jpeg_height > height.saturating_add(64)
    {
        return Err(format!(
            "a JPEG of {jpeg_width} × {jpeg_height} pixels for a subblock of {width} × {height}"
        ));
    }
    let decoded = jpeg::decode(data, JpegColour::Auto)?;
    if usize::from(decoded.components) != components {
        return Err(format!(
            "a JPEG of {} components for {} pixels",
            decoded.components,
            pixel.name()
        ));
    }
    if decoded.width != jpeg_width || decoded.height != jpeg_height {
        return Err(format!(
            "the JPEG decoded as {} × {}, not {jpeg_width} × {jpeg_height}",
            decoded.width, decoded.height
        ));
    }
    if decoded.width == width && decoded.height == height {
        return Ok(decoded.pixels);
    }
    // Larger than the subblock (padded to whole blocks): crop.
    let row = width as usize * components;
    let stride = decoded.width as usize * components;
    let mut out = Vec::with_capacity(row * height as usize);
    for r in 0..height as usize {
        out.extend_from_slice(&decoded.pixels[r * stride..r * stride + row]);
    }
    Ok(out)
}

/// The components of a JPEG XR image of `pixel` pixels and their bits, if
/// CZI files have such.
fn jpeg_xr_format(pixel: PixelType) -> Option<(u16, u16)> {
    match pixel {
        PixelType::Gray8 => Some((1, 8)),
        PixelType::Gray16 => Some((1, 16)),
        PixelType::Bgr24 => Some((3, 8)),
        PixelType::Bgr48 => Some((3, 16)),
        _ => None,
    }
}

/// Whether eov decodes JPEG XR-compressed `pixel` pixels.
pub(super) fn jpeg_xr_decodes(pixel: PixelType) -> bool {
    jpeg_xr_format(pixel).is_some()
}

/// Checks that a JPEG XR image has the components of `pixel` pixels.
pub(super) fn check_jpeg_xr(pixel: PixelType, info: JxrInfo) -> Result<(), String> {
    if jpeg_xr_format(pixel) == Some((info.components, info.bits_per_sample)) {
        return Ok(());
    }
    Err(format!(
        "a JPEG XR image of {} components of {} bits for {} pixels",
        info.components,
        info.bits_per_sample,
        pixel.name()
    ))
}

/// How many rows or columns a JPEG XR image may have more or fewer than its
/// subblock says it stores.
const JPEG_XR_SLACK: u32 = 64;

/// Decodes a JPEG XR image. Colour is in RGB order: that of the components
/// of a JPEG XR image, whatever the order its pixel format has in memory.
///
/// Some old files (of ZEN 1) have images of another size than their
/// subblocks say. What the subblock says counts: the image is cropped or
/// padded with zeros at its right and bottom, as the documentation of
/// Zeiss's libCZI has it ("resolution protocol"). A size that has little to
/// do with the subblock's is damage, though.
fn decode_jpeg_xr(
    pixel: PixelType,
    width: u32,
    height: u32,
    data: &[u8],
) -> Result<Vec<u8>, String> {
    // Check the size before decoding: an image may declare any size.
    let info = jxr::info(data).map_err(|error| error.to_string())?;
    check_jpeg_xr(pixel, info)?;
    if info.width.abs_diff(width) > JPEG_XR_SLACK || info.height.abs_diff(height) > JPEG_XR_SLACK {
        return Err(format!(
            "a JPEG XR image of {} × {} pixels for a subblock of {width} × {height}",
            info.width, info.height
        ));
    }
    let bytes = expected_bytes(pixel, info.width, info.height)?;
    let image = jxr::decode(data, bytes as u64).map_err(|error| error.to_string())?;
    if (info.width, info.height) == (width, height) {
        return Ok(image.pixels);
    }
    debug!(
        "a JPEG XR image of {} × {} pixels in a CZI subblock of {width} × {height}",
        info.width, info.height
    );
    let mut out = allocate(expected_bytes(pixel, width, height)?)?;
    let bytes = pixel.bytes_per_pixel();
    let (from, to) = (info.width as usize * bytes, width as usize * bytes);
    let common = from.min(to);
    for (out, row) in out
        .chunks_exact_mut(to)
        .zip(image.pixels.chunks_exact(from))
    {
        out[..common].copy_from_slice(&row[..common]);
    }
    Ok(out)
}

/// What decoded pixels become: `samples` interleaved native-endian
/// samples of `sample_type` per pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Target {
    /// 1 (grey) or 3 (red, green, blue).
    pub samples: u16,
    pub sample_type: SampleType,
}

/// Converts `pixels` stored pixels of `pixel` to `target`. Grey becomes
/// three equal samples when the target is colour; components are widened
/// to the target's sample type (never narrowed, except 16-bit colour to
/// 8-bit RGB, of which the high bytes are kept, as OpenSlide does).
pub(super) fn convert(
    stored: &[u8],
    rgb_order: bool,
    pixel: PixelType,
    pixels: usize,
    target: Target,
) -> Result<Vec<u8>, String> {
    let bpp = pixel.bytes_per_pixel();
    let samples = usize::from(target.samples);
    let out_bytes = target.sample_type.bytes();
    let (Some(stored_len), Some(out_len)) = (
        pixels.checked_mul(bpp),
        pixels.checked_mul(samples * out_bytes),
    ) else {
        return Err(format!("{pixels} pixels"));
    };
    let stored = stored
        .get(..stored_len)
        .ok_or_else(|| format!("{} bytes for {pixels} pixels", stored.len()))?;
    let mut out = allocate(out_len)?;
    let source = pixel.sample_type();
    let components = pixel.components();
    // Where output sample `s` comes from in a pixel.
    let order: [usize; 3] = if !pixel.is_colour() {
        [0, 0, 0]
    } else if rgb_order {
        [0, 1, 2]
    } else {
        [2, 1, 0]
    };
    if samples == 1 && pixel.is_colour() {
        return Err(format!("{} pixels as one channel", pixel.name()));
    }

    // The common cases, without per-sample dispatch.
    match (pixel, samples, target.sample_type) {
        (PixelType::Gray8, 1, SampleType::U8) => {
            out.copy_from_slice(stored);
            return Ok(out);
        }
        (PixelType::Gray16, 1, SampleType::U16) => {
            for (o, s) in out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(stored.as_chunks::<2>().0)
            {
                *o = u16::from_le_bytes(*s).to_ne_bytes();
            }
            return Ok(out);
        }
        (PixelType::Bgr24 | PixelType::Bgra32, 3, SampleType::U8) => {
            for (o, s) in out
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(stored.chunks_exact(components))
            {
                *o = [s[order[0]], s[order[1]], s[order[2]]];
            }
            return Ok(out);
        }
        (PixelType::Bgr48, 3, SampleType::U8) => {
            for (o, s) in out
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(stored.as_chunks::<6>().0)
            {
                // The high byte of each little-endian component.
                *o = [
                    s[2 * order[0] + 1],
                    s[2 * order[1] + 1],
                    s[2 * order[2] + 1],
                ];
            }
            return Ok(out);
        }
        _ => {}
    }

    if !widens(source, target.sample_type) {
        return Err(format!(
            "{} pixels as {} samples",
            pixel.name(),
            target.sample_type.name()
        ));
    }
    let width = source.bytes();
    for (px, o) in stored
        .chunks_exact(components * width)
        .zip(out.chunks_exact_mut(samples * out_bytes))
    {
        for (&component, o) in order.iter().zip(o.chunks_exact_mut(out_bytes)) {
            let at = component * width;
            write_ne(o, target.sample_type, read_le(&px[at..at + width], source));
        }
    }
    Ok(out)
}

/// Whether every value of `from` is a value of `to`.
pub(super) fn widens(from: SampleType, to: SampleType) -> bool {
    use SampleType::*;
    from == to
        || matches!(
            (from, to),
            (U8, U16 | I32 | F32 | F64) | (U16, I32 | F32 | F64) | (I32 | F32, F64)
        )
}

/// The narrowest sample type that holds every value of `a` and `b`.
pub(super) fn widest(a: SampleType, b: SampleType) -> SampleType {
    if widens(a, b) {
        b
    } else if widens(b, a) {
        a
    } else {
        // I32 with F32: only F64 holds both.
        SampleType::F64
    }
}

fn read_le(bytes: &[u8], ty: SampleType) -> f64 {
    match ty {
        SampleType::U8 => f64::from(bytes[0]),
        SampleType::U16 => f64::from(u16::from_le_bytes([bytes[0], bytes[1]])),
        SampleType::I32 => f64::from(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        SampleType::F32 => f64::from(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        SampleType::F64 => {
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[..8]);
            f64::from_le_bytes(b)
        }
        // CZI has no such components.
        SampleType::I8 | SampleType::I16 | SampleType::U32 => 0.0,
    }
}

fn write_ne(out: &mut [u8], ty: SampleType, value: f64) {
    match ty {
        SampleType::U8 => out[0] = value as u8,
        SampleType::U16 => out.copy_from_slice(&(value as u16).to_ne_bytes()),
        SampleType::I32 => out.copy_from_slice(&(value as i32).to_ne_bytes()),
        SampleType::F32 => out.copy_from_slice(&(value as f32).to_ne_bytes()),
        SampleType::F64 => out.copy_from_slice(&value.to_ne_bytes()),
        SampleType::I8 => out[0] = (value as i8) as u8,
        SampleType::I16 => out.copy_from_slice(&(value as i16).to_ne_bytes()),
        SampleType::U32 => out.copy_from_slice(&(value as u32).to_ne_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(samples: u16, sample_type: SampleType) -> Target {
        Target {
            samples,
            sample_type,
        }
    }

    #[test]
    fn zstd1_headers_and_hilo_unpacking() {
        assert_eq!(zstd1_header(&[1, 0x28]).unwrap(), (1, false));
        assert_eq!(zstd1_header(&[3, 1, 1, 0x28]).unwrap(), (3, true));
        assert_eq!(zstd1_header(&[3, 1, 0, 0x28]).unwrap(), (3, false));
        assert!(zstd1_header(&[]).is_err());
        assert!(zstd1_header(&[0]).is_err());
        assert!(zstd1_header(&[9, 1]).is_err(), "longer than the data");
        assert!(zstd1_header(&[3, 2, 1]).is_err(), "unknown chunk");
        assert!(zstd1_header(&[2, 1]).is_err(), "chunk without payload");

        // Two 16-bit samples 0x0201 and 0x0403, HiLo-packed: 01 03 02 04.
        let packed = [0x01, 0x03, 0x02, 0x04];
        let mut data = vec![3, 1, 1];
        data.extend(zstd::bulk::compress(&packed, 3).unwrap());
        let stored = decompress(Compression::Zstd1, PixelType::Gray16, 2, 1, &data).unwrap();
        assert_eq!(stored.data, [0x01, 0x02, 0x03, 0x04]);
        // HiLo packing of 8-bit pixels makes no sense.
        let mut data = vec![3, 1, 1];
        data.extend(zstd::bulk::compress(&[1u8, 2], 3).unwrap());
        assert!(decompress(Compression::Zstd1, PixelType::Gray8, 2, 1, &data).is_err());
    }

    #[test]
    fn short_or_corrupt_data_is_an_error() {
        assert!(decompress(Compression::None, PixelType::Gray16, 4, 4, &[0; 31]).is_err());
        assert!(decompress(Compression::Zstd0, PixelType::Gray8, 4, 4, &[1, 2, 3]).is_err());
        let short = zstd::bulk::compress(&[7u8; 15], 3).unwrap();
        assert!(decompress(Compression::Zstd0, PixelType::Gray8, 4, 4, &short).is_err());
        assert!(decompress(Compression::Lzw, PixelType::Gray8, 4, 4, &[0xFF; 4]).is_err());
        assert!(decompress(Compression::Jpeg, PixelType::Gray8, 4, 4, b"nope").is_err());
        assert!(decompress(Compression::Jpeg, PixelType::Gray16, 4, 4, b"nope").is_err());
        // Extra bytes after uncompressed pixels are ignored.
        let stored = decompress(Compression::None, PixelType::Gray8, 2, 1, &[5, 6, 7]).unwrap();
        assert_eq!(stored.data, [5, 6]);
    }

    /// An image a little larger or smaller than its subblock is cropped or
    /// padded; a size that has nothing to do with it is damage.
    #[test]
    fn jpeg_xr_images_fit_their_subblocks() {
        use crate::formats::jxr::vectors::Vector;
        for (name, pixel) in [
            ("grey8_lossless_spatial", PixelType::Gray8),
            ("grey16_lossless", PixelType::Gray16),
            ("rgb8_lossless", PixelType::Bgr24),
            ("rgb16_lossless", PixelType::Bgr48),
        ] {
            let vector = Vector::named(name);
            let (file, input) = (vector.file(), vector.input());
            let decode = |w, h| decompress(Compression::JpegXr, pixel, w, h, &file);
            let (w, h) = (vector.width, vector.height);
            let exact = decode(w, h).unwrap();
            assert!(exact.data == input && exact.rgb_order, "{name}");
            let row = w as usize * pixel.bytes_per_pixel();
            for (dw, dh) in [(-3, 0), (0, -2), (-1, -1), (5, 0), (0, 64), (64, -4)] {
                let (w2, h2) = (w.strict_add_signed(dw), h.strict_add_signed(dh));
                let fitted = decode(w2, h2).unwrap().data;
                let row2 = w2 as usize * pixel.bytes_per_pixel();
                assert_eq!(fitted.len(), row2 * h2 as usize);
                for (y, fitted) in fitted.chunks_exact(row2).enumerate() {
                    let mut expected = vec![0; row2];
                    if let Some(row) = input.chunks_exact(row).nth(y) {
                        let common = row.len().min(row2);
                        expected[..common].copy_from_slice(&row[..common]);
                    }
                    assert!(fitted == expected, "{name} {w2} × {h2} row {y}");
                }
            }
            assert!(decode(w + 65, h).is_err());
            assert!(decode(w, h + 65).is_err());
            // Other pixels than the image has.
            let other = match pixel {
                PixelType::Gray8 => PixelType::Gray16,
                _ => PixelType::Gray8,
            };
            let error = decompress(Compression::JpegXr, other, w, h, &file).unwrap_err();
            assert!(error.contains(other.name()), "{error}");
        }
        for data in [&b"nope"[..], &[]] {
            let error = decompress(Compression::JpegXr, PixelType::Gray8, 4, 4, data);
            assert!(error.unwrap_err().contains("JPEG XR"));
        }
        // Colour is BGR in the file and RGB here; both become RGB.
        let vector = Vector::named("rgb16_lossless");
        let pixels = (vector.width * vector.height) as usize;
        let stored = decompress(
            Compression::JpegXr,
            PixelType::Bgr48,
            vector.width,
            vector.height,
            &vector.file(),
        )
        .unwrap();
        let wide = convert(
            &stored.data,
            stored.rgb_order,
            PixelType::Bgr48,
            pixels,
            target(3, SampleType::U16),
        )
        .unwrap();
        for (sample, expected) in wide
            .as_chunks::<2>()
            .0
            .iter()
            .zip(vector.input().as_chunks::<2>().0)
        {
            assert_eq!(u16::from_ne_bytes(*sample), u16::from_le_bytes(*expected));
        }
    }

    #[test]
    fn lzw_is_tiff_style() {
        let pixels: Vec<u8> = (0..64u8).map(|i| i / 3).collect();
        let packed = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
            .encode(&pixels)
            .unwrap();
        let stored = decompress(Compression::Lzw, PixelType::Gray8, 8, 8, &packed).unwrap();
        assert_eq!(stored.data, pixels);
    }

    #[test]
    fn pixels_convert_to_targets() {
        // BGR to RGB, 8 and 16 bits.
        let bgr = [1u8, 2, 3, 4, 5, 6];
        assert_eq!(
            convert(&bgr, false, PixelType::Bgr24, 2, target(3, SampleType::U8)).unwrap(),
            [3, 2, 1, 6, 5, 4]
        );
        assert_eq!(
            convert(&bgr, true, PixelType::Bgr24, 2, target(3, SampleType::U8)).unwrap(),
            bgr,
            "already RGB (JPEG)"
        );
        let bgra = [1u8, 2, 3, 0];
        assert_eq!(
            convert(
                &bgra,
                false,
                PixelType::Bgra32,
                1,
                target(3, SampleType::U8)
            )
            .unwrap(),
            [3, 2, 1]
        );
        let bgr48: Vec<u8> = [0x1000u16, 0x2000, 0xFF00]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            convert(
                &bgr48,
                false,
                PixelType::Bgr48,
                1,
                target(3, SampleType::U8)
            )
            .unwrap(),
            [0xFF, 0x20, 0x10]
        );
        let wide = convert(
            &bgr48,
            false,
            PixelType::Bgr48,
            1,
            target(3, SampleType::U16),
        )
        .unwrap();
        let values: Vec<u16> = wide
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b))
            .collect();
        assert_eq!(values, [0xFF00, 0x2000, 0x1000]);

        // Grey: same type, widened, replicated.
        let grey16: Vec<u8> = [7u16, 65535].iter().flat_map(|v| v.to_le_bytes()).collect();
        let same = convert(
            &grey16,
            false,
            PixelType::Gray16,
            2,
            target(1, SampleType::U16),
        )
        .unwrap();
        assert_eq!(u16::from_ne_bytes([same[2], same[3]]), 65535);
        let float = convert(
            &grey16,
            false,
            PixelType::Gray16,
            2,
            target(1, SampleType::F32),
        )
        .unwrap();
        assert_eq!(f32::from_ne_bytes(float[4..8].try_into().unwrap()), 65535.0);
        let grey8 = [9u8, 200];
        let wide = convert(
            &grey8,
            false,
            PixelType::Gray8,
            2,
            target(1, SampleType::U16),
        )
        .unwrap();
        assert_eq!(u16::from_ne_bytes([wide[2], wide[3]]), 200);
        let rgb = convert(
            &grey8,
            false,
            PixelType::Gray8,
            2,
            target(3, SampleType::U8),
        )
        .unwrap();
        assert_eq!(rgb, [9, 9, 9, 200, 200, 200]);
        let signed: Vec<u8> = (-5i32).to_le_bytes().to_vec();
        let as_f64 = convert(
            &signed,
            false,
            PixelType::Gray32,
            1,
            target(1, SampleType::F64),
        )
        .unwrap();
        assert_eq!(f64::from_ne_bytes(as_f64.try_into().unwrap()), -5.0);

        // Never narrowed; colour never becomes one channel.
        assert!(
            convert(
                &grey16,
                false,
                PixelType::Gray16,
                2,
                target(1, SampleType::U8)
            )
            .is_err()
        );
        assert!(
            convert(
                &[0; 8],
                false,
                PixelType::Gray64,
                1,
                target(1, SampleType::F32)
            )
            .is_err()
        );
        assert!(convert(&bgr, false, PixelType::Bgr24, 2, target(1, SampleType::U8)).is_err());
        assert!(convert(&bgr, false, PixelType::Bgr24, 3, target(3, SampleType::U8)).is_err());
    }

    #[test]
    fn widest_types() {
        use SampleType::*;
        assert_eq!(widest(U8, U16), U16);
        assert_eq!(widest(U16, F32), F32);
        assert_eq!(widest(I32, F32), F64);
        assert_eq!(widest(U8, U8), U8);
        assert_eq!(widest(F64, U8), F64);
    }
}
