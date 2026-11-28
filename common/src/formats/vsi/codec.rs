//! Decoding ETS tiles: uncompressed, JPEG, JPEG 2000, PNG and BMP.
//!
//! Lossless JPEG has no decoder in eov; [`TileFormat::unsupported`] says so
//! when a slide is opened, so it never fails tile by tile.

use crate::channels::SampleType;
use crate::formats::jp2k::{self, Jp2kInfo};
use crate::formats::jpeg::{self, JpegColour};
use crate::formats::raster::decoded_tile;
use crate::ome_tiff::codec::DecodedChunk;

/// How the tiles of an ETS file are compressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Compression {
    Raw,
    Jpeg,
    Jpeg2000,
    LosslessJpeg,
    Png,
    Bmp,
    Other(u32),
}

impl Compression {
    pub(super) fn from_code(code: u32) -> Self {
        match code {
            0 => Self::Raw,
            2 => Self::Jpeg,
            3 => Self::Jpeg2000,
            5 => Self::LosslessJpeg,
            8 => Self::Png,
            9 => Self::Bmp,
            other => Self::Other(other),
        }
    }

    pub(super) fn name(self) -> String {
        match self {
            Self::Raw => "uncompressed".into(),
            Self::Jpeg => "JPEG".into(),
            Self::Jpeg2000 => "JPEG 2000".into(),
            Self::LosslessJpeg => "lossless JPEG".into(),
            Self::Png => "PNG".into(),
            Self::Bmp => "BMP".into(),
            Self::Other(code) => format!("compression {code}"),
        }
    }

    /// The compression the start of `data` shows, for those that have a
    /// signature.
    pub(super) fn sniff(data: &[u8]) -> Option<Self> {
        if data.starts_with(&[0xFF, 0x4F, 0xFF, 0x51])
            || data.starts_with(&[0, 0, 0, 0x0C, 0x6A, 0x50, 0x20, 0x20])
        {
            Some(Self::Jpeg2000)
        } else if data.starts_with(&[0xFF, 0xD8]) {
            // SOF3 (or its arithmetic-coded variants) marks lossless JPEG;
            // either way it is a JPEG stream.
            Some(if lossless_jpeg(data) {
                Self::LosslessJpeg
            } else {
                Self::Jpeg
            })
        } else if data.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
            Some(Self::Png)
        } else if data.starts_with(b"BM") {
            Some(Self::Bmp)
        } else {
            None
        }
    }
}

/// Whether the frame header of a JPEG stream is a lossless one.
fn lossless_jpeg(data: &[u8]) -> bool {
    let mut at = 2;
    while at + 4 <= data.len() {
        if data[at] != 0xFF {
            return false;
        }
        let marker = data[at + 1];
        if marker == 0xFF {
            at += 1;
            continue;
        }
        if matches!(marker, 0xC0..=0xCF) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            return matches!(marker, 0xC3 | 0xC7 | 0xCB | 0xCF);
        }
        let len = usize::from(u16::from_be_bytes([data[at + 2], data[at + 3]]));
        at += 2 + len;
    }
    false
}

/// The layout of the tiles of an ETS file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TileFormat {
    pub width: u32,
    pub height: u32,
    /// Samples per pixel.
    pub components: u16,
    pub sample_type: SampleType,
    pub compression: Compression,
}

impl TileFormat {
    /// Bytes of a decoded tile.
    pub(super) fn decoded_bytes(&self) -> usize {
        self.width as usize
            * self.height as usize
            * usize::from(self.components)
            * self.sample_type.bytes()
    }

    /// Whether a decoded image of `width` × `height` is close enough to the
    /// tile size to be decoded (a damaged header must not allocate more).
    fn fits(&self, width: u64, height: u64) -> bool {
        width <= u64::from(self.width) * 2 + 16 && height <= u64::from(self.height) * 2 + 16
    }

    /// Why tiles of this layout cannot be decoded, if they cannot.
    pub(super) fn unsupported(&self) -> Option<String> {
        let samples = self.sample_type.name();
        let components = self.components;
        match self.compression {
            Compression::Raw => None,
            Compression::Jpeg2000
                if self.sample_type.bytes() > 2 || self.sample_type.is_float() =>
            {
                Some(format!("JPEG 2000-compressed {samples} samples"))
            }
            Compression::Jpeg2000 if components > 4 => Some(format!(
                "JPEG 2000-compressed tiles with {components} samples per pixel"
            )),
            Compression::LosslessJpeg => Some(
                "lossless JPEG-compressed tiles (eov has no lossless JPEG decoder)".to_string(),
            ),
            Compression::Other(code) => Some(format!("tiles in compression {code}")),
            Compression::Jpeg if self.sample_type != SampleType::U8 => {
                Some(format!("JPEG-compressed {samples} samples"))
            }
            Compression::Jpeg if !matches!(components, 1 | 3) => Some(format!(
                "JPEG-compressed tiles with {components} samples per pixel"
            )),
            Compression::Png if self.sample_type.bytes() > 2 || self.sample_type.is_float() => {
                Some(format!("PNG-compressed {samples} samples"))
            }
            Compression::Png if components > 4 => Some(format!(
                "PNG-compressed tiles with {components} samples per pixel"
            )),
            Compression::Bmp
                if self.sample_type != SampleType::U8 || !matches!(components, 1 | 3) =>
            {
                Some(format!(
                    "BMP tiles of {components} {samples} samples per pixel"
                ))
            }
            _ => None,
        }
    }

    /// Checks that `data`, a whole tile, is what the compression says.
    pub(super) fn check(&self, data: &[u8]) -> std::result::Result<(), String> {
        let found = Compression::sniff(data);
        match self.compression {
            Compression::Raw => {
                if data.len() < self.decoded_bytes() {
                    return Err(format!(
                        "an uncompressed tile holds {} of its {} bytes",
                        data.len(),
                        self.decoded_bytes()
                    ));
                }
                Ok(())
            }
            // Some writers leave out the BMP file header.
            Compression::Bmp if found.is_none() && dib_header_size(data).is_some() => Ok(()),
            Compression::Jpeg2000 if found == Some(Compression::Jpeg2000) => {
                self.jpeg_2000_info(data).map(|_| ())
            }
            expected => match found {
                Some(found) if found == expected => Ok(()),
                Some(found) => Err(format!(
                    "tiles said to be {} hold {} data",
                    expected.name(),
                    found.name()
                )),
                None => Err(format!(
                    "tiles said to be {} do not look like it",
                    expected.name()
                )),
            },
        }
    }

    /// Decodes one tile into native-endian samples, `width` × `height`
    /// pixels (parts of the tile the data does not cover stay 0).
    pub(super) fn decode(&self, data: &[u8]) -> std::result::Result<DecodedChunk, String> {
        if let Some(why) = self.unsupported() {
            return Err(why);
        }
        let pixels = match self.compression {
            Compression::Raw => self.decode_raw(data)?,
            Compression::Jpeg => {
                // Refuse a frame much larger than the tile before the
                // decoder allocates it.
                let (width, height) = jpeg::dimensions(data)?;
                if !self.fits(u64::from(width), u64::from(height)) {
                    return Err(format!("a JPEG tile of {width} × {height} pixels"));
                }
                let decoded = jpeg::decode(data, JpegColour::Auto)?;
                if u16::from(decoded.components) != self.components {
                    return Err(format!(
                        "a JPEG tile has {} components, the image {}",
                        decoded.components, self.components
                    ));
                }
                self.fit(&decoded.pixels, decoded.width, decoded.height)
            }
            Compression::Jpeg2000 => self.decode_jpeg_2000(data)?,
            Compression::Png => self.decode_png(data)?,
            Compression::Bmp => self.decode_bmp(data)?,
            other => return Err(format!("{} tiles", other.name())),
        };
        Ok(decoded_tile(
            self.width,
            self.height,
            self.components,
            self.sample_type,
            pixels,
        ))
    }

    fn decode_raw(&self, data: &[u8]) -> std::result::Result<Vec<u8>, String> {
        let expected = self.decoded_bytes();
        let Some(samples) = data.get(..expected) else {
            return Err(format!(
                "an uncompressed tile holds {} of its {expected} bytes",
                data.len()
            ));
        };
        let mut out = samples.to_vec();
        to_native(&mut out, self.sample_type.bytes(), false);
        Ok(out)
    }

    /// Copies a decoded `width` × `height` image of this layout's samples
    /// into a tile-sized buffer.
    fn fit(&self, pixels: &[u8], width: u32, height: u32) -> Vec<u8> {
        let pixel = usize::from(self.components) * self.sample_type.bytes();
        let tile_row = self.width as usize * pixel;
        let source_row = width as usize * pixel;
        if tile_row == source_row && height == self.height && pixels.len() == self.decoded_bytes() {
            return pixels.to_vec();
        }
        let copy = tile_row.min(source_row);
        let mut out = vec![0u8; self.decoded_bytes()];
        if source_row == 0 {
            return out;
        }
        for (dst, src) in out
            .chunks_exact_mut(tile_row)
            .zip(pixels.chunks_exact(source_row))
        {
            dst[..copy].copy_from_slice(&src[..copy]);
        }
        out
    }

    /// The headers of a JPEG 2000 tile, when its samples fit this layout.
    fn jpeg_2000_info(&self, data: &[u8]) -> std::result::Result<Jp2kInfo, String> {
        let info = jp2k::info(data).map_err(|why| format!("JPEG 2000: {why}"))?;
        // Its samples take more memory than a decoded tile: it may not be
        // larger than one.
        if info.width > self.width || info.height > self.height {
            return Err(format!(
                "a JPEG 2000 tile of {} × {} pixels",
                info.width, info.height
            ));
        }
        if info.components.len() != usize::from(self.components) {
            return Err(format!(
                "a JPEG 2000 tile has {} components, the image {}",
                info.components.len(),
                self.components
            ));
        }
        let signed = matches!(self.sample_type, SampleType::I8 | SampleType::I16);
        let bits = 8 * self.sample_type.bytes();
        for component in &info.components {
            if usize::from(component.precision) > bits || component.signed != signed {
                return Err(format!(
                    "a JPEG 2000 tile has {}{}-bit samples, the image {}",
                    if component.signed { "signed " } else { "" },
                    component.precision,
                    self.sample_type.name()
                ));
            }
        }
        Ok(info)
    }

    fn decode_jpeg_2000(&self, data: &[u8]) -> std::result::Result<Vec<u8>, String> {
        let info = self.jpeg_2000_info(data)?;
        let image =
            jp2k::decode(data, info.samples()).map_err(|why| format!("JPEG 2000: {why}"))?;
        if !image.complete {
            return Err("JPEG 2000: the tile's data is cut short".to_string());
        }
        let components = usize::from(self.components);
        let bytes = self.sample_type.bytes();
        let damaged = |why: String| format!("JPEG 2000: {why}");
        let colour = bytes == 1 && components == 3;
        if colour
            && image
                .components
                .iter()
                .all(|c| c.precision == 8 && !c.signed)
        {
            let pixels = image.to_rgb8().map_err(damaged)?;
            return Ok(self.fit(&pixels, image.width, image.height));
        }
        let pixel_count = image.width as usize * image.height as usize;
        let mut pixels = vec![0u8; pixel_count * components * bytes];
        for component in 0..components {
            let samples = image.upsampled(component).map_err(damaged)?;
            let out = pixels.chunks_exact_mut(components * bytes);
            for (pixel, &sample) in out.zip(samples.iter()) {
                // The sample fits the type: it is the low bytes of its
                // two's complement.
                let at = component * bytes;
                if bytes == 1 {
                    pixel[at] = sample as u8;
                } else {
                    pixel[at..at + 2].copy_from_slice(&(sample as u16).to_ne_bytes());
                }
            }
        }
        Ok(self.fit(&pixels, image.width, image.height))
    }

    fn decode_png(&self, data: &[u8]) -> std::result::Result<Vec<u8>, String> {
        let limits = png::Limits {
            bytes: (self.decoded_bytes() * 2).max(1 << 20),
        };
        let mut decoder = png::Decoder::new_with_limits(std::io::Cursor::new(data), limits);
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader = decoder
            .read_info()
            .map_err(|error| format!("PNG: {error}"))?;
        let size = reader
            .output_buffer_size()
            .filter(|&size| size <= self.decoded_bytes() * 4 + (1 << 20))
            .ok_or_else(|| "PNG: the image is larger than a tile".to_string())?;
        let mut buffer = vec![0u8; size];
        let info = reader
            .next_frame(&mut buffer)
            .map_err(|error| format!("PNG: {error}"))?;
        let (channels, alpha) = match info.color_type {
            png::ColorType::Grayscale => (1usize, false),
            png::ColorType::GrayscaleAlpha => (2, true),
            png::ColorType::Rgb => (3, false),
            png::ColorType::Rgba => (4, true),
            png::ColorType::Indexed => return Err("PNG: an indexed tile".to_string()),
        };
        let depth = match info.bit_depth {
            png::BitDepth::Eight => 1usize,
            png::BitDepth::Sixteen => 2,
            other => return Err(format!("PNG: {other:?} samples")),
        };
        if depth != self.sample_type.bytes() {
            return Err(format!(
                "PNG: {}-bit samples in a {} image",
                depth * 8,
                self.sample_type.name()
            ));
        }
        let colour = channels - usize::from(alpha);
        if colour != usize::from(self.components) {
            return Err(format!(
                "PNG: {colour} samples per pixel, the image {}",
                self.components
            ));
        }
        let used = info.line_size * info.height as usize;
        let mut pixels = buffer
            .get(..used)
            .ok_or_else(|| "PNG: short output".to_string())?
            .to_vec();
        if alpha {
            let stride = channels * depth;
            let keep = colour * depth;
            pixels = pixels
                .chunks_exact(stride)
                .flat_map(|px| px[..keep].iter().copied())
                .collect();
        }
        to_native(&mut pixels, depth, true);
        Ok(self.fit(&pixels, info.width, info.height))
    }

    fn decode_bmp(&self, data: &[u8]) -> std::result::Result<Vec<u8>, String> {
        let (dib, pixels_at) = if data.starts_with(b"BM") {
            let offset = read_u32(data, 10).ok_or("BMP: truncated file header")?;
            (14usize, Some(offset as usize))
        } else {
            (0, None)
        };
        let header =
            dib_header_size(&data[dib.min(data.len())..]).ok_or("BMP: no bitmap header")? as usize;
        let width = read_u32(data, dib + 4).ok_or("BMP: truncated")? as i32;
        let height = read_u32(data, dib + 8).ok_or("BMP: truncated")? as i32;
        let bits = read_u16(data, dib + 14).ok_or("BMP: truncated")?;
        let compression = read_u32(data, dib + 16).ok_or("BMP: truncated")?;
        let colours_used = read_u32(data, dib + 32).ok_or("BMP: truncated")?;
        if compression != 0 {
            return Err(format!("BMP: compression {compression}"));
        }
        if width <= 0 || height == 0 || !self.fits(width as u64, u64::from(height.unsigned_abs())) {
            return Err(format!("BMP: {width} × {height} pixels"));
        }
        let (width, rows) = (width as usize, height.unsigned_abs() as usize);
        let palette_at = dib + header;
        let palette: Vec<[u8; 3]> = if bits == 8 {
            let entries = match colours_used {
                0 => 256,
                n => (n as usize).min(256),
            };
            let bytes = data
                .get(palette_at..palette_at + entries * 4)
                .ok_or("BMP: truncated palette")?;
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|e| [e[2], e[1], e[0]])
                .collect()
        } else {
            Vec::new()
        };
        let start = pixels_at.unwrap_or(palette_at + palette.len() * 4);
        let bytes_per_pixel = match bits {
            8 => 1,
            24 => 3,
            32 => 4,
            other => return Err(format!("BMP: {other}-bit pixels")),
        };
        let row_bytes = (width * bytes_per_pixel).div_ceil(4) * 4;
        let body_bytes = row_bytes.checked_mul(rows).ok_or("BMP: too large")?;
        let body = data
            .get(start..)
            .filter(|body| body.len() >= body_bytes)
            .ok_or("BMP: truncated pixels")?;
        let components = usize::from(self.components);
        let mut out = vec![0u8; width * rows * components];
        for y in 0..rows {
            let source = if height > 0 { rows - 1 - y } else { y };
            let row = &body[source * row_bytes..source * row_bytes + width * bytes_per_pixel];
            for x in 0..width {
                let rgb = match bits {
                    8 => {
                        let index = row[x];
                        palette
                            .get(usize::from(index))
                            .copied()
                            .unwrap_or([index; 3])
                    }
                    _ => {
                        let px = &row[x * bytes_per_pixel..];
                        [px[2], px[1], px[0]]
                    }
                };
                let at = (y * width + x) * components;
                if components == 1 {
                    out[at] = luminance(rgb);
                } else {
                    out[at..at + 3].copy_from_slice(&rgb);
                }
            }
        }
        Ok(self.fit(&out, width as u32, rows as u32))
    }
}

/// Size of a BMP information header at the start of `data`, if it is one.
fn dib_header_size(data: &[u8]) -> Option<u32> {
    read_u32(data, 0).filter(|size| matches!(size, 40 | 52 | 56 | 108 | 124))
}

fn read_u32(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn read_u16(data: &[u8], at: usize) -> Option<u16> {
    let bytes = data.get(at..at.checked_add(2)?)?;
    Some(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn luminance([r, g, b]: [u8; 3]) -> u8 {
    ((u32::from(r) * 299 + u32::from(g) * 587 + u32::from(b) * 114 + 500) / 1000) as u8
}

/// Converts samples of `bytes` bytes from little-endian (or big-endian
/// when `big`) to native order.
fn to_native(data: &mut [u8], bytes: usize, big: bool) {
    let swap = big == cfg!(target_endian = "little");
    if bytes > 1 && swap {
        for sample in data.chunks_exact_mut(bytes) {
            sample.reverse();
        }
    }
}

#[cfg(test)]
pub(super) mod encode {
    //! Tile encoders for tests.

    pub fn jpeg(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 95)
            .encode(rgb, width, height, image::ExtendedColorType::Rgb8)
            .unwrap();
        out
    }

    /// A 16-bit greyscale PNG (`values` native-endian).
    pub fn png16(width: u32, height: u32, values: &[u16]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::Sixteen);
        let mut writer = encoder.write_header().unwrap();
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_be_bytes()).collect();
        writer.write_image_data(&bytes).unwrap();
        writer.finish().unwrap();
        out
    }

    /// A lossless JPEG 2000 image of interleaved samples of `precision` bits.
    pub fn jpeg_2000(
        width: u32,
        height: u32,
        components: usize,
        (precision, signed): (u8, bool),
        samples: &[i32],
    ) -> Vec<u8> {
        use crate::formats::jp2k::encode::{Options, Source, encode};
        let sources: Vec<Source> = (0..components)
            .map(|c| Source {
                xrsiz: 1,
                yrsiz: 1,
                precision,
                signed,
                samples: samples
                    .iter()
                    .skip(c)
                    .step_by(components)
                    .copied()
                    .collect(),
            })
            .collect();
        let options = Options {
            component_transform: components == 3,
            ..Options::default()
        };
        encode(width, height, &sources, &options)
    }

    /// A bottom-up 24-bit BMP with its file header.
    pub fn bmp24(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
        let row = (width as usize * 3).div_ceil(4) * 4;
        let mut out = Vec::new();
        out.extend_from_slice(b"BM");
        out.extend_from_slice(&((54 + row * height as usize) as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&54u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&(width as i32).to_le_bytes());
        out.extend_from_slice(&(height as i32).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(&[0u8; 24]);
        for y in (0..height as usize).rev() {
            let mut line = vec![0u8; row];
            for x in 0..width as usize {
                let px = &rgb[(y * width as usize + x) * 3..];
                line[x * 3..x * 3 + 3].copy_from_slice(&[px[2], px[1], px[0]]);
            }
            out.extend_from_slice(&line);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn format(compression: Compression, components: u16, sample_type: SampleType) -> TileFormat {
        TileFormat {
            width: 8,
            height: 4,
            components,
            sample_type,
            compression,
        }
    }

    fn gradient() -> Vec<u8> {
        (0..8 * 4)
            .flat_map(|i| [(i * 8) as u8, 100, (255 - i * 8) as u8])
            .collect()
    }

    #[test]
    fn raw_jpeg_png_and_bmp_tiles_decode() {
        let rgb = gradient();
        let raw = format(Compression::Raw, 3, SampleType::U8);
        assert_eq!(raw.decode(&rgb).unwrap().data, rgb);
        assert!(raw.decode(&rgb[..10]).is_err());

        let jpeg = format(Compression::Jpeg, 3, SampleType::U8);
        let data = encode::jpeg(8, 4, &rgb);
        jpeg.check(&data).unwrap();
        let decoded = jpeg.decode(&data).unwrap();
        assert_eq!((decoded.width, decoded.rows, decoded.samples), (8, 4, 3));
        for (a, b) in decoded.data.iter().zip(&rgb) {
            assert!(a.abs_diff(*b) <= 12, "{a} vs {b}");
        }
        // A JPEG smaller than the tile fills its corner.
        let small = encode::jpeg(4, 2, &rgb[..4 * 2 * 3]);
        let decoded = jpeg.decode(&small).unwrap();
        assert_eq!(decoded.data.len(), 8 * 4 * 3);
        assert_eq!(&decoded.data[4 * 3..8 * 3], &[0; 12]);

        let values: Vec<u16> = (0..32).map(|i| i * 2000).collect();
        let png = format(Compression::Png, 1, SampleType::U16);
        let data = encode::png16(8, 4, &values);
        png.check(&data).unwrap();
        let decoded = png.decode(&data).unwrap();
        let back: Vec<u16> = decoded
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b))
            .collect();
        assert_eq!(back, values);
        // An 8-bit image cannot take 16-bit PNG samples.
        assert!(
            format(Compression::Png, 1, SampleType::U8)
                .decode(&data)
                .is_err()
        );

        let bmp = format(Compression::Bmp, 3, SampleType::U8);
        let data = encode::bmp24(8, 4, &rgb);
        bmp.check(&data).unwrap();
        assert_eq!(bmp.decode(&data).unwrap().data, rgb);
        let grey = format(Compression::Bmp, 1, SampleType::U8);
        assert_eq!(
            grey.decode(&data).unwrap().data[0],
            luminance([0, 100, 255])
        );
    }

    #[test]
    fn jpeg_2000_tiles_decode() {
        let rgb = gradient();
        let samples: Vec<i32> = rgb.iter().map(|&v| i32::from(v)).collect();
        let colour = format(Compression::Jpeg2000, 3, SampleType::U8);
        let data = encode::jpeg_2000(8, 4, 3, (8, false), &samples);
        colour.check(&data).unwrap();
        let decoded = colour.decode(&data).unwrap();
        assert_eq!((decoded.width, decoded.rows, decoded.samples), (8, 4, 3));
        assert_eq!(decoded.data, rgb);

        // 16-bit grey, all bits or fewer; the values are kept.
        for precision in [12u8, 16] {
            let values: Vec<i32> = (0..32).map(|i| i * ((1 << precision) / 32)).collect();
            let grey = format(Compression::Jpeg2000, 1, SampleType::U16);
            let data = encode::jpeg_2000(8, 4, 1, (precision, false), &values);
            grey.check(&data).unwrap();
            let expected: Vec<u8> = values
                .iter()
                .flat_map(|&v| (v as u16).to_ne_bytes())
                .collect();
            assert_eq!(grey.decode(&data).unwrap().data, expected);
            // They do not fit 8 bits, and are not signed.
            for other in [SampleType::U8, SampleType::I16] {
                let other = format(Compression::Jpeg2000, 1, other);
                assert!(other.check(&data).unwrap_err().contains("bit samples"));
                assert!(other.decode(&data).is_err());
            }
        }
        for (precision, sample_type) in [(8u8, SampleType::I8), (16, SampleType::I16)] {
            let values: Vec<i32> = (0..32)
                .map(|i| (i - 16) * ((1 << precision) / 64))
                .collect();
            let signed = format(Compression::Jpeg2000, 1, sample_type);
            let data = encode::jpeg_2000(8, 4, 1, (precision, true), &values);
            let expected: Vec<u8> = values
                .iter()
                .flat_map(|&v| (v as i16).to_le_bytes()[..sample_type.bytes()].to_vec())
                .collect();
            let mut decoded = signed.decode(&data).unwrap().data;
            to_native(&mut decoded, sample_type.bytes(), false);
            assert_eq!(decoded, expected);
        }
        // Several samples per pixel that are not colours.
        let values: Vec<i32> = (0..64).map(|i| i * 900).collect();
        let pair = format(Compression::Jpeg2000, 2, SampleType::U16);
        let data = encode::jpeg_2000(8, 4, 2, (16, false), &values);
        let expected: Vec<u8> = values
            .iter()
            .flat_map(|&v| (v as u16).to_ne_bytes())
            .collect();
        assert_eq!(pair.decode(&data).unwrap().data, expected);

        // An image smaller than the tile fills its corner; one that is
        // larger, has other components, or is cut short is refused.
        let small = encode::jpeg_2000(4, 2, 3, (8, false), &samples[..24]);
        let decoded = colour.decode(&small).unwrap();
        assert_eq!(&decoded.data[..12], &rgb[..12]);
        assert_eq!(&decoded.data[12..24], &[0; 12]);
        let grey = format(Compression::Jpeg2000, 1, SampleType::U8);
        let large = encode::jpeg_2000(9, 4, 1, (8, false), &[7; 36]);
        assert!(grey.decode(&large).unwrap_err().contains("9 × 4"));
        assert!(grey.check(&large).is_err());
        assert!(grey.decode(&data).is_err());
        let data = encode::jpeg_2000(8, 4, 3, (8, false), &samples);
        for len in 0..data.len() - 2 {
            assert!(colour.decode(&data[..len]).is_err(), "{len} bytes");
        }
        assert_eq!(colour.decode(&data[..data.len() - 2]).unwrap().data, rgb);
    }

    #[test]
    fn unsupported_layouts_and_mismatched_data_are_named() {
        let j2k = [0xFF, 0x4F, 0xFF, 0x51, 0, 0x29];
        assert_eq!(Compression::sniff(&j2k), Some(Compression::Jpeg2000));
        let jpeg = format(Compression::Jpeg, 3, SampleType::U8);
        assert!(jpeg.check(&j2k).unwrap_err().contains("JPEG 2000"));
        // A JPEG 2000 tile is checked as far as its header.
        let grey = format(Compression::Jpeg2000, 1, SampleType::U16);
        assert!(grey.unsupported().is_none());
        assert!(grey.check(&j2k).unwrap_err().contains("SIZ"));
        for (components, samples) in [(1, SampleType::U32), (1, SampleType::F32)] {
            let wide = format(Compression::Jpeg2000, components, samples);
            assert!(wide.unsupported().unwrap().contains(samples.name()));
        }
        assert!(
            format(Compression::Jpeg2000, 5, SampleType::U8)
                .unsupported()
                .unwrap()
                .contains("5 samples")
        );
        assert!(
            format(Compression::Jpeg, 1, SampleType::U16)
                .unsupported()
                .is_some()
        );
        assert!(
            format(Compression::Other(77), 1, SampleType::U8)
                .unsupported()
                .unwrap()
                .contains("77")
        );
        assert!(
            format(Compression::Png, 1, SampleType::F32)
                .unsupported()
                .is_some()
        );
        // Lossless JPEG is recognised by its frame header.
        let lossless = [0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x02, 0x00];
        assert_eq!(
            Compression::sniff(&lossless),
            Some(Compression::LosslessJpeg)
        );
        assert!(jpeg.check(&lossless).is_err());
        // Garbage never panics.
        let mut state = 7u32;
        for compression in [
            Compression::Jpeg,
            Compression::Jpeg2000,
            Compression::Png,
            Compression::Bmp,
            Compression::Raw,
        ] {
            let f = format(compression, 3, SampleType::U8);
            for len in 0..80 {
                let data: Vec<u8> = (0..len)
                    .map(|_| {
                        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                        (state >> 16) as u8
                    })
                    .collect();
                let _ = f.decode(&data);
                let _ = f.decode(&[&j2k[..4], &data].concat());
                let mut bmp = encode::bmp24(8, 4, &gradient());
                if len < bmp.len() {
                    bmp.truncate(len + 20);
                }
                let _ = f.decode(&bmp);
            }
        }
    }
}
