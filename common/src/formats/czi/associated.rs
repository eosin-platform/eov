//! Associated images from attachments: `Label` (the label), `SlidePreview`
//! (the macro image) and `Thumbnail` (the thumbnail), stored as JPEG, PNG
//! or an embedded CZI (often uncompressed BGR). Attachments eov cannot
//! decode are left out; they never stop a slide from opening.

use super::decode::{self, Compression, PixelType, Target};
use super::layout::{factor_of, level_extent, source_index};
use super::zisraw::{self, Attachment, Container, Entry};
use crate::channels::SampleType;
use crate::formats::jpeg::{self, JpegColour};
use crate::imaging::RgbaImageData;
use crate::ome_tiff::tiff::PositionalFile;
use crate::wsi::{AssociatedImage, MAX_ASSOCIATED_IMAGE_PIXELS, pixels};
use crate::{Error, Result};
use tracing::debug;

/// Largest attachment read.
const MAX_ATTACHMENT_BYTES: u64 = 256 << 20;

/// Most subblocks of an embedded CZI (a label or preview has one).
const MAX_EMBEDDED_ENTRIES: usize = 4096;

/// Most pixels of a subblock of an embedded CZI (decoded, its values take
/// 8 bytes each when grey).
const MAX_EMBEDDED_PIXELS: u64 = 1 << 26;

/// How an associated image is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Jpeg,
    Png,
    Czi,
}

/// An associated image eov can decode.
#[derive(Debug, Clone)]
pub(super) struct Associated {
    /// "label", "macro" or "thumbnail".
    pub name: String,
    kind: Kind,
    attachment: Attachment,
    pub width: u64,
    pub height: u64,
}

impl Associated {
    pub(super) fn listing(&self) -> AssociatedImage {
        AssociatedImage {
            name: self.name.clone(),
            width: self.width,
            height: self.height,
            icc_profile_size: None,
        }
    }
}

/// eov's name for an attachment that is an associated image.
fn associated_name(attachment: &str) -> Option<&'static str> {
    match attachment {
        "Label" => Some("label"),
        "SlidePreview" => Some("macro"),
        "Thumbnail" => Some("thumbnail"),
        _ => None,
    }
}

/// The associated images among `attachments` that eov can decode.
pub(super) fn find(file: &PositionalFile, attachments: &[Attachment]) -> Vec<Associated> {
    let mut found: Vec<Associated> = Vec::new();
    for attachment in attachments {
        let Some(name) = associated_name(&attachment.name) else {
            continue;
        };
        if found.iter().any(|image| image.name == name) {
            continue;
        }
        match probe(file, attachment) {
            Ok(Some((kind, width, height))) => found.push(Associated {
                name: name.to_string(),
                kind,
                attachment: attachment.clone(),
                width,
                height,
            }),
            Ok(None) => debug!(
                "CZI attachment {:?} ({}) is not an image eov decodes",
                attachment.name, attachment.content_type
            ),
            Err(error) => debug!("CZI attachment {:?} is left out: {error}", attachment.name),
        }
    }
    found
}

fn read(file: &PositionalFile, attachment: &Attachment, len: u64) -> Result<Vec<u8>> {
    Ok(file.read_vec_at(attachment.offset, len.min(attachment.len))?)
}

/// How `attachment` is stored and its size, if it is an image eov decodes.
fn probe(file: &PositionalFile, attachment: &Attachment) -> Result<Option<(Kind, u64, u64)>> {
    if attachment.len > MAX_ATTACHMENT_BYTES {
        return Err(Error::InvalidFormat(format!(
            "{} bytes (at most {MAX_ATTACHMENT_BYTES})",
            attachment.len
        )));
    }
    let (kind, width, height) = match attachment.content_type.to_ascii_uppercase().as_str() {
        "JPG" | "JPEG" => {
            let head = read(file, attachment, 1 << 20)?;
            let (width, height) = match jpeg::dimensions(&head) {
                Ok(size) => size,
                Err(_) if attachment.len > head.len() as u64 => {
                    jpeg::dimensions(&read(file, attachment, attachment.len)?)
                        .map_err(Error::InvalidFormat)?
                }
                Err(error) => return Err(Error::InvalidFormat(error)),
            };
            (Kind::Jpeg, u64::from(width), u64::from(height))
        }
        "PNG" => {
            let head = read(file, attachment, 24)?;
            if head.len() < 24
                || head[..8] != [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
                || &head[12..16] != b"IHDR"
            {
                return Err(Error::InvalidFormat("not a PNG".into()));
            }
            let be = |at: usize| {
                u32::from_be_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]])
            };
            (Kind::Png, u64::from(be(16)), u64::from(be(20)))
        }
        "CZI" | "ZISRAW" => {
            let image = Embedded::read(file, attachment)?;
            (Kind::Czi, image.width, image.height)
        }
        _ => return Ok(None),
    };
    if width == 0 || height == 0 || width.saturating_mul(height) > MAX_ASSOCIATED_IMAGE_PIXELS {
        return Err(Error::InvalidFormat(format!(
            "an image of {width} × {height} pixels"
        )));
    }
    Ok(Some((kind, width, height)))
}

/// Decodes an associated image as straight RGBA.
pub(super) fn decode(file: &PositionalFile, image: &Associated) -> Result<RgbaImageData> {
    let attachment = &image.attachment;
    let decoded = match image.kind {
        Kind::Jpeg => {
            let data = read(file, attachment, attachment.len)?;
            let jpeg = jpeg::decode(&data, JpegColour::Auto).map_err(Error::InvalidFormat)?;
            let mut pixels =
                pixels::try_alloc(jpeg.pixels.len() / usize::from(jpeg.components) * 4)?;
            for (out, px) in pixels
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(jpeg.pixels.chunks_exact(usize::from(jpeg.components)))
            {
                *out = match px {
                    [v] => [*v, *v, *v, 255],
                    [r, g, b] => [*r, *g, *b, 255],
                    _ => [0, 0, 0, 0],
                };
            }
            RgbaImageData {
                width: jpeg.width as usize,
                height: jpeg.height as usize,
                pixels,
            }
        }
        Kind::Png => {
            let data = read(file, attachment, attachment.len)?;
            let png = image::load_from_memory_with_format(&data, image::ImageFormat::Png)
                .map_err(|error| Error::InvalidFormat(format!("PNG: {error}")))?
                .to_rgba8();
            RgbaImageData {
                width: png.width() as usize,
                height: png.height() as usize,
                pixels: png.into_raw(),
            }
        }
        Kind::Czi => Embedded::read(file, attachment)?.decode(file, attachment)?,
    };
    if (decoded.width as u64, decoded.height as u64) != (image.width, image.height) {
        return Err(Error::InvalidFormat(format!(
            "the {} decoded as {} × {}, not {} × {}",
            image.name, decoded.width, decoded.height, image.width, image.height
        )));
    }
    Ok(decoded)
}

/// The image of a CZI embedded in an attachment: the full-resolution
/// subblocks of its first channel, plane and time point.
struct Embedded {
    /// In drawing order.
    entries: Vec<Entry>,
    factor: u32,
    origin: (i64, i64),
    width: u64,
    height: u64,
}

impl Embedded {
    fn container<'a>(file: &'a PositionalFile, attachment: &Attachment) -> Container<'a> {
        Container {
            file,
            base: attachment.offset,
            end: attachment.offset + attachment.len,
        }
    }

    fn read(file: &PositionalFile, attachment: &Attachment) -> Result<Self> {
        let container = Self::container(file, attachment);
        let header = zisraw::file_header(&container)?;
        let entries = zisraw::directory(&container, &header, MAX_EMBEDDED_ENTRIES)?;
        let usable: Vec<(usize, Entry, u32)> = entries
            .into_iter()
            .enumerate()
            .filter_map(|(index, entry)| {
                let factor = factor_of(entry.x?, entry.y?)?;
                let pixel = PixelType::from_code(entry.pixel_type)?;
                let decodable = Compression::from_code(entry.compression)
                    .is_some_and(|c| c != Compression::JpegXr || decode::jpeg_xr_decodes(pixel))
                    && entry.file_part == 0;
                decodable.then_some((index, entry, factor))
            })
            .collect();
        let first = |f: &dyn Fn(&Entry) -> i32| usable.iter().map(|(_, e, _)| f(e)).min();
        let (Some(c), Some(z), Some(t)) = (first(&|e| e.c), first(&|e| e.z), first(&|e| e.t))
        else {
            return Err(Error::InvalidFormat(
                "the embedded CZI has no image eov decodes".into(),
            ));
        };
        let factor = usable
            .iter()
            .filter(|(_, e, _)| (e.c, e.z, e.t) == (c, z, t))
            .map(|(_, _, factor)| *factor)
            .min()
            .unwrap_or(1);
        let mut chosen: Vec<(usize, Entry)> = usable
            .into_iter()
            .filter(|(_, e, f)| (e.c, e.z, e.t) == (c, z, t) && *f == factor)
            .map(|(index, entry, _)| (index, entry))
            .collect();
        chosen.sort_by_key(|(index, e)| (e.s, e.m.unwrap_or(i32::MIN), *index));
        let entries: Vec<Entry> = chosen.into_iter().map(|(_, entry)| entry).collect();
        let mut bounds = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
        for entry in &entries {
            let (Some(x), Some(y)) = (entry.x, entry.y) else {
                continue;
            };
            bounds = (
                bounds.0.min(x.start),
                bounds.1.min(y.start),
                bounds.2.max(x.start + i64::from(x.size)),
                bounds.3.max(y.start + i64::from(y.size)),
            );
        }
        let k = u64::from(factor);
        let width = ((bounds.2 - bounds.0) as u64).div_ceil(k);
        let height = ((bounds.3 - bounds.1) as u64).div_ceil(k);
        Ok(Self {
            entries,
            factor,
            origin: (bounds.0, bounds.1),
            width,
            height,
        })
    }

    /// Decodes one subblock to `target`.
    fn decode_entry(
        &self,
        container: &Container,
        entry: &Entry,
        target: Target,
    ) -> Result<(Vec<u8>, u32, u32)> {
        let (Some(x), Some(y), Some(pixel), Some(compression)) = (
            entry.x,
            entry.y,
            PixelType::from_code(entry.pixel_type),
            Compression::from_code(entry.compression),
        ) else {
            return Err(Error::InvalidFormat("a subblock without image data".into()));
        };
        let location = zisraw::subblock_data(
            container,
            entry.position,
            entry.pixel_type,
            entry.compression,
        )?;
        let pixels = u64::from(x.stored) * u64::from(y.stored);
        if pixels > MAX_EMBEDDED_PIXELS {
            return Err(Error::InvalidFormat(format!(
                "an embedded subblock of {} × {} pixels",
                x.stored, y.stored
            )));
        }
        let expected =
            decode::expected_bytes(pixel, x.stored, y.stored).map_err(Error::InvalidFormat)?;
        // Compressed data larger than twice the pixels is damage.
        if location.len > (expected as u64).saturating_mul(2).saturating_add(1 << 16) {
            return Err(Error::InvalidFormat(format!(
                "{} bytes of data for {} × {} pixels",
                location.len, x.stored, y.stored
            )));
        }
        let data = container.file.read_vec_at(location.offset, location.len)?;
        let stored = decode::decompress(compression, pixel, x.stored, y.stored, &data)
            .map_err(Error::InvalidFormat)?;
        let pixels = pixels as usize;
        let samples = decode::convert(&stored.data, stored.rgb_order, pixel, pixels, target)
            .map_err(Error::InvalidFormat)?;
        Ok((samples, x.stored, y.stored))
    }

    /// Calls `f(out index, stored pixel index)` for every pixel of the image
    /// that `entry` covers.
    fn each_pixel(&self, entry: &Entry, mut f: impl FnMut(usize, usize)) {
        let (Some(x), Some(y)) = (entry.x, entry.y) else {
            return;
        };
        let (x0, x1) = level_extent(self.origin.0, self.factor, x);
        let (y0, y1) = level_extent(self.origin.1, self.factor, y);
        let (width, height) = (self.width as i64, self.height as i64);
        for row in y0.max(0)..y1.min(height) {
            let source_row = source_index(self.origin.1, self.factor, y, row) as usize;
            for col in x0.max(0)..x1.min(width) {
                let source_col = source_index(self.origin.0, self.factor, x, col) as usize;
                f(
                    (row * width + col) as usize,
                    source_row * x.stored as usize + source_col,
                );
            }
        }
    }

    fn decode(&self, file: &PositionalFile, attachment: &Attachment) -> Result<RgbaImageData> {
        let container = Self::container(file, attachment);
        let len = (self.width * self.height) as usize;
        let mut out = pixels::try_alloc(len * 4)?;
        let colour = Target {
            samples: 3,
            sample_type: SampleType::U8,
        };
        let grey = Target {
            samples: 1,
            sample_type: SampleType::F64,
        };
        // Grey images are stretched from their smallest to their largest
        // value.
        let mut range = (f64::INFINITY, f64::NEG_INFINITY);
        for entry in &self.entries {
            if PixelType::from_code(entry.pixel_type).is_some_and(|p| !p.is_colour()) {
                let (values, ..) = self.decode_entry(&container, entry, grey)?;
                for bytes in values.as_chunks::<8>().0 {
                    let value = f64::from_ne_bytes(*bytes);
                    if value.is_finite() {
                        range = (range.0.min(value), range.1.max(value));
                    }
                }
            }
        }
        let scale = if range.1 > range.0 {
            255.0 / (range.1 - range.0)
        } else {
            0.0
        };
        for entry in &self.entries {
            let is_colour = PixelType::from_code(entry.pixel_type).is_some_and(|p| p.is_colour());
            if is_colour {
                let (rgb, ..) = self.decode_entry(&container, entry, colour)?;
                self.each_pixel(entry, |at, source| {
                    let s = source * 3;
                    out[at * 4..at * 4 + 4].copy_from_slice(&[rgb[s], rgb[s + 1], rgb[s + 2], 255]);
                });
            } else {
                let (values, ..) = self.decode_entry(&container, entry, grey)?;
                self.each_pixel(entry, |at, source| {
                    let bytes: [u8; 8] = values[source * 8..source * 8 + 8]
                        .try_into()
                        .unwrap_or([0; 8]);
                    let value = f64::from_ne_bytes(bytes);
                    let v = ((value - range.0) * scale).round().clamp(0.0, 255.0) as u8;
                    out[at * 4..at * 4 + 4].copy_from_slice(&[v, v, v, 255]);
                });
            }
        }
        Ok(RgbaImageData {
            width: self.width as usize,
            height: self.height as usize,
            pixels: out,
        })
    }
}
