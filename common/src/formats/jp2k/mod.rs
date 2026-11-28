//! A JPEG 2000 Part 1 decoder (ITU-T T.800 | ISO/IEC 15444-1), for the
//! formats that keep their tiles in JPEG 2000 (VSI, DICOM).
//!
//! [`decode`] decodes a bare codestream or a JP2 file to one plane of
//! samples for each component, [`decode_reduced`] without the highest
//! resolutions; [`info`] reads only the headers. [`Jp2kImage::to_rgb8`],
//! [`Jp2kImage::to_u16`] and [`Jp2kImage::to_i16`] give pixels at the image's
//! resolution. Every combination of the standard's options is decoded,
//! within these limits:
//!
//! - 1 to 8 components of 1 to 16 bits, signed or unsigned, with any
//!   subsampling ([`Component::xrsiz`]; [`Jp2kImage::upsampled`]);
//! - code-blocks of at most 30 bit-planes: samples of 16 bits need about
//!   20, a region of interest (max-shift) doubles that;
//! - at most 65,535 tiles, and in large tiles neither precincts nor
//!   code-blocks of a few samples each.
//!
//! Refused, with an error that says so: Part 2 extensions (other wavelets,
//! component transforms and quantisers), high-throughput code-blocks (Part
//! 15), palettes of JP2 files.
//!
//! The decoder is made for files from anywhere: allocations are bounded by
//! the caller's limit on samples and by the size of the data, work by both
//! together, and damaged data is an error, never a panic. One kind of
//! damage is tolerated: a codestream that simply ends inside the data of
//! its last tile-part, as an interrupted copy does. Then the packets that
//! are complete are decoded, what is missing counts as zero, and
//! [`Jp2kImage::complete`] is false; but the packets have to hold at least
//! the first layer of the smallest resolution of every component of that
//! tile. A codestream that says where it ends (with EOC, or with the length
//! of its last tile-part) and whose packets do not add up to it is damaged.
//! (Damage inside the compressed data of a code-block cannot be noticed,
//! unless the stream has segmentation symbols.)
//!
//! | Module | |
//! |---|---|
//! | [`boxes`] | JP2 files (T.800 Annex I) |
//! | [`codestream`] | markers (Annex A) |
//! | [`tile`] | geometry (Annex B), dequantisation, region of interest, component transforms (Annexes E, G, H) |
//! | [`packet`] | packet headers and progression orders (Annex B) |
//! | [`block`] | coding passes of code-blocks (Annex D) |
//! | [`mq`] | the arithmetic decoder (Annex C) |
//! | [`wavelet`] | inverse wavelet transforms (Annex F) |

#![forbid(unsafe_code)]

mod block;
mod boxes;
mod codestream;
#[cfg(test)]
pub(crate) mod encode;
mod mq;
mod packet;
#[cfg(test)]
mod tests;
mod tile;
#[cfg(test)]
pub(crate) mod vectors;
mod wavelet;

pub(crate) use boxes::Colour;

use codestream::Codestream;
use std::borrow::Cow;

type Result<T> = std::result::Result<T, String>;

/// A component of an image: a plane of samples, perhaps at a lower
/// resolution than the image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Component {
    pub width: u32,
    pub height: u32,
    /// How many pixels of the image lie between samples, across and down
    /// (XRsiz and YRsiz): 1 for a component as large as the image.
    pub xrsiz: u8,
    pub yrsiz: u8,
    /// Bits per sample, with the sign.
    pub precision: u8,
    pub signed: bool,
    /// The samples, row by row: 0 to 2^precision - 1, or for signed ones
    /// -2^(precision - 1) to 2^(precision - 1) - 1.
    pub samples: Vec<i32>,
    /// Where the first sample lies on the component's grid.
    x0: u32,
    y0: u32,
}

/// A decoded image.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Jp2kImage {
    pub width: u32,
    pub height: u32,
    pub components: Vec<Component>,
    /// What the JP2 file says the components are.
    pub colour: Colour,
    /// Whether all of the codestream was there; if not, the image is an
    /// approximation (see the [module](self)).
    pub complete: bool,
    /// Where the first pixel lies on the reference grid.
    x0: u32,
    y0: u32,
    /// The components of the three colours, if the JP2 file says.
    colour_components: Option<[u16; 3]>,
}

/// A component, as the header describes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ComponentInfo {
    pub width: u32,
    pub height: u32,
    pub xrsiz: u8,
    pub yrsiz: u8,
    pub precision: u8,
    pub signed: bool,
}

/// What the headers of a codestream say.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Jp2kInfo {
    pub width: u32,
    pub height: u32,
    pub components: Vec<ComponentInfo>,
    /// Width and height of the tiles.
    pub tile_width: u32,
    pub tile_height: u32,
    /// Resolutions every component has, according to the main header (a tile
    /// may differ). All but one can be left out ([`decode_reduced`]).
    pub resolutions: u8,
    /// Quality layers.
    pub layers: u16,
    /// Whether every component is coded with the reversible wavelet.
    pub reversible: bool,
    pub colour: Colour,
}

impl Jp2kInfo {
    /// Samples of the decoded image, as [`decode`] counts them.
    pub(crate) fn samples(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height) * self.components.len() as u64
    }
}

/// Whether `data` starts like a JPEG 2000 codestream or a JP2 file.
#[cfg(test)]
pub(crate) fn is_jpeg_2000(data: &[u8]) -> bool {
    boxes::is_jpeg_2000(data)
}

/// Reads the headers of `data`, a JPEG 2000 codestream or JP2 file.
pub(crate) fn info(data: &[u8]) -> Result<Jp2kInfo> {
    let file = boxes::open(data)?;
    let stream = Codestream::parse(file.codestream)?;
    let size = &stream.size;
    let components = (0..size.components.len())
        .map(|index| {
            let (x0, y0, x1, y1) = size.component_bounds(index);
            let component = &size.components[index];
            ComponentInfo {
                width: x1 - x0,
                height: y1 - y0,
                xrsiz: component.dx,
                yrsiz: component.dy,
                precision: component.precision,
                signed: component.signed,
            }
        })
        .collect();
    let codings = || {
        stream
            .params
            .components
            .iter()
            .filter_map(|component| component.coding.as_ref())
    };
    Ok(Jp2kInfo {
        width: size.x1 - size.x0,
        height: size.y1 - size.y0,
        components,
        tile_width: size.tile_width,
        tile_height: size.tile_height,
        resolutions: codings().map(|coding| coding.levels + 1).min().unwrap_or(1),
        layers: stream.params.layers,
        reversible: codings().all(|coding| coding.reversible),
        colour: file.colour,
    })
}

/// Decodes `data`, a JPEG 2000 codestream or JP2 file, unless it has more
/// than `max_samples` samples (width × height × components).
pub(crate) fn decode(data: &[u8], max_samples: u64) -> Result<Jp2kImage> {
    decode_reduced(data, 0, max_samples)
}

/// Decodes `data` without its `discard` highest resolutions: each halves the
/// width and the height (rounding up). The limit on samples is for the
/// smaller image.
pub(crate) fn decode_reduced(data: &[u8], discard: u8, max_samples: u64) -> Result<Jp2kImage> {
    let file = boxes::open(data)?;
    let stream = Codestream::parse(file.codestream)?;
    let size = &stream.size;
    if discard > codestream::MAX_LEVELS {
        return Err(format!("no image without {discard} resolutions"));
    }
    let reduce = |value: u32| tile::ceil_shift(value, discard);
    let (x0, y0) = (reduce(size.x0), reduce(size.y0));
    let (width, height) = (reduce(size.x1) - x0, reduce(size.y1) - y0);
    let count = size.components.len();
    let samples = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(count as u64))
        .filter(|&samples| samples <= max_samples);
    if samples.is_none() {
        return Err(format!(
            "an image of {width} × {height} pixels with {count} components (at most \
             {max_samples} samples)"
        ));
    }
    let mut parts = stream.tile_parts()?;
    parts.sort_by_key(|part| part.tile);
    let mut components = Vec::with_capacity(count);
    for (index, component) in size.components.iter().enumerate() {
        let (x0, y0, x1, y1) = size.component_bounds(index);
        let (x0, y0, x1, y1) = (reduce(x0), reduce(y0), reduce(x1), reduce(y1));
        let (width, height) = (x1 - x0, y1 - y0);
        components.push(Component {
            width,
            height,
            xrsiz: component.dx,
            yrsiz: component.dy,
            precision: component.precision,
            signed: component.signed,
            samples: tile::zeros(samples_of(width, height)?)?,
            x0,
            y0,
        });
    }
    let mut complete = true;
    let mut next = 0;
    let mut decoder = block::BlockDecoder::new();
    for parts in parts.chunk_by(|a, b| a.tile == b.tile) {
        let index = parts[0].tile;
        if index != next {
            break;
        }
        complete &= tile::decode(
            &stream,
            index,
            parts,
            discard,
            &mut components,
            &mut decoder,
        )?;
        next += 1;
    }
    if next != size.tiles() {
        return Err(format!("tile {next} of {} is missing", size.tiles()));
    }
    Ok(Jp2kImage {
        width,
        height,
        components,
        colour: file.colour,
        complete,
        x0,
        y0,
        colour_components: file.colour_components,
    })
}

/// The samples of a plane.
fn samples_of(width: u32, height: u32) -> Result<usize> {
    usize::try_from(u64::from(width) * u64::from(height))
        .map_err(|_| format!("out of memory for {width} × {height} samples"))
}

impl Component {
    /// The smallest and the largest value a sample can have.
    fn range(&self) -> (i32, i32) {
        let half = 1 << (self.precision - 1);
        if self.signed {
            (-half, half - 1)
        } else {
            (0, 2 * half - 1)
        }
    }
}

impl Jp2kImage {
    /// Samples of the image, as [`decode`] counts them.
    #[cfg(test)]
    pub(crate) fn samples(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height) * self.components.len() as u64
    }

    /// The samples of component `index` at the image's resolution, width ×
    /// height: those of a subsampled component are repeated.
    pub(crate) fn upsampled(&self, index: usize) -> Result<Cow<'_, [i32]>> {
        let component = self
            .components
            .get(index)
            .ok_or_else(|| format!("no component {index}"))?;
        if component.width == self.width
            && component.height == self.height
            && component.xrsiz == 1
            && component.yrsiz == 1
        {
            return Ok(Cow::Borrowed(&component.samples));
        }
        if component.width == 0 || component.height == 0 {
            return Err(format!("component {index} has no samples"));
        }
        // The sample at or before a pixel, or the first.
        let nearest = |pixel: u32, start: u32, distance: u8, first: u32, count: u32| {
            let sample = (u64::from(start) + u64::from(pixel)) / u64::from(distance.max(1));
            sample
                .saturating_sub(first.into())
                .min(u64::from(count) - 1) as usize
        };
        let (width, height) = (self.width as usize, self.height as usize);
        let columns: Vec<usize> = (0..self.width)
            .map(|x| nearest(x, self.x0, component.xrsiz, component.x0, component.width))
            .collect();
        let mut out: Vec<i32> = Vec::new();
        out.try_reserve_exact(samples_of(self.width, self.height)?)
            .map_err(|_| format!("out of memory for {width} × {height} samples"))?;
        let stride = component.width as usize;
        for y in 0..self.height {
            let row = nearest(y, self.y0, component.yrsiz, component.y0, component.height);
            let row = component
                .samples
                .get(row * stride..(row + 1) * stride)
                .ok_or_else(|| format!("component {index} is too short"))?;
            out.extend(columns.iter().map(|&column| row[column]));
        }
        Ok(Cow::Owned(out))
    }

    /// The image as 8-bit RGB, width × height × 3 bytes: the three colours of
    /// a colour image (a fourth component, alpha, is left out), or the grey
    /// of a grey one three times. Samples of other precisions are scaled to 8
    /// bits; luma and chroma (which only a JP2 file can tell) become RGB.
    pub(crate) fn to_rgb8(&self) -> Result<Vec<u8>> {
        let colour_space = match self.colour {
            Colour::Other(space) => {
                return Err(format!("a JP2 file in colour space {space}"));
            }
            other => other,
        };
        let channels: [usize; 3] = match (self.components.len(), self.colour_components) {
            (0, _) => return Err("an image without components".to_string()),
            (1 | 2, _) => [0; 3],
            (_, Some(components)) => components.map(usize::from),
            (_, None) => [0, 1, 2],
        };
        let mut planes = Vec::with_capacity(3);
        for channel in channels {
            let component = self
                .components
                .get(channel)
                .ok_or_else(|| format!("no component {channel}"))?;
            if component.signed {
                return Err("signed samples in a colour image".to_string());
            }
            let (_, most) = component.range();
            planes.push((self.upsampled(channel)?, most));
        }
        let scale = |value: i32, most: i32| -> u8 {
            let value = value.clamp(0, most);
            let scaled = match most {
                255 => value,
                // At most 65535 × 255.
                _ => (value * 255 + most / 2) / most,
            };
            scaled as u8
        };
        let [(red, red_most), (green, green_most), (blue, blue_most)] = &planes[..] else {
            return Err("an image without three colours".to_string());
        };
        let mut out = Vec::new();
        out.try_reserve_exact(red.len().saturating_mul(3))
            .map_err(|_| format!("out of memory for {} pixels", red.len()))?;
        for ((red, green), blue) in red.iter().zip(green.iter()).zip(blue.iter()) {
            out.extend_from_slice(&[
                scale(*red, *red_most),
                scale(*green, *green_most),
                scale(*blue, *blue_most),
            ]);
        }
        if colour_space == Colour::Sycc && self.components.len() >= 3 {
            for pixel in out.as_chunks_mut::<3>().0 {
                *pixel = sycc_to_rgb(*pixel);
            }
        }
        Ok(out)
    }

    /// Component `index` as 16-bit samples at the image's resolution, with
    /// the values as they are (12-bit samples reach 4095).
    #[cfg(test)]
    pub(crate) fn to_u16(&self, index: usize) -> Result<Vec<u16>> {
        if self.components.get(index).is_some_and(|c| c.signed) {
            return Err(format!("component {index} has signed samples"));
        }
        let samples = self.upsampled(index)?;
        Ok(samples
            .iter()
            .map(|&value| value.clamp(0, 0xFFFF) as u16)
            .collect())
    }

    /// Component `index`, which may be signed, as 16-bit samples at the
    /// image's resolution, with the values as they are.
    #[cfg(test)]
    pub(crate) fn to_i16(&self, index: usize) -> Result<Vec<i16>> {
        let component = self
            .components
            .get(index)
            .ok_or_else(|| format!("no component {index}"))?;
        if !component.signed && component.precision == 16 {
            return Err(format!("component {index} has unsigned 16-bit samples"));
        }
        let samples = self.upsampled(index)?;
        let (least, most) = (i32::from(i16::MIN), i32::from(i16::MAX));
        Ok(samples
            .iter()
            .map(|&value| value.clamp(least, most) as i16)
            .collect())
    }
}

/// sYCC to sRGB (IEC 61966-2-1 Amendment 1), 8 bits.
fn sycc_to_rgb([y, cb, cr]: [u8; 3]) -> [u8; 3] {
    let (y, cb, cr) = (f32::from(y), f32::from(cb) - 128.0, f32::from(cr) - 128.0);
    let clamp = |value: f32| (value + 0.5).clamp(0.0, 255.0) as u8;
    [
        clamp(y + 1.402 * cr),
        clamp(y - 0.344_136 * cb - 0.714_136 * cr),
        clamp(y + 1.772 * cb),
    ]
}
