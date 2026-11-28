//! Philips iSyntax slides (`.isyntax`).
//!
//! The reader is a port of the decoder of libisyntax
//! (<https://github.com/amspath/libisyntax>, commit
//! 92471dbf6c70a6736e53e1e45564b170b74a81c1), Copyright (c) 2019-2026
//! Pieter Valkema and (the 1-D wavelet lifting) the OpenJPEG authors, both
//! BSD-2-Clause: see `LICENSE-libisyntax.txt` in this directory for the
//! copyright notices and licence texts. The modules say which part of
//! libisyntax each ports; the structure, the checks on untrusted data, the
//! caches and the threading are eov's own.
//!
//! # What is read
//!
//! iSyntax 1 slides with a seek table and codeblock compression method 16,
//! which eov's reader has decoded completely on a real slide. The code for
//! the other variants libisyntax reads (iSyntax 2, method 19) and for
//! codeblock tables that hold the offsets themselves is there too, but no
//! real file was at hand to check it against, and [`open`] refuses them
//! ([`check_verified`]).
//!
//! # The format
//!
//! [`header`] reads the XML header, [`layout`] finds each tile's
//! codeblocks, [`hulsken`] decodes a codeblock into wavelet coefficients
//! and [`idwt`] turns the coefficients of a tile and its neighbours into
//! its image.
//!
//! The image is a wavelet pyramid of `L` scales. A tile of scale `s`
//! (`s = L - 1` the coarsest) combines its LL coefficients (from its
//! codeblock at the coarsest scale, else the quarter of its parent's
//! reconstructed image that covers it) with its high-pass coefficients and
//! a margin of both from the eight tiles around it, into a tile image of
//! `2 bw × 2 bh` pixels: the colours Y, Co and Cg, which become RGB at
//! scale `s`, and the LL coefficients of the tile's four children.
//!
//! eov shows one level per scale (level `s` is 1 / 2^s of the full
//! resolution). The reconstructed images lie in a grid of `2 bw × 2 bh`
//! tiles that includes the wavelet padding: the image starts
//! [`Reader`]'s `offsets` pixels into it at each scale.

mod cache;
mod header;
mod hulsken;
mod idwt;
mod layout;
#[cfg(test)]
mod synthetic;
#[cfg(test)]
mod tests;

use self::cache::{COEFFICIENTS, Coefficients, Key, Kind};
use self::header::Header;
use self::hulsken::Compressor;
use self::idwt::{Bands, Block, Scratch};
use self::layout::{EMPTY_CODEBLOCK_BYTES, Extent, Layout, TableKind, TileKey};
use super::Claim;
use super::jpeg::{self, JpegColour};
use super::raster::{
    self, LevelRect, Plane, RasterKind, RasterLevel, RasterReader, RasterSlide, TileCache,
    blit_rgb, decoded_tile,
};
use crate::channels::SampleType;
use crate::imaging::RgbaImageData;
use crate::ome_tiff::cache::next_slide_id;
use crate::ome_tiff::codec::DecodedChunk;
use crate::ome_tiff::tiff::PositionalFile;
use crate::wsi::source::Opened;
use crate::wsi::{AssociatedImage, MAX_ASSOCIATED_IMAGE_PIXELS, SlideBounds};
use crate::{Error, Result};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use tracing::{debug, warn};

/// Bytes read to recognise a file.
const HEAD_BYTES: usize = 4096;

/// Longest side of an image (the framework refuses larger ones).
const MAX_IMAGE_SIDE: u64 = raster::MAX_SIDE;

/// Whether `path` is a file of this reader: an XML header of an iSyntax
/// file.
pub(crate) fn claim(path: &Path) -> Claim {
    let Ok(mut file) = std::fs::File::open(path) else {
        return Claim::No;
    };
    let mut head = vec![0u8; HEAD_BYTES];
    let mut filled = 0;
    while filled < head.len() {
        match file.read(&mut head[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(_) => return Claim::No,
        }
    }
    if is_isyntax(&head[..filled]) {
        Claim::Own
    } else {
        Claim::No
    }
}

/// Whether a file that starts with `head` is an iSyntax file.
fn is_isyntax(head: &[u8]) -> bool {
    let head = head.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(head);
    let text = String::from_utf8_lossy(head);
    text.trim_start().starts_with('<') && text.contains("DPUfsImport")
}

/// Opens `path`. The variants of the format eov has never read from a real
/// file are refused ([`check_verified`]).
pub(crate) fn open(path: &Path) -> Result<Opened> {
    open_slide(path, true)
}

/// Opens `path`; `verified_only` refuses the variants that [`check_verified`]
/// and [`TableKind`] say eov has not read from a real file (the tests decode
/// them).
fn open_slide(path: &Path, verified_only: bool) -> Result<Opened> {
    let (reader, header) = load(path, verified_only)?;
    let mut associated = Vec::new();
    for (kind, image) in &reader.images {
        match jpeg::dimensions(&image.jpeg) {
            Ok((width, height))
                if width > 0
                    && height > 0
                    && u64::from(width) * u64::from(height) <= MAX_ASSOCIATED_IMAGE_PIXELS =>
            {
                associated.push(AssociatedImage {
                    name: (*kind).to_string(),
                    width: u64::from(width),
                    height: u64::from(height),
                    icc_profile_size: image
                        .icc_profile
                        .as_ref()
                        .map(|profile| profile.len() as u64),
                });
            }
            Ok((width, height)) => warn!(
                "{}: the iSyntax {kind} image is {width} × {height} pixels: ignored",
                reader.name
            ),
            Err(reason) => warn!(
                "{}: the iSyntax {kind} image cannot be read: {reason}",
                reader.name
            ),
        }
    }
    let layout = &reader.layout;
    let levels: Vec<RasterLevel> = (0..layout.scales)
        .map(|scale| RasterLevel {
            width: layout.width.div_ceil(1 << scale),
            height: layout.height.div_ceil(1 << scale),
            downsample: (1u64 << scale) as f64,
            tile_width: None,
            tile_height: None,
        })
        .collect();
    let bounds = data_bounds(layout);
    let icc_profile_size = reader
        .icc_profile
        .as_ref()
        .map(|profile| profile.len() as u64);
    let mut slide = RasterSlide::new(Box::new(reader), levels, RasterKind::Rgb, "philips-isyntax");
    slide.mpp_x = header.wsi.mpp_x;
    slide.mpp_y = header.wsi.mpp_y;
    slide.scan_date = header.scan_date;
    slide.bounds = bounds;
    slide.properties = header.properties;
    slide.associated_images = associated;
    slide.icc_profile_size = icc_profile_size;
    raster::open(path, slide)
}

/// Refuses what eov has code for but has read from no real file: iSyntax 2
/// slides and codeblock compression method 19. The code follows libisyntax,
/// but a mistake would show a wrong picture instead of an error.
fn check_verified(header: &Header, name: &str) -> Result<()> {
    if header.data_model >= 100 || header.wsi.cluster_table.is_some() {
        return Err(Error::Unsupported(format!(
            "{name}: iSyntax 2 slides (data model {}); eov reads iSyntax 1",
            header.data_model
        )));
    }
    if header.wsi.compressor == Compressor::V2 {
        return Err(Error::Unsupported(format!(
            "{name}: iSyntax codeblock compression method 19 (eov reads method 16)"
        )));
    }
    Ok(())
}

/// Reads the header and codeblock tables of `path`.
fn load(path: &Path, verified_only: bool) -> Result<(Reader, Header)> {
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let file = PositionalFile::open(path)?;
    let mut header = header::read(&file, &name)?;
    if verified_only {
        check_verified(&header, &name)?;
    }
    let layout = layout::read(&header, &file, &name)?;
    if verified_only && layout.table != TableKind::Seek {
        return Err(Error::Unsupported(format!(
            "{name}: iSyntax codeblock tables without a seek table"
        )));
    }
    if layout.tile_count() == 0 {
        return Err(Error::InvalidFormat(format!(
            "{name}: the iSyntax file lists no codeblocks"
        )));
    }
    if layout.duplicates > 0 {
        warn!(
            "{name}: {} iSyntax codeblocks are listed more than once",
            layout.duplicates
        );
    }
    if layout.width > MAX_IMAGE_SIDE || layout.height > MAX_IMAGE_SIDE {
        return Err(Error::Unsupported(format!(
            "{name}: an iSyntax image of {} × {} pixels",
            layout.width, layout.height
        )));
    }
    debug!(
        "{name}: iSyntax data model {}, {} × {} pixels, {} scales, {} tiles, compressor {:?}",
        header.data_model,
        layout.width,
        layout.height,
        layout.scales,
        layout.tile_count(),
        header.wsi.compressor
    );
    let reader = Reader::new(file, &name, &mut header, layout);
    Ok((reader, header))
}

/// The level-0 rectangle that the tiles of scale 0 cover, if smaller than
/// the image.
fn data_bounds(layout: &Layout) -> Option<SlideBounds> {
    let (tw, th) = (
        u64::from(layout.tile_width()),
        u64::from(layout.tile_height()),
    );
    let mut columns: Option<(u64, u64)> = None;
    let mut rows: Option<(u64, u64)> = None;
    for key in layout.tiles().filter(|key| key.scale == 0) {
        let extend = |range: &mut Option<(u64, u64)>, value: u64| {
            *range = Some(match *range {
                None => (value, value),
                Some((first, last)) => (first.min(value), last.max(value)),
            });
        };
        extend(&mut columns, u64::from(key.x));
        extend(&mut rows, u64::from(key.y));
    }
    let ((first_column, last_column), (first_row, last_row)) = (columns?, rows?);
    // Tile pixels to image pixels.
    let clip = |first: u64, last: u64, size: u64, limit: u64| {
        let start = (first * size).saturating_sub(layout.padding).min(limit);
        let end = ((last + 1) * size)
            .saturating_sub(layout.padding)
            .min(limit);
        (start, end - start)
    };
    let (x, width) = clip(first_column, last_column, tw, layout.width);
    let (y, height) = clip(first_row, last_row, th, layout.height);
    if width == 0 || height == 0 || (width >= layout.width && height >= layout.height) {
        return None;
    }
    Some(SlideBounds {
        x: x as i64,
        y: y as i64,
        width,
        height,
    })
}

/// Where the image starts in the tile grid of `scale`, in pixels of that
/// scale.
///
/// Every inverse transform shifts the image by a pixel, so a scale's image
/// does not start at its padding divided by its downsample: a pixel of
/// scale `s` lies at the full-resolution position `2^s k + 2^(s + 1) - 2`
/// (as a low-pass sample) while eov places it at `2^s k + (2^s - 1) / 2`.
/// The image starts at the padding in scale 0 (its grid is that of the
/// full resolution); in the others, this is the closest whole pixel (at
/// most half a pixel of the scale off).
fn image_offset(padding: u64, scales: u32, scale: u32) -> u64 {
    if scale == 0 {
        padding
    } else {
        (3u64 << (scales - scale)) - 2
    }
}

/// Reads an iSyntax slide's tiles.
struct Reader {
    file: PositionalFile,
    name: String,
    layout: Layout,
    compressor: Compressor,
    /// Where the image starts in each scale's tile grid.
    offsets: Vec<u64>,
    /// Identifies this slide in the coefficient cache.
    slide: u64,
    /// Decoded RGB tiles.
    tiles: TileCache,
    icc_profile: Option<Vec<u8>>,
    /// The label and macro images the header holds, by name.
    images: Vec<(&'static str, header::Associated)>,
}

/// LL coefficients of a tile: from its own codeblocks (coarsest scale), or
/// a quarter of its parent's reconstructed image.
enum Low {
    Own(Coefficients),
    Parent {
        image: Coefficients,
        /// Which quarter.
        column: usize,
        row: usize,
    },
}

/// What a tile contributes to the reconstruction of itself and its
/// neighbours.
struct Contribution {
    low: Option<Low>,
    high: Option<Coefficients>,
}

impl Reader {
    fn new(file: PositionalFile, name: &str, header: &mut Header, layout: Layout) -> Self {
        let offsets = (0..layout.scales)
            .map(|scale| image_offset(layout.padding, layout.scales, scale))
            .collect();
        let images = [
            ("label", header.label.take()),
            ("macro", header.macro_image.take()),
        ]
        .into_iter()
        .filter_map(|(kind, image)| image.map(|image| (kind, image)))
        .collect();
        Self {
            file,
            name: name.to_string(),
            compressor: header.wsi.compressor,
            offsets,
            slide: next_slide_id(),
            tiles: TileCache::new(),
            icc_profile: header.wsi.icc_profile.take(),
            images,
            layout,
        }
    }

    fn block_area(&self) -> usize {
        self.layout.block_width as usize * self.layout.block_height as usize
    }

    /// Decodes a codeblock of `bands` bands into `out`.
    fn decode(&self, extent: Option<Extent>, bands: usize, out: &mut [i16]) -> Result<()> {
        let Some(extent) = extent.filter(|extent| extent.size > EMPTY_CODEBLOCK_BYTES) else {
            out.fill(0);
            return Ok(());
        };
        let data = self.file.read_vec_at(extent.offset, extent.size)?;
        hulsken::decompress(
            &data,
            self.layout.block_width as usize,
            self.layout.block_height as usize,
            bands,
            self.compressor,
            out,
        )
        .map_err(|reason| {
            Error::InvalidFormat(format!(
                "{}: the iSyntax codeblock at offset {} is damaged: {reason}",
                self.name, extent.offset
            ))
        })
    }

    /// A tile's high-pass coefficients (per colour, HL then LH then HH), or
    /// `None` if it has none.
    fn high(&self, key: TileKey) -> Result<Option<Coefficients>> {
        let Some(extents) = self
            .layout
            .high
            .get(&key)
            .filter(|e| e.iter().any(Option::is_some))
        else {
            return Ok(None);
        };
        let cache_key = self.cache_key(Kind::High, key);
        COEFFICIENTS
            .get_or_compute(cache_key, || {
                let area = 3 * self.block_area();
                let mut out = vec![0i16; 3 * area];
                for (colour, extent) in extents.iter().enumerate() {
                    let target = &mut out[colour * area..(colour + 1) * area];
                    self.decode(*extent, 3, target)?;
                }
                Ok(out)
            })
            .map(Some)
    }

    /// A coarsest-scale tile's LL coefficients (per colour), or `None` if
    /// it has none.
    fn own_low(&self, key: TileKey) -> Result<Option<Coefficients>> {
        let Some(extents) = self
            .layout
            .low
            .get(&key)
            .filter(|e| e.iter().any(Option::is_some))
        else {
            return Ok(None);
        };
        let cache_key = self.cache_key(Kind::Low, key);
        COEFFICIENTS
            .get_or_compute(cache_key, || {
                let area = self.block_area();
                let mut out = vec![0i16; 3 * area];
                for (colour, extent) in extents.iter().enumerate() {
                    let target = &mut out[colour * area..(colour + 1) * area];
                    self.decode(*extent, 1, target)?;
                }
                Ok(out)
            })
            .map(Some)
    }

    /// A tile's LL coefficients, or `None` if neither its codeblocks nor
    /// its parent has them (they count as white).
    fn low(&self, key: TileKey) -> Result<Option<Low>> {
        if key.scale + 1 == self.layout.scales {
            return Ok(self.own_low(key)?.map(Low::Own));
        }
        let parent = TileKey {
            scale: key.scale + 1,
            x: key.x / 2,
            y: key.y / 2,
        };
        if !self.layout.exists(parent) {
            return Ok(None);
        }
        Ok(Some(Low::Parent {
            image: self.image(parent)?,
            column: (key.x % 2) as usize,
            row: (key.y % 2) as usize,
        }))
    }

    /// A tile's reconstructed image (colour planes of `2 bw × 2 bh`).
    fn image(&self, key: TileKey) -> Result<Coefficients> {
        let cache_key = self.cache_key(Kind::Image, key);
        COEFFICIENTS.get_or_compute(cache_key, || self.reconstruct(key))
    }

    /// Computes a tile's reconstructed image.
    fn reconstruct(&self, key: TileKey) -> Result<Vec<i16>> {
        let bw = self.layout.block_width as usize;
        let bh = self.layout.block_height as usize;
        let area = self.block_area();
        let (columns, rows) = self.layout.grid(key.scale);
        let mut contributions: [Option<Contribution>; 9] = std::array::from_fn(|_| None);
        for (index, contribution) in contributions.iter_mut().enumerate() {
            let x = i64::from(key.x) + (index % 3) as i64 - 1;
            let y = i64::from(key.y) + (index / 3) as i64 - 1;
            if x < 0 || y < 0 || x as u64 >= columns || y as u64 >= rows {
                continue;
            }
            let neighbour = TileKey {
                scale: key.scale,
                x: x as u32,
                y: y as u32,
            };
            if !self.layout.exists(neighbour) {
                continue;
            }
            *contribution = Some(Contribution {
                low: self.low(neighbour)?,
                high: self.high(neighbour)?,
            });
        }
        let mut scratch = Scratch::new(bw, bh);
        let mut out = vec![0i16; 3 * 4 * area];
        for colour in 0..3 {
            let bands: [Option<Bands<'_>>; 9] = std::array::from_fn(|index| {
                let contribution = contributions[index].as_ref()?;
                Some(Bands {
                    ll: contribution
                        .low
                        .as_ref()
                        .map(|low| low_block(low, colour, bw, bh)),
                    h: contribution.high.as_ref().map(|high| {
                        std::array::from_fn(|band| Block {
                            data: high,
                            offset: (3 * colour + band) * area,
                            stride: bw,
                        })
                    }),
                })
            });
            idwt::reconstruct(
                colour,
                &bands,
                bw,
                bh,
                &mut scratch,
                &mut out[4 * colour * area..4 * (colour + 1) * area],
            );
        }
        Ok(out)
    }

    /// The RGB pixels of a tile, from the cache of decoded tiles.
    fn rgb_tile(&self, key: TileKey) -> Result<Arc<DecodedChunk>> {
        let (columns, _) = self.layout.grid(key.scale);
        let index = u64::from(key.y) * columns + u64::from(key.x);
        let stream = u64::from(key.scale) | (index >> 32) << 8;
        self.tiles.get_or_decode(stream, index as u32, || {
            // The images of scale 0 are only needed for their pixels.
            let image = if key.scale == 0 {
                Arc::new(self.reconstruct(key)?)
            } else {
                self.image(key)?
            };
            let (width, height) = (self.layout.tile_width(), self.layout.tile_height());
            Ok(decoded_tile(
                width,
                height,
                3,
                SampleType::U8,
                rgb(&image, width as usize * height as usize),
            ))
        })
    }

    fn cache_key(&self, kind: Kind, key: TileKey) -> Key {
        Key {
            slide: self.slide,
            kind,
            scale: key.scale,
            x: key.x,
            y: key.y,
        }
    }

    fn associated(&self, name: &str) -> Option<&header::Associated> {
        self.images
            .iter()
            .find(|(kind, _)| *kind == name)
            .map(|(_, image)| image)
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        COEFFICIENTS.remove_slide(self.slide);
    }
}

/// The block of colour `colour` of a tile's LL coefficients.
fn low_block(low: &Low, colour: usize, bw: usize, bh: usize) -> Block<'_> {
    let area = bw * bh;
    match low {
        Low::Own(coefficients) => Block {
            data: coefficients,
            offset: colour * area,
            stride: bw,
        },
        Low::Parent { image, column, row } => Block {
            data: image,
            offset: 4 * colour * area + row * bh * 2 * bw + column * bw,
            stride: 2 * bw,
        },
    }
}

/// Converts a reconstructed tile image (planes Y, Co, Cg of `pixels`
/// values) to interleaved RGB, like libisyntax: Y is taken as its absolute
/// value, then the inverse of the reversible YCoCg transform, clamped to
/// 0..=255.
fn rgb(image: &[i16], pixels: usize) -> Vec<u8> {
    let (y, rest) = image.split_at(pixels);
    let (co, cg) = rest.split_at(pixels);
    let mut out = vec![0u8; pixels * 3];
    for (((px, &y), &co), &cg) in out.as_chunks_mut::<3>().0.iter_mut().zip(y).zip(co).zip(cg) {
        *px = ycocg_to_rgb(y, co, cg);
    }
    out
}

/// One pixel's YCoCg to RGB (16-bit wrapping arithmetic, as libisyntax's
/// SIMD code; the result is clamped).
fn ycocg_to_rgb(y: i16, co: i16, cg: i16) -> [u8; 3] {
    // |Y| (i16::MIN becomes 0).
    let y = (y.unsigned_abs() & 0x7FFF) as i16;
    let t = y.wrapping_sub(cg >> 1);
    let g = t.wrapping_add(cg);
    let b = t.wrapping_sub(co >> 1);
    let r = b.wrapping_add(co);
    let clamp = |v: i16| v.clamp(0, 255) as u8;
    [clamp(r), clamp(g), clamp(b)]
}

impl RasterReader for Reader {
    fn read_rgb(&self, level: u32, _plane: Plane, rect: LevelRect, out: &mut [u8]) -> Result<()> {
        let Some(&offset) = self.offsets.get(level as usize) else {
            return Err(Error::InvalidLevel(level, self.layout.scales - 1));
        };
        let (tw, th) = (
            u64::from(self.layout.tile_width()),
            u64::from(self.layout.tile_height()),
        );
        let (columns, rows) = self.layout.grid(level);
        // The rectangle in the tile grid (exclusive ends).
        let (left, top) = (rect.x + offset, rect.y + offset);
        let (right, bottom) = (rect.right() + offset, rect.bottom() + offset);
        for row in (top / th)..bottom.div_ceil(th).min(rows) {
            for column in (left / tw)..right.div_ceil(tw).min(columns) {
                let key = TileKey {
                    scale: level,
                    x: column as u32,
                    y: row as u32,
                };
                if !self.layout.exists(key) {
                    continue; // no image data
                }
                let tile = self.rgb_tile(key)?;
                blit_rgb(
                    &tile,
                    (column * tw) as i64 - offset as i64,
                    (row * th) as i64 - offset as i64,
                    rect,
                    out,
                );
            }
        }
        Ok(())
    }

    fn read_associated_image(&self, name: &str) -> Result<RgbaImageData> {
        let image = self
            .associated(name)
            .ok_or_else(|| Error::AssociatedImageNotFound(name.to_string()))?;
        let decoded = jpeg::decode(&image.jpeg, JpegColour::Auto).map_err(|reason| {
            Error::InvalidFormat(format!("{}: {name} image: {reason}", self.name))
        })?;
        let mut pixels = Vec::with_capacity(decoded.width as usize * decoded.height as usize * 4);
        match decoded.components {
            1 => {
                for &v in &decoded.pixels {
                    pixels.extend_from_slice(&[v, v, v, 255]);
                }
            }
            _ => {
                for px in decoded.pixels.chunks_exact(usize::from(decoded.components)) {
                    pixels.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
            }
        }
        Ok(RgbaImageData {
            width: decoded.width as usize,
            height: decoded.height as usize,
            pixels,
        })
    }

    fn icc_profile(&self) -> Result<Option<Vec<u8>>> {
        Ok(self.icc_profile.clone())
    }

    fn associated_image_icc_profile(&self, name: &str) -> Result<Option<Vec<u8>>> {
        Ok(self
            .associated(name)
            .and_then(|image| image.icc_profile.clone()))
    }
}
