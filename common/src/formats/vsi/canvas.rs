//! Reads the images of a VSI slide, each at its place on one canvas.
//!
//! Scanners store every scanned area of a slide as an image of its own;
//! their stage positions say where they lie. Areas without data between
//! the images stay empty.

use super::ets::Ets;
use super::scanned::{ChannelSource, Slot};
use crate::channels::SampleType;
use crate::formats::raster::{
    LevelRect, Plane, RasterReader, TileCache, blit_channel, blit_rgb, grid_tiles,
};
use crate::imaging::RgbaImageData;
use crate::ome_tiff::codec::DecodedChunk;
use crate::wsi::pixels;
use crate::{Error, Result};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::Arc;

/// Undecodable tiles remembered, so they fail fast.
const MAX_BAD_TILES: usize = 4096;

/// One scanned image on the canvas.
pub(super) struct Area {
    pub ets: Ets,
    /// What each of the file's dimensions after width and height is.
    pub slots: Vec<Slot>,
    /// Where the image's top left corner lies, in level-0 pixels.
    pub x: u64,
    pub y: u64,
}

/// The part of a read that lies in an [`Area`].
struct Part {
    /// In the image's own pixels at that level.
    local: LevelRect,
    /// Where it goes in the read.
    column: usize,
    row: usize,
}

impl Area {
    /// The size of the image at `level` (of the canvas; the image's own
    /// pyramid may end before it).
    fn level_size(&self, level: u32) -> (u64, u64) {
        let (w, h) = self.ets.levels[0];
        let factor = 1u64 << level.min(32);
        (w.div_ceil(factor), h.div_ceil(factor))
    }

    /// The part of `rect` (in pixels of `level` of the canvas) that lies in
    /// the image.
    fn part(&self, level: u32, rect: LevelRect) -> Option<Part> {
        let (x, y) = (self.x >> level, self.y >> level);
        let (w, h) = self.level_size(level);
        let left = rect.x.max(x);
        let top = rect.y.max(y);
        let right = rect.right().min(x + w);
        let bottom = rect.bottom().min(y + h);
        if right <= left || bottom <= top {
            return None;
        }
        Some(Part {
            local: LevelRect {
                x: left - x,
                y: top - y,
                width: (right - left) as u32,
                height: (bottom - top) as u32,
            },
            column: (left - rect.x) as usize,
            row: (top - rect.y) as usize,
        })
    }

    /// The plane of the image at `plane` and channel `channel`.
    fn plane(&self, plane: Plane, channel: u32) -> Result<u32> {
        let mut coordinates = [0u32; 16];
        let count = self.slots.len().min(coordinates.len());
        for (coordinate, slot) in coordinates.iter_mut().zip(&self.slots) {
            *coordinate = match slot {
                Slot::Z => plane.z,
                Slot::Channel => channel,
                Slot::Time => plane.t,
                Slot::Single => 0,
            };
        }
        self.ets.plane(&coordinates[..count]).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "focal plane {}, time point {}, channel {channel} is outside the image",
                plane.z, plane.t
            ))
        })
    }
}

/// What a read asks for.
#[derive(Clone, Copy)]
enum Target {
    Rgb,
    Channel(u32),
}

/// An associated image: a level of a pyramid.
pub(super) struct Associated {
    pub name: &'static str,
    pub ets: Arc<Ets>,
    pub level: usize,
}

/// The reader of a VSI slide.
pub(super) struct VsiReader {
    pub areas: Vec<Area>,
    pub sample_type: SampleType,
    /// For channel slides, where the channels are.
    pub source: Option<ChannelSource>,
    pub associated: Vec<Associated>,
    cache: TileCache,
    /// Tiles that failed to decode (area, tile), with the reason.
    bad: Mutex<HashMap<(u32, u32), String>>,
}

impl VsiReader {
    pub(super) fn new(
        areas: Vec<Area>,
        sample_type: SampleType,
        source: Option<ChannelSource>,
        associated: Vec<Associated>,
    ) -> Self {
        Self {
            areas,
            sample_type,
            source,
            associated,
            cache: TileCache::new(),
            bad: Mutex::new(HashMap::new()),
        }
    }

    fn pixel_bytes(&self, target: Target) -> usize {
        match target {
            Target::Rgb => 4,
            Target::Channel(_) => self.sample_type.bytes(),
        }
    }

    fn read(
        &self,
        level: u32,
        plane: Plane,
        target: Target,
        rect: LevelRect,
        out: &mut [u8],
    ) -> Result<()> {
        let bytes = self.pixel_bytes(target);
        for (index, area) in self.areas.iter().enumerate() {
            let Some(part) = area.part(level, rect) else {
                continue;
            };
            if part.local.width == rect.width && part.local.height == rect.height {
                // The whole read lies in this image.
                self.read_area(index, level, plane, target, part.local, out)?;
                continue;
            }
            let mut pixels = pixels::try_alloc(part.local.pixels() * bytes)?;
            self.read_area(index, level, plane, target, part.local, &mut pixels)?;
            let row_bytes = part.local.width as usize * bytes;
            for (r, row) in pixels.chunks_exact(row_bytes).enumerate() {
                let at = ((part.row + r) * rect.width as usize + part.column) * bytes;
                out[at..at + row_bytes].copy_from_slice(row);
            }
        }
        Ok(())
    }

    /// Reads `rect` (in pixels of `level`) of an image, or the same rectangle
    /// averaged from its smallest level when its pyramid ends before `level`.
    fn read_area(
        &self,
        index: usize,
        level: u32,
        plane: Plane,
        target: Target,
        rect: LevelRect,
        out: &mut [u8],
    ) -> Result<()> {
        let area = &self.areas[index];
        let last = area.ets.levels.len() as u32 - 1;
        if level <= last {
            return self.read_tiles(index, level, plane, target, rect, out);
        }
        let factor = 1u64 << (level - last);
        let (w, h) = area.ets.levels[last as usize];
        let x = rect.x.saturating_mul(factor);
        let y = rect.y.saturating_mul(factor);
        let right = rect.right().saturating_mul(factor).min(w);
        let bottom = rect.bottom().saturating_mul(factor).min(h);
        if right <= x || bottom <= y {
            return Ok(());
        }
        let source = LevelRect {
            x,
            y,
            width: (right - x) as u32,
            height: (bottom - y) as u32,
        };
        let bytes = self.pixel_bytes(target);
        let mut data = pixels::try_alloc(source.pixels() * bytes)?;
        self.read_tiles(index, last, plane, target, source, &mut data)?;
        match target {
            Target::Rgb => average_rgba(&data, source, factor, rect, out),
            Target::Channel(_) => {
                average_samples(&data, self.sample_type, source, factor, rect, out)
            }
        }
        Ok(())
    }

    /// Reads `rect` of a level of the image's own pyramid from its tiles.
    fn read_tiles(
        &self,
        index: usize,
        level: u32,
        plane: Plane,
        target: Target,
        rect: LevelRect,
        out: &mut [u8],
    ) -> Result<()> {
        let area = &self.areas[index];
        let format = area.ets.format;
        let (plane, sample) = match (target, self.source) {
            (Target::Rgb, _) => (area.plane(plane, 0)?, 0),
            (Target::Channel(channel), Some(ChannelSource::Samples)) => {
                (area.plane(plane, 0)?, channel as usize)
            }
            (Target::Channel(channel), _) => (area.plane(plane, channel)?, 0),
        };
        for (column, row) in grid_tiles(rect, format.width, format.height) {
            let Some(tile) = area.ets.find(level, plane, column, row) else {
                continue;
            };
            let tile = self.tile(index, tile, level, column, row)?;
            let x = (column * u64::from(format.width)) as i64;
            let y = (row * u64::from(format.height)) as i64;
            match target {
                Target::Rgb => blit_rgb(&tile, x, y, rect, out),
                Target::Channel(_) => blit_channel(&tile, sample, x, y, rect, out),
            }
        }
        Ok(())
    }

    /// Tile `tile` of image `index` (at `column`, `row` of `level`), decoded.
    fn tile(
        &self,
        index: usize,
        tile: u32,
        level: u32,
        column: u64,
        row: u64,
    ) -> Result<Arc<DecodedChunk>> {
        let ets = &self.areas[index].ets;
        let format = ets.format;
        let failure = |message: String| Error::ReadTile {
            level,
            x: column * u64::from(format.width),
            y: row * u64::from(format.height),
            message: format!("{}: {message}", ets.name()),
        };
        let key = (index as u32, tile);
        if let Some(message) = self.bad.lock().get(&key) {
            return Err(failure(message.clone()));
        }
        self.cache.get_or_decode(index as u64, tile, || {
            let data = ets.read_tile(tile).map_err(|error| {
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::InvalidData
                ) {
                    // The tile lies past the end of the file: damaged.
                    self.remember(key, error.to_string());
                    failure(error.to_string())
                } else {
                    Error::Io(error)
                }
            })?;
            format.decode(&data).map_err(|message| {
                self.remember(key, message.clone());
                failure(message)
            })
        })
    }

    fn remember(&self, key: (u32, u32), message: String) {
        let mut bad = self.bad.lock();
        if bad.len() >= MAX_BAD_TILES {
            bad.clear();
        }
        bad.insert(key, message);
    }
}

impl RasterReader for VsiReader {
    fn read_rgb(&self, level: u32, plane: Plane, rect: LevelRect, out: &mut [u8]) -> Result<()> {
        self.read(level, plane, Target::Rgb, rect, out)
    }

    fn read_channel(
        &self,
        level: u32,
        plane: Plane,
        channel: u32,
        rect: LevelRect,
        out: &mut [u8],
    ) -> Result<()> {
        self.read(level, plane, Target::Channel(channel), rect, out)
    }

    fn read_associated_image(&self, name: &str) -> Result<RgbaImageData> {
        let image = self
            .associated
            .iter()
            .find(|image| image.name == name)
            .ok_or_else(|| Error::AssociatedImageNotFound(name.to_string()))?;
        let ets = &image.ets;
        let (width, height) = ets.levels[image.level];
        let rect = LevelRect {
            x: 0,
            y: 0,
            width: width as u32,
            height: height as u32,
        };
        let mut pixels = pixels::try_alloc(rect.pixels() * 4)?;
        let plane = ets
            .plane(&vec![0; ets.extra.len()])
            .ok_or_else(|| Error::InvalidFormat(format!("{}: no first plane", ets.name())))?;
        let format = ets.format;
        for (column, row) in grid_tiles(rect, format.width, format.height) {
            let Some(tile) = ets.find(image.level as u32, plane, column, row) else {
                continue;
            };
            let data = ets.read_tile(tile)?;
            let tile = format.decode(&data).map_err(|message| {
                Error::InvalidFormat(format!("{} ({name} image): {message}", ets.name()))
            })?;
            blit_rgb(
                &tile,
                (column * u64::from(format.width)) as i64,
                (row * u64::from(format.height)) as i64,
                rect,
                &mut pixels,
            );
        }
        Ok(RgbaImageData {
            width: width as usize,
            height: height as usize,
            pixels,
        })
    }
}

/// Averages `factor` × `factor` blocks of the straight RGBA pixels of
/// `source` into `out`, the pixels of `target` (in the coarser level's
/// pixels). Pixels without data do not count.
fn average_rgba(data: &[u8], source: LevelRect, factor: u64, target: LevelRect, out: &mut [u8]) {
    let sw = source.width as usize;
    let sh = source.height as usize;
    let f = factor as usize;
    for oy in 0..target.height as usize {
        for ox in 0..target.width as usize {
            // Blocks start at target positions scaled up, relative to the
            // source rectangle.
            let x0 = (target.x + ox as u64) * factor - source.x;
            let y0 = (target.y + oy as u64) * factor - source.y;
            let (mut rgb, mut alpha) = ([0u64; 3], 0u64);
            let mut count = 0u64;
            for y in y0 as usize..(y0 as usize + f).min(sh) {
                for x in x0 as usize..(x0 as usize + f).min(sw) {
                    let px = &data[(y * sw + x) * 4..(y * sw + x) * 4 + 4];
                    let a = u64::from(px[3]);
                    for (sum, &c) in rgb.iter_mut().zip(px) {
                        *sum += u64::from(c) * a;
                    }
                    alpha += a;
                    count += 1;
                }
            }
            let at = (oy * target.width as usize + ox) * 4;
            let Some(dst) = out.get_mut(at..at + 4) else {
                return;
            };
            if count == 0 || alpha == 0 {
                continue;
            }
            for (d, sum) in dst.iter_mut().zip(rgb) {
                *d = ((sum + alpha / 2) / alpha) as u8;
            }
            dst[3] = ((alpha + count / 2) / count) as u8;
        }
    }
}

/// Averages `factor` × `factor` blocks of `source`'s samples into `out`,
/// the samples of `target`.
fn average_samples(
    data: &[u8],
    sample_type: SampleType,
    source: LevelRect,
    factor: u64,
    target: LevelRect,
    out: &mut [u8],
) {
    macro_rules! run {
        ($ty:ty, $from:expr) => {{
            let size = std::mem::size_of::<$ty>();
            let sw = source.width as usize;
            let sh = source.height as usize;
            let f = factor as usize;
            for oy in 0..target.height as usize {
                for ox in 0..target.width as usize {
                    let x0 = ((target.x + ox as u64) * factor - source.x) as usize;
                    let y0 = ((target.y + oy as u64) * factor - source.y) as usize;
                    let mut sum = 0f64;
                    let mut count = 0u32;
                    for y in y0..(y0 + f).min(sh) {
                        for x in x0..(x0 + f).min(sw) {
                            let i = (y * sw + x) * size;
                            let bytes: [u8; std::mem::size_of::<$ty>()] =
                                data[i..i + size].try_into().expect("sample size");
                            sum += f64::from(<$ty>::from_ne_bytes(bytes));
                            count += 1;
                        }
                    }
                    if count > 0 {
                        let value: $ty = $from(sum / f64::from(count));
                        let at = (oy * target.width as usize + ox) * size;
                        if let Some(dst) = out.get_mut(at..at + size) {
                            dst.copy_from_slice(&value.to_ne_bytes());
                        }
                    }
                }
            }
        }};
    }
    match sample_type {
        SampleType::U8 => run!(u8, |v: f64| v.round() as u8),
        SampleType::I8 => run!(i8, |v: f64| v.round() as i8),
        SampleType::U16 => run!(u16, |v: f64| v.round() as u16),
        SampleType::I16 => run!(i16, |v: f64| v.round() as i16),
        SampleType::U32 => run!(u32, |v: f64| v.round() as u32),
        SampleType::I32 => run!(i32, |v: f64| v.round() as i32),
        SampleType::F32 => run!(f32, |v: f64| v as f32),
        SampleType::F64 => run!(f64, |v: f64| v),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_average_and_leave_gaps_empty() {
        // 4 × 2 RGBA pixels → 2 × 1 with factor 2.
        let mut data = Vec::new();
        for x in 0..8u8 {
            let alpha = if x < 6 { 255 } else { 0 };
            data.extend_from_slice(&[x * 10, 0, 0, alpha]);
        }
        let source = LevelRect {
            x: 0,
            y: 0,
            width: 4,
            height: 2,
        };
        let target = LevelRect {
            x: 0,
            y: 0,
            width: 2,
            height: 1,
        };
        let mut out = vec![9u8; 8];
        average_rgba(&data, source, 2, target, &mut out);
        // Left block: values 0, 10, 40, 50 (opaque) average 25.
        assert_eq!(&out[..4], &[25, 0, 0, 255]);
        // Right block: 20, 30 opaque (rows 0) and transparent pixels.
        assert_eq!(&out[4..8], &[25, 0, 0, 128]);

        let samples: Vec<u8> = [1u16, 3, 5, 7, 2, 4, 6, 8]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        let mut out = vec![0u8; 4];
        average_samples(&samples, SampleType::U16, source, 2, target, &mut out);
        let values: Vec<u16> = out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_ne_bytes(*b))
            .collect();
        assert_eq!(
            values,
            vec![3, 7],
            "(1+3+2+4)/4 = 2.5 → 3 (rounded), (5+7+6+8)/4 = 6.5 → 7"
        );
    }
}
