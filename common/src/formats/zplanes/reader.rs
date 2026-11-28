//! Reads the levels of the focal planes: tiles decoded from the planes'
//! JPEGs, box-filtered for the levels OpenSlide decodes at a JPEG scale,
//! and box-filtered from the next finer level for levels a plane lacks.
//! Decoded tiles go to eov's shared cache of decoded tiles.

use super::Grid;
use crate::formats::raster::{
    LevelRect, Plane, RasterReader, TileCache, blit_rgb, decoded_tile, grid_tiles,
};
use crate::ome_tiff::codec::DecodedChunk;
use crate::ome_tiff::tiff::SampleType;
use crate::wsi::pixels;
use crate::{Error, Result};
use rayon::prelude::*;
use std::sync::Arc;

/// Source pixels a box-filtered tile is made of, at most, along each side.
const FILTER_SOURCE_SIDE: u64 = 1024;

/// How a plane's level is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Recipe {
    /// From the tiles of native level `native`, box-filtered by `scale`
    /// (1: as decoded).
    Jpeg { native: usize, scale: u32 },
    /// Box-filtered from the next finer level, in tiles of `tile` pixels.
    Filtered { tile: u32 },
}

impl Recipe {
    /// A level of `size` box-filtered from a level of `source` pixels.
    pub(super) fn filtered(source: (u64, u64), size: (u64, u64)) -> Self {
        let ratio = (source.0.div_ceil(size.0.max(1))).max(source.1.div_ceil(size.1.max(1)));
        let tile = (FILTER_SOURCE_SIDE / ratio.max(1)).clamp(16, 512);
        Recipe::Filtered { tile: tile as u32 }
    }
}

/// One focal plane's levels.
pub(super) struct ReaderPlane {
    /// The plane's Z value in the file.
    pub z: i64,
    pub natives: Vec<Option<Grid>>,
    /// One per OpenSlide level.
    pub recipes: Vec<Recipe>,
}

/// Decodes the focal planes of a Hamamatsu slide.
pub(super) struct PlaneReader {
    file_name: String,
    /// OpenSlide's levels' sizes.
    levels: Vec<(u64, u64)>,
    planes: Vec<ReaderPlane>,
    cache: TileCache,
}

/// Kinds of cached tiles.
const FULL: u64 = 1;
const SCALED: u64 = 2;
const FILTERED: u64 = 3;

/// The cache stream of tiles of `kind`: `plane`, a level (`level`), and a
/// JPEG or a row of tiles (`extra`).
fn stream(kind: u64, plane: u32, level: usize, extra: u64) -> u64 {
    kind << 62
        | (u64::from(plane) & 0xFFFF) << 46
        | (level as u64 & 0xFF) << 38
        | (extra & ((1 << 38) - 1))
}

/// `f` of every tile, on every core when there are several.
fn map_tiles<T: Send>(
    tiles: &[(u64, u64)],
    f: impl Fn(&(u64, u64)) -> Result<T> + Sync + Send,
) -> Result<Vec<T>> {
    if tiles.len() > 1 {
        tiles.par_iter().map(&f).collect()
    } else {
        tiles.iter().map(&f).collect()
    }
}

/// Whether the first tile of `grid` decodes.
pub(super) fn check(grid: &Grid) -> std::result::Result<(), String> {
    if grid.tiles_across == 0 || grid.tiles_down == 0 {
        return Err("it has no whole tiles".into());
    }
    let (index, _, _) = grid.locate(0, 0).ok_or("it has no first tile")?;
    let jpeg = grid.jpeg(index).ok_or("it has no first JPEG")?;
    jpeg.decode_first_tile().map(|_| ())
}

/// `src`, `width` × `height` RGB pixels, shrunk by `factor` (which divides
/// both) by averaging blocks.
fn shrink_rgb(src: &[u8], width: u32, height: u32, factor: u32) -> Vec<u8> {
    let (w, h, f) = (width as usize, height as usize, factor as usize);
    let (dw, dh) = (w / f, h / f);
    let area = (f * f) as u32;
    let mut sums = vec![0u32; dw * 3];
    let mut out = vec![0u8; dw * dh * 3];
    for oy in 0..dh {
        sums.fill(0);
        for y in oy * f..(oy + 1) * f {
            let row = &src[y * w * 3..(y + 1) * w * 3];
            for (x, px) in row.as_chunks::<3>().0.iter().enumerate().take(dw * f) {
                let o = (x / f) * 3;
                sums[o] += u32::from(px[0]);
                sums[o + 1] += u32::from(px[1]);
                sums[o + 2] += u32::from(px[2]);
            }
        }
        for (o, sum) in out[oy * dw * 3..(oy + 1) * dw * 3].iter_mut().zip(&sums) {
            *o = ((sum + area / 2) / area) as u8;
        }
    }
    out
}

/// Multiplies straight RGBA by its alpha, so that averaging is exact.
fn premultiply(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = u16::from(px[3]);
        if a < 255 {
            for c in &mut px[..3] {
                *c = ((u16::from(*c) * a + 127) / 255) as u8;
            }
        }
    }
}

/// Undoes [`premultiply`].
fn unpremultiply(rgba: &mut [u8]) {
    for px in rgba.as_chunks_mut::<4>().0 {
        let a = u32::from(px[3]);
        if a == 0 {
            *px = [0; 4];
        } else if a < 255 {
            for c in &mut px[..3] {
                *c = ((u32::from(*c) * 255 + a / 2) / a).min(255) as u8;
            }
        }
    }
}

impl PlaneReader {
    pub(super) fn new(
        file_name: String,
        levels: Vec<(u64, u64)>,
        planes: Vec<ReaderPlane>,
    ) -> Self {
        Self {
            file_name,
            levels,
            planes,
            cache: TileCache::new(),
        }
    }

    fn error(&self, plane: u32, level: u32, message: impl std::fmt::Display) -> Error {
        let z = self.planes.get(plane as usize).map_or(0, |plane| plane.z);
        Error::InvalidFormat(format!(
            "{}: focal plane {plane} (Z {z}), level {level}: {message}",
            self.file_name
        ))
    }

    /// Reads `rect` of `level` of `plane` from the tiles of `grid` decoded
    /// at 1/`scale`.
    #[allow(clippy::too_many_arguments)]
    fn read_tiles(
        &self,
        plane: u32,
        level: u32,
        native: usize,
        grid: &Grid,
        scale: u32,
        rect: LevelRect,
        out: &mut [u8],
    ) -> Result<()> {
        let (tile_width, tile_height) = (grid.tile_width / scale, grid.tile_height / scale);
        let tiles: Vec<(u64, u64)> = grid_tiles(rect, tile_width, tile_height)
            .filter(|&(column, row)| column < grid.tiles_across && row < grid.tiles_down)
            .collect();
        let decode = |&(column, row): &(u64, u64)| -> Result<Option<Arc<DecodedChunk>>> {
            let Some((index, local_column, local_row)) = grid.locate(column, row) else {
                return Ok(None);
            };
            let Some(jpeg) = grid.jpeg(index) else {
                return Ok(None);
            };
            let number = u64::from(local_row) * u64::from(jpeg.layout.tiles_across)
                + u64::from(local_column);
            let number = u32::try_from(number).map_err(|_| self.error(plane, level, "tile"))?;
            let full = || {
                self.cache
                    .get_or_decode(stream(FULL, plane, native, index as u64), number, || {
                        jpeg.decode_tile(local_column, local_row)
                            .map_err(|message| self.error(plane, level, message))
                    })
            };
            if scale == 1 {
                return full().map(Some);
            }
            let tile = self.cache.get_or_decode(
                stream(SCALED, plane, level as usize, index as u64),
                number,
                || {
                    let full = full()?;
                    Ok(decoded_tile(
                        tile_width,
                        tile_height,
                        3,
                        SampleType::U8,
                        shrink_rgb(&full.data, full.width, full.rows, scale),
                    ))
                },
            )?;
            Ok(Some(tile))
        };
        // Decoding is what takes time: do it on every core, then place the
        // tiles in the read.
        for (&(column, row), tile) in tiles.iter().zip(map_tiles(&tiles, decode)?) {
            if let Some(tile) = tile {
                blit_rgb(
                    &tile,
                    (column * u64::from(tile_width)) as i64,
                    (row * u64::from(tile_height)) as i64,
                    rect,
                    out,
                );
            }
        }
        Ok(())
    }

    /// Reads `rect` of `level` of `plane` box-filtered from the next finer
    /// level, in tiles of `tile` pixels.
    fn read_filtered(
        &self,
        plane: u32,
        level: u32,
        tile: u32,
        rect: LevelRect,
        out: &mut [u8],
    ) -> Result<()> {
        let index = level as usize;
        let (Some(&(width, height)), Some(&(source_width, source_height))) = (
            self.levels.get(index),
            index.checked_sub(1).and_then(|i| self.levels.get(i)),
        ) else {
            return Err(self.error(plane, level, "no finer level to filter"));
        };
        let side = u64::from(tile);
        let tiles: Vec<(u64, u64)> = grid_tiles(rect, tile, tile)
            .filter(|&(column, row)| column * side < width && row * side < height)
            .collect();
        let filter = |&(column, row): &(u64, u64)| -> Result<Arc<DecodedChunk>> {
            let (x0, y0) = (column * side, row * side);
            let (w, h) = ((width - x0).min(side), (height - y0).min(side));
            self.cache.get_or_decode(
                stream(FILTERED, plane, index, row),
                u32::try_from(column).map_err(|_| self.error(plane, level, "tile"))?,
                || {
                    // The source pixels the tile covers.
                    let sx0 = x0 * source_width / width;
                    let sy0 = y0 * source_height / height;
                    let sx1 = ((x0 + w) * source_width)
                        .div_ceil(width)
                        .clamp(sx0 + 1, source_width);
                    let sy1 = ((y0 + h) * source_height)
                        .div_ceil(height)
                        .clamp(sy0 + 1, source_height);
                    let source = LevelRect {
                        x: sx0,
                        y: sy0,
                        width: (sx1 - sx0) as u32,
                        height: (sy1 - sy0) as u32,
                    };
                    let mut buffer = pixels::try_alloc(source.pixels() * 4)?;
                    self.read_rgb(level - 1, Plane { z: plane, t: 0 }, source, &mut buffer)?;
                    premultiply(&mut buffer);
                    let mut rgba = pixels::resize_area(
                        &buffer,
                        source.width as usize,
                        source.height as usize,
                        w as usize,
                        h as usize,
                    );
                    unpremultiply(&mut rgba);
                    Ok(decoded_tile(w as u32, h as u32, 4, SampleType::U8, rgba))
                },
            )
        };
        for (&(column, row), decoded) in tiles.iter().zip(map_tiles(&tiles, filter)?) {
            let (x0, y0) = (column * side, row * side);
            blit_rgb(&decoded, x0 as i64, y0 as i64, rect, out);
        }
        Ok(())
    }
}

impl RasterReader for PlaneReader {
    fn read_rgb(&self, level: u32, plane: Plane, rect: LevelRect, out: &mut [u8]) -> Result<()> {
        let z = plane.z;
        let reader_plane = self
            .planes
            .get(z as usize)
            .ok_or_else(|| self.error(z, level, "no such plane"))?;
        match reader_plane.recipes.get(level as usize) {
            Some(&Recipe::Jpeg { native, scale }) => {
                let grid = reader_plane
                    .natives
                    .get(native)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| self.error(z, level, "no such level"))?;
                self.read_tiles(z, level, native, grid, scale, rect, out)
            }
            Some(&Recipe::Filtered { tile }) => self.read_filtered(z, level, tile, rect, out),
            None => Err(self.error(z, level, "no such level")),
        }
    }
}
