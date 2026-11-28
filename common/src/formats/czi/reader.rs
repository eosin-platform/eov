//! Reads rectangles of a CZI's levels: gathers the subblocks of the level,
//! channel, plane and time point that a rectangle touches, decodes them
//! (compressed ones whole, through eov's cache of decoded tiles;
//! uncompressed ones only the rows needed, straight from the file) and
//! places them in drawing order, resampled (nearest neighbour) when their
//! stored size does not match the level exactly.

use super::associated::{self, Associated};
use super::decode::{self, Compression, Target};
use super::layout::{Block, Layout, StreamKey, level_extent, source_index};
use super::zisraw::{self, Container, SubblockData};
use crate::formats::raster::{LevelRect, Plane, RasterReader, TileCache, decoded_tile};
use crate::imaging::RgbaImageData;
use crate::ome_tiff::codec::DecodedChunk;
use crate::ome_tiff::tiff::PositionalFile;
use crate::{Error, Result};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// A block placed on a level: the level pixels it covers.
#[derive(Debug, Clone, Copy)]
struct Placed {
    block: u32,
    rank: u32,
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
}

/// The blocks of one level, channel, plane and time point, by top edge.
#[derive(Debug, Default)]
struct Stream {
    tiles: Vec<Placed>,
    max_height: i64,
}

impl Stream {
    /// The blocks that touch `rect`, in drawing order.
    fn touching(&self, rect: LevelRect) -> Vec<Placed> {
        let (left, top) = (rect.x as i64, rect.y as i64);
        let (right, bottom) = (rect.right() as i64, rect.bottom() as i64);
        // A tile reaches at most `max_height` below its top.
        let start = self
            .tiles
            .partition_point(|tile| tile.y0.saturating_add(self.max_height) <= top);
        let mut found: Vec<Placed> = self.tiles[start..]
            .iter()
            .take_while(|tile| tile.y0 < bottom)
            .filter(|tile| tile.y1 > top && tile.x0 < right && tile.x1 > left)
            .copied()
            .collect();
        found.sort_by_key(|tile| tile.rank);
        found
    }
}

/// For the level pixels of one axis of a rectangle that a block covers:
/// the first one (offset in the rectangle) and the stored pixel of each.
struct AxisMap {
    first: usize,
    sources: Vec<u32>,
}

impl AxisMap {
    fn new(
        origin: i64,
        factor: u32,
        span: zisraw::Span,
        extent: (i64, i64),
        start: u64,
        len: u32,
    ) -> Option<Self> {
        let from = extent.0.max(start as i64);
        let to = extent.1.min(start as i64 + i64::from(len));
        (to > from).then(|| Self {
            first: (from - start as i64) as usize,
            sources: (from..to)
                .map(|d| source_index(origin, factor, span, d))
                .collect(),
        })
    }

    /// The smallest and largest stored pixel used.
    fn range(&self) -> (u32, u32) {
        let min = self.sources.iter().copied().min().unwrap_or(0);
        let max = self.sources.iter().copied().max().unwrap_or(0);
        (min, max)
    }

    /// Whether the stored pixels are consecutive.
    fn consecutive(&self) -> bool {
        self.sources.windows(2).all(|pair| pair[1] == pair[0] + 1)
    }
}

/// Decoded pixels of a block: all of it, or some rows and columns.
enum Pixels {
    Whole(Arc<DecodedChunk>),
    Part {
        data: Vec<u8>,
        width: u32,
        first_row: u32,
        first_col: u32,
    },
}

/// A view of decoded pixels: rows of `width` pixels of `samples` samples
/// of `bytes` bytes, starting at stored pixel (`first_col`, `first_row`).
struct View<'a> {
    data: &'a [u8],
    width: usize,
    first_row: u32,
    first_col: u32,
    samples: usize,
    bytes: usize,
}

impl Pixels {
    fn view(&self, target: Target) -> View<'_> {
        let samples = usize::from(target.samples);
        let bytes = target.sample_type.bytes();
        match self {
            Self::Whole(chunk) => View {
                data: &chunk.data,
                width: chunk.width as usize,
                first_row: 0,
                first_col: 0,
                samples,
                bytes,
            },
            Self::Part {
                data,
                width,
                first_row,
                first_col,
            } => View {
                data,
                width: *width as usize,
                first_row: *first_row,
                first_col: *first_col,
                samples,
                bytes,
            },
        }
    }
}

/// The reader of an open CZI.
pub(super) struct CziReader {
    file: PositionalFile,
    blocks: Vec<Block>,
    /// Where each block's data lies, once looked up.
    locations: Vec<OnceLock<SubblockData>>,
    origin: (i64, i64),
    /// Pixels of the full-resolution plane per level pixel.
    factors: Vec<u32>,
    streams: HashMap<StreamKey, Stream>,
    /// What each file channel's blocks decode to.
    targets: Vec<Target>,
    /// For each channel eov shows: the file channel and the sample.
    shown: Vec<(u32, u16)>,
    cache: TileCache,
    associated: Vec<Associated>,
}

impl CziReader {
    pub(super) fn new(
        file: PositionalFile,
        layout: Layout,
        targets: Vec<Target>,
        shown: Vec<(u32, u16)>,
        associated: Vec<Associated>,
    ) -> Self {
        let Layout {
            blocks,
            origin,
            levels,
            streams,
            ..
        } = layout;
        let streams = streams
            .into_iter()
            .map(|(key, members)| {
                let factor = levels[key.level as usize];
                let mut tiles: Vec<Placed> = members
                    .into_iter()
                    .filter_map(|index| {
                        let block = &blocks[index as usize];
                        let (x0, x1) = level_extent(origin.0, factor, block.x);
                        let (y0, y1) = level_extent(origin.1, factor, block.y);
                        (x1 > x0 && y1 > y0).then_some(Placed {
                            block: index,
                            rank: block.rank,
                            x0,
                            y0,
                            x1,
                            y1,
                        })
                    })
                    .collect();
                tiles.sort_by_key(|tile| (tile.y0, tile.rank));
                let max_height = tiles.iter().map(|t| t.y1 - t.y0).max().unwrap_or(0);
                (key, Stream { tiles, max_height })
            })
            .collect();
        let locations = (0..blocks.len()).map(|_| OnceLock::new()).collect();
        Self {
            file,
            blocks,
            locations,
            origin,
            factors: levels,
            streams,
            targets,
            shown,
            cache: TileCache::new(),
            associated,
        }
    }

    fn container(&self) -> Container<'_> {
        Container::whole(&self.file)
    }

    /// Where the data of block `index` lies.
    fn location(&self, index: usize) -> Result<SubblockData> {
        if let Some(location) = self.locations[index].get() {
            return Ok(*location);
        }
        let block = &self.blocks[index];
        let location = zisraw::subblock_data(
            &self.container(),
            block.position,
            block.pixel.code(),
            block.compression.code(),
        )?;
        Ok(*self.locations[index].get_or_init(|| location))
    }

    /// Decodes block `index` whole to `target`.
    fn decode_whole(&self, index: usize, target: Target) -> Result<DecodedChunk> {
        let block = &self.blocks[index];
        let location = self.location(index)?;
        let (width, height) = (block.x.stored, block.y.stored);
        let expected = decode::expected_bytes(block.pixel, width, height).map_err(invalid)?;
        // Compressed data larger than twice the pixels is damage.
        if location.len > (expected as u64).saturating_mul(2).saturating_add(1 << 16) {
            return Err(Error::InvalidFormat(format!(
                "{} bytes of compressed data for {width} × {height} pixels",
                location.len
            )));
        }
        let data = self.file.read_vec_at(location.offset, location.len)?;
        let stored = decode::decompress(block.compression, block.pixel, width, height, &data)
            .map_err(invalid)?;
        let pixels = width as usize * height as usize;
        let samples = decode::convert(&stored.data, stored.rgb_order, block.pixel, pixels, target)
            .map_err(invalid)?;
        Ok(decoded_tile(
            width,
            height,
            target.samples,
            target.sample_type,
            samples,
        ))
    }

    /// Reads rows `rows` and columns `cols` (inclusive) of uncompressed
    /// block `index`, converted to `target`.
    fn read_part(
        &self,
        index: usize,
        rows: (u32, u32),
        cols: (u32, u32),
        target: Target,
    ) -> Result<Pixels> {
        let block = &self.blocks[index];
        let location = self.location(index)?;
        let bpp = block.pixel.bytes_per_pixel() as u64;
        let needed = decode::pixel_bytes(block.pixel, block.x.stored, block.y.stored);
        let Some(needed) = needed.filter(|&needed| location.len >= needed) else {
            return Err(Error::InvalidFormat(format!(
                "uncompressed data is {} bytes for {} × {} {} pixels",
                location.len,
                block.x.stored,
                block.y.stored,
                block.pixel.name()
            )));
        };
        // `needed` fits, so every row and column offset below does too.
        let row_bytes = needed / u64::from(block.y.stored);
        let row_count = u64::from(rows.1 - rows.0 + 1);
        let col_count = u64::from(cols.1 - cols.0 + 1);
        // Reading whole rows is one read; reading only the columns needed is
        // one read per row. Whole rows, unless they are much more data.
        // (Rows and columns lie inside the block, so none of this exceeds
        // `needed`.)
        let exact = row_count * col_count * bpp;
        let whole = row_count * row_bytes;
        let (data, width, first_col) = if whole <= exact.saturating_mul(4).max(4 << 20) {
            let data = self.file.read_vec_at(
                location.offset + u64::from(rows.0) * row_bytes,
                row_count * row_bytes,
            )?;
            (data, block.x.stored, 0)
        } else {
            // A narrow part of wide rows: the part of each row.
            let span = (col_count * bpp) as usize;
            let mut data = Vec::new();
            data.try_reserve_exact(span * row_count as usize)
                .map_err(|_| Error::OutOfMemory(span * row_count as usize))?;
            let mut row = vec![0u8; span];
            for r in rows.0..=rows.1 {
                let at = location.offset + u64::from(r) * row_bytes + u64::from(cols.0) * bpp;
                self.file.read_exact_at(&mut row, at)?;
                data.extend_from_slice(&row);
            }
            (data, col_count as u32, cols.0)
        };
        let pixels = width as usize * row_count as usize;
        let data = decode::convert(&data, false, block.pixel, pixels, target).map_err(invalid)?;
        Ok(Pixels::Part {
            data,
            width,
            first_row: rows.0,
            first_col,
        })
    }

    /// The decoded pixels of block `index` covering stored `rows` and
    /// `cols`.
    fn pixels(
        &self,
        index: usize,
        rows: (u32, u32),
        cols: (u32, u32),
        target: Target,
    ) -> Result<Pixels> {
        if self.blocks[index].compression == Compression::None {
            return self.read_part(index, rows, cols, target);
        }
        let chunk = self
            .cache
            .get_or_decode(0, index as u32, || self.decode_whole(index, target))?;
        Ok(Pixels::Whole(chunk))
    }

    /// Calls `paste` with each block of `key` that touches `rect`, in
    /// drawing order: its decoded pixels and where they go.
    fn each_block(
        &self,
        key: StreamKey,
        rect: LevelRect,
        target: Target,
        mut paste: impl FnMut(&View, &AxisMap, &AxisMap),
    ) -> Result<()> {
        let Some(stream) = self.streams.get(&key) else {
            return Ok(());
        };
        let factor = self.factors[key.level as usize];
        for tile in stream.touching(rect) {
            let index = tile.block as usize;
            let block = &self.blocks[index];
            let cols = AxisMap::new(
                self.origin.0,
                factor,
                block.x,
                (tile.x0, tile.x1),
                rect.x,
                rect.width,
            );
            let rows = AxisMap::new(
                self.origin.1,
                factor,
                block.y,
                (tile.y0, tile.y1),
                rect.y,
                rect.height,
            );
            let (Some(cols), Some(rows)) = (cols, rows) else {
                continue;
            };
            let pixels = self
                .pixels(index, rows.range(), cols.range(), target)
                .map_err(|error| self.describe(index, error))?;
            paste(&pixels.view(target), &cols, &rows);
        }
        Ok(())
    }

    /// `error` with the block it happened in.
    fn describe(&self, index: usize, error: Error) -> Error {
        let block = &self.blocks[index];
        match error {
            Error::InvalidFormat(message) => Error::InvalidFormat(format!(
                "subblock {} at ({}, {}): {message}",
                block.entry, block.x.start, block.y.start
            )),
            other => other,
        }
    }
}

fn invalid(message: String) -> Error {
    Error::InvalidFormat(message)
}

/// Copies the 8-bit RGB pixels of `view` that `rows` and `cols` map into
/// `out`, the straight RGBA of `rect`, as opaque pixels.
fn paste_rgb(view: &View, cols: &AxisMap, rows: &AxisMap, rect: LevelRect, out: &mut [u8]) {
    let stride = rect.width as usize;
    for (r, &source_row) in rows.sources.iter().enumerate() {
        let row = (source_row - view.first_row) as usize * view.width;
        let dst_row = (rows.first + r) * stride + cols.first;
        for (c, &source_col) in cols.sources.iter().enumerate() {
            let src = (row + (source_col - view.first_col) as usize) * view.samples;
            let dst = (dst_row + c) * 4;
            out[dst..dst + 4].copy_from_slice(&[
                view.data[src],
                view.data[src + 1],
                view.data[src + 2],
                255,
            ]);
        }
    }
}

/// Copies sample `sample` of the pixels of `view` that `rows` and `cols`
/// map into `out`, the samples of `rect`.
fn paste_channel(
    view: &View,
    sample: usize,
    cols: &AxisMap,
    rows: &AxisMap,
    rect: LevelRect,
    out: &mut [u8],
) {
    let stride = rect.width as usize;
    let bytes = view.bytes;
    let straight = view.samples == 1 && cols.consecutive();
    for (r, &source_row) in rows.sources.iter().enumerate() {
        let row = (source_row - view.first_row) as usize * view.width;
        let dst_row = (rows.first + r) * stride + cols.first;
        if straight {
            let first = row + (cols.sources[0] - view.first_col) as usize;
            let len = cols.sources.len();
            out[dst_row * bytes..(dst_row + len) * bytes]
                .copy_from_slice(&view.data[first * bytes..(first + len) * bytes]);
            continue;
        }
        for (c, &source_col) in cols.sources.iter().enumerate() {
            let src =
                ((row + (source_col - view.first_col) as usize) * view.samples + sample) * bytes;
            let dst = (dst_row + c) * bytes;
            out[dst..dst + bytes].copy_from_slice(&view.data[src..src + bytes]);
        }
    }
}

impl RasterReader for CziReader {
    fn read_rgb(&self, level: u32, plane: Plane, rect: LevelRect, out: &mut [u8]) -> Result<()> {
        let key = StreamKey {
            level,
            channel: 0,
            plane: plane.z,
            time: plane.t,
        };
        let target = self.targets[0];
        self.each_block(key, rect, target, |view, cols, rows| {
            paste_rgb(view, cols, rows, rect, out);
        })
    }

    fn read_channel(
        &self,
        level: u32,
        plane: Plane,
        channel: u32,
        rect: LevelRect,
        out: &mut [u8],
    ) -> Result<()> {
        let Some(&(file_channel, sample)) = self.shown.get(channel as usize) else {
            return Err(Error::InvalidArgument(format!("channel {channel}")));
        };
        let key = StreamKey {
            level,
            channel: file_channel,
            plane: plane.z,
            time: plane.t,
        };
        let target = self.targets[file_channel as usize];
        self.each_block(key, rect, target, |view, cols, rows| {
            paste_channel(view, usize::from(sample), cols, rows, rect, out);
        })
    }

    fn read_associated_image(&self, name: &str) -> Result<RgbaImageData> {
        let image = self
            .associated
            .iter()
            .find(|image| image.name == name)
            .ok_or_else(|| Error::AssociatedImageNotFound(name.to_string()))?;
        associated::decode(&self.file, image)
    }
}
