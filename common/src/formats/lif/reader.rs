//! Reads the samples of a LIF image in tiles of eov's own and computes the
//! coarser levels LIF does not store.
//!
//! LIF images are raw samples, so a tile is read row by row with
//! positional reads, straight from the memory block: never the whole image.
//! Every level is cut into [`TILE`] × [`TILE`] tiles, which go to eov's
//! cache of decoded tiles ([`TileCache`]); a tile that no field of a mosaic
//! covers is remembered as empty.
//!
//! # Reads
//!
//! The pieces of rows a tile needs are gathered and read together when
//! little lies between them ([`GAP_BYTES`]): a positional read costs about
//! as much as reading that many bytes, on disks and network shares. Batches
//! are bounded in memory ([`MAX_READ_BYTES`], [`MAX_PARTS`]). The rows of
//! large tiles are computed by several threads, which also keeps several
//! reads in flight.
//!
//! # Coarser levels
//!
//! Level `k` halves the size `k` times (downsample `2^k`). Its tiles are
//! computed from the full-resolution samples, not from the level below: a
//! pixel of level `k` is the mean of a `2^k` × `2^k` block of the canvas,
//! taken over every column of [`SAMPLED_ROWS`] evenly spaced rows of the
//! block (all its rows when it has no more). A tile of level `k` therefore
//! reads about `SAMPLED_ROWS / 2^k` of the samples under it: levels 1 and 2
//! are exact box filters, and the overview of a large tile scan reads a few
//! percent of the image instead of all of it, every time the focal plane
//! or time point changes. (Filtering the level below instead would read
//! every sample once per plane: 5 GB for a 50,000 × 50,000 16-bit channel,
//! where the overview here reads 1/64 of it.) The sampled rows can alias
//! fine horizontal structure at strong downsampling; noise is still
//! averaged over `SAMPLED_ROWS · 2^k` samples.
//!
//! Mosaic tiles are pasted at their places, later ones over earlier ones;
//! only the visible part of each is read. Pixels no tile covers hold no
//! data: 0 in channels, transparent in colour images (coarser levels make
//! partly covered pixels partly transparent).

use super::layout::{Layout, Placement};
use crate::channels::SampleType;
use crate::formats::raster::{
    LevelRect, Plane, RasterReader, TileCache, blit_channel, blit_rgb, decoded_tile, grid_tiles,
};
use crate::ome_tiff::codec::DecodedChunk;
use crate::ome_tiff::tiff::PositionalFile;
use crate::{Error, Result};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// Side of eov's tiles, at every level.
pub(super) const TILE: u32 = 512;

/// Rows of a block of a coarser level that are averaged: all of them when
/// the block has no more, else this many, evenly spaced.
pub(super) const SAMPLED_ROWS: u64 = 4;

/// Longest piece of a row read as one part.
const PART_BYTES: u64 = 1 << 20;

/// Largest gap between two parts that are read together (the bytes between
/// them are read and dropped): about what a separate request costs, on a
/// disk or a network share.
const GAP_BYTES: u64 = 64 << 10;

/// Most bytes read at once.
const MAX_READ_BYTES: u64 = 4 << 20;

/// Most parts of rows gathered before they are read (bounds the memory
/// a mosaic with many small pieces of rows needs).
const MAX_PARTS: usize = 8192;

/// Output rows computed by one task (tiles of more rows are computed by
/// several threads).
const TASK_ROWS: usize = 64;

/// What a tile holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    /// One channel's samples.
    Channel(usize),
    /// The straight RGBA of a colour image, from these channels.
    Rgb([usize; 3]),
}

/// The pixel sizes of the levels: level `k` has downsample `2^k`.
pub(super) fn level_sizes(width: u64, height: u64) -> Vec<(u64, u64)> {
    let mut sizes = vec![(width, height)];
    let mut shift = 0;
    while let Some(&(w, h)) = sizes.last()
        && w.max(h) > u64::from(TILE)
        && shift < 40
    {
        shift += 1;
        sizes.push((width.div_ceil(1 << shift), height.div_ceil(1 << shift)));
    }
    sizes
}

/// A sample type as stored (little-endian) and as eov holds it
/// (native-endian).
trait Sample: Copy {
    const BYTES: usize;
    /// The sample at the start of `bytes`.
    fn read_le(bytes: &[u8]) -> Self;
    /// The mean `value`, rounded for integers (which are in range: they
    /// are means of samples of this type).
    fn from_mean(value: f64) -> Self;
    fn write_ne(self, out: &mut [u8]);
    /// The sum of `n` samples `stride` bytes apart, and how many of them
    /// count (NaN and infinite floats do not).
    fn sum_le(bytes: &[u8], stride: usize, n: usize) -> (f64, u32);

    /// Copies `n` samples `stride` bytes apart to samples `out_stride`
    /// bytes apart.
    fn copy_le(bytes: &[u8], stride: usize, n: usize, out: &mut [u8], out_stride: usize) {
        if cfg!(target_endian = "little") && stride == Self::BYTES && out_stride == Self::BYTES {
            let len = n * Self::BYTES;
            out[..len].copy_from_slice(&bytes[..len]);
            return;
        }
        for i in 0..n {
            Self::read_le(&bytes[i * stride..]).write_ne(&mut out[i * out_stride..]);
        }
    }
}

macro_rules! integer_sample {
    ($ty:ty) => {
        impl Sample for $ty {
            const BYTES: usize = std::mem::size_of::<$ty>();

            #[inline]
            fn read_le(bytes: &[u8]) -> Self {
                let mut raw = [0u8; std::mem::size_of::<$ty>()];
                raw.copy_from_slice(&bytes[..std::mem::size_of::<$ty>()]);
                <$ty>::from_le_bytes(raw)
            }

            #[inline]
            fn from_mean(value: f64) -> Self {
                value.round() as $ty
            }

            #[inline]
            fn write_ne(self, out: &mut [u8]) {
                out[..std::mem::size_of::<$ty>()].copy_from_slice(&self.to_ne_bytes());
            }

            #[inline]
            fn sum_le(bytes: &[u8], stride: usize, n: usize) -> (f64, u32) {
                let mut total = 0u64;
                if stride == Self::BYTES {
                    for sample in bytes[..n * Self::BYTES].chunks_exact(Self::BYTES) {
                        total += u64::from(Self::read_le(sample));
                    }
                } else {
                    for i in 0..n {
                        total += u64::from(Self::read_le(&bytes[i * stride..]));
                    }
                }
                (total as f64, n as u32)
            }
        }
    };
}

integer_sample!(u8);
integer_sample!(u16);
integer_sample!(u32);

macro_rules! float_sample {
    ($ty:ty) => {
        impl Sample for $ty {
            const BYTES: usize = std::mem::size_of::<$ty>();

            #[inline]
            fn read_le(bytes: &[u8]) -> Self {
                let mut raw = [0u8; std::mem::size_of::<$ty>()];
                raw.copy_from_slice(&bytes[..std::mem::size_of::<$ty>()]);
                <$ty>::from_le_bytes(raw)
            }

            #[inline]
            fn from_mean(value: f64) -> Self {
                value as $ty
            }

            #[inline]
            fn write_ne(self, out: &mut [u8]) {
                out[..std::mem::size_of::<$ty>()].copy_from_slice(&self.to_ne_bytes());
            }

            #[inline]
            fn sum_le(bytes: &[u8], stride: usize, n: usize) -> (f64, u32) {
                let (mut total, mut count) = (0f64, 0u32);
                for i in 0..n {
                    let value = f64::from(Self::read_le(&bytes[i * stride..]));
                    if value.is_finite() {
                        total += value;
                        count += 1;
                    }
                }
                (total, count)
            }
        }
    };
}

float_sample!(f32);
float_sample!(f64);

/// Channels read with one positional read per run: their samples are
/// interleaved in each pixel. `members` are (slot in the tile, offset of
/// the channel's sample from the group's first byte).
struct ReadGroup {
    base: u64,
    members: Vec<(usize, u64)>,
    /// Bytes of the last pixel's samples, from the group's first byte.
    tail: u64,
}

/// A visible part of a canvas row: `len` pixels from canvas column `x`,
/// shown by the field `placement`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Run {
    x: u64,
    len: u64,
    placement: usize,
}

/// A piece of a row to read: `pixels` pixels from canvas column `first`,
/// whose samples are `len` bytes at `offset` (from the memory block's
/// data), for output row `row` of the task.
#[derive(Debug, Clone, Copy)]
struct Part {
    offset: u64,
    len: usize,
    first: u64,
    pixels: usize,
    row: usize,
}

/// Adds the samples of a run (`pixels` of them, `stride` bytes apart, the
/// first at canvas column `start` relative to the tile's left edge) to the
/// sums and counts of the tile's columns: `2^shift` canvas columns each.
/// `layout` is the channels of a pixel and the slot of this one.
#[allow(clippy::too_many_arguments)]
fn accumulate<T: Sample>(
    part: &[u8],
    stride: usize,
    pixels: usize,
    start: u64,
    shift: u32,
    layout: (usize, usize),
    sums: &mut [f64],
    counts: &mut [u32],
) {
    let (channels, slot) = layout;
    let mut i = 0usize;
    while i < pixels {
        let column = (start + i as u64) >> shift;
        let column_end = ((column + 1) << shift) - start;
        let n = usize::try_from(column_end)
            .unwrap_or(usize::MAX)
            .min(pixels)
            - i;
        let (sum, count) = T::sum_le(&part[i * stride..], stride, n);
        let at = column as usize * channels + slot;
        sums[at] += sum;
        counts[at] += count;
        i += n;
    }
}

/// A tile being computed: the canvas rectangle under it, and what is read
/// for it.
struct Job<'a> {
    plane: Plane,
    groups: &'a [ReadGroup],
    /// The fields that overlap the tile, in the order of the file.
    fields: &'a [usize],
    /// Levels of downsampling: each output pixel covers `2^shift` canvas
    /// columns and rows.
    shift: u32,
    /// RGBA output of red, green and blue (one of three channels, and
    /// opacity); one channel otherwise.
    rgb: bool,
    /// The canvas rectangle under the tile (within the canvas).
    x0: u64,
    x1: u64,
    y0: u64,
    y1: u64,
    /// Output pixels per row, and rows.
    width: usize,
    rows: usize,
}

impl Job<'_> {
    fn channels(&self) -> usize {
        if self.rgb { 3 } else { 1 }
    }

    fn pixel_bytes<T: Sample>(&self) -> usize {
        if self.rgb { 4 } else { T::BYTES }
    }

    /// The canvas rows that output row `row` averages: those of its block,
    /// or [`SAMPLED_ROWS`] evenly spaced ones.
    fn sampled_rows(&self, row: usize) -> impl Iterator<Item = u64> {
        let block = 1u64 << self.shift;
        let top = self.y0 + row as u64 * block;
        let height = (top + block).min(self.y1) - top;
        let wanted = height.min(SAMPLED_ROWS);
        (0..wanted).map(move |s| {
            if height <= SAMPLED_ROWS {
                top + s
            } else {
                top + (2 * s + 1) * height / (2 * SAMPLED_ROWS)
            }
        })
    }
}

/// The LIF image a slide shows.
pub(super) struct LifReader {
    file: PositionalFile,
    /// File offset of the image's memory block data.
    data: u64,
    layout: Layout,
    levels: Vec<(u64, u64)>,
    cache: TileCache,
}

impl LifReader {
    /// A reader of `layout`'s samples in the memory block at `data`. The
    /// caller has checked that the block holds `layout.bytes_needed` bytes.
    pub(super) fn new(file: PositionalFile, data: u64, layout: Layout) -> Self {
        let levels = level_sizes(layout.width, layout.height);
        Self {
            file,
            data,
            layout,
            levels,
            cache: TileCache::new(),
        }
    }

    pub(super) fn levels(&self) -> &[(u64, u64)] {
        &self.levels
    }

    /// The cache stream of a level, plane and target.
    fn stream(&self, level: usize, plane: Plane, target: Target) -> u64 {
        let plane_index = u64::from(plane.t) * u64::from(self.layout.z.count) + u64::from(plane.z);
        let code = match target {
            Target::Channel(channel) => channel as u64,
            Target::Rgb(_) => 0xFFFF,
        };
        ((level as u64) << 48) | (plane_index << 16) | code
    }

    fn check(&self, level: u32, plane: Plane, rect: LevelRect) -> Result<usize> {
        let level = level as usize;
        let Some(&(width, height)) = self.levels.get(level) else {
            return Err(Error::InvalidArgument(format!("level {level}")));
        };
        if plane.z >= self.layout.z.count || plane.t >= self.layout.t.count {
            return Err(Error::InvalidArgument(format!(
                "focal plane {} at time point {}",
                plane.z, plane.t
            )));
        }
        if rect.right() > width || rect.bottom() > height {
            return Err(Error::InvalidArgument(format!(
                "a {} × {} read at ({}, {}) of a {width} × {height} level",
                rect.width, rect.height, rect.x, rect.y
            )));
        }
        Ok(level)
    }

    /// Tile (`column`, `row`) of `level`, from the cache or computed.
    fn tile(
        &self,
        level: usize,
        plane: Plane,
        target: Target,
        column: u64,
        row: u64,
    ) -> Result<std::sync::Arc<DecodedChunk>> {
        let (width, _) = self.levels[level];
        let columns = width.div_ceil(u64::from(TILE));
        let index = u32::try_from(row * columns + column)
            .map_err(|_| Error::InvalidArgument(format!("tile {column}, {row}")))?;
        self.cache
            .get_or_decode(self.stream(level, plane, target), index, || {
                self.compute_tile(level, plane, target, column, row)
            })
    }

    /// The channels a target reads, in tile order, grouped by reads.
    fn read_groups(&self, target: Target) -> Vec<ReadGroup> {
        let channels: Vec<usize> = match target {
            Target::Channel(channel) => vec![channel],
            Target::Rgb(order) => order.to_vec(),
        };
        let mut by_base: Vec<(u64, usize)> = channels
            .iter()
            .enumerate()
            .map(|(slot, &channel)| (self.layout.channels[channel].base, slot))
            .collect();
        by_base.sort_unstable();
        let bytes = self.layout.sample_bytes as u64;
        let mut groups: Vec<ReadGroup> = Vec::new();
        for (base, slot) in by_base {
            match groups.last_mut() {
                Some(group) if base - group.base < self.layout.x_inc => {
                    group.members.push((slot, base - group.base));
                    group.tail = group.tail.max(base - group.base + bytes);
                }
                _ => groups.push(ReadGroup {
                    base,
                    members: vec![(slot, 0)],
                    tail: bytes,
                }),
            }
        }
        groups
    }

    /// The fields that overlap the canvas rectangle `x0..x1` × `y0..y1`,
    /// in the order of the file.
    fn fields_in(&self, x0: u64, x1: u64, y0: u64, y1: u64) -> Vec<usize> {
        let (fw, fh) = (self.layout.field_width, self.layout.field_height);
        self.layout
            .placements
            .iter()
            .enumerate()
            .filter(|(_, p)| p.x < x1 && p.x + fw > x0 && p.y < y1 && p.y + fh > y0)
            .map(|(index, _)| index)
            .collect()
    }

    /// The visible parts of canvas row `y` between `x0` and `x1`: each
    /// pixel is shown by the last field that covers it.
    fn runs(&self, fields: &[usize], y: u64, x0: u64, x1: u64, runs: &mut Vec<Run>) {
        runs.clear();
        let (fw, fh) = (self.layout.field_width, self.layout.field_height);
        if let [only] = fields {
            // No tile to cover another.
            let p = &self.layout.placements[*only];
            let (start, end) = (p.x.max(x0), (p.x + fw).min(x1));
            if y >= p.y && y < p.y + fh && start < end {
                runs.push(Run {
                    x: start,
                    len: end - start,
                    placement: *only,
                });
            }
            return;
        }
        // The columns the fields seen so far cover: start → end, disjoint.
        let mut covered: BTreeMap<u64, u64> = BTreeMap::new();
        for &index in fields.iter().rev() {
            let p = &self.layout.placements[index];
            if y < p.y || y >= p.y + fh {
                continue;
            }
            let (start, end) = (p.x.max(x0), (p.x + fw).min(x1));
            if start >= end {
                continue;
            }
            // Intervals that touch [start, end] are joined to it; the gaps
            // between them are visible.
            let mut cursor = start;
            let (mut low, mut high) = (start, end);
            let mut joined = Vec::new();
            if let Some((&a, &b)) = covered.range(..start).next_back()
                && b >= start
            {
                low = a;
                high = high.max(b);
                cursor = cursor.max(b.min(end));
                joined.push(a);
            }
            for (&a, &b) in covered.range(start..=end) {
                if a > cursor && cursor < end {
                    runs.push(Run {
                        x: cursor,
                        len: a.min(end) - cursor,
                        placement: index,
                    });
                }
                cursor = cursor.max(b);
                high = high.max(b);
                joined.push(a);
            }
            if cursor < end {
                runs.push(Run {
                    x: cursor,
                    len: end - cursor,
                    placement: index,
                });
            }
            for a in joined {
                covered.remove(&a);
            }
            covered.insert(low, high);
            if covered.len() == 1 && covered.first_key_value() == Some((&x0, &x1)) {
                break;
            }
        }
    }

    /// Adds the parts of canvas row `y` (for output row `row`) that `group`
    /// needs of a job's columns.
    fn push_parts(
        &self,
        job: &Job<'_>,
        group: &ReadGroup,
        (row, y): (usize, u64),
        runs: &mut Vec<Run>,
        parts: &mut Vec<Part>,
    ) {
        let layout = &self.layout;
        let x_inc = layout.x_inc;
        let per_part = (PART_BYTES.saturating_sub(group.tail) / x_inc).max(1);
        self.runs(job.fields, y, job.x0, job.x1, runs);
        for &run in runs.iter() {
            let placement: &Placement = &layout.placements[run.placement];
            let field_y = y - placement.y;
            let mut done = 0;
            while done < run.len {
                let count = (run.len - done).min(per_part);
                let field_x = run.x + done - placement.x;
                parts.push(Part {
                    offset: layout.offset(
                        group.base,
                        job.plane.z,
                        job.plane.t,
                        placement,
                        field_x,
                        field_y,
                    ),
                    len: ((count - 1) * x_inc + group.tail) as usize,
                    first: run.x + done,
                    pixels: count as usize,
                    row,
                });
                done += count;
            }
        }
    }

    /// Reads the samples `group` needs of `rows` ((output row, canvas
    /// row)), in batches of about [`MAX_PARTS`] parts, and calls `visit`
    /// for each part with its bytes: pixel `i` of a part starts at
    /// `i · x_inc`.
    fn read_rows(
        &self,
        job: &Job<'_>,
        group: &ReadGroup,
        rows: impl Iterator<Item = (usize, u64)>,
        mut visit: impl FnMut(&Part, &[u8]),
    ) -> Result<()> {
        let mut runs = Vec::new();
        let mut parts = Vec::new();
        let mut buffer = Vec::new();
        for row in rows {
            self.push_parts(job, group, row, &mut runs, &mut parts);
            if parts.len() >= MAX_PARTS {
                self.read_parts(&mut parts, &mut buffer, &mut visit)?;
                parts.clear();
            }
        }
        self.read_parts(&mut parts, &mut buffer, &mut visit)
    }

    /// Reads `parts`, neighbouring ones together, and calls `visit` with
    /// each one's bytes.
    fn read_parts(
        &self,
        parts: &mut [Part],
        buffer: &mut Vec<u8>,
        visit: &mut impl FnMut(&Part, &[u8]),
    ) -> Result<()> {
        parts.sort_unstable_by_key(|part| part.offset);
        let mut at = 0;
        while at < parts.len() {
            let start = parts[at].offset;
            let mut end = start + parts[at].len as u64;
            let mut next = at + 1;
            while next < parts.len() {
                let part = &parts[next];
                let joined = end.max(part.offset + part.len as u64);
                if part.offset.saturating_sub(end) > GAP_BYTES || joined - start > MAX_READ_BYTES {
                    break;
                }
                end = joined;
                next += 1;
            }
            let len = (end - start) as usize;
            buffer.clear();
            buffer
                .try_reserve(len)
                .map_err(|_| Error::OutOfMemory(len))?;
            buffer.resize(len, 0);
            let position = self.data + start;
            self.file.read_exact_at(buffer, position).map_err(|error| {
                Error::Io(std::io::Error::new(
                    error.kind(),
                    format!("reading LIF samples at offset {position}: {error}"),
                ))
            })?;
            for part in &parts[at..next] {
                let from = (part.offset - start) as usize;
                visit(part, &buffer[from..from + part.len]);
            }
            at = next;
        }
        Ok(())
    }

    fn compute_tile(
        &self,
        level: usize,
        plane: Plane,
        target: Target,
        column: u64,
        row: u64,
    ) -> Result<DecodedChunk> {
        let (level_width, level_height) = self.levels[level];
        let tile = u64::from(TILE);
        let (out_x, out_y) = (column * tile, row * tile);
        let width = (level_width - out_x).min(tile);
        let height = (level_height - out_y).min(tile);
        let shift = level as u32;
        let scale = 1u64 << shift;
        let (canvas_width, canvas_height) = (self.layout.width, self.layout.height);
        let x0 = out_x * scale;
        let x1 = ((out_x + width) * scale).min(canvas_width);
        let y0 = out_y * scale;
        let y1 = ((out_y + height) * scale).min(canvas_height);
        let rgb = matches!(target, Target::Rgb(_));
        let (samples, sample_type) = if rgb {
            (4u16, SampleType::U8)
        } else {
            (1, self.layout.sample_type)
        };
        let fields = self.fields_in(x0, x1, y0, y1);
        if fields.is_empty() {
            return Ok(DecodedChunk::missing(
                width as u32,
                height as u32,
                samples,
                sample_type,
            ));
        }
        let groups = self.read_groups(target);
        let job = Job {
            plane,
            groups: &groups,
            fields: &fields,
            shift,
            rgb,
            x0,
            x1,
            y0,
            y1,
            width: width as usize,
            rows: height as usize,
        };
        let data = match self.layout.sample_type {
            SampleType::U8 => self.compute::<u8>(&job)?,
            SampleType::U16 => self.compute::<u16>(&job)?,
            SampleType::U32 => self.compute::<u32>(&job)?,
            SampleType::F32 => self.compute::<f32>(&job)?,
            SampleType::F64 => self.compute::<f64>(&job)?,
            other => {
                return Err(Error::Unsupported(format!("LIF samples of type {other:?}")));
            }
        };
        Ok(decoded_tile(
            width as u32,
            height as u32,
            samples,
            sample_type,
            data,
        ))
    }

    /// The pixels of a tile, its rows computed by several threads when
    /// there are many.
    fn compute<T: Sample>(&self, job: &Job<'_>) -> Result<Vec<u8>> {
        let row_bytes = job.width * job.pixel_bytes::<T>();
        let len = row_bytes * job.rows;
        let mut data = Vec::new();
        data.try_reserve(len).map_err(|_| Error::OutOfMemory(len))?;
        data.resize(len, 0);
        let task = |(index, rows): (usize, &mut [u8])| {
            self.compute_rows::<T>(job, index * TASK_ROWS, rows)
        };
        if job.rows > TASK_ROWS {
            data.par_chunks_mut(row_bytes * TASK_ROWS)
                .enumerate()
                .try_for_each(task)?;
        } else {
            task((0, &mut data))?;
        }
        Ok(data)
    }

    /// Computes the output rows from `first_row` of a tile into `out` (the
    /// rows that fit in it).
    fn compute_rows<T: Sample>(
        &self,
        job: &Job<'_>,
        first_row: usize,
        out: &mut [u8],
    ) -> Result<()> {
        let pixel_bytes = job.pixel_bytes::<T>();
        let row_bytes = job.width * pixel_bytes;
        let rows = out.len() / row_bytes;
        let x_inc = self.layout.x_inc as usize;
        if job.shift == 0 {
            for group in job.groups {
                let canvas_rows = (0..rows).map(|row| (row, job.y0 + (first_row + row) as u64));
                self.read_rows(job, group, canvas_rows, |part, bytes| {
                    let at = part.row * row_bytes + (part.first - job.x0) as usize * pixel_bytes;
                    for &(slot, delta) in &group.members {
                        T::copy_le(
                            &bytes[delta as usize..],
                            x_inc,
                            part.pixels,
                            &mut out[at + slot * T::BYTES..],
                            pixel_bytes,
                        );
                    }
                    if job.rgb {
                        let filled = &mut out[at..at + part.pixels * pixel_bytes];
                        for pixel in filled.as_chunks_mut::<4>().0 {
                            pixel[3] = 255;
                        }
                    }
                })?;
            }
            return Ok(());
        }
        let channels = job.channels();
        let per_row = job.width * channels;
        let mut sums = vec![0f64; rows * per_row];
        let mut counts = vec![0u32; rows * per_row];
        for group in job.groups {
            let canvas_rows =
                (0..rows).flat_map(|row| job.sampled_rows(first_row + row).map(move |y| (row, y)));
            self.read_rows(job, group, canvas_rows, |part, bytes| {
                let of_row = part.row * per_row..(part.row + 1) * per_row;
                for &(slot, delta) in &group.members {
                    accumulate::<T>(
                        &bytes[delta as usize..],
                        x_inc,
                        part.pixels,
                        part.first - job.x0,
                        job.shift,
                        (channels, slot),
                        &mut sums[of_row.clone()],
                        &mut counts[of_row.clone()],
                    );
                }
            })?;
        }
        for (row, pixels) in out.chunks_exact_mut(row_bytes).enumerate() {
            let sampled = job.sampled_rows(first_row + row).count() as u64;
            for column in 0..job.width {
                let at = column * pixel_bytes;
                let first = (row * job.width + column) * channels;
                for slot in 0..channels {
                    let count = counts[first + slot];
                    if count > 0 {
                        let mean = sums[first + slot] / f64::from(count);
                        T::from_mean(mean).write_ne(&mut pixels[at + slot * T::BYTES..]);
                    }
                }
                if job.rgb {
                    // Opacity: the share of the pixel's sampled rows and
                    // columns that a field covers.
                    let left = job.x0 + ((column as u64) << job.shift);
                    let right = (left + (1 << job.shift)).min(job.x1);
                    let possible = (right - left) * sampled;
                    let covered = u64::from(counts[first]);
                    if let Some(share) = (covered * 255 + possible / 2).checked_div(possible) {
                        pixels[at + 3] = share.min(255) as u8;
                    }
                }
            }
        }
        Ok(())
    }
}

impl RasterReader for LifReader {
    fn read_rgb(&self, level: u32, plane: Plane, rect: LevelRect, out: &mut [u8]) -> Result<()> {
        let Some(order) = self.layout.rgb else {
            return Err(Error::Unsupported("the slide has no colour pixels".into()));
        };
        let level = self.check(level, plane, rect)?;
        for (column, row) in grid_tiles(rect, TILE, TILE) {
            let tile = self.tile(level, plane, Target::Rgb(order), column, row)?;
            let tile_x = (column * u64::from(TILE)) as i64;
            let tile_y = (row * u64::from(TILE)) as i64;
            blit_rgb(&tile, tile_x, tile_y, rect, out);
        }
        Ok(())
    }

    fn read_channel(
        &self,
        level: u32,
        plane: Plane,
        channel: u32,
        rect: LevelRect,
        out: &mut [u8],
    ) -> Result<()> {
        let level = self.check(level, plane, rect)?;
        let channel = channel as usize;
        if channel >= self.layout.channels.len() {
            return Err(Error::InvalidArgument(format!("channel {channel}")));
        }
        for (column, row) in grid_tiles(rect, TILE, TILE) {
            let tile = self.tile(level, plane, Target::Channel(channel), column, row)?;
            let tile_x = (column * u64::from(TILE)) as i64;
            let tile_y = (row * u64::from(TILE)) as i64;
            blit_channel(&tile, 0, tile_x, tile_y, rect, out);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::lif::layout::{Axis, Layout, MosaicLayout, Placement};

    fn layout(placements: Vec<Placement>, field: (u64, u64), canvas: (u64, u64)) -> Layout {
        Layout {
            field_width: field.0,
            field_height: field.1,
            x_inc: 1,
            y_inc: field.0,
            z: Axis { count: 1, inc: 0 },
            t: Axis { count: 1, inc: 0 },
            placements,
            mosaic: MosaicLayout::StagePositions,
            width: canvas.0,
            height: canvas.1,
            channels: Vec::new(),
            sample_type: SampleType::U8,
            sample_bytes: 1,
            significant_bits: None,
            rgb: None,
            bytes_needed: 0,
            mpp_x: None,
            mpp_y: None,
            z_step_um: None,
            time_interval_s: None,
        }
    }

    /// What `runs` shows must match painting the fields one after another,
    /// for random overlapping fields.
    #[test]
    fn runs_match_painting_the_fields_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x");
        std::fs::write(&path, b"x").unwrap();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        };
        for round in 0..200 {
            let fields = 1 + next(12);
            let (fw, fh) = (1 + next(40), 1 + next(30));
            let placements: Vec<Placement> = (0..fields)
                .map(|m| Placement {
                    x: next(120),
                    y: next(60),
                    offset: m,
                })
                .collect();
            let width = placements.iter().map(|p| p.x + fw).max().unwrap();
            let height = placements.iter().map(|p| p.y + fh).max().unwrap();
            let reader = LifReader::new(
                PositionalFile::open(&path).unwrap(),
                0,
                layout(placements.clone(), (fw, fh), (width, height)),
            );
            let (x0, x1) = {
                let a = next(width);
                let b = a + 1 + next(width - a);
                (a, b)
            };
            let all: Vec<usize> = (0..placements.len()).collect();
            let mut runs = Vec::new();
            for y in 0..height {
                let mut painted = vec![usize::MAX; (x1 - x0) as usize];
                for (index, p) in placements.iter().enumerate() {
                    if y >= p.y && y < p.y + fh {
                        for x in p.x.max(x0)..(p.x + fw).min(x1) {
                            painted[(x - x0) as usize] = index;
                        }
                    }
                }
                reader.runs(&all, y, x0, x1, &mut runs);
                let mut shown = vec![usize::MAX; painted.len()];
                for run in &runs {
                    for x in run.x..run.x + run.len {
                        let slot = &mut shown[(x - x0) as usize];
                        assert_eq!(*slot, usize::MAX, "pixel shown twice");
                        *slot = run.placement;
                    }
                }
                assert_eq!(shown, painted, "round {round}, row {y}");
            }
        }
    }

    #[test]
    fn level_sizes_shrink_to_one_tile() {
        assert_eq!(level_sizes(512, 100), vec![(512, 100)]);
        assert_eq!(
            level_sizes(513, 2000),
            vec![(513, 2000), (257, 1000), (129, 500)]
        );
        let sizes = level_sizes(1 << 24, 1 << 24);
        assert_eq!(*sizes.last().unwrap(), (512, 512));
        assert!(sizes.len() < 64);
    }
}
