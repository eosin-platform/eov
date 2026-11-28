//! What the subblocks of a CZI add up to: the canvas, the pyramid levels,
//! the channels, focal planes, time points and scenes, and for every level,
//! channel, plane and time point the subblocks a read gathers.
//!
//! Subblock positions (X and Y start and size) are pixels of the
//! full-resolution plane, the same for every scene, so scenes and mosaic
//! tiles lie at their places on one canvas: the smallest rectangle around
//! them. A pyramid subblock covers `size` pixels and stores `stored` of
//! them; its zoom factor is `size / stored`, rounded. Each factor that all
//! scenes, channels, planes and time points have (or can stand in for
//! cheaply, see [`LevelChoice`]) is a level.

use super::decode::{
    self, Compression, MAX_DECODED_BYTES, PixelType, compression_name, pixel_type_name,
};
use super::zisraw::{Entry, Span, dimension_label};
use crate::channels::SampleType;
use crate::formats::raster;
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Most pixels a stand-in for a missing pyramid factor may hold in one
/// scene (decoding them for a coarse read stays cheap).
const STAND_IN_PIXELS: u64 = 1 << 24;

/// Most dimensions besides X, Y, C, Z, T, S and M a file may use (CZI
/// defines five: B, H, I, R and V).
const MAX_OTHER_DIMENSIONS: usize = 16;

/// A subblock eov reads.
#[derive(Debug, Clone)]
pub(super) struct Block {
    /// Its index in the subblock directory.
    pub entry: usize,
    /// Position of its subblock segment.
    pub position: u64,
    pub pixel: PixelType,
    pub compression: Compression,
    pub x: Span,
    pub y: Span,
    /// Pixels of the full-resolution plane per stored pixel (1 for
    /// full-resolution subblocks), rounded.
    pub factor: u32,
    /// Indices into [`Layout::channels`], [`Layout::planes`],
    /// [`Layout::times`] and [`Layout::scenes`].
    pub channel: u32,
    pub plane: u32,
    pub time: u32,
    pub scene: u32,
    /// Drawing order: higher ranks are drawn later (on top).
    pub rank: u32,
}

/// A channel (a C index) of the file.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ChannelLayout {
    /// Its C index.
    pub index: i32,
    /// The pixel types of its subblocks.
    pub pixels: BTreeSet<&'static str>,
    /// Colour (BGR) rather than grey.
    pub colour: bool,
    /// The widest component type of its subblocks.
    pub sample_type: SampleType,
}

/// A scene (an S index) of the file.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct SceneLayout {
    pub index: i32,
    /// Where it lies, in pixels of the full-resolution plane: x, y,
    /// width, height.
    pub x: i64,
    pub y: i64,
    pub width: u64,
    pub height: u64,
}

/// A scene, channel, plane and time point.
type Image = (u32, u32, u32, u32);

/// Whether the subblocks `pyramid` show what the subblocks `finest` show:
/// the centres of up to 64 of the latter (evenly spread) lie in some
/// pyramid subblock, with at most one in 32 missing.
fn covers(blocks: &[Block], finest: &[u32], pyramid: &[u32]) -> bool {
    const SAMPLES: usize = 64;
    // A hostile directory must not make this slow.
    if finest.len().min(SAMPLES) as u64 * pyramid.len() as u64 > 1 << 22 {
        return true;
    }
    let step = finest.len().div_ceil(SAMPLES).max(1);
    let sampled = finest.len().div_ceil(step);
    let missed = finest
        .iter()
        .step_by(step)
        .filter(|&&index| {
            let block = &blocks[index as usize];
            let x = block.x.start + i64::from(block.x.size) / 2;
            let y = block.y.start + i64::from(block.y.size) / 2;
            !pyramid.iter().any(|&index| {
                let candidate = &blocks[index as usize];
                let inside = |span: Span, at: i64| {
                    at >= span.start && at < span.start + i64::from(span.size)
                };
                inside(candidate.x, x) && inside(candidate.y, y)
            })
        })
        .count();
    missed * 32 <= sampled
}

/// How many scenes lie (by more than half) on an earlier scene.
fn overlapping_scenes(scenes: &[SceneLayout]) -> usize {
    // Wells of a plate can be many, but not this many.
    if scenes.len() > 256 {
        return 0;
    }
    let area = |s: &SceneLayout| s.width as f64 * s.height as f64;
    let overlap = |a: &SceneLayout, b: &SceneLayout| {
        let width = (a.x + a.width as i64).min(b.x + b.width as i64) - a.x.max(b.x);
        let height = (a.y + a.height as i64).min(b.y + b.height as i64) - a.y.max(b.y);
        if width <= 0 || height <= 0 {
            0.0
        } else {
            width as f64 * height as f64
        }
    };
    scenes
        .iter()
        .enumerate()
        .filter(|(index, scene)| {
            scenes[..*index]
                .iter()
                .any(|earlier| overlap(scene, earlier) * 2.0 > area(scene).min(area(earlier)))
        })
        .count()
}

/// What the subblocks add up to.
#[derive(Debug)]
pub(super) struct Layout {
    pub blocks: Vec<Block>,
    /// The canvas in pixels of the full-resolution plane: its top-left
    /// corner and size.
    pub origin: (i64, i64),
    pub size: (u64, u64),
    /// Pixels of the full-resolution plane per level pixel, for each
    /// level (the first is usually 1).
    pub levels: Vec<u32>,
    /// For each level, channel, plane and time point: the blocks a read
    /// gathers.
    pub streams: HashMap<StreamKey, Vec<u32>>,
    pub channels: Vec<ChannelLayout>,
    /// Z indices, in order.
    pub planes: Vec<i32>,
    /// T indices, in order.
    pub times: Vec<i32>,
    pub scenes: Vec<SceneLayout>,
    /// The mosaic tiles (distinct M indices).
    pub mosaic_tiles: usize,
    /// What of the file eov leaves out, described (dimensions of which one
    /// value is shown, pyramid levels that are incomplete).
    pub notes: Vec<String>,
    /// Directory entries without image data (no X or Y extent).
    pub skipped: usize,
}

/// A level, channel, plane and time point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct StreamKey {
    pub level: u32,
    pub channel: u32,
    pub plane: u32,
    pub time: u32,
}

/// The rounded zoom factor of a subblock, if it has a sensible one.
pub(super) fn factor_of(x: Span, y: Span) -> Option<u32> {
    let ratio = |span: Span| f64::from(span.size) / f64::from(span.stored);
    let mean = (ratio(x) + ratio(y)) / 2.0;
    let factor = mean.round();
    (factor >= 1.0 && factor <= f64::from(1u32 << 20)).then_some(factor as u32)
}

/// How `entry` is decoded, or why it cannot be.
fn decodable(entry: &Entry) -> std::result::Result<(PixelType, Compression), String> {
    let pixel = PixelType::from_code(entry.pixel_type)
        .ok_or_else(|| format!("{} pixels", pixel_type_name(entry.pixel_type)))?;
    let compression = Compression::from_code(entry.compression).ok_or_else(|| {
        format!(
            "image data compressed as {}",
            compression_name(entry.compression)
        )
    })?;
    if compression == Compression::Jpeg && !matches!(pixel, PixelType::Gray8 | PixelType::Bgr24) {
        return Err(format!("JPEG-compressed {} pixels", pixel.name()));
    }
    if compression == Compression::JpegXr && !decode::jpeg_xr_decodes(pixel) {
        return Err(format!("JPEG XR-compressed {} pixels", pixel.name()));
    }
    if entry.file_part != 0 {
        return Err("subblocks stored in another file (CZI files split into parts)".to_string());
    }
    Ok((pixel, compression))
}

/// Builds the layout of the subblocks of `entries`.
pub(super) fn build(entries: &[Entry]) -> Result<Layout> {
    // Directory entries with image data.
    let mut skipped = 0;
    let candidates: Vec<(usize, &Entry, Span, Span, u32)> = entries
        .iter()
        .enumerate()
        .filter_map(|(index, entry)| {
            let found = entry
                .x
                .zip(entry.y)
                .and_then(|(x, y)| factor_of(x, y).map(|factor| (index, entry, x, y, factor)));
            if found.is_none() {
                skipped += 1;
            }
            found
        })
        .collect();
    if candidates.is_empty() {
        return Err(Error::InvalidFormat(
            "no subblock of the file holds image data".into(),
        ));
    }

    // Dimensions eov does not show (B, H, I, R, V, …): the first value. Each
    // step keeps the subblocks that have it (or lack the dimension), so
    // something always remains.
    let mut notes = Vec::new();
    let mut candidates = candidates;
    let mut names: BTreeSet<[u8; 4]> = BTreeSet::new();
    for (_, entry, ..) in &candidates {
        names.extend(entry.other.iter().map(|(name, _)| *name));
        if names.len() > MAX_OTHER_DIMENSIONS {
            return Err(Error::InvalidFormat(format!(
                "the subblocks have more than {MAX_OTHER_DIMENSIONS} dimensions besides X, Y, \
                 C, Z, T, S and M"
            )));
        }
    }
    for name in names {
        let start_of = |entry: &Entry| {
            entry
                .other
                .iter()
                .find(|(other, _)| *other == name)
                .map(|(_, start)| *start)
        };
        let values: BTreeSet<i32> = candidates
            .iter()
            .filter_map(|(_, entry, ..)| start_of(entry))
            .collect();
        let Some(&first) = values.first() else {
            continue;
        };
        if values.len() > 1 {
            notes.push(format!(
                "{label} has {} values; eov shows {label}={first}",
                values.len(),
                label = dimension_label(&name)
            ));
        }
        candidates.retain(|(_, entry, ..)| start_of(entry).is_none_or(|start| start == first));
    }

    // What eov cannot decode fails here, not tile by tile later.
    let mut formats: Vec<(PixelType, Compression)> = Vec::with_capacity(candidates.len());
    for (_, entry, x, y, _) in &candidates {
        let (pixel, compression) = decodable(entry).map_err(Error::Unsupported)?;
        formats.push((pixel, compression));
        if compression != Compression::None {
            let bytes = decode::pixel_bytes(pixel, x.stored, y.stored).unwrap_or(u64::MAX);
            if bytes > MAX_DECODED_BYTES {
                return Err(Error::Unsupported(format!(
                    "{} subblocks of {} × {} pixels ({} MiB decoded; at most {} MiB)",
                    compression_name(entry.compression),
                    x.stored,
                    y.stored,
                    bytes >> 20,
                    MAX_DECODED_BYTES >> 20
                )));
            }
        }
    }

    let distinct = |f: &dyn Fn(&Entry) -> i32| -> Vec<i32> {
        let set: BTreeSet<i32> = candidates.iter().map(|(_, e, ..)| f(e)).collect();
        set.into_iter().collect()
    };
    let channel_values = distinct(&|e| e.c);
    let planes = distinct(&|e| e.z);
    let times = distinct(&|e| e.t);
    if channel_values.len() > raster::MAX_CHANNELS
        || (planes.len() as u64) * (times.len() as u64) > raster::MAX_PLANES
    {
        return Err(Error::InvalidFormat(format!(
            "{} channels, {} focal planes and {} time points",
            channel_values.len(),
            planes.len(),
            times.len()
        )));
    }
    let scene_values = distinct(&|e| e.s);
    let mosaic_tiles = candidates
        .iter()
        .filter_map(|(_, e, ..)| e.m)
        .collect::<BTreeSet<_>>()
        .len();
    let position =
        |values: &[i32], value: i32| -> u32 { values.binary_search(&value).unwrap_or(0) as u32 };

    // Drawing order: by scene, then mosaic index (higher on top), then
    // directory order.
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by_key(|&i| {
        let (index, entry, ..) = candidates[i];
        (entry.s, entry.m.unwrap_or(i32::MIN), index)
    });
    let mut ranks = vec![0u32; candidates.len()];
    for (rank, &i) in order.iter().enumerate() {
        ranks[i] = rank as u32;
    }

    let blocks: Vec<Block> = candidates
        .iter()
        .zip(&formats)
        .zip(&ranks)
        .map(
            |(((index, entry, x, y, factor), &(pixel, compression)), &rank)| Block {
                entry: *index,
                position: entry.position,
                pixel,
                compression,
                x: *x,
                y: *y,
                factor: *factor,
                channel: position(&channel_values, entry.c),
                plane: position(&planes, entry.z),
                time: position(&times, entry.t),
                scene: position(&scene_values, entry.s),
                rank,
            },
        )
        .collect();

    let mut channels: Vec<ChannelLayout> = channel_values
        .iter()
        .map(|&index| ChannelLayout {
            index,
            pixels: BTreeSet::new(),
            colour: false,
            sample_type: SampleType::U8,
        })
        .collect();
    let mut grey = vec![false; channels.len()];
    for block in &blocks {
        let channel = &mut channels[block.channel as usize];
        if channel.pixels.is_empty() {
            channel.sample_type = block.pixel.sample_type();
        }
        channel.pixels.insert(block.pixel.name());
        channel.sample_type = decode::widest(channel.sample_type, block.pixel.sample_type());
        if block.pixel.is_colour() {
            channel.colour = true;
        } else {
            grey[block.channel as usize] = true;
        }
    }
    for (channel, grey) in channels.iter().zip(&grey) {
        if channel.colour && *grey {
            return Err(Error::Unsupported(format!(
                "channel {} mixes grey and colour subblocks",
                channel.index
            )));
        }
    }

    // Images: one scene, channel, plane and time point. The stored pixels
    // of each image's subblocks per zoom factor, without pyramid factors
    // that leave part of the image out (an unfinished pyramid).
    let image_of = |b: &Block| (b.scene, b.channel, b.plane, b.time);
    let mut members: HashMap<Image, BTreeMap<u32, Vec<u32>>> = HashMap::new();
    for (index, block) in blocks.iter().enumerate() {
        members
            .entry(image_of(block))
            .or_default()
            .entry(block.factor)
            .or_default()
            .push(index as u32);
    }
    let mut factors: HashMap<Image, BTreeMap<u32, u64>> = HashMap::new();
    let mut incomplete = 0usize;
    for (image, by_factor) in &members {
        let finest = by_factor.values().next().map(Vec::as_slice).unwrap_or(&[]);
        let present = factors.entry(*image).or_default();
        for (index, (factor, indices)) in by_factor.iter().enumerate() {
            if index > 0 && !covers(&blocks, finest, indices) {
                incomplete += 1;
                continue;
            }
            let pixels = indices.iter().fold(0u64, |pixels, &i| {
                let block = &blocks[i as usize];
                pixels.saturating_add(u64::from(block.x.stored) * u64::from(block.y.stored))
            });
            present.insert(*factor, pixels);
        }
    }
    if incomplete > 0 {
        notes.push(format!(
            "{incomplete} incomplete pyramid levels are not used"
        ));
    }

    // The canvas and the scenes, from each image's finest subblocks.
    let mut scene_bounds: Vec<Option<(i64, i64, i64, i64)>> = vec![None; scene_values.len()];
    for block in &blocks {
        let finest = factors[&image_of(block)].keys().next().copied();
        if finest != Some(block.factor) {
            continue;
        }
        let (x0, y0) = (block.x.start, block.y.start);
        let (x1, y1) = (x0 + i64::from(block.x.size), y0 + i64::from(block.y.size));
        let bounds = &mut scene_bounds[block.scene as usize];
        *bounds = Some(match *bounds {
            None => (x0, y0, x1, y1),
            Some((a, b, c, d)) => (a.min(x0), b.min(y0), c.max(x1), d.max(y1)),
        });
    }
    let scenes: Vec<SceneLayout> = scene_values
        .iter()
        .zip(&scene_bounds)
        .filter_map(|(&index, bounds)| {
            let (x0, y0, x1, y1) = (*bounds)?;
            Some(SceneLayout {
                index,
                x: x0,
                y: y0,
                width: (x1 - x0) as u64,
                height: (y1 - y0) as u64,
            })
        })
        .collect();
    let (x0, y0, x1, y1) = scenes.iter().fold(
        (i64::MAX, i64::MAX, i64::MIN, i64::MIN),
        |(a, b, c, d), s| {
            (
                a.min(s.x),
                b.min(s.y),
                c.max(s.x + s.width as i64),
                d.max(s.y + s.height as i64),
            )
        },
    );
    let origin = (x0, y0);
    let size = ((x1 - x0) as u64, (y1 - y0) as u64);
    let hidden = overlapping_scenes(&scenes);
    if hidden > 0 {
        notes.push(format!(
            "{hidden} scenes lie mostly on others (positions as stored); later scenes are on top"
        ));
    }

    let shortest = size.0.min(size.1);
    let levels: Vec<u32> = LevelChoice::new(&factors)
        .levels()
        .into_iter()
        .enumerate()
        .filter(|&(index, factor)| index == 0 || u64::from(factor) <= shortest)
        .map(|(_, factor)| factor)
        .collect();
    // For each level and image, the factor whose subblocks a read uses.
    let mut streams: HashMap<StreamKey, Vec<u32>> = HashMap::new();
    for (level, &factor) in levels.iter().enumerate() {
        let source: HashMap<Image, u32> = factors
            .iter()
            .map(|(image, present)| (*image, LevelChoice::source(present, factor)))
            .collect();
        for (index, block) in blocks.iter().enumerate() {
            if source.get(&image_of(block)) == Some(&block.factor) {
                streams
                    .entry(StreamKey {
                        level: level as u32,
                        channel: block.channel,
                        plane: block.plane,
                        time: block.time,
                    })
                    .or_default()
                    .push(index as u32);
            }
        }
    }

    Ok(Layout {
        blocks,
        origin,
        size,
        levels,
        streams,
        channels,
        planes,
        times,
        scenes,
        mosaic_tiles,
        notes,
        skipped,
    })
}

/// Which zoom factors become levels.
///
/// The finest factor is level 0. A coarser factor is a level when every
/// image (scene, channel, plane, time point) can show it: it has that
/// factor, or the next finer one it has is at most twice as fine, or
/// holds few pixels (a small scene whose pyramid stops early). Reads of an
/// image without the level's factor resample its next finer subblocks (or,
/// without finer ones, its finest).
struct LevelChoice<'a> {
    factors: &'a HashMap<(u32, u32, u32, u32), BTreeMap<u32, u64>>,
}

impl<'a> LevelChoice<'a> {
    fn new(factors: &'a HashMap<(u32, u32, u32, u32), BTreeMap<u32, u64>>) -> Self {
        Self { factors }
    }

    /// The factor of an image's subblocks that a level of `factor` uses.
    fn source(present: &BTreeMap<u32, u64>, factor: u32) -> u32 {
        present
            .range(..=factor)
            .next_back()
            .or_else(|| present.iter().next())
            .map(|(&f, _)| f)
            .unwrap_or(factor)
    }

    fn levels(&self) -> Vec<u32> {
        let all: BTreeSet<u32> = self
            .factors
            .values()
            .flat_map(|present| present.keys().copied())
            .collect();
        let mut levels = Vec::new();
        for &factor in &all {
            let usable = levels.is_empty()
                || self.factors.values().all(|present| {
                    let source = Self::source(present, factor);
                    source >= factor
                        || u64::from(source) * 2 >= u64::from(factor)
                        || present.get(&source).copied().unwrap_or(0) <= STAND_IN_PIXELS
                });
            if usable {
                levels.push(factor);
            }
        }
        levels
    }
}

/// The level pixels a span covers at `factor` pixels of the
/// full-resolution plane per level pixel, from `origin`: those whose
/// centre lies inside it (first, end exclusive).
pub(super) fn level_extent(origin: i64, factor: u32, span: Span) -> (i64, i64) {
    let k = i64::from(factor);
    let first = ceil_div(2 * (span.start - origin) - k, 2 * k);
    let end = ceil_div(2 * (span.start + i64::from(span.size) - origin) - k, 2 * k);
    (first, end)
}

/// The stored pixel of a span shown at level pixel `d`.
pub(super) fn source_index(origin: i64, factor: u32, span: Span, d: i64) -> u32 {
    let k = i128::from(factor);
    let centre2 = 2 * i128::from(origin) + (2 * i128::from(d) + 1) * k;
    let offset2 = centre2 - 2 * i128::from(span.start);
    let index = offset2 * i128::from(span.stored) / (2 * i128::from(span.size));
    index.clamp(0, i128::from(span.stored) - 1) as u32
}

fn ceil_div(a: i64, b: i64) -> i64 {
    a.div_euclid(b) + i64::from(a.rem_euclid(b) != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: i64, size: u32, stored: u32) -> Span {
        Span {
            start,
            size,
            stored,
        }
    }

    #[test]
    fn extents_and_source_pixels() {
        // Full resolution: level pixels are the span's pixels.
        let full = span(5, 10, 10);
        assert_eq!(level_extent(0, 1, full), (5, 15));
        assert_eq!(source_index(0, 1, full, 5), 0);
        assert_eq!(source_index(0, 1, full, 14), 9);
        // Half resolution, aligned and not.
        let half = span(0, 10, 5);
        assert_eq!(level_extent(0, 2, half), (0, 5));
        assert_eq!(source_index(0, 2, half, 4), 4);
        let odd = span(1, 10, 5);
        assert_eq!(level_extent(0, 2, odd), (0, 5));
        assert_eq!(source_index(0, 2, odd, 0), 0);
        assert_eq!(source_index(0, 2, odd, 4), 4);
        // A negative origin.
        let shifted = span(-100, 50, 50);
        assert_eq!(level_extent(-100, 1, shifted), (0, 50));
        // Stored size slightly off: resampled over the covered pixels.
        let off = span(0, 1026, 512);
        assert_eq!(level_extent(0, 2, off), (0, 513));
        assert_eq!(source_index(0, 2, off, 512), 511);
        // Level pixel 256 covers 512..514, whose centre 513 is exactly where
        // stored pixel 256 (1026 / 512 pixels wide) begins.
        assert_eq!(source_index(0, 2, off, 256), 256);
        assert_eq!(source_index(0, 2, off, 255), 255);
        assert_eq!(source_index(0, 2, off, 511), 510);
        // Full resolution read from half-resolution data (stand-in).
        assert_eq!(level_extent(0, 1, half), (0, 10));
        assert_eq!(source_index(0, 1, half, 9), 4);
        // Coarser than the data: every other stored pixel; level pixels
        // whose centre lies outside the span do not count (2: centre 10).
        assert_eq!(level_extent(0, 4, half), (0, 2));
        assert_eq!(source_index(0, 4, half, 1), 3);
    }

    fn entry(x: (i64, u32, u32), y: (i64, u32, u32), c: i32, s: i32, m: Option<i32>) -> Entry {
        Entry {
            pixel_type: 1,
            compression: 0,
            position: 0,
            file_part: 0,
            x: Some(span(x.0, x.1, x.2)),
            y: Some(span(y.0, y.1, y.2)),
            c,
            z: 0,
            t: 0,
            s,
            m,
            other: Vec::new(),
        }
    }

    #[test]
    fn levels_scenes_and_streams() {
        let mut entries = vec![
            // Scene 0: two tiles and a pyramid to 1/4.
            entry((-100, 100, 100), (50, 100, 100), 0, 0, Some(0)),
            entry((-10, 100, 100), (50, 100, 100), 0, 0, Some(1)),
            entry((-100, 190, 95), (50, 100, 50), 0, 0, None),
            entry((-100, 190, 48), (50, 100, 25), 0, 0, None),
            // Scene 1: small, its pyramid stops at 1/2.
            entry((500, 64, 64), (500, 64, 64), 0, 1, Some(0)),
            entry((500, 64, 32), (500, 64, 32), 0, 1, None),
        ];
        let layout = build(&entries).unwrap();
        assert_eq!(layout.origin, (-100, 50));
        assert_eq!(layout.size, (664, 514));
        assert_eq!(layout.levels, vec![1, 2, 4], "scene 1 stands in at 1/4");
        assert_eq!(layout.scenes.len(), 2);
        assert_eq!((layout.scenes[0].width, layout.scenes[1].x), (190, 500));
        let level2 = &layout.streams[&StreamKey {
            level: 2,
            channel: 0,
            plane: 0,
            time: 0,
        }];
        let factors: Vec<u32> = level2
            .iter()
            .map(|&b| layout.blocks[b as usize].factor)
            .collect();
        assert_eq!(factors, vec![4, 2], "scene 1 reads its 1/2 subblock");
        // Tiles with higher M are drawn later.
        assert!(layout.blocks[1].rank > layout.blocks[0].rank);

        // A large image without its own 1/4 subblocks keeps 1/4 out.
        entries.push(entry((2000, 8192, 8192), (0, 4096, 4096), 0, 2, Some(0)));
        let layout = build(&entries).unwrap();
        assert_eq!(layout.levels, vec![1, 2]);
    }

    #[test]
    fn scenes_on_top_of_each_other_are_noted() {
        // Two scenes at the same place (positions stored relative to each
        // scene): the second hides the first.
        let first = entry((0, 100, 100), (0, 100, 100), 0, 0, None);
        let second = entry((10, 100, 100), (10, 100, 100), 0, 1, None);
        let far = entry((500, 100, 100), (0, 100, 100), 0, 2, None);
        let layout = build(&[first, second, far]).unwrap();
        assert_eq!(layout.notes.len(), 1);
        assert!(layout.notes[0].contains("1 scenes"), "{:?}", layout.notes);
        assert_eq!(layout.size, (600, 110));
    }

    #[test]
    fn incomplete_pyramid_levels_are_left_out() {
        let tile = |x: i64, k: u32| entry((x, 400, 400 / k), (0, 400, 400 / k), 0, 0, None);
        // Two tiles; the 1/2 level shows only the first, 1/4 shows both.
        let entries = vec![
            tile(0, 1),
            tile(600, 1),
            tile(0, 2),
            tile(0, 4),
            tile(600, 4),
        ];
        let layout = build(&entries).unwrap();
        assert_eq!(layout.levels, vec![1, 4], "1/2 is not shown");
        assert_eq!(
            layout.notes,
            vec!["1 incomplete pyramid levels are not used"]
        );
        // Complete, both levels are there.
        let mut entries = entries;
        entries.push(tile(600, 2));
        let layout = build(&entries).unwrap();
        assert_eq!(layout.levels, vec![1, 2, 4]);
        assert!(layout.notes.is_empty());
    }

    #[test]
    fn conflicting_other_dimensions_leave_something() {
        // H 0 with B 1, H 1 with B 0: the first of each separately would
        // leave nothing.
        let mut first = entry((0, 10, 10), (0, 10, 10), 0, 0, None);
        first.other = vec![(*b"B\0\0\0", 1), (*b"H\0\0\0", 0)];
        let mut second = first.clone();
        second.other = vec![(*b"B\0\0\0", 0), (*b"H\0\0\0", 1)];
        let layout = build(&[first, second]).unwrap();
        assert_eq!(layout.blocks.len(), 1);
        assert!(!layout.notes.is_empty());
    }

    #[test]
    fn other_dimensions_unsupported_data_and_channels() {
        let mut first = entry((0, 10, 10), (0, 10, 10), 0, 0, None);
        first.other.push((*b"H\0\0\0", 0));
        let mut second = first.clone();
        second.other = vec![(*b"H\0\0\0", 1)];
        second.c = 3;
        let layout = build(&[first.clone(), second]).unwrap();
        assert_eq!(layout.channels.len(), 1, "H=1 is not shown");
        assert_eq!(layout.notes, vec!["H has 2 values; eov shows H=0"]);

        // JPEG XR holds grey and colour of 8 and 16 bits.
        for (pixel_type, name) in [
            (0, None),
            (1, None),
            (3, None),
            (4, None),
            (2, Some("Gray32Float")),
            (9, Some("Bgra32")),
            (12, Some("Gray32")),
            (13, Some("Gray64")),
        ] {
            let mut jxr = first.clone();
            jxr.compression = 4;
            jxr.pixel_type = pixel_type;
            match (build(&[jxr]), name) {
                (Ok(layout), None) => {
                    assert_eq!(layout.blocks[0].compression, Compression::JpegXr);
                }
                (Err(Error::Unsupported(reason)), Some(name)) => {
                    assert!(reason.contains("JPEG XR-compressed"), "{reason}");
                    assert!(reason.contains(name), "{reason}");
                }
                (other, _) => panic!("{pixel_type}: {other:?}"),
            }
        }
        let mut complex = first.clone();
        complex.pixel_type = 10;
        match build(&[complex]) {
            Err(Error::Unsupported(reason)) => {
                assert!(reason.contains("Gray64ComplexFloat"), "{reason}")
            }
            other => panic!("{other:?}"),
        }
        let mut huge = first.clone();
        huge.compression = 5;
        huge.x = Some(span(0, 20000, 20000));
        huge.y = Some(span(0, 20000, 20000));
        assert!(matches!(build(&[huge]), Err(Error::Unsupported(_))));
        let mut part = first.clone();
        part.file_part = 1;
        assert!(matches!(build(&[part]), Err(Error::Unsupported(_))));

        let mut colour = first.clone();
        colour.pixel_type = 3;
        colour.c = 2;
        let mut grey8 = first.clone();
        grey8.pixel_type = 0;
        grey8.c = 1;
        let layout = build(&[first.clone(), colour.clone(), grey8]).unwrap();
        let summary: Vec<(i32, bool, SampleType)> = layout
            .channels
            .iter()
            .map(|c| (c.index, c.colour, c.sample_type))
            .collect();
        assert_eq!(
            summary,
            vec![
                (0, false, SampleType::U16),
                (1, false, SampleType::U8),
                (2, true, SampleType::U8)
            ]
        );
        // One channel with grey and colour subblocks is refused.
        let mut mixed = colour;
        mixed.c = 0;
        let error = build(&[first.clone(), mixed]).unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)), "{error}");

        let mut empty = first;
        empty.x = None;
        assert!(build(&[empty]).is_err());
    }
}
