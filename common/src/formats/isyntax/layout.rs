//! Where the codeblocks of each tile are.
//!
//! The pyramid has `L` scales. A tile of scale `s` covers `2 bw × 2 bh`
//! pixels of that scale, i.e. `(2 bw × 2 bh) << s` pixels of the full
//! image (padding included), and has one codeblock of high-pass
//! coefficients per colour; the tiles of the coarsest scale also have one of
//! LL coefficients per colour. The grid of scale 0 is a power-of-two
//! subdivision of the coarsest grid, so tile `(x, y)` of scale `s` has the
//! children `(2x .. 2x + 1, 2y .. 2y + 1)` at scale `s - 1`.
//!
//! The header lists the codeblocks with their coordinates in the padded
//! image, which give the tile (the first coefficient of a tile's codeblock
//! lies `(3 << s) - 2` pixels in, `(4 << s) - 2` for LL). iSyntax 1 files
//! list them in `UFS_IMAGE_BLOCK_HEADER_TABLE`, either with their offsets
//! and sizes or without, which then come from the seek table after the
//! header (indexed by a block id computed from the coordinates); iSyntax 2
//! files list clusters of codeblocks in `UFS_IMAGE_CLUSTER_HEADER_TABLE`,
//! each cluster following a cluster header template.
//!
//! Ported from libisyntax's `isyntax_open()` and the cluster table parsing
//! of `isyntax_parse_scannedimage_child_node()` (see `LICENSE-libisyntax.txt`
//! in this directory). Unlike libisyntax, the tiles are found from each
//! codeblock's own coordinates rather than from its position in a chunk.

use super::header::{ClusterTemplate, Header};
use crate::ome_tiff::tiff::PositionalFile;
use crate::{Error, Result};
use std::collections::HashMap;

/// Largest codeblock accepted (a 128 × 128 block of three bands needs at
/// most a few hundred kilobytes).
pub(crate) const MAX_CODEBLOCK_BYTES: u64 = 16 << 20;

/// Codeblocks of at most this many bytes hold only zeros.
pub(crate) const EMPTY_CODEBLOCK_BYTES: u64 = 8;

/// A codeblock's bytes in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Extent {
    pub offset: u64,
    pub size: u64,
}

/// A tile's codeblocks of one kind, per colour (Y, Co, Cg).
pub(crate) type Extents = [Option<Extent>; 3];

/// A tile: its scale and position in that scale's grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TileKey {
    pub scale: u32,
    pub x: u32,
    pub y: u32,
}

/// How a file lists its codeblocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TableKind {
    /// iSyntax 1: without offsets; the seek table has them.
    Seek,
    /// iSyntax 1: with offsets and sizes.
    Full,
    /// iSyntax 2: clusters.
    Clusters,
}

/// The pyramid and its codeblocks.
#[derive(Debug)]
pub(crate) struct Layout {
    pub scales: u32,
    pub table: TableKind,
    pub block_width: u32,
    pub block_height: u32,
    /// Pixels of padding on each side of the full-resolution image.
    pub padding: u64,
    /// The image without padding.
    pub width: u64,
    pub height: u64,
    /// Tiles of scale 0 across and down.
    pub grid_width: u64,
    pub grid_height: u64,
    /// The high-pass codeblocks (HL, LH and HH bands) of the tiles.
    pub high: HashMap<TileKey, Extents>,
    /// The LL codeblocks of the coarsest scale's tiles.
    pub low: HashMap<TileKey, Extents>,
    /// Codeblocks listed for a tile and colour that already had one (the
    /// later one is used, as in libisyntax).
    pub duplicates: usize,
}

impl Layout {
    pub(crate) fn tile_width(&self) -> u32 {
        2 * self.block_width
    }

    pub(crate) fn tile_height(&self) -> u32 {
        2 * self.block_height
    }

    /// Tiles across and down at `scale`.
    pub(crate) fn grid(&self, scale: u32) -> (u64, u64) {
        (self.grid_width >> scale, self.grid_height >> scale)
    }

    /// Whether the tile has codeblocks (else there is no image data there).
    pub(crate) fn exists(&self, key: TileKey) -> bool {
        self.high.contains_key(&key) || self.low.contains_key(&key)
    }

    /// Every tile that has codeblocks.
    pub(crate) fn tiles(&self) -> impl Iterator<Item = TileKey> + '_ {
        self.high
            .keys()
            .chain(self.low.keys().filter(|key| !self.high.contains_key(key)))
            .copied()
    }

    pub(crate) fn tile_count(&self) -> usize {
        self.high.len()
            + self
                .low
                .keys()
                .filter(|key| !self.high.contains_key(key))
                .count()
    }
}

/// A codeblock as listed: coordinates in the padded image, colour, scale,
/// whether it holds LL coefficients, and its bytes if listed with them.
#[derive(Debug, Clone, Copy)]
struct Listed {
    x: i64,
    y: i64,
    colour: u32,
    scale: u32,
    low: bool,
    extent: Option<Extent>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidFormat(message.into())
}

fn u16_at(data: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(data.get(at..at + 2)?.try_into().ok()?))
}

fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

fn u64_at(data: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(data.get(at..at + 8)?.try_into().ok()?))
}

/// A DICOM tag header: group, element, value size.
fn tag_at(data: &[u8], at: usize) -> Option<(u16, u16, u32)> {
    Some((
        u16_at(data, at)?,
        u16_at(data, at + 2)?,
        u32_at(data, at + 4)?,
    ))
}

/// The codeblocks of an iSyntax 1 block header table. Entries are 48 bytes
/// (without offset and size: the seek table has them) or 80 bytes.
fn block_table(table: &[u8], name: &str) -> Result<Vec<Listed>> {
    let bad = |what: &str| invalid(format!("{name}: the iSyntax codeblock table {what}"));
    let size = u32_at(table, 0).ok_or_else(|| bad("is empty"))? as usize;
    if table.len() - 4 < size {
        return Err(bad("is shorter than it says"));
    }
    let (_, _, first) = tag_at(table, 4).ok_or_else(|| bad("has no entries"))?;
    let entry = match first {
        40 => 48,
        72 => 80,
        other => return Err(bad(&format!("has entries of {other} bytes"))),
    };
    if !size.is_multiple_of(entry) {
        return Err(bad("does not hold whole entries"));
    }
    let mut listed = Vec::new();
    listed
        .try_reserve_exact(size / entry)
        .map_err(|_| Error::OutOfMemory(size))?;
    for header in table[4..4 + size].chunks_exact(entry) {
        let field = |at| u32_at(header, at).unwrap_or(0);
        let extent = (entry == 80).then(|| Extent {
            offset: u64_at(header, 44).unwrap_or(0),
            size: u64_at(header, 60).unwrap_or(0),
        });
        let coefficient = field(32);
        if coefficient > 1 {
            return Err(bad(&format!("lists wavelet coefficient {coefficient}")));
        }
        listed.push(Listed {
            x: i64::from(field(16)),
            y: i64::from(field(20)),
            colour: field(24),
            scale: field(28),
            low: coefficient == 0,
            extent,
        });
    }
    Ok(listed)
}

/// The codeblocks of an iSyntax 2 cluster header table: clusters of
/// codeblocks, each a sequence item of the cluster's coordinates, its
/// template, the offset and size of its data, and its codeblocks' offsets
/// (from the data) and sizes.
fn cluster_table(table: &[u8], templates: &[ClusterTemplate], name: &str) -> Result<Vec<Listed>> {
    let bad = |what: &str| invalid(format!("{name}: the iSyntax cluster table {what}"));
    let mut listed = Vec::new();
    let mut pos = 4usize;
    while let Some((group, element, size)) = tag_at(table, pos) {
        if (group, element) != (0xFFFE, 0xE000) {
            if listed.is_empty() {
                return Err(bad("does not start with a cluster"));
            }
            break;
        }
        let end = pos
            .checked_add(8 + size as usize)
            .filter(|&end| end <= table.len())
            .ok_or_else(|| bad("has a cluster that runs past its end"))?;
        // The elements of the cluster, in order.
        let mut at = pos + 8;
        let mut element = |expected: Option<u32>| -> Result<(usize, usize)> {
            let (_, _, size) = tag_at(table, at).ok_or_else(|| bad("has a short cluster"))?;
            let start = at + 8;
            let stop = start
                .checked_add(size as usize)
                .filter(|&stop| stop <= end)
                .ok_or_else(|| bad("has a cluster element that runs past the cluster"))?;
            if expected.is_some_and(|expected| expected != size) {
                return Err(bad("has a cluster element of the wrong size"));
            }
            at = stop;
            Ok((start, stop))
        };
        let (coordinates, coordinates_end) = element(None)?;
        if coordinates_end - coordinates < 8 {
            return Err(bad("has a cluster without coordinates"));
        }
        let cluster_x = i64::from(u32_at(table, coordinates).unwrap_or(0) as i32);
        let cluster_y = i64::from(u32_at(table, coordinates + 4).unwrap_or(0) as i32);
        let (template, _) = element(Some(4))?;
        let template = u32_at(table, template).unwrap_or(u32::MAX) as usize;
        let template = templates
            .get(template)
            .ok_or_else(|| bad("names a cluster template the header does not have"))?;
        let (data, _) = element(Some(8))?;
        let data_offset = u64_at(table, data).unwrap_or(0);
        element(Some(8))?; // the cluster's size
        let (offsets, offsets_end) = element(None)?;
        let (sizes, sizes_end) = element(None)?;
        let count = (offsets_end - offsets) / 4;
        if (sizes_end - sizes) / 4 != count || count > template.blocks.len() {
            return Err(bad(
                "has a cluster whose codeblocks do not match its template",
            ));
        }
        for (index, block) in template.blocks.iter().take(count).enumerate() {
            let offset = u32_at(table, offsets + 4 * index).unwrap_or(0);
            let size = u32_at(table, sizes + 4 * index).unwrap_or(0);
            let [x, y, colour, scale, coefficient] = *block;
            listed.push(Listed {
                x: cluster_x.saturating_add(x),
                y: cluster_y.saturating_add(y),
                colour: u32::try_from(colour).unwrap_or(u32::MAX),
                scale: u32::try_from(scale).unwrap_or(u32::MAX),
                // iSyntax 2 numbers the coefficients differently: 3 is LL.
                low: coefficient == 3,
                extent: Some(Extent {
                    offset: data_offset.saturating_add(u64::from(offset)),
                    size: u64::from(size),
                }),
            });
        }
        pos = end;
    }
    Ok(listed)
}

/// Where each codeblock is, from the header (and the seek table of
/// `file`).
pub(crate) fn read(header: &Header, file: &PositionalFile, name: &str) -> Result<Layout> {
    let wsi = &header.wsi;
    let scales = wsi.scales;
    let (bw, bh) = (u64::from(wsi.block_width), u64::from(wsi.block_height));
    let padding = (3u64 << scales) - 3;
    let (width, height) = (
        wsi.padded_width.checked_sub(2 * padding),
        wsi.padded_height.checked_sub(2 * padding),
    );
    let (Some(width), Some(height)) = (width.filter(|&w| w > 0), height.filter(|&h| h > 0)) else {
        return Err(invalid(format!(
            "{name}: the iSyntax image ({} × {} pixels with padding) is smaller than its padding",
            wsi.padded_width, wsi.padded_height
        )));
    };
    let top_span_x = bw << scales;
    let top_span_y = bh << scales;
    let grid_width = wsi.padded_width.div_ceil(top_span_x) << (scales - 1);
    let grid_height = wsi.padded_height.div_ceil(top_span_y) << (scales - 1);

    let (listed, table) = match (&wsi.block_table, &wsi.cluster_table) {
        (Some(table), _) => {
            let listed = block_table(table, name)?;
            let seek = listed.iter().any(|block| block.extent.is_none());
            (
                listed,
                if seek {
                    TableKind::Seek
                } else {
                    TableKind::Full
                },
            )
        }
        (None, Some(table)) => (
            cluster_table(table, &wsi.cluster_templates, name)?,
            TableKind::Clusters,
        ),
        (None, None) => {
            return Err(invalid(format!(
                "{name}: the iSyntax header has no codeblock table"
            )));
        }
    };

    // Tile coordinates of every codeblock.
    let mut placed = Vec::new();
    placed
        .try_reserve_exact(listed.len())
        .map_err(|_| Error::OutOfMemory(listed.len()))?;
    for block in &listed {
        let bad = |what: String| {
            invalid(format!(
                "{name}: an iSyntax codeblock ({}, {}, colour {}, scale {}) {what}",
                block.x, block.y, block.colour, block.scale
            ))
        };
        if block.scale >= scales {
            return Err(bad(format!("lies beyond the {scales} scales")));
        }
        if block.colour >= 3 {
            return Err(bad("has no colour component".into()));
        }
        if block.low && block.scale != scales - 1 {
            return Err(bad("holds LL coefficients below the coarsest scale".into()));
        }
        let s = block.scale;
        let first = (3i64 << s) - 2 + if block.low { 1i64 << s } else { 0 };
        let x = block.x.saturating_sub(wsi.origin_x).saturating_sub(first);
        let y = block.y.saturating_sub(wsi.origin_y).saturating_sub(first);
        let (columns, rows) = (grid_width >> s, grid_height >> s);
        let (span_x, span_y) = (((2 * bw) << s) as i64, ((2 * bh) << s) as i64);
        if x < 0 || y < 0 || (x / span_x) as u64 >= columns || (y / span_y) as u64 >= rows {
            return Err(bad("lies outside the image".into()));
        }
        placed.push(TileKey {
            scale: s,
            x: (x / span_x) as u32,
            y: (y / span_y) as u32,
        });
    }

    // Offsets and sizes: from the seek table if the codeblock table has
    // none, indexed by block id: the tiles of the finer scales, then the
    // tile's index in its scale, LL tiles after all high-pass ones, and
    // each colour after the previous one.
    let mut extents: Vec<Extent> = Vec::with_capacity(listed.len());
    if listed.iter().any(|block| block.extent.is_none()) {
        let tile_counts: Vec<u64> = (0..scales)
            .map(|s| (grid_width >> s) * (grid_height >> s))
            .collect();
        let per_colour: u64 = tile_counts.iter().sum::<u64>() + tile_counts[scales as usize - 1];
        let ids: Vec<u64> = listed
            .iter()
            .zip(&placed)
            .map(|(block, key)| {
                let scales_before = if block.low { key.scale + 1 } else { key.scale };
                let before: u64 = tile_counts[..scales_before as usize].iter().sum();
                before
                    + u64::from(key.y) * (grid_width >> key.scale)
                    + u64::from(key.x)
                    + u64::from(block.colour) * per_colour
            })
            .collect();
        let entries = ids.iter().max().map_or(0, |max| max + 1);
        let table = seek_table(file, header.data_offset, entries, name)?;
        for id in ids {
            let at = (id * 40) as usize;
            extents.push(Extent {
                offset: u64_at(&table, at + 16).unwrap_or(0),
                size: u64_at(&table, at + 32).unwrap_or(0),
            });
        }
    } else {
        extents.extend(listed.iter().filter_map(|block| block.extent));
    }

    let mut high: HashMap<TileKey, Extents> = HashMap::new();
    let mut low: HashMap<TileKey, Extents> = HashMap::new();
    let mut duplicates = 0;
    for ((block, key), extent) in listed.iter().zip(&placed).zip(extents) {
        if extent.size > EMPTY_CODEBLOCK_BYTES {
            let end = extent.offset.checked_add(extent.size);
            if extent.size > MAX_CODEBLOCK_BYTES {
                return Err(invalid(format!(
                    "{name}: an iSyntax codeblock is {} bytes",
                    extent.size
                )));
            }
            if end.is_none_or(|end| end > file.len()) {
                return Err(invalid(format!(
                    "{name}: an iSyntax codeblock lies past the end of the file \
                     (bytes {} to {} of {}); the file may be truncated",
                    extent.offset,
                    extent.offset.saturating_add(extent.size),
                    file.len()
                )));
            }
        }
        let entry = if block.low {
            low.entry(*key).or_default()
        } else {
            high.entry(*key).or_default()
        };
        if entry[block.colour as usize].replace(extent).is_some() {
            duplicates += 1;
        }
    }

    Ok(Layout {
        scales,
        table,
        block_width: wsi.block_width,
        block_height: wsi.block_height,
        padding,
        width,
        height,
        grid_width,
        grid_height,
        high,
        low,
        duplicates,
    })
}

/// The first `entries` entries of the seek table at `offset` (40 bytes
/// each: an item tag, then the offset and the size of a codeblock, each
/// after its own tag).
fn seek_table(file: &PositionalFile, offset: u64, entries: u64, name: &str) -> Result<Vec<u8>> {
    let mut tag = [0u8; 8];
    file.read_exact_at(&mut tag, offset).map_err(|_| {
        invalid(format!(
            "{name}: the iSyntax file has no seek table after its header"
        ))
    })?;
    let (group, element, size) = tag_at(&tag, 0).unwrap_or_default();
    if (group, element) != (0x301D, 0x2015) {
        return Err(invalid(format!(
            "{name}: the iSyntax file has no seek table after its header"
        )));
    }
    let needed = entries.saturating_mul(40);
    // An undefined length (all ones) runs to the codeblocks.
    if size != u32::MAX && u64::from(size) < needed {
        return Err(invalid(format!(
            "{name}: the iSyntax seek table has {} entries, the codeblocks need {entries}",
            size / 40
        )));
    }
    Ok(file.read_vec_at(offset + 8, needed)?)
}
