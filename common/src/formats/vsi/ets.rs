//! ETS files: the image pyramids of a VSI slide.
//!
//! An ETS file starts with a 64-byte `SIS` header:
//!
//! | Offset | Bytes | |
//! |---|---|---|
//! | 0 | 4 | `"SIS\0"` |
//! | 4 | 4 | header size (64) |
//! | 8 | 4 | version |
//! | 12 | 4 | coordinates per tile (`ndim`) |
//! | 16 | 8 | offset of the `ETS` header |
//! | 24 | 4 | size of the `ETS` header |
//! | 32 | 8 | offset of the tile table |
//! | 40 | 4 | tiles in the table |
//!
//! then the `ETS` header (offsets from its start):
//!
//! | Offset | Bytes | |
//! |---|---|---|
//! | 0 | 4 | `"ETS\0"` |
//! | 4 | 4 | version |
//! | 8 | 4 | pixel type (1 int8, 2 uint8, 3 int16, 4 uint16, 5 int32, 6 uint32, 7 int64, 8 uint64, 9 float, 10 double) |
//! | 12 | 4 | samples per pixel |
//! | 16 | 4 | colour space |
//! | 20 | 4 | compression (0 none, 2 JPEG, 3 JPEG 2000, 5 lossless JPEG, 8 PNG, 9 BMP) |
//! | 24 | 4 | quality |
//! | 28 | 8 | tile width and height |
//! | 108 | 40 | background value (the bytes of one pixel) |
//! | 148 | 4 | sample order of colour pixels (1) |
//! | 152 | 4 | whether a pyramid follows |
//! | 184 | 4 | number of image dimensions listed after it (newer files) |
//! | 188 | 4 each | the dimensions: width, height, then the sizes of the other dimensions (focal planes, channels, …) |
//!
//! Each entry of the tile table is `4 + 4 × ndim + 16` bytes: 4 unused
//! bytes, the tile's coordinates (column, row, one per other dimension,
//! pyramid level last), the 8-byte file offset and the 4-byte size of its
//! compressed data, and 4 unused bytes. Level `n + 1` is level `n` halved
//! (rounding up), with tiles of the same size.

use super::codec::{Compression, TileFormat};
use crate::channels::SampleType;
use crate::ome_tiff::tiff::PositionalFile;
use crate::{Error, Result};
use std::path::{Path, PathBuf};

/// Most coordinates a tile may have.
const MAX_NDIM: usize = 16;
/// Most tiles a file may list.
const MAX_TILES: u64 = 1 << 24;
/// Largest tile side.
const MAX_TILE_SIDE: u32 = 16_384;
/// Largest decoded tile.
const MAX_TILE_BYTES: u64 = 64 << 20;
/// Largest compressed tile.
const MAX_COMPRESSED_TILE: u32 = 256 << 20;
/// Longest image side.
const MAX_SIDE: u64 = 1 << 24;
/// Most pyramid levels.
const MAX_LEVELS: usize = 32;
/// Largest ETS header read.
const MAX_ETS_HEADER: u32 = 4096;

/// What the `.vsi` file says about an image, for ETS files that do not say
/// it themselves (older files list no image dimensions).
#[derive(Debug, Clone, Default)]
pub(super) struct Hints {
    /// Width and height of the full-resolution image.
    pub size: Option<(u64, u64)>,
    /// Sizes of the dimensions after width and height.
    pub extra: Vec<u32>,
}

/// One tile of the table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Tile {
    level: u32,
    plane: u32,
    row: u32,
    column: u32,
    offset: u64,
    size: u32,
}

impl Tile {
    fn key(&self) -> (u32, u32, u32, u32) {
        (self.level, self.plane, self.row, self.column)
    }
}

/// An open ETS file.
pub(super) struct Ets {
    pub path: PathBuf,
    file: PositionalFile,
    pub format: TileFormat,
    pub quality: u32,
    /// How the samples of a pixel are ordered (1 in every file seen).
    pub component_order: u32,
    /// The background value: the bytes of one pixel.
    pub background: Vec<u8>,
    /// Width and height of each level, full resolution first.
    pub levels: Vec<(u64, u64)>,
    /// Sizes of the dimensions after width and height, in the order of the
    /// tile coordinates.
    pub extra: Vec<u32>,
    /// Tiles sorted by level, plane, row and column.
    tiles: Vec<Tile>,
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(b)
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(b)
}

/// The sample type of ETS pixel type `code`.
pub(super) fn sample_type(code: u32) -> std::result::Result<SampleType, String> {
    Ok(match code {
        1 => SampleType::I8,
        2 => SampleType::U8,
        3 => SampleType::I16,
        4 => SampleType::U16,
        5 => SampleType::I32,
        6 => SampleType::U32,
        9 => SampleType::F32,
        10 => SampleType::F64,
        7 | 8 => return Err("64-bit integer pixels".to_string()),
        other => return Err(format!("pixel type {other}")),
    })
}

/// Whether `path` starts like an ETS file.
pub(super) fn is_ets(path: &Path) -> bool {
    let mut head = [0u8; 4];
    PositionalFile::open(path)
        .and_then(|file| file.read_exact_at(&mut head, 0))
        .is_ok()
        && &head == b"SIS\0"
}

impl Ets {
    /// Opens the ETS file at `path` and reads its tile table.
    pub(super) fn open(path: &Path, hints: &Hints) -> Result<Self> {
        let name = || {
            let parent = path
                .parent()
                .and_then(|p| p.file_name())
                .map(|p| format!("{}/", p.to_string_lossy()))
                .unwrap_or_default();
            format!(
                "{parent}{}",
                path.file_name().unwrap_or_default().to_string_lossy()
            )
        };
        let invalid = |message: String| Error::InvalidFormat(format!("{}: {message}", name()));
        let file = PositionalFile::open(path)?;
        let len = file.len();
        let mut sis = [0u8; 64];
        file.read_exact_at(&mut sis, 0)
            .map_err(|_| invalid("not an ETS file (too short)".into()))?;
        if &sis[0..4] != b"SIS\0" {
            return Err(invalid("not an ETS file".into()));
        }
        let ndim = u32_at(&sis, 12) as usize;
        if !(3..=MAX_NDIM).contains(&ndim) {
            return Err(invalid(format!("tiles have {ndim} coordinates")));
        }
        let header_offset = u64_at(&sis, 16);
        let header_size = u32_at(&sis, 24);
        let table_offset = u64_at(&sis, 32);
        let tile_count = u64::from(u32_at(&sis, 40));
        if !(156..=MAX_ETS_HEADER).contains(&header_size) {
            return Err(invalid(format!("an ETS header of {header_size} bytes")));
        }
        let header = file
            .read_vec_at(header_offset, u64::from(header_size))
            .map_err(|error| invalid(format!("the ETS header is unreadable: {error}")))?;
        if &header[0..4] != b"ETS\0" {
            return Err(invalid("no ETS header".into()));
        }
        let sample_type = sample_type(u32_at(&header, 8))
            .map_err(|what| Error::Unsupported(format!("{}: {what}", name())))?;
        let components = u32_at(&header, 12);
        if !(1..=16).contains(&components) {
            return Err(invalid(format!("{components} samples per pixel")));
        }
        let compression = Compression::from_code(u32_at(&header, 20));
        let quality = u32_at(&header, 24);
        let (tile_width, tile_height) = (u32_at(&header, 28), u32_at(&header, 32));
        if !(1..=MAX_TILE_SIDE).contains(&tile_width) || !(1..=MAX_TILE_SIDE).contains(&tile_height)
        {
            return Err(invalid(format!(
                "tiles of {tile_width} × {tile_height} pixels"
            )));
        }
        let tile_bytes = u64::from(tile_width)
            * u64::from(tile_height)
            * u64::from(components)
            * sample_type.bytes() as u64;
        if tile_bytes > MAX_TILE_BYTES {
            return Err(invalid(format!(
                "tiles of {} MiB (at most {} MiB)",
                tile_bytes >> 20,
                MAX_TILE_BYTES >> 20
            )));
        }
        let pixel_bytes = (components as usize * sample_type.bytes()).min(40);
        let background = header[108..108 + pixel_bytes].to_vec();
        let component_order = u32_at(&header, 148);
        // The image dimensions, in newer files.
        let mut sizes = Vec::new();
        if header.len() >= 188 {
            let listed = u32_at(&header, 184) as usize;
            if listed <= (header.len() - 188) / 4 {
                sizes = (0..listed).map(|i| u32_at(&header, 188 + 4 * i)).collect();
            }
        }
        let format = TileFormat {
            width: tile_width,
            height: tile_height,
            components: components as u16,
            sample_type,
            compression,
        };

        // The tile table.
        let entry = 4 + 4 * ndim as u64 + 16;
        if tile_count == 0 {
            return Err(invalid("the file lists no tiles".into()));
        }
        if tile_count > MAX_TILES {
            return Err(invalid(format!("the file lists {tile_count} tiles")));
        }
        let table_len = tile_count * entry;
        if table_offset
            .checked_add(table_len)
            .is_none_or(|end| end > len)
        {
            return Err(invalid(
                "the tile table lies past the end of the file".into(),
            ));
        }
        let mut coords = Vec::new();
        let mut locations = Vec::new();
        coords
            .try_reserve_exact(tile_count as usize * ndim)
            .and_then(|()| locations.try_reserve_exact(tile_count as usize))
            .map_err(|_| Error::OutOfMemory(table_len as usize))?;
        let per_chunk = 65_536u64;
        let mut done = 0u64;
        while done < tile_count {
            let count = per_chunk.min(tile_count - done);
            let bytes = file
                .read_vec_at(table_offset + done * entry, count * entry)
                .map_err(|error| invalid(format!("the tile table is unreadable: {error}")))?;
            for raw in bytes.chunks_exact(entry as usize) {
                let mut negative = false;
                for k in 0..ndim {
                    let value = u32_at(raw, 4 + 4 * k);
                    negative |= value > i32::MAX as u32;
                    coords.push(value);
                }
                let at = 4 + 4 * ndim;
                let (offset, size) = (u64_at(raw, at), u32_at(raw, at + 8));
                // Negative coordinates and empty entries hold no tile.
                locations.push(if negative { (0, 0) } else { (offset, size) });
            }
            done += count;
        }

        // Sizes of the dimensions after column and row (the level is last).
        let slots = ndim - 3;
        let listed_extra: Vec<u32> = if sizes.len() >= 2 {
            sizes[2..].to_vec()
        } else {
            hints.extra.clone()
        };
        let mut extra = Vec::with_capacity(slots);
        for k in 0..slots {
            let used = coords
                .chunks_exact(ndim)
                .zip(&locations)
                .filter(|(_, location)| location.1 != 0)
                .map(|(c, _)| c[2 + k])
                .max()
                .unwrap_or(0);
            extra.push(match listed_extra.get(k) {
                Some(&size) if size > 0 => size,
                _ => used.saturating_add(1),
            });
        }
        extra
            .iter()
            .try_fold(1u64, |planes, &size| {
                planes
                    .checked_mul(u64::from(size))
                    .filter(|&p| p <= u64::from(u32::MAX))
            })
            .ok_or_else(|| invalid(format!("an image of {extra:?} planes")))?;

        // Full-resolution size: listed, from the .vsi file, or the extent
        // of the tiles.
        let base = if sizes.len() >= 2 && sizes[0] > 0 && sizes[1] > 0 {
            (u64::from(sizes[0]), u64::from(sizes[1]))
        } else if let Some(size) = hints.size.filter(|&(w, h)| w > 0 && h > 0) {
            size
        } else {
            let (mut columns, mut rows) = (0u64, 0u64);
            for (c, location) in coords.chunks_exact(ndim).zip(&locations) {
                if location.1 != 0 && c[ndim - 1] == 0 {
                    columns = columns.max(u64::from(c[0]) + 1);
                    rows = rows.max(u64::from(c[1]) + 1);
                }
            }
            (
                columns * u64::from(tile_width),
                rows * u64::from(tile_height),
            )
        };
        if base.0 == 0 || base.1 == 0 || base.0 > MAX_SIDE || base.1 > MAX_SIDE {
            return Err(invalid(format!(
                "an image of {} × {} pixels",
                base.0, base.1
            )));
        }
        let mut levels = vec![base];
        while levels.len() < MAX_LEVELS {
            let (w, h) = levels[levels.len() - 1];
            if w == 1 && h == 1 {
                break;
            }
            levels.push((w.div_ceil(2), h.div_ceil(2)));
        }

        let mut tiles = Vec::new();
        tiles
            .try_reserve_exact(locations.len())
            .map_err(|_| Error::OutOfMemory(locations.len() * std::mem::size_of::<Tile>()))?;
        for (c, &(offset, size)) in coords.chunks_exact(ndim).zip(&locations) {
            if size == 0 || offset == 0 {
                continue;
            }
            let level = c[ndim - 1] as usize;
            let Some(&(w, h)) = levels.get(level) else {
                continue;
            };
            let (column, row) = (c[0], c[1]);
            if u64::from(column) >= w.div_ceil(u64::from(tile_width))
                || u64::from(row) >= h.div_ceil(u64::from(tile_height))
            {
                continue;
            }
            let mut plane = 0u64;
            let mut stride = 1u64;
            let mut inside = true;
            for (k, &size) in extra.iter().enumerate() {
                let value = c[2 + k];
                inside &= value < size;
                plane += u64::from(value) * stride;
                stride *= u64::from(size);
            }
            if !inside {
                continue;
            }
            tiles.push(Tile {
                level: level as u32,
                plane: plane as u32,
                row,
                column,
                offset,
                size,
            });
        }
        drop(coords);
        tiles.sort_by_key(Tile::key);
        tiles.dedup_by_key(|tile| tile.key());
        // The pyramid: the levels from full resolution down that have tiles.
        let mut count = 0;
        for (index, _) in levels.iter().enumerate() {
            let has_tiles = tiles
                .binary_search_by_key(&(index as u32), |tile| tile.level)
                .is_ok();
            if !has_tiles {
                break;
            }
            count = index + 1;
        }
        if count == 0 {
            return Err(invalid("the file has no tiles at full resolution".into()));
        }
        levels.truncate(count);
        tiles.retain(|tile| (tile.level as usize) < count);
        Ok(Self {
            path: path.to_path_buf(),
            file,
            format,
            quality,
            component_order,
            background,
            levels,
            extra,
            tiles,
        })
    }

    /// Planes of the image (the product of the sizes after width and
    /// height).
    pub(super) fn planes(&self) -> u64 {
        self.extra.iter().map(|&size| u64::from(size)).product()
    }

    /// The plane at `coordinates` (one per dimension after width and
    /// height), if they are in range.
    pub(super) fn plane(&self, coordinates: &[u32]) -> Option<u32> {
        if coordinates.len() != self.extra.len() {
            return None;
        }
        let mut plane = 0u64;
        let mut stride = 1u64;
        for (&value, &size) in coordinates.iter().zip(&self.extra) {
            if value >= size {
                return None;
            }
            plane += u64::from(value) * stride;
            stride *= u64::from(size);
        }
        u32::try_from(plane).ok()
    }

    /// The tile at `column`, `row` of `level` and `plane`, as an index for
    /// [`Self::read_tile`]; `None` where the file holds no tile.
    pub(super) fn find(&self, level: u32, plane: u32, column: u64, row: u64) -> Option<u32> {
        let key = (
            level,
            plane,
            u32::try_from(row).ok()?,
            u32::try_from(column).ok()?,
        );
        let index = self.tiles.binary_search_by_key(&key, Tile::key).ok()?;
        u32::try_from(index).ok()
    }

    /// Some tile of `level` (for checking what the tiles hold).
    pub(super) fn any_tile(&self, level: u32) -> Option<u32> {
        let start = self.tiles.partition_point(|tile| tile.level < level);
        (self.tiles.get(start)?.level == level).then_some(start as u32)
    }

    /// Tiles across and down `level`.
    pub(super) fn grid(&self, level: usize) -> (u64, u64) {
        let (w, h) = self.levels[level];
        (
            w.div_ceil(u64::from(self.format.width)),
            h.div_ceil(u64::from(self.format.height)),
        )
    }

    /// The compressed bytes of tile `index`.
    pub(super) fn read_tile(&self, index: u32) -> std::io::Result<Vec<u8>> {
        let bad = |message: String| std::io::Error::new(std::io::ErrorKind::InvalidData, message);
        let tile = self
            .tiles
            .get(index as usize)
            .ok_or_else(|| bad(format!("no tile {index}")))?;
        if tile.size > MAX_COMPRESSED_TILE {
            return Err(bad(format!("a tile of {} bytes", tile.size)));
        }
        self.file.read_vec_at(tile.offset, u64::from(tile.size))
    }

    /// File name with its stack folder (`stack10002/frame_t.ets`), for
    /// messages.
    pub(super) fn name(&self) -> String {
        let parent = self
            .path
            .parent()
            .and_then(|p| p.file_name())
            .map(|p| format!("{}/", p.to_string_lossy()))
            .unwrap_or_default();
        format!(
            "{parent}{}",
            self.path.file_name().unwrap_or_default().to_string_lossy()
        )
    }
}

#[cfg(test)]
pub(super) mod build {
    //! Writes ETS files for tests.

    /// A tile: coordinates (column, row, other dimensions…, level) and
    /// its compressed bytes.
    pub struct TileSpec {
        pub coords: Vec<u32>,
        pub data: Vec<u8>,
    }

    /// An ETS file's header fields.
    pub struct EtsSpec {
        pub pixel_type: u32,
        pub components: u32,
        pub compression: u32,
        pub tile: (u32, u32),
        pub background: Vec<u8>,
        /// Image dimensions (empty: an older file that lists none).
        pub sizes: Vec<u32>,
        pub ndim: u32,
    }

    pub fn write(spec: &EtsSpec, tiles: &[TileSpec]) -> Vec<u8> {
        let mut out = vec![0u8; 64 + 228];
        out[0..4].copy_from_slice(b"SIS\0");
        out[4..8].copy_from_slice(&64u32.to_le_bytes());
        out[8..12].copy_from_slice(&3u32.to_le_bytes());
        out[12..16].copy_from_slice(&spec.ndim.to_le_bytes());
        out[16..24].copy_from_slice(&64u64.to_le_bytes());
        out[24..28].copy_from_slice(&228u32.to_le_bytes());
        let ets = 64;
        out[ets..ets + 4].copy_from_slice(b"ETS\0");
        let mut put = |at: usize, value: u32| {
            out[ets + at..ets + at + 4].copy_from_slice(&value.to_le_bytes());
        };
        put(4, 0x30006);
        put(8, spec.pixel_type);
        put(12, spec.components);
        put(16, if spec.components == 3 { 4 } else { 1 });
        put(20, spec.compression);
        put(24, 90);
        put(28, spec.tile.0);
        put(32, spec.tile.1);
        put(36, 1);
        put(148, if spec.components == 3 { 1 } else { u32::MAX });
        put(152, 1);
        put(184, spec.sizes.len() as u32);
        for (i, size) in spec.sizes.iter().enumerate() {
            put(188 + 4 * i, *size);
        }
        out[ets + 108..ets + 108 + spec.background.len()].copy_from_slice(&spec.background);
        let mut locations = Vec::new();
        for tile in tiles {
            locations.push((out.len() as u64, tile.data.len() as u32));
            out.extend_from_slice(&tile.data);
        }
        let table = out.len() as u64;
        for (tile, (offset, size)) in tiles.iter().zip(locations) {
            out.extend_from_slice(&spec.ndim.to_le_bytes());
            for c in &tile.coords {
                out.extend_from_slice(&c.to_le_bytes());
            }
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        out[32..40].copy_from_slice(&table.to_le_bytes());
        out[40..44].copy_from_slice(&(tiles.len() as u32).to_le_bytes());
        let end = out.len() as u64;
        out[48..56].copy_from_slice(&end.to_le_bytes());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::build::*;
    use super::*;

    fn raw_tiles(width: u32, height: u32, levels: u32) -> Vec<TileSpec> {
        let mut tiles = Vec::new();
        let (mut w, mut h) = (width, height);
        for level in 0..levels {
            for row in 0..h.div_ceil(4) {
                for column in 0..w.div_ceil(4) {
                    tiles.push(TileSpec {
                        coords: vec![column, row, 0, level],
                        data: vec![(level * 50 + row * 10 + column) as u8; 16],
                    });
                }
            }
            (w, h) = (w.div_ceil(2), h.div_ceil(2));
        }
        tiles
    }

    fn spec(sizes: Vec<u32>) -> EtsSpec {
        EtsSpec {
            pixel_type: 2,
            components: 1,
            compression: 0,
            tile: (4, 4),
            background: vec![255],
            sizes,
            ndim: 4,
        }
    }

    #[test]
    fn tables_index_tiles_by_level_plane_row_and_column() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("frame_t.ets");
        let mut tiles = raw_tiles(10, 7, 3);
        // A duplicate (ignored) and a tile outside the grid (ignored).
        tiles.push(TileSpec {
            coords: vec![0, 0, 0, 0],
            data: vec![99; 16],
        });
        tiles.push(TileSpec {
            coords: vec![9, 0, 0, 0],
            data: vec![99; 16],
        });
        std::fs::write(&path, write(&spec(vec![10, 7]), &tiles)).unwrap();
        let ets = Ets::open(&path, &Hints::default()).unwrap();
        assert_eq!(ets.levels, vec![(10, 7), (5, 4), (3, 2)]);
        assert_eq!(ets.extra, vec![1]);
        assert_eq!(ets.grid(0), (3, 2));
        let index = ets.find(1, 0, 1, 0).unwrap();
        assert_eq!(ets.read_tile(index).unwrap(), vec![51; 16]);
        assert_eq!(
            ets.read_tile(ets.find(0, 0, 0, 0).unwrap()).unwrap(),
            vec![0; 16]
        );
        assert!(ets.find(0, 0, 9, 0).is_none());
        assert!(ets.find(3, 0, 0, 0).is_none());
        assert_eq!(
            ets.name(),
            format!(
                "{}/frame_t.ets",
                dir.path().file_name().unwrap().to_string_lossy()
            )
        );
    }

    #[test]
    fn older_files_take_their_size_from_the_vsi_or_the_tiles() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("frame_t.ets");
        std::fs::write(&path, write(&spec(Vec::new()), &raw_tiles(10, 7, 2))).unwrap();
        let hinted = Ets::open(
            &path,
            &Hints {
                size: Some((9, 6)),
                extra: Vec::new(),
            },
        )
        .unwrap();
        assert_eq!(hinted.levels[0], (9, 6));
        let guessed = Ets::open(&path, &Hints::default()).unwrap();
        assert_eq!(guessed.levels[0], (12, 8), "the extent of the tiles");
    }

    #[test]
    fn damaged_files_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("frame_t.ets");
        let good = write(&spec(vec![10, 7]), &raw_tiles(10, 7, 2));
        let check = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            Ets::open(&path, &Hints::default())
        };
        assert!(check(&good).is_ok());
        for len in [0, 10, 63, 64, 200, 300] {
            assert!(check(&good[..len]).is_err(), "{len} bytes");
        }
        let patched = |at: usize, value: &[u8]| {
            let mut bytes = good.clone();
            bytes[at..at + value.len()].copy_from_slice(value);
            check(&bytes)
        };
        assert!(patched(12, &99u32.to_le_bytes()).is_err(), "ndim");
        assert!(patched(40, &u32::MAX.to_le_bytes()).is_err(), "tile count");
        assert!(
            patched(32, &u64::MAX.to_le_bytes()).is_err(),
            "table offset"
        );
        assert!(patched(64 + 28, &0u32.to_le_bytes()).is_err(), "tile width");
        assert!(
            patched(64 + 28, &100_000u32.to_le_bytes()).is_err(),
            "tile width"
        );
        assert!(
            matches!(
                patched(64 + 8, &7u32.to_le_bytes()),
                Err(Error::Unsupported(_))
            ),
            "64-bit pixels"
        );
        assert!(patched(64 + 188, &u32::MAX.to_le_bytes()).is_err(), "width");
        // A tile pointing past the end of the file: opens, the tile read fails.
        let mut bytes = good.clone();
        let table = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
        bytes[table + 4 + 16..table + 4 + 24].copy_from_slice(&(1u64 << 40).to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        let ets = Ets::open(&path, &Hints::default()).unwrap();
        assert!(ets.read_tile(ets.find(0, 0, 0, 0).unwrap()).is_err());
        // Random damage never panics.
        let mut state = 0x1234_5678_u32;
        for _ in 0..300 {
            let mut bytes = good.clone();
            for _ in 0..4 {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let at = state as usize % bytes.len();
                bytes[at] = (state >> 8) as u8;
            }
            let _ = check(&bytes);
        }
    }
}
