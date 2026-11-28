//! Hamamatsu VMS: a key file (`.vms`) that names a grid of JPEG image
//! files per focal plane, each a JPEG with restart markers, plus a map
//! image (a low-resolution JPEG of the whole slide) and an optimisation
//! file that records where the restart intervals of the image files start.
//!
//! The layout, as OpenSlide reads it:
//!
//! - group `[Virtual Microscope Specimen]`; `NoJpegColumns` ×
//!   `NoJpegRows` image files per plane;
//! - `ImageFile(z,x,y)` names the file of column `x`, row `y` of layer `z`
//!   (`ImageFile(x,y)` is layer 0, `ImageFile(z)` column and row 0, and
//!   `ImageFile` all three 0); OpenSlide reads layer 0 only;
//! - `MapFile` names the map image, a native level of its own (of layer 0:
//!   the other layers have none, so eov box-filters theirs);
//! - `OptimisationFile` holds, for each image file of layer 0 in turn
//!   (row-major) and each of its rows of tiles, a 40-byte record whose
//!   first 8 bytes (little-endian) are the file offset of the row's first
//!   restart interval; the last record of the file may be missing.

use super::restart::{FileRef, HintLoader, Hints, Layout, TiledJpeg};
use super::{Grid, Lack, Stack, StackPlane};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use tracing::{debug, warn};

const GROUP: &str = "Virtual Microscope Specimen";
/// OpenSlide's limit for VMS key files.
const MAX_KEY_FILE_BYTES: u64 = 64 << 10;
/// Most image files of all layers together.
const MAX_JPEGS: u64 = 1 << 16;
/// Image files kept open once read; slides with more open them per read.
const MAX_KEPT_FILES: u64 = 256;
/// Bytes of one optimisation record.
const RECORD_BYTES: u64 = 40;

/// The keys of `group` in a GLib-style key file (a later key replaces an
/// earlier one, as GLib does).
pub(super) fn parse_group(text: &str, group: &str) -> BTreeMap<String, String> {
    let mut keys = BTreeMap::new();
    let mut current: Option<&str> = None;
    for line in text.lines() {
        let line = line.trim_start();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(name) = line.strip_prefix('[') {
            current = name.trim_end().strip_suffix(']');
            continue;
        }
        if current != Some(group) {
            continue;
        }
        if let Some((key, value)) = line.split_once('=') {
            keys.insert(key.trim_end().to_string(), unescape(value.trim()));
        }
    }
    keys
}

/// A key file value with GLib's escapes (`\s`, `\n`, `\t`, `\r`, `\\`).
fn unescape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut chars = value.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('s') => out.push(' '),
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('\\') => out.push('\\'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// The layer, column and row of an `ImageFile…` key (its suffix after
/// `ImageFile`).
pub(super) fn image_position(suffix: &str) -> Option<(i64, i64, i64)> {
    if suffix.is_empty() {
        return Some((0, 0, 0));
    }
    let inner = suffix.strip_prefix('(')?.strip_suffix(')')?;
    let numbers = inner
        .split(',')
        .map(|part| part.trim().parse::<i64>().ok())
        .collect::<Option<Vec<_>>>()?;
    match numbers[..] {
        [z] => Some((z, 0, 0)),
        [x, y] => Some((0, x, y)),
        [z, x, y] => Some((z, x, y)),
        _ => None,
    }
}

/// The file `value` names next to the key file in `dir`: a relative path
/// that stays in that directory.
fn member(dir: &Path, value: &str) -> Result<PathBuf, String> {
    let relative = Path::new(value);
    let plain = !value.is_empty()
        && relative
            .components()
            .all(|component| matches!(component, Component::Normal(_) | Component::CurDir));
    if plain {
        Ok(dir.join(relative))
    } else {
        Err(format!(
            "the file name {value:?} leaves the slide's directory"
        ))
    }
}

/// A JPEG image file of tiles (with restart markers, as OpenSlide
/// requires of every VMS JPEG), kept open when `keep`, with the hints
/// `hints` makes for its layout.
fn image_file(
    path: PathBuf,
    keep: bool,
    hints: impl FnOnce(&Layout) -> Option<HintLoader>,
) -> Result<TiledJpeg, String> {
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let len = std::fs::metadata(&path)
        .map_err(|error| format!("cannot read {name}: {error}"))?
        .len();
    let file = FileRef::path(path, keep);
    let header = TiledJpeg::header_at(&file, 0, len).map_err(|error| format!("{name}: {error}"))?;
    if header.restart_interval == 0 {
        return Err(format!("{name} is a JPEG without restart markers"));
    }
    let layout = Layout::of(&header, header.width, header.height)
        .map_err(|error| format!("{name}: {error}"))?;
    let hints = hints(&layout);
    TiledJpeg::new(file, 0, len, header, layout, hints).map_err(|error| format!("{name}: {error}"))
}

/// Loads the optimisation records of one image file: `rows` records from
/// record `first`.
fn optimisation_hints(path: PathBuf, first: u64, rows: u64, intervals_across: u64) -> HintLoader {
    Box::new(move || {
        let file = crate::ome_tiff::tiff::PositionalFile::open(&path).ok()?;
        let offset = first.checked_mul(RECORD_BYTES)?;
        let available = file.len().saturating_sub(offset) / RECORD_BYTES;
        let rows = rows.min(available);
        if rows == 0 {
            return None;
        }
        let data = file.read_vec_at(offset, rows * RECORD_BYTES).ok()?;
        let starts = data
            .as_chunks::<{ RECORD_BYTES as usize }>()
            .0
            .iter()
            .map(|record| {
                let [a, b, c, d, e, f, g, h, ..] = *record;
                let value = i64::from_le_bytes([a, b, c, d, e, f, g, h]);
                u64::try_from(value).unwrap_or(0)
            })
            .collect();
        Some(Hints::RowStarts {
            intervals_across,
            starts,
        })
    })
}

/// The focal planes of the VMS slide indexed by the key file at `path`,
/// or `None` when it has fewer than `fewest`.
pub(super) fn stack(path: &Path, fewest: usize) -> Result<Option<Stack>, String> {
    let len = std::fs::metadata(path)
        .map_err(|error| error.to_string())?
        .len();
    if len > MAX_KEY_FILE_BYTES {
        // Not a key file OpenSlide would have read.
        return Ok(None);
    }
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes);
    let text = String::from_utf8_lossy(bytes);
    let keys = parse_group(&text, GROUP);
    if keys.is_empty() {
        // VMU slides and other files: one plane as far as eov knows.
        return Ok(None);
    }
    let count = |key: &str| -> Result<u32, String> {
        keys.get(key)
            .and_then(|value| value.parse::<u32>().ok())
            .filter(|&value| value >= 1)
            .ok_or_else(|| format!("no valid {key}"))
    };
    let (columns, rows) = (count("NoJpegColumns")?, count("NoJpegRows")?);
    let cells = u64::from(columns) * u64::from(rows);
    if cells > MAX_JPEGS {
        return Err(format!("a grid of {columns} × {rows} image files"));
    }
    let dir = path.parent().unwrap_or(Path::new("."));
    let file_name = path.file_name().unwrap_or_default().to_string_lossy();

    // The image files of each layer, row-major.
    let mut layers: BTreeMap<i64, Vec<Option<PathBuf>>> = BTreeMap::new();
    let mut broken: BTreeMap<i64, String> = BTreeMap::new();
    for (key, value) in &keys {
        let Some(suffix) = key.strip_prefix("ImageFile") else {
            continue;
        };
        let Some((z, x, y)) = image_position(suffix) else {
            debug!("{file_name}: key {key} is not an image file position");
            continue;
        };
        let cell = (x >= 0 && y >= 0 && x < i64::from(columns) && y < i64::from(rows))
            .then(|| (y * i64::from(columns) + x) as usize);
        if !layers.contains_key(&z) && (layers.len() as u64 + 1) * cells > MAX_JPEGS {
            return Err(format!(
                "more than {MAX_JPEGS} image files ({} layers of {columns} × {rows})",
                layers.len() + 1
            ));
        }
        let files = layers
            .entry(z)
            .or_insert_with(|| vec![None; cells as usize]);
        let result = match cell {
            None => Err(format!("an image file at ({x}, {y}) outside the grid")),
            Some(cell) if files[cell].is_some() => Err(format!("two image files at ({x}, {y})")),
            Some(cell) => member(dir, value).map(|path| files[cell] = Some(path)),
        };
        if let Err(error) = result {
            broken.entry(z).or_insert(error);
        }
    }
    if layers.len() < fewest {
        return Ok(None);
    }
    if broken.contains_key(&0) || !layers.contains_key(&0) {
        return Err("layer 0 is not a full grid of image files".into());
    }
    let map = member(dir, keys.get("MapFile").ok_or("no MapFile")?)?;
    let optimisation = keys
        .get("OptimisationFile")
        .and_then(|value| member(dir, value).ok())
        .filter(|path| path.is_file());

    let keep = layers.len() as u64 * cells <= MAX_KEPT_FILES;
    // Layer 0 first: the other layers must have its image file sizes.
    let mut order: Vec<i64> = layers.keys().copied().collect();
    order.sort_by_key(|&z| (z != 0, z));
    let mut grids: BTreeMap<i64, Grid> = BTreeMap::new();
    let mut base_layouts: Vec<Layout> = Vec::new();
    for z in order {
        let Some(files) = layers.remove(&z) else {
            continue;
        };
        let grid = broken
            .get(&z)
            .map_or_else(
                || layer_grid(z, files, columns, rows, optimisation.as_ref(), keep),
                |error| Err(error.clone()),
            )
            .and_then(|grid| {
                if z != 0 && (grid_layouts(&grid) != base_layouts) {
                    return Err("its image files do not have the sizes of layer 0's".into());
                }
                Ok(grid)
            });
        match grid {
            Ok(grid) => {
                if z == 0 {
                    base_layouts = grid_layouts(&grid);
                }
                grids.insert(z, grid);
            }
            Err(error) if z == 0 => return Err(format!("layer 0: {error}")),
            Err(error) => warn!("{file_name}: layer {z} is left out: {error}"),
        }
    }
    if grids.len() < fewest {
        return Ok(None);
    }
    let map = image_file(map, keep, |_| None).map_err(|error| format!("MapFile: {error}"))?;
    let mut map = Some(Grid::single(map));
    let mut planes = Vec::new();
    let mut openslide_plane = 0;
    for (z, grid) in grids {
        if z == 0 {
            openslide_plane = planes.len();
        }
        planes.push(StackPlane {
            z,
            natives: vec![Some(grid), if z == 0 { map.take() } else { None }],
            lacks_natives: Lack::Expected,
        });
    }
    Ok(Some(Stack {
        planes,
        openslide_plane,
        z_property: Some("layer"),
    }))
}

/// The grid of image files `files` (row-major) of layer `z`.
fn layer_grid(
    z: i64,
    files: Vec<Option<PathBuf>>,
    columns: u32,
    rows: u32,
    optimisation: Option<&PathBuf>,
    keep: bool,
) -> Result<Grid, String> {
    let mut jpegs = Vec::with_capacity(files.len());
    let mut record = 0u64;
    for (cell, file) in files.into_iter().enumerate() {
        let file = file.ok_or_else(|| {
            format!(
                "no image file at ({}, {})",
                cell as u64 % u64::from(columns),
                cell as u64 / u64::from(columns)
            )
        })?;
        jpegs.push(image_file(file, keep, |layout| {
            // The optimisation records are those of layer 0's files.
            let optimisation = optimisation.filter(|_| z == 0)?;
            let first = record;
            record += u64::from(layout.tiles_down);
            Some(optimisation_hints(
                optimisation.clone(),
                first,
                u64::from(layout.tiles_down),
                u64::from(layout.intervals_across),
            ))
        })?);
    }
    Grid::new(columns, rows, jpegs)
}

fn grid_layouts(grid: &Grid) -> Vec<Layout> {
    (0..)
        .map_while(|index| grid.jpeg(index))
        .map(|jpeg| jpeg.layout)
        .collect()
}
