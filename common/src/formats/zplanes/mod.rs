//! The focal planes of Hamamatsu NDPI and VMS Z-stacks that OpenSlide does
//! not show: it reads one plane (focal plane 0 of an NDPI file, layer 0 of
//! a VMS slide). [`extend`] adds the others on top of the slide OpenSlide
//! opened: reads of OpenSlide's plane still go to OpenSlide, reads of the
//! other planes to eov's decoder of the same JPEGs ([`restart`]: NDPI
//! levels and VMS image files are JPEGs whose restart intervals are tiles).
//!
//! The planes are ordered by their Z value in the file (NDPI focal planes
//! -2..2 become planes 0..4) and the slide opens on OpenSlide's plane. The
//! other planes have OpenSlide's level geometry exactly: OpenSlide shows
//! each native JPEG level and, where the tiles divide by 2, 4 or 8, the
//! same level decoded at that JPEG scale; eov decodes those at full
//! resolution and box-filters them. A level a plane does not have (the map
//! image of a VMS slide exists for layer 0 only) is box-filtered from the
//! next finer level of that plane: the first look at the coarse levels of
//! such a plane decodes its whole layer, later ones read cached tiles.
//! Planes or levels that cannot be read are left out with a warning in the
//! log, and a slide whose geometry eov does not recognise is shown as
//! OpenSlide opened it.
//!
//! The planes' Z values are published in the slide's properties, next to
//! the ones OpenSlide publishes, as `hamamatsu.focal-planes` (how many) and
//!
//! - NDPI: `hamamatsu.focal-plane[i].z-offset`, the `NDPI_FOCAL_PLANE` tag
//!   (65424) of the plane's levels;
//! - VMS: `hamamatsu.focal-plane[i].layer`, the layer of its
//!   `ImageFile(z,x,y)` keys. Their spacing is the key file's
//!   `LayerSpacing` (`hamamatsu.LayerSpacing`; meaningless in files with
//!   one layer, so eov does not multiply it out).

mod ndpi;
mod reader;
mod restart;
#[cfg(test)]
mod tests;
mod vms;

use crate::formats::raster::{self, RasterKind, RasterLevel, RasterSlide};
use crate::imaging::RgbaImageData;
use crate::wsi::source::{Opened, Pin, Region, SlideSource};
use crate::wsi::{AlphaMode, HealthState, SlideHealth, WsiLevel};
use crate::{Error, Result};
use reader::{PlaneReader, ReaderPlane, Recipe};
use restart::TiledJpeg;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use tracing::{debug, info, warn};

/// `opened`, a slide OpenSlide opened from `path`, with the focal planes
/// OpenSlide leaves out, when it has any; otherwise as it is. Never fails:
/// planes that cannot be read are left out with a warning in the log.
pub(crate) fn extend(path: &Path, opened: Opened) -> Opened {
    if opened.properties.vendor.as_deref() != Some("hamamatsu") {
        return opened;
    }
    let file_name = path.file_name().unwrap_or_default().to_string_lossy();
    let zstack = find_stack(path, 2)
        .and_then(|stack| match stack {
            Some(stack) => ZStack::build(path, stack, &opened.properties.levels, 2),
            None => Ok(None),
        })
        .unwrap_or_else(|error| {
            warn!("{file_name}: eov shows only the focal plane OpenSlide reads: {error}");
            None
        });
    match zstack {
        Some(zstack) => zstack.wrap(path, opened),
        None => opened,
    }
}

/// The planes of the Hamamatsu slide at `path`, an NDPI file (a TIFF) or a
/// VMS index (a key file); `None` when it has fewer than `fewest`.
fn find_stack(path: &Path, fewest: usize) -> std::result::Result<Option<Stack>, String> {
    let mut head = [0u8; 4];
    let read = std::fs::File::open(path)
        .and_then(|mut file| std::io::Read::read(&mut file, &mut head))
        .map_err(|error| format!("cannot read the file: {error}"))?;
    if ndpi::is_ndpi_header(&head[..read]) {
        ndpi::stack(path, fewest)
    } else if head[..read].starts_with(b"MM\0*") {
        // Hamamatsu scanners write little-endian files.
        Err("a big-endian TIFF".into())
    } else {
        vms::stack(path, fewest)
    }
}

/// What a plane lacking a native level means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lack {
    /// The file should have had it (logged as a warning).
    Unexpected,
    /// The format keeps it for OpenSlide's plane only (the VMS map).
    Expected,
}

/// One focal plane of a Hamamatsu slide.
struct StackPlane {
    /// The plane's Z value in the file.
    z: i64,
    /// Its native levels, in the order of OpenSlide's plane's; `None`
    /// where it has none.
    natives: Vec<Option<Grid>>,
    lacks_natives: Lack,
}

/// The focal planes of a Hamamatsu slide.
struct Stack {
    /// In Z order.
    planes: Vec<StackPlane>,
    /// The plane OpenSlide reads; it has every native level.
    openslide_plane: usize,
    /// The name of the planes' Z values in the properties.
    z_property: Option<&'static str>,
}

/// A native pyramid level of one focal plane: a grid of JPEGs of tiles
/// (one JPEG in NDPI files), whose tiles OpenSlide places on one grid of
/// the first JPEG's tile size.
struct Grid {
    /// Row-major.
    jpegs: Vec<TiledJpeg>,
    columns: u32,
    rows: u32,
    /// The level's size: the first row's widths and the first column's
    /// heights.
    width: u64,
    height: u64,
    tile_width: u32,
    tile_height: u32,
    /// Whole tiles across the first row and down the first column.
    tiles_across: u64,
    tiles_down: u64,
}

impl Grid {
    /// A level of one JPEG.
    fn single(jpeg: TiledJpeg) -> Self {
        let layout = jpeg.layout;
        Self {
            columns: 1,
            rows: 1,
            width: u64::from(layout.width),
            height: u64::from(layout.height),
            tile_width: layout.tile_width,
            tile_height: layout.tile_height,
            tiles_across: u64::from(layout.tiles_across),
            tiles_down: u64::from(layout.tiles_down),
            jpegs: vec![jpeg],
        }
    }

    /// A level of `columns` × `rows` JPEGs (row-major), whose tiles must
    /// all have the first JPEG's size and whose JPEGs must have as many
    /// tiles across and down as the first except in the last column and
    /// row (as OpenSlide requires).
    fn new(columns: u32, rows: u32, jpegs: Vec<TiledJpeg>) -> std::result::Result<Self, String> {
        if columns == 0 || rows == 0 || jpegs.len() as u64 != u64::from(columns) * u64::from(rows) {
            return Err(format!(
                "{} JPEGs for a grid of {columns} × {rows}",
                jpegs.len()
            ));
        }
        let first = jpegs[0].layout;
        for (index, jpeg) in jpegs.iter().enumerate() {
            let layout = jpeg.layout;
            let (column, row) = (index as u32 % columns, index as u32 / columns);
            if (layout.tile_width, layout.tile_height) != (first.tile_width, first.tile_height)
                || (column + 1 != columns && layout.tiles_across != first.tiles_across)
                || (row + 1 != rows && layout.tiles_down != first.tiles_down)
            {
                return Err(format!(
                    "JPEG ({column}, {row}) has tiles of {} × {} pixels, {} across and {} down; \
                     the first has tiles of {} × {}, {} across and {} down",
                    layout.tile_width,
                    layout.tile_height,
                    layout.tiles_across,
                    layout.tiles_down,
                    first.tile_width,
                    first.tile_height,
                    first.tiles_across,
                    first.tiles_down
                ));
            }
        }
        let first_row = &jpegs[..columns as usize];
        let first_column = || jpegs.iter().step_by(columns as usize);
        Ok(Self {
            width: first_row.iter().map(|j| u64::from(j.layout.width)).sum(),
            height: first_column().map(|j| u64::from(j.layout.height)).sum(),
            tile_width: first.tile_width,
            tile_height: first.tile_height,
            tiles_across: first_row
                .iter()
                .map(|j| u64::from(j.layout.tiles_across))
                .sum(),
            tiles_down: first_column().map(|j| u64::from(j.layout.tiles_down)).sum(),
            columns,
            rows,
            jpegs,
        })
    }

    /// The JPEG holding tile (`column`, `row`) of the level, and the tile's
    /// column and row in it, as OpenSlide finds them.
    fn locate(&self, column: u64, row: u64) -> Option<(usize, u32, u32)> {
        let first = self.jpegs.first()?.layout;
        let (across, down) = (u64::from(first.tiles_across), u64::from(first.tiles_down));
        if across == 0 || down == 0 {
            return None;
        }
        let (jpeg_column, jpeg_row) = (column / across, row / down);
        if jpeg_column >= u64::from(self.columns) || jpeg_row >= u64::from(self.rows) {
            return None;
        }
        let index = (jpeg_row * u64::from(self.columns) + jpeg_column) as usize;
        let layout = self.jpegs.get(index)?.layout;
        let (local_column, local_row) = ((column % across) as u32, (row % down) as u32);
        (local_column < layout.tiles_across && local_row < layout.tiles_down).then_some((
            index,
            local_column,
            local_row,
        ))
    }

    fn jpeg(&self, index: usize) -> Option<&TiledJpeg> {
        self.jpegs.get(index)
    }
}

/// A level OpenSlide makes: native level `native` decoded at JPEG scale
/// 1/`scale`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Made {
    width: u64,
    height: u64,
    native: usize,
    scale: u32,
}

/// The levels OpenSlide makes of a Hamamatsu slide's native levels (in
/// file order, widest first), widest first: each native level and, for
/// scales 2, 4 and 8 that divide its tiles, the level decoded at that
/// scale; a level replaces an earlier one of the same width.
fn openslide_levels(natives: &[&Grid]) -> Vec<Made> {
    let mut by_width: BTreeMap<u64, Made> = BTreeMap::new();
    for (native, grid) in natives.iter().enumerate() {
        by_width.insert(
            grid.width,
            Made {
                width: grid.width,
                height: grid.height,
                native,
                scale: 1,
            },
        );
        for scale in [2u32, 4, 8] {
            if grid.tile_width.is_multiple_of(scale) && grid.tile_height.is_multiple_of(scale) {
                let width = grid.width / u64::from(scale);
                by_width.insert(
                    width,
                    Made {
                        width,
                        height: grid.height / u64::from(scale),
                        native,
                        scale,
                    },
                );
            }
        }
    }
    by_width.into_values().rev().collect()
}

/// A slide's planes, ready to read.
struct ZStack {
    reader: PlaneReader,
    planes: u32,
    openslide_plane: u32,
    properties: BTreeMap<String, String>,
}

impl ZStack {
    /// The planes of `stack` with the level geometry of `levels`
    /// (OpenSlide's), or `None` when fewer than `fewest` can be read.
    fn build(
        path: &Path,
        stack: Stack,
        levels: &[WsiLevel],
        fewest: usize,
    ) -> std::result::Result<Option<Self>, String> {
        let file_name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let Stack {
            planes,
            openslide_plane,
            z_property,
        } = stack;
        let base = planes
            .get(openslide_plane)
            .ok_or("no plane of OpenSlide's")?;
        let natives: Vec<&Grid> = base
            .natives
            .iter()
            .map(|native| native.as_ref().ok_or("OpenSlide's plane lacks a level"))
            .collect::<std::result::Result<_, _>>()?;
        let made = openslide_levels(&natives);
        if made.len() != levels.len() {
            return Err(format!(
                "OpenSlide has {} levels, eov expected {}",
                levels.len(),
                made.len()
            ));
        }
        for (index, (made, level)) in made.iter().zip(levels).enumerate() {
            let grid = natives[made.native];
            let tile = (grid.tile_width / made.scale, grid.tile_height / made.scale);
            if (made.width, made.height) != (level.width, level.height)
                || level
                    .tile_width
                    .zip(level.tile_height)
                    .is_some_and(|size| size != tile)
            {
                return Err(format!(
                    "OpenSlide's level {index} is {} × {}, eov expected {} × {}",
                    level.width, level.height, made.width, made.height
                ));
            }
        }
        let sizes: Vec<(u64, u64)> = levels.iter().map(|l| (l.width, l.height)).collect();
        let mut reader_planes = Vec::new();
        let mut z_values = Vec::new();
        let mut first_plane = 0;
        for (index, plane) in planes.into_iter().enumerate() {
            let is_openslide = index == openslide_plane;
            let StackPlane {
                z,
                mut natives,
                lacks_natives,
            } = plane;
            if !is_openslide {
                // A plane whose first tile does not decode is not read.
                for (n, native) in natives.iter_mut().enumerate() {
                    if let Some(grid) = native
                        && let Err(error) = reader::check(grid)
                    {
                        warn!(
                            "{file_name}: level {n} of focal plane {z} cannot be read and is \
                             left out: {error}"
                        );
                        *native = None;
                    }
                }
            }
            let mut recipes = Vec::with_capacity(made.len());
            for (level, made) in made.iter().enumerate() {
                let usable = natives[made.native].as_ref().is_some_and(|grid| {
                    grid.tile_width.is_multiple_of(made.scale)
                        && grid.tile_height.is_multiple_of(made.scale)
                });
                recipes.push(if usable {
                    Recipe::Jpeg {
                        native: made.native,
                        scale: made.scale,
                    }
                } else if level == 0 {
                    break;
                } else {
                    Recipe::filtered(sizes[level - 1], sizes[level])
                });
            }
            if recipes.len() < made.len() {
                warn!("{file_name}: focal plane {z} has no full-resolution level; it is left out");
                continue;
            }
            let filtered = recipes
                .iter()
                .filter(|recipe| matches!(recipe, Recipe::Filtered { .. }))
                .count();
            if filtered > 0 && !is_openslide {
                let message = format!(
                    "{file_name}: focal plane {z} lacks {filtered} of the {} levels; eov \
                     box-filters them from the plane's finer levels",
                    made.len()
                );
                match lacks_natives {
                    Lack::Unexpected => warn!("{message}"),
                    Lack::Expected => info!("{message}"),
                }
            }
            if is_openslide {
                first_plane = reader_planes.len();
            }
            z_values.push(z);
            reader_planes.push(ReaderPlane {
                z,
                natives,
                recipes,
            });
        }
        if reader_planes.len() < fewest {
            return Ok(None);
        }
        let count = reader_planes.len();
        let mut properties = BTreeMap::new();
        properties.insert("hamamatsu.focal-planes".to_string(), count.to_string());
        if let Some(name) = z_property {
            for (index, z) in z_values.iter().enumerate() {
                properties.insert(
                    format!("hamamatsu.focal-plane[{index}].{name}"),
                    z.to_string(),
                );
            }
        }
        debug!("{file_name}: {count} focal planes, OpenSlide's is plane {first_plane}");
        Ok(Some(Self {
            reader: PlaneReader::new(file_name, sizes, reader_planes),
            planes: count as u32,
            openslide_plane: first_plane as u32,
            properties,
        }))
    }

    /// These planes as a slide of every plane (OpenSlide's too) with
    /// `levels` (OpenSlide's), and the properties to publish.
    fn into_slide(
        self,
        levels: &[WsiLevel],
        background: [u8; 3],
    ) -> (RasterSlide, BTreeMap<String, String>) {
        let levels = levels
            .iter()
            .map(|level| RasterLevel {
                width: level.width,
                height: level.height,
                downsample: level.downsample,
                tile_width: level.tile_width,
                tile_height: level.tile_height,
            })
            .collect();
        let slide = RasterSlide {
            focal_planes: self.planes,
            initial_focal_plane: self.openslide_plane,
            background,
            ..RasterSlide::new(Box::new(self.reader), levels, RasterKind::Rgb, "hamamatsu")
        };
        (slide, self.properties)
    }

    /// `opened` with these planes.
    fn wrap(self, path: &Path, opened: Opened) -> Opened {
        let (focal_planes, openslide_plane) = (self.planes, self.openslide_plane);
        let (slide, properties) = self.into_slide(
            &opened.properties.levels,
            opened.properties.background_color,
        );
        let planes = match raster::open(path, slide) {
            Ok(planes) => planes.source,
            Err(error) => {
                warn!(
                    "{}: eov shows only the focal plane OpenSlide reads: {error}",
                    path.file_name().unwrap_or_default().to_string_lossy()
                );
                return opened;
            }
        };
        let Opened {
            source,
            properties: wsi_properties,
            mut property_map,
            associated_images,
        } = opened;
        property_map.extend(properties);
        Opened {
            source: Box::new(ZStackSource {
                inner: source,
                planes,
                focal_planes,
                openslide_plane,
                focal_plane: AtomicU32::new(openslide_plane),
            }),
            properties: wsi_properties,
            property_map,
            associated_images,
        }
    }
}

/// OpenSlide's source with the other focal planes: reads of OpenSlide's
/// plane go to OpenSlide, the others to eov's decoder.
struct ZStackSource {
    inner: Box<dyn SlideSource>,
    /// Reads every plane but OpenSlide's.
    planes: Box<dyn SlideSource>,
    focal_planes: u32,
    openslide_plane: u32,
    focal_plane: AtomicU32,
}

impl ZStackSource {
    fn read(&self, region: Region, mode: AlphaMode, out: &mut [u8], z: u32) -> Result<()> {
        if z == self.openslide_plane {
            return self.inner.read_region_into(region, mode, out);
        }
        let pin = Pin {
            focal_plane: z,
            time_point: 0,
            compositor: None,
        };
        self.planes.read_pinned_into(region, mode, out, &pin)
    }
}

impl SlideSource for ZStackSource {
    fn read_region_into(&self, region: Region, mode: AlphaMode, out: &mut [u8]) -> Result<()> {
        self.read(region, mode, out, self.focal_plane())
    }

    fn read_associated_image(&self, name: &str, mode: AlphaMode) -> Result<RgbaImageData> {
        self.inner.read_associated_image(name, mode)
    }

    fn icc_profile(&self) -> Result<Option<Vec<u8>>> {
        self.inner.icc_profile()
    }

    fn associated_image_icc_profile(&self, name: &str) -> Result<Option<Vec<u8>>> {
        self.inner.associated_image_icc_profile(name)
    }

    fn health(&self) -> SlideHealth {
        let mut health = self.inner.health();
        let planes = self.planes.health();
        if health.state == HealthState::Healthy && planes.state != HealthState::Healthy {
            health.state = planes.state;
            health.last_error = planes.last_error;
        }
        health
    }

    fn clear_bad_regions(&self) {
        self.inner.clear_bad_regions();
    }

    fn focal_planes(&self) -> u32 {
        self.focal_planes
    }

    fn focal_plane(&self) -> u32 {
        self.focal_plane.load(Ordering::Relaxed)
    }

    fn set_focal_plane(&self, z: u32) -> Result<()> {
        if z >= self.focal_planes {
            return Err(Error::InvalidArgument(format!(
                "focal plane {z} (the slide has {})",
                self.focal_planes
            )));
        }
        self.focal_plane.store(z, Ordering::Relaxed);
        Ok(())
    }

    fn pin(&self) -> Option<Pin> {
        Some(Pin {
            focal_plane: self.focal_plane(),
            time_point: 0,
            compositor: None,
        })
    }

    fn read_pinned_into(
        &self,
        region: Region,
        mode: AlphaMode,
        out: &mut [u8],
        pin: &Pin,
    ) -> Result<()> {
        self.read(region, mode, out, pin.focal_plane)
    }

    #[cfg(test)]
    fn openslide_handle(&self) -> Option<&crate::wsi::health::HandleCell> {
        self.inner.openslide_handle()
    }
}
