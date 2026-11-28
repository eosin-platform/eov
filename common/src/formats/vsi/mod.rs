//! Olympus/Evident cellSens VSI slides (`.vsi`, with their `.ets` image files).
//!
//! A slide is a `.vsi` file and, next to it, a folder `_<name>_` with one
//! `stack<N>/frame_t*.ets` file per image. The `.vsi` file is a small TIFF
//! whose metadata lives in a tag tree ([`tags`], interpreted by
//! [`metadata`]): the images of the slide (the scanned areas, the label,
//! the overview of the slide, masks and focus maps), their dimensions,
//! pixel size, objective, acquisition time and channels. Each `.ets` file
//! holds one image's tiles for every pyramid level and plane ([`ets`]).
//!
//! eov shows the first scanned image of the file (a `.vsi` file can hold
//! several scanned areas; the others are listed under `vsi.other-images`),
//! with its pyramid, focal planes (opening at the plane of the focus
//! position), time points and channels, and offers the label and the
//! overview as the `label` and `macro` associated images. Brightfield
//! images are 8-bit RGB; fluorescence images (one sample per pixel, 8 to
//! 32 bits or floating point) are drawn through eov's channel display with
//! the channels' names, colours and emission wavelengths.
//!
//! Tiles may be uncompressed, JPEG, PNG or BMP ([`codec`]). JPEG 2000 and
//! lossless JPEG tiles have no decoder in eov: such slides fail to open
//! with [`Error::Unsupported`], as do images split over several `.ets`
//! files and dimensions the `.vsi` file does not describe.

mod codec;
mod ets;
mod metadata;
mod tags;
#[cfg(test)]
mod tests;

use super::Claim;
use super::raster::{
    self, LevelRect, Plane, RasterKind, RasterLevel, RasterReader, RasterSlide, TileCache,
    blit_channel, blit_rgb, grid_tiles,
};
use crate::channels::{ChannelInfo, ChannelStats, SampleType};
use crate::imaging::RgbaImageData;
use crate::ome_tiff::codec::DecodedChunk;
use crate::ome_tiff::tiff::PositionalFile;
use crate::wsi::AssociatedImage;
use crate::wsi::source::Opened;
use crate::{Error, Result};
use codec::Compression;
use ets::Ets;
use metadata::{Document, Meaning, Stack};
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::debug;

/// `openslide.vendor` of VSI slides.
pub(crate) const VENDOR: &str = "olympus-vsi";

/// Longest side of an associated image (the label and the overview come
/// from the level of their pyramid that fits).
const ASSOCIATED_SIDE: u64 = 4096;

/// Most pixels of an associated image.
const MAX_ASSOCIATED_PIXELS: u64 = 1 << 25;

/// Undecodable tiles remembered, so they fail fast.
const MAX_BAD_TILES: usize = 4096;

/// Whether `path` is a file of this reader: a little-endian TIFF whose
/// metadata starts with a VSI volume.
pub(crate) fn claim(path: &Path) -> Claim {
    let mut head = [0u8; 12];
    match PositionalFile::open(path).and_then(|file| file.read_exact_at(&mut head, 0)) {
        Ok(()) if &head[0..4] == b"II*\0" && &head[10..12] == b"IS" => Claim::Own,
        _ => Claim::No,
    }
}

/// Opens `path`.
pub(crate) fn open(path: &Path) -> Result<Opened> {
    let layout = Layout::read(path)?;
    let slide = describe(path, &layout)?;
    raster::open(path, slide)
}

/// The files `path` consists of: the `.vsi` file and the `.ets` files of
/// the image shown and of the associated images.
pub(crate) fn member_files(path: &Path) -> std::io::Result<Vec<PathBuf>> {
    let to_io = |error: Error| match error {
        Error::Io(error) => error,
        other => std::io::Error::new(std::io::ErrorKind::InvalidData, other.to_string()),
    };
    let layout = Layout::read(path).map_err(to_io)?;
    let mut files = vec![path.to_path_buf(), layout.main_file.clone()];
    for (_, file) in layout.associated_files() {
        if !files.contains(&file) {
            files.push(file);
        }
    }
    Ok(files)
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

/// What the `.vsi` file says and where the pixels of its images are.
struct Layout {
    document: Document,
    /// The folder with the `stack<N>` folders.
    folder: PathBuf,
    /// The image shown (an index into `document.stacks`) and its file.
    main: usize,
    main_file: PathBuf,
    /// The other scanned images (not shown).
    others: Vec<usize>,
}

impl Layout {
    fn read(path: &Path) -> Result<Self> {
        let name = file_name(path);
        let folder = companion_folder(path)?;
        let file = PositionalFile::open(path)?;
        let mut head = [0u8; 12];
        file.read_exact_at(&mut head, 0)
            .map_err(|_| Error::InvalidFormat(format!("{name}: not a VSI file")))?;
        if &head[0..4] != b"II*\0" || &head[10..12] != b"IS" {
            return Err(Error::InvalidFormat(format!("{name}: not a VSI file")));
        }
        let root = tags::parse(&file, tags::ROOT).map_err(|why| {
            Error::InvalidFormat(format!("{name}: the metadata is damaged: {why}"))
        })?;
        let document = metadata::document(&root);
        if document.stacks.is_empty() {
            return Err(Error::InvalidFormat(format!(
                "{name}: the file lists no images"
            )));
        }
        // The scanned images that have pixels, in file order.
        let mut images = Vec::new();
        for (index, stack) in document.stacks.iter().enumerate() {
            if stack.is_associated() || stack.is_auxiliary() {
                continue;
            }
            let files = stack_files(&folder, stack.id);
            match files.len() {
                0 => continue,
                1 => images.push((index, files[0].clone())),
                n => {
                    return Err(Error::Unsupported(format!(
                        "{name}: the image {} is split over {n} .ets files",
                        stack.label()
                    )));
                }
            }
        }
        let Some((main, main_file)) = images.first().cloned() else {
            let listed: Vec<String> = document
                .stacks
                .iter()
                .filter(|stack| !stack.is_associated() && !stack.is_auxiliary())
                .map(Stack::label)
                .collect();
            return Err(if listed.is_empty() {
                Error::InvalidFormat(format!("{name}: the file lists no scanned image"))
            } else {
                Error::FileNotFound(format!(
                    "{name}: the .ets file of {} is missing from the folder {}",
                    listed.join(", "),
                    folder.file_name().unwrap_or_default().to_string_lossy()
                ))
            });
        };
        Ok(Self {
            document,
            folder,
            main,
            main_file,
            others: images.iter().skip(1).map(|(index, _)| *index).collect(),
        })
    }

    fn stack(&self) -> &Stack {
        &self.document.stacks[self.main]
    }

    /// The label and overview images that have a file: (name, file).
    fn associated_files(&self) -> Vec<(&'static str, PathBuf)> {
        let mut found = Vec::new();
        for (name, kind) in [
            ("label", metadata::stack_kind::LABEL),
            ("macro", metadata::stack_kind::OVERVIEW),
        ] {
            let file = self
                .document
                .stacks
                .iter()
                .filter(|stack| stack.kind == Some(kind))
                .find_map(|stack| stack_files(&self.folder, stack.id).into_iter().next());
            if let Some(file) = file {
                found.push((name, file));
            }
        }
        found
    }
}

/// The folder `_<name>_` next to the `.vsi` file.
fn companion_folder(path: &Path) -> Result<PathBuf> {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let wanted = format!("_{stem}_");
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let exact = parent.join(&wanted);
    if exact.is_dir() {
        return Ok(exact);
    }
    // A copy made on a file system that ignores case.
    if let Ok(entries) = std::fs::read_dir(&parent) {
        for entry in entries.flatten() {
            let candidate = entry.path();
            if entry
                .file_name()
                .to_string_lossy()
                .eq_ignore_ascii_case(&wanted)
                && candidate.is_dir()
            {
                return Ok(candidate);
            }
        }
    }
    Err(Error::FileNotFound(format!(
        "{}: the folder {wanted} with the slide's .ets image files is missing; it must sit \
         next to the .vsi file",
        file_name(path)
    )))
}

/// The `frame_t*.ets` files of stack `id`, sorted.
fn stack_files(folder: &Path, id: i32) -> Vec<PathBuf> {
    let directory = folder.join(format!("stack{id}"));
    let Ok(entries) = std::fs::read_dir(&directory) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .filter(|entry| {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            name.starts_with("frame_t") && name.ends_with(".ets")
        })
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && ets::is_ets(path))
        .collect();
    files.sort();
    files
}

/// What each dimension after width and height is to eov.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    Z,
    Channel,
    Time,
    /// A dimension of one plane.
    Single,
}

/// Where a reader's channels come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChannelSource {
    /// Each channel is a plane of the channel dimension.
    Planes,
    /// Each channel is a sample of the pixels.
    Samples,
}

/// `dims` without its trailing dimensions of one plane.
fn trim_single(dims: &[u32]) -> &[u32] {
    let len = dims
        .iter()
        .rposition(|&size| size != 1)
        .map_or(0, |i| i + 1);
    &dims[..len]
}

/// Describes the slide for [`raster::open`].
fn describe(path: &Path, layout: &Layout) -> Result<RasterSlide> {
    let name = file_name(path);
    let stack = layout.stack();
    let ets = Ets::open(
        &layout.main_file,
        &ets::Hints {
            size: stack.size,
            extra: stack.dims.clone(),
        },
    )?;
    let format = ets.format;
    if let Some(why) = format.unsupported() {
        return Err(Error::Unsupported(format!(
            "{name}: {why} in {}",
            ets.name()
        )));
    }
    check_tiles(&name, &ets)?;

    // The dimensions after width and height, as the .vsi file describes
    // them (when it describes the ones the .ets file has).
    let described = trim_single(&stack.dims) == trim_single(&ets.extra);
    let mut slots = Vec::with_capacity(ets.extra.len());
    let mut z = None;
    let mut channels_meta = None;
    let mut time_points = 1u32;
    for (position, &size) in ets.extra.iter().enumerate() {
        let meaning = described
            .then(|| stack.meanings.get(position))
            .flatten()
            .unwrap_or(&Meaning::Unknown);
        let slot = match meaning {
            Meaning::Z { start_um, step_um } if z.is_none() => {
                z = Some((size, *start_um, *step_um));
                Slot::Z
            }
            Meaning::Channel(meta) if channels_meta.is_none() => {
                channels_meta = Some((size, meta.clone()));
                Slot::Channel
            }
            Meaning::Time if time_points == 1 => {
                time_points = size;
                Slot::Time
            }
            _ if size == 1 => Slot::Single,
            _ => {
                return Err(Error::Unsupported(format!(
                    "{name}: the image {} has a dimension of {size} planes that the .vsi file \
                     does not describe",
                    stack.label()
                )));
            }
        };
        slots.push(slot);
    }
    let channel_planes = channels_meta.as_ref().map_or(1, |(size, _)| *size);

    let components = format.components;
    let (kind, source) =
        if format.sample_type == SampleType::U8 && components == 3 && channel_planes == 1 {
            (RasterKind::Rgb, None)
        } else if components == 1 {
            let meta = channels_meta.map(|(_, meta)| meta).unwrap_or_default();
            let channels = (0..channel_planes as usize)
                .map(|index| {
                    let meta = meta.get(index).cloned().unwrap_or_default();
                    let fallback = if channel_planes == 1 {
                        stack.channel_name.clone()
                    } else {
                        None
                    };
                    channel_info(
                        meta.name
                            .or(fallback)
                            .unwrap_or_else(|| format!("Channel {}", index + 1)),
                        meta.color,
                        meta.emission_nm,
                    )
                })
                .collect();
            (
                RasterKind::Channels {
                    channels,
                    sample_type: format.sample_type,
                    significant_bits: None,
                },
                Some(ChannelSource::Planes),
            )
        } else if components == 3 && channel_planes == 1 {
            let channels = [
                ("Red", [255, 0, 0]),
                ("Green", [0, 255, 0]),
                ("Blue", [0, 0, 255]),
            ]
            .into_iter()
            .map(|(name, color)| channel_info(name.to_string(), Some(color), None))
            .collect();
            (
                RasterKind::Channels {
                    channels,
                    sample_type: format.sample_type,
                    significant_bits: None,
                },
                Some(ChannelSource::Samples),
            )
        } else {
            return Err(Error::Unsupported(format!(
                "{name}: images of {components} {} samples per pixel{}",
                format.sample_type.name(),
                if channel_planes > 1 {
                    format!(" in {channel_planes} channels")
                } else {
                    String::new()
                }
            )));
        };

    let base = ets.levels[0];
    let levels = ets
        .levels
        .iter()
        .map(|&(w, h)| RasterLevel::sized(w, h, base).with_tiles(format.width, format.height))
        .collect();
    let focal_planes = z.map_or(1, |(size, _, _)| size);
    let initial_focal_plane = match z {
        Some((size, Some(start), Some(step))) if step.abs() > 1e-12 => {
            ((-start / step).round().clamp(0.0, f64::from(size - 1))) as u32
        }
        Some((size, _, _)) => (size - 1) / 2,
        None => 0,
    };

    let associated = associated_images(layout);
    let mut properties = BTreeMap::new();
    let mut set = |key: &str, value: String| {
        if !value.is_empty() {
            properties.insert(format!("vsi.{key}"), value);
        }
    };
    if let Some(image) = &stack.name {
        set("image.name", image.clone());
    }
    set("image.stack", format!("stack{}", stack.id));
    set("image.file", ets.name());
    set("compression", format.compression.name());
    if matches!(format.compression, Compression::Jpeg) {
        set("quality", ets.quality.to_string());
    }
    set("pixel-type", format.sample_type.name().to_string());
    set("samples-per-pixel", components.to_string());
    if let Some(objective) = &stack.objective {
        if let Some(objective_name) = &objective.name {
            set("objective.name", objective_name.clone());
        }
        if let Some(power) = objective.magnification {
            set("objective.magnification", power.to_string());
        }
        if let Some(na) = objective.numerical_aperture {
            set("objective.numerical-aperture", na.to_string());
        }
    }
    if let Some((size, start, step)) = z {
        set("z.planes", size.to_string());
        if let Some(start) = start {
            set("z.start-um", start.to_string());
        }
        if let Some(step) = step {
            set("z.step-um", step.to_string());
        }
    }
    if let Some(document_name) = &layout.document.name {
        set("document.name", document_name.clone());
    }
    if let Some(software) = &layout.document.software {
        set("software", software.clone());
    }
    if let Some(created) = layout.document.created.and_then(metadata::format_time) {
        set("document.created", created);
    }
    if !layout.others.is_empty() {
        let others: Vec<String> = layout
            .others
            .iter()
            .map(|&index| layout.document.stacks[index].label())
            .collect();
        set("other-images", others.join("; "));
    }

    let background = match ets.background[..] {
        [r, g, b, ..] if matches!(kind, RasterKind::Rgb) => [r, g, b],
        [grey] if format.sample_type == SampleType::U8 => [grey; 3],
        _ => match kind {
            RasterKind::Rgb => [255; 3],
            RasterKind::Channels { .. } => [0; 3],
        },
    };
    let reader = VsiReader {
        ets,
        slots,
        source,
        cache: TileCache::new(),
        bad: Mutex::new(HashMap::new()),
        associated: associated
            .iter()
            .map(|image| (image.name, Arc::clone(&image.ets), image.level))
            .collect(),
    };
    let mut slide = RasterSlide::new(Box::new(reader), levels, kind, VENDOR);
    slide.focal_planes = focal_planes;
    slide.initial_focal_plane = initial_focal_plane;
    slide.time_points = time_points;
    if let Some((x, y)) = stack.pixel_size_um {
        slide.mpp_x = Some(x);
        slide.mpp_y = Some(y);
    }
    slide.objective_power = stack.objective.as_ref().and_then(|o| o.magnification);
    slide.scan_date = stack
        .acquired
        .or(layout.document.created)
        .and_then(metadata::format_time);
    slide.background = background;
    slide.properties = properties;
    slide.associated_images = associated
        .iter()
        .map(|image| {
            let (width, height) = image.ets.levels[image.level];
            AssociatedImage {
                name: image.name.to_string(),
                width,
                height,
                icc_profile_size: None,
            }
        })
        .collect();
    Ok(slide)
}

fn channel_info(name: String, color: Option<[u8; 3]>, emission_nm: Option<f64>) -> ChannelInfo {
    ChannelInfo {
        index: 0,
        name,
        color,
        fluor: None,
        emission_nm: emission_nm.filter(|nm| (100.0..=2000.0).contains(nm)),
        excitation_nm: None,
        stats: ChannelStats::default(),
    }
}

/// Checks that a tile of the coarsest level holds what the file says, so
/// a file whose tiles eov cannot decode fails to open rather than tile by
/// tile.
fn check_tiles(name: &str, ets: &Ets) -> Result<()> {
    let level = ets.levels.len() as u32 - 1;
    let Some(index) = ets.any_tile(level) else {
        return Ok(());
    };
    let data = ets.read_tile(index).map_err(|error| {
        Error::InvalidFormat(format!(
            "{name}: a tile of {} is unreadable: {error}",
            ets.name()
        ))
    })?;
    if let Err(why) = ets.format.check(&data) {
        return Err(match Compression::sniff(&data) {
            Some(found @ (Compression::Jpeg2000 | Compression::LosslessJpeg)) => {
                Error::Unsupported(format!(
                    "{name}: {} tiles in {} (eov has no {} decoder)",
                    found.name(),
                    ets.name(),
                    found.name()
                ))
            }
            _ => Error::InvalidFormat(format!("{name}: {}: {why}", ets.name())),
        });
    }
    Ok(())
}

/// An associated image: a level of the label's or the overview's pyramid.
struct Associated {
    name: &'static str,
    ets: Arc<Ets>,
    level: usize,
}

/// The label and the overview, when eov can decode them.
fn associated_images(layout: &Layout) -> Vec<Associated> {
    let mut images = Vec::new();
    for (name, file) in layout.associated_files() {
        let ets = match Ets::open(&file, &ets::Hints::default()) {
            Ok(ets) => ets,
            Err(error) => {
                debug!("VSI {name} image {} not read: {error}", file.display());
                continue;
            }
        };
        let format = ets.format;
        if format.unsupported().is_some()
            || format.sample_type != SampleType::U8
            || !matches!(format.components, 1 | 3)
        {
            debug!(
                "VSI {name} image {} not read: {} {} tiles",
                file.display(),
                format.compression.name(),
                format.sample_type.name()
            );
            continue;
        }
        let level = ets
            .levels
            .iter()
            .position(|&(w, h)| w.max(h) <= ASSOCIATED_SIDE)
            .unwrap_or(ets.levels.len() - 1);
        let (w, h) = ets.levels[level];
        if w.saturating_mul(h) > MAX_ASSOCIATED_PIXELS {
            debug!(
                "VSI {name} image {} not read: its smallest level is {w} × {h} pixels",
                file.display()
            );
            continue;
        }
        if let Some(index) = ets.any_tile(level as u32)
            && ets
                .read_tile(index)
                .ok()
                .is_none_or(|data| format.check(&data).is_err())
        {
            debug!(
                "VSI {name} image {} not read: its tiles do not decode",
                file.display()
            );
            continue;
        }
        images.push(Associated {
            name,
            ets: Arc::new(ets),
            level,
        });
    }
    images
}

/// Reads the tiles of a VSI slide's image.
struct VsiReader {
    ets: Ets,
    /// What each dimension after width and height is.
    slots: Vec<Slot>,
    /// For channel slides, where the channels are.
    source: Option<ChannelSource>,
    cache: TileCache,
    /// Tiles that failed to decode, with the reason.
    bad: Mutex<HashMap<u32, String>>,
    /// The associated images: name, file and level.
    associated: Vec<(&'static str, Arc<Ets>, usize)>,
}

impl VsiReader {
    /// The plane of the `.ets` file that holds `plane` and channel plane
    /// `channel`.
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

    /// Tile `index` (at `column`, `row` of `level`), decoded.
    fn tile(&self, index: u32, level: u32, column: u64, row: u64) -> Result<Arc<DecodedChunk>> {
        let format = &self.ets.format;
        let failure = |message: String| Error::ReadTile {
            level,
            x: column * u64::from(format.width),
            y: row * u64::from(format.height),
            message: format!("{}: {message}", self.ets.name()),
        };
        if let Some(message) = self.bad.lock().get(&index) {
            return Err(failure(message.clone()));
        }
        self.cache.get_or_decode(0, index, || {
            let data = self.ets.read_tile(index).map_err(|error| {
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::InvalidData
                ) {
                    self.remember(index, error.to_string());
                    failure(error.to_string())
                } else {
                    Error::Io(error)
                }
            })?;
            format.decode(&data).map_err(|message| {
                self.remember(index, message.clone());
                failure(message)
            })
        })
    }

    fn remember(&self, index: u32, message: String) {
        let mut bad = self.bad.lock();
        if bad.len() >= MAX_BAD_TILES {
            bad.clear();
        }
        bad.insert(index, message);
    }
}

impl RasterReader for VsiReader {
    fn read_rgb(&self, level: u32, plane: Plane, rect: LevelRect, out: &mut [u8]) -> Result<()> {
        let plane = self.plane(plane, 0)?;
        let format = self.ets.format;
        for (column, row) in grid_tiles(rect, format.width, format.height) {
            let Some(index) = self.ets.find(level, plane, column, row) else {
                continue;
            };
            let tile = self.tile(index, level, column, row)?;
            blit_rgb(
                &tile,
                (column * u64::from(format.width)) as i64,
                (row * u64::from(format.height)) as i64,
                rect,
                out,
            );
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
        let (plane, sample) = match self.source {
            Some(ChannelSource::Samples) => (self.plane(plane, 0)?, channel as usize),
            _ => (self.plane(plane, channel)?, 0),
        };
        let format = self.ets.format;
        for (column, row) in grid_tiles(rect, format.width, format.height) {
            let Some(index) = self.ets.find(level, plane, column, row) else {
                continue;
            };
            let tile = self.tile(index, level, column, row)?;
            blit_channel(
                &tile,
                sample,
                (column * u64::from(format.width)) as i64,
                (row * u64::from(format.height)) as i64,
                rect,
                out,
            );
        }
        Ok(())
    }

    fn read_associated_image(&self, name: &str) -> Result<RgbaImageData> {
        let (_, ets, level) = self
            .associated
            .iter()
            .find(|(image, _, _)| *image == name)
            .ok_or_else(|| Error::AssociatedImageNotFound(name.to_string()))?;
        let (width, height) = ets.levels[*level];
        let rect = LevelRect {
            x: 0,
            y: 0,
            width: width as u32,
            height: height as u32,
        };
        let mut pixels = crate::wsi::pixels::try_alloc(rect.pixels() * 4)?;
        let plane = ets
            .plane(&vec![0; ets.extra.len()])
            .ok_or_else(|| Error::InvalidFormat(format!("{}: no first plane", ets.name())))?;
        let format = ets.format;
        for (column, row) in grid_tiles(rect, format.width, format.height) {
            let Some(index) = ets.find(*level as u32, plane, column, row) else {
                continue;
            };
            let data = ets.read_tile(index)?;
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
