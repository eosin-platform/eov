//! Olympus/Evident cellSens VSI slides (`.vsi`, with their `.ets` image files).
//!
//! A slide is a `.vsi` file and, next to it, a folder `_<name>_` with one
//! `stack<N>/frame_t*.ets` file per image. The `.vsi` file is a small TIFF
//! whose metadata lives in a tag tree ([`tags`], interpreted by
//! [`metadata`]): the images of the slide (the scanned areas, the label,
//! the overview of the slide, masks and focus maps), their dimensions,
//! pixel size, position on the stage, objective, acquisition time and
//! channels. Each `.ets` file holds one image's tiles for every pyramid
//! level and plane ([`ets`]).
//!
//! eov shows the largest scanned image, and with it every other scanned
//! image that has the same pixels (format, pixel size, focal planes,
//! channels), each at its place on one canvas ([`canvas`]); areas between
//! them hold no data. Images that do not fit are listed, with the reason,
//! in the `vsi.other-images` property. The label and the overview of the
//! slide are the `label` and `macro` associated images. Brightfield images
//! are 8-bit RGB; fluorescence images (one sample per pixel, 8 to 32 bits
//! or floating point) are drawn through eov's channel display with the
//! channels' names, colours and emission wavelengths. Focal planes open at
//! the focus position.
//!
//! Tiles may be uncompressed, JPEG, PNG or BMP ([`codec`]). JPEG 2000 and
//! lossless JPEG tiles have no decoder in eov: such slides fail to open
//! with [`Error::Unsupported`], as do images split over several `.ets`
//! files and dimensions the `.vsi` file does not describe.

mod canvas;
mod codec;
mod ets;
mod metadata;
mod scanned;
mod tags;
#[cfg(test)]
mod tests;

use super::Claim;
use super::raster::{self, MAX_SIDE, RasterKind, RasterLevel, RasterSlide};
use crate::ome_tiff::tiff::PositionalFile;
use crate::wsi::source::Opened;
use crate::wsi::{AssociatedImage, SlideBounds};
use crate::{Error, Result};
use canvas::{Area, Associated, VsiReader};
use codec::Compression;
use ets::Ets;
use metadata::{Document, Stack};
use scanned::{Image, Pixels};
use std::collections::BTreeMap;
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

/// Most scanned images of a slide eov looks at.
const MAX_IMAGES: usize = 256;

/// Pixel sizes within this relative difference are the same scale.
const SAME_SCALE: f64 = 0.005;

/// Longest side of an image whose pyramid ends before the canvas' does:
/// its coarser levels are averaged from its last one.
const SHORT_PYRAMID_SIDE: u64 = 2048;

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
    let scene = Scene::new(&file_name(path), &layout)?;
    raster::open(path, describe(&layout, scene))
}

/// The files `path` consists of: the `.vsi` file and the `.ets` files of
/// the images shown and of the associated images.
pub(crate) fn member_files(path: &Path) -> std::io::Result<Vec<PathBuf>> {
    let to_io = |error: Error| match error {
        Error::Io(error) => error,
        other => std::io::Error::new(std::io::ErrorKind::InvalidData, other.to_string()),
    };
    let layout = Layout::read(path).map_err(to_io)?;
    let scene = Scene::new(&file_name(path), &layout).map_err(to_io)?;
    let mut files = vec![path.to_path_buf()];
    let pixels = scene.areas.iter().map(|area| area.ets.path.clone());
    let associated = associated_images(&layout);
    let associated = associated.iter().map(|image| image.ets.path.clone());
    for file in pixels.chain(associated) {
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

/// What the `.vsi` file says, and the folder with the `.ets` files.
struct Layout {
    document: Document,
    /// The folder with the `stack<N>` folders.
    folder: PathBuf,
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
        Ok(Self { document, folder })
    }

    /// The scanned images that have pixel files, in file order: the index
    /// of the stack and its files.
    fn scanned(&self) -> Vec<(usize, Vec<PathBuf>)> {
        self.document
            .stacks
            .iter()
            .enumerate()
            .filter(|(_, stack)| !stack.is_associated() && !stack.is_auxiliary())
            .map(|(index, stack)| (index, stack_files(&self.folder, stack.id)))
            .filter(|(_, files)| !files.is_empty())
            .take(MAX_IMAGES)
            .collect()
    }

    /// The label and overview images that have a file: name, file and stack.
    fn associated_files(&self) -> Vec<(&'static str, PathBuf, &Stack)> {
        let mut found = Vec::new();
        for (name, kind) in [
            ("label", metadata::stack_kind::LABEL),
            ("macro", metadata::stack_kind::OVERVIEW),
        ] {
            let image = self
                .document
                .stacks
                .iter()
                .filter(|stack| stack.kind == Some(kind))
                .find_map(|stack| {
                    let file = stack_files(&self.folder, stack.id).into_iter().next()?;
                    Some((name, file, stack))
                });
            found.extend(image);
        }
        found
    }

    /// Why the file has no image to show.
    fn no_image(&self, name: &str) -> Error {
        let listed: Vec<String> = self
            .document
            .stacks
            .iter()
            .filter(|stack| !stack.is_associated() && !stack.is_auxiliary())
            .map(Stack::label)
            .collect();
        if listed.is_empty() {
            Error::InvalidFormat(format!("{name}: the file lists no scanned image"))
        } else {
            Error::FileNotFound(format!(
                "{name}: the .ets file of {} is missing from the folder {}",
                listed.join(", "),
                self.folder
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
            ))
        }
    }
}

/// The images shown, each at its place on one canvas.
struct Scene {
    areas: Vec<Area>,
    /// The index of the main image's stack.
    main: usize,
    /// Every shown image's stack, in file order.
    shown: Vec<usize>,
    pixels: Pixels,
    focal_planes: u32,
    initial_focal_plane: u32,
    focus: scanned::Focus,
    time_points: u32,
    /// Levels of the canvas.
    levels: Vec<(u64, u64)>,
    /// The images that are not shown, with the reason.
    others: Vec<(usize, String)>,
}

/// An image's rectangle on the canvas, in level-0 pixels.
#[derive(Clone, Copy)]
struct Placed {
    x: i64,
    y: i64,
    width: u64,
    height: u64,
}

impl Placed {
    fn overlaps(&self, other: &Self) -> bool {
        self.x < other.x + other.width as i64
            && other.x < self.x + self.width as i64
            && self.y < other.y + other.height as i64
            && other.y < self.y + self.height as i64
    }
}

impl Scene {
    fn new(name: &str, layout: &Layout) -> Result<Self> {
        let scanned = layout.scanned();
        // The largest image, the first of equals.
        let Some((position, (main_index, main_files))) =
            scanned
                .iter()
                .enumerate()
                .max_by_key(|(position, (index, _))| {
                    let (w, h) = layout.document.stacks[*index].size.unwrap_or((0, 0));
                    (w.saturating_mul(h), std::cmp::Reverse(*position))
                })
        else {
            return Err(layout.no_image(name));
        };
        let open = |index: usize, files: &[PathBuf]| -> Result<Image> {
            let stack = &layout.document.stacks[index];
            match files {
                [file] => Image::open(name, index, stack, file),
                files => Err(Error::Unsupported(format!(
                    "{name}: the image {} is split over {} .ets files",
                    stack.label(),
                    files.len()
                ))),
            }
        };
        let main = open(*main_index, main_files)?;
        let mut others: Vec<(usize, String)> = Vec::new();
        let mut joined: Vec<(Image, Placed)> = Vec::new();
        let place = |index: usize, ets: &Ets, origin: Option<(f64, f64)>| -> Option<Placed> {
            // Without the main image's position there is nothing to place
            // the others against; only the main image is shown.
            let stack = &layout.document.stacks[index];
            let (px, py) = layout.document.stacks[*main_index].pixel_size_um?;
            let (ox, oy) = stack.position_um?;
            let (x0, y0) = origin?;
            let x = ((ox - x0) / px).round();
            let y = ((oy - y0) / py).round();
            let (width, height) = ets.levels[0];
            (x.abs() <= MAX_SIDE as f64 && y.abs() <= MAX_SIDE as f64).then_some(Placed {
                x: x as i64,
                y: y as i64,
                width,
                height,
            })
        };
        let main_stack = &layout.document.stacks[*main_index];
        let main_placed = Placed {
            x: 0,
            y: 0,
            width: main.ets.levels[0].0,
            height: main.ets.levels[0].1,
        };
        for (candidate_position, (index, files)) in scanned.iter().enumerate() {
            if candidate_position == position {
                continue;
            }
            let candidate = match open(*index, files) {
                Ok(candidate) => candidate,
                Err(error) => {
                    others.push((*index, format!("not readable: {error}")));
                    continue;
                }
            };
            if let Some(why) = main.mismatch(&candidate) {
                others.push((*index, why.to_string()));
                continue;
            }
            let stack = &layout.document.stacks[*index];
            let why = match (main_stack.pixel_size_um, stack.pixel_size_um) {
                (Some((ax, ay)), Some((bx, by))) => {
                    let same = (ax - bx).abs() <= ax.abs() * SAME_SCALE
                        && (ay - by).abs() <= ay.abs() * SAME_SCALE;
                    (!same).then_some("another magnification")
                }
                _ => Some("its pixel size is unknown"),
            };
            if let Some(why) = why {
                others.push((*index, why.to_string()));
                continue;
            }
            let placed = place(*index, &candidate.ets, main_stack.position_um);
            let Some(placed) = placed else {
                others.push((*index, "its position is unknown".to_string()));
                continue;
            };
            if placed.overlaps(&main_placed) || joined.iter().any(|(_, p)| p.overlaps(&placed)) {
                others.push((*index, "it overlaps another image".to_string()));
                continue;
            }
            joined.push((candidate, placed));
        }

        // Images whose pyramid ends early are averaged from their last
        // level: only small ones.
        let most_levels = |joined: &[(Image, Placed)]| {
            joined
                .iter()
                .map(|(image, _)| image.ets.levels.len())
                .chain([main.ets.levels.len()])
                .max()
                .unwrap_or(1)
        };
        let deep = most_levels(&joined);
        let shallow = |image: &Image| {
            let (w, h) = image.ets.levels[image.ets.levels.len() - 1];
            image.ets.levels.len() < deep && w.max(h) > SHORT_PYRAMID_SIDE
        };
        let mut shallow_out = Vec::new();
        joined.retain(|(image, _)| {
            if shallow(image) {
                shallow_out.push((image.stack, "its pyramid is too short".to_string()));
                false
            } else {
                true
            }
        });
        if shallow(&main) {
            joined.retain(|(image, _)| {
                let keep = image.ets.levels.len() <= main.ets.levels.len();
                if !keep {
                    shallow_out.push((image.stack, "its pyramid is too long".to_string()));
                }
                keep
            });
        }
        others.extend(shallow_out);

        // Everything on one canvas, starting at (0, 0); too far apart, the
        // images are not shown together.
        let bounds = joined.iter().map(|(_, p)| p).chain([&main_placed]);
        let left = bounds.clone().map(|p| p.x).min().unwrap_or(0);
        let top = bounds.clone().map(|p| p.y).min().unwrap_or(0);
        let right = bounds
            .clone()
            .map(|p| p.x + p.width as i64)
            .max()
            .unwrap_or(0);
        let bottom = bounds.map(|p| p.y + p.height as i64).max().unwrap_or(0);
        if !joined.is_empty()
            && ((right - left) as u64 > MAX_SIDE || (bottom - top) as u64 > MAX_SIDE)
        {
            for (image, _) in joined.drain(..) {
                others.push((
                    image.stack,
                    "it lies too far from the main image".to_string(),
                ));
            }
        }
        let (left, top, right, bottom) = if joined.is_empty() {
            (0, 0, main_placed.width as i64, main_placed.height as i64)
        } else {
            (left, top, right, bottom)
        };

        let levels_deep = most_levels(&joined);
        let (width, height) = ((right - left) as u64, (bottom - top) as u64);
        let levels: Vec<(u64, u64)> = (0..levels_deep)
            .map(|level| {
                let factor = 1u64 << level;
                (width.div_ceil(factor), height.div_ceil(factor))
            })
            .collect();

        let Image {
            stack: main_stack_index,
            ets,
            slots,
            pixels,
            focus,
            time_points,
        } = main;
        let mut areas = vec![Area {
            ets,
            slots,
            x: (main_placed.x - left) as u64,
            y: (main_placed.y - top) as u64,
        }];
        let mut shown = vec![main_stack_index];
        for (image, placed) in joined {
            shown.push(image.stack);
            areas.push(Area {
                ets: image.ets,
                slots: image.slots,
                x: (placed.x - left) as u64,
                y: (placed.y - top) as u64,
            });
        }
        shown.sort_unstable();
        Ok(Self {
            areas,
            main: main_stack_index,
            shown,
            pixels,
            focal_planes: focus.planes,
            initial_focal_plane: focus.initial_plane(),
            focus,
            time_points,
            levels,
            others,
        })
    }
}

/// The folder `_<name>_` next to the `.vsi` file (or next to the file it
/// links to).
fn companion_folder(path: &Path) -> Result<PathBuf> {
    let mut wanted = std::ffi::OsString::from("_");
    wanted.push(path.file_stem().unwrap_or_default());
    wanted.push("_");
    let mut directories = vec![match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    }];
    if let Ok(target) = std::fs::canonicalize(path)
        && let Some(parent) = target.parent()
        && !directories.iter().any(|directory| directory == parent)
    {
        directories.push(parent.to_path_buf());
    }
    for directory in &directories {
        let exact = directory.join(&wanted);
        if exact.is_dir() {
            return Ok(exact);
        }
    }
    // A copy made on a file system that ignores case.
    for directory in &directories {
        let Ok(entries) = std::fs::read_dir(directory) else {
            continue;
        };
        for entry in entries.flatten() {
            let candidate = entry.path();
            if entry.file_name().eq_ignore_ascii_case(&wanted) && candidate.is_dir() {
                return Ok(candidate);
            }
        }
    }
    Err(Error::FileNotFound(format!(
        "{}: the folder {} with the slide's .ets image files is missing; it must sit next to \
         the .vsi file",
        file_name(path),
        wanted.to_string_lossy()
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

/// Describes the slide for [`raster::open`].
fn describe(layout: &Layout, scene: Scene) -> RasterSlide {
    let stack = &layout.document.stacks[scene.main];
    let main = &scene.areas[0].ets;
    let format = main.format;
    let base = scene.levels[0];
    let levels = scene
        .levels
        .iter()
        .map(|&(w, h)| RasterLevel::sized(w, h, base).with_tiles(format.width, format.height))
        .collect();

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
    set("image.file", main.name());
    set("compression", format.compression.name());
    if matches!(format.compression, Compression::Jpeg) {
        set("quality", main.quality.to_string());
    }
    set("pixel-type", format.sample_type.name().to_string());
    set("samples-per-pixel", format.components.to_string());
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
    if scene.focal_planes > 1 {
        set("z.planes", scene.focal_planes.to_string());
        if let Some(start) = scene.focus.start_um {
            set("z.start-um", start.to_string());
        }
        if let Some(step) = scene.focus.step_um {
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
    let label = |index: &usize| layout.document.stacks[*index].label();
    if scene.shown.len() > 1 {
        let shown: Vec<String> = scene.shown.iter().map(label).collect();
        set("images", shown.join("; "));
    }
    if !scene.others.is_empty() {
        let others: Vec<String> = scene
            .others
            .iter()
            .map(|(index, why)| format!("{}: {why}", label(index)))
            .collect();
        set("other-images", others.join("; "));
    }

    let background = match main.background[..] {
        [r, g, b, ..] if matches!(scene.pixels, Pixels::Rgb) => [r, g, b],
        [grey] if format.sample_type == crate::channels::SampleType::U8 => [grey; 3],
        _ => match scene.pixels {
            Pixels::Rgb => [255; 3],
            Pixels::Channels { .. } => [0; 3],
        },
    };
    let regions = if scene.areas.len() > 1 {
        scene
            .areas
            .iter()
            .map(|area| {
                let (width, height) = area.ets.levels[0];
                SlideBounds {
                    x: area.x as i64,
                    y: area.y as i64,
                    width,
                    height,
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let (kind, source) = match scene.pixels {
        Pixels::Rgb => (RasterKind::Rgb, None),
        Pixels::Channels { channels, source } => (
            RasterKind::Channels {
                channels,
                sample_type: format.sample_type,
                significant_bits: None,
            },
            Some(source),
        ),
    };

    let associated = associated_images(layout);
    let associated_images = associated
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
    let reader = VsiReader::new(scene.areas, format.sample_type, source, associated);
    let mut slide = RasterSlide::new(Box::new(reader), levels, kind, VENDOR);
    slide.focal_planes = scene.focal_planes;
    slide.initial_focal_plane = scene.initial_focal_plane;
    slide.time_points = scene.time_points;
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
    slide.regions = regions;
    slide.properties = properties;
    slide.associated_images = associated_images;
    slide
}

/// The label and the overview, when eov can decode them.
fn associated_images(layout: &Layout) -> Vec<Associated> {
    let mut images = Vec::new();
    for (name, file, stack) in layout.associated_files() {
        let hints = ets::Hints {
            size: stack.size,
            extra: stack.dims.clone(),
        };
        let ets = match Ets::open(&file, &hints) {
            Ok(ets) => ets,
            Err(error) => {
                debug!("VSI {name} image {} not read: {error}", file.display());
                continue;
            }
        };
        let format = ets.format;
        if format.unsupported().is_some()
            || format.sample_type != crate::channels::SampleType::U8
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
