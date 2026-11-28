//! A DICOM whole-slide image series: the instances in the folder of one of
//! them, and what they hold.
//!
//! A series is the VL Whole Slide Microscopy Image instances with one
//! Series Instance UID. `VOLUME` images (Image Type value 3) are pyramid
//! levels, told apart by the size of their Total Pixel Matrix; `LABEL`,
//! `OVERVIEW` and `THUMBNAIL` images are associated images. Instances of
//! one level that belong together are:
//!
//! - the parts of a concatenation (Concatenation UID), one image in several
//!   files;
//! - images of single focal planes or optical paths;
//! - copies (the same SOP Instance UID), ignored.
//!
//! A frame is placed by its position in the Total Pixel Matrix and belongs
//! to a focal plane (its Z offset) and an optical path:
//!
//! - `TILED_FULL` images list no positions: frames run along columns, then
//!   rows, then focal planes (from the glass towards the cover slip), then
//!   optical paths. The planes' Z offsets come from the per-frame
//!   functional groups when they give them, else from the Z offset of the
//!   shared functional groups (or 0) plus Spacing Between Slices per plane;
//! - other images (`TILED_SPARSE` or no type) give positions, Z offsets
//!   and optical paths per frame; without them they are taken as
//!   `TILED_FULL`. Their focal planes are the Z offsets of frames at one
//!   place: a frame of every plane lies at each place of a stack. Frames at
//!   different places may lie at different heights (the focus a scanner
//!   found for each) and still be one plane, and a stack over such a focus
//!   map has its planes numbered from the lowest at each place.
//!
//! Only the first optical path of the series (of the Optical Path Sequence
//! of its level-0 image) is shown.

use super::frames::FrameIndex;
use super::part10::{
    self, DataSet, EXPLICIT_VR_LITTLE_ENDIAN, IMPLICIT_VR_LITTLE_ENDIAN, JPEG_2000,
    JPEG_2000_LOSSLESS, JPEG_BASELINE, JPEG_EXTENDED, ParseOptions, ParsedFile, PixelData, tags,
};
use crate::dataset::DICOM_WSI_SOP_CLASS;
use crate::formats::jpeg::JpegColour;
use crate::formats::raster::MAX_SIDE;
use crate::ome_tiff::tiff::PositionalFile;
use crate::{Error, Result};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use tracing::{debug, warn};

/// Most entries of a folder looked at for instances of a series.
const MAX_DIR_ENTRIES: usize = 10_000;

/// Most instances of a series.
const MAX_INSTANCES: usize = 4_096;

/// Header bytes of one file read to see whether a series has several focal
/// planes.
const CLAIM_HEADER_BYTES: u64 = 256 << 20;

/// Most instances of a series looked at to see whether OpenSlide can show
/// it.
const MAX_CLAIM_INSTANCES: usize = 1_024;

/// Most memory the headers and frame positions of a series may take. The
/// opened file is always read.
const MAX_SERIES_BYTES: u64 = 512 << 20;

/// Largest frame in pixels.
const MAX_FRAME_PIXELS: u64 = 1 << 26;

/// Most focal planes and optical paths of one image.
const MAX_FOCAL_PLANES: u64 = 4_096;
const MAX_OPTICAL_PATHS: u64 = 1_024;

/// Z offsets this close (nm) are one focal plane: files round them.
const PLANE_TOLERANCE: i64 = 5;

/// A position or Z offset the file does not give.
const UNKNOWN: i32 = i32::MIN;

/// A frame without an optical path identifier of its own.
const NO_PATH: u16 = u16::MAX;

/// Micrometres in whole nanometres: Z offsets are compared and shown to
/// the nanometre, so that offsets the same plane was written with in
/// different ways (`1.5`, `1.50000001`) are one plane.
fn nanometres(micrometres: f64) -> Option<i32> {
    let nm = (micrometres * 1000.0).round();
    (nm.is_finite() && nm.abs() < f64::from(i32::MAX)).then_some(nm as i32)
}

/// Where a frame lies, as the per-frame functional groups say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FramePlace {
    /// Column and row of its top left pixel in the Total Pixel Matrix
    /// (zero-based, [`UNKNOWN`] when not given).
    pub x: i32,
    pub y: i32,
    /// Z offset in nanometres, or [`UNKNOWN`].
    pub z: i32,
    /// Its optical path: an index into the instance's `path_names`, or
    /// [`NO_PATH`].
    pub path: u16,
}

/// The place and path of one frame's functional groups.
fn frame_place(item: &DataSet, path_names: &mut Vec<String>) -> FramePlace {
    let position = item.item(tags::PLANE_POSITION_SLIDE_SEQUENCE);
    // Positions count from 1 in the file.
    let coordinate = |tag| {
        position
            .and_then(|position| position.int(tag))
            .and_then(|value| i32::try_from(value - 1).ok())
            .filter(|value| *value != UNKNOWN)
            .unwrap_or(UNKNOWN)
    };
    let z = position
        .and_then(|position| position.number(tags::Z_OFFSET_IN_SLIDE_COORDINATE_SYSTEM))
        .and_then(nanometres)
        .unwrap_or(UNKNOWN);
    let path = item
        .item(tags::OPTICAL_PATH_IDENTIFICATION_SEQUENCE)
        .and_then(|group| group.string(tags::OPTICAL_PATH_IDENTIFIER))
        .map_or(NO_PATH, |name| {
            let index = match path_names.iter().position(|known| *known == name) {
                Some(index) => index,
                None if path_names.len() < usize::from(NO_PATH) => {
                    path_names.push(name);
                    path_names.len() - 1
                }
                None => 0,
            };
            u16::try_from(index).unwrap_or(NO_PATH)
        });
    FramePlace {
        x: coordinate(tags::COLUMN_POSITION_IN_TOTAL_IMAGE_PIXEL_MATRIX),
        y: coordinate(tags::ROW_POSITION_IN_TOTAL_IMAGE_PIXEL_MATRIX),
        z,
        path,
    }
}

/// Row and column spacing (mm) of a Pixel Measures item.
fn pixel_spacing(groups: &DataSet) -> Option<(f64, f64)> {
    let spacing = groups
        .item(tags::PIXEL_MEASURES_SEQUENCE)?
        .numbers(tags::PIXEL_SPACING);
    match spacing.as_slice() {
        [row, column, ..]
            if row.is_finite() && column.is_finite() && *row > 0.0 && *column > 0.0 =>
        {
            Some((*row, *column))
        }
        _ => None,
    }
}

/// One DICOM file of a series.
pub(crate) struct Instance {
    pub path: PathBuf,
    pub file: Arc<PositionalFile>,
    pub parsed: ParsedFile,
    /// Where each frame lies (empty without per-frame functional groups).
    pub places: Vec<FramePlace>,
    /// The optical path identifiers the places refer to.
    pub path_names: Vec<String>,
    /// Pixel spacing of the first frame's functional groups.
    frame_spacing: Option<(f64, f64)>,
}

impl Instance {
    /// Reads the file at `path`. `None` when it belongs to another series
    /// than `series`.
    pub(crate) fn load(path: &Path, series: Option<&str>) -> Result<Option<Self>> {
        let file = PositionalFile::open(path)?;
        let mut places = Vec::new();
        let mut path_names = Vec::new();
        let mut frame_spacing = None;
        let parsed = part10::parse(
            &file,
            &ParseOptions {
                series,
                max_header_bytes: None,
            },
            &mut |item, _| {
                if frame_spacing.is_none() {
                    frame_spacing = pixel_spacing(item);
                }
                places.push(frame_place(item, &mut path_names));
                true
            },
        )?;
        if !parsed.complete {
            return Ok(None);
        }
        Ok(Some(Self {
            path: path.to_path_buf(),
            file: Arc::new(file),
            parsed,
            places,
            path_names,
            frame_spacing,
        }))
    }

    /// Roughly the memory its header and frame places take.
    fn kept_bytes(&self) -> u64 {
        self.parsed.kept_bytes
            + (self.places.len() * std::mem::size_of::<FramePlace>()) as u64
            + self
                .path_names
                .iter()
                .map(|name| name.len() as u64 + 24)
                .sum::<u64>()
    }

    pub(crate) fn data(&self) -> &DataSet {
        &self.parsed.data
    }

    pub(crate) fn name(&self) -> String {
        self.path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "a DICOM file".to_string())
    }

    pub(crate) fn series_uid(&self) -> Option<String> {
        self.data().string(tags::SERIES_INSTANCE_UID)
    }

    fn sop_instance_uid(&self) -> String {
        self.data()
            .string(tags::SOP_INSTANCE_UID)
            .unwrap_or_default()
    }

    fn is_whole_slide_image(&self) -> bool {
        self.parsed.sop_class().as_deref() == Some(DICOM_WSI_SOP_CLASS)
    }

    /// Image Type value 3: `VOLUME`, `LABEL`, `OVERVIEW`, `THUMBNAIL`, …
    fn flavor(&self) -> Option<String> {
        self.data().strings(tags::IMAGE_TYPE).into_iter().nth(2)
    }

    /// Columns and rows of the Total Pixel Matrix, else of the frame.
    fn matrix(&self) -> Option<(u64, u64)> {
        let data = self.data();
        let size = data
            .uint(tags::TOTAL_PIXEL_MATRIX_COLUMNS)
            .zip(data.uint(tags::TOTAL_PIXEL_MATRIX_ROWS))
            .or_else(|| data.uint(tags::COLUMNS).zip(data.uint(tags::ROWS)))?;
        (size.0 > 0 && size.1 > 0 && size.0 <= MAX_SIDE && size.1 <= MAX_SIDE).then_some(size)
    }

    fn instance_number(&self) -> i64 {
        self.data().int(tags::INSTANCE_NUMBER).unwrap_or(0)
    }

    fn shared_groups(&self) -> Option<&DataSet> {
        self.data().item(tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE)
    }

    /// The Z offset (nm) the shared functional groups give, or
    /// [`UNKNOWN`].
    fn shared_z(&self) -> i32 {
        self.shared_groups()
            .and_then(|groups| groups.item(tags::PLANE_POSITION_SLIDE_SEQUENCE))
            .and_then(|plane| plane.number(tags::Z_OFFSET_IN_SLIDE_COORDINATE_SYSTEM))
            .and_then(nanometres)
            .unwrap_or(UNKNOWN)
    }

    /// The spacing of the focal planes (nm): Spacing Between Slices.
    fn plane_spacing(&self) -> Option<i32> {
        let spacing = self
            .shared_groups()
            .and_then(|groups| groups.item(tags::PIXEL_MEASURES_SEQUENCE))
            .and_then(|measures| measures.number(tags::SPACING_BETWEEN_SLICES))
            .or_else(|| self.data().number(tags::SPACING_BETWEEN_SLICES))?;
        // Millimetres to micrometres.
        let spacing = nanometres(spacing * 1000.0)?;
        (spacing > 0).then_some(spacing)
    }

    /// Row and column pixel spacing in mm.
    pub(crate) fn pixel_spacing(&self) -> Option<(f64, f64)> {
        self.shared_groups()
            .and_then(pixel_spacing)
            .or(self.frame_spacing)
    }

    /// Identifiers of the Optical Path Sequence, in order.
    fn optical_paths(&self) -> Vec<String> {
        self.data()
            .items(tags::OPTICAL_PATH_SEQUENCE)
            .iter()
            .map(|path| {
                path.string(tags::OPTICAL_PATH_IDENTIFIER)
                    .unwrap_or_default()
            })
            .collect()
    }

    /// The item of the Optical Path Sequence of `identifier` (the first
    /// item when none is).
    fn optical_path(&self, identifier: Option<&str>) -> Option<&DataSet> {
        let paths = self.data().items(tags::OPTICAL_PATH_SEQUENCE);
        identifier
            .and_then(|identifier| {
                paths.iter().find(|path| {
                    path.string(tags::OPTICAL_PATH_IDENTIFIER).as_deref() == Some(identifier)
                })
            })
            .or_else(|| paths.first())
    }

    pub(crate) fn icc_profile(&self, path: Option<&str>) -> Option<Vec<u8>> {
        self.optical_path(path)?
            .bytes(tags::ICC_PROFILE)
            .filter(|profile| !profile.is_empty())
            .map(<[u8]>::to_vec)
    }

    pub(crate) fn objective_power(&self, path: Option<&str>) -> Option<f64> {
        self.optical_path(path)?.number(tags::OBJECTIVE_LENS_POWER)
    }

    /// The optical path the shared functional groups give.
    fn shared_path(&self) -> Option<String> {
        self.shared_groups()?
            .item(tags::OPTICAL_PATH_IDENTIFICATION_SEQUENCE)?
            .string(tags::OPTICAL_PATH_IDENTIFIER)
    }

    fn focal_planes(&self) -> u64 {
        self.data()
            .uint(tags::TOTAL_PIXEL_MATRIX_FOCAL_PLANES)
            .filter(|planes| *planes > 0)
            .unwrap_or(1)
    }

    fn optical_path_count(&self) -> u64 {
        self.data()
            .uint(tags::NUMBER_OF_OPTICAL_PATHS)
            .filter(|paths| *paths > 0)
            .unwrap_or(1)
    }

    fn dimension_organization(&self) -> Option<String> {
        self.data().string(tags::DIMENSION_ORGANIZATION_TYPE)
    }

    fn frames(&self) -> u64 {
        self.data()
            .uint(tags::NUMBER_OF_FRAMES)
            .filter(|frames| *frames > 0)
            .unwrap_or(1)
    }

    /// The Concatenation UID and the part's number and frame offset, when
    /// the file is part of a concatenation.
    fn concatenation(&self) -> Option<(String, u64, Option<u64>)> {
        let uid = self.data().string(tags::CONCATENATION_UID)?;
        Some((
            uid,
            self.data().uint(tags::IN_CONCATENATION_NUMBER).unwrap_or(1),
            self.data().uint(tags::CONCATENATION_FRAME_OFFSET_NUMBER),
        ))
    }

    /// A key of the image this file is (part of).
    fn image_key(&self) -> String {
        match self.concatenation() {
            Some((uid, _, _)) => format!("concatenation {uid}"),
            None => format!("instance {}", self.sop_instance_uid()),
        }
    }
}

/// The other files next to `path` that may belong to its series: files
/// only, not hidden ones, sorted.
fn neighbours(path: &Path) -> Vec<PathBuf> {
    let dir = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let own_name = path.file_name();
    let mut files: Vec<PathBuf> = match std::fs::read_dir(dir) {
        Ok(entries) => entries
            .take(MAX_DIR_ENTRIES)
            .filter_map(std::result::Result::ok)
            .filter(|entry| {
                Some(entry.file_name().as_os_str()) != own_name
                    && !entry.file_name().to_string_lossy().starts_with('.')
            })
            .map(|entry| entry.path())
            .filter(|candidate| candidate.is_file())
            .collect(),
        Err(error) => {
            debug!("{}: {error}", dir.display());
            Vec::new()
        }
    };
    files.sort();
    files
}

/// Whether two Z offsets (nm) are those of different focal planes.
fn differs(a: i32, b: i32) -> bool {
    (i64::from(a) - i64::from(b)).abs() > PLANE_TOLERANCE
}

/// Most places of an image followed when looking for a stack.
const MAX_TRACKED_PLACES: usize = 1 << 20;

/// Follows the Z offsets of an image's frames, to see whether it is a stack
/// (frames of one place and optical path at different Z offsets).
///
/// Frames of different places may lie at different Z offsets, the focus the
/// scanner found for each, and still be one focal plane: those Z offsets
/// say nothing about planes.
#[derive(Default)]
struct ZOffsets {
    /// The first Z offset, and whether frames have others.
    first: Option<i32>,
    varied: bool,
    /// The Z offset of each place and optical path.
    places: HashMap<(u16, i32, i32), i32>,
}

impl ZOffsets {
    /// Takes the frame at `place` in: whether another frame of its place and
    /// optical path lies at a different Z offset.
    fn add(&mut self, place: FramePlace) -> bool {
        let z = place.z;
        if z == UNKNOWN {
            return false;
        }
        match self.first {
            None => self.first = Some(z),
            Some(first) if !differs(first, z) => {}
            Some(_) => self.varied = true,
        }
        // Frames without a position cannot overlap.
        if place.x == UNKNOWN || place.y == UNKNOWN {
            return false;
        }
        match self.places.get(&(place.path, place.x, place.y)) {
            Some(known) => differs(*known, z),
            None => {
                if self.places.len() < MAX_TRACKED_PLACES {
                    self.places.insert((place.path, place.x, place.y), z);
                }
                false
            }
        }
    }

    /// The Z offset all frames have, when they have one.
    fn single(&self) -> Option<i32> {
        self.first.filter(|_| !self.varied)
    }
}

/// The frame size of an image whose data set gives the position of every
/// frame (one not `TILED_FULL`).
fn tiles_of(data: &DataSet) -> Option<(i64, i64)> {
    if data.string(tags::DIMENSION_ORGANIZATION_TYPE).as_deref() == Some("TILED_FULL") {
        return None;
    }
    let side = |tag| {
        data.uint(tag)
            .filter(|side| (1..=65_535).contains(side))
            .and_then(|side| i64::try_from(side).ok())
    };
    side(tags::COLUMNS).zip(side(tags::ROWS))
}

/// What a series' files say about its focal planes, from their headers.
struct Preview {
    series: String,
    volume: bool,
    size: Option<(u64, u64)>,
    image: String,
    sop: String,
    planes: u64,
    /// Whether its frames are a stack: frames of one place and optical
    /// path at different Z offsets.
    stack: bool,
    /// Whether its frames lie off its tile grid, which OpenSlide opens but
    /// cannot read.
    misaligned: bool,
    /// Whether eov can decode its frames, as far as its attributes say.
    decodable: bool,
    /// The Z offset (nm) all its frames have, if one is known.
    z: Option<i32>,
}

impl Preview {
    /// The header of the file at `path`, read at most as far as needed to
    /// know its focal planes; `None` when it is not a DICOM file of
    /// `series`.
    fn read(path: &Path, series: Option<&str>) -> Option<Self> {
        let file = PositionalFile::open(path).ok()?;
        let mut offsets = ZOffsets::default();
        let mut path_names = Vec::new();
        let mut stack = false;
        // The tiles of an image that gives its frames' positions.
        let mut tiles: Option<Option<(i64, i64)>> = None;
        let mut misaligned = false;
        let parsed = part10::parse(
            &file,
            &ParseOptions {
                series,
                max_header_bytes: Some(CLAIM_HEADER_BYTES),
            },
            &mut |item, data| {
                let place = frame_place(item, &mut path_names);
                if let Some((width, height)) = *tiles.get_or_insert_with(|| tiles_of(data))
                    && place.x != UNKNOWN
                    && place.y != UNKNOWN
                {
                    misaligned |= i64::from(place.x).rem_euclid(width) != 0
                        || i64::from(place.y).rem_euclid(height) != 0;
                }
                stack = offsets.add(place);
                !stack
            },
        );
        let parsed = match parsed {
            Ok(parsed) => parsed,
            Err(error) => {
                debug!("{}: {error}", path.display());
                return None;
            }
        };
        let instance = Instance {
            path: path.to_path_buf(),
            file: Arc::new(file),
            parsed,
            places: Vec::new(),
            path_names: Vec::new(),
            frame_spacing: None,
        };
        if !instance.is_whole_slide_image() {
            return None;
        }
        let uid = instance.series_uid()?;
        if series.is_some_and(|series| series != uid) {
            return None;
        }
        // The shared Z offset counts for images whose frames give none.
        let shared = match instance.shared_z() {
            UNKNOWN => None,
            z => Some(z),
        };
        Some(Self {
            series: uid,
            volume: instance.flavor().as_deref() == Some("VOLUME"),
            size: instance.matrix(),
            image: instance.image_key(),
            sop: instance.sop_instance_uid(),
            planes: instance.focal_planes(),
            stack,
            misaligned,
            decodable: frame_format(&instance).is_ok(),
            z: match offsets.first {
                Some(_) => offsets.single(),
                None => shared,
            },
        })
    }

    /// Whether OpenSlide cannot show the image: several focal planes of its
    /// own, or frames off its tile grid.
    fn beyond_openslide(&self) -> bool {
        self.volume && (self.planes > 1 || self.stack || self.misaligned)
    }
}

/// Whether OpenSlide cannot show the series of the DICOM file at `path`, as
/// far as the headers of the files in its folder say (several focal planes,
/// frames off the tile grid, which OpenSlide opens but cannot read), and
/// eov can read its images. What eov cannot read is left to OpenSlide, if
/// OpenSlide can show it.
pub(crate) fn needs_eov(path: &Path) -> bool {
    let Some(first) = Preview::read(path, None) else {
        return false;
    };
    // Files of the series seen: their frames may be read in full.
    let mut seen = 1;
    let mut several = first.beyond_openslide();
    let mut decodable = !first.volume || first.decodable;
    // The Z offsets of the images of each level.
    let mut levels: HashMap<(u64, u64), Vec<(String, i32)>> = HashMap::new();
    let mut add = |preview: &Preview| -> bool {
        let (Some(size), Some(z)) = (preview.size, preview.z) else {
            return false;
        };
        if !preview.volume {
            return false;
        }
        let known = levels.entry(size).or_default();
        if known
            .iter()
            .any(|(image, other)| *image != preview.image && differs(*other, z))
        {
            return true;
        }
        known.push((preview.image.clone(), z));
        false
    };
    several |= add(&first);
    for path in neighbours(path) {
        let Some(preview) = Preview::read(&path, Some(&first.series)) else {
            continue;
        };
        if preview.sop == first.sop {
            continue;
        }
        seen += 1;
        if seen > MAX_CLAIM_INSTANCES {
            break;
        }
        several |= preview.beyond_openslide() | add(&preview);
        decodable &= !preview.volume || preview.decodable;
        if !decodable {
            return false;
        }
    }
    several && decodable
}

/// The series of the DICOM file at `path`: that file first, then the
/// others of its series in its folder.
pub(crate) fn load(path: &Path) -> Result<Vec<Instance>> {
    let first = Instance::load(path, None)?
        .ok_or_else(|| Error::InvalidFormat("the file could not be read".into()))?;
    if !first.is_whole_slide_image() {
        let class = first.parsed.sop_class().unwrap_or_default();
        return Err(Error::UnsupportedFormat(format!(
            "a DICOM file of storage class {class}, not a whole-slide image"
        )));
    }
    let series = first
        .series_uid()
        .ok_or_else(|| Error::InvalidFormat("the file has no Series Instance UID".into()))?;
    let mut seen: HashSet<String> = HashSet::new();
    seen.insert(first.sop_instance_uid());
    let mut bytes = first.kept_bytes();
    let mut instances = vec![first];
    for path in neighbours(path) {
        if instances.len() >= MAX_INSTANCES || bytes > MAX_SERIES_BYTES {
            warn!(
                "The DICOM series has more instances than eov reads at once ({} read)",
                instances.len()
            );
            break;
        }
        match Instance::load(&path, Some(&series)) {
            Ok(Some(instance))
                if instance.is_whole_slide_image()
                    && instance.series_uid().as_deref() == Some(series.as_str()) =>
            {
                if seen.insert(instance.sop_instance_uid()) {
                    bytes = bytes.saturating_add(instance.kept_bytes());
                    instances.push(instance);
                } else {
                    debug!("{}: a copy of an instance", path.display());
                }
            }
            Ok(_) => {}
            Err(error) => debug!("{}: {error}", path.display()),
        }
    }
    Ok(instances)
}

/// How the bytes of a frame become pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Codec {
    Jpeg(JpegColour),
    /// JPEG 2000. The codestream holds its own component transform, so the
    /// decoded components are RGB or grey.
    Jpeg2000,
    /// Uncompressed samples, interleaved or (planar) one after another.
    Raw {
        planar: bool,
    },
}

/// The pixel format of an instance's frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Format {
    tile: (u32, u32),
    samples: u16,
    codec: Codec,
    /// Bytes of one uncompressed frame.
    frame_bytes: u64,
    frames: u64,
}

/// The name of a pixel data compression, for messages.
fn transfer_syntax_name(uid: &str) -> String {
    let name = match uid {
        "1.2.840.10008.1.2.4.57" | "1.2.840.10008.1.2.4.70" => "lossless JPEG",
        "1.2.840.10008.1.2.4.80" | "1.2.840.10008.1.2.4.81" => "JPEG-LS",
        "1.2.840.10008.1.2.4.92" | "1.2.840.10008.1.2.4.93" => "JPEG 2000 Part 2",
        "1.2.840.10008.1.2.4.201"
        | "1.2.840.10008.1.2.4.202"
        | "1.2.840.10008.1.2.4.203"
        | "1.2.840.10008.1.2.4.204" => "High-Throughput JPEG 2000",
        "1.2.840.10008.1.2.4.110" | "1.2.840.10008.1.2.4.111" | "1.2.840.10008.1.2.4.112" => {
            "JPEG XL"
        }
        "1.2.840.10008.1.2.5" => "RLE",
        "1.2.840.10008.1.2.4.100"
        | "1.2.840.10008.1.2.4.101"
        | "1.2.840.10008.1.2.4.102"
        | "1.2.840.10008.1.2.4.103"
        | "1.2.840.10008.1.2.4.104"
        | "1.2.840.10008.1.2.4.105"
        | "1.2.840.10008.1.2.4.106"
        | "1.2.840.10008.1.2.4.107"
        | "1.2.840.10008.1.2.4.108" => "video",
        _ => "an unknown compression",
    };
    format!("{name} (DICOM transfer syntax {uid})")
}

/// The pixel format of `instance` (its frames, and that the file has the
/// pixel data for them), or why eov cannot read it.
fn pixel_format(instance: &Instance) -> Result<Format> {
    let name = instance.name();
    let invalid = |what: String| Error::InvalidFormat(format!("{name}: {what}"));
    let Some(pixel_data) = instance.parsed.pixel_data else {
        return Err(invalid("no pixel data".into()));
    };
    if pixel_data.tag != tags::PIXEL_DATA {
        return Err(Error::Unsupported("floating-point DICOM images".into()));
    }
    let format = frame_format(instance)?;
    match (format.codec, pixel_data.length) {
        (Codec::Jpeg(_) | Codec::Jpeg2000, Some(_)) => {
            return Err(invalid("the compressed frames are not encapsulated".into()));
        }
        (Codec::Raw { .. }, None) => {
            return Err(invalid("the uncompressed frames are encapsulated".into()));
        }
        (Codec::Raw { .. }, Some(length)) if length < format.frame_bytes => {
            return Err(invalid("the pixel data holds no whole frame".into()));
        }
        _ => {}
    }
    Ok(format)
}

/// The format of the frames of `instance`, as its attributes give it, or why
/// eov cannot read it.
fn frame_format(instance: &Instance) -> Result<Format> {
    let data = instance.data();
    let name = instance.name();
    let invalid = |what: String| Error::InvalidFormat(format!("{name}: {what}"));
    let samples = data.uint(tags::SAMPLES_PER_PIXEL).unwrap_or(0);
    let bits = (
        data.uint(tags::BITS_ALLOCATED).unwrap_or(0),
        data.uint(tags::BITS_STORED).unwrap_or(0),
    );
    if bits != (8, 8) {
        return Err(Error::Unsupported(format!(
            "{}-bit DICOM images (eov reads 8-bit ones)",
            bits.1.max(bits.0)
        )));
    }
    if data.uint(tags::PIXEL_REPRESENTATION).unwrap_or(0) != 0 {
        return Err(Error::Unsupported("signed DICOM pixel data".into()));
    }
    if samples != 1 && samples != 3 {
        return Err(Error::Unsupported(format!(
            "DICOM images with {samples} samples per pixel"
        )));
    }
    let (columns, rows) = (
        data.uint(tags::COLUMNS).unwrap_or(0),
        data.uint(tags::ROWS).unwrap_or(0),
    );
    let tile = match (u32::try_from(columns), u32::try_from(rows)) {
        (Ok(columns), Ok(rows))
            if columns > 0
                && rows > 0
                && columns <= 65_535
                && rows <= 65_535
                && u64::from(columns) * u64::from(rows) <= MAX_FRAME_PIXELS =>
        {
            (columns, rows)
        }
        _ => {
            return Err(Error::Unsupported(format!(
                "DICOM frames of {columns} × {rows} pixels"
            )));
        }
    };
    let photometric = data
        .string(tags::PHOTOMETRIC_INTERPRETATION)
        .unwrap_or_default();
    let planar = data.uint(tags::PLANAR_CONFIGURATION).unwrap_or(0) == 1 && samples == 3;
    let syntax = instance.parsed.transfer_syntax.as_str();
    let codec = match syntax {
        JPEG_BASELINE | JPEG_EXTENDED => match (samples, photometric.as_str()) {
            (3, "YBR_FULL_422" | "YBR_FULL") => Codec::Jpeg(JpegColour::YCbCr),
            (3, "RGB") => Codec::Jpeg(JpegColour::Rgb),
            (1, "MONOCHROME2") => Codec::Jpeg(JpegColour::Auto),
            (_, photometric) => {
                return Err(Error::Unsupported(format!(
                    "JPEG DICOM images with the photometric interpretation {photometric:?}"
                )));
            }
        },
        // The codestream's component transform (YBR_ICT, YBR_RCT: there is
        // one; RGB: there is none) is undone by the decoder, which returns
        // RGB either way.
        JPEG_2000_LOSSLESS | JPEG_2000 => match (samples, photometric.as_str()) {
            (3, "YBR_ICT" | "YBR_RCT" | "RGB") | (1, "MONOCHROME2") => Codec::Jpeg2000,
            (_, photometric) => {
                return Err(Error::Unsupported(format!(
                    "JPEG 2000 DICOM images with the photometric interpretation {photometric:?}"
                )));
            }
        },
        IMPLICIT_VR_LITTLE_ENDIAN | EXPLICIT_VR_LITTLE_ENDIAN => {
            match (samples, photometric.as_str()) {
                (3, "RGB") => Codec::Raw { planar },
                (1, "MONOCHROME2") => Codec::Raw { planar: false },
                (_, photometric) => {
                    return Err(Error::Unsupported(format!(
                        "uncompressed DICOM images with the photometric interpretation \
                         {photometric:?}"
                    )));
                }
            }
        }
        other => {
            return Err(Error::Unsupported(transfer_syntax_name(other)));
        }
    };
    let frames = instance.frames();
    if frames > part10::MAX_FRAMES {
        return Err(invalid(format!("{frames} frames")));
    }
    let frame_bytes = u64::from(tile.0) * u64::from(tile.1) * samples;
    Ok(Format {
        tile,
        samples: samples as u16,
        codec,
        frame_bytes,
        frames,
    })
}

/// The frames of one file.
pub(crate) struct Part {
    /// Unique in the slide: the stream of its tiles in the tile cache.
    pub id: u64,
    pub name: String,
    pub file: Arc<PositionalFile>,
    pub pixel_data: PixelData,
    extended_offsets: Option<Vec<u64>>,
    pub frames: u64,
    pub tile: (u32, u32),
    pub samples: u16,
    pub codec: Codec,
    frame_bytes: u64,
    index: OnceLock<std::result::Result<FrameIndex, String>>,
}

impl Part {
    /// The frame index, built when the first frame is read.
    pub(crate) fn index(&self) -> std::result::Result<&FrameIndex, String> {
        self.index
            .get_or_init(|| {
                FrameIndex::build(
                    &self.file,
                    &self.pixel_data,
                    self.frames,
                    self.frame_bytes,
                    self.extended_offsets.as_deref(),
                )
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

/// The frames `[first, first + part.frames)` of an image, in its part.
#[derive(Clone)]
pub(crate) struct Span {
    pub first: u64,
    pub part: Arc<Part>,
}

/// Where the frames of an image of one focal plane and optical path lie.
pub(crate) enum Grid {
    /// Frame `base + row × across + column` at (`column`, `row`) of the
    /// tile grid.
    Full { across: u64, down: u64, base: u64 },
    /// Frames at given positions, sorted by the grid cell their corner lies
    /// in ([`cell`]).
    Sparse {
        stride: u64,
        entries: Arc<[SparseEntry]>,
    },
}

/// A frame at pixel (`x`, `y`) (may lie partly outside the image).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SparseEntry {
    pub cell: u64,
    pub frame: u64,
    pub x: i32,
    pub y: i32,
}

/// The grid cell of a frame whose corner is at pixel (`x`, `y`) of a level
/// with tiles of `tile`, numbered row by row with a stride of
/// `columns + 1` from the cell left above the level.
pub(crate) fn cell(x: i64, y: i64, tile: (u32, u32), stride: u64) -> Option<u64> {
    let column = x.div_euclid(i64::from(tile.0)) + 1;
    let row = y.div_euclid(i64::from(tile.1)) + 1;
    let column = u64::try_from(column).ok().filter(|c| *c < stride)?;
    let row = u64::try_from(row).ok()?;
    row.checked_mul(stride)?.checked_add(column)
}

/// The frames of one image of a level, in one focal plane and one optical
/// path.
pub(crate) struct Layer {
    pub tile: (u32, u32),
    pub spans: Arc<[Span]>,
    pub grid: Grid,
}

/// A focal plane: its Z offset (nm), or an arbitrary number when the file
/// does not give one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum PlaneKey {
    At(i32),
    Unknown(u32),
}

impl PlaneKey {
    /// Z offset in micrometres, when known.
    pub(crate) fn micrometres(self) -> Option<f64> {
        match self {
            Self::At(nm) => Some(f64::from(nm) / 1000.0),
            Self::Unknown(_) => None,
        }
    }
}

/// A pyramid level.
pub(crate) struct LevelData {
    pub width: u64,
    pub height: u64,
    pub tile: (u32, u32),
    /// The level's focal planes, ordered.
    pub planes: Vec<PlaneKey>,
    /// Per plane of `planes`: its images, in order of priority (the first
    /// covers the others where they overlap).
    pub layers: Vec<Vec<Layer>>,
    /// Per focal plane of the series: which of `planes` is shown.
    pub shown: Vec<u32>,
}

/// An associated image.
pub(crate) struct AssociatedData {
    pub name: &'static str,
    pub width: u64,
    pub height: u64,
    pub layer: Layer,
    pub icc_profile: Option<Vec<u8>>,
}

/// What a series holds.
pub(crate) struct Series {
    pub levels: Vec<LevelData>,
    /// The focal planes of the series (those of the level with the most).
    pub planes: Vec<PlaneKey>,
    pub initial_plane: u32,
    pub associated: Vec<AssociatedData>,
    /// The optical path shown, its position in the level-0 image's Optical
    /// Path Sequence and how many the series has.
    pub path: String,
    pub paths: usize,
    /// The instance whose attributes describe the slide: the level-0 image
    /// of the plane shown first.
    pub primary: usize,
}

/// A part of an image: its frames start at `first` (in the image's frames).
struct ImagePart<'a> {
    first: u64,
    instance: usize,
    format: Format,
    data: &'a Instance,
}

/// One image: an instance, or the parts of a concatenation.
struct Image<'a> {
    parts: Vec<ImagePart<'a>>,
    size: (u64, u64),
    /// Frames of all its parts.
    frames: u64,
}

impl<'a> Image<'a> {
    fn lead(&self) -> &'a Instance {
        self.parts[0].data
    }

    fn tile(&self) -> (u32, u32) {
        self.parts[0].format.tile
    }

    /// The part and frame of it that hold frame `index` of the image.
    fn locate(&self, index: u64) -> Option<(&ImagePart<'a>, u64)> {
        let part = self.parts.iter().rev().find(|part| part.first <= index)?;
        let local = index - part.first;
        (local < part.format.frames).then_some((part, local))
    }

    /// The place of frame `index`, when the per-frame functional groups
    /// give it.
    fn place(&self, index: u64) -> Option<(FramePlace, &'a Instance)> {
        let (part, local) = self.locate(index)?;
        let place = *part.data.places.get(usize::try_from(local).ok()?)?;
        Some((place, part.data))
    }
}

/// The images among `volumes` (an instance, or a concatenation's parts),
/// in order of instance number and path, without the instances `format`
/// refuses. Parts of one concatenation that do not match are left out.
fn images<'a>(volumes: &[(usize, &'a Instance, Format)]) -> Vec<Image<'a>> {
    // Group the parts of each image.
    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (index, (_, instance, _)) in volumes.iter().enumerate() {
        let key = instance.image_key();
        let group = groups.entry(key.clone()).or_default();
        if group.is_empty() {
            order.push(key);
        }
        group.push(index);
    }
    let mut out = Vec::new();
    for key in order {
        let Some(mut members) = groups.remove(&key) else {
            continue;
        };
        // Order the parts by their number in the concatenation.
        members.sort_by_key(|&index| {
            let (_, instance, _) = &volumes[index];
            let number = instance.concatenation().map_or(1, |(_, number, _)| number);
            (number, instance.path.clone())
        });
        let mut parts: Vec<ImagePart<'a>> = Vec::new();
        let mut seen_numbers: HashSet<u64> = HashSet::new();
        let mut running = 0u64;
        let explicit = members.iter().all(|&index| {
            volumes[index]
                .1
                .concatenation()
                .is_some_and(|(_, _, offset)| offset.is_some())
        });
        for index in members {
            let (instance_index, instance, format) = volumes[index];
            let (number, offset) = instance
                .concatenation()
                .map_or((1, None), |(_, number, offset)| (number, offset));
            if !seen_numbers.insert(number) {
                warn!(
                    "{}: another part {number} of a concatenation is ignored",
                    instance.name()
                );
                continue;
            }
            if let Some(first) = parts.first() {
                let lead = first.data;
                let matches = lead.matrix() == instance.matrix()
                    && first.format.tile == format.tile
                    && first.format.samples == format.samples;
                if !matches {
                    warn!(
                        "{} does not match the other parts of its concatenation and is ignored",
                        instance.name()
                    );
                    continue;
                }
            }
            let first = if explicit {
                offset.unwrap_or(running)
            } else {
                running
            };
            // Overlapping or out-of-order offsets: number the frames
            // cumulatively instead.
            let first = if first < running { running } else { first };
            parts.push(ImagePart {
                first,
                instance: instance_index,
                format,
                data: instance,
            });
            running = first.saturating_add(format.frames);
        }
        if parts.is_empty() {
            continue;
        }
        let Some(size) = parts[0].data.matrix() else {
            warn!("{}: no image size", parts[0].data.name());
            continue;
        };
        out.push(Image {
            size,
            frames: running,
            parts,
        });
    }
    out
}

/// A frame's plane and path, the two things an image of a level is made of
/// besides its frames' positions.
struct Placement {
    path: String,
    plane: PlaneKey,
    grid: Grid,
}

/// The frame layout of `image`.
fn placements(image: &Image<'_>) -> Result<Vec<Placement>> {
    let lead = image.lead();
    let full = lead.dimension_organization().as_deref() == Some("TILED_FULL");
    let explicit = !full
        && image.parts.iter().any(|part| {
            part.data
                .places
                .iter()
                .any(|place| place.x != UNKNOWN && place.y != UNKNOWN)
        });
    if explicit {
        Ok(sparse_placements(image))
    } else {
        full_placements(image)
    }
}

/// Frames in order: columns, rows, focal planes, optical paths.
fn full_placements(image: &Image<'_>) -> Result<Vec<Placement>> {
    let lead = image.lead();
    let tile = image.tile();
    let (width, height) = image.size;
    let across = width.div_ceil(u64::from(tile.0));
    let down = height.div_ceil(u64::from(tile.1));
    let planes = lead.focal_planes();
    let paths = lead.optical_path_count();
    if planes > MAX_FOCAL_PLANES || paths > MAX_OPTICAL_PATHS {
        return Err(Error::InvalidFormat(format!(
            "{} focal planes and {} optical paths",
            planes, paths
        )));
    }
    let per_plane = across
        .checked_mul(down)
        .filter(|tiles| tiles.checked_mul(planes * paths).is_some())
        .ok_or_else(|| Error::InvalidFormat("the image has too many frames".into()))?;
    let identifiers = lead.optical_paths();
    let shared_path = lead.shared_path();
    let shared_z = lead.shared_z();
    let spacing = lead.plane_spacing();
    let mut out = Vec::new();
    for path in 0..paths {
        let path_id = if paths == 1 {
            shared_path
                .clone()
                .or_else(|| {
                    image
                        .place(0)
                        .and_then(|(place, instance)| path_name(instance, place.path))
                })
                .or_else(|| identifiers.first().cloned())
                .unwrap_or_default()
        } else {
            identifiers
                .get(path as usize)
                .cloned()
                .filter(|identifier| !identifier.is_empty())
                .unwrap_or_else(|| format!("#{}", path + 1))
        };
        let mut found: Vec<(u64, PlaneKey, u64)> = Vec::new();
        for plane in 0..planes {
            let base = (path * planes + plane) * per_plane;
            if base >= image.frames {
                // The image lacks the frames of this plane and path.
                continue;
            }
            let per_frame = image.place(base).map_or(UNKNOWN, |(place, _)| place.z);
            let key = if per_frame != UNKNOWN {
                PlaneKey::At(per_frame)
            } else if planes == 1 {
                match shared_z {
                    UNKNOWN => PlaneKey::Unknown(0),
                    z => PlaneKey::At(z),
                }
            } else {
                let base_z = if shared_z == UNKNOWN { 0 } else { shared_z };
                match spacing {
                    Some(spacing) => i64::from(base_z)
                        .checked_add(i64::from(spacing) * plane as i64)
                        .and_then(|z| i32::try_from(z).ok())
                        .filter(|z| *z != UNKNOWN)
                        .map_or(PlaneKey::Unknown(plane as u32), PlaneKey::At),
                    None => PlaneKey::Unknown(plane as u32),
                }
            };
            found.push((plane, key, base));
        }
        // Planes the file does not tell apart are numbered.
        let distinct: HashSet<PlaneKey> = found.iter().map(|(_, key, _)| *key).collect();
        for &(plane, key, base) in &found {
            let plane = if distinct.len() == found.len() {
                key
            } else {
                PlaneKey::Unknown(plane as u32)
            };
            out.push(Placement {
                path: path_id.clone(),
                plane,
                grid: Grid::Full { across, down, base },
            });
        }
    }
    Ok(out)
}

/// The identifier of a frame's optical path (`path` of its [`FramePlace`]).
fn path_name(instance: &Instance, path: u16) -> Option<String> {
    (path != NO_PATH)
        .then(|| instance.path_names.get(usize::from(path)).cloned())
        .flatten()
}

/// A frame placed at a position, before it is given a focal plane.
#[derive(Debug, Clone, Copy)]
struct PlacedFrame {
    z: i32,
    entry: SparseEntry,
}

/// The focal plane of each of `frames`, which belong to one optical path.
///
/// A stack has several frames at one place. Where frames of one place lie at
/// several Z offsets, those Z offsets are the focal planes - unless the
/// frames' offsets are far more varied than the frames of a place: then each
/// place has its own heights (a scanner's focus map) and planes are numbered
/// from the lowest of each place. Without frames of one place, the frames
/// are one plane whatever their Z offsets.
fn plane_keys(frames: &[PlacedFrame]) -> Vec<PlaneKey> {
    // Frames of one place, by rising Z offset.
    let mut order: Vec<usize> = (0..frames.len()).collect();
    order.sort_by_key(|&index| {
        let frame = &frames[index];
        (frame.entry.x, frame.entry.y, frame.z, index)
    });
    let same_place = |a: usize, b: usize| {
        frames[a].entry.x == frames[b].entry.x && frames[a].entry.y == frames[b].entry.y
    };
    // The most Z offsets frames of one place have, and how many frames.
    let mut most_offsets = 0;
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        let mut offsets = 1;
        while end < order.len() && same_place(order[start], order[end]) {
            if differs(frames[order[end]].z, frames[order[end - 1]].z) {
                offsets += 1;
            }
            end += 1;
        }
        most_offsets = most_offsets.max(offsets);
        start = end;
    }

    // The Z offsets the frames have, in clusters.
    let mut offsets: Vec<i32> = frames
        .iter()
        .map(|frame| frame.z)
        .filter(|z| *z != UNKNOWN)
        .collect();
    let first_of = z_clusters(&mut offsets);
    let mut planes: Vec<i32> = offsets.iter().map(|z| first_of(*z)).collect();
    planes.sort_unstable();
    planes.dedup();

    if most_offsets <= 1 {
        // No stack: one plane.
        let uniform = planes.len() <= 1 && frames.iter().all(|frame| frame.z != UNKNOWN);
        let key = match planes.first() {
            Some(z) if uniform => PlaneKey::At(*z),
            _ => PlaneKey::Unknown(0),
        };
        return vec![key; frames.len()];
    }
    if planes.len() <= 4 * most_offsets {
        return frames
            .iter()
            .map(|frame| {
                if frame.z == UNKNOWN {
                    PlaneKey::Unknown(0)
                } else {
                    PlaneKey::At(first_of(frame.z))
                }
            })
            .collect();
    }
    // Heights of their own at every place: planes numbered from the lowest.
    let mut keys = vec![PlaneKey::Unknown(0); frames.len()];
    let mut rank = 0u32;
    for (position, &index) in order.iter().enumerate() {
        rank = match position.checked_sub(1) {
            Some(previous) if same_place(order[previous], index) => {
                // A repeated frame (the same Z offset) is the same plane.
                if differs(frames[order[previous]].z, frames[index].z) {
                    rank + 1
                } else {
                    rank
                }
            }
            _ => 0,
        };
        keys[index] = PlaneKey::Unknown(rank);
    }
    keys
}

/// Frames at the positions the per-frame functional groups give.
fn sparse_placements(image: &Image<'_>) -> Vec<Placement> {
    let tile = image.tile();
    let (width, height) = image.size;
    let columns = width.div_ceil(u64::from(tile.0));
    let stride = columns + 1;
    let mut order: Vec<String> = Vec::new();
    let mut paths: HashMap<String, Vec<PlacedFrame>> = HashMap::new();
    let mut unplaced = 0usize;
    for part in &image.parts {
        let instance = part.data;
        let shared_z = instance.shared_z();
        let shared_path = instance
            .shared_path()
            .or_else(|| match instance.optical_paths().as_slice() {
                [only] => Some(only.clone()),
                _ => None,
            })
            .unwrap_or_default();
        for (local, place) in instance.places.iter().enumerate() {
            let local = local as u64;
            if local >= part.format.frames {
                break;
            }
            if place.x == UNKNOWN || place.y == UNKNOWN {
                unplaced += 1;
                continue;
            }
            let (x, y) = (i64::from(place.x), i64::from(place.y));
            let outside = x >= width as i64
                || y >= height as i64
                || x + i64::from(tile.0) <= 0
                || y + i64::from(tile.1) <= 0;
            if outside {
                continue;
            }
            let Some(cell) = cell(x, y, tile, stride) else {
                continue;
            };
            let path = path_name(instance, place.path).unwrap_or_else(|| shared_path.clone());
            let frames = paths.entry(path.clone()).or_insert_with(|| {
                order.push(path);
                Vec::new()
            });
            frames.push(PlacedFrame {
                z: if place.z != UNKNOWN {
                    place.z
                } else {
                    shared_z
                },
                entry: SparseEntry {
                    cell,
                    frame: part.first + local,
                    x: place.x,
                    y: place.y,
                },
            });
        }
    }
    if unplaced > 0 {
        warn!(
            "{}: {unplaced} frames have no position and are not shown",
            image.lead().name()
        );
    }
    let mut out = Vec::new();
    for path in order {
        let frames = paths.remove(&path).unwrap_or_default();
        let mut planes: BTreeMap<PlaneKey, Vec<SparseEntry>> = BTreeMap::new();
        for (frame, key) in frames.iter().zip(plane_keys(&frames)) {
            planes.entry(key).or_default().push(frame.entry);
        }
        for (plane, mut entries) in planes {
            // Frames of one cell keep the order of the file.
            entries.sort_by_key(|entry| (entry.cell, entry.frame));
            out.push(Placement {
                path: path.clone(),
                plane,
                grid: Grid::Sparse {
                    stride,
                    entries: entries.into(),
                },
            });
        }
    }
    out
}

/// The images of a level (by size) with the placements of their frames:
/// index of the image, and its planes and optical paths.
type LevelImages = ((u64, u64), Vec<(usize, Vec<Placement>)>);

/// Gives focal planes whose Z offsets differ by rounding only, in several
/// images or levels, the Z offset of the first of them.
fn merge_planes(levels: &mut [LevelImages]) {
    let mut offsets: Vec<i32> = levels
        .iter()
        .flat_map(|(_, images)| images)
        .flat_map(|(_, placements)| placements)
        .filter_map(|placement| match placement.plane {
            PlaneKey::At(z) => Some(z),
            PlaneKey::Unknown(_) => None,
        })
        .collect();
    let first_of = z_clusters(&mut offsets);
    for (_, images) in levels {
        for (_, placements) in images {
            for placement in placements {
                if let PlaneKey::At(z) = placement.plane {
                    placement.plane = PlaneKey::At(first_of(z));
                }
            }
        }
    }
}

/// Clusters of Z offsets (nm) that differ by rounding only: the first of the
/// cluster of an offset.
fn z_clusters(offsets: &mut Vec<i32>) -> impl Fn(i32) -> i32 + use<> {
    offsets.sort_unstable();
    offsets.dedup();
    let mut clusters: Vec<(i32, i32)> = Vec::new(); // (first, last)
    for z in offsets.iter() {
        match clusters.last_mut() {
            // No cluster is wider than the tolerance: heights that run into
            // one another (a focus map) do not become one plane.
            Some((first, last)) if !differs(*first, *z) => *last = *z,
            _ => clusters.push((*z, *z)),
        }
    }
    move |z| {
        clusters
            .partition_point(|(first, _)| *first <= z)
            .checked_sub(1)
            .and_then(|index| clusters.get(index))
            .map_or(z, |(first, _)| *first)
    }
}

/// Makes the [`Part`] of an instance (once).
type PartOf<'a> = dyn FnMut(usize, Format, &[Instance]) -> Option<Arc<Part>> + 'a;

/// Describes the series `instances` (the opened file first).
pub(crate) fn describe(instances: &[Instance]) -> Result<Series> {
    let mut volumes: Vec<(usize, &Instance, Format)> = Vec::new();
    let mut named: BTreeMap<&'static str, (usize, &Instance)> = BTreeMap::new();
    let mut first_error: Option<Error> = None;
    for (index, instance) in instances.iter().enumerate() {
        let flavor = instance.flavor();
        match flavor.as_deref() {
            Some("VOLUME") => match pixel_format(instance) {
                Ok(format) => volumes.push((index, instance, format)),
                Err(error @ Error::Unsupported(_)) => return Err(error),
                Err(error) => {
                    warn!("{error}");
                    first_error.get_or_insert(error);
                }
            },
            Some(flavor @ ("LABEL" | "OVERVIEW" | "THUMBNAIL")) => {
                let name = match flavor {
                    "LABEL" => "label",
                    "OVERVIEW" => "macro",
                    _ => "thumbnail",
                };
                named.entry(name).or_insert((index, instance));
            }
            _ => debug!(
                "{}: image type {} is not used",
                instance.name(),
                flavor.unwrap_or_default()
            ),
        }
    }
    // Instance order: number, then path.
    volumes.sort_by(|a, b| {
        (a.1.instance_number(), &a.1.path).cmp(&(b.1.instance_number(), &b.1.path))
    });
    let images = images(&volumes);

    let mut ids = 0u64;
    let mut parts_cache: HashMap<usize, Arc<Part>> = HashMap::new();
    let mut part_of =
        |instance: usize, format: Format, instances: &[Instance]| -> Option<Arc<Part>> {
            if let Some(part) = parts_cache.get(&instance) {
                return Some(Arc::clone(part));
            }
            let source = instances.get(instance)?;
            let pixel_data = source.parsed.pixel_data?;
            ids += 1;
            let part = Arc::new(Part {
                id: ids,
                name: source.name(),
                file: Arc::clone(&source.file),
                pixel_data,
                extended_offsets: source.parsed.extended_offsets.clone(),
                frames: format.frames,
                tile: format.tile,
                samples: format.samples,
                codec: format.codec,
                frame_bytes: format.frame_bytes,
                index: OnceLock::new(),
            });
            parts_cache.insert(instance, Arc::clone(&part));
            Some(part)
        };

    // Images with the layout of their frames.
    let mut levels: Vec<LevelImages> = Vec::new();
    for (index, image) in images.iter().enumerate() {
        match placements(image) {
            Ok(list) if !list.is_empty() => {
                match levels.iter_mut().find(|(size, _)| *size == image.size) {
                    Some((_, members)) => members.push((index, list)),
                    None => levels.push((image.size, vec![(index, list)])),
                }
            }
            Ok(_) => warn!("{}: no frames", image.lead().name()),
            Err(error) => {
                warn!("{}: {error}", image.lead().name());
                first_error.get_or_insert(error);
            }
        }
    }
    if levels.is_empty() {
        return Err(first_error.unwrap_or_else(|| {
            Error::InvalidFormat("the series has no pyramid images (Image Type VOLUME)".into())
        }));
    }
    // Largest first; a level must not be taller than the one before it.
    levels.sort_by_key(|level| std::cmp::Reverse(level.0));
    let mut kept: Vec<LevelImages> = Vec::new();
    for level in levels {
        if let Some((previous, _)) = kept.last()
            && (level.0.1 > previous.1 || level.0.0 > previous.0)
        {
            warn!(
                "A level of {} × {} pixels does not fit the pyramid and is left out",
                level.0.0, level.0.1
            );
            continue;
        }
        kept.push(level);
    }
    let mut levels = kept;
    merge_planes(&mut levels);

    // The optical path shown: the first of the Optical Path Sequence of
    // the level-0 image that it has frames for, else the first path any
    // level-0 frame has.
    let level0 = &levels[0].1;
    let first_image = level0[0].0;
    let first_paths: Vec<&str> = level0[0].1.iter().map(|p| p.path.as_str()).collect();
    let chosen = images[first_image]
        .lead()
        .optical_paths()
        .into_iter()
        .find(|identifier| first_paths.contains(&identifier.as_str()))
        .unwrap_or_else(|| first_paths.first().copied().unwrap_or_default().to_string());
    let mut all_paths: HashSet<&str> = HashSet::new();
    for (_, members) in &levels {
        for (_, list) in members {
            all_paths.extend(list.iter().map(|placement| placement.path.as_str()));
        }
    }
    let paths = all_paths.len().max(1);

    // Build the levels.
    let mut out_levels: Vec<LevelData> = Vec::new();
    let mut plane_lists: Vec<Vec<PlaneKey>> = Vec::new();
    for (size, members) in levels {
        // This level's frames of the chosen path, or (when it has none)
        // of its first path.
        let level_path = if members
            .iter()
            .any(|(_, list)| list.iter().any(|p| p.path == chosen))
        {
            chosen.clone()
        } else {
            let first = members[0]
                .1
                .first()
                .map(|p| p.path.clone())
                .unwrap_or_default();
            warn!(
                "Level {} × {} has no optical path {chosen:?}; {first:?} is shown",
                size.0, size.1
            );
            first
        };
        let mut by_plane: BTreeMap<PlaneKey, Vec<Layer>> = BTreeMap::new();
        let mut tile = None;
        for (image_index, list) in members {
            let image = &images[image_index];
            let spans: Arc<[Span]> = image
                .parts
                .iter()
                .filter_map(|part| {
                    Some(Span {
                        first: part.first,
                        part: part_of(part.instance, part.format, instances)?,
                    })
                })
                .collect::<Vec<_>>()
                .into();
            for placement in list {
                if placement.path != level_path {
                    continue;
                }
                tile.get_or_insert(image.tile());
                by_plane.entry(placement.plane).or_default().push(Layer {
                    tile: image.tile(),
                    spans: Arc::clone(&spans),
                    grid: placement.grid,
                });
            }
        }
        let Some(tile) = tile else {
            continue;
        };
        let planes: Vec<PlaneKey> = by_plane.keys().copied().collect();
        let layers: Vec<Vec<Layer>> = by_plane.into_values().collect();
        plane_lists.push(planes.clone());
        out_levels.push(LevelData {
            width: size.0,
            height: size.1,
            tile,
            planes,
            layers,
            shown: Vec::new(),
        });
    }
    if out_levels.is_empty() {
        return Err(Error::InvalidFormat(
            "the series has no frames of its optical path".into(),
        ));
    }

    // The series' planes: those of the level with the most.
    let planes: Vec<PlaneKey> = plane_lists
        .iter()
        .enumerate()
        .max_by(|(i, a), (j, b)| a.len().cmp(&b.len()).then(j.cmp(i)))
        .map(|(_, planes)| planes.clone())
        .unwrap_or_default();
    for level in &mut out_levels {
        level.shown = planes
            .iter()
            .map(|plane| nearest_plane(&level.planes, *plane))
            .collect();
    }
    let initial_plane = planes
        .iter()
        .position(|plane| *plane == PlaneKey::At(0))
        .unwrap_or(planes.len() / 2);

    // Associated images: the first frame's grid.
    let mut associated = Vec::new();
    for (name, (index, instance)) in named {
        match associated_image(name, index, instance, instances, &mut part_of) {
            Ok(image) => associated.push(image),
            Err(error) => warn!("{}: {error}", instance.name()),
        }
    }

    // The instance whose attributes describe the slide.
    let initial_key = planes.get(initial_plane).copied();
    let primary = out_levels[0]
        .planes
        .iter()
        .position(|plane| Some(*plane) == initial_key)
        .or(Some(out_levels[0].shown[initial_plane] as usize))
        .and_then(|plane| out_levels[0].layers.get(plane))
        .and_then(|layers| layers.first())
        .and_then(|layer| layer.spans.first())
        .and_then(|span| {
            instances
                .iter()
                .position(|instance| Arc::ptr_eq(&instance.file, &span.part.file))
        })
        .unwrap_or(0);

    Ok(Series {
        levels: out_levels,
        planes,
        initial_plane: initial_plane as u32,
        associated,
        path: chosen,
        paths,
        primary,
    })
}

/// The plane of `planes` shown for the series plane `plane`: the same, the
/// nearest Z offset, or the one at Z offset 0 (the middle one without it).
fn nearest_plane(planes: &[PlaneKey], plane: PlaneKey) -> u32 {
    let default = planes
        .iter()
        .position(|candidate| *candidate == PlaneKey::At(0))
        .unwrap_or(planes.len() / 2);
    let index = planes
        .iter()
        .position(|candidate| *candidate == plane)
        .or_else(|| {
            let PlaneKey::At(z) = plane else {
                return None;
            };
            planes
                .iter()
                .enumerate()
                .filter_map(|(index, candidate)| match candidate {
                    PlaneKey::At(other) => Some((index, (i64::from(*other) - i64::from(z)).abs())),
                    PlaneKey::Unknown(_) => None,
                })
                .min_by_key(|(_, distance)| *distance)
                .map(|(index, _)| index)
        })
        .unwrap_or(default);
    index as u32
}

/// The image of `instance` as an associated image `name`: the frames of its
/// first optical path and focal plane, as `TILED_FULL` has them.
fn associated_image(
    name: &'static str,
    index: usize,
    instance: &Instance,
    instances: &[Instance],
    part_of: &mut PartOf<'_>,
) -> Result<AssociatedData> {
    let format = pixel_format(instance)?;
    let (width, height) = instance
        .matrix()
        .ok_or_else(|| Error::InvalidFormat("no image size".into()))?;
    if width.saturating_mul(height) > crate::wsi::MAX_ASSOCIATED_IMAGE_PIXELS {
        return Err(Error::Unsupported(format!(
            "an associated image of {width} × {height} pixels"
        )));
    }
    let part = part_of(index, format, instances)
        .ok_or_else(|| Error::InvalidFormat("no pixel data".into()))?;
    let across = width.div_ceil(u64::from(format.tile.0));
    let down = height.div_ceil(u64::from(format.tile.1));
    if across.saturating_mul(down) > format.frames {
        return Err(Error::InvalidFormat(format!(
            "an image of {width} × {height} pixels in {} frames of {} × {}",
            format.frames, format.tile.0, format.tile.1
        )));
    }
    Ok(AssociatedData {
        name,
        width,
        height,
        layer: Layer {
            tile: format.tile,
            spans: vec![Span { first: 0, part }].into(),
            grid: Grid::Full {
                across,
                down,
                base: 0,
            },
        },
        icc_profile: instance.icc_profile(None),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_offsets_round_to_nanometres() {
        assert_eq!(nanometres(1.5), Some(1500));
        assert_eq!(nanometres(1.500_000_1), Some(1500));
        assert_eq!(nanometres(-0.5), Some(-500));
        assert_eq!(nanometres(0.0), Some(0));
        assert_eq!(nanometres(f64::NAN), None);
        assert_eq!(nanometres(1e12), None);
        assert_eq!(PlaneKey::At(-500).micrometres(), Some(-0.5));
    }

    /// Frames at (x, y, z nm) in order.
    fn placed(frames: &[(i32, i32, i32)]) -> Vec<PlacedFrame> {
        frames
            .iter()
            .enumerate()
            .map(|(index, &(x, y, z))| PlacedFrame {
                z,
                entry: SparseEntry {
                    cell: 0,
                    frame: index as u64,
                    x,
                    y,
                },
            })
            .collect()
    }

    #[test]
    fn stacks_are_told_apart_from_heights_of_places() {
        use PlaneKey::{At, Unknown};
        // Three planes at four places, written tile by tile, then plane by
        // plane; one place lacks a plane.
        let stack = placed(&[
            (0, 0, 0),
            (0, 0, 1000),
            (0, 0, 2000),
            (256, 0, 0),
            (256, 0, 1000),
            (256, 0, 2003), // rounding: the same plane as 2000
            (0, 256, 0),
            (0, 256, 2000),
        ]);
        assert_eq!(
            plane_keys(&stack),
            [
                At(0),
                At(1000),
                At(2000),
                At(0),
                At(1000),
                At(2000),
                At(0),
                At(2000)
            ]
        );
        // One frame per place at heights of their own: a focus map, not
        // planes.
        let map = placed(&[(0, 0, 120), (256, 0, 480), (0, 256, 2050), (256, 256, 9)]);
        assert_eq!(plane_keys(&map), [Unknown(0); 4]);
        // All at one height: that is the plane's offset.
        let flat = placed(&[(0, 0, 1500), (256, 0, 1500), (0, 256, 1501)]);
        assert_eq!(plane_keys(&flat), [At(1500); 3]);
        assert_eq!(
            plane_keys(&placed(&[(0, 0, UNKNOWN), (256, 0, UNKNOWN)])),
            [Unknown(0); 2]
        );
        // A stack of three at each of forty places whose heights differ:
        // planes are numbered from the lowest of each place.
        let mut frames = Vec::new();
        for place in 0..40 {
            for k in [2, 0, 1] {
                frames.push((place * 256, 0, place * 137 + k * 1000));
            }
        }
        let keys = plane_keys(&placed(&frames));
        for (index, key) in keys.iter().enumerate() {
            let rank = [2, 0, 1][index % 3];
            assert_eq!(*key, Unknown(rank), "frame {index}");
        }
        // Planes 1.5 µm apart at heights that run into one another across
        // the places: still planes of the places.
        let mut frames = Vec::new();
        for place in 0..64 {
            for k in 0..3 {
                frames.push((place * 256, 0, k * 1500 + place * 2));
            }
        }
        for (index, key) in plane_keys(&placed(&frames)).iter().enumerate() {
            assert_eq!(*key, Unknown((index % 3) as u32), "frame {index}");
        }
        // Planes written with noise within the tolerance are planes.
        let mut frames = Vec::new();
        for place in 0..64 {
            for k in 0..3 {
                frames.push((place * 256, 0, k * 1500 + place % 4));
            }
        }
        for (index, key) in plane_keys(&placed(&frames)).iter().enumerate() {
            assert_eq!(*key, At((index % 3) as i32 * 1500), "frame {index}");
        }
        // Copies of a frame at a place are not planes.
        let copies = placed(&[(0, 0, 0), (0, 0, 0), (0, 0, 0)]);
        assert_eq!(plane_keys(&copies), [At(0); 3]);
        assert!(plane_keys(&[]).is_empty());
    }

    #[test]
    fn stacks_are_found_by_place_when_claiming() {
        let place = |x, y, z, path| FramePlace { x, y, z, path };
        // A focus map: places at heights of their own.
        let mut offsets = ZOffsets::default();
        for (i, z) in [100, 250, 400].into_iter().enumerate() {
            assert!(!offsets.add(place(i as i32 * 256, 0, z, 0)));
        }
        assert_eq!(offsets.single(), None);
        // A frame of a place at another Z offset: a stack.
        assert!(offsets.add(place(0, 0, 999, 0)));
        // In other optical paths, the place's Z offsets say nothing.
        let mut offsets = ZOffsets::default();
        assert!(!offsets.add(place(0, 0, 100, 0)));
        assert!(!offsets.add(place(0, 0, 900, 1)));
        assert!(!offsets.add(place(0, 0, UNKNOWN, 0)));
        assert!(!offsets.add(place(0, 0, 100, 0)));
        assert_eq!(offsets.single(), None);
        let mut offsets = ZOffsets::default();
        assert!(!offsets.add(place(0, 0, UNKNOWN, 0)));
        assert_eq!(offsets.first, None);
        assert!(!offsets.add(place(0, 0, 300, 0)));
        assert_eq!(offsets.single(), Some(300));
    }

    #[test]
    fn planes_shown_are_the_nearest() {
        let planes = [PlaneKey::At(-2000), PlaneKey::At(0), PlaneKey::At(2000)];
        assert_eq!(nearest_plane(&planes, PlaneKey::At(1500)), 2);
        assert_eq!(nearest_plane(&planes, PlaneKey::At(-100)), 1);
        assert_eq!(nearest_plane(&planes, PlaneKey::Unknown(1)), 1);
        assert_eq!(nearest_plane(&[PlaneKey::Unknown(0)], PlaneKey::At(5)), 0);
    }

    #[test]
    fn cells_cover_frames_that_hang_over_the_edges() {
        let tile = (256, 256);
        // A grid 4 cells wide.
        let stride = 5;
        assert_eq!(cell(0, 0, tile, stride), Some(6));
        assert_eq!(cell(-1, -1, tile, stride), Some(0));
        assert_eq!(cell(256, 0, tile, stride), Some(7));
        assert_eq!(cell(1023, 511, tile, stride), Some(3 + 1 + 10));
        assert_eq!(cell(1024, 0, tile, stride), None, "right of the level");
        assert_eq!(cell(i64::from(i32::MIN), 0, tile, stride), None);
    }
}
