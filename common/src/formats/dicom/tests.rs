//! Tests of the DICOM reader with small series built in the tests.

use super::part10::{Tag, tag, tags};
use super::*;
use crate::wsi::source::Region;
use crate::{AlphaMode, WsiFile};
use std::collections::BTreeMap;
use std::path::PathBuf;

const WSI: &str = "1.2.840.10008.5.1.4.1.1.77.1.6";
const JPEG: &str = "1.2.840.10008.1.2.4.50";
const EXPLICIT: &str = "1.2.840.10008.1.2.1";
const IMPLICIT: &str = "1.2.840.10008.1.2";
const JPEG2000_LOSSLESS: &str = "1.2.840.10008.1.2.4.90";
const JPEG2000: &str = "1.2.840.10008.1.2.4.91";
const JPEG_LS: &str = "1.2.840.10008.1.2.4.80";

// ---------------------------------------------------------------------------
// A small Part 10 writer.
// ---------------------------------------------------------------------------

/// The value of an element to write.
#[derive(Clone)]
enum Content {
    Bytes(Vec<u8>),
    Items(Vec<Data>),
}

/// A data set to write.
#[derive(Clone, Default)]
struct Data {
    elements: BTreeMap<Tag, ([u8; 2], Content)>,
    /// Write sequences and items with undefined lengths.
    undefined: bool,
}

impl Data {
    fn bytes(&mut self, tag: Tag, vr: &[u8; 2], bytes: Vec<u8>) -> &mut Self {
        let mut bytes = bytes;
        if bytes.len() % 2 == 1 {
            let binary = matches!(vr, b"UI" | b"OB" | b"OW" | b"OV" | b"UN");
            bytes.push(if binary { 0 } else { b' ' });
        }
        self.elements.insert(tag, (*vr, Content::Bytes(bytes)));
        self
    }

    fn text(&mut self, tag: Tag, vr: &[u8; 2], text: &str) -> &mut Self {
        self.bytes(tag, vr, text.as_bytes().to_vec())
    }

    fn us(&mut self, tag: Tag, values: &[u16]) -> &mut Self {
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.bytes(tag, b"US", bytes)
    }

    fn ul(&mut self, tag: Tag, value: u32) -> &mut Self {
        self.bytes(tag, b"UL", value.to_le_bytes().to_vec())
    }

    fn sl(&mut self, tag: Tag, value: i32) -> &mut Self {
        self.bytes(tag, b"SL", value.to_le_bytes().to_vec())
    }

    fn items(&mut self, tag: Tag, items: Vec<Data>) -> &mut Self {
        self.elements.insert(tag, (*b"SQ", Content::Items(items)));
        self
    }

    fn encode(&self, explicit: bool) -> Vec<u8> {
        let mut out = Vec::new();
        for (tag, (vr, content)) in &self.elements {
            match content {
                Content::Bytes(bytes) => element(&mut out, *tag, *vr, explicit, bytes),
                Content::Items(items) => {
                    let mut body = Vec::new();
                    for item in items {
                        let data = item.encode(explicit);
                        body.extend_from_slice(&[0xFE, 0xFF, 0x00, 0xE0]);
                        if self.undefined {
                            body.extend_from_slice(&u32::MAX.to_le_bytes());
                            body.extend_from_slice(&data);
                            body.extend_from_slice(&[0xFE, 0xFF, 0x0D, 0xE0, 0, 0, 0, 0]);
                        } else {
                            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
                            body.extend_from_slice(&data);
                        }
                    }
                    if self.undefined {
                        header(&mut out, *tag, *vr, explicit, u32::MAX);
                        out.extend_from_slice(&body);
                        out.extend_from_slice(&[0xFE, 0xFF, 0xDD, 0xE0, 0, 0, 0, 0]);
                    } else {
                        element(&mut out, *tag, *vr, explicit, &body);
                    }
                }
            }
        }
        out
    }
}

fn header(out: &mut Vec<u8>, tag: Tag, vr: [u8; 2], explicit: bool, len: u32) {
    out.extend_from_slice(&((tag >> 16) as u16).to_le_bytes());
    out.extend_from_slice(&((tag & 0xFFFF) as u16).to_le_bytes());
    if explicit {
        out.extend_from_slice(&vr);
        if matches!(
            &vr,
            b"OB" | b"OD" | b"OF" | b"OL" | b"OV" | b"OW" | b"SQ" | b"UC" | b"UN" | b"UR" | b"UT"
        ) {
            out.extend_from_slice(&[0, 0]);
            out.extend_from_slice(&len.to_le_bytes());
        } else {
            out.extend_from_slice(&(len as u16).to_le_bytes());
        }
    } else {
        out.extend_from_slice(&len.to_le_bytes());
    }
}

fn element(out: &mut Vec<u8>, tag: Tag, vr: [u8; 2], explicit: bool, value: &[u8]) {
    header(out, tag, vr, explicit, value.len() as u32);
    out.extend_from_slice(value);
}

/// How the pixel data of a file to write is encoded.
#[derive(Clone)]
enum Pixels {
    Native(Vec<u8>),
    /// Frames in fragments of at most this size (0: one fragment).
    Encapsulated {
        frames: Vec<Vec<u8>>,
        table: Table,
        fragment: usize,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Table {
    /// An empty Basic Offset Table.
    None,
    Basic,
    Extended,
}

fn jpeg_frames(frames: Vec<Vec<u8>>) -> Pixels {
    Pixels::Encapsulated {
        frames,
        table: Table::Basic,
        fragment: 0,
    }
}

/// Writes a Part 10 file: the file meta information, `data`, then the
/// pixels.
fn write_dicom(path: &Path, syntax: &str, sop_class: &str, data: &Data, pixels: &Pixels) {
    let sop = data
        .elements
        .get(&tags::SOP_INSTANCE_UID)
        .map(|(_, content)| match content {
            Content::Bytes(bytes) => String::from_utf8_lossy(bytes)
                .trim_end_matches([' ', '\0'])
                .to_string(),
            Content::Items(_) => String::new(),
        })
        .unwrap_or_default();
    let mut meta = Data::default();
    meta.bytes(tag(0x0002, 0x0001), b"OB", vec![0, 1]);
    meta.text(tag(0x0002, 0x0002), b"UI", sop_class);
    meta.text(tag(0x0002, 0x0003), b"UI", &sop);
    meta.text(tag(0x0002, 0x0010), b"UI", syntax);
    meta.text(tag(0x0002, 0x0012), b"UI", "1.2.826.0.1.3680043.10.99.1");
    let meta = meta.encode(true);
    let mut out = vec![0u8; 128];
    out.extend_from_slice(b"DICM");
    element(
        &mut out,
        tag(0x0002, 0x0000),
        *b"UL",
        true,
        &(meta.len() as u32).to_le_bytes(),
    );
    out.extend_from_slice(&meta);
    let explicit = syntax != IMPLICIT;

    let mut data = data.clone();
    if let Pixels::Encapsulated {
        frames,
        table: Table::Extended,
        ..
    } = pixels
    {
        let mut offset = 0u64;
        let offsets: Vec<u64> = frames
            .iter()
            .map(|frame| {
                let here = offset;
                offset += 8 + (frame.len() + frame.len() % 2) as u64;
                here
            })
            .collect();
        data.bytes(
            tags::EXTENDED_OFFSET_TABLE,
            b"OV",
            offsets.iter().flat_map(|o| o.to_le_bytes()).collect(),
        );
    }
    out.extend_from_slice(&data.encode(explicit));

    match pixels {
        Pixels::Native(bytes) => {
            let mut bytes = bytes.clone();
            if bytes.len() % 2 == 1 {
                bytes.push(0);
            }
            header(
                &mut out,
                tags::PIXEL_DATA,
                *b"OW",
                explicit,
                bytes.len() as u32,
            );
            out.extend_from_slice(&bytes);
        }
        Pixels::Encapsulated {
            frames,
            table,
            fragment,
        } => {
            // Each frame: one or more fragments (even sizes).
            let split = |frame: &[u8]| -> Vec<Vec<u8>> {
                let mut frame = frame.to_vec();
                if frame.len() % 2 == 1 {
                    frame.push(0);
                }
                let size = if *fragment == 0 {
                    frame.len()
                } else {
                    *fragment
                };
                frame.chunks(size.max(2)).map(<[u8]>::to_vec).collect()
            };
            let pieces: Vec<Vec<Vec<u8>>> = frames.iter().map(|frame| split(frame)).collect();
            let mut offsets: Vec<u32> = Vec::new();
            let mut position = 0u32;
            for frame in &pieces {
                offsets.push(position);
                position += frame.iter().map(|f| 8 + f.len() as u32).sum::<u32>();
            }
            let bot: Vec<u8> = if *table == Table::Basic {
                offsets.iter().flat_map(|o| o.to_le_bytes()).collect()
            } else {
                Vec::new()
            };
            header(&mut out, tags::PIXEL_DATA, *b"OB", explicit, u32::MAX);
            let mut item = |bytes: &[u8]| {
                out.extend_from_slice(&[0xFE, 0xFF, 0x00, 0xE0]);
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(bytes);
            };
            item(&bot);
            for frame in &pieces {
                for fragment in frame {
                    item(fragment);
                }
            }
            out.extend_from_slice(&[0xFE, 0xFF, 0xDD, 0xE0, 0, 0, 0, 0]);
        }
    }
    std::fs::write(path, out).unwrap();
}

// ---------------------------------------------------------------------------
// A series to write.
// ---------------------------------------------------------------------------

/// Where a frame of a sparse image lies: column and row (pixels), Z offset
/// in micrometres, optical path.
#[derive(Clone)]
struct Frame {
    column: i64,
    row: i64,
    z: Option<f64>,
    path: Option<&'static str>,
}

/// An instance of a series, with its pixels.
#[derive(Clone)]
struct Instance {
    number: u32,
    syntax: &'static str,
    flavor: &'static str,
    size: (u32, u32),
    tile: (u16, u16),
    photometric: &'static str,
    samples: u16,
    frames: u32,
    planes: u32,
    optical_paths: Vec<&'static str>,
    full: bool,
    /// Z offset in the shared functional groups (µm).
    shared_z: Option<f64>,
    /// Spacing Between Slices (mm).
    spacing: Option<f64>,
    pixel_spacing: f64,
    per_frame: Vec<Frame>,
    concatenation: Option<(String, u16, u16, u32)>,
    pixels: Pixels,
    /// Extra elements.
    extra: Data,
    undefined: bool,
}

const SERIES_UID: &str = "1.2.826.0.1.3680043.10.77.1";
const STUDY_UID: &str = "1.2.826.0.1.3680043.10.77.2";

impl Instance {
    /// A VOLUME image of `size` with `tile` tiles, uncompressed RGB.
    fn volume(number: u32, size: (u32, u32), tile: (u16, u16)) -> Self {
        Self {
            number,
            syntax: EXPLICIT,
            flavor: "VOLUME",
            size,
            tile,
            photometric: "RGB",
            samples: 3,
            frames: 1,
            planes: 1,
            optical_paths: vec!["1"],
            full: true,
            shared_z: None,
            spacing: None,
            pixel_spacing: 0.0005,
            per_frame: Vec::new(),
            concatenation: None,
            pixels: Pixels::Native(Vec::new()),
            extra: Data::default(),
            undefined: false,
        }
    }

    fn sop_uid(&self) -> String {
        format!("1.2.826.0.1.3680043.10.77.100.{}", self.number)
    }

    fn data(&self) -> Data {
        let mut d = Data {
            undefined: self.undefined,
            ..Data::default()
        };
        d.text(tag(0x0008, 0x0005), b"CS", "ISO_IR 192");
        d.text(
            tags::IMAGE_TYPE,
            b"CS",
            &format!("ORIGINAL\\PRIMARY\\{}\\NONE", self.flavor),
        );
        d.text(tags::SOP_CLASS_UID, b"UI", WSI);
        d.text(tags::SOP_INSTANCE_UID, b"UI", &self.sop_uid());
        d.text(tag(0x0008, 0x0020), b"DA", "20240305");
        d.text(tag(0x0008, 0x002A), b"DT", "20240305101500.000");
        d.text(tag(0x0008, 0x0060), b"CS", "SM");
        d.text(tag(0x0008, 0x0070), b"LO", "Test Scanners");
        d.text(tag(0x0010, 0x0010), b"PN", "Müller^Greta");
        d.text(tag(0x0010, 0x0020), b"LO", "P-0001");
        d.text(tag(0x0020, 0x000D), b"UI", STUDY_UID);
        d.text(tags::SERIES_INSTANCE_UID, b"UI", SERIES_UID);
        d.text(tags::INSTANCE_NUMBER, b"IS", &self.number.to_string());
        d.text(tag(0x0020, 0x0052), b"UI", "1.2.826.0.1.3680043.10.77.3");
        if let Some((uid, number, total, offset)) = &self.concatenation {
            d.text(tags::CONCATENATION_UID, b"UI", uid);
            d.us(tags::IN_CONCATENATION_NUMBER, &[*number]);
            d.us(tag(0x0020, 0x9163), &[*total]);
            d.ul(tags::CONCATENATION_FRAME_OFFSET_NUMBER, *offset);
        }
        if self.full {
            d.text(tags::DIMENSION_ORGANIZATION_TYPE, b"CS", "TILED_FULL");
        } else {
            d.text(tags::DIMENSION_ORGANIZATION_TYPE, b"CS", "TILED_SPARSE");
        }
        d.us(tags::SAMPLES_PER_PIXEL, &[self.samples]);
        d.text(tags::PHOTOMETRIC_INTERPRETATION, b"CS", self.photometric);
        d.us(tags::PLANAR_CONFIGURATION, &[0]);
        d.text(tags::NUMBER_OF_FRAMES, b"IS", &self.frames.to_string());
        d.us(tags::ROWS, &[self.tile.1]);
        d.us(tags::COLUMNS, &[self.tile.0]);
        d.us(tags::BITS_ALLOCATED, &[8]);
        d.us(tags::BITS_STORED, &[8]);
        d.us(tag(0x0028, 0x0102), &[7]);
        d.us(tags::PIXEL_REPRESENTATION, &[0]);
        d.text(tag(0x0040, 0x0512), b"LO", "S-17");
        d.ul(tags::TOTAL_PIXEL_MATRIX_COLUMNS, self.size.0);
        d.ul(tags::TOTAL_PIXEL_MATRIX_ROWS, self.size.1);
        d.ul(tags::TOTAL_PIXEL_MATRIX_FOCAL_PLANES, self.planes);
        d.ul(
            tags::NUMBER_OF_OPTICAL_PATHS,
            self.optical_paths.len() as u32,
        );
        let mut measures = Data::default();
        measures.text(
            tags::PIXEL_SPACING,
            b"DS",
            &format!("{}\\{}", self.pixel_spacing, self.pixel_spacing),
        );
        if let Some(spacing) = self.spacing {
            measures.text(tags::SPACING_BETWEEN_SLICES, b"DS", &spacing.to_string());
        }
        let mut shared = Data::default();
        shared.items(tags::PIXEL_MEASURES_SEQUENCE, vec![measures]);
        if let Some(z) = self.shared_z {
            let mut plane = Data::default();
            plane.text(
                tags::Z_OFFSET_IN_SLIDE_COORDINATE_SYSTEM,
                b"DS",
                &z.to_string(),
            );
            shared.items(tags::PLANE_POSITION_SLIDE_SEQUENCE, vec![plane]);
        }
        if self.undefined {
            shared.undefined = true;
        }
        d.items(tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE, vec![shared]);
        let paths = self
            .optical_paths
            .iter()
            .map(|identifier| {
                let mut path = Data::default();
                path.text(tags::OPTICAL_PATH_IDENTIFIER, b"SH", identifier);
                path.text(tags::OBJECTIVE_LENS_POWER, b"DS", "40");
                path.bytes(
                    tags::ICC_PROFILE,
                    b"OB",
                    format!("icc profile {identifier}!").into_bytes(),
                );
                path
            })
            .collect();
        d.items(tags::OPTICAL_PATH_SEQUENCE, paths);
        if !self.per_frame.is_empty() {
            let groups = self
                .per_frame
                .iter()
                .map(|frame| {
                    let mut item = Data {
                        undefined: self.undefined,
                        ..Data::default()
                    };
                    let mut position = Data::default();
                    position.sl(
                        tags::COLUMN_POSITION_IN_TOTAL_IMAGE_PIXEL_MATRIX,
                        frame.column as i32 + 1,
                    );
                    position.sl(
                        tags::ROW_POSITION_IN_TOTAL_IMAGE_PIXEL_MATRIX,
                        frame.row as i32 + 1,
                    );
                    if let Some(z) = frame.z {
                        position.text(
                            tags::Z_OFFSET_IN_SLIDE_COORDINATE_SYSTEM,
                            b"DS",
                            &z.to_string(),
                        );
                    }
                    item.items(tags::PLANE_POSITION_SLIDE_SEQUENCE, vec![position]);
                    if let Some(path) = frame.path {
                        let mut identification = Data::default();
                        identification.text(tags::OPTICAL_PATH_IDENTIFIER, b"SH", path);
                        item.items(
                            tags::OPTICAL_PATH_IDENTIFICATION_SEQUENCE,
                            vec![identification],
                        );
                    }
                    item
                })
                .collect();
            d.items(tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE, groups);
        }
        for (tag, value) in &self.extra.elements {
            d.elements.insert(*tag, value.clone());
        }
        d
    }

    fn write(&self, dir: &Path) -> PathBuf {
        let path = dir.join(format!("i{:03}.dcm", self.number));
        write_dicom(&path, self.syntax, WSI, &self.data(), &self.pixels);
        path
    }
}

/// The colour of tile (column, row) of a plane and path.
fn colour(column: u32, row: u32, plane: u32, path: u32) -> [u8; 3] {
    [
        (40 + 60 * plane) as u8,
        (20 + 30 * column) as u8,
        (30 + 40 * row + 5 * path) as u8,
    ]
}

/// A tile of one colour.
fn tile_rgb(tile: (u16, u16), rgb: [u8; 3]) -> Vec<u8> {
    (0..u32::from(tile.0) * u32::from(tile.1))
        .flat_map(|_| rgb)
        .collect()
}

/// A JPEG of `rgb`.
fn jpeg(tile: (u16, u16), rgb: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 95)
        .encode(
            rgb,
            tile.0.into(),
            tile.1.into(),
            image::ExtendedColorType::Rgb8,
        )
        .unwrap();
    out
}

/// The frames of a `TILED_FULL` image: columns, rows, planes, paths.
fn full_frames(
    size: (u32, u32),
    tile: (u16, u16),
    planes: u32,
    paths: u32,
    mut frame: impl FnMut(u32, u32, u32, u32) -> Vec<u8>,
) -> Vec<Vec<u8>> {
    let across = size.0.div_ceil(u32::from(tile.0));
    let down = size.1.div_ceil(u32::from(tile.1));
    let mut out = Vec::new();
    for path in 0..paths {
        for plane in 0..planes {
            for row in 0..down {
                for column in 0..across {
                    out.push(frame(column, row, plane, path));
                }
            }
        }
    }
    out
}

/// The pixel at (x, y) of level `level` (level-0 coordinates), straight.
fn pixel(wsi: &WsiFile, level: u32, x: i64, y: i64) -> [u8; 4] {
    let pixels = wsi
        .read_region_with(x, y, level, 1, 1, AlphaMode::Straight)
        .unwrap();
    [pixels[0], pixels[1], pixels[2], pixels[3]]
}

fn close(a: [u8; 4], b: [u8; 3]) -> bool {
    a[3] == 255 && (0..3).all(|c| a[c].abs_diff(b[c]) <= 6)
}

/// The DICOM files of `dir`, largest first.
fn dicom_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<(u64, PathBuf)> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "dcm"))
        .map(|path| (std::fs::metadata(&path).unwrap().len(), path))
        .collect();
    files.sort_by_key(|(len, path)| (std::cmp::Reverse(*len), path.clone()));
    files.into_iter().map(|(_, path)| path).collect()
}

/// Mean and maximum absolute difference of the colour of two RGBA images.
fn difference(a: &[u8], b: &[u8]) -> (f64, u8) {
    assert_eq!(a.len(), b.len());
    let mut sum = 0u64;
    let mut max = 0u8;
    let mut samples = 0u64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for c in 0..3 {
            let d = pa[c].abs_diff(pb[c]);
            sum += u64::from(d);
            max = max.max(d);
            samples += 1;
        }
    }
    (sum as f64 / samples as f64, max)
}

/// Saves straight RGBA pixels as a PNG in the scratchpad.
fn save(name: &str, width: u32, height: u32, rgba: &[u8]) {
    let Some(dir) = std::env::var_os("EOV_TEST_OUT") else {
        return;
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    image::RgbaImage::from_raw(width, height, rgba.to_vec())
        .unwrap()
        .save(dir.join(name))
        .unwrap();
}

/// Compares this reader with OpenSlide on a single-plane series, which
/// both read: `EOV_DICOM_SAMPLES` names a folder with its files.
#[test]
#[ignore = "needs the 3DHISTECH-1 sample in EOV_DICOM_SAMPLES"]
fn matches_openslide_on_a_sample() {
    let Some(dir) = std::env::var_os("EOV_DICOM_SAMPLES") else {
        eprintln!("EOV_DICOM_SAMPLES is not set");
        return;
    };
    let path = dicom_files(Path::new(&dir))
        .into_iter()
        .find(|path| claim(path) != Claim::No)
        .expect("a whole-slide image");
    let started = std::time::Instant::now();
    assert_eq!(claim(&path), Claim::Fallback);
    eprintln!("claim: {:?}", started.elapsed());
    let started = std::time::Instant::now();
    let ours = open(&path).unwrap();
    eprintln!("open: {:?}", started.elapsed());
    let theirs = WsiFile::open(&path).unwrap();
    assert_eq!(
        theirs.properties().vendor.as_deref(),
        Some("dicom"),
        "OpenSlide reads it"
    );
    let ours_levels: Vec<(u64, u64, f64)> = ours
        .properties
        .levels
        .iter()
        .map(|level| (level.width, level.height, level.downsample))
        .collect();
    let their_levels: Vec<(u64, u64, f64)> = theirs
        .properties()
        .levels
        .iter()
        .filter(|level| !level.synthetic)
        .map(|level| (level.width, level.height, level.downsample))
        .collect();
    assert_eq!(ours_levels, their_levels);
    let close = |a: Option<f64>, b: Option<f64>| match (a, b) {
        (Some(a), Some(b)) => (a - b).abs() < 1e-9,
        (None, None) => true,
        _ => false,
    };
    assert!(close(ours.properties.mpp_x, theirs.properties().mpp_x));
    assert!(close(ours.properties.mpp_y, theirs.properties().mpp_y));
    assert!(close(
        ours.properties.objective_power,
        theirs.properties().objective_power
    ));
    assert_eq!(ours.properties.scan_date, theirs.properties().scan_date);
    let ours_associated: Vec<(String, u64, u64)> = ours
        .associated_images
        .iter()
        .map(|image| (image.name.clone(), image.width, image.height))
        .collect();
    let mut their_associated: Vec<(String, u64, u64)> = theirs
        .associated_images()
        .iter()
        .map(|image| (image.name.clone(), image.width, image.height))
        .collect();
    their_associated.sort();
    assert_eq!(ours_associated, their_associated);

    // Properties: every dicom.* key OpenSlide publishes, with the same value
    // (floats may be written with other precision).
    let mut missing = Vec::new();
    let mut different = Vec::new();
    for (key, value) in theirs.property_map() {
        if !key.starts_with("dicom.") || value.is_empty() {
            continue;
        }
        match ours.property_map.get(key) {
            None => missing.push(key.clone()),
            Some(own) if own != value => {
                let same_number = own
                    .parse::<f64>()
                    .ok()
                    .zip(value.parse::<f64>().ok())
                    .is_some_and(|(a, b)| (a - b).abs() <= 1e-6 * a.abs().max(1.0));
                if !same_number {
                    different.push(format!("{key}: {own:?} vs {value:?}"));
                }
            }
            Some(_) => {}
        }
    }
    // Including what OpenSlide derives (levels, pixel size, identity, …).
    let different: Vec<String> = theirs
        .property_map()
        .iter()
        .filter(|(key, value)| {
            key.starts_with("openslide.") && ours.property_map.get(*key) != Some(*value)
        })
        .map(|(key, value)| format!("{key}={value:?} vs {:?}", ours.property_map.get(key)))
        .collect();
    assert!(different.is_empty(), "{different:?}");
    let extra: Vec<&String> = ours
        .property_map
        .keys()
        .filter(|key| key.starts_with("dicom.") && !theirs.property_map().contains_key(*key))
        .collect();
    eprintln!("missing properties: {missing:?}");
    eprintln!("different properties: {different:?}");
    eprintln!("extra properties: {extra:?}");
    assert!(missing.is_empty() && different.is_empty());

    // Regions at several levels.
    let source = &ours.source;
    let mut worst_mean = 0.0f64;
    for (index, (width, height, downsample)) in ours_levels.iter().enumerate() {
        let w = (*width).min(512) as u32;
        let h = (*height).min(512) as u32;
        for (fx, fy) in [(0.5, 0.5), (0.3, 0.25), (0.8, 0.7)] {
            let x = ((*width as f64 * fx) as i64 - i64::from(w) / 2).max(0);
            let y = ((*height as f64 * fy) as i64 - i64::from(h) / 2).max(0);
            let region = Region {
                x: (x as f64 * downsample) as i64,
                y: (y as f64 * downsample) as i64,
                level: index as u32,
                width: w,
                height: h,
            };
            let mut mine = vec![0u8; (w * h * 4) as usize];
            source
                .read_region_into(region, AlphaMode::Composited, &mut mine)
                .unwrap();
            let theirs_pixels = theirs
                .read_region(region.x, region.y, region.level, w, h)
                .unwrap();
            let (mean, max) = difference(&mine, &theirs_pixels);
            worst_mean = worst_mean.max(mean);
            eprintln!("level {index} at ({fx}, {fy}): mean difference {mean:.3}, max {max}");
        }
    }
    assert!(worst_mean < 2.0, "mean difference {worst_mean}");

    // Many threads at once get what one thread gets.
    let regions: Vec<Region> = (0..24)
        .map(|i| Region {
            x: (i % 8) * 4000 + 100,
            y: (i / 8) * 6000 + 300,
            level: (i % 3) as u32,
            width: 700,
            height: 500,
        })
        .collect();
    let expected: Vec<Vec<u8>> = regions
        .iter()
        .map(|region| {
            let mut out = vec![0u8; 700 * 500 * 4];
            source
                .read_region_into(*region, AlphaMode::Composited, &mut out)
                .unwrap();
            out
        })
        .collect();
    let again = open(&path).unwrap();
    std::thread::scope(|scope| {
        for offset in 0..8usize {
            let (regions, expected, again) = (&regions, &expected, &again);
            scope.spawn(move || {
                for i in 0..regions.len() {
                    let i = (i * 5 + offset) % regions.len();
                    let mut out = vec![0u8; 700 * 500 * 4];
                    again
                        .source
                        .read_region_into(regions[i], AlphaMode::Composited, &mut out)
                        .unwrap();
                    assert_eq!(out, expected[i], "region {i}");
                }
            });
        }
    });

    // Render an overview with both readers.
    let last = ours_levels
        .iter()
        .position(|(width, _, _)| *width <= 2000)
        .unwrap_or(ours_levels.len() - 1);
    let (width, height, _) = ours_levels[last];
    let region = Region {
        x: 0,
        y: 0,
        level: last as u32,
        width: width as u32,
        height: height as u32,
    };
    let mut pixels = vec![0u8; (width * height * 4) as usize];
    source
        .read_region_into(region, AlphaMode::Composited, &mut pixels)
        .unwrap();
    save("3dhistech-ours.png", width as u32, height as u32, &pixels);
    let openslide_pixels = theirs
        .read_region(0, 0, last as u32, width as u32, height as u32)
        .unwrap();
    save(
        "3dhistech-openslide.png",
        width as u32,
        height as u32,
        &openslide_pixels,
    );
    assert_eq!(
        source.icc_profile().unwrap(),
        theirs.icc_profile().unwrap(),
        "the ICC profile"
    );
    for image in &ours.associated_images {
        assert_eq!(
            source.associated_image_icc_profile(&image.name).unwrap(),
            theirs.associated_image_icc_profile(&image.name).unwrap(),
            "{}",
            image.name
        );
        let picture = source
            .read_associated_image(&image.name, AlphaMode::Composited)
            .unwrap();
        assert_eq!(
            (picture.width as u64, picture.height as u64),
            (image.width, image.height)
        );
        save(
            &format!("3dhistech-{}.png", image.name),
            picture.width as u32,
            picture.height as u32,
            &picture.pixels,
        );
        let theirs_picture = theirs.read_associated_image(&image.name).unwrap();
        let (mean, max) = difference(&picture.pixels, &theirs_picture.pixels);
        eprintln!(
            "associated {}: mean difference {mean:.3}, max {max}",
            image.name
        );
        assert!(mean < 2.0);
    }
}

// ---------------------------------------------------------------------------
// Series.
// ---------------------------------------------------------------------------

/// Writes `instances` to `dir` and returns their paths.
fn write_all(dir: &Path, instances: &[Instance]) -> Vec<PathBuf> {
    instances
        .iter()
        .map(|instance| instance.write(dir))
        .collect()
}

/// A single-frame image (a label, an overview) of `rgb`, uncompressed.
fn associated(number: u32, flavor: &'static str, size: (u32, u32), rgb: [u8; 3]) -> Instance {
    let tile = (size.0 as u16, size.1 as u16);
    let mut image = Instance::volume(number, size, tile);
    image.flavor = flavor;
    image.pixels = Pixels::Native(tile_rgb(tile, rgb));
    image
}

/// A `TILED_FULL` series with 3 focal planes 1.5 µm apart (z 0 in the
/// middle), a level with one plane, a label and an overview.
fn three_plane_series(undefined: bool) -> Vec<Instance> {
    let tile = (256, 256);
    let size = (600, 500);
    let frames = full_frames(size, tile, 3, 1, |c, r, z, p| {
        jpeg(tile, &tile_rgb(tile, colour(c, r, z, p)))
    });
    let mut level0 = Instance::volume(1, size, tile);
    level0.syntax = JPEG;
    level0.photometric = "YBR_FULL_422";
    level0.planes = 3;
    level0.frames = frames.len() as u32;
    level0.shared_z = Some(-1.5);
    level0.spacing = Some(0.0015);
    level0.pixels = jpeg_frames(frames);
    level0.undefined = undefined;
    let size1 = (300, 250);
    let frames1 = full_frames(size1, tile, 1, 1, |c, r, _, _| {
        jpeg(tile, &tile_rgb(tile, colour(c, r, 1, 0)))
    });
    let mut level1 = Instance::volume(2, size1, tile);
    level1.syntax = JPEG;
    level1.photometric = "YBR_FULL_422";
    level1.frames = frames1.len() as u32;
    level1.pixels = jpeg_frames(frames1);
    level1.undefined = undefined;
    vec![
        level0,
        level1,
        associated(3, "LABEL", (64, 48), [10, 20, 200]),
        associated(4, "OVERVIEW", (80, 60), [250, 120, 5]),
    ]
}

#[test]
fn tiled_full_images_show_each_focal_plane() {
    for undefined in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let paths = write_all(dir.path(), &three_plane_series(undefined));
        // Any file of the series is this reader's.
        assert!(paths.iter().all(|path| claim(path) == Claim::Own));
        let wsi = WsiFile::open(&paths[0]).unwrap();
        assert_eq!(wsi.properties().vendor.as_deref(), Some("dicom"));
        assert_eq!(wsi.real_level_count(), 2);
        assert_eq!(
            wsi.properties()
                .levels
                .iter()
                .filter(|level| !level.synthetic)
                .map(|level| (level.width, level.height, level.tile_width))
                .collect::<Vec<_>>(),
            [(600, 500, Some(256)), (300, 250, Some(256))]
        );
        assert_eq!((wsi.focal_planes(), wsi.focal_plane()), (3, 1));
        for plane in 0..3u32 {
            wsi.set_focal_plane(plane).unwrap();
            for (c, r) in [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)] {
                let (x, y) = (i64::from(c) * 256 + 40, i64::from(r) * 256 + 60);
                let got = pixel(&wsi, 0, x, y);
                assert!(
                    close(got, colour(c, r, plane, 0)),
                    "plane {plane} tile ({c}, {r}): {got:?}"
                );
            }
            // A read over a tile boundary.
            let row = wsi
                .read_region_with(250, 10, 0, 12, 1, AlphaMode::Straight)
                .unwrap();
            assert!(close(
                [row[0], row[1], row[2], row[3]],
                colour(0, 0, plane, 0)
            ));
            assert!(close(
                [row[44], row[45], row[46], row[47]],
                colour(1, 0, plane, 0)
            ));
            // Level 1 has one plane, shown for every focal plane.
            assert!(close(pixel(&wsi, 1, 10, 10), colour(0, 0, 1, 0)));
            // Nothing beyond the image.
            assert_eq!(pixel(&wsi, 0, 700, 10), [0, 0, 0, 0]);
        }
        assert!(wsi.set_focal_plane(3).is_err());

        let property = |key: &str| wsi.property(key).map(str::to_string);
        assert_eq!(property("dicom.focal-planes").as_deref(), Some("3"));
        assert_eq!(
            [0, 1, 2].map(|i| property(&format!("dicom.focal-plane[{i}].z-offset-um")).unwrap()),
            ["-1.5", "0", "1.5"]
        );
        assert_eq!(
            property("dicom.SeriesInstanceUID").as_deref(),
            Some(SERIES_UID)
        );
        assert_eq!(
            property("dicom.PatientName").as_deref(),
            Some("Müller^Greta")
        );
        assert_eq!(property("dicom.ImageType[2]").as_deref(), Some("VOLUME"));
        assert_eq!(
            property(
                "dicom.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing[1]"
            )
            .as_deref(),
            Some("0.0005")
        );
        assert_eq!(
            property("dicom.SharedFunctionalGroupsSequence[0].PlanePositionSlideSequence[0].ZOffsetInSlideCoordinateSystem")
                .as_deref(),
            Some("-1.5")
        );
        assert_eq!(property("dicom.TransferSyntaxUID").as_deref(), Some(JPEG));
        assert!(property("dicom.PerFrameFunctionalGroupsSequence").is_none());
        assert_eq!(wsi.properties().mpp_x, Some(0.5));
        assert_eq!(wsi.properties().mpp_y, Some(0.5));
        assert_eq!(wsi.properties().objective_power, Some(40.0));
        assert_eq!(
            wsi.properties().scan_date.as_deref(),
            Some("20240305101500.000")
        );
        assert_eq!(
            wsi.icc_profile().unwrap().as_deref(),
            Some(&b"icc profile 1!"[..])
        );
        assert_eq!(wsi.properties().comment, None);

        // Associated images, unscaled and exact.
        let images: Vec<(String, u64, u64)> = wsi
            .associated_images()
            .iter()
            .map(|image| (image.name.clone(), image.width, image.height))
            .collect();
        assert_eq!(images, [("label".into(), 64, 48), ("macro".into(), 80, 60)]);
        let label = wsi.read_associated_image("label").unwrap();
        assert_eq!((label.width, label.height), (64, 48));
        assert_eq!(&label.pixels[..4], &[10, 20, 200, 255]);
        let macro_image = wsi.read_associated_image("macro").unwrap();
        assert_eq!(&macro_image.pixels[..4], &[250, 120, 5, 255]);
        assert!(wsi.read_associated_image("thumbnail").is_err());

        // The identity is the series, whichever file was opened.
        let identity = wsi.identity().unwrap();
        assert_eq!(identity.series_uid.as_deref(), Some(SERIES_UID));
        drop(wsi);
        let other = WsiFile::open(&paths[3]).unwrap();
        assert_eq!(other.identity().unwrap().key(), identity.key());
        assert_eq!((other.focal_planes(), other.real_level_count()), (3, 2));
    }
}

#[test]
fn sparse_images_place_frames_by_position_and_z_offset() {
    let dir = tempfile::tempdir().unwrap();
    let tile = (256, 256);
    let mut image = Instance::volume(1, (500, 512), tile);
    image.full = false;
    image.planes = 2;
    image.optical_paths = vec!["1"];
    // Frames of both planes mixed; plane z 2 lacks the tile at (1, 1).
    let layout = [
        (0, 0, 0.0),
        (1, 0, 0.0),
        (0, 1, 0.0),
        (1, 1, 0.0),
        (0, 0, 2.0),
        (1, 0, 2.0),
        (0, 1, 2.0),
    ];
    let mut pixels = Vec::new();
    for (column, row, z) in layout {
        let plane = u32::from(z > 1.0);
        pixels.extend_from_slice(&tile_rgb(tile, colour(column, row, plane, 0)));
        image.per_frame.push(Frame {
            column: i64::from(column) * 256,
            row: i64::from(row) * 256,
            z: Some(z),
            path: None,
        });
    }
    image.frames = layout.len() as u32;
    image.pixels = Pixels::Native(pixels);
    // Frames that are not in the image are ignored; the image's plane z 2
    // frames do not collide with z 0 ones at the same place.
    let path = image.write(dir.path());
    assert_eq!(claim(&path), Claim::Own);
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!((wsi.focal_planes(), wsi.focal_plane()), (2, 0));
    let z: Vec<Option<String>> = (0..2)
        .map(|i| {
            wsi.property(&format!("dicom.focal-plane[{i}].z-offset-um"))
                .map(str::to_string)
        })
        .collect();
    assert_eq!(z, [Some("0".into()), Some("2".into())]);
    for plane in 0..2u32 {
        wsi.set_focal_plane(plane).unwrap();
        for (c, r) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let (x, y) = (i64::from(c) * 256 + 50, i64::from(r) * 256 + 50);
            let got = pixel(&wsi, 0, x, y);
            if plane == 1 && (c, r) == (1, 1) {
                assert_eq!(got, [0, 0, 0, 0], "a missing tile has no data");
            } else {
                let [red, green, blue] = colour(c, r, plane, 0);
                assert_eq!(got, [red, green, blue, 255], "plane {plane} ({c}, {r})");
            }
        }
        // Without data, the background shows when composited.
        let composited = wsi
            .read_region_with(400, 400, 0, 1, 1, AlphaMode::Composited)
            .unwrap();
        if plane == 1 {
            assert_eq!(&composited[..4], &[255, 255, 255, 255]);
        }
    }
}

#[test]
fn unaligned_sparse_frames_land_where_the_file_says() {
    let dir = tempfile::tempdir().unwrap();
    let tile = (256, 256);
    let mut image = Instance::volume(1, (800, 600), tile);
    image.full = false;
    image.planes = 2;
    image.optical_paths = vec!["1"];
    // Frames at odd positions, one hanging over the edge, one outside.
    let layout = [
        (-100i64, -20i64, 0.0, [200u8, 10, 10]),
        (300, 250, 0.0, [10, 200, 10]),
        (700, 100, 0.0, [10, 10, 200]),
        (5000, 5000, 0.0, [1, 1, 1]),
        // The second focal plane of the second frame's place only.
        (300, 250, 1.0, [90, 90, 90]),
    ];
    let mut pixels = Vec::new();
    for (column, row, z, rgb) in layout {
        pixels.extend_from_slice(&tile_rgb(tile, rgb));
        image.per_frame.push(Frame {
            column,
            row,
            z: Some(z),
            path: None,
        });
    }
    image.frames = layout.len() as u32;
    image.pixels = Pixels::Native(pixels);
    let path = image.write(dir.path());
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.focal_planes(), 2);
    wsi.set_focal_plane(0).unwrap();
    for (x, y, expected) in [
        // The frame at (-100, -20) covers x 0..156, y 0..236.
        (0, 0, Some([200, 10, 10])),
        (155, 235, Some([200, 10, 10])),
        (156, 0, None),
        // The frame at (300, 250) covers 300..556 × 250..506.
        (299, 251, None),
        (300, 250, Some([10, 200, 10])),
        (555, 505, Some([10, 200, 10])),
        (556, 505, None),
        // The frame at (700, 100) is cut at the level edge (800).
        (799, 150, Some([10, 10, 200])),
        (700, 99, None),
    ] {
        let got = pixel(&wsi, 0, x, y);
        match expected {
            Some([r, g, b]) => assert_eq!(got, [r, g, b, 255], "({x}, {y})"),
            None => assert_eq!(got, [0, 0, 0, 0], "({x}, {y})"),
        }
    }
    wsi.set_focal_plane(1).unwrap();
    assert_eq!(pixel(&wsi, 0, 400, 300), [90, 90, 90, 255]);
    assert_eq!(pixel(&wsi, 0, 99, 150), [0, 0, 0, 0]);
    assert_eq!(pixel(&wsi, 0, 100, 100), [0, 0, 0, 0]);
    // A region read over several frames and gaps is right too.
    let whole = wsi
        .read_region_with(0, 0, 0, 800, 600, AlphaMode::Straight)
        .unwrap();
    let at = |x: usize, y: usize| {
        let i = (y * 800 + x) * 4;
        [whole[i], whole[i + 1], whole[i + 2], whole[i + 3]]
    };
    assert_eq!(at(400, 300), [90, 90, 90, 255]);
    assert_eq!(at(0, 0), [0, 0, 0, 0]);
}

#[test]
fn images_of_single_focal_planes_are_one_slide() {
    let dir = tempfile::tempdir().unwrap();
    let tile = (128, 128);
    let size = (300, 200);
    let planes: Vec<(u32, f64)> = vec![(2, 1.0), (0, -1.0), (1, 0.0)];
    let mut instances = Vec::new();
    for (index, z) in &planes {
        // One image per focal plane, uncompressed, implicit VR.
        let mut image = Instance::volume(10 + index, size, tile);
        image.syntax = IMPLICIT;
        image.shared_z = Some(*z);
        let frames = full_frames(size, tile, 1, 1, |c, r, _, _| {
            tile_rgb(tile, colour(c, r, *index, 0))
        });
        image.frames = frames.len() as u32;
        image.pixels = Pixels::Native(frames.concat());
        instances.push(image);
    }
    // The second level: one image without Z offset.
    let size1 = (75, 50);
    let mut level1 = Instance::volume(20, size1, tile);
    level1.syntax = IMPLICIT;
    let frames = full_frames(size1, tile, 1, 1, |c, r, _, _| {
        tile_rgb(tile, colour(c, r, 2, 0))
    });
    level1.frames = frames.len() as u32;
    level1.pixels = Pixels::Native(frames.concat());
    instances.push(level1);
    let paths = write_all(dir.path(), &instances);
    for path in &paths {
        assert_eq!(claim(path), Claim::Own);
    }
    let wsi = WsiFile::open(&paths[3]).unwrap();
    assert_eq!(wsi.real_level_count(), 2);
    assert_eq!((wsi.focal_planes(), wsi.focal_plane()), (3, 1));
    for plane in 0..3u32 {
        wsi.set_focal_plane(plane).unwrap();
        // Planes ordered by z: file indices 0, 1, 2.
        let index = [0, 1, 2][plane as usize];
        let [r, g, b] = colour(1, 1, index, 0);
        assert_eq!(pixel(&wsi, 0, 200, 150), [r, g, b, 255], "plane {plane}");
        let [r, g, b] = colour(0, 0, 2, 0);
        assert_eq!(pixel(&wsi, 1, 10, 10), [r, g, b, 255]);
    }
    // The attributes are those of the image at Z 0 (the plane shown first).
    assert_eq!(
        wsi.property("dicom.SOPInstanceUID"),
        Some(instances[2].sop_uid().as_str())
    );
    assert_eq!(wsi.property("dicom.focal-plane[0].z-offset-um"), Some("-1"));
    assert_eq!(wsi.property("dicom.TransferSyntaxUID"), Some(IMPLICIT));
}

#[test]
fn concatenations_and_fragments_and_offset_tables() {
    let tile = (128, 128);
    let size = (300, 200);
    let expected = |c, r, z| colour(c, r, z, 0);
    let frames = full_frames(size, tile, 2, 1, |c, r, z, p| {
        jpeg(tile, &tile_rgb(tile, colour(c, r, z, p)))
    });
    for (table, fragment) in [
        (Table::None, 0),
        (Table::Basic, 0),
        (Table::Extended, 0),
        (Table::Basic, 100),
        (Table::None, 100),
    ] {
        let dir = tempfile::tempdir().unwrap();
        // One image in two files: 7 frames, then 5.
        let mut parts = Vec::new();
        let total = frames.len() as u32;
        for (number, range) in [(1u16, 0..7usize), (2, 7..total as usize)] {
            let mut image = Instance::volume(u32::from(number), size, tile);
            image.syntax = JPEG;
            image.photometric = "YBR_FULL_422";
            image.planes = 2;
            image.spacing = Some(0.002);
            image.frames = range.len() as u32;
            image.concatenation = Some((
                "1.2.826.0.1.3680043.10.77.9".into(),
                number,
                2,
                range.start as u32,
            ));
            image.pixels = Pixels::Encapsulated {
                frames: frames[range.clone()].to_vec(),
                table,
                fragment,
            };
            parts.push(image);
        }
        let paths = write_all(dir.path(), &parts);
        assert_eq!(claim(&paths[1]), Claim::Own);
        let wsi = WsiFile::open(&paths[1]).unwrap();
        assert_eq!((wsi.focal_planes(), wsi.focal_plane()), (2, 0));
        for z in 0..2u32 {
            wsi.set_focal_plane(z).unwrap();
            for (c, r) in [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)] {
                let got = pixel(&wsi, 0, i64::from(c) * 128 + 30, i64::from(r) * 128 + 30);
                assert!(
                    close(got, expected(c, r, z)),
                    "{table:?} {fragment} plane {z} ({c}, {r}): {got:?}"
                );
            }
        }
        // The attributes are those of the first part.
        assert_eq!(wsi.property("dicom.InConcatenationNumber"), Some("1"));
    }
}

impl std::fmt::Debug for Table {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Table::None => "no offset table",
            Table::Basic => "basic offset table",
            Table::Extended => "extended offset table",
        })
    }
}

/// A single-plane series of two levels and a label, JPEG, as OpenSlide
/// reads it.
fn single_plane_series() -> Vec<Instance> {
    let tile = (256, 256);
    let mut instances = Vec::new();
    for (number, size, scale) in [(1u32, (700u32, 520u32), 1.0f64), (2, (350, 260), 2.0)] {
        let mut image = Instance::volume(number, size, tile);
        image.syntax = JPEG;
        image.photometric = "YBR_FULL_422";
        image.pixel_spacing = 0.00025 * scale;
        // Smooth colours, so that JPEG decoders differ by rounding only.
        let frames = full_frames(size, tile, 1, 1, |c, r, _, _| {
            let mut rgb = Vec::with_capacity(256 * 256 * 3);
            for y in 0..256u32 {
                for x in 0..256u32 {
                    let (gx, gy) = (
                        (c * 256 + x) as f64 / f64::from(size.0),
                        (r * 256 + y) as f64 / f64::from(size.1),
                    );
                    rgb.extend_from_slice(&[
                        (60.0 + 150.0 * gx) as u8,
                        (200.0 - 120.0 * gy) as u8,
                        (90.0 + 100.0 * gx * gy) as u8,
                    ]);
                }
            }
            jpeg(tile, &rgb)
        });
        image.frames = frames.len() as u32;
        image.pixels = jpeg_frames(frames);
        instances.push(image);
    }
    instances.push(associated(3, "LABEL", (64, 48), [10, 20, 200]));
    instances
}

#[test]
fn single_plane_series_are_openslides() {
    let dir = tempfile::tempdir().unwrap();
    let paths = write_all(dir.path(), &single_plane_series());
    for path in &paths {
        assert_eq!(claim(path), Claim::Fallback, "{}", path.display());
    }
    let theirs = WsiFile::open(&paths[0]).unwrap();
    assert!(
        theirs.properties().quickhash1.is_some(),
        "OpenSlide opens it, not this reader"
    );
    let ours = open(&paths[0]).unwrap();
    // The same slide whichever reads it.
    assert_eq!(
        ours.properties.quickhash1,
        theirs.properties().quickhash1,
        "the identity is the series"
    );
    assert_eq!(
        ours.property_map.get("openslide.quickhash-1"),
        theirs.property_map().get("openslide.quickhash-1")
    );
    assert_eq!(ours.properties.levels.len(), 2);
    assert_eq!(
        (ours.properties.width, ours.properties.height),
        (theirs.properties().width, theirs.properties().height)
    );
    assert_eq!(ours.properties.mpp_x, theirs.properties().mpp_x);
    assert!(
        (ours.properties.mpp_x.unwrap() - 0.25).abs() < 1e-9
            && (theirs.properties().mpp_x.unwrap() - 0.25).abs() < 1e-9
    );
    for level in 0..2u32 {
        let region = Region {
            x: 0,
            y: 0,
            level,
            width: ours.properties.levels[level as usize].width as u32,
            height: ours.properties.levels[level as usize].height as u32,
        };
        let mut mine = vec![0u8; (region.width * region.height * 4) as usize];
        ours.source
            .read_region_into(region, AlphaMode::Composited, &mut mine)
            .unwrap();
        let reference = theirs
            .read_region(0, 0, level, region.width, region.height)
            .unwrap();
        let (mean, max) = difference(&mine, &reference);
        assert!(
            mean < 0.5 && max <= 6,
            "level {level}: mean {mean}, max {max}"
        );
    }
    // Properties are named alike.
    for key in [
        "dicom.SeriesInstanceUID",
        "dicom.SOPInstanceUID",
        "dicom.PatientID",
        "dicom.ImageType[2]",
        "dicom.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing[0]",
        "dicom.TransferSyntaxUID",
        "dicom.ContainerIdentifier",
    ] {
        assert!(
            theirs.property(key).is_some()
                && ours.property_map.get(key).map(String::as_str) == theirs.property(key),
            "{key}: {:?} vs {:?}",
            ours.property_map.get(key),
            theirs.property(key)
        );
    }
    // Both leave the same associated images.
    assert_eq!(
        ours.associated_images
            .iter()
            .map(|image| image.name.as_str())
            .collect::<Vec<_>>(),
        theirs
            .associated_images()
            .iter()
            .map(|image| image.name.as_str())
            .collect::<Vec<_>>()
    );
}

#[test]
fn claims_are_for_whole_slide_images_only() {
    let dir = tempfile::tempdir().unwrap();
    // Not DICOM, and not there at all.
    let text = dir.path().join("notes.dcm");
    std::fs::write(&text, b"not a DICOM file, whatever its name says").unwrap();
    assert_eq!(claim(&text), Claim::No);
    assert_eq!(claim(&dir.path().join("absent.dcm")), Claim::No);
    // Annotations and other objects.
    let mut other = Instance::volume(1, (256, 256), (256, 256));
    other.pixels = Pixels::Native(tile_rgb((256, 256), [1, 2, 3]));
    let path = dir.path().join("annotations.dcm");
    write_dicom(
        &path,
        EXPLICIT,
        "1.2.840.10008.5.1.4.1.1.91.1",
        &other.data(),
        &other.pixels,
    );
    assert_eq!(claim(&path), Claim::No);
    assert!(matches!(open(&path), Err(Error::UnsupportedFormat(_))));
    let path = dir.path().join("slide.dcm");
    write_dicom(&path, EXPLICIT, WSI, &other.data(), &other.pixels);
    assert_eq!(claim(&path), Claim::Fallback);
    // The series it belongs to is found from any other file of the folder,
    // which is not of its series.
    let mut second = Instance::volume(9, (256, 256), (256, 256));
    second.pixels = Pixels::Native(tile_rgb((256, 256), [1, 2, 3]));
    let mut elsewhere = second.data();
    elsewhere.text(
        tags::SERIES_INSTANCE_UID,
        b"UI",
        "1.2.826.0.1.3680043.10.77.999",
    );
    write_dicom(
        &dir.path().join("other-series.dcm"),
        EXPLICIT,
        WSI,
        &elsewhere,
        &second.pixels,
    );
    assert_eq!(claim(&path), Claim::Fallback);
    // A file that cannot be parsed is not this reader's problem to claim.
    let mut broken = std::fs::read(&path).unwrap();
    broken.truncate(400);
    std::fs::write(&path, &broken).unwrap();
    assert_ne!(claim(&path), Claim::Own);
}

/// The error opening `instance` (alone in a folder).
fn refused(instance: &Instance) -> Error {
    let dir = tempfile::tempdir().unwrap();
    let path = instance.write(dir.path());
    open(&path).err().expect("refused")
}

#[test]
fn what_cannot_be_read_is_said_when_opening() {
    let tile = (256, 256);
    let base = || {
        let mut image = Instance::volume(1, (256, 256), tile);
        image.pixels = Pixels::Native(tile_rgb(tile, [1, 2, 3]));
        image
    };
    // Compressions.
    for (syntax, name) in [
        ("1.2.840.10008.1.2.4.92", "JPEG 2000 Part 2"),
        (JPEG_LS, "JPEG-LS"),
        ("1.2.840.10008.1.2.4.201", "High-Throughput JPEG 2000"),
        ("1.2.840.10008.1.2.5", "RLE"),
        ("1.2.840.10008.1.2.4.102", "video"),
        ("1.2.840.10008.1.2.4.57", "lossless JPEG"),
        ("1.2.3.4", "an unknown compression"),
    ] {
        let mut image = base();
        image.syntax = syntax;
        image.pixels = jpeg_frames(vec![jpeg(tile, &tile_rgb(tile, [9, 9, 9]))]);
        match refused(&image) {
            Error::Unsupported(message) => assert!(message.contains(name), "{message}"),
            error => panic!("{syntax}: {error}"),
        }
    }
    // Encodings of the data set.
    for (syntax, name) in [
        ("1.2.840.10008.1.2.1.99", "deflated"),
        ("1.2.840.10008.1.2.2", "big-endian"),
    ] {
        let mut image = base();
        image.syntax = syntax;
        match refused(&image) {
            Error::Unsupported(message) => assert!(message.contains(name), "{message}"),
            error => panic!("{syntax}: {error}"),
        }
    }
    // Pixel formats.
    let with = |change: &dyn Fn(&mut Instance)| {
        let mut image = base();
        change(&mut image);
        refused(&image)
    };
    for (what, error) in [
        (
            "16-bit",
            with(&|image| {
                image.extra.us(tags::BITS_ALLOCATED, &[16]);
                image.extra.us(tags::BITS_STORED, &[12]);
            }),
        ),
        (
            "signed",
            with(&|image| {
                image.extra.us(tags::PIXEL_REPRESENTATION, &[1]);
            }),
        ),
        (
            "2 samples",
            with(&|image| {
                image.samples = 2;
            }),
        ),
        (
            "PALETTE",
            with(&|image| {
                image.photometric = "PALETTE COLOR";
            }),
        ),
        (
            "YBR_ICT",
            with(&|image| {
                image.syntax = JPEG;
                image.photometric = "YBR_ICT";
                image.pixels = jpeg_frames(vec![jpeg(tile, &tile_rgb(tile, [9, 9, 9]))]);
            }),
        ),
        (
            "floating-point",
            with(&|image| {
                image.extra.bytes(tag(0x7FE0, 0x0008), b"OF", vec![0; 16]);
                image.pixels = Pixels::Native(Vec::new());
            }),
        ),
    ] {
        assert!(
            matches!(&error, Error::Unsupported(message) if message.contains(what)),
            "{what}: {error}"
        );
    }
    // Structure.
    let mut no_pixels = base();
    no_pixels.pixels = Pixels::Native(Vec::new());
    assert!(matches!(refused(&no_pixels), Error::InvalidFormat(_)));
    let mut not_volume = base();
    not_volume.flavor = "LOCALIZER";
    assert!(matches!(refused(&not_volume), Error::InvalidFormat(_)));
    let mut no_series = base();
    no_series.extra.text(tags::SERIES_INSTANCE_UID, b"UI", "");
    assert!(matches!(refused(&no_series), Error::InvalidFormat(_)));
}

#[test]
fn the_first_optical_path_is_shown() {
    let dir = tempfile::tempdir().unwrap();
    let tile = (256, 256);
    let size = (256, 256);
    let frames = full_frames(size, tile, 2, 2, |c, r, z, p| {
        jpeg(tile, &tile_rgb(tile, colour(c, r, z, p * 3)))
    });
    let mut image = Instance::volume(1, size, tile);
    image.syntax = JPEG;
    image.photometric = "YBR_FULL_422";
    image.planes = 2;
    image.optical_paths = vec!["fluo", "brightfield"];
    image.spacing = Some(0.001);
    image.frames = frames.len() as u32;
    image.pixels = jpeg_frames(frames);
    let path = image.write(dir.path());
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.focal_planes(), 2);
    // The first optical path, its ICC profile and objective.
    wsi.set_focal_plane(1).unwrap();
    assert!(close(pixel(&wsi, 0, 100, 100), colour(0, 0, 1, 0)));
    assert_eq!(
        wsi.icc_profile().unwrap().as_deref(),
        Some(&b"icc profile fluo!\0"[..])
    );
    assert_eq!(wsi.property("dicom.optical-paths"), Some("2"));
    assert_eq!(wsi.property("dicom.optical-path-shown"), Some("fluo"));
    assert!(
        wsi.properties()
            .comment
            .as_deref()
            .unwrap()
            .contains("2 optical paths")
    );
    assert_eq!(
        wsi.property("dicom.OpticalPathSequence[1].OpticalPathIdentifier"),
        Some("brightfield")
    );

    // One image per optical path: the first in instance order.
    let dir = tempfile::tempdir().unwrap();
    for (number, identifier) in [(1u32, "a"), (2, "b")] {
        let mut image = Instance::volume(number, size, tile);
        image.optical_paths = vec![identifier];
        image.pixels = Pixels::Native(tile_rgb(tile, [40 + 100 * number as u8, 1, 1]));
        image.write(dir.path());
    }
    let path = dir.path().join("i002.dcm");
    assert_eq!(claim(&path), Claim::Fallback, "one plane of two paths");
    let wsi = open(&path).unwrap();
    assert_eq!(wsi.properties.levels.len(), 1);
    let region = Region {
        x: 0,
        y: 0,
        level: 0,
        width: 4,
        height: 4,
    };
    let mut out = vec![0u8; 64];
    wsi.source
        .read_region_into(region, AlphaMode::Straight, &mut out)
        .unwrap();
    assert_eq!(&out[..4], &[140, 1, 1, 255]);
    assert_eq!(wsi.property_map["dicom.optical-path-shown"], "a");
}

#[test]
fn sparse_frames_may_belong_to_several_optical_paths() {
    let dir = tempfile::tempdir().unwrap();
    let tile = (128, 128);
    let mut image = Instance::volume(1, (256, 128), tile);
    image.full = false;
    image.optical_paths = vec!["red", "green"];
    let mut pixels = Vec::new();
    for (column, path, rgb) in [
        (0i64, "red", [200u8, 0, 0]),
        (0, "green", [0, 200, 0]),
        (128, "red", [200, 0, 0]),
        (128, "green", [0, 200, 0]),
    ] {
        pixels.extend_from_slice(&tile_rgb(tile, rgb));
        image.per_frame.push(Frame {
            column,
            row: 0,
            z: None,
            path: Some(path),
        });
    }
    image.frames = 4;
    image.pixels = Pixels::Native(pixels);
    image.planes = 1;
    let path = image.write(dir.path());
    assert_eq!(claim(&path), Claim::Fallback);
    let wsi = open(&path).unwrap();
    let region = Region {
        x: 0,
        y: 0,
        level: 0,
        width: 256,
        height: 128,
    };
    let mut out = vec![0u8; 256 * 128 * 4];
    wsi.source
        .read_region_into(region, AlphaMode::Straight, &mut out)
        .unwrap();
    assert_eq!(&out[..4], &[200, 0, 0, 255]);
    assert_eq!(&out[200 * 4..200 * 4 + 4], &[200, 0, 0, 255]);
    assert_eq!(wsi.property_map["dicom.optical-paths"], "2");
}

/// The components of a JPEG 2000 codestream of 8-bit `rgb`, or of grey (three
/// equal values), with or without the component transform.
fn jpeg2000(tile: (u16, u16), rgb: &[u8], reversible: bool, transform: bool) -> Vec<u8> {
    use crate::formats::jp2k::encode::{Coding, Options, Source, encode};
    let (width, height) = (u32::from(tile.0), u32::from(tile.1));
    let sources: Vec<Source> = (0..3)
        .map(|component| Source {
            xrsiz: 1,
            yrsiz: 1,
            precision: 8,
            signed: false,
            samples: rgb
                .iter()
                .skip(component)
                .step_by(3)
                .map(|&value| i32::from(value))
                .collect(),
        })
        .collect();
    let options = Options {
        component_transform: transform,
        coding: Coding {
            levels: 3,
            block: (5, 5),
            style: 0,
            reversible,
            precincts: Vec::new(),
        },
        ..Options::default()
    };
    encode(width, height, &sources, &options)
}

#[test]
fn jpeg_2000_frames_are_read() {
    // Two frames side by side of different colours, then grey levels.
    let tile = (128, 128);
    let colours: [[u8; 3]; 2] = [[200, 40, 90], [20, 160, 250]];
    let read = |image: &Instance| -> Vec<u8> {
        let dir = tempfile::tempdir().unwrap();
        let path = image.write(dir.path());
        assert_eq!(
            claim(&path),
            Claim::Fallback,
            "single-plane: OpenSlide's first"
        );
        let opened = open(&path).unwrap();
        let mut out = vec![0u8; 256 * 128 * 4];
        opened
            .source
            .read_region_into(
                Region {
                    x: 0,
                    y: 0,
                    level: 0,
                    width: 256,
                    height: 128,
                },
                AlphaMode::Straight,
                &mut out,
            )
            .unwrap();
        out
    };
    let pattern = |colour: [u8; 3]| -> Vec<u8> {
        // Not flat: a gradient on top of the colour.
        (0..128u32 * 128)
            .flat_map(|i| {
                let shade = (i % 128) as u8 / 8;
                colour.map(|value| value.saturating_add(shade))
            })
            .collect()
    };
    let expected = |x: usize, y: usize, colour: [u8; 3]| -> [u8; 4] {
        let i = y * 128 + (x % 128);
        let shade = (i % 128) as u8 / 8;
        let [r, g, b] = colour.map(|value| value.saturating_add(shade));
        [r, g, b, 255]
    };
    for (syntax, photometric, reversible, transform, tolerance) in [
        (JPEG2000_LOSSLESS, "YBR_RCT", true, true, 0u8),
        (JPEG2000_LOSSLESS, "RGB", true, false, 0),
        (JPEG2000, "YBR_ICT", false, true, 3),
        (JPEG2000, "RGB", false, false, 3),
        // Files that say RGB but hold the transform (and the reverse) read
        // the same: the codestream decides.
        (JPEG2000, "RGB", false, true, 3),
        (JPEG2000_LOSSLESS, "YBR_RCT", true, false, 0),
    ] {
        let mut image = Instance::volume(1, (256, 128), tile);
        image.frames = 2;
        image.syntax = syntax;
        image.photometric = photometric;
        image.pixels = jpeg_frames(
            colours
                .iter()
                .map(|&colour| jpeg2000(tile, &pattern(colour), reversible, transform))
                .collect(),
        );
        let out = read(&image);
        for (x, y) in [
            (0usize, 0usize),
            (64, 100),
            (127, 127),
            (128, 0),
            (200, 64),
            (255, 127),
        ] {
            let at = (y * 256 + x) * 4;
            let want = expected(x, y, colours[usize::from(x >= 128)]);
            for channel in 0..4 {
                assert!(
                    out[at + channel].abs_diff(want[channel]) <= tolerance,
                    "{syntax} {photometric} {reversible} {transform} at {x},{y}: {:?} not {want:?}",
                    &out[at..at + 4]
                );
            }
        }
    }
    // Grey, one component.
    let grey: Vec<u8> = (0..128u32 * 128).map(|i| (i % 128) as u8 * 2).collect();
    let mut image = Instance::volume(2, (128, 128), tile);
    image.syntax = JPEG2000_LOSSLESS;
    image.photometric = "MONOCHROME2";
    image.samples = 1;
    {
        use crate::formats::jp2k::encode::{Options, Source, encode};
        let sources = [Source {
            xrsiz: 1,
            yrsiz: 1,
            precision: 8,
            signed: false,
            samples: grey.iter().map(|&value| i32::from(value)).collect(),
        }];
        image.pixels = jpeg_frames(vec![encode(128, 128, &sources, &Options::default())]);
    }
    let dir = tempfile::tempdir().unwrap();
    let path = image.write(dir.path());
    let opened = open(&path).unwrap();
    let mut out = vec![0u8; 128 * 128 * 4];
    opened
        .source
        .read_region_into(
            Region {
                x: 0,
                y: 0,
                level: 0,
                width: 128,
                height: 128,
            },
            AlphaMode::Straight,
            &mut out,
        )
        .unwrap();
    for (i, want) in grey.iter().enumerate() {
        assert_eq!(
            out[i * 4..i * 4 + 4],
            [*want, *want, *want, 255],
            "pixel {i}"
        );
    }
    // Damaged frames fail, and only they: a truncated one (the data ends
    // early) and one that is not JPEG 2000.
    let good = jpeg2000(tile, &pattern(colours[0]), true, true);
    for (damaged, what) in [
        (good[..good.len() / 2].to_vec(), "cut"),
        (b"not a codestream".to_vec(), "not a codestream"),
    ] {
        let mut image = Instance::volume(1, (256, 128), tile);
        image.frames = 2;
        image.syntax = JPEG2000_LOSSLESS;
        image.photometric = "YBR_RCT";
        image.pixels = jpeg_frames(vec![good.clone(), damaged]);
        let dir = tempfile::tempdir().unwrap();
        let path = image.write(dir.path());
        let opened = open(&path).unwrap();
        let mut px = vec![0u8; 4];
        let mut pixel = |x: i64| {
            opened.source.read_region_into(
                Region {
                    x,
                    y: 0,
                    level: 0,
                    width: 1,
                    height: 1,
                },
                AlphaMode::Straight,
                &mut px,
            )
        };
        pixel(10).unwrap();
        assert!(pixel(200).is_err(), "{what}");
        pixel(20).unwrap();
    }
}

#[test]
fn the_photometric_interpretation_says_what_jpegs_hold() {
    let tile = (128, 128);
    let rgb = [200u8, 40, 90];
    // The encoder stores YCbCr, whose values an RGB image shows unconverted.
    let expected = |photometric: &str| match photometric {
        "RGB" => [94u8, 126, 204],
        _ => rgb,
    };
    for photometric in ["RGB", "YBR_FULL_422", "YBR_FULL"] {
        let dir = tempfile::tempdir().unwrap();
        let mut image = Instance::volume(1, (128, 128), tile);
        image.syntax = JPEG;
        image.photometric = photometric;
        image.pixels = jpeg_frames(vec![jpeg(tile, &tile_rgb(tile, rgb))]);
        let path = image.write(dir.path());
        let opened = open(&path).unwrap();
        let mut out = vec![0u8; 128 * 128 * 4];
        opened
            .source
            .read_region_into(
                Region {
                    x: 0,
                    y: 0,
                    level: 0,
                    width: 128,
                    height: 128,
                },
                AlphaMode::Straight,
                &mut out,
            )
            .unwrap();
        let at = (64 * 128 + 64) * 4;
        let got = [out[at], out[at + 1], out[at + 2], out[at + 3]];
        assert!(close(got, expected(photometric)), "{photometric}: {got:?}");
    }
    // Grey images, as JPEG and uncompressed.
    let grey: Vec<u8> = (0..128 * 128).map(|i| (i % 128) as u8 * 2).collect();
    let mut encoded = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut encoded, 95)
        .encode(&grey, 128, 128, image::ExtendedColorType::L8)
        .unwrap();
    for (syntax, pixels, tolerance) in [
        (JPEG, jpeg_frames(vec![encoded]), 6),
        (EXPLICIT, Pixels::Native(grey.clone()), 0),
        (IMPLICIT, Pixels::Native(grey.clone()), 0),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut image = Instance::volume(2, (128, 128), tile);
        image.syntax = syntax;
        image.photometric = "MONOCHROME2";
        image.samples = 1;
        image.pixels = pixels;
        let path = image.write(dir.path());
        let opened = open(&path).unwrap();
        let mut out = vec![0u8; 128 * 128 * 4];
        opened
            .source
            .read_region_into(
                Region {
                    x: 0,
                    y: 0,
                    level: 0,
                    width: 128,
                    height: 128,
                },
                AlphaMode::Straight,
                &mut out,
            )
            .unwrap();
        for x in [0usize, 17, 100, 127] {
            let at = (40 * 128 + x) * 4;
            let px = &out[at..at + 4];
            assert!(
                px[0].abs_diff((x as u8) * 2) <= tolerance
                    && px[0] == px[1]
                    && px[1] == px[2]
                    && px[3] == 255,
                "{syntax} {x}: {px:?}"
            );
        }
    }
    // Planar samples (all red, then all green, then all blue).
    let dir = tempfile::tempdir().unwrap();
    let mut image = Instance::volume(3, (128, 128), tile);
    image.extra.us(tags::PLANAR_CONFIGURATION, &[1]);
    let pixels = [
        vec![200u8; 128 * 128],
        vec![40; 128 * 128],
        vec![90; 128 * 128],
    ]
    .concat();
    image.pixels = Pixels::Native(pixels);
    let path = image.write(dir.path());
    let opened = open(&path).unwrap();
    let mut out = vec![0u8; 16];
    opened
        .source
        .read_region_into(
            Region {
                x: 3,
                y: 3,
                level: 0,
                width: 2,
                height: 2,
            },
            AlphaMode::Straight,
            &mut out,
        )
        .unwrap();
    assert_eq!(&out[..4], &[200, 40, 90, 255]);
}

#[test]
fn copies_of_an_instance_are_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let paths = write_all(dir.path(), &three_plane_series(false));
    std::fs::copy(&paths[0], dir.path().join("a-copy.dcm")).unwrap();
    // Names that sort before and after the originals.
    std::fs::copy(&paths[2], dir.path().join("z-copy.dcm")).unwrap();
    let wsi = WsiFile::open(&paths[1]).unwrap();
    assert_eq!((wsi.focal_planes(), wsi.real_level_count()), (3, 2));
    assert_eq!(wsi.associated_images().len(), 2);
    wsi.set_focal_plane(2).unwrap();
    assert!(close(pixel(&wsi, 0, 40, 60), colour(0, 0, 2, 0)));
}

/// Claims, opens and reads `path`, whatever it holds (only what it does not
/// do matters: panic, hang or ask for absurd memory).
fn exercise(path: &Path) {
    let _ = claim(path);
    let Ok(opened) = open(path) else {
        return;
    };
    let count = opened.properties.levels.len() as u32;
    for level in 0..count {
        for plane in 0..opened.source.focal_planes().min(3) {
            let _ = opened.source.set_focal_plane(plane);
            let mut out = vec![0u8; 48 * 48 * 4];
            let _ = opened.source.read_region_into(
                Region {
                    x: 0,
                    y: 0,
                    level,
                    width: 48,
                    height: 48,
                },
                AlphaMode::Straight,
                &mut out,
            );
        }
    }
    for image in &opened.associated_images {
        if image.width * image.height <= 1 << 22 {
            let _ = opened
                .source
                .read_associated_image(&image.name, AlphaMode::Straight);
        }
    }
    let _ = opened.source.icc_profile();
}

/// A small representative file: sparse frames with per-frame groups, two
/// planes, undefined lengths, uncompressed.
fn small_instances() -> Vec<Instance> {
    let tile = (32, 32);
    let mut sparse = Instance::volume(1, (64, 64), tile);
    sparse.full = false;
    sparse.planes = 2;
    sparse.optical_paths = vec!["1"];
    sparse.undefined = true;
    let mut pixels = Vec::new();
    for (column, row, z) in [(0i64, 0i64, 0.0), (32, 0, 0.0), (0, 32, 1.5), (32, 32, 1.5)] {
        pixels.extend_from_slice(&tile_rgb(tile, [column as u8, row as u8, 7]));
        sparse.per_frame.push(Frame {
            column,
            row,
            z: Some(z),
            path: Some("1"),
        });
    }
    sparse.frames = 4;
    sparse.pixels = Pixels::Native(pixels);
    let mut full = Instance::volume(2, (40, 40), tile);
    full.planes = 2;
    full.spacing = Some(0.001);
    full.syntax = JPEG;
    full.photometric = "YBR_FULL_422";
    let frames = full_frames((40, 40), tile, 2, 1, |c, r, z, _| {
        jpeg(tile, &tile_rgb(tile, colour(c, r, z, 0)))
    });
    full.frames = frames.len() as u32;
    full.pixels = Pixels::Encapsulated {
        frames,
        table: Table::Basic,
        fragment: 64,
    };
    vec![sparse, full, associated(3, "LABEL", (16, 16), [1, 2, 3])]
}

#[test]
fn damaged_files_are_refused_or_read_without_panics() {
    let dir = tempfile::tempdir().unwrap();
    let paths = write_all(dir.path(), &small_instances());
    let originals: Vec<Vec<u8>> = paths
        .iter()
        .map(|path| std::fs::read(path).unwrap())
        .collect();
    for (path, original) in paths.iter().zip(&originals) {
        // Cut short at many points.
        let step = (original.len() / 120).max(1);
        for cut in (0..original.len()).step_by(step) {
            std::fs::write(path, &original[..cut]).unwrap();
            exercise(path);
        }
        // Bytes changed throughout (the pixel data too).
        let step = (original.len() / 150).max(1);
        for at in (0..original.len()).step_by(step) {
            for value in [0x00, 0xFF, 0x80] {
                let mut bytes = original.clone();
                bytes[at] = value;
                std::fs::write(path, &bytes).unwrap();
                exercise(path);
            }
        }
        // Whole runs of bytes replaced.
        for at in (132..original.len().min(2000)).step_by(37) {
            let mut bytes = original.clone();
            for byte in bytes.iter_mut().skip(at).take(16) {
                *byte = 0xFF;
            }
            std::fs::write(path, &bytes).unwrap();
            exercise(path);
        }
        std::fs::write(path, original).unwrap();
    }
    // A run of random mutations.
    let mut seed = 0x1234_5678u32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let rounds = std::env::var("EOV_DICOM_FUZZ")
        .ok()
        .and_then(|rounds| rounds.parse().ok())
        .unwrap_or(300);
    for _ in 0..rounds {
        let which = random() as usize % paths.len();
        let mut bytes = originals[which].clone();
        for _ in 0..1 + random() % 8 {
            let at = random() as usize % bytes.len();
            bytes[at] = random() as u8;
        }
        std::fs::write(&paths[which], &bytes).unwrap();
        exercise(&paths[which]);
        std::fs::write(&paths[which], &originals[which]).unwrap();
    }
    // Restored, everything is read again.
    let wsi = WsiFile::open(&paths[1]).unwrap();
    assert_eq!(wsi.focal_planes(), 2);
}

#[test]
fn absurd_headers_are_refused_without_allocating() {
    let dir = tempfile::tempdir().unwrap();
    let tile = (32, 32);
    let base = || {
        let mut image = Instance::volume(1, (64, 64), tile);
        image.pixels = Pixels::Native(tile_rgb(tile, [1, 2, 3]));
        image.frames = 1;
        image
    };
    let opens = |image: &Instance| open(&image.write(dir.path())).is_ok();
    // Claimed sizes are checked, so that open either refuses or ignores
    // them: nothing of these sizes is allocated.
    let mut frames = base();
    frames
        .extra
        .text(tags::NUMBER_OF_FRAMES, b"IS", "2147483647");
    assert!(!opens(&frames));
    let mut matrix = base();
    matrix.extra.ul(tags::TOTAL_PIXEL_MATRIX_COLUMNS, u32::MAX);
    assert!(!opens(&matrix));
    let mut huge_tile = base();
    huge_tile.extra.us(tags::ROWS, &[65_535]);
    huge_tile.extra.us(tags::COLUMNS, &[65_535]);
    assert!(!opens(&huge_tile));
    let mut zero_tile = base();
    zero_tile.extra.us(tags::ROWS, &[0]);
    assert!(!opens(&zero_tile));
    let mut planes = base();
    planes.planes = u32::MAX;
    assert!(!opens(&planes));
    let mut paths = base();
    paths.extra.ul(tags::NUMBER_OF_OPTICAL_PATHS, u32::MAX);
    assert!(!opens(&paths));
    let mut nested = base();
    // 200 sequences inside one another.
    let mut inner = Data::default();
    inner.text(tag(0x0008, 0x0104), b"LO", "deep");
    for _ in 0..200 {
        let mut outer = Data::default();
        outer.items(tag(0x0040, 0xA730), vec![inner]);
        inner = outer;
    }
    nested.extra.items(tag(0x0040, 0x0612), vec![inner]);
    assert!(!opens(&nested));
    // Associated images larger than their frames are left out.
    let mut big_label = associated(2, "LABEL", (64, 48), [1, 1, 1]);
    big_label.extra.ul(tags::TOTAL_PIXEL_MATRIX_COLUMNS, 16_000);
    big_label.extra.ul(tags::TOTAL_PIXEL_MATRIX_ROWS, 16_000);
    let image = base();
    write_all(dir.path(), &[image, big_label]);
    let opened = open(&dir.path().join("i001.dcm")).unwrap();
    assert!(opened.associated_images.is_empty());
    // A JPEG that claims a size of its own.
    let mut jpeg_image = base();
    jpeg_image.syntax = JPEG;
    jpeg_image.photometric = "YBR_FULL_422";
    let mut data = jpeg(tile, &tile_rgb(tile, [9, 9, 9]));
    // SOF0: height and width at fixed places; make them 65535.
    let sof = data
        .windows(2)
        .position(|w| w == [0xFF, 0xC0])
        .expect("a frame header");
    data[sof + 5..sof + 9].copy_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    jpeg_image.pixels = jpeg_frames(vec![data]);
    let opened = open(&jpeg_image.write(dir.path())).unwrap();
    let mut out = vec![0u8; 32 * 32 * 4];
    assert!(
        opened
            .source
            .read_region_into(
                Region {
                    x: 0,
                    y: 0,
                    level: 0,
                    width: 32,
                    height: 32
                },
                AlphaMode::Straight,
                &mut out
            )
            .is_err()
    );
}

/// The compressed frames of an instance, its size and its tile size.
type Frames = (Vec<Vec<u8>>, (u32, u32), (u16, u16));

/// The compressed frames of the instance at `path` and its size and tile.
fn jpeg_frames_of(path: &Path) -> Frames {
    let instance = series::Instance::load(path, None).unwrap().unwrap();
    let data = instance.data();
    let number = |tag| data.uint(tag).unwrap() as u32;
    let size = (
        number(tags::TOTAL_PIXEL_MATRIX_COLUMNS),
        number(tags::TOTAL_PIXEL_MATRIX_ROWS),
    );
    let tile = (number(tags::COLUMNS) as u16, number(tags::ROWS) as u16);
    let frames = number(tags::NUMBER_OF_FRAMES);
    let pixel_data = instance.parsed.pixel_data.unwrap();
    let index = frames::FrameIndex::build(
        &instance.file,
        &pixel_data,
        u64::from(frames),
        0,
        instance.parsed.extended_offsets.as_deref(),
    )
    .unwrap();
    let frames = (0..u64::from(frames))
        .map(|i| index.read(&instance.file, i).unwrap().unwrap())
        .collect();
    (frames, size, tile)
}

/// A two-plane series made from the frames of a real sample: plane 1 is
/// the sample out of focus (blurred), the two planes 1 µm apart.
#[test]
#[ignore = "needs the 3DHISTECH-1 sample in EOV_DICOM_SAMPLES"]
fn a_real_sample_as_a_focal_stack() {
    let Some(samples) = std::env::var_os("EOV_DICOM_SAMPLES") else {
        eprintln!("EOV_DICOM_SAMPLES is not set");
        return;
    };
    let samples = PathBuf::from(samples);
    let dir = tempfile::tempdir().unwrap();
    let tile = (1024, 1024);
    let mut instances = Vec::new();
    for (number, name, scale) in [(1u32, "000009.dcm", 1.0f64), (2, "000010.dcm", 2.0)] {
        let (originals, size, own_tile) = jpeg_frames_of(&samples.join(name));
        assert_eq!(own_tile, tile);
        let blurred: Vec<Vec<u8>> = originals
            .iter()
            .map(|frame| {
                let decoded =
                    crate::formats::jpeg::decode(frame, crate::formats::jpeg::JpegColour::YCbCr)
                        .unwrap();
                let image =
                    image::RgbImage::from_raw(decoded.width, decoded.height, decoded.pixels)
                        .unwrap();
                let soft = image::imageops::blur(&image, 5.0 / scale as f32);
                let mut out = Vec::new();
                image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90)
                    .encode(
                        soft.as_raw(),
                        decoded.width,
                        decoded.height,
                        image::ExtendedColorType::Rgb8,
                    )
                    .unwrap();
                out
            })
            .collect();
        let mut image = Instance::volume(number, size, tile);
        image.syntax = JPEG;
        image.photometric = "YBR_FULL_422";
        image.planes = 2;
        image.spacing = Some(0.001);
        image.shared_z = Some(0.0);
        image.pixel_spacing = 0.0001213 * 16.0 * scale;
        let mut frames = originals;
        frames.extend(blurred);
        image.frames = frames.len() as u32;
        image.pixels = jpeg_frames(frames);
        instances.push(image);
    }
    let paths = write_all(dir.path(), &instances);
    let started = std::time::Instant::now();
    assert_eq!(claim(&paths[0]), Claim::Own);
    eprintln!("claim: {:?}", started.elapsed());
    let wsi = WsiFile::open(&paths[0]).unwrap();
    assert_eq!((wsi.focal_planes(), wsi.focal_plane()), (2, 0));
    assert_eq!(wsi.property("dicom.focal-plane[1].z-offset-um"), Some("1"));
    let (width, height) = (
        wsi.properties().levels[1].width as u32,
        wsi.properties().levels[1].height as u32,
    );
    for plane in 0..2u32 {
        wsi.set_focal_plane(plane).unwrap();
        let pixels = wsi.read_region(0, 0, 1, width, height).unwrap();
        save(&format!("stack-plane{plane}.png"), width, height, &pixels);
        let crop = wsi.read_region(1600, 1500, 0, 700, 700).unwrap();
        save(&format!("stack-plane{plane}-crop.png"), 700, 700, &crop);
    }
    // Plane 0 is the sample as OpenSlide reads it.
    let theirs = WsiFile::open(samples.join("000005.dcm")).unwrap();
    assert_eq!(theirs.properties().levels[4].width, 3584);
    wsi.set_focal_plane(0).unwrap();
    let mine = wsi.read_region(1500, 1500, 0, 600, 600).unwrap();
    let reference = theirs
        .read_region(1500 * 16, 1500 * 16, 4, 600, 600)
        .unwrap();
    let (mean, max) = difference(&mine, &reference);
    eprintln!("plane 0 against OpenSlide: mean {mean:.3}, max {max}");
    assert!(mean < 2.0);
    // Plane 1 is not plane 0.
    wsi.set_focal_plane(1).unwrap();
    let other = wsi.read_region(1500, 1500, 0, 600, 600).unwrap();
    let (mean, _) = difference(&mine, &other);
    eprintln!("planes 0 and 1: mean {mean:.3}");
    assert!(mean > 1.0);
}

/// Times the claim and open of a sparse image of 80 000 frames.
#[test]
#[ignore = "timing"]
fn timing_of_a_large_sparse_image() {
    let dir = tempfile::tempdir().unwrap();
    let tile = (8, 8);
    let mut image = Instance::volume(1, (1600, 1600), tile);
    image.full = false;
    image.planes = 2;
    image.optical_paths = vec!["1"];
    let mut pixels = Vec::new();
    for z in [0.0f64, 1.0] {
        for row in 0..200i64 {
            for column in 0..200i64 {
                pixels.extend_from_slice(&tile_rgb(tile, [column as u8, row as u8, z as u8]));
                image.per_frame.push(Frame {
                    column: column * 8,
                    row: row * 8,
                    z: Some(z),
                    path: Some("1"),
                });
            }
        }
    }
    image.frames = 80_000;
    image.pixels = Pixels::Native(pixels);
    let path = image.write(dir.path());
    eprintln!("file: {} bytes", std::fs::metadata(&path).unwrap().len());
    let started = std::time::Instant::now();
    assert_eq!(claim(&path), Claim::Own);
    eprintln!("claim: {:?}", started.elapsed());
    let started = std::time::Instant::now();
    let opened = open(&path).unwrap();
    eprintln!("open: {:?}", started.elapsed());
    let started = std::time::Instant::now();
    let mut out = vec![0u8; 1600 * 1600 * 4];
    opened
        .source
        .read_region_into(
            Region {
                x: 0,
                y: 0,
                level: 0,
                width: 1600,
                height: 1600,
            },
            AlphaMode::Straight,
            &mut out,
        )
        .unwrap();
    eprintln!("read all of plane 0: {:?}", started.elapsed());
    assert_eq!(&out[..4], &[0, 0, 0, 255]);
    let last = out.len() - 4;
    assert_eq!(&out[last..], &[199, 199, 0, 255]);
}

#[test]
fn planes_without_z_offsets_are_numbered_and_start_in_the_middle() {
    let dir = tempfile::tempdir().unwrap();
    let tile = (64, 64);
    let size = (100, 60);
    let frames = full_frames(size, tile, 5, 1, |c, r, z, _| {
        tile_rgb(tile, colour(c, r, z, 0))
    });
    let mut image = Instance::volume(1, size, tile);
    image.planes = 5;
    image.frames = frames.len() as u32;
    image.pixels = Pixels::Native(frames.concat());
    let path = image.write(dir.path());
    assert_eq!(claim(&path), Claim::Own);
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!((wsi.focal_planes(), wsi.focal_plane()), (5, 2));
    assert_eq!(wsi.property("dicom.focal-planes"), Some("5"));
    for plane in 0..5u32 {
        assert_eq!(
            wsi.property(&format!("dicom.focal-plane[{plane}].z-offset-um")),
            None
        );
        wsi.set_focal_plane(plane).unwrap();
        let [r, g, b] = colour(1, 0, plane, 0);
        assert_eq!(pixel(&wsi, 0, 80, 20), [r, g, b, 255]);
    }
}

#[test]
fn per_frame_z_offsets_of_full_images_win_and_order_planes() {
    let dir = tempfile::tempdir().unwrap();
    let tile = (64, 64);
    let size = (64, 64);
    // Three planes stored deepest last; their frames say their Z offsets.
    let z_offsets = [3.0f64, -3.0, 0.0];
    let frames = full_frames(size, tile, 3, 1, |c, r, z, _| {
        tile_rgb(tile, colour(c, r, z, 0))
    });
    let mut image = Instance::volume(1, size, tile);
    image.planes = 3;
    image.spacing = Some(0.001);
    image.frames = 3;
    image.pixels = Pixels::Native(frames.concat());
    for z in z_offsets {
        image.per_frame.push(Frame {
            column: 0,
            row: 0,
            z: Some(z),
            path: None,
        });
    }
    let path = image.write(dir.path());
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!((wsi.focal_planes(), wsi.focal_plane()), (3, 1));
    let z: Vec<String> = (0..3)
        .map(|i| {
            wsi.property(&format!("dicom.focal-plane[{i}].z-offset-um"))
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(z, ["-3", "0", "3"]);
    for (plane, stored) in [(0u32, 1u32), (1, 2), (2, 0)] {
        wsi.set_focal_plane(plane).unwrap();
        let [r, g, b] = colour(0, 0, stored, 0);
        assert_eq!(pixel(&wsi, 0, 10, 10), [r, g, b, 255]);
    }
}

#[test]
fn missing_parts_of_concatenations_have_no_data() {
    let dir = tempfile::tempdir().unwrap();
    let tile = (64, 64);
    let size = (64, 128);
    let frames = full_frames(size, tile, 2, 1, |c, r, z, _| {
        tile_rgb(tile, colour(c, r, z, 0))
    });
    // The second file of two: frames 2 and 3, the two tiles of plane 1.
    // The first, with plane 0, is missing.
    let mut image = Instance::volume(2, size, tile);
    image.planes = 2;
    image.spacing = Some(0.001);
    image.frames = 2;
    image.concatenation = Some(("1.2.826.0.1.3680043.10.77.9".into(), 2, 2, 2));
    image.pixels = Pixels::Native(frames[2..].concat());
    let path = image.write(dir.path());
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!((wsi.focal_planes(), wsi.focal_plane()), (2, 0));
    for y in [10, 100] {
        assert_eq!(pixel(&wsi, 0, 10, y), [0, 0, 0, 0], "plane 0 is missing");
    }
    wsi.set_focal_plane(1).unwrap();
    for (row, y) in [(0, 10), (1, 100)] {
        let [r, g, b] = colour(0, row, 1, 0);
        assert_eq!(pixel(&wsi, 0, 10, y), [r, g, b, 255]);
    }
}

#[test]
fn sequences_are_read_in_every_encoding() {
    use super::part10::{ParseOptions, Value};
    use crate::ome_tiff::tiff::PositionalFile;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sequences.dcm");
    // Elements as raw bytes: an explicit VR file whose sequence is written
    // as UN with an undefined length (implicit VR inside), one with a
    // defined length, and one the dictionary does not know.
    let mut explicit = vec![0u8; 128];
    explicit.extend_from_slice(b"DICM");
    let mut meta = Vec::new();
    element(
        &mut meta,
        tag(0x0002, 0x0010),
        *b"UI",
        true,
        b"1.2.840.10008.1.2.1\0",
    );
    element(
        &mut explicit,
        tag(0x0002, 0x0000),
        *b"UL",
        true,
        &(meta.len() as u32).to_le_bytes(),
    );
    explicit.extend_from_slice(&meta);
    // UN, undefined length: implicit VR items until the delimiter.
    header(&mut explicit, tag(0x0040, 0x0560), *b"UN", true, u32::MAX);
    explicit.extend_from_slice(&[0xFE, 0xFF, 0x00, 0xE0, 0xFF, 0xFF, 0xFF, 0xFF]);
    element(
        &mut explicit,
        tag(0x0040, 0x0551),
        *b"LO",
        false,
        b"implicit inside ",
    );
    explicit.extend_from_slice(&[0xFE, 0xFF, 0x0D, 0xE0, 0, 0, 0, 0]);
    explicit.extend_from_slice(&[0xFE, 0xFF, 0xDD, 0xE0, 0, 0, 0, 0]);
    // UN, defined length: an implicit VR sequence (the dictionary knows it
    // is a sequence).
    let mut body = Vec::new();
    body.extend_from_slice(&[0xFE, 0xFF, 0x00, 0xE0]);
    let mut item = Vec::new();
    element(
        &mut item,
        tag(0x0008, 0x0104),
        *b"LO",
        false,
        b"code meaning",
    );
    body.extend_from_slice(&(item.len() as u32).to_le_bytes());
    body.extend_from_slice(&item);
    element(&mut explicit, tag(0x0040, 0x0610), *b"UN", true, &body);
    // UN with other bytes of a sequence tag: kept as bytes.
    element(
        &mut explicit,
        tag(0x0040, 0x0612),
        *b"UN",
        true,
        b"not items at all",
    );
    // An unknown private element.
    element(&mut explicit, tag(0x0009, 0x1001), *b"LO", true, b"private");
    std::fs::write(&path, &explicit).unwrap();
    let file = PositionalFile::open(&path).unwrap();
    let parsed = part10::parse(&file, &ParseOptions::default(), &mut |_, _| true).unwrap();
    let data = &parsed.data;
    let text = |sequence, inner| data.item(sequence).and_then(|i| i.string(inner));
    assert_eq!(
        text(tag(0x0040, 0x0560), tag(0x0040, 0x0551)).as_deref(),
        Some("implicit inside")
    );
    assert_eq!(
        text(tag(0x0040, 0x0610), tag(0x0008, 0x0104)).as_deref(),
        Some("code meaning")
    );
    assert!(
        matches!(&data.get(tag(0x0040, 0x0612)).unwrap().value, Value::Bytes(b) if b.starts_with(b"not"))
    );
    assert_eq!(data.string(tag(0x0009, 0x1001)).as_deref(), Some("private"));

    // An implicit VR file with an undefined-length sequence of a tag no
    // dictionary has, and nested items.
    let mut implicit = vec![0u8; 128];
    implicit.extend_from_slice(b"DICM");
    let mut meta = Vec::new();
    element(
        &mut meta,
        tag(0x0002, 0x0010),
        *b"UI",
        true,
        b"1.2.840.10008.1.2\0\0",
    );
    element(
        &mut implicit,
        tag(0x0002, 0x0000),
        *b"UL",
        true,
        &(meta.len() as u32).to_le_bytes(),
    );
    implicit.extend_from_slice(&meta);
    element(&mut implicit, tag(0x0010, 0x0020), *b"LO", false, b"P-2 ");
    header(&mut implicit, tag(0x0011, 0x1010), *b"SQ", false, u32::MAX);
    implicit.extend_from_slice(&[0xFE, 0xFF, 0x00, 0xE0, 0xFF, 0xFF, 0xFF, 0xFF]);
    element(&mut implicit, tag(0x0008, 0x0104), *b"LO", false, b"nested");
    implicit.extend_from_slice(&[0xFE, 0xFF, 0x0D, 0xE0, 0, 0, 0, 0]);
    implicit.extend_from_slice(&[0xFE, 0xFF, 0xDD, 0xE0, 0, 0, 0, 0]);
    std::fs::write(&path, &implicit).unwrap();
    let file = PositionalFile::open(&path).unwrap();
    let parsed = part10::parse(&file, &ParseOptions::default(), &mut |_, _| true).unwrap();
    assert_eq!(
        parsed.data.string(tag(0x0010, 0x0020)).as_deref(),
        Some("P-2")
    );
    let items = parsed.data.items(tag(0x0011, 0x1010));
    assert_eq!(items.len(), 1);
    assert_eq!(
        items[0].string(tag(0x0008, 0x0104)).as_deref(),
        Some("nested")
    );
    assert_eq!(parsed.pixel_data, None);
}

/// A sparse image of `columns` × `rows` tiles of 32 pixels whose frame for
/// tile (c, r), plane k lies at the Z offset `z(c, r, k)`, of the colour of
/// the plane; `planes` planes.
fn sparse_grid(columns: u32, rows: u32, planes: u32, z: impl Fn(u32, u32, u32) -> f64) -> Instance {
    let tile = (32, 32);
    let mut image = Instance::volume(1, (columns * 32, rows * 32), tile);
    image.full = false;
    image.planes = planes;
    image.optical_paths = vec!["1"];
    let mut pixels = Vec::new();
    for k in 0..planes {
        for r in 0..rows {
            for c in 0..columns {
                pixels.extend_from_slice(&tile_rgb(
                    tile,
                    [60 * k as u8 + 10, c as u8 * 10, r as u8 * 10],
                ));
                image.per_frame.push(Frame {
                    column: i64::from(c) * 32,
                    row: i64::from(r) * 32,
                    z: Some(z(c, r, k)),
                    path: None,
                });
            }
        }
    }
    image.frames = columns * rows * planes;
    image.pixels = Pixels::Native(pixels);
    image
}

#[test]
fn a_focus_map_is_one_focal_plane() {
    // Each tile at its own height, each place scanned once.
    let dir = tempfile::tempdir().unwrap();
    let image = sparse_grid(6, 4, 1, |c, r, _| f64::from(c * 7 + r * 3) * 0.37);
    let path = image.write(dir.path());
    assert_eq!(claim(&path), Claim::Fallback);
    let opened = open(&path).unwrap();
    assert_eq!(opened.source.focal_planes(), 1);
    let mut out = vec![0u8; 6 * 32 * 4 * 32 * 4];
    opened
        .source
        .read_region_into(
            Region {
                x: 0,
                y: 0,
                level: 0,
                width: 192,
                height: 128,
            },
            AlphaMode::Straight,
            &mut out,
        )
        .unwrap();
    for r in 0..4usize {
        for c in 0..6usize {
            let at = ((r * 32 + 16) * 192 + c * 32 + 16) * 4;
            assert_eq!(
                &out[at..at + 4],
                &[10, c as u8 * 10, r as u8 * 10, 255],
                "tile ({c}, {r})"
            );
        }
    }
    assert_eq!(opened.property_map.get("dicom.focal-planes"), None);
}

#[test]
fn stacks_scanned_over_a_focus_map_are_numbered_planes() {
    // Three planes 1.5 µm apart around heights of their own at each tile:
    // the Z offsets do not line up, the order at each place does.
    let dir = tempfile::tempdir().unwrap();
    let image = sparse_grid(8, 2, 3, |c, r, k| {
        f64::from(c * 13 + r * 4) * 0.9 + f64::from(k) * 1.5
    });
    let path = image.write(dir.path());
    assert_eq!(claim(&path), Claim::Own);
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!((wsi.focal_planes(), wsi.focal_plane()), (3, 1));
    for k in 0..3u32 {
        wsi.set_focal_plane(k).unwrap();
        assert_eq!(
            wsi.property(&format!("dicom.focal-plane[{k}].z-offset-um")),
            None
        );
        for (c, r) in [(0u32, 0u32), (7, 1), (3, 0), (5, 1)] {
            assert_eq!(
                pixel(&wsi, 0, i64::from(c) * 32 + 20, i64::from(r) * 32 + 20),
                [60 * k as u8 + 10, c as u8 * 10, r as u8 * 10, 255],
                "plane {k} tile ({c}, {r})"
            );
        }
    }
    // One that lines up is planes with their Z offsets.
    let dir = tempfile::tempdir().unwrap();
    let image = sparse_grid(8, 2, 3, |_, _, k| f64::from(k) * 1.5 - 1.5);
    let path = image.write(dir.path());
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!((wsi.focal_planes(), wsi.focal_plane()), (3, 1));
    assert_eq!(
        wsi.property("dicom.focal-plane[0].z-offset-um"),
        Some("-1.5")
    );
    wsi.set_focal_plane(2).unwrap();
    assert_eq!(pixel(&wsi, 0, 7 * 32 + 5, 20), [130, 70, 0, 255]);
}

#[test]
fn planes_the_file_does_not_tell_apart_are_numbered() {
    let dir = tempfile::tempdir().unwrap();
    let tile = (64, 64);
    let frames = full_frames((64, 64), tile, 3, 1, |c, r, z, _| {
        tile_rgb(tile, colour(c, r, z, 0))
    });
    let mut image = Instance::volume(1, (64, 64), tile);
    image.planes = 3;
    image.spacing = Some(0.001);
    image.frames = 3;
    image.pixels = Pixels::Native(frames.concat());
    // The frames all claim the same Z offset.
    for _ in 0..3 {
        image.per_frame.push(Frame {
            column: 0,
            row: 0,
            z: Some(2.0),
            path: None,
        });
    }
    let path = image.write(dir.path());
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!((wsi.focal_planes(), wsi.focal_plane()), (3, 1));
    for plane in 0..3u32 {
        wsi.set_focal_plane(plane).unwrap();
        let [r, g, b] = colour(0, 0, plane, 0);
        assert_eq!(pixel(&wsi, 0, 10, 10), [r, g, b, 255], "plane {plane}");
        assert_eq!(
            wsi.property(&format!("dicom.focal-plane[{plane}].z-offset-um")),
            None
        );
    }
}

#[test]
fn stacks_eov_cannot_decode_are_left_to_openslide() {
    // A focal stack in JPEG-LS: OpenSlide is asked first; eov's reader
    // says what it lacks when OpenSlide refuses.
    let dir = tempfile::tempdir().unwrap();
    let mut instances = three_plane_series(false);
    instances[0].syntax = JPEG_LS;
    let paths = write_all(dir.path(), &instances);
    for path in &paths {
        assert_eq!(claim(path), Claim::Fallback, "{}", path.display());
    }
    match open(&paths[0]) {
        Err(Error::Unsupported(message)) => assert!(message.contains("JPEG-LS"), "{message}"),
        other => panic!("{:?}", other.err()),
    }
    let error = WsiFile::open(&paths[0]).unwrap_err();
    assert!(error.to_string().contains("JPEG-LS"), "{error}");
}

/// The whole of level `level` of `wsi` (through `read`), straight alpha.
fn level_pixels(wsi: &WsiFile, level: u32) -> (u32, u32, Vec<u8>) {
    let size = &wsi.properties().levels[level as usize];
    let (width, height) = (size.width as u32, size.height as u32);
    let pixels = wsi
        .read_region_with(0, 0, level, width, height, AlphaMode::Straight)
        .unwrap();
    (width, height, pixels)
}

#[test]
fn sparse_and_concatenated_series_match_openslide() {
    // Single-plane series that both readers take (OpenSlide first): the
    // same pixels, missing tiles included.
    let tile = (256, 256);
    let size = (700, 520);
    let gradient = |c: u32, r: u32| {
        let mut rgb = Vec::with_capacity(256 * 256 * 3);
        for y in 0..256u32 {
            for x in 0..256u32 {
                rgb.extend_from_slice(&[
                    ((c * 256 + x) / 4) as u8,
                    ((r * 256 + y) / 3) as u8,
                    (c * 60 + r * 20 + x / 8) as u8,
                ]);
            }
        }
        rgb
    };
    let mut series: Vec<(&str, Vec<Instance>)> = Vec::new();
    for (name, jpeg_frames_too) in [("uncompressed sparse", false), ("JPEG sparse", true)] {
        let mut image = Instance::volume(1, size, tile);
        image.full = false;
        image.optical_paths = vec!["1"];
        let mut pixels = Vec::new();
        let mut frames = Vec::new();
        for r in 0..3u32 {
            for c in 0..3u32 {
                if (c, r) == (1, 1) {
                    continue; // a gap
                }
                let rgb = gradient(c, r);
                pixels.extend_from_slice(&rgb);
                frames.push(jpeg(tile, &rgb));
                image.per_frame.push(Frame {
                    column: i64::from(c) * 256,
                    row: i64::from(r) * 256,
                    z: Some(0.0),
                    path: None,
                });
            }
        }
        image.frames = frames.len() as u32;
        if jpeg_frames_too {
            image.syntax = JPEG;
            image.photometric = "YBR_FULL_422";
            image.pixels = jpeg_frames(frames);
        } else {
            image.pixels = Pixels::Native(pixels);
        }
        series.push((name, vec![image]));
    }
    // One image in two files (a concatenation), full grid, JPEG.
    let frames = full_frames(size, tile, 1, 1, |c, r, _, _| jpeg(tile, &gradient(c, r)));
    let total = frames.len();
    let mut parts = Vec::new();
    for (number, range) in [(1u16, 0..4usize), (2, 4..total)] {
        let mut image = Instance::volume(u32::from(number), size, tile);
        image.syntax = JPEG;
        image.photometric = "YBR_FULL_422";
        image.frames = range.len() as u32;
        image.concatenation = Some((
            "1.2.826.0.1.3680043.10.77.31".into(),
            number,
            2,
            range.start as u32,
        ));
        image.pixels = jpeg_frames(frames[range].to_vec());
        parts.push(image);
    }
    series.push(("concatenation", parts));

    for (name, instances) in &series {
        let dir = tempfile::tempdir().unwrap();
        let paths = write_all(dir.path(), instances);
        assert_eq!(claim(&paths[0]), Claim::Fallback, "{name}");
        let theirs = WsiFile::open(&paths[0]).unwrap();
        assert!(
            theirs.properties().quickhash1.is_some(),
            "{name}: OpenSlide reads it"
        );
        let mine = open(&paths[0]).unwrap();
        assert_eq!(mine.properties.width, theirs.properties().width);
        let (width, height, reference) = level_pixels(&theirs, 0);
        let mut pixels = vec![0u8; reference.len()];
        mine.source
            .read_region_into(
                Region {
                    x: 0,
                    y: 0,
                    level: 0,
                    width,
                    height,
                },
                AlphaMode::Straight,
                &mut pixels,
            )
            .unwrap();
        let mut compared = 0u64;
        let mut missing = 0u64;
        for (p, q) in pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(reference.as_chunks::<4>().0)
        {
            assert_eq!(p[3], q[3], "{name}: the same pixels have data");
            if p[3] == 0 {
                missing += 1;
            } else {
                compared += 1;
                for c in 0..3 {
                    assert!(p[c].abs_diff(q[c]) <= 4, "{name}: {p:?} vs {q:?}");
                }
            }
        }
        let expected_missing = if *name == "concatenation" {
            0
        } else {
            256 * 256
        };
        assert_eq!(missing, expected_missing, "{name}");
        assert!(compared > 100_000, "{name}");
    }
}

/// Random single-plane series (tile sizes, image sizes, `TILED_FULL`,
/// sparse with gaps, concatenated; JPEG or uncompressed), each read by
/// both readers: the same pixels everywhere. `EOV_DICOM_DIFF` is how many.
#[test]
#[ignore = "differential fuzz against OpenSlide, slow"]
fn random_series_match_openslide() {
    let cases: u32 = std::env::var("EOV_DICOM_DIFF")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(40);
    let mut seed = 0x9E37_79B9u32;
    let mut random = move |limit: u32| -> u32 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed % limit.max(1)
    };
    let mut compared_cases = 0;
    for case in 0..cases {
        let tile = ((16 + 16 * random(16)) as u16, (16 + 16 * random(16)) as u16);
        let size = (
            tile.0 as u32 * (1 + random(4)) - random(tile.0 as u32 - 1),
            tile.1 as u32 * (1 + random(4)) - random(tile.1 as u32 - 1),
        );
        let kind = random(4); // full, sparse, sparse with gaps, concatenation
        let encoded = random(2) == 0;
        let across = size.0.div_ceil(tile.0.into());
        let down = size.1.div_ceil(tile.1.into());
        let paint = |c: u32, r: u32| {
            let mut rgb = Vec::new();
            for y in 0..u32::from(tile.1) {
                for x in 0..u32::from(tile.0) {
                    rgb.extend_from_slice(&[
                        (c * 37 + x / 2) as u8,
                        (r * 53 + y / 2) as u8,
                        (c * 11 + r * 7 + (x + y) / 4) as u8,
                    ]);
                }
            }
            rgb
        };
        let mut image = Instance::volume(1, size, tile);
        image.full = kind == 0 || kind == 3;
        image.optical_paths = vec!["1"];
        let mut frames = Vec::new();
        for r in 0..down {
            for c in 0..across {
                if kind == 2 && random(5) == 0 {
                    continue;
                }
                let rgb = paint(c, r);
                frames.push((c, r, if encoded { jpeg(tile, &rgb) } else { rgb }));
            }
        }
        if frames.is_empty() {
            continue;
        }
        if kind == 1 || kind == 2 {
            for (c, r, _) in &frames {
                image.per_frame.push(Frame {
                    column: i64::from(*c) * i64::from(tile.0),
                    row: i64::from(*r) * i64::from(tile.1),
                    z: Some(0.0),
                    path: None,
                });
            }
        }
        if kind == 3 {
            let total = frames.len();
            let cut = 1 + random(total as u32) as usize;
            let data = frames.iter().map(|(_, _, f)| f.clone()).collect::<Vec<_>>();
            let mut parts = Vec::new();
            if cut < total {
                parts.push((1u16, 0..cut));
                parts.push((2, cut..total));
            } else {
                parts.push((1, 0..total));
            }
            let count = parts.len() as u16;
            let dir = tempfile::tempdir().unwrap();
            for (number, range) in parts {
                let mut part = image.clone();
                part.number = u32::from(number);
                part.concatenation = (count > 1).then(|| {
                    (
                        "1.2.826.0.1.3680043.10.77.41".into(),
                        number,
                        count,
                        range.start as u32,
                    )
                });
                part.frames = range.len() as u32;
                let piece = data[range].to_vec();
                set_pixels(&mut part, piece, encoded);
                part.write(dir.path());
            }
            compare(dir.path(), case, encoded, size, &mut compared_cases);
            continue;
        }
        image.frames = frames.len() as u32;
        set_pixels(
            &mut image,
            frames.into_iter().map(|(_, _, f)| f).collect(),
            encoded,
        );
        let dir = tempfile::tempdir().unwrap();
        image.write(dir.path());
        compare(dir.path(), case, encoded, size, &mut compared_cases);
    }
    eprintln!("{compared_cases} of {cases} cases compared");
    assert!(compared_cases * 2 > cases);

    fn set_pixels(image: &mut Instance, frames: Vec<Vec<u8>>, encoded: bool) {
        if encoded {
            image.syntax = JPEG;
            image.photometric = "YBR_FULL_422";
            image.pixels = jpeg_frames(frames);
        } else {
            image.syntax = EXPLICIT;
            image.pixels = Pixels::Native(frames.concat());
        }
    }

    fn compare(dir: &Path, case: u32, encoded: bool, size: (u32, u32), compared: &mut u32) {
        // Any file of the series will do; the smallest name.
        let path = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .min()
            .unwrap();
        assert_eq!(claim(&path), Claim::Fallback);
        let theirs = WsiFile::open(&path).unwrap_or_else(|error| panic!("case {case}: {error}"));
        if theirs.properties().quickhash1.is_none() {
            return; // OpenSlide refused: not a case to compare
        }
        let mine = open(&path).unwrap();
        assert_eq!(
            (mine.properties.width, mine.properties.height),
            (theirs.properties().width, theirs.properties().height),
            "case {case}"
        );
        let (width, height, reference) = level_pixels(&theirs, 0);
        assert_eq!((width, height), size);
        let mut pixels = vec![0u8; reference.len()];
        mine.source
            .read_region_into(
                Region {
                    x: 0,
                    y: 0,
                    level: 0,
                    width,
                    height,
                },
                AlphaMode::Straight,
                &mut pixels,
            )
            .unwrap();
        for (index, (p, q)) in pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(reference.as_chunks::<4>().0)
            .enumerate()
        {
            let same = p[3] == q[3] && (p[3] == 0 || (0..3).all(|c| p[c].abs_diff(q[c]) <= 6));
            assert!(
                same,
                "case {case} (encoded {encoded}) pixel {}x{}: {p:?} vs {q:?}",
                index as u32 % width,
                index as u32 / width
            );
        }
        *compared += 1;
    }
}

#[test]
fn what_openslide_cannot_show_is_read_here() {
    // Frames off the tile grid: OpenSlide opens the image but reads none of
    // it.
    let dir = tempfile::tempdir().unwrap();
    let tile = (64, 64);
    let mut unaligned = Instance::volume(1, (200, 100), tile);
    unaligned.full = false;
    unaligned.optical_paths = vec!["1"];
    let mut pixels = Vec::new();
    for (column, row, rgb) in [(10i64, 5i64, [200u8, 0, 0]), (100, 20, [0, 200, 0])] {
        pixels.extend_from_slice(&tile_rgb(tile, rgb));
        unaligned.per_frame.push(Frame {
            column,
            row,
            z: Some(0.0),
            path: None,
        });
    }
    unaligned.frames = 2;
    unaligned.pixels = Pixels::Native(pixels);
    let path = unaligned.write(dir.path());
    assert_eq!(claim(&path), Claim::Own);
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.focal_planes(), 1);
    for (x, y, expected) in [
        (10, 5, Some([200u8, 0, 0])),
        (73, 68, Some([200, 0, 0])),
        (74, 68, None),
        (9, 5, None),
        (100, 20, Some([0, 200, 0])),
        (163, 83, Some([0, 200, 0])),
        (164, 83, None),
        (100, 19, None),
    ] {
        let expected = expected.map_or([0; 4], |[r, g, b]| [r, g, b, 255]);
        assert_eq!(pixel(&wsi, 0, x, y), expected, "({x}, {y})");
    }
    // Aligned frames are OpenSlide's.
    let dir = tempfile::tempdir().unwrap();
    let mut aligned = unaligned.clone();
    aligned.per_frame[0].column = 0;
    aligned.per_frame[0].row = 64;
    aligned.per_frame[1].column = 64;
    aligned.per_frame[1].row = 0;
    let path = aligned.write(dir.path());
    assert_eq!(claim(&path), Claim::Fallback);
    let theirs = WsiFile::open(&path).unwrap();
    assert!(theirs.property_map().contains_key("openslide.quickhash-1"));

    // Two images of one size that are not parts of a concatenation, of one
    // focal plane: OpenSlide refuses, the first covers the other here.
    let dir = tempfile::tempdir().unwrap();
    for (number, rgb) in [(1u32, [10u8, 200, 30]), (2, [200, 10, 30])] {
        let mut image = Instance::volume(number, (64, 64), tile);
        image.pixels = Pixels::Native(tile_rgb(tile, rgb));
        image.write(dir.path());
    }
    let path = dir.path().join("i002.dcm");
    assert_eq!(claim(&path), Claim::Fallback);
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.focal_planes(), 1);
    assert_eq!(pixel(&wsi, 0, 5, 5), [10, 200, 30, 255]);
}
