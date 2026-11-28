//! Tests of the LIF reader, on LIF files written by the tests themselves.
//!
//! The real-sample checks at the end are ignored: set `EOV_LIF_SAMPLES` to
//! a directory that holds `PR2729_frameOrderCombinedScanTypes.lif` and
//! `Project007.lif` (and `EOV_LIF_OUT` to a directory for the overview
//! PNGs), then run them with `--ignored`.

use super::*;
use crate::WsiFile;
use crate::channels::SampleType;
use crate::formats::raster::{LevelRect, Plane};
use crate::ome_tiff::tiff::PositionalFile;
use std::collections::HashMap;
use std::path::PathBuf;

/// A dimension of a test image's samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Axis {
    X,
    Y,
    C,
    Z,
    T,
    M,
    L,
}

/// The indices of a sample.
#[derive(Debug, Clone, Copy, Default)]
struct At {
    x: u64,
    y: u64,
    c: u64,
    z: u64,
    t: u64,
    m: u64,
    l: u64,
}

/// A test image: its geometry, how its samples are laid out, and the XML
/// that describes it.
#[derive(Clone)]
struct TestImage {
    name: String,
    width: u64,
    height: u64,
    channels: u64,
    z: u64,
    t: u64,
    tiles: u64,
    lambdas: u64,
    /// Axes from the fastest to the slowest.
    order: Vec<Axis>,
    bytes: u64,
    data_type: u32,
    bits: u32,
    luts: Vec<String>,
    tags: Vec<u32>,
    dyes: Vec<String>,
    /// Metres per pixel.
    pixel_m: f64,
    /// `TileScanInfo` contents (`<Tile …/>` elements) and its attributes.
    tile_scan: Option<(String, String)>,
    /// More XML inside `<Image>`.
    extra: String,
    /// Samples, when not computed.
    data: Option<Vec<u8>>,
}

impl TestImage {
    fn new(name: &str, width: u64, height: u64) -> Self {
        Self {
            name: name.into(),
            width,
            height,
            channels: 1,
            z: 1,
            t: 1,
            tiles: 1,
            lambdas: 1,
            order: vec![
                Axis::X,
                Axis::Y,
                Axis::C,
                Axis::Z,
                Axis::T,
                Axis::M,
                Axis::L,
            ],
            bytes: 1,
            data_type: 0,
            bits: 8,
            luts: Vec::new(),
            tags: Vec::new(),
            dyes: Vec::new(),
            pixel_m: 0.5e-6,
            tile_scan: None,
            extra: String::new(),
            data: None,
        }
    }

    fn count(&self, axis: Axis) -> u64 {
        match axis {
            Axis::X => self.width,
            Axis::Y => self.height,
            Axis::C => self.channels,
            Axis::Z => self.z,
            Axis::T => self.t,
            Axis::M => self.tiles,
            Axis::L => self.lambdas,
        }
    }

    /// The byte increment of each axis.
    fn incs(&self) -> HashMap<Axis, u64> {
        let mut incs = HashMap::new();
        let mut inc = self.bytes;
        for &axis in &self.order {
            incs.insert(axis, inc);
            inc *= self.count(axis);
        }
        incs
    }

    fn total_bytes(&self) -> u64 {
        self.order.iter().map(|&a| self.count(a)).product::<u64>() * self.bytes
    }

    /// The samples, `value(at)` little-endian at each sample's place.
    fn fill(&mut self, value: impl Fn(At) -> u64) -> &mut Self {
        let incs = self.incs();
        let mut data = vec![0u8; self.total_bytes() as usize];
        let n = |axis| self.count(axis);
        for l in 0..n(Axis::L) {
            for m in 0..n(Axis::M) {
                for t in 0..n(Axis::T) {
                    for z in 0..n(Axis::Z) {
                        for c in 0..n(Axis::C) {
                            for y in 0..n(Axis::Y) {
                                for x in 0..n(Axis::X) {
                                    let at = At {
                                        x,
                                        y,
                                        c,
                                        z,
                                        t,
                                        m,
                                        l,
                                    };
                                    let offset = x * incs[&Axis::X]
                                        + y * incs[&Axis::Y]
                                        + c * incs[&Axis::C]
                                        + z * incs[&Axis::Z]
                                        + t * incs[&Axis::T]
                                        + m * incs[&Axis::M]
                                        + l * incs[&Axis::L];
                                    let bytes = value(at).to_le_bytes();
                                    let offset = offset as usize;
                                    data[offset..offset + self.bytes as usize]
                                        .copy_from_slice(&bytes[..self.bytes as usize]);
                                }
                            }
                        }
                    }
                }
            }
        }
        self.data = Some(data);
        self
    }

    fn xml(&self, memory_id: &str) -> String {
        let incs = self.incs();
        let mut channels = String::new();
        for c in 0..self.channels {
            let lut = self.luts.get(c as usize).map_or("Gray", String::as_str);
            let tag = self.tags.get(c as usize).copied().unwrap_or(0);
            let dye = self
                .dyes
                .get(c as usize)
                .map(|dye| {
                    format!(
                        "<ChannelProperty><Key>DyeName</Key><Value>{dye}</Value></ChannelProperty>\
                         <ChannelProperty><Key>DetectorName</Key><Value>HyD {c}</Value></ChannelProperty>"
                    )
                })
                .unwrap_or_default();
            channels.push_str(&format!(
                "<ChannelDescription DataType=\"{}\" ChannelTag=\"{tag}\" Resolution=\"{}\" \
                 NameOfMeasuredQuantity=\"\" Min=\"0.000000e+000\" Max=\"2.550000e+002\" Unit=\"\" \
                 LUTName=\"{lut}\" IsLUTInverted=\"0\" BytesInc=\"{}\" BitInc=\"0\">{dye}</ChannelDescription>",
                self.data_type,
                self.bits,
                c * incs[&Axis::C]
            ));
        }
        let mut dimensions = String::new();
        let mut dimension = |id: u32, axis: Axis, origin: &str, length: f64, unit: &str| {
            dimensions.push_str(&format!(
                "<DimensionDescription DimID=\"{id}\" NumberOfElements=\"{}\" Origin=\"{origin}\" \
                 Length=\"{length:e}\" Unit=\"{unit}\" BitInc=\"0\" BytesInc=\"{}\"/>",
                self.count(axis),
                incs[&axis]
            ));
        };
        dimension(1, Axis::X, "0", (self.width - 1) as f64 * self.pixel_m, "m");
        dimension(
            2,
            Axis::Y,
            "0",
            (self.height - 1) as f64 * self.pixel_m,
            "m",
        );
        if self.z > 1 {
            dimension(3, Axis::Z, "0", (self.z - 1) as f64 * 2e-6, "m");
        }
        if self.t > 1 {
            dimension(4, Axis::T, "0", (self.t - 1) as f64 * 1.5, "s");
        }
        if self.lambdas > 1 {
            dimension(
                5,
                Axis::L,
                "5.0e-007",
                (self.lambdas - 1) as f64 * 10e-9,
                "m",
            );
        }
        if self.tiles > 1 {
            dimension(10, Axis::M, "0", (self.tiles - 1) as f64, "");
        }
        let tile_scan = self
            .tile_scan
            .as_ref()
            .map(|(tiles, attributes)| {
                format!(
                    "<Attachment Name=\"TileScanInfo\" Application=\"LAS AF\" {attributes}>{tiles}</Attachment>"
                )
            })
            .unwrap_or_default();
        format!(
            "<Element Name=\"{}\" Visibility=\"1\"><Data><Image TextDescription=\"\">{tile_scan}\
             <ImageDescription><Channels>{channels}</Channels><Dimensions>{dimensions}</Dimensions>\
             </ImageDescription>{}</Image></Data><Memory Size=\"{}\" MemoryBlockID=\"{memory_id}\"/>\
             <Children/></Element>",
            self.name,
            self.extra,
            self.total_bytes()
        )
    }
}

/// A LIF file of `images`, below a project element, with memory blocks of
/// `wide` (64-bit) sizes or 32-bit ones.
fn lif_bytes(images: &[TestImage], version: u32) -> Vec<u8> {
    let mut xml = format!(
        "<LMSDataContainerHeader Version=\"{version}\"><Element Name=\"project.lif\" Visibility=\"1\">\
         <Data><Experiment IsSavedFlag=\"0\"/></Data><Memory Size=\"0\" MemoryBlockID=\"MemBlock_1\"/><Children>"
    );
    for (index, image) in images.iter().enumerate() {
        xml.push_str(&image.xml(&format!("MemBlock_{}", index + 2)));
    }
    xml.push_str("</Children></Element></LMSDataContainerHeader>");
    let mut file = header_block(&xml);
    file.extend(memory_block("MemBlock_1", &[], version));
    for (index, image) in images.iter().enumerate() {
        let data = image
            .data
            .clone()
            .unwrap_or_else(|| vec![0; image.total_bytes() as usize]);
        file.extend(memory_block(
            &format!("MemBlock_{}", index + 2),
            &data,
            version,
        ));
    }
    file
}

fn utf16(text: &str) -> Vec<u8> {
    text.encode_utf16().flat_map(u16::to_le_bytes).collect()
}

fn header_block(xml: &str) -> Vec<u8> {
    let text = utf16(xml);
    let units = (text.len() / 2) as u32;
    let mut block = Vec::new();
    block.extend(0x70u32.to_le_bytes());
    block.extend((1 + 4 + text.len() as u32).to_le_bytes());
    block.push(0x2A);
    block.extend(units.to_le_bytes());
    block.extend(text);
    block
}

fn memory_block(id: &str, data: &[u8], version: u32) -> Vec<u8> {
    let id_text = utf16(id);
    let size_bytes = if version == 1 { 4 } else { 8 };
    let mut block = Vec::new();
    block.extend(0x70u32.to_le_bytes());
    block.extend((1 + size_bytes + 1 + 4 + id_text.len() as u32).to_le_bytes());
    block.push(0x2A);
    if version == 1 {
        block.extend((data.len() as u32).to_le_bytes());
    } else {
        block.extend((data.len() as u64).to_le_bytes());
    }
    block.push(0x2A);
    block.extend(((id_text.len() / 2) as u32).to_le_bytes());
    block.extend(id_text);
    block.extend_from_slice(data);
    block
}

fn write(dir: &tempfile::TempDir, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Reads `rect` of one channel through the slide's reader.
fn channel_values(
    slide: &RasterSlide,
    level: u32,
    plane: Plane,
    channel: u32,
    rect: LevelRect,
) -> Vec<u64> {
    let bytes = match &slide.kind {
        RasterKind::Channels { sample_type, .. } => sample_type.bytes(),
        RasterKind::Rgb => panic!("not a channel slide"),
    };
    let mut out = vec![0u8; rect.pixels() * bytes];
    slide
        .reader
        .read_channel(level, plane, channel, rect, &mut out)
        .unwrap();
    out.chunks_exact(bytes)
        .map(|b| match bytes {
            1 => u64::from(b[0]),
            2 => u64::from(u16::from_ne_bytes([b[0], b[1]])),
            4 => u64::from(u32::from_ne_bytes([b[0], b[1], b[2], b[3]])),
            _ => unreachable!(),
        })
        .collect()
}

fn rect(x: u64, y: u64, width: u32, height: u32) -> LevelRect {
    LevelRect {
        x,
        y,
        width,
        height,
    }
}

fn plane(z: u32, t: u32) -> Plane {
    Plane { z, t }
}

#[test]
fn claims_files_that_start_like_lif() {
    let dir = tempfile::tempdir().unwrap();
    let mut image = TestImage::new("one", 8, 4);
    image.fill(|at| at.x);
    let lif = write(&dir, "a.lif", &lif_bytes(&[image], 2));
    assert_eq!(claim(&lif), Claim::Own);
    let other = write(
        &dir,
        "b.lif",
        b"<?xml version=\"1.0\"?> not a LIF file at all",
    );
    assert_eq!(claim(&other), Claim::No);
    let short = write(&dir, "c.lif", &[0x70, 0, 0, 0, 1, 0, 0, 0, 0x2A]);
    assert_eq!(claim(&short), Claim::No);
    assert_eq!(claim(&dir.path().join("missing.lif")), Claim::No);
    assert!(matches!(
        crate::formats::claimed(&lif),
        Some((format, Claim::Own)) if format.name == "Leica LIF"
    ));
}

/// Two 12-bit channels, three focal planes and two time points, in the
/// order X, Y, C, Z, T.
fn stack_image() -> TestImage {
    let mut image = TestImage::new("Series001", 70, 50);
    image.channels = 2;
    image.z = 3;
    image.t = 2;
    image.bytes = 2;
    image.bits = 12;
    image.luts = vec!["Green".into(), "Magenta".into()];
    image.dyes = vec!["Leica/ALEXA 488".into(), "Leica/DAPI (dsDNA bound)".into()];
    image.pixel_m = 0.25e-6;
    image.extra = "<TimeStampList NumberOfTimeStamps=\"2\">1d87423aac1e1e0 1d87423abc98de0 </TimeStampList>\
        <Attachment Name=\"HardwareSetting\" Application=\"LAS AF\" Software=\"LAS X 4.4\" SystemTypeName=\"STELLARIS 5\">\
        <ATLConfocalSettingDefinition Magnification=\"63\" ObjectiveName=\"HC PL APO   63x/1.30 GLYC \" \
        NumericalAperture=\"1.3\" Immersion=\"GLYC\" MicroscopeModel=\"DMi8\"/></Attachment>"
        .into();
    image.fill(|at| (at.x + 100 * at.y + 1000 * at.c + 300 * at.z + 2000 * at.t) % 4096);
    image
}

#[test]
fn opens_channels_focal_planes_and_time_points() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(&dir, "stack.lif", &lif_bytes(&[stack_image()], 2));
    let slide = open_image(&path, None).unwrap();
    assert_eq!(slide.vendor, "leica-lif");
    assert_eq!((slide.focal_planes, slide.time_points), (3, 2));
    assert_eq!(slide.initial_focal_plane, 1);
    assert_eq!(slide.levels.len(), 1);
    assert_eq!((slide.levels[0].width, slide.levels[0].height), (70, 50));
    let mpp = slide.mpp_x.unwrap();
    assert!((mpp - 0.25).abs() < 1e-9, "{mpp}");
    assert_eq!(slide.objective_power, Some(63.0));
    assert_eq!(slide.scan_date.as_deref(), Some("2022-05-30 12:49:14 UTC"));
    match &slide.kind {
        RasterKind::Channels {
            channels,
            sample_type,
            significant_bits,
        } => {
            assert_eq!(*sample_type, SampleType::U16);
            assert_eq!(*significant_bits, Some(12));
            assert_eq!(channels[0].name, "ALEXA 488");
            assert_eq!(channels[0].color, Some([0, 255, 0]));
            assert_eq!(channels[1].name, "DAPI (dsDNA bound)");
            assert_eq!(channels[1].color, Some([255, 0, 255]));
        }
        RasterKind::Rgb => panic!("expected channels"),
    }
    let expected = |x: u64, y: u64, c: u64, z: u64, t: u64| {
        (x + 100 * y + 1000 * c + 300 * z + 2000 * t) % 4096
    };
    for (c, z, t) in [(0, 0, 0), (1, 2, 1), (0, 1, 1), (1, 0, 0)] {
        let values = channel_values(&slide, 0, plane(z, t), c, rect(60, 40, 10, 10));
        for (i, value) in values.iter().enumerate() {
            let (x, y) = (60 + i as u64 % 10, 40 + i as u64 / 10);
            assert_eq!(
                *value,
                expected(x, y, u64::from(c), u64::from(z), u64::from(t)),
                "c {c} z {z} t {t} at {x}, {y}"
            );
        }
    }
    let properties = &slide.properties;
    assert_eq!(properties["lif.image-count"], "1");
    assert_eq!(properties["lif.image.name"], "Series001");
    assert_eq!(properties["lif.image[0].size"], "70 x 50");
    assert_eq!(properties["lif.image[0].focal-planes"], "3");
    assert_eq!(properties["lif.channel[1].dye"], "DAPI (dsDNA bound)");
    assert_eq!(properties["lif.channel[0].detector"], "HyD 0");
    assert_eq!(properties["lif.objective"], "HC PL APO 63x/1.30 GLYC");
    assert_eq!(properties["lif.system"], "STELLARIS 5");
    assert_eq!(properties["lif.image.z-step"], "2 µm");
    assert_eq!(properties["lif.image.time-interval"], "1.5 s");
    assert_eq!(properties["lif.image.bits"], "12 of 16 (U16)");

    // Through eov's slide API.
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.property("openslide.vendor"), Some("leica-lif"));
    assert_eq!(wsi.focal_planes(), 3);
    assert_eq!(wsi.time_points(), 2);
    let set = wsi.channels().unwrap();
    assert_eq!(set.len(), 2);
    assert!(set.channels[0].stats.samples > 0);
    let pixels = wsi.read_region(0, 0, 0, 70, 50).unwrap();
    assert_eq!(pixels.len(), 70 * 50 * 4);
}

#[test]
fn colour_camera_images_are_rgb() {
    let dir = tempfile::tempdir().unwrap();
    // Interleaved, blue first in each pixel: the tags and increments say
    // which byte is which.
    let mut image = TestImage::new("Color", 600, 20);
    image.channels = 3;
    image.order = vec![
        Axis::C,
        Axis::X,
        Axis::Y,
        Axis::Z,
        Axis::T,
        Axis::M,
        Axis::L,
    ];
    image.luts = vec!["Blue".into(), "Green".into(), "Red".into()];
    image.tags = vec![3, 2, 1];
    image.fill(|at| match at.c {
        0 => 10,         // blue
        1 => at.y,       // green
        _ => at.x % 256, // red
    });
    let path = write(&dir, "rgb.lif", &lif_bytes(&[image], 2));
    let slide = open_image(&path, None).unwrap();
    assert!(matches!(slide.kind, RasterKind::Rgb));
    assert_eq!(slide.levels.len(), 2, "600 px wide: one coarser level");
    let wsi = WsiFile::open(&path).unwrap();
    assert!(wsi.channels().is_none());
    let pixels = wsi.read_region(300, 7, 0, 2, 1).unwrap();
    assert_eq!(pixels, vec![44, 7, 10, 255, 45, 7, 10, 255]);
    // Level 1: 2 × 2 means.
    let coarse = wsi.read_region(0, 0, 1, 1, 1).unwrap();
    assert_eq!(
        coarse,
        vec![1, 1, 10, 255],
        "means of 0, 1 and 0, 1 (rounded)"
    );
}

#[test]
fn rgb_luts_are_colour_only_when_interleaved() {
    let dir = tempfile::tempdir().unwrap();
    let mut image = TestImage::new("Fluorescence", 32, 32);
    image.channels = 3;
    image.luts = vec!["Red".into(), "Green".into(), "Blue".into()];
    image.fill(|at| at.c * 50);
    let path = write(&dir, "planar.lif", &lif_bytes(&[image.clone()], 2));
    let slide = open_image(&path, None).unwrap();
    assert!(matches!(slide.kind, RasterKind::Channels { .. }));
    image.order = vec![
        Axis::C,
        Axis::X,
        Axis::Y,
        Axis::Z,
        Axis::T,
        Axis::M,
        Axis::L,
    ];
    image.fill(|at| at.c * 50);
    let path = write(&dir, "interleaved.lif", &lif_bytes(&[image], 2));
    let slide = open_image(&path, None).unwrap();
    assert!(matches!(slide.kind, RasterKind::Rgb));
}

/// Four 40 × 30 tiles at stage positions 36 and 27 pixels apart (10%
/// overlap), value `100 · tile + x`.
fn mosaic_image() -> TestImage {
    let mut image = TestImage::new("TileScan 1", 40, 30);
    image.tiles = 4;
    image.bytes = 2;
    image.bits = 16;
    image.pixel_m = 1e-6;
    let tile = |fx: u32, fy: u32| {
        format!(
            "<Tile FieldX=\"{fx}\" FieldY=\"{fy}\" PosX=\"{:.7}\" PosY=\"{:.7}\" PosZ=\"0\"/>",
            0.0105 + f64::from(fx) * 36e-6,
            0.0207 + f64::from(fy) * 27e-6
        )
    };
    image.tile_scan = Some((
        [tile(0, 0), tile(1, 0), tile(1, 1), tile(0, 1)].concat(),
        "FlipX=\"0\" FlipY=\"0\" SwapXY=\"0\"".into(),
    ));
    image.fill(|at| 100 * at.m + at.x);
    image
}

#[test]
fn tile_scans_are_assembled_at_their_stage_positions() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(&dir, "mosaic.lif", &lif_bytes(&[mosaic_image()], 2));
    let slide = open_image(&path, None).unwrap();
    assert_eq!((slide.levels[0].width, slide.levels[0].height), (76, 57));
    assert_eq!(slide.properties["lif.image.tiles"], "4");
    assert_eq!(
        slide.properties["lif.image.tile-placement"],
        "stage positions"
    );
    let row = |y: u64| channel_values(&slide, 0, plane(0, 0), 0, rect(0, y, 76, 1));
    // Row 0: tile 0 (x 0..40), tile 1 from x 36 over it.
    let top = row(0);
    assert_eq!(top[35], 35);
    assert_eq!(top[36], 100);
    assert_eq!(top[75], 139);
    // Row 40: tile 3 (at 0, 27) and tile 2 (at 36, 27); tile 3 is later,
    // so it covers tile 2 from 36 to 40.
    let bottom = row(40);
    assert_eq!(bottom[0], 300);
    assert_eq!(bottom[39], 339);
    assert_eq!(bottom[40], 204);
    // Row 28: tiles 0, 1 end at 30, tiles 2, 3 start at 27: 3 and 2 win.
    let middle = row(28);
    assert_eq!(middle[10], 310);
    assert_eq!(middle[50], 214);
}

#[test]
fn gaps_between_tiles_hold_no_data() {
    let dir = tempfile::tempdir().unwrap();
    let mut image = mosaic_image();
    image.tiles = 3;
    let tile = |fx: u32, fy: u32| {
        format!(
            "<Tile FieldX=\"{fx}\" FieldY=\"{fy}\" PosX=\"{:e}\" PosY=\"{:e}\"/>",
            f64::from(fx) * 50e-6,
            f64::from(fy) * 40e-6
        )
    };
    image.tile_scan = Some(([tile(0, 0), tile(1, 0), tile(0, 1)].concat(), String::new()));
    image.fill(|at| 1 + 100 * at.m + at.x);
    let path = write(&dir, "gaps.lif", &lif_bytes(&[image.clone()], 2));
    let slide = open_image(&path, None).unwrap();
    assert_eq!((slide.levels[0].width, slide.levels[0].height), (90, 70));
    let values = channel_values(&slide, 0, plane(0, 0), 0, rect(0, 10, 90, 1));
    assert_eq!(values[0], 1);
    assert_eq!(values[39], 40);
    assert!(values[40..50].iter().all(|&v| v == 0), "{values:?}");
    assert_eq!(values[50], 101);
    assert_eq!(values[89], 140);
    let values = channel_values(&slide, 0, plane(0, 0), 0, rect(0, 35, 90, 1));
    assert!(values.iter().all(|&v| v == 0), "{values:?}");
    let values = channel_values(&slide, 0, plane(0, 0), 0, rect(0, 50, 90, 1));
    assert_eq!(values[5], 206);
    assert_eq!(values[60], 0);

    // As a colour image, the gaps are transparent.
    image.channels = 3;
    image.bytes = 1;
    image.bits = 8;
    image.tags = vec![1, 2, 3];
    image.order = vec![
        Axis::C,
        Axis::X,
        Axis::Y,
        Axis::Z,
        Axis::T,
        Axis::M,
        Axis::L,
    ];
    image.fill(|_| 200);
    let path = write(&dir, "gaps-rgb.lif", &lif_bytes(&[image], 2));
    let slide = open_image(&path, None).unwrap();
    let mut out = vec![0u8; 90 * 4];
    slide
        .reader
        .read_rgb(0, plane(0, 0), rect(0, 50, 90, 1), &mut out)
        .unwrap();
    assert_eq!(&out[..4], [200, 200, 200, 255]);
    assert_eq!(&out[60 * 4..61 * 4], [0, 0, 0, 0]);
    let wsi = WsiFile::open(&path).unwrap();
    let composited = wsi.read_region(60, 50, 0, 1, 1).unwrap();
    assert_eq!(composited, vec![255, 255, 255, 255], "white background");
}

#[test]
fn without_positions_tiles_follow_the_scan_grid_or_a_row() {
    let dir = tempfile::tempdir().unwrap();
    let mut image = mosaic_image();
    let tile = |fx: u32, fy: u32| format!("<Tile FieldX=\"{fx}\" FieldY=\"{fy}\"/>");
    image.tile_scan = Some((
        [tile(0, 0), tile(1, 0), tile(1, 1), tile(0, 1)].concat(),
        String::new(),
    ));
    let path = write(&dir, "grid.lif", &lif_bytes(&[image.clone()], 2));
    let slide = open_image(&path, None).unwrap();
    assert_eq!((slide.levels[0].width, slide.levels[0].height), (80, 60));
    assert_eq!(slide.properties["lif.image.tile-placement"], "scan grid");
    let values = channel_values(&slide, 0, plane(0, 0), 0, rect(40, 30, 1, 1));
    assert_eq!(values, vec![200], "tile 2 is at field (1, 1)");

    image.tile_scan = None;
    let path = write(&dir, "row.lif", &lif_bytes(&[image], 2));
    let slide = open_image(&path, None).unwrap();
    assert_eq!((slide.levels[0].width, slide.levels[0].height), (160, 30));
    let values = channel_values(&slide, 0, plane(0, 0), 0, rect(121, 0, 1, 1));
    assert_eq!(values, vec![301]);
}

#[test]
fn coarser_levels_average_the_full_resolution() {
    let dir = tempfile::tempdir().unwrap();
    // 1100 × 900 pixels of value 2·x + y mod 251 (no simple pattern
    // survives the means by accident).
    let mut image = TestImage::new("Big", 1100, 900);
    image.bytes = 2;
    image.bits = 16;
    let value = |x: u64, y: u64| (x * x + 7 * y * y + 3 * x * y) % 60_000;
    image.fill(|at| value(at.x, at.y));
    let path = write(&dir, "big.lif", &lif_bytes(&[image], 2));
    let slide = open_image(&path, None).unwrap();
    let sizes: Vec<(u64, u64)> = slide.levels.iter().map(|l| (l.width, l.height)).collect();
    assert_eq!(sizes, vec![(1100, 900), (550, 450), (275, 225)]);
    assert_eq!(slide.levels[2].downsample, 4.0);
    let mean = |x0: u64, y0: u64, d: u64, rows: &[u64]| -> u64 {
        let mut sum = 0.0;
        let mut count = 0.0;
        for &dy in rows {
            for dx in 0..d {
                let (x, y) = (x0 + dx, y0 + dy);
                if x < 1100 && y < 900 {
                    sum += value(x, y) as f64;
                    count += 1.0;
                }
            }
        }
        (sum / count).round() as u64
    };
    // Level 2 is an exact 4 × 4 box filter.
    let values = channel_values(&slide, 2, plane(0, 0), 0, rect(270, 220, 5, 5));
    for (i, v) in values.iter().enumerate() {
        let (x, y) = (270 + i as u64 % 5, 220 + i as u64 / 5);
        assert_eq!(
            *v,
            mean(x * 4, y * 4, 4, &[0, 1, 2, 3]),
            "level 2 at {x}, {y}"
        );
    }
    let values = channel_values(&slide, 1, plane(0, 0), 0, rect(0, 0, 3, 1));
    assert_eq!(values[2], mean(4, 0, 2, &[0, 1]));
}

#[test]
fn strong_downsampling_reads_evenly_spaced_rows() {
    let dir = tempfile::tempdir().unwrap();
    let mut image = TestImage::new("Wide", 9000, 40);
    let value = |x: u64, y: u64| (x / 7 + 13 * y) % 256;
    image.fill(|at| value(at.x, at.y));
    let path = write(&dir, "wide.lif", &lif_bytes(&[image], 2));
    let slide = open_image(&path, None).unwrap();
    // 9000 → … → 282 (downsample 32).
    assert_eq!(slide.levels.len(), 6);
    assert_eq!(slide.levels[5].width, 282);
    assert_eq!(slide.levels[5].height, 2);
    // A level-5 pixel: every column of rows 4, 12, 20, 28 of its 32 × 32
    // block.
    let values = channel_values(&slide, 5, plane(0, 0), 0, rect(10, 0, 1, 1));
    let mut sum = 0.0;
    for y in [4u64, 12, 20, 28] {
        for x in 320..352u64 {
            sum += value(x, y) as f64;
        }
    }
    assert_eq!(values[0], (sum / 128.0).round() as u64);
    // The last row of the level: block rows 32..40 (8 of them, sampled at
    // 33, 35, 37, 39).
    let values = channel_values(&slide, 5, plane(0, 0), 0, rect(0, 1, 1, 1));
    let mut sum = 0.0;
    for y in [33u64, 35, 37, 39] {
        for x in 0..32u64 {
            sum += value(x, y) as f64;
        }
    }
    assert_eq!(values[0], (sum / 128.0).round() as u64);
}

#[test]
fn stage_flips_and_swaps_move_the_tiles() {
    let dir = tempfile::tempdir().unwrap();
    // Four 40 × 30 tiles 36 and 27 pixels apart along the stage axes.
    let with = |attributes: &str| {
        let mut image = mosaic_image();
        let (tiles, _) = image.tile_scan.clone().unwrap();
        image.tile_scan = Some((tiles, attributes.into()));
        image
    };
    let path = write(&dir, "flip.lif", &lif_bytes(&[with("FlipX=\"1\"")], 2));
    let slide = open_image(&path, None).unwrap();
    assert_eq!((slide.levels[0].width, slide.levels[0].height), (76, 57));
    let values = channel_values(&slide, 0, plane(0, 0), 0, rect(0, 0, 76, 1));
    // The tile at the larger PosX is now on the left.
    assert_eq!(values[0], 100);
    assert_eq!(values[39], 139);
    assert_eq!(values[40], 4);
    assert_eq!(values[75], 39);

    // Swapped axes: PosX moves tiles down, PosY to the right.
    let path = write(&dir, "swap.lif", &lif_bytes(&[with("SwapXY=\"1\"")], 2));
    let slide = open_image(&path, None).unwrap();
    assert_eq!((slide.levels[0].width, slide.levels[0].height), (67, 66));
    let values = channel_values(&slide, 0, plane(0, 0), 0, rect(0, 36, 10, 1));
    assert_eq!(values[5], 105);
}

#[test]
fn coarse_levels_fade_at_the_edges_of_fields() {
    let dir = tempfile::tempdir().unwrap();
    // Two 301-pixel wide fields, 399 pixels of gap between them.
    let mut image = TestImage::new("Fields", 301, 40);
    image.channels = 3;
    image.tags = vec![1, 2, 3];
    image.order = vec![
        Axis::C,
        Axis::X,
        Axis::Y,
        Axis::Z,
        Axis::T,
        Axis::M,
        Axis::L,
    ];
    image.tiles = 2;
    image.pixel_m = 1e-6;
    image.tile_scan = Some((
        "<Tile FieldX=\"0\" FieldY=\"0\" PosX=\"0.01\" PosY=\"0.02\"/>\
         <Tile FieldX=\"1\" FieldY=\"0\" PosX=\"0.0107\" PosY=\"0.02\"/>"
            .into(),
        String::new(),
    ));
    image.fill(|at| if at.m == 0 { 60 } else { 180 });
    let path = write(&dir, "fields.lif", &lif_bytes(&[image], 2));
    let slide = open_image(&path, None).unwrap();
    assert_eq!((slide.levels[0].width, slide.levels[0].height), (1001, 40));
    assert_eq!(slide.levels[1].width, 501);
    let mut out = vec![0u8; 501 * 20 * 4];
    slide
        .reader
        .read_rgb(1, plane(0, 0), rect(0, 0, 501, 20), &mut out)
        .unwrap();
    let pixel = |x: usize, y: usize| {
        let at = (y * 501 + x) * 4;
        [out[at], out[at + 1], out[at + 2], out[at + 3]]
    };
    assert_eq!(pixel(149, 3), [60, 60, 60, 255]);
    // Half of this block is in the field.
    assert_eq!(pixel(150, 3), [60, 60, 60, 128]);
    assert_eq!(pixel(151, 3), [0, 0, 0, 0]);
    assert_eq!(pixel(349, 3), [0, 0, 0, 0]);
    assert_eq!(pixel(350, 3), [180, 180, 180, 255]);
    // The last column is half outside the canvas: what is inside it is
    // covered.
    assert_eq!(pixel(500, 3), [180, 180, 180, 255]);
}

#[test]
fn float_means_leave_out_nan() {
    let dir = tempfile::tempdir().unwrap();
    let mut image = TestImage::new("NaN", 600, 4);
    image.bytes = 4;
    image.bits = 32;
    image.data_type = 1;
    image.fill(|at| {
        let value = if at.x == 10 { f32::NAN } else { at.x as f32 };
        u64::from(value.to_bits())
    });
    let path = write(&dir, "nan.lif", &lif_bytes(&[image], 2));
    let slide = open_image(&path, None).unwrap();
    let mut out = vec![0u8; 8];
    slide
        .reader
        .read_channel(1, plane(0, 0), 0, rect(5, 0, 2, 1), &mut out)
        .unwrap();
    // Columns 10 and 11: only 11 counts; 12 and 13: both.
    let values: Vec<f32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes(*b))
        .collect();
    assert_eq!(values, vec![11.0, 12.5]);
}

#[test]
fn the_largest_image_is_shown_and_every_image_is_listed() {
    let dir = tempfile::tempdir().unwrap();
    let mut small = TestImage::new("Small", 30, 30);
    small.fill(|_| 1);
    let mosaic = mosaic_image();
    let mut big = TestImage::new("Merged", 70, 56);
    big.fill(|_| 3);
    let mut line = TestImage::new("Line scan", 64, 1);
    line.fill(|_| 4);
    let mut xml_line = line.xml("MemBlock_5");
    // An XT line scan: no Y dimension.
    xml_line = xml_line.replace("DimID=\"2\"", "DimID=\"4\"");
    let mut file_xml =
        String::from("<LMSDataContainerHeader Version=\"2\"><Element Name=\"p\"><Data/><Children>");
    file_xml.push_str(&small.xml("MemBlock_2"));
    file_xml.push_str("<Element Name=\"Folder\"><Data/><Children>");
    file_xml.push_str(&mosaic.xml("MemBlock_3"));
    file_xml.push_str("</Children></Element>");
    file_xml.push_str(&big.xml("MemBlock_4"));
    file_xml.push_str(&xml_line);
    file_xml.push_str("</Children></Element></LMSDataContainerHeader>");
    let mut bytes = header_block(&file_xml);
    for (id, image) in [
        ("MemBlock_2", &small),
        ("MemBlock_3", &mosaic),
        ("MemBlock_4", &big),
        ("MemBlock_5", &line),
    ] {
        bytes.extend(memory_block(id, image.data.as_ref().unwrap(), 2));
    }
    let path = write(&dir, "project.lif", &bytes);
    let slide = open_image(&path, None).unwrap();
    let p = &slide.properties;
    // The mosaic (76 × 57 = 4332) beats the merged image (70 × 56 = 3920).
    assert_eq!(p["lif.image.name"], "Folder/TileScan 1");
    assert_eq!(p["lif.image.index"], "1");
    assert_eq!(p["lif.image-count"], "4");
    assert_eq!(p["lif.image[0].name"], "Small");
    assert_eq!(p["lif.image[0].size"], "30 x 30");
    assert_eq!(p["lif.image[1].tiles"], "4");
    assert_eq!(p["lif.image[2].size"], "70 x 56");
    assert!(
        p["lif.image[3].not-shown"].contains("line scan"),
        "{}",
        p["lif.image[3].not-shown"]
    );
    // Any image can be opened by index (tests only).
    let merged = open_image(&path, Some(2)).unwrap();
    assert_eq!(merged.levels[0].width, 70);
    let error = open_image(&path, Some(3)).err().unwrap();
    assert!(matches!(error, Error::Unsupported(_)), "{error}");
}

#[test]
fn files_of_version_1_have_32_bit_block_sizes() {
    let dir = tempfile::tempdir().unwrap();
    let mut image = TestImage::new("Old", 16, 16);
    image.fill(|at| at.x + at.y);
    let path = write(&dir, "old.lif", &lif_bytes(&[image], 1));
    let slide = open_image(&path, None).unwrap();
    assert_eq!(slide.properties["lif.version"], "1");
    let values = channel_values(&slide, 0, plane(0, 0), 0, rect(15, 15, 1, 1));
    assert_eq!(values, vec![30]);
}

#[test]
fn lambda_series_become_channels() {
    let dir = tempfile::tempdir().unwrap();
    let mut image = TestImage::new("Lambda", 8, 8);
    image.lambdas = 3;
    image.fill(|at| 10 * at.l + at.x);
    let path = write(&dir, "lambda.lif", &lif_bytes(&[image], 2));
    let slide = open_image(&path, None).unwrap();
    let RasterKind::Channels { channels, .. } = &slide.kind else {
        panic!("expected channels");
    };
    let names: Vec<&str> = channels.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "Channel 1 λ 500 nm",
            "Channel 1 λ 510 nm",
            "Channel 1 λ 520 nm"
        ]
    );
    assert_eq!(channels[2].emission_nm.map(f64::round), Some(520.0));
    let values = channel_values(&slide, 0, plane(0, 0), 2, rect(3, 0, 1, 1));
    assert_eq!(values, vec![23]);
}

#[test]
fn float_samples_are_read() {
    let dir = tempfile::tempdir().unwrap();
    let mut image = TestImage::new("Deconvolved", 600, 4);
    image.bytes = 4;
    image.bits = 32;
    image.data_type = 1;
    image.fill(|at| u64::from((at.x as f32 * 0.5).to_bits()));
    let path = write(&dir, "float.lif", &lif_bytes(&[image], 2));
    let slide = open_image(&path, None).unwrap();
    let RasterKind::Channels { sample_type, .. } = &slide.kind else {
        panic!("expected channels");
    };
    assert_eq!(*sample_type, SampleType::F32);
    let mut out = vec![0u8; 8];
    slide
        .reader
        .read_channel(1, plane(0, 0), 0, rect(5, 1, 2, 1), &mut out)
        .unwrap();
    let values: Vec<f32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes(*b))
        .collect();
    // Means of x = 10, 11 and 12, 13, halved.
    assert_eq!(values, vec![5.25, 6.25]);
}

#[test]
fn filetimes_become_utc_dates() {
    assert_eq!(
        filetime_text(132_983_885_544_940_000).as_deref(),
        Some("2022-05-30 12:49:14 UTC")
    );
    assert_eq!(
        filetime_text(132_000_000_000_000_000).as_deref(),
        Some("2019-04-17 18:40:00 UTC")
    );
    assert_eq!(filetime_text(116_444_736_000_000_000), None, "1970");
    assert_eq!(filetime_text(0), None);
    assert_eq!(filetime_text(u64::MAX), None);
}

#[test]
fn the_images_of_a_file_share_a_budget() {
    let dir = tempfile::tempdir().unwrap();
    // Seventeen mosaics of 65,536 one-pixel tiles: more than fits.
    let mosaics: Vec<TestImage> = (0..17)
        .map(|index| {
            let mut image = TestImage::new(&format!("Mosaic {index}"), 1, 1);
            image.tiles = 1 << 16;
            image.fill(|at| at.m % 251);
            image
        })
        .collect();
    let path = write(&dir, "tiles.lif", &lif_bytes(&mosaics, 2));
    let slide = open_image(&path, None).unwrap();
    let p = &slide.properties;
    assert_eq!(p["lif.image.name"], "Mosaic 0");
    assert_eq!(p["lif.image[0].size"], "65536 x 1");
    assert!(
        p["lif.image[16].not-shown"].contains("too many tiles"),
        "{}",
        p["lif.image[16].not-shown"]
    );
    // Sixty-five λ series of 1024 wavelengths.
    let series: Vec<TestImage> = (0..65)
        .map(|index| {
            let mut image = TestImage::new(&format!("Spectrum {index}"), 4, 1);
            image.lambdas = 1024;
            image.data = Some(vec![7; 4 * 1024]);
            image
        })
        .collect();
    let path = write(&dir, "spectra.lif", &lif_bytes(&series, 2));
    let slide = open_image(&path, None).unwrap();
    let p = &slide.properties;
    assert_eq!(p["lif.image[0].channels"], "1024");
    assert!(
        p["lif.image[64].not-shown"].contains("too many channels"),
        "{}",
        p["lif.image[64].not-shown"]
    );
}

#[test]
fn damaged_files_fail_with_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let good = lif_bytes(&[stack_image()], 2);
    let open_bytes = |name: &str, bytes: &[u8]| {
        let path = write(&dir, name, bytes);
        open_image(&path, None).err().map(|e| e.to_string())
    };
    // Cut inside the samples.
    let error = open_bytes("cut.lif", &good[..good.len() - 100]).unwrap();
    assert!(error.contains("the file ends early"), "{error}");
    // Cut inside the description.
    let error = open_bytes("cut-xml.lif", &good[..200]).unwrap();
    assert!(error.contains("past the end of the file"), "{error}");
    // Not XML.
    let error = open_bytes("garbage.lif", &header_block("this is not <xml")).unwrap();
    assert!(error.contains("XML"), "{error}");
    // Wrong root.
    let error = open_bytes("root.lif", &header_block("<OME/>")).unwrap();
    assert!(error.contains("LMSDataContainerHeader"), "{error}");
    // No images.
    let error = open_bytes(
        "empty.lif",
        &header_block("<LMSDataContainerHeader Version=\"2\"/>"),
    )
    .unwrap();
    assert!(error.contains("no images"), "{error}");
    // An increment that points far outside the block.
    let mut image = stack_image();
    let xml = image
        .xml("MemBlock_2")
        .replace("BytesInc=\"14000\"", "BytesInc=\"18446744073709551000\"");
    image.data = Some(vec![0; image.total_bytes() as usize]);
    let mut bytes = header_block(&format!(
        "<LMSDataContainerHeader Version=\"2\"><Element Name=\"p\"><Data/><Children>{xml}</Children></Element></LMSDataContainerHeader>"
    ));
    bytes.extend(memory_block("MemBlock_2", image.data.as_ref().unwrap(), 2));
    let error = open_bytes("increment.lif", &bytes).unwrap();
    assert!(
        error.contains("beyond") || error.contains("need"),
        "{error}"
    );
    // Absurd sizes.
    for (name, from, to) in [
        (
            "wide.lif",
            "NumberOfElements=\"70\"",
            "NumberOfElements=\"99999999999\"",
        ),
        (
            "zero.lif",
            "NumberOfElements=\"70\"",
            "NumberOfElements=\"0\"",
        ),
        (
            "planes.lif",
            "NumberOfElements=\"3\"",
            "NumberOfElements=\"4000000\"",
        ),
        ("bits.lif", "Resolution=\"12\"", "Resolution=\"7000\""),
        ("packed.lif", "BitInc=\"0\"", "BitInc=\"4\""),
    ] {
        let xml = stack_image().xml("MemBlock_2").replace(from, to);
        let mut bytes = header_block(&format!(
            "<LMSDataContainerHeader Version=\"2\"><Element Name=\"p\"><Data/><Children>{xml}</Children></Element></LMSDataContainerHeader>"
        ));
        bytes.extend(memory_block("MemBlock_2", &vec![0; 50_000], 2));
        assert!(open_bytes(name, &bytes).is_some(), "{name} opened");
    }
    // A byte order mark and padding around the XML do not matter.
    let padded = header_block("\u{feff}<LMSDataContainerHeader Version=\"2\"/>\0\0\n");
    let error = open_bytes("padded.lif", &padded).unwrap();
    assert!(error.contains("no images"), "{error}");
    // Deeply nested folders do not overflow anything.
    let mut deep = String::from("<LMSDataContainerHeader Version=\"2\">");
    for _ in 0..5000 {
        deep.push_str("<Element Name=\"f\"><Children>");
    }
    for _ in 0..5000 {
        deep.push_str("</Children></Element>");
    }
    deep.push_str("</LMSDataContainerHeader>");
    assert!(open_bytes("deep.lif", &header_block(&deep)).is_some());
}

#[test]
fn corrupted_files_never_panic() {
    let dir = tempfile::tempdir().unwrap();
    let mut mosaic = mosaic_image();
    mosaic.z = 2;
    mosaic.fill(|at| at.x + at.z);
    let good = lif_bytes(&[stack_image(), mosaic], 2);
    let xml_end = 13 + 2 * u32::from_le_bytes(good[9..13].try_into().unwrap()) as usize;
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let path = dir.path().join("fuzz.lif");
    // More rounds, when asked for: `EOV_FUZZ_ROUNDS=20000`.
    let rounds = std::env::var("EOV_FUZZ_ROUNDS")
        .ok()
        .and_then(|rounds| rounds.parse().ok())
        .unwrap_or(300u32);
    let mut opened = 0u32;
    for round in 0..rounds {
        let mut bytes = good.clone();
        for _ in 0..1 + next() % 4 {
            // Digits and quotes of the description, or block headers.
            let at = if round % 3 == 0 {
                xml_end + (next() as usize % (bytes.len() - xml_end)).min(200)
            } else {
                13 + (next() as usize % (xml_end - 13))
            };
            let replacement = match next() % 4 {
                0 => b'9',
                1 => b'0',
                2 => b'"',
                _ => next() as u8,
            };
            bytes[at] = replacement;
        }
        if round % 7 == 0 {
            bytes.truncate(next() as usize % bytes.len());
        }
        std::fs::write(&path, &bytes).unwrap();
        let _ = claim(&path);
        if let Ok(slide) = open_image(&path, None) {
            opened += 1;
            // Reading the far corner of every level, plane and channel
            // reaches the offsets a corrupted description can get wrong.
            let last = plane(slide.focal_planes - 1, slide.time_points - 1);
            for (level, info) in slide.levels.iter().enumerate() {
                let level = level as u32;
                let width = info.width.min(96) as u32;
                let height = info.height.min(96) as u32;
                let corner = rect(
                    info.width - u64::from(width),
                    info.height - u64::from(height),
                    width,
                    height,
                );
                match &slide.kind {
                    RasterKind::Rgb => {
                        let mut out = vec![0u8; corner.pixels() * 4];
                        let _ = slide.reader.read_rgb(level, last, corner, &mut out);
                    }
                    RasterKind::Channels {
                        channels,
                        sample_type,
                        ..
                    } => {
                        for channel in [0, channels.len() as u32 - 1] {
                            let mut out = vec![0u8; corner.pixels() * sample_type.bytes()];
                            let _ = slide
                                .reader
                                .read_channel(level, last, channel, corner, &mut out);
                        }
                    }
                }
            }
        }
    }
    eprintln!("{opened} of {rounds} corrupted files opened");
    assert!(opened > rounds / 10, "the corruptions leave little to test");
}

// Real samples (ignored; see the module documentation).

fn sample(name: &str) -> Option<PathBuf> {
    let dir = std::env::var_os("EOV_LIF_SAMPLES")?;
    let path = PathBuf::from(dir).join(name);
    path.exists().then_some(path)
}

fn out_dir() -> PathBuf {
    let dir = std::env::var_os("EOV_LIF_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn save_png(name: &str, width: u32, height: u32, pixels: Vec<u8>) {
    let path = out_dir().join(name);
    image::RgbaImage::from_raw(width, height, pixels)
        .unwrap()
        .save(&path)
        .unwrap();
    eprintln!("wrote {}", path.display());
}

/// The whole of `wsi` at its coarsest level, with `visible` channels
/// shown (all when `None`).
fn overview(wsi: &WsiFile, visible: Option<usize>) -> (u32, u32, Vec<u8>) {
    if let (Some(index), Some(mut display)) = (visible, wsi.default_channel_display()) {
        for (i, settings) in display.channels.iter_mut().enumerate() {
            settings.visible = i == index;
        }
        wsi.set_channel_display(display).unwrap();
    } else if let Some(display) = wsi.default_channel_display() {
        wsi.set_channel_display(display).unwrap();
    }
    let level = wsi.real_level_count() - 1;
    let info = wsi.level(level).unwrap();
    let (w, h) = (info.width as u32, info.height as u32);
    (w, h, wsi.read_region(0, 0, level, w, h).unwrap())
}

fn print_properties(wsi: &WsiFile) {
    for (key, value) in wsi.property_map() {
        if !key.starts_with("lif.image[") || key.ends_with(".name") || key.ends_with(".size") {
            eprintln!("{key} = {value}");
        }
    }
}

/// The bytes of a memory block of a real sample, read without the reader.
struct RawBlock {
    file: PositionalFile,
    offset: u64,
}

impl RawBlock {
    fn find(path: &Path, id: &str) -> Self {
        let file = PositionalFile::open(path).unwrap();
        let header = container::read_header(&file).unwrap();
        let blocks = container::scan_blocks(&file, header.blocks_start, true);
        let offset = blocks.by_id[id].offset;
        Self { file, offset }
    }

    /// `len` bytes at `offset` of the block.
    fn bytes(&self, offset: u64, len: usize) -> Vec<u8> {
        self.file
            .read_vec_at(self.offset + offset, len as u64)
            .unwrap()
    }
}

/// 8-bit fields of `field.0` × `field.1` pixels, painted in order onto a
/// canvas, at the places `at`. `frame(m)` gives the bytes of field `m`.
fn paint(
    canvas: (usize, usize),
    field: (usize, usize),
    at: &[(usize, usize)],
    frame: impl Fn(usize) -> Vec<u8>,
) -> Vec<u8> {
    let mut out = vec![0u8; canvas.0 * canvas.1];
    for (m, &(x, y)) in at.iter().enumerate() {
        let bytes = frame(m);
        for row in 0..field.1 {
            let start = (y + row) * canvas.0 + x;
            out[start..start + field.0].copy_from_slice(&bytes[row * field.0..(row + 1) * field.0]);
        }
    }
    out
}

/// The values of a whole level of an image (opened by index) through the
/// reader.
fn level_values(slide: &RasterSlide, level: u32, plane_: Plane, channel: u32) -> Vec<u8> {
    let info = slide.levels[level as usize];
    let (w, h) = (info.width as u32, info.height as u32);
    let mut out = vec![0u8; w as usize * h as usize];
    slide
        .reader
        .read_channel(level, plane_, channel, rect(0, 0, w, h), &mut out)
        .unwrap();
    out
}

/// The 2 × 2 box filter of an 8-bit image (the last row and column can be
/// half a pixel).
fn halved(pixels: &[u8], width: usize, height: usize) -> Vec<u8> {
    let (w, h) = (width.div_ceil(2), height.div_ceil(2));
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let (mut sum, mut count) = (0u32, 0u32);
            for yy in 2 * y..(2 * y + 2).min(height) {
                for xx in 2 * x..(2 * x + 2).min(width) {
                    sum += u32::from(pixels[yy * width + xx]);
                    count += 1;
                }
            }
            out.push(((2 * sum + count) / (2 * count)) as u8);
        }
    }
    out
}

#[test]
#[ignore = "needs EOV_LIF_SAMPLES"]
fn real_sample_mixed_scan_types() {
    let Some(path) = sample("PR2729_frameOrderCombinedScanTypes.lif") else {
        eprintln!("EOV_LIF_SAMPLES is not set");
        return;
    };
    let wsi = WsiFile::open(&path).unwrap();
    print_properties(&wsi);
    assert_eq!(wsi.focal_planes(), 3);
    assert_eq!(wsi.time_points(), 2);
    assert_eq!(wsi.channels().unwrap().len(), 2);
    let set = wsi.channels().unwrap();
    for channel in &set.channels {
        eprintln!("{} {:?} {:?}", channel.name, channel.color, channel.stats);
    }
    // Every sample, against the bytes of the file: 64 × 64 fields of 8-bit
    // samples in the order X, Y, channel, Z, tile, time, placed at the
    // stage positions (33 pixels apart).
    let block = RawBlock::find(&path, "MemBlock_86");
    let slide = open_image(&path, None).unwrap();
    for t in 0..2u32 {
        for z in 0..3u32 {
            for c in 0..2u32 {
                let expected = paint(
                    (97, 97),
                    (64, 64),
                    &[(0, 0), (0, 33), (33, 0), (33, 33)],
                    |m| {
                        block.bytes(
                            u64::from(c) * 4096
                                + u64::from(z) * 8192
                                + m as u64 * 24_576
                                + u64::from(t) * 98_304,
                            4096,
                        )
                    },
                );
                assert_eq!(
                    level_values(&slide, 0, plane(z, t), c),
                    expected,
                    "z {z} t {t} c {c}"
                );
            }
        }
    }
    for t in 0..2 {
        wsi.set_time_point(t).unwrap();
        for z in 0..3 {
            wsi.set_focal_plane(z).unwrap();
            for channel in [None, Some(0), Some(1)] {
                let (w, h, pixels) = overview(&wsi, channel);
                let name = match channel {
                    None => format!("michael-t{t}-z{z}-composite.png"),
                    Some(c) => format!("michael-t{t}-z{z}-c{c}.png"),
                };
                save_png(&name, w, h, pixels);
            }
        }
    }
}

#[test]
#[ignore = "needs EOV_LIF_SAMPLES"]
fn real_sample_project007() {
    let Some(path) = sample("Project007.lif") else {
        eprintln!("EOV_LIF_SAMPLES is not set");
        return;
    };
    let started = std::time::Instant::now();
    let wsi = WsiFile::open(&path).unwrap();
    eprintln!("opened in {:?}", started.elapsed());
    print_properties(&wsi);
    let set = wsi.channels().unwrap();
    for channel in &set.channels {
        eprintln!("{} {:?} {:?}", channel.name, channel.color, channel.stats);
    }
    // Every sample of one focal plane of the two tile scans, against the
    // bytes of the file: "Cell 1" is four 512 × 512 fields (X, Y, Z,
    // channel, tile; the stage moved 460 pixels) and "Cell 1 Merged" a
    // single 981 × 975 image (X, Y, Z, channel). Level 1 is the 2 × 2 box
    // filter of it.
    let z = 5u32;
    for (index, id, canvas, field, at, z_inc, c_inc, m_inc) in [
        (
            2,
            "MemBlock_2646",
            (972, 972),
            (512, 512),
            vec![(0, 0), (460, 0), (460, 460), (0, 460)],
            262_144u64,
            3_145_728u64,
            12_582_912u64,
        ),
        (
            3,
            "MemBlock_2647",
            (981, 975),
            (981, 975),
            vec![(0, 0)],
            956_475u64,
            11_477_700u64,
            0,
        ),
    ] {
        let block = RawBlock::find(&path, id);
        let slide = open_image(&path, Some(index)).unwrap();
        for c in 0..4u32 {
            let expected = paint(canvas, field, &at, |m| {
                block.bytes(
                    u64::from(c) * c_inc + u64::from(z) * z_inc + m as u64 * m_inc,
                    field.0 * field.1,
                )
            });
            assert_eq!(
                level_values(&slide, 0, plane(z, 0), c),
                expected,
                "image {index} channel {c}"
            );
            assert_eq!(
                level_values(&slide, 1, plane(z, 0), c),
                halved(&expected, canvas.0, canvas.1),
                "image {index} channel {c}, level 1"
            );
        }
    }
    for z in [2, 6, 9] {
        wsi.set_focal_plane(z).unwrap();
        for channel in [None, Some(0), Some(1), Some(2), Some(3)] {
            let (w, h, pixels) = overview(&wsi, channel);
            let name = match channel {
                None => format!("project007-z{z}-composite.png"),
                Some(c) => format!("project007-z{z}-c{c}.png"),
            };
            save_png(&name, w, h, pixels);
        }
    }
    // Full resolution, the composite of plane 6.
    wsi.set_focal_plane(6).unwrap();
    let (w, h, _) = overview(&wsi, None);
    let props = wsi.properties();
    let pixels = wsi
        .read_region(0, 0, 0, props.width as u32, props.height as u32)
        .unwrap();
    save_png(
        "project007-z6-full.png",
        props.width as u32,
        props.height as u32,
        pixels,
    );
    eprintln!("coarsest level {w} x {h}");

    // The other images, by index, through the reader.
    for index in 0..4 {
        let slide = open_image(&path, Some(index)).unwrap();
        let name = slide.properties["lif.image.name"].clone();
        let opened = raster::open(&path, slide).unwrap();
        let level = opened.properties.levels.len() as u32 - 1;
        let info = &opened.properties.levels[level as usize];
        let (w, h) = (info.width as u32, info.height as u32);
        let source = opened.source;
        source.set_focal_plane(source.focal_planes() / 2).unwrap();
        let mut out = vec![0u8; w as usize * h as usize * 4];
        source
            .read_region_into(
                crate::wsi::source::Region {
                    x: 0,
                    y: 0,
                    level,
                    width: w,
                    height: h,
                },
                crate::wsi::AlphaMode::Composited,
                &mut out,
            )
            .unwrap();
        eprintln!("image {index} {name:?}: {w} x {h}");
        save_png(&format!("project007-image{index}.png"), w, h, out);
    }
}
