//! Synthetic CZI files, written in the tests, and what the reader makes of
//! them. The writer below follows the published layout of the format; the
//! brightfield files it writes are also opened with OpenSlide (an
//! independent reader of the same layout) and compared.

use super::*;
use crate::WsiFile;
use crate::formats::jxr::vectors::Vector;
use crate::formats::raster::{LevelRect, Plane};
use crate::openslide::OpenSlide;
use crate::wsi::AlphaMode;
use crate::wsi::source::{Opened, Region};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// A subblock of a synthetic file.
#[derive(Clone)]
struct Sub {
    pixel: i32,
    compression: i32,
    /// Start, size and stored size in X and Y.
    x: (i32, i32, i32),
    y: (i32, i32, i32),
    /// Other dimensions (C, Z, T, S, M, …) and their start.
    dims: Vec<(&'static str, i32)>,
    pyramid: u8,
    /// The stored (already compressed) data.
    data: Vec<u8>,
}

impl Sub {
    fn new(
        pixel: i32,
        compression: i32,
        x: (i32, i32, i32),
        y: (i32, i32, i32),
        data: Vec<u8>,
    ) -> Self {
        Self {
            pixel,
            compression,
            x,
            y,
            dims: Vec::new(),
            pyramid: u8::from(x.1 != x.2) * 2,
            data,
        }
    }

    fn dim(mut self, name: &'static str, start: i32) -> Self {
        self.dims.push((name, start));
        self
    }

    /// The directory entry for a subblock at `position`.
    fn entry(&self, position: i64) -> Vec<u8> {
        let mut out = b"DV".to_vec();
        out.extend_from_slice(&self.pixel.to_le_bytes());
        out.extend_from_slice(&position.to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&self.compression.to_le_bytes());
        out.push(self.pyramid);
        out.extend_from_slice(&[0; 5]);
        out.extend_from_slice(&(2 + self.dims.len() as i32).to_le_bytes());
        let mut dimension = |name: &str, start: i32, size: i32, stored: i32| {
            let mut bytes = [0u8; 4];
            bytes[..name.len()].copy_from_slice(name.as_bytes());
            out.extend_from_slice(&bytes);
            out.extend_from_slice(&start.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&0f32.to_le_bytes());
            out.extend_from_slice(&stored.to_le_bytes());
        };
        dimension("X", self.x.0, self.x.1, self.x.2);
        dimension("Y", self.y.0, self.y.1, self.y.2);
        for (name, start) in &self.dims {
            dimension(name, *start, 1, 1);
        }
        out
    }
}

/// Writes one segment; returns its position.
fn segment(out: &mut Vec<u8>, id: &str, data: &[u8]) -> i64 {
    let position = out.len() as i64;
    let mut name = [0u8; 16];
    name[..id.len()].copy_from_slice(id.as_bytes());
    out.extend_from_slice(&name);
    out.extend_from_slice(&(data.len() as i64).to_le_bytes());
    out.extend_from_slice(&(data.len() as i64).to_le_bytes());
    out.extend_from_slice(data);
    position
}

/// The bytes of a CZI with these subblocks, metadata XML and attachments
/// (name, content type, data).
fn build(subs: &[Sub], xml: &str, attachments: &[(&str, &str, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    // The file header is filled in last.
    segment(&mut out, "ZISRAWFILE", &[0u8; 512]);
    let mut entries = Vec::new();
    for sub in subs {
        let position = out.len() as i64;
        let entry = sub.entry(position);
        let mut data = Vec::new();
        data.extend_from_slice(&0i32.to_le_bytes()); // metadata size
        data.extend_from_slice(&0i32.to_le_bytes()); // attachment size
        data.extend_from_slice(&(sub.data.len() as i64).to_le_bytes());
        data.extend_from_slice(&entry);
        let header = data.len().max(256);
        data.resize(header, 0);
        data.extend_from_slice(&sub.data);
        assert_eq!(segment(&mut out, "ZISRAWSUBBLOCK", &data), position);
        entries.push(entry);
    }
    let mut metadata = Vec::new();
    metadata.extend_from_slice(&(xml.len() as i32).to_le_bytes());
    metadata.extend_from_slice(&0i32.to_le_bytes());
    metadata.extend_from_slice(&[0; 248]);
    metadata.extend_from_slice(xml.as_bytes());
    let metadata_position = segment(&mut out, "ZISRAWMETADATA", &metadata);

    let mut directory = Vec::new();
    directory.extend_from_slice(&(entries.len() as i32).to_le_bytes());
    directory.extend_from_slice(&[0; 124]);
    for entry in &entries {
        directory.extend_from_slice(entry);
    }
    let directory_position = segment(&mut out, "ZISRAWDIRECTORY", &directory);

    let mut attachment_entries = Vec::new();
    for (name, kind, data) in attachments {
        let position = out.len() as i64;
        let mut entry = b"A1".to_vec();
        entry.extend_from_slice(&[0; 10]);
        entry.extend_from_slice(&position.to_le_bytes());
        entry.extend_from_slice(&0i32.to_le_bytes());
        entry.extend_from_slice(&[0; 16]);
        let mut kind_field = [0u8; 8];
        kind_field[..kind.len()].copy_from_slice(kind.as_bytes());
        entry.extend_from_slice(&kind_field);
        let mut name_field = [0u8; 80];
        name_field[..name.len()].copy_from_slice(name.as_bytes());
        entry.extend_from_slice(&name_field);
        assert_eq!(entry.len(), 128);
        let mut body = Vec::new();
        body.extend_from_slice(&(data.len() as i32).to_le_bytes());
        body.extend_from_slice(&[0; 12]);
        body.extend_from_slice(&entry);
        body.extend_from_slice(&[0; 112]);
        body.extend_from_slice(data);
        assert_eq!(segment(&mut out, "ZISRAWATTACH", &body), position);
        attachment_entries.push(entry);
    }
    let mut table = Vec::new();
    table.extend_from_slice(&(attachment_entries.len() as i32).to_le_bytes());
    table.extend_from_slice(&[0; 252]);
    for entry in &attachment_entries {
        table.extend_from_slice(entry);
    }
    let attachments_position = segment(&mut out, "ZISRAWATTDIR", &table);

    let mut header = Vec::new();
    header.extend_from_slice(&1i32.to_le_bytes());
    header.extend_from_slice(&0i32.to_le_bytes());
    header.extend_from_slice(&[0; 8]);
    header.extend_from_slice(&[7; 16]);
    header.extend_from_slice(&[9; 16]);
    header.extend_from_slice(&0i32.to_le_bytes());
    header.extend_from_slice(&directory_position.to_le_bytes());
    header.extend_from_slice(&metadata_position.to_le_bytes());
    header.extend_from_slice(&0i32.to_le_bytes());
    header.extend_from_slice(&attachments_position.to_le_bytes());
    out[32..32 + header.len()].copy_from_slice(&header);
    out
}

fn write(dir: &tempfile::TempDir, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Pixels of a w × h image of 16-bit samples.
fn grey16(width: u32, height: u32, f: impl Fn(u32, u32) -> u16) -> Vec<u8> {
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .flat_map(|(x, y)| f(x, y).to_le_bytes())
        .collect()
}

/// zstd1 data: the header (with the HiLo flag) and a zstd stream of
/// HiLo-packed 16-bit samples.
fn zstd1_hilo(pixels: &[u8]) -> Vec<u8> {
    let mut packed: Vec<u8> = pixels.iter().step_by(2).copied().collect();
    packed.extend(pixels.iter().skip(1).step_by(2).copied());
    let mut out = vec![3, 1, 1];
    out.extend(zstd::bulk::compress(&packed, 3).unwrap());
    out
}

/// A metadata document.
fn metadata_xml(size_x: u32, size_y: u32, extra_image: &str) -> String {
    format!(
        r##"<ImageDocument><Metadata><Information>
      <Document><CreationDate>2024-05-06T07:08:09Z</CreationDate><Description>Synthetic</Description></Document>
      <Image>
        <SizeX>{size_x}</SizeX><SizeY>{size_y}</SizeY>
        <ComponentBitCount>14</ComponentBitCount>
        {extra_image}
        <Dimensions><Channels>
          <Channel Id="Channel:0" Name="DAPI"><Color>#FF0000FF</Color><Fluor>DAPI</Fluor>
            <ExcitationWavelength>353</ExcitationWavelength><EmissionWavelength>465</EmissionWavelength></Channel>
          <Channel Id="Channel:1" Name="EGFP"><Color>#FF00FF5B</Color><Fluor>EGFP</Fluor>
            <EmissionWavelength>509</EmissionWavelength></Channel>
        </Channels></Dimensions>
        <ObjectiveSettings><ObjectiveRef Id="Objective:1"/></ObjectiveSettings>
      </Image>
      <Instrument><Objectives><Objective Id="Objective:1" Name="Plan 20x">
        <NominalMagnification>20</NominalMagnification></Objective></Objectives></Instrument>
      </Information>
      <Scaling><Items>
        <Distance Id="X"><Value>5E-07</Value></Distance>
        <Distance Id="Y"><Value>5E-07</Value></Distance>
        <Distance Id="Z"><Value>2E-06</Value></Distance>
      </Items></Scaling></Metadata></ImageDocument>"##
    )
}

/// The value of channel `c`, plane `z`, time `t` at full-resolution pixel
/// (`x`, `y`) of the phantom: within 0..=255, distinct per position,
/// channel, plane and time.
fn phantom(c: i32, z: i32, t: i32, x: i64, y: i64) -> u16 {
    (10 * (c + 1) + 3 * z + 2 * t) as u16 + x.rem_euclid(16) as u16 + 2 * y.rem_euclid(16) as u16
}

/// Extent of a block on an axis: start and size in full-resolution pixels,
/// stored pixels (fewer for pyramid blocks).
type AxisSpec = (i64, u32, u32);

/// The phantom stored for a block: `stored` pixels per axis, taken at the
/// full-resolution pixels `start + i * size / stored` (decimation).
fn phantom_block(c: i32, z: i32, t: i32, x: AxisSpec, y: AxisSpec) -> Vec<u8> {
    let at = |spec: AxisSpec, i: u32| spec.0 + i64::from(i) * i64::from(spec.1) / i64::from(spec.2);
    grey16(x.2, y.2, |i, j| phantom(c, z, t, at(x, i), at(y, j)))
}

/// A fluorescence slide: 2 channels, 3 planes, 2 time points, a 2 × 2
/// mosaic of overlapping tiles and a pyramid (1/2, 1/4).
///
/// Channel 0 is uncompressed, channel 1 zstd1 with HiLo packing. The canvas
/// is x -40..16 (56 pixels), y 8..48 (40 pixels).
fn fluorescence() -> Vec<u8> {
    let mut subs = Vec::new();
    for c in 0..2i32 {
        for z in 0..3i32 {
            for t in 0..2i32 {
                let mut tiles: Vec<(AxisSpec, AxisSpec, Option<i32>)> = Vec::new();
                for (ty, row) in [8i64, 24].into_iter().enumerate() {
                    for (tx, col) in [-40i64, -16].into_iter().enumerate() {
                        tiles.push(((col, 32, 32), (row, 24, 24), Some((ty * 2 + tx) as i32)));
                    }
                }
                tiles.push(((-40, 56, 28), (8, 40, 20), None));
                tiles.push(((-40, 56, 14), (8, 40, 10), None));
                for (x, y, index) in tiles {
                    let pixels = phantom_block(c, z, t, x, y);
                    let (compression, data) = if c == 0 {
                        (0, pixels)
                    } else {
                        (6, zstd1_hilo(&pixels))
                    };
                    let mut sub = Sub::new(
                        1,
                        compression,
                        (x.0 as i32, x.1 as i32, x.2 as i32),
                        (y.0 as i32, y.1 as i32, y.2 as i32),
                        data,
                    )
                    .dim("C", c)
                    .dim("Z", z)
                    .dim("T", t)
                    .dim("S", 0);
                    if let Some(index) = index {
                        sub = sub.dim("M", index);
                    }
                    subs.push(sub);
                }
            }
        }
    }
    build(&subs, &metadata_xml(56, 40, "<SizeC>2</SizeC>"), &[])
}

fn slide_of(path: &std::path::Path) -> RasterSlide {
    Parsed::read(path).unwrap().into_slide()
}

/// All samples of `channel` of a level at a plane, read through the
/// reader in rectangles of different shapes.
fn read_all(slide: &RasterSlide, level: u32, z: u32, t: u32, channel: u32) -> Vec<u16> {
    let info = &slide.levels[level as usize];
    let (w, h) = (info.width, info.height);
    let mut out = vec![0u16; (w * h) as usize];
    // Rows in bands of 7, columns in bands of 13: tiles and rect edges meet
    // in every way.
    for y in (0..h).step_by(7) {
        for x in (0..w).step_by(13) {
            let rect = LevelRect {
                x,
                y,
                width: 13.min((w - x) as u32),
                height: 7.min((h - y) as u32),
            };
            let mut bytes = vec![0u8; rect.pixels() * 2];
            slide
                .reader
                .read_channel(level, Plane { z, t }, channel, rect, &mut bytes)
                .unwrap();
            for (i, v) in bytes.as_chunks::<2>().0.iter().enumerate() {
                let at = (y + (i as u64 / u64::from(rect.width))) * w
                    + x
                    + (i as u64 % u64::from(rect.width));
                out[at as usize] = u16::from_ne_bytes(*v);
            }
        }
    }
    out
}

#[test]
fn fluorescence_mosaics_channels_planes_and_levels() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(&dir, "fluorescence.czi", &fluorescence());
    assert_eq!(claim(&path), Claim::Own);
    let slide = slide_of(&path);
    let sizes: Vec<(u64, u64, f64)> = slide
        .levels
        .iter()
        .map(|l| (l.width, l.height, l.downsample))
        .collect();
    assert_eq!(sizes, vec![(56, 40, 1.0), (28, 20, 2.0), (14, 10, 4.0)]);
    assert_eq!((slide.focal_planes, slide.time_points), (3, 2));
    assert_eq!(slide.initial_focal_plane, 1);
    assert_eq!(slide.mpp_x, Some(0.5));
    assert_eq!(slide.objective_power, Some(20.0));
    assert_eq!(slide.vendor, "zeiss");
    assert_eq!(slide.scan_date.as_deref(), Some("2024-05-06T07:08:09Z"));
    assert_eq!(slide.comment.as_deref(), Some("Synthetic"));
    assert_eq!(slide.background, [0, 0, 0]);
    assert_eq!(slide.properties["czi.pixel-types"], "Gray16");
    assert_eq!(
        slide.properties["czi.compressions"],
        "uncompressed, zstd with header"
    );
    assert_eq!(slide.properties["czi.zoom-factors"], "1, 2, 4");
    assert_eq!(slide.properties["czi.mosaic-tiles"], "4");
    assert_eq!(slide.properties["zeiss.Information.Image.SizeX"], "56");
    let RasterKind::Channels {
        channels,
        sample_type,
        significant_bits,
    } = &slide.kind
    else {
        panic!("not channels");
    };
    assert_eq!(*sample_type, SampleType::U16);
    assert_eq!(*significant_bits, Some(14));
    let names: Vec<&str> = channels.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["DAPI", "EGFP"]);
    assert_eq!(channels[0].color, Some([0, 0, 255]));
    assert_eq!(channels[1].emission_nm, Some(509.0));
    assert_eq!(channels[0].excitation_nm, Some(353.0));

    for level in 0..3u32 {
        let k = 1i64 << level;
        let (w, h) = (56 / k, 40 / k);
        for c in 0..2u32 {
            for z in 0..3u32 {
                for t in 0..2u32 {
                    let values = read_all(&slide, level, z, t, c);
                    for y in 0..h {
                        for x in 0..w {
                            let expected =
                                phantom(c as i32, z as i32, t as i32, -40 + x * k, 8 + y * k);
                            assert_eq!(
                                values[(y * w + x) as usize],
                                expected,
                                "level {level} c{c} z{z} t{t} ({x}, {y})"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn the_slide_opens_through_wsi_file_and_composites() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(&dir, "fluorescence.czi", &fluorescence());
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.properties().vendor.as_deref(), Some("zeiss"));
    assert_eq!(wsi.focal_planes(), 3);
    assert_eq!(wsi.time_points(), 2);
    let set = wsi.channels().unwrap();
    assert_eq!(set.len(), 2);
    // The statistics come from the coarsest level, plane 1 (the middle):
    // pixels every 4 of the plane, x and y mod 16 in {0, 4, 8, 12}.
    assert_eq!(set.channels[0].stats.min, 13.0);
    assert_eq!(set.channels[0].stats.max, 10.0 + 3.0 + 12.0 + 24.0);

    // Channel 1 alone, white over 0..=255: the composite shows its values.
    let mut display = wsi.default_channel_display().unwrap();
    for (index, channel) in display.channels.iter_mut().enumerate() {
        channel.visible = index == 1;
        channel.color = [255, 255, 255];
        channel.min = 0.0;
        channel.max = 255.0;
        channel.gamma = 1.0;
    }
    wsi.set_channel_display(display).unwrap();
    for z in 0..3 {
        wsi.set_focal_plane(z).unwrap();
        wsi.set_time_point(0).unwrap();
        let rgba = wsi.read_region(0, 0, 0, 56, 40).unwrap();
        for y in 0..40i64 {
            for x in 0..56i64 {
                let expected = phantom(1, z as i32, 0, -40 + x, 8 + y) as u8;
                let px = &rgba[(y * 56 + x) as usize * 4..][..4];
                assert_eq!(px, [expected, expected, expected, 255], "z{z} ({x}, {y})");
            }
        }
    }
    // A pyramid level.
    let rgba = wsi.read_region(0, 0, 2, 14, 10).unwrap();
    let expected = phantom(1, 2, 0, -40 + 4 * 5, 8 + 4 * 3) as u8;
    assert_eq!(&rgba[(3 * 14 + 5) * 4..][..3], [expected; 3]);
    assert!(wsi.thumbnail(256).is_ok());
}

/// The whole of a level through the source: straight RGBA.
fn read_level(opened: &Opened, level: u32) -> (u32, u32, Vec<u8>) {
    let info = &opened.properties.levels[level as usize];
    let (width, height) = (info.width as u32, info.height as u32);
    let mut out = vec![0u8; width as usize * height as usize * 4];
    opened
        .source
        .read_region_into(
            Region {
                x: 0,
                y: 0,
                level,
                width,
                height,
            },
            AlphaMode::Straight,
            &mut out,
        )
        .unwrap();
    (width, height, out)
}

/// Opens `path` with OpenSlide and reads every level as straight RGBA
/// (opaque pixels are the same in premultiplied form).
fn openslide_levels(path: &std::path::Path) -> Vec<(u32, u32, Vec<u8>)> {
    let slide = OpenSlide::open(path).unwrap();
    let count = slide.level_count().unwrap();
    (0..count)
        .map(|level| {
            let (w, h) = slide.level_dimensions(level).unwrap();
            let (w, h) = (w as u32, h as u32);
            let mut argb = vec![0u32; w as usize * h as usize];
            slide
                .read_region_argb(&mut argb, 0, 0, level, w, h)
                .unwrap();
            let rgba = argb
                .iter()
                .flat_map(|px| {
                    let [a, r, g, b] = px.to_be_bytes();
                    [r, g, b, a]
                })
                .collect();
            (w, h, rgba)
        })
        .collect()
}

/// Pixels of a colour image: `f(x, y)` in RGB order, stored as BGR.
fn bgr24(width: u32, height: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let [r, g, b] = f(x, y);
            [b, g, r]
        })
        .collect()
}

fn bgr48(width: u32, height: u32, f: impl Fn(u32, u32) -> [u16; 3]) -> Vec<u8> {
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let [r, g, b] = f(x, y);
            [b, g, r].into_iter().flat_map(u16::to_le_bytes)
        })
        .collect()
}

/// A brightfield slide OpenSlide reads: Bgr24 or Bgr48, two scenes, a
/// mosaic with overlaps (M 0 below M 1), a pyramid to 1/4, positions
/// divisible by 4.
fn brightfield(pixel: i32, compressed: bool) -> Vec<u8> {
    let colour = |x: u32, y: u32, salt: u32| {
        [
            (x * 7 + salt * 31) as u8,
            (y * 5 + salt * 17) as u8,
            ((x + y) * 3 + salt) as u8,
        ]
    };
    let pixels = |w: u32, h: u32, f: &dyn Fn(u32, u32) -> [u8; 3]| -> (i32, Vec<u8>) {
        let raw = match pixel {
            3 => bgr24(w, h, f),
            _ => bgr48(w, h, |x, y| {
                f(x, y).map(|v| u16::from(v) << 8 | u16::from(v))
            }),
        };
        if !compressed {
            (0, raw)
        } else if pixel == 3 {
            (5, zstd::bulk::compress(&raw, 3).unwrap())
        } else {
            (6, zstd1_hilo(&raw))
        }
    };
    let mut subs = Vec::new();
    // Scene 0: two overlapping tiles and its pyramid; origin (-100, 40).
    let scene0 = |x: i64, y: i64| colour((x + 100) as u32, (y - 40) as u32, 0);
    for (m, (x0, w)) in [(-100i64, 64u32), (-60, 100)].into_iter().enumerate() {
        let (compression, data) =
            pixels(w, 80, &|x, y| scene0(x0 + i64::from(x), 40 + i64::from(y)));
        subs.push(
            Sub::new(
                pixel,
                compression,
                (x0 as i32, w as i32, w as i32),
                (40, 80, 80),
                data,
            )
            .dim("C", 0)
            .dim("S", 0)
            .dim("M", m as i32),
        );
    }
    for k in [2u32, 4] {
        let (w, h) = (164 / k, 80 / k);
        let (compression, data) = pixels(w, h, &|x, y| {
            scene0(-100 + i64::from(x * k), 40 + i64::from(y * k))
        });
        subs.push(
            Sub::new(
                pixel,
                compression,
                (-100, 164, w as i32),
                (40, 80, h as i32),
                data,
            )
            .dim("C", 0)
            .dim("S", 0),
        );
    }
    // Scene 1: one tile, without its own 1/4 level.
    let (compression, data) = pixels(80, 40, &|x, y| colour(x, y, 5));
    subs.push(
        Sub::new(pixel, compression, (100, 80, 80), (60, 40, 40), data)
            .dim("C", 0)
            .dim("S", 1)
            .dim("M", 0),
    );
    let (compression, data) = pixels(40, 20, &|x, y| colour(x * 2, y * 2, 5));
    subs.push(
        Sub::new(pixel, compression, (100, 80, 40), (60, 40, 20), data)
            .dim("C", 0)
            .dim("S", 1),
    );
    let extra = "<SizeS>2</SizeS>";
    // The canvas is x -100..180 (280), y 40..120 (80).
    build(&subs, &metadata_xml(280, 80, extra), &[])
}

/// Opens `path` with this reader whatever the dispatch would pick.
fn open_own(path: &std::path::Path) -> Opened {
    super::open(path).unwrap()
}

#[test]
fn brightfield_mosaics_match_openslide() {
    let dir = tempfile::tempdir().unwrap();
    for pixel in [3, 4] {
        for compressed in [false, true] {
            let name = format!("bright-{pixel}-{compressed}.czi");
            let path = write(&dir, &name, &brightfield(pixel, compressed));
            assert_eq!(claim(&path), Claim::Fallback, "{name}");
            let own = open_own(&path);
            let theirs = openslide_levels(&path);
            // OpenSlide leaves the 1/4 level out (scene 1 stops at 1/2);
            // eov shows it with scene 1's 1/2 subblock standing in.
            assert_eq!(own.properties.levels.len(), 3, "{name}");
            assert_eq!(theirs.len(), 2, "{name}");
            for (level, (w, h, expected)) in theirs.iter().enumerate() {
                let (ow, oh, got) = read_level(&own, level as u32);
                assert_eq!((ow, oh), (*w, *h), "{name} level {level}");
                // The same pixels, transparent where there is no data.
                for (i, (a, b)) in got
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(expected.as_chunks::<4>().0)
                    .enumerate()
                {
                    assert_eq!(a, b, "{name} level {level} pixel {i}");
                }
            }
            assert_eq!(own.properties.regions.len(), 2, "{name}");
            // OpenSlide finds the same regions.
            let slide = OpenSlide::open(&path).unwrap();
            let regions = slide.properties().unwrap();
            for (i, region) in own.properties.regions.iter().enumerate() {
                let key = |field: &str| format!("openslide.region[{i}].{field}");
                let value = |field: &str| -> i64 { regions[&key(field)].parse::<i64>().unwrap() };
                assert_eq!(
                    (
                        region.x,
                        region.y,
                        region.width as i64,
                        region.height as i64
                    ),
                    (value("x"), value("y"), value("width"), value("height")),
                    "{name} region {i}"
                );
            }
        }
    }
}

#[test]
fn z_stacks_of_colour_use_this_reader() {
    // Bgr24 with a Z dimension: OpenSlide refuses it.
    let dir = tempfile::tempdir().unwrap();
    let subs: Vec<Sub> = (0..2)
        .map(|z| {
            Sub::new(
                3,
                0,
                (0, 16, 16),
                (0, 16, 16),
                bgr24(16, 16, |x, y| [x as u8, y as u8, (z * 100) as u8]),
            )
            .dim("C", 0)
            .dim("Z", z)
        })
        .collect();
    let path = write(
        &dir,
        "stack.czi",
        &build(&subs, &metadata_xml(16, 16, ""), &[]),
    );
    assert!(OpenSlide::open(&path).is_err());
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.focal_planes(), 2);
    assert!(wsi.channels().is_none());
    wsi.set_focal_plane(1).unwrap();
    let rgba = wsi.read_region(0, 0, 0, 16, 16).unwrap();
    assert_eq!(&rgba[(2 * 16 + 5) * 4..][..4], [5, 2, 100, 255]);
}

#[test]
fn mosaic_tiles_overlap_by_their_index() {
    let dir = tempfile::tempdir().unwrap();
    // Tile M=1 is listed first but lies below M=0? Higher M is on top.
    let tile = |m: i32, x: i32, value: u16| {
        Sub::new(1, 0, (x, 10, 10), (0, 10, 10), grey16(10, 10, |_, _| value))
            .dim("C", 0)
            .dim("M", m)
    };
    let subs = vec![tile(1, 5, 200), tile(0, 0, 100), tile(2, 8, 50)];
    let path = write(&dir, "order.czi", &build(&subs, "<ImageDocument/>", &[]));
    let slide = slide_of(&path);
    assert_eq!((slide.levels[0].width, slide.levels[0].height), (18, 10));
    let values = read_all(&slide, 0, 0, 0, 0);
    let row = &values[0..18];
    // x 0..5: M 0 (100); 5..8: M 1 (200); 8..15: M 2 (50) over M 1;
    // 15..18: M 2 only.
    assert_eq!(&row[0..5], [100; 5]);
    assert_eq!(&row[5..8], [200; 3]);
    assert_eq!(&row[8..18], [50; 10]);
    assert!(slide.properties.contains_key("czi.mosaic-tiles"));
}

#[test]
fn scenes_share_one_canvas_with_regions() {
    let dir = tempfile::tempdir().unwrap();
    let scene = |s: i32, x: i32, y: i32, size: i32, value: u16| {
        Sub::new(
            1,
            0,
            (x, size, size),
            (y, size, size),
            grey16(size as u32, size as u32, |_, _| value),
        )
        .dim("C", 0)
        .dim("S", s)
        .dim("M", 0)
    };
    let pyramid = |s: i32, x: i32, y: i32, size: i32, value: u16| {
        Sub::new(
            1,
            0,
            (x, size, size / 2),
            (y, size, size / 2),
            grey16(size as u32 / 2, size as u32 / 2, |_, _| value),
        )
        .dim("C", 0)
        .dim("S", s)
    };
    let subs = vec![
        scene(0, -50, 0, 40, 1),
        pyramid(0, -50, 0, 40, 2),
        scene(1, 100, 30, 20, 3),
        pyramid(1, 100, 30, 20, 4),
    ];
    let path = write(
        &dir,
        "scenes.czi",
        &build(&subs, &metadata_xml(170, 50, "<SizeS>2</SizeS>"), &[]),
    );
    let slide = slide_of(&path);
    assert_eq!((slide.levels[0].width, slide.levels[0].height), (170, 50));
    assert_eq!(
        slide.regions,
        vec![
            SlideBounds {
                x: 0,
                y: 0,
                width: 40,
                height: 40
            },
            SlideBounds {
                x: 150,
                y: 30,
                width: 20,
                height: 20
            }
        ]
    );
    let values = read_all(&slide, 0, 0, 0, 0);
    assert_eq!(values[0], 1);
    assert_eq!(values[(35 * 170 + 160) as usize], 3);
    assert_eq!(values[150], 0, "between the scenes");
    // At half resolution the pyramid is read.
    let values = read_all(&slide, 1, 0, 0, 0);
    assert_eq!(values[0], 2);
    assert_eq!(values[(18 * 85 + 75) as usize], 4);
}

#[test]
fn channels_of_different_types_and_colours() {
    let dir = tempfile::tempdir().unwrap();
    let plain = |c: i32, pixel: i32, data: Vec<u8>| {
        Sub::new(pixel, 0, (0, 4, 4), (0, 4, 4), data).dim("C", c)
    };
    let f32_data: Vec<u8> = (0..16)
        .flat_map(|i| (i as f32 * 0.5).to_le_bytes())
        .collect();
    let subs = vec![
        plain(0, 0, (0..16u8).collect()),
        plain(1, 1, grey16(4, 4, |x, y| 1000 + x as u16 + 4 * y as u16)),
        plain(2, 2, f32_data),
        plain(3, 3, bgr24(4, 4, |x, _| [10 + x as u8, 20, 30])),
    ];
    let path = write(
        &dir,
        "mixed.czi",
        &build(&subs, &metadata_xml(4, 4, "<SizeC>4</SizeC>"), &[]),
    );
    assert_eq!(claim(&path), Claim::Own);
    let slide = slide_of(&path);
    let RasterKind::Channels {
        channels,
        sample_type,
        significant_bits,
    } = &slide.kind
    else {
        panic!("not channels");
    };
    assert_eq!(*sample_type, SampleType::F32, "holds every type exactly");
    assert_eq!(*significant_bits, None);
    let names: Vec<&str> = channels.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "DAPI",
            "EGFP",
            "Channel 3",
            "Channel 4 (red)",
            "Channel 4 (green)",
            "Channel 4 (blue)"
        ]
    );
    assert_eq!(channels[3].color, Some([255, 0, 0]));
    let read = |channel: u32| -> Vec<f32> {
        let mut bytes = vec![0u8; 16 * 4];
        slide
            .reader
            .read_channel(
                0,
                Plane::default(),
                channel,
                LevelRect {
                    x: 0,
                    y: 0,
                    width: 4,
                    height: 4,
                },
                &mut bytes,
            )
            .unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_ne_bytes(*b))
            .collect()
    };
    assert_eq!(read(0), (0..16).map(|i| i as f32).collect::<Vec<_>>());
    assert_eq!(read(1)[5], 1005.0);
    assert_eq!(read(2)[4], 2.0);
    assert_eq!(read(3)[2], 12.0, "red");
    assert_eq!(read(4)[0], 20.0, "green");
    assert_eq!(read(5)[0], 30.0, "blue");
}

#[test]
fn every_compression_decodes() {
    let dir = tempfile::tempdir().unwrap();
    let grey = grey16(8, 8, |x, y| (x * 1000 + y * 7) as u16);
    let eight: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(3)).collect();
    let lzw = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
        .encode(&grey)
        .unwrap();
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 100)
        .encode(&eight, 8, 8, image::ExtendedColorType::L8)
        .unwrap();
    let mut colour_jpeg = Vec::new();
    let rgb: Vec<u8> = (0..64).flat_map(|_| [200u8, 120, 40]).collect();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut colour_jpeg, 100)
        .encode(&rgb, 8, 8, image::ExtendedColorType::Rgb8)
        .unwrap();
    let zstd = zstd::bulk::compress(&grey, 3).unwrap();
    let mut zstd1_plain = vec![1];
    zstd1_plain.extend(zstd::bulk::compress(&grey, 3).unwrap());
    let sub = |c: i32, pixel: i32, compression: i32, data: Vec<u8>| {
        Sub::new(pixel, compression, (0, 8, 8), (0, 8, 8), data).dim("C", c)
    };
    let subs = vec![
        sub(0, 1, 2, lzw),
        sub(1, 1, 5, zstd),
        sub(2, 1, 6, zstd1_plain),
        sub(3, 1, 6, zstd1_hilo(&grey)),
        sub(4, 0, 1, jpeg),
        sub(5, 3, 1, colour_jpeg),
    ];
    let path = write(
        &dir,
        "compressions.czi",
        &build(&subs, &metadata_xml(8, 8, ""), &[]),
    );
    let slide = slide_of(&path);
    for channel in 0..4 {
        let values = read_all(&slide, 0, 0, 0, channel);
        assert_eq!(values[9], 1007, "channel {channel}");
        assert_eq!(values[63], 7049, "channel {channel}");
    }
    let grey_jpeg = read_all(&slide, 0, 0, 0, 4);
    for (i, v) in grey_jpeg.iter().enumerate() {
        let expected = (i as u8).wrapping_mul(3);
        assert!(v.abs_diff(u16::from(expected)) <= 6, "{i}: {v} {expected}");
    }
    let RasterKind::Channels { channels, .. } = &slide.kind else {
        panic!()
    };
    assert_eq!(channels.len(), 5 + 3);
    let colour: Vec<Vec<u16>> = (5..8).map(|c| read_all(&slide, 0, 0, 0, c)).collect();
    assert!(colour[0][0].abs_diff(200) <= 6 && colour[1][0].abs_diff(120) <= 6);
    assert!(colour[2][0].abs_diff(40) <= 6, "{colour:?}");
}

#[test]
fn stored_sizes_that_differ_slightly_are_resampled() {
    // A "pyramid" subblock whose stored size is a pixel off: 100 pixels
    // wide stored in 51, the height exactly.
    let dir = tempfile::tempdir().unwrap();
    let base = Sub::new(
        1,
        0,
        (0, 100, 100),
        (0, 40, 40),
        grey16(100, 40, |x, _| x as u16),
    )
    .dim("C", 0);
    let low = Sub::new(
        1,
        0,
        (0, 100, 51),
        (0, 40, 20),
        grey16(51, 20, |x, _| 1000 + x as u16),
    )
    .dim("C", 0);
    let path = write(
        &dir,
        "off.czi",
        &build(&[base, low], &metadata_xml(100, 40, ""), &[]),
    );
    let slide = slide_of(&path);
    assert_eq!(slide.levels.len(), 2);
    let values = read_all(&slide, 1, 0, 0, 0);
    // Level pixel 25 covers 50..52 of the plane; stored pixel 25 or 26.
    assert!((1025..=1026).contains(&values[25]), "{}", values[25]);
    assert!((1049..=1050).contains(&values[49]));
}

#[test]
fn other_dimensions_show_their_first_value() {
    let dir = tempfile::tempdir().unwrap();
    let sub = |h: i32, value: u16| {
        Sub::new(1, 0, (0, 8, 8), (0, 8, 8), grey16(8, 8, |_, _| value))
            .dim("H", h)
            .dim("C", 0)
    };
    let path = write(
        &dir,
        "phase.czi",
        &build(&[sub(0, 7), sub(1, 9)], &metadata_xml(8, 8, ""), &[]),
    );
    let slide = slide_of(&path);
    assert_eq!(read_all(&slide, 0, 0, 0, 0)[0], 7);
    assert!(slide.properties["czi.not-shown"].contains("H"));
}

#[test]
fn unreadable_files_say_why() {
    let dir = tempfile::tempdir().unwrap();
    let sub = |pixel: i32, compression: i32| {
        Sub::new(pixel, compression, (0, 8, 8), (0, 8, 8), vec![0; 64]).dim("C", 0)
    };
    let check = |name: &str, bytes: &[u8], expected: &str| {
        let path = write(&dir, name, bytes);
        match open(&path) {
            Err(Error::Unsupported(message)) => {
                assert!(message.contains(expected), "{name}: {message}");
                assert!(message.contains(name), "the file is named: {message}");
            }
            Err(other) => panic!("{name}: {other:?}"),
            Ok(_) => panic!("{name}: opened"),
        }
    };
    check(
        "jxr-float.czi",
        &build(&[sub(2, 4)], "", &[]),
        "JPEG XR-compressed Gray32Float",
    );
    check(
        "jxr-bgra.czi",
        &build(&[sub(9, 4)], "", &[]),
        "JPEG XR-compressed Bgra32",
    );
    // JPEG XR images eov does not decode: samples of another kind (the
    // codestream's 12th byte has the bit depth), other components than the
    // subblock's pixel type.
    let mut signed = Vector::named("grey16_lossless").file();
    let at = signed.windows(8).position(|b| b == b"WMPHOTO\0").unwrap();
    signed[at + 11] = 0x03;
    let holding = |pixel: i32, data: Vec<u8>| {
        build(
            &[Sub::new(pixel, 4, (0, 23, 23), (0, 19, 19), data).dim("C", 0)],
            "",
            &[],
        )
    };
    check(
        "jxr-signed.czi",
        &holding(1, signed),
        "signed 16-bit samples",
    );
    check(
        "jxr-other.czi",
        &holding(1, Vector::named("rgb8_lossless").file()),
        "3 components of 8 bits for Gray16",
    );
    check(
        "complex.czi",
        &build(&[sub(10, 0)], "", &[]),
        "Gray64ComplexFloat",
    );
    check("chunked.czi", &build(&[sub(1, 7)], "", &[]), "chunked");
    check("float.czi", &build(&[sub(8, 0)], "", &[]), "Bgr96Float");
    check(
        "lossless.czi",
        &build(&[sub(1, 3)], "", &[]),
        "lossless JPEG",
    );
    check(
        "jpeg16.czi",
        &build(&[sub(1, 1)], "", &[]),
        "JPEG-compressed Gray16",
    );
    let mut part = build(&[sub(1, 0)], "", &[]);
    part[32 + 48..32 + 52].copy_from_slice(&1i32.to_le_bytes());
    let path = write(&dir, "part.czi", &part);
    assert!(matches!(open(&path), Err(Error::Unsupported(_))));

    // Fluorescence claims are the same.
    let jxr = write(&dir, "claimed.czi", &build(&[sub(1, 4)], "", &[]));
    assert_eq!(claim(&jxr), Claim::Own);

    // Files that are not CZI, or broken.
    let junk = write(&dir, "junk.czi", b"nothing like a CZI");
    assert_eq!(claim(&junk), Claim::No);
    assert!(open(&junk).is_err());
    let full = build(&[sub(1, 0)], "", &[]);
    let truncated = write(&dir, "cut.czi", &full[..full.len() / 2]);
    assert_eq!(claim(&truncated), Claim::Fallback);
    assert!(open(&truncated).is_err());
    let empty = write(&dir, "empty.czi", &build(&[], "", &[]));
    assert!(matches!(open(&empty), Err(Error::InvalidFormat(_))));
}

/// A damaged read says which subblock could not be read, and leaves the
/// others readable.
#[test]
fn damaged_subblocks_fail_only_their_reads() {
    let dir = tempfile::tempdir().unwrap();
    let tile = |x: i32, data: Vec<u8>| {
        Sub::new(1, 5, (x, 16, 16), (0, 16, 16), data)
            .dim("C", 0)
            .dim("M", x / 16)
    };
    let good = zstd::bulk::compress(&grey16(16, 16, |x, _| x as u16), 3).unwrap();
    let subs = vec![tile(0, good.clone()), tile(16, b"not zstd at all".to_vec())];
    let path = write(
        &dir,
        "damaged.czi",
        &build(&subs, &metadata_xml(32, 16, ""), &[]),
    );
    let slide = slide_of(&path);
    let mut out = vec![0u8; 16 * 16 * 2];
    let rect = LevelRect {
        x: 0,
        y: 0,
        width: 16,
        height: 16,
    };
    slide
        .reader
        .read_channel(0, Plane::default(), 0, rect, &mut out)
        .unwrap();
    let bad = LevelRect { x: 10, ..rect };
    let error = slide
        .reader
        .read_channel(0, Plane::default(), 0, bad, &mut out)
        .unwrap_err();
    assert!(error.to_string().contains("subblock 1"), "{error}");
}

/// The same with JPEG XR: whether its data is cut short, no image at all,
/// or an image of quite another size.
#[test]
fn damaged_jpeg_xr_subblocks_fail_only_their_reads() {
    let dir = tempfile::tempdir().unwrap();
    let vector = Vector::named("grey16_lossless");
    let file = vector.file();
    let (w, h) = (vector.width as i32, vector.height as i32);
    // The width (minus 1) is the 13th and 14th byte of the codestream.
    let mut wide = file.clone();
    let at = wide.windows(8).position(|b| b == b"WMPHOTO\0").unwrap();
    wide[at + 13] = 199;
    for (name, bad, expected) in [
        ("cut", file[..file.len() - 40].to_vec(), "cut short"),
        ("junk", b"no image".to_vec(), "not a JPEG XR file"),
        ("size", wide, "200 × 19 pixels for a subblock of 23 × 19"),
    ] {
        // The first subblock is the one the file is judged by.
        for (position, first) in [(0, &bad), (1, &file)] {
            let second = if position == 0 { &file } else { &bad };
            let tile = |m: i32, data: &[u8]| {
                Sub::new(1, 4, (m * w, w, w), (0, h, h), data.to_vec())
                    .dim("C", 0)
                    .dim("M", m)
            };
            let path = write(
                &dir,
                &format!("{name}{position}.czi"),
                &build(&[tile(0, first), tile(1, second)], "<ImageDocument/>", &[]),
            );
            let slide = slide_of(&path);
            let rect = |m: i32| LevelRect {
                x: (m * w) as u64,
                y: 0,
                width: vector.width,
                height: vector.height,
            };
            let mut out = vec![0u8; rect(0).pixels() * 2];
            let mut read = |m: i32| {
                let plane = Plane::default();
                let result = slide.reader.read_channel(0, plane, 0, rect(m), &mut out);
                result.map(|()| out.clone())
            };
            let error = read(position).unwrap_err().to_string();
            assert!(error.contains(&format!("subblock {position}")), "{error}");
            assert!(error.contains(expected), "{name}: {error}");
            let good = read(1 - position).unwrap();
            let expected: Vec<u8> = vector
                .input()
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|b| u16::from_le_bytes(*b).to_ne_bytes())
                .collect();
            assert!(good == expected, "{name}");
        }
    }
}

/// A file with one subblock: `vector` as `pixel` pixels, of channel `c`.
fn jpeg_xr_sub(vector: &Vector, pixel: i32, c: i32) -> Sub {
    let (w, h) = (vector.width as i32, vector.height as i32);
    Sub::new(pixel, 4, (0, w, w), (0, h, h), vector.file()).dim("C", c)
}

#[test]
fn jpeg_xr_subblocks_decode() {
    let dir = tempfile::tempdir().unwrap();
    let whole = |vector: &Vector| LevelRect {
        x: 0,
        y: 0,
        width: vector.width,
        height: vector.height,
    };
    // Grey, 8 and 16 bits, lossless: the samples the images were made from.
    for (name, pixel) in [
        ("grey8_lossless_spatial", 0),
        ("grey8_lossless_two_overlaps", 0),
        ("grey16_lossless_spatial", 1),
        ("grey16_lossless", 1),
    ] {
        let vector = Vector::named(name);
        let path = write(
            &dir,
            &format!("{name}.czi"),
            &build(
                &[jpeg_xr_sub(vector, pixel, 0)],
                &metadata_xml(vector.width, vector.height, ""),
                &[],
            ),
        );
        assert_eq!(claim(&path), Claim::Own);
        let slide = slide_of(&path);
        assert_eq!(slide.properties["czi.compressions"], "JPEG XR");
        let bytes = usize::from(vector.bits / 8);
        let mut out = vec![0u8; whole(vector).pixels() * bytes];
        slide
            .reader
            .read_channel(0, Plane::default(), 0, whole(vector), &mut out)
            .unwrap();
        if vector.bits == 16 {
            for sample in out.as_chunks_mut::<2>().0 {
                *sample = u16::from_ne_bytes(*sample).to_le_bytes();
            }
        }
        assert!(out == vector.input(), "{name}");
        // And through the whole application.
        assert_eq!(WsiFile::open(&path).unwrap().channels().unwrap().len(), 1);
    }

    // Colour. OpenSlide does not read JPEG XR, so eov does.
    for (name, pixel, bytes) in [("rgb8_lossless", 3, 1), ("rgb16_lossless", 4, 2)] {
        let vector = Vector::named(name);
        let path = write(
            &dir,
            &format!("{name}.czi"),
            &build(
                &[jpeg_xr_sub(vector, pixel, 0)],
                &metadata_xml(vector.width, vector.height, ""),
                &[],
            ),
        );
        assert_eq!(claim(&path), Claim::Fallback);
        assert!(OpenSlide::open(&path).is_err());
        let wsi = WsiFile::open(&path).unwrap();
        assert!(wsi.channels().is_none());
        let rgba = wsi
            .read_region(0, 0, 0, vector.width, vector.height)
            .unwrap();
        // The high bytes of 16-bit components.
        let expected: Vec<u8> = vector
            .input()
            .chunks_exact(3 * bytes)
            .flat_map(|px| [px[bytes - 1], px[2 * bytes - 1], px[3 * bytes - 1], 255])
            .collect();
        assert!(rgba == expected, "{name}");
    }

    // 16-bit colour next to a grey channel is three channels: all 16 bits,
    // red first.
    let vector = Vector::named("rgb16_lossless");
    let grey = grey16(vector.width, vector.height, |x, y| (x * y) as u16);
    let (w, h) = (vector.width as i32, vector.height as i32);
    let path = write(
        &dir,
        "both.czi",
        &build(
            &[
                Sub::new(1, 0, (0, w, w), (0, h, h), grey).dim("C", 0),
                jpeg_xr_sub(vector, 4, 1),
            ],
            &metadata_xml(vector.width, vector.height, ""),
            &[],
        ),
    );
    let slide = slide_of(&path);
    let samples: Vec<u16> = vector
        .input()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();
    for component in 0..3 {
        let expected: Vec<u16> = samples.iter().skip(component).step_by(3).copied().collect();
        let values = read_all(&slide, 0, 0, 0, 1 + component as u32);
        assert!(values == expected, "component {component}");
    }
}

/// A mosaic with a pyramid, JPEG XR-compressed with loss: reads of any
/// rectangle show the tiles where they belong.
#[test]
fn jpeg_xr_mosaics_place_their_tiles() {
    let dir = tempfile::tempdir().unwrap();
    let vector = Vector::named("grey16_lossy_tiles");
    let (w, h) = (vector.width as i32, vector.height as i32);
    let tile = |m: i32, x: i32, y: i32| {
        Sub::new(1, 4, (x, w, w), (y, h, h), vector.file())
            .dim("C", 0)
            .dim("M", m)
    };
    let low = Sub::new(1, 4, (0, 2 * w, w), (0, 2 * h, h), vector.file()).dim("C", 0);
    // The second tile lies over the first by 8 columns.
    let subs = [
        tile(0, 0, 0),
        tile(1, w - 8, 0),
        tile(2, 0, h),
        tile(3, w - 8, h),
        low,
    ];
    let path = write(&dir, "mosaic.czi", &build(&subs, "<ImageDocument/>", &[]));
    let slide = slide_of(&path);
    assert_eq!(slide.levels.len(), 2);
    let decoded = crate::formats::jxr::decode(&vector.file(), 1 << 20).unwrap();
    let pixel = |x: i32, y: i32| {
        let at = (y * w + x) as usize * 2;
        u16::from_le_bytes([decoded.pixels[at], decoded.pixels[at + 1]])
    };
    let values = read_all(&slide, 0, 0, 0, 0);
    let width = slide.levels[0].width as i32;
    for y in 0..2 * h {
        for x in 0..2 * w - 8 {
            let column = if x < w - 8 { x } else { x - (w - 8) };
            let expected = pixel(column, y % h);
            assert_eq!(values[(y * width + x) as usize], expected, "({x}, {y})");
        }
    }
    let values = read_all(&slide, 1, 0, 0, 0);
    assert_eq!(values[5 * slide.levels[1].width as usize + 9], pixel(9, 5));
}

#[test]
fn associated_images_decode() {
    let dir = tempfile::tempdir().unwrap();
    // A label as an embedded CZI (Bgr24), a preview as Bgr48, a thumbnail
    // as JPEG, and one attachment nobody decodes.
    let label = build(
        &[Sub::new(
            3,
            0,
            (0, 20, 20),
            (0, 10, 10),
            bgr24(20, 10, |x, y| [x as u8, y as u8, 255]),
        )
        .dim("C", 0)],
        "<ImageDocument/>",
        &[],
    );
    let preview = build(
        &[Sub::new(
            4,
            6,
            (0, 12, 12),
            (0, 6, 6),
            zstd1_hilo(&bgr48(12, 6, |x, y| {
                [x as u16 * 0x1111, 0x8000, y as u16 * 0x1000]
            })),
        )
        .dim("C", 0)],
        "<ImageDocument/>",
        &[],
    );
    let grey_preview = build(
        &[Sub::new(
            1,
            0,
            (5, 4, 4),
            (5, 4, 4),
            grey16(4, 4, |x, y| 100 + (x + y) as u16),
        )
        .dim("C", 0)],
        "<ImageDocument/>",
        &[],
    );
    let mut thumbnail = Vec::new();
    let rgb: Vec<u8> = (0..16 * 8).flat_map(|_| [10u8, 200, 30]).collect();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut thumbnail, 95)
        .encode(&rgb, 16, 8, image::ExtendedColorType::Rgb8)
        .unwrap();
    let subs = vec![Sub::new(1, 0, (0, 8, 8), (0, 8, 8), grey16(8, 8, |_, _| 5)).dim("C", 0)];
    let attachments = [
        ("TimeStamps", "CZTIMS", vec![0; 16]),
        ("Label", "CZI", label),
        ("SlidePreview", "CZI", preview),
        ("Thumbnail", "JPG", thumbnail.clone()),
        ("Broken", "JPG", thumbnail),
    ];
    let bytes = build(&subs, &metadata_xml(8, 8, ""), &attachments);
    let path = write(&dir, "associated.czi", &bytes);
    let slide = slide_of(&path);
    let names: Vec<(&str, u64, u64)> = slide
        .associated_images
        .iter()
        .map(|i| (i.name.as_str(), i.width, i.height))
        .collect();
    assert_eq!(
        names,
        [("label", 20, 10), ("macro", 12, 6), ("thumbnail", 16, 8)],
        "{names:?}"
    );
    let label = slide.reader.read_associated_image("label").unwrap();
    assert_eq!(&label.pixels[(3 * 20 + 7) * 4..][..4], [7, 3, 255, 255]);
    let preview = slide.reader.read_associated_image("macro").unwrap();
    // 16-bit colour shows its top 8 bits.
    assert_eq!(
        &preview.pixels[(2 * 12 + 5) * 4..][..4],
        [0x55, 0x80, 0x20, 255]
    );
    let thumb = slide.reader.read_associated_image("thumbnail").unwrap();
    assert!(thumb.pixels[0].abs_diff(10) <= 6 && thumb.pixels[1].abs_diff(200) <= 6);
    assert!(slide.reader.read_associated_image("other").is_err());

    // A grey preview is stretched to its range; a damaged attachment is
    // left out without stopping the slide.
    let attachments = [
        ("SlidePreview", "CZI", grey_preview),
        ("Label", "CZI", b"not a czi".to_vec()),
    ];
    let bytes = build(&subs, &metadata_xml(8, 8, ""), &attachments);
    let path = write(&dir, "grey-preview.czi", &bytes);
    let slide = slide_of(&path);
    assert_eq!(slide.associated_images.len(), 1);
    let preview = slide.reader.read_associated_image("macro").unwrap();
    assert_eq!((preview.width, preview.height), (4, 4));
    // Values 100..=106: 0 and 255.
    assert_eq!(preview.pixels[0], 0);
    assert_eq!(preview.pixels[15 * 4], 255);
}

/// The `zeiss.*` properties have OpenSlide's names and values.
#[test]
fn properties_match_openslide() {
    let xml = r##"<ImageDocument><Metadata>
      <AttachmentInfos><AttachmentInfo Id="AttachmentInfo:0"><Label>
        <Barcodes><Barcode><Content>C-1234</Content><Type>QR</Type></Barcode></Barcodes>
      </Label></AttachmentInfo></AttachmentInfos>
      <DisplaySetting><Channels>
        <Channel Id="Channel:0" Name="TL"><Color>#FFFFFFFF</Color><Gamma>0.8</Gamma></Channel>
      </Channels><IsModified>false</IsModified></DisplaySetting>
      <Information>
        <User Id="0"/>
        <Application><Name>ZEN</Name><Version>3.9 &amp; later</Version></Application>
        <Document><CreationDate>2024-05-06T07:08:09Z</CreationDate><Title>  padded  </Title></Document>
        <Image>
          <SizeX>32</SizeX><SizeY>32</SizeY><SizeS>1</SizeS>
          <Dimensions>
            <Channels><Channel Id="Channel:0" Name="Bright"><PixelType>Bgr24</PixelType></Channel></Channels>
            <S><Scenes>
              <Scene Index="0" Name="One"><CenterPosition>1,2</CenterPosition></Scene>
            </Scenes></S>
            <Tracks><Track Id="Track:1"><ChannelRefs><ChannelRef Id="Channel:0"/></ChannelRefs></Track></Tracks>
          </Dimensions>
          <Repeated>a</Repeated><Repeated>b</Repeated>
          <ObjectiveSettings><ObjectiveRef Id="Objective:1"/></ObjectiveSettings>
        </Image>
        <Instrument>
          <Objectives><Objective Id="Objective:1" Name="20x"><NominalMagnification>20</NominalMagnification></Objective></Objectives>
          <Detectors><Detector Name="nameless"/><Detector/></Detectors>
        </Instrument>
      </Information>
      <Scaling><Items>
        <Distance Id="X"><Value>5E-07</Value></Distance>
        <Distance Id="Y"><Value>4E-07</Value></Distance>
      </Items></Scaling>
    </Metadata></ImageDocument>"##;
    let dir = tempfile::tempdir().unwrap();
    let pixels = |x: u32, y: u32| [x as u8, y as u8, 7];
    let subs = vec![
        Sub::new(3, 0, (0, 32, 32), (0, 32, 32), bgr24(32, 32, pixels))
            .dim("C", 0)
            .dim("S", 0)
            .dim("M", 0),
    ];
    let path = write(&dir, "properties.czi", &build(&subs, xml, &[]));
    let theirs = OpenSlide::open(&path).unwrap();
    let zeiss = |map: &BTreeMap<String, String>| -> BTreeMap<String, String> {
        map.iter()
            .filter(|(key, _)| key.starts_with("zeiss."))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    };
    let expected = zeiss(&theirs.properties().unwrap());
    let own = zeiss(&super::open(&path).unwrap().property_map);
    assert_eq!(own, expected);
    // And the metadata eov uses itself.
    let parsed = Parsed::read(&path).unwrap();
    assert_eq!(parsed.metadata.objective_power, Some(20.0));
    let summary: Vec<(i32, String)> = parsed
        .metadata
        .scene_names
        .iter()
        .map(|(index, name)| (*index, name.clone()))
        .collect();
    assert_eq!(summary, vec![(0, "One".to_string())]);
    // OpenSlide reads the same scaling.
    assert_eq!(
        theirs.property("openslide.mpp-x").unwrap(),
        parsed.metadata.mpp_x.unwrap().to_string()
    );
}

/// The label, macro and thumbnail of a brightfield file, compared with
/// OpenSlide's.
#[test]
fn associated_images_match_openslide() {
    let dir = tempfile::tempdir().unwrap();
    let label = build(
        &[Sub::new(
            3,
            0,
            (0, 30, 30),
            (0, 20, 20),
            bgr24(30, 20, |x, y| [x as u8 * 8, y as u8 * 9, (x + y) as u8]),
        )
        .dim("C", 0)],
        "<ImageDocument/>",
        &[],
    );
    let preview = build(
        &[Sub::new(
            4,
            6,
            (0, 18, 18),
            (0, 9, 9),
            zstd1_hilo(&bgr48(18, 9, |x, y| {
                [x as u16 * 0x0E00, 0x7000 + y as u16, 0xFFFF - x as u16]
            })),
        )
        .dim("C", 0)],
        "<ImageDocument/>",
        &[],
    );
    let mut thumbnail = Vec::new();
    let rgb: Vec<u8> = (0..24 * 16)
        .flat_map(|i| [(i % 24) as u8 * 9, (i / 24) as u8 * 12, 128])
        .collect();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut thumbnail, 95)
        .encode(&rgb, 24, 16, image::ExtendedColorType::Rgb8)
        .unwrap();
    let pixels = |x: u32, y: u32| [x as u8, y as u8, 7];
    let subs = vec![
        Sub::new(3, 0, (0, 32, 32), (0, 32, 32), bgr24(32, 32, pixels))
            .dim("C", 0)
            .dim("S", 0)
            .dim("M", 0),
    ];
    let path = write(
        &dir,
        "associated.czi",
        &build(
            &subs,
            &metadata_xml(32, 32, "<SizeS>1</SizeS>"),
            &[
                ("Label", "CZI", label),
                ("SlidePreview", "CZI", preview),
                ("Thumbnail", "JPG", thumbnail),
            ],
        ),
    );
    let theirs = OpenSlide::open(&path).unwrap();
    assert_eq!(
        theirs.associated_image_names().unwrap(),
        ["label", "macro", "thumbnail"]
    );
    let slide = slide_of(&path);
    for (name, exact) in [("label", true), ("macro", true), ("thumbnail", false)] {
        let (w, h, argb) = theirs.read_associated_image_argb(name, 1 << 20).unwrap();
        let own = slide.reader.read_associated_image(name).unwrap();
        assert_eq!((own.width as u32, own.height as u32), (w, h), "{name}");
        for (i, (px, argb)) in own.pixels.as_chunks::<4>().0.iter().zip(&argb).enumerate() {
            let [a, r, g, b] = argb.to_be_bytes();
            let tolerance = if exact { 0 } else { 4 };
            for (mine, other) in px.iter().zip([r, g, b, a]) {
                assert!(
                    mine.abs_diff(other) <= tolerance,
                    "{name} pixel {i}: {px:?} {argb:?}"
                );
            }
        }
    }
}

/// What OpenSlide says about the fluorescence files eov claims.
#[test]
fn openslide_does_not_open_fluorescence() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(&dir, "fluorescence.czi", &fluorescence());
    assert_eq!(claim(&path), Claim::Own);
    // OpenSlide stops when it opens the file (pixel type, or the Z, T or
    // second channel), so files reach this reader in any case.
    let theirs = OpenSlide::open(&path);
    assert!(
        theirs.is_err(),
        "OpenSlide reads fluorescence CZI now: check how it compares"
    );
    // The simplest grey file it could read: Gray16, only X, Y, C 0.
    let simple = build(
        &[Sub::new(1, 0, (0, 8, 8), (0, 8, 8), grey16(8, 8, |_, _| 5)).dim("C", 0)],
        &metadata_xml(8, 8, "<SizeS>1</SizeS>"),
        &[],
    );
    let path = write(&dir, "simple.czi", &simple);
    assert!(OpenSlide::open(&path).is_err(), "Gray16 is not supported");
    assert_eq!(claim(&path), Claim::Own);
}

/// Damaged files must fail or read, never panic.
#[test]
fn mutated_files_never_panic() {
    let dir = tempfile::tempdir().unwrap();
    // One small file of each kind, mutated many times.
    let jpeg_xr = |name: &str, pixel: i32, c: i32| jpeg_xr_sub(Vector::named(name), pixel, c);
    let seeds = [
        fluorescence(),
        brightfield(3, true),
        build(
            &[
                jpeg_xr("grey16_lossy_tiles", 1, 0),
                jpeg_xr("grey8_lossy", 0, 1),
                jpeg_xr("rgb8_420", 3, 2),
            ],
            &metadata_xml(48, 48, "<SizeC>3</SizeC>"),
            &[],
        ),
        build(
            &[Sub::new(
                1,
                0,
                (0, 8, 8),
                (0, 8, 8),
                grey16(8, 8, |x, y| (x * y) as u16),
            )
            .dim("C", 0)],
            &metadata_xml(8, 8, ""),
            &[
                (
                    "Label",
                    "CZI",
                    build(
                        &[Sub::new(3, 0, (0, 4, 4), (0, 4, 4), vec![9; 48]).dim("C", 0)],
                        "<ImageDocument/>",
                        &[],
                    ),
                ),
                ("Thumbnail", "JPG", vec![0xFF, 0xD8, 1, 2, 3]),
            ],
        ),
    ];
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let path = dir.path().join("mutated.czi");
    let mut opened = 0u32;
    // `EOV_CZI_FUZZ=100000` runs longer.
    let rounds: u32 = std::env::var("EOV_CZI_FUZZ")
        .ok()
        .and_then(|rounds| rounds.parse().ok())
        .unwrap_or(400);
    for round in 0..rounds {
        let mut bytes = seeds[round as usize % seeds.len()].clone();
        let edits = 1 + next() % 6;
        for _ in 0..edits {
            let at = (next() % bytes.len() as u64) as usize;
            match next() % 4 {
                0 => bytes[at] = next() as u8,
                1 => {
                    let word = (next() as u32).to_le_bytes();
                    let end = (at + 4).min(bytes.len());
                    bytes[at..end].copy_from_slice(&word[..end - at]);
                }
                2 => {
                    // A huge or negative number.
                    let word = [0xFF, 0xFF, 0xFF, 0x7F];
                    let end = (at + 4).min(bytes.len());
                    bytes[at..end].copy_from_slice(&word[..end - at]);
                }
                _ => {
                    let len = (next() % 64) as usize;
                    let end = (at + len).min(bytes.len());
                    bytes.drain(at..end);
                }
            }
        }
        std::fs::write(&path, &bytes).unwrap();
        let _ = claim(&path);
        if round % 4 == 0 {
            // Opening also computes the channel statistics.
            let _ = open(&path);
        }
        let Ok(slide) = read(&path) else {
            continue;
        };
        opened += 1;
        // What opened must not panic when read, whatever it says.
        for level in 0..slide.levels.len().min(3) as u32 {
            let info = slide.levels[level as usize];
            let rect = LevelRect {
                x: 0,
                y: 0,
                width: info.width.min(64) as u32,
                height: info.height.min(64) as u32,
            };
            for z in 0..slide.focal_planes.min(2) {
                let plane = Plane { z, t: 0 };
                match &slide.kind {
                    RasterKind::Rgb => {
                        let mut out = vec![0u8; rect.pixels() * 4];
                        let _ = slide.reader.read_rgb(level, plane, rect, &mut out);
                    }
                    RasterKind::Channels {
                        channels,
                        sample_type,
                        ..
                    } => {
                        for channel in 0..channels.len().min(3) as u32 {
                            let mut out = vec![0u8; rect.pixels() * sample_type.bytes()];
                            let _ = slide
                                .reader
                                .read_channel(level, plane, channel, rect, &mut out);
                        }
                    }
                }
            }
        }
        for image in &slide.associated_images {
            let _ = slide.reader.read_associated_image(&image.name);
        }
    }
    assert!(
        opened > rounds / 20,
        "only {opened} of {rounds} mutated files opened"
    );
}

/// Set `EOV_CZI_SAMPLES` to a directory of CZI files to look at what the
/// reader makes of real ones.
#[test]
#[ignore]
fn real_samples() {
    let out = std::env::var_os("EOV_CZI_OUT").map(PathBuf::from);
    for path in samples() {
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        println!("== {}", path.display());
        println!("claim: {:?}", claim(&path));
        match OpenSlide::open(&path) {
            Ok(slide) => println!(
                "OpenSlide opens it: {} levels",
                slide.level_count().unwrap()
            ),
            Err(error) => println!("OpenSlide: {error}"),
        }
        let parsed = match Parsed::read(&path) {
            Ok(parsed) => parsed,
            Err(error) => {
                println!("parse: {error}");
                continue;
            }
        };
        println!(
            "levels {:?}, size {:?}, origin {:?}, channels {}, planes {}, times {}, scenes {}, blocks {}, notes {:?}, skipped {}",
            parsed.layout.levels,
            parsed.layout.size,
            parsed.layout.origin,
            parsed.layout.channels.len(),
            parsed.layout.planes.len(),
            parsed.layout.times.len(),
            parsed.layout.scenes.len(),
            parsed.layout.blocks.len(),
            parsed.layout.notes,
            parsed.layout.skipped,
        );
        println!("metadata {:?}", parsed.metadata.channels);
        println!(
            "mpp {:?} {:?} objective {:?} {:?} date {:?} bits {:?} scenes {:?} microscope {:?}",
            parsed.metadata.mpp_x,
            parsed.metadata.mpp_y,
            parsed.metadata.objective_power,
            parsed.metadata.objective_name,
            parsed.metadata.scan_date,
            parsed.metadata.component_bits,
            parsed.metadata.scene_names,
            parsed.metadata.microscope,
        );
        println!("{} properties", parsed.metadata.properties.len());
        // The first bytes of some subblocks' data (JPEG XR starts with
        // 49 49 BC 01), read with the header parsing every read uses.
        {
            let container = Container::whole(&parsed.file);
            let entries =
                zisraw::directory(&container, &parsed.header, zisraw::MAX_ENTRIES).unwrap();
            for index in [0, entries.len() / 2, entries.len() - 1] {
                let entry = &entries[index];
                match zisraw::subblock_data(
                    &container,
                    entry.position,
                    entry.pixel_type,
                    entry.compression,
                ) {
                    Ok(data) => {
                        let head = parsed
                            .file
                            .read_vec_at(data.offset, data.len.min(8))
                            .unwrap();
                        println!(
                            "subblock {index}: {} bytes at {}: {head:02x?}",
                            data.len, data.offset
                        );
                    }
                    Err(error) => println!("subblock {index}: {error}"),
                }
            }
        }
        for image in &parsed.associated {
            println!("associated {} {}x{}", image.name, image.width, image.height);
            match associated::decode(&parsed.file, image) {
                Ok(decoded) => {
                    if let Some(out) = &out {
                        save(&out.join(format!("{name}-{}.png", image.name)), &decoded);
                    }
                }
                Err(error) => println!("  {error}"),
            }
        }
        match open(&path) {
            Ok(opened) => {
                println!("opened: {:?}", opened.properties.levels.len());
                if let Some(out) = &out {
                    let level = opened.properties.levels.len() as u32 - 1;
                    let (w, h, pixels) = read_level(&opened, level);
                    save(
                        &out.join(format!("{name}-level{level}.png")),
                        &crate::imaging::RgbaImageData {
                            width: w as usize,
                            height: h as usize,
                            pixels,
                        },
                    );
                    // The middle of every finer level.
                    let wsi = WsiFile::open(&path).unwrap();
                    for level in 0..level {
                        let info = wsi.level(level).unwrap().clone();
                        let (w, h) = (info.width.min(1200) as u32, info.height.min(800) as u32);
                        let at = |size: u64, part: u32| {
                            ((size - u64::from(part)) as f64 / 2.0 * info.downsample) as i64
                        };
                        let (x, y) = (at(info.width, w), at(info.height, h));
                        let pixels = wsi.read_region(x, y, level, w, h).unwrap();
                        save(
                            &out.join(format!("{name}-middle{level}.png")),
                            &crate::imaging::RgbaImageData {
                                width: w as usize,
                                height: h as usize,
                                pixels,
                            },
                        );
                    }
                }
            }
            Err(error) => println!("open: {error}"),
        }
    }
}

/// The paths of the CZI files in `EOV_CZI_SAMPLES`.
fn samples() -> Vec<PathBuf> {
    let Some(dir) = std::env::var_os("EOV_CZI_SAMPLES") else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("czi"))
        })
        .collect();
    paths.sort();
    paths
}

/// The correlation of two series of samples and their mean difference.
fn compare(pairs: &[(f64, f64)]) -> (f64, f64) {
    let n = pairs.len() as f64;
    let mean = |f: fn(&(f64, f64)) -> f64| pairs.iter().map(f).sum::<f64>() / n;
    let (ma, mb) = (mean(|p| p.0), mean(|p| p.1));
    let (mut ab, mut aa, mut bb, mut difference) = (0.0, 0.0, 0.0, 0.0);
    for (a, b) in pairs {
        ab += (a - ma) * (b - mb);
        aa += (a - ma).powi(2);
        bb += (b - mb).powi(2);
        difference += (a - b).abs();
    }
    (ab / (aa * bb).sqrt().max(1e-9), difference / n)
}

/// Set `EOV_CZI_SAMPLES` to check that real grey slides are consistent:
/// each level shows what the one above it shows, averaged (away from the
/// ragged border of the mosaic, which pyramids leave out), and mosaic tiles
/// show the same where they overlap.
#[test]
#[ignore]
fn real_samples_are_consistent() {
    for path in samples() {
        println!("== {}", path.display());
        let slide = slide_of(&path);
        let RasterKind::Channels { channels, .. } = &slide.kind else {
            println!("colour");
            continue;
        };
        let read = |level: usize, channel: usize, rect: LevelRect| -> Vec<u16> {
            let mut bytes = vec![0u8; rect.pixels() * 2];
            slide
                .reader
                .read_channel(
                    level as u32,
                    Plane::default(),
                    channel as u32,
                    rect,
                    &mut bytes,
                )
                .unwrap();
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_ne_bytes(*b))
                .collect()
        };
        for channel in 0..channels.len() {
            for level in 1..slide.levels.len() {
                let (fine, coarse) = (&slide.levels[level - 1], &slide.levels[level]);
                let side = 256u64.min(coarse.width / 2).min(coarse.height / 2);
                let mut worst = 1.0f64;
                let mut difference = 0.0;
                let (mut windows, mut with_content) = (0, 0);
                for step in 0..9u64 {
                    let place =
                        |size: u64, step: u64| size / 20 + (size * 9 / 10 - side) * step / 2;
                    let x = place(coarse.width, step % 3);
                    let y = place(coarse.height, step / 3);
                    if 2 * (x + side) > fine.width || 2 * (y + side) > fine.height {
                        continue;
                    }
                    let rect = |x: u64, y: u64, side: u64| LevelRect {
                        x,
                        y,
                        width: side as u32,
                        height: side as u32,
                    };
                    let low = read(level, channel, rect(x, y, side));
                    let high = read(level - 1, channel, rect(2 * x, 2 * y, 2 * side));
                    let pairs: Vec<(f64, f64)> = (0..side * side)
                        .map(|i| {
                            let (px, py) = (i % side, i / side);
                            let at = |dx: u64, dy: u64| {
                                let index = (2 * py + dy) * 2 * side + 2 * px + dx;
                                f64::from(high[index as usize])
                            };
                            let mean = (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4.0;
                            (f64::from(low[i as usize]), mean)
                        })
                        .collect();
                    let (correlation, mean) = compare(&pairs);
                    let mean_of = |f: fn(&(f64, f64)) -> f64| {
                        pairs.iter().map(f).sum::<f64>() / pairs.len() as f64
                    };
                    let spread = mean_of(|p| p.1 * p.1) - mean_of(|p| p.1).powi(2);
                    difference += mean;
                    windows += 1;
                    // Where there is nothing but noise, levels (compressed
                    // separately) differ.
                    if spread.sqrt() > 100.0 {
                        worst = worst.min(correlation);
                        with_content += 1;
                    } else {
                        assert!(mean < 20.0, "level {level}: {mean}");
                    }
                }
                println!(
                    "channel {channel} level {level}: {windows} windows ({with_content} with \
                     content), correlation with the averaged finer level at least {worst:.4}, \
                     mean difference {:.2}",
                    difference / f64::from(windows.max(1))
                );
                // Levels may lie half a pixel off each other.
                assert!(worst > 0.85, "level {level}");
            }
        }

        // Tiles that overlap, decoded one by one.
        let parsed = Parsed::read(&path).unwrap();
        let container = Container::whole(&parsed.file);
        let tiles: Vec<&layout::Block> = parsed
            .layout
            .blocks
            .iter()
            .filter(|block| block.factor == 1 && block.channel == 0)
            .filter(|block| block.pixel == decode::PixelType::Gray16)
            .collect();
        let stored = |block: &layout::Block| -> Vec<u16> {
            let data = zisraw::subblock_data(
                &container,
                block.position,
                block.pixel.code(),
                block.compression.code(),
            )
            .unwrap();
            let data = parsed.file.read_vec_at(data.offset, data.len).unwrap();
            let (w, h) = (block.x.stored, block.y.stored);
            decode::decompress(block.compression, block.pixel, w, h, &data)
                .unwrap()
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect()
        };
        let (mut checked, mut least, mut sum) = (0, 1.0f64, 0.0);
        for (index, a) in tiles.iter().enumerate() {
            for b in &tiles[index + 1..] {
                let common = |a: zisraw::Span, b: zisraw::Span| {
                    let start = a.start.max(b.start);
                    let end = (a.start + i64::from(a.size)).min(b.start + i64::from(b.size));
                    (start, end)
                };
                let (x0, x1) = common(a.x, b.x);
                let (y0, y1) = common(a.y, b.y);
                if x1 - x0 < 16 || y1 - y0 < 16 || checked >= 60 {
                    continue;
                }
                let (pa, pb) = (stored(a), stored(b));
                let value = |pixels: &[u16], block: &layout::Block, x: i64, y: i64| {
                    let at = (y - block.y.start) * i64::from(block.x.stored) + x - block.x.start;
                    f64::from(pixels[at as usize])
                };
                let pairs: Vec<(f64, f64)> = (y0..y1)
                    .flat_map(|y| (x0..x1).map(move |x| (x, y)))
                    .map(|(x, y)| (value(&pa, a, x, y), value(&pb, b, x, y)))
                    .collect();
                let (correlation, _) = compare(&pairs);
                checked += 1;
                least = least.min(correlation);
                sum += correlation;
            }
        }
        println!(
            "{} tiles; {checked} overlaps, correlation at least {least:.3}, {:.3} on average",
            tiles.len(),
            sum / f64::from(checked.max(1))
        );
        println!(
            "scenes {:?}, regions {:?}",
            parsed.layout.scenes, slide.regions
        );
    }
}

/// Saves RGBA pixels as a PNG.
fn save(path: &std::path::Path, image: &crate::imaging::RgbaImageData) {
    image::save_buffer(
        path,
        &image.pixels,
        image.width as u32,
        image.height as u32,
        image::ExtendedColorType::Rgba8,
    )
    .unwrap();
}

/// A picture-like fluorescence slide to look at: three channels of cells,
/// three focal planes (sharpest in the middle), a 2 × 2 mosaic of
/// overlapping tiles and a pyramid to 1/4, zstd1 compressed.
fn cells() -> Vec<u8> {
    let cells: Vec<(f64, f64, f64)> = {
        let mut seed = 12345u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as f64 / f64::from(u32::MAX >> 1)
        };
        (0..60)
            .map(|_| (next() * 1000.0, next() * 700.0, 14.0 + next() * 18.0))
            .collect()
    };
    let value = move |c: i32, z: i32, x: f64, y: f64| -> u16 {
        let focus = 1.0 + f64::from((z - 1).abs()) * 0.6;
        let mut v = 0.0;
        for (i, (cx, cy, radius)) in cells.iter().enumerate() {
            let d2 = (x - cx).powi(2) + (y - cy).powi(2);
            let r = radius * focus;
            match c {
                // Nuclei: every cell.
                0 => v += 9000.0 / focus * (-d2 / (2.0 * r * r * 0.35)).exp(),
                // Cytoplasm rings: every second cell.
                1 if i % 2 == 0 => {
                    let d = d2.sqrt();
                    v += 5000.0 / focus * (-(d - r).powi(2) / (2.0 * 25.0 * focus)).exp();
                }
                // Spots: every third cell, off-centre.
                2 if i % 3 == 0 => {
                    let d = ((x - cx - 8.0).powi(2) + (y - cy + 8.0).powi(2)).sqrt();
                    v += 8000.0 / focus * (-d * d / (2.0 * 9.0 * focus)).exp();
                }
                _ => {}
            }
        }
        // Background with noise-like texture.
        let texture = ((x * 12.9898 + y * 78.233).sin() * 43758.5453)
            .fract()
            .abs();
        (v + 120.0 + 60.0 * texture).clamp(0.0, 65535.0) as u16
    };
    let mut subs = Vec::new();
    for c in 0..3i32 {
        for z in 0..3i32 {
            let mut blocks: Vec<(AxisSpec, AxisSpec, Option<i32>)> = Vec::new();
            for (ty, y) in [0i64, 340].into_iter().enumerate() {
                for (tx, x) in [0i64, 500].into_iter().enumerate() {
                    blocks.push(((x, 552, 552), (y, 380, 380), Some((ty * 2 + tx) as i32)));
                }
            }
            for k in [2u32, 4] {
                blocks.push(((0, 1052, 1052 / k), (0, 720, 720 / k), None));
            }
            for (x, y, index) in blocks {
                let pixels = grey16(x.2, y.2, |i, j| {
                    value(
                        c,
                        z,
                        (x.0 + i64::from(i) * i64::from(x.1) / i64::from(x.2)) as f64,
                        (y.0 + i64::from(j) * i64::from(y.1) / i64::from(y.2)) as f64,
                    )
                });
                let mut sub = Sub::new(
                    1,
                    6,
                    (x.0 as i32, x.1 as i32, x.2 as i32),
                    (y.0 as i32, y.1 as i32, y.2 as i32),
                    zstd1_hilo(&pixels),
                )
                .dim("C", c)
                .dim("Z", z)
                .dim("S", 0);
                if let Some(index) = index {
                    sub = sub.dim("M", index);
                }
                subs.push(sub);
            }
        }
    }
    build(
        &subs,
        r##"<ImageDocument><Metadata><Information><Image>
              <SizeX>1052</SizeX><SizeY>720</SizeY><ComponentBitCount>14</ComponentBitCount>
              <Dimensions><Channels>
                <Channel Id="Channel:0" Name="DAPI"><Color>#FF0000FF</Color><EmissionWavelength>465</EmissionWavelength></Channel>
                <Channel Id="Channel:1" Name="FITC"><Color>#FF00FF00</Color><EmissionWavelength>520</EmissionWavelength></Channel>
                <Channel Id="Channel:2" Name="Cy5"><Color>#FFFF0000</Color><EmissionWavelength>670</EmissionWavelength></Channel>
              </Channels></Dimensions>
            </Image></Information>
            <Scaling><Items>
              <Distance Id="X"><Value>6.5E-07</Value></Distance>
              <Distance Id="Y"><Value>6.5E-07</Value></Distance>
            </Items></Scaling></Metadata></ImageDocument>"##,
        &[],
    )
}

/// Renders the synthetic picture to `EOV_CZI_OUT` to look at (composite
/// overview at several levels, channels one by one, two focal planes).
#[test]
#[ignore]
fn render_synthetic() {
    let Some(out) = std::env::var_os("EOV_CZI_OUT").map(PathBuf::from) else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let path = write(&dir, "cells.czi", &cells());
    let wsi = WsiFile::open(&path).unwrap();
    println!("{:?}", wsi.properties());
    for channel in wsi.channels().unwrap().channels.iter() {
        println!("{} {:?}", channel.name, channel.stats);
    }
    let render = |wsi: &WsiFile, level: u32| -> crate::imaging::RgbaImageData {
        let info = wsi.level(level).unwrap().clone();
        let pixels = wsi
            .read_region(0, 0, level, info.width as u32, info.height as u32)
            .unwrap();
        crate::imaging::RgbaImageData {
            width: info.width as usize,
            height: info.height as usize,
            pixels,
        }
    };
    for level in 0..wsi.level_count() {
        save(
            &out.join(format!("cells-level{level}.png")),
            &render(&wsi, level),
        );
    }
    for z in [0, 1, 2] {
        wsi.set_focal_plane(z).unwrap();
        save(&out.join(format!("cells-plane{z}.png")), &render(&wsi, 0));
    }
    wsi.set_focal_plane(1).unwrap();
    for channel in 0..3 {
        let mut display = wsi.default_channel_display().unwrap();
        for (index, settings) in display.channels.iter_mut().enumerate() {
            settings.visible = index == channel;
        }
        wsi.set_channel_display(display).unwrap();
        save(
            &out.join(format!("cells-channel{channel}.png")),
            &render(&wsi, 0),
        );
    }
}

#[test]
fn property_names_are_sorted_and_prefixed() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(&dir, "fluorescence.czi", &fluorescence());
    let opened = open(&path).unwrap();
    let map: &BTreeMap<String, String> = &opened.property_map;
    assert!(map.keys().any(|key| key.starts_with("czi.")));
    assert!(map.keys().any(|key| key.starts_with("zeiss.")));
    assert_eq!(map["openslide.vendor"], "zeiss");
}
