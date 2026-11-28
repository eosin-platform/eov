//! Tests of the focal planes of NDPI and VMS Z-stacks.

use super::restart::FileRef;
use super::*;
use crate::WsiFile;
use crate::wsi::source::Region;
use std::path::PathBuf;

/// The slide at `path` through eov's decoder of every plane, OpenSlide's
/// too, and the index of OpenSlide's plane.
fn own_planes(wsi: &WsiFile) -> (Box<dyn SlideSource>, u32) {
    let path = &wsi.properties().path;
    let stack = find_stack(path, 1).unwrap().expect("focal planes");
    let zstack = ZStack::build(path, stack, &wsi.properties().levels, 1)
        .unwrap()
        .expect("readable planes");
    let openslide_plane = zstack.openslide_plane;
    let (slide, _) = zstack.into_slide(&wsi.properties().levels, wsi.properties().background_color);
    (raster::open(path, slide).unwrap().source, openslide_plane)
}

/// Mean and largest absolute difference of the colours of two RGBA images,
/// and how many pixels one image has data for and the other does not.
fn difference(a: &[u8], b: &[u8]) -> (f64, u8, usize) {
    assert_eq!(a.len(), b.len());
    let (mut sum, mut largest, mut alpha) = (0u64, 0u8, 0usize);
    let mut counted = 0u64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        if (pa[3] == 0) != (pb[3] == 0) {
            alpha += 1;
            continue;
        }
        for c in 0..3 {
            let d = pa[c].abs_diff(pb[c]);
            sum += u64::from(d);
            largest = largest.max(d);
            counted += 1;
        }
    }
    (sum as f64 / counted.max(1) as f64, largest, alpha)
}

fn sample(var: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .map(PathBuf::from)
        .filter(|path| path.exists())
}

/// Compares eov's decoding of OpenSlide's plane with OpenSlide's at places
/// spread over every level of `wsi`; returns the largest mean difference.
fn compare_with_openslide(wsi: &WsiFile) -> f64 {
    let (own, openslide_plane) = own_planes(wsi);
    let mut worst: f64 = 0.0;
    for (index, level) in wsi.properties().levels.iter().enumerate() {
        let side = 400u32.min(level.width as u32).min(level.height as u32);
        let mut level_worst: f64 = 0.0;
        let mut largest = 0u8;
        let mut alpha = 0usize;
        for k in 0..6u64 {
            // Places spread over the level, aligned to whole level pixels.
            let span_x = level.width - u64::from(side);
            let span_y = level.height - u64::from(side);
            let lx = span_x * (k * 37 % 101) / 101;
            let ly = span_y * (k * 61 % 97) / 97;
            let x = (lx as f64 * level.downsample).round() as i64;
            let y = (ly as f64 * level.downsample).round() as i64;
            let region = Region {
                x,
                y,
                level: index as u32,
                width: side,
                height: side,
            };
            let reference = wsi
                .read_region_with(x, y, index as u32, side, side, AlphaMode::Straight)
                .unwrap();
            let mut mine = vec![0u8; reference.len()];
            let pin = Pin {
                focal_plane: openslide_plane,
                time_point: 0,
                compositor: None,
            };
            own.read_pinned_into(region, AlphaMode::Straight, &mut mine, &pin)
                .unwrap();
            let (mean, max, differing) = difference(&reference, &mine);
            level_worst = level_worst.max(mean);
            largest = largest.max(max);
            alpha += differing;
        }
        println!(
            "level {index} ({} × {}, 1/{:.3}): mean difference at most {level_worst:.4}, \
             largest {largest}, {alpha} pixels with alpha differing",
            level.width, level.height, level.downsample
        );
        worst = worst.max(level_worst);
    }
    worst
}

// ---------------------------------------------------------------------------
// Synthetic files.

/// Quality of the test JPEGs (the tables of image's encoder depend on it).
const QUALITY: u8 = 92;

/// A `width` × `height` RGB image for focal plane `z`: a gradient whose
/// blue tells the plane.
fn pattern(width: u32, height: u32, z: i32) -> Vec<u8> {
    let blue = (110 + z * 60).clamp(0, 255) as u8;
    (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                [
                    (20 + x * 200 / width) as u8,
                    (20 + y * 200 / height) as u8,
                    blue,
                ]
            })
        })
        .collect()
}

fn encode(rgb: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, QUALITY)
        .encode(rgb, width, height, image::ExtendedColorType::Rgb8)
        .unwrap();
    out
}

/// A JPEG's header up to and including its scan header, and its
/// entropy-coded data without the EOI marker.
fn split(jpeg: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let mut pos = 2;
    loop {
        assert_eq!(jpeg[pos], 0xFF);
        let marker = jpeg[pos + 1];
        let length = usize::from(u16::from_be_bytes([jpeg[pos + 2], jpeg[pos + 3]]));
        pos += 2 + length;
        if marker == 0xDA {
            break;
        }
    }
    assert_eq!(&jpeg[jpeg.len() - 2..], [0xFF, 0xD9]);
    (jpeg[..pos].to_vec(), jpeg[pos..jpeg.len() - 2].to_vec())
}

/// The header of `jpeg` with the frame size changed to `width` × `height`
/// and a restart interval of `interval` MCUs.
fn with_restart_interval(header: &[u8], width: u32, height: u32, interval: u16) -> Vec<u8> {
    let mut out = header.to_vec();
    let sof = out.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    out[sof + 5..sof + 7].copy_from_slice(&(height as u16).to_be_bytes());
    out[sof + 7..sof + 9].copy_from_slice(&(width as u16).to_be_bytes());
    let sos = out.windows(2).rposition(|w| w == [0xFF, 0xDA]).unwrap();
    let mut dri = vec![0xFF, 0xDD, 0, 4];
    dri.extend(interval.to_be_bytes());
    out.splice(sos..sos, dri);
    out
}

/// A JPEG of `rgb` (4:4:4: 8 × 8 pixel MCUs) with restart markers every
/// `interval` MCUs: each restart interval encoded on its own and joined
/// under the first one's header. Returns the JPEG and where each interval's
/// data starts.
fn restart_jpeg(rgb: &[u8], width: u32, height: u32, interval: u32) -> (Vec<u8>, Vec<u64>) {
    let tile = (8 * interval) as usize;
    let (w, h) = (width as usize, height as usize);
    assert!(w.is_multiple_of(tile) && h.is_multiple_of(8));
    let mut pieces = Vec::new();
    for row in 0..h / 8 {
        for column in 0..w / tile {
            let mut crop = Vec::with_capacity(tile * 8 * 3);
            for y in row * 8..(row + 1) * 8 {
                let start = (y * w + column * tile) * 3;
                crop.extend_from_slice(&rgb[start..start + tile * 3]);
            }
            pieces.push(split(&encode(&crop, tile as u32, 8)));
        }
    }
    let header = with_restart_interval(&pieces[0].0, width, height, interval as u16);
    let mut out = header;
    let mut starts = Vec::new();
    let count = pieces.len();
    for (i, (_, data)) in pieces.into_iter().enumerate() {
        starts.push(out.len() as u64);
        out.extend(data);
        out.extend([
            0xFF,
            if i + 1 == count {
                0xD9
            } else {
                0xD0 + (i % 8) as u8
            },
        ]);
    }
    (out, starts)
}

/// A TIFF entry of a synthetic NDPI file.
struct Entry {
    tag: u16,
    ty: u16,
    count: u32,
    /// Its value's bytes: in the entry when at most 4, else beside the IFD.
    value: Vec<u8>,
    /// The high 32 bits of the value stored in the entry.
    high: u32,
}

impl Entry {
    fn new(tag: u16, ty: u16, count: u32, value: Vec<u8>) -> Self {
        Self {
            tag,
            ty,
            count,
            value,
            high: 0,
        }
    }
}

/// One IFD of a synthetic NDPI: the JPEG of a level and its tags.
struct Level {
    width: u32,
    height: u32,
    jpeg: Vec<u8>,
    /// Where the JPEG's restart intervals start (tag 65426), and whether
    /// the file has their high 32 bits too (tag 65432).
    starts: Option<Vec<u64>>,
    high: bool,
    lens: f32,
    z: Option<i32>,
}

impl Level {
    /// A level of focal plane `z` (`lens` × magnification) with restart
    /// intervals of `interval` MCUs.
    fn tiled(width: u32, height: u32, z: i32, lens: f32, interval: u32) -> Self {
        let (jpeg, starts) = restart_jpeg(&pattern(width, height, z), width, height, interval);
        Self {
            width,
            height,
            jpeg,
            starts: Some(starts),
            high: false,
            lens,
            z: Some(z),
        }
    }

    /// A level that is one JPEG without restart markers.
    fn whole(width: u32, height: u32, z: i32, lens: f32) -> Self {
        Self {
            width,
            height,
            jpeg: encode(&pattern(width, height, z), width, height),
            starts: None,
            high: false,
            lens,
            z: Some(z),
        }
    }
}

fn short(v: u16) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

fn long(v: u32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

/// A little-endian NDPI file with `levels` as IFDs, in order: its 16-byte
/// header and the rest, which is to be placed at `base` in the file.
fn ndpi_parts(levels: &[Level], base: u64) -> ([u8; 16], Vec<u8>) {
    let mut body: Vec<u8> = Vec::new();
    let here = |body: &Vec<u8>| base + body.len() as u64;
    let mut ifds: Vec<Vec<Entry>> = Vec::new();
    for level in levels {
        let strip = here(&body);
        body.extend(&level.jpeg);
        let mut entries = vec![
            Entry::new(256, 4, 1, long(level.width)),
            Entry::new(257, 4, 1, long(level.height)),
            Entry::new(
                258,
                3,
                3,
                [8u16, 8, 8].iter().flat_map(|v| short(*v)).collect(),
            ),
            Entry::new(259, 3, 1, short(7)),
            Entry::new(262, 3, 1, short(6)),
            Entry::new(271, 2, 10, b"Hamamatsu\0".to_vec()),
            Entry {
                tag: 273,
                ty: 4,
                count: 1,
                value: long(strip as u32),
                high: (strip >> 32) as u32,
            },
            Entry::new(277, 3, 1, short(3)),
            Entry::new(278, 4, 1, long(level.height)),
            Entry::new(279, 4, 1, long(level.jpeg.len() as u32)),
            Entry::new(282, 5, 1, [long(21910), long(1)].concat()),
            Entry::new(283, 5, 1, [long(21975), long(1)].concat()),
            Entry::new(296, 3, 1, short(3)),
            Entry::new(65420, 3, 1, short(1)),
            Entry::new(65421, 11, 1, level.lens.to_le_bytes().to_vec()),
            Entry::new(65422, 9, 1, 4_876_667i32.to_le_bytes().to_vec()),
            Entry::new(65423, 9, 1, (-2_340_000i32).to_le_bytes().to_vec()),
        ];
        if let Some(z) = level.z {
            entries.push(Entry::new(65424, 9, 1, z.to_le_bytes().to_vec()));
        }
        if let Some(starts) = &level.starts {
            let table: Vec<u8> = starts
                .iter()
                .flat_map(|start| long(*start as u32))
                .collect();
            entries.push(Entry::new(65426, 4, starts.len() as u32, table));
            if level.high {
                let table = vec![0; 4 * starts.len()];
                entries.push(Entry::new(65432, 4, starts.len() as u32, table));
            }
        }
        entries.sort_by_key(|entry| entry.tag);
        ifds.push(entries);
    }
    // Values that do not fit an entry first, then the IFDs.
    let mut placed: Vec<Vec<(u16, u16, u32, u64)>> = Vec::new();
    for entries in ifds {
        let mut out = Vec::new();
        for entry in entries {
            let field = if entry.ty != 2 && entry.value.len() <= 4 {
                let mut field = [0u8; 4];
                field[..entry.value.len()].copy_from_slice(&entry.value);
                u64::from(u32::from_le_bytes(field)) | u64::from(entry.high) << 32
            } else {
                let at = here(&body);
                body.extend(&entry.value);
                at
            };
            out.push((entry.tag, entry.ty, entry.count, field));
        }
        placed.push(out);
    }
    let mut offsets = Vec::new();
    for entries in placed {
        while !body.len().is_multiple_of(2) {
            body.push(0);
        }
        offsets.push(body.len());
        body.extend((entries.len() as u16).to_le_bytes());
        for (tag, ty, count, field) in &entries {
            body.extend(tag.to_le_bytes());
            body.extend(ty.to_le_bytes());
            body.extend(count.to_le_bytes());
            body.extend((*field as u32).to_le_bytes());
        }
        body.extend([0u8; 8]); // the next IFD's offset, patched below
        for (.., field) in &entries {
            body.extend(((*field >> 32) as u32).to_le_bytes());
        }
    }
    for i in 0..offsets.len() {
        let next = offsets.get(i + 1).map_or(0, |&offset| base + offset as u64);
        let entries = u16::from_le_bytes([body[offsets[i]], body[offsets[i] + 1]]) as usize;
        let at = offsets[i] + 2 + entries * 12;
        body[at..at + 8].copy_from_slice(&next.to_le_bytes());
    }
    let mut header = [0u8; 16];
    header[0..4].copy_from_slice(b"II*\0");
    header[4..12].copy_from_slice(&(base + offsets[0] as u64).to_le_bytes());
    (header, body)
}

/// Bytes of a little-endian NDPI file with `levels` as IFDs, in order.
fn ndpi_file(levels: &[Level]) -> Vec<u8> {
    let (header, body) = ndpi_parts(levels, 16);
    [&header[..], &body].concat()
}

/// A synthetic NDPI with planes -1, 0 and 1: 512 × 64 pixels at level 0
/// (restart intervals of 16 MCUs) and a level of 128 × 16 pixels without
/// restart markers, which plane 1 lacks; and a macro image.
fn ndpi_planes() -> Vec<u8> {
    let mut levels = vec![
        Level::tiled(512, 64, 0, 20.0, 16),
        Level::whole(128, 16, 0, 5.0),
    ];
    for z in [-1, 1] {
        levels.push(Level::tiled(512, 64, z, 20.0, 16));
    }
    levels.push(Level::whole(128, 16, -1, 5.0));
    let mut macro_image = Level::whole(64, 32, 0, -1.0);
    macro_image.z = None;
    levels.push(macro_image);
    ndpi_file(&levels)
}

// ---------------------------------------------------------------------------
// Tests on synthetic files.

/// The box-filtered RGB of `rgb` (`width` × `height`) shrunk by `scale`.
fn shrunk(rgb: &[u8], width: u32, height: u32, scale: u32) -> Vec<u8> {
    let (w, h, f) = (width as usize, height as usize, scale as usize);
    let mut out = Vec::with_capacity((w / f) * (h / f) * 3);
    for y in 0..h / f {
        for x in 0..w / f {
            for c in 0..3 {
                let mut sum = 0u32;
                for yy in y * f..(y + 1) * f {
                    for xx in x * f..(x + 1) * f {
                        sum += u32::from(rgb[(yy * w + xx) * 3 + c]);
                    }
                }
                out.push(((sum + (f * f / 2) as u32) / (f * f) as u32) as u8);
            }
        }
    }
    out
}

/// The pixels of `level` (all of it) of `wsi`, straight RGBA.
fn read_level(wsi: &WsiFile, level: usize) -> Vec<u8> {
    let info = &wsi.properties().levels[level];
    wsi.read_region_with(
        0,
        0,
        level as u32,
        info.width as u32,
        info.height as u32,
        AlphaMode::Straight,
    )
    .unwrap()
}

/// The mean absolute difference of `rgba` (which must be opaque) and
/// `expected` (RGB).
fn mean_error(rgba: &[u8], expected: &[u8]) -> f64 {
    assert_eq!(rgba.len() / 4, expected.len() / 3);
    let mut sum = 0u64;
    for (px, e) in rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(expected.as_chunks::<3>().0)
    {
        assert_eq!(px[3], 255, "no hole");
        sum += (0..3).map(|c| u64::from(px[c].abs_diff(e[c]))).sum::<u64>();
    }
    sum as f64 / expected.len() as f64
}

#[test]
fn ndpi_planes_are_added_and_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stack.ndpi");
    std::fs::write(&path, ndpi_planes()).unwrap();
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.properties().vendor.as_deref(), Some("hamamatsu"));
    assert_eq!(wsi.focal_planes(), 3);
    assert_eq!(wsi.focal_plane(), 1, "OpenSlide's plane (Z 0) is shown");
    assert_eq!(wsi.property("hamamatsu.focal-planes"), Some("3"));
    for (index, z) in [(0, "-1"), (1, "0"), (2, "1")] {
        assert_eq!(
            wsi.property(&format!("hamamatsu.focal-plane[{index}].z-offset")),
            Some(z)
        );
    }
    // Level 0 from the strip, levels 1 and 2 decoded at JPEG scales ...
    let sizes: Vec<(u64, u64)> = wsi
        .properties()
        .levels
        .iter()
        .map(|l| (l.width, l.height))
        .collect();
    assert_eq!(
        sizes,
        [(512, 64), (256, 32), (128, 16), (64, 8), (32, 4), (16, 2)]
    );
    let own_level = |z: i32, level: usize| -> Vec<u8> {
        // What the level holds for a plane with every native level ...
        let base = pattern(512, 64, z);
        let native = pattern(128, 16, z);
        match level {
            0 => base,
            1 => shrunk(&base, 512, 64, 2),
            2 => native,
            3..=5 => shrunk(&native, 128, 16, 1 << (level - 2)),
            _ => unreachable!(),
        }
    };
    // ... and for plane 1, which lacks the native level 128 × 16, the
    // levels from 2 on box-filtered from level 1.
    let filtered_level = |z: i32, level: usize| -> Vec<u8> {
        let mut rgb = shrunk(&pattern(512, 64, z), 512, 64, 2);
        let mut size = (256u32, 32u32);
        for _ in 2..=level {
            rgb = shrunk(&rgb, size.0, size.1, 2);
            size = (size.0 / 2, size.1 / 2);
        }
        rgb
    };
    for (plane, z, lacks) in [(0u32, -1, false), (1, 0, false), (2, 1, true)] {
        wsi.set_focal_plane(plane).unwrap();
        assert_eq!(wsi.focal_plane(), plane);
        for level in 0..6 {
            let actual = read_level(&wsi, level);
            let expected = if lacks && level >= 2 {
                filtered_level(z, level)
            } else {
                own_level(z, level)
            };
            let error = mean_error(&actual, &expected);
            assert!(error < 5.0, "plane {plane} level {level}: {error}");
        }
    }
    assert!(wsi.set_focal_plane(3).is_err());

    // Pinned views keep their plane; the slide moves on.
    wsi.set_focal_plane(0).unwrap();
    let pinned = wsi.pinned();
    wsi.set_focal_plane(2).unwrap();
    let region = |wsi: &WsiFile| wsi.read_region(128, 16, 0, 64, 32).unwrap();
    let pinned_pixels = region(&pinned);
    wsi.set_focal_plane(0).unwrap();
    assert_eq!(pinned_pixels, region(&wsi));
    assert_ne!(pinned_pixels, {
        wsi.set_focal_plane(1).unwrap();
        region(&wsi)
    });

    // Associated images and their like still come from OpenSlide.
    assert!(wsi.associated_image("macro").is_some());
    assert!(wsi.read_associated_image("macro").is_ok());

    // Parts of a level read the same as the whole: a level is a grid of
    // tiles in the same place, whatever region is asked for.
    wsi.set_focal_plane(0).unwrap();
    let whole = read_level(&wsi, 1);
    let part = wsi
        .read_region_with(70 * 2, 5 * 2, 1, 100, 20, AlphaMode::Straight)
        .unwrap();
    for y in 0..20usize {
        for x in 0..100usize {
            let a = &part[(y * 100 + x) * 4..][..4];
            let b = &whole[((y + 5) * 256 + x + 70) * 4..][..4];
            assert_eq!(a, b, "({x}, {y})");
        }
    }
}

/// NDPI keeps the high 32 bits of offsets after its IFDs: strips, tables
/// and IFDs of a file beyond 4 GiB (the file is sparse).
#[cfg(unix)]
#[test]
fn offsets_beyond_4_gib_are_read() {
    use std::io::{Seek, SeekFrom, Write};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("large.ndpi");
    let levels = || {
        let mut levels = vec![
            Level::tiled(512, 64, 0, 20.0, 16),
            Level::whole(128, 16, 0, 5.0),
        ];
        for z in [-1, 1] {
            levels.push(Level::tiled(512, 64, z, 20.0, 16));
            levels.push(Level::whole(128, 16, z, 5.0));
        }
        // The high bits of the restart offsets, which are zero here.
        for level in &mut levels {
            level.high = level.starts.is_some();
        }
        levels
    };
    let base = (4u64 << 30) + 123_456;
    let (header, body) = ndpi_parts(&levels(), base);
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(&header).unwrap();
    file.set_len(base + body.len() as u64).unwrap();
    file.seek(SeekFrom::Start(base)).unwrap();
    file.write_all(&body).unwrap();
    drop(file);
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.focal_planes(), 3);
    for (plane, z) in [(0u32, -1), (1, 0), (2, 1)] {
        wsi.set_focal_plane(plane).unwrap();
        let error = mean_error(&read_level(&wsi, 0), &pattern(512, 64, z));
        assert!(error < 5.0, "plane {plane}: {error}");
        let error = mean_error(&read_level(&wsi, 2), &pattern(128, 16, z));
        assert!(error < 5.0, "plane {plane}: {error}");
    }
}

#[test]
fn one_plane_slides_stay_as_openslide_opened_them() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("one.ndpi");
    let one = vec![
        Level::tiled(512, 64, 0, 20.0, 16),
        Level::whole(128, 16, 0, 5.0),
    ];
    std::fs::write(&path, ndpi_file(&one)).unwrap();
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.focal_planes(), 1);
    assert_eq!(wsi.property("hamamatsu.focal-planes"), None);
    assert!(find_stack(&path, 2).unwrap().is_none());
    // Yet its one plane can be read by eov's decoder.
    let worst = compare_with_openslide(&wsi);
    assert!(worst < 3.0, "{worst}");
}

#[test]
fn ndpi_restart_tables_that_are_missing_or_wrong_are_replaced_by_scanning() {
    let dir = tempfile::tempdir().unwrap();
    // Plane -1's table is missing, too short, all zeros, or off by a byte;
    // plane 1's is right.
    for (case, damage) in ["missing", "short", "zeros", "shifted"]
        .into_iter()
        .enumerate()
    {
        let mut broken = Level::tiled(512, 64, -1, 20.0, 16);
        let starts = broken.starts.take().unwrap();
        broken.starts = match damage {
            "missing" => None,
            "short" => Some(starts[1..].to_vec()),
            "zeros" => Some(vec![0; starts.len()]),
            _ => Some(starts.iter().map(|start| start + 1).collect()),
        };
        let levels = vec![
            Level::tiled(512, 64, 0, 20.0, 16),
            Level::whole(128, 16, 0, 5.0),
            broken,
            Level::whole(128, 16, -1, 5.0),
            Level::tiled(512, 64, 1, 20.0, 16),
            Level::whole(128, 16, 1, 5.0),
        ];
        let path = dir.path().join(format!("tables{case}.ndpi"));
        std::fs::write(&path, ndpi_file(&levels)).unwrap();
        let wsi = WsiFile::open(&path).unwrap();
        assert_eq!(wsi.focal_planes(), 3, "{damage}");
        for (plane, z) in [(0u32, -1), (2, 1)] {
            wsi.set_focal_plane(plane).unwrap();
            let error = mean_error(&read_level(&wsi, 0), &pattern(512, 64, z));
            assert!(error < 5.0, "{damage}: plane {plane}: {error}");
        }
    }
}

#[test]
fn planes_that_cannot_be_read_are_left_out() {
    let dir = tempfile::tempdir().unwrap();
    // Plane 1 has a level that is not a JPEG of tiles.
    let mut odd = ndpi_planes();
    // ... instead build: plane -1 fine, plane 1 with a corrupt strip.
    let mut broken = Level::tiled(512, 64, 1, 20.0, 16);
    for byte in &mut broken.jpeg[20..60] {
        *byte = 0;
    }
    let levels = vec![
        Level::tiled(512, 64, 0, 20.0, 16),
        Level::whole(128, 16, 0, 5.0),
        Level::tiled(512, 64, -1, 20.0, 16),
        broken,
    ];
    odd.clear();
    odd.extend(ndpi_file(&levels));
    let path = dir.path().join("odd.ndpi");
    std::fs::write(&path, &odd).unwrap();
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.focal_planes(), 2, "plane 1 cannot be read");
    assert_eq!(
        wsi.focal_plane(),
        1,
        "OpenSlide's plane, Z 0, is the second"
    );
    assert_eq!(
        wsi.property("hamamatsu.focal-plane[0].z-offset"),
        Some("-1")
    );
}

#[test]
fn broken_plane_tables_are_replaced_by_scanning() {
    let dir = tempfile::tempdir().unwrap();
    let (width, height) = (512u32, 64u32);
    let (jpeg, starts) = restart_jpeg(&pattern(width, height, 0), width, height, 16);
    let path = dir.path().join("strip.jpg");
    std::fs::write(&path, &jpeg).unwrap();
    let file = FileRef::path(path.clone(), false);
    let header = TiledJpeg::header_at(&file, 0, jpeg.len() as u64).unwrap();
    assert_eq!(
        (header.width, header.height, header.restart_interval),
        (512, 64, 16)
    );
    let layout = restart::Layout::of(&header, width, height).unwrap();
    assert_eq!(
        (
            layout.tile_width,
            layout.tile_height,
            layout.tiles_across,
            layout.tiles_down
        ),
        (128, 8, 4, 8)
    );
    let tiles = |hints: Option<restart::HintLoader>| -> Vec<Vec<u8>> {
        // Opened once, or for every read.
        let keep = hints.is_some();
        let jpeg = TiledJpeg::new(
            FileRef::path(path.clone(), keep),
            0,
            std::fs::metadata(&path).unwrap().len(),
            header.clone(),
            layout,
            hints,
        )
        .unwrap();
        // Out of order, so scanning starts in the middle.
        let mut order: Vec<(u32, u32)> = (0..8).flat_map(|r| (0..4).map(move |c| (c, r))).collect();
        order.reverse();
        let mut out = vec![Vec::new(); order.len()];
        for (c, r) in order {
            let chunk = jpeg.decode_tile(c, r).unwrap();
            assert_eq!((chunk.width, chunk.rows), (128, 8));
            out[(r * 4 + c) as usize] = chunk.data;
        }
        out
    };
    let table = |starts: &[u64]| -> restart::HintLoader {
        let low: Vec<u32> = starts.iter().map(|&s| s as u32).collect();
        Box::new(move || {
            Some(restart::Hints::Table {
                base: 0,
                low: low.clone(),
                high: None,
            })
        })
    };
    let truth = tiles(Some(table(&starts)));
    assert_eq!(truth, tiles(None), "scanned");
    // Starts that point elsewhere are not used: the markers are found.
    let mut wrong: Vec<u64> = starts.iter().map(|s| s + 1).collect();
    wrong.push(u64::MAX / 2);
    assert_eq!(truth, tiles(Some(table(&wrong))));
    let swapped: Vec<u64> = starts.iter().rev().copied().collect();
    assert_eq!(truth, tiles(Some(table(&swapped))));
    // Only some starts (the first of each row) are recorded, as in VMS
    // optimisation files.
    let rows: Vec<u64> = (0..8).map(|row| starts[row * 4]).collect();
    let hints: restart::HintLoader = Box::new(move || {
        Some(restart::Hints::RowStarts {
            intervals_across: 4,
            starts: rows.clone(),
        })
    });
    assert_eq!(truth, tiles(Some(hints)));
    // The decoded tiles are the image.
    let expected = pattern(width, height, 0);
    for (index, tile) in truth.iter().enumerate() {
        let (row, column) = (index / 4, index % 4);
        let mut sum = 0u64;
        for y in 0..8 {
            for x in 0..128 {
                for c in 0..3 {
                    let want = expected[((row * 8 + y) * 512 + column * 128 + x) * 3 + c];
                    let got = tile[(y * 128 + x) * 3 + c];
                    sum += u64::from(want.abs_diff(got));
                }
            }
        }
        assert!(sum as f64 / (128.0 * 8.0 * 3.0) < 4.0, "tile {index}");
    }
}

#[test]
fn recorded_offsets_have_high_bits() {
    let table = restart::Hints::Table {
        base: 100,
        low: vec![10, 20, u32::MAX],
        high: Some(vec![0, 3, u32::MAX]),
    };
    let sum = |low: u64, high: u64| Some(100 + low + (high << 32));
    assert_eq!(table.get(0), sum(10, 0));
    assert_eq!(table.get(1), sum(20, 3));
    // 100 + 2^64 - 1 overflows: no offset.
    assert_eq!(table.get(2), None);
    assert_eq!(table.get(3), None);
    assert_eq!(table.get(u64::MAX), None);
    let far = restart::Hints::Table {
        base: u64::MAX - 5,
        low: vec![10],
        high: None,
    };
    assert_eq!(far.get(0), None, "an offset that overflows");
}

#[test]
fn corrupt_headers_are_errors_not_panics() {
    let (jpeg, _) = restart_jpeg(&pattern(128, 16, 0), 128, 16, 16);
    let header = restart::Header::parse(&jpeg).unwrap();
    assert_eq!((header.mcu_width, header.mcu_height), (8, 8));
    // Truncated or damaged headers are refused, not panics.
    for cut in 0..jpeg.len().min(700) {
        let _ = restart::Header::parse(&jpeg[..cut]);
    }
    for at in 0..jpeg.len().min(700) {
        for value in [0u8, 0xFF, 0xD0, 0xC0, 0xDA] {
            let mut bad = jpeg.clone();
            bad[at] = value;
            let _ = restart::Header::parse(&bad);
        }
    }
    // Arithmetic-coded JPEGs are refused, progressive ones cannot be tiles.
    let sof = jpeg.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    let marked = |marker: u8| {
        let mut bad = jpeg.clone();
        bad[sof + 1] = marker;
        restart::Header::parse(&bad)
    };
    assert!(marked(0xC9).is_err());
    let progressive = marked(0xC2).unwrap();
    assert!(restart::Layout::of(&progressive, 128, 16).is_err());
    // One whose intervals are not tiles is one tile.
    let mut whole = encode(&pattern(128, 16, 0), 128, 16);
    let at = whole.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    whole[at + 1] = 0xC2;
    let layout = restart::Layout::of(&restart::Header::parse(&whole).unwrap(), 128, 16).unwrap();
    assert_eq!(
        (
            layout.tile_width,
            layout.tiles_down,
            layout.intervals_across
        ),
        (128, 1, 0)
    );
    // A wrong size makes no sense of tiles.
    assert!(restart::Layout::of(&header, 100, 16).is_err());
    assert!(restart::Layout::of(&header, 0, 16).is_err());
}

#[test]
fn file_names_of_layers_are_parsed() {
    assert_eq!(vms::image_position(""), Some((0, 0, 0)));
    assert_eq!(vms::image_position("(2)"), Some((2, 0, 0)));
    assert_eq!(vms::image_position("(1,2)"), Some((0, 1, 2)));
    assert_eq!(vms::image_position("(-1,1,2)"), Some((-1, 1, 2)));
    assert_eq!(vms::image_position("(1,2,3,4)"), None);
    assert_eq!(vms::image_position("(1"), None);
    assert_eq!(vms::image_position("x"), None);
    let keys = vms::parse_group(
        "\u{feff}[Other]\nImageFile=a\n[Virtual Microscope Specimen]\r\n\
         NoJpegColumns = 2\n# comment\nMapFile=map\\sfile.jpg\nImageFile(1,0)=x\\\\y.jpg\nMapFile=m2\n",
        "Virtual Microscope Specimen",
    );
    assert_eq!(keys["NoJpegColumns"], "2");
    assert_eq!(keys["MapFile"], "m2");
    assert_eq!(keys["ImageFile(1,0)"], "x\\y.jpg");
    assert!(!keys.contains_key("ImageFile"));
}

/// The key file of a VMS slide in `dir` whose layers are `layers`: a grid
/// of 2 × 1 image files (512 × 128 pixels each) per layer, a map of
/// 256 × 32 pixels, and the optimisation records of layer 0's image files.
/// Layer 2 of the test lacks one image file.
fn vms_slide(dir: &Path, layers: &[i32], incomplete_layer: Option<i32>) -> PathBuf {
    let mut key = String::from(
        "[Virtual Microscope Specimen]\r\nNoLayers=2\r\nNoJpegColumns=2\r\nNoJpegRows=1\r\n",
    );
    let mut records: Vec<u8> = Vec::new();
    for &z in layers {
        let image = pattern(1024, 128, z);
        for x in 0..2u32 {
            let mut crop = Vec::new();
            for y in 0..128u32 {
                let start = ((y * 1024 + x * 512) * 3) as usize;
                crop.extend_from_slice(&image[start..start + 512 * 3]);
            }
            let (jpeg, starts) = restart_jpeg(&crop, 512, 128, 16);
            let name = format!("l{z}_{x}.jpg");
            std::fs::write(dir.join(&name), &jpeg).unwrap();
            let incomplete = incomplete_layer == Some(z) && x == 1;
            if !incomplete {
                let position = if z == 0 {
                    if x == 0 {
                        "ImageFile".to_string()
                    } else {
                        format!("ImageFile({x},0)")
                    }
                } else {
                    format!("ImageFile({z},{x},0)")
                };
                key += &format!("{position}={name}\r\n");
            }
            if z == 0 {
                // One record per tile row: its first interval's offset.
                for row in 0..16u64 {
                    let mut record = (starts[row as usize * 4]).to_le_bytes().to_vec();
                    record.extend([0u8; 32]);
                    records.extend(record);
                }
            }
        }
    }
    let (map, _) = restart_jpeg(&pattern(256, 32, 0), 256, 32, 8);
    std::fs::write(dir.join("map.jpg"), &map).unwrap();
    // The last record of the file is missing, as in real files.
    records.truncate(records.len() - 40);
    std::fs::write(dir.join("opt.dat"), &records).unwrap();
    key += "MapFile=map.jpg\r\nOptimisationFile=opt.dat\r\nPhysicalWidth=0\r\n";
    let path = dir.join("slide.vms");
    std::fs::write(&path, key).unwrap();
    path
}

#[test]
fn vms_layers_are_added_and_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = vms_slide(dir.path(), &[0, 1, 2], Some(2));
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.properties().vendor.as_deref(), Some("hamamatsu"));
    let levels: Vec<(u64, u64)> = wsi
        .properties()
        .levels
        .iter()
        .map(|l| (l.width, l.height))
        .collect();
    assert_eq!(
        levels,
        [
            (1024, 128),
            (512, 64),
            (256, 32),
            (128, 16),
            (64, 8),
            (32, 4)
        ]
    );
    // Layer 2 lacks an image file and is left out.
    assert_eq!(wsi.focal_planes(), 2);
    assert_eq!(wsi.focal_plane(), 0, "layer 0 is OpenSlide's plane");
    assert_eq!(wsi.property("hamamatsu.focal-plane[0].layer"), Some("0"));
    assert_eq!(wsi.property("hamamatsu.focal-plane[1].layer"), Some("1"));
    // Layer 1: level 0 and 1 from the image files, 2 on from level 1.
    wsi.set_focal_plane(1).unwrap();
    let mut rgb = pattern(1024, 128, 1);
    let mut size = (1024u32, 128u32);
    for level in 0..6 {
        let actual = read_level(&wsi, level);
        let error = mean_error(&actual, &rgb);
        assert!(error < 5.0, "layer 1 level {level}: {error}");
        rgb = shrunk(&rgb, size.0, size.1, 2);
        size = (size.0 / 2, size.1 / 2);
    }
    // Layer 0 is read by OpenSlide: levels 1 and 2 as the base and the map
    // (which holds the same pattern) ...
    wsi.set_focal_plane(0).unwrap();
    let base = read_level(&wsi, 1);
    let error = mean_error(&base, &shrunk(&pattern(1024, 128, 0), 1024, 128, 2));
    assert!(error < 5.0, "{error}");
    let map = read_level(&wsi, 2);
    let error = mean_error(&map, &pattern(256, 32, 0));
    assert!(error < 5.0, "{error}");
    // ... and the same through eov's decoder of the same files (the
    // optimisation file's offsets are used).
    let worst = compare_with_openslide(&wsi);
    assert!(worst < 3.0, "{worst}");
}

#[test]
fn vms_slides_with_one_layer_stay_as_openslide_opened_them() {
    let dir = tempfile::tempdir().unwrap();
    let path = vms_slide(dir.path(), &[0], None);
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.focal_planes(), 1);
    assert!(wsi.property("hamamatsu.focal-planes").is_none());
    assert!(find_stack(&path, 2).unwrap().is_none());
}

#[test]
fn planes_are_read_from_many_threads_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = vms_slide(dir.path(), &[0, 1], None);
    let reference = WsiFile::open(&path).unwrap();
    reference.set_focal_plane(1).unwrap();
    let levels: Vec<Vec<u8>> = (0..4).map(|level| read_level(&reference, level)).collect();
    for round in 0..4 {
        // A slide of its own: nothing is scanned or decoded yet.
        let slide = WsiFile::open_exclusive(&path).unwrap();
        slide.set_focal_plane(1).unwrap();
        std::thread::scope(|scope| {
            for thread in 0..12u32 {
                let (slide, levels) = (&slide, &levels);
                scope.spawn(move || {
                    for step in 0..6u32 {
                        let seed = thread * 101 + step * 53 + round;
                        let level = (seed % 4) as usize;
                        let info = &slide.properties().levels[level];
                        let (w, h) = (info.width as u32, info.height as u32);
                        let (rw, rh) = (w.min(80), h.min(40));
                        let x = seed * 37 % (w - rw + 1);
                        let y = seed * 29 % (h - rh + 1);
                        let scale = info.downsample as i64;
                        let part = slide
                            .read_region_with(
                                i64::from(x) * scale,
                                i64::from(y) * scale,
                                level as u32,
                                rw,
                                rh,
                                AlphaMode::Straight,
                            )
                            .unwrap();
                        for row in 0..rh as usize {
                            let a = &part[row * rw as usize * 4..][..rw as usize * 4];
                            let from = ((y as usize + row) * w as usize + x as usize) * 4;
                            let b = &levels[level][from..][..rw as usize * 4];
                            assert_eq!(a, b, "level {level} row {row}");
                        }
                    }
                });
            }
        });
    }
}

#[test]
fn vms_grids_are_bounded() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("huge.vms");
    // 160000 image files per layer.
    std::fs::write(
        &path,
        "[Virtual Microscope Specimen]\nNoJpegColumns=400\nNoJpegRows=400\n",
    )
    .unwrap();
    assert!(vms::stack(&path, 2).is_err());
    // 100 image files in each of a thousand layers.
    let mut key = String::from("[Virtual Microscope Specimen]\nNoJpegColumns=10\nNoJpegRows=10\n");
    for z in 0..1000 {
        key += &format!("ImageFile({z},0,0)=a.jpg\n");
    }
    std::fs::write(&path, &key).unwrap();
    assert!(vms::stack(&path, 2).is_err());
    // A key file that is not one, or whose grid makes no sense.
    for bad in [
        "",
        "[Virtual Microscope Specimen]\nNoJpegColumns=0\nNoJpegRows=1\n",
        "[Virtual Microscope Specimen]\nNoJpegColumns=-3\nNoJpegRows=2\nImageFile=x\n",
        "[Virtual Microscope Specimen]\nNoJpegColumns=1\nNoJpegRows=1\nImageFile=x\nImageFile(1,0,0)=y\n",
    ] {
        std::fs::write(&path, bad).unwrap();
        // The last one names files that are not there: no layers, no panic.
        let _ = vms::stack(&path, 1);
    }
}

#[test]
fn vms_file_names_stay_in_the_slide_directory() {
    let dir = tempfile::tempdir().unwrap();
    let path = vms_slide(dir.path(), &[0, 1], None);
    let mut key = std::fs::read_to_string(&path).unwrap();
    key = key.replace("ImageFile(1,0,0)=l1_0.jpg", "ImageFile(1,0,0)=../l1_0.jpg");
    std::fs::write(&path, &key).unwrap();
    // The outside file is not read: layer 1 is left out.
    assert!(vms::stack(&path, 2).unwrap().is_none());
    key = key.replace("../l1_0.jpg", "/etc/passwd");
    std::fs::write(&path, &key).unwrap();
    assert!(vms::stack(&path, 2).unwrap().is_none());
}

#[test]
fn damaged_files_are_never_a_panic() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = ndpi_planes();
    let path = dir.path().join("fuzz.ndpi");
    // Deterministic pseudo-random damage of the IFDs (the end of the
    // file) and the JPEG headers (after the header): whatever happens,
    // the result is an error or planes that fail to read, never a panic.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for round in 0..400 {
        let mut bad = bytes.clone();
        for _ in 0..1 + next() % 8 {
            let at = if round % 2 == 0 {
                // Within the IFDs, at the end of the file.
                let tail = 900.min(bad.len());
                bad.len() - tail + (next() as usize % tail)
            } else {
                next() as usize % bad.len()
            };
            bad[at] = next() as u8;
        }
        if next() % 5 == 0 {
            bad.truncate((next() as usize % bad.len()).max(1));
        }
        std::fs::write(&path, &bad).unwrap();
        // Parsing the file (as `extend` does), building the planes and
        // reading tiles of every plane.
        let Ok(Some(stack)) = find_stack(&path, 1) else {
            continue;
        };
        let levels = vec![
            crate::wsi::WsiLevel {
                level: 0,
                width: 512,
                height: 64,
                downsample: 1.0,
                tile_width: Some(128),
                tile_height: Some(8),
                synthetic: false,
            };
            1
        ];
        // Geometry rarely matches after damage; reading tiles of the grids
        // directly is what could go wrong.
        for plane in stack.planes {
            for grid in plane.natives.into_iter().flatten() {
                for column in 0..grid.tiles_across.min(6) {
                    for row in 0..grid.tiles_down.min(6) {
                        if let Some((index, c, r)) = grid.locate(column, row)
                            && let Some(jpeg) = grid.jpeg(index)
                        {
                            let _ = jpeg.decode_tile(c, r);
                        }
                    }
                }
            }
        }
        if let Ok(Some(stack)) = find_stack(&path, 1) {
            let _ = ZStack::build(&path, stack, &levels, 1);
        }
    }
}

// ---------------------------------------------------------------------------
// Real samples: run with `EOV_NDPI_SAMPLE=…/CMU-1.ndpi` and/or
// `EOV_VMS_SAMPLE=…/*.vms` and `cargo test -p eov-common --offline --lib --
// --ignored --nocapture formats::zplanes`; overview PNGs and the
// multi-plane test files go to `EOV_ZPLANES_OUT` (a directory on the
// samples' file system), when set.

/// Writes `rgba` (straight) as a PNG over white under `EOV_ZPLANES_OUT`, if
/// that is set.
fn save_png(name: &str, rgba: &[u8], width: u32, height: u32) {
    let Some(dir) = sample("EOV_ZPLANES_OUT") else {
        return;
    };
    let mut rgb = Vec::with_capacity(rgba.len() / 4 * 3);
    for px in rgba.as_chunks::<4>().0 {
        for c in 0..3 {
            let a = u32::from(px[3]);
            rgb.push(((u32::from(px[c]) * a + 255 * (255 - a)) / 255) as u8);
        }
    }
    let path = dir.join(name);
    image::RgbImage::from_raw(width, height, rgb)
        .unwrap()
        .save(&path)
        .unwrap();
    println!("wrote {}", path.display());
}

#[test]
fn damaged_vms_slides_are_never_a_panic() {
    let dir = tempfile::tempdir().unwrap();
    let path = vms_slide(dir.path(), &[0, 1], None);
    let key = std::fs::read(&path).unwrap();
    let jpeg_path = dir.path().join("l1_0.jpg");
    let jpeg = std::fs::read(&jpeg_path).unwrap();
    let opt = std::fs::read(dir.path().join("opt.dat")).unwrap();
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..300 {
        let mut bad_key = key.clone();
        for _ in 0..1 + next() % 6 {
            let at = next() as usize % bad_key.len();
            bad_key[at] = if next() % 11 == 0 {
                b'\n'
            } else {
                b' ' + (next() % 90) as u8
            };
        }
        std::fs::write(&path, &bad_key).unwrap();
        let mut bad_jpeg = jpeg.clone();
        for _ in 0..next() % 6 {
            let at = next() as usize % bad_jpeg.len();
            bad_jpeg[at] = next() as u8;
        }
        std::fs::write(&jpeg_path, &bad_jpeg).unwrap();
        let mut bad_opt = opt.clone();
        for _ in 0..next() % 6 {
            let at = next() as usize % bad_opt.len();
            bad_opt[at] = next() as u8;
        }
        bad_opt.truncate(next() as usize % (bad_opt.len() + 1));
        std::fs::write(dir.path().join("opt.dat"), &bad_opt).unwrap();
        let Ok(Some(stack)) = vms::stack(&path, 1) else {
            continue;
        };
        for plane in stack.planes {
            for grid in plane.natives.into_iter().flatten() {
                for column in 0..grid.tiles_across.min(3) {
                    for row in 0..grid.tiles_down.min(3) {
                        if let Some((index, c, r)) = grid.locate(column, row)
                            && let Some(jpeg) = grid.jpeg(index)
                        {
                            let _ = jpeg.decode_tile(c, r);
                        }
                    }
                }
            }
        }
    }
}

/// The level-0 corner of the most colourful 512 × 512 area at level 0 of
/// the slide, judged from `rgba`, the level of `level` of it.
fn colourful_place(rgba: &[u8], width: usize, level: &crate::wsi::WsiLevel) -> (i64, i64) {
    let cell = 24usize;
    let columns = width / cell;
    let rows = rgba.len() / 4 / width / cell;
    let mut best = (0u32, 0usize, 0usize);
    for row in 0..rows {
        for column in 0..columns {
            let mut sum = 0u32;
            for y in row * cell..(row + 1) * cell {
                for x in column * cell..(column + 1) * cell {
                    let px = &rgba[(y * width + x) * 4..][..4];
                    let (max, min) = (px[0].max(px[1]).max(px[2]), px[0].min(px[1]).min(px[2]));
                    sum += u32::from(max - min);
                }
            }
            if sum > best.0 {
                best = (sum, column, row);
            }
        }
    }
    let side = level.downsample * cell as f64 / 2.0;
    let at =
        |cell_index: usize| ((cell_index * cell) as f64 * level.downsample + side - 256.0) as i64;
    (at(best.1), at(best.2))
}

/// The overview of each plane (a whole level and a full-resolution crop)
/// of the slide at `path`, saved under `EOV_ZPLANES_OUT`, and the mean
/// difference of every plane's pixels from the first's (the planes of the
/// test files hold the same data) at places of each level that OpenSlide's
/// plane reads natively.
fn overview(wsi: &WsiFile, name: &str) {
    let count = wsi.focal_planes();
    let coarsest = wsi.properties().levels.len() - 1;
    let overview_level = (0..=coarsest)
        .rev()
        .find(|&l| wsi.properties().levels[l].width >= 700)
        .unwrap();
    let level = wsi.properties().levels[overview_level].clone();
    let mut crop_at = None;
    for plane in 0..count {
        wsi.set_focal_plane(plane).unwrap();
        let started = std::time::Instant::now();
        let rgba = read_level(wsi, overview_level);
        if crop_at.is_none() {
            crop_at = Some(colourful_place(&rgba, level.width as usize, &level));
        }
        println!(
            "{name}: plane {plane}: level {overview_level} ({} × {}) in {:?}",
            level.width,
            level.height,
            started.elapsed()
        );
        save_png(
            &format!("{name}_plane{plane}_overview.png"),
            &rgba,
            level.width as u32,
            level.height as u32,
        );
        let (x, y) = crop_at.unwrap();
        let crop = wsi
            .read_region_with(x, y, 0, 512, 512, AlphaMode::Straight)
            .unwrap();
        save_png(&format!("{name}_plane{plane}_crop.png"), &crop, 512, 512);
        // The same place at 1/8.
        let mid = (0..wsi.properties().levels.len())
            .find(|&l| wsi.properties().levels[l].downsample >= 7.5)
            .unwrap_or(overview_level);
        let downsample = wsi.properties().levels[mid].downsample;
        let at = |v: i64| (v as f64 / downsample * downsample).round() as i64;
        let crop = wsi
            .read_region_with(at(x), at(y), mid as u32, 512, 512, AlphaMode::Straight)
            .unwrap();
        save_png(
            &format!("{name}_plane{plane}_level{mid}.png"),
            &crop,
            512,
            512,
        );
    }
}

/// The largest mean difference between the pixels of plane `a` and plane
/// `b` of `wsi` at places spread over its level `level`, and the mean.
fn planes_difference(wsi: &WsiFile, a: u32, b: u32, level: usize) -> f64 {
    let info = wsi.properties().levels[level].clone();
    let side = 400u32.min(info.width as u32).min(info.height as u32);
    let mut worst: f64 = 0.0;
    for k in 0..6u64 {
        let lx = (info.width - u64::from(side)) * (k * 37 % 101) / 101;
        let ly = (info.height - u64::from(side)) * (k * 61 % 97) / 97;
        let x = (lx as f64 * info.downsample).round() as i64;
        let y = (ly as f64 * info.downsample).round() as i64;
        let read = |plane: u32| {
            wsi.set_focal_plane(plane).unwrap();
            wsi.read_region_with(x, y, level as u32, side, side, AlphaMode::Straight)
                .unwrap()
        };
        let (mean, _, differing) = difference(&read(a), &read(b));
        worst = worst.max(mean);
        assert!(
            differing * 2 < (side * side) as usize,
            "alpha differs at level {level}"
        );
    }
    worst
}

/// Copies the NDPI file at `source` to `target` with copies of its pyramid
/// IFDs (of focal plane 0) for the focal planes `zs`, which point at the
/// same strips (only tag 65424 differs).
fn add_ndpi_planes(source: &Path, target: &Path, zs: &[i32]) {
    use std::io::{Read, Seek, SeekFrom, Write};
    std::fs::copy(source, target).unwrap();
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(target)
        .unwrap();
    let read_at = |file: &mut std::fs::File, at: u64, len: usize| -> Vec<u8> {
        let mut buf = vec![0u8; len];
        file.seek(SeekFrom::Start(at)).unwrap();
        file.read_exact(&mut buf).unwrap();
        buf
    };
    let u64_at = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
    let mut next = u64_at(&read_at(&mut file, 4, 8));
    let mut pyramid: Vec<Vec<u8>> = Vec::new();
    let mut last_next_at = 4;
    while next != 0 {
        let count = u16::from_le_bytes(read_at(&mut file, next, 2).try_into().unwrap()) as usize;
        let raw = read_at(&mut file, next, 2 + count * 12 + 8 + count * 4);
        let mut lens = None;
        for i in 0..count {
            let e = &raw[2 + i * 12..2 + i * 12 + 12];
            let tag = u16::from_le_bytes([e[0], e[1]]);
            if tag == 65421 {
                lens = Some(f32::from_le_bytes(e[8..12].try_into().unwrap()));
            }
        }
        last_next_at = next + 2 + count as u64 * 12;
        next = u64_at(&read_at(&mut file, last_next_at, 8));
        if lens.is_some_and(|lens| lens > 0.0) {
            pyramid.push(raw);
        }
    }
    let mut end = file.seek(SeekFrom::End(0)).unwrap();
    let mut appended: Vec<(u64, Vec<u8>)> = Vec::new();
    for &z in zs {
        for ifd in &pyramid {
            let mut ifd = ifd.clone();
            let count = u16::from_le_bytes([ifd[0], ifd[1]]) as usize;
            for i in 0..count {
                let at = 2 + i * 12;
                if u16::from_le_bytes([ifd[at], ifd[at + 1]]) == 65424 {
                    ifd[at + 8..at + 12].copy_from_slice(&z.to_le_bytes());
                }
            }
            end += end % 2;
            appended.push((end, ifd.clone()));
            end += ifd.len() as u64;
        }
    }
    for (i, (at, ifd)) in appended.iter().enumerate() {
        let mut ifd = ifd.clone();
        let next = appended.get(i + 1).map_or(0, |(at, _)| *at);
        let count = u16::from_le_bytes([ifd[0], ifd[1]]) as usize;
        let at_next = 2 + count * 12;
        ifd[at_next..at_next + 8].copy_from_slice(&next.to_le_bytes());
        file.seek(SeekFrom::Start(*at)).unwrap();
        file.write_all(&ifd).unwrap();
    }
    file.seek(SeekFrom::Start(last_next_at)).unwrap();
    file.write_all(&appended[0].0.to_le_bytes()).unwrap();
}

/// Writes a copy of the VMS slide at `source` to `dir` (hard links of its
/// files) with layers -1 and 1 whose image files are layer 0's, and returns
/// its key file.
fn add_vms_layers(source: &Path, dir: &Path, name: &str) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let text = std::fs::read_to_string(source).unwrap();
    let source_dir = source.parent().unwrap();
    for entry in std::fs::read_dir(source_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e != "vms") {
            let link = dir.join(path.file_name().unwrap());
            if !link.exists() {
                std::fs::hard_link(&path, &link).unwrap();
            }
        }
    }
    let mut out = String::new();
    let mut extra = String::new();
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        out += &format!("{line}\r\n");
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let Some(suffix) = key.strip_prefix("ImageFile") else {
            continue;
        };
        let Some((0, x, y)) = vms::image_position(suffix) else {
            continue;
        };
        for z in [-1, 1] {
            extra += &format!("ImageFile({z},{x},{y})={value}\r\n");
        }
    }
    // The keys of the key file follow NoLayers; the extra ones go at the end.
    out += &extra;
    let path = dir.join(name);
    std::fs::write(&path, out).unwrap();
    path
}

#[test]
#[ignore]
fn ndpi_sample_with_planes() {
    let Some(source) = sample("EOV_NDPI_SAMPLE") else {
        eprintln!("EOV_NDPI_SAMPLE is not set");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let out = sample("EOV_ZPLANES_OUT").unwrap_or_else(|| dir.path().to_path_buf());
    let path = out.join("CMU-1-3planes.ndpi");
    add_ndpi_planes(&source, &path, &[-1, 1]);
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.focal_planes(), 3);
    assert_eq!(wsi.focal_plane(), 1);
    assert_eq!(wsi.property("hamamatsu.focal-planes"), Some("3"));
    assert_eq!(
        wsi.property("hamamatsu.focal-plane[0].z-offset"),
        Some("-1")
    );
    assert_eq!(wsi.property("hamamatsu.focal-plane[2].z-offset"), Some("1"));
    for (index, level) in wsi.properties().levels.iter().enumerate() {
        let difference =
            planes_difference(&wsi, 0, 1, index).max(planes_difference(&wsi, 2, 1, index));
        println!(
            "NDPI level {index} ({} × {}, 1/{}): planes 0 and 2 differ from OpenSlide's \
             plane by at most {difference:.3} (mean)",
            level.width, level.height, level.downsample
        );
        assert!(difference < 1.0, "level {index}: {difference}");
    }
    overview(&wsi, "ndpi");
    if sample("EOV_ZPLANES_OUT").is_none() {
        std::fs::remove_file(&path).ok();
    }
}

#[test]
#[ignore]
fn vms_sample_with_layers() {
    let Some(source) = sample("EOV_VMS_SAMPLE") else {
        eprintln!("EOV_VMS_SAMPLE is not set");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let out = sample("EOV_ZPLANES_OUT").unwrap_or_else(|| dir.path().to_path_buf());
    let path = add_vms_layers(&source, &out.join("vms3"), "CMU-1-3layers.vms");
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.focal_planes(), 3);
    assert_eq!(wsi.focal_plane(), 1);
    assert_eq!(wsi.property("hamamatsu.focal-planes"), Some("3"));
    assert_eq!(wsi.property("hamamatsu.focal-plane[0].layer"), Some("-1"));
    assert_eq!(wsi.property("hamamatsu.focal-plane[2].layer"), Some("1"));
    // Levels 0 to 2 are the image files' own; the rest of layers ±1 is
    // filtered from them (OpenSlide's plane has the scanner's own map).
    for (index, level) in wsi.properties().levels.iter().enumerate() {
        let difference =
            planes_difference(&wsi, 0, 1, index).max(planes_difference(&wsi, 2, 1, index));
        println!(
            "VMS level {index} ({} × {}, 1/{}): layers differ from OpenSlide's plane by at \
             most {difference:.3} (mean)",
            level.width, level.height, level.downsample
        );
        if index < 3 {
            assert!(difference < 1.0, "level {index}: {difference}");
        } else {
            assert!(difference < 12.0, "level {index}: {difference}");
        }
    }
    overview(&wsi, "vms");
}

/// Run with `EOV_NDPI_SAMPLE=…/CMU-1.ndpi cargo test -p eov-common
/// --release -- --ignored ndpi_sample`.
#[test]
#[ignore]
fn ndpi_sample_plane_matches_openslide() {
    let Some(path) = sample("EOV_NDPI_SAMPLE") else {
        eprintln!("EOV_NDPI_SAMPLE is not set");
        return;
    };
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.focal_planes(), 1, "the sample has one plane");
    let worst = compare_with_openslide(&wsi);
    assert!(worst < 1.5, "{worst}");
}

/// Run with `EOV_VMS_SAMPLE=…/*.vms cargo test -p eov-common --release
/// -- --ignored vms_sample`.
#[test]
#[ignore]
fn vms_sample_plane_matches_openslide() {
    let Some(path) = sample("EOV_VMS_SAMPLE") else {
        eprintln!("EOV_VMS_SAMPLE is not set");
        return;
    };
    let wsi = WsiFile::open(&path).unwrap();
    assert_eq!(wsi.focal_planes(), 1, "the sample has one plane");
    let worst = compare_with_openslide(&wsi);
    assert!(worst < 1.5, "{worst}");
}
