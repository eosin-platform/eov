//! Tests of the VSI reader on synthetic slides (written here, with the
//! builders of [`super::tags`], [`super::ets`] and [`super::codec`]), and
//! ignored tests on real samples.

use super::codec::encode;
use super::ets::build::{EtsSpec, TileSpec, write as write_ets};
use super::tags::build::{Spec, double, doubles, indexed, int, long, set, text, u32s, volume};
use super::*;
use crate::WsiFile;
use crate::file_id::slide_member_files;

/// The error opening `path` gives.
fn open_error(path: &Path) -> Error {
    match open(path) {
        Ok(_) => panic!("{} opened", path.display()),
        Err(error) => error,
    }
}

/// Writes `_<stem>_` and the `.vsi` file with `stacks` under `dir`.
fn write_slide(dir: &Path, stem: &str, stacks: Vec<Spec>, ets: &[(i32, Vec<u8>)]) -> PathBuf {
    let root = volume(&[
        set(
            2,
            vec![
                text(11, "Test document"),
                text(34, "VS200 ASW"),
                text(35, "4.1"),
                long(14, 1_674_037_758),
            ],
        ),
        Spec::Volume(2000, 0, Some(0), stacks),
    ]);
    let mut file = Vec::new();
    file.extend_from_slice(b"II*\0");
    file.extend_from_slice(&0u32.to_le_bytes());
    file.extend_from_slice(&root);
    let path = dir.join(format!("{stem}.vsi"));
    std::fs::write(&path, file).unwrap();
    for (id, bytes) in ets {
        let folder = dir.join(format!("_{stem}_")).join(format!("stack{id}"));
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("frame_t.ets"), bytes).unwrap();
    }
    path
}

/// An image's metadata: `stack<id>` named `name`, of `kind`, `size` pixels
/// and the extra dimensions `dims`, with more fields of its volume.
fn image_meta(
    id: i32,
    name: &str,
    kind: i32,
    size: (u32, u32),
    dims: &[u32],
    mut more: Vec<Spec>,
) -> Spec {
    let mut fields = vec![
        u32s(2003, 8195, dims),
        indexed(
            2002,
            0,
            vec![set(2018, vec![u32s(2053, 259, &[0, 0, size.0, size.1])])],
        ),
        set(
            2005,
            vec![
                doubles(2019, 260, &[0.25, 0.26]),
                text(2020, "10^-6m^1"),
                long(2015, 1_674_040_300),
                text(2030, name),
                int(2074, kind),
                set(
                    2043,
                    vec![set(
                        1,
                        vec![set(
                            120114,
                            vec![
                                double(120060, 20.0),
                                double(120061, 0.8),
                                text(120063, "UPLXAPO"),
                            ],
                        )],
                    )],
                ),
            ],
        ),
    ];
    fields.append(&mut more);
    indexed(2001, id, fields)
}

/// A channel of a channel dimension.
fn channel_meta(index: i32, name: &str, rgb: [u8; 3], emission: f64) -> Spec {
    let table: Vec<u8> = (0..=255u32)
        .flat_map(|i| {
            let scale = |c: u8| (u32::from(c) * i / 255) as u8;
            [scale(rgb[2]), scale(rgb[1]), scale(rgb[0])]
        })
        .collect();
    indexed(
        2008,
        index,
        vec![
            text(2419, name),
            set(2004, vec![Spec::Bytes(268_435_458, 270, table)]),
            set(
                2417,
                vec![text(268_435_456, "10^-9m^1"), double(268_435_458, emission)],
            ),
        ],
    )
}

/// A focal-plane dimension at `position`.
fn z_meta(position: i32, start: f64, step: f64) -> Spec {
    let value = |tag: i32, value: f64| {
        set(
            tag,
            vec![text(268_435_456, "10^-6m^1"), double(268_435_458, value)],
        )
    };
    indexed(
        2007,
        position,
        vec![indexed(
            2008,
            0,
            vec![
                int(2025, 2012),
                int(2026, 2013),
                value(2012, start),
                value(2013, step),
            ],
        )],
    )
}

/// Pixel (x, y) of level `level` of the brightfield test image.
fn colour(x: u32, y: u32, level: u32) -> [u8; 3] {
    [
        (x * 2 % 256) as u8,
        (y * 2 % 256) as u8,
        (level * 60 + 20) as u8,
    ]
}

/// A 300 × 200 RGB JPEG pyramid of 128-pixel tiles, three levels.
fn brightfield_ets() -> Vec<u8> {
    let (w, h, side) = (300u32, 200u32, 128u32);
    let mut tiles = Vec::new();
    for level in 0..3u32 {
        let (lw, lh) = (w.div_ceil(1 << level), h.div_ceil(1 << level));
        for row in 0..lh.div_ceil(side) {
            for column in 0..lw.div_ceil(side) {
                let mut rgb = Vec::new();
                for y in 0..side {
                    for x in 0..side {
                        let (px, py) = (column * side + x, row * side + y);
                        if px < lw && py < lh {
                            rgb.extend_from_slice(&colour(px, py, level));
                        } else {
                            rgb.extend_from_slice(&[238; 3]);
                        }
                    }
                }
                tiles.push(TileSpec {
                    coords: vec![column, row, 0, level],
                    data: encode::jpeg(side, side, &rgb),
                });
            }
        }
    }
    write_ets(
        &EtsSpec {
            pixel_type: 2,
            components: 3,
            compression: 2,
            tile: (side, side),
            background: vec![238, 238, 238],
            sizes: vec![w, h],
            ndim: 4,
        },
        &tiles,
    )
}

/// A grey (one 8-bit sample) JPEG pyramid of one level, `w` × `h`.
fn grey_ets(w: u32, h: u32, value: u8) -> Vec<u8> {
    let side = 64;
    let mut tiles = Vec::new();
    for row in 0..h.div_ceil(side) {
        for column in 0..w.div_ceil(side) {
            let rgb = vec![value; (side * side) as usize];
            let mut out = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 95)
                .encode(&rgb, side, side, image::ExtendedColorType::L8)
                .unwrap();
            tiles.push(TileSpec {
                coords: vec![column, row, 0, 0],
                data: out,
            });
        }
    }
    write_ets(
        &EtsSpec {
            pixel_type: 2,
            components: 1,
            compression: 2,
            tile: (side, side),
            background: vec![255],
            sizes: vec![w, h],
            ndim: 4,
        },
        &tiles,
    )
}

fn brightfield_slide(dir: &Path) -> PathBuf {
    let stacks = vec![
        image_meta(1, "Label", 256, (100, 60), &[], vec![]),
        image_meta(10000, "Overview", 1, (64, 64), &[], vec![]),
        image_meta(10002, "20x_BF_01", 0, (300, 200), &[], vec![]),
        image_meta(10003, "20x FocusMap", 4, (8, 8), &[], vec![]),
        image_meta(10005, "20x_BF_02", 0, (300, 200), &[], vec![]),
    ];
    let main = brightfield_ets();
    write_slide(
        dir,
        "slide",
        stacks,
        &[
            (1, grey_ets(100, 60, 200)),
            (10000, brightfield_ets()),
            (10002, main.clone()),
            (10005, main),
        ],
    )
}

#[test]
fn brightfield_slides_open_with_levels_metadata_and_associated_images() {
    let dir = tempfile::tempdir().unwrap();
    let path = brightfield_slide(dir.path());
    assert_eq!(claim(&path), Claim::Own);
    let wsi = WsiFile::open_exclusive(&path).unwrap();
    let properties = wsi.properties();
    assert_eq!(properties.vendor.as_deref(), Some(VENDOR));
    assert_eq!((properties.width, properties.height), (300, 200));
    let sizes: Vec<_> = properties
        .levels
        .iter()
        .map(|l| (l.width, l.height))
        .collect();
    assert_eq!(sizes, vec![(300, 200), (150, 100), (75, 50)]);
    assert_eq!(properties.levels[0].tile_width, Some(128));
    assert_eq!(properties.mpp_x, Some(0.25));
    assert_eq!(properties.mpp_y, Some(0.26));
    assert_eq!(properties.objective_power, Some(20.0));
    assert_eq!(
        properties.scan_date.as_deref(),
        Some("2023-01-18 11:11:40 UTC")
    );
    assert_eq!(properties.background_color, [238, 238, 238]);
    assert!(!wsi.is_multichannel());
    assert_eq!(wsi.property("vsi.image.name"), Some("20x_BF_01"));
    assert_eq!(
        wsi.property("vsi.image.file"),
        Some("stack10002/frame_t.ets")
    );
    assert_eq!(
        wsi.property("vsi.other-images"),
        Some("\"20x_BF_02\" (stack10005)")
    );
    assert_eq!(wsi.property("vsi.software"), Some("VS200 ASW 4.1"));
    assert_eq!(wsi.property("vsi.objective.name"), Some("UPLXAPO"));
    assert_eq!(wsi.property("vsi.compression"), Some("JPEG"));

    // Pixels at every level, across a tile seam at level 0.
    for level in 0..3u32 {
        let scale = 1i64 << level;
        for (x, y) in [(5u32, 7u32), (40, 20), (60, 40)] {
            let region = wsi
                .read_region(i64::from(x) * scale, i64::from(y) * scale, level, 1, 1)
                .unwrap();
            let expected = colour(x, y, level);
            for (a, b) in region[..3].iter().zip(expected) {
                assert!(
                    a.abs_diff(b) <= 6,
                    "level {level} ({x}, {y}): {region:?} vs {expected:?}"
                );
            }
        }
    }
    let seam = wsi.read_region(126, 60, 0, 4, 1).unwrap();
    for (i, px) in seam.as_chunks::<4>().0.iter().enumerate() {
        let expected = colour(126 + i as u32, 60, 0);
        assert!(
            px[0].abs_diff(expected[0]) <= 6 && px[1].abs_diff(expected[1]) <= 6,
            "{px:?}"
        );
    }

    // The label (grey) and the overview are associated images.
    let names: Vec<&str> = wsi
        .associated_images()
        .iter()
        .map(|i| i.name.as_str())
        .collect();
    assert_eq!(names, ["label", "macro"]);
    let label = wsi.read_associated_image("label").unwrap();
    assert_eq!((label.width, label.height), (100, 60));
    assert!(label.pixels[..3].iter().all(|v| v.abs_diff(200) <= 3));
    let overview = wsi.read_associated_image("macro").unwrap();
    assert_eq!((overview.width, overview.height), (300, 200));
    assert!(wsi.read_associated_image("thumbnail").is_err());

    // The slide's identity covers the files it reads, not the ones it
    // ignores.
    let members = slide_member_files(&path, Some(VENDOR)).unwrap();
    let names: Vec<String> = members
        .iter()
        .map(|m| {
            m.strip_prefix(dir.path())
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect();
    assert_eq!(
        names,
        [
            "slide.vsi",
            "_slide_/stack10002/frame_t.ets",
            "_slide_/stack1/frame_t.ets",
            "_slide_/stack10000/frame_t.ets",
        ]
    );
    let identity = wsi.identity().unwrap();
    assert!(identity.key().starts_with("eov-slide-1:"));
}

/// A fluorescence image of 2 focal planes × 3 channels (16-bit), 2 levels.
fn fluorescence_slide(
    dir: &Path,
    compression: u32,
    encode_tile: impl Fn(&[u16]) -> Vec<u8>,
) -> PathBuf {
    let side = 32u32;
    let (w, h) = (70u32, 40u32);
    let mut tiles = Vec::new();
    for level in 0..2u32 {
        let (lw, lh) = (w.div_ceil(1 << level), h.div_ceil(1 << level));
        for z in 0..2u32 {
            for c in 0..3u32 {
                for row in 0..lh.div_ceil(side) {
                    for column in 0..lw.div_ceil(side) {
                        let mut values = Vec::new();
                        for y in 0..side {
                            for x in 0..side {
                                values.push(sample(column * side + x, row * side + y, z, c, level));
                            }
                        }
                        tiles.push(TileSpec {
                            coords: vec![column, row, z, c, level],
                            data: encode_tile(&values),
                        });
                    }
                }
            }
        }
    }
    let ets = write_ets(
        &EtsSpec {
            pixel_type: 4,
            components: 1,
            compression,
            tile: (side, side),
            background: vec![0, 0],
            sizes: vec![w, h, 2, 3],
            ndim: 5,
        },
        &tiles,
    );
    let stacks = vec![image_meta(
        10002,
        "20x_DAPI, FITC, Cy5_Z_01",
        64,
        (w, h),
        &[2, 3],
        vec![
            z_meta(0, -2.0, 2.0),
            indexed(
                2007,
                1,
                vec![
                    channel_meta(0, "DAPI", [0, 0, 255], 455.0),
                    channel_meta(1, "FITC", [0, 255, 0], 518.0),
                    channel_meta(2, "Cy5", [255, 0, 0], 670.0),
                ],
            ),
        ],
    )];
    write_slide(dir, "fl", stacks, &[(10002, ets)])
}

/// The value of channel `c` at (x, y) of focal plane `z` and level.
fn sample(x: u32, y: u32, z: u32, c: u32, level: u32) -> u16 {
    (1000 * c + 100 * z + 10 * level + x + y) as u16
}

fn raw16(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn fluorescence_slides_open_with_channels_and_focal_planes() {
    for (compression, encoder) in [
        (0u32, raw16 as fn(&[u16]) -> Vec<u8>),
        (8, |values: &[u16]| encode::png16(32, 32, values)),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = fluorescence_slide(dir.path(), compression, encoder);
        let wsi = WsiFile::open_exclusive(&path).unwrap();
        assert!(wsi.is_multichannel());
        let set = wsi.channels().unwrap();
        assert_eq!(set.sample_type, SampleType::U16);
        let names: Vec<&str> = set.channels.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["DAPI", "FITC", "Cy5"]);
        assert_eq!(set.channels[0].color, Some([0, 0, 255]));
        assert_eq!(set.channels[2].color, Some([255, 0, 0]));
        assert_eq!(set.channels[1].emission_nm, Some(518.0));
        assert_eq!(wsi.focal_planes(), 2);
        assert_eq!(wsi.focal_plane(), 1, "the plane at 0 µm: start -2, step 2");
        assert_eq!(wsi.property("vsi.z.start-um"), Some("-2"));
        assert_eq!(wsi.property("vsi.z.step-um"), Some("2"));

        // Exact samples through the reader.
        let layout = Layout::read(&path).unwrap();
        let slide = describe(&path, &layout).unwrap();
        let read = |level: u32, z: u32, c: u32, x: u64, y: u64| {
            let mut out = vec![0u8; 4];
            slide
                .reader
                .read_channel(
                    level,
                    Plane { z, t: 0 },
                    c,
                    LevelRect {
                        x,
                        y,
                        width: 2,
                        height: 1,
                    },
                    &mut out,
                )
                .unwrap();
            let values: Vec<u16> = out
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_ne_bytes(*b))
                .collect();
            values
        };
        for (level, z, c, x, y) in [
            (0, 0, 0, 0, 0),
            (0, 1, 2, 31, 5),
            (0, 0, 1, 68, 39),
            (1, 1, 0, 33, 19),
        ] {
            let expected = sample(x as u32, y as u32, z, c, level);
            let next = sample(x as u32 + 1, y as u32, z, c, level);
            assert_eq!(
                read(level, z, c, x, y),
                vec![expected, next],
                "{level} {z} {c} {x} {y}"
            );
        }

        // The composite follows the focal plane.
        let mut display = wsi.channel_display().unwrap();
        for (index, settings) in display.channels.iter_mut().enumerate() {
            settings.visible = index == 0;
            settings.color = [255, 255, 255];
            settings.min = 0.0;
            settings.max = 1000.0;
        }
        wsi.set_channel_display(display).unwrap();
        let plane1 = wsi.read_region(0, 0, 0, 1, 1).unwrap();
        wsi.set_focal_plane(0).unwrap();
        let plane0 = wsi.read_region(0, 0, 0, 1, 1).unwrap();
        assert_ne!(plane0, plane1);
        assert!(wsi.set_focal_plane(2).is_err());
    }
}

#[test]
fn bmp_tiles_and_older_files_without_dimensions_open() {
    let dir = tempfile::tempdir().unwrap();
    let side = 16;
    let mut tiles = Vec::new();
    for row in 0..2u32 {
        for column in 0..2u32 {
            let rgb: Vec<u8> = (0..side * side)
                .flat_map(|i| [(column * 100) as u8, (row * 100) as u8, (i % 256) as u8])
                .collect();
            tiles.push(TileSpec {
                coords: vec![column, row, 0, 0],
                data: encode::bmp24(side, side, &rgb),
            });
        }
    }
    let ets = write_ets(
        &EtsSpec {
            pixel_type: 2,
            components: 3,
            compression: 9,
            tile: (side, side),
            background: vec![255, 255, 255],
            sizes: Vec::new(), // an older file
            ndim: 4,
        },
        &tiles,
    );
    let path = write_slide(
        dir.path(),
        "old",
        vec![image_meta(10001, "20x", 0, (30, 20), &[], vec![])],
        &[(10001, ets)],
    );
    let wsi = WsiFile::open_exclusive(&path).unwrap();
    assert_eq!((wsi.properties().width, wsi.properties().height), (30, 20));
    let region = wsi.read_region(20, 2, 0, 1, 1).unwrap();
    // Tile (1, 0), pixel (4, 2).
    assert_eq!(&region[..3], &[100, 0, 36]);
}

#[test]
fn unreadable_slides_say_why() {
    let dir = tempfile::tempdir().unwrap();
    // No image folder.
    let alone = write_slide(
        dir.path(),
        "alone",
        vec![image_meta(1, "x", 0, (8, 8), &[], vec![])],
        &[],
    );
    let error = open_error(&alone).to_string();
    assert!(
        error.contains("_alone_") && error.contains("next to"),
        "{error}"
    );

    // The stack's folder has no image file.
    std::fs::create_dir_all(dir.path().join("_empty_/stack1")).unwrap();
    let empty = write_slide(
        dir.path(),
        "empty",
        vec![image_meta(1, "x", 0, (8, 8), &[], vec![])],
        &[],
    );
    let error = open_error(&empty).to_string();
    assert!(error.contains("missing"), "{error}");

    // JPEG 2000 tiles.
    let j2k_tile = TileSpec {
        coords: vec![0, 0, 0, 0],
        data: vec![0xFF, 0x4F, 0xFF, 0x51, 0, 0x29],
    };
    let j2k = write_ets(
        &EtsSpec {
            pixel_type: 4,
            components: 1,
            compression: 3,
            tile: (8, 8),
            background: vec![0, 0],
            sizes: vec![8, 8],
            ndim: 4,
        },
        &[j2k_tile],
    );
    let path = write_slide(
        dir.path(),
        "j2k",
        vec![image_meta(1, "x", 0, (8, 8), &[], vec![])],
        &[(1, j2k)],
    );
    match open_error(&path) {
        Error::Unsupported(why) => assert!(why.contains("JPEG 2000"), "{why}"),
        other => panic!("{other}"),
    }

    // JPEG tiles that hold JPEG 2000 data.
    let disguised = write_ets(
        &EtsSpec {
            pixel_type: 2,
            components: 1,
            compression: 2,
            tile: (8, 8),
            background: vec![0],
            sizes: vec![8, 8],
            ndim: 4,
        },
        &[TileSpec {
            coords: vec![0, 0, 0, 0],
            data: vec![0xFF, 0x4F, 0xFF, 0x51, 0, 0x29],
        }],
    );
    let path = write_slide(
        dir.path(),
        "disguised",
        vec![image_meta(1, "x", 0, (8, 8), &[], vec![])],
        &[(1, disguised)],
    );
    assert!(matches!(open_error(&path), Error::Unsupported(_)));

    // An image split over several files.
    let path = write_slide(
        dir.path(),
        "split",
        vec![image_meta(1, "x", 0, (8, 8), &[], vec![])],
        &[(1, grey_ets(8, 8, 9))],
    );
    std::fs::write(
        dir.path().join("_split_/stack1/frame_t_1.ets"),
        grey_ets(8, 8, 10),
    )
    .unwrap();
    let error = open_error(&path);
    assert!(
        matches!(&error, Error::Unsupported(why) if why.contains("split")),
        "{error}"
    );

    // A dimension the .vsi file does not describe.
    let many = write_ets(
        &EtsSpec {
            pixel_type: 2,
            components: 1,
            compression: 0,
            tile: (4, 4),
            background: vec![0],
            sizes: vec![4, 4, 3],
            ndim: 4,
        },
        &(0..3)
            .map(|i| TileSpec {
                coords: vec![0, 0, i, 0],
                data: vec![i as u8; 16],
            })
            .collect::<Vec<_>>(),
    );
    let path = write_slide(
        dir.path(),
        "dims",
        vec![image_meta(1, "x", 0, (4, 4), &[3], vec![])],
        &[(1, many)],
    );
    let error = open_error(&path);
    assert!(
        matches!(&error, Error::Unsupported(why) if why.contains("dimension")),
        "{error}"
    );

    // Not a VSI file.
    let plain = dir.path().join("plain.vsi");
    std::fs::write(&plain, b"II*\0rest of a TIFF").unwrap();
    assert_eq!(claim(&plain), Claim::No);
    assert_eq!(claim(&dir.path().join("absent.vsi")), Claim::No);
    assert!(open(&plain).is_err());
}

#[test]
fn damaged_tiles_fail_alone() {
    let dir = tempfile::tempdir().unwrap();
    let path = brightfield_slide(dir.path());
    let ets_path = dir.path().join("_slide_/stack10002/frame_t.ets");
    let mut bytes = std::fs::read(&ets_path).unwrap();
    // Ruin the first tile's JPEG data (the tile at (0, 0) of level 0 is
    // stored first), keeping its start so it is still a JPEG.
    for byte in &mut bytes[64 + 228 + 100..64 + 228 + 300] {
        *byte = 0;
    }
    std::fs::write(&ets_path, bytes).unwrap();
    let wsi = WsiFile::open_exclusive(&path).unwrap();
    let damaged = wsi.read_region(10, 10, 0, 1, 1);
    assert!(damaged.is_err(), "the ruined tile is reported");
    let fine = wsi.read_region(200, 10, 0, 1, 1).unwrap();
    assert!(fine[0].abs_diff(colour(200, 10, 0)[0]) <= 6);
}

/// Random damage to the .vsi or .ets file is an error or readable, never
/// a panic.
#[test]
fn random_damage_never_panics() {
    let dir = tempfile::tempdir().unwrap();
    let path = brightfield_slide(dir.path());
    let vsi = std::fs::read(&path).unwrap();
    let ets_path = dir.path().join("_slide_/stack10002/frame_t.ets");
    let ets = std::fs::read(&ets_path).unwrap();
    let mut state = 0x9E37_79B9u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for round in 0..120 {
        if round % 2 == 0 {
            let mut bytes = vsi.clone();
            for _ in 0..3 {
                let at = next() as usize % bytes.len();
                bytes[at] = next() as u8;
            }
            std::fs::write(&path, &bytes).unwrap();
            std::fs::write(&ets_path, &ets).unwrap();
        } else {
            std::fs::write(&path, &vsi).unwrap();
            let mut bytes = ets.clone();
            // Mostly the headers and the tile table.
            let region = if round % 4 == 1 {
                0..300
            } else {
                bytes.len() - 400..bytes.len()
            };
            for _ in 0..3 {
                let at = region.start + next() as usize % region.len();
                bytes[at] = next() as u8;
            }
            std::fs::write(&ets_path, &bytes).unwrap();
        }
        if let Ok(opened) = open(&path) {
            let level = opened.properties.levels.len() as u32 - 1;
            let mut out = vec![0u8; 16 * 16 * 4];
            let region = crate::wsi::source::Region {
                x: 0,
                y: 0,
                level,
                width: 16,
                height: 16,
            };
            let _ =
                opened
                    .source
                    .read_region_into(region, crate::wsi::AlphaMode::Straight, &mut out);
        }
    }
}
