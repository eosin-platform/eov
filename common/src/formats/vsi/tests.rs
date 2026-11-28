//! Tests of the VSI reader on synthetic slides (written here, with the
//! builders of [`super::tags`], [`super::ets`] and [`super::codec`]), and
//! ignored tests on real samples.

use super::codec::encode;
use super::ets::build::{EtsSpec, TileSpec, write as write_ets};
use super::tags::build::{Spec, double, doubles, indexed, int, long, set, text, u32s, volume};
use super::*;
use crate::WsiFile;
use crate::channels::SampleType;
use crate::file_id::slide_member_files;
use crate::formats::raster::{LevelRect, Plane};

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
    more: Vec<Spec>,
) -> Spec {
    image_meta_at(id, name, kind, size, dims, None, more)
}

/// [`image_meta`] with the image's position on the stage (µm).
fn image_meta_at(
    id: i32,
    name: &str,
    kind: i32,
    size: (u32, u32),
    dims: &[u32],
    position: Option<(f64, f64)>,
    mut more: Vec<Spec>,
) -> Spec {
    let mut properties = vec![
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
    ];
    if let Some((x, y)) = position {
        properties.push(doubles(2018, 260, &[x, y]));
    }
    let mut fields = vec![
        u32s(2003, 8195, dims),
        indexed(
            2002,
            0,
            vec![set(2018, vec![u32s(2053, 259, &[0, 0, size.0, size.1])])],
        ),
        set(2005, properties),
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

/// An RGB JPEG pyramid of `levels` levels of `side`-pixel tiles of a
/// `w` × `h` image whose level pixels come from `pixel(x, y, level)`.
fn rgb_ets(
    (w, h): (u32, u32),
    side: u32,
    levels: u32,
    pixel: impl Fn(u32, u32, u32) -> [u8; 3],
) -> Vec<u8> {
    let mut tiles = Vec::new();
    for level in 0..levels {
        let (lw, lh) = (w.div_ceil(1 << level), h.div_ceil(1 << level));
        for row in 0..lh.div_ceil(side) {
            for column in 0..lw.div_ceil(side) {
                let mut rgb = Vec::new();
                for y in 0..side {
                    for x in 0..side {
                        let (px, py) = (column * side + x, row * side + y);
                        if px < lw && py < lh {
                            rgb.extend_from_slice(&pixel(px, py, level));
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

/// A 300 × 200 RGB JPEG pyramid of 128-pixel tiles, three levels.
fn brightfield_ets() -> Vec<u8> {
    rgb_ets((300, 200), 128, 3, colour)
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
        Some("\"20x_BF_02\" (stack10005): its position is unknown")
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
        (3, |values: &[u16]| {
            let values: Vec<i32> = values.iter().map(|&v| i32::from(v)).collect();
            encode::jpeg_2000(32, 32, 1, (16, false), &values)
        }),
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
        let scene = Scene::new("fl", &layout).unwrap();
        let slide = describe(&layout, scene);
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
fn jpeg_2000_colour_tiles_open() {
    let dir = tempfile::tempdir().unwrap();
    let side = 16;
    let mut tiles = Vec::new();
    for row in 0..2u32 {
        for column in 0..2u32 {
            let samples: Vec<i32> = (0..side * side)
                .flat_map(|i| [column as i32 * 100, row as i32 * 100, i as i32 % 256])
                .collect();
            tiles.push(TileSpec {
                coords: vec![column, row, 0, 0],
                data: encode::jpeg_2000(side, side, 3, (8, false), &samples),
            });
        }
    }
    // One of them is cut short.
    let cut = tiles[3].data.len() / 2;
    tiles[3].data.truncate(cut);
    let ets = write_ets(
        &EtsSpec {
            pixel_type: 2,
            components: 3,
            compression: 3,
            tile: (side, side),
            background: vec![255, 255, 255],
            sizes: vec![32, 32],
            ndim: 4,
        },
        &tiles,
    );
    let path = write_slide(
        dir.path(),
        "colour",
        vec![image_meta(10001, "20x", 0, (32, 32), &[], vec![])],
        &[(10001, ets)],
    );
    let wsi = WsiFile::open_exclusive(&path).unwrap();
    assert_eq!(wsi.property("vsi.compression"), Some("JPEG 2000"));
    // Across the seam of tiles (0, 0) and (1, 0).
    let region = wsi.read_region(14, 2, 0, 4, 1).unwrap();
    assert_eq!(
        region,
        [
            [0, 0, 46, 255],
            [0, 0, 47, 255],
            [100, 0, 32, 255],
            [100, 0, 33, 255]
        ]
        .concat()
    );
    assert!(wsi.read_region(20, 20, 0, 1, 1).is_err(), "the cut tile");
    assert!(wsi.read_region(2, 20, 0, 1, 1).is_ok());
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

    // Damaged JPEG 2000 tiles, and ones that do not fit the image.
    let samples: Vec<i32> = (0..64).collect();
    let wide = encode::jpeg_2000(8, 8, 1, (16, false), &samples);
    for (stem, pixel_type, data, what) in [
        ("damaged", 4, vec![0xFF, 0x4F, 0xFF, 0x51, 0, 0x29], "SIZ"),
        ("wide", 2, wide, "16-bit samples"),
    ] {
        let j2k = write_ets(
            &EtsSpec {
                pixel_type,
                components: 1,
                compression: 3,
                tile: (8, 8),
                background: vec![0, 0],
                sizes: vec![8, 8],
                ndim: 4,
            },
            &[TileSpec {
                coords: vec![0, 0, 0, 0],
                data,
            }],
        );
        let path = write_slide(
            dir.path(),
            stem,
            vec![image_meta(1, "x", 0, (8, 8), &[], vec![])],
            &[(1, j2k)],
        );
        match open_error(&path) {
            Error::Unsupported(why) => assert!(why.contains(what), "{why}"),
            other => panic!("{other}"),
        }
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

/// Random damage to the .vsi or .ets files is an error or readable, never
/// a panic.
#[test]
fn random_damage_never_panics() {
    let dir = tempfile::tempdir().unwrap();
    let mut slides = vec![(
        brightfield_slide(dir.path()),
        vec!["_slide_/stack10002/frame_t.ets"],
    )];
    let areas = dir.path().join("areas");
    std::fs::create_dir(&areas).unwrap();
    slides.push((
        two_area_slide(&areas, (400, 50), false),
        vec![
            "areas/_areas_/stack10002/frame_t.ets",
            "areas/_areas_/stack10005/frame_t.ets",
        ],
    ));
    let mut state = 0x9E37_79B9u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for (path, ets_files) in slides {
        let vsi = std::fs::read(&path).unwrap();
        let ets: Vec<(PathBuf, Vec<u8>)> = ets_files
            .iter()
            .map(|file| {
                let file = dir.path().join(file);
                let bytes = std::fs::read(&file).unwrap();
                (file, bytes)
            })
            .collect();
        for round in 0..160 {
            // Back to the good files, then damage one of them.
            std::fs::write(&path, &vsi).unwrap();
            for (file, bytes) in &ets {
                std::fs::write(file, bytes).unwrap();
            }
            if round % 2 == 0 {
                let mut bytes = vsi.clone();
                for _ in 0..3 {
                    let at = next() as usize % bytes.len();
                    bytes[at] = next() as u8;
                }
                std::fs::write(&path, &bytes).unwrap();
            } else {
                let (file, good) = &ets[next() as usize % ets.len()];
                let mut bytes = good.clone();
                // Mostly the headers and the tile table.
                let region = match round % 4 {
                    1 => 0..300.min(bytes.len()),
                    _ => bytes.len().saturating_sub(400)..bytes.len(),
                };
                for _ in 0..3 {
                    let at = region.start + next() as usize % region.len();
                    bytes[at] = next() as u8;
                }
                std::fs::write(file, &bytes).unwrap();
            }
            let Ok(opened) = open(&path) else { continue };
            for level in 0..opened.properties.levels.len() as u32 {
                for mode in [
                    crate::wsi::AlphaMode::Straight,
                    crate::wsi::AlphaMode::Composited,
                ] {
                    let mut out = vec![0u8; 40 * 24 * 4];
                    let region = crate::wsi::source::Region {
                        x: i64::from(next() % 400) - 30,
                        y: i64::from(next() % 300) - 30,
                        level,
                        width: 40,
                        height: 24,
                    };
                    let _ = opened.source.read_region_into(region, mode, &mut out);
                }
            }
            for image in &opened.associated_images {
                let _ = opened
                    .source
                    .read_associated_image(&image.name, crate::wsi::AlphaMode::Straight);
            }
        }
    }
}

/// The `.vsi` files below `dir`, up to a few folders deep.
fn vsi_files(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut pending = vec![(dir.to_path_buf(), 0)];
    while let Some((dir, depth)) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if depth < 4 {
                    pending.push((path, depth + 1));
                }
            } else if path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("vsi"))
            {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

/// Opens every slide below `EOV_VSI_SAMPLES` and checks the ones it knows.
/// With `EOV_VSI_OUT`, writes a PNG of each: its coarsest level, and for
/// channel slides each channel and the composite at two focal planes.
#[test]
#[ignore = "reads real samples from EOV_VSI_SAMPLES"]
fn real_samples() {
    let Some(samples) = std::env::var_os("EOV_VSI_SAMPLES") else {
        eprintln!("EOV_VSI_SAMPLES is not set");
        return;
    };
    let out = std::env::var_os("EOV_VSI_OUT").map(PathBuf::from);
    let files = vsi_files(Path::new(&samples));
    assert!(!files.is_empty(), "no .vsi files below {samples:?}");
    for path in &files {
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        println!("== {}", path.display());
        let wsi = match WsiFile::open_exclusive(path) {
            Ok(wsi) => wsi,
            Err(error) => panic!("{} does not open: {error}", path.display()),
        };
        let properties = wsi.properties();
        println!(
            "   {} × {}, {} levels, mpp {:?} × {:?}, objective {:?}, scanned {:?}",
            properties.width,
            properties.height,
            properties.levels.len(),
            properties.mpp_x,
            properties.mpp_y,
            properties.objective_power,
            properties.scan_date
        );
        for (key, value) in wsi.property_map() {
            if key.starts_with("vsi.") {
                println!("   {key} = {value}");
            }
        }
        if let Some(set) = wsi.channels() {
            for channel in &set.channels {
                println!(
                    "   channel {} {:?} {:?} emission {:?} stats {:?}..{:?}",
                    channel.index,
                    channel.name,
                    channel.color,
                    channel.emission_nm,
                    channel.stats.min,
                    channel.stats.max
                );
            }
        }
        for image in wsi.associated_images() {
            println!("   {} {} × {}", image.name, image.width, image.height);
        }

        // What the samples are known to hold. (The tiles of the fluorescence
        // samples and of OS-1 are JPEG 2000, or other formats in copies with
        // their tiles recompressed.)
        match stem.as_str() {
            "Image_V4.1_BF" => {
                // Two scanned areas, at their stage positions.
                assert_eq!((properties.width, properties.height), (61950, 29296));
                assert_eq!(properties.levels.len(), 7);
                assert_eq!(
                    properties.regions,
                    vec![
                        SlideBounds {
                            x: 0,
                            y: 0,
                            width: 16589,
                            height: 14663
                        },
                        SlideBounds {
                            x: 45361,
                            y: 14633,
                            width: 16589,
                            height: 14663
                        }
                    ]
                );
                assert!((properties.mpp_x.unwrap() - 0.273585).abs() < 1e-6);
                assert_eq!(properties.objective_power, Some(20.0));
                assert_eq!(wsi.property("vsi.image.name"), Some("20x_BF_01"));
                assert_eq!(
                    properties.scan_date.as_deref(),
                    Some("2023-01-18 11:11:40 UTC")
                );
                assert_eq!(wsi.associated_images().len(), 2);
            }
            "Image_V4.1_FL_2D" | "Image_V4.1_FL_3D" => {
                let set = wsi.channels().unwrap();
                let names: Vec<&str> = set.channels.iter().map(|c| c.name.as_str()).collect();
                assert_eq!(names, ["DAPI", "FITC", "Cy3", "Cy5"]);
                assert_eq!(set.sample_type, SampleType::U16);
                assert_eq!(set.channels[0].emission_nm, Some(455.0));
                assert_eq!(set.channels[3].color, Some([255, 0, 0]));
                assert!((properties.mpp_x.unwrap() - 0.345).abs() < 1e-3);
                if stem.ends_with("3D") {
                    assert_eq!((properties.width, properties.height), (9038, 5357));
                    assert_eq!((wsi.focal_planes(), wsi.focal_plane()), (5, 2));
                }
            }
            "OS-1" => {
                assert_eq!((properties.width, properties.height), (66982, 76963));
                assert_eq!(properties.levels.len(), 9);
                assert!((properties.mpp_x.unwrap() - 0.346053).abs() < 1e-5);
                assert_eq!(
                    properties.scan_date.as_deref(),
                    Some("2012-10-30 17:35:15 UTC")
                );
            }
            _ => {}
        }

        let Some(out) = &out else { continue };
        std::fs::create_dir_all(out).unwrap();
        let level = properties.levels.len() as u32 - 1;
        let save = |wsi: &WsiFile, level: u32, x: i64, y: i64, size: (u32, u32), name: &str| {
            let scale = wsi.properties().levels[level as usize].downsample;
            let pixels = wsi
                .read_region(
                    (x as f64 * scale) as i64,
                    (y as f64 * scale) as i64,
                    level,
                    size.0,
                    size.1,
                )
                .unwrap();
            let file = out.join(format!("{stem}_{name}.png"));
            image::save_buffer(
                &file,
                &pixels,
                size.0,
                size.1,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
            println!("   wrote {}", file.display());
        };
        let render = |wsi: &WsiFile, level: u32, name: &str| {
            let info = &wsi.properties().levels[level as usize];
            save(
                wsi,
                level,
                0,
                0,
                (info.width as u32, info.height as u32),
                name,
            );
        };
        render(&wsi, level, &format!("level{level}"));
        let thumbnail = wsi.thumbnail(800).unwrap();
        let file = out.join(format!("{stem}_thumbnail.png"));
        image::save_buffer(
            &file,
            &thumbnail.pixels,
            thumbnail.width as u32,
            thumbnail.height as u32,
            image::ExtendedColorType::Rgba8,
        )
        .unwrap();
        if !wsi.is_multichannel() {
            // Whole levels small enough to look at, and crops of the rest
            // (the middle and the bottom right corner of every region), to
            // compare with the tiles decoded by another decoder.
            let regions = if properties.regions.is_empty() {
                vec![SlideBounds::full(properties.width, properties.height)]
            } else {
                properties.regions.clone()
            };
            for level in 0..properties.levels.len() as u32 {
                let info = &properties.levels[level as usize];
                if info.width <= 2100 {
                    render(&wsi, level, &format!("level{level}"));
                }
                let side = 700i64;
                for region in &regions {
                    let scale = 1i64 << level;
                    let (rx, ry) = (region.x / scale, region.y / scale);
                    let (rw, rh) = (region.width as i64 / scale, region.height as i64 / scale);
                    let (w, h) = (side.min(rw), side.min(rh));
                    for (x, y) in [
                        (rx + (rw - w) / 2, ry + (rh - h) / 2),
                        (rx + rw - w, ry + rh - h),
                    ] {
                        save(
                            &wsi,
                            level,
                            x,
                            y,
                            (w as u32, h as u32),
                            &format!("crop{level}_{x}_{y}"),
                        );
                    }
                }
            }
        }
        if let Some(set) = wsi.channels() {
            let channels = set.channels.len();
            for plane in [0, wsi.focal_planes() - 1] {
                wsi.set_focal_plane(plane).unwrap();
                let display = wsi.channel_display().unwrap();
                render(&wsi, level, &format!("z{plane}_composite"));
                for shown in 0..channels {
                    let mut only = display.clone();
                    for (index, settings) in only.channels.iter_mut().enumerate() {
                        settings.visible = index == shown;
                    }
                    wsi.set_channel_display(only).unwrap();
                    render(&wsi, level, &format!("z{plane}_channel{shown}"));
                }
                wsi.set_channel_display(display).unwrap();
                if wsi.focal_planes() == 1 {
                    break;
                }
            }
        }
        for image in wsi.associated_images() {
            let data = wsi.read_associated_image(&image.name).unwrap();
            let file = out.join(format!("{stem}_{}.png", image.name));
            image::save_buffer(
                &file,
                &data.pixels,
                data.width as u32,
                data.height as u32,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
            println!("   wrote {}", file.display());
        }
    }
}

/// Writes raw samples of channel slides (16-bit) below `EOV_VSI_SAMPLES`
/// to `EOV_VSI_OUT`, to compare with another decoder: the 600 × 400 pixels
/// in the middle of every channel at the first, middle and last focal
/// planes of levels 0 and 1.
#[test]
#[ignore = "reads real samples from EOV_VSI_SAMPLES"]
fn dump_channel_samples() {
    let (Some(samples), Some(out)) = (
        std::env::var_os("EOV_VSI_SAMPLES"),
        std::env::var_os("EOV_VSI_OUT"),
    ) else {
        eprintln!("EOV_VSI_SAMPLES and EOV_VSI_OUT are not set");
        return;
    };
    let out = PathBuf::from(out);
    std::fs::create_dir_all(&out).unwrap();
    for path in vsi_files(Path::new(&samples)) {
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let Ok(layout) = Layout::read(&path) else {
            continue;
        };
        let Ok(scene) = Scene::new(&stem, &layout) else {
            continue;
        };
        let slide = describe(&layout, scene);
        let RasterKind::Channels {
            channels,
            sample_type: SampleType::U16,
            ..
        } = &slide.kind
        else {
            continue;
        };
        let planes = slide.focal_planes;
        let regions = if slide.regions.is_empty() {
            let base = slide.levels[0];
            vec![SlideBounds::full(base.width, base.height)]
        } else {
            slide.regions.clone()
        };
        for level in 0..2u32 {
            for region in &regions {
                let scale = 1u64 << level;
                let (rx, ry) = (region.x as u64 / scale, region.y as u64 / scale);
                let (rw, rh) = (region.width / scale, region.height / scale);
                let (w, h) = (600u64.min(rw) as u32, 400u64.min(rh) as u32);
                let x = rx + (rw - u64::from(w)) / 2;
                let y = ry + (rh - u64::from(h)) / 2;
                for z in [0, planes / 2, planes - 1] {
                    for channel in 0..channels.len() as u32 {
                        let mut pixels = vec![0u8; (w * h * 2) as usize];
                        slide
                            .reader
                            .read_channel(
                                level,
                                Plane { z, t: 0 },
                                channel,
                                LevelRect {
                                    x,
                                    y,
                                    width: w,
                                    height: h,
                                },
                                &mut pixels,
                            )
                            .unwrap();
                        let file = out.join(format!(
                            "{stem}_l{level}_z{z}_c{channel}_{x}_{y}_{w}x{h}.raw"
                        ));
                        std::fs::write(&file, &pixels).unwrap();
                    }
                }
            }
        }
        println!("{stem}: {planes} planes, {} channels", channels.len());
    }
}

/// A slide of two scanned images: 300 × 200 pixels (three levels) and
/// 100 × 80 (one level) at `offset` pixels from it.
fn two_area_slide(dir: &Path, offset: (i32, i32), second_first: bool) -> PathBuf {
    let origin = (1000.0, 500.0);
    let second = (
        origin.0 + f64::from(offset.0) * 0.25,
        origin.1 + f64::from(offset.1) * 0.26,
    );
    let a = image_meta_at(10002, "20x_01", 0, (300, 200), &[], Some(origin), vec![]);
    let b = image_meta_at(10005, "20x_02", 0, (100, 80), &[], Some(second), vec![]);
    let stacks = if second_first { vec![b, a] } else { vec![a, b] };
    write_slide(
        dir,
        "areas",
        stacks,
        &[
            (10002, brightfield_ets()),
            (10005, rgb_ets((100, 80), 128, 1, |_, _, _| [10, 200, 30])),
        ],
    )
}

#[test]
fn scanned_images_share_a_canvas_at_their_stage_positions() {
    for second_first in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = two_area_slide(dir.path(), (400, 50), second_first);
        let wsi = WsiFile::open_exclusive(&path).unwrap();
        let properties = wsi.properties();
        assert_eq!((properties.width, properties.height), (500, 200));
        let sizes: Vec<_> = properties
            .levels
            .iter()
            .map(|l| (l.width, l.height))
            .collect();
        assert_eq!(sizes, vec![(500, 200), (250, 100), (125, 50)]);
        assert_eq!(
            wsi.property("vsi.image.name"),
            Some("20x_01"),
            "the largest"
        );
        // In the file's order.
        let (one, two) = ("\"20x_01\" (stack10002)", "\"20x_02\" (stack10005)");
        let expected = if second_first {
            format!("{two}; {one}")
        } else {
            format!("{one}; {two}")
        };
        assert_eq!(wsi.property("vsi.images"), Some(expected.as_str()));
        assert_eq!(wsi.property("vsi.other-images"), None);
        assert_eq!(
            properties.regions,
            vec![
                SlideBounds {
                    x: 0,
                    y: 0,
                    width: 300,
                    height: 200
                },
                SlideBounds {
                    x: 400,
                    y: 50,
                    width: 100,
                    height: 80
                }
            ]
        );
        let near = |region: &[u8], expected: [u8; 3]| {
            region[..3]
                .iter()
                .zip(expected)
                .all(|(a, b)| a.abs_diff(b) <= 6)
        };
        // Both images at their places, and their tile padding does not
        // show in the gap between them.
        let at = |x, y, level| wsi.read_region(x, y, level, 1, 1).unwrap();
        assert!(near(&at(40, 20, 0), colour(40, 20, 0)));
        assert!(near(&at(450, 90, 0), [10, 200, 30]));
        let gap = wsi
            .read_region_with(350, 60, 0, 1, 1, crate::wsi::AlphaMode::Straight)
            .unwrap();
        assert_eq!(gap[3], 0, "the gap is empty");
        assert_eq!(&at(350, 60, 0)[..3], &[238, 238, 238], "or background");
        assert_eq!(
            &at(495, 140, 0)[..3],
            &[238, 238, 238],
            "below the second image"
        );
        // Levels: the second image has one; it is averaged from it.
        assert!(near(&at(440, 64, 1), [10, 200, 30]));
        assert!(near(&at(440, 64, 2), [10, 200, 30]));
        assert!(near(&at(40, 20, 2), colour(10, 5, 2)));
        let edge = wsi
            .read_region_with(0, 0, 2, 125, 50, crate::wsi::AlphaMode::Straight)
            .unwrap();
        let covered = edge.as_chunks::<4>().0.iter().filter(|p| p[3] > 0).count();
        // 75 × 50 pixels of the first image (300/4 × 200/4) and 25 × 20 of
        // the second.
        assert_eq!(covered, 75 * 50 + 25 * 20);

        let members = slide_member_files(&path, Some(VENDOR)).unwrap();
        assert_eq!(members.len(), 3, "{members:?}");
    }
}

#[test]
fn images_left_of_or_above_the_largest_move_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = two_area_slide(dir.path(), (-150, -90), false);
    let wsi = WsiFile::open_exclusive(&path).unwrap();
    // The second image (100 × 80 at -150, -90) spans the canvas' origin; the
    // first is at (150, 90).
    assert_eq!(
        (wsi.properties().width, wsi.properties().height),
        (450, 290)
    );
    let second = wsi.read_region(50, 40, 0, 1, 1).unwrap();
    assert!(second[1].abs_diff(200) <= 6, "{second:?}");
    let first = wsi.read_region(150 + 40, 90 + 20, 0, 1, 1).unwrap();
    assert!(
        first[..3]
            .iter()
            .zip(colour(40, 20, 0))
            .all(|(a, b)| a.abs_diff(b) <= 6)
    );
}

#[test]
fn images_that_do_not_fit_are_listed() {
    // Overlapping the main image.
    let dir = tempfile::tempdir().unwrap();
    let path = two_area_slide(dir.path(), (250, 50), false);
    let wsi = WsiFile::open_exclusive(&path).unwrap();
    assert_eq!(
        (wsi.properties().width, wsi.properties().height),
        (300, 200)
    );
    assert!(
        wsi.property("vsi.other-images")
            .unwrap()
            .contains("overlaps")
    );
    assert!(wsi.property("vsi.images").is_none());
    assert!(wsi.properties().regions.is_empty());

    // Another magnification, another kind of image, and too far away.
    for (index, (stack, why)) in [
        (
            {
                let mut meta = image_meta_at(
                    10005,
                    "40x",
                    0,
                    (100, 80),
                    &[],
                    Some((5000.0, 500.0)),
                    vec![],
                );
                if let Spec::Volume(_, _, _, fields) = &mut meta {
                    for field in fields.iter_mut() {
                        if let Spec::Volume(2005, _, _, inner) = field {
                            inner[0] = doubles(2019, 260, &[0.125, 0.13]);
                        }
                    }
                }
                meta
            },
            "magnification",
        ),
        (
            image_meta_at(
                10005,
                "grey",
                0,
                (64, 64),
                &[],
                Some((5000.0, 500.0)),
                vec![],
            ),
            "format",
        ),
        (
            image_meta_at(10005, "far", 0, (100, 80), &[], Some((1e9, 500.0)), vec![]),
            "position",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let dir = tempfile::tempdir().unwrap();
        let ets = match index {
            1 => grey_ets(64, 64, 9),
            _ => rgb_ets((100, 80), 128, 1, |_, _, _| [10, 200, 30]),
        };
        let main = image_meta_at(
            10002,
            "20x",
            0,
            (300, 200),
            &[],
            Some((1000.0, 500.0)),
            vec![],
        );
        let path = write_slide(
            dir.path(),
            "odd",
            vec![main, stack],
            &[(10002, brightfield_ets()), (10005, ets)],
        );
        let wsi = WsiFile::open_exclusive(&path).unwrap();
        assert_eq!(
            (wsi.properties().width, wsi.properties().height),
            (300, 200)
        );
        let others = wsi.property("vsi.other-images").unwrap();
        assert!(others.contains(why), "{others}");
    }
}

/// An uncompressed RGB slide whose pixels are `colour` with the red and
/// blue samples in the order `component_order` says.
fn raw_rgb_slide(dir: &Path, component_order: u32) -> PathBuf {
    let side = 16;
    let mut tiles = Vec::new();
    for row in 0..2u32 {
        for column in 0..2u32 {
            let mut data = Vec::new();
            for y in 0..side {
                for x in 0..side {
                    data.extend_from_slice(&colour(column * side + x, row * side + y, 0));
                }
            }
            tiles.push(TileSpec {
                coords: vec![column, row, 0, 0],
                data,
            });
        }
    }
    let mut ets = write_ets(
        &EtsSpec {
            pixel_type: 2,
            components: 3,
            compression: 0,
            tile: (side, side),
            background: vec![255, 255, 255],
            sizes: vec![30, 20],
            ndim: 4,
        },
        &tiles,
    );
    ets[64 + 148..64 + 152].copy_from_slice(&component_order.to_le_bytes());
    write_slide(
        dir,
        "raw",
        vec![image_meta(10001, "20x", 0, (30, 20), &[], vec![])],
        &[(10001, ets)],
    )
}

#[test]
fn uncompressed_colour_is_read_in_the_order_the_file_says() {
    let dir = tempfile::tempdir().unwrap();
    let path = raw_rgb_slide(dir.path(), 1);
    let wsi = WsiFile::open_exclusive(&path).unwrap();
    let px = wsi.read_region(20, 2, 0, 1, 1).unwrap();
    assert_eq!(&px[..3], &colour(20, 2, 0));
    // Colours past the second tile's last column (30) are padding in the
    // stored tiles but outside the image: no data.
    let edge = wsi
        .read_region_with(28, 2, 0, 4, 1, crate::wsi::AlphaMode::Straight)
        .unwrap();
    assert_eq!(
        &edge[4..8],
        &[
            colour(29, 2, 0)[0],
            colour(29, 2, 0)[1],
            colour(29, 2, 0)[2],
            255
        ]
    );
    assert_eq!(&edge[8..], &[0; 8], "outside the image");
    // Another order is not guessed at.
    let dir = tempfile::tempdir().unwrap();
    let path = raw_rgb_slide(dir.path(), 2);
    assert!(matches!(open_error(&path), Error::Unsupported(why) if why.contains("order")));
}

#[cfg(unix)]
#[test]
fn slides_open_through_symbolic_links() {
    let dir = tempfile::tempdir().unwrap();
    let path = brightfield_slide(dir.path());
    let links = tempfile::tempdir().unwrap();
    let link = links.path().join("slide.vsi");
    std::os::unix::fs::symlink(&path, &link).unwrap();
    let wsi = WsiFile::open_exclusive(&link).unwrap();
    assert_eq!(wsi.properties().width, 300);
    // A renamed link still finds the folder by its own name only.
    let renamed = links.path().join("renamed.vsi");
    std::os::unix::fs::symlink(&path, &renamed).unwrap();
    assert!(open(&renamed).is_err());
}

/// Damaged copies of real metadata (below `EOV_VSI_SAMPLES`) parse or fail,
/// and never panic or take long.
#[test]
#[ignore = "reads real samples from EOV_VSI_SAMPLES"]
fn damaged_real_metadata_never_panics() {
    let Some(samples) = std::env::var_os("EOV_VSI_SAMPLES") else {
        eprintln!("EOV_VSI_SAMPLES is not set");
        return;
    };
    let rounds: u32 = std::env::var("EOV_VSI_ROUNDS")
        .ok()
        .and_then(|rounds| rounds.parse().ok())
        .unwrap_or(400);
    let mut state = 0x1357_9BDFu32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for path in vsi_files(Path::new(&samples)) {
        let good = std::fs::read(&path).unwrap();
        // The metadata (the rest is thumbnails).
        let start = std::time::Instant::now();
        let mut slowest = std::time::Duration::ZERO;
        let mut parsed = 0;
        for round in 0..rounds {
            let mut bytes = good.clone();
            for _ in 0..=next() % 8 {
                let limit = if round % 3 == 0 {
                    4096.min(bytes.len())
                } else {
                    bytes.len()
                };
                let at = next() as usize % limit;
                bytes[at] = match next() % 4 {
                    0 => 0,
                    1 => 0xFF,
                    2 => bytes[at].wrapping_add(1),
                    _ => next() as u8,
                };
            }
            let began = std::time::Instant::now();
            if let Ok(fields) = tags::parse(&bytes, tags::ROOT) {
                let document = metadata::document(&fields);
                parsed += document.stacks.len();
            }
            slowest = slowest.max(began.elapsed());
        }
        println!(
            "{}: {rounds} damaged copies, {parsed} images found, slowest parse {slowest:?}, {:?} in all",
            path.file_name().unwrap().to_string_lossy(),
            start.elapsed()
        );
        assert!(slowest < std::time::Duration::from_secs(5));
    }
}

/// Damaged headers and tile tables of real .ets files (copies of the files
/// below `EOV_VSI_SAMPLES` up to 64 MB) open or fail, and never panic.
#[test]
#[ignore = "reads real samples from EOV_VSI_SAMPLES"]
fn damaged_real_image_files_never_panic() {
    use std::io::{Seek, SeekFrom, Write};
    let Some(samples) = std::env::var_os("EOV_VSI_SAMPLES") else {
        eprintln!("EOV_VSI_SAMPLES is not set");
        return;
    };
    let mut pending = vec![PathBuf::from(samples)];
    let mut files = Vec::new();
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|e| e == "ets")
                && entry.metadata().is_ok_and(|m| m.len() < 64 << 20)
            {
                files.push(path);
            }
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let mut state = 0x0BAD_F00Du32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for (number, source) in files.iter().enumerate() {
        let copy = dir.path().join(format!("{number}.ets"));
        std::fs::copy(source, &copy).unwrap();
        let good = std::fs::read(&copy).unwrap();
        let table = u64::from_le_bytes(good[32..40].try_into().unwrap()) as usize;
        let mut opened = 0;
        for round in 0..300 {
            let mut changed = Vec::new();
            for _ in 0..4 {
                let at = match round % 3 {
                    0 => next() as usize % 300,
                    1 => table + next() as usize % (good.len() - table),
                    _ => next() as usize % good.len(),
                };
                changed.push((at, next() as u8));
            }
            let mut file = std::fs::OpenOptions::new().write(true).open(&copy).unwrap();
            for (at, value) in &changed {
                file.seek(SeekFrom::Start(*at as u64)).unwrap();
                file.write_all(&[*value]).unwrap();
            }
            file.flush().unwrap();
            if let Ok(ets) = Ets::open(&copy, &ets::Hints::default()) {
                opened += 1;
                for _ in 0..6 {
                    if ets.levels.len() > 1 {
                        let level = next() % ets.levels.len() as u32;
                        if let Some(index) = ets.any_tile(level)
                            && let Ok(data) = ets.read_tile(index)
                        {
                            let _ = ets.format.check(&data);
                            let _ = ets.format.decode(&data);
                        }
                    }
                }
            }
            // Restore.
            let mut file = std::fs::OpenOptions::new().write(true).open(&copy).unwrap();
            for (at, _) in &changed {
                file.seek(SeekFrom::Start(*at as u64)).unwrap();
                file.write_all(&[good[*at]]).unwrap();
            }
        }
        println!("{}: {opened}/300 damaged copies opened", source.display());
    }
}
