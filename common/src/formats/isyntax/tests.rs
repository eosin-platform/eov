//! Tests of the iSyntax reader: codeblocks and synthetic files, and (ignored)
//! a real slide.
//!
//! The ignored tests need `EOV_ISYNTAX_SAMPLES`, the directory of
//! `testslide.isyntax` (<https://zenodo.org/records/5037046>), and write
//! PNGs to `EOV_ISYNTAX_OUT`. `EOV_ISYNTAX_REFERENCE_PNG` is libisyntax's
//! `test/expected_output/testslide_example_tile_3_5_10.png`.

use super::hulsken::{Compressor, decompress};
use super::synthetic::{Table, TestBlock, TestFile, Tree, encode_block};
use super::*;
use crate::WsiFile;
use crate::wsi::AlphaMode;
use std::path::PathBuf;

/// A small deterministic random number generator (xorshift).
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

/// Random coefficients, most of them zero; `magnitude` bits.
fn coefficients(random: &mut Random, count: usize, magnitude: u32, density: u64) -> Vec<i16> {
    (0..count)
        .map(|_| {
            if random.below(100) >= density {
                return 0;
            }
            let value = (random.next() % (1 << magnitude)) as i16;
            if random.next() & 1 == 1 {
                -value
            } else {
                value
            }
        })
        .collect()
}

const BLOCK: usize = 16;

/// Encodes and decodes `values`; false if the encoder could not.
fn round_trip(
    values: &[i16],
    bands: usize,
    compressor: Compressor,
    counter_bits: u32,
    tree: Option<super::synthetic::TreeBuilder<'_>>,
) -> bool {
    let Some(data) = encode_block(values, BLOCK, BLOCK, bands, compressor, counter_bits, tree)
    else {
        return false;
    };
    let mut out = vec![0i16; values.len()];
    decompress(&data, BLOCK, BLOCK, bands, compressor, &mut out).unwrap_or_else(|reason| {
        panic!("{bands} bands, {compressor:?}, {counter_bits} counter bits: {reason}")
    });
    assert_eq!(
        out, values,
        "{bands} bands, {compressor:?}, {counter_bits} counter bits"
    );
    true
}

#[test]
fn codeblocks_round_trip() {
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let area = BLOCK * BLOCK;
    let mut decoded = 0;
    for compressor in [Compressor::V1, Compressor::V2] {
        for bands in [1usize, 3] {
            for counter_bits in [1u32, 4, 8] {
                for (magnitude, density) in [(3u32, 5u64), (11, 2), (15, 20), (14, 0), (4, 60)] {
                    for _ in 0..3 {
                        let values = coefficients(&mut random, bands * area, magnitude, density);
                        decoded +=
                            usize::from(round_trip(&values, bands, compressor, counter_bits, None));
                    }
                }
            }
        }
        // All planes of every band present: no trailing masks.
        let dense: Vec<i16> = (0..3 * area)
            .map(|i| match i % 4 {
                0 => i16::MIN + 1,
                1 => 0x5555,
                2 => -0x2AAA,
                _ => i16::MAX,
            })
            .collect();
        assert!(round_trip(&dense, 3, compressor, 8, None));
        // Constant blocks, and an empty one (treated as zeros).
        assert!(round_trip(&vec![200; area], 1, compressor, 8, None));
        assert!(round_trip(&vec![0; area], 1, compressor, 8, None));
        let mut out = vec![1i16; area];
        decompress(&[0; 8], BLOCK, BLOCK, 1, compressor, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0));
        // Long Huffman codes: a plane made of 16 byte values, in a tree
        // whose codes get one bit longer each, up to 17 bits.
        let chain = |symbols: &[u8]| Tree::chain(symbols);
        for _ in 0..3 {
            let set: Vec<u8> = (0..16).map(|i| (i * 13 + 7) as u8).collect();
            let mut values = vec![0i16; area];
            for byte in 0..area / 8 {
                let pick = set[random.below(set.len() as u64) as usize];
                for lane in 0..8 {
                    values[8 * byte + lane] = i16::from(pick >> lane & 1);
                }
            }
            // The values in square order, as the encoder stores them.
            let mut raster = vec![0i16; area];
            for (index, &value) in values.iter().enumerate() {
                let (square, within) = (index / 16, index % 16);
                let (row, column) = (within / 4, within % 4);
                let y = (square / (BLOCK / 4)) * 4 + row;
                let x = (square % (BLOCK / 4)) * 4 + column;
                raster[y * BLOCK + x] = value;
            }
            decoded += usize::from(round_trip(&raster, 1, compressor, 8, Some(&chain)));
        }
    }
    // Every case encodes (no message uses every byte value).
    assert_eq!(decoded, 186);
}

#[test]
fn sign_magnitude_is_converted() {
    assert_eq!(hulsken::sign_magnitude(0x8002), -2);
    assert_eq!(hulsken::sign_magnitude(0x8000), 0);
    assert_eq!(hulsken::sign_magnitude(5), 5);
    assert_eq!(hulsken::sign_magnitude(0xFFFF), -32767);
}

#[test]
fn damaged_codeblocks_fail_without_panicking() {
    let mut random = Random(0xD1B5_4A32_D192_ED03);
    let area = BLOCK * BLOCK;
    let mut out = vec![0i16; 3 * area];
    for compressor in [Compressor::V1, Compressor::V2] {
        // Random bytes.
        for _ in 0..2000 {
            let length = random.below(400) as usize;
            let data: Vec<u8> = (0..length).map(|_| random.next() as u8).collect();
            for bands in [1, 3] {
                let _ = decompress(
                    &data,
                    BLOCK,
                    BLOCK,
                    bands,
                    compressor,
                    &mut out[..bands * area],
                );
            }
        }
        // Valid blocks, damaged.
        let values = coefficients(&mut random, 3 * area, 10, 30);
        let valid = encode_block(&values, BLOCK, BLOCK, 3, compressor, 4, None)
            .expect("the message does not use every byte value");
        for _ in 0..2000 {
            let mut damaged = valid.clone();
            for _ in 0..=random.below(3) {
                let at = random.below(damaged.len() as u64) as usize;
                damaged[at] = random.next() as u8;
            }
            if random.below(4) == 0 {
                damaged.truncate(random.below(damaged.len() as u64 + 1) as usize);
            }
            let _ = decompress(&damaged, BLOCK, BLOCK, 3, compressor, &mut out);
        }
        // Block sizes that cannot be decoded.
        assert!(decompress(&valid, 17, 17, 1, compressor, &mut [0; 289]).is_err());
        assert!(decompress(&valid, 16, 16, 2, compressor, &mut out[..512]).is_err());
    }
}

/// A synthetic file: two top tiles with constant LL (200 and 100) and no
/// high-pass detail, 4 × 2 tiles at scale 0 except one that is missing.
fn flat(table: Table, compressor: Compressor) -> TestFile {
    let encode = |value: i16, compressor: Compressor| {
        let values = vec![value; BLOCK * BLOCK];
        encode_block(&values, BLOCK, BLOCK, 1, compressor, 8, None).expect("encodes")
    };
    let mut blocks = Vec::new();
    for (tile, value) in [(0u32, 200), (1, 100)] {
        for colour in 0..3 {
            // The LL codeblock; Co and Cg hold zeros.
            blocks.push(TestBlock {
                scale: 1,
                x: tile,
                y: 0,
                colour,
                low: true,
                data: if colour == 0 {
                    encode(value, compressor)
                } else {
                    Vec::new()
                },
            });
            // High-pass: nothing (empty codeblocks).
            blocks.push(TestBlock {
                scale: 1,
                x: tile,
                y: 0,
                colour,
                low: false,
                data: Vec::new(),
            });
        }
    }
    for y in 0..2 {
        for x in 0..4 {
            if (x, y) == (3, 1) {
                continue; // a missing tile
            }
            for colour in 0..3 {
                blocks.push(TestBlock {
                    scale: 0,
                    x,
                    y,
                    colour,
                    low: false,
                    data: Vec::new(),
                });
            }
        }
    }
    TestFile {
        width: 100,
        height: 46,
        scales: 2,
        block_size: BLOCK as u32,
        table,
        compressor,
        blocks,
        images: vec![("LABELIMAGE", jpeg([240, 200, 180], 40, 24))],
    }
}

/// A one-colour JPEG.
fn jpeg(rgb: [u8; 3], width: u32, height: u32) -> Vec<u8> {
    let image = image::RgbImage::from_pixel(width, height, image::Rgb(rgb));
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90)
        .encode_image(&image)
        .unwrap();
    out
}

fn write(dir: &std::path::Path, name: &str, file: &[u8]) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, file).unwrap();
    path
}

/// A slide of any variant, opened past the refusal of unverified ones and
/// read through its source.
struct AnySlide {
    opened: Opened,
}

impl AnySlide {
    fn open(path: &Path) -> Result<Self> {
        Ok(Self {
            opened: open_slide(path, false)?,
        })
    }

    fn levels(&self) -> &[crate::wsi::WsiLevel] {
        &self.opened.properties.levels
    }

    /// Reads `width × height` pixels at level-0 coordinates (`x`, `y`).
    fn read(
        &self,
        (x, y): (i64, i64),
        level: u32,
        width: u32,
        height: u32,
        mode: AlphaMode,
    ) -> Result<Vec<u8>> {
        let mut out = vec![0; width as usize * height as usize * 4];
        self.opened.source.read_region_into(
            crate::wsi::source::Region {
                x,
                y,
                level,
                width,
                height,
            },
            mode,
            &mut out,
        )?;
        Ok(out)
    }

    /// The pixel (`x`, `y`) of a level.
    fn pixel(&self, level: u32, x: i64, y: i64, mode: AlphaMode) -> [u8; 4] {
        let downsample = self.levels()[level as usize].downsample as i64;
        self.read((x * downsample, y * downsample), level, 1, 1, mode)
            .unwrap()
            .try_into()
            .unwrap()
    }
}

#[test]
fn synthetic_files_decode_through_every_table() {
    let dir = tempfile::tempdir().unwrap();
    for table in [Table::Seek, Table::Full, Table::Clusters] {
        for compressor in [Compressor::V1, Compressor::V2] {
            let name = format!("flat-{table:?}-{compressor:?}.isyntax");
            let path = write(dir.path(), &name, &flat(table, compressor).build());
            assert_eq!(claim(&path), Claim::Own, "{name}");
            // Only what a real slide has shown to work opens; the rest is
            // refused, saying what it is.
            if (table, compressor) == (Table::Seek, Compressor::V1) {
                let wsi = WsiFile::open(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
                assert_eq!(wsi.properties().width, 100);
                let read = wsi.read_region(20, 10, 0, 1, 1).unwrap();
                assert_eq!(read, [200, 200, 200, 255]);
            } else {
                let error = open(&path).err().unwrap();
                assert!(matches!(error, Error::Unsupported(_)), "{name}: {error}");
            }
            let slide = AnySlide::open(&path).unwrap_or_else(|error| panic!("{name}: {error}"));
            let properties = &slide.opened.properties;
            assert_eq!((properties.width, properties.height), (100, 46), "{name}");
            let levels: Vec<_> = properties
                .levels
                .iter()
                .map(|level| (level.width, level.height, level.downsample))
                .collect();
            assert_eq!(levels, [(100, 46, 1.0), (50, 23, 2.0)], "{name}");
            assert_eq!(properties.vendor.as_deref(), Some("philips-isyntax"));
            assert_eq!(properties.mpp_x, Some(0.25));
            assert_eq!(
                properties.scan_date.as_deref(),
                Some("20210609111602.000000")
            );
            let map = &slide.opened.property_map;
            assert_eq!(map["philips.DICOM_MANUFACTURER"], "PHILIPS");
            assert_eq!(
                map["philips.DICOM_DERIVATION_DESCRIPTION"],
                "PHILIPS UFS V1 | Quality=2 | DWT=1"
            );
            // Inside each top tile, away from the margins.
            let mode = AlphaMode::Straight;
            assert_eq!(slide.pixel(1, 14, 8, mode), [200, 200, 200, 255], "{name}");
            assert_eq!(slide.pixel(1, 45, 8, mode), [100, 100, 100, 255], "{name}");
            assert_eq!(slide.pixel(0, 20, 10, mode), [200, 200, 200, 255], "{name}");
            assert_eq!(slide.pixel(0, 89, 10, mode), [100, 100, 100, 255], "{name}");
            // The missing scale-0 tile (3, 1) covers level-0 pixels from
            // column 96 - 9 and row 32 - 9 of the tile grid.
            assert_eq!(slide.pixel(0, 90, 30, mode), [0, 0, 0, 0], "{name}");
            assert_eq!(slide.pixel(0, 60, 30, mode)[3], 255, "{name}");
            // Beyond the image: no data (Straight), white (Composited).
            let outside = slide.read((98, 44), 0, 8, 8, AlphaMode::Straight).unwrap();
            assert_eq!(&outside[4 * (3 * 8 + 3)..][..4], [0, 0, 0, 0], "{name}");
            let composited = slide
                .read((98, 44), 0, 8, 8, AlphaMode::Composited)
                .unwrap();
            assert_eq!(&composited[4 * (3 * 8 + 3)..][..4], [255, 255, 255, 255]);
            // Associated image.
            let images = &slide.opened.associated_images;
            assert_eq!(images.len(), 1, "{name}");
            assert_eq!(
                (images[0].name.as_str(), images[0].width, images[0].height),
                ("label", 40, 24)
            );
            let label = slide
                .opened
                .source
                .read_associated_image("label", AlphaMode::Straight)
                .unwrap();
            assert_eq!((label.width, label.height), (40, 24));
            assert!(label.pixels[0].abs_diff(240) <= 4 && label.pixels[1].abs_diff(200) <= 4);
            // Scale-0 tiles reach to every side of the slide.
            assert_eq!(properties.bounds, None, "{name}");
        }
    }
}

#[test]
fn bounds_follow_the_tiles_of_the_finest_scale() {
    let dir = tempfile::tempdir().unwrap();
    // Only the two left columns of tiles (64 grid pixels, 55 of the image).
    let mut file = flat(Table::Seek, Compressor::V1);
    file.blocks.retain(|block| block.scale > 0 || block.x < 2);
    let path = write(dir.path(), "left.isyntax", &file.build());
    let wsi = WsiFile::open(&path).unwrap();
    let bounds = wsi.properties().bounds.unwrap();
    assert_eq!(
        (bounds.x, bounds.y, bounds.width, bounds.height),
        (0, 0, 55, 46)
    );
    // Nothing to the right of the tiles.
    let mode = AlphaMode::Straight;
    let right = wsi.read_region_with(80, 10, 0, 1, 1, mode).unwrap();
    assert_eq!(right, [0, 0, 0, 0]);
}

#[test]
fn damaged_files_fail_to_open_or_read_without_panicking() {
    let dir = tempfile::tempdir().unwrap();
    let files: Vec<Vec<u8>> = [Table::Seek, Table::Full, Table::Clusters]
        .into_iter()
        .flat_map(|table| {
            [Compressor::V1, Compressor::V2].map(|compressor| flat(table, compressor).build())
        })
        .collect();
    // More rounds (with other damage) for a longer run.
    let rounds = std::env::var("EOV_ISYNTAX_FUZZ_ROUNDS")
        .ok()
        .and_then(|rounds| rounds.parse().ok())
        .unwrap_or(300u64);
    let mut random = Random(0x2545_F491_4F6C_DD1D ^ rounds);
    let mut opened = 0;
    let path = dir.path().join("d.isyntax");
    for round in 0..rounds {
        let good = &files[(round as usize / 4) % files.len()];
        let mut damaged = good.clone();
        match round % 5 {
            0 => damaged.truncate(random.below(damaged.len() as u64) as usize),
            4 => {
                // Numbers of the header replaced.
                let header = good.iter().position(|&b| b == 4).unwrap();
                let digits: Vec<usize> = (0..header)
                    .filter(|&at| good[at].is_ascii_digit())
                    .collect();
                for _ in 0..=random.below(3) {
                    let values: [&str; 8] = [
                        "99999999999999999999",
                        "-1",
                        "0",
                        "2147483647",
                        "4294967296",
                        "1099511627776",
                        "-9223372036854775808",
                        "1e30",
                    ];
                    let value = values[random.below(8) as usize].as_bytes();
                    let at = digits[random.below(digits.len() as u64) as usize];
                    damaged.splice(at..at + 1, value.iter().copied());
                }
            }
            1 => {
                for _ in 0..=random.below(8) {
                    let at = random.below(damaged.len() as u64) as usize;
                    damaged[at] = random.next() as u8;
                }
            }
            2 => {
                // Damage in the codeblock data only.
                let start = good.len() * 3 / 4;
                for _ in 0..=random.below(8) {
                    let at = start + random.below((good.len() - start) as u64) as usize;
                    damaged[at] = random.next() as u8;
                }
            }
            3 => {
                // Damage in the header.
                let header = good.iter().position(|&b| b == 4).unwrap();
                for _ in 0..=random.below(8) {
                    let at = random.below(header as u64) as usize;
                    damaged[at] = random.next() as u8;
                }
            }
            _ => unreachable!(),
        }
        std::fs::write(&path, &damaged).unwrap();
        let _ = open(&path);
        if let Ok(slide) = AnySlide::open(&path) {
            opened += 1;
            let width = slide.opened.properties.width.min(128) as u32;
            let height = slide.opened.properties.height.min(128) as u32;
            let mode = AlphaMode::Composited;
            let _ = slide.read((0, 0), 0, width, height, mode);
            if slide.levels().len() > 1 {
                let _ = slide.read((0, 0), 1, 64, 64, mode);
            }
        }
    }
    println!("{opened} damaged files opened");
}

#[test]
fn files_that_are_not_isyntax_are_not_claimed() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(dir.path(), "x.isyntax", b"not an isyntax file");
    assert_eq!(claim(&path), Claim::No);
    let path = write(
        dir.path(),
        "y.isyntax",
        b"<?xml version=\"1.0\"?><DataObject/>",
    );
    assert_eq!(claim(&path), Claim::No);
    assert_eq!(claim(Path::new("/does/not/exist.isyntax")), Claim::No);
    // Claimed, but refused: XML that is no iSyntax header, a header
    // without end marker, unsupported compression.
    let path = write(
        dir.path(),
        "z.isyntax",
        b"<?xml version=\"1.0\"?><DataObject ObjectType=\"DPUfsImport\"></DataObject>\x04",
    );
    assert_eq!(claim(&path), Claim::Own);
    let error = open(&path).err().unwrap().to_string();
    assert!(error.contains("no whole-slide image"), "{error}");
    let path = write(
        dir.path(),
        "w.isyntax",
        b"<?xml version=\"1.0\"?><DataObject ObjectType=\"DPUfsImport\">",
    );
    let error = open(&path).err().unwrap().to_string();
    assert!(error.contains("End of Table"), "{error}");
    let mut file = flat(Table::Seek, Compressor::V1);
    file.compressor = Compressor::V2;
    // The header says 19 now, the codeblocks are still of compressor 1:
    // refused, and (past the refusal) reads fail or show something, without
    // panicking.
    let path = write(dir.path(), "v.isyntax", &file.build());
    let error = open(&path).err().unwrap().to_string();
    assert!(error.contains("method 19"), "{error}");
    let slide = AnySlide::open(&path).unwrap();
    let _ = slide.read((0, 0), 1, 32, 23, AlphaMode::Composited);
    let mut text = flat(Table::Seek, Compressor::V1).build();
    let at = text.windows(4).position(|w| w == b">16<").unwrap() + 1;
    text[at..at + 2].copy_from_slice(b"77");
    let path = write(dir.path(), "u.isyntax", &text);
    let error = open(&path).err().unwrap();
    assert!(matches!(error, Error::Unsupported(_)), "{error}");
}

#[test]
fn truncated_codeblocks_are_refused_at_open() {
    let dir = tempfile::tempdir().unwrap();
    let file = flat(Table::Seek, Compressor::V1).build();
    // Cut the last codeblock bytes off.
    let path = write(dir.path(), "t.isyntax", &file[..file.len() - 4]);
    let error = open(&path).err().unwrap().to_string();
    assert!(error.contains("truncated"), "{error}");
}

#[test]
fn threads_decoding_at_once_agree_with_one_thread() {
    let dir = tempfile::tempdir().unwrap();
    let path = write(
        dir.path(),
        "threads.isyntax",
        &flat(Table::Seek, Compressor::V1).build(),
    );
    let reference = WsiFile::open(&path)
        .unwrap()
        .read_region(0, 0, 0, 100, 46)
        .unwrap();
    let wsi = WsiFile::open(&path).unwrap();
    let results: Vec<Vec<u8>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let wsi = &wsi;
                scope.spawn(move || wsi.read_region(0, 0, 0, 100, 46).unwrap())
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect()
    });
    for result in results {
        assert!(result == reference);
    }
}

#[test]
fn offsets_follow_the_wavelet_padding() {
    // The padding at full resolution, then the first pixel of each scale
    // (libisyntax's sample: L = 8, P = 765).
    assert_eq!(image_offset(765, 8, 0), 765);
    assert_eq!(image_offset(765, 8, 3), 94);
    assert_eq!(image_offset(765, 8, 7), 4);
    assert_eq!(image_offset(9, 2, 1), 4);
}

// ----- Real samples (ignored) -------------------------------------------

fn sample() -> Option<PathBuf> {
    let dir = std::env::var_os("EOV_ISYNTAX_SAMPLES")?;
    Some(Path::new(&dir).join("testslide.isyntax"))
}

fn out_dir() -> PathBuf {
    let dir = std::env::var_os("EOV_ISYNTAX_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn save(path: &Path, width: u32, height: u32, rgba: Vec<u8>) {
    image::RgbaImage::from_raw(width, height, rgba)
        .unwrap()
        .save(path)
        .unwrap();
}

/// libisyntax's reference tile. Its pixels are exactly those of our decoded
/// coefficients through libisyntax's scalar colour conversion, which divides
/// by two with truncation; eov's converts as libisyntax's SIMD code does
/// (flooring, clamped at 0 and 255), so eov's RGB differs by at most 2.
#[test]
#[ignore = "needs EOV_ISYNTAX_SAMPLES and EOV_ISYNTAX_REFERENCE_PNG"]
fn decodes_the_reference_tile() {
    let (Some(path), Some(reference)) = (sample(), std::env::var_os("EOV_ISYNTAX_REFERENCE_PNG"))
    else {
        return;
    };
    let (reader, _) = load(&path, true).unwrap();
    let key = TileKey {
        scale: 3,
        x: 5,
        y: 10,
    };
    let tile = reader.rgb_tile(key).unwrap();
    let reference = image::open(reference).unwrap().to_rgba8();
    assert_eq!(reference.dimensions(), (256, 256));
    let reference = reference.into_raw();
    let image = reader.reconstruct(key).unwrap();
    let pixels = 256 * 256;
    let (y, rest) = image.split_at(pixels);
    let (co, cg) = rest.split_at(pixels);
    // libisyntax's scalar conversion: truncating division (this tile has
    // no negative values to wrap).
    let truncating = |y: i16, co: i16, cg: i16| -> [u8; 3] {
        let y = (y.unsigned_abs() & 0x7FFF) as i16;
        let t = (i32::from(y) - i32::from(cg) / 2) as i16;
        let g = (i32::from(t) + i32::from(cg)) as i16;
        let b = (i32::from(t) - i32::from(co) / 2) as i16;
        let r = (i32::from(b) + i32::from(co)) as i16;
        let byte = |v: i16| v.min(255) as u8;
        [byte(r), byte(g), byte(b)]
    };
    let mut ours_max = 0;
    for i in 0..pixels {
        let expected = &reference[4 * i..4 * i + 3];
        assert_eq!(truncating(y[i], co[i], cg[i]), expected, "pixel {i}");
        for c in 0..3 {
            ours_max = ours_max.max(tile.data[3 * i + c].abs_diff(expected[c]));
        }
    }
    println!("our colour conversion differs by at most {ours_max}");
    assert!(ours_max <= 2);
}

#[test]
#[ignore = "needs EOV_ISYNTAX_SAMPLES"]
fn renders_overviews() {
    let Some(path) = sample() else { return };
    let start = std::time::Instant::now();
    let wsi = WsiFile::open(&path).unwrap();
    println!("open {:?}", start.elapsed());
    println!("{:#?}", wsi.properties());
    for (key, value) in wsi.property_map() {
        println!("{key} = {value}");
    }
    for level in wsi.properties().levels.clone().iter().rev().take(5) {
        let start = std::time::Instant::now();
        let pixels = wsi
            .read_region(0, 0, level.level, level.width as u32, level.height as u32)
            .unwrap();
        println!(
            "level {} {} x {} in {:?}",
            level.level,
            level.width,
            level.height,
            start.elapsed()
        );
        save(
            &out_dir().join(format!("overview_level{}.png", level.level)),
            level.width as u32,
            level.height as u32,
            pixels,
        );
    }
    for image in wsi.associated_images() {
        let decoded = wsi.read_associated_image(&image.name).unwrap();
        println!(
            "{image:?}, icc {:?}",
            wsi.associated_image_icc_profile(&image.name)
                .map(|p| p.map(|p| p.len()))
        );
        save(
            &out_dir().join(format!("associated_{}.png", image.name)),
            decoded.width as u32,
            decoded.height as u32,
            decoded.pixels,
        );
    }
}

/// Saves regions given as "level,x,y,w,h;..." (level pixels) as PNGs.
#[test]
#[ignore = "needs EOV_ISYNTAX_SAMPLES and EOV_ISYNTAX_REGIONS"]
fn renders_regions() {
    let (Some(path), Some(regions)) = (sample(), std::env::var_os("EOV_ISYNTAX_REGIONS")) else {
        return;
    };
    let wsi = WsiFile::open(&path).unwrap();
    for region in regions.to_string_lossy().split(';') {
        let numbers: Vec<i64> = region
            .split(',')
            .map(|number| number.trim().parse().unwrap())
            .collect();
        let [level, x, y, w, h] = numbers[..] else {
            panic!("not a region: {region}");
        };
        let ds = wsi.properties().levels[level as usize].downsample as i64;
        let pixels = wsi
            .read_region(x * ds, y * ds, level as u32, w as u32, h as u32)
            .unwrap();
        let name = format!("region_{level}_{x}_{y}_{w}x{h}.png");
        save(&out_dir().join(&name), w as u32, h as u32, pixels);
        println!("wrote {name}");
    }
}

/// Each level agrees with the box-filtered finer level best where eov's
/// level-0 coordinates say it should.
#[test]
#[ignore = "needs EOV_ISYNTAX_SAMPLES"]
fn levels_are_aligned() {
    let Some(path) = sample() else { return };
    let wsi = WsiFile::open(&path).unwrap();
    let levels = wsi.properties().levels.clone();
    let read = |level: usize, x: i64, y: i64, w: u32, h: u32| -> Vec<u8> {
        let ds = levels[level].downsample as i64;
        wsi.read_region(x * ds, y * ds, level as u32, w, h).unwrap()
    };
    let luma = |px: &[u8], at: usize| -> i32 {
        (i32::from(px[at]) + 2 * i32::from(px[at + 1]) + i32::from(px[at + 2])) / 4
    };
    for (spot_x, spot_y) in [(18560i64, 20480i64), (9000, 20000), (15000, 33000)] {
        for level in 1..=5usize {
            let (w, h) = (256u32, 256u32);
            let x = (spot_x >> level) - i64::from(w) / 2;
            let y = (spot_y >> level) - i64::from(h) / 2;
            let coarse = read(level, x, y, w, h);
            let fine = read(level - 1, 2 * x, 2 * y, 2 * w, 2 * h);
            let boxed = |i: i64, j: i64| -> i32 {
                let mut sum = 0;
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let at = ((2 * j + dy) * i64::from(2 * w) + 2 * i + dx) as usize * 4;
                    sum += luma(&fine, at);
                }
                sum / 4
            };
            let mut scores = Vec::new();
            for dy in -2i64..=2 {
                for dx in -2i64..=2 {
                    let (mut total, mut count) = (0i64, 0i64);
                    for j in 8..i64::from(h) - 8 {
                        for i in 8..i64::from(w) - 8 {
                            let at = ((j + dy) * i64::from(w) + i + dx) as usize * 4;
                            total += i64::from((luma(&coarse, at) - boxed(i, j)).abs());
                            count += 1;
                        }
                    }
                    scores.push((total as f64 / count as f64, dx, dy));
                }
            }
            scores.sort_by(|a, b| a.0.total_cmp(&b.0));
            let best = scores[0];
            println!(
                "({spot_x}, {spot_y}) level {level}: best shift {:?} {:.2}, next {:.2}",
                (best.1, best.2),
                best.0,
                scores[1].0
            );
            assert_eq!(
                (best.1, best.2),
                (0, 0),
                "level {level} at ({spot_x}, {spot_y})"
            );
        }
    }
}

/// The same pixels however they are read.
#[test]
#[ignore = "needs EOV_ISYNTAX_SAMPLES"]
fn reads_are_independent_of_alignment() {
    let Some(path) = sample() else { return };
    let wsi = WsiFile::open(&path).unwrap();
    for (level, x, y) in [
        (0u32, 18000i64, 20000i64),
        (1, 9000, 10000),
        (3, 2000, 2500),
        (5, 500, 700),
    ] {
        let (w, h) = (600u32, 500u32);
        let ds = wsi.properties().levels[level as usize].downsample as i64;
        let whole = wsi.read_region(x * ds, y * ds, level, w, h).unwrap();
        // In tiles of odd sizes, each read through a fresh slide with a
        // different order.
        let other = WsiFile::open(&path).unwrap();
        let mut random = Random(0xABCD_EF12 + u64::from(level));
        let mut pieces = Vec::new();
        for tile_y in (0..h).step_by(137) {
            for tile_x in (0..w).step_by(211) {
                pieces.push((tile_x, tile_y));
            }
        }
        for index in (1..pieces.len()).rev() {
            pieces.swap(index, random.below(index as u64 + 1) as usize);
        }
        for (tile_x, tile_y) in pieces {
            let (tw, th) = (211.min(w - tile_x), 137.min(h - tile_y));
            let piece = other
                .read_region(
                    (x + i64::from(tile_x)) * ds,
                    (y + i64::from(tile_y)) * ds,
                    level,
                    tw,
                    th,
                )
                .unwrap();
            for row in 0..th {
                let at = |r: u32, c: u32| (r * w + c) as usize * 4;
                let from_piece = &piece[(row * tw) as usize * 4..((row + 1) * tw) as usize * 4];
                let from_whole = &whole[at(tile_y + row, tile_x)..at(tile_y + row, tile_x + tw)];
                assert!(
                    from_piece == from_whole,
                    "level {level}, tile ({tile_x}, {tile_y}), row {row}"
                );
            }
        }
    }
}

/// Many threads, cold, at different places.
#[test]
#[ignore = "needs EOV_ISYNTAX_SAMPLES"]
fn threads_agree() {
    let Some(path) = sample() else { return };
    let reference = WsiFile::open(&path).unwrap();
    let wsi = WsiFile::open(&path).unwrap();
    let start = std::time::Instant::now();
    let regions: Vec<(i64, i64, u32)> = (0..64)
        .map(|i| (2000 + 700 * (i % 8), 18000 + 800 * (i / 8), (i % 3) as u32))
        .collect();
    let mut expected = Vec::new();
    for (x, y, level) in &regions {
        expected.push(reference.read_region(*x, *y, *level, 400, 300).unwrap());
    }
    println!("single thread: {:?}", start.elapsed());
    let start = std::time::Instant::now();
    std::thread::scope(|scope| {
        for (chunk, expected) in regions.chunks(8).zip(expected.chunks(8)) {
            let wsi = &wsi;
            scope.spawn(move || {
                for ((x, y, level), expected) in chunk.iter().zip(expected) {
                    let got = wsi.read_region(*x, *y, *level, 400, 300).unwrap();
                    assert!(&got == expected, "({x}, {y}) level {level}");
                }
            });
        }
    });
    println!("8 threads: {:?}", start.elapsed());
}

/// Decodes every tile of every scale (takes minutes); no codeblock may
/// fail.
#[test]
#[ignore = "needs EOV_ISYNTAX_SAMPLES; takes minutes"]
fn decodes_every_tile() {
    use rayon::prelude::*;
    let Some(path) = sample() else { return };
    let (reader, _) = load(&path, true).unwrap();
    let mut all_errors = Vec::new();
    for scale in (0..reader.layout.scales).rev() {
        let mut keys: Vec<TileKey> = reader
            .layout
            .tiles()
            .filter(|key| key.scale == scale)
            .collect();
        keys.sort_by_key(|key| (key.y, key.x));
        let start = std::time::Instant::now();
        let errors: Vec<String> = keys
            .par_iter()
            .filter_map(|key| {
                reader
                    .rgb_tile(*key)
                    .err()
                    .map(|error| format!("{key:?}: {error}"))
            })
            .collect();
        println!(
            "scale {scale}: {} tiles, {} errors, {:?}",
            keys.len(),
            errors.len(),
            start.elapsed()
        );
        all_errors.extend(errors);
    }
    for error in all_errors.iter().take(10) {
        println!("{error}");
    }
    assert!(all_errors.is_empty());
}

/// Times decoding of some neighbouring tiles at full resolution.
#[test]
#[ignore = "needs EOV_ISYNTAX_SAMPLES"]
fn times_tiles() {
    let Some(path) = sample() else { return };
    let (reader, _) = load(&path, true).unwrap();
    // A tissue spot, level-0 (18560, 20480) in tile-grid coordinates
    // (+ 765): tile (75, 83) of scale 0.
    let (tx, ty) = (75u32, 83u32);
    for scale in [0u32, 1, 2] {
        let start = std::time::Instant::now();
        let mut count = 0;
        for y in ty >> scale..(ty >> scale) + 8 {
            for x in tx >> scale..(tx >> scale) + 8 {
                let key = TileKey { scale, x, y };
                if reader.layout.exists(key) {
                    reader.rgb_tile(key).unwrap();
                    count += 1;
                }
            }
        }
        println!(
            "scale {scale}: {count} tiles, {:?} each",
            start.elapsed() / count.max(1)
        );
    }
    // The breakdown of one cold reconstruction.
    let key = TileKey {
        scale: 0,
        x: 79,
        y: 90,
    };
    let blocks = reader.layout.high[&key];
    let area = reader.block_area();
    let mut out = vec![0i16; 9 * area];
    let start = std::time::Instant::now();
    let mut bytes = 0;
    for (colour, extent) in blocks.iter().enumerate() {
        reader
            .decode(
                *extent,
                3,
                &mut out[colour * 3 * area..(colour + 1) * 3 * area],
            )
            .unwrap();
        bytes += extent.map_or(0, |e| e.size);
    }
    println!(
        "high-pass codeblocks of a tile ({bytes} bytes): {:?}",
        start.elapsed()
    );
    for _ in 0..3 {
        let start = std::time::Instant::now();
        let image = reader.reconstruct(key).unwrap();
        println!("reconstruction: {:?}", start.elapsed());
        let start = std::time::Instant::now();
        let rgb = rgb(&image, 256 * 256);
        println!("colour conversion: {:?} ({})", start.elapsed(), rgb.len());
        let start = std::time::Instant::now();
        let mut n = 0;
        for dy in -1i64..=1 {
            for dx in -1i64..=1 {
                let key = TileKey {
                    scale: 0,
                    x: (i64::from(key.x) + dx) as u32,
                    y: (i64::from(key.y) + dy) as u32,
                };
                if let Some(h) = reader.high(key).unwrap() {
                    n += h.len();
                }
                let _ = reader.low(key).unwrap();
            }
        }
        println!("fetching inputs: {:?} ({n})", start.elapsed());
    }
    let start = std::time::Instant::now();
    let mut scratch = Scratch::new(128, 128);
    let bands: [Option<Bands<'_>>; 9] = std::array::from_fn(|_| None);
    let mut plane = vec![0i16; 4 * area];
    for _ in 0..3 {
        idwt::reconstruct(0, &bands, 128, 128, &mut scratch, &mut plane);
    }
    println!("3 bare 2-D transforms: {:?}", start.elapsed());
}

/// Tile borders are as smooth as the rest of the picture.
#[test]
#[ignore = "needs EOV_ISYNTAX_SAMPLES"]
fn tile_borders_have_no_seams() {
    let Some(path) = sample() else { return };
    let wsi = WsiFile::open(&path).unwrap();
    let (reader, _) = load(&path, true).unwrap();
    for (level, x, y) in [
        (0u32, 17000i64, 19000i64),
        (1, 8500, 9500),
        (2, 4000, 4500),
        (3, 1500, 2000),
    ] {
        let (w, h) = (1536u32, 1536u32);
        let offset = reader.offsets[level as usize] as i64;
        let ds = wsi.properties().levels[level as usize].downsample as i64;
        let pixels = wsi.read_region(x * ds, y * ds, level, w, h).unwrap();
        // Luma.
        let luma: Vec<i32> = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| (i32::from(px[0]) + 2 * i32::from(px[1]) + i32::from(px[2])) / 4)
            .collect();
        let at = |i: i64, j: i64| luma[(j * i64::from(w) + i) as usize];
        // Mean |difference| between neighbouring columns (rows), by
        // whether the border between two native tiles lies between them.
        for vertical in [true, false] {
            let mut stats = [(0f64, 0u64); 2];
            for j in 1..i64::from(h) {
                for i in 1..i64::from(w) {
                    let position = if vertical { x + i } else { y + j };
                    let border = (position + offset) % 256 == 0;
                    let previous = if vertical { at(i - 1, j) } else { at(i, j - 1) };
                    let entry = &mut stats[usize::from(border)];
                    entry.0 += f64::from((at(i, j) - previous).abs());
                    entry.1 += 1;
                }
            }
            let interior = stats[0].0 / stats[0].1 as f64;
            let border = stats[1].0 / stats[1].1 as f64;
            println!(
                "level {level} {}: interior {interior:.3}, tile borders {border:.3} ({} samples)",
                if vertical { "columns" } else { "rows" },
                stats[1].1
            );
            assert!(border < 1.3 * interior, "level {level}");
        }
    }
}

#[test]
fn deeply_nested_headers_are_refused_without_overflow() {
    // Nested data objects, then nested attributes.
    let mut xml = String::from("<DataObject ObjectType=\"DPUfsImport\">");
    let depth = 100_000;
    for _ in 0..depth {
        xml.push_str("<DataObject>");
    }
    for _ in 0..depth {
        xml.push_str("</DataObject>");
    }
    xml.push_str("</DataObject>");
    assert!(header::parse(&xml, 0, "deep").is_err());
    let mut xml = String::from("<DataObject ObjectType=\"DPUfsImport\">");
    for _ in 0..depth {
        xml.push_str("<Attribute Name=\"A\" Group=\"0x0008\" Element=\"0x0070\" PMSVR=\"IDataObjectArray\"><Array>");
    }
    assert!(header::parse(&xml, 0, "open").is_err());
}

/// The coarser level equals the finer one through the wavelet's low-pass
/// filter, at the place the geometry says (up to coding loss).
#[test]
#[ignore = "needs EOV_ISYNTAX_SAMPLES"]
fn levels_are_low_passed_where_they_should_be() {
    let Some(path) = sample() else { return };
    let wsi = WsiFile::open(&path).unwrap();
    let levels = wsi.properties().levels.clone();
    let luma = |level: usize, x: i64, y: i64, w: u32, h: u32| -> Vec<f64> {
        let ds = levels[level].downsample as i64;
        wsi.read_region(x * ds, y * ds, level as u32, w, h)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| (f64::from(px[0]) + 2.0 * f64::from(px[1]) + f64::from(px[2])) / 4.0)
            .collect()
    };
    for (spot_x, spot_y) in [(18560i64, 20480i64), (9000, 20000), (19200, 39700)] {
        for level in 1..=4usize {
            let (w, h) = (200i64, 200i64);
            let x = (spot_x >> level) - w / 2;
            let y = (spot_y >> level) - h / 2;
            let coarse = luma(level, x, y, w as u32, h as u32);
            // The finer level around it, with a margin for the filter.
            let margin = 8;
            let (fw, fh) = (2 * w + 2 * margin, 2 * h + 2 * margin);
            let fine = luma(
                level - 1,
                2 * x - margin,
                2 * y - margin,
                fw as u32,
                fh as u32,
            );
            let taps = [-1.0, 2.0, 6.0, 2.0, -1.0];
            // Level s sample (i, j) is centred at (2 i + c, 2 j + c) of
            // level s - 1, with c = 1 for the finest pair and 0 else.
            let centre = if level == 1 { 1 } else { 0 };
            let mut results = Vec::new();
            for shift in -2i64..=2 {
                let (mut total, mut count) = (0.0, 0.0);
                for j in 4..h - 4 {
                    for i in 4..w - 4 {
                        let (ci, cj) = (2 * i + centre + shift, 2 * j + centre + shift);
                        let mut sum = 0.0;
                        for (b, wy) in taps.iter().enumerate() {
                            for (a, wx) in taps.iter().enumerate() {
                                let fx = ci + margin + a as i64 - 2;
                                let fy = cj + margin + b as i64 - 2;
                                sum += wx * wy * fine[(fy * fw + fx) as usize];
                            }
                        }
                        total += (sum / 64.0 - coarse[(j * w + i) as usize]).abs();
                        count += 1.0;
                    }
                }
                results.push((total / count, shift));
            }
            results.sort_by(|a, b| a.0.total_cmp(&b.0));
            println!(
                "({spot_x}, {spot_y}) level {level}: best shift {} MAD {:.2}, next {} {:.2}",
                results[0].1, results[0].0, results[1].1, results[1].0
            );
        }
    }
}
