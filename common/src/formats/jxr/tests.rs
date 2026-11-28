//! Images of the reference encoder and random ones (with every feature of
//! the format), compared with what the reference decoder makes of them;
//! damaged files.

use super::header::Internal;
use super::tile::generate::{Random, Spec};
use super::vectors::{VECTORS, Vector};
use super::*;
use sha2::{Digest, Sha256};

const MANY: u64 = 1 << 30;

fn hex(digest: impl AsRef<[u8]>) -> String {
    digest
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Where the codestream starts in a file.
fn codestream_at(file: &[u8]) -> usize {
    file.windows(8)
        .position(|bytes| bytes == b"WMPHOTO\0")
        .unwrap()
}

#[test]
fn vectors_decode_as_the_reference_decodes_them() {
    for vector in VECTORS {
        let file = vector.file();
        let info = info(&file).unwrap_or_else(|error| panic!("{}: {error}", vector.name));
        assert_eq!(
            info,
            JxrInfo {
                width: vector.width,
                height: vector.height,
                components: vector.components,
                bits_per_sample: vector.bits,
            },
            "{}",
            vector.name
        );
        let image = decode(&file, MANY).unwrap_or_else(|error| panic!("{}: {error}", vector.name));
        assert_eq!(image.info, info, "{}", vector.name);
        assert_eq!(
            hex(Sha256::digest(&image.pixels)),
            vector.digest,
            "{}",
            vector.name
        );
        assert_eq!(
            image.pixels == vector.input(),
            vector.lossless,
            "{}",
            vector.name
        );
    }
}

/// Random images use features encoders rarely write. The digest is that of
/// what JxrDecApp decodes them to (see `write_random_images`).
#[test]
fn random_images_decode_as_the_reference_decodes_them() {
    let mut hash = Sha256::new();
    for seed in 0..RANDOM_IMAGES {
        let (spec, file) = random_image(seed, 3, false);
        let image = decode(&file, MANY).unwrap_or_else(|error| panic!("{seed}: {error} {spec:?}"));
        assert_eq!(
            (image.info.width, image.info.height),
            (spec.width, spec.height)
        );
        hash.update(&image.pixels);
    }
    assert_eq!(hex(hash.finalize()), RANDOM_DIGEST);
}

const RANDOM_IMAGES: u64 = 150;
const RANDOM_DIGEST: &str = "658a8cf07cb196a3011e9cbc40e85ada99bbb1fea6f10338f4a6e72af4b8e240";

/// A random image of at most `side` macroblocks across and down; unless
/// `all`, without what the reference decoder does otherwise than the
/// standard: hard tiles (which it gets wrong unless the tiles are the same
/// across and down), alpha planes (which it takes only if they are coded
/// like the image, without trimmed flexbits or several sets of parameters)
/// and the margins of subsampled chroma (whose upsampling the standard
/// leaves open).
fn random_image(seed: u64, side: u64, all: bool) -> (Spec, Vec<u8>) {
    let mut random = Random::new(seed ^ 0x5151);
    let mut spec = Spec::random(&mut random, side);
    if !all {
        spec.hard = false;
        spec.alpha = None;
        if matches!(spec.internal, Internal::Yuv420 | Internal::Yuv422)
            && let Some([top, left, bottom, right]) = spec.margins.take()
        {
            spec.width += left + right;
            spec.height += top + bottom;
        }
    }
    let file = spec.generate(seed);
    (spec, file)
}

/// Set `EOV_JXR_RANDOM` to a directory to write random images there, with
/// what this decoder makes of them, for a comparison with another decoder.
#[test]
#[ignore]
fn write_random_images() {
    let Some(dir) = std::env::var_os("EOV_JXR_RANDOM").map(std::path::PathBuf::from) else {
        return;
    };
    let number = |name: &str, or: u64| {
        std::env::var(name)
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(or)
    };
    let first = number("EOV_JXR_FIRST", 0);
    for seed in first..first + number("EOV_JXR_COUNT", RANDOM_IMAGES) {
        let side = number("EOV_JXR_SIDE", 3);
        let (spec, file) = random_image(seed, side, number("EOV_JXR_ALL", 0) == 1);
        let write = |extension: &str, bytes: &[u8]| {
            std::fs::write(dir.join(format!("random{seed:06}.{extension}")), bytes).unwrap();
        };
        write("jxr", &file);
        write("txt", format!("{spec:?}").as_bytes());
        let image = decode(&file, MANY).unwrap_or_else(|error| panic!("{seed}: {error} {spec:?}"));
        write("raw", &image.pixels);
    }
}

/// No overlap filter crosses the boundary of hard tiles. The digests are of
/// what JxrDecApp decodes the tiles to, each as an image of its own (it
/// gets hard tiles wrong unless they are the same across and down).
#[test]
fn hard_tiles_are_images_of_their_own() {
    for (name, digest) in [
        (
            "grey8_tiles",
            "58500185f8feeb6dc54d1a0a2af0c5d1eeaf2b60abde8bc475f393fa5628b2b0",
        ),
        (
            "grey8_tiles_spatial",
            "a22e58a4f8015556fac3847f7b707247b68ea101c06d79a98f766ad85a2581d1",
        ),
        (
            "rgb8_lossy_tiles_spatial",
            "adb374e38a5bf8be2716cd4d1579af2918b8793366182ce00464c0a5bfa82d97",
        ),
    ] {
        let mut file = Vector::named(name).file();
        let at = codestream_at(&file);
        file[at + 8] |= 8;
        let image = decode(&file, MANY).unwrap();
        assert_eq!(hex(Sha256::digest(&image.pixels)), digest, "{name}");
        assert_ne!(digest, Vector::named(name).digest, "{name}");
    }
}

/// `file` as a window of its coded samples.
fn windowed(file: &[u8], width: u32, height: u32, [top, left, bottom, right]: [u32; 4]) -> Vec<u8> {
    let at = codestream_at(file);
    let mut out = file[..at + 12].to_vec();
    assert!(out[at + 10] & 0x80 != 0, "a short header");
    assert!(out[at + 9] & 0x80 == 0, "no tiles");
    out[at + 10] |= 0x20;
    out.extend_from_slice(&(width as u16 - 1).to_be_bytes());
    out.extend_from_slice(&(height as u16 - 1).to_be_bytes());
    let margins = top << 18 | left << 12 | bottom << 6 | right;
    out.extend_from_slice(&margins.to_be_bytes()[1..]);
    out.extend_from_slice(&file[at + 16..]);
    // The codestream is longer; a length of 0 means to the end of the file.
    set_length(&mut out, 0);
    out
}

/// Sets IMAGE_BYTE_COUNT.
fn set_length(file: &mut [u8], length: u32) {
    let directory = u32::from_le_bytes(file[4..8].try_into().unwrap()) as usize;
    let tags = u16::from_le_bytes(file[directory..directory + 2].try_into().unwrap());
    for tag in 0..usize::from(tags) {
        let entry = directory + 2 + 12 * tag;
        if file[entry..entry + 2] == 0xBCC1u16.to_le_bytes() {
            file[entry + 8..entry + 12].copy_from_slice(&length.to_le_bytes());
        }
    }
}

/// A tile that leaves some of its data is damaged, unless it is not known
/// where its data ends.
#[test]
fn data_left_over_is_damage() {
    for name in ["grey8_lossless_spatial", "rgb8_lossy"] {
        let vector = Vector::named(name);
        let file = vector.file();
        let length = (file.len() - codestream_at(&file)) as u32;
        let longer = |extra: usize, length: u32| {
            let mut longer = file.clone();
            longer.resize(file.len() + extra, 0x55);
            set_length(&mut longer, length);
            decode(&longer, MANY).map(|image| hex(Sha256::digest(&image.pixels)))
        };
        assert_eq!(longer(8, length + 8).unwrap(), vector.digest);
        assert!(matches!(longer(9, length + 9), Err(JxrError::Invalid(_))));
        assert_eq!(longer(1000, length).unwrap(), vector.digest);
        assert_eq!(longer(1000, 0).unwrap(), vector.digest);
    }
}

#[test]
fn margins_crop_the_coded_samples() {
    for name in [
        "grey8_lossy",
        "grey8_lossless_two_overlaps",
        "grey16_lossy_two_overlaps",
        "rgb8_lossy",
        "rgb8_420",
        "rgb8_422",
        "rgb16_lossy",
    ] {
        let vector = Vector::named(name);
        let file = vector.file();
        let coded = |size: u32| size.next_multiple_of(16);
        let (width, height) = (coded(vector.width), coded(vector.height));
        let whole = decode(&windowed(&file, width, height, [0; 4]), MANY).unwrap();
        let pixel = usize::from(vector.components * vector.bits / 8);
        let row = width as usize * pixel;
        for [top, left, bottom, right] in
            [[0, 0, 1, 0], [4, 6, 0, 0], [16, 8, 10, 2], [2, 10, 14, 14]]
        {
            let (w, h) = (width - left - right, height - top - bottom);
            let window = windowed(&file, w, h, [top, left, bottom, right]);
            let image = decode(&window, MANY).unwrap();
            assert_eq!((image.info.width, image.info.height), (w, h));
            let cropped: Vec<u8> = whole
                .pixels
                .chunks_exact(row)
                .skip(top as usize)
                .take(h as usize)
                .flat_map(|row| &row[left as usize * pixel..][..w as usize * pixel])
                .copied()
                .collect();
            assert!(
                image.pixels == cropped,
                "{name} {top} {left} {bottom} {right}"
            );
        }
        // Margins that leave a macroblock incomplete.
        let window = windowed(&file, width - 1, height, [0; 4]);
        assert!(matches!(decode(&window, MANY), Err(JxrError::Invalid(_))));
    }
}

#[test]
fn hd_photo_is_decoded_without_overlaps_only() {
    for (name, readable) in [
        ("grey16_lossless_spatial", true),
        ("grey16_lossy_tiles", true),
        ("rgb8_422_spatial", true),
        ("grey8_lossy", false),
        ("rgb8_lossy_tiles_spatial", false),
    ] {
        let mut file = Vector::named(name).file();
        let at = codestream_at(&file);
        file[at + 8] &= !7;
        match decode(&file, MANY) {
            Ok(image) => {
                assert!(readable, "{name}");
                assert_eq!(
                    hex(Sha256::digest(&image.pixels)),
                    Vector::named(name).digest
                );
            }
            Err(JxrError::Unsupported(what)) => {
                assert!(!readable && what.contains("HD Photo"), "{name}: {what}");
            }
            Err(error) => panic!("{name}: {error}"),
        }
    }
}

/// Every feature that is not decoded is refused by name, from the headers.
#[test]
fn unsupported_features_are_named() {
    let refused = |name: &str, offset: usize, byte: u8| -> String {
        let mut file = Vector::named(name).file();
        let at = codestream_at(&file);
        file[at + offset] = byte;
        let error = info(&file).expect_err(name);
        assert_eq!(decode(&file, MANY).expect_err(name), error);
        match error {
            JxrError::Unsupported(what) => what,
            other => panic!("{name}: {other}"),
        }
    };
    // Colours and bit depth.
    for (byte, what) in [
        (0x00, "1 bit"),
        (0x03, "signed 16-bit"),
        (0x04, "16-bit floating point"),
        (0x06, "signed 32-bit"),
        (0x07, "32-bit floating point"),
        (0x78, "5 bits"),
        (0x79, "10 bits"),
        (0x7A, "5 and 6 bits"),
        (0x0F, "1 bit"),
        (0x11, "4:2:0"),
        (0x21, "4:2:2"),
        (0x31, "4:4:4"),
        (0x41, "CMYK"),
        (0x51, "CMYK"),
        (0x61, "channels"),
        (0x81, "RGBE"),
    ] {
        let found = refused("rgb8_lossy", 11, byte);
        assert!(found.contains(what), "{byte:#x}: {found}");
    }
    // Components: YUVK, several; chroma in a grey image.
    let plane = |format: u8| format << 5;
    assert!(refused("rgb8_lossy", 16, plane(4)).contains("YUVK"));
    assert!(refused("rgb8_lossy", 16, plane(6)).contains("components"));
    assert!(refused("grey8_lossy", 16, plane(3)).contains("chroma"));
    // Versions.
    assert!(refused("grey8_lossy", 8, 0x21).contains("version 2"));
    assert!(refused("grey8_lossy", 8, 0x13).contains("subversion 3"));
    // What the standard does not define is damage.
    for (offset, byte) in [
        (11, 0x91),
        (11, 0x05),
        (16, plane(5)),
        (16, 0x04),
        (9, 0x47),
    ] {
        let mut file = Vector::named("grey8_lossy").file();
        let at = codestream_at(&file);
        file[at + offset] = byte;
        assert!(
            matches!(info(&file), Err(JxrError::Invalid(_))),
            "{offset} {byte:#x}"
        );
    }
}

#[test]
fn sizes_are_limited() {
    let vector = Vector::named("grey16_lossless");
    let file = vector.file();
    let bytes = u64::from(vector.width * vector.height) * 2;
    assert!(decode(&file, bytes).is_ok());
    assert!(matches!(
        decode(&file, bytes - 1),
        Err(JxrError::Invalid(_))
    ));
    // 65,536 rows and columns are too many for the caller here, and more
    // are refused whatever the caller allows.
    let at = codestream_at(&file);
    let mut large = file.clone();
    large[at + 12..at + 16].fill(0xFF);
    assert!(matches!(decode(&large, MANY), Err(JxrError::Invalid(_))));
    let mut huge = file[..at + 12].to_vec();
    huge[at + 10] &= 0x7F;
    huge.extend_from_slice(&0x1_0000u32.to_be_bytes());
    huge.extend_from_slice(&20u32.to_be_bytes());
    huge.extend_from_slice(&file[at + 16..]);
    assert!(matches!(info(&huge), Err(JxrError::Unsupported(_))));
    huge[at + 12..at + 16].fill(0xFF);
    assert!(matches!(info(&huge), Err(JxrError::Unsupported(_))));
}

/// Cut anywhere, a file fails to decode, or (when what is missing is not
/// needed) decodes to the same pixels.
#[test]
fn truncated_files_fail() {
    for vector in VECTORS {
        let file = vector.file();
        let pixels = decode(&file, MANY).unwrap().pixels;
        let mut complete = 0;
        for length in 0..file.len() {
            if let Ok(image) = decode(&file[..length], MANY) {
                assert!(image.pixels == pixels, "{} of {length}", vector.name);
                complete += 1;
            }
        }
        // Nothing but padding, or the alpha plane at the end.
        let unneeded = if vector.name == "rgba16_planar" {
            500
        } else {
            8
        };
        assert!(complete <= unneeded, "{}: {complete}", vector.name);
    }
}

/// Damaged files fail or decode, but never panic. `EOV_JXR_FUZZ=1000000`
/// runs longer.
#[test]
fn mutated_files_never_panic() {
    let mut seeds: Vec<Vec<u8>> = VECTORS.iter().map(Vector::file).collect();
    seeds.extend((1000..1030).map(|seed| random_image(seed, 3, true).1));
    let rounds: u64 = std::env::var("EOV_JXR_FUZZ")
        .ok()
        .and_then(|rounds| rounds.parse().ok())
        .unwrap_or(6000);
    let mut random = Random::new(0xEC0);
    let (mut decoded, mut refused) = (0u64, 0u64);
    for _ in 0..rounds {
        let mut file = seeds[random.below(seeds.len() as u64) as usize].clone();
        let at = codestream_at(&file);
        for _ in 0..1 + random.below(5) {
            if file.is_empty() {
                break;
            }
            // Half of the changes are to the headers.
            let end = if random.flag() {
                (at + 64).min(file.len())
            } else {
                file.len()
            };
            let position = random.below(end as u64) as usize;
            match random.below(6) {
                0 => file[position] = random.word() as u8,
                1 => file[position] ^= 1 << random.below(8),
                2 => file[position] = random.pick(&[0, 0xFF, 0x7F, 0x80]),
                3 => {
                    let end = (position + random.below(64) as usize).min(file.len());
                    file.drain(position..end);
                }
                4 => {
                    let end = (position + random.below(16) as usize).min(file.len());
                    let copy = file[position..end].to_vec();
                    file.splice(position..position, copy);
                }
                _ => file.truncate(position),
            }
        }
        let _ = info(&file);
        match decode(&file, 1 << 18) {
            Ok(_) => decoded += 1,
            Err(_) => refused += 1,
        }
    }
    assert!(decoded > rounds / 100, "{decoded} of {rounds} decoded");
    assert!(refused > rounds / 10, "{refused} of {rounds} refused");
}

/// Bytes that are no image at all.
#[test]
fn junk_never_panics() {
    let mut random = Random::new(77);
    let file = Vector::named("grey8_lossy").file();
    let at = codestream_at(&file);
    for _ in 0..2000 {
        // After valid headers, or after the container only.
        let keep = random.pick(&[0, at, at + 12, at + 16, at + 24, at + 40]);
        let mut junk = file[..keep].to_vec();
        for _ in 0..random.below(400) {
            junk.push(random.word() as u8);
        }
        let _ = info(&junk);
        let _ = decode(&junk, 1 << 18);
    }
}
