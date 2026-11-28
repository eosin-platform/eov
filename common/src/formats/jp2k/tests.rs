//! Tests of the decoder: streams of the test encoder ([`super::encode`])
//! with random options, and streams of another encoder.

use super::codestream::{Progression, Volume, block_style};
use super::encode::{Coding, Headers, Options, Random, Source, Steps, encode};
use super::*;

/// An image to encode, and how.
#[derive(Debug, Clone)]
struct Case {
    width: u32,
    height: u32,
    sources: Vec<Source>,
    options: Options,
}

impl Case {
    fn encode(&self) -> Vec<u8> {
        encode(self.width, self.height, &self.sources, &self.options)
    }
}

const ORDERS: [Progression; 5] = [
    Progression::Lrcp,
    Progression::Rlcp,
    Progression::Rpcl,
    Progression::Pcrl,
    Progression::Cprl,
];

/// The samples of a component: waves, edges and noise in its range.
fn samples(
    (width, height): (u32, u32),
    precision: u8,
    signed: bool,
    random: &mut Random,
) -> Vec<i32> {
    let range = 1i64 << precision;
    let kind = random.below(4);
    let (a, b) = (
        1 + i64::from(random.below(9)),
        1 + i64::from(random.below(9)),
    );
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (i64::from(x), i64::from(y))))
        .map(|(x, y)| {
            let noise = i64::from(random.below(1 << 16));
            let value = match kind {
                0 => noise,
                1 => (x * a + y * b) * range / 97 + noise * range / (1 << 20),
                2 => ((x / 5 + y / 3) % 2) * (range - 1),
                _ => range / 3,
            };
            let value = value.rem_euclid(range);
            (if signed { value - range / 2 } else { value }) as i32
        })
        .collect()
}

/// Precinct sizes for `levels` levels: none, or random ones.
fn precincts(levels: u8, random: &mut Random) -> Vec<(u8, u8)> {
    if random.once_in(2) {
        return Vec::new();
    }
    (0..=levels)
        .map(|resolution| {
            let least = u32::from(resolution > 0);
            let mut size = || (least + random.below(7)) as u8;
            (size(), size())
        })
        .collect()
}

fn coding(reversible: bool, random: &mut Random) -> Coding {
    let levels = random.below(6) as u8;
    let block = (2 + random.below(7)) as u8;
    Coding {
        levels,
        block: (
            block,
            (2 + random.below(7)).min(12 - u32::from(block)) as u8,
        ),
        style: if random.once_in(2) {
            random.below(64) as u8
        } else {
            0
        },
        reversible,
        precincts: precincts(levels, random),
    }
}

/// An image and options from `seed`.
fn random_case(seed: u32) -> Case {
    let mut random = Random::new(seed);
    let random = &mut random;
    let side = |random: &mut Random| match random.below(4) {
        0 => 1 + random.below(4),
        1 => 1 + random.below(80),
        _ => 1 + random.below(40),
    };
    let (width, height) = (side(random), side(random));
    let origin = if random.once_in(3) {
        (random.below(30), random.below(30))
    } else {
        (0, 0)
    };
    let count = 1 + random.below(4) as usize;
    let subsampled = random.once_in(4);
    let component_transform = count >= 3 && !subsampled && random.once_in(2);
    let reversible = !random.once_in(3);
    let precision = 1 + random.below(16) as u8;
    let signed = random.once_in(3);
    let mut sources = Vec::new();
    for _ in 0..count {
        let mut distance = || {
            if subsampled {
                1 + random.below(3) as u8
            } else {
                1
            }
        };
        let (xrsiz, yrsiz) = (distance(), distance());
        let precision = if component_transform || random.once_in(2) {
            precision
        } else {
            1 + random.below(16) as u8
        };
        let size = |origin: u32, size: u32, distance: u8| {
            let distance = u32::from(distance);
            (origin + size).div_ceil(distance) - origin.div_ceil(distance)
        };
        let shape = (size(origin.0, width, xrsiz), size(origin.1, height, yrsiz));
        let (xrsiz, yrsiz, shape) = if shape.0 == 0 || shape.1 == 0 {
            (1, 1, (width, height))
        } else {
            (xrsiz, yrsiz, shape)
        };
        sources.push(Source {
            xrsiz,
            yrsiz,
            precision,
            signed,
            samples: samples(shape, precision, signed, random),
        });
    }
    let layers = 1 + random.below(5) as u16;
    let main = coding(reversible, random);
    let component_coding = if random.once_in(3) && !component_transform {
        (0..count)
            .map(|_| random.once_in(2).then(|| coding(reversible, random)))
            .collect()
    } else {
        Vec::new()
    };
    // Regions of interest need twice the bit-planes.
    let roi = if random.once_in(6) && sources.iter().all(|s| s.precision <= 6) {
        (0..count)
            .map(|_| 14 * u8::from(random.once_in(2)))
            .collect()
    } else {
        Vec::new()
    };
    let (tile, tile_origin) = if random.once_in(3) {
        let tile = (8 + random.below(60), 8 + random.below(60));
        let start = |random: &mut Random, origin: u32, size: u32| {
            origin - random.below(size.min(origin + 1))
        };
        (
            tile,
            (
                start(random, origin.0, tile.0),
                start(random, origin.1, tile.1),
            ),
        )
    } else {
        ((0, 0), (0, 0))
    };
    let order = ORDERS[random.below(5) as usize];
    let changes = if random.once_in(4) {
        // Some packets in other orders, then all that are left.
        let mut changes: Vec<Volume> = (0..1 + random.below(4))
            .map(|_| {
                let resolution = random.below(5) as u8;
                let component = random.below(count as u32) as u16;
                Volume {
                    order: ORDERS[random.below(5) as usize],
                    resolutions: (resolution, resolution + 1 + random.below(5) as u8),
                    components: (component, component + 1 + random.below(4) as u16),
                    layers: 1 + random.below(u32::from(layers)) as u16,
                }
            })
            .collect();
        changes.push(Volume {
            order,
            resolutions: (0, 33),
            components: (0, [255, 256][random.below(2) as usize]),
            layers,
        });
        changes
    } else {
        Vec::new()
    };
    Case {
        width,
        height,
        sources,
        options: Options {
            origin,
            tile,
            tile_origin,
            order,
            layers,
            component_transform,
            coding: main,
            component_coding,
            steps: [Steps::Exponents, Steps::Derived, Steps::Expounded][random.below(3) as usize],
            guard_bits: 2 + random.below(3) as u8,
            roi,
            changes,
            in_tile_headers: random.once_in(4),
            start_markers: random.once_in(3),
            end_markers: random.once_in(3),
            headers: match random.below(5) {
                0 => Headers::Main,
                1 => Headers::TilePart,
                _ => Headers::WithPackets,
            },
            packets_per_part: if random.once_in(3) {
                1 + random.below(20) as usize
            } else {
                0
            },
            interleave: random.once_in(2),
            informative: random.once_in(3),
            open_end: random.once_in(4),
            seed,
        },
    }
}

/// Checks a decoded image against what was encoded, with a tolerance of
/// `most` for the irreversible wavelet.
fn check(case: &Case, image: &Jp2kImage, most: i32) {
    assert_eq!((image.width, image.height), (case.width, case.height));
    assert!(image.complete);
    assert_eq!(image.components.len(), case.sources.len());
    for (index, (component, source)) in image.components.iter().zip(&case.sources).enumerate() {
        assert_eq!(
            (
                component.xrsiz,
                component.yrsiz,
                component.precision,
                component.signed
            ),
            (source.xrsiz, source.yrsiz, source.precision, source.signed)
        );
        let reversible = case
            .options
            .component_coding
            .get(index)
            .and_then(Option::as_ref)
            .unwrap_or(&case.options.coding)
            .reversible;
        if reversible {
            assert!(
                component.samples == source.samples,
                "component {index} of {:?}",
                case.options
            );
        } else {
            assert_eq!(component.samples.len(), source.samples.len());
            for (a, b) in component.samples.iter().zip(&source.samples) {
                assert!(
                    (a - b).abs() <= most,
                    "{a} instead of {b} in component {index} of {:?}",
                    case.options
                );
            }
        }
    }
}

#[test]
fn random_streams_decode_to_what_was_encoded() {
    for seed in 0..400 {
        let case = random_case(seed);
        let data = case.encode();
        assert!(is_jpeg_2000(&data));
        let image = match decode(&data, 1 << 20) {
            Ok(image) => image,
            Err(why) => panic!("seed {seed}: {why}: {:?}", case.options),
        };
        check(&case, &image, 4);
    }
}

/// The samples of a vector: every component's width and samples.
fn expected(vector: &vectors::Vector, image: &Jp2kImage) -> Vec<Vec<i32>> {
    let half = if vector.signed {
        1 << (vector.precision - 1)
    } else {
        0
    };
    let mut bytes = vector
        .samples
        .map(vectors::bytes)
        .unwrap_or_default()
        .into_iter();
    image
        .components
        .iter()
        .enumerate()
        .map(|(c, component)| {
            (0..component.height)
                .flat_map(|y| (0..component.width).map(move |x| (x, y)))
                .map(|(x, y)| {
                    if vector.samples.is_none() {
                        return vectors::pixel(x, y, c as u32, vector.precision, vector.signed);
                    }
                    let mut value = 0;
                    for _ in 0..vector.precision.div_ceil(8) {
                        value = value << 8 | i32::from(bytes.next().unwrap());
                    }
                    value - half
                })
                .collect()
        })
        .collect()
}

#[test]
fn streams_of_other_encoders_decode() {
    for vector in vectors::VECTORS {
        let name = vector.name;
        let data = vectors::bytes(vector.stream);
        let info = info(&data).unwrap();
        let image = decode(&data, info.samples()).unwrap_or_else(|why| panic!("{name}: {why}"));
        assert!(image.complete, "{name}");
        assert_eq!((image.width, image.height), vector.size, "{name}");
        assert_eq!((info.width, info.height), vector.size, "{name}");
        assert_eq!(image.components.len(), vector.components, "{name}");
        let most = if info.reversible { 0 } else { 1 };
        for (component, expected) in image.components.iter().zip(expected(vector, &image)) {
            assert_eq!(component.precision, vector.precision, "{name}");
            assert_eq!(component.signed, vector.signed, "{name}");
            assert_eq!(component.samples.len(), expected.len(), "{name}");
            for (a, b) in component.samples.iter().zip(&expected) {
                assert!((a - b).abs() <= most, "{name}: {a} instead of {b}");
            }
        }
    }
}

/// A small colour image in one tile: reversible, with the component
/// transform, three levels and two quality layers.
fn small() -> Case {
    let mut random = Random::new(5);
    let sources = (0..3)
        .map(|_| Source {
            xrsiz: 1,
            yrsiz: 1,
            precision: 8,
            signed: false,
            samples: samples((40, 30), 8, false, &mut random),
        })
        .collect();
    Case {
        width: 40,
        height: 30,
        sources,
        options: Options {
            order: Progression::Rlcp,
            layers: 2,
            component_transform: true,
            coding: Coding {
                levels: 3,
                block: (4, 4),
                style: 0,
                reversible: true,
                precincts: Vec::new(),
            },
            ..Options::default()
        },
    }
}

/// The codestream of [`small`] with `content` in place of the bytes at
/// `offset` of the content of its first `code` marker segment.
fn patched(code: u16, offset: usize, content: &[u8]) -> Vec<u8> {
    let mut data = small().encode();
    let at = data
        .windows(2)
        .position(|pair| pair == code.to_be_bytes())
        .unwrap();
    let at = at + 4 + offset;
    data[at..at + content.len()].copy_from_slice(content);
    data
}

#[test]
fn headers_are_read_without_the_data() {
    let case = small();
    let data = case.encode();
    let end = data
        .windows(2)
        .position(|pair| pair == [0xFF, 0x93])
        .unwrap();
    for data in [&data[..], &data[..end]] {
        let info = info(data).unwrap();
        assert_eq!((info.width, info.height), (40, 30));
        assert_eq!((info.tile_width, info.tile_height), (40, 30));
        assert_eq!(info.components.len(), 3);
        assert_eq!(
            info.components[1],
            ComponentInfo {
                width: 40,
                height: 30,
                xrsiz: 1,
                yrsiz: 1,
                precision: 8,
                signed: false
            }
        );
        assert_eq!((info.resolutions, info.layers), (4, 2));
        assert!(info.reversible);
        assert_eq!(info.colour, Colour::Unspecified);
        assert_eq!(info.samples(), 3600);
    }
    assert!(decode(&data, 3600).is_ok());
    assert!(decode(&data, 3599).unwrap_err().contains("3599"));
    assert!(decode(&data[..end], 3600).is_err());
    let vector = |name: &str| {
        let vector = vectors::VECTORS.iter().find(|vector| vector.name == name);
        vectors::bytes(vector.unwrap().stream)
    };
    let subsampled = info(&vector("subsampled")).unwrap();
    let shapes: Vec<_> = subsampled
        .components
        .iter()
        .map(|c| (c.width, c.height, c.xrsiz, c.yrsiz))
        .collect();
    assert_eq!(shapes, [(24, 18, 1, 1), (12, 9, 2, 2), (12, 18, 2, 1)]);
    assert!(!info(&vector("rgb_irreversible")).unwrap().reversible);
    assert_eq!(info(&vector("rgb_jp2")).unwrap().colour, Colour::Srgb);
    let signed = info(&vector("signed_12_bits")).unwrap().components[0];
    assert_eq!((signed.precision, signed.signed), (12, true));
    let tiles = info(&vector("grey_tiles_with_offsets")).unwrap();
    assert_eq!((tiles.tile_width, tiles.tile_height), (12, 10));
}

#[test]
fn images_decode_without_their_highest_resolutions() {
    let mut compared = 0;
    for seed in 0..300 {
        let mut case = random_case(seed);
        let options = &mut case.options;
        options.component_transform = false;
        options.coding.reversible = true;
        options.component_coding.clear();
        options.roi.clear();
        let discard = 1 + seed as u8 % 3;
        let data = case.encode();
        let result = decode_reduced(&data, discard, 1 << 20);
        if discard > case.options.coding.levels {
            assert!(result.unwrap_err().contains("resolutions"), "seed {seed}");
            continue;
        }
        let image = result.unwrap_or_else(|why| panic!("seed {seed}: {why}"));
        let full = decode(&data, 1 << 20).unwrap();
        let (x0, y0) = case.options.origin;
        let half = |value: u32| value.div_ceil(1 << discard);
        assert_eq!(image.width, half(x0 + case.width) - half(x0));
        assert_eq!(image.height, half(y0 + case.height) - half(y0));
        // Every tile's smaller resolution is what is low-pass after that many
        // forward transforms.
        let size = codestream::Codestream::parse(&data).unwrap().size;
        for (index, (component, whole)) in image.components.iter().zip(&full.components).enumerate()
        {
            let (cx0, cy0, _, _) = size.component_bounds(index);
            let shift = if whole.signed {
                0
            } else {
                1 << (whole.precision - 1)
            };
            let (low, high) = whole.range();
            for tile in 0..size.tiles() {
                let (tx0, ty0, tx1, ty1) = size.tile_bounds(tile);
                let (dx, dy) = (u32::from(whole.xrsiz), u32::from(whole.yrsiz));
                let (tx0, ty0) = (tx0.div_ceil(dx), ty0.div_ceil(dy));
                let (tx1, ty1) = (tx1.div_ceil(dx), ty1.div_ceil(dy));
                let mut plane: Vec<i32> = (ty0..ty1)
                    .flat_map(|y| (tx0..tx1).map(move |x| (x, y)))
                    .map(|(x, y)| {
                        whole.samples[((y - cy0) * whole.width + x - cx0) as usize] - shift
                    })
                    .collect();
                let (width, height) = ((tx1 - tx0) as usize, (ty1 - ty0) as usize);
                wavelet::forward::transform(
                    &mut plane,
                    (width, height),
                    (i64::from(tx0), i64::from(ty0)),
                    usize::from(discard),
                    wavelet::forward::reversible,
                );
                for y in half(ty0)..half(ty1) {
                    for x in half(tx0)..half(tx1) {
                        let at = (y - half(ty0)) as usize * width + (x - half(tx0)) as usize;
                        let expected = (plane[at] + shift).clamp(low, high);
                        let (px, py) = (x - half(cx0), y - half(cy0));
                        let found = component.samples[(py * component.width + px) as usize];
                        assert_eq!(found, expected, "seed {seed}, component {index}");
                        compared += 1;
                    }
                }
            }
        }
    }
    assert!(compared > 10_000, "{compared}");
    let data = small().encode();
    assert!(decode_reduced(&data, 33, 1 << 20).is_err());
    assert!(decode_reduced(&data, u8::MAX, 1 << 20).is_err());
    // The limit is on the samples that are decoded.
    assert!(decode_reduced(&data, 2, 10 * 8 * 3).is_ok());
    assert!(decode_reduced(&data, 2, 10 * 8 * 3 - 1).is_err());
}

#[test]
fn images_convert_to_colours_and_16_bits() {
    let component = |width, height, xrsiz, yrsiz, precision, signed, samples: &[i32]| Component {
        width,
        height,
        xrsiz,
        yrsiz,
        precision,
        signed,
        samples: samples.to_vec(),
        x0: 0,
        y0: 0,
    };
    let image = |width, height, components: Vec<Component>| Jp2kImage {
        width,
        height,
        components,
        colour: Colour::Unspecified,
        complete: true,
        x0: 0,
        y0: 0,
        colour_components: None,
    };
    // Colours of 8, 16, 4 and 1 bits; a fourth component is left out.
    let mut colours = image(
        2,
        1,
        vec![
            component(2, 1, 1, 1, 8, false, &[0, 255]),
            component(2, 1, 1, 1, 16, false, &[65_535, 32_768]),
            component(2, 1, 1, 1, 4, false, &[15, 5]),
            component(2, 1, 1, 1, 1, false, &[1, 0]),
        ],
    );
    assert_eq!(colours.to_rgb8().unwrap(), [0, 255, 255, 255, 128, 85]);
    colours.colour_components = Some([3, 0, 2]);
    assert_eq!(colours.to_rgb8().unwrap(), [255, 0, 255, 0, 255, 85]);
    colours.colour_components = Some([0, 1, 9]);
    assert!(colours.to_rgb8().is_err());
    // Grey, with alpha or without.
    let mut grey = image(2, 1, vec![component(2, 1, 1, 1, 8, false, &[7, 200])]);
    assert_eq!(grey.to_rgb8().unwrap(), [7, 7, 7, 200, 200, 200]);
    grey.components
        .push(component(2, 1, 1, 1, 8, false, &[0, 0]));
    assert_eq!(grey.to_rgb8().unwrap(), [7, 7, 7, 200, 200, 200]);
    // Luma and chroma.
    let mut sycc = image(
        1,
        1,
        vec![
            component(1, 1, 1, 1, 8, false, &[100]),
            component(1, 1, 1, 1, 8, false, &[128]),
            component(1, 1, 1, 1, 8, false, &[228]),
        ],
    );
    assert_eq!(sycc.to_rgb8().unwrap(), [100, 128, 228]);
    sycc.colour = Colour::Sycc;
    assert_eq!(sycc.to_rgb8().unwrap(), [240, 29, 100]);
    sycc.colour = Colour::Other(12);
    assert!(sycc.to_rgb8().unwrap_err().contains("12"));
    // 16 bits.
    let deep = image(
        2,
        2,
        vec![
            component(2, 2, 1, 1, 16, false, &[0, 1, 40_000, 65_535]),
            component(2, 2, 1, 1, 12, true, &[-2048, -1, 0, 2047]),
            component(2, 2, 1, 1, 12, false, &[0, 1, 2, 4095]),
        ],
    );
    assert_eq!(deep.to_u16(0).unwrap(), [0, 1, 40_000, 65_535]);
    assert_eq!(deep.to_i16(1).unwrap(), [-2048, -1, 0, 2047]);
    assert_eq!(deep.to_u16(2).unwrap(), [0, 1, 2, 4095]);
    assert_eq!(deep.to_i16(2).unwrap(), [0, 1, 2, 4095]);
    assert!(deep.to_i16(0).is_err() && deep.to_u16(1).is_err());
    assert!(deep.to_u16(3).is_err() && deep.to_i16(3).is_err());
    assert!(deep.to_rgb8().unwrap_err().contains("signed"));
    // Samples of a subsampled component are repeated; with an offset, the
    // image may start between two.
    let mut sub = image(
        5,
        3,
        vec![component(3, 2, 2, 2, 8, false, &[1, 2, 3, 4, 5, 6])],
    );
    assert_eq!(
        sub.upsampled(0).unwrap().into_owned(),
        [1, 1, 2, 2, 3, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6]
    );
    (sub.x0, sub.y0) = (3, 1);
    (sub.components[0].x0, sub.components[0].y0) = (2, 1);
    assert_eq!(
        sub.upsampled(0).unwrap().into_owned(),
        [1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 1, 1, 1, 2, 2]
    );
    assert_eq!(sub.to_u16(0).unwrap().len(), 15);
    assert!(sub.upsampled(1).is_err());
    sub.components[0].samples.truncate(2);
    assert!(sub.upsampled(0).is_err());
    (sub.components[0].width, sub.components[0].samples) = (0, Vec::new());
    assert!(sub.upsampled(0).is_err());
}

#[test]
fn what_is_not_supported_is_named() {
    use codestream::marker::{COD, QCD, SIZ};
    let error = |data: Vec<u8>| {
        assert_eq!(decode(&data, 1 << 20), Err(info(&data).unwrap_err()));
        decode(&data, 1 << 20).unwrap_err()
    };
    let max = u32::MAX.to_be_bytes();
    for (data, what) in [
        // The image and its tiles.
        (patched(SIZ, 2, &[0; 4]), "empty"),
        (patched(SIZ, 10, &max), "empty"),
        (patched(SIZ, 18, &[0; 4]), "tiles without pixels"),
        (patched(SIZ, 18, &[0, 0, 0, 1, 0, 0, 0, 1]), ""),
        (patched(SIZ, 26, &max), "tile grid"),
        (patched(SIZ, 34, &[0, 9]), "9 components"),
        (patched(SIZ, 34, &[0, 0]), "0 components"),
        (patched(SIZ, 36, &[16]), "17-bit"),
        (patched(SIZ, 37, &[0]), "without samples"),
        // Coding styles.
        (patched(COD, 0, &[8]), "coding style 0x08"),
        (patched(COD, 1, &[5]), "progression order 5"),
        (patched(COD, 2, &[0, 0]), "layers"),
        (patched(COD, 4, &[2]), "component transform 2"),
        (patched(COD, 5, &[33]), "33 decomposition levels"),
        (patched(COD, 6, &[9]), "2^11"),
        (patched(COD, 6, &[5, 4]), "2^7 × 2^6"),
        (patched(COD, 8, &[0x40]), "HTJ2K"),
        (patched(COD, 8, &[0x80]), "0x80"),
        (patched(COD, 9, &[2]), "wavelet transform 2"),
        // Quantisation.
        (patched(QCD, 0, &[0x43]), "quantisation style 3"),
        // Other markers.
        (patched(QCD, 0, &[0x41]), "too many"),
    ] {
        if what.is_empty() {
            // Tiles of a pixel: as many as there are pixels.
            assert!(info(&data).is_ok());
            continue;
        }
        let why = error(data);
        assert!(why.contains(what), "{why}");
    }
    let mut many = patched(SIZ, 2, &[0, 1, 0, 0, 0, 0, 0, 2]);
    let at = many
        .windows(2)
        .position(|pair| pair == [0xFF, 0x51])
        .unwrap()
        + 4;
    many[at + 18..at + 26].copy_from_slice(&[0, 0, 0, 1, 0, 0, 0, 1]);
    assert!(error(many).contains("131072 tiles"));
    let unknown = small().encode();
    let cod = unknown
        .windows(2)
        .position(|pair| pair == [0xFF, 0x52])
        .unwrap();
    for (code, what) in [
        (0x74u16, "0xFF74"),
        (0x93, "SOD"),
        (0x58, "PLT"),
        (0xD9, "EOC"),
    ] {
        let mut data = unknown.clone();
        data.splice(cod..cod, [0xFF, code as u8, 0, 4, 1, 2]);
        assert!(error(data).contains(what));
    }
    // Markers that change nothing.
    for code in [0x50u8, 0x55, 0x56, 0x57, 0x59, 0x63, 0x64] {
        let mut data = unknown.clone();
        data.splice(cod..cod, [0xFF, code, 0, 4, 1, 2]);
        data.splice(cod..cod, [0xFF, 0x30]);
        assert!(decode(&data, 1 << 20).is_ok(), "0xFF{code:02X}");
    }
    // A reversible wavelet with quantised coefficients.
    let why = decode(&patched(QCD, 0, &[0x42]), 1 << 20).unwrap_err();
    assert!(why.contains("quantised"), "{why}");
    // More bit-planes than fit.
    let mut deep = small();
    deep.options.roi = vec![24];
    deep.options.component_transform = false;
    let why = decode(&deep.encode(), 1 << 20).unwrap_err();
    assert!(why.contains("bit-planes are not supported"), "{why}");
}

#[test]
fn damaged_codestreams_are_errors() {
    let case = small();
    let data = case.encode();
    let whole = decode(&data, 1 << 20).unwrap();
    // Something after the end, or no end at all.
    assert_eq!(
        decode(&[&data[..], b"\0more"].concat(), 1 << 20).unwrap(),
        whole
    );
    assert_eq!(decode(&data[..data.len() - 2], 1 << 20).unwrap(), whole);
    for (data, what) in [
        (b"".to_vec(), "not a JPEG 2000"),
        (vec![0xFF, 0x4F], "image size"),
        (vec![0xFF, 0x4F, 0xFF, 0x51], "SIZ"),
        (data[..60].to_vec(), ""),
    ] {
        assert!(decode(&data, 1 << 20).unwrap_err().contains(what));
        assert!(info(&data).unwrap_err().contains(what));
    }
    let error = |data: &[u8]| decode(data, 1 << 20).unwrap_err();
    let sot = data
        .windows(2)
        .position(|pair| pair == [0xFF, 0x90])
        .unwrap();
    let patch = |offset: usize, content: &[u8]| {
        let mut data = data.clone();
        data[sot + offset..sot + offset + content.len()].copy_from_slice(content);
        data
    };
    assert!(
        error(&patch(4, &[0, 1])).contains("tile 1"),
        "the tile's index"
    );
    assert!(
        error(&patch(10, &[1])).contains("tile-part 1"),
        "its part's"
    );
    assert!(
        error(&patch(6, &[0, 0, 0, 5])).contains("5 bytes"),
        "its length"
    );
    assert!(error(&patch(6, &[0, 0, 0, 40])).contains("instead of a tile-part"));
    assert!(error(&patch(2, &[0, 11])).contains("SOT"));
    // An open end is fine, with EOC or without.
    let open = patch(6, &[0; 4]);
    assert_eq!(decode(&open, 1 << 20).unwrap(), whole);
    assert_eq!(decode(&open[..open.len() - 2], 1 << 20).unwrap(), whole);
    // The same tile twice, or one of several missing.
    let twice = [&data[..data.len() - 2], &data[sot..]].concat();
    assert!(error(&twice).contains("tile-part 0"));
    let mut tiles = small();
    tiles.options.tile = (20, 30);
    let tiles = tiles.encode();
    let second = tiles
        .windows(6)
        .rposition(|bytes| bytes == [0xFF, 0x90, 0, 10, 0, 1])
        .unwrap();
    assert!(error(&tiles[..second]).contains("tile 1 of 2 is missing"));
    // No tile-parts; a tile-part's header without its end.
    assert!(error(&data[..sot]).contains("main header"));
    let eoc = [&data[..sot], &[0xFF, 0xD9]].concat();
    assert!(error(&eoc).contains("EOC"));
    assert!(error(&data[..sot + 12]).contains("header"));
    // Data of packets that does not add up, although the codestream ends.
    let mut short = patch(6, &((data.len() - sot - 22) as u32).to_be_bytes());
    short.drain(data.len() - 22..data.len() - 2);
    assert!(error(&short).contains("missing"));
    // Padding after the packets, or data that does not belong there.
    let padded = |padding: &[u8]| {
        let mut data = data.clone();
        let end = data.len() - 2;
        let length = ((end - sot + padding.len()) as u32).to_be_bytes();
        data[sot + 6..sot + 10].copy_from_slice(&length);
        data.splice(end..end, padding.iter().copied());
        decode(&data, 1 << 20)
    };
    for padding in [&[][..], &[0], &[0; 9], &[0xFF; 3], &[0xFF, 0xD9]] {
        assert_eq!(padded(padding).unwrap(), whole);
    }
    for more in [&[1][..], &[0, 1], &[0xFF, 0x00], &[0x80, 0x80]] {
        assert!(padded(more).unwrap_err().contains("more data than packets"));
    }
    // Packet headers with a start or end marker missing where it has to be.
    let mut marked = small();
    marked.options.end_markers = true;
    let mut marked = marked.encode();
    assert!(decode(&marked, 1 << 20).is_ok());
    let eph = marked
        .windows(2)
        .position(|pair| pair == [0xFF, 0x92])
        .unwrap();
    marked[eph + 1] = 0x12;
    assert!(error(&marked).contains("end marker"));
    // A segmentation symbol that is not one.
    let mut segmented = small();
    segmented.options.coding.style = block_style::SEGMENTATION;
    let segmented = segmented.encode();
    let sod = segmented
        .windows(2)
        .position(|pair| pair == [0xFF, 0x93])
        .unwrap();
    let damaged = (sod + 40..segmented.len() - 10)
        .filter(|&at| {
            let mut data = segmented.clone();
            data[at] ^= 0x55;
            decode(&data, 1 << 20).is_err()
        })
        .count();
    assert!(2 * damaged > segmented.len() - sod, "{damaged}");
}

#[test]
fn streams_cut_short_decode_in_part_or_not_at_all() {
    let mut partly = 0;
    let mut streams: Vec<Vec<u8>> = vectors::VECTORS
        .iter()
        .filter(|vector| vector.stream.len() < 900)
        .map(|vector| vectors::bytes(vector.stream))
        .collect();
    streams.push(small().encode());
    streams.extend(
        (0..40)
            .map(|seed| random_case(seed).encode())
            .filter(|data| data.len() < 1500),
    );
    for data in &streams {
        let whole = decode(data, 1 << 20).unwrap();
        for len in 0..data.len() {
            let Ok(image) = decode(&data[..len], 1 << 20) else {
                continue;
            };
            assert_eq!(
                (image.width, image.height, image.components.len()),
                (whole.width, whole.height, whole.components.len())
            );
            for (a, b) in image.components.iter().zip(&whole.components) {
                assert_eq!(a.samples.len(), b.samples.len());
                let (low, high) = a.range();
                assert!(a.samples.iter().all(|s| (low..=high).contains(s)));
            }
            if image.complete {
                // All that is missing is the end.
                assert_eq!(image.components, whole.components);
            } else {
                partly += 1;
            }
        }
        assert!(decode(&data[..data.len() - 2], 1 << 20).is_ok());
    }
    assert!(partly > 1000, "{partly}");

    // The more there is, the closer it comes.
    let mut case = small();
    case.options.order = Progression::Rpcl;
    case.options.layers = 1;
    case.options.coding.precincts = vec![(3, 3); 4];
    for (component, source) in case.sources.iter_mut().enumerate() {
        source.samples = (0..1200)
            .map(|i| ((i % 40) * 4 + (i / 40) * 3 + component as i32 * 20) % 256)
            .collect();
    }
    let data = case.encode();
    let sod = data
        .windows(2)
        .position(|pair| pair == [0xFF, 0x93])
        .unwrap();
    let error = |len: usize| {
        let image = decode(&data[..len], 1 << 20).ok()?;
        let sums = image.components.iter().zip(&case.sources);
        let sum: i32 = sums
            .flat_map(|(a, b)| a.samples.iter().zip(&b.samples))
            .map(|(a, b)| (a - b).abs())
            .sum();
        Some(f64::from(sum) / 3600.0)
    };
    assert_eq!(error(sod + 3), None, "too little to show");
    let errors: Vec<f64> = (0..=10)
        .filter_map(|tenth| error(sod + 2 + (data.len() - sod - 2) * tenth / 10))
        .collect();
    assert!(errors.len() > 5, "{errors:?}");
    assert!(errors.is_sorted_by(|a, b| a + 0.2 >= *b), "{errors:?}");
    assert!(errors[0] < 10.0, "{errors:?}");
    assert_eq!(errors.last(), Some(&0.0));
    // The same when the length of the tile-part is left open, unless the
    // codestream says that it ends there.
    case.options.open_end = true;
    let open = case.encode();
    let half = (sod + open.len()) / 2;
    let image = decode(&open[..half], 1 << 20).unwrap();
    assert!(!image.complete);
    assert_eq!(
        image.components,
        decode(&data[..half], 1 << 20).unwrap().components
    );
    let ended = [&open[..half], &[0xFF, 0xD9]].concat();
    assert!(decode(&ended, 1 << 20).unwrap_err().contains("missing"));
}

/// Changes some bytes of `data`.
fn damage(data: &mut Vec<u8>, random: &mut Random) {
    for _ in 0..1 + random.below(4) {
        let at = random.below(data.len() as u32) as usize;
        match random.below(8) {
            0 => data.truncate(at.max(1)),
            1 => data[at] = random.below(256) as u8,
            2 => data[at] = [0, 1, 0x7F, 0x80, 0xFE, 0xFF][random.below(6) as usize],
            3 => {
                let end = (at + random.below(9) as usize).min(data.len());
                data.drain(at..end);
                if data.is_empty() {
                    data.push(0);
                }
            }
            4 => {
                let byte = random.below(256) as u8;
                data.splice(at..at, vec![byte; random.below(9) as usize]);
            }
            // Half of the damage is to the headers.
            5 => {
                let at = at % 100.min(data.len());
                data[at] ^= 1 << random.below(8);
            }
            _ => data[at] ^= 1 << random.below(8),
        }
    }
}

#[test]
fn damaged_streams_never_panic() {
    let mut streams: Vec<Vec<u8>> = vectors::VECTORS
        .iter()
        .map(|vector| vectors::bytes(vector.stream))
        .collect();
    streams.extend((0..60).map(|seed| random_case(seed).encode()));
    let mut random = Random::new(77);
    let (mut decoded, mut refused) = (0, 0);
    for round in 0..8000 {
        let mut data = streams[round % streams.len()].clone();
        damage(&mut data, &mut random);
        let _ = info(&data);
        match decode_reduced(&data, (round % 11 / 10) as u8, 1 << 17) {
            Ok(image) => {
                decoded += 1;
                assert!(image.samples() <= 1 << 17);
                for component in &image.components {
                    let (low, high) = component.range();
                    assert!(component.samples.iter().all(|s| (low..=high).contains(s)));
                }
                let _ = image.to_rgb8();
                for index in 0..image.components.len() {
                    let _ = (image.to_u16(index), image.to_i16(index));
                }
            }
            Err(_) => refused += 1,
        }
    }
    assert!(decoded > 500 && refused > 500, "{decoded}, {refused}");
}

/// A codestream of a grey image in one tile, with one resolution and the
/// smallest code-blocks: `cod` is the start of COD (style, order, layers,
/// transform), `precincts` the size of its precincts if the style says so,
/// `poc` the content of a POC marker segment.
fn bare(size: (u32, u32), cod: [u8; 5], precincts: &[u8], poc: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = vec![0xFF, 0x4F];
    let mut segment = |code: u8, content: &[u8]| {
        out.extend([0xFF, code]);
        out.extend((content.len() as u16 + 2).to_be_bytes());
        out.extend_from_slice(content);
    };
    let mut siz = vec![0, 0];
    for value in [size.0, size.1, 0, 0, size.0, size.1, 0, 0] {
        siz.extend(value.to_be_bytes());
    }
    siz.extend([0, 1, 7, 1, 1]);
    segment(0x51, &siz);
    segment(0x52, &[&cod[..], &[0, 0, 0, 0, 1], precincts].concat());
    segment(0x5C, &[0x40, 8 << 3]);
    if !poc.is_empty() {
        segment(0x5F, poc);
    }
    let mut sot = vec![0, 0];
    sot.extend((14 + data.len() as u32).to_be_bytes());
    sot.extend([0, 1]);
    segment(0x90, &sot);
    out.extend([0xFF, 0x93]);
    out.extend_from_slice(data);
    out.extend([0xFF, 0xD9]);
    out
}

/// The marker segments of a codestream's headers: the marker, where it is,
/// how long the segment is, and where the SOT segment of its tile-part is.
fn segments(data: &[u8]) -> Vec<(u16, usize, usize, usize)> {
    let u16_at = |at: usize| u16::from_be_bytes([data[at], data[at + 1]]);
    let mut found = Vec::new();
    let (mut at, mut sot) = (2, 0);
    while u16_at(at) != 0xFFD9 {
        if u16_at(at) == 0xFF93 {
            let length = &data[sot + 6..sot + 10];
            at = sot + u32::from_be_bytes(length.try_into().unwrap()) as usize;
            continue;
        }
        if u16_at(at) == 0xFF90 {
            sot = at;
        }
        let len = usize::from(u16_at(at + 2)) + 2;
        found.push((u16_at(at), at, len, sot));
        at += len;
    }
    found
}

#[test]
fn packed_packet_headers_are_complete() {
    let mut case = small();
    case.options.packets_per_part = 5;
    for (headers, code) in [(Headers::Main, 0xFF60), (Headers::TilePart, 0xFF61)] {
        case.options.headers = headers;
        let data = case.encode();
        let whole = decode(&data, 1 << 20).unwrap();
        check(&case, &whole, 0);
        let packed: Vec<_> = segments(&data)
            .into_iter()
            .filter(|segment| segment.0 == code)
            .collect();
        assert!(packed.len() > 2, "{headers:?}");
        for (_, at, len, sot) in packed {
            // Without the segment (the tile-part is that much shorter), or
            // with another number.
            let mut without = data.clone();
            if sot > 0 {
                let length = u32::from_be_bytes(data[sot + 6..sot + 10].try_into().unwrap());
                let length = (length - len as u32).to_be_bytes();
                without[sot + 6..sot + 10].copy_from_slice(&length);
            }
            without.drain(at..at + len);
            match decode(&without, 1 << 20) {
                // There was nothing in it.
                Ok(image) => assert!(len == 5 && image == whole, "{headers:?} at {at}"),
                Err(_) => assert!(len > 5),
            }
            let mut renumbered = data.clone();
            renumbered[at + 4] = 200;
            assert!(decode(&renumbered, 1 << 20).is_err(), "{headers:?} at {at}");
        }
    }
}

#[test]
fn transformed_components_have_to_match() {
    // Three components in empty packets, the first three transformed.
    let stream = |shapes: [[u8; 3]; 3], coc: &[u8]| {
        let mut out = vec![0xFF, 0x4F, 0xFF, 0x51, 0, 47, 0, 0];
        for value in [8u32, 8, 0, 0, 8, 8, 0, 0] {
            out.extend(value.to_be_bytes());
        }
        out.extend([0, 3]);
        out.extend(shapes.concat());
        out.extend([0xFF, 0x52, 0, 12, 0, 0, 0, 1, 1, 0, 4, 4, 0, 1]);
        out.extend([0xFF, 0x5C, 0, 4, 0x40, 8 << 3]);
        out.extend_from_slice(coc);
        out.extend([0xFF, 0x90, 0, 10, 0, 0, 0, 0, 0, 17, 0, 1, 0xFF, 0x93]);
        out.extend([0, 0, 0, 0xFF, 0xD9]);
        out
    };
    let same = [[7, 1, 1]; 3];
    let image = decode(&stream(same, &[]), 1 << 20).unwrap();
    assert_eq!(image.to_rgb8().unwrap(), [128; 192]);
    for shapes in [
        [[7, 1, 1], [7, 2, 1], [7, 1, 1]],
        [[7, 1, 2], [7, 2, 1], [7, 1, 2]],
    ] {
        let why = decode(&stream(shapes, &[]), 1 << 20).unwrap_err();
        assert!(why.contains("sizes"), "{why}");
    }
    // The second with the other wavelet.
    let coc = [0xFF, 0x53, 0, 9, 1, 0, 0, 4, 4, 0, 0];
    let why = decode(&stream(same, &coc), 1 << 20).unwrap_err();
    assert!(why.contains("wavelets"), "{why}");
    // One or two components have nothing to be transformed.
    let mut two = stream(same, &[]);
    (two[5], two[41]) = (44, 2);
    two.drain(48..51);
    let at = two.len() - 3;
    two.remove(at);
    let sot = two
        .windows(2)
        .position(|pair| pair == [0xFF, 0x90])
        .unwrap();
    two[sot + 9] = 16;
    assert!(decode(&two, 1 << 20).is_ok());
}

#[test]
fn small_data_does_not_take_long_or_need_much_memory() {
    let most = 1 << 24;
    let side = 2048;
    let one = [0, 0, 0, 1, 0];
    // All zero: an empty packet. Data that is left over does not matter.
    let image = decode(&bare((side, side), one, &[], &[], &[0]), most).unwrap();
    assert!(image.components[0].samples.iter().all(|&s| s == 128));
    // 262,144 code-blocks that no packet of 65,535 layers includes.
    let layers = [0, 0, 0xFF, 0xFF, 0];
    let data = vec![0x80; 65_535];
    assert!(decode(&bare((side, side), layers, &[], &[], &data), most).is_ok());
    let why = decode(&bare((side, side), layers, &[], &[], &data[1..]), most).unwrap_err();
    assert!(why.contains("missing"), "{why}");
    // As many code-blocks, in a byte.
    let why = decode(&bare((side, side), one, &[], &[], &[0x80]), most).unwrap_err();
    assert!(why.contains("code-blocks"), "{why}");
    // More precincts than bytes, or of a few samples each.
    let tiny = [1, 0, 0, 1, 0];
    let why = decode(&bare((side, side), tiny, &[0x33], &[], &[0; 100]), most).unwrap_err();
    assert!(why.contains("precincts"), "{why}");
    let why = decode(&bare((side, side), tiny, &[0x22], &[], &[0; 9000]), most).unwrap_err();
    assert!(why.contains("precincts"), "{why}");
    let data = vec![0; 2048 * 2048];
    let why = decode(&bare((side, side), tiny, &[0x00], &[], &data), most).unwrap_err();
    assert!(why.contains("precincts"), "{why}");
    assert!(decode(&bare((200, 300), tiny, &[0x00], &[], &data), most).is_ok());
    // Progression order changes that hold the same packets again and again.
    let again = [0, 0, 0, 1, 1, 255, 0].repeat(9000);
    let data = vec![0; 256 * 256];
    let why = decode(&bare((side, side), tiny, &[0x33], &again, &data), most).unwrap_err();
    assert!(why.contains("progression order"), "{why}");
    let few = [0, 0, 0, 1, 1, 255, 0].repeat(30);
    assert!(decode(&bare((side, side), tiny, &[0x33], &few, &data), most).is_ok());
}

/// Writes `EOV_JP2K_COUNT` random streams (.j2k) and what the decoder makes
/// of them (.ours: a line with the number of components and width, height,
/// XRsiz, YRsiz, precision and signedness of each, then little-endian 32-bit
/// samples) to the folder `EOV_JP2K_OUT`, to compare with other decoders.
#[test]
#[ignore = "writes to EOV_JP2K_OUT"]
fn dump_random_streams() {
    let Some(out) = std::env::var_os("EOV_JP2K_OUT").map(std::path::PathBuf::from) else {
        eprintln!("EOV_JP2K_OUT is not set");
        return;
    };
    let count = std::env::var("EOV_JP2K_COUNT")
        .ok()
        .and_then(|count| count.parse().ok())
        .unwrap_or(1000);
    std::fs::create_dir_all(&out).unwrap();
    for seed in 0..count {
        let case = random_case(seed);
        let data = case.encode();
        let image = decode(&data, 1 << 20).unwrap_or_else(|why| panic!("seed {seed}: {why}"));
        let mut text = image.components.len().to_string();
        let mut bytes = Vec::new();
        for c in &image.components {
            let (w, h, x, y) = (c.width, c.height, c.xrsiz, c.yrsiz);
            let signed = u8::from(c.signed);
            text += &format!(" {w} {h} {x} {y} {} {signed}", c.precision);
            bytes.extend(c.samples.iter().flat_map(|s| s.to_le_bytes()));
        }
        text += "\n";
        let name = |extension: &str| out.join(format!("{seed:05}.{extension}"));
        std::fs::write(name("j2k"), &data).unwrap();
        std::fs::write(name("ours"), [text.into_bytes(), bytes].concat()).unwrap();
        std::fs::write(name("txt"), format!("{:#?}", case.options)).unwrap();
    }
}
