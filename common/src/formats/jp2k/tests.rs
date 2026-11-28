//! Tests of the decoder: streams of the test encoder ([`super::encode`])
//! with random options, and streams of another encoder.

use super::codestream::{Progression, Volume};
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
            components: (0, 255),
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
