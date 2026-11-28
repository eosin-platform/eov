//! What a `.vsi` file says about its images.
//!
//! The root volume holds a property set of the document (tag 2: name,
//! software, creation time) and the image collection (tag 2000), with one
//! volume per image (tag 2001, its extra tag the number of the
//! `stack<N>` folder that holds its pixels). An image volume holds:
//!
//! - 2003: the sizes of its dimensions after width and height;
//! - 2002: its frames; the first frame's property set (2018) gives the
//!   image rectangle (2053: x, y, width, height);
//! - 2005: its properties: pixel size (2019, two doubles, unit in 2020),
//!   position on the stage (2018, two doubles in the same unit, the top
//!   left corner; x grows to the right and y down), acquisition time (2015,
//!   seconds since 1970), name (2030), kind (2074:
//!   0 or 64 an image, 1 the overview, 256 the label, others masks and
//!   focus maps), the devices used (2043, with the objective's
//!   magnification, numerical aperture and name in 120060, 120061 and
//!   120063);
//! - 2007, one per dimension after width and height (extra tag: its
//!   position), with an entry per value (2008): focal planes have a start
//!   and a step (2012, 2013, values with a unit); channels a name (2419 or
//!   2021), a colour table (2004: blue, green, red per entry) and an
//!   emission wavelength (2417).

use super::tags::{self, Field};

/// Stack kinds (tag 2074).
pub(super) mod stack_kind {
    pub const IMAGE: i64 = 0;
    pub const OVERVIEW: i64 = 1;
    pub const SAMPLE_MASK: i64 = 2;
    pub const FOCUS_MAP: i64 = 4;
    pub const Z_STACK: i64 = 64;
    pub const LABEL: i64 = 256;
    pub const FOCUS_POINTS: i64 = 1024;
    pub const SAMPLE_MASK_2: i64 = 8_388_608;
}

/// The meaning of a dimension after width and height.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Meaning {
    /// Focal planes: the position of the first and the distance between
    /// planes, in micrometres, when the file says.
    Z {
        start_um: Option<f64>,
        step_um: Option<f64>,
    },
    /// Fluorescence channels.
    Channel(Vec<ChannelMeta>),
    /// Time points.
    Time,
    Unknown,
}

/// What the file says about a channel.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct ChannelMeta {
    pub name: Option<String>,
    pub color: Option<[u8; 3]>,
    pub emission_nm: Option<f64>,
}

/// The objective an image was acquired with.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Objective {
    pub magnification: Option<f64>,
    pub numerical_aperture: Option<f64>,
    pub name: Option<String>,
}

/// One image (stack) of a `.vsi` file.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Stack {
    /// The number of its `stack<N>` folder.
    pub id: i32,
    pub name: Option<String>,
    pub kind: Option<i64>,
    /// Sizes of the dimensions after width and height.
    pub dims: Vec<u32>,
    /// What each dimension after width and height is, by position.
    pub meanings: Vec<Meaning>,
    /// Width and height of the image, from its first frame.
    pub size: Option<(u64, u64)>,
    /// Micrometres per pixel, across and down.
    pub pixel_size_um: Option<(f64, f64)>,
    /// Where the image's top left corner lies on the stage, in micrometres.
    pub position_um: Option<(f64, f64)>,
    /// Acquisition time, seconds since 1970.
    pub acquired: Option<i64>,
    pub objective: Option<Objective>,
    /// The channel name of a brightfield image (2419).
    pub channel_name: Option<String>,
}

impl Stack {
    /// Whether the stack is a picture of the slide rather than an image of
    /// the specimen.
    pub(super) fn is_associated(&self) -> bool {
        matches!(self.kind, Some(stack_kind::OVERVIEW | stack_kind::LABEL))
    }

    /// Whether the stack is a mask or a focus map rather than an image.
    pub(super) fn is_auxiliary(&self) -> bool {
        matches!(
            self.kind,
            Some(
                stack_kind::SAMPLE_MASK
                    | stack_kind::FOCUS_MAP
                    | stack_kind::FOCUS_POINTS
                    | stack_kind::SAMPLE_MASK_2
            )
        )
    }

    /// The name for messages: its own, or its folder's.
    pub(super) fn label(&self) -> String {
        match &self.name {
            Some(name) => format!("{name:?} (stack{})", self.id),
            None => format!("stack{}", self.id),
        }
    }
}

/// What a `.vsi` file says.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Document {
    pub name: Option<String>,
    pub software: Option<String>,
    /// Creation time, seconds since 1970.
    pub created: Option<i64>,
    /// The images, in file order.
    pub stacks: Vec<Stack>,
}

/// Interprets the tag tree of a `.vsi` file.
pub(super) fn document(root: &[Field]) -> Document {
    let mut document = Document::default();
    if let Some(info) = tags::get(root, 2) {
        document.name = info.child(11).and_then(Field::text);
        let software = info.child(34).and_then(Field::text);
        let version = info.child(35).and_then(Field::text);
        document.software = match (software, version) {
            (Some(software), Some(version)) => Some(format!("{software} {version}")),
            (software, _) => software,
        };
        document.created = info.child(14).and_then(Field::int);
    }
    for collection in tags::all(root, 2000) {
        for image in tags::all(collection.children(), 2001) {
            document.stacks.push(stack(image));
        }
    }
    document
}

fn stack(image: &Field) -> Stack {
    let mut stack = Stack {
        id: image.index.unwrap_or(0),
        ..Stack::default()
    };
    stack.dims = image
        .child(2003)
        .map(|sizes| {
            sizes
                .ints()
                .into_iter()
                .filter_map(|size| u32::try_from(size).ok())
                .collect()
        })
        .unwrap_or_default();
    stack.size = tags::all(image.children(), 2002)
        .find_map(|frame| frame.child(2018)?.child(2053))
        .and_then(|rect| match rect.ints()[..] {
            [_, _, width, height] if width > 0 && height > 0 => Some((width as u64, height as u64)),
            _ => None,
        });
    if let Some(properties) = image.child(2005) {
        stack.name = properties.child(2030).and_then(Field::text);
        stack.kind = properties.child(2074).and_then(Field::int);
        stack.acquired = properties.child(2015).and_then(Field::int);
        stack.channel_name = properties.child(2419).and_then(Field::text);
        // The scale and the position are in the same unit, micrometres if
        // none is given; another unit that cannot be converted leaves them
        // unknown.
        let factor = match properties.child(2020).and_then(Field::text) {
            Some(unit) => micrometres_per_unit(&unit),
            None => Some(1.0),
        };
        let pair = |tag: i32| -> Option<(f64, f64)> {
            let factor = factor?;
            match properties.child(tag)?.doubles()[..] {
                [x, y] if x.is_finite() && y.is_finite() => Some((x * factor, y * factor)),
                _ => None,
            }
        };
        stack.pixel_size_um = pair(2019).filter(|&(x, y)| x > 0.0 && y > 0.0);
        stack.position_um = pair(2018);
        stack.objective = properties.child(2043).and_then(objective);
    }
    let mut dimensions: Vec<&Field> = tags::all(image.children(), 2007).collect();
    dimensions.sort_by_key(|dimension| dimension.index.unwrap_or(0));
    for (position, _) in stack.dims.iter().enumerate() {
        let meaning = dimensions
            .iter()
            .find(|dimension| dimension.index == Some(position as i32))
            .map(|dimension| meaning(dimension))
            .unwrap_or(Meaning::Unknown);
        stack.meanings.push(meaning);
    }
    stack
}

/// The objective among the devices of an image.
fn objective(devices: &Field) -> Option<Objective> {
    let properties = tags::parent_of(devices.children(), 120060)?;
    let objective = Objective {
        magnification: tags::get(properties, 120060)
            .and_then(Field::float)
            .filter(|power| *power > 0.0),
        numerical_aperture: tags::get(properties, 120061)
            .and_then(Field::float)
            .filter(|na| *na > 0.0),
        name: tags::get(properties, 120063).and_then(Field::text),
    };
    Some(objective)
}

fn meaning(dimension: &Field) -> Meaning {
    let entries: Vec<&Field> = tags::all(dimension.children(), 2008).collect();
    let refers = |tags: &[i64]| {
        entries.iter().any(|entry| {
            entry
                .child(2025)
                .and_then(Field::int)
                .is_some_and(|tag| tags.contains(&tag))
        })
    };
    let has = |tag: i32| entries.iter().any(|entry| entry.child(tag).is_some());
    if refers(&[2012, 2013, 2014]) || has(2012) || has(2013) {
        let value = |tag: i32| {
            entries
                .iter()
                .find_map(|entry| entry.child(tag))
                .and_then(|field| value_with_unit(field, micrometres_per_unit))
        };
        return Meaning::Z {
            start_um: value(2012),
            step_um: value(2013),
        };
    }
    if refers(&[2100, 2101, 2102]) || has(2100) || has(2101) {
        return Meaning::Time;
    }
    if has(2419) || has(2021) || has(2004) || has(2417) {
        let mut entries = entries;
        entries.sort_by_key(|entry| entry.index.unwrap_or(0));
        return Meaning::Channel(entries.into_iter().map(channel).collect());
    }
    Meaning::Unknown
}

fn channel(entry: &Field) -> ChannelMeta {
    ChannelMeta {
        name: entry
            .child(2419)
            .and_then(Field::text)
            .or_else(|| entry.child(2021).and_then(Field::text)),
        color: entry
            .child(2004)
            .and_then(|table| table.child(268_435_458))
            .and_then(Field::bytes)
            .and_then(lut_color),
        emission_nm: entry
            .child(2417)
            .and_then(|field| value_with_unit(field, nanometres_per_unit)),
    }
}

/// The colour of the brightest entry of a colour table of blue, green and
/// red bytes, unless it is black.
fn lut_color(table: &[u8]) -> Option<[u8; 3]> {
    let entries = table.as_chunks::<3>().0;
    let &[b, g, r] = entries.last()?;
    (r > 0 || g > 0 || b > 0).then_some([r, g, b])
}

/// A value with a unit (a nested volume: the value in 268435458, its unit
/// in 268435456), converted by `convert` (`None` for units it does not
/// know).
fn value_with_unit(field: &Field, convert: fn(&str) -> Option<f64>) -> Option<f64> {
    let value = field.child(268_435_458)?.float()?;
    let unit = field.child(268_435_456).and_then(Field::text)?;
    let factor = convert(&unit)?;
    let value = value * factor;
    value.is_finite().then_some(value)
}

/// The power of ten of a length unit written as `10^-6m^1`.
fn metre_exponent(unit: &str) -> Option<i32> {
    let rest = unit.trim().strip_prefix("10^")?;
    let (exponent, metres) = rest.split_once('m')?;
    if !matches!(metres, "" | "^1") {
        return None;
    }
    exponent.parse().ok()
}

fn micrometres_per_unit(unit: &str) -> Option<f64> {
    Some(10f64.powi(metre_exponent(unit)? + 6))
}

fn nanometres_per_unit(unit: &str) -> Option<f64> {
    Some(10f64.powi(metre_exponent(unit)? + 9))
}

/// `seconds` since 1970 as `YYYY-MM-DD HH:MM:SS UTC`, for times between
/// 1990 and 2200.
pub(super) fn format_time(seconds: i64) -> Option<String> {
    if !(631_152_000..=7_258_118_400).contains(&seconds) {
        return None;
    }
    let days = seconds.div_euclid(86_400);
    let time = seconds.rem_euclid(86_400);
    // Days since 1970-01-01 to a civil date (proleptic Gregorian).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    Some(format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02} UTC",
        time / 3600,
        time / 60 % 60,
        time % 60
    ))
}

#[cfg(test)]
mod tests {
    use super::super::tags::build::*;
    use super::super::tags::parse;
    use super::*;

    /// A value with a unit, as the file writes it.
    fn with_unit(tag: i32, value: f64, unit: &str) -> Spec {
        set(
            tag,
            vec![text(268_435_456, unit), double(268_435_458, value)],
        )
    }

    fn lut(rgb: [u8; 3]) -> Spec {
        let bytes: Vec<u8> = (0..=255u32)
            .flat_map(|i| {
                let scale = |c: u8| (u32::from(c) * i / 255) as u8;
                [scale(rgb[2]), scale(rgb[1]), scale(rgb[0])]
            })
            .collect();
        set(2004, vec![Spec::Bytes(268_435_458, 270, bytes)])
    }

    #[test]
    fn images_dimensions_and_channels_are_read() {
        let root = volume(&[
            set(
                2,
                vec![
                    text(11, "Doc"),
                    text(34, "VS200 ASW"),
                    text(35, "4.1"),
                    long(14, 1_674_037_758),
                ],
            ),
            Spec::Volume(
                2000,
                0,
                Some(0),
                vec![
                    indexed(
                        2001,
                        1,
                        vec![set(2005, vec![text(2030, "Label"), int(2074, 256)])],
                    ),
                    indexed(
                        2001,
                        10002,
                        vec![
                            u32s(2003, 8195, &[3, 2]),
                            indexed(
                                2002,
                                0,
                                vec![set(2018, vec![u32s(2053, 259, &[0, 0, 900, 500])])],
                            ),
                            set(
                                2005,
                                vec![
                                    doubles(2019, 260, &[0.345, 0.346]),
                                    text(2020, "10^-6m^1"),
                                    long(2015, 1_674_048_224),
                                    text(2030, "20x_DAPI, FITC_Z_01"),
                                    int(2074, 64),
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
                            indexed(
                                2007,
                                0,
                                vec![indexed(
                                    2008,
                                    0,
                                    vec![
                                        int(2025, 2012),
                                        int(2026, 2013),
                                        with_unit(2012, -1.0, "10^-6m^1"),
                                        with_unit(2013, 1.0, "10^-6m^1"),
                                    ],
                                )],
                            ),
                            indexed(
                                2007,
                                1,
                                vec![
                                    indexed(
                                        2008,
                                        1,
                                        vec![
                                            text(2419, "FITC"),
                                            lut([0, 255, 0]),
                                            with_unit(2417, 518.0, "10^-9m^1"),
                                        ],
                                    ),
                                    indexed(
                                        2008,
                                        0,
                                        vec![
                                            text(2021, "DAPI"),
                                            lut([0, 0, 255]),
                                            with_unit(2417, 0.455, "10^-6m^1"),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        ]);
        let fields = parse(&root, 0).unwrap();
        let document = document(&fields);
        assert_eq!(document.name.as_deref(), Some("Doc"));
        assert_eq!(document.software.as_deref(), Some("VS200 ASW 4.1"));
        assert_eq!(document.created, Some(1_674_037_758));
        assert_eq!(document.stacks.len(), 2);
        let label = &document.stacks[0];
        assert!(label.is_associated());
        let image = &document.stacks[1];
        assert_eq!(image.id, 10002);
        assert_eq!(image.kind, Some(stack_kind::Z_STACK));
        assert!(!image.is_associated() && !image.is_auxiliary());
        assert_eq!(image.dims, vec![3, 2]);
        assert_eq!(image.size, Some((900, 500)));
        assert_eq!(image.pixel_size_um, Some((0.345, 0.346)));
        assert_eq!(image.acquired, Some(1_674_048_224));
        let objective = image.objective.as_ref().unwrap();
        assert_eq!(objective.magnification, Some(20.0));
        assert_eq!(objective.numerical_aperture, Some(0.8));
        assert_eq!(objective.name.as_deref(), Some("UPLXAPO"));
        assert_eq!(
            image.meanings[0],
            Meaning::Z {
                start_um: Some(-1.0),
                step_um: Some(1.0)
            }
        );
        let Meaning::Channel(channels) = &image.meanings[1] else {
            panic!("{:?}", image.meanings[1]);
        };
        // Sorted by their index; units converted.
        assert_eq!(channels[0].name.as_deref(), Some("DAPI"));
        assert_eq!(channels[0].color, Some([0, 0, 255]));
        assert!((channels[0].emission_nm.unwrap() - 455.0).abs() < 1e-9);
        assert_eq!(channels[1].name.as_deref(), Some("FITC"));
        assert_eq!(channels[1].color, Some([0, 255, 0]));
        assert_eq!(channels[1].emission_nm, Some(518.0));
    }

    #[test]
    fn units_and_times_convert() {
        assert_eq!(metre_exponent("10^-6m^1"), Some(-6));
        assert_eq!(metre_exponent("10^-9m"), Some(-9));
        assert_eq!(metre_exponent("10^0x^1"), None);
        assert_eq!(metre_exponent("m"), None);
        assert_eq!(micrometres_per_unit("10^-3m^1"), Some(1000.0));
        assert_eq!(
            format_time(1_674_040_300).as_deref(),
            Some("2023-01-18 11:11:40 UTC")
        );
        assert_eq!(
            format_time(951_782_400).as_deref(),
            Some("2000-02-29 00:00:00 UTC")
        );
        assert_eq!(format_time(0), None);
        assert_eq!(format_time(i64::MAX), None);
        assert_eq!(lut_color(&[0, 0, 0, 0, 0, 0]), None);
        assert_eq!(lut_color(&[0, 0, 0, 255, 128, 0]), Some([0, 128, 255]));
    }
}
