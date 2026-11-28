//! Where the samples of an image lie in its memory block, checked.
//!
//! LIF addresses samples with byte increments, little-endian: the sample of
//! channel `c` at (`x`, `y`, `z`, `t`) of tile `m` starts at
//!
//! ```text
//! c.BytesInc + x·X.BytesInc + y·Y.BytesInc + z·Z.BytesInc + t·T.BytesInc + m·M.BytesInc
//! ```
//!
//! [`build`] turns an image's description into a [`Layout`]: the sample
//! type, the channels (emission or excitation λ series become channels of
//! their own), the focal planes and time points, and where each mosaic tile
//! lies on the assembled canvas. Every count and increment is checked so
//! that the last sample of the image ends inside the block
//! ([`Layout::bytes_needed`]); after that, every read of a sample is in
//! bounds.

use super::xml::{Channel, Dimension, ImageElement, TileScan};
use crate::channels::SampleType;
use crate::formats::raster::{MAX_CHANNELS, MAX_PLANES, MAX_SIDE};
use crate::ome_tiff::xml::Length;

/// Largest distance between neighbouring pixels of a row accepted, in
/// bytes (X is the fastest dimension of every LIF file: one pixel's
/// samples, at most a few channels interleaved).
pub(super) const MAX_X_STRIDE: u64 = 64;

/// Most mosaic tiles an image may have (a whole slide at high
/// magnification is a few thousand).
pub(super) const MAX_MOSAIC_TILES: u64 = 1 << 16;

/// What the layouts of all images of a file may use together, so that a
/// description that lists many large images cannot use unbounded memory.
pub(super) struct Budget {
    /// Mosaic tiles.
    tiles: u64,
    /// Channels.
    channels: u64,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            tiles: 1 << 20,
            channels: 1 << 16,
        }
    }
}

impl Budget {
    /// Takes `amount` tiles or channels from the budget, unless there are
    /// not enough left.
    fn take(remaining: &mut u64, amount: u64, what: &str) -> Result<(), Problem> {
        match remaining.checked_sub(amount) {
            Some(left) => {
                *remaining = left;
                Ok(())
            }
            None => unsupported(format!(
                "the images of the file have too many {what} altogether"
            )),
        }
    }
}

/// Why an image cannot be shown.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Problem {
    /// It uses something eov does not read.
    Unsupported(String),
    /// Its description is damaged or contradicts itself.
    Invalid(String),
}

impl Problem {
    pub(super) fn message(&self) -> &str {
        match self {
            Self::Unsupported(message) | Self::Invalid(message) => message,
        }
    }
}

fn unsupported<T>(message: impl Into<String>) -> Result<T, Problem> {
    Err(Problem::Unsupported(message.into()))
}

fn invalid<T>(message: impl Into<String>) -> Result<T, Problem> {
    Err(Problem::Invalid(message.into()))
}

/// Elements of a dimension and the bytes between neighbouring elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Axis {
    pub count: u32,
    pub inc: u64,
}

impl Axis {
    const ONE: Self = Self { count: 1, inc: 0 };
}

/// A mosaic tile on the canvas: its top-left pixel and the offset of its
/// samples in the memory block (`m · M.BytesInc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Placement {
    pub x: u64,
    pub y: u64,
    pub offset: u64,
}

/// How the tiles of a mosaic were placed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MosaicLayout {
    /// One field, no mosaic.
    Single,
    /// At their stage positions (`TileScanInfo` `PosX`, `PosY`).
    StagePositions,
    /// On the scan grid (`FieldX`, `FieldY`), edge to edge: the file gives
    /// no usable stage positions.
    FieldGrid,
    /// In a row, edge to edge: the file says nothing about the tiles.
    Row,
}

impl MosaicLayout {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Single => "single field",
            Self::StagePositions => "stage positions",
            Self::FieldGrid => "scan grid",
            Self::Row => "row (no tile positions)",
        }
    }
}

/// A channel as eov shows it.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ChannelLayout {
    /// Offset of the channel's first sample in the memory block.
    pub base: u64,
    pub name: String,
    pub color: Option<[u8; 3]>,
    pub lut: Option<String>,
    pub dye: Option<String>,
    pub detector: Option<String>,
    pub emission_nm: Option<f64>,
    pub excitation_nm: Option<f64>,
    /// `Resolution`: bits used.
    pub bits: u32,
}

/// An image's samples, checked against its description.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Layout {
    /// Pixels of one field (a mosaic tile, or the whole image).
    pub field_width: u64,
    pub field_height: u64,
    pub x_inc: u64,
    pub y_inc: u64,
    pub z: Axis,
    pub t: Axis,
    /// The fields, in the order of the file (later ones cover earlier
    /// ones where they overlap).
    pub placements: Vec<Placement>,
    pub mosaic: MosaicLayout,
    /// The assembled canvas.
    pub width: u64,
    pub height: u64,
    pub channels: Vec<ChannelLayout>,
    pub sample_type: SampleType,
    pub sample_bytes: usize,
    pub significant_bits: Option<u32>,
    /// The channels that are red, green and blue of an 8-bit colour image.
    pub rgb: Option<[usize; 3]>,
    /// Bytes of the memory block the samples need.
    pub bytes_needed: u64,
    /// Micrometres per pixel.
    pub mpp_x: Option<f64>,
    pub mpp_y: Option<f64>,
    /// Micrometres between focal planes.
    pub z_step_um: Option<f64>,
    /// Seconds between time points.
    pub time_interval_s: Option<f64>,
}

impl Layout {
    /// Offset in the memory block of the sample at (`x`, `y`) of field
    /// `placement` in `plane`, for a channel whose first sample is at
    /// `base`. In bounds for every pixel of a field and every plane, by
    /// the checks of [`build`].
    pub(super) fn offset(
        &self,
        base: u64,
        z: u32,
        t: u32,
        placement: &Placement,
        x: u64,
        y: u64,
    ) -> u64 {
        base + u64::from(z) * self.z.inc
            + u64::from(t) * self.t.inc
            + placement.offset
            + y * self.y_inc
            + x * self.x_inc
    }
}

/// Bits of a sample and the storage eov reads them from.
fn sample_type_of(channel: &Channel) -> Result<(SampleType, usize), Problem> {
    let Some(bits) = channel.resolution else {
        return invalid("a channel has no valid Resolution");
    };
    match (channel.data_type.unwrap_or(0), bits) {
        (0, 1..=8) => Ok((SampleType::U8, 1)),
        (0, 9..=16) => Ok((SampleType::U16, 2)),
        (0, 17..=32) => Ok((SampleType::U32, 4)),
        (1, 32) => Ok((SampleType::F32, 4)),
        (1, 64) => Ok((SampleType::F64, 8)),
        (0, _) => unsupported(format!("{bits}-bit integer samples")),
        (1, _) => unsupported(format!("{bits}-bit floating-point samples")),
        (other, _) => unsupported(format!("samples of data type {other}")),
    }
}

/// The display colour of a Leica LUT, for the LUTs that are one colour.
pub(super) fn lut_color(name: &str) -> Option<[u8; 3]> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "red" => [255, 0, 0],
        "green" => [0, 255, 0],
        "blue" => [0, 0, 255],
        "cyan" => [0, 255, 255],
        "magenta" => [255, 0, 255],
        "yellow" => [255, 255, 0],
        "orange" => [255, 128, 0],
        "gray" | "grey" | "white" => [255, 255, 255],
        _ => return None,
    })
}

/// Which primary a channel is: by `ChannelTag` (1 red, 2 green, 3 blue),
/// else by its LUT.
fn primary(channel: &Channel, by_lut: bool) -> Option<usize> {
    match channel.channel_tag {
        Some(tag @ 1..=3) => Some(tag as usize - 1),
        _ if by_lut => match channel.lut_name.as_deref().map(str::to_ascii_lowercase) {
            Some(lut) if lut == "red" => Some(0),
            Some(lut) if lut == "green" => Some(1),
            Some(lut) if lut == "blue" => Some(2),
            _ => None,
        },
        _ => None,
    }
}

/// A dye name without the database it comes from (`Leica/ALEXA 488` →
/// `ALEXA 488`).
fn dye_name(dye: &str) -> String {
    match dye.split_once('/') {
        Some((database, name)) if !database.contains(' ') && !name.trim().is_empty() => {
            name.trim().to_string()
        }
        _ => dye.trim().to_string(),
    }
}

/// A length of `unit` in micrometres (positive), if the unit is a length.
fn micrometres(value: f64, unit: &str) -> Option<f64> {
    Length {
        value: value.abs(),
        unit: unit.to_string(),
    }
    .micrometres()
}

/// The distance between neighbouring elements of a dimension in
/// micrometres. Leica's `Length` spans the centres of the first and last
/// element, so it covers `NumberOfElements - 1` steps.
fn step_um(dimension: &Dimension, count: u64) -> Option<f64> {
    if count < 2 {
        return None;
    }
    micrometres(dimension.length?, &dimension.unit).map(|um| um / (count - 1) as f64)
}

/// The dimensions of an image that eov uses.
struct Dimensions<'a> {
    x: &'a Dimension,
    y: &'a Dimension,
    z: Option<&'a Dimension>,
    t: Option<&'a Dimension>,
    mosaic: Option<&'a Dimension>,
    /// Emission or excitation λ series, shown as channels.
    lambdas: Vec<&'a Dimension>,
}

fn elements(dimension: &Dimension) -> Result<u64, Problem> {
    match dimension.elements {
        Some(count) if count > 0 => Ok(count),
        _ => invalid(format!(
            "dimension {} has no valid NumberOfElements",
            dimension.id.unwrap_or_default()
        )),
    }
}

fn dimensions(image: &ImageElement) -> Result<Dimensions<'_>, Problem> {
    let mut slots: [Option<&Dimension>; 5] = [None; 5];
    let mut lambdas = Vec::new();
    for dimension in &image.dimensions {
        let Some(id) = dimension.id else {
            return invalid("a dimension has no valid DimID");
        };
        let count = elements(dimension)?;
        if dimension.bytes_inc.is_none() {
            return invalid(format!("dimension {id} has no valid BytesInc"));
        }
        if dimension.bit_inc.unwrap_or(0) != 0 {
            return unsupported("bit-packed samples (BitInc)");
        }
        let slot = match id {
            1 => 0,
            2 => 1,
            3 => 2,
            4 => 3,
            10 => 4,
            5 | 9 => {
                if count > 1 {
                    lambdas.push(dimension);
                }
                continue;
            }
            _ if count == 1 => continue,
            _ => return unsupported(format!("dimension {id} ({count} elements)")),
        };
        if slots[slot].replace(dimension).is_some() {
            return invalid(format!("dimension {id} is described twice"));
        }
    }
    let [x, y, z, t, mosaic] = slots;
    let Some(x) = x else {
        return unsupported("images without an X dimension");
    };
    let Some(y) = y else {
        return unsupported("line scans (images without a Y dimension)");
    };
    Ok(Dimensions {
        x,
        y,
        z,
        t,
        mosaic,
        lambdas,
    })
}

fn axis(dimension: Option<&Dimension>, what: &str) -> Result<Axis, Problem> {
    let Some(dimension) = dimension else {
        return Ok(Axis::ONE);
    };
    let count = elements(dimension)?;
    let Ok(count) = u32::try_from(count) else {
        return invalid(format!("the image has {count} {what}"));
    };
    Ok(Axis {
        count,
        inc: dimension.bytes_inc.unwrap_or(0),
    })
}

/// Checked `a + b · c`.
fn mul_add(a: u64, b: u64, c: u64) -> Option<u64> {
    b.checked_mul(c)?.checked_add(a)
}

/// Places the fields of a mosaic of `count` tiles: at their stage
/// positions when the file gives them all and the pixel size is known,
/// else on the scan grid, else in a row. Returns the top-left corners.
fn place_tiles(
    tile_scan: Option<&TileScan>,
    count: u64,
    field: (u64, u64),
    pixel_m: (Option<f64>, Option<f64>),
) -> Result<(Vec<(u64, u64)>, MosaicLayout), Problem> {
    if count == 1 {
        return Ok((vec![(0, 0)], MosaicLayout::Single));
    }
    let tiles = tile_scan
        .map(|scan| &scan.tiles[..])
        .filter(|tiles| tiles.len() as u64 >= count)
        .map(|tiles| &tiles[..count as usize]);
    let fits = |corners: &[(u64, u64)]| {
        corners
            .iter()
            .all(|&(x, y)| x + field.0 <= MAX_SIDE && y + field.1 <= MAX_SIDE)
    };
    if let (Some(tiles), Some(scan), (Some(px), Some(py))) = (tiles, tile_scan, pixel_m)
        && let Some(stage) = tiles
            .iter()
            .map(|tile| Some((tile.pos_x?, tile.pos_y?)))
            .collect::<Option<Vec<(f64, f64)>>>()
    {
        // Stage axes to image axes.
        let stage: Vec<(f64, f64)> = stage
            .into_iter()
            .map(|(x, y)| if scan.swap_xy { (y, x) } else { (x, y) })
            .collect();
        let (min_x, max_x) = stage
            .iter()
            .fold((f64::MAX, f64::MIN), |(lo, hi), &(x, _)| {
                (lo.min(x), hi.max(x))
            });
        let (min_y, max_y) = stage
            .iter()
            .fold((f64::MAX, f64::MIN), |(lo, hi), &(_, y)| {
                (lo.min(y), hi.max(y))
            });
        if max_x > min_x || max_y > min_y {
            let to_pixels = |value: f64| -> Option<u64> {
                let pixels = value.round();
                (pixels.is_finite() && (0.0..=MAX_SIDE as f64).contains(&pixels))
                    .then_some(pixels as u64)
            };
            let corners: Option<Vec<(u64, u64)>> = stage
                .iter()
                .map(|&(x, y)| {
                    let dx = if scan.flip_x { max_x - x } else { x - min_x };
                    let dy = if scan.flip_y { max_y - y } else { y - min_y };
                    Some((to_pixels(dx / px)?, to_pixels(dy / py)?))
                })
                .collect();
            return match corners {
                Some(corners) if fits(&corners) => Ok((corners, MosaicLayout::StagePositions)),
                _ => unsupported(format!(
                    "a tile scan whose tiles spread over more than {MAX_SIDE} pixels"
                )),
            };
        }
    }
    if let Some(tiles) = tiles
        && let Some(fields) = tiles
            .iter()
            .map(|tile| Some((tile.field_x?, tile.field_y?)))
            .collect::<Option<Vec<(i64, i64)>>>()
        && fields.iter().any(|field| *field != fields[0])
    {
        let min_x = fields.iter().map(|f| f.0).min().unwrap_or(0);
        let min_y = fields.iter().map(|f| f.1).min().unwrap_or(0);
        let corners: Option<Vec<(u64, u64)>> = fields
            .iter()
            .map(|&(fx, fy)| {
                let column = u64::try_from(fx.checked_sub(min_x)?).ok()?;
                let row = u64::try_from(fy.checked_sub(min_y)?).ok()?;
                Some((column.checked_mul(field.0)?, row.checked_mul(field.1)?))
            })
            .collect();
        return match corners {
            Some(corners) if fits(&corners) => Ok((corners, MosaicLayout::FieldGrid)),
            _ => unsupported(format!(
                "a tile scan whose grid spreads over more than {MAX_SIDE} pixels"
            )),
        };
    }
    let corners: Vec<(u64, u64)> = (0..count).map(|m| (m * field.0, 0)).collect();
    if !fits(&corners) {
        return unsupported(format!(
            "a tile scan of {count} tiles without positions (more than {MAX_SIDE} pixels in a row)"
        ));
    }
    Ok((corners, MosaicLayout::Row))
}

/// Checks the description of an image and lays out its samples. `budget`
/// is what the layouts of the file's images may still use.
pub(super) fn build(image: &ImageElement, budget: &mut Budget) -> Result<Layout, Problem> {
    let dims = dimensions(image)?;
    let field_width = elements(dims.x)?;
    let field_height = elements(dims.y)?;
    if field_width > MAX_SIDE || field_height > MAX_SIDE {
        return unsupported(format!("images of {field_width} × {field_height} pixels"));
    }
    let x_inc = dims.x.bytes_inc.unwrap_or(0);
    let y_inc = dims.y.bytes_inc.unwrap_or(0);
    let z = axis(dims.z, "focal planes")?;
    let t = axis(dims.t, "time points")?;
    if u64::from(z.count) * u64::from(t.count) > MAX_PLANES {
        return unsupported(format!(
            "{} focal planes × {} time points",
            z.count, t.count
        ));
    }
    let tile_count = match dims.mosaic {
        Some(mosaic) => elements(mosaic)?,
        None => 1,
    };
    if tile_count > MAX_MOSAIC_TILES {
        return unsupported(format!("tile scans of {tile_count} tiles"));
    }
    Budget::take(&mut budget.tiles, tile_count, "tiles")?;
    let tile_inc = dims.mosaic.and_then(|m| m.bytes_inc).unwrap_or(0);

    // Channels: one sample type for all.
    if image.channels.is_empty() {
        return invalid("the image has no channels");
    }
    let mut sample: Option<(SampleType, usize)> = None;
    let mut max_bits = 0;
    for channel in &image.channels {
        if channel.bit_inc.unwrap_or(0) != 0 {
            return unsupported("bit-packed samples (BitInc)");
        }
        if channel.bytes_inc.is_none() {
            return invalid("a channel has no valid BytesInc");
        }
        let this = sample_type_of(channel)?;
        match sample {
            Some(first) if first != this => {
                return unsupported("images whose channels have different sample types");
            }
            _ => sample = Some(this),
        }
        max_bits = max_bits.max(channel.resolution.unwrap_or(0));
    }
    let Some((sample_type, sample_bytes)) = sample else {
        return invalid("the image has no channels");
    };
    let significant_bits =
        (max_bits < sample_bytes as u32 * 8 && !sample_type.is_float()).then_some(max_bits);
    if x_inc < sample_bytes as u64 || x_inc > MAX_X_STRIDE {
        return unsupported(format!(
            "samples {x_inc} bytes apart along X (X is not the fastest dimension)"
        ));
    }

    // λ series become channels: every channel at every wavelength.
    let mut lambda_count = 1u64;
    for lambda in &dims.lambdas {
        lambda_count = lambda_count.saturating_mul(elements(lambda)?);
    }
    let channel_count = (image.channels.len() as u64).saturating_mul(lambda_count);
    if channel_count > MAX_CHANNELS as u64 {
        return unsupported(format!("{channel_count} channels"));
    }
    Budget::take(&mut budget.channels, channel_count, "channels")?;
    let mut channels = Vec::with_capacity(channel_count as usize);
    for combination in 0..lambda_count {
        // The index along each λ dimension, the first fastest.
        let mut rest = combination;
        let mut extra = 0u64;
        let mut emission_nm = None;
        let mut excitation_nm = None;
        let mut suffix = String::new();
        for lambda in &dims.lambdas {
            let count = elements(lambda)?;
            let index = rest % count;
            rest /= count;
            let Some(offset) = mul_add(extra, index, lambda.bytes_inc.unwrap_or(0)) else {
                return invalid("the λ series lies beyond any memory block");
            };
            extra = offset;
            let nm = match (lambda.origin, lambda.length) {
                (Some(origin), Some(length)) => {
                    let value = origin + length * index as f64 / (count - 1) as f64;
                    micrometres(value, &lambda.unit).map(|um| um * 1e3)
                }
                _ => None,
            };
            let excitation = lambda.id == Some(9);
            match (nm, excitation) {
                (Some(nm), false) => emission_nm = Some(nm),
                (Some(nm), true) => excitation_nm = Some(nm),
                _ => {}
            }
            let symbol = if excitation { "λex" } else { "λ" };
            match nm {
                Some(nm) => suffix.push_str(&format!(" {symbol} {nm:.0} nm")),
                None => suffix.push_str(&format!(" {symbol}{}", index + 1)),
            }
        }
        for (index, channel) in image.channels.iter().enumerate() {
            let Some(base) = channel.bytes_inc.and_then(|inc| inc.checked_add(extra)) else {
                return invalid("a channel lies beyond any memory block");
            };
            let dye = channel.dye.as_deref().map(dye_name);
            let tag_name = match channel.channel_tag {
                Some(1) => Some("Red"),
                Some(2) => Some("Green"),
                Some(3) => Some("Blue"),
                _ => None,
            };
            let name = dye
                .clone()
                .or(tag_name.map(str::to_string))
                .unwrap_or_else(|| format!("Channel {}", index + 1));
            channels.push(ChannelLayout {
                base,
                name: format!("{name}{suffix}"),
                color: channel.lut_name.as_deref().and_then(lut_color),
                lut: channel.lut_name.clone(),
                dye,
                detector: channel.detector.clone(),
                emission_nm,
                excitation_nm,
                bits: channel.resolution.unwrap_or(0),
            });
        }
    }

    // The last byte of the last sample, from the largest offset along
    // every dimension.
    let max_base = channels.iter().map(|c| c.base).max().unwrap_or(0);
    let bytes_needed = [
        (field_width - 1, x_inc),
        (field_height - 1, y_inc),
        (u64::from(z.count) - 1, z.inc),
        (u64::from(t.count) - 1, t.inc),
        (tile_count - 1, tile_inc),
    ]
    .iter()
    .try_fold(max_base, |sum, &(count, inc)| mul_add(sum, count, inc))
    .and_then(|sum| sum.checked_add(sample_bytes as u64));
    let Some(bytes_needed) = bytes_needed else {
        return invalid("the samples lie beyond any memory block");
    };

    let mpp_x = step_um(dims.x, field_width);
    let mpp_y = step_um(dims.y, field_height);
    let (corners, mosaic) = place_tiles(
        image.tile_scan.as_ref(),
        tile_count,
        (field_width, field_height),
        (mpp_x.map(|um| um * 1e-6), mpp_y.map(|um| um * 1e-6)),
    )?;
    let mut placements = Vec::with_capacity(corners.len());
    let (mut width, mut height) = (0, 0);
    for (m, (x, y)) in corners.into_iter().enumerate() {
        width = width.max(x + field_width);
        height = height.max(y + field_height);
        placements.push(Placement {
            x,
            y,
            // In bounds: `bytes_needed` covers the last tile.
            offset: m as u64 * tile_inc,
        });
    }

    // An 8-bit colour camera image: red, green and blue by their tags, or
    // by their LUTs when they are interleaved in each pixel (fluorescence
    // channels lie in planes of their own, whatever their LUTs).
    let rgb = if image.channels.len() == 3 && lambda_count == 1 && sample_type == SampleType::U8 {
        let min_base = channels.iter().map(|c| c.base).min().unwrap_or(0);
        let interleaved = max_base - min_base < x_inc;
        let mut order = [usize::MAX; 3];
        for (index, channel) in image.channels.iter().enumerate() {
            if let Some(slot) = primary(channel, interleaved)
                && order[slot] == usize::MAX
            {
                order[slot] = index;
            }
        }
        (!order.contains(&usize::MAX)).then_some(order)
    } else {
        None
    };

    Ok(Layout {
        field_width,
        field_height,
        x_inc,
        y_inc,
        z,
        t,
        placements,
        mosaic,
        width,
        height,
        channels,
        sample_type,
        sample_bytes,
        significant_bits,
        rgb,
        bytes_needed,
        mpp_x,
        mpp_y,
        z_step_um: dims
            .z
            .and_then(|dimension| step_um(dimension, u64::from(z.count))),
        time_interval_s: dims.t.and_then(|t| {
            let count = t.elements.unwrap_or(1);
            let length = t.length?;
            (count > 1 && t.unit.trim() == "s" && length.is_finite() && length > 0.0)
                .then(|| length / (count - 1) as f64)
        }),
    })
}
