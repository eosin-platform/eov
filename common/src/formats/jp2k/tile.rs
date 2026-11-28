//! Decoding a tile: its geometry (T.800 Annex B), its packets, and from the
//! code-blocks back to samples (Annexes E, F and G).

use super::block::{Band, BlockDecoder, SIGN, Shape};
use super::codestream::{Codestream, CodingStyle, Params, Quantisation, TilePart};
use super::packet::{
    Axis, Grid, Limits, PacketId, PacketReader, Pieces, PrecinctBand, Stop, in_order,
};
use super::wavelet::{self, Level};
use super::{Component, Result};
use std::borrow::Cow;

/// A rectangle of samples: x0 and y0 are inside, x1 and y1 are not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Rect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl Rect {
    /// The part of the image in tile `index`, on the reference grid.
    pub fn of_tile(stream: &Codestream, index: u32) -> Self {
        let (x0, y0, x1, y1) = stream.size.tile_bounds(index);
        Self { x0, y0, x1, y1 }
    }

    pub fn width(&self) -> usize {
        self.x1.saturating_sub(self.x0) as usize
    }

    pub fn height(&self) -> usize {
        self.y1.saturating_sub(self.y0) as usize
    }

    fn is_empty(&self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }

    /// The part of cells `column` and `row` of a grid of cells of 2^`size`
    /// samples that lies in the rectangle.
    fn cell(&self, (column, row): (u32, u32), (width, height): (u8, u8)) -> Self {
        let span = |index: u32, size: u8, lo: u32, hi: u32| {
            let start = u64::from(index) << size;
            let end = (u64::from(index) + 1) << size;
            let clamp = |at: u64| at.clamp(lo.into(), lo.max(hi).into()) as u32;
            (clamp(start), clamp(end))
        };
        let (x0, x1) = span(column, width, self.x0, self.x1);
        let (y0, y1) = span(row, height, self.y0, self.y1);
        Self { x0, y0, x1, y1 }
    }
}

/// `value` / 2^`shift`, rounded up.
pub(super) fn ceil_shift(value: u32, shift: u8) -> u32 {
    ((u64::from(value) + (1u64 << shift) - 1) >> shift) as u32
}

/// Where a coordinate of a tile-component lies in a sub-band of
/// decomposition level `level` (T.800 equation B-15).
fn band_coordinate(value: u32, level: u8, high: bool) -> u32 {
    let offset = if high { 1i64 << (level - 1) } else { 0 };
    let rounding = (1i64 << level) - 1;
    ((i64::from(value) - offset + rounding) >> level) as u32
}

/// A sub-band of a resolution.
#[derive(Debug, Clone)]
pub(super) struct SubBand {
    pub band: Band,
    rect: Rect,
    /// Bit-planes its code-blocks may have.
    pub planes: u32,
    /// The quantisation step size.
    pub step: f32,
    /// Where its coefficients lie in the component's plane.
    column: usize,
    row: usize,
}

/// Where a code-block lies in the plane of its component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Place {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

/// What has been read of a precinct.
#[derive(Debug, Clone, Default)]
struct Precinct {
    /// Layers read.
    layers: u16,
    /// Its code-blocks, when a packet with data has been read.
    bands: Option<Box<[PrecinctBand]>>,
}

/// A resolution of a tile-component.
#[derive(Debug, Clone)]
pub(super) struct Resolution {
    rect: Rect,
    /// log2 of the width and height of precincts, in samples of the
    /// resolution and of its sub-bands.
    precinct_size: (u8, u8),
    band_precinct_size: (u8, u8),
    /// log2 of the width and height of code-blocks.
    block_size: (u8, u8),
    pub block_style: u8,
    precincts_wide: u32,
    pub bands: Vec<SubBand>,
    precincts: Vec<Precinct>,
}

impl Resolution {
    /// The grid column and row of a precinct.
    fn precinct_cell(&self, precinct: usize) -> (u32, u32) {
        let wide = self.precincts_wide.max(1) as usize;
        (
            (self.rect.x0 >> self.precinct_size.0) + (precinct % wide) as u32,
            (self.rect.y0 >> self.precinct_size.1) + (precinct / wide) as u32,
        )
    }

    /// The part of a sub-band in a precinct, and the code-block grid cells
    /// it lies in: the first column and row, columns and rows.
    fn precinct_band(&self, band: &SubBand, precinct: usize) -> (Rect, [u32; 4]) {
        let cell = self.precinct_cell(precinct);
        let rect = band.rect.cell(cell, self.band_precinct_size);
        if rect.is_empty() {
            return (rect, [0; 4]);
        }
        let (width, height) = self.block_size;
        let (column, row) = (rect.x0 >> width, rect.y0 >> height);
        let columns = ceil_shift(rect.x1, width) - column;
        let rows = ceil_shift(rect.y1, height) - row;
        (rect, [column, row, columns, rows])
    }

    /// Makes room for the code-blocks of a precinct, unless they are more
    /// than `left`, which they are taken from.
    pub fn make_precinct(&mut self, precinct: usize, left: &mut u64) -> Result<()> {
        let wanted = self.precincts.get(precinct);
        if wanted.is_none_or(|precinct| precinct.bands.is_some()) {
            return Ok(());
        }
        let mut bands = Vec::with_capacity(self.bands.len());
        for band in &self.bands {
            let (_, [_, _, columns, rows]) = self.precinct_band(band, precinct);
            let blocks = u64::from(columns) * u64::from(rows);
            *left = left
                .checked_sub(blocks)
                .ok_or_else(|| "more code-blocks than the data can hold".to_string())?;
            bands.push(PrecinctBand::new(columns as usize, rows as usize));
        }
        if let Some(slot) = self.precincts.get_mut(precinct) {
            slot.bands = Some(bands.into());
        }
        Ok(())
    }

    /// Where code-block `number` of a precinct lies, `cells` being the cells
    /// of the code-block grid that `rect`, the part of `band` in the
    /// precinct, lies in: its size, and its first sample in the component's
    /// plane.
    fn block(&self, band: &SubBand, rect: &Rect, cells: [u32; 4], number: usize) -> Place {
        let [column, row, columns, _] = cells;
        let columns = columns.max(1) as usize;
        let cell = (
            column + (number % columns) as u32,
            row + (number / columns) as u32,
        );
        let rect = rect.cell(cell, self.block_size);
        Place {
            x: band.column + (rect.x0 - band.rect.x0) as usize,
            y: band.row + (rect.y0 - band.rect.y0) as usize,
            width: rect.width(),
            height: rect.height(),
        }
    }

    /// Precincts.
    #[cfg(test)]
    pub fn precinct_count(&self) -> usize {
        self.precincts.len()
    }

    /// Where the code-blocks of a precinct in a sub-band lie, and how many
    /// are in a row.
    #[cfg(test)]
    pub fn block_places(&self, band: usize, precinct: usize) -> (usize, Vec<Place>) {
        let band = &self.bands[band];
        let (rect, cells) = self.precinct_band(band, precinct);
        let [_, _, columns, rows] = cells;
        let places = (0..(columns * rows) as usize)
            .map(|number| self.block(band, &rect, cells, number))
            .collect();
        (columns as usize, places)
    }

    /// The code-blocks of a precinct, by sub-band.
    pub fn precinct_bands(&mut self, precinct: usize) -> &mut [PrecinctBand] {
        match self.precincts.get_mut(precinct) {
            Some(Precinct {
                bands: Some(bands), ..
            }) => bands,
            _ => &mut [],
        }
    }
}

/// A component of a tile.
#[derive(Debug, Clone)]
pub(super) struct TileComponent {
    reversible: bool,
    roi_shift: u8,
    pub resolutions: Vec<Resolution>,
}

impl TileComponent {
    /// The component's samples in the tile.
    #[cfg(test)]
    pub fn bounds(&self) -> Rect {
        self.resolutions[self.resolutions.len() - 1].rect
    }

    /// The component with index `index` of the tile that covers `tile` on
    /// the reference grid.
    fn new(stream: &Codestream, params: &Params, index: usize, tile: Rect) -> Result<Self> {
        let size = &stream.size.components[index];
        let component = &params.components[index];
        let coding = component
            .coding
            .as_ref()
            .ok_or_else(|| format!("component {index} has no coding style"))?;
        let quantisation = component
            .quantisation
            .as_ref()
            .ok_or_else(|| format!("component {index} has no quantisation"))?;
        if coding.reversible && !quantisation.exponents_only {
            return Err("quantised coefficients of the reversible wavelet".to_string());
        }
        let bounds = Rect {
            x0: tile.x0.div_ceil(size.dx.into()),
            y0: tile.y0.div_ceil(size.dy.into()),
            x1: tile.x1.div_ceil(size.dx.into()),
            y1: tile.y1.div_ceil(size.dy.into()),
        };
        let resolutions = (0..=coding.levels)
            .map(|resolution| {
                Self::resolution(
                    coding,
                    quantisation,
                    resolution,
                    bounds,
                    size.precision,
                    component.roi_shift,
                )
            })
            .collect::<Result<Vec<Resolution>>>()?;
        Ok(Self {
            reversible: coding.reversible,
            roi_shift: component.roi_shift,
            resolutions,
        })
    }

    fn resolution(
        coding: &CodingStyle,
        quantisation: &Quantisation,
        resolution: u8,
        bounds: Rect,
        precision: u8,
        roi_shift: u8,
    ) -> Result<Resolution> {
        let at = |resolution: u8| {
            let down = coding.levels - resolution;
            Rect {
                x0: ceil_shift(bounds.x0, down),
                y0: ceil_shift(bounds.y0, down),
                x1: ceil_shift(bounds.x1, down),
                y1: ceil_shift(bounds.y1, down),
            }
        };
        let rect = at(resolution);
        let precinct_size = coding.precinct(resolution);
        let (kinds, level, low): (&[Band], u8, Rect) = match resolution.checked_sub(1) {
            None => (&[Band::Ll], coding.levels, rect),
            Some(below) => (
                &[Band::Hl, Band::Lh, Band::Hh],
                coding.levels - below,
                at(below),
            ),
        };
        let band_precinct_size = match resolution {
            0 => precinct_size,
            _ => (
                precinct_size.0.saturating_sub(1),
                precinct_size.1.saturating_sub(1),
            ),
        };
        let mut bands = Vec::with_capacity(kinds.len());
        for (position, &band) in kinds.iter().enumerate() {
            let high_x = matches!(band, Band::Hl | Band::Hh);
            let high_y = matches!(band, Band::Lh | Band::Hh);
            let Some((exponent, mantissa)) = quantisation.step(resolution, position) else {
                return Err(format!("no quantisation step for resolution {resolution}"));
            };
            let gain = i32::from(high_x) + i32::from(high_y);
            let log2 = i32::from(precision) + gain - i32::from(exponent);
            // T.800 equation E-3.
            let step = (1.0 + f64::from(mantissa) / 2048.0) * 2f64.powi(log2);
            let planes = (u32::from(quantisation.guard_bits) + u32::from(exponent))
                .saturating_sub(1)
                + u32::from(roi_shift);
            bands.push(SubBand {
                band,
                rect: Rect {
                    x0: band_coordinate(bounds.x0, level, high_x),
                    y0: band_coordinate(bounds.y0, level, high_y),
                    x1: band_coordinate(bounds.x1, level, high_x),
                    y1: band_coordinate(bounds.y1, level, high_y),
                },
                planes,
                step: step as f32,
                column: if high_x { low.width() } else { 0 },
                row: if high_y { low.height() } else { 0 },
            });
        }
        Ok(Resolution {
            rect,
            precinct_size,
            band_precinct_size,
            block_size: (
                coding.block_width.min(band_precinct_size.0),
                coding.block_height.min(band_precinct_size.1),
            ),
            block_style: coding.block_style,
            precincts_wide: 0,
            bands,
            precincts: Vec::new(),
        })
    }
}

/// A tile whose packets are read.
pub(super) struct Tile {
    pub components: Vec<TileComponent>,
    /// Layers of every precinct.
    layers: u16,
    /// Packets skipped because an earlier progression held them.
    skipped: u64,
    /// Packets read.
    read: u64,
}

impl Tile {
    pub fn new(stream: &Codestream, params: &Params, tile: Rect) -> Result<Self> {
        Ok(Self {
            components: (0..stream.size.components.len())
                .map(|index| TileComponent::new(stream, params, index, tile))
                .collect::<Result<_>>()?,
            layers: params.layers,
            skipped: 0,
            read: 0,
        })
    }

    /// The precincts of every resolution, in the tile that covers `tile`;
    /// makes room for what is read of them, unless they are more than `data`
    /// bytes can hold.
    pub fn grids(&mut self, stream: &Codestream, tile: Rect, data: usize) -> Result<Vec<Grid>> {
        let mut grids = Vec::new();
        let mut precincts = 0u64;
        // Every precinct has a byte of packet header at least; some may be
        // missing at the end. Precincts of fewer than 64 samples on average
        // make sense in small tiles only.
        let most = (4096 + 8 * data as u64).min((1 << 16) + self.samples() / 64);
        for (index, component) in self.components.iter_mut().enumerate() {
            let size = &stream.size.components[index];
            let top = component.resolutions.len() - 1;
            for (number, resolution) in component.resolutions.iter_mut().enumerate() {
                let down = (top - number) as u8;
                let rect = resolution.rect;
                let (width, height) = resolution.precinct_size;
                let grid = Grid {
                    resolution: number as u8,
                    component: index as u16,
                    x: Axis::new(rect.x0, rect.x1, size.dx, down, width, tile.x0),
                    y: Axis::new(rect.y0, rect.y1, size.dy, down, height, tile.y0),
                };
                if rect.is_empty() {
                    continue;
                }
                let count = u64::from(grid.x.count) * u64::from(grid.y.count);
                precincts += count;
                if precincts > most {
                    return Err("more precincts than the data can hold".to_string());
                }
                resolution.precincts_wide = grid.x.count;
                resolution.precincts = vec![Precinct::default(); count as usize];
                grids.push(grid);
            }
        }
        Ok(grids)
    }

    /// Samples of the tile.
    fn samples(&self) -> u64 {
        self.components
            .iter()
            .filter_map(|component| component.resolutions.last())
            .map(|top| top.rect.width() as u64 * top.rect.height() as u64)
            .sum()
    }

    /// What reading the packets of the tile, `data` bytes, may take.
    fn limits(&self, data: usize) -> Limits {
        let samples = self.samples();
        let blocks = (1 << 16) + (samples / 1024 + 64 * data as u64).min(samples / 8);
        Limits {
            blocks,
            // Every layer looks at every code-block.
            visits: (1 << 24) + 256 * self.blocks(),
        }
    }

    /// Packets of the tile.
    fn packets(&self) -> u64 {
        let precincts: u64 = self
            .components
            .iter()
            .flat_map(|component| &component.resolutions)
            .map(|resolution| resolution.precincts.len() as u64)
            .sum();
        precincts * u64::from(self.layers)
    }

    /// Code-blocks of the tile, at most.
    fn blocks(&self) -> u64 {
        self.components
            .iter()
            .flat_map(|component| &component.resolutions)
            .flat_map(|resolution| {
                resolution.bands.iter().map(|band| {
                    let columns = (band.rect.width() as u64 >> resolution.block_size.0) + 2;
                    let rows = (band.rect.height() as u64 >> resolution.block_size.1) + 2;
                    let precincts = resolution.precincts.len() as u64;
                    columns * rows + 4 * precincts
                })
            })
            .sum()
    }

    /// Reads a packet, unless an earlier progression held it.
    fn packet(&mut self, reader: &mut PacketReader, id: PacketId) -> std::result::Result<(), Stop> {
        let resolution = self
            .components
            .get_mut(usize::from(id.component))
            .and_then(|component| component.resolutions.get_mut(usize::from(id.resolution)));
        let Some(resolution) = resolution else {
            return Ok(());
        };
        let Some(precinct) = resolution.precincts.get(id.precinct) else {
            return Ok(());
        };
        if id.layer < u32::from(precinct.layers) {
            self.skipped += 1;
            if self.skipped > (1 << 20) + 64 * self.read {
                return Err(Stop::Damaged(
                    "progression order changes without packets".to_string(),
                ));
            }
            return Ok(());
        }
        reader.read(resolution, id.precinct, id.layer)?;
        self.read += 1;
        resolution.precincts[id.precinct].layers = (id.layer + 1) as u16;
        Ok(())
    }

    /// Whether the first layer of the smallest resolution of every component
    /// has been read.
    fn has_smallest_resolution(&self) -> bool {
        self.components.iter().all(|component| {
            component.resolutions[0]
                .precincts
                .iter()
                .all(|precinct| precinct.layers > 0)
        })
    }
}

/// The packets of a tile.
struct TileData<'a> {
    bytes: &'a [u8],
    /// Where the data of code-blocks is in them.
    pieces: Pieces,
}

/// The coefficients, then the samples, of a tile-component.
enum Plane {
    Reversible(Vec<i32>),
    Irreversible(Vec<f32>),
}

/// A vector of `len` zeros, unless memory runs out.
pub(super) fn zeros<T: Copy + Default>(len: usize) -> Result<Vec<T>> {
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(len)
        .map_err(|_| format!("out of memory for {len} samples"))?;
    samples.resize(len, T::default());
    Ok(samples)
}

impl TileComponent {
    /// Decodes the code-blocks, whose data is in `data`, and transforms them
    /// back to resolution `top`.
    fn decode(&self, data: &TileData, top: usize, decoder: &mut BlockDecoder) -> Result<Plane> {
        let resolutions = self
            .resolutions
            .get(..=top)
            .ok_or_else(|| format!("no resolution {top}"))?;
        let rect = resolutions[top].rect;
        let samples = rect
            .width()
            .checked_mul(rect.height())
            .ok_or_else(|| "a tile that is too large".to_string())?;
        let stride = rect.width();
        let levels: Vec<Level> = resolutions
            .windows(2)
            .map(|pair| {
                let (low, rect) = (pair[0].rect, pair[1].rect);
                Level {
                    width: rect.width(),
                    height: rect.height(),
                    low_width: low.width(),
                    low_height: low.height(),
                    odd_x: rect.x0 % 2 == 1,
                    odd_y: rect.y0 % 2 == 1,
                }
            })
            .collect();
        if self.reversible {
            let mut plane: Vec<i32> = zeros(samples)?;
            self.blocks(resolutions, data, decoder, stride, &mut plane, |_| {
                |value| {
                    let sign = (value & SIGN) as i32 >> 31;
                    (((value & !SIGN) >> 1) as i32 ^ sign).wrapping_sub(sign)
                }
            })?;
            if !plane.is_empty() {
                wavelet::inverse_reversible(&mut plane, stride, &levels)?;
            }
            Ok(Plane::Reversible(plane))
        } else {
            let mut plane: Vec<f32> = zeros(samples)?;
            self.blocks(resolutions, data, decoder, stride, &mut plane, |band| {
                let scale = 0.5 * band.step;
                move |value| {
                    let magnitude = (value & !SIGN) as i32 as f32 * scale;
                    f32::from_bits(magnitude.to_bits() | value & SIGN)
                }
            })?;
            if !plane.is_empty() {
                wavelet::inverse_irreversible(&mut plane, stride, &levels)?;
            }
            Ok(Plane::Irreversible(plane))
        }
    }

    /// Decodes the code-blocks of `resolutions` into `plane`. `convert` gives
    /// the function that turns the decoder's values into the coefficients of
    /// a sub-band.
    fn blocks<S: Copy, C: Fn(u32) -> S>(
        &self,
        resolutions: &[Resolution],
        data: &TileData,
        decoder: &mut BlockDecoder,
        stride: usize,
        plane: &mut [S],
        convert: impl Fn(&SubBand) -> C,
    ) -> Result<()> {
        let mut pieces = Vec::new();
        for resolution in resolutions {
            for (index, precinct) in resolution.precincts.iter().enumerate() {
                let Some(bands) = &precinct.bands else {
                    continue;
                };
                for (band, blocks) in resolution.bands.iter().zip(bands) {
                    let convert = convert(band);
                    let (rect, cells) = resolution.precinct_band(band, index);
                    for (number, block) in blocks.blocks.iter().enumerate() {
                        data.pieces.of(block, resolution.block_style, &mut pieces);
                        if pieces.is_empty() {
                            continue;
                        }
                        let place = resolution.block(band, &rect, cells, number);
                        let shape = Shape {
                            width: place.width,
                            height: place.height,
                            band: band.band,
                            style: resolution.block_style,
                            planes: u32::from(block.planes),
                        };
                        decoder.decode(shape, &pieces, data.bytes)?;
                        let rows = plane
                            .chunks_mut(stride.max(1))
                            .skip(place.y)
                            .take(place.height);
                        paste(decoder, rows, &place, self.roi_shift, &convert)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Copies a decoded code-block to its columns of `rows`, the rows at its
/// place.
fn paste<'a, S: Copy + 'a>(
    decoder: &BlockDecoder,
    mut rows: impl Iterator<Item = &'a mut [S]>,
    place: &Place,
    roi_shift: u8,
    convert: &impl Fn(u32) -> S,
) -> Result<()> {
    for stripe in decoder.stripes() {
        for in_column in 0..4 {
            let Some(row) = rows.next() else {
                return Ok(());
            };
            let Some(row) = row.get_mut(place.x..place.x + place.width) else {
                return Err("a code-block outside its tile".to_string());
            };
            if roi_shift == 0 {
                for (sample, column) in row.iter_mut().zip(stripe) {
                    *sample = convert(column[in_column]);
                }
            } else {
                for (sample, column) in row.iter_mut().zip(stripe) {
                    *sample = convert(unshift(column[in_column], roi_shift));
                }
            }
        }
    }
    Ok(())
}

/// Undoes the up-shift of a value in a region of interest: one whose bits
/// reach above those of any other value (T.800 H.1).
fn unshift(value: u32, shift: u8) -> u32 {
    let shift = u32::from(shift);
    let magnitude = value & !SIGN;
    if shift >= 31 || magnitude >> 1 >> shift == 0 {
        return value;
    }
    // The lowest bit set is the half the value is reconstructed with.
    let half = u32::from(magnitude.trailing_zeros() < shift);
    magnitude >> shift | half | value & SIGN
}

/// The inverse reversible component transform (T.800 G.2.2).
fn inverse_rct(first: &mut [i32], second: &mut [i32], third: &mut [i32]) {
    for ((a, b), c) in first.iter_mut().zip(second).zip(third) {
        let (y, u, v) = (*a, *b, *c);
        let green = y.wrapping_sub(u.wrapping_add(v) >> 2);
        *a = v.wrapping_add(green);
        *b = green;
        *c = u.wrapping_add(green);
    }
}

/// The inverse irreversible component transform (T.800 G.3.2).
fn inverse_ict(first: &mut [f32], second: &mut [f32], third: &mut [f32]) {
    for ((a, b), c) in first.iter_mut().zip(second).zip(third) {
        let (y, u, v) = (*a, *b, *c);
        *a = y + 1.402 * v;
        *b = y - 0.344_13 * u - 0.714_14 * v;
        *c = y + 1.772 * u;
    }
}

/// Writes the samples of a tile-component, shifted and clamped to the
/// component's range (T.800 G.1), where they belong.
fn store(plane: &Plane, rect: Rect, component: &mut Component) {
    let half = 1i32 << (component.precision - 1);
    let (shift, low, high) = if component.signed {
        (0, -half, half - 1)
    } else {
        (half, 0, 2 * half - 1)
    };
    let width = component.width as usize;
    let x = (rect.x0 - component.x0) as usize;
    let y = (rect.y0 - component.y0) as usize;
    let columns = rect.width();
    if columns == 0 || width == 0 {
        return;
    }
    let rows = component.samples.chunks_exact_mut(width).skip(y);
    match plane {
        Plane::Reversible(samples) => {
            for (row, samples) in rows.zip(samples.chunks_exact(columns)) {
                let Some(row) = row.get_mut(x..x + columns) else {
                    return;
                };
                for (out, sample) in row.iter_mut().zip(samples) {
                    *out = (*sample).clamp(low - shift, high - shift) + shift;
                }
            }
        }
        Plane::Irreversible(samples) => {
            // Adding 1.5 × 2^23 leaves the nearest integer in the low bits
            // of the mantissa.
            const ROUND: f32 = 12_582_912.0;
            let (least, most) = ((low - shift) as f32, (high - shift) as f32);
            for (row, samples) in rows.zip(samples.chunks_exact(columns)) {
                let Some(row) = row.get_mut(x..x + columns) else {
                    return;
                };
                for (out, sample) in row.iter_mut().zip(samples) {
                    let rounded = (sample.clamp(least, most) + ROUND).to_bits() as i32;
                    let value = rounded.wrapping_sub(ROUND.to_bits() as i32);
                    *out = value.wrapping_add(shift).clamp(low, high);
                }
            }
        }
    }
}

/// Decodes tile `index`, whose tile-parts are `parts`, into `components`,
/// leaving out the highest `discard` resolutions. Returns whether all of the
/// tile's packets were there.
pub(super) fn decode(
    stream: &Codestream,
    index: u32,
    parts: &[TilePart],
    discard: u8,
    components: &mut [Component],
    decoder: &mut BlockDecoder,
) -> Result<bool> {
    let mut params = stream.params.clone();
    let mut data: Cow<[u8]> = Cow::Borrowed(&[]);
    let mut headers: Option<Vec<u8>> = None;
    for (number, part) in parts.iter().enumerate() {
        let content = stream.tile_part(part, &mut params)?;
        if number == 0 {
            data = Cow::Borrowed(content.data);
        } else {
            data.to_mut().extend_from_slice(content.data);
        }
        match (&mut headers, content.packed_headers) {
            (Some(all), Some(more)) => all.extend(more),
            (None, Some(first)) if number == 0 => headers = Some(first),
            // The first tile-part may hold the headers of all.
            (_, None) => {}
            (None, Some(_)) => {
                return Err("packet headers in only some tile-parts".to_string());
            }
        }
    }
    let data: &[u8] = &data;
    let bounds = Rect::of_tile(stream, index);
    let mut tile = Tile::new(stream, &params, bounds)?;
    for (number, component) in tile.components.iter().enumerate() {
        if component.resolutions.len() <= usize::from(discard) {
            return Err(format!(
                "component {number} has {} resolutions",
                component.resolutions.len()
            ));
        }
    }

    // Packets, of all tile-parts in one: they do not go on from one into the
    // next, and nothing in between changes how they are read.
    let bytes = data.len() + headers.as_ref().map_or(0, Vec::len);
    let grids = tile.grids(stream, bounds, bytes)?;
    let mut reader = PacketReader::new(
        data,
        headers.as_deref(),
        params.end_markers,
        tile.limits(bytes),
    );
    let mut stop = None;
    for volume in params.volumes() {
        let layers = tile.layers;
        let result = in_order(&volume, &grids, layers, &mut |id| {
            tile.packet(&mut reader, id)
        });
        if let Err(why) = result {
            stop = Some(why);
            break;
        }
    }
    let complete = match stop {
        Some(Stop::Damaged(why)) => return Err(why),
        Some(Stop::Short) => false,
        None => tile.read == tile.packets(),
    };
    if complete {
        // Tiles in several tile-parts may hold some packets twice: OpenJPEG
        // writes such when a resolution of the tile is empty.
        if reader.has_more() && (parts.len() == 1 || headers.is_some()) {
            return Err(format!("tile {index} has more data than packets"));
        }
    }
    if !complete {
        // Only the end of the codestream may be missing.
        if !parts.last().is_some_and(|part| part.cut) {
            return Err(format!("some of tile {index} is missing"));
        }
        if !tile.has_smallest_resolution() {
            return Err(format!("most of tile {index} is missing"));
        }
    }

    // Coefficients to samples.
    let data = TileData {
        bytes: data,
        pieces: reader.into_pieces(),
    };
    let mut planes: Vec<Plane> = Vec::new();
    let transformed = match params.component_transform {
        true if tile.components.len() >= 3 => 3,
        _ => 0,
    };
    let rects: Vec<Rect> = tile
        .components
        .iter()
        .map(|component| {
            component.resolutions[component.resolutions.len() - 1 - usize::from(discard)].rect
        })
        .collect();
    if rects[..transformed]
        .windows(2)
        .any(|pair| pair[0] != pair[1])
    {
        return Err("components of different sizes transformed together".to_string());
    }
    for (number, component) in tile.components.iter().enumerate() {
        let top = component.resolutions.len() - 1 - usize::from(discard);
        let plane = component.decode(&data, top, decoder)?;
        if number >= transformed {
            store(&plane, rects[number], &mut components[number]);
            continue;
        }
        planes.push(plane);
        if planes.len() < transformed {
            continue;
        }
        match &mut planes[..] {
            [
                Plane::Reversible(first),
                Plane::Reversible(second),
                Plane::Reversible(third),
            ] => inverse_rct(first, second, third),
            [
                Plane::Irreversible(first),
                Plane::Irreversible(second),
                Plane::Irreversible(third),
            ] => inverse_ict(first, second, third),
            _ => return Err("components of different wavelets transformed together".to_string()),
        }
        for (number, plane) in planes.drain(..).enumerate() {
            store(&plane, rects[number], &mut components[number]);
        }
    }
    Ok(complete)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_in_a_region_of_interest_are_shifted_back() {
        // Values are twice the magnitude plus the half of the last bit-plane
        // decoded.
        for sign in [0, SIGN] {
            // Below the shift: the background, as it is.
            for value in [0, 1, 3, 2 * 15 + 1, 2 * 8 + 8] {
                assert_eq!(unshift(value | sign, 4), value | sign);
            }
            // Decoded to the last bit-plane: the half comes back.
            assert_eq!(unshift((2 * 16 + 1) | sign, 4), (2 + 1) | sign);
            assert_eq!(unshift((2 * 0xA0 + 1) | sign, 4), (2 * 0xA + 1) | sign);
            // Into the zeros below the region's values, or not as far.
            assert_eq!(unshift((2 * 0xA0 + 4) | sign, 4), (2 * 0xA + 1) | sign);
            assert_eq!(unshift((2 * 0xA0 + 16) | sign, 4), (2 * 0xA + 1) | sign);
            assert_eq!(unshift((2 * 0xA0 + 32) | sign, 4), (2 * 0xA + 2) | sign);
            for shift in [31, 37, 255] {
                assert_eq!(unshift(0x7FFF_FFFF | sign, shift), 0x7FFF_FFFF | sign);
            }
        }
    }

    #[test]
    fn samples_are_rounded_shifted_and_clamped() {
        let component = |precision, signed| Component {
            width: 8,
            height: 1,
            xrsiz: 1,
            yrsiz: 1,
            precision,
            signed,
            samples: vec![99; 8],
            x0: 10,
            y0: 5,
        };
        let rect = Rect {
            x0: 11,
            y0: 5,
            x1: 18,
            y1: 6,
        };
        let floats = [-0.4, 0.6, -1.6, 127.4, 1e9, -1e9, f32::NAN];
        let integers = [-1, 1, -2, 127, i32::MAX, i32::MIN, 0];
        let stored = |plane: &Plane, precision, signed| {
            let mut component = component(precision, signed);
            store(plane, rect, &mut component);
            assert_eq!(component.samples[0], 99);
            component.samples[1..7].to_vec()
        };
        let irreversible = Plane::Irreversible(floats.to_vec());
        let reversible = Plane::Reversible(integers.to_vec());
        assert_eq!(
            stored(&irreversible, 8, false),
            [128, 129, 126, 255, 255, 0]
        );
        assert_eq!(stored(&reversible, 8, false), [127, 129, 126, 255, 255, 0]);
        assert_eq!(
            stored(&irreversible, 16, true),
            [0, 1, -2, 127, 32_767, -32_768]
        );
        assert_eq!(
            stored(&reversible, 16, true),
            [-1, 1, -2, 127, 32_767, -32_768]
        );
        assert_eq!(stored(&irreversible, 1, false), [1, 1, 0, 1, 1, 0]);
        assert_eq!(stored(&irreversible, 1, true), [0, 0, -1, 0, 0, -1]);
    }
}
