//! From tiles to pixels: the two levels of inverse transforms with their
//! overlap filters (T.832 9.9), colour conversion and output formatting
//! (9.10).
//!
//! The image is decoded a row of macroblocks at a time, whatever its tiles:
//! what is kept besides the pixels is a few such rows.

use super::JxrError;
use super::header::{Headers, Internal, MAX_COMPONENTS, MB, Output, Packets};
use super::lapped::{Lapped, Overlap};
use super::tile::{HIGH, LOW, Tile};
use super::transform::{Lanes, first_level, first_level_420, first_level_422, ict_4x4};
use std::collections::VecDeque;

/// A component on its way through the transforms.
struct Component {
    index: usize,
    internal: Internal,
    /// Blocks of a macroblock, across and down.
    across: usize,
    down: usize,
    /// The DC and lowpass coefficients of chroma are halved in scaled
    /// images.
    doubled: bool,
    /// The values of the first level transform: the DC coefficient of each
    /// block.
    low: Lapped,
    samples: Lapped,
}

impl Component {
    fn new(headers: &Headers, index: usize) -> Self {
        let internal = headers.primary.internal;
        let (across, down) = internal.blocks(index);
        // The areas the overlap filters work in, in macroblocks: the tiles
        // if they are hard, else the image.
        let areas = |tiles: &[usize]| -> Vec<usize> {
            match tiles {
                [first, .., last] if !headers.hard_tiles => vec![*first, *last],
                _ => tiles.to_vec(),
            }
        };
        let columns = areas(&headers.tile_columns);
        let rows = areas(&headers.tile_rows);
        let times = |areas: &[usize], by: usize| areas.iter().map(|area| area * by).collect();
        Self {
            index,
            internal,
            across,
            down,
            doubled: index > 0 && headers.primary.scaled,
            low: Lapped::new(
                headers.mb_width * across,
                match (headers.overlap, across) {
                    (2, 4) => Overlap::Four,
                    (2, _) => Overlap::Two,
                    _ => Overlap::None,
                },
                times(&columns, across),
                times(&rows, down),
            ),
            samples: Lapped::new(
                headers.mb_width * across * 4,
                match headers.overlap {
                    0 => Overlap::None,
                    _ => Overlap::Four,
                },
                times(&columns, across * 4),
                times(&rows, down * 4),
            ),
        }
    }

    /// The first level inverse transform of a row of macroblocks of
    /// `components` components, with these DC and lowpass coefficients.
    fn first_level(&mut self, coefficients: &[i32], components: usize) {
        let width = self.low.width();
        let (across, down) = (self.across, self.down);
        let rows = self.low.append(down);
        let macroblocks = coefficients.as_chunks::<LOW>().0.chunks_exact(components);
        for (x, macroblock) in macroblocks.enumerate() {
            let mut values = macroblock[self.index];
            match (self.internal, self.index) {
                (Internal::Yuv420, 1..) => first_level_420(&mut values),
                (Internal::Yuv422, 1..) => first_level_422(&mut values),
                _ => first_level(&mut values),
            }
            for (y, values) in values.chunks_exact(across).take(down).enumerate() {
                let row = &mut rows[y * width + x * across..][..across];
                for (to, from) in row.iter_mut().zip(values) {
                    *to = if self.doubled { from << 1 } else { *from };
                }
            }
        }
        self.low.settle();
    }

    /// Whether the second level transform can do macroblock row `row`.
    fn ready(&self, row: usize) -> bool {
        self.low.done() >= (row + 1) * self.down
    }

    /// The second level inverse transform of macroblock row `row`, with
    /// these highpass coefficients.
    fn second_level(&mut self, row: usize, coefficients: &[i32], components: usize) {
        let first = row * self.down;
        match self.across {
            4 => self.blocks::<4>(first, coefficients, components),
            _ => self.blocks::<2>(first, coefficients, components),
        }
        self.samples.settle();
        self.low.discard(first + self.down);
    }

    /// Transforms the blocks of a row of macroblocks, the `ACROSS` blocks
    /// next to each other in a macroblock side by side. Their DC
    /// coefficients are in `low` from row `first` on.
    fn blocks<const ACROSS: usize>(
        &mut self,
        first: usize,
        coefficients: &[i32],
        components: usize,
    ) {
        let width = self.samples.width();
        let rows = self.samples.append(4 * self.down);
        for (down, rows) in rows.chunks_exact_mut(4 * width).enumerate() {
            let low = self.low.row(first + down).as_chunks::<ACROSS>().0;
            let macroblocks = coefficients.as_chunks::<HIGH>().0.chunks_exact(components);
            let (r0, rest) = rows.split_at_mut(width);
            let (r1, rest) = rest.split_at_mut(width);
            let (r2, r3) = rest.split_at_mut(width);
            let mut rows = [r0, r1, r2, r3]
                .map(|row| row.as_chunks_mut::<4>().0)
                .map(|row| row.as_chunks_mut::<ACROSS>().0.iter_mut());
            for (macroblock, low) in macroblocks.zip(low) {
                let high = macroblock[self.index].as_chunks::<16>().0;
                let high = &high[down * ACROSS..][..ACROSS];
                let mut v: [Lanes<ACROSS>; 16] =
                    std::array::from_fn(|k| Lanes(std::array::from_fn(|lane| high[lane][k])));
                v[0] = Lanes(*low);
                let v = ict_4x4(&v);
                for (r, row) in rows.iter_mut().enumerate() {
                    let Some(row) = row.next() else { continue };
                    for (lane, out) in row.iter_mut().enumerate() {
                        *out = std::array::from_fn(|c| v[4 * r + c].0[lane]);
                    }
                }
            }
        }
    }
}

/// How the values of the transform become samples (9.10.5 to 9.10.8).
#[derive(Debug, Clone, Copy)]
struct Levels {
    /// What is added before the shift to the right: the bias, and half of
    /// what the shift removes.
    offset: i32,
    right: u32,
    left: u32,
    most: i32,
}

impl Levels {
    fn new(headers: &Headers) -> Self {
        let plane = &headers.primary;
        let right = if plane.scaled { 3 } else { 0 };
        let bias = (1 << (headers.depth - 1)) >> plane.shift;
        let round = match (plane.scaled, headers.depth) {
            (false, _) => 0,
            (true, 8) => 3,
            (true, _) => 4,
        };
        Self {
            offset: (bias << right) + round,
            right,
            left: plane.shift,
            most: (1 << headers.depth) - 1,
        }
    }

    #[inline(always)]
    fn sample(self, value: i32) -> u16 {
        let value = value.wrapping_add(self.offset) >> self.right << self.left;
        value.clamp(0, self.most) as u16
    }
}

/// InvColorFmtConvert2( ), 9.10.4.3: red, green and blue.
#[inline(always)]
fn rgb(y: i32, u: i32, v: i32) -> [i32; 3] {
    let t = u.wrapping_neg();
    let green = y.wrapping_sub(t >> 1);
    let red = t.wrapping_add(green).wrapping_sub(v.wrapping_add(1) >> 1);
    [red, green, v.wrapping_add(red)]
}

/// Writes the finished rows of the components as pixels.
struct Writer<'a> {
    headers: &'a Headers,
    levels: Levels,
    /// The next coded row to write.
    next: usize,
    out: Vec<u8>,
    /// Rows of upsampled chroma.
    upsampled: [Vec<i32>; 2],
}

impl<'a> Writer<'a> {
    /// For pixels of `bytes` bytes.
    fn new(headers: &'a Headers, bytes: usize) -> Result<Self, JxrError> {
        let mut out = Vec::new();
        out.try_reserve_exact(bytes)
            .map_err(|_| JxrError::Invalid(format!("out of memory decoding {bytes} bytes")))?;
        Ok(Self {
            headers,
            levels: Levels::new(headers),
            next: 0,
            out,
            upsampled: [Vec::new(), Vec::new()],
        })
    }

    /// Writes the rows of which the components have all that is needed.
    fn write(&mut self, components: &mut [Component]) {
        let [luma, chroma @ ..] = components else {
            return;
        };
        let image = self.headers.top..self.headers.top + self.headers.height as usize;
        while self.next < luma.samples.done() {
            let row = self.next;
            let ready = chroma
                .iter()
                .all(|chroma| chroma.samples.done() > self.chroma_rows(chroma, row)[1]);
            if !ready {
                break;
            }
            if image.contains(&row) {
                self.write_row(row, luma, chroma);
            }
            self.next += 1;
        }
        luma.samples.discard(self.next);
        for chroma in chroma {
            let row = self.chroma_rows(chroma, self.next)[0];
            chroma.samples.discard(row);
        }
    }

    /// The rows of a chroma component that row `row` of the image is made
    /// of: two to blend, or the same twice.
    fn chroma_rows(&self, chroma: &Component, row: usize) -> [usize; 2] {
        if chroma.down == 4 {
            return [row; 2];
        }
        let last = self.headers.mb_height * MB / 2 - 1;
        [row / 2, row.div_ceil(2).min(last)]
    }

    fn write_row(&mut self, row: usize, luma: &Component, chroma: &[Component]) {
        for (index, component) in chroma.iter().enumerate().take(2) {
            if component.across == 2 {
                let [a, b] = self.chroma_rows(component, row);
                let (a, b) = (component.samples.row(a), component.samples.row(b));
                upsample(a, b, &mut self.upsampled[index]);
            }
        }
        let image = self.headers.left..self.headers.left + self.headers.width as usize;
        let levels = self.levels;
        let out = &mut self.out;
        let y = &luma.samples.row(row)[image.clone()];
        match chroma {
            [u, v] => {
                let [u, v] = [(u, 0), (v, 1)].map(|(component, index)| match component.across {
                    2 => &self.upsampled[index][image.clone()],
                    _ => &component.samples.row(row)[image.clone()],
                });
                let pixels = y.iter().zip(u).zip(v);
                let samples = pixels.flat_map(|((y, u), v)| rgb(*y, *u, *v));
                put(out, samples.map(|value| levels.sample(value)), levels);
            }
            _ if self.headers.output == Output::Rgb => {
                let samples = y.iter().flat_map(|y| [levels.sample(*y); 3]);
                put(out, samples, levels);
            }
            _ => put(out, y.iter().map(|y| levels.sample(*y)), levels),
        }
    }
}

/// Appends samples.
#[inline(always)]
fn put(out: &mut Vec<u8>, samples: impl Iterator<Item = u16>, levels: Levels) {
    if levels.most > 0xFF {
        out.extend(samples.flat_map(u16::to_le_bytes));
    } else {
        out.extend(samples.map(|sample| sample as u8));
    }
}

/// A row of chroma at full size, from the two rows of half the size it lies
/// between (or from the same row twice). The standard leaves the filter
/// open (9.10.3); this is its example for chroma samples that lie at those
/// of luma, which is what the reference implementation uses whatever
/// CHROMA_CENTERING_X and CHROMA_CENTERING_Y say.
fn upsample(a: &[i32], b: &[i32], out: &mut Vec<i32>) {
    let mean = |a: i32, b: i32| a.wrapping_add(b).wrapping_add(1) >> 1;
    out.clear();
    let mut values = a.iter().zip(b).map(|(a, b)| mean(*a, *b)).peekable();
    while let Some(value) = values.next() {
        out.push(value);
        out.push(mean(value, values.peek().copied().unwrap_or(value)));
    }
}

/// Decodes the image: `bytes` bytes of interleaved little-endian samples.
pub(super) fn decode(
    headers: &Headers,
    packets: &Packets,
    codestream: &[u8],
    bytes: usize,
) -> Result<Vec<u8>, JxrError> {
    let count = headers.primary.internal.components().min(MAX_COMPONENTS);
    let mut components: Vec<Component> = (0..count)
        .map(|index| Component::new(headers, index))
        .collect();
    let mut writer = Writer::new(headers, bytes)?;
    let mut low = vec![0i32; headers.mb_width * count * LOW];
    // The highpass coefficients of the macroblock rows that wait for the
    // first level transform (overlaps make it lag a row), and a buffer to
    // use again.
    let mut waiting: VecDeque<Vec<i32>> = VecDeque::new();
    let mut spare = Vec::new();
    let mut transformed = 0;
    for (tile_row, rows) in headers.tile_rows.windows(2).enumerate() {
        let mut tiles = (0..headers.tile_columns.len() - 1)
            .map(|column| Tile::new(headers, packets, codestream, column, tile_row))
            .collect::<Result<Vec<_>, _>>()?;
        for _ in rows[0]..rows[1] {
            let mut high: Vec<i32> = std::mem::take(&mut spare);
            high.clear();
            high.resize(headers.mb_width * count * HIGH, 0);
            let (mut low_rest, mut high_rest) = (&mut low[..], &mut high[..]);
            for tile in &mut tiles {
                let blocks = tile.columns() * count;
                let (tile_low, rest) = low_rest.split_at_mut(blocks * LOW);
                low_rest = rest;
                let (tile_high, rest) = high_rest.split_at_mut(blocks * HIGH);
                high_rest = rest;
                tile.read_row(tile_low, tile_high)?;
            }
            waiting.push_back(high);
            for component in &mut components {
                component.first_level(&low, count);
            }
            while components.iter().all(|c| c.ready(transformed)) {
                let Some(high) = waiting.pop_front() else {
                    break;
                };
                for component in &mut components {
                    component.second_level(transformed, &high, count);
                }
                transformed += 1;
                spare = high;
                writer.write(&mut components);
            }
        }
    }
    if writer.out.len() != bytes {
        // Cannot happen: every row was written.
        return Err(JxrError::Invalid(format!(
            "{} of {bytes} bytes were decoded",
            writer.out.len()
        )));
    }
    Ok(writer.out)
}
