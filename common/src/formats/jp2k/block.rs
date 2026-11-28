//! Tier-1 decoding: the coding passes of one code-block (T.800 Annex D).
//!
//! A code-block is scanned in stripes of four rows, a stripe column by
//! column. Every stripe column has a word of flags: which samples of its
//! 3 × 6 surroundings (one column and one row more on each side) are
//! significant, the signs of its own column (one row more on each side),
//! and for its own four samples whether this bit-plane's significance
//! propagation pass coded them and whether they were refined before. Values
//! are kept in stripe order too.

use super::codestream::block_style;
use super::mq::{Mq, RawBits, context};

/// Most bit-planes of a code-block (a value and the half it is
/// reconstructed with fit 31 bits).
pub(super) const MAX_PLANES: u32 = 30;

/// Significance of sample (row, column) of the surroundings: bit
/// `3 * (row + 1) + column + 1`, rows -1 to 4, columns -1 to 1.
const SURROUNDINGS: u32 = 0x3_FFFF;
/// The sample itself in the nine bits around it.
const CENTRE: u32 = 0x10;
/// The other eight.
const NEIGHBOURS: u32 = 0x1EF;
/// Coded in this bit-plane's significance propagation pass: bit 18 + row.
const CODED: u32 = 18;
const ALL_CODED: u32 = 0xF << CODED;
/// Refined in an earlier bit-plane: bit 22 + row.
const REFINED: u32 = 22;
/// Negative: bit 27 + row, rows -1 to 4.
const NEGATIVE: u32 = 27;

/// A bit for each row: bit 3 × row.
const ALL_ROWS: u32 = 0x249;

/// The rows whose samples are significant: bit row.
#[inline(always)]
fn significant(flags: u32) -> u32 {
    flags >> 4 & 1 | flags >> 6 & 2 | flags >> 8 & 4 | flags >> 10 & 8
}

/// The rows whose samples are not significant, a bit for each.
#[inline(always)]
fn insignificant(flags: u32) -> u32 {
    !(flags >> 4) & ALL_ROWS
}

/// The rows whose samples have a significant neighbour, a bit for each.
#[inline(always)]
fn has_neighbours(flags: u32) -> u32 {
    let flags = flags & SURROUNDINGS;
    // Any of the three samples of a row, in the rows above and below; and the
    // samples on both sides.
    let any = flags | flags >> 1 | flags >> 2;
    (any | any >> 6 | flags >> 3 | flags >> 5) & ALL_ROWS
}

/// The sign bit of a decoded value.
pub(super) const SIGN: u32 = 1 << 31;

/// Contexts (T.800 Table D.1 to D.5): 0 to 8 code significance, 9 to 13
/// signs, 14 to 16 refinements.
const FIRST_REFINEMENT: usize = 14;
const RUN: usize = 17;
const UNIFORM: usize = 18;

type Contexts = [u8; 32];

/// The contexts at the start of a code-block (T.800 Table D.7).
fn fresh_contexts() -> Contexts {
    let mut contexts = [context(0); 32];
    contexts[0] = context(4);
    contexts[RUN] = context(3);
    contexts[UNIFORM] = context(46);
    contexts
}

/// Which direction a sub-band is high-pass in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Band {
    /// Low-pass in both.
    Ll,
    /// Horizontally high-pass.
    Hl,
    /// Vertically high-pass.
    Lh,
    /// High-pass in both.
    Hh,
}

/// Significance contexts by the nine bits around a sample (T.800 Table
/// D.1).
static SIGNIFICANCE: [[u8; 512]; 3] = [
    significance_contexts(Band::Lh),
    significance_contexts(Band::Hl),
    significance_contexts(Band::Hh),
];

const fn significance_contexts(band: Band) -> [u8; 512] {
    let mut table = [0u8; 512];
    let mut bits = 0;
    while bits < 512 {
        let west_east = (bits >> 3 & 1) + (bits >> 5 & 1);
        let north_south = (bits >> 1 & 1) + (bits >> 7 & 1);
        let diagonal = (bits & 1) + (bits >> 2 & 1) + (bits >> 6 & 1) + (bits >> 8 & 1);
        table[bits] = match band {
            Band::Hh => {
                let straight = west_east + north_south;
                match (diagonal, straight) {
                    (3 | 4, _) => 8,
                    (2, 0) => 6,
                    (2, _) => 7,
                    (1, 0) => 3,
                    (1, 1) => 4,
                    (1, _) => 5,
                    (_, 0) => 0,
                    (_, 1) => 1,
                    _ => 2,
                }
            }
            _ => {
                let (along, across) = match band {
                    Band::Hl => (north_south, west_east),
                    _ => (west_east, north_south),
                };
                match (along, across, diagonal) {
                    (2, _, _) => 8,
                    (1, 0, 0) => 5,
                    (1, 0, _) => 6,
                    (1, _, _) => 7,
                    (_, 2, _) => 4,
                    (_, 1, _) => 3,
                    (_, _, 0) => 0,
                    (_, _, 1) => 1,
                    _ => 2,
                }
            }
        };
        bits += 1;
    }
    table
}

/// Sign contexts (the low bits) and what the decoded bit is flipped by (the
/// top bit), by which of the straight neighbours are significant and
/// negative (T.800 Tables D.2 and D.3): bits 0 and 1 for the sample above, 2
/// and 3 below, 4 and 5 left, 6 and 7 right.
static SIGNS: [u8; 256] = sign_contexts();

const fn sign_contexts() -> [u8; 256] {
    const fn contribution(bits: usize) -> i32 {
        match bits & 3 {
            1 => 1,
            3 => -1,
            _ => 0,
        }
    }
    const fn limited(sum: i32) -> i32 {
        if sum > 1 {
            1
        } else if sum < -1 {
            -1
        } else {
            sum
        }
    }
    let mut table = [0u8; 256];
    let mut bits = 0;
    while bits < 256 {
        let vertical = limited(contribution(bits) + contribution(bits >> 2));
        let horizontal = limited(contribution(bits >> 4) + contribution(bits >> 6));
        table[bits] = match (horizontal, vertical) {
            (1, 1) => 13,
            (1, 0) => 12,
            (1, -1) => 11,
            (0, 1) => 10,
            (0, -1) => 10 | 0x80,
            (-1, 1) => 11 | 0x80,
            (-1, 0) => 12 | 0x80,
            (-1, -1) => 13 | 0x80,
            _ => 9,
        };
        bits += 1;
    }
    table
}

/// Where the symbols of the significance propagation and refinement passes
/// come from. (Passes take and return it by value: that keeps it in
/// registers.)
trait Symbols {
    fn significance(&mut self, contexts: &mut Contexts, context: u8) -> u32;
    /// 1 for negative.
    fn sign(&mut self, contexts: &mut Contexts, neighbours: usize) -> u32;
    fn refinement(&mut self, contexts: &mut Contexts, context: usize) -> u32;
}

impl Symbols for Mq<'_> {
    #[inline(always)]
    fn significance(&mut self, contexts: &mut Contexts, context: u8) -> u32 {
        self.decode(&mut contexts[usize::from(context & 31)])
    }

    #[inline(always)]
    fn sign(&mut self, contexts: &mut Contexts, neighbours: usize) -> u32 {
        let sign = SIGNS[neighbours & 255];
        self.decode(&mut contexts[usize::from(sign & 31)]) ^ u32::from(sign >> 7)
    }

    #[inline(always)]
    fn refinement(&mut self, contexts: &mut Contexts, context: usize) -> u32 {
        self.decode(&mut contexts[context & 31])
    }
}

impl Symbols for RawBits<'_> {
    #[inline(always)]
    fn significance(&mut self, _: &mut Contexts, _: u8) -> u32 {
        self.bit()
    }

    #[inline(always)]
    fn sign(&mut self, _: &mut Contexts, _: usize) -> u32 {
        self.bit()
    }

    #[inline(always)]
    fn refinement(&mut self, _: &mut Contexts, _: usize) -> u32 {
        self.bit()
    }
}

/// The bits of `SIGNS` around the sample in `row`, whose word is `flags`;
/// `left` and `right` are the words of the columns beside it.
#[inline(always)]
fn sign_neighbours(flags: u32, left: u32, right: u32, row: u32) -> usize {
    let around = flags >> (3 * row);
    let above = around >> 1 & 1 | (flags >> (NEGATIVE - 1 + row) & 1) << 1;
    let below = around >> 7 & 1 | (flags >> (NEGATIVE + 1 + row) & 1) << 1;
    let west = around >> 3 & 1 | (left >> (NEGATIVE + row) & 1) << 1;
    let east = around >> 5 & 1 | (right >> (NEGATIVE + row) & 1) << 1;
    (above | below << 2 | west << 4 | east << 6) as usize
}

/// The flags of a stripe and of the stripes above and below it.
struct Stripe<'a> {
    above: &'a mut [u32],
    current: &'a mut [u32],
    below: &'a mut [u32],
    /// Contexts of the stripe above do not look at this one.
    causal: bool,
}

impl<'a> Stripe<'a> {
    fn new(flags: &'a mut [u32], stride: usize, stripe: usize, causal: bool) -> Self {
        let (above, rest) = flags[stripe * stride..].split_at_mut(stride);
        let (current, rest) = rest.split_at_mut(stride);
        Self {
            above,
            current,
            below: &mut rest[..stride],
            causal,
        }
    }

    /// Decodes the sign of the sample in `row` of column `x`, which has
    /// become significant, and tells its neighbours. `flags` is the
    /// column's own word. Returns the sign (1 for negative).
    #[inline(always)]
    fn sign<S: Symbols>(
        &mut self,
        symbols: &mut S,
        contexts: &mut Contexts,
        x: usize,
        row: u32,
        flags: &mut u32,
    ) -> u32 {
        let Some([left, _, right]) = self.current[x..].first_chunk_mut::<3>() else {
            return 0;
        };
        let neighbours = sign_neighbours(*flags, *left, *right, row);
        let negative = symbols.sign(contexts, neighbours);
        *flags |= CENTRE << (3 * row) | negative << (NEGATIVE + row);
        *left |= 0x20 << (3 * row);
        *right |= 0x08 << (3 * row);
        if row == 0
            && !self.causal
            && let Some([left, own, right]) = self.above[x..].first_chunk_mut::<3>()
        {
            // Row 4 of the stripe above.
            *left |= 1 << 17;
            *own |= 1 << 16 | negative << (NEGATIVE + 4);
            *right |= 1 << 15;
        }
        if row == 3
            && let Some([left, own, right]) = self.below[x..].first_chunk_mut::<3>()
        {
            // Row -1 of the stripe below.
            *left |= 1 << 2;
            *own |= 1 << 1 | negative << (NEGATIVE - 1);
            *right |= 1;
        }
        negative
    }
}

/// The code-block's shape and coding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Shape {
    pub width: usize,
    pub height: usize,
    pub band: Band,
    /// Code-block style flags.
    pub style: u8,
    /// Bit-planes, the first one not all zero.
    pub planes: u32,
}

/// Part of a code-block's compressed data: the bytes some of its coding
/// passes have in one packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Piece {
    /// Where they are in the tile's data.
    pub start: usize,
    pub len: u32,
    pub passes: u8,
}

/// The kinds of coding passes, in the order they follow each other.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    Significance,
    Refinement,
    Cleanup,
}

/// The kind of coding pass `index` (the first is a cleanup pass).
fn pass_kind(index: u32) -> Pass {
    match (index + 2) % 3 {
        0 => Pass::Significance,
        1 => Pass::Refinement,
        _ => Pass::Cleanup,
    }
}

/// Whether a codeword segment ends with coding pass `index` (T.800 Tables
/// D.8 and D.9).
pub(super) fn ends_segment(style: u8, index: u32) -> bool {
    if style & block_style::TERMINATE != 0 {
        return true;
    }
    style & block_style::BYPASS != 0 && index >= 9 && pass_kind(index) != Pass::Significance
}

/// Whether coding pass `index` is raw bits instead of arithmetic code.
fn is_raw(style: u8, index: u32) -> bool {
    style & block_style::BYPASS != 0 && index >= 10 && pass_kind(index) != Pass::Cleanup
}

/// Decodes code-blocks, reusing its buffers.
pub(super) struct BlockDecoder {
    width: usize,
    height: usize,
    /// A word for each stripe column, with a border of one all around.
    flags: Vec<u32>,
    /// Magnitudes in stripe order (four rows of a column, then the next
    /// column), in halves: twice the decoded bits plus a half of the
    /// smallest bit-plane decoded. The top bit is the sign.
    values: Vec<u32>,
    contexts: Contexts,
    /// The bytes of a codeword segment that lies in several packets.
    segment: Vec<u8>,
}

impl BlockDecoder {
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            flags: Vec::new(),
            values: Vec::new(),
            contexts: fresh_contexts(),
            segment: Vec::new(),
        }
    }

    /// The decoded values of the code-block, a stripe (four rows) at a time:
    /// the values of a stripe are the four rows of its first column, then of
    /// the next. A value is twice the magnitude decoded plus half of the
    /// smallest decoded bit-plane, with [`SIGN`] set for negative ones; 0 is
    /// zero.
    pub fn stripes(&self) -> impl Iterator<Item = &[[u32; 4]]> {
        let values: &[[u32; 4]] = self.values.as_chunks::<4>().0;
        values.chunks_exact(self.width.max(1))
    }

    /// Decodes the coding passes of `pieces`, whose bytes are in `data`.
    pub fn decode(&mut self, shape: Shape, pieces: &[Piece], data: &[u8]) -> Result<(), String> {
        let Shape {
            width,
            height,
            band,
            style,
            planes,
        } = shape;
        let passes: u32 = pieces.iter().map(|piece| u32::from(piece.passes)).sum();
        if planes == 0 || planes > MAX_PLANES || passes > 3 * planes - 2 {
            return Err(format!(
                "a code-block of {planes} bit-planes with {passes} coding passes"
            ));
        }
        if width == 0 || height == 0 || width.saturating_mul(height) > 1 << 12 {
            return Err(format!("a code-block of {width} × {height} samples"));
        }
        let stripes = height.div_ceil(4);
        self.width = width;
        self.height = height;
        self.flags.clear();
        self.flags.resize((width + 2) * (stripes + 2), 0);
        self.values.clear();
        self.values.resize(width * stripes * 4, 0);
        self.contexts = fresh_contexts();

        let table = match band {
            Band::Ll | Band::Lh => &SIGNIFICANCE[0],
            Band::Hl => &SIGNIFICANCE[1],
            Band::Hh => &SIGNIFICANCE[2],
        };
        let mut pass = 0;
        let mut rest = pieces;
        while !rest.is_empty() {
            // The pieces of the next codeword segment.
            let mut end = pass;
            let mut count = 0;
            for piece in rest {
                end += u32::from(piece.passes);
                count += 1;
                if end > pass && ends_segment(style, end - 1) {
                    break;
                }
            }
            let (segment, after) = rest.split_at(count);
            rest = after;
            let bytes = |piece: &Piece| {
                piece
                    .start
                    .checked_add(piece.len as usize)
                    .and_then(|end| data.get(piece.start..end))
                    .ok_or_else(|| "a code-block's data is missing".to_string())
            };
            let mut joined = std::mem::take(&mut self.segment);
            let segment = match segment {
                [piece] => bytes(piece)?,
                pieces => {
                    joined.clear();
                    for piece in pieces {
                        joined.extend_from_slice(bytes(piece)?);
                    }
                    &joined
                }
            };
            let decoded = if is_raw(style, pass) {
                self.raw_passes(segment, pass..end, planes, style, table)
            } else {
                self.passes(segment, pass..end, planes, style, table)
            };
            self.segment = joined;
            decoded?;
            pass = end;
        }
        Ok(())
    }

    /// Decodes coding passes of an arithmetic codeword segment.
    fn passes(
        &mut self,
        segment: &[u8],
        passes: std::ops::Range<u32>,
        planes: u32,
        style: u8,
        table: &[u8; 512],
    ) -> Result<(), String> {
        let causal = style & block_style::CAUSAL != 0;
        let mut mq = Mq::new(segment);
        for pass in passes {
            let plane = planes - 1 - pass.div_ceil(3);
            match pass_kind(pass) {
                Pass::Significance => mq = self.significance_pass(mq, plane, causal, table),
                Pass::Refinement => mq = self.refinement_pass(mq, plane),
                Pass::Cleanup => {
                    mq = self.cleanup_pass(mq, plane, causal, table);
                    if style & block_style::SEGMENTATION != 0 {
                        let context = &mut self.contexts[UNIFORM];
                        let symbol = (0..4).fold(0, |symbol, _| symbol << 1 | mq.decode(context));
                        // Encoders may cut the last segment of a code-block
                        // a little too short for the symbols at its end
                        // (OpenJPEG does): only symbols that do not depend
                        // on what is missing can be wrong.
                        if symbol != 0xA && !mq.is_past_end() {
                            return Err("a code-block's data is damaged".to_string());
                        }
                    }
                }
            }
            if style & block_style::RESET != 0 {
                self.contexts = fresh_contexts();
            }
        }
        Ok(())
    }

    /// Decodes coding passes of a raw codeword segment.
    fn raw_passes(
        &mut self,
        segment: &[u8],
        passes: std::ops::Range<u32>,
        planes: u32,
        style: u8,
        table: &[u8; 512],
    ) -> Result<(), String> {
        let causal = style & block_style::CAUSAL != 0;
        let mut raw = RawBits::new(segment);
        for pass in passes {
            let plane = planes - 1 - pass.div_ceil(3);
            match pass_kind(pass) {
                Pass::Significance => raw = self.significance_pass(raw, plane, causal, table),
                Pass::Refinement => raw = self.refinement_pass(raw, plane),
                Pass::Cleanup => return Err("a raw cleanup pass".to_string()),
            }
            if style & block_style::RESET != 0 {
                self.contexts = fresh_contexts();
            }
        }
        Ok(())
    }

    /// The significance propagation pass (T.800 D.3.1, D.3.2): samples that
    /// are not significant but have a significant neighbour.
    fn significance_pass<S: Symbols>(
        &mut self,
        mut symbols: S,
        plane: u32,
        causal: bool,
        table: &[u8; 512],
    ) -> S {
        let stride = self.width + 2;
        let value = 3 << plane;
        let (values, _) = self.values.as_chunks_mut::<4>();
        for (index, columns) in values.chunks_exact_mut(self.width).enumerate() {
            let rows = (self.height - 4 * index).min(4) as u32;
            let all_rows = ALL_ROWS & ((1 << (3 * rows)) - 1);
            let mut stripe = Stripe::new(&mut self.flags, stride, index, causal);
            for (x, column) in columns.iter_mut().enumerate() {
                let mut flags = stripe.current[x + 1];
                if flags & SURROUNDINGS == 0 {
                    continue;
                }
                let mut left = all_rows;
                loop {
                    let waiting = insignificant(flags) & has_neighbours(flags) & left;
                    if waiting == 0 {
                        break;
                    }
                    let at = waiting.trailing_zeros();
                    left &= u32::MAX << (at + 1);
                    let row = at / 3;
                    let context = table[(flags >> at & 0x1FF) as usize];
                    if symbols.significance(&mut self.contexts, context) != 0 {
                        let contexts = &mut self.contexts;
                        let sign = stripe.sign(&mut symbols, contexts, x, row, &mut flags);
                        column[row as usize & 3] = value | sign << 31;
                    }
                    flags |= 1 << (CODED + row);
                }
                stripe.current[x + 1] = flags;
            }
        }
        symbols
    }

    /// The magnitude refinement pass (T.800 D.3.3): samples that became
    /// significant in an earlier bit-plane.
    fn refinement_pass<S: Symbols>(&mut self, mut symbols: S, plane: u32) -> S {
        let stride = self.width + 2;
        let half = 1u32 << plane;
        let (values, _) = self.values.as_chunks_mut::<4>();
        let rows_of_flags = self.flags.chunks_exact_mut(stride).skip(1);
        for (columns, flags) in values.chunks_exact_mut(self.width).zip(rows_of_flags) {
            for (column, flags) in columns.iter_mut().zip(&mut flags[1..]) {
                let mut pending = significant(*flags) & !(*flags >> CODED);
                while pending != 0 {
                    let row = pending.trailing_zeros();
                    pending &= pending - 1;
                    let around = *flags >> (3 * row);
                    let context = if *flags >> (REFINED + row) & 1 != 0 {
                        FIRST_REFINEMENT + 2
                    } else if around & NEIGHBOURS != 0 {
                        FIRST_REFINEMENT + 1
                    } else {
                        FIRST_REFINEMENT
                    };
                    let bit = symbols.refinement(&mut self.contexts, context);
                    let value = &mut column[row as usize & 3];
                    *value = if bit != 0 {
                        value.wrapping_add(half)
                    } else {
                        value.wrapping_sub(half)
                    };
                    *flags |= 1 << (REFINED + row);
                }
            }
        }
        symbols
    }

    /// The cleanup pass (T.800 D.3.4): every other sample, with runs of
    /// stripe columns without significant samples around.
    fn cleanup_pass<'a>(
        &mut self,
        mut mq: Mq<'a>,
        plane: u32,
        causal: bool,
        table: &[u8; 512],
    ) -> Mq<'a> {
        let stride = self.width + 2;
        let value = 3 << plane;
        let (values, _) = self.values.as_chunks_mut::<4>();
        for (index, columns) in values.chunks_exact_mut(self.width).enumerate() {
            let rows = (self.height - 4 * index).min(4) as u32;
            let all_rows = (1 << rows) - 1;
            let mut stripe = Stripe::new(&mut self.flags, stride, index, causal);
            let contexts = &mut self.contexts;
            for (x, column) in columns.iter_mut().enumerate() {
                let mut flags = stripe.current[x + 1];
                let mut row = 0;
                if rows == 4 && flags & SURROUNDINGS == 0 {
                    if mq.decode(&mut contexts[RUN]) == 0 {
                        continue;
                    }
                    let high = mq.decode(&mut contexts[UNIFORM]);
                    row = high << 1 | mq.decode(&mut contexts[UNIFORM]);
                    let sign = stripe.sign(&mut mq, contexts, x, row, &mut flags);
                    column[row as usize & 3] = value | sign << 31;
                    row += 1;
                }
                // The other rows; a sample that becomes significant does not
                // change which.
                let rest = all_rows & all_rows << row;
                let mut waiting = !(significant(flags) | flags >> CODED) & rest;
                while waiting != 0 {
                    let row = waiting.trailing_zeros();
                    waiting &= waiting - 1;
                    let context = table[(flags >> (3 * row) & 0x1FF) as usize];
                    if mq.significance(contexts, context) != 0 {
                        let sign = stripe.sign(&mut mq, contexts, x, row, &mut flags);
                        column[row as usize & 3] = value | sign << 31;
                    }
                }
                stripe.current[x + 1] = flags & !ALL_CODED;
            }
        }
        mq
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_blocks_that_cannot_be_are_errors() {
        let shape = Shape {
            width: 4,
            height: 4,
            band: Band::Ll,
            style: 0,
            planes: 2,
        };
        let piece = |start, len, passes| Piece { start, len, passes };
        let mut decoder = BlockDecoder::new();
        let mut decode = |shape, pieces: &[Piece]| decoder.decode(shape, pieces, &[0x12; 10]);
        assert!(decode(shape, &[piece(0, 10, 4)]).is_ok());
        assert!(decode(shape, &[]).is_ok());
        // More coding passes than two bit-planes have.
        assert!(decode(shape, &[piece(0, 10, 5)]).is_err());
        assert!(decode(shape, &[piece(0, 5, 2), piece(5, 5, 3)]).is_err());
        // No bit-planes, too many, or no samples, too many.
        for planes in [0, MAX_PLANES + 1, u32::MAX] {
            assert!(decode(Shape { planes, ..shape }, &[piece(0, 10, 1)]).is_err());
        }
        for (width, height) in [(0, 4), (4, 0), (65, 64), (usize::MAX, 2)] {
            let shape = Shape {
                width,
                height,
                ..shape
            };
            assert!(decode(shape, &[piece(0, 10, 1)]).is_err());
        }
        // Data that is not there.
        for (start, len) in [(0, 11), (10, 1), (11, 0), (usize::MAX, 2), (5, u32::MAX)] {
            assert!(decode(shape, &[piece(start, len, 1)]).is_err());
        }
        // The largest magnitude there can be.
        let most = Shape {
            planes: MAX_PLANES,
            ..shape
        };
        let passes = (3 * MAX_PLANES - 2) as u8;
        assert!(decode(most, &[piece(0, 10, passes)]).is_ok());
        for style in 0..64 {
            let shape = Shape { style, ..most };
            let _ = decode(shape, &[piece(0, 10, passes)]);
        }
    }
}
