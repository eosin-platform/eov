//! A JPEG 2000 encoder for tests. It writes every option of the codestream
//! that the decoder reads, without any rate control: all coding passes of
//! all code-blocks, spread over the quality layers at random.
//!
//! The geometry (tiles, sub-bands, precincts, code-blocks) and the order of
//! packets are the decoder's own; context modelling, the arithmetic coder,
//! tag trees and packet headers are written here from the standard's
//! definitions, without the decoder's tables and shortcuts.

use super::block::Band;
use super::codestream::{Codestream, Params, Progression, Volume, block_style, marker};
use super::packet::{PacketId, in_order};
use super::tile::{Rect, Resolution, Tile, TileComponent};
use super::wavelet::forward;

/// A pseudo-random number generator (xorshift).
pub(crate) struct Random(u32);

impl Random {
    pub(crate) fn new(seed: u32) -> Self {
        Self(seed.wrapping_mul(2_654_435_761) | 1)
    }

    /// A number below `below`.
    pub(crate) fn below(&mut self, below: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 7) % below.max(1)
    }

    /// Whether something happens that does once in `times`.
    pub(crate) fn once_in(&mut self, times: u32) -> bool {
        self.below(times) == 0
    }
}

/// A component to encode.
#[derive(Debug, Clone)]
pub(crate) struct Source {
    pub xrsiz: u8,
    pub yrsiz: u8,
    pub precision: u8,
    pub signed: bool,
    pub samples: Vec<i32>,
}

/// How code-blocks are coded.
#[derive(Debug, Clone)]
pub(crate) struct Coding {
    pub levels: u8,
    /// log2 of the width and height of code-blocks.
    pub block: (u8, u8),
    pub style: u8,
    pub reversible: bool,
    /// log2 of the precincts' width and height by resolution (none: the
    /// largest).
    pub precincts: Vec<(u8, u8)>,
}

/// How step sizes are given. (The reversible wavelet always has exponents
/// only.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Steps {
    /// Exponents only.
    Exponents,
    /// One, for the LL sub-band.
    Derived,
    /// One for every sub-band.
    Expounded,
}

/// Where packet headers go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Headers {
    WithPackets,
    /// Into the main header (PPM).
    Main,
    /// Into the tile-part headers (PPT).
    TilePart,
}

/// What to write.
#[derive(Debug, Clone)]
pub(crate) struct Options {
    /// The image's offset on the reference grid.
    pub origin: (u32, u32),
    /// The size of tiles (0: one tile) and where the first starts.
    pub tile: (u32, u32),
    pub tile_origin: (u32, u32),
    pub order: Progression,
    pub layers: u16,
    pub component_transform: bool,
    pub coding: Coding,
    /// Other coding of some components (COC).
    pub component_coding: Vec<Option<Coding>>,
    pub steps: Steps,
    pub guard_bits: u8,
    /// Up-shift of a region of interest, by component.
    pub roi: Vec<u8>,
    pub changes: Vec<Volume>,
    /// Coding styles, steps, regions of interest and progression order
    /// changes are in the tile-part headers, and the main header says
    /// something else.
    pub in_tile_headers: bool,
    pub start_markers: bool,
    pub end_markers: bool,
    pub headers: Headers,
    /// Packets in a tile-part (0: all).
    pub packets_per_part: usize,
    /// Tile-parts of all tiles in turns.
    pub interleave: bool,
    /// Lengths of packets and tile-parts, and comments.
    pub informative: bool,
    /// The length of the last tile-part is left open.
    pub open_end: bool,
    pub seed: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            origin: (0, 0),
            tile: (0, 0),
            tile_origin: (0, 0),
            order: Progression::Lrcp,
            layers: 1,
            component_transform: false,
            coding: Coding {
                levels: 2,
                block: (6, 6),
                style: 0,
                reversible: true,
                precincts: Vec::new(),
            },
            component_coding: Vec::new(),
            steps: Steps::Expounded,
            guard_bits: 2,
            roi: Vec::new(),
            changes: Vec::new(),
            in_tile_headers: false,
            start_markers: false,
            end_markers: false,
            headers: Headers::WithPackets,
            packets_per_part: 0,
            interleave: false,
            informative: false,
            open_end: false,
            seed: 1,
        }
    }
}

/// The MQ encoder (T.800 C.2).
struct MqEncoder {
    a: u32,
    c: u32,
    count: u32,
    /// The bytes written, after one that does not count.
    bytes: Vec<u8>,
}

/// T.800 Table C.2 again: Qe, NMPS, NLPS and SWITCH.
const STATES: [(u32, u8, u8, bool); 47] = [
    (0x5601, 1, 1, true),
    (0x3401, 2, 6, false),
    (0x1801, 3, 9, false),
    (0x0AC1, 4, 12, false),
    (0x0521, 5, 29, false),
    (0x0221, 38, 33, false),
    (0x5601, 7, 6, true),
    (0x5401, 8, 14, false),
    (0x4801, 9, 14, false),
    (0x3801, 10, 14, false),
    (0x3001, 11, 17, false),
    (0x2401, 12, 18, false),
    (0x1C01, 13, 20, false),
    (0x1601, 29, 21, false),
    (0x5601, 15, 14, true),
    (0x5401, 16, 14, false),
    (0x5101, 17, 15, false),
    (0x4801, 18, 16, false),
    (0x3801, 19, 17, false),
    (0x3401, 20, 18, false),
    (0x3001, 21, 19, false),
    (0x2801, 22, 19, false),
    (0x2401, 23, 20, false),
    (0x2201, 24, 21, false),
    (0x1C01, 25, 22, false),
    (0x1801, 26, 23, false),
    (0x1601, 27, 24, false),
    (0x1401, 28, 25, false),
    (0x1201, 29, 26, false),
    (0x1101, 30, 27, false),
    (0x0AC1, 31, 28, false),
    (0x09C1, 32, 29, false),
    (0x08A1, 33, 30, false),
    (0x0521, 34, 31, false),
    (0x0441, 35, 32, false),
    (0x02A1, 36, 33, false),
    (0x0221, 37, 34, false),
    (0x0141, 38, 35, false),
    (0x0111, 39, 36, false),
    (0x0085, 40, 37, false),
    (0x0049, 41, 38, false),
    (0x0025, 42, 39, false),
    (0x0015, 43, 40, false),
    (0x0009, 44, 41, false),
    (0x0005, 45, 42, false),
    (0x0001, 45, 43, false),
    (0x5601, 46, 46, false),
];

/// A context: the row of [`STATES`] and the more probable symbol.
type Context = (u8, bool);

/// The contexts at the start of a code-block (T.800 Table D.7).
fn fresh_contexts() -> [Context; 19] {
    let mut contexts = [(0, false); 19];
    contexts[0] = (4, false);
    contexts[17] = (3, false);
    contexts[18] = (46, false);
    contexts
}

impl MqEncoder {
    fn new() -> Self {
        Self {
            a: 0x8000,
            c: 0,
            count: 12,
            bytes: vec![0],
        }
    }

    fn encode(&mut self, context: &mut Context, bit: bool) {
        let (qe, after_mps, after_lps, switch) = STATES[usize::from(context.0)];
        self.a -= qe;
        if bit == context.1 {
            if self.a & 0x8000 != 0 {
                self.c += qe;
                return;
            }
            if self.a < qe {
                self.a = qe;
            } else {
                self.c += qe;
            }
            context.0 = after_mps;
        } else {
            if self.a < qe {
                self.c += qe;
            } else {
                self.a = qe;
            }
            context.1 ^= switch;
            context.0 = after_lps;
        }
        loop {
            self.a <<= 1;
            self.c <<= 1;
            self.count -= 1;
            if self.count == 0 {
                self.byte_out();
            }
            if self.a & 0x8000 != 0 {
                break;
            }
        }
    }

    fn byte_out(&mut self) {
        let last = self.bytes.len() - 1;
        if self.bytes[last] != 0xFF && self.c >= 0x800_0000 {
            // A carry.
            self.bytes[last] += 1;
            if self.bytes[last] == 0xFF {
                self.c &= 0x7FF_FFFF;
            }
        }
        if self.bytes[last] == 0xFF {
            self.bytes.push((self.c >> 20) as u8);
            self.c &= 0xF_FFFF;
            self.count = 7;
        } else {
            self.bytes.push((self.c >> 19) as u8);
            self.c &= 0x7_FFFF;
            self.count = 8;
        }
    }

    /// Ends the codeword segment (T.800 C.2.9).
    fn finish(mut self) -> Vec<u8> {
        let most = self.c + self.a;
        self.c |= 0xFFFF;
        if self.c >= most {
            self.c -= 0x8000;
        }
        for _ in 0..2 {
            self.c <<= self.count;
            self.byte_out();
        }
        if self.bytes.last() == Some(&0xFF) {
            self.bytes.pop();
        }
        self.bytes.remove(0);
        self.bytes
    }
}

/// Bits, most significant first, with seven in a byte after 0xFF.
#[derive(Default)]
pub(super) struct BitWriter {
    bytes: Vec<u8>,
    current: u32,
    used: u32,
}

impl BitWriter {
    pub(super) fn bit(&mut self, bit: u32) {
        let room = if self.bytes.last() == Some(&0xFF) {
            7
        } else {
            8
        };
        self.current = (self.current << 1) | bit;
        self.used += 1;
        if self.used == room {
            self.bytes.push(self.current as u8);
            (self.current, self.used) = (0, 0);
        }
    }

    pub(super) fn bits(&mut self, value: u32, count: u32) {
        for shift in (0..count).rev() {
            self.bit((value >> shift) & 1);
        }
    }

    /// The bytes of a packet header.
    pub(super) fn finish(mut self) -> Vec<u8> {
        while self.used > 0 {
            self.bit(0);
        }
        if self.bytes.last() == Some(&0xFF) {
            self.bytes.push(0);
        }
        self.bytes
    }

    /// The bytes of a raw codeword segment.
    fn finish_raw(mut self) -> Vec<u8> {
        while self.used > 0 {
            self.bit(0);
        }
        if self.bytes.last() == Some(&0xFF) {
            self.bytes.pop();
        }
        self.bytes
    }
}

/// Where the symbols of coding passes go.
enum Coder {
    Arithmetic(MqEncoder),
    Raw(BitWriter),
}

/// A codeword segment.
#[derive(Debug, Clone)]
struct Segment {
    bytes: Vec<u8>,
    passes: u32,
}

/// An encoded code-block.
#[derive(Debug, Clone, Default)]
struct EncodedBlock {
    planes: u32,
    segments: Vec<Segment>,
}

/// Encodes a code-block (T.800 Annex D), sample by sample as the standard
/// describes it.
struct BlockEncoder<'a> {
    width: i32,
    height: i32,
    band: Band,
    style: u8,
    values: &'a [i32],
    significant: Vec<bool>,
    refined: Vec<bool>,
    coded: Vec<bool>,
    contexts: [Context; 19],
    coder: Coder,
}

impl BlockEncoder<'_> {
    fn at(&self, x: i32, y: i32) -> usize {
        (y * self.width + x) as usize
    }

    /// Whether the neighbour (`x`, `y`) of a sample in row `from` is
    /// significant for its context.
    fn is_significant(&self, x: i32, y: i32, from: i32) -> bool {
        let causal = self.style & block_style::CAUSAL != 0;
        x >= 0
            && y >= 0
            && x < self.width
            && y < self.height
            && !(causal && y / 4 > from / 4)
            && self.significant[self.at(x, y)]
    }

    /// The sums of horizontal, vertical and diagonal significant neighbours.
    fn neighbours(&self, x: i32, y: i32) -> (u32, u32, u32) {
        let count = |places: &[(i32, i32)]| {
            places
                .iter()
                .filter(|(dx, dy)| self.is_significant(x + dx, y + dy, y))
                .count() as u32
        };
        (
            count(&[(-1, 0), (1, 0)]),
            count(&[(0, -1), (0, 1)]),
            count(&[(-1, -1), (1, -1), (-1, 1), (1, 1)]),
        )
    }

    /// T.800 Table D.1.
    fn significance_context(&self, x: i32, y: i32) -> usize {
        let (mut h, mut v, d) = self.neighbours(x, y);
        if self.band == Band::Hh {
            let straight = h + v;
            return match d {
                0 => straight.min(2) as usize,
                1 => 3 + straight.min(2) as usize,
                2 => 6 + straight.min(1) as usize,
                _ => 8,
            };
        }
        if self.band == Band::Hl {
            (h, v) = (v, h);
        }
        if h == 2 {
            8
        } else if h == 1 {
            if v > 0 {
                7
            } else if d > 0 {
                6
            } else {
                5
            }
        } else if v > 0 {
            2 + v as usize
        } else {
            d.min(2) as usize
        }
    }

    /// T.800 Tables D.2 and D.3: the context and whether the bit is flipped.
    fn sign_context(&self, x: i32, y: i32) -> (usize, bool) {
        let contribution = |dx: i32, dy: i32| {
            if !self.is_significant(x + dx, y + dy, y) {
                0
            } else if self.values[self.at(x + dx, y + dy)] < 0 {
                -1
            } else {
                1
            }
        };
        let h = (contribution(-1, 0) + contribution(1, 0)).clamp(-1, 1);
        let v = (contribution(0, -1) + contribution(0, 1)).clamp(-1, 1);
        // The table's lower half is its upper half with the signs swapped.
        let flip = h < 0 || (h == 0 && v < 0);
        let (h, v) = if flip { (-h, -v) } else { (h, v) };
        let label = if h == 1 { 12 + v } else { 9 + v };
        (label as usize, flip)
    }

    fn put(&mut self, context: usize, bit: bool) {
        match &mut self.coder {
            Coder::Arithmetic(mq) => mq.encode(&mut self.contexts[context], bit),
            Coder::Raw(bits) => bits.bit(u32::from(bit)),
        }
    }

    fn put_sign(&mut self, x: i32, y: i32) {
        let negative = self.values[self.at(x, y)] < 0;
        let (context, flip) = self.sign_context(x, y);
        let raw = matches!(self.coder, Coder::Raw(_));
        self.put(context, negative != (flip && !raw));
        let index = self.at(x, y);
        self.significant[index] = true;
    }

    /// The places of the samples, in the order they are scanned.
    fn scan(&self) -> Vec<(i32, i32)> {
        (0..self.height)
            .step_by(4)
            .flat_map(|top| {
                let bottom = (top + 4).min(self.height);
                (0..self.width).flat_map(move |x| (top..bottom).map(move |y| (x, y)))
            })
            .collect()
    }

    fn bit(&self, index: usize, plane: u32) -> bool {
        (self.values[index].unsigned_abs() >> plane) & 1 != 0
    }

    fn significance_pass(&mut self, plane: u32) {
        for (x, y) in self.scan() {
            let index = self.at(x, y);
            let context = self.significance_context(x, y);
            if self.significant[index] || context == 0 {
                continue;
            }
            let bit = self.bit(index, plane);
            self.put(context, bit);
            self.coded[index] = true;
            if bit {
                self.put_sign(x, y);
            }
        }
    }

    fn refinement_pass(&mut self, plane: u32) {
        for (x, y) in self.scan() {
            let index = self.at(x, y);
            if !self.significant[index] || self.coded[index] {
                continue;
            }
            let (h, v, d) = self.neighbours(x, y);
            let context = match (self.refined[index], h + v + d) {
                (true, _) => 16,
                (false, 0) => 14,
                (false, _) => 15,
            };
            let bit = self.bit(index, plane);
            self.put(context, bit);
            self.refined[index] = true;
        }
    }

    fn cleanup_pass(&mut self, plane: u32) {
        let scan = self.scan();
        let mut next = 0;
        while let Some(&(x, y)) = scan.get(next) {
            let column = y % 4 == 0 && y + 4 <= self.height;
            let run = column
                && (y..y + 4).all(|y| {
                    let index = self.at(x, y);
                    !self.significant[index]
                        && !self.coded[index]
                        && self.significance_context(x, y) == 0
                });
            if run {
                let first = (y..y + 4).find(|&y| self.bit(self.at(x, y), plane));
                self.put(17, first.is_some());
                match first {
                    None => next += 4,
                    Some(first) => {
                        self.put(18, (first - y) & 2 != 0);
                        self.put(18, (first - y) & 1 != 0);
                        self.put_sign(x, first);
                        next += (first - y) as usize + 1;
                    }
                }
                continue;
            }
            next += 1;
            let index = self.at(x, y);
            if self.significant[index] || self.coded[index] {
                continue;
            }
            let bit = self.bit(index, plane);
            let context = self.significance_context(x, y);
            self.put(context, bit);
            if bit {
                self.put_sign(x, y);
            }
        }
        self.coded.fill(false);
        if self.style & block_style::SEGMENTATION != 0 {
            for bit in [true, false, true, false] {
                self.put(18, bit);
            }
        }
    }

    fn finish_segment(&mut self, passes: u32) -> Segment {
        let coder = std::mem::replace(&mut self.coder, Coder::Raw(BitWriter::default()));
        let bytes = match coder {
            Coder::Arithmetic(mq) => mq.finish(),
            Coder::Raw(bits) => bits.finish_raw(),
        };
        Segment { bytes, passes }
    }
}

fn encode_block(values: &[i32], width: usize, band: Band, style: u8) -> EncodedBlock {
    let most = values.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    let planes = u32::BITS - most.leading_zeros();
    let mut block = EncodedBlock {
        planes,
        segments: Vec::new(),
    };
    if planes == 0 {
        return block;
    }
    let mut encoder = BlockEncoder {
        width: width as i32,
        height: (values.len() / width) as i32,
        band,
        style,
        values,
        significant: vec![false; values.len()],
        refined: vec![false; values.len()],
        coded: vec![false; values.len()],
        contexts: fresh_contexts(),
        coder: Coder::Arithmetic(MqEncoder::new()),
    };
    let bypass = style & block_style::BYPASS != 0;
    // The kind of a pass: 0 significance propagation, 1 refinement, 2
    // cleanup; and whether it is raw (T.800 Table D.9).
    let kind = |pass: u32| (pass + 2) % 3;
    let raw = |pass: u32| bypass && pass >= 10 && kind(pass) != 2;
    let last = 3 * planes - 3;
    let mut passes = 0;
    for pass in 0..=last {
        let plane = planes - 1 - pass.div_ceil(3);
        if passes == 0 {
            encoder.coder = if raw(pass) {
                Coder::Raw(BitWriter::default())
            } else {
                Coder::Arithmetic(MqEncoder::new())
            };
        }
        match kind(pass) {
            0 => encoder.significance_pass(plane),
            1 => encoder.refinement_pass(plane),
            _ => encoder.cleanup_pass(plane),
        }
        passes += 1;
        let ends = style & block_style::TERMINATE != 0
            || pass == last
            || (bypass && pass >= 9 && raw(pass) != raw(pass + 1));
        if ends {
            block.segments.push(encoder.finish_segment(passes));
            passes = 0;
        }
        if style & block_style::RESET != 0 {
            encoder.contexts = fresh_contexts();
        }
    }
    block
}

/// A number in a tag tree, what has been written of it, and whether that is
/// all.
struct TagNode {
    value: u32,
    low: u32,
    known: bool,
}

/// A tag tree to write (T.800 B.10.2).
pub(super) struct TagTreeWriter {
    /// Width and nodes of each level, leaves first.
    levels: Vec<(usize, Vec<TagNode>)>,
}

impl TagTreeWriter {
    pub(super) fn new(width: usize, leaves: &[u32]) -> Self {
        let mut levels = Vec::new();
        let mut width = width;
        let mut values = leaves.to_vec();
        while !values.is_empty() {
            let node = |&value| TagNode {
                value,
                low: 0,
                known: false,
            };
            levels.push((width, values.iter().map(node).collect()));
            if values.len() == 1 {
                break;
            }
            let height = values.len() / width;
            let (wide, high) = (width.div_ceil(2), height.div_ceil(2));
            let mut parents = vec![u32::MAX; wide * high];
            for (index, &value) in values.iter().enumerate() {
                let parent = &mut parents[index / width / 2 * wide + index % width / 2];
                *parent = value.min(*parent);
            }
            (values, width) = (parents, wide);
        }
        Self { levels }
    }

    /// Writes whether the value at (`x`, `y`) is less than `threshold`.
    pub(super) fn write(&mut self, bits: &mut BitWriter, x: usize, y: usize, threshold: u32) {
        let mut low = 0;
        for (level, (width, nodes)) in self.levels.iter_mut().enumerate().rev() {
            let node = &mut nodes[(y >> level) * *width + (x >> level)];
            low = low.max(node.low);
            while low < threshold && !node.known {
                if low >= node.value {
                    bits.bit(1);
                    node.known = true;
                } else {
                    bits.bit(0);
                    low += 1;
                }
            }
            node.low = low;
        }
    }
}

/// The code-blocks of a precinct in a sub-band, on their way into packets.
struct BandPacker {
    wide: usize,
    /// Bit-planes the sub-band may have.
    planes: u32,
    blocks: Vec<BlockPacker>,
    inclusion: TagTreeWriter,
    zero_planes: TagTreeWriter,
}

struct BlockPacker {
    block: EncodedBlock,
    /// How many passes each layer adds.
    layers: Vec<u32>,
    passes: u32,
    /// Bytes of the current segment written, and its passes.
    segment: (usize, u32, usize),
    length_bits: u32,
}

impl BandPacker {
    fn new(
        blocks: Vec<EncodedBlock>,
        wide: usize,
        planes: u32,
        layers: u16,
        random: &mut Random,
    ) -> Self {
        let layers = usize::from(layers);
        let blocks: Vec<BlockPacker> = blocks
            .into_iter()
            .map(|block| {
                let mut left: u32 = block.segments.iter().map(|segment| segment.passes).sum();
                let first = random.below(layers as u32) as usize;
                let shares: Vec<u32> = (0..layers)
                    .map(|layer| {
                        let share = if layer + 1 == layers {
                            left
                        } else if layer < first {
                            0
                        } else {
                            random.below(left + 1).min(random.below(12))
                        };
                        // At most 164 passes fit a packet.
                        left -= share;
                        share
                    })
                    .collect();
                BlockPacker {
                    block,
                    layers: shares,
                    passes: 0,
                    segment: (0, 0, 0),
                    length_bits: 3,
                }
            })
            .collect();
        let first_layers: Vec<u32> = blocks
            .iter()
            .map(|block| {
                let first = block.layers.iter().position(|&passes| passes > 0);
                first.unwrap_or(layers) as u32
            })
            .collect();
        let zeros: Vec<u32> = blocks
            .iter()
            .map(|block| {
                planes
                    .checked_sub(block.block.planes)
                    .expect("too few bit-planes")
            })
            .collect();
        Self {
            wide,
            planes,
            blocks,
            inclusion: TagTreeWriter::new(wide, &first_layers),
            zero_planes: TagTreeWriter::new(wide, &zeros),
        }
    }

    fn write(&mut self, bits: &mut BitWriter, body: &mut Vec<u8>, layer: u32) {
        for index in 0..self.blocks.len() {
            let (x, y) = (index % self.wide, index / self.wide);
            let block = &mut self.blocks[index];
            let new = block.layers[layer as usize];
            if block.passes == 0 {
                self.inclusion.write(bits, x, y, layer + 1);
                if new == 0 {
                    continue;
                }
                let zeros = self.planes - block.block.planes;
                for threshold in 1..=zeros + 1 {
                    self.zero_planes.write(bits, x, y, threshold);
                }
            } else {
                bits.bit(u32::from(new > 0));
                if new == 0 {
                    continue;
                }
            }
            match new {
                1 => bits.bits(0, 1),
                2 => bits.bits(0b10, 2),
                3..=5 => bits.bits(0b1100 + new - 3, 4),
                6..=36 => bits.bits(0b1111 << 5 | (new - 6), 9),
                _ => bits.bits(0b1_1111_1111 << 7 | (new - 37), 16),
            }
            // The bytes of each codeword segment these passes belong to.
            let mut pieces = Vec::new();
            let mut left = new;
            while left > 0 {
                let (number, mut done, mut written) = block.segment;
                let segment = &block.block.segments[number];
                let passes = left.min(segment.passes - done);
                done += passes;
                // All bytes are there with the last pass; where else they
                // are cut does not matter to who reads all of them.
                let end = segment.bytes.len() * done as usize / segment.passes as usize;
                pieces.push((passes, segment.bytes[written..end].to_vec()));
                written = end;
                block.segment = if done == segment.passes {
                    (number + 1, 0, 0)
                } else {
                    (number, done, written)
                };
                left -= passes;
            }
            block.passes += new;
            let needed = pieces
                .iter()
                .map(|(passes, bytes)| {
                    let bits = usize::BITS - bytes.len().leading_zeros();
                    bits.saturating_sub(passes.ilog2())
                })
                .max()
                .unwrap_or(0);
            while block.length_bits < needed {
                bits.bit(1);
                block.length_bits += 1;
            }
            bits.bit(0);
            for (passes, bytes) in pieces {
                bits.bits(bytes.len() as u32, block.length_bits + passes.ilog2());
                body.extend(bytes);
            }
        }
    }
}

/// A packet: its header and its body.
struct Packet {
    header: Vec<u8>,
    body: Vec<u8>,
}

/// Appends a marker segment.
fn append_segment(out: &mut Vec<u8>, code: u16, content: &[u8]) {
    out.extend(code.to_be_bytes());
    out.extend((content.len() as u16 + 2).to_be_bytes());
    out.extend_from_slice(content);
}

/// The precincts and the fields after them of COD and COC.
fn coding_fields(coding: &Coding) -> Vec<u8> {
    let mut fields = vec![
        coding.levels,
        coding.block.0 - 2,
        coding.block.1 - 2,
        coding.style,
        u8::from(coding.reversible),
    ];
    fields.extend(coding.precincts.iter().map(|(x, y)| x | y << 4));
    fields
}

/// The fields of QCD for a component of `precision` bits coded with
/// `coding`.
fn step_fields(coding: &Coding, options: &Options, precision: u8) -> Vec<u8> {
    let bands = 3 * usize::from(coding.levels) + 1;
    let guard = options.guard_bits << 5;
    // One bit more for the component transform.
    let range = precision + u8::from(options.component_transform);
    if coding.reversible {
        let mut fields = vec![guard];
        for band in 0..bands {
            let gain = match band {
                0 => 0,
                _ => [1, 1, 2][(band - 1) % 3],
            };
            fields.push((range + gain) << 3);
        }
        return fields;
    }
    match options.steps {
        // Steps near 1.
        Steps::Exponents => {
            let mut fields = vec![guard];
            fields.extend((0..bands).map(|_| (range + 1) << 3));
            fields
        }
        Steps::Derived => {
            let exponent = u16::from(range + coding.levels);
            let mut fields = vec![guard | 1];
            fields.extend(((exponent << 11) | 0x3A5).to_be_bytes());
            fields
        }
        Steps::Expounded => {
            let mut fields = vec![guard | 2];
            for band in 0..bands as u16 {
                let exponent = u16::from(range) + 1 + band % 2;
                fields.extend(((exponent << 11) | ((band * 97 + 5) % 2048)).to_be_bytes());
            }
            fields
        }
    }
}

impl Options {
    fn coding(&self, component: usize) -> &Coding {
        self.component_coding
            .get(component)
            .and_then(Option::as_ref)
            .unwrap_or(&self.coding)
    }

    /// The marker segments that say how components are coded.
    fn parameters(&self, out: &mut Vec<u8>, sources: &[Source]) {
        let mut segments = Vec::new();
        let mut segment = |code: u16, content: &[u8]| {
            let mut bytes = Vec::new();
            append_segment(&mut bytes, code, content);
            segments.push(bytes);
        };
        let style = u8::from(!self.coding.precincts.is_empty())
            | u8::from(self.start_markers) << 1
            | u8::from(self.end_markers) << 2;
        let mut cod = vec![style, self.order as u8];
        cod.extend(self.layers.to_be_bytes());
        cod.push(u8::from(self.component_transform));
        cod.extend(coding_fields(&self.coding));
        segment(marker::COD, &cod);
        segment(
            marker::QCD,
            &step_fields(&self.coding, self, sources[0].precision),
        );
        for (index, source) in sources.iter().enumerate() {
            let coding = self.coding(index);
            if !std::ptr::eq(coding, &self.coding) {
                let mut coc = vec![index as u8, u8::from(!coding.precincts.is_empty())];
                coc.extend(coding_fields(coding));
                segment(marker::COC, &coc);
            }
            if !std::ptr::eq(coding, &self.coding) || source.precision != sources[0].precision {
                let mut qcc = vec![index as u8];
                qcc.extend(step_fields(coding, self, source.precision));
                segment(marker::QCC, &qcc);
            }
            if let Some(&shift) = self.roi.get(index).filter(|&&shift| shift > 0) {
                segment(marker::RGN, &[index as u8, 0, shift]);
            }
        }
        if !self.changes.is_empty() {
            let mut poc = Vec::new();
            for change in &self.changes {
                poc.extend([change.resolutions.0, change.components.0 as u8]);
                poc.extend(change.layers.to_be_bytes());
                // 256 components are written as 0.
                poc.extend([
                    change.resolutions.1,
                    change.components.1 as u8,
                    change.order as u8,
                ]);
            }
            segment(marker::POC, &poc);
        }
        // Their order does not matter.
        if self.seed.is_multiple_of(3) {
            segments.reverse();
        }
        out.extend(segments.concat());
    }
}

/// Encodes an image of `width` × `height` pixels.
pub(crate) fn encode(width: u32, height: u32, sources: &[Source], options: &Options) -> Vec<u8> {
    let (x0, y0) = options.origin;
    let (x1, y1) = (x0 + width, y0 + height);
    let tile = match options.tile {
        (0, _) | (_, 0) => (x1, y1),
        size => size,
    };
    let mut siz = vec![0, 0];
    for value in [
        x1,
        y1,
        x0,
        y0,
        tile.0,
        tile.1,
        options.tile_origin.0,
        options.tile_origin.1,
    ] {
        siz.extend(value.to_be_bytes());
    }
    siz.extend((sources.len() as u16).to_be_bytes());
    for source in sources {
        siz.extend([
            (source.precision - 1) | (u8::from(source.signed) << 7),
            source.xrsiz,
            source.yrsiz,
        ]);
    }
    let mut head = marker::SOC.to_be_bytes().to_vec();
    append_segment(&mut head, marker::SIZ, &siz);
    let mut tile_head = Vec::new();
    if options.in_tile_headers {
        // The main header speaks of something else.
        let other = Options {
            order: Progression::Rlcp,
            layers: 7,
            coding: Coding {
                levels: 1,
                block: (3, 4),
                style: 0,
                reversible: !options.coding.reversible,
                precincts: vec![(3, 3), (4, 5)],
            },
            component_coding: vec![Some(Coding {
                levels: 3,
                block: (5, 2),
                style: 0,
                reversible: options.coding.reversible,
                precincts: Vec::new(),
            })],
            roi: vec![3],
            // These would hold if the tile had none.
            changes: match options.changes.is_empty() {
                true => Vec::new(),
                false => vec![Volume {
                    order: Progression::Cprl,
                    resolutions: (0, 1),
                    components: (0, 1),
                    layers: 1,
                }],
            },
            ..options.clone()
        };
        other.parameters(&mut head, sources);
        options.parameters(&mut tile_head, sources);
        if options.roi.first().is_none_or(|&shift| shift == 0) {
            append_segment(&mut tile_head, marker::RGN, &[0, 0, 0]);
        }
    } else {
        options.parameters(&mut head, sources);
    }
    if options.informative {
        append_segment(&mut head, marker::COM, b"\0\x01a test");
        append_segment(&mut head, marker::CRG, &vec![0; 4 * sources.len()]);
        append_segment(&mut head, marker::TLM, &[0, 0x40, 0, 0, 0, 0]);
        append_segment(&mut tile_head, marker::PLT, &[0, 1, 2, 3]);
        append_segment(&mut tile_head, marker::COM, b"\0\x01another");
    }

    // The packets of every tile, with the geometry the decoder sees.
    let skeleton = skeleton(&head, &tile_head, options, &siz);
    let stream = Codestream::parse(&skeleton).expect("the header is well-formed");
    let parts = stream.tile_parts().expect("the tile-parts are well-formed");
    let mut random = Random::new(options.seed);
    let tiles: Vec<Vec<Packet>> = parts
        .iter()
        .map(|part| {
            let mut params = stream.params.clone();
            stream
                .tile_part(part, &mut params)
                .expect("the tile-part header is well-formed");
            encode_tile(&stream, &params, part.tile, sources, options, &mut random)
        })
        .collect();
    assemble(head, &tile_head, tiles, options)
}

/// A codestream with the headers alone.
fn skeleton(head: &[u8], tile_head: &[u8], options: &Options, siz: &[u8]) -> Vec<u8> {
    let value = |at: usize| {
        u32::from_be_bytes([
            siz[2 + 4 * at],
            siz[3 + 4 * at],
            siz[4 + 4 * at],
            siz[5 + 4 * at],
        ])
    };
    let across = (value(0) - options.tile_origin.0).div_ceil(value(4));
    let down = (value(1) - options.tile_origin.1).div_ceil(value(5));
    let mut out = head.to_vec();
    for tile in 0..across * down {
        out.extend(tile_part(tile, 0, tile_head, &[], false));
    }
    out.extend(marker::EOC.to_be_bytes());
    out
}

/// A tile-part, with the length of its data, or an open end.
fn tile_part(tile: u32, part: usize, head: &[u8], data: &[u8], open: bool) -> Vec<u8> {
    let mut out = Vec::new();
    let length = if open {
        0
    } else {
        (14 + head.len() + data.len()) as u32
    };
    let mut sot = (tile as u16).to_be_bytes().to_vec();
    sot.extend(length.to_be_bytes());
    sot.extend([part as u8, 0]);
    append_segment(&mut out, marker::SOT, &sot);
    out.extend_from_slice(head);
    out.extend(marker::SOD.to_be_bytes());
    out.extend_from_slice(data);
    out
}

/// The samples of `source` in the tile, shifted to be about zero.
fn tile_samples(
    stream: &Codestream,
    source: &Source,
    component: usize,
    tile: &TileComponent,
) -> Vec<i32> {
    let (cx0, cy0, cx1, _) = stream.size.component_bounds(component);
    let stride = (cx1 - cx0) as usize;
    let bounds = tile.bounds();
    let shift = if source.signed {
        0
    } else {
        1 << (source.precision - 1)
    };
    (bounds.y0..bounds.y1)
        .flat_map(|y| (bounds.x0..bounds.x1).map(move |x| (x, y)))
        .map(|(x, y)| source.samples[(y - cy0) as usize * stride + (x - cx0) as usize] - shift)
        .collect()
}

/// Encodes the packets of a tile, in order.
fn encode_tile(
    stream: &Codestream,
    params: &Params,
    index: u32,
    sources: &[Source],
    options: &Options,
    random: &mut Random,
) -> Vec<Packet> {
    let bounds = Rect::of_tile(stream, index);
    let mut tile = Tile::new(stream, params, bounds).expect("the tile is well-formed");
    let grids = tile
        .grids(stream, bounds, 1 << 24)
        .expect("the precincts are well-formed");
    let mut planes: Vec<Vec<i32>> = sources
        .iter()
        .enumerate()
        .map(|(c, source)| tile_samples(stream, source, c, &tile.components[c]))
        .collect();
    let mut floats: Vec<Vec<f64>> = planes
        .iter()
        .map(|plane| plane.iter().map(|&sample| f64::from(sample)).collect())
        .collect();
    if options.component_transform {
        for i in 0..planes[0].len() {
            let [r, g, b] = [planes[0][i], planes[1][i], planes[2][i]];
            planes[0][i] = (r + 2 * g + b).div_euclid(4);
            planes[1][i] = b - g;
            planes[2][i] = r - g;
            let [r, g, b] = [floats[0][i], floats[1][i], floats[2][i]];
            floats[0][i] = 0.299 * r + 0.587 * g + 0.114 * b;
            floats[1][i] = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
            floats[2][i] = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
        }
    }
    // The packers, by component, resolution and precinct.
    let mut packers: Vec<Vec<Vec<Vec<BandPacker>>>> = Vec::new();
    for (c, component) in tile.components.iter().enumerate() {
        let bounds = component.bounds();
        let size = (bounds.width(), bounds.height());
        let at = (i64::from(bounds.x0), i64::from(bounds.y0));
        let count = component.resolutions.len() - 1;
        let coding = options.coding(c);
        if coding.reversible {
            forward::transform(&mut planes[c], size, at, count, forward::reversible);
        } else {
            forward::transform(&mut floats[c], size, at, count, forward::irreversible);
        }
        let shift = options.roi.get(c).copied().unwrap_or(0);
        let mut by_resolution = Vec::new();
        for resolution in &component.resolutions {
            let mut by_precinct = Vec::new();
            for precinct in 0..resolution.precinct_count() {
                let mut bands = Vec::new();
                for (number, band) in resolution.bands.iter().enumerate() {
                    let (wide, blocks) = band_blocks(resolution, number, precinct, size.0, |at| {
                        let value = if coding.reversible {
                            planes[c][at]
                        } else {
                            let value = floats[c][at];
                            let steps = (value.abs() / f64::from(band.step)).floor();
                            steps as i32 * value.signum() as i32
                        };
                        // A region of interest: some coefficients.
                        if shift > 0 && at % 7 < 3 {
                            value << shift
                        } else {
                            value
                        }
                    });
                    bands.push(BandPacker::new(
                        blocks,
                        wide,
                        band.planes,
                        options.layers,
                        random,
                    ));
                }
                by_precinct.push(bands);
            }
            by_resolution.push(by_precinct);
        }
        packers.push(by_resolution);
    }
    // The packets, in order.
    let mut seen = std::collections::HashSet::new();
    let mut packets = Vec::new();
    let mut number = 0u16;
    // What the options say, not what the decoder's parser makes of it.
    let volumes = match options.changes.is_empty() {
        true => vec![Volume {
            order: options.order,
            resolutions: (0, 33),
            components: (0, 256),
            layers: options.layers,
        }],
        false => options.changes.clone(),
    };
    for volume in volumes {
        in_order(&volume, &grids, options.layers, &mut |id: PacketId| {
            if !seen.insert((id.component, id.resolution, id.precinct, id.layer)) {
                return Ok(());
            }
            let bands =
                &mut packers[usize::from(id.component)][usize::from(id.resolution)][id.precinct];
            let mut bits = BitWriter::default();
            let mut body = Vec::new();
            if options.start_markers {
                append_segment(&mut body, marker::SOP, &number.to_be_bytes());
            }
            number = number.wrapping_add(1);
            let layer = id.layer as usize;
            let empty = bands
                .iter()
                .all(|band| band.blocks.iter().all(|block| block.layers[layer] == 0));
            // An empty packet may say so, or say it block by block.
            let mut content = Vec::new();
            if empty && random.once_in(2) {
                bits.bit(0);
            } else {
                bits.bit(1);
                for band in bands {
                    band.write(&mut bits, &mut content, id.layer);
                }
            }
            let mut header = bits.finish();
            if options.end_markers {
                header.extend(marker::EPH.to_be_bytes());
            }
            // What comes before the header stays in the body's place.
            if options.headers == Headers::WithPackets {
                body.extend(&header);
                header.clear();
            }
            body.extend(content);
            packets.push(Packet { header, body });
            Ok(())
        })
        .expect("the packets are in order");
    }
    packets
}

/// The code-blocks of a sub-band in a precinct: how many are in a row, and
/// each encoded. `value` gives the coefficient at an index of the plane,
/// whose rows have `stride`.
fn band_blocks(
    resolution: &Resolution,
    band: usize,
    precinct: usize,
    stride: usize,
    value: impl Fn(usize) -> i32,
) -> (usize, Vec<EncodedBlock>) {
    let (wide, places) = resolution.block_places(band, precinct);
    let blocks = places
        .into_iter()
        .map(|place| {
            let values: Vec<i32> = (place.y..place.y + place.height)
                .flat_map(|y| (place.x..place.x + place.width).map(move |x| y * stride + x))
                .map(&value)
                .collect();
            let kind = resolution.bands[band].band;
            encode_block(&values, place.width, kind, resolution.block_style)
        })
        .collect();
    (wide, blocks)
}

/// Puts the packets of the tiles into tile-parts.
fn assemble(
    mut head: Vec<u8>,
    tile_head: &[u8],
    tiles: Vec<Vec<Packet>>,
    options: &Options,
) -> Vec<u8> {
    // Tile-parts: the tile, its place in the tile, and its packets.
    let mut parts: Vec<(u32, usize, &[Packet])> = Vec::new();
    for (tile, packets) in tiles.iter().enumerate() {
        let size = match options.packets_per_part {
            0 => packets.len().max(1),
            // At most 255 tile-parts.
            size => size.max(packets.len().div_ceil(255)),
        };
        if packets.is_empty() {
            parts.push((tile as u32, 0, &[]));
        }
        for (part, packets) in packets.chunks(size).enumerate() {
            parts.push((tile as u32, part, packets));
        }
    }
    if options.interleave {
        parts.sort_by_key(|(tile, part, _)| (*part, *tile));
    }
    let headers =
        |packets: &[Packet]| -> Vec<u8> { packets.iter().flat_map(|p| p.header.clone()).collect() };
    if options.headers == Headers::Main {
        // Tile-parts may share a segment, and one's headers may go on in the
        // next segment.
        let mut pieces: Vec<Vec<u8>> = vec![Vec::new()];
        let total: usize = tiles.iter().flatten().map(|p| p.header.len() + 4).sum();
        let size = 37 + total / 100;
        for (_, _, packets) in &parts {
            let headers = headers(packets);
            let mut left: &[u8] = &headers;
            let mut lead = (headers.len() as u32).to_be_bytes().to_vec();
            loop {
                let last = pieces.last_mut().expect("there is a piece");
                last.append(&mut lead);
                let (now, later) = left.split_at(left.len().min(size.saturating_sub(last.len())));
                last.extend_from_slice(now);
                left = later;
                if left.is_empty() {
                    break;
                }
                pieces.push(Vec::new());
            }
        }
        assert!(pieces.len() <= 256);
        for (number, piece) in pieces.iter().enumerate() {
            let mut ppm = vec![number as u8];
            ppm.extend_from_slice(piece);
            append_segment(&mut head, marker::PPM, &ppm);
        }
    }
    let count = parts.len();
    for (number, (tile, part, packets)) in parts.into_iter().enumerate() {
        let mut own_head = if part == 0 {
            tile_head.to_vec()
        } else {
            Vec::new()
        };
        if options.headers == Headers::TilePart {
            let headers = headers(packets);
            let size = headers.len().div_ceil(3).max(1);
            let mut pieces: Vec<Vec<u8>> = headers.chunks(size).map(<[u8]>::to_vec).collect();
            if pieces.is_empty() {
                pieces.push(Vec::new());
            }
            // Numbered in the tile-part, or on through those of the tile.
            let first = match options.seed % 2 {
                1 if 3 * part + 3 <= 256 => 3 * part,
                _ => 0,
            };
            pieces.resize(3, Vec::new());
            for (index, piece) in pieces.iter().enumerate().rev() {
                let mut ppt = vec![(first + index) as u8];
                ppt.extend_from_slice(piece);
                append_segment(&mut own_head, marker::PPT, &ppt);
            }
        }
        let data: Vec<u8> = packets.iter().flat_map(|p| p.body.clone()).collect();
        let open = options.open_end && number + 1 == count;
        head.extend(tile_part(tile, part, &own_head, &data, open));
    }
    head.extend(marker::EOC.to_be_bytes());
    head
}
