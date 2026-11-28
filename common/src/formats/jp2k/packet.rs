//! Tier-2 decoding: packet headers (T.800 B.10) and the order packets come
//! in (B.12).

use super::block::{MAX_PLANES, Piece, ends_segment};
use super::codestream::{Progression, Volume, marker};
use super::tile::Resolution;

/// Why a tile's packets cannot be read further.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Stop {
    /// The data ends inside a packet.
    Short,
    /// The data is not what it should be.
    Damaged(String),
}

/// The bits of a packet header: most significant first, and after an 0xFF
/// byte the next holds seven.
struct HeaderBits<'a> {
    data: &'a [u8],
    at: usize,
    last: u8,
    left: u32,
}

impl HeaderBits<'_> {
    fn bit(&mut self) -> Result<u32, Stop> {
        if self.left == 0 {
            let byte = *self.data.get(self.at).ok_or(Stop::Short)?;
            self.at += 1;
            self.left = 8;
            if self.last == 0xFF {
                if byte & 0x80 != 0 {
                    return Err(Stop::Damaged("a marker in a packet header".to_string()));
                }
                self.left = 7;
            }
            self.last = byte;
        }
        self.left -= 1;
        Ok(u32::from(self.last >> self.left) & 1)
    }

    fn bits(&mut self, count: u32) -> Result<u32, Stop> {
        let mut value = 0;
        for _ in 0..count {
            value = value << 1 | self.bit()?;
        }
        Ok(value)
    }

    /// Where the header ends.
    fn finish(mut self) -> Result<usize, Stop> {
        if self.last == 0xFF {
            // The bit stuffed after it is in a byte of its own.
            self.left = 0;
            self.bit()?;
        }
        Ok(self.at)
    }
}

/// A node of a tag tree: its value is `low`, or at least that while it is
/// not known.
#[derive(Debug, Clone, Copy, Default)]
struct Node {
    low: u32,
    known: bool,
}

/// A tag tree (T.800 B.10.2): a two-dimensional array of numbers, coded with
/// the smallest number of every group of four, and so on.
#[derive(Debug, Clone)]
pub(super) struct TagTree {
    /// Where the nodes of each level start and how many are in a row, leaves
    /// first.
    levels: Vec<(usize, usize)>,
    nodes: Vec<Node>,
}

impl TagTree {
    pub fn new(width: usize, height: usize) -> Self {
        let mut levels = Vec::new();
        let (mut width, mut height) = (width, height);
        let mut count = 0;
        while width > 0 && height > 0 {
            levels.push((count, width));
            count += width * height;
            if width == 1 && height == 1 {
                break;
            }
            width = width.div_ceil(2);
            height = height.div_ceil(2);
        }
        Self {
            levels,
            nodes: vec![Node::default(); count],
        }
    }

    /// Whether the number at (`x`, `y`) is less than `threshold`.
    fn decode(
        &mut self,
        bits: &mut HeaderBits,
        x: usize,
        y: usize,
        threshold: u32,
    ) -> Result<bool, Stop> {
        let mut node = Node::default();
        for (level, &(start, width)) in self.levels.iter().enumerate().rev() {
            let low = node.low;
            let index = start + (y >> level) * width + (x >> level);
            let Some(slot) = self.nodes.get_mut(index) else {
                return Err(Stop::Damaged(
                    "a code-block that does not exist".to_string(),
                ));
            };
            if !slot.known {
                slot.low = slot.low.max(low);
                while slot.low < threshold {
                    if bits.bit()? == 1 {
                        slot.known = true;
                        break;
                    }
                    slot.low += 1;
                }
            }
            node = *slot;
        }
        Ok(node.known && node.low < threshold)
    }
}

/// What packet headers have said about a code-block.
#[derive(Debug, Clone, Default)]
pub(super) struct Block {
    /// The compressed data, in order.
    pub pieces: Vec<Piece>,
    /// Bit-planes, from the first that is not all zero.
    pub planes: u32,
    /// Coding passes so far.
    passes: u32,
    /// Bits of the next length (T.800 B.10.7.1).
    length_bits: u32,
    /// Some packet held data of it.
    included: bool,
}

/// The code-blocks of a precinct in one sub-band.
#[derive(Debug, Clone)]
pub(super) struct PrecinctBand {
    pub blocks_wide: usize,
    pub blocks: Vec<Block>,
    inclusion: TagTree,
    zero_planes: TagTree,
}

impl PrecinctBand {
    pub fn new(blocks_wide: usize, blocks_high: usize) -> Self {
        Self {
            blocks_wide,
            blocks: vec![Block::default(); blocks_wide * blocks_high],
            inclusion: TagTree::new(blocks_wide, blocks_high),
            zero_planes: TagTree::new(blocks_wide, blocks_high),
        }
    }
}

/// The number of coding passes of a code-block in a packet (T.800 Table
/// B.4).
fn read_passes(bits: &mut HeaderBits) -> Result<u32, Stop> {
    if bits.bit()? == 0 {
        return Ok(1);
    }
    if bits.bit()? == 0 {
        return Ok(2);
    }
    match bits.bits(2)? {
        3 => {}
        more => return Ok(3 + more),
    }
    match bits.bits(5)? {
        31 => {}
        more => return Ok(6 + more),
    }
    Ok(37 + bits.bits(7)?)
}

/// Some coding passes of a code-block in the packet being read.
struct NewPiece {
    band: usize,
    block: usize,
    passes: u8,
    len: u32,
}

/// Reads the packets of a tile.
pub(super) struct PacketReader<'a> {
    data: &'a [u8],
    at: usize,
    /// Packet headers kept apart from the data, and how much is read.
    packed_headers: Option<(&'a [u8], usize)>,
    /// Every packet header is followed by EPH.
    end_markers: bool,
    new: Vec<NewPiece>,
    /// Code-blocks looked at, and how many may be.
    visits: u64,
    max_visits: u64,
}

impl<'a> PacketReader<'a> {
    /// A reader of `data`, the packets of a tile, which may look at
    /// `max_visits` code-blocks.
    pub fn new(
        data: &'a [u8],
        packed_headers: Option<&'a [u8]>,
        end_markers: bool,
        max_visits: u64,
    ) -> Self {
        Self {
            data,
            at: 0,
            packed_headers: packed_headers.map(|headers| (headers, 0)),
            end_markers,
            new: Vec::new(),
            visits: 0,
            max_visits,
        }
    }

    /// Reads the packet of `layer` of a precinct of `resolution`.
    pub fn read(
        &mut self,
        resolution: &mut Resolution,
        precinct: usize,
        layer: u32,
    ) -> Result<(), Stop> {
        // A start of packet marker segment may precede the packet. (Neither
        // packet headers nor code-block data start like it.)
        if self.data[self.at..].starts_with(&marker::SOP.to_be_bytes()) {
            self.at = self
                .at
                .checked_add(6)
                .filter(|&at| at <= self.data.len())
                .ok_or(Stop::Short)?;
        }
        let (source, start) = self.packed_headers.unwrap_or((self.data, self.at));
        let mut bits = HeaderBits {
            data: source,
            at: start,
            last: 0,
            left: 0,
        };
        self.new.clear();
        if bits.bit()? == 1 {
            self.read_header(&mut bits, resolution, precinct, layer)?;
        }
        let mut end = bits.finish()?;
        if source[end..].starts_with(&marker::EPH.to_be_bytes()) {
            end += 2;
        } else if self.end_markers {
            return Err(if source.len() - end < 2 {
                Stop::Short
            } else {
                Stop::Damaged("a packet header without its end marker".to_string())
            });
        }
        match &mut self.packed_headers {
            Some((_, at)) => *at = end,
            None => self.at = end,
        }

        // The packet's body: all or nothing.
        let mut start = self.at;
        for piece in &self.new {
            start = usize::try_from(piece.len)
                .ok()
                .and_then(|len| start.checked_add(len))
                .filter(|&end| end <= self.data.len())
                .ok_or(Stop::Short)?;
        }
        let bands = resolution.precinct_bands(precinct);
        for piece in &self.new {
            let block = bands
                .get_mut(piece.band)
                .and_then(|band| band.blocks.get_mut(piece.block));
            if let Some(block) = block {
                block.pieces.push(Piece {
                    start: self.at,
                    len: piece.len,
                    passes: piece.passes,
                });
            }
            self.at += piece.len as usize;
        }
        Ok(())
    }

    /// Reads a packet header that is not empty.
    fn read_header(
        &mut self,
        bits: &mut HeaderBits,
        resolution: &mut Resolution,
        precinct: usize,
        layer: u32,
    ) -> Result<(), Stop> {
        resolution
            .make_precinct(precinct, self.data.len())
            .map_err(Stop::Damaged)?;
        let style = resolution.block_style;
        let planes: [u32; 3] =
            std::array::from_fn(|band| resolution.bands.get(band).map_or(0, |band| band.planes));
        let bands = resolution.precinct_bands(precinct);
        for (band_index, (band, planes)) in bands.iter_mut().zip(planes).enumerate() {
            self.visits += band.blocks.len() as u64;
            if self.visits > self.max_visits {
                return Err(Stop::Damaged(
                    "more quality layers than the code-blocks can have".to_string(),
                ));
            }
            for (index, block) in band.blocks.iter_mut().enumerate() {
                let (x, y) = (index % band.blocks_wide, index / band.blocks_wide);
                if block.included {
                    if bits.bit()? == 0 {
                        continue;
                    }
                } else {
                    if !band.inclusion.decode(bits, x, y, layer + 1)? {
                        continue;
                    }
                    let mut zero = 0;
                    while !band.zero_planes.decode(bits, x, y, zero + 1)? {
                        zero += 1;
                        if zero >= planes {
                            break;
                        }
                    }
                    block.planes = planes.saturating_sub(zero);
                    if block.planes == 0 {
                        return Err(Stop::Damaged("a code-block without bit-planes".to_string()));
                    }
                    if block.planes > MAX_PLANES {
                        return Err(Stop::Damaged(format!(
                            "code-blocks of {} bit-planes are not supported",
                            block.planes
                        )));
                    }
                    block.included = true;
                    block.length_bits = 3;
                }
                let mut passes = read_passes(bits)?;
                if block.passes + passes > 3 * block.planes - 2 {
                    return Err(Stop::Damaged(
                        "a code-block with more coding passes than it can have".to_string(),
                    ));
                }
                while bits.bit()? == 1 {
                    block.length_bits += 1;
                }
                while passes > 0 {
                    // The passes in the current codeword segment.
                    let mut count = 1;
                    while count < passes && !ends_segment(style, block.passes + count - 1) {
                        count += 1;
                    }
                    let length_bits = block.length_bits + count.ilog2();
                    if length_bits > 32 {
                        return Err(Stop::Damaged(
                            "a code-block with a length of more than 32 bits".to_string(),
                        ));
                    }
                    self.new.push(NewPiece {
                        band: band_index,
                        block: index,
                        passes: count as u8,
                        len: bits.bits(length_bits)?,
                    });
                    block.passes += count;
                    passes -= count;
                }
            }
        }
        Ok(())
    }
}

/// Where precincts lie along one axis of the reference grid, to put them in
/// order of position.
#[derive(Debug, Clone, Copy)]
pub(super) struct Axis {
    /// Precincts.
    pub count: u32,
    /// Where the first starts, where the second does, and the distance from
    /// there to the next ones.
    first: u64,
    second: u64,
    step: u64,
}

impl Axis {
    /// The precincts of a resolution that reaches from `start` to `end` in
    /// a component with a sample every `distance` on the reference grid, in
    /// a tile that starts at `tile_start`. `down` is the number of times the
    /// resolution is halved; precincts have 2^`size` samples.
    pub fn new(start: u32, end: u32, distance: u8, down: u8, size: u8, tile_start: u32) -> Self {
        let cell = |index: u64| (index << size) << down;
        let index = u64::from(start >> size);
        let distance = u64::from(distance);
        let first = if u64::from(start) == index << size {
            // Precincts whose first sample is this resolution's first lie
            // where that sample does.
            (u64::from(start) << down).saturating_mul(distance)
        } else {
            u64::from(tile_start)
        };
        let count = if start < end {
            (u64::from(end).div_ceil(1 << size) - index) as u32
        } else {
            0
        };
        Self {
            count,
            first,
            second: cell(index + 1).saturating_mul(distance),
            step: cell(1).saturating_mul(distance),
        }
    }

    fn position(&self, index: u32) -> Option<u64> {
        if index >= self.count {
            return None;
        }
        Some(match index.checked_sub(1) {
            None => self.first,
            Some(more) => self.second + u64::from(more) * self.step,
        })
    }
}

/// The precincts of a resolution of a component.
#[derive(Debug, Clone, Copy)]
pub(super) struct Grid {
    pub resolution: u8,
    pub component: u16,
    pub x: Axis,
    pub y: Axis,
}

impl Grid {
    fn precincts(&self) -> usize {
        self.x.count as usize * self.y.count as usize
    }
}

/// Which packet comes next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PacketId {
    pub component: u16,
    pub resolution: u8,
    pub precinct: usize,
    pub layer: u32,
}

impl Grid {
    fn packet(&self, precinct: usize, layer: u32) -> PacketId {
        PacketId {
            component: self.component,
            resolution: self.resolution,
            precinct,
            layer,
        }
    }
}

type Visit<'a> = &'a mut dyn FnMut(PacketId) -> Result<(), Stop>;

/// Calls `visit` with the packets of `volume`, in order. `grids` are the
/// resolutions of the tile (in any order) that have precincts.
pub(super) fn in_order(
    volume: &Volume,
    grids: &[Grid],
    layers: u16,
    visit: Visit,
) -> Result<(), Stop> {
    let mut grids: Vec<Grid> = grids
        .iter()
        .filter(|grid| {
            (volume.components.0..volume.components.1).contains(&grid.component)
                && (volume.resolutions.0..volume.resolutions.1).contains(&grid.resolution)
                && grid.precincts() > 0
        })
        .copied()
        .collect();
    if grids.is_empty() {
        return Ok(());
    }
    let layers = u32::from(volume.layers.min(layers));
    let each = |grids: &[Grid], layer: u32, visit: Visit| {
        for grid in grids {
            for precinct in 0..grid.precincts() {
                visit(grid.packet(precinct, layer))?;
            }
        }
        Ok(())
    };
    let by_resolution = |grid: &Grid| (u16::from(grid.resolution), grid.component);
    let by_component = |grid: &Grid| (grid.component, u16::from(grid.resolution));
    match volume.order {
        Progression::Lrcp => {
            grids.sort_by_key(by_resolution);
            for layer in 0..layers {
                each(&grids, layer, visit)?;
            }
        }
        Progression::Rlcp => {
            grids.sort_by_key(by_resolution);
            for grids in grids.chunk_by(|a, b| a.resolution == b.resolution) {
                for layer in 0..layers {
                    each(grids, layer, visit)?;
                }
            }
        }
        Progression::Rpcl => {
            grids.sort_by_key(by_resolution);
            for grids in grids.chunk_by(|a, b| a.resolution == b.resolution) {
                by_position(grids, layers, visit)?;
            }
        }
        Progression::Pcrl => {
            grids.sort_by_key(by_component);
            by_position(&grids, layers, visit)?;
        }
        Progression::Cprl => {
            grids.sort_by_key(by_component);
            for grids in grids.chunk_by(|a, b| a.component == b.component) {
                by_position(grids, layers, visit)?;
            }
        }
    }
    Ok(())
}

/// Calls `visit` with the packets of the precincts of `grids` by where the
/// precincts lie: row by row, in a row from left to right, and at one place
/// in the order of `grids`.
fn by_position(grids: &[Grid], layers: u32, visit: Visit) -> Result<(), Stop> {
    let mut rows = vec![0; grids.len()];
    let mut columns = vec![0; grids.len()];
    while let Some(y) = grids
        .iter()
        .zip(&rows)
        .filter_map(|(grid, &row)| grid.y.position(row))
        .min()
    {
        let here = |grid: &Grid, row: u32| grid.y.position(row) == Some(y);
        columns.fill(0);
        while let Some(x) = grids
            .iter()
            .zip(&rows)
            .zip(&columns)
            .filter(|((grid, row), _)| here(grid, **row))
            .filter_map(|((grid, _), &column)| grid.x.position(column))
            .min()
        {
            for ((grid, &row), column) in grids.iter().zip(&rows).zip(&mut columns) {
                if here(grid, row) && grid.x.position(*column) == Some(x) {
                    let precinct = row as usize * grid.x.count as usize + *column as usize;
                    for layer in 0..layers {
                        visit(grid.packet(precinct, layer))?;
                    }
                    *column += 1;
                }
            }
        }
        for (grid, row) in grids.iter().zip(&mut rows) {
            if here(grid, *row) {
                *row += 1;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::encode::{BitWriter, Random, TagTreeWriter};
    use super::*;

    fn header_bits(data: &[u8]) -> HeaderBits<'_> {
        HeaderBits {
            data,
            at: 0,
            last: 0,
            left: 0,
        }
    }

    #[test]
    fn bits_are_unstuffed() {
        let mut random = Random::new(1);
        let bits: Vec<u32> = (0..4000)
            .map(|i| u32::from(i % 3 < 2 || random.below(4) > 0))
            .collect();
        let mut writer = BitWriter::default();
        for &bit in &bits {
            writer.bit(bit);
        }
        let bytes = writer.finish();
        assert!(bytes.windows(2).any(|pair| pair[0] == 0xFF));
        let mut reader = header_bits(&bytes);
        for &bit in &bits {
            assert_eq!(reader.bit(), Ok(bit));
        }
        assert_eq!(reader.finish(), Ok(bytes.len()));
        // A header that ends in 0xFF takes the byte after it along.
        let mut reader = header_bits(&[0xFF, 0x00, 0x12]);
        assert_eq!(reader.bits(8), Ok(0xFF));
        assert_eq!(reader.finish(), Ok(2));
        let mut reader = header_bits(&[0xFF]);
        assert_eq!(reader.bits(8), Ok(0xFF));
        assert_eq!(reader.finish(), Err(Stop::Short));
        let mut reader = header_bits(&[0xFF, 0x91]);
        assert_eq!(reader.bits(8), Ok(0xFF));
        assert!(matches!(reader.bit(), Err(Stop::Damaged(_))));
    }

    #[test]
    fn tag_trees_decode_what_was_coded() {
        let mut random = Random::new(7);
        for (width, height) in [(1, 1), (2, 1), (1, 5), (6, 3), (16, 16), (9, 17)] {
            let leaves: Vec<u32> = (0..width * height).map(|_| random.below(7)).collect();
            let mut writer = TagTreeWriter::new(width, &leaves);
            let mut bits = BitWriter::default();
            let order: Vec<(usize, u32)> = (1..9)
                .flat_map(|threshold| (0..leaves.len()).map(move |leaf| (leaf, threshold)))
                .collect();
            for &(leaf, threshold) in &order {
                writer.write(&mut bits, leaf % width, leaf / width, threshold);
            }
            let bytes = bits.finish();
            let mut tree = TagTree::new(width, height);
            let mut bits = header_bits(&bytes);
            for &(leaf, threshold) in &order {
                let less = tree.decode(&mut bits, leaf % width, leaf / width, threshold);
                assert_eq!(less, Ok(leaves[leaf] < threshold), "{width} × {height}");
            }
            assert_eq!(bits.finish(), Ok(bytes.len()));
        }
        // Trees without leaves, or asked for one that does not exist.
        let mut empty = TagTree::new(0, 3);
        assert!(empty.decode(&mut header_bits(&[0xFF, 0]), 0, 0, 1).is_ok());
        let mut tree = TagTree::new(2, 2);
        assert!(tree.decode(&mut header_bits(&[0x7F]), 9, 9, 1).is_err());
    }

    #[test]
    fn numbers_of_coding_passes_are_read() {
        // T.800 Table B.4.
        for (passes, code) in [
            (1, "0"),
            (2, "10"),
            (3, "1100"),
            (5, "1110"),
            (6, "111100000"),
            (36, "111111110"),
            (37, "1111111110000000"),
            (164, "1111111111111111"),
        ] {
            let mut writer = BitWriter::default();
            for bit in code.bytes() {
                writer.bit(u32::from(bit - b'0'));
            }
            let bytes = writer.finish();
            assert_eq!(read_passes(&mut header_bits(&bytes)), Ok(passes));
        }
    }

    /// A tile-component, for [`by_definition`].
    struct Geometry {
        dx: u8,
        dy: u8,
        levels: u8,
        /// log2 of the precinct sizes, by resolution.
        precincts: Vec<(u8, u8)>,
    }

    /// A tile: x0, y0, x1, y1.
    type Bounds = (u32, u32, u32, u32);

    impl Geometry {
        /// The bounds of a resolution, and its precincts across and down
        /// (T.800 B.5, B.6).
        fn resolution(&self, (x0, y0, x1, y1): Bounds, resolution: u8) -> (Bounds, u32, u32) {
            let down = 1u32 << (self.levels - resolution);
            let reduce = |value: u32, distance: u8| value.div_ceil(distance.into()).div_ceil(down);
            let bounds = (
                reduce(x0, self.dx),
                reduce(y0, self.dy),
                reduce(x1, self.dx),
                reduce(y1, self.dy),
            );
            let (width, height) = self.precincts[usize::from(resolution)];
            let count = |start: u32, end: u32, size: u8| {
                if end > start {
                    end.div_ceil(1 << size) - (start >> size)
                } else {
                    0
                }
            };
            (
                bounds,
                count(bounds.0, bounds.2, width),
                count(bounds.1, bounds.3, height),
            )
        }

        /// The precinct whose packets are due at (`x`, `y`) (T.800 B.12.1.3
        /// to B.12.1.5 and equation B-20).
        fn due(&self, tile: Bounds, resolution: u8, x: u32, y: u32) -> Option<usize> {
            let (bounds, wide, high) = self.resolution(tile, resolution);
            if wide == 0 || high == 0 {
                return None;
            }
            let down = self.levels - resolution;
            let (width, height) = self.precincts[usize::from(resolution)];
            let starts = |at: u32, tile_start: u32, distance: u8, size: u8, start: u32| {
                at.is_multiple_of(u32::from(distance) << (size + down))
                    || (at == tile_start && !(start << down).is_multiple_of(1 << (size + down)))
            };
            if !starts(x, tile.0, self.dx, width, bounds.0)
                || !starts(y, tile.1, self.dy, height, bounds.1)
            {
                return None;
            }
            let index = |at: u32, distance: u8, size: u8, start: u32| {
                (at.div_ceil(u32::from(distance) << down) >> size) - (start >> size)
            };
            let column = index(x, self.dx, width, bounds.0);
            let row = index(y, self.dy, height, bounds.1);
            Some((row * wide + column) as usize)
        }
    }

    /// The packets of a volume in order, following the definitions (T.800
    /// B.12.1) step by step.
    fn by_definition(
        volume: &Volume,
        parts: &[Geometry],
        tile: Bounds,
        layers: u16,
    ) -> Vec<PacketId> {
        let layers = u32::from(volume.layers.min(layers));
        let components =
            || (volume.components.0..volume.components.1).filter(|c| usize::from(*c) < parts.len());
        let resolutions = || volume.resolutions.0..volume.resolutions.1;
        let exists = |c: u16, r: u8| r <= parts[usize::from(c)].levels;
        let count = |c: u16, r: u8| {
            let (_, wide, high) = parts[usize::from(c)].resolution(tile, r);
            (wide * high) as usize
        };
        let due = |c: u16, r: u8, x: u32, y: u32| parts[usize::from(c)].due(tile, r, x, y);
        let id = |component: u16, resolution: u8, precinct: usize, layer: u32| PacketId {
            component,
            resolution,
            precinct,
            layer,
        };
        let mut out = Vec::new();
        let places = || (tile.1..tile.3).flat_map(|y| (tile.0..tile.2).map(move |x| (x, y)));
        match volume.order {
            Progression::Lrcp => {
                for l in 0..layers {
                    for r in resolutions() {
                        for c in components().filter(|&c| exists(c, r)) {
                            out.extend((0..count(c, r)).map(|k| id(c, r, k, l)));
                        }
                    }
                }
            }
            Progression::Rlcp => {
                for r in resolutions() {
                    for l in 0..layers {
                        for c in components().filter(|&c| exists(c, r)) {
                            out.extend((0..count(c, r)).map(|k| id(c, r, k, l)));
                        }
                    }
                }
            }
            Progression::Rpcl => {
                for r in resolutions() {
                    for (x, y) in places() {
                        for c in components().filter(|&c| exists(c, r)) {
                            if let Some(k) = due(c, r, x, y) {
                                out.extend((0..layers).map(|l| id(c, r, k, l)));
                            }
                        }
                    }
                }
            }
            Progression::Pcrl => {
                for (x, y) in places() {
                    for c in components() {
                        for r in resolutions().filter(|&r| exists(c, r)) {
                            if let Some(k) = due(c, r, x, y) {
                                out.extend((0..layers).map(|l| id(c, r, k, l)));
                            }
                        }
                    }
                }
            }
            Progression::Cprl => {
                for c in components() {
                    for (x, y) in places() {
                        for r in resolutions().filter(|&r| exists(c, r)) {
                            if let Some(k) = due(c, r, x, y) {
                                out.extend((0..layers).map(|l| id(c, r, k, l)));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn packets_come_in_the_order_the_standard_defines() {
        let mut random = Random::new(99);
        let mut packets = 0;
        for case in 0..600 {
            let mut up_to = |below: u32| random.below(below);
            let (x0, y0) = (up_to(40), up_to(40));
            let tile = (x0, y0, x0 + 1 + up_to(60), y0 + 1 + up_to(60));
            let parts: Vec<Geometry> = (0..1 + up_to(3))
                .map(|_| {
                    let levels = up_to(4) as u8;
                    Geometry {
                        dx: 1 + up_to(4) as u8,
                        dy: 1 + up_to(4) as u8,
                        levels,
                        precincts: (0..=levels)
                            .map(|resolution| {
                                let least = u32::from(resolution > 0);
                                let mut size = || (least + up_to(5)) as u8;
                                (size(), size())
                            })
                            .collect(),
                    }
                })
                .collect();
            let order = [
                Progression::Lrcp,
                Progression::Rlcp,
                Progression::Rpcl,
                Progression::Pcrl,
                Progression::Cprl,
            ][case % 5];
            let layers = 1 + up_to(3) as u16;
            let all = Volume {
                order,
                resolutions: (0, 33),
                components: (0, 8),
                layers,
            };
            let some = Volume {
                order,
                resolutions: (up_to(2) as u8, 2 + up_to(3) as u8),
                components: (up_to(2) as u16, 2 + up_to(2) as u16),
                layers: 1 + up_to(4) as u16,
            };
            let mut grids = Vec::new();
            for (component, part) in parts.iter().enumerate() {
                for resolution in 0..=part.levels {
                    let (bounds, _, _) = part.resolution(tile, resolution);
                    let down = part.levels - resolution;
                    let (width, height) = part.precincts[usize::from(resolution)];
                    grids.push(Grid {
                        resolution,
                        component: component as u16,
                        x: Axis::new(bounds.0, bounds.2, part.dx, down, width, tile.0),
                        y: Axis::new(bounds.1, bounds.3, part.dy, down, height, tile.1),
                    });
                }
            }
            for volume in [all, some] {
                let mut found = Vec::new();
                in_order(&volume, &grids, layers, &mut |id| {
                    found.push(id);
                    Ok(())
                })
                .unwrap();
                let expected = by_definition(&volume, &parts, tile, layers);
                assert_eq!(found, expected, "{volume:?} of {tile:?}");
                packets += found.len();
            }
        }
        assert!(packets > 10_000, "{packets}");
    }

    #[test]
    fn a_visit_that_fails_ends_the_order() {
        let axis = Axis::new(0, 100, 1, 0, 3, 0);
        let grid = Grid {
            resolution: 0,
            component: 0,
            x: axis,
            y: axis,
        };
        for order in [Progression::Lrcp, Progression::Rpcl, Progression::Cprl] {
            let volume = Volume {
                order,
                resolutions: (0, 1),
                components: (0, 1),
                layers: 9,
            };
            let mut visits = 0;
            let result = in_order(&volume, &[grid], 9, &mut |_| {
                visits += 1;
                if visits == 5 {
                    Err(Stop::Short)
                } else {
                    Ok(())
                }
            });
            assert_eq!((result, visits), (Err(Stop::Short), 5));
        }
    }
}
