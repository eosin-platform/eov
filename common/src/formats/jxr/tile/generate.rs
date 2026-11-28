//! Random images for the tests: valid codestreams whose headers use any of
//! the features of the format (also those encoders rarely write, such as
//! quantization parameters that change from tile to tile and from
//! macroblock to macroblock), and whose coefficients are random.
//!
//! Almost any bits are valid coefficient data. So a macroblock is made by
//! reading one from random bits, until one is read without an error and
//! its coefficients are not too large: the bits it took are its data. What
//! comes out is checked against the reference decoder (see the tests).

use super::*;
use crate::formats::jxr::header::Output;

/// What an image is like.
#[derive(Debug, Clone)]
pub(in crate::formats::jxr) struct Spec {
    pub width: u32,
    pub height: u32,
    /// Top, left, bottom and right.
    pub margins: Option<[u32; 4]>,
    /// Macroblock columns and rows of all tiles but the last.
    pub columns: Vec<usize>,
    pub rows: Vec<usize>,
    /// Sizes have 32 bits.
    pub long: bool,
    pub hard: bool,
    pub frequency: bool,
    pub overlap: u32,
    /// The most flexbits a tile is trimmed by.
    pub trim: Option<u32>,
    pub output: Output,
    pub depth: u32,
    pub shift: u32,
    pub internal: Internal,
    pub scaled: bool,
    pub bands: usize,
    /// Whether the alpha plane is scaled, and its bands, if there is one.
    pub alpha: Option<(bool, usize)>,
    /// The bands whose parameters are the same for the whole plane.
    pub uniform: [bool; 3],
    /// The largest quantization parameter.
    pub quant: u32,
    /// Lengths and offsets are sometimes written longer than needed.
    pub long_offsets: bool,
}

/// Random numbers (xorshift).
#[derive(Debug, Clone)]
pub(in crate::formats::jxr) struct Random(u64);

impl Random {
    pub(in crate::formats::jxr) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub(in crate::formats::jxr) fn word(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A number below `end`.
    pub(in crate::formats::jxr) fn below(&mut self, end: u64) -> u64 {
        (self.word() >> 11) % end.max(1)
    }

    pub(in crate::formats::jxr) fn flag(&mut self) -> bool {
        self.below(2) == 1
    }

    pub(in crate::formats::jxr) fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u64) as usize]
    }

    /// Bytes whose bits are 1 with a probability of `eighths` eighths.
    fn bytes(&mut self, count: usize, eighths: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(count + 8);
        while out.len() < count {
            let (a, b, c) = (self.word(), self.word(), self.word());
            let word = match eighths {
                2 => a & b,
                3 => a & (b | c),
                5 => a | (b & c),
                6 => a | b,
                _ => a,
            };
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.truncate(count);
        out
    }
}

impl Spec {
    /// A random image of at most `most` macroblocks across and down.
    pub(in crate::formats::jxr) fn random(random: &mut Random, most: u64) -> Self {
        let internal = random.pick(&[
            Internal::YOnly,
            Internal::YOnly,
            Internal::Yuv420,
            Internal::Yuv422,
            Internal::Yuv444,
            Internal::Yuv444,
        ]);
        let output = match internal {
            Internal::YOnly => random.pick(&[Output::Gray, Output::Gray, Output::Rgb]),
            _ => Output::Rgb,
        };
        let overlap = random.below(3) as u32;
        let subsampled = matches!(internal, Internal::Yuv420 | Internal::Yuv422);
        let least = if subsampled && overlap == 2 { 2 } else { 1 };
        let size = |random: &mut Random, least: u64| least.max(1 + random.below(most)) as usize;
        let (across, down) = (size(random, least), size(random, 1));
        let hard = random.flag();
        let split = |random: &mut Random, total: usize, least: usize| -> Vec<usize> {
            let mut sizes = Vec::new();
            let mut left = total;
            while left >= 2 * least && random.below(3) > 0 {
                let size = least + random.below((left - 2 * least + 1) as u64) as usize;
                sizes.push(size);
                left -= size;
            }
            sizes
        };
        let narrowest = if hard { least as usize } else { 1 };
        let columns = split(random, across, narrowest);
        let rows = split(random, down, 1);
        let (mut width, mut height) = (across as u32 * 16, down as u32 * 16);
        let even = if subsampled { 2 } else { 1 };
        let margins = (random.below(4) == 0).then(|| {
            let mut margin = |size: &mut u32| {
                let least = if size.is_multiple_of(2) { 2 } else { 1 };
                let margin = (random.below(40) as u32).min(size.saturating_sub(least));
                let margin = margin - margin % even;
                *size -= margin;
                margin
            };
            [
                margin(&mut height),
                margin(&mut width),
                margin(&mut height),
                margin(&mut width),
            ]
        });
        if margins.is_none() {
            width -= random.below(16) as u32;
            height -= random.below(16) as u32;
        }
        let depth = random.pick(&[8, 16]);
        let bands = random.pick(&[1, 2, 3, 4, 4, 4, 4]);
        Self {
            width,
            height,
            margins,
            columns,
            rows,
            long: random.below(4) == 0,
            hard,
            frequency: random.flag(),
            overlap,
            trim: (random.below(3) == 0).then(|| random.below(16) as u32),
            output,
            depth,
            shift: if depth == 16 && random.below(4) == 0 {
                random.below(5) as u32
            } else {
                0
            },
            internal,
            scaled: random.flag(),
            bands,
            alpha: (random.below(6) == 0)
                .then(|| (random.flag(), 1 + random.below(bands as u64) as usize)),
            uniform: [(); 3].map(|()| random.below(3) == 0),
            quant: random.pick(&[0, 1, 20, 60, 100]),
            long_offsets: random.below(4) == 0,
        }
    }

    fn header(&self, random: &mut Random) -> (Bits, Vec<Plane>) {
        let mut bits = Bits::default();
        for byte in *b"WMPHOTO\0" {
            bits.push(8, byte.into());
        }
        bits.push(4, 1);
        bits.push(1, self.hard.into());
        bits.push(3, 1);
        let tiling = !self.columns.is_empty() || !self.rows.is_empty();
        bits.push(1, tiling.into());
        bits.push(1, self.frequency.into());
        bits.push(3, random.below(8));
        bits.push(1, (self.frequency || tiling || random.flag()).into());
        bits.push(2, self.overlap.into());
        bits.push(1, (!self.long).into());
        bits.push(1, 1);
        bits.push(1, self.margins.is_some().into());
        bits.push(1, self.trim.is_some().into());
        bits.push(3, 0);
        bits.push(1, self.alpha.is_some().into());
        bits.push(4, if self.output == Output::Gray { 0 } else { 7 });
        bits.push(4, if self.depth == 8 { 1 } else { 2 });
        let size = if self.long { 32 } else { 16 };
        bits.push(size, u64::from(self.width - 1));
        bits.push(size, u64::from(self.height - 1));
        if tiling {
            bits.push(12, self.columns.len() as u64);
            bits.push(12, self.rows.len() as u64);
            for tile in self.columns.iter().chain(&self.rows) {
                bits.push(if self.long { 16 } else { 8 }, *tile as u64);
            }
        }
        for margin in self.margins.iter().flatten() {
            bits.push(6, u64::from(*margin));
        }
        let mut planes =
            vec![self.plane(random, &mut bits, self.internal, self.scaled, self.bands)];
        if let Some((scaled, bands)) = self.alpha {
            planes.push(self.plane(random, &mut bits, Internal::YOnly, scaled, bands));
        }
        (bits, planes)
    }

    fn plane(
        &self,
        random: &mut Random,
        bits: &mut Bits,
        internal: Internal,
        scaled: bool,
        bands: usize,
    ) -> Plane {
        bits.push(
            3,
            match internal {
                Internal::YOnly => 0,
                Internal::Yuv420 => 1,
                Internal::Yuv422 => 2,
                Internal::Yuv444 => 3,
            },
        );
        bits.push(1, scaled.into());
        bits.push(4, 4 - bands as u64);
        if internal != Internal::YOnly {
            bits.push(8, 0);
        }
        if self.depth == 16 {
            bits.push(8, self.shift.into());
        }
        let mut plane = Plane {
            internal,
            scaled,
            bands,
            shift: self.shift,
            dc: None,
            lp: None,
            hp: None,
        };
        for (band, quant) in [&mut plane.dc, &mut plane.lp, &mut plane.hp]
            .into_iter()
            .enumerate()
            .take(bands.min(3))
        {
            if band > 0 {
                bits.push(1, 0);
            }
            bits.push(1, self.uniform[band].into());
            if self.uniform[band] {
                *quant = Some(self.quant(random, bits, internal));
            }
        }
        bits.align();
        plane
    }

    /// A set of quantization parameters.
    fn quant(&self, random: &mut Random, bits: &mut Bits, internal: Internal) -> Quant {
        let mut next = || random.below(u64::from(self.quant) + 1);
        let (a, b, c) = (next(), next(), next());
        let mode = match internal {
            Internal::YOnly => 0,
            _ => {
                let mode = random.below(3);
                bits.push(2, mode);
                mode
            }
        };
        let (written, quant) = match mode {
            0 => (vec![a], [a, a, a]),
            1 => (vec![a, b], [a, b, b]),
            _ => (vec![a, b, c], [a, b, c]),
        };
        for parameter in written {
            bits.push(8, parameter);
        }
        quant.map(|parameter| parameter as u8)
    }

    /// The packets of a tile of `columns` × `rows` macroblocks; `None` for
    /// one left out.
    fn tile(
        &self,
        random: &mut Random,
        planes: &[Plane],
        columns: usize,
        rows: usize,
    ) -> Vec<Option<Vec<u8>>> {
        let count = if self.frequency { self.bands } else { 1 };
        let mut states: Vec<PlaneTile> = planes
            .iter()
            .map(|plane| PlaneTile::new(plane, columns))
            .collect();
        let mut packets = vec![Bits::default(); count];
        let trim = self
            .trim
            .map(|trim| random.below(u64::from(trim) + 1) as u32);
        for (index, packet) in packets.iter_mut().enumerate() {
            packet.push(24, 1);
            packet.push(8, random.below(256));
            if let Some(trim) = trim.filter(|_| !self.frequency || index == FLEX) {
                packet.push(4, trim.into());
            }
            for state in &mut states {
                for band in [DC, LP, HP] {
                    if band < state.plane.bands && (!self.frequency || band == index) {
                        self.tile_header(random, packet, state, band);
                    }
                }
            }
        }
        let header_bits: Vec<usize> = packets.iter().map(|packet| packet.length).collect();
        // Far from what overflows, and from what the reference decoder
        // holds in 16 bits.
        let limit = 1u32 << if self.depth == 8 { 17 } else { 21 };
        for row in 0..rows {
            let mut corners = vec![[0i32; MAX_COMPONENTS]; planes.len()];
            for x in 0..columns {
                for (state, corner) in states.iter_mut().zip(&mut corners) {
                    let components = state.plane.internal.components();
                    let saved = (state.neighbours[x].clone(), *corner);
                    let before = state.clone();
                    let mut attempts = 0;
                    loop {
                        attempts += 1;
                        assert!(attempts < 100_000, "no macroblock: {self:?}");
                        // The more attempts fail, the fewer bits are set:
                        // zeros are blocks without coefficients.
                        let eighths = match attempts {
                            ..50 => random.pick(&[3, 4, 4, 5]),
                            _ => random.pick(&[2, 3, 4, 5, 6]),
                        };
                        let data: Vec<Vec<u8>> =
                            (0..count).map(|_| random.bytes(6000, eighths)).collect();
                        let mut readers = Readers {
                            readers: data.iter().map(|data| BitReader::new(data)).collect(),
                        };
                        let mut low = vec![0; components * LOW];
                        let mut high = vec![0; components * HIGH];
                        let read = state.macroblock(
                            &mut readers,
                            trim.unwrap_or(0),
                            x,
                            row == 0,
                            corner,
                            &mut low,
                            &mut high,
                        );
                        let small = low
                            .iter()
                            .chain(&high)
                            .all(|value| value.unsigned_abs() < limit);
                        if read.is_ok() && !readers.overrun() && small {
                            for ((packet, reader), data) in
                                packets.iter_mut().zip(&readers.readers).zip(&data)
                            {
                                packet.copy(data, reader.position());
                            }
                            break;
                        }
                        state.clone_from(&before);
                        (state.neighbours[x], *corner) = saved.clone();
                    }
                }
            }
        }
        packets
            .into_iter()
            .enumerate()
            .map(|(index, mut packet)| {
                let empty = index == FLEX && trim.is_none() && packet.length == header_bits[index];
                packet.align();
                (!empty || random.flag()).then_some(packet.bytes)
            })
            .collect()
    }

    /// TILE_HEADER_DC( ), TILE_HEADER_LOWPASS( ) or
    /// TILE_HEADER_HIGHPASS( ), also read into `state`.
    fn tile_header(
        &self,
        random: &mut Random,
        packet: &mut Bits,
        state: &mut PlaneTile,
        band: usize,
    ) {
        let plane = state.plane;
        let mut bits = Bits::default();
        if !self.uniform[band] {
            let follow = band > DC && random.below(3) == 0;
            if band > DC {
                bits.push(1, follow.into());
            }
            if !follow {
                let sets = match band {
                    DC => 1,
                    _ => {
                        let sets = random.pick(&[1, 1, 2, 3, 4, 5, 9, 16]);
                        bits.push(4, sets - 1);
                        sets
                    }
                };
                for _ in 0..sets {
                    self.quant(random, &mut bits, plane.internal);
                }
            }
        }
        state
            .read_header(&mut BitReader::new(&bits.bytes), band)
            .expect("a valid header");
        packet.copy(&bits.bytes, bits.length);
    }

    /// The image as a JPEG XR file.
    pub(in crate::formats::jxr) fn generate(&self, seed: u64) -> Vec<u8> {
        let mut random = Random::new(seed);
        let (mut bits, planes) = self.header(&mut random);
        let index_table = bits.bytes[9] >> 2 & 1 == 1;
        let ends = |sizes: &[usize], size: u32, margins: u32| -> Vec<usize> {
            let total = (size + margins).div_ceil(16) as usize;
            let mut sizes = sizes.to_vec();
            sizes.push(total - sizes.iter().sum::<usize>());
            sizes
        };
        let [top, left, bottom, right] = self.margins.unwrap_or_default();
        let columns = ends(&self.columns, self.width, left + right);
        let rows = ends(&self.rows, self.height, top + bottom);
        let mut packets = Vec::new();
        for rows in &rows {
            for columns in &columns {
                packets.extend(self.tile(&mut random, &planes, *columns, *rows));
            }
        }
        // The packets in any order, with other bytes between them.
        let mut order: Vec<usize> = (0..packets.len()).collect();
        if index_table && self.long_offsets {
            for i in (1..order.len()).rev() {
                order.swap(i, random.below(i as u64 + 1) as usize);
            }
        }
        let mut body = Vec::new();
        let mut offsets = vec![None; packets.len()];
        for index in order {
            if let Some(packet) = &packets[index] {
                if index_table && self.long_offsets {
                    let filler = random.below(5) as usize;
                    body.extend(random.bytes(filler, 4));
                }
                offsets[index] = Some(body.len() as u64);
                body.extend_from_slice(packet);
            }
        }
        if index_table {
            bits.push(16, 1);
            for offset in offsets {
                match offset {
                    None => bits.push(8, 0xFF),
                    Some(offset) if offset < 0xFB00 && !(self.long_offsets && random.flag()) => {
                        bits.push(16, offset)
                    }
                    Some(offset) => {
                        bits.push(8, 0xFB);
                        bits.push(32, offset);
                    }
                }
            }
        }
        match random.below(3) {
            0 => bits.push(8, 0xFF),
            1 => bits.push(16, 0),
            _ => {
                // A profile and a level.
                bits.push(16, 4);
                for byte in [66, 128, 0, 1] {
                    bits.push(8, byte);
                }
            }
        }
        let mut codestream = bits.bytes;
        codestream.extend_from_slice(&body);
        file(self, &codestream)
    }
}

/// `codestream` in the tag-based file format.
fn file(spec: &Spec, codestream: &[u8]) -> Vec<u8> {
    const TAGS: u32 = 5;
    let pixel_format = match (spec.output, spec.depth, spec.alpha.is_some()) {
        (Output::Gray, 8, _) => 0x08,
        (Output::Gray, _, _) => 0x0B,
        (Output::Rgb, 8, false) => 0x0D,
        (Output::Rgb, 8, true) => 0x0F,
        (Output::Rgb, _, false) => 0x15,
        (Output::Rgb, _, true) => 0x16,
    };
    let after = 8 + 2 + TAGS * 12 + 4;
    let mut out = vec![b'I', b'I', 0xBC, 1];
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(TAGS as u16).to_le_bytes());
    let tags = [
        (0xBC01u16, 1u16, 16u32, after),
        (0xBC80, 4, 1, spec.width),
        (0xBC81, 4, 1, spec.height),
        (0xBCC0, 4, 1, after + 16),
        (0xBCC1, 4, 1, codestream.len() as u32),
    ];
    for (tag, kind, count, value) in tags {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&[
        0x24,
        0xC3,
        0xDD,
        0x6F,
        0x03,
        0x4E,
        0xFE,
        0x4B,
        0xB1,
        0x85,
        0x3D,
        0x77,
        0x76,
        0x8D,
        0xC9,
        pixel_format,
    ]);
    out.extend_from_slice(codestream);
    out
}

/// Bits being written, most significant first.
#[derive(Debug, Clone, Default)]
struct Bits {
    bytes: Vec<u8>,
    length: usize,
}

impl Bits {
    fn push(&mut self, count: u32, value: u64) {
        for bit in (0..count).rev() {
            if self.length.is_multiple_of(8) {
                self.bytes.push(0);
            }
            if value >> bit & 1 == 1 {
                let last = self.bytes.len() - 1;
                self.bytes[last] |= 0x80 >> (self.length % 8);
            }
            self.length += 1;
        }
    }

    fn copy(&mut self, from: &[u8], count: usize) {
        for bit in 0..count {
            self.push(1, u64::from(from[bit / 8] >> (7 - bit % 8) & 1));
        }
    }

    fn align(&mut self) {
        while !self.length.is_multiple_of(8) {
            self.push(1, 0);
        }
    }
}
