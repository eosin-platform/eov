//! The macroblocks of a tile: parsing (T.832 8.7), coefficient prediction
//! (9.6) and dequantization (9.8).
//!
//! A tile's data is one packet with everything of a macroblock together
//! (spatial mode), or one packet for each frequency band (frequency mode).
//! The bands keep separate statistics, so reading them macroblock by
//! macroblock from four packets is the same as reading a packet after the
//! other; here both modes are one, with one or four readers.

use super::JxrError;
use super::bits::BitReader;
use super::header::{Headers, Internal, MAX_COMPONENTS, Packets, Plane, Quant, read_quant};
use super::vlc::{self, AbsLevel, FirstIndex, NextIndex, Num5, Num9};

#[cfg(test)]
pub(super) mod generate;

/// The frequency bands, as indices.
const DC: usize = 0;
const LP: usize = 1;
const HP: usize = 2;
const FLEX: usize = 3;

/// Statistics of luma and of both chroma components.
const LUMA: usize = 0;
const CHROMA: usize = 1;

/// Values of a macroblock's component that the first level transform works
/// on (the DC and the lowpass coefficients), and all its coefficients.
pub(super) const LOW: usize = 16;
pub(super) const HIGH: usize = 256;

/// Coefficients are read column by column.
const TRANSPOSED: [usize; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

/// The raster position of each block in the order blocks are coded in:
/// by groups of 2 × 2.
const BLOCK_ORDER: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// Most bytes that may be left of a packet when its tile is read.
/// Microsoft's encoders leave none. The standard allows other bytes between
/// packets: a few, as of an encoder that starts them at whole words, are
/// not taken for damage.
const MAX_LEFT_OVER: usize = 8;

/// What is wrong with a macroblock.
type Damage = &'static str;

const RUN_TOO_LONG: Damage = "a run of zeros leaves its block";

/// Adaptive coefficient normalization (the Model structure, 5.5.6): how
/// many low bits of a band's coefficients are coded plainly.
#[derive(Debug, Clone)]
struct Model {
    state: [i32; 2],
    bits: [u32; 2],
}

impl Model {
    /// InitializeModelMB( ).
    fn new(band: usize) -> Self {
        Self {
            state: [0; 2],
            bits: [(2 - band as u32) * 4; 2],
        }
    }

    /// UpdateModelMB( ), with the numbers of non-zero coefficients of the
    /// macroblock.
    fn update(&mut self, band: usize, counts: [u32; 2], internal: Internal) {
        const LUMA_WEIGHT: [i32; 3] = [240, 12, 1];
        let chroma_weight = match internal {
            Internal::YOnly => [0, 0, 0],
            Internal::Yuv420 => [120, 37, 2],
            Internal::Yuv422 => [120, 18, 1],
            Internal::Yuv444 => [120, 6, 8],
        };
        let mut chroma = counts[CHROMA] as i32 * chroma_weight[band];
        if band == HP && internal == Internal::Yuv444 {
            chroma >>= 4;
        }
        let means = [counts[LUMA] as i32 * LUMA_WEIGHT[band], chroma];
        let models = if internal == Internal::YOnly { 1 } else { 2 };
        for (index, mean) in means.into_iter().enumerate().take(models) {
            let state = &mut self.state[index];
            let bits = &mut self.bits[index];
            let delta = (mean - 70) >> 2;
            if delta <= -8 {
                *state += (delta + 4).max(-16);
                if *state < -8 {
                    if *bits == 0 {
                        *state = -8;
                    } else {
                        *state = 0;
                        *bits -= 1;
                    }
                }
            } else if delta >= 8 {
                *state += (delta - 4).min(15);
                if *state > 8 {
                    if *bits >= 15 {
                        *bits = 15;
                        *state = 8;
                    } else {
                        *state = 0;
                        *bits += 1;
                    }
                }
            }
        }
    }
}

/// An adaptive scan order (8.11): where the coefficients of a block go, in
/// the order they are coded in; the more often a position has one, the
/// earlier it comes.
#[derive(Debug, Clone)]
struct Scan {
    order: [u8; 16],
    totals: [u32; 16],
}

impl Scan {
    /// ScanOrder0 and ScanOrder1 (Table 107).
    const HORIZONTAL: [u8; 16] = [0, 4, 1, 5, 8, 2, 9, 6, 12, 3, 10, 13, 7, 14, 11, 15];
    const VERTICAL: [u8; 16] = [0, 1, 2, 5, 4, 3, 6, 9, 8, 7, 12, 15, 13, 10, 11, 14];

    /// ScanTotals (Table 108).
    const TOTALS: [u32; 16] = [0, 32, 30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4];

    fn new(order: [u8; 16]) -> Self {
        Self {
            order,
            totals: Self::TOTALS,
        }
    }

    fn reset_totals(&mut self) {
        self.totals = Self::TOTALS;
    }

    /// The raster position of the coefficient coded at `position` (1 to
    /// 15), which is counted.
    #[inline(always)]
    fn place(&mut self, position: usize) -> usize {
        let position = position & 15;
        let place = usize::from(self.order[position]);
        self.totals[position] += 1;
        if position > 1 && self.totals[position] > self.totals[position - 1] {
            self.totals.swap(position, position - 1);
            self.order.swap(position, position - 1);
        }
        place & 15
    }
}

/// The code tables of the coefficients of the lowpass or highpass band.
#[derive(Debug, Clone, Default)]
struct BlockCodes {
    first: [FirstIndex; 2],
    /// By luma and chroma, then by context.
    next: [[NextIndex; 2]; 2],
    level: [AbsLevel; 2],
}

impl BlockCodes {
    /// Reads the coefficients of a block of which the first may be at
    /// `location`, and calls `put` with the position and value of each
    /// (DECODE_BLOCK( ), 8.7.18.5). Returns how many there were.
    #[inline(always)]
    fn read(
        &mut self,
        bits: &mut BitReader,
        kind: usize,
        location: u32,
        mut put: impl FnMut(usize, i32),
    ) -> Result<u32, Damage> {
        let first = self.first[kind].read(bits);
        let mut negative = bits.flag();
        let mut rest = first >> 2;
        // Whether the coefficients so far came without zeros in between.
        let mut context = (first & 1 & rest) as usize;
        let mut value = if first & 2 != 0 {
            self.level[context].read(bits)
        } else {
            1
        };
        let mut position = location;
        if first & 1 == 0 {
            position += vlc::read_run(bits, 15u32.saturating_sub(position)).ok_or(RUN_TOO_LONG)?;
        }
        let mut count = 1;
        loop {
            if position > 15 {
                return Err(RUN_TOO_LONG);
            }
            put(position as usize, if negative { -value } else { value });
            if rest == 0 {
                return Ok(count);
            }
            position += 1;
            if rest & 1 == 0 {
                let most = 15u32.checked_sub(position).ok_or(RUN_TOO_LONG)?;
                position += vlc::read_run(bits, most).ok_or(RUN_TOO_LONG)?;
            }
            let index = self.next[kind][context].read(bits, position + 1);
            rest = index >> 1;
            context &= rest as usize;
            negative = bits.flag();
            value = if index & 1 != 0 {
                self.level[context].read(bits)
            } else {
                1
            };
            count += 1;
        }
    }

    fn adapt(&mut self) {
        for kind in [LUMA, CHROMA] {
            self.first[kind].adapt();
            for next in &mut self.next[kind] {
                next.adapt();
            }
        }
        for level in &mut self.level {
            level.adapt();
        }
    }
}

/// The CBPHPModel structure (5.5.7): how the coded blocks of a macroblock
/// are predicted.
#[derive(Debug, Clone)]
struct CodedModel {
    state: [u8; 2],
    ones: [i32; 2],
    zeros: [i32; 2],
}

impl CodedModel {
    /// InitializeCBPHPModel( ).
    fn new() -> Self {
        Self {
            state: [0; 2],
            ones: [-4; 2],
            zeros: [4; 2],
        }
    }

    /// UpdateCBPHPModel( ), with the number of coded blocks (of 16).
    fn update(&mut self, kind: usize, coded: u32) {
        let ones = (self.ones[kind] + coded as i32 - 3).clamp(-16, 15);
        let zeros = (self.zeros[kind] + 16 - coded as i32 - 3).clamp(-16, 15);
        self.ones[kind] = ones;
        self.zeros[kind] = zeros;
        self.state[kind] = if ones < 0 {
            if ones < zeros { 1 } else { 2 }
        } else if zeros < 0 {
            2
        } else {
            0
        };
    }
}

/// What the macroblocks to the right and below use of a macroblock.
#[derive(Debug, Clone, Default)]
struct Neighbour {
    /// PredDCLP: the DC coefficient, the lowpass coefficients of the first
    /// row and those of the first column.
    low: [[i32; 7]; MAX_COMPONENTS],
    /// MBCBPHP: which blocks have highpass coefficients.
    coded: [u32; MAX_COMPONENTS],
    /// MBQPIndexLP.
    lp_index: usize,
}

/// What the coefficients of a band are multiplied by, for each component:
/// one or more sets of scale factors, of which each macroblock uses one.
#[derive(Debug, Clone)]
struct Scales(Vec<[i32; MAX_COMPONENTS]>);

impl Scales {
    /// The scale factors of sets of quantization parameters (9.7, 9.8).
    fn new(sets: &[Quant], plane: &Plane, band: usize) -> Self {
        let scale = |set: &Quant| {
            std::array::from_fn(|component| {
                scale_factor(set[component], plane.scaled, band, component)
            })
        };
        Self(sets.iter().map(scale).collect())
    }

    /// The scale factors of set `index`, which is there.
    fn set(&self, index: usize) -> [i32; MAX_COMPONENTS] {
        self.0.get(index).copied().unwrap_or_default()
    }
}

/// QuantMap( ), 9.8.4, for a band and a component.
fn scale_factor(parameter: u8, scaled: bool, band: usize, component: usize) -> i32 {
    let parameter = i32::from(parameter);
    if parameter == 0 {
        return 1;
    }
    let (mantissa, exponent) = if !scaled {
        match parameter {
            ..32 => ((parameter + 3) >> 2, 0),
            32..48 => ((16 + parameter % 16 + 1) >> 1, (parameter >> 4) - 2),
            _ => (16 + parameter % 16, (parameter >> 4) - 1 - 2),
        }
    } else {
        let shift = i32::from(component == 0 || band == HP);
        if parameter < 16 {
            (parameter, shift)
        } else {
            (16 + parameter % 16, (parameter >> 4) - 1 + shift)
        }
    };
    mantissa << exponent
}

/// The state of one plane (the image or its alpha) in a tile.
#[derive(Debug, Clone)]
struct PlaneTile<'a> {
    plane: &'a Plane,
    /// Of the DC, lowpass and highpass band.
    scales: [Scales; 3],
    /// USE_LP_QP_FLAG: the highpass band uses the lowpass band's set.
    hp_follows_lp: bool,
    dc_level: [AbsLevel; 2],
    /// Of the DC, lowpass and highpass band.
    models: [Model; 3],
    lp_codes: BlockCodes,
    lp_scan: Scan,
    /// CountZeroCBPLP and CountMaxCBPLP.
    lp_zero: i32,
    lp_max: i32,
    hp_codes: BlockCodes,
    /// Scan orders for macroblocks predicted from the left (or not at all),
    /// and from above.
    hp_scans: [Scan; 2],
    groups: Num5,
    group_blocks: Num5,
    group_blocks_chroma: Num9,
    coded_model: CodedModel,
    /// The macroblocks above; those left of the current one are of the
    /// current row already.
    neighbours: Vec<Neighbour>,
}

impl<'a> PlaneTile<'a> {
    fn new(plane: &'a Plane, columns: usize) -> Self {
        let uniform = |quant: Option<Quant>, band: usize| {
            Scales::new(&[quant.unwrap_or_default()], plane, band)
        };
        Self {
            plane,
            scales: [
                uniform(plane.dc, DC),
                uniform(plane.lp, LP),
                uniform(plane.hp, HP),
            ],
            hp_follows_lp: false,
            dc_level: Default::default(),
            models: [Model::new(DC), Model::new(LP), Model::new(HP)],
            lp_codes: BlockCodes::default(),
            lp_scan: Scan::new(Scan::HORIZONTAL),
            lp_zero: 1,
            lp_max: 1,
            hp_codes: BlockCodes::default(),
            hp_scans: [Scan::new(Scan::HORIZONTAL), Scan::new(Scan::VERTICAL)],
            groups: Num5::default(),
            group_blocks: Num5::default(),
            group_blocks_chroma: Num9::default(),
            coded_model: CodedModel::new(),
            neighbours: vec![Neighbour::default(); columns],
        }
    }

    /// TILE_HEADER_DC( ), TILE_HEADER_LOWPASS( ) or
    /// TILE_HEADER_HIGHPASS( ).
    fn read_header(&mut self, bits: &mut BitReader, band: usize) -> Result<(), JxrError> {
        let plane = self.plane;
        let components = plane.internal.components();
        let uniform = match band {
            DC => plane.dc,
            LP => plane.lp,
            _ => plane.hp,
        };
        if uniform.is_some() {
            return Ok(());
        }
        // USE_DC_QP_FLAG and USE_LP_QP_FLAG: what the band before uses.
        if band != DC && bits.flag() {
            self.hp_follows_lp = band == HP;
            // The text of the standard scales the highpass coefficients of
            // chroma twice as much as the lowpass ones for the same
            // parameters (9.8.2, 9.8.3); the reference implementation uses
            // the lowpass band's scale factors, and what it writes is what
            // there is.
            self.scales[band] = self.scales[band - 1].clone();
            return Ok(());
        }
        let count = if band == DC { 1 } else { bits.bits(4) + 1 };
        let sets = (0..count)
            .map(|_| read_quant(bits, components))
            .collect::<Result<Vec<_>, _>>()?;
        self.scales[band] = Scales::new(&sets, plane, band);
        Ok(())
    }

    /// Reads the index of the set of parameters a macroblock uses of
    /// `band`: LP_QP_INDEX or HP_QP_INDEX (DECODE_QP_INDEX( ), 8.7.10.10).
    fn read_set(&self, bits: &mut BitReader, band: usize) -> Result<usize, Damage> {
        let count = self.scales[band].0.len();
        if count <= 1 || !bits.flag() {
            return Ok(0);
        }
        // Bits enough for `count - 1` values, and more than 0.
        let length = usize::BITS - (count - 2).leading_zeros();
        let index = bits.bits(length.max(1)) as usize + 1;
        if index < count {
            Ok(index)
        } else {
            Err("a set of quantization parameters that is not there")
        }
    }

    /// MB_DC( ): the DC coefficients of a macroblock.
    fn read_dc(&mut self, bits: &mut BitReader, values: &mut [[i32; LOW]; MAX_COMPONENTS]) {
        let internal = self.plane.internal;
        // Which components have a coefficient greater than the low bits say.
        let coded = match internal {
            Internal::YOnly => bits.bits(1) << 2,
            _ => vlc::VAL_DC_YUV.read(bits) as u32,
        };
        let mut counts = [0u32; 2];
        for (component, values) in values.iter_mut().enumerate().take(internal.components()) {
            let kind = component.min(CHROMA);
            let mut value = 0i32;
            if coded >> (2 - component) & 1 != 0 {
                counts[kind] += 1;
                value = self.dc_level[kind].read(bits) - 1;
            }
            let low_bits = self.models[DC].bits[kind];
            value = value << low_bits | bits.bits(low_bits) as i32;
            if value != 0 && bits.flag() {
                value = value.wrapping_neg();
            }
            values[0] = value;
        }
        self.models[DC].update(DC, counts, internal);
    }

    /// MB_LP( ): the lowpass coefficients of a macroblock.
    fn read_lp(
        &mut self,
        bits: &mut BitReader,
        values: &mut [[i32; LOW]; MAX_COMPONENTS],
    ) -> Result<(), Damage> {
        let internal = self.plane.internal;
        let coded = self.read_lp_coded(bits);
        // Subsampled chroma components are coded as one.
        let together = matches!(internal, Internal::Yuv420 | Internal::Yuv422);
        let parts = if together { 2 } else { internal.components() };
        let mut counts = [0u32; 2];
        for part in 0..parts {
            let kind = part.min(CHROMA);
            let low_bits = self.models[LP].bits[kind];
            if kind == CHROMA && together {
                let (first, order) = match internal {
                    Internal::Yuv420 => (10, &LP_ORDER_420[..]),
                    _ => (2, &LP_ORDER_422[..]),
                };
                if coded >> part & 1 != 0 {
                    counts[kind] += self.lp_codes.read(bits, kind, first, |position, value| {
                        // Values of the two components take turns.
                        let index = position - first as usize;
                        if let Some(&place) = order.get(index / 2) {
                            values[1 + index % 2][place] = value;
                        }
                    })?;
                }
                if low_bits > 0 {
                    for place in &LP_REFINED_42X[..order.len()] {
                        for component in [1, 2] {
                            let value = &mut values[component][*place];
                            *value = refine(bits, *value, low_bits);
                        }
                    }
                }
            } else {
                let values = &mut values[part];
                if coded >> part & 1 != 0 {
                    let scan = &mut self.lp_scan;
                    counts[kind] += self.lp_codes.read(bits, kind, 1, |position, value| {
                        values[scan.place(position)] = value;
                    })?;
                }
                if low_bits > 0 {
                    for place in &TRANSPOSED[1..] {
                        values[*place] = refine(bits, values[*place], low_bits);
                    }
                }
            }
        }
        self.models[LP].update(LP, counts, internal);
        Ok(())
    }

    /// CBPLP: which components have lowpass coefficients, one bit each
    /// (subsampled chroma components share a bit).
    fn read_lp_coded(&mut self, bits: &mut BitReader) -> u32 {
        let internal = self.plane.internal;
        let (length, most) = match internal {
            Internal::YOnly => return bits.bits(1),
            Internal::Yuv444 => (3, 7),
            Internal::Yuv420 | Internal::Yuv422 => (2, 3),
        };
        let coded = if self.lp_zero <= 0 || self.lp_max < 0 {
            let value = match internal {
                Internal::Yuv444 => vlc::CBPLP_YUV444.read(bits),
                _ => vlc::CBPLP_YUV42X.read(bits),
            } as u32;
            if self.lp_max < self.lp_zero {
                most - value.min(most)
            } else {
                value
            }
        } else {
            bits.bits(length)
        };
        // UpdateCountCBPLP( ).
        let count = |count: i32, hit: bool| (count + 1 - 4 * i32::from(hit)).clamp(-8, 7);
        self.lp_zero = count(self.lp_zero, coded == 0);
        self.lp_max = count(self.lp_max, coded == most);
        coded
    }

    /// MB_CBPHP( ): which blocks of each component have highpass
    /// coefficients, a bit for each, for the macroblock in column `x` (in
    /// the tile's top row when `top`).
    fn read_coded_blocks(
        &mut self,
        bits: &mut BitReader,
        x: usize,
        top: bool,
    ) -> [u32; MAX_COMPONENTS] {
        /// For a number of coded blocks: how many bits say which.
        const LENGTH: [u32; 6] = [0, 2, 1, 2, 2, 0];
        /// Where the sets of blocks of that number start in `SETS`.
        const FIRST: [usize; 6] = [0, 4, 2, 8, 12, 1];
        const SETS: [u32; 16] = [0, 15, 3, 12, 1, 2, 4, 8, 5, 6, 9, 10, 7, 11, 13, 14];
        /// In 4:2:2, where the chroma blocks of each group start, and which
        /// of them 1, 2 and 3 (after 0) stand for: the second is below the
        /// first.
        const CHROMA_422: [u32; 4] = [0, 1, 4, 5];
        let internal = self.plane.internal;
        let mut difference = [0u32; MAX_COMPONENTS];
        let count = self.groups.read(bits);
        let groups = read_set_of_4(bits, count);
        for (group, first_422) in CHROMA_422.into_iter().enumerate() {
            if groups >> group & 1 == 0 {
                continue;
            }
            let mut number = 1 + if internal == Internal::YOnly {
                self.group_blocks.read(bits)
            } else {
                self.group_blocks_chroma.read(bits)
            };
            let mut chroma = 0;
            if number >= 6 {
                chroma = vlc::CHROMA_CBPHP.read(bits) as u32 + 1;
                if number >= 9 {
                    number += vlc::CHROMA_CBPHP.read(bits) as u32;
                }
                number -= 6;
            }
            // At most 5 now.
            let number = number.min(5) as usize;
            let set = FIRST[number] + bits.bits(LENGTH[number]) as usize;
            difference[0] |= SETS[set & 15] << (4 * group);
            for component in [1, 2] {
                if chroma >> (component - 1) & 1 == 0 {
                    continue;
                }
                difference[component] |= match internal {
                    Internal::YOnly => 0,
                    Internal::Yuv420 => 1 << group,
                    Internal::Yuv422 => {
                        let blocks = CHROMA_422[(vlc::CHROMA_CBPHP.read(bits) + 1) & 3];
                        blocks << first_422
                    }
                    Internal::Yuv444 => {
                        let count = vlc::NUM_CH_BLK.read(bits) as u32 + 1;
                        read_set_of_4(bits, count) << (4 * group)
                    }
                };
            }
        }

        // PredCBPHP( ).
        let mut coded = [0u32; MAX_COMPONENTS];
        for component in 0..internal.components() {
            let kind = component.min(CHROMA);
            let neighbour = |from_left: u32, from_above: u32| -> u32 {
                if x > 0 {
                    self.neighbours[x - 1].coded[component] >> from_left & 1
                } else if !top {
                    self.neighbours[x].coded[component] >> from_above & 1
                } else {
                    1
                }
            };
            let mut c = difference[component];
            let (across, down) = internal.blocks(component);
            let blocks = (across * down) as u32;
            match self.coded_model.state[kind] {
                0 => match blocks {
                    16 => {
                        c ^= neighbour(5, 10);
                        c ^= 0x02 & c << 1;
                        c ^= 0x10 & c << 3;
                        c ^= 0x20 & c << 1;
                        c ^= (c & 0x33) << 2;
                        c ^= (c & 0xCC) << 6;
                        c ^= (c & 0x3300) << 2;
                    }
                    8 => {
                        c ^= neighbour(1, 6);
                        c ^= (c & 0x01) << 1;
                        c ^= (c & 0x03) << 2;
                        c ^= (c & 0x0C) << 2;
                        c ^= (c & 0x30) << 2;
                    }
                    _ => {
                        c ^= neighbour(1, 2);
                        c ^= 0x02 & c << 1;
                        c ^= (c & 0x03) << 2;
                    }
                },
                2 => c ^= (1 << blocks) - 1,
                _ => {}
            }
            self.coded_model
                .update(kind, c.count_ones() * (16 / blocks));
            coded[component] = c;
        }
        coded
    }

    /// Predicts the DC coefficients of the macroblock in column `x` (9.6.1)
    /// and returns the direction: MBDCMode.
    fn predict_dc(
        &self,
        x: usize,
        top: bool,
        corner: [i32; MAX_COMPONENTS],
        values: &mut [[i32; LOW]; MAX_COMPONENTS],
    ) -> DcMode {
        let internal = self.plane.internal;
        let above = &self.neighbours[x].low;
        let left = match x.checked_sub(1).and_then(|x| self.neighbours.get(x)) {
            Some(neighbour) => &neighbour.low,
            None if top => return DcMode::None,
            None => above,
        };
        let mode = if x == 0 {
            DcMode::Above
        } else if top {
            DcMode::Left
        } else {
            let difference = |a: i32, b: i32| i64::from(a).abs_diff(i64::from(b));
            let mut across = difference(corner[0], left[0][0]);
            let mut down = difference(corner[0], above[0][0]);
            if internal != Internal::YOnly {
                let scale = match internal {
                    Internal::Yuv420 => 8,
                    Internal::Yuv422 => 4,
                    _ => 2,
                };
                across *= scale;
                down *= scale;
                for component in [1, 2] {
                    across += difference(corner[component], left[component][0]);
                    down += difference(corner[component], above[component][0]);
                }
            }
            if across * 4 < down {
                DcMode::Above
            } else if down * 4 < across {
                DcMode::Left
            } else {
                DcMode::Both
            }
        };
        for (component, values) in values.iter_mut().enumerate().take(internal.components()) {
            let (left, above) = (left[component][0], above[component][0]);
            let prediction = match mode {
                DcMode::Left => left,
                DcMode::Above => above,
                DcMode::Both => {
                    let round = i32::from(internal.half_width(component));
                    left.wrapping_add(above).wrapping_add(round) >> 1
                }
                DcMode::None => 0,
            };
            values[0] = values[0].wrapping_add(prediction);
        }
        mode
    }

    /// Predicts the lowpass coefficients of the macroblock in column `x`
    /// (9.6.2), whose set of parameters is `set`.
    fn predict_lp(
        &self,
        x: usize,
        dc_mode: DcMode,
        set: usize,
        values: &mut [[i32; LOW]; MAX_COMPONENTS],
    ) {
        let internal = self.plane.internal;
        let from = match dc_mode {
            DcMode::Left => x.checked_sub(1).and_then(|x| self.neighbours.get(x)),
            DcMode::Above => self.neighbours.get(x),
            DcMode::Both | DcMode::None => None,
        };
        let from = from.filter(|neighbour| neighbour.lp_index == set);
        let vertical = dc_mode == DcMode::Above;
        for (component, values) in values.iter_mut().enumerate().take(internal.components()) {
            let mut add = |place: usize, kept: usize| {
                if let Some(neighbour) = from {
                    values[place] = values[place].wrapping_add(neighbour.low[component][kept]);
                }
            };
            match (internal, component) {
                (Internal::Yuv420, 1..) => {
                    if vertical {
                        add(1, 1);
                    } else {
                        add(2, 2);
                    }
                }
                (Internal::Yuv422, 1..) => {
                    if vertical {
                        add(4, 4);
                        add(1, 5);
                        // Predicted in the macroblock itself, whatever the
                        // sets of parameters.
                        values[5] = values[5].wrapping_add(values[1]);
                    } else {
                        add(4, 4);
                        add(2, 2);
                        add(6, 6);
                    }
                }
                _ => {
                    if vertical {
                        add(1, 1);
                        add(2, 2);
                        add(3, 3);
                    } else {
                        add(4, 4);
                        add(8, 5);
                        add(12, 6);
                    }
                }
            }
        }
    }

    /// Reads the macroblock in column `x` of the tile, whose top row it is
    /// in when `top`: its scaled DC and lowpass coefficients to `low` and
    /// its scaled highpass coefficients to `high` (which holds zeros), for
    /// each component [`LOW`] and [`HIGH`] values. `corner` has the DC
    /// coefficients of the macroblock above the one to the left, and
    /// receives those of the one above.
    #[allow(clippy::too_many_arguments)]
    fn macroblock(
        &mut self,
        readers: &mut Readers,
        trim: u32,
        x: usize,
        top: bool,
        corner: &mut [i32; MAX_COMPONENTS],
        low: &mut [i32],
        high: &mut [i32],
    ) -> Result<(), Damage> {
        let internal = self.plane.internal;
        let components = internal.components();
        let bands = self.plane.bands;
        // The statistics settle after every 16th macroblock, from the
        // first on, and at the end of a row.
        let first_of_16 = x.is_multiple_of(16);
        let settle = first_of_16 || x + 1 == self.neighbours.len();

        let mut sets = [0; 2];
        if bands > 1 {
            sets[0] = self.read_set(readers.of(LP), LP)?;
        }
        if bands > 2 {
            sets[1] = if self.hp_follows_lp {
                sets[0]
            } else {
                self.read_set(readers.of(HP), HP)?
            };
        }

        // The DC and lowpass coefficients, before scaling.
        let mut values = [[0i32; LOW]; MAX_COMPONENTS];
        self.read_dc(readers.of(DC), &mut values);
        if bands > 1 {
            if first_of_16 {
                self.lp_scan.reset_totals();
            }
            self.read_lp(readers.of(LP), &mut values)?;
        }
        let dc_mode = self.predict_dc(x, top, *corner, &mut values);
        self.predict_lp(x, dc_mode, sets[0], &mut values);

        let mut kept = Neighbour {
            lp_index: sets[0],
            ..Neighbour::default()
        };
        for (component, values) in values.iter().enumerate().take(components) {
            let places = match (internal, component) {
                (Internal::Yuv420, 1..) => [0, 1, 2, 0, 0, 0, 0],
                (Internal::Yuv422, 1..) => [0, 1, 2, 0, 4, 5, 6],
                _ => [0, 1, 2, 3, 4, 8, 12],
            };
            kept.low[component] = places.map(|place| values[place]);
        }

        // Dequantization (9.8.1, 9.8.2).
        let dc_scales = self.scales[DC].set(0);
        let lp_scales = self.scales[LP].set(sets[0]);
        let (low, _) = low.as_chunks_mut::<LOW>();
        for (component, (low, values)) in low.iter_mut().zip(&values).enumerate() {
            for (low, value) in low.iter_mut().zip(values) {
                *low = value.wrapping_mul(lp_scales[component]);
            }
            low[0] = values[0].wrapping_mul(dc_scales[component]);
        }

        if bands > 2 {
            if first_of_16 {
                for scan in &mut self.hp_scans {
                    scan.reset_totals();
                }
            }
            // The text of the standard scales the lowpass coefficients
            // before it compares them (9.4.4). The reference implementation
            // does not, which is another direction where components are
            // scaled differently: files are written for that one.
            let mode = highpass_mode(internal, &values);
            kept.coded = self.read_coded_blocks(readers.of(HP), x, top);
            self.read_highpass(readers, trim, mode, &kept.coded, sets[1], high)?;
        }
        if settle {
            for level in &mut self.dc_level {
                level.adapt();
            }
            self.lp_codes.adapt();
            self.hp_codes.adapt();
            self.groups.adapt();
            self.group_blocks.adapt();
            self.group_blocks_chroma.adapt();
        }
        let above = std::mem::replace(&mut self.neighbours[x], kept);
        *corner = above.low.map(|low| low[0]);
        Ok(())
    }

    /// MB_HP_FLEX( ), or MB_HP( ) and MB_FLEXBITS( ): the highpass
    /// coefficients of a macroblock, scaled and predicted.
    fn read_highpass(
        &mut self,
        readers: &mut Readers,
        trim: u32,
        mode: HpMode,
        coded: &[u32; MAX_COMPONENTS],
        set: usize,
        high: &mut [i32],
    ) -> Result<(), Damage> {
        let internal = self.plane.internal;
        let scales = self.scales[HP].set(set);
        let scan = &mut self.hp_scans[usize::from(mode == HpMode::Above)];
        let mut counts = [0u32; 2];
        let (high, _) = high.as_chunks_mut::<HIGH>();
        for (component, high) in high.iter_mut().enumerate() {
            let kind = component.min(CHROMA);
            let low_bits = self.models[HP].bits[kind];
            // The bits of these that were kept.
            let flexbits = if self.plane.bands > 3 {
                low_bits.saturating_sub(trim)
            } else {
                0
            };
            let (across, down) = internal.blocks(component);
            let (blocks, _) = high.as_chunks_mut::<16>();
            for index in 0..across * down {
                let block = if across * down == 16 {
                    BLOCK_ORDER[index & 15]
                } else {
                    index
                };
                let block = &mut blocks[block & 15];
                let coded = coded[component] >> index & 1 != 0;
                if coded {
                    counts[kind] +=
                        self.hp_codes
                            .read(readers.of(HP), kind, 1, |position, value| {
                                block[scan.place(position)] = value
                            })?;
                }
                if flexbits > 0 {
                    read_flexbits(readers.of(FLEX), block, low_bits, flexbits, trim);
                } else if coded {
                    for value in block.iter_mut() {
                        *value <<= low_bits;
                    }
                }
                if flexbits > 0 || coded {
                    for value in block.iter_mut() {
                        *value = value.wrapping_mul(scales[component]);
                    }
                }
            }
            // HPCoefficientPrediction( ), 9.6.3.3.
            match mode {
                HpMode::None => {}
                HpMode::Left => {
                    for index in (0..across * down).filter(|index| index % across != 0) {
                        let [from, to] = [index - 1, index].map(|index| index & 15);
                        for place in [4, 8, 12] {
                            blocks[to][place] = blocks[to][place].wrapping_add(blocks[from][place]);
                        }
                    }
                }
                HpMode::Above => {
                    for index in across..across * down {
                        let [from, to] = [index - across, index].map(|index| index & 15);
                        for place in [1, 2, 3] {
                            blocks[to][place] = blocks[to][place].wrapping_add(blocks[from][place]);
                        }
                    }
                }
            }
        }
        self.models[HP].update(HP, counts, internal);
        Ok(())
    }
}

/// Where the lowpass coefficients of a subsampled chroma component go, in
/// the order they are coded in, for 4:2:0 and 4:2:2 (iRemapArr through
/// iTranspose420 and iTranspose422 of the standard).
const LP_ORDER_420: [usize; 3] = [2, 1, 3];
const LP_ORDER_422: [usize; 7] = [4, 2, 1, 3, 6, 5, 7];

/// The same, in the order their low bits are coded in; 4:2:0 has the first
/// three.
const LP_REFINED_42X: [usize; 7] = [2, 1, 3, 4, 6, 5, 7];

/// REFINE_LP( ): adds the low bits of a lowpass coefficient.
#[inline(always)]
fn refine(bits: &mut BitReader, value: i32, count: u32) -> i32 {
    let low = bits.bits(count) as i32;
    if value > 0 {
        (value << count).wrapping_add(low)
    } else if value < 0 {
        (value << count).wrapping_sub(low)
    } else if low != 0 && bits.flag() {
        -low
    } else {
        low
    }
}

/// BLOCK_FLEXBITS( ): adds the low bits of a block's highpass coefficients:
/// of `low_bits` bits `flexbits` are there, and the last `trim` are not.
#[inline]
fn read_flexbits(
    bits: &mut BitReader,
    block: &mut [i32; 16],
    low_bits: u32,
    flexbits: u32,
    trim: u32,
) {
    for place in &TRANSPOSED[1..] {
        let value = block[*place];
        let low = bits.bits(flexbits) as i32;
        block[*place] = if value > 0 {
            (value << low_bits).wrapping_add(low << trim)
        } else if value < 0 {
            (value << low_bits).wrapping_sub(low << trim)
        } else if low != 0 && bits.flag() {
            -(low << trim)
        } else {
            low << trim
        };
    }
}

/// REFINE_CBPHP( ): reads which `count` of four there are, a bit for each.
fn read_set_of_4(bits: &mut BitReader, count: u32) -> u32 {
    match count {
        1 => 1 << bits.bits(2),
        2 => {
            let index = vlc::REF_CBPHP1.read(bits);
            vlc::REF_CBPHP1_VALUES.get(index).copied().unwrap_or(0)
        }
        3 => 0xF ^ 1 << bits.bits(2),
        4 => 0xF,
        _ => 0,
    }
}

/// Where DC and lowpass coefficients are predicted from (MBDCMode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DcMode {
    Left,
    Above,
    Both,
    None,
}

/// Where highpass coefficients are predicted from (MBHPMode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HpMode {
    Left,
    Above,
    None,
}

/// CalcHPPredMode( ), 9.6.3.2: the direction in which the lowpass
/// coefficients of a macroblock are strong.
fn highpass_mode(internal: Internal, values: &[[i32; LOW]; MAX_COMPONENTS]) -> HpMode {
    let size = |component: usize, places: &[usize]| -> u64 {
        places
            .iter()
            .map(|place| u64::from(values[component][*place].unsigned_abs()))
            .sum()
    };
    let mut across = size(0, &[1, 2, 3]);
    let mut down = size(0, &[4, 8, 12]);
    for component in [1, 2] {
        match internal {
            Internal::YOnly => {}
            Internal::Yuv420 => {
                across += size(component, &[1]);
                down += size(component, &[2]);
            }
            Internal::Yuv422 => {
                across += size(component, &[1, 5]);
                down += size(component, &[2, 6]);
            }
            Internal::Yuv444 => {
                across += size(component, &[1]);
                down += size(component, &[4]);
            }
        }
    }
    if across * 4 < down {
        HpMode::Left
    } else if down * 4 < across {
        HpMode::Above
    } else {
        HpMode::None
    }
}

/// The readers of a tile's packets.
#[derive(Debug)]
struct Readers<'a> {
    /// One for everything, or one for each band.
    readers: Vec<BitReader<'a>>,
}

impl<'a> Readers<'a> {
    /// The reader of `band`.
    #[inline(always)]
    fn of(&mut self, band: usize) -> &mut BitReader<'a> {
        let index = if self.readers.len() == 1 { 0 } else { band };
        &mut self.readers[index]
    }

    fn overrun(&self) -> bool {
        self.readers.iter().any(BitReader::overrun)
    }
}

/// A tile, of which the macroblock rows above the next are read.
#[derive(Debug)]
pub(super) struct Tile<'a> {
    /// Its position among the tiles, for messages.
    index: usize,
    readers: Readers<'a>,
    /// Whether the packet of each reader is known to end with its data.
    ends: Vec<bool>,
    /// TRIM_FLEXBITS.
    trim: u32,
    /// The planes: the image and its alpha, if it has one.
    planes: Vec<PlaneTile<'a>>,
    /// Macroblock columns and rows.
    columns: usize,
    rows: usize,
    /// Macroblock rows read.
    row: usize,
}

impl<'a> Tile<'a> {
    /// The tile in column `column` and row `row` of the tiles.
    pub(super) fn new(
        headers: &'a Headers,
        packets: &Packets,
        codestream: &'a [u8],
        column: usize,
        row: usize,
    ) -> Result<Self, JxrError> {
        let index = row * (headers.tile_columns.len() - 1) + column;
        let columns = headers.tile_columns[column + 1] - headers.tile_columns[column];
        let bands = headers.primary.bands;
        let mut planes: Vec<PlaneTile> = std::iter::once(&headers.primary)
            .chain(&headers.alpha)
            .map(|plane| PlaneTile::new(plane, columns))
            .collect();
        let mut readers = Vec::with_capacity(4);
        let mut ends = Vec::with_capacity(4);
        let mut trim = 0;
        let packets_per_tile = if headers.frequency { bands } else { 1 };
        for packet in 0..packets_per_tile {
            let found = packets.packet(codestream, index * packets_per_tile + packet)?;
            let Some(found) = found else {
                // Writers leave out packets without content: those of the
                // flexbits band when no coefficient has any. (If one has,
                // reading it fails.)
                if packet != FLEX {
                    return Err(JxrError::Invalid(format!(
                        "tile {index} lacks its data of band {packet}"
                    )));
                }
                readers.push(BitReader::new(&[]));
                ends.push(true);
                continue;
            };
            let mut bits = BitReader::new(found.data);
            ends.push(found.ends);
            // TILE_STARTCODE and ARBITRARY_BYTE.
            let start = bits.bits(24);
            bits.bits(8);
            if start != 1 {
                return Err(JxrError::Invalid(format!(
                    "tile {index} starts with {start:#08x}"
                )));
            }
            if headers.trim_flexbits && (!headers.frequency || packet == FLEX) {
                trim = bits.bits(4);
            }
            for plane in &mut planes {
                for band in [DC, LP, HP] {
                    if band < plane.plane.bands && (!headers.frequency || packet == band) {
                        plane.read_header(&mut bits, band)?;
                    }
                }
            }
            readers.push(bits);
        }
        Ok(Self {
            index,
            readers: Readers { readers },
            ends,
            trim,
            planes,
            columns,
            rows: headers.tile_rows[row + 1] - headers.tile_rows[row],
            row: 0,
        })
    }

    /// Macroblock columns of the tile.
    pub(super) fn columns(&self) -> usize {
        self.columns
    }

    /// Reads the next row of macroblocks. `low` and `high` receive [`LOW`]
    /// and [`HIGH`] values for each component of each macroblock; `high`
    /// holds zeros.
    pub(super) fn read_row(&mut self, low: &mut [i32], high: &mut [i32]) -> Result<(), JxrError> {
        let (alpha_low, alpha_high) = (&mut [0i32; LOW], &mut [0i32; HIGH]);
        let mut corners = [[0i32; MAX_COMPONENTS]; 2];
        let components = match self.planes.first() {
            Some(plane) => plane.plane.internal.components(),
            None => return Ok(()),
        };
        let macroblocks = low
            .chunks_exact_mut(components * LOW)
            .zip(high.chunks_exact_mut(components * HIGH))
            .take(self.columns);
        for (x, (low, high)) in macroblocks.enumerate() {
            let mut read = Ok(());
            for (index, plane) in self.planes.iter_mut().enumerate() {
                // Of the alpha plane nothing is kept, but its bits are among
                // those of the image.
                let (low, high) = if index == 0 {
                    (&mut *low, &mut *high)
                } else {
                    alpha_high.fill(0);
                    (&mut alpha_low[..], &mut alpha_high[..])
                };
                read = read.and_then(|()| {
                    plane.macroblock(
                        &mut self.readers,
                        self.trim,
                        x,
                        self.row == 0,
                        &mut corners[index & 1],
                        low,
                        high,
                    )
                });
            }
            let place = || format!("tile {}, macroblock {x} of row {}", self.index, self.row);
            if self.readers.overrun() {
                return Err(JxrError::Invalid(format!(
                    "{}: the data is cut short",
                    place()
                )));
            }
            read.map_err(|damage| JxrError::Invalid(format!("{}: {damage}", place())))?;
        }
        self.row += 1;
        if self.row == self.rows {
            self.check_ends()?;
        }
        Ok(())
    }

    /// Checks that nothing is left of the tile's data. Where a bit of it is
    /// wrong, what follows is taken for something else, and this is how it
    /// shows.
    fn check_ends(&self) -> Result<(), JxrError> {
        for (reader, ends) in self.readers.readers.iter().zip(&self.ends) {
            let left = reader.left_over();
            if *ends && left > MAX_LEFT_OVER {
                return Err(JxrError::Invalid(format!(
                    "tile {}: {left} bytes of its data are left over",
                    self.index
                )));
            }
        }
        Ok(())
    }
}
