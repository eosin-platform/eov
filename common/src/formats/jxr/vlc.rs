//! The variable-length codes of the coefficient data (T.832 8.7.14 to
//! 8.7.18) and the choice between alternative code tables, which adapts to
//! the symbols read (8.8).

use super::bits::BitReader;

/// A code table: the value and the code length for every possible next
/// `SIZE.ilog2()` bits (value in the upper four bits, length in the lower).
pub(super) struct Codes<const SIZE: usize> {
    entries: [u8; SIZE],
}

impl<const SIZE: usize> Codes<SIZE> {
    /// Bits looked at: the length of the longest code.
    const BITS: u32 = SIZE.trailing_zeros();

    /// The table of `codes`, written as in the standard ("0010 1"), in the
    /// order of their values. Does not compile unless every sequence of
    /// bits starts with exactly one of the codes.
    const fn new(codes: &[&str]) -> Self {
        assert!(SIZE.is_power_of_two() && SIZE <= 256);
        let mut entries = [0u8; SIZE];
        let mut filled = 0;
        let mut value = 0;
        while value < codes.len() {
            let (code, length) = parse(codes[value]);
            assert!(length >= 1 && length <= Self::BITS);
            let first = (code << (Self::BITS - length)) as usize;
            let count = 1 << (Self::BITS - length);
            let mut offset = 0;
            while offset < count {
                assert!(entries[first + offset] == 0, "ambiguous codes");
                entries[first + offset] = (value as u8) << 4 | length as u8;
                offset += 1;
            }
            filled += count;
            value += 1;
        }
        assert!(filled == SIZE, "incomplete codes");
        Self { entries }
    }

    /// Reads a value.
    #[inline(always)]
    pub(super) fn read(&self, bits: &mut BitReader) -> usize {
        // The index is below `SIZE`, a power of two, whatever the bits.
        let entry = self.entries[bits.peek(Self::BITS) as usize & (SIZE - 1)];
        bits.skip(u32::from(entry & 15));
        usize::from(entry >> 4)
    }
}

/// The bits and the length of a code such as "0010 1".
const fn parse(code: &str) -> (u32, u32) {
    let text = code.as_bytes();
    let (mut bits, mut length, mut at) = (0, 0, 0);
    while at < text.len() {
        match text[at] {
            b'0' => bits <<= 1,
            b'1' => bits = bits << 1 | 1,
            b' ' => {
                at += 1;
                continue;
            }
            _ => panic!("not a code"),
        }
        length += 1;
        at += 1;
    }
    (bits, length)
}

/// Table 51: VAL_DC_YUV.
pub(super) static VAL_DC_YUV: Codes<32> =
    Codes::new(&["10", "001", "0000 1", "0001", "11", "010", "0000 0", "011"]);

/// Table 55: CBPLP_YUV1 of YUV444.
pub(super) static CBPLP_YUV444: Codes<16> =
    Codes::new(&["0", "100", "1010", "1011", "1100", "1101", "1110", "1111"]);

/// Table 56: CBPLP_YUV1 of YUV420 and YUV422.
pub(super) static CBPLP_YUV42X: Codes<8> = Codes::new(&["0", "10", "110", "111"]);

/// Table 62: CHR_CBPHP, VAL_INC and CBPHP_CH_BLK.
pub(super) static CHROMA_CBPHP: Codes<4> = Codes::new(&["1", "01", "00"]);

/// Table 63: NUM_CH_BLK.
pub(super) static NUM_CH_BLK: Codes<8> = Codes::new(&["1", "01", "000", "001"]);

/// Table 64: REF_CBPHP1, whose values are [`REF_CBPHP1_VALUES`].
pub(super) static REF_CBPHP1: Codes<8> = Codes::new(&["00", "01", "100", "101", "110", "111"]);

/// The values of REF_CBPHP1 in the order of its codes.
pub(super) const REF_CBPHP1_VALUES: [u32; 6] = [3, 5, 6, 9, 10, 12];

/// Tables 76 to 78: RUN_VALUE minus 1 where the run is at most 2, 3 or 4.
static RUN_VALUE_2: Codes<2> = Codes::new(&["1", "0"]);
static RUN_VALUE_3: Codes<4> = Codes::new(&["1", "01", "00"]);
static RUN_VALUE_4: Codes<8> = Codes::new(&["1", "01", "001", "000"]);

/// Table 79: RUN_INDEX.
static RUN_INDEX: Codes<16> = Codes::new(&["1", "01", "001", "0000", "0001"]);

/// Table 81: INDEX_B, whose values are [`INDEX_B_VALUES`].
static INDEX_B: Codes<8> = Codes::new(&["0", "10", "110", "111"]);
const INDEX_B_VALUES: [u32; 4] = [0, 2, 1, 3];

/// Table 52: ABS_LEVEL_INDEX.
const ABS_LEVEL_CODES: [[&str; 7]; 2] = [
    ["01", "10", "11", "001", "0001", "0000 0", "0000 1"],
    ["1", "01", "001", "0001", "0000 1", "0000 00", "0000 01"],
];
static ABS_LEVEL_INDEX: [Codes<64>; 2] = [
    Codes::new(&ABS_LEVEL_CODES[0]),
    Codes::new(&ABS_LEVEL_CODES[1]),
];
/// Table 86.
const ABS_LEVEL_DELTA: [i8; 7] = [1, 0, -1, -1, -1, -1, -1];

/// Table 82: FIRST_INDEX.
const FIRST_INDEX_CODES: [[&str; 12]; 5] = [
    [
        "0000 1", "0000 01", "0000 000", "0000 001", "0010 0", "010", "0010 1", "1", "0011 0",
        "0001", "0011 1", "011",
    ],
    [
        "0010", "0001 0", "0000 00", "0000 01", "0011", "010", "0001 1", "11", "011", "100",
        "0000 1", "101",
    ],
    [
        "11", "001", "0000 000", "0000 001", "0000 1", "010", "0000 010", "011", "100", "101",
        "0000 011", "0001",
    ],
    [
        "001", "11", "0000 000", "0000 1", "0001 0", "010", "0000 001", "011", "0001 1", "100",
        "0000 01", "101",
    ],
    [
        "010",
        "1",
        "0000 001",
        "0001",
        "0000 010",
        "011",
        "0000 0000",
        "0010",
        "0000 011",
        "0011",
        "0000 0001",
        "0000 1",
    ],
];
static FIRST_INDEX: [Codes<256>; 5] = [
    Codes::new(&FIRST_INDEX_CODES[0]),
    Codes::new(&FIRST_INDEX_CODES[1]),
    Codes::new(&FIRST_INDEX_CODES[2]),
    Codes::new(&FIRST_INDEX_CODES[3]),
    Codes::new(&FIRST_INDEX_CODES[4]),
];
/// Table 87.
const FIRST_INDEX_DELTA: [[i8; 12]; 4] = [
    [1, 1, 1, 1, 1, 0, 0, -1, 2, 1, 0, 0],
    [2, 2, -1, -1, -1, 0, -2, -1, 0, 0, -2, -1],
    [-1, 1, 0, 2, 0, 0, 0, 0, -2, 0, 1, 1],
    [0, 1, 0, 1, -2, 0, -1, -1, -2, -1, -2, -2],
];

/// Table 80: INDEX_A.
const INDEX_A_CODES: [[&str; 6]; 4] = [
    ["1", "0000 0", "001", "0000 1", "01", "0001"],
    ["01", "0000", "10", "0001", "11", "001"],
    ["0000", "0001", "01", "10", "11", "001"],
    ["0000 0", "0000 1", "01", "1", "0001", "001"],
];
static INDEX_A: [Codes<32>; 4] = [
    Codes::new(&INDEX_A_CODES[0]),
    Codes::new(&INDEX_A_CODES[1]),
    Codes::new(&INDEX_A_CODES[2]),
    Codes::new(&INDEX_A_CODES[3]),
];
/// Table 88.
const INDEX_A_DELTA: [[i8; 6]; 3] = [
    [-1, 1, 1, 1, 0, 1],
    [-2, 0, 0, 2, 0, 0],
    [-1, -1, 0, 1, -2, 0],
];

/// Tables 59 and 60: NUM_CBPHP, and NUM_BLKCBPHP of images with one
/// component.
const NUM_5_CODES: [[&str; 5]; 2] = [
    ["1", "01", "001", "0000", "0001"],
    ["1", "000", "001", "010", "011"],
];
static NUM_5: [Codes<16>; 2] = [Codes::new(&NUM_5_CODES[0]), Codes::new(&NUM_5_CODES[1])];
/// Tables 89 and 90.
const NUM_5_DELTA: [i8; 5] = [0, -1, 0, 1, 1];

/// Table 61: NUM_BLKCBPHP of images with chroma components.
const NUM_9_CODES: [[&str; 9]; 2] = [
    [
        "010", "0000 0", "0010", "0000 1", "0001 0", "1", "011", "0001 1", "0011",
    ],
    [
        "1", "001", "010", "0001", "0000 01", "011", "0000 1", "0000 000", "0000 001",
    ],
];
static NUM_9: [Codes<128>; 2] = [Codes::new(&NUM_9_CODES[0]), Codes::new(&NUM_9_CODES[1])];
/// Table 91.
const NUM_9_DELTA: [i8; 9] = [2, 2, 1, 1, -1, -2, -2, -2, -3];

/// Beyond these a discriminant changes the code table.
const DISCRIMINANT_LOW: i32 = -8;
const DISCRIMINANT_HIGH: i32 = 8;
/// Discriminants that change nothing stay within this.
const DISCRIMINANT_LIMIT: i32 = 64;

/// Which of two code tables an element uses: the AdaptiveVLC structure of
/// 8.8.3.5 and 8.8.4.4.
#[derive(Debug, Clone, Default)]
struct OneOfTwo {
    table: usize,
    discriminant: i32,
}

impl OneOfTwo {
    /// AdaptVLCTable1( ).
    fn adapt(&mut self) {
        if self.discriminant < DISCRIMINANT_LOW && self.table != 0 {
            self.table = 0;
            self.discriminant = 0;
        } else if self.discriminant > DISCRIMINANT_HIGH && self.table != 1 {
            self.table = 1;
            self.discriminant = 0;
        } else {
            self.discriminant = self
                .discriminant
                .clamp(-DISCRIMINANT_LIMIT, DISCRIMINANT_LIMIT);
        }
    }
}

/// Which of `TABLES` code tables (more than two) an element uses: the
/// AdaptiveVLC structure of 8.8.3.6 and 8.8.4.5.
#[derive(Debug, Clone)]
struct OneOf<const TABLES: usize> {
    table: usize,
    /// The delta tables towards the previous and the next code table.
    low_delta: usize,
    high_delta: usize,
    low: i32,
    high: i32,
}

impl<const TABLES: usize> Default for OneOf<TABLES> {
    fn default() -> Self {
        Self {
            table: 1,
            low_delta: 0,
            high_delta: 1,
            low: 0,
            high: 0,
        }
    }
}

impl<const TABLES: usize> OneOf<TABLES> {
    /// Adds up what reading `value` says about the neighbouring tables.
    #[inline(always)]
    fn note<const VALUES: usize>(&mut self, deltas: &[[i8; VALUES]], value: usize) {
        self.low += i32::from(deltas[self.low_delta][value]);
        self.high += i32::from(deltas[self.high_delta][value]);
    }

    /// AdaptVLCTable2( ).
    fn adapt(&mut self) {
        let last = TABLES - 1;
        if self.low < DISCRIMINANT_LOW && self.table != 0 {
            self.table -= 1;
        } else if self.high > DISCRIMINANT_HIGH && self.table != last {
            self.table += 1;
        } else {
            self.low = self.low.clamp(-DISCRIMINANT_LIMIT, DISCRIMINANT_LIMIT);
            self.high = self.high.clamp(-DISCRIMINANT_LIMIT, DISCRIMINANT_LIMIT);
            return;
        }
        self.low = 0;
        self.high = 0;
        self.low_delta = self.table.saturating_sub(1);
        self.high_delta = self.table.min(last - 1);
    }
}

/// Magnitudes of coefficients greater than 1 (DECODE_ABS_LEVEL( ), 8.7.13).
#[derive(Debug, Clone, Default)]
pub(super) struct AbsLevel(OneOfTwo);

impl AbsLevel {
    /// Reads a magnitude: 2 to 2 + 2^30 - 1.
    #[inline]
    pub(super) fn read(&mut self, bits: &mut BitReader) -> i32 {
        /// The smallest magnitude of an index, and how many bits refine it.
        const BASE: [(i32, u32); 6] = [(2, 0), (3, 0), (4, 1), (6, 2), (10, 2), (14, 2)];
        let index = ABS_LEVEL_INDEX[self.0.table].read(bits);
        self.0.discriminant += i32::from(ABS_LEVEL_DELTA[index]);
        match BASE.get(index) {
            Some(&(base, 0)) => base,
            Some(&(base, length)) => base + bits.bits(length) as i32,
            None => {
                // Escape: the length of the refinement is written out.
                let mut length = bits.bits(4) + 4;
                if length == 19 {
                    length += bits.bits(2);
                    if length == 22 {
                        length += bits.bits(3);
                    }
                }
                // At most 29 bits, so this stays below 2^30 + 2.
                2 + (1 << length) + bits.bits(length) as i32
            }
        }
    }

    pub(super) fn adapt(&mut self) {
        self.0.adapt();
    }
}

/// FIRST_INDEX: what comes with the first coefficient of a block.
#[derive(Debug, Clone, Default)]
pub(super) struct FirstIndex(OneOf<5>);

impl FirstIndex {
    /// Reads an index, 0 to 11.
    #[inline]
    pub(super) fn read(&mut self, bits: &mut BitReader) -> u32 {
        let index = FIRST_INDEX[self.0.table].read(bits);
        self.0.note(&FIRST_INDEX_DELTA, index);
        index as u32
    }

    pub(super) fn adapt(&mut self) {
        self.0.adapt();
    }
}

/// INDEX_A, INDEX_B or INDEX_C_FLAG: what comes with every other
/// coefficient of a block.
#[derive(Debug, Clone, Default)]
pub(super) struct NextIndex(OneOf<4>);

impl NextIndex {
    /// Reads an index where the coefficient after the current one would be
    /// at `location` (DECODE_INDEX( ), 8.7.18.7).
    #[inline]
    pub(super) fn read(&mut self, bits: &mut BitReader, location: u32) -> u32 {
        if location < 15 {
            let index = INDEX_A[self.0.table].read(bits);
            self.0.note(&INDEX_A_DELTA, index);
            index as u32
        } else if location == 15 {
            INDEX_B_VALUES[INDEX_B.read(bits) & 3]
        } else {
            bits.bits(1)
        }
    }

    pub(super) fn adapt(&mut self) {
        self.0.adapt();
    }
}

/// Reads the run of zeros before a coefficient, known not to be 0, where
/// at most `most` positions are left for it (DECODE_RUN( ), 8.7.18.6).
/// The run may be longer than that in damaged data; `None` when no run is
/// possible.
#[inline]
pub(super) fn read_run(bits: &mut BitReader, most: u32) -> Option<u32> {
    /// The shortest run of RUN_INDEX, and how many bits refine it, where
    /// at least 5, 7 and 11 positions are left.
    const RUNS: [[(u32, u32); 5]; 3] = [
        [(1, 0), (2, 0), (3, 0), (4, 0), (5, 1)],
        [(1, 0), (2, 0), (3, 1), (5, 1), (7, 2)],
        [(1, 0), (2, 0), (3, 1), (5, 1), (7, 3)],
    ];
    Some(match most {
        0 => return None,
        1 => 1,
        2 => 1 + RUN_VALUE_2.read(bits) as u32,
        3 => 1 + RUN_VALUE_3.read(bits) as u32,
        4 => 1 + RUN_VALUE_4.read(bits) as u32,
        _ => {
            let row = match most {
                ..=6 => 0,
                7..=10 => 1,
                _ => 2,
            };
            let (shortest, length) = *RUNS[row].get(RUN_INDEX.read(bits))?;
            shortest + bits.bits(length)
        }
    })
}

/// NUM_CBPHP, and NUM_BLKCBPHP of images with one component.
#[derive(Debug, Clone, Default)]
pub(super) struct Num5(OneOfTwo);

impl Num5 {
    /// Reads a number, 0 to 4.
    #[inline]
    pub(super) fn read(&mut self, bits: &mut BitReader) -> u32 {
        let value = NUM_5[self.0.table].read(bits);
        self.0.discriminant += i32::from(NUM_5_DELTA[value]);
        value as u32
    }

    pub(super) fn adapt(&mut self) {
        self.0.adapt();
    }
}

/// NUM_BLKCBPHP of images with chroma components.
#[derive(Debug, Clone, Default)]
pub(super) struct Num9(OneOfTwo);

impl Num9 {
    /// Reads a number, 0 to 8.
    #[inline]
    pub(super) fn read(&mut self, bits: &mut BitReader) -> u32 {
        let value = NUM_9[self.0.table].read(bits);
        self.0.discriminant += i32::from(NUM_9_DELTA[value]);
        value as u32
    }

    pub(super) fn adapt(&mut self) {
        self.0.adapt();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lengths<const N: usize>(codes: &[&str; N]) -> [i8; N] {
        codes.map(|code| parse(code).1 as i8)
    }

    fn differences<const N: usize>(from: &[&str; N], to: &[&str; N]) -> [i8; N] {
        let (from, to) = (lengths(from), lengths(to));
        std::array::from_fn(|i| from[i] - to[i])
    }

    /// The deltas are how many bits shorter a value is in the next table:
    /// the two sets of tables of the standard confirm each other.
    #[test]
    fn deltas_are_differences_of_code_lengths() {
        assert_eq!(
            differences(&ABS_LEVEL_CODES[0], &ABS_LEVEL_CODES[1]),
            ABS_LEVEL_DELTA
        );
        for (i, delta) in FIRST_INDEX_DELTA.iter().enumerate() {
            assert_eq!(
                &differences(&FIRST_INDEX_CODES[i], &FIRST_INDEX_CODES[i + 1]),
                delta
            );
        }
        for (i, delta) in INDEX_A_DELTA.iter().enumerate() {
            assert_eq!(
                &differences(&INDEX_A_CODES[i], &INDEX_A_CODES[i + 1]),
                delta
            );
        }
        assert_eq!(differences(&NUM_5_CODES[0], &NUM_5_CODES[1]), NUM_5_DELTA);
        assert_eq!(differences(&NUM_9_CODES[0], &NUM_9_CODES[1]), NUM_9_DELTA);
    }

    /// The bytes of bits written as text.
    fn bytes(bits: &str) -> Vec<u8> {
        let bits: Vec<u8> = bits.bytes().filter(|b| *b != b' ').collect();
        bits.chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0, |byte, (i, bit)| byte | (bit - b'0') << (7 - i))
            })
            .collect()
    }

    #[test]
    fn every_code_reads_as_its_value() {
        fn check<const SIZE: usize, const N: usize>(table: &Codes<SIZE>, codes: &[&str; N]) {
            for (value, code) in codes.iter().enumerate() {
                let data = bytes(code);
                let mut reader = BitReader::new(&data);
                assert_eq!(table.read(&mut reader), value, "{code}");
                assert_eq!(reader.position(), parse(code).1 as usize);
            }
        }
        for i in 0..2 {
            check(&ABS_LEVEL_INDEX[i], &ABS_LEVEL_CODES[i]);
            check(&NUM_5[i], &NUM_5_CODES[i]);
            check(&NUM_9[i], &NUM_9_CODES[i]);
        }
        for i in 0..5 {
            check(&FIRST_INDEX[i], &FIRST_INDEX_CODES[i]);
        }
        for i in 0..4 {
            check(&INDEX_A[i], &INDEX_A_CODES[i]);
        }
    }

    #[test]
    fn magnitudes() {
        let read = |text: &str| {
            let data = bytes(text);
            let mut reader = BitReader::new(&data);
            let mut level = AbsLevel::default();
            let value = level.read(&mut reader);
            let length = text.bytes().filter(|b| *b != b' ').count();
            assert_eq!(reader.position(), length, "{text}");
            value
        };
        assert_eq!(read("01"), 2);
        assert_eq!(read("10"), 3);
        assert_eq!(read("11 0"), 4);
        assert_eq!(read("11 1"), 5);
        assert_eq!(read("001 11"), 9);
        assert_eq!(read("0001 10"), 12);
        assert_eq!(read("00000 11"), 17);
        // The shortest escape: 4 bits.
        assert_eq!(read("00001 0000 0000"), 18);
        assert_eq!(read("00001 0000 1111"), 33);
        assert_eq!(read("00001 0001 00000"), 34);
        // 19 bits, then 22 + 7 = 29 bits, the longest.
        let zeros = "0".repeat(19);
        assert_eq!(read(&format!("00001 1111 00 {zeros}")), 2 + (1 << 19));
        let ones = "1".repeat(29);
        assert_eq!(
            read(&format!("00001 1111 11 111 {ones}")),
            2 + (1 << 29) + (1 << 29) - 1
        );
    }

    #[test]
    fn runs() {
        let read = |text: &str, most: u32| {
            let data = bytes(text);
            read_run(&mut BitReader::new(&data), most)
        };
        assert_eq!(read("0", 0), None);
        assert_eq!(read("0", 1), Some(1));
        assert_eq!(read("1", 2), Some(1));
        assert_eq!(read("0", 2), Some(2));
        assert_eq!(read("00", 3), Some(3));
        assert_eq!(read("001", 4), Some(3));
        assert_eq!(read("000", 4), Some(4));
        assert_eq!(read("0000", 5), Some(4));
        assert_eq!(read("0001 0", 6), Some(5));
        assert_eq!(read("0001 1", 6), Some(6));
        assert_eq!(read("001 1", 7), Some(4));
        assert_eq!(read("0000 1", 10), Some(6));
        assert_eq!(read("0001 11", 10), Some(10));
        assert_eq!(read("0001 111", 14), Some(14));
        assert_eq!(read("0001 000", 11), Some(7));
    }

    #[test]
    fn tables_adapt() {
        let mut two = OneOfTwo {
            discriminant: -100,
            ..OneOfTwo::default()
        };
        two.adapt();
        assert_eq!((two.table, two.discriminant), (0, -64));
        two.discriminant = 9;
        two.adapt();
        assert_eq!((two.table, two.discriminant), (1, 0));
        two.discriminant = 100;
        two.adapt();
        assert_eq!((two.table, two.discriminant), (1, 64));
        two.discriminant = -9;
        two.adapt();
        assert_eq!((two.table, two.discriminant), (0, 0));

        let mut five = OneOf::<5>::default();
        assert_eq!((five.table, five.low_delta, five.high_delta), (1, 0, 1));
        for table in 2..5usize {
            five.high = 9;
            five.adapt();
            assert_eq!(five.table, table);
            assert_eq!(five.low_delta, table - 1);
            assert_eq!(five.high_delta, table.min(3));
        }
        five.high = 1000;
        five.low = 1000;
        five.adapt();
        assert_eq!((five.table, five.low, five.high), (4, 64, 64));
        for table in (0..4usize).rev() {
            five.low = -9;
            five.adapt();
            assert_eq!(five.table, table);
            assert_eq!(five.low_delta, table.saturating_sub(1));
            assert_eq!(five.high_delta, table);
        }
        five.low = -9;
        five.adapt();
        assert_eq!((five.table, five.low), (0, -9));
    }
}
