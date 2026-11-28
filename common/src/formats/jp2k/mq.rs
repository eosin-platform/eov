//! The entropy decoders of coding passes: the MQ arithmetic decoder (T.800
//! Annex C) and the raw bits of selective arithmetic coding bypass (D.6).

/// A state of the probability estimation (a row of T.800 Table C.2) for one
/// more probable symbol.
#[derive(Clone, Copy)]
struct State {
    /// The probability of the less probable symbol.
    qe: u16,
    /// The state after the more and after the less probable symbol.
    after_mps: u8,
    after_lps: u8,
}

/// T.800 Table C.2: Qe, NMPS, NLPS and SWITCH.
const TABLE: [(u16, u8, u8, u8); 47] = [
    (0x5601, 1, 1, 1),
    (0x3401, 2, 6, 0),
    (0x1801, 3, 9, 0),
    (0x0AC1, 4, 12, 0),
    (0x0521, 5, 29, 0),
    (0x0221, 38, 33, 0),
    (0x5601, 7, 6, 1),
    (0x5401, 8, 14, 0),
    (0x4801, 9, 14, 0),
    (0x3801, 10, 14, 0),
    (0x3001, 11, 17, 0),
    (0x2401, 12, 18, 0),
    (0x1C01, 13, 20, 0),
    (0x1601, 29, 21, 0),
    (0x5601, 15, 14, 1),
    (0x5401, 16, 14, 0),
    (0x5101, 17, 15, 0),
    (0x4801, 18, 16, 0),
    (0x3801, 19, 17, 0),
    (0x3401, 20, 18, 0),
    (0x3001, 21, 19, 0),
    (0x2801, 22, 19, 0),
    (0x2401, 23, 20, 0),
    (0x2201, 24, 21, 0),
    (0x1C01, 25, 22, 0),
    (0x1801, 26, 23, 0),
    (0x1601, 27, 24, 0),
    (0x1401, 28, 25, 0),
    (0x1201, 29, 26, 0),
    (0x1101, 30, 27, 0),
    (0x0AC1, 31, 28, 0),
    (0x09C1, 32, 29, 0),
    (0x08A1, 33, 30, 0),
    (0x0521, 34, 31, 0),
    (0x0441, 35, 32, 0),
    (0x02A1, 36, 33, 0),
    (0x0221, 37, 34, 0),
    (0x0141, 38, 35, 0),
    (0x0111, 39, 36, 0),
    (0x0085, 40, 37, 0),
    (0x0049, 41, 38, 0),
    (0x0025, 42, 39, 0),
    (0x0015, 43, 40, 0),
    (0x0009, 44, 41, 0),
    (0x0005, 45, 42, 0),
    (0x0001, 45, 43, 0),
    (0x5601, 46, 46, 0),
];

/// The states, indexed by twice the row of the table plus the more probable
/// symbol. (Indexing with a byte needs no bounds check; the rest of the
/// entries are unused.)
static STATES: [State; 256] = states();

const fn states() -> [State; 256] {
    let unused = State {
        qe: 0x5601,
        after_mps: 0,
        after_lps: 0,
    };
    let mut states = [unused; 256];
    let mut row = 0;
    while row < TABLE.len() {
        let (qe, after_mps, after_lps, switch) = TABLE[row];
        let mut mps = 0;
        while mps < 2 {
            states[2 * row + mps as usize] = State {
                qe,
                after_mps: 2 * after_mps + mps,
                after_lps: 2 * after_lps + (mps ^ switch),
            };
            mps += 1;
        }
        row += 1;
    }
    states
}

/// A context: an index into [`STATES`]. This is the context whose state is
/// `row` of the table, with 0 as the more probable symbol.
pub(super) const fn context(row: u8) -> u8 {
    2 * row
}

/// The MQ decoder. Past the end of its data it reads 0xFF bytes, as T.800
/// D.4.1 says.
#[derive(Clone, Copy)]
pub(super) struct Mq<'a> {
    data: &'a [u8],
    /// The next byte to read.
    at: usize,
    /// The byte read last.
    last: u8,
    /// The size of the interval.
    a: u32,
    /// The code register: the top half is compared, bits move up from the
    /// bottom half.
    c: u32,
    /// Shifts until the next byte is read.
    shifts: u32,
}

impl<'a> Mq<'a> {
    /// Starts decoding `data`, a codeword segment (T.800 C.3.5).
    pub fn new(data: &'a [u8]) -> Self {
        let first = data.first().copied().unwrap_or(0xFF);
        let mut mq = Self {
            data,
            at: 1,
            last: first,
            a: 0x8000,
            c: u32::from(first) << 16,
            shifts: 0,
        };
        mq.read_byte();
        mq.c <<= 7;
        mq.shifts -= 7;
        mq
    }

    /// Whether bytes past the end of the data have been read (or may have
    /// been, after an 0xFF at the end).
    pub fn is_past_end(&self) -> bool {
        self.at > self.data.len() || (self.at == self.data.len() && self.last == 0xFF)
    }

    /// Feeds the next byte to the code register (T.800 C.3.4). After an
    /// 0xFF byte the next holds seven bits, or is a marker, which ends the
    /// data.
    #[inline(always)]
    fn read_byte(&mut self) {
        let next = self.data.get(self.at).copied().unwrap_or(0xFF);
        if self.last == 0xFF {
            if next > 0x8F {
                self.c = self.c.wrapping_add(0xFF00);
                self.shifts = 8;
                return;
            }
            self.c = self.c.wrapping_add(u32::from(next) << 9);
            self.shifts = 7;
        } else {
            self.c = self.c.wrapping_add(u32::from(next) << 8);
            self.shifts = 8;
        }
        self.last = next;
        self.at += 1;
    }

    /// Decodes a symbol in `context` (T.800 C.3.2).
    #[inline(always)]
    pub fn decode(&mut self, context: &mut u8) -> u32 {
        let state = STATES[usize::from(*context)];
        let mps = u32::from(*context & 1);
        let qe = u32::from(state.qe);
        // The interval is at least 0x8000, larger than any qe.
        self.a -= qe;
        // The less probable symbol has the lower part of the interval,
        // unless that is the larger one.
        let exchanged = self.a < qe;
        let lower = self.c >> 16 < qe;
        if lower {
            self.a = qe;
        } else {
            self.c -= qe << 16;
            if self.a & 0x8000 != 0 {
                return mps;
            }
        }
        let symbol = if lower == exchanged {
            *context = state.after_mps;
            mps
        } else {
            *context = state.after_lps;
            mps ^ 1
        };
        self.renormalise();
        symbol
    }

    /// Scales the interval up to at least 0x8000 (T.800 C.3.3).
    #[inline(always)]
    fn renormalise(&mut self) {
        let mut shift = self.a.leading_zeros().saturating_sub(16);
        loop {
            if self.shifts == 0 {
                self.read_byte();
            }
            let now = shift.min(self.shifts);
            self.a <<= now;
            self.c <<= now;
            self.shifts -= now;
            shift -= now;
            if shift == 0 {
                break;
            }
        }
    }
}

/// Raw bits, most significant first; after an 0xFF byte the next holds
/// seven. Past the end of the data every bit is 1.
#[derive(Clone, Copy)]
pub(super) struct RawBits<'a> {
    data: &'a [u8],
    at: usize,
    last: u8,
    left: u32,
}

impl<'a> RawBits<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            at: 0,
            last: 0,
            left: 0,
        }
    }

    #[inline(always)]
    pub fn bit(&mut self) -> u32 {
        if self.left == 0 {
            self.left = if self.last == 0xFF { 7 } else { 8 };
            self.last = self.data.get(self.at).copied().unwrap_or(0xFF);
            self.at += 1;
        }
        self.left -= 1;
        u32::from(self.last >> self.left) & 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The test sequence of the MQ coder's specification (ISO/IEC 14492
    /// Annex H.2), which uses one context.
    #[test]
    fn the_standards_test_sequence_decodes() {
        let encoded = [
            0x84, 0xC7, 0x3B, 0xFC, 0xE1, 0xA1, 0x43, 0x04, 0x02, 0x20, 0x00, 0x00, 0x41, 0x0D,
            0xBB, 0x86, 0xF4, 0x31, 0x7F, 0xFF, 0x88, 0xFF, 0x37, 0x47, 0x1A, 0xDB, 0x6A, 0xDF,
            0xFF, 0xAC,
        ];
        let expected = [
            0x00, 0x02, 0x00, 0x51, 0x00, 0x00, 0x00, 0xC0, 0x03, 0x52, 0x87, 0x2A, 0xAA, 0xAA,
            0xAA, 0xAA, 0x82, 0xC0, 0x20, 0x00, 0xFC, 0xD7, 0x9E, 0xF6, 0xBF, 0x7F, 0xED, 0x90,
            0x4F, 0x46, 0xA3, 0xBF,
        ];
        let mut mq = Mq::new(&encoded);
        let mut state = context(0);
        let decoded: Vec<u8> = (0..expected.len())
            .map(|_| (0..8).fold(0, |byte, _| byte << 1 | mq.decode(&mut state) as u8))
            .collect();
        assert_eq!(decoded, expected);
    }

    #[test]
    fn decoders_go_on_past_the_end_of_their_data() {
        for (data, past_end) in [
            (&[][..], true),
            (&[0xFF], true),
            (&[0x00], true),
            (&[0x12, 0x34, 0x56], true),
            // A marker ends the data early.
            (&[0xFF, 0xFF], false),
            (&[0xFF, 0x90, 1], false),
        ] {
            let mut mq = Mq::new(data);
            let mut states = [context(0), context(4), context(46)];
            for i in 0..10_000 {
                mq.decode(&mut states[i % 3]);
            }
            assert_eq!(mq.is_past_end(), past_end, "{data:?}");
            let mut raw = RawBits::new(data);
            for _ in 0..1000 {
                raw.bit();
            }
        }
        let mut raw = RawBits::new(&[]);
        assert!((0..100).all(|_| raw.bit() == 1));
        // After 0xFF the top bit of the next byte is skipped.
        let mut raw = RawBits::new(&[0xFF, 0x40, 0x81]);
        let bits: Vec<u32> = (0..23).map(|_| raw.bit()).collect();
        assert_eq!(
            bits,
            [
                1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1
            ]
        );
    }
}
