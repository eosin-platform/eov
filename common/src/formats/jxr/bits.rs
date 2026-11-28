//! Bits of a codestream, most significant first.

/// Reads bits from a byte slice. Past the end it reads zeros; callers ask
/// [`BitReader::overrun`] when it matters (after each macroblock), so
/// reading itself cannot fail.
#[derive(Debug, Clone)]
pub(super) struct BitReader<'a> {
    data: &'a [u8],
    /// Bytes taken from `data` into `window`, including the zeros that
    /// stand for bytes past its end.
    taken: usize,
    /// The next bits, from the most significant end.
    window: u64,
    /// How many bits of `window` are valid.
    valid: u32,
}

impl<'a> BitReader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            taken: 0,
            window: 0,
            valid: 0,
        }
    }

    /// Makes at least 32 bits valid.
    #[inline(always)]
    fn fill(&mut self) {
        if self.valid < 32 {
            let word = match self.data.get(self.taken..).and_then(<[u8]>::first_chunk) {
                Some(bytes) => u32::from_be_bytes(*bytes),
                None => self.last_word(),
            };
            self.window |= u64::from(word) << (32 - self.valid);
            self.taken = self.taken.saturating_add(4);
            self.valid += 32;
        }
    }

    /// The word at `taken` where fewer than four bytes are left: those
    /// bytes, then zeros.
    #[cold]
    fn last_word(&self) -> u32 {
        let mut bytes = [0u8; 4];
        let rest = self.data.get(self.taken..).unwrap_or(&[]);
        for (out, byte) in bytes.iter_mut().zip(rest) {
            *out = *byte;
        }
        u32::from_be_bytes(bytes)
    }

    /// The next `count` bits (at most 32) without consuming them.
    #[inline(always)]
    pub(super) fn peek(&mut self, count: u32) -> u32 {
        debug_assert!(count <= 32);
        self.fill();
        ((self.window >> 32) >> (32 - count)) as u32
    }

    /// Consumes `count` bits (at most 32) that [`BitReader::peek`] showed.
    #[inline(always)]
    pub(super) fn skip(&mut self, count: u32) {
        debug_assert!(count <= self.valid);
        self.window <<= count;
        self.valid -= count;
    }

    /// Reads an unsigned number of `count` bits (at most 32).
    #[inline(always)]
    pub(super) fn bits(&mut self, count: u32) -> u32 {
        let value = self.peek(count);
        self.skip(count);
        value
    }

    /// Reads one bit.
    #[inline(always)]
    pub(super) fn flag(&mut self) -> bool {
        self.bits(1) != 0
    }

    /// How many bits have been consumed.
    pub(super) fn position(&self) -> usize {
        self.taken
            .saturating_mul(8)
            .saturating_sub(self.valid as usize)
    }

    /// Skips to the next byte boundary and returns its position in bytes.
    pub(super) fn align(&mut self) -> usize {
        let odd = (self.position() % 8) as u32;
        if odd != 0 {
            self.bits(8 - odd);
        }
        self.position() / 8
    }

    /// The whole bytes that have not been consumed at all.
    pub(super) fn left_over(&self) -> usize {
        self.data.len().saturating_sub(self.position().div_ceil(8))
    }

    /// Whether bits past the end of the data have been consumed.
    #[inline]
    pub(super) fn overrun(&self) -> bool {
        self.position() > self.data.len().saturating_mul(8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_come_most_significant_first() {
        let data = [0b1010_0101, 0xFF, 0x00, 0x12, 0x34, 0x56, 0x78];
        let mut reader = BitReader::new(&data);
        assert!(reader.flag());
        assert_eq!(reader.bits(3), 0b010);
        assert_eq!(reader.bits(0), 0);
        assert_eq!(reader.bits(4), 0b0101);
        assert_eq!(reader.peek(8), 0xFF);
        assert_eq!(reader.bits(16), 0xFF00);
        assert_eq!(reader.position(), 24);
        assert_eq!(reader.bits(32), 0x1234_5678);
        assert!(!reader.overrun());
        assert_eq!(reader.bits(32), 0, "zeros past the end");
        assert!(reader.overrun());
    }

    #[test]
    fn alignment_and_exact_ends() {
        let data = [0xA0, 0x0F];
        let mut reader = BitReader::new(&data);
        assert_eq!(reader.align(), 0);
        reader.bits(3);
        assert_eq!(reader.align(), 1);
        assert_eq!(reader.bits(8), 0x0F);
        assert_eq!(reader.position(), 16);
        assert!(!reader.overrun(), "exactly at the end");
        assert_eq!(reader.left_over(), 0);
        reader.bits(1);
        assert!(reader.overrun());
        assert_eq!(reader.left_over(), 0);
        let mut bytes = BitReader::new(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(bytes.left_over(), 6);
        bytes.bits(17);
        assert_eq!(bytes.left_over(), 3);
        let mut empty = BitReader::new(&[]);
        assert!(!empty.overrun());
        assert!(!empty.flag());
        assert!(empty.overrun());
    }

    /// Every split of the data into reads gives the same bits.
    #[test]
    fn reads_of_every_size_agree() {
        let data: Vec<u8> = (0..64u32)
            .map(|i| (i.wrapping_mul(0x9E37_79B1) >> 24) as u8)
            .collect();
        let bit = |at: usize| u64::from(data[at / 8] >> (7 - at % 8) & 1);
        for size in 1..=32u32 {
            let mut reader = BitReader::new(&data);
            let mut at = 0;
            while at + size as usize <= data.len() * 8 {
                let expected = (0..size as usize).fold(0, |v, i| v << 1 | bit(at + i));
                assert_eq!(u64::from(reader.bits(size)), expected, "{size} at {at}");
                at += size as usize;
            }
        }
    }
}
