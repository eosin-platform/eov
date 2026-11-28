//! Philips' codeblock compression ("Hulsken" compression, after Bas
//! Hulsken's paper "Fast Compression Method for Medical Images on the
//! Web", arXiv:2005.08713).
//!
//! Ported from libisyntax's `isyntax_hulsken_decompress()` (see
//! `LICENSE-libisyntax.txt` in this directory for its copyright notice and
//! licence, and the commit it was ported from). The port keeps the bitstream
//! semantics exactly and adds bounds checks: a damaged codeblock fails with
//! an error instead of reading past its buffer.
//!
//! A codeblock holds the wavelet coefficients of one tile, one colour
//! component and one scale: one band (LL, only at the coarsest scale) or
//! three (the high-pass bands HL, LH and HH), each `block_width ×
//! block_height` 16-bit sign-magnitude integers. They are stored as
//! bitplanes (one bit of every coefficient per plane), Huffman-coded byte by
//! byte with run-length coded zeros:
//!
//! - compressor 1 (`UFS_IMAGE_BLOCK_COMPRESSION_METHOD` 16): a 32-bit message
//!   length, the zero-run symbol and counter width, the Huffman tree, the
//!   message. Planes are stored per band: sign, then bit 0 up to bit 14. When
//!   some planes are left out, the message ends with one 16-bit mask per band
//!   saying which are present.
//! - compressor 2 (19): one 16-bit plane mask per band first, the zero-run
//!   symbol and counter width, a table of plane offsets (for progressive
//!   decoding; skipped here), the Huffman tree, the message. Planes are
//!   interleaved over the bands: sign, then bit 14 down to bit 0.
//!
//! Inside a plane the coefficients come in 4 × 4 squares, in raster order.

/// The codeblock compressors eov decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Compressor {
    /// `UFS_IMAGE_BLOCK_COMPRESSION_METHOD` 16.
    V1,
    /// `UFS_IMAGE_BLOCK_COMPRESSION_METHOD` 19.
    V2,
}

impl Compressor {
    /// The compressor of a `UFS_IMAGE_BLOCK_COMPRESSION_METHOD` value.
    pub(crate) fn from_method(method: u32) -> Option<Self> {
        match method {
            16 => Some(Self::V1),
            19 => Some(Self::V2),
            _ => None,
        }
    }
}

/// Codes up to this long are decoded with one table lookup.
const FAST_BITS: u32 = 11;
/// Longest Huffman code accepted. Optimal codes for the at most 3 × 2^19
/// bytes of a message are much shorter; longer ones mean a damaged block.
const MAX_CODE_BITS: u32 = 32;
/// Widest zero-run counter accepted (real files use a few bits).
const MAX_ZERO_COUNTER_BITS: u32 = 24;

/// A fast-table entry that sends the decoder to the long codes.
const SLOW: u16 = u16::MAX;

/// A bitstream read least significant bit first, as one long
/// little-endian integer; zeros past its end.
struct Bits<'a> {
    data: &'a [u8],
}

impl Bits<'_> {
    /// 57 to 64 bits starting at bit `pos`, the next bit lowest.
    #[inline]
    fn peek(&self, pos: u64) -> u64 {
        let byte = (pos / 8) as usize;
        let raw = match self.data.get(byte..byte.saturating_add(8)) {
            Some(bytes) => u64::from_le_bytes(bytes.try_into().unwrap_or([0; 8])),
            None => {
                let mut bytes = [0u8; 8];
                if let Some(rest) = self.data.get(byte..) {
                    bytes[..rest.len()].copy_from_slice(rest);
                }
                u64::from_le_bytes(bytes)
            }
        };
        raw >> (pos % 8)
    }
}

/// A codeblock's Huffman code: a fast table for codes of up to
/// [`FAST_BITS`] bits, a list for the longer ones.
struct Huffman {
    /// Indexed by the next [`FAST_BITS`] bits: `symbol | length << 8`, or
    /// [`SLOW`].
    fast: Vec<u16>,
    /// (code, length, symbol) of the codes longer than [`FAST_BITS`].
    long: Vec<(u32, u32, u8)>,
    /// Code and length of each symbol present.
    codes: [Option<(u32, u32)>; 256],
}

impl Huffman {
    /// Reads the tree that starts at bit `*pos`: a pre-order walk where a 0
    /// bit descends to the left child and a 1 bit is a leaf, followed by
    /// its 8-bit symbol. A code's first bit is its lowest.
    fn read(bits: &Bits<'_>, pos: &mut u64, end: u64) -> Result<Self, String> {
        let mut huffman = Self {
            fast: vec![SLOW; 1 << FAST_BITS],
            long: Vec::new(),
            codes: [None; 256],
        };
        let mut code: u32 = 0;
        let mut code_size: u32 = 0;
        let mut leaves = 0usize;
        loop {
            if *pos >= end {
                return Err("its Huffman table runs past its end".into());
            }
            let mut blob = bits.peek(*pos);
            let mut advance = 1u64;
            while blob & 1 == 0 {
                advance += 1;
                blob >>= 1;
                code_size += 1;
                if code_size > MAX_CODE_BITS {
                    return Err(format!(
                        "its Huffman table has a code longer than {MAX_CODE_BITS} bits"
                    ));
                }
            }
            blob >>= 1;
            let symbol = blob as u8;
            advance += 8;
            *pos += advance;
            leaves += 1;
            if leaves > 256 || huffman.codes[usize::from(symbol)].is_some() {
                return Err(format!("its Huffman table lists symbol {symbol} twice"));
            }
            huffman.codes[usize::from(symbol)] = Some((code, code_size));
            if code_size <= FAST_BITS {
                // A tree that is a single leaf has a code of length 0; each
                // symbol then takes one bit (as libisyntax reads it).
                let entry = u16::from(symbol) | (code_size.max(1) as u16) << 8;
                for extension in 0..1u32 << (FAST_BITS - code_size) {
                    huffman.fast[((extension << code_size) | code) as usize] = entry;
                }
            } else {
                huffman.long.push((code, code_size, symbol));
            }
            if code_size == 0 {
                break;
            }
            // Back up to the deepest left branch and take the right one.
            let mut high = 1u32 << (code_size - 1);
            while code & high != 0 {
                code_size -= 1;
                if code_size == 0 {
                    break;
                }
                code &= high - 1;
                high >>= 1;
            }
            if code_size == 0 {
                break;
            }
            code |= high;
        }
        Ok(huffman)
    }

    /// The symbol whose code starts `blob`, and the code's length.
    #[inline]
    fn decode(&self, blob: u64) -> Option<(u8, u32)> {
        let entry = self.fast[(blob & ((1 << FAST_BITS) - 1)) as usize];
        if entry != SLOW {
            return Some((entry as u8, u32::from(entry >> 8)));
        }
        self.long
            .iter()
            .find(|(code, length, _)| blob & ((1u64 << length) - 1) == u64::from(*code))
            .map(|&(_, length, symbol)| (symbol, length))
    }
}

/// `byte` spread over eight lanes, bit `k` in lane `k`.
const fn spread_table() -> [[u16; 8]; 256] {
    let mut table = [[0u16; 8]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut bit = 0;
        while bit < 8 {
            table[byte][bit] = ((byte >> bit) & 1) as u16;
            bit += 1;
        }
        byte += 1;
    }
    table
}

static SPREAD: [[u16; 8]; 256] = spread_table();

/// Decodes the codeblock `data` into `out`: `bands` (1 or 3) planes of
/// `block_width × block_height` coefficients, one after the other.
///
/// Blocks of at most 8 bytes are empty (all zero), as in libisyntax.
pub(crate) fn decompress(
    data: &[u8],
    block_width: usize,
    block_height: usize,
    bands: usize,
    compressor: Compressor,
    out: &mut [i16],
) -> Result<(), String> {
    let area = block_width * block_height;
    if !(bands == 1 || bands == 3)
        || !block_width.is_multiple_of(4)
        || !block_height.is_multiple_of(4)
        || area == 0
        || out.len() != bands * area
    {
        return Err(format!(
            "cannot decode {bands} bands of {block_width} × {block_height} coefficients"
        ));
    }
    out.fill(0);
    if data.len() <= 8 {
        return Ok(());
    }
    let bits = Bits { data };
    let end = data.len() as u64 * 8;
    let bytes_per_plane = area / 8;
    let mut pos: u64 = 0;
    let mut masks = [0xFFFFu16; 3];
    let serialized_length: u64 = match compressor {
        Compressor::V1 => {
            pos += 32;
            u64::from(u32::from_le_bytes([data[0], data[1], data[2], data[3]]))
        }
        Compressor::V2 => {
            for (band, mask) in masks.iter_mut().take(bands).enumerate() {
                *mask = u16::from_le_bytes([data[2 * band], data[2 * band + 1]]);
            }
            pos += 16 * bands as u64;
            let planes: u32 = masks[..bands].iter().map(|mask| mask.count_ones()).sum();
            u64::from(planes) * bytes_per_plane as u64
        }
    };
    // libisyntax's limit: twice the size of the decoded coefficients.
    let limit = 2 * (bands * area * 2) as u64;
    if serialized_length > limit {
        return Err(format!(
            "it declares a {serialized_length}-byte message (at most {limit})"
        ));
    }
    if serialized_length == 0 {
        return Ok(());
    }
    let zero_run_symbol = (bits.peek(pos) & 0xFF) as u8;
    let zero_counter_bits = ((bits.peek(pos + 8)) & 0xFF) as u32;
    pos += 16;
    if zero_counter_bits > MAX_ZERO_COUNTER_BITS {
        return Err(format!(
            "its zero-run counter is {zero_counter_bits} bits wide"
        ));
    }
    if compressor == Compressor::V2 {
        // Offsets of the planes, for progressive decoding: skipped.
        let present = masks[..bands].iter().fold(0u16, |all, mask| all | mask);
        let pointers = u64::from(present.count_ones().saturating_sub(1));
        let pointer_bits = u64::from(serialized_length.ilog2()) + 5;
        pos += pointers * pointer_bits;
    }

    let huffman = Huffman::read(&bits, &mut pos, end)?;

    let length = serialized_length as usize;
    let mut message = vec![0u8; length];
    let (zero_run_code, zero_run_code_size) = huffman.codes[usize::from(zero_run_symbol)]
        .map_or((0, 1), |(code, size)| (u64::from(code), size.max(1)));
    let zero_run_code_mask = (1u64 << zero_run_code_size) - 1;
    let counter_mask = (1u64 << zero_counter_bits) - 1;
    let zero_run_extra = u64::from(compressor == Compressor::V2);
    let mut written: u64 = 0;
    while pos < end && written < serialized_length {
        let blob = bits.peek(pos);
        let Some((symbol, code_size)) = huffman.decode(blob) else {
            return Err(format!("it holds an unknown Huffman code at bit {pos}"));
        };
        pos += u64::from(code_size);
        if symbol == zero_run_symbol {
            let mut zeros = bits.peek(pos) & counter_mask;
            pos += u64::from(zero_counter_bits);
            if zeros == 0 {
                // A run of no zeros is the zero-run symbol itself.
                message[written as usize] = symbol;
                written += 1;
                continue;
            }
            // Version 2 stores the count minus one.
            let mut run = zeros + zero_run_extra;
            if written + run < serialized_length && pos < end {
                // Each further zero-run symbol adds counter bits to the run.
                loop {
                    let blob = bits.peek(pos);
                    if blob & zero_run_code_mask != zero_run_code {
                        break;
                    }
                    let extra = (blob >> zero_run_code_size) & counter_mask;
                    zeros = (zeros << zero_counter_bits) | extra;
                    pos += u64::from(zero_run_code_size + zero_counter_bits);
                    run = zeros + zero_run_extra;
                    if written + run >= serialized_length || pos >= end {
                        break;
                    }
                }
            }
            // The message is zeroed already.
            written = written.saturating_add(run);
        } else {
            message[written as usize] = symbol;
            written += 1;
        }
    }
    // A final run of zeros may reach past the end of the message.
    if written < serialized_length {
        return Err(format!(
            "its message ends after {written} of {serialized_length} bytes"
        ));
    }

    let mut planes: usize = masks[..bands].iter().map(|m| m.count_ones() as usize).sum();
    if compressor == Compressor::V1 {
        let full = 16 * bands * bytes_per_plane;
        if length != full {
            // Planes are left out: the band masks end the message.
            let trailer = 2 * bands;
            if length < trailer {
                return Err(format!(
                    "its {length}-byte message does not hold {bands} bands of planes"
                ));
            }
            for (band, mask) in masks.iter_mut().take(bands).enumerate() {
                let at = length - trailer + 2 * band;
                *mask = u16::from_le_bytes([message[at], message[at + 1]]);
            }
            planes = masks[..bands].iter().map(|m| m.count_ones() as usize).sum();
            if planes * bytes_per_plane + trailer != length {
                return Err(format!(
                    "its {length}-byte message does not match its {planes} planes"
                ));
            }
        }
    }
    if planes * bytes_per_plane > length {
        return Err(format!(
            "its {length}-byte message is too short for {planes} planes"
        ));
    }

    // Unpack the planes, in the order of the compressor.
    let mut coefficients = vec![0u16; bands * area];
    let mut plane_index = 0usize;
    let mut unpack = |band: usize, bit: u32| {
        let shift = match compressor {
            // Sign, then bit 0 up to bit 14.
            Compressor::V1 => {
                if bit == 0 {
                    15
                } else {
                    bit - 1
                }
            }
            // Sign, then bit 14 down to bit 0.
            Compressor::V2 => 15 - bit,
        };
        let plane = &message[plane_index * bytes_per_plane..(plane_index + 1) * bytes_per_plane];
        let target = &mut coefficients[band * area..(band + 1) * area];
        for (lanes, &byte) in target.as_chunks_mut::<8>().0.iter_mut().zip(plane) {
            if byte != 0 {
                for (lane, &bit) in lanes.iter_mut().zip(&SPREAD[usize::from(byte)]) {
                    *lane |= bit << shift;
                }
            }
        }
        plane_index += 1;
    };
    match compressor {
        Compressor::V1 => {
            for (band, mask) in masks.iter().enumerate().take(bands) {
                for bit in 0..16 {
                    if mask & (1 << bit) != 0 {
                        unpack(band, bit);
                    }
                }
            }
        }
        Compressor::V2 => {
            for bit in 0..16 {
                for (band, mask) in masks.iter().enumerate().take(bands) {
                    if mask & (1 << bit) != 0 {
                        unpack(band, bit);
                    }
                }
            }
        }
    }

    // 4 × 4 squares to rows, sign-magnitude to two's complement.
    let squares_per_row = block_width / 4;
    for (band, mask) in masks.iter().enumerate().take(bands) {
        if *mask == 0 {
            continue;
        }
        let source = &coefficients[band * area..(band + 1) * area];
        let target = &mut out[band * area..(band + 1) * area];
        for (square, values) in source.as_chunks::<16>().0.iter().enumerate() {
            let x = (square % squares_per_row) * 4;
            let y = (square / squares_per_row) * 4;
            for (row, four) in values.as_chunks::<4>().0.iter().enumerate() {
                let at = (y + row) * block_width + x;
                for (dst, &value) in target[at..at + 4].iter_mut().zip(four) {
                    *dst = sign_magnitude(value);
                }
            }
        }
    }
    Ok(())
}

/// A 16-bit sign-magnitude integer as two's complement (`0x8002` is -2).
#[inline]
pub(crate) fn sign_magnitude(value: u16) -> i16 {
    let magnitude = (value & 0x7FFF) as i16;
    if value & 0x8000 != 0 {
        -magnitude
    } else {
        magnitude
    }
}
