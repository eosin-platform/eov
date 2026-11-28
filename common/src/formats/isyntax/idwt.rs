//! The inverse wavelet transform of a tile.
//!
//! iSyntax uses the reversible 5/3 (LeGall) wavelet of JPEG 2000, with the
//! low-pass samples on odd coordinates (OpenJPEG's `cas = 1`). A tile of
//! scale `s` is rebuilt from its four bands (LL, HL, LH, HH; `bw × bh`
//! coefficients each) plus a margin of [`PAD`] coefficients of each band
//! from the eight tiles around it, so that tiles join without seams. The
//! `2 bw × 2 bh` result, from [`FIRST_VALID`] on, is the tile's image at
//! scale `s`, and also the LL band of its four children at scale `s - 1`.
//!
//! Ported from libisyntax's `isyntax_idwt()` and
//! `isyntax_idwt_tile_for_color_channel()`, whose 1-D lifting is
//! OpenJPEG's `opj_idwt53_h_cas1()` (see `LICENSE-libisyntax.txt` in this
//! directory for both copyright notices and licences). The arithmetic is
//! that of the scalar C code: intermediate sums in 32 bits, every stored
//! value truncated to 16 bits.

/// Coefficients of each band taken from each neighbouring tile.
pub(crate) const PAD: usize = 4;

/// First valid row and column of the reconstructed tile.
pub(crate) const FIRST_VALID: usize = 7;

/// A `bw × bh` block of coefficients inside a larger buffer.
#[derive(Clone, Copy)]
pub(crate) struct Block<'a> {
    pub data: &'a [i16],
    /// Index of the block's first coefficient.
    pub offset: usize,
    /// Distance between rows.
    pub stride: usize,
}

impl Block<'_> {
    fn row(&self, y: usize, x: usize, len: usize) -> &[i16] {
        let start = self.offset + y * self.stride + x;
        &self.data[start..start + len]
    }
}

/// What a tile contributes to the reconstruction of one colour of itself
/// and its neighbours: its LL band and its three high-pass bands, where it
/// has them. A missing LL band counts as white (255 for Y, 0 for Co and
/// Cg), missing high-pass bands as zeros, as in libisyntax.
#[derive(Clone, Copy, Default)]
pub(crate) struct Bands<'a> {
    pub ll: Option<Block<'a>>,
    pub h: Option<[Block<'a>; 3]>,
}

/// Inverse 5/3 lifting of `line` in place: the low-pass band is its first
/// half and the high-pass band its second half, and the first output
/// sample lies on an odd coordinate. `line` has an even length of at least
/// 4; `tmp` is at least as long.
fn lift(line: &mut [i16], tmp: &mut [i16]) {
    let len = line.len();
    debug_assert!(len >= 4 && len.is_multiple_of(2) && tmp.len() >= len);
    let sn = len / 2;
    let (low, high) = line.split_at(sn);
    let w = |v: i16| i32::from(v);
    let mut s1 = high[1];
    let mut dc = (w(low[0]) - ((w(high[0]) + w(s1) + 2) >> 2)) as i16;
    tmp[0] = (w(high[0]) + w(dc)) as i16;
    let mut i = 1;
    let mut j = 1;
    while i < len - 3 {
        let s2 = high[j + 1];
        let dn = (w(low[j]) - ((w(s1) + w(s2) + 2) >> 2)) as i16;
        tmp[i] = dc;
        tmp[i + 1] = (w(s1) + ((w(dn) + w(dc)) >> 1)) as i16;
        dc = dn;
        s1 = s2;
        i += 2;
        j += 1;
    }
    tmp[i] = dc;
    let dn = (w(low[sn - 1]) - ((w(s1) + 1) >> 1)) as i16;
    tmp[len - 2] = (w(s1) + ((w(dn) + w(dc)) >> 1)) as i16;
    tmp[len - 1] = dn;
    line.copy_from_slice(&tmp[..len]);
}

/// Scratch space for [`reconstruct`].
pub(crate) struct Scratch {
    buffer: Vec<i16>,
    transposed: Vec<i16>,
    line: Vec<i16>,
}

impl Scratch {
    pub(crate) fn new(bw: usize, bh: usize) -> Self {
        let (width, height) = (2 * (bw + 2 * PAD), 2 * (bh + 2 * PAD));
        Self {
            buffer: vec![0; width * height],
            transposed: vec![0; width * height],
            line: vec![0; width.max(height)],
        }
    }
}

/// Rebuilds colour `colour` (0 Y, 1 Co, 2 Cg) of a tile from the bands of
/// the 3 × 3 tiles around it (`tiles[3 * row + column]`, the tile itself
/// in the middle; `None` for tiles outside the image or without data) into
/// `out`, `2 bw × 2 bh` values.
pub(crate) fn reconstruct(
    colour: usize,
    tiles: &[Option<Bands<'_>>; 9],
    bw: usize,
    bh: usize,
    scratch: &mut Scratch,
    out: &mut [i16],
) {
    let (qw, qh) = (bw + 2 * PAD, bh + 2 * PAD);
    let (width, height) = (2 * qw, 2 * qh);
    let buffer = &mut scratch.buffer;
    buffer.fill(0);
    if colour == 0 {
        // The Y of missing LL coefficients is white.
        for row in buffer.chunks_exact_mut(width).take(qh) {
            row[..qw].fill(255);
        }
    }
    // Quadrants: LL | HL over LH | HH.
    let quadrants = [(0, 0), (qw, 0), (0, qh), (qw, qh)];
    for (index, tile) in tiles.iter().enumerate() {
        let Some(tile) = tile else {
            continue;
        };
        // Which part of the neighbour's blocks, and where it goes.
        let span = |offset: usize, size: usize| match offset {
            0 => (size - PAD, 0, PAD),
            1 => (0, PAD, size),
            _ => (0, PAD + size, PAD),
        };
        let (source_x, target_x, columns) = span(index % 3, bw);
        let (source_y, target_y, rows) = span(index / 3, bh);
        let mut copy = |block: &Block<'_>, (qx, qy): (usize, usize)| {
            for row in 0..rows {
                let start = (qy + target_y + row) * width + qx + target_x;
                buffer[start..start + columns].copy_from_slice(block.row(
                    source_y + row,
                    source_x,
                    columns,
                ));
            }
        };
        if let Some(ll) = &tile.ll {
            copy(ll, quadrants[0]);
        }
        if let Some(h) = &tile.h {
            for (band, quadrant) in h.iter().zip(&quadrants[1..]) {
                copy(band, *quadrant);
            }
        }
    }
    // Rows, then columns (as rows of the transposed buffer).
    let line = &mut scratch.line;
    for row in buffer.chunks_exact_mut(width) {
        lift(row, line);
    }
    let transposed = &mut scratch.transposed;
    for (y, row) in buffer.chunks_exact(width).enumerate() {
        for (x, &value) in row.iter().enumerate() {
            transposed[x * height + y] = value;
        }
    }
    for column in transposed.chunks_exact_mut(height) {
        lift(column, line);
    }
    let (out_width, out_height) = (2 * bw, 2 * bh);
    debug_assert_eq!(out.len(), out_width * out_height);
    for x in 0..out_width {
        let column = &transposed[(FIRST_VALID + x) * height + FIRST_VALID..][..out_height];
        for (y, &value) in column.iter().enumerate() {
            out[y * out_width + x] = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Forward 5/3 lifting with the low-pass samples on odd coordinates
    /// and symmetric extension, the inverse of [`lift`]: low band first.
    fn forward(signal: &[i16]) -> Vec<i16> {
        let n = signal.len();
        let x = |i: isize| -> i32 {
            // Whole-sample symmetric extension.
            let mut i = i;
            if i < 0 {
                i = -i;
            }
            if i >= n as isize {
                i = 2 * (n as isize - 1) - i;
            }
            i32::from(signal[i as usize])
        };
        // High-pass samples at even coordinates 2k, low-pass at 2k + 1.
        let half = n / 2;
        let d: Vec<i32> = (0..half as isize)
            .map(|k| x(2 * k) - ((x(2 * k - 1) + x(2 * k + 1)) >> 1))
            .collect();
        let dd = |k: isize| -> i32 {
            // Symmetric extension of the high band (d[-1] = d[0]... as the
            // inverse reads it: d at coordinates 2k, mirrored about 2k+1).
            let k = k.clamp(0, half as isize - 1);
            d[k as usize]
        };
        let s: Vec<i32> = (0..half as isize)
            .map(|k| x(2 * k + 1) + ((dd(k) + dd(k + 1) + 2) >> 2))
            .collect();
        s.iter().chain(&d).map(|&v| v as i16).collect()
    }

    #[test]
    fn lifting_inverts_the_forward_transform() {
        for n in [4usize, 6, 8, 16, 34, 272] {
            let signal: Vec<i16> = (0..n).map(|i| ((i * 37 + 11) % 251) as i16 - 60).collect();
            let mut line = forward(&signal);
            let mut tmp = vec![0; n];
            lift(&mut line, &mut tmp);
            assert_eq!(line, signal, "length {n}");
        }
    }

    #[test]
    fn flat_white_tiles_reconstruct_white() {
        // Y LL of 200 everywhere, no high-pass detail: the image is 200.
        let (bw, bh) = (16, 16);
        let ll = vec![200i16; bw * bh];
        let zeros = vec![0i16; bw * bh];
        let block = |data| Block {
            data,
            offset: 0,
            stride: bw,
        };
        let bands = Bands {
            ll: Some(block(&ll)),
            h: Some([block(&zeros); 3]),
        };
        let tiles = [Some(bands); 9];
        let mut scratch = Scratch::new(bw, bh);
        let mut out = vec![0; 4 * bw * bh];
        reconstruct(0, &tiles, bw, bh, &mut scratch, &mut out);
        assert!(out.iter().all(|&v| v == 200), "{:?}", &out[..8]);
        // Without neighbours, the margins are white (255): the edges blend
        // towards it, the middle stays 200.
        let alone = [None, None, None, None, Some(bands), None, None, None, None];
        reconstruct(0, &alone, bw, bh, &mut scratch, &mut out);
        assert_eq!(out[16 * 2 * bw + 16], 200);
        assert!(out[0] > 200);
    }
}
