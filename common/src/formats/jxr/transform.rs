//! The inverse transforms and the overlap filters (T.832 9.9.7, 9.9.8).
//!
//! All arithmetic wraps: coefficients of a damaged file may be any number,
//! and those of a sound one stay far from the limits of 32 bits.

use std::ops::{Add, Neg, Shr, Sub};

/// `N` numbers the transforms work on side by side.
#[derive(Debug, Clone, Copy)]
pub(super) struct Lanes<const N: usize>(pub [i32; N]);

impl<const N: usize> Lanes<N> {
    pub(super) const ZERO: Self = Self([0; N]);

    #[inline(always)]
    fn plus(self, constant: i32) -> Self {
        Self(self.0.map(|v| v.wrapping_add(constant)))
    }

    #[inline(always)]
    fn times_3(self) -> Self {
        Self(self.0.map(|v| v.wrapping_mul(3)))
    }

    /// Half, rounded up.
    #[inline(always)]
    fn half_up(self) -> Self {
        self.plus(1) >> 1
    }
}

impl<const N: usize> Add for Lanes<N> {
    type Output = Self;

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i].wrapping_add(other.0[i])))
    }
}

impl<const N: usize> Sub for Lanes<N> {
    type Output = Self;

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i].wrapping_sub(other.0[i])))
    }
}

impl<const N: usize> Neg for Lanes<N> {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self(self.0.map(i32::wrapping_neg))
    }
}

impl<const N: usize> Shr<u32> for Lanes<N> {
    type Output = Self;

    #[inline(always)]
    fn shr(self, count: u32) -> Self {
        Self(self.0.map(|v| v >> count))
    }
}

/// T2x2h( ), 9.9.7.2.
#[inline(always)]
fn t2x2h<const N: usize, const LEN: usize>(v: &mut [Lanes<N>; LEN], at: [usize; 4], round: i32) {
    let [mut a, mut b, mut c, mut d] = at.map(|i| v[i]);
    a = a + d;
    b = b - c;
    let t = (a - b).plus(round) >> 1;
    (c, d) = (t - d, t - c);
    v[at[0]] = a - d;
    v[at[1]] = b + c;
    v[at[2]] = c;
    v[at[3]] = d;
}

/// InvTodd( ), 9.9.7.3.
#[inline(always)]
fn inv_todd<const N: usize>(v: &mut [Lanes<N>; 16], at: [usize; 4]) {
    let [mut a, mut b, mut c, mut d] = at.map(|i| v[i]);
    b = b + d;
    a = a - c;
    d = d - (b >> 1);
    c = c + a.half_up();
    a = a - (b.times_3().plus(4) >> 3);
    b = b + (a.times_3().plus(4) >> 3);
    c = c - (d.times_3().plus(4) >> 3);
    d = d + (c.times_3().plus(4) >> 3);
    c = c - b.half_up();
    d = a.half_up() - d;
    v[at[0]] = a - d;
    v[at[1]] = b + c;
    v[at[2]] = c;
    v[at[3]] = d;
}

/// InvToddodd( ), 9.9.7.4.
#[inline(always)]
fn inv_toddodd<const N: usize>(v: &mut [Lanes<N>; 16], at: [usize; 4]) {
    let [mut a, mut b, mut c, mut d] = at.map(|i| v[i]);
    d = d + a;
    c = c - b;
    let (t1, t2) = (d >> 1, c >> 1);
    a = a - t1;
    b = b + t2;
    a = a - (b.times_3().plus(3) >> 3);
    b = b + (a.times_3().plus(3) >> 2);
    a = a - (b.times_3().plus(4) >> 3);
    b = b - t2;
    a = a + t1;
    v[at[0]] = a;
    v[at[1]] = -b;
    v[at[2]] = -(c + b);
    v[at[3]] = d - a;
}

/// Where each coefficient of a block, in raster order, comes from:
/// InvPermute( ), 9.9.7.5, the other way round.
const PERMUTED: [usize; 16] = [0, 8, 4, 6, 2, 10, 14, 12, 1, 11, 15, 13, 9, 3, 7, 5];

/// ICT4x4( ), 9.9.7.1: the inverse core transform of a 4 × 4 block in
/// raster order.
#[inline(always)]
pub(super) fn ict_4x4<const N: usize>(coefficients: &[Lanes<N>; 16]) -> [Lanes<N>; 16] {
    let mut v = PERMUTED.map(|from| coefficients[from]);
    t2x2h(&mut v, [0, 1, 4, 5], 1);
    inv_todd(&mut v, [2, 3, 6, 7]);
    inv_todd(&mut v, [8, 12, 9, 13]);
    inv_toddodd(&mut v, [10, 11, 14, 15]);
    t2x2h(&mut v, [0, 3, 12, 15], 0);
    t2x2h(&mut v, [5, 6, 9, 10], 0);
    t2x2h(&mut v, [1, 2, 13, 14], 0);
    t2x2h(&mut v, [4, 7, 8, 11], 0);
    v
}

/// The first level inverse transform of a macroblock of a component with
/// all columns and rows (9.9.2).
pub(super) fn first_level(values: &mut [i32; 16]) {
    let block = ict_4x4(&values.map(|v| Lanes([v])));
    *values = block.map(|v| v.0[0]);
}

/// The first level inverse transform of a macroblock of 4:2:0 chroma, of
/// which the first four values are used.
pub(super) fn first_level_420(values: &mut [i32; 16]) {
    let mut v = values.map(|v| Lanes([v]));
    t2x2h(&mut v, [0, 1, 2, 3], 0);
    v.swap(1, 2);
    *values = v.map(|v| v.0[0]);
}

/// The first level inverse transform of a macroblock of 4:2:2 chroma, of
/// which the first eight values are used.
pub(super) fn first_level_422(values: &mut [i32; 16]) {
    let mut v = values.map(|v| Lanes([v]));
    // T2pt( ), 9.9.7.7.
    v[0] = v[0] - v[4].half_up();
    v[4] = v[4] + v[0];
    t2x2h(&mut v, [0, 1, 2, 3], 0);
    v.swap(1, 2);
    t2x2h(&mut v, [4, 6, 5, 7], 0);
    v.swap(5, 6);
    *values = v.map(|v| v.0[0]);
}

/// InvRotate( ), 9.9.8.5.
#[inline(always)]
fn inv_rotate<const N: usize, const LEN: usize>(v: &mut [Lanes<N>; LEN], at: [usize; 2]) {
    v[at[0]] = v[at[0]] - v[at[1]].half_up();
    v[at[1]] = v[at[1]] + v[at[0]].half_up();
}

/// InvScale( ), 9.9.8.6.
#[inline(always)]
fn inv_scale<const N: usize, const LEN: usize>(v: &mut [Lanes<N>; LEN], at: [usize; 2]) {
    let [mut a, mut b] = at.map(|i| v[i]);
    a = a + b;
    b = (a >> 1) - b;
    a = a + (b.times_3() >> 3);
    b = b + (a.times_3() >> 4);
    b = b + (a >> 7);
    b = b - (a >> 10);
    v[at[0]] = a;
    v[at[1]] = b;
}

/// T2x2hPOST( ), 9.9.8.7.
#[inline(always)]
fn t2x2h_post<const N: usize>(v: &mut [Lanes<N>; 16], at: [usize; 4]) {
    let [mut a, mut b, mut c, mut d] = at.map(|i| v[i]);
    b = b - c;
    a = a + (d.times_3().plus(4) >> 3);
    d = d - (b >> 1);
    c = ((a - b) >> 1) - c;
    (c, d) = (d, c);
    v[at[0]] = a - d;
    v[at[1]] = b + c;
    v[at[2]] = c;
    v[at[3]] = d;
}

/// InvToddoddPOST( ), 9.9.8.8.
#[inline(always)]
fn inv_toddodd_post<const N: usize>(v: &mut [Lanes<N>; 16], at: [usize; 4]) {
    let [mut a, mut b, mut c, mut d] = at.map(|i| v[i]);
    d = d + a;
    c = c - b;
    let (t1, t2) = (d >> 1, c >> 1);
    a = a - t1;
    b = b + t2;
    a = a - (b.times_3().plus(6) >> 3);
    b = b + (a.times_3().plus(2) >> 2);
    a = a - (b.times_3().plus(4) >> 3);
    b = b - t2;
    a = a + t1;
    v[at[0]] = a;
    v[at[1]] = b;
    v[at[2]] = c + b;
    v[at[3]] = d - a;
}

/// OverlapPostFilter4x4( ), 9.9.8.1, of 4 × 4 samples in raster order.
#[inline(always)]
pub(super) fn overlap_4x4<const N: usize>(v: &mut [Lanes<N>; 16]) {
    t2x2h(v, [0, 3, 12, 15], 0);
    t2x2h(v, [1, 2, 13, 14], 0);
    t2x2h(v, [4, 7, 8, 11], 0);
    t2x2h(v, [5, 6, 9, 10], 0);
    inv_rotate(v, [13, 12]);
    inv_rotate(v, [9, 8]);
    inv_rotate(v, [7, 3]);
    inv_rotate(v, [6, 2]);
    inv_toddodd_post(v, [10, 11, 14, 15]);
    inv_scale(v, [0, 15]);
    inv_scale(v, [1, 14]);
    inv_scale(v, [4, 11]);
    inv_scale(v, [5, 10]);
    t2x2h_post(v, [0, 3, 12, 15]);
    t2x2h_post(v, [1, 2, 13, 14]);
    t2x2h_post(v, [4, 7, 8, 11]);
    t2x2h_post(v, [5, 6, 9, 10]);
}

/// OverlapPostFilter4( ), 9.9.8.2.
#[inline(always)]
pub(super) fn overlap_4<const N: usize>(v: &mut [Lanes<N>; 4]) {
    v[0] = v[0] + v[3];
    v[1] = v[1] + v[2];
    v[3] = v[3] - v[0].half_up();
    v[2] = v[2] - v[1].half_up();
    inv_scale(v, [0, 3]);
    inv_scale(v, [1, 2]);
    v[0] = v[0] + (v[3].times_3().plus(4) >> 3);
    v[1] = v[1] + (v[2].times_3().plus(4) >> 3);
    v[3] = v[3] - (v[0] >> 1);
    v[2] = v[2] - (v[1] >> 1);
    v[0] = v[0] + v[3];
    v[1] = v[1] + v[2];
    v[3] = -v[3];
    v[2] = -v[2];
    inv_rotate(v, [2, 3]);
    v[3] = v[3] + v[0].half_up();
    v[2] = v[2] + v[1].half_up();
    v[0] = v[0] - v[3];
    v[1] = v[1] - v[2];
}

/// What OverlapPostFilter2x2( ) and OverlapPostFilter2( ) do to two values.
#[inline(always)]
fn overlap_pair<const N: usize, const LEN: usize>(v: &mut [Lanes<N>; LEN]) {
    let [mut a, mut b] = [v[0], v[1]];
    b = b + (a.plus(2) >> 2);
    a = a + b.half_up();
    a = a + (b >> 5);
    a = a + (b >> 9);
    a = a + (b >> 13);
    b = b + (a.plus(2) >> 2);
    v[0] = a;
    v[1] = b;
}

/// OverlapPostFilter2x2( ), 9.9.8.3, of 2 × 2 values in raster order.
pub(super) fn overlap_2x2(values: &mut [i32; 4]) {
    let mut v = values.map(|v| Lanes([v]));
    v[0] = v[0] + v[3];
    v[1] = v[1] + v[2];
    v[3] = v[3] - v[0].half_up();
    v[2] = v[2] - v[1].half_up();
    overlap_pair(&mut v);
    v[3] = v[3] + v[0].half_up();
    v[2] = v[2] + v[1].half_up();
    v[0] = v[0] - v[3];
    v[1] = v[1] - v[2];
    *values = v.map(|v| v.0[0]);
}

/// OverlapPostFilter2( ), 9.9.8.4.
pub(super) fn overlap_2(values: &mut [i32; 2]) {
    let mut v = values.map(|v| Lanes([v]));
    overlap_pair(&mut v);
    *values = v.map(|v| v.0[0]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// InvPermArr of the standard (Table 164).
    const INV_PERM: [usize; 16] = [0, 8, 4, 13, 2, 15, 3, 14, 1, 12, 5, 9, 7, 11, 6, 10];

    #[test]
    fn the_permutation_is_the_standards() {
        // arrayTemp[InvPermArr[i]] = arrayInput[i].
        let mut temp = [0; 16];
        for (i, to) in INV_PERM.iter().enumerate() {
            temp[*to] = i;
        }
        assert_eq!(temp, PERMUTED);
    }

    // The forward operators of Annex D, which undo the inverse ones.

    fn fwd_t2x2h(v: &mut [i32; 4], round: i32) {
        // Its own inverse.
        v[0] += v[3];
        v[1] -= v[2];
        let t1 = (v[0] - v[1] + round) >> 1;
        let t2 = v[2];
        v[2] = t1 - v[3];
        v[3] = t1 - t2;
        v[0] -= v[3];
        v[1] += v[2];
    }

    fn pseudo(mut seed: u64) -> impl FnMut(i32) -> i32 {
        move |range| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 33) as i32 % range - range / 2
        }
    }

    #[test]
    fn t2x2h_undoes_itself() {
        let mut next = pseudo(7);
        for round in [0, 1] {
            for _ in 0..1000 {
                let original: [i32; 4] = std::array::from_fn(|_| next(4000));
                let mut v = original.map(|v| Lanes([v]));
                t2x2h(&mut v, [0, 1, 2, 3], round);
                let mut back = v.map(|v| v.0[0]);
                fwd_t2x2h(&mut back, round);
                assert_eq!(back, original);
            }
        }
    }

    /// A block with only a DC coefficient becomes flat but for rounding,
    /// and the sum of a block's samples is four times the DC.
    #[test]
    fn dc_blocks_are_flat() {
        for dc in [-4096, -100, -3, 0, 1, 2, 5, 64, 1000, 65536] {
            let mut coefficients = [Lanes([0]); 16];
            coefficients[0] = Lanes([dc]);
            let block = ict_4x4(&coefficients);
            for v in block {
                assert!((v.0[0] - dc.div_euclid(4)).abs() <= 1, "{dc}: {block:?}");
            }
        }
    }

    /// Lanes are independent: several at once give what each alone gives.
    #[test]
    fn lanes_do_not_mix() {
        let mut next = pseudo(99);
        let blocks: [[i32; 16]; 8] =
            std::array::from_fn(|_| std::array::from_fn(|_| next(100_000)));
        let together: [Lanes<8>; 16] =
            std::array::from_fn(|k| Lanes(std::array::from_fn(|lane| blocks[lane][k])));
        let ict = ict_4x4(&together);
        let mut filtered = together;
        overlap_4x4(&mut filtered);
        for (lane, block) in blocks.iter().enumerate() {
            let alone = ict_4x4(&block.map(|v| Lanes([v])));
            let mut alone_filtered = block.map(|v| Lanes([v]));
            overlap_4x4(&mut alone_filtered);
            for k in 0..16 {
                assert_eq!(ict[k].0[lane], alone[k].0[0]);
                assert_eq!(filtered[k].0[lane], alone_filtered[k].0[0]);
            }
        }
    }

    /// Extreme numbers wrap, they do not panic (debug builds check).
    #[test]
    fn extreme_coefficients_wrap() {
        let mut next = pseudo(3);
        for _ in 0..200 {
            let mut values: [i32; 16] =
                std::array::from_fn(|_| [i32::MIN, i32::MAX, 0, -1, next(5)][next(5) as usize % 5]);
            let lanes = values.map(|v| Lanes([v]));
            let _ = ict_4x4(&lanes);
            let mut window = lanes;
            overlap_4x4(&mut window);
            let mut four = [lanes[0], lanes[1], lanes[2], lanes[3]];
            overlap_4(&mut four);
            overlap_2x2(&mut [values[0], values[1], values[2], values[3]]);
            overlap_2(&mut [values[0], values[1]]);
            first_level(&mut values);
            first_level_420(&mut values);
            first_level_422(&mut values);
        }
    }
}
