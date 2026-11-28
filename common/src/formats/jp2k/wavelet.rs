//! The inverse wavelet transforms (T.800 Annex F): the reversible 5-3 and
//! the irreversible 9-7 filters.
//!
//! A level of the transform turns four sub-bands into the next resolution,
//! in place: the sub-bands lie side by side in the rectangle the resolution
//! fills (low-pass left and above), as [`Level`] says. Rows are transformed
//! first, then columns. Both filters are lifted: the low-pass and the
//! high-pass half of a row or column are updated from each other in turns,
//! and then interleaved. The signal's symmetric extension (F.3.7) comes to
//! reading the nearest sample of the other half at the ends.

use super::Result;

/// Columns transformed at once.
const LANES: usize = 16;

/// Lifting factors of the 9-7 filter (T.800 Table F.4).
const ALPHA: f32 = -1.586_134_3;
const BETA: f32 = -0.052_980_12;
const GAMMA: f32 = 0.882_911_1;
const DELTA: f32 = 0.443_506_85;
const K: f32 = 1.230_174_1;

/// The rectangle of a resolution, and how much of it is low-pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Level {
    pub width: usize,
    pub height: usize,
    pub low_width: usize,
    pub low_height: usize,
    /// The first column (row) is a high-pass one: its coordinate is odd.
    pub odd_x: bool,
    pub odd_y: bool,
}

/// A wavelet filter on samples of type `S`.
trait Filter {
    type Sample: Copy + Default;

    /// Lifts the two halves of `N` signals: `low[i][n]` and `high[i][n]` are
    /// samples `i` of signal `n`. With `odd`, the signals start with a
    /// high-pass sample.
    fn lift<const N: usize>(
        low: &mut [[Self::Sample; N]],
        high: &mut [[Self::Sample; N]],
        odd: bool,
    );

    /// A signal of one high-pass sample.
    fn single(sample: Self::Sample) -> Self::Sample;
}

/// Calls `step` with each target and its two neighbours in the other half:
/// `other[i - 1]` and `other[i]` for target `i`, or with `ahead` `other[i]`
/// and `other[i + 1]`; past the ends, the nearest sample there is.
#[inline(always)]
fn each<T>(target: &mut [T], other: &[T], ahead: bool, mut step: impl FnMut(&mut T, &T, &T)) {
    let [first, rest @ ..] = other else {
        return;
    };
    let last = rest.last().unwrap_or(first);
    let (head, targets) = target.split_at_mut(usize::from(!ahead).min(target.len()));
    let (middle, tail) = targets.split_at_mut(rest.len().min(targets.len()));
    for t in head {
        step(t, first, first);
    }
    for ((t, a), b) in middle.iter_mut().zip(other).zip(rest) {
        step(t, a, b);
    }
    for t in tail {
        step(t, last, last);
    }
}

/// The reversible filter (T.800 F.3.8.1).
struct Reversible;

impl Filter for Reversible {
    type Sample = i32;

    #[inline(always)]
    fn lift<const N: usize>(low: &mut [[i32; N]], high: &mut [[i32; N]], odd: bool) {
        each(low, high, odd, |t, a, b| {
            for ((t, a), b) in t.iter_mut().zip(a).zip(b) {
                *t = t.wrapping_sub(a.wrapping_add(*b).wrapping_add(2) >> 2);
            }
        });
        each(high, low, !odd, |t, a, b| {
            for ((t, a), b) in t.iter_mut().zip(a).zip(b) {
                *t = t.wrapping_add(a.wrapping_add(*b) >> 1);
            }
        });
    }

    fn single(sample: i32) -> i32 {
        sample / 2
    }
}

/// The irreversible filter (T.800 F.3.8.2).
struct Irreversible;

impl Filter for Irreversible {
    type Sample = f32;

    #[inline(always)]
    fn lift<const N: usize>(low: &mut [[f32; N]], high: &mut [[f32; N]], odd: bool) {
        for sample in low.iter_mut().flatten() {
            *sample *= K;
        }
        for sample in high.iter_mut().flatten() {
            *sample *= 1.0 / K;
        }
        subtract(low, high, odd, DELTA);
        subtract(high, low, !odd, GAMMA);
        subtract(low, high, odd, BETA);
        subtract(high, low, !odd, ALPHA);
    }

    fn single(sample: f32) -> f32 {
        sample * 0.5
    }
}

/// One lifting step of the irreversible filter.
#[inline(always)]
fn subtract<const N: usize>(target: &mut [[f32; N]], other: &[[f32; N]], ahead: bool, factor: f32) {
    each(target, other, ahead, |t, a, b| {
        for ((t, a), b) in t.iter_mut().zip(a).zip(b) {
            *t -= factor * (a + b);
        }
    });
}

/// Turns the sub-bands in `plane` (rows of `stride` samples) into the
/// resolution of `level`.
fn inverse<F: Filter>(
    plane: &mut [F::Sample],
    stride: usize,
    level: &Level,
    scratch: &mut Vec<F::Sample>,
) {
    let Level {
        width,
        height,
        low_width,
        low_height,
        odd_x,
        odd_y,
    } = *level;
    if width == 0 || height == 0 || stride < width {
        return;
    }
    if width == 1 {
        if odd_x {
            for row in plane.chunks_mut(stride).take(height) {
                row[0] = F::single(row[0]);
            }
        }
    } else {
        scratch.clear();
        scratch.resize(width, F::Sample::default());
        for row in plane.chunks_mut(stride).take(height) {
            let row = &mut row[..width];
            scratch.copy_from_slice(row);
            let (low, high) = scratch.split_at_mut(low_width);
            let (low, high) = (low.as_chunks_mut::<1>().0, high.as_chunks_mut::<1>().0);
            F::lift(low, high, odd_x);
            let (first, second): (&[_], &[_]) = if odd_x { (high, low) } else { (low, high) };
            interleave(row, first, second);
        }
    }
    if height == 1 {
        if odd_y {
            for sample in &mut plane[..width] {
                *sample = F::single(*sample);
            }
        }
        return;
    }
    scratch.clear();
    scratch.resize(height * LANES, F::Sample::default());
    let (columns, _) = scratch.as_chunks_mut::<LANES>();
    for x in (0..width).step_by(LANES) {
        let lanes = LANES.min(width - x);
        for (column, row) in columns.iter_mut().zip(plane.chunks(stride)) {
            match row[x..].first_chunk() {
                Some(samples) => *column = *samples,
                None => column[..lanes].copy_from_slice(&row[x..x + lanes]),
            }
        }
        let (low, high) = columns.split_at_mut(low_height);
        F::lift(low, high, odd_y);
        let (first, second): (&[_], &[_]) = if odd_y { (high, low) } else { (low, high) };
        for (rows, columns) in [first, second].into_iter().enumerate() {
            let to = plane.chunks_mut(stride).skip(rows).step_by(2);
            for (row, column) in to.zip(columns) {
                match row[x..].first_chunk_mut() {
                    Some(samples) if lanes == LANES => *samples = *column,
                    _ => row[x..x + lanes].copy_from_slice(&column[..lanes]),
                }
            }
        }
    }
}

/// Fills `row` with alternating samples of `first` and `second`.
#[inline(always)]
fn interleave<S: Copy>(row: &mut [S], first: &[[S; 1]], second: &[[S; 1]]) {
    let (pairs, rest) = row.as_chunks_mut::<2>();
    for ((pair, a), b) in pairs.iter_mut().zip(first).zip(second) {
        *pair = [a[0], b[0]];
    }
    if let ([sample], Some([last])) = (rest, first.last()) {
        *sample = *last;
    }
}

/// Checks that `levels` fit in `plane`.
fn check<S>(plane: &[S], stride: usize, levels: &[Level]) -> Result<()> {
    for level in levels {
        let fits = level.width <= stride
            && level.low_width <= level.width
            && level.low_height <= level.height
            && level
                .height
                .checked_mul(stride)
                .is_some_and(|samples| samples <= plane.len());
        // The halves differ by at most one sample, the first being the
        // larger.
        let halves = |size: usize, low: usize, odd: bool| {
            low == if odd { size / 2 } else { size.div_ceil(2) }
        };
        if !fits
            || !halves(level.width, level.low_width, level.odd_x)
            || !halves(level.height, level.low_height, level.odd_y)
        {
            return Err("a resolution that does not fit its tile".to_string());
        }
    }
    Ok(())
}

/// The inverse 5-3 transform of all `levels`, the smallest first.
pub(super) fn inverse_reversible(plane: &mut [i32], stride: usize, levels: &[Level]) -> Result<()> {
    check(plane, stride, levels)?;
    let mut scratch = Vec::new();
    for level in levels {
        inverse::<Reversible>(plane, stride, level, &mut scratch);
    }
    Ok(())
}

/// The inverse 9-7 transform of all `levels`, the smallest first.
pub(super) fn inverse_irreversible(
    plane: &mut [f32],
    stride: usize,
    levels: &[Level],
) -> Result<()> {
    check(plane, stride, levels)?;
    let mut scratch = Vec::new();
    for level in levels {
        inverse::<Irreversible>(plane, stride, level, &mut scratch);
    }
    Ok(())
}

/// The forward transforms, as the standard defines them.
#[cfg(test)]
pub(super) mod forward {
    use super::Level;

    /// Position `i` of the symmetric extension of a signal from `start` to
    /// `end` (T.800 F.3.7).
    fn reflect(i: i64, start: i64, end: i64) -> usize {
        let period = 2 * (end - start - 1);
        if period == 0 {
            return 0;
        }
        let offset = (i - start).rem_euclid(period);
        offset.min(period - offset) as usize
    }

    /// Replaces the samples of `signal`, which starts at `start`, with odd
    /// (or even) coordinates by `step` of them and their two neighbours.
    fn lift<T: Copy>(signal: &mut [T], start: i64, odd: bool, step: impl Fn(T, T, T) -> T) {
        let end = start + signal.len() as i64;
        let before = signal.to_vec();
        for i in (start..end).filter(|i| (i.rem_euclid(2) == 1) == odd) {
            let at = |i: i64| before[reflect(i, start, end)];
            signal[(i - start) as usize] = step(at(i), at(i - 1), at(i + 1));
        }
    }

    /// The forward reversible transform (T.800 F.4.8.1).
    pub fn reversible(signal: &mut [i32], start: i64) {
        if let [sample] = signal {
            *sample *= if start % 2 == 1 { 2 } else { 1 };
            return;
        }
        lift(signal, start, true, |x, a, b| x - (a + b).div_euclid(2));
        lift(signal, start, false, |x, a, b| {
            x + (a + b + 2).div_euclid(4)
        });
    }

    /// The forward irreversible transform (T.800 F.4.8.2).
    pub fn irreversible(signal: &mut [f64], start: i64) {
        if let [sample] = signal {
            *sample *= if start % 2 == 1 { 2.0 } else { 1.0 };
            return;
        }
        let k = 1.230_174_104_914_001;
        for (odd, factor) in [
            (true, -1.586_134_342_059_924),
            (false, -0.052_980_118_572_961),
            (true, 0.882_911_075_530_934),
            (false, 0.443_506_852_043_971),
        ] {
            lift(signal, start, odd, |x, a, b| x + factor * (a + b));
        }
        lift(signal, start, true, |x, _, _| x * k);
        lift(signal, start, false, |x, _, _| x / k);
    }

    /// The low-pass samples (those with even coordinates), then the others.
    fn deinterleave<T: Copy>(signal: &[T], start: i64) -> Vec<T> {
        let half = |odd: usize| {
            let first = (odd + start as usize) % 2;
            signal.iter().skip(first).step_by(2).copied()
        };
        half(0).chain(half(1)).collect()
    }

    /// The forward transform of a plane whose first sample is at (`x0`,
    /// `y0`): columns first, then rows (T.800 F.4.2), `count` times on what
    /// is low-pass in both. Returns the levels, smallest first.
    pub fn transform<T: Copy>(
        plane: &mut [T],
        (width, height): (usize, usize),
        (x0, y0): (i64, i64),
        count: usize,
        filter: impl Fn(&mut [T], i64),
    ) -> Vec<Level> {
        let stride = width;
        let (mut x0, mut y0) = (x0, y0);
        let (mut x1, mut y1) = (x0 + width as i64, y0 + height as i64);
        let mut levels = Vec::new();
        for _ in 0..count {
            let (width, height) = ((x1 - x0) as usize, (y1 - y0) as usize);
            for x in 0..width {
                let mut column: Vec<T> = (0..height).map(|y| plane[y * stride + x]).collect();
                if !column.is_empty() {
                    filter(&mut column, y0);
                }
                for (y, value) in deinterleave(&column, y0).into_iter().enumerate() {
                    plane[y * stride + x] = value;
                }
            }
            for y in 0..height {
                let row = &mut plane[y * stride..y * stride + width];
                if !row.is_empty() {
                    filter(row, x0);
                }
                let halves = deinterleave(row, x0);
                row.copy_from_slice(&halves);
            }
            let half = |at: i64| (at + 1).div_euclid(2);
            levels.push(Level {
                width,
                height,
                low_width: (half(x1) - half(x0)) as usize,
                low_height: (half(y1) - half(y0)) as usize,
                odd_x: x0 % 2 == 1,
                odd_y: y0 % 2 == 1,
            });
            (x0, y0, x1, y1) = (half(x0), half(y0), half(x1), half(y1));
        }
        levels.reverse();
        levels
    }
}

#[cfg(test)]
mod tests {
    use super::forward::{irreversible, reversible, transform};
    use super::*;

    /// Plane sizes, places of the first sample, and numbers of levels.
    fn cases() -> impl Iterator<Item = ((usize, usize), (i64, i64), usize)> {
        let sides = [1usize, 2, 3, 4, 5, 8, 15, 16, 17, 31, 33, 50];
        sides.into_iter().flat_map(move |width| {
            sides.into_iter().flat_map(move |height| {
                [(0, 0), (1, 0), (0, 1), (1, 1), (5, 2), (6, 7)]
                    .into_iter()
                    .flat_map(move |at| {
                        [0usize, 1, 2, 5]
                            .into_iter()
                            .map(move |count| ((width, height), at, count))
                    })
            })
        })
    }

    fn noise(len: usize, seed: u32) -> Vec<i32> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state >> 16) as i32 - 32_768
            })
            .collect()
    }

    #[test]
    fn the_reversible_transform_inverts_the_standards_forward_transform() {
        for (seed, (size, at, count)) in cases().enumerate() {
            let original = noise(size.0 * size.1, seed as u32);
            let mut plane = original.clone();
            let levels = transform(&mut plane, size, at, count, reversible);
            inverse_reversible(&mut plane, size.0, &levels).unwrap();
            assert_eq!(plane, original, "{size:?} at {at:?}, {count} levels");
        }
    }

    #[test]
    fn the_irreversible_transform_inverts_the_standards_forward_transform() {
        for (seed, (size, at, count)) in cases().enumerate() {
            let original: Vec<f64> = noise(size.0 * size.1, seed as u32)
                .into_iter()
                .map(f64::from)
                .collect();
            let mut plane = original.clone();
            let levels = transform(&mut plane, size, at, count, irreversible);
            let mut plane: Vec<f32> = plane.into_iter().map(|value| value as f32).collect();
            inverse_irreversible(&mut plane, size.0, &levels).unwrap();
            for (a, b) in plane.iter().zip(&original) {
                assert!(
                    (f64::from(*a) - b).abs() < 0.1,
                    "{size:?} at {at:?}, {count} levels: {a}, {b}"
                );
            }
        }
    }

    #[test]
    fn levels_that_do_not_fit_are_errors() {
        let level = Level {
            width: 4,
            height: 4,
            low_width: 2,
            low_height: 2,
            odd_x: false,
            odd_y: false,
        };
        let mut plane = vec![0; 16];
        assert!(inverse_reversible(&mut plane, 4, &[level]).is_ok());
        assert!(inverse_reversible(&mut plane, 5, &[level]).is_err());
        assert!(inverse_reversible(&mut plane, 3, &[level]).is_err());
        assert!(inverse_reversible(&mut plane[..15], 4, &[level]).is_err());
        for wrong in [
            Level {
                low_width: 3,
                ..level
            },
            Level {
                low_height: 1,
                ..level
            },
            Level {
                width: 5,
                odd_x: true,
                low_width: 3,
                ..level
            },
        ] {
            assert!(inverse_reversible(&mut plane, 4, &[wrong]).is_err());
            assert!(inverse_irreversible(&mut [0.0; 64], 8, &[wrong]).is_err());
        }
        // Damaged coefficients wrap instead of overflowing.
        for value in [i32::MAX, i32::MIN] {
            let mut plane = vec![value; 16];
            inverse_reversible(&mut plane, 4, &[level]).unwrap();
        }
        let mut plane = vec![f32::MAX; 16];
        inverse_irreversible(&mut plane, 4, &[level]).unwrap();
    }
}
