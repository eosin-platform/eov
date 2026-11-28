//! Rows of a component between an inverse transform and what follows it,
//! with the overlap filter of the standard (T.832 9.9.3 and 9.9.6).
//!
//! The filter removes the seams between blocks: it works on windows of a
//! block's size that lie half a block off the grid of blocks, so each
//! covers the corner where four blocks meet. Along the edges of the image
//! (or of every tile, when tiles are hard) half a block is left over: there
//! the filter works along the edge only, and at the corners on the few
//! samples that remain. Every sample belongs to exactly one window, edge
//! piece or corner, so their order does not matter.
//!
//! Rows arrive a macroblock row at a time, and leave once the filter is
//! done with them; only the rows in between are kept.

use super::transform::{Lanes, overlap_2, overlap_2x2, overlap_4, overlap_4x4};

/// Windows filtered side by side.
const LANES: usize = 8;

/// The overlap filter of a component at one level of the transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Overlap {
    /// No filter: rows leave as they arrive.
    None,
    /// Blocks of 4 × 4 samples.
    Four,
    /// Blocks of 2 × 2 samples: the first level of subsampled chroma.
    Two,
}

impl Overlap {
    /// Half a block: how far a window reaches into each block it touches.
    fn half(self) -> usize {
        match self {
            Self::None => 0,
            Self::Four => 2,
            Self::Two => 1,
        }
    }
}

/// The rows of a component that arrived and are still needed.
#[derive(Debug)]
pub(super) struct Lapped {
    width: usize,
    overlap: Overlap,
    /// Where the filter's areas (tiles, if they are hard) start and end
    /// across and down, in samples.
    columns: Vec<usize>,
    rows: Vec<usize>,
    /// The area of `rows` that holds row `done`.
    area: usize,
    samples: Vec<i32>,
    /// The row that `samples` starts with.
    first: usize,
    /// The rows above this one are final.
    done: usize,
}

impl Lapped {
    /// Rows of `width` samples with areas that end at `columns` and `rows`
    /// (each starting with 0; whole blocks).
    pub(super) fn new(
        width: usize,
        overlap: Overlap,
        columns: Vec<usize>,
        rows: Vec<usize>,
    ) -> Self {
        Self {
            width,
            overlap,
            columns,
            rows,
            area: 0,
            samples: Vec::new(),
            first: 0,
            done: 0,
        }
    }

    pub(super) fn width(&self) -> usize {
        self.width
    }

    /// Appends `count` rows and returns them, to be filled.
    pub(super) fn append(&mut self, count: usize) -> &mut [i32] {
        let start = self.samples.len();
        self.samples.resize(start + count * self.width, 0);
        &mut self.samples[start..]
    }

    /// The rows above this one are final.
    pub(super) fn done(&self) -> usize {
        self.done
    }

    /// Row `row`, which has arrived and was not discarded.
    pub(super) fn row(&self, row: usize) -> &[i32] {
        let start = (row - self.first) * self.width;
        &self.samples[start..start + self.width]
    }

    /// Forgets the rows above `row`, which must be final.
    pub(super) fn discard(&mut self, row: usize) {
        let row = row.clamp(self.first, self.done);
        self.samples.drain(..(row - self.first) * self.width);
        self.first = row;
    }

    /// Filters what can be filtered with the rows that arrived.
    pub(super) fn settle(&mut self) {
        let width = self.width.max(1);
        let end = self.first + self.samples.len() / width;
        let half = self.overlap.half();
        if half == 0 {
            self.done = end;
            return;
        }
        while let Some(&[top, bottom]) = self.rows.get(self.area..).and_then(<[usize]>::first_chunk)
        {
            let edge = self.done == top || self.done + half == bottom;
            let count = if edge { half } else { 2 * half };
            if self.done + count > end {
                break;
            }
            let start = (self.done - self.first) * self.width;
            let rows = &mut self.samples[start..start + count * self.width];
            match (self.overlap, edge) {
                (Overlap::None, _) => {}
                (Overlap::Four, true) => edge_4(rows, self.width, &self.columns),
                (Overlap::Four, false) => window_4(rows, self.width, &self.columns),
                (Overlap::Two, true) => edge_2(rows, &self.columns),
                (Overlap::Two, false) => window_2(rows, self.width, &self.columns),
            }
            self.done += count;
            if self.done == bottom {
                self.area += 1;
            }
        }
    }
}

/// Filters four rows between two rows of blocks.
fn window_4(rows: &mut [i32], width: usize, columns: &[usize]) {
    let (r0, rest) = rows.split_at_mut(width);
    let (r1, rest) = rest.split_at_mut(width);
    let (r2, r3) = rest.split_at_mut(width);
    let r3 = &mut r3[..width];
    let mut rows = [r0, r1, r2, r3];
    for area in columns.windows(2) {
        let (left, right) = (area[0], area[1]);
        for x in [left, left + 1, right - 2, right - 1] {
            let mut v: [Lanes<1>; 4] = std::array::from_fn(|r| Lanes([rows[r][x]]));
            overlap_4(&mut v);
            for (row, v) in rows.iter_mut().zip(v) {
                row[x] = v.0[0];
            }
        }
        let mut x = left + 2;
        while x + 4 * LANES <= right - 2 {
            filter_windows::<LANES>(&mut rows, x);
            x += 4 * LANES;
        }
        while x < right - 2 {
            filter_windows::<1>(&mut rows, x);
            x += 4;
        }
    }
}

/// Filters `N` windows next to each other, from column `x` on.
#[inline(always)]
fn filter_windows<const N: usize>(rows: &mut [&mut [i32]; 4], x: usize) {
    let mut v = [Lanes::<N>::ZERO; 16];
    for (r, row) in rows.iter().enumerate() {
        let windows = &row[x..x + 4 * N].as_chunks::<4>().0[..N];
        for c in 0..4 {
            v[4 * r + c] = Lanes(std::array::from_fn(|lane| windows[lane][c]));
        }
    }
    overlap_4x4(&mut v);
    for (r, row) in rows.iter_mut().enumerate() {
        let windows = &mut row[x..x + 4 * N].as_chunks_mut::<4>().0[..N];
        for (lane, window) in windows.iter_mut().enumerate() {
            *window = std::array::from_fn(|c| v[4 * r + c].0[lane]);
        }
    }
}

/// Filters two rows at the top or bottom of an area.
fn edge_4(rows: &mut [i32], width: usize, columns: &[usize]) {
    let (r0, r1) = rows.split_at_mut(width);
    for area in columns.windows(2) {
        let (left, right) = (area[0], area[1]);
        for x in [left, right - 2] {
            let mut v = [r0[x], r0[x + 1], r1[x], r1[x + 1]].map(|v| Lanes([v]));
            overlap_4(&mut v);
            let v = v.map(|v| v.0[0]);
            (r0[x], r0[x + 1], r1[x], r1[x + 1]) = (v[0], v[1], v[2], v[3]);
        }
        for row in [&mut *r0, &mut *r1] {
            for window in row[left + 2..right - 2].as_chunks_mut::<4>().0 {
                let mut v = window.map(|v| Lanes([v]));
                overlap_4(&mut v);
                *window = v.map(|v| v.0[0]);
            }
        }
    }
}

/// Filters two rows between two rows of 2 × 2 blocks.
fn window_2(rows: &mut [i32], width: usize, columns: &[usize]) {
    let (r0, r1) = rows.split_at_mut(width);
    for area in columns.windows(2) {
        let (left, right) = (area[0], area[1]);
        for x in [left, right - 1] {
            let mut v = [r0[x], r1[x]];
            overlap_2(&mut v);
            (r0[x], r1[x]) = (v[0], v[1]);
        }
        for x in (left + 1..right - 1).step_by(2) {
            let mut v = [r0[x], r0[x + 1], r1[x], r1[x + 1]];
            overlap_2x2(&mut v);
            (r0[x], r0[x + 1], r1[x], r1[x + 1]) = (v[0], v[1], v[2], v[3]);
        }
    }
}

/// Filters the row at the top or bottom of an area of 2 × 2 blocks. Its
/// corners are coded as differences from their neighbours.
fn edge_2(row: &mut [i32], columns: &[usize]) {
    for area in columns.windows(2) {
        let (left, right) = (area[0], area[1]);
        row[left] = row[left].wrapping_sub(row[left + 1]);
        row[right - 1] = row[right - 1].wrapping_sub(row[right - 2]);
        for window in row[left + 1..right - 1].as_chunks_mut::<2>().0 {
            overlap_2(window);
        }
        row[left] = row[left].wrapping_add(row[left + 1]);
        row[right - 1] = row[right - 1].wrapping_add(row[right - 2]);
    }
}
