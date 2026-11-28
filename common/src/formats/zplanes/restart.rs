//! JPEGs whose restart intervals are the tiles: the strip of an NDPI level
//! and each image file of a VMS slide is one large baseline JPEG with
//! restart markers, and every restart interval (a run of MCUs within one
//! MCU row) is a tile that can be decoded on its own.
//!
//! A tile is decoded by building a small JPEG from the file's header, with
//! the frame header's size changed to the tile's and the restart interval
//! removed, followed by the interval's entropy-coded data and an EOI
//! marker. Where each interval starts is either recorded by the file (the
//! NDPI MCU-start tags, the VMS optimisation file), which is checked
//! against the restart markers before it is trusted, or found by scanning
//! the entropy-coded data for the markers.

use crate::formats::jpeg::{self, JpegColour};
use crate::formats::raster::decoded_tile;
use crate::ome_tiff::codec::DecodedChunk;
use crate::ome_tiff::tiff::{PositionalFile, SampleType};
use parking_lot::Mutex;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

/// Bytes read for a JPEG header at first, and at most (the tables come to
/// a few hundred bytes).
const HEADER_BYTES: u64 = 8 << 10;
const MAX_HEADER_BYTES: u64 = 1 << 20;
/// Most pixels of one tile.
pub(super) const MAX_TILE_PIXELS: u64 = 1 << 24;
/// Most restart intervals of one JPEG.
pub(super) const MAX_INTERVALS: u64 = 1 << 22;
/// Most compressed bytes of one tile.
const MAX_TILE_BYTES: u64 = 64 << 20;
/// libjpeg's largest image side (OpenSlide's limit for JPEG frame sizes).
pub(super) const JPEG_MAX_DIMENSION: u32 = 65_500;
/// Bytes read at a time when scanning for restart markers.
const SCAN_CHUNK: usize = 1 << 16;

const EOI: [u8; 2] = [0xFF, 0xD9];

/// The marker that ends restart interval `index` of a JPEG with
/// `intervals` intervals: RSTn, or EOI after the last.
fn marker_after(index: u64, intervals: u64) -> u8 {
    if index + 1 == intervals {
        0xD9
    } else {
        0xD0 + (index % 8) as u8
    }
}

/// The frame header of a JPEG.
#[derive(Debug, Clone, Copy)]
struct Frame {
    /// Index of the frame size in the header template.
    size_at: usize,
    height: u32,
    width: u32,
    max_h: u32,
    max_v: u32,
    components: u8,
}

/// Why a JPEG header cannot be used.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum HeaderError {
    /// More of the JPEG's bytes are needed.
    Truncated,
    /// The JPEG's header is malformed, or of a kind that is not read.
    Unusable(String),
}

impl From<&str> for HeaderError {
    fn from(message: &str) -> Self {
        Self::Unusable(message.into())
    }
}

impl From<String> for HeaderError {
    fn from(message: String) -> Self {
        Self::Unusable(message)
    }
}

impl From<HeaderError> for String {
    fn from(error: HeaderError) -> Self {
        match error {
            HeaderError::Truncated => "the JPEG header is truncated".into(),
            HeaderError::Unusable(message) => message,
        }
    }
}

/// The header of a baseline JPEG, up to and including its scan header, as
/// a template for the JPEGs of single tiles.
#[derive(Debug, Clone)]
pub(super) struct Header {
    /// SOI and the segments that decoding needs (tables, frame and scan
    /// headers, JFIF and Adobe markers), without the restart interval.
    template: Vec<u8>,
    /// Index in `template` of the frame header's height (the width
    /// follows).
    frame_size_at: usize,
    /// The size the frame header declares (0 or wrong for large NDPI
    /// levels).
    pub width: u32,
    pub height: u32,
    /// MCUs per restart interval (0: no restart markers).
    pub restart_interval: u32,
    /// Whether it is a progressive JPEG, whose restart intervals are not
    /// tiles.
    progressive: bool,
    pub mcu_width: u32,
    pub mcu_height: u32,
    /// Bytes of the header in the file: the entropy-coded data starts this
    /// far from the SOI marker.
    pub length: u64,
}

impl Header {
    /// Parses the header at the start of `data` (which starts with SOI);
    /// `Err(HeaderError::Truncated)` when more bytes are needed.
    pub(super) fn parse(data: &[u8]) -> Result<Self, HeaderError> {
        if data.len() < 4 || data[..2] != [0xFF, 0xD8] {
            return Err("no JPEG start-of-image marker".into());
        }
        let mut template = vec![0xFF, 0xD8];
        let mut pos = 2usize;
        let mut frame: Option<Frame> = None;
        let mut progressive = false;
        let mut restart_interval = 0u32;
        loop {
            match data.get(pos) {
                Some(0xFF) => {}
                Some(_) => {
                    return Err(format!("no JPEG marker at byte {pos} of the header").into());
                }
                None => return Err(HeaderError::Truncated),
            }
            // Fill bytes may precede a marker.
            while data.get(pos) == Some(&0xFF) {
                pos += 1;
            }
            let Some(&marker) = data.get(pos) else {
                return Err(HeaderError::Truncated);
            };
            pos += 1;
            match marker {
                0xD8 => continue,
                0x01 | 0xD0..=0xD7 => {
                    return Err(
                        format!("unexpected JPEG marker {marker:#04X} in the header").into(),
                    );
                }
                0xD9 => return Err("the JPEG ends before its scan".into()),
                _ => {}
            }
            let length = data
                .get(pos..pos + 2)
                .map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])))
                .ok_or(HeaderError::Truncated)?;
            if length < 2 {
                return Err(format!("JPEG segment {marker:#04X} of length {length}").into());
            }
            let end = pos + length;
            let segment = data.get(pos - 2..end).ok_or(HeaderError::Truncated)?;
            let payload = &segment[4..];
            match marker {
                0xC0..=0xC2 => {
                    if frame.is_some() {
                        return Err("two JPEG frame headers".into());
                    }
                    progressive = marker == 0xC2;
                    // The size follows the marker, the length and the
                    // sample precision.
                    frame = Some(parse_frame(payload, template.len() + 5)?);
                    template.extend_from_slice(segment);
                }
                0xC6 | 0xCA | 0xCE => {
                    return Err("a hierarchical or arithmetic progressive JPEG".into());
                }
                0xC3 | 0xC5 | 0xC7 | 0xCB | 0xCF | 0xDE | 0xDF => {
                    return Err("lossless or hierarchical JPEG".into());
                }
                0xC9 | 0xCC | 0xCD => return Err("arithmetic-coded JPEG".into()),
                0xDD => {
                    if payload.len() < 2 {
                        return Err("the JPEG restart interval segment is truncated".into());
                    }
                    restart_interval = u32::from(u16::from_be_bytes([payload[0], payload[1]]));
                }
                0xDA => {
                    let frame = frame.ok_or("a JPEG scan before its frame header")?;
                    let scan_components = payload.first().copied().unwrap_or(0);
                    if scan_components != frame.components {
                        return Err(format!(
                            "a JPEG scan of {scan_components} of its {} components \
                             (restart intervals cannot be tiles)",
                            frame.components
                        )
                        .into());
                    }
                    template.extend_from_slice(segment);
                    return Ok(Self {
                        template,
                        frame_size_at: frame.size_at,
                        width: frame.width,
                        height: frame.height,
                        restart_interval,
                        progressive,
                        mcu_width: frame.max_h * 8,
                        mcu_height: frame.max_v * 8,
                        length: end as u64,
                    });
                }
                // Tables, JFIF and Adobe markers (the colour transform).
                0xDB | 0xC4 | 0xE0 | 0xEE => template.extend_from_slice(segment),
                0xDC => return Err("a JPEG with a DNL marker".into()),
                // Comments and other application data.
                _ => {}
            }
            pos = end;
        }
    }

    /// A JPEG of one `width` × `height` tile whose entropy-coded data is
    /// `entropy` (without the marker that ended it).
    fn tile_jpeg(&self, width: u32, height: u32, entropy: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.template.len() + entropy.len() + 2);
        out.extend_from_slice(&self.template);
        let at = self.frame_size_at;
        // Both fit 16 bits: tiles are checked when the layout is made.
        out[at..at + 2].copy_from_slice(&(height as u16).to_be_bytes());
        out[at + 2..at + 4].copy_from_slice(&(width as u16).to_be_bytes());
        out.extend_from_slice(entropy);
        out.extend_from_slice(&EOI);
        out
    }
}

fn parse_frame(payload: &[u8], size_at: usize) -> Result<Frame, HeaderError> {
    if payload.len() < 6 {
        return Err("the JPEG frame header is too short".into());
    }
    let precision = payload[0];
    if precision != 8 {
        return Err(format!("{precision}-bit JPEG").into());
    }
    let height = u32::from(u16::from_be_bytes([payload[1], payload[2]]));
    let width = u32::from(u16::from_be_bytes([payload[3], payload[4]]));
    let components = payload[5];
    if components != 3 {
        return Err(format!("a JPEG with {components} components (3 are read)").into());
    }
    let specs = payload
        .get(6..6 + 3 * usize::from(components))
        .ok_or("the JPEG frame header is too short")?;
    let (mut max_h, mut max_v) = (1, 1);
    for spec in specs.as_chunks::<3>().0 {
        let (h, v) = (u32::from(spec[1] >> 4), u32::from(spec[1] & 15));
        if !(1..=4).contains(&h) || !(1..=4).contains(&v) {
            return Err(format!("JPEG sampling factors {h}×{v}").into());
        }
        max_h = max_h.max(h);
        max_v = max_v.max(v);
    }
    Ok(Frame {
        size_at,
        height,
        width,
        max_h,
        max_v,
        components,
    })
}

/// How a JPEG's pixels are cut into tiles, as OpenSlide cuts them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Layout {
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    /// Whole tiles across and down (OpenSlide leaves out partial tiles at
    /// the right and bottom edges).
    pub tiles_across: u32,
    pub tiles_down: u32,
    /// Restart intervals per MCU row and MCU rows, the intervals of the
    /// JPEG row by row; 0 for a JPEG without restart markers, which is one
    /// tile.
    pub intervals_across: u32,
    pub interval_rows: u32,
}

impl Layout {
    /// The tiles of a JPEG of `width` × `height` pixels (the size OpenSlide
    /// takes for it) with `header`.
    pub(super) fn of(header: &Header, width: u32, height: u32) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err(format!("a JPEG of {width} × {height} pixels"));
        }
        if header.restart_interval == 0 {
            if (header.width, header.height) != (width, height) {
                return Err(format!(
                    "a JPEG of {} × {} pixels without restart markers for an image of \
                     {width} × {height}",
                    header.width, header.height
                ));
            }
            if u64::from(width) * u64::from(height) > MAX_TILE_PIXELS {
                return Err(format!(
                    "a JPEG of {width} × {height} pixels without restart markers"
                ));
            }
            return Ok(Self {
                width,
                height,
                tile_width: width,
                tile_height: height,
                tiles_across: 1,
                tiles_down: 1,
                intervals_across: 0,
                interval_rows: 0,
            });
        }
        if header.progressive {
            return Err("progressive JPEG (restart intervals cannot be tiles)".into());
        }
        let mcus_across = width.div_ceil(header.mcu_width);
        let interval = header.restart_interval;
        if interval > mcus_across || !mcus_across.is_multiple_of(interval) {
            return Err(format!(
                "restart intervals of {interval} MCUs do not divide rows of {mcus_across} MCUs"
            ));
        }
        let tile_width = header.mcu_width * interval;
        let tile_height = header.mcu_height;
        let intervals_across = mcus_across / interval;
        let interval_rows = height.div_ceil(tile_height);
        if tile_width > u32::from(u16::MAX)
            || u64::from(tile_width) * u64::from(tile_height) > MAX_TILE_PIXELS
        {
            return Err(format!("tiles of {tile_width} × {tile_height} pixels"));
        }
        if u64::from(intervals_across) * u64::from(interval_rows) > MAX_INTERVALS {
            return Err(format!(
                "{intervals_across} × {interval_rows} restart intervals"
            ));
        }
        Ok(Self {
            width,
            height,
            tile_width,
            tile_height,
            tiles_across: width / tile_width,
            tiles_down: height / tile_height,
            intervals_across,
            interval_rows,
        })
    }

    /// Restart intervals in the JPEG (1 without restart markers).
    pub(super) fn intervals(&self) -> u64 {
        if self.intervals_across == 0 {
            1
        } else {
            u64::from(self.intervals_across) * u64::from(self.interval_rows)
        }
    }

    /// The interval of tile (`column`, `row`).
    pub(super) fn interval(&self, column: u32, row: u32) -> u64 {
        u64::from(row) * u64::from(self.intervals_across.max(1)) + u64::from(column)
    }
}

/// Where a JPEG's bytes are read from.
pub(super) enum FileRef {
    /// A file kept open (an NDPI file, shared by its levels).
    Shared(Arc<PositionalFile>),
    /// A file opened when it is read (an image file of a VMS slide), and
    /// kept open from then on when it is one of few (`Some`).
    Path(PathBuf, Option<OnceLock<PositionalFile>>),
}

enum Handle<'a> {
    Borrowed(&'a PositionalFile),
    Owned(PositionalFile),
}

impl std::ops::Deref for Handle<'_> {
    type Target = PositionalFile;

    fn deref(&self) -> &PositionalFile {
        match self {
            Handle::Borrowed(file) => file,
            Handle::Owned(file) => file,
        }
    }
}

impl FileRef {
    /// A file at `path`, kept open once it is read when `keep`.
    pub(super) fn path(path: PathBuf, keep: bool) -> Self {
        Self::Path(path, keep.then(OnceLock::new))
    }

    fn open(&self) -> Result<Handle<'_>, String> {
        match self {
            FileRef::Shared(file) => Ok(Handle::Borrowed(file)),
            FileRef::Path(path, kept) => {
                if let Some(file) = kept.as_ref().and_then(OnceLock::get) {
                    return Ok(Handle::Borrowed(file));
                }
                let file = PositionalFile::open(path).map_err(|error| {
                    format!(
                        "cannot open {}: {error}",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    )
                })?;
                let Some(kept) = kept else {
                    return Ok(Handle::Owned(file));
                };
                // Another thread may have opened it in the meantime.
                let _ = kept.set(file);
                match kept.get() {
                    Some(file) => Ok(Handle::Borrowed(file)),
                    None => Err(format!(
                        "cannot open {}",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    )),
                }
            }
        }
    }
}

/// Offsets of restart intervals that the file records; each is checked
/// against the restart marker before it before it is used.
pub(super) enum Hints {
    /// Where every interval starts: `base` + `low[i]` (+ `high[i]` << 32)
    /// (NDPI).
    Table {
        base: u64,
        low: Vec<u32>,
        high: Option<Vec<u32>>,
    },
    /// Where the first interval of each MCU row starts (VMS optimisation
    /// files).
    RowStarts {
        intervals_across: u64,
        starts: Vec<u64>,
    },
}

impl Hints {
    /// Where interval `index` starts, if recorded.
    pub(super) fn get(&self, index: u64) -> Option<u64> {
        match self {
            Hints::Table { base, low, high } => {
                let i = usize::try_from(index).ok()?;
                let low = u64::from(*low.get(i)?);
                let high = match high {
                    Some(high) => u64::from(*high.get(i)?) << 32,
                    None => 0,
                };
                base.checked_add(low | high)
            }
            Hints::RowStarts {
                intervals_across,
                starts,
            } => {
                if *intervals_across == 0 || !index.is_multiple_of(*intervals_across) {
                    return None;
                }
                let row = usize::try_from(index / intervals_across).ok()?;
                starts.get(row).copied().filter(|&start| start > 0)
            }
        }
    }

    /// The last interval at or before `index` whose start may be recorded.
    fn nearest(&self, index: u64) -> u64 {
        match self {
            Hints::Table { .. } => index,
            Hints::RowStarts {
                intervals_across, ..
            } => index - index % (*intervals_across).max(1),
        }
    }
}

/// Where restart intervals start, in pieces that are allocated when a
/// start in them is first known: large JPEGs are scanned in parts.
struct Starts {
    pieces: Vec<Option<Box<[u64; STARTS_PIECE]>>>,
}

const STARTS_PIECE: usize = 1 << 12;

impl Starts {
    /// For starts 0 to `len` - 1, all unknown (0).
    fn new(len: u64) -> Self {
        let pieces = len.div_ceil(STARTS_PIECE as u64) as usize;
        Self {
            pieces: (0..pieces).map(|_| None).collect(),
        }
    }

    /// Start `index` (0 when unknown).
    fn get(&self, index: u64) -> u64 {
        let (piece, at) = Self::place(index);
        match self.pieces.get(piece) {
            Some(Some(piece)) => piece[at],
            _ => 0,
        }
    }

    fn set(&mut self, index: u64, start: u64) {
        let (piece, at) = Self::place(index);
        if let Some(piece) = self.pieces.get_mut(piece) {
            piece.get_or_insert_with(|| Box::new([0; STARTS_PIECE]))[at] = start;
        }
    }

    fn place(index: u64) -> (usize, usize) {
        (
            usize::try_from(index / STARTS_PIECE as u64).unwrap_or(usize::MAX),
            (index % STARTS_PIECE as u64) as usize,
        )
    }
}

/// Loads a JPEG's [`Hints`] when its tiles are first read.
pub(super) type HintLoader = Box<dyn Fn() -> Option<Hints> + Send + Sync>;

/// One JPEG of tiles.
pub(super) struct TiledJpeg {
    file: FileRef,
    /// Absolute offset of the SOI marker.
    start: u64,
    /// Absolute end of the JPEG's bytes.
    end: u64,
    header: Header,
    pub layout: Layout,
    load_hints: Option<HintLoader>,
    hints: OnceLock<Option<Hints>>,
    /// Where each interval starts as found by scanning or confirmed by its
    /// marker, and at index `intervals` the end of the data. Made on the
    /// first scan.
    found: Mutex<Option<Starts>>,
    /// Held while scanning, so threads that need the same markers wait for
    /// one scan rather than each reading the file.
    scanning: Mutex<()>,
}

impl TiledJpeg {
    /// Reads the header of the JPEG at `start` of `file` (whose bytes end
    /// at `end`).
    pub(super) fn header_at(file: &FileRef, start: u64, end: u64) -> Result<Header, String> {
        let handle = file.open()?;
        let end = end.min(handle.len());
        if start >= end {
            return Err(format!("JPEG data at {start}..{end}"));
        }
        let most = (end - start).min(MAX_HEADER_BYTES);
        let mut len = most.min(HEADER_BYTES);
        loop {
            let data = handle
                .read_vec_at(start, len)
                .map_err(|error| format!("cannot read the JPEG header at {start}: {error}"))?;
            match Header::parse(&data) {
                // The tables are longer than the first bytes.
                Err(HeaderError::Truncated) if len < most => len = (len * 8).min(most),
                parsed => return parsed.map_err(String::from),
            }
        }
    }

    pub(super) fn new(
        file: FileRef,
        start: u64,
        end: u64,
        header: Header,
        layout: Layout,
        load_hints: Option<HintLoader>,
    ) -> Result<Self, String> {
        // The entropy-coded data holds at least an EOI marker.
        if start
            .checked_add(header.length)
            .and_then(|data| data.checked_add(2))
            .is_none_or(|data| data > end)
        {
            return Err(format!(
                "the JPEG at {start} ends within its {}-byte header",
                header.length
            ));
        }
        Ok(Self {
            file,
            start,
            end,
            header,
            layout,
            load_hints,
            hints: OnceLock::new(),
            found: Mutex::new(None),
            scanning: Mutex::new(()),
        })
    }

    /// Absolute offset of the first interval's entropy-coded data.
    fn data_start(&self) -> u64 {
        self.start + self.header.length
    }

    fn hints(&self) -> Option<&Hints> {
        self.hints
            .get_or_init(|| self.load_hints.as_ref().and_then(|load| load()))
            .as_ref()
    }

    /// Decodes tile (`column`, `row`) as RGB.
    pub(super) fn decode_tile(&self, column: u32, row: u32) -> Result<DecodedChunk, String> {
        let layout = self.layout;
        if column >= layout.tiles_across || row >= layout.tiles_down {
            return Err(format!("tile ({column}, {row}) is outside the JPEG"));
        }
        let file = self.file.open()?;
        if layout.intervals_across == 0 {
            self.decode_whole(&file)
        } else {
            let entropy = self.interval_data(&file, layout.interval(column, row))?;
            self.decode_interval(&entropy)
        }
    }

    /// Decodes the JPEG's first tile without the restart offsets the file
    /// records (a large table in NDPI files): whether the JPEG decodes.
    pub(super) fn decode_first_tile(&self) -> Result<DecodedChunk, String> {
        let layout = self.layout;
        if layout.tiles_across == 0 || layout.tiles_down == 0 {
            return Err("it has no whole tile".into());
        }
        let file = self.file.open()?;
        if layout.intervals_across == 0 {
            return self.decode_whole(&file);
        }
        let found = self.scan(&file, 0, self.data_start(), 0)?;
        let Some(&(_, stop)) = found.last() else {
            return Err("it has no first restart interval".into());
        };
        let entropy = self.read_checked(&file, 0, self.data_start(), stop)?;
        self.decode_interval(&entropy)
    }

    /// Decodes a JPEG without restart markers (one tile).
    fn decode_whole(&self, file: &PositionalFile) -> Result<DecodedChunk, String> {
        let len = self.end - self.start;
        if len > MAX_TILE_BYTES {
            return Err(format!("a JPEG of {len} bytes"));
        }
        let data = file
            .read_vec_at(self.start, len)
            .map_err(|error| format!("cannot read the JPEG at {}: {error}", self.start))?;
        self.decode_jpeg(&data)
    }

    /// Decodes the restart interval with the entropy-coded data `entropy`
    /// (as [`Self::interval_data`] returns it).
    fn decode_interval(&self, entropy: &[u8]) -> Result<DecodedChunk, String> {
        self.decode_jpeg(&self.header.tile_jpeg(
            self.layout.tile_width,
            self.layout.tile_height,
            entropy,
        ))
    }

    /// Decodes a JPEG of one tile.
    fn decode_jpeg(&self, data: &[u8]) -> Result<DecodedChunk, String> {
        let layout = self.layout;
        let decoded = jpeg::decode(data, JpegColour::Auto)?;
        if (decoded.width, decoded.height, decoded.components)
            != (layout.tile_width, layout.tile_height, 3)
        {
            return Err(format!(
                "a tile decoded as {} × {} × {}, not {} × {} × 3",
                decoded.width,
                decoded.height,
                decoded.components,
                layout.tile_width,
                layout.tile_height
            ));
        }
        Ok(decoded_tile(
            decoded.width,
            decoded.height,
            3,
            SampleType::U8,
            decoded.pixels,
        ))
    }

    /// The entropy-coded data of interval `index`, without the marker that
    /// ends it: from where the file says it is when the restart markers
    /// confirm it, else from where scanning finds it.
    fn interval_data(&self, file: &PositionalFile, index: u64) -> Result<Vec<u8>, String> {
        let intervals = self.layout.intervals();
        if index >= intervals {
            return Err(format!("restart interval {index} of {intervals}"));
        }
        if let Some(hints) = self.hints() {
            let start = if index == 0 {
                Some(self.data_start())
            } else {
                hints.get(index)
            };
            let stop = if index + 1 == intervals {
                Some(self.end)
            } else {
                hints.get(index + 1)
            };
            if let (Some(start), Some(stop)) = (start, stop)
                && let Ok(data) = self.read_checked(file, index, start, stop)
            {
                return Ok(data);
            }
        }
        let (start, stop) = self.scanned(file, index)?;
        self.read_checked(file, index, start, stop)
    }

    /// Reads interval `index` at `start..stop` (`stop` just past the marker
    /// that ends it) and checks the markers around it.
    fn read_checked(
        &self,
        file: &PositionalFile,
        index: u64,
        start: u64,
        stop: u64,
    ) -> Result<Vec<u8>, String> {
        // Every interval but the first follows a restart marker.
        let lead = if index == 0 { 0 } else { 2 };
        let data_start = self.data_start();
        if start < data_start + lead || stop > self.end || stop < start.saturating_add(3) {
            return Err(format!("restart interval {index} at {start}..{stop}"));
        }
        if stop - start > MAX_TILE_BYTES {
            return Err(format!(
                "restart interval {index} of {} bytes",
                stop - start
            ));
        }
        let mut data = file
            .read_vec_at(start - lead, stop - start + lead)
            .map_err(|error| format!("cannot read restart interval {index}: {error}"))?;
        if index > 0 && data[..2] != [0xFF, 0xD0 + ((index - 1) % 8) as u8] {
            return Err(format!("no restart marker before interval {index}"));
        }
        let n = data.len();
        if data[n - 2..] != [0xFF, marker_after(index, self.layout.intervals())] {
            return Err(format!("no marker after restart interval {index}"));
        }
        data.truncate(n - 2);
        data.drain(..lead as usize);
        Ok(data)
    }

    /// Whether `at` is just past the restart marker that ends interval
    /// `index - 1`.
    fn follows_marker(&self, file: &PositionalFile, index: u64, at: u64) -> bool {
        let mut marker = [0u8; 2];
        index > 0
            && at >= self.data_start() + 2
            && at < self.end
            && file.read_exact_at(&mut marker, at - 2).is_ok()
            && marker == [0xFF, 0xD0 + ((index - 1) % 8) as u8]
    }

    /// The start and stop of interval `index` found by scanning the
    /// entropy-coded data for restart markers, from the nearest interval
    /// before it whose start is known.
    fn scanned(&self, file: &PositionalFile, index: u64) -> Result<(u64, u64), String> {
        let intervals = self.layout.intervals();
        let known = |found: &Option<Starts>| -> Option<(u64, u64)> {
            let found = found.as_ref()?;
            let (start, stop) = (found.get(index), found.get(index + 1));
            (start != 0 && stop != 0).then_some((start, stop))
        };
        if let Some(range) = known(&self.found.lock()) {
            return Ok(range);
        }
        let _scanning = self.scanning.lock();
        let (mut from, mut pos) = {
            let mut found = self.found.lock();
            if let Some(range) = known(&found) {
                return Ok(range);
            }
            let found = found.get_or_insert_with(|| {
                let mut starts = Starts::new(intervals + 1);
                starts.set(0, self.data_start());
                starts
            });
            // The nearest known start at or before the interval (`index` <
            // `intervals`, and the first start is known).
            let mut from = index;
            while found.get(from) == 0 {
                from -= 1;
            }
            (from, found.get(from))
        };
        // A start the file records nearer the interval saves scanning.
        if let Some(hints) = self.hints() {
            let nearest = hints.nearest(index);
            if nearest > from
                && let Some(at) = hints.get(nearest)
                && self.follows_marker(file, nearest, at)
            {
                from = nearest;
                pos = at;
            }
        }
        let new = self.scan(file, from, pos, index)?;
        let mut found = self.found.lock();
        if let Some(found) = found.as_mut() {
            for (interval, at) in new {
                found.set(interval, at);
            }
        }
        known(&found).ok_or_else(|| format!("restart interval {index} was not found"))
    }

    /// Scans the entropy-coded data from the start of interval `from` (at
    /// `pos`) to the marker that ends interval `index`: the starts found,
    /// as (interval, where its data starts; or for the number of intervals,
    /// where the data ends), from `from` on.
    fn scan(
        &self,
        file: &PositionalFile,
        from: u64,
        mut pos: u64,
        index: u64,
    ) -> Result<Vec<(u64, u64)>, String> {
        let intervals = self.layout.intervals();
        let mut found = vec![(from, pos)];
        let mut current = from;
        let mut buf = vec![0u8; SCAN_CHUNK];
        let mut pending_ff = false;
        loop {
            if pos >= self.end {
                return Err(format!(
                    "the JPEG data ends within restart interval {current}"
                ));
            }
            let len = (self.end - pos).min(SCAN_CHUNK as u64) as usize;
            file.read_exact_at(&mut buf[..len], pos)
                .map_err(|error| format!("cannot scan for restart markers: {error}"))?;
            let mut i = 0;
            while i < len {
                if !pending_ff {
                    match buf[i..len].iter().position(|&b| b == 0xFF) {
                        Some(at) => i += at + 1,
                        None => break,
                    }
                    pending_ff = true;
                    continue;
                }
                let byte = buf[i];
                i += 1;
                match byte {
                    // A stuffed zero (data), or fill bytes before a marker.
                    0x00 => pending_ff = false,
                    0xFF => {}
                    0xD0..=0xD7 | 0xD9 => {
                        pending_ff = false;
                        if byte != marker_after(current, intervals) {
                            return Err(format!(
                                "JPEG marker {byte:#04X} after restart interval {current} of \
                                 {intervals}"
                            ));
                        }
                        current += 1;
                        found.push((current, pos + i as u64));
                        if current > index {
                            return Ok(found);
                        }
                    }
                    other => {
                        return Err(format!(
                            "JPEG marker {other:#04X} within the entropy-coded data"
                        ));
                    }
                }
            }
            pos += len as u64;
        }
    }
}
