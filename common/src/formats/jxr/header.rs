//! The headers of a codestream (T.832 8.2 to 8.6): the image, its planes
//! and the table of tile packets.

use super::bits::BitReader;
use super::{JxrError, MAX_SIDE};

/// GDI_SIGNATURE: "WMPHOTO" and a zero.
const SIGNATURE: [u8; 8] = *b"WMPHOTO\0";

/// Samples of a macroblock's side.
pub(super) const MB: usize = 16;

/// Most components of a plane.
pub(super) const MAX_COMPONENTS: usize = 3;

/// The colours of the decoded image (OUTPUT_CLR_FMT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Output {
    Gray,
    Rgb,
}

/// The components of the coded planes (INTERNAL_CLR_FMT).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Internal {
    /// Luma alone.
    YOnly,
    /// Luma and two chroma components, at a quarter of the luma's samples,
    /// half of them, or all of them.
    Yuv420,
    Yuv422,
    Yuv444,
}

impl Internal {
    pub(super) fn components(self) -> usize {
        match self {
            Self::YOnly => 1,
            _ => 3,
        }
    }

    /// Whether component `component` has half the luma's columns.
    pub(super) fn half_width(self, component: usize) -> bool {
        component > 0 && matches!(self, Self::Yuv420 | Self::Yuv422)
    }

    /// Whether component `component` has half the luma's rows.
    pub(super) fn half_height(self, component: usize) -> bool {
        component > 0 && self == Self::Yuv420
    }

    /// 4 × 4 blocks of a macroblock of component `component`: across and
    /// down.
    pub(super) fn blocks(self, component: usize) -> (usize, usize) {
        (
            if self.half_width(component) { 2 } else { 4 },
            if self.half_height(component) { 2 } else { 4 },
        )
    }
}

/// A quantization parameter for each component.
pub(super) type Quant = [u8; MAX_COMPONENTS];

/// IMAGE_PLANE_HEADER( ).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Plane {
    pub internal: Internal,
    /// SCALED_FLAG: coefficients have three more bits than samples.
    pub scaled: bool,
    /// The frequency bands present (NumBands): DC, lowpass, highpass and
    /// flexbits, in this order.
    pub bands: usize,
    /// SHIFT_BITS.
    pub shift: u32,
    /// The quantization parameters of each band when they are the same for
    /// the whole plane.
    pub dc: Option<Quant>,
    pub lp: Option<Quant>,
    pub hp: Option<Quant>,
}

/// The image and plane headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Headers {
    pub width: u32,
    pub height: u32,
    /// Where the image starts in the coded samples.
    pub left: usize,
    pub top: usize,
    /// Macroblocks across and down.
    pub mb_width: usize,
    pub mb_height: usize,
    /// The first macroblock column of each tile column, and the end of the
    /// last; the same for rows.
    pub tile_columns: Vec<usize>,
    pub tile_rows: Vec<usize>,
    /// HARD_TILING_FLAG: no overlap filter across tile boundaries.
    pub hard_tiles: bool,
    /// FREQUENCY_MODE_CODESTREAM_FLAG: each band of a tile has its packet.
    pub frequency: bool,
    /// INDEX_TABLE_PRESENT_FLAG.
    pub index_table: bool,
    /// OVERLAP_MODE: how many levels of the transform are overlapped.
    pub overlap: u32,
    /// TRIM_FLEXBITS_FLAG.
    pub trim_flexbits: bool,
    pub output: Output,
    /// Bits of a sample: 8 or 16.
    pub depth: u32,
    pub primary: Plane,
    /// The alpha image plane coded with the image.
    pub alpha: Option<Plane>,
}

/// Where the tile packets lie.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Packets {
    /// Where the coded tiles start in the codestream.
    base: usize,
    /// The packets' offsets from there; `None` for a packet left out
    /// because it would be empty.
    offsets: Vec<Option<u64>>,
    /// The offsets that are there, ascending.
    starts: Vec<u64>,
    /// Whether the codestream ends with its last packet, as far as is known.
    complete: bool,
}

/// The data of a tile packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Packet<'a> {
    pub data: &'a [u8],
    /// Whether the packet is known to end with the data, so that nothing of
    /// it should be left once the tile is read.
    pub ends: bool,
}

impl Packets {
    fn new(base: usize, offsets: Vec<Option<u64>>, complete: bool) -> Self {
        let mut starts: Vec<u64> = offsets.iter().copied().flatten().collect();
        starts.sort_unstable();
        starts.dedup();
        Self {
            base,
            offsets,
            starts,
            complete,
        }
    }

    /// Packet `index`, which ends where the next one in the codestream
    /// starts; `None` when it is left out.
    pub(super) fn packet<'a>(
        &self,
        codestream: &'a [u8],
        index: usize,
    ) -> Result<Option<Packet<'a>>, JxrError> {
        let offset = self
            .offsets
            .get(index)
            .ok_or_else(|| JxrError::Invalid(format!("there is no tile packet {index}")))?;
        let Some(offset) = *offset else {
            return Ok(None);
        };
        let place = |offset: u64| {
            usize::try_from(offset)
                .ok()
                .and_then(|offset| self.base.checked_add(offset))
        };
        let next = self.starts.partition_point(|&start| start <= offset);
        let (end, ends) = match self.starts.get(next) {
            Some(&next) => (place(next).unwrap_or(usize::MAX), true),
            None => (codestream.len(), self.complete),
        };
        place(offset)
            .and_then(|start| codestream.get(start..end.min(codestream.len())))
            .map(|data| Some(Packet { data, ends }))
            .ok_or_else(|| {
                JxrError::Invalid(format!("tile packet {index} lies past the end of the data"))
            })
    }
}

fn cut_short() -> JxrError {
    JxrError::Invalid("the headers are cut short".into())
}

fn unsupported(what: impl Into<String>) -> JxrError {
    JxrError::Unsupported(what.into())
}

fn invalid(what: impl Into<String>) -> JxrError {
    JxrError::Invalid(what.into())
}

/// Reads the image header and the plane headers; the reader is left at the
/// index table.
pub(super) fn read_headers(bits: &mut BitReader) -> Result<Headers, JxrError> {
    for expected in SIGNATURE {
        if bits.bits(8) != u32::from(expected) {
            return Err(invalid("the codestream does not start with its signature"));
        }
    }
    let version = bits.bits(4);
    if version != 1 {
        return Err(unsupported(format!("codestreams of version {version}")));
    }
    let hard_tiles = bits.flag();
    // RESERVED_C is 1 in JPEG XR; HD Photo, its predecessor, has 0.
    let subversion = bits.bits(3);
    if subversion > 1 {
        return Err(unsupported(format!(
            "codestreams of subversion {subversion}"
        )));
    }
    let tiling = bits.flag();
    let frequency = bits.flag();
    // SPATIAL_XFRM_SUBORDINATE is a hint for displays.
    bits.bits(3);
    let index_table = bits.flag();
    let overlap = bits.bits(2);
    let short = bits.flag();
    // LONG_WORD_FLAG says whether 16-bit arithmetic is enough; 32 bits
    // always are.
    bits.flag();
    let windowing = bits.flag();
    let trim_flexbits = bits.flag();
    // RESERVED_D, RED_BLUE_NOT_SWAPPED_FLAG (for bit depths not read here)
    // and PREMULTIPLIED_ALPHA_FLAG.
    bits.bits(3);
    let alpha = bits.flag();
    let colours = bits.bits(4);
    let bit_depth = bits.bits(4);
    let mut minus_1 = || bits.bits(if short { 16 } else { 32 });
    let (width, height) = (minus_1(), minus_1());
    let (mut columns, mut rows) = (Vec::new(), Vec::new());
    if tiling {
        let column_count = bits.bits(12);
        let row_count = bits.bits(12);
        let mut sizes = |count: u32| -> Vec<usize> {
            (0..count)
                .map(|_| bits.bits(if short { 8 } else { 16 }) as usize)
                .collect()
        };
        columns = sizes(column_count);
        rows = sizes(row_count);
    }
    let margins = windowing.then(|| [(); 4].map(|()| bits.bits(6)));
    if bits.overrun() {
        return Err(cut_short());
    }

    if width >= MAX_SIDE || height >= MAX_SIDE {
        return Err(unsupported(format!(
            "images of {} × {} pixels (more than {MAX_SIDE} on a side)",
            u64::from(width) + 1,
            u64::from(height) + 1
        )));
    }
    let (width, height) = (width + 1, height + 1);
    if overlap > 2 {
        return Err(invalid(format!("overlap mode {overlap}")));
    }
    if subversion == 0 && overlap > 0 {
        // Its overlap filters are not those of the standard; without them
        // the two are the same.
        return Err(unsupported("HD Photo images with overlapped transforms"));
    }
    let output = match colours {
        0 => Output::Gray,
        7 => Output::Rgb,
        1 => return Err(unsupported("YUV 4:2:0 images")),
        2 => return Err(unsupported("YUV 4:2:2 images")),
        3 => return Err(unsupported("YUV 4:4:4 images")),
        4 => return Err(unsupported("CMYK images")),
        5 => return Err(unsupported("CMYK images without colour transform")),
        6 => return Err(unsupported("images of several unrelated channels")),
        8 => return Err(unsupported("RGBE (floating point) images")),
        other => return Err(invalid(format!("output colour format {other}"))),
    };
    let depth = match bit_depth {
        1 => 8,
        2 => 16,
        0 | 15 => return Err(unsupported("samples of 1 bit")),
        3 => return Err(unsupported("signed 16-bit samples")),
        4 => return Err(unsupported("16-bit floating point samples")),
        6 => return Err(unsupported("signed 32-bit samples")),
        7 => return Err(unsupported("32-bit floating point samples")),
        8 => return Err(unsupported("samples of 5 bits")),
        9 => return Err(unsupported("samples of 10 bits")),
        10 => return Err(unsupported("samples of 5 and 6 bits")),
        other => return Err(invalid(format!("output bit depth {other}"))),
    };
    let to_whole = |size: u32| (MB as u32 - size % MB as u32) % MB as u32;
    let [top, left, bottom, right] = margins.unwrap_or([0, 0, to_whole(height), to_whole(width)]);
    let macroblocks = |size: u32, before: u32, after: u32| -> Result<usize, JxrError> {
        // At most 2^16 + 2 × 63.
        let coded = (size + before + after) as usize;
        if !coded.is_multiple_of(MB) {
            return Err(invalid(format!(
                "{size} samples with margins of {before} and {after} are not whole macroblocks"
            )));
        }
        Ok(coded / MB)
    };
    let mb_width = macroblocks(width, left, right)?;
    let mb_height = macroblocks(height, top, bottom)?;
    let tile_columns = tile_boundaries(&columns, mb_width)?;
    let tile_rows = tile_boundaries(&rows, mb_height)?;

    let primary = read_plane(bits, depth)?;
    match (output, primary.internal) {
        (Output::Gray, Internal::YOnly) | (Output::Rgb, _) => {}
        (Output::Gray, _) => return Err(unsupported("grey images coded with chroma")),
    }
    let alpha = if alpha {
        let plane = read_plane(bits, depth)?;
        if plane.internal != Internal::YOnly || plane.bands > primary.bands {
            return Err(invalid("the alpha plane's header"));
        }
        Some(plane)
    } else {
        None
    };
    if bits.overrun() {
        return Err(cut_short());
    }
    if overlap == 2 && matches!(primary.internal, Internal::Yuv420 | Internal::Yuv422) {
        // The corners of subsampled chroma are coded as the difference from
        // their neighbours, which must not be corners themselves.
        let narrow = |boundaries: &[usize]| boundaries.windows(2).any(|pair| pair[1] - pair[0] < 2);
        if mb_width < 2 || (hard_tiles && narrow(&tile_columns)) {
            return Err(invalid(
                "subsampled chroma with two overlaps needs tiles of two macroblocks across",
            ));
        }
    }
    Ok(Headers {
        width,
        height,
        left: left as usize,
        top: top as usize,
        mb_width,
        mb_height,
        tile_columns,
        tile_rows,
        hard_tiles,
        frequency,
        index_table,
        overlap,
        trim_flexbits,
        output,
        depth,
        primary,
        alpha,
    })
}

/// Where tiles of `sizes` macroblocks, and the one after them, start and
/// end among `total` macroblocks.
fn tile_boundaries(sizes: &[usize], total: usize) -> Result<Vec<usize>, JxrError> {
    let mut boundaries = Vec::with_capacity(sizes.len() + 2);
    let mut at = 0usize;
    boundaries.push(at);
    for &size in sizes {
        // At most 4095 sizes below 2^16: no overflow.
        at += size;
        if size == 0 || at >= total {
            return Err(invalid(format!(
                "tiles up to macroblock {at} (one of {size}) in an image of {total}"
            )));
        }
        boundaries.push(at);
    }
    boundaries.push(total);
    Ok(boundaries)
}

/// IMAGE_PLANE_HEADER( ).
fn read_plane(bits: &mut BitReader, depth: u32) -> Result<Plane, JxrError> {
    let internal = match bits.bits(3) {
        0 => Internal::YOnly,
        1 => Internal::Yuv420,
        2 => Internal::Yuv422,
        3 => Internal::Yuv444,
        4 => return Err(unsupported("planes of four components (YUVK)")),
        6 => return Err(unsupported("planes of several unrelated components")),
        other => return Err(invalid(format!("internal colour format {other}"))),
    };
    let scaled = bits.flag();
    let bands = match bits.bits(4) {
        absent @ 0..=3 => 4 - absent as usize,
        other => return Err(invalid(format!("frequency bands {other}"))),
    };
    if internal != Internal::YOnly {
        // CHROMA_CENTERING_X and CHROMA_CENTERING_Y, or reserved bits.
        bits.bits(8);
    }
    let shift = if depth == 16 { bits.bits(8) } else { 0 };
    if shift > 16 {
        return Err(invalid(format!("16-bit samples shifted by {shift} bits")));
    }
    let components = internal.components();
    let (mut dc, mut lp, mut hp) = (None, None, None);
    if bits.flag() {
        dc = Some(read_quant(bits, components)?);
    }
    if bands > 1 {
        // RESERVED_I_BIT.
        bits.flag();
        if bits.flag() {
            lp = Some(read_quant(bits, components)?);
        }
        if bands > 2 {
            // RESERVED_J_BIT.
            bits.flag();
            if bits.flag() {
                hp = Some(read_quant(bits, components)?);
            }
        }
    }
    bits.align();
    Ok(Plane {
        internal,
        scaled,
        bands,
        shift,
        dc,
        lp,
        hp,
    })
}

/// The quantization parameters of one set: DC_QP( ), or an iteration of
/// LP_QP( ) or HP_QP( ).
pub(super) fn read_quant(bits: &mut BitReader, components: usize) -> Result<Quant, JxrError> {
    let mode = if components == 1 { 0 } else { bits.bits(2) };
    let mut next = || bits.bits(8) as u8;
    match mode {
        // UNIFORM, SEPARATE and INDEPENDENT.
        0 => Ok([next(); MAX_COMPONENTS]),
        1 => {
            let (luma, chroma) = (next(), next());
            Ok([luma, chroma, chroma])
        }
        2 => Ok([next(), next(), next()]),
        other => Err(invalid(format!("quantization parameter mode {other}"))),
    }
}

/// Reads the index table and what else precedes the coded tiles, after
/// [`read_headers`]. `complete` says that the last byte of the codestream is
/// known to be its last.
pub(super) fn read_packets(
    bits: &mut BitReader,
    headers: &Headers,
    codestream: &[u8],
    complete: bool,
) -> Result<Packets, JxrError> {
    let tiles = (headers.tile_columns.len() - 1) * (headers.tile_rows.len() - 1);
    let packets = if headers.frequency {
        tiles * headers.primary.bands
    } else {
        tiles
    };
    let offsets = if headers.index_table {
        let code = bits.bits(16);
        if code != 1 {
            return Err(invalid(format!("the index table starts with {code:#06x}")));
        }
        // Every entry takes a byte at least.
        let left = codestream.len().saturating_sub(bits.position() / 8);
        if packets > left {
            return Err(invalid(format!("an index of {packets} tile packets")));
        }
        (0..packets).map(|_| read_length(bits)).collect()
    } else if packets == 1 && !headers.frequency {
        vec![Some(0)]
    } else {
        return Err(invalid("several tile packets without an index table"));
    };
    // PROFILE_LEVEL_INFO( ) and bytes reserved for the future.
    let subsequent = read_length(bits).unwrap_or(0);
    if bits.overrun() {
        return Err(cut_short());
    }
    let base = usize::try_from(subsequent)
        .ok()
        .and_then(|count| bits.align().checked_add(count))
        .filter(|&base| base < codestream.len())
        .ok_or_else(|| invalid("the image has no coded tiles"))?;
    Ok(Packets::new(base, offsets, complete))
}

/// VLW_ESC( ): a length or an offset; `None` for an escape, which stands
/// for something left out.
fn read_length(bits: &mut BitReader) -> Option<u64> {
    match bits.bits(8) {
        first @ 0..0xFB => Some(u64::from(first << 8 | bits.bits(8))),
        0xFB => Some(u64::from(bits.bits(32))),
        0xFC => Some(u64::from(bits.bits(32)) << 32 | u64::from(bits.bits(32))),
        _ => None,
    }
}
