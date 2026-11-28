//! The codestream's markers (T.800 Annex A): the geometry of the image and
//! its tiles, how components are coded and quantised, and where each
//! tile-part's data lies.

use super::Result;
use std::ops::Range;

/// Most components an image may have.
pub(super) const MAX_COMPONENTS: usize = 8;

/// Most bits per sample.
pub(super) const MAX_PRECISION: u8 = 16;

/// Most tiles of an image.
const MAX_TILES: u64 = 65_535;

/// Most decomposition levels (T.800 Table A.15).
pub(super) const MAX_LEVELS: u8 = 32;

/// Most sub-bands of a component: LL and three for each level.
const MAX_BANDS: usize = 3 * MAX_LEVELS as usize + 1;

pub(super) mod marker {
    pub const SOC: u16 = 0xFF4F;
    pub const CAP: u16 = 0xFF50;
    pub const SIZ: u16 = 0xFF51;
    pub const COD: u16 = 0xFF52;
    pub const COC: u16 = 0xFF53;
    pub const TLM: u16 = 0xFF55;
    pub const PRF: u16 = 0xFF56;
    pub const PLM: u16 = 0xFF57;
    pub const PLT: u16 = 0xFF58;
    pub const CPF: u16 = 0xFF59;
    pub const QCD: u16 = 0xFF5C;
    pub const QCC: u16 = 0xFF5D;
    pub const RGN: u16 = 0xFF5E;
    pub const POC: u16 = 0xFF5F;
    pub const PPM: u16 = 0xFF60;
    pub const PPT: u16 = 0xFF61;
    pub const CRG: u16 = 0xFF63;
    pub const COM: u16 = 0xFF64;
    pub const SOT: u16 = 0xFF90;
    pub const SOP: u16 = 0xFF91;
    pub const EPH: u16 = 0xFF92;
    pub const SOD: u16 = 0xFF93;
    pub const EOC: u16 = 0xFFD9;
}

/// Code-block style flags (T.800 Table A.19).
pub(super) mod block_style {
    /// Selective arithmetic coding bypass.
    pub const BYPASS: u8 = 0x01;
    /// Context probabilities start afresh after every coding pass.
    pub const RESET: u8 = 0x02;
    /// Every coding pass ends its codeword segment.
    pub const TERMINATE: u8 = 0x04;
    /// Contexts do not look at the stripe below.
    pub const CAUSAL: u8 = 0x08;
    /// Every cleanup pass ends with a segmentation symbol.
    pub const SEGMENTATION: u8 = 0x20;
    /// The flags of Part 1 (0x10, predictable termination, changes nothing
    /// for a decoder).
    pub const PART_1: u8 = 0x3F;
}

pub(super) fn u16_at(data: &[u8], at: usize) -> Option<u16> {
    let bytes = data.get(at..at.checked_add(2)?)?;
    Some(u16::from_be_bytes([bytes[0], bytes[1]]))
}

pub(super) fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// The name of marker `code`, for messages.
fn name(code: u16) -> String {
    let known = match code {
        marker::SOC => "SOC",
        marker::CAP => "CAP",
        marker::SIZ => "SIZ",
        marker::COD => "COD",
        marker::COC => "COC",
        marker::TLM => "TLM",
        marker::PRF => "PRF",
        marker::PLM => "PLM",
        marker::PLT => "PLT",
        marker::CPF => "CPF",
        marker::QCD => "QCD",
        marker::QCC => "QCC",
        marker::RGN => "RGN",
        marker::POC => "POC",
        marker::PPM => "PPM",
        marker::PPT => "PPT",
        marker::CRG => "CRG",
        marker::COM => "COM",
        marker::SOT => "SOT",
        marker::SOP => "SOP",
        marker::EPH => "EPH",
        marker::SOD => "SOD",
        marker::EOC => "EOC",
        _ => return format!("0x{code:04X}"),
    };
    known.to_string()
}

/// Reads the fields of a marker segment.
struct Fields<'a> {
    marker: u16,
    rest: &'a [u8],
}

impl<'a> Fields<'a> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let Some((head, rest)) = self.rest.split_first_chunk::<N>() else {
            return Err(format!("the {} marker segment is short", name(self.marker)));
        };
        self.rest = rest;
        Ok(*head)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_be_bytes(self.bytes()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_be_bytes(self.bytes()?))
    }

    /// The segment must have been read to its end.
    fn finish(&self) -> Result<()> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "the {} marker segment has {} bytes too many",
                name(self.marker),
                self.rest.len()
            ))
        }
    }
}

/// A component as SIZ describes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ComponentSize {
    pub precision: u8,
    pub signed: bool,
    /// XRsiz and YRsiz: the distance between samples on the reference grid.
    pub dx: u8,
    pub dy: u8,
}

/// The image and tile geometry on the reference grid (T.800 A.5.1, B.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Size {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    tile_x0: u32,
    tile_y0: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles_wide: u32,
    pub tiles_high: u32,
    pub components: Vec<ComponentSize>,
}

impl Size {
    fn parse(fields: &mut Fields) -> Result<Self> {
        let _capabilities = fields.u16()?;
        let (x1, y1) = (fields.u32()?, fields.u32()?);
        let (x0, y0) = (fields.u32()?, fields.u32()?);
        let (tile_width, tile_height) = (fields.u32()?, fields.u32()?);
        let (tile_x0, tile_y0) = (fields.u32()?, fields.u32()?);
        let count = usize::from(fields.u16()?);
        if x1 <= x0 || y1 <= y0 {
            return Err("the image is empty".to_string());
        }
        if count == 0 || count > MAX_COMPONENTS {
            return Err(format!(
                "{count} components (1 to {MAX_COMPONENTS} are supported)"
            ));
        }
        let mut components = Vec::with_capacity(count);
        for _ in 0..count {
            let [depth, dx, dy] = fields.bytes()?;
            let precision = (depth & 0x7F) + 1;
            if precision > MAX_PRECISION {
                return Err(format!(
                    "{precision}-bit samples (at most {MAX_PRECISION} bits are supported)"
                ));
            }
            if dx == 0 || dy == 0 {
                return Err("a component without samples".to_string());
            }
            components.push(ComponentSize {
                precision,
                signed: depth & 0x80 != 0,
                dx,
                dy,
            });
        }
        fields.finish()?;
        if tile_width == 0 || tile_height == 0 {
            return Err("tiles without pixels".to_string());
        }
        // The first tile holds some of the image.
        let first_ends = |start: u32, size: u32| u64::from(start) + u64::from(size);
        if tile_x0 > x0
            || tile_y0 > y0
            || first_ends(tile_x0, tile_width) <= u64::from(x0)
            || first_ends(tile_y0, tile_height) <= u64::from(y0)
        {
            return Err("the tile grid does not cover the image".to_string());
        }
        let tiles_wide = (x1 - tile_x0).div_ceil(tile_width);
        let tiles_high = (y1 - tile_y0).div_ceil(tile_height);
        let tiles = u64::from(tiles_wide) * u64::from(tiles_high);
        if tiles > MAX_TILES {
            return Err(format!("{tiles} tiles (at most {MAX_TILES})"));
        }
        let size = Self {
            x0,
            y0,
            x1,
            y1,
            tile_x0,
            tile_y0,
            tile_width,
            tile_height,
            tiles_wide,
            tiles_high,
            components,
        };
        for index in 0..size.components.len() {
            let (cx0, cy0, cx1, cy1) = size.component_bounds(index);
            if cx0 >= cx1 || cy0 >= cy1 {
                return Err(format!("component {index} has no samples"));
            }
        }
        Ok(size)
    }

    pub fn tiles(&self) -> u32 {
        self.tiles_wide * self.tiles_high
    }

    /// The samples of component `index`: x0, y0, x1, y1.
    pub fn component_bounds(&self, index: usize) -> (u32, u32, u32, u32) {
        let c = &self.components[index];
        (
            self.x0.div_ceil(c.dx.into()),
            self.y0.div_ceil(c.dy.into()),
            self.x1.div_ceil(c.dx.into()),
            self.y1.div_ceil(c.dy.into()),
        )
    }

    /// The part of the image in tile `index`, on the reference grid: x0, y0,
    /// x1, y1 (T.800 B.3).
    pub fn tile_bounds(&self, index: u32) -> (u32, u32, u32, u32) {
        let column = u64::from(index % self.tiles_wide);
        let row = u64::from(index / self.tiles_wide);
        let span = |origin: u32, size: u32, cell: u64, lo: u32, hi: u32| {
            let start = u64::from(origin) + cell * u64::from(size);
            let end = start + u64::from(size);
            (
                start.max(lo.into()).min(hi.into()) as u32,
                end.max(lo.into()).min(hi.into()) as u32,
            )
        };
        let (x0, x1) = span(self.tile_x0, self.tile_width, column, self.x0, self.x1);
        let (y0, y1) = span(self.tile_y0, self.tile_height, row, self.y0, self.y1);
        (x0, y0, x1, y1)
    }
}

/// In which order packets follow each other (T.800 B.12): L is the layer,
/// R the resolution, C the component and P the position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Progression {
    Lrcp,
    Rlcp,
    Rpcl,
    Pcrl,
    Cprl,
}

impl Progression {
    fn from_code(code: u8) -> Result<Self> {
        Ok(match code {
            0 => Self::Lrcp,
            1 => Self::Rlcp,
            2 => Self::Rpcl,
            3 => Self::Pcrl,
            4 => Self::Cprl,
            _ => return Err(format!("progression order {code}")),
        })
    }
}

/// A run of packets in one progression order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Volume {
    pub order: Progression,
    pub resolutions: (u8, u8),
    pub components: (u16, u16),
    /// Layers from 0 to (not including) this one.
    pub layers: u16,
}

/// How the code-blocks of a component are coded (T.800 A.6.1, A.6.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CodingStyle {
    pub levels: u8,
    /// log2 of the width and height of code-blocks.
    pub block_width: u8,
    pub block_height: u8,
    pub block_style: u8,
    pub reversible: bool,
    /// log2 of the precincts' width (low four bits) and height, by
    /// resolution.
    precincts: [u8; MAX_LEVELS as usize + 1],
}

impl CodingStyle {
    fn parse(fields: &mut Fields, has_precincts: bool) -> Result<Self> {
        let [levels, width, height, block_style, transform] = fields.bytes()?;
        if levels > MAX_LEVELS {
            return Err(format!("{levels} decomposition levels"));
        }
        if width > 8 || height > 8 || width + height > 8 {
            return Err(format!(
                "code-blocks of 2^{} × 2^{} samples",
                u32::from(width) + 2,
                u32::from(height) + 2
            ));
        }
        if block_style & !block_style::PART_1 != 0 {
            return Err(if block_style & 0x40 != 0 {
                "high-throughput code-blocks (HTJ2K, JPEG 2000 Part 15) are not supported"
                    .to_string()
            } else {
                format!("code-block style 0x{block_style:02X} is not supported")
            });
        }
        let reversible = match transform {
            0 => false,
            1 => true,
            other => {
                return Err(format!(
                    "wavelet transform {other} (JPEG 2000 Part 2) is not supported"
                ));
            }
        };
        let mut precincts = [0xFF; MAX_LEVELS as usize + 1];
        if has_precincts {
            for (resolution, slot) in precincts[..=usize::from(levels)].iter_mut().enumerate() {
                let size = fields.u8()?;
                if resolution > 0 && (size & 0x0F == 0 || size >> 4 == 0) {
                    return Err(format!("a precinct size of 0x{size:02X}"));
                }
                *slot = size;
            }
        }
        Ok(Self {
            levels,
            block_width: width + 2,
            block_height: height + 2,
            block_style,
            reversible,
            precincts,
        })
    }

    /// log2 of the width and height of the precincts of `resolution`.
    pub fn precinct(&self, resolution: u8) -> (u8, u8) {
        let size = self.precincts[usize::from(resolution.min(MAX_LEVELS))];
        (size & 0x0F, size >> 4)
    }
}

/// How coefficients are quantised (T.800 A.6.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Quantisation {
    pub guard_bits: u8,
    /// Every sub-band has its own step size.
    expounded: bool,
    /// The steps are exponents only.
    pub exponents_only: bool,
    /// Exponent (five bits) and mantissa (eleven), by sub-band.
    steps: [u16; MAX_BANDS],
    count: usize,
}

impl Quantisation {
    fn parse(fields: &mut Fields) -> Result<Self> {
        let style = fields.u8()?;
        let mut quantisation = Self {
            guard_bits: style >> 5,
            expounded: true,
            exponents_only: false,
            steps: [0; MAX_BANDS],
            count: 0,
        };
        match style & 0x1F {
            0 => quantisation.exponents_only = true,
            1 => quantisation.expounded = false,
            2 => {}
            other => {
                return Err(format!(
                    "quantisation style {other} (JPEG 2000 Part 2) is not supported"
                ));
            }
        }
        while !fields.rest.is_empty() {
            let step = if quantisation.exponents_only {
                u16::from(fields.u8()? >> 3) << 11
            } else {
                fields.u16()?
            };
            let Some(slot) = quantisation.steps.get_mut(quantisation.count) else {
                return Err("too many quantisation steps".to_string());
            };
            *slot = step;
            quantisation.count += 1;
            if !quantisation.expounded {
                break;
            }
        }
        fields.finish()?;
        if quantisation.count == 0 {
            return Err("no quantisation steps".to_string());
        }
        Ok(quantisation)
    }

    /// Exponent and mantissa of the step size of sub-band `band` (0 is LL of
    /// resolution 0, else 0 to 2 are HL, LH and HH) of `resolution`.
    pub fn step(&self, resolution: u8, band: usize) -> Option<(u8, u16)> {
        let resolution = usize::from(resolution);
        let split = |step: u16| ((step >> 11) as u8, step & 0x7FF);
        if self.expounded {
            let index = match resolution {
                0 => 0,
                r => 3 * (r - 1) + 1 + band,
            };
            return self.steps[..self.count].get(index).copied().map(split);
        }
        // Derived from the LL sub-band's (T.800 E.1.1, equation E-5).
        let (exponent, mantissa) = split(self.steps[0]);
        let drop = resolution.saturating_sub(1).min(usize::from(u8::MAX)) as u8;
        Some((exponent.saturating_sub(drop), mantissa))
    }
}

/// How one component of a tile is coded. A value from a more specific
/// marker (its rank) replaces one from a less specific one.
#[derive(Debug, Clone, Default)]
pub(super) struct ComponentParams {
    pub coding: Option<CodingStyle>,
    coding_rank: u8,
    pub quantisation: Option<Quantisation>,
    quantisation_rank: u8,
    /// The up-shift of the region of interest.
    pub roi_shift: u8,
    roi_rank: u8,
}

/// Where a marker segment was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scope {
    Main,
    Tile,
}

impl Scope {
    /// The rank of a marker for all components; that of a marker for one
    /// component is one higher (T.800 A.6).
    fn rank(self) -> u8 {
        match self {
            Self::Main => 1,
            Self::Tile => 3,
        }
    }
}

/// How a tile is coded: the main header's defaults, then what the
/// tile-part headers say.
#[derive(Debug, Clone)]
pub(super) struct Params {
    pub order: Progression,
    pub layers: u16,
    /// Whether the first three components went through the component
    /// transform.
    pub component_transform: bool,
    /// Every packet header is followed by EPH.
    pub end_markers: bool,
    has_default: bool,
    pub components: Vec<ComponentParams>,
    /// Progression order changes.
    pub changes: Vec<Volume>,
}

impl Params {
    fn new(components: usize) -> Self {
        Self {
            order: Progression::Lrcp,
            layers: 1,
            component_transform: false,
            end_markers: false,
            has_default: false,
            components: vec![ComponentParams::default(); components],
            changes: Vec::new(),
        }
    }

    fn component(&mut self, fields: &mut Fields) -> Result<&mut ComponentParams> {
        // One byte: there are fewer than 257 components.
        let index = fields.u8()?;
        let name = name(fields.marker);
        self.components
            .get_mut(usize::from(index))
            .ok_or_else(|| format!("{name} for component {index}, which does not exist"))
    }

    fn read_cod(&mut self, fields: &mut Fields, scope: Scope) -> Result<()> {
        let style = fields.u8()?;
        if style & !0x07 != 0 {
            return Err(format!(
                "coding style 0x{style:02X} (JPEG 2000 Part 2) is not supported"
            ));
        }
        let order = Progression::from_code(fields.u8()?)?;
        let layers = fields.u16()?;
        if layers == 0 {
            return Err("no quality layers".to_string());
        }
        let transform = fields.u8()?;
        if transform > 1 {
            return Err(format!(
                "component transform {transform} (JPEG 2000 Part 2) is not supported"
            ));
        }
        let coding = CodingStyle::parse(fields, style & 1 != 0)?;
        fields.finish()?;
        self.order = order;
        self.layers = layers;
        self.component_transform = transform == 1;
        self.end_markers = style & 4 != 0;
        self.has_default = true;
        let rank = scope.rank();
        for component in &mut self.components {
            if component.coding_rank <= rank {
                component.coding = Some(coding.clone());
                component.coding_rank = rank;
            }
        }
        Ok(())
    }

    fn read_coc(&mut self, fields: &mut Fields, scope: Scope) -> Result<()> {
        let rank = scope.rank() + 1;
        let component = self.component(fields)?;
        let style = fields.u8()?;
        if style & !1 != 0 {
            return Err(format!("component coding style 0x{style:02X}"));
        }
        let coding = CodingStyle::parse(fields, style & 1 != 0)?;
        fields.finish()?;
        component.coding = Some(coding);
        component.coding_rank = rank;
        Ok(())
    }

    fn read_qcd(&mut self, fields: &mut Fields, scope: Scope) -> Result<()> {
        let quantisation = Quantisation::parse(fields)?;
        let rank = scope.rank();
        for component in &mut self.components {
            if component.quantisation_rank <= rank {
                component.quantisation = Some(quantisation.clone());
                component.quantisation_rank = rank;
            }
        }
        Ok(())
    }

    fn read_qcc(&mut self, fields: &mut Fields, scope: Scope) -> Result<()> {
        let rank = scope.rank() + 1;
        let component = self.component(fields)?;
        component.quantisation = Some(Quantisation::parse(fields)?);
        component.quantisation_rank = rank;
        Ok(())
    }

    fn read_rgn(&mut self, fields: &mut Fields, scope: Scope) -> Result<()> {
        let rank = scope.rank() + 1;
        let component = self.component(fields)?;
        let [style, shift] = fields.bytes()?;
        fields.finish()?;
        if style != 0 {
            return Err(format!(
                "region of interest style {style} (JPEG 2000 Part 2) is not supported"
            ));
        }
        if rank >= component.roi_rank {
            component.roi_shift = shift;
            component.roi_rank = rank;
        }
        Ok(())
    }

    /// Reads the progression order changes of a POC segment.
    fn read_poc(&self, fields: &mut Fields) -> Result<Vec<Volume>> {
        let mut volumes = Vec::new();
        while !fields.rest.is_empty() {
            let [resolution_start, component_start] = fields.bytes()?;
            let layers = fields.u16()?;
            let [resolution_end, component_end, order] = fields.bytes()?;
            // 0 stands for 256.
            let component_end = match component_end {
                0 => 256,
                end => u16::from(end),
            };
            let component_start = u16::from(component_start);
            if layers == 0
                || resolution_start >= resolution_end
                || component_start >= component_end
                || resolution_end > MAX_LEVELS + 1
            {
                return Err("a progression order change without packets".to_string());
            }
            volumes.push(Volume {
                order: Progression::from_code(order)?,
                resolutions: (resolution_start, resolution_end),
                components: (component_start, component_end),
                layers,
            });
        }
        if volumes.is_empty() {
            return Err("an empty POC marker segment".to_string());
        }
        Ok(volumes)
    }

    /// The packets of a tile without progression order changes.
    fn whole(&self) -> Volume {
        Volume {
            order: self.order,
            resolutions: (0, MAX_LEVELS + 1),
            components: (0, MAX_COMPONENTS as u16),
            layers: self.layers,
        }
    }

    /// The runs of packets, in order.
    pub fn volumes(&self) -> Vec<Volume> {
        if self.changes.is_empty() {
            vec![self.whole()]
        } else {
            self.changes.clone()
        }
    }
}

/// The main header of a codestream, and where its tile-parts start.
#[derive(Debug)]
pub(super) struct Codestream<'a> {
    data: &'a [u8],
    pub size: Size,
    pub params: Params,
    /// The packet headers of each tile-part, in the order of the tile-parts,
    /// when the main header holds them (PPM).
    packed_headers: Option<Vec<Vec<u8>>>,
    first_tile_part: usize,
}

/// A tile-part.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct TilePart {
    pub tile: u32,
    /// Its place among the tile-parts of the codestream.
    index: usize,
    /// Its place among the tile-parts of the tile.
    part: u8,
    /// From after the SOT marker segment to the end of the tile-part's data.
    range: Range<usize>,
    /// The data ends before the tile-part does.
    pub cut: bool,
}

/// What a tile-part holds besides marker segments that change [`Params`].
#[derive(Debug)]
pub(super) struct TilePartContent<'a> {
    pub data: &'a [u8],
    /// Packet headers (PPM or PPT).
    pub packed_headers: Option<Vec<u8>>,
}

/// The segment of marker `code` whose length field is at `at`: its content,
/// and where it ends.
fn segment<'a>(data: &'a [u8], code: u16, at: usize) -> Result<(Fields<'a>, usize)> {
    let end = u16_at(data, at)
        .map(usize::from)
        .filter(|&len| len >= 2)
        .and_then(|len| at.checked_add(len));
    match end.and_then(|end| Some((data.get(at + 2..end)?, end))) {
        Some((rest, end)) => Ok((Fields { marker: code, rest }, end)),
        None => Err(format!(
            "the {} marker segment ends past the data",
            name(code)
        )),
    }
}

/// Joins the numbered parts of packed packet headers, whose numbers are to
/// follow each other.
fn join_parts(mut parts: Vec<(u8, &[u8])>, what: &str) -> Result<Vec<u8>> {
    parts.sort_by_key(|(index, _)| *index);
    for pair in parts.windows(2) {
        if pair[0].0.checked_add(1) != Some(pair[1].0) {
            return Err(format!(
                "the {what} marker segments {} and {} follow each other",
                pair[0].0, pair[1].0
            ));
        }
    }
    Ok(parts
        .iter()
        .flat_map(|(_, bytes)| *bytes)
        .copied()
        .collect())
}

/// Splits the content of PPM segments into the packet headers of each
/// tile-part (T.800 A.7.4).
fn split_packed_headers(all: &[u8]) -> Result<Vec<Vec<u8>>> {
    let mut parts = Vec::new();
    let mut at = 0;
    while at < all.len() {
        let end = u32_at(all, at)
            .and_then(|len| usize::try_from(len).ok())
            .and_then(|len| (at + 4).checked_add(len));
        let part = end.and_then(|end| Some((all.get(at + 4..end)?, end)));
        let Some((bytes, end)) = part else {
            return Err("the packed packet headers (PPM) are cut short".to_string());
        };
        parts.push(bytes.to_vec());
        at = end;
    }
    Ok(parts)
}

impl<'a> Codestream<'a> {
    /// Reads the main header.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if u16_at(data, 0) != Some(marker::SOC) {
            return Err("not a JPEG 2000 codestream".to_string());
        }
        if u16_at(data, 2) != Some(marker::SIZ) {
            return Err("the codestream does not start with the image size".to_string());
        }
        let (mut fields, mut at) = segment(data, marker::SIZ, 4)?;
        let size = Size::parse(&mut fields)?;
        let mut params = Params::new(size.components.len());
        let mut packed = Vec::new();
        loop {
            let Some(code) = u16_at(data, at) else {
                return Err("the codestream ends in its main header".to_string());
            };
            if code == marker::SOT {
                break;
            }
            if matches!(code, 0xFF30..=0xFF3F) {
                // Markers without a segment.
                at += 2;
                continue;
            }
            let (mut fields, end) = segment(data, code, at + 2)?;
            let fields = &mut fields;
            match code {
                marker::COD => params.read_cod(fields, Scope::Main)?,
                marker::COC => params.read_coc(fields, Scope::Main)?,
                marker::QCD => params.read_qcd(fields, Scope::Main)?,
                marker::QCC => params.read_qcc(fields, Scope::Main)?,
                marker::RGN => params.read_rgn(fields, Scope::Main)?,
                marker::POC => params.changes = params.read_poc(fields)?,
                marker::PPM => packed.push((fields.u8()?, fields.rest)),
                // Informative.
                marker::TLM
                | marker::PLM
                | marker::CRG
                | marker::COM
                | marker::CAP
                | marker::PRF
                | marker::CPF => {}
                other => return Err(unexpected(other, "the main header")),
            }
            at = end;
        }
        if !params.has_default {
            return Err("the main header says nothing about the coding style".to_string());
        }
        let packed_headers = if packed.is_empty() {
            None
        } else {
            if packed.iter().all(|(index, _)| *index != 0) {
                return Err("the first PPM marker segment is missing".to_string());
            }
            Some(split_packed_headers(&join_parts(packed, "PPM")?)?)
        };
        Ok(Self {
            data,
            size,
            params,
            packed_headers,
            first_tile_part: at,
        })
    }

    /// Finds the tile-parts (T.800 A.4.2).
    pub fn tile_parts(&self) -> Result<Vec<TilePart>> {
        let data = self.data;
        let mut parts: Vec<TilePart> = Vec::new();
        let mut next_part = vec![0u16; self.size.tiles() as usize];
        let mut at = self.first_tile_part;
        // The codestream may end without EOC.
        while let Some(code) = u16_at(data, at) {
            if code == marker::EOC {
                break;
            }
            if code != marker::SOT {
                return Err(format!(
                    "{} instead of a tile-part at byte {at}",
                    name(code)
                ));
            }
            let start = at;
            let (mut fields, header_end) = segment(data, code, at + 2)?;
            let tile = u32::from(fields.u16()?);
            let length = fields.u32()?;
            let [part, _parts] = fields.bytes()?;
            fields.finish()?;
            let Some(expected) = next_part.get_mut(tile as usize) else {
                return Err(format!(
                    "a tile-part of tile {tile} (the image has {})",
                    self.size.tiles()
                ));
            };
            if u16::from(part) != *expected {
                return Err(format!(
                    "tile-part {part} of tile {tile} instead of {expected}"
                ));
            }
            *expected += 1;
            let (end, cut) = if length == 0 {
                // To the end of the codestream.
                match find_end(&data[header_end..]) {
                    Some(len) => (header_end + len, false),
                    None => (data.len(), true),
                }
            } else {
                let end = start.saturating_add(length as usize);
                if end < header_end {
                    return Err(format!("a tile-part of {length} bytes"));
                }
                (end.min(data.len()), end > data.len())
            };
            parts.push(TilePart {
                tile,
                index: parts.len(),
                part,
                range: header_end..end,
                cut,
            });
            at = end;
        }
        Ok(parts)
    }

    /// Reads the header of a tile-part into `params`, the parameters of its
    /// tile.
    pub fn tile_part(&self, part: &TilePart, params: &mut Params) -> Result<TilePartContent<'a>> {
        let data = &self.data[..part.range.end];
        let first = part.part == 0;
        let mut at = part.range.start;
        let mut packed = Vec::new();
        loop {
            let Some(code) = u16_at(data, at) else {
                return Err(format!(
                    "the header of a tile-part of tile {} is cut short",
                    part.tile
                ));
            };
            if code == marker::SOD {
                break;
            }
            if matches!(code, 0xFF30..=0xFF3F) {
                at += 2;
                continue;
            }
            let (mut fields, end) = segment(data, code, at + 2)?;
            let fields = &mut fields;
            match code {
                marker::COD if first => params.read_cod(fields, Scope::Tile)?,
                marker::COC if first => params.read_coc(fields, Scope::Tile)?,
                marker::QCD if first => params.read_qcd(fields, Scope::Tile)?,
                marker::QCC if first => params.read_qcc(fields, Scope::Tile)?,
                marker::RGN if first => params.read_rgn(fields, Scope::Tile)?,
                marker::POC => {
                    let volumes = params.read_poc(fields)?;
                    if first {
                        // In place of the main header's.
                        params.changes = volumes;
                    } else {
                        if params.changes.is_empty() {
                            params.changes.push(params.whole());
                        }
                        params.changes.extend(volumes);
                    }
                }
                marker::PPT => packed.push((fields.u8()?, fields.rest)),
                marker::PLT | marker::COM => {}
                other => return Err(unexpected(other, "a tile-part header")),
            }
            at = end;
        }
        let packed_headers = match &self.packed_headers {
            Some(_) if !packed.is_empty() => {
                return Err("packet headers in both PPM and PPT marker segments".to_string());
            }
            Some(parts) => match parts.get(part.index) {
                Some(headers) => Some(headers.clone()),
                None => {
                    return Err(format!(
                        "the packed packet headers (PPM) of tile-part {} are missing",
                        part.index
                    ));
                }
            },
            None if packed.is_empty() => None,
            None => Some(join_parts(packed, "PPT")?),
        };
        Ok(TilePartContent {
            data: &data[at + 2..],
            packed_headers,
        })
    }
}

/// The error for a marker that does not belong in `place`.
fn unexpected(code: u16, place: &str) -> String {
    if code < 0xFF00 {
        format!("no marker where one is expected in {place}")
    } else if name(code).starts_with("0x") {
        format!(
            "marker {} in {place} (not JPEG 2000 Part 1) is not supported",
            name(code)
        )
    } else {
        format!("the marker {} in {place}", name(code))
    }
}

/// The length of the tile-part data at the start of `data` that runs to the
/// end of the codestream, where EOC marks it. (No two bytes of packets look
/// like a marker other than SOP and EPH.)
fn find_end(data: &[u8]) -> Option<usize> {
    let [first, second] = marker::EOC.to_be_bytes();
    data.windows(2).position(|pair| pair == [first, second])
}
