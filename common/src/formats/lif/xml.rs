//! The XML description of a LIF file.
//!
//! The root, `LMSDataContainerHeader`, holds a tree of `Element`s (each
//! with `Data`, `Memory` and `Children`). An element whose `Data` holds an
//! `Image` is an image:
//!
//! - `Image/ImageDescription/Channels/ChannelDescription`: one per channel,
//!   with its sample type (`DataType` 0 integer, 1 floating point;
//!   `Resolution` in bits), `ChannelTag` (0 grey, 1 to 3 the red, green and
//!   blue of a colour camera), `LUTName`, and `BytesInc`, the offset of the
//!   channel's first sample in the image's memory block;
//! - `Image/ImageDescription/Dimensions/DimensionDescription`: one per
//!   dimension (`DimID` 1 X, 2 Y, 3 Z, 4 T, 5 emission λ, 9 excitation λ,
//!   10 mosaic tile), with `NumberOfElements`, `Origin`, `Length` and
//!   `Unit`, and `BytesInc`, the distance between neighbouring elements in
//!   bytes;
//! - `Image/Attachment[@Name="TileScanInfo"]/Tile`: the stage position of
//!   each mosaic tile; `Image/Attachment[@Name="HardwareSetting"]`: the
//!   microscope, software and objective; `Image/TimeStampList`: when each
//!   frame was taken;
//! - `Memory`: the `MemoryBlockID` of the block that holds the samples.
//!
//! Nothing here is trusted: values are parsed leniently and checked when
//! an image's layout is built ([`super::layout`]). The parser refuses DTDs
//! and bounds the node count and the depth of the element tree.

use roxmltree::Node;

/// Most XML nodes parsed.
const MAX_XML_NODES: u32 = 4_000_000;
/// Deepest element nesting parsed (LAS X writes about 15 levels). The XML
/// parser recurses for every level, so deeper input must never reach it:
/// it would run out of stack.
const MAX_XML_DEPTH: usize = 256;
/// Deepest element nesting followed (folders of folders of images).
const MAX_ELEMENT_DEPTH: usize = 64;
/// Most mosaic tile positions read per image.
const MAX_TILES: usize = 1 << 20;
/// Most images read from a file; the rest are not looked at.
const MAX_IMAGES: usize = 1 << 17;
/// Most channel descriptions read per image.
const MAX_CHANNEL_DESCRIPTIONS: usize = 4096;
/// Most dimension descriptions read per image.
const MAX_DIMENSIONS: usize = 64;

/// The parts of a LIF description eov uses.
#[derive(Debug, Default)]
pub(super) struct Description {
    /// `LMSDataContainerHeader@Version`: 1 has 32-bit memory block sizes.
    pub version: Option<u32>,
    /// Every image, in the order of the file.
    pub images: Vec<ImageElement>,
    /// Whether the file has more images than were read.
    pub truncated: bool,
}

/// An image element.
#[derive(Debug, Clone, Default)]
pub(super) struct ImageElement {
    /// The element's name.
    pub name: String,
    /// The names of the elements from the top of the tree to this one,
    /// without the top element (the project), joined by `/`.
    pub path: String,
    pub memory_id: Option<String>,
    pub memory_size: Option<u64>,
    pub channels: Vec<Channel>,
    pub dimensions: Vec<Dimension>,
    pub tile_scan: Option<TileScan>,
    /// The first frame's time stamp (a Windows FILETIME: 100 ns since
    /// 1601-01-01 UTC).
    pub first_time_stamp: Option<u64>,
    /// `Image@TextDescription`.
    pub description: Option<String>,
    pub hardware: Hardware,
}

/// A `ChannelDescription`. Numbers that do not parse are `None`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Channel {
    pub data_type: Option<u32>,
    pub channel_tag: Option<u32>,
    pub resolution: Option<u32>,
    pub lut_name: Option<String>,
    pub bytes_inc: Option<u64>,
    pub bit_inc: Option<u64>,
    /// `ChannelProperty` `DyeName`, e.g. `Leica/ALEXA 488`.
    pub dye: Option<String>,
    /// `ChannelProperty` `DetectorName`, e.g. `HyD S 2`.
    pub detector: Option<String>,
}

/// A `DimensionDescription`. Numbers that do not parse are `None`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Dimension {
    pub id: Option<u32>,
    pub elements: Option<u64>,
    pub origin: Option<f64>,
    pub length: Option<f64>,
    pub unit: String,
    pub bytes_inc: Option<u64>,
    pub bit_inc: Option<u64>,
}

/// The `TileScanInfo` attachment of a mosaic.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct TileScan {
    pub flip_x: bool,
    pub flip_y: bool,
    pub swap_xy: bool,
    /// One per tile, in the order of the mosaic dimension.
    pub tiles: Vec<Tile>,
}

/// A mosaic tile: its place in the scan grid and its stage position in
/// metres.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Tile {
    pub field_x: Option<i64>,
    pub field_y: Option<i64>,
    pub pos_x: Option<f64>,
    pub pos_y: Option<f64>,
}

/// What the `HardwareSetting` attachment says about the acquisition.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Hardware {
    pub system: Option<String>,
    pub software: Option<String>,
    pub microscope: Option<String>,
    pub objective: Option<String>,
    pub magnification: Option<f64>,
    pub numerical_aperture: Option<f64>,
    pub immersion: Option<String>,
}

fn attr<'a>(node: Node<'a, '_>, name: &str) -> Option<&'a str> {
    node.attribute(name)
}

/// A trimmed, non-empty attribute.
fn text_attr(node: Node<'_, '_>, name: &str) -> Option<String> {
    attr(node, name)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

fn number<T: std::str::FromStr>(node: Node<'_, '_>, name: &str) -> Option<T> {
    attr(node, name)?.trim().parse().ok()
}

/// A finite floating-point attribute.
fn float(node: Node<'_, '_>, name: &str) -> Option<f64> {
    number::<f64>(node, name).filter(|value| value.is_finite())
}

fn flag(node: Node<'_, '_>, name: &str) -> bool {
    matches!(
        attr(node, name).map(str::trim),
        Some("1") | Some("true") | Some("True")
    )
}

fn children<'a, 'input: 'a>(
    node: Node<'a, 'input>,
    name: &'static str,
) -> impl Iterator<Item = Node<'a, 'input>> + 'a {
    node.children()
        .filter(move |child| child.is_element() && child.tag_name().name() == name)
}

fn child<'a, 'input: 'a>(node: Node<'a, 'input>, name: &'static str) -> Option<Node<'a, 'input>> {
    children(node, name).next()
}

/// The trimmed, non-empty text of `node`'s child `name`.
fn child_text(node: Node<'_, '_>, name: &'static str) -> Option<String> {
    child(node, name)
        .and_then(|c| c.text())
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

fn parse_channel(node: Node<'_, '_>) -> Channel {
    let mut channel = Channel {
        data_type: number(node, "DataType"),
        channel_tag: number(node, "ChannelTag"),
        resolution: number(node, "Resolution"),
        lut_name: text_attr(node, "LUTName"),
        bytes_inc: number(node, "BytesInc"),
        bit_inc: number(node, "BitInc"),
        dye: None,
        detector: None,
    };
    for property in children(node, "ChannelProperty") {
        let Some(key) = child_text(property, "Key") else {
            continue;
        };
        let value = child_text(property, "Value");
        match key.as_str() {
            "DyeName" => channel.dye = value,
            "DetectorName" => channel.detector = value,
            _ => {}
        }
    }
    channel
}

fn parse_dimension(node: Node<'_, '_>) -> Dimension {
    Dimension {
        id: number(node, "DimID"),
        elements: number(node, "NumberOfElements"),
        origin: float(node, "Origin"),
        length: float(node, "Length"),
        unit: attr(node, "Unit").unwrap_or_default().trim().to_string(),
        bytes_inc: number(node, "BytesInc"),
        bit_inc: number(node, "BitInc"),
    }
}

fn parse_tile_scan(node: Node<'_, '_>) -> TileScan {
    TileScan {
        flip_x: flag(node, "FlipX"),
        flip_y: flag(node, "FlipY"),
        swap_xy: flag(node, "SwapXY"),
        tiles: children(node, "Tile")
            .take(MAX_TILES)
            .map(|tile| Tile {
                field_x: number(tile, "FieldX"),
                field_y: number(tile, "FieldY"),
                pos_x: float(tile, "PosX"),
                pos_y: float(tile, "PosY"),
            })
            .collect(),
    }
}

fn parse_hardware(node: Node<'_, '_>) -> Hardware {
    let mut hardware = Hardware {
        system: text_attr(node, "SystemTypeName"),
        software: text_attr(node, "Software"),
        ..Hardware::default()
    };
    // The first confocal or camera setting that names an objective.
    let setting = node.descendants().find(|n| {
        n.is_element()
            && matches!(
                n.tag_name().name(),
                "ATLConfocalSettingDefinition" | "ATLCameraSettingDefinition"
            )
            && (n.attribute("ObjectiveName").is_some() || n.attribute("Magnification").is_some())
    });
    if let Some(setting) = setting {
        hardware.microscope = text_attr(setting, "MicroscopeModel");
        hardware.objective = text_attr(setting, "ObjectiveName")
            .map(|name| name.split_whitespace().collect::<Vec<_>>().join(" "));
        hardware.magnification = float(setting, "Magnification").filter(|m| *m > 0.0);
        hardware.numerical_aperture = float(setting, "NumericalAperture").filter(|na| *na > 0.0);
        hardware.immersion = text_attr(setting, "Immersion");
    }
    hardware
}

/// The first time stamp of an image: `TimeStampList` holds FILETIMEs in
/// hexadecimal, separated by spaces; older files have `TimeStamps` with
/// `TimeStamp` elements of two 32-bit halves.
fn first_time_stamp(image: Node<'_, '_>) -> Option<u64> {
    if let Some(list) = child(image, "TimeStampList")
        && let Some(text) = list.text()
        && let Some(first) = text.split_whitespace().next()
        && let Ok(value) = u64::from_str_radix(first, 16)
    {
        return Some(value);
    }
    let stamp = child(image, "TimeStamps").and_then(|stamps| child(stamps, "TimeStamp"))?;
    let high: u64 = number(stamp, "HighInteger")?;
    let low: u64 = number(stamp, "LowInteger")?;
    (high <= u64::from(u32::MAX) && low <= u64::from(u32::MAX)).then_some((high << 32) | low)
}

fn parse_image(
    element: Node<'_, '_>,
    image: Node<'_, '_>,
    name: &str,
    path: String,
) -> ImageElement {
    let description = child(image, "ImageDescription");
    let channels = description
        .and_then(|d| child(d, "Channels"))
        .map(|c| {
            children(c, "ChannelDescription")
                .take(MAX_CHANNEL_DESCRIPTIONS)
                .map(parse_channel)
                .collect()
        })
        .unwrap_or_default();
    let dimensions = description
        .and_then(|d| child(d, "Dimensions"))
        .map(|d| {
            children(d, "DimensionDescription")
                .take(MAX_DIMENSIONS)
                .map(parse_dimension)
                .collect()
        })
        .unwrap_or_default();
    let attachment =
        |wanted: &str| children(image, "Attachment").find(|a| a.attribute("Name") == Some(wanted));
    let memory = child(element, "Memory");
    ImageElement {
        name: name.to_string(),
        path,
        memory_id: memory.and_then(|m| text_attr(m, "MemoryBlockID")),
        memory_size: memory.and_then(|m| number(m, "Size")),
        channels,
        dimensions,
        tile_scan: attachment("TileScanInfo").map(parse_tile_scan),
        first_time_stamp: first_time_stamp(image),
        description: text_attr(image, "TextDescription"),
        hardware: attachment("HardwareSetting")
            .map(parse_hardware)
            .unwrap_or_default(),
    }
}

/// The deepest element nesting of `text`, as XML counts it: comments, CDATA
/// sections, processing instructions and declarations are skipped, `>` in
/// quoted attribute values does not end a tag, and `<…/>` nests nothing.
fn nesting_depth(text: &str) -> usize {
    let bytes = text.as_bytes();
    let find = |from: usize, needle: &[u8]| -> usize {
        let from = from.min(bytes.len());
        bytes[from..]
            .windows(needle.len())
            .position(|window| window == needle)
            .map_or(bytes.len(), |at| from + at)
    };
    let (mut depth, mut deepest) = (0usize, 0usize);
    let mut at = 0;
    while at < bytes.len() {
        let Some(open) = bytes[at..].iter().position(|&b| b == b'<') else {
            break;
        };
        let open = at + open;
        let rest = &bytes[open + 1..];
        at = if rest.starts_with(b"!--") {
            find(open + 4, b"-->").saturating_add(3)
        } else if rest.starts_with(b"![CDATA[") {
            find(open + 9, b"]]>").saturating_add(3)
        } else if rest.starts_with(b"?") {
            find(open + 2, b"?>").saturating_add(2)
        } else if rest.starts_with(b"!") {
            find(open + 2, b">").saturating_add(1)
        } else if rest.starts_with(b"/") {
            depth = depth.saturating_sub(1);
            find(open + 2, b">").saturating_add(1)
        } else {
            // A start tag: up to its `>` outside quotes.
            let mut quote = None;
            let mut end = bytes.len();
            for (i, &byte) in bytes.iter().enumerate().skip(open + 1) {
                match quote {
                    Some(q) if byte == q => quote = None,
                    Some(_) => {}
                    None if byte == b'"' || byte == b'\'' => quote = Some(byte),
                    None if byte == b'>' => {
                        end = i;
                        break;
                    }
                    None => {}
                }
            }
            if end < bytes.len() && bytes[end - 1] != b'/' {
                depth += 1;
                deepest = deepest.max(depth);
            }
            end.saturating_add(1)
        };
    }
    deepest
}

/// The elements of a folder not looked at yet.
struct Frame<'a, 'input> {
    elements: Box<dyn Iterator<Item = Node<'a, 'input>> + 'a>,
    /// The folder's path (empty for the project), or `None` for the root
    /// of the description.
    path: Option<String>,
}

/// Parses a LIF description.
pub(super) fn parse(text: &str) -> Result<Description, String> {
    // A byte order mark or padding around the XML is no part of it.
    let text = text
        .trim_start_matches('\u{feff}')
        .trim_matches(|c: char| c == '\0' || c.is_whitespace());
    let depth = nesting_depth(text);
    if depth > MAX_XML_DEPTH {
        return Err(format!(
            "its XML description nests elements {depth} levels deep (at most {MAX_XML_DEPTH} are read)"
        ));
    }
    let options = roxmltree::ParsingOptions {
        allow_dtd: false,
        nodes_limit: MAX_XML_NODES,
        ..Default::default()
    };
    let document = roxmltree::Document::parse_with_options(text, options)
        .map_err(|error| format!("its XML description cannot be read: {error}"))?;
    let root = document.root_element();
    if root.tag_name().name() != "LMSDataContainerHeader" {
        return Err(format!(
            "its XML description has the root <{}>, not <LMSDataContainerHeader>",
            root.tag_name().name()
        ));
    }
    let mut description = Description {
        version: number(root, "Version"),
        images: Vec::new(),
        truncated: false,
    };
    // Depth-first in the order of the file, without recursion: one frame
    // per folder, with the elements left to look at and the folder's path.
    let mut frames = vec![Frame {
        elements: Box::new(children(root, "Element")),
        path: None,
    }];
    while let Some(frame) = frames.last_mut() {
        let Some(element) = frame.elements.next() else {
            frames.pop();
            continue;
        };
        let name = attr(element, "Name").unwrap_or_default();
        // The top element is the project (the file); below it, paths name
        // the folders.
        let path = match &frame.path {
            None => String::new(),
            Some(parent) if parent.is_empty() => name.to_string(),
            Some(parent) => format!("{parent}/{name}"),
        };
        let depth = frames.len();
        if let Some(image) = child(element, "Data").and_then(|data| child(data, "Image")) {
            if description.images.len() >= MAX_IMAGES {
                description.truncated = true;
                break;
            }
            let shown_path = if path.is_empty() {
                name.to_string()
            } else {
                path.clone()
            };
            description
                .images
                .push(parse_image(element, image, name, shown_path));
        }
        if depth < MAX_ELEMENT_DEPTH
            && let Some(kids) = child(element, "Children")
        {
            frames.push(Frame {
                elements: Box::new(children(kids, "Element")),
                path: Some(path),
            });
        }
    }
    Ok(description)
}
