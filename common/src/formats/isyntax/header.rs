//! The XML header of an iSyntax file.
//!
//! An iSyntax file is an XML header, the End of Table marker (`\r\n\x04`),
//! an optional seek table and the codeblocks. The header is a tree of
//! `DataObject`s whose `Attribute`s are DICOM-like elements (`Group`,
//! `Element`, a value type `PMSVR` and the value as text). The root
//! (`DPUfsImport`) holds the scanner's metadata and, in
//! `PIM_DP_SCANNED_IMAGES`, the images: the whole-slide image (`WSI`), the
//! label (`LABELIMAGE`) and the macro (`MACROIMAGE`). Label and macro are
//! base64 JPEGs; the whole-slide image has its dimensions, the templates of
//! its codeblocks and the table of its codeblocks (base64 binary).
//!
//! The elements read follow libisyntax's `isyntax_parse_xml_header()` (see
//! `LICENSE-libisyntax.txt` in this directory); this parser walks the
//! document tree instead of streaming it.

use super::hulsken::Compressor;
use crate::ome_tiff::tiff::PositionalFile;
use crate::{Error, Result};
use roxmltree::Node;
use std::collections::BTreeMap;

/// Largest XML header read (real headers are tens of megabytes at most).
pub(crate) const MAX_HEADER_BYTES: u64 = 256 << 20;

/// Most XML nodes accepted in a header.
const MAX_NODES: u32 = 1 << 20;

/// Deepest nesting of elements in a header (real headers nest about a
/// dozen deep). roxmltree parses elements recursively: a file nested
/// thousands of elements deep would overflow the stack.
const MAX_DEPTH: usize = 128;

/// Most properties published.
const MAX_PROPERTIES: usize = 512;

/// Longest property value published (longer values are binary data).
const MAX_PROPERTY_CHARS: usize = 1024;

/// A DICOM-like tag: (group, element).
type Tag = (u16, u16);

const INTERFACE_VERSION: Tag = (0x301D, 0x1001);
const SCANNED_IMAGES: Tag = (0x301D, 0x1003);
const IMAGE_TYPE: Tag = (0x301D, 0x1004);
const IMAGE_DATA: Tag = (0x301D, 0x1005);
const COLOR_MANAGEMENT: Tag = (0x301D, 0x1013);
const ICC_PROFILE: Tag = (0x0028, 0x2000);
const ACQUISITION_DATETIME: Tag = (0x0008, 0x002A);
const GENERAL_HEADERS: Tag = (0x301D, 0x2000);
const DIMENSIONS: Tag = (0x301D, 0x2003);
const DIMENSION_NAME: Tag = (0x301D, 0x2004);
const DIMENSION_UNIT: Tag = (0x301D, 0x2006);
const DIMENSION_SCALE_FACTOR: Tag = (0x301D, 0x2007);
const BLOCK_HEADER_TEMPLATES: Tag = (0x301D, 0x2009);
const DIMENSION_RANGES: Tag = (0x301D, 0x200A);
const DIMENSION_RANGE: Tag = (0x301D, 0x200B);
const BLOCK_HEADERS: Tag = (0x301D, 0x200D);
const BLOCK_COORDINATE: Tag = (0x301D, 0x200E);
const BLOCK_COMPRESSION_METHOD: Tag = (0x301D, 0x200F);
const BLOCK_HEADER_TABLE: Tag = (0x301D, 0x2014);
const CLUSTER_HEADER_TEMPLATES: Tag = (0x301D, 0x2016);
const CLUSTER_HEADER_TABLE: Tag = (0x301D, 0x201F);
const DIMENSIONS_IN_CLUSTER: Tag = (0x301D, 0x2021);
/// `DIMENSIONS_IN_CLUSTER`'s tag according to Philips' documentation.
const DIMENSIONS_IN_CLUSTER_DOCUMENTED: Tag = (0x301D, 0x1021);

/// Values not published as properties (binary data, or of no interest).
const UNPUBLISHED_VALUES: [Tag; 5] = [
    IMAGE_TYPE,
    IMAGE_DATA,
    ICC_PROFILE,
    BLOCK_HEADER_TABLE,
    CLUSTER_HEADER_TABLE,
];

/// What the header says.
pub(crate) struct Header {
    /// Major version of the data model (`5` for iSyntax 1, `100` or more
    /// for iSyntax 2).
    pub data_model: u32,
    /// The header's simple values (the scanner's and the whole-slide
    /// image's) as `philips.<NAME>`, as OpenSlide names those of Philips
    /// TIFF.
    pub properties: BTreeMap<String, String>,
    /// `DICOM_ACQUISITION_DATETIME`, as written.
    pub scan_date: Option<String>,
    pub wsi: Wsi,
    /// The label, a JPEG.
    pub label: Option<Associated>,
    /// The macro (an overview of the whole slide), a JPEG.
    pub macro_image: Option<Associated>,
    /// Offset of the first byte after the End of Table marker.
    pub data_offset: u64,
}

/// A label or macro image.
pub(crate) struct Associated {
    pub jpeg: Vec<u8>,
    pub icc_profile: Option<Vec<u8>>,
}

/// The whole-slide image's description.
pub(crate) struct Wsi {
    pub compressor: Compressor,
    pub block_width: u32,
    pub block_height: u32,
    /// The image's dimension ranges: first x and y coordinate, and size
    /// including the wavelet padding.
    pub origin_x: i64,
    pub origin_y: i64,
    pub padded_width: u64,
    pub padded_height: u64,
    /// Number of scales (pyramid levels).
    pub scales: u32,
    /// Micrometres per pixel.
    pub mpp_x: Option<f64>,
    pub mpp_y: Option<f64>,
    pub icc_profile: Option<Vec<u8>>,
    /// The decoded `UFS_IMAGE_BLOCK_HEADER_TABLE` (iSyntax 1).
    pub block_table: Option<Vec<u8>>,
    /// The decoded `UFS_IMAGE_CLUSTER_HEADER_TABLE` (iSyntax 2).
    pub cluster_table: Option<Vec<u8>>,
    /// The cluster header templates (iSyntax 2).
    pub cluster_templates: Vec<ClusterTemplate>,
}

/// The codeblocks of a cluster (iSyntax 2): for each, its x, y, colour,
/// scale and wavelet coefficient relative to the cluster.
#[derive(Debug, Clone, Default)]
pub(crate) struct ClusterTemplate {
    pub blocks: Vec<[i64; 5]>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidFormat(message.into())
}

/// Reads the header of `file` (named `name` in messages).
pub(crate) fn read(file: &PositionalFile, name: &str) -> Result<Header> {
    let (mut bytes, data_offset) = read_header_bytes(file, name)?;
    // Some files have zeros between the end of the XML and the marker.
    let end = bytes
        .iter()
        .rposition(|&b| b != 0 && !b.is_ascii_whitespace())
        .map_or(0, |last| last + 1);
    bytes.truncate(end);
    let text = match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => String::from_utf8_lossy(error.as_bytes()).into_owned(),
    };
    parse(&text, data_offset, name)
}

/// The bytes before the End of Table marker (`\x04`), and the offset after
/// it.
fn read_header_bytes(file: &PositionalFile, name: &str) -> Result<(Vec<u8>, u64)> {
    const CHUNK: u64 = 1 << 20;
    let len = file.len();
    let mut bytes = Vec::new();
    let mut offset = 0u64;
    loop {
        if offset >= len {
            return Err(invalid(format!(
                "{name}: the iSyntax header has no end (no End of Table marker)"
            )));
        }
        if offset >= MAX_HEADER_BYTES {
            return Err(invalid(format!(
                "{name}: the iSyntax header is larger than {} MiB",
                MAX_HEADER_BYTES >> 20
            )));
        }
        let chunk = file.read_vec_at(offset, CHUNK.min(len - offset))?;
        if let Some(marker) = chunk.iter().position(|&b| b == 0x04) {
            bytes.extend_from_slice(&chunk[..marker]);
            let data_offset = offset + marker as u64 + 1;
            return Ok((bytes, data_offset));
        }
        bytes.extend_from_slice(&chunk);
        offset += chunk.len() as u64;
    }
}

/// An `Attribute` element.
#[derive(Clone, Copy)]
struct Attribute<'a, 'input> {
    name: &'a str,
    tag: Tag,
    node: Node<'a, 'input>,
}

impl<'a, 'input: 'a> Attribute<'a, 'input> {
    fn text(&self) -> &'a str {
        self.node.text().unwrap_or("").trim()
    }

    /// The `DataObject`s of an array attribute.
    fn objects(self) -> impl Iterator<Item = Node<'a, 'input>> {
        self.node
            .children()
            .filter(|child| child.has_tag_name("Array"))
            .flat_map(|array| array.children())
            .filter(|child| child.has_tag_name("DataObject"))
    }

    fn is_array(&self) -> bool {
        self.node.attribute("PMSVR") == Some("IDataObjectArray")
            || self
                .node
                .children()
                .any(|child| child.has_tag_name("Array"))
    }
}

/// A `0x301D`-style number.
fn hex(value: Option<&str>) -> Option<u16> {
    let value = value?.trim();
    let digits = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
        .unwrap_or(value);
    u16::from_str_radix(digits, 16).ok()
}

/// The attributes of a `DataObject`.
fn attributes<'a, 'input>(object: Node<'a, 'input>) -> impl Iterator<Item = Attribute<'a, 'input>> {
    object
        .children()
        .filter(|child| child.has_tag_name("Attribute"))
        .filter_map(|node| {
            Some(Attribute {
                name: node.attribute("Name").unwrap_or(""),
                tag: (
                    hex(node.attribute("Group"))?,
                    hex(node.attribute("Element"))?,
                ),
                node,
            })
        })
}

fn attribute<'a, 'input>(object: Node<'a, 'input>, tag: Tag) -> Option<Attribute<'a, 'input>> {
    attributes(object).find(|attribute| attribute.tag == tag)
}

/// The first `DataObject` of the array attribute `tag` of `object`.
fn first_object<'a, 'input: 'a>(object: Node<'a, 'input>, tag: Tag) -> Option<Node<'a, 'input>> {
    attribute(object, tag).and_then(|array| array.objects().next())
}

/// A dimension range (`start step end`) and its number of steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Range {
    pub start: i64,
    pub step: i64,
    pub end: i64,
}

impl Range {
    fn parse(text: &str) -> Option<Self> {
        let mut numbers = text.split_whitespace().map(|n| n.parse::<i64>().ok());
        let start = numbers.next()??;
        let step = numbers.next()??;
        let end = numbers.next()??;
        [start, step, end]
            .iter()
            .all(|value| value.unsigned_abs() <= 1 << 40)
            .then_some(Self { start, step, end })
    }

    /// Number of values, as libisyntax counts them.
    pub(crate) fn steps(&self) -> i64 {
        let step = if self.step == 0 { 1 } else { self.step };
        (self.end + self.step - self.start) / step
    }
}

/// The dimension ranges of an object (in the order of its dimensions).
fn ranges(object: Node<'_, '_>) -> Vec<Option<Range>> {
    attribute(object, DIMENSION_RANGES)
        .map(|array| {
            array
                .objects()
                .map(|range| attribute(range, DIMENSION_RANGE).and_then(|a| Range::parse(a.text())))
                .collect()
        })
        .unwrap_or_default()
}

/// Decodes base64, skipping whitespace and other characters outside the
/// alphabet and stopping at padding. A last lone character (some writers
/// add a stray `/`) is ignored.
pub(crate) fn base64(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 3);
    let mut accumulator: u32 = 0;
    let mut count = 0u32;
    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => continue,
        };
        accumulator = (accumulator << 6) | u32::from(value);
        count += 1;
        if count == 4 {
            out.extend_from_slice(&accumulator.to_be_bytes()[1..]);
            accumulator = 0;
            count = 0;
        }
    }
    match count {
        2 => out.push((accumulator >> 4) as u8),
        3 => out.extend_from_slice(&((accumulator >> 2) as u16).to_be_bytes()),
        _ => {}
    }
    out
}

/// Largest ICC profile kept (real ones are some tens of kilobytes).
const MAX_ICC_BYTES: usize = 16 << 20;

/// An ICC profile, if `text` decodes to something that looks like one.
fn icc_profile(text: &str) -> Option<Vec<u8>> {
    let profile = base64(text);
    (profile.len() >= 128 && profile.len() <= MAX_ICC_BYTES && &profile[36..40] == b"acsp")
        .then_some(profile)
}

/// The ICC profile of an image (in its `DP_COLOR_MANAGEMENT`).
fn image_icc_profile(image: Node<'_, '_>) -> Option<Vec<u8>> {
    let management = first_object(image, COLOR_MANAGEMENT)?;
    icc_profile(attribute(management, ICC_PROFILE)?.text())
}

/// Adds the simple values of `object` (not its arrays) to `properties`, as
/// OpenSlide names those of Philips TIFF.
fn publish(object: Node<'_, '_>, properties: &mut BTreeMap<String, String>) {
    for attribute in attributes(object) {
        if properties.len() >= MAX_PROPERTIES {
            return;
        }
        if attribute.name.is_empty()
            || attribute.is_array()
            || UNPUBLISHED_VALUES.contains(&attribute.tag)
            || !attribute
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            continue;
        }
        let value = attribute.text();
        if !value.is_empty() && value.chars().count() <= MAX_PROPERTY_CHARS {
            properties.insert(format!("philips.{}", attribute.name), value.to_string());
        }
    }
}

/// Whether no element of `text` is nested more than [`MAX_DEPTH`] deep
/// (of well-formed XML; malformed XML is refused by the parser).
fn nested_at_most(text: &str) -> bool {
    let bytes = text.as_bytes();
    // Where a search from `from` for `what` ends.
    let find = |from: usize, what: &[u8]| -> Option<usize> {
        bytes
            .get(from..)?
            .windows(what.len())
            .position(|window| window == what)
            .map(|at| from + at + what.len())
    };
    let mut depth = 0usize;
    let mut at = 0;
    while let Some(next) = bytes
        .get(at..)
        .and_then(|rest| rest.iter().position(|&b| b == b'<'))
    {
        at += next;
        let rest = &bytes[at..];
        let skipped = if rest.starts_with(b"<!--") {
            find(at + 4, b"-->")
        } else if rest.starts_with(b"<![CDATA[") {
            find(at + 9, b"]]>")
        } else if rest.starts_with(b"<?") {
            find(at + 2, b"?>")
        } else {
            None
        };
        if let Some(end) = skipped {
            at = end;
            continue;
        }
        if rest.starts_with(b"</") {
            depth = depth.saturating_sub(1);
            at += 2;
            continue;
        }
        if rest.starts_with(b"<!") {
            at += 2;
            continue;
        }
        // A start tag: its `>` lies outside quotes.
        let mut quote = None;
        let mut end = at + 1;
        while let Some(&byte) = bytes.get(end) {
            match quote {
                Some(mark) if byte == mark => quote = None,
                Some(_) => {}
                None if byte == b'"' || byte == b'\'' => quote = Some(byte),
                None if byte == b'>' => break,
                None => {}
            }
            end += 1;
        }
        if end >= bytes.len() {
            return true; // not well-formed: the parser says so
        }
        if bytes[end - 1] != b'/' {
            depth += 1;
            if depth > MAX_DEPTH {
                return false;
            }
        }
        at = end + 1;
    }
    true
}

/// Parses the header text.
pub(crate) fn parse(text: &str, data_offset: u64, name: &str) -> Result<Header> {
    if !nested_at_most(text) {
        return Err(invalid(format!(
            "{name}: the iSyntax header nests elements too deeply"
        )));
    }
    let options = roxmltree::ParsingOptions {
        allow_dtd: false,
        nodes_limit: MAX_NODES,
        ..Default::default()
    };
    let document = roxmltree::Document::parse_with_options(text, options)
        .map_err(|error| invalid(format!("{name}: the iSyntax header is not XML: {error}")))?;
    let root = document.root_element();
    if !root.has_tag_name("DataObject") || root.attribute("ObjectType") != Some("DPUfsImport") {
        return Err(invalid(format!(
            "{name}: the XML header is not an iSyntax header (no DPUfsImport)"
        )));
    }
    let mut properties = BTreeMap::new();
    publish(root, &mut properties);

    let data_model = attribute(root, INTERFACE_VERSION)
        .and_then(|version| version.text().split('.').next()?.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let scan_date = attribute(root, ACQUISITION_DATETIME)
        .map(|date| date.text().to_string())
        .filter(|date| !date.is_empty());

    let mut wsi = None;
    let mut label = None;
    let mut macro_image = None;
    if let Some(images) = attribute(root, SCANNED_IMAGES) {
        for image in images.objects() {
            let kind = attribute(image, IMAGE_TYPE).map(|kind| kind.text());
            match kind {
                Some("WSI") if wsi.is_none() => {
                    publish(image, &mut properties);
                    wsi = Some(parse_wsi(image, name)?);
                }
                Some("LABELIMAGE") if label.is_none() => label = associated(image),
                Some("MACROIMAGE") if macro_image.is_none() => macro_image = associated(image),
                _ => {}
            }
        }
    }
    let wsi = wsi.ok_or_else(|| {
        invalid(format!(
            "{name}: the iSyntax header describes no whole-slide image"
        ))
    })?;
    Ok(Header {
        data_model,
        properties,
        scan_date,
        wsi,
        label,
        macro_image,
        data_offset,
    })
}

/// A label or macro image object's JPEG and ICC profile.
fn associated(image: Node<'_, '_>) -> Option<Associated> {
    let jpeg = base64(attribute(image, IMAGE_DATA)?.text());
    (!jpeg.is_empty()).then(|| Associated {
        jpeg,
        icc_profile: image_icc_profile(image),
    })
}

/// The attributes `tag` anywhere below `node`.
fn descendants<'a, 'input>(
    node: Node<'a, 'input>,
    tag: Tag,
) -> impl Iterator<Item = Attribute<'a, 'input>> {
    node.descendants()
        .filter(|child| child.has_tag_name("Attribute"))
        .filter_map(move |node| {
            let found = (
                hex(node.attribute("Group"))?,
                hex(node.attribute("Element"))?,
            );
            (found == tag).then(|| Attribute {
                name: node.attribute("Name").unwrap_or(""),
                tag,
                node,
            })
        })
}

fn parse_wsi(image: Node<'_, '_>, name: &str) -> Result<Wsi> {
    // The compressor: every codeblock template names the same one.
    let mut methods: Vec<u32> = descendants(image, BLOCK_COMPRESSION_METHOD)
        .filter_map(|method| method.text().parse().ok())
        .collect();
    methods.sort_unstable();
    methods.dedup();
    let compressor = match methods.as_slice() {
        [method] => Compressor::from_method(*method).ok_or_else(|| {
            Error::Unsupported(format!(
                "{name}: iSyntax codeblock compression method {method} (eov decodes 16 and 19)"
            ))
        })?,
        [] => {
            return Err(invalid(format!(
                "{name}: the iSyntax header names no codeblock compression method"
            )));
        }
        several => {
            return Err(Error::Unsupported(format!(
                "{name}: iSyntax codeblocks compressed with several methods ({several:?})"
            )));
        }
    };

    // Codeblock size, from the templates: (x, y, colour, scale,
    // coefficient) ranges; all templates share the block size.
    let mut block_size = None;
    if let Some(templates) = attribute(image, BLOCK_HEADER_TEMPLATES) {
        for template in templates.objects() {
            let ranges = ranges(template);
            let size = match (ranges.first(), ranges.get(1)) {
                (Some(Some(x)), Some(Some(y))) => (x.steps(), y.steps()),
                _ => {
                    return Err(invalid(format!(
                        "{name}: an iSyntax codeblock template has no size"
                    )));
                }
            };
            match block_size {
                None => block_size = Some(size),
                Some(first) if first != size => {
                    return Err(Error::Unsupported(format!(
                        "{name}: iSyntax codeblocks of different sizes ({} × {} and {} × {})",
                        first.0, first.1, size.0, size.1
                    )));
                }
                Some(_) => {}
            }
        }
    }
    let (block_width, block_height) = block_size.ok_or_else(|| {
        invalid(format!(
            "{name}: the iSyntax header has no codeblock templates"
        ))
    })?;
    if !(16..=512).contains(&block_width)
        || !(16..=512).contains(&block_height)
        || block_width % 8 != 0
        || block_height % 8 != 0
    {
        return Err(Error::Unsupported(format!(
            "{name}: iSyntax codeblocks of {block_width} × {block_height} coefficients"
        )));
    }

    // Dimensions: the general header's dimensions (x, y, component, scale,
    // waveletcoef) and their ranges.
    let general = first_object(image, GENERAL_HEADERS).ok_or_else(|| {
        invalid(format!(
            "{name}: the iSyntax header has no UFSImageGeneralHeader"
        ))
    })?;
    let dimensions: Vec<Node<'_, '_>> = attribute(general, DIMENSIONS)
        .map(|array| array.objects().collect())
        .unwrap_or_default();
    let dimension_name = |index: usize| {
        dimensions
            .get(index)
            .and_then(|dimension| attribute(*dimension, DIMENSION_NAME))
            .map(|name| name.text().to_ascii_lowercase())
    };
    let find = |wanted: &str, default: usize| {
        (0..dimensions.len())
            .find(|&index| dimension_name(index).as_deref() == Some(wanted))
            .unwrap_or(default)
    };
    let (x_index, y_index, scale_index) = (find("x", 0), find("y", 1), find("scale", 3));
    let general_ranges = ranges(general);
    let range = |index: usize, what: &str| {
        general_ranges
            .get(index)
            .copied()
            .flatten()
            .ok_or_else(|| invalid(format!("{name}: the iSyntax header gives no {what} range")))
    };
    let (x_range, y_range, scale_range) = (
        range(x_index, "x")?,
        range(y_index, "y")?,
        range(scale_index, "scale")?,
    );
    let padded_width = x_range.steps();
    let padded_height = y_range.steps();
    let scales = scale_range.steps();
    if !(1..=20).contains(&scales) {
        return Err(Error::Unsupported(format!(
            "{name}: an iSyntax image with {scales} scales"
        )));
    }
    if padded_width <= 0 || padded_height <= 0 || padded_width > 1 << 31 || padded_height > 1 << 31
    {
        return Err(invalid(format!(
            "{name}: the iSyntax image is {padded_width} × {padded_height} pixels"
        )));
    }
    let mpp = |index: usize| {
        let dimension = dimensions.get(index)?;
        let unit =
            attribute(*dimension, DIMENSION_UNIT).map(|unit| unit.text().to_ascii_lowercase());
        let factor = match unit.as_deref() {
            None | Some("") | Some("micrometer") | Some("micrometre") | Some("um") | Some("µm") => {
                1.0
            }
            Some("millimeter") | Some("millimetre") | Some("mm") => 1000.0,
            Some("nanometer") | Some("nanometre") | Some("nm") => 0.001,
            Some(_) => return None,
        };
        let value: f64 = attribute(*dimension, DIMENSION_SCALE_FACTOR)?
            .text()
            .parse()
            .ok()?;
        Some(value * factor).filter(|mpp| mpp.is_finite() && *mpp > 0.0)
    };
    let block_table = attribute(image, BLOCK_HEADER_TABLE).map(|table| base64(table.text()));
    let cluster_table = attribute(image, CLUSTER_HEADER_TABLE).map(|table| base64(table.text()));
    let cluster_templates = match attribute(image, CLUSTER_HEADER_TEMPLATES) {
        Some(templates) => templates.objects().map(cluster_template).collect(),
        None => Vec::new(),
    };

    Ok(Wsi {
        compressor,
        block_width: block_width as u32,
        block_height: block_height as u32,
        origin_x: x_range.start,
        origin_y: y_range.start,
        padded_width: padded_width as u64,
        padded_height: padded_height as u64,
        scales: scales as u32,
        mpp_x: mpp(x_index),
        mpp_y: mpp(y_index),
        icc_profile: image_icc_profile(image),
        block_table,
        cluster_table,
        cluster_templates,
    })
}

/// Up to five integers.
fn integers(text: &str) -> Vec<i64> {
    text.split_whitespace()
        .take(5)
        .map_while(|n| n.parse().ok())
        .collect()
}

/// A cluster header template: the base coordinates of the cluster (the
/// starts of its dimension ranges) plus each codeblock's offsets, whose
/// dimensions `UFS_IMAGE_DIMENSIONS_IN_CLUSTER` lists.
fn cluster_template(template: Node<'_, '_>) -> ClusterTemplate {
    let mut base = [0i64; 5];
    for (value, range) in base.iter_mut().zip(ranges(template)) {
        if let Some(range) = range {
            *value = range.start;
        }
    }
    let order = attribute(template, DIMENSIONS_IN_CLUSTER)
        .or_else(|| attribute(template, DIMENSIONS_IN_CLUSTER_DOCUMENTED))
        .map(|order| integers(order.text()))
        .unwrap_or_default();
    let blocks = attribute(template, BLOCK_HEADERS)
        .map(|headers| {
            headers
                .objects()
                .map(|header| {
                    let offsets = attribute(header, BLOCK_COORDINATE)
                        .map(|coordinate| integers(coordinate.text()))
                        .unwrap_or_default();
                    let mut block = base;
                    for (dimension, offset) in order.iter().zip(offsets) {
                        if let Some(value) = usize::try_from(*dimension)
                            .ok()
                            .and_then(|dimension| block.get_mut(dimension))
                        {
                            *value = value.saturating_add(offset);
                        }
                    }
                    block
                })
                .collect()
        })
        .unwrap_or_default();
    ClusterTemplate { blocks }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decodes_leniently() {
        assert_eq!(base64("SGVsbG8="), b"Hello");
        assert_eq!(base64("SGVs\nbG8h"), b"Hello!");
        assert_eq!(base64("SGVsbG8"), b"Hello");
        // A stray character after complete groups is ignored.
        assert_eq!(base64("SGVsbG8h/"), b"Hello!");
        // 13 spaces (an empty barcode).
        assert_eq!(base64("ICAgICAgICAgICAgIA=="), [b' '; 13]);
        assert!(base64("").is_empty());
    }

    #[test]
    fn ranges_count_their_steps() {
        let range = Range::parse("13531 1 52442").unwrap();
        assert_eq!(range.steps(), 38912);
        assert_eq!(Range::parse("0 8 1016").unwrap().steps(), 128);
        assert_eq!(Range::parse("0 0 0").unwrap().steps(), 0);
        assert!(Range::parse("1 2").is_none());
        assert!(Range::parse("a b c").is_none());
    }
}
