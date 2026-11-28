//! Synthetic iSyntax data for tests: an encoder for codeblocks (the
//! inverse of [`super::hulsken`]) and a builder of small iSyntax files.

use super::hulsken::Compressor;

/// A bitstream written least significant bit first.
#[derive(Default)]
pub(crate) struct BitWriter {
    bits: Vec<bool>,
}

impl BitWriter {
    pub(crate) fn put(&mut self, value: u64, count: u32) {
        for bit in 0..count {
            self.bits.push((value >> bit) & 1 == 1);
        }
    }

    pub(crate) fn bytes(&self) -> Vec<u8> {
        self.bits
            .chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0u8, |byte, (bit, &set)| byte | (u8::from(set) << bit))
            })
            .collect()
    }
}

/// A Huffman tree.
pub(crate) enum Tree {
    Leaf(u8),
    Node(Box<Tree>, Box<Tree>),
}

impl Tree {
    /// A tree whose first symbols have ever longer codes: symbol 0 gets one
    /// bit, symbol `n - 2` and `n - 1` the longest.
    pub(crate) fn chain(symbols: &[u8]) -> Self {
        match symbols {
            [only] => Tree::Leaf(*only),
            [first, rest @ ..] => {
                Tree::Node(Box::new(Tree::Leaf(*first)), Box::new(Tree::chain(rest)))
            }
            [] => Tree::Leaf(0),
        }
    }

    /// A Huffman tree for the frequencies `counts` (at least one symbol).
    pub(crate) fn huffman(counts: &[(u8, u64)]) -> Self {
        let mut nodes: Vec<(u64, u64, Tree)> = counts
            .iter()
            .enumerate()
            .map(|(order, &(symbol, count))| (count, order as u64, Tree::Leaf(symbol)))
            .collect();
        let mut order = nodes.len() as u64;
        while nodes.len() > 1 {
            nodes.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
            let a = nodes.pop().unwrap();
            let b = nodes.pop().unwrap();
            nodes.push((a.0 + b.0, order, Tree::Node(Box::new(a.2), Box::new(b.2))));
            order += 1;
        }
        nodes.pop().map_or(Tree::Leaf(0), |node| node.2)
    }

    fn codes(&self, code: u64, length: u32, out: &mut [Option<(u64, u32)>; 256]) {
        match self {
            Tree::Leaf(symbol) => out[usize::from(*symbol)] = Some((code, length)),
            Tree::Node(left, right) => {
                left.codes(code, length + 1, out);
                right.codes(code | 1 << length, length + 1, out);
            }
        }
    }

    fn write(&self, bits: &mut BitWriter) {
        match self {
            Tree::Leaf(symbol) => {
                bits.put(1, 1);
                bits.put(u64::from(*symbol), 8);
            }
            Tree::Node(left, right) => {
                bits.put(0, 1);
                left.write(bits);
                right.write(bits);
            }
        }
    }
}

/// The message of a codeblock: the bytes and, per band, its plane mask.
fn message(
    coefficients: &[i16],
    bw: usize,
    bh: usize,
    bands: usize,
    compressor: Compressor,
) -> (Vec<u8>, Vec<u16>) {
    let area = bw * bh;
    let squares_per_row = bw / 4;
    // Values in 4 × 4 square order, sign-magnitude.
    let mut squares = vec![0u16; bands * area];
    for band in 0..bands {
        for (index, value) in squares[band * area..(band + 1) * area]
            .iter_mut()
            .enumerate()
        {
            let square = index / 16;
            let within = index % 16;
            let (row, column) = (within / 4, within % 4);
            let x = (square % squares_per_row) * 4 + column;
            let y = (square / squares_per_row) * 4 + row;
            let coefficient = coefficients[band * area + y * bw + x];
            assert!(coefficient > i16::MIN);
            *value = if coefficient < 0 {
                0x8000 | (-coefficient) as u16
            } else {
                coefficient as u16
            };
        }
    }
    let shift = |bit: u32| match compressor {
        Compressor::V1 if bit == 0 => 15,
        Compressor::V1 => bit - 1,
        Compressor::V2 => 15 - bit,
    };
    let plane = |band: usize, bit: u32| -> Vec<u8> {
        let values = &squares[band * area..(band + 1) * area];
        values
            .chunks(8)
            .map(|eight| {
                eight.iter().enumerate().fold(0u8, |byte, (lane, value)| {
                    byte | ((((value >> shift(bit)) & 1) as u8) << lane)
                })
            })
            .collect()
    };
    let masks: Vec<u16> = (0..bands)
        .map(|band| {
            (0..16)
                .filter(|&bit| plane(band, bit).iter().any(|&byte| byte != 0))
                .fold(0u16, |mask, bit| mask | 1 << bit)
        })
        .collect();
    let mut bytes = Vec::new();
    match compressor {
        Compressor::V1 => {
            for (band, mask) in masks.iter().enumerate() {
                for bit in 0..16 {
                    if mask & 1 << bit != 0 {
                        bytes.extend(plane(band, bit));
                    }
                }
            }
            let full = masks.iter().all(|&mask| mask == 0xFFFF);
            if !full {
                for mask in &masks {
                    bytes.extend_from_slice(&mask.to_le_bytes());
                }
            }
        }
        Compressor::V2 => {
            for bit in 0..16 {
                for (band, mask) in masks.iter().enumerate() {
                    if mask & 1 << bit != 0 {
                        bytes.extend(plane(band, bit));
                    }
                }
            }
        }
    }
    (bytes, masks)
}

/// Builds a tree for the symbols a message uses (the zero-run symbol
/// included if it is used).
pub(crate) type TreeBuilder<'a> = &'a dyn Fn(&[u8]) -> Tree;

/// Encodes a codeblock, or `None` if the message uses every byte value (a
/// zero-run symbol is needed that does not). `tree` (default: Huffman for
/// the message) must give every symbol a code.
pub(crate) fn encode_block(
    coefficients: &[i16],
    bw: usize,
    bh: usize,
    bands: usize,
    compressor: Compressor,
    zero_counter_bits: u32,
    tree: Option<TreeBuilder<'_>>,
) -> Option<Vec<u8>> {
    let (message, masks) = message(coefficients, bw, bh, bands, compressor);
    let mut used = [false; 256];
    for &byte in &message {
        used[usize::from(byte)] = true;
    }
    let zero_run = (0..=255u8).rev().find(|&byte| !used[usize::from(byte)])?;
    let counter_base = 1u64 << zero_counter_bits;

    enum Token {
        Literal(u8),
        /// The digits of a run's count, most significant first.
        Run(Vec<u64>),
    }
    let mut tokens = Vec::new();
    let mut at = 0;
    while at < message.len() {
        if message[at] == 0 {
            let run = message[at..].iter().take_while(|&&byte| byte == 0).count();
            at += run;
            if run < 2 {
                tokens.push(Token::Literal(0));
                continue;
            }
            let mut value = match compressor {
                Compressor::V1 => run as u64,
                Compressor::V2 => run as u64 - 1,
            };
            let mut digits = Vec::new();
            while value > 0 {
                digits.push(value % counter_base);
                value /= counter_base;
            }
            digits.reverse();
            tokens.push(Token::Run(digits));
        } else {
            tokens.push(Token::Literal(message[at]));
            at += 1;
        }
    }

    let mut counts = [0u64; 256];
    for token in &tokens {
        match token {
            Token::Literal(byte) => counts[usize::from(*byte)] += 1,
            Token::Run(digits) => counts[usize::from(zero_run)] += digits.len() as u64,
        }
    }
    let frequencies: Vec<(u8, u64)> = (0..=255u8)
        .filter(|&byte| counts[usize::from(byte)] > 0)
        .map(|byte| (byte, counts[usize::from(byte)]))
        .collect();
    if message.is_empty() {
        // Nothing to decode: libisyntax treats short blocks as zeros.
        return Some(Vec::new());
    }
    let tree = match tree {
        Some(build) => {
            let symbols: Vec<u8> = frequencies.iter().map(|(symbol, _)| *symbol).collect();
            build(&symbols)
        }
        None => Tree::huffman(&frequencies),
    };
    let mut codes = [None; 256];
    tree.codes(0, 0, &mut codes);
    let mut bits = BitWriter::default();
    match compressor {
        Compressor::V1 => {
            bits.put(message.len() as u64, 32);
        }
        Compressor::V2 => {
            for mask in &masks {
                bits.put(u64::from(*mask), 16);
            }
        }
    }
    bits.put(u64::from(zero_run), 8);
    bits.put(u64::from(zero_counter_bits), 8);
    if compressor == Compressor::V2 {
        let present = masks.iter().fold(0u16, |all, mask| all | mask).count_ones();
        let width = message.len().ilog2() + 5;
        for _ in 1..present {
            bits.put(0, width);
        }
    }
    tree.write(&mut bits);
    let put_code = |bits: &mut BitWriter, symbol: u8| {
        let (code, length) = codes[usize::from(symbol)].expect("symbol in the tree");
        // A tree of one leaf: each symbol takes one bit.
        bits.put(code, length.max(1));
    };
    for token in &tokens {
        match token {
            Token::Literal(byte) => put_code(&mut bits, *byte),
            Token::Run(digits) => {
                for digit in digits {
                    put_code(&mut bits, zero_run);
                    bits.put(*digit, zero_counter_bits);
                }
            }
        }
    }
    // Pad as Philips' files do: some spare bytes.
    let mut bytes = bits.bytes();
    bytes.extend_from_slice(&[0; 8]);
    Some(bytes)
}

/// Base64 with line breaks.
pub(crate) fn base64(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for (index, chunk) in data.chunks(3).enumerate() {
        if index > 0 && index % 16 == 0 {
            out.push('\n');
        }
        let value = chunk
            .iter()
            .fold(0u32, |acc, byte| acc << 8 | u32::from(*byte))
            << (8 * (3 - chunk.len()));
        for digit in 0..4 {
            if digit <= chunk.len() {
                out.push(ALPHABET[(value >> (18 - 6 * digit)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// A codeblock for a test file: coordinates relative to the image origin,
/// colour, scale, whether LL, and its encoded bytes.
#[derive(Clone)]
pub(crate) struct TestBlock {
    pub scale: u32,
    /// Tile position at that scale.
    pub x: u32,
    pub y: u32,
    pub colour: u32,
    pub low: bool,
    pub data: Vec<u8>,
}

impl TestBlock {
    /// Coordinates of the block's first coefficient in the padded image.
    pub(crate) fn first_pixel(&self, block_size: u32) -> (i64, i64) {
        let s = self.scale;
        let first = (3i64 << s) - 2 + if self.low { 1 << s } else { 0 };
        let span = i64::from(2 * block_size) << s;
        (
            first + i64::from(self.x) * span,
            first + i64::from(self.y) * span,
        )
    }
}

/// How a test file stores its codeblock table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Table {
    /// 48-byte entries with a seek table after the header (iSyntax 1).
    Seek,
    /// 80-byte entries (iSyntax 1).
    Full,
    /// Clusters with templates (iSyntax 2).
    Clusters,
}

/// Parameters of a synthetic iSyntax file.
pub(crate) struct TestFile {
    pub width: u64,
    pub height: u64,
    pub scales: u32,
    pub block_size: u32,
    pub table: Table,
    pub compressor: Compressor,
    pub blocks: Vec<TestBlock>,
    /// Labels: (type, JPEG).
    pub images: Vec<(&'static str, Vec<u8>)>,
}

/// First pixel (x, y) of each image dimension (arbitrary).
const ORIGIN: (i64, i64) = (1000, 2000);

impl TestFile {
    pub(crate) fn padding(&self) -> u64 {
        (3 << self.scales) - 3
    }

    fn padded(&self) -> (u64, u64) {
        (
            self.width + 2 * self.padding(),
            self.height + 2 * self.padding(),
        )
    }

    /// Tiles of scale 0 across and down.
    fn grid(&self) -> (u64, u64) {
        let (width, height) = self.padded();
        let top = u64::from(self.block_size) << self.scales;
        (
            width.div_ceil(top) << (self.scales - 1),
            height.div_ceil(top) << (self.scales - 1),
        )
    }

    /// The bytes of the file.
    pub(crate) fn build(&self) -> Vec<u8> {
        let (padded_width, padded_height) = self.padded();
        // Codeblock data follows the header (and the seek table).
        let mut data = Vec::new();
        let mut extents = Vec::new();
        for block in &self.blocks {
            extents.push((data.len() as u64, block.data.len() as u64));
            data.extend_from_slice(&block.data);
        }
        let coordinates: Vec<(i64, i64)> = self
            .blocks
            .iter()
            .map(|block| {
                let (x, y) = block.first_pixel(self.block_size);
                (ORIGIN.0 + x, ORIGIN.1 + y)
            })
            .collect();

        // The table in the header; offsets are relative to the codeblock
        // data until the header's length is known, so the header is built
        // with placeholder offsets first.
        let (grid_width, grid_height) = self.grid();
        let tile_counts: Vec<u64> = (0..self.scales)
            .map(|s| (grid_width >> s) * (grid_height >> s))
            .collect();
        let per_colour: u64 =
            tile_counts.iter().sum::<u64>() + tile_counts[self.scales as usize - 1];
        let block_id = |block: &TestBlock| -> u64 {
            let before: u64 = tile_counts[..if block.low {
                block.scale as usize + 1
            } else {
                block.scale as usize
            }]
                .iter()
                .sum();
            before
                + u64::from(block.y) * (grid_width >> block.scale)
                + u64::from(block.x)
                + u64::from(block.colour) * per_colour
        };
        let max_id = self.blocks.iter().map(block_id).max().unwrap_or(0);

        let make_header = |data_offset: u64| -> Vec<u8> {
            let table = match self.table {
                Table::Seek => {
                    let mut table = Vec::new();
                    for (block, (x, y)) in self.blocks.iter().zip(&coordinates) {
                        table.extend_from_slice(&0xFFFEu16.to_le_bytes());
                        table.extend_from_slice(&0xE000u16.to_le_bytes());
                        table.extend_from_slice(&40u32.to_le_bytes());
                        table.extend_from_slice(&0x301Du16.to_le_bytes());
                        table.extend_from_slice(&0x200Eu16.to_le_bytes());
                        table.extend_from_slice(&20u32.to_le_bytes());
                        for value in [
                            *x as u32,
                            *y as u32,
                            block.colour,
                            block.scale,
                            u32::from(!block.low),
                        ] {
                            table.extend_from_slice(&value.to_le_bytes());
                        }
                        table.extend_from_slice(&0x301Du16.to_le_bytes());
                        table.extend_from_slice(&0x2012u16.to_le_bytes());
                        table.extend_from_slice(&4u32.to_le_bytes());
                        table.extend_from_slice(&0u32.to_le_bytes());
                    }
                    Some(table)
                }
                Table::Full => {
                    let mut table = Vec::new();
                    for ((block, (x, y)), (offset, size)) in
                        self.blocks.iter().zip(&coordinates).zip(&extents)
                    {
                        table.extend_from_slice(&0xFFFEu16.to_le_bytes());
                        table.extend_from_slice(&0xE000u16.to_le_bytes());
                        table.extend_from_slice(&72u32.to_le_bytes());
                        table.extend_from_slice(&0x301Du16.to_le_bytes());
                        table.extend_from_slice(&0x200Eu16.to_le_bytes());
                        table.extend_from_slice(&20u32.to_le_bytes());
                        for value in [
                            *x as u32,
                            *y as u32,
                            block.colour,
                            block.scale,
                            u32::from(!block.low),
                        ] {
                            table.extend_from_slice(&value.to_le_bytes());
                        }
                        table.extend_from_slice(&0x301Du16.to_le_bytes());
                        table.extend_from_slice(&0x2010u16.to_le_bytes());
                        table.extend_from_slice(&8u32.to_le_bytes());
                        table.extend_from_slice(&(data_offset + offset).to_le_bytes());
                        table.extend_from_slice(&0x301Du16.to_le_bytes());
                        table.extend_from_slice(&0x2011u16.to_le_bytes());
                        table.extend_from_slice(&8u32.to_le_bytes());
                        table.extend_from_slice(&size.to_le_bytes());
                        table.extend_from_slice(&0x301Du16.to_le_bytes());
                        table.extend_from_slice(&0x2012u16.to_le_bytes());
                        table.extend_from_slice(&4u32.to_le_bytes());
                        table.extend_from_slice(&0u32.to_le_bytes());
                    }
                    Some(table)
                }
                Table::Clusters => None,
            };
            let cluster_table = matches!(self.table, Table::Clusters).then(|| {
                // One cluster with every block, against one template.
                let mut table = Vec::new();
                let mut item = Vec::new();
                let mut element = |value: &[u8]| {
                    item.extend_from_slice(&0x301Du16.to_le_bytes());
                    item.extend_from_slice(&0x2010u16.to_le_bytes());
                    item.extend_from_slice(&(value.len() as u32).to_le_bytes());
                    item.extend_from_slice(value);
                };
                // The cluster's coordinates: (x, y) of its top-left.
                let mut coords = Vec::new();
                coords.extend_from_slice(&((ORIGIN.0) as u32).to_le_bytes());
                coords.extend_from_slice(&((ORIGIN.1) as u32).to_le_bytes());
                element(&coords);
                element(&0u32.to_le_bytes()); // template 0
                element(&data_offset.to_le_bytes());
                element(&(data.len() as u64).to_le_bytes());
                let mut offsets = Vec::new();
                let mut sizes = Vec::new();
                for (offset, size) in &extents {
                    offsets.extend_from_slice(&(*offset as u32).to_le_bytes());
                    sizes.extend_from_slice(&(*size as u32).to_le_bytes());
                }
                element(&offsets);
                element(&sizes);
                table.extend_from_slice(&0xFFFEu16.to_le_bytes());
                table.extend_from_slice(&0xE000u16.to_le_bytes());
                table.extend_from_slice(&(item.len() as u32).to_le_bytes());
                table.extend_from_slice(&item);
                table
            });
            let header_size = |bytes: &[u8]| -> String {
                let mut out = (bytes.len() as u32).to_le_bytes().to_vec();
                out.extend_from_slice(bytes);
                base64(&out)
            };
            let mut xml = String::new();
            xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
            xml.push_str("<DataObject ObjectType=\"DPUfsImport\">\n");
            let attribute = |name: &str,
                             group: u16,
                             element: u16,
                             vr: &str,
                             value: &str|
             -> String {
                format!(
                    "<Attribute Name=\"{name}\" Group=\"0x{group:04X}\" Element=\"0x{element:04X}\" PMSVR=\"{vr}\">{value}</Attribute>\n"
                )
            };
            let version = if self.table == Table::Clusters {
                "100.5"
            } else {
                "5.0"
            };
            xml.push_str(&attribute(
                "PIM_DP_UFS_INTERFACE_VERSION",
                0x301D,
                0x1001,
                "IString",
                version,
            ));
            xml.push_str(&attribute(
                "DICOM_MANUFACTURER",
                0x0008,
                0x0070,
                "IString",
                "PHILIPS",
            ));
            xml.push_str(&attribute(
                "DICOM_MANUFACTURERS_MODEL_NAME",
                0x0008,
                0x1090,
                "IString",
                "UFS Scanner",
            ));
            xml.push_str(&attribute(
                "DICOM_ACQUISITION_DATETIME",
                0x0008,
                0x002A,
                "IString",
                "20210609111602.000000",
            ));
            xml.push_str("<Attribute Name=\"PIM_DP_SCANNED_IMAGES\" Group=\"0x301D\" Element=\"0x1003\" PMSVR=\"IDataObjectArray\">\n<Array>\n");
            xml.push_str("<DataObject ObjectType=\"DPScannedImage\">\n");
            xml.push_str(&attribute(
                "PIM_DP_IMAGE_TYPE",
                0x301D,
                0x1004,
                "IString",
                "WSI",
            ));
            xml.push_str(&attribute(
                "DICOM_DERIVATION_DESCRIPTION",
                0x0008,
                0x2111,
                "IString",
                "PHILIPS UFS V1 | Quality=2 | DWT=1",
            ));
            if let Some(table) = &table {
                xml.push_str(&attribute(
                    "UFS_IMAGE_BLOCK_HEADER_TABLE",
                    0x301D,
                    0x2014,
                    "IString",
                    &header_size(table),
                ));
            }
            // Templates.
            xml.push_str("<Attribute Name=\"UFS_IMAGE_BLOCK_HEADER_TEMPLATES\" Group=\"0x301D\" Element=\"0x2009\" PMSVR=\"IDataObjectArray\">\n<Array>\n");
            let range = |values: &str| {
                format!(
                    "<DataObject ObjectType=\"UFSImageDimensionRange\"><Attribute Name=\"UFS_IMAGE_DIMENSION_RANGE\" Group=\"0x301D\" Element=\"0x200B\" PMSVR=\"IInt32Array\">{values}</Attribute></DataObject>\n"
                )
            };
            let block_range = format!("0 2 {}", 2 * (self.block_size - 1));
            xml.push_str("<DataObject ObjectType=\"UFSImageBlockHeaderTemplate\">\n");
            xml.push_str(&attribute(
                "UFS_IMAGE_BLOCK_COMPRESSION_METHOD",
                0x301D,
                0x200F,
                "IString",
                match self.compressor {
                    Compressor::V1 => "16",
                    Compressor::V2 => "19",
                },
            ));
            xml.push_str("<Attribute Name=\"UFS_IMAGE_DIMENSION_RANGES\" Group=\"0x301D\" Element=\"0x200A\" PMSVR=\"IDataObjectArray\">\n<Array>\n");
            for values in [&block_range, &block_range] {
                xml.push_str(&range(values));
            }
            for values in ["0 0 0", "0 0 0", "1 1 3"] {
                xml.push_str(&range(values));
            }
            xml.push_str("</Array>\n</Attribute>\n</DataObject>\n");
            xml.push_str("</Array>\n</Attribute>\n");
            // Cluster templates (iSyntax 2).
            if self.table == Table::Clusters {
                xml.push_str("<Attribute Name=\"UFS_IMAGE_CLUSTER_HEADER_TEMPLATES\" Group=\"0x301D\" Element=\"0x2016\" PMSVR=\"IDataObjectArray\">\n<Array>\n<DataObject ObjectType=\"UFSImageClusterHeaderTemplate\">\n");
                xml.push_str("<Attribute Name=\"UFS_IMAGE_DIMENSION_RANGES\" Group=\"0x301D\" Element=\"0x200A\" PMSVR=\"IDataObjectArray\"><Array>\n");
                for _ in 0..5 {
                    xml.push_str(&range("0 0 0"));
                }
                xml.push_str("</Array></Attribute>\n");
                xml.push_str("<Attribute Name=\"UFS_IMAGE_BLOCK_HEADERS\" Group=\"0x301D\" Element=\"0x200D\" PMSVR=\"IDataObjectArray\"><Array>\n");
                for block in &self.blocks {
                    let (x, y) = block.first_pixel(self.block_size);
                    let coefficient = if block.low { 3 } else { 0 };
                    xml.push_str(&format!(
                        "<DataObject ObjectType=\"UFSImageBlockHeader\">{}{}</DataObject>\n",
                        attribute(
                            "UFS_IMAGE_BLOCK_COORDINATE",
                            0x301D,
                            0x200E,
                            "IUInt32Array",
                            &format!(
                                "{} {} {} {} {}",
                                block.colour, block.scale, coefficient, x, y
                            )
                        ),
                        attribute(
                            "UFS_IMAGE_BLOCK_HEADER_TEMPLATE_ID",
                            0x301D,
                            0x2012,
                            "IUInt32",
                            "0"
                        )
                    ));
                }
                xml.push_str("</Array></Attribute>\n");
                // The coordinates' dimensions: colour, scale, coefficient,
                // x, y.
                xml.push_str(&attribute(
                    "UFS_IMAGE_DIMENSIONS_IN_CLUSTER",
                    0x301D,
                    0x2021,
                    "IUInt16Array",
                    "2 3 4 0 1",
                ));
                xml.push_str("</DataObject>\n</Array>\n</Attribute>\n");
                if let Some(table) = &cluster_table {
                    xml.push_str(&attribute(
                        "UFS_IMAGE_CLUSTER_HEADER_TABLE",
                        0x301D,
                        0x201F,
                        "IString",
                        &header_size(table),
                    ));
                }
            }
            // General header.
            xml.push_str("<Attribute Name=\"UFS_IMAGE_GENERAL_HEADERS\" Group=\"0x301D\" Element=\"0x2000\" PMSVR=\"IDataObjectArray\">\n<Array>\n<DataObject ObjectType=\"UFSImageGeneralHeader\">\n");
            xml.push_str(&attribute(
                "UFS_IMAGE_NUMBER_OF_BLOCKS",
                0x301D,
                0x2001,
                "IUInt32",
                &self.blocks.len().to_string(),
            ));
            xml.push_str("<Attribute Name=\"UFS_IMAGE_DIMENSIONS\" Group=\"0x301D\" Element=\"0x2003\" PMSVR=\"IDataObjectArray\"><Array>\n");
            for (name, unit) in [
                ("x", Some("MicroMeter")),
                ("y", Some("MicroMeter")),
                ("component", None),
                ("scale", None),
                ("waveletcoef", None),
            ] {
                xml.push_str("<DataObject ObjectType=\"UFSImageDimension\">\n");
                xml.push_str(&attribute(
                    "UFS_IMAGE_DIMENSION_NAME",
                    0x301D,
                    0x2004,
                    "IString",
                    name,
                ));
                if let Some(unit) = unit {
                    xml.push_str(&attribute(
                        "UFS_IMAGE_DIMENSION_UNIT",
                        0x301D,
                        0x2006,
                        "IString",
                        unit,
                    ));
                    xml.push_str(&attribute(
                        "UFS_IMAGE_DIMENSION_SCALE_FACTOR",
                        0x301D,
                        0x2007,
                        "IDouble",
                        "0.25",
                    ));
                }
                xml.push_str("</DataObject>\n");
            }
            xml.push_str("</Array></Attribute>\n");
            xml.push_str("<Attribute Name=\"UFS_IMAGE_DIMENSION_RANGES\" Group=\"0x301D\" Element=\"0x200A\" PMSVR=\"IDataObjectArray\"><Array>\n");
            xml.push_str(&range(&format!(
                "{} 1 {}",
                ORIGIN.0,
                ORIGIN.0 + padded_width as i64 - 1
            )));
            xml.push_str(&range(&format!(
                "{} 1 {}",
                ORIGIN.1,
                ORIGIN.1 + padded_height as i64 - 1
            )));
            xml.push_str(&range("0 1 2"));
            xml.push_str(&range(&format!("0 1 {}", self.scales - 1)));
            xml.push_str(&range("0 1 3"));
            xml.push_str("</Array></Attribute>\n</DataObject>\n</Array>\n</Attribute>\n");
            xml.push_str("</DataObject>\n");
            for (kind, jpeg) in &self.images {
                xml.push_str("<DataObject ObjectType=\"DPScannedImage\">\n");
                xml.push_str(&attribute(
                    "PIM_DP_IMAGE_TYPE",
                    0x301D,
                    0x1004,
                    "IString",
                    kind,
                ));
                xml.push_str(&attribute(
                    "PIM_DP_IMAGE_DATA",
                    0x301D,
                    0x1005,
                    "IString",
                    &base64(jpeg),
                ));
                xml.push_str("</DataObject>\n");
            }
            xml.push_str("</Array>\n</Attribute>\n</DataObject>\r\n");
            xml.into_bytes()
        };

        // The header's length doesn't depend on the offsets' digits (they
        // are fixed-width binary in base64), so build it twice.
        let seek_bytes = match self.table {
            Table::Seek => 8 + (max_id + 1) * 40,
            _ => 0,
        };
        let header_len = make_header(0).len() as u64 + 1;
        let data_offset = header_len + seek_bytes;
        let mut file = make_header(data_offset);
        file.push(0x04);
        assert_eq!(file.len() as u64, header_len);
        if self.table == Table::Seek {
            let mut table = vec![0u8; ((max_id + 1) * 40) as usize];
            for (block, (offset, size)) in self.blocks.iter().zip(&extents) {
                let at = (block_id(block) * 40) as usize;
                table[at..at + 2].copy_from_slice(&0xFFFEu16.to_le_bytes());
                table[at + 2..at + 4].copy_from_slice(&0xE000u16.to_le_bytes());
                table[at + 4..at + 8].copy_from_slice(&32u32.to_le_bytes());
                table[at + 8..at + 10].copy_from_slice(&0x301Du16.to_le_bytes());
                table[at + 10..at + 12].copy_from_slice(&0x2010u16.to_le_bytes());
                table[at + 12..at + 16].copy_from_slice(&8u32.to_le_bytes());
                table[at + 16..at + 24].copy_from_slice(&(data_offset + offset).to_le_bytes());
                table[at + 24..at + 26].copy_from_slice(&0x301Du16.to_le_bytes());
                table[at + 26..at + 28].copy_from_slice(&0x2011u16.to_le_bytes());
                table[at + 28..at + 32].copy_from_slice(&8u32.to_le_bytes());
                table[at + 32..at + 40].copy_from_slice(&size.to_le_bytes());
            }
            file.extend_from_slice(&0x301Du16.to_le_bytes());
            file.extend_from_slice(&0x2015u16.to_le_bytes());
            file.extend_from_slice(&(table.len() as u32).to_le_bytes());
            file.extend_from_slice(&table);
        }
        assert_eq!(file.len() as u64, data_offset);
        file.extend_from_slice(&data);
        file
    }
}
