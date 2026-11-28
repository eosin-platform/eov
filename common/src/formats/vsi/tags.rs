//! The tag tree of a `.vsi` file.
//!
//! After its 8-byte TIFF header, a `.vsi` file holds its metadata as a tree
//! of *volumes*. A volume is a 24-byte header followed by fields:
//!
//! | Bytes | Volume header |
//! |---|---|
//! | 2 | header size (24) |
//! | 2 | `"IS"` |
//! | 4 | version |
//! | 8 | offset of the first field, from the start of the volume (0: none) |
//! | 4 | field count (low 28 bits) |
//! | 4 | reserved |
//!
//! | Bytes | Field |
//! |---|---|
//! | 4 | type: bit 31 new volume, 30 inline value, 29 array, 28 extended, 27 an extra tag follows; low 24 bits the value type |
//! | 4 | tag |
//! | 4 | offset of the next field, from the start of the volume (0: last field) |
//! | 4 | value size in bytes, or the value itself when inline |
//! | 4 | the extra tag (the number of a stack, frame, dimension or channel), when bit 27 is set |
//! | … | the value, unless inline or extended |
//!
//! An extended field of value type 0, 1 or 2 holds a nested volume right
//! after its header; other extended fields hold opaque data. Strings are
//! UTF-16, numbers little-endian.
//!
//! Everything here comes from the file: offsets must move forward, nesting
//! is limited, and the number of fields and the bytes read are bounded, so
//! a damaged or hostile file is an error, never a hang, a panic or an
//! unbounded allocation.

use crate::ome_tiff::tiff::PositionalFile;

/// Where the root volume starts (after the TIFF header).
pub(super) const ROOT: u64 = 8;
/// Bytes of a volume header.
const VOLUME_HEADER: usize = 24;
/// Deepest nesting of volumes followed (real files nest about 12 deep).
const MAX_DEPTH: usize = 40;
/// Most fields read from one file (real files have a few thousand).
const MAX_FIELDS: usize = 1 << 20;
/// Largest value kept in memory; larger ones (embedded previews and
/// annotations) are skipped.
const MAX_VALUE_BYTES: u32 = 1 << 16;
/// Most value bytes read from one file.
const MAX_READ_BYTES: usize = 64 << 20;

/// Field type bits.
const NESTED: u32 = 0x1000_0000;
const INLINE: u32 = 0x4000_0000;
const EXTRA_TAG: u32 = 0x0800_0000;
const VALUE_TYPE: u32 = 0x00FF_FFFF;

/// Value types.
pub(super) mod kind {
    pub const CHAR: u32 = 1;
    pub const UCHAR: u32 = 2;
    pub const SHORT: u32 = 3;
    pub const USHORT: u32 = 4;
    pub const INT: u32 = 5;
    pub const UINT: u32 = 6;
    pub const LONG: u32 = 7;
    pub const ULONG: u32 = 8;
    pub const FLOAT: u32 = 9;
    pub const DOUBLE: u32 = 10;
    pub const BOOL: u32 = 12;
}

/// Bytes the parser reads from.
pub(super) trait Source {
    fn len(&self) -> u64;
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()>;
}

impl Source for PositionalFile {
    fn len(&self) -> u64 {
        PositionalFile::len(self)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
        self.read_exact_at(buf, offset)
    }
}

#[cfg(test)]
impl Source for Vec<u8> {
    fn len(&self) -> u64 {
        self.as_slice().len() as u64
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
        let start = usize::try_from(offset).ok();
        match start.and_then(|start| self.get(start..start.checked_add(buf.len())?)) {
            Some(bytes) => {
                buf.copy_from_slice(bytes);
                Ok(())
            }
            None => Err(std::io::ErrorKind::UnexpectedEof.into()),
        }
    }
}

/// One field of the tree.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Field {
    pub tag: i32,
    /// The extra tag after the header: which stack, frame, dimension or
    /// channel the field describes.
    pub index: Option<i32>,
    /// The value type (low 24 bits of the field type).
    pub kind: u32,
    pub value: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Value {
    /// A value stored in the header (small integers, booleans).
    Inline(u32),
    /// The value's bytes.
    Bytes(Vec<u8>),
    /// A value not kept: too large, or opaque data of an extended field.
    Skipped,
    /// A nested volume.
    Volume(Vec<Field>),
}

/// Parses the volume at `offset` and everything below it.
///
/// The error says what is wrong, for the caller's message.
pub(super) fn parse(source: &dyn Source, offset: u64) -> std::result::Result<Vec<Field>, String> {
    let mut parser = Parser {
        source,
        fields: 0,
        read: 0,
    };
    parser.volume(offset, 0)
}

struct Parser<'a> {
    source: &'a dyn Source,
    fields: usize,
    read: usize,
}

impl Parser<'_> {
    fn read(&mut self, offset: u64, buf: &mut [u8]) -> std::result::Result<(), String> {
        self.read = self.read.saturating_add(buf.len());
        if self.read > MAX_READ_BYTES {
            return Err(format!(
                "the metadata holds more than {} MiB of values",
                MAX_READ_BYTES >> 20
            ));
        }
        self.source
            .read_at(offset, buf)
            .map_err(|error| format!("metadata at offset {offset} is unreadable: {error}"))
    }

    fn volume(&mut self, start: u64, depth: usize) -> std::result::Result<Vec<Field>, String> {
        if depth > MAX_DEPTH {
            return Err(format!("the metadata nests deeper than {MAX_DEPTH} levels"));
        }
        let mut header = [0u8; VOLUME_HEADER];
        self.read(start, &mut header)?;
        if &header[2..4] != b"IS" {
            return Err(format!("no metadata volume at offset {start}"));
        }
        let first = i64::from_le_bytes(le8(&header[8..16]));
        let count = u32::from_le_bytes(le4(&header[16..20])) & 0x0FFF_FFFF;
        if count == 0 || first <= 0 {
            return Ok(Vec::new());
        }
        let mut position = start
            .checked_add(first as u64)
            .ok_or_else(|| format!("the volume at offset {start} points past the file"))?;
        let mut fields = Vec::new();
        for _ in 0..count {
            self.fields += 1;
            if self.fields > MAX_FIELDS {
                return Err(format!("the metadata has more than {MAX_FIELDS} fields"));
            }
            let mut head = [0u8; 16];
            self.read(position, &mut head)?;
            let ty = u32::from_le_bytes(le4(&head[0..4]));
            let tag = i32::from_le_bytes(le4(&head[4..8]));
            let next = u32::from_le_bytes(le4(&head[8..12]));
            let size = u32::from_le_bytes(le4(&head[12..16]));
            let mut data = position.saturating_add(16);
            let index = if ty & EXTRA_TAG != 0 {
                let mut extra = [0u8; 4];
                self.read(data, &mut extra)?;
                data = data.saturating_add(4);
                Some(i32::from_le_bytes(extra))
            } else {
                None
            };
            let kind = ty & VALUE_TYPE;
            let value = if ty & NESTED != 0 {
                if kind <= 2 {
                    Value::Volume(self.volume(data, depth + 1)?)
                } else {
                    Value::Skipped
                }
            } else if ty & INLINE != 0 {
                Value::Inline(size)
            } else if size <= MAX_VALUE_BYTES {
                let mut bytes = vec![0u8; size as usize];
                self.read(data, &mut bytes)?;
                Value::Bytes(bytes)
            } else {
                Value::Skipped
            };
            fields.push(Field {
                tag,
                index,
                kind,
                value,
            });
            if next == 0 {
                break;
            }
            let next = start.saturating_add(u64::from(next));
            if next <= position {
                return Err(format!(
                    "the metadata field at offset {position} points back to offset {next}"
                ));
            }
            position = next;
        }
        Ok(fields)
    }
}

fn le4(bytes: &[u8]) -> [u8; 4] {
    let mut out = [0u8; 4];
    out.copy_from_slice(&bytes[..4]);
    out
}

fn le8(bytes: &[u8]) -> [u8; 8] {
    let mut out = [0u8; 8];
    out.copy_from_slice(&bytes[..8]);
    out
}

/// The first field of `fields` with `tag`.
pub(super) fn get(fields: &[Field], tag: i32) -> Option<&Field> {
    fields.iter().find(|field| field.tag == tag)
}

/// The fields of `fields` with `tag`, in order.
pub(super) fn all(fields: &[Field], tag: i32) -> impl Iterator<Item = &Field> {
    fields.iter().filter(move |field| field.tag == tag)
}

/// The volume holding the first field with `tag` anywhere below `fields`
/// (depth first, in file order).
pub(super) fn parent_of(fields: &[Field], tag: i32) -> Option<&[Field]> {
    if get(fields, tag).is_some() {
        return Some(fields);
    }
    fields
        .iter()
        .find_map(|field| parent_of(field.children(), tag))
}

impl Field {
    /// The fields of a nested volume (none for other values).
    pub(super) fn children(&self) -> &[Field] {
        match &self.value {
            Value::Volume(fields) => fields,
            _ => &[],
        }
    }

    /// The child with `tag`.
    pub(super) fn child(&self, tag: i32) -> Option<&Field> {
        get(self.children(), tag)
    }

    pub(super) fn bytes(&self) -> Option<&[u8]> {
        match &self.value {
            Value::Bytes(bytes) => Some(bytes),
            _ => None,
        }
    }

    /// An integer value.
    pub(super) fn int(&self) -> Option<i64> {
        match &self.value {
            Value::Inline(value) => Some(match self.kind {
                kind::INT | kind::CHAR | kind::SHORT | kind::LONG => i64::from(*value as i32),
                _ => i64::from(*value),
            }),
            Value::Bytes(bytes) => {
                let take = |n: usize| bytes.get(..n);
                match self.kind {
                    kind::CHAR => take(1).map(|b| i64::from(b[0] as i8)),
                    kind::UCHAR => take(1).map(|b| i64::from(b[0])),
                    kind::SHORT => take(2).map(|b| i64::from(i16::from_le_bytes([b[0], b[1]]))),
                    kind::USHORT => take(2).map(|b| i64::from(u16::from_le_bytes([b[0], b[1]]))),
                    kind::INT | kind::BOOL => {
                        take(4).map(|b| i64::from(i32::from_le_bytes(le4(b))))
                    }
                    kind::UINT => take(4).map(|b| i64::from(u32::from_le_bytes(le4(b)))),
                    kind::LONG => take(8).map(|b| i64::from_le_bytes(le8(b))),
                    kind::ULONG => {
                        take(8).and_then(|b| i64::try_from(u64::from_le_bytes(le8(b))).ok())
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// A floating-point value.
    pub(super) fn float(&self) -> Option<f64> {
        let bytes = self.bytes()?;
        let value = match (self.kind, bytes.len()) {
            (kind::DOUBLE, 8) => f64::from_le_bytes(le8(bytes)),
            (kind::FLOAT, 4) => f64::from(f32::from_le_bytes(le4(bytes))),
            _ => return None,
        };
        value.is_finite().then_some(value)
    }

    /// The value as consecutive little-endian doubles.
    pub(super) fn doubles(&self) -> Vec<f64> {
        self.bytes()
            .map(|bytes| {
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| f64::from_le_bytes(*b))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The value as consecutive little-endian 32-bit integers.
    pub(super) fn ints(&self) -> Vec<i64> {
        self.bytes()
            .map(|bytes| {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| i64::from(i32::from_le_bytes(*b)))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// A string (UTF-16), without trailing NULs and outer white space.
    pub(super) fn text(&self) -> Option<String> {
        let bytes = self.bytes()?;
        let text = if bytes.len() % 2 == 0 {
            let units: Vec<u16> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            String::from_utf16_lossy(&units)
        } else {
            String::from_utf8_lossy(bytes).into_owned()
        };
        let text = text.trim_end_matches('\0').trim();
        (!text.is_empty()).then(|| text.to_string())
    }
}

#[cfg(test)]
pub(super) mod build {
    //! Writes tag trees for tests.

    /// A field to write.
    pub enum Spec {
        /// An inline integer of value type `kind`.
        Inline(i32, u32, u32),
        /// Bytes of value type `kind`.
        Bytes(i32, u32, Vec<u8>),
        /// A UTF-16 string.
        Text(i32, String),
        /// A nested volume (value type `kind` 0, 1 or 2), with an extra
        /// tag when `index` is set.
        Volume(i32, u32, Option<i32>, Vec<Spec>),
    }

    pub fn text(tag: i32, value: &str) -> Spec {
        Spec::Text(tag, value.to_string())
    }

    pub fn int(tag: i32, value: i32) -> Spec {
        Spec::Inline(tag, super::kind::INT, value as u32)
    }

    pub fn doubles(tag: i32, kind: u32, values: &[f64]) -> Spec {
        Spec::Bytes(
            tag,
            kind,
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    }

    pub fn double(tag: i32, value: f64) -> Spec {
        doubles(tag, super::kind::DOUBLE, &[value])
    }

    pub fn u32s(tag: i32, kind: u32, values: &[u32]) -> Spec {
        Spec::Bytes(
            tag,
            kind,
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    }

    pub fn long(tag: i32, value: i64) -> Spec {
        Spec::Bytes(tag, super::kind::LONG, value.to_le_bytes().to_vec())
    }

    pub fn set(tag: i32, fields: Vec<Spec>) -> Spec {
        Spec::Volume(tag, 1, None, fields)
    }

    pub fn indexed(tag: i32, index: i32, fields: Vec<Spec>) -> Spec {
        Spec::Volume(tag, 0, Some(index), fields)
    }

    /// A volume holding `fields`; offsets are relative to its start, so a
    /// volume can be placed anywhere.
    pub fn volume(fields: &[Spec]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(b"IS");
        out.extend_from_slice(&402u32.to_le_bytes());
        out.extend_from_slice(&(if fields.is_empty() { 0i64 } else { 24 }).to_le_bytes());
        out.extend_from_slice(&(fields.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for (i, field) in fields.iter().enumerate() {
            let last = i + 1 == fields.len();
            let (ty, tag, index, size, data): (u32, i32, Option<i32>, u32, Vec<u8>) = match field {
                Spec::Inline(tag, kind, value) => {
                    (0x4000_0000 | kind, *tag, None, *value, Vec::new())
                }
                Spec::Bytes(tag, kind, bytes) => {
                    (*kind, *tag, None, bytes.len() as u32, bytes.clone())
                }
                Spec::Text(tag, value) => {
                    let bytes: Vec<u8> =
                        value.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
                    (8192, *tag, None, bytes.len() as u32, bytes)
                }
                Spec::Volume(tag, kind, index, fields) => {
                    let nested = volume(fields);
                    let extra = if index.is_some() { 0x0800_0000 } else { 0 };
                    (0x9000_0000 | extra | kind, *tag, *index, 0, nested)
                }
            };
            let header = if index.is_some() { 20 } else { 16 };
            let next = if last {
                0
            } else {
                (out.len() + header + data.len()) as u32
            };
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&next.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            if let Some(index) = index {
                out.extend_from_slice(&index.to_le_bytes());
            }
            out.extend_from_slice(&data);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::build::*;
    use super::*;

    #[test]
    fn trees_parse_with_values_and_nested_volumes() {
        let bytes = volume(&[
            text(11, "Slide 7"),
            int(20, -3),
            double(30, 0.25),
            set(
                2,
                vec![
                    indexed(2001, 10002, vec![int(2074, 64)]),
                    long(2015, 1_674_040_300),
                ],
            ),
        ]);
        let fields = parse(&bytes, 0).unwrap();
        assert_eq!(get(&fields, 11).unwrap().text().as_deref(), Some("Slide 7"));
        assert_eq!(get(&fields, 20).unwrap().int(), Some(-3));
        assert_eq!(get(&fields, 30).unwrap().float(), Some(0.25));
        let set = get(&fields, 2).unwrap();
        let stack = set.child(2001).unwrap();
        assert_eq!(stack.index, Some(10002));
        assert_eq!(stack.child(2074).unwrap().int(), Some(64));
        assert_eq!(set.child(2015).unwrap().int(), Some(1_674_040_300));
        assert_eq!(parent_of(&fields, 2074).unwrap().len(), 1);
        assert!(parent_of(&fields, 9999).is_none());
    }

    #[test]
    fn damaged_trees_are_errors() {
        let good = volume(&[text(11, "a"), text(12, "b")]);
        // Truncated anywhere: an error, never a panic.
        for len in 0..good.len() {
            let _ = parse(&good[..len].to_vec(), 0);
        }
        assert!(parse(&good[..good.len() - 1].to_vec(), 0).is_err());
        // A field pointing back at itself.
        let mut looping = good.clone();
        let first = 24;
        looping[first + 8..first + 12].copy_from_slice(&24u32.to_le_bytes());
        assert!(parse(&looping, 0).unwrap_err().contains("points back"));
        // Not a volume.
        assert!(parse(&vec![0u8; 64], 0).is_err());
        // Nested too deep.
        let mut deep = Spec::Volume(1, 1, None, Vec::new());
        for _ in 0..(MAX_DEPTH + 2) {
            deep = Spec::Volume(1, 1, None, vec![deep]);
        }
        assert!(parse(&volume(&[deep]), 0).unwrap_err().contains("deeper"));
        // A huge field count with nothing behind it.
        let mut counted = volume(&[text(11, "a")]);
        counted[16..20].copy_from_slice(&0x0FFF_FFFFu32.to_le_bytes());
        let fields = parse(&counted, 0).unwrap();
        assert_eq!(fields.len(), 1, "the last field ends the volume");
    }

    #[test]
    fn values_decode_by_type() {
        let field = |kind, bytes: Vec<u8>| Field {
            tag: 1,
            index: None,
            kind,
            value: Value::Bytes(bytes),
        };
        assert_eq!(field(kind::USHORT, vec![0xFF, 0xFF]).int(), Some(65_535));
        assert_eq!(field(kind::SHORT, vec![0xFF, 0xFF]).int(), Some(-1));
        assert_eq!(field(kind::UINT, vec![0xFF; 4]).int(), Some(4_294_967_295));
        assert_eq!(field(kind::INT, vec![0xFF; 3]).int(), None, "too short");
        assert_eq!(
            field(kind::DOUBLE, f64::NAN.to_le_bytes().to_vec()).float(),
            None
        );
        assert_eq!(
            field(kind::FLOAT, 2.5f32.to_le_bytes().to_vec()).float(),
            Some(2.5)
        );
        assert_eq!(
            field(8192, vec![b'a', 0, 0, 0]).text().as_deref(),
            Some("a")
        );
        assert_eq!(field(8192, vec![0, 0]).text(), None);
        let inline = Field {
            tag: 1,
            index: None,
            kind: kind::INT,
            value: Value::Inline(u32::MAX),
        };
        assert_eq!(inline.int(), Some(-1));
    }
}
