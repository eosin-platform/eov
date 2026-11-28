//! The tag-based file format around a codestream (T.832 Annex A): a TIFF
//! like list of tags, of which a decoder needs where the codestream lies.

use super::JxrError;

/// IMAGE_OFFSET and IMAGE_BYTE_COUNT.
const TAG_IMAGE_OFFSET: u16 = 0xBCC0;
const TAG_IMAGE_BYTE_COUNT: u16 = 0xBCC1;

/// Bytes of an IFD entry.
const ENTRY_BYTES: usize = 12;

/// The codestream in the file `data`, up to its last byte or the end of the
/// data, and whether its last byte is known.
pub(super) fn codestream(data: &[u8]) -> Result<(&[u8], bool), JxrError> {
    let u16_at = |at: usize| -> Option<u16> {
        let bytes = data.get(at..)?.first_chunk()?;
        Some(u16::from_le_bytes(*bytes))
    };
    let u32_at = |at: usize| -> Option<u32> {
        let bytes = data.get(at..)?.first_chunk()?;
        Some(u32::from_le_bytes(*bytes))
    };
    match data.first_chunk() {
        Some([b'I', b'I', 0xBC, 1]) => {}
        Some([b'I', b'I', 0xBC, version]) => {
            return Err(JxrError::Unsupported(format!(
                "JPEG XR files of version {version}"
            )));
        }
        _ => return Err(JxrError::Invalid("not a JPEG XR file".into())),
    }
    let missing = || JxrError::Invalid("the JPEG XR file's list of tags is cut short".into());
    let directory = u32_at(4).ok_or_else(missing)? as usize;
    let count = u16_at(directory).ok_or_else(missing)?;
    let (mut offset, mut length) = (None, None);
    for index in 0..usize::from(count) {
        // Offsets are below 2^32 and the data is in memory: no overflow on
        // 64 bits, and saturating is past the end in any case.
        let entry = directory
            .saturating_add(2)
            .saturating_add(index * ENTRY_BYTES);
        let tag = u16_at(entry).ok_or_else(missing)?;
        if tag != TAG_IMAGE_OFFSET && tag != TAG_IMAGE_BYTE_COUNT {
            continue;
        }
        let kind = u16_at(entry.saturating_add(2)).ok_or_else(missing)?;
        let elements = u32_at(entry.saturating_add(4)).ok_or_else(missing)?;
        let value = u32_at(entry.saturating_add(8)).ok_or_else(missing)?;
        let value = match (kind, elements) {
            (1, 1) => value & 0xFF,
            (3, 1) => value & 0xFFFF,
            (4, 1) => value,
            _ => {
                return Err(JxrError::Invalid(format!(
                    "tag {tag:#06x} of the JPEG XR file has type {kind} and {elements} values"
                )));
            }
        };
        if tag == TAG_IMAGE_OFFSET {
            offset = Some(value);
        } else {
            length = Some(value);
        }
    }
    let offset = offset.ok_or_else(|| {
        JxrError::Invalid("the JPEG XR file does not say where its image is".into())
    })? as usize;
    let rest = data
        .get(offset..)
        .filter(|rest| !rest.is_empty())
        .ok_or_else(|| {
            JxrError::Invalid("the image of the JPEG XR file lies past its end".into())
        })?;
    // A length of 0 means up to the end of the file.
    Ok(match length.filter(|&length| length != 0) {
        Some(length) => (rest.get(..length as usize).unwrap_or(rest), true),
        None => (rest, false),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(tags: &[(u16, u16, u32, u32)], tail: &[u8]) -> Vec<u8> {
        let mut out = vec![b'I', b'I', 0xBC, 1];
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(tags.len() as u16).to_le_bytes());
        for (tag, kind, count, value) in tags {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(tail);
        out
    }

    #[test]
    fn the_codestream_is_found() {
        let header = 8 + 2 + 3 * 12 + 4;
        let data = file(
            &[
                (0xBC01, 1, 16, 0),
                (0xBCC0, 4, 1, header),
                (0xBCC1, 3, 1, 3),
            ],
            b"abcdef",
        );
        assert_eq!(codestream(&data).unwrap(), (&b"abc"[..], true));
        // No length, length 0, and a length past the end: all there is.
        let tags = [(0xBCC0, 4, 1, 8 + 2 + 2 * 12 + 4), (0xBCC1, 4, 1, 0)];
        let all = &b"abcdef"[..];
        assert_eq!(codestream(&file(&tags, all)).unwrap(), (all, false));
        let tags = [(0xBCC0, 1, 1, 8 + 2 + 12 + 4)];
        assert_eq!(codestream(&file(&tags, all)).unwrap(), (all, false));
        let tags = [(0xBCC0, 4, 1, 8 + 2 + 2 * 12 + 4), (0xBCC1, 4, 1, 9999)];
        assert_eq!(codestream(&file(&tags, all)).unwrap(), (all, true));
    }

    #[test]
    fn damaged_files_are_refused() {
        let good = file(
            &[(0xBCC0, 4, 1, 8 + 2 + 2 * 12 + 4), (0xBCC1, 4, 1, 6)],
            b"abcdef",
        );
        assert!(codestream(&good).is_ok());
        for length in 0..38 {
            assert!(codestream(&good[..length]).is_err(), "{length}");
        }
        assert!(codestream(b"II*\0").is_err(), "a TIFF");
        let mut other = good.clone();
        other[3] = 0;
        assert!(matches!(codestream(&other), Err(JxrError::Unsupported(_))));
        // No image offset; an offset past the end; a wrong type; a
        // directory past the end.
        assert!(codestream(&file(&[(0xBCC1, 4, 1, 1)], b"x")).is_err());
        assert!(codestream(&file(&[(0xBCC0, 4, 1, 5000)], b"x")).is_err());
        assert!(codestream(&file(&[(0xBCC0, 11, 1, 30)], b"x")).is_err());
        assert!(codestream(&file(&[(0xBCC0, 4, 2, 30)], b"x")).is_err());
        let mut far = good;
        far[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(codestream(&far).is_err());
    }
}
