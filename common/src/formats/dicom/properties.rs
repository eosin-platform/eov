//! A DICOM instance's attributes as `dicom.*` properties, named as
//! OpenSlide names them: the keyword, with item numbers for sequences and
//! value numbers for multi-valued elements
//! (`dicom.SpecimenDescriptionSequence[0].SpecimenUID`,
//! `dicom.ImageType[2]`).
//!
//! The file meta information and the data set are published, but not group
//! lengths, private and unknown attributes, binary values (ICC profiles,
//! pixel data) nor the per-frame functional groups. Values are written
//! without padding; numbers as the shortest decimal that reads back as the
//! same number; attribute tags as `(gggg,eeee)`.

use super::dict;
use super::part10::{DataSet, Element, Value, decode_text, tags};
use std::collections::BTreeMap;

/// Most properties published from one file.
const MAX_PROPERTIES: usize = 20_000;

/// Longest value published, in characters (longer values are cut).
const MAX_VALUE_CHARS: usize = 16_384;

/// Publishes `meta` and `data` as `dicom.*` properties in `out`.
pub(crate) fn publish(meta: &DataSet, data: &DataSet, out: &mut BTreeMap<String, String>) {
    dataset("dicom", meta, out);
    dataset("dicom", data, out);
}

fn dataset(prefix: &str, dataset_in: &DataSet, out: &mut BTreeMap<String, String>) {
    for element in &dataset_in.elements {
        if out.len() >= MAX_PROPERTIES {
            return;
        }
        if element.tag & 0xFFFF == 0 || element.tag == tags::PIXEL_DATA {
            continue;
        }
        let Some(keyword) = dict::keyword(element.tag) else {
            continue;
        };
        match &element.value {
            Value::Items(items) => {
                for (index, item) in items.iter().enumerate() {
                    dataset(&format!("{prefix}.{keyword}[{index}]"), item, out);
                }
            }
            Value::Bytes(_) => {
                let values = values(element);
                match values.as_slice() {
                    [] => {}
                    [value] => {
                        out.insert(format!("{prefix}.{keyword}"), value.clone());
                    }
                    values => {
                        for (index, value) in values.iter().enumerate() {
                            out.insert(format!("{prefix}.{keyword}[{index}]"), value.clone());
                        }
                    }
                }
            }
            Value::Skipped => {}
        }
    }
}

/// `text`, cut to [`MAX_VALUE_CHARS`].
fn limited(text: &str) -> String {
    match text.char_indices().nth(MAX_VALUE_CHARS) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_string(),
    }
}

/// The values of an element as text (none for binary values and
/// sequences).
fn values(element: &Element) -> Vec<String> {
    let Value::Bytes(bytes) = &element.value else {
        return Vec::new();
    };
    let vr = element.effective_vr();
    match &vr.0 {
        // Several values, separated by backslashes.
        b"AE" | b"CS" | b"DS" | b"DT" | b"PN" | b"SH" | b"TM" | b"UC" | b"UI" => decode_text(bytes)
            .split('\\')
            .map(|value| limited(value.trim_matches([' ', '\0'])))
            .collect(),
        // One value, which may hold backslashes.
        b"AS" | b"DA" | b"IS" | b"LO" => {
            vec![limited(decode_text(bytes).trim_matches([' ', '\0']))]
        }
        b"LT" | b"ST" | b"UR" | b"UT" => {
            vec![limited(decode_text(bytes).trim_end_matches([' ', '\0']))]
        }
        b"AT" => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| {
                format!(
                    "({:04X},{:04X})",
                    u16::from_le_bytes([b[0], b[1]]),
                    u16::from_le_bytes([b[2], b[3]])
                )
            })
            .collect(),
        b"US" => chunks::<2>(bytes)
            .map(|b| u16::from_le_bytes(b).to_string())
            .collect(),
        b"SS" => chunks::<2>(bytes)
            .map(|b| i16::from_le_bytes(b).to_string())
            .collect(),
        b"UL" => chunks::<4>(bytes)
            .map(|b| u32::from_le_bytes(b).to_string())
            .collect(),
        b"SL" => chunks::<4>(bytes)
            .map(|b| i32::from_le_bytes(b).to_string())
            .collect(),
        b"UV" => chunks::<8>(bytes)
            .map(|b| u64::from_le_bytes(b).to_string())
            .collect(),
        b"SV" => chunks::<8>(bytes)
            .map(|b| i64::from_le_bytes(b).to_string())
            .collect(),
        b"FL" => chunks::<4>(bytes)
            .map(|b| f32::from_le_bytes(b).to_string())
            .collect(),
        b"FD" => chunks::<8>(bytes)
            .map(|b| f64::from_le_bytes(b).to_string())
            .collect(),
        // Binary values (OB, OD, OF, OL, OV, OW, UN) are not published.
        _ => Vec::new(),
    }
}

/// The `N`-byte values of `bytes`.
fn chunks<const N: usize>(bytes: &[u8]) -> impl Iterator<Item = [u8; N]> + '_ {
    bytes.as_chunks::<N>().0.iter().copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::dicom::part10::{Vr, tag};

    fn element(tag: u32, vr: &[u8; 2], bytes: &[u8]) -> Element {
        Element {
            tag,
            vr: Vr(*vr),
            value: Value::Bytes(bytes.to_vec()),
        }
    }

    #[test]
    fn elements_become_openslide_style_properties() {
        let item = DataSet {
            elements: vec![element(tag(0x0008, 0x0104), b"LO", b"hematoxylin stain ")],
        };
        let data = DataSet {
            elements: vec![
                element(tag(0x0008, 0x0000), b"UL", &[1, 0, 0, 0]),
                element(
                    tag(0x0008, 0x0008),
                    b"CS",
                    b"ORIGINAL\\PRIMARY\\VOLUME\\NONE",
                ),
                element(tag(0x0008, 0x0070), b"LO", b"3DHISTECH Kft."),
                element(tag(0x0018, 0x1020), b"LO", b"3.1.0\\2.4.1\\fo-dicom"),
                element(tag(0x0010, 0x0030), b"DA", b""),
                element(tag(0x0028, 0x0030), b"DS", b"0.0001213\\0.0001213 "),
                element(tag(0x0048, 0x0001), b"FL", &6.5f32.to_le_bytes()),
                element(tag(0x0048, 0x0006), b"UL", &57_344u32.to_le_bytes()),
                element(tag(0x0020, 0x9165), b"AT", &[0x48, 0x00, 0x1E, 0x02]),
                element(tag(0x0028, 0x2000), b"OB", &[0; 10]),
                element(tag(0x0009, 0x0010), b"LO", b"PRIVATE"),
                element(tag(0x5200, 0x9229), b"UN", b""),
                Element {
                    tag: tag(0x0040, 0x0560),
                    vr: Vr::SQ,
                    value: Value::Items(vec![item]),
                },
            ],
        };
        let mut out = BTreeMap::new();
        publish(&DataSet::default(), &data, &mut out);
        let get = |key: &str| out.get(key).map(String::as_str);
        assert_eq!(get("dicom.ImageType[2]"), Some("VOLUME"));
        assert_eq!(get("dicom.Manufacturer"), Some("3DHISTECH Kft."));
        // LO holds one value, as in OpenSlide.
        assert_eq!(
            get("dicom.SoftwareVersions"),
            Some("3.1.0\\2.4.1\\fo-dicom")
        );
        assert_eq!(get("dicom.PatientBirthDate"), Some(""));
        assert_eq!(get("dicom.PixelSpacing[1]"), Some("0.0001213"));
        assert_eq!(get("dicom.ImagedVolumeWidth"), Some("6.5"));
        assert_eq!(get("dicom.TotalPixelMatrixColumns"), Some("57344"));
        assert_eq!(get("dicom.DimensionIndexPointer"), Some("(0048,021E)"));
        assert_eq!(
            get("dicom.SpecimenDescriptionSequence[0].CodeMeaning"),
            Some("hematoxylin stain")
        );
        // Group lengths, binary and private elements are not published.
        assert_eq!(out.len(), 13, "{out:?}");
    }
}
